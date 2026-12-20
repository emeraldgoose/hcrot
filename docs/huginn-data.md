# Python으로 Looped Transformer 바닥부터 구현하기[4] (한국어 토크나이저와 데이터 파이프라인)

> 모델이 완성됐으니 이제 학습 데이터를 준비합니다. 이 단계부터는 Jupyter 노트북(`notebooks/huginn-main.ipynb`)으로 작성하고 학습 머신(Apple Silicon, M4 16GB)에서 실행합니다. 스크립트는 노트북이 호출하는 보조 도구로 레포에 두고, 데이터와 체크포인트는 학습 머신에만 남깁니다.

## 데이터 선택

주력 데이터는 `HuggingFaceFW/finewiki`의 `ko` 서브셋입니다. 한국어 위키백과 문서 약 58만 개, 2.0GB 규모이고 CC-BY-SA 4.0 라이선스입니다. 전체를 내려받지 않고 스트리밍으로 필요한 만큼만 소비합니다.

처음에는 FineWeb-2 한국어 웹 크롤을 썼지만, 광고 정책·쇼핑몰 안내 같은 보일러플레이트 문서가 많아 정제된 위키 문서로 교체했습니다. 그래도 가벼운 필터를 거칩니다.

- 문서 길이 100자 미만 제외
- 알파벳 문자 중 한글 음절 비율 0.4 미만 제외

```python
def hangul_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Hangul syllables."""
    hangul = 0
    alpha = 0
    for char in text:
        if '가' <= char <= '힣':
            hangul += 1
            alpha += 1
        elif char.isalpha():
            alpha += 1
    return hangul / alpha if alpha else 0.0
```

국립국어원 모두의 말뭉치는 이용 목적 승인과 재배포 제한이 있어 공개 레포 프로젝트에는 맞지 않고, 나무위키 덤프는 비영리 라이선스 문제가 있어 제외했습니다.

## 토크나이저

byte-level BPE, 어휘 16,384개로 학습합니다. 모델이 작을수록 임베딩이 파라미터에서 차지하는 비중이 크므로($16384 \times 512 = 8.4$M, 전체 21.8M의 38%), 어휘를 더 키우는 것은 손해입니다.

SFT 단계에서 어휘를 바꾸지 않도록 특수 토큰을 처음부터 예약합니다.

| 토큰 | id | 용도 |
|-|-|-|
| `<\|begin_text\|>` | 0 | 문서 시작 |
| `<\|system\|>` | 1 | SFT 시스템 턴 |
| `<\|user\|>` | 2 | SFT 사용자 턴 |
| `<\|assistant\|>` | 3 | SFT 어시스턴트 턴 |
| `<\|end\|>` | 4 | 턴 종료 |
| `<\|pad\|>` | 5 | 패딩 |
| `<\|think\|>` | 6 | reasoning 구간 시작 (예약) |
| `<\|/think\|>` | 7 | reasoning 구간 종료 (예약) |

```bash
pip install -r requirements-train.txt
python scripts/train_tokenizer.py --output data/tokenizer.json
```

필터를 통과한 문서 10만 개를 샘플링해 학습합니다. 주의할 점은 `tokenizers` 패키지 버전입니다. 1.0 릴리스에서 ByteLevel pre-tokenizer가 제거되고 학습 기능도 아직 없어서, `requirements-train.txt`에서 `tokenizers<1.0`으로 고정했습니다.

## 토큰 샤드

토큰화된 데이터는 nanoGPT 방식대로 raw uint16 파일 샤드로 저장합니다. 문서마다 `<|begin_text|>`를 앞에 붙이고, 처음 100만 토큰은 검증용으로 분리합니다.

```bash
python scripts/prepare_data.py \
    --tokenizer data/tokenizer.json \
    --output-dir data/finewiki-ko \
    --max-tokens 100_000_000
```

1억 토큰이면 디스크 약 200MB입니다. 학습 쪽에서는 memmap으로 열어 배치만 읽으므로, 데이터가 RAM보다 커도 문제없습니다.

```python
class TokenShards:
    """Random batches from a directory of uint16 token shard files."""

    def get_batch(self, batch_size, seq_len, rng=None):
        """Sample (inputs, targets), each (batch_size, seq_len) int64."""
        ...
```

타깃은 입력을 한 토큰 민 next-token 예측 형태입니다. 데이터 준비와 배치 샘플링은 호스트 NumPy로 수행하고, MLX 변환은 모델 경계에서 일어납니다.

## 처리량 측정

토큰 예산을 정하기 전에 학습 머신에서 스텝 시간을 먼저 잽니다.

```bash
python scripts/benchmark.py --batch-size 8 --seq-len 512
```

forward + cross-entropy + backward(recompute, truncated) + AdamW 전체 스텝을 재고, 100M/500M/1B 토큰 학습에 걸리는 시간을 환산해 보여줍니다. M4 16GB 기준 메모리 감각은 이렇습니다.

- 가중치 fp32 약 87MB, 기울기 약 87MB, Adam 상태(m, v) 약 174MB
- logits가 batch 8 × seq 512 × vocab 16384 × 4B = 약 268MB로 가장 큰 텐서
- 현재 `CrossEntropyLoss`는 one-hot 행렬을 만들어 logits 크기만큼 메모리를 추가로 씁니다. 학습 루프 단계에서 청크 단위 loss로 바꾸는 것이 좋습니다.

## 검증

합성 한국어 코퍼스(문서 3,000개)로 파이프라인 전체를 실행해 확인했습니다.

- 토크나이저 학습: 특수 토큰 id 0–4 예약, 인코딩/디코딩 왕복 일치
- 데이터 준비: 문서 3,000개 → 125,832 토큰, train/val 샤드 분리, metadata.json 기록
- `TokenShards.get_batch`: 타깃이 입력의 1토큰 시프트와 일치
- 벤치마크 스크립트: MLX 백엔드에서 스텝 실행과 처리량 출력 (수치는 학습 머신에서 다시 측정 필요)

필터와 샤드 배치는 단위 테스트(`tests/test_data_pipeline.py`)로도 고정했습니다.

## 다음 단계

- 학습 루프: $r$ 샘플링, truncated backward, 청크 단위 cross-entropy, 체크포인트 저장/복원, 검증 loss
- M4에서 벤치마크 결과로 배치 크기와 토큰 예산 결정
- 파일럿 학습(작은 토큰 수)으로 loss 곡선과 생성 샘플 확인

## 코드

- https://github.com/emeraldgoose/hcrot (`feat/huginn-foundation` 브랜치)
- `hcrot/data.py`, `scripts/train_tokenizer.py`, `scripts/prepare_data.py`, `scripts/benchmark.py`
- `requirements-train.txt`, `tests/test_data_pipeline.py`

## Reference

- [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
