# Python으로 Recurloop Transformer 바닥부터 구현하기 (수직 루프 + 수평 피드백 + XSA)

> Huginn은 깊이 방향으로만 반복합니다. 같은 core를 여러 번 돌리고, 다음 토큰을 예측하면 정제된 상태는 버려집니다. Recurloop Transformer(Feng et al., arXiv:2612.03907)는 여기에 토큰 방향 루프를 더합니다. 위치 $t-1$의 최종 상태를 위치 $t$의 입력으로 되돌려 보내는 것입니다. 이번 글에서는 이 구조를 hcrot(NumPy/MLX, 수동 backward)에 구현하고, Kaggle GPU 학습용 PyTorch 미러와 가중치 변환까지 정리합니다. 구조는 논문과 저자 공개 추론 코드(github.com/zgcagi/Recurloop)의 수식을 따라 정렬했고, 코드는 복사하지 않고 재구현했습니다(공식 레포에는 라이선스 표기가 없습니다). XSA만 우리 추가입니다.

## 왜 단순 결합은 실패하는가

논문의 출발점은 부정적 결과입니다. looped transformer에 cross-token 피드백을 그대로 붙이면 plain looped baseline보다 나빠집니다. 현재 토큰의 임베딩 $e_t$와 carried history $h_{t-1}$를 하나의 $d$차원 스트림에 눌러 넣으면 토큰 정체성이 훼손되기 때문입니다. 그래서 세 가지 장치가 들어갑니다.

1. **게이트 RMS 재스케일 피드백**: 현재 토큰이 history의 어떤 채널을 받을지 정합니다.
2. **비대칭 2-스트림**: 스트림 1은 손대지 않은 임베딩, 스트림 2만 피드백을 받습니다.
3. **주기적 multi-pass 스케줄**: 전체 시퀀스를 여러 번 돌리며 피드백을 전파합니다.

## 피드백 게이트

$g_t = \sigma(G\,\mathrm{RMSNorm}(e_t))$

$a_t = s(e_t)\,\mathrm{RMSNorm}((U h_{t-1}) \odot g_t)$

$b_t = [e_t,\; e_t + \alpha a_t]$, $\alpha = 0.3$

두 RMSNorm은 공식 구현처럼 가중치가 없고 $\epsilon = 10^{-5}$입니다. $s(e_t)$는 $e_t$의 RMS로 피드백 벡터가 임베딩과 같은 스케일을 갖게 하며, gradient도 공식 구현처럼 detach하지 않고 흘립니다. 임베딩 스케일은 공식대로 1.0입니다($\sqrt{d}$ 배율 없음).

피드백은 문서 경계에서 0으로 만듭니다. 공식 규칙은 "이전 토큰이 EOS"이고, 여기에 packed 문서 경계를 표시하는 `<|begin_text|>` 위치에서도 0으로 만드는 규칙을 더했습니다. 위치 0도 항상 0입니다. pass 1은 피드백 모듈 자체를 건너뛰어 두 번째 스트림이 $e_t$ 그대로입니다.

## Prelude–Core–Coda, 무작위 초기 상태와 결합 주입

$X = \mathrm{Prelude}(B)$, $P = \mathrm{ln\_prelude}(X)$

Core는 prelude 출력이 아니라 무작위 초기 상태에서 시작합니다.

$s_0 \sim \mathrm{trunc\_normal}(0, \sqrt{2/(5d)}, \pm 3\sigma)$, $H^{(0)} = [s_0, s_0]$

prelude 정보는 매 core iteration의 결합 decay/주입으로만 들어갑니다(Parcae/Mamba식 이산화).

$\Delta t = \mathrm{softplus}(\theta_{\Delta t})$

$H \leftarrow H \odot \exp(-\Delta t \cdot e^{A_{\log}}) + \Delta t \cdot (P B^\top)$

$H^{(r+1)} = \mathrm{Core}(\mathrm{Inject}(H^{(r)}, P))$

decay와 주입 스케일이 같은 $\Delta t$로 결합돼 있어, 채널마다 "얼마나 잊고 얼마나 받을지"가 한 파라미터로 정해집니다. 초기값은 공식 체크포인트에서만 알 수 있어 우리 선택으로 $\Delta t = 0.1$, $A_{\log} = 0$에서 시작합니다(초기 decay $e^{-0.1} \approx 0.90$).

Readout은 공식 구조를 따릅니다. core 출력 스트림에 $C$ 행렬을 적용하고, 2-스트림 그대로 coda 블록(Dynamic HC 포함)을 통과시킨 뒤 스트림을 합산하고 `ln_f`를 한 번 적용합니다.

$h = \mathrm{ln\_f}(\sum_i \mathrm{Coda}(C H^{(T)})_i)$

최종 hidden $h$가 다음 위치 피드백의 원천이자 tied embedding head의 입력입니다.

초기 상태 시드는 공식 프로토콜을 따릅니다: `42 + 100003*update + 101*rank + 1009*pass_index`. 학습 스텝마다 새 상태를 보되, 평가(`update=0`)는 결정적입니다. 생성에서는 프롬프트 길이만큼 한 번 샘플링하고 토큰이 늘 때마다 한 열씩 확장해 이전 위치의 상태를 고정합니다.

## 블록 내부

블록은 공식대로 pre-norm만 씁니다(sandwich norm 아님). attention은 bias가 없고, 인접 쌍(interleaved) RoPE 뒤에 가중치 없는 QK RMSNorm을 적용합니다. MLP는 $\mathrm{proj}(\mathrm{relu}(\mathrm{fc}(x))^2 \cdot 0.5)$입니다. 여기에 우리 추가인 XSA(exclusive self attention)를 기본으로 켭니다. 각 head 출력에서 자기 value 벡터 방향 성분을 제거합니다.

$z = y - \frac{\langle y, v\rangle}{\lVert v\rVert^2} v$

## Dynamic Hyper-Connections

두 스트림은 모든 attention/MLP sublayer 앞뒤에서 Dynamic HC 라우터로 섞입니다. 계수 생성은 공식 파라미터화를 따릅니다. 스트림별 LayerNorm을 적용한 $Z$에 대해

$A = A_{\mathrm{static}} + \alpha_{\mathrm{scale}} \tanh(Z \Phi_\alpha)$, $A \in \mathbb{R}^{2 \times 3}$

$b = b_{\mathrm{static}} + \beta_{\mathrm{scale}} \tanh(Z \Phi_\beta)$, $b \in \mathbb{R}^2$

읽기는 $Y = A^\top H$($Y_0$가 sublayer 입력, $Y_1, Y_2$가 잔차 스트림), 쓰기는 $Y_{1:} + b_i \cdot \mathrm{update}$입니다. 정적 항과 스칼라 스케일 tanh 동적 항이 분리돼 있고, 계수는 스트림별로 생성됩니다.

초기화는 공식 체크포인트에서만 알 수 있어 우리 선택입니다. $A_{\mathrm{static}}$은 평균 읽기 + 항등 잔차, $b_{\mathrm{static}} = 1$, 동적 투영은 작은 값, 동적 스케일은 0.01에서 시작해 평범한 잔차 블록 근처에서 학습을 시작합니다.

수동 backward는 계수 생성 경로까지 포함합니다. $dA$, $db$를 모으고 $\tanh$와 LayerNorm을 거쳐 정적 항, 동적 투영, 스케일의 기울기를 구합니다. 수치 기울기 검사로 검증했습니다.

## Multi-pass 스케줄과 truncated backprop

학습은 7번의 K=2 스텝과 1번의 K=3 스텝을 반복합니다. pass 1은 피드백이 0이고, pass $k > 1$은 pass $k-1$의 최종 hidden을 한 칸 밀어 피드백으로 받습니다. loss는 pass 2부터 적용하므로 pass 1은 피드백 경로의 gradient로만 모양이 잡힙니다. Core 반복의 backward는 마지막 4회로 자릅니다(truncated). 경계 상태는 detach하되 주입 경로($P$, $B$, $\Delta t$, $A_{\log}$)는 살아 있어 Prelude도 gradient를 받습니다.

추론 생성은 full recompute입니다. 새 토큰마다 전체 접두사를 모든 pass로 다시 돌리므로 위치 $t$는 항상 학습 때와 같은 피드백을 받습니다. KV 캐시는 pass별로 따로 필요해 아직 넣지 않았습니다.

## 0.1B 설정과 파라미터 수

공식 113M 설정($d=1024$, vocab 32,768, stage depth 2, core depth 8)에서 vocab만 한국어 16,384로 줄인 기본값입니다.

| 항목 | 값 |
|---|---|
| vocab | 16,384 |
| embed_dim | 1,024 |
| heads | 8 (head_dim 128) |
| (prelude, core, coda) | (2, 2, 2) |
| MLP hidden | 4,096 ($4d$) |
| core iterations $T$ | 8 |
| feedback strength | 0.3 |
| norm eps | $10^{-5}$ |

파라미터 계산은 다음과 같습니다.

- 임베딩: $16384 \times 1024 = 16{,}777{,}216$
- 블록 1개: attention $4 \cdot 1024^2 = 4{,}194{,}304$, MLP $2 \cdot 1024 \cdot 4096 = 8{,}388{,}608$, norm 2,048, Dynamic HC 라우터 2개 12,308 → 합계 12,597,268
- 블록 6개(prelude/core/coda 각 2): 75,583,608
- 피드백 게이트 $2 \cdot 1024^2 = 2{,}097{,}152$, 주입 $B$와 $\Delta t$·$A_{\log}$ 1,050,624, readout $C$ 1,048,576, `ln_prelude`·`ln_f` 2,048

총합은 **96,559,224개(약 0.0966B)**입니다.

## PyTorch 미러와 가중치 변환

학습은 Kaggle GPU에서 PyTorch로 합니다(`torch_impl/`). 구조·파라미터 이름·수식은 hcrot와 동일하고, Linear 가중치 레이아웃만 다릅니다(PyTorch `(out, in)`, hcrot `(in, out)`). 공식 레이아웃으로 저장하는 파라미터(주입 $B$, 라우터 동적 투영)는 전치하지 않습니다. `torch_impl/convert.py`가 변환해 npz로 내보내고, 같은 가중치와 같은 초기 상태에서 두 구현의 logits와 전 파라미터 gradient가 일치하는지 테스트로 고정했습니다.

데이터는 `eliceai/korean-fineweb-edu-demo`(FineWeb-Edu 한국어 번역, 약 9.5B 토큰)를 스트리밍해 토큰 예산만큼만 샤드로 만듭니다. 토크나이저는 hcrot와 같은 특수 토큰 8개를 예약한 16,384 BPE입니다. 학습 배치는 겹치지 않는 블록의 epoch 순열이라 토큰이 epoch당 정확히 한 번씩 나오고, 체크포인트에는 설정 지문(fingerprint)이 들어 있어 다른 구조·데이터 순서로 재개하는 것을 거부합니다.

## Kaggle 학습 계획

공식 core depth $T = 8$을 유지하면 연산량이 이전 $T = 4$ 설정보다 약 1.7배 늘어납니다. pass당 블록 적용은 prelude 2 + core $8 \times 2$ + coda 2 = 20회, 평균 pass 2.125회라 토큰당 약 42.5 블록-토큰입니다. forward 약 1.2 GFLOP/token, 학습(forward+backward) 약 3.5 GFLOP/token으로 추정합니다(attention 항 포함, 근사).

T4 x2의 fp16 peak는 합쳐 약 130 TFLOPS입니다. T4는 Turing이라 bf16 텐서 코어가 없어 fp16 + GradScaler를 씁니다(Ampere 이상에서는 bf16).

첫 실측(2026-12-25, 최적화 전)은 **2,762 tokens/s**였습니다. 1B 토큰이면 약 100시간으로, 주 30 GPU시간 쿼터로는 감당이 안 돼 실행을 취소하고 아래 최적화를 적용했습니다.

- attention을 수동 scores/softmax에서 SDPA(fused)로 교체(XSA 투영 제거는 그대로)
- loss에 쓰이지 않는 pass 1의 vocab head와 cross-entropy 버퍼를 건너뜀
- core 초기 상태를 CPU가 아닌 GPU에서 샘플링
- Dynamic HC 라우터 계수를 sublayer당 한 번만 계산(기존 2회)
- RMSNorm/LayerNorm을 fp32로 실행해 AMP dtype 불일치 경고와 비융합 경로 제거
- RoPE 테이블 캐시, DDP buffer broadcast 비활성화
- `torch.compile` 기본 on(실패 시 eager로 자동 폴백)
- 호스트 동기화 제거(loss는 로깅 시점에만 변환), 타 rank 블록은 materialize 없이 skip, pinned memory 비동기 전송

1차 최적화 후 실측(2026-12-25, batch 16/GPU × grad accum 2, gradient checkpointing on)은 **3,289 tokens/s**였습니다. batch 32 × accum 1은 T4 16GB에서 OOM이라 기본값을 16 × 2로 되돌렸습니다. 토큰당 학습 연산은 truncated backprop(마지막 4 core iteration만 backward)을 반영하면 약 2.5 GFLOP, gradient checkpointing 재계산까지 약 3.1 GFLOP으로 추정합니다. 3,289 tokens/s는 합산 약 8~10 TFLOPS, T4 x2 fp16 peak(약 130 TFLOPS) 대비 MFU 약 6~8%입니다. GEMM 자체보다 작은 커널·elementwise·동기화 오버헤드가 지배적이라는 뜻이라 2차 최적화를 적용했습니다.

- core 초기 상태를 컴파일 영역 밖에서 샘플링(Dynamo graph break 제거), `torch.compiler.disable` 병행
- DDP `no_sync`: grad accum 중간 micro-step에서는 gradient all-reduce(약 386MB) 생략
- 주입 항 $\Delta t (P B^\top)$를 pass당 1회만 계산(기존 core iteration마다 8회)
- 잔차 스트림을 AMP dtype(fp16)으로 유지: 임베딩 fp32 출력이 스트림 elementwise 연산을 전부 fp32로 승격시키고 있었습니다
- Dynamic HC 라우팅을 batched matmul에서 stream별 multiply-add로, 계수 dtype을 스트림에 맞춤
- cuDNN benchmark on, float32 matmul precision high(TF32는 Ampere 이상에서만 유효)

벤치마크 매트릭스(노트북 셀)로 아래 조합을 비교하세요. gradient checkpointing을 끄면 재계산(약 20% 연산)이 사라지지만, 유지되는 activation이 batch 16에서 대략 12GB 수준으로 추정돼 OOM 가능성이 큽니다. batch 8 × accum 4는 그 절반이라 들어갈 가능성이 있습니다.

| 조합 | batch/GPU | accum | checkpointing | compile |
|---|---|---|---|---|
| A (기본) | 16 | 2 | on | default |
| B | 16 | 2 | off | default |
| C | 8 | 4 | off | default |
| D | 16 | 2 | on | off |
| E | 16 | 2 | on | reduce-overhead |

`reduce-overhead`(CUDA graphs)는 shape이 고정이고 초기 상태 샘플링을 그래프 밖으로 뺐지만, DDP gradient buffer 캡처와 충돌할 수 있어 벤치마크에서 확인 후에만 쓰세요. 1B 토큰을 주간 쿼터 30시간 안에 넣으려면 약 9,300 tokens/s 이상이 필요합니다.

- 1B 토큰(약 10 tokens/parameter): 실측 처리량으로 다시 계산해야 합니다.
- 처리량이 추정 하한에 가까우면 토큰 예산을 줄이는 편이 낫습니다. 단, 예산이 LR 스케줄 지평을 정하므로 학습 초반에 결정해야 합니다.
- $T$를 줄이면 처리량은 늘지만 공식 구조에서 멀어집니다. 기본값은 공식대로 8로 두고, 조정은 실측 뒤에 합니다.

유효 배치 32,768 토큰(16/GPU × grad accum 2 × 2 GPU × seq 512)이면 1B 토큰은 30,518 스텝입니다. 체크포인트는 500 스텝마다 원자적으로 저장합니다. 세션이 끝나면 `/kaggle/working`이 초기화되므로, 닫기 전에 체크포인트를 Dataset으로 저장하거나 다운로드해야 합니다. 토크나이저와 데이터 샤드(약 2GB)는 첫 준비 후 Kaggle Dataset으로 저장해 두세요. 다음 세션에서 그 Dataset을 Add Input으로 붙이면 노트북 설정 셀이 `/kaggle/input` 아래 캐시(`metadata.json` + `train_*.bin`/`val_*.bin` + `tokenizer-recurloop.json`)를 자동으로 찾아 읽기 전용으로 재사용하고, 데이터 준비 셀을 건너뜁니다. 캐시가 없으면 기존처럼 `/kaggle/working`에 새로 준비합니다.

## 사전학습 결과와 SFT

사전학습은 2026-12-26에 완료됐습니다. 최종 설정은 batch 8/GPU × grad accum 4, $T = 4$, gradient checkpointing off였고, 실측 처리량은 약 11,959 tokens/s, 1B 토큰 학습에 세션 2개(약 24시간)가 걸렸습니다. 최종 val log ppl은 step 30,500에서 **3.3368**입니다. 생성 샘플은 한국어 문장 형태가 자연스럽고 반복 루프가 크게 줄었지만, 사실 정확도는 낮고 질문에 답하기보다 비슷한 텍스트를 이어 쓰는 사전학습 모델의 동작을 보였습니다.

SFT는 `torch_impl/sft.py`가 담당합니다. 데이터는 KULLM-v2(`nlpai-lab/kullm-v2`, 152,630건) 전체를 스트리밍해 seq 512에 맞는 예시를 모두 수집합니다(Huginn 때는 29,488건만 썼습니다). 형식은 사전학습 토크나이저에 예약된 특수 토큰을 그대로 씁니다.

`<|begin_text|><|system|>{system}<|user|>{instruction}[\n{input}]<|assistant|>{output}<|end|>`

loss는 assistant 구간(output + `<|end|>`)에만 적용하고 prompt는 가중치 0입니다. held-out 512건을 검증으로 분리해 학습에 쓰지 않으며, 검증 최고 체크포인트(`sft-best.pt`)와 재개용 최신 체크포인트(`sft-latest.pt`)를 따로 저장합니다. 학습 예시는 epoch당 정확히 한 번씩 나오고(rank·micro-step이 겹치지 않는 조각을 나눠 가짐), 마지막 부분 배치는 예시를 반복하지 않고 가중치 0인 패딩 행으로 채웁니다. supervised 토큰이 없는 배치는 loss를 건너뛰어 NaN을 막습니다.

실행은 `notebooks/recurloop-sft-kaggle.ipynb`입니다. 사전학습과 같은 조합(batch 8 × grad accum 4, $T = 4$, checkpointing off), LR $10^{-4}$ cosine, 1 epoch 기준 약 2,385스텝, 실측 속도 기준 약 1.8시간으로 추정합니다. 노트북 마지막에는 Huginn과 같은 채팅 평가 12문항 셀이 있어 0/12였던 Huginn과 직접 비교할 수 있습니다.

SFT 결과(2026-12-27)는 best val log ppl 2.4975, 채팅 평가 약 1/12였습니다. 답변 형식과 목록 구조는 배웠지만 사실·계산·추론은 여전히 틀려, 규모와 사전학습 토큰이 병목이라는 판단으로 연장 사전학습을 준비했습니다.

## 연장 사전학습 (phase 2: 합계 2B 토큰)

추가 1B 토큰을 학습해 합계 2B(약 20.7 tokens/parameter, Chinchilla 적정 수준)로 만드는 경로입니다. 실행은 같은 `notebooks/recurloop-kaggle.ipynb`이며 기본값이 phase 2로 바뀌어 있습니다.

- **데이터**: `prepare_shards(skip_tokens=...)`가 phase 1이 실제로 소비한 토큰 수(train 999,366,636 + val 1,000,560 = 1,000,367,196)만큼 문서 단위로 건너뛴 뒤 새 문서로 train 1B + val 1M 샤드를 씁니다. 명목 예산 1B만 건너뛰면 phase 1이 배치 단위로 초과 소비한 약 367k 토큰이 반복됩니다. metadata에 `skip_tokens`가 기록되고, skip이 다른 샤드(phase 1 샤드 포함)는 재사용이 거부됩니다. 노트북 캐시 감지도 skip이 일치하는 phase 2 캐시만 데이터로 씁니다. phase 1 샤드·metadata를 Dataset으로 저장하지 않았어도 됩니다. metadata가 없으면 경고만 출력하고 로그로 검증된 `SKIP_TOKENS` 값을 그대로 쓰며, smoke 테스트의 작은 metadata는 무시합니다. 약 1B 규모의 phase 1 metadata가 있을 때만 총합 일치를 assert로 검증합니다. 스트림 순서와 문서 필터가 phase 1과 같아야 경계가 맞습니다.
- **토크나이저**: phase 1 것을 재사용해야 하며, 없으면 오류로 멈춥니다(새로 학습하면 토큰 스트림과 임베딩이 어긋납니다). 설정 셀은 같은 세션의 `/kaggle/working/data/tokenizer-recurloop.json`을 먼저 찾고, 없으면 `/kaggle/input` 아래 Dataset에서 찾습니다.
- **초기화**: `--continued --init-checkpoint`로 phase 1 `latest.pt`에서 가중치와 optimizer를 가져옵니다. 체크포인트도 `/kaggle/working/checkpoints/`의 phase 1·phase 2 경로를 먼저 보고, 없으면 `/kaggle/input`에서 찾습니다. phase 1 fingerprint와 정확히 일치해야 하고, phase 2 체크포인트는 fingerprint가 달라 서로 재개할 수 없습니다. 출력 폴더는 phase 2 전용(`recurloop-ko-phase2`)으로 분리합니다. phase 2 체크포인트에서 재개하는 세션은 phase 1 체크포인트를 다시 붙이지 않아도 됩니다(재개 경로에서는 init 체크포인트를 읽지 않습니다). 세션을 닫기 전에는 `recurloop-ko-phase2/latest.pt` 경로를 유지한 체크포인트, phase 2 샤드 캐시, 샤드 폴더 밖에 있는 `tokenizer-recurloop.json`을 함께 Dataset으로 저장해야 다음 세션이 데이터 준비와 토크나이저 탐색을 건너뜁니다.
- **LR 재시작**: 원래 peak $6 \times 10^{-4}$의 40%인 $2.4 \times 10^{-4}$로 warmup 500스텝 후 추가 30,518스텝 동안 cosine으로 $2.4 \times 10^{-5}$까지 내립니다. `--lr-restart-fraction`은 0.3–0.5 범위만 허용합니다.
- **exactly-once 상한**: 토큰 예산에서 유도한 스텝이 샤드의 미사용 블록 수를 넘으면(val 토큰과 샤드 꼬리 때문) 학습이 지평을 그만큼 줄여 꼬리에서 데이터가 반복되지 않게 합니다.
- **시간**: 추가 1B / 11,959 tokens/s = 순수 학습 약 23.2시간. 12시간 세션 2개가 필요하고, 데이터 준비(건너뛰는 1B 토큰도 토크나이즈함)까지 넣으면 빠듯합니다. 준비 셀만 CPU 세션에서 돌려 Dataset으로 저장하면 GPU 쿼터를 아낄 수 있습니다. 주간 쿼터 약 30시간 기준 phase 2 전체가 한 주 안에 들어갈 가능성이 큽니다.
- phase 2가 끝나면 SFT는 새 가중치로 다시 해야 합니다.

## 논문과의 차이 (남은 명시적 선택)

구조는 공식 수식을 따르지만, 아래는 공식 코드에서 확인할 수 없거나 규모에 맞춰 조정한 부분입니다. PyTorch 미러도 같은 선택을 쓰므로 두 구현끼리는 정확히 일치합니다.

- XSA는 논문에 없는 우리 추가입니다.
- 가중치 초기화(Takase식), 라우터 정적 항·동적 스케일 초기값, 주입 $\Delta t = 0.1$·$A_{\log} = 0$ 시작값은 공식 학습 코드가 없어 우리 선택입니다.
- RoPE base는 공식 체크포인트 버퍼(`freqs_cis`)에서 확인할 수 없어 50,000을 유지합니다. QK norm의 eps는 $10^{-6}$으로 고정했습니다.
- vocab 16,384, context 512는 한국어 데이터와 Kaggle 예산에 맞춘 계수 조정입니다(공식 113M은 vocab 32,768, context 2,048, 10B 토큰 학습).
- 피드백 경계는 공식의 이전 EOS 규칙에 `<|begin_text|>` 규칙을 더했습니다(packed 문서 경계).
- 생성은 pass별 KV 캐시 대신 full recompute입니다. 수식은 같고 속도만 다릅니다.

## 검증

- 수치 기울기: 피드백 게이트($G$, $U$, 입력 $e$ 포함), Dynamic HC 라우터(정적 항, 동적 투영, 스케일, LayerNorm, 입력, sublayer 출력), 주입($\Delta t$, $A_{\log}$, $B$, 입력, $P$), readout $C$.
- PyTorch 동등성: 같은 가중치·같은 초기 상태에서 logits 최대 오차와 전 파라미터 gradient 최대 오차를 테스트로 고정.
- MLX 패리티: 동일 가중치로 NumPy/MLX forward·backward 비교(Linux CPU MLX 기준).
- 성질: 인과성(마지막 토큰 변경이 이전 logits에 무영향), 피드백 마스크 0이면 같은 초기 상태에서 pass 2 = pass 1, 경계 마스크 규칙, state_dict 왕복, 변환 왕복, epoch exactly-once와 재개 위치.

## 코드

- `hcrot/layers/looped.py` — hcrot 모델(수동 backward, 생성)
- `torch_impl/model.py`, `torch_impl/data.py`, `torch_impl/train.py`, `torch_impl/sft.py`, `torch_impl/convert.py`
- `scripts/train_recurloop.py` — 데이터 준비 + 사전학습/SFT CLI(스모크 포함)
- `notebooks/recurloop-kaggle.ipynb` — Kaggle 사전학습
- `notebooks/recurloop-sft-kaggle.ipynb` — Kaggle SFT + 채팅 평가 12문항
- `notebooks/recurloop-inference.ipynb` — hcrot 추론(생성·채팅 형식)
- `tests/test_recurloop.py`, `tests/test_recurloop_torch.py`, `tests/test_recurloop_mlx.py`, `tests/test_recurloop_data.py`, `tests/test_recurloop_sft.py`

## Reference

- [Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/abs/2612.03907)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- eliceai/korean-fineweb-edu-demo (Hugging Face Datasets)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
