# Python으로 Recurloop Transformer 바닥부터 구현하기 (수직 루프 + 수평 피드백 + XSA)

> Huginn은 깊이 방향으로만 반복합니다. 같은 core를 여러 번 돌리고, 다음 토큰을 예측하면 정제된 상태는 버려집니다. Recurloop Transformer(Feng et al., arXiv:2612.03907)는 여기에 토큰 방향 루프를 더합니다. 위치 $t-1$의 최종 상태를 위치 $t$의 입력으로 되돌려 보내는 것입니다. 이번 글에서는 이 구조를 hcrot(NumPy/MLX, 수동 backward)에 구현하고, Kaggle GPU 학습용 PyTorch 미러와 가중치 변환까지 정리합니다.

## 왜 단순 결합은 실패하는가

논문의 출발점은 부정적 결과입니다. looped transformer에 cross-token 피드백을 그대로 붙이면 plain looped baseline보다 나빠집니다. 현재 토큰의 임베딩 $e_t$와 carried history $h_{t-1}$를 하나의 $d$차원 스트림에 눌러 넣으면 토큰 정체성이 훼손되기 때문입니다. 그래서 세 가지 장치가 들어갑니다.

1. **게이트 RMS 재스케일 피드백**: 현재 토큰이 history의 어떤 채널을 받을지 정합니다.
2. **비대칭 2-스트림**: 스트림 1은 손대지 않은 임베딩, 스트림 2만 피드백을 받습니다.
3. **주기적 multi-pass 스케줄**: 전체 시퀀스를 여러 번 돌리며 피드백을 전파합니다.

## 피드백 게이트

$g_t = \sigma(G\,\mathrm{RMSNorm}(e_t))$

$a_t = s(e_t)\,\mathrm{RMSNorm}((U h_{t-1}) \odot g_t)$

$b_t = [e_t,\; e_t + \alpha a_t]$, $\alpha = 0.3$

$s(e_t)$는 $e_t$의 RMS로, 피드백 벡터가 임베딩과 같은 스케일을 갖게 합니다. gradient는 $s(e_t)$를 상수(detached)로 취급합니다. 피드백은 시퀀스 시작과 문서 경계(`<|begin_text|>` 위치)에서 0으로 만듭니다.

## Prelude–Core–Coda와 Parcae decay

$X = \mathrm{Prelude}(B)$

$H^{(r+1)} = \mathrm{Core}(D \odot H^{(r)} + J(X))$

$h = \mathrm{Readout}(H^{(T)})$

$D$는 Parcae의 채널별 decay로, $D = \exp(-\mathrm{softplus}(\theta_D))$로 파라미터화해 $(0, 1)$ 안에 머물게 합니다. 초기값 $\theta_D = -2.2$이면 $D \approx 0.90$입니다. $J$는 입력 재주입 투영(Linear), Readout은 두 스트림의 softmax 가중합 뒤 공유 `ln_f`와 coda를 거칩니다. 최종 hidden $h$가 다음 위치 피드백의 원천이자 tied embedding head의 입력입니다.

attention은 Huginn에서 가져온 RoPE + sandwich norm 블록에 XSA(exclusive self attention)를 기본으로 켠 형태를 그대로 씁니다. 각 head 출력에서 자기 value 벡터 방향 성분을 제거합니다.

$z = y - \frac{\langle y, v\rangle}{\lVert v\rVert^2} v$

## Dynamic Hyper-Connections

두 스트림은 모든 attention/MLP sublayer 앞뒤에서 Dynamic HC로 섞입니다. 계수는 입력 의존적으로 생성됩니다.

$c = \alpha_{hc} \tanh(\Phi\,\mathrm{RMSNorm}(\mathrm{flatten}(H))) + b_{hc}$

$c$를 $\mathrm{pre}$(2), $\mathrm{post}$(2), $\mathrm{res}$(2×2)로 나눠 sublayer는 $u = \sum_i \mathrm{pre}_i H_i$를 읽고, 출력 $y$는 $H'_i = \sum_j \mathrm{res}_{ij} H_j + \mathrm{post}_i y$로 기록됩니다. 정적 기준값 $b_{hc}$는 항등 잔차 연결($\mathrm{pre} = [0.5, 0.5]$, $\mathrm{post} = [1, 1]$, $\mathrm{res} = I$)에서 시작합니다.

수동 backward는 계수 생성 경로까지 포함합니다. $d\mathrm{post}$, $d\mathrm{res}$, $d\mathrm{pre}$를 모으고 $\tanh$와 RMSNorm을 거쳐 $\Phi$, $\alpha_{hc}$, $b_{hc}$의 기울기를 구합니다. 수치 기울기 검사로 검증했습니다.

## Multi-pass 스케줄과 truncated backprop

학습은 7번의 K=2 스텝과 1번의 K=3 스텝을 반복합니다. pass 1은 피드백이 0이고, pass $k > 1$은 pass $k-1$의 최종 hidden을 한 칸 밀어 피드백으로 받습니다. loss는 pass 2부터 적용하므로 pass 1은 피드백 경로의 gradient로만 모양이 잡힙니다. Core 반복의 backward는 마지막 4회로 자릅니다(truncated). 경계 상태는 detach하되 입력 재주입 $J(X)$ 경로는 살아 있어 Prelude도 gradient를 받습니다.

추론 생성은 full recompute입니다. 새 토큰마다 전체 접두사를 모든 pass로 다시 돌리므로 위치 $t$는 항상 학습 때와 같은 피드백을 받습니다. KV 캐시는 pass별로 따로 필요해 아직 넣지 않았습니다.

## 0.1B 설정과 파라미터 수

Kaggle T4 x2 학습을 목표로 정한 기본값입니다.

| 항목 | 값 |
|---|---|
| vocab | 16,384 |
| embed_dim | 1,024 |
| heads | 16 |
| (prelude, core, coda) | (2, 2, 2) |
| MLP hidden | 2,816 |
| core iterations $T$ | 4 |
| feedback strength | 0.3 |

파라미터 계산은 다음과 같습니다.

- 임베딩: $16384 \times 1024 = 16{,}777{,}216$
- RecurBlock 1개: attention $4 \cdot 1024^2 + 2 \cdot 1024 = 4{,}196{,}352$, MLP $3 \cdot 1024 \cdot 2816 = 8{,}650{,}752$, norm 4,096, Dynamic HC 믹서 2개 32,816 → 합계 12,884,016
- SandwichBlock(coda) 1개: 12,851,200
- 피드백 게이트: $2 \cdot 1024^2 + 2 \cdot 1024 = 2{,}099{,}200$
- 주입 투영 $1024^2 = 1{,}048{,}576$, decay·readout·`ln_f` 3,074

총합은 **97,166,530개(약 0.097B)**입니다.

## PyTorch 미러와 가중치 변환

학습은 Kaggle GPU에서 PyTorch로 합니다(`torch_impl/`). 구조·파라미터 이름·수식은 hcrot와 동일하고, Linear 가중치 레이아웃만 다릅니다(PyTorch `(out, in)`, hcrot `(in, out)`). `torch_impl/convert.py`가 전치해 npz로 내보내고, 같은 가중치에서 두 구현의 logits와 전 파라미터 gradient가 일치하는지 테스트로 고정했습니다.

데이터는 `eliceai/korean-fineweb-edu-demo`(FineWeb-Edu 한국어 번역, 약 9.5B 토큰)를 스트리밍해 토큰 예산만큼만 샤드로 만듭니다. 토크나이저는 hcrot와 같은 특수 토큰 8개를 예약한 16,384 BPE입니다. 학습 배치는 겹치지 않는 블록의 epoch 순열이라 토큰이 epoch당 정확히 한 번씩 나오고, 체크포인트에는 설정 지문(fingerprint)이 들어 있어 다른 구조·데이터 순서로 재개하는 것을 거부합니다.

## Kaggle 학습 계획

연산량 추정: pass당 블록 적용은 prelude 2 + core $4 \times 2$ + coda 2 = 12회, 평균 pass 2.125회라 토큰당 약 25.5 블록-토큰입니다. forward 약 0.66 GFLOP/token, 학습(forward+backward) 약 2.1 GFLOP/token으로 추정합니다(attention 항 포함, 근사).

T4 x2의 fp16 peak는 합쳐 약 130 TFLOPS입니다. T4는 Turing이라 bf16 텐서 코어가 없어 fp16 + GradScaler를 씁니다(Ampere 이상에서는 bf16). 실효 MFU를 15–25%로 잡으면 처리량은 **초당 약 9,000–15,000 토큰**으로 추정됩니다. 이 추정은 실측이 아니며, 첫 세션에서 실제 tokens/s를 확인해야 합니다.

- 1B 토큰(약 10 tokens/parameter): 약 18–31시간. Kaggle 주 30 GPU시간·세션 12시간 제한 안에서 2–3 세션으로 나눠 돌리는 규모입니다.
- 2B 토큰: 약 37–62시간으로 주간 쿼터를 넘기 쉽습니다. 1B 결과를 보고 결정하는 편이 안전합니다.

유효 배치 32,768 토큰(16/GPU × grad accum 2 × 2 GPU × seq 512)이면 1B 토큰은 30,518 스텝입니다. 체크포인트는 500 스텝마다 원자적으로 저장합니다. 세션이 끝나면 `/kaggle/working`이 초기화되므로, 닫기 전에 체크포인트를 Dataset으로 저장하거나 다운로드해야 합니다. 토크나이저와 데이터 샤드(약 2GB)도 함께 저장해 두면 다음 세션에서 데이터 준비를 반복하지 않아도 됩니다.

## 논문과의 차이 (명시적 선택)

공식 코드(github.com/zgcagi/Recurloop)를 복사하지 않았고, 논문이 고정하지 않은 부분은 아래처럼 정했습니다. PyTorch 미러도 같은 선택을 쓰므로 두 구현끼리는 정확히 일치합니다.

- Dynamic HC 계수 생성은 Hyper-Connections 형태($\alpha \tanh(\Phi\,\mathrm{RMSNorm}(\cdot)) + b$)로 구현했습니다. 공식 구현의 세부 스케일링과 다를 수 있습니다.
- Readout은 두 스트림의 softmax 가중합 + 공유 `ln_f` + coda입니다.
- 입력 재주입 $J$는 스트림 공유 Linear이고, Core 초기 상태는 $H = X$입니다.
- HC 혼합 뒤 스트림별 sandwich RMSNorm을 적용합니다.
- $T = 4$로 논문의 큰 설정보다 작게 잡았습니다(Kaggle 연산 예산).

## 검증

- 수치 기울기: 피드백 게이트($G$, $U$, norm), Dynamic HC 믹서($\Phi$, $\alpha$, $b$, 입력, sublayer 출력), decay·readout 파라미터.
- PyTorch 동등성: 같은 가중치에서 logits 최대 오차와 전 파라미터 gradient 최대 오차를 테스트로 고정.
- MLX 패리티: 동일 가중치로 NumPy/MLX forward·backward 비교(Linux CPU MLX 기준).
- 성질: 인과성(마지막 토큰 변경이 이전 logits에 무영향), 피드백 마스크 0이면 pass 2 = pass 1, state_dict 왕복, 변환 왕복, epoch exactly-once와 재개 위치.

## 코드

- `hcrot/layers/looped.py` — hcrot 모델(수동 backward, 생성)
- `torch_impl/model.py`, `torch_impl/data.py`, `torch_impl/train.py`, `torch_impl/convert.py`
- `scripts/train_recurloop.py` — 데이터 준비 + 학습 CLI(스모크 포함)
- `notebooks/recurloop-kaggle.ipynb` — Kaggle 학습
- `notebooks/recurloop-inference.ipynb` — hcrot 추론(생성·채팅 형식)
- `tests/test_recurloop.py`, `tests/test_recurloop_torch.py`, `tests/test_recurloop_mlx.py`, `tests/test_recurloop_data.py`

## Reference

- [Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/abs/2612.03907)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- eliceai/korean-fineweb-edu-demo (Hugging Face Datasets)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
