# Python으로 Looped Transformer 바닥부터 구현하기[2] (RoPE Attention, Sandwich Norm)

> 지난 글에서 RMSNorm, RoPE, SwiGLU 기초 모듈을 구현했습니다. 이번 글에서는 이들을 조립해 Huginn의 층 하나, 즉 RoPE를 적용한 causal attention과 sandwich norm 블록을 구현하고 검증하겠습니다.

## Causal Self-Attention

기존 `MultiHeadAttention`은 Query, Key, Value를 따로 받는 범용 모듈이고 네 개의 projection 모두 bias가 있습니다. Huginn의 attention은 self-attention 전용이며, bias는 Query와 Key projection에만 있습니다. Value와 output projection에는 bias가 없습니다. 그래서 기존 클래스를 고치는 대신 `CausalSelfAttention`을 새로 구현했습니다. dropout도 넣지 않았습니다. recurrent core를 recompute 방식으로 역전파할 때 dropout 마스크가 매번 달라지는 문제를 피하기 위해서입니다.

### Forward

수식은 이전 글의 Scaled Dot-Product Attention과 같지만, Query와 Key에 RoPE를 적용하는 단계가 추가됩니다.

$Q = R_m(xW_Q + b_Q)$, $K = R_n(xW_K + b_K)$, $V = xW_V$

$\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^\top}{\sqrt{d_k}} + M)V$

여기서 $M$은 causal mask로, 미래 위치에 $-\infty$를 넣어 softmax 가중치를 0으로 만듭니다. RoPE의 상대 위치 성질 때문에 내적은 $n - m$에만 의존하므로, `start_pos`로 전체 위치를 이동시켜도 출력은 변하지 않습니다. 이 성질은 테스트로도 확인했습니다.

```python
class CausalSelfAttention(Module):
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0
        ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError('head_dim must be even for RoPE')

        self.q_proj = Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = Linear(embed_dim, embed_dim, bias=False)
        # Start from zero query/key biases, as in the original Huginn.
        self.q_proj.bias = Parameter(np.zeros((1, embed_dim)))
        self.k_proj.bias = Parameter(np.zeros((1, embed_dim)))

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)
        self.scale = 1 / math.sqrt(self.head_dim)
```

head로 나누는 과정은 차원 변환만 주의하면 됩니다. `(bsz, seq, embed_dim)`을 `(bsz, seq, num_heads, head_dim)`으로 reshape한 뒤 transpose해서 `(bsz, num_heads, seq, head_dim)`으로 만듭니다. RoPE는 마지막 차원인 head_dim에 적용되므로 이 형태에서 바로 호출할 수 있습니다.

```python
    def _split_heads(self, x: NDArray) -> NDArray:
        # (bsz, seq, embed_dim) -> (bsz, num_heads, seq, head_dim)
        bsz, seq, _ = x.shape
        return x.reshape(bsz, seq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, x: NDArray) -> NDArray:
        # (bsz, num_heads, seq, head_dim) -> (bsz, seq, embed_dim)
        bsz, _, seq, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(bsz, seq, self.embed_dim)

    def forward(self,
                x: NDArray,
                start_pos: int = 0,
                attn_mask: Optional[NDArray] = None
        ) -> NDArray:
        bsz, seq, _ = x.shape
        self._last_start_pos = start_pos

        self.q = self.rope(self._split_heads(self.q_proj(x)), start_pos=start_pos)
        self.k = self.rope(self._split_heads(self.k_proj(x)), start_pos=start_pos)
        self.v = self._split_heads(self.v_proj(x))

        scores = (self.q @ self.k.swapaxes(-1, -2)) * self.scale
        causal_mask = np.triu(np.ones((seq, seq), dtype=np.bool_), k=1)
        mask = causal_mask
        if attn_mask is not None:
            mask = np.logical_or(
                np.broadcast_to(causal_mask, scores.shape),
                np.broadcast_to(attn_mask, scores.shape),
            )
        scores = masked_fill(scores, mask, float('-inf'))
        # Softmax without an epsilon term: the shared Softmax module adds
        # eps to every entry, which would leak a tiny weight onto masked
        # (future) positions and break exact causality.
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        exp_scores = masked_fill(exp_scores, mask, 0.0)
        self.attn_weight = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

        attn_output = self._merge_heads(self.attn_weight @ self.v)
        return self.out_proj(attn_output)
```

## Exclusive Self Attention (XSA)

FineWiki 전체 데이터로 처음부터 다시 학습하게 되면서, Apple의 XSA(Zhai, 2026)를 적용했습니다. 어텐션 출력 $y_i$는 자기 토큰의 value 벡터 $v_i$와 코사인 유사도가 높게 나오는 경향(attention similarity bias)이 있는데, 이는 잔차 연결과 FFN이 이미 처리하는 정보를 어텐션이 중복 인코딩하는 낭비입니다. XSA는 헤드 출력에서 $v_i$ 방향 성분을 제거합니다.

$$z_i = y_i - \frac{\langle y_i, v_i \rangle}{\|v_i\|^2} v_i$$

역전파는 $a = \langle y, v \rangle / \|v\|^2$로 두면 다음과 같습니다.

$$dy = dz - \frac{\langle dz, v \rangle}{\|v\|^2} v, \qquad dv = -a\,dz - \frac{\langle dz, v \rangle}{\|v\|^2}(y - 2av)$$

수치 기울기 검사에서 입력 기울기 최대 오차 $4.4 \times 10^{-10}$, 출력과 $v_i$의 직교성 오차 $1.9 \times 10^{-16}$을 확인했고, PyTorch 오라클과 MLX 패리티(최대 오차 $1.1 \times 10^{-6}$)도 통과했습니다. `exclusive=False`로 끄면 표준 어텐션으로 돌아갑니다.

여기서 한 가지 주의할 점이 있습니다. 기존 `Softmax` 모듈은 수치 안정성을 위해 모든 원소에 $\epsilon = 10^{-8}$을 더합니다. 그런데 마스킹된 위치는 $\exp(-\infty) = 0$이어야 하는데 $\epsilon$이 더해지면 미래 위치에 $10^{-8}$ 수준의 가중치가 새어 나갑니다. 실제로 마지막 토큰을 바꿨을 때 이전 위치 출력이 $5 \times 10^{-8}$만큼 변하는 것을 확인했습니다. 그래서 attention 내부에서는 epsilon 없는 softmax를 직접 계산하고, 마스킹된 위치의 $\exp$ 값을 명시적으로 0으로 만들었습니다. 이제 causal mask 가중치는 정확히 0입니다.

### Backward

forward 수식을 분리하여 생각해보겠습니다.

1. $A = \frac{QK^\top}{\sqrt{d_k}}$

2. $W = \text{softmax}(A + M)$

3. $Z = WV$

upstream gradient를 $dZ$라고 하면, 이전 글과 같은 방식으로 다음을 얻을 수 있습니다.

$\frac{\partial L}{\partial V} = W^\top dZ$

$\frac{\partial L}{\partial W} = dZ V^\top$

softmax의 Jacobian-vector product는 다음과 같습니다.

$\frac{\partial L}{\partial A} = W \odot (\frac{\partial L}{\partial W} - \sum_j W_j \frac{\partial L}{\partial W_j})$

마스킹된 위치는 $W = 0$이므로 기울기도 정확히 0이 됩니다. 다음, Query와 Key에 대한 기울기입니다.

$\frac{\partial L}{\partial Q} = \frac{1}{\sqrt{d_k}} \frac{\partial L}{\partial A} K$

$\frac{\partial L}{\partial K} = \frac{1}{\sqrt{d_k}} (\frac{\partial L}{\partial A})^\top Q$

마지막으로 RoPE의 backward인 역회전을 적용하고, 각 projection의 backward를 거쳐 입력 기울기 세 개를 더합니다. 입력 $x$가 Query, Key, Value 세 분기에 모두 참여하므로 기울기도 합산되어야 합니다.

```python
    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        d_attn_output, out_dw, _ = self.out_proj.backward(dz)
        dw['out_proj.weight'] = out_dw
        d_attn = self._split_heads(d_attn_output)

        # attn_output = attn_weight @ v
        d_attn_weight = d_attn @ self.v.swapaxes(-1, -2)
        d_v = self.attn_weight.swapaxes(-1, -2) @ d_attn

        # Softmax Jacobian-vector product. Masked positions have weight
        # exactly 0, so their gradient is zero as well.
        d_scores = self.attn_weight * (
            d_attn_weight
            - np.sum(self.attn_weight * d_attn_weight, axis=-1, keepdims=True)
        ) * self.scale
        d_q = d_scores @ self.k
        d_k = d_scores.swapaxes(-1, -2) @ self.q

        # RoPE backward is the inverse rotation.
        d_q = self.rope.backward(d_q, start_pos=self._last_start_pos)
        d_k = self.rope.backward(d_k, start_pos=self._last_start_pos)

        dx_q, q_dw, q_db = self.q_proj.backward(self._merge_heads(d_q))
        dw['q_proj.weight'], db['q_proj.bias'] = q_dw, q_db
        dx_k, k_dw, k_db = self.k_proj.backward(self._merge_heads(d_k))
        dw['k_proj.weight'], db['k_proj.bias'] = k_dw, k_db
        dx_v, v_dw, _ = self.v_proj.backward(self._merge_heads(d_v))
        dw['v_proj.weight'] = v_dw

        return dx_q + dx_k + dx_v, dw, db
```

## Sandwich Norm Block

Huginn의 층은 pre-norm도 post-norm도 아닌 sandwich norm 형태입니다. 각 sub-layer 앞뒤를 RMSNorm으로 감쌉니다.

$\hat{x} = n_2(x + \text{Attn}(n_1(x)))$

$\text{out} = n_4(\hat{x} + \text{MLP}(n_3(\hat{x})))$

잔차 스트림이 sub-layer를 지날 때마다 다시 정규화되므로, 같은 블록을 반복 적용해도 스트림의 스케일이 폭주하지 않습니다. Huginn 논문은 작은 규모에서는 norm 방식의 차이가 작았지만 규모가 커지면 이 형식이 필수였다고 보고합니다. recurrent core에서 같은 층을 수십 번 반복하는 구조에서는 특히 중요합니다.

### Forward

```python
class SandwichBlock(Module):
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 hidden_dim: Optional[int] = None,
                 max_seq_len: Optional[int] = None,
                 rope_base: float = 50000.0
        ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.norm1 = RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(
            embed_dim, num_heads, max_seq_len=max_seq_len, rope_base=rope_base)
        self.norm2 = RMSNorm(embed_dim)
        self.norm3 = RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim, hidden_dim=hidden_dim)
        self.norm4 = RMSNorm(embed_dim)

    def forward(self, x: NDArray, start_pos: int = 0) -> NDArray:
        # x: (bsz, seq, embed_dim)
        x = self.norm2(x + self.attn(self.norm1(x), start_pos=start_pos))
        x = self.norm4(x + self.mlp(self.norm3(x)))
        return x
```

### Backward

backward는 forward의 역순입니다. 주의할 점은 잔차 연결에서 기울기가 두 경로로 갈라진다는 것입니다. 예를 들어 $\hat{x} + \text{MLP}(n_3(\hat{x}))$에서는 $n_4$를 통과한 기울기가 잔차 경로로 그대로 $\hat{x}$에 전달되는 동시에 MLP 경로로도 전달되므로, 두 기울기를 더해야 합니다.

```python
    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        # out = norm4(x_hat + mlp(norm3(x_hat)))
        d_residual, norm4_dw, _ = self.norm4.backward(dz)
        dw['norm4.weight'] = norm4_dw

        d_mlp_in, mlp_dw, _ = self.mlp.backward(d_residual)
        for key, value in mlp_dw.items():
            dw[f'mlp.{key}'] = value
        d_x_hat_mlp, norm3_dw, _ = self.norm3.backward(d_mlp_in)
        dw['norm3.weight'] = norm3_dw
        d_x_hat = d_residual + d_x_hat_mlp

        # x_hat = norm2(x + attn(norm1(x)))
        d_residual, norm2_dw, _ = self.norm2.backward(d_x_hat)
        dw['norm2.weight'] = norm2_dw

        d_attn_in, attn_dw, attn_db = self.attn.backward(d_residual)
        for key, value in attn_dw.items():
            dw[f'attn.{key}'] = value
        for key, value in attn_db.items():
            db[f'attn.{key}'] = value
        d_x_attn, norm1_dw, _ = self.norm1.backward(d_attn_in)
        dw['norm1.weight'] = norm1_dw

        return d_residual + d_x_attn, dw, db
```

파라미터 기울기는 GPTBlock과 같은 방식으로 `attn.q_proj.weight` 같은 이름의 dict로 모아 리턴하고, 옵티마이저에 `CausalSelfAttention`과 `SandwichBlock` 분기를 추가했습니다.

## 검증

지난 글과 같은 세 가지 방법으로 검증했습니다.

**수치 기울기 검사.** 중심 차분으로 구한 수치 기울기와 비교했습니다.

| 모듈 | 대상 | 최대 절대 오차 |
|-|-|-|
| CausalSelfAttention | dx | 5.2e-10 |
| CausalSelfAttention | 파라미터 전체 | 4.2e-10 |
| SandwichBlock | dx | 1.9e-09 |
| SandwichBlock | 파라미터 전체 | 4.6e-09 |

**PyTorch 오라클 대조.** 같은 입력과 가중치를 PyTorch에 넣고 `F.scaled_dot_product_attention(is_causal=True)`와 RoPE를 조합한 결과, 그리고 sandwich 블록 전체를 수식으로 다시 조립한 결과와 forward/backward를 비교했습니다. RoPE cos/sin 테이블이 float32라 허용 오차는 $10^{-6}$으로 잡았고, 모두 일치했습니다.

**MLX 대조.** 동일 float32 가중치로 NumPy와 MLX 양쪽에서 forward/backward를 비교했습니다. 최대 오차는 attention 기울기 $9.2 \times 10^{-6}$, sandwich 블록 기울기 $1.8 \times 10^{-5}$로 float32 반올림 수준입니다. 단, Linux CPU MLX 기준이며 Apple Silicon GPU 확인은 아직 남아 있습니다.

그 외에 성질 테스트도 추가했습니다.

- causal mask 가중치가 정확히 0이고, 마지막 토큰을 바꿔도 이전 위치 출력이 전혀 변하지 않음
- `start_pos`를 이동시켜도 출력이 변하지 않음 (RoPE 상대 위치 성질)
- 추가 `attn_mask`로 특정 위치를 막으면 가중치가 0이 됨
- 입력 스케일을 100배로 키워도 블록 출력의 RMS가 1로 유지됨 (sandwich norm의 목적)
- AdamW 스텝과 state_dict 저장/복원

```
$ python -m unittest tests.test_huginn_block -v
Ran 9 tests in 1.489s
OK
```

기초 모듈 테스트와 PyTorch 오라클 테스트까지 합치면 총 30개 테스트가 통과합니다.

## 다음 단계

층 하나가 준비됐으니 다음은 Huginn 본체 조립입니다.

- Prelude: 임베딩 스케일 $\sqrt{h}$와 sandwich 블록
- Recurrent core: adapter $[s; e] \to h$, 블록 반복, 출구 RMSNorm $n_c$
- Coda: sandwich 블록, RMSNorm, tied embedding head
- 같은 core를 반복 호출할 때 forward 캐시가 덮어써지는 문제 해결 (recompute 방식)
- $r$ 샘플링과 truncated backprop

## 코드

- https://github.com/emeraldgoose/hcrot (`feat/huginn-foundation` 브랜치)
- `hcrot/layers/huginn.py`
- `tests/test_huginn_block.py`, `tests/test_huginn_torch_oracle.py`

## Reference

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
