# Python으로 Looped Transformer 바닥부터 구현하기[1] (RMSNorm, RoPE, SwiGLU)

> Looped Transformer(Huginn 구조)를 hcrot에 구현하려고 합니다. 기존 GPTBlock은 pre-norm LayerNorm + GELU + 학습형 위치 임베딩 조합이라, Huginn에 충실하게 가려면 RMSNorm, RoPE, gated SiLU MLP를 먼저 새로 구현해야 합니다. 이번 글에서는 이 기초 모듈들을 구현하고, 수치 기울기와 비교해 검증까지 해보겠습니다.

## Huginn

Huginn은 Geiping et al.이 제안한 recurrent-depth 모델입니다. Prelude가 입력을 잠재 벡터 $e$로 인코딩하고, 가중치를 공유하는 Recurrent Core를 $r$번 반복 적용한 뒤, Coda가 다음 토큰을 디코딩합니다.

$e = P(x)$

$s_0 \sim \mathcal{N}(0, \sigma^2 I)$

$s_i = R(e, s_{i-1})$

$p = C(s_r)$

층 내부 구조는 causal attention(RoPE 적용)과 gated SiLU MLP를 RMSNorm으로 감싸는 sandwich norm 형태입니다. 그래서 본체를 조립하기 전에 RMSNorm, RoPE, SwiGLU 세 모듈이 먼저 필요합니다. 세 모듈 모두 NumPy와 MLX 양쪽 백엔드에서 동작해야 하므로, 레이어 코드에서는 `import numpy` 대신 `from hcrot.backend import np`만 사용하고, MLX 배열이 immutable하다는 점을 고려해 in-place 인덱스 대입을 피했습니다.

## Linear (bias=False)

SwiGLU의 세 Linear와 Huginn의 adapter는 bias가 없습니다. 기존 `Linear`는 bias를 끌 수 없어서 `bias` 옵션을 추가했습니다. 기본값은 `True`라 기존 노트북 코드는 그대로 동작합니다.

### Forward

$y = xW$ (bias가 있는 경우 $y = xW + b$)

```python
class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(np.zeros((self.in_features, self.out_features)))
        self.bias = Parameter(np.zeros((1, self.out_features))) if bias else None
        self.X = None
        self.reset_parameters()

    def forward(self, x: NDArray) -> NDArray:
        self.X = x
        mat = np.matmul(x, self.weight)
        if self.bias is None:
            return mat
        return mat + self.bias
```

### Backward

기존 수식과 같지만, bias가 없으면 $db$를 `None`으로 리턴합니다. 옵티마이저에서도 `module.bias is not None`일 때만 업데이트하도록 수정했습니다.

$\frac{\partial L}{\partial W} = x^\top dz$

$\frac{\partial L}{\partial x} = dzW^\top$

```python
    def backward(self, dz: NDArray) -> Tuple[NDArray, NDArray, Optional[NDArray]]:
        dw = np.matmul(self.X.swapaxes(-1,-2), dz)
        if dw.ndim > 2:
            dw = np.sum(dw, axis=tuple(range(dw.ndim - 2)))
        db = None
        if self.bias is not None:
            db = np.sum(dz, axis=tuple(range(dz.ndim - 1)))
        dx = np.matmul(dz, self.weight.swapaxes(-1,-2))
        return dx, dw, db
```

기존 코드는 `dw.ndim == 3`일 때만 배치 차원을 합산했는데, 입력이 4차원 이상인 경우에도 동작하도록 일반화했습니다.

## RMSNorm

이전 글에서 구현한 LayerNorm은 평균을 빼고 분산으로 나누는 정규화였습니다. RMSNorm은 평균을 빼는 과정이 정말 필요한지 묻는 논문에서 제안된 방법으로, 입력의 RMS(root mean square)로 나누기만 합니다. 학습 파라미터는 스케일 $\gamma$뿐이고 bias($\beta$)가 없습니다. Huginn은 sandwich norm의 모든 norm과 core 출구 정규화에 RMSNorm을 사용합니다.

### Forward

RMSNorm의 수식은 다음과 같습니다.

$y = \frac{x}{\sqrt{\frac{1}{N}\sum x^2 + \epsilon}} * \gamma$

```python
class RMSNorm(Module):
    def __init__(self,
                 normalized_shape: Union[int, List, Tuple],
                 eps: float = 1e-6
        ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = Parameter(np.ones(self.normalized_shape))
        self.input = None
        self.x_hat = None
        self.inv_rms = None

    def forward(self, input: NDArray) -> NDArray:
        self.input = input
        dims = self._dims(input.ndim)
        # inv_rms: (..., 1) -- 1 / sqrt(mean(x^2) + eps)
        self.inv_rms = 1 / np.sqrt(np.mean(input ** 2, axis=dims, keepdims=True) + self.eps)
        self.x_hat = input * self.inv_rms
        return self.x_hat * self.weight
```

backward에서 다시 쓰기 위해 `x_hat`과 `inv_rms`를 저장해둡니다.

### Backward

먼저, 수식을 다음과 같이 분리하여 생각해보겠습니다.

1. $r = (\frac{1}{N}\sum x^2 + \epsilon)^{-\frac{1}{2}}$

2. $\hat{x} = xr$

3. $y = \gamma \hat{x}$

$\gamma$에 대한 기울기는 정규화 차원을 제외한 모든 차원에 대해 합산하면 됩니다.

$\frac{\partial L}{\partial \gamma} = \sum dz \cdot \hat{x}$

다음, $x$에 대한 기울기를 계산하겠습니다. $r$도 $x$의 함수이므로 두 경로의 기울기를 모두 더해야 합니다. upstream gradient에 $\gamma$를 곱한 값을 $g = dz \cdot \gamma$라고 하겠습니다.

$\frac{\partial r}{\partial x_j} = -\frac{1}{N}r^3 x_j$

$\frac{\partial L}{\partial x_j} = r g_j + \sum_i g_i x_i \frac{\partial r}{\partial x_j} = r g_j - \frac{r^3 x_j}{N}\sum_i g_i x_i$

$\hat{x} = xr$이므로 정리하면 다음과 같습니다.

$\frac{\partial L}{\partial x} = r(g - \hat{x} \cdot \text{mean}(g \hat{x}))$

LayerNorm의 backward보다 훨씬 단순합니다. 평균을 빼지 않기 때문에 평균과 분산에 대한 기울기를 따로 구할 필요가 없습니다.

```python
    def backward(self, dz: NDArray) -> Tuple[NDArray, NDArray, None]:
        dims = self._dims(dz.ndim)
        reduce_dims = tuple(range(dz.ndim - len(self.normalized_shape)))
        dw = np.sum(dz * self.x_hat, axis=reduce_dims) if reduce_dims else dz * self.x_hat

        grad_xhat = dz * self.weight
        # dx = inv_rms * (grad_xhat - x_hat * mean(grad_xhat * x_hat))
        dx = self.inv_rms * (
            grad_xhat - self.x_hat * np.mean(grad_xhat * self.x_hat, axis=dims, keepdims=True)
        )
        return dx, dw, None
```

bias가 없으므로 세 번째 리턴값은 `None`입니다. LayerNorm과 리턴 형식을 맞추기 위해 이렇게 했습니다.

## RoPE

기존 GPT 구현은 학습형 위치 임베딩을 토큰 임베딩에 더하는 방식이었습니다. RoPE(Rotary Position Embedding)는 위치 정보를 더하지 않고, Query와 Key 벡터를 위치에 비례하는 각도로 회전시키는 방법입니다. 학습 파라미터가 없습니다.

head_dim을 $d$라고 하면, 차원을 $d/2$개의 쌍으로 나누고 $i$번째 쌍을 위치 $m$에 대해 각도 $m\theta_i$만큼 회전시킵니다.

$\theta_i = \text{base}^{-\frac{2i}{d}}$, $i = 0, \dots, \frac{d}{2}-1$

쌍 $(a, b)$에 대한 회전은 다음과 같습니다.

$\begin{pmatrix} a' \\ b' \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix}$

Huginn 원본의 base는 50000입니다. base가 클수록 낮은 주파수 성분이 천천히 회전해서 긴 문맥에서 위치를 구분하기 쉬워집니다.

RoPE의 핵심 성질은 내적이 상대 위치에만 의존한다는 것입니다. 위치 $m$의 Query와 위치 $n$의 Key에 대해,

$\langle R_m q, R_n k \rangle = q^\top R_m^\top R_n k = q^\top R_{n-m} k$

회전 행렬의 전치가 역회전과 같기 때문에 절대 위치가 사라지고 $n - m$만 남습니다.

### Forward

구현은 half-split(rotate_half) 방식을 사용했습니다. 인접한 쌍 $(x_{2i}, x_{2i+1})$이 아니라 앞/뒤 절반의 쌍 $(x_i, x_{i+d/2})$을 회전시키는 방식으로, 차원의 순열만큼만 다릅니다. 이 방식에서는 회전을 다음처럼 쓸 수 있습니다.

$y = x \odot \cos + \text{rotate\_half}(x) \odot \sin$

여기서 $\text{rotate\_half}(x) = (-x_{d/2}, \dots, -x_{d-1}, x_0, \dots, x_{d/2-1})$이고, cos/sin 테이블은 앞/뒤 절반에 복제해서 사용합니다.

```python
class RotaryEmbedding(Module):
    def __init__(self,
                 head_dim: int,
                 max_seq_len: Optional[int] = None,
                 base: float = 50000.0
        ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError('head_dim must be even')
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        self._cos_cache = {}
        self._sin_cache = {}
        self._last_start_pos = 0

    def _cos_sin(self, seq_len: int, start_pos: int) -> Tuple[NDArray, NDArray]:
        if self.max_seq_len is not None and start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f'start_pos + seq_len ({start_pos + seq_len}) exceeds '
                f'max_seq_len ({self.max_seq_len})'
            )
        key = (seq_len, start_pos)
        if key not in self._cos_cache:
            # theta_i = base^(-2i / head_dim), i = 0 .. head_dim/2 - 1
            i = _host_np.arange(self.head_dim // 2, dtype=_host_np.float64)
            theta = self.base ** (-2 * i / self.head_dim)
            positions = _host_np.arange(start_pos, start_pos + seq_len, dtype=_host_np.float64)
            angles = positions[:, None] * theta[None, :]  # (seq_len, head_dim/2)
            # Half-split convention: duplicate cos/sin across both halves.
            cos = _host_np.concatenate([_host_np.cos(angles)] * 2, axis=-1)
            sin = _host_np.concatenate([_host_np.sin(angles)] * 2, axis=-1)
            self._cos_cache[key] = cos.astype(_host_np.float32)
            self._sin_cache[key] = sin.astype(_host_np.float32)
        return asarray(self._cos_cache[key]), asarray(self._sin_cache[key])
```

cos/sin 테이블을 백엔드 배열로 캐시하면 NumPy에서 만든 테이블을 MLX에서 쓰는 문제가 생깁니다. 그래서 테이블은 호스트(NumPy)에 두고 forward 때마다 `asarray`로 활성 백엔드에 변환합니다. 각도 계산은 float64로 하고 저장만 float32로 합니다.

`start_pos`는 KV cache를 쓸 때 이어지는 위치부터 회전시키기 위한 인자입니다. 지금은 캐시가 없지만, 나중에 붙일 것을 고려해 처음부터 넣어두었습니다.

```python
    @staticmethod
    def _rotate_half(x: NDArray) -> NDArray:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([-x2, x1], axis=-1)

    def forward(self, x: NDArray, start_pos: int = 0) -> NDArray:
        # x: (..., seq_len, head_dim)
        self._last_start_pos = start_pos
        return self._apply(x, start_pos, inverse=False)
```

### Backward

회전은 직교 변환이라 Jacobian이 회전 행렬 자체이고, 그 전치는 역회전($-\theta$)과 같습니다. 그래서 backward는 sin의 부호만 바꿔서 같은 연산을 적용하면 됩니다.

$\frac{\partial L}{\partial x} = R_m^\top dz = R_{-m} dz$

```python
    def _apply(self, x: NDArray, start_pos: int, inverse: bool) -> NDArray:
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f'last dimension ({x.shape[-1]}) must equal head_dim ({self.head_dim})'
            )
        seq_len = x.shape[-2]
        cos, sin = self._cos_sin(seq_len, start_pos)
        shape = (1,) * (x.ndim - 2) + (seq_len, self.head_dim)
        cos = np.reshape(cos, shape)
        sin = np.reshape(sin, shape)
        if inverse:
            sin = -sin
        return x * cos + self._rotate_half(x) * sin

    def backward(self, dz: NDArray, start_pos: Optional[int] = None) -> NDArray:
        # The transpose of a rotation is the inverse rotation (-theta).
        if start_pos is None:
            start_pos = self._last_start_pos
        return self._apply(dz, start_pos, inverse=True)
```

## SwiGLU

기존 FeedForward는 Linear -> GELU -> Linear 구조였습니다. SwiGLU는 게이트를 추가한 MLP로, 한쪽 분기에 SiLU를 적용해 다른 쪽 분기를 조절합니다. Huginn의 gated SiLU MLP가 이것입니다. SiLU 자체는 이미 구현되어 있습니다.

### Forward

수식은 다음과 같습니다. 세 Linear 모두 bias가 없습니다.

$\text{SwiGLU}(x) = (\text{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}})W_{\text{down}}$

$\text{SiLU}(x) = x \cdot \sigma(x)$

Linear가 2개에서 3개로 늘어나므로, 파라미터 수를 기존 $4d$ MLP와 맞추려면 hidden_dim을 줄여야 합니다. 기존 MLP의 파라미터 수는 $2 \cdot d \cdot 4d = 8d^2$이고, SwiGLU는 $3 \cdot d \cdot d_{\text{hidden}}$이므로 $d_{\text{hidden}} = \frac{8}{3}d$로 잡으면 같습니다. 구현에서는 $\frac{2(4d)}{3}$을 64의 배수로 올림한 값을 기본값으로 사용합니다. $d = 512$이면 $1365.33$을 올림해 $1408$이 되고, 파라미터 수는 $3 \cdot 512 \cdot 1408 = 2{,}162{,}688$개로 기존 $2{,}097{,}152$개와 비슷합니다.

```python
class SwiGLU(Module):
    def __init__(self,
                 embed_dim: int,
                 hidden_dim: Optional[int] = None,
                 multiple_of: int = 64
        ) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * embed_dim) / 3)
            hidden_dim = multiple_of * math.ceil(hidden_dim / multiple_of)
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.gate_proj = Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = Linear(hidden_dim, embed_dim, bias=False)
        self.actv = SiLU()
        self.gate = None
        self.up = None

    def forward(self, x: NDArray) -> NDArray:
        # x: (..., embed_dim)
        self.gate = self.actv(self.gate_proj(x))  # (..., hidden_dim)
        self.up = self.up_proj(x)                 # (..., hidden_dim)
        return self.down_proj(self.gate * self.up)
```

backward에서 곱셈의 기울기를 구하려면 양쪽 분기의 출력이 모두 필요하므로 `gate`와 `up`을 저장해둡니다.

### Backward

수식을 분리하여 생각해보겠습니다.

1. $g = \text{SiLU}(xW_{\text{gate}})$

2. $u = xW_{\text{up}}$

3. $h = g \odot u$

4. $y = hW_{\text{down}}$

먼저 down_proj의 backward로 $dh$를 구합니다. 다음, 곱셈 $h = g \odot u$에 대해 각 분기의 기울기는 상대쪽 값을 곱한 형태가 됩니다.

$\frac{\partial L}{\partial g} = dh \odot u$

$\frac{\partial L}{\partial u} = dh \odot g$

gate 분기는 SiLU의 backward를 한 번 더 통과해야 합니다. SiLU의 미분은 다음과 같습니다.

$\frac{\partial \text{SiLU}(x)}{\partial x} = \sigma(x) + x\sigma(x)(1 - \sigma(x))$

마지막으로 gate_proj와 up_proj의 backward에서 얻은 $dx$ 두 개를 더하면 입력에 대한 기울기가 됩니다. 입력 $x$가 두 분기에 모두 참여하므로 기울기도 합산되어야 합니다.

```python
    def backward(self, dz: NDArray) -> Tuple[NDArray, Dict[str, NDArray], Dict[str, NDArray]]:
        dw, db = {}, {}

        d_hidden, down_dw, _ = self.down_proj.backward(dz)
        dw['down_proj.weight'] = down_dw

        d_gate = self.actv.backward(d_hidden * self.up)
        d_up = d_hidden * self.gate

        dx_gate, gate_dw, _ = self.gate_proj.backward(d_gate)
        dw['gate_proj.weight'] = gate_dw

        dx_up, up_dw, _ = self.up_proj.backward(d_up)
        dw['up_proj.weight'] = up_dw

        return dx_gate + dx_up, dw, db
```

bias가 없으므로 `db`는 빈 dict입니다. 옵티마이저에서는 GPTBlock과 같은 방식으로 `dw` dict를 순회하며 업데이트하도록 분기를 추가했습니다.

## 검증

수동으로 구현한 backward가 맞는지 중심 차분(central difference)으로 구한 수치 기울기와 비교했습니다. 스칼라 손실 $L = \sum y \odot dz$에 대해 각 입력과 파라미터를 $\pm 10^{-6}$만큼 흔들어 기울기를 구하는 방식입니다.

```python
def numeric_grad(scalar_fn, arr, eps=1e-6):
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        original = arr[idx]
        arr[idx] = original + eps
        loss_plus = scalar_fn()
        arr[idx] = original - eps
        loss_minus = scalar_fn()
        arr[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
        it.iternext()
    return grad
```

결과는 다음과 같습니다. 모든 기울기가 수치 기울기와 $10^{-9}$ 이하의 오차로 일치했습니다.

| 모듈 | 대상 | 최대 절대 오차 |
|-|-|-|
| RMSNorm | dx | 5.7e-10 |
| RMSNorm | dweight | 2.8e-10 |
| RoPE | dx | 1.8e-09 |
| SwiGLU | dx | 3.0e-11 |
| SwiGLU | gate_proj.weight | 6.0e-11 |
| SwiGLU | up_proj.weight | 6.2e-11 |
| SwiGLU | down_proj.weight | 2.9e-11 |
| Linear(bias=False) | dx | 4.2e-10 |
| Linear(bias=False) | dweight | 3.3e-10 |

기울기 외에도 각 모듈의 성질을 테스트했습니다.

- RMSNorm: 양의 스케일을 곱해도 출력이 변하지 않고, 평균을 빼지 않으므로 출력 평균이 0이 아니며, weight가 1일 때 출력의 RMS가 1인지 확인
- RoPE: 회전 후 노름이 보존되는지, backward가 forward를 되돌리는지, $\langle R_7 q, R_3 k \rangle = \langle R_4 q, R_0 k \rangle$로 상대 위치 성질이 성립하는지, `start_pos`로 자른 결과가 전체 계산의 슬라이스와 같은지 확인
- SwiGLU: 기본 hidden_dim과 파라미터 수, bias가 없어 0 입력에 0이 출력되는지 확인
- 옵티마이저: 세 모듈 모두 단독으로 AdamW 스텝이 동작하고 파라미터가 실제로 바뀌는지, state_dict 저장/복원이 되는지 확인
- 기존 모듈 회귀: GPTBlock, LayerNorm, bias 있는 Linear가 여전히 동작하는지 확인

```
$ python -m unittest tests.test_huginn_foundation -v
Ran 14 tests in 0.184s
OK
```

수치 기울기는 forward 수식 자체가 틀렸을 경우를 잡지 못합니다. 잘못된 수식을 미분해도 수치 기울기와는 일치하기 때문입니다. 그래서 PyTorch를 오라클(oracle)로 쓰는 대조 테스트도 추가했습니다. 같은 입력과 가중치를 PyTorch에 넣고 autograd 결과와 forward/backward를 비교하는 방식입니다. RMSNorm은 `F.rms_norm`, SwiGLU는 `F.silu` 조합, Linear는 `F.linear`와 비교했고, RoPE는 cos/sin 테이블을 float64로 독립적으로 만들어 rotate_half 수식을 autograd로 미분했습니다. 주의할 점은 가중치 레이아웃 차이입니다. hcrot Linear는 (in, out), PyTorch는 (out, in)이라 전치가 필요합니다. RMSNorm -> SwiGLU -> 잔차로 이어지는 체인도 끝에서 끝까지 비교했는데, 이 방식은 이후 sandwich 블록과 recurrent core처럼 backward가 복잡해지는 단계에서 더 중요해집니다. PyTorch는 테스트 전용이라 hcrot 자체는 의존하지 않고, 설치되어 있지 않으면 해당 테스트는 skip됩니다.

```
$ python -m unittest tests.test_huginn_torch_oracle -v
Ran 5 tests in 1.535s
OK
```

한 가지 한계는 MLX 백엔드 검증입니다. 지금 작업 환경에는 MLX가 없어서 NumPy로만 검증했습니다. 새 코드는 백엔드 디스패치(`hcrot.backend.np`)만 사용하고 in-place 대입을 피했으므로 MLX에서도 동작할 것으로 보지만, 고정된 state_dict를 양쪽에 넣고 출력과 기울기가 일치하는지는 맥에서 따로 확인해야 합니다.

## 다음 단계

기초 모듈이 준비됐으니 다음은 이들을 조립하는 단계입니다.

- RoPE를 적용한 causal attention (q, k에만 bias)
- sandwich norm 블록: $x \to n_1 \to \text{Attn} \to +\text{잔차} \to n_2 \to n_3 \to \text{SwiGLU} \to +\text{잔차} \to n_4$
- prelude / recurrent core / coda 조립과 adapter $[s; e] \to h$
- 같은 core를 반복 호출할 때 forward 캐시가 덮어써지는 문제 해결 (recompute 방식)
- $r$ 샘플링과 truncated backprop

## 코드

- https://github.com/emeraldgoose/hcrot (`feat/huginn-foundation` 브랜치)
- `hcrot/layers/norm.py` (RMSNorm), `hcrot/layers/rope.py`, `hcrot/layers/mlp.py`
- `tests/test_huginn_foundation.py`, `tests/test_huginn_torch_oracle.py`

## Reference

- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

---

*이 문서는 Meta의 Muse Spark가 작성했습니다.*
