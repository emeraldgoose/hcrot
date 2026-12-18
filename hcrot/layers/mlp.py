import math
from typing import Dict, Optional, Tuple

from numpy.typing import NDArray

from .activation import SiLU
from .layer import Linear
from .module import Module


class SwiGLU(Module):
    """SwiGLU feed-forward network.

    ``down(silu(gate(x)) * up(x))`` 형태의 gated MLP로, Huginn의
    gated SiLU MLP에 해당한다. 세 Linear 모두 bias가 없다.

    Linear가 2개에서 3개로 늘어나므로, 파라미터 수를 기존
    4 * embed_dim MLP와 맞추기 위해 hidden_dim 기본값은
    ``2 * (4 * embed_dim) / 3``을 multiple_of의 배수로 올림한 값이다.
    """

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

    def extra_repr(self) -> str:
        return 'embed_dim={}, hidden_dim={}'.format(self.embed_dim, self.hidden_dim)
