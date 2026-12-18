import math
from typing import Dict, Optional, Tuple

from numpy.typing import NDArray

from hcrot.backend import np
from hcrot.utils import masked_fill

from .layer import Linear
from .mlp import SwiGLU
from .module import Module, Parameter
from .norm import RMSNorm
from .rope import RotaryEmbedding


class CausalSelfAttention(Module):
    """Causal self-attention with RoPE, as used in Huginn.

    Only the query and key projections have biases; the value and
    output projections do not. RoPE is applied to queries and keys
    after splitting into heads. There is no dropout, which keeps the
    recurrent core deterministic under recompute-based backprop.
    """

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

        self.q = None
        self.k = None
        self.v = None
        self.attn_weight = None
        self._last_start_pos = 0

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
        # x: (bsz, seq, embed_dim). start_pos shifts the RoPE positions
        # of both queries and keys; without a KV cache the causal mask
        # only depends on relative positions.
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

    def extra_repr(self) -> str:
        return 'embed_dim={}, num_heads={}, head_dim={}'.format(
            self.embed_dim, self.num_heads, self.head_dim
        )


class SandwichBlock(Module):
    """One Huginn transformer layer with sandwich norm.

        x_hat = n2(x + Attn(n1(x)))
        out   = n4(x_hat + MLP(n3(x_hat)))

    The residual stream is renormalized after every sub-layer, which
    keeps its scale bounded when the block is applied recurrently.
    """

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

    def extra_repr(self) -> str:
        return 'embed_dim={}, num_heads={}'.format(self.embed_dim, self.num_heads)
