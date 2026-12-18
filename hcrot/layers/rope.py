from typing import Optional, Tuple

import numpy as _host_np
from numpy.typing import NDArray

from hcrot.backend import np, asarray

from .module import Module


class RotaryEmbedding(Module):
    """Rotary Position Embedding (RoPE).

    위치 임베딩을 입력에 더하는 대신, Query/Key 벡터를 위치에 비례하는
    각도로 회전시킨다. 학습 파라미터는 없다.

    구현은 half-split(rotate_half) 방식이다. head_dim을 앞/뒤 절반으로
    나누어 (x_i, x_{i + head_dim/2}) 쌍을 회전시키며, 이는 인접 쌍을
    회전시키는 방식과 차원의 순열만큼만 다르다.

    cos/sin 테이블은 호스트(NumPy)에 캐시하고 forward 때마다 활성
    백엔드로 변환하므로, 같은 모듈을 NumPy와 MLX 양쪽에서 사용할 수 있다.
    """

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
            # half-split 방식에서는 cos/sin을 앞/뒤 절반에 복제한다.
            cos = _host_np.concatenate([_host_np.cos(angles)] * 2, axis=-1)
            sin = _host_np.concatenate([_host_np.sin(angles)] * 2, axis=-1)
            self._cos_cache[key] = cos.astype(_host_np.float32)
            self._sin_cache[key] = sin.astype(_host_np.float32)
        return asarray(self._cos_cache[key]), asarray(self._sin_cache[key])

    @staticmethod
    def _rotate_half(x: NDArray) -> NDArray:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([-x2, x1], axis=-1)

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

    def forward(self, x: NDArray, start_pos: int = 0) -> NDArray:
        # x: (..., seq_len, head_dim)
        self._last_start_pos = start_pos
        return self._apply(x, start_pos, inverse=False)

    def backward(self, dz: NDArray, start_pos: Optional[int] = None) -> NDArray:
        # 회전 행렬의 전치는 역회전(-theta)과 같다.
        if start_pos is None:
            start_pos = self._last_start_pos
        return self._apply(dz, start_pos, inverse=True)

    def extra_repr(self) -> str:
        return 'head_dim={}, max_seq_len={}, base={}'.format(
            self.head_dim, self.max_seq_len, self.base
        )
