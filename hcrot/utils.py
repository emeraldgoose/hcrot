from typing import *
from typing_extensions import *
import pickle, os, math

import numpy as _host_np
from numpy.typing import NDArray
from hcrot.backend import np

def one_hot_encoding(x: NDArray, y: NDArray) -> NDArray:
    # Functional (no in-place indexed assignment) so it works on MLX as well.
    y = np.reshape(y, (-1,))
    return (np.arange(x.shape[1])[None, :] == y[:, None]).astype(x.dtype)

def sigmoid(x: NDArray) -> NDArray:
    return 1 / (1 + np.exp(-x))

def softmax(x: NDArray, dim: Optional[int] = None):
    if dim == None:
        dim = _get_softmax_axis(x.ndim)
    sum_ = np.sum(np.exp(x), axis=dim)
    return np.exp(x) / np.expand_dims(sum_, axis=dim)

def _get_softmax_axis(ndim: int) -> int:
    return 0 if ndim in [0,1,3] else 1

def save(obj: Any, path: str) -> None:
    byte_string = pickle.dumps(obj)
    with open(path, mode='wb') as f:
        f.write(byte_string)

def load(path: str) -> Mapping[str, NDArray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found : {path}')
    
    with open(path, mode='rb') as f:
        return pickle.load(f)
    
def masked_fill(x, mask, fill_value):
    if x.ndim != mask.ndim:
        mask = np.broadcast_to(mask, x.shape)
    return np.where(mask, fill_value, x)

def _calculated_fan_in_and_fan_out(weight: NDArray) -> Tuple[int, int]:
    if weight.ndim < 2:
        raise ValueError('computed for weight dimension > 1')
    num_input_fmaps, num_output_fmaps = weight.shape[:2]
    receptive_field_size = 1
    for s in weight.shape[2:]:
        receptive_field_size *= s
    fan_in = num_input_fmaps * receptive_field_size
    fan_out = num_output_fmaps * receptive_field_size
    return fan_in, fan_out

def xavier_uniform_(weight: NDArray, gain: float = 1.0) -> NDArray:
    fan_in, fan_out = _calculated_fan_in_and_fan_out(weight)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    a = math.sqrt(3.0) * std
    return np.random.uniform(-a, a, tuple(weight.shape))

def _nearest_indices(n_in: int, n_out: int):
    # Index maps are tiny host constants, so they are computed with plain NumPy
    # (``linspace(endpoint=False)`` is not available in MLX).
    allocs = _host_np.linspace(0, n_in, n_out, endpoint=False)
    return _host_np.clip(_host_np.floor(allocs).astype(_host_np.int32), 0, n_in - 1)

def _out_size(n_in: int, scale_factor, size) -> int:
    return int(math.floor(n_in * scale_factor)) if scale_factor else int(size)

def interpolate(inputs: NDArray, scale_factor: Optional[int] = None, size: Optional[int] = None, mode: str = "nearest"):
    if mode != "nearest":
        raise ValueError(f"Not supported mode: {mode}")

    B, C, H_in, W_in = inputs.shape
    H_out = _out_size(H_in, scale_factor, size)
    W_out = _out_size(W_in, scale_factor, size)

    rows = _nearest_indices(H_in, H_out)
    cols = _nearest_indices(W_in, W_out)

    out = np.take(inputs, rows, axis=2)
    return np.take(out, cols, axis=3)

def interpolate_backward(dz: NDArray, origin_x: NDArray, mode: str = "nearest"):
    if mode != "nearest":
        raise ValueError(f"Not supported mode: {mode}")
    
    B, C, H_in, W_in = origin_x.shape
    H_out, W_out = dz.shape[2:]

    rows = _nearest_indices(H_in, H_out)
    cols = _nearest_indices(W_in, W_out)

    # Scatter-add expressed as two matmuls with one-hot selection matrices
    # (no in-place ``add.at``, so it is identical on NumPy and MLX).
    R = (_host_np.arange(H_in)[:, None] == rows[None, :]).astype(_host_np.float32)  # (H_in, H_out)
    Ct = (cols[:, None] == _host_np.arange(W_in)[None, :]).astype(_host_np.float32)  # (W_out, W_in)
    return np.matmul(np.matmul(R, dz), Ct)