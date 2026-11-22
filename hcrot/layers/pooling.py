from typing import *

from numpy.typing import NDArray
from hcrot.backend import np

from .module import Module

def _pair(value):
    return (value, value) if isinstance(value, int) else tuple(value)

def _windows(x, kernel_size, stride, hout, wout):
    """Yield the strided view of every kernel offset, in row-major order."""
    kh, kw = kernel_size
    sh, sw = stride
    for i in range(kh):
        for j in range(kw):
            yield i, j, x[:, :, i:i + sh * (hout - 1) + 1:sh, j:j + sw * (wout - 1) + 1:sw]

class _Pool2d(Module):
    def __init__(self, kernel_size: Union[int, tuple], stride: Union[int, tuple] = None) -> None:
        super().__init__()
        self.input_shape = None
        self.kernel_size = _pair(kernel_size)
        self.stride = self.kernel_size if stride is None else _pair(stride)

    def _out_size(self, shape):
        _, _, hin, win = shape
        hout = (hin - self.kernel_size[0]) // self.stride[0] + 1
        wout = (win - self.kernel_size[1]) // self.stride[1] + 1
        return hout, wout

    def extra_repr(self) -> str:
        return 'kernel_size={}, stride={}'.format(self.kernel_size, self.stride)

class MaxPool2d(_Pool2d):
    def forward(self, x: NDArray) -> NDArray:
        # Vectorised over (batch, channel, out_h, out_w); only the kh*kw kernel
        # offsets are looped.  Ties go to the first element in row-major order.
        self.input_shape = tuple(x.shape)
        hout, wout = self._out_size(self.input_shape)
        stacked = np.stack([w for _, _, w in _windows(x, self.kernel_size, self.stride, hout, wout)], axis=0)
        self.argmax = np.argmax(stacked, axis=0)
        return np.max(stacked, axis=0)
    
    def backward(self, dz: NDArray) -> NDArray:
        hout, wout = dz.shape[2:]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        dx = np.zeros(self.input_shape)
        k = 0
        for i in range(kh):
            for j in range(kw):
                contrib = dz * (self.argmax == k)
                dx[:, :, i:i + sh * (hout - 1) + 1:sh, j:j + sw * (wout - 1) + 1:sw] += contrib
                k += 1
        return dx

class AvgPool2d(_Pool2d):
    def forward(self, x: NDArray) -> NDArray:
        self.input_shape = tuple(x.shape)
        hout, wout = self._out_size(self.input_shape)
        stacked = np.stack([w for _, _, w in _windows(x, self.kernel_size, self.stride, hout, wout)], axis=0)
        return np.mean(stacked, axis=0)

    def backward(self, dz: NDArray) -> NDArray:
        hout, wout = dz.shape[2:]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        dx = np.zeros(self.input_shape)
        contrib = dz / (kh * kw)
        for i in range(kh):
            for j in range(kw):
                dx[:, :, i:i + sh * (hout - 1) + 1:sh, j:j + sw * (wout - 1) + 1:sw] += contrib
        return dx