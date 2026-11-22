from numpy.typing import NDArray
from hcrot.backend import (
    np, asarray, array_kind, get_backend, use_backend,
    is_integer_dtype, is_float_dtype,
)

from hcrot.utils import *

# Losses are not Modules and hold no parameters.  They compute on the backend
# of the arrays they are given (NumPy in -> NumPy math, MLX in -> MLX math), so
# user code that stays in NumPy never pays for host<->device conversion, and
# the gradient returned by ``backward`` has the same array type as the input.

class MSELoss:
    def __call__(self, y_pred: NDArray, y_true: NDArray):
        return self.forward(y_pred, y_true)

    def forward(self, y_pred: NDArray, y_true: NDArray) -> NDArray:
        self._backend = array_kind(y_pred, y_true) or get_backend()
        with use_backend(self._backend):
            self.y_pred = asarray(y_pred)
            self.y_true = asarray(y_true)
            self.B = self.y_pred.shape[0]

            if is_integer_dtype(self.y_true.dtype):
                self.enc = one_hot_encoding(self.y_pred, self.y_true)
                squared_errors = np.power(self.y_pred - self.enc, 2)
                return squared_errors.mean()
            elif is_float_dtype(self.y_true.dtype):
                squared_errors = np.power(self.y_pred - self.y_true, 2)
                return squared_errors.mean()
            else:
                raise TypeError(f"Not supported type: y_pred({self.y_pred.dtype}), y_true({self.y_true.dtype})")

    def backward(self) -> NDArray:
        with use_backend(self._backend):
            if is_integer_dtype(self.y_true.dtype):
                return 2 * (self.y_pred - self.enc) / self.y_pred.size
            elif is_float_dtype(self.y_true.dtype):
                return 2 * (self.y_pred - self.y_true) / self.y_pred.size
            else:
                raise TypeError()

class CrossEntropyLoss:
    def __init__(self, ignore_index: int = -100, reduction: str = "mean"):
        if reduction != "mean":
            raise NotImplementedError("Only reduction='mean' is supported")
        self.ignore_index = ignore_index
        self.reduction = reduction

    def __call__(self, input: NDArray, target: NDArray):
        return self.forward(input, target)

    def forward(self, input: NDArray, target: NDArray) -> NDArray:
        self._backend = array_kind(input, target) or get_backend()
        with use_backend(self._backend):
            input = asarray(input)
            target = asarray(target)

            if input.ndim == 3:
                batch, steps, vocab = input.shape
                logits = input.reshape(batch * steps, vocab)
                target = target.reshape(batch * steps)
            else:
                logits = input
                vocab = logits.shape[1]

            self.mask = target != self.ignore_index
            self.valid_count = np.sum(self.mask)
            # Avoid indexing with ignore_index (often -100).
            safe_target = np.where(self.mask, target, 0)

            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(shifted)
            self.probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            self.one_hot = np.eye(vocab, dtype=np.float32)[safe_target]
            selected = np.sum(self.probs * self.one_hot, axis=1)
            per_token_loss = -np.log(selected)
            loss = np.sum(per_token_loss * self.mask) / np.maximum(self.valid_count, 1)

            self.target = target
            self.safe_target = safe_target
            self.vocab_size = vocab
            return loss

    def backward(self) -> NDArray:
        # Functional one-hot construction avoids MLX's unsupported in-place
        # indexed updates (dlogits[row, target] -= 1).
        with use_backend(self._backend):
            grad = (self.probs - self.one_hot) * self.mask[:, None]
            return grad / np.maximum(self.valid_count, 1)