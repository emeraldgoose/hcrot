"""Backend selection and a small NumPy-compatible dispatch layer.

Design
------
* **Host** code (notebooks, schedulers, data loaders) uses plain NumPy.
* **Compute** code (the layers) uses ``hcrot.backend.np`` which dispatches to
  NumPy or MLX.  ``set_backend`` chooses the *default compute backend*; a
  ``Module`` may pin its own backend (``Module.to_backend``) and the choice is
  propagated through a context variable (``use_backend``), so a NumPy model
  and an MLX model can live in the same process.
* ``Module.__call__`` / losses convert arrays at the boundary, so NumPy input
  produces NumPy output even when the layers compute with MLX.

MLX is imported lazily so installing hcrot does not require ``mlx``.
"""
from __future__ import annotations

import contextlib
import contextvars
import importlib
from typing import Any

import numpy as _np

_DEFAULT_BACKEND = "numpy"
_CTX_BACKEND: contextvars.ContextVar = contextvars.ContextVar("hcrot_backend", default=None)
_MLX = None


def _load_mlx():
    global _MLX
    if _MLX is None:
        try:
            _MLX = importlib.import_module("mlx.core")
        except ImportError as exc:
            raise ImportError(
                "The MLX backend requires the 'mlx' package "
                "(`pip install mlx` on Apple Silicon, `pip install 'mlx[cpu]'` on Linux)."
            ) from exc
    return _MLX


def _check_name(name: str) -> str:
    name = name.lower()
    if name not in {"numpy", "mlx"}:
        raise ValueError("backend must be either 'numpy' or 'mlx'")
    if name == "mlx":
        _load_mlx()
    return name


def set_backend(name: str) -> None:
    """Set the *default* compute backend (``'numpy'`` or ``'mlx'``)."""
    global _DEFAULT_BACKEND
    _DEFAULT_BACKEND = _check_name(name)


def get_backend() -> str:
    """Active compute backend: the innermost ``use_backend`` or the default."""
    return _CTX_BACKEND.get() or _DEFAULT_BACKEND


@contextlib.contextmanager
def use_backend(name: str):
    """Temporarily select the compute backend for the enclosed code."""
    token = _CTX_BACKEND.set(_check_name(name))
    try:
        yield
    finally:
        _CTX_BACKEND.reset(token)


# --------------------------------------------------------------------------
# array classification / conversion helpers
# --------------------------------------------------------------------------
def is_mlx_array(value: Any) -> bool:
    return type(value).__module__.startswith("mlx")


def is_numpy_array(value: Any) -> bool:
    return isinstance(value, (_np.ndarray, _np.generic))


def is_array(value: Any) -> bool:
    return is_numpy_array(value) or is_mlx_array(value)


def _contains_mlx(value: Any) -> bool:
    if is_mlx_array(value):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_mlx(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_mlx(item) for item in value.values())
    return False


def _kind_of(value: Any):
    if is_mlx_array(value):
        return "mlx"
    if is_numpy_array(value):
        return "numpy"
    if isinstance(value, (tuple, list)):
        values = value
    elif isinstance(value, dict):
        values = value.values()
    else:
        return None
    found = None
    for item in values:
        kind = _kind_of(item)
        if kind == "mlx":
            return "mlx"
        found = found or kind
    return found


def array_kind(*values: Any):
    """``'mlx'`` if any array is an MLX array, ``'numpy'`` if only NumPy
    arrays are present, otherwise ``None`` (python scalars, ``None`` ...)."""
    return _kind_of(list(values))


def convert_tree(value: Any, kind):
    """Convert every array in a (nested) container to ``kind``."""
    if kind is None:
        return value
    if isinstance(value, (tuple, list)):
        return type(value)(convert_tree(v, kind) for v in value)
    if isinstance(value, dict):
        return {k: convert_tree(v, kind) for k, v in value.items()}
    if kind == "numpy":
        return _np.asarray(value) if is_mlx_array(value) else value
    if kind == "mlx" and is_numpy_array(value):
        return _load_mlx().array(value)
    return value


def is_integer_dtype(dtype: Any) -> bool:
    s = str(dtype)
    return "int" in s


def is_float_dtype(dtype: Any) -> bool:
    return "float" in str(dtype)


def _convert(value: Any, mx):
    if isinstance(value, _np.ndarray) or isinstance(value, _np.generic):
        return mx.array(value)
    dtype_map = {
        _np.float16: getattr(mx, "float16", None),
        _np.float32: getattr(mx, "float32", None),
        _np.float64: getattr(mx, "float32", None),  # MLX has no float64 on GPU
        _np.int8: getattr(mx, "int8", None),
        _np.int16: getattr(mx, "int16", None),
        _np.int32: getattr(mx, "int32", None),
        _np.int64: getattr(mx, "int64", None),
        _np.uint8: getattr(mx, "uint8", None),
        _np.bool_: getattr(mx, "bool_", getattr(mx, "bool", None)),
        int: getattr(mx, "int32", None),
        float: getattr(mx, "float32", None),
        bool: getattr(mx, "bool_", getattr(mx, "bool", None)),
    }
    if isinstance(value, type) and value in dtype_map and dtype_map[value] is not None:
        return dtype_map[value]
    if isinstance(value, _np.dtype):
        return _convert(value.type, mx)
    if isinstance(value, tuple):
        return tuple(_convert(v, mx) for v in value)
    if isinstance(value, list):
        return [_convert(v, mx) for v in value]
    if isinstance(value, dict):
        return {k: _convert(v, mx) for k, v in value.items()}
    return value


def _use_mlx(*values: Any) -> bool:
    return get_backend() == "mlx" or any(_contains_mlx(v) for v in values)


# --------------------------------------------------------------------------
# numpy -> mlx name mapping and special implementations
# --------------------------------------------------------------------------
_NUMPY_TO_MLX = {
    "asarray": "array",
    "array": "array",
    "dot": "matmul",
    "product": "prod",
}

def _mlx_hstack(mx, tup):
    arrs = [mx.atleast_1d(a) for a in tup]
    return mx.concatenate(arrs, axis=0 if arrs[0].ndim == 1 else 1)


def _mlx_vstack(mx, tup):
    return mx.concatenate([mx.atleast_2d(a) for a in tup], axis=0)


# NumPy functions that exist in NumPy but not in MLX, re-implemented with MLX ops.
_MLX_IMPL = {"hstack": _mlx_hstack, "vstack": _mlx_vstack}

# Functions MLX lacks whose results are index-like; run them on the host.
_HOST_FALLBACK = {"nonzero", "argwhere", "flatnonzero", "unique", "array_split"}

_DTYPE_NAMES = {
    "bool_", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64", "bfloat16",
}
_MLX_ALIASES = {"ndarray": "array", "int_": "int32", "float_": "float32"}
_CONSTANTS = {"pi", "e", "inf", "nan", "newaxis"}


class _RandomProxy:
    def __getattr__(self, name: str):
        if get_backend() == "numpy":
            return getattr(_np.random, name)
        mx = _load_mlx()

        def _shape(size):
            if size is None:
                raise TypeError(f"MLX random.{name} requires size=... in hcrot")
            return (size,) if isinstance(size, int) else tuple(size)

        if name == "seed":
            return lambda seed: mx.random.seed(int(seed))
        if name in {"randn", "standard_normal"}:
            def randn(*shape, **kwargs):
                if name == "standard_normal" and len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                    shape = tuple(shape[0])
                return mx.random.normal(shape=tuple(shape), **kwargs)
            return randn
        if name == "normal":
            def normal(loc=0.0, scale=1.0, size=None, **kwargs):
                return mx.random.normal(shape=_shape(size)) * scale + loc
            return normal
        if name == "uniform":
            def uniform(low=0.0, high=1.0, size=None, **kwargs):
                return mx.random.uniform(low=low, high=high, shape=_shape(size), **kwargs)
            return uniform
        if name == "binomial":
            def binomial(n, p, size=None):
                if n != 1 or size is None:
                    raise NotImplementedError("MLX backend currently supports binomial(n=1, size=...) only")
                return (mx.random.uniform(shape=_shape(size)) < p).astype(mx.int32)
            return binomial
        if name == "choice":
            def choice(a, size: int, replace=None, p=None):
                if replace is None and p is None:
                    return a[mx.random.randint(0, len(a), (size,))]
                elif p is not None:
                    return a[mx.random.categorical(mx.log(p), num_samples=size)]
                return mx.random.permutation(a)[:size]
            return choice
        if name == "randint":
            def randint(low, high=None, size=None, **kwargs):
                if high is None:
                    low, high = 0, low
                return mx.random.randint(low, high, shape=_shape(size), **kwargs)
            return randint
        raise AttributeError(f"MLX random does not provide NumPy random.{name}")


class _AddProxy:
    """``np.add`` plus its ufunc methods, dispatched per call."""

    def __call__(self, x1, x2, out=None, where=True):
        if not _use_mlx(x1, x2):
            return _np.add(x1, x2, out=out, where=where)
        mx = _load_mlx()
        res = mx.add(_convert(x1, mx), _convert(x2, mx))
        if where is not True:
            base = out if out is not None else mx.zeros_like(res)
            res = mx.where(where, res, base)
        return res

    def __getattr__(self, name: str):
        if name == "at":
            def at(a, indices, b=1):
                # NumPy updates ``a`` in place; MLX arrays are immutable so the
                # updated array is returned.  Callers should use the return value.
                if _use_mlx(a, b):
                    mx = _load_mlx()
                    return _convert(a, mx).at[indices].add(_convert(b, mx))
                _np.add.at(a, indices, b)
                return a
            return at

        if name == "reduce":
            def reduce(array, axis=0, dtype=None, keepdims=False):
                if not _use_mlx(array):
                    return _np.add.reduce(array, axis=axis, dtype=dtype, keepdims=keepdims)
                mx = _load_mlx()
                res = mx.sum(_convert(array, mx), axis=axis, keepdims=keepdims)
                return res.astype(_convert(dtype, mx)) if dtype is not None else res
            return reduce

        if name == "accumulate":
            def accumulate(array, axis=0, dtype=None):
                if not _use_mlx(array):
                    return _np.add.accumulate(array, axis=axis, dtype=dtype)
                mx = _load_mlx()
                res = mx.cumsum(_convert(array, mx), axis=axis)
                return res.astype(_convert(dtype, mx)) if dtype is not None else res
            return accumulate

        if name == "outer":
            def outer(A, B):
                if not _use_mlx(A, B):
                    return _np.add.outer(A, B)
                mx = _load_mlx()
                A, B = _convert(A, mx), _convert(B, mx)
                return mx.add(mx.reshape(A, tuple(A.shape) + (1,) * B.ndim), B)
            return outer

        if name == "reduceat":
            def reduceat(array, indices, axis=0, dtype=None):
                if not _use_mlx(array):
                    return _np.add.reduceat(array, indices, axis=axis, dtype=dtype)
                mx = _load_mlx()
                array = _convert(array, mx)
                n = array.shape[axis]
                idx_list = [int(i) for i in (indices.tolist() if hasattr(indices, "tolist") else indices)]
                slices = []
                for i, start in enumerate(idx_list):
                    end = idx_list[i + 1] if i + 1 < len(idx_list) else n
                    if start >= end:
                        s = mx.take(array, mx.array([start]), axis=axis)
                    else:
                        s = mx.sum(mx.take(array, mx.arange(start, end), axis=axis), axis=axis, keepdims=True)
                    slices.append(s)
                res = mx.concatenate(slices, axis=axis)
                return res.astype(_convert(dtype, mx)) if dtype is not None else res
            return reduceat

        return getattr(_np.add, name)


class _NumpyCompat:
    """Dispatch common NumPy operations to MLX when MLX is selected/used."""
    random = _RandomProxy()
    add = _AddProxy()

    def __getattr__(self, name: str):
        # dtypes / constants follow the *active compute backend*.
        if name in _DTYPE_NAMES or name in _CONSTANTS or name in _MLX_ALIASES:
            if get_backend() == "mlx":
                mx = _load_mlx()
                return getattr(mx, _MLX_ALIASES.get(name, name))
            if name == "float_" and not hasattr(_np, "float_"):
                return _np.float64  # np.float_ was removed in NumPy 2.0
            if name == "int_" and not hasattr(_np, "int_"):
                return _np.int64
            return getattr(_np, name)

        def dispatched(*args, **kwargs):
            if not _use_mlx(args, kwargs):
                return getattr(_np, name)(*args, **kwargs)

            if name in _HOST_FALLBACK:
                host_args = convert_tree(args, "numpy")
                host_kwargs = convert_tree(kwargs, "numpy")
                return getattr(_np, name)(*host_args, **host_kwargs)

            mx = _load_mlx()
            if name in _MLX_IMPL:
                return _MLX_IMPL[name](mx, *(_convert(a, mx) for a in args), **_convert(kwargs, mx))
            fn = getattr(mx, _NUMPY_TO_MLX.get(name, name), None)
            if fn is None:
                raise NotImplementedError(
                    f"hcrot MLX backend does not yet implement numpy.{name}; "
                    "this operation needs an MLX-specific implementation in hcrot/backend.py."
                )
            args = tuple(_convert(arg, mx) for arg in args)
            kwargs = {key: _convert(value, mx) for key, value in kwargs.items()}
            return fn(*args, **kwargs)
        return dispatched

    @property
    def device(self):
        return get_backend()


np = _NumpyCompat()


def asarray(value: Any, dtype=None, backend: str | None = None):
    """Create an array on ``backend`` (default: the active compute backend)."""
    backend = backend or get_backend()
    if backend == "mlx":
        mx = _load_mlx()
        if is_mlx_array(value) and dtype is None:
            return value
        if dtype is not None:
            dtype = _convert(dtype, mx)
        return mx.array(value, dtype=dtype)
    if isinstance(value, _np.ndarray) and dtype is None:
        return value
    return _np.asarray(value, dtype=dtype)


def to_numpy(value: Any):
    """Explicitly copy an array to host NumPy (e.g. for plotting/serialization)."""
    return _np.asarray(value)


def eval(*values):
    """Evaluate pending MLX arrays; a no-op for NumPy."""
    if any(_contains_mlx(value) for value in values):
        _load_mlx().eval(*values)