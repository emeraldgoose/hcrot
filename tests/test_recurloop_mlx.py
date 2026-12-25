"""MLX parity for Recurloop; skipped when mlx is not installed."""

import unittest

import numpy as np

try:
    import mlx.core  # noqa: F401
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from hcrot import layers
from hcrot.backend import set_backend


@unittest.skipUnless(HAS_MLX, 'mlx is not installed')
class TestRecurloopMLXParity(unittest.TestCase):
    def test_forward_backward_parity(self):
        rng = np.random.default_rng(5)
        config = dict(vocab_size=40, embed_dim=16, num_heads=4,
                      prelude_layers=1, core_layers=1, coda_layers=1,
                      hidden_dim=32, core_iterations=2)
        set_backend('numpy')
        model_np = layers.Recurloop(**config)
        state = model_np.state_dict()
        tokens = rng.integers(0, 40, (2, 6))
        logits_np = model_np(tokens, num_passes=2)
        dz = rng.standard_normal(logits_np.shape).astype(np.float32)
        dw_np, db_np = model_np.backward(dz)

        set_backend('mlx')
        try:
            model_mx = layers.Recurloop(**config)
            model_mx.load_state_dict(state)
            logits_mx = np.asarray(model_mx(tokens, num_passes=2))
            dw_mx, db_mx = model_mx.backward(dz)
        finally:
            set_backend('numpy')

        self.assertLess(float(np.max(np.abs(logits_np - logits_mx))), 1e-4)
        max_error = 0.0
        for name, grad in {**dw_np, **db_np}.items():
            other = dw_mx[name] if name in dw_mx else db_mx[name]
            max_error = max(max_error, float(np.max(np.abs(
                np.asarray(grad) - np.asarray(other)))))
        self.assertLess(max_error, 1e-4)


if __name__ == '__main__':
    unittest.main()
