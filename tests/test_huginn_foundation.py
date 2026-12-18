"""Tests for the Huginn foundation modules (RMSNorm, RoPE, SwiGLU,
bias-free Linear).

Hand-written backward passes are checked against numerical gradients
from central differences. Run with:

    python -m unittest tests.test_huginn_foundation -v
"""

import unittest

import numpy as np

from hcrot import layers
from hcrot.backend import set_backend
from hcrot.layers import Parameter
from hcrot.optim import AdamW


def numeric_grad(scalar_fn, arr, eps=1e-6):
    """Numerical gradient of scalar_fn w.r.t. every element of arr."""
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


class FoundationTestCase(unittest.TestCase):
    def setUp(self):
        set_backend('numpy')
        self.rng = np.random.default_rng(42)

    def assert_grad_close(self, analytic, numeric):
        self.assertTrue(
            np.allclose(analytic, numeric, rtol=1e-5, atol=1e-6),
            f'max abs error: {np.max(np.abs(analytic - numeric))}',
        )


class TestRMSNorm(FoundationTestCase):
    def test_forward_backward_grad(self):
        norm = layers.RMSNorm(8)
        norm.weight = Parameter(self.rng.standard_normal(8))
        x = self.rng.standard_normal((2, 3, 8))
        dz = self.rng.standard_normal((2, 3, 8))

        y = norm(x)
        dx, dw, db = norm.backward(dz)
        self.assertIsNone(db)

        scalar = lambda: np.sum(norm(x) * dz)
        self.assert_grad_close(dx, numeric_grad(scalar, x))
        self.assert_grad_close(dw, numeric_grad(scalar, norm.weight))
        self.assertEqual(y.shape, x.shape)

    def test_scale_invariance_and_no_centering(self):
        norm = layers.RMSNorm(16)
        x = self.rng.standard_normal((4, 16)) + 3.0
        # Output is (nearly) invariant to positive scaling.
        self.assertTrue(np.allclose(norm(x), norm(10.0 * x), atol=1e-5))
        # No mean centering, so the output mean is not zero.
        self.assertGreater(np.max(np.abs(np.mean(norm(x), axis=-1))), 0.1)
        # With weight == 1, the RMS of the output is 1.
        rms = np.sqrt(np.mean(norm(x) ** 2, axis=-1))
        self.assertTrue(np.allclose(rms, 1.0, atol=1e-5))


class TestRotaryEmbedding(FoundationTestCase):
    def test_backward_grad(self):
        rope = layers.RotaryEmbedding(8, base=50000.0)
        x = self.rng.standard_normal((2, 4, 5, 8))
        dz = self.rng.standard_normal(x.shape)

        rope(x, start_pos=3)
        dx = rope.backward(dz)
        scalar = lambda: np.sum(rope(x, start_pos=3) * dz)
        self.assert_grad_close(dx, numeric_grad(scalar, x))

    def test_norm_preservation_and_inverse(self):
        rope = layers.RotaryEmbedding(16)
        x = self.rng.standard_normal((3, 7, 16))
        y = rope(x)
        self.assertTrue(np.allclose(
            np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1), atol=1e-5))
        # Backward is the inverse rotation, so it undoes forward.
        self.assertTrue(np.allclose(rope.backward(y), x, atol=1e-5))

    def test_relative_position_property(self):
        # <R_m q, R_n k> depends only on m - n, not absolute positions.
        rope = layers.RotaryEmbedding(8)
        q = self.rng.standard_normal(8)
        k = self.rng.standard_normal(8)

        def rotated(vec, pos):
            x = np.zeros((pos + 1, 8))
            x[pos] = vec
            return rope(x)[pos]

        dot_far = rotated(q, 7) @ rotated(k, 3)
        dot_near = rotated(q, 4) @ rotated(k, 0)
        self.assertAlmostEqual(dot_far, dot_near, places=5)

    def test_start_pos_matches_slice(self):
        rope = layers.RotaryEmbedding(8)
        x = self.rng.standard_normal((2, 6, 8))
        self.assertTrue(np.allclose(
            rope(x[:, 3:], start_pos=3), rope(x)[:, 3:], atol=1e-6))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            layers.RotaryEmbedding(7)
        rope = layers.RotaryEmbedding(8, max_seq_len=4)
        with self.assertRaises(ValueError):
            rope(np.zeros((1, 5, 8)))


class TestSwiGLU(FoundationTestCase):
    def test_forward_backward_grad(self):
        mlp = layers.SwiGLU(4, hidden_dim=6)
        x = self.rng.standard_normal((2, 3, 4))
        dz = self.rng.standard_normal((2, 3, 4))

        y = mlp(x)
        dx, dw, db = mlp.backward(dz)
        self.assertEqual(db, {})
        self.assertEqual(set(dw), {'gate_proj.weight', 'up_proj.weight', 'down_proj.weight'})

        scalar = lambda: np.sum(mlp(x) * dz)
        self.assert_grad_close(dx, numeric_grad(scalar, x))
        for name, param in mlp.named_parameters():
            self.assert_grad_close(dw[name], numeric_grad(scalar, param))
        self.assertEqual(y.shape, x.shape)

    def test_default_hidden_dim_and_param_count(self):
        mlp = layers.SwiGLU(512)
        # 2 * (4 * 512) / 3 = 1365.33, rounded up to a multiple of 64
        self.assertEqual(mlp.hidden_dim, 1408)
        num_params = sum(p.size for _, p in mlp.named_parameters())
        self.assertEqual(num_params, 3 * 512 * 1408)

    def test_zero_input_zero_output(self):
        mlp = layers.SwiGLU(8, hidden_dim=16)
        y = mlp(np.zeros((2, 8)))
        self.assertTrue(np.allclose(y, 0.0))


class TestLinearWithoutBias(FoundationTestCase):
    def test_forward_backward_grad(self):
        linear = layers.Linear(4, 3, bias=False)
        self.assertIsNone(linear.bias)
        x = self.rng.standard_normal((2, 5, 4))
        dz = self.rng.standard_normal((2, 5, 3))

        linear(x)
        dx, dw, db = linear.backward(dz)
        self.assertIsNone(db)

        scalar = lambda: np.sum(linear(x) * dz)
        self.assert_grad_close(dx, numeric_grad(scalar, x))
        self.assert_grad_close(dw, numeric_grad(scalar, linear.weight))
        self.assertEqual(list(linear.state_dict()), ['weight'])

    def test_bias_default_unchanged(self):
        linear = layers.Linear(4, 3)
        self.assertIsNotNone(linear.bias)
        x = self.rng.standard_normal((2, 4))
        linear(x)
        _, _, db = linear.backward(self.rng.standard_normal((2, 3)))
        self.assertEqual(db.shape, (3,))


class TestOptimizerAndStateDict(FoundationTestCase):
    def test_optimizer_step_on_each_module(self):
        for module in [
            layers.Sequential(layers.Linear(8, 8, bias=False)),
            layers.Sequential(layers.RMSNorm(8)),
            layers.Sequential(layers.SwiGLU(8, hidden_dim=16)),
        ]:
            before = {k: np.array(v) for k, v in module.named_parameters()}
            x = self.rng.standard_normal((3, 8))
            out = module(x)
            AdamW(module, lr_rate=1e-3).update(self.rng.standard_normal(out.shape))
            for name, param in module.named_parameters():
                self.assertFalse(np.allclose(before[name], param), name)

    def test_state_dict_roundtrip(self):
        model = layers.Sequential(layers.RMSNorm(8), layers.SwiGLU(8, hidden_dim=16))
        x = self.rng.standard_normal((2, 8))
        expected = model(x)

        restored = layers.Sequential(layers.RMSNorm(8), layers.SwiGLU(8, hidden_dim=16))
        restored.load_state_dict(model.state_dict())
        self.assertTrue(np.allclose(restored(x), expected))


if __name__ == '__main__':
    unittest.main()
