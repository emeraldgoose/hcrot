"""Tests for RoPE causal attention and the sandwich-norm block.

Hand-written backward passes are checked against numerical gradients
from central differences. Run with:

    python -m unittest tests.test_huginn_block -v
"""

import unittest

import numpy as np

from hcrot import layers
from hcrot.backend import set_backend
from hcrot.optim import AdamW
from tests.test_huginn_foundation import numeric_grad


class BlockTestCase(unittest.TestCase):
    def setUp(self):
        set_backend('numpy')
        self.rng = np.random.default_rng(123)

    def assert_grad_close(self, analytic, numeric):
        self.assertTrue(
            np.allclose(analytic, numeric, rtol=1e-5, atol=1e-6),
            f'max abs error: {np.max(np.abs(analytic - numeric))}',
        )

    def check_module_grad(self, module, x, dz, **forward_kwargs):
        y = module(x, **forward_kwargs)
        dx, dw, db = module.backward(dz)
        grads = {**dw, **db}
        scalar = lambda: np.sum(module(x, **forward_kwargs) * dz)
        self.assert_grad_close(dx, numeric_grad(scalar, x))
        for name, param in module.named_parameters():
            self.assert_grad_close(grads[name], numeric_grad(scalar, param))
        return y, dx, dw, db


class TestCausalSelfAttention(BlockTestCase):
    def test_forward_backward_grad(self):
        attn = layers.CausalSelfAttention(8, num_heads=2)
        x = self.rng.standard_normal((2, 4, 8))
        dz = self.rng.standard_normal(x.shape)
        _, _, dw, db = self.check_module_grad(attn, x, dz)
        # Only query/key projections have biases.
        self.assertEqual(sorted(db), ['k_proj.bias', 'q_proj.bias'])
        self.assertEqual(
            sorted(dw),
            ['k_proj.weight', 'out_proj.weight', 'q_proj.weight', 'v_proj.weight'],
        )

    def test_forward_backward_grad_with_start_pos(self):
        attn = layers.CausalSelfAttention(8, num_heads=2)
        x = self.rng.standard_normal((1, 4, 8))
        dz = self.rng.standard_normal(x.shape)
        self.check_module_grad(attn, x, dz, start_pos=5)

    def test_exact_causality(self):
        attn = layers.CausalSelfAttention(16, num_heads=4)
        x = self.rng.standard_normal((1, 6, 16))
        y = attn(x)
        # Masked attention weights are exactly zero.
        self.assertEqual(np.max(np.triu(attn.attn_weight[0, 0], k=1)), 0.0)
        # Changing the last token cannot change earlier outputs.
        x_changed = x.copy()
        x_changed[0, -1] += 10.0
        y_changed = attn(x_changed)
        self.assertEqual(np.max(np.abs(y[0, :-1] - y_changed[0, :-1])), 0.0)

    def test_start_pos_invariance(self):
        # Shifting both query and key positions leaves relative
        # positions (and therefore the output) unchanged.
        attn = layers.CausalSelfAttention(16, num_heads=4)
        x = self.rng.standard_normal((2, 5, 16))
        self.assertTrue(np.allclose(attn(x), attn(x, start_pos=7), atol=1e-6))

    def test_attn_mask_blocks_positions(self):
        attn = layers.CausalSelfAttention(8, num_heads=2)
        x = self.rng.standard_normal((1, 4, 8))
        mask = np.zeros((4, 4), dtype=bool)
        mask[:, 0] = True  # nobody may attend to position 0
        mask[0, 0] = False  # except position 0 itself (causal row)
        attn(x, attn_mask=mask)
        self.assertEqual(np.max(attn.attn_weight[0, :, 1:, 0]), 0.0)

    def test_invalid_head_dim(self):
        with self.assertRaises(ValueError):
            layers.CausalSelfAttention(12, num_heads=4)  # head_dim = 3, odd


class TestSandwichBlock(BlockTestCase):
    def test_forward_backward_grad(self):
        block = layers.SandwichBlock(8, num_heads=2, hidden_dim=16)
        x = self.rng.standard_normal((2, 4, 8))
        dz = self.rng.standard_normal(x.shape)
        _, _, dw, db = self.check_module_grad(block, x, dz)
        self.assertEqual(sorted(db), ['attn.k_proj.bias', 'attn.q_proj.bias'])
        self.assertIn('norm1.weight', dw)
        self.assertIn('norm4.weight', dw)
        self.assertIn('mlp.gate_proj.weight', dw)

    def test_output_rms_is_bounded(self):
        # The final norm4 keeps the residual stream at RMS ~ 1 even for
        # large inputs, which is the point of sandwich norm under
        # recurrence.
        block = layers.SandwichBlock(16, num_heads=4)
        x = self.rng.standard_normal((2, 5, 16)) * 100.0
        y = block(x)
        rms = np.sqrt(np.mean(y ** 2, axis=-1))
        self.assertTrue(np.allclose(rms, 1.0, atol=1e-5))

    def test_optimizer_step_and_state_dict(self):
        model = layers.Sequential(layers.SandwichBlock(8, num_heads=2, hidden_dim=16))
        x = self.rng.standard_normal((2, 4, 8))
        expected = model(x)

        restored = layers.Sequential(layers.SandwichBlock(8, num_heads=2, hidden_dim=16))
        restored.load_state_dict(model.state_dict())
        self.assertTrue(np.allclose(restored(x), expected))

        before = {k: np.array(v) for k, v in model.named_parameters()}
        out = model(x)
        AdamW(model, lr_rate=1e-3).update(self.rng.standard_normal(out.shape))
        for name, param in model.named_parameters():
            self.assertFalse(np.allclose(before[name], param), name)


if __name__ == '__main__':
    unittest.main()
