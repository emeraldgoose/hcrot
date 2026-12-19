"""Tests for the assembled Huginn model.

The full-model backward (recompute over the recurrent core, tied
embedding head, shared final norm) is checked against numerical
gradients. Run with:

    python -m unittest tests.test_huginn_model -v
"""

import math
import unittest

import numpy as np

from hcrot import layers
from hcrot.backend import set_backend
from hcrot.optim import AdamW
from tests.test_huginn_foundation import numeric_grad


def make_model(**kwargs):
    kwargs.setdefault('vocab_size', 20)
    kwargs.setdefault('embed_dim', 8)
    kwargs.setdefault('num_heads', 2)
    kwargs.setdefault('hidden_dim', 16)
    return layers.Huginn(**kwargs)


class TestHuginn(unittest.TestCase):
    def setUp(self):
        set_backend('numpy')
        self.rng = np.random.default_rng(123)
        self.tokens = self.rng.integers(0, 20, (2, 4))
        self.initial_state = self.rng.standard_normal((2, 4, 8)) * 0.1

    def test_forward_backward_grad(self):
        # Full backprop through r=3 iterations (k=8 > r, no truncation).
        model = make_model(backprop_iterations=8)
        logits = model(self.tokens, num_iterations=3,
                       initial_state=self.initial_state)
        self.assertEqual(logits.shape, (2, 4, 20))
        dz = self.rng.standard_normal(logits.shape)
        dw, db = model.backward(dz)
        grads = {**dw, **db}
        # Every parameter receives a gradient exactly once.
        self.assertEqual(set(grads), {k for k, _ in model.named_parameters()})

        scalar = lambda: np.sum(
            model(self.tokens, num_iterations=3,
                  initial_state=self.initial_state) * dz)
        # Numerical gradients for a representative subset (the PyTorch
        # oracle test covers every parameter); full numeric checks over
        # all ~4k parameters would take minutes.
        checked = [
            'token_embedding.weight', 'adapter.weight', 'ln_f.weight',
            'prelude.0.norm1.weight', 'prelude.0.attn.q_proj.bias',
            'core.0.attn.q_proj.weight', 'core.1.mlp.down_proj.weight',
            'core.1.attn.k_proj.bias', 'coda.0.mlp.gate_proj.weight',
        ]
        params = dict(model.named_parameters())
        for name in checked:
            param = params[name]
            numeric = numeric_grad(scalar, param)
            self.assertTrue(
                np.allclose(grads[name], numeric, rtol=1e-5, atol=1e-6),
                f'{name}: max abs error {np.max(np.abs(grads[name] - numeric))}',
            )

    def test_truncated_backward_matches_detached_state(self):
        # Truncating at k=2 of r=4 must give exactly the gradients of
        # running only the last 2 iterations from the detached state
        # s_2, with the same input injection e.
        model = make_model(backprop_iterations=2)
        logits = model(self.tokens, num_iterations=4,
                       initial_state=self.initial_state)
        dz = self.rng.standard_normal(logits.shape)
        dw, db = model.backward(dz)
        detached_state = model._states[0]  # s_2, the truncation boundary

        reference = make_model(backprop_iterations=2)
        reference.load_state_dict(model.state_dict())
        ref_logits = reference(self.tokens, num_iterations=2,
                               initial_state=detached_state)
        self.assertTrue(np.allclose(logits, ref_logits))
        ref_dw, ref_db = reference.backward(dz)
        for name in dw:
            self.assertTrue(np.allclose(dw[name], ref_dw[name]), name)
        for name in db:
            self.assertTrue(np.allclose(db[name], ref_db[name]), name)

    def test_causality(self):
        model = make_model()
        logits = model(self.tokens, num_iterations=3,
                       initial_state=self.initial_state)
        changed = self.tokens.copy()
        changed[:, -1] = (changed[:, -1] + 1) % 20
        changed_logits = model(changed, num_iterations=3,
                               initial_state=self.initial_state)
        self.assertTrue(np.allclose(logits[:, :-1], changed_logits[:, :-1]))

    def test_initialization_scales(self):
        h = 64
        model = layers.Huginn(vocab_size=100, embed_dim=h, num_heads=4,
                              mean_iterations=4)
        std = math.sqrt(2 / (5 * h))
        embedding = model.token_embedding.weight
        self.assertLessEqual(np.max(np.abs(embedding)), 3 * std)
        self.assertAlmostEqual(np.std(embedding), std, delta=std * 0.2)
        # Out-projections are scaled down by sqrt(2 * effective depth).
        effective_depth = 1 + 4 * 2 + 1
        out = model.core[0].attn.out_proj.weight
        self.assertLessEqual(
            np.max(np.abs(out)), 3 * std / math.sqrt(2 * effective_depth) + 1e-12)
        self.assertTrue(np.allclose(model.ln_f.weight, 1.0))
        self.assertTrue(np.allclose(model.core[0].attn.q_proj.bias, 0.0))

    def test_sample_iterations_mean(self):
        model = make_model(mean_iterations=4)
        rng = np.random.default_rng(0)
        samples = [model.sample_iterations(rng) for _ in range(20000)]
        # Log-normal Poisson: mean is approximately mean_iterations + 1.
        self.assertAlmostEqual(np.mean(samples), 5.0, delta=0.2)
        self.assertGreaterEqual(min(samples), 1)

    def test_eval_uses_mean_iterations(self):
        model = make_model(mean_iterations=3)
        model.eval()
        model(self.tokens, initial_state=self.initial_state)
        self.assertEqual(model._num_iterations, 3)

    def test_optimizer_step_root_and_wrapped(self):
        for model in (make_model(), layers.Sequential(make_model())):
            huginn = model if isinstance(model, layers.Huginn) else model[0]
            logits = huginn(self.tokens, num_iterations=2,
                            initial_state=self.initial_state)
            if not isinstance(model, layers.Huginn):
                # Re-run through the wrapper so its graph is recorded.
                logits = model(self.tokens)
            before = {k: np.array(v) for k, v in huginn.named_parameters()}
            AdamW(model, lr_rate=1e-3).update(
                self.rng.standard_normal(logits.shape))
            for name, param in huginn.named_parameters():
                self.assertFalse(np.allclose(before[name], param), name)

    def test_state_dict_and_generate(self):
        model = make_model()
        model.eval()
        expected = model(self.tokens, num_iterations=2,
                         initial_state=self.initial_state)
        restored = make_model()
        restored.load_state_dict(model.state_dict())
        restored.eval()
        self.assertTrue(np.allclose(
            restored(self.tokens, num_iterations=2,
                     initial_state=self.initial_state), expected))

        generated = model.generate(self.tokens[:1, :2], max_new_tokens=3,
                                   num_iterations=2)
        self.assertEqual(generated.shape, (1, 5))

    def test_generate_seeded_rng_is_reproducible(self):
        # The initial state must be sampled once per generation, not
        # resampled at every token, so a seeded rng reproduces output.
        model = make_model()
        first = model.generate(self.tokens[:1, :2], max_new_tokens=5,
                               num_iterations=2,
                               rng=np.random.default_rng(7))
        second = model.generate(self.tokens[:1, :2], max_new_tokens=5,
                                num_iterations=2,
                                rng=np.random.default_rng(7))
        self.assertTrue(np.array_equal(first, second))


if __name__ == '__main__':
    unittest.main()
