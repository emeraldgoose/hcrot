"""Equivalence tests: hcrot Recurloop vs the PyTorch mirror.

Skipped when torch is not installed. The PyTorch implementation in
``torch_impl`` is what trains on Kaggle; hcrot only runs inference,
so the two must produce identical logits and gradients for the same
weights, and the checkpoint conversion must round-trip.
"""

import os
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from hcrot import layers
from hcrot.backend import set_backend


@unittest.skipUnless(torch is not None, 'torch is not installed')
class TestRecurloopTorchEquivalence(unittest.TestCase):
    def setUp(self):
        set_backend('numpy')
        self.rng = np.random.default_rng(3)
        self.hcrot_model = layers.Recurloop(
            vocab_size=40, embed_dim=16, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=32, core_iterations=3, backprop_iterations=4)
        from torch_impl.convert import hcrot_state_to_torch
        from torch_impl.model import Recurloop, RecurloopConfig

        config = RecurloopConfig(
            vocab_size=40, embed_dim=16, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=32, core_iterations=3, backprop_iterations=4)
        self.torch_model = Recurloop(config)
        self.torch_model.load_state_dict(
            hcrot_state_to_torch(self.hcrot_model.state_dict()))

    def test_logits_and_gradients_match(self):
        tokens = self.rng.integers(0, 40, (2, 6))
        tokens[0, 2] = 0   # begin: document boundary
        tokens[1, 3] = 4   # end: document boundary
        # Pin the same core initial states in both implementations.
        inits = [(self.rng.standard_normal((2, 6, 16)) * 0.05)
                 .astype(np.float32) for _ in range(3)]
        logits = self.hcrot_model(tokens, num_passes=3,
                                  initial_states=inits)
        dz = (self.rng.standard_normal(logits.shape) * 0.1).astype(
            np.float32)
        dw, db = self.hcrot_model.backward([None, dz, dz])

        tokens_t = torch.as_tensor(tokens)
        all_logits = self.torch_model(
            tokens_t, num_passes=3, return_all_passes=True,
            initial_states=[torch.as_tensor(x) for x in inits])
        dz_t = torch.as_tensor(dz, dtype=torch.float32)
        loss = (all_logits[1] * dz_t).sum() + (all_logits[2] * dz_t).sum()
        loss.backward()

        max_logit_error = float(np.max(np.abs(
            logits - all_logits[2].detach().numpy())))
        self.assertLess(max_logit_error, 1e-5)
        from torch_impl.convert import torch_state_to_hcrot
        torch_grads = torch_state_to_hcrot({
            name: param.grad
            for name, param in self.torch_model.named_parameters()})
        max_grad_error = 0.0
        for name, grad in torch_grads.items():
            hcrot_grad = dw[name] if name in dw else db[name]
            max_grad_error = max(
                max_grad_error,
                float(np.max(np.abs(hcrot_grad - grad))))
        self.assertLess(max_grad_error, 1e-4)

    def test_conversion_roundtrip(self):
        from torch_impl.convert import (
            load_hcrot_npz, save_hcrot_npz, torch_state_to_hcrot)

        config = self.torch_model.config.to_dict()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'weights.npz')
            save_hcrot_npz(self.torch_model.state_dict(), config, path)
            state, loaded_config = load_hcrot_npz(path)
        self.assertEqual(loaded_config['embed_dim'], 16)
        clone = layers.Recurloop(
            vocab_size=40, embed_dim=16, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=32, core_iterations=3, backprop_iterations=4)
        clone.load_state_dict(state)
        tokens = self.rng.integers(0, 40, (1, 5))
        # Default initial-state seeding is deterministic (update=0).
        self.assertTrue(np.allclose(
            clone(tokens, num_passes=2),
            self.hcrot_model(tokens, num_passes=2), atol=1e-6))
        # Direct conversion equals the hcrot weights we started from.
        converted = torch_state_to_hcrot(self.torch_model.state_dict())
        for name, value in self.hcrot_model.state_dict().items():
            self.assertTrue(np.allclose(converted[name], value, atol=1e-6),
                            name)

    def test_pass_schedule_matches(self):
        from torch_impl.model import passes_for_step
        self.assertEqual([passes_for_step(i) for i in range(9)],
                         [2, 2, 2, 2, 2, 2, 2, 3, 2])

    def test_distributed_without_cuda_fails_clearly(self):
        from unittest import mock

        from torch_impl.train import require_cuda_for_distributed

        with mock.patch.object(torch.cuda, 'is_available',
                               return_value=False):
            require_cuda_for_distributed(1)  # single process: CPU is fine
            with self.assertRaisesRegex(RuntimeError, 'GPU T4 x2'):
                require_cuda_for_distributed(2)
        with mock.patch.object(torch.cuda, 'is_available',
                               return_value=True):
            require_cuda_for_distributed(2)


if __name__ == '__main__':
    unittest.main()
