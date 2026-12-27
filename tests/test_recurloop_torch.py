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

    def test_sdpa_attention_matches_manual_reference(self):
        # SDPA path vs explicit scores/softmax, XSA included.
        import math

        import torch.nn.functional as F

        from torch_impl.model import CausalSelfAttention, RecurloopConfig

        torch.manual_seed(0)
        config = RecurloopConfig(
            vocab_size=40, embed_dim=32, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=64, core_iterations=1)
        attn = CausalSelfAttention(config)
        x = torch.randn(2, 9, 32, requires_grad=True)
        out = attn(x)
        out.sum().backward()
        grad_sdpa = x.grad.clone()
        x.grad = None

        q = attn._apply_rope(attn._split(attn.q_proj(x)), 0)
        k = attn._apply_rope(attn._split(attn.k_proj(x)), 0)
        q = F.rms_norm(q, (attn.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (attn.head_dim,), eps=1e-6)
        v = attn._split(attn.v_proj(x))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
        mask = torch.triu(
            torch.ones(9, 9, dtype=torch.bool), diagonal=1)
        weights = torch.softmax(
            scores.masked_fill(mask, float('-inf')), dim=-1)
        head = weights @ v
        coeff = (head * v).sum(-1, keepdim=True) / (
            (v * v).sum(-1, keepdim=True).clamp(min=1e-20))
        head = head - coeff * v
        ref = attn.out_proj(
            head.transpose(1, 2).reshape(2, 9, -1))
        ref.sum().backward()
        self.assertLess(float((out - ref).abs().max()), 1e-5)
        self.assertLess(float((grad_sdpa - x.grad).abs().max()), 1e-5)

    def test_injection_term_and_router_route_match(self):
        # Speed refactors must not change the math: precomputing
        # the injection term once per pass, and routing streams
        # with multiply-adds instead of a batched matmul.
        from torch_impl.model import Injection, StreamMixer

        torch.manual_seed(0)
        injection = Injection(16)
        x = torch.randn(2, 5, 2, 16)
        p = torch.randn(2, 5, 2, 16)
        term = injection.prepare(p)
        self.assertTrue(torch.allclose(
            injection(x, p), injection(x, term=term), atol=1e-6))

        mixer = StreamMixer(16)
        h = torch.randn(2, 5, 2, 16)
        u, residual, beta = mixer.route(h)
        a, b = mixer.coefficients(h)
        y = a.transpose(-1, -2) @ h
        self.assertTrue(torch.allclose(u, y[..., 0, :], atol=1e-6))
        self.assertTrue(torch.allclose(
            residual, y[..., 1:, :], atol=1e-6))
        self.assertTrue(torch.allclose(beta, b, atol=1e-6))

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

    def test_session_rate_excludes_tokens_before_resume(self):
        # Regression: the log divided tokens since step 0 by this
        # session's elapsed time, so after resuming at step 15,000
        # the displayed rate was inflated several-fold and useless
        # for judging whether the run fits the session limit.
        from torch_impl.train import session_tokens_per_second

        # 1,000 steps of 32,768 tokens in one hour, resumed at 15,000.
        rate = session_tokens_per_second(16_000, 15_000, 32_768, 3600)
        self.assertAlmostEqual(rate, 32_768_000 / 3600)
        # Fresh run is unchanged.
        self.assertAlmostEqual(
            session_tokens_per_second(1_000, 0, 32_768, 3600), rate)

    def test_benchmark_run_writes_no_checkpoint(self):
        # Regression: benchmark mode sets save_every huge, but the
        # final-step save still wrote latest.pt, which then blocked
        # the real run with a fingerprint mismatch after a config
        # change. A benchmark must leave the output dir untouched.
        from torch_impl.data import prepare_shards, train_tokenizer
        from torch_impl.model import RecurloopConfig
        from torch_impl.train import TrainConfig, train

        texts = [
            '한국의 수도는 서울이며 한강이 도시를 가로질러 흐른다. ',
            '고양이는 작은 포유동물로 날카로운 발톱과 뛰어난 균형 감각을 '
            '가지고 있다. ',
            '물은 섭씨 백 도에서 끓고 영 도에서 언다. ',
        ] * 200
        with tempfile.TemporaryDirectory() as directory:
            tokenizer_path = os.path.join(directory, 'tokenizer.json')
            train_tokenizer(iter(texts), tokenizer_path, vocab_size=1024)
            from torch_impl.data import load_tokenizer
            tokenizer = load_tokenizer(tokenizer_path)
            data_dir = os.path.join(directory, 'data')
            prepare_shards(iter(texts), tokenizer, data_dir,
                           max_tokens=200_000, val_tokens=5_000,
                           shard_tokens=50_000, source='test',
                           tokenizer_path=tokenizer_path)
            output_dir = os.path.join(directory, 'ckpt')
            config = RecurloopConfig(
                vocab_size=tokenizer.get_vocab_size(), embed_dim=32,
                num_heads=4, prelude_layers=1, core_layers=1,
                coda_layers=1, hidden_dim=64, core_iterations=2)
            train_config = TrainConfig(
                data_dir=data_dir, output_dir=output_dir, seq_len=32,
                batch_size=2, grad_accum=1, max_steps=3,
                warmup_steps=1, eval_every=10 ** 9,
                save_every=10 ** 9, benchmark=True, compile=False)
            train(config, train_config, resume=False, log=lambda *a: None)
            self.assertFalse(
                os.path.exists(os.path.join(output_dir, 'latest.pt')))

    def test_lr_restart_schedule(self):
        from torch_impl.train import TrainConfig, lr_at_step, lr_peak

        phase1 = TrainConfig(lr=6e-4, warmup_steps=500,
                             max_steps=30_518)
        self.assertAlmostEqual(lr_peak(phase1), 6e-4)
        self.assertAlmostEqual(lr_at_step(499, phase1), 6e-4)
        self.assertAlmostEqual(lr_at_step(30_518, phase1), 6e-5)
        phase2 = TrainConfig(lr=6e-4, warmup_steps=500,
                             max_steps=30_518, continued=True,
                             lr_restart_fraction=0.4)
        # Re-warms to 40% of the original peak, anneals to 10% of
        # the restart peak by the end of the added steps.
        self.assertAlmostEqual(lr_peak(phase2), 2.4e-4)
        self.assertAlmostEqual(lr_at_step(0, phase2), 2.4e-4 / 500)
        self.assertAlmostEqual(lr_at_step(499, phase2), 2.4e-4)
        self.assertAlmostEqual(lr_at_step(30_518, phase2), 2.4e-5)
        self.assertLess(lr_at_step(15_000, phase2), 2.4e-4)

    def test_continued_pretraining_init_and_resume(self):
        from torch_impl.data import (
            load_tokenizer, prepare_shards, train_tokenizer)
        from torch_impl.model import RecurloopConfig
        from torch_impl.train import (
            TrainConfig, config_fingerprint, train)

        texts = [
            '한국의 수도는 서울이며 한강이 도시를 가로질러 흐른다. ',
            '고양이는 작은 포유동물로 날카로운 발톱을 가지고 있다. ',
            '물은 섭씨 백 도에서 끓고 영 도에서 언다. ',
        ] * 200
        with tempfile.TemporaryDirectory() as directory:
            tokenizer_path = os.path.join(directory, 'tokenizer.json')
            train_tokenizer(iter(texts), tokenizer_path, vocab_size=1024)
            tokenizer = load_tokenizer(tokenizer_path)
            data_dir = os.path.join(directory, 'data')
            prepare_shards(iter(texts), tokenizer, data_dir,
                           max_tokens=200_000, val_tokens=5_000,
                           shard_tokens=50_000, source='test',
                           tokenizer_path=tokenizer_path)
            config = RecurloopConfig(
                vocab_size=tokenizer.get_vocab_size(), embed_dim=32,
                num_heads=4, prelude_layers=1, core_layers=1,
                coda_layers=1, hidden_dim=64, core_iterations=2)

            def make_config(output_dir, **overrides):
                values = dict(
                    data_dir=data_dir, output_dir=output_dir,
                    seq_len=32, batch_size=2, grad_accum=1,
                    max_steps=4, warmup_steps=2, eval_every=2,
                    save_every=2, compile=False, log_every=2)
                values.update(overrides)
                return TrainConfig(**values)

            phase1_dir = os.path.join(directory, 'phase1')
            train(config, make_config(phase1_dir), resume=False,
                  log=lambda *a: None)
            init = os.path.join(phase1_dir, 'latest.pt')

            phase2_dir = os.path.join(directory, 'phase2')
            phase2 = make_config(
                phase2_dir, continued=True, init_checkpoint=init,
                lr_restart_fraction=0.4)
            # Phase fingerprints differ: neither phase can resume
            # the other's checkpoint silently.
            self.assertNotEqual(
                config_fingerprint(config, make_config(phase1_dir)),
                config_fingerprint(config, phase2))
            history = train(config, phase2, resume=True,
                            log=lambda *a: None)
            state = torch.load(os.path.join(phase2_dir, 'latest.pt'),
                               map_location='cpu', weights_only=False)
            self.assertEqual(state['base_step'], 4)
            self.assertEqual(state['step'], 4)
            # History steps are global (phase-1 steps carried over).
            self.assertEqual(history['val'][-1][0], 8)

            # Resume within phase 2 continues local step counting.
            train(config, make_config(
                phase2_dir, max_steps=6, continued=True,
                init_checkpoint=init), resume=True,
                log=lambda *a: None)
            state = torch.load(os.path.join(phase2_dir, 'latest.pt'),
                               map_location='cpu', weights_only=False)
            self.assertEqual((state['base_step'], state['step']), (4, 6))

            # A phase-1 checkpoint copied into the phase-2 output
            # dir is refused, not resumed under the restart LR.
            bad_dir = os.path.join(directory, 'bad')
            os.makedirs(bad_dir)
            import shutil
            shutil.copy(init, os.path.join(bad_dir, 'latest.pt'))
            with self.assertRaisesRegex(RuntimeError, 'init-checkpoint'):
                train(config, make_config(
                    bad_dir, continued=True, init_checkpoint=init),
                    resume=True, log=lambda *a: None)

            # Wrong restart fraction and missing flag are refused.
            with self.assertRaises(ValueError):
                train(config, make_config(
                    phase2_dir, continued=True, init_checkpoint=init,
                    lr_restart_fraction=0.9), log=lambda *a: None)
            with self.assertRaises(ValueError):
                train(config, make_config(
                    phase2_dir, init_checkpoint=init),
                    log=lambda *a: None)


if __name__ == '__main__':
    unittest.main()
