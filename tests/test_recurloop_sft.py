"""Tests for Recurloop SFT data encoding, masking, and coverage.

Encoding tests use a fake tokenizer so they run without torch;
loss and training tests are skipped when torch is absent.
"""

import os
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """One token per character, offset past the special ids."""

    def encode(self, text, add_special_tokens=False):
        return FakeEncoding([100 + ord(c) % 500 for c in text])


class TestSFTEncoding(unittest.TestCase):
    def setUp(self):
        from torch_impl.sft import SPECIAL, encode_example, encode_prompt
        self.SPECIAL = SPECIAL
        self.encode_example = encode_example
        self.encode_prompt = encode_prompt
        self.tokenizer = FakeTokenizer()

    def test_format_and_masking(self):
        ids, weights = self.encode_example(
            self.tokenizer, '질문', '입력', '답변')
        self.assertEqual(ids[0], self.SPECIAL['begin_text'])
        self.assertEqual(ids[1], self.SPECIAL['system'])
        self.assertIn(self.SPECIAL['user'], ids)
        assistant_at = ids.index(self.SPECIAL['assistant'])
        self.assertEqual(ids[-1], self.SPECIAL['end'])
        # Prompt (through <|assistant|>) carries no loss; the
        # answer span including <|end|> carries all of it.
        self.assertTrue(all(w == 0 for w in weights[:assistant_at + 1]))
        self.assertTrue(all(w == 1 for w in weights[assistant_at + 1:]))
        self.assertEqual(len(ids), len(weights))

    def test_prompt_ends_at_assistant(self):
        prompt = self.encode_prompt(self.tokenizer, '질문')
        self.assertEqual(prompt[-1], self.SPECIAL['assistant'])

    def test_make_batch_padding_and_shift(self):
        from torch_impl.sft import SPECIAL, make_batch
        examples = [([0, 1, 2, 3, 4], [0, 0, 0, 1, 1]),
                    ([0, 1, 2], [0, 0, 1])]
        inputs, targets, weights = make_batch(examples, seq_len=6)
        self.assertEqual(inputs.shape, (2, 6))
        # Targets are ids shifted by one; weights follow targets.
        self.assertEqual(targets[0, :4].tolist(), [1, 2, 3, 4])
        self.assertEqual(weights[0, :4].tolist(), [0, 0, 1, 1])
        # Padding is <|pad|> at weight 0.
        self.assertEqual(inputs[1, 3], SPECIAL['pad'])
        self.assertEqual(weights[1, 2:].sum(), 0)

    def test_split_and_epoch_coverage(self):
        from torch_impl.sft import epoch_order, split_examples
        examples = [([i], [1]) for i in range(1000)]
        train, val = split_examples(examples, val_count=100, seed=42)
        self.assertEqual(len(train), 900)
        self.assertEqual(len(val), 100)
        train_ids = {ids[0] for ids, _ in train}
        val_ids = {ids[0] for ids, _ in val}
        self.assertFalse(train_ids & val_ids)
        # One epoch order is a permutation: exactly-once coverage.
        order = epoch_order(len(train), seed=42, epoch=0)
        self.assertEqual(sorted(order.tolist()), list(range(len(train))))
        # Deterministic across calls (resume-safe), differs by epoch.
        self.assertTrue(np.array_equal(
            order, epoch_order(len(train), seed=42, epoch=0)))
        self.assertFalse(np.array_equal(
            order, epoch_order(len(train), seed=42, epoch=1)))


@unittest.skipUnless(torch is not None, 'torch is not installed')
class TestSFTLossAndTraining(unittest.TestCase):
    def _tiny_model(self):
        from torch_impl.model import Recurloop, RecurloopConfig
        config = RecurloopConfig(
            vocab_size=64, embed_dim=32, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=64, core_iterations=2)
        return Recurloop(config), config

    def test_zero_supervised_batch_returns_none(self):
        from torch_impl.sft import compute_sft_loss, make_batch
        model, _ = self._tiny_model()
        inputs, targets, weights = make_batch(
            [([5], [0])] * 2, seq_len=8)
        loss = compute_sft_loss(
            model, torch.as_tensor(inputs), torch.as_tensor(targets),
            torch.as_tensor(weights), num_passes=2)
        self.assertIsNone(loss)

    def test_assistant_only_loss_is_finite(self):
        from torch_impl.sft import compute_sft_loss, make_batch
        model, _ = self._tiny_model()
        examples = [([0, 1, 2, 10, 11, 4], [0, 0, 0, 1, 1, 1])] * 2
        inputs, targets, weights = make_batch(examples, seq_len=8)
        loss = compute_sft_loss(
            model, torch.as_tensor(inputs), torch.as_tensor(targets),
            torch.as_tensor(weights), num_passes=2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_train_sft_smoke_saves_best_and_latest(self):
        from torch_impl.sft import SFTConfig, encode_example, train_sft
        _, config = self._tiny_model()
        config.vocab_size = 1024
        tokenizer = FakeTokenizer()
        pairs = [('질문 하나', '', '답변 하나'),
                 ('질문 둘', '', '답변 둘')]
        examples = [encode_example(tokenizer, *pair)
                    for pair in pairs * 40]
        with tempfile.TemporaryDirectory() as tmp:
            sft_config = SFTConfig(
                output_dir=tmp, init_checkpoint='', seq_len=64,
                batch_size=4, grad_accum=1, val_examples=16,
                eval_every=5, save_every=5, warmup_steps=2,
                log_every=5, compile=False)
            history = train_sft(config, sft_config, examples=examples,
                                log=lambda *args: None)
            self.assertTrue(os.path.exists(
                os.path.join(tmp, 'sft-best.pt')))
            self.assertTrue(os.path.exists(
                os.path.join(tmp, 'sft-latest.pt')))
            self.assertTrue(np.isfinite(history['best_val']))
            # 64 train examples / batch 4 = 16 steps, one epoch.
            self.assertEqual(sft_config.max_steps, 16)
            # Resuming the finished run must fail loudly instead
            # of training nothing and reusing the old weights.
            with self.assertRaises(RuntimeError):
                train_sft(config, sft_config, examples=examples,
                          log=lambda *args: None)

    def test_fingerprint_distinguishes_init_phase(self):
        from torch_impl.sft import SFTConfig, sft_fingerprint
        _, config = self._tiny_model()
        phase1 = SFTConfig(
            init_checkpoint='/kaggle/input/x/checkpoints/'
                            'recurloop-ko/latest.pt', max_steps=16)
        phase2 = SFTConfig(
            init_checkpoint='/kaggle/working/checkpoints/'
                            'recurloop-ko-phase2/latest.pt',
            max_steps=16)
        phase2_dataset = SFTConfig(
            init_checkpoint='/kaggle/input/y/checkpoints/'
                            'recurloop-ko-phase2/latest.pt',
            max_steps=16)
        self.assertNotEqual(sft_fingerprint(config, phase1),
                            sft_fingerprint(config, phase2))
        # Same phase from a different session path still resumes.
        self.assertEqual(sft_fingerprint(config, phase2),
                         sft_fingerprint(config, phase2_dataset))


if __name__ == '__main__':
    unittest.main()
