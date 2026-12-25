"""Tests for the torch_impl data pipeline (no torch required)."""

import os
import tempfile
import unittest

import numpy as np

from torch_impl.data import EpochBlocks, prepare_shards


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def token_to_id(self, token):
        return 0 if token == '<|begin_text|>' else None

    def get_vocab_size(self):
        return 1000

    def encode_batch(self, texts):
        # Deterministic pseudo-tokenization: one id per character.
        return [FakeEncoding([1 + (ord(c) % 500) for c in text])
                for text in texts]


class TestEpochBlocks(unittest.TestCase):
    def test_exactly_once_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            tokens = np.arange(1000, dtype=np.uint16)
            tokens.tofile(os.path.join(directory, 'train_00000.bin'))
            blocks = EpochBlocks(directory, seq_len=10)
            seen = []
            for _ in range(blocks.total_blocks // 7):
                inputs, _ = blocks.next_batch(7)
                seen.extend(inputs[:, 0].tolist())
            # Every block start appears exactly once in the epoch.
            self.assertEqual(len(seen), len(set(seen)))
            # Resume: seek to a consumed count and continue identically.
            reference = EpochBlocks(directory, seq_len=10)
            reference.next_batch(14)
            expected, _ = reference.next_batch(7)
            resumed = EpochBlocks(directory, seq_len=10)
            resumed.seek(14)
            actual, _ = resumed.next_batch(7)
            self.assertTrue(np.array_equal(expected, actual))
            self.assertEqual(resumed.blocks_consumed, 21)


class TestPrepareShards(unittest.TestCase):
    def test_budget_cap_and_reuse_guard(self):
        texts = ['한국어 문서입니다. ' * 50] * 100
        with tempfile.TemporaryDirectory() as directory:
            metadata = prepare_shards(
                iter(texts), FakeTokenizer(), directory,
                max_tokens=5_000, val_tokens=1_000, shard_tokens=2_000,
                source='test')
            self.assertGreaterEqual(
                metadata['train_tokens'] + metadata['val_tokens'], 5_000)
            # Same budget reuses; different budget is rejected.
            again = prepare_shards(
                iter(texts), FakeTokenizer(), directory,
                max_tokens=5_000, val_tokens=1_000, shard_tokens=2_000,
                source='test')
            self.assertEqual(again['train_tokens'], metadata['train_tokens'])
            with self.assertRaises(RuntimeError):
                prepare_shards(
                    iter(texts), FakeTokenizer(), directory,
                    max_tokens=9_000, source='test')


if __name__ == '__main__':
    unittest.main()
