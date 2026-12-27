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

    def test_skip_tokens_continues_without_repeating_documents(self):
        # Each document carries a unique marker id so overlap
        # between phases is directly checkable in the shards.
        class MarkerTokenizer:
            def token_to_id(self, token):
                return 0 if token == '<|begin_text|>' else None

            def get_vocab_size(self):
                return 100_000

            def encode_batch(self, batch):
                return [FakeEncoding(
                    [1000 + int(text[:4])] + [1] * 196)
                    for text in batch]

        texts = [f'{i:04d}' + 'x' * 196 for i in range(2500)]
        with tempfile.TemporaryDirectory() as phase1_dir, \
                tempfile.TemporaryDirectory() as phase2_dir:
            phase1 = prepare_shards(
                iter(texts), MarkerTokenizer(), phase1_dir,
                max_tokens=4_000, val_tokens=1_000,
                shard_tokens=2_000, source='test')
            phase1_total = phase1['train_tokens'] + phase1['val_tokens']
            phase2 = prepare_shards(
                iter(texts), MarkerTokenizer(), phase2_dir,
                max_tokens=4_000, val_tokens=1_000,
                shard_tokens=2_000, source='test',
                skip_tokens=phase1_total)
            # Skipped exactly the phase-1 documents (whole-document
            # discard lands on the same boundary), kept the rest.
            self.assertEqual(phase2['skipped_documents'],
                             phase1['documents'])
            self.assertEqual(phase2['skipped_tokens'], phase1_total)
            self.assertGreater(phase2['documents'], 0)
            # No document id appears in both phases' shards.
            def document_ids(directory):
                ids = set()
                for name in os.listdir(directory):
                    if name.endswith('.bin'):
                        tokens = np.fromfile(
                            os.path.join(directory, name),
                            dtype=np.uint16)
                        ids.update(int(t) for t in np.unique(tokens)
                                   if t >= 1000)
                return ids
            self.assertFalse(document_ids(phase1_dir)
                             & document_ids(phase2_dir))
            # Reuse guard: same skip reuses, phase-1 shards in the
            # phase-2 folder (skip mismatch) are rejected, so old
            # 1B shards can never be silently retrained.
            again = prepare_shards(
                iter(texts), MarkerTokenizer(), phase2_dir,
                max_tokens=4_000, val_tokens=1_000,
                shard_tokens=2_000, source='test',
                skip_tokens=phase1_total)
            self.assertEqual(again['train_tokens'],
                             phase2['train_tokens'])
            with self.assertRaises(RuntimeError):
                prepare_shards(
                    iter(texts), MarkerTokenizer(), phase1_dir,
                    max_tokens=4_000, val_tokens=1_000,
                    shard_tokens=2_000, source='test',
                    skip_tokens=phase1_total)


if __name__ == '__main__':
    unittest.main()
