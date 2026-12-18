"""Tests for host-side data utilities (filtering, token shards)."""

import os
import tempfile
import unittest

import numpy as np

from hcrot.data import TokenShards, hangul_ratio, is_korean_document


class TestKoreanFilter(unittest.TestCase):
    def test_hangul_ratio(self):
        self.assertEqual(hangul_ratio('안녕하세요'), 1.0)
        self.assertEqual(hangul_ratio('hello'), 0.0)
        self.assertAlmostEqual(hangul_ratio('안녕 hello'), 2 / 7)
        self.assertEqual(hangul_ratio('12345 !!!'), 0.0)

    def test_is_korean_document(self):
        korean = '이것은 한국어 문서입니다. ' * 10
        self.assertTrue(is_korean_document(korean))
        self.assertFalse(is_korean_document('짧은 글'))
        self.assertFalse(is_korean_document('This is an English document. ' * 10))


class TestTokenShards(unittest.TestCase):
    def test_get_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            tokens = np.arange(1000, dtype=np.uint16)
            tokens.tofile(os.path.join(directory, 'train_00000.bin'))
            (tokens + 1000).tofile(os.path.join(directory, 'train_00001.bin'))

            shards = TokenShards(directory)
            self.assertEqual(shards.total_tokens, 2000)
            inputs, targets = shards.get_batch(
                batch_size=4, seq_len=16, rng=np.random.default_rng(0))
            self.assertEqual(inputs.shape, (4, 16))
            self.assertEqual(targets.shape, (4, 16))
            # Targets are inputs shifted by one token.
            self.assertTrue(np.all(targets[:, :-1] == inputs[:, 1:]))
            self.assertTrue(np.all(targets[:, -1] == inputs[:, -1] + 1))

    def test_missing_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                TokenShards(directory)


if __name__ == '__main__':
    unittest.main()
