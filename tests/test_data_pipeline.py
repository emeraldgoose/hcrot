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


class TestSyntheticData(unittest.TestCase):
    def test_load_and_write_shards(self):
        import json
        import tempfile

        from hcrot.data import TokenShards, load_synthetic_texts, write_token_shards

        records = [
            {'text': '민준이는 학교에 갔습니다. 친구들과 점심을 먹고 '
                     '즐겁게 놀았습니다. 집에 돌아와 숙제를 했습니다.'},
            {'text': 'too short'},
            {'text': 'This is an English document that should be filtered '
                     'out by the Korean document check entirely.'},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'synthetic.jsonl')
            with open(path, 'w', encoding='utf-8') as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            texts = load_synthetic_texts(path)
            self.assertEqual(len(texts), 1)

            class FakeTokenizer:
                def token_to_id(self, token):
                    return 0

                def encode(self, text):
                    class Encoded:
                        ids = [8] * len(text)
                    return Encoded()

            total = write_token_shards(texts, FakeTokenizer(), directory)
            self.assertEqual(total, 1 + len(texts[0]))
            shards = TokenShards(directory)
            self.assertEqual(shards.total_tokens, total)
