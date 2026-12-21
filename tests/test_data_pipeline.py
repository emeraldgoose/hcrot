"""Tests for host-side data utilities (filtering, token shards)."""

import os
import tempfile
import unittest

import numpy as np

from hcrot.data import (TokenShards, assert_shards_match_budget,
                        hangul_ratio, is_korean_document)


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

    def test_epoch_batch_covers_every_token_once(self):
        with tempfile.TemporaryDirectory() as directory:
            # Two shards of 1000 tokens; seq_len 16 gives 62 blocks
            # per shard ((1000 - 1) // 16), 124 blocks per epoch.
            np.arange(1000, dtype=np.uint16).tofile(
                os.path.join(directory, 'train_00000.bin'))
            (np.arange(1000, dtype=np.uint16) + 1000).tofile(
                os.path.join(directory, 'train_00001.bin'))
            shards = TokenShards(directory)
            seen = []
            for _ in range(31):  # 31 batches * 4 = 124 blocks
                inputs, targets = shards.get_epoch_batch(4, 16)
                self.assertTrue(np.all(targets[:, :-1] == inputs[:, 1:]))
                seen.extend(inputs.ravel().tolist())
            # Every covered token appears exactly once: no repeats,
            # and only the <seq_len tail of each shard is missing.
            self.assertEqual(len(seen), len(set(seen)))
            expected = (set(range(62 * 16))
                        | set(range(1000, 1000 + 62 * 16)))
            self.assertEqual(set(seen), expected)

    def test_epoch_seek_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            np.arange(5000, dtype=np.uint16).tofile(
                os.path.join(directory, 'train_00000.bin'))
            reference = TokenShards(directory)
            batches = [reference.get_epoch_batch(4, 16)
                       for _ in range(10)]
            resumed = TokenShards(directory)
            resumed.seek_epoch(blocks_consumed=6 * 4, seq_len=16)
            for expected_inputs, _ in batches[6:]:
                inputs, _ = resumed.get_epoch_batch(4, 16)
                self.assertTrue(np.array_equal(inputs, expected_inputs))

    def test_missing_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                TokenShards(directory)


class TestShardBudget(unittest.TestCase):
    def _write_metadata(self, directory, metadata):
        import json
        with open(os.path.join(directory, 'metadata.json'), 'w') as handle:
            json.dump(metadata, handle)

    def test_full_corpus_request_rejects_capped_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            self._write_metadata(directory, {'max_tokens': 100_000_000})
            with self.assertRaises(RuntimeError):
                assert_shards_match_budget(directory, 0)

    def test_full_corpus_request_rejects_legacy_shards(self):
        # Shards prepared before the budget was recorded cannot prove
        # they are uncapped.
        with tempfile.TemporaryDirectory() as directory:
            self._write_metadata(directory, {'train_tokens': 99_000_000})
            with self.assertRaises(RuntimeError):
                assert_shards_match_budget(directory, 0)

    def test_matching_and_uncapped_shards_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            self._write_metadata(directory, {'max_tokens': 0})
            assert_shards_match_budget(directory, 0)
            assert_shards_match_budget(directory, 100_000_000)
            self._write_metadata(directory, {'max_tokens': 200_000})
            assert_shards_match_budget(directory, 200_000)

    def test_missing_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                assert_shards_match_budget(directory, 0)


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


class TestSyntheticGenerationRobustness(unittest.TestCase):
    """An overnight generation run must survive flaky teacher calls."""

    def test_plain_json_and_sse_responses_both_parse(self):
        import importlib.util
        import json

        repo = os.path.join(os.path.dirname(__file__), '..')
        spec = importlib.util.spec_from_file_location(
            'generate_synthetic',
            os.path.join(repo, 'scripts', 'generate_synthetic.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        plain = json.dumps({'choices': [{'message': {
            'role': 'assistant', 'content': '안녕하세요.'}}]})
        payload = module.stream_to_payload(plain)
        self.assertEqual(
            payload['choices'][0]['message']['content'], '안녕하세요.')

        sse = ('data: {"choices": [{"delta": {"content": "안녕"}}]}\n'
               'data: {"choices": [{"delta": {"content": "하세요."}}]}\n'
               'data: [DONE]\n')
        payload = module.stream_to_payload(sse)
        self.assertEqual(
            payload['choices'][0]['message']['content'], '안녕하세요.')

    def test_torn_final_line_is_skipped(self):
        import json

        from hcrot.data import load_synthetic_texts

        good = {'text': '민준이는 학교에 갔습니다. 친구들과 점심을 먹고 '
                        '즐겁게 놀았습니다. 집에 돌아와 숙제를 했습니다.'}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'synthetic.jsonl')
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps(good, ensure_ascii=False) + '\n')
                handle.write('{"text": "잘린 레코드')  # killed mid-write
            self.assertEqual(len(load_synthetic_texts(path)), 1)

    def test_flaky_teacher_does_not_end_the_run(self):
        import json
        import subprocess
        import sys
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        calls = {'n': 0}
        lock = threading.Lock()

        class FlakyTeacher(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers['Content-Length'])
                self.rfile.read(length)
                with lock:
                    calls['n'] += 1
                    n = calls['n']
                if n % 3 == 1:
                    # Every third request fails, like a server hiccup.
                    self.send_response(500)
                    self.end_headers()
                    return
                body = json.dumps({'choices': [{'message': {
                    'content': '민준이는 학교에 갔습니다. 친구들과 '
                               '점심을 먹고 즐겁게 놀았습니다.'}}]}
                ).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(('127.0.0.1', 0), FlakyTeacher)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = os.path.join(directory, 'synthetic.jsonl')
                # A torn tail from a previous interrupted run.
                with open(output, 'w', encoding='utf-8') as handle:
                    handle.write('{"prompt": "x", "text": "잘린')
                repo = os.path.join(os.path.dirname(__file__), '..')
                result = subprocess.run(
                    [sys.executable,
                     os.path.join(repo, 'scripts', 'generate_synthetic.py'),
                     '--base-url',
                     f'http://127.0.0.1:{server.server_port}/v1',
                     '--count', '6', '--workers', '2',
                     '--output', output],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                with open(output, encoding='utf-8') as handle:
                    records = [json.loads(line) for line in handle
                               if line.strip()]
                self.assertEqual(len(records), 6)
        finally:
            server.shutdown()
            server.server_close()
