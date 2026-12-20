"""Tokenize Korean FineWiki into uint16 memmap shards.

Streams documents, filters them, prepends <|begin_text|> to each,
and writes raw uint16 token shards (train_00000.bin, ...) plus a
metadata.json. The first --val-tokens tokens go to val shards.
Nothing is downloaded in full; streaming stops at --max-tokens.

    python scripts/prepare_data.py \
        --tokenizer data/tokenizer.json \
        --output-dir data/finewiki-ko \
        --max-tokens 0

100M tokens is about 200 MB on disk. Use --input-text for a local
text file (one document per line) smoke test.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from hcrot.data import is_korean_document
from scripts.train_tokenizer import stream_finewiki, stream_text_file


class ShardWriter:
    """Buffers tokens and flushes fixed-size uint16 shard files."""

    def __init__(self, output_dir: str, split: str, shard_tokens: int) -> None:
        self.output_dir = output_dir
        self.split = split
        self.shard_tokens = shard_tokens
        self.buffer: list = []
        self.buffer_tokens = 0
        self.shard_index = 0
        self.total_tokens = 0

    def add(self, token_ids) -> None:
        self.buffer.append(np.asarray(token_ids, dtype=np.uint16))
        self.buffer_tokens += len(token_ids)
        self.total_tokens += len(token_ids)
        while self.buffer_tokens >= self.shard_tokens:
            self._flush(self.shard_tokens)

    def _flush(self, count: int) -> None:
        joined = np.concatenate(self.buffer)
        shard, rest = joined[:count], joined[count:]
        path = os.path.join(
            self.output_dir, f'{self.split}_{self.shard_index:05d}.bin')
        shard.tofile(path)
        print(f'  wrote {path} ({count:,} tokens)', flush=True)
        self.shard_index += 1
        self.buffer = [rest] if len(rest) else []
        self.buffer_tokens = len(rest)

    def close(self) -> None:
        if self.buffer_tokens:
            self._flush(self.buffer_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', default='data/tokenizer.json')
    parser.add_argument('--output-dir', default='data/finewiki-ko')
    parser.add_argument('--max-tokens', type=int, default=0,
                        help='total tokens to write (0 = all documents)')
    parser.add_argument('--val-tokens', type=int, default=1_000_000)
    parser.add_argument('--shard-tokens', type=int, default=10_000_000)
    parser.add_argument('--min-chars', type=int, default=100)
    parser.add_argument('--min-hangul-ratio', type=float, default=0.4)
    parser.add_argument('--input-text', default=None,
                        help='read documents from a local text file instead')
    args = parser.parse_args()

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    begin_id = tokenizer.token_to_id('<|begin_text|>')
    if begin_id is None:
        raise ValueError('tokenizer has no <|begin_text|> special token')
    if tokenizer.get_vocab_size() > 65536:
        raise ValueError('vocab does not fit in uint16 shards')

    os.makedirs(args.output_dir, exist_ok=True)
    if args.input_text:
        texts = stream_text_file(args.input_text)
    else:
        # No document cap; the token budget stops the stream.
        texts = stream_finewiki(
            max_docs=10 ** 12, min_chars=args.min_chars,
            min_hangul_ratio=args.min_hangul_ratio)

    val_writer = ShardWriter(args.output_dir, 'val', args.shard_tokens)
    train_writer = ShardWriter(args.output_dir, 'train', args.shard_tokens)
    documents = 0
    started = time.time()

    batch: list = []

    def flush_batch() -> None:
        nonlocal documents
        if not batch:
            return
        for encoding in tokenizer.encode_batch(batch):
            ids = [begin_id] + encoding.ids
            writer = (val_writer if val_writer.total_tokens < args.val_tokens
                      else train_writer)
            writer.add(ids)
            documents += 1
        batch.clear()

    for text in texts:  # stream_finewiki already applies the filter
        batch.append(text)
        if len(batch) >= 1000:
            flush_batch()
            total = val_writer.total_tokens + train_writer.total_tokens
            elapsed = time.time() - started
            print(f'{documents:,} docs, {total:,} tokens, '
                  f'{total / max(elapsed, 1e-9):,.0f} tokens/s', flush=True)
            if args.max_tokens and total >= args.max_tokens:
                break
    flush_batch()
    val_writer.close()
    train_writer.close()

    metadata = {
        'tokenizer': os.path.abspath(args.tokenizer),
        'vocab_size': tokenizer.get_vocab_size(),
        'documents': documents,
        'max_tokens': args.max_tokens,
        'val_tokens_requested': args.val_tokens,
        'train_tokens': train_writer.total_tokens,
        'val_tokens': val_writer.total_tokens,
        'min_chars': args.min_chars,
        'min_hangul_ratio': args.min_hangul_ratio,
        'source': args.input_text or 'HuggingFaceFW/finewiki ko',
    }
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
