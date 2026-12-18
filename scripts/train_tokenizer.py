"""Train a byte-level BPE tokenizer on a Korean FineWeb-2 sample.

Streams documents from HuggingFaceFW/fineweb-2 (kor_Hang), filters
them, and trains a 16,384-token byte-level BPE tokenizer with the
SFT special tokens reserved. Run on the training machine:

    pip install -r requirements-train.txt
    python scripts/train_tokenizer.py --output data/tokenizer.json

Use --input-text to train from a local text file instead (one
document per line), which is handy for smoke tests.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from hcrot.data import SPECIAL_TOKENS, is_korean_document


def stream_fineweb(max_docs: int, min_chars: int, min_hangul_ratio: float):
    from datasets import load_dataset

    dataset = load_dataset(
        'HuggingFaceFW/fineweb-2', name='kor_Hang',
        split='train', streaming=True)
    kept = 0
    for row in dataset:
        text = row['text']
        if not is_korean_document(text, min_chars, min_hangul_ratio):
            continue
        yield text
        kept += 1
        if kept % 10000 == 0:
            print(f'  collected {kept:,} documents', flush=True)
        if kept >= max_docs:
            return


def stream_text_file(path: str):
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def train(texts, vocab_size: int, output: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    tokenizer.save(output)
    print(f'saved tokenizer (vocab {tokenizer.get_vocab_size()}) to {output}')
    for token in SPECIAL_TOKENS:
        print(f'  {token}: id {tokenizer.token_to_id(token)}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/tokenizer.json')
    parser.add_argument('--vocab-size', type=int, default=16384)
    parser.add_argument('--max-docs', type=int, default=100_000,
                        help='filtered documents to sample for training')
    parser.add_argument('--min-chars', type=int, default=100)
    parser.add_argument('--min-hangul-ratio', type=float, default=0.4)
    parser.add_argument('--input-text', default=None,
                        help='train from a local text file instead of FineWeb-2')
    args = parser.parse_args()

    if args.input_text:
        texts = stream_text_file(args.input_text)
    else:
        texts = stream_fineweb(args.max_docs, args.min_chars,
                               args.min_hangul_ratio)
    train(texts, args.vocab_size, args.output)


if __name__ == '__main__':
    main()
