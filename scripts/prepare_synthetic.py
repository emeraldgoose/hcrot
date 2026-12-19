"""Convert synthetic JSONL into token shards for continued training.

Example:
    python scripts/prepare_synthetic.py \
        --input data/synthetic-ko.jsonl \
        --tokenizer data/tokenizer.json \
        --output-dir data/synthetic-ko-shards
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tokenizers import Tokenizer

from hcrot.data import load_synthetic_texts, write_token_shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='data/synthetic-ko.jsonl')
    parser.add_argument('--tokenizer', default='data/tokenizer.json')
    parser.add_argument('--output-dir', default='data/synthetic-ko-shards')
    args = parser.parse_args()

    texts = load_synthetic_texts(args.input)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    total = write_token_shards(texts, tokenizer, args.output_dir)
    print(f'{len(texts)} texts, {total:,} tokens -> {args.output_dir}')


if __name__ == '__main__':
    main()
