"""Host-side data utilities for language-model training.

Everything here runs on plain NumPy on the host: filtering streamed
documents, and sampling batches from token shards stored as raw
uint16 memmap files (the nanoGPT-style layout written by
``scripts/prepare_data.py``). Conversion to the compute backend
happens at the ``Module.__call__`` boundary.
"""

import glob
import os
from typing import List, Optional, Tuple

import numpy as np

# Special tokens reserved from the start so SFT does not need a
# vocabulary change after pretraining.
SPECIAL_TOKENS = [
    '<|begin_text|>',
    '<|system|>',
    '<|user|>',
    '<|assistant|>',
    '<|end|>',
    '<|pad|>',
    '<|think|>',
    '<|/think|>',
]


def hangul_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Hangul syllables."""
    hangul = 0
    alpha = 0
    for char in text:
        if '가' <= char <= '힣':
            hangul += 1
            alpha += 1
        elif char.isalpha():
            alpha += 1
    return hangul / alpha if alpha else 0.0


def is_korean_document(text: str,
                       min_chars: int = 100,
                       min_hangul_ratio: float = 0.4) -> bool:
    """Cheap quality filter for web-crawled Korean documents.

    Drops very short documents and documents that are mostly not
    Korean (shopping/SEO pages, foreign-language boilerplate).
    """
    if len(text) < min_chars:
        return False
    return hangul_ratio(text) >= min_hangul_ratio


class TokenShards:
    """Random batches from a directory of uint16 token shard files.

    Shards are memory-mapped, so a dataset far larger than RAM costs
    only the pages touched by each batch.
    """

    def __init__(self, directory: str, split: str = 'train') -> None:
        paths = sorted(glob.glob(os.path.join(directory, f'{split}_*.bin')))
        if not paths:
            raise FileNotFoundError(f'no {split}_*.bin shards in {directory}')
        self.shards = [np.memmap(path, dtype=np.uint16, mode='r') for path in paths]
        self.lengths = [len(shard) for shard in self.shards]
        self.total_tokens = sum(self.lengths)

    def get_batch(self,
                  batch_size: int,
                  seq_len: int,
                  rng: Optional[np.random.Generator] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample (inputs, targets), each (batch_size, seq_len) int64.

        Targets are inputs shifted by one token, the standard
        next-token prediction setup.
        """
        rng = rng if rng is not None else np.random.default_rng()
        # Pick a shard with probability proportional to its length,
        # then a uniform offset inside it.
        shard_ids = rng.choice(
            len(self.shards), size=batch_size,
            p=np.array(self.lengths) / self.total_tokens)
        inputs = np.empty((batch_size, seq_len), dtype=np.int64)
        targets = np.empty((batch_size, seq_len), dtype=np.int64)
        for row, shard_id in enumerate(shard_ids):
            shard = self.shards[shard_id]
            start = rng.integers(0, len(shard) - seq_len)
            window = np.asarray(shard[start:start + seq_len + 1], dtype=np.int64)
            inputs[row] = window[:-1]
            targets[row] = window[1:]
        return inputs, targets

    def __repr__(self) -> str:
        return (f'TokenShards(shards={len(self.shards)}, '
                f'total_tokens={self.total_tokens:,})')
