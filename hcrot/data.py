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
        # Epoch-sampling state, built lazily by get_epoch_batch.
        self._epoch_seq_len = None
        self._epoch_index = 0
        self._epoch_cursor = 0
        self._epoch_perm = None
        self._epoch_block_counts = None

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

    # -- epoch sampling -------------------------------------------------
    # get_batch samples windows with replacement, so one pass worth of
    # steps only covers about 1 - 1/e (~63%) of the tokens; the rest
    # never appear while others repeat. Epoch sampling instead cuts
    # each shard into non-overlapping blocks and walks a shuffled
    # permutation of them, so every token is an input exactly once
    # per epoch (except a <seq_len tail per shard). The permutation
    # is a deterministic function of the epoch index, so a resumed
    # run only needs seek_epoch(blocks already consumed) to continue
    # exactly where it stopped.

    def _build_epoch(self, seq_len: int) -> None:
        # A block starting at k*seq_len needs one extra token for the
        # shifted target, so the last usable start is len-seq_len-1.
        self._epoch_block_counts = [
            max(0, (length - 1) // seq_len) for length in self.lengths]
        total_blocks = sum(self._epoch_block_counts)
        if total_blocks == 0:
            raise ValueError('shards too small for one epoch block')
        rng = np.random.default_rng(20261221 + self._epoch_index)
        self._epoch_perm = rng.permutation(total_blocks)
        self._epoch_seq_len = seq_len

    def seek_epoch(self, blocks_consumed: int, seq_len: int) -> None:
        """Position epoch sampling after ``blocks_consumed`` blocks."""
        if blocks_consumed < 0:
            raise ValueError('blocks_consumed must be non-negative')
        self._epoch_index = 0
        self._epoch_cursor = 0
        self._build_epoch(seq_len)
        blocks_per_epoch = len(self._epoch_perm)
        self._epoch_index = blocks_consumed // blocks_per_epoch
        self._epoch_cursor = blocks_consumed % blocks_per_epoch
        if self._epoch_index:
            self._build_epoch(seq_len)

    def get_epoch_batch(self, batch_size: int, seq_len: int
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """Next shuffled non-overlapping blocks, reshuffling per epoch."""
        if self._epoch_perm is None or self._epoch_seq_len != seq_len:
            self._epoch_index = 0
            self._epoch_cursor = 0
            self._build_epoch(seq_len)
        block_ids = []
        while len(block_ids) < batch_size:
            take = min(batch_size - len(block_ids),
                       len(self._epoch_perm) - self._epoch_cursor)
            block_ids.extend(
                self._epoch_perm[self._epoch_cursor:
                                 self._epoch_cursor + take].tolist())
            self._epoch_cursor += take
            if self._epoch_cursor == len(self._epoch_perm):
                self._epoch_index += 1
                self._epoch_cursor = 0
                self._build_epoch(seq_len)
        # Map each global block id to (shard, start) via cumulative
        # per-shard block counts.
        boundaries = np.cumsum(self._epoch_block_counts)
        inputs = np.empty((batch_size, seq_len), dtype=np.int64)
        targets = np.empty((batch_size, seq_len), dtype=np.int64)
        for row, block_id in enumerate(block_ids):
            shard_id = int(np.searchsorted(boundaries, block_id,
                                           side='right'))
            offset = block_id - (boundaries[shard_id - 1]
                                 if shard_id else 0)
            start = int(offset) * seq_len
            window = np.asarray(
                self.shards[shard_id][start:start + seq_len + 1],
                dtype=np.int64)
            inputs[row] = window[:-1]
            targets[row] = window[1:]
        return inputs, targets

    def __repr__(self) -> str:
        return (f'TokenShards(shards={len(self.shards)}, '
                f'total_tokens={self.total_tokens:,})')


def assert_shards_match_budget(directory: str, max_tokens: int) -> None:
    """Fail if existing shards were prepared with another token budget.

    ``max_tokens=0`` means the full corpus. Shards prepared before the
    budget was recorded in metadata.json have no ``max_tokens`` field,
    so they cannot prove they are uncapped and are rejected too.
    """
    import json

    metadata_path = os.path.join(directory, 'metadata.json')
    if not os.path.exists(metadata_path):
        raise RuntimeError(
            f'{directory}에 metadata.json이 없습니다. '
            '준비하다 중단된 샤드일 수 있으니 폴더를 지우고 다시 실행하세요.')
    with open(metadata_path, encoding='utf-8') as handle:
        metadata = json.load(handle)
    prepared = metadata.get('max_tokens')
    # An uncapped corpus also satisfies any capped request.
    if prepared == 0 or prepared == max_tokens:
        return
    raise RuntimeError(
        f'기존 샤드는 max_tokens={prepared}로 준비됐지만 '
        f'현재 설정은 max_tokens={max_tokens}입니다. '
        f'{directory} 폴더를 지우고 다시 실행하면 새 설정으로 준비합니다.')


def load_synthetic_texts(path: str) -> List[str]:
    """Texts from a synthetic-data JSONL file.

    Reads the output of ``scripts/generate_synthetic.py``: one JSON
    record per line with a ``text`` field. Short or non-Korean
    records are dropped with the same filter as web documents.
    """
    import json

    texts = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                # A run killed mid-write can leave a torn final line;
                # it should not make the whole file unreadable.
                continue
            text = record.get('text', '').strip()
            if is_korean_document(text, min_chars=50):
                texts.append(text)
    return texts


def write_token_shards(texts: List[str],
                       tokenizer,
                       output_dir: str,
                       split: str = 'train',
                       shard_tokens: int = 10_000_000) -> int:
    """Tokenize texts into uint16 shards; returns the token count.

    Each text is prepended with ``<|begin_text|>`` and concatenated
    into one stream, matching the pretraining layout that
    ``TokenShards`` samples from.
    """
    begin_id = tokenizer.token_to_id('<|begin_text|>')
    if begin_id is None:
        raise ValueError('tokenizer has no <|begin_text|> token')
    os.makedirs(output_dir, exist_ok=True)

    buffer: List[int] = []
    shard_index = 0
    total = 0

    def flush():
        nonlocal buffer, shard_index
        if not buffer:
            return
        path = os.path.join(output_dir, f'{split}_{shard_index:04d}.bin')
        np.array(buffer, dtype=np.uint16).tofile(path)
        shard_index += 1
        buffer = []

    for text in texts:
        ids = [begin_id] + tokenizer.encode(text).ids
        buffer.extend(ids)
        total += len(ids)
        if len(buffer) >= shard_tokens:
            flush()
    flush()
    return total
