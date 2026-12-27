"""Data pipeline for Kaggle Recurloop pretraining.

Streams ``eliceai/korean-fineweb-edu-demo`` (Korean translation of
FineWeb-Edu, ~9.5B tokens), filters documents, tokenizes with a
16,384-token byte-level BPE tokenizer that reserves the same eight
special tokens as hcrot, and writes uint16 shards with a token
budget cap. Training reads the shards as shuffled non-overlapping
blocks so every token is an input exactly once per epoch; the block
permutation is a deterministic function of the epoch, so resuming
only needs the number of blocks already consumed.
"""

import hashlib
import json
import os
from typing import Iterable, Iterator, List, Optional, Tuple

import numpy as np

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
DATASET_NAME = 'eliceai/korean-fineweb-edu-demo'


def hangul_ratio(text: str) -> float:
    hangul = 0
    alpha = 0
    for char in text:
        if '가' <= char <= '힣':
            hangul += 1
            alpha += 1
        elif char.isalpha():
            alpha += 1
    return hangul / alpha if alpha else 0.0


def is_korean_document(text: str, min_chars: int = 100,
                       min_hangul_ratio: float = 0.4) -> bool:
    return len(text) >= min_chars and hangul_ratio(text) >= min_hangul_ratio


def stream_elice(max_docs: Optional[int] = None, min_chars: int = 100,
                 min_hangul_ratio: float = 0.4) -> Iterator[str]:
    """Yield filtered documents from the eliceai demo dataset."""
    from datasets import load_dataset

    dataset = load_dataset(DATASET_NAME, split='train', streaming=True)
    kept = 0
    for row in dataset:
        text = row.get('text') or ''
        if not is_korean_document(text, min_chars, min_hangul_ratio):
            continue
        yield text
        kept += 1
        if max_docs is not None and kept >= max_docs:
            return


def train_tokenizer(texts: Iterable[str], output: str,
                    vocab_size: int = 16384) -> str:
    """Train byte-level BPE with the hcrot special tokens reserved."""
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
    for index, token in enumerate(SPECIAL_TOKENS):
        actual = tokenizer.token_to_id(token)
        if actual != index:
            raise RuntimeError(
                f'special token {token} has id {actual}, expected {index}')
    return output


def load_tokenizer(path: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    for index, token in enumerate(SPECIAL_TOKENS):
        if tokenizer.token_to_id(token) != index:
            raise RuntimeError(
                f'tokenizer {path} does not reserve {token} at id {index}; '
                'retrain it with torch_impl.data.train_tokenizer')
    return tokenizer


def tokenizer_fingerprint(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()[:16]


class _ShardWriter:
    def __init__(self, output_dir: str, split: str, shard_tokens: int):
        self.output_dir = output_dir
        self.split = split
        self.shard_tokens = shard_tokens
        self.buffer: List[np.ndarray] = []
        self.buffer_tokens = 0
        self.shard_index = 0
        self.total_tokens = 0

    def add(self, token_ids) -> None:
        array = np.asarray(token_ids, dtype=np.uint16)
        self.buffer.append(array)
        self.buffer_tokens += len(array)
        self.total_tokens += len(array)
        while self.buffer_tokens >= self.shard_tokens:
            self._flush(self.shard_tokens)

    def _flush(self, count: int) -> None:
        joined = np.concatenate(self.buffer)
        shard, rest = joined[:count], joined[count:]
        path = os.path.join(
            self.output_dir, f'{self.split}_{self.shard_index:05d}.bin')
        shard.tofile(path)
        self.shard_index += 1
        self.buffer = [rest] if len(rest) else []
        self.buffer_tokens = len(rest)

    def close(self) -> None:
        if self.buffer_tokens:
            self._flush(self.buffer_tokens)


def prepare_shards(texts: Iterable[str], tokenizer, output_dir: str,
                   max_tokens: int, val_tokens: int = 1_000_000,
                   shard_tokens: int = 10_000_000,
                   source: str = DATASET_NAME,
                   tokenizer_path: Optional[str] = None,
                   skip_tokens: int = 0) -> dict:
    """Tokenize a document stream into capped uint16 shards.

    The first ``val_tokens`` tokens form the validation split; the
    stream stops once ``max_tokens`` total tokens are written, so a
    1B-token budget never downloads the full ~9.5B-token dataset.
    Existing shards with a different budget, skip, or tokenizer
    fingerprint are rejected instead of silently reused.

    ``skip_tokens`` supports continued pretraining: whole documents
    are discarded until at least that many tokenized tokens (begin
    token included, matching the phase-1 count) have been skipped,
    so phase 2 starts on documents phase 1 never saw. Pass the
    phase-1 run's actual ``train_tokens + val_tokens`` from its
    metadata, not the nominal budget: phase 1 overshoots the budget
    by up to one 1,000-document batch, and those overshoot documents
    were trained on. The stream order and document filter must be
    identical to phase 1 for the skip to land on the same boundary.
    """
    if max_tokens <= 0:
        raise ValueError('max_tokens must be positive (token budget cap)')
    if skip_tokens < 0:
        raise ValueError('skip_tokens must be non-negative')
    metadata_path = os.path.join(output_dir, 'metadata.json')
    fingerprint = tokenizer_fingerprint(tokenizer_path) if tokenizer_path else None
    if os.path.exists(metadata_path):
        with open(metadata_path, encoding='utf-8') as handle:
            existing = json.load(handle)
        if existing.get('max_tokens') == max_tokens \
                and existing.get('skip_tokens', 0) == skip_tokens \
                and existing.get('tokenizer_fingerprint') == fingerprint \
                and existing.get('source') == source:
            return existing
        raise RuntimeError(
            f'{output_dir} already holds shards for '
            f"max_tokens={existing.get('max_tokens')} "
            f"skip_tokens={existing.get('skip_tokens', 0)} "
            f"source={existing.get('source')}; delete the folder to "
            'prepare a different budget, skip, or tokenizer.')
    begin_id = tokenizer.token_to_id('<|begin_text|>')
    if begin_id != 0:
        raise RuntimeError('tokenizer must reserve <|begin_text|> at id 0')
    os.makedirs(output_dir, exist_ok=True)
    val_writer = _ShardWriter(output_dir, 'val', shard_tokens)
    train_writer = _ShardWriter(output_dir, 'train', shard_tokens)
    documents = 0
    skipped_documents = 0
    skipped_tokens = 0
    batch: List[str] = []

    def flush_batch() -> None:
        nonlocal documents, skipped_documents, skipped_tokens
        if not batch:
            return
        for encoding in tokenizer.encode_batch(batch):
            ids = [begin_id] + encoding.ids
            if skipped_tokens < skip_tokens:
                # Whole-document discard: a document that starts
                # before the skip boundary belongs to phase 1.
                skipped_tokens += len(ids)
                skipped_documents += 1
                continue
            writer = val_writer if val_writer.total_tokens < val_tokens \
                else train_writer
            writer.add(ids)
            documents += 1
        batch.clear()

    for text in texts:
        batch.append(text)
        if len(batch) >= 1000:
            flush_batch()
            if val_writer.total_tokens + train_writer.total_tokens >= max_tokens:
                break
    flush_batch()
    if skipped_tokens < skip_tokens:
        raise RuntimeError(
            f'stream ended after skipping {skipped_tokens:,} tokens, '
            f'before reaching skip_tokens={skip_tokens:,}; the '
            'dataset stream is shorter than the phase-1 run consumed.')
    val_writer.close()
    train_writer.close()
    metadata = {
        'source': source,
        'max_tokens': max_tokens,
        'skip_tokens': skip_tokens,
        'skipped_tokens': skipped_tokens,
        'skipped_documents': skipped_documents,
        'val_tokens_requested': val_tokens,
        'train_tokens': train_writer.total_tokens,
        'val_tokens': val_writer.total_tokens,
        'documents': documents,
        'vocab_size': tokenizer.get_vocab_size(),
        'tokenizer_fingerprint': fingerprint,
    }
    with open(metadata_path, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return metadata


class EpochBlocks:
    """Exactly-once epoch sampling over uint16 token shards.

    Shards are cut into non-overlapping ``seq_len`` blocks; each
    epoch walks a shuffled permutation of all blocks. The
    permutation depends only on the epoch index, so
    ``seek(blocks_consumed)`` resumes exactly where a run stopped.
    """

    def __init__(self, directory: str, seq_len: int, split: str = 'train'):
        import glob

        paths = sorted(glob.glob(os.path.join(directory, f'{split}_*.bin')))
        if not paths:
            raise FileNotFoundError(f'no {split}_*.bin shards in {directory}')
        self.shards = [np.memmap(path, dtype=np.uint16, mode='r')
                       for path in paths]
        self.seq_len = seq_len
        self.block_counts = [
            max(0, (len(shard) - 1) // seq_len) for shard in self.shards]
        self.total_blocks = sum(self.block_counts)
        if self.total_blocks == 0:
            raise ValueError('shards too small for one epoch block')
        self.total_tokens = sum(len(shard) for shard in self.shards)
        self._boundaries = np.cumsum(self.block_counts)
        self._epoch = 0
        self._cursor = 0
        self._perm = self._permutation(0)

    def _permutation(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(20261225 + epoch)
        return rng.permutation(self.total_blocks)

    @property
    def blocks_consumed(self) -> int:
        return self._epoch * self.total_blocks + self._cursor

    def seek(self, blocks_consumed: int) -> None:
        if blocks_consumed < 0:
            raise ValueError('blocks_consumed must be non-negative')
        self._epoch = blocks_consumed // self.total_blocks
        self._cursor = blocks_consumed % self.total_blocks
        self._perm = self._permutation(self._epoch)

    def _block(self, block_id: int) -> np.ndarray:
        shard_id = int(np.searchsorted(
            self._boundaries, block_id, side='right'))
        offset = block_id - (self._boundaries[shard_id - 1]
                             if shard_id else 0)
        start = int(offset) * self.seq_len
        return np.asarray(
            self.shards[shard_id][start:start + self.seq_len + 1],
            dtype=np.int64)

    def skip(self, count: int) -> None:
        """Advance past ``count`` blocks without materializing them."""
        while count > 0:
            take = min(count, self.total_blocks - self._cursor)
            self._cursor += take
            count -= take
            if self._cursor == self.total_blocks:
                self._epoch += 1
                self._cursor = 0
                self._perm = self._permutation(self._epoch)

    def next_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Next (inputs, targets), each (batch_size, seq_len) int64."""
        block_ids: List[int] = []
        while len(block_ids) < batch_size:
            take = min(batch_size - len(block_ids),
                       self.total_blocks - self._cursor)
            block_ids.extend(
                self._perm[self._cursor:self._cursor + take].tolist())
            self._cursor += take
            if self._cursor == self.total_blocks:
                self._epoch += 1
                self._cursor = 0
                self._perm = self._permutation(self._epoch)
        windows = np.stack([self._block(block_id) for block_id in block_ids])
        return windows[:, :-1], windows[:, 1:]
