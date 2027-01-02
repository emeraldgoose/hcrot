"""Supervised fine-tuning for the PyTorch Recurloop model.

Trains on the full KULLM-v2 dataset (``nlpai-lab/kullm-v2``,
152,630 instruction examples) for one epoch by default, starting
from a pretrained checkpoint. The chat format reuses the special
tokens reserved at tokenizer training time:

    <|begin_text|><|system|>{system}<|user|>{instruction}
    [<newline>{input}]<|assistant|>{output}<|end|>

Loss applies to the assistant span only (output plus ``<|end|>``);
prompt positions carry weight 0. Examples longer than ``seq_len``
are skipped and counted. A held-out validation slice is never
trained on, the best-validation checkpoint is saved separately,
and every training example is seen exactly once per epoch: the
shuffled order is deterministic, ranks take disjoint slices, and
the final partial batch is padded with zero-weight dummy rows
instead of repeating examples.
"""

import contextlib
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import SPECIAL_TOKENS
from .model import Recurloop, RecurloopConfig, passes_for_step
from .train import (
    _to_device, amp_dtype, load_checkpoint, require_cuda_for_distributed,
    sample_initial_states, save_checkpoint, session_tokens_per_second)

SYSTEM_TEXT = '당신은 도움이 되는 한국어 어시스턴트입니다.'
DATASET_NAME = 'nlpai-lab/kullm-v2'
# Special token ids are fixed by tokenizer training order.
SPECIAL = {name: index for index, name in enumerate(
    ['begin_text', 'system', 'user', 'assistant', 'end', 'pad',
     'think', '/think'])}

Example = Tuple[List[int], List[int]]  # (token ids, loss weights)


@dataclass
class SFTConfig:
    output_dir: str = 'checkpoints/recurloop-ko-sft'
    init_checkpoint: str = 'checkpoints/recurloop-ko/latest.pt'
    dataset: str = DATASET_NAME
    seq_len: int = 512
    batch_size: int = 8           # per GPU, matching pretraining
    grad_accum: int = 4
    epochs: int = 1
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    val_examples: int = 512
    eval_every: int = 250
    save_every: int = 500
    seed: int = 42
    compile: bool = True
    compile_mode: str = 'default'
    log_every: int = 50
    # Filled in once the dataset size is known; part of the
    # checkpoint fingerprint so resume cannot change the horizon.
    max_steps: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def encode_example(tokenizer, instruction: str, input_text: str,
                   output: str, system_text: str = SYSTEM_TEXT) -> Example:
    """Token ids and loss weights (1 on the assistant span only)."""
    def encode(text: str) -> List[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompt = [SPECIAL['begin_text'], SPECIAL['system']]
    prompt += encode(system_text)
    prompt += [SPECIAL['user']] + encode(instruction)
    if input_text:
        prompt += encode('\n' + input_text)
    prompt += [SPECIAL['assistant']]
    answer = encode(output) + [SPECIAL['end']]
    ids = prompt + answer
    weights = [0] * len(prompt) + [1] * len(answer)
    return ids, weights


def encode_prompt(tokenizer, question: str,
                  system_text: str = SYSTEM_TEXT) -> List[int]:
    """Chat prompt ids ending at <|assistant|>, for generation."""
    ids, _ = encode_example(tokenizer, question, '', '', system_text)
    return ids[:ids.index(SPECIAL['assistant']) + 1]


def load_kullm_examples(tokenizer, seq_len: int = 512,
                        dataset: str = DATASET_NAME,
                        log=print) -> Tuple[List[Example], int]:
    """Stream the full dataset, keeping examples that fit seq_len.

    Returns (examples, skipped) where skipped counts examples whose
    encoded length exceeded seq_len (or had no assistant tokens).
    """
    from datasets import load_dataset

    stream = load_dataset(dataset, split='train', streaming=True)
    examples: List[Example] = []
    skipped = 0
    for row in stream:
        ids, weights = encode_example(
            tokenizer, row.get('instruction') or '',
            row.get('input') or '', row.get('output') or '')
        if len(ids) <= seq_len and sum(weights) > 0:
            examples.append((ids, weights))
        else:
            skipped += 1
    log(f'{dataset}: {len(examples):,} examples fit seq_len={seq_len}, '
        f'{skipped:,} skipped')
    return examples, skipped


def split_examples(examples: Sequence[Example], val_count: int,
                   seed: int = 42) -> Tuple[List[Example], List[Example]]:
    """Deterministic (train, val) split; val is never trained on."""
    order = np.random.default_rng(seed).permutation(len(examples))
    val_count = min(val_count, len(examples) // 4)
    val = [examples[i] for i in order[:val_count]]
    train = [examples[i] for i in order[val_count:]]
    return train, val


def epoch_order(count: int, seed: int, epoch: int) -> np.ndarray:
    """Deterministic shuffle for one epoch (resume-safe)."""
    return np.random.default_rng(seed + 1009 * epoch).permutation(count)


def make_batch(examples: Sequence[Example], seq_len: int):
    """Pad examples into (inputs, targets, weights) int64/float32.

    Rows shorter than the batch are padded with <|pad|> at weight
    0, so padded positions never contribute loss. An empty example
    list yields all-pad dummy rows (used to keep shapes static on
    the final partial batch without repeating real examples).
    """
    batch = len(examples)
    inputs = np.full((batch, seq_len), SPECIAL['pad'], dtype=np.int64)
    targets = np.full((batch, seq_len), SPECIAL['pad'], dtype=np.int64)
    weights = np.zeros((batch, seq_len), dtype=np.float32)
    for row, (ids, loss_weights) in enumerate(examples):
        length = min(len(ids), seq_len)
        inputs[row, :length] = ids[:length]
        if length > 1:
            targets[row, :length - 1] = ids[1:length]
            weights[row, :length - 1] = loss_weights[1:length]
    return inputs, targets, weights


def compute_sft_loss(model, inputs, targets, weights, num_passes: int,
                     update: int = 0, rank: int = 0,
                     initial_states=None):
    """Assistant-only mean cross-entropy over passes >= 2.

    Returns None when the batch has no supervised tokens, so the
    caller can skip it instead of dividing by zero into NaN.
    """
    if float(weights.sum()) == 0.0:
        return None
    all_logits = model(inputs, num_passes=num_passes,
                       return_all_passes=True, update=update, rank=rank,
                       initial_states=initial_states,
                       first_pass_logits=False)
    losses = []
    for logits in all_logits[1:]:
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1), reduction='none')
        flat_weights = weights.reshape(-1).to(per_token.dtype)
        losses.append((per_token * flat_weights).sum()
                      / flat_weights.sum())
    return torch.stack(losses).mean()


def init_phase_tag(init_checkpoint: str) -> str:
    """Which pretraining phase an init checkpoint path belongs to.

    The full path changes between Kaggle sessions (working dir vs
    attached Dataset), but the phase marker in the directory name
    does not, so the tag is stable enough for the fingerprint.
    """
    if 'phase2' in init_checkpoint:
        return 'phase2'
    return 'phase1' if init_checkpoint else ''


def sft_fingerprint(model_config: RecurloopConfig,
                    config: SFTConfig) -> str:
    payload = {
        'stage': 'sft',
        # An SFT run resumed from a checkpoint that was fine-tuned
        # from phase-1 weights must not silently stand in for a
        # fresh SFT from phase-2 weights (or vice versa).
        'init_phase': init_phase_tag(config.init_checkpoint),
        'model': model_config.to_dict(),
        'dataset': config.dataset,
        'seq_len': config.seq_len,
        'batch_size': config.batch_size,
        'grad_accum': config.grad_accum,
        'epochs': config.epochs,
        'max_steps': config.max_steps,
        'seed': config.seed,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def lr_at_sft_step(step: int, config: SFTConfig) -> float:
    if step < config.warmup_steps:
        return config.lr * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(
        1, config.max_steps - config.warmup_steps)
    progress = min(1.0, min(1.0, progress))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.lr * (config.min_lr_ratio
                        + (1 - config.min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_sft(model, examples: Sequence[Example], batch_size: int,
                 seq_len: int, device) -> float:
    """Mean assistant-only loss over the held-out examples."""
    was_training = model.training
    model.eval()
    total = None
    batches = 0
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        inputs, targets, weights = make_batch(chunk, seq_len)
        inputs_t = _to_device(inputs, device)
        targets_t = _to_device(targets, device)
        weights_t = _to_device(weights, device)
        with torch.autocast(device_type=device.type,
                            dtype=amp_dtype(device),
                            enabled=device.type == 'cuda'):
            loss = compute_sft_loss(
                model, inputs_t, targets_t, weights_t, num_passes=2,
                initial_states=sample_initial_states(
                    model, inputs_t, 2, update=0, rank=0))
        if loss is not None:
            total = loss.detach() if total is None else total + loss.detach()
            batches += 1
    if was_training:
        model.train()
    return float(total) / max(1, batches)


def _load_pretrained(raw_model, init_checkpoint: str,
                     model_config: RecurloopConfig, log) -> None:
    state = torch.load(init_checkpoint, map_location='cpu',
                       weights_only=False)
    saved = state.get('model_config') or {}
    current = model_config.to_dict()
    mismatched = {key: (saved.get(key), current.get(key))
                  for key in current
                  if key in saved and saved[key] != current[key]
                  and key != 'gradient_checkpointing'}
    if mismatched:
        raise RuntimeError(
            f'pretrained checkpoint config differs from SFT config: '
            f'{mismatched}; match core_iterations and dimensions.')
    raw_model.load_state_dict(state['model'])
    log(f"initialized from {init_checkpoint} "
        f"(pretraining step {state.get('step')})")


def train_sft(model_config: RecurloopConfig, config: SFTConfig,
              examples: Optional[Sequence[Example]] = None,
              tokenizer=None, resume: bool = True, log=print) -> dict:
    """Run SFT; returns history with train/val curves and best val."""
    torch.manual_seed(config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    require_cuda_for_distributed(world_size)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    if distributed:
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        torch.distributed.init_process_group('nccl')

    if examples is None:
        if tokenizer is None:
            raise ValueError('tokenizer required to load SFT data')
        examples, _ = load_kullm_examples(
            tokenizer, config.seq_len, config.dataset, log=log)
    train_examples, val_examples = split_examples(
        examples, config.val_examples, config.seed)
    global_batch = config.batch_size * config.grad_accum * world_size
    steps_per_epoch = -(-len(train_examples) // global_batch)
    config.max_steps = steps_per_epoch * config.epochs
    log(f'SFT train {len(train_examples):,} / val {len(val_examples):,} '
        f'examples, {steps_per_epoch:,} steps/epoch, '
        f'{config.epochs} epoch(s), {config.max_steps:,} steps total')

    model = Recurloop(model_config).to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=False)
    raw_model = model.module if distributed else model
    train_model = model
    compile_active = bool(config.compile and device.type == 'cuda')
    if compile_active:
        train_model = torch.compile(model, mode=config.compile_mode)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, betas=(0.9, 0.95),
        weight_decay=config.weight_decay, fused=device.type == 'cuda')
    fingerprint = sft_fingerprint(model_config, config)
    scaler = torch.amp.GradScaler(
        'cuda', enabled=amp_dtype(device) == torch.float16)

    step = 0
    best_val = float('inf')
    history = {'train': [], 'val': []}
    latest_path = os.path.join(config.output_dir, 'sft-latest.pt')
    if resume and os.path.exists(latest_path):
        state = load_checkpoint(latest_path, raw_model, optimizer,
                                fingerprint)
        step = int(state['step'])
        history = state.get('history', history)
        best_val = float(history.get('best_val', float('inf')))
        if step >= config.max_steps:
            raise RuntimeError(
                f'SFT checkpoint {latest_path} is already complete '
                f'at step {step}/{config.max_steps}; resuming it '
                'would train nothing and silently reuse the old '
                'weights. Delete or move sft-latest.pt (and '
                'sft-best.pt) to start a fresh SFT, or skip the '
                'training cell to evaluate the finished run.')
        log(f'resumed SFT at step {step} from {latest_path}')
    elif config.init_checkpoint:
        _load_pretrained(raw_model, config.init_checkpoint,
                         model_config, log)

    tokens_per_step = global_batch * config.seq_len
    log(f'device={device} world_size={world_size} '
        f'params={raw_model.num_parameters():,} '
        f'tokens/step={tokens_per_step:,} fingerprint={fingerprint}')
    model.train()
    started = time.time()
    start_step = step
    while step < config.max_steps:
        lr = lr_at_sft_step(step, config)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        num_passes = passes_for_step(step)
        epoch = step // steps_per_epoch
        order = epoch_order(len(train_examples), config.seed, epoch)
        # Global example slice for this optimizer step; ranks and
        # micro-steps take disjoint sub-slices, so each example is
        # seen exactly once per epoch.
        base = (step % steps_per_epoch) * global_batch
        loss_total = None
        try:
            for micro in range(config.grad_accum):
                offset = base + (micro * world_size + rank) \
                    * config.batch_size
                indices = order[offset:offset + config.batch_size]
                chunk = [train_examples[i] for i in indices]
                # Pad the final partial batch with dummy rows.
                while len(chunk) < config.batch_size:
                    chunk.append(([SPECIAL['pad']], [0]))
                inputs, targets, weights = make_batch(chunk, config.seq_len)
                inputs_t = _to_device(inputs, device)
                targets_t = _to_device(targets, device)
                weights_t = _to_device(weights, device)
                update = step * config.grad_accum + micro
                initial_states = sample_initial_states(
                    raw_model, inputs_t, num_passes, update, rank)
                sync_context = model.no_sync() if (
                    distributed and micro < config.grad_accum - 1) \
                    else contextlib.nullcontext()
                with sync_context:
                    with torch.autocast(
                            device_type=device.type,
                            dtype=amp_dtype(device),
                            enabled=device.type == 'cuda'):
                        loss = compute_sft_loss(
                            train_model, inputs_t, targets_t, weights_t,
                            num_passes, update=update, rank=rank,
                            initial_states=initial_states)
                    if loss is not None:
                        scaler.scale(loss / config.grad_accum).backward()
                if loss is not None:
                    detached = loss.detach() / config.grad_accum
                    loss_total = detached if loss_total is None \
                        else loss_total + detached
        except Exception:
            if not compile_active:
                raise
            log('torch.compile failed; falling back to eager execution')
            compile_active = False
            train_model = model
            continue
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step % config.log_every == 0 or step == 1:
            loss_value = float(loss_total) if loss_total is not None \
                else float('nan')
            rate = session_tokens_per_second(
                step, start_step, tokens_per_step, time.time() - started)
            log(f'step {step}/{config.max_steps} '
                f'log ppl {loss_value:.4f} lr {lr:.2e} '
                f'grad_norm {float(grad_norm):.3f} passes {num_passes} '
                f'{rate:,.0f} tokens/s')
            history['train'].append([step, loss_value])
        if rank == 0 and (step % config.eval_every == 0
                          or step == config.max_steps):
            val_loss = evaluate_sft(raw_model, val_examples,
                                    config.batch_size, config.seq_len,
                                    device)
            history['val'].append([step, val_loss])
            log(f'step {step} val log ppl {val_loss:.4f}')
            model.train()
            if val_loss < best_val:
                best_val = val_loss
                history['best_val'] = best_val
                save_checkpoint(
                    os.path.join(config.output_dir, 'sft-best.pt'),
                    raw_model, optimizer, step,
                    step * global_batch, fingerprint,
                    model_config, config, history)
                log(f'saved best checkpoint at step {step} '
                    f'(val {best_val:.4f})')
        if rank == 0 and (step % config.save_every == 0
                          or step == config.max_steps):
            save_checkpoint(
                latest_path, raw_model, optimizer, step,
                step * global_batch, fingerprint,
                model_config, config, history)
            log(f'saved checkpoint at step {step}')
    history['best_val'] = best_val
    if distributed:
        torch.distributed.destroy_process_group()
    return history
