"""Kaggle training loop for the PyTorch Recurloop model.

Designed for Kaggle T4 x2 sessions (12 h limit, ~30 GPU-hours per
week): mixed-precision autocast (bf16 on Ampere+, fp16 with a
GradScaler on Turing T4, which has no bf16 tensor cores), optional
gradient checkpointing, periodic
atomic checkpoints with a config fingerprint, and resume that
restores optimizer state, step, and the exactly-once data position.
Loss is computed from pass 2 onward under the periodic 7:1
multi-pass schedule (K=2, K=3 every eighth step).
"""

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .data import EpochBlocks
from .model import Recurloop, RecurloopConfig, passes_for_step


@dataclass
class TrainConfig:
    data_dir: str = 'data/elice-ko'
    output_dir: str = 'checkpoints/recurloop-ko'
    seq_len: int = 512
    batch_size: int = 16          # per GPU
    grad_accum: int = 2           # effective batch 16*2*2 GPUs = 64
    max_steps: int = 30000        # optimizer steps
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500
    save_every: int = 500
    seed: int = 0
    smoke: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def config_fingerprint(model_config: RecurloopConfig,
                       train_config: TrainConfig) -> str:
    """Hash of everything that changes the math or the data order."""
    payload = {
        'model': model_config.to_dict(),
        'seq_len': train_config.seq_len,
        'batch_size': train_config.batch_size,
        'grad_accum': train_config.grad_accum,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def lr_at_step(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.lr * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(
        1, config.max_steps - config.warmup_steps)
    progress = min(1.0, progress)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.lr * (config.min_lr_ratio
                        + (1 - config.min_lr_ratio) * cosine)


def save_checkpoint(path: str, model, optimizer, step: int,
                    blocks_consumed: int, fingerprint: str,
                    model_config: RecurloopConfig,
                    train_config: TrainConfig, history: dict) -> None:
    """Atomic checkpoint write (temp file + replace)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,
        'blocks_consumed': blocks_consumed,
        'fingerprint': fingerprint,
        'model_config': model_config.to_dict(),
        'train_config': train_config.to_dict(),
        'history': history,
    }
    tmp_path = path + '.tmp'
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, model, optimizer,
                    fingerprint: str) -> dict:
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('fingerprint') != fingerprint:
        raise RuntimeError(
            f'checkpoint fingerprint {state.get("fingerprint")} does not '
            f'match current config {fingerprint}; refusing to resume '
            'into a different architecture or data order. Delete or '
            'move the checkpoint to start fresh.')
    model.load_state_dict(state['model'])
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    return state


def latest_checkpoint(output_dir: str) -> Optional[str]:
    path = os.path.join(output_dir, 'latest.pt')
    return path if os.path.exists(path) else None


def amp_dtype(device):
    """bf16 where tensor cores support it, else fp16 (Kaggle T4)."""
    if device.type != 'cuda':
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def compute_loss(model, inputs, targets, num_passes: int,
                 update: int = 0, rank: int = 0):
    """Mean cross-entropy over passes >= 2 (log perplexity).

    ``update``/``rank`` seed the per-pass core initial states
    (official protocol), so each training step sees fresh states
    while evaluation at ``update=0`` is deterministic. Document
    boundary feedback masking is derived inside the model.
    """
    all_logits = model(inputs, num_passes=num_passes,
                       return_all_passes=True, update=update, rank=rank)
    losses = []
    for logits in all_logits[1:]:
        losses.append(F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1)))
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, blocks: EpochBlocks, batch_size: int,
             device, batches: int = 10) -> float:
    was_training = model.training
    model.eval()
    blocks.seek(0)
    total = 0.0
    for _ in range(batches):
        inputs, targets = blocks.next_batch(batch_size)
        inputs_t = torch.as_tensor(inputs, device=device)
        targets_t = torch.as_tensor(targets, device=device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device),
                            enabled=device.type == 'cuda'):
            loss = compute_loss(model, inputs_t, targets_t, num_passes=2)
        total += float(loss)
    if was_training:
        model.train()
    return total / batches


def require_cuda_for_distributed(world_size: int) -> None:
    """Fail clearly when torchrun DDP is launched without CUDA.

    On Kaggle this usually means the notebook accelerator is still
    set to None/CPU, so the session has a CPU-only torch build and
    ``torch.cuda.set_device`` dies with an opaque AttributeError.
    """
    if world_size > 1 and not torch.cuda.is_available():
        raise RuntimeError(
            'distributed training (WORLD_SIZE > 1) requires CUDA, but '
            'torch.cuda.is_available() is False. On Kaggle, set the '
            'notebook Accelerator to GPU T4 x2 and restart the session '
            '(Run > Restart session), then rerun. Check with '
            'torch.cuda.is_available() and torch.cuda.device_count().')


def train(model_config: RecurloopConfig, train_config: TrainConfig,
          resume: bool = True, log=print) -> dict:
    """Run pretraining; returns the final history dict."""
    torch.manual_seed(train_config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    require_cuda_for_distributed(world_size)
    if distributed:
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        torch.distributed.init_process_group('nccl')

    model = Recurloop(model_config).to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank])
    raw_model = model.module if distributed else model
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config.lr,
        betas=(0.9, 0.95), weight_decay=train_config.weight_decay,
        fused=device.type == 'cuda')
    fingerprint = config_fingerprint(model_config, train_config)
    scaler = torch.amp.GradScaler(
        'cuda', enabled=amp_dtype(device) == torch.float16)

    train_blocks = EpochBlocks(train_config.data_dir, train_config.seq_len,
                               split='train')
    val_blocks = EpochBlocks(train_config.data_dir, train_config.seq_len,
                             split='val')
    # Each rank reads a disjoint slice of the epoch permutation by
    # offsetting its start; blocks_consumed tracks the global count.
    step = 0
    history = {'train': [], 'val': []}
    checkpoint_path = latest_checkpoint(train_config.output_dir)
    if resume and checkpoint_path:
        state = load_checkpoint(checkpoint_path, raw_model, optimizer,
                                fingerprint)
        step = int(state['step'])
        history = state.get('history', history)
        train_blocks.seek(int(state['blocks_consumed'])
                          + rank * train_config.batch_size)
        log(f'resumed at step {step} from {checkpoint_path}')
    else:
        train_blocks.seek(rank * train_config.batch_size)

    tokens_per_step = (train_config.batch_size * train_config.grad_accum
                       * world_size * train_config.seq_len)
    log(f'device={device} world_size={world_size} '
        f'params={raw_model.num_parameters():,} '
        f'tokens/step={tokens_per_step:,} '
        f'train_tokens={train_blocks.total_tokens:,} '
        f'fingerprint={fingerprint}')
    model.train()
    started = time.time()
    tokens_seen = step * tokens_per_step
    while step < train_config.max_steps:
        lr = lr_at_step(step, train_config)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        num_passes = passes_for_step(step)
        loss_value = 0.0
        for micro in range(train_config.grad_accum):
            inputs, targets = train_blocks.next_batch(train_config.batch_size)
            # Skip other ranks' blocks so ranks never share data.
            for _ in range(world_size - 1):
                train_blocks.next_batch(train_config.batch_size)
            inputs_t = torch.as_tensor(inputs, device=device)
            targets_t = torch.as_tensor(targets, device=device)
            with torch.autocast(device_type=device.type,
                                dtype=amp_dtype(device),
                                enabled=device.type == 'cuda'):
                loss = compute_loss(
                    model, inputs_t, targets_t, num_passes,
                    update=step * train_config.grad_accum + micro,
                    rank=rank)
            scaler.scale(loss / train_config.grad_accum).backward()
            loss_value += float(loss.detach()) / train_config.grad_accum
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train_config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        tokens_seen += tokens_per_step
        if step % 50 == 0 or step == 1:
            elapsed = time.time() - started
            log(f'step {step}/{train_config.max_steps} '
                f'log ppl {loss_value:.4f} lr {lr:.2e} '
                f'grad_norm {float(grad_norm):.3f} passes {num_passes} '
                f'{tokens_seen / max(elapsed, 1e-9):,.0f} tokens/s')
            history['train'].append([step, loss_value])
        if rank == 0 and step % train_config.eval_every == 0:
            val_loss = evaluate(raw_model, val_blocks,
                                train_config.batch_size, device)
            history['val'].append([step, val_loss])
            log(f'step {step} val log ppl {val_loss:.4f}')
            model.train()
        if rank == 0 and (step % train_config.save_every == 0
                          or step == train_config.max_steps):
            blocks_consumed = step * train_config.batch_size \
                * train_config.grad_accum * world_size
            save_checkpoint(
                os.path.join(train_config.output_dir, 'latest.pt'),
                raw_model, optimizer, step, blocks_consumed, fingerprint,
                model_config, train_config, history)
            log(f'saved checkpoint at step {step}')
    if distributed:
        torch.distributed.destroy_process_group()
    return history
