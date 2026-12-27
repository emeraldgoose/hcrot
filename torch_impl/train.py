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

import contextlib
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
    batch_size: int = 16          # per GPU (32 OOMs on T4 16GB)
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
    benchmark: bool = False  # measure speed only; never checkpoint
    # Continued pretraining (phase 2): initialize weights and
    # optimizer from a finished phase-1 checkpoint, restart the LR
    # schedule at a fraction of the original peak, and train on
    # fresh shards (see prepare_shards skip_tokens). Explicit flag:
    # a phase-1 checkpoint in output_dir must never be resumed
    # silently under the phase-2 schedule, or vice versa.
    continued: bool = False
    init_checkpoint: str = ''
    lr_restart_fraction: float = 0.4
    compile: bool = True          # torch.compile on CUDA
    compile_mode: str = 'default'  # or 'reduce-overhead' (CUDA graphs)
    log_every: int = 50

    def to_dict(self) -> dict:
        return asdict(self)


def config_fingerprint(model_config: RecurloopConfig,
                       train_config: TrainConfig) -> str:
    """Hash of everything that changes the math or the data order.

    The continued-pretraining fields enter the payload only when
    set, so a phase-1 checkpoint keeps the fingerprint it was
    saved with and phase 2 can verify it explicitly before
    initializing from it. Phase-2 checkpoints get a different
    fingerprint, so neither phase can resume the other's
    checkpoint by accident.
    """
    payload = {
        'model': model_config.to_dict(),
        'seq_len': train_config.seq_len,
        'batch_size': train_config.batch_size,
        'grad_accum': train_config.grad_accum,
    }
    if train_config.continued:
        payload['continued'] = True
        payload['lr_restart_fraction'] = train_config.lr_restart_fraction
        # data_dir is deliberately excluded: the same phase-2
        # shards may be mounted under /kaggle/input in one session
        # and prepared under /kaggle/working in another.
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def phase1_fingerprint(model_config: RecurloopConfig,
                       train_config: TrainConfig) -> str:
    """Fingerprint a finished phase-1 checkpoint must carry."""
    from dataclasses import replace

    return config_fingerprint(
        model_config, replace(train_config, continued=False))


def session_tokens_per_second(step: int, start_step: int,
                              tokens_per_step: int,
                              elapsed_seconds: float) -> float:
    """Throughput of this session only.

    Counting tokens from step 0 would inflate the rate after a
    resume: the numerator would include tokens trained in earlier
    sessions while the denominator only covers this one.
    """
    session_tokens = max(0, step - start_step) * tokens_per_step
    return session_tokens / max(elapsed_seconds, 1e-9)


def lr_peak(config: TrainConfig) -> float:
    """Schedule peak: the restart fraction applies in phase 2 only.

    ``config.lr`` always records the original phase-1 peak, so the
    fraction is unambiguous in saved configs and logs.
    """
    if config.continued:
        return config.lr * config.lr_restart_fraction
    return config.lr


def lr_at_step(step: int, config: TrainConfig) -> float:
    """Warmup then cosine anneal over ``max_steps`` local steps.

    In continued pretraining ``step`` counts phase-2 steps from 0
    and ``max_steps`` is the added-step horizon, so the schedule
    re-warms to the restart peak and anneals to
    ``min_lr_ratio`` of that peak by the end of phase 2.
    """
    peak = lr_peak(config)
    if step < config.warmup_steps:
        return peak * (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(
        1, config.max_steps - config.warmup_steps)
    progress = min(1.0, progress)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return peak * (config.min_lr_ratio
                   + (1 - config.min_lr_ratio) * cosine)


def save_checkpoint(path: str, model, optimizer, step: int,
                    blocks_consumed: int, fingerprint: str,
                    model_config: RecurloopConfig,
                    train_config: TrainConfig, history: dict,
                    base_step: int = 0) -> None:
    """Atomic checkpoint write (temp file + replace).

    ``step`` counts steps of the current phase; ``base_step`` is
    the step the phase started from (phase-1 length in continued
    pretraining), so total trained steps are ``base_step + step``.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,
        'base_step': base_step,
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
            'move the checkpoint to start fresh. For continued '
            'pretraining, do not copy the phase-1 checkpoint into '
            'the phase-2 output dir; pass it as --init-checkpoint '
            'with --continued instead.')
    model.load_state_dict(state['model'])
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
    return state


def load_init_checkpoint(path: str, model, optimizer,
                         model_config: RecurloopConfig,
                         train_config: TrainConfig) -> dict:
    """Initialize continued pretraining from a phase-1 checkpoint.

    Weights and optimizer moments carry over (the LR schedule
    overrides the optimizer's stored LR every step); step and
    data position restart at 0 for the fresh phase-2 shards. The
    checkpoint must carry the phase-1 fingerprint for this exact
    architecture/batch configuration, so a checkpoint from a
    different run cannot slip in silently.
    """
    if not os.path.exists(path):
        raise RuntimeError(
            f'continued pretraining needs a phase-1 checkpoint at '
            f'{path}; attach the phase-1 output as a Kaggle Dataset '
            'input and point --init-checkpoint at its latest.pt.')
    state = torch.load(path, map_location='cpu', weights_only=False)
    expected = phase1_fingerprint(model_config, train_config)
    if state.get('fingerprint') != expected:
        raise RuntimeError(
            f'init checkpoint fingerprint {state.get("fingerprint")} '
            f'does not match the phase-1 config {expected}; refusing '
            'to continue from a different architecture or batch '
            'configuration.')
    if state.get('base_step', 0):
        raise RuntimeError(
            'init checkpoint is itself a continued-pretraining '
            f"checkpoint (base_step={state['base_step']}); resume it "
            'from the phase-2 output dir instead of initializing '
            'another phase from it.')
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
                 update: int = 0, rank: int = 0, initial_states=None):
    """Mean cross-entropy over passes >= 2 (log perplexity).

    ``update``/``rank`` seed the per-pass core initial states
    (official protocol), so each training step sees fresh states
    while evaluation at ``update=0`` is deterministic. Document
    boundary feedback masking is derived inside the model.
    """
    all_logits = model(inputs, num_passes=num_passes,
                       return_all_passes=True, update=update, rank=rank,
                       initial_states=initial_states,
                       first_pass_logits=False)
    losses = []
    for logits in all_logits[1:]:
        # No .float() copy of the (bsz*seq, vocab) logits: autocast
        # already runs cross-entropy in fp32.
        losses.append(F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1)))
    return torch.stack(losses).mean()


def sample_initial_states(raw_model, inputs, num_passes: int,
                          update: int, rank: int):
    """Core initial states, sampled eagerly outside torch.compile.

    The seeded Generator construction inside the compiled forward
    caused a Dynamo graph break every pass; sampling here (same
    seed protocol) keeps the compiled graph whole and lets CUDA
    graphs capture static-shape inputs.
    """
    shape = tuple(inputs.shape) + (raw_model.config.embed_dim,)
    return [raw_model._initial_state_for_pass(
        shape, pass_index, update, rank, None, inputs.device)
        for pass_index in range(num_passes)]


@torch.no_grad()
def evaluate(model, blocks: EpochBlocks, batch_size: int,
             device, batches: int = 10) -> float:
    was_training = model.training
    model.eval()
    blocks.seek(0)
    total = None
    for _ in range(batches):
        inputs, targets = blocks.next_batch(batch_size)
        inputs_t = _to_device(inputs, device)
        targets_t = _to_device(targets, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device),
                            enabled=device.type == 'cuda'):
            loss = compute_loss(
                model, inputs_t, targets_t, num_passes=2,
                initial_states=sample_initial_states(
                    model, inputs_t, 2, update=0, rank=0))
        total = loss.detach() if total is None else total + loss.detach()
    if was_training:
        model.train()
    return float(total) / batches


def _to_device(array, device):
    """NumPy batch to device tensor via pinned memory when on CUDA."""
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == 'cuda':
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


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
    if train_config.continued:
        if not 0.3 <= train_config.lr_restart_fraction <= 0.5:
            raise ValueError(
                'lr_restart_fraction must be within [0.3, 0.5] of '
                f'the original peak, got '
                f'{train_config.lr_restart_fraction}')
        if train_config.benchmark:
            raise ValueError(
                'benchmark mode does not load the init checkpoint; '
                'drop --continued for speed measurements')
    elif train_config.init_checkpoint:
        raise ValueError(
            'init_checkpoint requires continued=True (--continued); '
            'refusing to silently initialize from a checkpoint')
    torch.manual_seed(train_config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    require_cuda_for_distributed(world_size)
    if device.type == 'cuda':
        # Static shapes throughout: let cuDNN autotune once.
        # TF32 settings help Ampere+; T4 (Turing) has no TF32 or
        # bf16 tensor cores and runs the fp16 autocast path.
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    if distributed:
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        torch.distributed.init_process_group('nccl')

    model = Recurloop(model_config).to(device)
    if distributed:
        # broadcast_buffers=False: the only buffers are cached RoPE
        # tables, identical on every rank; broadcasting them each
        # forward is pure synchronization overhead.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=False)
    raw_model = model.module if distributed else model
    # Compile the (possibly DDP-wrapped) training module; checkpoints
    # still read raw_model.state_dict(), so no _orig_mod prefix leaks
    # into saved weights. If compilation fails on the first step we
    # fall back to the eager module and retry that step.
    train_model = model
    compile_active = bool(train_config.compile and device.type == 'cuda')
    if compile_active:
        # 'reduce-overhead' uses CUDA graphs: shapes here are
        # static and initial states are sampled outside the graph,
        # but DDP + CUDA graphs can still interact badly (gradient
        # buffers are captured), so it is a benchmark option, not
        # the default.
        train_model = torch.compile(model, mode=train_config.compile_mode)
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
    # Exactly-once guard: steps derived from a token budget can
    # exceed the blocks actually in the shards (the budget counts
    # validation tokens and shard tails are dropped), which would
    # wrap into a second epoch and repeat blocks at the tail.
    # Cap the horizon at the blocks available; the LR schedule
    # anneals over the capped horizon, a negligible change.
    blocks_per_step = (train_config.batch_size
                       * train_config.grad_accum * world_size)
    usable_steps = train_blocks.total_blocks // blocks_per_step
    if not train_config.benchmark \
            and train_config.max_steps > usable_steps:
        log(f'max_steps {train_config.max_steps:,} exceeds the '
            f'{usable_steps:,} steps of unseen blocks in '
            f'{train_config.data_dir}; capping to avoid repeating '
            'data at the tail')
        train_config.max_steps = usable_steps
    # Each rank reads a disjoint slice of the epoch permutation by
    # offsetting its start; blocks_consumed tracks the global count.
    step = 0
    base_step = 0
    history = {'train': [], 'val': []}
    checkpoint_path = latest_checkpoint(train_config.output_dir)
    if resume and checkpoint_path:
        state = load_checkpoint(checkpoint_path, raw_model, optimizer,
                                fingerprint)
        step = int(state['step'])
        base_step = int(state.get('base_step', 0))
        history = state.get('history', history)
        train_blocks.seek(int(state['blocks_consumed'])
                          + rank * train_config.batch_size)
        log(f'resumed at step {step} (total {base_step + step}) '
            f'from {checkpoint_path}')
    elif train_config.continued:
        state = load_init_checkpoint(
            train_config.init_checkpoint, raw_model, optimizer,
            model_config, train_config)
        base_step = int(state['step'])
        history = state.get('history', history)
        train_blocks.seek(rank * train_config.batch_size)
        log(f'continued pretraining from {train_config.init_checkpoint} '
            f'at phase-1 step {base_step}; LR restarts at '
            f'{lr_peak(train_config):.2e} '
            f'({train_config.lr_restart_fraction:.0%} of '
            f'{train_config.lr:.2e}) over {train_config.max_steps:,} '
            'added steps')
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
    start_step = step
    while step < train_config.max_steps:
        lr = lr_at_step(step, train_config)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        # Pass schedule and initial-state seeds follow the global
        # step so phase 2 does not replay phase 1's exact pattern.
        num_passes = passes_for_step(base_step + step)
        loss_total = None
        try:
            for micro in range(train_config.grad_accum):
                inputs, targets = train_blocks.next_batch(
                    train_config.batch_size)
                # Skip other ranks' blocks so ranks never share data;
                # skip() advances the cursor without materializing.
                train_blocks.skip(
                    (world_size - 1) * train_config.batch_size)
                inputs_t = _to_device(inputs, device)
                targets_t = _to_device(targets, device)
                update = (base_step + step) \
                    * train_config.grad_accum + micro
                initial_states = sample_initial_states(
                    raw_model, inputs_t, num_passes, update, rank)
                # Only the final micro-step needs the DDP gradient
                # all-reduce (~386MB of fp32 grads); syncing on
                # every accumulation step doubles that traffic.
                sync_context = model.no_sync() if (
                    distributed
                    and micro < train_config.grad_accum - 1) \
                    else contextlib.nullcontext()
                with sync_context:
                    with torch.autocast(device_type=device.type,
                                        dtype=amp_dtype(device),
                                        enabled=device.type == 'cuda'):
                        loss = compute_loss(
                            train_model, inputs_t, targets_t, num_passes,
                            update=update, rank=rank,
                            initial_states=initial_states)
                    scaler.scale(
                        loss / train_config.grad_accum).backward()
                detached = loss.detach() / train_config.grad_accum
                loss_total = detached if loss_total is None \
                    else loss_total + detached
        except Exception:
            if not compile_active:
                raise
            # Compilation failed (e.g. Triton unavailable): fall back
            # to eager, restore the data cursor, retry this step.
            log('torch.compile failed; falling back to eager execution')
            compile_active = False
            train_model = model
            optimizer.zero_grad(set_to_none=True)
            train_blocks.seek(
                step * train_config.batch_size * train_config.grad_accum
                * world_size + rank * train_config.batch_size)
            continue
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train_config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step % train_config.log_every == 0 or step == 1:
            # Only sync to host when actually logging.
            loss_value = float(loss_total)
            elapsed = time.time() - started
            rate = session_tokens_per_second(
                step, start_step, tokens_per_step, elapsed)
            log(f'step {step}/{train_config.max_steps} '
                f'(total {base_step + step}) '
                f'log ppl {loss_value:.4f} lr {lr:.2e} '
                f'grad_norm {float(grad_norm):.3f} passes {num_passes} '
                f'{rate:,.0f} tokens/s')
            history['train'].append([base_step + step, loss_value])
        if rank == 0 and step % train_config.eval_every == 0:
            val_loss = evaluate(raw_model, val_blocks,
                                train_config.batch_size, device)
            history['val'].append([base_step + step, val_loss])
            log(f'step {step} (total {base_step + step}) '
                f'val log ppl {val_loss:.4f}')
            model.train()
        if rank == 0 and not train_config.benchmark and (
                step % train_config.save_every == 0
                or step == train_config.max_steps):
            blocks_consumed = step * train_config.batch_size \
                * train_config.grad_accum * world_size
            save_checkpoint(
                os.path.join(train_config.output_dir, 'latest.pt'),
                raw_model, optimizer, step, blocks_consumed, fingerprint,
                model_config, train_config, history,
                base_step=base_step)
            log(f'saved checkpoint at step {step}')
    if distributed:
        torch.distributed.destroy_process_group()
    return history
