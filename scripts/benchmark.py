"""Measure Huginn training-step throughput on this machine.

Runs forward + cross-entropy + backward (recompute, truncated) +
AdamW on random tokens and reports tokens/second. On Apple Silicon
use --backend mlx (the default) to measure the GPU; the first steps
are warmup (kernel compilation) and are not timed.

    python scripts/benchmark.py --batch-size 8 --seq-len 512
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from hcrot import layers
from hcrot.backend import set_backend
from hcrot.layers import CrossEntropyLoss
from hcrot.optim import AdamW


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='mlx', choices=['mlx', 'numpy'])
    parser.add_argument('--vocab-size', type=int, default=16384)
    parser.add_argument('--embed-dim', type=int, default=512)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--iterations', type=int, default=5,
                        help='fixed recurrent iterations r per step')
    parser.add_argument('--backprop-iterations', type=int, default=8)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()

    set_backend(args.backend)
    model = layers.Huginn(
        vocab_size=args.vocab_size, embed_dim=args.embed_dim,
        num_heads=args.num_heads, mean_iterations=args.iterations,
        backprop_iterations=args.backprop_iterations)
    optimizer = AdamW(model, lr_rate=1e-4)
    params = sum(p.size for _, p in model.named_parameters())
    print(f'backend={args.backend} params={params:,} '
          f'batch={args.batch_size} seq={args.seq_len} r={args.iterations} '
          f'k={args.backprop_iterations}')

    rng = np.random.default_rng(0)
    tokens = rng.integers(0, args.vocab_size, (args.batch_size, args.seq_len))
    targets = rng.integers(0, args.vocab_size, (args.batch_size, args.seq_len))
    if args.backend == 'mlx':
        # Keep logits on the GPU: the module boundary converts outputs
        # back to the input array kind, and the loss follows its input.
        import mlx.core as mx
        tokens = mx.array(tokens)
        targets = mx.array(targets)

    def step() -> float:
        logits = model(tokens, num_iterations=args.iterations)
        loss_fn = CrossEntropyLoss()
        loss = loss_fn(
            logits.reshape(-1, args.vocab_size),
            targets.reshape(-1))
        optimizer.update(loss_fn.backward().reshape(logits.shape))
        return float(loss)

    for _ in range(args.warmup):
        step()

    started = time.time()
    losses = [step() for _ in range(args.steps)]
    elapsed = time.time() - started
    tokens_per_step = args.batch_size * args.seq_len
    print(f'loss {losses[0]:.3f} -> {losses[-1]:.3f}')
    print(f'{elapsed / args.steps:.3f} s/step, '
          f'{tokens_per_step * args.steps / elapsed:,.0f} tokens/s')
    for budget in (100_000_000, 500_000_000, 1_000_000_000):
        hours = budget / (tokens_per_step * args.steps / elapsed) / 3600
        print(f'  {budget / 1e6:.0f}M tokens: about {hours:.1f} hours')

    if args.backend == 'mlx':
        try:
            import mlx.core as mx
            print(f'MLX peak memory: {mx.get_peak_memory() / 1e9:.2f} GB')
        except Exception:
            pass


if __name__ == '__main__':
    main()
