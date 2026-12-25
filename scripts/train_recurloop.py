"""Prepare data and train Recurloop + XSA with PyTorch (Kaggle).

Examples:
    # Smoke: tiny model, synthetic shards, a few CPU steps.
    python scripts/train_recurloop.py --smoke

    # Kaggle T4 x2 (run through torchrun for both GPUs):
    torchrun --nproc_per_node=2 scripts/train_recurloop.py \
        --token-budget 1000000000 --max-steps 30000 \
        --data-dir /kaggle/working/data/elice-ko \
        --output-dir /kaggle/working/checkpoints/recurloop-ko

Data preparation streams eliceai/korean-fineweb-edu-demo and stops
at --token-budget; rerunning with the same budget reuses the shards,
and training resumes from latest.pt in --output-dir.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from torch_impl.data import (
    load_tokenizer, prepare_shards, stream_elice, train_tokenizer)
from torch_impl.model import RecurloopConfig
from torch_impl.train import TrainConfig, train


def smoke_data(data_dir: str, tokenizer_path: str) -> None:
    """Synthetic Korean shards + tiny tokenizer for smoke mode."""
    texts = [
        '한국의 수도는 서울이며 한강이 도시를 가로질러 흐른다. '
        '서울은 오랜 역사를 가진 도시로 많은 사람들이 모여 산다.',
        '고양이는 작은 포유동물로 날카로운 발톱과 뛰어난 균형 감각을 '
        '가지고 있다. 낮에는 잠을 자고 밤에 활동하는 경우가 많다.',
        '물은 섭씨 백 도에서 끓고 영 도에서 언다. 온도가 오르면 '
        '분자 운동이 활발해져 액체에서 기체로 상태가 변한다.',
    ] * 200
    if not os.path.exists(tokenizer_path):
        train_tokenizer(iter(texts), tokenizer_path, vocab_size=1024)
    tokenizer = load_tokenizer(tokenizer_path)
    prepare_shards(iter(texts), tokenizer, data_dir, max_tokens=200_000,
                   val_tokens=5_000, shard_tokens=50_000,
                   source='smoke-synthetic', tokenizer_path=tokenizer_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--token-budget', type=int, default=1_000_000_000)
    parser.add_argument('--tokenizer', default='data/tokenizer-recurloop.json')
    parser.add_argument('--tokenizer-docs', type=int, default=100_000)
    parser.add_argument('--reuse-tokenizer', default=None,
                        help='existing tokenizer.json to reuse instead '
                             'of training a new one')
    parser.add_argument('--data-dir', default='data/elice-ko')
    parser.add_argument('--output-dir', default='checkpoints/recurloop-ko')
    parser.add_argument('--max-steps', type=int, default=30_000)
    parser.add_argument('--batch-size', type=int, default=16,
                        help='per GPU (32 OOMs on Kaggle T4 16GB)')
    parser.add_argument('--grad-accum', type=int, default=2)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--core-iterations', type=int, default=8,
                        help='core loop depth T (official default 8; '
                             'lower values such as 4 trade depth '
                             'for speed; checkpoints do not resume '
                             'across T values)')
    parser.add_argument('--lr', type=float, default=6e-4)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--no-compile', action='store_true',
                        help='disable torch.compile')
    parser.add_argument('--compile-mode', default='default',
                        choices=['default', 'reduce-overhead',
                                 'max-autotune'],
                        help='torch.compile mode; reduce-overhead '
                             'uses CUDA graphs (benchmark first: '
                             'DDP interaction can be fragile)')
    parser.add_argument('--gradient-checkpointing',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='recompute block activations in backward '
                             '(default on; try off with --batch-size 16 '
                             '--grad-accum 2 for speed if memory fits)')
    parser.add_argument('--benchmark-steps', type=int, default=0,
                        help='run this many steps without saving or '
                             'evaluating, logging every 5 steps, to '
                             'measure tokens/s before committing budget')
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()

    if args.smoke:
        tokenizer_path = os.path.join(args.data_dir, 'tokenizer.json')
        smoke_data(args.data_dir, tokenizer_path)
        model_config = RecurloopConfig(
            vocab_size=1024, embed_dim=64, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=128, core_iterations=2)
        train_config = TrainConfig(
            data_dir=args.data_dir, output_dir=args.output_dir,
            seq_len=64, batch_size=4, grad_accum=1, max_steps=4,
            warmup_steps=2, eval_every=2, save_every=2, smoke=True)
        train(model_config, train_config, resume=not args.no_resume)
        return

    tokenizer_path = args.reuse_tokenizer or args.tokenizer
    if not os.path.exists(tokenizer_path):
        print(f'training tokenizer on {args.tokenizer_docs:,} documents')
        train_tokenizer(stream_elice(max_docs=args.tokenizer_docs),
                        tokenizer_path, vocab_size=16384)
    tokenizer = load_tokenizer(tokenizer_path)
    metadata = prepare_shards(
        stream_elice(), tokenizer, args.data_dir,
        max_tokens=args.token_budget, tokenizer_path=tokenizer_path)
    print(f"shards ready: train {metadata['train_tokens']:,} tokens, "
          f"val {metadata['val_tokens']:,} tokens")
    if args.prepare_only:
        return
    model_config = RecurloopConfig(
        core_iterations=args.core_iterations,
        gradient_checkpointing=args.gradient_checkpointing)
    benchmark = args.benchmark_steps > 0
    train_config = TrainConfig(
        data_dir=args.data_dir, output_dir=args.output_dir,
        seq_len=args.seq_len, batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.benchmark_steps if benchmark else args.max_steps,
        lr=args.lr, compile=not args.no_compile,
        compile_mode=args.compile_mode,
        log_every=5 if benchmark else 50,
        eval_every=10 ** 9 if benchmark else 500,
        save_every=10 ** 9 if benchmark else 500,
        benchmark=benchmark)
    train(model_config, train_config,
          resume=not args.no_resume and not benchmark)


if __name__ == '__main__':
    main()
