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

Continued pretraining (--continued) adds a second phase on fresh
tokens: prepare shards with --skip-tokens set to phase 1's actual
train+val token count so no document repeats, then initialize
from the phase-1 checkpoint with an LR restart:

    torchrun --nproc_per_node=2 scripts/train_recurloop.py \
        --continued --skip-tokens 1000367196 \
        --token-budget 1001000000 --max-steps 30518 \
        --reuse-tokenizer /kaggle/input/.../tokenizer-recurloop.json \
        --data-dir /kaggle/working/data/elice-ko-phase2 \
        --init-checkpoint /kaggle/input/.../latest.pt \
        --output-dir /kaggle/working/checkpoints/recurloop-ko-phase2 \
        --batch-size 8 --grad-accum 4 --core-iterations 4 \
        --no-gradient-checkpointing

SFT (--sft) fine-tunes a pretrained checkpoint on the full
KULLM-v2 dataset for one epoch with assistant-only loss:

    torchrun --nproc_per_node=2 scripts/train_recurloop.py --sft \
        --tokenizer /kaggle/working/data/tokenizer-recurloop.json \
        --init-checkpoint /kaggle/working/checkpoints/recurloop-ko/latest.pt \
        --output-dir /kaggle/working/checkpoints/recurloop-ko-sft \
        --batch-size 8 --grad-accum 4 --core-iterations 4 \
        --no-gradient-checkpointing
"""

import argparse
import os
import sys
import time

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
    parser.add_argument('--lr', type=float, default=6e-4,
                        help='phase-1 peak LR; continued pretraining '
                             'restarts at a fraction of this')
    parser.add_argument('--warmup-steps', type=int, default=500)
    parser.add_argument('--continued', action='store_true',
                        help='continued pretraining: initialize from '
                             '--init-checkpoint (phase-1 latest.pt), '
                             'restart LR, train on --skip-tokens '
                             'shards; output dir must be separate '
                             'from the phase-1 checkpoint dir')
    parser.add_argument('--skip-tokens', type=int, default=0,
                        help='discard this many tokenized tokens '
                             '(whole documents) before writing '
                             'shards; for phase 2 pass phase 1 '
                             'actual train+val tokens from its '
                             'metadata.json, not the nominal budget')
    parser.add_argument('--lr-restart-fraction', type=float,
                        default=0.4,
                        help='continued-pretraining LR peak as a '
                             'fraction of --lr (0.3-0.5)')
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
    parser.add_argument('--sft', action='store_true',
                        help='fine-tune on KULLM-v2 (full dataset, '
                             'assistant-only loss) instead of '
                             'pretraining')
    parser.add_argument('--init-checkpoint',
                        default='checkpoints/recurloop-ko/latest.pt',
                        help='pretrained checkpoint to start SFT from')
    parser.add_argument('--sft-epochs', type=int, default=1)
    parser.add_argument('--sft-lr', type=float, default=1e-4)
    args = parser.parse_args()

    if args.smoke and args.sft:
        # Tiny SFT smoke: synthetic chat examples, no download.
        from torch_impl.sft import SFTConfig, encode_example, train_sft

        tokenizer_path = os.path.join(args.data_dir, 'tokenizer.json')
        smoke_data(args.data_dir, tokenizer_path)
        tokenizer = load_tokenizer(tokenizer_path)
        pairs = [('한국의 수도는 어디인가요?', '', '서울입니다.'),
                 ('1 더하기 1은?', '', '2입니다.'),
                 ('인사해줘', '', '안녕하세요.')]
        examples = [encode_example(tokenizer, *pair)
                    for pair in pairs * 40]
        model_config = RecurloopConfig(
            vocab_size=1024, embed_dim=64, num_heads=4,
            prelude_layers=1, core_layers=1, coda_layers=1,
            hidden_dim=128, core_iterations=2)
        sft_config = SFTConfig(
            output_dir=args.output_dir, init_checkpoint='',
            seq_len=64, batch_size=4, grad_accum=1,
            val_examples=16, eval_every=5, save_every=5,
            warmup_steps=2, log_every=5)
        train_sft(model_config, sft_config, examples=examples,
                  resume=not args.no_resume)
        return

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

    if args.sft:
        from torch_impl.sft import SFTConfig, train_sft

        tokenizer = load_tokenizer(args.reuse_tokenizer or args.tokenizer)
        model_config = RecurloopConfig(
            core_iterations=args.core_iterations,
            gradient_checkpointing=args.gradient_checkpointing)
        sft_config = SFTConfig(
            output_dir=args.output_dir,
            init_checkpoint=args.init_checkpoint,
            seq_len=args.seq_len, batch_size=args.batch_size,
            grad_accum=args.grad_accum, epochs=args.sft_epochs,
            lr=args.sft_lr, compile=not args.no_compile,
            compile_mode=args.compile_mode)
        train_sft(model_config, sft_config, tokenizer=tokenizer,
                  resume=not args.no_resume)
        return

    if args.continued and args.skip_tokens <= 0:
        parser.error('--continued requires --skip-tokens > 0 so '
                     'phase 2 cannot silently retrain phase-1 '
                     'documents')
    if args.continued and args.benchmark_steps > 0:
        parser.error('--continued cannot combine with '
                     '--benchmark-steps')
    tokenizer_path = args.reuse_tokenizer or args.tokenizer
    if not os.path.exists(tokenizer_path):
        if args.continued or args.skip_tokens > 0:
            parser.error(
                f'tokenizer {tokenizer_path} not found; continued '
                'pretraining must reuse the phase-1 tokenizer '
                '(--reuse-tokenizer), never train a new one, or '
                'the token stream and embeddings would not match '
                'the checkpoint')
        print(f'training tokenizer on {args.tokenizer_docs:,} documents')
        train_tokenizer(stream_elice(max_docs=args.tokenizer_docs),
                        tokenizer_path, vocab_size=16384)
    tokenizer = load_tokenizer(tokenizer_path)
    # Under torchrun every rank runs this script; if shards are
    # not prepared yet, only rank 0 may write them or both ranks
    # race on the same shard files. Other ranks wait for the
    # metadata file, then prepare_shards returns it as a cache hit
    # (and still validates budget/skip/tokenizer).
    rank = int(os.environ.get('RANK', '0'))
    metadata_path = os.path.join(args.data_dir, 'metadata.json')
    if rank > 0 and not os.path.exists(metadata_path):
        print(f'rank {rank}: waiting for rank 0 to prepare shards')
        deadline = time.time() + 4 * 3600
        while not os.path.exists(metadata_path):
            if time.time() > deadline:
                parser.error(
                    'timed out waiting for rank 0 shard preparation; '
                    'run the data preparation cell first')
            time.sleep(10)
    metadata = prepare_shards(
        stream_elice(), tokenizer, args.data_dir,
        max_tokens=args.token_budget, tokenizer_path=tokenizer_path,
        skip_tokens=args.skip_tokens)
    print(f"shards ready: train {metadata['train_tokens']:,} tokens, "
          f"val {metadata['val_tokens']:,} tokens, "
          f"skip_tokens={metadata.get('skip_tokens', 0):,}")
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
        lr=args.lr, warmup_steps=args.warmup_steps,
        continued=args.continued,
        init_checkpoint=args.init_checkpoint if args.continued else '',
        lr_restart_fraction=args.lr_restart_fraction,
        compile=not args.no_compile,
        compile_mode=args.compile_mode,
        log_every=5 if benchmark else 50,
        eval_every=10 ** 9 if benchmark else 500,
        save_every=10 ** 9 if benchmark else 500,
        benchmark=benchmark)
    train(model_config, train_config,
          resume=not args.no_resume and not benchmark)


if __name__ == '__main__':
    main()
