# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import argparse
import sys
from pathlib import Path

import torch.multiprocessing as mp

_TEXT_ROOT = str(Path(__file__).resolve().parents[1])
if _TEXT_ROOT not in sys.path:
    sys.path.insert(0, _TEXT_ROOT)

from scripts.eval import run_mp_eval  # noqa: E402
from utils.dist_utils import find_free_port  # noqa: E402


def main(args: argparse.Namespace):
    if (
        isinstance(args.ngpus, bool)
        or not isinstance(args.ngpus, int)
        or args.ngpus <= 0
    ):
        raise ValueError(f"ngpus must be positive, got {args.ngpus}.")
    if (
        isinstance(args.batch_size, bool)
        or not isinstance(args.batch_size, int)
        or args.batch_size <= 0
        or args.batch_size % args.ngpus != 0
    ):
        raise ValueError(
            f"batch_size ({args.batch_size}) must be positive and divisible by "
            f"ngpus ({args.ngpus})."
        )
    if (
        isinstance(args.sampling_steps, bool)
        or not isinstance(args.sampling_steps, int)
        or args.sampling_steps <= 0
    ):
        raise ValueError(
            f"sampling_steps must be a positive integer, got {args.sampling_steps!r}."
        )
    if args.eval_perplexity and (
        isinstance(args.perplexity_n_samples, bool)
        or not isinstance(args.perplexity_n_samples, int)
        or args.perplexity_n_samples <= 0
        or args.perplexity_n_samples % args.ngpus != 0
    ):
        raise ValueError(
            f"perplexity_n_samples ({args.perplexity_n_samples}) must be positive "
            f"and divisible by ngpus ({args.ngpus}) when --eval_perplexity is enabled."
        )
    n_discretization = getattr(args, "n_discretization", 1024)
    if (
        isinstance(n_discretization, bool)
        or not isinstance(n_discretization, int)
        or n_discretization <= 0
    ):
        raise ValueError(
            f"n_discretization must be a positive integer, got {n_discretization!r}."
        )
    cache_dir = getattr(args, "cache_dir", None)
    port = find_free_port()
    per_gpu_perplexity_samples = (
        args.perplexity_n_samples // args.ngpus if args.eval_perplexity else 0
    )

    if args.ngpus == 1:
        run_mp_eval(
            rank=0,
            world_size=1,
            seed=args.seed,
            work_dir=args.work_dir,
            batch_size=args.batch_size // args.ngpus,
            sampling_steps=args.sampling_steps,
            eval_elbo=args.eval_elbo,
            eval_perplexity=args.eval_perplexity,
            elbo_data=args.elbo_data,
            perplexity_n_samples=per_gpu_perplexity_samples,
            port=port,
            n_discretization=n_discretization,
            cache_dir=cache_dir,
        )
    else:
        mp.spawn(
            run_mp_eval,
            args=(
                args.ngpus,
                args.seed,
                args.work_dir,
                args.batch_size // args.ngpus,
                args.sampling_steps,
                args.eval_elbo,
                args.eval_perplexity,
                args.elbo_data,
                per_gpu_perplexity_samples,
                port,
                n_discretization,
                cache_dir,
            ),
            nprocs=args.ngpus,
            join=True,
        )


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained discrete Flow Matching text model "
            "(generalized KL / ELBO and/or GPT-2 Large generative perplexity)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--work_dir",
        type=str,
        required=True,
        default=argparse.SUPPRESS,
        help="Training output directory (containing checkpoints/run_config.yaml or .hydra/config.yaml) or direct path to a .pth checkpoint.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (offset by rank in multi-GPU runs).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Global evaluation batch size split evenly across --ngpus (must be divisible by --ngpus).",
    )
    parser.add_argument(
        "--ngpus",
        type=int,
        default=8,
        help="Number of GPUs (or CPU ranks if CUDA is unavailable) to spawn.",
    )
    parser.add_argument(
        "--eval_elbo",
        action="store_true",
        help="Compute generalized KL (nats/token) and exp(KL) on the validation split.",
    )
    parser.add_argument(
        "--eval_perplexity",
        action="store_true",
        help="Generate samples and score generative perplexity using gpt2-large (~3.2 GB FP32 download).",
    )

    # Perplexity parameters
    parser.add_argument(
        "--sampling_steps",
        type=int,
        default=1024,
        help="Number of discrete Euler sampling steps for --eval_perplexity.",
    )
    parser.add_argument(
        "--perplexity_n_samples",
        type=int,
        default=1024,
        help="Total number of generated samples for --eval_perplexity (must be divisible by --ngpus).",
    )

    # ELBO parameters
    parser.add_argument(
        "--elbo_data",
        type=str,
        default="wikitext103",
        help="Validation dataset name for --eval_elbo (defaults to wikitext103 regardless of cfg.data.valid).",
    )
    parser.add_argument(
        "--n_discretization",
        type=int,
        default=1024,
        help="Number of stratified time points per batch for --eval_elbo.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Optional HuggingFace dataset cache directory override (defaults to cfg.data.cache_dir from the run config).",
    )
    return parser


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    if not args.eval_elbo and not args.eval_perplexity:
        parser.error("Specify at least one of --eval_elbo or --eval_perplexity.")
    main(args)
