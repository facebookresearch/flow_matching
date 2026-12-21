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


def main(args: argparse.Namespace):
    port = 12346

    if args.ngpus <= 0:
        raise ValueError(f"ngpus must be positive, got {args.ngpus}.")
    if args.batch_size <= 0 or args.batch_size % args.ngpus != 0:
        raise ValueError(
            f"batch_size ({args.batch_size}) must be positive and divisible by "
            f"ngpus ({args.ngpus})."
        )
    if args.eval_perplexity and (
        args.perplexity_n_samples <= 0 or args.perplexity_n_samples % args.ngpus != 0
    ):
        raise ValueError(
            f"perplexity_n_samples ({args.perplexity_n_samples}) must be positive "
            f"and divisible by ngpus ({args.ngpus}) when --eval_perplexity is enabled."
        )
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
        )
    else:
        mp.set_start_method("forkserver")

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
            ),
            nprocs=args.ngpus,
            join=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--work_dir", type=str, required=True)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--ngpus", type=int, default=8)

    parser.add_argument("--eval_elbo", action="store_true")
    parser.add_argument("--eval_perplexity", action="store_true")

    # Perplexity parameters
    parser.add_argument("--sampling_steps", type=int, default=1024)
    parser.add_argument("--perplexity_n_samples", type=int, default=1024)

    # ELBO parameters
    parser.add_argument("--elbo_data", type=str, default="wikitext103")

    args = parser.parse_args()
    main(args)
