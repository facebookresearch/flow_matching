# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

_TEXT_ROOT = str(Path(__file__).resolve().parents[1])
if _TEXT_ROOT not in sys.path:
    sys.path.insert(0, _TEXT_ROOT)

from data import data
from flow_matching.loss import MixturePathGeneralizedKL

from logic import evaluate, flow, generate

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from transformers import GPT2TokenizerFast
from utils import checkpointing


def run_eval(
    rank: int,
    seed: int,
    work_dir: str,
    batch_size: int,
    perplexity_n_samples: int,
    sampling_steps: int,
    eval_perplexity: bool,
    eval_elbo: bool,
    elbo_data: str,
    world_size: int,
    n_discretization: int = 1024,
    cache_dir: Optional[str] = None,
) -> None:
    torch.manual_seed(seed + rank)

    # Load experiment config before creating any output directories so a mistyped
    # --work_dir does not leave empty directories behind.
    try:
        cfg = checkpointing.load_cfg_from_path(work_dir=work_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find a saved run config under {work_dir!r}. "
            "Pass --work_dir pointing to a training output directory containing "
            "checkpoints/run_config.yaml or .hydra/config.yaml (or a .pth checkpoint)."
        ) from exc

    work_dirs = checkpointing.get_work_dirs(work_dir=work_dir, rank=rank)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    if not eval_perplexity and not eval_elbo and rank == 0:
        print(
            "Warning: neither --eval_elbo nor --eval_perplexity is enabled; "
            "nothing to evaluate."
        )

    # Data
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    vocab_size = tokenizer.vocab_size

    # Flow matching
    path = flow.get_path(
        scheduler_type=cfg.flow.scheduler_type, exponent=cfg.flow.exponent
    )
    loss_fn = flow.get_loss_function(loss_function=cfg.flow.loss_function, path=path)
    # Elbo may have singularity at 1
    time_epsilon = 1e-3 if isinstance(loss_fn, MixturePathGeneralizedKL) else 0.0

    source_distribution = flow.get_source_distribution(
        source_distribution=cfg.flow.source_distribution, vocab_size=vocab_size
    )

    model = checkpointing.load_model_from_path(
        work_dir=work_dirs.checkpoint,
        device=device,
        source_distribution=source_distribution,
        cfg=cfg.model,
        vocab_size=vocab_size,
    )
    # Unwrap DDP for evaluation so uneven per-rank shards cannot hang DDP collectives,
    # and release the outer DDP wrapper immediately to free unused Reducer buckets.
    eval_model = model.module if isinstance(model, DDP) else model
    del model
    eval_model.eval()

    if cfg.model.compile:
        eval_model = torch.compile(eval_model)
        torch.set_float32_matmul_precision("high")

    if eval_perplexity:
        if perplexity_n_samples <= 0 or batch_size <= 0:
            raise ValueError(
                f"perplexity_n_samples ({perplexity_n_samples}) and batch_size "
                f"({batch_size}) must be positive."
            )

        samples = []
        remaining = perplexity_n_samples
        while remaining > 0:
            cur_batch = min(batch_size, remaining)
            samples.append(
                generate.generate_samples(
                    model=eval_model,
                    step=0,
                    sample_dir=None,
                    vocab_size=vocab_size,
                    tokenizer=tokenizer,
                    rank=rank,
                    device=device,
                    path=path,
                    source_distribution=source_distribution,
                    sample_batch_size=cur_batch,
                    sequence_length=cfg.model.length,
                    sampling_steps=sampling_steps,
                    time_epsilon=time_epsilon,
                    verbose=(rank == 0),
                )
            )
            remaining -= cur_batch
            dist.barrier()

        all_samples = torch.cat(samples, dim=0)

        # Write all generated samples for this rank once so batches do not overwrite each other.
        file_name = work_dirs.samples / "iter_0" / f"sample_{rank}.txt"
        file_name.parent.mkdir(exist_ok=True, parents=True)
        with open(file_name, "w", encoding="utf-8") as file:
            for sentence in tokenizer.batch_decode(all_samples):
                file.write(f"{sentence}\n{'=' * 20} New sample {'=' * 20}\n")

        perplexity = evaluate.compute_perplexity(
            samples=all_samples,
            perplexity_batch_size=cfg.eval.perplexity_batch_size,
        )
        dist.all_reduce(perplexity, dist.ReduceOp.SUM)
        perplexity = perplexity / world_size

        entropy = evaluate.compute_entropy(samples=all_samples)
        dist.all_reduce(entropy, dist.ReduceOp.SUM)
        entropy = entropy / world_size

        if rank == 0:
            print(f"Perplexity: {perplexity:.2f}, Entropy: {entropy:.2f}")

    if eval_elbo:
        data_state = data._get_dataset(
            name=elbo_data,
            mode="validation",
            cache_dir=cache_dir if cache_dir is not None else cfg.data.cache_dir,
            block_size=cfg.model.length,
            num_proc=cfg.data.num_workers,
            batch_size=batch_size * world_size,
            ngpus=world_size,
        )

        # Shard without DistributedSampler padding so every validation sequence
        # is evaluated exactly once across ranks even when N % world_size != 0.
        shard_indices = list(range(rank, len(data_state.dataset), world_size))
        eval_dataset = Subset(data_state.dataset, shard_indices)

        dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=torch.cuda.is_available(),
            shuffle=False,
        )

        elbo, num_elements = evaluate.estimate_likelihood(
            model=eval_model,
            dataloader=dataloader,
            source_distribution=source_distribution,
            n_discretization=n_discretization,
            device=device,
            batch_size=batch_size,
            path=path,
            verbose=(rank == 0),
        )
        dist.barrier()

        dist.all_reduce(elbo, dist.ReduceOp.SUM)
        dist.all_reduce(num_elements, dist.ReduceOp.SUM)

        if rank == 0:
            if num_elements.item() <= 0:
                raise ValueError("Validation dataloader produced zero elements.")
            mean_kl_tensor = elbo / num_elements
            mean_kl = mean_kl_tensor.item()
            ppl_estimate = torch.exp(mean_kl_tensor.double()).item()
            print(
                f"Generalized KL (nats/token): {mean_kl:.4f}, "
                f"exp(KL) (perplexity estimate): {ppl_estimate:.2f}"
            )


def setup(rank: int, world_size: int, port: int) -> None:
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        n_cuda = torch.cuda.device_count()
        if world_size > n_cuda or not (0 <= rank < n_cuda):
            raise RuntimeError(
                f"Requested --ngpus {world_size} (rank={rank}), but only "
                f"{n_cuda} CUDA device(s) are available; pass --ngpus {n_cuda} "
                "(or fewer) for this host."
            )
        torch.cuda.set_device(rank)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    timeout = datetime.timedelta(minutes=30)
    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timeout)


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _restore_master_env(prev_addr: object, prev_port: object) -> None:
    if prev_addr is None:
        os.environ.pop("MASTER_ADDR", None)
    else:
        os.environ["MASTER_ADDR"] = str(prev_addr)
    if prev_port is None:
        os.environ.pop("MASTER_PORT", None)
    else:
        os.environ["MASTER_PORT"] = str(prev_port)


def run_mp_eval(
    rank: int,
    world_size: int,
    seed: int,
    work_dir: str,
    batch_size: int,
    sampling_steps: int,
    eval_elbo: bool,
    eval_perplexity: bool,
    elbo_data: str,
    perplexity_n_samples: int,
    port: int,
    n_discretization: int = 1024,
    cache_dir: Optional[str] = None,
) -> None:
    prev_addr = os.environ.get("MASTER_ADDR")
    prev_port = os.environ.get("MASTER_PORT")
    initialized_here = False
    try:
        setup(rank=rank, world_size=world_size, port=port)
        initialized_here = True
        run_eval(
            rank=rank,
            seed=seed,
            work_dir=work_dir,
            batch_size=batch_size,
            sampling_steps=sampling_steps,
            eval_elbo=eval_elbo,
            eval_perplexity=eval_perplexity,
            elbo_data=elbo_data,
            world_size=world_size,
            perplexity_n_samples=perplexity_n_samples,
            n_discretization=n_discretization,
            cache_dir=cache_dir,
        )
    finally:
        if initialized_here:
            cleanup()
        _restore_master_env(prev_addr, prev_port)
