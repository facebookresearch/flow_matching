# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import logging
import os
from datetime import timedelta

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def cleanup_distributed_mode() -> None:
    if is_dist_avail_and_initialized():
        dist.destroy_process_group()


def _parse_local_gpu_index(env_var: str, fallback: int) -> int:
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if num_gpus <= 0:
        return 0
    raw = os.environ.get(env_var)
    if raw is not None and raw.isascii() and raw.isdigit():
        candidate = int(raw)
        return candidate if 0 <= candidate < num_gpus else fallback % num_gpus
    return fallback % num_gpus


def _parse_strict_int_env(name: str) -> int:
    raw = os.environ[name]
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer, got {raw!r}."
        ) from exc


def _validate_rank_and_world_size(rank: int, world_size: int, source: str) -> None:
    if world_size < 1:
        raise ValueError(
            f"Invalid distributed world_size={world_size} from {source} (must be >= 1)."
        )
    if not (0 <= rank < world_size):
        raise ValueError(
            f"Invalid distributed rank={rank} for world_size={world_size} from {source} "
            f"(must satisfy 0 <= rank < world_size)."
        )


def _slurm_ntasks(default: int) -> int:
    raw = os.environ.get("SLURM_NTASKS")
    if raw is not None:
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"SLURM_NTASKS must be a positive integer, got {raw!r}."
            ) from exc
        if val < 1:
            raise ValueError(f"SLURM_NTASKS must be a positive integer, got {val}.")
        return val
    return default


def init_distributed_mode(args) -> bool:
    if is_dist_avail_and_initialized():
        args.distributed = True
        args.rank = dist.get_rank()
        args.world_size = dist.get_world_size()
        req_dev = torch.device(args.device)
        if torch.cuda.is_available() and req_dev.type == "cuda":
            if req_dev.index is not None:
                args.gpu = req_dev.index
            else:
                local_rank_env = os.environ.get("LOCAL_RANK")
                num_gpus = torch.cuda.device_count()
                if (
                    local_rank_env is not None
                    and local_rank_env.isascii()
                    and local_rank_env.isdigit()
                ):
                    candidate = int(local_rank_env)
                    args.gpu = (
                        candidate
                        if 0 <= candidate < num_gpus
                        else torch.cuda.current_device()
                    )
                else:
                    args.gpu = torch.cuda.current_device()
            torch.cuda.set_device(args.gpu)
        else:
            args.gpu = 0
        logger.info(
            "Using caller-initialized process group (rank %d/%d, gpu=%d)",
            args.rank,
            args.world_size,
            args.gpu,
        )
        return False

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = _parse_strict_int_env("RANK")
        args.world_size = _parse_strict_int_env("WORLD_SIZE")
        _validate_rank_and_world_size(args.rank, args.world_size, "RANK/WORLD_SIZE")
        args.gpu = _parse_local_gpu_index("LOCAL_RANK", fallback=args.rank)
    elif (
        "SUBMITIT_LOCAL_GLOBALID" in os.environ
        and "SUBMITIT_LOCAL_NTASKS" in os.environ
    ):
        args.rank = _parse_strict_int_env("SUBMITIT_LOCAL_GLOBALID")
        args.world_size = _parse_strict_int_env("SUBMITIT_LOCAL_NTASKS")
        _validate_rank_and_world_size(args.rank, args.world_size, "SUBMITIT_LOCAL_*")
        args.gpu = _parse_local_gpu_index("SUBMITIT_LOCAL_LOCALID", fallback=args.rank)
    elif (
        "SLURM_PROCID" in os.environ
        and (
            os.environ.get("SLURM_JOB_NAME") != "bash"
            or getattr(args, "dist_url", "env://") != "env://"
            or ("MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ)
        )
        and (
            _slurm_ntasks(args.world_size) > 1
            or (
                os.environ.get("SLURM_JOB_NAME") != "bash"
                and (
                    getattr(args, "dist_url", "env://") != "env://"
                    or ("MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ)
                )
            )
        )
    ):
        args.rank = _parse_strict_int_env("SLURM_PROCID")
        args.world_size = _slurm_ntasks(args.world_size)
        _validate_rank_and_world_size(
            args.rank, args.world_size, "SLURM_PROCID/SLURM_NTASKS"
        )
        args.gpu = _parse_local_gpu_index("SLURM_LOCALID", fallback=args.rank)
    else:
        logger.info("Not using distributed mode")
        args.distributed = False
        return False

    args.distributed = True
    use_cuda = torch.cuda.is_available() and torch.device(args.device).type == "cuda"
    if use_cuda:
        torch.cuda.set_device(args.gpu)
        args.dist_backend = "nccl"
    else:
        args.dist_backend = "gloo"

    logger.info(
        "Distributed init (rank %d/%d, backend=%s, gpu=%d): %s",
        args.rank,
        args.world_size,
        args.dist_backend,
        args.gpu,
        args.dist_url,
    )
    dist.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
        timeout=timedelta(hours=1),
    )
    try:
        dist.barrier()
    except BaseException:
        cleanup_distributed_mode()
        raise
    return True
