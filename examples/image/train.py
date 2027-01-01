# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import copy
import datetime
import errno
import json
import logging
import os
import secrets
import socket
import stat
import sys
import time
from pathlib import Path
from typing import Any, cast, Dict, List, Optional, Sized, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
from models.model_configs import instantiate_model
from train_arg_parser import get_args_parser
from training import data_transform, distributed_mode
from training.edm_time_discretization import validate_edm_options
from training.eval_loop import (
    eval_model,
    validate_discrete_fm_steps,
    validate_ode_options,
)
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import _serialized_args, load_model, save_model
from training.train_loop import train_one_epoch

logger = logging.getLogger(__name__)


def _get_host_id() -> str:
    return socket.gethostname()


def _check_imagenet_data_path(data_path: str) -> None:
    if not Path(data_path).is_dir():
        raise FileNotFoundError(
            f"ImageNet dataset directory not found: {data_path!r}. "
            "Pass --data_path pointing to an ImageFolder directory containing "
            "class subfolders, or pass --dataset cifar10 to auto-download CIFAR-10."
        )


def _build_dataset(args: argparse.Namespace) -> torch.utils.data.Dataset:
    transform_train = data_transform.get_train_transform()
    if args.dataset == "imagenet":
        if (
            distributed_mode.is_dist_avail_and_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            world_size = torch.distributed.get_world_size()
            img_ds: Optional[torch.utils.data.Dataset] = None
            local_exc: Optional[Exception] = None
            try:
                _check_imagenet_data_path(args.data_path)
                img_ds = datasets.ImageFolder(args.data_path, transform=transform_train)
            except Exception as exc:
                local_exc = exc
            statuses: List[Optional[Tuple[Optional[str], Optional[int]]]] = [
                None
            ] * world_size
            status: Tuple[Optional[str], Optional[int]] = (
                (f"{type(local_exc).__name__}: {local_exc}", None)
                if local_exc is not None
                else (None, len(img_ds))  # type: ignore[arg-type]
            )
            torch.distributed.all_gather_object(statuses, status)
            if local_exc is not None:
                raise local_exc
            for peer, peer_status in enumerate(statuses):
                if peer_status is not None and peer_status[0] is not None:
                    raise RuntimeError(
                        f"Rank {peer} failed to load ImageNet dataset: {peer_status[0]}"
                    )
            lengths = [s[1] for s in statuses if s is not None]
            if len(set(lengths)) != 1:
                raise RuntimeError(
                    f"Ranks loaded different ImageNet dataset sizes: {lengths}."
                )
            if img_ds is None:
                raise RuntimeError("ImageNet dataset failed to initialize.")
            return img_ds
        _check_imagenet_data_path(args.data_path)
        return datasets.ImageFolder(args.data_path, transform=transform_train)
    if args.dataset == "cifar10":
        if distributed_mode.is_dist_avail_and_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            ds: Optional[torch.utils.data.Dataset] = None
            rank0_err: List[Optional[str]] = [None]
            if rank == 0:
                try:
                    ds = datasets.CIFAR10(
                        root=args.data_path,
                        train=True,
                        download=True,
                        transform=transform_train,
                    )
                except Exception as exc:
                    rank0_err[0] = f"{type(exc).__name__}: {exc}"
            torch.distributed.broadcast_object_list(rank0_err, src=0)
            if rank0_err[0] is not None:
                raise RuntimeError(
                    f"Rank 0 failed to prepare CIFAR-10 dataset: {rank0_err[0]}"
                )

            has_cache = ds is not None
            probe_err: Optional[str] = None
            if not has_cache:
                try:
                    ds = datasets.CIFAR10(
                        root=args.data_path,
                        train=True,
                        download=False,
                        transform=transform_train,
                    )
                    has_cache = True
                except RuntimeError:
                    has_cache = False
                except Exception as exc:
                    probe_err = f"rank {rank}: {type(exc).__name__}: {exc}"

            host = _get_host_id()
            rank_status: List[Any] = [None] * world_size
            torch.distributed.all_gather_object(
                rank_status, (rank, host, has_cache, probe_err)
            )
            first_probe_err = next(
                (e for _, _, _, e in rank_status if e is not None), None
            )
            if first_probe_err is not None:
                raise RuntimeError(
                    f"Peer failed to inspect CIFAR-10 cache: {first_probe_err}"
                )

            # Pick at most one leader rank per host missing a local cache so
            # multi-node local-storage peers never download concurrently.
            host_leaders: Dict[str, int] = {}
            for r_id, r_host, r_has, _ in rank_status:
                if not r_has and (
                    r_host not in host_leaders or r_id < host_leaders[r_host]
                ):
                    host_leaders[r_host] = r_id

            if host_leaders:
                leader_err: Optional[str] = None
                if rank == host_leaders.get(host):
                    try:
                        ds = datasets.CIFAR10(
                            root=args.data_path,
                            train=True,
                            download=True,
                            transform=transform_train,
                        )
                    except Exception as exc:
                        leader_err = (
                            f"rank {rank} ({host}): {type(exc).__name__}: {exc}"
                        )
                all_leader_errs: List[Optional[str]] = [None] * world_size
                torch.distributed.all_gather_object(all_leader_errs, leader_err)
                first_err = next((e for e in all_leader_errs if e is not None), None)
                if first_err is not None:
                    raise RuntimeError(
                        f"Host leader failed to prepare CIFAR-10 dataset: {first_err}"
                    )
                reopen_err: Optional[str] = None
                if ds is None:
                    try:
                        ds = datasets.CIFAR10(
                            root=args.data_path,
                            train=True,
                            download=False,
                            transform=transform_train,
                        )
                    except Exception as exc:
                        reopen_err = (
                            f"rank {rank} ({host}): {type(exc).__name__}: {exc}"
                        )
                all_reopen_errs: List[Optional[str]] = [None] * world_size
                torch.distributed.all_gather_object(all_reopen_errs, reopen_err)
                first_reopen_err = next(
                    (e for e in all_reopen_errs if e is not None), None
                )
                if first_reopen_err is not None:
                    raise RuntimeError(
                        f"Peer failed to reopen CIFAR-10 dataset: {first_reopen_err}"
                    )
            if ds is None:
                raise RuntimeError("CIFAR-10 dataset was not initialized.")
            return ds
        return datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def _build_eval_base_dataset(
    dataset_train: torch.utils.data.Dataset,
) -> torch.utils.data.Dataset:
    """Return a view of dataset_train using deterministic (non-flipped) eval transforms."""
    get_eval_tf = getattr(data_transform, "get_eval_transform", None)
    if callable(get_eval_tf) and hasattr(dataset_train, "transform"):
        eval_tf = get_eval_tf()
        if eval_tf is not None:
            eval_base = copy.copy(dataset_train)
            eval_base.transform = eval_tf  # type: ignore[attr-defined]
            if getattr(eval_base, "transforms", None) is not None:
                std_tf = getattr(
                    getattr(datasets, "vision", None), "StandardTransform", None
                )
                if callable(std_tf):
                    eval_base.transforms = std_tf(  # type: ignore[attr-defined]
                        eval_tf, getattr(eval_base, "target_transform", None)
                    )
            return eval_base
    return dataset_train


def _build_optimizer_and_scheduler(
    model: torch.nn.Module, args: argparse.Namespace
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    if args.lr <= 0:
        raise ValueError(f"Learning rate must be positive, got {args.lr}.")
    # Keep all model parameters in the optimizer group so checkpoints saved with
    # --use_ema remain compatible across resumes.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=tuple(args.optimizer_betas)
    )
    if args.decay_lr:
        end_factor = min(1.0, 1e-8 / args.lr)
        lr_schedule: torch.optim.lr_scheduler.LRScheduler = (
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                total_iters=max(args.epochs, 1),
                start_factor=1.0,
                end_factor=end_factor,
            )
        )
    else:
        lr_schedule = torch.optim.lr_scheduler.ConstantLR(
            optimizer, total_iters=max(args.epochs, 1), factor=1.0
        )
    return optimizer, lr_schedule


def _local_fid_sample_count(total_samples: int, world_size: int) -> int:
    per_rank = total_samples // world_size
    remainder = total_samples % world_size
    return per_rank + (1 if distributed_mode.get_rank() < remainder else 0)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Serialize JSON first, then replace ``path`` (or leaf symlink target) atomically.

    An existing file keeps its permission bits and a new file gets the umask default,
    matching ``open(path, "w")``.
    """
    serialized = json.dumps(payload, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = Path(os.path.realpath(path)) if path.is_symlink() else path
    try:
        old_mode: Optional[int] = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        old_mode = None
    tmp_path = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
    try:
        # Mode "x" is O_CREAT | O_EXCL: never opens a planted name and respects umask.
        with open(tmp_path, "x", encoding="utf-8") as tmp_file:
            if old_mode is not None and hasattr(os, "fchmod"):
                os.fchmod(tmp_file.fileno(), old_mode)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _append_log(output_dir: str, log_stats: Dict) -> None:
    if output_dir and distributed_mode.is_main_process():
        line = json.dumps(log_stats) + "\n"
        log_path = os.path.join(output_dir, "log.txt")
        # Follow a leaf symlink (logs on shared storage), respect process umask when
        # creating a new log file (via exclusive open("x"), avoiding permissive os.open
        # mode literals), and never block on or write to a FIFO or device.
        flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(log_path, flags)
        except FileNotFoundError:
            create_target = (
                os.path.realpath(log_path) if os.path.islink(log_path) else log_path
            )
            try:
                with open(create_target, "x", encoding="utf-8"):
                    pass
            except FileExistsError:
                pass
            try:
                fd = os.open(log_path, flags)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    raise ValueError(
                        f"Refusing to append to non-regular log file: {log_path!r}."
                    ) from exc
                raise
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                raise ValueError(
                    f"Refusing to append to non-regular log file: {log_path!r}."
                ) from exc
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(
                    f"Refusing to append to non-regular log file: {log_path!r}."
                )
            if hasattr(os, "set_blocking"):
                os.set_blocking(fd, True)
            with os.fdopen(fd, mode="a", encoding="utf-8") as f:
                fd = -1
                f.write(line)
        finally:
            if fd >= 0:
                os.close(fd)


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    created_pg = distributed_mode.init_distributed_mode(args)
    root_logger = logging.getLogger()
    prev_root_level = root_logger.level
    changed_root_level = not distributed_mode.is_main_process()
    if changed_root_level:
        root_logger.setLevel(logging.WARNING)
    try:
        _run(args)
    finally:
        if changed_root_level:
            root_logger.setLevel(prev_root_level)
        if created_pg:
            distributed_mode.cleanup_distributed_mode()


def _check_startup_args(args: argparse.Namespace) -> torch.device:
    """Run the startup checks on this rank and return the training device."""
    if args.discrete_flow_matching and args.cfg_scale != 0.0:
        raise ValueError(
            "CFG scaling is not supported with --discrete_flow_matching; "
            f"pass --cfg_scale 0.0 (got {args.cfg_scale})."
        )
    if args.discrete_flow_matching:
        validate_discrete_fm_steps(args.discrete_fm_steps)
    if not args.discrete_flow_matching and args.edm_schedule:
        validate_edm_options(args.ode_options)
    elif not args.discrete_flow_matching:
        validate_ode_options(args.ode_options)
    if (
        isinstance(args.accum_iter, bool)
        or not isinstance(args.accum_iter, int)
        or args.accum_iter < 1
    ):
        raise ValueError(
            f"accum_iter must be a positive integer, got {args.accum_iter!r}."
        )
    if isinstance(args.seed, bool) or not isinstance(args.seed, int) or args.seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {args.seed!r}.")
    if (
        isinstance(args.start_epoch, bool)
        or not isinstance(args.start_epoch, int)
        or args.start_epoch < 0
    ):
        raise ValueError(
            f"start_epoch must be a non-negative integer, got {args.start_epoch!r}."
        )
    if (
        isinstance(args.num_workers, bool)
        or not isinstance(args.num_workers, int)
        or args.num_workers < 0
    ):
        raise ValueError(
            f"num_workers must be a non-negative integer, got {args.num_workers!r}."
        )
    if args.discrete_flow_matching and float(args.time_factor) != 1.0:
        raise ValueError(
            "--time_factor != 1.0 is not supported with --discrete_flow_matching "
            f"(got {args.time_factor!r})."
        )
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested --device {args.device!r}, but no CUDA GPU is available; "
                "pass --device cpu to run on CPU."
            )
        n_cuda = torch.cuda.device_count()
        if device.index is not None and not (0 <= device.index < n_cuda):
            raise RuntimeError(
                f"Requested --device {args.device!r}, but only {n_cuda} CUDA device(s) "
                "are available."
            )
        if (
            getattr(args, "distributed", False)
            and getattr(args, "world_size", 1) > 1
            and device.index is not None
            and getattr(args, "gpu", None) is not None
            and device.index != args.gpu
        ):
            raise ValueError(
                f"Conflicting --device {args.device!r} under distributed launch "
                f"(assigned local GPU {args.gpu}); pass --device cuda so each rank "
                "uses its assigned GPU."
            )
    if args.resume:
        resume_str = os.fspath(args.resume)
        is_url = "://" in resume_str or resume_str.lower().startswith("file:/")
        if not is_url:
            try:
                st = os.stat(args.resume)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Resume checkpoint not found: {args.resume!r}."
                ) from None
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(
                    f"Resume checkpoint must be a regular file: {args.resume!r}."
                )
    if args.dataset == "imagenet":
        # The data directory can be on a rank-local disk too.
        _check_imagenet_data_path(args.data_path)
    return device


def _raise_startup_error_on_all_ranks(local_exc: Optional[Exception]) -> None:
    """Raise a startup failure on every rank together.

    Some checks depend on the rank (a --resume path on a rank-local disk, or a
    --device that matches only one rank's GPU). One gathered status keeps the
    other ranks from going on into the dataset collectives and waiting there
    until the process-group timeout.
    """
    if (
        distributed_mode.is_dist_avail_and_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        errors: List[Optional[str]] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(
            errors,
            None if local_exc is None else f"{type(local_exc).__name__}: {local_exc}",
        )
        if local_exc is not None:
            raise local_exc
        for peer, err in enumerate(errors):
            if err is not None:
                raise RuntimeError(f"Rank {peer} failed startup checks: {err}")
    elif local_exc is not None:
        raise local_exc


def _run(args: argparse.Namespace) -> None:
    startup_exc: Optional[Exception] = None
    device = torch.device("cpu")
    try:
        device = _check_startup_args(args)
    except Exception as exc:  # re-raised below on every rank together
        startup_exc = exc
    _raise_startup_error_on_all_ranks(startup_exc)
    logger.info("job dir: %s", os.path.dirname(os.path.realpath(__file__)))
    logger.info(
        "%s", str(argparse.Namespace(**_serialized_args(args))).replace(", ", ",\n")
    )

    seed = args.seed + distributed_mode.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    if device.type == "cuda":
        cudnn.benchmark = True

    logger.info("Initializing dataset: %s", args.dataset)
    dataset_train = _build_dataset(args)
    world_size = distributed_mode.get_world_size()
    global_rank = distributed_mode.get_rank()
    sampler_train: torch.utils.data.DistributedSampler[Any] = (
        torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=world_size, rank=global_rank, shuffle=True
        )
    )
    pin_mem = args.pin_mem and device.type == "cuda"
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=True,
    )
    dataset_len = len(cast(Sized, dataset_train))
    if (
        not args.eval_only
        and args.start_epoch < args.epochs
        and len(data_loader_train) == 0
    ):
        raise ValueError(
            f"Training data_loader has 0 batches (dataset size={dataset_len}, "
            f"batch_size={args.batch_size}, world_size={world_size}, drop_last=True)."
        )
    # Deterministically permute and shard evaluation without DistributedSampler
    # padding so every real image is counted once globally AND synthetic labels
    # cover all classes uniformly even on class-sorted datasets like ImageFolder.
    eval_gen = torch.Generator().manual_seed(args.seed)
    eval_perm = torch.randperm(dataset_len, generator=eval_gen).tolist()
    eval_indices = eval_perm[global_rank::world_size]
    dataset_eval_base = _build_eval_base_dataset(dataset_train)
    dataset_eval = torch.utils.data.Subset(dataset_eval_base, eval_indices)
    data_loader_eval = torch.utils.data.DataLoader(
        dataset_eval,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        shuffle=False,
        drop_last=False,
    )

    model = instantiate_model(
        architecture=args.dataset,
        is_discrete=args.discrete_flow_matching,
        use_ema=args.use_ema,
        time_factor=args.time_factor,
    ).to(device)
    model_without_ddp = model
    if args.distributed:
        model_device = next(model.parameters()).device
        ddp_device_ids = (
            [model_device.index]
            if model_device.type == "cuda" and model_device.index is not None
            else None
        )
        model = torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=True, device_ids=ddp_device_ids
        )
        model_without_ddp = model.module

    eff_batch_size = args.batch_size * args.accum_iter * world_size
    trainable_param_count = sum(
        p.numel() for p in model_without_ddp.parameters() if p.requires_grad
    )
    logger.info(
        "Model parameters (trainable): %d | lr: %.2e | accum_iter: %d | eff_batch_size: %d",
        trainable_param_count,
        args.lr,
        args.accum_iter,
        eff_batch_size,
    )

    optimizer, lr_schedule = _build_optimizer_and_scheduler(model_without_ddp, args)
    loss_scaler = NativeScaler(device=device.type)

    checkpoint_epoch = load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        lr_schedule=lr_schedule,
    )
    if args.output_dir and distributed_mode.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        if not args.eval_only:
            args_filepath = Path(args.output_dir) / "args.json"
            logger.info("Saving args to %s", args_filepath)
            _write_json_atomic(args_filepath, _serialized_args(args))

    local_fid_samples = _local_fid_sample_count(args.fid_samples, world_size)
    if args.eval_only:
        if not args.resume:
            logger.warning(
                "Running --eval_only without --resume: evaluating randomly initialized weights."
            )
        # Log and name snapshots with the evaluated checkpoint's epoch.
        eval_epoch = (
            checkpoint_epoch if checkpoint_epoch is not None else args.start_epoch
        )
        eval_stats = eval_model(
            model=model,
            data_loader=data_loader_eval,
            device=device,
            epoch=eval_epoch,
            fid_samples=local_fid_samples,
            args=args,
        )
        if eval_stats and distributed_mode.is_main_process():
            logger.info("Eval epoch %d: %s", eval_epoch, eval_stats)
        _append_log(
            args.output_dir,
            {
                "epoch": eval_epoch,
                **{f"eval_{k}": v for k, v in eval_stats.items()},
            },
        )
        return

    if args.start_epoch >= args.epochs:
        logger.warning(
            "start_epoch (%d) >= epochs (%d): nothing to train. "
            "Pass a larger --epochs to continue training.",
            args.start_epoch,
            args.epochs,
        )
    logger.info("Training from epoch %d to %d", args.start_epoch, args.epochs)
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        # Seed each epoch deterministically from (seed, rank, epoch) so resuming
        # at epoch E matches uninterrupted epoch E instead of repeating epoch 0.
        epoch_seed = (args.seed + global_rank + epoch * 1_000_003) % (2**32)
        torch.manual_seed(epoch_seed)
        np.random.seed(epoch_seed)
        sampler_train.set_epoch(epoch)
        train_stats = train_one_epoch(
            model=model,
            data_loader=data_loader_train,
            optimizer=optimizer,
            lr_schedule=lr_schedule,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            args=args,
        )
        log_stats: Dict = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            "epoch": epoch,
        }

        is_last_epoch = epoch + 1 == args.epochs
        should_eval = (
            args.eval_frequency > 0
            and ((epoch + 1) % args.eval_frequency == 0 or is_last_epoch)
        ) or args.test_run
        should_save = should_eval or is_last_epoch
        if should_save and args.output_dir:
            save_model(
                args=args,
                model=model,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                lr_schedule=lr_schedule,
                loss_scaler=loss_scaler,
                epoch=epoch,
            )
        if should_eval:
            eval_stats = eval_model(
                model=model,
                data_loader=data_loader_eval,
                device=device,
                epoch=epoch,
                fid_samples=local_fid_samples,
                args=args,
            )
            if eval_stats and distributed_mode.is_main_process():
                logger.info("Eval epoch %d: %s", epoch, eval_stats)
            log_stats.update({f"eval_{k}": v for k, v in eval_stats.items()})

        _append_log(args.output_dir, log_stats)

        if args.test_run:
            break

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logger.info("Training time %s", total_time)


if __name__ == "__main__":
    parser = get_args_parser()
    main(parser.parse_args())
