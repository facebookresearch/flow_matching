# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
from models.model_configs import instantiate_model
from train_arg_parser import get_args_parser
from training import distributed_mode
from training.data_transform import get_train_transform
from training.eval_loop import eval_model
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import load_model, save_model
from training.train_loop import train_one_epoch

logger = logging.getLogger(__name__)


def _build_dataset(args: argparse.Namespace) -> torch.utils.data.Dataset:
    transform_train = get_train_transform()
    if args.dataset == "imagenet":
        return datasets.ImageFolder(args.data_path, transform=transform_train)
    if args.dataset == "cifar10":
        return datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def _build_optimizer_and_scheduler(
    model: torch.nn.Module, args: argparse.Namespace
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    if args.lr <= 0:
        raise ValueError(f"Learning rate must be positive, got {args.lr}.")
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
    if distributed_mode.is_main_process():
        return total_samples - (world_size - 1) * per_rank
    return per_rank


def _append_log(output_dir: str, log_stats: Dict) -> None:
    if output_dir and distributed_mode.is_main_process():
        with open(os.path.join(output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
            f.write(json.dumps(log_stats) + "\n")


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    distributed_mode.init_distributed_mode(args)
    try:
        _run(args)
    finally:
        distributed_mode.cleanup_distributed_mode()


def _run(args: argparse.Namespace) -> None:

    logger.info("job dir: %s", os.path.dirname(os.path.realpath(__file__)))
    logger.info("%s", str(args).replace(", ", ",\n"))
    if args.output_dir and distributed_mode.is_main_process():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        args_filepath = Path(args.output_dir) / "args.json"
        logger.info("Saving args to %s", args_filepath)
        with open(args_filepath, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)

    device = torch.device(args.device)

    seed = args.seed + distributed_mode.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        cudnn.benchmark = True

    logger.info("Initializing dataset: %s", args.dataset)
    dataset_train = _build_dataset(args)
    world_size = distributed_mode.get_world_size()
    global_rank = distributed_mode.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=world_size, rank=global_rank, shuffle=True
    )
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem and device.type == "cuda",
        drop_last=True,
    )

    model = instantiate_model(
        architecture=args.dataset,
        is_discrete=args.discrete_flow_matching,
        use_ema=args.use_ema,
        time_factor=args.time_factor,
    ).to(device)
    model_without_ddp = model
    if args.distributed:
        ddp_kwargs = {"device_ids": [args.gpu]} if device.type == "cuda" else {}
        model = torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=True, **ddp_kwargs
        )
        model_without_ddp = model.module

    eff_batch_size = args.batch_size * args.accum_iter * world_size
    logger.info(
        "Model parameters: %d | lr: %.2e | accum_iter: %d | eff_batch_size: %d",
        sum(p.numel() for p in model_without_ddp.parameters()),
        args.lr,
        args.accum_iter,
        eff_batch_size,
    )

    optimizer, lr_schedule = _build_optimizer_and_scheduler(model_without_ddp, args)
    loss_scaler = NativeScaler(device=device.type)

    load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        lr_schedule=lr_schedule,
    )
    restored_unet = (
        model_without_ddp.model
        if hasattr(model_without_ddp, "model")
        else model_without_ddp
    )
    if hasattr(restored_unet, "time_factor"):
        restored_tf = float(restored_unet.time_factor)
        if restored_tf != args.time_factor:
            args.time_factor = restored_tf
            if args.output_dir and distributed_mode.is_main_process():
                with open(
                    Path(args.output_dir) / "args.json", "w", encoding="utf-8"
                ) as f:
                    json.dump(vars(args), f, indent=2)

    local_fid_samples = _local_fid_sample_count(args.fid_samples, world_size)
    if args.eval_only:
        sampler_train.set_epoch(0)
        eval_stats = eval_model(
            model=model,
            data_loader=data_loader_train,
            device=device,
            epoch=args.start_epoch,
            fid_samples=local_fid_samples,
            args=args,
        )
        _append_log(
            args.output_dir,
            {
                "epoch": args.start_epoch,
                **{f"eval_{k}": v for k, v in eval_stats.items()},
            },
        )
        return

    logger.info("Training from epoch %d to %d", args.start_epoch, args.epochs)
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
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

        should_eval = (
            args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0
        ) or args.test_run
        if should_eval:
            if args.output_dir:
                save_model(
                    args=args,
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    lr_schedule=lr_schedule,
                    loss_scaler=loss_scaler,
                    epoch=epoch,
                )
            sampler_train.set_epoch(0)
            eval_stats = eval_model(
                model=model,
                data_loader=data_loader_train,
                device=device,
                epoch=epoch,
                fid_samples=local_fid_samples,
                args=args,
            )
            log_stats.update({f"eval_{k}": v for k, v in eval_stats.items()})

        _append_log(args.output_dir, log_stats)

        if args.test_run:
            break

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logger.info("Training time %s", total_time)


if __name__ == "__main__":
    parser = get_args_parser()
    main(parser.parse_args())
