# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import gc
import logging
import math
from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.nn.functional as F
from flow_matching.path import CondOTProbPath, MixtureDiscreteProbPath, ProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from models.ema import EMA
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.aggregation import MeanMetric
from training import distributed_mode
from training.grad_scaler import NativeScalerWithGradNormCount

logger = logging.getLogger(__name__)

MASK_TOKEN = 256
VOCAB_SIZE = 257
PRINT_FREQUENCY = 50


def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
    p_mean = -1.2
    p_std = 1.2
    rnd_normal = torch.randn((num_samples,), device=device)
    sigma = (rnd_normal * p_std + p_mean).exp()
    time = 1.0 / (1.0 + sigma)
    return torch.clip(time, min=0.0001, max=1.0)


def _update_ema(model: torch.nn.Module) -> None:
    module = model.module if isinstance(model, DistributedDataParallel) else model
    if isinstance(module, EMA):
        module.update_ema()


def _compute_discrete_loss(
    model: torch.nn.Module,
    path: ProbPath,
    samples: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    targets = torch.round(samples * 255.0).to(torch.long).clamp_(0, 255)
    t = torch.rand(targets.shape[0], device=device)
    x_0 = torch.full_like(targets, MASK_TOKEN)
    path_sample = path.sample(t=t, x_0=x_0, x_1=targets)

    logits = model(path_sample.x_t, t=t, extra=conditioning)
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))


def _compute_continuous_loss(
    model: torch.nn.Module,
    path: ProbPath,
    samples: torch.Tensor,
    conditioning: Mapping[str, torch.Tensor],
    device: torch.device,
    skewed_timesteps: bool,
) -> torch.Tensor:
    # Scale pixel values from [0, 1] to [-1, 1].
    x_1 = samples * 2.0 - 1.0
    x_0 = torch.randn_like(x_1)
    if skewed_timesteps:
        t = skewed_timestep_sample(x_1.shape[0], device=device)
    else:
        t = torch.rand(x_1.shape[0], device=device)
    path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)

    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        pred = model(path_sample.x_t, t, extra=conditioning)
        return torch.pow(pred - path_sample.dx_t, 2).mean()


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_scaler: NativeScalerWithGradNormCount,
    args: argparse.Namespace,
) -> Dict[str, float]:
    gc.collect()
    model.train(True)
    batch_loss = MeanMetric().to(device, non_blocking=True)
    epoch_loss = MeanMetric().to(device, non_blocking=True)

    accum_iter = args.accum_iter
    if (
        isinstance(accum_iter, bool)
        or not isinstance(accum_iter, int)
        or accum_iter < 1
    ):
        raise ValueError(f"accum_iter must be a positive integer, got {accum_iter!r}.")
    if args.discrete_flow_matching:
        path: ProbPath = MixtureDiscreteProbPath(
            scheduler=PolynomialConvexScheduler(n=3.0)
        )
    else:
        path = CondOTProbPath()

    try:
        num_batches: Optional[int] = len(data_loader)  # type: ignore[arg-type]
    except TypeError:
        num_batches = None
    optimizer.zero_grad()
    any_optimizer_step = False
    pending_microbatches = 0
    batches_processed = 0

    # Microbatches within an accumulation window are weighted equally (matching
    # the default drop_last=True fixed-batch DataLoader in train.py).
    for data_iter_step, (samples, labels) in enumerate(data_loader):
        batches_processed += 1
        if data_iter_step % accum_iter == 0:
            optimizer.zero_grad()
            batch_loss.reset()
            pending_microbatches = 0

        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        conditioning = (
            {} if torch.rand(1).item() < args.class_drop_prob else {"label": labels}
        )

        if args.discrete_flow_matching:
            loss = _compute_discrete_loss(model, path, samples, conditioning, device)
        else:
            loss = _compute_continuous_loss(
                model, path, samples, conditioning, device, args.skewed_timesteps
            )

        if distributed_mode.is_dist_avail_and_initialized():
            # Synchronize loss finiteness across ranks before backward() so a
            # non-finite loss on one rank does not leave peer ranks deadlocked
            # in DDP gradient allreduce. Read local loss and global flag in one
            # device-to-host transfer, matching loss.item() without DDP.
            loss_d = loss.detach().reshape(1)
            nonfinite_flag = (~torch.isfinite(loss_d)).to(loss_d.dtype)
            torch.distributed.all_reduce(
                nonfinite_flag, op=torch.distributed.ReduceOp.SUM
            )
            loss_value, num_nonfinite = torch.cat([loss_d, nonfinite_flag]).tolist()
            if num_nonfinite > 0:
                raise ValueError(
                    f"Loss is {loss_value} on rank {distributed_mode.get_rank()} "
                    "(non-finite loss detected on at least one DDP rank), stopping training"
                )
        else:
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError(f"Loss is {loss_value}, stopping training")

        batch_loss.update(loss.detach())
        epoch_loss.update(loss.detach())

        apply_update = (data_iter_step + 1) % accum_iter == 0
        loss_scaler(
            loss / accum_iter,
            optimizer,
            parameters=model.parameters(),
            update_grad=apply_update,
        )
        if apply_update:
            pending_microbatches = 0
            if not loss_scaler.last_step_skipped:
                _update_ema(model)
                any_optimizer_step = True
        else:
            pending_microbatches += 1

        if data_iter_step % PRINT_FREQUENCY == 0:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "Epoch %d [%d/%s]: loss = %.6f, lr = %.2e",
                epoch,
                data_iter_step,
                num_batches if num_batches is not None else "?",
                batch_loss.compute().item(),
                lr,
            )

        if args.test_run and apply_update:
            break

    # Flush trailing partial accumulation window based on actual yielded microbatches
    # rather than estimated len(data_loader) (which can be inaccurate for multi-worker
    # IterableDataset loaders).
    if pending_microbatches > 0:
        loss_scaler.finalize_step(
            optimizer,
            parameters=model.parameters(),
            grad_scale_factor=accum_iter / pending_microbatches,
        )
        if not loss_scaler.last_step_skipped:
            _update_ema(model)
            any_optimizer_step = True

    if batches_processed == 0:
        raise ValueError(
            "Training data_loader yielded 0 batches; check dataset size, "
            "batch_size, world_size, and drop_last."
        )

    if any_optimizer_step:
        lr_schedule.step()
    return {"loss": float(epoch_loss.compute().detach().cpu())}
