# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
from contextlib import nullcontext
from typing import Optional

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import ProbPath
from omegaconf.dictconfig import DictConfig
from torch import nn, Tensor
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from utils.logging import TrainLogger

from .flow import SourceDistribution
from .state import TrainState


def _get_lr(lr: float, step: int, warmup: int, n_iters: int, eta_min_ratio: float):
    if warmup > 0 and step < warmup:
        # Linear warmup
        return lr * (step / warmup)
    # Cosine annealing
    total_steps = n_iters
    eta_min = eta_min_ratio * lr
    denom = max(total_steps - warmup, 1)
    progress = min(max(step - warmup, 0) / denom, 1.0)
    cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
    return eta_min + (lr - eta_min) * cosine_decay


def optimization_step(
    state: TrainState,
    scaler: GradScaler,
    loss: Tensor,
    optim_params: DictConfig,
    logger: TrainLogger,
) -> None:
    log_lr_every = optim_params.log_lr_every
    if type(log_lr_every) is not int or log_lr_every <= 0:
        raise ValueError(
            f"optim.log_lr_every must be a positive integer, got {log_lr_every!r}."
        )

    scaler.scale(loss).backward()
    scaler.unscale_(state.optimizer)

    lr = _get_lr(
        lr=optim_params.lr,
        step=state.step,
        warmup=optim_params.warmup,
        n_iters=optim_params.n_iters,
        eta_min_ratio=optim_params.eta_min_ratio,
    )

    # Update learning rate in optimizer
    for g in state.optimizer.param_groups:
        g["lr"] = lr

    if state.step % log_lr_every == 0:
        logger.log_lr(value=lr, step=state.step)

    if optim_params.grad_clip >= 0:
        torch.nn.utils.clip_grad_norm_(
            state.model.parameters(), max_norm=optim_params.grad_clip
        )

    scaler.step(state.optimizer)
    scaler.update()

    state.optimizer.zero_grad()


def step(
    state: TrainState,
    loss_fn: nn.Module,
    path: ProbPath,
    scaler: GradScaler,
    iterator: DataLoader,
    device: torch.device,
    source_distribution: SourceDistribution,
    logger: TrainLogger,
    training: bool,
    optim_params: Optional[DictConfig] = None,
    time_epsilon: float = 0.0,
) -> Tensor:
    if training and optim_params is None:
        raise ValueError("optim_params must be provided when training=True.")
    if (
        isinstance(time_epsilon, bool)
        or not isinstance(time_epsilon, (int, float))
        or not math.isfinite(time_epsilon)
        or not (0.0 <= float(time_epsilon) < 1.0)
    ):
        raise ValueError(
            f"time_epsilon must be a finite number in [0.0, 1.0), got {time_epsilon!r}."
        )

    if training:
        state.train()
    else:
        state.eval()

    x_1 = next(iterator)["input_ids"].to(device)

    # Sample from path
    with torch.no_grad():
        x_0 = source_distribution.sample_like(x_1)
        t_max = 1.0 - float(time_epsilon)
        t = torch.rand(x_1.shape[0], device=x_1.device) * t_max
        if isinstance(loss_fn, MixturePathGeneralizedKL):
            # Preserve every positive draw verbatim; replace only exact t == 0.0
            # with a representable positive epsilon so sublinear schedulers
            # (exponent < 1, d_alpha_t(0) = inf) never emit non-finite loss/grads.
            eps_pos = min(float(torch.finfo(t.dtype).eps), 0.5 * t_max)
            t = torch.where(t == 0.0, torch.full_like(t, eps_pos), t)
        path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)

    # Forward and compute loss
    ctx = nullcontext() if training else torch.no_grad()

    with ctx:
        logits = state.model(x_t=path_sample.x_t, time=path_sample.t)

        if isinstance(loss_fn, nn.CrossEntropyLoss):
            # Upcast low-precision (float16/bfloat16) logits and optional weight
            # buffer to float32 while still invoking loss_fn directly so registered
            # forward hooks and subclasses are preserved and float64 is untouched.
            if logits.dtype in (torch.float16, torch.bfloat16):
                orig_weight = loss_fn._buffers.get("weight")
                if orig_weight is not None and orig_weight.dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    loss_fn._buffers["weight"] = orig_weight.float()
                    try:
                        loss = loss_fn(logits.float().flatten(0, 1), x_1.flatten(0, 1))
                    finally:
                        loss_fn._buffers["weight"] = orig_weight
                else:
                    loss = loss_fn(logits.float().flatten(0, 1), x_1.flatten(0, 1))
            else:
                loss = loss_fn(logits.flatten(0, 1), x_1.flatten(0, 1))
        elif isinstance(loss_fn, MixturePathGeneralizedKL):
            # Upcast low-precision logits to float32 so bfloat16 autocast does not
            # round near-one probabilities to 1.0 and hide 1 / (1 - t) penalties.
            # Pass the copy as a temporary so it is not kept alive through backward.
            loss = loss_fn(
                logits=(
                    logits.float()
                    if logits.dtype in (torch.float16, torch.bfloat16)
                    else logits
                ),
                x_1=x_1,
                x_t=path_sample.x_t,
                t=path_sample.t,
            )
        else:
            raise ValueError(
                f"Invalid loss function {type(loss_fn).__name__!r} "
                "(expected CrossEntropyLoss or MixturePathGeneralizedKL)."
            )

        if loss.ndim > 0:
            loss = loss.mean()

    # Optimization step (only if training=true)
    if training:
        optimization_step(
            state=state,
            loss=loss,
            scaler=scaler,
            optim_params=optim_params,
            logger=logger,
        )

    return loss.detach()
