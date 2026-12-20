# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import torch
from training.distributed_mode import is_main_process

logger = logging.getLogger(__name__)


def _serialized_args(args: Any) -> Dict[str, Any]:
    return dict(vars(args)) if isinstance(args, argparse.Namespace) else dict(args)


def _load_checkpoint(resume: str) -> Dict[str, Any]:
    # Allow argparse.Namespace so checkpoints saved by earlier versions still load
    # safely under weights_only=True on PyTorch 2.6+.
    safe_ctx = (
        torch.serialization.safe_globals([argparse.Namespace])
        if hasattr(torch.serialization, "safe_globals")
        else nullcontext()
    )
    parsed = urlparse(resume)
    scheme = parsed.scheme.lower()
    with safe_ctx:
        if "://" in resume or scheme in ("http", "https", "ftp", "ftps", "file"):
            if scheme != "https" or not parsed.hostname:
                raise ValueError(
                    f"Insecure or unsupported checkpoint URL {resume!r}; "
                    "use an 'https://' URL or a local file path."
                )
            return torch.hub.load_state_dict_from_url(
                resume, map_location="cpu", check_hash=True, weights_only=True
            )
        return torch.load(resume, map_location="cpu", weights_only=True)


def save_on_master(*args, **kwargs) -> None:
    if is_main_process():
        torch.save(*args, **kwargs)


def save_model(
    args: Any,
    epoch: int,
    model: Optional[torch.nn.Module],
    model_without_ddp: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    lr_schedule: Optional[Any],
    loss_scaler: Optional[Any] = None,
) -> None:
    if not args.output_dir:
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    to_save: Dict[str, Any] = {
        "model": model_without_ddp.state_dict(),
        "epoch": epoch,
        "args": _serialized_args(args),
    }
    if optimizer is not None:
        to_save["optimizer"] = optimizer.state_dict()
    if lr_schedule is not None:
        to_save["lr_schedule"] = lr_schedule.state_dict()
    if loss_scaler is not None:
        to_save["scaler"] = loss_scaler.state_dict()

    for checkpoint_path in (
        output_dir / f"checkpoint-{epoch}.pth",
        output_dir / "checkpoint.pth",
    ):
        save_on_master(to_save, checkpoint_path)


def load_model(
    args: Any,
    model_without_ddp: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_scaler: Optional[Any] = None,
    lr_schedule: Optional[Any] = None,
) -> None:
    if not args.resume:
        return

    checkpoint = _load_checkpoint(args.resume)
    model_without_ddp.load_state_dict(checkpoint["model"])
    logger.info("Resumed checkpoint %s", args.resume)

    eval_only = bool(getattr(args, "eval_only", False))
    if eval_only or "epoch" not in checkpoint:
        return

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if lr_schedule is not None and "lr_schedule" in checkpoint:
        lr_schedule.load_state_dict(checkpoint["lr_schedule"])
    if loss_scaler is not None and "scaler" in checkpoint:
        loss_scaler.load_state_dict(checkpoint["scaler"])
    args.start_epoch = checkpoint["epoch"] + 1
    logger.info("Restored optimizer, scheduler, and start_epoch=%d", args.start_epoch)
