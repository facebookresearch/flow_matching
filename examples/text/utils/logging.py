# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import logging
import os
import secrets
from logging import Logger
from pathlib import Path
from typing import Any, Optional, Set, Union

import torch
import wandb
from omegaconf import OmegaConf

from .config_validation import validate_no_unsafe_resolvers


def _to_plain_container(obj: Any, _seen: Optional[Set[int]] = None) -> Any:
    if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(obj):
        return OmegaConf.to_container(obj, resolve=True, enum_to_str=True)
    if _seen is None:
        _seen = set()
    if isinstance(obj, dict):
        obj_id = id(obj)
        if obj_id in _seen:
            return "<cycle>"
        _seen.add(obj_id)
        try:
            return {k: _to_plain_container(v, _seen) for k, v in obj.items()}
        finally:
            _seen.discard(obj_id)
    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in _seen:
            return "<cycle>"
        _seen.add(obj_id)
        try:
            return [_to_plain_container(v, _seen) for v in obj]
        finally:
            _seen.discard(obj_id)
    if hasattr(obj, "__dict__"):
        obj_id = id(obj)
        if obj_id in _seen:
            return "<cycle>"
        _seen.add(obj_id)
        try:
            return {k: _to_plain_container(v, _seen) for k, v in vars(obj).items()}
        finally:
            _seen.discard(obj_id)
    return obj


def _generate_wandb_run_id() -> str:
    # Support wandb < 0.32 (wandb.util.generate_id), wandb >= 0.32
    # (wandb.sdk.lib.runid.generate_id), and a stdlib fallback.
    gen = getattr(getattr(wandb, "util", None), "generate_id", None)
    if callable(gen):
        return str(gen())
    try:
        from wandb.sdk.lib.runid import generate_id

        return str(generate_id())
    except (ImportError, AttributeError):
        return secrets.token_hex(8)


_OWNED_HANDLER_ATTR = "_flow_matching_owned_handler"


def _close_owned_handlers(logger: Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _OWNED_HANDLER_ATTR, False):
            logger.removeHandler(handler)
            handler.close()


def _make_null_logger() -> Logger:
    """Return an isolated unregistered silent logger for non-zero ranks."""
    null_logger = logging.Logger("flow_matching.null")
    null_logger.propagate = False
    null_logger.addHandler(logging.NullHandler())
    return null_logger


def get_logger(log_path: Union[str, os.PathLike], rank: int):
    if rank != 0:
        return _make_null_logger()

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    default_level = logging.INFO

    # Only close and remove handlers created by get_logger so caller-owned root
    # handlers (such as pytest --log-file) stay open and attached.
    _close_owned_handlers(logger)

    logger.setLevel(default_level)

    formatter = logging.Formatter(
        "%(levelname)s | %(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    info_file_handler = logging.FileHandler(log_path, mode="a")
    info_file_handler.setLevel(default_level)
    info_file_handler.setFormatter(formatter)
    setattr(info_file_handler, _OWNED_HANDLER_ATTR, True)
    logger.addHandler(info_file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(default_level)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _OWNED_HANDLER_ATTR, True)
    logger.addHandler(console_handler)

    return logger


class TrainLogger:
    def __init__(self, log_dir: Union[str, os.PathLike], rank: int, cfg: Any = False):
        self.log_dir = Path(log_dir)
        self.cfg = cfg

        raw_enable_wandb = self.cfg.logging.enable_wandb
        if type(raw_enable_wandb) is not bool:
            raise ValueError(
                f"logging.enable_wandb must be a bool, got {raw_enable_wandb!r}."
            )

        self._init_text_logger(rank=rank)

        self.enable_wandb = raw_enable_wandb and (rank == 0)

        if self.enable_wandb:
            try:
                self._init_wandb()
            except Exception:
                self.enable_wandb = False
                self.finish()
                raise

    def _init_text_logger(self, rank: int):
        log_file_name = self.cfg.logging.log_file_name
        if (
            not isinstance(log_file_name, str)
            or not log_file_name
            or "\x00" in log_file_name
            or Path(log_file_name).is_absolute()
        ):
            raise ValueError(f"Unsafe log_file_name: {log_file_name!r}")
        base_norm = os.path.normpath(os.path.abspath(os.fspath(self.log_dir)))
        joined_norm = os.path.normpath(os.path.join(base_norm, log_file_name))
        if os.path.commonpath([base_norm, joined_norm]) != base_norm or (
            joined_norm == base_norm
        ):
            raise ValueError(
                f"Normalized log path {joined_norm} escapes log directory {base_norm}."
            )
        self._logger = get_logger(log_path=Path(joined_norm), rank=rank)
        self._owned_handlers = (
            [h for h in self._logger.handlers if getattr(h, _OWNED_HANDLER_ATTR, False)]
            if rank == 0
            else []
        )

    def _init_wandb(
        self,
    ):
        validate_no_unsafe_resolvers(self.cfg, omegaconf_module=OmegaConf)
        wandb_run_id_path = self.log_dir / "wandb_run.id"

        wandb_run_id = ""
        try:
            wandb_run_id = wandb_run_id_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            pass
        if not wandb_run_id:
            wandb_run_id = _generate_wandb_run_id()
            wandb_run_id_path.parent.mkdir(parents=True, exist_ok=True)
            wandb_run_id_path.write_text(wandb_run_id, encoding="utf-8")

        if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(self.cfg):
            wandb_config = OmegaConf.to_container(
                self.cfg, resolve=True, enum_to_str=True
            )
        else:
            wandb_config = _to_plain_container(self.cfg)

        self.wandb_logger = wandb.init(
            id=wandb_run_id,
            project=self.cfg.logging.project,
            group=self.cfg.logging.group,
            dir=self.log_dir,
            entity=self.cfg.logging.entity,
            resume="allow",
            config=wandb_config,
        )

    def log_metric(self, value: float, name: str, stage: bool, step: int) -> None:
        self._logger.info(f"[{step}] {stage} {name}: {value:.3f}")

        if self.enable_wandb:
            self.wandb_logger.log(data={f"{stage}/{name}": value}, step=step)

    def log_lr(self, value: float, step: int) -> None:
        if self.enable_wandb:
            self.wandb_logger.log(data={"Optimization/LR": value}, step=step)

    def info(self, msg: str, step: Optional[int] = None) -> None:
        step_str = f"[{step}] " if step is not None else ""
        self._logger.info(f"{step_str}{msg}")

    def warning(self, msg: str) -> None:
        self._logger.warning(msg)

    def finish(self, exit_code: Optional[int] = None) -> None:
        # Remove and close only the exact handlers installed by this TrainLogger instance
        # so a stale or repeated finish() never removes a newer run's or caller's handlers.
        for handler in list(self._owned_handlers):
            if handler in self._logger.handlers:
                self._logger.removeHandler(handler)
            handler.close()
        self._owned_handlers.clear()

        if self.enable_wandb:
            if exit_code is not None:
                try:
                    sig = inspect.signature(wandb.finish)
                    accepts_exit_code = "exit_code" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_exit_code = True
                if accepts_exit_code:
                    wandb.finish(exit_code=exit_code)
                    return
            wandb.finish()

    @staticmethod
    def log_devices(device: torch.device, logger: Logger) -> None:
        if device.type == "cuda":
            logger.info("Found {} CUDA devices.".format(torch.cuda.device_count()))
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                logger.info(
                    "{} \t Memory: {:.2f}GB".format(
                        props.name, props.total_memory / (1024**3)
                    )
                )
        else:
            logger.warning("WARNING: Using device {}".format(device))
        logger.info(f"Found {os.cpu_count()} total number of CPUs.")
