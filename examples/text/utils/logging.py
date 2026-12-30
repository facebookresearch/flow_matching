# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import errno
import logging
import os
import secrets
import stat
import tempfile
from logging import Logger
from pathlib import Path
from typing import Any, Optional, Set, Union

import torch
import wandb
from omegaconf import OmegaConf

from .config_validation import validate_if_wandb_enabled, validate_no_unsafe_resolvers


def _read_regular_text_nofollow(path: Path) -> str:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file at {path}.")
        if hasattr(os, "O_NONBLOCK") and hasattr(os, "set_blocking"):
            os.set_blocking(fd, True)
        with os.fdopen(fd, "r", encoding="utf-8") as fp:
            fd = -1
            return fp.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=os.fspath(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fd = -1
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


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
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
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


class _RegularFileHandler(logging.FileHandler):
    """Append-mode FileHandler that follows leaf symlinks while rejecting FIFOs and devices."""

    def _open(self) -> Any:
        log_path = self.baseFilename
        flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(log_path, flags)
        except FileNotFoundError:
            create_target = (
                os.path.realpath(log_path) if os.path.islink(log_path) else log_path
            )
            try:
                with open(create_target, "x", encoding=self.encoding or "utf-8"):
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
            if hasattr(os, "O_NONBLOCK") and hasattr(os, "set_blocking"):
                os.set_blocking(fd, True)
            return os.fdopen(fd, "a", encoding=self.encoding)
        except BaseException:
            os.close(fd)
            raise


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

    info_file_handler = _RegularFileHandler(log_path, mode="a", encoding="utf-8")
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

        # Validate BEFORE accessing self.cfg.logging or logging.enable_wandb so direct
        # or indirect interpolations (e.g. logging: "${alt}" or enable_wandb: "${flag}")
        # cannot execute resolvers or leak secrets before validation.
        validate_if_wandb_enabled(self.cfg, omegaconf_module=OmegaConf)

        raw_enable_wandb = self.cfg.logging.enable_wandb
        if type(raw_enable_wandb) is not bool:
            raise ValueError(
                f"logging.enable_wandb must be a bool, got {raw_enable_wandb!r}."
            )

        # Re-check after resolution in case an indirect safe interpolation resolved True.
        if raw_enable_wandb:
            validate_no_unsafe_resolvers(self.cfg, omegaconf_module=OmegaConf)

        self._init_text_logger(rank=rank)

        self.enable_wandb = raw_enable_wandb and (rank == 0)

        if self.enable_wandb:
            try:
                self._init_wandb()
            except BaseException:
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

        # Serialize config BEFORE creating/writing wandb_run.id so failures never leave
        # an orphan run-ID file, and omit Hydra-only sections (`hydra`, `defaults`) so
        # shipped configs containing `${now:...}` do not fail when loaded outside Hydra.
        if hasattr(OmegaConf, "is_config") and OmegaConf.is_config(self.cfg):
            if hasattr(self.cfg, "keys"):
                wandb_config: Any = {
                    str(k): (
                        OmegaConf.to_container(
                            self.cfg[k], resolve=True, enum_to_str=True
                        )
                        if OmegaConf.is_config(self.cfg[k])
                        else self.cfg[k]
                    )
                    for k in self.cfg.keys()
                    if k not in ("hydra", "defaults", "_resume_optim_overrides")
                }
            else:
                wandb_config = OmegaConf.to_container(
                    self.cfg, resolve=True, enum_to_str=True
                )
        else:
            wandb_config = _to_plain_container(self.cfg)
        if isinstance(wandb_config, dict):
            wandb_config.pop("hydra", None)
            wandb_config.pop("defaults", None)
            wandb_config.pop("_resume_optim_overrides", None)

        project = self.cfg.logging.project
        group = self.cfg.logging.group
        entity = self.cfg.logging.entity

        wandb_run_id_path = self.log_dir / "wandb_run.id"
        wandb_run_id = ""
        try:
            wandb_run_id = _read_regular_text_nofollow(wandb_run_id_path).strip()
        except FileNotFoundError:
            pass
        if not wandb_run_id:
            wandb_run_id = _generate_wandb_run_id()
            _write_text_atomic(wandb_run_id_path, wandb_run_id)

        self.wandb_logger = wandb.init(
            id=wandb_run_id,
            project=project,
            group=group,
            dir=self.log_dir,
            entity=entity,
            resume="allow",
            config=wandb_config,
        )

    def log_metric(self, value: float, name: str, stage: str, step: int) -> None:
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
            self.enable_wandb = False
            if exit_code is not None:
                wandb.finish(exit_code=exit_code)
            else:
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
