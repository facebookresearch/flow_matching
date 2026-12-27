# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import re
import secrets
import stat
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

import torch
from data import DataState
from torch import nn
from torch.optim import Optimizer

CHECKPOINT_FORMAT_VERSION = 2


def _open_regular_checkpoint_readonly(path: Path) -> BinaryIO:
    # Follow symlinks (users commonly link checkpoints into run dirs), but never
    # block on or read from a FIFO or device: O_NONBLOCK returns immediately and
    # fstat() rejects any non-regular file (direct or via symlink).
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Checkpoint at {path} must be a regular file.")
        if fcntl is not None and hasattr(os, "O_NONBLOCK"):
            cur_flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            if cur_flags & os.O_NONBLOCK:
                fcntl.fcntl(fd, fcntl.F_SETFL, cur_flags & ~os.O_NONBLOCK)
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _validate_cpu_rng_tensor(val: Any) -> Optional[torch.Tensor]:
    if (
        not isinstance(val, torch.Tensor)
        or val.dtype != torch.uint8
        or val.ndim != 1
        or val.layout != torch.strided
        or val.is_meta
    ):
        return None
    try:
        cand = val.cpu().contiguous()
        torch.Generator().set_state(cand)
    except (RuntimeError, TypeError, ValueError):
        return None
    return cand


def _validate_cuda_rng_tensor(
    val: Any, device: Optional[torch.device] = None
) -> Optional[torch.Tensor]:
    if (
        not isinstance(val, torch.Tensor)
        or val.dtype != torch.uint8
        or val.ndim != 1
        or val.layout != torch.strided
        or val.is_meta
        or val.numel() == 0
    ):
        return None
    try:
        cand = val.cpu().contiguous()
    except (RuntimeError, TypeError, ValueError):
        return None
    if torch.cuda.is_available():
        gen_dev = (
            device
            if (device is not None and device.type == "cuda")
            else torch.device("cuda")
        )
        try:
            torch.Generator(device=gen_dev).set_state(cand)
        except (RuntimeError, TypeError, ValueError):
            return None
    return cand


def _validate_rank_rng_states(
    rank_rng_states: Any, expected_world_size: int
) -> List[Dict[str, Optional[torch.Tensor]]]:
    if not isinstance(rank_rng_states, list):
        raise ValueError(
            f"rank_rng_states must be a list or None, got {type(rank_rng_states).__name__}."
        )
    if len(rank_rng_states) != expected_world_size:
        raise ValueError(
            f"rank_rng_states length ({len(rank_rng_states)}) must match "
            f"world_size ({expected_world_size})."
        )
    normalized: List[Dict[str, Optional[torch.Tensor]]] = []
    for idx, entry in enumerate(rank_rng_states):
        if not isinstance(entry, dict):
            raise ValueError(
                f"rank_rng_states[{idx}] must be a dict, got {type(entry).__name__}."
            )
        cpu_t = _validate_cpu_rng_tensor(entry.get("cpu"))
        if cpu_t is None:
            raise ValueError(
                f"rank_rng_states[{idx}]['cpu'] must be a valid PyTorch CPU RNG state tensor."
            )
        cuda_val = entry.get("cuda")
        cuda_t: Optional[torch.Tensor] = None
        if cuda_val is not None:
            cuda_t = _validate_cuda_rng_tensor(cuda_val)
            if cuda_t is None:
                raise ValueError(
                    f"rank_rng_states[{idx}]['cuda'] must be None or a valid "
                    "PyTorch CUDA RNG state tensor."
                )
        normalized.append({"cpu": cpu_t, "cuda": cuda_t})
    return normalized


class TrainState:
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        step: int,
        data_state: DataState,
        scaler: Optional[Any] = None,
        optim_schedule: Optional[Dict[str, Any]] = None,
    ):
        self._model = model
        self._optimizer = optimizer
        self._step = step
        self._data_state = data_state
        self._scaler = scaler
        self._optim_schedule: Optional[Dict[str, Any]] = (
            dict(optim_schedule) if optim_schedule is not None else None
        )

    @property
    def step(self) -> int:
        return self._step

    @step.setter
    def step(self, value: int) -> None:
        self._step = value

    @property
    def optimizer(self) -> Optimizer:
        return self._optimizer

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def data_state(self) -> DataState:
        return self._data_state

    @property
    def scaler(self) -> Optional[Any]:
        return self._scaler

    @property
    def optim_schedule(self) -> Optional[Dict[str, Any]]:
        return self._optim_schedule

    @optim_schedule.setter
    def optim_schedule(self, value: Optional[Dict[str, Any]]) -> None:
        self._optim_schedule = dict(value) if value is not None else None

    def compile_model(self) -> None:
        self._model = torch.compile(self._model)

    def _unwrap_model(self) -> nn.Module:
        model: nn.Module = self._model
        while hasattr(model, "module") or hasattr(model, "_orig_mod"):
            if hasattr(model, "module"):
                model = model.module
            elif hasattr(model, "_orig_mod"):
                model = model._orig_mod
        return model

    def _current_world_size(self) -> int:
        train_sampler = getattr(self._data_state.train, "sampler", None)
        num_replicas = getattr(train_sampler, "num_replicas", None)
        if isinstance(num_replicas, int) and num_replicas > 0:
            return num_replicas
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_world_size())
        return 1

    def restore_checkpoint(
        self,
        ckpt_dir: Path,
        device: torch.device,
        rank: int,
        require_exists: bool = False,
    ) -> None:
        ckpt_path = Path(ckpt_dir)
        if ckpt_path.is_symlink() and not ckpt_path.exists():
            # A dangling symlink (for example, unmounted storage) must not
            # silently restart the run from step 1.
            raise FileNotFoundError(
                f"Checkpoint symlink {ckpt_path} points to a missing file."
            )
        loaded_state: Optional[Any] = None
        try:
            with _open_regular_checkpoint_readonly(ckpt_path) as ckpt_fp:
                loaded_state = torch.load(
                    ckpt_fp, map_location=device, weights_only=True
                )
        except FileNotFoundError:
            if require_exists:
                raise FileNotFoundError(
                    f"Explicit resume checkpoint does not exist: {ckpt_path}"
                ) from None
            ckpt_path.parent.mkdir(exist_ok=True, parents=True)

            if rank == 0:
                logging.getLogger(__name__).warning(
                    f"No checkpoint found at {ckpt_path}. Returned the same state as input"
                )
            return

        if not isinstance(loaded_state, dict):
            raise ValueError(
                f"Checkpoint at {ckpt_path} must be a dict, got "
                f"{type(loaded_state).__name__}."
            )

        version = loaded_state.get("checkpoint_version")
        if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Checkpoint at {ckpt_path} has unsupported format version "
                f"{version!r} (expected exact v{CHECKPOINT_FORMAT_VERSION})."
            )

        saved_world_size = loaded_state.get("world_size")
        current_world_size = self._current_world_size()
        if type(saved_world_size) is not int or saved_world_size <= 0:
            raise ValueError(
                f"Checkpoint at {ckpt_path} has invalid world_size "
                f"{saved_world_size!r}; expected a positive integer."
            )
        if saved_world_size != current_world_size:
            raise ValueError(
                f"Checkpoint at {ckpt_path} was saved with "
                f"world_size={saved_world_size}, but current run has "
                f"world_size={current_world_size}; changing rank count on resume "
                "would replay or skip partitioned data."
            )

        saved_step = loaded_state.get("step")
        if type(saved_step) is not int or saved_step < 1:
            raise ValueError(
                f"Checkpoint at {ckpt_path} has invalid step {saved_step!r}; "
                "expected a positive integer."
            )

        # Preflight both sampler states before mutating optimizer, model, step,
        # or either sampler so a dataset_len or cursor mismatch leaves state intact.
        for key, sampler in (
            ("test_sampler", self._data_state.test.sampler),
            ("train_sampler", self._data_state.train.sampler),
        ):
            if key not in loaded_state:
                raise KeyError(key)
            validate_fn = getattr(sampler, "validate_state_dict", None)
            if callable(validate_fn):
                validate_fn(loaded_state[key])

        self.optimizer.load_state_dict(loaded_state["optimizer"])
        self._unwrap_model().load_state_dict(loaded_state["model"])
        self.step = saved_step
        self._data_state.test.sampler.load_state_dict(loaded_state["test_sampler"])
        self._data_state.train.sampler.load_state_dict(loaded_state["train_sampler"])
        if self._scaler is not None and loaded_state.get("scaler"):
            self._scaler.load_state_dict(loaded_state["scaler"])
        saved_schedule = loaded_state.get("optim_schedule")
        if isinstance(saved_schedule, dict):
            self._optim_schedule = dict(saved_schedule)
        rng_state = loaded_state.get("rng_state")
        cuda_available = torch.cuda.is_available()
        per_rank_rng = loaded_state.get("rng_state_per_rank")
        own_cpu_t: Optional[torch.Tensor] = None
        own_cuda_t: Optional[torch.Tensor] = None
        own_rng_valid = False
        if (
            isinstance(per_rank_rng, list)
            and len(per_rank_rng) == current_world_size
            and type(rank) is int
            and 0 <= rank < len(per_rank_rng)
            and isinstance(per_rank_rng[rank], dict)
        ):
            candidate = per_rank_rng[rank]
            cand_cpu = _validate_cpu_rng_tensor(candidate.get("cpu"))
            raw_cuda = candidate.get("cuda")
            cand_cuda = (
                None
                if raw_cuda is None
                else _validate_cuda_rng_tensor(raw_cuda, device=device)
            )
            if cand_cpu is not None and (raw_cuda is None or cand_cuda is not None):
                own_cpu_t = cand_cpu
                own_cuda_t = cand_cuda
                own_rng_valid = True

        if own_rng_valid and own_cpu_t is not None:
            torch.set_rng_state(own_cpu_t)
            if cuda_available and own_cuda_t is not None:
                if device.type == "cuda":
                    torch.cuda.set_rng_state(own_cuda_t, device=device)
                else:
                    torch.cuda.set_rng_state(own_cuda_t)
        elif isinstance(rng_state, dict):
            cpu_rng = rng_state.get("cpu")
            if rank == 0:
                valid_cpu = _validate_cpu_rng_tensor(cpu_rng)
                if valid_cpu is not None:
                    torch.set_rng_state(valid_cpu)
                cuda_rng = rng_state.get("cuda")
                if cuda_available:
                    valid_cuda = _validate_cuda_rng_tensor(cuda_rng, device=device)
                    if valid_cuda is not None:
                        if device.type == "cuda":
                            torch.cuda.set_rng_state(valid_cuda, device=device)
                        else:
                            torch.cuda.set_rng_state(valid_cuda)
                    elif (
                        isinstance(cuda_rng, list)
                        and len(cuda_rng) == torch.cuda.device_count()
                    ):
                        validated_all = [
                            _validate_cuda_rng_tensor(
                                s, device=torch.device(f"cuda:{i}")
                            )
                            for i, s in enumerate(cuda_rng)
                        ]
                        if all(s is not None for s in validated_all):
                            torch.cuda.set_rng_state_all(
                                [s for s in validated_all if s is not None]
                            )
            else:
                # Derive a distinct deterministic per-(step, rank) seed so non-zero
                # ranks stay independent and advance across repeated resumes.
                base = (
                    int(cpu_rng.to(torch.int64).sum().item())
                    if isinstance(cpu_rng, torch.Tensor)
                    else 0
                )
                derived_seed = (
                    base + 1_000_003 * int(self.step) + 9_973 * int(rank)
                ) & 0x7FFFFFFF
                torch.manual_seed(derived_seed)

    def save_checkpoint(
        self,
        ckpt_dir: Path,
        rank: int,
        rank_rng_states: Optional[List[Any]] = None,
    ) -> None:
        normalized_per_rank: Optional[List[Dict[str, Optional[torch.Tensor]]]] = None
        if rank_rng_states is not None:
            normalized_per_rank = _validate_rank_rng_states(
                rank_rng_states, self._current_world_size()
            )
        if rank != 0:
            return
        ckpt_path = Path(ckpt_dir)
        saved_state: Dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_FORMAT_VERSION,
            "world_size": self._current_world_size(),
            "optimizer": self.optimizer.state_dict(),
            "model": self._unwrap_model().state_dict(),
            "step": self.step,
            "train_sampler": self._data_state.train.sampler.state_dict(),
            "test_sampler": self._data_state.test.sampler.state_dict(),
            "rng_state": {
                "cpu": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                ),
            },
        }
        if normalized_per_rank is not None:
            saved_state["rng_state_per_rank"] = normalized_per_rank
        if self._scaler is not None:
            scaler_state = self._scaler.state_dict()
            if scaler_state:
                saved_state["scaler"] = scaler_state
        if self._optim_schedule is not None:
            saved_state["optim_schedule"] = dict(self._optim_schedule)

        ckpt_path.parent.mkdir(exist_ok=True, parents=True)
        # Reclaim stale temp files older than 1 hour from prior SIGKILLed saves
        # without ever unlinking an active concurrent writer's fresh temp file,
        # unrelated .tmp files, or failing when ckpt_path.name has glob characters.
        stale_cutoff = time.time() - 3600.0
        stale_pattern = re.compile(
            rf"\.{re.escape(ckpt_path.name)}\.[0-9]+\.[0-9a-f]{{8,}}\.tmp"
        )
        for entry in ckpt_path.parent.iterdir():
            if not stale_pattern.fullmatch(entry.name):
                continue
            try:
                st = entry.lstat()
                if stat.S_ISREG(st.st_mode) and st.st_mtime < stale_cutoff:
                    entry.unlink()
            except OSError:
                pass
        tmp_path = (
            ckpt_path.parent
            / f".{ckpt_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        )
        created_tmp: Optional[Path] = None
        try:
            # Exclusive create ("xb") applies the process umask (matching torch.save
            # default permissions instead of 0o600) while preventing races.
            with open(tmp_path, "xb") as tmp_file:
                created_tmp = tmp_path
                torch.save(saved_state, tmp_file)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, ckpt_path)
            created_tmp = None
        finally:
            if created_tmp is not None and created_tmp.exists():
                try:
                    created_tmp.unlink()
                except OSError:
                    pass

    def eval(self) -> None:
        self.train(training=False)

    def train(self, training: bool = True) -> None:
        self._model.train(mode=training)
