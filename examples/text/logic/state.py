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
from typing import Any, Dict, Optional

import torch
from data import DataState
from torch import nn
from torch.optim import Optimizer

CHECKPOINT_FORMAT_VERSION = 2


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
        if ckpt_path.exists():
            loaded_state = torch.load(ckpt_path, map_location=device, weights_only=True)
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

            self.optimizer.load_state_dict(loaded_state["optimizer"])
            self._unwrap_model().load_state_dict(loaded_state["model"])
            self.step = saved_step
            self._data_state.test.sampler.load_state_dict(loaded_state["test_sampler"])
            self._data_state.train.sampler.load_state_dict(
                loaded_state["train_sampler"]
            )
            if self._scaler is not None and loaded_state.get("scaler"):
                self._scaler.load_state_dict(loaded_state["scaler"])
            saved_schedule = loaded_state.get("optim_schedule")
            if isinstance(saved_schedule, dict):
                self._optim_schedule = dict(saved_schedule)
            rng_state = loaded_state.get("rng_state")
            if isinstance(rng_state, dict):
                cpu_rng = rng_state.get("cpu")
                if rank == 0:
                    if isinstance(cpu_rng, torch.Tensor):
                        torch.set_rng_state(cpu_rng.cpu())
                    cuda_rng = rng_state.get("cuda")
                    if torch.cuda.is_available():
                        if isinstance(cuda_rng, torch.Tensor):
                            if device.type == "cuda":
                                torch.cuda.set_rng_state(cuda_rng.cpu(), device=device)
                            else:
                                torch.cuda.set_rng_state(cuda_rng.cpu())
                        elif (
                            isinstance(cuda_rng, list)
                            and len(cuda_rng) == torch.cuda.device_count()
                        ):
                            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_rng])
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
        else:
            if require_exists:
                raise FileNotFoundError(
                    f"Explicit resume checkpoint does not exist: {ckpt_path}"
                )
            ckpt_path.parent.mkdir(exist_ok=True, parents=True)

            if rank == 0:
                logging.getLogger(__name__).warning(
                    f"No checkpoint found at {ckpt_path}. Returned the same state as input"
                )

    def save_checkpoint(self, ckpt_dir: Path, rank: int) -> None:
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
