# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from logic.flow import SourceDistribution
from model import Transformer
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def _quote_omegaconf_resolver_arg(value: str) -> str:
    """Quote a string as a single OmegaConf double-quoted resolver argument."""
    escaped = re.sub(r'(\\+)(?="|$)', lambda m: m.group(1) * 2, value).replace(
        '"', r"\""
    )
    return f'"{escaped}"'


def _quote_hydra_single_override(value: str) -> str:
    """Quote a string as a single-quoted Hydra override value without corrupting backslashes."""
    escaped = re.sub(r"(\\+)(?='|$)", lambda m: m.group(1) * 2, value).replace(
        "'", r"\'"
    )
    return f"'{escaped}'"


def _safe_output_subdir_resolver(_config, _parent, _node, args, _args_str):
    """OmegaConf resolver that disables Hydra output_subdir writes on existing checkpoint dirs."""
    output_dir, requested_subdir = args[0], args[1]
    if requested_subdir is None:
        return None
    if (
        output_dir
        and (Path(str(output_dir)) / "checkpoints" / "checkpoint.pth").is_file()
    ):
        return None
    return requested_subdir


def _resolve_root_and_checkpoint(work_dir: str) -> tuple:
    work_path = Path(work_dir)
    if work_path.is_file() or (not work_path.is_dir() and work_path.suffix == ".pth"):
        root_dir = (
            work_path.parents[1]
            if work_path.parent.name == "checkpoints"
            else work_path.parent
        )
        return root_dir, work_path
    return work_path, work_path / "checkpoints" / "checkpoint.pth"


def load_cfg_from_path(work_dir: str) -> OmegaConf:
    root_dir, _ = _resolve_root_and_checkpoint(work_dir)
    run_cfg_path = root_dir / "checkpoints" / "run_config.yaml"
    if run_cfg_path.is_file():
        return OmegaConf.load(run_cfg_path)
    cfg_path = root_dir / ".hydra/config.yaml"
    return OmegaConf.load(cfg_path)


def load_model_from_path(
    work_dir: str,
    source_distribution: SourceDistribution,
    device: torch.device,
    vocab_size: int,
    cfg: OmegaConf,
) -> nn.Module:
    _, ckpt_path = _resolve_root_and_checkpoint(work_dir)

    model = Transformer(
        config=cfg, vocab_size=vocab_size, masked=source_distribution.masked
    ).to(device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        ddp_kwargs = {"device_ids": [device]} if device.type == "cuda" else {}
        model = DDP(model, **ddp_kwargs)

    loaded_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(loaded_state, dict) or "model" not in loaded_state:
        raise ValueError(
            f"Checkpoint at {ckpt_path} must be a dict containing a 'model' key."
        )
    target = model.module if isinstance(model, DDP) else model
    target.load_state_dict(loaded_state["model"])

    return model


@dataclass
class WorkDirectory:
    root: Path = field(metadata={"help": "Root work directory"})
    checkpoint: Path = field(metadata={"help": "Checkpoint directory"})
    samples: Path = field(metadata={"help": "Samples directory"})


def get_work_dirs(work_dir: str, rank: int) -> WorkDirectory:
    root_dir, checkpoint_path = _resolve_root_and_checkpoint(work_dir)
    sample_dir = root_dir / "samples"

    if rank == 0:
        sample_dir.mkdir(exist_ok=True, parents=True)
        checkpoint_path.parent.mkdir(exist_ok=True, parents=True)

    return WorkDirectory(root=root_dir, checkpoint=checkpoint_path, samples=sample_dir)
