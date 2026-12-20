# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import hydra
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf, open_dict
from omegaconf.dictconfig import DictConfig
from train import run_mp_training
from utils import checkpointing


def _snapshot_struct_flags(
    cfg: Any, prefix: Tuple[str, ...] = ()
) -> Dict[Tuple[str, ...], Optional[bool]]:
    flags: Dict[Tuple[str, ...], Optional[bool]] = {}
    if isinstance(cfg, DictConfig):
        flags[prefix] = cfg._get_node_flag("struct")
        for key in cfg.keys():
            child = cfg._get_node(key)
            if isinstance(child, DictConfig):
                flags.update(_snapshot_struct_flags(child, prefix + (str(key),)))
    return flags


def _set_struct_recursive(cfg: Any, value: Optional[bool]) -> None:
    if isinstance(cfg, DictConfig):
        OmegaConf.set_struct(cfg, value)
        for key in cfg.keys():
            child = cfg._get_node(key)
            if isinstance(child, DictConfig):
                _set_struct_recursive(child, value)


def _restore_struct_flags(
    cfg: Any, flags: Dict[Tuple[str, ...], Optional[bool]]
) -> None:
    for path, flag in flags.items():
        node: Any = cfg
        for key in path:
            if not isinstance(node, DictConfig) or key not in node:
                node = None
                break
            node = node._get_node(key)
        if isinstance(node, DictConfig):
            OmegaConf.set_struct(node, flag)


def _delete_dotted_key(cfg: DictConfig, spec: str) -> None:
    key_path, has_val, expected_raw = spec.partition("=")
    parts = key_path.split(".")
    node: Any = cfg
    for part in parts[:-1]:
        if not isinstance(node, DictConfig) or part not in node:
            return
        node = node[part]
    leaf = parts[-1]
    if not isinstance(node, DictConfig) or leaf not in node:
        return
    if has_val:
        expected = OmegaConf.from_dotlist([f"v={expected_raw}"]).v
        if node[leaf] != expected:
            return
    del node[leaf]


_OPTIM_OVERRIDE_FIELDS = (
    "lr",
    "beta1",
    "beta2",
    "eps",
    "weight_decay",
    "fused",
    "warmup",
    "eta_min_ratio",
    "n_iters",
    "grad_clip",
)


def _validate_and_record_resume_override(
    override_cfg: DictConfig, explicit_optim_overrides: list
) -> None:
    if "flow" in override_cfg:
        raise ValueError(
            "Cannot override flow.* settings when resuming a checkpoint; "
            "evaluation reads flow settings from .hydra/config.yaml. Start a new run."
        )
    if "model" in override_cfg:
        model_sub = override_cfg["model"]
        if not isinstance(model_sub, DictConfig) or any(
            str(k) != "compile" for k in model_sub.keys()
        ):
            raise ValueError(
                "Cannot override model architecture or sequence length when resuming "
                "a checkpoint (only model.compile may change on resume)."
            )
    if "data" in override_cfg:
        data_sub = override_cfg["data"]
        if not isinstance(data_sub, DictConfig) or any(
            str(k) != "num_workers" for k in data_sub.keys()
        ):
            raise ValueError(
                "Cannot override dataset or data-layout settings when resuming "
                "a checkpoint (only data.num_workers may change on resume)."
            )
    if "optim" in override_cfg:
        optim_sub = override_cfg["optim"]
        if isinstance(optim_sub, DictConfig):
            for opt_key in optim_sub.keys():
                opt_field = str(opt_key)
                if (
                    opt_field in _OPTIM_OVERRIDE_FIELDS
                    and opt_field not in explicit_optim_overrides
                ):
                    explicit_optim_overrides.append(opt_field)


def resolve_resume_config(
    cfg: DictConfig, task_overrides: Optional[Sequence[str]] = None
) -> Tuple[DictConfig, str]:
    """Load saved run config for `load_dir` while preserving explicit CLI overrides."""
    work_dir = cfg.load_dir
    _, ckpt_path = checkpointing._resolve_root_and_checkpoint(work_dir)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Explicit resume checkpoint does not exist: {ckpt_path}"
        )
    loaded_cfg = checkpointing.load_cfg_from_path(work_dir)
    explicit_optim_overrides = []
    if task_overrides:
        struct_flags = _snapshot_struct_flags(loaded_cfg)
        _set_struct_recursive(loaded_cfg, False)
        try:
            for item in task_overrides:
                stripped = item.lstrip("+~")
                if stripped == "load_dir" or stripped.startswith("load_dir="):
                    continue
                if item.startswith("~"):
                    del_root = item[1:].split("=", 1)[0].split(".", 1)[0]
                    if del_root in ("flow", "model", "data"):
                        raise ValueError(
                            f"Cannot delete {del_root}.* settings when resuming a checkpoint."
                        )
                    _delete_dotted_key(loaded_cfg, item[1:])
                elif "=" in item:
                    clean_item = item.lstrip("+")
                    override_cfg = OmegaConf.from_dotlist([clean_item])
                    _validate_and_record_resume_override(
                        override_cfg, explicit_optim_overrides
                    )
                    loaded_cfg = OmegaConf.merge(loaded_cfg, override_cfg)
            if explicit_optim_overrides:
                loaded_cfg._resume_optim_overrides = explicit_optim_overrides
        finally:
            _restore_struct_flags(loaded_cfg, struct_flags)
    return loaded_cfg, work_dir


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    hydra_cfg = HydraConfig.get()
    is_resume = "load_dir" in cfg
    if is_resume:
        cfg, work_dir = resolve_resume_config(
            cfg, task_overrides=hydra_cfg.overrides.task
        )
    else:
        work_dir = (
            hydra_cfg.run.dir
            if hydra_cfg.mode == RunMode.RUN
            else os.path.join(hydra_cfg.sweep.dir, hydra_cfg.sweep.subdir)
        )
        os.makedirs(work_dir, exist_ok=True)

    with open_dict(cfg):
        cfg.work_dir = work_dir
        if is_resume:
            cfg.require_resume_checkpoint = True

    port = 12346

    if cfg.compute.ngpus == 1:
        run_mp_training(rank=0, world_size=1, cfg=cfg, port=port)
    else:
        mp.set_start_method("forkserver")
        mp.spawn(
            run_mp_training,
            args=(cfg.compute.ngpus, cfg, port),
            nprocs=cfg.compute.ngpus,
            join=True,
        )


if __name__ == "__main__":
    main()
