# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import math
import os
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import hydra
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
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


def _is_valid_optim_override_value(field: str, val: Any) -> bool:
    if field == "fused":
        return type(val) is bool
    if field in ("warmup", "n_iters"):
        return type(val) is int and val >= (1 if field == "n_iters" else 0)
    if field in ("lr", "eta_min_ratio", "grad_clip", "weight_decay", "eps"):
        if type(val) not in (int, float) or not math.isfinite(val):
            return False
        if field in ("lr", "weight_decay", "eps"):
            return val >= 0.0
        if field == "eta_min_ratio":
            return 0.0 <= val <= 1.0
        return True
    if field in ("beta1", "beta2"):
        return type(val) in (int, float) and math.isfinite(val) and 0.0 <= val < 1.0
    return True


def _validate_and_record_resume_override(
    override_cfg: DictConfig,
    loaded_cfg: DictConfig,
    explicit_optim_overrides: list,
) -> bool:
    """Validate override structure/keys before merge; return whether model.compile was set."""
    model_compile_overridden = False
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
        if "compile" in model_sub:
            model_compile_overridden = True
    if "data" in override_cfg:
        raise ValueError(
            "Cannot override data.* settings (including data.num_workers, which "
            "changes preprocessing shard count and block layout) when resuming a "
            "checkpoint."
        )
    if "optim" in override_cfg:
        optim_sub = override_cfg["optim"]
        if not isinstance(optim_sub, DictConfig):
            raise ValueError(
                "optim override on resume must be a mapping or dotted key."
            )
        existing_optim_keys = (
            set(str(k) for k in loaded_cfg["optim"].keys())
            if "optim" in loaded_cfg and isinstance(loaded_cfg["optim"], DictConfig)
            else set()
        )
        allowed_optim_keys = existing_optim_keys | set(_OPTIM_OVERRIDE_FIELDS)
        for opt_key in optim_sub.keys():
            opt_field = str(opt_key)
            if ":" in opt_field or opt_field not in allowed_optim_keys:
                raise ValueError(
                    f"Unrecognized or malformed optim resume override key "
                    f"{opt_field!r}; use dotted syntax (e.g. 'optim.lr=0.01') or "
                    "add spaces after colons in grouped YAML ('optim={lr: 0.01}')."
                )
            if (
                opt_field in _OPTIM_OVERRIDE_FIELDS
                and opt_field not in explicit_optim_overrides
            ):
                explicit_optim_overrides.append(opt_field)
    return model_compile_overridden


def _parse_resume_override_cfg(item: str) -> DictConfig:
    """Parse a single non-delete Hydra override into a DictConfig, supporting compact dicts."""
    parsed = OverridesParser.create().parse_overrides([str(item)])[0]
    val = parsed.value()
    if isinstance(val, dict):
        nested: Any = val
        for part in reversed(parsed.key_or_group.split(".")):
            nested = {part: nested}
        return OmegaConf.create(nested)
    return OmegaConf.from_dotlist([item.lstrip("+")])


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _find_free_port() -> int:
    env_port = os.environ.get("MASTER_PORT", "").strip()
    if env_port:
        if not (env_port.isascii() and env_port.isdigit()):
            raise ValueError(f"Invalid MASTER_PORT environment variable: {env_port!r}.")
        port = int(env_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"MASTER_PORT must be in [1, 65535], got {port}.")
        return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _snapshot_protected_sections(cfg: Any) -> Optional[Dict[str, Any]]:
    """Return resolved snapshots of protected sections (flow, data, non-compile model)."""
    if not isinstance(cfg, DictConfig) or not hasattr(OmegaConf, "to_container"):
        return None
    snapshot: Dict[str, Any] = {}
    for section in ("flow", "data", "model"):
        if section not in cfg:
            continue
        raw = cfg[section]
        if isinstance(raw, DictConfig):
            resolved = OmegaConf.to_container(raw, resolve=True)
            if section == "model" and isinstance(resolved, dict):
                resolved = {k: v for k, v in resolved.items() if k != "compile"}
                if not resolved:
                    continue
            snapshot[section] = resolved
        else:
            snapshot[section] = raw
    return snapshot


def _freeze_protected_sections_for_snapshot(cfg: DictConfig) -> DictConfig:
    """Return a copy of cfg with protected sections (flow, data, non-compile model) resolved."""
    if not hasattr(OmegaConf, "to_container") or not hasattr(OmegaConf, "create"):
        return cfg
    raw_container = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(raw_container, dict):
        return cfg
    for section in ("flow", "data", "model"):
        if section not in cfg:
            continue
        sec_node = cfg[section]
        if isinstance(sec_node, DictConfig):
            resolved = OmegaConf.to_container(sec_node, resolve=True)
            if (
                section == "model"
                and isinstance(resolved, dict)
                and isinstance(raw_container.get("model"), dict)
                and "compile" in raw_container["model"]
            ):
                resolved["compile"] = raw_container["model"]["compile"]
            raw_container[section] = resolved
    return OmegaConf.create(raw_container)


def _extract_requested_output_subdir(argv: Sequence[str]) -> Optional[str]:
    """Return requested hydra.output_subdir from CLI argv (default '.hydra'; None if disabled)."""
    subdir: Optional[str] = ".hydra"
    for raw_arg in argv:
        key, sep, val = str(raw_arg).partition("=")
        if not sep:
            continue
        if key.lstrip("+~") == "hydra.output_subdir":
            cleaned = val.strip().strip("'\"")
            subdir = None if cleaned.lower() in ("null", "none", "") else cleaned
    return subdir


def _apply_resume_overrides(
    base_cfg: DictConfig, task_overrides: Optional[Sequence[str]] = None
) -> Tuple[DictConfig, list]:
    """Validate and merge resume CLI overrides onto base_cfg."""
    loaded_cfg = base_cfg
    explicit_optim_overrides: list = []
    model_compile_overridden = False
    before_protected = _snapshot_protected_sections(loaded_cfg)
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
                    if del_root in ("flow", "model", "data", "optim"):
                        raise ValueError(
                            f"Cannot delete {del_root}.* settings when resuming a checkpoint."
                        )
                    _delete_dotted_key(loaded_cfg, item[1:])
                elif "=" in item:
                    override_cfg = _parse_resume_override_cfg(item)
                    model_compile_overridden = (
                        _validate_and_record_resume_override(
                            override_cfg, loaded_cfg, explicit_optim_overrides
                        )
                        or model_compile_overridden
                    )
                    loaded_cfg = OmegaConf.merge(loaded_cfg, override_cfg)
            # Validate and freeze resolved values after all merges so OmegaConf
            # interpolations (e.g. optim.warmup=${training.snapshot}) resolve
            # against the complete merged config and stay immune to later restores.
            if before_protected is not None:
                after_protected = _snapshot_protected_sections(loaded_cfg)
                if after_protected != before_protected:
                    raise ValueError(
                        "Cannot change resolved flow.*, data.*, or non-compile model.* "
                        "settings when resuming a checkpoint (including via interpolated "
                        "config keys)."
                    )
            if model_compile_overridden:
                compile_val = loaded_cfg.model["compile"]
                if type(compile_val) is not bool:
                    raise ValueError(
                        f"model.compile resume override must be a bool, got {compile_val!r}."
                    )
                loaded_cfg.model["compile"] = compile_val
            for opt_field in explicit_optim_overrides:
                opt_val = loaded_cfg.optim[opt_field]
                if not _is_valid_optim_override_value(opt_field, opt_val):
                    raise ValueError(
                        f"Invalid value {opt_val!r} for optim.{opt_field} resume override."
                    )
                loaded_cfg.optim[opt_field] = (
                    float(opt_val) if opt_field in ("beta1", "beta2") else opt_val
                )
            if explicit_optim_overrides:
                loaded_cfg._resume_optim_overrides = explicit_optim_overrides
        finally:
            _restore_struct_flags(loaded_cfg, struct_flags)
    return loaded_cfg, explicit_optim_overrides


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
    loaded_cfg, _ = _apply_resume_overrides(loaded_cfg, task_overrides=task_overrides)
    return loaded_cfg, work_dir


_KNOWN_OPTIM_KEYS = frozenset(_OPTIM_OVERRIDE_FIELDS) | {"optimizer", "log_lr_every"}


def _validate_same_dir_relaunch_overrides(
    task_overrides: Optional[Sequence[str]],
) -> None:
    """Enforce resume-safe override restrictions on a pre-existing checkpoint dir."""
    if not task_overrides:
        return
    parser = OverridesParser.create()
    schema_cfg = (
        OmegaConf.create({"optim": {k: None for k in _KNOWN_OPTIM_KEYS}})
        if hasattr(OmegaConf, "create")
        else None
    )
    for raw in task_overrides:
        item = str(raw)
        stripped = item.lstrip("+~")
        if stripped == "load_dir" or stripped.startswith("load_dir="):
            continue
        if item.startswith("~"):
            del_root = item[1:].split("=", 1)[0].split(".", 1)[0]
            if del_root in ("flow", "model", "data", "optim"):
                raise ValueError(
                    f"Cannot delete {del_root}.* settings when resuming a checkpoint."
                )
            continue
        try:
            parsed = parser.parse_overrides([item])[0]
            key = parsed.key_or_group
            val = parsed.value()
        except Exception:
            # Fall back to OmegaConf dotlist parsing for YAML-spaced dict syntax
            # (e.g. "+optim={typo: 1}") that Hydra 1.3's ANTLR grammar rejects.
            override_cfg = OmegaConf.from_dotlist([item.lstrip("+")])
            _validate_and_record_resume_override(
                override_cfg,
                (
                    schema_cfg
                    if isinstance(schema_cfg, DictConfig)
                    else OmegaConf.create({})
                ),
                [],
            )
            continue
        root = key.split(".", 1)[0]
        if root == "flow":
            raise ValueError(
                "Cannot override flow.* settings when resuming a checkpoint; "
                "evaluation reads flow settings from .hydra/config.yaml. Start a new run."
            )
        if root == "data":
            raise ValueError(
                "Cannot override data.* settings (including data.num_workers, which "
                "changes preprocessing shard count and block layout) when resuming a "
                "checkpoint."
            )
        if root == "model":
            if key == "model.compile":
                continue
            if (
                key == "model"
                and isinstance(val, dict)
                and set(val.keys()) <= {"compile"}
            ):
                continue
            raise ValueError(
                "Cannot override model architecture or sequence length when resuming "
                "a checkpoint (only model.compile may change on resume)."
            )
        if root == "optim":
            if key == "optim":
                if not isinstance(val, dict):
                    raise ValueError(
                        "optim override on resume must be a mapping or dotted key."
                    )
                opt_keys = [str(k) for k in val.keys()]
            else:
                opt_keys = [key.split(".", 1)[1].split(".", 1)[0]]
            for opt_field in opt_keys:
                if ":" in opt_field or opt_field not in _KNOWN_OPTIM_KEYS:
                    raise ValueError(
                        f"Unrecognized or malformed optim resume override key "
                        f"{opt_field!r}; use dotted syntax (e.g. 'optim.lr=0.01') or "
                        "add spaces after colons in grouped YAML ('optim={lr: 0.01}')."
                    )


def _run_with_cfg(
    cfg: DictConfig,
    cli_mode: bool = False,
    deferred_output_subdir: Optional[str] = None,
) -> None:
    def _extract_cli_optim_overrides(
        task_overrides: Optional[Sequence[str]],
    ) -> list:
        cli_optim_overrides: list = []
        parser = OverridesParser.create()
        for override in parser.parse_overrides([str(o) for o in task_overrides or []]):
            if override.is_delete():
                continue
            key = override.key_or_group
            if key == "optim":
                value = override.value()
                fields = [str(k) for k in value] if isinstance(value, dict) else []
            elif key.startswith("optim."):
                fields = [key.split(".")[1]]
            else:
                continue
            for opt_field in fields:
                if (
                    opt_field in _OPTIM_OVERRIDE_FIELDS
                    and opt_field not in cli_optim_overrides
                ):
                    cli_optim_overrides.append(opt_field)
        return cli_optim_overrides

    hydra_cfg = HydraConfig.get()
    is_resume = "load_dir" in cfg
    cli_optim_overrides: list = []
    if is_resume:
        if hasattr(RunMode, "RUN") and hasattr(hydra_cfg, "mode"):
            hydra_output_dir = (
                hydra_cfg.run.dir
                if hydra_cfg.mode == RunMode.RUN
                else os.path.join(hydra_cfg.sweep.dir, hydra_cfg.sweep.subdir)
            )
            root_dir, _ = checkpointing._resolve_root_and_checkpoint(cfg.load_dir)
            saved_run_cfg_path = root_dir / "checkpoints" / "run_config.yaml"
            if (
                saved_run_cfg_path.is_file()
                and Path(hydra_output_dir).resolve() == root_dir.resolve()
            ):
                hydra_config_path = root_dir / ".hydra" / "config.yaml"
                if hydra_config_path.parent.is_dir():
                    _write_text_atomic(
                        hydra_config_path,
                        saved_run_cfg_path.read_text(encoding="utf-8"),
                    )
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
        work_path = Path(work_dir)
        existing_ckpt = work_path / "checkpoints" / "checkpoint.pth"
        saved_run_cfg_path = work_path / "checkpoints" / "run_config.yaml"
        hydra_config_path = work_path / ".hydra" / "config.yaml"
        if existing_ckpt.is_file():
            # Same-dir relaunch with an existing checkpoint: prefer checkpoints/run_config.yaml,
            # or fall back to untouched .hydra/config.yaml for legacy pre-PR checkpoints (which
            # main() protected via hydra.output_subdir=null so Hydra never overwrote it).
            if saved_run_cfg_path.is_file() and hasattr(OmegaConf, "load"):
                original_yaml = saved_run_cfg_path.read_text(encoding="utf-8")
                if hydra_config_path.parent.is_dir():
                    _write_text_atomic(hydra_config_path, original_yaml)
                base_cfg = OmegaConf.load(saved_run_cfg_path)
                cfg, cli_optim_overrides = _apply_resume_overrides(
                    base_cfg, task_overrides=hydra_cfg.overrides.task
                )
            elif (
                cli_mode and hydra_config_path.is_file() and hasattr(OmegaConf, "load")
            ):
                base_cfg = OmegaConf.load(hydra_config_path)
                cfg, cli_optim_overrides = _apply_resume_overrides(
                    base_cfg, task_overrides=hydra_cfg.overrides.task
                )
            else:
                _validate_same_dir_relaunch_overrides(hydra_cfg.overrides.task)
                if "model" in cfg and "compile" in cfg.model:
                    if type(cfg.model["compile"]) is not bool:
                        raise ValueError(
                            f"model.compile resume override must be a bool, got {cfg.model['compile']!r}."
                        )
                cli_optim_overrides = _extract_cli_optim_overrides(
                    hydra_cfg.overrides.task
                )
                for opt_field in cli_optim_overrides:
                    opt_val = cfg.optim[opt_field]
                    if not _is_valid_optim_override_value(opt_field, opt_val):
                        raise ValueError(
                            f"Invalid value {opt_val!r} for optim.{opt_field} override."
                        )
                    cfg.optim[opt_field] = (
                        float(opt_val) if opt_field in ("beta1", "beta2") else opt_val
                    )
        else:
            # Fresh run (no checkpoint yet): validate/normalize CLI optim.* overrides
            # BEFORE persisting run_config.yaml, and overwrite any stale snapshot left
            # by a prior failed attempt before the first checkpoint was saved.
            cli_optim_overrides = _extract_cli_optim_overrides(hydra_cfg.overrides.task)
            for opt_field in cli_optim_overrides:
                opt_val = cfg.optim[opt_field]
                if not _is_valid_optim_override_value(opt_field, opt_val):
                    raise ValueError(
                        f"Invalid value {opt_val!r} for optim.{opt_field} override."
                    )
                cfg.optim[opt_field] = (
                    float(opt_val) if opt_field in ("beta1", "beta2") else opt_val
                )
            if isinstance(cfg, DictConfig) and hasattr(OmegaConf, "to_yaml"):
                frozen_snapshot = _freeze_protected_sections_for_snapshot(cfg)
                frozen_yaml = OmegaConf.to_yaml(frozen_snapshot)
                _write_text_atomic(saved_run_cfg_path, frozen_yaml)
                if deferred_output_subdir is not None:
                    _write_text_atomic(
                        work_path / deferred_output_subdir / "config.yaml",
                        frozen_yaml,
                    )

    with open_dict(cfg):
        cfg.work_dir = work_dir
        if is_resume:
            cfg.require_resume_checkpoint = True
        elif cli_optim_overrides:
            cfg._resume_optim_overrides = cli_optim_overrides

    port = _find_free_port()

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


def main(cfg: Any = None):
    if cfg is not None:
        return _run_with_cfg(cfg, cli_mode=False)
    help_flags = {"-h", "--help", "--hydra-help", "--info", "--version"}
    is_help = any(arg in help_flags for arg in sys.argv[1:])
    requested_subdir = _extract_requested_output_subdir(sys.argv[1:])

    @hydra.main(
        version_base=None,
        config_path=str(Path(__file__).resolve().parent / "configs"),
        config_name="config",
    )
    def _cli_main(cli_cfg: DictConfig) -> None:
        _run_with_cfg(
            cli_cfg,
            cli_mode=True,
            deferred_output_subdir=requested_subdir,
        )

    if is_help:
        return _cli_main()
    # Prevent Hydra from overwriting an existing run's .hydra/config.yaml before
    # _run_with_cfg validates the resolved output directory and checkpoint source.
    prev_argv = list(sys.argv)
    sys.argv.append("hydra.output_subdir=null")
    try:
        return _cli_main()
    finally:
        sys.argv[:] = prev_argv


if __name__ == "__main__":
    main()
