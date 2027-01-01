# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import importlib.util
import math
import os
import secrets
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
from utils.dist_utils import find_free_port as _find_free_port


def _validate_cfg_if_wandb_enabled(cfg: Any, extra_cfg: Any = None) -> None:
    """Validate OmegaConf resolvers before resolving sections when W&B may be enabled."""
    try:
        from utils.config_validation import validate_if_wandb_enabled
    except ModuleNotFoundError:
        cv_path = Path(__file__).resolve().parent / "utils" / "config_validation.py"
        spec = importlib.util.spec_from_file_location(
            "_fm_text_config_validation", cv_path
        )
        if spec is None or spec.loader is None:
            raise
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        validate_if_wandb_enabled = mod.validate_if_wandb_enabled

    validate_if_wandb_enabled(cfg, extra_cfg=extra_cfg, omegaconf_module=OmegaConf)


def _resolve_hydra_output_dir(hydra_cfg: Any) -> str:
    """Prefer resolved runtime.output_dir (safe under hydra.job.chdir=true)."""
    runtime = getattr(hydra_cfg, "runtime", None)
    runtime_out = getattr(runtime, "output_dir", None) if runtime is not None else None
    if isinstance(runtime_out, str) and runtime_out:
        return runtime_out
    if hydra_cfg.mode == RunMode.RUN:
        return str(hydra_cfg.run.dir)
    return os.path.join(hydra_cfg.sweep.dir, hydra_cfg.sweep.subdir)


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
    key_path, has_val, _ = spec.partition("=")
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
        parsed_del = OverridesParser.create().parse_overrides([f"~{spec}"])[0]
        expected = parsed_del.value()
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


_MIN_FP32_EPS = 1.1754943508222875e-38


def _is_valid_optim_override_value(field: str, val: Any) -> bool:
    if field == "fused":
        return type(val) is bool
    if field in ("warmup", "n_iters"):
        return type(val) is int and val >= (1 if field == "n_iters" else 0)
    if field in ("lr", "eta_min_ratio", "grad_clip", "weight_decay", "eps"):
        if type(val) not in (int, float) or not math.isfinite(val):
            return False
        if field == "eps":
            return val >= _MIN_FP32_EPS
        if field in ("lr", "weight_decay"):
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
    allow_unchanged_protected: bool = False,
) -> bool:
    """Validate override structure/keys before merge; return whether model.compile was set."""
    model_compile_overridden = False
    if "flow" in override_cfg and not allow_unchanged_protected:
        raise ValueError(
            "Cannot override flow.* settings when resuming a checkpoint; "
            "evaluation reads flow settings from .hydra/config.yaml. Start a new run."
        )
    if "model" in override_cfg:
        model_sub = override_cfg["model"]
        if not allow_unchanged_protected and (
            not isinstance(model_sub, DictConfig)
            or any(str(k) != "compile" for k in model_sub.keys())
        ):
            raise ValueError(
                "Cannot override model architecture or sequence length when resuming "
                "a checkpoint (only model.compile may change on resume)."
            )
        if isinstance(model_sub, DictConfig) and "compile" in model_sub:
            model_compile_overridden = True
    if "data" in override_cfg and not allow_unchanged_protected:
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
            {str(k) for k in loaded_cfg["optim"].keys()}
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
    """Parse a single non-delete Hydra override into a DictConfig using Hydra's parser."""
    parsed = OverridesParser.create().parse_overrides([str(item)])[0]
    nested: Any = parsed.value()
    for part in reversed(parsed.key_or_group.split(".")):
        nested = {part: nested}
    return OmegaConf.create(nested)


def _validate_compute_config(cfg: Any) -> int:
    ngpus = cfg.compute.ngpus
    if type(ngpus) is not int or ngpus <= 0:
        raise ValueError(f"compute.ngpus must be a positive integer, got {ngpus!r}.")
    nodes = (
        cfg.compute.get("nodes", 1)
        if hasattr(cfg.compute, "get")
        else getattr(cfg.compute, "nodes", 1)
    )
    if type(nodes) is not int or nodes != 1:
        raise ValueError(
            f"Multi-node training is not supported by run_train.py "
            f"(compute.nodes must be 1, got {nodes!r})."
        )
    return ngpus


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    created_tmp: Optional[Path] = None
    try:
        with open(tmp_path, "x", encoding="utf-8") as tmp_file:
            created_tmp = tmp_path
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
        created_tmp = None
    finally:
        if created_tmp is not None and created_tmp.exists():
            try:
                created_tmp.unlink()
            except OSError:
                pass


def _snapshot_protected_sections(cfg: Any) -> Optional[Dict[str, Any]]:
    """Return resolved snapshots of protected sections (flow, data, non-compile model)."""
    if not isinstance(cfg, DictConfig) or not hasattr(OmegaConf, "to_container"):
        return None
    _validate_cfg_if_wandb_enabled(cfg)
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
    _validate_cfg_if_wandb_enabled(cfg)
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


def _protected_values_equal(actual: Any, expected: Any) -> bool:
    """Compare resolved protected config structures without conflating bool, int, and float."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    # Preserve exact integer types for saved int fields (e.g. hidden_size, n_blocks,
    # num_workers) so float overrides like 16.0 cannot leak into Transformer/DataLoader.
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return False
        return all(_protected_values_equal(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(
            _protected_values_equal(x, y) for x, y in zip(actual, expected, strict=True)
        )
    return actual == expected


def _apply_resume_overrides(
    base_cfg: DictConfig,
    task_overrides: Optional[Sequence[str]] = None,
    allow_unchanged_protected: bool = False,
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
                            override_cfg,
                            loaded_cfg,
                            explicit_optim_overrides,
                            allow_unchanged_protected=allow_unchanged_protected,
                        )
                        or model_compile_overridden
                    )
                    loaded_cfg = OmegaConf.merge(loaded_cfg, override_cfg)
            # Validate and freeze resolved values after all merges so OmegaConf
            # interpolations (e.g. optim.warmup=${training.snapshot}) resolve
            # against the complete merged config and stay immune to later restores.
            if before_protected is not None:
                after_protected = _snapshot_protected_sections(loaded_cfg)
                if not _protected_values_equal(after_protected, before_protected):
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
    cfg: DictConfig,
    task_overrides: Optional[Sequence[str]] = None,
    saved_run_cfg_text: Optional[str] = None,
) -> Tuple[DictConfig, str]:
    """Load saved run config for `load_dir` while preserving explicit CLI overrides.

    ``saved_run_cfg_text`` is the already-read ``checkpoints/run_config.yaml`` text of
    ``load_dir``; passing it avoids reading the file a second time.
    """
    work_dir = cfg.load_dir
    root_dir, ckpt_path = checkpointing._resolve_root_and_checkpoint(work_dir)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Explicit resume checkpoint does not exist: {ckpt_path}"
        )
    if saved_run_cfg_text is None:
        loaded_cfg = checkpointing.load_cfg_from_path(work_dir)
    else:
        loaded_cfg = checkpointing._parse_cfg_text(
            saved_run_cfg_text, root_dir / "checkpoints" / "run_config.yaml"
        )
    _validate_cfg_if_wandb_enabled(loaded_cfg, extra_cfg=cfg)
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
        OmegaConf.create({"optim": dict.fromkeys(_KNOWN_OPTIM_KEYS)})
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


def _run_with_cfg(cfg: DictConfig, cli_mode: bool = False) -> None:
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

    # Validate unsafe resolvers BEFORE reading compute.ngpus, optim.*, load_dir, or
    # snapshotting protected sections whenever W&B may be enabled.
    _validate_cfg_if_wandb_enabled(cfg)

    hydra_cfg = HydraConfig.get()
    is_resume = "load_dir" in cfg
    if is_resume:
        raw_load_dir = cfg.get("load_dir")
        if raw_load_dir is None or (
            isinstance(raw_load_dir, str) and not raw_load_dir.strip()
        ):
            raise ValueError(
                f"load_dir must be a non-empty path when specified, got {raw_load_dir!r}."
            )
        # Resolve relative load_dir against Hydra's original launch cwd so
        # hydra.job.chdir=true does not look inside the newly created output dir.
        runtime = getattr(hydra_cfg, "runtime", None)
        orig_cwd = getattr(runtime, "cwd", None) if runtime is not None else None
        if (
            isinstance(raw_load_dir, str)
            and not os.path.isabs(raw_load_dir)
            and isinstance(orig_cwd, str)
            and orig_cwd
        ):
            resolved_load_dir = os.path.normpath(os.path.join(orig_cwd, raw_load_dir))
            if os.path.exists(resolved_load_dir) or not os.path.exists(raw_load_dir):
                with open_dict(cfg):
                    cfg.load_dir = resolved_load_dir
    cli_optim_overrides: list = []
    if is_resume:
        saved_yaml: Optional[str] = None
        if hasattr(RunMode, "RUN") and hasattr(hydra_cfg, "mode"):
            hydra_output_dir = _resolve_hydra_output_dir(hydra_cfg)
            root_dir, _ = checkpointing._resolve_root_and_checkpoint(cfg.load_dir)
            saved_run_cfg_path = root_dir / "checkpoints" / "run_config.yaml"
            if Path(hydra_output_dir).resolve() == root_dir.resolve():
                try:
                    saved_yaml = checkpointing._read_regular_text_bounded(
                        saved_run_cfg_path
                    )
                except FileNotFoundError:
                    saved_yaml = None
                if saved_yaml is not None:
                    hydra_config_path = root_dir / ".hydra" / "config.yaml"
                    if hydra_config_path.parent.is_dir():
                        _write_text_atomic(hydra_config_path, saved_yaml)
        # Parse the same text that was copied to .hydra/config.yaml (single read).
        cfg, work_dir = resolve_resume_config(
            cfg,
            task_overrides=hydra_cfg.overrides.task,
            saved_run_cfg_text=saved_yaml,
        )
    else:
        work_dir = _resolve_hydra_output_dir(hydra_cfg)
        os.makedirs(work_dir, exist_ok=True)
        work_path = Path(work_dir)
        existing_ckpt = work_path / "checkpoints" / "checkpoint.pth"
        saved_run_cfg_path = work_path / "checkpoints" / "run_config.yaml"
        hydra_config_path = work_path / ".hydra" / "config.yaml"
        if existing_ckpt.is_file():
            # Same-dir relaunch / SLURM requeue with an existing checkpoint:
            # prefer checkpoints/run_config.yaml, or fall back to untouched
            # .hydra/config.yaml for legacy checkpoints. Allow repeated original
            # CLI overrides whose resolved protected values match the saved run
            # (SLURM/Submitit requeues repeat the original command verbatim) while
            # rejecting any actual value change.
            original_yaml: Optional[str] = None
            loaded_from_run_cfg = False
            if hasattr(OmegaConf, "load"):
                try:
                    original_yaml = checkpointing._read_regular_text_bounded(
                        saved_run_cfg_path
                    )
                    loaded_from_run_cfg = True
                except FileNotFoundError:
                    if cli_mode:
                        try:
                            original_yaml = checkpointing._read_regular_text_bounded(
                                hydra_config_path
                            )
                        except FileNotFoundError:
                            original_yaml = None
            if original_yaml is not None:
                if loaded_from_run_cfg and hydra_config_path.parent.is_dir():
                    _write_text_atomic(hydra_config_path, original_yaml)
                base_cfg = checkpointing._parse_cfg_text(
                    original_yaml,
                    saved_run_cfg_path if loaded_from_run_cfg else hydra_config_path,
                )
                # The saved run decides whether W&B is on, and the composed cfg still
                # holds the raw CLI overrides: validate both before the overrides are
                # read from hydra_cfg.overrides.task (reading resolves them).
                _validate_cfg_if_wandb_enabled(base_cfg, extra_cfg=cfg)
                cfg, cli_optim_overrides = _apply_resume_overrides(
                    base_cfg,
                    task_overrides=hydra_cfg.overrides.task,
                    allow_unchanged_protected=True,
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
            # Fresh run (no checkpoint yet): validate config structure and CLI optim.*
            # overrides BEFORE persisting checkpoints/run_config.yaml.
            if "optim" in cfg and not isinstance(cfg.optim, DictConfig):
                raise ValueError(
                    f"cfg.optim must be a mapping config, got {type(cfg.optim).__name__}."
                )
            _validate_compute_config(cfg)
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
            if "optim" in cfg and "eps" in cfg.optim:
                if not _is_valid_optim_override_value("eps", cfg.optim.eps):
                    raise ValueError(
                        f"Invalid value {cfg.optim.eps!r} for optim.eps (must be > 0)."
                    )
            if isinstance(cfg, DictConfig) and hasattr(OmegaConf, "to_yaml"):
                _validate_cfg_if_wandb_enabled(cfg)
                frozen_snapshot = _freeze_protected_sections_for_snapshot(cfg)
                _write_text_atomic(
                    saved_run_cfg_path, OmegaConf.to_yaml(frozen_snapshot)
                )

    ngpus = _validate_compute_config(cfg)

    with open_dict(cfg):
        cfg.work_dir = work_dir
        if is_resume:
            cfg.require_resume_checkpoint = True
        elif cli_optim_overrides and existing_ckpt.is_file():
            cfg._resume_optim_overrides = cli_optim_overrides

    port = _find_free_port()

    if ngpus == 1:
        run_mp_training(rank=0, world_size=1, cfg=cfg, port=port)
    else:
        mp.spawn(
            run_mp_training,
            args=(ngpus, cfg, port),
            nprocs=ngpus,
            join=True,
        )


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).resolve().parent / "configs"),
    config_name="config",
)
def _cli_main(cfg: DictConfig) -> None:
    _run_with_cfg(cfg, cli_mode=True)


def main(cfg: Any = None):
    if cfg is not None:
        return _run_with_cfg(cfg, cli_mode=False)

    from hydra._internal.hydra import Hydra
    from omegaconf.basecontainer import BaseContainer

    resolver_name = "_fm_safe_output_subdir"
    prev_resolver = BaseContainer._resolvers.get(resolver_name)
    BaseContainer._resolvers[resolver_name] = checkpointing._safe_output_subdir_resolver

    orig_compose_config = Hydra.compose_config

    def _guarded_compose_config(self: Any, *args: Any, **kwargs: Any) -> DictConfig:
        composed = orig_compose_config(self, *args, **kwargs)
        if "hydra" in composed and "output_subdir" in composed.hydra:
            raw_node = composed.hydra._get_node("output_subdir")
            raw_sub = raw_node._value() if raw_node is not None else None
            if raw_sub is not None and not (
                isinstance(raw_sub, str) and raw_sub.startswith(f"${{{resolver_name}:")
            ):
                quoted_sub = checkpointing._quote_omegaconf_resolver_arg(str(raw_sub))
                wrapped = (
                    f"${{{resolver_name}:${{hydra.runtime.output_dir}},"
                    f"{quoted_sub},${{oc.select:load_dir,null}}}}"
                )
                quoted_override = checkpointing._quote_hydra_single_override(wrapped)
                with open_dict(composed):
                    composed.hydra.output_subdir = wrapped
                    raw_h_ovs = OmegaConf.to_container(
                        composed.hydra.overrides.hydra, resolve=False
                    )
                    h_ovs = [
                        str(o)
                        for o in (raw_h_ovs if isinstance(raw_h_ovs, list) else [])
                        if not str(o).lstrip("+~").startswith("hydra.output_subdir=")
                    ]
                    h_ovs.append(f"hydra.output_subdir={quoted_override}")
                    composed.hydra.overrides.hydra = h_ovs
        return composed

    Hydra.compose_config = _guarded_compose_config  # type: ignore[method-assign]
    try:
        return _cli_main()
    finally:
        Hydra.compose_config = orig_compose_config  # type: ignore[method-assign]
        if prev_resolver is None:
            BaseContainer._resolvers.pop(resolver_name, None)
        else:
            BaseContainer._resolvers[resolver_name] = prev_resolver


if __name__ == "__main__":
    main()
