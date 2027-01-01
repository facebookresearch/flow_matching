# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import logging
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from torch.nn import Module, Parameter, ParameterList

logger = logging.getLogger(__name__)


def _has_internal_overlap(t: torch.Tensor) -> bool:
    if t.layout != torch.strided or t.numel() <= 1 or t.is_meta:
        return False
    checker = getattr(torch, "_debug_has_internal_overlap", None)
    if callable(checker):
        return bool(checker(t) != 0)
    return any(
        stride == 0 and size > 1
        for stride, size in zip(t.stride(), t.shape, strict=True)
    )


def _set_submodule_param(root: Module, dotted_name: str, param: Parameter) -> None:
    parent_path, _, attr_name = dotted_name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr_name, param)


def _set_submodule_buffer(root: Module, dotted_name: str, buf: torch.Tensor) -> None:
    parent_path, _, attr_name = dotted_name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    parent._buffers[attr_name] = buf


def _ema_state_dict_hook(
    module: "EMA", destination, prefix: str, local_metadata
) -> None:
    if isinstance(local_metadata, dict):
        local_metadata["ema_param_names"] = list(module._tracked_param_names)
    if not module.training and len(module.backup_params) == len(
        module._tracked_param_names
    ):
        # In eval mode, live parameters hold active shadows while true live
        # training weights sit in backup_params; serialize one shared ordinary
        # live backup tensor under every alias (including tied/shared parameters).
        param_id_to_clone: Dict[int, torch.Tensor] = {}
        with torch.inference_mode(False), torch.no_grad():
            for param, backup in zip(
                module._tracked_params(), module.backup_params, strict=True
            ):
                param_id_to_clone[id(param)] = (
                    backup.detach().to(device=param.device, dtype=param.dtype).clone()
                )
            for alias_name, param in module.model.named_parameters(
                remove_duplicate=False
            ):
                cloned = param_id_to_clone.get(id(param))
                if cloned is not None:
                    key = f"{prefix}model.{alias_name}"
                    if key in destination:
                        destination[key] = cloned


_BUILTIN_PRE_HOOK_NAMES = {
    "_validate_time_factor_pre_hook",
    "_ema_pre_load_state_dict",
}


def _is_builtin_pre_hook(hook: Any) -> bool:
    for candidate in (
        hook,
        getattr(hook, "hook", None),
        getattr(hook, "func", None),
    ):
        if getattr(candidate, "__name__", None) in _BUILTIN_PRE_HOOK_NAMES:
            return True
    return False


def _module_has_user_pre_hooks(mod: torch.nn.Module) -> bool:
    hooks = getattr(mod, "_load_state_dict_pre_hooks", None)
    return bool(hooks and any(not _is_builtin_pre_hook(h) for h in hooks.values()))


def _has_user_load_pre_hooks(root: torch.nn.Module) -> bool:
    for _, sub_mod in root.named_modules(remove_duplicate=False):
        if _module_has_user_pre_hooks(sub_mod):
            return True
    return False


class _ScopedModules(dict):
    """One-shot wrapper around module._modules whose items() generator cleans up on exit or exception."""

    def __init__(self, orig_modules: dict, owner: torch.nn.Module, on_exit) -> None:
        super().__init__(orig_modules)
        self._orig = orig_modules
        self._owner = owner
        self._on_exit = on_exit

    def items(self):
        self._owner._modules = self._orig
        try:
            yield from self._orig.items()
        finally:
            self._on_exit()


def _cleanup_temp_obs_handles(module: "EMA") -> None:
    if isinstance(module._modules, _ScopedModules):
        module._modules = module._modules._orig
    handles = getattr(module, "_temp_obs_handles", None)
    if handles is not None:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        delattr(module, "_temp_obs_handles")


def _is_compatible_param_shape(src_shape: torch.Size, dst_shape: torch.Size) -> bool:
    """Match PyTorch's _load_from_state_dict shape check (including legacy [1] -> scalar)."""
    return src_shape == dst_shape or (
        dst_shape == torch.Size([]) and src_shape == torch.Size([1])
    )


def _attach_ema_load_observers(
    module: "EMA",
    alias_groups: Dict[int, List[str]],
    observed_live: Set[int],
    observed_live_aliases: Dict[int, List[str]],
    observed_shadow: Set[int],
) -> Tuple[List[Any], List[Tuple[str, torch.nn.Module]]]:
    """Attach temporary end-of-chain pre-hooks to child modules of EMA.

    These run strictly after any user pre-hooks on module.model descendants and
    module.shadow_params, and strictly before PyTorch copies/assigns parameters,
    giving exact ground truth without hook replay, missing_keys spoofing,
    inference-mode version blind spots, or shared-storage version collisions.
    """
    by_submod: Dict[torch.nn.Module, List[Tuple[int, str, str]]] = {}
    orig_owners: List[Tuple[str, torch.nn.Module]] = []
    for idx, aliases in alias_groups.items():
        for alias_name in aliases:
            parts = alias_name.split(".")
            parent: torch.nn.Module = module.model
            for part in parts[:-1]:
                child = parent._modules[part]
                if child is None:
                    raise RuntimeError(f"Missing submodule {part!r} for {alias_name!r}")
                parent = child
            orig_owners.append((alias_name, parent))
            by_submod.setdefault(parent, []).append((idx, alias_name, parts[-1]))

    handles: List[Any] = []
    for submod, entries in by_submod.items():

        def _make_live_obs(
            sub_entries: List[Tuple[int, str, str]], target_mod: torch.nn.Module
        ):
            def _obs(state_dict, prefix, *_rest) -> None:
                for p_idx, full_alias, local_name in sub_entries:
                    key = f"{prefix}{local_name}"
                    if key in state_dict:
                        val = state_dict[key]
                        cur = target_mod._parameters.get(local_name)
                        if (
                            isinstance(val, torch.Tensor)
                            and isinstance(cur, torch.Tensor)
                            and _is_compatible_param_shape(val.shape, cur.shape)
                        ):
                            observed_live.add(p_idx)
                            if full_alias not in observed_live_aliases.get(p_idx, []):
                                observed_live_aliases.setdefault(p_idx, []).append(
                                    full_alias
                                )

            return _obs

        handles.append(
            submod._register_load_state_dict_pre_hook(_make_live_obs(entries, submod))
        )

    def _shadow_obs(state_dict, prefix, *_rest) -> None:
        for s_idx in range(len(module.shadow_params)):
            key = f"{prefix}{s_idx}"
            if key in state_dict:
                val = state_dict[key]
                cur = module.shadow_params[s_idx]
                if isinstance(val, torch.Tensor) and _is_compatible_param_shape(
                    val.shape, cur.shape
                ):
                    observed_shadow.add(s_idx)

    handles.append(module.shadow_params._register_load_state_dict_pre_hook(_shadow_obs))
    return handles, orig_owners


def _clone_snapshot_cpu(tensor: torch.Tensor) -> torch.Tensor:
    # Keep rollback snapshots on CPU so a model with user/spectral_norm load
    # pre-hooks never doubles peak GPU memory during load_state_dict.
    with torch.inference_mode(False), torch.no_grad():
        return tensor.detach().to(device="cpu", copy=True)


def _restore_tensor_state(
    orig: torch.Tensor,
    saved_cpu: torch.Tensor,
    orig_device: torch.device,
    orig_dtype: torch.dtype,
    orig_shape: torch.Size,
    orig_is_inference: bool,
    use_swap: bool,
    orig_requires_grad: Optional[bool] = None,
) -> None:
    # Always restore from a private replacement built from saved_cpu (never by
    # scanning caller state_dict entries by data_ptr, which can alias unrelated
    # views and fails on non-strided layouts like sparse COO tensors).
    swap_fn = getattr(torch.utils, "swap_tensors", None)
    metadata_diverged = (
        orig.dtype != orig_dtype
        or orig.device != orig_device
        or orig.shape != orig_shape
        or orig.layout != saved_cpu.layout
        or orig.is_inference() != orig_is_inference
    )
    if (use_swap or metadata_diverged) and callable(swap_fn):
        with torch.inference_mode(orig_is_inference), torch.no_grad():
            restored = saved_cpu.to(device=orig_device, dtype=orig_dtype, copy=True)
        replacement = (
            Parameter(
                restored,
                requires_grad=(
                    orig_requires_grad
                    if orig_requires_grad is not None
                    else orig.requires_grad
                ),
            )
            if isinstance(orig, Parameter)
            else restored
        )
        swap_fn(orig, replacement)
        return
    with torch.inference_mode(orig.is_inference()), torch.no_grad():
        orig.copy_(saved_cpu.to(device=orig_device, dtype=orig_dtype))


def _snapshot_ema_state(module: "EMA"):
    saved_params: List[
        Tuple[
            str,
            Parameter,
            Optional[torch.Tensor],
            torch.device,
            torch.dtype,
            torch.Size,
            Optional[Tuple[int, ...]],
            bool,
            bool,
        ]
    ] = []
    seen_ids: Set[int] = set()
    for name, param in module.named_parameters(remove_duplicate=False):
        clone_val = (
            None
            if (id(param) in seen_ids or param.is_meta)
            else _clone_snapshot_cpu(param)
        )
        seen_ids.add(id(param))
        saved_params.append(
            (
                name,
                param,
                clone_val,
                param.device,
                param.dtype,
                param.shape,
                param.stride() if param.layout == torch.strided else None,
                param.is_inference(),
                param.requires_grad,
            )
        )
    saved_buffers: List[
        Tuple[
            str,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            torch.device,
            torch.dtype,
            torch.Size,
            Optional[Tuple[int, ...]],
            bool,
        ]
    ] = []
    for name, buf in module.named_buffers(remove_duplicate=False):
        if buf is None:
            saved_buffers.append(
                (
                    name,
                    None,
                    None,
                    torch.device("cpu"),
                    torch.float32,
                    torch.Size(),
                    None,
                    False,
                )
            )
            continue
        clone_val = (
            None if (id(buf) in seen_ids or buf.is_meta) else _clone_snapshot_cpu(buf)
        )
        seen_ids.add(id(buf))
        saved_buffers.append(
            (
                name,
                buf,
                clone_val,
                buf.device,
                buf.dtype,
                buf.shape,
                buf.stride() if buf.layout == torch.strided else None,
                buf.is_inference(),
            )
        )
    saved_backups: List[
        Tuple[
            torch.Tensor,
            Optional[torch.Tensor],
            torch.device,
            torch.dtype,
            torch.Size,
            bool,
        ]
    ] = [
        (
            b,
            None if b.is_meta else _clone_snapshot_cpu(b),
            b.device,
            b.dtype,
            b.shape,
            b.is_inference(),
        )
        for b in module.backup_params
    ]
    return saved_params, saved_buffers, saved_backups


def _snapshot_state_dict_cpu(state_dict: Dict[str, Any]):
    saved: List[
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.device,
            torch.dtype,
            torch.Size,
            bool,
            bool,
        ]
    ] = []
    seen_ids: Set[int] = set()
    for val in state_dict.values():
        if (
            isinstance(val, torch.Tensor)
            and not val.is_meta
            and id(val) not in seen_ids
        ):
            seen_ids.add(id(val))
            saved.append(
                (
                    val,
                    _clone_snapshot_cpu(val),
                    val.device,
                    val.dtype,
                    val.shape,
                    val.is_inference(),
                    val.requires_grad,
                )
            )
    return saved


def _is_swap_module_params_enabled() -> bool:
    get_swap = getattr(
        getattr(torch, "__future__", None),
        "get_swap_module_params_on_conversion",
        None,
    )
    return bool(callable(get_swap) and get_swap())


def _swap_or_set_param(
    root: torch.nn.Module,
    alias_names: List[str],
    existing_param: Parameter,
    ordinary_param: Parameter,
    swap_active: bool,
) -> Parameter:
    swap_fn = getattr(torch.utils, "swap_tensors", None)
    if swap_active and callable(swap_fn):
        swap_fn(existing_param, ordinary_param)
        for alias_name in alias_names:
            if root.get_parameter(alias_name) is not existing_param:
                _set_submodule_param(root, alias_name, existing_param)
        return existing_param
    for alias_name in alias_names:
        _set_submodule_param(root, alias_name, ordinary_param)
    return ordinary_param


def _restore_ema_state(
    module: "EMA",
    snapshot,
    use_swap: bool = False,
    sd_snapshot=None,
) -> None:
    saved_params, saved_buffers, saved_backups = snapshot
    swap_fn = getattr(torch.utils, "swap_tensors", None)
    for (
        name,
        orig_param,
        saved_cpu,
        orig_dev,
        orig_dt,
        orig_sh,
        orig_stride,
        orig_inf,
        orig_rg,
    ) in saved_params:
        _set_submodule_param(module, name, orig_param)
        if saved_cpu is not None:
            _restore_tensor_state(
                orig_param,
                saved_cpu,
                orig_dev,
                orig_dt,
                orig_sh,
                orig_inf,
                use_swap=use_swap,
                orig_requires_grad=orig_rg,
            )
        elif (
            use_swap
            and orig_dev.type == "meta"
            and not orig_param.is_meta
            and callable(swap_fn)
        ):
            with torch.inference_mode(orig_inf), torch.no_grad():
                meta_t = (
                    torch.empty_strided(
                        orig_sh, orig_stride, dtype=orig_dt, device="meta"
                    )
                    if orig_stride is not None
                    else torch.empty(orig_sh, dtype=orig_dt, device="meta")
                )
                meta_param = Parameter(meta_t, requires_grad=orig_rg)
            swap_fn(orig_param, meta_param)
    for (
        name,
        orig_buf,
        saved_cpu,
        orig_dev,
        orig_dt,
        orig_sh,
        orig_stride,
        orig_inf,
    ) in saved_buffers:
        if orig_buf is not None:
            _set_submodule_buffer(module, name, orig_buf)
            if saved_cpu is not None:
                _restore_tensor_state(
                    orig_buf,
                    saved_cpu,
                    orig_dev,
                    orig_dt,
                    orig_sh,
                    orig_inf,
                    use_swap=use_swap,
                )
            elif (
                use_swap
                and orig_dev.type == "meta"
                and not orig_buf.is_meta
                and callable(swap_fn)
            ):
                with torch.inference_mode(orig_inf), torch.no_grad():
                    meta_b = (
                        torch.empty_strided(
                            orig_sh, orig_stride, dtype=orig_dt, device="meta"
                        )
                        if orig_stride is not None
                        else torch.empty(orig_sh, dtype=orig_dt, device="meta")
                    )
                swap_fn(orig_buf, meta_b)
    for (
        orig_backup,
        saved_cpu,
        orig_dev,
        orig_dt,
        orig_sh,
        orig_inf,
    ) in saved_backups:
        if saved_cpu is not None:
            _restore_tensor_state(
                orig_backup,
                saved_cpu,
                orig_dev,
                orig_dt,
                orig_sh,
                orig_inf,
                use_swap=use_swap,
            )
    module.backup_params = [entry[0] for entry in saved_backups]
    if sd_snapshot is not None:
        for (
            sd_tensor,
            saved_cpu,
            orig_dev,
            orig_dt,
            orig_sh,
            orig_inf,
            orig_rg,
        ) in sd_snapshot:
            _restore_tensor_state(
                sd_tensor,
                saved_cpu,
                orig_dev,
                orig_dt,
                orig_sh,
                orig_inf,
                use_swap=True,
                orig_requires_grad=orig_rg,
            )


def _preflight_time_factor_submodules(
    root: torch.nn.Module,
    state_dict,
    base_prefix: str,
    strict: bool,
    check_root: Optional[torch.nn.Module] = None,
) -> bool:
    """Validate _time_factor on root and every nested submodule (incl. aliases).

    Returns True if check_root (default: root) or any descendant carries
    user-registered load pre-hooks (e.g. key-migration hooks), in which case
    explicit mismatched/malformed metadata is still rejected early while
    pre-migration absence of a key is deferred until after user pre-hooks run.
    """
    has_user_hooks = _has_user_load_pre_hooks(
        check_root if check_root is not None else root
    )
    effective_strict = strict and not has_user_hooks
    for sub_name, sub_mod in root.named_modules(remove_duplicate=False):
        check_tf = getattr(sub_mod, "_check_time_factor_state_dict", None)
        if callable(check_tf):
            sub_prefix = f"{base_prefix}{sub_name}." if sub_name else base_prefix
            check_tf(state_dict, sub_prefix, strict=effective_strict)
    return has_user_hooks


def _ema_pre_load_state_dict(
    module: "EMA",
    state_dict,
    prefix: str,
    local_metadata,
    strict: bool,
    missing_keys,
    unexpected_keys,
    error_msgs,
) -> None:
    # Clear any stale pending state from an earlier aborted parent-mediated load.
    _cleanup_temp_obs_handles(module)
    if isinstance(local_metadata, dict) and "ema_param_names" in local_metadata:
        saved_names = local_metadata["ema_param_names"]
        if not isinstance(saved_names, list) or list(saved_names) != list(
            module._tracked_param_names
        ):
            raise ValueError(
                "EMA checkpoint tracked parameters "
                f"{saved_names!r} do not match current trainable parameters "
                f"{list(module._tracked_param_names)!r}."
            )
    if hasattr(module, "_pending_load_info"):
        delattr(module, "_pending_load_info")
    module._check_tracked_aliases()
    has_user_hooks = _preflight_time_factor_submodules(
        module.model, state_dict, f"{prefix}model.", strict=False, check_root=module
    )
    tracked = module._tracked_params()
    prev_requires_grad = [param.requires_grad for param in tracked]
    param_id_to_idx = {id(param): idx for idx, param in enumerate(tracked)}
    untracked_prev_requires_grad: Dict[str, bool] = {}
    alias_groups: Dict[int, List[str]] = {idx: [] for idx in range(len(tracked))}
    loaded_live: Set[int] = set()
    loaded_live_aliases: Dict[int, List[str]] = {}
    loaded_shadow: Set[int] = set()
    orig_entries: Dict[str, Any] = {}
    model_prefix = f"{prefix}model."

    for alias_name, param in module.model.named_parameters(remove_duplicate=False):
        idx = param_id_to_idx.get(id(param))
        if idx is None:
            untracked_prev_requires_grad[alias_name] = param.requires_grad
            continue
        alias_groups[idx].append(alias_name)
        live_key = f"{model_prefix}{alias_name}"
        if live_key in state_dict:
            src_val = state_dict[live_key]
            if isinstance(src_val, torch.Tensor) and _is_compatible_param_shape(
                src_val.shape, param.shape
            ):
                loaded_live.add(idx)
                loaded_live_aliases.setdefault(idx, []).append(alias_name)
                if not module.training and live_key not in orig_entries:
                    # Isolate incoming storage per key before PyTorch assigns/copies so
                    # activating eval shadows never mutates caller/source storage,
                    # stays compatible with swap_tensors, and never conflates views
                    # sharing a data_ptr (e.g. transpose or empty tensors).
                    orig_entries[live_key] = src_val
                    with torch.inference_mode(src_val.is_inference()), torch.no_grad():
                        cloned = src_val.detach().clone()
                    state_dict[live_key] = (
                        Parameter(cloned, requires_grad=src_val.requires_grad)
                        if isinstance(src_val, Parameter)
                        else cloned
                    )

    # If EMA- or child-level load pre-hooks can rename legacy keys during eval()
    # loading, isolate all incoming tensors under prefix so activating eval shadows
    # never mutates caller tensors under assign=True.
    if not module.training and has_user_hooks:
        for key, src_val in list(state_dict.items()):
            if (
                key.startswith(prefix)
                and key not in orig_entries
                and isinstance(src_val, torch.Tensor)
                and not src_val.is_meta
            ):
                orig_entries[key] = src_val
                with torch.inference_mode(src_val.is_inference()), torch.no_grad():
                    cloned = src_val.detach().clone()
                state_dict[key] = (
                    Parameter(cloned, requires_grad=src_val.requires_grad)
                    if isinstance(src_val, Parameter)
                    else cloned
                )

    for idx in range(len(tracked)):
        shadow_key = f"{prefix}shadow_params.{idx}"
        if shadow_key in state_dict:
            sh_val = state_dict[shadow_key]
            if isinstance(sh_val, torch.Tensor) and _is_compatible_param_shape(
                sh_val.shape, module.shadow_params[idx].shape
            ):
                loaded_shadow.add(idx)

    # When user pre-hooks exist, attach temporary end-of-chain observers on child
    # modules of module.model and on module.shadow_params to observe the exact
    # post-migration keys PyTorch loads (without replaying user hooks or relying
    # on version counters / missing_keys).
    orig_owners: Optional[List[Tuple[str, torch.nn.Module]]] = None
    if has_user_hooks:
        loaded_live = set()
        loaded_live_aliases = {}
        loaded_shadow = set()
        obs_handles, orig_owners = _attach_ema_load_observers(
            module, alias_groups, loaded_live, loaded_live_aliases, loaded_shadow
        )
        module._temp_obs_handles = obs_handles

    module._pending_load_info = (
        loaded_live,
        loaded_live_aliases,
        alias_groups,
        prev_requires_grad,
        untracked_prev_requires_grad,
        loaded_shadow,
        state_dict,
        orig_entries,
        orig_owners,
    )


def _ema_post_load_state_dict(module: "EMA", _incompatible_keys) -> None:
    _cleanup_temp_obs_handles(module)
    load_info = getattr(module, "_pending_load_info", None)
    if hasattr(module, "_pending_load_info"):
        delattr(module, "_pending_load_info")

    untracked_prev_requires_grad: Dict[str, bool] = {}
    swap_active = _is_swap_module_params_enabled()
    if load_info is not None:
        (
            loaded_live,
            loaded_live_aliases,
            alias_groups,
            prev_requires_grad,
            untracked_prev_requires_grad,
            loaded_shadow,
            state_dict,
            orig_entries,
            orig_owners,
        ) = load_info
        for key, orig_val in orig_entries.items():
            state_dict[key] = orig_val
        if orig_owners is not None:
            for alias_name, orig_parent in orig_owners:
                parts = alias_name.split(".")
                cur_parent: Optional[torch.nn.Module] = module.model
                for part in parts[:-1]:
                    cur_parent = (
                        cur_parent._modules.get(part)
                        if cur_parent is not None
                        else None
                    )
                if cur_parent is not orig_parent:
                    raise RuntimeError(
                        f"EMA load_state_dict does not support replacing child submodule "
                        f"owning tracked parameter {alias_name!r} inside a pre-hook."
                    )
        # Re-tie any parameters that were shared across distinct submodules
        # before load_state_dict(..., assign=True) replaced them separately,
        # and materialize ordinary autograd-capable Parameters if assign=True
        # ran inside torch.inference_mode().
        for idx in loaded_live:
            aliases = alias_groups.get(idx, [])
            canonical_name = module._tracked_param_names[idx]
            loaded_names = loaded_live_aliases.get(idx, [])
            winner_name = (
                canonical_name
                if canonical_name in loaded_names or not loaded_names
                else loaded_names[0]
            )
            winner_param = module.model.get_parameter(winner_name)
            if winner_param.is_inference():
                with torch.inference_mode(False), torch.no_grad():
                    ordinary_param = Parameter(
                        winner_param.detach().clone(),
                        requires_grad=prev_requires_grad[idx],
                    )
                winner_param = _swap_or_set_param(
                    module.model,
                    aliases or [canonical_name],
                    winner_param,
                    ordinary_param,
                    swap_active=swap_active,
                )
            elif len(aliases) > 1:
                for alias_name in aliases:
                    if module.model.get_parameter(alias_name) is not winner_param:
                        _set_submodule_param(module.model, alias_name, winner_param)
        for idx in loaded_shadow:
            shadow = module.shadow_params[idx]
            if shadow.is_inference():
                with torch.inference_mode(False), torch.no_grad():
                    ordinary_shadow = Parameter(
                        shadow.detach().clone(), requires_grad=False
                    )
                swap_fn = getattr(torch.utils, "swap_tensors", None)
                if swap_active and callable(swap_fn):
                    swap_fn(shadow, ordinary_shadow)
                else:
                    module.shadow_params[idx] = ordinary_shadow
        # Materialize any remaining inference Parameters (e.g. untracked frozen
        # params) and buffers (e.g. BatchNorm running stats) on module.model so
        # subsequent training forward/backward works outside inference_mode.
        converted_untracked: Dict[int, Parameter] = {}
        for alias_name, param in list(
            module.model.named_parameters(remove_duplicate=False)
        ):
            if param.is_inference():
                pid = id(param)
                ordinary_p = converted_untracked.get(pid)
                if ordinary_p is None:
                    req_grad = untracked_prev_requires_grad.get(
                        alias_name, param.requires_grad
                    )
                    with torch.inference_mode(False), torch.no_grad():
                        fresh_p = Parameter(
                            param.detach().clone(), requires_grad=req_grad
                        )
                    ordinary_p = _swap_or_set_param(
                        module.model,
                        [alias_name],
                        param,
                        fresh_p,
                        swap_active=swap_active,
                    )
                    converted_untracked[pid] = ordinary_p
                elif module.model.get_parameter(alias_name) is not ordinary_p:
                    _set_submodule_param(module.model, alias_name, ordinary_p)
        converted_buffers: Dict[int, torch.Tensor] = {}
        for buf_name, buf in list(module.model.named_buffers(remove_duplicate=False)):
            if buf is not None and buf.is_inference():
                bid = id(buf)
                ordinary_b = converted_buffers.get(bid)
                if ordinary_b is None:
                    with torch.inference_mode(False), torch.no_grad():
                        ordinary_b = buf.detach().clone()
                    converted_buffers[bid] = ordinary_b
                _set_submodule_buffer(module.model, buf_name, ordinary_b)
        if module.num_updates.is_inference():
            with torch.inference_mode(False), torch.no_grad():
                module.num_updates = module.num_updates.detach().clone()
        # Isolate any shadow parameter that shares underlying storage with a
        # live model parameter, model buffer, num_updates, or another shadow
        # parameter (e.g. overlapping views installed by load_state_dict(assign=True))
        # so update_ema() never mutates live parameters or buffers in place.
        live_storage_keys: Set[Tuple[torch.device, int]] = set()
        for live_t in (
            *module.model.parameters(),
            *module.model.buffers(),
            module.num_updates,
        ):
            if (
                live_t is not None
                and live_t.layout == torch.strided
                and live_t.numel() > 0
                and not live_t.is_meta
            ):
                live_storage_keys.add(
                    (live_t.device, live_t.untyped_storage().data_ptr())
                )
        seen_shadow_storages: Set[Tuple[torch.device, int]] = set()
        swap_fn = getattr(torch.utils, "swap_tensors", None)
        for idx in range(len(module.shadow_params)):
            sh = module.shadow_params[idx]
            if sh.layout == torch.strided and sh.numel() > 0 and not sh.is_meta:
                skey = (sh.device, sh.untyped_storage().data_ptr())
                if (
                    skey in live_storage_keys
                    or skey in seen_shadow_storages
                    or _has_internal_overlap(sh)
                ):
                    with torch.inference_mode(False), torch.no_grad():
                        detached_sh = Parameter(
                            sh.detach().clone(), requires_grad=False
                        )
                    if swap_active and callable(swap_fn):
                        swap_fn(sh, detached_sh)
                        sh = module.shadow_params[idx]
                    else:
                        module.shadow_params[idx] = detached_sh
                        sh = detached_sh
                    skey = (sh.device, sh.untyped_storage().data_ptr())
                seen_shadow_storages.add(skey)
    else:
        tracked_len = len(module._tracked_param_names)
        loaded_live = set(range(tracked_len))
        loaded_shadow = set(range(tracked_len))

    if module.training:
        module.backup_params = []
        return

    tracked = module._tracked_params()
    if len(module.backup_params) != len(tracked):
        with torch.inference_mode(False), torch.no_grad():
            module.backup_params = [param.detach().clone() for param in tracked]
    else:
        with torch.inference_mode(False), torch.no_grad():
            for idx in loaded_live:
                module.backup_params[idx] = tracked[idx].detach().clone()

    for idx in loaded_live | loaded_shadow:
        param = tracked[idx]
        shadow = module.shadow_params[idx]
        with torch.inference_mode(param.is_inference()), torch.no_grad():
            shadow_val = (
                shadow.detach().clone()
                if (shadow.is_inference() and not param.is_inference())
                else shadow
            )
            param.copy_(shadow_val)


class EMA(Module):
    """Exponential moving average wrapper for model parameters.

    Note: While in ``eval()`` mode, ``state_dict()`` serializes detached clones
    of the backed-up live training weights under ``model.*`` (even when
    ``keep_vars=True``) so eval-mode checkpoints match train-mode checkpoints.
    """

    num_updates: torch.Tensor
    _temp_obs_handles: Any
    _pending_load_info: Any

    def __init__(self, model: Module, decay: float = 0.999):
        super().__init__()
        self.model = model
        self.decay = decay

        # Bind shadows and backups to stable parameter names captured at init so
        # toggling requires_grad cannot misalign restore order and
        # load_state_dict(..., assign=True) resolves replaced Parameter objects.
        self._tracked_param_names: List[str] = [
            name for name, p in model.named_parameters() if p.requires_grad
        ]
        # Record tied/shared parameter alias groups captured at init so _apply
        # (e.g. meta -> to_empty) preserves parameter tying instead of leaving
        # one shadow for two newly distinct Parameter objects.
        tracked_id_to_aliases: Dict[int, List[str]] = {
            id(p): [] for p in self._tracked_params()
        }
        for alias_name, param in model.named_parameters(remove_duplicate=False):
            group = tracked_id_to_aliases.get(id(param))
            if group is not None:
                group.append(alias_name)
        self._tracked_alias_groups: Tuple[Tuple[str, ...], ...] = tuple(
            tuple(group) for group in tracked_id_to_aliases.values() if len(group) > 1
        )
        with torch.inference_mode(False), torch.no_grad():
            tracked_init = self._tracked_params()
            # Place num_updates on the tracked parameters' device when all
            # parameters share a single device so EMA(model.cuda()).update_ema()
            # needs no host-to-device copy or sync even without calling ema.cuda().
            if tracked_init and all(
                p.device == tracked_init[0].device for p in tracked_init
            ):
                counter_device = tracked_init[0].device
            else:
                counter_device = torch.device("cpu")
            # Put this in a buffer so that it gets included in the state dict.
            self.register_buffer("num_updates", torch.tensor(0, device=counter_device))
            self.shadow_params: ParameterList = ParameterList(
                [
                    Parameter(p.detach().clone(), requires_grad=False)
                    for p in tracked_init
                ]
            )
        self.backup_params: List[torch.Tensor] = []
        self._register_state_dict_hook(_ema_state_dict_hook)
        self._register_load_state_dict_pre_hook(
            _ema_pre_load_state_dict, with_module=True
        )
        self.register_load_state_dict_post_hook(_ema_post_load_state_dict)

    def _retie_tracked_aliases(self) -> None:
        for group in self._tracked_alias_groups:
            canonical = self.model.get_parameter(group[0])
            for alias_name in group[1:]:
                if self.model.get_parameter(alias_name) is not canonical:
                    _set_submodule_param(self.model, alias_name, canonical)

    def _check_tracked_aliases(self) -> None:
        for group in self._tracked_alias_groups:
            canonical = self.model.get_parameter(group[0])
            for alias_name in group[1:]:
                if self.model.get_parameter(alias_name) is not canonical:
                    raise RuntimeError(
                        f"Tracked EMA parameter alias {alias_name!r} was split from "
                        f"{group[0]!r} (for example by calling model.to_empty(...) "
                        "directly instead of ema.to_empty(...)). Re-tie parameters "
                        "or convert through EMA so shadow parameters stay aligned."
                    )

    def _apply(self, fn, recurse: bool = True):
        out = super()._apply(fn, recurse=recurse)
        if recurse:
            self._retie_tracked_aliases()
        if self.backup_params:
            with torch.inference_mode(False), torch.no_grad():
                self.backup_params = [
                    fn(b).detach().clone() for b in self.backup_params
                ]
        return out

    def _tracked_params(self) -> List[Parameter]:
        return [self.model.get_parameter(name) for name in self._tracked_param_names]

    def train(self, mode: bool = True) -> "EMA":
        if self.training == mode:
            return super().train(mode)

        self._check_tracked_aliases()
        if not mode:
            logger.info(
                "EMA: Switching from train to eval, backing up parameters and copying EMA params"
            )
            self.backup()
            self.copy_to_model()
        else:
            logger.info("EMA: Switching from eval to train, restoring saved parameters")
            self.restore_to_model()

        return super().train(mode)

    def update_ema(self) -> None:
        tracked = self._tracked_params()
        pairs = list(zip(self.shadow_params, tracked, strict=True))
        for shadow, param in pairs:
            if shadow.shape != param.shape:
                raise ValueError(
                    f"EMA shadow shape {tuple(shadow.shape)} does not match its "
                    f"parameter shape {tuple(param.shape)}; re-create the EMA after "
                    "changing the model."
                )
        with torch.inference_mode(self.num_updates.is_inference()), torch.no_grad():
            self.num_updates += 1
        # Compute lerp weight without GPU-CPU syncs:
        # - when num_updates lives on CPU (CPU-only or multi-device model), read
        #   it on host as a Python float so CUDA groups need no host-to-device copy;
        # - when num_updates lives on an accelerator (single-device CUDA/MPS model),
        #   compute weight_t directly on device from the authoritative buffer.
        decay_host: Optional[float] = None
        weight_host: Optional[float] = None
        decay_t: Optional[torch.Tensor] = None
        weight_t: Optional[torch.Tensor] = None
        if self.num_updates.device.type == "cpu":
            n_host = int(self.num_updates.item())
            decay_host = min(self.decay, (1 + n_host) / (10 + n_host))
            weight_host = 1.0 - decay_host
        else:
            calc_dtype = (
                torch.float32
                if self.num_updates.device.type == "mps"
                else torch.float64
            )
            with torch.inference_mode(False), torch.no_grad():
                num_updates_f = self.num_updates.detach().to(dtype=calc_dtype).clone()
                decay_t = torch.clamp(
                    (1.0 + num_updates_f) / (10.0 + num_updates_f), max=self.decay
                )
                weight_t = 1.0 - decay_t

        # Verify no two strided tensors share underlying storage (e.g. overlapping
        # views installed by load_state_dict(assign=True)) before using in-place
        # multi-tensor foreach ops.
        storage_counts: Dict[Tuple[torch.device, int], int] = {}
        has_shared_storage = False
        for shadow, param in pairs:
            for t in (shadow, param):
                if t.layout == torch.strided and t.numel() > 0:
                    key_s = (t.device, t.untyped_storage().data_ptr())
                    cnt = storage_counts.get(key_s, 0) + 1
                    storage_counts[key_s] = cnt
                    if cnt > 1:
                        has_shared_storage = True
                        break
            if has_shared_storage:
                break

        if not has_shared_storage:
            foreach_groups: Dict[
                Tuple[torch.device, torch.dtype],
                Tuple[List[torch.Tensor], List[torch.Tensor]],
            ] = {}
            fallback_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for shadow, param in pairs:
                if (
                    shadow.layout == torch.strided
                    and param.layout == torch.strided
                    and not shadow.is_inference()
                    and not param.is_inference()
                    and shadow.device == param.device
                    and shadow.device.type in ("cpu", "cuda")
                    and shadow.dtype == param.dtype
                    and shadow.shape == param.shape
                    and not _has_internal_overlap(shadow)
                    and shadow.dtype.is_floating_point
                ):
                    key = (shadow.device, shadow.dtype)
                    pair = foreach_groups.get(key)
                    if pair is None:
                        foreach_groups[key] = ([shadow], [param])
                    else:
                        pair[0].append(shadow)
                        pair[1].append(param)
                else:
                    fallback_pairs.append((shadow, param))

            if foreach_groups:
                max_chunk_bytes = 64 * 1024 * 1024
                with torch.inference_mode(False), torch.no_grad():
                    for (dev, dt), (shadows_grp, params_grp) in foreach_groups.items():
                        is_low_prec = dt in (torch.float16, torch.bfloat16)
                        work_dt = torch.float32 if is_low_prec else dt
                        small_decay = self.decay < 0.5
                        d_grp: Optional[Union[float, torch.Tensor]] = None
                        w_grp: Union[float, torch.Tensor]
                        if weight_host is not None:
                            if small_decay:
                                if decay_host is None:
                                    raise RuntimeError("decay_host must be set.")
                                d_grp = decay_host
                            w_grp = weight_host
                        else:
                            if weight_t is None:
                                raise RuntimeError("weight_t must be set.")
                            if small_decay:
                                if decay_t is None:
                                    raise RuntimeError("decay_t must be set.")
                                d_grp = decay_t.to(device=dev, dtype=work_dt)
                            w_grp = weight_t.to(device=dev, dtype=work_dt)
                        # Budget temporary buffers at max(64 MiB, largest single
                        # tensor's working scratch): diffs only on the default
                        # fp32/fp64 path (shadows are halved in place), 3 working
                        # copies on the small-decay path, 12 B/elem for fp16/bf16.
                        bytes_per_elem = (
                            12
                            if is_low_prec
                            else (3 if small_decay else 1)
                            * shadows_grp[0].element_size()
                        )

                        def _flush_chunk(
                            sc: List[torch.Tensor],
                            pc: List[torch.Tensor],
                            _low: bool = is_low_prec,
                            _zero_decay: bool = (self.decay == 0.0),
                            _small_decay: bool = small_decay,
                            _d: Optional[Union[float, torch.Tensor]] = d_grp,
                            _w: Union[float, torch.Tensor] = w_grp,
                        ) -> None:
                            if _zero_decay:
                                # With decay == 0.0, shadow = 0 * s + 1 * p = p
                                # exactly without finite-precision cancellation.
                                if hasattr(torch, "_foreach_copy_"):
                                    torch._foreach_copy_(sc, pc)
                                else:
                                    for dst, src in zip(sc, pc, strict=True):
                                        dst.copy_(src)
                                return
                            if not _low and not _small_decay:
                                # Default fp32/fp64 path: halve the shadows in place
                                # (no copies). 0.5 * p is exact for normal p, so the
                                # alpha=0.5 subtraction rounds once, like (s - p) / 2.
                                # Always restore scale by 2.0 in finally so mid-update
                                # OOM or interrupts never leave shadow_params halved.
                                torch._foreach_mul_(sc, 0.5)
                                try:
                                    diffs = torch._foreach_sub(sc, pc, alpha=0.5)
                                    torch._foreach_mul_(diffs, _w)
                                    torch._foreach_sub_(sc, diffs)
                                    del diffs
                                finally:
                                    torch._foreach_mul_(sc, 2.0)
                                return
                            # Evaluate on halved operands and double back: scaling
                            # by 0.5 / 2 is exact for normal values (bitwise equal
                            # to reference), while (s - p)/2 cannot overflow for
                            # finite s, p. Pure fused foreach ops on every device,
                            # zero host syncs.
                            if _low:
                                half_s = [t.float() for t in sc]
                                half_p = [t.float() for t in pc]
                                torch._foreach_mul_(half_s, 0.5)
                                torch._foreach_mul_(half_p, 0.5)
                            else:
                                half_s = list(torch._foreach_mul(sc, 0.5))
                                half_p = list(torch._foreach_mul(pc, 0.5))
                            diffs = torch._foreach_sub(half_s, half_p)
                            if _small_decay:
                                # When self.decay < 0.5, anchor at half_p and step
                                # by decay * (half_s - half_p) so 1 - decay never
                                # rounds to 1 (avoiding -inf doubling overflow at
                                # +-fmax and cancellation on tiny positive decay).
                                if _d is None:
                                    raise RuntimeError("_d must be set.")
                                del half_s
                                torch._foreach_mul_(diffs, _d)
                                torch._foreach_add_(half_p, diffs)
                                torch._foreach_mul_(half_p, 2.0)
                                out_list = half_p
                            else:
                                del half_p
                                torch._foreach_mul_(diffs, _w)
                                torch._foreach_sub_(half_s, diffs)
                                torch._foreach_mul_(half_s, 2.0)
                                out_list = half_s
                            if hasattr(torch, "_foreach_copy_"):
                                torch._foreach_copy_(sc, out_list)
                            else:
                                for dst, src in zip(sc, out_list, strict=True):
                                    dst.copy_(src)
                            del out_list, diffs

                        s_chunk: List[torch.Tensor] = []
                        p_chunk: List[torch.Tensor] = []
                        chunk_bytes = 0
                        for sh, pr in zip(shadows_grp, params_grp, strict=True):
                            nbytes = sh.numel() * bytes_per_elem
                            if s_chunk and chunk_bytes + nbytes > max_chunk_bytes:
                                _flush_chunk(s_chunk, p_chunk)
                                s_chunk, p_chunk, chunk_bytes = [], [], 0
                            s_chunk.append(sh)
                            p_chunk.append(pr)
                            chunk_bytes += nbytes
                        if s_chunk:
                            _flush_chunk(s_chunk, p_chunk)
        else:
            fallback_pairs = [(sh, pr) for sh, pr in pairs]

        for fb_shadow, fb_param in fallback_pairs:
            with torch.inference_mode(fb_shadow.is_inference()), torch.no_grad():
                param_val: torch.Tensor = (
                    fb_param.detach().clone()
                    if (fb_param.is_inference() and not fb_shadow.is_inference())
                    else fb_param
                )
                shadow = fb_shadow
                if self.decay == 0.0:
                    shadow.copy_(param_val.to(device=shadow.device, dtype=shadow.dtype))
                elif shadow.dtype in (torch.float16, torch.bfloat16):
                    d_local: Union[float, torch.Tensor]
                    w_local: Union[float, torch.Tensor]
                    if weight_host is not None:
                        if decay_host is None:
                            raise RuntimeError("decay_host must be set.")
                        d_local = decay_host
                        w_local = weight_host
                    else:
                        if decay_t is None or weight_t is None:
                            raise RuntimeError("decay_t and weight_t must be set.")
                        d_local = decay_t.to(device=shadow.device, dtype=torch.float32)
                        w_local = weight_t.to(device=shadow.device, dtype=torch.float32)
                    s_f = shadow.float()
                    p_f = param_val.to(device=shadow.device, dtype=torch.float32)
                    diff_f = w_local * (s_f - p_f)
                    cand_f = s_f - diff_f
                    overflow_m = (
                        (~torch.isfinite(diff_f))
                        & torch.isfinite(s_f)
                        & torch.isfinite(p_f)
                    )
                    shadow.copy_(
                        torch.where(overflow_m, s_f * d_local + p_f * w_local, cand_f)
                    )
                else:
                    if weight_host is not None:
                        if decay_host is None:
                            raise RuntimeError("decay_host must be set.")
                        d_local = decay_host
                        w_local = weight_host
                    else:
                        if decay_t is None or weight_t is None:
                            raise RuntimeError("decay_t and weight_t must be set.")
                        d_local = decay_t.to(device=shadow.device, dtype=shadow.dtype)
                        w_local = weight_t.to(device=shadow.device, dtype=shadow.dtype)
                    p_dev = param_val.to(device=shadow.device, dtype=shadow.dtype)
                    if shadow.layout == torch.strided and p_dev.layout == torch.strided:
                        diff = w_local * (shadow - p_dev)
                        cand = shadow - diff
                        overflow_m = (
                            (~torch.isfinite(diff))
                            & torch.isfinite(shadow)
                            & torch.isfinite(p_dev)
                        )
                        shadow.copy_(
                            torch.where(
                                overflow_m, shadow * d_local + p_dev * w_local, cand
                            )
                        )
                    else:
                        shadow.sub_(w_local * (shadow - p_dev))

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.model(*args, **kwargs)

    def copy_to_model(self) -> None:
        for shadow, param in zip(
            self.shadow_params, self._tracked_params(), strict=True
        ):
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                param.copy_(shadow)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        try:
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
        except BaseException:
            _cleanup_temp_obs_handles(self)
            if hasattr(self, "_pending_load_info"):
                delattr(self, "_pending_load_info")
            raise
        # Arm _ScopedModules ONLY after all root pre-hooks finish so a root
        # pre-hook calling list(module.named_children()) never disarms child
        # observers prematurely before PyTorch starts child recursion.
        if getattr(self, "_temp_obs_handles", None) is not None and not isinstance(
            self._modules, _ScopedModules
        ):
            orig_modules = self._modules
            self._modules = _ScopedModules(
                orig_modules, self, lambda: _cleanup_temp_obs_handles(self)
            )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        has_user_hooks = _preflight_time_factor_submodules(
            self.model, state_dict, "model.", strict=strict, check_root=self
        )
        # For direct EMA.load_state_dict calls when user migration pre-hooks exist
        # on self or its descendants, snapshot EMA + model bindings and tensor
        # values so any post-migration failure rolls back cleanly under assign=False,
        # assign=True, and swap_module_params_on_conversion(True) without registering
        # dynamic hooks. (Parent containers like nn.Sequential(ema).load_state_dict
        # bypass EMA.load_state_dict via PyTorch's child recursion, so atomic
        # rollback for post-migration hook exceptions is scoped to direct loads.)
        swap_active = bool(assign and _is_swap_module_params_enabled())
        rollback_state = _snapshot_ema_state(self) if has_user_hooks else None
        sd_rollback_state = (
            _snapshot_state_dict_cpu(state_dict)
            if (has_user_hooks and swap_active)
            else None
        )
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except BaseException:
            load_info = getattr(self, "_pending_load_info", None)
            if load_info is not None:
                orig_sd, orig_entries = load_info[6], load_info[7]
                for key, orig_val in orig_entries.items():
                    orig_sd[key] = orig_val
            if rollback_state is not None:
                _restore_ema_state(
                    self,
                    rollback_state,
                    use_swap=swap_active,
                    sd_snapshot=sd_rollback_state,
                )
            raise
        finally:
            _cleanup_temp_obs_handles(self)
            if hasattr(self, "_pending_load_info"):
                delattr(self, "_pending_load_info")

    def backup(self) -> None:
        if not self.training:
            raise RuntimeError(
                "Backup can only be created in train mode to avoid backing-up ema weights."
            )
        tracked = self._tracked_params()
        with torch.inference_mode(False), torch.no_grad():
            if len(self.backup_params) == len(tracked) and all(
                not b.is_inference()
                and b.shape == p.shape
                and b.device == p.device
                and b.dtype == p.dtype
                for p, b in zip(tracked, self.backup_params, strict=True)
            ):
                for param, backup in zip(tracked, self.backup_params, strict=True):
                    backup.copy_(param)
            else:
                self.backup_params = [param.detach().clone() for param in tracked]

    def restore_to_model(self) -> None:
        if not self.backup_params:
            return
        for param, backup in zip(
            self._tracked_params(), self.backup_params, strict=True
        ):
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                param.copy_(backup)
