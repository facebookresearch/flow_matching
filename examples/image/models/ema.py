# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from torch.nn import Module, Parameter, ParameterList

logger = logging.getLogger(__name__)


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
    if not module.training and len(module.backup_params) == len(
        module._tracked_param_names
    ):
        # In eval mode, live parameters hold active shadows while true live
        # training weights sit in backup_params; serialize one shared ordinary
        # live backup tensor under every alias (including tied/shared parameters).
        param_id_to_clone: Dict[int, torch.Tensor] = {}
        with torch.inference_mode(False), torch.no_grad():
            for param, backup in zip(module._tracked_params(), module.backup_params):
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
    module._invalidate_caches()
    module._check_tracked_aliases()
    tracked = module._tracked_params()
    prev_requires_grad = [param.requires_grad for param in tracked]
    param_id_to_idx = {id(param): idx for idx, param in enumerate(tracked)}
    untracked_prev_requires_grad: Dict[str, bool] = {}
    alias_groups: Dict[int, List[str]] = {idx: [] for idx in range(len(tracked))}
    loaded_live: Set[int] = set()
    loaded_live_aliases: Dict[int, List[str]] = {}
    loaded_shadow: Set[int] = set()
    orig_entries: Dict[str, Any] = {}

    for alias_name, param in module.model.named_parameters(remove_duplicate=False):
        idx = param_id_to_idx.get(id(param))
        if idx is None:
            untracked_prev_requires_grad[alias_name] = param.requires_grad
            continue
        alias_groups[idx].append(alias_name)
        live_key = f"{prefix}model.{alias_name}"
        if live_key in state_dict:
            src_val = state_dict[live_key]
            if isinstance(src_val, torch.Tensor) and src_val.shape == param.shape:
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

    for idx in range(len(tracked)):
        shadow_key = f"{prefix}shadow_params.{idx}"
        if shadow_key in state_dict:
            sh_val = state_dict[shadow_key]
            if (
                isinstance(sh_val, torch.Tensor)
                and sh_val.shape == module.shadow_params[idx].shape
            ):
                loaded_shadow.add(idx)

    module._pending_load_info = (
        loaded_live,
        loaded_live_aliases,
        alias_groups,
        prev_requires_grad,
        untracked_prev_requires_grad,
        loaded_shadow,
        state_dict,
        orig_entries,
    )


def _ema_post_load_state_dict(module: "EMA", _incompatible_keys) -> None:
    load_info = getattr(module, "_pending_load_info", None)
    if hasattr(module, "_pending_load_info"):
        delattr(module, "_pending_load_info")

    untracked_prev_requires_grad: Dict[str, bool] = {}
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
        ) = load_info
        for key, orig_val in orig_entries.items():
            state_dict[key] = orig_val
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
                    winner_param = Parameter(
                        winner_param.detach().clone(),
                        requires_grad=prev_requires_grad[idx],
                    )
                for alias_name in aliases or [canonical_name]:
                    _set_submodule_param(module.model, alias_name, winner_param)
            elif len(aliases) > 1:
                for alias_name in aliases:
                    if module.model.get_parameter(alias_name) is not winner_param:
                        _set_submodule_param(module.model, alias_name, winner_param)
        for idx in loaded_shadow:
            shadow = module.shadow_params[idx]
            if shadow.is_inference():
                with torch.inference_mode(False), torch.no_grad():
                    module.shadow_params[idx] = Parameter(
                        shadow.detach().clone(), requires_grad=False
                    )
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
                        ordinary_p = Parameter(
                            param.detach().clone(), requires_grad=req_grad
                        )
                    converted_untracked[pid] = ordinary_p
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
    else:
        tracked_len = len(module._tracked_param_names)
        loaded_live = set(range(tracked_len))
        loaded_shadow = set(range(tracked_len))

    if module.training:
        module.backup_params = []
        module._invalidate_caches()
        return

    module._invalidate_caches()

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
            # Put this in a buffer so that it gets included in the state dict.
            self.register_buffer("num_updates", torch.tensor(0))
            self.shadow_params: ParameterList = ParameterList(
                [
                    Parameter(p.detach().clone(), requires_grad=False)
                    for p in self._tracked_params()
                ]
            )
        self._num_updates_host: Optional[int] = 0
        self._num_updates_tensor: Optional[torch.Tensor] = self.num_updates
        self._num_updates_version: Optional[int] = int(self.num_updates._version)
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

    def _invalidate_caches(self) -> None:
        self._num_updates_host = None
        self._num_updates_tensor = None
        self._num_updates_version = None

    def _apply(self, fn, recurse: bool = True):
        self._invalidate_caches()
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
        num_updates_is_inf = self.num_updates.is_inference()
        with torch.inference_mode(num_updates_is_inf), torch.no_grad():
            if (
                not num_updates_is_inf
                and self._num_updates_host is not None
                and self._num_updates_tensor is self.num_updates
                and self._num_updates_version == int(self.num_updates._version)
            ):
                self.num_updates += 1
                self._num_updates_host += 1
                self._num_updates_version = int(self.num_updates._version)
                num_updates = self._num_updates_host
            else:
                self.num_updates += 1
                num_updates = int(self.num_updates.item())
                if not num_updates_is_inf:
                    self._num_updates_host = num_updates
                    self._num_updates_tensor = self.num_updates
                    self._num_updates_version = int(self.num_updates._version)
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        weight = 1.0 - decay

        # Group homogeneous non-inference (shadow, param) pairs by (device, dtype)
        # so multi-tensor torch._foreach_lerp_ updates all parameters in O(1)
        # fused kernels with zero temporary allocations; fall back per-tensor for
        # inference-mode, mixed-device, or mixed-dtype pairs.
        foreach_groups: Dict[
            Tuple[torch.device, torch.dtype],
            Tuple[List[torch.Tensor], List[torch.Tensor]],
        ] = {}
        fallback_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for shadow, param in zip(self.shadow_params, self._tracked_params()):
            if (
                not shadow.is_inference()
                and not param.is_inference()
                and shadow.device == param.device
                and shadow.device.type in ("cpu", "cuda")
                and shadow.dtype == param.dtype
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
            with torch.inference_mode(False), torch.no_grad():
                for shadows_grp, params_grp in foreach_groups.values():
                    torch._foreach_lerp_(shadows_grp, params_grp, weight)

        for shadow, param in fallback_pairs:
            with torch.inference_mode(shadow.is_inference()), torch.no_grad():
                param_val = (
                    param.detach().clone()
                    if (param.is_inference() and not shadow.is_inference())
                    else param
                )
                shadow.sub_(weight * (shadow - param_val))

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.model(*args, **kwargs)

    def copy_to_model(self) -> None:
        for shadow, param in zip(self.shadow_params, self._tracked_params()):
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                param.copy_(shadow)

    def backup(self) -> None:
        assert (
            self.training
        ), "Backup can only be created in train mode to avoid backing-up ema weights."
        tracked = self._tracked_params()
        with torch.inference_mode(False), torch.no_grad():
            if len(self.backup_params) == len(tracked) and all(
                not b.is_inference()
                and b.shape == p.shape
                and b.device == p.device
                and b.dtype == p.dtype
                for p, b in zip(tracked, self.backup_params)
            ):
                for param, backup in zip(tracked, self.backup_params):
                    backup.copy_(param)
            else:
                self.backup_params = [param.detach().clone() for param in tracked]

    def restore_to_model(self) -> None:
        if not self.backup_params:
            return
        for param, backup in zip(self._tracked_params(), self.backup_params):
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                param.copy_(backup)
