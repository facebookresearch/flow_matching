# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import logging
from typing import Dict, List, Set

import torch
from torch.nn import Module, Parameter, ParameterList

logger = logging.getLogger(__name__)


def _replace_submodule_parameter(
    root: Module, dotted_name: str, new_param: Parameter
) -> None:
    parent_path, _, attr_name = dotted_name.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, attr_name, new_param)


def _ema_state_dict_hook(
    module: "EMA", destination, prefix: str, local_metadata
) -> None:
    if not module.training and len(module.backup_params) == len(
        module._tracked_param_names
    ):
        # In eval mode, live parameters hold active shadows while true live
        # training weights sit in backup_params; serialize live weights under
        # model.* so eval-mode checkpoints match train-mode checkpoints.
        for name, backup in zip(module._tracked_param_names, module.backup_params):
            key = f"{prefix}model.{name}"
            if key in destination:
                destination[key] = backup.detach().clone()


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
    loaded_live: Set[int] = set()
    loaded_shadow: Set[int] = set()
    loaded_live_ptrs: Dict[int, int] = {}
    tracked = module._tracked_params()
    for idx, (name, param) in enumerate(zip(module._tracked_param_names, tracked)):
        live_key = f"{prefix}model.{name}"
        if live_key in state_dict:
            src_val = state_dict[live_key]
            if isinstance(src_val, torch.Tensor) and src_val.shape == param.shape:
                loaded_live.add(idx)
                loaded_live_ptrs[idx] = src_val.data_ptr()
        shadow_key = f"{prefix}shadow_params.{idx}"
        if shadow_key in state_dict:
            sh_val = state_dict[shadow_key]
            if (
                isinstance(sh_val, torch.Tensor)
                and sh_val.shape == module.shadow_params[idx].shape
            ):
                loaded_shadow.add(idx)
    module._pending_load_info = (loaded_live, loaded_shadow, loaded_live_ptrs)


def _ema_post_load_state_dict(module: "EMA", _incompatible_keys) -> None:
    load_info = getattr(module, "_pending_load_info", None)
    if hasattr(module, "_pending_load_info"):
        delattr(module, "_pending_load_info")

    if module.training:
        module.backup_params = []
        return

    tracked = module._tracked_params()
    if load_info is None:
        loaded_live = set(range(len(tracked)))
        loaded_shadow = set(range(len(tracked)))
        loaded_live_ptrs: Dict[int, int] = {}
    else:
        loaded_live, loaded_shadow, loaded_live_ptrs = load_info

    # Ensure backup_params is initialized for every slot without clobbering
    # existing backups for parameters that were omitted in a partial load.
    if len(module.backup_params) != len(tracked):
        with torch.inference_mode(False), torch.no_grad():
            module.backup_params = [param.detach().clone() for param in tracked]
    else:
        with torch.inference_mode(False), torch.no_grad():
            for idx in loaded_live:
                module.backup_params[idx] = tracked[idx].detach().clone()

    # Activate shadow weights only on slots affected by this load. If assign=True
    # aliased externally owned storage, replace the parameter with a fresh clone
    # before writing shadow weights so the caller's source tensor is never mutated.
    affected = loaded_live | loaded_shadow
    for idx in affected:
        param = tracked[idx]
        shadow = module.shadow_params[idx]
        if idx in loaded_live_ptrs and param.data_ptr() == loaded_live_ptrs[idx]:
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                shadow_val = (
                    shadow.detach().clone()
                    if (shadow.is_inference() and not param.is_inference())
                    else shadow.detach()
                )
                new_param = Parameter(
                    shadow_val.to(device=param.device, dtype=param.dtype).clone(),
                    requires_grad=param.requires_grad,
                )
            _replace_submodule_parameter(
                module.model, module._tracked_param_names[idx], new_param
            )
        else:
            with torch.inference_mode(param.is_inference()), torch.no_grad():
                param.copy_(shadow)


class EMA(Module):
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
        with torch.inference_mode(False), torch.no_grad():
            # Put this in a buffer so that it gets included in the state dict.
            self.register_buffer("num_updates", torch.tensor(0))
            self.shadow_params: ParameterList = ParameterList(
                [
                    Parameter(p.detach().clone(), requires_grad=False)
                    for p in self._tracked_params()
                ]
            )
        self.backup_params: List[torch.Tensor] = []
        self._register_state_dict_hook(_ema_state_dict_hook)
        self._register_load_state_dict_pre_hook(
            _ema_pre_load_state_dict, with_module=True
        )
        self.register_load_state_dict_post_hook(_ema_post_load_state_dict)

    def _tracked_params(self) -> List[Parameter]:
        return [self.model.get_parameter(name) for name in self._tracked_param_names]

    def train(self, mode: bool = True) -> "EMA":
        if self.training == mode:
            return super().train(mode)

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
        with torch.inference_mode(self.num_updates.is_inference()), torch.no_grad():
            self.num_updates += 1
        num_updates = self.num_updates.item()
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        for shadow, param in zip(self.shadow_params, self._tracked_params()):
            with torch.inference_mode(shadow.is_inference()), torch.no_grad():
                param_val = (
                    param.detach().clone()
                    if (param.is_inference() and not shadow.is_inference())
                    else param
                )
                shadow.sub_((1 - decay) * (shadow - param_val))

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
