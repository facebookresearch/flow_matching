# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import logging
from typing import List

import torch
from torch.nn import Module, Parameter, ParameterList

logger = logging.getLogger(__name__)


def _ema_post_load_state_dict(module: "EMA", _incompatible_keys) -> None:
    if not module.training:
        # Loaded model weights represent incoming live parameters; refresh backups
        # from them and keep loaded EMA shadow weights active during eval().
        with torch.inference_mode(False), torch.no_grad():
            module.backup_params = [
                param.detach().clone() for param in module._tracked_params()
            ]
        module.copy_to_model()
    else:
        module.backup_params = []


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
