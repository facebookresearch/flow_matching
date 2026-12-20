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


class EMA(Module):
    def __init__(self, model: Module, decay: float = 0.999):
        super().__init__()
        self.model = model
        self.decay = decay

        # Bind shadows and backups to fixed parameter references captured at init
        # so toggling requires_grad later cannot misalign restore/update order.
        self._tracked_params: List[Parameter] = [
            p for p in model.parameters() if p.requires_grad
        ]
        with torch.inference_mode(False), torch.no_grad():
            # Put this in a buffer so that it gets included in the state dict.
            self.register_buffer("num_updates", torch.tensor(0))
            self.shadow_params: ParameterList = ParameterList(
                [
                    Parameter(p.detach().clone(), requires_grad=False)
                    for p in self._tracked_params
                ]
            )
        self.backup_params: List[torch.Tensor] = []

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
        with torch.inference_mode(False), torch.no_grad():
            self.num_updates += 1
            num_updates = self.num_updates.item()
            decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
            for shadow, param in zip(self.shadow_params, self._tracked_params):
                shadow.sub_((1 - decay) * (shadow - param))

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.model(*args, **kwargs)

    def copy_to_model(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            for shadow, param in zip(self.shadow_params, self._tracked_params):
                param.copy_(shadow)

    def backup(self) -> None:
        assert (
            self.training
        ), "Backup can only be created in train mode to avoid backing-up ema weights."
        with torch.inference_mode(False), torch.no_grad():
            if len(self.backup_params) == len(self._tracked_params):
                for param, backup in zip(self._tracked_params, self.backup_params):
                    backup.copy_(param)
            else:
                self.backup_params = [
                    param.detach().clone() for param in self._tracked_params
                ]

    def restore_to_model(self) -> None:
        if not self.backup_params:
            return
        with torch.inference_mode(False), torch.no_grad():
            for param, backup in zip(self._tracked_params, self.backup_params):
                param.copy_(backup)
