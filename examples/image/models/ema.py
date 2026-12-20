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

        # Put this in a buffer so that it gets included in the state dict.
        self.register_buffer("num_updates", torch.tensor(0))

        self.shadow_params: ParameterList = ParameterList(
            [
                Parameter(p.clone().detach(), requires_grad=False)
                for p in self._tracked_params()
            ]
        )
        self.backup_params: List[torch.Tensor] = []

    def _tracked_params(self) -> List[Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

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
        self.num_updates += 1
        num_updates = self.num_updates.item()
        decay = min(self.decay, (1 + num_updates) / (10 + num_updates))
        with torch.no_grad():
            for shadow, param in zip(self.shadow_params, self._tracked_params()):
                shadow.sub_((1 - decay) * (shadow - param))

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.model(*args, **kwargs)

    def copy_to_model(self) -> None:
        with torch.no_grad():
            for shadow, param in zip(self.shadow_params, self._tracked_params()):
                param.copy_(shadow)

    def backup(self) -> None:
        assert (
            self.training
        ), "Backup can only be created in train mode to avoid backing-up ema weights."
        tracked = self._tracked_params()
        if len(self.backup_params) == len(tracked):
            with torch.no_grad():
                for param, backup in zip(tracked, self.backup_params):
                    backup.copy_(param)
        else:
            self.backup_params = [param.detach().clone() for param in tracked]

    def restore_to_model(self) -> None:
        if not self.backup_params:
            return
        with torch.no_grad():
            for param, backup in zip(self._tracked_params(), self.backup_params):
                param.copy_(backup)
