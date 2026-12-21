# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
from typing import Iterable, Optional, Union

import torch
from torch import Tensor


def get_grad_norm_(
    parameters: Union[Tensor, Iterable[Tensor]], norm_type: float = 2.0
) -> Tensor:
    if isinstance(parameters, Tensor):
        param_list = [parameters]
    else:
        param_list = list(parameters)
    grads = [
        p.grad.detach() for p in param_list if p.grad is not None and p.grad.numel() > 0
    ]
    norm_type = float(norm_type)
    if len(grads) == 0:
        return torch.tensor(0.0)
    device = grads[0].device
    if norm_type == torch.inf:
        return torch.stack([g.abs().max().to(device) for g in grads]).max()
    return torch.norm(
        torch.stack([torch.norm(g, norm_type).to(device) for g in grads]),
        norm_type,
    )


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self, device: str = "cuda", enabled: Optional[bool] = None):
        device_type = torch.device(device).type
        if enabled is None:
            enabled = device_type == "cuda" and torch.cuda.is_available()
        self._scaler = torch.amp.GradScaler(device_type, enabled=enabled)
        self.last_step_skipped = False

    def __call__(
        self,
        loss: Tensor,
        optimizer: torch.optim.Optimizer,
        clip_grad: Optional[float] = None,
        parameters: Optional[Iterable[Tensor]] = None,
        create_graph: bool = False,
        update_grad: bool = True,
    ) -> Optional[Tensor]:
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if not update_grad:
            self.last_step_skipped = False
            return None

        norm: Optional[Tensor] = None
        if parameters is not None:
            param_list = list(parameters)
            self._scaler.unscale_(optimizer)
            if clip_grad is not None:
                norm = torch.nn.utils.clip_grad_norm_(param_list, clip_grad)
            else:
                norm = get_grad_norm_(param_list)
        elif clip_grad is not None:
            raise ValueError("`parameters` must be provided when `clip_grad` is set.")

        scale_before = self._scaler.get_scale() if self._scaler.is_enabled() else None
        self._scaler.step(optimizer)
        self._scaler.update()
        self.last_step_skipped = (
            scale_before is not None and self._scaler.get_scale() < scale_before
        )
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)
