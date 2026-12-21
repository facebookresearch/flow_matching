# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import math
from typing import Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch import Tensor


def _is_autocast_active(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled())
        return False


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

    if norm_type == 0.0:
        return (
            torch.stack([torch.count_nonzero(g).to(device) for g in grads])
            .sum()
            .to(torch.float32)
        )

    # Use multi-tensor torch._foreach_norm per (device, dtype) group for
    # non-empty real floating-point CPU/CUDA gradients with PyTorch 2.1+-portable
    # norm orders (1.0, 2.0, inf) to avoid O(#params) kernel launches and
    # per-tensor GPU-CPU syncs in Python max(). Under active autocast, promote
    # fp16/bf16 gradients to float32 for L1/L2 norms to preserve torch.norm's
    # autocast fp32 accumulation policy.
    per_tensor_norms: List[Tensor] = []
    if norm_type in (1.0, 2.0, math.inf):
        groups: Dict[Tuple[torch.device, torch.dtype], List[Tensor]] = {}
        fallback: List[Tensor] = []
        for g in grads:
            if (
                g.dtype.is_floating_point
                and not g.is_sparse
                and g.device.type in ("cpu", "cuda")
            ):
                if (
                    norm_type != math.inf
                    and g.dtype in (torch.float16, torch.bfloat16)
                    and _is_autocast_active(g.device.type)
                ):
                    g = g.float()
                groups.setdefault((g.device, g.dtype), []).append(g)
            else:
                fallback.append(g)
        for grp in groups.values():
            grp_norms = torch._foreach_norm(grp, norm_type)
            for n in grp_norms:
                per_tensor_norms.append(n if n.device == device else n.to(device))
        for g in fallback:
            if norm_type == math.inf and not g.is_sparse:
                per_tensor_norms.append(g.abs().max().to(device))
            else:
                per_tensor_norms.append(torch.norm(g, norm_type).to(device))
    else:
        for g in grads:
            per_tensor_norms.append(torch.norm(g, norm_type).to(device))

    if norm_type == math.inf:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            return torch.stack(per_tensor_norms).amax()
    stacked = torch.stack(per_tensor_norms)
    return torch.linalg.vector_norm(stacked, ord=norm_type)


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self, device: str = "cuda", enabled: Optional[bool] = None):
        device_type = torch.device(device).type
        if enabled is None:
            enabled = device_type == "cuda" and torch.cuda.is_available()
        self._scaler = torch.amp.GradScaler(device_type, enabled=enabled)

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

        self._scaler.step(optimizer)
        self._scaler.update()
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)
