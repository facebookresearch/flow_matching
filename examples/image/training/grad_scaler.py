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
            torch.stack(
                [
                    (
                        torch.count_nonzero(g.coalesce().values())
                        if g.is_sparse
                        else torch.count_nonzero(g)
                    ).to(device)
                    for g in grads
                ]
            )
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
            if g.is_sparse:
                vals = g.coalesce().values()
                if vals.numel() == 0:
                    real_dtype = vals.real.dtype if vals.is_complex() else vals.dtype
                    per_tensor_norms.append(
                        torch.zeros((), device=device, dtype=real_dtype)
                    )
                elif norm_type == math.inf:
                    per_tensor_norms.append(vals.abs().max().to(device))
                else:
                    per_tensor_norms.append(
                        torch.linalg.vector_norm(vals, ord=norm_type).to(device)
                    )
            elif norm_type == math.inf:
                per_tensor_norms.append(g.abs().max().to(device))
            else:
                per_tensor_norms.append(
                    torch.linalg.vector_norm(g, ord=norm_type).to(device)
                )
    else:
        for g in grads:
            vals = g.coalesce().values() if g.is_sparse else g
            per_tensor_norms.append(
                torch.linalg.vector_norm(vals, ord=norm_type).to(device)
            )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        stacked = torch.stack(per_tensor_norms)
        if norm_type == math.inf:
            return stacked.amax()
        return torch.linalg.vector_norm(stacked, ord=norm_type)


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self, device: str = "cuda", enabled: Optional[bool] = None):
        device_type = torch.device(device).type
        if enabled is None:
            enabled = device_type == "cuda" and torch.cuda.is_available()
        self._scaler = torch.amp.GradScaler(device_type, enabled=enabled)
        self.last_step_skipped = False

    def _check_rescaled_grads_finite(
        self, optimizer: torch.optim.Optimizer, param_list: List[Tensor]
    ) -> None:
        """Record any newly non-finite gradient elements into GradScaler's found_inf
        without host syncs and without equating large finite L2 norms with overflow."""
        opt_states = getattr(self._scaler, "_per_optimizer_states", None)
        if not isinstance(opt_states, dict):
            return
        opt_state = opt_states.get(id(optimizer))
        if not isinstance(opt_state, dict):
            return
        found_inf_per_dev = opt_state.get("found_inf_per_device")
        if not isinstance(found_inf_per_dev, dict):
            return

        by_device: Dict[torch.device, List[Tensor]] = {}
        fallback_grads: List[Tensor] = []
        for p in param_list:
            g = p.grad
            if g is None or g.numel() == 0 or not g.dtype.is_floating_point:
                continue
            if g.device not in found_inf_per_dev:
                continue
            if (
                g.device.type == "cuda"
                and not g.is_sparse
                and g.dtype in (torch.float16, torch.float32, torch.float64)
            ):
                by_device.setdefault(g.device, []).append(g)
            else:
                fallback_grads.append(g)

        amp_check = getattr(torch, "_amp_foreach_non_finite_check_and_unscale_", None)
        for dev, dev_grads in by_device.items():
            found_inf = found_inf_per_dev[dev]
            if callable(amp_check):
                ones_inv_scale = torch.ones((), dtype=torch.float32, device=dev)
                amp_check(dev_grads, found_inf, ones_inv_scale)
                found_inf.clamp_(max=1.0)
            else:
                for g in dev_grads:
                    is_nonfinite = (~torch.isfinite(g)).any().to(found_inf.dtype)
                    torch.maximum(found_inf, is_nonfinite, out=found_inf)
        for g in fallback_grads:
            found_inf = found_inf_per_dev[g.device]
            vals = g.coalesce().values() if g.is_sparse else g
            is_nonfinite = (~torch.isfinite(vals)).any().to(found_inf.dtype)
            torch.maximum(found_inf, is_nonfinite, out=found_inf)

    def _unscale_and_step(
        self,
        optimizer: torch.optim.Optimizer,
        clip_grad: Optional[float] = None,
        parameters: Optional[Iterable[Tensor]] = None,
        grad_scale_factor: float = 1.0,
    ) -> Optional[Tensor]:
        if (
            isinstance(grad_scale_factor, bool)
            or not isinstance(grad_scale_factor, (int, float))
            or not math.isfinite(grad_scale_factor)
            or float(grad_scale_factor) <= 0.0
        ):
            raise ValueError(
                f"grad_scale_factor must be a positive finite number, got {grad_scale_factor!r}."
            )
        scale_factor = float(grad_scale_factor)
        norm: Optional[Tensor] = None
        if parameters is not None:
            param_list = list(parameters)
            self._scaler.unscale_(optimizer)
            if scale_factor != 1.0:
                for p in param_list:
                    if p.grad is not None:
                        p.grad.mul_(scale_factor)
                if self._scaler.is_enabled():
                    self._check_rescaled_grads_finite(optimizer, param_list)
            if clip_grad is not None:
                norm = torch.nn.utils.clip_grad_norm_(param_list, clip_grad)
            else:
                norm = get_grad_norm_(param_list)
        elif clip_grad is not None:
            raise ValueError("`parameters` must be provided when `clip_grad` is set.")
        elif scale_factor != 1.0:
            raise ValueError(
                "`parameters` must be provided when `grad_scale_factor != 1.0`."
            )

        if not self._scaler.is_enabled():
            self._scaler.step(optimizer)
            self._scaler.update()
            self.last_step_skipped = False
        elif not getattr(optimizer, "_step_supports_amp_scaling", False):
            # Standard optimizers skip optimizer.step() on inf/nan inside
            # GradScaler.step(), so a post-step hook detects skips with zero
            # extra CUDA scalar reads.
            stepped = False

            def _on_step(*_args, **_kwargs) -> None:
                nonlocal stepped
                stepped = True

            handle = optimizer.register_step_post_hook(_on_step)
            try:
                self._scaler.step(optimizer)
            finally:
                handle.remove()
            self._scaler.update()
            self.last_step_skipped = not stepped
        else:
            # Fused AMP-aware optimizers execute optimizer.step() unconditionally
            # and skip updates inside the kernel; fall back to scale backoff.
            scale_before = self._scaler.get_scale()
            self._scaler.step(optimizer)
            self._scaler.update()
            self.last_step_skipped = self._scaler.get_scale() < scale_before
        return norm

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
        return self._unscale_and_step(
            optimizer, clip_grad=clip_grad, parameters=parameters
        )

    def finalize_step(
        self,
        optimizer: torch.optim.Optimizer,
        clip_grad: Optional[float] = None,
        parameters: Optional[Iterable[Tensor]] = None,
        grad_scale_factor: float = 1.0,
    ) -> Optional[Tensor]:
        """Unscale, optionally rescale/clip, and step already-accumulated gradients."""
        return self._unscale_and_step(
            optimizer,
            clip_grad=clip_grad,
            parameters=parameters,
            grad_scale_factor=grad_scale_factor,
        )

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)
