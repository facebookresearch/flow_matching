# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Any, Tuple, Type

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _exact_diff_to_float64,
    _is_compiling,
    _promoted_float_dtype,
    _split_int_exact,
)
from flow_matching.utils.manifolds.so3 import _mark_dynamo_constant


class FlatTorus(Manifold):
    r"""Represents a flat torus on the half-open :math:`[0, 2\pi)^D` subspace. Isometric to the product of 1-D spheres.

    Note:
        On PyTorch 2.1–2.3, instantiate :class:`FlatTorus` outside functions
        compiled with ``torch.compile`` (``__setattr__`` instance-override
        tracking is traced cleanly from outside the graph).
    """

    _has_instance_expmap: bool = False
    _has_instance_logmap: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "expmap":
            object.__setattr__(self, "_has_instance_expmap", True)
        elif name == "logmap":
            object.__setattr__(self, "_has_instance_logmap", True)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "expmap" and "_has_instance_expmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_expmap")
        elif name == "logmap" and "_has_instance_logmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_logmap")

    @staticmethod
    @_mark_dynamo_constant
    def _class_uses_default_logmap(cls: Type["FlatTorus"]) -> bool:
        return cls.logmap is FlatTorus.logmap

    @staticmethod
    @_mark_dynamo_constant
    def _class_uses_default_exp_log(cls: Type["FlatTorus"]) -> bool:
        return cls.expmap is FlatTorus.expmap and cls.logmap is FlatTorus.logmap

    @staticmethod
    def _wrap_to_half_open(val: Tensor) -> Tensor:
        two_pi = 2.0 * math.pi
        out_dtype = _promoted_float_dtype(val, val)
        if not val.is_floating_point():
            if val.device.type == "mps":
                wrapped_w = val.to(dtype=torch.float32) % two_pi
            else:
                hi, lo = _split_int_exact(val)
                is_big = hi.abs() > 1e3
                safe_hi_big = torch.where(is_big, hi, hi.new_zeros(()))
                ang_big = torch.atan2(torch.sin(safe_hi_big), torch.cos(safe_hi_big))
                rem_big = (ang_big + lo) % two_pi
                rem_small = ((hi % two_pi) + (lo % two_pi)) % two_pi
                wrapped_w = torch.where(is_big, rem_big, rem_small)
            wrapped = wrapped_w.to(dtype=out_dtype)
        else:
            work_dt = torch.float32 if val.device.type == "mps" else torch.float64
            v_w = val.to(dtype=work_dt) if val.dtype != work_dt else val
            v_det = v_w.detach()
            is_fin = torch.isfinite(v_det)
            is_big = is_fin & (v_det.abs() > 1e3)
            # For |val| > 1e3 (up to 2**127), libm sin/cos uses exact Payne-Hanek
            # range reduction with unit derivative d/dv atan2(sin(v), cos(v)) == 1.
            safe_small = torch.where(is_fin & (~is_big), v_w, v_w.new_zeros(()))
            safe_big = torch.where(is_big, v_w, v_w.new_zeros(()))
            rem_small = safe_small % two_pi
            ang_big = torch.atan2(torch.sin(safe_big), torch.cos(safe_big))
            rem_big = torch.where(ang_big < 0.0, ang_big + two_pi, ang_big)
            wrapped_w = torch.where(
                ~is_fin,
                v_w.new_full((), float("nan")),
                torch.where(is_big, rem_big, rem_small),
            )
            wrapped = (
                wrapped_w.to(dtype=out_dtype) if work_dt != out_dtype else wrapped_w
            )
        # Match IEEE-754 tie-to-even thresholds for fp16/bf16 so TorchInductor
        # fp32-fused comparisons also wrap values that round up to dtype(2*pi),
        # subtract wrapped.detach() to yield exact +0.0 with unit derivative,
        # and canonicalize -0.0 to +0.0.
        if wrapped.dtype == torch.float16:
            at_limit = wrapped.float() >= 6.279296875
        elif wrapped.dtype == torch.bfloat16:
            at_limit = wrapped.float() > 6.265625
        else:
            at_limit = wrapped >= wrapped.new_full((), two_pi)
        out = torch.where(at_limit, wrapped - wrapped.detach(), wrapped)
        return out + 0.0

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the exponential map :math:`(x + u) \bmod 2\pi` in :math:`[0, 2\pi)^D`.

        Args:
            x (Tensor): Base point on the flat torus.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Resulting point wrapped into half-open :math:`[0, 2\pi)^D`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        if not x.is_floating_point() or not u.is_floating_point():
            if x.device.type == "mps":
                wrapped = self._wrap_to_half_open(
                    x.to(dtype=torch.float32) + u.to(dtype=torch.float32)
                )
                return self._wrap_to_half_open(wrapped.to(dtype=out_dtype))
            # Split integer operands into exact (hi, lo) float64 parts before
            # adding so 64-bit integer low bits are preserved across expmap, then
            # re-wrap after narrowing so out_dtype stays strictly in [0, 2*pi).
            x_hi, x_lo = (
                _split_int_exact(x)
                if not x.is_floating_point()
                else (x.to(dtype=torch.float64), x.new_zeros((), dtype=torch.float64))
            )
            u_hi, u_lo = (
                _split_int_exact(u)
                if not u.is_floating_point()
                else (u.to(dtype=torch.float64), u.new_zeros((), dtype=torch.float64))
            )
            two_pi = 2.0 * math.pi
            hi_r = self._wrap_to_half_open(x_hi) + self._wrap_to_half_open(u_hi)
            wrapped = self._wrap_to_half_open((hi_r + x_lo + u_lo) % two_pi)
            return (
                wrapped
                if out_dtype == torch.float64
                else self._wrap_to_half_open(wrapped.to(dtype=out_dtype))
            )
        if out_dtype in (torch.float16, torch.bfloat16):
            work_dt = torch.float32 if x.device.type == "mps" else torch.float64
            wrapped = self._wrap_to_half_open(x.to(dtype=work_dt) + u.to(dtype=work_dt))
            return self._wrap_to_half_open(wrapped.to(dtype=out_dtype))
        return self._wrap_to_half_open(x + u)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Compute the shortest signed displacement from ``x`` to ``y`` across the :math:`0 / 2\pi` seam.

        Args:
            x (Tensor): Base point on the flat torus.
            y (Tensor): Target point on the flat torus.

        Returns:
            Tensor: Tangent vector in :math:`[-\pi, \pi]^D` pointing from ``x`` to ``y``.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
        if not x.is_floating_point() or not y.is_floating_point():
            out_dtype = _promoted_float_dtype(x, y)
            diff = _exact_diff_to_float64(x, y)
            return torch.atan2(torch.sin(diff), torch.cos(diff)).to(dtype=out_dtype)
        out_dtype = _promoted_float_dtype(x, y)
        if out_dtype in (torch.float16, torch.bfloat16):
            # Promote half-precision operands to float32 BEFORE subtracting so
            # seam displacements (e.g. x=0.05, y=6.25 in bf16) do not lose
            # precision before sin/cos/atan2; release temporaries early for HBM.
            diff = y.to(dtype=torch.float32) - x.to(dtype=torch.float32)
            sin_d = torch.sin(diff)
            cos_d = torch.cos(diff)
            del diff
            out = torch.atan2(sin_d, cos_d)
            del sin_d, cos_d
            return out.to(dtype=out_dtype)
        diff = y - x
        sin_d = torch.sin(diff)
        cos_d = torch.cos(diff)
        del diff
        return torch.atan2(sin_d, cos_d)

    def projx(self, x: Tensor) -> Tensor:
        r"""Wrap ``x`` modulo :math:`2\pi` into half-open :math:`[0, 2\pi)^D`.

        Args:
            x (Tensor): Ambient coordinate tensor.

        Returns:
            Tensor: Coordinates wrapped into :math:`[0, 2\pi)^D`.
        """
        return self._wrap_to_half_open(x)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project tangent vector ``u`` onto the flat torus tangent space (identity map).

        Args:
            x (Tensor): Base point on the flat torus.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Unchanged tangent vector ``u``.
        """
        return u

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        both_float = x.is_floating_point() and y.is_floating_point()
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64 or not both_float
            else torch.float32
        )
        if both_float:
            needs_grad_path = (
                _is_compiling()
                or torch.jit.is_tracing()
                or (torch.is_grad_enabled() and (x.requires_grad or y.requires_grad))
                or torch._C._are_functorch_transforms_active()
                or (torch.autograd.forward_ad.unpack_dual(x).tangent is not None)
                or (torch.autograd.forward_ad.unpack_dual(y).tangent is not None)
            )
            if (
                not needs_grad_path
                and FlatTorus._class_uses_default_logmap(type(self))
                and not self._has_instance_logmap
            ):
                # Eager non-differentiated fast path: skip broadcast copies and
                # non-finite masking (atan2(sin(d), cos(d)) propagates NaN/inf).
                diff = y.to(dtype=acc_dtype) - x.to(dtype=acc_dtype)
                sin_d = torch.sin(diff)
                cos_d = torch.cos(diff)
                del diff
                return torch.atan2(sin_d, cos_d)
            x_acc, y_acc = torch.broadcast_tensors(
                x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
            )
            # Sanitize non-finite rows BEFORE sin/cos/atan2 so broadcast backward on
            # shared inputs (e.g. x=[0.], y=[[1.], [nan]]) does not poison valid rows.
            non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
                ~torch.isfinite(y_acc)
            ).any(dim=-1, keepdim=True)
            zero = x_acc.new_zeros(())
            safe_x = torch.where(non_finite, zero, x_acc)
            safe_y = torch.where(non_finite, zero, y_acc)
            out = self.logmap(safe_x, safe_y).to(dtype=acc_dtype)
            return torch.where(non_finite, x_acc.new_full((), float("nan")), out)

        # Keep integer operands intact when delegating to self.logmap so both
        # exact integer modular arithmetic and subclass/instance logmap overrides
        # execute cleanly without pre-casting truncation.
        x_b, y_b = torch.broadcast_tensors(x, y)
        if not x_b.is_floating_point() and not y_b.is_floating_point():
            return self.logmap(x_b, y_b).to(dtype=acc_dtype)
        non_finite = (
            (~torch.isfinite(x_b)).any(dim=-1, keepdim=True)
            if x_b.is_floating_point()
            else (~torch.isfinite(y_b)).any(dim=-1, keepdim=True)
        )
        safe_x = (
            torch.where(non_finite, x_b.new_zeros(()), x_b)
            if x_b.is_floating_point()
            else x_b
        )
        safe_y = (
            torch.where(non_finite, y_b.new_zeros(()), y_b)
            if y_b.is_floating_point()
            else y_b
        )
        out = self.logmap(safe_x, safe_y).to(dtype=acc_dtype)
        return torch.where(non_finite, out.new_full((), float("nan")), out)

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        r"""Compute the closed-form flat-torus geodesic point and velocity.

        Evaluates :math:`x_t = (x_0 + \alpha_t u) \bmod 2\pi` and
        :math:`\dot{x}_t = \dot{\alpha}_t u` where :math:`u = \log_{x_0}(x_1)`
        (falling back to ``super().geodesic_and_velocity`` for subclasses that
        override ``expmap`` or ``logmap`` and for instances that override
        ``expmap``).

        Args:
            x_0 (Tensor): Source point on the flat torus.
            x_1 (Tensor): Target point on the flat torus.
            alpha_t (Tensor): Scalar-per-point schedule value.
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative.

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` on the flat torus and its tangent space.

        Note:
            Raises ``TypeError`` for complex ``x_0`` or ``x_1`` and
            ``ValueError`` if ``alpha_t`` or ``d_alpha_t`` is not a scalar per
            manifold point or does not broadcast cleanly to the point batch
            shape.
        """
        # Only expmap enters the time derivative: x_t is affine in u for the
        # default expmap, so the closed form is exact for any logmap override.
        if (
            not FlatTorus._class_uses_default_exp_log(type(self))
            or self._has_instance_expmap
        ):
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        if (
            not self._has_instance_logmap
            and x_0.is_floating_point()
            and x_1.is_floating_point()
            and _promoted_float_dtype(x_0, x_1) in (torch.float16, torch.bfloat16)
        ):
            # Keep the exact eager PyTorch result dtypes of ``alpha_t * u`` and
            # ``d_alpha_t * u`` (0-D scalar coefficients promote 0-D half points
            # but do not promote >= 1-D half points).
            both_scalar = x_0.ndim == 0 and x_1.ndim == 0
            xt_dtype = (
                _promoted_float_dtype(alpha_t, x_0)
                if (alpha_t.ndim > 0 or both_scalar) and alpha_t.is_floating_point()
                else x_0.dtype
            )
            out_dtype = (
                _promoted_float_dtype(d_alpha_t, x_0)
                if (d_alpha_t.ndim > 0 or both_scalar) and d_alpha_t.is_floating_point()
                else x_0.dtype
            )
            acc_dtype = (
                torch.float64
                if torch.float64 in (xt_dtype, out_dtype)
                else torch.float32
            )
            x0_w = x_0.to(dtype=acc_dtype)
            x1_w = x_1.to(dtype=acc_dtype)
            diff_w = x1_w - x0_w
            sin_w = torch.sin(diff_w)
            cos_w = torch.cos(diff_w)
            del diff_w
            u_w = torch.atan2(sin_w, cos_w)
            del sin_w, cos_w
            a_w = alpha_t.to(dtype=acc_dtype)
            da_w = d_alpha_t.to(dtype=acc_dtype)
            x_t_w = self._wrap_to_half_open(x0_w + a_w * u_w)
            x_t = (
                x_t_w
                if xt_dtype == acc_dtype
                else self._wrap_to_half_open(x_t_w.to(dtype=xt_dtype))
            )
            dx_t = (da_w * u_w).to(dtype=out_dtype)
            if alpha_t.requires_grad and not d_alpha_t.requires_grad:
                safe_a = torch.where(
                    torch.isfinite(alpha_t.detach()), alpha_t, alpha_t.new_zeros(())
                )
                dx_t = dx_t + (0.0 * safe_a).to(dtype=dx_t.dtype)
            return x_t, dx_t
        u = self.logmap(x_0, x_1)
        x_t = self.expmap(x_0, alpha_t * u)
        dx_t = d_alpha_t * u
        if alpha_t.requires_grad and not d_alpha_t.requires_grad:
            safe_a = torch.where(
                torch.isfinite(alpha_t.detach()), alpha_t, alpha_t.new_zeros(())
            )
            dx_t = dx_t + (0.0 * safe_a).to(dtype=dx_t.dtype)
        return x_t, dx_t
