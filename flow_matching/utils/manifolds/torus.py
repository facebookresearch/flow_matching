# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _exact_diff_to_float64,
    _promoted_float_dtype,
)


class FlatTorus(Manifold):
    r"""Represents a flat torus on the half-open :math:`[0, 2\pi)^D` subspace. Isometric to the product of 1-D spheres."""

    @staticmethod
    def _wrap_to_half_open(val: Tensor) -> Tensor:
        two_pi = 2.0 * math.pi
        wrapped = val % two_pi
        # Match IEEE-754 tie-to-even thresholds for fp16/bf16 so TorchInductor
        # fp32-fused comparisons also wrap values that round up to dtype(2*pi),
        # and subtract wrapped.detach() to yield exact 0.0 with unit derivative.
        if wrapped.dtype == torch.float16:
            at_limit = wrapped.float() >= 6.279296875
        elif wrapped.dtype == torch.bfloat16:
            at_limit = wrapped.float() > 6.265625
        else:
            at_limit = wrapped >= wrapped.new_full((), two_pi)
        return torch.where(at_limit, wrapped - wrapped.detach(), wrapped)

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the exponential map :math:`(x + u) \bmod 2\pi` in :math:`[0, 2\pi)^D`.

        Args:
            x (Tensor): Base point on the flat torus.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Resulting point wrapped into half-open :math:`[0, 2\pi)^D`.
        """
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
        return torch.atan2(torch.sin(y - x), torch.cos(y - x))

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
        (falling back to ``super().geodesic_and_velocity`` for subclasses).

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
        if type(self) is not FlatTorus:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        u = self.logmap(x_0, x_1)
        x_t = self.expmap(x_0, alpha_t * u)
        dx_t = d_alpha_t * u
        if alpha_t.requires_grad and not d_alpha_t.requires_grad:
            dx_t = dx_t + 0.0 * alpha_t
        return x_t, dx_t
