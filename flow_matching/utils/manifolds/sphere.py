# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _COMPILER_IS_COMPILING,
    _is_compiling,
    _promoted_float_dtype,
)


class Sphere(Manifold):
    r"""Represents the unit hypersphere :math:`\mathbb{S}^{D-1} \subset \mathbb{R}^D`."""

    EPS = {
        torch.float16: 1e-2,
        torch.bfloat16: 1e-2,
        torch.float32: 1e-4,
        torch.float64: 1e-7,
    }

    @staticmethod
    def _safe_pow2_scale(x: Tensor) -> Tensor:
        # Power-of-two rescaling applies only outside the safe squaring range
        # so ordinary norms stay bit-exact and huge/tiny norms avoid mantissa rounding.
        # Uses log2/floor/exp2 rather than frexp/ldexp so bfloat16 keeps native dtype
        # and identical op count across PyTorch 2.1 through 2.16.
        scale = x.detach().abs().amax(dim=-1, keepdim=True)
        huge = (1e150 if x.dtype == torch.float64 else 1e18) / (x.shape[-1] ** 0.5)
        tiny = 1e-150 if x.dtype == torch.float64 else 1e-18
        need = ((scale > huge) | ((scale > 0) & (scale < tiny))) & torch.isfinite(scale)
        safe_in = torch.where(need, scale, torch.ones_like(scale))
        min_exp = -1022.0 if x.dtype == torch.float64 else -126.0
        max_exp = 1023.0 if x.dtype == torch.float64 else 127.0
        exp = torch.floor(torch.log2(safe_in)).clamp(min=min_exp, max=max_exp)
        return torch.where(need, torch.exp2(exp), torch.ones_like(scale))

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        if u.shape[-1] == 0:
            return x + u
        out_dtype = _promoted_float_dtype(x, u)
        # Respect subclass/instance EPS overrides in both eager and torch.compile
        # on PyTorch 2.3+; PyTorch 2.1-2.2 Dynamo cannot read class dict on nn.Module.
        if _COMPILER_IS_COMPILING is None and _is_compiling():
            eps = self._eps_for_dtype(u.dtype)
        else:
            eps = self.EPS[u.dtype]
        # Promote fp16/bf16 intermediates to fp32 so large tangents and large
        # upstream gradients do not overflow in scaled norm or backward.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_acc, u_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), u.to(dtype=acc_dtype)
        )

        # Scale-safe detached norm avoids both sqrt(0) second-order NaNs at u=0
        # and squaring overflow on large finite tangents (e.g. 1e25 fp32).
        u_det = u_acc.detach()
        safe_sd = self._safe_pow2_scale(u_det)
        norm_det = safe_sd * (u_det / safe_sd).norm(dim=-1, keepdim=True)
        cond = norm_det > eps

        # Use an even-power Taylor series in ||u||^2 for small nonzero radii
        # (<= 1e-2) so second-order derivatives match -sin(r) without 1/r^3
        # cancellation, and direct sin(norm_u)/norm_u for larger radii to avoid
        # pi-division phase drift on huge tangents.
        is_large = cond & (norm_det > 1e-2)
        u_large = torch.where(is_large, u_acc, torch.ones_like(u_acc))
        safe_s = self._safe_pow2_scale(u_large)
        norm_u = safe_s * (u_large / safe_s).norm(dim=-1, keepdim=True)
        exp_large = x_acc * torch.cos(norm_u) + (u_acc / norm_u) * torch.sin(norm_u)

        u_small = torch.where(cond & (~is_large), u_acc, torch.zeros_like(u_acc))
        r2 = (u_small * u_small).sum(dim=-1, keepdim=True)
        r4 = r2 * r2
        r6 = r4 * r2
        cos_small = 1.0 - r2 / 2.0 + r4 / 24.0 - r6 / 720.0
        sinc_small = 1.0 - r2 / 6.0 + r4 / 120.0 - r6 / 5040.0
        exp_small = x_acc * cos_small + u_acc * sinc_small
        exp = torch.where(is_large, exp_large, exp_small)

        # Guard unselected retraction against x + u == 0 dividing 0 / 0 in backward.
        x_plus_u = torch.where(cond, x_acc, x_acc + u_acc)
        retr = self.projx(x_plus_u)

        return torch.where(cond, exp, retr).to(dtype=out_dtype)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        orig_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )

        # Detect non-finite inputs and intermediate overflows on detached values
        # BEFORE the differentiable graph so neither inf/nan nor overflowing finite
        # rows return silent zeros or poison shared broadcast gradients.
        x_d, y_d = x_acc.detach(), y_acc.detach()
        non_finite = (~torch.isfinite(x_d)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_d)
        ).any(dim=-1, keepdim=True)
        xd_s = torch.where(non_finite, torch.zeros_like(x_d), x_d)
        yd_s = torch.where(non_finite, torch.zeros_like(y_d), y_d)
        inner_d = (xd_s * yd_s).sum(dim=-1, keepdim=True)
        raw_d = torch.where(inner_d >= 0, yd_s - xd_s, yd_s + xd_s)
        u_d = self.proju(xd_s, raw_d)
        u_norm_sq_d = (u_d * u_d).sum(dim=-1, keepdim=True)
        diff_sq_d = (xd_s - yd_s).square().sum(dim=-1, keepdim=True)
        sum_sq_d = (xd_s + yd_s).square().sum(dim=-1, keepdim=True)
        bad = (
            non_finite
            | (~torch.isfinite(inner_d))
            | (~torch.isfinite(u_norm_sq_d))
            | (~torch.isfinite(diff_sq_d))
            | (~torch.isfinite(sum_sq_d))
        )

        safe_x = torch.where(bad, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(bad, torch.zeros_like(y_acc), y_acc)

        # Use y + x near the opposite pole to avoid cancellation in y - x while
        # preserving proju(x, y - x) == proju(x, y + x) mathematically.
        inner = (safe_x * safe_y).sum(dim=-1, keepdim=True)
        raw = torch.where(inner >= 0, safe_y - safe_x, safe_y + safe_x)
        u = self.proju(safe_x, raw)
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        dist = self._angle(safe_x, safe_y, keepdim=True)

        eps = self._eps_for_dtype(orig_dtype)
        is_coincident = (~bad) & (dist <= eps)
        has_dir = (~bad) & (u_norm_sq > 0)
        scale_mask = (~is_coincident) & has_dir
        safe_u_norm = torch.sqrt(
            torch.where(scale_mask, u_norm_sq, torch.ones_like(u_norm_sq))
        )
        scaled = u * dist / safe_u_norm
        # Coincident points use u (~ y - x tangent, exact Jacobian proju(x, I));
        # exact antipodes (has_dir == False) have non-unique log and return 0;
        # non-finite or overflowing inputs return NaN instead of silent zeros.
        result = torch.where(
            bad,
            torch.full_like(u, float("nan")),
            torch.where(
                scale_mask, scaled, torch.where(is_coincident, u, torch.zeros_like(u))
            ),
        )
        return result.to(dtype=orig_dtype)

    def projx(self, x: Tensor) -> Tensor:
        if x.shape[-1] == 0:
            return x.clone()
        orig_dtype = x.dtype
        # Promote float16 (5-bit exponent, max 65504) to float32 so large
        # upstream gradients do not overflow in backward; bf16/fp32/fp64 keep
        # native precision with zero extra cast overhead per solver step.
        x_acc = x.to(dtype=torch.float32) if orig_dtype == torch.float16 else x
        safe_s = self._safe_pow2_scale(x_acc)
        x_scaled = x_acc / safe_s
        out = x_scaled / x_scaled.norm(dim=-1, keepdim=True)
        return out.to(dtype=orig_dtype) if orig_dtype == torch.float16 else out

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u - (x * u).sum(dim=-1, keepdim=True) * x

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        # Smooth vector c(x, y) with ||c(x, y)||_2 == 2 * atan2(||y - x||, ||y + x||)
        # everywhere, including exact antipodes (||c|| == pi) and coincident points
        # (smooth polynomial in r^2 / s^2 with no sqrt(0) kink so product-manifold
        # partial-coincidence Hessians remain exact).
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64
            or not (x.is_floating_point() and y.is_floating_point())
            else torch.float32
        )
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(non_finite, torch.zeros_like(y_acc), y_acc)

        if safe_x.shape[-1] > 0:
            huge = (1e150 if acc_dtype == torch.float64 else 1e18) / (
                safe_x.shape[-1] ** 0.5
            )
            scale = torch.maximum(safe_x.abs(), safe_y.abs()).amax(dim=-1, keepdim=True)
            safe_s = torch.where(scale > huge, scale.detach(), torch.ones_like(scale))
            safe_x = safe_x / safe_s
            safe_y = safe_y / safe_s

        diff = safe_y - safe_x
        diff_sq = diff.square().sum(dim=-1, keepdim=True)
        sum_sq = (safe_y + safe_x).square().sum(dim=-1, keepdim=True)
        has_sum = sum_sq > 0
        is_small = has_sum & (diff_sq <= 1e-6 * sum_sq)

        safe_sum_sq = torch.where(has_sum, sum_sq, torch.ones_like(sum_sq))
        # Sanitize BOTH numerator and denominator of the inactive small-angle branch
        # before division so near-antipode tiny sum_sq never overflows in backward.
        small_sum_sq = torch.where(is_small, safe_sum_sq, torch.ones_like(safe_sum_sq))
        small_diff_sq = torch.where(is_small, diff_sq, torch.zeros_like(diff_sq))
        ratio_sq = small_diff_sq / small_sum_sq
        ratio_small = (2.0 / torch.sqrt(small_sum_sq)) * (
            1.0 - ratio_sq / 3.0 + (ratio_sq * ratio_sq) / 5.0
        )

        safe_diff_sq = torch.where(
            ~is_small & (diff_sq > 0), diff_sq, torch.ones_like(diff_sq)
        )
        norm_diff = torch.sqrt(safe_diff_sq)
        norm_sum = torch.where(
            has_sum, torch.sqrt(safe_sum_sq), torch.zeros_like(sum_sq)
        )
        ratio_large = (2.0 * torch.atan2(norm_diff, norm_sum)) / norm_diff

        ratio = torch.where(is_small, ratio_small, ratio_large)
        out = diff * ratio
        return torch.where(non_finite, torch.full_like(out, float("nan")), out)

    @staticmethod
    def _angle(x: Tensor, y: Tensor, keepdim: bool) -> Tensor:
        diff_sq = (x - y).square().sum(dim=-1, keepdim=keepdim)
        sum_sq = (x + y).square().sum(dim=-1, keepdim=keepdim)
        has_diff = diff_sq > 0
        has_sum = sum_sq > 0
        norm_diff = torch.where(
            has_diff,
            torch.sqrt(torch.where(has_diff, diff_sq, torch.ones_like(diff_sq))),
            torch.zeros_like(diff_sq),
        )
        norm_sum = torch.where(
            has_sum,
            torch.sqrt(torch.where(has_sum, sum_sq, torch.ones_like(sum_sq))),
            torch.zeros_like(sum_sq),
        )
        return 2.0 * torch.atan2(norm_diff, norm_sum)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        orig_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )

        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(non_finite, torch.zeros_like(y_acc), y_acc)

        if safe_x.shape[-1] > 0:
            huge = (1e150 if acc_dtype == torch.float64 else 1e18) / (
                safe_x.shape[-1] ** 0.5
            )
            scale = torch.maximum(safe_x.abs(), safe_y.abs()).amax(dim=-1, keepdim=True)
            safe_s = torch.where(scale > huge, scale.detach(), torch.ones_like(scale))
            safe_x = safe_x / safe_s
            safe_y = safe_y / safe_s

        out = self._angle(safe_x, safe_y, keepdim=keepdim)
        non_finite_out = non_finite if keepdim else non_finite.squeeze(-1)
        out = torch.where(non_finite_out, torch.full_like(out, float("nan")), out)
        return out.to(dtype=orig_dtype)

    @staticmethod
    def _eps_for_dtype(dtype: torch.dtype) -> float:
        if dtype == torch.float64:
            return 1e-7
        if dtype == torch.float32:
            return 1e-4
        return 1e-2

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if type(self) is not Sphere:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        u = self.logmap(x_0, x_1)
        d_a = _promoted_float_dtype(u, alpha_t)
        d_b = _promoted_float_dtype(u, d_alpha_t)
        out_dtype = (
            torch.float64
            if (d_a == torch.float64 or d_b == torch.float64)
            else (d_a if d_a == d_b else torch.float32)
        )
        # Promote low-precision tangents before squaring to prevent fp16/bf16
        # underflow/overflow on high-dimensional spheres.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_0_acc = x_0.to(dtype=acc_dtype)
        u_acc = u.to(dtype=acc_dtype)
        alpha_acc = alpha_t.to(dtype=acc_dtype)
        d_alpha_acc = d_alpha_t.to(dtype=acc_dtype)

        u_norm_sq = (u_acc * u_acc).sum(dim=-1, keepdim=True)
        theta_sq = alpha_acc * alpha_acc * u_norm_sq
        eps = self._eps_for_dtype(out_dtype)
        is_small = theta_sq <= (eps * eps)

        # Safe sqrt argument avoids NaN gradients in reverse-mode autograd when theta == 0.
        safe_theta_sq = torch.where(is_small, torch.ones_like(theta_sq), theta_sq)
        theta = torch.sqrt(safe_theta_sq)
        sinc_theta = torch.where(
            is_small,
            1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
            torch.sinc(theta / torch.pi),
        )
        cos_theta = torch.where(
            is_small,
            1.0 - theta_sq / 2.0 + (theta_sq * theta_sq) / 24.0,
            torch.cos(theta),
        )

        # Exact great-circle geodesic and its derivative w.r.t. t:
        #   x_t  = cos(theta) * x_0 + alpha * sinc(theta/pi) * u
        #   dx_t = d_alpha * (-alpha * ||u||^2 * sinc(theta/pi) * x_0 + cos(theta) * u)
        # Both branches use even polynomials in theta_sq near 0 so first and second
        # reverse-mode gradients w.r.t. (x_0, x_1, t) remain finite at coincident points.
        x_t = cos_theta * x_0_acc + (alpha_acc * sinc_theta) * u_acc
        dx_t = d_alpha_acc * (
            -(alpha_acc * u_norm_sq * sinc_theta) * x_0_acc + cos_theta * u_acc
        )
        return x_t.to(dtype=out_dtype), dx_t.to(dtype=out_dtype)
