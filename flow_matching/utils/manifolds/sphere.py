# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import _promoted_float_dtype


class Sphere(Manifold):
    r"""Represents the unit hypersphere :math:`\mathbb{S}^{D-1} \subset \mathbb{R}^D`."""

    EPS = {
        torch.float16: 1e-2,
        torch.bfloat16: 1e-2,
        torch.float32: 1e-4,
        torch.float64: 1e-7,
    }

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        norm_u = u.norm(dim=-1, keepdim=True)
        exp = x * torch.cos(norm_u) + u * torch.sinc(norm_u / torch.pi)
        retr = self.projx(x + u)
        cond = norm_u > self.EPS[norm_u.dtype]

        return torch.where(cond, exp, retr)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        orig_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc = x.to(dtype=acc_dtype)
        y_acc = y.to(dtype=acc_dtype)

        # Use y + x near the opposite pole to avoid cancellation in y - x while
        # preserving proju(x, y - x) == proju(x, y + x) mathematically.
        inner = (x_acc * y_acc).sum(dim=-1, keepdim=True)
        raw = torch.where(inner >= 0, y_acc - x_acc, y_acc + x_acc)
        u = self.proju(x_acc, raw)
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        dist = self._angle(x_acc, y_acc, keepdim=True)

        eps = self.EPS[orig_dtype]
        is_coincident = dist <= eps
        has_dir = u_norm_sq > 0
        scale_mask = (~is_coincident) & has_dir
        safe_u_norm = torch.sqrt(
            torch.where(scale_mask, u_norm_sq, torch.ones_like(u_norm_sq))
        )
        scaled = u * dist / safe_u_norm
        # Coincident points use u (~ y - x tangent, exact Jacobian proju(x, I));
        # exact antipodes (has_dir == False) have non-unique log and return 0;
        # NaN inputs propagate NaN via u (since dist == 0 takes the coincident branch).
        result = torch.where(
            scale_mask, scaled, torch.where(is_coincident, u, torch.zeros_like(u))
        )
        return result.to(dtype=orig_dtype)

    def projx(self, x: Tensor) -> Tensor:
        return x / x.norm(dim=-1, keepdim=True)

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
