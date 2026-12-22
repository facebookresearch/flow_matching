# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _is_compiling,
    _promoted_float_dtype,
    _promoted_geodesic_dtype,
    _TrackedOverrideMixin,
)


class Sphere(_TrackedOverrideMixin, Manifold):
    r"""Represents the unit hypersphere :math:`\mathbb{S}^{D-1} \subset \mathbb{R}^D`.

    Note:
        On PyTorch 2.1–2.3, instantiate ``Sphere()`` outside a ``torch.compile``
        region rather than constructing it inside the compiled function.
    """

    EPS = {
        torch.float16: 1e-2,
        torch.bfloat16: 1e-2,
        torch.float32: 1e-4,
        torch.float64: 1e-7,
    }
    """Per-dtype small-angle threshold mapping used by ``expmap``, ``logmap``, and ``geodesic_and_velocity``."""
    # Dynamo before PyTorch 2.5 cannot index a dtype-keyed class dict on an nn.Module,
    # while instance-level m.EPS overrides trace cleanly on all versions.
    _DYNAMO_CANNOT_INDEX_EPS: bool = tuple(
        int(v) for v in torch.__version__.split("+")[0].split(".")[:2]
    ) < (2, 5)
    _TRACKED_ATTR = "EPS"
    _TRACKED_FLAG = "_has_instance_eps"
    _eps_is_default: bool = True
    _has_instance_eps: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._eps_is_default = cls.EPS is Sphere.EPS

    def _get_eps(self, dtype: torch.dtype) -> float:
        if (
            self._DYNAMO_CANNOT_INDEX_EPS
            and _is_compiling()
            and not self._has_instance_eps
            and self._eps_is_default
        ):
            return self._eps_for_dtype(dtype)
        return self.EPS[dtype]

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the spherical exponential map :math:`\exp_x(u)`.

        Uses normalized retraction for :math:`\|u\| \le \varepsilon`, an even
        Taylor series for :math:`\varepsilon < \|u\| \le 0.02`, and
        :math:`\cos(\|u\|) x + \operatorname{sinc}(\|u\| / \pi) u` for larger
        norms, keeping 1st- and 2nd-order derivatives finite at :math:`u = 0`.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Resulting point on :math:`\mathbb{S}^{D-1}` (``NaN`` on rows
            where ``u`` is non-finite or :math:`\|u\|^2` overflows; non-finite
            ``x`` entries propagate element-wise).

        Note:
            Raises ``TypeError`` if ``x`` or ``u`` has a complex dtype.
        """
        out_dtype = _promoted_float_dtype(x, u)
        if u.shape[-1] == 0:
            return (x + u).to(dtype=out_dtype)
        eps = self._get_eps(out_dtype)
        # Promote fp16/bf16 intermediates to fp32 so large tangents, small-angle
        # second derivatives, and large upstream gradients do not overflow.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_acc = x.to(dtype=acc_dtype)
        u_acc = u.to(dtype=acc_dtype)

        # Mask u_norm_sq before sqrt so second-order gradients stay finite at u=0,
        # mask overflowing/non-finite rows before trig/retraction so bad rows
        # return NaN without poisoning shared broadcast gradients on valid rows,
        # and use a scalar even-power Taylor series in ||u||^2 for r <= 0.02 so
        # second-order derivatives match -sin(r) without 1/r^3 cancellation on
        # x86_64/ARM64/CUDA — with zero extra full-size (B, D) tensor copies.
        u_norm_sq = (u_acc * u_acc).sum(dim=-1, keepdim=True)
        bad = ~torch.isfinite(u_norm_sq.detach())
        r_det = torch.sqrt(torch.where(bad, u_norm_sq.new_ones(()), u_norm_sq.detach()))
        cond = (~bad) & (r_det > eps)
        use_trig = cond & (r_det > 2e-2)
        norm_u = torch.sqrt(torch.where(use_trig, u_norm_sq, u_norm_sq.new_ones(())))
        r2 = torch.where(cond & (~use_trig), u_norm_sq, u_norm_sq.new_zeros(()))
        cos_c = torch.where(
            use_trig,
            torch.cos(norm_u),
            1.0 - r2 * (0.5 - r2 * (1.0 / 24.0 - r2 / 720.0)),
        )
        sinc_c = torch.where(
            use_trig,
            torch.sinc(norm_u / torch.pi),
            1.0 - r2 * (1.0 / 6.0 - r2 * (1.0 / 120.0 - r2 / 5040.0)),
        )
        exp = x_acc * cos_c + u_acc * sinc_c

        # Guard unselected retraction against x + u == 0 (0 / 0) and non-finite
        # rows (0 * inf) in backward so valid broadcast sibling gradients stay exact.
        x_plus_u = torch.where(cond | bad, x_acc.new_zeros(()), x_acc + u_acc)
        xpu_sq = (x_plus_u * x_plus_u).sum(dim=-1, keepdim=True)
        retr = x_plus_u / torch.sqrt(
            torch.where(cond | bad, xpu_sq.new_ones(()), xpu_sq)
        )
        del x_plus_u

        out = torch.where(cond, exp, retr)
        del exp, retr
        out = torch.where(bad, x_acc.new_full((), float("nan")), out)
        return out.to(dtype=out_dtype)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Compute the spherical logarithmic map :math:`\log_x(y) \in T_x \mathbb{S}^{D-1}`.

        Returns exact zero at antipodes and ``NaN`` on non-finite or
        intermediate-overflowing rows without poisoning valid broadcast sibling
        gradients.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            y (Tensor): Target point on :math:`\mathbb{S}^{D-1}`.

        Returns:
            Tensor: Tangent vector at ``x`` pointing toward ``y``.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
        orig_dtype = _promoted_float_dtype(x, y)
        if x.shape[-1] == 0:
            return (x + y).to(dtype=orig_dtype)
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        x_acc = x.to(dtype=acc_dtype)
        y_acc = y.to(dtype=acc_dtype)

        # Detect non-finite inputs and rows whose intermediates could overflow in
        # one detached inf-norm pass (no full-size copy) so bad rows return NaN
        # instead of silent zeros without poisoning broadcast sibling gradients.
        dim = x_acc.shape[-1]
        limit = (torch.finfo(acc_dtype).max / (4.0 * dim**3)) ** (1.0 / 6.0)
        scale = torch.maximum(
            torch.linalg.vector_norm(
                x_acc.detach(), ord=float("inf"), dim=-1, keepdim=True
            ),
            torch.linalg.vector_norm(
                y_acc.detach(), ord=float("inf"), dim=-1, keepdim=True
            ),
        )
        bad = ~(scale <= limit)
        zero = x_acc.new_zeros(())
        safe_x = torch.where(bad, zero, x_acc)
        safe_y = torch.where(bad, zero, y_acc)

        # Use y + x near the opposite pole to avoid cancellation in y - x while
        # preserving proju(x, y - x) == proju(x, y + x) mathematically.
        inner = (safe_x * safe_y).sum(dim=-1, keepdim=True)
        raw = torch.where(inner >= 0, safe_y - safe_x, safe_y + safe_x)
        u = self.proju(safe_x, raw)
        del raw
        u_norm_sq = (u * u).sum(dim=-1, keepdim=True)
        dist = self._angle(safe_x, safe_y, keepdim=True)
        del safe_x, safe_y

        eps = self._get_eps(orig_dtype)
        is_coincident = (~bad) & (dist <= eps)
        has_dir = (~bad) & (u_norm_sq > 0)
        scale_mask = (~is_coincident) & has_dir
        safe_u_norm = torch.sqrt(
            torch.where(scale_mask, u_norm_sq, u_norm_sq.new_ones(()))
        )
        scaled = u * dist / safe_u_norm
        # Coincident points use u (~ y - x tangent, exact Jacobian proju(x, I));
        # exact antipodes (has_dir == False) have non-unique log and return 0;
        # non-finite or overflowing inputs return NaN instead of silent zeros.
        result = torch.where(
            bad,
            x_acc.new_full((), float("nan")),
            torch.where(scale_mask, scaled, torch.where(is_coincident, u, zero)),
        )
        return result.to(dtype=orig_dtype)

    def projx(self, x: Tensor) -> Tensor:
        r"""Project ``x`` onto the unit hypersphere :math:`\mathbb{S}^{D-1}` by L2 normalization.

        Args:
            x (Tensor): Ambient point tensor.

        Returns:
            Tensor: Unit-norm projection along the last dimension for inputs with
            finite nonzero representable L2 norms.
        """
        if x.shape[-1] == 0:
            return x.clone()
        # Promote float16 (5-bit exponent, max 65504) to float32 so large
        # upstream gradients do not overflow in backward; bf16/fp32/fp64 keep
        # native precision with zero extra overhead.
        if x.dtype == torch.float16:
            x32 = x.to(dtype=torch.float32)
            return (x32 / x32.norm(dim=-1, keepdim=True)).to(dtype=torch.float16)
        return x / x.norm(dim=-1, keepdim=True)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Project ambient vector ``u`` onto the tangent space :math:`T_x \mathbb{S}^{D-1}`.

        Args:
            x (Tensor): Base point on :math:`\mathbb{S}^{D-1}`.
            u (Tensor): Ambient vector to project.

        Returns:
            Tensor: Orthogonal projection :math:`u - \langle x, u \rangle x`.
        """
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
        r"""Compute the geodesic arc-length distance :math:`2 \operatorname{atan2}(\|x - y\|, \|x + y\|)`.

        Handles coincident points and antipodes (:math:`d = \pi`) without NaN
        gradients (returning finite zero subgradients at those cusps), rescales
        large finite inputs to prevent overflow, and returns ``NaN`` for
        non-finite rows.

        Args:
            x (Tensor): First point on :math:`\mathbb{S}^{D-1}`.
            y (Tensor): Second point on :math:`\mathbb{S}^{D-1}`.
            keepdim (bool): Whether to retain the reduced last dimension of size 1.
                Defaults to ``False``.

        Returns:
            Tensor: Non-negative geodesic distances in :math:`[0, \pi]`.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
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
        r"""Compute the closed-form great-circle geodesic point and velocity on :math:`\mathbb{S}^{D-1}`.

        Evaluates :math:`x_t = \cos(\theta) x_0 + \alpha_t \operatorname{sinc}(\theta / \pi) u`
        and its time derivative :math:`\dot{x}_t` where :math:`u = \log_{x_0}(x_1)`
        and :math:`\theta = \alpha_t \|u\|` (delegating to
        ``super().geodesic_and_velocity`` for subclasses or instance ``EPS`` overrides).

        Args:
            x_0 (Tensor): Source point on :math:`\mathbb{S}^{D-1}`.
            x_1 (Tensor): Target point on :math:`\mathbb{S}^{D-1}`.
            alpha_t (Tensor): Scalar-per-point schedule value.
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative.

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` on :math:`\mathbb{S}^{D-1}`
            and its tangent space.

        Note:
            Raises ``TypeError`` for complex ``x_0`` or ``x_1`` and
            ``ValueError`` if ``alpha_t`` or ``d_alpha_t`` is not a scalar per
            manifold point or does not broadcast cleanly to the point batch
            shape.
        """
        if type(self) is not Sphere or self._has_instance_eps:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        u = self.logmap(x_0, x_1)
        out_dtype = _promoted_geodesic_dtype(x_0, x_1, alpha_t, d_alpha_t)
        # Promote low-precision tangents before squaring to prevent fp16/bf16
        # underflow/overflow on high-dimensional spheres.
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_0_acc = x_0.to(dtype=acc_dtype)
        u_acc = u.to(dtype=acc_dtype)
        alpha_acc = alpha_t.to(dtype=acc_dtype)
        d_alpha_acc = d_alpha_t.to(dtype=acc_dtype)

        u_norm_sq = (u_acc * u_acc).sum(dim=-1, keepdim=True)
        theta_sq = alpha_acc * alpha_acc * u_norm_sq
        eps = self._get_eps(out_dtype)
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
