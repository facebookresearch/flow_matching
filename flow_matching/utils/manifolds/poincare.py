# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, Optional, Tuple, Type

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _is_compiling,
    _promoted_float_dtype,
    _safe_l2_norm,
    _TrackedOverrideMixin,
    Manifold,
)
from flow_matching.utils.manifolds.so3 import _broadcast_pair, _mark_dynamo_constant


def _validate_curvature(value: float) -> Tuple[float, float]:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"c must be a real number, got {type(value).__name__}.")
    try:
        c_f = float(value)
    except OverflowError as exc:
        raise ValueError(f"c must be finite, got {value}.") from exc
    if not (math.isfinite(c_f) and c_f > 0.0):
        raise ValueError(f"c must be finite and > 0, got {value}.")
    return c_f, math.sqrt(c_f)


def _eps_for_dtype(dtype: torch.dtype) -> float:
    """Pure if/elif boundary margin (TorchDynamo-safe on PyTorch 2.1+)."""
    if dtype == torch.float64:
        return 1e-10
    if dtype == torch.float32:
        return 1e-5
    if dtype == torch.float16:
        return 1e-3
    if dtype == torch.bfloat16:
        return 1e-2
    return 1e-5


def _asinh_over_x(u_sq: Tensor) -> Tensor:
    """Smooth ``asinh(sqrt(u_sq)) / sqrt(u_sq)`` with exact 1st/2nd grads and no inactive overflow."""
    small = u_sq < 1e-4
    safe_sq = torch.where(small, u_sq.new_ones(()), u_sq)
    u = torch.sqrt(safe_sq)
    # Mask u_sq before cubic powers so large inactive entries never overflow 0 * inf in backward.
    u_sq_s = torch.where(small, u_sq, u_sq.new_zeros(()))
    poly = (
        1.0
        - u_sq_s / 6.0
        + (3.0 / 40.0) * (u_sq_s * u_sq_s)
        - (5.0 / 112.0) * (u_sq_s * u_sq_s * u_sq_s)
    )
    return torch.where(small, poly, torch.asinh(u) / u)


def _sinh_over_x(z_sq: Tensor) -> Tensor:
    """Smooth ``sinh(sqrt(z_sq)) / sqrt(z_sq)`` for small ``z_sq``."""
    return 1.0 + z_sq / 6.0 + (z_sq * z_sq) / 120.0 + (z_sq * z_sq * z_sq) / 5040.0


def _coshm1_series(z_sq: Tensor) -> Tensor:
    """Smooth even Taylor series for ``cosh(sqrt(z_sq)) - 1`` preserving exact 2nd grads at 0."""
    return 0.5 * z_sq + (z_sq * z_sq) / 24.0 + (z_sq * z_sq * z_sq) / 720.0


def _conformal_denom_unit(x_tilde: Tensor, eps: float) -> Tensor:
    """Smooth and cancellation-free ``1 - ||x_tilde||^2`` on the unit ball ``x_tilde = sqrt(c) * x``.

    Using rescaled unit-ball coordinates avoids ``float32(c)`` overflow at
    ``c = 1e40`` and ``||x||^2`` overflow at ``c = 1e-40``. Uses direct
    ``1 - sum(x_tilde^2)`` away from the boundary (preserving exact 2nd-order
    Hessians at the origin) and factored ``(1 - r)(1 + r)`` near the boundary.
    """
    xt_sq = (x_tilde * x_tilde).sum(dim=-1, keepdim=True)
    near_origin = xt_sq < 0.5
    safe_far = torch.where(near_origin, x_tilde.new_zeros(()), x_tilde)
    r_far = _safe_l2_norm(safe_far, keepdim=True)
    s_far = (1.0 - r_far) * (1.0 + r_far)
    s_near = 1.0 - xt_sq
    return torch.where(near_origin, s_near, s_far).clamp_min(eps)


class PoincareBall(_TrackedOverrideMixin, Manifold):
    r"""The Poincaré ball model of hyperbolic space :math:`\mathbb{B}_c^d`.

    Defined as :math:`\mathbb{B}_c^d = \{x \in \mathbb{R}^d : c \|x\|_2^2 < 1\}`
    with constant negative sectional curvature :math:`-c < 0` and Riemannian
    metric :math:`g_x = (\lambda_x^c)^2 I` where
    :math:`\lambda_x^c = \frac{2}{1 - c \|x\|_2^2}`.

    Uses rescaled unit-ball coordinates :math:`\tilde{x} = \sqrt{c}\,x` and the
    cancellation-free Lorentz hyperboloid isometry and arcsinh distance formula
    so distances, geodesics, and exponential/logarithmic maps stay accurate and
    strictly inside :math:`\mathbb{B}_c^d` even for near-boundary antipodal
    points, extreme curvatures, and large tangent vectors.

    Args:
        c (float): Positive curvature magnitude (sectional curvature is ``-c``).
            Defaults to ``1.0``.

    Note:
        On PyTorch 2.1–2.3, construct ``PoincareBall(...)`` outside functions
        traced by ``torch.compile`` (preconstructed instances trace cleanly with
        ``fullgraph=True`` across PyTorch 2.1+).
    """

    _TRACKED_ATTR = "dist"
    _TRACKED_VALUE = "_custom_dist"
    _TRACKED_VERSION = "_dist_override_version"
    _custom_dist: Optional[Callable[..., Tensor]] = None
    _dist_override_version: int = 0
    _c: float = 1.0
    _sqrt_c: float = 1.0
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
    def _class_uses_default_exp_log(cls: Type["PoincareBall"]) -> bool:
        return cls.expmap is PoincareBall.expmap and cls.logmap is PoincareBall.logmap

    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        c_f, sqrt_c = _validate_curvature(c)
        object.__setattr__(self, "_c", c_f)
        object.__setattr__(self, "_sqrt_c", sqrt_c)

    def extra_repr(self) -> str:
        """Display curvature ``c`` in ``repr(PoincareBall(c=...))``."""
        return f"c={self._c}"

    @property
    def c(self) -> float:
        """Positive finite curvature magnitude ``c`` (sectional curvature ``-c``).

        Assigning a non-real / boolean value raises ``TypeError``; assigning a
        non-positive or non-finite value raises ``ValueError``.
        """
        return self._c

    @c.setter
    def c(self, value: float) -> None:
        c_f, sqrt_c = _validate_curvature(value)
        object.__setattr__(self, "_c", c_f)
        object.__setattr__(self, "_sqrt_c", sqrt_c)

    def _acc_dtype(self, out_dtype: torch.dtype, device_type: str) -> torch.dtype:
        """Promote accumulation to ``float64`` for ``float64`` inputs or extreme curvatures.

        Moderate curvatures ``1e-12 <= c <= 1e12`` (``1e-6 <= sqrt(c) <= 1e6``)
        stay safely inside ``float32`` normal range without doubling memory.
        """
        if device_type != "mps" and (
            out_dtype == torch.float64 or self._c < 1e-12 or self._c > 1e12
        ):
            return torch.float64
        return torch.float32

    def _to_unit_ball(self, x: Tensor) -> Tensor:
        """Scale ``x`` into unit ball ``x_tilde = sqrt(c) * x`` (already in ``_acc_dtype``)."""
        if self._c == 1.0:
            return x
        return x * self._sqrt_c

    def _from_unit_ball(self, x_tilde: Tensor) -> Tensor:
        if self._c == 1.0:
            return x_tilde
        return x_tilde / self._sqrt_c

    def _conformal_denom_64(self, x: Tensor, xt: Tensor, eps: float) -> Tensor:
        """Compute cancellation-free ``1 - c ||x||^2`` returning ``float64`` on non-MPS."""
        if x.device.type != "mps" and x.dtype != torch.float64:
            dim = x.shape[-1]
            if dim == 0:
                return x.new_ones((*x.shape[:-1], 1), dtype=torch.float64)
            max_abs = x.detach().abs().amax(dim=-1, keepdim=True)
            if _is_compiling():
                thresh: Any = 0.5 * torch.rsqrt(
                    x.new_full((), dim, dtype=torch.float64)
                )
            else:
                thresh = 0.5 / math.sqrt(dim)
            near_origin = (max_abs.to(dtype=torch.float64) * self._sqrt_c) < thresh
            x_near = torch.where(near_origin, x, x.new_zeros(()))
            x_far = torch.where(near_origin, x.new_ones(()), x)
            s_near = 1.0 - self._c * (x_near * x_near).sum(
                dim=-1, keepdim=True, dtype=torch.float64
            )
            r_far = (
                torch.linalg.vector_norm(
                    x_far, dim=-1, keepdim=True, dtype=torch.float64
                )
                * self._sqrt_c
            )
            s_far = (1.0 - r_far) * (1.0 + r_far)
            return torch.where(near_origin, s_near, s_far).clamp_min(eps)
        return _conformal_denom_unit(xt, eps)

    def _conformal_denom(self, x: Tensor, xt: Tensor, eps: float) -> Tensor:
        """Compute cancellation-free ``1 - c ||x||^2`` without promoting ``(..., D)`` to ``float64``."""
        if self._c != 1.0 and x.dtype == torch.float32 and x.device.type != "mps":
            return self._conformal_denom_64(x, xt, eps).to(dtype=x.dtype)
        return _conformal_denom_unit(xt, eps)

    def _max_norm_for_dtype(
        self, out_dtype: torch.dtype, dim: Any, ref: Optional[Tensor] = None
    ) -> Any:
        """Return max Euclidean norm strictly inside ``1 / sqrt(c)`` after rounding to ``out_dtype``."""
        eps = _eps_for_dtype(out_dtype)
        max_unit = 1.0 - (
            2.0 * eps if out_dtype in (torch.float16, torch.bfloat16) else eps
        )
        raw = max_unit / self._sqrt_c
        bound = 1.0 / self._sqrt_c
        # Account for worst-case IEEE-754 coordinate rounding in D dimensions
        # (including subnormal coordinates where |round(p_i) - p_i| <= 0.5 * step
        # and |round(p_i)| < 2 * |p_i| for every non-zero rounded coordinate).
        if out_dtype == torch.float16:
            step, eps_rel = 2.0**-24, 2.0**-10
        elif out_dtype == torch.bfloat16:
            step, eps_rel = 2.0**-133, 2.0**-7
        elif out_dtype == torch.float32:
            step, eps_rel = 2.0**-149, 2.0**-23
        else:
            return raw
        if bound <= step:
            return 0.0
        # 0.49 * bound satisfies ||round(p)||_2 <= 2 * ||p||_2 <= 0.98 * bound < bound
        # for EVERY dimension D >= 1 (including D = 284, 288, 291). Under
        # torch.compile(dynamic=True), dim may be a SymInt, so evaluate the exact
        # same dimension-aware bound on a device-local scalar tensor (avoiding
        # type(SymInt) on PyTorch 2.1 and math.nextafter(SymFloat) on PyTorch 2.5).
        safe_half = math.nextafter(0.49 * bound, 0.0)
        if _is_compiling() and ref is not None:
            sc_dtype = torch.float32 if ref.device.type == "mps" else torch.float64
            d_t = ref.new_full((), dim, dtype=sc_dtype)
            m_t = (bound - 0.5 * torch.sqrt(d_t.clamp_min(1.0)) * step) / (
                1.0 + 0.5 * eps_rel
            )
            ulp_scale = 1.0 - (2.0**-22 if sc_dtype == torch.float32 else 2.0**-51)
            return (m_t.clamp_min(safe_half) * ulp_scale).clamp_max(raw)
        safe_mink = (bound - 0.5 * math.sqrt(max(1, dim)) * step) / (
            1.0 + 0.5 * eps_rel
        )
        cap = math.nextafter(max(safe_mink, safe_half), 0.0)
        return min(raw, cap)

    def _clamp_unit_ball(self, xt: Tensor, out_dtype: torch.dtype) -> Tensor:
        """Clamp finite unit-ball tensor ``xt`` strictly inside ``||xt|| < 1`` in ``out_dtype``."""
        max_unit = self._max_norm_for_dtype(out_dtype, xt.shape[-1], xt) * self._sqrt_c
        norm = _safe_l2_norm(xt, keepdim=True)
        exceeds = norm > max_unit
        safe_norm = torch.where(exceeds, norm, norm.new_ones(()))
        return torch.where(exceeds, xt * (max_unit / safe_norm).to(dtype=xt.dtype), xt)

    def _clamp_ball_scale_safe(self, x: Tensor, out_dtype: torch.dtype) -> Tensor:
        """Clamp finite ``x`` strictly inside ``||x|| < 1 / sqrt(c)`` without overflow, underflow, or grad poisoning.

        Uses detached L-inf scaling masked to exceeding rows BEFORE dividing so
        interior tiny points (e.g. ``1e-20``) never enter a small-denominator
        ``DivBackward0`` (preserving exact 0 second derivatives), while
        ``c = 4, x = 2e38`` and ``c = 1e-40, x = 1e-27`` stay exact.
        """
        max_norm_f = self._max_norm_for_dtype(out_dtype, x.shape[-1], x)
        x_det = x.detach()
        one_s = x.new_ones(())
        zero_s = x.new_zeros(())
        scale_d = x_det.abs().amax(dim=-1, keepdim=True)
        has_scale = scale_d > 0.0
        safe_sd = torch.where(has_scale, scale_d, one_s)
        xu_d = x_det / safe_sd
        nu_d = torch.sqrt((xu_d * xu_d).sum(dim=-1, keepdim=True).clamp_min(1.0))
        if x.device.type != "mps":
            exceeds = (
                scale_d.to(dtype=torch.float64) * nu_d.to(dtype=torch.float64)
            ) > max_norm_f
        else:
            exceeds = (scale_d * nu_d) > max_norm_f

        # Sanitize both numerator and detached scale on non-exceeding rows BEFORE dividing!
        safe_scale = torch.where(exceeds, safe_sd, one_s)
        x_ex = torch.where(exceeds, x, zero_s)
        x_u = x_ex / safe_scale
        n_u = torch.sqrt(
            (x_u * x_u).sum(dim=-1, keepdim=True) + torch.where(exceeds, zero_s, one_s)
        )
        if x.device.type != "mps":
            proj = (
                (x_u.to(dtype=torch.float64) / n_u.to(dtype=torch.float64)) * max_norm_f
            ).to(dtype=x.dtype)
        else:
            proj = (x_u / n_u) * max_norm_f
        return torch.where(exceeds, proj, x)

    def projx(self, x: Tensor) -> Tensor:
        """Project points strictly inside the open Poincaré ball :math:`\\mathbb{B}_c^d`.

        Args:
            x (Tensor): Point tensor with shape ``(..., D)``.

        Raises:
            ValueError: If ``x.ndim < 1``.

        Returns:
            Tensor: Projected tensor inside :math:`\\mathbb{B}_c^d` with
            promoted float dtype.
        """
        if x.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x.shape)}."
            )
        out_dtype = _promoted_float_dtype(x, x)
        if x.shape[-1] == 0:
            return x.to(dtype=out_dtype)
        acc_dtype = self._acc_dtype(out_dtype, x.device.type)
        x_acc = x.to(dtype=acc_dtype)
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        out = self._clamp_ball_scale_safe(safe_x, out_dtype)
        out = torch.where(non_finite, torch.full_like(out, float("nan")), out)
        return out.to(dtype=out_dtype)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project tangent vectors onto :math:`T_x \\mathbb{B}_c^d = \\mathbb{R}^d`.

        Args:
            x (Tensor): Base point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            u (Tensor): Tangent vector, shape ``(..., D)``.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tensor: Tangent vector broadcast to the common shape of ``x`` and ``u``.
        """
        out_dtype = _promoted_float_dtype(x, u)
        x_b, u_b = _broadcast_pair(x.to(dtype=out_dtype), u.to(dtype=out_dtype))
        if x_b.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x_b.shape)}."
            )
        non_finite = (~torch.isfinite(x_b)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(u_b)
        ).any(dim=-1, keepdim=True)
        return torch.where(non_finite, torch.full_like(u_b, float("nan")), u_b)

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        """Exponential map :math:`\\exp_x^c(u)` on the Poincaré ball.

        Uses the exact normalized hyperboloid exponential map so large tangent
        vectors never overflow ``tanh`` or divide by zero, while keeping a smooth
        polynomial branch at small steps for exact 1st, 2nd, and 3rd derivatives
        at ``u = 0``.

        Args:
            x (Tensor): Base point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            u (Tensor): Tangent vector at ``x``, shape ``(..., D)``.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tensor: Point :math:`\\exp_x^c(u) \\in \\mathbb{B}_c^d`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        # Keep float64 accumulation in expmap whenever c != 1.0 (non-MPS) so
        # near-boundary inward radial tangents (where a = x_tilde + u_hat_l
        # cancels by O(1 - r)^2 ~ 1e-10) retain full 53-bit direction & gradient accuracy.
        acc_dtype = (
            torch.float64
            if (
                out_dtype == torch.float64
                or (self._c != 1.0 and x.device.type != "mps")
            )
            else torch.float32
        )
        x_acc, u_acc = _broadcast_pair(x.to(dtype=acc_dtype), u.to(dtype=acc_dtype))
        if x_acc.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x_acc.shape)}."
            )
        if x_acc.shape[-1] == 0:
            # Keep both x_acc and u_acc in the autograd graph so grad(u) is exact zero!
            return (x_acc + u_acc).to(dtype=out_dtype)
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(u_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_u = torch.where(non_finite, torch.zeros_like(u_acc), u_acc)

        eps_work = 1e-14 if acc_dtype == torch.float64 else 1e-7
        x_tilde = self._to_unit_ball(safe_x)
        s_x = self._conformal_denom(safe_x, x_tilde, eps_work)
        # Decide small-step vs large-step on detached L-inf magnitudes so small-step
        # tangents (e.g. 1e-20) NEVER divide by a tiny scale in backward!
        u_det = safe_u.detach()
        u_scale_d = u_det.abs().amax(dim=-1, keepdim=True)
        has_ud = u_scale_d > 0.0
        safe_usd = torch.where(has_ud, u_scale_d, torch.ones_like(u_scale_d))
        uu_d = u_det / safe_usd
        uun_d = torch.sqrt((uu_d * uu_d).sum(dim=-1, keepdim=True).clamp_min(1.0))
        if safe_u.device.type != "mps":
            psi_det = (
                (2.0 * self._sqrt_c)
                * (u_scale_d.to(dtype=torch.float64) * uun_d.to(dtype=torch.float64))
                / s_x.detach().to(dtype=torch.float64)
            )
        else:
            psi_det = (2.0 * self._sqrt_c / s_x.detach()) * (u_scale_d * uun_d)
        small = psi_det < 1e-2

        # Small-step branch: compute half_psi_sq = ||u_tilde||^2 / s_x^2 directly from
        # smooth sum-of-squares (no sqrt(0) and masked before multiplying by sqrt(c) -> exact
        # 1st/2nd/3rd derivatives at u = 0 AND zero overflow for huge inactive ||u|| = 2e38!).
        u_s = torch.where(small, safe_u, torch.zeros_like(safe_u))
        ut_s = self._to_unit_ball(u_s)
        safe_hsq = (ut_s * ut_s).sum(dim=-1, keepdim=True) / (s_x * s_x)
        tanh_over_h = (
            1.0
            - safe_hsq / 3.0
            + (2.0 / 15.0) * (safe_hsq * safe_hsq)
            - (17.0 / 315.0) * (safe_hsq * safe_hsq * safe_hsq)
        )
        w_t = (tanh_over_h / s_x) * ut_s
        xtw = (x_tilde * w_t).sum(dim=-1, keepdim=True)
        wt_sq = (w_t * w_t).sum(dim=-1, keepdim=True)
        s_w = (1.0 - wt_sq).clamp_min(eps_work)
        den_s = (
            s_x * s_w + (x_tilde + w_t).square().sum(dim=-1, keepdim=True)
        ).clamp_min(eps_work)
        yt_small = ((1.0 + 2.0 * xtw + wt_sq) * x_tilde + s_x * w_t) / den_s

        # General & large-step branch: sanitize both safe_u and detached scale on small rows BEFORE dividing!
        u_l = torch.where(small, torch.zeros_like(safe_u), safe_u)
        s_l = torch.where(small, torch.ones_like(safe_usd), safe_usd)
        u_u = u_l / s_l
        u_u_norm = torch.sqrt(
            (u_u * u_u).sum(dim=-1, keepdim=True)
            + torch.where(small, torch.ones_like(s_l), torch.zeros_like(s_l))
        )
        u_hat_l = torch.where(small, torch.zeros_like(u_u), u_u / u_u_norm)
        if safe_u.device.type != "mps":
            psi_l = (
                (
                    (2.0 * self._sqrt_c)
                    * (s_l.to(dtype=torch.float64) * u_u_norm.to(dtype=torch.float64))
                    / s_x.to(dtype=torch.float64)
                )
                .clamp(max=1e6)
                .to(dtype=acc_dtype)
            )
        else:
            psi_l = ((2.0 * self._sqrt_c / s_x) * (s_l * u_u_norm)).clamp(max=1e6)
        safe_psi = torch.where(small, torch.zeros_like(psi_l), psi_l)
        a = x_tilde + u_hat_l
        b = x_tilde - u_hat_l
        a_sq = (a * a).sum(dim=-1, keepdim=True)
        b_sq = (b * b).sum(dim=-1, keepdim=True)
        e1 = torch.exp(-safe_psi)
        e2 = e1 * e1
        q0_tilde = a_sq + e2 * b_sq
        den_l = (2.0 * s_x * e1 + q0_tilde).clamp_min(
            float(torch.finfo(acc_dtype).tiny)
        )
        num_l = q0_tilde * x_tilde + s_x * (a + e2 * b)
        yt_large = num_l / den_l

        yt = torch.where(small, yt_small, yt_large)
        yt = self._clamp_unit_ball(yt, out_dtype)
        y = self._from_unit_ball(yt)
        y = torch.where(non_finite, torch.full_like(y, float("nan")), y)
        return y.to(dtype=out_dtype)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        """Logarithmic map :math:`\\log_x^c(y)` on the Poincaré ball.

        Uses the exact cancellation-free arcsinh hyperboloid pullback so
        near-boundary antipodal pairs stay accurate without clamping ``atanh``.

        Args:
            x (Tensor): Base point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            y (Tensor): Target point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tensor: Tangent vector :math:`\\log_x^c(y) \\in T_x \\mathbb{B}_c^d`.
        """
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = self._acc_dtype(out_dtype, x.device.type)
        x_acc, y_acc = _broadcast_pair(x.to(dtype=acc_dtype), y.to(dtype=acc_dtype))
        if x_acc.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x_acc.shape)}."
            )
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(non_finite, torch.zeros_like(y_acc), y_acc)

        eps_work = 1e-14 if acc_dtype == torch.float64 else 1e-7
        xt = self._to_unit_ball(safe_x)
        yt = self._to_unit_ball(safe_y)
        s_x = self._conformal_denom(safe_x, xt, eps_work)
        s_y = self._conformal_denom(safe_y, yt, eps_work)
        # Subtract before scaling by sqrt(c) so adjacent float32 points never collapse under rounding!
        diff_t = self._to_unit_ball(safe_y - safe_x)
        diff_t_sq = (diff_t * diff_t).sum(dim=-1, keepdim=True)
        s_prod = s_x * s_y
        u_sq = diff_t_sq / s_prod
        # Guard against u_sq overflow for extreme near-boundary antipodes (u > 1e18 in fp32).
        max_usq = 1e30 if acc_dtype == torch.float32 else 1e200
        huge_u = u_sq > max_usq
        safe_u_sq = torch.where(huge_u, torch.ones_like(u_sq), u_sq)
        diff_t_norm = _safe_l2_norm(diff_t, keepdim=True)
        u_hi = torch.where(
            huge_u, diff_t_norm / torch.sqrt(s_prod), torch.ones_like(u_sq)
        )
        asinh_ratio = torch.where(
            huge_u, torch.asinh(u_hi) / u_hi, _asinh_over_x(safe_u_sq)
        )
        ratio = asinh_ratio / torch.sqrt(1.0 + safe_u_sq)
        ratio = torch.where(
            huge_u,
            torch.asinh(u_hi) / (u_hi * torch.hypot(torch.ones_like(u_hi), u_hi)),
            ratio,
        )
        # Exact tangent direction in unit-ball coords: (s_x * (yt - xt) - ||yt - xt||^2 * xt) / s_y.
        tang_t = (s_x * diff_t - diff_t_sq * xt) / s_y
        out = self._from_unit_ball(ratio * tang_t)
        out = torch.where(non_finite, torch.full_like(out, float("nan")), out)
        return out.to(dtype=out_dtype)

    def _base_dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = self._acc_dtype(out_dtype, x.device.type)
        x_acc, y_acc = _broadcast_pair(x.to(dtype=acc_dtype), y.to(dtype=acc_dtype))
        if x_acc.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x_acc.shape)}."
            )
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(non_finite, torch.zeros_like(y_acc), y_acc)

        eps_work = 1e-14 if acc_dtype == torch.float64 else 1e-7
        xt = self._to_unit_ball(safe_x)
        yt = self._to_unit_ball(safe_y)
        s_x = self._conformal_denom(safe_x, xt, eps_work)
        s_y = self._conformal_denom(safe_y, yt, eps_work)
        # Subtract before scaling by sqrt(c) so adjacent float32 points never collapse under rounding!
        diff_t = self._to_unit_ball(safe_y - safe_x)
        diff_t_sq = (diff_t * diff_t).sum(dim=-1, keepdim=True)
        s_prod = s_x * s_y
        # Compare without dividing so large antipodal rows never enter DivBackward0 of 1/(s_x*s_y).
        small = diff_t_sq.detach() < (1e-4 * s_prod.detach())
        denom_sqrt = torch.sqrt(s_prod)
        u_sq_s = torch.where(
            small, diff_t_sq, torch.zeros_like(diff_t_sq)
        ) / torch.where(small, s_prod, torch.ones_like(s_prod))
        poly = (
            1.0
            - u_sq_s / 6.0
            + (3.0 / 40.0) * (u_sq_s * u_sq_s)
            - (5.0 / 112.0) * (u_sq_s * u_sq_s * u_sq_s)
        )
        diff_t_norm = _safe_l2_norm(diff_t, keepdim=True)
        u_direct = diff_t_norm / denom_sqrt
        safe_u = torch.where(small, torch.ones_like(u_direct), u_direct)
        safe_dn = torch.where(small, torch.ones_like(diff_t_norm), diff_t_norm)
        comp_small = (
            2.0 * poly / torch.where(small, denom_sqrt, torch.ones_like(denom_sqrt))
        ) * diff_t
        comp_large = (2.0 * torch.asinh(safe_u)) * (diff_t / safe_dn)
        # ||comp||_2 = 2 * asinh(u) / sqrt(c) = d_c(x, y), smooth at x == y and finite 2nd grads at antipodes!
        comp = self._from_unit_ball(torch.where(small, comp_small, comp_large))
        return torch.where(non_finite, torch.full_like(comp, float("nan")), comp)

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        return self._base_dist_components(x, y)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute exact hyperbolic geodesic distance :math:`d_c(x, y)` on :math:`\mathbb{B}_c^d`.

        Uses the cancellation-free identity
        :math:`d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{asinh}\!\left(\frac{\sqrt{c}\|x - y\|_2}{\sqrt{(1 - c\|x\|_2^2)(1 - c\|y\|_2^2)}}\right)`.

        Note:
            When composed in :class:`ProductManifold`, subclass and instance
            overrides of ``dist`` are honored automatically in eager mode and
            under ``torch.compile`` on PyTorch >= 2.4; on PyTorch 2.1–2.3
            (where ``guard_nn_modules`` defaults to ``False``), call
            ``torch._dynamo.reset()`` before recompiling after mutating an
            instance's ``dist`` attribute.

        Args:
            x (Tensor): Point in :math:`\mathbb{B}_c^d`, shape ``(..., D)``.
            y (Tensor): Point in :math:`\mathbb{B}_c^d`, shape ``(..., D)``.
            keepdim (bool): Whether to keep the reduced last dimension of size 1.
                Defaults to ``False``.

        Returns:
            Tensor: Non-negative hyperbolic distance :math:`d_c(x, y)`.
        """
        out_dtype = _promoted_float_dtype(x, y)
        return _safe_l2_norm(self._base_dist_components(x, y), keepdim=keepdim).to(
            dtype=out_dtype
        )

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Compute closed-form hyperbolic geodesic :math:`x_t` and velocity :math:`\\dot{x}_t`.

        Uses normalized symmetric hyperboloid SLERP with algebraically
        cancelled cross-terms so near-boundary antipodal pairs, neighboring
        floating-point endpoints, coincident points ``x_0 == x_1``, and large
        ``|alpha_t|`` stay overflow-free, cancellation-free, and exact to
        second-order derivatives.

        Args:
            x_0 (Tensor): Source point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            x_1 (Tensor): Target point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            alpha_t (Tensor): Interpolation schedule :math:`\\alpha_t`.
            d_alpha_t (Tensor): Time derivative :math:`\\dot{\\alpha}_t`.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tuple[Tensor, Tensor]: Geodesic state ``x_t`` and tangent velocity ``dx_t``.
        """
        if (
            not self._class_uses_default_exp_log(type(self))
            or self._has_instance_expmap
            or self._has_instance_logmap
        ):
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        base_dtype = _promoted_float_dtype(x_0, x_1)
        coeff_dtype = _promoted_float_dtype(alpha_t, d_alpha_t)
        out_dtype = _promoted_float_dtype(
            torch.empty((), dtype=base_dtype), torch.empty((), dtype=coeff_dtype)
        )
        acc_dtype = self._acc_dtype(out_dtype, x_0.device.type)

        x0, x1 = _broadcast_pair(x_0.to(dtype=acc_dtype), x_1.to(dtype=acc_dtype))
        if x0.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x0.shape)}."
            )
        coeff_shape = (*x0.shape[:-1], 1)
        a_t = alpha_t.to(device=x0.device, dtype=acc_dtype).expand(coeff_shape)
        da_t = d_alpha_t.to(device=x0.device, dtype=acc_dtype).expand(coeff_shape)

        # Separate validity masks so a singular rate (e.g. Poly(0.5) d_alpha_t=+inf at t=0)
        # does not invalidate the known finite position x_t.
        nf_pos = (
            (~torch.isfinite(x0)).any(dim=-1, keepdim=True)
            | (~torch.isfinite(x1)).any(dim=-1, keepdim=True)
            | (~torch.isfinite(a_t))
        )
        nf_vel = nf_pos | (~torch.isfinite(da_t))
        safe_x0 = torch.where(nf_pos, torch.zeros_like(x0), x0)
        safe_x1 = torch.where(nf_pos, torch.zeros_like(x1), x1)
        safe_a = torch.where(nf_pos, torch.zeros_like(a_t), a_t)
        safe_da = torch.where(nf_vel, torch.zeros_like(da_t), da_t)

        scalar_dtype = torch.float64 if safe_x0.device.type != "mps" else acc_dtype
        eps_scalar = 1e-14 if scalar_dtype == torch.float64 else 1e-7
        xt0 = self._to_unit_ball(safe_x0)
        xt1 = self._to_unit_ball(safe_x1)
        # Evaluate scalar hyperboloid SLERP weights in float64 (shape (..., 1) —
        # zero extra (..., D) float64 memory) with p0 = (2 - s0) / s0 so near-
        # boundary endpoint identity (a = 0 -> x_t == x_0) keeps exact 0 Hessian.
        s0 = self._conformal_denom_64(safe_x0, xt0, eps_scalar)
        s1 = self._conformal_denom_64(safe_x1, xt1, eps_scalar)
        p0 = (2.0 - s0) / s0
        q0 = (2.0 - s1) / s1
        sa_w = safe_a.to(dtype=scalar_dtype)
        sda_w = safe_da.to(dtype=scalar_dtype)

        # Exact angle theta = d_1(xt0, xt1) = 2 * asinh(||xt1 - xt0|| / sqrt(s0 * s1)).
        # Subtract before scaling by sqrt(c) so adjacent float32 endpoints never collapse!
        diff_raw = safe_x1 - safe_x0
        diff01 = self._to_unit_ball(diff_raw)
        if scalar_dtype == torch.float64 and diff_raw.dtype != torch.float64:
            if diff_raw.shape[-1] == 0:
                diff_sq_w = diff_raw.new_zeros(
                    (*diff_raw.shape[:-1], 1), dtype=torch.float64
                )
                diff_norm = diff_sq_w
            else:
                d_max = diff_raw.detach().abs().amax(dim=-1, keepdim=True)
                d_dim = diff_raw.shape[-1]
                if _is_compiling():
                    d_thresh: Any = 0.5 * torch.rsqrt(
                        diff_raw.new_full((), d_dim, dtype=torch.float64)
                    )
                else:
                    d_thresh = 0.5 / math.sqrt(d_dim)
                d_near = (d_max.to(dtype=torch.float64) * self._sqrt_c) < d_thresh
                dn_x = torch.where(d_near, diff_raw, diff_raw.new_zeros(()))
                df_x = torch.where(d_near, diff_raw.new_ones(()), diff_raw)
                d_sq_near = self._c * (dn_x * dn_x).sum(
                    dim=-1, keepdim=True, dtype=torch.float64
                )
                d_norm_far = (
                    torch.linalg.vector_norm(
                        df_x, dim=-1, keepdim=True, dtype=torch.float64
                    )
                    * self._sqrt_c
                )
                diff_sq_w = torch.where(d_near, d_sq_near, d_norm_far * d_norm_far)
                diff_norm = torch.where(
                    d_near,
                    torch.sqrt(
                        d_sq_near
                        + torch.where(
                            d_near,
                            d_sq_near.new_full((), 1e-300),
                            d_sq_near.new_zeros(()),
                        )
                    ),
                    d_norm_far,
                )
        else:
            diff_sq_w = (diff01 * diff01).sum(dim=-1, keepdim=True)
            diff_norm = _safe_l2_norm(diff01, keepdim=True)

        u_sq = diff_sq_w / (s0 * s1)
        theta_sq = 4.0 * u_sq * _asinh_over_x(u_sq).square()
        u = diff_norm / torch.sqrt(s0 * s1)
        theta = 2.0 * torch.asinh(u)
        u0 = (1.0 - sa_w) * theta
        u1 = sa_w * theta
        m_max = torch.maximum(theta, torch.maximum(u0.abs(), u1.abs()))
        small = m_max < 1e-2

        # Small-angle branch: smooth even series in theta_sq (exact 2nd-order Hessians at x0 == x1).
        zero_sc = theta_sq.new_zeros(())
        one_sc = theta_sq.new_ones(())
        safe_th_s = torch.where(small, theta_sq, zero_sc)
        safe_u0_sq = torch.where(small, (1.0 - sa_w).square() * theta_sq, zero_sc)
        safe_u1_sq = torch.where(small, sa_w.square() * theta_sq, zero_sc)
        a0_s = (1.0 - sa_w) * _sinh_over_x(safe_u0_sq)
        a1_s = sa_w * _sinh_over_x(safe_u1_sq)
        d_s = _sinh_over_x(safe_th_s)
        cm1_u0 = _coshm1_series(safe_u0_sq)
        cm1_u1 = _coshm1_series(safe_u1_sq)

        # General branch: signed scaled sinh/cosh via exp(u - M).
        safe_m = torch.where(small, one_sc, m_max)
        safe_th = torch.where(small, one_sc, theta)
        safe_u0 = torch.where(small, zero_sc, u0)
        safe_u1 = torch.where(small, zero_sc, u1)

        a0_l = 0.5 * (torch.exp(safe_u0 - safe_m) - torch.exp(-safe_u0 - safe_m))
        a1_l = 0.5 * (torch.exp(safe_u1 - safe_m) - torch.exp(-safe_u1 - safe_m))
        d_l = torch.exp(safe_th - safe_m) * (-0.5 * torch.expm1(-2.0 * safe_th))
        b0_l = -0.5 * (torch.exp(safe_u0 - safe_m) + torch.exp(-safe_u0 - safe_m))
        b1_l = 0.5 * (torch.exp(safe_u1 - safe_m) + torch.exp(-safe_u1 - safe_m))

        a0 = torch.where(small, a0_s, a0_l)
        a1 = torch.where(small, a1_s, a1_l)
        d_w = torch.where(small, d_s, d_l)

        den = (d_w + a0 * p0 + a1 * q0).clamp_min(float(torch.finfo(scalar_dtype).tiny))
        # Combine scalar weights in float64 before multiplying (..., D) vectors
        # so p_vec / q_vec need not be allocated and a = 0 reduces to 1.0 * xt0.
        c0_pos = ((a0 * (2.0 / s0)) / den).to(dtype=acc_dtype)
        c1_pos = ((a1 * (2.0 / s1)) / den).to(dtype=acc_dtype)
        xt_unit = self._clamp_unit_ball(c0_pos * xt0 + c1_pos * xt1, out_dtype)

        # Algebraically cancelled velocity numerator (d_num * den - num * d_den):
        #   d_num * den - num * d_den = vel * [d_w * (b0*p + b1*q) + (a0*b1 - a1*b0) * (p0*q - q0*p)]
        # Express directly in (diff01, xt0) with float64 scalar weights (no p_vec/q_vec!).
        ds = s0 - s1
        wronskian = torch.where(small, d_s, torch.exp(-safe_m) * d_l)
        vel_scale = torch.where(small, sda_w, sda_w * safe_th)
        inv_den2 = 1.0 / (den * den)
        inv_s01 = 2.0 / (s0 * s1)

        # lin_term = w_diff * diff01 + w_x0 * xt0 where q_vec = (2/s1)*(xt0 + diff01):
        #   small: diff_p + cm1_u1*q - cm1_u0*p
        #   large: b0_l*p + b1_l*q = b1_l*(2/s1)*diff01 + (b0_l*(2/s0) + b1_l*(2/s1))*xt0
        lin_diff_s = inv_s01 * s0 + cm1_u1 * (2.0 / s1)
        lin_x0_s = inv_s01 * ds + cm1_u1 * (2.0 / s1) - cm1_u0 * (2.0 / s0)
        lin_diff_l = b1_l * (2.0 / s1)
        lin_x0_l = b0_l * (2.0 / s0) + b1_l * (2.0 / s1)
        lin_diff = torch.where(small, lin_diff_s, lin_diff_l)
        lin_x0 = torch.where(small, lin_x0_s, lin_x0_l)

        # cross_pq = (2/(s0*s1)) * ((2 - s0)*diff01 - ds*xt0) (since 1 + ||xt0||^2 == 2 - s0):
        c_diff_v = (
            vel_scale * (d_w * lin_diff + wronskian * inv_s01 * (2.0 - s0)) * inv_den2
        ).to(dtype=acc_dtype)
        c_x0_v = (vel_scale * (d_w * lin_x0 - wronskian * inv_s01 * ds) * inv_den2).to(
            dtype=acc_dtype
        )
        dxt_unit = c_diff_v * diff01 + c_x0_v * xt0

        x_t = self._from_unit_ball(xt_unit)
        dx_t = self._from_unit_ball(dxt_unit)
        x_t = torch.where(nf_pos, torch.full_like(x_t, float("nan")), x_t)
        dx_t = torch.where(nf_vel, torch.full_like(dx_t, float("nan")), dx_t)
        return x_t.to(dtype=out_dtype), dx_t.to(dtype=out_dtype)
