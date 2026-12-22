# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, Optional, Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _promoted_float_dtype,
    _safe_l2_norm,
    Manifold,
)
from flow_matching.utils.manifolds.so3 import _broadcast_pair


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
    """Smooth ``asinh(sqrt(u_sq)) / sqrt(u_sq)`` with exact 1st/2nd grads at 0."""
    small = u_sq < 1e-4
    safe_sq = torch.where(small, torch.ones_like(u_sq), u_sq)
    u = torch.sqrt(safe_sq)
    poly = (
        1.0
        - u_sq / 6.0
        + (3.0 / 40.0) * (u_sq * u_sq)
        - (5.0 / 112.0) * (u_sq * u_sq * u_sq)
    )
    return torch.where(small, poly, torch.asinh(u) / u)


def _sinh_over_x(z_sq: Tensor) -> Tensor:
    """Smooth ``sinh(sqrt(z_sq)) / sqrt(z_sq)`` for small ``z_sq``."""
    return 1.0 + z_sq / 6.0 + (z_sq * z_sq) / 120.0 + (z_sq * z_sq * z_sq) / 5040.0


def _cosh_series(z_sq: Tensor) -> Tensor:
    """Smooth even Taylor series for ``cosh(sqrt(z_sq))`` preserving exact 2nd grads at 0."""
    return 1.0 + z_sq / 2.0 + (z_sq * z_sq) / 24.0 + (z_sq * z_sq * z_sq) / 720.0


def _conformal_denom(x: Tensor, c: float, sqrt_c: float, eps: float) -> Tensor:
    """Smooth and cancellation-free ``1 - c * ||x||^2``.

    Uses direct ``1 - c * sum(x^2)`` away from the boundary (preserving exact
    2nd-order Hessians at ``x = 0`` without ``sqrt(0)``) and factored
    ``(1 - sqrt(c)||x||)(1 + sqrt(c)||x||)`` near the boundary for precision.
    """
    x_sq = (x * x).sum(dim=-1, keepdim=True)
    near_origin = (c * x_sq) < 0.5
    safe_far = torch.where(near_origin, torch.zeros_like(x), x)
    r_far = sqrt_c * _safe_l2_norm(safe_far, keepdim=True)
    s_far = (1.0 - r_far) * (1.0 + r_far)
    s_near = 1.0 - c * x_sq
    return torch.where(near_origin, s_near, s_far).clamp_min(eps)


class PoincareBall(Manifold):
    r"""The Poincaré ball model of hyperbolic space :math:`\mathbb{B}_c^d`.

    Defined as :math:`\mathbb{B}_c^d = \{x \in \mathbb{R}^d : c \|x\|_2^2 < 1\}`
    with constant negative sectional curvature :math:`-c < 0` and Riemannian
    metric :math:`g_x = (\lambda_x^c)^2 I` where
    :math:`\lambda_x^c = \frac{2}{1 - c \|x\|_2^2}`.

    Uses the cancellation-free Lorentz hyperboloid isometry and arcsinh
    distance formula so distances, geodesics, and exponential/logarithmic maps
    stay accurate and strictly inside :math:`\mathbb{B}_c^d` even for
    near-boundary antipodal points and large tangent vectors.

    Args:
        c (float): Positive curvature magnitude (sectional curvature is ``-c``).
            Defaults to ``1.0``.

    Note:
        On PyTorch 2.1–2.4, construct ``PoincareBall(...)`` outside functions
        traced by ``torch.compile`` (preconstructed instances trace cleanly with
        ``fullgraph=True`` across PyTorch 2.1+).
    """

    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        self._custom_dist: Optional[Callable[..., Tensor]] = None
        self._dist_override_version: int = 0
        self._c: float = 1.0
        self._sqrt_c: float = 1.0
        self.c = c

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "dist":
            object.__setattr__(self, "_custom_dist", value)
            object.__setattr__(
                self,
                "_dist_override_version",
                int(self.__dict__.get("_dist_override_version", 0)) + 1,
            )

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "dist":
            object.__setattr__(self, "_custom_dist", None)
            object.__setattr__(
                self,
                "_dist_override_version",
                int(self.__dict__.get("_dist_override_version", 0)) + 1,
            )

    @property
    def c(self) -> float:
        """Positive finite curvature magnitude ``c`` (sectional curvature ``-c``).

        Assigning a non-real / boolean value raises ``TypeError``; assigning a
        non-positive or non-finite value raises ``ValueError``.
        """
        return self._c

    @c.setter
    def c(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"c must be a real number, got {type(value).__name__}.")
        try:
            c_f = float(value)
        except OverflowError as exc:
            raise ValueError(f"c must be finite, got {value}.") from exc
        if not (math.isfinite(c_f) and c_f > 0.0):
            raise ValueError(f"c must be finite and > 0, got {value}.")
        self._c = c_f
        self._sqrt_c = math.sqrt(c_f)

    def _clamp_ball_acc(self, x_acc: Tensor, out_dtype: torch.dtype) -> Tensor:
        """Clamp finite ``x_acc`` strictly inside ``B_c^d`` without overflow."""
        eps = _eps_for_dtype(out_dtype)
        max_norm = (1.0 - eps) / self._sqrt_c
        norm = _safe_l2_norm(x_acc, keepdim=True)
        exceeds = norm > max_norm
        safe_norm = torch.where(exceeds, norm, torch.ones_like(norm))
        return torch.where(exceeds, x_acc * (max_norm / safe_norm), x_acc)

    def projx(self, x: Tensor) -> Tensor:
        """Project points strictly inside the open Poincaré ball :math:`\\mathbb{B}_c^d`.

        Args:
            x (Tensor): Point tensor with shape ``(..., D)``.

        Raises:
            ValueError: If ``x.ndim < 1``.

        Returns:
            Tensor: Point strictly inside :math:`\\mathbb{B}_c^d` with
            :math:`\\sqrt{c} \\|x\\|_2 \\le 1 - \\epsilon` and promoted float dtype.
        """
        out_dtype = _promoted_float_dtype(x, x)
        if x.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x.shape)}."
            )
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_acc = x.to(dtype=acc_dtype)
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        out = self._clamp_ball_acc(safe_x, out_dtype)
        out = torch.where(non_finite, torch.full_like(out, float("nan")), out)
        return out.to(dtype=out_dtype)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Tangent projection on :math:`T_x \\mathbb{B}_c^d = \\mathbb{R}^d` (identity).

        Args:
            x (Tensor): Base point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            u (Tensor): Tangent vector at ``x``, shape ``(..., D)``.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tensor: Broadcast tangent vector ``u``.
        """
        out_dtype = _promoted_float_dtype(x, u)
        _, u_b = _broadcast_pair(x.to(dtype=out_dtype), u.to(dtype=out_dtype))
        if u_b.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(u_b.shape)}."
            )
        return u_b

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        """Exponential map :math:`\\exp_x^c(u)` on the Poincaré ball.

        Uses the overflow- and cancellation-free Lorentz hyperboloid formula so
        arbitrary tangent magnitudes (including ``||u|| = 1e20``) and
        near-boundary base points map smoothly to the correct boundary point.

        Args:
            x (Tensor): Base point in :math:`\\mathbb{B}_c^d`, shape ``(..., D)``.
            u (Tensor): Tangent vector at ``x``, shape ``(..., D)``.

        Raises:
            ValueError: If broadcast inputs have ``ndim < 1``.

        Returns:
            Tensor: Point :math:`\\exp_x^c(u) \\in \\mathbb{B}_c^d`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        x_acc, u_acc = _broadcast_pair(x.to(dtype=acc_dtype), u.to(dtype=acc_dtype))
        if x_acc.ndim < 1:
            raise ValueError(
                f"PoincareBall expects tensors with ndim >= 1, got shape {tuple(x_acc.shape)}."
            )
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(u_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_u = torch.where(non_finite, torch.zeros_like(u_acc), u_acc)

        eps_work = 1e-14 if acc_dtype == torch.float64 else 1e-7
        s_x = _conformal_denom(safe_x, self.c, self._sqrt_c, eps_work)
        u_norm = _safe_l2_norm(safe_u, keepdim=True)
        # Geodesic step angle psi = sqrt(c) * lambda_x * ||u|| = 2 * sqrt(c) * ||u|| / s_x.
        psi = (2.0 * self._sqrt_c / s_x) * u_norm
        small = psi < 1e-2

        # Small-step branch: smooth polynomial in u (zero division by ||u||, exact 2nd-order grad at u=0!).
        # x (+) w with w = (tanh(psi/2) / (psi/2)) * (u / s_x).
        half_psi_sq = 0.25 * psi * psi
        safe_hsq = torch.where(small, half_psi_sq, torch.zeros_like(half_psi_sq))
        tanh_over_h = (
            1.0
            - safe_hsq / 3.0
            + (2.0 / 15.0) * (safe_hsq * safe_hsq)
            - (17.0 / 315.0) * (safe_hsq * safe_hsq * safe_hsq)
        )
        w_small = (tanh_over_h / s_x) * torch.where(
            small, safe_u, torch.zeros_like(safe_u)
        )
        xw = (safe_x * w_small).sum(dim=-1, keepdim=True)
        w_sq = (w_small * w_small).sum(dim=-1, keepdim=True)
        # Cancellation-free Möbius denominator: (1 - c||x||^2)(1 - c||w||^2) + c||x + w||^2.
        s_w = (1.0 - self.c * w_sq).clamp_min(eps_work)
        den_s = (
            s_x * s_w + self.c * (safe_x + w_small).square().sum(dim=-1, keepdim=True)
        ).clamp_min(eps_work)
        y_small = (
            (1.0 + 2.0 * self.c * xw + self.c * w_sq) * safe_x + s_x * w_small
        ) / den_s

        # General & large-step branch: exact cancellation-free normalized hyperboloid exponential!
        # Let x_tilde = sqrt(c)*x, a = x_tilde + u_hat, b = x_tilde - u_hat, e2 = exp(-2*psi).
        safe_unorm = torch.where(small, torch.ones_like(u_norm), u_norm)
        u_hat = torch.where(small, torch.zeros_like(safe_u), safe_u / safe_unorm)
        x_tilde = self._sqrt_c * safe_x
        a = x_tilde + u_hat
        b = x_tilde - u_hat
        a_sq = (a * a).sum(dim=-1, keepdim=True)
        b_sq = (b * b).sum(dim=-1, keepdim=True)
        safe_psi = torch.where(small, torch.zeros_like(psi), psi)
        e1 = torch.exp(-safe_psi)
        e2 = torch.exp(-2.0 * safe_psi)
        q0_tilde = a_sq + e2 * b_sq
        den_l = (2.0 * s_x * e1 + q0_tilde).clamp_min(
            float(torch.finfo(acc_dtype).tiny)
        )
        num_l = q0_tilde * x_tilde + s_x * (a + e2 * b)
        y_large = num_l / (self._sqrt_c * den_l)

        y = torch.where(small, y_small, y_large)
        y = self._clamp_ball_acc(y, out_dtype)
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
            Tensor: Tangent vector in :math:`T_x \\mathbb{B}_c^d` satisfying
            :math:`\\exp_x^c(\\log_x^c(y)) = y`.
        """
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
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
        s_x = _conformal_denom(safe_x, self.c, self._sqrt_c, eps_work)
        s_y = _conformal_denom(safe_y, self.c, self._sqrt_c, eps_work)
        diff = safe_y - safe_x
        # Use direct sum-of-squares for smooth exact 2nd-order Hessians at x == y (no sqrt(0)),
        # while staying cancellation-free near the boundary via s_x * s_y!
        diff_sq = (diff * diff).sum(dim=-1, keepdim=True)
        u_sq = (self.c * diff_sq) / (s_x * s_y)
        # theta / sinh(theta) = (asinh(u) / u) / sqrt(1 + u^2) — smooth at u=0, overflow-free for large u!
        huge_u = u_sq > 1e30
        safe_u_sq = torch.where(huge_u, torch.ones_like(u_sq), u_sq)
        u_hi = (self._sqrt_c * _safe_l2_norm(diff, keepdim=True)) / torch.sqrt(
            s_x * s_y
        )
        denom_hypot = torch.where(
            huge_u,
            torch.hypot(torch.ones_like(u_hi), u_hi),
            torch.sqrt(1.0 + safe_u_sq),
        )
        ratio = _asinh_over_x(u_sq) / denom_hypot
        # Exact tangent direction: (s_x * (y - x) - c * ||y - x||^2 * x) / s_y.
        tang = (s_x * diff - (self.c * diff_sq) * safe_x) / s_y
        out = ratio * tang
        out = torch.where(non_finite, torch.full_like(out, float("nan")), out)
        return out.to(dtype=out_dtype)

    def _base_dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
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
        s_x = _conformal_denom(safe_x, self.c, self._sqrt_c, eps_work)
        s_y = _conformal_denom(safe_y, self.c, self._sqrt_c, eps_work)
        diff = safe_y - safe_x
        diff_sq = (diff * diff).sum(dim=-1, keepdim=True)
        denom_sqrt = torch.sqrt(s_x * s_y)
        u_sq = (self.c * diff_sq) / (s_x * s_y)
        # ||comp||_2 = 2 * asinh(u) / sqrt(c) = d_c(x, y), smooth at x == y!
        comp = (2.0 * _asinh_over_x(u_sq) / denom_sqrt) * diff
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

        Uses normalized symmetric hyperboloid SLERP so near-boundary antipodal
        pairs and large ``|alpha_t|`` stay overflow-free, cancellation-free,
        strictly inside :math:`\\mathbb{B}_c^d`, and satisfy exact constant
        Riemannian speed :math:`\\lambda_{x_t}^c \\|\\dot{x}_t\\|_2 = |\\dot{\\alpha}_t| d_c(x_0, x_1)`.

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
        if type(self) is not PoincareBall:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        base_dtype = _promoted_float_dtype(x_0, x_1)
        coeff_dtype = _promoted_float_dtype(alpha_t, d_alpha_t)
        out_dtype = _promoted_float_dtype(
            torch.empty((), dtype=base_dtype), torch.empty((), dtype=coeff_dtype)
        )
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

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

        eps_work = 1e-14 if acc_dtype == torch.float64 else 1e-7
        s0 = _conformal_denom(safe_x0, self.c, self._sqrt_c, eps_work)
        s1 = _conformal_denom(safe_x1, self.c, self._sqrt_c, eps_work)

        # Lift to hyperboloid H_c^d: (p0, p_vec) and (q0, q_vec), where sqrt(c)*p0 = (1+c||x0||^2)/s0.
        sqrt_c_p0 = (1.0 + self.c * (safe_x0 * safe_x0).sum(dim=-1, keepdim=True)) / s0
        p_vec = (2.0 / s0) * safe_x0
        sqrt_c_q0 = (1.0 + self.c * (safe_x1 * safe_x1).sum(dim=-1, keepdim=True)) / s1
        q_vec = (2.0 / s1) * safe_x1

        # Exact angle theta = sqrt(c) * d_c(x0, x1) = 2 * asinh(sqrt(c)||x0 - x1|| / sqrt(s0*s1)).
        # Compute u_sq and theta_sq directly from smooth sum-of-squares so 2nd derivatives
        # (Hessians) remain exact at coincident points x_0 == x_1 without sqrt(0) cutoff.
        diff01 = safe_x1 - safe_x0
        u_sq = self.c * (diff01 * diff01).sum(dim=-1, keepdim=True) / (s0 * s1)
        theta_sq = 4.0 * u_sq * _asinh_over_x(u_sq).square()
        diff_norm = _safe_l2_norm(diff01, keepdim=True)
        u = (self._sqrt_c * diff_norm) / torch.sqrt(s0 * s1)
        theta = 2.0 * torch.asinh(u)
        u0 = (1.0 - safe_a) * theta
        u1 = safe_a * theta
        m_max = torch.maximum(theta, torch.maximum(u0.abs(), u1.abs()))
        # Require ALL THREE arguments (theta, |u0|, |u1|) to be small before using the polynomial branch!
        small = m_max < 1e-2

        # Small-angle branch: divide by theta cleanly with even Taylor series in theta^2 (smooth at x0 == x1!).
        safe_th_s = torch.where(small, theta_sq, torch.zeros_like(theta_sq))
        safe_u0_sq = torch.where(
            small, (1.0 - safe_a).square() * theta_sq, torch.zeros_like(theta_sq)
        )
        safe_u1_sq = torch.where(
            small, safe_a.square() * theta_sq, torch.zeros_like(theta_sq)
        )
        a0_s = (1.0 - safe_a) * _sinh_over_x(safe_u0_sq)
        a1_s = safe_a * _sinh_over_x(safe_u1_sq)
        d_s = _sinh_over_x(safe_th_s)
        b0_s = -_cosh_series(safe_u0_sq)
        b1_s = _cosh_series(safe_u1_sq)

        # General branch: signed scaled sinh(u) * exp(-M) = 0.5*(exp(u - M) - exp(-u - M))
        # has exact non-zero derivative at u = 0 (both endpoints t = 0 and t = 1!) and zero overflow.
        safe_m = torch.where(small, torch.ones_like(m_max), m_max)
        safe_th = torch.where(small, torch.ones_like(theta), theta)
        safe_u0 = torch.where(small, torch.zeros_like(u0), u0)
        safe_u1 = torch.where(small, torch.zeros_like(u1), u1)

        a0_l = 0.5 * (torch.exp(safe_u0 - safe_m) - torch.exp(-safe_u0 - safe_m))
        a1_l = 0.5 * (torch.exp(safe_u1 - safe_m) - torch.exp(-safe_u1 - safe_m))
        # Cancellation-free exp(-M) * sinh(theta) = exp(theta - M) * (-0.5 * expm1(-2*theta)).
        d_l = torch.exp(safe_th - safe_m) * (-0.5 * torch.expm1(-2.0 * safe_th))
        b0_l = -0.5 * (torch.exp(safe_u0 - safe_m) + torch.exp(-safe_u0 - safe_m))
        b1_l = 0.5 * (torch.exp(safe_u1 - safe_m) + torch.exp(-safe_u1 - safe_m))

        a0 = torch.where(small, a0_s, a0_l)
        a1 = torch.where(small, a1_s, a1_l)
        d_w = torch.where(small, d_s, d_l)
        b0 = torch.where(small, b0_s, b0_l)
        b1 = torch.where(small, b1_s, b1_l)
        vel_scale = torch.where(small, safe_da, safe_da * safe_th)

        num = a0 * p_vec + a1 * q_vec
        den = (d_w + a0 * sqrt_c_p0 + a1 * sqrt_c_q0).clamp_min(
            float(torch.finfo(acc_dtype).tiny)
        )
        d_num = vel_scale * (b0 * p_vec + b1 * q_vec)
        d_den = vel_scale * (b0 * sqrt_c_p0 + b1 * sqrt_c_q0)

        x_t = self._clamp_ball_acc(num / den, out_dtype)
        dx_t = (d_num * den - num * d_den) / (den * den)

        x_t = torch.where(nf_pos, torch.full_like(x_t, float("nan")), x_t)
        dx_t = torch.where(nf_vel, torch.full_like(dx_t, float("nan")), dx_t)
        return x_t.to(dtype=out_dtype), dx_t.to(dtype=out_dtype)
