# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import abc

import torch
import torch.nn as nn
from torch import Tensor


def _split_int_exact(z: Tensor) -> tuple[Tensor, Tensor]:
    """Split any integer tensor into exact float64 (hi, lo) parts with hi + lo == z."""
    if hasattr(torch, "uint64") and z.dtype == torch.uint64:
        s = z.to(dtype=torch.int64)
        s_hi_i = (s >> 11) << 11
        hi = s_hi_i.to(dtype=torch.float64)
        hi = torch.where(s < 0, hi + float(1 << 64), hi)
        lo = (s - s_hi_i).to(dtype=torch.float64)
        return hi, lo
    z_i = z.to(dtype=torch.int64)
    z_hi_i = (z_i >> 11) << 11
    return z_hi_i.to(dtype=torch.float64), (z_i - z_hi_i).to(dtype=torch.float64)


def _exact_int_diff_to_float64(x: Tensor, y: Tensor) -> Tensor:
    """Compute exact (y - x) in float64 for any pair of integer tensors."""
    x_hi, x_lo = _split_int_exact(x)
    y_hi, y_lo = _split_int_exact(y)
    return (y_hi - x_hi) + (y_lo - x_lo)


def _exact_mixed_diff_to_float64(x: Tensor, y: Tensor) -> Tensor:
    """Compute (y - x) in float64 preserving 64-bit integer low bits and float grads."""
    if not x.is_floating_point():
        x_hi, x_lo = _split_int_exact(x)
        return (y.to(dtype=torch.float64) - x_hi) - x_lo
    y_hi, y_lo = _split_int_exact(y)
    return (y_hi - x.to(dtype=torch.float64)) + y_lo


def _promoted_float_dtype(x: Tensor, y: Tensor) -> torch.dtype:
    """Pure-Python real-to-float dtype promotion (avoids torch.promote_types Dynamo breaks)."""
    dx, dy = x.dtype, y.dtype
    if dx.is_complex or dy.is_complex:
        raise TypeError("Manifold operations do not support complex tensors.")
    if dx == dy:
        return dx if dx.is_floating_point else torch.get_default_dtype()
    if not dx.is_floating_point and not dy.is_floating_point:
        return torch.get_default_dtype()
    if not dx.is_floating_point:
        return dy
    if not dy.is_floating_point:
        return dx
    if dx == torch.float64 or dy == torch.float64:
        return torch.float64
    return torch.float32


def _safe_l2_norm_in_dtype(
    v: Tensor, work_dtype: torch.dtype, *, keepdim: bool = False
) -> Tensor:
    orig_dtype = v.dtype
    if v.shape[-1] == 0:
        out_shape = v.shape[:-1] + (1,) if keepdim else v.shape[:-1]
        return torch.zeros(out_shape, device=v.device, dtype=orig_dtype)
    v_w = v.to(dtype=work_dtype) if orig_dtype != work_dtype else v
    has_nan = torch.isnan(v_w).any(dim=-1, keepdim=True)
    is_inf_row = torch.isinf(v_w).any(dim=-1, keepdim=True) & ~has_nan
    finite_row = ~(has_nan | is_inf_row)
    safe_v = torch.where(finite_row, v_w, torch.zeros_like(v_w))

    max_abs = safe_v.abs().amax(dim=-1, keepdim=True)
    huge_thresh = 1e150 if work_dtype == torch.float64 else 1e18
    tiny_thresh = 1e-150 if work_dtype == torch.float64 else 1e-18
    sqrt_dim = v_w.shape[-1] ** 0.5
    is_huge = max_abs > (huge_thresh / sqrt_dim)
    is_tiny = (max_abs > 0) & (max_abs < tiny_thresh)
    dim_scale = sqrt_dim / huge_thresh
    max_det = max_abs.detach()
    safe_huge_sqrt = torch.maximum(
        torch.sqrt(torch.where(is_huge, max_det, torch.ones_like(max_abs))),
        max_det * dim_scale,
    )
    safe_scale = torch.where(
        is_huge,
        safe_huge_sqrt,
        torch.where(is_tiny, max_det, torch.ones_like(max_abs)),
    )
    scaled = safe_v / safe_scale
    sq = scaled.square().sum(dim=-1, keepdim=keepdim)
    scale_out = safe_scale if keepdim else safe_scale.squeeze(-1)
    has_nan_out = has_nan if keepdim else has_nan.squeeze(-1)
    is_inf_out = is_inf_row if keepdim else is_inf_row.squeeze(-1)
    has_sq = sq > 0
    safe_sq = torch.where(has_sq, sq, torch.ones_like(sq))
    finite_norm = torch.where(
        has_sq, scale_out * torch.sqrt(safe_sq), torch.zeros_like(sq)
    )
    out = torch.where(
        is_inf_out, torch.full_like(finite_norm, float("inf")), finite_norm
    )
    out = torch.where(has_nan_out, torch.full_like(out, float("nan")), out)
    return out.to(dtype=orig_dtype) if orig_dtype != work_dtype else out


def _safe_l2_norm(v: Tensor, *, keepdim: bool = False) -> Tensor:
    """Overflow-, underflow-, and zero-gradient-safe L2 norm along the last axis.

    Uses pure PyTorch ops (compatible with ``torch.func`` transforms and
    ``torch.compile(..., fullgraph=True)``) in ``float64`` (falling back to
    ``float32`` on MPS for non-float64 inputs). Width-aware ``sqrt(max_abs)``
    scaling keeps both forward squaring and quadratic-loss backward products
    finite across wide vectors, while non-finite rows are sanitized before
    division so unselected ``inf``/``NaN`` batch rows never leak ``NaN`` grads.
    """
    work_dtype = (
        torch.float64
        if (v.dtype == torch.float64 or v.device.type != "mps")
        else torch.float32
    )
    return _safe_l2_norm_in_dtype(v, work_dtype, keepdim=keepdim)


class Manifold(nn.Module, metaclass=abc.ABCMeta):
    """A manifold class that contains projection operations and logarithm and exponential maps."""

    @abc.abstractmethod
    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Computes exponential map :math:`\exp_x(u)`.

        Args:
            x (Tensor): point on the manifold
            u (Tensor): tangent vector at point :math:`x`

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: transported point
        """
        raise NotImplementedError

    @abc.abstractmethod
    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Computes logarithmic map :math:`\log_x(y)`.

        Args:
            x (Tensor): point on the manifold
            y (Tensor): point on the manifold

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: tangent vector at point :math:`x`
        """
        raise NotImplementedError

    @abc.abstractmethod
    def projx(self, x: Tensor) -> Tensor:
        """Project point :math:`x` on the manifold.

        Args:
            x (Tensor): point to be projected

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: projected point on the manifold
        """
        raise NotImplementedError

    @abc.abstractmethod
    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project vector :math:`u` on a tangent space for :math:`x`.

        Args:
            x (Tensor): point on the manifold
            u (Tensor): vector to be projected

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: projected tangent vector
        """
        raise NotImplementedError

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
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
        safe_x = torch.where(torch.isfinite(x_acc), x_acc, torch.ones_like(x_acc))
        safe_y = torch.where(non_finite, safe_x, y_acc)
        u = self.logmap(safe_x, safe_y)
        return torch.where(non_finite, torch.full_like(u, float("nan")), u)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute geodesic distance :math:`d(x, y)` on the manifold.

        The default implementation computes the ambient L2 norm
        :math:`\|\log_x(y)\|_2` (exact for manifolds equipped with the metric
        induced by the ambient inner product) in at least ``float32`` precision
        with finite gradients at ``x == y``. Subclasses with a non-ambient metric
        or a non-unique logarithmic map on a cut locus (such as :class:`Sphere`
        or :class:`ProductManifold`) should override this method.

        Args:
            x (Tensor): Point on the manifold with shape ``(..., D)``.
            y (Tensor): Point on the manifold with shape ``(..., D)``.
            keepdim (bool): Whether to keep the reduced last dimension of size 1.
                Defaults to False.

        Returns:
            Tensor: Geodesic distances with promoted floating-point dtype.
        """
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64
            or not (x.is_floating_point() and y.is_floating_point())
            else torch.float32
        )
        x_acc = x.to(dtype=acc_dtype)
        y_acc = y.to(dtype=acc_dtype)
        components = self._dist_components(x_acc, y_acc)
        return _safe_l2_norm(components, keepdim=keepdim).to(dtype=out_dtype)


class Euclidean(Manifold):
    """The Euclidean manifold."""

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        return x + u

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        return y - x

    def projx(self, x: Tensor) -> Tensor:
        return x

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        if type(self).logmap is Euclidean.logmap:
            if not x.is_floating_point() and not y.is_floating_point():
                return _exact_int_diff_to_float64(x, y)
            if not x.is_floating_point() or not y.is_floating_point():
                return _exact_mixed_diff_to_float64(x, y)
            out_dtype = _promoted_float_dtype(x, y)
            acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
            return y.to(dtype=acc_dtype) - x.to(dtype=acc_dtype)
        return super()._dist_components(x, y)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        if type(self).logmap is Euclidean.logmap and (
            not x.is_floating_point() or not y.is_floating_point()
        ):
            diff = self._dist_components(x, y)
            return _safe_l2_norm(diff, keepdim=keepdim).to(dtype=out_dtype)
        return super().dist(x, y, keepdim=keepdim)
