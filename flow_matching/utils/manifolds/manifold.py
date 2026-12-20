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
    if x.dtype.is_complex or y.dtype.is_complex:
        raise TypeError("Manifold.dist does not support complex tensors.")
    out_dtype = torch.promote_types(x.dtype, y.dtype)
    if not out_dtype.is_floating_point:
        return torch.get_default_dtype()
    return out_dtype


class _SafeL2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v: Tensor) -> Tensor:  # type: ignore[override]
        max_abs = v.abs().amax(dim=-1, keepdim=True)
        is_finite_nz = (max_abs > 0) & torch.isfinite(max_abs)
        safe_scale = torch.where(is_finite_nz, max_abs, torch.ones_like(max_abs))
        scaled = v / safe_scale
        sq = scaled.square().sum(dim=-1)
        max_out = max_abs.squeeze(-1)
        has_nan = torch.isnan(v).any(dim=-1)
        is_inf = torch.isinf(max_out) & ~has_nan
        has_sq = (sq > 0) & ~is_inf & ~has_nan
        safe_sq = torch.where(has_sq, sq, torch.ones_like(sq))
        finite_norm = torch.where(
            has_sq, max_out * torch.sqrt(safe_sq), torch.zeros_like(sq)
        )
        out = torch.where(is_inf, max_out, finite_norm)
        out = torch.where(has_nan, torch.full_like(out, float("nan")), out)
        ctx.save_for_backward(v, safe_scale, has_sq, is_inf, has_nan)
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:  # type: ignore[override]
        v, safe_scale, has_sq, is_inf, has_nan = ctx.saved_tensors
        # Compute unit direction u / ||u|| in [-1, 1] directly so grad_output is
        # never multiplied by safe_scale before dividing back down (preventing
        # intermediate overflow on large-scale losses while keeping 2nd-order
        # autograd / Hessians smooth and exact).
        has_sq_u = has_sq.unsqueeze(-1)
        u = v / safe_scale
        sq = u.square().sum(dim=-1, keepdim=True)
        safe_sq = torch.where(has_sq_u, sq, torch.ones_like(sq))
        unit = torch.where(has_sq_u, u / torch.sqrt(safe_sq), torch.zeros_like(u))
        grad_v = grad_output.unsqueeze(-1) * unit
        non_finite = (is_inf | has_nan).unsqueeze(-1)
        return torch.where(non_finite, torch.full_like(grad_v, float("nan")), grad_v)


def _safe_l2_norm(v: Tensor, *, keepdim: bool = False) -> Tensor:
    """Overflow-, underflow-, and zero-gradient-safe L2 norm along the last axis."""
    out: Tensor = _SafeL2NormFn.apply(v)  # type: ignore[assignment]
    return out.unsqueeze(-1) if keepdim else out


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
        return self.logmap(x, y)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute geodesic distance :math:`d(x, y)` on the manifold.

        The default implementation computes :math:`\|\log_x(y)\|_2` in at least
        ``float32`` precision with finite gradients at ``x == y``. Subclasses
        whose logarithmic map is non-unique on a cut locus (such as
        :class:`Sphere` or :class:`ProductManifold`) override this method.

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
        return super()._dist_components(x, y)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        if type(self).logmap is Euclidean.logmap and (
            not x.is_floating_point() or not y.is_floating_point()
        ):
            diff = self._dist_components(x, y)
            return _safe_l2_norm(diff, keepdim=keepdim).to(dtype=out_dtype)
        return super().dist(x, y, keepdim=keepdim)
