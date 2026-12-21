# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing import Any, Tuple, Union

import torch

from torch import Tensor


class _InvalidSchedulerArgument(ValueError, AssertionError):
    """Validation error compatible with both ``ValueError`` and ``AssertionError``."""


_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)


def _is_compiling() -> bool:
    if _TORCH_IS_COMPILING is not None:
        return bool(_TORCH_IS_COMPILING())
    return "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()


def _has_forward_ad_or_functorch(x: Tensor) -> bool:
    return (
        torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
    )


def _has_nested_forward_ad(x: Tensor) -> bool:
    """Return True when two or more forward-AD / jacfwd levels are active on ``x``."""
    if torch.autograd.forward_ad.unpack_dual(x).tangent is None:
        return False
    count = 0
    cur = x
    while torch._C._functorch.is_functorch_wrapped_tensor(cur):
        if torch._C._functorch.is_gradtrackingtensor(cur):
            count += 1
            if count >= 2:
                return True
        cur = torch._C._functorch.get_unwrapped(cur)
    # Also check nested native torch.autograd.forward_ad.dual_level() wrappers.
    primal, tangent = torch.autograd.forward_ad.unpack_dual(cur)
    if tangent is not None:
        count += 1
        if (
            count >= 2
            or torch.autograd.forward_ad.unpack_dual(primal).tangent is not None
        ):
            return True
    return False


class _ZeroSafePowFn(torch.autograd.Function):
    """``x ** p`` (``0 < p < 1``) isolating zero cotangents while keeping ``+inf`` on active ``x == 0`` rows."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor, p: float) -> Tensor:
        return torch.pow(x, p)

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        x, p = inputs
        ctx.p = p
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Tensor, None]:
        (x,) = ctx.saved_tensors
        p: float = ctx.p
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        d_fin = p * torch.pow(safe_x, p - 1.0)
        g_zero = torch.where(
            grad_output == 0,
            torch.zeros_like(grad_output),
            torch.copysign(torch.full_like(grad_output, float("inf")), grad_output * p),
        )
        return torch.where(is_zero, g_zero, grad_output * d_fin), None


class _ZeroSafePowJvpFn(_ZeroSafePowFn):
    @staticmethod
    def jvp(ctx: Any, x_t: Tensor, p_t: Any) -> Tensor:
        (x,) = ctx.saved_tensors
        p: float = ctx.p
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        d_fin = p * torch.pow(safe_x, p - 1.0)
        j_zero = torch.where(
            x_t == 0,
            torch.zeros_like(x_t),
            torch.copysign(torch.full_like(x_t, float("inf")), x_t * p),
        )
        return torch.where(is_zero, j_zero, x_t * d_fin)


def _zero_safe_pow(x: Tensor, p: float) -> Tensor:
    if not x.dtype.is_floating_point:
        return torch.pow(x, p)
    if _is_compiling() or _has_nested_forward_ad(x):
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        return torch.where(is_zero, torch.zeros_like(safe_x), torch.pow(safe_x, p))
    fn = _ZeroSafePowJvpFn if _has_forward_ad_or_functorch(x) else _ZeroSafePowFn
    return fn.apply(x, p)  # type: ignore[return-value]


class _ZeroSafeNegPowFn(torch.autograd.Function):
    """``c * x ** p`` (``p < 0``) isolating zero cotangents while keeping ``+-inf`` on active ``x == 0`` rows."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor, c: float, p: float) -> Tensor:
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        return torch.where(
            is_zero,
            torch.copysign(
                torch.full_like(safe_x, float("inf")), torch.full_like(safe_x, c)
            ),
            c * torch.pow(safe_x, p),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        x, c, p = inputs
        ctx.c = c
        ctx.p = p
        ctx.save_for_backward(x)
        ctx.save_for_forward(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Tensor, None, None]:
        (x,) = ctx.saved_tensors
        c: float = ctx.c
        p: float = ctx.p
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        d_fin = (c * p) * torch.pow(safe_x, p - 1.0)
        g_zero = torch.where(
            grad_output == 0,
            torch.zeros_like(grad_output),
            torch.copysign(
                torch.full_like(grad_output, float("inf")), grad_output * (c * p)
            ),
        )
        return torch.where(is_zero, g_zero, grad_output * d_fin), None, None


class _ZeroSafeNegPowJvpFn(_ZeroSafeNegPowFn):
    @staticmethod
    def jvp(ctx: Any, x_t: Tensor, c_t: Any, p_t: Any) -> Tensor:
        (x,) = ctx.saved_tensors
        c: float = ctx.c
        p: float = ctx.p
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        d_fin = (c * p) * torch.pow(safe_x, p - 1.0)
        j_zero = torch.where(
            x_t == 0,
            torch.zeros_like(x_t),
            torch.copysign(torch.full_like(x_t, float("inf")), x_t * (c * p)),
        )
        return torch.where(is_zero, j_zero, x_t * d_fin)


def _zero_safe_neg_pow(x: Tensor, c: float, p: float) -> Tensor:
    if not x.dtype.is_floating_point:
        return c * torch.pow(x, p)
    if _is_compiling() or _has_nested_forward_ad(x):
        is_zero = x == 0
        safe_x = torch.where(is_zero, torch.ones_like(x), x)
        return torch.where(
            is_zero,
            torch.copysign(
                torch.full_like(safe_x, float("inf")), torch.full_like(safe_x, c)
            ),
            c * torch.pow(safe_x, p),
        )
    fn = _ZeroSafeNegPowJvpFn if _has_forward_ad_or_functorch(x) else _ZeroSafeNegPowFn
    return fn.apply(x, c, p)  # type: ignore[return-value]


def _vp_t_and_dt(t: Tensor, b: float, B: float) -> Tuple[Tensor, Tensor]:
    one_minus_t = 1.0 - t
    if B < b:
        T = 0.5 * one_minus_t * (b * (1.0 + t) + B * one_minus_t)
    else:
        T = 0.5 * one_minus_t**2 * (B - b) + one_minus_t * b
    dT = -one_minus_t * (B - b) - b
    return T, dT


class _VPSigmaFn(torch.autograd.Function):
    """VP ``sigma_t = sqrt(-expm1(-T(t)))`` with exact ``-inf`` active and ``0.0`` unselected derivatives at ``t == 1``."""

    generate_vmap_rule = True

    @staticmethod
    def forward(t: Tensor, b: float, B: float) -> Tensor:
        T, _ = _vp_t_and_dt(t, b, B)
        return torch.sqrt(-torch.expm1(-T))

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        t, b, B = inputs
        ctx.b = b
        ctx.B = B
        ctx.save_for_backward(t, output)
        ctx.save_for_forward(t, output)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Tensor, None, None]:
        t, y = ctx.saved_tensors
        T, dT = _vp_t_and_dt(t, ctx.b, ctx.B)
        is_zero = y == 0
        safe_y = torch.where(is_zero, torch.ones_like(y), y)
        d_fin = 0.5 * dT * torch.exp(-T) / safe_y
        g_zero = torch.where(
            grad_output == 0,
            torch.zeros_like(grad_output),
            torch.copysign(
                torch.full_like(grad_output, float("inf")), grad_output * dT
            ),
        )
        return torch.where(is_zero, g_zero, grad_output * d_fin), None, None


class _VPSigmaJvpFn(_VPSigmaFn):
    @staticmethod
    def jvp(ctx: Any, t_t: Tensor, b_t: Any, B_t: Any) -> Tensor:
        t, y = ctx.saved_tensors
        T, dT = _vp_t_and_dt(t, ctx.b, ctx.B)
        is_zero = y == 0
        safe_y = torch.where(is_zero, torch.ones_like(y), y)
        d_fin = 0.5 * dT * torch.exp(-T) / safe_y
        j_zero = torch.where(
            t_t == 0,
            torch.zeros_like(t_t),
            torch.copysign(torch.full_like(t_t, float("inf")), t_t * dT),
        )
        return torch.where(is_zero, j_zero, t_t * d_fin)


class _VPDSigmaFn(torch.autograd.Function):
    """VP ``d_sigma_t`` with exact ``-inf`` active and ``0.0`` unselected derivatives at ``t == 1``."""

    generate_vmap_rule = True

    @staticmethod
    def forward(t: Tensor, b: float, B: float) -> Tensor:
        T, dT = _vp_t_and_dt(t, b, B)
        variance = -torch.expm1(-T)
        is_zero = variance == 0
        safe_v = torch.where(is_zero, torch.ones_like(variance), variance)
        return torch.where(
            is_zero,
            torch.where(
                dT == 0,
                torch.full_like(safe_v, float("nan")),
                torch.copysign(torch.full_like(safe_v, float("inf")), dT),
            ),
            0.5 * dT * torch.exp(-T) * torch.rsqrt(safe_v),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        t, b, B = inputs
        ctx.b = b
        ctx.B = B
        ctx.save_for_backward(t)
        ctx.save_for_forward(t)

    @staticmethod
    def _d2_sigma(t: Tensor, b: float, B: float) -> Tuple[Tensor, Tensor]:
        work_dtype = (
            torch.float32 if t.dtype in (torch.float16, torch.bfloat16) else t.dtype
        )
        t_w = t.to(dtype=work_dtype)
        T, dT = _vp_t_and_dt(t_w, b, B)
        variance = -torch.expm1(-T)
        is_zero = variance == 0
        safe_v = torch.where(is_zero, torch.ones_like(variance), variance)
        exp_mT = torch.exp(-T)
        inv_sqrt = torch.rsqrt(safe_v)
        d2T = B - b
        d_fin = (
            0.5
            * exp_mT
            * inv_sqrt
            * ((d2T - dT * dT) - 0.5 * (dT * dT) * exp_mT / safe_v)
        )
        return is_zero, d_fin

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Tensor, None, None]:
        t = ctx.saved_tensors[0]
        is_zero, d_fin = _VPDSigmaFn._d2_sigma(t, ctx.b, ctx.B)
        g_w = grad_output.to(dtype=d_fin.dtype)
        g_zero = torch.where(
            g_w == 0,
            torch.zeros_like(g_w),
            torch.copysign(torch.full_like(g_w, float("inf")), -g_w),
        )
        return torch.where(is_zero, g_zero, g_w * d_fin).to(dtype=t.dtype), None, None


class _VPDSigmaJvpFn(_VPDSigmaFn):
    @staticmethod
    def jvp(ctx: Any, t_t: Tensor, b_t: Any, B_t: Any) -> Tensor:
        t = ctx.saved_tensors[0]
        is_zero, d_fin = _VPDSigmaFn._d2_sigma(t, ctx.b, ctx.B)
        v_w = t_t.to(dtype=d_fin.dtype)
        j_zero = torch.where(
            v_w == 0,
            torch.zeros_like(v_w),
            torch.copysign(torch.full_like(v_w, float("inf")), -v_w),
        )
        return torch.where(is_zero, j_zero, v_w * d_fin).to(dtype=t.dtype)


def _vp_sigma_and_dsigma(t: Tensor, b: float, B: float) -> Tuple[Tensor, Tensor]:
    if not t.dtype.is_floating_point:
        T, dT = _vp_t_and_dt(t, b, B)
        variance = -torch.expm1(-T)
        sigma = torch.sqrt(variance)
        return sigma, 0.5 * dT * torch.exp(-T) / sigma
    if _is_compiling() or _has_nested_forward_ad(t):
        T, dT = _vp_t_and_dt(t, b, B)
        variance = -torch.expm1(-T)
        is_zero = variance == 0
        safe_v = torch.where(is_zero, torch.ones_like(variance), variance)
        sqrt_v = torch.sqrt(safe_v)
        sigma = torch.where(is_zero, torch.zeros_like(sqrt_v), sqrt_v)
        dsigma = torch.where(
            is_zero,
            torch.copysign(torch.full_like(sqrt_v, float("inf")), dT),
            0.5 * dT * torch.exp(-T) / sqrt_v,
        )
        return sigma, dsigma
    has_jvp = _has_forward_ad_or_functorch(t)
    sig_fn = _VPSigmaJvpFn if has_jvp else _VPSigmaFn
    dsig_fn = _VPDSigmaJvpFn if has_jvp else _VPDSigmaFn
    return (
        sig_fn.apply(t, b, B),  # type: ignore[return-value]
        dsig_fn.apply(t, b, B),  # type: ignore[return-value]
    )


class _LinearVPSigmaFn(torch.autograd.Function):
    """``sqrt(1 - t^2)`` with accurate endpoints, zero-cotangent isolation, and exact ``+-inf`` active derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def forward(t: Tensor) -> Tensor:
        one_minus_t2 = torch.where(t.abs() < 0.5, 1.0 - t * t, (1.0 - t) * (1.0 + t))
        return torch.sqrt(one_minus_t2)

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        (t,) = inputs
        ctx.save_for_backward(t, output)
        ctx.save_for_forward(t, output)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        t, y = ctx.saved_tensors
        is_zero = y == 0
        safe_y = torch.where(is_zero, torch.ones_like(y), y)
        g_fin = grad_output * (-t / safe_y)
        g_zero = torch.where(
            grad_output == 0,
            torch.zeros_like(grad_output),
            torch.copysign(
                torch.full_like(grad_output, float("inf")), -grad_output * t
            ),
        )
        return torch.where(is_zero, g_zero, g_fin)


class _LinearVPSigmaJvpFn(_LinearVPSigmaFn):
    @staticmethod
    def jvp(ctx: Any, t_t: Tensor) -> Tensor:
        t, y = ctx.saved_tensors
        is_zero = y == 0
        safe_y = torch.where(is_zero, torch.ones_like(y), y)
        j_fin = t_t * (-t / safe_y)
        j_zero = torch.where(
            t_t == 0,
            torch.zeros_like(t_t),
            torch.copysign(torch.full_like(t_t, float("inf")), -t_t * t),
        )
        return torch.where(is_zero, j_zero, j_fin)


class _LinearVPDSigmaFn(torch.autograd.Function):
    """``-t / sqrt(1 - t^2)`` with accurate endpoints, zero-cotangent isolation, and exact ``-inf`` active derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def forward(t: Tensor) -> Tensor:
        one_minus_t2 = torch.where(t.abs() < 0.5, 1.0 - t * t, (1.0 - t) * (1.0 + t))
        is_zero = one_minus_t2 == 0
        safe_u = torch.where(is_zero, torch.ones_like(one_minus_t2), one_minus_t2)
        return torch.where(
            is_zero,
            torch.copysign(torch.full_like(safe_u, float("inf")), -t),
            -t * torch.rsqrt(safe_u),
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tensor) -> None:
        (t,) = inputs
        ctx.save_for_backward(t)
        ctx.save_for_forward(t)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        (t,) = ctx.saved_tensors
        one_minus_t2 = torch.where(t.abs() < 0.5, 1.0 - t * t, (1.0 - t) * (1.0 + t))
        is_zero = one_minus_t2 == 0
        safe_u = torch.where(is_zero, torch.ones_like(one_minus_t2), one_minus_t2)
        d_fin = -(safe_u ** (-1.5))
        g_zero = torch.where(
            grad_output == 0,
            torch.zeros_like(grad_output),
            torch.copysign(torch.full_like(grad_output, float("inf")), -grad_output),
        )
        return torch.where(is_zero, g_zero, grad_output * d_fin)


class _LinearVPDSigmaJvpFn(_LinearVPDSigmaFn):
    @staticmethod
    def jvp(ctx: Any, t_t: Tensor) -> Tensor:
        (t,) = ctx.saved_tensors
        one_minus_t2 = torch.where(t.abs() < 0.5, 1.0 - t * t, (1.0 - t) * (1.0 + t))
        is_zero = one_minus_t2 == 0
        safe_u = torch.where(is_zero, torch.ones_like(one_minus_t2), one_minus_t2)
        d_fin = -(safe_u ** (-1.5))
        j_zero = torch.where(
            t_t == 0,
            torch.zeros_like(t_t),
            torch.copysign(torch.full_like(t_t, float("inf")), -t_t),
        )
        return torch.where(is_zero, j_zero, t_t * d_fin)


@dataclass
class SchedulerOutput:
    r"""Schedule coefficients and time derivatives evaluated at time :math:`t`.

    Attributes:
        alpha_t (Tensor): Signal coefficient :math:`\alpha_t`, shape (...).
        sigma_t (Tensor): Noise coefficient :math:`\sigma_t`, shape (...).
        d_alpha_t (Tensor): Time derivative :math:`\frac{\partial}{\partial t}\alpha_t`, shape (...).
        d_sigma_t (Tensor): Time derivative :math:`\frac{\partial}{\partial t}\sigma_t`, shape (...).

    """

    alpha_t: Tensor = field(metadata={"help": "alpha_t"})
    sigma_t: Tensor = field(metadata={"help": "sigma_t"})
    d_alpha_t: Tensor = field(metadata={"help": "Derivative of alpha_t."})
    d_sigma_t: Tensor = field(metadata={"help": "Derivative of sigma_t."})


class Scheduler(ABC):
    """Base Scheduler class."""

    @abstractmethod
    def __call__(self, t: Tensor) -> SchedulerOutput:
        r"""
        Args:
            t (Tensor): times in [0,1], shape (...).

        Returns:
            SchedulerOutput: :math:`\alpha_t,\sigma_t,\frac{\partial}{\partial t}\alpha_t,\frac{\partial}{\partial t}\sigma_t`
        """
        ...

    @abstractmethod
    def snr_inverse(self, snr: Tensor) -> Tensor:
        r"""
        Computes :math:`t` from the signal-to-noise ratio :math:`\frac{\alpha_t}{\sigma_t}`.

        Args:
            snr (Tensor): The signal-to-noise, shape (...)

        Returns:
            Tensor: t, shape (...)
        """
        ...


class ConvexScheduler(Scheduler):
    r"""Base class for convex schedulers where :math:`\alpha_t = \kappa_t` and :math:`\sigma_t = 1 - \kappa_t`.

    Convex schedulers satisfy :math:`\kappa_0 = 0` and :math:`\kappa_1 = 1` and are
    required by :class:`~flow_matching.path.MixtureDiscreteProbPath` and
    :class:`~flow_matching.path.GeodesicProbPath`.
    """

    @abstractmethod
    def __call__(self, t: Tensor) -> SchedulerOutput:
        r"""Scheduler for convex paths.

        Args:
            t (Tensor): times in [0,1], shape (...).

        Returns:
            SchedulerOutput: :math:`\alpha_t,\sigma_t,\frac{\partial}{\partial t}\alpha_t,\frac{\partial}{\partial t}\sigma_t`
        """
        ...

    @abstractmethod
    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        r"""
        Computes :math:`t` from :math:`\kappa_t`.

        Args:
            kappa (Tensor): :math:`\kappa`, shape (...)

        Returns:
            Tensor: t, shape (...)
        """
        ...

    def snr_inverse(self, snr: Tensor) -> Tensor:
        r"""
        Computes :math:`t` from the signal-to-noise ratio :math:`\frac{\alpha_t}{\sigma_t}`.

        Args:
            snr (Tensor): The signal-to-noise, shape (...)

        Returns:
            Tensor: t, shape (...)
        """
        is_pos_inf = torch.isposinf(snr)
        is_neg_inf = torch.isneginf(snr)
        is_neg_one = snr == -1.0
        singular = is_pos_inf | is_neg_inf | is_neg_one
        safe_snr = torch.where(singular, torch.zeros_like(snr), snr)
        # Promote float16/bfloat16 to float32 before computing snr / (1 + snr) so
        # interior large SNRs (e.g. fp16 4092, bf16 508) avoid premature 1 + snr
        # rounding to snr before division.
        if snr.dtype in (torch.float16, torch.bfloat16):
            safe_snr_f32 = safe_snr.to(dtype=torch.float32)
            ratio = (safe_snr_f32 / (1.0 + safe_snr_f32)).to(dtype=snr.dtype)
        else:
            ratio = safe_snr / (1.0 + safe_snr)
        kappa_t = torch.where(
            is_pos_inf | is_neg_inf,
            torch.ones_like(ratio),
            torch.where(is_neg_one, torch.full_like(ratio, float("-inf")), ratio),
        )

        return self.kappa_inverse(kappa=kappa_t)


class CondOTScheduler(ConvexScheduler):
    """CondOT Scheduler."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=1 - t,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-torch.ones_like(t),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class PolynomialConvexScheduler(ConvexScheduler):
    """Polynomial Scheduler."""

    def __init__(self, n: Union[float, int]) -> None:
        if isinstance(n, bool) or not isinstance(n, (float, int)):
            raise _InvalidSchedulerArgument(
                f"`n` must be a float or int. Got {type(n)=}."
            )
        try:
            n_finite = math.isfinite(n)
        except OverflowError as exc:
            raise _InvalidSchedulerArgument(
                f"`n` must be finite and positive. Got {n=}."
            ) from exc
        if not n_finite or not n > 0:
            raise _InvalidSchedulerArgument(
                f"`n` must be finite and positive. Got {n=}."
            )

        self.n = n

    def __call__(self, t: Tensor) -> SchedulerOutput:
        n = float(self.n)
        if 0.0 < n < 1.0:
            alpha_t = _zero_safe_pow(t, n)
            d_alpha_t = _zero_safe_neg_pow(t, n, n - 1.0)
        elif 1.0 < n < 2.0:
            alpha_t = t**self.n
            d_alpha_t = n * _zero_safe_pow(t, n - 1.0)
        else:
            alpha_t = t**n
            d_alpha_t = n * (t ** (n - 1.0))
        return SchedulerOutput(
            alpha_t=alpha_t,
            sigma_t=1 - alpha_t,
            d_alpha_t=d_alpha_t,
            d_sigma_t=-d_alpha_t,
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        inv_n = 1.0 / float(self.n)
        if 0.0 < inv_n < 1.0:
            return _zero_safe_pow(kappa, inv_n)
        return torch.pow(kappa, inv_n)

    def snr_inverse(self, snr: Tensor) -> Tensor:
        """
        Computes ``t`` from the signal-to-noise ratio ``snr``.

        For ``float16`` and ``bfloat16`` inputs, promotes through both
        ``snr / (1 + snr)`` and ``kappa_inverse`` in higher precision before
        casting back once so non-unit exponents (e.g. ``n < 1``) do not round
        interior SNRs prematurely to ``1.0``.

        Args:
            snr (Tensor): The signal-to-noise, shape (...).

        Returns:
            Tensor: The time t value, shape (...).
        """
        if snr.dtype in (torch.float16, torch.bfloat16):
            work_dtype = torch.float32 if snr.device.type == "mps" else torch.float64
            return super().snr_inverse(snr.to(dtype=work_dtype)).to(dtype=snr.dtype)
        return super().snr_inverse(snr)


class VPScheduler(Scheduler):
    """Variance Preserving Scheduler.

    Args:
        beta_min (float): Minimum noise rate parameter (must be real, finite,
            and non-negative).
        beta_max (float): Maximum noise rate parameter (must be real, finite,
            and non-negative, with ``beta_min + beta_max > 0``).

    Raises:
        TypeError: If ``beta_min`` or ``beta_max`` is a ``bool`` or not a real
            scalar (``numbers.Real``).
        ValueError: If ``beta_min`` or ``beta_max`` is non-finite, negative,
            or both are zero.
    """

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0) -> None:
        if isinstance(beta_min, bool) or not isinstance(beta_min, numbers.Real):
            raise TypeError(
                f"beta_min must be a real number, got {type(beta_min).__name__}."
            )
        if isinstance(beta_max, bool) or not isinstance(beta_max, numbers.Real):
            raise TypeError(
                f"beta_max must be a real number, got {type(beta_max).__name__}."
            )
        try:
            beta_min_f = float(beta_min)
            beta_max_f = float(beta_max)
        except OverflowError as exc:
            raise ValueError(
                f"beta_min and beta_max must be finite, got ({beta_min}, {beta_max})."
            ) from exc
        if not (math.isfinite(beta_min_f) and math.isfinite(beta_max_f)):
            raise ValueError(
                f"beta_min and beta_max must be finite, got ({beta_min}, {beta_max})."
            )
        if (
            beta_min < 0
            or beta_max < 0
            or beta_min_f < 0
            or beta_max_f < 0
            or beta_min_f + beta_max_f == 0
        ):
            raise ValueError(
                "Expected beta_min >= 0, beta_max >= 0 and beta_min + beta_max > 0, "
                f"got ({beta_min}, {beta_max})."
            )
        self.beta_min: float = beta_min_f
        self.beta_max: float = beta_max_f
        super().__init__()

    def __call__(self, t: Tensor) -> SchedulerOutput:
        b = self.beta_min
        B = self.beta_max
        if b == 0 and B > 0 and t.dtype != torch.bool and not t.dtype.is_complex:
            # Promote low-precision intermediates to >= float32 so scaled backward
            # passes and large beta_max do not overflow at t = 1.
            out_dtype = (
                t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
            )
            acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
            t_acc = t.to(dtype=acc_dtype)
            # Mask +/-inf and extreme finite times where exp(-0.5 * T) underflows
            # identically to 0 (T >= 1600, even in float64) before squaring so
            # unselected rows cannot overflow (1 - t) * B and leak NaN into
            # 1st/2nd-order backward or JVP.
            tail_thresh = (3200.0 / B) ** 0.5
            is_inf_t = torch.isinf(t_acc) | (torch.abs(t_acc - 1.0) >= tail_thresh)
            safe_t = torch.where(is_inf_t, torch.zeros_like(t_acc), t_acc)
            T = 0.5 * (1 - safe_t) ** 2 * B
            dT = -(1 - safe_t) * B
            variance = -torch.expm1(-T)
            # When beta_min == 0, T = 0.5 * B * (1 - t)^2, so the (1 - t) factor
            # cancels analytically and d_sigma_t -> -sqrt(B / 2) as t -> 1-.
            # For T < 1e-2, evaluate T / (1 - exp(-T)) via its 4th-order Taylor
            # polynomial (error < 3.4e-17) so first and second derivatives avoid
            # catastrophic cancellation; mask T == inf so exp(-inf) * sqrt(ratio)
            # stays 0 instead of 0 * inf = NaN.
            is_small = T < 1e-2
            is_inf_T = torch.isinf(T)
            safe_mask = is_small | is_inf_T
            small_T = torch.where(is_small, T, torch.zeros_like(T))
            poly = 1.0 + small_T * (
                0.5 + small_T * (1.0 / 12.0 - small_T * small_T / 720.0)
            )
            safe_T = torch.where(safe_mask, torch.ones_like(T), T)
            safe_variance = torch.where(safe_mask, torch.ones_like(variance), variance)
            ratio = torch.where(
                is_small,
                poly,
                torch.where(is_inf_T, torch.ones_like(T), safe_T / safe_variance),
            )
            abs_1mt = torch.where(safe_t > 1, safe_t - 1, 1 - safe_t)
            sign = torch.where(safe_t > 1, torch.ones_like(T), -torch.ones_like(T))
            sqrt_half_B = (0.5 * B) ** 0.5
            sigma_fin = torch.where(
                is_small,
                sqrt_half_B * abs_1mt * torch.rsqrt(poly),
                torch.sqrt(safe_variance),
            )
            d_sigma_fin = sign * sqrt_half_B * torch.exp(-T) * torch.sqrt(ratio)
            alpha_fin = torch.exp(-0.5 * T)
            safe_dT = torch.where(is_inf_T, torch.zeros_like(dT), dT)
            d_alpha_fin = -0.5 * safe_dT * alpha_fin

            alpha_t = torch.where(is_inf_t, torch.zeros_like(alpha_fin), alpha_fin)
            sigma_t = torch.where(is_inf_t, torch.ones_like(sigma_fin), sigma_fin)
            d_alpha_t = torch.where(
                is_inf_t, torch.zeros_like(d_alpha_fin), d_alpha_fin
            )
            d_sigma_t = torch.where(
                is_inf_t, torch.zeros_like(d_sigma_fin), d_sigma_fin
            )
            return SchedulerOutput(
                alpha_t=alpha_t.to(dtype=out_dtype),
                sigma_t=sigma_t.to(dtype=out_dtype),
                d_alpha_t=d_alpha_t.to(dtype=out_dtype),
                d_sigma_t=d_sigma_t.to(dtype=out_dtype),
            )
        elif B < b and t.dtype != torch.bool and not t.dtype.is_complex:
            # For declining schedules (0 <= B < b), compute T, alpha_t, and sigma_t
            # in float64 (float32 on MPS) before casting back so rounded alpha_t / sigma_t
            # stays within the attainable snr(0) bound without widening snr_inverse.
            out_dtype = (
                t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
            )
            acc_dtype = torch.float32 if t.device.type == "mps" else torch.float64
            t_acc = t.to(dtype=acc_dtype)
            one_minus_t = 1 - t_acc
            T = 0.5 * one_minus_t * (b * (1 + t_acc) + B * one_minus_t)
            dT = -one_minus_t * (B - b) - b
            alpha_t = torch.exp(-0.5 * T)
            sigma_t, d_sigma_t = _vp_sigma_and_dsigma(t_acc, b, B)
            return SchedulerOutput(
                alpha_t=alpha_t.to(dtype=out_dtype),
                sigma_t=sigma_t.to(dtype=out_dtype),
                d_alpha_t=(-0.5 * dT * alpha_t).to(dtype=out_dtype),
                d_sigma_t=d_sigma_t.to(dtype=out_dtype),
            )

        T = 0.5 * (1 - t) ** 2 * (B - b) + (1 - t) * b
        dT = -(1 - t) * (B - b) - b
        sigma_t, d_sigma_t = _vp_sigma_and_dsigma(t, b, B)

        return SchedulerOutput(
            alpha_t=torch.exp(-0.5 * T),
            sigma_t=sigma_t,
            d_alpha_t=-0.5 * dT * torch.exp(-0.5 * T),
            d_sigma_t=d_sigma_t,
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        out_dtype = (
            snr.dtype
            if (snr.dtype.is_floating_point or snr.dtype.is_complex)
            else torch.get_default_dtype()
        )
        calc_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )
        snr_calc = snr.to(dtype=calc_dtype)
        log_snr = torch.log(snr_calc)
        T = torch.logaddexp(torch.zeros_like(log_snr), -2.0 * log_snr)
        b = self.beta_min
        B = self.beta_max
        is_special = (T == 0) | torch.isinf(T)
        safe_T = torch.where(is_special, torch.zeros_like(T), T)
        disc = b**2 + 2 * (B - b) * safe_T
        at_vertex = None
        t_v = 0.0
        if B < b and not out_dtype.is_complex:
            # For declining schedules (B < b), T reaches its vertex maximum
            # T_v = 0.5 * b * (b / (b - B)) at t_v = -B / (b - B) (0 when B = 0).
            # Mask rounded attainable snr(0) within 2 ULPs of snr_v BEFORE
            # torch.sqrt so unselected boundary rows do not leak NaN into
            # reverse-mode autograd, while keeping out-of-domain SNRs NaN and
            # never altering special/large snr values when b**2 underflows.
            T_v = 0.5 * b * (b / (b - B))
            if 0.0 < T_v < 709.0:
                snr_v = 1.0 / math.sqrt(math.expm1(T_v))
                if snr_v <= torch.finfo(calc_dtype).max:
                    eps_in = torch.finfo(out_dtype).eps
                    at_vertex = (
                        (~is_special)
                        & (disc <= 0)
                        & (snr_calc >= snr_v * (1.0 - 2.0 * eps_in))
                        & (snr_calc <= snr_v * (1.0 + 2.0 * eps_in))
                    )
                    t_v = -B / (b - B)
                    disc = torch.where(at_vertex, torch.ones_like(disc), disc)
        denom = b + torch.sqrt(disc)
        safe_denom = torch.where(denom == 0, torch.ones_like(denom), denom)
        q = torch.where(
            T == 0,
            torch.zeros_like(T),
            torch.where(torch.isinf(T), T, 2 * safe_T / safe_denom),
        )
        t = 1 - q
        if at_vertex is not None:
            t = torch.where(at_vertex, torch.full_like(t, t_v), t)
        return t.to(dtype=out_dtype)


class LinearVPScheduler(Scheduler):
    """Linear Variance Preserving Scheduler."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        if t.dtype.is_complex:
            one_minus_t2 = 1 - t**2
            sigma_t = one_minus_t2**0.5
            return SchedulerOutput(
                alpha_t=t,
                sigma_t=sigma_t,
                d_alpha_t=torch.ones_like(t),
                d_sigma_t=-t / sigma_t,
            )
        out_dtype = t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
        t_work = (
            t.to(dtype=torch.float32)
            if t.dtype in (torch.float16, torch.bfloat16)
            else t.to(dtype=out_dtype)
        )
        if _is_compiling() or _has_nested_forward_ad(t_work):
            one_minus_t2 = torch.where(
                t_work.abs() < 0.5,
                1.0 - t_work * t_work,
                (1.0 - t_work) * (1.0 + t_work),
            )
            is_zero = one_minus_t2 == 0
            safe_u = torch.where(is_zero, torch.ones_like(one_minus_t2), one_minus_t2)
            sqrt_u = torch.sqrt(safe_u)
            sigma_w = torch.where(is_zero, torch.zeros_like(sqrt_u), sqrt_u)
            dsigma_w = torch.where(
                is_zero,
                torch.copysign(torch.full_like(sqrt_u, float("inf")), -t_work),
                -t_work / sqrt_u,
            )
            sigma_t = sigma_w.to(dtype=out_dtype)
            d_sigma_t = dsigma_w.to(dtype=out_dtype)
        else:
            has_jvp = _has_forward_ad_or_functorch(t_work)
            sig_fn = _LinearVPSigmaJvpFn if has_jvp else _LinearVPSigmaFn
            dsig_fn = _LinearVPDSigmaJvpFn if has_jvp else _LinearVPDSigmaFn
            sigma_t = sig_fn.apply(t_work).to(dtype=out_dtype)  # type: ignore[union-attr]
            d_sigma_t = dsig_fn.apply(t_work).to(dtype=out_dtype)  # type: ignore[union-attr]
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=sigma_t,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=d_sigma_t,
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        is_inf = torch.isinf(snr)
        safe_snr = torch.where(is_inf, torch.zeros_like(snr), snr)
        if snr.dtype in (torch.float16, torch.bfloat16):
            safe_snr_f32 = safe_snr.to(dtype=torch.float32)
            finite = (
                safe_snr_f32 / torch.hypot(safe_snr_f32, torch.ones_like(safe_snr_f32))
            ).to(dtype=snr.dtype)
        else:
            finite = safe_snr / torch.hypot(safe_snr, torch.ones_like(safe_snr))
        return torch.where(is_inf, torch.sign(snr), finite)


class CosineScheduler(Scheduler):
    """Cosine Scheduler."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        pi = torch.pi
        return SchedulerOutput(
            alpha_t=torch.sin(pi / 2 * t),
            sigma_t=torch.sin(pi / 2 * (1 - t)),
            d_alpha_t=pi / 2 * torch.sin(pi / 2 * (1 - t)),
            d_sigma_t=-pi / 2 * torch.sin(pi / 2 * t),
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        is_inf = torch.isinf(snr)
        safe_snr = torch.where(is_inf, torch.zeros_like(snr), snr)
        if snr.dtype in (torch.float16, torch.bfloat16):
            out = (2.0 * torch.atan(safe_snr.to(dtype=torch.float32)) / torch.pi).to(
                dtype=snr.dtype
            )
        else:
            out = 2.0 * torch.atan(safe_snr) / torch.pi
        return torch.where(is_inf, torch.copysign(torch.ones_like(out), snr), out)
