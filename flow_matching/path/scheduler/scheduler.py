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

from typing import Union

import torch

from torch import Tensor

_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_TORCH_MM = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])


class _InvalidSchedulerArgument(ValueError, AssertionError):
    """Exception matching both ``ValueError`` and ``AssertionError`` checks."""


def _zero_safe_pow(x: Tensor, p: float) -> Tensor:
    """Compute ``x**p`` (``p > 0``) with a zero-subgradient surrogate at ``x == 0``."""
    if not x.dtype.is_floating_point:
        return torch.pow(x, p)
    promote_half = p < 1.0 and x.dtype in (torch.float16, torch.bfloat16)
    x_w = x.to(dtype=torch.float32) if promote_half else x
    is_zero = x_w == 0
    safe_x = torch.where(is_zero, x_w.new_ones(()), x_w)
    out = torch.where(is_zero, x_w.new_zeros(()), torch.pow(safe_x, p))
    return out.to(dtype=x.dtype) if promote_half else out


def _zero_safe_neg_pow(x: Tensor, c: float, p: float) -> Tensor:
    """Compute ``c * x**p`` (``p < 0``) isolating ``x == 0`` from sibling gradients."""
    if not x.dtype.is_floating_point:
        return c * torch.pow(x, p)
    # Promote half-precision inputs to float32 so backward x**(p - 1) does not
    # overflow fp16's 65504 limit on small positive t (e.g. t = 2**-11, n = 0.5)
    # and leak 0 * inf = NaN into sibling gradients.
    promote_half = x.dtype in (torch.float16, torch.bfloat16)
    x_w = x.to(dtype=torch.float32) if promote_half else x
    is_zero = x_w == 0
    safe_x = torch.where(is_zero, x_w.new_ones(()), x_w)
    inf_signed = x_w.new_full((), math.copysign(float("inf"), c))
    out = torch.where(is_zero, inf_signed, c * torch.pow(safe_x, p))
    return out.to(dtype=x.dtype) if promote_half else out


def _high_prec_dtype(dtype: torch.dtype, device: torch.device) -> torch.dtype:
    """Promote low-precision floats for inverse computations without host copies on MPS."""
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32 if device.type == "mps" else torch.float64
    return dtype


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

    # Built-in subclasses enable this so snr_inverse evaluates their kappa_inverse
    # in higher precision for float16/bfloat16 inputs without changing custom
    # ConvexScheduler subclasses' kappa_inverse dtype contract.
    _promote_half_kappa_inverse: bool = False
    _use_poly_hi_snr_inverse: bool = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # Keep promotion and polynomial large-SNR dispatch opt-in per concrete
        # built-in class so custom subclasses (including MRO mixins and
        # instance-bound overrides) default to False without defining
        # __setattr__ or calling type(self) (which blocks PyTorch 2.1 Dynamo
        # inline construction).
        if "_promote_half_kappa_inverse" not in cls.__dict__:
            cls._promote_half_kappa_inverse = False
        if "_use_poly_hi_snr_inverse" not in cls.__dict__:
            cls._use_poly_hi_snr_inverse = False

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

        Note:
            Concrete built-in subclasses (``CondOTScheduler``,
            ``PolynomialConvexScheduler``) promote ``float16``/``bfloat16``
            inputs to higher precision unless ``kappa_inverse`` is overridden.
            Under ``torch.compile`` on PyTorch < 2.9, instance-level
            monkey-patching of ``kappa_inverse`` on a concrete built-in is not
            inspected; use a subclass or mixin for compiled custom inverses.
        """
        if not snr.dtype.is_floating_point:
            is_pos_inf = torch.isposinf(snr)
            safe_snr = torch.where(is_pos_inf, torch.zeros_like(snr), snr)
            kappa_t = torch.where(
                is_pos_inf, torch.ones_like(snr), safe_snr / (1.0 + safe_snr)
            )
            return self.kappa_inverse(kappa=kappa_t)
        compiling = (
            _TORCH_IS_COMPILING()
            if _TORCH_IS_COMPILING is not None
            else "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()
        )
        promote = self._promote_half_kappa_inverse and (
            (compiling and _TORCH_MM < (2, 9)) or "kappa_inverse" not in self.__dict__
        )
        work_dtype = _high_prec_dtype(snr.dtype, snr.device) if promote else snr.dtype
        snr_w = snr.to(dtype=work_dtype)
        is_inf = torch.isinf(snr_w)
        is_neg_one = snr_w == -1.0
        one_w = snr_w.new_ones(())
        if (
            self._use_poly_hi_snr_inverse
            and promote
            and float(getattr(self, "n")) < 1.0
        ):
            # For n < 1 and large positive snr (>= 1), compute (snr / (1 + snr))**(1/n)
            # directly as exp(-log1p(1 / snr) / n) so snr / (1 + snr) never
            # rounds to 1.0 before exponentiation (e.g. n = 1e-8, snr = 1e8 ->
            # exp(-1) = 0.36787944, not 1.0), while n >= 1 stays on the fast
            # kappa_inverse path with zero overhead. Kept on ConvexScheduler with
            # an __init_subclass__ flag so type(s).snr_inverse is
            # ConvexScheduler.snr_inverse stays True and PyTorch 2.1 Dynamo
            # inline construction never traces type(self).
            n = float(getattr(self, "n"))
            use_hi = (snr_w >= 1.0) & (~is_inf)
            safe_hi = torch.where(use_hi, snr_w, one_w)
            hi_res = torch.exp(-torch.log1p(1.0 / safe_hi) / n)
            singular = is_inf | is_neg_one | use_hi
            safe_lo = torch.where(singular, one_w, snr_w)
            kappa_lo = safe_lo / (1.0 + safe_lo)
            kappa_lo = torch.where(
                is_inf,
                one_w,
                torch.where(is_neg_one, snr_w.new_full((), float("-inf")), kappa_lo),
            )
            lo_res = self.kappa_inverse(kappa=kappa_lo)
            return torch.where(use_hi, hi_res, lo_res).to(dtype=snr.dtype)

        singular = is_inf | is_neg_one
        safe_snr = torch.where(singular, one_w, snr_w)
        kappa_t = safe_snr / (1.0 + safe_snr)
        kappa_t = torch.where(
            is_inf,
            one_w,
            torch.where(is_neg_one, snr_w.new_full((), float("-inf")), kappa_t),
        )
        res = self.kappa_inverse(kappa=kappa_t)
        return res.to(dtype=snr.dtype) if promote else res


class CondOTScheduler(ConvexScheduler):
    """CondOT Scheduler."""

    _promote_half_kappa_inverse: bool = True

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
    r"""Polynomial convex scheduler with :math:`\alpha_t = t^n` and :math:`\sigma_t = 1 - t^n` for finite positive ``n``.

    Note:
        At the non-differentiable cusp ``t = 0`` (when ``n < 1`` for ``alpha_t``/
        ``sigma_t``, ``n < 2`` for ``d_alpha_t``/``d_sigma_t``, or ``n > 1`` for
        ``kappa_inverse(0)``), autograd uses a finite ``0.0`` subgradient surrogate
        so unselected boundary rows never contaminate sibling gradients across
        reverse AD, JVP, ``vmap``, ``torch.compile``, or ``torch.jit.trace``.
    """

    _promote_half_kappa_inverse: bool = True
    _use_poly_hi_snr_inverse: bool = True

    def __init__(self, n: Union[float, int]) -> None:
        if isinstance(n, bool) or not isinstance(n, (float, int)):
            raise _InvalidSchedulerArgument(
                f"`n` must be a finite positive float or int. Got {type(n)=}."
            )
        try:
            n_float = float(n)
        except OverflowError as exc:
            raise _InvalidSchedulerArgument(
                f"`n` must be a finite positive float or int. Got {n=}."
            ) from exc
        if not math.isfinite(n_float) or n_float <= 0:
            raise _InvalidSchedulerArgument(
                f"`n` must be a finite positive float or int. Got {n=}."
            )

        self.n = n

    def __call__(self, t: Tensor) -> SchedulerOutput:
        n = float(self.n)
        if t.dtype.is_floating_point and (n == 2.0 or n == 3.0):
            # Use 1 - alpha near 0 (preserving exact small-t 1st/2nd derivatives
            # and t = -inf) and the factored (1 - t) form on (0.5, 1.5] (exact
            # near t = 1 with IEEE +0.0 and exact derivatives at t = 1). Promote
            # half precision to float32 before computing all four outputs so
            # scaled fp16 backward never overflows shared nodes.
            out_dt = t.dtype
            half = out_dt in (torch.float16, torch.bfloat16)
            t_w = t.to(dtype=torch.float32) if half else t
            t2_w = t_w * t_w
            near_one = (t_w > 0.5) & (t_w <= 1.5)
            safe_t = torch.where(near_one, t_w, t_w.new_ones(()))
            if n == 2.0:
                alpha_w = t2_w
                sigma_near = (1.0 - safe_t) * (1.0 + safe_t)
                d_alpha_w = 2.0 * t_w
            else:
                alpha_w = t2_w * t_w
                sigma_near = (1.0 - safe_t) * (1.0 + safe_t + safe_t * safe_t)
                d_alpha_w = 3.0 * t2_w
            sigma_w = torch.where(near_one, sigma_near, 1.0 - alpha_w)
            d_sigma_w = -d_alpha_w
            if half:
                return SchedulerOutput(
                    alpha_t=alpha_w.to(dtype=out_dt),
                    sigma_t=sigma_w.to(dtype=out_dt),
                    d_alpha_t=d_alpha_w.to(dtype=out_dt),
                    d_sigma_t=d_sigma_w.to(dtype=out_dt),
                )
            return SchedulerOutput(
                alpha_t=alpha_w,
                sigma_t=sigma_w,
                d_alpha_t=d_alpha_w,
                d_sigma_t=d_sigma_w,
            )

        if n % 1.0 != 0.0:
            if t.dtype == torch.float16:
                t_f32 = t.to(dtype=torch.float32)
                alpha_w = _zero_safe_pow(t_f32, n)
                alpha_t = alpha_w.to(dtype=torch.float16)
                sigma_pow = (1.0 - alpha_w).to(dtype=torch.float16)
                if n < 1.0:
                    d_alpha_w = _zero_safe_neg_pow(t_f32, n, n - 1.0)
                else:
                    d_alpha_w = n * _zero_safe_pow(t_f32, n - 1.0)
                d_alpha_t = d_alpha_w.to(dtype=torch.float16)
                d_sigma_t = (-d_alpha_w).to(dtype=torch.float16)
            else:
                alpha_t = _zero_safe_pow(t, n)
                sigma_pow = 1.0 - alpha_t
                if n < 1.0:
                    d_alpha_t = _zero_safe_neg_pow(t, n, n - 1.0)
                else:
                    d_alpha_t = n * _zero_safe_pow(t, n - 1.0)
                d_sigma_t = -d_alpha_t
        else:
            if t.dtype == torch.float16 and n != 1.0:
                t_f32 = t.to(dtype=torch.float32)
                alpha_w = t_f32**n
                alpha_t = alpha_w.to(dtype=torch.float16)
                sigma_pow = (1.0 - alpha_w).to(dtype=torch.float16)
                d_alpha_w = n * (t_f32 ** (n - 1.0))
                d_alpha_t = d_alpha_w.to(dtype=torch.float16)
                d_sigma_t = (-d_alpha_w).to(dtype=torch.float16)
            else:
                alpha_t = t**n
                sigma_pow = 1.0 - alpha_t
                d_alpha_t = n * (t ** (n - 1.0))
                d_sigma_t = -d_alpha_t

        # In the cancellation regime (0 < t <= 1 and 1 - t**n < 0.05), evaluate
        # sigma_t via -expm1(n * log(t)) (using log1p(t - 1) for t > 0.5) so both
        # near-1 times (e.g. Poly(0.25) at t = 1 - 2^-24) and small n (e.g. n = 1e-8
        # at t = 0.5) stay accurate, while large-n interior points (e.g. Poly(64) at
        # t = 0.75 where expm1 rounds to -1 and would zero out AD) keep 1 - t**n.
        # Preserve IEEE +0.0 and exact derivatives at t == 1.0.
        if n != 1.0 and t.dtype.is_floating_point:
            out_dt = t.dtype
            work_dt = (
                torch.float32 if out_dt in (torch.float16, torch.bfloat16) else out_dt
            )
            if n <= torch.finfo(work_dt).max:
                t_w = t.to(dtype=work_dt)
                zero_w = t_w.new_zeros(())
                one_w = t_w.new_ones(())
                use_expm1 = (
                    (t_w > 0.0) & (t_w <= 1.0) & (sigma_pow.to(dtype=work_dt) < 0.05)
                )
                gt_half = use_expm1 & (t_w > 0.5)
                le_half = use_expm1 & (~gt_half)
                safe_dm1 = torch.where(gt_half, t_w - 1.0, zero_w)
                safe_t_l = torch.where(le_half, t_w, one_w)
                log_t = torch.where(gt_half, torch.log1p(safe_dm1), torch.log(safe_t_l))
                expm1_val = -torch.expm1(n * log_t)
                at_one = t_w == 1.0
                sigma_near = torch.where(
                    at_one,
                    zero_w + (expm1_val - expm1_val.detach()),
                    expm1_val,
                ).to(dtype=out_dt)
                sigma_t = torch.where(use_expm1, sigma_near, sigma_pow)
            else:
                sigma_t = sigma_pow
        else:
            sigma_t = sigma_pow
        return SchedulerOutput(
            alpha_t=alpha_t,
            sigma_t=sigma_t,
            d_alpha_t=d_alpha_t,
            d_sigma_t=d_sigma_t,
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        inv_n = 1.0 / float(self.n)
        if inv_n % 1.0 != 0.0:
            return _zero_safe_pow(kappa, inv_n)
        return torch.pow(kappa, inv_n)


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

    Note:
        When ``beta_min > 0``, ``sigma_t`` and ``d_sigma_t`` have a singular
        derivative at ``t = 1``; autograd uses a finite ``0.0`` subgradient
        surrogate at ``variance == 0`` so unselected endpoint rows do not
        contaminate sibling gradients across reverse AD, JVP, ``vmap``,
        ``torch.compile``, or ``torch.jit.trace``.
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
            if (
                t.device.type != "mps"
                and acc_dtype == torch.float32
                and B > torch.finfo(torch.float32).max
            ):
                acc_dtype = torch.float64
                t_acc = t.to(dtype=acc_dtype)
            tail_thresh = (3200.0 / B) ** 0.5
            is_inf_t = torch.isinf(t_acc) | (torch.abs(t_acc - 1.0) >= tail_thresh)
            safe_t = torch.where(is_inf_t, torch.ones_like(t_acc), t_acc)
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
            variance = -torch.expm1(-T)
            alpha_t = torch.exp(-0.5 * T)
            is_zero = variance == 0
            safe_var = torch.where(is_zero, torch.ones_like(variance), variance)
            sqrt_var = torch.sqrt(safe_var)
            sigma_t = torch.where(is_zero, torch.zeros_like(sqrt_var), sqrt_var)
            d_sigma_t = torch.where(
                is_zero,
                torch.copysign(torch.full_like(sqrt_var, float("inf")), dT),
                0.5 * dT * torch.exp(-T) / sqrt_var,
            )
            return SchedulerOutput(
                alpha_t=alpha_t.to(dtype=out_dtype),
                sigma_t=sigma_t.to(dtype=out_dtype),
                d_alpha_t=(-0.5 * dT * alpha_t).to(dtype=out_dtype),
                d_sigma_t=d_sigma_t.to(dtype=out_dtype),
            )

        if not t.dtype.is_floating_point:
            one_minus_t = 1 - t
            T = 0.5 * one_minus_t * one_minus_t * (B - b) + one_minus_t * b
            dT = -one_minus_t * (B - b) - b
            alpha_t = torch.exp(-0.5 * T)
            d_alpha_t = -0.5 * dT * alpha_t
            variance = -torch.expm1(-T)
            sigma_t = torch.sqrt(variance)
            return SchedulerOutput(
                alpha_t=alpha_t,
                sigma_t=sigma_t,
                d_alpha_t=d_alpha_t,
                d_sigma_t=0.5 * dT * (alpha_t * alpha_t) / sigma_t,
            )
        # Promote fp16/bf16 intermediates to float32 so high-beta and scaled
        # backward passes (e.g. dT^2 or large grad_outputs on d_alpha_t) do not
        # overflow fp16, and isolate variance == 0 at t = 1.
        out_dtype = t.dtype
        if out_dtype in (torch.float16, torch.bfloat16):
            t_w = t.to(dtype=torch.float32)
        else:
            t_w = t
        one_minus_t = 1.0 - t_w
        T_w = 0.5 * one_minus_t * one_minus_t * (B - b) + one_minus_t * b
        dT_w = -one_minus_t * (B - b) - b
        alpha_w = torch.exp(-0.5 * T_w)
        d_alpha_w = -0.5 * dT_w * alpha_w
        variance = -torch.expm1(-T_w)
        is_zero = variance == 0
        safe_var = torch.where(is_zero, variance.new_ones(()), variance)
        sqrt_var = torch.sqrt(safe_var)
        sigma_w = torch.where(is_zero, sqrt_var.new_zeros(()), sqrt_var)
        d_sigma_w = torch.where(
            is_zero,
            torch.copysign(sqrt_var.new_full((), float("inf")), dT_w),
            0.5 * dT_w * (alpha_w * alpha_w) / sqrt_var,
        )
        return SchedulerOutput(
            alpha_t=alpha_w.to(dtype=out_dtype),
            sigma_t=sigma_w.to(dtype=out_dtype),
            d_alpha_t=d_alpha_w.to(dtype=out_dtype),
            d_sigma_t=d_sigma_w.to(dtype=out_dtype),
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
        is_zero_snr = (snr_calc == 0) if not out_dtype.is_complex else None
        safe_snr = (
            torch.where(is_zero_snr, torch.ones_like(snr_calc), snr_calc)
            if is_zero_snr is not None
            else snr_calc
        )
        log_snr = torch.log(safe_snr)
        T = torch.logaddexp(torch.zeros_like(log_snr), -2.0 * log_snr)
        b = self.beta_min
        B = self.beta_max
        # Normalize by scale = max(b, B) so b_s, B_s in [0, 1] never overflow b**2
        # (e.g. b=1e155) or underflow (e.g. b=B=1e-25) or blow up when b << B.
        scale = max(b, B)
        b_s = b / scale
        B_s = B / scale
        is_inf_T = (
            (torch.isinf(T) | is_zero_snr)
            if is_zero_snr is not None
            else torch.isinf(T)
        )
        T_s_raw = T / scale
        is_zero_T = ((T == 0) | (T_s_raw == 0)) & (~is_inf_T)
        is_special = is_zero_T | is_inf_T
        T_s = torch.where(is_special, torch.zeros_like(T_s_raw), T_s_raw)
        at_vertex = None
        t_v = 0.0
        disc_s = b_s * b_s + 2.0 * (B_s - b_s) * T_s
        if B < b and not out_dtype.is_complex:
            # For declining schedules (B < b), T reaches its finite vertex
            # maximum T_v = 0.5 * b * (b / (b - B)) at t_v = -B / (b - B).
            T_v = 0.5 * b * (b / (b - B))
            if 0.0 < T_v < 709.0:
                snr_v = 1.0 / math.sqrt(math.expm1(T_v))
                if snr_v <= torch.finfo(calc_dtype).max:
                    eps_in = torch.finfo(out_dtype).eps
                    at_vertex = (
                        (~is_special)
                        & (disc_s <= 0)
                        & (snr_calc >= snr_v * (1.0 - 2.0 * eps_in))
                        & (snr_calc <= snr_v * (1.0 + 2.0 * eps_in))
                    )
                    t_v = -B / (b - B)
                    disc_s = torch.where(at_vertex, torch.ones_like(disc_s), disc_s)
        # Mask disc_s == 0 before sqrt so underflowed T_s == 0 or is_special rows
        # never produce d(sqrt(0))/d(disc) = +inf and poison sibling gradients.
        disc_zero = (disc_s == 0) if not out_dtype.is_complex else None
        safe_disc_s = (
            torch.where(disc_zero, torch.ones_like(disc_s), disc_s)
            if disc_zero is not None
            else disc_s
        )
        sqrt_disc_s = torch.sqrt(safe_disc_s)
        if disc_zero is not None:
            sqrt_disc_s = torch.where(
                disc_zero, torch.zeros_like(sqrt_disc_s), sqrt_disc_s
            )
        denom_s = b_s + sqrt_disc_s
        safe_denom_s = torch.where(denom_s == 0, torch.ones_like(denom_s), denom_s)
        q_fin = 2.0 * T_s / safe_denom_s
        inf_q = (
            torch.full_like(T, float("nan"))
            if (B < b and not out_dtype.is_complex)
            else (torch.full_like(T, float("inf")) if not out_dtype.is_complex else T)
        )
        q = torch.where(
            is_zero_T,
            torch.zeros_like(T),
            torch.where(is_inf_T, inf_q, q_fin),
        )
        t = 1 - q
        if at_vertex is not None:
            t = torch.where(at_vertex, torch.full_like(t, t_v), t)
        return t.to(dtype=out_dtype)


class LinearVPScheduler(Scheduler):
    """Linear Variance Preserving Scheduler.

    Note:
        At the singular endpoints ``t = +-1`` (``1 - t**2 == 0``), autograd
        uses a finite ``0.0`` subgradient surrogate for ``sigma_t`` and
        ``d_sigma_t`` so unselected endpoint rows do not contaminate sibling
        gradients across reverse AD, JVP, ``vmap``, ``torch.compile``, or
        ``torch.jit.trace``.
    """

    def __call__(self, t: Tensor) -> SchedulerOutput:
        if t.dtype.is_complex or not t.dtype.is_floating_point:
            sigma_t = (1 - t**2) ** 0.5
            return SchedulerOutput(
                alpha_t=t,
                sigma_t=sigma_t,
                d_alpha_t=torch.ones_like(t),
                d_sigma_t=-t / sigma_t,
            )
        out_dtype = t.dtype
        work_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )
        t_w = t.to(dtype=work_dtype)
        # Use 1 - t^2 near 0 (exact small-t derivative) and (1 - t)*(1 + t) near
        # +-1 (<= 0.5 ULP accuracy near t = +-1).
        one_minus_t2 = torch.where(
            t_w.abs() < 0.5,
            1.0 - t_w * t_w,
            (1.0 - t_w) * (1.0 + t_w),
        )
        is_zero = one_minus_t2 == 0
        safe_u = torch.where(is_zero, torch.ones_like(one_minus_t2), one_minus_t2)
        sqrt_u = torch.sqrt(safe_u)
        sigma_w = torch.where(is_zero, torch.zeros_like(sqrt_u), sqrt_u)
        d_sigma_w = torch.where(
            is_zero,
            torch.copysign(torch.full_like(sqrt_u, float("inf")), -t_w),
            -t_w / sqrt_u,
        )
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=sigma_w.to(dtype=out_dtype),
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=d_sigma_w.to(dtype=out_dtype),
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        if not snr.dtype.is_floating_point and not snr.dtype.is_complex:
            snr = snr.to(dtype=torch.get_default_dtype())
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
        if t.dtype in (torch.float16, torch.bfloat16):
            out_dt = t.dtype
            t_w = t.to(dtype=torch.float32)
            a = torch.sin(pi / 2 * t_w)
            s = torch.sin(pi / 2 * (1.0 - t_w))
            return SchedulerOutput(
                alpha_t=a.to(dtype=out_dt),
                sigma_t=s.to(dtype=out_dt),
                d_alpha_t=(pi / 2 * s).to(dtype=out_dt),
                d_sigma_t=(-pi / 2 * a).to(dtype=out_dt),
            )
        a = torch.sin(pi / 2 * t)
        s = torch.sin(pi / 2 * (1 - t))
        return SchedulerOutput(
            alpha_t=a,
            sigma_t=s,
            d_alpha_t=pi / 2 * s,
            d_sigma_t=-pi / 2 * a,
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        if not snr.dtype.is_floating_point:
            return 2.0 * torch.atan(snr) / torch.pi
        work_dtype = _high_prec_dtype(snr.dtype, snr.device)
        snr_w = snr.to(dtype=work_dtype)
        is_inf = torch.isinf(snr_w)
        safe_snr = torch.where(is_inf, torch.zeros_like(snr_w), snr_w)
        out_w = torch.where(
            is_inf,
            torch.copysign(torch.ones_like(snr_w), snr_w),
            2.0 * torch.atan(safe_snr) / torch.pi,
        )
        return out_w.to(dtype=snr.dtype)
