# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing import Union

import torch

from torch import Tensor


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
        safe_snr = torch.where(is_pos_inf, torch.zeros_like(snr), snr)
        # Promote float16/bfloat16 to float32 before computing snr / (1 + snr) so
        # interior large SNRs (e.g. fp16 4092, bf16 508) avoid premature 1 + snr
        # rounding to snr before division.
        if snr.dtype in (torch.float16, torch.bfloat16):
            safe_snr_f32 = safe_snr.to(dtype=torch.float32)
            ratio = (safe_snr_f32 / (1.0 + safe_snr_f32)).to(dtype=snr.dtype)
        else:
            ratio = safe_snr / (1.0 + safe_snr)
        kappa_t = torch.where(is_pos_inf, torch.ones_like(ratio), ratio)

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
            raise AssertionError(f"`n` must be a float or int. Got {type(n)=}.")
        try:
            n_finite = math.isfinite(n)
        except OverflowError as exc:
            raise AssertionError(f"`n` must be finite and positive. Got {n=}.") from exc
        if not n_finite or not n > 0:
            raise AssertionError(f"`n` must be finite and positive. Got {n=}.")

        self.n = n

    def __call__(self, t: Tensor) -> SchedulerOutput:
        n = self.n
        if n == 1:
            alpha_t = t
            d_alpha_t = torch.ones_like(t)
        else:
            t_zero = t == 0
            if 0.0 < n < 1.0:
                safe_t = torch.where(t_zero, torch.ones_like(t), t)
                alpha_t = torch.where(t_zero, torch.zeros_like(t), safe_t**n)
                d_alpha_t = torch.where(
                    t_zero,
                    torch.full_like(alpha_t, float("inf")),
                    n * (safe_t ** (n - 1)),
                )
            elif 1.0 < n < 2.0:
                alpha_t = t**n
                safe_t = torch.where(t_zero, torch.ones_like(t), t)
                d_alpha_t = torch.where(
                    t_zero, torch.zeros_like(alpha_t), n * (safe_t ** (n - 1))
                )
            else:
                alpha_t = t**n
                d_alpha_t = n * (t ** (n - 1))
        return SchedulerOutput(
            alpha_t=alpha_t,
            sigma_t=1 - alpha_t,
            d_alpha_t=d_alpha_t,
            d_sigma_t=-d_alpha_t,
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        inv_n = 1.0 / self.n
        if 0.0 < inv_n < 1.0:
            k_zero = kappa == 0
            safe_k = torch.where(k_zero, torch.ones_like(kappa), kappa)
            return torch.where(
                k_zero, torch.zeros_like(kappa), torch.pow(safe_k, inv_n)
            )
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
            variance = -torch.expm1(-T)
            var_zero = variance == 0
            safe_var = torch.where(var_zero, torch.ones_like(variance), variance)
            sqrt_var = torch.sqrt(safe_var)
            sigma_t = torch.where(var_zero, torch.zeros_like(sqrt_var), sqrt_var)
            d_sigma_fin = 0.5 * dT * torch.exp(-T) / sqrt_var
            d_sigma_t = torch.where(
                var_zero,
                torch.where(
                    dT == 0,
                    torch.full_like(d_sigma_fin, float("nan")),
                    torch.copysign(torch.full_like(d_sigma_fin, float("inf")), dT),
                ),
                d_sigma_fin,
            )
            alpha_t = torch.exp(-0.5 * T)
            return SchedulerOutput(
                alpha_t=alpha_t.to(dtype=out_dtype),
                sigma_t=sigma_t.to(dtype=out_dtype),
                d_alpha_t=(-0.5 * dT * alpha_t).to(dtype=out_dtype),
                d_sigma_t=d_sigma_t.to(dtype=out_dtype),
            )

        T = 0.5 * (1 - t) ** 2 * (B - b) + (1 - t) * b
        dT = -(1 - t) * (B - b) - b
        variance = -torch.expm1(-T)
        if not t.dtype.is_complex:
            var_zero = variance == 0
            safe_var = torch.where(var_zero, torch.ones_like(variance), variance)
            sqrt_var = torch.sqrt(safe_var)
            sigma_t = torch.where(var_zero, torch.zeros_like(sqrt_var), sqrt_var)
            d_sigma_fin = 0.5 * dT * torch.exp(-T) / sqrt_var
            d_sigma_t = torch.where(
                var_zero,
                torch.where(
                    dT == 0,
                    torch.full_like(d_sigma_fin, float("nan")),
                    torch.copysign(torch.full_like(d_sigma_fin, float("inf")), dT),
                ),
                d_sigma_fin,
            )
        else:
            sigma_t = torch.sqrt(variance)
            d_sigma_t = 0.5 * dT * torch.exp(-T) / sigma_t

        # Keep separate exp(-0.5 * T) nodes for alpha_t and d_alpha_t so scaled
        # fp16 backward passes (e.g. 6000 * (alpha_t + d_alpha_t)) do not sum
        # both upstream gradients onto one exp node before exp backward and overflow.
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
        one_minus_t2 = (1 - t) * (1 + t)
        if not t.dtype.is_complex:
            at_end = one_minus_t2 == 0
            safe_omt2 = torch.where(at_end, torch.ones_like(one_minus_t2), one_minus_t2)
            sqrt_omt2 = torch.sqrt(safe_omt2)
            sigma_t = torch.where(at_end, torch.zeros_like(sqrt_omt2), sqrt_omt2)
            d_sigma_fin = -t / sqrt_omt2
            d_sigma_t = torch.where(
                at_end,
                torch.copysign(torch.full_like(d_sigma_fin, float("inf")), -t),
                d_sigma_fin,
            )
        else:
            sigma_t = one_minus_t2**0.5
            d_sigma_t = -t / sigma_t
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
        if snr.dtype in (torch.float16, torch.bfloat16):
            return (2.0 * torch.atan(snr.to(dtype=torch.float32)) / torch.pi).to(
                dtype=snr.dtype
            )
        return 2.0 * torch.atan(snr) / torch.pi
