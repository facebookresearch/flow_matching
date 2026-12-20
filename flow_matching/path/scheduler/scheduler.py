# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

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
        kappa_t = snr / (1.0 + snr)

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
        assert isinstance(
            n, (float, int)
        ), f"`n` must be a float or int. Got {type(n)=}."
        assert n > 0, f"`n` must be positive. Got {n=}."

        self.n = n

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t**self.n,
            sigma_t=1 - t**self.n,
            d_alpha_t=self.n * (t ** (self.n - 1)),
            d_sigma_t=-self.n * (t ** (self.n - 1)),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return torch.pow(kappa, 1.0 / self.n)


class VPScheduler(Scheduler):
    """Variance Preserving Scheduler."""

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0) -> None:
        self.beta_min = beta_min
        self.beta_max = beta_max
        super().__init__()

    def __call__(self, t: Tensor) -> SchedulerOutput:
        b = self.beta_min
        B = self.beta_max
        if b == 0 and B > 0:
            # Promote low-precision intermediates to >= float32 so scaled backward
            # passes and large beta_max do not overflow at t = 1.
            orig_dtype = t.dtype
            acc_dtype = (
                torch.promote_types(orig_dtype, torch.float32)
                if orig_dtype.is_floating_point
                else torch.float32
            )
            t_acc = t.to(dtype=acc_dtype)
            T = 0.5 * (1 - t_acc) ** 2 * B
            dT = -(1 - t_acc) * B
            variance = -torch.expm1(-T)
            # When beta_min == 0, T = 0.5 * B * (1 - t)^2, so the (1 - t) factor
            # cancels analytically and d_sigma_t -> -sqrt(B / 2) as t -> 1-.
            # For T < 1e-2, evaluate T / (1 - exp(-T)) via its 4th-order Taylor
            # polynomial (error < 3.4e-17) so first and second derivatives avoid
            # catastrophic cancellation; mask T == inf so exp(-inf) * sqrt(ratio)
            # stays 0 instead of 0 * inf = NaN.
            is_small = T < 1e-2
            is_inf = torch.isinf(T)
            safe_mask = is_small | is_inf
            small_T = torch.where(is_small, T, torch.zeros_like(T))
            poly = 1.0 + small_T * (
                0.5 + small_T * (1.0 / 12.0 - small_T * small_T / 720.0)
            )
            safe_T = torch.where(safe_mask, torch.ones_like(T), T)
            safe_variance = torch.where(safe_mask, torch.ones_like(variance), variance)
            ratio = torch.where(
                is_small,
                poly,
                torch.where(is_inf, torch.ones_like(T), safe_T / safe_variance),
            )
            abs_1mt = torch.where(t_acc > 1, t_acc - 1, 1 - t_acc)
            sign = torch.where(t_acc > 1, torch.ones_like(T), -torch.ones_like(T))
            sqrt_half_B = (0.5 * B) ** 0.5
            sigma_t = torch.where(
                is_small,
                sqrt_half_B * abs_1mt * torch.rsqrt(poly),
                torch.sqrt(safe_variance),
            )
            d_sigma_t = sign * sqrt_half_B * torch.exp(-T) * torch.sqrt(ratio)
            alpha_t = torch.exp(-0.5 * T)
            d_alpha_t = -0.5 * dT * alpha_t
            if orig_dtype.is_floating_point:
                return SchedulerOutput(
                    alpha_t=alpha_t.to(dtype=orig_dtype),
                    sigma_t=sigma_t.to(dtype=orig_dtype),
                    d_alpha_t=d_alpha_t.to(dtype=orig_dtype),
                    d_sigma_t=d_sigma_t.to(dtype=orig_dtype),
                )
            return SchedulerOutput(
                alpha_t=alpha_t,
                sigma_t=sigma_t,
                d_alpha_t=d_alpha_t,
                d_sigma_t=d_sigma_t,
            )

        T = 0.5 * (1 - t) ** 2 * (B - b) + (1 - t) * b
        dT = -(1 - t) * (B - b) - b
        variance = -torch.expm1(-T)

        return SchedulerOutput(
            alpha_t=torch.exp(-0.5 * T),
            sigma_t=torch.sqrt(variance),
            d_alpha_t=-0.5 * dT * torch.exp(-0.5 * T),
            d_sigma_t=0.5 * dT * torch.exp(-T) / torch.sqrt(variance),
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        log_snr = torch.log(snr)
        T = torch.logaddexp(torch.zeros_like(log_snr), -2.0 * log_snr)
        b = self.beta_min
        B = self.beta_max
        is_special = (T == 0) | torch.isinf(T)
        safe_T = torch.where(is_special, torch.zeros_like(T), T)
        denom = b + torch.sqrt(b**2 + 2 * (B - b) * safe_T)
        safe_denom = torch.where(denom == 0, torch.ones_like(denom), denom)
        q = torch.where(
            T == 0,
            torch.zeros_like(T),
            torch.where(torch.isinf(T), T, 2 * safe_T / safe_denom),
        )
        t = 1 - q
        return t


class LinearVPScheduler(Scheduler):
    """Linear Variance Preserving Scheduler."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=(1 - t**2) ** 0.5,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-t / (1 - t**2) ** 0.5,
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        is_inf = torch.isinf(snr)
        safe_snr = torch.where(is_inf, torch.zeros_like(snr), snr)
        finite = safe_snr / torch.hypot(safe_snr, torch.ones_like(safe_snr))
        return torch.where(is_inf, torch.ones_like(snr), finite)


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
        return 2.0 * torch.atan(snr) / torch.pi
