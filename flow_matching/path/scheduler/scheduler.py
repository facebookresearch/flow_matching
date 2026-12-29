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

from typing import Any, Callable, Union

import torch
import torch.nn.functional as F

from torch import Tensor

_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_TORCH_MM = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
try:
    from torch.fx.experimental import proxy_tensor as _PROXY_TENSOR_MOD

    _GET_PROXY_MODE = getattr(
        _PROXY_TENSOR_MOD,
        "get_proxy_mode",
        getattr(_PROXY_TENSOR_MOD, "get_innermost_proxy_mode", None),
    )
except ImportError:  # pragma: no cover
    _GET_PROXY_MODE = None
# make_fx(pre_dispatch=True) keeps its proxy mode off the regular mode stack on
# PyTorch 2.1-2.4 (get_proxy_mode() returns None there); its thread-local
# PreDispatch key is set on every version.
_PRE_DISPATCH_KEY = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)
# Typed module-level bindings keep this file mypy --strict clean.
_JIT_IS_TRACING: Callable[[], bool] = getattr(torch.jit, "is_tracing", lambda: False)
_UNPACK_DUAL: Callable[[Tensor], Any] = getattr(
    torch.autograd.forward_ad, "unpack_dual"
)


def _is_finite_real(val: float) -> bool:
    """IEEE finiteness check that traces cleanly under torch.compile(..., dynamic=True)."""
    return float("-inf") < val < float("inf")


def _is_non_integer_exponent(val: float) -> bool:
    """Return True if finite ``val`` is not an exact integer (Dynamo-safe on PyTorch 2.1–2.16)."""
    return _is_finite_real(val) and math.floor(val) != val


def _needs_endpoint_grad_guard(t: Tensor) -> bool:
    """Return True when autograd, forward-AD, functorch, or graph capture needs endpoint masks."""
    compiling = (
        bool(_TORCH_IS_COMPILING())
        if _TORCH_IS_COMPILING is not None
        else ("torch._dynamo" in sys.modules and bool(torch._dynamo.is_compiling()))
    )
    if compiling:
        return True
    return (
        (torch.is_grad_enabled() and t.requires_grad)
        or _JIT_IS_TRACING()
        or torch._C._are_functorch_transforms_active()
        or _UNPACK_DUAL(t).tangent is not None
        or type(t) is not Tensor
        or (_GET_PROXY_MODE is not None and _GET_PROXY_MODE() is not None)
        or (
            _PRE_DISPATCH_KEY is not None
            and torch._C._dispatch_tls_is_dispatch_key_included(_PRE_DISPATCH_KEY)
        )
    )


class _InvalidSchedulerArgument(ValueError, AssertionError):
    """Exception matching both ``ValueError`` and ``AssertionError`` checks."""


def _zero_safe_pow(x: Tensor, p: float) -> Tensor:
    """Compute ``x**p`` (``p > 0``) with a zero-subgradient surrogate at ``x == 0``."""
    if not x.dtype.is_floating_point:
        return torch.pow(x, p)
    # Promote half precision (including bfloat16 where torch.pow casts the Python
    # exponent to bfloat16, rounding e.g. 1.1 -> 1.1015625) and promote float32
    # when p < 1 to float64 off MPS so small-t backward never overflows.
    if p < 1.0 and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work_dt = torch.float32 if x.device.type == "mps" else torch.float64
    elif x.dtype in (torch.float16, torch.bfloat16):
        work_dt = torch.float32
    else:
        work_dt = x.dtype
    x_w = x.to(dtype=work_dt) if work_dt != x.dtype else x
    is_zero = x_w == 0
    safe_x = torch.where(is_zero, x_w.new_ones(()), x_w)
    out = torch.where(is_zero, x_w.new_zeros(()), torch.pow(safe_x, p))
    return out.to(dtype=x.dtype) if work_dt != x.dtype else out


def _zero_safe_neg_pow(x: Tensor, c: float, p: float) -> Tensor:
    """Compute ``c * x**p`` (``c > 0, p < 0``) isolating ``x == 0`` from sibling gradients."""
    if not x.dtype.is_floating_point:
        return c * torch.pow(x, p)
    # Widen to float64 off MPS (float32 on MPS) and evaluate in log-space so small
    # positive t (e.g. t=1e-26 on Poly(0.5), t=1e-40 on Poly(1e-30)) neither overflows
    # forward x**p before multiplying by c nor overflows backward x**(p-1).
    if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work_dt = torch.float32 if x.device.type == "mps" else torch.float64
    else:
        work_dt = x.dtype
    x_w = x.to(dtype=work_dt) if work_dt != x.dtype else x
    is_zero = x_w == 0
    safe_x = torch.where(is_zero, x_w.new_ones(()), x_w)
    inf_signed = x_w.new_full((), math.copysign(float("inf"), c))
    # x**p overflows work_dt only for x < x_ovf (p near -1: float64 subnormals, or
    # float32 on MPS). Use the log-space form only there: elsewhere c * x**p keeps
    # one rounding per step (the log-space form loses up to ~|log(c * x**p)| ulp).
    x_ovf = math.exp(math.log(float(torch.finfo(work_dt).max)) / p)
    if x_ovf > 0.0:
        use_log = safe_x < x_ovf
        x_pow = torch.where(use_log, x_w.new_ones(()), safe_x)
        x_log = torch.where(use_log, safe_x, x_w.new_ones(()))
        log_val = math.copysign(1.0, c) * torch.exp(
            math.log(abs(c)) + p * torch.log(x_log)
        )
        pow_val = torch.where(use_log, log_val, c * torch.pow(x_pow, p))
    else:
        pow_val = c * torch.pow(safe_x, p)
    out = torch.where(is_zero, inf_signed, pow_val)
    return out.to(dtype=x.dtype) if work_dt != x.dtype else out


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
        if snr.dtype.is_complex:
            return self.kappa_inverse(kappa=snr / (1.0 + snr))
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
            # exp(-1) = 0.36787944, not 1.0). For snr > sqrt(finfo.max), evaluate
            # log1p(1 / snr) as softplus(-log(snr)) so backward does not underflow
            # 1 / snr^2 to 0.0.
            n = float(getattr(self, "n"))
            if (
                snr.device.type != "mps"
                and work_dtype == torch.float32
                and (
                    not _is_finite_real(1.0 / n)
                    or 1.0 / n > torch.finfo(torch.float32).max
                )
            ):
                work_dtype = torch.float64
                snr_w = snr.to(dtype=work_dtype)
                is_inf = torch.isinf(snr_w)
                is_neg_one = snr_w == -1.0
                one_w = snr_w.new_ones(())
            use_hi = (snr_w >= 1.0) & (~is_inf)
            safe_hi = torch.where(use_hi, snr_w, one_w)
            big_thresh = 1e18 if work_dtype == torch.float32 else 1e150
            big_hi = safe_hi > big_thresh
            s_med = torch.where(big_hi, one_w, safe_hi)
            s_big = torch.where(big_hi, safe_hi, one_w)
            log1p_inv = torch.where(
                big_hi,
                F.softplus(-torch.log(s_big), threshold=40),
                torch.log1p(1.0 / s_med),
            )
            inv_n = 1.0 / n
            if not _is_finite_real(inv_n) or inv_n > torch.finfo(work_dtype).max:
                hi_underflow = log1p_inv.detach() > 750.0 * n
                safe_log1p = torch.where(
                    hi_underflow, log1p_inv.new_zeros(()), log1p_inv
                )
                # Divide by a 0-D tensor rather than a Python float so CUDA uses
                # true IEEE division instead of multiplying by 1.0 / n == +inf.
                hi_res = torch.where(
                    hi_underflow,
                    log1p_inv.new_zeros(()),
                    torch.exp(-safe_log1p / safe_log1p.new_full((), n)),
                )
            else:
                hi_res = torch.exp(-log1p_inv / n)
            singular = is_inf | is_neg_one | use_hi
            safe_lo = torch.where(singular, one_w, snr_w)
            kappa_lo = safe_lo / (1.0 + safe_lo)
            kappa_lo = torch.where(is_inf, one_w, kappa_lo)
            lo_res = self.kappa_inverse(kappa=kappa_lo)
            neg_inf_scalar = (
                float("nan")
                if not _is_finite_real(inv_n) or _is_non_integer_exponent(inv_n)
                else (float("inf") if int(inv_n) % 2 == 0 else float("-inf"))
            )
            lo_res = torch.where(is_neg_one, snr_w.new_full((), neg_inf_scalar), lo_res)
            return torch.where(use_hi, hi_res, lo_res).to(dtype=snr.dtype)

        singular = is_inf | is_neg_one
        safe_snr = torch.where(singular, one_w, snr_w)
        kappa_t = safe_snr / (1.0 + safe_snr)
        if self._use_poly_hi_snr_inverse and promote:
            n_val = float(getattr(self, "n"))
            inv_n = 1.0 / n_val
            neg_inf_scalar = (
                float("nan")
                if not _is_finite_real(inv_n) or _is_non_integer_exponent(inv_n)
                else (float("inf") if int(inv_n) % 2 == 0 else float("-inf"))
            )
            kappa_t = torch.where(is_inf, one_w, kappa_t)
            res = self.kappa_inverse(kappa=kappa_t)
            res = torch.where(is_neg_one, snr_w.new_full((), neg_inf_scalar), res)
            return res.to(dtype=snr.dtype)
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
        if t.dtype == torch.uint8:
            t = t.to(dtype=torch.get_default_dtype())
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=1 - t,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-torch.ones_like(t),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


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
        if not _is_finite_real(n_float) or n_float <= 0:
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

        # Widen half-precision (including bfloat16 where torch.pow casts the Python
        # exponent to bfloat16, rounding non-dyadic exponents like n=1.1 -> 1.1015625)
        # and whenever n exceeds the output dtype's finfo.max (e.g. Poly(1e39) in
        # float32/bfloat16 or Poly(1e6) on int64 under float16 default dtype).
        out_dt_raw = t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
        need_wide_n = (
            not t.dtype.is_complex
            and t.dtype != torch.bool
            and (
                (out_dt_raw in (torch.float16, torch.bfloat16) and n != 1.0)
                or n > torch.finfo(out_dt_raw).max
                or not t.dtype.is_floating_point
            )
        )
        if (
            t.dtype.is_floating_point
            and t.device.type != "mps"
            and out_dt_raw != torch.float64
            and 0.0625 <= n < 1.0
        ):
            # Single float64 pass for moderate sub-linear exponents (n >= 1/16, e.g.
            # Poly(0.5), Poly(0.25)): 1.0 - t^n >= 2^-28 even at t = 1 - 2^-24,
            # leaving >= 25 exact mantissa bits (> float32's 24 bits) while avoiding
            # a second float64 cast and the 26-op expm1/log1p cancellation path.
            t_64 = t.to(dtype=torch.float64)
            is_zero = t_64 == 0.0
            safe_t = torch.where(is_zero, 1.0, t_64)
            if n == 0.5:
                alpha_pow = torch.sqrt(safe_t)
                d_alpha_pos = 0.5 * torch.rsqrt(safe_t)
            else:
                alpha_pow = torch.pow(safe_t, n)
                d_alpha_pos = n * torch.pow(safe_t, n - 1.0)
            alpha_64 = torch.where(is_zero, 0.0, alpha_pow)
            sigma_64 = 1.0 - alpha_64
            d_alpha_64 = torch.where(is_zero, float("inf"), d_alpha_pos)
            # Cast d_alpha_t and d_sigma_t separately so a scaled half-precision backward
            # through both outputs accumulates in float64, not in one shared half node.
            return SchedulerOutput(
                alpha_t=alpha_64.to(dtype=out_dt_raw),
                sigma_t=sigma_64.to(dtype=out_dt_raw),
                d_alpha_t=d_alpha_64.to(dtype=out_dt_raw),
                d_sigma_t=-d_alpha_64.to(dtype=out_dt_raw),
            )

        if need_wide_n:
            work_dt_n = (
                torch.float64
                if (
                    t.device.type != "mps"
                    and (
                        out_dt_raw == torch.float64
                        or n > torch.finfo(torch.float32).max
                    )
                )
                else torch.float32
            )
            t_in = t.to(dtype=work_dt_n)
        else:
            t_in = t

        if _is_non_integer_exponent(n):
            alpha_w = _zero_safe_pow(t_in, n)
            sigma_pow_w = 1.0 - alpha_w
            if n < 1.0:
                d_alpha_w = _zero_safe_neg_pow(t_in, n, n - 1.0)
            else:
                d_alpha_w = n * _zero_safe_pow(t_in, n - 1.0)
            d_sigma_w = -d_alpha_w
        else:
            alpha_w = t_in**n
            sigma_pow_w = 1.0 - alpha_w
            d_alpha_w = n * (t_in ** (n - 1.0))
            d_sigma_w = -d_alpha_w

        if need_wide_n:
            alpha_t = alpha_w.to(dtype=out_dt_raw)
            sigma_pow = sigma_pow_w.to(dtype=out_dt_raw)
            d_alpha_t = d_alpha_w.to(dtype=out_dt_raw)
            d_sigma_t = d_sigma_w.to(dtype=out_dt_raw)
        else:
            alpha_t = alpha_w
            sigma_pow = sigma_pow_w
            d_alpha_t = d_alpha_w
            d_sigma_t = d_sigma_w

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
        n = float(self.n)
        inv_n = 1.0 / n
        if not kappa.dtype.is_complex and kappa.dtype != torch.bool:
            out_dt = (
                kappa.dtype
                if kappa.dtype.is_floating_point
                else torch.get_default_dtype()
            )
            if (
                out_dt in (torch.float16, torch.bfloat16)
                or not kappa.dtype.is_floating_point
                or not _is_finite_real(inv_n)
                or inv_n > torch.finfo(out_dt).max
            ):
                work_dt = torch.float32 if kappa.device.type == "mps" else torch.float64
                k_w = kappa.to(dtype=work_dt)
                if not _is_finite_real(inv_n) or inv_n > torch.finfo(work_dt).max:
                    is_zero = k_w == 0
                    is_one = k_w == 1
                    pos_int = (~is_zero) & (~is_one) & (k_w > 0)
                    safe_log_in = torch.where(pos_int, k_w.detach(), k_w.new_ones(()))
                    underflow = pos_int & (torch.log(safe_log_in) < -750.0 * n)
                    safe_k = torch.where(
                        is_zero | is_one | underflow, k_w.new_ones(()), k_w
                    )
                    out_w = torch.where(
                        is_zero | underflow,
                        k_w.new_zeros(()),
                        torch.where(
                            is_one,
                            k_w.new_ones(()),
                            torch.exp(torch.log(safe_k) / safe_k.new_full((), n)),
                        ),
                    )
                elif _is_non_integer_exponent(inv_n):
                    out_w = _zero_safe_pow(k_w, inv_n)
                else:
                    out_w = torch.pow(k_w, inv_n)
                return out_w.to(dtype=out_dt)
        if _is_non_integer_exponent(inv_n):
            return _zero_safe_pow(kappa, inv_n)
        return torch.pow(kappa, inv_n)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={getattr(self, 'n', None)!r})"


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
        if not (_is_finite_real(beta_min_f) and _is_finite_real(beta_max_f)):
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
        if (
            not t.dtype.is_floating_point
            and not t.dtype.is_complex
            and t.dtype != torch.bool
        ):
            t = t.to(dtype=torch.get_default_dtype())
        if b == 0 and B > 0 and t.dtype != torch.bool and not t.dtype.is_complex:
            # Promote low-precision intermediates to >= float32 so scaled backward
            # passes and large beta_max do not overflow at t = 1.
            out_dtype = t.dtype
            acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
            if (
                t.device.type != "mps"
                and acc_dtype == torch.float32
                and (
                    B > torch.finfo(torch.float32).max
                    or B < 2.0 * torch.finfo(torch.float32).tiny
                )
            ):
                acc_dtype = torch.float64
            t_acc = t.to(dtype=acc_dtype)
            # Mask +/-inf and extreme finite times where exp(-0.5 * T) underflows
            # identically to 0 (T >= 1600, even in float64) before squaring so
            # unselected rows cannot overflow (1 - t) * B and leak NaN into
            # 1st/2nd-order backward or JVP.
            tail_thresh = (3200.0 / B) ** 0.5
            is_inf_t = torch.isinf(t_acc) | (torch.abs(t_acc - 1.0) >= tail_thresh)
            safe_t = torch.where(is_inf_t, torch.ones_like(t_acc), t_acc)
            sqrt_half_B = (0.5 * B) ** 0.5
            if tail_thresh < math.sqrt(float(torch.finfo(acc_dtype).max)):
                # Unmasked (1 - t)^2 cannot overflow: keep the original evaluation order.
                T = 0.5 * (1 - safe_t) ** 2 * B
            else:
                # Multiply by sqrt(B/2) before squaring so tiny B (e.g. 1e-40) with
                # large finite t (1e20) does not overflow (1 - t)^2 prematurely.
                T = ((1.0 - safe_t) * sqrt_half_B).square()
            dT = -(1.0 - safe_t) * B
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
            out_dtype = t.dtype
            acc_dtype = torch.float32 if t.device.type == "mps" else torch.float64
            t_acc = t.to(dtype=acc_dtype)
            one_minus_t = 1 - t_acc
            # Halve before multiplying by b to avoid 2 * b overflow near finfo.max at t = 1,
            # and write dT = -B * (1 - t) - b * t so declining VP(1, 0) avoids cancellation near t = 0.
            T = one_minus_t * (b * (0.5 * (1.0 + t_acc)) + (0.5 * B) * one_minus_t)
            dT = -B * one_minus_t - b * t_acc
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
        # Promote fp16/bf16 intermediates to float32 (and float32 to float64 off MPS
        # when max(b, B) exceeds float32.max) so high-beta and scaled backward passes
        # do not overflow, and isolate variance == 0 (at t = 1) and tail T >= 1600.
        out_dtype = t.dtype
        if out_dtype in (torch.float16, torch.bfloat16):
            work_dt = torch.float32
        else:
            work_dt = out_dtype
        if (
            t.device.type != "mps"
            and work_dt == torch.float32
            and max(b, B) > torch.finfo(torch.float32).max
        ):
            work_dt = torch.float64
        t_w = t.to(dtype=work_dt) if work_dt != out_dtype else t
        one_minus_t = 1.0 - t_w
        # Mask tail/infinite times BEFORE squaring so unselected rows (e.g. t = +-1e38
        # or +-inf) never overflow one_minus_t * (B - b) and leak 0 * inf = NaN grads.
        # abs(1 - t) >= tail_1mt is True for infinite t and False for NaN t.
        if B == b:
            tail_1mt = 1600.0 / b
            is_tail = one_minus_t >= tail_1mt
        else:
            d_b = B - b
            beta_ratio = b / d_b
            tail_1mt = beta_ratio + math.hypot(
                beta_ratio, math.sqrt(3200.0) / math.sqrt(d_b)
            )
            is_tail = torch.abs(one_minus_t) >= tail_1mt
        # If tail_1mt is finite in work_dt and both dT and 0.5 * d_b stay safely
        # in-range (no overflow at tail_1mt and no subnormal underflow), tail rows
        # take 1 - t = tail_1mt (> 0): then T >= 1600 without cancellation,
        # exp(-0.5 * T) underflows to 0, and the outputs take their tail limits
        # (alpha_t = d_alpha_t = d_sigma_t = 0, sigma_t = 1) with a zero gradient
        # and no output masks (this path runs on every VP sample()). Otherwise
        # fall back to 1 - t = 0 with explicit output masks.
        finfo_w = torch.finfo(work_dt)
        fmax_w = float(finfo_w.max)
        ftiny_w = float(finfo_w.tiny)
        if B == b:
            # 1600 / b <= fmax_w already implies b >= 4 * ftiny_w, and dT = -b.
            mask_tail = not tail_1mt <= fmax_w
        else:
            mask_tail = not (
                tail_1mt <= fmax_w
                and d_b >= 4.0 * ftiny_w
                and tail_1mt * d_b + b <= 0.5 * fmax_w
            )
        safe_1mt = torch.where(is_tail, 0.0 if mask_tail else tail_1mt, one_minus_t)
        if B == b:
            T_w = safe_1mt * b
            dT_w = torch.full_like(t_w, -b)
        else:
            if tail_1mt < math.sqrt(float(torch.finfo(work_dt).max)):
                # Unmasked (1 - t)^2 cannot overflow: keep the original evaluation order.
                T_w = 0.5 * safe_1mt * safe_1mt * d_b + safe_1mt * b
            else:
                T_w = safe_1mt * (0.5 * d_b * safe_1mt + b)
            dT_w = safe_1mt * (-d_b) - b
        if not mask_tail:
            alpha_w = torch.exp(-0.5 * T_w)
            d_alpha_w = -0.5 * dT_w * alpha_w
            variance = -torch.expm1(-T_w)
            # The factored T form (tail_1mt >= sqrt(fmax_w)) can return T = -0.0 at its
            # zero crossing for t > 1, where sqrt(-0.0) / -0.0 would flip the sign of
            # sigma_t and d_sigma_t; keep the masks there.
            if (
                b < 4.0 * ftiny_w
                or (B != b and not tail_1mt < math.sqrt(fmax_w))
                or _needs_endpoint_grad_guard(t_w)
            ):
                is_zero = variance == 0
                safe_var = torch.where(is_zero, 1.0, variance)
                sqrt_var = torch.sqrt(safe_var)
                sigma_w = torch.where(is_zero, 0.0, sqrt_var)
                d_sigma_w = torch.where(
                    is_zero,
                    torch.copysign(sqrt_var.new_full((), float("inf")), dT_w),
                    0.5 * dT_w * (alpha_w * alpha_w) / sqrt_var,
                )
            else:
                # At variance == 0 (t == 1), sqrt(+0.0) == +0.0 and (-0.5 * b) / +0.0 == -inf.
                sigma_w = torch.sqrt(variance)
                d_sigma_w = 0.5 * dT_w * (alpha_w * alpha_w) / sigma_w
            if work_dt == out_dtype:
                return SchedulerOutput(
                    alpha_t=alpha_w,
                    sigma_t=sigma_w,
                    d_alpha_t=d_alpha_w,
                    d_sigma_t=d_sigma_w,
                )
            return SchedulerOutput(
                alpha_t=alpha_w.to(dtype=out_dtype),
                sigma_t=sigma_w.to(dtype=out_dtype),
                d_alpha_t=d_alpha_w.to(dtype=out_dtype),
                d_sigma_t=d_sigma_w.to(dtype=out_dtype),
            )
        safe_T_w = T_w
        safe_dT_w = torch.where(is_tail, dT_w.new_zeros(()), dT_w)
        alpha_fin = torch.exp(-0.5 * safe_T_w)
        alpha_w = torch.where(is_tail, alpha_fin.new_zeros(()), alpha_fin)
        d_alpha_w = torch.where(
            is_tail, alpha_fin.new_zeros(()), -0.5 * safe_dT_w * alpha_fin
        )
        variance = -torch.expm1(-safe_T_w)
        is_zero = (~is_tail) & (variance == 0)
        safe_var = torch.where(is_zero | is_tail, variance.new_ones(()), variance)
        sqrt_var = torch.sqrt(safe_var)
        sigma_w = torch.where(
            is_tail,
            sqrt_var.new_ones(()),
            torch.where(is_zero, sqrt_var.new_zeros(()), sqrt_var),
        )
        d_sigma_w = torch.where(
            is_tail,
            sqrt_var.new_zeros(()),
            torch.where(
                is_zero,
                torch.copysign(sqrt_var.new_full((), float("inf")), safe_dT_w),
                0.5 * safe_dT_w * (alpha_fin * alpha_fin) / sqrt_var,
            ),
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
        b = self.beta_min
        B = self.beta_max
        scale = max(b, B)
        if (
            calc_dtype == torch.float32
            and snr.device.type != "mps"
            and (
                (
                    b == 0.0
                    and B > 0.0
                    and (
                        B < float(torch.finfo(torch.float32).tiny)
                        or math.sqrt(2.0) / math.sqrt(B)
                        > float(torch.finfo(torch.float32).max)
                    )
                )
                or (b > 0.0 and scale < float(torch.finfo(torch.float32).tiny))
            )
        ):
            # Widen float32 to float64 off MPS for subnormal/tiny beta scales so
            # T, T / scale, and sqrt(2 * T / B) stay normal and differentiable.
            calc_dtype = torch.float64
        snr_calc = snr.to(dtype=calc_dtype)
        is_zero_snr = (snr_calc == 0) if not out_dtype.is_complex else None
        is_pos_inf_snr = torch.isposinf(snr_calc) if not out_dtype.is_complex else None
        if is_zero_snr is not None and is_pos_inf_snr is not None:
            safe_snr = torch.where(
                is_zero_snr | is_pos_inf_snr, torch.ones_like(snr_calc), snr_calc
            )
            log_snr = torch.log(safe_snr)
            # T = log1p(snr^-2) = logaddexp(0, x) with x = -2 * log(snr). For x < -40,
            # log1p(exp(x)) == exp(x) exactly; evaluate it directly there (masked) so
            # 2nd-order AD stays finite at huge snr, and keep logaddexp elsewhere.
            x_T = -2.0 * log_snr
            use_exp = x_T < -40.0
            x_lo = torch.where(use_exp, x_T, torch.zeros_like(x_T))
            x_hi = torch.where(use_exp, torch.zeros_like(x_T), x_T)
            T = torch.where(
                is_pos_inf_snr,
                torch.zeros_like(log_snr),
                torch.where(
                    use_exp,
                    torch.exp(x_lo),
                    torch.logaddexp(torch.zeros_like(x_hi), x_hi),
                ),
            )
        else:
            log_snr = torch.log(snr_calc)
            T = torch.logaddexp(torch.zeros_like(log_snr), -2.0 * log_snr)
        # For real b == 0 and B > 0, compute q = (sqrt(2) / sqrt(B)) * sqrt(T)
        # directly so T / B never enters the autograd graph (avoiding CUDA
        # div_scalar 1/B overflow, B-underflow 0/0, and near-boundary JVP NaN)
        # while keeping detached T/B == 0 underflow isolation at huge B (e.g. 1e20).
        if (
            b == 0.0
            and B > 0.0
            and is_zero_snr is not None
            and is_pos_inf_snr is not None
        ):
            finfo_c = torch.finfo(calc_dtype)
            if B <= 1.0:
                # For small/subnormal B (including normal B = finfo.tiny..256*tiny
                # where T itself can be subnormal at large SNR), evaluate q in
                # log-space at large SNR so value and derivative stay exact.
                half_log_2_over_B = 0.5 * (math.log(2.0) - math.log(B))
                log_fmax_c = math.log(float(finfo_c.max))
                # Only where T = snr^-2 or dT/dsnr = -2 / snr^3 leaves the normal range;
                # elsewhere sqrt(2 / B) * sqrt(T) keeps one rounding per step.
                use_asym_b0 = (-2.0 * log_snr.detach()) <= min(
                    -40.0, (2.0 / 3.0) * math.log(float(finfo_c.tiny))
                )
                is_pos_b0 = (
                    torch.isfinite(log_snr.detach())
                    & (~is_zero_snr)
                    & (~is_pos_inf_snr)
                )
                safe_ls_b0 = torch.where(
                    use_asym_b0 & is_pos_b0, log_snr, torch.zeros_like(log_snr)
                )
                log_q_b0 = half_log_2_over_B - safe_ls_b0
                q_ov_b0 = use_asym_b0 & is_pos_b0 & (log_q_b0.detach() >= log_fmax_c)
                q_asym_b0 = torch.exp(
                    torch.where(
                        use_asym_b0 & is_pos_b0 & (~q_ov_b0),
                        log_q_b0,
                        torch.zeros_like(log_snr),
                    )
                )
                is_inf_T = torch.isinf(T) | is_zero_snr | q_ov_b0
                is_zero_T = is_pos_inf_snr | ((~use_asym_b0) & (T == 0) & (~is_inf_T))
                safe_T = torch.where(
                    is_zero_T | is_inf_T | use_asym_b0, torch.ones_like(T), T
                )
                q_norm_b0 = (math.sqrt(2.0) / math.sqrt(B)) * torch.sqrt(safe_T)
                q_fin = torch.where(use_asym_b0 & is_pos_b0, q_asym_b0, q_norm_b0)
            else:
                if B > float(finfo_c.max):
                    t_over_b_zero = torch.isfinite(T.detach())
                else:
                    t_over_b_zero = (T.detach() / T.new_full((), B)) == 0
                is_inf_T = torch.isinf(T) | is_zero_snr
                is_zero_T = ((T == 0) | t_over_b_zero | is_pos_inf_snr) & (~is_inf_T)
                safe_T = torch.where(is_zero_T | is_inf_T, torch.ones_like(T), T)
                q_fin = (math.sqrt(2.0) / math.sqrt(B)) * torch.sqrt(safe_T)
            q = torch.where(
                is_zero_T,
                torch.zeros_like(T),
                torch.where(is_inf_T, torch.full_like(T, float("inf")), q_fin),
            )
            return (1.0 - q).to(dtype=out_dtype)
        # Normalize by scale = max(b, B) so b_s, B_s in [0, 1] never overflow b**2
        # (e.g. b=1e155) or underflow (e.g. b=B=1e-25) or blow up when b << B.
        b_s = b / scale
        B_s = B / scale
        finfo_s = None if out_dtype.is_complex else torch.finfo(calc_dtype)
        used_log_T_s = False
        if (
            finfo_s is not None
            and is_zero_snr is not None
            and is_pos_inf_snr is not None
            and scale < float(finfo_s.tiny)
        ):
            used_log_T_s = True
            # Subnormal scale in calc_dtype (e.g. b=B=1e-310 or 5e-324 in float64):
            # evaluate T / scale in log-space so represented ratios stay exact in
            # forward, reverse AD, and JVP even when T itself underflows to 0.
            log_scale = math.log(scale)
            log_fmax = math.log(float(finfo_s.max))
            # When -2 * log_snr <= -40, T = log1p(snr^-2) == exp(-2 * log_snr) to full
            # IEEE precision; otherwise T >= 4e-18 is normal and log(T) is exact.
            use_asym = (-2.0 * log_snr.detach()) <= -40.0
            safe_T_log = torch.where(
                (~use_asym) & (T.detach() > 0) & torch.isfinite(T.detach()),
                T,
                torch.ones_like(T),
            )
            log_T_s = torch.where(
                use_asym,
                -2.0 * log_snr - log_scale,
                torch.log(safe_T_log) - log_scale,
            )
            is_pos_valid = (
                torch.isfinite(log_snr.detach()) & (~is_zero_snr) & (~is_pos_inf_snr)
            )
            ov_log = is_pos_valid & (log_T_s.detach() >= log_fmax)
            safe_log_T_s = torch.where(
                is_pos_valid & (~ov_log), log_T_s, torch.zeros_like(log_T_s)
            )
            exp_T_s = torch.exp(safe_log_T_s)
            T_s_raw = torch.where(
                ov_log,
                torch.full_like(T, float("inf")),
                torch.where(is_pos_valid, exp_T_s, T),
            )
        elif finfo_s is not None and scale <= 1.0:
            # Divide by a 0-D tensor so CUDA uses true IEEE division instead of
            # div_scalar multiplying by 1.0 / scale == +inf when scale is tiny.
            T_s_raw = T / T.new_full((), scale)
        else:
            T_s_raw = T / scale
        two_T_s_inf = torch.isinf(2.0 * T_s_raw)
        is_inf_T = (
            (torch.isinf(T) | two_T_s_inf | is_zero_snr)
            if is_zero_snr is not None
            else (torch.isinf(T) | two_T_s_inf)
        )
        if used_log_T_s and is_pos_inf_snr is not None:
            is_zero_T = ((T_s_raw == 0) | is_pos_inf_snr) & (~is_inf_T)
        else:
            is_zero_T = (
                ((T == 0) | (T_s_raw == 0) | is_pos_inf_snr) & (~is_inf_T)
                if is_pos_inf_snr is not None
                else ((T == 0) | (T_s_raw == 0)) & (~is_inf_T)
            )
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

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"beta_min={getattr(self, 'beta_min', None)!r}, "
            f"beta_max={getattr(self, 'beta_max', None)!r})"
        )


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
        if t.dtype == torch.uint8:
            t = t.to(dtype=torch.get_default_dtype())
        if t.dtype.is_complex or not t.dtype.is_floating_point:
            sigma_t = (1 - t**2) ** 0.5
            return SchedulerOutput(
                alpha_t=t,
                sigma_t=sigma_t,
                d_alpha_t=torch.ones_like(t),
                d_sigma_t=-t.to(dtype=sigma_t.dtype) / sigma_t,
            )
        out_dtype = t.dtype
        work_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )
        t_w = t if work_dtype == out_dtype else t.to(dtype=work_dtype)
        # Use 1 - t^2 near 0 (exact small-t derivative) and (1 - t)*(1 + t) near
        # +-1 (<= 0.5 ULP accuracy near t = +-1).
        one_minus_t2 = torch.where(
            t_w.abs() < 0.5,
            1.0 - t_w * t_w,
            (1.0 - t_w) * (1.0 + t_w),
        )
        neg_t = -t_w
        if _needs_endpoint_grad_guard(t_w):
            is_zero = one_minus_t2 == 0
            safe_u = torch.where(is_zero, 1.0, one_minus_t2)
            sqrt_u = torch.sqrt(safe_u)
            sigma_w = torch.where(is_zero, 0.0, sqrt_u)
            d_sigma_w = torch.where(
                is_zero,
                torch.copysign(sqrt_u.new_full((), float("inf")), neg_t),
                neg_t / sqrt_u,
            )
        else:
            # At t == +-1, sqrt(+0.0) == +0.0 and (-t) / +0.0 == -+inf.
            sigma_w = torch.sqrt(one_minus_t2)
            d_sigma_w = neg_t / sigma_w
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=sigma_w if work_dtype == out_dtype else sigma_w.to(dtype=out_dtype),
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=(
                d_sigma_w if work_dtype == out_dtype else d_sigma_w.to(dtype=out_dtype)
            ),
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        if snr.dtype.is_complex:
            real_dt = snr.real.dtype
            big_thresh = 0.25 * math.sqrt(float(torch.finfo(real_dt).max))
            s_max = torch.maximum(snr.real.detach().abs(), snr.imag.detach().abs())
            use_scaled = (s_max > big_thresh) & torch.isfinite(s_max)
            safe_s = torch.where(use_scaled, s_max, s_max.new_ones(()))
            snr_u = torch.where(use_scaled, snr / safe_s, snr)
            inv_s = torch.where(use_scaled, 1.0 / safe_s, s_max.new_ones(()))
            return snr_u / torch.sqrt(snr_u * snr_u + inv_s * inv_s)
        if not snr.dtype.is_floating_point:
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

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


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

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
