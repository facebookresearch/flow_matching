# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, cast, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from flow_matching.path.scheduler import (
    CondOTScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.solver.solver import Solver
from flow_matching.solver.utils import _is_compiling
from flow_matching.utils import ModelWrapper, unsqueeze_to_match

_TORCH_MM = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])


def _mul_pow2(z: Tensor, exp: Tensor) -> Tensor:
    """Multiply ``z`` by ``2**exp`` using detached split constant powers of two."""
    e1 = torch.div(exp, 2, rounding_mode="trunc")
    e2 = exp - e1
    one = torch.ones(exp.shape, dtype=z.dtype, device=z.device)
    s1 = torch.ldexp(one, e1.clamp(-10000, 10000).to(torch.int32))
    s2 = torch.ldexp(one, e2.clamp(-10000, 10000).to(torch.int32))
    return (z * s1) * s2


def _extreme_poly_vel_pure(num: Tensor, t: Tensor, n: float) -> Tensor:
    """Compute ``(n * num) / t`` via ``frexp``/``ldexp`` without intermediate overflow/underflow."""
    m_n, e_n = math.frexp(n)
    _, e_num = torch.frexp(num.detach())
    _, e_t = torch.frexp(t.detach())
    e_num64 = e_num.to(torch.int64)
    e_t64 = e_t.to(torch.int64)
    m_num = _mul_pow2(num, -e_num64)
    m_t = _mul_pow2(t, -e_t64)
    return _mul_pow2((m_n * m_num) / m_t, e_num64 + e_n - e_t64)


class _ExtremePolyVelFn(torch.autograd.Function):
    """Exact overflow/underflow-free ``(n * num) / t`` with sibling-isolated VJPs."""

    generate_vmap_rule = True

    @staticmethod
    def forward(num: Tensor, t: Tensor, n: float) -> Tensor:
        return _extreme_poly_vel_pure(num, t, n)

    @staticmethod
    def setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        num, t, n = inputs
        ctx.save_for_backward(num, t)
        ctx.n = n

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> Tuple[Optional[Tensor], Optional[Tensor], None]:
        grad_out = grad_outputs[0]
        num, t = ctx.saved_tensors
        n: float = ctx.n
        m_n, e_n = math.frexp(n)
        _, e_g = torch.frexp(grad_out)
        _, e_t = torch.frexp(t)
        _, e_num = torch.frexp(num)
        e_g64 = e_g.to(torch.int64)
        e_t64 = e_t.to(torch.int64)
        e_num64 = e_num.to(torch.int64)
        m_g = _mul_pow2(grad_out, -e_g64)
        m_t = _mul_pow2(t, -e_t64)
        m_num = _mul_pow2(num, -e_num64)
        g_zero = grad_out == 0

        # Keep grad_out * safe_coeff when grad_out == 0 so stationary Hessians preserve
        # d(grad_num)/d(grad_out) = n / t while preventing 0 * inf = NaN sibling poisoning.
        coeff_num = _mul_pow2(m_n / m_t, e_n - e_t64)
        safe_cnum = torch.where(g_zero & (~torch.isfinite(coeff_num)), 0.0, coeff_num)
        grad_num = torch.where(
            g_zero,
            grad_out * safe_cnum,
            _mul_pow2((m_g * m_n) / m_t, e_g64 + e_n - e_t64),
        )

        gt_e = e_g64 + e_n + e_num64 - 2 * e_t64
        coeff_t = _mul_pow2(-(m_n * m_num) / (m_t * m_t), e_n + e_num64 - 2 * e_t64)
        safe_ct = torch.where(g_zero & (~torch.isfinite(coeff_t)), 0.0, coeff_t)
        # Only zero num == 0 when split powers in gt_e would overflow (0 * inf -> NaN),
        # preserving mixed derivatives d^2 v / (dx dt) = -n / t^2 at x = 0.
        max_split_exp = 2046 if num.dtype == torch.float64 else 254
        zero_num = (num == 0) & torch.isfinite(t) & (gt_e > max_split_exp)
        grad_t = torch.where(
            zero_num,
            0.0,
            torch.where(
                g_zero,
                grad_out * safe_ct,
                _mul_pow2(-((m_g * (m_n * m_num)) / (m_t * m_t)), gt_e),
            ),
        )
        return grad_num, grad_t, None


def _extreme_poly_vel(num: Tensor, t: Tensor, n: float) -> Tensor:
    """Evaluate ``(n * num) / t`` for extreme tiny ``n`` (``n * scale < 1``)."""
    orig_dtype = num.dtype
    widen = orig_dtype == torch.float32 and num.device.type != "mps"
    num_w = num.to(dtype=torch.float64) if widen else num
    t_w = t.to(dtype=torch.float64) if widen else t
    num_b, t_b = torch.broadcast_tensors(num_w, t_w)
    compiling = _is_compiling()
    needs_rev = torch.is_grad_enabled() and (num_b.requires_grad or t_b.requires_grad)
    if torch.jit.is_tracing() or (compiling and _TORCH_MM < (2, 4)) or not needs_rev:
        out_w = _extreme_poly_vel_pure(num_b, t_b, n)
    else:
        has_dual = (
            (not compiling and torch._C._are_functorch_transforms_active())
            or torch.autograd.forward_ad.unpack_dual(num_b).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(t_b).tangent is not None
        )
        if has_dual:
            out_w = _extreme_poly_vel_pure(num_b, t_b, n)
        else:
            out_w = cast(Tensor, _ExtremePolyVelFn.apply(num_b, t_b, n))
    return out_w.to(dtype=orig_dtype) if widen else out_w


def _validate_real_tensor(tensor: Any, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}.")
    if tensor.dtype.is_complex or tensor.dtype == torch.bool:
        raise TypeError(f"{name} must have a real numeric dtype, got {tensor.dtype}.")
    return tensor


def _promote_float_dtype(d1: torch.dtype, d2: torch.dtype) -> torch.dtype:
    if d1.is_complex or d2.is_complex or d1 == torch.bool or d2 == torch.bool:
        raise TypeError("SDESolver and score conversions require real numeric dtypes.")
    if d1 == d2 and d1.is_floating_point:
        return d1
    if d1 == torch.float64 or d2 == torch.float64:
        return torch.float64
    return torch.float32


def _is_finite_real(val: float) -> bool:
    """IEEE finiteness check that traces cleanly under torch.compile(..., dynamic=True)."""
    return val == val and abs(val) < float("inf")


def _validate_non_neg_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value}.") from exc
    if not _is_finite_real(out):
        raise ValueError(f"{name} must be finite, got {value}.")
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return out


def _validate_step_size(step_size: Any) -> float:
    """Validate and convert ``step_size`` (real scalar or single-element Tensor/ndarray) to float."""
    if isinstance(step_size, Tensor):
        if (
            step_size.numel() != 1
            or step_size.dtype == torch.bool
            or step_size.dtype.is_complex
        ):
            raise TypeError(
                f"step_size tensor must be a single-element real tensor, got shape "
                f"{tuple(step_size.shape)} and dtype {step_size.dtype}."
            )
        out = float(step_size.detach().item())
    elif isinstance(step_size, np.ndarray):
        if step_size.size != 1 or step_size.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"step_size array must be a single-element real array, got shape "
                f"{step_size.shape} and dtype {step_size.dtype}."
            )
        out = float(step_size.item())
    elif isinstance(step_size, (bool, np.bool_)) or not isinstance(
        step_size, numbers.Real
    ):
        raise TypeError(
            f"step_size must be a real number, single-element tensor/array, or None, "
            f"got {type(step_size).__name__}."
        )
    else:
        try:
            out = float(step_size)
        except OverflowError as exc:
            raise ValueError(f"step_size must be finite, got {step_size}.") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"step_size must be positive and finite, got {step_size}.")
    return out


def _align_time_to_state(t: Tensor, state: Tensor) -> Tensor:
    t_aligned = t.to(device=state.device) if t.device != state.device else t
    while t_aligned.ndim > state.ndim and t_aligned.shape[-1] == 1:
        t_aligned = t_aligned.squeeze(-1)
    if t_aligned.ndim > state.ndim:
        raise ValueError(
            f"Tensor shape {tuple(t.shape)} cannot broadcast to state shape {tuple(state.shape)}."
        )
    if 0 < t_aligned.ndim < state.ndim:
        t_aligned = unsqueeze_to_match(t_aligned, state)
    if t_aligned.ndim == state.ndim and any(
        m != 1 and m != s for m, s in zip(t_aligned.shape, state.shape)
    ):
        raise ValueError(
            f"Tensor shape {tuple(t.shape)} cannot broadcast to state shape {tuple(state.shape)}."
        )
    return t_aligned


def _scheduler_score_terms(
    scheduler: Scheduler, t_b: Tensor, acc_dtype: torch.dtype
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(alpha_t, sigma_sq, d_alpha_t, denom)`` for general schedulers.

    Here ``denom = sigma_t * (d_alpha_t * sigma_t - alpha_t * d_sigma_t)``.
    Concrete ``VPScheduler`` and ``LinearVPScheduler`` instances use exact
    closed-form ``alpha_t``-free formulas directly.
    """
    sched_out = scheduler(t_b)
    alpha_t = sched_out.alpha_t.to(dtype=acc_dtype)
    sigma_t = sched_out.sigma_t.to(dtype=acc_dtype)
    d_alpha_t = sched_out.d_alpha_t.to(dtype=acc_dtype)
    d_sigma_t = sched_out.d_sigma_t.to(dtype=acc_dtype)
    sigma_sq = sigma_t.square()
    denom = sigma_t * (d_alpha_t * sigma_t - alpha_t * d_sigma_t)
    return alpha_t, sigma_sq, d_alpha_t, denom


def _is_terminal_nonsingular(scheduler: Scheduler) -> bool:
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        return True
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        return float(scheduler.beta_min) > 0.0 and float(scheduler.beta_max) > 0.0
    return False


def _vp_beta_and_masks(
    scheduler: VPScheduler, t_b: Tensor, acc_dtype: torch.dtype
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return ``(beta_t, is_src_inf, is_sing)`` for concrete ``VPScheduler``.

    Uses non-cancelling convex interpolation ``b_min * t + b_max * (1 - t)``
    (exact even for extreme declining ratios like ``VPScheduler(1.0, 1e-8)``
    at ``t = 0``), and evaluates in ``float64`` (non-MPS) when ``b_min`` or
    ``b_max`` is near ``finfo(acc_dtype).max`` or ``finfo(acc_dtype).tiny``.
    """
    b_min = float(scheduler.beta_min)
    b_max = float(scheduler.beta_max)
    t_det = t_b.detach()
    is_src_inf = (
        torch.isneginf(t_det)
        if b_max > b_min
        else torch.zeros_like(t_det, dtype=torch.bool)
    )
    if b_min == 0.0 and b_max > 0.0:
        is_src_inf = is_src_inf | torch.isposinf(t_det)
    non_fin = ~torch.isfinite(t_det)
    t_clean = torch.where(non_fin, t_b.new_full((), 0.5), t_b)
    finfo = torch.finfo(acc_dtype)
    ab_min, ab_max = abs(b_min), abs(b_max)
    if ab_min > 0.0 and ab_max > 0.0:
        min_pos = min(ab_min, ab_max)
    elif ab_min > 0.0 or ab_max > 0.0:
        min_pos = max(ab_min, ab_max)
    else:
        min_pos = 1.0
    needs_f64 = (
        acc_dtype != torch.float64
        and t_b.device.type != "mps"
        and (
            max(ab_min, ab_max) > 0.25 * float(finfo.max)
            or min_pos < 4.0 * float(finfo.tiny)
        )
    )
    if b_min == b_max:
        work_dtype = torch.float64 if needs_f64 else acc_dtype
        beta_w = t_clean.to(dtype=work_dtype) * 0.0 + b_min
        is_sing = (
            (non_fin & (~is_src_inf))
            | (beta_w.detach() == 0.0)
            | (~torch.isfinite(beta_w.detach()))
        )
        return beta_w, is_src_inf, is_sing
    if needs_f64:
        t_w = t_clean.to(dtype=torch.float64)
        beta_w = b_min * t_w + b_max * (1.0 - t_w)
        is_sing = (
            (non_fin & (~is_src_inf))
            | (beta_w.detach() == 0.0)
            | (~torch.isfinite(beta_w.detach()))
        )
        return beta_w, is_src_inf, is_sing
    beta_t = b_min * t_clean + b_max * (1.0 - t_clean)
    is_sing = (
        (non_fin & (~is_src_inf))
        | (beta_t.detach() == 0.0)
        | (~torch.isfinite(beta_t.detach()))
    )
    return beta_t, is_src_inf, is_sing


def _poly_one_minus_t_pow(t_safe: Tensor, n: float) -> Tensor:
    """Compute ``1 - t^n`` accurately everywhere while preserving derivatives at ``t = 0``.

    For ``n == 1``, returns ``1 - t`` directly. Otherwise keeps direct ``1 - t^n``
    on the non-cancelling small-power side (``t^n <= 0.5``, preserving exact
    derivatives at ``t = 0`` for ``n >= 1``) and switches to ``-expm1(n * log(t))``
    when ``t^n > 0.5`` (avoiding cancellation both near ``t = 1`` and for tiny ``n``).
    """
    if n == 1.0:
        return 1.0 - t_safe
    t_pow = t_safe.pow(n)
    use_expm1 = (t_safe > 0.0) & (t_pow > 0.5)
    near_one = t_safe > 0.5
    delta = torch.where(use_expm1 & near_one, t_safe - 1.0, torch.zeros_like(t_safe))
    t_pos = torch.where(use_expm1 & ~near_one, t_safe, torch.ones_like(t_safe))
    log_t = torch.where(near_one, torch.log1p(delta), torch.log(t_pos))
    return torch.where(use_expm1, -torch.expm1(n * log_t), 1.0 - t_pow)


def _expm1_over_z(z: Tensor) -> Tensor:
    """Compute ``expm1(z) / z`` accurately near ``z = 0`` with smooth high-order AD."""
    small = z.detach().abs() <= 0.01
    zs = torch.where(small, z, z.new_zeros(()))
    zl = torch.where(small, z.new_ones(()), z)
    poly = 1.0 + zs * (
        0.5
        + zs
        * (
            (1.0 / 6.0)
            + zs
            * (
                (1.0 / 24.0)
                + zs * ((1.0 / 120.0) + zs * ((1.0 / 720.0) + zs * (1.0 / 5040.0)))
            )
        )
    )
    return torch.where(small, poly, torch.expm1(zl) / zl)


def _poly_one_minus_t_over_omt(t_c: Tensor, omt_c: Tensor, n: float) -> Tensor:
    """Compute ``(1 - t) / (1 - t^n)`` without ``0 / 0`` derivative cancellation near ``t = 1``.

    Uses exact algebraic cancellation ``1 / (1 + t)`` for ``n == 2``,
    ``1 / (1 + t + t^2)`` for ``n == 3``, and ``E(z) / (n * E(n * z))`` with
    ``z = log1p(t - 1)`` and ``E(z) = expm1(z) / z`` for general ``n > 0``
    (exact across all ``n`` from ``1e-8`` to ``1e5`` including ``Poly(8192)``).
    """
    if n == 2.0:
        return 1.0 / (1.0 + t_c)
    if n == 3.0:
        return 1.0 / (1.0 + t_c + t_c * t_c)
    z = torch.log1p(t_c - 1.0)
    nz = n * z
    # Fall back to (1 - t) / omt_c only when n * z would overflow or underflow expm1 cleanly.
    use_ez = torch.isfinite(nz.detach()) & (nz.detach().abs() < 60.0)
    z_s = torch.where(use_ez, z, z.new_zeros(()))
    nz_s = torch.where(use_ez, nz, nz.new_zeros(()))
    # Divide by scalar n OUTSIDE E(z) / E(n*z) so (n * E(nz))^2 never underflows
    # to 0 in backward for tiny n (e.g. 2^-80 in fp32 or 2^-550 in fp64), and
    # mask unselected fallback operands so omt_c^2 never underflows to 0 either.
    ez_ratio = (_expm1_over_z(z_s) / _expm1_over_z(nz_s)) / n
    t_fb = torch.where(use_ez, t_c.new_full((), 0.5), t_c)
    omt_fb = torch.where(use_ez, omt_c.new_ones(()), omt_c)
    return torch.where(use_ez, ez_ratio, (1.0 - t_fb) / omt_fb)


def _exact_poly_exponent(scheduler: Scheduler) -> Optional[float]:
    """Return polynomial exponent ``n`` for built-in ``CondOTScheduler`` or ``PolynomialConvexScheduler``."""
    cls = scheduler.__class__
    if cls is CondOTScheduler:
        return 1.0
    if (
        isinstance(scheduler, PolynomialConvexScheduler)
        and cls is PolynomialConvexScheduler
    ):
        return float(scheduler.n)
    return None


def _bool_flags_cpu(flags: Tensor) -> Optional[List[bool]]:
    """Unwrap non-batched functorch/forward-AD wrappers and read 1-D bool flags on CPU.

    Returns ``None`` only under ``torch.compile`` or ``torch.vmap`` (``BatchedTensor``),
    so ``eager``, ``torch.func.grad``, and ``torch.func.jvp`` all retain zero-model-call
    pre-flight validation and zero-diffusion ``score_model`` skipping across PyTorch 2.1-2.16.
    """
    if _is_compiling():
        return None
    if not torch._C._are_functorch_transforms_active():
        primal, tangent = torch.autograd.forward_ad.unpack_dual(flags.detach())
        if tangent is None:
            return [bool(f) for f in primal.cpu().tolist()]
        return [bool(flags[i].item()) for i in range(flags.shape[0])]
    t = flags.detach()
    while True:
        if torch._C._functorch.is_batchedtensor(t):
            return None
        if torch._C._functorch.is_gradtrackingtensor(t):
            t = torch._C._functorch.get_unwrapped(t)
            continue
        primal, tangent = torch.autograd.forward_ad.unpack_dual(t)
        if tangent is not None:
            t = primal
            continue
        break
    # Inside active functorch grad/jvp on PyTorch 2.1-2.5, calling .tolist()
    # on a re-wrapped CPU tensor raises "doesn't have storage", whereas one
    # .detach().cpu().unbind() performs ONE D2H transfer and reads bool(f) cleanly.
    return [bool(f) for f in t.detach().cpu().unbind()]


def _poly_direct_numer(
    t: Tensor, u: Tensor, x: Tensor, n: float, fmax: float
) -> Tensor:
    """Compute ``(t / n) * u - x`` without ``t / n`` overflowing to ``inf * 0 = NaN`` for tiny ``n``."""
    if n == 1.0:
        return t * u - x
    if n >= 4.0 / fmax:
        return (t / n) * u - x
    return (t * u) / n - x


def _poly_score_from_precomputed(
    u: Tensor,
    x: Tensor,
    t_b: Tensor,
    n: float,
    acc_dtype: torch.dtype,
    one_minus_t_pow: Tensor,
    is_cusp_zero: Tensor,
    is_sing_one: Tensor,
    active_mask: Optional[Tensor] = None,
    *,
    t_known_le_half: bool = False,
    one_m_t_over_omt_pre: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Evaluate cancellation-free & overflow-safe polynomial score for any ``n > 0``."""
    skip = is_cusp_zero | is_sing_one
    if active_mask is not None:
        skip = skip | (~active_mask)
        singular_mask = active_mask & is_sing_one
    else:
        singular_mask = is_sing_one

    finfo = torch.finfo(acc_dtype)
    fmax = float(finfo.max)
    # For ultra-tiny subnormal n (e.g. n = 1e-40 or 2^-128 in float32), compute
    # 1 - t^n and the direct quotient in float64 (non-MPS) so CUDA expm1f does
    # not flush omt to 0 and t / n never overflows to inf * 0 = NaN.
    if (
        acc_dtype != torch.float64
        and t_b.device.type != "mps"
        and n < 4.0 * float(finfo.tiny)
    ):
        t_safe64 = torch.where(skip, t_b.new_full((), 0.5), t_b).to(dtype=torch.float64)
        omt64 = _poly_one_minus_t_pow(t_safe64, n)
        u64 = u.to(dtype=torch.float64)
        x64 = x.to(dtype=torch.float64)
        score64 = ((t_safe64 * u64) / n - x64) / omt64
        score_poly = score64.to(dtype=acc_dtype)
        return torch.where(is_cusp_zero, -x, score_poly), singular_mask

    needs_grad_mask = (
        _is_compiling()
        or (
            torch.is_grad_enabled()
            and (u.requires_grad or x.requires_grad or t_b.requires_grad)
        )
        or torch._C._are_functorch_transforms_active()
    )
    if not needs_grad_mask and t_known_le_half:
        # For t <= 0.5 under no_grad, direct ((t / n) * u - x) / (1 - t^n) has zero
        # near-1 cancellation, subtracts BEFORE dividing so 0.65 * fmax stays finite,
        # and matches the masked branch bitwise (independent of autograd/compile state).
        numer = _poly_direct_numer(t_b, u, x, n, fmax)
        score_poly = numer / one_minus_t_pow
        return torch.where(is_cusp_zero, -x, score_poly), singular_mask

    t_safe = torch.where(skip, t_b.new_full((), 0.5), t_b)
    omt_safe = torch.where(skip, one_minus_t_pow.new_full((), 0.5), one_minus_t_pow)
    t_d = t_safe.detach()
    omt_d = omt_safe.detach()
    n_omt_d = n * omt_d
    # Require n * omt_d > finfo.tiny (not merely > 0) so neither 1 / (n * omt)
    # nor its backward square overflows/underflows for tiny n (e.g. 2^-64 fp32, 2^-512 fp64).
    scalar_ok = (t_d > 0.5) & (n_omt_d > float(finfo.tiny)) & torch.isfinite(n_omt_d)
    if n == 1.0:
        ratio = omt_safe  # (1 - t) / (1 - t) is not used for n == 1
    elif one_m_t_over_omt_pre is not None:
        ratio = one_m_t_over_omt_pre
    else:
        # Evaluate (1 - t) / (1 - t^n) at t = 0.75 where scalar_ok is False so
        # log1p(t - 1) at t = 0 or subnormal omt at tiny n cannot leak NaN grads.
        t_rt = torch.where(scalar_ok, t_safe, t_safe.new_full((), 0.75))
        omt_rt = torch.where(
            scalar_ok,
            omt_safe,
            omt_safe.new_full((), max(1.0 - 0.75**n, float(finfo.tiny))),
        )
        ratio = _poly_one_minus_t_over_omt(t_rt, omt_rt, n)

    # Use cancellation-free (t*(u - n*x))/(n*(1 - t^n)) - ((1 - t)/(1 - t^n))*x
    # near t = 1 when u is close to n*x AND neither n*x nor the quotient can
    # overflow finfo.max; otherwise use direct ((t/n)*u - x)/(1 - t^n).
    u_d = u.detach()
    x_d = x.detach()
    nx_d = x_d if n == 1.0 else (n * x_d)
    diff_d = (u_d - nx_d).abs()
    # Divide diff_d * t_d by n rather than multiplying 0.25 * fmax by n so n > 4 never overflows.
    # inf / NaN in n * x or u - n * x fail the finite overflow bound below, so no
    # separate isfinite() masks are needed on the full state.
    use_cancel = (
        scalar_ok
        & (diff_d <= 0.25 * (nx_d.abs() + u_d.abs()))
        & ((diff_d * t_d) / n <= (0.25 * fmax) * omt_d)
    )
    if not needs_grad_mask:
        # Under no_grad, unselected torch.where branches cannot leak backward NaN, so
        # skip the masking temporaries while keeping the exact division arithmetic of
        # the masked branch below (bitwise identical across no_grad, grad, and compile).
        if n == 1.0:
            score_cancel = (t_safe * (u - x)) / (1.0 - t_safe) - x
            score_direct = (t_safe * u - x) / (1.0 - t_safe)
        else:
            score_cancel = (t_safe * (u - n * x)) / (n * omt_safe) - ratio * x
            score_direct = _poly_direct_numer(t_safe, u, x, n, fmax) / omt_safe
        score_poly = torch.where(use_cancel, score_cancel, score_direct)
        return torch.where(is_cusp_zero, -x, score_poly), singular_mask

    zero_x = u.new_zeros(())
    half_t = t_safe.new_full((), 0.5)
    t_c = torch.where(use_cancel, t_safe, half_t)
    u_c = torch.where(use_cancel, u, zero_x)
    x_c = torch.where(use_cancel, x, zero_x)
    t_r = torch.where(use_cancel, t_safe.new_zeros(()), t_safe)
    u_r = torch.where(use_cancel, zero_x, u)
    x_r = torch.where(use_cancel, zero_x, x)
    if n == 1.0:
        score_cancel = (t_c * (u_c - x_c)) / (1.0 - t_c) - x_c
        score_direct = (t_r * u_r - x_r) / (1.0 - t_r)
    else:
        omt_c = torch.where(use_cancel, omt_safe, half_t)
        omt_r = torch.where(use_cancel, omt_safe.new_ones(()), omt_safe)
        ratio_c = torch.where(use_cancel, ratio, ratio.new_ones(()))
        score_cancel = (t_c * (u_c - n * x_c)) / (n * omt_c) - ratio_c * x_c
        score_direct = _poly_direct_numer(t_r, u_r, x_r, n, fmax) / omt_r
    score_poly = torch.where(use_cancel, score_cancel, score_direct)
    score_poly = torch.where(is_cusp_zero, -x, score_poly)
    return score_poly, singular_mask


def _vp_score_from_beta(
    u: Tensor,
    x: Tensor,
    beta_t: Tensor,
    is_src_inf: Tensor,
    is_sing: Tensor,
    active_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Evaluate exact alpha-cancellation-free VPScheduler score ``(2 / beta(t)) * u - x``."""
    skip = is_src_inf | is_sing
    if active_mask is not None:
        skip = skip | (~active_mask)
        singular_mask = active_mask & is_sing
    else:
        singular_mask = is_sing
    beta_safe = torch.where(skip, beta_t.new_ones(()), beta_t)
    # Use float64 arithmetic for widened extreme beta (e.g. 1e-40 or 1e50), and
    # fused addcmul(-x, u, 2 / beta) for normal beta so:
    # - u = 5*b, x = 4*b at beta = 1 returns exact 6*b without 2*u overflow,
    # - beta = 2 preserves exact VJP at grad_output = 0.75*fmax and u = minsub!
    if beta_safe.dtype != u.dtype:
        score_vp = (
            (2.0 * u.to(dtype=beta_safe.dtype)) / beta_safe
            - x.to(dtype=beta_safe.dtype)
        ).to(dtype=u.dtype)
    else:
        # Write 1.0 / (0.5 * beta_safe) instead of 2.0 / beta_safe so DivBackward0
        # evaluates -grad_out / (0.5 * beta)^2 instead of (-grad_out * 2.0) / beta^2,
        # preventing 2 * grad_out overflow on e.g. u = 5 * 2^125, VP(2, 1)!
        inv_beta = 1.0 / (0.5 * beta_safe)
        inv_ok = torch.isfinite(inv_beta.detach())
        safe_inv = torch.where(inv_ok, inv_beta, inv_beta.new_ones(()))
        u_fma = torch.where(inv_ok, u, u.new_zeros(()))
        score_fma = torch.addcmul(-x, u_fma, safe_inv)
        u_div = torch.where(inv_ok, u.new_zeros(()), u)
        beta_div = torch.where(inv_ok, beta_safe.new_ones(()), beta_safe)
        score_div = (2.0 * u_div) / beta_div - x
        score_vp = torch.where(inv_ok, score_fma, score_div)
    score_vp = torch.where(is_src_inf, -x, score_vp)
    return score_vp, singular_mask


def _compute_score_from_velocity(
    u: Tensor,
    x: Tensor,
    t_b: Tensor,
    scheduler: Scheduler,
    acc_dtype: torch.dtype,
) -> Tuple[Tensor, Tensor]:
    """Unified score-from-velocity computation for ``velocity_to_score``.

    Returns ``(score, singular_mask)`` where ``singular_mask`` flags elements
    at a singular schedule point (``denom == 0`` or non-finite), masking
    singular rows before differentiation so sibling gradients stay finite.
    """
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        t_d = t_b.detach()
        is_sing = (~torch.isfinite(t_d)) | (t_d.abs() > 1.0)
        t_safe = torch.where(is_sing, t_b.new_full((), 0.5), t_b)
        return t_safe * u - x, is_sing

    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        # On VPScheduler, d_alpha_t = 0.5 * beta(1 - t) * alpha_t and denom = d_alpha_t,
        # so alpha_t cancels identically: (alpha_t * u - d_alpha_t * x) / denom == (2/beta)*u - x.
        # Avoids alpha_t underflow to 0 in float32 at large beta_max (e.g. beta_max=1000, t=0).
        beta_t, is_src_inf, is_sing = _vp_beta_and_masks(scheduler, t_b, acc_dtype)
        return _vp_score_from_beta(u, x, beta_t, is_src_inf, is_sing)

    n_poly = _exact_poly_exponent(scheduler)
    if n_poly is not None:
        n = n_poly
        t_det = t_b.detach()
        is_cusp_zero = (t_det == 0.0) & (n < 1.0)
        is_sing_one = t_det == 1.0
        skip = is_cusp_zero | is_sing_one
        t_safe = torch.where(skip, t_b.new_full((), 0.5), t_b)
        one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
        return _poly_score_from_precomputed(
            u,
            x,
            t_b,
            n,
            acc_dtype,
            one_minus_t_pow,
            is_cusp_zero,
            is_sing_one,
        )

    with torch.no_grad():
        a_probe, _, da_probe, d_probe = _scheduler_score_terms(
            scheduler, t_b.detach(), acc_dtype
        )
        needs_source = (a_probe == 0.0) & (
            (d_probe == 0.0) | (~torch.isfinite(da_probe)) | (~torch.isfinite(d_probe))
        )
        singular_non_src = (~needs_source) & (
            (d_probe == 0.0) | (~torch.isfinite(d_probe))
        )

    skip_non_src = needs_source | singular_non_src
    surr_t = t_b.new_full((), 0.5)
    t_safe_non_src = torch.where(skip_non_src, surr_t, t_b)
    alpha_t, _, d_alpha_t, denom = _scheduler_score_terms(
        scheduler, t_safe_non_src, acc_dtype
    )
    t_safe_src = torch.where(needs_source, t_b, surr_t)
    sigma_sq_src = scheduler(t_safe_src).sigma_t.to(dtype=acc_dtype).square()
    safe_sigma_sq = torch.where(needs_source, sigma_sq_src, sigma_sq_src.new_ones(()))
    score_reg = (alpha_t * u - d_alpha_t * x) / denom
    score = torch.where(needs_source, -x / safe_sigma_sq, score_reg)
    return score, singular_non_src


def velocity_to_score(
    velocity: Tensor,
    x_t: Tensor,
    t: Tensor,
    scheduler: Scheduler,
) -> Tensor:
    r"""Convert a marginal velocity field :math:`u_t(x)` to the score :math:`\nabla \log p_t(x)`.

    Valid for any affine Gaussian probability path
    :math:`X_t = \alpha_t X_1 + \sigma_t X_0` with standard Gaussian source
    :math:`X_0 \sim \mathcal{N}(0, I)` **independent of** :math:`X_1` (Flow
    Matching Guide §4.8.3; dependent couplings require an explicit score model):

    .. math::

        \nabla \log p_t(x)
        = \frac{\alpha_t \, u_t(x) - \dot{\alpha}_t \, x}{\sigma_t \, (\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t)}.

    At :math:`\alpha_t = 0` (:math:`t = 0`), evaluates the exact Gaussian source
    score :math:`-x / \sigma_t^2` while preserving exact derivatives for
    non-singular schedules (including ``CondOTScheduler``, ``LinearVPScheduler``,
    ``PolynomialConvexScheduler(n >= 1)``). For variance-preserving schedulers
    with non-vanishing terminal derivative (``LinearVPScheduler`` and
    ``VPScheduler`` with ``beta_min > 0`` and ``beta_max > 0``), remains finite
    at :math:`t = 1`.
    At singular terminal endpoints where the denominator vanishes (for example
    :math:`t = 1` on non-VP schedulers), returns ``NaN`` on the affected rows
    while isolating gradients of finite sibling rows. ``LinearVPScheduler``
    also returns ``NaN`` for non-finite ``t`` and ``|t| > 1``, where
    :math:`\sigma_t = \sqrt{1 - t^2}` is undefined.

    Args:
        velocity (Tensor): Marginal velocity :math:`u_t(x)`, shape ``(...,)``.
        x_t (Tensor): State tensor :math:`x_t`, matching ``velocity.shape``.
        t (Tensor): Time tensor (scalar or broadcastable to ``x_t``).
        scheduler (Scheduler): Affine path scheduler providing
            ``(alpha_t, sigma_t, d_alpha_t, d_sigma_t)``.

    Raises:
        TypeError: If ``scheduler`` is not a ``Scheduler`` instance, inputs are
            not real tensors, or dtypes are complex/boolean.
        ValueError: If ``velocity.shape != x_t.shape`` or ``t`` cannot
            broadcast to ``x_t.shape``.

    Returns:
        Tensor: Score tensor :math:`\nabla \log p_t(x)` with shape ``x_t.shape``
        (``NaN`` at singular terminal points where the denominator vanishes).
    """
    _validate_real_tensor(velocity, "velocity")
    _validate_real_tensor(x_t, "x_t")
    _validate_real_tensor(t, "t")
    if not isinstance(scheduler, Scheduler):
        raise TypeError(
            f"scheduler must be a Scheduler instance, got {type(scheduler).__name__}."
        )
    if velocity.shape != x_t.shape:
        raise ValueError(
            f"velocity and x_t must have the same shape, got {tuple(velocity.shape)} and {tuple(x_t.shape)}."
        )
    out_dtype = _promote_float_dtype(velocity.dtype, x_t.dtype)
    acc_dtype = (
        torch.float64
        if (out_dtype == torch.float64 or t.dtype == torch.float64)
        else torch.float32
    )
    u = velocity.to(dtype=acc_dtype)
    x = x_t.to(dtype=acc_dtype)
    t_b = _align_time_to_state(t, x).to(dtype=acc_dtype)

    score, singular = _compute_score_from_velocity(u, x, t_b, scheduler, acc_dtype)
    score = torch.where(singular, torch.full_like(score, float("nan")), score)
    return score.to(dtype=out_dtype)


def score_to_velocity(
    score: Tensor,
    x_t: Tensor,
    t: Tensor,
    scheduler: Scheduler,
) -> Tensor:
    r"""Convert a score function :math:`\nabla \log p_t(x)` to the marginal velocity :math:`u_t(x)`.

    Inverse of :func:`velocity_to_score` for an affine Gaussian probability path
    :math:`X_t = \alpha_t X_1 + \sigma_t X_0` with standard Gaussian source
    :math:`X_0 \sim \mathcal{N}(0, I)` **independent of** :math:`X_1` (Flow
    Matching Guide §4.8.3):

    .. math::

        u_t(x)
        = \frac{\dot{\alpha}_t \, x + \sigma_t \, (\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t) \, \nabla \log p_t(x)}{\alpha_t}.

    At singular source points where :math:`\alpha_t = 0` (:math:`t = 0`),
    velocity is not uniquely identifiable from the source score alone; returns
    ``NaN`` on those rows while isolating gradients of finite sibling rows.
    ``LinearVPScheduler`` also returns ``NaN`` for non-finite ``t`` and
    ``|t| > 1``, where :math:`\sigma_t = \sqrt{1 - t^2}` is undefined.

    Args:
        score (Tensor): Score :math:`\nabla \log p_t(x)`, shape ``(...,)``.
        x_t (Tensor): State tensor :math:`x_t`, matching ``score.shape``.
        t (Tensor): Time tensor (scalar or broadcastable to ``x_t``).
        scheduler (Scheduler): Affine path scheduler providing
            ``(alpha_t, sigma_t, d_alpha_t, d_sigma_t)``.

    Raises:
        TypeError: If ``scheduler`` is not a ``Scheduler`` instance, inputs are
            not real tensors, or dtypes are complex/boolean.
        ValueError: If ``score.shape != x_t.shape`` or ``t`` cannot broadcast
            to ``x_t.shape``.

    Returns:
        Tensor: Marginal velocity :math:`u_t(x)` with shape ``x_t.shape``
        (``NaN`` at singular source points where :math:`\alpha_t = 0`).
    """
    _validate_real_tensor(score, "score")
    _validate_real_tensor(x_t, "x_t")
    _validate_real_tensor(t, "t")
    if not isinstance(scheduler, Scheduler):
        raise TypeError(
            f"scheduler must be a Scheduler instance, got {type(scheduler).__name__}."
        )
    if score.shape != x_t.shape:
        raise ValueError(
            f"score and x_t must have the same shape, got {tuple(score.shape)} and {tuple(x_t.shape)}."
        )
    out_dtype = _promote_float_dtype(score.dtype, x_t.dtype)
    acc_dtype = (
        torch.float64
        if (out_dtype == torch.float64 or t.dtype == torch.float64)
        else torch.float32
    )
    s = score.to(dtype=acc_dtype)
    x = x_t.to(dtype=acc_dtype)
    t_b = _align_time_to_state(t, x).to(dtype=acc_dtype)
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        t_d = t_b.detach()
        is_invalid = (~torch.isfinite(t_d)) | (t_d == 0.0) | (t_d.abs() > 1.0)
        t_safe = torch.where(is_invalid, t_b.new_full((), 0.5), t_b)
        vel_lvp = (x + s) / t_safe
        vel_lvp = torch.where(is_invalid, vel_lvp.new_full((), float("nan")), vel_lvp)
        return vel_lvp.to(dtype=out_dtype)

    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        # Exact alpha_t-cancellation-free formula: (d_alpha_t * (x + s)) / alpha_t
        # == 0.5 * beta(1 - t) * (x + s). Stays finite even when alpha_t underflows
        # to 0 in float32 at large beta_max (e.g. beta_max=1000, t=0), while
        # masking non-finite t BEFORE multiplying so sibling rows keep finite grads.
        non_fin = ~torch.isfinite(t_b.detach())
        beta_t, _, _ = _vp_beta_and_masks(scheduler, t_b, acc_dtype)
        beta_safe = torch.where(non_fin, beta_t.new_zeros(()), beta_t)
        half_beta = 0.5 * beta_safe
        if half_beta.dtype != acc_dtype:
            x_w = x.to(dtype=half_beta.dtype)
            s_w = s.to(dtype=half_beta.dtype)
            vel_vp = (half_beta * (x_w + s_w)).to(dtype=acc_dtype)
        else:
            # Sum x + s first whenever opposite-signed or |x| + |s| <= 0.5 * fmax
            # (so s = -x cancels to exact 0.0 without FMA rounding noise or
            # half_beta * x overflow); only distribute half_beta * x + half_beta * s
            # when same-signed large x + s would overflow finfo.max.
            fmax_vp = float(torch.finfo(acc_dtype).max)
            x_d, s_d = x.detach(), s.detach()
            dist_sum = (x_d * s_d > 0.0) & ((x_d.abs() + s_d.abs()) > 0.5 * fmax_vp)
            zero_v = x.new_zeros(())
            x_c = torch.where(dist_sum, zero_v, x)
            s_c = torch.where(dist_sum, zero_v, s)
            x_p = torch.where(dist_sum, x, zero_v)
            s_p = torch.where(dist_sum, s, zero_v)
            vel_sum = half_beta * (x_c + s_c)
            vel_dist = half_beta * x_p + half_beta * s_p
            vel_vp = torch.where(dist_sum, vel_dist, vel_sum)
        vel_vp = torch.where(non_fin, vel_vp.new_full((), float("nan")), vel_vp)
        return vel_vp.to(dtype=out_dtype)

    n_poly = _exact_poly_exponent(scheduler)
    if n_poly is not None:
        n = n_poly
        is_zero = t_b.detach() == 0.0
        t_safe = torch.where(is_zero, t_b.new_full((), 0.5), t_b)
        scale = 2.0 ** (63 if acc_dtype == torch.float32 else 510)
        if n * scale < 1.0:
            # For extreme tiny n (< 2^-63 in fp32 or < 2^-510 in fp64), t^n > 0.5 for
            # every representable positive t in (0, 1]; bypass t_safe.pow(n) (whose
            # backward n * t^(n-1) overflows at subnormal t) and factor exponents via
            # frexp/ldexp so v, d/dx, d/ds, and d/dt stay exact without overflow,
            # underflow, or unselected-sibling NaN poisoning.
            one_minus_t_pow = -torch.expm1(n * torch.log(t_safe))
            vel_poly = _extreme_poly_vel(x + one_minus_t_pow * s, t_safe, n)
            vel_poly = torch.where(
                is_zero, vel_poly.new_full((), float("nan")), vel_poly
            )
            return vel_poly.to(dtype=out_dtype)
        t_pow = t_safe.pow(n)
        one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
        small_pow = t_pow < 0.5
        if n > 1.0:
            # Guard against t^n underflow (e.g. Poly(2) at float32 t = 2^-80 where
            # t^2 = 2^-160 -> 0) ONLY when t^n is tiny and neither split term can
            # overflow finfo.max. Mask use_split rows OUT of the unsplit branch
            # AND evaluate the split branch in float64 (non-MPS) so 1 / t^2 in
            # backward never overflows to inf * 0 = NaN on selected or sibling rows.
            fmax = float(torch.finfo(acc_dtype).max)
            uf_thresh = 1e-10 if acc_dtype == torch.float32 else 1e-100
            t_d = t_safe.detach()
            s_d = s.detach()
            xs_d = (x.detach() + s_d).abs()
            t_nm1_d = t_d.pow(n - 1.0)
            use_split = (
                (t_pow.detach() < uf_thresh)
                & (xs_d <= (0.25 * fmax / n) * t_d)
                & (s_d.abs() * t_nm1_d <= (0.25 * fmax / n))
            )
            one_t = t_safe.new_ones(())
            zero_x = x.new_zeros(())
            t_ns = torch.where(use_split, one_t, t_safe)
            x_ns = torch.where(use_split, zero_x, x)
            s_ns = torch.where(use_split, zero_x, s)
            t_pow_ns = torch.where(use_split, one_t, t_pow)
            omt_ns = torch.where(use_split, one_t, one_minus_t_pow)
            numer_ns = torch.where(
                small_pow, (x_ns + s_ns) - t_pow_ns * s_ns, x_ns + omt_ns * s_ns
            )
            vel_unsplit = n * (numer_ns / t_ns)

            t_sp = torch.where(use_split, t_safe, one_t)
            x_sp = torch.where(use_split, x, zero_x)
            s_sp = torch.where(use_split, s, zero_x)
            # Associate as n * ((x + s) / t) so DivBackward0 evaluates -(a/t)/t
            # instead of (-n / t^2) * a (avoiding inf * 0 = NaN even at float64 t=2^-550!).
            vel_split = n * ((x_sp + s_sp) / t_sp) - (n * t_sp.pow(n - 1.0)) * s_sp
            vel_poly = torch.where(use_split, vel_split, vel_unsplit)
        else:
            numer = torch.where(small_pow, (x + s) - t_pow * s, x + one_minus_t_pow * s)
            # Use (n / t) * numer whenever n / t and its derivative n / t^2 are
            # finite (so Poly(0.5) at t = 0.25, x = 3 * 2^125 returns exact 6 * 2^125
            # without numer / t overflowing). Otherwise (all ordinary n >= 2^-63 /
            # 2^-510 reach here with n * scale >= 1), scale numer and t by the same
            # power of two so (n * numer) / t stays in range with only t-shaped work
            # (13 full-size ops).
            t_d = t_safe.detach()
            div_first = (~torch.isfinite(n / t_d)) | (~torch.isfinite(n / (t_d * t_d)))
            one_t = t_safe.new_ones(())
            zero_n = numer.new_zeros(())
            t_df = torch.where(div_first, t_safe, one_t)
            num_df = torch.where(div_first, numer, zero_n)
            vel_df = (num_df * (n * scale)) / (t_df * scale)
            t_nf = torch.where(div_first, one_t, t_safe)
            num_nf = torch.where(div_first, zero_n, numer)
            vel_poly = torch.where(div_first, vel_df, (n / t_nf) * num_nf)
        vel_poly = torch.where(is_zero, vel_poly.new_full((), float("nan")), vel_poly)
        return vel_poly.to(dtype=out_dtype)

    with torch.no_grad():
        a_probe, _, _, _ = _scheduler_score_terms(scheduler, t_b.detach(), acc_dtype)
        is_zero_alpha = a_probe == 0.0
    t_safe = torch.where(is_zero_alpha, torch.full_like(t_b, 0.5), t_b)
    alpha_t, _, d_alpha_t, denom = _scheduler_score_terms(scheduler, t_safe, acc_dtype)
    velocity = (d_alpha_t * x + denom * s) / alpha_t
    velocity = torch.where(
        is_zero_alpha, torch.full_like(velocity, float("nan")), velocity
    )
    return velocity.to(dtype=out_dtype)


def _subdivide_time_grid(
    raw_grid_dev: Tensor,
    grid_cpu: Tensor,
    step_size: float,
    acc_dtype: torch.dtype,
) -> Tuple[Tensor, List[int]]:
    """Differentiably subdivide each requested interval so every ``0 < dt <= step_size``."""
    pieces: List[Tensor] = []
    snap_indices: List[int] = [0]
    cursor = 0
    n_req = int(grid_cpu.shape[0])
    for k in range(n_req - 1):
        seg_len = float((grid_cpu[k + 1] - grid_cpu[k]).item())
        raw_ratio = seg_len / step_size
        if not math.isfinite(raw_ratio) or raw_ratio > 10_000_000.0:
            raise ValueError(
                f"step_size={step_size} is too small for time_grid segment length {seg_len}."
            )
        n_sub = max(1, int(math.ceil(raw_ratio)))
        t_a = raw_grid_dev[k]
        t_b = raw_grid_dev[k + 1]
        if n_sub == 1:
            pieces.append(t_a.unsqueeze(0))
        else:
            fracs = torch.arange(
                n_sub, device=raw_grid_dev.device, dtype=acc_dtype
            ) / float(n_sub)
            pieces.append(t_a + fracs * (t_b - t_a))
        cursor += n_sub
        snap_indices.append(cursor)
    pieces.append(raw_grid_dev[-1].unsqueeze(0))
    t_steps = torch.cat(pieces, dim=0)
    if not _is_compiling():
        t_chk = t_steps.detach()
        if not bool((t_chk[1:] > t_chk[:-1]).all().item()):
            raise ValueError(
                f"step_size={step_size} produces non-representable duplicate steps in {acc_dtype} "
                "on time_grid. Use a larger step_size or higher precision (e.g. float64)."
            )
    return t_steps, snap_indices


def _singular_times_mask_eager(
    scheduler: Scheduler, eval_times: Tensor, acc_dtype: torch.dtype
) -> Tensor:
    """Fast pre-flight mask (0 model evaluations) for singular endpoints on ``eval_times``."""
    t_det = eval_times.detach().to(dtype=acc_dtype)
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        return (~torch.isfinite(t_det)) | (t_det.abs() > 1.0)
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        _, _, is_sing = _vp_beta_and_masks(scheduler, t_det, acc_dtype)
        return is_sing
    if _exact_poly_exponent(scheduler) is not None:
        return t_det == 1.0
    with torch.no_grad():
        a_p, _, da_p, d_p = _scheduler_score_terms(scheduler, t_det, acc_dtype)
        needs_src = (a_p == 0.0) & (
            (d_p == 0.0) | (~torch.isfinite(da_p)) | (~torch.isfinite(d_p))
        )
        return (~needs_src) & ((d_p == 0.0) | (~torch.isfinite(d_p)))


def _precompute_schedule_table(
    scheduler: Scheduler,
    eval_times: Tensor,
    acc_dtype: torch.dtype,
    t_le_half_list: Optional[List[bool]] = None,
    active_steps: Optional[Tensor] = None,
) -> Tuple[str, Tuple[Any, ...]]:
    """Vectorized one-shot precomputation of score-inference schedule terms for ``eval_times``."""
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        t_det = eval_times.detach()
        is_sing = (~torch.isfinite(t_det)) | (t_det.abs() > 1.0)
        t_safe = torch.where(is_sing, eval_times.new_full((), 0.5), eval_times)
        return ("linear_vp", (t_safe, is_sing))
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        beta_all, is_src_inf, is_sing = _vp_beta_and_masks(
            scheduler, eval_times, acc_dtype
        )
        return ("vp", (beta_all, is_src_inf, is_sing))
    n_poly = _exact_poly_exponent(scheduler)
    if n_poly is not None:
        t_det = eval_times.detach()
        is_cusp_zero = (t_det == 0.0) & (n_poly < 1.0)
        is_sing_one = t_det == 1.0
        t_safe = torch.where(
            is_cusp_zero | is_sing_one, eval_times.new_full((), 0.5), eval_times
        )
        omt_all = _poly_one_minus_t_pow(t_safe, n_poly)
        if n_poly == 1.0:
            one_m_t_over_omt_all: Optional[Tensor] = None
        else:
            near = t_safe.detach() > 0.5
            t_rt = torch.where(near, t_safe, t_safe.new_full((), 0.75))
            omt_rt = torch.where(
                near, omt_all, omt_all.new_full((), 1.0 - 0.75**n_poly)
            )
            one_m_t_over_omt_all = _poly_one_minus_t_over_omt(t_rt, omt_rt, n_poly)
        return (
            "poly",
            (
                n_poly,
                omt_all,
                is_cusp_zero,
                is_sing_one,
                t_le_half_list,
                one_m_t_over_omt_all,
            ),
        )

    with torch.no_grad():
        a_p, _, da_p, d_p = _scheduler_score_terms(
            scheduler, eval_times.detach(), acc_dtype
        )
        needs_src = (a_p == 0.0) & (
            (d_p == 0.0) | (~torch.isfinite(da_p)) | (~torch.isfinite(d_p))
        )
        sing_non_src = (~needs_src) & ((d_p == 0.0) | (~torch.isfinite(d_p)))
    # Mask skipped g(t) == 0 steps to the interior surrogate BEFORE evaluating
    # scheduler(eval_times) so an inactive cusp at t = 0 cannot leak 0 * (-inf)
    # into time_grid.grad via select_backward on another active step.
    skip_non_src = needs_src | sing_non_src
    src_active = needs_src
    if active_steps is not None:
        skip_non_src = skip_non_src | (~active_steps)
        src_active = needs_src & active_steps
    surr_t = eval_times.new_full((), 0.5)
    t_safe_non_src = torch.where(skip_non_src, surr_t, eval_times)
    alpha_all, _, d_alpha_all, denom_all = _scheduler_score_terms(
        scheduler, t_safe_non_src, acc_dtype
    )
    t_safe_src = torch.where(src_active, eval_times, surr_t)
    sigma_sq_src = scheduler(t_safe_src).sigma_t.to(dtype=acc_dtype).square()
    safe_sigma_sq = torch.where(src_active, sigma_sq_src, sigma_sq_src.new_ones(()))
    # Expand all 6 outputs to eval_times.shape so custom Schedulers returning 0-D
    # scalar derivatives (e.g. d_alpha_t = t.new_tensor(1.0)) index cleanly by step_idx.
    return (
        "general",
        (
            alpha_all.expand_as(eval_times),
            d_alpha_all.expand_as(eval_times),
            denom_all.expand_as(eval_times),
            needs_src.expand_as(eval_times),
            safe_sigma_sq.expand_as(eval_times),
            sing_non_src.expand_as(eval_times),
        ),
    )


def _score_from_precomputed_step(
    u: Tensor,
    x: Tensor,
    t_step: Tensor,
    step_idx: int,
    sched_table: Tuple[str, Tuple[Any, ...]],
    acc_dtype: torch.dtype,
    active_mask: Optional[Tensor],
) -> Tuple[Tensor, Tensor]:
    """Compute score for step ``step_idx`` from a vectorized ``_precompute_schedule_table`` result."""
    kind, data = sched_table
    if kind == "linear_vp":
        t_safe_all, is_sing_all = data
        is_sing = is_sing_all[step_idx]
        singular_mask = (active_mask & is_sing) if active_mask is not None else is_sing
        return t_safe_all[step_idx] * u - x, singular_mask
    if kind == "vp":
        beta_all, is_neg_inf_all, is_sing_all = data
        return _vp_score_from_beta(
            u,
            x,
            beta_all[step_idx],
            is_neg_inf_all[step_idx],
            is_sing_all[step_idx],
            active_mask,
        )
    if kind == "poly":
        (
            n_poly,
            omt_all,
            is_cusp_all,
            is_sing_all,
            t_le_half_list,
            one_m_t_over_omt_all,
        ) = data
        return _poly_score_from_precomputed(
            u,
            x,
            t_step,
            n_poly,
            acc_dtype,
            omt_all[step_idx],
            is_cusp_all[step_idx],
            is_sing_all[step_idx],
            active_mask,
            t_known_le_half=(
                t_le_half_list[step_idx] if t_le_half_list is not None else False
            ),
            one_m_t_over_omt_pre=(
                one_m_t_over_omt_all[step_idx]
                if one_m_t_over_omt_all is not None
                else None
            ),
        )
    alpha_all, d_alpha_all, denom_all, needs_src_all, safe_ssq_all, sing_all = data
    needs_src = needs_src_all[step_idx]
    sing_ns = sing_all[step_idx]
    singular_mask = (active_mask & sing_ns) if active_mask is not None else sing_ns
    score_reg = (alpha_all[step_idx] * u - d_alpha_all[step_idx] * x) / denom_all[
        step_idx
    ]
    score = torch.where(needs_src, -x / safe_ssq_all[step_idx], score_reg)
    return score, singular_mask


class SDESolver(Solver):
    r"""Continuous-time stochastic differential equation (SDE) solver for affine flows.

    Integrates the marginal-preserving stochastic flow SDE (Flow Matching Guide
    §9.7 Eq. 9.38 and §10.4 Eqs. 10.14–10.15):

    .. math::

        \mathrm{d}X_t
        = \Bigl[u_t(X_t) + \frac{g(t)^2}{2} \nabla \log p_t(X_t)\Bigr] \mathrm{d}t
        + g(t) \, \mathrm{d}W_t,

    where :math:`u_t` is the velocity model, :math:`g(t) \ge 0` is the
    diffusion coefficient, and :math:`\nabla \log p_t(x)` is either supplied via
    ``score_model`` or derived automatically from ``velocity_model`` and
    ``scheduler`` using :func:`velocity_to_score` (valid for an independent
    standard Gaussian source :math:`X_0 \sim \mathcal{N}(0, I)` independent of
    :math:`X_1`; dependent couplings require an explicit ``score_model``).

    Supports ``method="euler_maruyama"`` (1st-order Euler-Maruyama) and
    ``method="heun"`` (2nd-order stochastic Heun predictor-corrector for
    additive noise, using trapezoidal RMS diffusion
    :math:`g_{\text{rms}} = \sqrt{\tfrac{1}{2}(g(t_0)^2 + g(t_1)^2)}` across
    each interval—so vanishing ``g(1) = 0`` alone does not make the last Heun
    interval noise-free unless ``g`` vanishes across the full interval).
    Callable ``diffusion_coeff(t)`` callbacks must be pure deterministic
    functions of ``t``. Setting ``diffusion_coeff=0.0`` recovers the
    deterministic ODE without consuming RNG or evaluating the score.

    Note:
        When supplying an explicit ``score_model``, in eager mode calls are
        skipped whenever ``g(t) == 0`` for all batch elements at that step
        (both with ``enable_grad=False`` and ``enable_grad=True``), so a
        ``score_model`` that draws random numbers (for example dropout in
        train mode) or has hooks or other side effects is called only at steps
        with some ``g(t) > 0``, and its fixed-seed results depend on
        ``diffusion_coeff``; under
        ``torch.compile`` (or mixed-batch ``g`` where some rows are non-zero),
        ``score_model`` must remain finite and differentiable wherever evaluated. When inferring the score from
        ``velocity_model`` and a terminal-singular scheduler whose denominator
        :math:`\sigma_t(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t)`
        vanishes at :math:`t = 1` (such as ``CondOTScheduler`` or
        ``PolynomialConvexScheduler``), evaluating with :math:`g(1) > 0` raises
        ``ValueError`` before running the integration loop (0 model evaluations
        for constant or callable ``diffusion_coeff``). Under ``torch.compile``,
        constant non-zero ``diffusion_coeff`` with a terminal-singular
        scheduler is rejected loudly because runtime grid endpoints cannot be
        checked without a graph break; use a vanishing callable ``g(t)``,
        supply an explicit ``score_model``, or use ``LinearVPScheduler`` /
        ``VPScheduler(beta_min > 0, beta_max > 0)``.

    Args:
        velocity_model (Union[ModelWrapper, Callable[..., Tensor]]): Velocity
            field :math:`u_t(x)` accepting ``(x=..., t=..., **model_extras)``.
        scheduler (Optional[Scheduler]): Affine Gaussian scheduler used to
            derive :math:`\nabla \log p_t(x)` from ``velocity_model`` when
            ``score_model`` is ``None``. Defaults to ``None``.
        score_model (Optional[Union[ModelWrapper, Callable[..., Tensor]]]):
            Optional explicit score model :math:`\nabla \log p_t(x)` accepting
            ``(x=..., t=..., **model_extras)``. Takes precedence over
            ``scheduler`` when provided. Defaults to ``None``.

    Raises:
        TypeError: If ``velocity_model`` or ``score_model`` is not callable, or
            ``scheduler`` is not a ``Scheduler`` instance or ``None``.
    """

    def __init__(
        self,
        velocity_model: Union[ModelWrapper, Callable[..., Tensor]],
        scheduler: Optional[Scheduler] = None,
        score_model: Optional[Union[ModelWrapper, Callable[..., Tensor]]] = None,
    ) -> None:
        super().__init__()
        if not callable(velocity_model):
            raise TypeError(
                f"velocity_model must be callable, got {type(velocity_model).__name__}."
            )
        if scheduler is not None and not isinstance(scheduler, Scheduler):
            raise TypeError(
                f"scheduler must be a Scheduler instance or None, got {type(scheduler).__name__}."
            )
        if score_model is not None and not callable(score_model):
            raise TypeError(
                f"score_model must be callable or None, got {type(score_model).__name__}."
            )
        self.velocity_model = velocity_model
        self.scheduler = scheduler
        self.score_model = score_model

    def extra_repr(self) -> str:
        """Return a concise parameter summary for ``repr(self)``."""
        sched = getattr(self, "scheduler", None)
        if sched is None:
            return "scheduler=None"
        return f"scheduler={type(sched).__name__}"

    def _eval_diffusion_coeff(
        self,
        diffusion_coeff: Union[float, Callable[[Tensor], Union[float, Tensor]]],
        t: Tensor,
        acc_dtype: torch.dtype,
    ) -> Tensor:
        if callable(diffusion_coeff):
            raw = diffusion_coeff(t)
            if isinstance(raw, Tensor):
                _validate_real_tensor(raw, "diffusion_coeff(t)")
                return raw.to(device=t.device, dtype=acc_dtype)
            g_val = _validate_non_neg_float(raw, "diffusion_coeff(t)")
            return torch.full((), g_val, device=t.device, dtype=acc_dtype)
        return torch.full((), float(diffusion_coeff), device=t.device, dtype=acc_dtype)

    def _drift(
        self,
        x: Tensor,
        t: Tensor,
        g_aligned: Tensor,
        is_zero_diffusion: bool,
        state_dtype: torch.dtype,
        acc_dtype: torch.dtype,
        preserve_time_dtype: bool,
        skip_score_call: bool,
        model_extras: dict[str, Any],
        step_idx: Optional[int] = None,
        sched_table: Optional[Tuple[str, Tuple[Any, ...]]] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        x_model = x.to(dtype=state_dtype) if x.dtype != state_dtype else x
        t_model = (
            t
            if (preserve_time_dtype or t.dtype == state_dtype)
            else t.to(dtype=state_dtype)
        )
        u_raw = self.velocity_model(x=x_model, t=t_model, **model_extras)
        if not isinstance(u_raw, Tensor) or u_raw.shape != x.shape:
            got = (
                tuple(u_raw.shape)
                if isinstance(u_raw, Tensor)
                else type(u_raw).__name__
            )
            raise ValueError(
                f"velocity_model must return a Tensor with shape {tuple(x.shape)}, got {got}."
            )
        u_t = u_raw.to(dtype=acc_dtype)
        if is_zero_diffusion or skip_score_call:
            return u_t, None

        has_g = g_aligned > 0.0

        if self.score_model is not None:
            s_raw = self.score_model(x=x_model, t=t_model, **model_extras)
            if not isinstance(s_raw, Tensor) or s_raw.shape != x.shape:
                got = (
                    tuple(s_raw.shape)
                    if isinstance(s_raw, Tensor)
                    else type(s_raw).__name__
                )
                raise ValueError(
                    f"score_model must return a Tensor with shape {tuple(x.shape)}, got {got}."
                )
            s_t = s_raw.to(dtype=acc_dtype)
            # Mask inactive g == 0 rows BEFORE multiplying by g so g = 0 * s = inf
            # never produces NaN in forward or backward on mixed-batch schedules, and
            # associate as (0.5 * g) * (g * s_safe) to prevent g^2 * 0 overflow.
            s_safe = torch.where(has_g, s_t, s_t.new_zeros(()))
            score_term = (0.5 * g_aligned) * (g_aligned * s_safe)
            return u_t + score_term, None

        sched = self.scheduler
        if sched is None:
            raise ValueError(
                "Either scheduler or score_model must be provided when diffusion_coeff is non-zero."
            )
        # Match velocity_model's rounded input state when integrating half-precision
        # states in float32 so (t * u(x_model) - x_score) / (1 - t) does not amplify
        # half-precision state rounding error by 1 / (1 - t) near t = 1.
        x_score = x_model.to(dtype=acc_dtype) if x.dtype != state_dtype else x
        score_t, singular_mask = _score_from_precomputed_step(
            u_t,
            x_score,
            t,
            step_idx if step_idx is not None else 0,
            (
                sched_table
                if sched_table is not None
                else _precompute_schedule_table(sched, t.reshape(1), acc_dtype)
            ),
            acc_dtype,
            active_mask=has_g,
        )
        active_ok = has_g & (~singular_mask)
        score_safe = torch.where(active_ok, score_t, score_t.new_zeros(()))
        score_term = torch.where(
            singular_mask,
            u_t.new_full((), float("nan")),
            (0.5 * g_aligned) * (g_aligned * score_safe),
        )
        return u_t + score_term, singular_mask.any()

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler_maruyama",
        diffusion_coeff: Union[float, Callable[[Tensor], Union[float, Tensor]]] = 0.0,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        generator: Optional[torch.Generator] = None,
        preserve_time_dtype: Optional[bool] = None,
        **model_extras: Any,
    ) -> Tensor:
        r"""Sample from the stochastic flow SDE along ``time_grid``.

        When ``step_size=None``, the integration loop performs zero per-step
        CUDA host-device synchronizations (and zero total CUDA syncs when using
        ``torch.compile(..., fullgraph=True)`` or default ``time_grid=None``
        with ``diffusion_coeff=0.0``). Under ``torch.compile`` or
        ``torch.func.vmap``, runtime validation of ``time_grid`` and callable
        ``diffusion_coeff(t)`` values is skipped (to avoid graph breaks and host
        reads of batched values).

        Args:
            x_init (Tensor): Initial state :math:`X_{t_0}` with shape
                ``(batch_size, ...)``.
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]):
                Maximum fixed step size (positive real scalar or single-element
                ``Tensor`` / ``np.ndarray``). When ``None``, steps directly
                along ``time_grid``. A ``Tensor`` ``step_size`` is read once at
                setup to select the discrete substep count via ``ceil`` (it is
                not differentiated; ``time_grid`` and model parameter gradients
                remain available when ``enable_grad=True``).
            method (str): Numerical scheme: ``"euler_maruyama"`` or ``"heun"``.
                Defaults to ``"euler_maruyama"``.
            diffusion_coeff (Union[float, Callable[[Tensor], Union[float, Tensor]]]):
                Non-negative diffusion coefficient :math:`g(t)`. Defaults to
                ``0.0`` (deterministic ODE).
            time_grid (Optional[Tensor]): 1-D strictly increasing real tensor.
                Defaults to ``torch.tensor([0.0, 1.0])``.
            return_intermediates (bool): If ``True``, return stacked states at
                every point in ``time_grid`` with shape
                ``(len(time_grid), *x_init.shape)``. Defaults to ``False``.
            enable_grad (bool): Whether to keep autograd enabled during
                integration. Defaults to ``False``.
            generator (Optional[torch.Generator]): Optional RNG for reproducible
                Brownian increments. Defaults to ``None``.
            preserve_time_dtype (Optional[bool]): Controls the dtype of scalar
                step times ``t`` passed to ``velocity_model`` / ``score_model``.
                When ``None`` (default) or ``False``, casts ``t`` to
                ``x_init.dtype`` (matching models that concatenate ``x`` and
                ``t`` into a low-precision layer). When ``True``, keeps ``t`` in
                the solver's accumulation dtype (at least ``float32``,
                preserving ``float64`` ``time_grid``). Pass
                ``preserve_time_dtype=True`` to differentiate with respect to a
                ``time_grid`` wider than ``x_init.dtype`` (for example a
                ``float32`` grid with ``float16`` states): through the cast, the
                model's backward pass rounds the time gradient to
                ``x_init.dtype``, which can overflow to ``inf`` in ``float16``.
                Note that casting near-endpoint times to ``bfloat16`` /
                ``float16`` can round values such as ``0.999`` up to ``1.0``
                (causing singularities or marginal bias for endpoint-sensitive
                half-precision models); pass ``preserve_time_dtype=True`` to
                prevent that rounding. Defaults to ``None``.
            **model_extras (Any): Additional keyword arguments forwarded to
                ``velocity_model`` (and ``score_model`` if provided).

        Note:
            If ``velocity_model`` or ``score_model`` uses CUDA graphs (for
            example ``torch.compile(..., mode="reduce-overhead")``), return a
            fresh tensor from each call (such as ``out.clone()``) with
            ``method="heun"``, which holds the predictor stage output across
            model calls.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``method`` is unknown, ``step_size <= 0`` (or needs
                more than ``10_000_000`` substeps per ``time_grid`` segment),
                ``diffusion_coeff < 0``, ``time_grid`` is not 1-D strictly
                increasing finite with length ``>= 2``, non-zero diffusion
                lacks both ``scheduler`` and ``score_model``, ``velocity_model``
                or ``score_model`` returns a shape other than ``x_init.shape``,
                or score inference hits a singular endpoint (or a
                ``LinearVPScheduler`` time with ``|t| > 1``) with ``g(t) > 0``
                (or uses constant ``g > 0`` with a terminal-singular scheduler
                under ``torch.compile``).
            RuntimeError: If ``generator`` lives on a different device than
                ``x_init``.

        Returns:
            Tensor: Final sample (shape ``x_init.shape``) or stacked trajectory
            (shape ``(len(time_grid), *x_init.shape)`` when
            ``return_intermediates=True``).
        """
        if method not in ("euler_maruyama", "heun"):
            raise ValueError(
                f"method must be 'euler_maruyama' or 'heun', got {method!r}."
            )
        if type(return_intermediates) is not bool:
            raise TypeError(
                f"return_intermediates must be a bool, got {type(return_intermediates).__name__}."
            )
        if type(enable_grad) is not bool:
            raise TypeError(
                f"enable_grad must be a bool, got {type(enable_grad).__name__}."
            )
        if preserve_time_dtype is not None and type(preserve_time_dtype) is not bool:
            raise TypeError(
                f"preserve_time_dtype must be a bool or None, got {type(preserve_time_dtype).__name__}."
            )
        preserve_time_flag = bool(preserve_time_dtype)
        if not isinstance(x_init, Tensor) or not x_init.is_floating_point():
            raise TypeError(
                f"x_init must be a floating-point tensor, got {type(x_init).__name__ if not isinstance(x_init, Tensor) else x_init.dtype}."
            )

        is_zero_diffusion = False
        if not callable(diffusion_coeff):
            g_const = _validate_non_neg_float(diffusion_coeff, "diffusion_coeff")
            is_zero_diffusion = g_const == 0.0
            diffusion_arg: Union[float, Callable[[Tensor], Union[float, Tensor]]] = (
                g_const
            )
        else:
            diffusion_arg = diffusion_coeff

        if (
            not is_zero_diffusion
            and self.scheduler is None
            and self.score_model is None
        ):
            raise ValueError(
                "Either scheduler or score_model must be provided to SDESolver when diffusion_coeff is non-zero."
            )

        compiling = _is_compiling()
        if (
            compiling
            and not is_zero_diffusion
            and not callable(diffusion_arg)
            and self.score_model is None
            and self.scheduler is not None
            and not _is_terminal_nonsingular(self.scheduler)
        ):
            raise ValueError(
                "Under torch.compile, constant non-zero diffusion_coeff with a terminal-singular "
                "scheduler cannot verify that time_grid avoids singular endpoints without a graph break. "
                "Use a vanishing diffusion_coeff(t) schedule, provide an explicit score_model, or use "
                "LinearVPScheduler / VPScheduler(beta_min > 0, beta_max > 0)."
            )

        if generator is not None:
            if not isinstance(generator, torch.Generator):
                raise TypeError(
                    f"generator must be a torch.Generator or None, got {type(generator).__name__}."
                )
            gen_dev = generator.device
            if gen_dev.type != x_init.device.type or (
                gen_dev.index is not None and gen_dev.index != x_init.device.index
            ):
                raise RuntimeError(
                    f"Expected a '{x_init.device}' generator device but found '{gen_dev}'."
                )

        step_size_f: Optional[float] = (
            _validate_step_size(step_size) if step_size is not None else None
        )

        state_dtype = x_init.dtype
        if time_grid is None:
            acc_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32
            raw_grid = torch.cat(
                (
                    torch.zeros((1,), device=x_init.device, dtype=acc_dtype),
                    torch.ones((1,), device=x_init.device, dtype=acc_dtype),
                )
            )
            skip_grid_check = True
        else:
            _validate_real_tensor(time_grid, "time_grid")
            if time_grid.ndim != 1 or time_grid.shape[0] < 2:
                raise ValueError(
                    f"time_grid must be a 1-D tensor with at least 2 points, got shape {tuple(time_grid.shape)}."
                )
            acc_dtype = (
                torch.float64
                if (state_dtype == torch.float64 or time_grid.dtype == torch.float64)
                else torch.float32
            )
            raw_grid = time_grid
            skip_grid_check = False

        with torch.set_grad_enabled(enable_grad):
            if step_size_f is None:
                if not skip_grid_check and not compiling:
                    grid_to_check = raw_grid.detach().to(dtype=acc_dtype)
                    valid_grid = (
                        torch.isfinite(grid_to_check).all()
                        & (grid_to_check[1:] > grid_to_check[:-1]).all()
                    )
                    grid_flags = _bool_flags_cpu(valid_grid.unsqueeze(0))
                    if grid_flags is not None and not grid_flags[0]:
                        raise ValueError(
                            "time_grid must contain finite, strictly increasing values."
                        )
                t_steps = raw_grid.to(device=x_init.device, dtype=acc_dtype)
                snap_indices = list(range(t_steps.shape[0]))
            elif skip_grid_check:
                raw_ratio = 1.0 / step_size_f
                if not math.isfinite(raw_ratio) or raw_ratio > 10_000_000.0:
                    raise ValueError(
                        f"step_size={step_size} is too small for default [0.0, 1.0] time_grid."
                    )
                n_sub = max(1, int(math.ceil(raw_ratio)))
                # Pin the terminal 1.0 explicitly rather than arange(n_sub + 1) / n_sub:
                # CUDA div_scalar multiplies by 1/n_sub, which rounds n_sub * (1/n_sub)
                # below 1.0 (e.g. n_sub = 41 -> 0.99999994) and would skip t = 1.0 checks.
                t_steps = torch.cat(
                    (
                        torch.arange(n_sub, device=x_init.device, dtype=acc_dtype)
                        / float(n_sub),
                        torch.ones((1,), device=x_init.device, dtype=acc_dtype),
                    ),
                    dim=0,
                )
                # n_sub <= 10_000_000 keeps k / n_sub strictly increasing in float32
                # and float64 (spacing 1 / n_sub > one ulp below 1.0), so no
                # duplicate-step check (and no host read) is needed here.
                snap_indices = [0, n_sub]
            else:
                # Host-side subdivision of a custom time_grid: under torch.compile this
                # graph-breaks (fullgraph=False runs it eagerly, as before).
                grid_cpu = raw_grid.detach().to(device="cpu", dtype=acc_dtype)
                if not (
                    bool(torch.isfinite(grid_cpu).all().item())
                    and bool((grid_cpu[1:] > grid_cpu[:-1]).all().item())
                ):
                    raise ValueError(
                        "time_grid must contain finite, strictly increasing values."
                    )
                raw_grid_dev = raw_grid.to(device=x_init.device, dtype=acc_dtype)
                t_steps, snap_indices = _subdivide_time_grid(
                    raw_grid_dev, grid_cpu, step_size_f, acc_dtype
                )

            # Eager pre-evaluation for callable diffusion_coeff: evaluates g(t) EXACTLY ONCE
            # per unique grid point, validates non-negativity/finiteness and singular endpoints
            # at 0 model evaluations, and precomputes skip_score_steps for both enable_grad=False
            # and enable_grad=True in one single batched host sync (0 per-step syncs!).
            eval_count = t_steps.shape[0] if method == "heun" else t_steps.shape[0] - 1
            precomputed_g: Optional[List[Tensor]] = None
            skip_score_steps: Optional[List[bool]] = None
            t_le_half_cpu: Optional[List[bool]] = None
            active_steps_mask: Optional[Tensor] = None
            g_const_t: Optional[Tensor] = (
                None
                if callable(diffusion_arg)
                else torch.full(
                    (), float(diffusion_arg), device=x_init.device, dtype=acc_dtype
                )
            )
            # Pre-evaluate g(t) once per unique grid point and read boolean flags on
            # CPU whenever we are neither compiling nor inside vmap (BatchedTensor):
            # unbatched torch.func.grad / jvp unwrap cleanly via _bool_flags_cpu so
            # pre-flight ValueError checks and g == 0 score skipping stay identical!
            if not is_zero_diffusion:
                if callable(diffusion_arg):
                    g_list: List[Tensor] = [
                        self._eval_diffusion_coeff(diffusion_arg, t_steps[k], acc_dtype)
                        for k in range(eval_count)
                    ]
                    precomputed_g = g_list
                    has_g_vec = torch.stack([(g > 0.0).any() for g in g_list])
                    active_steps_mask = has_g_vec
                    if not compiling:
                        bad_vec = torch.stack(
                            [
                                (~torch.isfinite(g)).any() | (g < 0.0).any()
                                for g in g_list
                            ]
                        )
                        if self.score_model is None and self.scheduler is not None:
                            sing_mask = _singular_times_mask_eager(
                                self.scheduler, t_steps[:eval_count], acc_dtype
                            )
                            t_le_half_vec = t_steps[:eval_count].detach() <= 0.5
                            flags_cpu = _bool_flags_cpu(
                                torch.cat(
                                    (
                                        bad_vec.any().unsqueeze(0),
                                        (sing_mask & has_g_vec).any().unsqueeze(0),
                                        has_g_vec,
                                        t_le_half_vec,
                                    )
                                )
                            )
                            if flags_cpu is not None:
                                if flags_cpu[0]:
                                    raise ValueError(
                                        "diffusion_coeff(t) must return finite non-negative values."
                                    )
                                if flags_cpu[1]:
                                    raise ValueError(
                                        "Score cannot be inferred from velocity at a singular schedule endpoint "
                                        "(denom == 0) or outside the schedule's time domain with non-zero diffusion_coeff. "
                                        "Provide an explicit score_model, "
                                        "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                                    )
                                skip_score_steps = [
                                    not flag for flag in flags_cpu[2 : 2 + eval_count]
                                ]
                                t_le_half_cpu = [
                                    bool(f) for f in flags_cpu[2 + eval_count :]
                                ]
                        else:
                            flags_cpu = _bool_flags_cpu(
                                torch.cat((bad_vec.any().unsqueeze(0), has_g_vec))
                            )
                            if flags_cpu is not None:
                                if flags_cpu[0]:
                                    raise ValueError(
                                        "diffusion_coeff(t) must return finite non-negative values."
                                    )
                                skip_score_steps = [not flag for flag in flags_cpu[1:]]
                elif (
                    not compiling
                    and self.score_model is None
                    and self.scheduler is not None
                ):
                    sing_mask = _singular_times_mask_eager(
                        self.scheduler, t_steps[:eval_count], acc_dtype
                    )
                    t_le_half_vec = t_steps[:eval_count].detach() <= 0.5
                    flags_cpu = _bool_flags_cpu(
                        torch.cat((sing_mask.any().unsqueeze(0), t_le_half_vec))
                    )
                    if flags_cpu is not None:
                        if flags_cpu[0]:
                            raise ValueError(
                                "Score cannot be inferred from velocity at a singular schedule endpoint "
                                "(denom == 0) or outside the schedule's time domain with non-zero diffusion_coeff. "
                                "Provide an explicit score_model, "
                                "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                            )
                        t_le_half_cpu = [bool(f) for f in flags_cpu[1:]]

            # Vectorized one-shot precomputation of dt, sqrt(dt), and schedule score
            # coefficients across t_steps[:eval_count] (preserves time_grid autograd
            # and fullgraph=True while eliminating per-step scheduler calls).
            dts = t_steps[1:] - t_steps[:-1]
            sqrt_dts = torch.sqrt(dts)
            sched_table: Optional[Tuple[str, Tuple[Any, ...]]] = None
            if (
                not is_zero_diffusion
                and self.score_model is None
                and self.scheduler is not None
            ):
                sched_table = _precompute_schedule_table(
                    self.scheduler,
                    t_steps[:eval_count],
                    acc_dtype,
                    t_le_half_list=t_le_half_cpu,
                    active_steps=active_steps_mask,
                )

            x = x_init.to(dtype=acc_dtype)
            snapshots: List[Tensor] = []
            snap_pos = 0
            n_snaps = len(snap_indices)
            if (
                return_intermediates
                and snap_pos < n_snaps
                and snap_indices[snap_pos] == 0
            ):
                snapshots.append(x.to(dtype=state_dtype))
                snap_pos += 1

            singular_hit: Optional[Tensor] = None
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            n_intervals = t_steps.shape[0] - 1
            for i in range(n_intervals):
                t0 = t_steps[i]
                t1 = t_steps[i + 1]
                dt = dts[i]
                if g_const_t is not None:
                    g0_a = g_const_t
                elif precomputed_g is not None:
                    g0_a = _align_time_to_state(precomputed_g[i], x)
                else:
                    g0_a = _align_time_to_state(
                        self._eval_diffusion_coeff(diffusion_arg, t0, acc_dtype), x
                    )
                skip0 = skip_score_steps[i] if skip_score_steps is not None else False
                b0, sing0 = self._drift(
                    x,
                    t0,
                    g0_a,
                    is_zero_diffusion,
                    state_dtype,
                    acc_dtype,
                    preserve_time_flag,
                    skip0,
                    model_extras,
                    step_idx=i,
                    sched_table=sched_table,
                )
                if not compiling and sing0 is not None:
                    singular_hit = (
                        sing0 if singular_hit is None else (singular_hit | sing0)
                    )

                if is_zero_diffusion:
                    if method == "euler_maruyama":
                        x = x + dt * b0
                    else:
                        x_pred = x + dt * b0
                        b1, _ = self._drift(
                            x_pred,
                            t1,
                            g0_a,
                            True,
                            state_dtype,
                            acc_dtype,
                            preserve_time_flag,
                            True,
                            model_extras,
                        )
                        x = x + 0.5 * dt * (b0 + b1)
                else:
                    if generator is None:
                        eps = torch.randn(x.shape, device=x.device, dtype=acc_dtype)
                    else:
                        eps = torch.randn(
                            x.shape,
                            generator=generator,
                            device=x.device,
                            dtype=acc_dtype,
                        )
                    sqrt_dt = sqrt_dts[i]
                    if method == "euler_maruyama":
                        x = x + dt * b0 + g0_a * sqrt_dt * eps
                    else:
                        if g_const_t is not None:
                            g1_a = g_const_t
                        elif precomputed_g is not None:
                            g1_a = _align_time_to_state(precomputed_g[i + 1], x)
                        else:
                            g1_a = _align_time_to_state(
                                self._eval_diffusion_coeff(
                                    diffusion_arg, t1, acc_dtype
                                ),
                                x,
                            )
                        x_pred = x + dt * b0 + g0_a * sqrt_dt * eps
                        skip1 = (
                            skip_score_steps[i + 1]
                            if skip_score_steps is not None
                            else False
                        )
                        b1, sing1 = self._drift(
                            x_pred,
                            t1,
                            g1_a,
                            False,
                            state_dtype,
                            acc_dtype,
                            preserve_time_flag,
                            skip1,
                            model_extras,
                            step_idx=i + 1,
                            sched_table=sched_table,
                        )
                        if not compiling and sing1 is not None:
                            singular_hit = (
                                sing1
                                if singular_hit is None
                                else (singular_hit | sing1)
                            )
                        if g_const_t is not None:
                            g_rms = g_const_t
                        else:
                            # Scale-safe RMS via hypot(g0 / sqrt(2), g1 / sqrt(2)) avoids both g^2
                            # underflow at 1e-24 and hypot overflow near finfo.max, with dead-zero
                            # masking for exact 0 gradient at g = 0.
                            pos_g = (g0_a > 0.0) | (g1_a > 0.0)
                            safe_g0 = torch.where(pos_g, g0_a, g0_a.new_ones(()))
                            safe_g1 = torch.where(pos_g, g1_a, g1_a.new_zeros(()))
                            g_rms = torch.where(
                                pos_g,
                                torch.hypot(safe_g0 * inv_sqrt2, safe_g1 * inv_sqrt2),
                                g0_a.new_zeros(()),
                            )
                        x = x + 0.5 * dt * (b0 + b1) + g_rms * sqrt_dt * eps

                if (
                    return_intermediates
                    and snap_pos < n_snaps
                    and snap_indices[snap_pos] == i + 1
                ):
                    snapshots.append(x.to(dtype=state_dtype))
                    snap_pos += 1

            if singular_hit is not None:
                hit_flags = _bool_flags_cpu(singular_hit.unsqueeze(0))
                if hit_flags is not None and hit_flags[0]:
                    raise ValueError(
                        "Score cannot be inferred from velocity at a singular schedule endpoint "
                        "(denom == 0) or outside the schedule's time domain with non-zero diffusion_coeff. "
                        "Provide an explicit score_model, "
                        "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                    )

            if return_intermediates:
                return torch.stack(snapshots, dim=0)
            return x.to(dtype=state_dtype)
