# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, List, Optional, Tuple, Union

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


def _validate_non_neg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}.")
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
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
    """Return ``(alpha_t, sigma_sq, d_alpha_t, denom)`` without ``0 * inf`` at ``t = 1``.

    Here ``denom = sigma_t * (d_alpha_t * sigma_t - alpha_t * d_sigma_t)``.
    For variance-preserving schedules (:math:`\\alpha_t^2 + \\sigma_t^2 = 1`),
    :math:`\\dot{\\alpha}_t \\alpha_t + \\dot{\\sigma}_t \\sigma_t = 0`, so
    ``denom`` simplifies identically to ``d_alpha_t`` without evaluating
    ``sigma_t * d_sigma_t`` as ``0 * (-inf)`` at ``t = 1``.
    """
    sched_out = scheduler(t_b)
    alpha_t = sched_out.alpha_t.to(dtype=acc_dtype)
    sigma_t = sched_out.sigma_t.to(dtype=acc_dtype)
    d_alpha_t = sched_out.d_alpha_t.to(dtype=acc_dtype)
    sigma_sq = sigma_t.square()

    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        return alpha_t, sigma_sq, d_alpha_t, torch.ones_like(alpha_t)
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        return alpha_t, sigma_sq, d_alpha_t, d_alpha_t

    d_sigma_t = sched_out.d_sigma_t.to(dtype=acc_dtype)
    denom = sigma_t * (d_alpha_t * sigma_t - alpha_t * d_sigma_t)
    return alpha_t, sigma_sq, d_alpha_t, denom


def _is_terminal_nonsingular(scheduler: Scheduler) -> bool:
    cls = scheduler.__class__
    if cls is LinearVPScheduler:
        return True
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        return float(scheduler.beta_min) > 0.0 and float(scheduler.beta_max) > 0.0
    return False


def _safe_surrogate_t(scheduler: Scheduler) -> float:
    """Return an interior time in ``(0, 1)`` where ``scheduler`` stays well-conditioned in FP32."""
    if isinstance(scheduler, VPScheduler) and scheduler.__class__ is VPScheduler:
        b_scale = max(
            abs(float(scheduler.beta_min)), abs(float(scheduler.beta_max)), 1.0
        )
        return max(0.5, 1.0 - 1.0 / max(1.0, math.sqrt(b_scale)))
    return 0.5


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
    use_expm1 = t_pow > 0.5
    near_one = t_safe > 0.5
    delta = torch.where(use_expm1 & near_one, t_safe - 1.0, torch.zeros_like(t_safe))
    t_pos = torch.where(use_expm1 & ~near_one, t_safe, torch.ones_like(t_safe))
    log_t = torch.where(near_one, torch.log1p(delta), torch.log(t_pos))
    return torch.where(use_expm1, -torch.expm1(n * log_t), 1.0 - t_pow)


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


def _compute_score_from_velocity(
    u: Tensor,
    x: Tensor,
    t_b: Tensor,
    scheduler: Scheduler,
    acc_dtype: torch.dtype,
    active_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Unified score-from-velocity computation shared by ``velocity_to_score`` and ``SDESolver._drift``.

    Returns ``(score, singular_mask)`` where ``singular_mask`` flags active
    elements at a singular schedule point (``denom == 0`` or non-finite).
    Inactive elements (where ``active_mask`` is ``False``) are masked before
    differentiation so vanishing ``g(t) == 0`` never introduces ``0 * inf`` NaN.
    """
    n_poly = _exact_poly_exponent(scheduler)
    if n_poly is not None:
        n = n_poly
        t_det = t_b.detach()
        is_cusp_zero = (t_det == 0.0) & (n < 1.0)
        is_sing_one = t_det == 1.0
        skip = is_cusp_zero | is_sing_one
        if active_mask is not None:
            skip = skip | (~active_mask)
            singular_mask = active_mask & is_sing_one
        else:
            singular_mask = is_sing_one
        t_safe = torch.where(skip, torch.full_like(t_b, 0.5), t_b)
        if n == 1.0:
            # Use cancellation-free t*(u - x)/(1 - t) - x ONLY near t = 1 when u is close
            # to x AND the intermediate quotient cannot overflow finfo.max; otherwise use
            # range-safe direct (t*u - x)/(1 - t) (handles both x=0.65*max, u=-x, t=0 AND
            # x=0.55*max, u=1.7*x, t=0.75 without overflow while keeping u==x near t=1 exact!).
            fmax = float(torch.finfo(acc_dtype).max)
            t_d = t_safe.detach()
            u_d = u.detach()
            x_d = x.detach()
            diff_d = (u_d - x_d).abs()
            use_cancel = (
                (t_d > 0.5)
                & (diff_d <= 0.25 * (x_d.abs() + u_d.abs()))
                & (diff_d * t_d <= 0.25 * fmax * (1.0 - t_d))
            )
            t_c = torch.where(use_cancel, t_safe, torch.full_like(t_safe, 0.5))
            u_c = torch.where(use_cancel, u, torch.zeros_like(u))
            x_c = torch.where(use_cancel, x, torch.zeros_like(x))
            t_r = torch.where(use_cancel, torch.zeros_like(t_safe), t_safe)
            u_r = torch.where(use_cancel, torch.zeros_like(u), u)
            x_r = torch.where(use_cancel, torch.zeros_like(x), x)
            score_cancel = (t_c * (u_c - x_c)) / (1.0 - t_c) - x_c
            score_direct = (t_r * u_r - x_r) / (1.0 - t_r)
            score_poly = torch.where(use_cancel, score_cancel, score_direct)
        else:
            one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
            score_poly = ((t_safe / n) * u - x) / one_minus_t_pow
        score_poly = torch.where(is_cusp_zero, -x, score_poly)
        return score_poly, singular_mask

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
    src_active = needs_source
    if active_mask is not None:
        skip_non_src = skip_non_src | (~active_mask)
        src_active = needs_source & active_mask
        singular_mask = active_mask & singular_non_src
    else:
        singular_mask = singular_non_src

    t_surr = _safe_surrogate_t(scheduler)
    t_safe_non_src = torch.where(skip_non_src, torch.full_like(t_b, t_surr), t_b)
    alpha_t, _, d_alpha_t, denom = _scheduler_score_terms(
        scheduler, t_safe_non_src, acc_dtype
    )
    t_safe_src = torch.where(src_active, t_b, torch.full_like(t_b, t_surr))
    sigma_sq_src = scheduler(t_safe_src).sigma_t.to(dtype=acc_dtype).square()
    safe_sigma_sq = torch.where(src_active, sigma_sq_src, torch.ones_like(sigma_sq_src))
    score_reg = (alpha_t * u - d_alpha_t * x) / denom
    score = torch.where(needs_source, -x / safe_sigma_sq, score_reg)
    return score, singular_mask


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
    ``VPScheduler`` with ``beta_min > 0``), remains finite at :math:`t = 1`.
    At singular terminal endpoints where the denominator vanishes (for example
    :math:`t = 1` on non-VP schedulers), returns ``NaN`` on the affected rows
    while isolating gradients of finite sibling rows.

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
    n_poly = _exact_poly_exponent(scheduler)
    if n_poly is not None:
        n = n_poly
        is_zero = t_b.detach() == 0.0
        t_surr = _safe_surrogate_t(scheduler)
        t_safe = torch.where(is_zero, torch.full_like(t_b, t_surr), t_b)
        t_pow = t_safe.pow(n)
        one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
        small_pow = t_pow < 0.5
        numer = torch.where(small_pow, (x + s) - t_pow * s, x + one_minus_t_pow * s)
        vel_poly = (n / t_safe) * numer
        vel_poly = torch.where(
            is_zero, torch.full_like(vel_poly, float("nan")), vel_poly
        )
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
        n_sub = max(1, int(math.ceil(seg_len / step_size)))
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
    if _exact_poly_exponent(scheduler) is not None:
        return t_det == 1.0
    with torch.no_grad():
        a_p, _, da_p, d_p = _scheduler_score_terms(scheduler, t_det, acc_dtype)
        needs_src = (a_p == 0.0) & (
            (d_p == 0.0) | (~torch.isfinite(da_p)) | (~torch.isfinite(d_p))
        )
        return (~needs_src) & ((d_p == 0.0) | (~torch.isfinite(d_p)))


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
        When supplying an explicit ``score_model``, in eager mode with
        ``enable_grad=True`` calls are skipped whenever ``g(t) == 0`` for all
        batch elements at that step; under ``torch.compile`` (or mixed-batch
        ``g`` where some rows are non-zero), ``score_model`` must remain finite
        and differentiable wherever evaluated. When inferring the score from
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
        ``VPScheduler(beta_min > 0)``.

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
        if is_zero_diffusion:
            return u_t, None

        has_g = g_aligned > 0.0

        if self.score_model is not None:
            if skip_score_call:
                return u_t, None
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
            # Associate as (0.5 * g) * (g * s) so large g with s == 0 does not overflow g^2 * 0 to NaN.
            score_term = torch.where(
                has_g, (0.5 * g_aligned) * (g_aligned * s_t), torch.zeros_like(u_t)
            )
            return u_t + score_term, None

        sched = self.scheduler
        if sched is None:
            raise ValueError(
                "Either scheduler or score_model must be provided when diffusion_coeff is non-zero."
            )
        t_b = _align_time_to_state(t, u_t).to(dtype=acc_dtype)
        score_t, singular_mask = _compute_score_from_velocity(
            u_t, x, t_b, sched, acc_dtype, active_mask=has_g
        )
        score_term = torch.where(
            singular_mask,
            torch.full_like(u_t, float("nan")),
            torch.where(
                has_g, (0.5 * g_aligned) * (g_aligned * score_t), torch.zeros_like(u_t)
            ),
        )
        return u_t + score_term, singular_mask.any()

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[float],
        method: str = "euler_maruyama",
        diffusion_coeff: Union[float, Callable[[Tensor], Union[float, Tensor]]] = 0.0,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        generator: Optional[torch.Generator] = None,
        preserve_time_dtype: bool = False,
        **model_extras: Any,
    ) -> Tensor:
        r"""Sample from the stochastic flow SDE along ``time_grid``.

        When ``step_size=None``, the integration loop performs zero per-step
        CUDA host-device synchronizations (and zero total CUDA syncs when using
        ``torch.compile(..., fullgraph=True)`` or default ``time_grid=None``
        with ``diffusion_coeff=0.0``). Under ``torch.compile``, runtime
        validation of ``time_grid`` and callable ``diffusion_coeff(t)`` values
        is skipped to avoid graph breaks.

        Args:
            x_init (Tensor): Initial state :math:`X_{t_0}` with shape
                ``(batch_size, ...)``.
            step_size (Optional[float]): Maximum fixed step size. When ``None``,
                steps directly along ``time_grid``.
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
            preserve_time_dtype (bool): If ``False`` (default), cast scalar step
                times ``t`` passed to ``velocity_model`` / ``score_model`` to
                ``x_init.dtype`` (matching models that concatenate ``x`` and
                ``t`` into a low-precision layer). Note that casting near-endpoint
                times to ``bfloat16`` / ``float16`` can round values such as
                ``0.999`` up to ``1.0`` (causing singularities or marginal bias
                for endpoint-sensitive half-precision models); pass
                ``preserve_time_dtype=True`` to keep ``t`` in the solver's
                accumulation dtype (at least ``float32``). Defaults to ``False``.
            **model_extras (Any): Additional keyword arguments forwarded to
                ``velocity_model`` (and ``score_model`` if provided).

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``method`` is unknown, ``step_size <= 0``,
                ``diffusion_coeff < 0``, ``time_grid`` is not 1-D strictly
                increasing finite with length ``>= 2``, non-zero diffusion
                lacks both ``scheduler`` and ``score_model``, ``velocity_model``
                or ``score_model`` returns a shape other than ``x_init.shape``,
                or score inference hits a singular endpoint with ``g(t) > 0``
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
        if type(preserve_time_dtype) is not bool:
            raise TypeError(
                f"preserve_time_dtype must be a bool, got {type(preserve_time_dtype).__name__}."
            )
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
                "LinearVPScheduler / VPScheduler(beta_min > 0)."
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

        step_size_f: Optional[float] = None
        if step_size is not None:
            step_size_f = _validate_non_neg_float(step_size, "step_size")
            if step_size_f <= 0.0:
                raise ValueError(f"step_size must be > 0, got {step_size}.")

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
                    if not bool(valid_grid.item()):
                        raise ValueError(
                            "time_grid must contain finite, strictly increasing values."
                        )
                t_steps = raw_grid.to(device=x_init.device, dtype=acc_dtype)
                snap_indices = list(range(t_steps.shape[0]))
            else:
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
            # at 0 model evaluations, and precomputes a single batched has_g plan (0 per-step syncs!).
            eval_count = t_steps.shape[0] if method == "heun" else t_steps.shape[0] - 1
            precomputed_g: Optional[List[Tensor]] = None
            skip_score_steps: Optional[List[bool]] = None
            if not compiling and not is_zero_diffusion:
                if callable(diffusion_arg):
                    g_list: List[Tensor] = [
                        self._eval_diffusion_coeff(diffusion_arg, t_steps[k], acc_dtype)
                        for k in range(eval_count)
                    ]
                    bad_any = torch.stack(
                        [(~torch.isfinite(g)).any() | (g < 0.0).any() for g in g_list]
                    ).any()
                    if bool(bad_any.item()):
                        raise ValueError(
                            "diffusion_coeff(t) must return finite non-negative values."
                        )
                    if self.score_model is None and self.scheduler is not None:
                        sing_mask = _singular_times_mask_eager(
                            self.scheduler, t_steps[:eval_count], acc_dtype
                        )
                        has_g_vec = torch.stack([(g > 0.0).any() for g in g_list])
                        if bool((sing_mask & has_g_vec).any().item()):
                            raise ValueError(
                                "Score cannot be inferred from velocity at a singular schedule endpoint "
                                "(denom == 0) with non-zero diffusion_coeff. Provide an explicit score_model, "
                                "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                            )
                    elif self.score_model is not None and torch.is_grad_enabled():
                        has_g_list = (
                            torch.stack([(g > 0.0).any() for g in g_list])
                            .cpu()
                            .tolist()
                        )
                        skip_score_steps = [not flag for flag in has_g_list]
                    precomputed_g = g_list
                elif self.score_model is None and self.scheduler is not None:
                    sing_mask = _singular_times_mask_eager(
                        self.scheduler, t_steps[:eval_count], acc_dtype
                    )
                    if bool(sing_mask.any().item()):
                        raise ValueError(
                            "Score cannot be inferred from velocity at a singular schedule endpoint "
                            "(denom == 0) with non-zero diffusion_coeff. Provide an explicit score_model, "
                            "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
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
                dt = t1 - t0
                g0 = (
                    precomputed_g[i]
                    if precomputed_g is not None
                    else self._eval_diffusion_coeff(diffusion_arg, t0, acc_dtype)
                )
                g0_a = _align_time_to_state(g0, x)
                skip0 = skip_score_steps[i] if skip_score_steps is not None else False
                b0, sing0 = self._drift(
                    x,
                    t0,
                    g0_a,
                    is_zero_diffusion,
                    state_dtype,
                    acc_dtype,
                    preserve_time_dtype,
                    skip0,
                    model_extras,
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
                            preserve_time_dtype,
                            True,
                            model_extras,
                        )
                        x = x + 0.5 * dt * (b0 + b1)
                else:
                    eps = torch.randn(
                        x.shape,
                        generator=generator,
                        device=x.device,
                        dtype=acc_dtype,
                    )
                    sqrt_dt = torch.sqrt(dt)
                    if method == "euler_maruyama":
                        x = x + dt * b0 + g0_a * sqrt_dt * eps
                    else:
                        g1 = (
                            precomputed_g[i + 1]
                            if precomputed_g is not None
                            else self._eval_diffusion_coeff(
                                diffusion_arg, t1, acc_dtype
                            )
                        )
                        g1_a = _align_time_to_state(g1, x)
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
                            preserve_time_dtype,
                            skip1,
                            model_extras,
                        )
                        if not compiling and sing1 is not None:
                            singular_hit = (
                                sing1
                                if singular_hit is None
                                else (singular_hit | sing1)
                            )
                        # Scale-safe RMS via hypot(g0 / sqrt(2), g1 / sqrt(2)) avoids both g^2
                        # underflow at 1e-24 and hypot overflow near finfo.max, with dead-zero
                        # masking for exact 0 gradient at g = 0.
                        pos_g = (g0_a > 0.0) | (g1_a > 0.0)
                        safe_g0 = torch.where(pos_g, g0_a, torch.ones_like(g0_a))
                        safe_g1 = torch.where(pos_g, g1_a, torch.zeros_like(g1_a))
                        g_rms = torch.where(
                            pos_g,
                            torch.hypot(safe_g0 * inv_sqrt2, safe_g1 * inv_sqrt2),
                            torch.zeros_like(g0_a),
                        )
                        x = x + 0.5 * dt * (b0 + b1) + g_rms * sqrt_dt * eps

                if (
                    return_intermediates
                    and snap_pos < n_snaps
                    and snap_indices[snap_pos] == i + 1
                ):
                    snapshots.append(x.to(dtype=state_dtype))
                    snap_pos += 1

            if singular_hit is not None and bool(singular_hit.item()):
                raise ValueError(
                    "Score cannot be inferred from velocity at a singular schedule endpoint "
                    "(denom == 0) with non-zero diffusion_coeff. Provide an explicit score_model, "
                    "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                )

            if return_intermediates:
                return torch.stack(snapshots, dim=0)
            return x.to(dtype=state_dtype)
