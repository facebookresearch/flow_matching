# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
import sys
from typing import Any, Callable, List, Optional, Tuple, Union

import torch
from torch import Tensor

from flow_matching.path.scheduler import (
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.solver.solver import Solver
from flow_matching.utils import ModelWrapper, unsqueeze_to_match

_COMPILER_IS_COMPILING: Optional[Callable[[], bool]] = getattr(
    getattr(torch, "compiler", None), "is_compiling", None
)


def _is_compiling() -> bool:
    if _COMPILER_IS_COMPILING is not None:
        return bool(_COMPILER_IS_COMPILING())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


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

    cls = type(scheduler)
    if cls is LinearVPScheduler:
        return alpha_t, sigma_sq, d_alpha_t, torch.ones_like(alpha_t)
    if isinstance(scheduler, VPScheduler) and cls is VPScheduler:
        # Exact identity for alpha_t^2 + sigma_t^2 = 1: denom == d_alpha_t!
        return alpha_t, sigma_sq, d_alpha_t, d_alpha_t

    d_sigma_t = sched_out.d_sigma_t.to(dtype=acc_dtype)
    denom = sigma_t * (d_alpha_t * sigma_t - alpha_t * d_sigma_t)
    return alpha_t, sigma_sq, d_alpha_t, denom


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
    score :math:`-x / \sigma_t^2` without differentiating through singular
    derivatives (such as ``PolynomialConvexScheduler(n < 1)`` at :math:`t = 0`).
    For variance-preserving schedulers with non-vanishing terminal derivative
    (``LinearVPScheduler`` and ``VPScheduler`` with ``beta_min > 0``), uses the
    exact identity :math:`\sigma_t(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t) = \dot{\alpha}_t`
    to remain finite at :math:`t = 1`.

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
        Tensor: Score tensor :math:`\nabla \log p_t(x)` with shape ``x_t.shape``.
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
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    u = velocity.to(dtype=acc_dtype)
    x = x_t.to(dtype=acc_dtype)
    t_b = _align_time_to_state(t, x).to(dtype=acc_dtype)

    # Analytic cancellation for PolynomialConvexScheduler(n):
    # alpha_t = t^n, sigma_t = 1 - t^n, d_alpha_t = n*t^(n-1) =>
    # (alpha_t * u - d_alpha_t * x) / (sigma_t * d_alpha_t) = ((t/n)*u - x) / (1 - t^n).
    # Eliminates 0/0 at t=0 for n > 1, interior alpha' underflow, and isolates cusp t=0 for n < 1.
    if (
        isinstance(scheduler, PolynomialConvexScheduler)
        and scheduler.__class__ is PolynomialConvexScheduler
    ):
        n = float(scheduler.n)
        t_det = t_b.detach()
        is_cusp_zero = (t_det == 0.0) & (n < 1.0)
        is_sing_one = t_det == 1.0
        t_safe = torch.where(is_cusp_zero | is_sing_one, torch.full_like(t_b, 0.5), t_b)
        one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
        score_poly = ((t_safe / n) * u - x) / one_minus_t_pow
        score_poly = torch.where(is_cusp_zero, -x, score_poly)
        score_poly = torch.where(
            is_sing_one, torch.full_like(score_poly, float("nan")), score_poly
        )
        return score_poly.to(dtype=out_dtype)

    # Probe schedule terms without autograd so we only route truly singular source
    # endpoints (0/0 or inf/inf at alpha_t == 0, e.g. PolynomialConvex(n != 1)) to the
    # source formula, keeping exact ds/dt at t = 0 for CondOT/Cosine/LinearVP/VP,
    # and isolating singular terminal rows (denom == 0) from sibling backward gradients.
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

    t_safe_non_src = torch.where(
        needs_source | singular_non_src, torch.full_like(t_b, 0.5), t_b
    )
    alpha_t, _, d_alpha_t, denom = _scheduler_score_terms(
        scheduler, t_safe_non_src, acc_dtype
    )
    t_safe_src = torch.where(needs_source, t_b, torch.full_like(t_b, 0.5))
    sigma_sq_src = scheduler(t_safe_src).sigma_t.to(dtype=acc_dtype).square()
    safe_sigma_sq = torch.where(
        needs_source, sigma_sq_src, torch.ones_like(sigma_sq_src)
    )
    score_reg = (alpha_t * u - d_alpha_t * x) / denom
    score_reg = torch.where(
        singular_non_src, torch.full_like(score_reg, float("nan")), score_reg
    )
    score = torch.where(needs_source, -x / safe_sigma_sq, score_reg)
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
        Tensor: Marginal velocity :math:`u_t(x)` with shape ``x_t.shape``.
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
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    s = score.to(dtype=acc_dtype)
    x = x_t.to(dtype=acc_dtype)
    t_b = _align_time_to_state(t, x).to(dtype=acc_dtype)
    if (
        isinstance(scheduler, PolynomialConvexScheduler)
        and scheduler.__class__ is PolynomialConvexScheduler
    ):
        n = float(scheduler.n)
        is_zero = t_b.detach() == 0.0
        t_safe = torch.where(is_zero, torch.full_like(t_b, 0.5), t_b)
        t_pow = t_safe.pow(n)
        one_minus_t_pow = _poly_one_minus_t_pow(t_safe, n)
        # On the small-power side (t^n < 0.5), form (x + s) - t^n * s to avoid
        # rounding (1 - t^n) to 1 and cancelling x + s (e.g. x=1, s=-1, t=2^-26).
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
    """Differentiably subdivide each requested interval so every ``0 < dt <= step_size``.

    Preserves exact ``raw_grid_dev`` endpoints, avoids floating-point duplicate
    ``dt == 0`` points after casting to ``acc_dtype``, and keeps ``raw_grid_dev``
    connected to the autograd graph when ``requires_grad=True``.
    """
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


class SDESolver(Solver):
    r"""Continuous-time stochastic differential equation (SDE) solver for affine flows.

    Integrates the marginal-preserving stochastic flow SDE (Flow Matching Guide
    §4.8):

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
    additive noise). Setting ``diffusion_coeff=0.0`` recovers the deterministic
    ODE without consuming RNG or evaluating the score.

    Note:
        When inferring the score from ``velocity_model`` and a non-VP scheduler
        whose denominator :math:`\sigma_t(\dot{\alpha}_t \sigma_t - \alpha_t \dot{\sigma}_t)`
        vanishes at :math:`t = 1` (such as ``CondOTScheduler``), evaluating with
        :math:`g(1) > 0` raises ``ValueError`` in eager mode: supply an explicit
        ``score_model``, use a diffusion schedule vanishing at :math:`t = 1`
        (for example ``g(t) = c * (1 - t)``), or end ``time_grid`` before 1.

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
        model_extras: dict[str, Any],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        x_model = x.to(dtype=state_dtype) if x.dtype != state_dtype else x
        t_model = t.to(dtype=state_dtype) if t.dtype != state_dtype else t
        u_t = self.velocity_model(x=x_model, t=t_model, **model_extras).to(
            dtype=acc_dtype
        )
        if is_zero_diffusion:
            return u_t, None

        half_g_sq = 0.5 * g_aligned.square()
        has_g = g_aligned > 0.0

        if self.score_model is not None:
            s_t = self.score_model(x=x_model, t=t_model, **model_extras).to(
                dtype=acc_dtype
            )
            return (
                u_t + torch.where(has_g, half_g_sq * s_t, torch.zeros_like(u_t)),
                None,
            )

        sched = self.scheduler
        if sched is None:
            raise ValueError(
                "Either scheduler or score_model must be provided when diffusion_coeff is non-zero."
            )
        t_b = _align_time_to_state(t, u_t).to(dtype=acc_dtype)
        if (
            isinstance(sched, PolynomialConvexScheduler)
            and sched.__class__ is PolynomialConvexScheduler
        ):
            n = float(sched.n)
            t_det = t_b.detach()
            is_cusp_zero = (t_det == 0.0) & (n < 1.0)
            is_sing_one = t_det == 1.0
            singular_flag = (has_g & is_sing_one).any()
            t_safe = torch.where(
                (~has_g) | is_cusp_zero | is_sing_one, torch.full_like(t_b, 0.5), t_b
            )
            score_poly = ((t_safe / n) * u_t - x) / _poly_one_minus_t_pow(t_safe, n)
            score_t = torch.where(is_cusp_zero, -x, score_poly)
            score_term = torch.where(has_g, half_g_sq * score_t, torch.zeros_like(u_t))
            return u_t + score_term, singular_flag
        with torch.no_grad():
            is_source = sched(t_b.detach()).alpha_t == 0.0

        # Mask inactive or source times before evaluating derivatives to prevent 0 * inf backward NaN.
        skip_non_src = (~has_g) | is_source
        t_safe_non_src = torch.where(skip_non_src, torch.full_like(t_b, 0.5), t_b)
        alpha_t, _, d_alpha_t, denom = _scheduler_score_terms(
            sched, t_safe_non_src, acc_dtype
        )
        singular_flag = (has_g & ~is_source & (denom == 0.0)).any()

        t_safe_src = torch.where(has_g & is_source, t_b, torch.full_like(t_b, 0.5))
        sigma_sq_src = sched(t_safe_src).sigma_t.to(dtype=acc_dtype).square()
        safe_sigma_sq = torch.where(
            has_g & is_source, sigma_sq_src, torch.ones_like(sigma_sq_src)
        )
        score_non_src = (alpha_t * u_t - d_alpha_t * x) / denom
        score_t = torch.where(is_source, -x / safe_sigma_sq, score_non_src)
        score_term = torch.where(has_g, half_g_sq * score_t, torch.zeros_like(u_t))
        return u_t + score_term, singular_flag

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
        **model_extras: Any,
    ) -> Tensor:
        r"""Sample from the stochastic flow SDE along ``time_grid``.

        When ``step_size=None``, steps directly along ``time_grid`` with zero
        per-step CUDA host-device synchronizations (and zero total CUDA syncs
        under ``torch.compile(..., fullgraph=True)`` or with a CPU ``time_grid``
        and constant ``diffusion_coeff``). Under ``torch.compile``, runtime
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
            **model_extras (Any): Additional keyword arguments forwarded to
                ``velocity_model`` (and ``score_model`` if provided).

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``method`` is unknown, ``step_size <= 0``,
                ``diffusion_coeff < 0``, ``time_grid`` is not 1-D strictly
                increasing finite with length ``>= 2``, non-zero diffusion
                lacks both ``scheduler`` and ``score_model``, or score
                inference hits a singular endpoint with ``g(t) > 0``.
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
        acc_dtype = torch.float64 if state_dtype == torch.float64 else torch.float32

        if time_grid is None:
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
            raw_grid = time_grid
            skip_grid_check = False

        with torch.set_grad_enabled(enable_grad):
            if step_size_f is None:
                if not skip_grid_check and not _is_compiling():
                    # Validate CPU grids on CPU before moving to CUDA (zero CUDA sync!).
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
                snap_set = set(range(t_steps.shape[0]))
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
                snap_set = set(snap_indices)

            x = x_init.to(dtype=acc_dtype)
            snapshots: List[Tensor] = []
            if return_intermediates and 0 in snap_set:
                snapshots.append(x.to(dtype=state_dtype))

            compiling = _is_compiling()
            track_g_valid = callable(diffusion_arg) and not compiling
            bad_g: Optional[Tensor] = None
            singular_hit: Optional[Tensor] = None
            n_intervals = t_steps.shape[0] - 1
            for i in range(n_intervals):
                t0 = t_steps[i]
                t1 = t_steps[i + 1]
                dt = t1 - t0
                g0 = self._eval_diffusion_coeff(diffusion_arg, t0, acc_dtype)
                if track_g_valid:
                    step_bad = (~torch.isfinite(g0)).any() | (g0 < 0.0).any()
                    bad_g = step_bad if bad_g is None else (bad_g | step_bad)
                g0_a = _align_time_to_state(g0, x)
                b0, sing0 = self._drift(
                    x, t0, g0_a, is_zero_diffusion, state_dtype, acc_dtype, model_extras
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
                        g1 = self._eval_diffusion_coeff(diffusion_arg, t1, acc_dtype)
                        if track_g_valid:
                            step_bad_1 = (~torch.isfinite(g1)).any() | (g1 < 0.0).any()
                            bad_g = (
                                step_bad_1 if bad_g is None else (bad_g | step_bad_1)
                            )
                        g1_a = _align_time_to_state(g1, x)
                        x_pred = x + dt * b0 + g0_a * sqrt_dt * eps
                        b1, sing1 = self._drift(
                            x_pred,
                            t1,
                            g1_a,
                            False,
                            state_dtype,
                            acc_dtype,
                            model_extras,
                        )
                        if not compiling and sing1 is not None:
                            singular_hit = (
                                sing1
                                if singular_hit is None
                                else (singular_hit | sing1)
                            )
                        # Double-where safe trapezoidal RMS diffusion (finite grad at g0=g1=0).
                        g_sq_avg = 0.5 * (g0_a.square() + g1_a.square())
                        pos_g = g_sq_avg > 0.0
                        g_rms = torch.where(
                            pos_g,
                            torch.sqrt(
                                torch.where(pos_g, g_sq_avg, torch.ones_like(g_sq_avg))
                            ),
                            torch.zeros_like(g_sq_avg),
                        )
                        x = x + 0.5 * dt * (b0 + b1) + g_rms * sqrt_dt * eps

                if return_intermediates and (i + 1) in snap_set:
                    snapshots.append(x.to(dtype=state_dtype))

            if bad_g is not None and bool(bad_g.item()):
                raise ValueError(
                    "diffusion_coeff(t) must return finite non-negative values."
                )
            if singular_hit is not None and bool(singular_hit.item()):
                raise ValueError(
                    "Score cannot be inferred from velocity at a singular schedule endpoint "
                    "(denom == 0) with non-zero diffusion_coeff. Provide an explicit score_model, "
                    "use a vanishing diffusion_coeff at the endpoint, or end time_grid before 1.0."
                )

            if return_intermediates:
                return torch.stack(snapshots, dim=0)
            return x.to(dtype=state_dtype)
