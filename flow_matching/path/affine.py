# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.


from typing import Any, Optional

import torch
from torch import Tensor

from flow_matching.path.path import ProbPath
from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)

from flow_matching.utils import expand_tensor_like


def _builtin_kind(scheduler: Scheduler) -> str:
    """Return a string tag if ``scheduler`` uses an unmodified built-in ``__call__``."""
    for tag, cls in (
        ("condot", CondOTScheduler),
        ("poly", PolynomialConvexScheduler),
        ("linear_vp", LinearVPScheduler),
        ("vp", VPScheduler),
        ("cosine", CosineScheduler),
    ):
        if isinstance(scheduler, cls) and type(scheduler).__call__ is cls.__call__:
            return tag
    return ""


def _guard_or_false(cond: Any) -> bool:
    """Evaluate a boolean or backed SymBool via a branch (traceable on PyTorch 2.1+)."""
    return True if cond else False


def _align_sample_axes(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Align event axes of batched sample endpoints (both have verified batch axis 0)."""
    while x.ndim < y.ndim:
        x = x.unsqueeze(1)
    while y.ndim < x.ndim:
        y = y.unsqueeze(1)
    return x, y


def _align_conversion_axes(x: Tensor, y: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Align a lower-rank operand to batch axis 0 only when that is the one valid reading."""
    if t.ndim == 0 or x.ndim == y.ndim or x.ndim == 0 or y.ndim == 0:
        return x, y
    wide, narrow = (x, y) if x.ndim > y.ndim else (y, x)
    batched = _guard_or_false(wide.shape[0] == narrow.shape[0]) or (
        _guard_or_false(wide.shape[0] == 1)
        and _guard_or_false(narrow.shape[0] == t.shape[0])
    )
    if not batched or _guard_or_false(narrow.shape[0] == 1):
        # Standard right-aligned broadcasting (both readings agree for a size-1 axis).
        return x, y
    right_aligned = all(
        _guard_or_false(a == b) or _guard_or_false(a == 1) or _guard_or_false(b == 1)
        for a, b in zip(wide.shape[wide.ndim - narrow.ndim :], narrow.shape)
    )
    if right_aligned:
        raise ValueError(
            f"Ambiguous operand shapes {tuple(x.shape)} and {tuple(y.shape)}: the "
            "lower-rank operand can be a batch or a shared tensor. Insert the missing "
            "axes explicitly (v[:, None] for a batch, v[None] for a shared tensor)."
        )
    while narrow.ndim < wide.ndim:
        narrow = narrow.unsqueeze(1)
    return (wide, narrow) if x.ndim > y.ndim else (narrow, wide)


def _unsqueeze_to_rank(source: Tensor, target_ndim: int) -> Tensor:
    dim_diff = target_ndim - source.ndim
    if dim_diff <= 0:
        return source
    return source.reshape(*source.shape, *([1] * dim_diff))


def _half_target_dtype(
    t1: Tensor, t2: Tensor, t3: Tensor, t4: Tensor
) -> Optional[torch.dtype]:
    half_dt: Optional[torch.dtype] = None
    for dt in (t1.dtype, t2.dtype, t3.dtype, t4.dtype):
        if dt == torch.float16 or dt == torch.bfloat16:
            if half_dt is not None and half_dt != dt:
                return None
            half_dt = dt
        elif dt.is_floating_point or dt.is_complex:
            return None
    return half_dt


def _combine(
    a: Tensor,
    x: Tensor,
    b: Tensor,
    y: Tensor,
    t: Tensor,
    *,
    half_source: Optional[Tensor] = None,
) -> Tensor:
    x, y = _align_conversion_axes(x, y, t)
    target_ndim = max(x.ndim, y.ndim)
    a_r = _unsqueeze_to_rank(a, target_ndim)
    b_r = _unsqueeze_to_rank(b, target_ndim)
    if half_source is not None:
        half_dt = _half_target_dtype(half_source, half_source, x, y)
    else:
        half_dt = _half_target_dtype(a_r, x, b_r, y)
    if half_dt is not None:
        res = a_r.to(dtype=torch.float32) * x.to(dtype=torch.float32) + b_r.to(
            dtype=torch.float32
        ) * y.to(dtype=torch.float32)
        return res.to(dtype=half_dt)
    return a_r * x + b_r * y


def _combine_div(
    num_coeff: Tensor, x: Tensor, y: Tensor, denom: Tensor, t: Tensor
) -> Tensor:
    x, y = _align_conversion_axes(x, y, t)
    target_ndim = max(x.ndim, y.ndim)
    c_r = _unsqueeze_to_rank(num_coeff, target_ndim)
    d_r = _unsqueeze_to_rank(denom, target_ndim)
    half_dt = _half_target_dtype(c_r, x, y, d_r)
    if half_dt is not None:
        res = (
            x.to(dtype=torch.float32)
            - c_r.to(dtype=torch.float32) * y.to(dtype=torch.float32)
        ) / d_r.to(dtype=torch.float32)
        return res.to(dtype=half_dt)
    if x.dtype == torch.bool:
        x = x.to(dtype=(c_r.new_empty(()) + y.new_empty(())).dtype)
    return (x - c_r * y) / d_r


class AffineProbPath(ProbPath[PathSample]):
    r"""The ``AffineProbPath`` class represents a specific type of probability path where the transformation between distributions is affine.
    An affine transformation can be represented as:

    .. math::

        X_t = \alpha_t X_1 + \sigma_t X_0,

    where :math:`X_t` is the transformed data point at time `t`. :math:`X_0` and :math:`X_1` are the source and target data points, respectively. :math:`\alpha_t` and :math:`\sigma_t` are the parameters of the affine transformation at time `t`.

    The scheduler is responsible for providing the time-dependent parameters :math:`\alpha_t` and :math:`\sigma_t`, as well as their derivatives, which define the affine transformation at any given time `t`.

    In ``sample``, mixed-rank batched endpoints ``x_0`` and ``x_1`` always have
    missing event axes inserted after batch axis 0 (even when ``B == L``). In
    conversions with batched ``t`` (``t.ndim >= 1``), a lower-rank operand is
    aligned to batch axis 0 only when batched alignment is the unique valid
    reading (equal leading sizes, or a higher-rank singleton batch axis ``1``
    paired with ``narrow.shape[0] == t.shape[0]``); when both batched and
    right-aligned shared readings are valid (for example ``B == L``),
    ``ValueError`` is raised asking for explicit axes (``v[:, None]`` for a
    batch, ``v[None]`` for a shared tensor). With a 0-D scalar ``t`` (such as
    unbatched calls or inside ``torch.vmap``), conversions keep standard
    right-aligned broadcasting.

    Using ``AffineProbPath`` in the flow matching framework:

    .. code-block:: python

        # Instantiates a probability path
        my_path = AffineProbPath(scheduler=CondOTScheduler())
        mse_loss = torch.nn.MSELoss()

        for x_1 in dataset:
            # Sets x_0 to random noise matching x_1
            x_0 = torch.randn_like(x_1)

            # Sets t to random per-sample times in [0, 1]
            t = torch.rand(x_1.shape[0], device=x_1.device, dtype=x_1.dtype)

            # Samples the conditional path X_t ~ p_t(X_t|X_0,X_1)
            path_sample = my_path.sample(x_0=x_0, x_1=x_1, t=t)

            # Computes the MSE loss w.r.t. the velocity
            loss = mse_loss(path_sample.dx_t, my_model(path_sample.x_t, path_sample.t))
            loss.backward()

    Args:
        scheduler (Scheduler): An instance of a scheduler that provides the parameters :math:`\alpha_t`, :math:`\sigma_t`, and their derivatives over time.

    """

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

    @property
    def scheduler(self) -> Scheduler:
        return self._scheduler

    @scheduler.setter
    def scheduler(self, value: Scheduler) -> None:
        self._scheduler = value
        self._builtin_scheduler_kind = _builtin_kind(value)

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        if "scheduler" in state and "_scheduler" not in state:
            state["_scheduler"] = state.pop("scheduler")
        self.__dict__.update(state)
        self._builtin_scheduler_kind = _builtin_kind(self._scheduler)

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> PathSample:
        r"""Sample from the affine probability path:

        | given :math:`(X_0,X_1) \sim \pi(X_0,X_1)` and a scheduler :math:`(\alpha_t,\sigma_t)`.
        | return :math:`X_0, X_1, X_t = \alpha_t X_1 + \sigma_t X_0`, and the conditional velocity at :math:`X_t, \dot{X}_t = \dot{\alpha}_t X_1 + \dot{\sigma}_t X_0`.

        Args:
            x_0 (Tensor): source data point, shape (batch_size, ...).
            x_1 (Tensor): target data point, shape (batch_size, ...).
            t (Tensor): times in [0,1], shape (batch_size).

        Returns:
            PathSample: a conditional sample at :math:`X_t \sim p_t`.
        """
        self.assert_sample_shape(x_0=x_0, x_1=x_1, t=t)

        x0, x1 = _align_sample_axes(x_0, x_1)
        scheduler_output = self.scheduler(t)
        alpha_t = expand_tensor_like(scheduler_output.alpha_t, x1)
        sigma_t = expand_tensor_like(scheduler_output.sigma_t, x1)
        d_alpha_t = expand_tensor_like(scheduler_output.d_alpha_t, x1)
        d_sigma_t = expand_tensor_like(scheduler_output.d_sigma_t, x1)

        x_t = sigma_t * x0 + alpha_t * x1
        sched = self.scheduler
        kind = self._builtin_scheduler_kind
        if (
            kind == "condot"
            or kind == "cosine"
            or (
                kind == "poly"
                and isinstance(sched, PolynomialConvexScheduler)
                and float(sched.n) >= 1.0
            )
        ):
            dx_t = d_sigma_t * x0 + d_alpha_t * x1
        elif (
            kind == "poly"
            and isinstance(sched, PolynomialConvexScheduler)
            and float(sched.n) < 1.0
            and not (
                x0.dtype.is_complex
                or x1.dtype.is_complex
                or x0.dtype == torch.bool
                or x1.dtype == torch.bool
            )
        ):
            n_poly = float(sched.n)
            t_exp = expand_tensor_like(t, x1)
            if (
                t.dtype in (torch.float16, torch.bfloat16)
                or x0.dtype in (torch.float16, torch.bfloat16)
                or x1.dtype in (torch.float16, torch.bfloat16)
            ):
                # Evaluate negative-exponent power and difference in float32 so
                # positive small fp16 times (e.g. t=2^-24, n=0.25/0.3/0.5) do not
                # overflow d_alpha_t or poison unselected backward grads.
                out_dx_dt = (
                    d_alpha_t.new_empty(()) + x0.new_empty(()) + x1.new_empty(())
                ).dtype
                work_dt = (
                    torch.float64
                    if torch.float64 in (t.dtype, x0.dtype, x1.dtype)
                    else torch.float32
                )
                t_w = t_exp.to(dtype=work_dt)
                at_sing = t_w == 0.0
                safe_t_w = torch.where(at_sing, torch.ones_like(t_w), t_w)
                da_w = n_poly * torch.pow(safe_t_w, n_poly - 1.0)
                is_sing = at_sing | torch.isinf(da_w)
                safe_da_w = torch.where(is_sing, torch.zeros_like(da_w), da_w)
                finite_dx = (
                    safe_da_w * (x1.to(dtype=work_dt) - x0.to(dtype=work_dt))
                ).to(dtype=out_dx_dt)
            else:
                is_sing = (t_exp == 0.0) | torch.isinf(d_alpha_t)
                safe_da = torch.where(is_sing, torch.zeros_like(d_alpha_t), d_alpha_t)
                safe_ds = torch.where(is_sing, torch.zeros_like(d_sigma_t), d_sigma_t)
                finite_dx = safe_ds * x0 + safe_da * x1
            inf_pos = torch.full_like(finite_dx, float("inf"))
            nan_val = torch.full_like(finite_dx, float("nan"))
            eq_fin = (x1 == x0) & torch.isfinite(x0)
            inf_dx = torch.where(
                eq_fin,
                torch.zeros_like(finite_dx),
                torch.where(
                    x1 > x0,
                    inf_pos,
                    torch.where(x1 < x0, -inf_pos, nan_val),
                ),
            )
            dx_t = torch.where(is_sing, inf_dx, finite_dx)
        else:
            inf_ds_zero = torch.isinf(d_sigma_t) & (x0 == 0)
            inf_da_zero = torch.isinf(d_alpha_t) & (x1 == 0)
            safe_ds = torch.where(inf_ds_zero, torch.zeros_like(d_sigma_t), d_sigma_t)
            safe_x0 = torch.where(inf_ds_zero, torch.zeros_like(x0), x0)
            safe_da = torch.where(inf_da_zero, torch.zeros_like(d_alpha_t), d_alpha_t)
            safe_x1 = torch.where(inf_da_zero, torch.zeros_like(x1), x1)
            dx_t = safe_ds * safe_x0 + safe_da * safe_x1

        return PathSample(x_t=x_t, dx_t=dx_t, x_1=x_1, x_0=x_0, t=t)

    def target_to_velocity(self, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from x_1 representation to velocity.

        | given :math:`X_1`.
        | return :math:`\dot{X}_t`.

        Args:
            x_1 (Tensor): target data point.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: velocity.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        a_t = d_sigma_t / sigma_t
        b_t = (d_alpha_t * sigma_t - d_sigma_t * alpha_t) / sigma_t

        return _combine(a_t, x_t, b_t, x_1, t)

    def epsilon_to_velocity(self, epsilon: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from epsilon representation to velocity.

        | given :math:`\epsilon`.
        | return :math:`\dot{X}_t`.

        Args:
            epsilon (Tensor): noise in the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: velocity.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        a_t = d_alpha_t / alpha_t
        b_t = (d_sigma_t * alpha_t - d_alpha_t * sigma_t) / alpha_t

        return _combine(a_t, x_t, b_t, epsilon, t)

    def velocity_to_target(self, velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from velocity to x_1 representation.

        | given :math:`\dot{X}_t`.
        | return :math:`X_1`.

        Args:
            velocity (Tensor): velocity at the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Note:
            For custom :class:`~flow_matching.path.scheduler.Scheduler`
            subclasses overriding ``__call__``, removable endpoint limits where
            ``sigma_t == 0`` and ``|d_sigma_t| == inf`` return the finite limit
            value ``x_t / alpha_t`` (time gradients at that endpoint may remain
            non-finite).

        Returns:
            Tensor: target data point.
        """
        if self._builtin_scheduler_kind == "linear_vp":
            # alpha_t = t, d_alpha_t = 1, sigma_t^2 = 1 - t^2 -> exact smooth
            # a_t = t, b_t = 1 - t^2 (exact slope db/dt = -2 at t = 1).
            # Promote half-precision t to float32 through _combine so small-t
            # derivatives and scaled fp16 gradients do not underflow/overflow.
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            t_w = (
                t_f.to(dtype=torch.float32)
                if t_f.dtype in (torch.float16, torch.bfloat16)
                else t_f
            )
            a_t = t_w
            b_t = (1.0 - t_w) * (1.0 + t_w)
            return _combine(a_t, x_t, b_t, velocity, t, half_source=t_f)

        if self._builtin_scheduler_kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, d_alpha_t = -d_sigma_t = n * t^(n - 1),
            # the factor n * t^(n - 1) cancels analytically:
            #   a_t = 1, b_t = (1 - t^n) * t^(1 - n) / n = (t^(1 - n) - t) / n.
            # For 0 < n < 1, b_t = t * expm1(-n * log(t)) / n is continuous at t = 0
            # (exact removable limit 0 -> x_t) and avoids catastrophic cancellation near
            # t = 1 and for small n (e.g. n = 4e-8 at t = 0.4).
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            n = (
                1.0
                if self._builtin_scheduler_kind == "condot"
                else float(self.scheduler.n)  # type: ignore[attr-defined]
            )
            a_t = torch.ones_like(t_f)
            if n == 1.0:
                b_t = 1.0 - t_f
            elif n < 1.0 and not t_f.dtype.is_complex:
                out_dt = t_f.dtype
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t_f.to(dtype=work_dt)
                t_pos = t_w > 0
                safe_t = torch.where(t_pos, t_w, torch.ones_like(t_w))
                near_1 = t_w > 0.5
                dm1 = torch.where(near_1, t_w - 1.0, torch.zeros_like(t_w))
                log_t = torch.where(near_1, torch.log1p(dm1), torch.log(safe_t))
                arg = -n * log_t
                # For small arg (near t = 1 or tiny n), t * expm1(arg) / n avoids
                # subtracting t^(1-n) - t; for large arg (tiny t), t^(1-n) / n stays
                # bounded without overflowing expm1(-n * log(t)).
                use_expm1 = t_pos & (arg < 1.0)
                safe_arg = torch.where(use_expm1, arg, torch.zeros_like(arg))
                expm1_b = t_w * torch.expm1(safe_arg) / n
                pow_b = (torch.pow(safe_t, 1.0 - n) - t_w) / n
                b_w = torch.where(
                    t_w == 0,
                    torch.zeros_like(t_w),
                    torch.where(use_expm1, expm1_b, pow_b),
                )
                b_t = b_w.to(dtype=out_dt)
            else:
                scheduler_output = self.scheduler(t)
                b_t = scheduler_output.sigma_t / scheduler_output.d_alpha_t
            return _combine(a_t, x_t, b_t, velocity, t)

        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if self._builtin_scheduler_kind == "vp" and isinstance(
            self.scheduler, VPScheduler
        ):
            # alpha_t^2 + sigma_t^2 = 1 cancels 1 / sigma_t:
            # a_t = alpha_t, b_t = sigma_t^2 / d_alpha_t.
            a_t = alpha_t
            if self.scheduler.beta_min == 0.0 and not t.dtype.is_complex:
                # For beta_min == 0, T = 0.5 * B * (1 - t)^2 so
                # sigma_t^2 / d_alpha_t = (1 - t) * sinh(T / 2) / (T / 2)
                # (exact limit 0 and exact slope -1 at t = 1).
                out_dt = (
                    t.dtype
                    if (t.dtype.is_floating_point or t.dtype.is_complex)
                    else torch.get_default_dtype()
                )
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t.to(dtype=work_dt)
                B = self.scheduler.beta_max
                one_minus_t = 1.0 - t_w
                u = 0.25 * B * one_minus_t * one_minus_t
                small = u.abs() < 1e-2
                u_s = torch.where(small, u, torch.zeros_like(u))
                u_l = torch.where(small, torch.ones_like(u), u)
                abs_1mt_l = torch.where(
                    small, torch.ones_like(one_minus_t), one_minus_t.abs()
                )
                large_mag = (-torch.expm1(-2.0 * u_l)) * torch.exp(
                    u_l - torch.log(0.5 * B * abs_1mt_l)
                )
                b_w = torch.where(
                    small,
                    one_minus_t
                    * (1.0 + (u_s * u_s) * (1.0 / 6.0 + (u_s * u_s) / 120.0)),
                    torch.copysign(large_mag, one_minus_t),
                )
                b_t = b_w.to(dtype=out_dt)
            else:
                # For beta_min > 0, compute sigma_t^2 = -expm1(-T) directly (without
                # sqrt's zero-subgradient mask at t = 1) so b_t = -expm1(-T) / d_alpha_t
                # preserves exact value 0 and exact slope -2 at t = 1.
                out_dt = (
                    t.dtype
                    if (t.dtype.is_floating_point or t.dtype.is_complex)
                    else torch.get_default_dtype()
                )
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t.to(dtype=work_dt)
                b = self.scheduler.beta_min
                B = self.scheduler.beta_max
                one_minus_t = 1.0 - t_w
                # Cancellation-free forms for both rising and declining VP schedules:
                # beta(t) = b*t + B*(1 - t), T(t) = 0.5*(1 - t)*(b + beta(t)).
                beta_w = b * t_w + B * one_minus_t
                T_w = 0.5 * one_minus_t * (b + beta_w)
                d_alpha_w = 0.5 * beta_w * torch.exp(-0.5 * T_w)
                b_t = -torch.expm1(-T_w) / d_alpha_w
                return _combine(
                    a_t.to(dtype=work_dt),
                    x_t,
                    b_t,
                    velocity,
                    t,
                    half_source=a_t,
                )
            return _combine(a_t, x_t, b_t, velocity, t)

        rem_sing = (sigma_t == 0) & torch.isinf(d_sigma_t)
        safe_ds = torch.where(rem_sing, -torch.ones_like(d_sigma_t), d_sigma_t)
        safe_alpha = torch.where(rem_sing, alpha_t, torch.ones_like(alpha_t))
        denom = d_alpha_t * sigma_t - safe_ds * alpha_t
        a_t = torch.where(rem_sing, 1.0 / safe_alpha, -safe_ds / denom)
        b_t = torch.where(rem_sing, torch.zeros_like(sigma_t), sigma_t / denom)

        return _combine(a_t, x_t, b_t, velocity, t)

    def epsilon_to_target(self, epsilon: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from epsilon representation to x_1 representation.

        | given :math:`\epsilon`.
        | return :math:`X_1`.

        Args:
            epsilon (Tensor): noise in the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: target data point.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        sigma_t = scheduler_output.sigma_t

        return _combine_div(sigma_t, x_t, epsilon, alpha_t, t)

    def velocity_to_epsilon(self, velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from velocity to noise representation.

        | given :math:`\dot{X}_t`.
        | return :math:`\epsilon`.

        Args:
            velocity (Tensor): velocity at the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Note:
            For custom :class:`~flow_matching.path.scheduler.Scheduler`
            subclasses overriding ``__call__``, removable endpoint limits where
            ``alpha_t == 0`` and ``|d_alpha_t| == inf`` return the finite limit
            value ``x_t / sigma_t`` (time gradients at that endpoint may remain
            non-finite).

        Returns:
            Tensor: noise in the path sample.
        """
        if self._builtin_scheduler_kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, the factor -n * t^(n - 1)
            # cancels analytically: a_t = 1, b_t = -t / n (exact and smooth at t = 0).
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            n = (
                1.0
                if self._builtin_scheduler_kind == "condot"
                else float(self.scheduler.n)  # type: ignore[attr-defined]
            )
            a_t = torch.ones_like(t_f)
            b_t = -t_f / n
            return _combine(a_t, x_t, b_t, velocity, t)

        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if self._builtin_scheduler_kind == "linear_vp":
            # alpha_t = t, d_alpha_t = 1, alpha_t^2 + sigma_t^2 = 1 ->
            # d_sigma_t * alpha_t - d_alpha_t * sigma_t = -1 / sigma_t, so
            # a_t = sigma_t, b_t = -t * sigma_t (avoids d_sigma_t = -inf at t = 1).
            a_t = sigma_t
            b_t = -alpha_t * sigma_t
            return _combine(a_t, x_t, b_t, velocity, t)

        sched_v2e = self.scheduler
        if (
            self._builtin_scheduler_kind == "vp"
            and isinstance(sched_v2e, VPScheduler)
            and sched_v2e.beta_min > 0.0
        ):
            # Unit-norm VP: d_alpha_t = 0.5 * beta(t) * alpha_t, so alpha_t cancels
            # analytically: a_t = sigma_t, b_t = -2 * sigma_t / (b*t + B*(1 - t)).
            # Uses cancellation-free beta(t) in >= float32 for half inputs, avoiding
            # declining-rate cancellation, tiny beta_min fp16 underflow, d_sigma_t=-inf
            # at t=1, and alpha_t underflow at large B.
            out_dt = (
                t.dtype
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else torch.get_default_dtype()
            )
            work_dt = (
                torch.float32 if out_dt in (torch.float16, torch.bfloat16) else out_dt
            )
            t_w = t.to(dtype=work_dt)
            b = sched_v2e.beta_min
            B = sched_v2e.beta_max
            beta_w = b * t_w + B * (1.0 - t_w)
            sigma_w = sigma_t.to(dtype=work_dt)
            a_t = sigma_w
            b_t = (-2.0 * sigma_w) / beta_w
            return _combine(a_t, x_t, b_t, velocity, t, half_source=sigma_t)

        rem_sing = (alpha_t == 0) & torch.isinf(d_alpha_t)
        safe_da = torch.where(rem_sing, torch.ones_like(d_alpha_t), d_alpha_t)
        safe_sigma = torch.where(rem_sing, sigma_t, torch.ones_like(sigma_t))
        denom = d_sigma_t * alpha_t - safe_da * sigma_t
        a_t = torch.where(rem_sing, 1.0 / safe_sigma, -safe_da / denom)
        b_t = torch.where(rem_sing, torch.zeros_like(alpha_t), alpha_t / denom)

        return _combine(a_t, x_t, b_t, velocity, t)

    def target_to_epsilon(self, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from x_1 representation to epsilon.

        | given :math:`X_1`.
        | return :math:`\epsilon`.

        Args:
            x_1 (Tensor): target data point.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: noise in the path sample.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        sigma_t = scheduler_output.sigma_t

        return _combine_div(alpha_t, x_t, x_1, sigma_t, t)


class CondOTProbPath(AffineProbPath):
    r"""The ``CondOTProbPath`` class represents a conditional optimal transport probability path.

    This class is a specialized version of the ``AffineProbPath`` that uses a conditional optimal transport scheduler to determine the parameters of the affine transformation.

    The parameters :math:`\alpha_t` and :math:`\sigma_t` for the conditional optimal transport path are defined as:

    .. math::

        \alpha_t = t \quad \text{and} \quad \sigma_t = 1 - t.
    """

    def __init__(self) -> None:
        self.scheduler = CondOTScheduler()
