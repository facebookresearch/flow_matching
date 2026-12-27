# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys

from typing import Any, Optional

import torch
import torch.nn.functional as F

from torch import Tensor

from flow_matching.path.path import ProbPath

from flow_matching.path.path_sample import DiscretePathSample
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    PolynomialConvexScheduler,
)

_compiler_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_HAS_COMPILER_IS_COMPILING = _compiler_is_compiling is not None


def _is_compiling() -> bool:
    if _compiler_is_compiling is not None:
        return bool(_compiler_is_compiling())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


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


def _align_logits_and_tokens(
    posterior: Tensor, x_t: Tensor, t: Tensor
) -> tuple[Tensor, Tensor]:
    """Align the lower-rank operand to batch axis 0 only when that is the one valid reading."""
    p_batch_ndim = posterior.ndim - 1
    if t.ndim == 0 or p_batch_ndim == x_t.ndim or p_batch_ndim == 0 or x_t.ndim == 0:
        return posterior, x_t
    wide = posterior.shape[:-1] if p_batch_ndim > x_t.ndim else x_t.shape
    narrow = x_t.shape if p_batch_ndim > x_t.ndim else posterior.shape[:-1]
    batched = _guard_or_false(wide[0] == narrow[0]) or (
        _guard_or_false(wide[0] == 1) and _guard_or_false(narrow[0] == t.shape[0])
    )
    if not batched or _guard_or_false(narrow[0] == 1):
        return posterior, x_t
    right_aligned = all(
        _guard_or_false(a == b) or _guard_or_false(a == 1) or _guard_or_false(b == 1)
        for a, b in zip(wide[len(wide) - len(narrow) :], narrow)
    )
    if right_aligned:
        raise ValueError(
            f"Ambiguous shapes: posterior batch shape {tuple(posterior.shape[:-1])} and "
            f"x_t shape {tuple(x_t.shape)}. Insert the missing axes explicitly "
            "(x[:, None] for a batch, x[None] for a shared tensor)."
        )
    if p_batch_ndim > x_t.ndim:
        while x_t.ndim < p_batch_ndim:
            x_t = x_t.unsqueeze(1)
    else:
        while posterior.ndim - 1 < x_t.ndim:
            posterior = posterior.unsqueeze(1)
    return posterior, x_t


def _is_builtin_condot_call(scheduler: ConvexScheduler) -> bool:
    """Return True when ``scheduler`` uses the unmodified ``CondOTScheduler.__call__``."""
    sched_cls = scheduler.__class__
    if sched_cls is CondOTScheduler:
        return True
    return (
        isinstance(scheduler, CondOTScheduler)
        and sched_cls.__call__ is CondOTScheduler.__call__
    )


def _align_time_to_batch(t: Tensor, batch_shape: torch.Size) -> Tensor:
    """Align validated ``t`` to ``(*batch_shape, 1)``, preserving explicit leading broadcasts."""
    target_ndim = len(batch_shape) + 1
    if t.ndim > target_ndim:
        n_b = len(batch_shape)
        # Squeeze pure column time (B, 1, ..., 1) -> (B, 1, ..., 1) of rank target_ndim.
        is_col_t = (
            n_b > 0
            and _guard_or_false(t.shape[0] == batch_shape[0])
            and all(_guard_or_false(sz == 1) for sz in t.shape[1:])
        )
        # Also squeeze exact (*batch_shape, 1, ..., 1) when it is NOT already a valid
        # right-aligned full-rank leading broadcast (e.g. (2, 4, 1, 1) on (2, 4, 5)),
        # so explicit leading-axis broadcasts like (K, B, 1, 1) stay untouched even when B == L.
        valid_right_bcast = all(
            _guard_or_false(t.shape[t.ndim - 1 - n_b + i] == batch_shape[i])
            or _guard_or_false(t.shape[t.ndim - 1 - n_b + i] == 1)
            for i in range(n_b)
        )
        exact_prefix = n_b > 0 and all(
            _guard_or_false(t.shape[i] == batch_shape[i]) for i in range(n_b)
        )
        if is_col_t or (exact_prefix and not valid_right_bcast):
            return t.reshape(t.shape[:target_ndim])
        return t
    t_aligned = t
    for _ in range(target_ndim - t_aligned.ndim):
        t_aligned = t_aligned.unsqueeze(-1)
    return t_aligned


def _is_builtin_poly_call(scheduler: ConvexScheduler) -> bool:
    """Return True when ``scheduler`` uses the unmodified ``PolynomialConvexScheduler.__call__``."""
    sched_cls = scheduler.__class__
    if sched_cls is PolynomialConvexScheduler:
        return True
    return (
        isinstance(scheduler, PolynomialConvexScheduler)
        and sched_cls.__call__ is PolynomialConvexScheduler.__call__
    )


def _safe_div_grad(num: Tensor, denom: Tensor) -> Tensor:
    """Compute ``num / denom`` isolating zero-denominator and non-finite rows in backward."""
    bad = (denom == 0) | (~torch.isfinite(denom)) | (~torch.isfinite(num))
    safe_num = torch.where(bad, torch.zeros_like(num), num)
    safe_d = torch.where(bad, torch.ones_like(denom), denom)
    live = safe_num / safe_d
    raw_sing = num.detach() / denom.detach()
    return torch.where(bad, raw_sing, live)


def _reduce_to_shape(grad: Tensor, target_shape: torch.Size) -> Tensor:
    """Sum broadcast axes of ``grad`` to match ``target_shape``."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    reduce_dims = [
        i
        for i, (g_sz, t_sz) in enumerate(zip(grad.shape, target_shape))
        if t_sz == 1 and g_sz != 1
    ]
    if reduce_dims:
        grad = grad.sum(dim=reduce_dims, keepdim=True)
    return grad


class _ZeroSafeScaleMulFn(torch.autograd.Function):
    """Multiply ``scale * delta`` in eager mode with singular-row backward isolation.

    Applies row-level ``point_mass_inf`` zeroing in forward while reducing
    ``grad_scale`` directly to the un-broadcasted ``scale.shape`` in backward
    (preserving bitwise gradient parity on ordinary steps), and saves ``delta``
    only when ``scale`` requires gradients.
    """

    @staticmethod
    def forward(
        ctx: Any,
        scale: Tensor,
        delta: Tensor,
        bad_s: Tensor,
        point_mass_inf: Tensor,
    ) -> Tensor:
        eff_scale = torch.where(point_mass_inf, torch.zeros_like(scale), scale)
        res = eff_scale * delta
        ctx.save_delta = bool(ctx.needs_input_grad[0])
        ctx.delta_shape = delta.shape
        ctx.delta_dtype = delta.dtype
        ctx.scale_shape = scale.shape
        ctx.scale_dtype = scale.dtype
        if ctx.save_delta:
            ctx.save_for_backward(scale, bad_s, delta)
        else:
            ctx.save_for_backward(scale, bad_s)
        return res

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor], None, None]:
        grad_out = grad_outputs[0]
        if ctx.save_delta:
            scale, bad_s, delta = ctx.saved_tensors
        else:
            scale, bad_s = ctx.saved_tensors
            delta = None
        grad_scale: Optional[Tensor] = None
        grad_delta: Optional[Tensor] = None
        if ctx.needs_input_grad[0] and delta is not None:
            gs_raw = _reduce_to_shape(grad_out * delta, ctx.scale_shape)
            grad_scale = torch.where(bad_s, torch.zeros_like(gs_raw), gs_raw)
            if grad_scale.dtype != ctx.scale_dtype:
                grad_scale = grad_scale.to(dtype=ctx.scale_dtype)
        if ctx.needs_input_grad[1]:
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            grad_delta = _reduce_to_shape(grad_out * safe_s, ctx.delta_shape)
            if grad_delta.dtype != ctx.delta_dtype:
                grad_delta = grad_delta.to(dtype=ctx.delta_dtype)
        return grad_scale, grad_delta, None, None


def _promote_float_dtypes(dt1: torch.dtype, dt2: torch.dtype) -> torch.dtype:
    """Return promoted floating dtype without torch.promote_types (PyTorch 2.1 fullgraph-safe)."""
    if dt1 == dt2:
        return dt1
    if dt1 == torch.float64 or dt2 == torch.float64:
        return torch.float64
    if dt1 == torch.float32 or dt2 == torch.float32:
        return torch.float32
    if (dt1 == torch.float16 and dt2 == torch.bfloat16) or (
        dt1 == torch.bfloat16 and dt2 == torch.float16
    ):
        return torch.float32
    return dt1 if dt1.is_floating_point else dt2


class MixtureDiscreteProbPath(ProbPath[DiscretePathSample]):
    r"""The ``MixtureDiscreteProbPath`` class defines a factorized discrete probability path.

    Given endpoints :math:`(X_0, X_1)` and time :math:`t \in [0, 1]`, each coordinate
    independently selects the source token :math:`X_0^i` with probability
    :math:`\sigma_t` and the target token :math:`X_1^i` with probability
    :math:`1 - \sigma_t = \kappa_t` (arXiv:2412.06264 §7.5.4 Eqs. 7.21–7.23):

    .. math::

        p_t(x^i \mid X_0, X_1) = \sigma_t \delta_{X_0^i}(x^i) + (1 - \sigma_t) \delta_{X_1^i}(x^i),

    where :math:`\sigma_t` is provided by the scheduler. These are per-coordinate
    selection probabilities (a coordinate with :math:`X_0^i = X_1^i` always equals both).

    Example:

    .. code-block:: python

        import torch
        from flow_matching.path import MixtureDiscreteProbPath
        from flow_matching.path.scheduler import PolynomialConvexScheduler

        torch.manual_seed(0)
        x_0 = torch.zeros((1, 3, 3), dtype=torch.long)
        x_1 = torch.ones((1, 3, 3), dtype=torch.long)

        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
        sample_early = path.sample(x_0, x_1, t=torch.tensor([0.1])).x_t
        sample_mid = path.sample(x_0, x_1, t=torch.tensor([0.5])).x_t
        sample_end = path.sample(x_0, x_1, t=torch.tensor([1.0])).x_t  # all ones

    Args:
        scheduler (ConvexScheduler): The scheduler that provides :math:`\sigma_t`.

    Raises:
        AssertionError: If ``scheduler`` is not a :class:`~flow_matching.path.scheduler.ConvexScheduler`.
    """

    def __init__(self, scheduler: ConvexScheduler):
        if not isinstance(scheduler, ConvexScheduler):
            raise AssertionError(
                "Scheduler for ConvexProbPath must be a ConvexScheduler."
            )

        self.scheduler = scheduler

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> DiscretePathSample:
        r"""Sample from the discrete mixture probability path:

        | given :math:`(X_0,X_1) \sim \pi(X_0,X_1)` and a convex scheduler :math:`(\alpha_t,\sigma_t)` with :math:`\sigma_t = 1 - \alpha_t`.
        | return :math:`X_0, X_1, t`, and :math:`X_t \sim p_t`.

        Args:
            x_0 (Tensor): source data point, shape (batch_size, ...).
            x_1 (Tensor): target data point, shape (batch_size, ...).
            t (Tensor): times in [0,1], shape (batch_size).

        Returns:
            DiscretePathSample: a conditional sample at :math:`X_t \sim p_t`.
        """
        self.assert_sample_shape(x_0=x_0, x_1=x_1, t=t)

        x0, x1 = _align_sample_axes(x_0, x_1)
        sample_shape = torch.broadcast_shapes(x0.shape, x1.shape)

        eval_dtype = torch.float64 if t.dtype == torch.float64 else torch.float32
        rand_dtype = torch.float32 if x_1.device.type == "mps" else torch.float64
        t_eval = (
            t.to(dtype=eval_dtype) if t.dtype in (torch.float16, torch.bfloat16) else t
        )
        alpha_t = self.scheduler(t_eval).alpha_t.to(dtype=rand_dtype)
        alpha_t = alpha_t.reshape(-1, *([1] * (len(sample_shape) - 1)))

        target_indices = (
            torch.rand(size=sample_shape, device=x_1.device, dtype=rand_dtype) < alpha_t
        )
        x_t = torch.where(condition=target_indices, input=x1, other=x0)

        return DiscretePathSample(x_t=x_t, x_1=x_1, x_0=x_0, t=t)

    def _jump_rate_scale(
        self, t_aligned: Tensor, target_dtype: Optional[torch.dtype] = None
    ) -> tuple[Tensor, bool, Optional[Tensor]]:
        track_t_grad = torch.is_grad_enabled() and t_aligned.requires_grad
        if _is_builtin_poly_call(self.scheduler) and t_aligned.dtype.is_floating_point:
            n = float(self.scheduler.n)  # type: ignore[attr-defined]
            if n != 1.0:
                out_dt = (
                    _promote_float_dtypes(t_aligned.dtype, target_dtype)
                    if target_dtype is not None
                    else t_aligned.dtype
                )
                scale_dt = torch.float32 if out_dt == torch.float16 else out_dt
                work_dt = (
                    torch.float32 if t_aligned.device.type == "mps" else torch.float64
                )
                t_w = t_aligned.to(dtype=work_dt)
                in_pos = (t_w > 0.0) & (t_w <= 1.0)
                safe_t_pos = torch.where(in_pos, t_w, torch.ones_like(t_w))
                raw_denom_w = 1.0 - torch.pow(safe_t_pos, n)
                # Use -expm1(n * log(t)) whenever t is near 1 OR 1 - t**n cancels
                # (e.g. tiny n = 1e-10 at t = 0.4). For 0 < n < 1 with half-precision t,
                # evaluate n * t^(n - 1) in float64/float32 across all t in (0, 1] so
                # small-t rates (e.g. FP16 t = 2^-24, n = 0.25/0.3/0.5) never overflow
                # or poison sibling grads, while keeping bitwise parity on regular fp32/bf16.
                use_expm1 = in_pos & ((t_w > 0.9) | (raw_denom_w < 0.05))
                if (
                    n < 1.0
                    and work_dt == torch.float64
                    and t_aligned.dtype
                    in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    use_wide = in_pos
                else:
                    use_wide = use_expm1
                gt_half = use_expm1 & (t_w > 0.5)
                safe_dm1 = torch.where(gt_half, t_w - 1.0, torch.zeros_like(t_w))
                safe_t_ex = torch.where(use_expm1, t_w, torch.ones_like(t_w))
                log_t = torch.where(
                    gt_half, torch.log1p(safe_dm1), torch.log(safe_t_ex)
                )
                expm1_val = -torch.expm1(n * log_t)
                expm1_pos0 = torch.where(
                    t_w == 1.0,
                    torch.zeros_like(expm1_val) + (expm1_val - expm1_val.detach()),
                    expm1_val,
                )
                denom_wide = torch.where(use_expm1, expm1_pos0, raw_denom_w)
                safe_t_wide = torch.where(use_wide, t_w, torch.ones_like(t_w))
                d_alpha_wide = n * torch.pow(safe_t_wide, n - 1.0)
                safe_denom_wide = torch.where(
                    use_wide, denom_wide, torch.ones_like(denom_wide)
                )
                if track_t_grad:
                    wide_scale = _safe_div_grad(d_alpha_wide, safe_denom_wide).to(
                        dtype=scale_dt
                    )
                else:
                    wide_scale = (d_alpha_wide / safe_denom_wide).to(dtype=scale_dt)
                t_base = torch.where(
                    use_wide, torch.full_like(t_aligned, 0.5), t_aligned
                )
                base_out = self.scheduler(t_base)
                base_denom = base_out.sigma_t
                safe_base_denom = torch.where(
                    use_wide, torch.ones_like(base_denom), base_denom
                )
                if torch.is_grad_enabled() and (
                    base_out.d_alpha_t.requires_grad or safe_base_denom.requires_grad
                ):
                    base_scale = _safe_div_grad(base_out.d_alpha_t, safe_base_denom).to(
                        dtype=scale_dt
                    )
                else:
                    base_scale = (base_out.d_alpha_t / safe_base_denom).to(
                        dtype=scale_dt
                    )
                return (
                    torch.where(use_wide, wide_scale, base_scale),
                    out_dt == torch.float16,
                    None,
                )
        t_eval = t_aligned
        if (
            target_dtype is not None
            and t_aligned.dtype in (torch.float16, torch.bfloat16)
            and (
                _is_builtin_condot_call(self.scheduler)
                or _is_builtin_poly_call(self.scheduler)
            )
        ):
            out_dt = _promote_float_dtypes(t_aligned.dtype, target_dtype)
            if out_dt != t_aligned.dtype:
                t_eval = t_aligned.to(dtype=out_dt)
        scheduler_output = self.scheduler(t_eval)
        raw_denom = scheduler_output.sigma_t
        raw_num = scheduler_output.d_alpha_t
        zero_sigma = (
            (raw_denom.detach() == 0) & torch.isfinite(raw_num.detach())
            if not raw_denom.dtype.is_complex
            else None
        )
        if (
            torch.is_grad_enabled()
            and (raw_num.requires_grad or raw_denom.requires_grad)
            and not raw_denom.dtype.is_complex
        ):
            return _safe_div_grad(raw_num, raw_denom), False, zero_sigma
        return raw_num / raw_denom, False, zero_sigma

    def _one_hot_velocity(
        self,
        posterior: Tensor,
        x_t_long: Tensor,
        t_aligned: Tensor,
        vocabulary_size: int,
        narrow_to_fp16: bool = False,
    ) -> Tensor:
        if _HAS_COMPILER_IS_COMPILING or not _is_compiling():
            one_hot = F.one_hot(x_t_long, num_classes=vocabulary_size)
        else:
            # PyTorch 2.1-2.2 cannot trace F.one_hot under fullgraph=True.
            one_hot = x_t_long.new_zeros((*x_t_long.shape, vocabulary_size)).scatter(
                -1, x_t_long.unsqueeze(-1), 1
            )
        scale, widened_fp16, zero_sigma = self._jump_rate_scale(
            t_aligned, target_dtype=posterior.dtype
        )
        one_hot_bool = one_hot.bool()
        p_xt = (posterior * one_hot_bool).sum(dim=-1, keepdim=True)
        off_diag = torch.where(one_hot_bool, torch.zeros_like(posterior), posterior)
        if posterior.dtype in (torch.float16, torch.bfloat16):
            tail_diag = (-off_diag.sum(dim=-1, keepdim=True, dtype=torch.float32)).to(
                dtype=posterior.dtype
            )
        else:
            tail_diag = -off_diag.sum(dim=-1, keepdim=True)
        diag = torch.where(p_xt > 0.75, tail_diag, p_xt - 1.0)
        delta = torch.where(one_hot_bool, diag, posterior)
        needs_grad = torch.is_grad_enabled() and (
            delta.requires_grad or scale.requires_grad
        )
        if not scale.dtype.is_complex:
            sing_scale = (
                torch.isinf(scale.detach()) | zero_sigma
                if zero_sigma is not None
                else torch.isinf(scale.detach())
            )
            pm_row = (tail_diag.detach() == 0) & sing_scale
            eff_scale = torch.where(pm_row, torch.zeros_like(scale), scale)
        else:
            eff_scale = scale
        if widened_fp16:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(eff_scale), eff_scale)
            s_div = torch.where(
                safe_s.abs() > 32768.0,
                torch.full_like(safe_s, 256.0),
                torch.ones_like(safe_s),
            )
            live = (delta * (safe_s / s_div).to(dtype=torch.float16)) * s_div.to(
                dtype=torch.float16
            )
            sing = (eff_scale.detach() * delta.detach()).to(dtype=torch.float16)
            return torch.where(bad_s, sing, live)
        if needs_grad and not scale.dtype.is_complex:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(eff_scale), eff_scale)
            live = safe_s * delta
            sing = eff_scale.detach() * delta.detach()
            res = torch.where(bad_s, sing, live)
        else:
            res = eff_scale * delta
        return res.to(dtype=torch.float16) if narrow_to_fp16 else res

    def posterior_to_velocity(
        self, posterior_logits: Tensor, x_t: Tensor, t: Tensor
    ) -> Tensor:
        r"""Convert the factorized posterior to velocity.

        | given :math:`p(X_1|X_t)`. In the factorized case: :math:`\prod_i p(X_1^i | X_t)`.
        | return :math:`u_t`.

        Args:
            posterior_logits (Tensor): logits of the x_1 posterior conditional on x_t, shape (..., vocab size).
            x_t (Tensor): path sample at time t, shape (...).
            t (Tensor): time in [0,1].

        Raises:
            TypeError: If ``x_t`` is not an integer tensor.
            ValueError: If operand shapes are ambiguous or ``t.ndim`` exceeds the batch rank with a non-singleton trailing axis.

        Note:
            For batched calls (``t.ndim >= 1``) with mixed-rank ``posterior_logits``
            and ``x_t``, the lower-rank operand is aligned along batch axis 0 only
            when batched alignment is the unique valid reading (equal leading sizes,
            or a higher-rank singleton batch axis ``1`` paired with
            ``narrow[0] == t.shape[0]``); if both batched and right-aligned shared
            readings are valid (for example ``B == L``), a ``ValueError`` is raised
            asking for explicit axes. With a 0-D scalar ``t``, standard
            right-aligned broadcasting is used. At singular jump-rate endpoints
            (such as ``t = 1`` where ``sigma_t == 0``, or ``t = 0`` for
            ``PolynomialConvexScheduler(n < 1)``), exact point-mass posteriors
            map ``0 * inf`` to ``0`` and reverse-/forward-mode derivatives on
            singular rows use a zero surrogate so unselected singular rows do
            not inject ``NaN`` into shared gradients.

        Returns:
            Tensor: velocity.
        """
        if (
            x_t.dtype == torch.bool
            or x_t.dtype.is_floating_point
            or x_t.dtype.is_complex
        ):
            raise TypeError(
                f"x_t must be an integer tensor of token indices, got dtype {x_t.dtype}."
            )

        is_poly_sub1 = (
            _is_builtin_poly_call(self.scheduler)
            and float(self.scheduler.n) < 1.0  # type: ignore[attr-defined]
        )
        promote_half_softmax = (
            posterior_logits.dtype in (torch.float16, torch.bfloat16)
            and t.dtype in (torch.float32, torch.float64)
        ) or (posterior_logits.dtype == torch.float16 and is_poly_sub1)
        narrow_fp16_poly = (
            posterior_logits.dtype == torch.float16
            and is_poly_sub1
            and (t.dtype == torch.float16 or not t.dtype.is_floating_point)
        )
        if promote_half_softmax:
            posterior = torch.softmax(posterior_logits, dim=-1, dtype=torch.float32)
        else:
            posterior = torch.softmax(posterior_logits, dim=-1)
        vocabulary_size = posterior.shape[-1]
        posterior, x_t = _align_logits_and_tokens(posterior, x_t, t)
        batch_shape = torch.broadcast_shapes(posterior.shape[:-1], x_t.shape)
        if t.ndim > len(batch_shape) and any(
            not _guard_or_false(sz == 1) for sz in t.shape[len(batch_shape) :]
        ):
            raise ValueError(
                f"t has shape {tuple(t.shape)} with {t.ndim} dimension(s) and non-singleton "
                f"trailing axis, exceeding the batch rank {len(batch_shape)} of "
                f"posterior_logits {tuple(posterior_logits.shape)} and x_t {tuple(x_t.shape)}."
            )
        t_aligned = _align_time_to_batch(t, batch_shape)

        # Under torch.compile, F.one_hot handles symbolic/unbacked shapes without
        # data-dependent guards and fuses into a single output buffer under Inductor.
        if _is_compiling():
            return self._one_hot_velocity(
                posterior,
                x_t.long(),
                t_aligned,
                vocabulary_size,
                narrow_to_fp16=narrow_fp16_poly,
            )

        if x_t.shape != posterior.shape[:-1]:
            if x_t.numel() > 0 and 0 in batch_shape:
                # Rare empty-broadcast path: run both a 1-element zero gather (for
                # vmap bounds checking) and F.one_hot to match eager/vmap bounds.
                x_t_long = x_t.long()
                vocab_zeros = (
                    posterior.new_zeros(1).expand(vocabulary_size)
                    if vocabulary_size > 0
                    else posterior.new_zeros(0)
                )
                marker = vocab_zeros.gather(0, x_t_long.flatten()).sum(
                    dim=0, keepdim=True
                )
                posterior = posterior.expand(*batch_shape, vocabulary_size)
                out_empty = self._one_hot_velocity(
                    posterior,
                    x_t_long,
                    t_aligned,
                    vocabulary_size,
                    narrow_to_fp16=narrow_fp16_poly,
                ) + (marker.to(dtype=torch.float16) if narrow_fp16_poly else marker)
                return out_empty
            if posterior.shape[:-1] != batch_shape:
                posterior = posterior.expand(*batch_shape, vocabulary_size)
            if x_t.shape != batch_shape:
                x_t = x_t.expand(*batch_shape)

        scale, widened_fp16, zero_sigma = self._jump_rate_scale(
            t_aligned, target_dtype=posterior.dtype
        )

        # Preserve exact CTMC rate conservation (sum_j u_t = 0) and nonzero diagonal
        # gradients near p[x_t] -> 1 (p_xt > 0.75) by computing the diagonal from the
        # off-diagonal tail (-sum_{j != x_t} p_j), while keeping exact p_xt - 1.0
        # below 0.75 and <= 3x peak memory (no int64 one_hot buffer).
        idx = x_t.long().unsqueeze(-1)
        p_xt = posterior.gather(-1, idx)
        zero_src = torch.zeros_like(idx, dtype=posterior.dtype)
        out = posterior.scatter(-1, idx, zero_src)
        if posterior.dtype in (torch.float16, torch.bfloat16):
            tail_diag = (-out.sum(dim=-1, keepdim=True, dtype=torch.float32)).to(
                dtype=posterior.dtype
            )
        else:
            tail_diag = -out.sum(dim=-1, keepdim=True)
        diag = torch.where(p_xt > 0.75, tail_diag, p_xt - 1.0)
        # Row-level exact point-mass detection from the already-computed
        # off-diagonal sum ``tail_diag`` (shape (..., 1)): zero off-diagonal
        # mass (``tail_diag == 0``) at ``scale == +-inf`` gives exact 0 with
        # zero extra full-vocab passes (1.0x speed and HBM on ordinary steps),
        # while preserving NaN logits (where ``tail_diag`` is NaN -> False).
        if not scale.dtype.is_complex:
            sing_scale = (
                torch.isinf(scale.detach()) | zero_sigma
                if zero_sigma is not None
                else torch.isinf(scale.detach())
            )
            point_mass_inf = (tail_diag.detach() == 0) & sing_scale
            eff_scale = torch.where(point_mass_inf, torch.zeros_like(scale), scale)
        else:
            eff_scale = scale

        in_functorch = torch._C._are_functorch_transforms_active()
        has_dual_tangent = (not in_functorch) and (
            torch.autograd.forward_ad.unpack_dual(posterior).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(scale).tangent is not None
        )
        if not (
            posterior.requires_grad
            or scale.requires_grad
            or has_dual_tangent
            or in_functorch
            or torch.jit.is_tracing()
        ):
            out.scatter_(-1, idx, diag)
            if widened_fp16:
                s_div = torch.where(
                    eff_scale.abs() > 32768.0,
                    torch.full_like(eff_scale, 256.0),
                    torch.ones_like(eff_scale),
                )
                s_a = (eff_scale / s_div).to(dtype=torch.float16)
                s_b = s_div.to(dtype=torch.float16)
                if out.shape == torch.broadcast_shapes(out.shape, s_a.shape):
                    out.mul_(s_a)
                    out.mul_(s_b)
                    return out
                return (out * s_a) * s_b
            if eff_scale.dtype == out.dtype and out.shape == torch.broadcast_shapes(
                out.shape, eff_scale.shape
            ):
                out.mul_(eff_scale)
                return out.to(dtype=torch.float16) if narrow_fp16_poly else out
            res_ng = eff_scale * out
            return res_ng.to(dtype=torch.float16) if narrow_fp16_poly else res_ng
        delta = out.scatter(-1, idx, diag)
        del out
        use_custom_mul = (
            torch.is_grad_enabled()
            and (delta.requires_grad or scale.requires_grad)
            and not scale.dtype.is_complex
            and not has_dual_tangent
            and not in_functorch
            and not torch.jit.is_tracing()
        )
        if widened_fp16:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            s_div = torch.where(
                safe_s.abs() > 32768.0,
                torch.full_like(safe_s, 256.0),
                torch.ones_like(safe_s),
            )
            s_a = (
                torch.where(bad_s, scale, safe_s / s_div).to(dtype=torch.float16)
                if use_custom_mul
                else (safe_s / s_div).to(dtype=torch.float16)
            )
            s_b = s_div.to(dtype=torch.float16)
            if use_custom_mul:
                res_a = _ZeroSafeScaleMulFn.apply(s_a, delta, bad_s, point_mass_inf)
                return res_a * s_b
            live = (delta * s_a) * s_b
            sing = (eff_scale.detach() * delta.detach()).to(dtype=torch.float16)
            return torch.where(bad_s, sing, live)
        if use_custom_mul:
            bad_s = ~torch.isfinite(scale)
            res = _ZeroSafeScaleMulFn.apply(scale, delta, bad_s, point_mass_inf)
        elif not scale.dtype.is_complex:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(eff_scale), eff_scale)
            live = safe_s * delta
            sing = eff_scale.detach() * delta.detach()
            res = torch.where(bad_s, sing, live)
        else:
            res = eff_scale * delta
        return res.to(dtype=torch.float16) if narrow_fp16_poly else res
