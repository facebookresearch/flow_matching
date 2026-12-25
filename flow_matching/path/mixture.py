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
from flow_matching.path.scheduler import ConvexScheduler, PolynomialConvexScheduler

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


_CHUNK_BYTES_THRESHOLD = 4 * 1024 * 1024


def _zero_inf_times_zero_inplace(res: Tensor, scale_inf: Tensor, delta: Tensor) -> None:
    """Zero ``0 * +-inf -> NaN`` entries in place on ``res`` with bounded launches and HBM."""
    n_el = res.numel()
    if n_el == 0:
        return
    if n_el * res.element_size() <= _CHUNK_BYTES_THRESHOLD:
        m = delta.expand_as(res) == 0
        m.logical_and_(scale_inf)
        res.masked_fill_(m, 0.0)
        return
    # Slice along the first axis with size > 1 into <= 8 chunks without copying
    # broadcast tensors (<= 0.06x bool scratch, <= 8 launches independent of B).
    dim = 0
    for d in range(res.ndim):
        if res.shape[d] > 1:
            dim = d
            break
    dim_size = res.shape[dim]
    step = max(1, (dim_size + 7) // 8)
    s_exp = scale_inf.expand_as(res)
    d_exp = delta.expand_as(res)
    for start in range(0, dim_size, step):
        length = min(step, dim_size - start)
        r_sl = res.narrow(dim, start, length)
        d_sl = d_exp.narrow(dim, start, length)
        s_sl = s_exp.narrow(dim, start, length)
        m_c = d_sl == 0
        m_c.logical_and_(s_sl)
        r_sl.masked_fill_(m_c, 0.0)


class _ZeroSafeScaleMulFn(torch.autograd.Function):
    """Multiply ``scale * delta`` in eager mode with O(1) extra HBM and singular-row isolation.

    Sets ``0 * +-inf -> 0`` on exact point-mass posteriors at singular times
    (``t = 1``) in place on the single output buffer, and zeroes backward
    contributions on non-finite ``scale`` rows so unselected singular rows never
    poison shared parameter or time gradients with ``0 * inf = NaN``.
    """

    @staticmethod
    def forward(ctx: Any, scale: Tensor, delta: Tensor) -> Tensor:
        res = scale * delta
        if not scale.dtype.is_complex:
            _zero_inf_times_zero_inplace(res, torch.isinf(scale), delta)
        ctx.save_for_backward(scale, delta)
        return res

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        grad_out = grad_outputs[0]
        scale, delta = ctx.saved_tensors
        bad_s = ~torch.isfinite(scale)
        grad_scale: Optional[Tensor] = None
        grad_delta: Optional[Tensor] = None
        if ctx.needs_input_grad[0]:
            gs_raw = _reduce_to_shape(grad_out * delta, scale.shape)
            grad_scale = torch.where(bad_s, torch.zeros_like(gs_raw), gs_raw)
            if grad_scale.dtype != scale.dtype:
                grad_scale = grad_scale.to(dtype=scale.dtype)
        if ctx.needs_input_grad[1]:
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            grad_delta = _reduce_to_shape(grad_out * safe_s, delta.shape)
            if grad_delta.dtype != delta.dtype:
                grad_delta = grad_delta.to(dtype=delta.dtype)
        return grad_scale, grad_delta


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
    ) -> tuple[Tensor, bool]:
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
                if n < 1.0 and t_aligned.dtype in (torch.float16, torch.bfloat16):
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
                return torch.where(use_wide, wide_scale, base_scale), (
                    out_dt == torch.float16
                )
        scheduler_output = self.scheduler(t_aligned)
        raw_denom = scheduler_output.sigma_t
        if (
            torch.is_grad_enabled()
            and (scheduler_output.d_alpha_t.requires_grad or raw_denom.requires_grad)
            and not raw_denom.dtype.is_complex
        ):
            return _safe_div_grad(scheduler_output.d_alpha_t, raw_denom), False
        return scheduler_output.d_alpha_t / raw_denom, False

    def _one_hot_velocity(
        self,
        posterior: Tensor,
        x_t_long: Tensor,
        t: Tensor,
        vocabulary_size: int,
        target_ndim: int,
        narrow_to_fp16: bool = False,
    ) -> Tensor:
        if _HAS_COMPILER_IS_COMPILING or not _is_compiling():
            one_hot = F.one_hot(x_t_long, num_classes=vocabulary_size)
        else:
            # PyTorch 2.1-2.2 cannot trace F.one_hot under fullgraph=True.
            one_hot = x_t_long.new_zeros((*x_t_long.shape, vocabulary_size)).scatter(
                -1, x_t_long.unsqueeze(-1), 1
            )
        t_aligned = t
        for _ in range(target_ndim - t.dim()):
            t_aligned = t_aligned.unsqueeze(-1)
        scale, widened_fp16 = self._jump_rate_scale(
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
        if widened_fp16:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            s_div = torch.where(
                safe_s.abs() > 32768.0,
                torch.full_like(safe_s, 256.0),
                torch.ones_like(safe_s),
            )
            live = (delta * (safe_s / s_div).to(dtype=torch.float16)) * s_div.to(
                dtype=torch.float16
            )
            sing = torch.where(
                torch.isinf(scale) & (delta == 0),
                torch.zeros_like(live),
                (scale.detach() * delta.detach()).to(dtype=torch.float16),
            )
            return torch.where(bad_s, sing, live)
        if needs_grad and not scale.dtype.is_complex:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            live = safe_s * delta
            sing = torch.where(
                torch.isinf(scale) & (delta == 0),
                torch.zeros_like(live),
                scale.detach() * delta.detach(),
            )
            res = torch.where(bad_s, sing, live)
        elif not scale.dtype.is_complex:
            scale_inf = torch.isinf(scale)
            res = torch.where(
                scale_inf & (delta == 0), torch.zeros_like(delta), scale * delta
            )
        else:
            res = scale * delta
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
            ValueError: If operand shapes are ambiguous or ``t.ndim`` exceeds the batch rank with a non-singleton last axis.

        Note:
            For batched calls (``t.ndim >= 1``) with mixed-rank ``posterior_logits``
            and ``x_t``, the lower-rank operand is aligned along batch axis 0 only
            when batched alignment is the unique valid reading (equal leading sizes,
            or a higher-rank singleton batch axis ``1`` paired with
            ``narrow[0] == t.shape[0]``); if both batched and right-aligned shared
            readings are valid (for example ``B == L``), a ``ValueError`` is raised
            asking for explicit axes. With a 0-D scalar ``t``, standard
            right-aligned broadcasting is used.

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

        is_fp16_grad = (
            posterior_logits.dtype == torch.float16
            and posterior_logits.requires_grad
            and torch.is_grad_enabled()
        )
        promote_fp16_poly_grad = (
            posterior_logits.dtype == torch.float16
            and t.dtype in (torch.float32, torch.float64)
        ) or (
            is_fp16_grad
            and _is_builtin_poly_call(self.scheduler)
            and float(self.scheduler.n) < 1.0  # type: ignore[attr-defined]
        )
        narrow_fp16_poly_grad = promote_fp16_poly_grad and (
            t.dtype == torch.float16 or not t.dtype.is_floating_point
        )
        if promote_fp16_poly_grad:
            posterior = torch.softmax(posterior_logits, dim=-1, dtype=torch.float32)
        else:
            posterior = torch.softmax(posterior_logits, dim=-1)
        vocabulary_size = posterior.shape[-1]
        posterior, x_t = _align_logits_and_tokens(posterior, x_t, t)
        batch_shape = torch.broadcast_shapes(posterior.shape[:-1], x_t.shape)
        if t.ndim > len(batch_shape) and t.shape[-1] != 1:
            raise ValueError(
                f"t has shape {tuple(t.shape)} with {t.ndim} dimension(s) and non-singleton "
                f"last axis, exceeding the batch rank {len(batch_shape)} of "
                f"posterior_logits {tuple(posterior_logits.shape)} and x_t {tuple(x_t.shape)}."
            )
        t_target_ndim = len(batch_shape) + 1

        # Under torch.compile, F.one_hot handles symbolic/unbacked shapes without
        # data-dependent guards and fuses into a single output buffer under Inductor.
        if _is_compiling():
            return self._one_hot_velocity(
                posterior,
                x_t.long(),
                t,
                vocabulary_size,
                t_target_ndim,
                narrow_to_fp16=narrow_fp16_poly_grad,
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
                    t,
                    vocabulary_size,
                    t_target_ndim,
                    narrow_to_fp16=narrow_fp16_poly_grad,
                ) + (
                    marker.to(dtype=torch.float16) if narrow_fp16_poly_grad else marker
                )
                return out_empty
            if posterior.shape[:-1] != batch_shape:
                posterior = posterior.expand(*batch_shape, vocabulary_size)
            if x_t.shape != batch_shape:
                x_t = x_t.expand(*batch_shape)

        t_aligned = t
        for _ in range(t_target_ndim - t.dim()):
            t_aligned = t_aligned.unsqueeze(-1)
        scale, widened_fp16 = self._jump_rate_scale(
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
        if not (
            posterior.requires_grad
            or scale.requires_grad
            or torch._C._are_functorch_transforms_active()
            or torch.jit.is_tracing()
        ):
            out.scatter_(-1, idx, diag)
            scale_inf = torch.isinf(scale) if not scale.dtype.is_complex else None
            if widened_fp16:
                s_div = torch.where(
                    scale.abs() > 32768.0,
                    torch.full_like(scale, 256.0),
                    torch.ones_like(scale),
                )
                s_a = (scale / s_div).to(dtype=torch.float16)
                s_b = s_div.to(dtype=torch.float16)
                if out.shape == torch.broadcast_shapes(out.shape, s_a.shape):
                    if scale_inf is not None:
                        out_zero = out == 0
                        out_zero.logical_and_(scale_inf)
                        out.mul_(s_a)
                        out.mul_(s_b)
                        out.masked_fill_(out_zero, 0.0)
                    else:
                        out.mul_(s_a)
                        out.mul_(s_b)
                    return out
                res_w = (out * s_a) * s_b
                if scale_inf is not None:
                    _zero_inf_times_zero_inplace(res_w, scale_inf, out)
                return res_w
            if scale.dtype == out.dtype and out.shape == torch.broadcast_shapes(
                out.shape, scale.shape
            ):
                if scale_inf is not None and out.numel() > 0:
                    n_el = out.numel()
                    if n_el * out.element_size() <= _CHUNK_BYTES_THRESHOLD:
                        m = out == 0
                        m.logical_and_(scale_inf)
                        out.mul_(scale)
                        out.masked_fill_(m, 0.0)
                    else:
                        dim = 0
                        for d in range(out.ndim):
                            if out.shape[d] > 1:
                                dim = d
                                break
                        dim_size = out.shape[dim]
                        step = max(1, (dim_size + 7) // 8)
                        s_inf_exp = scale_inf.expand_as(out)
                        s_exp = scale.expand_as(out)
                        for start in range(0, dim_size, step):
                            length = min(step, dim_size - start)
                            o_sl = out.narrow(dim, start, length)
                            s_inf_sl = s_inf_exp.narrow(dim, start, length)
                            s_sl = s_exp.narrow(dim, start, length)
                            m_c = o_sl == 0
                            m_c.logical_and_(s_inf_sl)
                            o_sl.mul_(s_sl)
                            o_sl.masked_fill_(m_c, 0.0)
                    return out
                out.mul_(scale)
                return out
            res_ng = scale * out
            if scale_inf is not None:
                _zero_inf_times_zero_inplace(res_ng, scale_inf, out)
            return res_ng
        delta = out.scatter(-1, idx, diag)
        del out
        has_dual_tangent = (
            torch.autograd.forward_ad.unpack_dual(delta).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(scale).tangent is not None
        )
        use_custom_mul = (
            torch.is_grad_enabled()
            and (delta.requires_grad or scale.requires_grad)
            and not scale.dtype.is_complex
            and not has_dual_tangent
            and not torch._C._are_functorch_transforms_active()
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
                res_a = _ZeroSafeScaleMulFn.apply(s_a, delta)
                return res_a * s_b
            live = (delta * s_a) * s_b
            sing = torch.where(
                torch.isinf(scale) & (delta == 0),
                torch.zeros_like(live),
                (scale.detach() * delta.detach()).to(dtype=torch.float16),
            )
            return torch.where(bad_s, sing, live)
        if use_custom_mul:
            res = _ZeroSafeScaleMulFn.apply(scale, delta)
        elif not scale.dtype.is_complex:
            bad_s = ~torch.isfinite(scale)
            safe_s = torch.where(bad_s, torch.zeros_like(scale), scale)
            live = safe_s * delta
            sing = torch.where(
                torch.isinf(scale) & (delta == 0),
                torch.zeros_like(live),
                scale.detach() * delta.detach(),
            )
            res = torch.where(bad_s, sing, live)
        else:
            res = scale * delta
        return res.to(dtype=torch.float16) if narrow_fp16_poly_grad else res
