# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from typing import Any, Optional

import torch
from torch import Tensor
from torch.nn.modules.loss import _Loss

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)


def _is_compiling() -> bool:
    if _TORCH_IS_COMPILING is not None:
        return bool(_TORCH_IS_COMPILING())
    return "torch._dynamo" in sys.modules and bool(torch._dynamo.is_compiling())


def _promoted_float_dtype(d1: torch.dtype, d2: torch.dtype) -> torch.dtype:
    """Promote two dtypes without calling torch.promote_types (PyTorch 2.1 Dynamo-safe)."""
    if d1 == d2 and d1.is_floating_point:
        return d1
    if d1 == torch.float64 or d2 == torch.float64:
        return torch.float64
    if d1 == torch.float32 or d2 == torch.float32:
        return torch.float32
    if d1.is_floating_point and d2.is_floating_point:
        return torch.float32
    return (
        d1
        if d1.is_floating_point
        else (d2 if d2.is_floating_point else torch.get_default_dtype())
    )


def _kl_bracket_pure(
    logits: Tensor,
    x_1_long: Tensor,
    x_t_long: Tensor,
    acc_dtype: torch.dtype,
) -> Tensor:
    """Pure-PyTorch centered KL bracket for torch.compile and functorch transforms."""
    x_1_idx = x_1_long.unsqueeze(-1)
    x_t_idx = x_t_long.unsqueeze(-1)
    aligned = x_t_long == x_1_long

    # Gather first so out-of-bounds indices raise standard gather bounds errors.
    _ = torch.gather(logits, dim=-1, index=x_1_idx)
    _ = torch.gather(logits, dim=-1, index=x_t_idx)

    logits_acc = logits.to(dtype=acc_dtype)
    z_max, argmax = logits_acc.max(dim=-1, keepdim=True)
    all_neginf = torch.isinf(z_max)
    safe_z_max = torch.where(all_neginf, torch.zeros_like(z_max), z_max)
    shifted = logits_acc - safe_z_max
    argmax_s = argmax.squeeze(-1)

    other = shifted.scatter(-1, argmax, float("-inf"))
    other_all_inf = torch.isneginf(other).all(dim=-1, keepdim=True)
    safe_other = torch.where(other_all_inf, torch.zeros_like(other), other)
    lso = torch.where(
        other_all_inf.squeeze(-1),
        torch.full(
            x_1_long.shape, float("-inf"), dtype=acc_dtype, device=logits.device
        ),
        torch.logsumexp(safe_other, dim=-1),
    )

    rest = other.scatter(-1, x_t_idx, float("-inf"))
    rest_all_inf = torch.isneginf(rest).all(dim=-1, keepdim=True)
    safe_rest = torch.where(rest_all_inf, torch.zeros_like(rest), rest)
    lsr = torch.where(
        rest_all_inf.squeeze(-1),
        torch.full(
            x_1_long.shape, float("-inf"), dtype=acc_dtype, device=logits.device
        ),
        torch.logsumexp(safe_rest, dim=-1),
    )

    an_s = all_neginf.squeeze(-1)
    lso = torch.where(an_s, torch.full_like(lso, float("nan")), lso)
    lsr = torch.where(an_s, torch.full_like(lsr, float("nan")), lsr)

    dz_x1 = torch.gather(shifted, dim=-1, index=x_1_idx).squeeze(-1)
    dz_xt = torch.gather(shifted, dim=-1, index=x_t_idx).squeeze(-1)
    log1p_s = torch.nn.functional.softplus(lso)
    x1_is_max = x_1_long == argmax_s
    xt_is_max = x_t_long == argmax_s

    log_p_x1 = torch.where(x1_is_max, -log1p_s, dz_x1 - log1p_s)
    log_p_xt = torch.where(xt_is_max, -log1p_s, dz_xt - log1p_s)
    p_xt = torch.exp(log_p_xt)

    use_dom_a = xt_is_max & (lso <= 0.5)
    safe_lso_d = torch.where(use_dom_a, lso, torch.zeros_like(lso))
    near_one = (~use_dom_a) & (log_p_xt > -0.5)
    safe_lp = torch.where(near_one, log_p_xt, torch.zeros_like(log_p_xt))
    aligned_bracket = torch.where(
        use_dom_a,
        -torch.sigmoid(safe_lso_d),
        torch.where(near_one, torch.expm1(safe_lp), p_xt - 1.0),
    )

    lso_thresh = -9.5 if acc_dtype == torch.float64 else -4.0
    use_dom_u = (~aligned) & x1_is_max & (lso < lso_thresh)
    safe_lso_u = torch.where(use_dom_u, lso, torch.full_like(lso, -10.0))
    s_other = torch.exp(safe_lso_u)
    lsr_inf = torch.isneginf(lsr)
    safe_lsr_u = torch.where(use_dom_u & (~lsr_inf), lsr, torch.full_like(lsr, -10.0))
    s_rest = torch.where(lsr_inf, torch.zeros_like(lsr), torch.exp(safe_lsr_u))
    tail = -(s_other * s_other) * (
        0.5 - s_other * ((2.0 / 3.0) - s_other * (0.75 - 0.8 * s_other))
    )
    dom_unaligned = -s_rest / (1.0 + s_other) + tail
    log_jump = torch.where(~aligned, log_p_x1, torch.zeros_like(log_p_x1))
    unaligned_bracket = torch.where(use_dom_u, dom_unaligned, p_xt + log_jump)
    bracket = torch.where(aligned, aligned_bracket, unaligned_bracket)
    # Propagate NaN to both value and every logit gradient on +inf / all-(-inf) rows.
    nan_scale = torch.where(
        an_s, torch.full_like(bracket, float("nan")), torch.zeros_like(bracket)
    )
    return torch.where(an_s, logits_acc.sum(dim=-1) * nan_scale, bracket)


class _GeneralizedKLBracketFn(torch.autograd.Function):
    """Zero-sync, bounded-memory eager generalized KL bracket with exact dominant tails."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: Tensor,
        x_1_long: Tensor,
        x_t_long: Tensor,
        acc_dtype: torch.dtype,
    ) -> Tensor:
        x_1_shape = x_1_long.shape
        x_1_idx = x_1_long.unsqueeze(-1)
        x_t_idx = x_t_long.unsqueeze(-1)
        aligned = x_t_long == x_1_long
        use_acc = logits.dtype != acc_dtype

        # Pass 1: fused log_softmax (1x buffer, 0 syncs, offset-invariant).
        # Free log_p_1t immediately after gathering so Pass 2 reuses the block.
        log_p_1t = (
            torch.log_softmax(logits, dim=-1, dtype=acc_dtype)
            if use_acc
            else torch.log_softmax(logits, dim=-1)
        )
        log_p_x1 = (
            torch.gather(log_p_1t, dim=-1, index=x_1_idx)
            .view(*x_1_shape)
            .to(dtype=acc_dtype)
        )
        log_p_xt = (
            torch.gather(log_p_1t, dim=-1, index=x_t_idx)
            .view(*x_1_shape)
            .to(dtype=acc_dtype)
        )
        del log_p_1t

        # Pass 2: fused softmax (reuses freed block -> ~1x peak memory, 0 syncs).
        # Compute exact complement masses s_other = sum_{j != argmax} p_j and
        # s_rest = sum_{j != argmax, x_t} p_j via in-place scatter_ + sum.
        p = (
            torch.softmax(logits, dim=-1, dtype=acc_dtype)
            if use_acc
            else torch.softmax(logits, dim=-1)
        )
        argmax_idx = p.argmax(dim=-1, keepdim=True)
        argmax = argmax_idx.squeeze(-1)
        p_xt_sm = (
            torch.gather(p, dim=-1, index=x_t_idx).view(*x_1_shape).to(dtype=acc_dtype)
        )
        x1_is_max = x_1_long == argmax
        xt_is_max = x_t_long == argmax
        # Scatter both argmax and x_t to 0 before ONE full-vocab sum for s_rest,
        # then recover s_other = s_rest + p_xt_sm when x_t != argmax (both >= 0,
        # so zero cancellation and one fewer full-vocab reduction pass).
        p.scatter_(-1, argmax_idx, 0.0)
        p.scatter_(-1, x_t_idx, 0.0)
        s_rest = p.sum(dim=-1, dtype=acc_dtype)
        s_other = torch.where(xt_is_max, s_rest, s_rest + p_xt_sm)
        del p

        invalid_row = torch.isnan(log_p_xt) | torch.isnan(log_p_x1)
        s_other = torch.where(
            invalid_row, torch.full_like(s_other, float("nan")), s_other
        )
        s_rest = torch.where(invalid_row, torch.full_like(s_rest, float("nan")), s_rest)

        # Single torch.exp call on the gathered shape avoids any full-vocab exp buffer.
        p_xt = torch.exp(log_p_xt)

        use_dom_a = xt_is_max & (s_other <= 0.5)
        near_one = (~use_dom_a) & (log_p_xt > -0.5)
        safe_lp = torch.where(near_one, log_p_xt, torch.zeros_like(log_p_xt))
        aligned_bracket = torch.where(
            use_dom_a,
            -s_other,
            torch.where(near_one, torch.expm1(safe_lp), p_xt - 1.0),
        )

        use_dom_u = (~aligned) & x1_is_max & (s_other <= 0.5)
        tiny_thresh = 1e-4 if acc_dtype == torch.float64 else 1e-2
        tiny_s = use_dom_u & (s_other < tiny_thresh)
        ss = torch.where(tiny_s, s_other, torch.zeros_like(s_other))
        dom_tail_tiny = -(ss * ss) * (0.5 + ss * ((1.0 / 3.0) + ss * (0.25 + 0.2 * ss)))
        safe_s_log = torch.where(
            use_dom_u & (~tiny_s), s_other, torch.zeros_like(s_other)
        )
        dom_tail = torch.where(
            tiny_s, dom_tail_tiny, safe_s_log + torch.log1p(-safe_s_log)
        )
        dom_unaligned = -s_rest + dom_tail

        log_jump = torch.where(~aligned, log_p_x1, torch.zeros_like(log_p_x1))
        unaligned_bracket = torch.where(use_dom_u, dom_unaligned, p_xt + log_jump)
        bracket = torch.where(aligned, aligned_bracket, unaligned_bracket)

        ctx.save_for_backward(
            logits, x_1_long, x_t_long, p_xt_sm, s_other, s_rest, argmax
        )
        ctx.acc_dtype = acc_dtype
        return bracket

    @staticmethod
    def backward(
        ctx: Any, grad_bracket: Tensor
    ) -> tuple[Optional[Tensor], None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        logits, x_1_long, x_t_long, p_xt, s_other, s_rest, argmax = ctx.saved_tensors
        acc_dtype = ctx.acc_dtype
        g = grad_bracket.to(dtype=acc_dtype)
        aligned = x_t_long == x_1_long
        x_1_idx = x_1_long.unsqueeze(-1)
        x_t_idx = x_t_long.unsqueeze(-1)
        xt_is_max = x_t_long == argmax
        x1_is_max = x_1_long == argmax

        # Recompute fused softmax in backward (0 forward-retained full-vocab buffers).
        use_acc = logits.dtype != acc_dtype
        p = (
            torch.softmax(logits, dim=-1, dtype=acc_dtype)
            if use_acc
            else torch.softmax(logits, dim=-1)
        )
        higher_order = torch.is_grad_enabled()
        use_dom_xt = xt_is_max & (s_other <= 0.5)
        use_dom_x1 = x1_is_max & (s_other <= 0.5)
        if higher_order:
            # Recompute from live differentiable p when create_graph=True.
            argmax_idx = argmax.unsqueeze(-1)
            p_xt_live = torch.gather(p, dim=-1, index=x_t_idx).squeeze(-1)
            p_other_live = p.scatter(-1, argmax_idx, 0.0)
            s_other_live = p_other_live.sum(dim=-1, dtype=acc_dtype)
            s_rest_live = p_other_live.scatter(-1, x_t_idx, 0.0).sum(
                dim=-1, dtype=acc_dtype
            )
        else:
            p_xt_live = p_xt
            s_other_live = s_other
            s_rest_live = s_rest

        scale = torch.where(aligned, -p_xt_live, -(1.0 + p_xt_live))
        p_x1 = torch.gather(p, dim=-1, index=x_1_idx).squeeze(-1)

        one_minus_pxt = torch.where(use_dom_xt, s_other_live, 1.0 - p_xt_live)
        diag_aligned = g * (p_xt_live * one_minus_pxt)
        diag_u_x1 = g * torch.where(
            use_dom_x1,
            s_rest_live + p_xt_live * s_other_live,
            1.0 - (1.0 + p_xt_live) * p_x1,
        )
        diag_u_xt = g * (-(p_xt_live * p_xt_live))

        invalid = torch.isnan(s_other)
        diag_x1 = torch.where(aligned, diag_aligned, diag_u_x1)
        diag_x1 = torch.where(invalid, torch.full_like(diag_x1, float("nan")), diag_x1)

        if (
            higher_order
            or torch._C._are_functorch_transforms_active()
            or torch._C._dispatch_keys(grad_bracket).has("Batched")
        ):
            grad_z = p * (g * scale).unsqueeze(-1)
            grad_z = grad_z.scatter(-1, x_1_idx, diag_x1.unsqueeze(-1))
            cur_at_xt = torch.gather(grad_z, dim=-1, index=x_t_idx).squeeze(-1)
            new_at_xt = torch.where(aligned, cur_at_xt, diag_u_xt)
            new_at_xt = torch.where(
                invalid, torch.full_like(new_at_xt, float("nan")), new_at_xt
            )
            grad_z = grad_z.scatter(-1, x_t_idx, new_at_xt.unsqueeze(-1))
        else:
            p.mul_((g * scale).unsqueeze(-1))
            p.scatter_(-1, x_1_idx, diag_x1.unsqueeze(-1))
            cur_at_xt = torch.gather(p, dim=-1, index=x_t_idx).squeeze(-1)
            new_at_xt = torch.where(aligned, cur_at_xt, diag_u_xt)
            new_at_xt = torch.where(
                invalid, torch.full_like(new_at_xt, float("nan")), new_at_xt
            )
            p.scatter_(-1, x_t_idx, new_at_xt.unsqueeze(-1))
            grad_z = p

        return grad_z.to(dtype=logits.dtype), None, None, None


class MixturePathGeneralizedKL(_Loss):
    r"""A generalized KL loss for discrete flow matching.
    A class that measures the generalized KL of a discrete flow model :math:`p_{1|t}` w.r.t. a probability path given by ``path``. Note: this class is assuming that the model is trained on the same path.

    For a model trained on a space :math:`\mathcal{S} = \mathcal{T}^d`, :math:`\mathcal{T} = [K] = \set{1,2,\ldots,K}`, the loss is given by

    .. math::
            \ell_i(x_1, x_t, t) = -\frac{\dot{\kappa}_t}{1-\kappa_t} \biggr[  p_{1|t}(x_t^i|x_t) -\delta_{x^i_1}(x_t^i) + (1-\delta_{x^i_1}(x_t^i))\left(\log p_{1|t}(x_1^i|x_t)\right)\biggr],

    where :math:`\kappa_t` is the scheduler associated with ``path``.

    Args:
        path (MixtureDiscreteProbPath): Probability path (x-prediction training).
        reduction (str, optional): Specify the reduction to apply to the output ``'none'`` | ``'mean'`` | ``'sum'``. ``'none'``: no reduction is applied to the output, ``'mean'``: the output is reduced by mean over sequence elements, ``'sum'``: the output is reduced by sum over sequence elements. Defaults to 'mean'.
    """

    def __init__(self, path: MixtureDiscreteProbPath, reduction: str = "mean") -> None:
        super().__init__(None, None, reduction)
        self.path = path

    def _jump_rate_parts(
        self, t: Tensor, acc_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Return (d_kappa, 1 - kappa) in acc_dtype with stable PolynomialConvex complement."""
        scheduler = self.path.scheduler
        scheduler_output = scheduler(t)
        k_t = scheduler_output.alpha_t
        d_k_t = scheduler_output.d_alpha_t
        # For exact built-in PolynomialConvexScheduler, alpha_t = t^n can round to
        # 1.0 at interior times near 1 (e.g. n = 0.25, t = nextafter(1, 0)).
        # Evaluate 1 - t^n via -expm1(n * log(t)) in float64 (off MPS).
        if (
            type(scheduler) is PolynomialConvexScheduler
            and t.dtype != torch.bool
            and not t.dtype.is_complex
        ):
            calc_device = torch.device("cpu") if t.device.type == "mps" else t.device
            t_f64 = t.to(device=calc_device, dtype=torch.float64)
            n = float(scheduler.n)
            if n == 1.0:
                one_minus_kt = 1.0 - t_f64
                d_k_t_f64 = torch.ones_like(t_f64)
            else:
                in_unit = (t_f64 > 0.0) & (t_f64 < 1.0)
                safe_in = torch.where(in_unit, t_f64, torch.ones_like(t_f64))
                log_k = n * torch.log(safe_in)
                # Switch on the power size k_t = t^n >= ~0.5 (not on t itself) so
                # tiny exponents (e.g. n = 1e-8 at t = 0.25, where t^n ~ 1) still
                # use -expm1 while small powers (where expm1(log_k) rounds to -1)
                # use direct 1 - t^n in float64 to preserve time derivatives near 0.
                near_one = in_unit & (log_k >= -0.7)
                safe_expm1_arg = torch.where(near_one, log_k, torch.zeros_like(log_k))
                safe_pow_base = torch.where(
                    in_unit & (~near_one), t_f64, torch.ones_like(t_f64)
                )
                one_minus_kt = torch.where(
                    near_one,
                    -torch.expm1(safe_expm1_arg),
                    torch.where(
                        in_unit,
                        1.0 - torch.pow(safe_pow_base, n),
                        1.0 - k_t.to(device=calc_device, dtype=torch.float64),
                    ),
                )
                d_k_t_f64 = torch.where(
                    in_unit,
                    n * torch.pow(safe_in, n - 1.0),
                    d_k_t.to(device=calc_device, dtype=torch.float64),
                )
            return (
                d_k_t_f64.to(device=k_t.device, dtype=acc_dtype),
                one_minus_kt.to(device=k_t.device, dtype=acc_dtype),
            )
        k_acc = k_t.to(dtype=acc_dtype)
        d_k_acc = d_k_t.to(dtype=acc_dtype)
        return d_k_acc, 1.0 - k_acc

    def forward(self, logits: Tensor, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Evaluates the generalized KL loss.

        Args:
            logits (Tensor): posterior model output (i.e., softmax(``logits``) :math:`=p_{1|t}(x|x_t)`), shape (batch, d, K).
            x_1 (Tensor): target data point :math:`x_1 \sim q`, shape (batch, d).
            x_t (Tensor): conditional sample at :math:`x_t \sim p_t(\cdot|x_1)`, shape (batch, d).
            t (Tensor): times in :math:`[0,1]`, shape ``(batch,)`` or shared
                ``()`` / ``(1,)``.

        Raises:
            TypeError: If ``x_1`` or ``x_t`` is not an integer tensor.
            RuntimeError: If ``logits`` is not a floating-point tensor.
            ValueError: If ``x_1`` is 0-D, if ``logits`` or ``x_t`` shapes do not
                match ``x_1`` or vocabulary size is 0, if ``t`` is not 0-D or 1-D
                with length 1 or ``x_1.shape[0]``, or if ``reduction`` is not one
                of ``'none'`` | ``'mean'`` | ``'sum'``.

        Returns:
            Tensor: Generalized KL loss.
        """
        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError(f"{self.reduction} is not a valid value for reduction")

        if not logits.dtype.is_floating_point:
            raise RuntimeError(
                f"logits must be a floating-point tensor, got dtype {logits.dtype}."
            )

        for name, tokens in (("x_1", x_1), ("x_t", x_t)):
            if (
                tokens.dtype == torch.bool
                or tokens.dtype.is_floating_point
                or tokens.dtype.is_complex
            ):
                raise TypeError(
                    f"{name} must be an integer tensor of token indices, got dtype {tokens.dtype}."
                )

        x_1_shape = x_1.shape
        if x_1.ndim < 1:
            raise ValueError(
                f"x_1 must have at least 1 dimension, got shape {tuple(x_1_shape)}."
            )
        if x_t.shape != x_1_shape:
            raise ValueError(
                f"x_t shape {tuple(x_t.shape)} must match x_1 shape {tuple(x_1_shape)}."
            )
        if (
            logits.ndim != x_1.ndim + 1
            or logits.shape[:-1] != x_1_shape
            or logits.shape[-1] < 1
        ):
            raise ValueError(
                f"logits shape {tuple(logits.shape)} must match x_1 shape "
                f"{tuple(x_1_shape)} plus a non-empty vocabulary dimension."
            )
        if t.ndim > 1 or (t.ndim == 1 and t.shape[0] not in (1, x_1_shape[0])):
            raise ValueError(
                f"t must be 0-D or 1-D with length 1 or {x_1_shape[0]}, "
                f"got shape {tuple(t.shape)}."
            )

        x_1_long = x_1.long()
        x_t_long = x_t.long()
        out_dtype = _promoted_float_dtype(logits.dtype, t.dtype)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

        if (
            _is_compiling()
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad.unpack_dual(logits).tangent is not None
        ):
            bracket = _kl_bracket_pure(logits, x_1_long, x_t_long, acc_dtype)
        else:
            bracket = _GeneralizedKLBracketFn.apply(
                logits, x_1_long, x_t_long, acc_dtype
            )

        d_k_acc, one_minus_k_acc = self._jump_rate_parts(t, acc_dtype)
        expand_shape = (1 if t.ndim == 0 else t.shape[0], *x_1_shape[1:])
        d_k_exp = d_k_acc[(...,) + (None,) * (x_1.dim() - 1)].expand(*expand_shape)
        denom_exp = one_minus_k_acc[(...,) + (None,) * (x_1.dim() - 1)].expand(
            *expand_shape
        )

        # Mask zero denominator BEFORE division so exact point-mass matches at t = 1.0
        # give 0.0 loss AND 0.0 t-gradient (not NaN from 0 * (+inf) backward), while
        # masking zero-rate infinite brackets (e.g. Poly(2) at t = 0 with -inf target)
        # without altering finite d(loss)/dt or NaN propagation.
        zero_denom = denom_exp == 0
        exact_zero_bracket = bracket == 0
        safe_denom = torch.where(zero_denom, torch.ones_like(denom_exp), denom_exp)
        jc_fin = d_k_exp / safe_denom
        jc_zero_denom = torch.where(
            exact_zero_bracket,
            torch.zeros_like(jc_fin),
            torch.where(
                d_k_exp == 0,
                torch.full_like(jc_fin, float("nan")),
                torch.copysign(torch.full_like(jc_fin, float("inf")), d_k_exp),
            ),
        )
        jump_coefficient = torch.where(zero_denom, jc_zero_denom, jc_fin)

        zero_rate_inf = (jump_coefficient == 0) & torch.isinf(bracket)
        safe_bracket = torch.where(zero_rate_inf, torch.zeros_like(bracket), bracket)
        # Keep multiplication in acc_dtype before casting to out_dtype so mixed
        # precision (e.g. fp16 logits + fp32 t) never overflows intermediate scaling.
        loss = (-jump_coefficient * safe_bracket).to(dtype=out_dtype)

        if self.reduction == "mean":
            return torch.mean(loss)
        elif self.reduction == "sum":
            return torch.sum(loss)
        else:
            return loss
