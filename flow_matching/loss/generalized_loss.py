# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.utils import unsqueeze_to_match

_VALID_REDUCTIONS = ("mean", "sum", "none")

_FLOAT_DTYPE_RANK = {
    torch.float16: 0,
    torch.bfloat16: 0,
    torch.float32: 1,
    torch.float64: 2,
}


def _promoted_float_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    """Promote two floating dtypes without calling ``torch.promote_types`` (Dynamo-safe)."""
    if a == b:
        return a
    if {a, b} == {torch.float16, torch.bfloat16}:
        return torch.float32
    return a if _FLOAT_DTYPE_RANK.get(a, -1) >= _FLOAT_DTYPE_RANK.get(b, -1) else b


def _jump_rate_parts(
    path: MixtureDiscreteProbPath, t: Tensor, acc_dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """Return ``(d_kappa_t, one_minus_kappa_t)`` for the generalized KL jump rate.

    For ``PolynomialConvexScheduler`` with ``kappa_t = t**n``, evaluates
    ``1 - t**n`` accurately near ``t = 1`` via ``-expm1(n * log(t))`` (and
    ``1 - t`` directly for ``n == 1``) in ``float64`` on devices that support it
    (avoiding host copies on MPS) so interior times near ``t = 1`` and tiny
    exponents do not prematurely underflow ``1 - t**n`` to zero.
    """
    sched = path.scheduler
    if type(sched) is PolynomialConvexScheduler:
        n = float(sched.n)
        work_dtype = torch.float32 if t.device.type == "mps" else torch.float64
        t_w = t.to(dtype=work_dtype)
        if n == 1.0:
            one_minus_k = 1.0 - t_w
            d_kappa = torch.ones_like(t_w)
            return d_kappa.to(dtype=acc_dtype), one_minus_k.to(dtype=acc_dtype)
        t_pos = t_w > 0.0
        safe_t = torch.where(t_pos, t_w, torch.ones_like(t_w))
        log_k = n * torch.log(safe_t)
        # Switch on power size (t**n >= exp(-0.7) ~= 0.5) so both near-one t
        # and very small n (where t**n ~= 1 even at t = 0.25) use -expm1(log_k)
        # while small t**n uses 1 - t**n directly.
        near_one = t_pos & (log_k >= -0.7)
        safe_expm1_arg = torch.where(near_one, log_k, torch.zeros_like(log_k))
        safe_pow_base = torch.where(near_one, torch.zeros_like(t_w), t_w)
        one_minus_k = torch.where(
            near_one,
            -torch.expm1(safe_expm1_arg),
            1.0 - torch.pow(safe_pow_base, n),
        )
        d_kappa = sched(t_w).d_alpha_t
        return d_kappa.to(dtype=acc_dtype), one_minus_k.to(dtype=acc_dtype)

    scheduler_output = sched(t.to(dtype=acc_dtype))
    d_kappa = scheduler_output.d_alpha_t.to(dtype=acc_dtype)
    one_minus_k = (1.0 - scheduler_output.alpha_t).to(dtype=acc_dtype)
    return d_kappa, one_minus_k


class MixturePathGeneralizedKL(_Loss):
    r"""A generalized KL loss for discrete flow matching.

    Given a :class:`~flow_matching.path.MixtureDiscreteProbPath`, evaluates

    .. math::
        \ell_i(x_1, x_t, t) = -\frac{\dot{\kappa}_t}{1 - \kappa_t}
        \left[
            p_{1|t}(x_t^i \mid x_t) - \delta_{x_1^i}(x_t^i)
            + (1 - \delta_{x_1^i}(x_t^i)) \log p_{1|t}(x_1^i \mid x_t)
        \right].

    The aligned-token term :math:`p_{1|t}(x_t^i \mid x_t) - 1` is computed via
    ``torch.expm1(log_p_1t_xt)`` near :math:`p_{1|t} \to 1` (``log_p_1t_xt > -0.5``)
    and ``p_1t_xt - 1`` otherwise, avoiding both catastrophic cancellation near
    :math:`p_{1|t} \to 1` (in particular for ``bfloat16`` and ``float16`` logits)
    and ``expm1`` backward underflow near :math:`p_{1|t} \to 0` while keeping a
    single ``log_softmax`` pass over the vocabulary.

    Args:
        path (MixtureDiscreteProbPath): Probability path (x-prediction training).
        reduction (str, optional): Reduction to apply to the output: ``'none'`` |
            ``'mean'`` | ``'sum'``. Defaults to ``'mean'``.
    """

    def __init__(self, path: MixtureDiscreteProbPath, reduction: str = "mean") -> None:
        super().__init__(None, None, reduction)
        self.path = path

    def forward(self, logits: Tensor, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Evaluates the generalized KL loss.

        Args:
            logits (Tensor): Posterior prediction logits of shape ``(batch, ..., vocab_size)``.
            x_1 (Tensor): Target discrete data point of shape ``(batch, ...)``.
            x_t (Tensor): Noisy discrete data point at time ``t`` of shape ``(batch, ...)``.
            t (Tensor): Times in :math:`[0, 1]` of shape ``(batch,)``.

        Returns:
            Tensor: Generalized KL loss (scalar for ``'mean'`` / ``'sum'``, or
            per-coordinate tensor matching ``x_1.shape`` for ``'none'``).

        Raises:
            TypeError: If ``logits`` is not a floating-point tensor, or if ``x_1`` or
                ``x_t`` is boolean or non-integer.
            ValueError: If ``reduction`` is invalid, ``logits`` has fewer than 2
                dimensions or an empty vocabulary, ``x_1`` / ``x_t`` shapes do not
                match ``logits.shape[:-1]``, or ``t`` does not have shape ``(batch,)``.
        """
        if self.reduction not in _VALID_REDUCTIONS:
            raise ValueError(
                f"Invalid reduction '{self.reduction}'; expected one of {_VALID_REDUCTIONS}."
            )
        if not logits.dtype.is_floating_point:
            raise TypeError(
                f"logits must be a floating-point tensor, got dtype {logits.dtype}."
            )
        if logits.ndim < 2:
            raise ValueError(
                f"logits must have at least 2 dimensions (batch, ..., vocab), got shape {tuple(logits.shape)}."
            )
        if logits.shape[-1] == 0:
            raise ValueError(
                f"logits vocabulary dimension must be non-empty, got shape {tuple(logits.shape)}."
            )
        for name, tok in (("x_1", x_1), ("x_t", x_t)):
            if (
                tok.dtype == torch.bool
                or tok.dtype.is_floating_point
                or tok.dtype.is_complex
            ):
                raise TypeError(
                    f"{name} must be a non-bool integer tensor, got dtype {tok.dtype}."
                )
        expected_shape = logits.shape[:-1]
        if x_1.shape != expected_shape or x_t.shape != expected_shape:
            raise ValueError(
                f"x_1 shape {tuple(x_1.shape)} and x_t shape {tuple(x_t.shape)} must match "
                f"logits.shape[:-1] {tuple(expected_shape)}."
            )
        if not (t.ndim == 0 or (t.ndim == 1 and t.shape[0] in (1, logits.shape[0]))):
            raise ValueError(
                f"t must have shape ({logits.shape[0]},), (1,), or (), got shape {tuple(t.shape)}."
            )

        t_dtype = t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
        out_dtype = _promoted_float_dtype(logits.dtype, t_dtype)
        acc_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )

        # Single full-vocabulary pass: CUDA log_softmax already accumulates
        # fp16/bf16 reductions in fp32 internally, so keep logits.dtype on CUDA
        # to match peak HBM and throughput; on CPU promote fp16/bf16 to float32
        # so near-one log_p_xt values are not prematurely rounded to 0.
        if logits.device.type == "cpu" and logits.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            log_p_1t = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        else:
            log_p_1t = F.log_softmax(logits, dim=-1)

        x_1_idx = x_1.to(dtype=torch.long).unsqueeze(-1)
        x_t_idx = x_t.to(dtype=torch.long).unsqueeze(-1)
        log_p_1t_x1 = (
            torch.gather(log_p_1t, dim=-1, index=x_1_idx)
            .squeeze(-1)
            .to(dtype=acc_dtype)
        )
        log_p_1t_xt = (
            torch.gather(log_p_1t, dim=-1, index=x_t_idx)
            .squeeze(-1)
            .to(dtype=acc_dtype)
        )

        # Single exp call over (batch, ...); compute p_xt - 1 via expm1 near
        # p_xt -> 1 and p_xt - 1 otherwise (avoids both cancellation near 1 and
        # expm1 backward underflow near 0).
        p_1t_xt = torch.exp(log_p_1t_xt)
        near_one_p = log_p_1t_xt > -0.5
        safe_hi = torch.where(near_one_p, log_p_1t_xt, torch.zeros_like(log_p_1t_xt))
        p_xt_minus_one = torch.where(near_one_p, torch.expm1(safe_hi), p_1t_xt - 1.0)

        aligned = x_t_idx.squeeze(-1) == x_1_idx.squeeze(-1)
        # Zero out log_p_1t_x1 on aligned positions before arithmetic to avoid 0 * (-inf).
        unaligned_log_p_x1 = torch.where(
            aligned, torch.zeros_like(log_p_1t_x1), log_p_1t_x1
        )
        bracket = torch.where(aligned, p_xt_minus_one, p_1t_xt + unaligned_log_p_x1)

        d_kappa, one_minus_k = _jump_rate_parts(self.path, t, acc_dtype)
        d_kappa_exp = unsqueeze_to_match(d_kappa, bracket)
        denom_exp = unsqueeze_to_match(one_minus_k, bracket)

        # Mask exact 0 / 0 (t = 1 aligned point mass) and 0 * (-inf) (zero jump
        # rate with -inf target logit) before arithmetic so values and gradients
        # stay finite.
        zero_over_zero = (denom_exp == 0) & (bracket == 0)
        zero_rate_nonfin = (d_kappa_exp == 0) & (denom_exp != 0) & torch.isinf(bracket)
        zero_out = zero_over_zero | zero_rate_nonfin
        safe_denom = torch.where(zero_over_zero, torch.ones_like(denom_exp), denom_exp)
        safe_bracket = torch.where(zero_out, torch.zeros_like(bracket), bracket)
        coeff = -d_kappa_exp / safe_denom
        loss = (coeff * safe_bracket).to(dtype=out_dtype)

        if self.reduction == "mean":
            return torch.mean(loss)
        if self.reduction == "sum":
            return torch.sum(loss)
        return loss
