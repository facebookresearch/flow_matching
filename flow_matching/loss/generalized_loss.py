# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor
from torch.nn.modules.loss import _Loss

from flow_matching.path import MixtureDiscreteProbPath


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
            ValueError: If ``x_1`` is 0-D, if ``logits`` or ``x_t`` shapes do not
                match ``x_1``, if ``t`` is not 0-D or 1-D with length 1 or
                ``x_1.shape[0]``, or if ``reduction`` is not one of
                ``'none'`` | ``'mean'`` | ``'sum'``.

        Returns:
            Tensor: Generalized KL loss.
        """
        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError(f"{self.reduction} is not a valid value for reduction")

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
        if logits.ndim != x_1.ndim + 1 or logits.shape[:-1] != x_1_shape:
            raise ValueError(
                f"logits shape {tuple(logits.shape)} must match x_1 shape "
                f"{tuple(x_1_shape)} plus vocabulary dimension."
            )
        if t.ndim > 1 or (t.ndim == 1 and t.shape[0] not in (1, x_1_shape[0])):
            raise ValueError(
                f"t must be 0-D or 1-D with length 1 or {x_1_shape[0]}, "
                f"got shape {tuple(t.shape)}."
            )

        x_1_long = x_1.long()
        x_t_long = x_t.long()

        # Extract x_1 log-probability and gather x_t before exp/expm1 to avoid a full
        # (batch, ..., K) probability buffer. On CPU, float16/bfloat16 log_softmax does
        # not accumulate in float32, so compute log_softmax in float32 there and cast back.
        out_dtype = logits.dtype
        use_cpu_fp32_lsm = logits.device.type == "cpu" and out_dtype in (
            torch.float16,
            torch.bfloat16,
        )
        log_p_1t = (
            torch.log_softmax(logits, dim=-1, dtype=torch.float32)
            if use_cpu_fp32_lsm
            else torch.log_softmax(logits, dim=-1)
        )
        log_p_1t_x1 = torch.gather(log_p_1t, dim=-1, index=x_1_long.unsqueeze(-1)).view(
            *x_1_shape
        )
        log_p_1t_xt = torch.gather(log_p_1t, dim=-1, index=x_t_long.unsqueeze(-1)).view(
            *x_1_shape
        )

        scheduler_output = self.path.scheduler(t)

        jump_coefficient = (
            scheduler_output.d_alpha_t / (1 - scheduler_output.alpha_t)
        )[(...,) + (None,) * (x_1.dim() - 1)].expand(
            1 if t.ndim == 0 else t.shape[0], *x_1_shape[1:]
        )
        aligned = x_t_long == x_1_long

        # For aligned tokens (x_t == x_1), exp(log_p) - 1 cancels catastrophically to 0
        # near p = 1 in float16/bfloat16; expm1(log_p) preserves relative accuracy.
        log_jump = torch.where(~aligned, log_p_1t_x1, torch.zeros_like(log_p_1t_x1))
        bracket = torch.where(
            aligned, torch.expm1(log_p_1t_xt), torch.exp(log_p_1t_xt) + log_jump
        )
        if use_cpu_fp32_lsm:
            bracket = bracket.to(dtype=out_dtype)
        # When jump_coefficient == 0 (e.g. Poly(n>1) at t = 0), mask only infinite
        # brackets (e.g. -inf unaligned targets) to avoid 0 * (-inf) = NaN while
        # preserving exact finite d(loss)/dt and propagating NaN logits.
        zero_rate_inf = (jump_coefficient == 0) & torch.isinf(bracket)
        safe_bracket = torch.where(zero_rate_inf, torch.zeros_like(bracket), bracket)
        loss = -jump_coefficient * safe_bracket

        if self.reduction == "mean":
            return torch.mean(loss)
        elif self.reduction == "sum":
            return torch.sum(loss)
        else:
            return loss
