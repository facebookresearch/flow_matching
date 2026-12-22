# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from typing import Any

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


class MixtureDiscreteProbPath(ProbPath[DiscretePathSample]):
    r"""The ``MixtureDiscreteProbPath`` class defines a factorized discrete probability path.

    This path remains constant at the source data point :math:`X_0` until a random time, determined by the scheduler, when it flips to the target data point :math:`X_1`.
    The scheduler determines the flip probability using the parameter :math:`\sigma_t`, which is a function of time `t`. Specifically, :math:`\sigma_t` represents the probability of remaining at :math:`X_0`, while :math:`1 - \sigma_t` is the probability of flipping to :math:`X_1`:

    .. math::

        P(X_t = X_0) = \sigma_t \quad \text{and} \quad  P(X_t = X_1) = 1 - \sigma_t,

    where :math:`\sigma_t` is provided by the scheduler.

    Example:

    .. code-block:: python

        >>> x_0 = torch.zeros((1, 3, 3))
        >>> x_1 = torch.ones((1, 3, 3))

        >>> path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
        >>> result = path.sample(x_0, x_1, t=torch.tensor([0.1])).x_t
        >>> result
        tensor([[[0.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0],
                 [0.0, 0.0, 0.0]]])

        >>> result = path.sample(x_0, x_1, t=torch.tensor([0.5])).x_t
        >>> result
        tensor([[[1.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0],
                 [0.0, 1.0, 0.0]]])

        >>> result = path.sample(x_0, x_1, t=torch.tensor([1.0])).x_t
        >>> result
        tensor([[[1.0, 1.0, 1.0],
                 [1.0, 1.0, 1.0],
                 [1.0, 1.0, 1.0]]])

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

        rand_dtype = torch.float64 if t.dtype == torch.float64 else torch.float32
        t_eval = (
            t.to(dtype=rand_dtype) if t.dtype in (torch.float16, torch.bfloat16) else t
        )
        alpha_t = self.scheduler(t_eval).alpha_t.to(dtype=rand_dtype)
        alpha_t = alpha_t.reshape(-1, *([1] * (len(sample_shape) - 1)))

        target_indices = (
            torch.rand(size=sample_shape, device=x_1.device, dtype=rand_dtype) < alpha_t
        )
        x_t = torch.where(condition=target_indices, input=x1, other=x0)

        return DiscretePathSample(x_t=x_t, x_1=x_1, x_0=x_0, t=t)

    def _jump_rate_scale(self, t_aligned: Tensor) -> Tensor:
        scheduler_output = self.scheduler(t_aligned)
        raw_denom = 1 - scheduler_output.alpha_t
        if (
            type(self.scheduler) is PolynomialConvexScheduler
            and t_aligned.dtype.is_floating_point
        ):
            n = float(self.scheduler.n)
            if n != 1.0:
                out_dt = t_aligned.dtype
                work_dt = (
                    torch.float32 if t_aligned.device.type == "mps" else torch.float64
                )
                t_w = t_aligned.to(dtype=work_dt)
                # Use -expm1(n * log(t)) whenever t is near 1 OR 1 - t**n underflows/cancels
                # (e.g. tiny n = 1e-10 at t = 0.4), and mask inactive raw_denom BEFORE division
                # so unselected near-1 rows never leak 0 / 0 = NaN into sibling time gradients.
                use_expm1 = (
                    (t_w > 0.0) & (t_w <= 1.0) & ((t_w > 0.9) | (raw_denom < 0.05))
                )
                safe_base_denom = torch.where(
                    use_expm1, torch.ones_like(raw_denom), raw_denom
                )
                base_scale = scheduler_output.d_alpha_t / safe_base_denom
                safe_t_w = torch.where(use_expm1, t_w, torch.ones_like(t_w))
                log_t = torch.where(
                    t_w > 0.5,
                    torch.log1p(
                        torch.where(
                            use_expm1 & (t_w > 0.5), t_w - 1.0, torch.zeros_like(t_w)
                        )
                    ),
                    torch.log(safe_t_w),
                )
                expm1_val = -torch.expm1(n * log_t)
                expm1_pos0 = torch.where(
                    t_w == 1.0,
                    torch.zeros_like(expm1_val) + (expm1_val - expm1_val.detach()),
                    expm1_val,
                )
                d_alpha_w = n * torch.pow(safe_t_w, n - 1.0)
                safe_denom = torch.where(
                    use_expm1, expm1_pos0, torch.ones_like(expm1_pos0)
                )
                near_scale = (d_alpha_w / safe_denom).to(dtype=out_dt)
                return torch.where(use_expm1, near_scale, base_scale)
        return scheduler_output.d_alpha_t / raw_denom

    def _one_hot_velocity(
        self,
        posterior: Tensor,
        x_t_long: Tensor,
        t: Tensor,
        vocabulary_size: int,
        target_ndim: int,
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
        scale = self._jump_rate_scale(t_aligned)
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
        return scale * delta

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
            ValueError: If operand shapes are ambiguous or ``t.ndim`` exceeds the batch rank.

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

        posterior = torch.softmax(posterior_logits, dim=-1)
        vocabulary_size = posterior.shape[-1]
        posterior, x_t = _align_logits_and_tokens(posterior, x_t, t)
        batch_shape = torch.broadcast_shapes(posterior.shape[:-1], x_t.shape)
        if t.ndim > len(batch_shape):
            raise ValueError(
                f"t has {t.ndim} dimension(s), exceeding the batch rank "
                f"{len(batch_shape)} of posterior_logits {tuple(posterior_logits.shape)} "
                f"and x_t {tuple(x_t.shape)}."
            )
        t_target_ndim = len(batch_shape) + 1

        # Under torch.compile, F.one_hot handles symbolic/unbacked shapes without
        # data-dependent guards and fuses into a single output buffer under Inductor.
        if _is_compiling():
            return self._one_hot_velocity(
                posterior, x_t.long(), t, vocabulary_size, t_target_ndim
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
                return (
                    self._one_hot_velocity(
                        posterior, x_t_long, t, vocabulary_size, t_target_ndim
                    )
                    + marker
                )
            if posterior.shape[:-1] != batch_shape:
                posterior = posterior.expand(*batch_shape, vocabulary_size)
            if x_t.shape != batch_shape:
                x_t = x_t.expand(*batch_shape)

        t_aligned = t
        for _ in range(t_target_ndim - t.dim()):
            t_aligned = t_aligned.unsqueeze(-1)
        scale = self._jump_rate_scale(t_aligned)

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
        ):
            out.scatter_(-1, idx, diag)
            if scale.dtype == out.dtype and out.shape == torch.broadcast_shapes(
                out.shape, scale.shape
            ):
                out.mul_(scale)
                return out
            return scale * out
        delta = out.scatter(-1, idx, diag)
        del out
        return scale * delta
