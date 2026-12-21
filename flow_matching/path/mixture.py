# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from torch import Tensor

from flow_matching.path.path import ProbPath

from flow_matching.path.path_sample import DiscretePathSample
from flow_matching.path.scheduler import ConvexScheduler

_compiler_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_HAS_COMPILER_IS_COMPILING = _compiler_is_compiling is not None


def _is_compiling() -> bool:
    if _compiler_is_compiling is not None:
        return bool(_compiler_is_compiling())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


def _torch_major_minor() -> tuple[int, int]:
    parts = torch.__version__.split("+", 1)[0].split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return (0, 0)


# Only call statically_known_true on PyTorch >= 2.7; on 2.5.x the helper exists
# but TorchDynamo skips it under fullgraph=True.
_STATICALLY_KNOWN_TRUE: Optional[Callable[[Any], bool]] = None
if _torch_major_minor() >= (2, 7):
    try:
        import torch.fx.experimental.symbolic_shapes as _sym_shapes

        _STATICALLY_KNOWN_TRUE = getattr(_sym_shapes, "statically_known_true", None)
    except ImportError:
        _STATICALLY_KNOWN_TRUE = None


def _should_align_batch(wide_b: Any, narrow_b: Any, t_b: Any) -> bool:
    """Return True when narrow's leading axis aligns with wide's batch axis 0."""
    if _STATICALLY_KNOWN_TRUE is not None:
        if _STATICALLY_KNOWN_TRUE(narrow_b == wide_b):
            return True
        if _STATICALLY_KNOWN_TRUE(wide_b == 1) and (
            _STATICALLY_KNOWN_TRUE(t_b == 1) or _STATICALLY_KNOWN_TRUE(narrow_b == t_b)
        ):
            return True
    if narrow_b == wide_b:
        return True
    if wide_b == 1 and (t_b == 1 or narrow_b == t_b):
        return True
    return False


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
    """Align mixed-rank posterior logits ``(..., V)`` and token states ``(...)``."""
    p_batch_ndim = posterior.ndim - 1
    if t.ndim == 0 or p_batch_ndim == x_t.ndim or p_batch_ndim == 0 or x_t.ndim == 0:
        return posterior, x_t
    if p_batch_ndim > x_t.ndim:
        if _should_align_batch(posterior.shape[0], x_t.shape[0], t.shape[0]):
            while x_t.ndim < p_batch_ndim:
                x_t = x_t.unsqueeze(1)
    else:
        if _should_align_batch(x_t.shape[0], posterior.shape[0], t.shape[0]):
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
        AssertionError: If ``scheduler`` is not a :class:`ConvexScheduler`.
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

        sigma_t = self.scheduler(t).sigma_t
        sigma_t = sigma_t.reshape(-1, *([1] * (len(sample_shape) - 1)))

        source_indices = torch.rand(size=sample_shape, device=x_1.device) < sigma_t
        x_t = torch.where(condition=source_indices, input=x0, other=x1)

        return DiscretePathSample(x_t=x_t, x_1=x_1, x_0=x_0, t=t)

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
        scheduler_output = self.scheduler(t_aligned)
        return (scheduler_output.d_alpha_t / (1 - scheduler_output.alpha_t)) * (
            posterior - one_hot
        )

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

        Note:
            For batched calls (``t.ndim >= 1``) with mixed-rank ``posterior_logits``
            and ``x_t``, matching leading dimensions (or an explicit singleton batch
            axis ``1`` paired with shared or matching ``t``) are aligned along batch axis 0
            without mixing examples across batch items.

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
        scheduler_output = self.scheduler(t_aligned)
        scale = scheduler_output.d_alpha_t / (1 - scheduler_output.alpha_t)

        # Out-of-place scatter_add subtracts 1 at x_t without materializing an int64 one_hot
        # tensor and remains safe under autograd and torch.vmap.
        idx = x_t.long().unsqueeze(-1)
        minus_one = torch.full_like(x_t, -1.0, dtype=posterior.dtype).unsqueeze(-1)
        return scale * posterior.scatter_add(-1, idx, minus_one)
