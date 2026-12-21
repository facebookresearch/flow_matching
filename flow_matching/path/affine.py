# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.


from typing import Any, Callable, Optional

import torch
from torch import Tensor

from flow_matching.path.path import ProbPath
from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler.scheduler import CondOTScheduler, Scheduler
from flow_matching.utils import expand_tensor_like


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


def _align_conversion_axes(x: Tensor, y: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Align event axes for batched conversions consistently across eager and torch.compile."""
    if t.ndim == 0 or x.ndim == y.ndim or x.ndim == 0 or y.ndim == 0:
        return x, y
    wide, narrow = (x, y) if x.ndim > y.ndim else (y, x)
    if _should_align_batch(wide.shape[0], narrow.shape[0], t.shape[0]):
        while narrow.ndim < wide.ndim:
            narrow = narrow.unsqueeze(1)
    return (wide, narrow) if x.ndim > y.ndim else (narrow, wide)


def _unsqueeze_to_rank(source: Tensor, target_ndim: int) -> Tensor:
    dim_diff = target_ndim - source.ndim
    if dim_diff <= 0:
        return source
    return source.reshape(*source.shape, *([1] * dim_diff))


def _combine(a: Tensor, x: Tensor, b: Tensor, y: Tensor, t: Tensor) -> Tensor:
    x, y = _align_conversion_axes(x, y, t)
    target_ndim = max(x.ndim, y.ndim)
    return (
        _unsqueeze_to_rank(a, target_ndim) * x + _unsqueeze_to_rank(b, target_ndim) * y
    )


class AffineProbPath(ProbPath[PathSample]):
    r"""The ``AffineProbPath`` class represents a specific type of probability path where the transformation between distributions is affine.
    An affine transformation can be represented as:

    .. math::

        X_t = \alpha_t X_1 + \sigma_t X_0,

    where :math:`X_t` is the transformed data point at time `t`. :math:`X_0` and :math:`X_1` are the source and target data points, respectively. :math:`\alpha_t` and :math:`\sigma_t` are the parameters of the affine transformation at time `t`.

    The scheduler is responsible for providing the time-dependent parameters :math:`\alpha_t` and :math:`\sigma_t`, as well as their derivatives, which define the affine transformation at any given time `t`.

    For batched operands of different ranks (when ``t.ndim >= 1`` for conversions,
    or always in ``sample``), missing event axes are inserted after the batch axis.
    For example, ``(B, D)`` and ``(B, L, D)`` combine independently for each
    example, even when ``B == L``. Batched conversions treat equal leading sizes
    (or an explicit singleton batch axis ``1`` paired with shared or matching ``t``) as
    batches. With a 0-D scalar ``t`` (such as unbatched calls or inside
    ``torch.vmap``), conversions keep standard right-aligned broadcasting; pass
    ``t.reshape(1)`` or insert singleton event axes explicitly (e.g.
    ``v[:, None, :]``) to align mixed-rank batched states under a shared time.

    Using ``AffineProbPath`` in the flow matching framework:

    .. code-block:: python

        # Instantiates a probability path
        my_path = AffineProbPath(...)
        mse_loss = torch.nn.MSELoss()

        for x_1 in dataset:
            # Sets x_0 to random noise
            x_0 = torch.randn()

            # Sets t to a random value in [0,1]
            t = torch.rand()

            # Samples the conditional path X_t ~ p_t(X_t|X_0,X_1)
            path_sample = my_path.sample(x_0=x_0, x_1=x_1, t=t)

            # Computes the MSE loss w.r.t. the velocity
            loss = mse_loss(path_sample.dx_t, my_model(x_t, t))
            loss.backward()

    Args:
        scheduler (Scheduler): An instance of a scheduler that provides the parameters :math:`\alpha_t`, :math:`\sigma_t`, and their derivatives over time.

    """

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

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
        dx_t = d_sigma_t * x0 + d_alpha_t * x1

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

        Returns:
            Tensor: target data point.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        a_t = -d_sigma_t / (d_alpha_t * sigma_t - d_sigma_t * alpha_t)
        b_t = sigma_t / (d_alpha_t * sigma_t - d_sigma_t * alpha_t)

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

        a_t = 1 / alpha_t
        b_t = -sigma_t / alpha_t

        return _combine(a_t, x_t, b_t, epsilon, t)

    def velocity_to_epsilon(self, velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from velocity to noise representation.

        | given :math:`\dot{X}_t`.
        | return :math:`\epsilon`.

        Args:
            velocity (Tensor): velocity at the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: noise in the path sample.
        """
        scheduler_output = self.scheduler(t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        a_t = -d_alpha_t / (d_sigma_t * alpha_t - d_alpha_t * sigma_t)
        b_t = alpha_t / (d_sigma_t * alpha_t - d_alpha_t * sigma_t)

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

        a_t = 1 / sigma_t
        b_t = -alpha_t / sigma_t

        return _combine(a_t, x_t, b_t, x_1, t)


class CondOTProbPath(AffineProbPath):
    r"""The ``CondOTProbPath`` class represents a conditional optimal transport probability path.

    This class is a specialized version of the ``AffineProbPath`` that uses a conditional optimal transport scheduler to determine the parameters of the affine transformation.

    The parameters :math:`\alpha_t` and :math:`\sigma_t` for the conditional optimal transport path are defined as:

    .. math::

        \alpha_t = t \quad \text{and} \quad \sigma_t = 1 - t.
    """

    def __init__(self) -> None:
        self.scheduler = CondOTScheduler()
