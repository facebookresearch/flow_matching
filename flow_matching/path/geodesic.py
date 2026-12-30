# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import Tensor

from flow_matching.path.path import (
    _align_sample_axes,
    _ReprFieldSpec,
    _SCHEDULER_REPR_FIELDS,
    _static_attr,
    _static_repr,
    _static_type_name,
    ProbPath,
)

from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler import CondOTScheduler, ConvexScheduler
from flow_matching.utils import unsqueeze_to_match
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    Manifold,
    PoincareBall,
    SO3,
    Sphere,
)

# Exact built-in manifolds whose settings ``GeodesicProbPath.__repr__`` prints.
_MANIFOLD_REPR_FIELDS: _ReprFieldSpec = (
    (Euclidean, ()),
    (FlatTorus, ()),
    (PoincareBall, (("c", "_c"),)),
    (SO3, ()),
    (Sphere, ()),
)


def _is_unmodified_condot(scheduler: ConvexScheduler) -> bool:
    """Return True when ``scheduler`` uses unmodified ``CondOTScheduler.__call__``."""
    sched_cls = scheduler.__class__
    if sched_cls is CondOTScheduler:
        return True
    return (
        isinstance(scheduler, CondOTScheduler)
        and sched_cls.__call__ is CondOTScheduler.__call__
    )


class GeodesicProbPath(ProbPath[PathSample]):
    r"""The ``GeodesicProbPath`` class represents a specific type of probability path where the transformation between distributions is defined through the geodesic path.
    Mathematically, a geodesic path can be represented as:

    .. math::

        X_t = \psi_t(X_0 | X_1) = \exp_{X_0}(\alpha_t \log_{X_0}(X_1)),

    where :math:`X_t` is the transformed data point at time `t`, :math:`X_0` and :math:`X_1` are the source and target data points, respectively, and :math:`\alpha_t = \kappa_t` is provided by a convex scheduler.

    The scheduler provides the time-dependent coefficient :math:`\alpha_t` and its time derivative :math:`\dot{\alpha}_t` via ``SchedulerOutput``.

    Using ``GeodesicProbPath`` in the flow matching framework:

    .. code-block:: python

        # Instantiates a manifold
        manifold = FlatTorus()

        # Instantiates a scheduler
        scheduler = CondOTScheduler()

        # Instantiates a probability path
        my_path = GeodesicProbPath(scheduler, manifold)
        mse_loss = torch.nn.MSELoss()

        for x_1 in dataset:
            # Sets x_0 to random noise on the manifold
            x_0 = manifold.projx(torch.randn_like(x_1))

            # Sets t to a random value in [0,1]
            t = torch.rand(x_1.shape[0], device=x_1.device, dtype=x_1.dtype)

            # Samples the conditional path X_t ~ p_t(X_t | X_0, X_1)
            path_sample = my_path.sample(x_0=x_0, x_1=x_1, t=t)

            # Computes the MSE loss w.r.t. the velocity
            loss = mse_loss(path_sample.dx_t, my_model(path_sample.x_t, t))
            loss.backward()

    Args:
        scheduler (ConvexScheduler): The scheduler that provides :math:`\alpha_t`.
        manifold (Manifold): The manifold on which the probability path is defined.

    """

    def __init__(self, scheduler: ConvexScheduler, manifold: Manifold):
        self.scheduler = scheduler
        self.manifold = manifold

    def __repr__(self) -> str:
        """Return ``Name(scheduler=..., manifold=...)`` from attributes read statically."""
        sched = _static_repr(_static_attr(self, "scheduler"), _SCHEDULER_REPR_FIELDS)
        man = _static_repr(_static_attr(self, "manifold"), _MANIFOLD_REPR_FIELDS)
        return f"{_static_type_name(self)}(scheduler={sched}, manifold={man})"

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> PathSample:
        r"""Sample from the Riemannian probability path with geodesic interpolation:

        | given :math:`(X_0,X_1) \sim \pi(X_0,X_1)` and a scheduler :math:`\alpha_t`.
        | return :math:`X_0, X_1, X_t = \exp_{X_0}(\alpha_t \log_{X_0}(X_1))`, and the conditional velocity at :math:`X_t, \dot{X}_t`.

        Args:
            x_0 (Tensor): source data point, shape (batch_size, ...).
            x_1 (Tensor): target data point, shape (batch_size, ...).
            t (Tensor): times in [0,1], shape (batch_size).

        Returns:
            PathSample: A conditional sample at :math:`X_t \sim p_t` (with ``t`` stored as shape ``(batch_size, 1)``).
        """
        self.assert_sample_shape(x_0=x_0, x_1=x_1, t=t)
        # Keep sample.t in the autograd graph of x_t and dx_t, and insert any
        # missing singleton event axes right after batch axis 0 so mixed-rank
        # endpoints broadcast per example without mixing batch entries.
        t_sample = t.unsqueeze(-1).clone()
        x_0_aligned, x_1_aligned = _align_sample_axes(x_0, x_1)
        scheduler_output = self.scheduler(t_sample.squeeze(-1))
        alpha_t = unsqueeze_to_match(scheduler_output.alpha_t, x_0_aligned)
        d_alpha_t = unsqueeze_to_match(scheduler_output.d_alpha_t, x_0_aligned)
        if _is_unmodified_condot(self.scheduler) or d_alpha_t.dtype.is_complex:
            x_t, dx_t = self.manifold.geodesic_and_velocity(
                x_0=x_0_aligned,
                x_1=x_1_aligned,
                alpha_t=alpha_t,
                d_alpha_t=d_alpha_t,
            )
        else:
            bad_da = ~torch.isfinite(d_alpha_t)
            safe_d_alpha_t = torch.where(bad_da, torch.ones_like(d_alpha_t), d_alpha_t)
            x_t, dx_t = self.manifold.geodesic_and_velocity(
                x_0=x_0_aligned,
                x_1=x_1_aligned,
                alpha_t=alpha_t,
                d_alpha_t=safe_d_alpha_t,
            )
            # On non-finite d_alpha_t rows (e.g. Poly(n < 1) at t = 0),
            # safe_d_alpha_t = 1 returns the finite geometric tangent
            # v_alpha = d(geodesic)/d(alpha). Map 0 * +-inf -> 0 strictly on
            # coincident endpoints (v_alpha == 0 across all event axes, where
            # the constant curve X_t == X_0 has exact velocity 0 on every
            # manifold), while isolating unselected singular rows from
            # reverse-mode gradients.
            dx_det = dx_t.detach()
            if dx_det.ndim >= 2:
                is_coincident = unsqueeze_to_match(
                    (dx_det == 0).flatten(start_dim=1).all(dim=1), dx_det
                )
            else:
                is_coincident = dx_det == 0
            bad_da_dx = (
                bad_da
                if bad_da.device == dx_det.device
                else bad_da.to(device=dx_det.device)
            )
            if dx_det.dtype.is_complex:
                da_real = d_alpha_t.detach().to(
                    device=dx_det.device, dtype=dx_det.real.dtype
                )
                zero_mask = torch.isinf(da_real) & is_coincident
                sing_r = torch.where(
                    zero_mask, torch.zeros_like(dx_det.real), da_real * dx_det.real
                )
                sing_i = torch.where(
                    zero_mask, torch.zeros_like(dx_det.imag), da_real * dx_det.imag
                )
                sing_dx = torch.complex(sing_r, sing_i)
            else:
                da_det = d_alpha_t.detach().to(device=dx_det.device, dtype=dx_det.dtype)
                sing_dx = torch.where(
                    torch.isinf(da_det) & is_coincident,
                    torch.zeros_like(dx_det),
                    da_det * dx_det,
                )
            dx_t = torch.where(bad_da_dx, sing_dx, dx_t)
        if x_t.shape == x_1_aligned.shape:
            x_t = x_t.reshape_as(x_1)
            dx_t = dx_t.reshape_as(x_1)
        return PathSample(x_t=x_t, dx_t=dx_t, x_1=x_1, x_0=x_0, t=t_sample)
