# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Euclidean, Manifold
from flow_matching.utils.manifolds.manifold import (
    _exact_int_diff_to_float64,
    _exact_mixed_diff_to_float64,
    _promoted_float_dtype,
    _promoted_geodesic_dtype,
)


def geodesic(
    manifold: Manifold, start_point: Tensor, end_point: Tensor
) -> Callable[[Tensor], Tensor]:
    """Generate parameterized function for geodesic curve.

    Args:
        manifold (Manifold): the manifold to compute geodesic on.
        start_point (Tensor): point on the manifold at :math:`t=0`.
        end_point (Tensor): point on the manifold at :math:`t=1`.

    Returns:
        Callable[[Tensor], Tensor]: a function that takes in :math:`t` and outputs the geodesic at time :math:`t`.
    """

    both_int = not start_point.is_floating_point() and not end_point.is_floating_point()
    defer_euclidean_int = (
        type(manifold) is Euclidean
        and not manifold._has_instance_logmap
        and (not start_point.is_floating_point() or not end_point.is_floating_point())
    )
    if defer_euclidean_int:
        # Reject complex endpoints immediately (matching Euclidean.logmap) and
        # defer narrowing mixed/integer displacements until t's dtype is known.
        _promoted_float_dtype(start_point, end_point)
        shooting_tangent_vec = (
            _exact_int_diff_to_float64(start_point, end_point)
            if both_int
            else _exact_mixed_diff_to_float64(start_point, end_point)
        )
    else:
        shooting_tangent_vec = manifold.logmap(start_point, end_point)

    def path(t: Tensor) -> Tensor:
        """Generate parameterized function for geodesic curve.

        Args:
            t (Tensor): 0-D scalar or 1-D tensor of times at which to compute points of the geodesic.

        Raises:
            ValueError: If ``t`` has more than 1 dimension.

        Returns:
            Tensor: geodesic path evaluated at time t.
        """
        if defer_euclidean_int:
            acc_dtype = (
                _promoted_float_dtype(t, t)
                if both_int
                else _promoted_geodesic_dtype(start_point, end_point, t, t)
            )
            base_pt = start_point.to(dtype=acc_dtype)
            tangent = shooting_tangent_vec.to(dtype=acc_dtype)
            t_eval = t.to(dtype=acc_dtype)
        else:
            base_pt = start_point
            tangent = shooting_tangent_vec
            t_eval = t
        if t.ndim == 0:
            tangent_vecs = torch.einsum("i,...k->...ik", t_eval.unsqueeze(0), tangent)
            return manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs).squeeze(-2)
        if t.ndim != 1:
            raise ValueError(
                f"t must be a 0-D scalar or 1-D tensor, got shape {tuple(t.shape)}."
            )
        tangent_vecs = torch.einsum("i,...k->...ik", t_eval, tangent)
        points_at_time_t = manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs)

        return points_at_time_t

    return path
