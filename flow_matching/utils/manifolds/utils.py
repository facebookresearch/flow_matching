# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, cast

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import (
    _promoted_float_dtype,
    _promoted_geodesic_dtype,
)
from flow_matching.utils.manifolds.poincare import PoincareBall
from flow_matching.utils.manifolds.product import ProductManifold
from flow_matching.utils.manifolds.torus import FlatTorus


def _needs_half_reproj(manifold: Manifold) -> bool:
    """Return True only for built-in manifolds with open/half-open domains."""
    cls = type(manifold)
    if cls is FlatTorus or cls is PoincareBall:
        return True
    if isinstance(manifold, ProductManifold) and cls is ProductManifold:
        return any(_needs_half_reproj(cast(Manifold, m)) for m in manifold.manifolds)
    return False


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

    deferred_disp = manifold._build_geodesic_endpoints(start_point, end_point)
    both_int = not start_point.is_floating_point() and not end_point.is_floating_point()
    # Promote half-precision endpoints to float32 before logmap so large boundary
    # tangents (e.g. near-boundary PoincareBall antipodes or large fp16 Euclidean
    # spans) are not quantized or overflowed before evaluating at time t.
    promote_half = (
        deferred_disp is None
        and start_point.is_floating_point()
        and end_point.is_floating_point()
        and (
            start_point.dtype in (torch.float16, torch.bfloat16)
            or end_point.dtype in (torch.float16, torch.bfloat16)
        )
    )
    if deferred_disp is not None:
        shooting_tangent_vec = deferred_disp
    elif promote_half:
        pt_work_dtype = (
            torch.float64
            if (start_point.dtype == torch.float64 or end_point.dtype == torch.float64)
            else torch.float32
        )
        shooting_tangent_vec = manifold.logmap(
            start_point.to(dtype=pt_work_dtype), end_point.to(dtype=pt_work_dtype)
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
        out_dtype = None
        if deferred_disp is not None:
            acc_dtype = (
                _promoted_float_dtype(t, t)
                if both_int
                else _promoted_geodesic_dtype(start_point, end_point, t, t)
            )
            base_pt = start_point.to(dtype=acc_dtype)
            tangent = shooting_tangent_vec.to(dtype=acc_dtype)
            t_eval = t.to(dtype=acc_dtype)
        elif promote_half:
            out_dtype = _promoted_geodesic_dtype(start_point, end_point, t, t)
            acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
            base_pt = start_point.to(dtype=acc_dtype)
            tangent = shooting_tangent_vec.to(dtype=acc_dtype)
            t_eval = t.to(dtype=acc_dtype)
        else:
            base_pt = start_point
            tangent = shooting_tangent_vec
            t_eval = t
        reproj = _needs_half_reproj(manifold)
        if t.ndim == 0:
            tangent_vecs = torch.einsum("i,...k->...ik", t_eval.unsqueeze(0), tangent)
            out = manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs).squeeze(-2)
            if out_dtype is not None:
                out = out.to(dtype=out_dtype)
                if reproj and out_dtype in (torch.float16, torch.bfloat16):
                    out = manifold.projx(out)
            return out
        if t.ndim != 1:
            raise ValueError(
                f"t must be a 0-D scalar or 1-D tensor, got shape {tuple(t.shape)}."
            )
        tangent_vecs = torch.einsum("i,...k->...ik", t_eval, tangent)
        points_at_time_t = manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs)
        if out_dtype is not None:
            points_at_time_t = points_at_time_t.to(dtype=out_dtype)
            if reproj and out_dtype in (torch.float16, torch.bfloat16):
                points_at_time_t = manifold.projx(points_at_time_t)
            return points_at_time_t
        return points_at_time_t

    return path
