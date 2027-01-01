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
    _all_finite_eager,
    _can_cpu_data_branch,
    _euclidean_half_disp,
    _euclidean_interp,
    _is_compiling,
    _promoted_float_dtype,
    _promoted_geodesic_dtype,
    Euclidean,
)
from flow_matching.utils.manifolds.poincare import PoincareBall
from flow_matching.utils.manifolds.product import ProductManifold
from flow_matching.utils.manifolds.torus import FlatTorus


def _needs_half_reproj(manifold: Manifold) -> bool:
    """Return True if ``manifold`` (or any nested factor) has a half-open/open domain."""
    cls = type(manifold)
    if cls is FlatTorus or cls is PoincareBall:
        return True
    if isinstance(manifold, ProductManifold) and cls is ProductManifold:
        return any(_needs_half_reproj(cast(Manifold, m)) for m in manifold.manifolds)
    return False


def _reproj_half_output(manifold: Manifold, out: Tensor) -> Tensor:
    """Reproject only built-in open/half-open slices after narrowing to half precision."""
    if not _needs_half_reproj(manifold):
        return out
    cls = type(manifold)
    if cls is FlatTorus or cls is PoincareBall:
        return manifold.projx(out)
    if isinstance(manifold, ProductManifold) and cls is ProductManifold:
        parts = []
        offset = 0
        for sub_m, dim in zip(manifold.manifolds, manifold.dims, strict=True):
            end = offset + dim
            parts.append(
                _reproj_half_output(cast(Manifold, sub_m), out[..., offset:end])
            )
            offset = end
        return torch.cat(parts, dim=-1)
    return out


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
    is_plain_euclidean = (
        type(manifold) is Euclidean and manifold._has_default_expmap_logmap()
    )
    deferred_disp = manifold._build_geodesic_endpoints(start_point, end_point)
    both_int = not start_point.is_floating_point() and not end_point.is_floating_point()
    has_half_endpoint = (
        deferred_disp is None
        and start_point.is_floating_point()
        and end_point.is_floating_point()
        and (
            start_point.dtype in (torch.float16, torch.bfloat16)
            or end_point.dtype in (torch.float16, torch.bfloat16)
        )
    )
    promote_half = not is_plain_euclidean and has_half_endpoint
    if is_plain_euclidean:
        # Reject complex endpoints eagerly; defer subtraction until t's dtype is
        # known so float64 t promotes float32 endpoints before computing y - x.
        _promoted_float_dtype(start_point, end_point)
        shooting_tangent_vec = (
            deferred_disp if deferred_disp is not None else start_point
        )
    elif deferred_disp is not None:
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
                A 0-D CPU ``t`` is moved to the device of non-CPU endpoints; a 1-D ``t``
                must already be on the endpoint device.

        Raises:
            TypeError: If ``t`` has a complex dtype.
            ValueError: If ``t`` has more than 1 dimension.

        Returns:
            Tensor: geodesic path evaluated at time t.
        """
        if t.dtype.is_complex:
            raise TypeError(
                f"Manifold operations do not support complex tensors, got t with dtype {t.dtype}."
            )
        if t.ndim > 1:
            raise ValueError(
                f"t must be a 0-D scalar or 1-D tensor, got shape {tuple(t.shape)}."
            )
        euclidean_closed_form = (
            is_plain_euclidean
            and isinstance(manifold, Euclidean)
            and manifold._has_default_expmap_logmap()
        )
        # Move a 0-D CPU scalar time to non-CPU endpoints (the einsum path needs it);
        # the Euclidean closed form takes a plain 0-D CPU t as a CPU scalar and moves
        # only functorch-wrapped times (vmap, jacfwd). Non-scalar device mismatches
        # continue to raise RuntimeError.
        if (
            t.ndim == 0
            and t.device.type == "cpu"
            and start_point.device.type != "cpu"
            and (
                not euclidean_closed_form
                or (
                    not _is_compiling()
                    and torch._C._functorch.is_functorch_wrapped_tensor(t)
                )
            )
        ):
            t = t.to(device=start_point.device)
        if euclidean_closed_form:
            out_euc_dtype = (
                _promoted_float_dtype(t, t)
                if both_int
                else _promoted_geodesic_dtype(start_point, end_point, t, t)
            )
            acc_euc_dtype = (
                torch.float64 if out_euc_dtype == torch.float64 else torch.float32
            )
            x0_e = start_point.to(dtype=acc_euc_dtype)
            x1_e = end_point.to(dtype=acc_euc_dtype)
            t_e = t.to(dtype=acc_euc_dtype)
            t_grad = t_e.requires_grad and torch.is_grad_enabled()
            if not t_grad and _can_cpu_data_branch(x0_e, x1_e, t_e):
                u_e = (
                    deferred_disp.to(dtype=acc_euc_dtype)
                    if deferred_disp is not None
                    else (x1_e - x0_e)
                )
                if _all_finite_eager(u_e):
                    if t.ndim == 0:
                        if bool((t_e > 0.5).item()):
                            out_e = x1_e + (t_e - 1.0) * u_e
                        else:
                            out_e = x0_e + t_e * u_e
                    else:
                        t_col = t_e.unsqueeze(-1)
                        near_end = t_col > 0.5
                        base = torch.where(
                            near_end, x1_e.unsqueeze(-2), x0_e.unsqueeze(-2)
                        )
                        coef = torch.where(near_end, t_col - 1.0, t_col)
                        out_e = base + coef * u_e.unsqueeze(-2)
                    return (
                        out_e.to(dtype=out_euc_dtype)
                        if out_e.dtype != out_euc_dtype
                        else out_e
                    )
            half_e = (
                deferred_disp.to(dtype=acc_euc_dtype) * 0.5
                if deferred_disp is not None
                else _euclidean_half_disp(x0_e, x1_e)
            )
            if t.ndim == 0:
                out_e = _euclidean_interp(x0_e, x1_e, t_e, half_e)
            else:
                out_e = _euclidean_interp(
                    x0_e.unsqueeze(-2),
                    x1_e.unsqueeze(-2),
                    t_e.unsqueeze(-1),
                    half_e.unsqueeze(-2),
                )
            return (
                out_e.to(dtype=out_euc_dtype) if out_e.dtype != out_euc_dtype else out_e
            )

        out_dtype = None
        if is_plain_euclidean:
            # An instance override (e.g. manifold.expmap/logmap = ...) was attached
            # AFTER geodesic() created this closure; fall back to manifold.logmap /
            # expmap, preserving half-precision promotion when endpoints are fp16/bf16.
            has_default_log = (
                isinstance(manifold, Euclidean) and manifold._has_default_logmap()
            )
            if deferred_disp is not None and has_default_log:
                acc_dtype = (
                    _promoted_float_dtype(t, t)
                    if both_int
                    else _promoted_geodesic_dtype(start_point, end_point, t, t)
                )
                base_pt = start_point.to(dtype=acc_dtype)
                tangent = deferred_disp.to(dtype=acc_dtype)
                t_eval = t.to(dtype=acc_dtype)
            elif has_half_endpoint:
                out_dtype = _promoted_geodesic_dtype(start_point, end_point, t, t)
                acc_dtype = (
                    torch.float64 if out_dtype == torch.float64 else torch.float32
                )
                base_pt = start_point.to(dtype=acc_dtype)
                tangent = manifold.logmap(base_pt, end_point.to(dtype=acc_dtype))
                t_eval = t.to(dtype=acc_dtype)
            else:
                base_pt = start_point
                tangent = manifold.logmap(start_point, end_point)
                t_eval = t
        elif deferred_disp is not None:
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
        if t.ndim == 0:
            tangent_vecs = torch.einsum("i,...k->...ik", t_eval.unsqueeze(0), tangent)
            out = manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs).squeeze(-2)
            if out_dtype is not None:
                out = out.to(dtype=out_dtype)
                if out_dtype in (torch.float16, torch.bfloat16):
                    out = _reproj_half_output(manifold, out)
            return out
        tangent_vecs = torch.einsum("i,...k->...ik", t_eval, tangent)
        points_at_time_t = manifold.expmap(base_pt.unsqueeze(-2), tangent_vecs)
        if out_dtype is not None:
            points_at_time_t = points_at_time_t.to(dtype=out_dtype)
            if out_dtype in (torch.float16, torch.bfloat16):
                points_at_time_t = _reproj_half_output(manifold, points_at_time_t)
            return points_at_time_t
        return points_at_time_t

    return path
