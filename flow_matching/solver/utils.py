# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor

_EXACT_FLOAT64_INT_LIMIT = 1 << 53
_UINT64_DTYPE = getattr(torch, "uint64", None)


def _int64_distance_scores(a: Tensor, b: Tensor) -> Tensor:
    """Return overflow-free monotone distance scores for int64 tensors broadcast as (N, M)."""
    hi = torch.maximum(a, b)
    lo = torch.minimum(a, b)
    # Exact unsigned 64-bit difference: hi - lo = 2 * ((hi >> 1) - (lo >> 1)) + ((hi & 1) - (lo & 1)).
    # (hi >> 1) - (lo >> 1) lies in [0, 2**63 - 1] and never overflows signed int64.
    half_dist = (hi >> 1) - (lo >> 1)
    rem = (hi & 1) - (lo & 1)
    delta_half = (half_dist - half_dist.amin(dim=1, keepdim=True)).clamp(max=2)
    return 2 * delta_half + rem


def get_nearest_times(time_grid: Tensor, t_discretization: Tensor) -> Tensor:
    """Snap each requested time in ``time_grid`` to its nearest point in ``t_discretization``.

    Pure integer pairs (excluding ``uint64``) compare exact 64-bit signed
    distances without overflow. Pure floating-point pairs compare distances in
    ``float64``. Mixed floating-point and integer pairs require all integer
    values to lie within ``[-2**53, 2**53]`` across all execution modes
    (eager, ``torch.vmap``, and ``torch.compile``) so conversion to ``float64``
    is exact; distances are then compared in ``float64`` (subject to standard
    ``float64`` subtraction rounding). Eager mode enforces this bound for
    ``int64`` inputs at runtime, while ``torch.vmap`` and ``torch.compile``
    cannot perform data-dependent raises and assume callers satisfy the
    ``[-2**53, 2**53]`` precondition beforehand.

    Args:
        time_grid (Tensor): 1-D tensor of requested evaluation times.
        t_discretization (Tensor): 1-D tensor of solver discretization times.

    Raises:
        ValueError: If ``time_grid`` or ``t_discretization`` is not 1-D, if
            ``t_discretization`` is empty, if either input has dtype
            ``uint64``, or (in eager mode) if a mixed float/``int64`` call
            contains integer values outside ``[-2**53, 2**53]`` (under
            ``torch.vmap`` or ``torch.compile``, out-of-range ``int64`` values
            violate the precondition without raising).

    Returns:
        Tensor: 1-D tensor of nearest times from ``t_discretization``, matching ``time_grid.shape``.
    """
    if time_grid.ndim != 1:
        raise ValueError(f"time_grid must be 1-D, got shape {tuple(time_grid.shape)}.")
    if t_discretization.ndim != 1 or t_discretization.numel() == 0:
        raise ValueError(
            f"t_discretization must be a non-empty 1-D tensor, got shape {tuple(t_discretization.shape)}."
        )
    if _UINT64_DTYPE is not None and (
        time_grid.dtype == _UINT64_DTYPE or t_discretization.dtype == _UINT64_DTYPE
    ):
        raise ValueError("uint64 tensors are not supported by get_nearest_times.")
    if time_grid.numel() == 0:
        return t_discretization[:0]

    q_float = time_grid.is_floating_point()
    d_float = t_discretization.is_floating_point()
    if not q_float and not d_float:
        q = time_grid.to(device=t_discretization.device, dtype=torch.int64).unsqueeze(1)
        d = t_discretization.to(dtype=torch.int64).unsqueeze(0)
        distances = _int64_distance_scores(q, d)
    else:
        if q_float != d_float:
            int_tensor = t_discretization if q_float else time_grid
            # Narrower integer dtypes (uint8/int8/int16/int32/uint16/uint32)
            # are always within [-2**53, 2**53] and need no runtime guard.
            if int_tensor.dtype == torch.int64:
                is_compiling_fn = getattr(
                    getattr(torch, "compiler", None),
                    "is_compiling",
                    torch._dynamo.is_compiling,
                )
                in_transform = (
                    is_compiling_fn()
                    or torch.jit.is_tracing()
                    or torch._C._functorch.is_functorch_wrapped_tensor(int_tensor)
                )
                if not in_transform and bool(
                    (
                        (int_tensor < -_EXACT_FLOAT64_INT_LIMIT)
                        | (int_tensor > _EXACT_FLOAT64_INT_LIMIT)
                    ).any()
                ):
                    raise ValueError(
                        "Mixed float/integer get_nearest_times requires int64 values "
                        "within [-2**53, 2**53] for exact float64 representation."
                    )
        distances = (
            time_grid.to(device=t_discretization.device, dtype=torch.float64).unsqueeze(
                1
            )
            - t_discretization.to(dtype=torch.float64).unsqueeze(0)
        ).abs()

    nearest_indices = distances.argmin(dim=1)

    return t_discretization[nearest_indices]
