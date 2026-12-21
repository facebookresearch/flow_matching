# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys

import torch
from torch import Tensor

_EXACT_FLOAT64_INT_LIMIT = 1 << 53
_UINT64_DTYPE = getattr(torch, "uint64", None)
_UINT16_32_DTYPES = tuple(
    dt
    for dt in (getattr(torch, "uint16", None), getattr(torch, "uint32", None))
    if dt is not None
)


_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)


def _is_compiling() -> bool:
    if _TORCH_IS_COMPILING is not None:
        return _TORCH_IS_COMPILING()
    # PyTorch < 2.3: compilation implies torch._dynamo is already imported.
    return "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()


def _is_fake_tensor(tensor: Tensor) -> bool:
    sub = getattr(torch, "_subclasses", None)
    ft = getattr(sub, "fake_tensor", None) if sub is not None else None
    is_fake = getattr(ft, "is_fake", None) if ft is not None else None
    return bool(is_fake(tensor)) if is_fake is not None else False


def _is_in_transform(tensor: Tensor) -> bool:
    if _is_compiling():
        return True
    return (
        tensor.is_meta
        or _is_fake_tensor(tensor)
        or torch.jit.is_tracing()
        or torch._C._functorch.is_functorch_wrapped_tensor(tensor)
        or (tensor.is_cuda and torch.cuda.is_current_stream_capturing())
    )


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

    Pure real integer pairs (excluding ``uint64``) compare exact 64-bit signed
    distances without overflow. Pure floating-point pairs compare distances in
    ``float64``. Mixed floating-point and integer pairs require all integer
    values to lie within ``[-2**53, 2**53]`` across all execution modes
    (eager, ``torch.vmap``, and ``torch.compile``) so conversion to ``float64``
    is exact; distances are then compared in ``float64`` (subject to standard
    ``float64`` subtraction rounding). Eager mode enforces finiteness for
    floating-point inputs and the ``[-2**53, 2**53]`` bound for mixed
    ``int64`` inputs at runtime, while transformed or compiled execution
    cannot perform data-dependent raises and assumes callers satisfy those
    preconditions beforehand.

    Args:
        time_grid (Tensor): 1-D real tensor of requested evaluation times.
        t_discretization (Tensor): 1-D real tensor of solver discretization times.

    Raises:
        TypeError: If ``time_grid`` or ``t_discretization`` is complex or boolean.
        ValueError: If ``time_grid`` or ``t_discretization`` is not 1-D, if
            ``t_discretization`` is empty, if either input has dtype
            ``uint64``, or (in eager mode) if a floating-point input contains
            non-finite values or a mixed float/``int64`` call contains integer
            values outside ``[-2**53, 2**53]``.

    Returns:
        Tensor: 1-D tensor of nearest times from ``t_discretization``, matching ``time_grid.shape``.
    """
    if (
        time_grid.dtype.is_complex
        or t_discretization.dtype.is_complex
        or time_grid.dtype == torch.bool
        or t_discretization.dtype == torch.bool
    ):
        raise TypeError(
            f"get_nearest_times requires real floating-point or integer tensors, "
            f"got {time_grid.dtype} and {t_discretization.dtype}."
        )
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
    q_float = time_grid.dtype.is_floating_point
    d_float = t_discretization.dtype.is_floating_point
    if q_float or d_float:
        if q_float and not _is_in_transform(time_grid):
            if not bool(torch.isfinite(time_grid).all()):
                raise ValueError("time_grid must contain only finite values.")
        if d_float and not _is_in_transform(t_discretization):
            if not bool(torch.isfinite(t_discretization).all()):
                raise ValueError("t_discretization must contain only finite values.")
        if q_float != d_float:
            int_tensor = t_discretization if q_float else time_grid
            if int_tensor.dtype == torch.int64 and not _is_in_transform(int_tensor):
                if bool(
                    (
                        (int_tensor < -_EXACT_FLOAT64_INT_LIMIT)
                        | (int_tensor > _EXACT_FLOAT64_INT_LIMIT)
                    ).any()
                ):
                    raise ValueError(
                        "Mixed float/integer get_nearest_times requires int64 values "
                        "within [-2**53, 2**53] for exact float64 representation."
                    )
    if time_grid.numel() == 0:
        return t_discretization[:0]

    if not q_float and not d_float:
        q = time_grid.to(device=t_discretization.device, dtype=torch.int64).unsqueeze(1)
        d = t_discretization.to(dtype=torch.int64).unsqueeze(0)
        distances = _int64_distance_scores(q, d)
    else:
        q64 = time_grid.to(
            device=t_discretization.device, dtype=torch.float64
        ).unsqueeze(1)
        d64 = t_discretization.to(dtype=torch.float64).unsqueeze(0)
        distances = (q64 - d64).abs()
        row_overflow = torch.isinf(distances).any(dim=1, keepdim=True)
        distances = torch.where(row_overflow, (0.5 * q64 - 0.5 * d64).abs(), distances)

    nearest_indices = distances.argmin(dim=1)

    if t_discretization.dtype in _UINT16_32_DTYPES:
        return t_discretization.to(dtype=torch.int64)[nearest_indices].to(
            dtype=t_discretization.dtype
        )
    return t_discretization[nearest_indices]
