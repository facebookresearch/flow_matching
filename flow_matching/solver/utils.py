# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from typing import Tuple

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
        return bool(_TORCH_IS_COMPILING())
    # PyTorch < 2.3: compilation implies torch._dynamo is already imported.
    return "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()


def _is_fake_tensor(tensor: Tensor) -> bool:
    sub = getattr(torch, "_subclasses", None)
    ft = getattr(sub, "fake_tensor", None) if sub is not None else None
    is_fake = getattr(ft, "is_fake", None) if ft is not None else None
    return bool(is_fake(tensor)) if is_fake is not None else False


def _has_active_proxy_mode() -> bool:
    fx_mod = getattr(torch, "fx", None)
    exp_mod = getattr(fx_mod, "experimental", None) if fx_mod is not None else None
    pt_mod = getattr(exp_mod, "proxy_tensor", None) if exp_mod is not None else None
    if pt_mod is None:
        return False
    # On PyTorch >= 2.5, get_proxy_mode() covers both regular and pre-dispatch
    # PROXY infra modes and respects disable_proxy_modes_tracing().
    get_proxy_mode = getattr(pt_mod, "get_proxy_mode", None)
    if get_proxy_mode is not None:
        return bool(get_proxy_mode() is not None)
    proxy_cls = getattr(pt_mod, "ProxyTorchDispatchMode", None)
    pd = getattr(getattr(torch, "utils", None), "_python_dispatch", None)
    get_stack = getattr(pd, "_get_current_dispatch_mode_stack", None)
    if (
        proxy_cls is not None
        and get_stack is not None
        and any(
            isinstance(m, proxy_cls) and getattr(m, "enable_tracing", True)
            for m in get_stack()
        )
    ):
        return True
    # PyTorch 2.1-2.4 pre-dispatch tracing keeps its proxy mode off the regular
    # stack and pushes a PreDispatchTorchFunctionMode.
    pre_cls = getattr(pt_mod, "PreDispatchTorchFunctionMode", None)
    get_tf = getattr(
        getattr(torch, "overrides", None), "_get_current_function_mode_stack", None
    )
    if (
        pre_cls is None
        or get_tf is None
        or not any(isinstance(m, pre_cls) for m in get_tf())
    ):
        return False
    # PyTorch 2.4 disable_proxy_modes_tracing() unsets the pre-dispatch PROXY
    # mode; PyTorch 2.1 has no such slot and keeps tracing inside it.
    get_pre = getattr(
        getattr(torch, "_ops", None), "_get_dispatch_mode_pre_dispatch", None
    )
    mode_keys = getattr(torch._C, "_TorchDispatchModeKey", None)
    proxy_key = getattr(mode_keys, "PROXY", None)
    if get_pre is not None and proxy_key is not None:
        return get_pre(proxy_key) is not None
    return True


def _is_in_transform(*tensors: Tensor) -> bool:
    if _is_compiling() or _has_active_proxy_mode() or torch.jit.is_tracing():
        return True
    for tensor in tensors:
        if (
            tensor.is_meta
            or _is_fake_tensor(tensor)
            or torch._C._functorch.is_functorch_wrapped_tensor(tensor)
            or (tensor.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            return True
    return False


def _exact_abs_diff_f64(a: Tensor, b: Tensor) -> Tuple[Tensor, Tensor]:
    """Return exact IEEE-754 TwoSum representation ``(s, err)`` of ``|a - b|``."""
    hi = torch.maximum(a, b)
    lo = torch.minimum(a, b)
    s = hi - lo
    b_virt = hi - s
    a_virt = s + b_virt
    err = (hi - a_virt) - (lo - b_virt)
    return s, err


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
    distances without overflow. Pure floating-point pairs compare exact
    ``float64`` distances between the two sorted bracketing neighbors using
    compensated TwoSum residuals (selecting the mathematically closer neighbor
    even across ``float64`` subtraction rounding plateaus, and breaking exact
    duplicate and midpoint ties by first original index). Mixed floating-point
    and integer pairs require all integer values to lie within ``[-2**53, 2**53]``
    across all execution modes (eager, ``torch.vmap``, and ``torch.compile``) so
    conversion to ``float64`` is exact. Eager mode enforces finiteness for
    floating-point inputs and the ``[-2**53, 2**53]`` bound for mixed
    ``int64`` inputs at runtime, while transformed or compiled execution
    cannot perform data-dependent raises and assumes callers satisfy those
    preconditions beforehand. When traced via ``make_fx(..., tracing_mode="real")``,
    the resulting FX graph specializes on ``t_discretization.shape[0]``.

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

    dev = t_discretization.device
    if not q_float and not d_float:
        q = time_grid.to(device=dev, dtype=torch.int64)
        d = t_discretization.to(dtype=torch.int64)
    elif dev.type == "mps":
        # MPS does not support float64; move to CPU before casting to float64
        # and move only the 1-D int64 index vector back to MPS.
        q = time_grid.detach().to(device="cpu").to(dtype=torch.float64)
        d = t_discretization.detach().to(device="cpu").to(dtype=torch.float64)
    else:
        q = time_grid.to(device=dev, dtype=torch.float64)
        d = t_discretization.to(dtype=torch.float64)

    # O((N + M) log M) nearest-neighbor lookup via stable sort + searchsorted.
    # Materializing contiguous tensors for d_sorted, q + 0, and v_lo eliminates
    # PyTorch's non-contiguous searchsorted UserWarning across all vmap in_dims
    # (including (None, 1) and (1, 1)) and strided/transposed views; each
    # .contiguous() call is zero-copy when its operand is already contiguous.
    # Resolve v_lo to the leftmost index of its equal run so stable=True order[]
    # yields the exact first original index; pos is already the leftmost index
    # for v_hi (and when pos clamps to M - 1, v_lo == v_hi so orig_lo wins).
    d_sorted, order = torch.sort(d, stable=True)
    d_sorted = d_sorted.contiguous()
    m_len = d_sorted.shape[0]
    q_search = (q + torch.zeros_like(d_sorted[:1])).contiguous()
    pos = torch.searchsorted(d_sorted, q_search, right=False)
    lo_pos = (pos - 1).clamp(min=0)
    hi_pos = pos.clamp(max=m_len - 1)
    v_lo = d_sorted[lo_pos]
    v_hi = d_sorted[hi_pos]
    orig_lo = order[torch.searchsorted(d_sorted, v_lo.contiguous(), right=False)]
    orig_hi = order[hi_pos]

    if not q_float and not d_float:
        pair_scores = _int64_distance_scores(
            q.unsqueeze(1), torch.stack((v_lo, v_hi), dim=1)
        )
        s_lo = pair_scores[:, 0]
        s_hi = pair_scores[:, 1]
        pick_lo = (s_lo < s_hi) | ((s_lo == s_hi) & (orig_lo <= orig_hi))
    else:
        # When q lies inside [min(d), max(d)], at most one of |q - v_lo| and
        # |q - v_hi| can overflow float64 (and the overflowing side is strictly
        # farther). When q lies outside [min(d), max(d)], v_lo == v_hi (which
        # can overflow both distances and yield NaN residuals); counting
        # v_lo == v_hi as an exact tie ensures orig_lo (first duplicate) wins.
        s_lo, e_lo = _exact_abs_diff_f64(q, v_lo)
        s_hi, e_hi = _exact_abs_diff_f64(q, v_hi)
        closer_lo = (s_lo < s_hi) | ((s_lo == s_hi) & (e_lo < e_hi))
        exact_tie = ((s_lo == s_hi) & (e_lo == e_hi)) | (v_lo == v_hi)
        pick_lo = closer_lo | (exact_tie & (orig_lo <= orig_hi))

    nearest_indices = torch.where(pick_lo, orig_lo, orig_hi)
    if nearest_indices.device != dev:
        nearest_indices = nearest_indices.to(device=dev)

    if t_discretization.dtype in _UINT16_32_DTYPES:
        return t_discretization.to(dtype=torch.int64)[nearest_indices].to(
            dtype=t_discretization.dtype
        )
    return t_discretization[nearest_indices]
