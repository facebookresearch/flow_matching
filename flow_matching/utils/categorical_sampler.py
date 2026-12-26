# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor

_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_TORCH_CHECK = getattr(torch, "_check", None)


def categorical(probs: Tensor) -> Tensor:
    r"""Categorical sampler according to weights in the last dimension of ``probs`` using ``torch.multinomial``.

    Args:
        probs (Tensor): Floating-point probabilities of shape
            ``(..., num_categories)`` with at least one dimension.

    Raises:
        ValueError: If ``probs`` is 0-D or its last dimension has size 0.
        RuntimeError: If ``probs`` does not have a floating-point dtype.

    Returns:
        Tensor: Sampled category indices of shape ``probs.shape[:-1]``.
    """
    if probs.ndim < 1:
        raise ValueError(
            f"probs must have at least 1 dimension, got shape {tuple(probs.shape)}."
        )
    is_compiling = _TORCH_IS_COMPILING() if _TORCH_IS_COMPILING is not None else False
    if is_compiling and _TORCH_CHECK is not None:
        _TORCH_CHECK(probs.shape[-1] > 0)
    elif probs.shape[-1] == 0:
        raise ValueError(
            f"probs last dimension must be positive, got shape {tuple(probs.shape)}."
        )
    if not probs.dtype.is_floating_point:
        raise RuntimeError(
            f"probs must have a floating-point dtype, got {probs.dtype}."
        )

    probs_2d = probs.reshape(-1, probs.shape[-1])
    # Rescale only valid non-negative rows risking cumsum overflow (> fmax / (2 * K))
    # or subnormal underflow (< finfo.tiny) without branching on batch size, preserving
    # dynamic unbacked-SymInt compilation, bitwise fixed-seed parity on ordinary
    # probability simplexes (including float16), and torch.multinomial's rejection
    # of negative, zero-sum, and non-finite rows.
    probs_det = probs_2d.detach()
    row_max = probs_det.amax(dim=-1, keepdim=True)
    row_min = probs_det.amin(dim=-1, keepdim=True)
    finfo = torch.finfo(probs_2d.dtype)
    scale_dtype = torch.float64 if probs_2d.dtype == torch.float64 else torch.float32
    dim_t = torch.full(
        (), probs_2d.shape[-1], device=probs_2d.device, dtype=scale_dtype
    ).clamp_min(1.0)
    hi = (float(finfo.max) * 0.5) / dim_t
    lo = float(finfo.tiny)
    row_max_s = row_max.to(dtype=scale_dtype)
    need_scale = (
        ((row_max_s > hi) | ((row_max_s > 0.0) & (row_max_s < lo)))
        & torch.isfinite(row_max_s)
        & (row_min >= 0.0)
    )
    safe_scale = torch.where(need_scale, row_max, probs_2d.new_ones(()))
    probs_2d = probs_2d / safe_scale
    return torch.multinomial(probs_2d, 1, replacement=True).view(probs.shape[:-1])
