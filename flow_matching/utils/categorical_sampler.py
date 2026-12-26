# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import _is_compiling

_TORCH_CHECK = getattr(torch, "_check", None)


def _rescale_extreme_rows(probs_2d: Tensor) -> Tensor:
    """Rescale non-negative rows whose weights risk Exp(1) tie overflow or subnormal bias."""
    probs_det = probs_2d.detach()
    row_max = probs_det.amax(dim=-1, keepdim=True)
    row_min = probs_det.amin(dim=-1, keepdim=True)
    scale_dtype = torch.float64 if probs_2d.dtype == torch.float64 else torch.float32
    finfo = torch.finfo(scale_dtype)
    dim_t = torch.full(
        (), probs_2d.shape[-1], device=probs_2d.device, dtype=scale_dtype
    ).clamp_min(1.0)
    # torch.multinomial(p, 1) draws argmax(p / Exp(1)); keeping K * row_max below
    # fmax * 2^-24 eliminates +inf tie bias toward index 0 while leaving ordinary
    # probability simplexes and invalid (negative / NaN / inf) rows untouched.
    hi = (float(finfo.max) * 2.0**-24) / dim_t
    lo = float(finfo.tiny)
    row_max_s = row_max.to(dtype=scale_dtype)
    need_scale = (
        ((row_max_s > hi) | ((row_max_s > 0.0) & (row_max_s < lo)))
        & torch.isfinite(row_max_s)
        & (row_min >= 0.0)
    )
    safe_scale = torch.where(need_scale, row_max, probs_2d.new_ones(()))
    return probs_2d / safe_scale


def categorical(probs: Tensor, rescale: bool = False) -> Tensor:
    r"""Categorical sampler according to weights in the last dimension of ``probs`` using ``torch.multinomial``.

    Args:
        probs (Tensor): Floating-point probabilities of shape
            ``(..., num_categories)`` with at least one dimension.
        rescale (bool): If ``True``, rescales non-negative rows whose maximum
            weight is subnormal (``< finfo.tiny``) or large enough to risk
            ``argmax(p / Exp(1))`` overflow ties (``> fmax * 2^-24 / K``) before
            calling ``torch.multinomial``. Leave ``False`` (default) for
            normalized probability simplexes to run a single zero-overhead
            ``torch.multinomial`` call with draw-for-draw RNG parity. Defaults
            to ``False``.

    Raises:
        TypeError: If ``rescale`` is not a ``bool``.
        ValueError: If ``probs`` is 0-D or its last dimension has size 0.
        RuntimeError: If ``probs`` does not have a floating-point dtype.

    Returns:
        Tensor: Sampled category indices of shape ``probs.shape[:-1]``.
    """
    if type(rescale) is not bool:
        raise TypeError(f"rescale must be a bool, got {type(rescale).__name__}.")
    if probs.ndim < 1:
        raise ValueError(
            f"probs must have at least 1 dimension, got shape {tuple(probs.shape)}."
        )
    is_compiling = _is_compiling()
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
    # PyTorch CPU float16 multinomial raises on 2.1.x and draws exact zero-prob
    # classes on 2.2-2.14 (float16 Exp(1) underflow); promote CPU float16 to float32.
    if probs_2d.dtype == torch.float16 and probs_2d.device.type == "cpu":
        probs_2d = probs_2d.float()
    if rescale:
        probs_2d = _rescale_extreme_rows(probs_2d)
    return torch.multinomial(probs_2d, 1, replacement=True).view(probs.shape[:-1])
