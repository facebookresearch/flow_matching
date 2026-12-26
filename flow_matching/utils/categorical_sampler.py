# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import _is_compiling

_TORCH_CHECK = getattr(torch, "_check", None)


def _scale_and_sample_2d(probs_2d: Tensor) -> Tensor:
    """Rescale overflow/subnormal non-negative rows and sample 1 index per row."""
    # PyTorch CPU float16 multinomial raises on 2.1.x and samples exact zero-prob
    # classes on 2.2-2.14 (float16 Exp(1) underflow); promote CPU float16 to float32.
    if probs_2d.dtype == torch.float16 and probs_2d.device.type == "cpu":
        probs_2d = probs_2d.float()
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
    return torch.multinomial(probs_2d / safe_scale, 1, replacement=True).squeeze(-1)


_CHUNK_MAX_ELEMS = 2_097_152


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
    # For large eager probability tables (e.g. vocab-sized discrete solver steps),
    # process row chunks bounded to <= 4 MiB temporary memory via out-of-place
    # concatenation so rescaling never doubles peak HBM, stays vmap-safe (no
    # in-place slice writes), and keeps zero CUDA host synchronizations.
    if not is_compiling and probs_2d.numel() > _CHUNK_MAX_ELEMS:
        n_rows, n_cats = probs_2d.shape
        chunk_rows = max(1, (_CHUNK_MAX_ELEMS // 2) // n_cats)
        chunks = [
            _scale_and_sample_2d(probs_2d[start : min(start + chunk_rows, n_rows)])
            for start in range(0, n_rows, chunk_rows)
        ]
        return torch.cat(chunks, dim=0).view(probs.shape[:-1])
    return _scale_and_sample_2d(probs_2d).view(probs.shape[:-1])
