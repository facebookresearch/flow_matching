# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor


def categorical(probs: Tensor) -> Tensor:
    r"""Categorical sampler according to weights in the last dimension of ``probs`` using :func:`torch.multinomial`.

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
    if probs.shape[-1] == 0:
        raise ValueError(
            f"probs last dimension must be positive, got shape {tuple(probs.shape)}."
        )
    if not probs.is_floating_point():
        raise RuntimeError(
            f"probs must have a floating-point dtype, got {probs.dtype}."
        )

    return torch.multinomial(
        probs.reshape(-1, probs.shape[-1]), 1, replacement=True
    ).view(probs.shape[:-1])
