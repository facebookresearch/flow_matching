# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import Tensor


def get_nearest_times(time_grid: Tensor, t_discretization: Tensor) -> Tensor:
    """Snap each requested time in ``time_grid`` to its nearest point in ``t_discretization``.

    Args:
        time_grid (Tensor): 1-D tensor of requested evaluation times.
        t_discretization (Tensor): 1-D tensor of solver discretization times.

    Raises:
        ValueError: If ``time_grid`` or ``t_discretization`` is not 1-D, or if
            ``t_discretization`` is empty.

    Returns:
        Tensor: 1-D tensor of nearest times from ``t_discretization``, matching ``time_grid.shape``.
    """
    if time_grid.ndim != 1:
        raise ValueError(f"time_grid must be 1-D, got shape {tuple(time_grid.shape)}.")
    if t_discretization.ndim != 1 or t_discretization.numel() == 0:
        raise ValueError(
            f"t_discretization must be a non-empty 1-D tensor, got shape {tuple(t_discretization.shape)}."
        )
    if time_grid.numel() == 0:
        return t_discretization.new_empty((0,))

    q_float = time_grid.is_floating_point()
    d_float = t_discretization.is_floating_point()
    if not q_float and not d_float:
        diff_dtype = torch.int64
    elif q_float != d_float:
        diff_dtype = torch.float64
    else:
        diff_dtype = torch.promote_types(
            torch.promote_types(time_grid.dtype, t_discretization.dtype),
            torch.float32,
        )

    distances = (
        time_grid.to(device=t_discretization.device, dtype=diff_dtype).unsqueeze(1)
        - t_discretization.to(dtype=diff_dtype).unsqueeze(0)
    ).abs()
    nearest_indices = distances.argmin(dim=1)

    return t_discretization[nearest_indices]
