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

    Returns:
        Tensor: 1-D tensor of nearest times from ``t_discretization``, matching ``time_grid.shape``.
    """
    distances = torch.cdist(
        time_grid.unsqueeze(1),
        t_discretization.unsqueeze(1),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    nearest_indices = distances.argmin(dim=1)

    return t_discretization[nearest_indices]
