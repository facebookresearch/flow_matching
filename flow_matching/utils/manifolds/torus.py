# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import _promoted_float_dtype


class FlatTorus(Manifold):
    r"""Represents a flat torus on the :math:`[0, 2\pi]^D` subspace. Isometric to the product of 1-D spheres."""

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        return (x + u) % (2 * math.pi)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.atan2(torch.sin(y - x), torch.cos(y - x))

    def projx(self, x: Tensor) -> Tensor:
        return x % (2 * math.pi)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64
            or not (x.is_floating_point() and y.is_floating_point())
            else torch.float32
        )
        x_acc, y_acc = torch.broadcast_tensors(
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )
        # Sanitize non-finite rows BEFORE sin/cos/atan2 so broadcast backward on
        # shared inputs (e.g. x=[0.], y=[[1.], [nan]]) does not poison valid rows.
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(non_finite, torch.zeros_like(x_acc), x_acc)
        safe_y = torch.where(non_finite, torch.zeros_like(y_acc), y_acc)
        out = self.logmap(safe_x, safe_y)
        return torch.where(non_finite, torch.full_like(out, float("nan")), out)
