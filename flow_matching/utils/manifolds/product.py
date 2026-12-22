# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, Iterator, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _promoted_float_dtype,
    _safe_l2_norm,
    Euclidean,
    Manifold,
)
from flow_matching.utils.manifolds.poincare import PoincareBall
from flow_matching.utils.manifolds.so3 import _mark_dynamo_constant, SO3
from flow_matching.utils.manifolds.sphere import Sphere
from flow_matching.utils.manifolds.torus import FlatTorus


class ProductManifold(Manifold):
    r"""Cartesian product manifold :math:`\mathcal{M}_1 \times \dots \times \mathcal{M}_K`.

    Points and tangent vectors are stored as concatenated tensors along the last
    dimension, with slice sizes given by each factor manifold's ambient dimension.

    Args:
        *manifolds_and_dims (Tuple[Manifold, int]): Pairs of ``(manifold, dim)``
            defining each component manifold and its ambient dimension along the
            last tensor axis.

    Raises:
        ValueError: If no manifold pairs are given, any pair does not have
            length 2, any dimension is not a positive integer, or a nested
            ``ProductManifold`` has a mismatched ``total_dim``.
        TypeError: If any first element is not a ``Manifold`` instance or any
            dimension is not an exact ``int``.

    Example:
        .. code-block:: python

            from flow_matching.utils.manifolds import (
                Euclidean,
                FlatTorus,
                ProductManifold,
                Sphere,
            )

            manifold = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 4))
    """

    def __init__(self, *manifolds_and_dims: Tuple[Manifold, int]) -> None:
        super().__init__()
        if len(manifolds_and_dims) == 0:
            raise ValueError(
                "ProductManifold requires at least one (manifold, dim) pair."
            )

        manifolds = []
        dims = []
        for idx, pair in enumerate(manifolds_and_dims):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    f"Component {idx} must be a (manifold, dim) tuple of length 2."
                )
            manifold, dim = pair
            if not isinstance(manifold, Manifold):
                raise TypeError(
                    f"Component {idx} manifold must be a Manifold instance, got {type(manifold).__name__}."
                )
            if type(dim) is not int:
                raise TypeError(
                    f"Component {idx} dim must be an int, got {type(dim).__name__}."
                )
            if dim < 1:
                raise ValueError(
                    f"Component {idx} dim must be a positive integer, got {dim}."
                )
            if isinstance(manifold, ProductManifold) and manifold.total_dim != dim:
                raise ValueError(
                    f"Component {idx} nested ProductManifold has total_dim={manifold.total_dim}, "
                    f"which does not match declared dim={dim}."
                )
            manifolds.append(manifold)
            dims.append(dim)

        self.manifolds = nn.ModuleList(manifolds)
        self.dims: Tuple[int, ...] = tuple(dims)
        self.total_dim: int = sum(dims)

    def _iter_manifolds(self) -> Iterator[Manifold]:
        if len(self.manifolds) != len(self.dims):
            raise ValueError(
                f"Expected {len(self.dims)} factor manifolds, found {len(self.manifolds)}."
            )
        for m in self.manifolds:
            yield cast(Manifold, m)

    def _split(self, x: Tensor) -> Tuple[Tensor, ...]:
        if x.ndim < 1 or x.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected tensor with last dimension {self.total_dim}, got shape {tuple(x.shape)}."
            )
        return torch.split(x, list(self.dims), dim=-1)

    def _split_pair(
        self, a: Tensor, b: Tensor
    ) -> Tuple[Tuple[Tensor, ...], Tuple[Tensor, ...]]:
        if a.ndim < 1 or a.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected tensor with last dimension {self.total_dim}, got shape {tuple(a.shape)}."
            )
        if b.ndim < 1 or b.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected tensor with last dimension {self.total_dim}, got shape {tuple(b.shape)}."
            )
        a_b, b_b = torch.broadcast_tensors(a, b)
        split_sizes = list(self.dims)
        return (
            torch.split(a_b, split_sizes, dim=-1),
            torch.split(b_b, split_sizes, dim=-1),
        )

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the product exponential map component-wise.

        Args:
            x (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            u (Tensor): Tangent vector at ``x`` with shape ``(..., total_dim)``.

        Returns:
            Tensor: Transported point on the product manifold.
        """
        xs, us = self._split_pair(x, u)
        return torch.cat(
            [m.expmap(xi, ui) for m, xi, ui in zip(self._iter_manifolds(), xs, us)],
            dim=-1,
        )

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Compute the product logarithmic map component-wise.

        Args:
            x (Tensor): Base point on the product manifold with shape ``(..., total_dim)``.
            y (Tensor): Target point on the product manifold with shape ``(..., total_dim)``.

        Returns:
            Tensor: Tangent vector at ``x`` pointing toward ``y``.
        """
        xs, ys = self._split_pair(x, y)
        return torch.cat(
            [m.logmap(xi, yi) for m, xi, yi in zip(self._iter_manifolds(), xs, ys)],
            dim=-1,
        )

    def projx(self, x: Tensor) -> Tensor:
        """Project a point onto the product manifold component-wise.

        Args:
            x (Tensor): Ambient tensor with shape ``(..., total_dim)``.

        Returns:
            Tensor: Projected point on the product manifold.
        """
        xs = self._split(x)
        return torch.cat(
            [m.projx(xi) for m, xi in zip(self._iter_manifolds(), xs)], dim=-1
        )

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project a vector onto the product tangent space at ``x`` component-wise.

        Args:
            x (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            u (Tensor): Ambient vector with shape ``(..., total_dim)``.

        Returns:
            Tensor: Projected tangent vector at ``x``.
        """
        xs, us = self._split_pair(x, u)
        return torch.cat(
            [m.proju(xi, ui) for m, xi, ui in zip(self._iter_manifolds(), xs, us)],
            dim=-1,
        )

    @staticmethod
    @_mark_dynamo_constant
    def _class_uses_custom_dist(cls: type) -> bool:
        if (
            cls.dist is Manifold.dist  # type: ignore[attr-defined]
            or cls.dist is Euclidean.dist  # type: ignore[attr-defined]
            or cls.dist is Sphere.dist  # type: ignore[attr-defined]
            or cls.dist is SO3.dist  # type: ignore[attr-defined]
            or cls.dist is PoincareBall.dist  # type: ignore[attr-defined]
            or cls.dist is ProductManifold.dist  # type: ignore[attr-defined]
        ):
            return False
        return (
            cls._dist_components is Manifold._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is Euclidean._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is FlatTorus._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is Sphere._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is SO3._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is PoincareBall._dist_components  # type: ignore[attr-defined]
            or cls._dist_components is ProductManifold._dist_components  # type: ignore[attr-defined]
        )

    @staticmethod
    def _uses_custom_dist(manifold: Manifold) -> bool:
        if (
            isinstance(manifold, (SO3, PoincareBall))
            and manifold._dist_override_version
            and manifold._custom_dist is not None
        ):
            return True
        return ProductManifold._class_uses_custom_dist(type(manifold))

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        both_float = x.is_floating_point() and y.is_floating_point()
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64 or not both_float
            else torch.float32
        )
        xs, ys = self._split_pair(x, y)
        parts = []
        for m, xi, yi in zip(self._iter_manifolds(), xs, ys):
            if self._uses_custom_dist(m):
                # Honor custom dist() overrides (including subclasses of built-ins
                # like Euclidean or Sphere) when no matching _dist_components exists.
                part = m.dist(
                    xi.to(dtype=acc_dtype) if both_float else xi,
                    yi.to(dtype=acc_dtype) if both_float else yi,
                    keepdim=True,
                )
            else:
                part = m._dist_components(
                    xi.to(dtype=acc_dtype) if both_float else xi,
                    yi.to(dtype=acc_dtype) if both_float else yi,
                )
            parts.append(part.to(dtype=acc_dtype))
        return torch.cat(parts, dim=-1)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute the product geodesic distance :math:`\sqrt{\sum_i d_i(x_i, y_i)^2}`.

        Combines smooth factor distance components before applying a single outer
        L2 norm so cut-locus points (such as antipodes on :class:`Sphere`) retain
        exact geodesic distances and partial-coincidence second derivatives stay
        intact.

        Args:
            x (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            y (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            keepdim (bool): Whether to keep the reduced last dimension of size 1.
                Defaults to False.

        Returns:
            Tensor: Product geodesic distances with promoted floating-point dtype.
        """
        out_dtype = _promoted_float_dtype(x, y)
        components = self._dist_components(x, y)
        return _safe_l2_norm(components, keepdim=keepdim).to(dtype=out_dtype)

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Compute the scheduled geodesic point and velocity component-wise.

        Args:
            x_0 (Tensor): Source point with shape ``(..., total_dim)``.
            x_1 (Tensor): Target point with shape ``(..., total_dim)``.
            alpha_t (Tensor): Scalar-per-point schedule value (0-D or trailing
                dimension 1, broadcastable to the common endpoint ``[..., :1]``
                shape without expanding point axes).
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative (0-D or
                trailing dimension 1, broadcastable to the common endpoint
                ``[..., :1]`` shape without expanding point axes).

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` with shapes matching the
            common broadcast shape of ``x_0`` and ``x_1``.
        """
        if type(self) is not ProductManifold:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        xs, ys = self._split_pair(x_0, x_1)
        pairs = [
            m.geodesic_and_velocity(xi, yi, alpha_t, d_alpha_t)
            for m, xi, yi in zip(self._iter_manifolds(), xs, ys)
        ]
        return (
            torch.cat([p[0] for p in pairs], dim=-1),
            torch.cat([p[1] for p in pairs], dim=-1),
        )
