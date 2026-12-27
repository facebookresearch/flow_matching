# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import types
from typing import Any, cast, Iterator, List, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _is_compiling,
    _promoted_float_dtype,
    _safe_l2_norm,
    Euclidean,
    Manifold,
)
from flow_matching.utils.manifolds.poincare import PoincareBall
from flow_matching.utils.manifolds.so3 import (
    _mark_dynamo_constant,
    _TORCH_MAJOR_MINOR,
    SO3,
)
from flow_matching.utils.manifolds.sphere import Sphere
from flow_matching.utils.manifolds.torus import FlatTorus

_BATCHABLE_BUILTINS = (Euclidean, FlatTorus, Sphere, SO3, PoincareBall)
_MAX_BATCHED_RUN_COUNT = 8
_INSTANCE_STATE_ATTRS = frozenset(("_c", "_sqrt_c"))
_MANIFOLD_ATTRS = frozenset(
    name
    for cls in (*_BATCHABLE_BUILTINS, Manifold)
    for name in cls.__dict__
    if not (name.startswith("__") and name.endswith("__"))
    and name not in _INSTANCE_STATE_ATTRS
)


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

    _has_instance_expmap: bool = False
    _has_instance_logmap: bool = False
    _has_instance_dist: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "expmap":
            object.__setattr__(self, "_has_instance_expmap", True)
        elif name == "logmap":
            object.__setattr__(self, "_has_instance_logmap", True)
        elif name == "dist":
            object.__setattr__(self, "_has_instance_dist", True)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "expmap" and "_has_instance_expmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_expmap")
        elif name == "logmap" and "_has_instance_logmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_logmap")
        elif name == "dist" and "_has_instance_dist" in self.__dict__:
            object.__delattr__(self, "_has_instance_dist")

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

    @staticmethod
    def _is_batchable_builtin(manifold: Manifold) -> bool:
        if _is_compiling():
            # Avoid inspecting nn.Module.__dict__ inside torch.compile (unsupported
            # by Dynamo on PyTorch 2.1 and guard emission on PyTorch 2.6) while
            # preserving exact dispatch semantics for overrides and subclasses.
            return False
        return type(manifold) in _BATCHABLE_BUILTINS and _MANIFOLD_ATTRS.isdisjoint(
            manifold.__dict__
        )

    def _iter_manifolds(self) -> Iterator[Manifold]:
        if len(self.manifolds) != len(self.dims):
            raise ValueError(
                f"Expected {len(self.dims)} factor manifolds, found {len(self.manifolds)}."
            )
        for m in self.manifolds:
            yield cast(Manifold, m)

    def _factor_runs(self) -> List[Tuple[Manifold, int, int, int]]:
        runs: List[Tuple[Manifold, int, int, int]] = []
        for m, d in zip(self._iter_manifolds(), self.dims):
            if runs:
                prev_m, prev_width, prev_count, prev_dim = runs[-1]
                if (
                    type(prev_m) is type(m)
                    and self._is_batchable_builtin(prev_m)
                    and self._is_batchable_builtin(m)
                ):
                    if type(m) is Sphere:
                        if prev_dim == d and prev_count < _MAX_BATCHED_RUN_COUNT:
                            runs[-1] = (prev_m, prev_width + d, prev_count + 1, d)
                            continue
                    elif type(m) is SO3:
                        if prev_dim == d == 9 and prev_count < _MAX_BATCHED_RUN_COUNT:
                            runs[-1] = (prev_m, prev_width + d, prev_count + 1, d)
                            continue
                    elif type(m) is PoincareBall:
                        if (
                            prev_dim == d
                            and isinstance(prev_m, PoincareBall)
                            and prev_m._c == m._c
                            and prev_m._sqrt_c == m._sqrt_c
                            and prev_count < _MAX_BATCHED_RUN_COUNT
                        ):
                            runs[-1] = (prev_m, prev_width + d, prev_count + 1, d)
                            continue
                    else:
                        # Euclidean and FlatTorus operations are coordinate-wise.
                        merged_width = prev_width + d
                        runs[-1] = (prev_m, merged_width, 1, merged_width)
                        continue
            runs.append((m, d, 1, d))
        return runs

    def _validate_last_dim(self, x: Tensor) -> None:
        if x.ndim < 1 or x.shape[-1] != self.total_dim:
            raise ValueError(
                f"Expected tensor with last dimension {self.total_dim}, got shape {tuple(x.shape)}."
            )

    def _split_for_runs(
        self, x: Tensor, runs: List[Tuple[Manifold, int, int, int]]
    ) -> Tuple[Tensor, ...]:
        self._validate_last_dim(x)
        if len(runs) == 1:
            return (x,)
        return torch.split(x, [width for _, width, _, _ in runs], dim=-1)

    def _split_pair(
        self, a: Tensor, b: Tensor
    ) -> Tuple[Tuple[Tensor, ...], Tuple[Tensor, ...]]:
        per_factor = [(m, d, 1, d) for m, d in zip(self._iter_manifolds(), self.dims)]
        return self._split_pair_for_runs(a, b, per_factor)

    def _split_pair_for_runs(
        self, a: Tensor, b: Tensor, runs: List[Tuple[Manifold, int, int, int]]
    ) -> Tuple[Tuple[Tensor, ...], Tuple[Tensor, ...]]:
        self._validate_last_dim(a)
        self._validate_last_dim(b)
        a_b, b_b = torch.broadcast_tensors(a, b)
        if len(runs) == 1:
            return (a_b,), (b_b,)
        split_sizes = [width for _, width, _, _ in runs]
        return (
            torch.split(a_b, split_sizes, dim=-1),
            torch.split(b_b, split_sizes, dim=-1),
        )

    def _apply_binary_runs(self, a: Tensor, b: Tensor, method: str) -> Tensor:
        runs = self._factor_runs()
        xs, ys = self._split_pair_for_runs(a, b, runs)
        outs = []
        for (m, _, count, factor_dim), xi, yi in zip(runs, xs, ys):
            fn = getattr(m, method)
            if count > 1:
                out = fn(
                    xi.unflatten(-1, (count, factor_dim)),
                    yi.unflatten(-1, (count, factor_dim)),
                ).flatten(-2)
            else:
                out = fn(xi, yi)
            outs.append(out)
        return torch.cat(outs, dim=-1)

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Compute the product exponential map component-wise.

        Args:
            x (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            u (Tensor): Tangent vector at ``x`` with shape ``(..., total_dim)``.

        Returns:
            Tensor: Transported point on the product manifold.
        """
        return self._apply_binary_runs(x, u, "expmap")

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Compute the product logarithmic map component-wise.

        Args:
            x (Tensor): Base point on the product manifold with shape ``(..., total_dim)``.
            y (Tensor): Target point on the product manifold with shape ``(..., total_dim)``.

        Returns:
            Tensor: Tangent vector at ``x`` pointing toward ``y``.
        """
        return self._apply_binary_runs(x, y, "logmap")

    def projx(self, x: Tensor) -> Tensor:
        """Project a point onto the product manifold component-wise.

        Args:
            x (Tensor): Ambient tensor with shape ``(..., total_dim)``.

        Returns:
            Tensor: Projected point on the product manifold.
        """
        runs = self._factor_runs()
        xs = self._split_for_runs(x, runs)
        outs = []
        for (m, _, count, factor_dim), xi in zip(runs, xs):
            if count > 1:
                out = m.projx(xi.unflatten(-1, (count, factor_dim))).flatten(-2)
            else:
                out = m.projx(xi)
            outs.append(out)
        return torch.cat(outs, dim=-1)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project a vector onto the product tangent space at ``x`` component-wise.

        Args:
            x (Tensor): Point on the product manifold with shape ``(..., total_dim)``.
            u (Tensor): Ambient vector with shape ``(..., total_dim)``.

        Returns:
            Tensor: Projected tangent vector at ``x``.
        """
        return self._apply_binary_runs(x, u, "proju")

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
        if (
            isinstance(manifold, (ProductManifold, Sphere, FlatTorus))
            and manifold._has_instance_dist
        ):
            return True
        # A plain function or lambda assigned on the instance (traceable on PyTorch 2.1+).
        if not isinstance(manifold.dist, types.MethodType):
            return True
        # Any other instance override (e.g. types.MethodType(fn, manifold)). TorchDynamo
        # before 2.4 cannot read ``__dict__``, so there it is only checked in eager mode.
        if (_TORCH_MAJOR_MINOR >= (2, 4) or not _is_compiling()) and (
            "dist" in manifold.__dict__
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
        runs = self._factor_runs()
        xs, ys = self._split_pair_for_runs(x, y, runs)
        parts = []
        for (m, _, count, factor_dim), xi, yi in zip(runs, xs, ys):
            xi_in = xi.to(dtype=acc_dtype) if both_float else xi
            yi_in = yi.to(dtype=acc_dtype) if both_float else yi
            if count > 1:
                part = m._dist_components(
                    xi_in.unflatten(-1, (count, factor_dim)),
                    yi_in.unflatten(-1, (count, factor_dim)),
                ).flatten(-2)
            elif self._uses_custom_dist(m):
                # Honor custom dist() overrides (including subclasses of built-ins
                # like Euclidean or Sphere) when no matching _dist_components exists.
                part = m.dist(xi_in, yi_in, keepdim=True)
            else:
                part = m._dist_components(xi_in, yi_in)
            parts.append(part.to(dtype=acc_dtype))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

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

        Note:
            Pre-installed instance-level ``dist`` overrides using plain
            functions or lambdas are used in eager and compiled calls on
            PyTorch 2.1+. Pre-installed bound ``types.MethodType`` overrides
            compile on PyTorch 2.1+ for ``Sphere``, ``FlatTorus``, ``SO3``,
            ``PoincareBall``, and nested ``ProductManifold`` factors, and on
            PyTorch 2.4+ for ``Euclidean`` and custom factors (on PyTorch
            2.1–2.3, compiled calls ignore ``types.MethodType`` overrides on
            ``Euclidean`` factors and return the built-in distance). After
            setting, replacing, or deleting an override on an already compiled
            function, call ``torch._dynamo.reset()`` on PyTorch 2.1–2.3 (and on
            PyTorch 2.4–2.5 for ``Euclidean`` and custom factors, or when
            replacing one bound ``types.MethodType`` override with another on
            PyTorch 2.5–2.11).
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
        if (
            type(self) is not ProductManifold
            or self._has_instance_expmap
            or self._has_instance_logmap
        ):
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        runs = self._factor_runs()
        xs, ys = self._split_pair_for_runs(x_0, x_1, runs)
        alpha_batched = alpha_t.unsqueeze(-2) if alpha_t.ndim > 0 else alpha_t
        d_alpha_batched = d_alpha_t.unsqueeze(-2) if d_alpha_t.ndim > 0 else d_alpha_t
        xs_out = []
        dxs_out = []
        for (m, _, count, factor_dim), xi, yi in zip(runs, xs, ys):
            if count > 1:
                xt_b, dxt_b = m.geodesic_and_velocity(
                    xi.unflatten(-1, (count, factor_dim)),
                    yi.unflatten(-1, (count, factor_dim)),
                    alpha_batched,
                    d_alpha_batched,
                )
                xs_out.append(xt_b.flatten(-2))
                dxs_out.append(dxt_b.flatten(-2))
            else:
                xt_i, dxt_i = m.geodesic_and_velocity(xi, yi, alpha_t, d_alpha_t)
                xs_out.append(xt_i)
                dxs_out.append(dxt_i)
        return torch.cat(xs_out, dim=-1), torch.cat(dxs_out, dim=-1)
