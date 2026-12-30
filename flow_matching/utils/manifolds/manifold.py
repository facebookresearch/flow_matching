# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import abc
import sys
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.func import jvp, vmap

_COMPILER_IS_COMPILING: Optional[Callable[[], bool]] = getattr(
    getattr(torch, "compiler", None), "is_compiling", None
)


def _is_compiling() -> bool:
    if _COMPILER_IS_COMPILING is not None:
        return bool(_COMPILER_IS_COMPILING())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


def _split_int_exact(z: Tensor) -> tuple[Tensor, Tensor]:
    """Split any integer tensor into exact float64 (hi, lo) parts with hi + lo == z."""
    if hasattr(torch, "uint64") and z.dtype == torch.uint64:
        s = z.to(dtype=torch.int64)
        exact = (s >= 0) & (s <= (1 << 53))
        s_hi_i = (s >> 11) << 11
        hi_big = s_hi_i.to(dtype=torch.float64)
        hi_big = torch.where(s < 0, hi_big + float(1 << 64), hi_big)
        lo_big = (s - s_hi_i).to(dtype=torch.float64)
        hi_exact = s.to(dtype=torch.float64)
        return (
            torch.where(exact, hi_exact, hi_big),
            torch.where(exact, torch.zeros_like(hi_exact), lo_big),
        )
    z_i = z.to(dtype=torch.int64)
    exact = (z_i >= -(1 << 53)) & (z_i <= (1 << 53))
    z_hi_i = (z_i >> 11) << 11
    hi_exact = z_i.to(dtype=torch.float64)
    return (
        torch.where(exact, hi_exact, z_hi_i.to(dtype=torch.float64)),
        torch.where(
            exact, torch.zeros_like(hi_exact), (z_i - z_hi_i).to(dtype=torch.float64)
        ),
    )


def _exact_int_diff_to_float64(x: Tensor, y: Tensor) -> Tensor:
    """Compute exact (y - x) in float64 for any pair of integer tensors."""
    x_hi, x_lo = _split_int_exact(x)
    y_hi, y_lo = _split_int_exact(y)
    return (y_hi - x_hi) + (y_lo - x_lo)


def _exact_mixed_diff_to_float64(x: Tensor, y: Tensor) -> Tensor:
    """Compute (y - x) in float64 preserving 64-bit integer low bits and float grads."""
    if not x.is_floating_point():
        x_hi, x_lo = _split_int_exact(x)
        return (y.to(dtype=torch.float64) - x_hi) - x_lo
    y_hi, y_lo = _split_int_exact(y)
    return (y_hi - x.to(dtype=torch.float64)) + y_lo


def _exact_diff_to_float64(x: Tensor, y: Tensor) -> Tensor:
    """Compute exact (y - x) in float64 for integer-pair or mixed int/float inputs."""
    if not x.is_floating_point() and not y.is_floating_point():
        return _exact_int_diff_to_float64(x, y)
    return _exact_mixed_diff_to_float64(x, y)


def _promote_float_dtypes(dx: torch.dtype, dy: torch.dtype) -> torch.dtype:
    """Pure-Python real-to-float dtype promotion (avoids torch.promote_types Dynamo breaks)."""
    if dx.is_complex or dy.is_complex:
        raise TypeError("Manifold operations do not support complex tensors.")
    if dx == dy:
        return dx if dx.is_floating_point else torch.get_default_dtype()
    if not dx.is_floating_point and not dy.is_floating_point:
        return torch.get_default_dtype()
    if not dx.is_floating_point:
        return dy
    if not dy.is_floating_point:
        return dx
    if dx == torch.float64 or dy == torch.float64:
        return torch.float64
    return torch.float32


def _promoted_float_dtype(x: Tensor, y: Tensor) -> torch.dtype:
    """Pure-Python real-to-float dtype promotion for two tensors."""
    return _promote_float_dtypes(x.dtype, y.dtype)


def _is_jit_tracing() -> bool:
    fn = getattr(torch.jit, "is_tracing", None)
    return bool(fn()) if callable(fn) else False


def _is_proxy_tracing() -> bool:
    """Return True inside ``make_fx`` proxy tracing (real, fake, or symbolic) without eager imports."""
    # Pre-dispatch make_fx tracing on PyTorch 2.1-2.4 keeps its proxy mode off the
    # regular mode stack; its dispatch key is in the thread-local include set.
    # The PyTorch 2.1 type stubs do not declare DispatchKey.PreDispatch.
    pre_dispatch_key = getattr(torch._C.DispatchKey, "PreDispatch", None)
    if pre_dispatch_key is not None and (
        torch._C._dispatch_tls_is_dispatch_key_included(pre_dispatch_key)
    ):
        return True
    pt = sys.modules.get("torch.fx.experimental.proxy_tensor")
    if pt is not None:
        get_mode = getattr(pt, "get_proxy_mode", None) or getattr(
            pt, "get_innermost_proxy_mode", None
        )
        if callable(get_mode):
            return get_mode() is not None
    pd = getattr(getattr(torch, "utils", None), "_python_dispatch", None)
    get_stack = (
        getattr(pd, "_get_current_dispatch_mode_stack", None)
        if pd is not None
        else None
    )
    modes = get_stack() if callable(get_stack) else ()
    return any("ProxyTorchDispatchMode" in type(m).__name__ for m in modes)


def _can_cpu_data_branch(x: Tensor, *others: Tensor) -> bool:
    """Return True only for plain eager CPU tensors outside compile/JIT/proxy/functorch."""
    if _is_compiling() or x.device.type != "cpu" or type(x) is not Tensor:
        return False
    if _is_jit_tracing() or _is_proxy_tracing():
        return False
    is_ft = torch._C._functorch.is_functorch_wrapped_tensor
    if is_ft(x):
        return False
    for t in others:
        if type(t) is not Tensor or is_ft(t):
            return False
    return True


def _all_finite_eager(u: Tensor) -> bool:
    """Return True if every entry of the data-branch displacement ``u`` is finite.

    A finite sum implies finite entries. Returns False when ``u`` is not a plain
    tensor (for example under ``FakeTensorMode`` with real inputs).
    """
    if type(u) is not Tensor:
        return False
    with torch.no_grad():
        return bool(torch.isfinite(u.sum()))


def _promoted_geodesic_dtype(
    x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
) -> torch.dtype:
    """Promote endpoints and geodesic coefficients to a shared floating dtype."""
    d_x = _promoted_float_dtype(x_0, x_1)
    d_a = _promoted_float_dtype(alpha_t, d_alpha_t)
    if d_x == torch.float64 or d_a == torch.float64:
        return torch.float64
    return d_x if d_x == d_a else torch.float32


def _safe_l2_norm_in_dtype(
    v: Tensor, work_dtype: torch.dtype, *, keepdim: bool = False
) -> Tensor:
    orig_dtype = v.dtype
    if v.shape[-1] == 0:
        return v.sum(dim=-1, keepdim=keepdim)
    v_w = v.to(dtype=work_dtype) if orig_dtype != work_dtype else v
    has_nan = torch.isnan(v_w).any(dim=-1, keepdim=True)
    is_inf_row = torch.isinf(v_w).any(dim=-1, keepdim=True) & ~has_nan
    finite_row = ~(has_nan | is_inf_row)
    safe_v = torch.where(finite_row, v_w, torch.zeros_like(v_w))

    max_abs = safe_v.abs().amax(dim=-1, keepdim=True)
    huge_thresh = 1e150 if work_dtype == torch.float64 else 1e18
    tiny_thresh = 1e-150 if work_dtype == torch.float64 else 1e-18
    sqrt_dim = v_w.shape[-1] ** 0.5
    is_huge = max_abs > (huge_thresh / sqrt_dim)
    is_tiny = (max_abs > 0) & (max_abs < tiny_thresh)
    dim_scale = sqrt_dim / huge_thresh
    max_det = max_abs.detach()
    safe_huge_sqrt = torch.maximum(
        torch.sqrt(torch.where(is_huge, max_det, torch.ones_like(max_abs))),
        max_det * dim_scale,
    )
    safe_scale = torch.where(
        is_huge,
        safe_huge_sqrt,
        torch.where(is_tiny, max_det, torch.ones_like(max_abs)),
    )
    scaled = safe_v / safe_scale
    sq = scaled.square().sum(dim=-1, keepdim=keepdim)
    scale_out = safe_scale if keepdim else safe_scale.squeeze(-1)
    has_nan_out = has_nan if keepdim else has_nan.squeeze(-1)
    is_inf_out = is_inf_row if keepdim else is_inf_row.squeeze(-1)
    has_sq = sq > 0
    safe_sq = torch.where(has_sq, sq, torch.ones_like(sq))
    finite_norm = torch.where(
        has_sq, scale_out * torch.sqrt(safe_sq), torch.zeros_like(sq)
    )
    out = torch.where(
        is_inf_out, torch.full_like(finite_norm, float("inf")), finite_norm
    )
    out = torch.where(has_nan_out, torch.full_like(out, float("nan")), out)
    return out.to(dtype=orig_dtype) if orig_dtype != work_dtype else out


def _safe_l2_norm(v: Tensor, *, keepdim: bool = False) -> Tensor:
    """Overflow-, underflow-, and zero-gradient-safe L2 norm along the last axis.

    Uses pure PyTorch ops (compatible with ``torch.func`` transforms and
    ``torch.compile(..., fullgraph=True)``) in ``float64`` (falling back to
    ``float32`` on MPS for non-float64 inputs). Width-aware ``sqrt(max_abs)``
    scaling keeps both forward squaring and quadratic-loss backward products
    finite across wide vectors, while non-finite rows are sanitized before
    division so unselected ``inf``/``NaN`` batch rows never leak ``NaN`` grads.
    """
    work_dtype = (
        torch.float64
        if (v.dtype == torch.float64 or v.device.type != "mps")
        else torch.float32
    )
    return _safe_l2_norm_in_dtype(v, work_dtype, keepdim=keepdim)


class Manifold(nn.Module, metaclass=abc.ABCMeta):
    """A manifold class that contains projection operations and logarithm and exponential maps."""

    @abc.abstractmethod
    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        r"""Computes exponential map :math:`\exp_x(u)`.

        Args:
            x (Tensor): point on the manifold
            u (Tensor): tangent vector at point :math:`x`

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: transported point
        """
        raise NotImplementedError

    @abc.abstractmethod
    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        r"""Computes logarithmic map :math:`\log_x(y)`.

        Args:
            x (Tensor): point on the manifold
            y (Tensor): point on the manifold

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: tangent vector at point :math:`x`
        """
        raise NotImplementedError

    @abc.abstractmethod
    def projx(self, x: Tensor) -> Tensor:
        """Project point :math:`x` on the manifold.

        Args:
            x (Tensor): point to be projected

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: projected point on the manifold
        """
        raise NotImplementedError

    @abc.abstractmethod
    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project vector :math:`u` on a tangent space for :math:`x`.

        Args:
            x (Tensor): point on the manifold
            u (Tensor): vector to be projected

        Raises:
            NotImplementedError: if not implemented

        Returns:
            Tensor: projected tangent vector
        """
        raise NotImplementedError

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64
            or not (x.is_floating_point() and y.is_floating_point())
            else torch.float32
        )
        x_acc, y_acc = torch.broadcast_tensors(  # type: ignore[no-untyped-call]
            x.to(dtype=acc_dtype), y.to(dtype=acc_dtype)
        )
        non_finite = (~torch.isfinite(x_acc)).any(dim=-1, keepdim=True) | (
            ~torch.isfinite(y_acc)
        ).any(dim=-1, keepdim=True)
        safe_x = torch.where(torch.isfinite(x_acc), x_acc, torch.ones_like(x_acc))
        safe_y = torch.where(non_finite, safe_x, y_acc)
        u = self.logmap(safe_x, safe_y)
        return torch.where(non_finite, torch.full_like(u, float("nan")), u)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute geodesic distance :math:`d(x, y)` on the manifold.

        The default implementation computes the ambient L2 norm
        :math:`\|\log_x(y)\|_2` (exact for manifolds equipped with the metric
        induced by the ambient inner product) in at least ``float32`` precision
        with finite gradients at ``x == y``. Subclasses with a non-ambient metric
        or a non-unique logarithmic map on a cut locus (such as :class:`Sphere`
        or :class:`ProductManifold`) should override this method.

        Args:
            x (Tensor): Point on the manifold with shape ``(..., D)``.
            y (Tensor): Point on the manifold with shape ``(..., D)``.
            keepdim (bool): Whether to keep the reduced last dimension of size 1.
                Defaults to False.

        Returns:
            Tensor: Geodesic distances with promoted floating-point dtype.
        """
        out_dtype = _promoted_float_dtype(x, y)
        both_float = x.is_floating_point() and y.is_floating_point()
        acc_dtype = (
            torch.float64
            if out_dtype == torch.float64 or not both_float
            else torch.float32
        )
        if (
            not both_float
            and type(self)._dist_components is not Manifold._dist_components
        ):
            components = self._dist_components(x, y)
        else:
            x_acc = x.to(dtype=acc_dtype)
            y_acc = y.to(dtype=acc_dtype)
            components = self._dist_components(x_acc, y_acc)
        return _safe_l2_norm(components, keepdim=keepdim).to(dtype=out_dtype)

    @staticmethod
    def _validate_geodesic_coefficients(
        x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> None:
        point_shape = torch.broadcast_shapes(  # type: ignore[no-untyped-call]
            x_0.shape, x_1.shape
        )
        coeff_target = (*point_shape[:-1], 1) if len(point_shape) > 0 else ()
        for name, coeff in (("alpha_t", alpha_t), ("d_alpha_t", d_alpha_t)):
            if coeff.ndim > 0 and coeff.shape[-1] != 1:
                raise ValueError(
                    f"{name} must be a scalar per manifold point (0-D or trailing "
                    f"dimension 1), got shape {tuple(coeff.shape)}."
                )
            try:
                merged = torch.broadcast_shapes(  # type: ignore[no-untyped-call]
                    coeff_target, coeff.shape
                )
            except RuntimeError as exc:
                raise ValueError(
                    f"{name} with shape {tuple(coeff.shape)} cannot broadcast to "
                    f"manifold point shape {tuple(coeff_target)}."
                ) from exc
            if merged != coeff_target:
                raise ValueError(
                    f"{name} with shape {tuple(coeff.shape)} must broadcast to "
                    f"manifold point shape {tuple(coeff_target)} without expanding "
                    f"point axes (would expand to {tuple(merged)})."
                )

    def _build_geodesic_endpoints(
        self, start_point: Tensor, end_point: Tensor
    ) -> Optional[Tensor]:
        """Return a deferred float64 displacement for geodesic(), or None to use logmap."""
        return None

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        r"""Compute the scheduled geodesic point and its time derivative.

        Evaluates :math:`x_t = \exp_{x_0}(\alpha_t \log_{x_0}(x_1))` and
        :math:`\dot{x}_t = \frac{d}{dt} x_t` using ``torch.func.jvp``
        (mapped per example with ``torch.func.vmap`` for batched inputs)
        by default. Subclasses may override this method with closed-form formulas.

        Args:
            x_0 (Tensor): Source point on the manifold.
            x_1 (Tensor): Target point on the manifold.
            alpha_t (Tensor): Scalar-per-point schedule value (0-D or trailing
                dimension 1, broadcastable to the common endpoint ``[..., :1]``
                shape without expanding point axes).
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative (0-D or
                trailing dimension 1, broadcastable to the common endpoint
                ``[..., :1]`` shape without expanding point axes).

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` with shapes matching the
            common broadcast shape of ``x_0`` and ``x_1``.

        Note:
            Raises ``ValueError`` if ``alpha_t`` or ``d_alpha_t`` is not a
            scalar per manifold point or does not broadcast cleanly to the
            point batch shape. Calling the default ``torch.func.vmap`` + ``jvp``
            fallback under ``torch.compile`` requires PyTorch ``>= 2.4``
            (``>= 2.8`` inside ``torch.inference_mode()``).
        """
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        if not _is_compiling() and torch.is_inference_mode_enabled():
            # Older PyTorch releases drop forward-AD tangents inside
            # inference_mode; exit inference_mode under no_grad and clone
            # inference tensors as normal tensors before calling jvp.
            with torch.inference_mode(False), torch.no_grad():
                return self._jvp_geodesic_and_velocity(
                    x_0.clone(), x_1.clone(), alpha_t.clone(), d_alpha_t.clone()
                )
        return self._jvp_geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)

    def _jvp_geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        x_0_b, x_1_b = torch.broadcast_tensors(  # type: ignore[no-untyped-call]
            x_0, x_1
        )
        common_dtype = _promoted_float_dtype(alpha_t, d_alpha_t)
        alpha_b, d_alpha_b = torch.broadcast_tensors(  # type: ignore[no-untyped-call]
            alpha_t.to(dtype=common_dtype), d_alpha_t.to(dtype=common_dtype)
        )

        def _jvp_single(
            x0_i: Tensor, x1_i: Tensor, a_i: Tensor, da_i: Tensor
        ) -> Tuple[Tensor, Tensor]:
            shooting = self.logmap(x0_i, x1_i)
            # Clone primal so stride-0 / expanded views can carry jvp tangents.
            jvp_out = jvp(
                lambda a: self.expmap(x0_i, a * shooting),
                (a_i.clone(),),
                (da_i,),
            )
            return jvp_out[0], jvp_out[1]

        # Run custom manifolds per example via vmap so implementations that
        # reduce over all axes (e.g., u.norm() without dim=-1) never mix batch items.
        if x_0_b.ndim >= 2 and x_0_b.shape[0] > 0:
            if alpha_b.ndim < x_0_b.ndim:
                return vmap(_jvp_single, in_dims=(0, 0, None, None))(
                    x_0_b, x_1_b, alpha_b, d_alpha_b
                )
            if alpha_b.ndim == x_0_b.ndim and alpha_b.shape[0] == 1:
                return vmap(_jvp_single, in_dims=(0, 0, None, None))(
                    x_0_b, x_1_b, alpha_b.squeeze(0), d_alpha_b.squeeze(0)
                )
            return vmap(_jvp_single)(x_0_b, x_1_b, alpha_b, d_alpha_b)
        return _jvp_single(x_0_b, x_1_b, alpha_b, d_alpha_b)


class _TrackedOverrideMixin:
    """Track one instance-level attribute override via Dynamo-guardable attributes.

    Subclasses set ``_TRACKED_ATTR`` to the attribute name to watch and either:
    - ``_TRACKED_FLAG`` for a boolean override flag (e.g. ``Euclidean.logmap``), or
    - ``_TRACKED_VALUE`` and ``_TRACKED_VERSION`` for value + version tracking
      (e.g. ``SO3.dist`` / ``PoincareBall.dist``), which also invalidates
      TorchDynamo guards when an instance override is replaced by a different
      callable.
    """

    _TRACKED_ATTR: str = ""
    _TRACKED_FLAG: str = ""
    _TRACKED_VALUE: str = ""
    _TRACKED_VERSION: str = ""

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == self._TRACKED_ATTR:
            if self._TRACKED_FLAG:
                object.__setattr__(self, self._TRACKED_FLAG, True)
            if self._TRACKED_VALUE:
                object.__setattr__(self, self._TRACKED_VALUE, value)
            if self._TRACKED_VERSION:
                object.__setattr__(
                    self,
                    self._TRACKED_VERSION,
                    int(self.__dict__.get(self._TRACKED_VERSION, 0)) + 1,
                )

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == self._TRACKED_ATTR:
            if self._TRACKED_FLAG and self._TRACKED_FLAG in self.__dict__:
                object.__delattr__(self, self._TRACKED_FLAG)
            if self._TRACKED_VALUE:
                object.__setattr__(self, self._TRACKED_VALUE, None)
            if self._TRACKED_VERSION:
                object.__setattr__(
                    self,
                    self._TRACKED_VERSION,
                    int(self.__dict__.get(self._TRACKED_VERSION, 0)) + 1,
                )


def _euclidean_half_disp(x_0: Tensor, x_1: Tensor) -> Tensor:
    """Return ``(x_1 - x_0) / 2``, which cannot overflow for finite endpoints.

    Halving each endpoint is exact for normal floats, so the result equals the
    correctly rounded ``x_1 - x_0`` times ``0.5`` whenever that difference is finite.
    """
    return torch.add(x_1 * 0.5, x_0, alpha=-0.5)


def _euclidean_interp(
    x_0: Tensor, x_1: Tensor, alpha: Tensor, half_u: Tensor
) -> Tensor:
    """Interpolate ``x_0 -> x_1`` anchored at the nearer endpoint.

    Evaluates ``x_0 + alpha * u`` for ``alpha <= 0.5`` and ``x_1 - (1 - alpha) * u``
    for ``alpha > 0.5`` from ``half_u = u / 2`` (``u = x_1 - x_0``): exact ``x_0`` /
    ``x_1`` endpoints and ``x_0 == x_1`` parity, no overflow on ``0 <= alpha <= 1``
    for finite endpoints, and NaN propagation for every ``alpha``.
    """
    a = alpha.to(dtype=half_u.dtype)
    near_end = a > 0.5
    base = torch.where(near_end, x_1, x_0)
    raw_c = torch.where(near_end, a - 1.0, a)
    big_c = raw_c.abs() > (0.25 * float(torch.finfo(half_u.dtype).max))
    c_first = torch.where(big_c, raw_c, raw_c * 2.0)
    c_post = torch.where(big_c, raw_c.new_full((), 2.0), raw_c.new_ones(()))
    return base + (c_first * half_u) * c_post


def _euclidean_vel(x_0: Tensor, x_1: Tensor, d_alpha: Tensor, half_u: Tensor) -> Tensor:
    """Compute ``d_alpha * (x_1 - x_0)`` with one full-size product.

    Points with ``|d_alpha| <= 0.5`` use ``(2 * d_alpha) * half_u``, which stays
    finite where ``x_1 - x_0`` overflows and whose VJP never exceeds the cotangent.
    Other points use ``d_alpha * (x_1 - x_0)`` (exact VJP for any ``d_alpha``;
    for ``0.5 < |d_alpha| < 1`` with ``|x_1 - x_0| > finfo.max``, velocity remains
    ``+-inf`` as before). For normal values both forms equal the correctly rounded
    ``d_alpha * (x_1 - x_0)``, and only the per-point coefficient selects the form.
    """
    da = d_alpha.to(dtype=half_u.dtype)
    small = da.abs() <= 0.5
    coef = torch.where(small, da * 2.0, da)
    return coef * torch.where(small, half_u, x_1 - x_0)


def _euclidean_interp_and_vel(
    x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
) -> Tuple[Tensor, Tensor]:
    """Compute Euclidean ``(x_t, dx_t)`` using direct ``u = x_1 - x_0`` on eager CPU when finite."""
    # Recorded coefficients keep the halved form: its alpha/d_alpha VJPs have
    # twice the overflow headroom of sum(grad * (x_1 - x_0)).
    coeff_grad = alpha_t.requires_grad or d_alpha_t.requires_grad
    if not (coeff_grad and torch.is_grad_enabled()) and _can_cpu_data_branch(
        x_0, x_1, alpha_t, d_alpha_t
    ):
        u = x_1 - x_0
        if _all_finite_eager(u):
            a = alpha_t.to(dtype=u.dtype)
            da = d_alpha_t.to(dtype=u.dtype)
            near_end = a > 0.5
            if a.numel() == 1:
                if bool(near_end.item()):
                    x_t = x_1 + (a - 1.0) * u
                else:
                    x_t = x_0 + a * u
            else:
                base = torch.where(near_end, x_1, x_0)
                coef = torch.where(near_end, a - 1.0, a)
                x_t = base + coef * u
            return x_t, da * u
    half_u = _euclidean_half_disp(x_0, x_1)
    return (
        _euclidean_interp(x_0, x_1, alpha_t, half_u),
        _euclidean_vel(x_0, x_1, d_alpha_t, half_u),
    )


class Euclidean(_TrackedOverrideMixin, Manifold):
    """The Euclidean manifold.

    Note:
        On PyTorch 2.1–2.3, instantiate ``Euclidean()`` outside a ``torch.compile``
        region rather than constructing it inside the compiled function.
    """

    _TRACKED_ATTR = "logmap"
    _TRACKED_FLAG = "_has_instance_logmap"
    _has_instance_logmap: bool = False
    _has_instance_expmap: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "expmap":
            object.__setattr__(self, "_has_instance_expmap", True)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "expmap" and "_has_instance_expmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_expmap")

    def _has_default_logmap(self) -> bool:
        return type(self).logmap is Euclidean.logmap and not self._has_instance_logmap

    def _has_default_expmap_logmap(self) -> bool:
        return (
            self._has_default_logmap()
            and type(self).expmap is Euclidean.expmap
            and not self._has_instance_expmap
        )

    def _build_geodesic_endpoints(
        self, start_point: Tensor, end_point: Tensor
    ) -> Optional[Tensor]:
        if (
            type(self) is Euclidean
            and self._has_default_logmap()
            and (
                not start_point.is_floating_point() or not end_point.is_floating_point()
            )
        ):
            # Reject complex endpoints eagerly and return an exact float64
            # displacement so geodesic() defers narrowing until t's dtype is known.
            _promoted_float_dtype(start_point, end_point)
            return _exact_diff_to_float64(start_point, end_point)
        return None

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        """Compute the Euclidean exponential map ``x + u``.

        Args:
            x (Tensor): Base point.
            u (Tensor): Tangent displacement vector at ``x``.

        Returns:
            Tensor: Resulting point ``x + u``.
        """
        return x + u

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        """Compute the Euclidean displacement vector ``y - x``.

        Preserves exact integer differences for narrow signed/unsigned integer
        pairs (returning ``int64``), avoids wrap-around for 64-bit integer pairs
        (returning ``float64`` with small differences preserved before ``float64``
        rounding), and rejects complex tensors with ``TypeError``.

        Args:
            x (Tensor): Base point.
            y (Tensor): Target point.

        Returns:
            Tensor: Displacement vector from ``x`` to ``y``.
        """
        if not x.is_floating_point() or not y.is_floating_point():
            out_dtype = _promoted_float_dtype(x, y)
            if not x.is_floating_point() and not y.is_floating_point():
                is_64bit = x.dtype == torch.int64 or y.dtype == torch.int64
                if hasattr(torch, "uint64"):
                    is_64bit = (
                        is_64bit or x.dtype == torch.uint64 or y.dtype == torch.uint64
                    )
                if not is_64bit:
                    # Narrow signed/unsigned integer differences fit exactly in
                    # int64 without wrap-around and retain full precision if later
                    # combined with float64 times in geodesic().
                    return y.to(dtype=torch.int64) - x.to(dtype=torch.int64)
                return _exact_diff_to_float64(x, y)
            return _exact_diff_to_float64(x, y).to(dtype=out_dtype)
        return y - x

    def projx(self, x: Tensor) -> Tensor:
        """Project ``x`` onto Euclidean space (identity map).

        Args:
            x (Tensor): Input tensor.

        Returns:
            Tensor: Unchanged tensor ``x``.
        """
        return x

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project tangent vector ``u`` onto the Euclidean tangent space (identity map).

        Args:
            x (Tensor): Base point.
            u (Tensor): Tangent vector at ``x``.

        Returns:
            Tensor: Unchanged tangent vector ``u``.
        """
        return u

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        if self._has_default_logmap():
            if not x.is_floating_point() or not y.is_floating_point():
                return _exact_diff_to_float64(x, y)
            out_dtype = _promoted_float_dtype(x, y)
            acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
            return y.to(dtype=acc_dtype) - x.to(dtype=acc_dtype)
        return super()._dist_components(x, y)

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute the Euclidean L2 distance :math:`\|y - x\|_2`.

        Args:
            x (Tensor): First point.
            y (Tensor): Second point.
            keepdim (bool): Whether to retain the reduced last dimension of size 1.
                Defaults to ``False``.

        Returns:
            Tensor: Non-negative L2 distances.

        Note:
            Raises ``TypeError`` if ``x`` or ``y`` has a complex dtype.
        """
        out_dtype = _promoted_float_dtype(x, y)
        if self._has_default_logmap() and (
            not x.is_floating_point() or not y.is_floating_point()
        ):
            diff = self._dist_components(x, y)
            return _safe_l2_norm(diff, keepdim=keepdim).to(dtype=out_dtype)
        return super().dist(x, y, keepdim=keepdim)

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        r"""Compute the closed-form Euclidean linear interpolation point and velocity.

        Evaluates :math:`x_t = x_0 + \alpha_t (x_1 - x_0)` and
        :math:`\dot{x}_t = \dot{\alpha}_t (x_1 - x_0)` (delegating to
        ``super().geodesic_and_velocity`` for subclasses or instance
        ``logmap``/``expmap`` overrides).

        Args:
            x_0 (Tensor): Source point.
            x_1 (Tensor): Target point.
            alpha_t (Tensor): Scalar-per-point schedule value.
            d_alpha_t (Tensor): Scalar-per-point schedule time derivative.

        Returns:
            Tuple[Tensor, Tensor]: ``(x_t, dx_t)`` interpolated point and velocity.

        Note:
            Raises ``TypeError`` for complex ``x_0`` or ``x_1`` and
            ``ValueError`` if ``alpha_t`` or ``d_alpha_t`` is not a scalar per
            manifold point or does not broadcast cleanly to the point batch
            shape.
        """
        if type(self) is not Euclidean or not self._has_default_expmap_logmap():
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        # Reject complex coefficients up front (TypeError, matching other built-ins).
        _promoted_float_dtype(alpha_t, d_alpha_t)
        if not x_0.is_floating_point() or not x_1.is_floating_point():
            acc_dtype = _promoted_geodesic_dtype(x_0, x_1, alpha_t, d_alpha_t)
            u = _exact_diff_to_float64(x_0, x_1).to(dtype=acc_dtype)
            x_0_base = x_0.to(dtype=acc_dtype)
            x_1_base = x_1.to(dtype=acc_dtype)
            a_w = alpha_t.to(dtype=acc_dtype)
            x_t = _euclidean_interp(x_0_base, x_1_base, a_w, u * 0.5)
            dx_t = d_alpha_t.to(dtype=acc_dtype) * u
        else:
            pt_dtype = _promoted_float_dtype(x_0, x_1)
            out_x_dtype = (
                _promote_float_dtypes(pt_dtype, alpha_t.dtype)
                if alpha_t.ndim > 0 or pt_dtype == torch.float64
                else pt_dtype
            )
            out_dx_dtype = (
                _promote_float_dtypes(pt_dtype, d_alpha_t.dtype)
                if d_alpha_t.ndim > 0 or pt_dtype == torch.float64
                else pt_dtype
            )
            need_promote = (
                x_0.dtype in (torch.float16, torch.bfloat16)
                or x_1.dtype in (torch.float16, torch.bfloat16)
                or (
                    pt_dtype != torch.float64
                    and (out_x_dtype == torch.float64 or out_dx_dtype == torch.float64)
                )
            )
            if need_promote:
                # Promote before subtracting x_1 - x_0 when endpoints are half precision
                # (preventing fp16 -60000 -> +60000 overflow) or when float64 schedule
                # coefficients widen float32 endpoints (preventing -3e38 -> +3e38 overflow).
                work_dtype = (
                    torch.float64
                    if (out_x_dtype == torch.float64 or out_dx_dtype == torch.float64)
                    else torch.float32
                )
                x_0_f = x_0.to(dtype=work_dtype)
                x_1_f = x_1.to(dtype=work_dtype)
                x_t_w, dx_t_w = _euclidean_interp_and_vel(
                    x_0_f, x_1_f, alpha_t, d_alpha_t
                )
                x_t = x_t_w.to(dtype=out_x_dtype)
                dx_t = dx_t_w.to(dtype=out_dx_dtype)
            else:
                x_0_p = x_0.to(dtype=pt_dtype)
                x_1_p = x_1.to(dtype=pt_dtype)
                x_t, dx_t = _euclidean_interp_and_vel(x_0_p, x_1_p, alpha_t, d_alpha_t)
        if alpha_t.requires_grad and not d_alpha_t.requires_grad:
            dx_t = dx_t + 0.0 * alpha_t
        return x_t, dx_t
