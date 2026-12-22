# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
from typing import Any, Callable, ContextManager, Optional, Tuple, TypeVar

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _promoted_float_dtype,
    _safe_l2_norm,
    Manifold,
)

_FnT = TypeVar("_FnT", bound=Callable[..., Any])


def _parse_torch_major_minor() -> Tuple[int, int]:
    parts = torch.__version__.split(".", 2)
    try:
        minor_digits = ""
        for ch in parts[1]:
            if ch.isdigit():
                minor_digits += ch
            else:
                break
        return int(parts[0]), int(minor_digits or "0")
    except (IndexError, ValueError):
        return (2, 0)


_TORCH_MAJOR_MINOR: Tuple[int, int] = _parse_torch_major_minor()


def _mark_dynamo_constant(fn: _FnT) -> _FnT:
    """Mark a pure class-dispatch helper constant only on PyTorch < 2.5.

    TorchDynamo before 2.5 mis-evaluates inherited-method identity checks on
    ``type(manifold)`` unless marked constant, whereas PyTorch >= 2.5 traces
    them natively while preserving dynamic class-attribute guards after warmup.
    Sets ``_dynamo_marked_constant`` directly to avoid eagerly importing
    ``torch._dynamo``.
    """
    if _TORCH_MAJOR_MINOR < (2, 5):
        setattr(fn, "_dynamo_marked_constant", True)
    return fn


def _autocast_disabled(device_type: str) -> ContextManager[object]:
    """Disable outer autocast only on device types whose ``torch.autocast`` supports it.

    ``torch.autocast`` rejects ``"mps"`` on PyTorch < 2.5, ``"xpu"`` on
    PyTorch < 2.4, and ``"meta"`` on all versions even when ``enabled=False``.
    """
    if (
        device_type in ("cpu", "cuda")
        or (device_type == "mps" and _TORCH_MAJOR_MINOR >= (2, 5))
        or (device_type == "xpu" and _TORCH_MAJOR_MINOR >= (2, 4))
    ):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


def _broadcast_pair(a: Tensor, b: Tensor) -> Tuple[Tensor, Tensor]:
    shape = torch.broadcast_shapes(a.shape, b.shape)  # type: ignore[no-untyped-call]
    return a.expand(shape), b.expand(shape)


def _as_flat_so3(x: Tensor, name: str = "x") -> Tensor:
    if x.ndim < 1 or x.shape[-1] != 9:
        raise ValueError(
            f"SO3 expects {name} with trailing dimension 9 (flattened 3x3 rotation matrix), "
            f"got shape {tuple(x.shape)}. Use SO3.from_matrix() to convert (..., 3, 3) matrices."
        )
    return x.reshape(*x.shape[:-1], 3, 3)


def _hat(omega: Tensor) -> Tensor:
    """Map rotation vectors ``(..., 3)`` to skew-symmetric matrices ``(..., 3, 3)``."""
    z = torch.zeros_like(omega[..., 0])
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    row0 = torch.stack((z, -wz, wy), dim=-1)
    row1 = torch.stack((wz, z, -wx), dim=-1)
    row2 = torch.stack((-wy, wx, z), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _vee(skew: Tensor) -> Tensor:
    """Map skew-symmetric matrices ``(..., 3, 3)`` to vectors ``(..., 3)``."""
    return torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1)


def _solve_sym_3x3_safe(m: Tensor, rhs: Tensor) -> Tensor:
    """Solve symmetric 3x3 linear system ``m @ omega = rhs`` via scale-normalized adjugate.

    Normalizes ``m`` and ``rhs`` by ``max|m|`` before computing cofactors so
    well-conditioned scaled matrices (e.g. ``1e-5 * I``) never trip an absolute
    determinant cutoff, while truly singular/zero systems cleanly return 0.
    """
    scale = m.detach().abs().flatten(-2).amax(dim=-1)
    non_zero = scale > 0.0
    safe_scale = torch.where(non_zero, scale, torch.ones_like(scale))
    mn = m / safe_scale.unsqueeze(-1).unsqueeze(-1)
    rhsn = rhs / safe_scale.unsqueeze(-1)

    m00, m01, m02 = mn[..., 0, 0], mn[..., 0, 1], mn[..., 0, 2]
    m10, m11, m12 = mn[..., 1, 0], mn[..., 1, 1], mn[..., 1, 2]
    m20, m21, m22 = mn[..., 2, 0], mn[..., 2, 1], mn[..., 2, 2]

    c00 = m11 * m22 - m12 * m21
    c01 = m12 * m20 - m10 * m22
    c02 = m10 * m21 - m11 * m20
    c10 = m02 * m21 - m01 * m22
    c11 = m00 * m22 - m02 * m20
    c12 = m01 * m20 - m00 * m21
    c20 = m01 * m12 - m02 * m11
    c21 = m02 * m10 - m00 * m12
    c22 = m00 * m11 - m01 * m10

    det = m00 * c00 + m01 * c01 + m02 * c02
    well_cond = non_zero & (det.abs() > 1e-12)
    safe_det = torch.where(well_cond, det, torch.ones_like(det))

    r0, r1, r2 = rhsn[..., 0], rhsn[..., 1], rhsn[..., 2]
    o0 = (c00 * r0 + c10 * r1 + c20 * r2) / safe_det
    o1 = (c01 * r0 + c11 * r1 + c21 * r2) / safe_det
    o2 = (c02 * r0 + c12 * r1 + c22 * r2) / safe_det
    out = torch.stack((o0, o1, o2), dim=-1)
    return torch.where(well_cond.unsqueeze(-1), out, torch.zeros_like(out))


def _rodrigues_exp(skew: Tensor, theta_sq: Tensor) -> Tensor:
    """Compute ``exp(skew)`` via Rodrigues' formula with smooth small-angle series."""
    small = theta_sq < 1e-4
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    # Even Taylor series in theta_sq keeps 1st and 2nd derivatives exact at theta == 0.
    a_small = (
        1.0
        - theta_sq / 6.0
        + (theta_sq * theta_sq) / 120.0
        - (theta_sq * theta_sq * theta_sq) / 5040.0
    )
    b_small = (
        0.5
        - theta_sq / 24.0
        + (theta_sq * theta_sq) / 720.0
        - (theta_sq * theta_sq * theta_sq) / 40320.0
    )
    a = torch.where(small, a_small, torch.sin(theta) / theta)
    b = torch.where(small, b_small, (1.0 - torch.cos(theta)) / safe_sq)
    eye = torch.eye(3, device=skew.device, dtype=skew.dtype).expand_as(skew)
    return eye + a.unsqueeze(-1) * skew + b.unsqueeze(-1) * torch.matmul(skew, skew)


def _rot_rel_log_vec(r0: Tensor, r1: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Return ``(omega, safe_r0, non_finite)`` where ``safe_r0 @ exp(hat(omega)) == safe_r1``."""
    non_finite = (~torch.isfinite(r0)).flatten(-2).any(dim=-1) | (
        ~torch.isfinite(r1)
    ).flatten(-2).any(dim=-1)
    eye = torch.eye(3, device=r0.device, dtype=r0.dtype).expand_as(r0)
    nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
    safe_r0 = torch.where(nf_mat, eye, r0)
    safe_r1 = torch.where(nf_mat, eye, r1)

    with _autocast_disabled(r0.device.type):
        rel = torch.matmul(safe_r0.transpose(-2, -1), safe_r1)
    skew = 0.5 * (rel - rel.transpose(-2, -1))
    v = _vee(skew)  # v = sin(theta) * axis
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    has_v = v_sq > 0.0
    v_norm = torch.where(
        has_v,
        torch.sqrt(torch.where(has_v, v_sq, torch.ones_like(v_sq))),
        torch.zeros_like(v_sq),
    )

    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = (0.5 * (trace - 1.0)).unsqueeze(-1)
    theta = torch.atan2(v_norm, cos_theta)

    small = (cos_theta > 0.0) & (v_sq < 1e-4)
    ratio_small = (
        1.0
        + v_sq / 6.0
        + (3.0 / 40.0) * (v_sq * v_sq)
        + (5.0 / 112.0) * (v_sq * v_sq * v_sq)
    )

    near_pi = cos_theta < -0.99
    safe_v_norm = torch.where(small | near_pi | ~has_v, torch.ones_like(v_norm), v_norm)
    omega_reg = torch.where(small, ratio_small, theta / safe_v_norm) * v

    sym = 0.5 * (rel + rel.transpose(-2, -1))
    m_mat = sym - cos_theta.unsqueeze(-1) * eye
    diag = torch.diagonal(m_mat, dim1=-2, dim2=-1)
    max_col = diag.argmax(dim=-1, keepdim=True)
    idx = max_col.unsqueeze(-2).expand(*m_mat.shape[:-1], 1)
    axis_raw = m_mat.gather(dim=-1, index=idx).squeeze(-1)
    axis_sq = (axis_raw * axis_raw).sum(dim=-1, keepdim=True)
    has_axis = axis_sq > 0.0
    fallback_axis = torch.zeros_like(axis_raw)
    fallback_axis[..., 0] = 1.0
    axis = torch.where(
        has_axis,
        axis_raw / torch.sqrt(torch.where(has_axis, axis_sq, torch.ones_like(axis_sq))),
        fallback_axis,
    )
    dot_av = (axis * v).sum(dim=-1, keepdim=True)
    sign_flip = torch.where(
        dot_av < 0.0, -torch.ones_like(dot_av), torch.ones_like(dot_av)
    )
    omega_pi = (sign_flip * theta) * axis

    omega = torch.where(near_pi, omega_pi, omega_reg)
    return omega, safe_r0, non_finite


class SO3(Manifold):
    r"""The special orthogonal group :math:`SO(3)` of 3D rotation matrices.

    Equipped with the canonical bi-invariant Riemannian metric
    :math:`\langle U, V \rangle_R = \frac{1}{2} \operatorname{tr}(U^\top V)`,
    under which the geodesic distance between rotations separated by angle
    :math:`\theta \in [0, \pi]` equals :math:`\theta`.

    Points and tangent vectors use the flattened ``(..., 9)`` vector
    representation (matching the 1-D event-shape convention of :class:`Manifold`,
    :class:`ProductManifold`, :func:`geodesic`, and :class:`~flow_matching.solver.RiemannianODESolver`,
    e.g. ``ProductManifold((Euclidean(), 3), (SO3(), 9))`` for :math:`SE(3)`).
    Use :meth:`from_matrix` and :meth:`to_matrix` to convert between
    ``(..., 3, 3)`` and ``(..., 9)``.

    Note:
        On PyTorch 2.1–2.4, construct ``SO3()`` outside functions traced by
        ``torch.compile`` (preconstructed instances trace cleanly with
        ``fullgraph=True`` across PyTorch 2.1+).
    """

    def __init__(self) -> None:
        super().__init__()
        self._custom_dist: Optional[Callable[..., Tensor]] = None
        self._dist_override_version: int = 0

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "dist":
            object.__setattr__(self, "_custom_dist", value)
            object.__setattr__(
                self,
                "_dist_override_version",
                int(self.__dict__.get("_dist_override_version", 0)) + 1,
            )

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "dist":
            object.__setattr__(self, "_custom_dist", None)
            object.__setattr__(
                self,
                "_dist_override_version",
                int(self.__dict__.get("_dist_override_version", 0)) + 1,
            )

    @staticmethod
    def from_matrix(rot: Tensor) -> Tensor:
        """Flatten ``(..., 3, 3)`` rotation matrices to ``(..., 9)`` vectors.

        Args:
            rot (Tensor): Rotation matrix tensor with trailing shape ``(3, 3)``.

        Raises:
            ValueError: If ``rot`` does not have trailing shape ``(3, 3)``.

        Returns:
            Tensor: Flattened tensor with shape ``(*rot.shape[:-2], 9)``.
        """
        if rot.ndim < 2 or rot.shape[-2:] != (3, 3):
            raise ValueError(
                f"from_matrix expects trailing shape (3, 3), got {tuple(rot.shape)}."
            )
        return rot.reshape(*rot.shape[:-2], 9)

    @staticmethod
    def to_matrix(x: Tensor) -> Tensor:
        """Reshape flattened ``(..., 9)`` SO(3) points to ``(..., 3, 3)`` matrices.

        Args:
            x (Tensor): Flattened tensor with trailing dimension ``9``.

        Returns:
            Tensor: Matrix tensor with shape ``(*x.shape[:-1], 3, 3)``.
        """
        return _as_flat_so3(x, "x")

    def projx(self, x: Tensor) -> Tensor:
        """Project ambient matrices onto :math:`SO(3)` via differentiable polar decomposition.

        Uses SVD polar projection in the forward pass and exact Sylvester
        implicit differentiation (:math:`(\\operatorname{tr}(S) I - S)\\omega = \\operatorname{vee}(R^T dX - dX^T R)`)
        so both reverse-mode autograd and forward-mode ``torch.func.jvp`` stay
        exact and finite even at equal singular values (including all of
        :math:`SO(3)` and the identity).

        Args:
            x (Tensor): Flattened 3x3 matrix tensor with trailing shape ``(9,)``.

        Returns:
            Tensor: Nearest proper rotation matrix (:math:`R^T R = I`,
            :math:`\\det(R) = +1`) with shape ``x.shape`` and promoted float dtype.
        """
        out_dtype = _promoted_float_dtype(x, x)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        mat = _as_flat_so3(x.to(dtype=acc_dtype), "x")

        non_finite = (~torch.isfinite(mat)).flatten(-2).any(dim=-1)
        eye = torch.eye(3, device=mat.device, dtype=acc_dtype).expand_as(mat)
        nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
        safe_mat = torch.where(nf_mat, eye, mat)

        with _autocast_disabled(mat.device.type):
            with torch.no_grad():
                safe_det = safe_mat.detach()
                u, _, vh = torch.linalg.svd(safe_det)
                uvh = torch.matmul(u, vh)
                det = torch.linalg.det(uvh)
                sign = torch.where(
                    det < 0.0, -torch.ones_like(det), torch.ones_like(det)
                )
                ones = torch.ones_like(sign)
                diag_fix = torch.stack((ones, ones, sign), dim=-1)
                r0 = torch.matmul(u * diag_fix.unsqueeze(-2), vh)

            # Two differentiable Sylvester-Newton polar steps around r0:
            # Because Newton's method is quadratically convergent, two attached steps
            # give exact forward value, 1st derivative (reverse & JVP), and 2nd/3rd
            # derivatives (Hessian) everywhere including equal singular values (SO(3)).
            r_cur = r0
            for _ in range(2):
                r_t_x = torch.matmul(r_cur.transpose(-2, -1), safe_mat)
                s_cur = 0.5 * (r_t_x + r_t_x.transpose(-2, -1))
                tr_s = s_cur[..., 0, 0] + s_cur[..., 1, 1] + s_cur[..., 2, 2]
                m_cur = tr_s.unsqueeze(-1).unsqueeze(-1) * eye - s_cur
                rhs = _vee(r_t_x - r_t_x.transpose(-2, -1))
                omega = _solve_sym_3x3_safe(m_cur, rhs)
                theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
                r_cur = torch.matmul(r_cur, _rodrigues_exp(_hat(omega), theta_sq))

            rot = torch.where(nf_mat, torch.full_like(r_cur, float("nan")), r_cur)
        return rot.reshape(*rot.shape[:-2], 9).to(dtype=out_dtype)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        """Project ambient matrix ``u`` onto the tangent space :math:`T_x SO(3)`.

        Args:
            x (Tensor): Flattened rotation with trailing shape ``(9,)``.
            u (Tensor): Flattened ambient tangent with trailing shape ``(9,)``.

        Returns:
            Tensor: Flattened skew-symmetric body-frame tangent :math:`x \\cdot \\frac{1}{2}(x^T u - u^T x)`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        r_mat, u_mat = _broadcast_pair(
            _as_flat_so3(x.to(dtype=acc_dtype), "x"),
            _as_flat_so3(u.to(dtype=acc_dtype), "u"),
        )
        non_finite = (~torch.isfinite(r_mat)).flatten(-2).any(dim=-1) | (
            ~torch.isfinite(u_mat)
        ).flatten(-2).any(dim=-1)
        eye = torch.eye(3, device=r_mat.device, dtype=acc_dtype).expand_as(r_mat)
        nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
        safe_r = torch.where(nf_mat, eye, r_mat)
        safe_u = torch.where(nf_mat, torch.zeros_like(u_mat), u_mat)

        with _autocast_disabled(r_mat.device.type):
            body = torch.matmul(safe_r.transpose(-2, -1), safe_u)
            skew = 0.5 * (body - body.transpose(-2, -1))
            out = torch.matmul(safe_r, skew)
            out = torch.where(nf_mat, torch.full_like(out, float("nan")), out)
        return out.reshape(*out.shape[:-2], 9).to(dtype=out_dtype)

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        """Exponential map :math:`\\exp_x(u) = x \\exp(x^T u)` on :math:`SO(3)`.

        Args:
            x (Tensor): Base rotation with trailing shape ``(9,)``.
            u (Tensor): Tangent vector at ``x`` with trailing shape ``(9,)``.

        Returns:
            Tensor: Flattened rotation :math:`\\exp_x(u)` on :math:`SO(3)`.
        """
        out_dtype = _promoted_float_dtype(x, u)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        r_mat, u_mat = _broadcast_pair(
            _as_flat_so3(x.to(dtype=acc_dtype), "x"),
            _as_flat_so3(u.to(dtype=acc_dtype), "u"),
        )
        non_finite = (~torch.isfinite(r_mat)).flatten(-2).any(dim=-1) | (
            ~torch.isfinite(u_mat)
        ).flatten(-2).any(dim=-1)
        eye = torch.eye(3, device=r_mat.device, dtype=acc_dtype).expand_as(r_mat)
        nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
        safe_r = torch.where(nf_mat, eye, r_mat)
        safe_u = torch.where(nf_mat, torch.zeros_like(u_mat), u_mat)

        with _autocast_disabled(r_mat.device.type):
            body = torch.matmul(safe_r.transpose(-2, -1), safe_u)
            skew = 0.5 * (body - body.transpose(-2, -1))
            omega = _vee(skew)
            theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
            out = torch.matmul(safe_r, _rodrigues_exp(skew, theta_sq))
            out = torch.where(nf_mat, torch.full_like(out, float("nan")), out)
        return out.reshape(*out.shape[:-2], 9).to(dtype=out_dtype)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        """Logarithmic map :math:`\\log_x(y) = x \\log(x^T y)` on :math:`SO(3)`.

        Args:
            x (Tensor): Base rotation with trailing shape ``(9,)``.
            y (Tensor): Target rotation with trailing shape ``(9,)``.

        Returns:
            Tensor: Flattened tangent matrix in :math:`T_x SO(3)` satisfying
            :math:`\\exp_x(\\log_x(y)) = y`.
        """
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        r0, r1 = _broadcast_pair(
            _as_flat_so3(x.to(dtype=acc_dtype), "x"),
            _as_flat_so3(y.to(dtype=acc_dtype), "y"),
        )
        with _autocast_disabled(r0.device.type):
            omega, safe_r0, non_finite = _rot_rel_log_vec(r0, r1)
            out = torch.matmul(safe_r0, _hat(omega))
            nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
            out = torch.where(nf_mat, torch.full_like(out, float("nan")), out)
        return out.reshape(*out.shape[:-2], 9).to(dtype=out_dtype)

    def _dist_components(self, x: Tensor, y: Tensor) -> Tensor:
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        r0, r1 = _broadcast_pair(
            _as_flat_so3(x.to(dtype=acc_dtype), "x"),
            _as_flat_so3(y.to(dtype=acc_dtype), "y"),
        )
        omega, _, non_finite = _rot_rel_log_vec(r0, r1)
        return torch.where(
            non_finite.unsqueeze(-1), torch.full_like(omega, float("nan")), omega
        )

    def dist(self, x: Tensor, y: Tensor, *, keepdim: bool = False) -> Tensor:
        r"""Compute exact geodesic angle distance :math:`d(x, y) \in [0, \pi]` on :math:`SO(3)`.

        Note:
            When composed in :class:`ProductManifold`, subclass and instance
            overrides of ``dist`` are honored automatically in eager mode and
            under ``torch.compile`` on PyTorch >= 2.4; on PyTorch 2.1–2.3
            (where ``guard_nn_modules`` defaults to ``False``), call
            ``torch._dynamo.reset()`` before recompiling after mutating an
            instance's ``dist`` attribute.

        Args:
            x (Tensor): Flattened rotation with trailing shape ``(9,)``.
            y (Tensor): Flattened rotation with trailing shape ``(9,)``.
            keepdim (bool): Keep trailing singleton dimension ``(..., 1)``.
                Defaults to ``False``.

        Returns:
            Tensor: Geodesic rotation angle :math:`\theta \in [0, \pi]`.
        """
        out_dtype = _promoted_float_dtype(x, y)
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        r0, r1 = _broadcast_pair(
            _as_flat_so3(x.to(dtype=acc_dtype), "x"),
            _as_flat_so3(y.to(dtype=acc_dtype), "y"),
        )
        non_finite = (~torch.isfinite(r0)).flatten(-2).any(dim=-1) | (
            ~torch.isfinite(r1)
        ).flatten(-2).any(dim=-1)
        eye = torch.eye(3, device=r0.device, dtype=acc_dtype).expand_as(r0)
        nf_mat = non_finite.unsqueeze(-1).unsqueeze(-1)
        safe_r0 = torch.where(nf_mat, eye, r0)
        safe_r1 = torch.where(nf_mat, eye, r1)

        with _autocast_disabled(r0.device.type):
            rel = torch.matmul(safe_r0.transpose(-2, -1), safe_r1)
            v = _vee(0.5 * (rel - rel.transpose(-2, -1)))
            # Use scale-safe L2 norm so tiny FP32 angles (e.g. 1e-25) do not underflow squaring
            # and agree with ProductManifold((SO3(), 9)).dist!
            sin_theta = _safe_l2_norm(v, keepdim=False)
            cos_theta = 0.5 * (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0)
            out = torch.atan2(sin_theta, cos_theta)
            out = torch.where(non_finite, torch.full_like(out, float("nan")), out)
        if keepdim:
            out = out.unsqueeze(-1)
        return out.to(dtype=out_dtype)

    def geodesic_and_velocity(
        self, x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Compute closed-form geodesic :math:`R_t` and velocity :math:`\\dot{R}_t` on :math:`SO(3)`.

        Uses :math:`R_t = R_0 \\exp(\\alpha_t \\Omega)` and
        :math:`\\dot{R}_t = \\dot{\\alpha}_t R_t \\Omega` where
        :math:`\\Omega = \\log(R_0^T R_1)`.

        Args:
            x_0 (Tensor): Source rotation with trailing shape ``(9,)``.
            x_1 (Tensor): Target rotation with trailing shape ``(9,)``.
            alpha_t (Tensor): Interpolation schedule :math:`\\alpha_t`.
            d_alpha_t (Tensor): Time derivative :math:`\\dot{\\alpha}_t`.

        Returns:
            Tuple[Tensor, Tensor]: Geodesic state ``x_t`` and tangent velocity ``dx_t``.
        """
        if type(self) is not SO3:
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        r0_raw = _as_flat_so3(x_0, "x_0")
        r1_raw = _as_flat_so3(x_1, "x_1")
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        base_dtype = _promoted_float_dtype(x_0, x_1)
        coeff_dtype = _promoted_float_dtype(alpha_t, d_alpha_t)
        out_dtype = _promoted_float_dtype(
            torch.empty((), dtype=base_dtype), torch.empty((), dtype=coeff_dtype)
        )
        acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

        r0, r1 = _broadcast_pair(r0_raw.to(dtype=acc_dtype), r1_raw.to(dtype=acc_dtype))
        batch_shape = r0.shape[:-2]
        a_b = alpha_t.to(device=r0.device, dtype=acc_dtype).expand(*batch_shape, 1)
        da_b = d_alpha_t.to(device=r0.device, dtype=acc_dtype).expand(*batch_shape, 1)

        nf_a = (~torch.isfinite(a_b)).squeeze(-1)
        nf_da = (~torch.isfinite(da_b)).squeeze(-1)
        omega, safe_r0, nf_pts = _rot_rel_log_vec(r0, r1)
        # Keep position valid when d_alpha_t is singular (e.g. Poly(0.5) at t=0 where alpha=0, d_alpha=+inf).
        nf_pos = nf_pts | nf_a
        nf_vel = nf_pos | nf_da
        safe_a = torch.where(nf_pos.unsqueeze(-1), torch.zeros_like(a_b), a_b)
        safe_da = torch.where(nf_vel.unsqueeze(-1), torch.zeros_like(da_b), da_b)

        with _autocast_disabled(r0.device.type):
            skew = _hat(omega)
            scaled_skew = safe_a.unsqueeze(-1) * skew
            theta_sq = (safe_a * omega).square().sum(dim=-1, keepdim=True)
            r_t = torch.matmul(safe_r0, _rodrigues_exp(scaled_skew, theta_sq))
            dr_t = safe_da.unsqueeze(-1) * torch.matmul(r_t, skew)

            r_t = torch.where(
                nf_pos.unsqueeze(-1).unsqueeze(-1),
                torch.full_like(r_t, float("nan")),
                r_t,
            )
            dr_t = torch.where(
                nf_vel.unsqueeze(-1).unsqueeze(-1),
                torch.full_like(dr_t, float("nan")),
                dr_t,
            )
        return (
            r_t.reshape(*batch_shape, 9).to(dtype=out_dtype),
            dr_t.reshape(*batch_shape, 9).to(dtype=out_dtype),
        )
