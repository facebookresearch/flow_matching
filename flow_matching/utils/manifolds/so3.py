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
    _TrackedOverrideMixin,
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


def _matmul3x3(a: Tensor, b: Tensor) -> Tensor:
    """Multiply 3x3 matrices via broadcast multiply-sum (avoids PyTorch 2.4-2.16 vmap(jvp) matmul compile crash)."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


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


def _davenport_jacobi_so3_r0(m: Tensor) -> Tensor:
    """Zero-sync globally optimal SO(3) polar projection via 4x4 Davenport cyclic Jacobi.

    Maximizes :math:`\\operatorname{tr}(R^T M) = q^T K(M) q` over unit
    quaternions :math:`q \\in S^3` by diagonalizing Davenport's 4x4 symmetric
    matrix :math:`K(M)` with 5 sweeps of branchless scalar cyclic Jacobi
    rotations in ``float64`` (``float32`` on MPS). Because :math:`R(q)` is
    constructed directly from the normalized top eigenvector :math:`q`,
    :math:`R^T R = I` and :math:`\\det(R) = +1` hold identically for every
    finite input, including nearly tied reflections, tiny singular pairs,
    rank-deficient matrices, and zero, with zero CUDA host synchronizations.
    """
    orig_dtype = m.dtype
    use_f64 = m.device.type != "mps"
    work_dtype = torch.float64 if use_f64 else torch.float32
    mw = m.to(dtype=work_dtype)

    scale = mw.abs().flatten(-2).amax(dim=-1)
    nz = scale > 0.0
    safe_s = torch.where(nz, scale, torch.ones_like(scale))
    a = mw / safe_s.unsqueeze(-1).unsqueeze(-1)

    m00, m01, m02 = a[..., 0, 0], a[..., 0, 1], a[..., 0, 2]
    m10, m11, m12 = a[..., 1, 0], a[..., 1, 1], a[..., 1, 2]
    m20, m21, m22 = a[..., 2, 0], a[..., 2, 1], a[..., 2, 2]

    # Symmetric 4x4 Davenport K-matrix satisfying q^T K q == tr(R(q)^T A).
    k00 = m00 + m11 + m22
    k11 = m00 - m11 - m22
    k22 = -m00 + m11 - m22
    k33 = -m00 - m11 + m22
    k01 = m21 - m12
    k02 = m02 - m20
    k03 = m10 - m01
    k12 = m01 + m10
    k13 = m02 + m20
    k23 = m12 + m21

    z = torch.zeros_like(k00)
    o = torch.ones_like(k00)
    v00, v01, v02, v03 = o, z, z, z
    v10, v11, v12, v13 = z, o, z, z
    v20, v21, v22, v23 = z, z, o, z
    v30, v31, v32, v33 = z, z, z, o
    tiny = 1e-30 if use_f64 else 1e-18

    def _rot(
        pp: Tensor,
        qq: Tensor,
        pq: Tensor,
        pr1: Tensor,
        qr1: Tensor,
        pr2: Tensor,
        qr2: Tensor,
        vp0: Tensor,
        vq0: Tensor,
        vp1: Tensor,
        vq1: Tensor,
        vp2: Tensor,
        vq2: Tensor,
        vp3: Tensor,
        vq3: Tensor,
    ) -> Tuple[Tensor, ...]:
        off = pq.abs() > tiny
        safe_pq = torch.where(off, pq, o)
        tau = (qq - pp) / (2.0 * safe_pq)
        sgn = torch.where(tau >= 0.0, o, -o)
        t = torch.where(off, sgn / (tau.abs() + torch.hypot(o, tau)), z)
        c = torch.rsqrt(1.0 + t * t)
        s = t * c
        tpq = t * pq
        return (
            pp - tpq,
            qq + tpq,
            z,
            c * pr1 - s * qr1,
            s * pr1 + c * qr1,
            c * pr2 - s * qr2,
            s * pr2 + c * qr2,
            c * vp0 - s * vq0,
            s * vp0 + c * vq0,
            c * vp1 - s * vq1,
            s * vp1 + c * vq1,
            c * vp2 - s * vq2,
            s * vp2 + c * vq2,
            c * vp3 - s * vq3,
            s * vp3 + c * vq3,
        )

    for _ in range(5):
        (
            k00,
            k11,
            k01,
            k02,
            k12,
            k03,
            k13,
            v00,
            v01,
            v10,
            v11,
            v20,
            v21,
            v30,
            v31,
        ) = _rot(
            k00, k11, k01, k02, k12, k03, k13, v00, v01, v10, v11, v20, v21, v30, v31
        )
        (
            k22,
            k33,
            k23,
            k02,
            k03,
            k12,
            k13,
            v02,
            v03,
            v12,
            v13,
            v22,
            v23,
            v32,
            v33,
        ) = _rot(
            k22, k33, k23, k02, k03, k12, k13, v02, v03, v12, v13, v22, v23, v32, v33
        )
        (
            k00,
            k22,
            k02,
            k01,
            k12,
            k03,
            k23,
            v00,
            v02,
            v10,
            v12,
            v20,
            v22,
            v30,
            v32,
        ) = _rot(
            k00, k22, k02, k01, k12, k03, k23, v00, v02, v10, v12, v20, v22, v30, v32
        )
        (
            k11,
            k33,
            k13,
            k01,
            k03,
            k12,
            k23,
            v01,
            v03,
            v11,
            v13,
            v21,
            v23,
            v31,
            v33,
        ) = _rot(
            k11, k33, k13, k01, k03, k12, k23, v01, v03, v11, v13, v21, v23, v31, v33
        )
        (
            k00,
            k33,
            k03,
            k01,
            k13,
            k02,
            k23,
            v00,
            v03,
            v10,
            v13,
            v20,
            v23,
            v30,
            v33,
        ) = _rot(
            k00, k33, k03, k01, k13, k02, k23, v00, v03, v10, v13, v20, v23, v30, v33
        )
        (
            k11,
            k22,
            k12,
            k01,
            k02,
            k13,
            k23,
            v01,
            v02,
            v11,
            v12,
            v21,
            v22,
            v31,
            v32,
        ) = _rot(
            k11, k22, k12, k01, k02, k13, k23, v01, v02, v11, v12, v21, v22, v31, v32
        )

    c01 = k11 > k00
    b01 = torch.where(c01, k11, k00)
    w01 = torch.where(c01, v01, v00)
    x01 = torch.where(c01, v11, v10)
    y01 = torch.where(c01, v21, v20)
    z01 = torch.where(c01, v31, v30)
    c23 = k33 > k22
    b23 = torch.where(c23, k33, k22)
    w23 = torch.where(c23, v03, v02)
    x23 = torch.where(c23, v13, v12)
    y23 = torch.where(c23, v23, v22)
    z23 = torch.where(c23, v33, v32)
    c_top = b23 > b01
    w = torch.where(c_top, w23, w01)
    qx = torch.where(c_top, x23, x01)
    qy = torch.where(c_top, y23, y01)
    qz = torch.where(c_top, z23, z01)

    inv_n = torch.rsqrt((w * w + qx * qx + qy * qy + qz * qz).clamp_min(tiny))
    w, qx, qy, qz = w * inv_n, qx * inv_n, qy * inv_n, qz * inv_n
    r = torch.stack(
        (
            torch.stack(
                (
                    w * w + qx * qx - qy * qy - qz * qz,
                    2.0 * (qx * qy - w * qz),
                    2.0 * (qx * qz + w * qy),
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    2.0 * (qx * qy + w * qz),
                    w * w - qx * qx + qy * qy - qz * qz,
                    2.0 * (qy * qz - w * qx),
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    2.0 * (qx * qz - w * qy),
                    2.0 * (qy * qz + w * qx),
                    w * w - qx * qx - qy * qy + qz * qz,
                ),
                dim=-1,
            ),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=m.device, dtype=work_dtype).expand_as(mw)
    out = torch.where(nz.unsqueeze(-1).unsqueeze(-1), r, eye)
    return out.to(dtype=orig_dtype)


def _rodrigues_exp(skew: Tensor, theta_sq: Tensor) -> Tensor:
    """Compute ``exp(skew)`` via Rodrigues' formula with smooth small-angle series."""
    small = theta_sq < 1e-4
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    # Mask theta_sq before cubic powers so large inactive rows never overflow 0 * inf in backward.
    sq_s = torch.where(small, theta_sq, torch.zeros_like(theta_sq))
    a_small = 1.0 - sq_s / 6.0 + (sq_s * sq_s) / 120.0 - (sq_s * sq_s * sq_s) / 5040.0
    b_small = 0.5 - sq_s / 24.0 + (sq_s * sq_s) / 720.0 - (sq_s * sq_s * sq_s) / 40320.0
    a = torch.where(small, a_small, torch.sin(theta) / theta)
    b = torch.where(small, b_small, (1.0 - torch.cos(theta)) / safe_sq)
    eye = torch.eye(3, device=skew.device, dtype=skew.dtype).expand_as(skew)
    return eye + a.unsqueeze(-1) * skew + b.unsqueeze(-1) * _matmul3x3(skew, skew)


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
        rel = _matmul3x3(safe_r0.transpose(-2, -1), safe_r1)
    skew = 0.5 * (rel - rel.transpose(-2, -1))
    v = _vee(skew)  # v = sin(theta) * axis
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    has_v = v_sq > 0.0
    v_norm = torch.where(
        has_v,
        torch.sqrt(torch.where(has_v, v_sq, torch.ones_like(v_sq))),
        torch.zeros_like(v_sq),
    )

    trace = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]).unsqueeze(-1)
    cos_theta = 0.5 * (trace - 1.0)
    theta = torch.atan2(v_norm, cos_theta)

    small = (cos_theta > 0.0) & (v_sq < 1e-4)
    v_sq_s = torch.where(small, v_sq, torch.zeros_like(v_sq))
    ratio_small = (
        1.0
        + v_sq_s / 6.0
        + (3.0 / 40.0) * (v_sq_s * v_sq_s)
        + (5.0 / 112.0) * (v_sq_s * v_sq_s * v_sq_s)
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


class SO3(_TrackedOverrideMixin, Manifold):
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
        On PyTorch 2.1–2.3, construct ``SO3()`` outside functions traced by
        ``torch.compile`` (preconstructed instances trace cleanly with
        ``fullgraph=True`` across PyTorch 2.1+).
    """

    _TRACKED_ATTR = "dist"
    _TRACKED_VALUE = "_custom_dist"
    _TRACKED_VERSION = "_dist_override_version"
    _custom_dist: Optional[Callable[..., Tensor]] = None
    _dist_override_version: int = 0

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
        """Project ambient matrices onto :math:`SO(3)` via zero-sync Davenport polar decomposition.

        Uses 5 sweeps of branchless 4x4 cyclic Jacobi diagonalization on
        Davenport's symmetric quaternion matrix in the forward pass (eliminating
        cuSOLVER CUDA host synchronizations while guaranteeing :math:`R^T R = I`,
        :math:`\\det(R) = +1`, and global maximization of :math:`\\operatorname{tr}(R^T X)`)
        and exact Sylvester implicit differentiation
        (:math:`(\\operatorname{tr}(S) I - S)\\omega = \\operatorname{vee}(R^T dX - dX^T R)`)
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
                r0 = _davenport_jacobi_so3_r0(safe_mat.detach())

            # Two differentiable Sylvester-Newton polar steps around r0:
            # Because Newton's method is quadratically convergent, two attached steps
            # give exact forward value, 1st derivative (reverse & JVP), and 2nd/3rd
            # derivatives (Hessian) everywhere including equal singular values (SO(3)).
            # Scale-normalize safe_mat so huge matrices (e.g. 2e38 * R) never overflow
            # in Sylvester-Newton, and compute diagonal of (tr(S)I - S) directly as
            # (s11+s22, s00+s22, s00+s11) to avoid catastrophic cancellation at diag(1e8, 1, 1).
            mat_scale = safe_mat.detach().abs().flatten(-2).amax(dim=-1)
            safe_ms = torch.where(
                mat_scale > 0.0, mat_scale, torch.ones_like(mat_scale)
            )
            norm_mat = safe_mat / safe_ms.unsqueeze(-1).unsqueeze(-1)
            r_cur = r0
            for _ in range(2):
                r_t_x = _matmul3x3(r_cur.transpose(-2, -1), norm_mat)
                s_cur = 0.5 * (r_t_x + r_t_x.transpose(-2, -1))
                s00, s11, s22 = s_cur[..., 0, 0], s_cur[..., 1, 1], s_cur[..., 2, 2]
                s01, s02, s12 = s_cur[..., 0, 1], s_cur[..., 0, 2], s_cur[..., 1, 2]
                m_cur = torch.stack(
                    (
                        torch.stack((s11 + s22, -s01, -s02), dim=-1),
                        torch.stack((-s01, s00 + s22, -s12), dim=-1),
                        torch.stack((-s02, -s12, s00 + s11), dim=-1),
                    ),
                    dim=-2,
                )
                rhs = _vee(r_t_x - r_t_x.transpose(-2, -1))
                omega = _solve_sym_3x3_safe(m_cur, rhs)
                theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
                r_cur = _matmul3x3(r_cur, _rodrigues_exp(_hat(omega), theta_sq))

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
            body = _matmul3x3(safe_r.transpose(-2, -1), safe_u)
            skew = 0.5 * (body - body.transpose(-2, -1))
            out = _matmul3x3(safe_r, skew)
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
            body = _matmul3x3(safe_r.transpose(-2, -1), safe_u)
            skew = 0.5 * (body - body.transpose(-2, -1))
            omega = _vee(skew)
            theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
            out = _matmul3x3(safe_r, _rodrigues_exp(skew, theta_sq))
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
            out = _matmul3x3(safe_r0, _hat(omega))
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
            rel = _matmul3x3(safe_r0.transpose(-2, -1), safe_r1)
            v = _vee(0.5 * (rel - rel.transpose(-2, -1)))
            # Keep rank >= 1 before Python-float arithmetic to avoid 0-D DualTensor float64 promotion.
            sin_theta = _safe_l2_norm(v, keepdim=True)
            trace = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]).unsqueeze(-1)
            cos_theta = 0.5 * (trace - 1.0)
            out = torch.atan2(sin_theta, cos_theta)
            out = torch.where(
                non_finite.unsqueeze(-1), torch.full_like(out, float("nan")), out
            )
        if not keepdim:
            out = out.squeeze(-1)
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
            r_t = _matmul3x3(safe_r0, _rodrigues_exp(scaled_skew, theta_sq))
            dr_t = safe_da.unsqueeze(-1) * _matmul3x3(r_t, skew)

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
