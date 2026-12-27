# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import platform
from typing import Any, Callable, ContextManager, Optional, Tuple, Type, TypeVar

import torch
from torch import Tensor

from flow_matching.utils.manifolds.manifold import (
    _is_compiling,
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
# Upstream PyTorch 2.3.x aarch64 CPU MKLDNN batched 3x3 matmul introduces ~1e-3
# error on FP32 rotations; fall back to exact multiply-sum there.
_USE_CPU_MATMUL_3X3: bool = not (
    platform.machine().lower() in ("aarch64", "arm64") and _TORCH_MAJOR_MINOR == (2, 3)
)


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
    """Multiply 3x3 matrices (eager CPU uses ``torch.matmul`` except PyTorch 2.3 aarch64 MKLDNN; CUDA/compile/functorch use broadcast multiply-sum)."""
    if (
        a.device.type == "cpu"
        and _USE_CPU_MATMUL_3X3
        and not _is_compiling()
        and not torch._C._are_functorch_transforms_active()
    ):
        return torch.matmul(a, b)
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)


def _matmul4x4(a: Tensor, b: Tensor) -> Tensor:
    """Multiply 4x4 matrices (eager CPU uses ``torch.matmul``; CUDA/compile/functorch use broadcast multiply-sum to avoid slow large-tile batched float64 GEMM kernels on CUDA)."""
    if (
        a.device.type == "cpu"
        and not _is_compiling()
        and not torch._C._are_functorch_transforms_active()
    ):
        return torch.matmul(a, b)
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
    """Solve symmetric PSD 3x3 system ``m @ omega = rhs`` via pivoted 1+2 Schur complement.

    Normalizes ``m`` and ``rhs`` by ``max|m|``, pivots on the largest diagonal
    entry ``p_kk``, forms the 2x2 Schur complement ``S = A_sub - v v^T / p_kk``,
    and solves ``S`` only when Sylvester's positive-definiteness criterion holds
    with safe conditioning margin. Pivoting eliminates the O(1) cofactor
    cancellation that corrupts Cramer's rule on rotated near-reflections
    (e.g. ``diag(1, 1, -1 + 1e-9) @ V.T``), while singular/indefinite systems
    cleanly return 0.
    """
    scale = m.detach().abs().flatten(-2).amax(dim=-1)
    non_zero = scale > 0.0
    one_s = scale.new_ones(())
    safe_scale = torch.where(non_zero, scale, one_s)
    mn = m / safe_scale.unsqueeze(-1).unsqueeze(-1)
    rhsn = rhs / safe_scale.unsqueeze(-1)

    a00, a11, a22 = mn[..., 0, 0], mn[..., 1, 1], mn[..., 2, 2]
    a01 = 0.5 * (mn[..., 0, 1] + mn[..., 1, 0])
    a02 = 0.5 * (mn[..., 0, 2] + mn[..., 2, 0])
    a12 = 0.5 * (mn[..., 1, 2] + mn[..., 2, 1])
    r0, r1, r2 = rhsn[..., 0], rhsn[..., 1], rhsn[..., 2]

    # Branchless involution pivot: (0,1,2), (1,0,2), or (2,0,1) putting max diag first.
    use_0 = (a00 >= a11) & (a00 >= a22)
    use_1 = (~use_0) & (a11 >= a22)

    p_kk = torch.where(use_0, a00, torch.where(use_1, a11, a22))
    p_ki = torch.where(use_0, a01, torch.where(use_1, a01, a02))
    p_kj = torch.where(use_0, a02, torch.where(use_1, a12, a12))
    p_ii = torch.where(use_0, a11, torch.where(use_1, a00, a00))
    p_ij = torch.where(use_0, a12, torch.where(use_1, a02, a01))
    p_jj = torch.where(use_0, a22, torch.where(use_1, a22, a11))
    b_k = torch.where(use_0, r0, torch.where(use_1, r1, r2))
    b_i = torch.where(use_0, r1, torch.where(use_1, r0, r0))
    b_j = torch.where(use_0, r2, torch.where(use_1, r2, r1))

    is_f64 = m.dtype == torch.float64
    piv_tol = 1e-12 if is_f64 else 1e-5
    piv_ok = non_zero & (p_kk > piv_tol)
    safe_p = torch.where(piv_ok, p_kk, one_s)
    l_i = p_ki / safe_p
    l_j = p_kj / safe_p

    s00 = p_ii - l_i * p_ki
    s11 = p_jj - l_j * p_kj
    s01 = p_ij - l_i * p_kj
    ri = b_i - l_i * b_k
    rj = b_j - l_j * b_k

    det2 = s00 * s11 - s01 * s01
    s_max = torch.maximum(torch.maximum(s00.abs(), s11.abs()), s01.abs())
    if is_f64:
        # Sylvester PSD + scale-invariant angle (det2 > 1e-12 * s00 * s11) AND
        # normalized min-eigenvalue floor (det2 > 1e-12 * (s00 + s11)): admits
        # rotated eps >= 1e-11 near-reflections (5-7+ digits accurate, strictly
        # positive sensitivity) and diag(1e8, 1, 1), while gating left-only /
        # right-only / two-sided Q diag(2, 1, -1) and rank-1 singulars to 0.
        well_cond = (
            piv_ok
            & (s00 > 0.0)
            & (s11 > 0.0)
            & (s_max > 1e-12)
            & (det2 > 1e-12 * (s00 * s11))
            & (det2 > 1e-12 * (s00 + s11))
        )
    else:
        well_cond = (
            piv_ok
            & (s00 > 0.0)
            & (s11 > 0.0)
            & (s_max > 1e-6)
            & (det2 > 1e-5 * (s00 * s11))
            & (det2 > 1e-6 * (s00 + s11))
        )
    safe_det2 = torch.where(well_cond, det2, one_s)

    y_i = (s11 * ri - s01 * rj) / safe_det2
    y_j = (-s01 * ri + s00 * rj) / safe_det2
    y_k = (b_k - p_ki * y_i - p_kj * y_j) / safe_p

    # Invert the involution permutation back to (0, 1, 2).
    o0 = torch.where(use_0, y_k, torch.where(use_1, y_i, y_i))
    o1 = torch.where(use_0, y_i, torch.where(use_1, y_k, y_j))
    o2 = torch.where(use_0, y_j, torch.where(use_1, y_j, y_k))
    out = torch.stack((o0, o1, o2), dim=-1)
    return torch.where(well_cond.unsqueeze(-1), out, out.new_zeros(()))


def _davenport_jacobi_so3_r0(m: Tensor, *, keep_work_dtype: bool = False) -> Tensor:
    """Zero-sync globally optimal SO(3) polar projection via 4x4 Davenport block-Jacobi.

    Maximizes :math:`\\operatorname{tr}(R^T M) = q^T K(M) q` over unit
    quaternions :math:`q \\in S^3` by diagonalizing Davenport's 4x4 symmetric
    matrix :math:`K(M)` with 5 sweeps of batched disjoint-pair Givens rotations
    ``((0,1),(2,3))``, ``((0,2),(1,3))``, ``((0,3),(1,2))`` in ``float64``
    (``float32`` on MPS). Because :math:`R(q)` is constructed directly from the
    normalized top eigenvector :math:`q`, :math:`R^T R = I` and
    :math:`\\det(R) = +1` hold identically for every finite input, including
    nearly tied reflections, tiny singular pairs, rank-deficient matrices, and
    zero, with zero CUDA host synchronizations.
    """
    orig_dtype = m.dtype
    use_f64 = m.device.type != "mps"
    work_dtype = torch.float64 if use_f64 else torch.float32
    mw = m.to(dtype=work_dtype)
    batch_shape = mw.shape[:-2]

    scale = mw.abs().flatten(-2).amax(dim=-1)
    nz = scale > 0.0
    one_s = scale.new_ones(())
    zero_s = scale.new_zeros(())
    safe_s = torch.where(nz, scale, one_s)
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

    k_mat = torch.stack(
        (
            k00,
            k01,
            k02,
            k03,
            k01,
            k11,
            k12,
            k13,
            k02,
            k12,
            k22,
            k23,
            k03,
            k13,
            k23,
            k33,
        ),
        dim=-1,
    ).unflatten(-1, (4, 4))
    v_mat = torch.eye(4, device=m.device, dtype=work_dtype).expand(*batch_shape, 4, 4)
    z = torch.zeros_like(k00)
    tiny = 1e-30 if use_f64 else 1e-18

    # Each sweep applies all 6 Givens pairs in 3 disjoint-pair stages via _matmul4x4.
    # 4 sweeps are below float32 resolution; float64 inputs need a 5th sweep to reach
    # float64 rounding precision when eager no-grad calls skip the Newton steps.
    for _ in range(5 if orig_dtype == torch.float64 else 4):
        for stage in range(3):
            if stage == 0:
                pp = torch.stack((k_mat[..., 0, 0], k_mat[..., 2, 2]), dim=-1)
                qq = torch.stack((k_mat[..., 1, 1], k_mat[..., 3, 3]), dim=-1)
                pq = torch.stack((k_mat[..., 0, 1], k_mat[..., 2, 3]), dim=-1)
            elif stage == 1:
                pp = torch.stack((k_mat[..., 0, 0], k_mat[..., 1, 1]), dim=-1)
                qq = torch.stack((k_mat[..., 2, 2], k_mat[..., 3, 3]), dim=-1)
                pq = torch.stack((k_mat[..., 0, 2], k_mat[..., 1, 3]), dim=-1)
            else:
                pp = torch.stack((k_mat[..., 0, 0], k_mat[..., 1, 1]), dim=-1)
                qq = torch.stack((k_mat[..., 3, 3], k_mat[..., 2, 2]), dim=-1)
                pq = torch.stack((k_mat[..., 0, 3], k_mat[..., 1, 2]), dim=-1)
            off = pq.abs() > tiny
            safe_pq = torch.where(off, pq, one_s)
            tau = (qq - pp) / (2.0 * safe_pq)
            sgn = torch.where(tau >= 0.0, one_s, -one_s)
            t = torch.where(off, sgn / (tau.abs() + torch.hypot(one_s, tau)), zero_s)
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            c0, c1 = c[..., 0], c[..., 1]
            s0, s1 = s[..., 0], s[..., 1]
            if stage == 0:
                g_mat = torch.stack(
                    (c0, s0, z, z, -s0, c0, z, z, z, z, c1, s1, z, z, -s1, c1), dim=-1
                ).unflatten(-1, (4, 4))
            elif stage == 1:
                g_mat = torch.stack(
                    (c0, z, s0, z, z, c1, z, s1, -s0, z, c0, z, z, -s1, z, c1), dim=-1
                ).unflatten(-1, (4, 4))
            else:
                g_mat = torch.stack(
                    (c0, z, z, s0, z, c1, s1, z, z, -s1, c1, z, -s0, z, z, c0), dim=-1
                ).unflatten(-1, (4, 4))
            k_mat = _matmul4x4(g_mat.transpose(-2, -1), _matmul4x4(k_mat, g_mat))
            v_mat = _matmul4x4(v_mat, g_mat)

    diag = torch.diagonal(k_mat, dim1=-2, dim2=-1)
    top = diag.argmax(dim=-1, keepdim=True).unsqueeze(-2).expand(*batch_shape, 4, 1)
    q = v_mat.gather(dim=-1, index=top).squeeze(-1)
    inv_n = torch.rsqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(tiny))
    q = q * inv_n
    w, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = torch.stack(
        (
            w * w + qx * qx - qy * qy - qz * qz,
            2.0 * (qx * qy - w * qz),
            2.0 * (qx * qz + w * qy),
            2.0 * (qx * qy + w * qz),
            w * w - qx * qx + qy * qy - qz * qz,
            2.0 * (qy * qz - w * qx),
            2.0 * (qx * qz - w * qy),
            2.0 * (qy * qz + w * qx),
            w * w - qx * qx - qy * qy + qz * qz,
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))
    eye = torch.eye(3, device=m.device, dtype=work_dtype).expand_as(mw)
    out = torch.where(nz.unsqueeze(-1).unsqueeze(-1), r, eye)
    return out if keep_work_dtype else out.to(dtype=orig_dtype)


def _promoted_geodesic_float_dtype(
    x_0: Tensor, x_1: Tensor, alpha_t: Tensor, d_alpha_t: Tensor
) -> torch.dtype:
    """Promote floating dtypes across endpoints and geodesic coefficients without leaking default_dtype."""
    for t in (x_0, x_1, alpha_t, d_alpha_t):
        if t.dtype.is_complex:
            raise TypeError("Manifold operations do not support complex tensors.")
    float_dtypes = [
        t.dtype for t in (x_0, x_1, alpha_t, d_alpha_t) if t.dtype.is_floating_point
    ]
    if not float_dtypes:
        return torch.get_default_dtype()
    if torch.float64 in float_dtypes:
        return torch.float64
    first = float_dtypes[0]
    return first if all(dt == first for dt in float_dtypes) else torch.float32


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


def _rodrigues_exp_scale_safe(
    skew: Tensor, omega: Tensor, pre_scale: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Scale-safe ``exp(skew)`` handling large finite tangents without square overflow.

    When ``pre_scale`` (shape ``(*batch, 1)``, detached, ``>= 1.0``) is provided,
    ``skew`` and ``omega`` are already divided by ``pre_scale`` so even tangents
    near ``finfo.max`` never overflow before skew-symmetrization.

    Returns ``(rot_matrix, overflow_mask)`` where ``overflow_mask`` has shape
    ``omega.shape[:-1]`` and flags rows where even the L-inf rescaled angle
    ``theta`` overflows ``finfo.max`` or inputs are non-finite.
    """
    zero_s = skew.new_zeros(())
    one_s = skew.new_ones(())
    max_abs = omega.detach().abs().amax(dim=-1, keepdim=True)
    bad_in = ~torch.isfinite(max_abs)
    big_thresh = 1e150 if skew.dtype == torch.float64 else 1e15
    if pre_scale is not None:
        is_big = ((pre_scale > 1.0) | (max_abs > big_thresh)) & (~bad_in)
    else:
        is_big = (max_abs > big_thresh) & (~bad_in)
    mask_norm = is_big | bad_in
    mask_norm_mat = mask_norm.unsqueeze(-1)
    is_big_mat = is_big.unsqueeze(-1)

    # Normal rows: keep exact _rodrigues_exp with big/non-finite rows zeroed before squaring.
    skew_norm = torch.where(mask_norm_mat, zero_s, skew)
    omega_norm = torch.where(mask_norm, zero_s, omega)
    theta_sq_norm = (omega_norm * omega_norm).sum(dim=-1, keepdim=True)
    rot_norm = _rodrigues_exp(skew_norm, theta_sq_norm)

    # Huge finite rows: rescale by L-inf norm before squaring so ||omega||^2
    # never overflows to +inf and 1st/2nd-order sibling gradients stay finite.
    inner_scale = torch.where(is_big & (max_abs > 0.0), max_abs, one_s)
    omega_big = torch.where(is_big, omega / inner_scale, zero_s)
    skew_big = torch.where(is_big_mat, skew / inner_scale.unsqueeze(-1), zero_s)
    norm_u_sq = (omega_big * omega_big).sum(dim=-1, keepdim=True)
    has_norm = is_big & (norm_u_sq.detach() > 0.0)
    norm_u = torch.sqrt(torch.where(has_norm, norm_u_sq, one_s))
    total_scale = pre_scale * inner_scale if pre_scale is not None else inner_scale
    fmax = float(torch.finfo(skew.dtype).max)
    # Detect theta = total_scale * norm_u overflow BEFORE multiplying so even
    # 2nd-order AD never computes 0 * inf on unselected overflowing rows.
    theta_ov = (
        bad_in
        | (has_norm & (total_scale > (fmax / norm_u.detach().clamp_min(1.0))))
        | (is_big & (~torch.isfinite(total_scale)))
    )
    safe_scale_t = torch.where(has_norm & (~theta_ov), total_scale, zero_s)
    safe_theta = safe_scale_t * torch.where(has_norm & (~theta_ov), norm_u, zero_s)
    unit_skew = torch.where(
        (has_norm & (~theta_ov)).unsqueeze(-1), skew_big / norm_u.unsqueeze(-1), zero_s
    )
    eye = torch.eye(3, device=skew.device, dtype=skew.dtype).expand_as(skew)
    rot_big = (
        eye
        + torch.sin(safe_theta).unsqueeze(-1) * unit_skew
        + (1.0 - torch.cos(safe_theta)).unsqueeze(-1) * _matmul3x3(unit_skew, unit_skew)
    )
    rot = torch.where(is_big_mat, rot_big, rot_norm)
    return rot, theta_ov.squeeze(-1)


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
    _has_instance_expmap: bool = False
    _has_instance_logmap: bool = False

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "expmap":
            object.__setattr__(self, "_has_instance_expmap", True)
        elif name == "logmap":
            object.__setattr__(self, "_has_instance_logmap", True)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name == "expmap" and "_has_instance_expmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_expmap")
        elif name == "logmap" and "_has_instance_logmap" in self.__dict__:
            object.__delattr__(self, "_has_instance_logmap")

    @staticmethod
    @_mark_dynamo_constant
    def _class_uses_default_exp_log(cls: Type["SO3"]) -> bool:
        return cls.expmap is SO3.expmap and cls.logmap is SO3.logmap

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

        Uses 4 (float32/half) or 5 (float64) sweeps of batched disjoint-pair 4x4
        block-Jacobi diagonalization on Davenport's symmetric quaternion matrix
        in the forward pass (eliminating cuSOLVER CUDA host synchronizations
        while guaranteeing :math:`R^T R = I`, :math:`\\det(R) = +1`, and global
        maximization of :math:`\\operatorname{tr}(R^T X)`) and exact Sylvester
        implicit differentiation
        (:math:`(\\operatorname{tr}(S) I - S)\\omega = \\operatorname{vee}(R^T dX - dX^T R)`)
        so both reverse-mode autograd and forward-mode ``torch.func.jvp`` stay
        exact and finite even at equal singular values (including all of
        :math:`SO(3)` and the identity). Eager non-differentiated calls skip the
        two attached Sylvester-Newton refinement steps (4 Jacobi sweeps for
        float32 and lower-precision inputs and 5 for float64 inputs reach
        rounding precision). On eager CUDA, launch overhead keeps small batches
        (``B <= 4096``) roughly 1.2-1.8x slower than cuSOLVER SVD; ``B = 16384``
        is about as fast, and larger batches and ``torch.compile`` are faster,
        with zero host syncs.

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
            # Skip Sylvester-Newton only on eager non-differentiated paths (e.g.
            # RiemannianODESolver inference sampling): 4 sweeps (float32/half) or
            # 5 sweeps (float64) of float64 block-Jacobi reach rounding precision
            # on well-conditioned inputs with R^T R = I and det(R) = +1 identically. Keep Newton enabled
            # under torch.compile, torch.jit.trace, reverse AD, functorch
            # transforms (checked before unpack_dual so jvp(vmap) never calls
            # aten::_unpack_dual on a BatchedTensor), and forward-mode AD.
            needs_newton = (
                _is_compiling()
                or torch.jit.is_tracing()
                or (torch.is_grad_enabled() and safe_mat.requires_grad)
                or torch._C._are_functorch_transforms_active()
                or (torch.autograd.forward_ad.unpack_dual(safe_mat).tangent is not None)
            )
            with torch.no_grad():
                r0 = _davenport_jacobi_so3_r0(
                    safe_mat.detach(), keep_work_dtype=needs_newton
                )

            if not needs_newton:
                r_cur = r0
            else:
                # Run the 2 attached Sylvester-Newton steps in float64 (float32 on MPS)
                # directly on the float64 Davenport polar factor r0 so float32 near-
                # reflections (gap ~ 1e-5) do not amplify 1e-7 rounding residuals into
                # forward drift between no_grad and requires_grad.
                sm_w = safe_mat.to(dtype=r0.dtype)
                mat_scale = sm_w.detach().abs().flatten(-2).amax(dim=-1)
                safe_ms = torch.where(
                    mat_scale > 0.0, mat_scale, mat_scale.new_ones(())
                )
                norm_mat = sm_w / safe_ms.unsqueeze(-1).unsqueeze(-1)
                r_cur = r0
                for _ in range(2):
                    r_t_x = _matmul3x3(r_cur.transpose(-2, -1), norm_mat)
                    s_cur = 0.5 * (r_t_x + r_t_x.transpose(-2, -1))
                    s00, s11, s22 = s_cur[..., 0, 0], s_cur[..., 1, 1], s_cur[..., 2, 2]
                    s01, s02, s12 = s_cur[..., 0, 1], s_cur[..., 0, 2], s_cur[..., 1, 2]
                    m_cur = torch.stack(
                        (
                            s11 + s22,
                            -s01,
                            -s02,
                            -s01,
                            s00 + s22,
                            -s12,
                            -s02,
                            -s12,
                            s00 + s11,
                        ),
                        dim=-1,
                    ).unflatten(-1, (3, 3))
                    rhs = _vee(r_t_x - r_t_x.transpose(-2, -1))
                    omega = _solve_sym_3x3_safe(m_cur, rhs)
                    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
                    r_cur = _matmul3x3(r_cur, _rodrigues_exp(_hat(omega), theta_sq))
                r_cur = r_cur.to(dtype=acc_dtype)

            rot = torch.where(nf_mat, r_cur.new_full((), float("nan")), r_cur)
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
            # Pre-scale huge finite tangents (e.g. 2e38 * K in float32) before
            # R^T u and 0.5 * (body - body^T) so neither overflows finfo.max.
            u_max = safe_u.detach().abs().amax(dim=(-2, -1), keepdim=True)
            big_u_thresh = 1e150 if acc_dtype == torch.float64 else 1e15
            u_pre_scale = torch.where(u_max > big_u_thresh, u_max, safe_u.new_ones(()))
            body = _matmul3x3(safe_r.transpose(-2, -1), safe_u / u_pre_scale)
            skew = 0.5 * (body - body.transpose(-2, -1))
            omega = _vee(skew)
            exp_skew, theta_ov = _rodrigues_exp_scale_safe(
                skew, omega, pre_scale=u_pre_scale.squeeze(-1)
            )
            out = _matmul3x3(safe_r, exp_skew)
            bad_mat = (non_finite | theta_ov).unsqueeze(-1).unsqueeze(-1)
            out = torch.where(bad_mat, torch.full_like(out, float("nan")), out)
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
        if (
            not self._class_uses_default_exp_log(type(self))
            or self._has_instance_expmap
            or self._has_instance_logmap
        ):
            return super().geodesic_and_velocity(x_0, x_1, alpha_t, d_alpha_t)
        r0_raw = _as_flat_so3(x_0, "x_0")
        r1_raw = _as_flat_so3(x_1, "x_1")
        self._validate_geodesic_coefficients(x_0, x_1, alpha_t, d_alpha_t)
        out_dtype = _promoted_geodesic_float_dtype(x_0, x_1, alpha_t, d_alpha_t)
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
            # Detect alpha_t * ||omega||_2 overflow BEFORE multiplying safe_a * omega
            # so even 2nd-order AD never computes 0 * inf on unselected huge-alpha rows.
            fmax = float(torch.finfo(acc_dtype).max)
            omega_norm_d = torch.linalg.vector_norm(
                omega.detach(), dim=-1, keepdim=True
            )
            a_abs_d = safe_a.detach().abs()
            ov_s = (
                (omega_norm_d > 0.0)
                & (a_abs_d > (fmax / omega_norm_d.clamp_min(1e-30)))
            ).squeeze(-1)
            big_a_thresh = 1e150 if acc_dtype == torch.float64 else 1e15
            a_pre_scale = torch.where(
                (~ov_s.unsqueeze(-1)) & (a_abs_d > big_a_thresh),
                a_abs_d,
                safe_a.new_ones(()),
            )
            safe_a_ok = torch.where(
                ov_s.unsqueeze(-1), torch.zeros_like(safe_a), safe_a / a_pre_scale
            )
            scaled_omega = safe_a_ok * omega
            scaled_skew = safe_a_ok.unsqueeze(-1) * skew
            exp_skew, theta_ov = _rodrigues_exp_scale_safe(
                scaled_skew, scaled_omega, pre_scale=a_pre_scale
            )
            nf_pos = nf_pos | ov_s | theta_ov
            nf_vel = nf_vel | ov_s | theta_ov
            r_t = _matmul3x3(safe_r0, exp_skew)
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
