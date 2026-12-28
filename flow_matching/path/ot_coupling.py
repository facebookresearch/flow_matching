# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Optional, Tuple, Union

import torch
from torch import Tensor

from flow_matching.path.affine import _is_proxy_or_fake
from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import _is_compiling, _promoted_float_dtype
from flow_matching.utils.manifolds.so3 import _autocast_disabled

_VALID_OT_COSTS = ("sq_euclidean", "euclidean", "manifold_sq", "manifold")


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and > 0, got {value}.") from exc
    if not (0.0 < out < float("inf")):
        raise ValueError(f"{name} must be finite and > 0, got {value}.")
    return out


def _validate_positive_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


def _validate_ot_inputs(
    x_0: Tensor,
    x_1: Tensor,
    reg: float,
    num_iters: int,
    cost: str,
    manifold: Optional[Manifold],
    normalize_cost: bool,
) -> Tuple[float, int, torch.dtype]:
    if not isinstance(x_0, Tensor) or not x_0.is_floating_point():
        raise TypeError(
            f"x_0 must be a floating-point tensor, got {type(x_0).__name__ if not isinstance(x_0, Tensor) else x_0.dtype}."
        )
    if not isinstance(x_1, Tensor) or not x_1.is_floating_point():
        raise TypeError(
            f"x_1 must be a floating-point tensor, got {type(x_1).__name__ if not isinstance(x_1, Tensor) else x_1.dtype}."
        )
    if x_0.ndim < 1 or x_1.ndim < 1:
        raise ValueError(
            f"x_0 and x_1 must have at least 1 dimension (batch axis), got shapes {tuple(x_0.shape)} and {tuple(x_1.shape)}."
        )
    if x_0.shape != x_1.shape:
        raise ValueError(
            f"x_0 and x_1 must have identical shapes, got {tuple(x_0.shape)} and {tuple(x_1.shape)}."
        )
    if x_0.device != x_1.device:
        raise ValueError(
            f"x_0 and x_1 must reside on the same device, got {x_0.device} and {x_1.device}."
        )
    reg_f = _validate_positive_float(reg, "reg")
    iters_i = _validate_positive_int(num_iters, "num_iters")
    if not isinstance(cost, str):
        raise TypeError(f"cost must be a str, got {type(cost).__name__}.")
    if cost not in _VALID_OT_COSTS:
        raise ValueError(f"cost must be one of {_VALID_OT_COSTS}, got {cost!r}.")
    if type(normalize_cost) is not bool:
        raise TypeError(
            f"normalize_cost must be a bool, got {type(normalize_cost).__name__}."
        )
    if cost in ("manifold_sq", "manifold"):
        if not isinstance(manifold, Manifold):
            raise TypeError(
                f"cost={cost!r} requires a Manifold instance, got {type(manifold).__name__}."
            )
        if x_0.ndim != 2:
            raise ValueError(
                f"cost={cost!r} requires 2-D tensors of shape (B, D), got shape {tuple(x_0.shape)}."
            )
    elif manifold is not None:
        raise ValueError(
            f"manifold can only be passed with cost='manifold' or 'manifold_sq', got cost={cost!r}."
        )
    out_dtype = _promoted_float_dtype(x_0, x_1)
    return reg_f, iters_i, out_dtype


class _SqEuclideanCdistFn(torch.autograd.Function):
    """Exact squared Euclidean distance via non-MM cdist with O(B*D) zero-safe backward."""

    @staticmethod
    def forward(ctx: Any, a: Tensor, b: Tensor) -> Tensor:
        ctx.save_for_backward(a, b)
        return torch.cdist(
            a, b, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        a, b = ctx.saved_tensors
        grad_a = (
            2.0 * (grad_out.sum(dim=1, keepdim=True) * a - torch.matmul(grad_out, b))
            if ctx.needs_input_grad[0]
            else None
        )
        grad_b = (
            2.0
            * (
                grad_out.sum(dim=0).unsqueeze(1) * b
                - torch.matmul(grad_out.transpose(0, 1), a)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_a, grad_b


def _pairwise_cost_matrix(
    x_0: Tensor,
    x_1: Tensor,
    cost: str,
    manifold: Optional[Manifold],
    acc_dtype: torch.dtype,
    normalize_cost: bool,
) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
    """Compute scale-safe ``(B, B)`` pairwise ground cost matrix in ``acc_dtype``.

    Returns ``(cost_matrix, deferred_log_scales)`` where ``deferred_log_scales``
    is ``(log_sa, log_sb)`` for unnormalized ``sq_euclidean``, ``euclidean``,
    and ``manifold_sq`` so ``sinkhorn_plan`` can apply the scale in log-space
    without overflowing ``acc_dtype``; for normalized costs and unnormalized
    ``manifold`` it is ``None``.
    """
    batch_size = x_0.shape[0]
    if cost in ("manifold_sq", "manifold"):
        if manifold is None:
            raise ValueError(f"cost={cost!r} requires a Manifold instance.")
        x0_acc = x_0.to(dtype=acc_dtype)
        x1_acc = x_1.to(dtype=acc_dtype)
        d = manifold.dist(x0_acc.unsqueeze(1), x1_acc.unsqueeze(0)).to(dtype=acc_dtype)
        if d.shape != (batch_size, batch_size):
            raise ValueError(
                f"manifold.dist must return shape ({batch_size}, {batch_size}), got {tuple(d.shape)}."
            )
        if not normalize_cost:
            if cost == "manifold_sq":
                # Pre-scale d in float64 (off MPS) before squaring and defer
                # (log_ds, log_ds) so large distances (e.g. 2e19 in float32) never
                # overflow d.square() and small normalized ratios (e.g. 1 / 1e19)
                # retain full precision without hitting the float32 exp(84) cap.
                scale_dt = torch.float32 if d.device.type == "mps" else torch.float64
                d_w = d if d.dtype == scale_dt else d.to(dtype=scale_dt)
                one_w = d_w.new_ones(())
                d_scale = d_w.detach().abs().amax()
                has_ds = (d_scale > 0.0) & torch.isfinite(d_scale)
                safe_ds = torch.where(has_ds, d_scale, one_w)
                d_n = d_w / safe_ds
                unit_m = d_n.square()
                unit_m = unit_m - unit_m.amin(dim=1, keepdim=True)
                unit_m = unit_m - unit_m.amin(dim=0, keepdim=True)
                log_ds = torch.log(safe_ds)
                return unit_m, (log_ds, log_ds)
            return d, None
        # Pre-scale d before squaring when normalize_cost=True so 1e-23 / 2e19 never underflow/overflow!
        one_a = d.new_ones(())
        d_scale = d.detach().abs().amax()
        has_ds = (d_scale > 0.0) & torch.isfinite(d_scale)
        safe_ds = torch.where(has_ds, d_scale, one_a)
        d_n = d / safe_ds
        unit_m = d_n.square() if cost == "manifold_sq" else d_n
        mean_c = unit_m.mean()
        has_scale = mean_c.detach() > 0.0
        scale_c = torch.where(has_scale, mean_c, one_a)
        return unit_m / scale_c, None

    x0_flat = x_0.reshape(batch_size, -1).to(dtype=acc_dtype)
    x1_flat = x_1.reshape(batch_size, -1).to(dtype=acc_dtype)
    if x0_flat.shape[1] == 0:
        zero_c = x0_flat.new_zeros((batch_size, batch_size))
        if torch.is_grad_enabled() and (
            x0_flat.requires_grad
            or x1_flat.requires_grad
            or (not _is_compiling() and torch._C._are_functorch_transforms_active())
        ):
            zero_c = zero_c + (x0_flat.sum() + x1_flat.sum()) * 0.0
        return zero_c, None

    one_a = x0_flat.new_ones(())
    sym_batch = isinstance(batch_size, torch.SymInt)
    if cost == "sq_euclidean" and not normalize_cost:
        # For unnormalized sq_euclidean, every row-only or col-only shift leaves
        # the exact entropic OT plan invariant. Work in float64 off MPS for
        # float64 inputs, a symbolic batch size, inputs with at most 1M elements
        # or B * B * D <= 16M; otherwise use acc_dtype to keep large-batch CUDA
        # throughput fast. Combine a differentiable per-coordinate
        # gate with a differentiable global orthogonality gate, blending direct
        # squared differences with the pure cross-term -2 (w*a_u) @ (w*b_u)^T.
        feat_all = x0_flat.shape[1]
        use_f64_work = x_0.device.type != "mps" and (
            acc_dtype == torch.float64
            or sym_batch
            or x0_flat.numel() <= 1_000_000
            or batch_size * batch_size * feat_all <= 16_000_000
        )
        work_dtype = torch.float64 if use_f64_work else acc_dtype
        x0_w = x0_flat if work_dtype == acc_dtype else x0_flat.to(dtype=work_dtype)
        x1_w = x1_flat if work_dtype == acc_dtype else x1_flat.to(dtype=work_dtype)
        one_w = x0_w.new_ones(())
        s0 = x0_w.detach().abs().amax()
        s1 = x1_w.detach().abs().amax()
        s0_safe = torch.where((s0 > 0.0) & torch.isfinite(s0), s0, one_w)
        s1_safe = torch.where((s1 > 0.0) & torch.isfinite(s1), s1, one_w)
        a0 = x0_w - x0_w.mean(dim=0, keepdim=True)
        b0 = x1_w - x1_w.mean(dim=0, keepdim=True)
        a0_ok = torch.isfinite(a0).all()
        b0_ok = torch.isfinite(b0).all()
        x0_s = x0_w / s0_safe
        x1_s = x1_w / s1_safe
        a_ov = x0_s - x0_s.mean(dim=0, keepdim=True)
        b_ov = x1_s - x1_s.mean(dim=0, keepdim=True)
        del x0_s, x1_s
        a = torch.where(a0_ok, a0, a_ov)
        b = torch.where(b0_ok, b0, b_ov)
        del a0, b0, a_ov, b_ov
        sa = a.detach().abs().amax()
        sb = b.detach().abs().amax()
        sa_safe = torch.where((sa > 0.0) & torch.isfinite(sa), sa, one_w)
        sb_safe = torch.where((sb > 0.0) & torch.isfinite(sb), sb, one_w)
        a_u = a / sa_safe
        b_u = b / sb_safe
        log_sa = torch.where(
            a0_ok, torch.log(sa_safe), torch.log(s0_safe) + torch.log(sa_safe)
        )
        log_sb = torch.where(
            b0_ok, torch.log(sb_safe), torch.log(s1_safe) + torch.log(sb_safe)
        )
        delta = log_sa - log_sb

        eps_d = 1e-300 if work_dtype == torch.float64 else 1e-30
        rd_raw = a.abs().amax(dim=0, keepdim=True)
        sd_raw = b.abs().amax(dim=0, keepdim=True)
        sa_live = a.abs().amax()
        sb_live = b.abs().amax()
        del a, b
        rd_l = torch.where(rd_raw.detach() > eps_d, rd_raw, one_w * eps_d)
        sd_l = torch.where(sd_raw.detach() > eps_d, sd_raw, one_w * eps_d)
        log_rd = torch.where(
            a0_ok, torch.log(rd_l), torch.log(s0_safe) + torch.log(rd_l)
        )
        log_sd = torch.where(
            b0_ok, torch.log(sd_l), torch.log(s1_safe) + torch.log(sd_l)
        )
        both_pos = (rd_raw.detach() > 0.0) & (sd_raw.detach() > 0.0)
        abs_dd = torch.where(both_pos, (log_rd - log_sd).abs(), one_w * 10.0)
        log_sa_l = torch.where(
            a0_ok,
            torch.log(torch.where(sa_live.detach() > eps_d, sa_live, one_w)),
            torch.log(s0_safe)
            + torch.log(torch.where(sa_live.detach() > eps_d, sa_live, one_w)),
        )
        log_sb_l = torch.where(
            b0_ok,
            torch.log(torch.where(sb_live.detach() > eps_d, sb_live, one_w)),
            torch.log(s1_safe)
            + torch.log(torch.where(sb_live.detach() > eps_d, sb_live, one_w)),
        )
        # Global orthogonality check catches rotated equal-scale orthogonal subspaces
        # where axis-aligned rd == sd on every coordinate (e.g. 45-degree rotation).
        # Normalize by live sa_live/sb_live (inv_sa_rel == 1 in value, degree 0 in
        # a and b) so log_orth_l is strictly scale-invariant in both FD and AD.
        inv_sa_rel = sa_safe / torch.where(sa_live.detach() > eps_d, sa_live, one_w)
        inv_sb_rel = sb_safe / torch.where(sb_live.detach() > eps_d, sb_live, one_w)
        c_cross_all = -2.0 * torch.matmul(a_u, b_u.transpose(0, 1))
        c_cross_all = (
            c_cross_all
            - 0.5 * c_cross_all.amin(dim=1, keepdim=True)
            - 0.5 * c_cross_all.amin(dim=0, keepdim=True)
        )
        self_raw = (a_u * a_u).sum(dim=-1).amax() * (inv_sa_rel * inv_sa_rel) + (
            b_u * b_u
        ).sum(dim=-1).amax() * (inv_sb_rel * inv_sb_rel)
        cross_raw = c_cross_all.abs().amax() * (inv_sa_rel * inv_sb_rel)
        self_l = torch.where(self_raw.detach() > eps_d, self_raw, one_w * eps_d)
        cross_l = torch.where(cross_raw.detach() > eps_d, cross_raw, one_w * eps_d)
        log_orth_l = torch.log(self_l) - torch.log(cross_l)
        del c_cross_all

        metric_d = torch.maximum(
            torch.maximum(abs_dd, (log_sa_l - log_sb_l).abs()), log_orth_l
        )
        metric_det = metric_d.detach()
        u_d = ((metric_d - 4.0) * 0.5).clamp(min=0.0, max=1.0)
        # Complementary smootherstep in v_d = (6 - metric_d) / 2 avoids 1 - beta_d
        # cancellation near metric_d == 6.0 so sqrt(m_sq) stays strictly positive
        # for every metric_d < 6.0 across forward AD and 2nd-order reverse AD.
        v_d = ((6.0 - metric_d) * 0.5).clamp(min=0.0, max=1.0)
        w_sq_raw = u_d * u_d * u_d * (u_d * (6.0 * u_d - 15.0) + 10.0)
        m_sq_raw = v_d * v_d * v_d * (v_d * (6.0 * v_d - 15.0) + 10.0)
        m_sq = torch.where(metric_det >= 6.0, one_w, m_sq_raw)
        w_sq = torch.where(metric_det <= 4.0, one_w, w_sq_raw)
        m_d = torch.where(metric_det >= 6.0, m_sq.new_zeros(()), torch.sqrt(m_sq))
        w_d = torch.where(metric_det <= 4.0, w_sq.new_zeros(()), torch.sqrt(w_sq))

        half_d = 0.5 * delta.clamp(min=-6.0, max=6.0)
        a_w = (a_u * m_d) * torch.exp(half_d)
        b_w = (b_u * m_d) * torch.exp(-half_d)
        feat_w = x0_w.shape[1]
        d_chunk_all = max(1, 2_000_000 // max(1, batch_size * batch_size))
        small_work = (not sym_batch) and (-(-feat_w // d_chunk_all) <= 8)
        in_ft_w = not _is_compiling() and torch._C._are_functorch_transforms_active()
        has_fwd_w = (
            not _is_compiling()
            and not in_ft_w
            and (
                torch.autograd.forward_ad.unpack_dual(a_w).tangent is not None
                or torch.autograd.forward_ad.unpack_dual(b_w).tangent is not None
            )
        )
        if sym_batch:
            r_sym = (a_w.unsqueeze(1) - b_w.unsqueeze(0)).square()
            r_sym = r_sym - r_sym.amin(dim=1, keepdim=True)
            r_sym = r_sym - r_sym.amin(dim=0, keepdim=True)
            c_diff = r_sym.sum(dim=-1)
        elif small_work:
            # Subtract row & column minima per coordinate BEFORE summing across
            # features so constant-offset large coordinates (e.g. a[:,0]=+-1e9,
            # b[:,0]=+-2e9) cancel to exact 0 inside blocks instead of swamping
            # smaller features.
            c_diff = x0_w.new_zeros((batch_size, batch_size))
            for d0 in range(0, feat_w, d_chunk_all):
                d1 = min(feat_w, d0 + d_chunk_all)
                r_ch = (
                    a_w[:, d0:d1].unsqueeze(1) - b_w[:, d0:d1].unsqueeze(0)
                ).square()
                r_ch = r_ch - r_ch.amin(dim=1, keepdim=True)
                r_ch = r_ch - r_ch.amin(dim=0, keepdim=True)
                c_diff = c_diff + r_ch.sum(dim=-1)
        elif not (has_fwd_w or _is_compiling() or in_ft_w):
            if a_w.requires_grad or b_w.requires_grad:
                c_diff = _SqEuclideanCdistFn.apply(a_w, b_w)
            else:
                c_diff = torch.cdist(
                    a_w, b_w, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
                ).square()
        else:
            r_rows = max(1, 4_000_000 // max(1, batch_size * feat_w))
            # Explicit loop (not a comprehension) so a_w / b_w are not closure cells:
            # `del` of a cell emits DELETE_DEREF, which Dynamo on PyTorch 2.1-2.14
            # (Python 3.10/3.11) cannot trace under fullgraph=True.
            c_rows = []
            for i0 in range(0, batch_size, r_rows):
                c_rows.append(
                    (a_w[i0 : i0 + r_rows].unsqueeze(1) - b_w.unsqueeze(0))
                    .square()
                    .sum(dim=-1)
                )
            c_diff = torch.cat(c_rows, dim=0)
        del a_w, b_w

        # Pure cross-term -2 (w*a_u) @ (w*b_u)^T with symmetric half-row-min +
        # half-col-min shift (always >= 0) so symmetric cross-costs converge fast.
        c_cross = -2.0 * torch.matmul(a_u * w_d, (b_u * w_d).transpose(0, 1))
        del a_u, b_u
        c_cross = (
            c_cross
            - 0.5 * c_cross.amin(dim=1, keepdim=True)
            - 0.5 * c_cross.amin(dim=0, keepdim=True)
        )
        c_w = c_diff + c_cross
        c_w = c_w - c_w.amin(dim=1, keepdim=True)
        c_w = c_w - c_w.amin(dim=0, keepdim=True)
        scale_dt = torch.float32 if x_0.device.type == "mps" else torch.float64
        return c_w, (log_sa.to(dtype=scale_dt), log_sb.to(dtype=scale_dt))

    # Subtract shared per-coordinate mean ONLY on coordinates whose values share one
    # sign and sit far from zero relative to their spread (e.g. [1e7, 1e7+1, 1e7+2]
    # or tiny shifted [3*2^-80 + k*2^-102]). Using (lo > 0) | (hi < 0) avoids lo*hi
    # underflow on tiny values, and min(|lo|, |hi|) > span prevents skewed batches
    # like [1e7, 1e7+1, 1e9, ..., 1e9] from colliding small entries.
    s_init = torch.maximum(x0_flat.detach().abs().amax(), x1_flat.detach().abs().amax())
    has_si = (s_init > 0.0) & torch.isfinite(s_init)
    safe_si = torch.where(has_si, s_init, one_a)
    lo_c = torch.minimum(
        x0_flat.detach().amin(dim=0, keepdim=True),
        x1_flat.detach().amin(dim=0, keepdim=True),
    )
    hi_c = torch.maximum(
        x0_flat.detach().amax(dim=0, keepdim=True),
        x1_flat.detach().amax(dim=0, keepdim=True),
    )
    c_mean = 0.5 * x0_flat.detach().mean(
        dim=0, keepdim=True
    ) + 0.5 * x1_flat.detach().mean(dim=0, keepdim=True)
    use_shift = ((lo_c > 0.0) | (hi_c < 0.0)) & (
        torch.minimum(lo_c.abs(), hi_c.abs()) > (hi_c - lo_c)
    )
    c_raw = torch.where(use_shift, c_mean, c_mean.new_zeros(()))
    a_raw = x0_flat - c_raw
    b_raw = x1_flat - c_raw
    raw_ok = torch.isfinite(a_raw).all() & torch.isfinite(b_raw).all()

    x0_s = x0_flat / safe_si
    x1_s = x1_flat / safe_si
    c_s = 0.5 * x0_s.detach().mean(dim=0, keepdim=True) + 0.5 * x1_s.detach().mean(
        dim=0, keepdim=True
    )
    a_ov = x0_s - c_s
    b_ov = x1_s - c_s

    a = torch.where(raw_ok, a_raw, a_ov)
    b = torch.where(raw_ok, b_raw, b_ov)
    pre_scale = torch.maximum(a.detach().abs().amax(), b.detach().abs().amax())
    has_pre = (pre_scale > 0.0) & torch.isfinite(pre_scale)
    safe_pre = torch.where(has_pre, pre_scale, one_a)
    a_n = a / safe_pre
    b_n = b / safe_pre

    # Up to 4M elements, use one unified 500k-element row-chunked squared-difference
    # reduction (~4.3 MiB vs 16.6 MiB HBM at B=256, D=32, bitwise no_grad == grad
    # parity on ULP near-ties, and 2nd-order vmap+grad on PyTorch 2.1-2.16). Above
    # 4M elements (e.g. B=1024, D=3072 or B=4096, D=32), restore main's exact
    # non-MM cdist dispatch on eager non-grad non-functorch calls and 4M-element
    # chunks elsewhere so large batches match main's CUDA speed and HBM.
    feat_dim = x0_flat.shape[1]
    elem_count = batch_size * batch_size * feat_dim
    chunk_budget = 500_000 if elem_count <= 4_000_000 else 4_000_000
    in_functorch = not _is_compiling() and torch._C._are_functorch_transforms_active()
    has_fwd_ad = (
        not _is_compiling()
        and not in_functorch
        and (
            torch.autograd.forward_ad.unpack_dual(a_n).tangent is not None
            or torch.autograd.forward_ad.unpack_dual(b_n).tangent is not None
        )
    )
    needs_grad = a_n.requires_grad or b_n.requires_grad or has_fwd_ad
    if sym_batch or elem_count <= chunk_budget:
        diff_n = a_n.unsqueeze(1) - b_n.unsqueeze(0)
        sq_dist_n = (diff_n * diff_n).sum(dim=-1)
        if cost == "sq_euclidean":
            unit_cost = sq_dist_n
        else:
            pos = sq_dist_n > 0.0
            unit_cost = torch.where(
                pos,
                torch.sqrt(torch.where(pos, sq_dist_n, one_a)),
                sq_dist_n,
            )
    elif (
        elem_count > 4_000_000
        and not needs_grad
        and not _is_compiling()
        and not in_functorch
    ):
        unit_cost = torch.cdist(
            a_n, b_n, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        )
        if cost == "sq_euclidean":
            unit_cost = unit_cost.square()
    else:
        row_chunk = max(1, chunk_budget // max(1, batch_size * feat_dim))
        sq_dist_n = torch.cat(
            [
                (a_n[i0 : i0 + row_chunk].unsqueeze(1) - b_n.unsqueeze(0))
                .square()
                .sum(dim=-1)
                for i0 in range(0, batch_size, row_chunk)
            ],
            dim=0,
        )
        if cost == "sq_euclidean":
            unit_cost = sq_dist_n
        else:
            pos = sq_dist_n > 0.0
            unit_cost = torch.where(
                pos,
                torch.sqrt(torch.where(pos, sq_dist_n, one_a)),
                sq_dist_n,
            )

    if normalize_cost:
        mean_u = unit_cost.mean()
        has_mean = mean_u.detach() > 0.0
        scale_u = torch.where(has_mean, mean_u, one_a)
        return unit_cost / scale_u, None
    # Unnormalized euclidean: defer total_scale in log-space so large coordinates
    # near finfo.max (e.g. +-2**127 in float32) never overflow safe_si * safe_pre.
    scale_dt = torch.float32 if x_0.device.type == "mps" else torch.float64
    log_pre = torch.log(safe_pre.to(dtype=scale_dt))
    log_si = torch.log(safe_si.to(dtype=scale_dt))
    log_total_scale = torch.where(raw_ok, log_pre, log_si + log_pre)
    unit_cost = unit_cost - unit_cost.amin(dim=1, keepdim=True)
    unit_cost = unit_cost - unit_cost.amin(dim=0, keepdim=True)
    return unit_cost, (log_total_scale, log_total_scale.new_zeros(()))


def _round_to_doubly_stochastic(plan: Tensor, target: Union[float, Tensor]) -> Tensor:
    """Altschuler-Weed-Rigollet (2017) exact projection onto ``U(target, target)``."""
    tiny = float(torch.finfo(plan.dtype).tiny)
    r_p = plan.sum(dim=1)
    x_s = (target / r_p.clamp_min(tiny)).clamp(max=1.0)
    p = plan * x_s.unsqueeze(1)
    c_p = p.sum(dim=0)
    y_s = (target / c_p.clamp_min(tiny)).clamp(max=1.0)
    p = p * y_s.unsqueeze(0)
    err_r = (target - p.sum(dim=1)).clamp_min(0.0)
    err_c = (target - p.sum(dim=0)).clamp_min(0.0)
    err_sum = err_r.sum()
    has_err = err_sum.detach() > 0.0
    safe_s = torch.where(has_err, err_sum, torch.ones_like(err_sum))
    corr = torch.where(
        has_err,
        (err_r.unsqueeze(1) * err_c.unsqueeze(0)) / safe_s,
        torch.zeros_like(p),
    )
    return p + corr


def sinkhorn_plan(
    x_0: Tensor,
    x_1: Tensor,
    *,
    reg: float = 0.05,
    num_iters: int = 100,
    cost: str = "sq_euclidean",
    manifold: Optional[Manifold] = None,
    normalize_cost: bool = True,
) -> Tensor:
    r"""Compute an entropic minibatch optimal transport plan via log-domain Sinkhorn.

    Implements minibatch OT coupling (Section 4.9.2 of *Flow Matching Guide and Code*,
    `arXiv:2412.06264 <https://arxiv.org/abs/2412.06264>`_) in pure PyTorch with
    no external solver dependencies, zero CUDA host synchronizations, and full
    ``torch.compile(..., fullgraph=True)`` compatibility.

    Solves the entropy-regularized Kantorovich problem on uniform empirical
    measures of size :math:`B`:

    .. math::

        P^* = \arg\min_{P \in U(\frac{1}{B}\mathbf{1}, \frac{1}{B}\mathbf{1})}
              \langle P, \tilde{C} \rangle + \varepsilon \sum_{i,j} P_{ij} (\log P_{ij} - 1),

    where :math:`\tilde{C} = C / \operatorname{mean}(C)` when ``normalize_cost=True``
    (or :math:`\tilde{C} = C` when ``normalize_cost=False``). Uses epsilon-scaling
    log-domain Sinkhorn updates followed by Altschuler-Weed-Rigollet marginal
    rounding so small ``reg`` values converge cleanly without underflow and both
    row and column marginals equal :math:`1 / B`.

    Args:
        x_0 (Tensor): Source minibatch tensor of shape ``(B, ...)`` (must be
            2-D ``(B, D)`` for manifold costs).
        x_1 (Tensor): Target minibatch tensor of shape ``(B, ...)`` matching
            ``x_0.shape`` and ``x_0.device``.
        reg (float): Positive entropic regularization strength
            :math:`\varepsilon > 0`. With sufficient ``num_iters``, smaller
            values concentrate around exact discrete OT while larger values
            approach the independent uniform plan :math:`1/B^2`; very small
            ``reg`` may require more iterations for tight primal optimality
            (marginals are always projected to :math:`1/B`). Defaults to
            ``0.05``. With ``normalize_cost=True`` the cost is divided by its
            mean, so ``reg`` must be small compared with the relative spread of
            the pair costs. That spread shrinks as the dimension grows: on
            CIFAR-sized images (``3 * 32 * 32`` values) the default plan is
            nearly uniform and the pairs are close to independent; use
            ``reg`` of about ``0.002`` there. For ``reg < 1e-3`` with
            ``normalize_cost=True``, the ``"sq_euclidean"`` and ``"euclidean"``
            costs of float32 and half inputs are computed in float64 (except
            on MPS) to keep near-ties, which can more than double the peak
            memory.
        num_iters (int): Number of log-domain Sinkhorn iterations (``>= 1``).
            Defaults to ``100``.
        cost (str): Ground cost metric: ``"sq_euclidean"`` (squared L2,
            2-Wasserstein), ``"euclidean"`` (L2, 1-Wasserstein),
            ``"manifold_sq"`` (squared Riemannian distance via ``manifold``),
            or ``"manifold"`` (Riemannian distance via ``manifold``). Defaults
            to ``"sq_euclidean"``.
        manifold (Optional[Manifold]): Riemannian manifold used when ``cost`` is
            ``"manifold_sq"`` or ``"manifold"``. Defaults to ``None``.
        normalize_cost (bool): If ``True``, divide the pairwise cost matrix by
            its mean (when positive, keeping normalization differentiable) so
            ``reg`` is scale-invariant across data scales. With ``False`` and
            ``cost="sq_euclidean"``, costs are centered and smoothly blended
            between scaled squared differences and the pure cross-term
            ``-2 a @ b^T``; they are computed in float64 (float32 on MPS) when
            ``x_0`` has at most 1M elements or ``B * B * D <= 16M``, and in the
            input precision otherwise (float32 for half or float32 inputs).
            A ``make_fx(..., tracing_mode="symbolic")`` trace has a symbolic
            batch size, so it always uses the per-coordinate path: it
            materializes a ``(B, B, D)`` float64 tensor, and after a finite
            ``num_iters`` its plan can differ from eager when eager uses the
            whole-matrix path (more than 8 chunks of ``2_000_000 // B**2``
            features). Defaults to ``True``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If shapes/devices do not match, ``reg <= 0``,
            ``num_iters < 1``, ``cost`` is unknown, ``manifold`` is passed
            with a Euclidean cost, non-2-D tensors are passed with a
            manifold cost, or ``manifold.dist`` does not return shape
            ``(B, B)``.

    Returns:
        Tensor: Doubly-stochastic coupling matrix ``P`` of shape ``(B, B)``
        (with rows and columns summing to ``1 / B`` and total sum ``1.0``) in
        the promoted floating-point dtype of ``x_0`` and ``x_1``.
    """
    if not isinstance(x_0, Tensor) or not x_0.is_floating_point():
        raise TypeError(
            f"x_0 must be a floating-point tensor, got {type(x_0).__name__ if not isinstance(x_0, Tensor) else x_0.dtype}."
        )
    if not isinstance(x_1, Tensor) or not x_1.is_floating_point():
        raise TypeError(
            f"x_1 must be a floating-point tensor, got {type(x_1).__name__ if not isinstance(x_1, Tensor) else x_1.dtype}."
        )
    if x_0.shape != x_1.shape:
        raise ValueError(
            f"x_0 and x_1 must have identical shapes, got {tuple(x_0.shape)} and {tuple(x_1.shape)}."
        )
    reg_f, iters_i, out_dtype = _validate_ot_inputs(
        x_0, x_1, reg, num_iters, cost, manifold, normalize_cost
    )
    batch_size = x_0.shape[0]
    if batch_size == 0:
        empty_p = torch.empty((0, 0), device=x_0.device, dtype=out_dtype)
        if torch.is_grad_enabled() and (
            x_0.requires_grad
            or x_1.requires_grad
            or (not _is_compiling() and torch._C._are_functorch_transforms_active())
        ):
            empty_p = empty_p + (x_0.sum() + x_1.sum()).to(dtype=out_dtype) * 0.0
        return empty_p
    if batch_size == 1:
        finite = torch.isfinite(x_0).all() & torch.isfinite(x_1).all()
        one = torch.ones((1, 1), device=x_0.device, dtype=out_dtype)
        if torch.is_grad_enabled() and (
            x_0.requires_grad
            or x_1.requires_grad
            or (not _is_compiling() and torch._C._are_functorch_transforms_active())
        ):
            zero_x = x_0.new_zeros(())
            safe_x0 = torch.where(finite, x_0, zero_x)
            safe_x1 = torch.where(finite, x_1, zero_x)
            # Zero each element BEFORE summing so large finite singletons (e.g.
            # 40000 in fp16 or 2e38 in fp32) never overflow sum() * 0 -> NaN.
            one = (
                one
                + (safe_x0 * 0.0).sum().to(dtype=out_dtype)
                + (safe_x1 * 0.0).sum().to(dtype=out_dtype)
            )
        return torch.where(
            finite,
            one,
            one.new_full((), float("nan")),
        )

    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    min_reg = float(torch.finfo(acc_dtype).tiny)
    if reg_f < min_reg:
        raise ValueError(
            f"reg={reg} is below the smallest positive normal for {acc_dtype} ({min_reg}); "
            "use a larger reg or float64 inputs."
        )
    with _autocast_disabled(x_0.device.type):
        # For normalized Euclidean costs at very small reg (< 1e-3), 1 / reg amplifies
        # float32 rounding of the pair costs on near-ties by > 1e3x; compute the pairwise
        # cost, mean normalization and centering in float64 off MPS (up to 2.4x the peak
        # memory), then scale the small centered costs in acc_dtype. reg >= 1e-3 is
        # bitwise unchanged.
        cost_dtype = (
            torch.float64
            if (
                normalize_cost
                and cost in ("sq_euclidean", "euclidean")
                and acc_dtype == torch.float32
                and x_0.device.type != "mps"
                and reg_f < 1e-3
            )
            else acc_dtype
        )
        scaled_cost, deferred_log_scales = _pairwise_cost_matrix(
            x_0, x_1, cost, manifold, cost_dtype, normalize_cost
        )
        raw_non_finite = (~torch.isfinite(x_0)).any() | (~torch.isfinite(x_1)).any()
        non_finite = raw_non_finite | (~torch.isfinite(scaled_cost)).any()
        safe_cost = torch.where(non_finite, scaled_cost.new_zeros(()), scaled_cost)
        if deferred_log_scales is None:
            # Subtract row & column minima (kept differentiable so finite-iteration AD
            # matches finite differences even before full Sinkhorn convergence).
            safe_cost = safe_cost - safe_cost.amin(dim=1, keepdim=True)
            safe_cost = safe_cost - safe_cost.amin(dim=0, keepdim=True)
            safe_cost = safe_cost.to(dtype=acc_dtype)
        min_log_k = -1e30 if acc_dtype == torch.float32 else -1e200
        # Keep batch_size arithmetic on-device via torch.full so dynamic-shape compile
        # (SymInt batch_size on PyTorch 2.5+) works without math.log(SymInt) or CUDA syncs.
        b_scalar = torch.full((), batch_size, device=x_0.device, dtype=acc_dtype)
        log_marginal = -torch.log(b_scalar)
        u = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)
        v = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)

        # Pure reg-only geometric epsilon-scaling warm start when reg < 0.5
        # (independent of detached sa, sb so finite-iteration AD matches finite
        # differences and reg >= 0.5 incurs zero annealing overhead). For float64
        # inputs with reg < 0.5 / 2^10 (~4.88e-4), expand the annealing cap
        # logarithmically (~4 steps per halving) so very small reg values converge
        # to the true entropic log cross-ratio when num_iters allows. Float32
        # iterations keep the 40-step cap: their log-kernels (up to max(cost) / reg)
        # cannot resolve such reg, and the longer schedule makes unrolled gradients
        # overflow.
        reg_init = max(reg_f, 0.5)
        max_anneal = (
            40
            if acc_dtype != torch.float64
            else max(40, int(math.ceil(4.0 * math.log2(reg_init / reg_f))))
        )
        n_anneal = (
            min(iters_i // 2, max_anneal) if (reg_f < 0.5 and iters_i >= 10) else 0
        )
        if deferred_log_scales is not None:
            # Cap lf by finfo(safe_cost.dtype).max so scaling stays in safe_cost.dtype
            # (avoiding per-iteration float64 (B, B) conversions on float32 euclidean /
            # large sq_euclidean batches while keeping full float64 range when
            # safe_cost is float64), and cap annealing dual rescaling u, v at
            # log(-min_log_k) so u, v never outgrow saturated log_k_step.
            cost_dt = safe_cost.dtype
            scale_dt = deferred_log_scales[0].dtype
            max_log_cost = 700.0 if cost_dt == torch.float64 else 84.0
            c_max = safe_cost.detach().amax().to(dtype=scale_dt)
            log_c_max = torch.log(c_max.clamp_min(1.0))
            log_f_cap = max_log_cost - log_c_max
            log_uv_cap = min(max_log_cost, math.log(-min_log_k)) - log_c_max
            log_sa_sb = deferred_log_scales[0] + deferred_log_scales[1]
            if n_anneal > 0:
                ratio = (reg_f / reg_init) ** (1.0 / float(n_anneal))
                rk = reg_init
                for k in range(n_anneal):
                    rk = rk * ratio
                    lf_cur = (log_sa_sb - math.log(rk)).clamp(max=log_f_cap)
                    neg_scale = (-torch.exp(lf_cur)).to(dtype=cost_dt)
                    log_k_step = (
                        (safe_cost * neg_scale).clamp_min(min_log_k).to(dtype=acc_dtype)
                    )
                    u = log_marginal - torch.logsumexp(
                        log_k_step + v.unsqueeze(0), dim=1
                    )
                    v = log_marginal - torch.logsumexp(
                        log_k_step + u.unsqueeze(1), dim=0
                    )
                    if k + 1 < n_anneal:
                        lf_cur_uv = lf_cur.clamp(max=log_uv_cap)
                        lf_next_uv = (log_sa_sb - math.log(rk * ratio)).clamp(
                            max=log_uv_cap
                        )
                        scale_uv = torch.exp(lf_next_uv - lf_cur_uv).to(dtype=acc_dtype)
                        u = u * scale_uv
                        v = v * scale_uv
            lf_final = (log_sa_sb - math.log(reg_f)).clamp(max=log_f_cap)
            neg_scale_f = (-torch.exp(lf_final)).to(dtype=cost_dt)
            log_k = (safe_cost * neg_scale_f).clamp_min(min_log_k).to(dtype=acc_dtype)
        else:
            if n_anneal > 0:
                ratio = (reg_f / reg_init) ** (1.0 / float(n_anneal))
                log_cap = math.log(-min_log_k) - torch.log(
                    safe_cost.detach().amax().clamp_min(1.0)
                )
                rk = reg_init
                for k in range(n_anneal):
                    rk = rk * ratio
                    log_k_step = (safe_cost * (-1.0 / rk)).clamp_min(min_log_k)
                    u = log_marginal - torch.logsumexp(
                        log_k_step + v.unsqueeze(0), dim=1
                    )
                    v = log_marginal - torch.logsumexp(
                        log_k_step + u.unsqueeze(1), dim=0
                    )
                    if k + 1 < n_anneal:
                        lf_cur_c = torch.clamp(
                            log_cap.new_full((), -math.log(rk)), max=log_cap
                        )
                        lf_next_c = torch.clamp(
                            log_cap.new_full((), -math.log(rk * ratio)), max=log_cap
                        )
                        scale_uv = torch.exp(lf_next_c - lf_cur_c)
                        u = u * scale_uv
                        v = v * scale_uv
            log_k = (safe_cost * (-1.0 / reg_f)).clamp_min(min_log_k)
        if x_0.device.type == "cpu":
            # Pre-transpose once on CPU so v-updates reduce along contiguous dim=1
            # (1.23x-1.56x faster on CPU) without extra GPU HBM allocation.
            log_k_t = log_k.transpose(0, 1).contiguous()
            for _ in range(iters_i - n_anneal):
                u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
                v = log_marginal - torch.logsumexp(log_k_t + u.unsqueeze(0), dim=1)
        else:
            for _ in range(iters_i - n_anneal):
                u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
                v = log_marginal - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)

        plan = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
        plan = _round_to_doubly_stochastic(plan, torch.reciprocal(b_scalar))
        plan = torch.where(non_finite, plan.new_full((), float("nan")), plan)
    return plan.to(dtype=out_dtype)


def sample_ot_coupling(
    x_0: Tensor,
    x_1: Tensor,
    *,
    reg: float = 0.05,
    num_iters: int = 100,
    cost: str = "sq_euclidean",
    manifold: Optional[Manifold] = None,
    normalize_cost: bool = True,
    replace: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    r"""Sample minibatch-OT-coupled pairs ``(x_0_paired, x_1_paired)`` for flow matching.

    Computes the doubly-stochastic entropic OT plan :math:`P` via
    :func:`sinkhorn_plan` and draws coupled pairs ready to pass directly into
    ``path.sample(x_0=..., x_1=..., t=...)``:

    - When ``replace=True`` (default): keeps every source sample ``x_0[i]``
      once and draws its partner ``x_1[j_i]`` independently from row ``i`` of
      :math:`P` (giving a uniform marginal over ``x_1`` in expectation, while
      individual draws may repeat or omit some ``x_1`` elements).
    - When ``replace=False``: samples ``B`` distinct pairs ``(i_k, j_k)``
      jointly without replacement from the flattened coupling :math:`P`.

    Args:
        x_0 (Tensor): Source minibatch tensor of shape ``(B, ...)`` (must be
            2-D ``(B, D)`` for manifold costs).
        x_1 (Tensor): Target minibatch tensor of shape ``(B, ...)`` matching
            ``x_0.shape`` and ``x_0.device``.
        reg (float): Positive entropic regularization strength. Defaults to
            ``0.05``. With ``normalize_cost=True`` the cost is divided by its
            mean, so ``reg`` must be small compared with the relative spread of
            the pair costs. That spread shrinks as the dimension grows: on
            CIFAR-sized images (``3 * 32 * 32`` values) the default plan is
            nearly uniform and the pairs are close to independent; use
            ``reg`` of about ``0.002`` there. For ``reg < 1e-3`` with
            ``normalize_cost=True``, the ``"sq_euclidean"`` and ``"euclidean"``
            costs of float32 and half inputs are computed in float64 (except
            on MPS) to keep near-ties, which can more than double the peak
            memory.
        num_iters (int): Number of log-domain Sinkhorn iterations. Defaults to
            ``100``.
        cost (str): Ground cost metric (``"sq_euclidean"``, ``"euclidean"``,
            ``"manifold_sq"``, or ``"manifold"``). Defaults to
            ``"sq_euclidean"``.
        manifold (Optional[Manifold]): Riemannian manifold for manifold costs.
            Defaults to ``None``.
        normalize_cost (bool): Whether to normalize the cost matrix by its mean
            before applying ``reg``. Defaults to ``True``.
        replace (bool): If ``True``, sample conditional target indices per
            source row (with replacement across rows, preserving every ``x_0``
            element). If ``False``, sample ``B`` distinct pairs jointly from
            the flattened plan without replacement. Defaults to ``True``.
        generator (Optional[torch.Generator]): Optional RNG for reproducible
            sampling (must reside on ``x_0.device``). Defaults to ``None``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If inputs fail validation or contain non-finite values on
            CPU in eager mode.

    Returns:
        Tuple[Tensor, Tensor]: Coupled tensors ``(x_0_paired, x_1_paired)`` with
        the exact same shape, dtype, and device as ``(x_0, x_1)``.
    """
    if type(replace) is not bool:
        raise TypeError(f"replace must be a bool, got {type(replace).__name__}.")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}."
        )
    # Compute the discrete assignment indices under no_grad in at least float32 (avoiding
    # fp16/bf16 plan underflow before multinomial), then index and mask the original tensors
    # outside no_grad so gradients flow through x_0 / x_1 for both B == 1 and B > 1!
    i_idx: Optional[Tensor] = None
    j_idx: Optional[Tensor] = None
    plan_valid: Optional[Tensor] = None
    with torch.no_grad():
        if not isinstance(x_0, Tensor) or not x_0.is_floating_point():
            raise TypeError(
                f"x_0 must be a floating-point tensor, got {type(x_0).__name__ if not isinstance(x_0, Tensor) else x_0.dtype}."
            )
        if not isinstance(x_1, Tensor) or not x_1.is_floating_point():
            raise TypeError(
                f"x_1 must be a floating-point tensor, got {type(x_1).__name__ if not isinstance(x_1, Tensor) else x_1.dtype}."
            )
        if generator is not None:
            gen_dev = generator.device
            if gen_dev.type != x_0.device.type or (
                gen_dev.index is not None and gen_dev.index != x_0.device.index
            ):
                raise ValueError(
                    f"generator device ({gen_dev}) must match x_0.device ({x_0.device})."
                )
        out_dtype = _promoted_float_dtype(x_0, x_1)
        plan_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        plan_acc = sinkhorn_plan(
            x_0.to(dtype=plan_dtype),
            x_1.to(dtype=plan_dtype),
            reg=reg,
            num_iters=num_iters,
            cost=cost,
            manifold=manifold,
            normalize_cost=normalize_cost,
        )
        batch_size = x_0.shape[0]
        if batch_size == 0:
            return x_0, x_1
        plan_valid = torch.isfinite(plan_acc).all()
        in_functorch = (
            not _is_compiling() and torch._C._are_functorch_transforms_active()
        )
        is_traced = _is_compiling() or in_functorch or _is_proxy_or_fake(plan_valid)
        if x_0.device.type == "cpu" and not is_traced and not bool(plan_valid.item()):
            raise ValueError(
                "sample_ot_coupling received non-finite values in x_0 or x_1."
            )
        if batch_size > 1:
            # Sanitize non-finite plans before torch.multinomial so CUDA never triggers a
            # process-fatal device-side assert on invalid NaN/Inf inputs (zero CUDA syncs!).
            unif_val = torch.reciprocal(
                torch.full(
                    (), batch_size * batch_size, device=x_0.device, dtype=plan_dtype
                )
            )
            unif_fallback = unif_val.expand_as(plan_acc)
            safe_plan = torch.where(plan_valid, plan_acc.clamp_min(0.0), unif_fallback)

            if replace:
                row_sums = safe_plan.sum(dim=-1, keepdim=True).clamp_min(
                    float(torch.finfo(plan_dtype).tiny)
                )
                row_probs = safe_plan / row_sums
                j_idx = torch.multinomial(
                    row_probs, num_samples=1, replacement=True, generator=generator
                ).squeeze(-1)
            else:
                flat_probs = safe_plan.reshape(-1)
                tiny_p = float(torch.finfo(plan_dtype).tiny)
                flat_probs = flat_probs / flat_probs.sum().clamp_min(tiny_p)
                # PyTorch 2.1-2.5 caps torch.multinomial at 2^24 categories (B = 4096);
                # use exact Gumbel-top-k (Plackett-Luce) without replacement above 2^24.
                if flat_probs.numel() <= (1 << 24):
                    pair_idx = torch.multinomial(
                        flat_probs,
                        num_samples=batch_size,
                        replacement=False,
                        generator=generator,
                    )
                else:
                    # Exact Plackett-Luce / Gumbel-top-k via Exponential(1) draws
                    # avoids upper-tail truncation near u -> 1 in float32.
                    exp_noise = (
                        torch.empty_like(flat_probs)
                        .exponential_(generator=generator)
                        .clamp_min(tiny_p)
                    )
                    scores = torch.where(
                        flat_probs > 0.0,
                        torch.log(flat_probs.clamp_min(tiny_p)) - torch.log(exp_noise),
                        flat_probs.new_full((), float("-inf")),
                    )
                    pair_idx = torch.topk(scores, k=batch_size, sorted=False).indices
                i_idx = torch.div(pair_idx, batch_size, rounding_mode="floor")
                j_idx = pair_idx % batch_size

    out_0 = x_0 if i_idx is None else x_0.index_select(0, i_idx)
    out_1 = x_1 if j_idx is None else x_1.index_select(0, j_idx)
    if x_0.device.type != "cpu" or is_traced:
        out_0 = torch.where(plan_valid, out_0, out_0.new_full((), float("nan")))
        out_1 = torch.where(plan_valid, out_1, out_1.new_full((), float("nan")))
    return out_0, out_1
