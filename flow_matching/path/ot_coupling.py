# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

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
    if not (math.isfinite(out) and out > 0.0):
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
    is ``(log_sa, log_sb)`` for unnormalized ``sq_euclidean`` so
    ``sinkhorn_plan`` can apply ``exp((log_sa + log_sb - log(eps)).clamp(...))``
    in log-space without overflowing ``sa * sb / eps``; for all other costs
    ``deferred_log_scales`` is ``None``.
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
            return (d.square() if cost == "manifold_sq" else d), None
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

    # For unnormalized sq_euclidean, every row-only or col-only shift leaves the
    # exact entropic OT plan invariant. Evaluate the centered unit-scaled form:
    #   C_unit = w_a * (||a_u||^2 - mean) + w_b * (||b_u||^2 - mean) - 2 a_u @ b_u^T
    # in float64 (float32 on MPS, avoiding TF32 matmul truncation) where w_a, w_b
    # smoothly decay via exp(+-delta - softplus(2 * (|delta| - 8))) at extreme
    # scale ratios (|log(sa/sb)| >> 8): C^inf everywhere (no threshold jump for
    # gradcheck), exact ||a - b||^2 at normal scales (fast Sinkhorn convergence),
    # zero ||a||^2 - 2 a.b cancellation when self-norms are constant or huge,
    # O(B^2) memory, and row/col minima subtracted in float64 before returning
    # non-negative uc_shifted with deferred log-scales (log_sa, log_sb).
    one_a = x0_flat.new_ones(())
    if cost == "sq_euclidean" and not normalize_cost:
        feat_all = x_0[0].numel() if batch_size > 0 else 0
        d_chunk_all = max(1, 2_000_000 // max(1, batch_size * batch_size))
        small_work = -(-feat_all // d_chunk_all) <= 8
        work_dtype = (
            torch.float32
            if x_0.device.type == "mps"
            else (torch.float64 if small_work else acc_dtype)
        )
        x0_w = x_0.reshape(batch_size, -1).to(dtype=work_dtype)
        x1_w = x_1.reshape(batch_size, -1).to(dtype=work_dtype)
        one_w = x0_w.new_ones(())
        s0 = x0_w.detach().abs().amax()
        s1 = x1_w.detach().abs().amax()
        s0_safe = torch.where((s0 > 0.0) & torch.isfinite(s0), s0, one_w)
        s1_safe = torch.where((s1 > 0.0) & torch.isfinite(s1), s1, one_w)
        a0 = x0_w - x0_w.mean(dim=0, keepdim=True)
        b0 = x1_w - x1_w.mean(dim=0, keepdim=True)
        x0_s = x0_w / s0_safe
        x1_s = x1_w / s1_safe
        a_ov = (x0_s - x0_s.mean(dim=0, keepdim=True)) * s0_safe
        b_ov = (x1_s - x1_s.mean(dim=0, keepdim=True)) * s1_safe
        a = torch.where(torch.isfinite(a0).all(), a0, a_ov)
        b = torch.where(torch.isfinite(b0).all(), b0, b_ov)
        sa = a.detach().abs().amax()
        sb = b.detach().abs().amax()
        sa_safe = torch.where((sa > 0.0) & torch.isfinite(sa), sa, one_w)
        sb_safe = torch.where((sb > 0.0) & torch.isfinite(sb), sb, one_w)
        a_u = a / sa_safe
        b_u = b / sb_safe
        log_sa = torch.log(sa_safe)
        log_sb = torch.log(sb_safe)
        delta = log_sa - log_sb
        abs_delta = delta.abs()
        sp = F.softplus(2.0 * (abs_delta - 8.0))
        # Smooth C^inf blend between direct scaled squared differences (exact
        # near-coincident cancellation like [0, 1e15, 1e15+1] where ||a||^2 + ||b||^2
        # - 2 a.b would lose 30 digits) and centered unit cross-cost (exact at
        # large scale mismatch like x=[-1e14,-1], y=[0,-1] or y=1e38*x).
        w_a = torch.exp(delta - sp)
        w_b = torch.exp(-delta - sp)
        a_sq = (a_u * a_u).sum(dim=-1)
        b_sq = (b_u * b_u).sum(dim=-1)
        a_sq_c = a_sq - a_sq.mean()
        b_sq_c = b_sq - b_sq.mean()
        c_cross = (
            (w_a * a_sq_c).unsqueeze(1)
            + (w_b * b_sq_c).unsqueeze(0)
            - 2.0 * torch.matmul(a_u, b_u.transpose(0, 1))
        )
        c_cross = c_cross - c_cross.amin(dim=1, keepdim=True)
        c_cross = c_cross - c_cross.amin(dim=0, keepdim=True)

        half_d = 0.5 * delta.clamp(min=-6.0, max=6.0)
        a_w = a_u * torch.exp(half_d)
        b_w = b_u * torch.exp(-half_d)
        # Subtract row & column minima per coordinate BEFORE summing across features
        # (OT-equivalent because sum_d (r_{ijd} - f_d(i) - g_d(j)) == ||a_i - b_j||^2
        # - F(i) - G(j)): eliminates cancellation from constant-norm orthogonal
        # coordinates even inside multi-block batches, with identical no_grad and
        # requires_grad values and bounded chunk memory.
        feat_w = x0_w.shape[1]
        if small_work:
            c_diff = x0_w.new_zeros((batch_size, batch_size))
            for d0 in range(0, feat_w, d_chunk_all):
                d1 = min(feat_w, d0 + d_chunk_all)
                r_ch = (
                    a_w[:, d0:d1].unsqueeze(1) - b_w[:, d0:d1].unsqueeze(0)
                ).square()
                r_ch = r_ch - r_ch.amin(dim=1, keepdim=True)
                r_ch = r_ch - r_ch.amin(dim=0, keepdim=True)
                c_diff = c_diff + r_ch.sum(dim=-1)
        elif (
            not (a_w.requires_grad or b_w.requires_grad)
            and not _is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad.unpack_dual(a_w).tangent is None
            and torch.autograd.forward_ad.unpack_dual(b_w).tangent is None
        ):
            # Many feature chunks, eager without grad: one exact non-MM cdist (as on main).
            c_diff = torch.cdist(
                a_w, b_w, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
            ).square()
        else:
            # Many feature chunks (e.g. B=1024, D=3072): use 4M-element row-chunked
            # direct squared differences in work_dtype with whole-matrix minima to
            # avoid D per-feature passes and O(D) saved autograd tensors.
            r_rows = max(1, 4_000_000 // max(1, batch_size * feat_w))
            c_diff = torch.cat(
                [
                    (a_w[i0 : i0 + r_rows].unsqueeze(1) - b_w.unsqueeze(0))
                    .square()
                    .sum(dim=-1)
                    for i0 in range(0, batch_size, r_rows)
                ],
                dim=0,
            )
        c_diff = c_diff - c_diff.amin(dim=1, keepdim=True)
        c_diff = c_diff - c_diff.amin(dim=0, keepdim=True)
        # 5th-order C^2 smootherstep on max(|delta|, log_orth) in [4, 6]:
        # - identically 0.0 for well-aligned similar scales (exact per-coord c_diff
        #   with zero cross-term cancellation leakage on [0, 1e13/14/15, +1] and
        #   multi-block orthogonal batches);
        # - identically 1.0 when scale mismatch |delta| >= 6 or global orthogonal
        #   self-norms dominate; C^2 smooth everywhere with zero 1st/2nd boundary derivs.
        eps_e = 1e-300 if work_dtype == torch.float64 else 1e-30
        self_e = (a_sq.detach().amax() + b_sq.detach().amax()).clamp_min(eps_e)
        cross_e = c_cross.detach().abs().amax().clamp_min(eps_e)
        log_orth = torch.log(self_e) - torch.log(cross_e)
        metric = torch.maximum(abs_delta, log_orth)
        u_b = ((metric - 4.0) * 0.5).clamp(min=0.0, max=1.0)
        blend = u_b * u_b * u_b * (u_b * (6.0 * u_b - 15.0) + 10.0)
        c_w = torch.where(
            metric <= 4.0,
            c_diff,
            torch.where(
                metric >= 6.0, c_cross, (1.0 - blend) * c_diff + blend * c_cross
            ),
        )
        # Return c_w in work_dtype (float64 off MPS) so sinkhorn_plan multiplies
        # by exp(log_sa + log_sb - log(eps)) BEFORE narrowing to acc_dtype,
        # avoiding float32 underflow when sa * sb > 1 / finfo(float32).tiny.
        return c_w, (log_sa, log_sb)

    # Subtract raw shared mean 0.5*mean(x0) + 0.5*mean(x1) directly first so shifted
    # batches (e.g. FP32 [1e7, 1e7+1, 1e7+2]) keep full mantissa precision before scaling;
    # fall back to L-inf pre-scaled centering only if raw mean overflows near finfo.max!
    s_init = torch.maximum(x0_flat.detach().abs().amax(), x1_flat.detach().abs().amax())
    has_si = (s_init > 0.0) & torch.isfinite(s_init)
    safe_si = torch.where(has_si, s_init, one_a)
    c_raw = 0.5 * x0_flat.detach().mean(
        dim=0, keepdim=True
    ) + 0.5 * x1_flat.detach().mean(dim=0, keepdim=True)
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
    total_scale = torch.where(raw_ok, safe_pre, safe_si * safe_pre)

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
    if elem_count <= chunk_budget:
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
    return (
        unit_cost
        * (total_scale * total_scale if cost == "sq_euclidean" else total_scale),
        None,
    )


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

    Implements minibatch OT coupling (Section 4.7 of *Flow Matching Guide and Code*,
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
            ``0.05``.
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
            ``cost="sq_euclidean"``, row and column minima are removed per
            feature in float64 (float32 on MPS) when this needs at most 8
            chunks of ``2_000_000 // B**2`` features; larger inputs use
            whole-matrix minima in the input precision, as in earlier
            versions. On the per-feature path, plans after a finite
            ``num_iters`` can differ from earlier versions; converged plans
            are the same. Defaults to ``True``.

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
        return torch.empty((0, 0), device=x_0.device, dtype=out_dtype)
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
        scaled_cost, deferred_log_scales = _pairwise_cost_matrix(
            x_0, x_1, cost, manifold, acc_dtype, normalize_cost
        )
        raw_non_finite = (~torch.isfinite(x_0)).any() | (~torch.isfinite(x_1)).any()
        non_finite = raw_non_finite | (~torch.isfinite(scaled_cost)).any()
        safe_cost = torch.where(non_finite, scaled_cost.new_zeros(()), scaled_cost)
        if deferred_log_scales is None:
            # Subtract row & column minima (kept differentiable so finite-iteration AD
            # matches finite differences even before full Sinkhorn convergence).
            safe_cost = safe_cost - safe_cost.amin(dim=1, keepdim=True)
            safe_cost = safe_cost - safe_cost.amin(dim=0, keepdim=True)
        min_log_k = -1e30 if acc_dtype == torch.float32 else -1e200
        # Keep batch_size arithmetic on-device via torch.full so dynamic-shape compile
        # (SymInt batch_size on PyTorch 2.5+) works without math.log(SymInt) or CUDA syncs.
        b_scalar = torch.full((), batch_size, device=x_0.device, dtype=acc_dtype)
        log_marginal = -torch.log(b_scalar)
        u = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)
        v = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)

        # Pure reg-only geometric epsilon-scaling warm start when reg < 0.5
        # (independent of detached sa, sb so finite-iteration AD matches finite
        # differences and reg >= 0.5 incurs zero annealing overhead).
        reg_init = max(reg_f, 0.5)
        n_anneal = min(iters_i // 2, 40) if (reg_f < 0.5 and iters_i >= 10) else 0
        if deferred_log_scales is not None:
            # Multiply safe_cost in work_dtype (float64 off MPS) by -exp(lf) BEFORE
            # clamping/narrowing to acc_dtype (avoiding a separate neg_cost (B, B) buffer),
            # while upper-capping only against finfo(work_dtype).max (no lower clamp).
            max_log_work = 700.0 if safe_cost.dtype == torch.float64 else 84.0
            c_max = safe_cost.detach().amax()
            log_f_cap = max_log_work - torch.log(c_max.clamp_min(1.0))
            log_sa_sb = deferred_log_scales[0] + deferred_log_scales[1]
            if n_anneal > 0:
                ratio = (reg_f / reg_init) ** (1.0 / float(n_anneal))
                rk = reg_init
                for k in range(n_anneal):
                    rk = rk * ratio
                    lf_cur = (log_sa_sb - math.log(rk)).clamp(max=log_f_cap)
                    log_k_step = (
                        (safe_cost * (-torch.exp(lf_cur)))
                        .clamp_min(min_log_k)
                        .to(dtype=acc_dtype)
                    )
                    u = log_marginal - torch.logsumexp(
                        log_k_step + v.unsqueeze(0), dim=1
                    )
                    v = log_marginal - torch.logsumexp(
                        log_k_step + u.unsqueeze(1), dim=0
                    )
                    if k + 1 < n_anneal:
                        lf_next = (log_sa_sb - math.log(rk * ratio)).clamp(
                            max=log_f_cap
                        )
                        scale_uv = torch.exp(lf_next - lf_cur).to(dtype=acc_dtype)
                        u = u * scale_uv
                        v = v * scale_uv
            lf_final = (log_sa_sb - math.log(reg_f)).clamp(max=log_f_cap)
            log_k = (
                (safe_cost * (-torch.exp(lf_final)))
                .clamp_min(min_log_k)
                .to(dtype=acc_dtype)
            )
        else:
            if n_anneal > 0:
                ratio = (reg_f / reg_init) ** (1.0 / float(n_anneal))
                inv_ratio = 1.0 / ratio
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
                        u = u * inv_ratio
                        v = v * inv_ratio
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
            ``0.05``.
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
        if (
            x_0.device.type == "cpu"
            and not _is_compiling()
            and not in_functorch
            and not bool(plan_valid.item())
        ):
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
    if x_0.device.type != "cpu" or _is_compiling() or in_functorch:
        out_0 = torch.where(plan_valid, out_0, out_0.new_full((), float("nan")))
        out_1 = torch.where(plan_valid, out_1, out_1.new_full((), float("nan")))
    return out_0, out_1
