# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, Optional, Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import _is_compiling, _promoted_float_dtype
from flow_matching.utils.manifolds.so3 import _autocast_disabled

_VALID_OT_COSTS = ("sq_euclidean", "euclidean", "manifold_sq", "manifold")
_UNPACK_DUAL: Callable[[Tensor], Any] = torch.autograd.forward_ad.unpack_dual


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
) -> Tensor:
    """Compute scale-safe ``(B, B)`` pairwise ground cost matrix in ``acc_dtype``."""
    batch_size = x_0.shape[0]
    if cost in ("manifold_sq", "manifold"):
        if manifold is None:
            raise ValueError(f"cost={cost!r} requires a Manifold instance.")
        x0_acc = x_0.to(dtype=acc_dtype)
        x1_acc = x_1.to(dtype=acc_dtype)
        d = manifold.dist(x0_acc.unsqueeze(1), x1_acc.unsqueeze(0)).to(dtype=acc_dtype)
        if not normalize_cost:
            return d.square() if cost == "manifold_sq" else d
        # Pre-scale d before squaring when normalize_cost=True so 1e-23 / 2e19 never underflow/overflow!
        d_scale = d.detach().abs().amax()
        has_ds = (d_scale > 0.0) & torch.isfinite(d_scale)
        safe_ds = torch.where(has_ds, d_scale, torch.ones_like(d_scale))
        d_n = d / safe_ds
        unit_m = d_n.square() if cost == "manifold_sq" else d_n
        mean_c = unit_m.mean()
        has_scale = mean_c.detach() > 0.0
        scale_c = torch.where(has_scale, mean_c, torch.ones_like(mean_c))
        return unit_m / scale_c

    x0_flat = x_0.reshape(batch_size, -1).to(dtype=acc_dtype)
    x1_flat = x_1.reshape(batch_size, -1).to(dtype=acc_dtype)
    if x0_flat.shape[1] == 0:
        return torch.zeros((batch_size, batch_size), device=x_0.device, dtype=acc_dtype)

    # For unnormalized sq_euclidean, subtracting separate source and target means adds only
    # pure row/column potentials (leaving the OT coupling invariant while avoiding catastrophic
    # offset cancellation when e.g. x_0=[0,1] and x_1=[1e6, 1e6+1]). Otherwise subtract a
    # shared mean after detached L-inf pre-scaling so mean(C) and Euclidean distances stay exact.
    if cost == "sq_euclidean" and not normalize_cost:
        s0 = x0_flat.detach().abs().amax()
        s1 = x1_flat.detach().abs().amax()
        s0_safe = torch.where((s0 > 0.0) & torch.isfinite(s0), s0, torch.ones_like(s0))
        s1_safe = torch.where((s1 > 0.0) & torch.isfinite(s1), s1, torch.ones_like(s1))
        a0 = x0_flat - x0_flat.detach().mean(dim=0, keepdim=True)
        b0 = x1_flat - x1_flat.detach().mean(dim=0, keepdim=True)
        c0_s = (x0_flat / s0_safe).detach().mean(dim=0, keepdim=True)
        c1_s = (x1_flat / s1_safe).detach().mean(dim=0, keepdim=True)
        a_ov = (x0_flat / s0_safe - c0_s) * s0_safe
        b_ov = (x1_flat / s1_safe - c1_s) * s1_safe
        a = torch.where(torch.isfinite(a0).all(), a0, a_ov)
        b = torch.where(torch.isfinite(b0).all(), b0, b_ov)
        pre_scale = torch.maximum(a.detach().abs().amax(), b.detach().abs().amax())
        has_pre = (pre_scale > 0.0) & torch.isfinite(pre_scale)
        safe_pre = torch.where(has_pre, pre_scale, torch.ones_like(pre_scale))
        a_n = a / safe_pre
        b_n = b / safe_pre
        total_scale = safe_pre
    else:
        # Subtract raw shared mean 0.5*mean(x0) + 0.5*mean(x1) directly first so shifted
        # batches (e.g. FP32 [1e7, 1e7+1, 1e7+2]) keep full mantissa precision before scaling;
        # fall back to L-inf pre-scaled centering only if raw mean overflows near finfo.max!
        s_init = torch.maximum(
            x0_flat.detach().abs().amax(), x1_flat.detach().abs().amax()
        )
        has_si = (s_init > 0.0) & torch.isfinite(s_init)
        safe_si = torch.where(has_si, s_init, torch.ones_like(s_init))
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
        safe_pre = torch.where(has_pre, pre_scale, torch.ones_like(pre_scale))
        a_n = a / safe_pre
        b_n = b / safe_pre
        total_scale = torch.where(raw_ok, safe_pre, safe_si * safe_pre)

    # Direct differences for small tensors; exact O(B^2)-memory non-MM cdist for eager
    # non-grad large tensors (avoiding the D <= 32 memory cliff at large B); and chunked
    # squared differences for grad-enabled, forward-AD (jvp), or compiled large tensors
    # (avoiding PyTorch's unsupported _cdist_forward under compiled forward AD, with zero
    # dot-product cancellation and smooth exact 0 gradient at a_i == b_j; note autograd
    # retains O(B^2 * D) intermediate activations until backward).
    has_fwd_ad = not _is_compiling() and (
        _UNPACK_DUAL(a_n).tangent is not None or _UNPACK_DUAL(b_n).tangent is not None
    )
    needs_grad = a_n.requires_grad or b_n.requires_grad or has_fwd_ad
    feat_dim = x0_flat.shape[1]
    if batch_size * batch_size * feat_dim <= 4_000_000:
        diff_n = a_n.unsqueeze(1) - b_n.unsqueeze(0)
        sq_dist_n = (diff_n * diff_n).sum(dim=-1)
    elif not needs_grad and not _is_compiling():
        sq_dist_n = torch.cdist(
            a_n, b_n, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
    else:
        row_chunk = max(1, 4_000_000 // max(1, batch_size * feat_dim))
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
            torch.sqrt(torch.where(pos, sq_dist_n, torch.ones_like(sq_dist_n))),
            sq_dist_n,
        )

    if normalize_cost:
        mean_u = unit_cost.mean()
        has_mean = mean_u.detach() > 0.0
        scale_u = torch.where(has_mean, mean_u, torch.ones_like(mean_u))
        return unit_cost / scale_u
    return unit_cost * (
        total_scale * total_scale if cost == "sq_euclidean" else total_scale
    )


def _round_to_doubly_stochastic(plan: Tensor, target: float) -> Tensor:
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
            ``reg`` is scale-invariant across data scales. Defaults to ``True``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If shapes/devices do not match, ``reg <= 0``,
            ``num_iters < 1``, ``cost`` is unknown, ``manifold`` is passed
            with a Euclidean cost, or non-2-D tensors are passed with a
            manifold cost.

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
        return torch.where(
            finite,
            torch.ones((1, 1), device=x_0.device, dtype=out_dtype),
            torch.full((1, 1), float("nan"), device=x_0.device, dtype=out_dtype),
        )

    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    min_reg = float(torch.finfo(acc_dtype).tiny)
    if reg_f < min_reg:
        raise ValueError(
            f"reg={reg} is below the smallest positive normal for {acc_dtype} ({min_reg}); "
            "use a larger reg or float64 inputs."
        )
    with _autocast_disabled(x_0.device.type):
        scaled_cost = _pairwise_cost_matrix(
            x_0, x_1, cost, manifold, acc_dtype, normalize_cost
        )
        non_finite = (~torch.isfinite(scaled_cost)).any()
        safe_cost = torch.where(non_finite, torch.zeros_like(scaled_cost), scaled_cost)
        # Subtract row & column minima (pure OT potential shifts that leave the plan identical)
        # and cap log_k magnitude so tiny reg (e.g. finfo.tiny) never overflows to -inf - (-inf) = NaN!
        safe_cost = safe_cost - safe_cost.detach().amin(dim=1, keepdim=True)
        safe_cost = safe_cost - safe_cost.detach().amin(dim=0, keepdim=True)
        min_log_k = -1e30 if acc_dtype == torch.float32 else -1e200

        log_marginal = -math.log(batch_size)
        u = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)
        v = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)

        # Geometric epsilon-scaling warm start for small reg accelerates convergence
        # on nearly-degenerate assignments (e.g. reg=1e-3, num_iters=100) while remaining smooth.
        reg_init = max(reg_f, 0.5)
        n_anneal = min(iters_i // 2, 40) if (reg_f < 0.5 and iters_i >= 10) else 0
        if n_anneal == 0:
            log_k = (-safe_cost / reg_f).clamp_min(min_log_k)
            for _ in range(iters_i):
                u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
                v = log_marginal - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)
        else:
            for k in range(n_anneal):
                rk = reg_init * ((reg_f / reg_init) ** ((k + 1) / float(n_anneal)))
                log_k_step = (-safe_cost / rk).clamp_min(min_log_k)
                u = log_marginal - torch.logsumexp(log_k_step + v.unsqueeze(0), dim=1)
                v = log_marginal - torch.logsumexp(log_k_step + u.unsqueeze(1), dim=0)
                if k + 1 < n_anneal:
                    rk_next = reg_init * (
                        (reg_f / reg_init) ** ((k + 2) / float(n_anneal))
                    )
                    scale_uv = rk / rk_next
                    u = u * scale_uv
                    v = v * scale_uv
            log_k = (-safe_cost / reg_f).clamp_min(min_log_k)
            for _ in range(iters_i - n_anneal):
                u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
                v = log_marginal - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)

        plan = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
        plan = _round_to_doubly_stochastic(plan, 1.0 / float(batch_size))
        plan = torch.where(non_finite, torch.full_like(plan, float("nan")), plan)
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
    # fp16/bf16 plan underflow before multinomial), then index the original tensors outside
    # no_grad so gradients flow through x_0 / x_1 if they require grad.
    with torch.no_grad():
        if not isinstance(x_0, Tensor) or not x_0.is_floating_point():
            raise TypeError(
                f"x_0 must be a floating-point tensor, got {type(x_0).__name__ if not isinstance(x_0, Tensor) else x_0.dtype}."
            )
        if not isinstance(x_1, Tensor) or not x_1.is_floating_point():
            raise TypeError(
                f"x_1 must be a floating-point tensor, got {type(x_1).__name__ if not isinstance(x_1, Tensor) else x_1.dtype}."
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
        if batch_size == 1:
            plan_valid_1 = torch.isfinite(plan_acc).all()
            if (
                x_0.device.type == "cpu"
                and not _is_compiling()
                and not bool(plan_valid_1.item())
            ):
                raise ValueError(
                    "sample_ot_coupling received non-finite values in x_0 or x_1."
                )
            if x_0.device.type != "cpu" or _is_compiling():
                return (
                    torch.where(plan_valid_1, x_0, torch.full_like(x_0, float("nan"))),
                    torch.where(plan_valid_1, x_1, torch.full_like(x_1, float("nan"))),
                )
            return x_0, x_1

        plan_valid = torch.isfinite(plan_acc).all()
        if (
            x_0.device.type == "cpu"
            and not _is_compiling()
            and not bool(plan_valid.item())
        ):
            raise ValueError(
                "sample_ot_coupling received non-finite values in x_0 or x_1."
            )

        # Sanitize non-finite plans before torch.multinomial so CUDA never triggers a
        # process-fatal device-side assert on invalid NaN/Inf inputs (zero CUDA syncs!).
        unif_fallback = torch.full_like(plan_acc, 1.0 / float(batch_size * batch_size))
        safe_plan = torch.where(plan_valid, plan_acc.clamp_min(0.0), unif_fallback)

        if replace:
            row_sums = safe_plan.sum(dim=-1, keepdim=True).clamp_min(
                float(torch.finfo(plan_dtype).tiny)
            )
            row_probs = safe_plan / row_sums
            j_idx = torch.multinomial(
                row_probs, num_samples=1, replacement=True, generator=generator
            ).squeeze(-1)
            i_idx: Optional[Tensor] = None
        else:
            flat_probs = safe_plan.reshape(-1)
            flat_probs = flat_probs / flat_probs.sum().clamp_min(
                float(torch.finfo(plan_dtype).tiny)
            )
            pair_idx = torch.multinomial(
                flat_probs,
                num_samples=batch_size,
                replacement=False,
                generator=generator,
            )
            i_idx = torch.div(pair_idx, batch_size, rounding_mode="floor")
            j_idx = pair_idx % batch_size

    out_0 = x_0 if i_idx is None else x_0.index_select(0, i_idx)
    out_1 = x_1.index_select(0, j_idx)
    if x_0.device.type != "cpu" or _is_compiling():
        out_0 = torch.where(plan_valid, out_0, torch.full_like(out_0, float("nan")))
        out_1 = torch.where(plan_valid, out_1, torch.full_like(out_1, float("nan")))
    return out_0, out_1
