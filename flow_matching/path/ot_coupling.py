# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Optional, Tuple

import torch
from torch import Tensor

from flow_matching.utils.manifolds import Manifold
from flow_matching.utils.manifolds.manifold import _is_compiling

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
    elif manifold is not None:
        raise ValueError(
            f"manifold can only be passed with cost='manifold' or 'manifold_sq', got cost={cost!r}."
        )
    out_dtype = torch.promote_types(x_0.dtype, x_1.dtype)
    return reg_f, iters_i, out_dtype


def _pairwise_cost_matrix(
    x_0: Tensor,
    x_1: Tensor,
    cost: str,
    manifold: Optional[Manifold],
    acc_dtype: torch.dtype,
) -> Tensor:
    """Compute ``(B, B)`` pairwise ground cost matrix in ``acc_dtype``."""
    batch_size = x_0.shape[0]
    if cost in ("manifold_sq", "manifold"):
        assert manifold is not None
        x0_acc = x_0.to(dtype=acc_dtype)
        x1_acc = x_1.to(dtype=acc_dtype)
        d = manifold.dist(x0_acc.unsqueeze(1), x1_acc.unsqueeze(0)).to(dtype=acc_dtype)
        return d.square() if cost == "manifold_sq" else d

    x0_flat = x_0.reshape(batch_size, -1).to(dtype=acc_dtype)
    x1_flat = x_1.reshape(batch_size, -1).to(dtype=acc_dtype)
    if x0_flat.shape[1] == 0:
        return torch.zeros((batch_size, batch_size), device=x_0.device, dtype=acc_dtype)

    # Center by shared detached batch mean to avoid catastrophic cancellation on shifted inputs
    # while keeping O(B^2) peak memory for high-dimensional tensors (e.g. images).
    if x0_flat.shape[1] <= 32:
        diff = x0_flat.unsqueeze(1) - x1_flat.unsqueeze(0)
        sq_dist = (diff * diff).sum(dim=-1)
    else:
        center = 0.5 * (
            x0_flat.detach().mean(dim=0, keepdim=True)
            + x1_flat.detach().mean(dim=0, keepdim=True)
        )
        a = x0_flat - center
        b = x1_flat - center
        a_sq = (a * a).sum(dim=-1, keepdim=True)
        b_sq = (b * b).sum(dim=-1).unsqueeze(0)
        sq_dist = (a_sq + b_sq - 2.0 * torch.matmul(a, b.transpose(-2, -1))).clamp_min(
            0.0
        )

    if cost == "sq_euclidean":
        return sq_dist
    pos = sq_dist > 0.0
    return torch.where(
        pos, torch.sqrt(torch.where(pos, sq_dist, torch.ones_like(sq_dist))), sq_dist
    )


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
    (or :math:`\tilde{C} = C` when ``normalize_cost=False``), using stabilized
    log-domain Sinkhorn updates so small ``reg`` values never underflow.

    Args:
        x_0 (Tensor): Source minibatch tensor of shape ``(B, ...)``.
        x_1 (Tensor): Target minibatch tensor of shape ``(B, ...)`` matching
            ``x_0.shape`` and ``x_0.device``.
        reg (float): Positive entropic regularization strength
            :math:`\varepsilon > 0`. Smaller values approach exact discrete OT;
            larger values approach the independent uniform plan :math:`1/B^2`.
            Defaults to ``0.05``.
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
            its detached mean (when positive) so ``reg`` is scale-invariant.
            Defaults to ``True``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If shapes/devices do not match, ``reg <= 0``,
            ``num_iters < 1``, ``cost`` is unknown, or ``manifold`` is passed
            with a Euclidean cost.

    Returns:
        Tensor: Doubly-stochastic coupling matrix ``P`` of shape ``(B, B)``
        (with rows and columns summing to ``1 / B`` and total sum ``1.0``) in
        the promoted floating-point dtype of ``x_0`` and ``x_1``.
    """
    if not isinstance(x_0, Tensor) or not x_0.is_floating_point():
        raise TypeError(
            f"x_0 must be a floating-point tensor, got {type(x_0).__name__ if not isinstance(x_0, Tensor) else x_0.dtype}."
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
        val = torch.where(
            finite,
            torch.ones((1, 1), device=x_0.device, dtype=out_dtype),
            torch.full((1, 1), float("nan"), device=x_0.device, dtype=out_dtype),
        )
        return val

    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    cost_mat = _pairwise_cost_matrix(x_0, x_1, cost, manifold, acc_dtype)
    non_finite = (~torch.isfinite(cost_mat)).any()
    safe_cost = torch.where(non_finite, torch.zeros_like(cost_mat), cost_mat)

    if normalize_cost:
        mean_c = safe_cost.mean()
        has_scale = mean_c.detach() > 0.0
        scale_c = torch.where(has_scale, mean_c, torch.ones_like(mean_c))
        scaled_cost = safe_cost / scale_c
    else:
        scaled_cost = safe_cost

    log_k = -scaled_cost / reg_f
    log_marginal = -math.log(batch_size)
    u = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)
    v = torch.zeros((batch_size,), device=x_0.device, dtype=acc_dtype)

    for _ in range(iters_i):
        u = log_marginal - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
        v = log_marginal - torch.logsumexp(log_k + u.unsqueeze(1), dim=0)

    plan = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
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

    Computes the entropic OT plan :math:`P` via :func:`sinkhorn_plan` and draws
    coupled pairs ready to pass directly into ``path.sample(x_0=..., x_1=..., t=...)``:

    - When ``replace=True`` (default): keeps every source sample ``x_0[i]``
      exactly once and draws its partner ``x_1[j_i]`` from the conditional row
      distribution :math:`P_{i, \cdot} / \sum_j P_{i, j}` (preserving exact
      uniform marginals for both ``x_0`` and ``x_1`` while approaching a 1-to-1
      optimal permutation as ``reg -> 0``).
    - When ``replace=False``: samples ``B`` distinct pairs ``(i_k, j_k)``
      jointly without replacement from the flattened coupling :math:`P`.

    Args:
        x_0 (Tensor): Source minibatch tensor of shape ``(B, ...)``.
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
        normalize_cost (bool): Whether to normalize the cost matrix by its
            detached mean before applying ``reg``. Defaults to ``True``.
        replace (bool): If ``True``, sample conditional target indices per
            source row (with replacement across rows, preserving every ``x_0``
            element). If ``False``, sample ``B`` distinct pairs jointly from
            the flattened plan without replacement. Defaults to ``True``.
        generator (Optional[torch.Generator]): Optional RNG for reproducible
            sampling (must reside on ``x_0.device``). Defaults to ``None``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If inputs fail validation or contain non-finite values in
            eager mode.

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
    # Compute the discrete assignment indices under no_grad, then index the original
    # tensors outside no_grad so gradients flow through x_0 / x_1 if they require grad.
    with torch.no_grad():
        plan = sinkhorn_plan(
            x_0,
            x_1,
            reg=reg,
            num_iters=num_iters,
            cost=cost,
            manifold=manifold,
            normalize_cost=normalize_cost,
        )
        batch_size = x_0.shape[0]
        if batch_size <= 1:
            if (
                batch_size == 1
                and x_0.device.type == "cpu"
                and not _is_compiling()
                and not bool(torch.isfinite(plan).all().item())
            ):
                raise ValueError(
                    "sample_ot_coupling received non-finite values in x_0 or x_1."
                )
            return x_0, x_1

        acc_dtype = torch.float64 if plan.dtype == torch.float64 else torch.float32
        plan_acc = plan.to(dtype=acc_dtype)
        if (
            x_0.device.type == "cpu"
            and not _is_compiling()
            and not bool(torch.isfinite(plan_acc).all().item())
        ):
            raise ValueError(
                "sample_ot_coupling received non-finite values in x_0 or x_1."
            )

        if replace:
            row_sums = plan_acc.sum(dim=-1, keepdim=True).clamp_min(
                float(torch.finfo(acc_dtype).tiny)
            )
            row_probs = plan_acc / row_sums
            j_idx = torch.multinomial(
                row_probs, num_samples=1, replacement=True, generator=generator
            ).squeeze(-1)
            i_idx: Optional[Tensor] = None
        else:
            flat_probs = plan_acc.reshape(-1)
            flat_probs = flat_probs / flat_probs.sum().clamp_min(
                float(torch.finfo(acc_dtype).tiny)
            )
            pair_idx = torch.multinomial(
                flat_probs,
                num_samples=batch_size,
                replacement=False,
                generator=generator,
            )
            i_idx = torch.div(pair_idx, batch_size, rounding_mode="floor")
            j_idx = pair_idx % batch_size

    if i_idx is None:
        return x_0, x_1.index_select(0, j_idx)
    return x_0.index_select(0, i_idx), x_1.index_select(0, j_idx)
