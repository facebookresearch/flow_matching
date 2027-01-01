# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, cast, Optional, Tuple, Union

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss

from flow_matching.path.affine import AffineProbPath
from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler import VPScheduler
from flow_matching.utils import unsqueeze_to_match
from flow_matching.utils.manifolds.manifold import _is_compiling, Manifold
from flow_matching.utils.manifolds.poincare import PoincareBall
from flow_matching.utils.manifolds.product import ProductManifold
from flow_matching.utils.manifolds.so3 import _autocast_disabled, SO3

_VALID_PREDICTION_TYPES = ("velocity", "x_1", "x_0")
_VALID_LOSS_WEIGHTS = ("uniform", "velocity_equivalent", "min_snr")
_VALID_REDUCTIONS = ("mean", "sum", "none")


def _is_finite_real(val: float) -> bool:
    """IEEE finiteness check that traces cleanly under torch.compile(..., dynamic=True)."""
    return val == val and abs(val) < float("inf")


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and > 0, got {value}.") from exc
    if not (_is_finite_real(out) and out > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value}.")
    return out


def _promoted_float_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    """Pure-Python floating dtype promotion (Dynamo-safe on PyTorch 2.1+)."""
    if a == b:
        return a
    if a == torch.float64 or b == torch.float64:
        return torch.float64
    return torch.float32


def _poincare_norm_sq(
    x_t: Tensor, diff: Tensor, c_val: float, out_dtype: torch.dtype
) -> Tensor:
    """Compute Poincare-ball squared tangent norm ``(2 / (1 - c*||x_t||^2))^2 * ||diff||^2``."""
    # Always accumulate in float64 off MPS so near-boundary FP32 points
    # (e.g. ||x|| = 1 - 1e-7 even at c = 1.0) keep exact 1 - c*||x||^2 precision,
    # and avoid sqrt(||x||^2) so higher-order derivatives (HVP / Hessian) stay
    # C^infinity-smooth at the origin x_t = 0.
    work_dtype = torch.float64 if x_t.device.type != "mps" else out_dtype
    x_w = x_t.to(dtype=work_dtype)
    d_w = diff.to(dtype=work_dtype)
    euclid_sq = (d_w * d_w).sum(dim=-1)
    if x_w.shape[-1] == 0:
        out_empty: Tensor = (4.0 * euclid_sq).to(dtype=out_dtype)
        return out_empty
    tiny = float(torch.finfo(work_dtype).tiny)
    # Scaling by sqrt(c) before squaring keeps ||sqrt(c)*x_t|| < 1 inside the
    # ball across extreme curvatures (e.g. c = 1e+-40) without overflow/underflow.
    scaled_x = x_w * math.sqrt(c_val)
    r_c_sq = (scaled_x * scaled_x).sum(dim=-1)
    denom = (1.0 - r_c_sq).clamp_min(tiny)
    lam = 2.0 / denom
    out: Tensor = ((lam * lam) * euclid_sq).to(dtype=out_dtype)
    return out


def _riemannian_norm_sq(
    manifold: Manifold,
    x_t: Tensor,
    diff: Tensor,
) -> Tensor:
    """Compute Riemannian squared norm ``||diff||_{g_{x_t}}^2`` along ``dim=-1``."""
    if isinstance(manifold, ProductManifold):
        total = torch.zeros(diff.shape[:-1], device=diff.device, dtype=diff.dtype)
        offset = 0
        for sub_m, dim in zip(manifold.manifolds, manifold.dims, strict=True):
            end = offset + dim
            total = total + _riemannian_norm_sq(
                cast(Manifold, sub_m),
                x_t[..., offset:end],
                diff[..., offset:end],
            )
            offset = end
        return total

    if isinstance(manifold, PoincareBall):
        return _poincare_norm_sq(x_t, diff, float(manifold.c), diff.dtype)
    euclid_sq = (diff * diff).sum(dim=-1)
    if isinstance(manifold, SO3):
        # Canonical bi-invariant metric on SO(3): <A, B> = 0.5 * tr(A^T B),
        # so unit-speed geodesic rotations satisfy ||dR/dt||_g == dist_SO3(R_0, R_1).
        return 0.5 * euclid_sq
    return euclid_sq


def _masked_row_sums(
    sq: Tensor, mask_w: Tensor, denom: Tensor
) -> Tuple[Tensor, Tensor]:
    """Return per-sample ``(sum(mask_w * sq), denom)`` and rescale overflowing rows.

    ``_prepare_mask`` keeps well-scaled rows bitwise unscaled, but ``mask_w * sq``
    can still overflow when large weights meet large residuals. A no-grad probe
    finds such rows, and only those rows are divided by their maximum weight.

    Args:
        sq (Tensor): Non-negative squared residuals, masked-out entries zeroed.
        mask_w (Tensor): Mask weights from ``_prepare_mask`` with ``sq``'s shape.
        denom (Tensor): Per-sample mask sums from ``_prepare_mask``.

    Returns:
        Tuple[Tensor, Tensor]: Per-sample numerator and denominator.
    """
    if sq.ndim == 1:
        with torch.no_grad():
            overflow = torch.isfinite(sq) & torch.isinf(sq * mask_w)
        w = mask_w / torch.where(overflow, mask_w.detach(), torch.ones_like(mask_w))
        return sq * w, torch.where(overflow, w, denom)
    dims = tuple(range(1, sq.ndim))
    if sq.numel() == 0:
        return (sq * mask_w).sum(dim=dims), denom
    with torch.no_grad():
        sq_fin = torch.isfinite(sq).flatten(start_dim=1).all(dim=1)
        overflow = sq_fin & torch.isinf((sq * mask_w).sum(dim=dims))
        w_max = mask_w.flatten(start_dim=1).amax(dim=1)
    scale = torch.where(overflow, w_max, torch.ones_like(w_max))
    w = mask_w / unsqueeze_to_match(scale, mask_w)
    return (sq * w).sum(dim=dims), torch.where(overflow, w.sum(dim=dims), denom)


class ConditionalFlowMatchingLoss(_Loss):
    r"""Conditional Flow Matching (CFM) loss for continuous and Riemannian paths.

    Implements the continuous and Riemannian Conditional Flow Matching objectives
    from *Flow Matching Guide and Code* (Lipman et al., 2024, Sections 4.4–4.6,
    4.8.1, and 5):

    .. math::

        \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t, X_0, X_1}\!\left[
            w(t)\,\ell\bigl(f_\theta(X_t, t),\, y(X_0, X_1, t);\, X_t\bigr)
        \right],

    where :math:`\ell` is the elementwise mean squared error over all non-batch
    axes when ``manifold=None`` (matching ``torch.nn.functional.mse_loss``), or
    the full Riemannian squared norm
    :math:`\| f_\theta(X_t, t) - \dot{X}_t \|_{g_{X_t}}^2` summed over the
    manifold axis ``dim=-1`` (and averaged over any remaining spatial axes) when
    ``manifold`` is provided. Consequently, ``manifold=Euclidean()`` scales the
    loss by the manifold dimension ``D`` relative to ``manifold=None``.

    Supports three prediction parameterizations:

    - ``"velocity"`` (default): regresses the conditional velocity
      :math:`y = \dot{X}_t` (``path_sample.dx_t``). Compatible with both
      Euclidean (``AffineProbPath``) and Riemannian (``GeodesicProbPath``)
      probability paths.
    - ``"x_1"``: regresses the clean target endpoint :math:`y = X_1`
      (``path_sample.x_1``) on Euclidean paths.
    - ``"x_0"``: regresses the source / noise endpoint :math:`y = X_0`
      (``path_sample.x_0``) on Euclidean paths.

    Supports four time-weighting schemes via ``loss_weight``:

    - ``None`` or ``"uniform"``: :math:`w(t) = 1`.
    - ``"velocity_equivalent"``: exact analytical weight making ``"x_1"`` or
      ``"x_0"`` MSE equal to velocity-space MSE under ``path``:

      .. math::

          w_{x_1}(t) = \left(\dot{\alpha}_t - \frac{\dot{\sigma}_t}{\sigma_t}\alpha_t\right)^2,
          \qquad
          w_{x_0}(t) = \left(\dot{\sigma}_t - \frac{\dot{\alpha}_t}{\alpha_t}\sigma_t\right)^2,

      with ``sigma_t`` / ``alpha_t`` denominators clamped below at ``eps``.
      Scheduler derivatives that are genuinely singular at exact endpoints
      (such as ``VPScheduler`` / ``LinearVPScheduler`` at :math:`t = 1` or
      ``PolynomialConvexScheduler(n < 1)`` at :math:`t = 0`) remain non-finite
      unless those samples are masked out or sampled inside :math:`(0, 1)`.
      Note that for endpoint prediction (``"x_1"`` / ``"x_0"``), the analytical
      ``velocity_equivalent`` weight grows without bound near one endpoint until
      the denominator reaches ``eps`` (on ``CondOTScheduler``,
      :math:`1 / (1 - t)^2` for ``"x_1"`` and :math:`1 / t^2` for ``"x_0"``,
      whereas ``prediction_type="velocity"`` uses weight 1 throughout); with
      low-precision training (e.g. ``float16``), the clamped weight can still
      overflow gradients near that endpoint, so sample :math:`t` away from it
      (for example in ``[0.02, 1]`` for ``"x_0"`` or ``[0, 0.98]`` for
      ``"x_1"``) or use ``"min_snr"`` / ``"uniform"`` weighting.
    - ``"min_snr"``: Min-SNR-:math:`\gamma` weighting using
      :math:`\operatorname{SNR}(t) = (\alpha_t / \sigma_t)^2` from ``path``:
      :math:`\min(\operatorname{SNR}(t), \gamma)` for ``"x_1"``,
      :math:`\min(1, \gamma / \operatorname{SNR}(t))` for ``"x_0"``, and the
      diffusion :math:`v`-target weight
      :math:`\min(\operatorname{SNR}(t), \gamma) / (\operatorname{SNR}(t) + 1)`
      for ``"velocity"`` (equivalent up to a constant to the ``"x_1"`` /
      ``"x_0"`` Min-SNR objective under ``CosineScheduler``).
    - Custom callable ``w(t)``: maps 1-D batch times ``t`` of shape ``(B,)`` to
      a scalar or 1-D weight tensor of shape ``(B,)``.

    When ``manifold`` is provided, squared residuals are measured with the
    exact Riemannian inner product summed along the manifold axis ``dim=-1``:

    - ``Euclidean``, ``Sphere``, ``FlatTorus``, and embedded custom manifolds:
      :math:`\|e\|_{g_x}^2 = \sum_d e_d^2`.
    - ``SO3``: bi-invariant metric
      :math:`\|e\|_{g_R}^2 = \tfrac{1}{2}\|e\|_F^2`.
    - ``PoincareBall(c)``: conformal metric
      :math:`\|e\|_{g_x}^2 = \left(\frac{2}{1 - c\|x\|_2^2}\right)^2 \|e\|_2^2`
      (accumulated in ``float64`` off MPS for near-boundary accuracy).
    - ``ProductManifold``: orthogonal direct sum of factor metrics.

    Half-precision (``float16`` / ``bfloat16``) inputs are accumulated in
    ``float32`` and return a ``float32`` loss (matching
    ``MixturePathGeneralizedKL``) to prevent loss overflow above ``65504``.

    Args:
        prediction_type (str): Target parameterization, one of ``"velocity"``,
            ``"x_1"``, or ``"x_0"``. Defaults to ``"velocity"``.
        path (Optional[AffineProbPath]): Affine probability path providing the
            scheduler for ``"velocity_equivalent"`` (with ``"x_1"``/``"x_0"``)
            and ``"min_snr"`` weightings. Defaults to ``None``.
        manifold (Optional[Manifold]): Optional Riemannian manifold defining the
            tangent-space inner product :math:`g_{X_t}` summed along ``dim=-1``
            (unlike ``manifold=None``, which averages over all non-batch
            elements). Only valid with ``prediction_type="velocity"``.
            Defaults to ``None`` (Euclidean elementwise MSE).
        loss_weight (Optional[Union[str, Callable[[Tensor], Tensor]]]): Per-time
            weighting scheme: ``None`` / ``"uniform"``,
            ``"velocity_equivalent"``, ``"min_snr"``, or a callable mapping
            1-D times ``t`` of shape ``(B,)`` to weights. A callable receives
            the batch times verbatim, including the times of wholly masked
            samples, and must be finite and differentiable at every time in the
            batch (masked samples receive weight 0, but a non-finite derivative
            at a masked time still yields ``NaN`` parameter gradients).
            Defaults to ``None``.
        min_snr_gamma (float): Clipping threshold :math:`\gamma > 0` for
            ``loss_weight="min_snr"``. Defaults to ``5.0``.
        eps (float): Positive floor used to clamp singular scheduler
            denominators (``sigma_t`` / ``alpha_t``). Defaults to ``1e-5``.
        reduction (str): Specifies reduction across the batch: ``"mean"``,
            ``"sum"``, or ``"none"`` (returns per-sample losses of shape
            ``(B,)``). When ``mask`` is provided, ``"mean"`` computes the mean
            over active elements within each sample and then averages over all
            samples that have positive total mask weight. Defaults to ``"mean"``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If string options are invalid, ``manifold`` is paired with
            non-velocity ``prediction_type``, required ``path`` is omitted, or
            numeric parameters are non-positive or non-finite.
    """

    def __init__(
        self,
        *,
        prediction_type: str = "velocity",
        path: Optional[AffineProbPath] = None,
        manifold: Optional[Manifold] = None,
        loss_weight: Optional[Union[str, Callable[[Tensor], Tensor]]] = None,
        min_snr_gamma: float = 5.0,
        eps: float = 1e-5,
        reduction: str = "mean",
    ) -> None:
        if type(reduction) is not str:
            raise TypeError(f"reduction must be a str, got {type(reduction).__name__}.")
        if reduction not in _VALID_REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {_VALID_REDUCTIONS}, got {reduction!r}."
            )
        super().__init__(reduction=reduction)

        if type(prediction_type) is not str:
            raise TypeError(
                f"prediction_type must be a str, got {type(prediction_type).__name__}."
            )
        if prediction_type not in _VALID_PREDICTION_TYPES:
            raise ValueError(
                f"prediction_type must be one of {_VALID_PREDICTION_TYPES}, got {prediction_type!r}."
            )
        if path is not None and not isinstance(path, AffineProbPath):
            raise TypeError(
                f"path must be an AffineProbPath instance or None, got {type(path).__name__}."
            )
        if manifold is not None and not isinstance(manifold, Manifold):
            raise TypeError(
                f"manifold must be a Manifold instance or None, got {type(manifold).__name__}."
            )
        if manifold is not None and prediction_type != "velocity":
            raise ValueError(
                "manifold is only supported with prediction_type='velocity', "
                f"got prediction_type={prediction_type!r}."
            )

        if loss_weight is None:
            resolved_weight: Union[str, Callable[[Tensor], Tensor]] = "uniform"
        elif type(loss_weight) is str:
            if loss_weight not in _VALID_LOSS_WEIGHTS:
                raise ValueError(
                    f"loss_weight must be one of {_VALID_LOSS_WEIGHTS} or a callable, "
                    f"got {loss_weight!r}."
                )
            resolved_weight = loss_weight
        elif callable(loss_weight):
            resolved_weight = loss_weight
        else:
            raise TypeError(
                "loss_weight must be None, a supported str, or a callable, "
                f"got {type(loss_weight).__name__}."
            )

        if (
            isinstance(resolved_weight, str)
            and resolved_weight == "velocity_equivalent"
            and prediction_type != "velocity"
            and path is None
        ):
            raise ValueError(
                "loss_weight='velocity_equivalent' with prediction_type="
                f"{prediction_type!r} requires an AffineProbPath instance."
            )
        if (
            isinstance(resolved_weight, str)
            and resolved_weight == "min_snr"
            and path is None
        ):
            raise ValueError(
                "loss_weight='min_snr' requires an AffineProbPath instance."
            )

        self.prediction_type: str = prediction_type
        self.path: Optional[AffineProbPath] = path
        self.manifold: Optional[Manifold] = manifold
        self.loss_weight: Union[str, Callable[[Tensor], Tensor]] = resolved_weight
        self._scheduler_module: Optional[nn.Module] = (
            path.scheduler
            if (path is not None and isinstance(path.scheduler, nn.Module))
            else None
        )
        self.min_snr_gamma: float = _validate_positive_float(
            min_snr_gamma, "min_snr_gamma"
        )
        self.eps: float = _validate_positive_float(eps, "eps")

    def _sync_scheduler_module(self) -> None:
        """Keep ``_scheduler_module`` synchronized with ``self.path.scheduler``."""
        if "_modules" not in self.__dict__:
            return
        path_val = self.__dict__.get("path")
        sched_mod = (
            path_val.scheduler
            if (
                isinstance(path_val, AffineProbPath)
                and isinstance(path_val.scheduler, nn.Module)
            )
            else None
        )
        if self._modules.get("_scheduler_module") is not sched_mod:
            self._modules["_scheduler_module"] = sched_mod

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Any:
        self._sync_scheduler_module()
        return super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]

    def named_children(self) -> Any:
        self._sync_scheduler_module()
        return super().named_children()

    def named_modules(
        self,
        memo: Optional[Any] = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ) -> Any:
        self._sync_scheduler_module()
        return super().named_modules(
            memo=memo, prefix=prefix, remove_duplicate=remove_duplicate
        )

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        self._sync_scheduler_module()
        return super().state_dict(*args, **kwargs)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._sync_scheduler_module()
        super()._load_from_state_dict(*args, **kwargs)

    def __setattr__(self, name: str, value: Any) -> None:
        # Allow reassigning loss_weight/manifold/path between nn.Module and plain
        # Python callables/str/None without nn.Module raising TypeError, and keep
        # _scheduler_module synchronized when path changes.
        if (
            name in ("loss_weight", "manifold", "path")
            and "_modules" in self.__dict__
            and name in self._modules
            and not isinstance(value, nn.Module)
        ):
            del self._modules[name]
        super().__setattr__(name, value)
        if name == "path":
            self._sync_scheduler_module()

    def extra_repr(self) -> str:
        weight_repr = (
            repr(self.loss_weight)
            if isinstance(self.loss_weight, str)
            else getattr(self.loss_weight, "__name__", type(self.loss_weight).__name__)
        )
        parts = [
            f"prediction_type={self.prediction_type!r}",
            f"loss_weight={weight_repr}",
            f"reduction={self.reduction!r}",
        ]
        if isinstance(self.loss_weight, str):
            if self.loss_weight == "min_snr":
                parts.append(f"min_snr_gamma={self.min_snr_gamma}")
            # eps only clamps the velocity_equivalent x_1 / x_0 denominators.
            if (
                self.loss_weight == "velocity_equivalent"
                and self.prediction_type != "velocity"
                and self.eps != 1e-5
            ):
                parts.append(f"eps={self.eps}")
        if self.manifold is not None:
            parts.append(f"manifold={self.manifold.__class__.__name__}")
        return ", ".join(parts)

    def _select_target(self, path_sample: PathSample) -> Tensor:
        if self.prediction_type == "velocity":
            return path_sample.dx_t
        if self.prediction_type == "x_1":
            return path_sample.x_1
        return path_sample.x_0

    def _extract_batch_times(
        self, path_sample: PathSample, batch_size: int, device: torch.device
    ) -> Tensor:
        t = path_sample.t
        if not isinstance(t, Tensor):
            raise TypeError(f"path_sample.t must be a Tensor, got {type(t).__name__}.")
        if t.dtype.is_complex:
            raise TypeError(f"path_sample.t must be real-valued, got {t.dtype}.")
        if t.device != device:
            raise ValueError(
                f"path_sample.t must be on the same device as prediction "
                f"({device}), got {t.device}."
            )
        if t.ndim == 1 and t.shape[0] == batch_size:
            return t
        if t.ndim == 2 and t.shape[0] == batch_size and t.shape[1] == 1:
            return t.squeeze(-1)
        raise ValueError(
            f"path_sample.t must have shape ({batch_size},) or ({batch_size}, 1), "
            f"got {tuple(t.shape)}."
        )

    def _compute_time_weight(
        self,
        t_1d: Tensor,
        batch_size: int,
        acc_dtype: torch.dtype,
        sample_valid: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        lw = self.loss_weight
        # Evaluate scheduler weights in at least t_1d's precision (e.g. float64 t
        # with float32 x_0/x_1) so interior times near 1 never narrow to 1.0!
        t_float_dtype = t_1d.dtype if t_1d.dtype.is_floating_point else acc_dtype
        w_dtype = _promoted_float_dtype(acc_dtype, t_float_dtype)
        if isinstance(lw, str):
            if lw == "uniform":
                return None
            # Promote to float64 off MPS if min_snr_gamma exceeds w_dtype max (e.g. 1e40 in fp32).
            if (
                lw == "min_snr"
                and t_1d.device.type != "mps"
                and self.min_snr_gamma > float(torch.finfo(w_dtype).max)
            ):
                w_dtype = torch.float64
            t_w = t_1d.to(dtype=w_dtype)
            # Substitute a smooth interior time (0.5) on wholly-masked rows BEFORE
            # evaluating built-in schedulers so singular endpoint derivatives (e.g.
            # LinearVP / VP at t = 1) never leak 0 * inf = NaN into t.grad!
            if sample_valid is not None:
                t_w = torch.where(sample_valid, t_w, t_w.new_full((), 0.5))
            if lw == "velocity_equivalent":
                if self.prediction_type == "velocity":
                    return None
                sched = cast(AffineProbPath, self.path).scheduler
                sched_out = sched(t_w)
                alpha_t = sched_out.alpha_t.to(dtype=w_dtype)
                sigma_t = sched_out.sigma_t.to(dtype=w_dtype)
                d_alpha_t = sched_out.d_alpha_t.to(dtype=w_dtype)
                d_sigma_t = sched_out.d_sigma_t.to(dtype=w_dtype)
                eps_t = sigma_t.new_full((), self.eps)
                if self.prediction_type == "x_1":
                    coeff = (
                        d_alpha_t
                        - (d_sigma_t / torch.maximum(sigma_t, eps_t)) * alpha_t
                    )
                elif (
                    isinstance(sched, VPScheduler)
                    and type(sched).__call__ is VPScheduler.__call__
                ):
                    # Exact analytic VP identity: d_alpha/alpha = 0.5 * beta(t) with
                    # cancellation-free convex beta(t) = beta_min * t + beta_max * (1 - t).
                    # Using d_sigma_t - 0.5 * beta(t) * sigma_t avoids both alpha_t underflow
                    # at large beta_max AND 0/eps distortion at t=1 when beta_min=0!
                    beta_t = sched.beta_min * t_w + sched.beta_max * (1.0 - t_w)
                    coeff = d_sigma_t - (0.5 * beta_t) * sigma_t
                else:
                    coeff = (
                        d_sigma_t
                        - (d_alpha_t / torch.maximum(alpha_t, eps_t)) * sigma_t
                    )
                return coeff * coeff

            # lw == "min_snr" (exact, eps-free at both endpoints for any gamma > 0!)
            sched_out = cast(AffineProbPath, self.path).scheduler(t_w)
            alpha_t = sched_out.alpha_t.to(dtype=w_dtype)
            sigma_t = sched_out.sigma_t.to(dtype=w_dtype)
            gamma_t = sigma_t.new_full((), self.min_snr_gamma)
            sqrt_gamma_t = sigma_t.new_full((), math.sqrt(self.min_snr_gamma))
            zero_t = sigma_t.new_zeros(())
            one_t = sigma_t.new_ones(())
            if self.prediction_type == "x_1":
                at_cap = alpha_t >= sqrt_gamma_t * sigma_t
                safe_s = torch.where(at_cap, one_t, sigma_t)
                ratio = torch.maximum(alpha_t / safe_s, zero_t)
                return torch.where(
                    at_cap, gamma_t, torch.minimum(ratio * ratio, gamma_t)
                )
            if self.prediction_type == "x_0":
                at_cap = (sqrt_gamma_t * sigma_t) >= alpha_t
                safe_a = torch.where(at_cap, one_t, alpha_t)
                ratio = torch.maximum((sqrt_gamma_t * sigma_t) / safe_a, zero_t)
                return torch.where(at_cap, one_t, torch.minimum(ratio * ratio, one_t))
            # prediction_type == "velocity": min(SNR, gamma) / (SNR + 1) = min(a^2, gamma*s^2) / (a^2 + s^2)
            a2 = alpha_t * alpha_t
            s2 = sigma_t * sigma_t
            tiny_t = sigma_t.new_full((), float(torch.finfo(w_dtype).tiny))
            denom = torch.maximum(a2 + s2, tiny_t)
            return torch.minimum(a2, gamma_t * s2) / denom

        # Custom callable weight w(t) receives t_1d verbatim (callers may return
        # batch-level scalars such as a * t.sum() or have interior singularities
        # such as 1 / (t - 0.5) where substituting 0.5 would alter valid rows).
        w = lw(t_1d)
        if not isinstance(w, Tensor):
            raise TypeError(
                f"loss_weight callable must return a Tensor, got {type(w).__name__}."
            )
        if w.dtype.is_complex:
            raise TypeError(f"loss_weight output must be real-valued, got {w.dtype}.")
        if w.device != t_1d.device:
            raise ValueError(
                f"loss_weight output must be on device {t_1d.device}, got {w.device}."
            )
        if w.ndim == 0:
            return w.to(dtype=w_dtype).expand(batch_size)
        if w.ndim == 1 and w.shape[0] == batch_size:
            return w.to(dtype=w_dtype)
        raise ValueError(
            f"loss_weight output must have shape () or ({batch_size},), "
            f"got {tuple(w.shape)}."
        )

    def _prepare_mask(
        self,
        mask: Tensor,
        target_shape: torch.Size,
        device: torch.device,
        acc_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Validate ``mask`` and return ``(mask_w, denom, sample_valid, row_bad_mask, active_mask)``.

        Non-boolean masks are accumulated in ``float64`` off MPS (``acc_dtype`` on MPS)
        with minimal overflow scaling and pre-scale active support tracking so extreme
        scales never drop positive support or lose negative detection.
        """
        if not isinstance(mask, Tensor):
            raise TypeError(f"mask must be a Tensor, got {type(mask).__name__}.")
        if mask.dtype.is_complex:
            raise TypeError(f"mask must be boolean or real-valued, got {mask.dtype}.")
        if mask.device != device:
            raise ValueError(
                f"mask must be on the same device as prediction ({device}), "
                f"got {mask.device}."
            )
        if torch.is_grad_enabled() and not _is_compiling() and mask.is_inference():
            mask = mask.clone()
        m = mask
        if m.ndim == 1 and len(target_shape) > 1 and m.shape[0] == target_shape[0]:
            m = unsqueeze_to_match(m, torch.empty(target_shape, device="meta"))
        if m.ndim > len(target_shape):
            raise ValueError(
                f"mask with shape {tuple(mask.shape)} must broadcast to "
                f"loss shape {tuple(target_shape)} without expanding dimensions."
            )
        offset = len(target_shape) - m.ndim
        for i in range(m.ndim):
            md = m.shape[i]
            td = target_shape[offset + i]
            if md != 1 and md != td:
                raise ValueError(
                    f"mask with shape {tuple(mask.shape)} cannot broadcast to "
                    f"loss shape {tuple(target_shape)} without expanding dimensions."
                )

        m_exp = m.expand(target_shape)
        batch_size = target_shape[0]
        if batch_size == 0:
            empty_w = m_exp.to(dtype=acc_dtype)
            empty_d = torch.empty((0,), device=device, dtype=acc_dtype)
            empty_b = torch.empty((0,), device=device, dtype=torch.bool)
            empty_act = torch.empty(target_shape, device=device, dtype=torch.bool)
            return empty_w, empty_d, empty_b, empty_b, empty_act

        if m_exp.dtype == torch.bool:
            mask_w = m_exp.to(dtype=acc_dtype)
            row_bad = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            denom = (
                mask_w
                if mask_w.ndim == 1
                else mask_w.sum(dim=tuple(range(1, mask_w.ndim)))
            )
            return mask_w, denom, denom > 0.0, row_bad, m_exp

        # Validate and prescale non-boolean masks in promote(mask, acc_dtype)
        # (integers in float64 off MPS) while keeping the weighted reduction in
        # acc_dtype so plain 0/1 masks stay bitwise equal to boolean masks with
        # zero full-size float64 temporaries across CPU, CUDA, and MPS.
        work_dtype = (
            _promoted_float_dtype(m_exp.dtype, acc_dtype)
            if m_exp.dtype.is_floating_point
            else (torch.float64 if device.type != "mps" else acc_dtype)
        )
        m_work = m_exp.to(dtype=work_dtype)
        bad_mask = (~torch.isfinite(m_work)) | (m_work < 0.0)
        src_work = torch.where(bad_mask, torch.zeros_like(m_work), m_work)
        active_mask = src_work > 0.0
        acc_finfo = torch.finfo(acc_dtype)
        acc_lo = float(acc_finfo.tiny) * 65536.0
        if m_work.ndim == 1:
            row_bad = bad_mask
            # For 1-D per-sample scalar masks, positive weights cancel analytically
            # (dL/dm == 0); keep a zero-gradient autograd connection so differentiable
            # tiny masks return exact 0.0 instead of rounding noise or unused-input errors.
            mask_w = (
                (src_work - src_work.detach()) * 0.0 + active_mask.to(dtype=work_dtype)
            ).to(dtype=acc_dtype)
            return mask_w, mask_w, active_mask & (~row_bad), row_bad, active_mask

        reduce_dims = tuple(range(1, m_work.ndim))
        row_bad = bad_mask.flatten(start_dim=1).any(dim=1)
        if m_work.numel() == 0:
            zero_d = torch.zeros((batch_size,), device=device, dtype=acc_dtype)
            false_b = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            return src_work.to(dtype=acc_dtype), zero_d, false_b, row_bad, active_mask

        row_max = src_work.detach().flatten(start_dim=1).amax(dim=1)
        row_has_pos = row_max > 0.0
        n_per_row: Any = 1
        for dim_sz in m_work.shape[1:]:
            n_per_row = n_per_row * dim_sz
        n_t = torch.full((), n_per_row, device=device, dtype=work_dtype).clamp_min(1.0)
        acc_hi = (float(acc_finfo.max) * 0.5) / n_t
        # Large rows are divided by the smallest power of two bringing row_max
        # under acc_hi (exact exponent shift, keeping small weights of wide rows),
        # tiny rows by row_max; all other rows stay bitwise unscaled (scale = 1).
        too_big = row_max > acc_hi
        pow2 = torch.exp2(
            torch.ceil(
                torch.log2(
                    torch.where(too_big, row_max / acc_hi, torch.ones_like(row_max))
                )
            )
        )
        scale = torch.where(
            too_big,
            pow2,
            torch.where(
                row_has_pos & (row_max < acc_lo), row_max, torch.ones_like(row_max)
            ),
        )
        mask_w = (src_work / unsqueeze_to_match(scale, src_work)).to(dtype=acc_dtype)
        denom = mask_w.sum(dim=reduce_dims)
        return mask_w, denom, row_has_pos & (~row_bad), row_bad, active_mask

    def forward(
        self,
        prediction: Tensor,
        path_sample: PathSample,
        *,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the Conditional Flow Matching loss.

        Args:
            prediction (Tensor): Model prediction tensor matching the shape of
                the selected target (``path_sample.dx_t``, ``path_sample.x_1``,
                or ``path_sample.x_0``).
            path_sample (PathSample): Sample from ``AffineProbPath.sample`` or
                ``GeodesicProbPath.sample``.
            mask (Optional[Tensor]): Optional boolean or non-negative finite
                real mask. For Euclidean losses (``manifold=None``), broadcasts
                to ``prediction.shape``; for Riemannian losses (``manifold`` set),
                broadcasts to ``prediction.shape[:-1]`` (all axes except the
                manifold dimension). A 1-D mask of length ``B`` is always
                interpreted as a per-sample batch mask ``(B, 1, ...)``; pass an
                explicitly shaped tensor such as ``(1, L)`` to broadcast along
                trailing axes instead. Masked-out elements contribute zero loss
                and zero gradient even if their residual, ``x_t``, or weight is
                non-finite. Rows containing negative or non-finite mask entries
                return ``NaN`` consistently across CPU, CUDA, and
                ``torch.compile`` without host synchronization. Defaults to
                ``None``.

        Raises:
            TypeError: If ``prediction``, ``path_sample``, or ``mask`` has an
                invalid type or complex/non-floating dtype.
            ValueError: If tensor shapes, devices, or manifold dimensions do
                not match.

        Returns:
            Tensor: Scalar loss for ``reduction="mean"`` or ``"sum"``, or
            per-sample loss tensor of shape ``(B,)`` for ``reduction="none"``.
        """
        if not isinstance(prediction, Tensor):
            raise TypeError(
                f"prediction must be a Tensor, got {type(prediction).__name__}."
            )
        if not isinstance(path_sample, PathSample):
            raise TypeError(
                f"path_sample must be a PathSample instance, got {type(path_sample).__name__}."
            )
        if prediction.dtype.is_complex or not prediction.dtype.is_floating_point:
            raise TypeError(
                f"prediction must be a real floating-point Tensor, got {prediction.dtype}."
            )
        if prediction.ndim < 1:
            raise ValueError(
                f"prediction must have at least 1 dimension (batch_size, ...), "
                f"got shape {tuple(prediction.shape)}."
            )

        target = self._select_target(path_sample)
        if not isinstance(target, Tensor):
            raise TypeError(
                f"Selected path_sample target must be a Tensor, got {type(target).__name__}."
            )
        if target.dtype.is_complex:
            raise TypeError(
                f"Selected path_sample target must be real-valued, got {target.dtype}."
            )
        if target.device != prediction.device:
            raise ValueError(
                f"prediction and target must be on the same device, got "
                f"{prediction.device} and {target.device}."
            )
        if tuple(prediction.shape) != tuple(target.shape):
            raise ValueError(
                f"prediction shape {tuple(prediction.shape)} does not match "
                f"target shape {tuple(target.shape)}."
            )

        batch_size = prediction.shape[0]
        if self.manifold is not None:
            if prediction.ndim < 2:
                raise ValueError(
                    "Riemannian ConditionalFlowMatchingLoss requires prediction "
                    f"with at least 2 dimensions (batch, ..., manifold_dim), "
                    f"got shape {tuple(prediction.shape)}."
                )
            x_t = path_sample.x_t
            if not isinstance(x_t, Tensor):
                raise TypeError(
                    f"path_sample.x_t must be a Tensor, got {type(x_t).__name__}."
                )
            if tuple(x_t.shape) != tuple(prediction.shape):
                raise ValueError(
                    f"path_sample.x_t shape {tuple(x_t.shape)} must match "
                    f"prediction shape {tuple(prediction.shape)}."
                )
            if x_t.dtype.is_complex:
                raise TypeError(
                    f"path_sample.x_t must be real-valued, got {x_t.dtype}."
                )
            if x_t.device != prediction.device:
                raise ValueError(
                    f"path_sample.x_t must be on device {prediction.device}, "
                    f"got {x_t.device}."
                )
            if (
                isinstance(self.manifold, ProductManifold)
                and prediction.shape[-1] != self.manifold.total_dim
            ):
                raise ValueError(
                    f"Last dimension {prediction.shape[-1]} does not match "
                    f"ProductManifold.total_dim={self.manifold.total_dim}."
                )
            if isinstance(self.manifold, SO3) and prediction.shape[-1] != 9:
                raise ValueError(
                    f"SO3 expects last dimension 9, got {prediction.shape[-1]}."
                )

        target_float_dtype = (
            target.dtype if target.dtype.is_floating_point else prediction.dtype
        )
        in_dtype = _promoted_float_dtype(prediction.dtype, target_float_dtype)
        # Accumulate and return in at least float32 (matching MixturePathGeneralizedKL)
        # so float16/bfloat16 inputs never overflow losses > 65504 to inf.
        acc_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        out_dtype = acc_dtype

        t_1d: Optional[Tensor] = None
        if not (isinstance(self.loss_weight, str) and self.loss_weight == "uniform"):
            t_1d = self._extract_batch_times(path_sample, batch_size, prediction.device)
            if torch.is_grad_enabled() and not _is_compiling() and t_1d.is_inference():
                t_1d = t_1d.clone()

        with _autocast_disabled(prediction.device.type):
            if batch_size == 0:
                if mask is not None:
                    mask_target = (
                        prediction.shape[:-1]
                        if self.manifold is not None
                        else prediction.shape
                    )
                    self._prepare_mask(mask, mask_target, prediction.device, acc_dtype)
                if t_1d is not None:
                    self._compute_time_weight(t_1d, 0, acc_dtype)
                zero_conn = (prediction.to(dtype=acc_dtype) * 0.0).sum()
                if self.reduction == "none":
                    return torch.empty(
                        (0,), device=prediction.device, dtype=out_dtype
                    ) + zero_conn.to(dtype=out_dtype)
                return zero_conn.to(dtype=out_dtype)

            # Fast fused path for uniform, unmasked Euclidean loss (matches F.mse_loss speed & memory).
            if self.manifold is None and mask is None and t_1d is None:
                pred_acc = prediction.to(dtype=acc_dtype)
                tgt_acc = target.to(dtype=acc_dtype)
                # F.mse_loss saves tgt_acc directly for backward; clone inference-mode
                # targets (e.g. frozen-encoder latents) when autograd is enabled so
                # .backward() does not fail with "Inference tensors cannot be saved".
                if (
                    torch.is_grad_enabled()
                    and not _is_compiling()
                    and tgt_acc.is_inference()
                ):
                    tgt_acc = tgt_acc.clone()
                if pred_acc.numel() == 0:
                    per_empty = (pred_acc * 0.0).sum(dim=tuple(range(1, pred_acc.ndim)))
                    if self.reduction == "none":
                        return per_empty
                    if self.reduction == "sum":
                        return per_empty.sum()
                    return per_empty.mean()
                if self.reduction == "mean":
                    return F.mse_loss(pred_acc, tgt_acc, reduction="mean")
                if pred_acc.ndim == 1:
                    return F.mse_loss(pred_acc, tgt_acc, reduction=self.reduction)
                per_s = F.mse_loss(pred_acc, tgt_acc, reduction="none").mean(
                    dim=tuple(range(1, pred_acc.ndim))
                )
                return per_s.sum() if self.reduction == "sum" else per_s

            # Prepare mask & per-sample validity BEFORE computing built-in scheduler
            # weights so wholly-masked rows never feed singular endpoint times into
            # path.scheduler(t) and negative/NaN mask entries propagate NaN cleanly!
            mask_w: Optional[Tensor] = None
            sample_valid: Optional[Tensor] = None
            row_bad_mask: Optional[Tensor] = None
            denom: Optional[Tensor] = None
            active_mask: Optional[Tensor] = None
            if mask is not None:
                mask_target = (
                    prediction.shape[:-1]
                    if self.manifold is not None
                    else prediction.shape
                )
                mask_w, denom, sample_valid, row_bad_mask, active_mask = (
                    self._prepare_mask(mask, mask_target, prediction.device, acc_dtype)
                )

            weights: Optional[Tensor] = (
                self._compute_time_weight(
                    t_1d, batch_size, acc_dtype, sample_valid=sample_valid
                )
                if t_1d is not None
                else None
            )

            # Promote residual accumulation to match weights.dtype AND non-boolean
            # mask_w.dtype (e.g. float64 for min_snr_gamma=1e40, float64 t, or
            # non-boolean masks off MPS) so neither huge weights nor mask_w * diff^2
            # overflow or underflow before reduction!
            err_dtype = (
                _promoted_float_dtype(acc_dtype, weights.dtype)
                if weights is not None
                else acc_dtype
            )
            if mask_w is not None:
                err_dtype = _promoted_float_dtype(err_dtype, mask_w.dtype)
            if mask_w is not None and mask_w.dtype != err_dtype:
                mask_w = mask_w.to(dtype=err_dtype)
            if denom is not None and denom.dtype != err_dtype:
                denom = denom.to(dtype=err_dtype)
            if (
                torch.is_grad_enabled()
                and not _is_compiling()
                and weights is not None
                and weights.is_inference()
            ):
                weights = weights.clone()

            pred_acc = prediction.to(dtype=err_dtype)
            tgt_acc = target.to(dtype=err_dtype)
            if (
                torch.is_grad_enabled()
                and not _is_compiling()
                and tgt_acc.is_inference()
            ):
                tgt_acc = tgt_acc.clone()
            diff = pred_acc - tgt_acc

            # Isolate non-finite residuals on exact zero-weight rows BEFORE squaring
            # (e.g. min_snr at t=1 with NaN prediction -> 0 loss & 0 grad), while
            # leaving finite residuals untouched so differentiable w(t) keeps exact dw/dt!
            if weights is not None:
                zero_w_exp = unsqueeze_to_match(weights == 0.0, diff)
                drop_nf = zero_w_exp & (~torch.isfinite(diff))
                diff = torch.where(drop_nf, torch.zeros_like(diff), diff)

            if self.manifold is None:
                if (
                    mask_w is None
                    or denom is None
                    or sample_valid is None
                    or active_mask is None
                ):
                    elem_sq = diff * diff
                    if elem_sq.ndim == 1:
                        per_sample = elem_sq
                    elif elem_sq.numel() == 0:
                        per_sample = (pred_acc * 0.0).sum(
                            dim=tuple(range(1, pred_acc.ndim))
                        )
                    else:
                        per_sample = elem_sq.mean(dim=tuple(range(1, elem_sq.ndim)))
                else:
                    # Isolate masked-out elements using pre-scale active support so
                    # non-finite residuals at any positive weight always propagate NaN.
                    safe_diff = torch.where(active_mask, diff, torch.zeros_like(diff))
                    num, denom = _masked_row_sums(safe_diff * safe_diff, mask_w, denom)
                    safe_denom = torch.where(
                        sample_valid, denom, torch.ones_like(denom)
                    )
                    per_sample = torch.where(
                        sample_valid, num / safe_denom, torch.zeros_like(num)
                    )
            else:
                if (
                    mask_w is None
                    or denom is None
                    or sample_valid is None
                    or active_mask is None
                ):
                    riem_sq = _riemannian_norm_sq(
                        self.manifold,
                        (
                            path_sample.x_t.clone()
                            if (
                                torch.is_grad_enabled()
                                and not _is_compiling()
                                and path_sample.x_t.is_inference()
                            )
                            else path_sample.x_t
                        ),
                        diff,
                    )
                    if riem_sq.ndim == 1:
                        per_sample = riem_sq
                    elif riem_sq.numel() == 0:
                        per_sample = (riem_sq * 0.0).sum(
                            dim=tuple(range(1, riem_sq.ndim))
                        )
                    else:
                        per_sample = riem_sq.mean(dim=tuple(range(1, riem_sq.ndim)))
                else:
                    active_exp = active_mask.unsqueeze(-1)
                    safe_diff = torch.where(active_exp, diff, torch.zeros_like(diff))
                    # Also mask padded x_t before computing metric factors (e.g. PoincareBall)
                    # so NaN padded positions never poison the loss or x_t gradients.
                    safe_x_t = torch.where(
                        active_exp, path_sample.x_t, torch.zeros_like(path_sample.x_t)
                    )
                    if (
                        torch.is_grad_enabled()
                        and not _is_compiling()
                        and safe_x_t.is_inference()
                    ):
                        safe_x_t = safe_x_t.clone()
                    riem_sq = _riemannian_norm_sq(self.manifold, safe_x_t, safe_diff)
                    num, denom = _masked_row_sums(riem_sq, mask_w, denom)
                    safe_denom = torch.where(
                        sample_valid, denom, torch.ones_like(denom)
                    )
                    per_sample = torch.where(
                        sample_valid, num / safe_denom, torch.zeros_like(num)
                    )

            if weights is not None:
                mul_dtype = _promoted_float_dtype(per_sample.dtype, weights.dtype)
                ps_w = per_sample.to(dtype=mul_dtype)
                w_safe = weights.to(dtype=mul_dtype)
                # Sanitize masked-out sample weights BEFORE multiplying so infinite
                # endpoint weights on masked rows never create 0 * inf = NaN!
                if sample_valid is not None:
                    w_safe = torch.where(sample_valid, w_safe, torch.zeros_like(w_safe))
                drop_ps_nf = (w_safe == 0.0) & (~torch.isfinite(ps_w))
                ps_w = torch.where(drop_ps_nf, torch.zeros_like(ps_w), ps_w)
                per_sample = ps_w * w_safe

            if row_bad_mask is not None and sample_valid is not None:
                per_sample = torch.where(
                    row_bad_mask, per_sample.new_full((), float("nan")), per_sample
                )
                sample_valid = sample_valid | row_bad_mask

            if self.reduction == "none":
                return per_sample.to(dtype=out_dtype)
            if self.reduction == "sum":
                return per_sample.sum().to(dtype=out_dtype)
            # reduction == "mean"
            if sample_valid is None:
                return per_sample.mean().to(dtype=out_dtype)
            valid_count = sample_valid.to(dtype=per_sample.dtype).sum()
            has_any = valid_count > 0.0
            safe_count = torch.where(has_any, valid_count, torch.ones_like(valid_count))
            return torch.where(
                has_any,
                per_sample.sum() / safe_count,
                (per_sample * 0.0).sum(),
            ).to(dtype=out_dtype)
