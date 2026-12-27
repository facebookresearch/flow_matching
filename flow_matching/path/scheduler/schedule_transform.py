# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import sys
from fractions import Fraction
from typing import Any, cast, Optional

import torch
from torch import Tensor

from flow_matching.path.scheduler.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.utils import ModelWrapper, unsqueeze_to_match

_BUILTIN_SCHEDULERS: tuple[tuple[type[Scheduler], str], ...] = (
    (VPScheduler, "vp"),
    (LinearVPScheduler, "linear_vp"),
    (PolynomialConvexScheduler, "poly"),
    (CondOTScheduler, "condot"),
    (CosineScheduler, "cosine"),
)


def _builtin_kind(scheduler: Scheduler, *, check_inverse: bool = False) -> str:
    """Return a tag for built-in schedulers or unmodified subclasses (empty if overridden)."""
    sched_type = type(scheduler)
    inst_dict = getattr(scheduler, "__dict__", {})
    if check_inverse and "snr_inverse" in inst_dict:
        return ""
    for cls, tag in _BUILTIN_SCHEDULERS:
        if sched_type is cls or (
            isinstance(scheduler, cls) and sched_type.__call__ is cls.__call__
        ):
            if check_inverse:
                if sched_type.snr_inverse is not cls.snr_inverse:
                    return ""
                if issubclass(cls, ConvexScheduler) and (
                    "kappa_inverse" in inst_dict
                    or getattr(sched_type, "kappa_inverse", None)
                    is not cls.kappa_inverse
                ):
                    return ""
            return tag
    return ""


def _new_power_kind(scheduler: Scheduler) -> str:
    """Return ``"condot"`` or ``"poly"`` if ``scheduler`` inherits their ``__call__``."""
    sched_call = type(scheduler).__call__
    if sched_call is CondOTScheduler.__call__:
        return "condot"
    if (
        isinstance(scheduler, PolynomialConvexScheduler)
        and sched_call is PolynomialConvexScheduler.__call__
    ):
        return "poly"
    return ""


def _uses_default_convex_snr_inverse(scheduler: Scheduler) -> bool:
    """Return True when ``scheduler`` uses the unmodified ``ConvexScheduler.snr_inverse``."""
    return (
        isinstance(scheduler, ConvexScheduler)
        and "snr_inverse" not in scheduler.__dict__
        and type(scheduler).snr_inverse is ConvexScheduler.snr_inverse
    )


def _is_finite_real(val: Any) -> bool:
    """Return True if scalar ``val`` is finite without calling ``math.isfinite`` (SymFloat-safe)."""
    return bool(val == val and abs(val) < float("inf"))


def _two_prod_float(a: float, b: float) -> tuple[float, float]:
    """Error-free Veltkamp-Dekker float64 product ``a * b == hi + lo`` (pure float, Dynamo-safe)."""
    hi = a * b
    if not math.isfinite(hi):
        return hi, 0.0
    split = 134217729.0  # 2^27 + 1
    ca = split * a
    cb = split * b
    if not (math.isfinite(ca) and math.isfinite(cb)):
        return hi, 0.0
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    lo = ((a_hi * b_hi - hi) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return hi, lo


def _two_sum_float(a: float, b: float) -> tuple[float, float]:
    """Error-free Knuth float64 sum ``a + b == s + e`` (pure float, Dynamo-safe)."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _declining_vp_disc_0_s_float(
    b_o: float, B_o: float, b_n: float, B_n: float, s_o: float
) -> float:
    """Compute exact ``(b_o^2 + (B_o - b_o)*(b_n + B_n)) / s_o^2`` via Shewchuk expansion (Dynamo-safe)."""
    # Normalize by exact power-of-two 2^-e (zero mantissa rounding even for
    # non-power-of-two scales like s_o = 3.0), run the exact 5-product Shewchuk
    # expansion, and divide by s_o_p2^2 only after cancellation.
    s_o_p2, e = math.frexp(s_o)
    b_o_p2 = math.ldexp(b_o, -e)
    B_o_p2 = math.ldexp(B_o, -e)
    try:
        b_n_p2 = math.ldexp(b_n, -e)
        B_n_p2 = math.ldexp(B_n, -e)
    except OverflowError:
        return float("-inf")
    if not (math.isfinite(b_n_p2) and math.isfinite(B_n_p2)):
        return float("-inf")
    terms: list[float] = []
    for x_f, y_f in (
        (b_o_p2, b_o_p2),
        (B_o_p2, b_n_p2),
        (B_o_p2, B_n_p2),
        (-b_o_p2, b_n_p2),
        (-b_o_p2, B_n_p2),
    ):
        hi, lo = _two_prod_float(x_f, y_f)
        if not math.isfinite(hi):
            return float("-inf")
        if hi != 0.0:
            terms.append(hi)
        if lo != 0.0:
            terms.append(lo)
    exp: list[float] = []
    for val in terms:
        q = val
        new_exp: list[float] = []
        for comp in exp:
            q, err = _two_sum_float(q, comp)
            if err != 0.0:
                new_exp.append(err)
        if q != 0.0:
            new_exp.append(q)
        exp = new_exp
    num = math.fsum(exp) if exp else 0.0
    return num / (s_o_p2 * s_o_p2)


def _declining_vp_disc_0_s(
    b_o: float, B_o: float, b_n: float, B_n: float, s_o: float
) -> float:
    """Compute exact ``(b_o^2 + (B_o - b_o)*(b_n + B_n)) / s_o^2``, returning ``+-inf`` on overflow."""
    f_bo = Fraction(b_o)
    f_Bo = Fraction(B_o)
    f_bn = Fraction(b_n)
    f_Bn = Fraction(B_n)
    f_so = Fraction(s_o)
    frac = (f_bo * f_bo + (f_Bo - f_bo) * (f_bn + f_Bn)) / (f_so * f_so)
    try:
        return float(frac)
    except OverflowError:
        return float("-inf") if frac.numerator < 0 else float("inf")


def _is_identical_builtin_scheduler(
    orig: Scheduler, new: Scheduler, orig_kind: str, new_kind: str
) -> bool:
    if not orig_kind or orig_kind != new_kind:
        return False
    if orig_kind in ("condot", "cosine", "linear_vp"):
        return True
    if orig_kind == "poly":
        orig_poly = cast(PolynomialConvexScheduler, orig)
        new_poly = cast(PolynomialConvexScheduler, new)
        return orig_poly.n == new_poly.n
    if orig_kind == "vp":
        orig_vp = cast(VPScheduler, orig)
        new_vp = cast(VPScheduler, new)
        return (
            orig_vp.beta_min == new_vp.beta_min and orig_vp.beta_max == new_vp.beta_max
        )
    return False


def _eval_new_scheduler(
    scheduler: Scheduler, r_val: Tensor, new_kind: str
) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    if new_kind == "linear_vp" and not r_val.dtype.is_complex:
        at_end = (r_val == 1.0) | (r_val == -1.0)
        safe_r = torch.where(at_end, torch.zeros_like(r_val), r_val)
        out = scheduler(t=safe_r)
        alpha_r = r_val
        sigma_r = torch.where(at_end, torch.zeros_like(out.sigma_t), out.sigma_t)
        return alpha_r, sigma_r, out.d_alpha_t, out.d_sigma_t, at_end
    if (
        new_kind == "vp"
        and cast(VPScheduler, scheduler).beta_min > 0.0
        and not r_val.dtype.is_complex
    ):
        at_end = r_val == 1.0
        safe_r = torch.where(at_end, torch.zeros_like(r_val), r_val)
        out = scheduler(t=safe_r)
        alpha_r = torch.where(at_end, torch.ones_like(out.alpha_t), out.alpha_t)
        sigma_r = torch.where(at_end, torch.zeros_like(out.sigma_t), out.sigma_t)
        d_alpha_r = torch.where(
            at_end,
            torch.full_like(out.d_alpha_t, 0.5 * cast(VPScheduler, scheduler).beta_min),
            out.d_alpha_t,
        )
        return alpha_r, sigma_r, d_alpha_r, out.d_sigma_t, at_end
    out = scheduler(t=r_val)
    return out.alpha_t, out.sigma_t, out.d_alpha_t, out.d_sigma_t, None


def _endpoint_limit_3(
    c1: Tensor, c2: Tensor, c3: Tensor, *, k: float = 2.0
) -> "tuple[Tensor, Tensor]":
    """Extrapolate a float64 coefficient from three geometric samples at ``h, k*h, k^2*h``.

    Compares the two Richardson extrapolations ``E12 = (k*c1 - c2) / (k - 1)``
    and ``E23 = (k*c2 - c3) / (k - 1)`` relative to ``max(|E12|, |E23|)`` (tolerance
    ``1e-4``) plus floating-point roundoff of the raw samples and an absolute floor
    of ``1e-15``, returning ``(limit, finite_all)``. A limit smaller than half of the
    largest raw sample is not certified (a zero limit cannot be told apart from a
    small term hidden below the probe step, such as ``w t^2`` under ``t^4``), unless
    all samples are below ``1e-12``. Divergent, oscillating, fractional-power, and
    uncertified limits stay ``NaN``.
    """
    finite_all = torch.isfinite(c1) & torch.isfinite(c2) & torch.isfinite(c3)
    inv_km1 = 1.0 / (k - 1.0)
    e12 = (k * c1 - c2) * inv_km1
    e23 = (k * c2 - c3) * inv_km1
    extrap_scale = torch.maximum(e12.abs(), e23.abs())
    raw_scale = torch.maximum(c1.abs(), torch.maximum(c2.abs(), c3.abs()))
    eps = torch.finfo(c1.dtype).eps
    agree = finite_all & (
        (e12 - e23).abs() <= 1e-4 * extrap_scale + 16.0 * eps * raw_scale + 1e-15
    )
    resolved = (e12.abs() >= 0.5 * raw_scale) | (raw_scale <= 1e-12)
    return (
        torch.where(agree & resolved, e12, torch.full_like(c1, float("nan"))),
        finite_all,
    )


def _primal_zero_tangent(t: Tensor) -> Tensor:
    """Return ``t``'s primal values detached from reverse-mode and forward-mode AD.

    Recursively unwraps and re-wraps ``BatchedTensor`` layers so ``jvp(vmap(...))``
    and native ``forward_ad`` over ``vmap`` never invoke ``_unpack_dual`` on a
    batched tensor.
    """
    t_d = t.detach()
    if "torch._dynamo" in sys.modules and torch._dynamo.is_compiling():
        return t_d
    if torch._C._functorch.is_batchedtensor(t_d):
        val = torch._C._functorch.get_unwrapped(t_d)
        bdim = torch._C._functorch.maybe_get_bdim(t_d)
        level = torch._C._functorch.maybe_get_level(t_d)
        return torch._C._functorch._add_batch_dim(
            _primal_zero_tangent(val), bdim, level
        )
    if (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._functorch.is_functorch_wrapped_tensor(t_d)
    ):
        return torch.autograd.forward_ad.unpack_dual(t_d).primal
    return t_d


def _promote_float_dtypes(d1: torch.dtype, d2: torch.dtype) -> torch.dtype:
    """Promote dtypes without calling torch.promote_types (PyTorch 2.1 Dynamo-safe)."""
    if d1 == d2:
        return d1
    if d1.is_complex or d2.is_complex:
        return torch.promote_types(d1, d2)
    if d1 == torch.float64 or d2 == torch.float64:
        return torch.float64
    if d1 == torch.float32 or d2 == torch.float32:
        return torch.float32
    if (d1 == torch.float16 and d2 == torch.bfloat16) or (
        d1 == torch.bfloat16 and d2 == torch.float16
    ):
        return torch.float32
    if d1.is_floating_point and not d2.is_floating_point:
        return d1
    if d2.is_floating_point and not d1.is_floating_point:
        return d2
    return torch.promote_types(d1, d2)


class ScheduleTransformedModel(ModelWrapper):
    """
    Change of scheduler for a velocity model.

    This class wraps a given velocity model and transforms its scheduling
    to a new scheduler function. It modifies the time
    dynamics of the model according to the new scheduler while maintaining
    the original model's behavior.

    Example:

    .. code-block:: python

        import torch
        from flow_matching.path.scheduler import (
            CondOTScheduler,
            CosineScheduler,
            ScheduleTransformedModel,
        )
        from flow_matching.solver import ODESolver
        from flow_matching.utils import ModelWrapper

        class ZeroVelocity(ModelWrapper):
            def __init__(self):
                super().__init__(torch.nn.Identity())

            def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                return torch.zeros_like(x)

        # Initialize the model and schedulers
        model = ZeroVelocity()
        original_scheduler = CondOTScheduler()
        new_scheduler = CosineScheduler()

        # Create the transformed model
        transformed_model = ScheduleTransformedModel(
            velocity_model=model,
            original_scheduler=original_scheduler,
            new_scheduler=new_scheduler,
        )

        # Set up the solver
        solver = ODESolver(velocity_model=transformed_model)

        x_0 = torch.randn([10, 2])  # Example initial condition

        x_1 = solver.sample(
            time_grid=torch.tensor([0.0, 1.0]),
            x_init=x_0,
            step_size=0.1,
        )

    Note:
        When ``original_scheduler`` has positive initial SNR (``snr(0) > 0``,
        for example :class:`VPScheduler`) and ``new_scheduler`` starts at
        ``snr(0) == 0`` (for example :class:`PolynomialConvexScheduler`,
        :class:`CondOTScheduler`, or :class:`CosineScheduler`), the scale-time
        transform has a ``1/r`` singularity at ``r = 0`` (returning ``NaN`` at
        ``r = 0``). Start sampling at ``r > 0`` (for example ``time_grid[0] > 0``)
        when transforming from a positive-initial-SNR schedule to a zero-initial-SNR
        schedule.

    Args:
        velocity_model (ModelWrapper): The original velocity model to be transformed.
        original_scheduler (Scheduler): The scheduler used by the original model. Must implement the snr_inverse function.
        new_scheduler (Scheduler): The new scheduler to be applied to the model.

    Raises:
        AssertionError: If ``original_scheduler`` lacks a callable ``snr_inverse`` method.
    """

    def __init__(
        self,
        velocity_model: ModelWrapper,
        original_scheduler: Scheduler,
        new_scheduler: Scheduler,
    ):
        super().__init__(model=velocity_model)
        self._orig_kind: str = ""
        self._uses_default_convex_snr_inverse: bool = False
        self._new_kind: str = ""
        self._new_power_kind: str = ""
        self._vp_declining_disc_0_s: Optional[float] = None
        self._vp_cached_betas: Optional[tuple[float, float, float, float]] = None
        if not (
            hasattr(original_scheduler, "snr_inverse")
            and callable(original_scheduler.snr_inverse)
        ):
            raise AssertionError(
                "The original scheduler must have a callable 'snr_inverse' method."
            )
        self.original_scheduler = original_scheduler
        self.new_scheduler = new_scheduler

    def _refresh_vp_pair_cache(self) -> None:
        orig_sched = getattr(self, "original_scheduler", None)
        new_sched = getattr(self, "new_scheduler", None)
        if (
            self._orig_kind == "vp"
            and self._new_kind == "vp"
            and orig_sched is not None
            and new_sched is not None
        ):
            orig_vp = cast(VPScheduler, orig_sched)
            new_vp = cast(VPScheduler, new_sched)
            b_o = orig_vp.beta_min
            B_o = orig_vp.beta_max
            b_n = new_vp.beta_min
            B_n = new_vp.beta_max
            if B_o < b_o:
                s_o = max(b_o, B_o)
                self._vp_declining_disc_0_s = _declining_vp_disc_0_s(
                    b_o, B_o, b_n, B_n, s_o
                )
                self._vp_cached_betas = (b_o, B_o, b_n, B_n)
                return
        self._vp_declining_disc_0_s = None
        self._vp_cached_betas = None

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "original_scheduler":
            if not (hasattr(value, "snr_inverse") and callable(value.snr_inverse)):
                raise AssertionError(
                    "The original scheduler must have a callable 'snr_inverse' method."
                )
            # Clear any stale module/dict entry when switching between plain
            # Scheduler objects and nn.Module-backed custom schedulers.
            if name in self._modules and not isinstance(value, torch.nn.Module):
                del self._modules[name]
            elif name in self.__dict__ and isinstance(value, torch.nn.Module):
                del self.__dict__[name]
            super().__setattr__(name, value)
            self._orig_kind = _builtin_kind(value, check_inverse=True)
            self._uses_default_convex_snr_inverse = _uses_default_convex_snr_inverse(
                value
            )
            self._refresh_vp_pair_cache()
            return
        if name == "new_scheduler":
            if name in self._modules and not isinstance(value, torch.nn.Module):
                del self._modules[name]
            elif name in self.__dict__ and isinstance(value, torch.nn.Module):
                del self.__dict__[name]
            super().__setattr__(name, value)
            self._new_kind = _builtin_kind(value, check_inverse=False)
            self._new_power_kind = _new_power_kind(value)
            self._refresh_vp_pair_cache()
            return
        super().__setattr__(name, value)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        orig_sched = getattr(self, "original_scheduler", None)
        new_sched = getattr(self, "new_scheduler", None)
        if orig_sched is not None:
            self._orig_kind = _builtin_kind(orig_sched, check_inverse=True)
            self._uses_default_convex_snr_inverse = _uses_default_convex_snr_inverse(
                orig_sched
            )
        if new_sched is not None:
            self._new_kind = _builtin_kind(new_sched, check_inverse=False)
            self._new_power_kind = _new_power_kind(new_sched)
        self._refresh_vp_pair_cache()

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        r"""
        Compute the transformed marginal velocity field for a new scheduler.
        This method implements a post-training velocity scheduler change for
        affine conditional flows. It transforms a generating marginal velocity
        field :math:`u_t(x)` based on an original scheduler to a new marginal velocity
        field :math:`\bar{u}_r(x)` based on a different scheduler, while maintaining
        the same data coupling.
        The transformation is based on the scale-time (ST) transformation
        between the two conditional flows, defined as:

        .. math::

            \bar{X}_r = s_r X_{t_r},

        where :math:`X_t` and :math:`\bar{X}_r` are defined by their respective schedulers.
        The ST transformation is computed as:

        .. math::

            t_r = \rho^{-1}(\bar{\rho}(r)) \quad \text{and} \quad  s_r = \frac{\bar{\sigma}_r}{\sigma_{t_r}}.

        Here, :math:`\rho(t)` is the signal-to-noise ratio (SNR) defined as:

        .. math::

            \rho(t) = \frac{\alpha_t}{\sigma_t}.

        :math:`\bar{\rho}(r)` is similarly defined for the new scheduler.
        The marginal velocity for the new scheduler is then given by:

        .. math::

            \bar{u}_r(x) = \left(\frac{\dot{s}_r}{s_r}\right) x + s_r \dot{t}_r u_{t_r}\left(\frac{x}{s_r}\right).

        Scale and time transformation coefficients are computed in at least
        ``float32`` to avoid reduced-precision cancellation and overflow during
        backward reductions. Floating-point ``t`` is passed to the wrapped model in
        ``t.dtype`` (integer ``t`` is promoted to ``float32`` or ``float64`` per
        ``torch.get_default_dtype()``), while floating-point or complex ``x`` is
        passed to the wrapped model in ``x.dtype`` (integer ``x`` is promoted to
        ``t``'s floating dtype), so the model sees ``x / s_r`` rounded to ``x.dtype``
        (pass ``x`` in the wider dtype to evaluate a model that accepts it at the
        precision of ``t``). For a 0-D ``t`` (one solver step) the output stays in
        the promoted dtype of ``(x.dtype, u_t.dtype)``, so solvers do not widen
        half-precision model inputs; for a batched ``t`` it is promoted to
        ``(x.dtype, t.dtype, u_t.dtype)`` (note that a 0-D ``float16`` transformed
        velocity above 65504 overflows ``float16``). The direct identity pass-through applies when
        ``original_scheduler is new_scheduler`` or both are equal built-in
        schedulers; distinct custom scheduler instances use the general transform. Reassigning ``original_scheduler`` or ``new_scheduler`` updates cached dispatch metadata immediately (automatically tracked under ``torch.compile`` on PyTorch >= 2.4; on PyTorch 2.1–2.3 reset Dynamo after mutating ``nn.Module`` attributes).

        When a custom scheduler has zero slope at an exact endpoint (for example
        :math:`\alpha_t = t^2` at :math:`r = 0`), the coefficients there are
        :math:`0 / 0`; the transform then returns the one-sided limit, extrapolated
        from samples just inside the endpoint, where that limit is finite, and
        ``NaN`` where it is infinite or the samples do not resolve it (note that
        this numerical estimate assumes well-separated endpoint orders and cannot
        distinguish nearly equal powers such as :math:`t^{1.999}` vs :math:`t^2`
        from constants in finite precision). The limit is extrapolated only when
        the time is evaluated in float64 (a float64 ``t``, or an integer ``t``
        under a float64 default dtype); in lower precision these coefficients stay
        ``NaN``, because float32 probes cannot tell a small hidden term (such as
        :math:`w t^2` with a small :math:`w` under :math:`t^4`) from zero. A
        returned limit is one where two Richardson estimates agree and the
        limit is not small against the samples, so zero limits (for example
        :math:`t^2 \to t^4`) also stay ``NaN``. On the family
        :math:`\kappa = w t^2 + (1 - w) t^p` (:math:`2.1 \le p \le 5`,
        :math:`10^{-25} \le w \le 0.5`) the measured relative error of a returned
        limit is below ``1e-3``. This is a measured bound, not a guarantee for
        every schedule: a feature of the schedule finer than the probe step is not
        seen.
        Extrapolated coefficients at exact ``0 / 0`` endpoints are detached from
        ``t`` and from custom scheduler parameters (their contribution to those
        derivatives is zero there, while non-extrapolated terms stay live).

        Args:
            x (Tensor): :math:`x_t`, the input tensor.
            t (Tensor): The time tensor (denoted as :math:`r` above).
            **extras: Additional arguments for the model.
        Returns:
            Tensor: The transformed velocity.
        """
        if t.ndim == 0 and t.device.type == "cpu" and x.device.type != "cpu":
            # A 0-D CPU time (e.g. from iterating over a CPU time grid) acts as a scalar
            # in PyTorch ops with device tensors; the coefficient reshapes below would
            # turn it into a (1, ..., 1) CPU tensor, so move it to x.device first.
            t = t.to(device=x.device, non_blocking=True)
        r_orig = t
        # Compute scale/time coefficients in >= float32 for reduced-precision inputs
        # so large spatial reductions do not overflow intermediate backward terms
        # before cancellation.
        r_dtype = r_orig.dtype
        if r_dtype.is_floating_point:
            acc_dtype = torch.float64 if r_dtype == torch.float64 else torch.float32
        else:
            acc_dtype = (
                torch.float64
                if torch.get_default_dtype() == torch.float64
                else torch.float32
            )
        r = r_orig.to(dtype=acc_dtype)

        orig_kind = self._orig_kind
        lvp_sing: Optional[Tensor] = None
        new_kind = self._new_kind
        is_identity = (
            self.original_scheduler is self.new_scheduler
            or _is_identical_builtin_scheduler(
                self.original_scheduler, self.new_scheduler, orig_kind, new_kind
            )
        )
        if is_identity:
            r_out_dtype = r_dtype if r_dtype.is_floating_point else acc_dtype
            x_in_dtype = (
                x.dtype
                if (x.dtype.is_floating_point or x.dtype.is_complex)
                else r_out_dtype
            )
            t_model_raw = (
                r_orig if r_dtype.is_floating_point else r_orig.to(dtype=acc_dtype)
            )
            x_in = x.to(dtype=x_in_dtype)
            invalid_t = ~torch.isfinite(t_model_raw)
            t_model = torch.where(invalid_t, torch.zeros_like(t_model_raw), t_model_raw)
            u_t = self.model(x=x_in, t=t_model, **extras)
            base_dtype = (
                _promote_float_dtypes(x_in_dtype, r_out_dtype)
                if r_orig.ndim > 0
                else x_in_dtype
            )
            out_dtype = _promote_float_dtypes(base_dtype, u_t.dtype)
            u_out = torch.broadcast_tensors(u_t.to(dtype=out_dtype), x_in)[0]
            # Keep x and r connected to the autograd graph for constant or
            # time-independent models via boolean-true torch.where, which
            # preserves -0.0 signbits, +-inf outputs, and zero gradients on
            # +-inf rows without arithmetic.
            if x_in.requires_grad:
                u_out = torch.where(
                    torch.ones((), device=u_out.device, dtype=torch.bool),
                    u_out,
                    x_in.to(dtype=out_dtype),
                )
            if t_model.requires_grad:
                u_out = torch.where(
                    torch.ones((), device=u_out.device, dtype=torch.bool),
                    u_out,
                    unsqueeze_to_match(t_model.to(dtype=out_dtype), u_out),
                )
            invalid_t_x = unsqueeze_to_match(invalid_t, u_out)
            return torch.where(
                invalid_t_x,
                torch.full_like(u_out, float("nan")),
                u_out,
            )
        if orig_kind == "vp" and new_kind == "vp":
            # Both schedules are unit-norm VP, so matching SNR is equivalent to
            # matching integrated rates T_orig(t) = T_new(r) with s_r == 1 and
            # d_log_s_r == 0 identically. Normalize by s_o = max(b_o, B_o) and
            # s_n = max(b_n, B_n) so extreme scales (1e-200 to 1e+155) never
            # overflow/underflow b_o^2, and anchor declining discriminants at
            # r = 0 using exact Fraction arithmetic to avoid cancellation.
            orig_vp = cast(VPScheduler, self.original_scheduler)
            new_vp = cast(VPScheduler, self.new_scheduler)
            vp_acc_dtype = (
                torch.float32 if r_orig.device.type == "mps" else torch.float64
            )
            r_vp = r_orig.to(dtype=vp_acc_dtype)
            b_o = orig_vp.beta_min
            B_o = orig_vp.beta_max
            b_n = new_vp.beta_min
            B_n = new_vp.beta_max
            s_o = max(b_o, B_o)
            s_n = max(b_n, B_n)
            b_os = b_o / s_o
            B_os = B_o / s_o
            b_ns = b_n / s_n
            B_ns = B_n / s_n
            ratio = s_n / s_o
            one_minus_r = 1.0 - r_vp
            dT_new_s = b_ns * r_vp + B_ns * one_minus_r
            T_new_s = 0.5 * one_minus_r * (b_ns + dT_new_s)
            bn_so = b_n / s_o
            Bn_so = B_n / s_o
            # Compute dT_new / s_o and T_new / s_o directly from (b_n/s_o, B_n/s_o)
            # when finite (masking non-finite Bn_so at one_minus_r == 0) so
            # disparate new betas (e.g. B_n >> b_n or s_n/s_o > float64 max)
            # never lose b_n / s_o at r = 1.0 to b_n / s_n underflow or inf * 0.
            if _is_finite_real(bn_so) and _is_finite_real(Bn_so):
                dT_new_scaled = bn_so * r_vp + Bn_so * one_minus_r
                T_new_scaled = one_minus_r * (0.5 * bn_so + 0.5 * dT_new_scaled)
            elif _is_finite_real(bn_so):
                zero_omr = one_minus_r == 0
                Bn_term = torch.where(
                    zero_omr, torch.zeros_like(one_minus_r), Bn_so * one_minus_r
                )
                dT_new_scaled = bn_so * r_vp + Bn_term
                T_new_scaled = torch.where(
                    zero_omr,
                    torch.zeros_like(one_minus_r),
                    one_minus_r * (0.5 * bn_so + 0.5 * dT_new_scaled),
                )
            else:
                T_new_scaled = torch.where(
                    T_new_s == 0, torch.zeros_like(T_new_s), ratio * T_new_s
                )
                dT_new_scaled = torch.where(
                    dT_new_s == 0, torch.zeros_like(dT_new_s), ratio * dT_new_s
                )
            zero_r = 0.0 * r_vp
            if b_o == 0 and B_o > 0:
                if b_n == 0 and B_n > 0:
                    ratio_sqrt = math.sqrt(B_n) / math.sqrt(B_o)
                    q_vp = ratio_sqrt * one_minus_r
                    dt_vp = ratio_sqrt + zero_r
                else:
                    t_nonpos = T_new_scaled <= 0
                    t_neg = T_new_scaled < 0
                    safe_T_new = torch.where(
                        t_nonpos, torch.ones_like(T_new_scaled), T_new_scaled
                    )
                    q_pos = torch.sqrt(2.0 * safe_T_new)
                    q_vp = torch.where(
                        t_neg,
                        torch.full_like(T_new_scaled, float("nan")),
                        torch.where(t_nonpos, torch.zeros_like(T_new_scaled), q_pos),
                    )
                    dt_vp = torch.where(
                        t_neg,
                        torch.full_like(T_new_scaled, float("nan")),
                        torch.where(
                            t_nonpos,
                            torch.copysign(
                                torch.full_like(T_new_scaled, float("inf")),
                                dT_new_scaled.detach(),
                            ),
                            dT_new_scaled / q_pos,
                        ),
                    )
            else:
                if B_o < b_o or b_os >= 1e-75:
                    disc_near1 = b_os * b_os + 2.0 * (B_os - b_os) * T_new_scaled
                    if B_o < b_o:
                        # Use precomputed exact rational disc(0) / s_o^2 to eliminate
                        # catastrophic b_o^2 + (B_o - b_o)*(b_n + B_n) cancellation near r = 0.
                        if (
                            self._vp_declining_disc_0_s is not None
                            and self._vp_cached_betas == (b_o, B_o, b_n, B_n)
                        ):
                            disc_0_s = self._vp_declining_disc_0_s
                        elif (
                            type(b_o) in (float, int)
                            and type(B_o) in (float, int)
                            and type(b_n) in (float, int)
                            and type(B_n) in (float, int)
                        ):
                            disc_0_s = _declining_vp_disc_0_s_float(
                                float(b_o),
                                float(B_o),
                                float(b_n),
                                float(B_n),
                                float(s_o),
                            )
                        else:
                            disc_0_s = float("nan")
                        if _is_finite_real(disc_0_s):
                            delta_T_s = 0.5 * r_vp * (B_ns + dT_new_s)
                            disc_near0 = disc_0_s - 2.0 * (B_os - b_os) * (
                                ratio * delta_T_s
                            )
                            disc = torch.where(r_vp < 0.5, disc_near0, disc_near1)
                        else:
                            disc = disc_near1
                    else:
                        disc = disc_near1
                    disc_nonpos = disc <= 0
                    disc_neg = disc < 0
                    safe_disc = torch.where(disc_nonpos, torch.ones_like(disc), disc)
                    sqrt_disc_pos = torch.sqrt(safe_disc)
                    denom_q = b_os + sqrt_disc_pos
                    q_vp = torch.where(
                        disc_neg,
                        torch.full_like(T_new_scaled, float("nan")),
                        torch.where(
                            disc_nonpos,
                            2.0 * T_new_scaled / b_os,
                            2.0 * T_new_scaled / denom_q,
                        ),
                    )
                    dt_vp = torch.where(
                        disc_neg,
                        torch.full_like(T_new_scaled, float("nan")),
                        torch.where(
                            disc_nonpos,
                            torch.copysign(
                                torch.full_like(T_new_scaled, float("inf")),
                                dT_new_scaled.detach(),
                            ),
                            dT_new_scaled / sqrt_disc_pos,
                        ),
                    )
                else:
                    # Disparate non-declining betas (B_o > 1e75 * b_o):
                    # - For large T_new where 2*(B_o - b_o)*T_new > 1e20 * b_o^2,
                    #   b_o^2 is below ulp(1)^2 relative to 2*(B_o - b_o)*T_new, so
                    #   scale by sqrt(s_n) / sqrt(s_o) without ever forming s_n / b_o.
                    # - Near T_new == 0 (including r = 1.0), keep base scale b_o and
                    #   compute ((B_o - b_o) * T_over_bo) / b_o so both values and
                    #   derivatives at r = 1.0 stay exact even when (B_o - b_o)/b_o > float64 max.
                    ratio_sqrt = math.sqrt(s_n) / math.sqrt(s_o)
                    t_pos = T_new_s > 0
                    safe_T_s_pos = torch.where(t_pos, T_new_s, torch.ones_like(T_new_s))
                    denom_big = torch.sqrt(2.0 * (B_os - b_os) * safe_T_s_pos)
                    w_over_so_sqrt = denom_big * ratio_sqrt
                    is_big = t_pos & (w_over_so_sqrt > (1e10 * b_os))
                    q_big = (denom_big / (B_os - b_os)) * ratio_sqrt
                    dt_big = (dT_new_s / denom_big) * ratio_sqrt

                    bn_over_bo = b_n / b_o
                    if _is_finite_real(bn_over_bo):
                        safe_omr = torch.where(
                            is_big, torch.zeros_like(one_minus_r), one_minus_r
                        )
                        dT_over_bo = bn_over_bo * r_vp + (B_n * safe_omr) / b_o
                        T_over_bo = 0.5 * (
                            bn_over_bo * safe_omr + safe_omr * dT_over_bo
                        )
                        # Note: on ~is_big, 2*(B_o - b_o)*T_new <= 1e20 * b_o^2, so
                        # ((B_o - b_o) * T_over_bo) / b_o <= 0.5e20 (never overflows!).
                        inner = 1.0 + 2.0 * (((B_o - b_o) * T_over_bo) / b_o)
                        disc_nonpos = (~is_big) & (inner <= 0)
                        disc_neg = (~is_big) & (inner < 0)
                        safe_inner = torch.where(
                            disc_nonpos, torch.ones_like(inner), inner
                        )
                        sqrt_small = torch.sqrt(safe_inner)
                        q_small = torch.where(
                            disc_neg,
                            torch.full_like(T_over_bo, float("nan")),
                            torch.where(
                                disc_nonpos,
                                2.0 * T_over_bo,
                                2.0 * T_over_bo / (1.0 + sqrt_small),
                            ),
                        )
                        dt_small = torch.where(
                            disc_neg,
                            torch.full_like(T_over_bo, float("nan")),
                            torch.where(
                                disc_nonpos,
                                torch.copysign(
                                    torch.full_like(T_over_bo, float("inf")),
                                    dT_over_bo.detach(),
                                ),
                                dT_over_bo / sqrt_small,
                            ),
                        )
                    else:
                        t_neg = T_new_s < 0
                        q_small = torch.where(
                            t_neg,
                            torch.full_like(T_new_s, float("nan")),
                            torch.zeros_like(T_new_s),
                        )
                        dt_small = torch.where(
                            t_neg,
                            torch.full_like(T_new_s, float("nan")),
                            torch.copysign(
                                torch.full_like(T_new_s, float("inf")),
                                dT_new_s.detach(),
                            ),
                        )
                    q_vp = torch.where(is_big, q_big, q_small)
                    dt_vp = torch.where(is_big, dt_big, dt_small)
            t_acc = (1.0 - q_vp).to(dtype=acc_dtype)
            s_r = (1.0 + zero_r).to(dtype=acc_dtype)
            dt_r = dt_vp.to(dtype=acc_dtype)
            d_log_s_r = zero_r.to(dtype=acc_dtype)
        elif orig_kind == "vp":
            # For VP, alpha_t = exp(-T/2) and sigma_t = sqrt(1 - exp(-T)) satisfy
            # alpha_t^2 + sigma_t^2 = 1. Evaluate the scalar time transform in
            # float64 (where supported) so decreasing-rate discriminants
            # b^2 + 2*(B - b)*T do not suffer float32 cancellation inside (0, 1).
            orig_vp = cast(VPScheduler, self.original_scheduler)
            vp_acc_dtype = (
                torch.float32 if r_orig.device.type == "mps" else torch.float64
            )
            lvp_sing_vp: Optional[Tensor] = None
            if new_kind in ("condot", "poly", "cosine", "linear_vp"):
                r_vp = r_orig.to(dtype=vp_acc_dtype)
                alpha_r, sigma_r, d_alpha_r, d_sigma_r, lvp_sing_vp = (
                    _eval_new_scheduler(self.new_scheduler, r_vp, new_kind)
                )
            else:
                r_vp_out = self.new_scheduler(t=r)
                alpha_r = r_vp_out.alpha_t.to(dtype=vp_acc_dtype)
                sigma_r = r_vp_out.sigma_t.to(dtype=vp_acc_dtype)
                d_alpha_r = r_vp_out.d_alpha_t.to(dtype=vp_acc_dtype)
                d_sigma_r = r_vp_out.d_sigma_t.to(dtype=vp_acc_dtype)
            b = orig_vp.beta_min
            B = orig_vp.beta_max
            unit_norm_new = new_kind in ("cosine", "linear_vp")
            if unit_norm_new:
                zero_vp = 0.0 * alpha_r
                s_vp = 1.0 + zero_vp
                s_vp_sq = s_vp
                d_log_s_vp = zero_vp
            else:
                s_vp = torch.hypot(alpha_r, sigma_r)
                s_vp_sq = s_vp * s_vp
                d_log_s_vp = (alpha_r * d_alpha_r + sigma_r * d_sigma_r) / s_vp_sq
            near_one = alpha_r >= sigma_r
            zero_a0 = (~near_one) & (alpha_r == 0)
            safe_a1 = torch.where(near_one, alpha_r, torch.ones_like(alpha_r))
            if new_kind == "linear_vp" and not (b == 0 and B > 0):
                # For LinearVP on near_one, T(t_r) = -2 * log(r) avoids
                # LinearVP's singular d(sigma_r)/dr at r = 1; r = 0 is outside
                # the finite VP inverse domain and masked to NaN without leaking
                # into unselected batch rows.
                z = torch.zeros_like(alpha_r)
                z2 = z
                T_near1 = -2.0 * torch.log(safe_a1)
            else:
                z = torch.where(near_one, sigma_r / safe_a1, torch.zeros_like(alpha_r))
                z2 = z * z
                T_near1 = torch.log1p(z2)
            safe_a0 = torch.where(near_one | zero_a0, torch.ones_like(alpha_r), alpha_r)
            T_near0 = 2.0 * (torch.log(s_vp) - torch.log(safe_a0))
            T = torch.where(near_one, T_near1, T_near0)
            if b == 0 and B > 0:
                # Cancel sigma_r analytically via g(z^2) = log1p(z^2) / z^2.
                is_small_z = z2 < 1e-2
                sz2 = torch.where(is_small_z, z2, torch.zeros_like(z2))
                poly_g = 1.0 + sz2 * (
                    -0.5
                    + sz2
                    * (
                        1.0 / 3.0
                        + sz2 * (-0.25 + sz2 * (0.2 + sz2 * (-1.0 / 6.0 + sz2 / 7.0)))
                    )
                )
                safe_z2 = torch.where(is_small_z, torch.ones_like(z2), z2)
                g = torch.where(is_small_z, poly_g, torch.log1p(safe_z2) / safe_z2)
                sqrt_g = torch.sqrt(g)
                sqrt_2_over_B = (2.0 / B) ** 0.5
                q_near1 = sqrt_2_over_B * z * sqrt_g
                dt_near1 = (
                    sqrt_2_over_B
                    * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                    / (s_vp_sq * sqrt_g)
                )
                safe_T0 = torch.where(near_one | zero_a0, torch.ones_like(T), T)
                q_near0 = torch.sqrt(2.0 * safe_T0 / B)
                dt_near0 = (
                    2.0
                    * sigma_r
                    * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                    / (safe_a0 * s_vp_sq * (B * q_near0))
                )
                q_vp = torch.where(near_one, q_near1, q_near0)
                dt_vp = torch.where(near_one, dt_near1, dt_near0)
            else:
                scale = max(b, B)
                b_s = b / scale
                B_s = B / scale
                T_s = T / scale
                if B < b or b_s >= 1e-75:
                    disc = b_s * b_s + 2.0 * (B_s - b_s) * T_s
                    disc_nonpos = disc <= 0
                    disc_neg = disc < 0
                    safe_disc = torch.where(disc_nonpos, torch.ones_like(disc), disc)
                    sqrt_disc_pos = torch.sqrt(safe_disc)
                    q_fin = 2.0 * T_s / (b_s + sqrt_disc_pos)
                    q_vp = torch.where(
                        disc_neg,
                        torch.full_like(T_s, float("nan")),
                        torch.where(disc_nonpos, 2.0 * T_s / b_s, q_fin),
                    )
                    sqrt_disc_unscaled = scale * sqrt_disc_pos
                else:
                    # Disparate non-declining betas (B > 1e75 * b): compute large-T
                    # sqrt(2 * (B - b) * T) at unscaled magnitude (never forming T / b,
                    # which overflows for b = 1e-200) and keep base-b scaling only for
                    # small T near 0 where b^2 is comparable to 2 * (B - b) * T.
                    t_pos = T > 0
                    safe_T_pos = torch.where(t_pos, T, torch.ones_like(T))
                    w_sqrt = torch.sqrt(2.0 * safe_T_pos) * math.sqrt(B - b)
                    is_big = t_pos & (w_sqrt > (1e10 * b))
                    safe_T_small = torch.where(is_big, torch.zeros_like(T), T)
                    inner = 1.0 + 2.0 * (((B - b) * (safe_T_small / b)) / b)
                    disc_nonpos = (~is_big) & (inner <= 0)
                    disc_neg = (~is_big) & (inner < 0)
                    safe_inner = torch.where(disc_nonpos, torch.ones_like(inner), inner)
                    sqrt_small = torch.sqrt(safe_inner)
                    sqrt_disc_unscaled = torch.where(is_big, w_sqrt, b * sqrt_small)
                    q_small = torch.where(
                        disc_neg,
                        torch.full_like(T, float("nan")),
                        torch.where(
                            disc_nonpos,
                            2.0 * (safe_T_small / b),
                            2.0 * (safe_T_small / b) / (1.0 + sqrt_small),
                        ),
                    )
                    q_big = 2.0 * T / (b + w_sqrt)
                    q_vp = torch.where(is_big, q_big, q_small)
                safe_a = torch.where(alpha_r == 0, torch.ones_like(alpha_r), alpha_r)
                if unit_norm_new:
                    dt_fin = (2.0 * d_alpha_r) / (safe_a * sqrt_disc_unscaled)
                else:
                    dt_fin = (
                        2.0
                        * sigma_r
                        * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                        / (safe_a * s_vp_sq * sqrt_disc_unscaled)
                    )
                dt_vp = torch.where(
                    disc_neg,
                    torch.full_like(T_s, float("nan")),
                    torch.where(
                        disc_nonpos,
                        torch.full_like(T_s, float("inf")),
                        dt_fin,
                    ),
                )
            nan_vp = torch.full_like(q_vp, float("nan"))
            q_vp = torch.where(zero_a0, nan_vp, q_vp)
            dt_vp = torch.where(zero_a0, nan_vp, dt_vp)
            if lvp_sing_vp is not None and b == 0 and B > 0:
                dt_vp = torch.where(
                    lvp_sing_vp,
                    torch.copysign(
                        torch.full_like(dt_vp, float("inf")),
                        r_orig.detach().to(dtype=vp_acc_dtype),
                    ),
                    dt_vp,
                )
            t_acc = (1.0 - q_vp).to(dtype=acc_dtype)
            s_r = s_vp.to(dtype=acc_dtype)
            dt_r = dt_vp.to(dtype=acc_dtype)
            d_log_s_r = d_log_s_vp.to(dtype=acc_dtype)
        elif orig_kind == "linear_vp" and new_kind == "vp":
            # LinearVP and VP are both unit-norm (alpha^2 + sigma^2 = 1) with
            # matching sqrt(1 - r) noise cusps at r = 1: s_r == 1, d_log_s_r == 0,
            # t_r = alpha_r, dt_r = d_alpha_r is smooth and finite at r = 1.
            new_vp_out = self.new_scheduler(t=r)
            zero_r = 0.0 * r
            s_r = 1.0 + zero_r
            t_acc = new_vp_out.alpha_t
            dt_r = new_vp_out.d_alpha_t
            d_log_s_r = zero_r
        else:
            alpha_r, sigma_r, d_alpha_r, d_sigma_r, lvp_sing = _eval_new_scheduler(
                self.new_scheduler, r, new_kind
            )

            # Restrict closed-form inverses to exact built-in scheduler types so
            # user subclasses overriding __call__/snr_inverse are never bypassed.
            if orig_kind == "linear_vp":
                # For LinearVP, alpha_t = t and sigma_t = sqrt(1 - t^2) satisfy
                # alpha_t^2 + sigma_t^2 = 1, so s_r, t, dt_r, and d_log_s_r follow
                # directly from (alpha_r, sigma_r) without calling LinearVP's
                # singular d_sigma_t = -t / sqrt(1 - t^2) near t = 1.
                if new_kind in ("cosine", "vp"):
                    zero_r = 0.0 * r
                    s_r = 1.0 + zero_r
                    t_acc = alpha_r
                    dt_r = d_alpha_r
                    d_log_s_r = zero_r
                else:
                    s_r = torch.hypot(alpha_r, sigma_r)
                    s_r_sq = s_r * s_r
                    t_acc = alpha_r / s_r
                    dt_r = (
                        sigma_r
                        * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                        / (s_r_sq * s_r)
                    )
                    d_log_s_r = (alpha_r * d_alpha_r + sigma_r * d_sigma_r) / s_r_sq
            elif orig_kind == "poly":
                # Closed-form PolynomialConvexScheduler (kappa_t = t^n) avoids 0 / 0
                # and inf / inf removable singularities at r = 0.0 in dt_r. When the
                # derivative exponent lies in (0, 1), mask zero bases before pow so
                # unselected-row backward and zero-at-origin models do not leak NaN.
                orig_poly = cast(PolynomialConvexScheduler, self.original_scheduler)
                n_orig = float(orig_poly.n)
                if self._new_power_kind in ("condot", "poly"):
                    m_new = (
                        1.0
                        if self._new_power_kind == "condot"
                        else float(
                            cast(PolynomialConvexScheduler, self.new_scheduler).n
                        )
                    )
                    exp_ratio = m_new / n_orig
                    zero_r = 0.0 * r
                    s_r = 1.0 + zero_r
                    d_log_s_r = zero_r
                    if exp_ratio == 1.0:
                        t_acc = r
                        dt_r = 1.0 + zero_r
                    else:
                        dt_exp = exp_ratio - 1.0
                        if 0.0 < exp_ratio < 1.0:
                            r_zero = r == 0
                            safe_r = torch.where(r_zero, torch.ones_like(r), r)
                            t_acc = torch.where(
                                r_zero,
                                torch.zeros_like(r),
                                torch.pow(safe_r, exp_ratio),
                            )
                            dt_r = torch.where(
                                r_zero,
                                torch.full_like(r, float("inf")),
                                exp_ratio * t_acc / safe_r,
                            )
                        elif 0.0 < dt_exp < 1.0:
                            r_zero = r == 0
                            safe_r = torch.where(r_zero, torch.ones_like(r), r)
                            t_acc = torch.pow(r, exp_ratio)
                            dt_r = torch.where(
                                r_zero,
                                torch.zeros_like(r),
                                exp_ratio * torch.pow(safe_r, dt_exp),
                            )
                        else:
                            t_acc = torch.pow(r, exp_ratio)
                            dt_r = exp_ratio * torch.pow(r, dt_exp)
                else:
                    poly_acc_dtype = (
                        torch.float32 if r_orig.device.type == "mps" else torch.float64
                    )
                    r_p_vp: Optional[Tensor] = None
                    if new_kind in ("cosine", "linear_vp", "vp"):
                        r_p = r_orig.to(dtype=poly_acc_dtype)
                        r_p_vp = r_p
                        a_p, sg_p, da_p, dsg_p, lvp_sing_p = _eval_new_scheduler(
                            self.new_scheduler, r_p, new_kind
                        )
                        if lvp_sing_p is not None:
                            lvp_sing = lvp_sing_p
                    else:
                        a_p = alpha_r.to(dtype=poly_acc_dtype)
                        sg_p = sigma_r.to(dtype=poly_acc_dtype)
                        da_p = d_alpha_r.to(dtype=poly_acc_dtype)
                        dsg_p = d_sigma_r.to(dtype=poly_acc_dtype)
                    s_p = a_p + sg_p
                    d_log_s_p = (da_p + dsg_p) / s_p
                    kappa_p = a_p / s_p
                    d_kappa_p = (sg_p * da_p - a_p * dsg_p) / (s_p * s_p)
                    inv_n = 1.0 / n_orig
                    large_T: Optional[Tensor] = None
                    t_large: Optional[Tensor] = None
                    dt_large: Optional[Tensor] = None
                    if (
                        new_kind == "vp"
                        and r_p_vp is not None
                        and not r_p_vp.dtype.is_complex
                        and 0.5
                        * (
                            cast(VPScheduler, self.new_scheduler).beta_min
                            + cast(VPScheduler, self.new_scheduler).beta_max
                        )
                        > 30.0
                    ):
                        # When integrated VP rate T is large (e.g. Poly(128) ->
                        # VP(2048, 2048)), alpha_r = exp(-T/2) underflows to 0
                        # or subnormal even though kappa^(1/n) = exp(-T/(2n)) is
                        # finite. Evaluate large-T rows directly in log space and
                        # mask them out of the raw kappa division below.
                        new_vp = cast(VPScheduler, self.new_scheduler)
                        one_minus_r_p = 1.0 - r_p_vp
                        beta_p = (
                            new_vp.beta_min * r_p_vp + new_vp.beta_max * one_minus_r_p
                        )
                        T_p = 0.5 * one_minus_r_p * (new_vp.beta_min + beta_p)
                        large_T = T_p > 30.0
                        safe_large_T = torch.where(
                            large_T, T_p, torch.full_like(T_p, 30.0)
                        )
                        var_large = -torch.expm1(-safe_large_T)
                        log_ratio = 0.5 * (safe_large_T + torch.log(var_large))
                        log_kappa = -(log_ratio + torch.log1p(torch.exp(-log_ratio)))
                        t_large = torch.exp(log_kappa * inv_n)
                        d_log_kappa = torch.sigmoid(log_ratio) * (
                            0.5 * beta_p / var_large
                        )
                        dt_large = inv_n * t_large * d_log_kappa
                    if inv_n == 1.0:
                        t_p = kappa_p
                        dt_p = d_kappa_p
                    else:
                        dt_exp = inv_n - 1.0
                        if 0.0 < inv_n < 1.0:
                            k_zero = kappa_p == 0
                            k_mask = k_zero | large_T if large_T is not None else k_zero
                            safe_k = torch.where(
                                k_mask, torch.ones_like(kappa_p), kappa_p
                            )
                            t_p = torch.where(
                                k_mask,
                                torch.zeros_like(kappa_p),
                                torch.pow(safe_k, inv_n),
                            )
                            # d_kappa / kappa overflows for float64-subnormal kappa
                            # even where t_p * d_kappa / kappa = k^(1/n - 1) * d_kappa
                            # is finite. Mask safe_k per branch so unselected branches
                            # never divide by subnormal kappa in backward, and detach
                            # k^(1/n - 1) when its derivative k^(1/n - 2) overflows.
                            if not torch.is_grad_enabled() and (
                                safe_k.dtype != torch.float64
                                or (
                                    torch.autograd.forward_ad._current_level < 0
                                    and not (
                                        "torch._dynamo" in sys.modules
                                        and torch._dynamo.is_compiling()
                                    )
                                    and not torch._C._functorch.is_functorch_wrapped_tensor(
                                        safe_k
                                    )
                                )
                            ):
                                # Without autograd only the values matter: fall back to
                                # k^(1/n - 1) * d_kappa / n where d_kappa / kappa overflows.
                                dk_over_k = d_kappa_p / safe_k
                                use_alt = (~k_mask) & torch.isinf(dk_over_k)
                                dt_k = torch.where(
                                    use_alt,
                                    inv_n * torch.pow(safe_k, dt_exp) * d_kappa_p,
                                    inv_n * t_p * dk_over_k,
                                )
                            else:
                                dk_over_k_det = d_kappa_p.detach() / safe_k.detach()
                                # Route to k^(1/n - 1) * d_kappa whenever either d_kappa/k
                                # or its quotient derivative d_kappa/k^2 overflows (e.g.
                                # FP64 r = 1e-308 or 1e-200), avoiding 0/0 NaN in backward.
                                use_alt = (~k_mask) & (
                                    torch.isinf(dk_over_k_det)
                                    | (~torch.isfinite(dk_over_k_det / safe_k.detach()))
                                )
                                k_main = torch.where(
                                    use_alt, torch.ones_like(safe_k), safe_k
                                )
                                dt_main = inv_n * t_p * (d_kappa_p / k_main)
                                k_alt = torch.where(
                                    use_alt, safe_k, torch.ones_like(safe_k)
                                )
                                alt_grad_ok = torch.isfinite(
                                    torch.pow(k_alt.detach(), dt_exp - 1.0)
                                )
                                k_alt_live = torch.where(
                                    alt_grad_ok, k_alt, torch.ones_like(k_alt)
                                )
                                dk_alt_live = torch.where(
                                    alt_grad_ok,
                                    d_kappa_p,
                                    torch.zeros_like(d_kappa_p),
                                )
                                dt_alt_live = (
                                    inv_n * torch.pow(k_alt_live, dt_exp) * dk_alt_live
                                )
                                dt_alt_det = (
                                    inv_n
                                    * torch.pow(k_alt.detach(), dt_exp)
                                    * d_kappa_p.detach()
                                )
                                dt_alt = torch.where(
                                    alt_grad_ok, dt_alt_live, dt_alt_det
                                )
                                dt_k = torch.where(use_alt, dt_alt, dt_main)
                                r_grad_bad = use_alt & (~alt_grad_ok)
                                s_p = torch.where(r_grad_bad, s_p.detach(), s_p)
                                d_log_s_p = torch.where(
                                    r_grad_bad, d_log_s_p.detach(), d_log_s_p
                                )
                                t_p = torch.where(r_grad_bad, t_p.detach(), t_p)
                            # 0 * inf: the limit depends on the order of kappa at
                            # r = 0. For a custom new scheduler evaluated in float64,
                            # probe dt just inside r = 0 and detach probe outputs
                            # immediately (preserving autograd.grad schedulers and
                            # isolating trainable parameters). Only apply at exact
                            # r == 0 (never at interior times where kappa underflows).
                            # Lower precision keeps NaN: float32 probes cannot tell a
                            # small hidden term (such as w t^2 under t^4) from zero.
                            dt_unknown = torch.full_like(kappa_p, float("nan"))
                            if not new_kind and acc_dtype == torch.float64:
                                eps_p = torch.finfo(acc_dtype).eps
                                h_pf = math.sqrt(eps_p)
                                h_pw = eps_p**0.25
                                r_primal_p = _primal_zero_tangent(r)

                                def _poly_dt_probe(step: float) -> Tensor:
                                    r_pr = r_primal_p.new_full(
                                        r.shape, step, dtype=acc_dtype
                                    )
                                    a_i, sg_i, da_i, dsg_i, _ = _eval_new_scheduler(
                                        self.new_scheduler, r_pr, new_kind
                                    )
                                    a_i = a_i.detach().to(dtype=poly_acc_dtype)
                                    sg_i = sg_i.detach().to(dtype=poly_acc_dtype)
                                    da_i = da_i.detach().to(dtype=poly_acc_dtype)
                                    dsg_i = dsg_i.detach().to(dtype=poly_acc_dtype)
                                    s_i = a_i + sg_i
                                    k_i = a_i / s_i
                                    dk_i = (sg_i * da_i - a_i * dsg_i) / (s_i * s_i)
                                    k_pos = k_i > 0
                                    safe_ki = torch.where(
                                        k_pos, k_i, torch.ones_like(k_i)
                                    )
                                    return torch.where(
                                        k_pos,
                                        inv_n * torch.pow(safe_ki, dt_exp) * dk_i,
                                        torch.full_like(k_i, float("nan")),
                                    )

                                dt_lf, dt_f_fin = _endpoint_limit_3(
                                    _poly_dt_probe(h_pf),
                                    _poly_dt_probe(2.0 * h_pf),
                                    _poly_dt_probe(4.0 * h_pf),
                                )
                                dt_lw, _ = _endpoint_limit_3(
                                    _poly_dt_probe(h_pw),
                                    _poly_dt_probe(2.0 * h_pw),
                                    _poly_dt_probe(4.0 * h_pw),
                                )
                                # Fall back to wide probes only when fine samples were
                                # lost to non-finite/zero-resolution arithmetic, never
                                # when finite fine samples disagreed.
                                dt_lim_p = torch.where(dt_f_fin, dt_lf, dt_lw)
                                dt_unknown = torch.where(
                                    r_primal_p == 0.0,
                                    dt_lim_p,
                                    torch.full_like(kappa_p, float("nan")),
                                ).detach()
                            dt_p = torch.where(
                                k_mask,
                                torch.where(
                                    d_kappa_p == 0,
                                    dt_unknown,
                                    torch.copysign(
                                        torch.full_like(kappa_p, float("inf")),
                                        d_kappa_p,
                                    ),
                                ),
                                dt_k,
                            )
                        elif 0.0 < dt_exp < 1.0:
                            k_zero = kappa_p == 0
                            k_mask = k_zero | large_T if large_T is not None else k_zero
                            safe_k = torch.where(
                                k_mask, torch.ones_like(kappa_p), kappa_p
                            )
                            t_p = torch.pow(kappa_p, inv_n)
                            dt_p = torch.where(
                                k_mask,
                                torch.zeros_like(kappa_p),
                                inv_n * torch.pow(safe_k, dt_exp) * d_kappa_p,
                            )
                        else:
                            t_p = torch.pow(kappa_p, inv_n)
                            dt_p = inv_n * torch.pow(kappa_p, dt_exp) * d_kappa_p
                    if (
                        large_T is not None
                        and t_large is not None
                        and dt_large is not None
                    ):
                        t_p = torch.where(large_T, t_large, t_p)
                        dt_p = torch.where(large_T, dt_large, dt_p)
                    t_acc = t_p.to(dtype=acc_dtype)
                    s_r = s_p.to(dtype=acc_dtype)
                    dt_r = dt_p.to(dtype=acc_dtype)
                    d_log_s_r = d_log_s_p.to(dtype=acc_dtype)
            else:

                def _generic_coeffs(
                    a_r: Tensor,
                    sg_r: Tensor,
                    da_r: Tensor,
                    dsg_r: Tensor,
                    *,
                    isolate_zero_div: bool = False,
                ) -> "tuple[Tensor, Tensor, Tensor, Tensor]":
                    z0_in: Optional[Tensor] = None
                    t_d_const: Optional[Tensor] = None
                    is_dynamo_compiling = (
                        "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()
                    )
                    ad_active = (
                        torch.is_grad_enabled()
                        or torch.autograd.forward_ad._current_level >= 0
                        or (
                            not is_dynamo_compiling
                            and torch._C._functorch.is_functorch_wrapped_tensor(a_r)
                        )
                    )
                    if isolate_zero_div and ad_active:
                        # Detect true 0 / 0 singular endpoints on detached primals
                        # (both schedules have zero slope so kappa_inverse/snr_inverse
                        # has infinite derivative) and substitute strictly interior
                        # 0.5 constants before calling the inverse so neither reverse
                        # nor forward AD evaluates 0 / sqrt(0) = NaN. Smooth zero-slope
                        # new -> nonzero-slope original rows (e.g. k=t -> Poly(2)) stay
                        # completely live.
                        a_d = _primal_zero_tangent(a_r)
                        sg_d = _primal_zero_tangent(sg_r)
                        da_d = _primal_zero_tangent(da_r)
                        dsg_d = _primal_zero_tangent(dsg_r)
                        if (
                            isinstance(self.original_scheduler, ConvexScheduler)
                            and self._uses_default_convex_snr_inverse
                        ):
                            t_d = self.original_scheduler.kappa_inverse(
                                kappa=a_d / (a_d + sg_d)
                            )
                        elif orig_kind == "cosine":
                            t_d = (2.0 / torch.pi) * torch.atan2(a_d, sg_d)
                        else:
                            t_d = self.original_scheduler.snr_inverse(a_d / sg_d)
                        t_d_const = _primal_zero_tangent(t_d)
                        orig_d = self.original_scheduler(t=t_d_const)
                        dt_num_d = sg_d * da_d - a_d * dsg_d
                        dt_den_d = (
                            orig_d.sigma_t.detach() * orig_d.d_alpha_t.detach()
                            - orig_d.alpha_t.detach() * orig_d.d_sigma_t.detach()
                        )
                        z0_in = (dt_num_d == 0) & (dt_den_d == 0)
                        half_c = torch.full(
                            a_r.shape, 0.5, dtype=a_r.dtype, device=a_r.device
                        )
                        a_inv = torch.where(z0_in, half_c, a_r)
                        sg_inv = torch.where(z0_in, half_c, sg_r)
                        a_r = torch.where(z0_in, a_d, a_r)
                        sg_r = torch.where(z0_in, sg_d, sg_r)
                        da_r = torch.where(z0_in, da_d, da_r)
                        dsg_r = torch.where(z0_in, dsg_d, dsg_r)
                    else:
                        a_inv, sg_inv = a_r, sg_r

                    if (
                        isinstance(self.original_scheduler, ConvexScheduler)
                        and self._uses_default_convex_snr_inverse
                    ):
                        t_g = self.original_scheduler.kappa_inverse(
                            kappa=a_inv / (a_inv + sg_inv)
                        )
                    elif orig_kind == "cosine":
                        t_g = (2.0 / torch.pi) * torch.atan2(a_inv, sg_inv)
                    else:
                        t_g = self.original_scheduler.snr_inverse(a_inv / sg_inv)

                    if z0_in is not None and t_d_const is not None:
                        t_g = torch.where(z0_in, t_d_const, t_g)

                    t_scheduler_output = self.original_scheduler(t=t_g)

                    alpha_t = t_scheduler_output.alpha_t
                    sigma_t = t_scheduler_output.sigma_t
                    d_alpha_t = t_scheduler_output.d_alpha_t
                    d_sigma_t = t_scheduler_output.d_sigma_t

                    # Use the equivalent alpha-ratio form when alpha_r > sigma_r so r -> 1
                    # (where sigma_r = sigma_t = 0) stays finite without 0 / 0 cancellation.
                    use_alpha = a_r > sg_r
                    safe_sigma_r = torch.where(use_alpha, torch.ones_like(sg_r), sg_r)
                    safe_sigma_t = torch.where(
                        use_alpha, torch.ones_like(sigma_t), sigma_t
                    )
                    safe_alpha_r = torch.where(use_alpha, a_r, torch.ones_like(a_r))
                    safe_alpha_t = torch.where(
                        use_alpha, alpha_t, torch.ones_like(alpha_t)
                    )

                    s_g = torch.where(
                        use_alpha, a_r / safe_alpha_t, sg_r / safe_sigma_t
                    )

                    dt_num = sg_r * da_r - a_r * dsg_r
                    dt_den = s_g * s_g * (sigma_t * d_alpha_t - alpha_t * d_sigma_t)
                    if isolate_zero_div:
                        z0 = (dt_num.detach() == 0) & (dt_den.detach() == 0)
                        safe_den = torch.where(z0, torch.ones_like(dt_den), dt_den)
                        safe_num = torch.where(z0, torch.zeros_like(dt_num), dt_num)
                        dt_g = torch.where(
                            z0,
                            torch.full_like(dt_num, float("nan")),
                            safe_num / safe_den,
                        )
                        dt_for_dl = torch.where(z0, torch.zeros_like(dt_g), dt_g)
                        dl_raw = torch.where(
                            use_alpha,
                            da_r / safe_alpha_r
                            - (d_alpha_t / safe_alpha_t) * dt_for_dl,
                            dsg_r / safe_sigma_r
                            - (d_sigma_t / safe_sigma_t) * dt_for_dl,
                        )
                        dl_g = torch.where(
                            z0, torch.full_like(dl_raw, float("nan")), dl_raw
                        )
                    else:
                        dt_g = dt_num / dt_den
                        dl_g = torch.where(
                            use_alpha,
                            da_r / safe_alpha_r - (d_alpha_t / safe_alpha_t) * dt_g,
                            dsg_r / safe_sigma_r - (d_sigma_t / safe_sigma_t) * dt_g,
                        )
                    return t_g, s_g, dt_g, dl_g

                is_custom_pair = not orig_kind or not new_kind
                t_acc, s_r, dt_r, d_log_s_r = _generic_coeffs(
                    alpha_r,
                    sigma_r,
                    d_alpha_r,
                    d_sigma_r,
                    isolate_zero_div=is_custom_pair,
                )
                if is_custom_pair and acc_dtype == torch.float64:
                    # A custom schedule may have zero slope at an exact endpoint
                    # (e.g. alpha_t = t^2 at r = 0 or 1 - (1 - t)^3 at r = 1), where
                    # the first-order formulas above give 0 / 0. In float64, probe at
                    # r's exact shape with 3 geometric steps (h, 2h, 4h), detaching
                    # outputs immediately, and use the wide fallback only where raw
                    # fine samples were non-finite; replace only NaN coefficients per
                    # entry. Lower precision keeps NaN (float32 probes cannot tell a
                    # small hidden term from zero).
                    eps_g = torch.finfo(acc_dtype).eps
                    # Probes just inside r = 0 are exact (h, 2h, 4h); probes at 1 - k h
                    # round with an absolute error of about eps, so the r = 1 side
                    # uses a larger fine step.
                    h_fine0 = math.sqrt(eps_g)
                    h_fine1 = eps_g**0.375
                    h_wide = eps_g**0.25
                    r_primal = _primal_zero_tangent(r)
                    is_end1 = r_primal == 1.0
                    is_end = (r_primal == 0.0) | is_end1

                    def _probe_triple(
                        step0: float, step1: float
                    ) -> "tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]":
                        cs_s: list[Tensor] = []
                        cs_dt: list[Tensor] = []
                        cs_dl: list[Tensor] = []
                        for mult in (1.0, 2.0, 4.0):
                            r_p = torch.where(
                                is_end1,
                                r_primal.new_full(
                                    r.shape, 1.0 - mult * step1, dtype=acc_dtype
                                ),
                                r_primal.new_full(
                                    r.shape, mult * step0, dtype=acc_dtype
                                ),
                            )
                            a_i, sg_i, da_i, dsg_i, _ = _eval_new_scheduler(
                                self.new_scheduler, r_p, new_kind
                            )
                            _, s_i, dt_i, dl_i = _generic_coeffs(
                                a_i.detach(),
                                sg_i.detach(),
                                da_i.detach(),
                                dsg_i.detach(),
                            )
                            cs_s.append(s_i.detach())
                            cs_dt.append(dt_i.detach())
                            cs_dl.append(dl_i.detach())
                        s_l, s_ok = _endpoint_limit_3(cs_s[0], cs_s[1], cs_s[2])
                        dt_l, dt_ok = _endpoint_limit_3(cs_dt[0], cs_dt[1], cs_dt[2])
                        dl_l, dl_ok = _endpoint_limit_3(cs_dl[0], cs_dl[1], cs_dl[2])
                        return s_l, dt_l, dl_l, s_ok, dt_ok, dl_ok

                    s_lf, dt_lf, dl_lf, s_fin, dt_fin, dl_fin = _probe_triple(
                        h_fine0, h_fine1
                    )
                    s_lw, dt_lw, dl_lw, _, _, _ = _probe_triple(h_wide, h_wide)
                    s_lim = torch.where(s_fin, s_lf, s_lw).detach()
                    dt_lim = torch.where(dt_fin, dt_lf, dt_lw).detach()
                    dl_lim = torch.where(dl_fin, dl_lf, dl_lw).detach()

                    s_r = torch.where(is_end & torch.isnan(s_r), s_lim, s_r)
                    dt_r = torch.where(is_end & torch.isnan(dt_r), dt_lim, dt_r)
                    d_log_s_r = torch.where(
                        is_end & torch.isnan(d_log_s_r), dl_lim, d_log_s_r
                    )

        if lvp_sing is not None:
            # LinearVP has singular d_sigma_r = -copysign(inf, r) at r = +-1;
            # restore exact singular d_log_s_r and dt_r detached after finite
            # intermediate algebra so unselected rows do not leak 0 * inf = NaN.
            sing_dlog = torch.copysign(
                torch.full_like(d_log_s_r, float("inf")), -r.detach()
            )
            sing_dt = torch.copysign(torch.full_like(dt_r, float("inf")), r.detach())
            if orig_kind == "cosine":
                # Cosine and LinearVP are both unit-norm (alpha^2 + sigma^2 = 1),
                # so s_r == 1 and d_log_s_r == 0 identically at r = +-1.
                d_log_s_r = torch.where(
                    lvp_sing, torch.zeros_like(d_log_s_r), d_log_s_r
                )
            else:
                d_log_s_r = torch.where(lvp_sing, sing_dlog, d_log_s_r)
            dt_r = torch.where(lvp_sing, sing_dt, dt_r)

        s_r = unsqueeze_to_match(s_r, x)
        d_log_s_r = unsqueeze_to_match(d_log_s_r, x)
        dt_r = unsqueeze_to_match(dt_r, x)

        r_out_dtype = r_dtype if r_dtype.is_floating_point else acc_dtype
        t_model_raw = t_acc.to(dtype=r_dtype) if r_dtype.is_floating_point else t_acc
        comb_dtype = _promote_float_dtypes(x.dtype, acc_dtype)
        x_in_dtype = (
            x.dtype
            if (x.dtype.is_floating_point or x.dtype.is_complex)
            else r_out_dtype
        )

        # Identify rows with nonfinite schedule coefficients before computing x_in
        # or calling self.model so singular derivatives (e.g. LinearVP at r = 1.0
        # or out-of-domain VP at r = 0.0) cannot poison unselected rows, broadcast
        # inputs x, or shared model weights with 0 * inf / 0 * NaN.
        invalid_t = ~torch.isfinite(t_model_raw)
        invalid_t_x = unsqueeze_to_match(invalid_t, x)
        nonfin = (
            (~torch.isfinite(dt_r))
            | (~torch.isfinite(d_log_s_r))
            | (~torch.isfinite(s_r))
            | invalid_t_x
        )
        safe_s = torch.where(nonfin, torch.ones_like(s_r), s_r)
        x_in = (x.to(dtype=comb_dtype) / safe_s).to(dtype=x_in_dtype)
        t_model = torch.where(invalid_t, torch.zeros_like(t_model_raw), t_model_raw)
        u_t = self.model(x=x_in, t=t_model, **extras)
        # A 0-d t (solver steps) keeps the velocity in the model's dtype (matching
        # PyTorch scalar-tensor type promotion) so solvers do not widen half-precision
        # model inputs; a batched t promotes with t.dtype as before.
        base_dtype = (
            _promote_float_dtypes(x_in_dtype, r_out_dtype)
            if r_orig.ndim > 0
            else x_in_dtype
        )
        out_dtype = _promote_float_dtypes(base_dtype, u_t.dtype)
        u_comb_dtype = _promote_float_dtypes(comb_dtype, u_t.dtype)
        dt_u = dt_r.to(dtype=u_comb_dtype)
        dlog_u = d_log_s_r.to(dtype=u_comb_dtype)
        s_u = s_r.to(dtype=u_comb_dtype)
        x_u = x.to(dtype=u_comb_dtype)
        u_u = u_t.to(dtype=u_comb_dtype)
        # Mask the (B, 1, ...) factors before multiplying so backward never
        # forms 0 * inf on a masked row while keeping x-sized ops minimal and
        # preserving genuine x / s_r overflows (e.g. fp16 x = 60000).
        safe_dlog_u = torch.where(nonfin, torch.zeros_like(dlog_u), dlog_u)
        safe_dt_u = torch.where(nonfin, torch.zeros_like(dt_u), dt_u)
        u_r = safe_dlog_u * x_u + safe_dt_u * safe_s.to(dtype=u_comb_dtype) * u_u
        raw_nonfin = (
            dlog_u.detach() * x_u.detach() + (dt_u * s_u).detach() * u_u.detach()
        )
        if lvp_sing is not None and orig_kind in ("condot", "poly"):
            # As r -> 1- on LinearVP or VP(b > 0), d_log_s_r ~ d_sigma_r (-inf)
            # and s_r * dt_r ~ -d_sigma_r / n (+inf / n), so the combined limit
            # factors as d_sigma_r * (x - u / n) instead of (-inf) + (+inf) = NaN.
            n_sing = (
                1.0
                if orig_kind == "condot"
                else float(cast(PolynomialConvexScheduler, self.original_scheduler).n)
            )
            at_r_one = unsqueeze_to_match(lvp_sing & (r == 1.0), x)
            factored_r1 = dlog_u.detach() * (x_u.detach() - u_u.detach() / n_sing)
            raw_nonfin = torch.where(at_r_one, factored_r1, raw_nonfin)
        nonfin_val = torch.where(
            invalid_t_x,
            torch.full_like(dt_u, float("nan")),
            raw_nonfin,
        )
        u_r = torch.where(nonfin, nonfin_val, u_r).to(dtype=out_dtype)
        return u_r
