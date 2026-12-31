# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import inspect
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


# Module-level float64 max: an inline ``sys.float_info.max`` does not trace
# under Dynamo on PyTorch 2.1.2 and 2.5.1.
_FLOAT_MAX: float = sys.float_info.max


def _is_finite_real(val: Any) -> bool:
    """Return True if real scalar ``val`` is finite (``math.isfinite`` that also handles SymFloat)."""
    # Branch instead of returning ``bool(...)``: Dynamo on PyTorch 2.6-2.7 cannot
    # trace the ``bool`` builtin on a SymBool, but guards a conditional jump on it.
    if val == val:
        mag = abs(val)
        # SymPy assumes ShapeEnv SymFloat symbols are real (so finite) and folds
        # ``mag < inf`` to True with no guard; ``mag <= _FLOAT_MAX`` adds the
        # guard. Only Python floats and SymFloats take this comparison (Dynamo
        # reports a traced SymFloat as ``float``): for NumPy float16/float32
        # scalars (NEP 50) and narrow 0-D tensors it would cast ``_FLOAT_MAX``
        # to the narrow dtype, which overflows.
        if mag < float("inf") and (
            not isinstance(val, (float, torch.SymFloat)) or mag <= _FLOAT_MAX
        ):
            return True
    return False


def _safe_div(num: Tensor, denom: Tensor) -> Tensor:
    """Compute ``num / denom`` with bitwise-exact values and isolated AD on singular elements.

    Rewrites ``num / denom`` as ``(num / d_det) / (denom / d_det)`` on finite
    quotients so ``div_backward`` divides by ``(denom / d_det)^2 == 1`` rather
    than squaring tiny denominators (e.g. ``float32 1e-25`` or ``float64 1e-200``),
    preventing ``0 * inf = NaN`` cross-row leakage while preserving exact selected
    gradients. Subnormal denominators where ``1 / denom`` itself overflows are
    also isolated so second-order backward cannot leak ``inf * 0 = NaN``.
    """
    num_d = num.detach()
    denom_d = denom.detach()
    q_d = num_d / denom_d
    bad = (
        (~torch.isfinite(q_d))
        | (~torch.isfinite(denom_d))
        | (denom_d == 0)
        | (~torch.isfinite(1.0 / denom_d))
    )
    safe_num = torch.where(bad, torch.zeros_like(num), num)
    safe_denom = torch.where(bad, torch.ones_like(denom), denom)
    sd_det = safe_denom.detach()
    live = (safe_num / sd_det) / (safe_denom / sd_det)
    return torch.where(bad, q_d, live)


def _safe_hypot(a: Tensor, b: Tensor) -> Tensor:
    """Compute ``torch.hypot(a, b)`` with bitwise-exact values and isolated AD at zero/non-finite/subnormal inputs."""
    a_d = a.detach()
    b_d = b.detach()
    h_d = torch.hypot(a_d, b_d)
    bad = (
        (h_d == 0)
        | (~torch.isfinite(1.0 / h_d))
        | (~torch.isfinite(a_d))
        | (~torch.isfinite(b_d))
        | (~torch.isfinite(h_d))
    )
    safe_a = torch.where(bad, torch.ones_like(a), a)
    safe_b = torch.where(bad, torch.zeros_like(b), b)
    return torch.where(bad, h_d, torch.hypot(safe_a, safe_b))


def _safe_mul(a: Tensor, b: Tensor) -> Tensor:
    """Compute ``a * b`` with bitwise-exact values and isolated AD on non-finite factors."""
    a_d = a.detach()
    b_d = b.detach()
    p_d = a_d * b_d
    bad = (~torch.isfinite(a_d)) | (~torch.isfinite(b_d)) | (~torch.isfinite(p_d))
    safe_a = torch.where(bad, torch.zeros_like(a), a)
    safe_b = torch.where(bad, torch.zeros_like(b), b)
    return torch.where(bad, p_d, safe_a * safe_b)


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


def _scheduler_summary(scheduler: object) -> str:
    """Return the type name of ``scheduler`` without running its code.

    Exact built-in schedulers also show their scalar settings, read with
    ``inspect.getattr_static`` (``n`` for ``PolynomialConvexScheduler``, the betas for
    ``VPScheduler``). Other schedulers show only their type name, so no user
    ``__repr__``, ``__getattr__`` or property is called.
    """
    sched_type = type(scheduler)
    name = sched_type.__name__
    if (
        sched_type is CondOTScheduler
        or sched_type is CosineScheduler
        or sched_type is LinearVPScheduler
    ):
        return f"{name}()"
    if sched_type is PolynomialConvexScheduler:
        keys: tuple[str, ...] = ("n",)
    elif sched_type is VPScheduler:
        keys = ("beta_min", "beta_max")
    else:
        return name
    values = []
    for key in keys:
        val = inspect.getattr_static(scheduler, key, None)
        if type(val) is not float and type(val) is not int:
            return name
        values.append(f"{key}={val!r}")
    return f"{name}({', '.join(values)})"


class ScheduleTransformedModel(ModelWrapper):
    """
    Change of scheduler for a velocity model.

    This class wraps a given velocity model and transforms its scheduling
    to a new scheduler function. It modifies the time
    dynamics of the model according to the new scheduler while maintaining
    the original model's behavior.

    Example:

    .. code-block:: python

        from typing import Any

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

            def forward(self, x: torch.Tensor, t: torch.Tensor, **extras: Any) -> torch.Tensor:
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
        schedule. At an exact endpoint where both schedulers have zero slope, the
        time change can be an indeterminate ``0 / 0``, and the output is then ``NaN``
        (for example ``PolynomialConvexScheduler(2.0)`` to a custom scheduler with
        ``alpha_t = t**2`` at ``r = 0``). Start the solver at a small ``t > 0``, or
        stop it just before such a final endpoint. Transform-owned singular
        divisions and products for custom schedulers are isolated elementwise
        without extra scheduler calls, so custom schedulers whose own forward
        and inverse derivatives are finite do not leak ``NaN`` across batch rows
        into shared times or trainable parameters (preserving ``NaN`` values on
        indeterminate ``0 / 0`` rows). When ``new_scheduler`` is
        :class:`LinearVPScheduler`, non-identity transforms return ``NaN`` at
        its left domain boundary ``r = -1`` by policy: the formula is singular
        there, and the one-sided limit depends on the model (it can diverge or
        stay finite), so it is not estimated. Negative ``r`` is an extrapolation
        outside ``[0, 1]``: :class:`CondOTScheduler` and :class:`CosineScheduler`
        originals then call the model at ``t < 0`` or ``t > 1``;
        :class:`VPScheduler` originals have no real ``t_r`` for ``r <= 0`` and
        return ``NaN``; and :class:`PolynomialConvexScheduler` originals with
        ``n != 1`` return ``NaN`` for ``r`` in ``(-1/sqrt(2), 0)``, where
        ``kappa < 0`` is outside the supported inverse branch (the inverse
        ``kappa^(1/n)`` is not extended to negative ``kappa``, even where a real
        root exists, as for odd integer ``n``). Rows with a non-finite time change
        ``t_r`` and the ``r = -1`` rows return ``NaN`` and call the wrapped model
        at ``t = 0.5``; the ``r = -1`` rows and the :class:`VPScheduler` and
        :class:`PolynomialConvexScheduler` rows above add nothing to the
        gradients of other rows.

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

    def extra_repr(self) -> str:
        """Return the scheduler types for ``repr(self)``.

        Schedulers are summarized without calling their ``__repr__``, ``__getattr__``
        or properties (see ``_scheduler_summary``), so ``repr`` never raises and never
        recurses through a scheduler that refers back to this model.
        ``nn.Module`` schedulers are shown as child modules instead.
        """
        parts = []
        for name in ("original_scheduler", "new_scheduler"):
            sched = self.__dict__.get(name)
            if sched is None or issubclass(type(sched), torch.nn.Module):
                continue
            parts.append(f"{name}={_scheduler_summary(sched)}")
        return ", ".join(parts)

    def _forward_identity(
        self,
        x: Tensor,
        r_orig: Tensor,
        r_dtype: torch.dtype,
        acc_dtype: torch.dtype,
        extras: dict[str, Any],
    ) -> Tensor:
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

    def _compute_vp_to_vp_coeffs(
        self, r_orig: Tensor, acc_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Both schedules are unit-norm VP, so matching SNR is equivalent to
        # matching integrated rates T_orig(t) = T_new(r) with s_r == 1 and
        # d_log_s_r == 0 identically. Normalize by s_o = max(b_o, B_o) and
        # s_n = max(b_n, B_n) so extreme scales (1e-200 to 1e+155) never
        # overflow/underflow b_o^2, and anchor declining discriminants at
        # r = 0 using exact Fraction arithmetic to avoid cancellation.
        orig_vp = cast(VPScheduler, self.original_scheduler)
        new_vp = cast(VPScheduler, self.new_scheduler)
        vp_acc_dtype = torch.float32 if r_orig.device.type == "mps" else torch.float64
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
                    T_over_bo = 0.5 * (bn_over_bo * safe_omr + safe_omr * dT_over_bo)
                    # Note: on ~is_big, 2*(B_o - b_o)*T_new <= 1e20 * b_o^2, so
                    # ((B_o - b_o) * T_over_bo) / b_o <= 0.5e20 (never overflows!).
                    inner = 1.0 + 2.0 * (((B_o - b_o) * T_over_bo) / b_o)
                    disc_nonpos = (~is_big) & (inner <= 0)
                    disc_neg = (~is_big) & (inner < 0)
                    safe_inner = torch.where(disc_nonpos, torch.ones_like(inner), inner)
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
        return t_acc, s_r, dt_r, d_log_s_r

    def _compute_vp_orig_coeffs(
        self, r: Tensor, r_orig: Tensor, new_kind: str, acc_dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # For VP, alpha_t = exp(-T/2) and sigma_t = sqrt(1 - exp(-T)) satisfy
        # alpha_t^2 + sigma_t^2 = 1. Evaluate the scalar time transform in
        # float64 (where supported) so decreasing-rate discriminants
        # b^2 + 2*(B - b)*T do not suffer float32 cancellation inside (0, 1).
        orig_vp = cast(VPScheduler, self.original_scheduler)
        vp_acc_dtype = torch.float32 if r_orig.device.type == "mps" else torch.float64
        lvp_sing_vp: Optional[Tensor] = None
        if new_kind in ("condot", "poly", "cosine", "linear_vp"):
            r_vp = r_orig.to(dtype=vp_acc_dtype)
            alpha_r, sigma_r, d_alpha_r, d_sigma_r, lvp_sing_vp = _eval_new_scheduler(
                self.new_scheduler, r_vp, new_kind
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
        elif not new_kind:
            s_vp = _safe_hypot(alpha_r, sigma_r)
            s_vp_sq = _safe_mul(s_vp, s_vp)
            d_log_s_vp = _safe_div(
                _safe_mul(alpha_r, d_alpha_r) + _safe_mul(sigma_r, d_sigma_r),
                s_vp_sq,
            )
        else:
            s_vp = torch.hypot(alpha_r, sigma_r)
            s_vp_sq = s_vp * s_vp
            d_log_s_vp = (alpha_r * d_alpha_r + sigma_r * d_sigma_r) / s_vp_sq
        near_one = (
            (alpha_r > 0) & (alpha_r >= sigma_r.abs())
            if not new_kind
            else (alpha_r >= sigma_r)
        )
        nonpos_a0 = (~near_one) & (alpha_r <= 0)
        if not new_kind:
            invalid_vp = (
                nonpos_a0
                | (s_vp.detach() == 0)
                | (~torch.isfinite(s_vp.detach()))
                | (~torch.isfinite(alpha_r.detach()))
                | (~torch.isfinite(sigma_r.detach()))
            )
            near_one = near_one & (~invalid_vp)
        else:
            invalid_vp = nonpos_a0
        safe_a1 = torch.where(near_one, alpha_r, torch.ones_like(alpha_r))
        if new_kind == "linear_vp" and not (b == 0 and B > 0):
            # For LinearVP on near_one, T(t_r) = -2 * log(r) avoids
            # LinearVP's singular d(sigma_r)/dr at r = 1; r <= 0 is outside
            # the finite VP inverse domain and masked to NaN without leaking
            # into unselected batch rows.
            z = torch.zeros_like(alpha_r)
            z2 = z
            T_near1 = -2.0 * torch.log(safe_a1)
        else:
            z = torch.where(
                near_one,
                _safe_div(sigma_r, safe_a1) if not new_kind else sigma_r / safe_a1,
                torch.zeros_like(alpha_r),
            )
            z2 = z * z
            T_near1 = torch.log1p(z2)
        safe_a0 = torch.where(near_one | invalid_vp, torch.ones_like(alpha_r), alpha_r)
        safe_s_log = (
            torch.where(invalid_vp, torch.ones_like(s_vp), s_vp)
            if not new_kind
            else s_vp
        )
        T_near0 = 2.0 * (torch.log(safe_s_log) - torch.log(safe_a0))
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
            if not new_kind:
                wronsk_r = _safe_mul(sigma_r, d_alpha_r) - _safe_mul(alpha_r, d_sigma_r)
                dt_near1 = _safe_div(
                    sqrt_2_over_B * wronsk_r, _safe_mul(s_vp_sq, sqrt_g)
                )
                safe_T0 = torch.where(near_one | invalid_vp, torch.ones_like(T), T)
                q_near0 = torch.sqrt(2.0 * safe_T0 / B)
                dt_near0 = _safe_div(
                    _safe_mul(2.0 * sigma_r, wronsk_r),
                    _safe_mul(_safe_mul(safe_a0, s_vp_sq), B * q_near0),
                )
            else:
                dt_near1 = (
                    sqrt_2_over_B
                    * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                    / (s_vp_sq * sqrt_g)
                )
                safe_T0 = torch.where(near_one | invalid_vp, torch.ones_like(T), T)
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
            safe_a = torch.where(
                invalid_vp | (alpha_r == 0), torch.ones_like(alpha_r), alpha_r
            )
            safe_sd = torch.where(
                invalid_vp, torch.ones_like(sqrt_disc_unscaled), sqrt_disc_unscaled
            )
            if unit_norm_new:
                dt_fin = (2.0 * d_alpha_r) / (safe_a * safe_sd)
            elif not new_kind:
                wronsk_r = _safe_mul(sigma_r, d_alpha_r) - _safe_mul(alpha_r, d_sigma_r)
                dt_fin = _safe_div(
                    _safe_mul(2.0 * sigma_r, wronsk_r),
                    _safe_mul(_safe_mul(safe_a, s_vp_sq), safe_sd),
                )
            else:
                dt_fin = (
                    2.0
                    * sigma_r
                    * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                    / (safe_a * s_vp_sq * safe_sd)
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
        q_vp = torch.where(invalid_vp, nan_vp, q_vp)
        dt_vp = torch.where(invalid_vp, nan_vp, dt_vp)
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
        return t_acc, s_r, dt_r, d_log_s_r

    def _compute_linear_vp_orig_coeffs(
        self,
        r: Tensor,
        new_kind: str,
        alpha_r: Tensor,
        sigma_r: Tensor,
        d_alpha_r: Tensor,
        d_sigma_r: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
        elif not new_kind:
            s_r = _safe_hypot(alpha_r, sigma_r)
            s_r_sq = _safe_mul(s_r, s_r)
            t_acc = _safe_div(alpha_r, s_r)
            wronsk_r = _safe_mul(sigma_r, d_alpha_r) - _safe_mul(alpha_r, d_sigma_r)
            dt_r = _safe_div(_safe_mul(sigma_r, wronsk_r), _safe_mul(s_r_sq, s_r))
            d_log_s_r = _safe_div(
                _safe_mul(alpha_r, d_alpha_r) + _safe_mul(sigma_r, d_sigma_r),
                s_r_sq,
            )
        else:
            s_r = torch.hypot(alpha_r, sigma_r)
            s_r_sq = s_r * s_r
            t_acc = alpha_r / s_r
            dt_r = (
                sigma_r * (sigma_r * d_alpha_r - alpha_r * d_sigma_r) / (s_r_sq * s_r)
            )
            d_log_s_r = (alpha_r * d_alpha_r + sigma_r * d_sigma_r) / s_r_sq
        return t_acc, s_r, dt_r, d_log_s_r

    def _compute_poly_orig_coeffs(
        self,
        r: Tensor,
        r_orig: Tensor,
        acc_dtype: torch.dtype,
        new_kind: str,
        alpha_r: Tensor,
        sigma_r: Tensor,
        d_alpha_r: Tensor,
        d_sigma_r: Tensor,
        lvp_sing: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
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
                else float(cast(PolynomialConvexScheduler, self.new_scheduler).n)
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
            inv_n = 1.0 / n_orig
            k_neg: Optional[Tensor] = None
            if inv_n != 1.0:
                # kappa < 0 (for example LinearVP r in (-1/sqrt(2), 0)) is outside
                # the supported inverse branch t_r in [0, 1] (a real root exists
                # only for odd integer n, and it is not used). Give those rows a
                # finite placeholder (kappa = 1/2) and return NaN below, so pow's
                # backward cannot send 0 * NaN into other rows.
                k_neg = (a_p.detach() / (a_p.detach() + sg_p.detach())) < 0
                half_p = torch.full_like(a_p, 0.5)
                a_p = torch.where(k_neg, half_p, a_p)
                sg_p = torch.where(k_neg, half_p, sg_p)
                da_p = torch.where(k_neg, torch.zeros_like(da_p), da_p)
                dsg_p = torch.where(k_neg, torch.zeros_like(dsg_p), dsg_p)
            s_p = a_p + sg_p
            if not new_kind:
                d_log_s_p = _safe_div(da_p + dsg_p, s_p)
                kappa_p = _safe_div(a_p, s_p)
                d_kappa_p = _safe_div(
                    _safe_mul(sg_p, da_p) - _safe_mul(a_p, dsg_p),
                    _safe_mul(s_p, s_p),
                )
            else:
                d_log_s_p = (da_p + dsg_p) / s_p
                kappa_p = a_p / s_p
                d_kappa_p = (sg_p * da_p - a_p * dsg_p) / (s_p * s_p)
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
                beta_p = new_vp.beta_min * r_p_vp + new_vp.beta_max * one_minus_r_p
                T_p = 0.5 * one_minus_r_p * (new_vp.beta_min + beta_p)
                large_T = T_p > 30.0
                safe_large_T = torch.where(large_T, T_p, torch.full_like(T_p, 30.0))
                var_large = -torch.expm1(-safe_large_T)
                log_ratio = 0.5 * (safe_large_T + torch.log(var_large))
                log_kappa = -(log_ratio + torch.log1p(torch.exp(-log_ratio)))
                t_large = torch.exp(log_kappa * inv_n)
                d_log_kappa = torch.sigmoid(log_ratio) * (0.5 * beta_p / var_large)
                dt_large = inv_n * t_large * d_log_kappa
            if inv_n == 1.0:
                t_p = kappa_p
                dt_p = d_kappa_p
            else:
                dt_exp = inv_n - 1.0
                if 0.0 < inv_n < 1.0:
                    k_zero = kappa_p == 0
                    k_mask = k_zero | large_T if large_T is not None else k_zero
                    safe_k = torch.where(k_mask, torch.ones_like(kappa_p), kappa_p)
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
                        k_main = torch.where(use_alt, torch.ones_like(safe_k), safe_k)
                        dt_main = (
                            _safe_mul(inv_n * t_p, _safe_div(d_kappa_p, k_main))
                            if not new_kind
                            else inv_n * t_p * (d_kappa_p / k_main)
                        )
                        k_alt = torch.where(use_alt, safe_k, torch.ones_like(safe_k))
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
                            _safe_mul(
                                inv_n * torch.pow(k_alt_live, dt_exp), dk_alt_live
                            )
                            if not new_kind
                            else inv_n * torch.pow(k_alt_live, dt_exp) * dk_alt_live
                        )
                        dt_alt_det = (
                            inv_n
                            * torch.pow(k_alt.detach(), dt_exp)
                            * d_kappa_p.detach()
                        )
                        dt_alt = torch.where(alt_grad_ok, dt_alt_live, dt_alt_det)
                        dt_k = torch.where(use_alt, dt_alt, dt_main)
                        r_grad_bad = use_alt & (~alt_grad_ok)
                        s_p = torch.where(r_grad_bad, s_p.detach(), s_p)
                        d_log_s_p = torch.where(
                            r_grad_bad, d_log_s_p.detach(), d_log_s_p
                        )
                        t_p = torch.where(r_grad_bad, t_p.detach(), t_p)
                    dt_p = torch.where(
                        k_mask,
                        torch.where(
                            d_kappa_p == 0,
                            # 0 * inf: limit depends on the unknown order
                            # of kappa at r = 0.
                            torch.full_like(kappa_p, float("nan")),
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
                    safe_k = torch.where(k_mask, torch.ones_like(kappa_p), kappa_p)
                    t_p = torch.pow(kappa_p, inv_n)
                    if not new_kind:
                        dt_p = torch.where(
                            k_mask,
                            torch.zeros_like(kappa_p),
                            _safe_mul(inv_n * torch.pow(safe_k, dt_exp), d_kappa_p),
                        )
                    else:
                        dt_p = torch.where(
                            k_mask,
                            torch.zeros_like(kappa_p),
                            inv_n * torch.pow(safe_k, dt_exp) * d_kappa_p,
                        )
                else:
                    t_p = torch.pow(kappa_p, inv_n)
                    dt_p = (
                        _safe_mul(inv_n * torch.pow(kappa_p, dt_exp), d_kappa_p)
                        if not new_kind
                        else inv_n * torch.pow(kappa_p, dt_exp) * d_kappa_p
                    )
            if large_T is not None and t_large is not None and dt_large is not None:
                t_p = torch.where(large_T, t_large, t_p)
                dt_p = torch.where(large_T, dt_large, dt_p)
            if k_neg is not None:
                nan_p = torch.full_like(t_p, float("nan"))
                t_p = torch.where(k_neg, nan_p, t_p)
                dt_p = torch.where(k_neg, nan_p, dt_p)
            t_acc = t_p.to(dtype=acc_dtype)
            s_r = s_p.to(dtype=acc_dtype)
            dt_r = dt_p.to(dtype=acc_dtype)
            d_log_s_r = d_log_s_p.to(dtype=acc_dtype)
        return t_acc, s_r, dt_r, d_log_s_r, lvp_sing

    def _compute_general_coeffs(
        self,
        orig_kind: str,
        alpha_r: Tensor,
        sigma_r: Tensor,
        d_alpha_r: Tensor,
        d_sigma_r: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        has_custom = (not orig_kind) or (not self._new_kind)
        if (
            isinstance(self.original_scheduler, ConvexScheduler)
            and self._uses_default_convex_snr_inverse
        ):
            # Only built-in CondOTScheduler guarantees non-finite output when
            # alpha_r + sigma_r == 0 (kappa_inverse is the identity); custom
            # kappa_inverse (e.g. tanh) can map +-inf to a finite t, so keeping
            # raw division for custom originals avoids wrong finite derivatives.
            kappa_in = (
                _safe_div(alpha_r, alpha_r + sigma_r)
                if orig_kind == "condot" and not self._new_kind
                else alpha_r / (alpha_r + sigma_r)
            )
            t_acc = self.original_scheduler.kappa_inverse(kappa=kappa_in)
        elif orig_kind == "cosine":
            if has_custom:
                a_d = alpha_r.detach()
                s_d = sigma_r.detach()
                scale_at = torch.maximum(a_d.abs(), s_d.abs())
                bad_at = (
                    (scale_at == 0)
                    | (~torch.isfinite(1.0 / scale_at))
                    | (~torch.isfinite(a_d))
                    | (~torch.isfinite(s_d))
                )
                safe_sc = torch.where(bad_at, torch.ones_like(scale_at), scale_at)
                safe_a_at = (
                    torch.where(bad_at, torch.zeros_like(alpha_r), alpha_r) / safe_sc
                )
                safe_s_at = (
                    torch.where(bad_at, torch.ones_like(sigma_r), sigma_r) / safe_sc
                )
                raw_at = torch.atan2(a_d, s_d)
                t_acc = (2.0 / torch.pi) * torch.where(
                    bad_at, raw_at, torch.atan2(safe_a_at, safe_s_at)
                )
            else:
                t_acc = (2.0 / torch.pi) * torch.atan2(alpha_r, sigma_r)
        else:
            t_acc = self.original_scheduler.snr_inverse(alpha_r / sigma_r)

        t_scheduler_output = self.original_scheduler(t=t_acc)

        alpha_t = t_scheduler_output.alpha_t
        sigma_t = t_scheduler_output.sigma_t
        d_alpha_t = t_scheduler_output.d_alpha_t
        d_sigma_t = t_scheduler_output.d_sigma_t

        # Use the equivalent alpha-ratio form when |alpha_r| > |sigma_r| so both
        # r -> 1 and negative-alpha r -> -1 (for example LinearVPScheduler on
        # (-1, 0), where sigma_r -> 0 and sigma_t -> 0) stay accurate without
        # 0 / 0 cancellation or NaN cross-row gradients.
        use_alpha = alpha_r.abs() > sigma_r.abs()
        safe_sigma_r = torch.where(use_alpha, torch.ones_like(sigma_r), sigma_r)
        safe_sigma_t = torch.where(use_alpha, torch.ones_like(sigma_t), sigma_t)
        safe_alpha_r = torch.where(use_alpha, alpha_r, torch.ones_like(alpha_r))
        safe_alpha_t = torch.where(use_alpha, alpha_t, torch.ones_like(alpha_t))

        if has_custom:
            # Isolate singular transform-owned divisions and products
            # elementwise without re-calling custom schedulers or reducing
            # shapes, so custom-domain checks, autograd.grad schedulers, and
            # shape-expanding schedulers keep exact values and valid-row grads.
            s_r = torch.where(
                use_alpha,
                _safe_div(alpha_r, safe_alpha_t),
                _safe_div(sigma_r, safe_sigma_t),
            )
            dt_num = _safe_mul(sigma_r, d_alpha_r) - _safe_mul(alpha_r, d_sigma_r)
            dt_den = _safe_mul(
                _safe_mul(s_r, s_r),
                _safe_mul(sigma_t, d_alpha_t) - _safe_mul(alpha_t, d_sigma_t),
            )
            dt_r = _safe_div(dt_num, dt_den)
            d_log_s_r = torch.where(
                use_alpha,
                _safe_div(d_alpha_r, safe_alpha_r)
                - _safe_mul(_safe_div(d_alpha_t, safe_alpha_t), dt_r),
                _safe_div(d_sigma_r, safe_sigma_r)
                - _safe_mul(_safe_div(d_sigma_t, safe_sigma_t), dt_r),
            )
        else:
            s_r = torch.where(use_alpha, alpha_r / safe_alpha_t, sigma_r / safe_sigma_t)

            dt_r = (sigma_r * d_alpha_r - alpha_r * d_sigma_r) / (
                s_r * s_r * (sigma_t * d_alpha_t - alpha_t * d_sigma_t)
            )

            d_log_s_r = torch.where(
                use_alpha,
                d_alpha_r / safe_alpha_r - (d_alpha_t / safe_alpha_t) * dt_r,
                d_sigma_r / safe_sigma_r - (d_sigma_t / safe_sigma_t) * dt_r,
            )

        return t_acc, s_r, dt_r, d_log_s_r

    def _combine_velocity(
        self,
        x: Tensor,
        r: Tensor,
        r_orig: Tensor,
        r_dtype: torch.dtype,
        acc_dtype: torch.dtype,
        orig_kind: str,
        t_acc: Tensor,
        s_r: Tensor,
        dt_r: Tensor,
        d_log_s_r: Tensor,
        lvp_sing: Optional[Tensor],
        extras: dict[str, Any],
    ) -> Tensor:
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
        if lvp_sing is not None and self._new_kind == "linear_vp":
            # The LinearVP singular constants above apply at r = 1.0 (r -> 1-).
            # At r = -1.0 (the left end of LinearVPScheduler's domain [-1, 1]) they
            # do not apply, and the one-sided limit depends on the model (it can
            # diverge or stay finite), so these rows return NaN by policy.
            invalid_t = invalid_t | (lvp_sing & (r < 0))
        invalid_t_x = unsqueeze_to_match(invalid_t, x)
        nonfin = (
            (~torch.isfinite(dt_r))
            | (~torch.isfinite(d_log_s_r))
            | (~torch.isfinite(s_r))
            | invalid_t_x
        )
        safe_s = torch.where(nonfin, torch.ones_like(s_r), s_r)
        x_comb = x.to(dtype=comb_dtype)
        x_in = (
            _safe_div(x_comb, safe_s)
            if (not orig_kind or not self._new_kind)
            else x_comb / safe_s
        ).to(dtype=x_in_dtype)
        # The masked rows return NaN; call the model at an interior time there so
        # a model that is singular at t = 0 (e.g. (x - eps(x, t)) / t) cannot send
        # 0 * inf = NaN into shared inputs and weights in backward.
        t_model = torch.where(invalid_t, torch.full_like(t_model_raw, 0.5), t_model_raw)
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
        if not orig_kind or not self._new_kind:
            u_r = _safe_mul(safe_dlog_u, x_u) + _safe_mul(
                _safe_mul(safe_dt_u, safe_s.to(dtype=u_comb_dtype)), u_u
            )
        else:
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

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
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

        Args:
            x (Tensor): :math:`x_t`, the input tensor.
            t (Tensor): The time tensor (denoted as :math:`r` above).
            **extras (Any): Additional arguments for the model.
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
            return self._forward_identity(x, r_orig, r_dtype, acc_dtype, extras)
        if orig_kind == "vp" and new_kind == "vp":
            t_acc, s_r, dt_r, d_log_s_r = self._compute_vp_to_vp_coeffs(
                r_orig, acc_dtype
            )
        elif orig_kind == "vp":
            t_acc, s_r, dt_r, d_log_s_r = self._compute_vp_orig_coeffs(
                r, r_orig, new_kind, acc_dtype
            )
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
            if orig_kind == "linear_vp":
                t_acc, s_r, dt_r, d_log_s_r = self._compute_linear_vp_orig_coeffs(
                    r, new_kind, alpha_r, sigma_r, d_alpha_r, d_sigma_r
                )
            elif orig_kind == "poly":
                t_acc, s_r, dt_r, d_log_s_r, lvp_sing = self._compute_poly_orig_coeffs(
                    r,
                    r_orig,
                    acc_dtype,
                    new_kind,
                    alpha_r,
                    sigma_r,
                    d_alpha_r,
                    d_sigma_r,
                    lvp_sing,
                )
            else:
                if lvp_sing is not None and new_kind == "linear_vp":
                    # _combine_velocity returns NaN on LinearVP r = -1 rows. Give the
                    # original inverse and scheduler a finite interior input there
                    # (alpha_r = sigma_r = 1, so kappa = 1/2 and snr = 1): a custom
                    # inverse with an infinite derivative at kappa = 1 or snr = -inf
                    # would otherwise send 0 * inf = NaN into r.grad and shared inputs.
                    lvp_neg = lvp_sing & (r < 0)
                    one_r = torch.ones_like(alpha_r)
                    alpha_r = torch.where(lvp_neg, one_r, alpha_r)
                    sigma_r = torch.where(lvp_neg, one_r, sigma_r)
                    d_alpha_r = torch.where(
                        lvp_neg, torch.zeros_like(d_alpha_r), d_alpha_r
                    )
                    d_sigma_r = torch.where(
                        lvp_neg, torch.zeros_like(d_sigma_r), d_sigma_r
                    )
                t_acc, s_r, dt_r, d_log_s_r = self._compute_general_coeffs(
                    orig_kind, alpha_r, sigma_r, d_alpha_r, d_sigma_r
                )

        return self._combine_velocity(
            x=x,
            r=r,
            r_orig=r_orig,
            r_dtype=r_dtype,
            acc_dtype=acc_dtype,
            orig_kind=orig_kind,
            t_acc=t_acc,
            s_r=s_r,
            dt_r=dt_r,
            d_log_s_r=d_log_s_r,
            lvp_sing=lvp_sing,
            extras=extras,
        )
