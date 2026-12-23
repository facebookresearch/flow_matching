# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, Optional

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


def _is_identical_builtin_scheduler(orig: Scheduler, new: Scheduler) -> bool:
    orig_type = type(orig)
    if orig_type is not type(new):
        return False
    if orig_type in (CondOTScheduler, CosineScheduler, LinearVPScheduler):
        return True
    if orig_type is PolynomialConvexScheduler:
        orig_poly = cast(PolynomialConvexScheduler, orig)
        new_poly = cast(PolynomialConvexScheduler, new)
        return orig_poly.n == new_poly.n
    if orig_type is VPScheduler:
        orig_vp = cast(VPScheduler, orig)
        new_vp = cast(VPScheduler, new)
        return (
            orig_vp.beta_min == new_vp.beta_min and orig_vp.beta_max == new_vp.beta_max
        )
    return False


def _eval_new_scheduler(
    scheduler: Scheduler, r_val: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    if type(scheduler) is LinearVPScheduler and not r_val.dtype.is_complex:
        at_end = (r_val == 1.0) | (r_val == -1.0)
        safe_r = torch.where(at_end, torch.zeros_like(r_val), r_val)
        out = scheduler(t=safe_r)
        alpha_r = r_val
        sigma_r = torch.where(at_end, torch.zeros_like(out.sigma_t), out.sigma_t)
        return alpha_r, sigma_r, out.d_alpha_t, out.d_sigma_t, at_end
    if (
        type(scheduler) is VPScheduler
        and scheduler.beta_min > 0.0
        and not r_val.dtype.is_complex
    ):
        at_end = r_val == 1.0
        safe_r = torch.where(at_end, torch.zeros_like(r_val), r_val)
        out = scheduler(t=safe_r)
        alpha_r = torch.where(at_end, torch.ones_like(out.alpha_t), out.alpha_t)
        sigma_r = torch.where(at_end, torch.zeros_like(out.sigma_t), out.sigma_t)
        d_alpha_r = torch.where(
            at_end,
            torch.full_like(out.d_alpha_t, 0.5 * scheduler.beta_min),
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
        self.original_scheduler = original_scheduler
        self.new_scheduler = new_scheduler
        # Precompute once in __init__ so PyTorch 2.1-2.4 TorchDynamo does not
        # mis-evaluate class-attribute inspection inside forward().
        self._uses_default_convex_snr_inverse: bool = (
            isinstance(original_scheduler, ConvexScheduler)
            and "snr_inverse" not in original_scheduler.__dict__
            and type(original_scheduler).snr_inverse is ConvexScheduler.snr_inverse
        )
        # New schedulers inheriting the built-in CondOT/Polynomial __call__ have
        # a known power order at r = 0, so the exact r^(m/n) closed form applies.
        new_call = type(new_scheduler).__call__
        self._new_is_condot_call: bool = new_call is CondOTScheduler.__call__
        self._new_is_poly_call: bool = (
            isinstance(new_scheduler, PolynomialConvexScheduler)
            and new_call is PolynomialConvexScheduler.__call__
        )

        if not (
            hasattr(self.original_scheduler, "snr_inverse")
            and callable(self.original_scheduler.snr_inverse)
        ):
            raise AssertionError(
                "The original scheduler must have a callable 'snr_inverse' method."
            )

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
        ``torch.get_default_dtype()``)
        for compatibility with half-precision model weights; when a model's own
        internal gradient w.r.t. ``t`` exceeds ``float16`` range (for example,
        an unscaled sum over large spatial tensors), pass ``t`` in ``float32``.

        Args:
            x (Tensor): :math:`x_t`, the input tensor.
            t (Tensor): The time tensor (denoted as :math:`r` above).
            **extras: Additional arguments for the model.
        Returns:
            Tensor: The transformed velocity.
        """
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

        orig_type = type(self.original_scheduler)
        lvp_sing: Optional[Tensor] = None
        new_type = type(self.new_scheduler)
        is_identity = (
            self.original_scheduler is self.new_scheduler
            or _is_identical_builtin_scheduler(
                self.original_scheduler, self.new_scheduler
            )
        )
        if is_identity:
            r_out_dtype = r_dtype if r_dtype.is_floating_point else acc_dtype
            x_in_dtype = _promote_float_dtypes(x.dtype, r_out_dtype)
            t_model_raw = (
                r_orig if r_dtype.is_floating_point else r_orig.to(dtype=acc_dtype)
            )
            x_in = x.to(dtype=x_in_dtype)
            invalid_t = ~torch.isfinite(t_model_raw)
            t_model = torch.where(invalid_t, torch.zeros_like(t_model_raw), t_model_raw)
            u_t = self.model(x=x_in, t=t_model, **extras)
            out_dtype = _promote_float_dtypes(x_in_dtype, u_t.dtype)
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
        if orig_type is VPScheduler and new_type is VPScheduler:
            # Both schedules are unit-norm VP, so matching SNR is equivalent to
            # matching integrated rates T_orig(t) = T_new(r) with s_r == 1 and
            # d_log_s_r == 0 identically (avoiding float32 cancellation near r = 1
            # and preserving exact finite values and derivatives at r = 1).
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
            one_minus_r = 1.0 - r_vp
            T_new = b_n * one_minus_r + 0.5 * (B_n - b_n) * one_minus_r * one_minus_r
            dT_new = b_n + (B_n - b_n) * one_minus_r
            zero_r = 0.0 * r_vp
            if b_o == 0 and B_o > 0:
                if b_n == 0 and B_n > 0:
                    ratio_sqrt = (B_n / B_o) ** 0.5
                    q_vp = ratio_sqrt * one_minus_r
                    dt_vp = ratio_sqrt + zero_r
                else:
                    t_nonpos = T_new <= 0
                    t_neg = T_new < 0
                    safe_T_new = torch.where(t_nonpos, torch.ones_like(T_new), T_new)
                    q_pos = torch.sqrt(2.0 * safe_T_new / B_o)
                    q_vp = torch.where(
                        t_neg,
                        torch.full_like(T_new, float("nan")),
                        torch.where(t_nonpos, torch.zeros_like(T_new), q_pos),
                    )
                    dt_vp = torch.where(
                        t_neg,
                        torch.full_like(T_new, float("nan")),
                        torch.where(
                            t_nonpos,
                            torch.copysign(
                                torch.full_like(T_new, float("inf")), dT_new.detach()
                            ),
                            dT_new / (B_o * q_pos),
                        ),
                    )
            else:
                disc = b_o * b_o + 2.0 * (B_o - b_o) * T_new
                disc_nonpos = disc <= 0
                disc_neg = disc < 0
                safe_disc = torch.where(disc_nonpos, torch.ones_like(disc), disc)
                sqrt_disc_pos = torch.sqrt(safe_disc)
                denom_q = b_o + sqrt_disc_pos
                q_vp = torch.where(
                    disc_neg,
                    torch.full_like(disc, float("nan")),
                    torch.where(
                        disc_nonpos,
                        2.0 * T_new / b_o,
                        2.0 * T_new / denom_q,
                    ),
                )
                dt_vp = torch.where(
                    disc_neg,
                    torch.full_like(disc, float("nan")),
                    torch.where(
                        disc_nonpos,
                        torch.copysign(
                            torch.full_like(disc, float("inf")), dT_new.detach()
                        ),
                        dT_new / sqrt_disc_pos,
                    ),
                )
            t_acc = (1.0 - q_vp).to(dtype=acc_dtype)
            s_r = (1.0 + zero_r).to(dtype=acc_dtype)
            dt_r = dt_vp.to(dtype=acc_dtype)
            d_log_s_r = zero_r.to(dtype=acc_dtype)
        elif orig_type is VPScheduler:
            # For VP, alpha_t = exp(-T/2) and sigma_t = sqrt(1 - exp(-T)) satisfy
            # alpha_t^2 + sigma_t^2 = 1. Evaluate the scalar time transform in
            # float64 (where supported) so decreasing-rate discriminants
            # b^2 + 2*(B - b)*T do not suffer float32 cancellation inside (0, 1).
            orig_vp = cast(VPScheduler, self.original_scheduler)
            vp_acc_dtype = (
                torch.float32 if r_orig.device.type == "mps" else torch.float64
            )
            lvp_sing_vp: Optional[Tensor] = None
            if new_type in (
                CondOTScheduler,
                PolynomialConvexScheduler,
                CosineScheduler,
                LinearVPScheduler,
            ):
                r_vp = r_orig.to(dtype=vp_acc_dtype)
                alpha_r, sigma_r, d_alpha_r, d_sigma_r, lvp_sing_vp = (
                    _eval_new_scheduler(self.new_scheduler, r_vp)
                )
            else:
                r_vp_out = self.new_scheduler(t=r)
                alpha_r = r_vp_out.alpha_t.to(dtype=vp_acc_dtype)
                sigma_r = r_vp_out.sigma_t.to(dtype=vp_acc_dtype)
                d_alpha_r = r_vp_out.d_alpha_t.to(dtype=vp_acc_dtype)
                d_sigma_r = r_vp_out.d_sigma_t.to(dtype=vp_acc_dtype)
            b = orig_vp.beta_min
            B = orig_vp.beta_max
            unit_norm_new = new_type in (CosineScheduler, LinearVPScheduler)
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
            if new_type is LinearVPScheduler and not (b == 0 and B > 0):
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
                disc = b * b + 2.0 * (B - b) * T
                disc_nonpos = disc <= 0
                disc_neg = disc < 0
                safe_disc = torch.where(disc_nonpos, torch.ones_like(disc), disc)
                sqrt_disc_pos = torch.sqrt(safe_disc)
                q_fin = 2.0 * T / (b + sqrt_disc_pos)
                q_vp = torch.where(
                    disc_neg,
                    torch.full_like(disc, float("nan")),
                    torch.where(disc_nonpos, 2.0 * T / b, q_fin),
                )
                safe_a = torch.where(alpha_r == 0, torch.ones_like(alpha_r), alpha_r)
                if unit_norm_new:
                    dt_fin = 2.0 * d_alpha_r / (safe_a * sqrt_disc_pos)
                else:
                    dt_fin = (
                        2.0
                        * sigma_r
                        * (sigma_r * d_alpha_r - alpha_r * d_sigma_r)
                        / (safe_a * s_vp_sq * sqrt_disc_pos)
                    )
                dt_vp = torch.where(
                    disc_neg,
                    torch.full_like(disc, float("nan")),
                    torch.where(
                        disc_nonpos,
                        torch.full_like(disc, float("inf")),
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
        elif orig_type is LinearVPScheduler and new_type is VPScheduler:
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
                self.new_scheduler, r
            )

            # Restrict closed-form inverses to exact built-in scheduler types so
            # user subclasses overriding __call__/snr_inverse are never bypassed.
            if orig_type is LinearVPScheduler:
                # For LinearVP, alpha_t = t and sigma_t = sqrt(1 - t^2) satisfy
                # alpha_t^2 + sigma_t^2 = 1, so s_r, t, dt_r, and d_log_s_r follow
                # directly from (alpha_r, sigma_r) without calling LinearVP's
                # singular d_sigma_t = -t / sqrt(1 - t^2) near t = 1.
                if new_type in (CosineScheduler, VPScheduler):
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
            elif orig_type is PolynomialConvexScheduler:
                # Closed-form PolynomialConvexScheduler (kappa_t = t^n) avoids 0 / 0
                # and inf / inf removable singularities at r = 0.0 in dt_r. When the
                # derivative exponent lies in (0, 1), mask zero bases before pow so
                # unselected-row backward and zero-at-origin models do not leak NaN.
                orig_poly = cast(PolynomialConvexScheduler, self.original_scheduler)
                n_orig = float(orig_poly.n)
                if self._new_is_condot_call or self._new_is_poly_call:
                    m_new = (
                        1.0
                        if self._new_is_condot_call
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
                    if new_type in (CosineScheduler, LinearVPScheduler, VPScheduler):
                        r_p = r_orig.to(dtype=poly_acc_dtype)
                        a_p, sg_p, da_p, dsg_p, lvp_sing_p = _eval_new_scheduler(
                            self.new_scheduler, r_p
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
                    if inv_n == 1.0:
                        t_p = kappa_p
                        dt_p = d_kappa_p
                    else:
                        dt_exp = inv_n - 1.0
                        if 0.0 < inv_n < 1.0:
                            k_zero = kappa_p == 0
                            safe_k = torch.where(
                                k_zero, torch.ones_like(kappa_p), kappa_p
                            )
                            t_p = torch.where(
                                k_zero,
                                torch.zeros_like(kappa_p),
                                torch.pow(safe_k, inv_n),
                            )
                            dt_p = torch.where(
                                k_zero,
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
                                inv_n * t_p * (d_kappa_p / safe_k),
                            )
                        elif 0.0 < dt_exp < 1.0:
                            k_zero = kappa_p == 0
                            safe_k = torch.where(
                                k_zero, torch.ones_like(kappa_p), kappa_p
                            )
                            t_p = torch.pow(kappa_p, inv_n)
                            dt_p = torch.where(
                                k_zero,
                                torch.zeros_like(kappa_p),
                                inv_n * torch.pow(safe_k, dt_exp) * d_kappa_p,
                            )
                        else:
                            t_p = torch.pow(kappa_p, inv_n)
                            dt_p = inv_n * torch.pow(kappa_p, dt_exp) * d_kappa_p
                    t_acc = t_p.to(dtype=acc_dtype)
                    s_r = s_p.to(dtype=acc_dtype)
                    dt_r = dt_p.to(dtype=acc_dtype)
                    d_log_s_r = d_log_s_p.to(dtype=acc_dtype)
            else:
                if (
                    isinstance(self.original_scheduler, ConvexScheduler)
                    and self._uses_default_convex_snr_inverse
                ):
                    t_acc = self.original_scheduler.kappa_inverse(
                        kappa=alpha_r / (alpha_r + sigma_r)
                    )
                elif orig_type is CosineScheduler:
                    t_acc = (2.0 / torch.pi) * torch.atan2(alpha_r, sigma_r)
                else:
                    t_acc = self.original_scheduler.snr_inverse(alpha_r / sigma_r)

                t_scheduler_output = self.original_scheduler(t=t_acc)

                alpha_t = t_scheduler_output.alpha_t
                sigma_t = t_scheduler_output.sigma_t
                d_alpha_t = t_scheduler_output.d_alpha_t
                d_sigma_t = t_scheduler_output.d_sigma_t

                # Use the equivalent alpha-ratio form when alpha_r > sigma_r so r -> 1
                # (where sigma_r = sigma_t = 0) stays finite without 0 / 0 cancellation.
                use_alpha = alpha_r > sigma_r
                safe_sigma_r = torch.where(use_alpha, torch.ones_like(sigma_r), sigma_r)
                safe_sigma_t = torch.where(use_alpha, torch.ones_like(sigma_t), sigma_t)
                safe_alpha_r = torch.where(use_alpha, alpha_r, torch.ones_like(alpha_r))
                safe_alpha_t = torch.where(use_alpha, alpha_t, torch.ones_like(alpha_t))

                s_r = torch.where(
                    use_alpha, alpha_r / safe_alpha_t, sigma_r / safe_sigma_t
                )

                dt_r = (sigma_r * d_alpha_r - alpha_r * d_sigma_r) / (
                    s_r * s_r * (sigma_t * d_alpha_t - alpha_t * d_sigma_t)
                )

                d_log_s_r = torch.where(
                    use_alpha,
                    d_alpha_r / safe_alpha_r - (d_alpha_t / safe_alpha_t) * dt_r,
                    d_sigma_r / safe_sigma_r - (d_sigma_t / safe_sigma_t) * dt_r,
                )

        if lvp_sing is not None:
            # LinearVP has singular d_sigma_r = -copysign(inf, r) at r = +-1;
            # restore exact singular d_log_s_r and dt_r detached after finite
            # intermediate algebra so unselected rows do not leak 0 * inf = NaN.
            sing_dlog = torch.copysign(
                torch.full_like(d_log_s_r, float("inf")), -r.detach()
            )
            sing_dt = torch.copysign(torch.full_like(dt_r, float("inf")), r.detach())
            if orig_type is CosineScheduler:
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
        x_in_dtype = _promote_float_dtypes(x.dtype, r_out_dtype)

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
        out_dtype = _promote_float_dtypes(x_in_dtype, u_t.dtype)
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
        nonfin_val = torch.where(
            invalid_t_x,
            torch.full_like(dt_u, float("nan")),
            dlog_u.detach() * x_u.detach() + (dt_u * s_u).detach() * u_u.detach(),
        )
        u_r = torch.where(nonfin, nonfin_val, u_r).to(dtype=out_dtype)
        return u_r
