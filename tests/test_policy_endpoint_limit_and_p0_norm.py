# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.path.scheduler import (
    CondOTScheduler,
    PolynomialConvexScheduler,
    ScheduleTransformedModel,
)
from flow_matching.path.scheduler.scheduler import (
    ConvexScheduler,
    Scheduler,
    SchedulerOutput,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class _QuadCustom(ConvexScheduler):
    """alpha_t = t^2: matches PolynomialConvexScheduler(2), zero slope at t = 0."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t * t,
            sigma_t=1.0 - t * t,
            d_alpha_t=2.0 * t,
            d_sigma_t=-2.0 * t,
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(kappa)


class _CubicCustom(ConvexScheduler):
    """alpha_t = t^3: Poly(2) -> _CubicCustom has dt/dr = 1.5*sqrt(r) -> 0 while _CubicCustom -> CondOT diverges at r = 0."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t * t * t,
            sigma_t=1.0 - t * t * t,
            d_alpha_t=3.0 * t * t,
            d_sigma_t=-3.0 * t * t,
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return torch.pow(kappa, 1.0 / 3.0)


class _SmoothstepCustom(ConvexScheduler):
    """alpha_t = 3t^2 - 2t^3: zero slope at both t = 0 and t = 1."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        a = t * t * (3.0 - 2.0 * t)
        da = 6.0 * t * (1.0 - t)
        return SchedulerOutput(alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da)

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return 0.5 - torch.sin(torch.asin(1.0 - 2.0 * kappa) / 3.0)


class _SquaredNoiseCustom(Scheduler):
    """alpha_t = t, sigma_t = (1 - t)^2: zero noise slope at t = 1."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        q = 1.0 - t
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=q * q,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-2.0 * q,
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        inf = torch.isinf(snr)
        s = torch.where(inf, torch.ones_like(snr), snr)
        return torch.where(
            inf,
            torch.ones_like(snr),
            2.0 * s / ((2.0 * s + 1.0) + torch.sqrt(4.0 * s + 1.0)),
        )


class _CubicNoiseCustom(Scheduler):
    """alpha_t = t, sigma_t = (1 - t)^2 (1 + t): zero noise slope at t = 1."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        q = 1.0 - t
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=q * q * (1.0 + t),
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=q * q - 2.0 * q * (1.0 + t),
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("only used as a new scheduler")


class _NonlinearField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        tt = t.reshape(-1, 1) if t.ndim else t
        return 0.8 * x + 0.3 * tt + 0.1 * torch.sin(3.0 * x)


class _XPlusTField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return x + (t.reshape(-1, 1) if t.ndim else t)


class _OnesField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.ones_like(x)


class TestPolicyCustomEndpointLimitAndP0Norm(unittest.TestCase):
    def test_zero_slope_custom_schedulers_finite_endpoint_limits(self) -> None:
        """Custom schedulers with zero endpoint slope return finite limits, isolate AD, keep divergent limits non-finite, and compile cleanly."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.float64, torch.float32):
                with self.subTest(device=dev, dtype=dt):
                    if dt == torch.float32:
                        # Float32 time keeps NaN at zero-slope custom endpoints
                        # (float32 probes cannot tell a small hidden term from zero);
                        # all other times are unchanged and match float64.
                        r_sc = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=dt)
                        x_sc = torch.full((3, 1), 0.75, device=dev, dtype=dt)
                        for orig_sc, new_sc, end_row in (
                            (_QuadCustom(), _QuadCustom(), 0),
                            (PolynomialConvexScheduler(2.0), _QuadCustom(), 0),
                            (_QuadCustom(), PolynomialConvexScheduler(2.0), 0),
                            (_SquaredNoiseCustom(), _CubicNoiseCustom(), 2),
                        ):
                            st_sc = ScheduleTransformedModel(
                                _NonlinearField(), orig_sc, new_sc
                            )
                            out_sc = st_sc(x=x_sc, t=r_sc)
                            ref_sc = st_sc(x=x_sc.double(), t=r_sc.double())
                            self.assertTrue(torch.isfinite(ref_sc).all())
                            self.assertTrue(torch.isnan(out_sc[end_row]).all())
                            keep = [i for i in range(3) if i != end_row]
                            torch.testing.assert_close(
                                out_sc[keep],
                                ref_sc[keep].to(dt),
                                rtol=1e-4,
                                atol=1e-4,
                            )
                        continue
                    x = torch.tensor([[0.75], [-0.5]], device=dev, dtype=dt)
                    tol = 1e-10 if dt == torch.float64 else 1e-4
                    for name, orig, new, r_val, scale in (
                        ("equal custom at r=0", _QuadCustom(), _QuadCustom(), 0.0, 1.0),
                        (
                            "Poly(2) -> _QuadCustom at r=0",
                            PolynomialConvexScheduler(2.0),
                            _QuadCustom(),
                            0.0,
                            1.0,
                        ),
                        (
                            "_QuadCustom -> Poly(2) at r=0",
                            _QuadCustom(),
                            PolynomialConvexScheduler(2.0),
                            0.0,
                            1.0,
                        ),
                        (
                            "Poly(2) -> _SmoothstepCustom at r=0",
                            PolynomialConvexScheduler(2.0),
                            _SmoothstepCustom(),
                            0.0,
                            math.sqrt(3.0),
                        ),
                        (
                            "equal custom at r=1",
                            _SquaredNoiseCustom(),
                            _SquaredNoiseCustom(),
                            1.0,
                            1.0,
                        ),
                    ):
                        t = torch.full((2,), r_val, device=dev, dtype=dt)
                        out = ScheduleTransformedModel(_NonlinearField(), orig, new)(
                            x=x, t=t
                        )
                        torch.testing.assert_close(
                            out,
                            scale * _NonlinearField()(x=x, t=t),
                            rtol=tol,
                            atol=tol,
                            msg=name,
                        )

                    # Non-identity r=1 limit: (1 - t)^2 -> (1 - r)^2 (1 + r)
                    r1 = torch.ones((2,), device=dev, dtype=dt)
                    out_r1 = ScheduleTransformedModel(
                        _NonlinearField(), _SquaredNoiseCustom(), _CubicNoiseCustom()
                    )(x=x, t=r1)
                    exp_r1 = (1.0 - math.sqrt(2.0)) * x + math.sqrt(
                        2.0
                    ) * _NonlinearField()(x=x, t=r1)
                    torch.testing.assert_close(out_r1, exp_r1, rtol=tol, atol=tol)

                    # Unselected zero-slope endpoint row isolates reverse-AD and forward-AD (jvp with & without no_grad)
                    for orig, new in (
                        (_QuadCustom(), _QuadCustom()),
                        (PolynomialConvexScheduler(2.0), _QuadCustom()),
                    ):
                        r_mix = torch.tensor(
                            [0.0, 0.5], device=dev, dtype=dt, requires_grad=True
                        )
                        x_mix = x.detach().clone().requires_grad_(True)
                        st_m = ScheduleTransformedModel(_NonlinearField(), orig, new)
                        y_mix = st_m(x=x_mix, t=r_mix)
                        gr, gx = torch.autograd.grad(y_mix[1].sum(), (r_mix, x_mix))
                        self.assertEqual(gr[0].item(), 0.0)
                        self.assertTrue(torch.equal(gx[0], torch.zeros_like(gx[0])))
                        tan_j = torch.func.jvp(
                            lambda rr: st_m(x=x, t=rr),
                            (r_mix.detach(),),
                            (torch.ones_like(r_mix),),
                        )[1]
                        torch.testing.assert_close(
                            tan_j,
                            torch.tensor([[0.0], [0.3]], device=dev, dtype=dt),
                            rtol=tol,
                            atol=tol,
                        )
                        with torch.no_grad():
                            tan_ng = torch.func.jvp(
                                lambda rr: st_m(x=x, t=rr),
                                (r_mix.detach(),),
                                (torch.ones_like(r_mix),),
                            )[1]
                        torch.testing.assert_close(
                            tan_ng,
                            torch.tensor([[0.0], [0.3]], device=dev, dtype=dt),
                            rtol=tol,
                            atol=tol,
                        )

                    # Integer time tensor at r=0 must not crash torch.finfo; it is
                    # evaluated in the default dtype (float32 keeps NaN there)
                    out_int = ScheduleTransformedModel(
                        _NonlinearField(), _QuadCustom(), _QuadCustom()
                    )(x=x, t=torch.zeros((2,), device=dev, dtype=torch.int64))
                    if torch.get_default_dtype() == torch.float64:
                        self.assertTrue(torch.isfinite(out_int).all())
                    else:
                        self.assertTrue(torch.isnan(out_int).all())

                    # Divergent limits stay non-finite (Poly(3) -> _QuadCustom NaN; _CubicCustom -> CondOT +-inf)
                    self.assertTrue(
                        torch.isnan(
                            ScheduleTransformedModel(
                                _NonlinearField(),
                                PolynomialConvexScheduler(3.0),
                                _QuadCustom(),
                            )(x=x, t=torch.zeros((2,), device=dev, dtype=dt))
                        ).all()
                    )
                    self.assertTrue(
                        (
                            ~torch.isfinite(
                                ScheduleTransformedModel(
                                    _NonlinearField(), _CubicCustom(), CondOTScheduler()
                                )(x=x, t=torch.zeros((2,), device=dev, dtype=dt))
                            )
                        ).all()
                    )

                    # NaN time stays NaN
                    self.assertTrue(
                        torch.isnan(
                            ScheduleTransformedModel(
                                _NonlinearField(), _QuadCustom(), _QuadCustom()
                            )(
                                x=x,
                                t=torch.full((2,), float("nan"), device=dev, dtype=dt),
                            )
                        ).all()
                    )

                    # ODE sampling from t = 0 stays finite and matches identity schedule
                    x0 = torch.tensor([[0.3], [-1.1]], device=dev, dtype=dt)
                    y_custom = ODESolver(
                        ScheduleTransformedModel(
                            _NonlinearField(),
                            PolynomialConvexScheduler(2.0),
                            _QuadCustom(),
                        )
                    ).sample(x0, 0.1, method="euler")
                    y_ref = ODESolver(_NonlinearField()).sample(x0, 0.1, method="euler")
                    torch.testing.assert_close(
                        y_custom, y_ref, rtol=10 * tol, atol=10 * tol
                    )

                    # fullgraph torch.compile compatibility
                    st_c = ScheduleTransformedModel(
                        _NonlinearField(), _QuadCustom(), _QuadCustom()
                    )
                    c_fn = torch.compile(
                        lambda xx, rr: st_c(x=xx, t=rr),
                        fullgraph=True,
                        backend="aot_eager",
                    )
                    try:
                        out_c = c_fn(x, torch.tensor([0.0, 0.5], device=dev, dtype=dt))
                        torch.testing.assert_close(
                            out_c,
                            _NonlinearField()(
                                x=x, t=torch.tensor([0.0, 0.5], device=dev, dtype=dt)
                            ),
                            rtol=tol,
                            atol=tol,
                        )
                    finally:
                        torch._dynamo.reset()

                    # Smooth custom k=t -> built-in Poly(2) keeps exact VJP & JVP at t=0 (4.0) and reflected t=1 (-6.0)
                    class _CustomLinear(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            return SchedulerOutput(
                                alpha_t=t,
                                sigma_t=1.0 - t,
                                d_alpha_t=torch.ones_like(t),
                                d_sigma_t=-torch.ones_like(t),
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return kappa

                    class _ReflectedQuad(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            q = 1.0 - t
                            return SchedulerOutput(
                                alpha_t=1.0 - q * q,
                                sigma_t=q * q,
                                d_alpha_t=2.0 * q,
                                d_sigma_t=-2.0 * q,
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return 1.0 - torch.sqrt((1.0 - kappa).clamp(min=0.0))

                    x2 = torch.tensor([[2.0]], device=dev, dtype=dt)
                    st_lin_p2 = ScheduleTransformedModel(
                        _XPlusTField(), _CustomLinear(), PolynomialConvexScheduler(2.0)
                    )
                    r0_g = torch.tensor([0.0], device=dev, dtype=dt, requires_grad=True)
                    (g0_lin,) = torch.autograd.grad(
                        st_lin_p2(x=x2, t=r0_g).sum(), (r0_g,)
                    )
                    torch.testing.assert_close(g0_lin.item(), 4.0, rtol=tol, atol=tol)
                    jv0_lin = torch.func.jvp(
                        lambda rr: st_lin_p2(x=x2, t=rr),
                        (r0_g.detach(),),
                        (torch.ones_like(r0_g),),
                    )[1]
                    torch.testing.assert_close(jv0_lin.item(), 4.0, rtol=tol, atol=tol)

                    st_lin_rq = ScheduleTransformedModel(
                        _XPlusTField(), _CustomLinear(), _ReflectedQuad()
                    )
                    r1_g = torch.tensor([1.0], device=dev, dtype=dt, requires_grad=True)
                    (g1_lin,) = torch.autograd.grad(
                        st_lin_rq(x=x2, t=r1_g).sum(), (r1_g,)
                    )
                    torch.testing.assert_close(g1_lin.item(), -6.0, rtol=tol, atol=tol)
                    jv1_lin = torch.func.jvp(
                        lambda rr: st_lin_rq(x=x2, t=rr),
                        (r1_g.detach(),),
                        (torch.ones_like(r1_g),),
                    )[1]
                    torch.testing.assert_close(jv1_lin.item(), -6.0, rtol=tol, atol=tol)

                    # Batched custom scheduler k = t ** [1, 2, 3] works cleanly with batch=3
                    class _BatchedPower(ConvexScheduler):
                        def __init__(self, p: torch.Tensor) -> None:
                            self.p = p

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            a = torch.pow(t, self.p)
                            da = self.p * torch.pow(t, self.p - 1.0)
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return torch.pow(kappa, 1.0 / self.p)

                    p_b3 = torch.tensor([1.0, 2.0, 3.0], device=dev, dtype=dt)
                    x_b3 = torch.ones((3, 2), device=dev, dtype=dt)
                    t_b3 = torch.full((3,), 0.5, device=dev, dtype=dt)
                    out_b3 = ScheduleTransformedModel(
                        _NonlinearField(), _BatchedPower(p_b3), _BatchedPower(p_b3)
                    )(x=x_b3, t=t_b3)
                    torch.testing.assert_close(
                        out_b3, _NonlinearField()(x=x_b3, t=t_b3), rtol=tol, atol=tol
                    )

                    # A zero limit approached like a fractional power (Poly(2) -> t^3 and
                    # _Quad -> _Cubic, dt ~ r^(1/2)) cannot be told apart in finite
                    # precision from a small nonzero limit hidden under the power-law term,
                    # so it stays unresolved (NaN) instead of being reported as 0.
                    for orig_z in (PolynomialConvexScheduler(2.0), _QuadCustom()):
                        out_z = ScheduleTransformedModel(
                            _NonlinearField(), orig_z, _CubicCustom()
                        )(x=x, t=torch.zeros((2,), device=dev, dtype=dt))
                        self.assertTrue(torch.isnan(out_z).all())

                    # A small nonzero limit hidden under a fractional-power term must never
                    # be reported as 0: kappa = w r^2 + (1 - w) r^2.5 under Poly(2) has
                    # dt(0) = sqrt(w), s = 1, so u_bar(x, 0) = sqrt(w) u(x, 0).
                    class _PowerMix(ConvexScheduler):
                        def __init__(self, w: float) -> None:
                            self.w = w

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            a = self.w * t * t + (1.0 - self.w) * t**2.5
                            da = 2.0 * self.w * t + 2.5 * (1.0 - self.w) * t**1.5
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    for w_mix in (0.1, 0.01, 0.001):
                        out_mix = ScheduleTransformedModel(
                            _NonlinearField(),
                            PolynomialConvexScheduler(2.0),
                            _PowerMix(w_mix),
                        )(x=x, t=torch.zeros((2,), device=dev, dtype=dt))
                        exp_mix = math.sqrt(w_mix) * _NonlinearField()(
                            x=x, t=torch.zeros((2,), device=dev, dtype=dt)
                        )
                        resolved = torch.isfinite(out_mix)
                        self.assertTrue(torch.isnan(out_mix[~resolved]).all())
                        torch.testing.assert_close(
                            out_mix[resolved], exp_mix[resolved], rtol=5e-3, atol=0.0
                        )

                    # Smooth w*r^2 + (1-w)*r^4 mixtures must return accurate sqrt(w) or NaN (never spurious wide/fine agreement)
                    class _Mix24(ConvexScheduler):
                        def __init__(self, w: float) -> None:
                            self.w = w

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            t2 = t * t
                            a = self.w * t2 + (1.0 - self.w) * (t2 * t2)
                            da = 2.0 * self.w * t + 4.0 * (1.0 - self.w) * (t2 * t)
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    for orig_m24 in (PolynomialConvexScheduler(2.0), _QuadCustom()):
                        for w24 in (1e-4, 3e-4, 1e-8):
                            out_m24 = ScheduleTransformedModel(
                                _OnesField(), orig_m24, _Mix24(w24)
                            )(
                                x=torch.zeros((1, 1), device=dev, dtype=dt),
                                t=torch.zeros((1,), device=dev, dtype=dt),
                            ).item()
                            if math.isfinite(out_m24):
                                torch.testing.assert_close(
                                    out_m24, math.sqrt(w24), rtol=1e-2, atol=0.0
                                )

                    # Mixed powers k = w t^2 + (1 - w) t^p at r = 0 (exact value sqrt(w)):
                    # every finite value is within the documented 1e-3 relative bound,
                    # and w down to 1e-9 is resolved by the fine probes.
                    class _PowerMixP(ConvexScheduler):
                        def __init__(self, w: float, p: float) -> None:
                            self.w = w
                            self.p = p

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            a = self.w * t * t + (1.0 - self.w) * t**self.p
                            da = 2.0 * self.w * t + self.p * (1.0 - self.w) * t ** (
                                self.p - 1.0
                            )
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    for orig_pm in (PolynomialConvexScheduler(2.0), _QuadCustom()):
                        for p_pm, w_pm in (
                            (p_i, w_i)
                            for p_i in (2.25, 2.5, 3.5, 4.0)
                            for w_i in (1e-25, 1e-21, 1e-9, 1e-4, 3e-4, 0.0316, 0.5)
                        ):
                            with self.subTest(
                                case="power mix",
                                orig=type(orig_pm).__name__,
                                p=p_pm,
                                w=w_pm,
                            ):
                                out_pm = ScheduleTransformedModel(
                                    _OnesField(), orig_pm, _PowerMixP(w_pm, p_pm)
                                )(
                                    x=torch.ones((1, 1), device=dev, dtype=dt),
                                    t=torch.zeros((1,), device=dev, dtype=dt),
                                ).item()
                                if (p_pm == 4.0 and 1e-10 < w_pm < 1e-3) or (
                                    p_pm == 3.5 and 1e-5 < w_pm < 1e-3
                                ):
                                    self.assertTrue(math.isfinite(out_pm))
                                if math.isfinite(out_pm):
                                    self.assertLessEqual(
                                        abs(out_pm - math.sqrt(w_pm)),
                                        1e-3 * math.sqrt(w_pm),
                                        msg=f"p={p_pm} w={w_pm}: {out_pm}",
                                    )
                                else:
                                    self.assertTrue(math.isnan(out_pm))

                    # Cancellation-prone k = (1 - cos(pi t / 2) + w t^2) / (1 + w): the probes
                    # must not see only the w t^2 term (exact value sqrt((pi^2/8 + w) / (1 + w))).
                    class _CosMix(ConvexScheduler):
                        def __init__(self, w: float) -> None:
                            self.w = w

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            c = 1.0 + self.w
                            a = (1.0 - torch.cos(torch.pi * t / 2) + self.w * t * t) / c
                            da = (
                                torch.pi / 2 * torch.sin(torch.pi * t / 2)
                                + 2.0 * self.w * t
                            ) / c
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    for w_cm in (1e-20, 1e-5):
                        out_cm = ScheduleTransformedModel(
                            _OnesField(), PolynomialConvexScheduler(2.0), _CosMix(w_cm)
                        )(
                            x=torch.ones((1, 1), device=dev, dtype=dt),
                            t=torch.zeros((1,), device=dev, dtype=dt),
                        ).item()
                        exact_cm = math.sqrt((math.pi**2 / 8 + w_cm) / (1 + w_cm))
                        self.assertTrue(
                            math.isnan(out_cm)
                            or abs(out_cm - exact_cm) <= 1e-3 * exact_cm,
                            msg=f"w={w_cm}: {out_cm}",
                        )

                    # Interior times where high-power custom kappa/d_kappa underflow to 0 must stay NaN (never extrapolated as r=0)
                    class _HighPow(ConvexScheduler):
                        def __init__(self, p: float) -> None:
                            self.p = p

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            a = torch.pow(t, self.p)
                            da = self.p * torch.pow(t, self.p - 1.0)
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return torch.pow(kappa, 1.0 / self.p)

                    p_orig_u, p_new_u, r_int_u = (
                        (12.0, 24.0, [0.0, 0.005, 0.01])
                        if dt == torch.float32
                        else (35.0, 70.0, [0.0, 1e-5])
                    )
                    out_u = ScheduleTransformedModel(
                        _OnesField(),
                        PolynomialConvexScheduler(p_orig_u),
                        _HighPow(p_new_u),
                    )(
                        x=torch.zeros((len(r_int_u), 1), device=dev, dtype=dt),
                        t=torch.tensor(r_int_u, device=dev, dtype=dt),
                    )
                    self.assertTrue(torch.isnan(out_u[1:]).all())

                    # The r = 0 estimate is used only at exact r == 0: under Poly(64), the
                    # custom kappa = (r (1 + r))^64 underflows at r = 1e-6, which keeps NaN,
                    # while r = 0 and r = 0.5 give the exact 1 + 2 r (t_r = r (1 + r)).
                    class _Pow64Shift(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            u = t * (1.0 + t)
                            a = u**64
                            da = 64.0 * u**63 * (1.0 + 2.0 * t)
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    out_64 = ScheduleTransformedModel(
                        _OnesField(), PolynomialConvexScheduler(64.0), _Pow64Shift()
                    )(
                        x=torch.ones((3, 1), device=dev, dtype=dt),
                        t=torch.tensor([0.0, 1e-6, 0.5], device=dev, dtype=dt),
                    ).flatten()
                    torch.testing.assert_close(
                        out_64[[0, 2]],
                        torch.tensor([1.0, 2.0], device=dev, dtype=dt),
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    self.assertTrue(torch.isnan(out_64[1]))

                    # Extrapolated endpoint coefficients are detached from trainable
                    # scheduler parameters (documented zero contribution) on both paths
                    class _TrainableQuadMix(ConvexScheduler, torch.nn.Module):
                        def __init__(self) -> None:
                            torch.nn.Module.__init__(self)
                            self.theta = torch.nn.Parameter(
                                torch.tensor(0.7, device=dev, dtype=dt)
                            )

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            th = self.theta
                            a = t * t * (1.0 + th * t) / (1.0 + th)
                            da = (2.0 * t + 3.0 * th * t * t) / (1.0 + th)
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    for orig_tq in (PolynomialConvexScheduler(2.0), _QuadCustom()):
                        new_tq = _TrainableQuadMix()
                        y_tq = ScheduleTransformedModel(_OnesField(), orig_tq, new_tq)(
                            x=torch.ones((1, 1), device=dev, dtype=dt),
                            t=torch.zeros((1,), device=dev, dtype=dt),
                        )
                        torch.testing.assert_close(
                            y_tq,
                            torch.full((1, 1), 1.7**-0.5, device=dev, dtype=dt),
                            rtol=1e-10,
                            atol=1e-10,
                        )
                        (g_tq,) = torch.autograd.grad(y_tq.sum(), (new_tq.theta,))
                        self.assertEqual(g_tq.item(), 0.0)

                    # Reflected custom cubics k = 1 - (1 - t)^3 stay finite at r = 1 & RK4
                    class _ReflectedCubic(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            q = 1.0 - t
                            s = q * q * q
                            da = 3.0 * q * q
                            return SchedulerOutput(
                                alpha_t=1.0 - s, sigma_t=s, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return 1.0 - torch.pow(
                                (1.0 - kappa).clamp(min=0.0), 1.0 / 3.0
                            )

                    st_rc = ScheduleTransformedModel(
                        _NonlinearField(), _ReflectedCubic(), _ReflectedCubic()
                    )
                    t1_rc = torch.ones((2,), device=dev, dtype=dt)
                    out_rc = st_rc(x=x, t=t1_rc)
                    tol_rc = 1e-3 if dt == torch.float32 else tol
                    torch.testing.assert_close(
                        out_rc,
                        _NonlinearField()(x=x, t=t1_rc),
                        rtol=tol_rc,
                        atol=tol_rc,
                    )
                    y_rc = ODESolver(st_rc).sample(x0, 0.25, method="rk4")
                    self.assertTrue(torch.isfinite(y_rc).all())

                    # Custom t^2 and built-in Poly(2) -> custom t^4 (t_r = r^2)
                    class _QuarticCustom(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            t2 = t * t
                            a = t2 * t2
                            da = 4.0 * t2 * t
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return torch.pow(kappa, 0.25)

                    for orig_24 in (_QuadCustom(), PolynomialConvexScheduler(2.0)):
                        st_24 = ScheduleTransformedModel(
                            _OnesField(), orig_24, _QuarticCustom()
                        )
                        out_24 = st_24(
                            x=torch.ones((3, 1), device=dev, dtype=dt),
                            t=torch.tensor([0.0, 1e-3, 0.5], device=dev, dtype=dt),
                        )
                        # dt -> 0 at r = 0 is not certified (a zero limit cannot be
                        # told apart from a hidden small term), so it stays NaN
                        self.assertTrue(torch.isnan(out_24[0]).all())
                        torch.testing.assert_close(
                            out_24[1:],
                            torch.tensor([[2e-3], [1.0]], device=dev, dtype=dt),
                            rtol=1e-10,
                            atol=1e-10,
                        )

                    # Linear-slope finite limit (small nonzero 0.001 & sqrt(3))
                    class _SmallSteep(ConvexScheduler):
                        def __init__(self) -> None:
                            self.b = 1.0 - 1e-6 ** (1.0 / 100.0)

                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            d = 1.0 - self.b * t
                            a = 1e-6 * t * t * torch.pow(d, -100.0)
                            da = 1e-6 * (
                                2.0 * t * torch.pow(d, -100.0)
                                + 100.0 * self.b * t * t * torch.pow(d, -101.0)
                            )
                            return SchedulerOutput(
                                alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            raise NotImplementedError

                    out_ss = ScheduleTransformedModel(
                        _XPlusTField(), _QuadCustom(), _SmallSteep()
                    )(
                        x=torch.ones((1, 1), device=dev, dtype=dt),
                        t=torch.zeros((1,), device=dev, dtype=dt),
                    )
                    torch.testing.assert_close(
                        out_ss.item(), 1e-3, rtol=1e-2, atol=1e-5
                    )

            # nn.Module float32 custom scheduler under Poly(2) & trainable high-power scheduler parameter grad
            class _NNQuad(ConvexScheduler, torch.nn.Module):
                def __init__(self) -> None:
                    torch.nn.Module.__init__(self)
                    self.proj = torch.nn.Linear(1, 1, bias=False)
                    with torch.no_grad():
                        self.proj.weight.fill_(1.0)

                def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                    s = self.proj(t.unsqueeze(-1)).squeeze(-1)
                    a = s * s
                    da = 2.0 * s * self.proj.weight.squeeze()
                    return SchedulerOutput(
                        alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                    )

                def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                    return torch.sqrt(kappa) / self.proj.weight.squeeze()

            class _TrainableHighPower(ConvexScheduler, torch.nn.Module):
                def __init__(self, p: float = 14.0) -> None:
                    torch.nn.Module.__init__(self)
                    self.p = p
                    self.a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

                def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                    tp = torch.pow(t, self.p)
                    dtp = self.p * torch.pow(t, self.p - 1.0)
                    den = 1.0 + (self.a - 1.0) * tp
                    k = (self.a * tp) / den
                    dk = (self.a * dtp) / (den * den)
                    return SchedulerOutput(
                        alpha_t=k, sigma_t=1.0 - k, d_alpha_t=dk, d_sigma_t=-dk
                    )

                def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                    tp = kappa / (self.a - (self.a - 1.0) * kappa)
                    return torch.pow(tp, 1.0 / self.p)

            with torch.random.fork_rng(
                devices=[torch.cuda.current_device()] if dev == "cuda" else []
            ):
                if dev == "cuda":
                    torch.cuda.manual_seed(0)
                else:
                    torch.default_generator.manual_seed(0)
                nn_q = _NNQuad().to(dev)
            y_nn = ScheduleTransformedModel(
                _NonlinearField(), PolynomialConvexScheduler(2.0), nn_q
            )(
                x=torch.ones((2, 1), device=dev, dtype=torch.float32),
                t=torch.full((2,), 0.5, device=dev, dtype=torch.float32),
            )
            self.assertTrue(torch.isfinite(y_nn).all())

            s_hp = _TrainableHighPower(14.0).to(dev)
            y_hp = ScheduleTransformedModel(
                _NonlinearField(), s_hp, _TrainableHighPower(14.0).to(dev)
            )(
                x=torch.tensor([[0.75]], device=dev, dtype=torch.float32),
                t=torch.tensor([0.5], device=dev, dtype=torch.float32),
            )
            y_hp.sum().backward()
            assert s_hp.a.grad is not None
            self.assertTrue(torch.isfinite(s_hp.a.grad).all())

            # Custom scheduler computing d_alpha_t via autograd.grad(a.sum(), t, create_graph=True)
            # must continue working on grad-enabled interior and endpoint batches in both directions.
            class _AutogradQuad(ConvexScheduler):
                def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                    t_g = t if t.requires_grad else t.clone().requires_grad_()
                    a = t_g * t_g
                    (da,) = torch.autograd.grad(a.sum(), t_g, create_graph=True)
                    return SchedulerOutput(
                        alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                    )

                def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                    return torch.sqrt(kappa)

            r_ag = torch.tensor(
                [0.0, 0.25, 0.75], device=dev, dtype=torch.float64, requires_grad=True
            )
            x_ag = torch.ones((3, 1), device=dev, dtype=torch.float64)
            for orig_ag, new_ag in (
                (PolynomialConvexScheduler(2.0), _AutogradQuad()),
                (_AutogradQuad(), PolynomialConvexScheduler(2.0)),
                (_QuadCustom(), _AutogradQuad()),
            ):
                y_ag = ScheduleTransformedModel(_OnesField(), orig_ag, new_ag)(
                    x=x_ag, t=r_ag
                )
                torch.testing.assert_close(
                    y_ag, torch.ones_like(x_ag), rtol=1e-12, atol=1e-12
                )
            # jvp(vmap), vmap(jvp), and native dual-over-vmap work at interior times
            st_vj = ScheduleTransformedModel(
                _XPlusTField(), _QuadCustom(), _QuadCustom()
            )
            for dt_vj in (torch.float32, torch.float64):
                x_vj = torch.ones((2, 3, 2), device=dev, dtype=dt_vj)
                t_vj = torch.tensor(
                    [[0.125, 0.375, 0.75], [0.25, 0.625, 0.875]],
                    device=dev,
                    dtype=dt_vj,
                )
                tol_vj = 1e-5 if dt_vj == torch.float32 else 1e-12
                res1 = torch.func.jvp(
                    lambda a: torch.vmap(lambda ti, xi: st_vj(x=xi, t=ti))(a, x_vj),
                    (t_vj,),
                    (torch.ones_like(t_vj),),
                )
                torch.testing.assert_close(
                    res1[0], x_vj + t_vj.unsqueeze(-1), rtol=tol_vj, atol=tol_vj
                )
                torch.testing.assert_close(
                    res1[1], torch.ones_like(x_vj), rtol=tol_vj, atol=tol_vj
                )
                res2 = torch.vmap(
                    lambda ti, xi: torch.func.jvp(
                        lambda a: st_vj(x=xi, t=a), (ti,), (torch.ones_like(ti),)
                    )
                )(t_vj, x_vj)
                tan2 = res2[1]
                torch.testing.assert_close(
                    tan2, torch.ones_like(x_vj), rtol=tol_vj, atol=tol_vj
                )
                with torch.autograd.forward_ad.dual_level():
                    td_vj = torch.autograd.forward_ad.make_dual(
                        t_vj, torch.ones_like(t_vj)
                    )
                    yd_vj = torch.vmap(lambda ti, xi: st_vj(x=xi, t=ti))(td_vj, x_vj)
                    tan3 = torch.autograd.forward_ad.unpack_dual(yd_vj).tangent
                    assert tan3 is not None
                    torch.testing.assert_close(
                        tan3, torch.ones_like(x_vj), rtol=tol_vj, atol=tol_vj
                    )
                if tuple(int(p) for p in torch.__version__.split(".")[:2]) >= (2, 5):
                    f_cjv = torch.compile(
                        lambda a, xx: torch.func.jvp(
                            lambda b: torch.vmap(lambda ti, xi: st_vj(x=xi, t=ti))(
                                b, xx
                            ),
                            (a,),
                            (torch.ones_like(a),),
                        ),
                        backend="eager",
                        fullgraph=True,
                    )
                    try:
                        res_c = f_cjv(t_vj, x_vj)
                        torch.testing.assert_close(
                            res_c[1], torch.ones_like(x_vj), rtol=tol_vj, atol=tol_vj
                        )
                    finally:
                        torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
