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
    ConvexScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper, unsqueeze_to_match


class _XPlusT(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return x + unsqueeze_to_match(t, x)


class _XT2(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return x * unsqueeze_to_match(t, x) ** 2


class _CustomSmoothConvex(ConvexScheduler):
    """Custom ConvexScheduler with kappa(t) = 0.5 * (t + t^2) inheriting snr_inverse."""

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        alpha_t = 0.5 * (t + t * t)
        d_alpha_t = 0.5 + t
        return SchedulerOutput(
            alpha_t=alpha_t,
            sigma_t=1.0 - alpha_t,
            d_alpha_t=d_alpha_t,
            d_sigma_t=-d_alpha_t,
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return 0.5 * (-1.0 + torch.sqrt(1.0 + 8.0 * kappa))


class _CustomSnrOverrideConvex(_CustomSmoothConvex):
    """ConvexScheduler subclass that overrides snr_inverse; must not be bypassed."""

    def __init__(self) -> None:
        super().__init__()
        self.snr_inverse_calls = 0

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        self.snr_inverse_calls += 1
        return super().snr_inverse(snr)


class _SubclassedPoly(PolynomialConvexScheduler):
    """PolynomialConvexScheduler subclass that overrides __call__."""

    def __init__(self) -> None:
        super().__init__(n=2.0)
        self.call_count = 0

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        self.call_count += 1
        return super().__call__(t)


class TestScheduleTransformRound2Fixes(unittest.TestCase):
    def test_polynomial_original_at_r_zero_and_ode_solve_stay_finite(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases = [
            (PolynomialConvexScheduler(2.0), PolynomialConvexScheduler(4.0), 0.0),
            (PolynomialConvexScheduler(2.0), PolynomialConvexScheduler(3.0), 0.0),
            (PolynomialConvexScheduler(1.5), PolynomialConvexScheduler(3.0), 0.0),
            (PolynomialConvexScheduler(1.0), CondOTScheduler(), 1.0),
            (PolynomialConvexScheduler(1.0), CosineScheduler(), math.pi),
            (PolynomialConvexScheduler(0.5), CondOTScheduler(), 0.0),
            (PolynomialConvexScheduler(0.5), CosineScheduler(), 0.5 * math.pi),
            (PolynomialConvexScheduler(0.5), LinearVPScheduler(), 1.0),
        ]
        for dev in devices:
            x = torch.tensor([[0.3, -0.5]], dtype=torch.float64, device=dev)
            r0 = torch.tensor([0.0], dtype=torch.float64, device=dev)
            for orig, new, expected_scale in cases:
                with self.subTest(
                    device=dev,
                    orig=f"{type(orig).__name__}({getattr(orig, 'n', '')})",
                    new=f"{type(new).__name__}({getattr(new, 'n', '')})",
                ):
                    st = ScheduleTransformedModel(_XPlusT(), orig, new)
                    y0 = st(x=x, t=r0)
                    self.assertTrue(torch.isfinite(y0).all())
                    torch.testing.assert_close(
                        y0, expected_scale * x, rtol=0.0, atol=1e-12
                    )
                    sol = ODESolver(st).sample(
                        x_init=x,
                        step_size=0.1,
                        method="euler",
                        time_grid=torch.tensor(
                            [0.0, 1.0], dtype=torch.float64, device=dev
                        ),
                    )
                    self.assertTrue(torch.isfinite(sol).all())

    def test_polynomial_fractional_dt_exponent_r_zero_backward_and_jvp_stay_finite(
        self,
    ) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x2 = torch.tensor([[0.3], [0.3]], dtype=torch.float64, device=dev)
            with self.subTest(device=dev, case="poly2_to_poly3_unselected_and_smooth"):
                st1 = ScheduleTransformedModel(
                    _XPlusT(),
                    PolynomialConvexScheduler(2.0),
                    PolynomialConvexScheduler(3.0),
                )
                r_u = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                y_u = st1(x=x2, t=r_u)
                (g_u,) = torch.autograd.grad(y_u[1].sum(), (r_u,))
                self.assertTrue(torch.isfinite(g_u).all())
                self.assertEqual(g_u[0].item(), 0.0)

                st_sm = ScheduleTransformedModel(
                    _XT2(),
                    PolynomialConvexScheduler(2.0),
                    PolynomialConvexScheduler(3.0),
                )
                r0 = torch.tensor(
                    [0.0], dtype=torch.float64, device=dev, requires_grad=True
                )
                (g0,) = torch.autograd.grad(st_sm(x=x2[:1], t=r0).sum(), (r0,))
                jv0 = torch.func.jvp(
                    lambda z: st_sm(x=x2[:1], t=z),
                    (r0.detach(),),
                    (torch.ones_like(r0),),
                )
                self.assertEqual(g0.item(), 0.0)
                self.assertEqual(jv0[1].item(), 0.0)

            for new_s, exp_d0 in (
                (CosineScheduler(), -0.3 * (0.5 * math.pi) ** 2 * 2.0),
                (LinearVPScheduler(), -0.6),
            ):
                with self.subTest(
                    device=dev, case=f"poly_2_3_to_{type(new_s).__name__}"
                ):
                    st_c = ScheduleTransformedModel(
                        _XPlusT(), PolynomialConvexScheduler(2.0 / 3.0), new_s
                    )
                    r_u = torch.tensor(
                        [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    (g_u,) = torch.autograd.grad(st_c(x=x2, t=r_u)[1].sum(), (r_u,))
                    self.assertTrue(torch.isfinite(g_u).all())
                    self.assertEqual(g_u[0].item(), 0.0)

                    # Smooth u_t = x * t^2 at r = 0.0: dt_r = 0 and u_t(0) = 0, so
                    # d/dr u_r(0.3, 0) = d/dr[(d_alpha + d_sigma)/(alpha + sigma)] * 0.3.
                    st_sm = ScheduleTransformedModel(
                        _XT2(), PolynomialConvexScheduler(2.0 / 3.0), new_s
                    )
                    r0 = torch.tensor(
                        [0.0], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    (g0,) = torch.autograd.grad(st_sm(x=x2[:1], t=r0).sum(), (r0,))
                    jv0 = torch.func.jvp(
                        lambda z: st_sm(x=x2[:1], t=z),
                        (r0.detach(),),
                        (torch.ones_like(r0),),
                    )
                    torch.testing.assert_close(g0.item(), exp_d0, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(
                        jv0[1].item(), exp_d0, rtol=0.0, atol=1e-12
                    )

    def test_vp_to_linear_vp_backward_and_jvp_at_r_one(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases = [
            (VPScheduler(2.0, 2.0), 1.3, -0.3, 1e-11),
            (VPScheduler(0.1, 20.0), 26.0, 103854.0, 1e-7),
        ]
        for dev in devices:
            for orig, exp_y, exp_dy, tol in cases:
                with self.subTest(device=dev, beta=(orig.beta_min, orig.beta_max)):
                    st = ScheduleTransformedModel(_XPlusT(), orig, LinearVPScheduler())
                    x = torch.tensor([[0.3]], dtype=torch.float64, device=dev)
                    r = torch.tensor(
                        [1.0], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    y = st(x=x, t=r)
                    (g,) = torch.autograd.grad(y.sum(), (r,))
                    jv = torch.func.jvp(
                        lambda z: st(x=x, t=z),
                        (r.detach(),),
                        (torch.ones_like(r),),
                    )
                    torch.testing.assert_close(y.item(), exp_y, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(g.item(), exp_dy, rtol=0.0, atol=tol)
                    torch.testing.assert_close(jv[1].item(), exp_dy, rtol=0.0, atol=tol)

    def test_custom_convex_scheduler_at_r_one_matches_analytic_oracle(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                st = ScheduleTransformedModel(
                    _XPlusT(), _CustomSmoothConvex(), CondOTScheduler()
                )
                x = torch.tensor([[0.3]], dtype=torch.float64, device=dev)
                r = torch.tensor(
                    [1.0], dtype=torch.float64, device=dev, requires_grad=True
                )
                y = st(x=x, t=r)
                (g,) = torch.autograd.grad(y.sum(), (r,))
                jv = torch.func.jvp(
                    lambda z: st(x=x, t=z),
                    (r.detach(),),
                    (torch.ones_like(r),),
                )
                # Analytic oracle for kappa(t) = 0.5 * (t + t^2) = r (s_r = 1):
                # t'(r) = 2 / (1 + 2t), so at t = 1: t'(1) = 2/3 and t''(1) = -8/27.
                # u(0.3, 1) = (2/3) * 1.3 = 13/15;
                # u'(0.3, 1) = (-8/27) * 1.3 + (2/3)^2 = 8/135.
                exp_y = 13.0 / 15.0
                exp_dy = 8.0 / 135.0
                torch.testing.assert_close(y.item(), exp_y, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(g.item(), exp_dy, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(jv[1].item(), exp_dy, rtol=0.0, atol=1e-12)

                # Subclass overriding snr_inverse must not be bypassed.
                override_sched = _CustomSnrOverrideConvex()
                st_ov = ScheduleTransformedModel(
                    _XPlusT(), override_sched, CondOTScheduler()
                )
                _ = st_ov(x=x, t=torch.tensor([0.5], dtype=torch.float64, device=dev))
                self.assertEqual(override_sched.snr_inverse_calls, 1)

                # Subclassed PolynomialConvexScheduler must not hit exact-type fast path.
                sub_poly = _SubclassedPoly()
                st_sub = ScheduleTransformedModel(
                    _XPlusT(), sub_poly, CondOTScheduler()
                )
                _ = st_sub(x=x, t=torch.tensor([0.5], dtype=torch.float64, device=dev))
                self.assertEqual(sub_poly.call_count, 1)
