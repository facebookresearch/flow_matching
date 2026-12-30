# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
import pickle
import unittest
from typing import Any, Callable, cast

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


class _R4ConstModel(ModelWrapper):
    def __init__(self, val: float = 1.0) -> None:
        super().__init__(torch.nn.Identity())
        self.val = val

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.full_like(x, self.val)


class _R4TimeModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return t.view(-1, *([1] * (x.ndim - 1))).expand_as(x)


_R4_GLOBAL_STM: ScheduleTransformedModel = ScheduleTransformedModel(
    _R4ConstModel(1.0), PolynomialConvexScheduler(2.0), CondOTScheduler()
)


def _r4_call_global_stm(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return _R4_GLOBAL_STM(x, t)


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

                # Keyword-only kappa_inverse(*, kappa) must work via kappa= keyword arg.
                class _KwOnlyKappa(CondOTScheduler):
                    def kappa_inverse(self, *, kappa: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
                        return kappa

                st_kw = ScheduleTransformedModel(
                    _XPlusT(), _KwOnlyKappa(), CondOTScheduler()
                )
                y_kw = st_kw(
                    x=x, t=torch.tensor([0.25], dtype=torch.float64, device=dev)
                )
                torch.testing.assert_close(y_kw, x + 0.25, rtol=0.0, atol=1e-12)

                # Instance-bound self.snr_inverse override in __init__ must not be bypassed.
                class _InstanceSnrOverride(_CustomSmoothConvex):
                    def __init__(self) -> None:
                        super().__init__()
                        self.calls = 0
                        self.snr_inverse = self._custom_inv  # type: ignore[method-assign]

                    def _custom_inv(self, snr: torch.Tensor) -> torch.Tensor:
                        self.calls += 1
                        return ConvexScheduler.snr_inverse(self, snr)

                inst_ov = _InstanceSnrOverride()
                st_inst = ScheduleTransformedModel(
                    _XPlusT(), inst_ov, CondOTScheduler()
                )
                _ = st_inst(x=x, t=torch.tensor([0.5], dtype=torch.float64, device=dev))
                self.assertEqual(inst_ov.calls, 1)

    def test_negative_power_poly_vp_overflow_and_unselected_r_zero_guards(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="poly8_to_vp120_fp32_backward_jvp"):
                st = ScheduleTransformedModel(
                    _XPlusT(),
                    PolynomialConvexScheduler(8.0),
                    VPScheduler(120.0, 120.0),
                )
                x = torch.tensor([[0.3]], dtype=torch.float32, device=dev)
                r = torch.tensor(
                    [0.125], dtype=torch.float32, device=dev, requires_grad=True
                )
                y = st(x=x, t=r)
                (g,) = torch.autograd.grad(y.sum(), (r,))
                jv = torch.func.jvp(
                    lambda z: st(x=x, t=z),
                    (r.detach(),),
                    (torch.ones_like(r),),
                )
                x64 = x.double()
                r64 = r.detach().double().requires_grad_(True)
                y64 = st(x=x64, t=r64)
                (g64,) = torch.autograd.grad(y64.sum(), (r64,))
                self.assertTrue(torch.isfinite(g).all())
                self.assertTrue(torch.isfinite(jv[1]).all())
                torch.testing.assert_close(
                    g.double().item(), g64.item(), rtol=1e-4, atol=1e-6
                )
                torch.testing.assert_close(
                    jv[1].double().item(), g64.item(), rtol=1e-4, atol=1e-6
                )

                r2 = torch.tensor(
                    [0.125, 0.5], dtype=torch.float32, device=dev, requires_grad=True
                )
                (g2,) = torch.autograd.grad(st(x=x.expand(2, 1), t=r2)[1].sum(), (r2,))
                self.assertTrue(torch.isfinite(g2).all())
                self.assertEqual(g2[0].item(), 0.0)

            with self.subTest(device=dev, case="poly3_to_poly2_unselected_r_zero"):
                st_p = ScheduleTransformedModel(
                    _XPlusT(),
                    PolynomialConvexScheduler(3.0),
                    PolynomialConvexScheduler(2.0),
                )
                x2 = torch.tensor([[0.3], [0.3]], dtype=torch.float64, device=dev)
                r_u = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                (g_u,) = torch.autograd.grad(st_p(x=x2, t=r_u)[1].sum(), (r_u,))
                self.assertTrue(torch.isfinite(g_u).all())
                self.assertEqual(g_u[0].item(), 0.0)

            for beta_hi in (210.0, 240.0):
                with self.subTest(device=dev, case=f"poly8_to_vp{int(beta_hi)}_fp32"):
                    st_hi = ScheduleTransformedModel(
                        _XPlusT(),
                        PolynomialConvexScheduler(8.0),
                        VPScheduler(beta_hi, beta_hi),
                    )
                    x2 = torch.full((2, 1), 0.3, dtype=torch.float32, device=dev)
                    r2 = torch.tensor(
                        [0.125, 0.5],
                        dtype=torch.float32,
                        device=dev,
                        requires_grad=True,
                    )
                    y2 = st_hi(x=x2, t=r2)
                    (g_row0,) = torch.autograd.grad(
                        y2[0].sum(), (r2,), retain_graph=True
                    )
                    (g_row1,) = torch.autograd.grad(y2[1].sum(), (r2,))
                    r64 = torch.tensor(
                        [0.125], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    y64 = st_hi(x=x2[:1].double(), t=r64)
                    (g64,) = torch.autograd.grad(y64.sum(), (r64,))
                    torch.testing.assert_close(
                        y2[0].double().item(), y64.item(), rtol=1e-4, atol=1e-10
                    )
                    torch.testing.assert_close(
                        g_row0[0].double().item(), g64.item(), rtol=1e-4, atol=1e-8
                    )
                    self.assertEqual(g_row1[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(g_row1).all())

            with self.subTest(device=dev, case="vp_to_linear_vp_r_zero_unselected"):
                st_v = ScheduleTransformedModel(
                    _XPlusT(), VPScheduler(0.1, 20.0), LinearVPScheduler()
                )
                x2 = torch.full((2, 1), 0.3, dtype=torch.float64, device=dev)
                r_pair = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                y_pair = st_v(x=x2, t=r_pair)
                self.assertTrue(torch.isnan(y_pair[0]).all())
                self.assertTrue(torch.isfinite(y_pair[1]).all())
                (g_pair,) = torch.autograd.grad(y_pair[1].sum(), (r_pair,))
                self.assertEqual(g_pair[0].item(), 0.0)
                self.assertTrue(torch.isfinite(g_pair).all())

                class _WeightedXPlusT(ModelWrapper):
                    def __init__(self, dev_name: str) -> None:
                        super().__init__(torch.nn.Identity())
                        self.w = torch.nn.Parameter(
                            torch.ones(1, dtype=torch.float32, device=dev_name)
                        )

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return (x + t.reshape(-1, 1)) * self.w

                wm_single = _WeightedXPlusT(dev)
                st_ws = ScheduleTransformedModel(
                    wm_single, VPScheduler(0.1, 20.0), LinearVPScheduler()
                )
                x1_f32 = torch.full((1, 1), 0.3, dtype=torch.float32, device=dev)
                r1_f32 = torch.tensor([0.5], dtype=torch.float32, device=dev)
                (gw_single,) = torch.autograd.grad(
                    st_ws(x=x1_f32, t=r1_f32).sum(), (wm_single.w,)
                )

                wm_pair = _WeightedXPlusT(dev)
                st_wp = ScheduleTransformedModel(
                    wm_pair, VPScheduler(0.1, 20.0), LinearVPScheduler()
                )
                x2_f32 = torch.full((2, 1), 0.3, dtype=torch.float32, device=dev)
                r2_f32 = torch.tensor([0.0, 0.5], dtype=torch.float32, device=dev)
                y_wp = st_wp(x=x2_f32, t=r2_f32)
                self.assertTrue(torch.isnan(y_wp[0]).all())
                (gw_pair,) = torch.autograd.grad(y_wp[-1].sum(), (wm_pair.w,))
                self.assertTrue(torch.isfinite(gw_pair).all())
                torch.testing.assert_close(gw_pair, gw_single, rtol=1e-6, atol=1e-6)

    def test_compiled_convex_r_one_vp_zero_b_and_broadcast_x_dlog_isolation(
        self,
    ) -> None:
        for label, orig, new in (
            ("condot_to_cosine", CondOTScheduler(), CosineScheduler()),
            ("custom_convex_to_condot", _CustomSmoothConvex(), CondOTScheduler()),
        ):
            for dev, backend in [("cpu", "aot_eager")] + (
                [("cuda", "inductor")] if torch.cuda.is_available() else []
            ):
                with self.subTest(label=label, device=dev, backend=backend):
                    st = ScheduleTransformedModel(_XPlusT(), orig, new)
                    x = torch.tensor([[0.3]], dtype=torch.float32, device=dev)
                    r_e = torch.tensor(
                        [1.0], dtype=torch.float32, device=dev, requires_grad=True
                    )
                    (g_e,) = torch.autograd.grad(st(x=x, t=r_e).sum(), (r_e,))
                    r_c = torch.tensor(
                        [1.0], dtype=torch.float32, device=dev, requires_grad=True
                    )
                    try:
                        fn = torch.compile(
                            lambda rr: st(x=x, t=rr),
                            backend=backend,
                            fullgraph=True,
                        )
                        (g_c,) = torch.autograd.grad(fn(r_c).sum(), (r_c,))
                    finally:
                        torch._dynamo.reset()
                    self.assertTrue(torch.isfinite(g_c).all())
                    torch.testing.assert_close(g_c, g_e, rtol=1e-5, atol=1e-5)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for new_name, new_s in (
                ("LinearVP", LinearVPScheduler()),
                ("CondOT", CondOTScheduler()),
                ("Cosine", CosineScheduler()),
            ):
                with self.subTest(device=dev, case=f"vp0_to_{new_name}_r_zero"):
                    st0 = ScheduleTransformedModel(
                        _XPlusT(), VPScheduler(0.0, 20.0), new_s
                    )
                    x2 = torch.full((2, 1), 0.3, dtype=torch.float64, device=dev)
                    r2 = torch.tensor(
                        [0.0, 0.5],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    y2 = st0(x=x2, t=r2)
                    (g2,) = torch.autograd.grad(y2[1].sum(), (r2,))
                    self.assertEqual(g2[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(g2).all())

            for orig_name, orig_s in (
                ("CondOT", CondOTScheduler()),
                ("Poly2", PolynomialConvexScheduler(2.0)),
            ):
                with self.subTest(device=dev, case=f"{orig_name}_to_lvp_broadcast_x"):
                    st_b = ScheduleTransformedModel(
                        _XPlusT(), orig_s, LinearVPScheduler()
                    )
                    x0 = torch.tensor(
                        [[0.3]],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    r_b = torch.tensor(
                        [1.0, 0.5],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    y_b = st_b(x=x0.expand(2, 1), t=r_b)
                    gx0, grb = torch.autograd.grad(y_b[1].sum(), (x0, r_b))
                    self.assertTrue(torch.isfinite(gx0).all())
                    self.assertTrue(torch.isfinite(grb).all())
                    self.assertEqual(grb[0].item(), 0.0)

    def test_empty_batch_multidim_t_and_vp0_linearvp_r_one_isolation(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            st_c = ScheduleTransformedModel(
                _XPlusT(), CondOTScheduler(), CosineScheduler()
            )
            with self.subTest(device=dev, case="empty_batch"):
                out_e = st_c(
                    x=torch.empty((0, 4), device=dev),
                    t=torch.empty((0,), device=dev),
                )
                self.assertEqual(out_e.shape, (0, 4))

            for x_sh, t_sh in (((2, 3), (2, 1)), ((2, 3, 4), (2, 3))):
                with self.subTest(device=dev, x_sh=x_sh, t_sh=t_sh):
                    x_m = torch.ones(x_sh, device=dev, dtype=torch.float64)
                    t_m = torch.full(
                        t_sh, 0.5, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_m = st_c(x=x_m, t=t_m)
                    self.assertEqual(out_m.shape, x_sh)
                    (gt_m,) = torch.autograd.grad(out_m.sum(), (t_m,))
                    self.assertEqual(gt_m.shape, t_sh)
                    self.assertTrue(torch.isfinite(gt_m).all())

            with self.subTest(device=dev, case="vp0_to_linearvp_r_one_unselected"):
                st_vp0 = ScheduleTransformedModel(
                    _XPlusT(), VPScheduler(0.0, 20.0), LinearVPScheduler()
                )
                x2 = torch.full((2, 1), 0.3, dtype=torch.float64, device=dev)
                r2 = torch.tensor(
                    [1.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                y2 = st_vp0(x=x2, t=r2)
                (g2,) = torch.autograd.grad(y2[1].sum(), (r2,))
                self.assertEqual(g2[0].item(), 0.0)
                self.assertTrue(torch.isfinite(g2).all())

    def test_singular_endpoint_preserves_true_x_in_signs_and_cosine_unit_norm(
        self,
    ) -> None:
        class _LinearXModel(ModelWrapper):
            def __init__(self, scale: float, bias: float) -> None:
                super().__init__(torch.nn.Identity())
                self.scale = scale
                self.bias = bias

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return self.scale * x + self.bias + 0.0 * unsqueeze_to_match(t, x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x = torch.tensor([[0.5]], dtype=torch.float64, device=dev)
            r1 = torch.tensor([1.0], dtype=torch.float64, device=dev)
            r0 = torch.tensor([0.0], dtype=torch.float64, device=dev)

            # Cosine -> LinearVP at r = 1.0 has d_log_s_r == 0 identically: u(x,t)=0 -> 0.0?
            # Wait: 0 * inf = NaN when u=0, whereas u(x,t)=x-0.1 (>0) -> +inf and u(x,t)=-(x-0.1) -> -inf.
            for label, orig, new, r_val, scale, bias, exp_sign in (
                (
                    "vp0_lvp_x",
                    VPScheduler(0.0, 20.0),
                    LinearVPScheduler(),
                    r1,
                    1.0,
                    0.0,
                    1.0,
                ),
                (
                    "vp0_lvp_x_minus_01",
                    VPScheduler(0.0, 20.0),
                    LinearVPScheduler(),
                    r1,
                    1.0,
                    -0.1,
                    1.0,
                ),
                (
                    "condot_lvp_neg_x",
                    CondOTScheduler(),
                    LinearVPScheduler(),
                    r1,
                    -1.0,
                    0.0,
                    -1.0,
                ),
                (
                    "cosine_lvp_x_minus_01",
                    CosineScheduler(),
                    LinearVPScheduler(),
                    r1,
                    1.0,
                    -0.1,
                    1.0,
                ),
                (
                    "poly3_poly2_x_minus_01",
                    PolynomialConvexScheduler(3.0),
                    PolynomialConvexScheduler(2.0),
                    r0,
                    1.0,
                    -0.1,
                    1.0,
                ),
            ):
                with self.subTest(device=dev, case=label):
                    st = ScheduleTransformedModel(_LinearXModel(scale, bias), orig, new)
                    out = st(x=x, t=r_val)
                    self.assertTrue(torch.isinf(out).all())
                    self.assertEqual(math.copysign(1.0, out.item()), exp_sign)

    def test_polynomial_closed_forms_match_analytic_oracle_at_interior_r(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x = torch.tensor([[0.7, -0.4], [1.2, 0.3]], dtype=torch.float64, device=dev)
            r = torch.tensor([0.25, 0.75], dtype=torch.float64, device=dev)
            for orig, new in (
                (PolynomialConvexScheduler(2.0), CondOTScheduler()),
                (PolynomialConvexScheduler(3.0), PolynomialConvexScheduler(1.5)),
                (PolynomialConvexScheduler(2.0), CosineScheduler()),
                (PolynomialConvexScheduler(2.0), LinearVPScheduler()),
                (PolynomialConvexScheduler(2.0), VPScheduler(0.1, 20.0)),
                (PolynomialConvexScheduler(2.0), PolynomialConvexScheduler(4.0)),
                (PolynomialConvexScheduler(0.4), CosineScheduler()),
                (PolynomialConvexScheduler(0.75), CosineScheduler()),
            ):
                with self.subTest(
                    device=dev, orig=type(orig).__name__, new=type(new).__name__
                ):
                    st = ScheduleTransformedModel(_XPlusT(), orig, new)
                    actual = st(x=x, t=r)

                    r_req = r.detach().clone().requires_grad_(True)
                    nr = new(r_req)
                    snr_r = nr.alpha_t / nr.sigma_t
                    t_r = orig.snr_inverse(snr_r)
                    (dt_r,) = torch.autograd.grad(
                        t_r.sum(), (r_req,), retain_graph=True
                    )
                    ot = orig(t_r)
                    s_r = nr.sigma_t / ot.sigma_t
                    (ds_r,) = torch.autograd.grad(s_r.sum(), (r_req,))
                    dlog_s = unsqueeze_to_match(ds_r / s_r, x)
                    s_u = unsqueeze_to_match(s_r, x)
                    dt_u = unsqueeze_to_match(dt_r, x)
                    expected = dlog_s * x + s_u * dt_u * _XPlusT()(x=x / s_u, t=t_r)
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_inherited_polynomial_call_and_fp16_overflow_preserved(self) -> None:
        class _SamePoly(PolynomialConvexScheduler):
            pass

        class _CustomQuadConvex(ConvexScheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    alpha_t=t * t,
                    sigma_t=1.0 - t * t,
                    d_alpha_t=2.0 * t,
                    d_sigma_t=-2.0 * t,
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                return torch.sqrt(kappa)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x = torch.full((2, 1), 0.3, dtype=torch.float64, device=dev)
            r = torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev)
            for n_orig, m_new in ((2.0, 2.0), (3.0, 2.0), (2.0, 3.0)):
                with self.subTest(device=dev, n_orig=n_orig, m_new=m_new):
                    ref = ScheduleTransformedModel(
                        _XPlusT(),
                        PolynomialConvexScheduler(n_orig),
                        PolynomialConvexScheduler(m_new),
                    )
                    sub = ScheduleTransformedModel(
                        _XPlusT(),
                        PolynomialConvexScheduler(n_orig),
                        _SamePoly(m_new),
                    )
                    torch.testing.assert_close(
                        sub(x=x, t=r), ref(x=x, t=r), rtol=0.0, atol=0.0, equal_nan=True
                    )

            with self.subTest(device=dev, case="custom_zero_dkappa_returns_nan"):
                st_unk = ScheduleTransformedModel(
                    _XPlusT(), PolynomialConvexScheduler(2.0), _CustomQuadConvex()
                )
                out_unk = st_unk(x=x, t=r)
                self.assertTrue(torch.isnan(out_unk[0]).all())
                self.assertTrue(torch.isfinite(out_unk[1]).all())

            with self.subTest(device=dev, case="fp16_overflow_preserved"):
                st_ov = ScheduleTransformedModel(
                    _XPlusT(), CosineScheduler(), CondOTScheduler()
                )
                out_ov = st_ov(
                    x=torch.tensor([[60000.0]], dtype=torch.float16, device=dev),
                    t=torch.tensor([0.5], dtype=torch.float16, device=dev),
                )
                self.assertTrue(torch.isposinf(out_ov).all())

    def test_r3_all_builtin_pairs_unselected_endpoints_custom_id_and_bf16_linear(
        self,
    ) -> None:
        """Verify zero unselected-endpoint grad leaks across all 64 built-in pairs, same-instance custom identity, and BF16 Linear + FP32 t."""
        from flow_matching.path.scheduler import ConvexScheduler, SchedulerOutput

        class _SimpleVel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return 0.5 * x + 0.1 * t.reshape(-1, 1)

        class _QuadCustom(ConvexScheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    alpha_t=t * t,
                    sigma_t=1.0 - t * t,
                    d_alpha_t=2.0 * t,
                    d_sigma_t=-2.0 * t,
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                return torch.sqrt(kappa)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            scheds = [
                ("CondOT", CondOTScheduler()),
                ("Poly05", PolynomialConvexScheduler(0.5)),
                ("Poly2", PolynomialConvexScheduler(2.0)),
                ("Cosine", CosineScheduler()),
                ("LinearVP", LinearVPScheduler()),
                ("VP_def", VPScheduler(0.1, 20.0)),
                ("VP_0", VPScheduler(0.0, 20.0)),
                ("VP_dec", VPScheduler(20.0, 0.1)),
            ]
            for n1, s1 in scheds:
                for n2, s2 in scheds:
                    with self.subTest(device=dev, pair=f"{n1}->{n2}"):
                        stm = ScheduleTransformedModel(_SimpleVel(), s1, s2)
                        t = torch.tensor(
                            [0.0, 0.5, 1.0],
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        x = torch.ones(
                            (3, 2),
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        out = stm(x=x, t=t)
                        self.assertTrue(torch.isfinite(out[1]).all())
                        gx, gt = torch.autograd.grad(out[1].sum(), (x, t))
                        self.assertTrue(torch.isfinite(gx).all())
                        self.assertTrue(torch.isfinite(gt).all())
                        self.assertEqual(gt[0].item(), 0.0)
                        self.assertEqual(gt[2].item(), 0.0)

            with self.subTest(device=dev, case="same_instance_custom_identity"):
                q = _QuadCustom()
                stm_q = ScheduleTransformedModel(_SimpleVel(), q, q)
                t_q = torch.tensor(
                    [0.0, 0.5, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                x_q = torch.ones(
                    (3, 2), device=dev, dtype=torch.float64, requires_grad=True
                )
                out_q = stm_q(x=x_q, t=t_q)
                self.assertTrue(torch.isfinite(out_q).all())
                torch.testing.assert_close(
                    out_q, _SimpleVel()(x=x_q, t=t_q), rtol=1e-12, atol=1e-12
                )
                (gt_q,) = torch.autograd.grad(out_q[1].sum(), (t_q,))
                self.assertTrue(torch.isfinite(gt_q).all())

            with self.subTest(
                device=dev, case="uniform_dtype_and_identity_passthrough"
            ):
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    lin_bf = torch.nn.Linear(
                        4, 4, bias=False, device=dev, dtype=torch.bfloat16
                    )

                class _LinModel(ModelWrapper):
                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return self.model(x)

                xb = torch.ones((2, 4), device=dev, dtype=torch.bfloat16)
                for sched_new in (CondOTScheduler(), PolynomialConvexScheduler(2.0)):
                    stm_u = ScheduleTransformedModel(
                        _LinModel(lin_bf), CondOTScheduler(), sched_new
                    )
                    ou = stm_u(
                        x=xb,
                        t=torch.tensor([0.25, 0.5], device=dev, dtype=torch.float32),
                    )
                    self.assertEqual(ou.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(ou).all())

                class _ConstNegZero(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return torch.full_like(x, -0.0)

                m_id_nz = ScheduleTransformedModel(
                    _ConstNegZero(), CondOTScheduler(), CondOTScheduler()
                )
                out_inf = m_id_nz(
                    x=torch.tensor([[float("inf"), float("-inf")]], device=dev),
                    t=torch.tensor([0.5], device=dev),
                )
                self.assertTrue(torch.isfinite(out_inf).all())
                self.assertTrue(
                    torch.equal(
                        out_inf.signbit(),
                        torch.ones_like(out_inf, dtype=torch.bool),
                    )
                )

                # Constant model under identity keeps zero x-grad for ODESolver exact_divergence
                from flow_matching.solver import ODESolver

                class _ConstOnes(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return torch.ones_like(x)

                sol_id = ODESolver(
                    ScheduleTransformedModel(
                        _ConstOnes(), CondOTScheduler(), CondOTScheduler()
                    )
                )
                x_c = torch.ones((2, 1), device=dev, dtype=torch.float64)
                lp_fn = lambda z: -0.5 * z.square().sum(dim=1)
                yf, lpf = sol_id.sample(
                    x_c,
                    step_size=0.5,
                    method="euler",
                    log_p0=lp_fn,
                    exact_divergence=True,
                )
                xb_o, lpb = sol_id.compute_likelihood(
                    x_c,
                    log_p0=lp_fn,
                    step_size=0.5,
                    method="euler",
                    exact_divergence=True,
                )
                torch.testing.assert_close(
                    yf, torch.full_like(x_c, 2.0), rtol=0.0, atol=1e-12
                )
                torch.testing.assert_close(
                    lpf,
                    torch.full((2,), -0.5, device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    xb_o, torch.zeros_like(x_c), rtol=0.0, atol=1e-12
                )
                torch.testing.assert_close(
                    lpb,
                    torch.zeros((2,), device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

                # Trainable constant (param-dependent, x-independent) also keeps zero x-grad
                # AND exact parameter gradients in ODESolver exact_divergence!
                class _ParamConst(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())
                        self.bias = torch.nn.Parameter(
                            torch.tensor(1.0, device=dev, dtype=torch.float64)
                        )

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return self.bias.expand_as(x)

                pm = _ParamConst()
                sol_p = ODESolver(
                    ScheduleTransformedModel(pm, CondOTScheduler(), CondOTScheduler())
                )
                yf_p, lpf_p = sol_p.sample(
                    x_c,
                    step_size=0.5,
                    method="euler",
                    enable_grad=True,
                    log_p0=lp_fn,
                    exact_divergence=True,
                )
                (gb_f,) = torch.autograd.grad(yf_p.sum(), (pm.bias,))
                torch.testing.assert_close(gb_f.item(), 2.0, rtol=0.0, atol=1e-12)
                xb_p, lpb_p = sol_p.compute_likelihood(
                    x_c,
                    log_p0=lp_fn,
                    step_size=0.5,
                    method="euler",
                    enable_grad=True,
                    exact_divergence=True,
                )
                (gb_b,) = torch.autograd.grad(xb_p.sum(), (pm.bias,))
                torch.testing.assert_close(gb_b.item(), -2.0, rtol=0.0, atol=1e-12)

                # Narrow model output (B, 1) broadcasts to x shape (B, 3) regardless of x.requires_grad
                class _NarrowModel(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return torch.ones_like(x[:, :1])

                stm_nar = ScheduleTransformedModel(
                    _NarrowModel(), CondOTScheduler(), CondOTScheduler()
                )
                for rg in (False, True):
                    x_n = torch.zeros((2, 3), device=dev, requires_grad=rg)
                    out_n = stm_nar(x=x_n, t=torch.tensor([0.5, 0.5], device=dev))
                    self.assertEqual(tuple(out_n.shape), (2, 3))

            # 4. LinearVP -> VP(b>0) stays smooth and finite at r = 1.0 (value, grad, and RK4),
            #    and declining-VP disc <= 0 guards isolate unselected out-of-domain rows
            with self.subTest(
                device=dev, case="linear_vp_to_vp_r1_and_declining_vp_disc_nonpos"
            ):
                from flow_matching.solver import ODESolver

                for b_v, big_b_v in ((2.0, 2.0), (0.1, 20.0), (20.0, 0.1)):
                    vp_s = VPScheduler(b_v, big_b_v)
                    stm_lv = ScheduleTransformedModel(
                        _SimpleVel(), LinearVPScheduler(), vp_s
                    )
                    r1 = torch.tensor(
                        [1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    x1 = torch.tensor([[0.3, 0.3]], device=dev, dtype=torch.float64)
                    y1 = stm_lv(x=x1, t=r1)
                    torch.testing.assert_close(
                        y1,
                        torch.full(
                            (1, 2),
                            0.25 * 0.5 * b_v,
                            device=dev,
                            dtype=torch.float64,
                        ),
                        rtol=1e-10,
                        atol=1e-10,
                    )
                    (gr1,) = torch.autograd.grad(y1.sum(), (r1,))
                    self.assertTrue(torch.isfinite(gr1).all())

                stm_rk4 = ScheduleTransformedModel(
                    _SimpleVel(), LinearVPScheduler(), VPScheduler(0.1, 20.0)
                )
                y_rk4 = ODESolver(stm_rk4).sample(
                    torch.tensor([[0.3, -0.4]], device=dev, dtype=torch.float64),
                    step_size=0.25,
                    method="rk4",
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64),
                )
                self.assertTrue(torch.isfinite(y_rk4).all())

                stm_d1 = ScheduleTransformedModel(
                    _SimpleVel(), VPScheduler(20.0, 0.1), VPScheduler(0.1, 25.0)
                )
                t_d1 = torch.tensor(
                    [0.0, 0.5, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                x_d1 = torch.ones((3, 2), device=dev, dtype=torch.float64)
                out_d1 = stm_d1(x=x_d1, t=t_d1)
                (gt_d1,) = torch.autograd.grad(out_d1[1].sum(), (t_d1,))
                self.assertEqual(gt_d1[0].item(), 0.0)
                self.assertTrue(torch.isfinite(gt_d1).all())

                stm_d2 = ScheduleTransformedModel(
                    _SimpleVel(), VPScheduler(20.0, 0.1), CondOTScheduler()
                )
                t_d2 = torch.tensor(
                    [0.001, 0.5, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_d2 = stm_d2(x=x_d1, t=t_d2)
                (gt_d2,) = torch.autograd.grad(out_d2[1].sum(), (t_d2,))
                self.assertEqual(gt_d2[0].item(), 0.0)
                self.assertTrue(torch.isfinite(gt_d2).all())

    def test_r4_reassignment_vp_scale_declining_large_T_and_r1_limits(self) -> None:
        """Verify scheduler reassignment (incl. nn.Module), disparate/extreme/declining VP, large-T Poly->VP, and r=1 limits."""

        class _ModuleCosineScheduler(CosineScheduler, torch.nn.Module):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)
                CosineScheduler.__init__(self)

        def _poly2_to_cosine_oracle(x_val: float, r_val: float) -> float:
            # Independent closed-form oracle for Poly(2) -> Cosine with u_orig = 1:
            # a = sin(pi*r/2), b = cos(pi*r/2), s = a + b,
            # u_bar = (pi*(b - a)/(2*s))*x + pi/(4*s*sqrt(a/s)).
            a = math.sin(0.5 * math.pi * r_val)
            b = math.cos(0.5 * math.pi * r_val)
            s = a + b
            return (0.5 * math.pi * (b - a) / s) * x_val + (
                0.25 * math.pi / (s * math.sqrt(a / s))
            )

        def _condot_to_cosine_oracle(x_val: float, r_val: float) -> float:
            # Independent closed-form oracle for CondOT -> Cosine with u_orig = 1:
            # d_log_s = pi*(b - a)/(2*s), s*dt = pi/(2*s).
            a = math.sin(0.5 * math.pi * r_val)
            b = math.cos(0.5 * math.pi * r_val)
            s = a + b
            return (0.5 * math.pi * (b - a) / s) * x_val + (0.5 * math.pi / s)

        parts = torch.__version__.split("+", 1)[0].split(".")
        torch_mm = (
            (int(parts[0]), int(parts[1]))
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit()
            else (0, 0)
        )

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Reassigning original_scheduler / new_scheduler (including nn.Module
            #    subclasses) refreshes cached tags in eager, pickle/deepcopy, and compile.
            with self.subTest(device=dev, case="scheduler_reassignment_and_pickle"):
                x = torch.tensor([[1.0], [2.0]], device=dev, dtype=torch.float64)
                r = torch.tensor([0.25, 0.75], device=dev, dtype=torch.float64)
                m = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    PolynomialConvexScheduler(2.0),
                    CondOTScheduler(),
                )
                # Poly(2) -> Cosine verified against independent analytical oracle
                m.new_scheduler = CosineScheduler()
                exp_cos = torch.tensor(
                    [
                        [_poly2_to_cosine_oracle(1.0, 0.25)],
                        [_poly2_to_cosine_oracle(2.0, 0.75)],
                    ],
                    device=dev,
                    dtype=torch.float64,
                )
                torch.testing.assert_close(m(x, r), exp_cos, rtol=0.0, atol=1e-12)

                # Poly(2) -> Poly(4) at r = 0.25 has exact velocity dt/dr = 2*r = 0.5
                # and d/dr = 2.0 (stale CondOT tag gave 1.0 and -2.0).
                m.new_scheduler = PolynomialConvexScheduler(4.0)
                r_g = torch.tensor(
                    [0.25], device=dev, dtype=torch.float64, requires_grad=True
                )
                y_p4 = m(torch.ones((1, 1), device=dev, dtype=torch.float64), r_g)
                torch.testing.assert_close(y_p4.item(), 0.5, rtol=0.0, atol=1e-12)
                (gr_p4,) = torch.autograd.grad(y_p4.sum(), (r_g,))
                torch.testing.assert_close(gr_p4.item(), 2.0, rtol=0.0, atol=1e-12)

                # Switching back to CondOT must not read nonexistent .n attribute
                m.new_scheduler = CondOTScheduler()
                torch.testing.assert_close(
                    m(x, r),
                    torch.tensor(
                        [[0.5 / math.sqrt(0.25)], [0.5 / math.sqrt(0.75)]],
                        device=dev,
                        dtype=torch.float64,
                    ),
                    rtol=0.0,
                    atol=1e-12,
                )

                # nn.Module-valued custom scheduler assignment & roundtrip back to plain
                s_mod = _ModuleCosineScheduler()
                m_mod = ScheduleTransformedModel(
                    _R4ConstModel(1.0), CondOTScheduler(), CondOTScheduler()
                )
                m_mod.new_scheduler = s_mod
                self.assertIs(m_mod.new_scheduler, s_mod)
                self.assertIn("new_scheduler", m_mod._modules)
                exp_mod = torch.tensor(
                    [
                        [_condot_to_cosine_oracle(1.0, 0.25)],
                        [_condot_to_cosine_oracle(2.0, 0.75)],
                    ],
                    device=dev,
                    dtype=torch.float64,
                )
                torch.testing.assert_close(m_mod(x, r), exp_mod, rtol=0.0, atol=1e-12)
                m_mod.new_scheduler = CondOTScheduler()
                self.assertNotIn("new_scheduler", m_mod._modules)
                torch.testing.assert_close(
                    m_mod(x, r),
                    torch.ones((2, 1), device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

                # Switching original_scheduler validates snr_inverse & refreshes tags.
                with self.assertRaises(AssertionError):
                    m.original_scheduler = object()  # type: ignore[assignment]
                m.original_scheduler = CondOTScheduler()
                m.new_scheduler = PolynomialConvexScheduler(2.0)
                torch.testing.assert_close(
                    m(x, r),
                    torch.tensor([[0.5], [1.5]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

                # Pickle, deepcopy, and legacy pickle state restoration (via super().__setstate__)
                for m_copy in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
                    torch.testing.assert_close(
                        m_copy(x, r),
                        torch.tensor([[0.5], [1.5]], device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )
                legacy_m = ScheduleTransformedModel.__new__(ScheduleTransformedModel)
                legacy_state = {
                    k: v
                    for k, v in m.__dict__.items()
                    if not k.startswith(("_orig", "_new", "_uses", "_vp_"))
                }
                legacy_state["original_scheduler"] = PolynomialConvexScheduler(2.0)
                legacy_state["new_scheduler"] = PolynomialConvexScheduler(4.0)
                legacy_m.__setstate__(legacy_state)
                torch.testing.assert_close(
                    legacy_m(x, r),
                    torch.tensor([[0.5], [1.5]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

                # Compiled reassignment: PyTorch >= 2.4 tracks nn.Module attribute
                # mutation automatically; PyTorch 2.1-2.3 requires a dynamo reset.
                orig_saved = _R4_GLOBAL_STM.original_scheduler
                new_saved = _R4_GLOBAL_STM.new_scheduler
                try:
                    _R4_GLOBAL_STM.original_scheduler = PolynomialConvexScheduler(2.0)
                    _R4_GLOBAL_STM.new_scheduler = CondOTScheduler()
                    c_stm = torch.compile(
                        _r4_call_global_stm, backend="aot_eager", fullgraph=True
                    )
                    x1 = torch.ones((1, 1), device=dev, dtype=torch.float64)
                    r25 = torch.tensor([0.25], device=dev, dtype=torch.float64)
                    torch.testing.assert_close(
                        c_stm(x1, r25).item(), 1.0, rtol=0.0, atol=1e-12
                    )
                    _R4_GLOBAL_STM.new_scheduler = PolynomialConvexScheduler(4.0)
                    if torch_mm < (2, 4):
                        torch._dynamo.reset()
                    torch.testing.assert_close(
                        c_stm(x1, r25).item(), 0.5, rtol=0.0, atol=1e-12
                    )
                    _R4_GLOBAL_STM.new_scheduler = CosineScheduler()
                    if torch_mm < (2, 4):
                        torch._dynamo.reset()
                    torch.testing.assert_close(
                        c_stm(x1, r25).item(),
                        _poly2_to_cosine_oracle(1.0, 0.25),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    _R4_GLOBAL_STM.original_scheduler = CondOTScheduler()
                    _R4_GLOBAL_STM.new_scheduler = PolynomialConvexScheduler(2.0)
                    if torch_mm < (2, 4):
                        torch._dynamo.reset()
                    torch.testing.assert_close(
                        c_stm(x1, r25).item(), 0.5, rtol=0.0, atol=1e-12
                    )
                finally:
                    _R4_GLOBAL_STM.original_scheduler = orig_saved
                    _R4_GLOBAL_STM.new_scheduler = new_saved
                    torch._dynamo.reset()

            # 2. Declining VP -> VP r = 0 cancellation: VP(2, 2^-30) -> VP(1, 1 + 2^-30)
            #    has exact disc(0) = e^2, dt/dr = (1 + e) / e = 1 + 2^30 = 1073741825.0.
            with self.subTest(device=dev, case="declining_vp_r0_cancellation"):
                eps = 2.0**-30
                stm_dec = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(2.0, eps),
                    VPScheduler(1.0, 1.0 + eps),
                )
                r_dec = torch.tensor(
                    [0.0, eps * eps],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_dec = stm_dec(
                    torch.zeros((2, 1), device=dev, dtype=torch.float64), r_dec
                )
                torch.testing.assert_close(
                    out_dec[0].item(), 1073741825.0, rtol=1e-12, atol=0.0
                )
                self.assertTrue(torch.isfinite(out_dec).all())
                (gr_dec,) = torch.autograd.grad(out_dec.sum(), (r_dec,))
                self.assertTrue(torch.isfinite(gr_dec).all())

            # 3. Scale-invariant VP -> VP (1e-180, 1.0, 1e155), constant tiny VP,
            #    and disparate finite betas VP(1, 1e200) / VP(1e-100, 1e80) at r = 1.
            with self.subTest(device=dev, case="scale_invariant_and_disparate_vp"):
                exp_dt = 2.25 / math.sqrt(2.875)
                exp_t_r = 2.0 - math.sqrt(2.875)
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float64)
                r5 = torch.tensor([0.5], device=dev, dtype=torch.float64)
                for k in (1e-180, 1.0, 1e155):
                    stm_u1 = ScheduleTransformedModel(
                        _R4ConstModel(1.0),
                        VPScheduler(k, 2.0 * k),
                        VPScheduler(1.5 * k, 3.0 * k),
                    )
                    torch.testing.assert_close(
                        stm_u1(x0, r5).item(), exp_dt, rtol=1e-12, atol=0.0
                    )
                    stm_ut = ScheduleTransformedModel(
                        _R4TimeModel(),
                        VPScheduler(k, 2.0 * k),
                        VPScheduler(1.5 * k, 3.0 * k),
                    )
                    torch.testing.assert_close(
                        stm_ut(x0, r5).item(), exp_dt * exp_t_r, rtol=1e-12, atol=0.0
                    )
                stm_const_tiny = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-200, 1e-200),
                    VPScheduler(5e-201, 5e-201),
                )
                torch.testing.assert_close(
                    stm_const_tiny(x0, r5).item(), 0.5, rtol=1e-12, atol=0.0
                )
                # Disparate finite betas where (b_o / scale)^2 underflows float64:
                # VP(1, 1e200) -> VP(2, 3) / LinearVP / CondOT and VP(1e-100, 1e80) -> VP(2e-100, 1e80)
                x2 = torch.zeros((2, 1), device=dev, dtype=torch.float64)
                for big_B in (1e155, 1e161, 1e200, 1e307):
                    r_75_1 = torch.tensor(
                        [0.75, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_disp_vp = ScheduleTransformedModel(
                        _R4ConstModel(1.0),
                        VPScheduler(1.0, big_B),
                        VPScheduler(2.0, 3.0),
                    )(x2, r_75_1)
                    torch.testing.assert_close(
                        out_disp_vp[1].item(), 2.0, rtol=1e-12, atol=0.0
                    )
                    self.assertTrue(torch.isfinite(out_disp_vp).all())
                    if big_B <= 1e305:
                        # Exact endpoint oracle: d^2t/dr^2 = [(b_n - B_n) + (B_o - b_o)*(b_n/b_o)^2] / b_o
                        (gr_disp,) = torch.autograd.grad(out_disp_vp.sum(), (r_75_1,))
                        self.assertTrue(torch.isfinite(gr_disp).all())
                        torch.testing.assert_close(
                            gr_disp[1].item(), 4.0 * big_B, rtol=1e-12, atol=0.0
                        )

                r_lvp_d = torch.tensor(
                    [0.75, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                out_disp_lvp = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1.0, 1e155),
                    LinearVPScheduler(),
                )(x2, r_lvp_d)
                torch.testing.assert_close(
                    out_disp_lvp[1].item(), 2.0, rtol=1e-12, atol=0.0
                )
                (gr_disp_lvp,) = torch.autograd.grad(out_disp_lvp.sum(), (r_lvp_d,))
                torch.testing.assert_close(
                    gr_disp_lvp[1].item(), 4e155, rtol=1e-12, atol=0.0
                )
                # Extreme B_o / b_o exceeding float64 max: VP(0.1, 2e307) -> VP(0.2, 0.3) and LinearVP
                r_ext = torch.tensor([0.75, 1.0], device=dev, dtype=torch.float64)
                out_ext_vp = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(0.1, 2e307),
                    VPScheduler(0.2, 0.3),
                )(x2, r_ext)
                exp_ext_vp_0 = 0.225 / (math.sqrt(2.0 * 0.053125) * math.sqrt(2e307))
                torch.testing.assert_close(
                    out_ext_vp[0].item(), exp_ext_vp_0, rtol=1e-12, atol=0.0
                )
                torch.testing.assert_close(
                    out_ext_vp[1].item(), 2.0, rtol=1e-12, atol=0.0
                )
                out_ext_lvp = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(0.1, 2e307),
                    LinearVPScheduler(),
                )(x2, r_ext)
                T_lvp_75 = -2.0 * math.log(0.75)
                exp_ext_lvp_0 = (2.0 / 0.75) / (
                    math.sqrt(2.0 * T_lvp_75) * math.sqrt(2e307)
                )
                torch.testing.assert_close(
                    out_ext_lvp[0].item(), exp_ext_lvp_0, rtol=1e-12, atol=0.0
                )
                torch.testing.assert_close(
                    out_ext_lvp[1].item(), 20.0, rtol=1e-12, atol=0.0
                )
                # Extreme disparate scales where s_n / b_o or T / b overflows float64,
                # declining VP Fraction overflow, b_o == b_n == 0 extreme ratio, and
                # finite r = 1.0 derivative when B_o / b_o > float64 max.
                out_160 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-160, 1e160),
                    VPScheduler(2e-160, 1e160),
                )(x2, r_ext)
                torch.testing.assert_close(
                    out_160[:, 0],
                    torch.tensor([1.0, 2.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=0.0,
                )
                stm_120 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-120, 1e200),
                    VPScheduler(1e200, 1e200),
                )
                r5_g = torch.tensor(
                    [0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                out_120 = stm_120(x0, r5_g)
                torch.testing.assert_close(out_120.item(), 1.0, rtol=1e-12, atol=0.0)
                (g_120,) = torch.autograd.grad(out_120.sum(), (r5_g,))
                torch.testing.assert_close(g_120.item(), 1.0, rtol=1e-12, atol=0.0)
                out_120_r1 = stm_120(
                    x0, torch.tensor([1.0], device=dev, dtype=torch.float64)
                )
                self.assertEqual(out_120_r1.item(), float("inf"))
                out_250 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-200, 1e250),
                    CondOTScheduler(),
                )(x0, r5)
                exp_250 = (math.hypot(0.5, 0.5) * 4.0) / (
                    math.sqrt(2.0 * math.log(2.0)) * 1e125
                )
                torch.testing.assert_close(
                    out_250.item(), exp_250, rtol=1e-12, atol=0.0
                )

                # Finite r = 1.0 derivative when (B_o - b_o) / b_o > float64 max
                r_g307 = torch.tensor(
                    [1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                out_g307 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(0.1, 2e307),
                    VPScheduler(1e-10, 1e-10),
                )(x0, r_g307)
                (g307,) = torch.autograd.grad(out_g307.sum(), (r_g307,))
                torch.testing.assert_close(g307.item(), 2e290, rtol=1e-12, atol=0.0)

                # Declining VP Fraction overflow must not raise OverflowError in __init__/forward
                stm_ovf = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1.0, 0.0),
                    VPScheduler(1e308, 1e308),
                )
                out_ovf_1 = stm_ovf(
                    x0, torch.tensor([1.0], device=dev, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    out_ovf_1.item(), 1e308, rtol=1e-12, atol=0.0
                )

                # b_o == b_n == 0 extreme B_n / B_o > float64 max avoids sqrt(B_n / B_o) overflow
                out_b0 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(0.0, 1e-200),
                    VPScheduler(0.0, 1e200),
                )(x0, r5)
                torch.testing.assert_close(out_b0.item(), 1e200, rtol=1e-12, atol=0.0)
                # Disparate new betas (s_n / s_o overflow or b_n / s_n underflow) keep exact b_n / b_o at r = 1.0
                r1_only = torch.tensor([1.0], device=dev, dtype=torch.float64)
                out_dn1 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-5, 1e-3),
                    VPScheduler(2e-5, 1e307),
                )(x0, r1_only)
                torch.testing.assert_close(out_dn1.item(), 2.0, rtol=1e-12, atol=0.0)
                out_dn2 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-150, 1e-100),
                    VPScheduler(1e-150, 1e180),
                )(x0, r1_only)
                torch.testing.assert_close(out_dn2.item(), 1.0, rtol=1e-12, atol=0.0)
                # VP(2000, 2000) -> LinearVP at subnormal r = 1e-310 must stay finite (1e307, not inf)
                out_310 = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(2000.0, 2000.0),
                    LinearVPScheduler(),
                )(x0, torch.tensor([1e-310], device=dev, dtype=torch.float64))
                torch.testing.assert_close(out_310.item(), 1e307, rtol=1e-12, atol=0.0)

                # Direct in-place beta_max mutation on declining VP before fullgraph compile
                # must stay Dynamo-traceable without hitting Fraction on PyTorch 2.1.2-2.16.
                vp_mut = VPScheduler(2.0, 0.5)
                stm_mut = ScheduleTransformedModel(
                    _R4ConstModel(1.0), vp_mut, VPScheduler(1.0, 1.0)
                )
                vp_mut.beta_max = 0.25
                r_mut = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float64)
                torch.testing.assert_close(
                    stm_mut(x2, r_mut)[:, 0],
                    torch.tensor(
                        [1.0 / math.sqrt(2.25), 0.5], device=dev, dtype=torch.float64
                    ),
                    rtol=1e-12,
                    atol=1e-12,
                )
                try:
                    c_mut = torch.compile(
                        lambda x_i, r_i: stm_mut(x_i, r_i),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    torch.testing.assert_close(
                        c_mut(x2, r_mut)[:, 0],
                        torch.tensor(
                            [1.0 / math.sqrt(2.25), 0.5],
                            device=dev,
                            dtype=torch.float64,
                        ),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                finally:
                    torch._dynamo.reset()
                # Direct mutation with tiny beta_max = 1e-18 matches fresh construction
                # in both eager and fullgraph compile (exact Shewchuk expansion sum).
                for b_o_m, new_vp_m, exp_r0 in (
                    (1.0, VPScheduler(0.5, 0.5), 5e8),
                    (1.0, VPScheduler(1e-18, 1.0), 1e18),
                    (3.0, VPScheduler(1.0, 2.0), 2.0 / math.sqrt(3e-18)),
                ):
                    vp_tiny = VPScheduler(b_o_m, 0.25)
                    stm_tiny = ScheduleTransformedModel(
                        _R4ConstModel(1.0), vp_tiny, new_vp_m
                    )
                    vp_tiny.beta_max = 1e-18
                    if b_o_m == 3.0:
                        new_vp_m.beta_max = 2  # type: ignore[assignment]
                    r0_m = torch.tensor([0.0], device=dev, dtype=torch.float64)
                    torch.testing.assert_close(
                        stm_tiny(x0, r0_m).item(), exp_r0, rtol=1e-12, atol=0.0
                    )
                    try:
                        c_tiny = torch.compile(
                            lambda x_i, r_i: stm_tiny(x_i, r_i),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        torch.testing.assert_close(
                            c_tiny(x0, r0_m).item(), exp_r0, rtol=1e-12, atol=0.0
                        )
                    finally:
                        torch._dynamo.reset()
                # Eager coverage for extreme declining-VP mutation overflow and ratio = inf
                vp_ovf_m = VPScheduler(1e-160, 0.5e-160)
                stm_ovf_m = ScheduleTransformedModel(
                    _R4ConstModel(1.0), vp_ovf_m, VPScheduler(1e160, 1e160)
                )
                vp_ovf_m.beta_max = 0.25e-160
                self.assertEqual(
                    stm_ovf_m(
                        x0, torch.tensor([1.0], device=dev, dtype=torch.float64)
                    ).item(),
                    float("inf"),
                )
                # Warm compiled VP beta reassignment (B = 5 -> 7 -> 9) triggers SymFloat
                # recompilation on PyTorch 2.16 and must stay fullgraph-traceable.
                for orig_s_sym, new_fn_sym in (
                    (VPScheduler(0.1, 20.0), lambda bv: VPScheduler(1.0, bv)),
                    (VPScheduler(0.0, 20.0), lambda bv: VPScheduler(0.0, bv)),
                    (VPScheduler(1.0, 1e200), lambda bv: VPScheduler(2.0, bv)),
                    (VPScheduler(20.0, 0.1), lambda bv: VPScheduler(1.0, bv)),
                ):
                    stm_sym = ScheduleTransformedModel(
                        _R4ConstModel(1.0), orig_s_sym, new_fn_sym(5.0)
                    )
                    try:
                        c_sym = torch.compile(
                            lambda xi, ri, m=stm_sym: m(xi, ri),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        r_sym = torch.tensor(
                            [0.25, 0.75], device=dev, dtype=torch.float64
                        )
                        for b_max_new in (5.0, 7.0, 9.0):
                            stm_sym.new_scheduler = new_fn_sym(b_max_new)
                            if torch_mm < (2, 4):
                                torch._dynamo.reset()
                            torch.testing.assert_close(
                                c_sym(x2, r_sym),
                                stm_sym(x2, r_sym),
                                rtol=1e-12,
                                atol=1e-12,
                            )
                    finally:
                        torch._dynamo.reset()
                out_disp_ot = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1.0, 1e200),
                    CondOTScheduler(),
                )(x2, torch.tensor([0.75, 1.0], device=dev, dtype=torch.float64))
                torch.testing.assert_close(
                    out_disp_ot[1].item(), 0.0, rtol=0.0, atol=1e-12
                )
                out_disp_small = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e-100, 1e80),
                    VPScheduler(2e-100, 1e80),
                )(x2, torch.tensor([0.75, 1.0], device=dev, dtype=torch.float64))
                torch.testing.assert_close(
                    out_disp_small[1].item(), 2.0, rtol=1e-12, atol=0.0
                )

                # VP(1e155, 2e155) -> CondOT also avoids b^2 overflow
                stm_vp_ot = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    VPScheduler(1e155, 2e155),
                    CondOTScheduler(),
                )
                out_vp_ot = stm_vp_ot(x0, r5)
                self.assertTrue(torch.isfinite(out_vp_ot).all())
                self.assertGreater(out_vp_ot.item(), 0.0)

            # 4. Large-T Poly(n) -> VP: Poly(128) -> VP(2048, 2048) at r = 0.25 has
            #    T = 1536, t_r = exp(-6), dt/dr = 8 * exp(-6) (no alpha_r -> 0 NaN).
            with self.subTest(device=dev, case="poly_to_large_T_vp_log_space"):
                stm_pvp = ScheduleTransformedModel(
                    _R4ConstModel(1.0),
                    PolynomialConvexScheduler(128.0),
                    VPScheduler(2048.0, 2048.0),
                )
                r_pvp = torch.tensor(
                    [1.0 - 1450.0 / 2048.0, 0.25, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_pvp = stm_pvp(
                    torch.zeros((3, 1), device=dev, dtype=torch.float64), r_pvp
                )
                torch.testing.assert_close(
                    out_pvp[1].item(), 8.0 * math.exp(-6.0), rtol=1e-12, atol=0.0
                )
                # Exact log1p(exp(-log_ratio)) (no softplus threshold=20 jump at T = 40.1)
                for n_sp in (0.1, 0.5, 1.0, 2.0):
                    r_40 = 1.0 - 40.1 / 50.0
                    stm_sp = ScheduleTransformedModel(
                        _R4ConstModel(1.0),
                        PolynomialConvexScheduler(n_sp),
                        VPScheduler(50.0, 50.0),
                    )
                    out_sp = stm_sp(
                        torch.zeros((1, 1), device=dev, dtype=torch.float64),
                        torch.tensor([r_40], device=dev, dtype=torch.float64),
                    )
                    # Independent float64 scalar oracle at T = 40.1
                    v40 = -math.expm1(-40.1)
                    lr40 = 0.5 * (40.1 + math.log(v40))
                    lk40 = -(lr40 + math.log1p(math.exp(-lr40)))
                    s40 = math.exp(-20.05) + math.sqrt(v40)
                    exp_sp = (
                        s40
                        * (1.0 / n_sp)
                        * math.exp(lk40 / n_sp)
                        * (1.0 / (1.0 + math.exp(-lr40)))
                        * (25.0 / v40)
                    )
                    torch.testing.assert_close(
                        out_sp.item(), exp_sp, rtol=1e-13, atol=0.0
                    )
                self.assertTrue(torch.isfinite(out_pvp[:2]).all())
                (gr_pvp,) = torch.autograd.grad(out_pvp[:2].sum(), (r_pvp,))
                self.assertTrue(torch.isfinite(gr_pvp).all())
                self.assertEqual(gr_pvp[2].item(), 0.0)

            # 5. CondOT / Poly(n) -> LinearVP / VP(b > 0) at r = 1.0 returns exact
            #    one-sided limit (-inf) * (x - u / n) instead of (-inf) + (+inf) = NaN.
            with self.subTest(device=dev, case="condot_poly_to_lvp_vp_r1_signed_inf"):
                x_h = torch.full((1, 1), 0.5, device=dev, dtype=torch.float64)
                r_1 = torch.tensor([1.0], device=dev, dtype=torch.float64)
                for orig_s, n_val in (
                    (CondOTScheduler(), 1.0),
                    (PolynomialConvexScheduler(2.0), 2.0),
                ):
                    for new_r1_s in (LinearVPScheduler(), VPScheduler(0.1, 20.0)):
                        o_neg = ScheduleTransformedModel(
                            _R4ConstModel(0.4 * n_val), orig_s, new_r1_s
                        )(x_h, r_1)
                        o_pos = ScheduleTransformedModel(
                            _R4ConstModel(0.6 * n_val), orig_s, new_r1_s
                        )(x_h, r_1)
                        o_ind = ScheduleTransformedModel(
                            _R4ConstModel(0.5 * n_val), orig_s, new_r1_s
                        )(x_h, r_1)
                        self.assertEqual(o_neg.item(), float("-inf"))
                        self.assertEqual(o_pos.item(), float("inf"))
                        self.assertTrue(torch.isnan(o_ind).all())

    def test_v2_half_model_with_fp32_time_solvers_and_builtin_subclasses(self) -> None:
        """Verify half-precision models keep x.dtype under fp32 t (incl. solvers) and trivial built-in subclasses avoid endpoint NaNs."""
        from flow_matching.solver import ODESolver, RiemannianODESolver
        from flow_matching.utils.manifolds import Euclidean

        class _MyVP(VPScheduler):
            pass

        class _MyPoly(PolynomialConvexScheduler):
            pass

        class _MyCondOT(CondOTScheduler):
            pass

        class _MyLinearVP(LinearVPScheduler):
            pass

        class _MyCosine(CosineScheduler):
            pass

        class _HalfLinWrapper(ModelWrapper):
            def __init__(self, dtype: torch.dtype, device: str) -> None:
                with torch.random.fork_rng(
                    devices=[] if device == "cpu" else [torch.cuda.current_device()]
                ):
                    if device == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    lin = torch.nn.Linear(3, 3, bias=False, device=device, dtype=dtype)
                with torch.no_grad():
                    lin.weight.copy_(
                        torch.eye(3, device=device, dtype=torch.float32).to(dtype) * 0.5
                    )
                super().__init__(lin)

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return self.model(x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for h_dt in (torch.bfloat16, torch.float16):
                if dev == "cpu" and h_dt == torch.float16:
                    continue
                with self.subTest(
                    device=dev, case="half_linear_in_solvers", dtype=h_dt
                ):
                    for s_new in (
                        CondOTScheduler(),
                        CosineScheduler(),
                        PolynomialConvexScheduler(2.0),
                    ):
                        stm_h = ScheduleTransformedModel(
                            _HalfLinWrapper(h_dt, dev), CondOTScheduler(), s_new
                        )
                        x_h = torch.ones((2, 3), device=dev, dtype=h_dt)
                        y_ode = ODESolver(stm_h).sample(
                            x_h,
                            step_size=0.5,
                            method="euler",
                            preserve_time_dtype=True,
                        )
                        self.assertEqual(y_ode.dtype, h_dt)
                        self.assertTrue(torch.isfinite(y_ode).all())
                        x0_ll, ll_h = ODESolver(stm_h).compute_likelihood(
                            x_h,
                            log_p0=lambda z: -0.5 * z.square().sum(dim=1),
                            step_size=0.5,
                            method="euler",
                            exact_divergence=True,
                            preserve_time_dtype=True,
                        )
                        self.assertEqual(x0_ll.dtype, h_dt)
                        self.assertTrue(
                            torch.isfinite(x0_ll).all() and torch.isfinite(ll_h).all()
                        )
                        y_riem = RiemannianODESolver(Euclidean(), stm_h).sample(
                            x_h,
                            step_size=0.5,
                            method="euler",
                            preserve_time_dtype=True,
                        )
                        self.assertEqual(y_riem.dtype, h_dt)
                        self.assertTrue(torch.isfinite(y_riem).all())

            with self.subTest(device=dev, case="trivial_builtin_subclasses_endpoints"):
                x64 = torch.tensor([[0.5, -0.25]], device=dev, dtype=torch.float64)
                pairs = (
                    (
                        VPScheduler(0.1, 20.0),
                        _MyVP(0.1, 10.0),
                        VPScheduler(0.1, 20.0),
                        VPScheduler(0.1, 10.0),
                        [0.0, 0.5, 1.0],
                    ),
                    (
                        _MyVP(0.1, 20.0),
                        VPScheduler(0.1, 10.0),
                        VPScheduler(0.1, 20.0),
                        VPScheduler(0.1, 10.0),
                        [0.0, 0.5, 1.0],
                    ),
                    (
                        _MyPoly(0.5),
                        CondOTScheduler(),
                        PolynomialConvexScheduler(0.5),
                        CondOTScheduler(),
                        [0.0, 0.5, 1.0],
                    ),
                    (
                        _MyCondOT(),
                        _MyLinearVP(),
                        CondOTScheduler(),
                        LinearVPScheduler(),
                        [0.0, 0.5, 1.0],
                    ),
                    (
                        _MyCosine(),
                        _MyVP(0.1, 20.0),
                        CosineScheduler(),
                        VPScheduler(0.1, 20.0),
                        [0.0, 0.5, 1.0],
                    ),
                    (
                        VPScheduler(0.1, 20.0),
                        _MyVP(0.1, 20.0),
                        VPScheduler(0.1, 20.0),
                        VPScheduler(0.1, 20.0),
                        [0.0, 0.5, 1.0],
                    ),
                )
                for s_o, s_n, ref_o, ref_n, r_vals in pairs:
                    r_t = torch.tensor(r_vals, device=dev, dtype=torch.float64)
                    x_b = x64.expand(len(r_vals), 2)
                    got = ScheduleTransformedModel(_XPlusT(), s_o, s_n)(x=x_b, t=r_t)
                    ref = ScheduleTransformedModel(_XPlusT(), ref_o, ref_n)(
                        x=x_b, t=r_t
                    )
                    torch.testing.assert_close(
                        got, ref, rtol=0.0, atol=0.0, equal_nan=True
                    )
                out_vp_r1 = ScheduleTransformedModel(
                    _XPlusT(), VPScheduler(0.1, 20.0), _MyVP(0.1, 10.0)
                )(x=x64, t=torch.tensor([1.0], device=dev, dtype=torch.float64))
                self.assertTrue(torch.isfinite(out_vp_r1).all())
                out_poly_r0 = ScheduleTransformedModel(
                    _XPlusT(), _MyPoly(0.5), CondOTScheduler()
                )(x=x64, t=torch.tensor([0.0], device=dev, dtype=torch.float64))
                self.assertTrue(torch.isfinite(out_poly_r0).all())
            with self.subTest(
                device=dev, case="batched_t_steep_fp16_and_instance_call_attr"
            ):

                class _Const128(ModelWrapper):
                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return torch.full_like(x, 128.0)

                r0 = 2.0**-20
                m128 = ScheduleTransformedModel(
                    _Const128(torch.nn.Identity()),
                    CondOTScheduler(),
                    PolynomialConvexScheduler(0.5),
                )
                out_b128 = m128(
                    x=torch.ones((2, 2), device=dev, dtype=torch.float16),
                    t=torch.full((2,), r0, device=dev, dtype=torch.float32),
                )
                self.assertEqual(out_b128.dtype, torch.float32)
                torch.testing.assert_close(
                    out_b128,
                    torch.full((2, 2), 65536.0, device=dev, dtype=torch.float32),
                    rtol=1e-5,
                    atol=0.0,
                )
                # Instance attribute named __call__ is ignored by Python and must keep built-in path
                vp_attr = VPScheduler(0.1, 10.0)
                vp_attr.__call__ = vp_attr.__call__  # type: ignore[method-assign]
                out_va = ScheduleTransformedModel(
                    _XPlusT(), VPScheduler(0.1, 20.0), vp_attr
                )(x=x64, t=torch.tensor([1.0], device=dev, dtype=torch.float64))
                self.assertTrue(torch.isfinite(out_va).all())

    def test_v2_overridden_inverses_take_the_general_path(self) -> None:
        """Verify subclass and instance overrides of snr_inverse/kappa_inverse are never bypassed."""
        calls = {"n": 0}

        class _SnrVP(VPScheduler):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                calls["n"] += 1
                return super().snr_inverse(snr)

        class _KappaPoly(PolynomialConvexScheduler):
            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                calls["n"] += 1
                return super().kappa_inverse(kappa)

        def _counted(
            fn: Callable[..., torch.Tensor],
        ) -> Callable[..., torch.Tensor]:
            def wrapper(*args: object, **kwargs: object) -> torch.Tensor:
                calls["n"] += 1
                return fn(*args, **kwargs)

            return wrapper

        vp_inst = VPScheduler(0.1, 20.0)
        vp_inst.snr_inverse = _counted(vp_inst.snr_inverse)  # type: ignore[method-assign]
        poly_inst = PolynomialConvexScheduler(0.5)
        poly_inst.kappa_inverse = _counted(  # type: ignore[method-assign]
            poly_inst.kappa_inverse
        )
        x = torch.tensor([[0.5], [-0.25]], dtype=torch.float64)
        r = torch.tensor([0.25, 0.75], dtype=torch.float64)
        for name, orig in (
            ("subclass snr_inverse", _SnrVP(0.1, 20.0)),
            ("subclass kappa_inverse", _KappaPoly(0.5)),
            ("instance snr_inverse", vp_inst),
            ("instance kappa_inverse", poly_inst),
        ):
            with self.subTest(case=name):
                calls["n"] = 0
                out = ScheduleTransformedModel(_XPlusT(), orig, CondOTScheduler())(
                    x=x, t=r
                )
                self.assertGreater(calls["n"], 0)
                self.assertTrue(torch.isfinite(out).all())

    def test_custom_zero_slope_endpoint_stays_nan(self) -> None:
        """A custom zero-slope endpoint gives NaN, not a value sampled near it."""

        class _PowerMix(ConvexScheduler):
            """kappa = w r^2 + (1 - w) r^p: zero slope at r = 0."""

            def __init__(self, w: float, p: float) -> None:
                self.w = w
                self.p = p

            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                a = self.w * t * t + (1.0 - self.w) * t**self.p
                da = 2.0 * self.w * t + self.p * (1.0 - self.w) * t ** (self.p - 1.0)
                return SchedulerOutput(
                    alpha_t=a, sigma_t=1.0 - a, d_alpha_t=da, d_sigma_t=-da
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                raise NotImplementedError

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for case, orig, new in (
                # Infinite limit: the output grows without bound below r ~ 1e-10
                # (1.05 at r = 1e-10, 3.1 at 1e-12, 14 at 1e-14), so samples near
                # r ~ 1e-8 look flat at 1.0.
                (
                    "poly3_hidden_r2_infinite_limit",
                    PolynomialConvexScheduler(3.0),
                    _PowerMix(1e-10, 3.0),
                ),
                # Finite limit sqrt(w) = 3.29e-5, where sampled estimates agree
                # on a wrong value (3.17e-5).
                (
                    "curvature_crossing_finite_limit",
                    PolynomialConvexScheduler(2.0),
                    _PowerMix(1.083e-9, 3.25),
                ),
            ):
                with self.subTest(device=dev, case=case):
                    st = ScheduleTransformedModel(_R4ConstModel(), orig, new)
                    r = torch.tensor([0.0, 1e-6], dtype=torch.float64, device=dev)
                    out = st(x=torch.ones((2, 1), dtype=torch.float64, device=dev), t=r)
                    self.assertTrue(torch.isnan(out[0]).all())
                    self.assertTrue(torch.isfinite(out[1]).all())

    def test_extra_repr_is_safe_and_omits_module_children(self) -> None:
        """ScheduleTransformedModel.extra_repr avoids user __eq__, handles object.__new__, and skips nn.Module children."""

        class _RaisingEqScheduler(CondOTScheduler):
            def __eq__(self, other: object) -> bool:
                raise RuntimeError("boom")

        class _TensorEqScheduler(CondOTScheduler):
            def __eq__(self, other: object) -> object:  # type: ignore[override]
                return torch.tensor([True, False])

        class _ModuleScheduler(ConvexScheduler, torch.nn.Module):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    t, 1.0 - t, torch.ones_like(t), -torch.ones_like(t)
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                return kappa

        class _ZeroModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return torch.zeros_like(x)

        st_plain = ScheduleTransformedModel(
            _ZeroModel(), CondOTScheduler(), CosineScheduler()
        )
        self.assertEqual(
            st_plain.extra_repr(),
            "original_scheduler=CondOTScheduler(), new_scheduler=CosineScheduler()",
        )
        st_params = ScheduleTransformedModel(
            _R4ConstModel(1.0), PolynomialConvexScheduler(2.0), VPScheduler(0.1, 20.0)
        )
        self.assertEqual(
            st_params.extra_repr(),
            "original_scheduler=PolynomialConvexScheduler(n=2.0), "
            "new_scheduler=VPScheduler(beta_min=0.1, beta_max=20.0)",
        )
        self.assertEqual(repr(pickle.loads(pickle.dumps(st_params))), repr(st_params))
        self.assertEqual(repr(copy.deepcopy(st_params)), repr(st_params))

        # Scheduler __repr__, __getattr__ and properties are never called, so a
        # scheduler that refers back to the model cannot recurse.
        repr_calls: list[str] = []

        class _BackRefScheduler(CondOTScheduler):
            owner: object = None

            def __repr__(self) -> str:
                repr_calls.append("back_ref")
                return f"_BackRefScheduler(owner={self.owner!r})"

        class _RaisingReprScheduler(CondOTScheduler):
            def __repr__(self) -> str:
                repr_calls.append("raising")
                raise RuntimeError("repr")

        class _RaisingGetattrScheduler(CondOTScheduler):
            def __getattr__(self, name: str) -> object:
                raise RuntimeError(name)

        class _RaisingPropertyPoly(PolynomialConvexScheduler):
            @property
            def n(self) -> float:  # type: ignore[override]
                raise RuntimeError("n")

            @n.setter
            def n(self, value: float) -> None:
                pass

        back_ref = _BackRefScheduler()
        for sched_r, expected in (
            (back_ref, "_BackRefScheduler"),
            (_RaisingReprScheduler(), "_RaisingReprScheduler"),
            (_RaisingGetattrScheduler(), "_RaisingGetattrScheduler"),
            (_RaisingPropertyPoly(2.0), "_RaisingPropertyPoly"),
        ):
            for slot in ("original", "new"):
                st_r = ScheduleTransformedModel(
                    _ZeroModel(),
                    sched_r if slot == "original" else CondOTScheduler(),
                    sched_r if slot == "new" else CondOTScheduler(),
                )
                back_ref.owner = st_r
                self.assertIn(
                    f"{slot}_scheduler={expected}", st_r.extra_repr().split(", ")
                )
                full_r = repr(st_r)
                self.assertIn(st_r.extra_repr(), full_r)
                self.assertNotIn("0x", full_r)
        self.assertEqual(repr_calls, [])
        poly_bad = PolynomialConvexScheduler(2.0)
        poly_bad.n = cast(float, _RaisingReprScheduler())
        self.assertIn(
            "original_scheduler=PolynomialConvexScheduler,",
            ScheduleTransformedModel(
                _ZeroModel(), poly_bad, CondOTScheduler()
            ).extra_repr(),
        )
        st_uninit = ScheduleTransformedModel(
            _ZeroModel(),
            object.__new__(PolynomialConvexScheduler),
            object.__new__(VPScheduler),
        )
        self.assertEqual(
            st_uninit.extra_repr(),
            "original_scheduler=PolynomialConvexScheduler, new_scheduler=VPScheduler",
        )

        for sched_h in (_RaisingEqScheduler(), _TensorEqScheduler()):
            st_h = ScheduleTransformedModel(_ZeroModel(), sched_h, CosineScheduler())
            self.assertIn("original_scheduler=", repr(st_h))

        st_mod = ScheduleTransformedModel(
            _ZeroModel(), _ModuleScheduler(), CondOTScheduler()
        )
        self.assertNotIn("original_scheduler=", st_mod.extra_repr())
        self.assertIn("new_scheduler=", st_mod.extra_repr())
        self.assertEqual(repr(st_mod).count("_ModuleScheduler"), 1)
        st_mod_new = ScheduleTransformedModel(
            _ZeroModel(), CondOTScheduler(), _ModuleScheduler()
        )
        self.assertIn("original_scheduler=", st_mod_new.extra_repr())
        self.assertNotIn("new_scheduler=", st_mod_new.extra_repr())
        self.assertEqual(repr(st_mod_new).count("_ModuleScheduler"), 1)
        self.assertEqual(object.__new__(ScheduleTransformedModel).extra_repr(), "")

        # Extra kwargs matching internal helper parameter names (r, r_orig, s_r, lvp_sing)
        # must forward cleanly to self.model on both identity and non-identity paths.
        class _ExtrasRecorder(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.seen: dict[str, object] = {}

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                self.seen = dict(extras)
                return torch.zeros_like(x)

        for orig_s, new_s in (
            (CondOTScheduler(), CondOTScheduler()),
            (CondOTScheduler(), CosineScheduler()),
        ):
            rec = _ExtrasRecorder()
            st_rec = ScheduleTransformedModel(rec, orig_s, new_s)
            _ = st_rec(
                x=torch.zeros((2, 2)),
                t=torch.tensor([0.25, 0.75]),
                r=123,
                r_orig="ok",
                s_r=456,
                lvp_sing="tag",
            )
            self.assertEqual(
                rec.seen,
                {"r": 123, "r_orig": "ok", "s_r": 456, "lvp_sing": "tag"},
            )

    def test_is_finite_real_avoids_bool_builtin_and_handles_symfloat(self) -> None:
        """_is_finite_real avoids bool(SymBool) and guards non-finite/overflowing SymFloat values."""
        import dis
        import sys
        import warnings
        from fractions import Fraction

        import numpy as np

        from flow_matching.path.scheduler.schedule_transform import _is_finite_real

        # Verify bytecode never invokes builtins.bool (which rejects SymBool on
        # PyTorch 2.6/2.7 during warm VPScheduler beta recompilation).
        loaded_globals = [
            ins.argval
            for ins in dis.get_instructions(_is_finite_real)
            if ins.opname == "LOAD_GLOBAL"
        ]
        self.assertNotIn("bool", loaded_globals)

        # Standard concrete scalar semantics.
        for finite_val in (
            0,
            1,
            -3,
            0.0,
            -0.0,
            1.5,
            -1e308,
            1e-308,
            sys.float_info.max,
            -sys.float_info.max,
            Fraction(1, 3),
            torch.tensor(1.5),
            torch.tensor(-65504.0, dtype=torch.float16),
        ):
            self.assertTrue(_is_finite_real(finite_val))
        # 0-D tensors narrower than float64 round _FLOAT_MAX to inf, so
        # abs(val) <= _FLOAT_MAX alone would accept their +-inf.
        for nonfinite_val in (
            float("inf"),
            float("-inf"),
            float("nan"),
            torch.tensor(float("inf")),
            torch.tensor(float("-inf"), dtype=torch.float16),
            torch.tensor(float("inf"), dtype=torch.bfloat16),
            torch.tensor(float("nan")),
        ):
            self.assertFalse(_is_finite_real(nonfinite_val))

        # NumPy >= 2 (NEP 50) casts a Python float operand to a float16/float32
        # scalar's dtype, so abs(val) <= sys.float_info.max on such a scalar
        # overflows in the cast (FloatingPointError under np.errstate(over="raise"),
        # RuntimeWarning by default). NumPy < 2 promotes to float64 instead.
        if int(np.__version__.split(".")[0]) >= 2:
            for np_val, np_expected in (
                (np.float32(0.25), True),
                (np.float16(-65504.0), True),
                (np.float32(float("inf")), False),
                (np.float16(float("-inf")), False),
                (np.float32(float("nan")), False),
            ):
                with np.errstate(over="raise"):
                    try:
                        np_got = _is_finite_real(np_val)
                    except FloatingPointError as exc:
                        self.fail(f"_is_finite_real({np_val!r}) raised {exc!r}")
                self.assertIs(np_got, np_expected)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self.assertIs(_is_finite_real(np_val), np_expected)
                self.assertEqual([str(w.message) for w in caught], [])

        torch_ver = tuple(
            int(p) for p in torch.__version__.split("+")[0].split(".")[:2]
        )

        # Direct ShapeEnv SymFloat checks on PyTorch >= 2.6: SymPy simplifies
        # abs(sym) < inf to True even for non-finite hints, whereas
        # abs(sym) <= _FLOAT_MAX emits a real guard and returns False.
        if torch_ver >= (2, 6):
            from torch._dynamo.source import LocalSource
            from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

            env: Any = ShapeEnv()

            def _make_symfloat(val: float, name: str) -> Any:
                src = LocalSource(name)
                sym = env.create_unspecified_symbol(
                    val, src, dynamic_dim=DimDynamic.DYNAMIC
                )
                sf = env.create_symfloatnode(sym, hint=val, source=src)
                if not isinstance(sf, torch.SymFloat):
                    self.fail(f"Expected torch.SymFloat, got {type(sf).__name__}")
                return sf

            for idx, (val, expected) in enumerate(
                [
                    (0.0, True),
                    (1.5, True),
                    (sys.float_info.max, True),
                    (-sys.float_info.max, True),
                    (float("inf"), False),
                    (float("-inf"), False),
                    (float("nan"), False),
                ]
            ):
                self.assertIs(_is_finite_real(_make_symfloat(val, f"v{idx}")), expected)
            s_big = _make_symfloat(2e200, "s_big")
            s_small = _make_symfloat(1e-150, "s_small")
            self.assertFalse(_is_finite_real(s_big / s_small))

        class _ConstVel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return torch.full_like(x, 2.0)

        # Warm VPScheduler beta mutations under fullgraph torch.compile:
        # 1) ordinary finite mutation (triggers SymBool on PyTorch 2.6/2.7),
        # 2) Bn_so overflow at r=1.0, and 3) bn_over_bo overflow at r=1.0.
        try:
            model = _ConstVel()
            orig_vp = VPScheduler(beta_min=0.1, beta_max=20.0)
            new_vp = VPScheduler(beta_min=0.2, beta_max=10.0)
            st = ScheduleTransformedModel(model, orig_vp, new_vp)

            def _step(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
                return st(x, r)

            _run = torch.compile(_step, backend="aot_eager", fullgraph=True)
            x = torch.tensor([[1.0, -0.5]], dtype=torch.float64)
            r = torch.tensor([0.35], dtype=torch.float64)
            torch.testing.assert_close(_run(x, r), st(x, r), rtol=0.0, atol=1e-12)
            orig_vp.beta_min = 0.05
            orig_vp.beta_max = 15.0
            if torch_ver < (2, 4):
                torch._dynamo.reset()
            torch.testing.assert_close(_run(x, r), st(x, r), rtol=0.0, atol=1e-12)

            # Bn_so overflow at r = 1.0 after warm mutation to (2e100, 2e200):
            # eager returns finite 4e+260; unguarded < inf returned NaN.
            torch._dynamo.reset()
            orig_bn = VPScheduler(beta_min=1e-160, beta_max=1e-150)
            new_bn = VPScheduler(beta_min=1e100, beta_max=1e100)
            st_bn = ScheduleTransformedModel(_ConstVel(), orig_bn, new_bn)

            def _step_bn(x_in: torch.Tensor, r_in: torch.Tensor) -> torch.Tensor:
                return st_bn(x_in, r_in)

            _run_bn = torch.compile(_step_bn, backend="aot_eager", fullgraph=True)
            x_one = torch.ones((1, 2), dtype=torch.float64)
            r_one = torch.tensor([1.0], dtype=torch.float64)
            _ = _run_bn(x_one, r_one)
            new_bn.beta_min = 2e100
            new_bn.beta_max = 2e100
            if torch_ver < (2, 4):
                torch._dynamo.reset()
            _ = _run_bn(x_one, r_one)
            new_bn.beta_max = 2e200
            if torch_ver < (2, 4):
                torch._dynamo.reset()
            out_bn = _run_bn(x_one, r_one)
            ref_bn = st_bn(x_one, r_one)
            self.assertTrue(bool(torch.isfinite(out_bn).all()))
            torch.testing.assert_close(out_bn, ref_bn, rtol=1e-12, atol=0.0)

            # bn_over_bo overflow at r = 1.0 (disparate VP): eager returns +inf;
            # unguarded < inf reused the finite graph and returned NaN.
            torch._dynamo.reset()
            orig_bo = VPScheduler(beta_min=1e-200, beta_max=1e-100)
            new_bo = VPScheduler(beta_min=1e100, beta_max=1e100)
            st_bo = ScheduleTransformedModel(_ConstVel(), orig_bo, new_bo)

            def _step_bo(x_in: torch.Tensor, r_in: torch.Tensor) -> torch.Tensor:
                return st_bo(x_in, r_in)

            _run_bo = torch.compile(_step_bo, backend="aot_eager", fullgraph=True)
            _ = _run_bo(x_one, r_one)
            new_bo.beta_min = 2e100
            new_bo.beta_max = 2e100
            if torch_ver < (2, 4):
                torch._dynamo.reset()
            _ = _run_bo(x_one, r_one)
            new_bo.beta_min = 1e200
            new_bo.beta_max = 1e200
            if torch_ver < (2, 4):
                torch._dynamo.reset()
            out_bo = _run_bo(x_one, r_one)
            ref_bo = st_bo(x_one, r_one)
            self.assertTrue(torch.equal(out_bo, ref_bo))
        finally:
            torch._dynamo.reset()
