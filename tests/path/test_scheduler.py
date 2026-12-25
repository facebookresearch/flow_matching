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
    Scheduler,
    SchedulerOutput,
    VPScheduler,
)
from torch import Tensor


class TestScheduler(unittest.TestCase):
    def setUp(self) -> None:
        self.t = torch.tensor([0.1, 0.5, 0.9])
        self.t_f64 = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)

    def assert_output_shapes(
        self, outputs: SchedulerOutput, expected_shape: torch.Size
    ) -> None:
        self.assertEqual(outputs.alpha_t.shape, expected_shape)
        self.assertEqual(outputs.sigma_t.shape, expected_shape)
        self.assertEqual(outputs.d_alpha_t.shape, expected_shape)
        self.assertEqual(outputs.d_sigma_t.shape, expected_shape)

    def assert_recover_t_from_kappa(
        self,
        scheduler: ConvexScheduler,
        t: Tensor,
        atol: float = 1e-5,
        rtol: float = 0.0,
    ) -> None:
        scheduler_output = scheduler(t)
        t_recovered = scheduler.kappa_inverse(scheduler_output.alpha_t)
        torch.testing.assert_close(t_recovered, t, rtol=rtol, atol=atol)

    def assert_recover_t_from_snr(
        self,
        scheduler: Scheduler,
        t: Tensor,
        atol: float = 1e-5,
        rtol: float = 0.0,
    ) -> None:
        scheduler_output = scheduler(t)
        snr = scheduler_output.alpha_t / scheduler_output.sigma_t
        t_recovered = scheduler.snr_inverse(snr)
        torch.testing.assert_close(t_recovered, t, rtol=rtol, atol=atol)

    def assert_derivatives_match_autograd_and_finite_diff(
        self, scheduler: Scheduler
    ) -> None:
        t = self.t_f64.clone().requires_grad_(True)
        out = scheduler(t)
        (autograd_da,) = torch.autograd.grad(out.alpha_t.sum(), t, retain_graph=True)
        (autograd_ds,) = torch.autograd.grad(out.sigma_t.sum(), t)

        torch.testing.assert_close(out.d_alpha_t, autograd_da, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(out.d_sigma_t, autograd_ds, rtol=1e-10, atol=1e-10)

        eps = 1e-6
        out_p = scheduler(self.t_f64 + eps)
        out_m = scheduler(self.t_f64 - eps)
        fd_da = (out_p.alpha_t - out_m.alpha_t) / (2.0 * eps)
        fd_ds = (out_p.sigma_t - out_m.sigma_t) / (2.0 * eps)

        torch.testing.assert_close(out.d_alpha_t, fd_da, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out.d_sigma_t, fd_ds, rtol=1e-6, atol=1e-6)

    def assert_monotonic_and_positive(self, scheduler: Scheduler) -> None:
        out = scheduler(self.t_f64)
        self.assertTrue((out.alpha_t > 0).all() and (out.alpha_t < 1).all())
        self.assertTrue((out.sigma_t > 0).all() and (out.sigma_t < 1).all())
        self.assertTrue((torch.diff(out.alpha_t) > 0).all())
        self.assertTrue((torch.diff(out.sigma_t) < 0).all())
        self.assertTrue((out.d_alpha_t > 0).all())
        self.assertTrue((out.d_sigma_t < 0).all())
        snr = out.alpha_t / out.sigma_t
        self.assertTrue((torch.diff(snr) > 0).all())

    def test_cond_ot_scheduler(self) -> None:
        scheduler = CondOTScheduler()
        outputs = scheduler(self.t)

        self.assert_output_shapes(outputs, self.t.shape)
        self.assert_recover_t_from_kappa(scheduler, self.t)
        self.assert_recover_t_from_snr(scheduler, self.t)
        self.assert_derivatives_match_autograd_and_finite_diff(scheduler)
        self.assert_monotonic_and_positive(scheduler)

        # Independent closed-form oracle: alpha_t = t, sigma_t = 1 - t.
        out_f64 = scheduler(self.t_f64)
        torch.testing.assert_close(out_f64.alpha_t, self.t_f64, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(
            out_f64.sigma_t, 1.0 - self.t_f64, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.d_alpha_t, torch.ones_like(self.t_f64), rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.d_sigma_t, -torch.ones_like(self.t_f64), rtol=0.0, atol=1e-12
        )
        # Closed-form SNR values: snr = [1/3, 1, 3] -> t = [0.25, 0.5, 0.75].
        known_snr = torch.tensor([1.0 / 3.0, 1.0, 3.0], dtype=torch.float64)
        expected_t = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
        torch.testing.assert_close(
            scheduler.snr_inverse(known_snr), expected_t, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            scheduler.kappa_inverse(expected_t), expected_t, rtol=0.0, atol=1e-12
        )

        # Exact endpoints.
        endpoints = scheduler(torch.tensor([0.0, 1.0], dtype=torch.float64))
        torch.testing.assert_close(
            endpoints.alpha_t,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )
        torch.testing.assert_close(
            endpoints.sigma_t,
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )

    def test_cosine_scheduler(self) -> None:
        scheduler = CosineScheduler()
        outputs = scheduler(self.t)
        self.assert_output_shapes(outputs, self.t.shape)
        self.assert_recover_t_from_snr(scheduler, self.t)
        self.assert_recover_t_from_snr(scheduler, self.t_f64, atol=1e-12, rtol=0.0)
        self.assert_derivatives_match_autograd_and_finite_diff(scheduler)
        self.assert_monotonic_and_positive(scheduler)

        # Independent closed-form oracle across the entire grid.
        out_f64 = scheduler(self.t_f64)
        half_pi = 0.5 * math.pi
        expected_alpha = torch.tensor(
            [math.sin(half_pi * tv) for tv in self.t_f64.tolist()], dtype=torch.float64
        )
        expected_sigma = torch.tensor(
            [math.cos(half_pi * tv) for tv in self.t_f64.tolist()], dtype=torch.float64
        )
        torch.testing.assert_close(
            out_f64.alpha_t, expected_alpha, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.sigma_t, expected_sigma, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.d_alpha_t, half_pi * expected_sigma, rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.d_sigma_t, -half_pi * expected_alpha, rtol=0.0, atol=1e-12
        )

        # Known exact SNR values: tan(pi/8), tan(pi/4), tan(3*pi/8) -> [0.25, 0.5, 0.75].
        known_snr = torch.tensor(
            [math.sqrt(2.0) - 1.0, 1.0, math.sqrt(2.0) + 1.0], dtype=torch.float64
        )
        expected_t = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
        torch.testing.assert_close(
            scheduler.snr_inverse(known_snr), expected_t, rtol=0.0, atol=1e-12
        )

    def test_scheduler_vp(self) -> None:
        for beta_min, beta_max in [(0.1, 20.0), (0.5, 10.0), (1.0, 5.0)]:
            with self.subTest(beta_min=beta_min, beta_max=beta_max):
                scheduler = VPScheduler(beta_min=beta_min, beta_max=beta_max)
                outputs = scheduler(self.t)
                self.assert_output_shapes(outputs, self.t.shape)
                self.assert_recover_t_from_snr(scheduler, self.t)
                self.assert_recover_t_from_snr(
                    scheduler, self.t_f64, atol=1e-10, rtol=0.0
                )
                self.assert_derivatives_match_autograd_and_finite_diff(scheduler)
                self.assert_monotonic_and_positive(scheduler)

                # Independent scalar closed-form oracle for integrated beta schedule T(t).
                out_f64 = scheduler(self.t_f64)
                exp_a, exp_s, exp_da, exp_ds, exp_snr = [], [], [], [], []
                for tv in self.t_f64.tolist():
                    s_rem = 1.0 - tv
                    big_t = 0.5 * (s_rem**2) * (beta_max - beta_min) + s_rem * beta_min
                    d_big_t = -s_rem * (beta_max - beta_min) - beta_min
                    a = math.exp(-0.5 * big_t)
                    sig = math.sqrt(-math.expm1(-big_t))
                    exp_a.append(a)
                    exp_s.append(sig)
                    exp_da.append(-0.5 * d_big_t * a)
                    exp_ds.append(0.5 * d_big_t * math.exp(-big_t) / sig)
                    exp_snr.append(a / sig)
                torch.testing.assert_close(
                    out_f64.alpha_t,
                    torch.tensor(exp_a, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    out_f64.sigma_t,
                    torch.tensor(exp_s, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    out_f64.d_alpha_t,
                    torch.tensor(exp_da, dtype=torch.float64),
                    rtol=1e-11,
                    atol=1e-11,
                )
                torch.testing.assert_close(
                    out_f64.d_sigma_t,
                    torch.tensor(exp_ds, dtype=torch.float64),
                    rtol=1e-11,
                    atol=1e-11,
                )
                torch.testing.assert_close(
                    scheduler.snr_inverse(torch.tensor(exp_snr, dtype=torch.float64)),
                    self.t_f64,
                    rtol=0.0,
                    atol=1e-10,
                )

    def test_scheduler_vp_linear(self) -> None:
        scheduler = LinearVPScheduler()
        outputs = scheduler(self.t)
        self.assert_output_shapes(outputs, self.t.shape)
        self.assert_recover_t_from_snr(scheduler, self.t)
        self.assert_recover_t_from_snr(scheduler, self.t_f64, atol=1e-12, rtol=0.0)
        self.assert_derivatives_match_autograd_and_finite_diff(scheduler)
        self.assert_monotonic_and_positive(scheduler)

        # Independent closed-form oracle: alpha_t = t, sigma_t = sqrt(1 - t^2).
        out_f64 = scheduler(self.t_f64)
        exp_sigma = torch.tensor(
            [math.sqrt(1.0 - tv * tv) for tv in self.t_f64.tolist()],
            dtype=torch.float64,
        )
        torch.testing.assert_close(out_f64.alpha_t, self.t_f64, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(out_f64.sigma_t, exp_sigma, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(
            out_f64.d_alpha_t, torch.ones_like(self.t_f64), rtol=0.0, atol=1e-12
        )
        torch.testing.assert_close(
            out_f64.d_sigma_t, -self.t_f64 / exp_sigma, rtol=0.0, atol=1e-12
        )
        # Known exact SNR values: snr = [3/4, 1, 4/3] -> t = [0.6, sqrt(0.5), 0.8].
        known_snr = torch.tensor([0.75, 1.0, 4.0 / 3.0], dtype=torch.float64)
        expected_t = torch.tensor([0.6, math.sqrt(0.5), 0.8], dtype=torch.float64)
        torch.testing.assert_close(
            scheduler.snr_inverse(known_snr), expected_t, rtol=0.0, atol=1e-12
        )

    def test_polynomial_convex_scheduler(self) -> None:
        for n in (1, 1.5, 2, 3.0):
            with self.subTest(n=n):
                scheduler = PolynomialConvexScheduler(n=n)
                self.assertIsInstance(scheduler, ConvexScheduler)
                outputs = scheduler(self.t)
                self.assert_output_shapes(outputs, self.t.shape)
                self.assert_recover_t_from_kappa(scheduler, self.t)
                self.assert_recover_t_from_snr(scheduler, self.t)
                self.assert_recover_t_from_kappa(
                    scheduler, self.t_f64, atol=1e-12, rtol=0.0
                )
                self.assert_recover_t_from_snr(
                    scheduler, self.t_f64, atol=1e-12, rtol=0.0
                )
                self.assert_derivatives_match_autograd_and_finite_diff(scheduler)
                self.assert_monotonic_and_positive(scheduler)

                # Independent closed-form oracle: alpha_t = t^n, d_alpha_t = n * t^(n-1).
                out_f64 = scheduler(self.t_f64)
                exp_a = torch.tensor(
                    [tv**n for tv in self.t_f64.tolist()], dtype=torch.float64
                )
                exp_da = torch.tensor(
                    [n * (tv ** (n - 1.0)) for tv in self.t_f64.tolist()],
                    dtype=torch.float64,
                )
                torch.testing.assert_close(out_f64.alpha_t, exp_a, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(
                    out_f64.sigma_t, 1.0 - exp_a, rtol=0.0, atol=1e-12
                )
                torch.testing.assert_close(
                    out_f64.d_alpha_t, exp_da, rtol=0.0, atol=1e-12
                )
                torch.testing.assert_close(
                    out_f64.d_sigma_t, -exp_da, rtol=0.0, atol=1e-12
                )
                # Known kappa_inverse value: kappa = 0.5^n -> t = 0.5.
                torch.testing.assert_close(
                    scheduler.kappa_inverse(torch.tensor(0.5**n, dtype=torch.float64)),
                    torch.tensor(0.5, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

    def test_polynomial_convex_scheduler_invalid_n(self) -> None:
        for bad_n in (0, -1, -0.5, "2"):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(AssertionError):
                    PolynomialConvexScheduler(n=bad_n)  # type: ignore[arg-type]

    def test_multidimensional_time_shapes_preserved(self) -> None:
        t_nd = torch.linspace(0.1, 0.9, 24, dtype=torch.float64).reshape(2, 3, 4)
        for scheduler in (
            CondOTScheduler(),
            PolynomialConvexScheduler(n=2.0),
            VPScheduler(),
            LinearVPScheduler(),
            CosineScheduler(),
        ):
            with self.subTest(scheduler=type(scheduler).__name__):
                out = scheduler(t_nd)
                self.assert_output_shapes(out, t_nd.shape)
                self.assert_recover_t_from_snr(scheduler, t_nd, atol=1e-10, rtol=0.0)

    def test_poly_factored_fast_paths_fp16_neg_pow_grad_and_large_snr_inverse(
        self,
    ) -> None:
        import math

        # 1. Factored n=2 and n=3 paths: exact near t=1, IEEE +0.0 and exact 1st/2nd grads at t=1.
        for n in (2.0, 3.0):
            sched = PolynomialConvexScheduler(n=n)
            for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                eps_step = (
                    2.0**-10
                    if dt == torch.float16
                    else (
                        2.0**-7
                        if dt == torch.bfloat16
                        else (2.0**-24 if dt == torch.float32 else 2.0**-53)
                    )
                )
                t = torch.tensor(
                    [0.0, 0.5, 1.0 - eps_step, 1.0], dtype=dt, requires_grad=True
                )
                out = sched(t)
                self.assertEqual(out.sigma_t.dtype, dt)
                self.assertEqual(out.sigma_t[-1].item(), 0.0)
                self.assertFalse(bool(torch.signbit(out.sigma_t[-1]).item()))
                expected_near = 1.0 - (1.0 - eps_step) ** n
                tol = (
                    1e-2
                    if dt in (torch.float16, torch.bfloat16)
                    else (1e-6 if dt == torch.float32 else 1e-15)
                )
                torch.testing.assert_close(
                    out.sigma_t[2].double(),
                    torch.tensor(expected_near, dtype=torch.float64),
                    rtol=tol,
                    atol=0.0,
                )
                if dt in (torch.float32, torch.float64):
                    (g_sig,) = torch.autograd.grad(
                        out.sigma_t[-1], (t,), create_graph=True
                    )
                    torch.testing.assert_close(
                        g_sig[-1].double(),
                        torch.tensor(-n, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-6 if dt == torch.float32 else 1e-12,
                    )
                    (g2_sig,) = torch.autograd.grad(g_sig[-1], (t,))
                    torch.testing.assert_close(
                        g2_sig[-1].double(),
                        torch.tensor(-n * (n - 1.0), dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-6 if dt == torch.float32 else 1e-12,
                    )

            # Near-zero 1st/2nd derivatives of sigma_t must stay cancellation-free,
            # t = -inf must not produce NaN for n=3, and scaled fp16 backward must stay finite.
            for dt_s, tv_s in (
                (torch.float32, 1e-8 if n == 2.0 else 1e-4),
                (torch.float64, 1e-18 if n == 2.0 else 1e-10),
            ):
                t_sm = torch.tensor([tv_s], dtype=dt_s, requires_grad=True)
                (g1_sm,) = torch.autograd.grad(
                    sched(t_sm).sigma_t.sum(), (t_sm,), create_graph=True
                )
                torch.testing.assert_close(
                    g1_sm.double(),
                    torch.tensor([-n * (tv_s ** (n - 1.0))], dtype=torch.float64),
                    rtol=1e-5 if dt_s == torch.float32 else 1e-12,
                    atol=0.0,
                )
                (g2_sm,) = torch.autograd.grad(g1_sm.sum(), (t_sm,))
                torch.testing.assert_close(
                    g2_sm.double(),
                    torch.tensor(
                        [-n * (n - 1.0) * (tv_s ** (n - 2.0))], dtype=torch.float64
                    ),
                    rtol=1e-5 if dt_s == torch.float32 else 1e-12,
                    atol=0.0,
                )
            t_ninf = torch.tensor(
                [float("-inf")], dtype=torch.float32, requires_grad=True
            )
            o_ninf = sched(t_ninf)
            self.assertFalse(torch.isnan(o_ninf.sigma_t).any())
            self.assertEqual(
                o_ninf.sigma_t.item(), float("-inf") if n == 2.0 else float("inf")
            )
            fp16_cases = (
                ((15000.0, 0.0), (15000.0, 0.5))
                if n == 2.0
                else ((15000.0, 0.0), (15000.0, 0.125), (32768.0, 0.0625))
            )
            for scale_f16, tv_f16 in fp16_cases:
                t_sc = torch.tensor([tv_f16], dtype=torch.float16, requires_grad=True)
                o_sc = sched(t_sc)
                (g_sc,) = torch.autograd.grad(
                    (scale_f16 * (o_sc.d_alpha_t - o_sc.d_sigma_t)).sum(), (t_sc,)
                )
                self.assertTrue(torch.isfinite(g_sc).all())
            t_one16 = torch.tensor([1.0], dtype=torch.float16, requires_grad=True)
            o_one16 = sched(t_one16)
            (g_one16,) = torch.autograd.grad(
                (32768.0 * (o_one16.alpha_t + o_one16.sigma_t)).sum(), (t_one16,)
            )
            self.assertTrue(torch.isfinite(g_one16).all())
            self.assertEqual(g_one16.item(), 0.0)

        # 2. FP16 negative-exponent backward isolation: t = [2**-11, 0.5], Poly(0.5).d_alpha_t.
        #    Must not overflow fp16 x**(p-1) into NaN sibling grad or -inf self grad.
        t_fp16 = torch.tensor([2.0**-11, 0.5], dtype=torch.float16, requires_grad=True)
        y_da = PolynomialConvexScheduler(0.5)(t_fp16).d_alpha_t
        (g_row1,) = torch.autograd.grad(y_da[1], (t_fp16,), retain_graph=True)
        self.assertTrue(torch.isfinite(g_row1).all())
        self.assertEqual(g_row1[0].item(), 0.0)
        torch.testing.assert_close(
            g_row1[1].float(),
            torch.tensor(-0.25 * (0.5**-1.5), dtype=torch.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        (g_row0,) = torch.autograd.grad(y_da[0], (t_fp16,))
        self.assertTrue(torch.isfinite(g_row0).all())
        torch.testing.assert_close(
            g_row0[0].float(),
            torch.tensor(-0.25 * ((2.0**-11) ** -1.5), dtype=torch.float32),
            rtol=1e-2,
            atol=10.0,
        )

        # 3. Large snr / tiny n in PolynomialConvexScheduler.snr_inverse avoids snr/(1+snr) -> 1 rounding.
        sched_tiny = PolynomialConvexScheduler(1e-8)
        snr_big = torch.tensor(
            [1e8, float("inf")], dtype=torch.float32, requires_grad=True
        )
        t_inv = sched_tiny.snr_inverse(snr_big)
        expected_t0 = math.exp(-math.log1p(1e-8) / 1e-8)
        torch.testing.assert_close(
            t_inv[0].double(),
            torch.tensor(expected_t0, dtype=torch.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertEqual(t_inv[1].item(), 1.0)
        (g_inv,) = torch.autograd.grad(t_inv[0], (snr_big,))
        self.assertTrue(torch.isfinite(g_inv).all())
        self.assertEqual(g_inv[1].item(), 0.0)

        # Instance-level kappa_inverse override on PolynomialConvexScheduler must still be honored.
        sched_ov = PolynomialConvexScheduler(2.0)
        ov_calls = 0

        def _custom_ki(kappa: torch.Tensor) -> torch.Tensor:
            nonlocal ov_calls
            ov_calls += 1
            return kappa * 0.5

        setattr(sched_ov, "kappa_inverse", _custom_ki)
        res_ov = sched_ov.snr_inverse(torch.tensor([3.0], dtype=torch.float32))
        self.assertEqual(ov_calls, 1)
        torch.testing.assert_close(
            res_ov, torch.tensor([0.375], dtype=torch.float32), rtol=0.0, atol=1e-6
        )

        # 4. torch.compile(fullgraph=True) parity for Poly(2), Poly(3), VP, Cosine.
        t_comp = torch.linspace(0.05, 0.99, 16, dtype=torch.float32)
        try:
            for sc in (
                PolynomialConvexScheduler(2.0),
                PolynomialConvexScheduler(3.0),
                PolynomialConvexScheduler(1e-8),
                VPScheduler(),
                CosineScheduler(),
            ):
                comp_fn = torch.compile(
                    lambda x, s=sc: (
                        s(x).alpha_t,
                        s(x).sigma_t,
                        s(x).d_alpha_t,
                        s(x).d_sigma_t,
                    ),
                    backend="aot_eager",
                    fullgraph=True,
                )
                ref_o = sc(t_comp)
                for a_c, a_r in zip(
                    comp_fn(t_comp),
                    (ref_o.alpha_t, ref_o.sigma_t, ref_o.d_alpha_t, ref_o.d_sigma_t),
                ):
                    torch.testing.assert_close(a_c, a_r, rtol=1e-5, atol=1e-6)
            comp_snr = torch.compile(
                sched_tiny.snr_inverse, backend="aot_eager", fullgraph=True
            )
            torch.testing.assert_close(
                comp_snr(torch.tensor([0.5, 1.0, 1e8], dtype=torch.float32)),
                sched_tiny.snr_inverse(
                    torch.tensor([0.5, 1.0, 1e8], dtype=torch.float32)
                ),
                rtol=1e-6,
                atol=1e-6,
            )
        finally:
            torch._dynamo.reset()

        # 5. PolynomialConvexScheduler (and trivial subclasses) must keep
        #    ConvexScheduler.snr_inverse identity so ScheduleTransformedModel keeps
        #    its analytic r = 1 derivative.
        from flow_matching.path.scheduler import (
            ConvexScheduler,
            ScheduleTransformedModel,
        )
        from flow_matching.utils import ModelWrapper

        class _PolySub(PolynomialConvexScheduler):
            pass

        class _UnitModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x)

        self.assertIs(
            PolynomialConvexScheduler.snr_inverse, ConvexScheduler.snr_inverse
        )
        self.assertIs(_PolySub.snr_inverse, ConvexScheduler.snr_inverse)
        st_sub = ScheduleTransformedModel(
            _UnitModel(), _PolySub(2.0), CondOTScheduler()
        )
        r_st = torch.tensor([0.5, 1.0], dtype=torch.float64, requires_grad=True)
        v_st = st_sub(torch.zeros((2, 1), dtype=torch.float64), r_st)
        (gv_st,) = torch.autograd.grad(v_st.sum(), (r_st,))
        torch.testing.assert_close(
            gv_st,
            torch.tensor([-0.5 / (0.5**0.5), -0.25], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
