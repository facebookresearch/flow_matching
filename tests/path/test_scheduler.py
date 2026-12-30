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
from torch.utils._python_dispatch import TorchDispatchMode


class _CountOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += 1
        return func(*args, **(kwargs or {}))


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

    def test_vp_tail_limits_without_output_masks(self) -> None:
        """Default VP: tail and infinite t give the T >= 1600 limits with zero gradients,
        NaN t stays NaN, and the call stays free of per-output tail masks (it runs on
        every VP sample() and conversion)."""
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                t = torch.tensor(
                    [float("-inf"), -20.0, 20.0, 1e38, float("inf"), float("nan")],
                    dtype=dtype,
                    requires_grad=True,
                )
                out = VPScheduler()(t)
                tail = slice(0, 5)
                for value, limit in (
                    (out.alpha_t, 0.0),
                    (out.sigma_t, 1.0),
                    (out.d_alpha_t, 0.0),
                    (out.d_sigma_t, 0.0),
                ):
                    torch.testing.assert_close(
                        value[tail].detach(),
                        torch.full((5,), limit, dtype=dtype),
                        rtol=0.0,
                        atol=0.0,
                    )
                    self.assertTrue(torch.isnan(value[5]))
                for value in (out.alpha_t, out.sigma_t, out.d_alpha_t, out.d_sigma_t):
                    (grad,) = torch.autograd.grad(value.sum(), (t,), retain_graph=True)
                    torch.testing.assert_close(
                        grad[tail], torch.zeros(5, dtype=dtype), rtol=0.0, atol=0.0
                    )
                    self.assertTrue(torch.isnan(grad[5]))
        # Guard hot-path op counts against silent kernel-count regressions across
        # VP, LinearVP, and sub-linear PolynomialConvexScheduler (both no_grad and grad).
        for (beta_min, beta_max), lim_ng, lim_g in (
            ((0.1, 20.0), 25, 36),
            ((1.0, 1.0), 19, 29),
        ):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(beta_min=beta_min, beta_max=beta_max, dtype=dtype):
                    scheduler = VPScheduler(beta_min, beta_max)
                    t_ng = torch.linspace(0.0, 1.0, 8, dtype=dtype)
                    with _CountOps() as c_ng:
                        out_ng = scheduler(t_ng)
                    self.assertLessEqual(c_ng.count, lim_ng)
                    t_rg = t_ng.clone().requires_grad_(True)
                    with _CountOps() as c_rg:
                        out_rg = scheduler(t_rg)
                    self.assertLessEqual(c_rg.count, lim_g)
                    for f_ng, f_rg in (
                        (out_ng.alpha_t, out_rg.alpha_t),
                        (out_ng.sigma_t, out_rg.sigma_t),
                        (out_ng.d_alpha_t, out_rg.d_alpha_t),
                        (out_ng.d_sigma_t, out_rg.d_sigma_t),
                    ):
                        self.assertTrue(torch.equal(f_ng, f_rg.detach()))

        for dtype in (torch.float32, torch.float64):
            with self.subTest(sched="LinearVP", dtype=dtype):
                lvp = LinearVPScheduler()
                t_ng = torch.linspace(-1.0, 1.0, 9, dtype=dtype)
                with _CountOps() as c_lvp:
                    out_l_ng = lvp(t_ng)
                self.assertLessEqual(c_lvp.count, 14)
                out_l_rg = lvp(t_ng.clone().requires_grad_(True))
                for f_ng, f_rg in (
                    (out_l_ng.alpha_t, out_l_rg.alpha_t),
                    (out_l_ng.sigma_t, out_l_rg.sigma_t),
                    (out_l_ng.d_alpha_t, out_l_rg.d_alpha_t),
                    (out_l_ng.d_sigma_t, out_l_rg.d_sigma_t),
                ):
                    self.assertTrue(torch.equal(f_ng, f_rg.detach()))

        for n_sub in (0.5, 0.25):
            with self.subTest(sched="Poly", n=n_sub):
                p_sub = PolynomialConvexScheduler(n=n_sub)
                t_p = torch.tensor(
                    [0.0, 1e-44, 0.5, 1.0 - 2.0**-24, 1.0], dtype=torch.float32
                )
                with _CountOps() as c_p:
                    out_p = p_sub(t_p)
                self.assertLessEqual(c_p.count, 19)
                # Near t = 1 (1 - 2^-24), float64 single-pass sigma_t stays within 1 ULP of exact n * 2^-24
                self.assertAlmostEqual(
                    out_p.sigma_t[3].item(),
                    1.0 - (1.0 - 2.0**-24) ** n_sub,
                    delta=1e-12,
                )
                self.assertEqual(out_p.sigma_t[4].item(), 0.0)
                self.assertTrue(torch.isposinf(out_p.d_alpha_t[0]))
                # Sibling gradient at t = 0 stays isolated
                t_pg = t_p.clone().requires_grad_(True)
                out_pg = p_sub(t_pg)
                (gp_sig,) = torch.autograd.grad(
                    out_pg.sigma_t[2:].sum(), (t_pg,), retain_graph=True
                )
                self.assertTrue(torch.isfinite(gp_sig).all())
                self.assertEqual(gp_sig[0].item(), 0.0)
        # Tiny n (< 1/16) keeps the full -expm1(n * log(t)) path so sigma_t at t = 1 - 2^-24 stays <= 1e-6 rel
        t_near1 = torch.tensor([1.0 - 2.0**-24], dtype=torch.float32)
        sig_tiny_n = PolynomialConvexScheduler(n=1e-5)(t_near1).sigma_t.item()
        ref_tiny_n = -math.expm1(1e-5 * math.log1p(-(2.0**-24)))
        self.assertLess(abs(sig_tiny_n - ref_tiny_n) / ref_tiny_n, 1e-6)

        # make_fx (real/fake/symbolic) traced without requires_grad still keeps endpoint
        # gradient isolation when replayed with requires_grad=True at t = [0.2, 1.0].
        from torch.fx.experimental.proxy_tensor import make_fx

        for sched_fx, exp_g in (
            (VPScheduler(0.1, 20.0), -0.012695456),
            (LinearVPScheduler(), -0.20412414),
        ):
            for mode_fx in ("real", "fake", "symbolic"):
                with self.subTest(sched=type(sched_fx).__name__, mode=mode_fx):
                    gm_fx = make_fx(
                        lambda tt: sched_fx(tt).sigma_t, tracing_mode=mode_fx
                    )(torch.tensor([0.2, 0.5]))
                    z_fx = torch.tensor(0.0, requires_grad=True)
                    (g_fx,) = torch.autograd.grad(
                        gm_fx(torch.tensor([0.2, 1.0]) + z_fx)[0], (z_fx,)
                    )
                    torch.testing.assert_close(
                        g_fx, torch.tensor(exp_g), rtol=1e-5, atol=1e-6
                    )

        # Subnormal beta_min keeps d_sigma_t(1.0) == -inf (never 0 / 0 = NaN) without grad
        for dtype in (torch.float32, torch.float64):
            fi_sb = torch.finfo(dtype)
            q_sb = float(fi_sb.tiny) * float(fi_sb.eps)
            ds1 = VPScheduler(q_sb, 1.0)(torch.tensor([1.0], dtype=dtype)).d_sigma_t
            self.assertTrue(torch.isneginf(ds1).all())

        # Compiled VPScheduler with non-grad sample still keeps endpoint gradient isolation
        try:
            vp_c = VPScheduler(0.1, 20.0)
            c_vp = torch.compile(
                lambda tt: vp_c(tt).sigma_t, fullgraph=True, backend="aot_eager"
            )
            t_c = torch.tensor([0.2, 1.0], requires_grad=True)
            (g_c,) = torch.autograd.grad(c_vp(t_c)[0], (t_c,))
            self.assertEqual(g_c[1].item(), 0.0)
        finally:
            torch._dynamo.reset()

        # Concise __repr__ for all five built-in schedulers
        self.assertEqual(repr(CondOTScheduler()), "CondOTScheduler()")
        self.assertEqual(
            repr(PolynomialConvexScheduler(n=2.0)), "PolynomialConvexScheduler(n=2.0)"
        )
        self.assertEqual(
            repr(VPScheduler(beta_min=0.1, beta_max=20.0)),
            "VPScheduler(beta_min=0.1, beta_max=20.0)",
        )
        self.assertEqual(repr(LinearVPScheduler()), "LinearVPScheduler()")
        self.assertEqual(repr(CosineScheduler()), "CosineScheduler()")

        # Extreme huge-beta, subnormal-beta, and near-overflow B==b schedules keep exact tail limits.
        for dtype in (torch.float32, torch.float64):
            finfo = torch.finfo(dtype)
            m_max = float(finfo.max)
            q_sub = float(finfo.tiny) * float(finfo.eps)
            ext_pairs = [(0.5 * m_max, 0.75 * m_max), (q_sub, 2.0 * q_sub)]
            if dtype == torch.float32:
                ext_pairs.append((1e-37, 1e-37))
            for b_min, b_max in ext_pairs:
                with self.subTest(dtype=dtype, b_min=b_min, b_max=b_max):
                    t_ext = torch.tensor([float("-inf"), 0.5], dtype=dtype)
                    out_ext = VPScheduler(b_min, b_max)(t_ext)
                    self.assertEqual(out_ext.alpha_t[0].item(), 0.0)
                    self.assertEqual(out_ext.sigma_t[0].item(), 1.0)
                    self.assertEqual(out_ext.d_alpha_t[0].item(), 0.0)
                    self.assertEqual(out_ext.d_sigma_t[0].item(), 0.0)

    def test_fast_paths_keep_masked_results_and_endpoint_isolation(self) -> None:
        """No-grad fast paths equal the masked autograd path bit for bit, and
        requires_grad, torch.jit.trace, forward AD and pre-dispatch make_fx keep the
        t = 1 surrogate; scaled float16 backward through d_alpha_t and d_sigma_t stays
        finite on the single float64 Poly pass."""
        import warnings

        import torch.autograd.forward_ad as fw_ad
        from torch.fx.experimental.proxy_tensor import make_fx

        int_view = {
            torch.float16: torch.int16,
            torch.bfloat16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }
        fields = ("alpha_t", "sigma_t", "d_alpha_t", "d_sigma_t")
        for sched in (
            VPScheduler(0.1, 20.0),
            VPScheduler(1.0, 1.0),
            VPScheduler(2.0**-120, 2.0**-120 + 2.0**-118),
            LinearVPScheduler(),
            PolynomialConvexScheduler(0.5),
        ):
            for dtype in int_view:
                with self.subTest(sched=type(sched).__name__, dtype=dtype):
                    fi = torch.finfo(dtype)
                    steps = torch.arange(1, 257, dtype=torch.float64) * float(fi.eps)
                    t = torch.cat(
                        [
                            torch.linspace(-2.0, 2.0, 4001, dtype=torch.float64),
                            1.0 - steps / 2,
                            1.0 + steps,
                            -1.0 + steps / 2,
                            torch.tensor([-0.0, 1.5, math.inf, -math.inf, math.nan]),
                        ]
                    ).to(dtype)
                    with torch.no_grad():
                        out_ng = sched(t)
                    out_rg = sched(t.clone().requires_grad_(True))
                    for name in fields:
                        a = getattr(out_ng, name).view(int_view[dtype])
                        b = getattr(out_rg, name).detach().view(int_view[dtype])
                        self.assertTrue(
                            torch.equal(a, b),
                            msg=f"{name} differs at t = {t[a != b][:4].tolist()}",
                        )

        def vp_dsigma(t: float, b: float, big_b: float) -> float:
            s = 1.0 - t
            big_t = 0.5 * s * s * (big_b - b) + s * b
            d_big_t = -s * (big_b - b) - b
            return 0.5 * d_big_t * math.exp(-big_t) / math.sqrt(-math.expm1(-big_t))

        for sched, exp_g in (
            (VPScheduler(0.1, 20.0), vp_dsigma(0.2, 0.1, 20.0)),
            (VPScheduler(1.0, 1.0), vp_dsigma(0.2, 1.0, 1.0)),
            (LinearVPScheduler(), -0.2 / math.sqrt(0.96)),
        ):
            name_s = repr(sched)
            with self.subTest(sched=name_s, case="requires_grad"):
                z = torch.tensor(0.0, requires_grad=True)
                (g,) = torch.autograd.grad(
                    sched(torch.tensor([0.2, 1.0]) + z).sigma_t[0], (z,)
                )
                torch.testing.assert_close(g, torch.tensor(exp_g), rtol=1e-5, atol=0.0)
            with self.subTest(sched=name_s, case="make_fx_pre_dispatch"):
                # make_fx(pre_dispatch=True) keeps its proxy mode off the regular
                # mode stack on PyTorch 2.1-2.4.
                gm = make_fx(
                    lambda tt: sched(tt).sigma_t, tracing_mode="real", pre_dispatch=True
                )(torch.tensor([0.2, 0.5]))
                z = torch.tensor(0.0, requires_grad=True)
                (g,) = torch.autograd.grad(gm(torch.tensor([0.2, 1.0]) + z)[0], (z,))
                torch.testing.assert_close(g, torch.tensor(exp_g), rtol=1e-5, atol=0.0)
            jit_trace = getattr(torch.jit, "trace", None)
            if jit_trace is not None:
                with self.subTest(sched=name_s, case="jit_trace"):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        traced = jit_trace(
                            lambda tt: sched(tt).sigma_t,
                            (torch.tensor([0.2, 0.5]),),
                            check_trace=False,
                        )
                    z = torch.tensor(0.0, requires_grad=True)
                    (g,) = torch.autograd.grad(
                        traced(torch.tensor([0.2, 1.0]) + z)[0], (z,)
                    )
                    torch.testing.assert_close(
                        g, torch.tensor(exp_g), rtol=1e-5, atol=0.0
                    )
            with self.subTest(sched=name_s, case="forward_ad"):
                with fw_ad.dual_level():
                    out = sched(
                        fw_ad.make_dual(torch.tensor([0.2, 1.0]), torch.ones(2))
                    )
                    tangent = fw_ad.unpack_dual(out.sigma_t).tangent
                self.assertEqual(tangent[1].item(), 0.0)
                torch.testing.assert_close(
                    tangent[0], torch.tensor(exp_g), rtol=1e-5, atol=0.0
                )

        # GradScaler-style float16 backward through d_alpha_t and d_sigma_t together.
        for n in (0.0625, 0.25, 0.5, 0.9):
            for tv in (0.75, 1.0):
                with self.subTest(n=n, t=tv, case="fp16_scaled_backward"):
                    t16 = torch.tensor([tv], dtype=torch.float16, requires_grad=True)
                    o16 = PolynomialConvexScheduler(n)(t16)
                    (g16,) = torch.autograd.grad(
                        (32768.0 * (o16.d_alpha_t - o16.d_sigma_t)).sum(), (t16,)
                    )
                    torch.testing.assert_close(
                        g16.double(),
                        torch.tensor(
                            [2.0 * 32768.0 * n * (n - 1.0) * tv ** (n - 2.0)],
                            dtype=torch.float64,
                        ),
                        rtol=1e-3,
                        atol=0.0,
                    )

    def test_poly_single_pass_accuracy_and_bare_repr(self) -> None:
        """The single float64 Poly pass (0.0625 <= n < 1, non-float64 t) keeps exact
        interior derivatives and <= 1 float32 ULP near t = 1 on both sides of the
        cutoff, float64 t keeps the cancellation-free path, and __repr__ works on
        instances without __init__ state."""
        t_mid = torch.tensor([0.5], dtype=torch.float32)
        for n in (0.25, 0.5):
            out_mid = PolynomialConvexScheduler(n)(t_mid)
            exp_da = torch.tensor([n * 0.5 ** (n - 1.0)], dtype=torch.float32)
            torch.testing.assert_close(out_mid.d_alpha_t, exp_da, rtol=1e-6, atol=0.0)
            torch.testing.assert_close(out_mid.d_sigma_t, -exp_da, rtol=1e-6, atol=0.0)
        t_c = torch.tensor([1.0 - 2.0**-24], dtype=torch.float32)
        for n in (0.0625, 0.0625 * (1.0 - 2.0**-20), 1e-4):
            ref = torch.tensor(
                [-math.expm1(n * math.log1p(-(2.0**-24)))], dtype=torch.float32
            )
            got = PolynomialConvexScheduler(n)(t_c).sigma_t
            lo = torch.nextafter(ref, torch.zeros(1))
            hi = torch.nextafter(ref, torch.ones(1))
            self.assertTrue(bool(((got >= lo) & (got <= hi)).all()), msg=f"n={n}")

        # n = 1 is outside the pass: Poly(1) keeps CondOT's d_alpha_t = 1 at t = 0.
        out_one = PolynomialConvexScheduler(1.0)(torch.tensor([0.0, 0.5]))
        self.assertEqual(out_one.d_alpha_t.tolist(), [1.0, 1.0])

        t64 = torch.tensor([1.0 - 2.0**-53, 1.0 - 2.0**-40], dtype=torch.float64)
        for n in (0.5, 0.25):
            sigma = PolynomialConvexScheduler(n)(t64).sigma_t
            expected = torch.tensor(
                [
                    -math.expm1(n * math.log1p(-(2.0**-53))),
                    -math.expm1(n * math.log1p(-(2.0**-40))),
                ],
                dtype=torch.float64,
            )
            torch.testing.assert_close(sigma, expected, rtol=1e-14, atol=0.0)

        self.assertEqual(
            repr(object.__new__(VPScheduler)),
            "VPScheduler(beta_min=None, beta_max=None)",
        )
        self.assertEqual(
            repr(object.__new__(PolynomialConvexScheduler)),
            "PolynomialConvexScheduler(n=None)",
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

    def test_dynamic_compile_extreme_exponents_vp_2nd_order_uint8_and_complex_snr_inverse(
        self,
    ) -> None:
        """Verify dynamic fullgraph compile, extreme Poly/VP exponents, 2nd-order VP snr_inverse, uint8, and complex inverses."""
        # 1. Dynamic fullgraph compile on Poly(0.5/1.5/2.0/1e-30) & inline Poly/VP construction
        s05 = PolynomialConvexScheduler(0.5)
        s15 = PolynomialConvexScheduler(1.5)
        s20 = PolynomialConvexScheduler(2.0)
        for fn, inp in (
            (
                lambda t: s05(t).alpha_t,
                torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            ),
            (
                lambda t: s15(t).d_alpha_t,
                torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            ),
            (
                lambda k: s20.kappa_inverse(k),
                torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            ),
            (
                lambda s: s20.snr_inverse(s),
                torch.tensor([0.0, 1.0, float("inf")], dtype=torch.float64),
            ),
        ):
            try:
                cf = torch.compile(
                    fn, fullgraph=True, dynamic=True, backend="aot_eager"
                )
                xe = inp.clone().requires_grad_(True)
                xc = inp.clone().requires_grad_(True)
                (ge,) = torch.autograd.grad(fn(xe)[1], (xe,))
                (gc,) = torch.autograd.grad(cf(xc)[1], (xc,))
                torch.testing.assert_close(gc, ge, rtol=1e-12, atol=1e-12)
                self.assertEqual(float(gc[0].item()), 0.0)
            finally:
                torch._dynamo.reset()

        torch_mm = tuple(
            int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
        )
        try:
            s30 = PolynomialConvexScheduler(1e-30)
            cf30 = torch.compile(
                lambda t: s30(t).d_alpha_t,
                fullgraph=True,
                dynamic=True,
                backend="aot_eager",
            )
            t30 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
            out30 = cf30(t30)
            self.assertTrue(torch.isfinite(out30[1:]).all())

            if torch_mm >= (2, 4):
                cf_init_p = torch.compile(
                    lambda t, n: PolynomialConvexScheduler(n)(t).alpha_t,
                    fullgraph=True,
                    dynamic=True,
                    backend="aot_eager",
                )
                cf_init_v = torch.compile(
                    lambda t, b, B: VPScheduler(b, B)(t).alpha_t,
                    fullgraph=True,
                    dynamic=True,
                    backend="aot_eager",
                )
                t_in = torch.tensor([0.2, 0.5])
                torch.testing.assert_close(
                    cf_init_p(t_in, 2.0), PolynomialConvexScheduler(2.0)(t_in).alpha_t
                )
                torch.testing.assert_close(
                    cf_init_v(t_in, 0.1, 20.0), VPScheduler(0.1, 20.0)(t_in).alpha_t
                )
        finally:
            torch._dynamo.reset()

        # 2. VP.snr_inverse 2nd-order AD at unselected snr=+inf / 1e20 / 1e155 and tiny-beta T/scale overflow
        for dt, hi_s in (
            (torch.float32, [1.0, 1e20, 1e38, float("inf")]),
            (torch.float64, [1.0, 1e155, 1e300, float("inf")]),
        ):
            s_vp = torch.tensor(hi_s, dtype=dt, requires_grad=True)
            y_vp = VPScheduler().snr_inverse(s_vp)
            (g1,) = torch.autograd.grad(y_vp[0], (s_vp,), create_graph=True)
            (g2,) = torch.autograd.grad(g1[0], (s_vp,))
            self.assertTrue(torch.isfinite(g2).all())
            torch.testing.assert_close(
                g2[1:], torch.zeros_like(g2[1:]), rtol=0.0, atol=0.0
            )
        # Tiny-beta VP.snr_inverse: b=B=1e-38 overflows float32 -> -inf; b=0 keeps finite exact value; snr=+inf -> 1.0
        r_v_eq = VPScheduler(1e-38, 1e-38).snr_inverse(
            torch.tensor([0.01], dtype=torch.float32)
        )
        self.assertTrue(torch.isneginf(r_v_eq).all())
        for B_v, dt in ((1e-38, torch.float32), (1e-307, torch.float64)):
            r_v = VPScheduler(0.0, B_v).snr_inverse(torch.tensor([0.01], dtype=dt))
            exp_t = 1.0 - (math.sqrt(2.0) / math.sqrt(B_v)) * math.sqrt(
                math.log1p(1.0 / (0.01 * 0.01))
            )
            self.assertTrue(torch.isfinite(r_v).all())
            torch.testing.assert_close(
                r_v, torch.tensor([exp_t], dtype=dt), rtol=1e-5, atol=0.0
            )
        for sched_inf, dt in (
            (VPScheduler(1e-80, 0.0), torch.float32),
            (VPScheduler(0.0, 1e-40), torch.float32),
            (VPScheduler(0.0, 1e-309), torch.float64),
        ):
            r_inf = sched_inf.snr_inverse(torch.tensor([float("inf")], dtype=dt))
            torch.testing.assert_close(
                r_inf, torch.tensor([1.0], dtype=dt), rtol=0.0, atol=0.0
            )

        # Declining VP(1, 0) derivative avoids cancellation near t = 0, and VP(0.1, 20)
        # tail t = 1e38 isolates sibling gradients cleanly.
        t_tiny = torch.tensor([1e-30], dtype=torch.float64)
        da_dec = VPScheduler(1.0, 0.0)(t_tiny).d_alpha_t
        self.assertGreater(da_dec.item(), 0.0)
        torch.testing.assert_close(
            da_dec,
            torch.tensor([0.5 * 1e-30 * math.exp(-0.25)], dtype=torch.float64),
            rtol=1e-6,
            atol=0.0,
        )
        t_tail_g = torch.tensor([1e38, 0.5], dtype=torch.float32, requires_grad=True)
        out_tail_g = VPScheduler(0.1, 20.0)(t_tail_g)
        (g_tail_a,) = torch.autograd.grad(out_tail_g.alpha_t[1], (t_tail_g,))
        self.assertEqual(float(g_tail_a[0].item()), 0.0)
        self.assertTrue(torch.isfinite(g_tail_a[1]))

        # bfloat16 Poly non-dyadic exponent accuracy (1.1, 257), extreme Poly(1e-310)
        # kappa_inverse reverse AD & JVP, integer snr_inverse, and default=fp16 int64.
        t_bf = torch.tensor([0.5], dtype=torch.bfloat16)
        torch.testing.assert_close(
            PolynomialConvexScheduler(1.1)(t_bf).alpha_t.float(),
            torch.tensor([0.5**1.1], dtype=torch.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        k_u = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, requires_grad=True)
        y_u = PolynomialConvexScheduler(1e-310).kappa_inverse(k_u)
        torch.testing.assert_close(
            y_u, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        (g_u,) = torch.autograd.grad(y_u[1], (k_u,))
        torch.testing.assert_close(g_u, torch.zeros_like(g_u), rtol=0.0, atol=0.0)
        jvp_u = torch.func.jvp(
            PolynomialConvexScheduler(1e-310).kappa_inverse,
            (torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),),
            (torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),),
        )[1]
        torch.testing.assert_close(jvp_u, torch.zeros_like(jvp_u), rtol=0.0, atol=0.0)
        s_39 = torch.tensor([1e38], dtype=torch.float32, requires_grad=True)
        y_39 = PolynomialConvexScheduler(1e-39).snr_inverse(s_39)
        (g_39,) = torch.autograd.grad(y_39.sum(), (s_39,))
        self.assertTrue(torch.isfinite(y_39).all() and torch.isfinite(g_39).all())
        torch.testing.assert_close(
            CondOTScheduler().snr_inverse(torch.tensor([0, 1], dtype=torch.int64)),
            torch.tensor([0.0, 0.5]),
        )
        orig_def = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            for n_int in (1e-5, 1e-40, 1e39):
                ki = PolynomialConvexScheduler(n_int).kappa_inverse(
                    torch.tensor([0, 1], dtype=torch.int64)
                )
                torch.testing.assert_close(
                    ki,
                    torch.tensor([0.0, 1.0], dtype=torch.float16),
                    rtol=0.0,
                    atol=0.0,
                )
        finally:
            torch.set_default_dtype(orig_def)
        self.assertTrue(
            torch.isnan(
                LinearVPScheduler()(torch.tensor([2], dtype=torch.uint8)).sigma_t
            ).all()
        )
        # Tiny-beta VP.snr_inverse reverse AD & JVP (CPU & CUDA), Poly(1e-310).snr_inverse,
        # bool input on Poly(0.5), and large-beta VP(1e200, 2e200) tail isolation.
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devs:
            for b_t, B_t, dt_t in (
                (0.0, 1e-40, torch.float32),
                (0.0, 1e-50, torch.float32),
                (1e-40, 1e-40, torch.float32),
                (0.0, 1e-309, torch.float64),
            ):
                x_t = torch.tensor(
                    [0.01, 1.0, float("inf")],
                    dtype=dt_t,
                    device=dev,
                    requires_grad=True,
                )
                y_t = VPScheduler(b_t, B_t).snr_inverse(x_t)
                (g_inf,) = torch.autograd.grad(y_t[2], (x_t,), retain_graph=True)
                self.assertTrue(torch.isfinite(g_inf).all())
                if b_t == 0.0:
                    (g_mid,) = torch.autograd.grad(y_t[1], (x_t,))
                    self.assertTrue(torch.isfinite(g_mid).all())
                    self.assertGreater(g_mid[1].item(), 0.0)
            x_j64 = torch.tensor(
                [0.01, 1.0, float("inf")], dtype=torch.float64, device=dev
            )
            j_64 = torch.func.jvp(
                VPScheduler(0.0, 1e-308).snr_inverse,
                (x_j64,),
                (torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64, device=dev),),
            )[1]
            self.assertTrue(torch.isfinite(j_64).all())
            x_p310 = torch.tensor(
                [0.5, 1.0, 1e300, 1.7e308],
                dtype=torch.float64,
                device=dev,
                requires_grad=True,
            )
            y_p310 = PolynomialConvexScheduler(1e-310).snr_inverse(x_p310)
            self.assertGreater(y_p310[3].item(), 1e-26)
            (g_p310,) = torch.autograd.grad(y_p310[0], (x_p310,))
            self.assertTrue(torch.isfinite(g_p310).all())
            j_p310 = torch.func.jvp(
                PolynomialConvexScheduler(1e-310).snr_inverse,
                (x_p310.detach(),),
                (torch.ones_like(x_p310),),
            )[1]
            self.assertTrue(torch.isfinite(j_p310).all())
            out_bool = PolynomialConvexScheduler(0.5)(
                torch.tensor([False, True], dtype=torch.bool, device=dev)
            )
            self.assertTrue(torch.isposinf(out_bool.d_alpha_t[0]))
            self.assertAlmostEqual(out_bool.d_alpha_t[1].item(), 0.5, places=6)
            t_huge_vp = torch.tensor(
                [1e150, 0.5], dtype=torch.float64, device=dev, requires_grad=True
            )
            out_hvp = VPScheduler(1e200, 2e200)(t_huge_vp)
            (g_hvp,) = torch.autograd.grad(out_hvp.alpha_t[1], (t_huge_vp,))
            self.assertEqual(g_hvp[0].item(), 0.0)
            # NaN/negative snr stays NaN when scale < tiny; b==0 with B=1e-77 avoids sqrt(2/B) fp32 overflow
            y_nan_tiny = VPScheduler(1e-40, 1e-40).snr_inverse(
                torch.tensor(
                    [float("nan"), -1.0, float("-inf")], dtype=torch.float32, device=dev
                )
            )
            self.assertTrue(torch.isnan(y_nan_tiny).all())
            x_77 = torch.tensor(
                [1.0, 1e20, float("inf")],
                dtype=torch.float32,
                device=dev,
                requires_grad=True,
            )
            y_77 = VPScheduler(0.0, 1e-77).snr_inverse(x_77)
            self.assertTrue(torch.isfinite(y_77[1]))
            (g_77_inf,) = torch.autograd.grad(y_77[2], (x_77,), retain_graph=True)
            torch.testing.assert_close(
                g_77_inf, torch.zeros_like(g_77_inf), rtol=0.0, atol=0.0
            )
            (g_77_mid,) = torch.autograd.grad(y_77[1], (x_77,))
            torch.testing.assert_close(
                g_77_mid[1].item(), 0.04472136, rtol=1e-4, atol=1e-5
            )
            j_77 = torch.func.jvp(
                VPScheduler(0.0, 1e-77).snr_inverse,
                (x_77.detach(),),
                (torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev),),
            )[1]
            torch.testing.assert_close(j_77[1].item(), 0.04472136, rtol=1e-4, atol=1e-5)
        orig_def2 = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            a_i64 = PolynomialConvexScheduler(1.5)(
                torch.tensor([2], dtype=torch.int64)
            ).alpha_t
            self.assertAlmostEqual(a_i64.item(), 2.0**1.5, places=15)
        finally:
            torch.set_default_dtype(orig_def2)

        # 3. Poly extreme exponents (1/n > finfo.max, n > finfo.max, small-t grad isolation, large-snr grad)
        k16 = PolynomialConvexScheduler(1e-5).kappa_inverse(
            torch.tensor([0.0, 0.5, 1.0], dtype=torch.float16)
        )
        torch.testing.assert_close(
            k16, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float16), rtol=0.0, atol=0.0
        )
        k32 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
        y32 = PolynomialConvexScheduler(1e-40).kappa_inverse(k32)
        (gk32,) = torch.autograd.grad(y32[1], (k32,))
        torch.testing.assert_close(gk32, torch.zeros_like(gk32), rtol=0.0, atol=0.0)
        for dt_p in (torch.float32, torch.bfloat16):
            o39 = PolynomialConvexScheduler(1e39)(
                torch.tensor([0.0, 0.5, 1.0], dtype=dt_p)
            )
            torch.testing.assert_close(
                o39.alpha_t, torch.tensor([0.0, 0.0, 1.0], dtype=dt_p)
            )
            torch.testing.assert_close(
                o39.d_alpha_t[:2], torch.zeros((2,), dtype=dt_p), rtol=0.0, atol=0.0
            )
            self.assertTrue(torch.isposinf(o39.d_alpha_t[2]))

        t_small = torch.tensor([1e-26, 0.5], dtype=torch.float32, requires_grad=True)
        (g_small,) = torch.autograd.grad(
            PolynomialConvexScheduler(0.5)(t_small).d_alpha_t[1], (t_small,)
        )
        self.assertEqual(float(g_small[0].item()), 0.0)
        t_sub = torch.tensor([1e-40, 0.5], dtype=torch.float32, requires_grad=True)
        out_sub = PolynomialConvexScheduler(1e-30)(t_sub)
        torch.testing.assert_close(
            out_sub.d_alpha_t[0],
            torch.tensor(1e10, dtype=torch.float32),
            rtol=1e-5,
            atol=0.0,
        )
        (g_sub,) = torch.autograd.grad(out_sub.alpha_t[1], (t_sub,))
        self.assertEqual(float(g_sub[0].item()), 0.0)

        for n_v, sv in ((2.0**-80, 2.0**80), (1e-30, 1e30)):
            s_hi = torch.tensor([sv], dtype=torch.float32, requires_grad=True)
            y_hi = PolynomialConvexScheduler(n_v).snr_inverse(s_hi)
            (g_hi,) = torch.autograd.grad(y_hi.sum(), (s_hi,))
            exp_g = (
                (1.0 / n_v) * math.exp(-math.log1p(1.0 / sv) / n_v) / (sv * (1.0 + sv))
            )
            torch.testing.assert_close(
                g_hi, torch.tensor([exp_g], dtype=torch.float32), rtol=1e-4, atol=0.0
            )

        # 4. VP extreme beta_max, declining 1e308, constant t=-1e20, tail t=1e38, b=0 tiny B, uint8
        o_big = VPScheduler(0.1, 1e40)(torch.tensor([1.0], dtype=torch.float32))
        self.assertEqual((o_big.alpha_t.item(), o_big.sigma_t.item()), (1.0, 0.0))
        o_dec = VPScheduler(1e308, 0.0)(torch.tensor([1.0], dtype=torch.float64))
        self.assertEqual((o_dec.alpha_t.item(), o_dec.sigma_t.item()), (1.0, 0.0))
        o_const = VPScheduler(5.0, 5.0)(torch.tensor([-1e20], dtype=torch.float32))
        self.assertEqual(
            (
                o_const.alpha_t.item(),
                o_const.sigma_t.item(),
                o_const.d_alpha_t.item(),
                o_const.d_sigma_t.item(),
            ),
            (0.0, 1.0, 0.0, 0.0),
        )
        o_tail = VPScheduler(0.1, 20.0)(torch.tensor([1e38], dtype=torch.float32))
        self.assertEqual(
            (
                o_tail.alpha_t.item(),
                o_tail.sigma_t.item(),
                o_tail.d_alpha_t.item(),
                o_tail.d_sigma_t.item(),
            ),
            (0.0, 1.0, 0.0, 0.0),
        )
        o_b0 = VPScheduler(0.0, 1e-40)(torch.tensor([1e20], dtype=torch.float32))
        torch.testing.assert_close(
            o_b0.alpha_t, torch.tensor([math.exp(-0.25)], dtype=torch.float32)
        )
        torch.testing.assert_close(
            o_b0.sigma_t,
            torch.tensor([math.sqrt(-math.expm1(-0.5))], dtype=torch.float32),
        )

        # 5. uint8 inputs (CondOT, LinearVP, VP) never wrap -1 to 255
        t_u8 = torch.tensor([0, 1], dtype=torch.uint8)
        torch.testing.assert_close(
            CondOTScheduler()(t_u8).d_sigma_t, torch.tensor([-1.0, -1.0])
        )
        lvp_u8 = LinearVPScheduler()(t_u8)
        self.assertEqual(lvp_u8.d_sigma_t[0].item(), 0.0)
        self.assertTrue(torch.isneginf(lvp_u8.d_sigma_t[1]))
        vp_u8 = VPScheduler(0.1, 20.0)(t_u8)
        self.assertGreater(vp_u8.d_alpha_t[0].item(), 0.0)
        self.assertLess(vp_u8.d_sigma_t[0].item(), 0.0)

        # 6. Complex snr_inverse (CondOT, Poly, LinearVP) and Poly(0.5) jvp at snr=-1
        zc = torch.tensor([1.0 + 0.5j], dtype=torch.complex64)
        for sched in (
            CondOTScheduler(),
            PolynomialConvexScheduler(2.0),
            LinearVPScheduler(),
        ):
            tc = sched.snr_inverse(zc)
            self.assertEqual(tc.dtype, torch.complex64)
            out_c = sched(tc)
            torch.testing.assert_close(
                out_c.alpha_t / out_c.sigma_t, zc, rtol=1e-4, atol=1e-4
            )
        tang_m1 = torch.func.jvp(
            PolynomialConvexScheduler(0.5).snr_inverse,
            (torch.tensor([0.5, -1.0], dtype=torch.float64),),
            (torch.tensor([1.0, 0.0], dtype=torch.float64),),
        )[1]
        self.assertEqual(float(tang_m1[1].item()), 0.0)
        self.assertTrue(torch.isfinite(tang_m1[0]))

        # 7. Subnormal VP(b, b) & VP(0, 1e-50) round-trips + finite grads and large complex LinearVP
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devs:
            for dt_s, b_s, B_s in (
                (torch.float32, 1e-38, 1e-38),
                (torch.float64, 1e-310, 1e-310),
                (torch.float32, 0.0, 1e-50),
            ):
                vp_s = VPScheduler(b_s, B_s)
                y_s = vp_s(torch.tensor([0.75], dtype=dt_s, device=dev))
                snr_s = torch.cat(
                    [
                        (y_s.alpha_t / y_s.sigma_t).detach(),
                        torch.tensor([float("inf")], dtype=dt_s, device=dev),
                    ]
                ).requires_grad_(True)
                t_s = vp_s.snr_inverse(snr_s)
                torch.testing.assert_close(t_s[0].item(), 0.75, rtol=1e-4, atol=1e-4)
                (g_s0,) = torch.autograd.grad(t_s[0], (snr_s,), retain_graph=True)
                self.assertTrue(torch.isfinite(g_s0).all())
                self.assertGreater(g_s0[0].item(), 0.0)
                (g_s1,) = torch.autograd.grad(t_s[1], (snr_s,))
                torch.testing.assert_close(
                    g_s1, torch.zeros_like(g_s1), rtol=0.0, atol=0.0
                )
            for c_dt, mag in ((torch.complex64, 1e21), (torch.complex128, 1e160)):
                z_big = torch.tensor(
                    [complex(mag, 0.0), complex(mag, mag)], dtype=c_dt, device=dev
                )
                z_out = LinearVPScheduler().snr_inverse(z_big)
                torch.testing.assert_close(
                    z_out, torch.ones_like(z_out), rtol=1e-5, atol=1e-5
                )
            # Extreme min-subnormal b=B=5e-324 and VP(0, 1e-310) exact log-space value & grad
            s_min = torch.tensor(
                [math.exp(-0.5 * (math.log(5e-324) + math.log(0.25)))],
                dtype=torch.float64,
                device=dev,
                requires_grad=True,
            )
            t_min = VPScheduler(5e-324, 5e-324).snr_inverse(s_min)
            (g_min,) = torch.autograd.grad(t_min.sum(), (s_min,))
            torch.testing.assert_close(t_min[0].item(), 0.75, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                (s_min * g_min)[0].item(), 0.5, rtol=1e-12, atol=1e-12
            )
            s_b0 = torch.tensor(
                [math.exp(-0.5 * (math.log(1e-310) + math.log(0.125)))],
                dtype=torch.float64,
                device=dev,
                requires_grad=True,
            )
            t_b0 = VPScheduler(0.0, 1e-310).snr_inverse(s_b0)
            (g_b0,) = torch.autograd.grad(t_b0.sum(), (s_b0,))
            torch.testing.assert_close(t_b0[0].item(), 0.5, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                (s_b0 * g_b0)[0].item(), 0.5, rtol=1e-12, atol=1e-12
            )
            # Normal B = tiny / 2*tiny / 256*tiny with subnormal T at large SNR
            for dt_n in (torch.float32, torch.float64):
                tiny_n = float(torch.finfo(dt_n).tiny)
                for mul_b, q_n in (
                    (1.0, 0.125),
                    (2.0, 0.125),
                    (1.0, 2.0**-12),
                    (256.0, 2.0**-12),
                ):
                    B_n = mul_b * tiny_n
                    s_n = torch.tensor(
                        [math.sqrt(2.0) / math.sqrt(B_n) / q_n],
                        dtype=dt_n,
                        device=dev,
                        requires_grad=True,
                    )
                    y_n = VPScheduler(0.0, B_n).snr_inverse(s_n)
                    (g_n,) = torch.autograd.grad(y_n.sum(), (s_n,))
                    torch.testing.assert_close(
                        y_n[0].item(), 1.0 - q_n, rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        (s_n * g_n)[0].item(), q_n, rtol=1e-4, atol=1e-5
                    )

    def test_bf16_exponent_half_kappa_inverse_tiny_n_snr_minus_one_and_f64_poly_grad(
        self,
    ) -> None:
        """bf16 Poly exponents, half kappa_inverse, n < float32.tiny, snr = -1, and float64 Poly(n < 1) d_alpha_t."""
        # bfloat16 must not round the exponent (1.1 -> 1.1015625, 257 -> 256): compare with
        # the float64 value rounded once to bfloat16.
        for n, t_val in ((257.0, 0.69921875), (1.1, 0.30078125)):
            out = PolynomialConvexScheduler(n)(
                torch.tensor([t_val], dtype=torch.bfloat16)
            )
            exp_alpha = torch.tensor([t_val**n], dtype=torch.float64).to(torch.bfloat16)
            torch.testing.assert_close(out.alpha_t, exp_alpha, rtol=0.0, atol=0.0)
        # Half-precision kappa_inverse for an ordinary exponent: k ** (1 / 0.75).
        for dt in (torch.bfloat16, torch.float16):
            k = torch.tensor([0.0028820037841796875, 0.3, 0.9], dtype=dt)
            exp_k = (k.to(torch.float64) ** (1.0 / 0.75)).to(dt)
            torch.testing.assert_close(
                PolynomialConvexScheduler(0.75).kappa_inverse(k),
                exp_k,
                rtol=0.0,
                atol=0.0,
            )
        # float32 snr_inverse with 1 / n > float32.max (n is subnormal in float32).
        exp_39 = math.exp(-math.log1p(1.0 / 3.0e38) / 1e-39)
        torch.testing.assert_close(
            PolynomialConvexScheduler(1e-39).snr_inverse(
                torch.tensor([3.0e38], dtype=torch.float32)
            ),
            torch.tensor([exp_39], dtype=torch.float32),
            rtol=1e-6,
            atol=0.0,
        )
        # snr = -1 (kappa = -inf): NaN for non-integer 1 / n, +inf / -inf for even / odd 1 / n.
        m1 = torch.tensor([-1.0], dtype=torch.float64)
        for n_nan in (0.75, 3.0):
            self.assertTrue(
                torch.isnan(PolynomialConvexScheduler(n_nan).snr_inverse(m1)).all()
            )
        self.assertTrue(
            torch.isposinf(PolynomialConvexScheduler(0.5).snr_inverse(m1)).all()
        )
        self.assertTrue(
            torch.isneginf(PolynomialConvexScheduler(0.2).snr_inverse(m1)).all()
        )
        # float64 d_alpha_t of Poly(n < 1) stays within ~2 ulp of n * t ** (n - 1).
        for n in (0.001, 0.25, 0.5, 0.75):
            ts = [2.5e-29, 1e-10, 0.3] + ([5e-324] if n in (0.25, 0.5) else [])
            out64 = PolynomialConvexScheduler(n)(torch.tensor(ts, dtype=torch.float64))
            exp_d = torch.tensor([n * x ** (n - 1.0) for x in ts], dtype=torch.float64)
            torch.testing.assert_close(out64.d_alpha_t, exp_d, rtol=4.5e-16, atol=0.0)
            torch.testing.assert_close(out64.d_sigma_t, -exp_d, rtol=4.5e-16, atol=0.0)


if __name__ == "__main__":
    unittest.main()
