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
    CosineScheduler,
    edm_time_grid,
    LinearVPScheduler,
    logsnr_time_grid,
    PolynomialConvexScheduler,
    sample_logit_normal,
    sample_u_shaped,
    VPScheduler,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class _ConstantVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.ones_like(x)


class TestTimeSamplersAndGrids(unittest.TestCase):
    def _devices(self) -> tuple[str, ...]:
        return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

    def test_sample_logit_normal_distribution_oracles_and_determinism(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                g1 = torch.Generator(device=dev).manual_seed(2026)
                g2 = torch.Generator(device=dev).manual_seed(2026)
                t1 = sample_logit_normal(
                    (50000,),
                    mean=0.5,
                    std=0.75,
                    device=dev,
                    dtype=torch.float64,
                    eps=1e-6,
                    generator=g1,
                )
                t2 = sample_logit_normal(
                    (50000,),
                    mean=0.5,
                    std=0.75,
                    device=dev,
                    dtype=torch.float64,
                    eps=1e-6,
                    generator=g2,
                )
                self.assertTrue(torch.equal(t1, t2))
                self.assertEqual(t1.shape, (50000,))
                self.assertEqual(t1.dtype, torch.float64)
                self.assertEqual(t1.device.type, dev)
                self.assertGreaterEqual(t1.min().item(), 1e-6)
                self.assertLessEqual(t1.max().item(), 1.0 - 1e-6)

                # Independent inverse-logit oracle: logit(t) ~ N(mean=0.5, std=0.75).
                logits = torch.logit(t1)
                self.assertAlmostEqual(logits.mean().item(), 0.5, delta=0.02)
                self.assertAlmostEqual(logits.std().item(), 0.75, delta=0.02)

                # Low-precision dtypes stay strictly inside (0, 1) when eps > 0.
                for dt in (torch.float16, torch.bfloat16, torch.float32):
                    g_dt = torch.Generator(device=dev).manual_seed(77)
                    t_dt = sample_logit_normal(
                        4096,
                        mean=0.0,
                        std=4.0,
                        device=dev,
                        dtype=dt,
                        eps=1e-3,
                        generator=g_dt,
                    )
                    self.assertEqual(t_dt.dtype, dt)
                    self.assertGreater(t_dt.min().item(), 0.0)
                    self.assertLess(t_dt.max().item(), 1.0)
                g_bf = torch.Generator(device=dev).manual_seed(91)
                t_bf16_tail = sample_logit_normal(
                    64,
                    mean=-12.0,
                    std=0.01,
                    device=dev,
                    dtype=torch.bfloat16,
                    eps=1e-5,
                    generator=g_bf,
                )
                self.assertLess(t_bf16_tail.max().item(), 1e-4)
                self.assertGreater(t_bf16_tail.min().item(), 0.0)
                g_hi = torch.Generator(device=dev).manual_seed(92)
                t_fp32_hi = sample_logit_normal(
                    64,
                    mean=30.0,
                    std=0.01,
                    device=dev,
                    dtype=torch.float32,
                    eps=1e-12,
                    generator=g_hi,
                )
                self.assertLess(t_fp32_hi.max().item(), 1.0)

                # Empty shape works cleanly.
                t_empty = sample_logit_normal((0, 3), device=dev)
                self.assertEqual(t_empty.shape, (0, 3))

    def test_sample_u_shaped_beta_moment_oracles_and_determinism(self) -> None:
        # Analytic Beta(alpha, alpha): mean = 0.5, var = 1 / (4 * (2 * alpha + 1)).
        for dev in self._devices():
            for alpha in (0.001, 0.5, 1.0, 0.3, 2.5):
                with self.subTest(device=dev, alpha=alpha):
                    g1 = torch.Generator(device=dev).manual_seed(1337)
                    g2 = torch.Generator(device=dev).manual_seed(1337)
                    t1 = sample_u_shaped(
                        40000,
                        alpha=alpha,
                        device=dev,
                        dtype=torch.float64,
                        eps=1e-6,
                        generator=g1,
                    )
                    t2 = sample_u_shaped(
                        40000,
                        alpha=alpha,
                        device=dev,
                        dtype=torch.float64,
                        eps=1e-6,
                        generator=g2,
                    )
                    self.assertTrue(torch.equal(t1, t2))
                    self.assertEqual(t1.dtype, torch.float64)
                    self.assertGreaterEqual(t1.min().item(), 1e-6)
                    self.assertLessEqual(t1.max().item(), 1.0 - 1e-6)

                    expected_var = 1.0 / (4.0 * (2.0 * alpha + 1.0))
                    self.assertAlmostEqual(t1.mean().item(), 0.5, delta=0.015)
                    self.assertAlmostEqual(t1.var().item(), expected_var, delta=0.008)

                    # Arcsine alpha=0.5 has exact CDF F(0.25) = (2/pi) * arcsin(0.5) = 1/3.
                    if alpha == 0.5:
                        emp_cdf_quarter = (t1 <= 0.25).double().mean().item()
                        self.assertAlmostEqual(emp_cdf_quarter, 1.0 / 3.0, delta=0.01)

    def test_edm_time_grid_monotonicity_endpoints_and_solver_compat(self) -> None:
        schedulers = (
            CondOTScheduler(),
            CosineScheduler(),
            LinearVPScheduler(),
            VPScheduler(beta_min=0.1, beta_max=20.0),
        )
        for dev in self._devices():
            with self.subTest(device=dev):
                # Exact Karras et al. (2022, Eq. 5) noise-level oracle across all schedulers!
                N, rho, s_min, s_max = 32, 7.0, 0.002, 80.0
                idx = torch.arange(N, device=dev, dtype=torch.float64)
                sigmas = (
                    s_max ** (1.0 / rho)
                    + (idx / (N - 1)) * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))
                ) ** rho
                for sched in schedulers:
                    t = edm_time_grid(
                        N,
                        scheduler=sched,
                        sigma_min=s_min,
                        sigma_max=s_max,
                        rho=rho,
                        device=dev,
                        dtype=torch.float64,
                    )
                    self.assertEqual(t.shape, (N + 1,))
                    self.assertEqual(t[-1].item(), 1.0)
                    self.assertTrue((t[1:] > t[:-1]).all())
                    t_ref = sched.snr_inverse(1.0 / sigmas)
                    torch.testing.assert_close(t[:-1], t_ref, rtol=1e-10, atol=1e-10)
                    # Verify noise level sigma_t / alpha_t matches Karras sigmas directly!
                    out = sched(t[:-1])
                    torch.testing.assert_close(
                        out.sigma_t / out.alpha_t, sigmas, rtol=1e-8, atol=1e-8
                    )

                # num_steps=1 places t[0] at snr_inverse(1 / sigma_max) and t[1] at 1.0.
                g1 = edm_time_grid(1, device=dev, dtype=torch.float64)
                torch.testing.assert_close(
                    g1,
                    torch.tensor([1.0 / 81.0, 1.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # Low rho (0.25, 0.3) preserves exact sigma_min=0.002 without endpoint cancellation!
                for low_rho in (0.25, 0.3):
                    g_low = edm_time_grid(
                        32,
                        rho=low_rho,
                        sigma_min=0.002,
                        sigma_max=80.0,
                        device=dev,
                        dtype=torch.float64,
                    )
                    out_low = CondOTScheduler()(g_low[-2:-1])
                    self.assertAlmostEqual(
                        float((out_low.sigma_t / out_low.alpha_t).item()),
                        0.002,
                        delta=1e-12,
                    )

                # Larger rho concentrates strictly more points near t = 1.0.
                g_low_rho = edm_time_grid(20, rho=1.0, device=dev, dtype=torch.float64)
                g_high_rho = edm_time_grid(20, rho=7.0, device=dev, dtype=torch.float64)
                self.assertGreater(g_high_rho[10].item(), g_low_rho[10].item())

                # Compatible with ODESolver.sample(step_size=None, time_grid=...).
                solver = ODESolver(velocity_model=_ConstantVel())
                x0 = torch.zeros(3, 2, device=dev)
                x1 = solver.sample(
                    x_init=x0,
                    step_size=None,
                    method="euler",
                    time_grid=g_high_rho.float(),
                )
                expected_disp = float((g_high_rho[-1] - g_high_rho[0]).item())
                torch.testing.assert_close(
                    x1,
                    torch.full_like(x0, expected_disp),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_logsnr_time_grid_roundtrip_across_schedulers(self) -> None:
        schedulers = (
            CondOTScheduler(),
            CosineScheduler(),
            PolynomialConvexScheduler(n=2.0),
            LinearVPScheduler(),
            VPScheduler(beta_min=0.1, beta_max=20.0),
        )
        for dev in self._devices():
            for sched in schedulers:
                with self.subTest(device=dev, scheduler=type(sched).__name__):
                    # include_endpoints=False: exact uniform log-SNR round-trip!
                    lo, hi = -4.0, 4.0
                    grid_open = logsnr_time_grid(
                        10,
                        scheduler=sched,
                        logsnr_min=lo,
                        logsnr_max=hi,
                        include_endpoints=False,
                        device=dev,
                        dtype=torch.float64,
                    )
                    self.assertEqual(grid_open.shape, (11,))
                    self.assertTrue((grid_open[1:] > grid_open[:-1]).all())
                    out = sched(grid_open)
                    recovered_logsnr = 2.0 * torch.log(out.alpha_t / out.sigma_t)
                    expected_logsnr = torch.linspace(
                        lo, hi, 11, device=dev, dtype=torch.float64
                    )
                    torch.testing.assert_close(
                        recovered_logsnr, expected_logsnr, rtol=1e-5, atol=1e-5
                    )

                    # include_endpoints=True: starts at exact 0.0 and ends at exact 1.0.
                    grid_closed = logsnr_time_grid(
                        8,
                        scheduler=sched,
                        logsnr_min=lo,
                        logsnr_max=hi,
                        include_endpoints=True,
                        device=dev,
                        dtype=torch.float64,
                    )
                    self.assertEqual(grid_closed.shape, (9,))
                    self.assertEqual(grid_closed[0].item(), 0.0)
                    self.assertEqual(grid_closed[-1].item(), 1.0)
                    self.assertTrue((grid_closed[1:] > grid_closed[:-1]).all())

            # Edge sizes num_steps=1 and num_steps=2 with include_endpoints=True.
            torch.testing.assert_close(
                logsnr_time_grid(1, device=dev, dtype=torch.float64),
                torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64),
            )
            g2 = logsnr_time_grid(
                2, logsnr_min=-6.0, logsnr_max=6.0, device=dev, dtype=torch.float64
            )
            # Midpoint logsnr=0 -> alpha/sigma=1 -> t=0.5 for CondOTScheduler.
            torch.testing.assert_close(
                g2, torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float64)
            )

    def test_compile_fullgraph_and_zero_cuda_syncs(self) -> None:
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        try:
            for dev in self._devices():
                with self.subTest(device=dev):

                    def _run_all() -> tuple[torch.Tensor, ...]:
                        t_ln = sample_logit_normal((32,), device=dev)
                        t_u = sample_u_shaped((32,), alpha=0.5, device=dev)
                        t_b = sample_u_shaped((32,), alpha=0.3, device=dev)
                        g_edm = edm_time_grid(8, device=dev)
                        g_snr = logsnr_time_grid(8, device=dev)
                        return t_ln, t_u, t_b, g_edm, g_snr

                    compiled = torch.compile(
                        _run_all, backend="aot_eager", fullgraph=True
                    )
                    with torch.random.fork_rng(devices=all_cuda):
                        torch.manual_seed(42)
                        outs = compiled()
                    self.assertEqual(outs[0].shape, (32,))
                    self.assertEqual(outs[3].shape, (9,))
                    self.assertEqual(outs[4].shape, (9,))

                    # Collapsed BF16 grids must STILL fail loud inside torch.compile!
                    for grid_fn in (edm_time_grid, logsnr_time_grid):
                        bad_compiled = torch.compile(
                            lambda x, fn=grid_fn: x
                            + fn(32, device=x.device, dtype=x.dtype),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        with self.assertRaises(
                            (ValueError, torch._dynamo.exc.Unsupported)
                        ):
                            bad_compiled(
                                torch.zeros(33, device=dev, dtype=torch.bfloat16)
                            )

                    # Custom Scheduler subclasses must fail loud under torch.compile instead of
                    # returning unvalidated collapsed grids!
                    class _ZeroCustomSched(CondOTScheduler):
                        def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                            return torch.zeros_like(snr)

                    bad_custom = torch.compile(
                        lambda x: x
                        + logsnr_time_grid(
                            4,
                            scheduler=_ZeroCustomSched(),
                            device=x.device,
                            dtype=x.dtype,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with self.assertRaises(
                        (NotImplementedError, torch._dynamo.exc.Unsupported)
                    ):
                        bad_custom(torch.zeros(5, device=dev))
                    bad_custom_edm = torch.compile(
                        lambda x: x
                        + edm_time_grid(
                            4,
                            scheduler=_ZeroCustomSched(),
                            device=x.device,
                            dtype=x.dtype,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with self.assertRaises(
                        (NotImplementedError, torch._dynamo.exc.Unsupported)
                    ):
                        bad_custom_edm(torch.zeros(5, device=dev))

                    if dev == "cuda":
                        with torch.random.fork_rng(devices=all_cuda):
                            torch.manual_seed(42)
                            _ = sample_logit_normal((32,), device="cuda")
                            _ = sample_u_shaped((32,), alpha=0.5, device="cuda")
                            _ = edm_time_grid(8, device="cuda")
                            _ = logsnr_time_grid(8, device="cuda")
                            torch.cuda.synchronize()
                            torch.cuda.set_sync_debug_mode("error")
                            try:
                                _ = sample_logit_normal((32,), device="cuda")
                                _ = sample_u_shaped((32,), alpha=0.5, device="cuda")
                                _ = sample_u_shaped((32,), alpha=1.0, device="cuda")
                                _ = sample_u_shaped((32,), alpha=0.3, device="cuda")
                                _ = edm_time_grid(8, device="cuda")
                                _ = logsnr_time_grid(
                                    8, include_endpoints=True, device="cuda"
                                )
                                _ = logsnr_time_grid(
                                    8, include_endpoints=False, device="cuda"
                                )
                            finally:
                                torch.cuda.set_sync_debug_mode(0)

                        # Active default CUDA device must keep grids on CUDA with 0 syncs!
                        with torch.device("cuda"):
                            with torch.random.fork_rng(devices=all_cuda):
                                torch.manual_seed(43)
                                torch.cuda.synchronize()
                                torch.cuda.set_sync_debug_mode("error")
                                try:
                                    g_def_edm = edm_time_grid(8)
                                    g_def_snr = logsnr_time_grid(8)
                                    t_def_ln = sample_logit_normal((16,))
                                    t_def_u = sample_u_shaped((16,), alpha=0.3)
                                finally:
                                    torch.cuda.set_sync_debug_mode(0)
                            self.assertEqual(g_def_edm.device.type, "cuda")
                            self.assertEqual(g_def_snr.device.type, "cuda")
                            self.assertEqual(t_def_ln.device.type, "cuda")
                            self.assertEqual(t_def_u.device.type, "cuda")
        finally:
            torch._dynamo.reset()

    def test_extreme_alpha_sigma_rho_scalar_and_custom_scheduler(self) -> None:
        from flow_matching.path.scheduler import Scheduler, SchedulerOutput

        for dev in self._devices():
            with self.subTest(device=dev):
                g = torch.Generator(device=dev).manual_seed(55)
                # Very small and very large alpha stay 100% finite across fp16/fp32.
                t_tiny = sample_u_shaped(
                    (256,), alpha=1e-40, device=dev, dtype=torch.float32, generator=g
                )
                self.assertTrue(torch.isfinite(t_tiny).all())
                t_huge = sample_u_shaped(
                    (256,), alpha=1e39, device=dev, dtype=torch.float32, generator=g
                )
                self.assertTrue(torch.isfinite(t_huge).all())
                self.assertAlmostEqual(t_huge.mean().item(), 0.5, delta=0.05)

                # Scalar shape () and eps=0.0 work cleanly.
                t_scalar = sample_logit_normal((), eps=0.0, device=dev, generator=g)
                self.assertEqual(t_scalar.shape, ())

                # Large sigma_max=1e18 stays strictly increasing in float64 (no 1 - sigma/(1+sigma) cancellation).
                g_big = edm_time_grid(
                    10, sigma_max=1e18, device=dev, dtype=torch.float64
                )
                self.assertTrue((g_big[1:] > g_big[:-1]).all())

        # Extreme small rho & huge ints raise ValueError (not OverflowError).
        with self.assertRaises(ValueError):
            edm_time_grid(10, rho=1e-4)
        with self.assertRaises(ValueError):
            sample_logit_normal(4, mean=10**400)
        with self.assertRaises(ValueError):
            logsnr_time_grid(4, logsnr_min=-10.0, logsnr_max=10000.0)

        # Custom scheduler: valid works on CPU/CUDA (both include_endpoints modes),
        # wrong shape, non-finite, non-monotonic, or out-of-[0,1] raises ValueError.
        class _CustomLinear(Scheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                return CondOTScheduler()(t)

            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return snr / (1.0 + snr)

        for dev in self._devices():
            for inc in (True, False):
                g_c = logsnr_time_grid(
                    4, scheduler=_CustomLinear(), include_endpoints=inc, device=dev
                )
                self.assertEqual(g_c.shape, (5,))
                self.assertEqual(g_c.device.type, dev)
        self.assertEqual(
            logsnr_time_grid(
                1, scheduler=_CustomLinear(), include_endpoints=True
            ).shape,
            (2,),
        )
        # Extreme negative log-SNR on high-beta VPScheduler must NOT ZeroDivisionError on snr^2 underflow!
        vp_hi = VPScheduler(beta_min=2000.0, beta_max=2000.0)
        for dev in self._devices():
            g_vp_hi = logsnr_time_grid(
                4,
                scheduler=vp_hi,
                logsnr_min=-1000.0,
                logsnr_max=-900.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            torch.testing.assert_close(
                g_vp_hi,
                torch.tensor(
                    [0.5, 0.5125, 0.525, 0.5375, 0.55],
                    dtype=torch.float64,
                    device=dev,
                ),
                rtol=1e-12,
                atol=1e-12,
            )
            # Nearly-equal beta VP (B = nextafter(b, +inf)) stays cancellation-free!
            vp_near = VPScheduler(beta_min=2.0, beta_max=math.nextafter(2.0, math.inf))
            g_vp_near = logsnr_time_grid(
                4,
                scheduler=vp_near,
                logsnr_min=0.0,
                logsnr_max=2.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            g_vp_eq = logsnr_time_grid(
                4,
                scheduler=VPScheduler(beta_min=2.0, beta_max=2.0),
                logsnr_min=0.0,
                logsnr_max=2.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            torch.testing.assert_close(g_vp_near, g_vp_eq, rtol=1e-12, atol=1e-12)
            # Poly(1000) and LinearVP stay non-zero and accurate at extreme negative log-SNR!
            g_poly = logsnr_time_grid(
                4,
                scheduler=PolynomialConvexScheduler(n=1000.0),
                logsnr_min=-2000.0,
                logsnr_max=-1900.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            torch.testing.assert_close(
                g_poly,
                torch.exp(
                    -torch.linspace(1000.0, 950.0, 5, dtype=torch.float64, device=dev)
                    / 1000.0
                ),
                rtol=1e-12,
                atol=1e-12,
            )
            # LinearVPScheduler independent analytic oracle on [-60, -20] (separating logaddexp 3.5e-16
            # from legacy softplus 6.9e-12) and on extreme [-1000, -900]!
            g_lvp_mid = logsnr_time_grid(
                4,
                scheduler=LinearVPScheduler(),
                logsnr_min=-60.0,
                logsnr_max=-20.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            lvp_mid_oracle = torch.tensor(
                [
                    math.exp(0.5 * lam) / math.sqrt(1.0 + math.exp(lam))
                    for lam in (-60.0, -50.0, -40.0, -30.0, -20.0)
                ],
                dtype=torch.float64,
                device=dev,
            )
            torch.testing.assert_close(g_lvp_mid, lvp_mid_oracle, rtol=1e-14, atol=0.0)
            g_lvp = logsnr_time_grid(
                4,
                scheduler=LinearVPScheduler(),
                logsnr_min=-1000.0,
                logsnr_max=-900.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            lvp_oracle = torch.tensor(
                [math.exp(0.5 * (-1000.0 + 25.0 * i)) for i in range(5)],
                dtype=torch.float64,
                device=dev,
            )
            torch.testing.assert_close(g_lvp, lvp_oracle, rtol=1e-12, atol=1e-320)
            # Custom scheduler branch of edm_time_grid (eager parity with CondOTScheduler)!
            g_edm_c = edm_time_grid(
                4, scheduler=_CustomLinear(), device=dev, dtype=torch.float64
            )
            g_edm_ref = edm_time_grid(
                4, scheduler=CondOTScheduler(), device=dev, dtype=torch.float64
            )
            torch.testing.assert_close(g_edm_c, g_edm_ref, rtol=1e-12, atol=1e-12)
            # Zero CUDA syncs for sample_u_shaped even with explicit CUDA generator!
            if dev == "cuda":
                gen_cuda = torch.Generator(device="cuda").manual_seed(33)
                _ = sample_u_shaped((8,), alpha=0.3, device="cuda", generator=gen_cuda)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    _ = sample_u_shaped(
                        (8,), alpha=0.3, device="cuda", generator=gen_cuda
                    )
                    _ = sample_u_shaped(
                        (8,), alpha=2.5, device="cuda", generator=gen_cuda
                    )
                finally:
                    torch.cuda.set_sync_debug_mode(0)
            # Default CondOT stays strictly positive and increasing even in float64 subnormal range!
            g_cot_ext = logsnr_time_grid(
                4,
                logsnr_min=-1460.0,
                logsnr_max=-1440.0,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            self.assertTrue(
                (g_cot_ext > 0.0).all() and (g_cot_ext[1:] > g_cot_ext[:-1]).all()
            )
            # VPScheduler straddling softplus threshold -20.0 stays strictly increasing (no threshold jump)!
            g_vp_thr = logsnr_time_grid(
                4,
                scheduler=VPScheduler(beta_min=100.0, beta_max=100.0),
                logsnr_min=-20.000000001,
                logsnr_max=-19.999999999,
                include_endpoints=False,
                dtype=torch.float64,
                device=dev,
            )
            self.assertTrue((g_vp_thr[1:] > g_vp_thr[:-1]).all())
            # Extreme alpha=1e308 concentrates tightly near 0.5 (no g1+g2 overflow to 0 -> 1e-5)!
            t_huge_a = sample_u_shaped(
                (128,),
                alpha=1e308,
                dtype=torch.float64,
                device=dev,
                generator=torch.Generator(device=dev).manual_seed(14),
            )
            self.assertTrue(torch.isfinite(t_huge_a).all())
            self.assertAlmostEqual(float(t_huge_a.mean().item()), 0.5, delta=1e-6)
            # Extreme mean=1e39, std=1e39 in float32 stays NaN-free via float64 promotion!
            t_huge_ln = sample_logit_normal(
                (1024,),
                mean=1e39,
                std=1e39,
                dtype=torch.float32,
                device=dev,
                generator=torch.Generator(device=dev).manual_seed(14),
            )
            self.assertTrue(torch.isfinite(t_huge_ln).all())

        # Constant-beta VPScheduler (B == b) and float16 EDM/logSNR valid small grids.
        g_vp_const = logsnr_time_grid(
            4,
            scheduler=VPScheduler(beta_min=5.0, beta_max=5.0),
            logsnr_min=-2.0,
            logsnr_max=2.0,
        )
        self.assertEqual(g_vp_const.shape, (5,))
        self.assertTrue((g_vp_const[1:] > g_vp_const[:-1]).all())
        self.assertEqual(edm_time_grid(4, dtype=torch.float16).dtype, torch.float16)
        self.assertEqual(logsnr_time_grid(4, dtype=torch.float16).dtype, torch.float16)

        if torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                sample_u_shaped(
                    (8,),
                    alpha=0.3,
                    device="cuda",
                    generator=torch.Generator(device="cpu"),
                )

        class _BadShapeSched(_CustomLinear):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return (snr / (1.0 + snr)).unsqueeze(-1)

        with self.assertRaisesRegex(ValueError, "shape"):
            logsnr_time_grid(4, scheduler=_BadShapeSched())
        with self.assertRaisesRegex(ValueError, "shape"):
            edm_time_grid(4, scheduler=_BadShapeSched())

        class _NanSched(_CustomLinear):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return torch.full_like(snr, float("nan"))

        with self.assertRaisesRegex(ValueError, "non-finite"):
            logsnr_time_grid(4, scheduler=_NanSched())
        with self.assertRaisesRegex(ValueError, "non-finite"):
            edm_time_grid(4, scheduler=_NanSched())

        class _FlatSched(_CustomLinear):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return torch.full_like(snr, 0.5)

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            logsnr_time_grid(4, scheduler=_FlatSched(), include_endpoints=False)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            edm_time_grid(4, scheduler=_FlatSched())

        class _OutOfRangeSched(_CustomLinear):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return torch.full_like(snr, 1.5)

        with self.assertRaisesRegex(ValueError, r"outside \[0, 1\]"):
            logsnr_time_grid(4, scheduler=_OutOfRangeSched())
        with self.assertRaisesRegex(ValueError, r"outside \[0, 1\]"):
            edm_time_grid(4, scheduler=_OutOfRangeSched())

    def test_validation_errors(self) -> None:
        # Shape validation
        for bad_shape in (True, "4", (True,), (2.5,)):
            with self.assertRaises(TypeError):
                sample_logit_normal(bad_shape)  # type: ignore[arg-type]
        for bad_neg in (-1, (4, -2)):
            with self.assertRaises(ValueError):
                sample_logit_normal(bad_neg)

        # Dtype validation
        with self.assertRaises(TypeError):
            sample_logit_normal(4, dtype=torch.int64)
        with self.assertRaises(TypeError):
            edm_time_grid(4, dtype=torch.int32)

        # Parameter type/value validation
        for bad_num in (True, "1.0"):
            with self.assertRaises(TypeError):
                sample_logit_normal(4, std=bad_num)  # type: ignore[arg-type]
        for bad_std in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sample_logit_normal(4, std=bad_std)
        for bad_eps in (-0.1, 0.5, 0.9, float("nan")):
            with self.assertRaises(ValueError):
                sample_logit_normal(4, eps=bad_eps)
            with self.assertRaises(ValueError):
                sample_u_shaped(4, eps=bad_eps)
        for bad_alpha in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sample_u_shaped(4, alpha=bad_alpha)

        for bad_steps_type in (True, 2.5, "4"):
            with self.assertRaises(TypeError):
                edm_time_grid(bad_steps_type)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            edm_time_grid(0)
        with self.assertRaises(ValueError):
            edm_time_grid(4, rho=0.0)
        with self.assertRaises(ValueError):
            edm_time_grid(4, sigma_min=10.0, sigma_max=5.0)
        with self.assertRaises(TypeError):
            edm_time_grid(4, scheduler="condot")  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            logsnr_time_grid(4, scheduler="condot")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            logsnr_time_grid(4, include_endpoints=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            logsnr_time_grid(4, logsnr_min=2.0, logsnr_max=2.0)
        # Collapsed/non-strictly-increasing low-precision grids must fail loud.
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            edm_time_grid(32, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            logsnr_time_grid(32, dtype=torch.bfloat16)
        # First EDM point underflowing to 0.0 in float16 must fail loud (violates (0, 1])!
        with self.assertRaisesRegex(ValueError, "underflowed to 0.0"):
            edm_time_grid(
                6, scheduler=PolynomialConvexScheduler(n=0.25), dtype=torch.float16
            )
        # Tight float64 log-SNR intervals must ALWAYS return strictly increasing grids or raise ValueError
        # under both eager AND torch.compile(fullgraph=True) across CondOT and Poly(0.25)!
        for sched_t, n_t, lo_t, hi_t, inc_t in (
            (CondOTScheduler(), 4, -2.0, -1.9999999999999991, True),
            (CondOTScheduler(), 4, -7.25, -7.249999999999997, True),
            (CondOTScheduler(), 3, -7.775, math.nextafter(-7.775, math.inf), True),
            (CondOTScheduler(), 3, -0.1704, math.nextafter(-0.1704, math.inf), True),
            (CondOTScheduler(), 2, -7.25, -7.249999999999997, False),
            (
                PolynomialConvexScheduler(n=0.25),
                4,
                -3.0500000000000003,
                -3.049999999999999,
                True,
            ),
        ):
            for dev_t in self._devices():
                try:
                    g_tight = logsnr_time_grid(
                        n_t,
                        scheduler=sched_t,
                        logsnr_min=lo_t,
                        logsnr_max=hi_t,
                        include_endpoints=inc_t,
                        device=dev_t,
                        dtype=torch.float64,
                    )
                except ValueError:
                    pass
                else:
                    self.assertTrue(bool((g_tight[1:] > g_tight[:-1]).all().item()))
            try:
                f_c = torch.compile(
                    lambda x, _s=sched_t, _n=n_t, _lo=lo_t, _hi=hi_t, _inc=inc_t: x
                    + logsnr_time_grid(
                        _n,
                        scheduler=_s,
                        logsnr_min=_lo,
                        logsnr_max=_hi,
                        include_endpoints=_inc,
                        dtype=torch.float64,
                    ),
                    backend="aot_eager",
                    fullgraph=True,
                )
                try:
                    g_c = f_c(torch.zeros((), dtype=torch.float64))
                except ValueError as exc:
                    self.assertIn("strictly increasing", str(exc))
                except torch._dynamo.exc.Unsupported:
                    # PyTorch 2.1-2.4 Dynamo wraps trace-time ValueError without the message text.
                    pass
                else:
                    self.assertTrue(bool((g_c[1:] > g_c[:-1]).all().item()))
            finally:
                torch._dynamo.reset()

        # Cosine exact representable sub-(-700) tail (-1410 -> 4.229e-307, NOT clamped to 6.277e-305!),
        # while true float64 underflow (-1500 .. -1490 -> [0.0, 0.0]) still rejects cleanly!
        g_cos_tail = logsnr_time_grid(
            2,
            scheduler=CosineScheduler(),
            logsnr_min=-1410.0,
            logsnr_max=0.0,
            include_endpoints=False,
            dtype=torch.float64,
        )
        expected_cos0 = (2.0 / math.pi) * math.atan(math.exp(-705.0))
        self.assertAlmostEqual(float(g_cos_tail[0].item()), expected_cos0, delta=1e-318)
        g_cos_norm = logsnr_time_grid(
            3,
            scheduler=CosineScheduler(),
            logsnr_min=-1408.0,
            logsnr_max=-1402.0,
            include_endpoints=False,
            dtype=torch.float64,
        )
        self.assertTrue(bool((g_cos_norm[1:] > g_cos_norm[:-1]).all().item()))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            logsnr_time_grid(
                1,
                scheduler=CosineScheduler(),
                logsnr_min=-1520.0,
                logsnr_max=-1500.0,
                include_endpoints=False,
                dtype=torch.float64,
            )
        # Double-rounding BF16/FP16 boundaries (float64 -> float32 -> bf16/fp16 on PyTorch 2.1-2.5)
        # reject cleanly rather than producing duplicate [..., 1.0, 1.0] endpoints!
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            edm_time_grid(
                2,
                rho=1.0,
                sigma_min=0.001956950902311586,
                sigma_max=1.0,
                dtype=torch.bfloat16,
            )
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            logsnr_time_grid(
                3, logsnr_min=0.0, logsnr_max=12.47273535824862, dtype=torch.bfloat16
            )
        # Unsupported float8 dtype raises ValueError (never silent duplicate grids);
        # VPScheduler(0, 20) default logsnr_min=-10 reports exact reachable minimum log-SNR!
        float8_dt = getattr(torch, "float8_e4m3fn", None)
        if float8_dt is not None:
            with self.assertRaisesRegex(ValueError, "Unsupported floating-point dtype"):
                edm_time_grid(4, dtype=float8_dt)
        with self.assertRaisesRegex(ValueError, "reaches minimum log-SNR"):
            logsnr_time_grid(8, scheduler=VPScheduler(0.0, 20.0))
        # High-logSNR collapse on VP(0, 1) (T == 0 -> t == 1.0) must NOT emit the
        # low-logSNR hint; it cleanly raises a collapsed-grid error instead of 0/0 NaN!
        with self.assertRaisesRegex(ValueError, "not strictly increasing"):
            logsnr_time_grid(
                3,
                scheduler=VPScheduler(0.0, 1.0),
                logsnr_min=800.0,
                logsnr_max=805.0,
                include_endpoints=False,
                dtype=torch.float64,
            )

        # torch.compile(..., fullgraph=True, dynamic=True) works on ALL 4 functions!
        with torch.random.fork_rng(devices=[]):
            for fn_dyn in (
                lambda x: x + sample_logit_normal(x.shape, device=x.device),
                lambda x: x + sample_u_shaped(x.shape, device=x.device),
                lambda x: x + edm_time_grid(4, device=x.device),
                lambda x: x + logsnr_time_grid(4, device=x.device),
            ):
                try:
                    fc_dyn = torch.compile(
                        fn_dyn, backend="aot_eager", fullgraph=True, dynamic=True
                    )
                    out_dyn = fc_dyn(torch.zeros(5))
                    self.assertEqual(out_dyn.shape, (5,))
                    self.assertTrue(torch.isfinite(out_dyn).all())
                finally:
                    torch._dynamo.reset()

        for dt_b, lo_b, hi_b in (
            (torch.float32, -7.254541868331977, -7.254541868321977),
            (torch.float16, -6.559632336166942, -6.559632336156942),
            (torch.bfloat16, -6.690100947575655, -6.690100947565655),
        ):
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                logsnr_time_grid(3, logsnr_min=lo_b, logsnr_max=hi_b, dtype=dt_b)

        # Compile all 5 built-in schedulers on edm_time_grid and logsnr_time_grid (incl. include_endpoints=False)!
        try:
            for s_comp in (
                CondOTScheduler(),
                PolynomialConvexScheduler(n=2.0),
                CosineScheduler(),
                LinearVPScheduler(),
                VPScheduler(beta_min=0.1, beta_max=20.0),
            ):
                fc_all = torch.compile(
                    lambda x, _s=s_comp: (
                        x
                        + edm_time_grid(6, scheduler=_s).sum()
                        + logsnr_time_grid(
                            6, scheduler=_s, logsnr_min=-4.0, logsnr_max=4.0
                        ).sum()
                        + logsnr_time_grid(
                            6,
                            scheduler=_s,
                            logsnr_min=-4.0,
                            logsnr_max=4.0,
                            include_endpoints=False,
                        ).sum()
                    ),
                    backend="aot_eager",
                    fullgraph=True,
                )
                self.assertTrue(torch.isfinite(fc_all(torch.zeros(()))).all())
        finally:
            torch._dynamo.reset()
        # Directed open-unit clamp bounds stay strictly inside [eps, 1 - eps] in fp16/bf16!
        t_fp16_lo = sample_logit_normal(
            (32,),
            mean=-1000.0,
            eps=0.1,
            dtype=torch.float16,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertGreaterEqual(float(t_fp16_lo.min().item()), 0.1)
        t_bf16_hi = sample_logit_normal(
            (32,),
            mean=1000.0,
            eps=0.2,
            dtype=torch.bfloat16,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertLessEqual(float(t_bf16_hi.max().item()), 0.8)

        # Declining VPScheduler has bounded achievable log-SNR -> out-of-range raises ValueError.
        with self.assertRaises(ValueError):
            logsnr_time_grid(
                4,
                scheduler=VPScheduler(beta_min=10.0, beta_max=1.0),
                logsnr_min=-20.0,
                logsnr_max=20.0,
            )

        # Public edge-branch coverage: float64 clamping, generator=None Beta paths,
        # EDM overflow/negative sigma_min, and custom scheduler under torch.compile!
        t_fp64 = sample_logit_normal(
            (16,),
            mean=0.0,
            eps=1e-5,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertEqual(t_fp64.dtype, torch.float64)
        self.assertTrue(((t_fp64 > 0.0) & (t_fp64 < 1.0)).all().item())
        with torch.random.fork_rng(devices=[]):
            for a_ng in (1.0, 0.5, 0.3, 2.0):
                t_ng = sample_u_shaped((8,), alpha=a_ng)
                self.assertEqual(t_ng.shape, (8,))
                self.assertTrue(((t_ng > 0.0) & (t_ng < 1.0)).all().item())
        with self.assertRaises(ValueError):
            edm_time_grid(4, sigma_min=-0.1)
        with self.assertRaises(ValueError):
            edm_time_grid(4, sigma_min=1e-3, sigma_max=1e300, rho=0.1)

        from flow_matching.path.scheduler.scheduler import Scheduler, SchedulerOutput

        class _CustomLinear(Scheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    alpha_t=t,
                    sigma_t=1.0 - t,
                    d_alpha_t=torch.ones_like(t),
                    d_sigma_t=-torch.ones_like(t),
                )

            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return snr / (1.0 + snr)

        class _ZeroStartCustom(_CustomLinear):
            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                out = super().snr_inverse(snr)
                out = out.clone()
                out[0] = 0.0
                return out

        with self.assertRaisesRegex(ValueError, "underflowed to 0.0"):
            edm_time_grid(4, scheduler=_ZeroStartCustom())

        from unittest.mock import patch

        with patch(
            "flow_matching.path.scheduler.time_samplers._is_compiling",
            return_value=True,
        ):
            with self.assertRaisesRegex(
                NotImplementedError, "custom Scheduler subclasses"
            ):
                edm_time_grid(4, scheduler=_CustomLinear())
            with self.assertRaisesRegex(
                NotImplementedError, "custom Scheduler subclasses"
            ):
                logsnr_time_grid(4, scheduler=_CustomLinear())

        for fn_cust in (
            lambda: edm_time_grid(4, scheduler=_CustomLinear()),
            lambda: logsnr_time_grid(4, scheduler=_CustomLinear()),
        ):
            try:
                c_cust = torch.compile(fn_cust, backend="aot_eager", fullgraph=True)
                with self.assertRaises(
                    (NotImplementedError, torch._dynamo.exc.Unsupported)
                ):
                    c_cust()
            finally:
                torch._dynamo.reset()

    def test_vp_extreme_betas_logit_normal_subnormals_and_cuda_edm_endpoint(
        self,
    ) -> None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Constant-beta VPScheduler at huge (1e155) and tiny (1e-200)
                #    betas must NOT overflow or underflow b^2 in logsnr_time_grid!
                p_big = 1e155
                g_big = logsnr_time_grid(
                    2,
                    scheduler=VPScheduler(beta_min=p_big, beta_max=p_big),
                    logsnr_min=-0.75 * p_big,
                    logsnr_max=-0.25 * p_big,
                    device=dev,
                    dtype=torch.float64,
                )
                torch.testing.assert_close(
                    g_big,
                    torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                g_big_no_ep = logsnr_time_grid(
                    2,
                    scheduler=VPScheduler(beta_min=p_big, beta_max=p_big),
                    logsnr_min=-0.75 * p_big,
                    logsnr_max=-0.25 * p_big,
                    include_endpoints=False,
                    device=dev,
                    dtype=torch.float64,
                )
                torch.testing.assert_close(
                    g_big_no_ep,
                    torch.tensor([0.25, 0.5, 0.75], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                for p_tiny in (1e-200, 1e-310):
                    sched_tiny = VPScheduler(beta_min=p_tiny, beta_max=p_tiny)
                    l_lo = -math.log(0.75 * p_tiny)
                    l_hi = -math.log(0.25 * p_tiny)
                    g_tiny = logsnr_time_grid(
                        2,
                        scheduler=sched_tiny,
                        logsnr_min=l_lo,
                        logsnr_max=l_hi,
                        include_endpoints=False,
                        device=dev,
                        dtype=torch.float64,
                    )
                    exp_tiny = torch.tensor(
                        [0.25, 1.0 - math.sqrt(3.0) / 4.0, 0.75],
                        device=dev,
                        dtype=torch.float64,
                    )
                    torch.testing.assert_close(g_tiny, exp_tiny, rtol=1e-12, atol=1e-12)
                    try:
                        torch._dynamo.reset()
                        g_tiny_c = torch.compile(
                            lambda: logsnr_time_grid(
                                2,
                                scheduler=sched_tiny,
                                logsnr_min=l_lo,
                                logsnr_max=l_hi,
                                include_endpoints=False,
                                device=dev,
                                dtype=torch.float64,
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )()
                        torch.testing.assert_close(
                            g_tiny_c, exp_tiny, rtol=1e-12, atol=1e-12
                        )
                    finally:
                        torch._dynamo.reset()
                # VP(beta_min=0, beta_max=20) at huge logsnr_max=1000 (T == 0 -> t = 1.0, no 0/0 NaN)!
                g_vp_t0 = logsnr_time_grid(
                    1,
                    scheduler=VPScheduler(beta_min=0.0, beta_max=20.0),
                    logsnr_min=-5.0,
                    logsnr_max=1000.0,
                    include_endpoints=False,
                    device=dev,
                    dtype=torch.float64,
                )
                self.assertTrue(torch.isfinite(g_vp_t0).all().item())
                self.assertEqual(float(g_vp_t0[-1].item()), 1.0)
                self.assertTrue((g_vp_t0[1:] > g_vp_t0[:-1]).all().item())

                # Instance override on built-in scheduler snr_inverse is respected (not bypassed)!
                called = []
                sched_ov = CondOTScheduler()
                orig_inv = sched_ov.snr_inverse

                def _custom_inv(snr: torch.Tensor) -> torch.Tensor:
                    called.append(True)
                    return orig_inv(snr)

                sched_ov.snr_inverse = _custom_inv  # type: ignore[method-assign]
                g_ov_log = logsnr_time_grid(
                    4, scheduler=sched_ov, device=dev, dtype=torch.float64
                )
                g_ov_edm = edm_time_grid(
                    4, scheduler=sched_ov, device=dev, dtype=torch.float64
                )
                self.assertEqual(len(called), 2)
                torch.testing.assert_close(
                    g_ov_log,
                    logsnr_time_grid(4, device=dev, dtype=torch.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    g_ov_edm,
                    edm_time_grid(4, device=dev, dtype=torch.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # Instance kappa_inverse override is ALSO respected eagerly AND
                # rejected cleanly under torch.compile (never silently bypassed)!
                sched_kov = CondOTScheduler()
                sched_kov.kappa_inverse = lambda kappa: kappa.square()  # type: ignore[method-assign]
                g_kov_eager = edm_time_grid(
                    4, scheduler=sched_kov, device=dev, dtype=torch.float64
                )
                g_kov_def = edm_time_grid(4, device=dev, dtype=torch.float64)
                self.assertGreater(
                    float((g_kov_eager - g_kov_def).abs().max().item()), 0.1
                )
                # Arbitrary Sequence[int] shapes (e.g. range(1, 4)) work cleanly!
                gen_seq = torch.Generator(device=dev).manual_seed(99)
                self.assertEqual(
                    tuple(
                        sample_logit_normal(
                            range(1, 4), device=dev, generator=gen_seq
                        ).shape
                    ),
                    (1, 2, 3),
                )
                self.assertEqual(
                    tuple(
                        sample_u_shaped(
                            range(1, 4), device=dev, generator=gen_seq
                        ).shape
                    ),
                    (1, 2, 3),
                )
                _torch_ver = tuple(
                    int(p) for p in torch.__version__.split("+")[0].split(".")[:2]
                )
                if _torch_ver >= (2, 7):
                    try:
                        torch._dynamo.reset()
                        c_kov = torch.compile(
                            lambda: edm_time_grid(
                                4, scheduler=sched_kov, device=dev, dtype=torch.float64
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        with self.assertRaises(
                            (NotImplementedError, torch._dynamo.exc.Unsupported)
                        ):
                            c_kov()
                    finally:
                        torch._dynamo.reset()

                # 2. sample_logit_normal preserves representable FP32 subnormals
                #    at mean=-95, std=0.125 (eps=0 and eps=2^-145) with zero 0.0 draws!
                gen = torch.Generator(device=dev).manual_seed(72)
                s_sub = sample_logit_normal(
                    (2000,),
                    mean=-95.0,
                    std=0.125,
                    eps=0.0,
                    device=dev,
                    dtype=torch.float32,
                    generator=gen,
                )
                self.assertEqual(int((s_sub == 0.0).sum().item()), 0)
                self.assertTrue(torch.isfinite(s_sub).all().item())
                gen_ref = torch.Generator(device=dev).manual_seed(72)
                z_ref = (
                    torch.randn(
                        (2000,), device=dev, dtype=torch.float32, generator=gen_ref
                    )
                    * 0.125
                    - 95.0
                )
                s_ref = torch.sigmoid(z_ref.double()).float()
                torch.testing.assert_close(s_sub, s_ref, rtol=1e-3, atol=0.0)
                gen_eps = torch.Generator(device=dev).manual_seed(72)
                s_eps = sample_logit_normal(
                    (2000,),
                    mean=-95.0,
                    std=0.125,
                    eps=2.0**-145,
                    device=dev,
                    dtype=torch.float32,
                    generator=gen_eps,
                )
                self.assertTrue((s_eps > 2.0**-145).all().item())

                # 3. edm_time_grid exact sigma_min endpoint at low rho (0.15, 0.25)
                #    for N=50 & N=99 on BOTH CPU and CUDA (immune to CUDA 49/49 = 1 - 1.11e-16)!
                for n_edm, rho_v in ((50, 0.15), (50, 0.25), (99, 0.25)):
                    g_edm = edm_time_grid(
                        n_edm,
                        sigma_min=0.002,
                        sigma_max=80.0,
                        rho=rho_v,
                        device=dev,
                        dtype=torch.float64,
                    )
                    # CondOT: sigma / alpha = (1 - t) / t -> t[-2] = 1 / (1 + 0.002)
                    t_last = g_edm[-2]
                    sigma_last = (1.0 - t_last) / t_last
                    self.assertAlmostEqual(float(sigma_last.item()), 0.002, delta=1e-12)
                    t_first = g_edm[0]
                    sigma_first = (1.0 - t_first) / t_first
                    self.assertAlmostEqual(float(sigma_first.item()), 80.0, delta=1e-10)

    def test_logit_normal_default_path_runs_no_subnormal_branch_ops(self) -> None:
        from torch.utils._python_dispatch import TorchDispatchMode

        class _OpNames(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.names: list[str] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                self.names.append(func.overloadpacket.__name__)
                return func(*args, **(kwargs or {}))

        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            for dt in (torch.float32, torch.float64, torch.float16):
                with self.subTest(device=dev, dtype=dt):
                    gen = torch.Generator(device=dev).manual_seed(5)
                    with _OpNames() as rec:
                        sample_logit_normal(
                            (1024,), device=dev, dtype=dt, generator=gen
                        )
                    for name in ("exp", "where", "lt"):
                        self.assertNotIn(name, rec.names)
                    # Draws below neg_thresh are clamped to default eps=1e-5 on
                    # either path, so wide std with default eps also skips it.
                    # float64 flush_logit is -700, so std=12 (-768 < -700) crosses it.
                    wide_std = 12.0 if dt == torch.float64 else 3.0
                    gen_wide = torch.Generator(device=dev).manual_seed(5)
                    with _OpNames() as rec_wide:
                        sample_logit_normal(
                            (1024,),
                            std=wide_std,
                            device=dev,
                            dtype=dt,
                            generator=gen_wide,
                        )
                    for name in ("exp", "where", "lt"):
                        self.assertNotIn(name, rec_wide.names)
                    sub_mean = -720.0 if dt == torch.float64 else -95.0
                    gen_sub = torch.Generator(device=dev).manual_seed(5)
                    with _OpNames() as rec_sub:
                        sample_logit_normal(
                            (1024,),
                            mean=sub_mean,
                            std=0.125,
                            eps=0.0,
                            device=dev,
                            dtype=dt,
                            generator=gen_sub,
                        )
                    if dt == torch.float16:
                        self.assertNotIn("exp", rec_sub.names)
                    else:
                        self.assertIn("exp", rec_sub.names)

    def test_logit_normal_eps_gate_boundary(self) -> None:
        from torch.utils._python_dispatch import TorchDispatchMode

        class _OpNames(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.names: list[str] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                self.names.append(func.overloadpacket.__name__)
                return func(*args, **(kwargs or {}))

        # Below exp(neg_thresh) the exp branch can change the last bit of
        # unclamped draws, so it must run; above 2 * exp(neg_thresh) it cannot.
        cases = (
            (torch.float32, -20.0, 1.0, 2.0**-30, 2.0**-26),
            (torch.float64, -40.0, 12.0, 2.0**-59, 2.0**-40),
        )
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            for dt, mean, std, eps_keep, eps_skip in cases:
                with self.subTest(device=dev, dtype=dt):
                    outs: dict[float, torch.Tensor] = {}
                    names: dict[float, list[str]] = {}
                    for eps in (0.0, eps_keep, eps_skip):
                        gen = torch.Generator(device=dev).manual_seed(11)
                        with _OpNames() as rec:
                            outs[eps] = sample_logit_normal(
                                (8192,),
                                mean=mean,
                                std=std,
                                eps=eps,
                                device=dev,
                                dtype=dt,
                                generator=gen,
                            )
                        names[eps] = rec.names
                    for eps in (eps_keep, eps_skip):
                        self.assertTrue(
                            torch.equal(outs[eps], outs[0.0].clamp_min(eps))
                        )
                    self.assertIn("exp", names[eps_keep])
                    self.assertNotIn("exp", names[eps_skip])
            # float16 rounds every draw below neg_thresh to 0.0, so it skips the
            # branch at any eps; bfloat16 keeps float32 subnormals and needs it.
            for dt_half, mean_half in ((torch.float16, -20.0), (torch.bfloat16, -90.0)):
                with self.subTest(device=dev, dtype=dt_half):
                    gen_half = torch.Generator(device=dev).manual_seed(11)
                    with _OpNames() as rec_half:
                        t_half = sample_logit_normal(
                            (8192,),
                            mean=mean_half,
                            std=1.0,
                            eps=0.0,
                            device=dev,
                            dtype=dt_half,
                            generator=gen_half,
                        )
                    gen32 = torch.Generator(device=dev).manual_seed(11)
                    t32 = sample_logit_normal(
                        (8192,),
                        mean=mean_half,
                        std=1.0,
                        eps=0.0,
                        device=dev,
                        dtype=torch.float32,
                        generator=gen32,
                    )
                    self.assertTrue(torch.equal(t_half, t32.to(dt_half)))
                    if dt_half == torch.float16:
                        self.assertNotIn("exp", rec_half.names)
                    else:
                        self.assertIn("exp", rec_half.names)
                        self.assertGreater(int((t_half > 0).sum().item()), 0)

    def test_vp_subnormal_betas_log_space(self) -> None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            for beta in (5e-324, 1e-322, 1e-320, 1e-315, 1e-310, 1e-290):
                with self.subTest(device=dev, beta=beta):
                    lams = [-(math.log(c) + math.log(beta)) for c in (0.75, 0.25)]
                    expected = torch.tensor(
                        [0.25, 1.0 - math.sqrt(0.75 * 0.25), 0.75],
                        device=dev,
                        dtype=torch.float64,
                    )

                    def _grid() -> torch.Tensor:
                        return logsnr_time_grid(
                            2,
                            scheduler=VPScheduler(beta_min=beta, beta_max=beta),
                            logsnr_min=lams[0],
                            logsnr_max=lams[1],
                            include_endpoints=False,
                            device=dev,
                            dtype=torch.float64,
                        )

                    torch.testing.assert_close(_grid(), expected, rtol=0.0, atol=1e-12)
                    if dev == "cuda":
                        try:
                            torch._dynamo.reset()
                            compiled = torch.compile(
                                _grid, backend="inductor", fullgraph=True
                            )()
                            torch.testing.assert_close(
                                compiled, expected, rtol=0.0, atol=1e-12
                            )
                        finally:
                            torch._dynamo.reset()

    def test_byte_like_shapes_rejected(self) -> None:
        for bad_shape in (bytearray(b"\x02\x03"), memoryview(b"\x02\x03")):
            with self.subTest(shape=type(bad_shape).__name__):
                with self.assertRaises(TypeError):
                    sample_logit_normal(bad_shape)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    sample_u_shaped(bad_shape)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
