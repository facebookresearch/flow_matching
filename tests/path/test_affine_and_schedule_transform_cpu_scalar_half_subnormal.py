# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
import pickle
import unittest

import torch

from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    SchedulerOutput,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.utils import ModelWrapper


class _PropOverrideAffinePath(AffineProbPath):
    def __init__(self, sched: Scheduler) -> None:
        self._custom_sched = sched

    @property
    def scheduler(self) -> Scheduler:
        return self._custom_sched

    @scheduler.setter
    def scheduler(self, value: Scheduler) -> None:
        self._custom_sched = value


class _PlainAttrAffinePath(AffineProbPath):
    scheduler = None  # type: ignore[assignment]

    def __init__(self, sched: Scheduler) -> None:
        self.scheduler = sched  # type: ignore[misc]


class _Complex64Sched(Scheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        tc = t.to(dtype=torch.complex64)
        return SchedulerOutput(
            alpha_t=tc,
            sigma_t=1.0 - tc,
            d_alpha_t=torch.ones_like(tc),
            d_sigma_t=-torch.ones_like(tc),
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        return snr / (1.0 + snr)


class _Float64Sched(Scheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        td = t.to(dtype=torch.float64)
        return SchedulerOutput(
            alpha_t=td,
            sigma_t=1.0 - td,
            d_alpha_t=torch.ones_like(td),
            d_sigma_t=-torch.ones_like(td),
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        return snr / (1.0 + snr)


class _SinSqSched(Scheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        arg = 0.5 * math.pi * t
        s = torch.sin(arg)
        c = torch.cos(arg)
        da = math.pi * s * c
        return SchedulerOutput(
            alpha_t=s * s, sigma_t=c * c, d_alpha_t=da, d_sigma_t=-da
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        return (2.0 / math.pi) * torch.atan(torch.sqrt(snr))


class _FlatSubnormalSched(Scheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        a = 1e-312 + t * t
        return SchedulerOutput(
            alpha_t=a, sigma_t=1.0 - a, d_alpha_t=2.0 * t, d_sigma_t=-2.0 * t
        )

    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp(snr / (1.0 + snr) - 1e-312, min=0.0))


class _ConstVelModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.ones_like(x)


class TestAffineAndScheduleTransformEdgeCases(unittest.TestCase):
    def test_cpu_scalar_time_with_cuda_operands(self) -> None:
        """0-D CPU t works with CUDA operands on all 6 AffineProbPath conversions and ScheduleTransformedModel, while non-scalar CPU t still fails loud."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for CPU-scalar / CUDA-operand checks")

        a = torch.tensor([[1.0, -2.0], [0.5, 1.5]], device="cuda", dtype=torch.float32)
        xt = torch.tensor(
            [[0.25, 0.75], [-0.5, 2.0]], device="cuda", dtype=torch.float32
        )
        t_cpu = torch.tensor(0.5, device="cpu", dtype=torch.float32)
        t_gpu = t_cpu.to("cuda")
        t_cpu_1d = torch.tensor([0.5, 0.5], device="cpu", dtype=torch.float32)

        for sched in (
            CondOTScheduler(),
            CosineScheduler(),
            VPScheduler(),
            LinearVPScheduler(),
        ):
            path = AffineProbPath(sched)
            for name in (
                "target_to_velocity",
                "epsilon_to_velocity",
                "velocity_to_target",
                "epsilon_to_target",
                "velocity_to_epsilon",
                "target_to_epsilon",
            ):
                fn = getattr(path, name)
                out_cpu_t = fn(a, xt, t_cpu)
                out_gpu_t = fn(a, xt, t_gpu)
                self.assertEqual(out_cpu_t.device.type, "cuda")
                self.assertTrue(torch.equal(out_cpu_t, out_gpu_t))
                with self.assertRaises(RuntimeError):
                    fn(a, xt, t_cpu_1d)
                # A CPU scalar needs no host sync (1.0.10 used it without a copy).
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    fn(a, xt, t_cpu)
                finally:
                    torch.cuda.set_sync_debug_mode(0)
                # A 0-D CPU x_t follows the same rule.
                xt0 = torch.tensor(0.25)
                self.assertTrue(
                    torch.equal(fn(a, xt0, t_cpu), fn(a, xt0.to("cuda"), t_gpu))
                )

        # Symmetric case: 0-D CPU x_t + CUDA first operand + 0-D CPU t
        out_sym = AffineProbPath(CondOTScheduler()).target_to_velocity(
            a, torch.tensor(0.5, device="cpu"), t_cpu
        )
        self.assertEqual(out_sym.device.type, "cuda")

        vel = _ConstVelModel().to("cuda")
        for orig, new in (
            (CondOTScheduler(), CondOTScheduler()),
            (VPScheduler(), CondOTScheduler()),
            (CosineScheduler(), PolynomialConvexScheduler(2.0)),
        ):
            stm = ScheduleTransformedModel(vel, orig, new)
            out_cpu_t = stm(xt, t_cpu)
            out_gpu_t = stm(xt, t_gpu)
            self.assertEqual(out_cpu_t.device.type, "cuda")
            self.assertTrue(torch.equal(out_cpu_t, out_gpu_t))
            with self.assertRaises(RuntimeError):
                stm(xt, t_cpu_1d)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                stm(xt, t_cpu)
            finally:
                torch.cuda.set_sync_debug_mode(0)

    def test_half_precision_generic_conversions_and_vp_epsilon_to_velocity(
        self,
    ) -> None:
        """Generic half-precision conversions avoid FP16/BF16 overflow, preserve float64/complex custom schedulers, and VP epsilon_to_velocity handles underflow, t=1 beta_min=0, and declining schedules."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Cosine & LinearVP FP16 epsilon_to_velocity at t = 1e-5 / 2^-16 (NaN on parent)
                for sched in (CosineScheduler(), LinearVPScheduler()):
                    path = AffineProbPath(sched)
                    for t_val in (1e-5, 2.0**-16):
                        x16 = torch.tensor(
                            [[1.0, -2.0]], device=dev, dtype=torch.float16
                        )
                        t16 = torch.tensor([t_val], device=dev, dtype=torch.float16)
                        out16 = path.epsilon_to_velocity(x16, x16, t16)
                        self.assertEqual(out16.dtype, torch.float16)
                        self.assertTrue(torch.isfinite(out16).all())
                        ref64 = path.epsilon_to_velocity(
                            x16.double(), x16.double(), t16.double()
                        ).to(dtype=torch.float16)
                        torch.testing.assert_close(out16, ref64, rtol=1e-2, atol=1e-4)

                # 2. Poly(1e-5) FP16 velocity_to_epsilon at t=0.75 (-0.75/1e-5 = -75000 overflows FP16 on parent!)
                p_tiny = AffineProbPath(PolynomialConvexScheduler(1e-5))
                xt16 = torch.tensor([[1.0, -0.5]], device=dev, dtype=torch.float16)
                v16 = torch.tensor([[1e-4, -1e-4]], device=dev, dtype=torch.float16)
                t_075 = torch.tensor([0.75], device=dev, dtype=torch.float16)
                eps16 = p_tiny.velocity_to_epsilon(v16, xt16, t_075)
                self.assertEqual(eps16.dtype, torch.float16)
                self.assertTrue(torch.isfinite(eps16).all())
                eps_ref = p_tiny.velocity_to_epsilon(
                    v16.double(), xt16.double(), t_075.double()
                ).to(dtype=torch.float16)
                torch.testing.assert_close(eps16, eps_ref, rtol=1e-2, atol=1e-2)

                # 3. Custom scheduler half-precision velocity_to_epsilon & target_to_velocity (FP16 & BF16 fail on parent!)
                p_sin = AffineProbPath(_SinSqSched())
                for dt_h, t_edge in (
                    (torch.float16, 1.0 - 2.0**-11),
                    (torch.bfloat16, 1.0 - 2.0**-8),
                ):
                    x_h = torch.tensor([[0.5, -1.25]], device=dev, dtype=dt_h)
                    v_h = torch.tensor([[0.25, 0.75]], device=dev, dtype=dt_h)
                    t_h = torch.tensor([t_edge], device=dev, dtype=dt_h)
                    got_v2e = p_sin.velocity_to_epsilon(v_h, x_h, t_h)
                    self.assertEqual(got_v2e.dtype, dt_h)
                    ref_v2e = p_sin.velocity_to_epsilon(
                        v_h.double(), x_h.double(), t_h.double()
                    ).to(dtype=dt_h)
                    torch.testing.assert_close(got_v2e, ref_v2e, rtol=2e-2, atol=2e-2)
                    got_t2v = p_sin.target_to_velocity(x_h, v_h, t_h)
                    self.assertEqual(got_t2v.dtype, dt_h)
                    ref_t2v = p_sin.target_to_velocity(
                        x_h.double(), v_h.double(), t_h.double()
                    ).to(dtype=dt_h)
                    torch.testing.assert_close(got_t2v, ref_t2v, rtol=2e-2, atol=2e-2)

                # 4. Custom float64 & complex64 schedulers keep their output dtypes with half t
                x16_c = torch.tensor([[1.0, -2.0]], device=dev, dtype=torch.float16)
                t16_c = torch.tensor([0.5], device=dev, dtype=torch.float16)
                self.assertEqual(
                    AffineProbPath(_Complex64Sched())
                    .target_to_velocity(x16_c, x16_c, t16_c)
                    .dtype,
                    torch.complex64,
                )
                self.assertEqual(
                    AffineProbPath(_Float64Sched())
                    .epsilon_to_target(x16_c, x16_c, t16_c)
                    .dtype,
                    torch.float64,
                )

                # 5. VP epsilon_to_velocity underflow (NaN on parent), beta_min=0 at t=1, declining cancellation, and unselected T_t < 0 isolation
                for bmin, bmax, dt in (
                    (0.0, 500.0, torch.float32),
                    (0.1, 500.0, torch.float32),
                    (0.1, 70.0, torch.float16),
                ):
                    vp = AffineProbPath(VPScheduler(beta_min=bmin, beta_max=bmax))
                    xv = torch.tensor([[1.0, -2.0]], device=dev, dtype=dt)
                    tv = torch.tensor([0.0], device=dev, dtype=dt)
                    out_v = vp.epsilon_to_velocity(xv, xv, tv)
                    self.assertEqual(out_v.dtype, dt)
                    torch.testing.assert_close(
                        out_v.float(),
                        torch.zeros((1, 2), device=dev),
                        rtol=0.0,
                        atol=1e-4,
                    )

                # VP(0, 20) at & near t=1.0: finite value and exact gradient wrt t and eps
                vp0 = AffineProbPath(VPScheduler(0.0, 20.0))
                t1 = torch.tensor([1.0], device=dev, requires_grad=True)
                x1 = torch.tensor([[1.0, -2.0]], device=dev, requires_grad=True)
                e1 = torch.tensor([[0.5, 1.5]], device=dev, requires_grad=True)
                v1 = vp0.epsilon_to_velocity(e1, x1, t1)
                torch.testing.assert_close(
                    v1,
                    -math.sqrt(10.0) * e1,
                    rtol=1e-5,
                    atol=1e-5,
                )
                gt1, ge1 = torch.autograd.grad(v1.sum(), (t1, e1))
                torch.testing.assert_close(
                    gt1, torch.tensor([10.0], device=dev), rtol=1e-4, atol=1e-4
                )
                torch.testing.assert_close(
                    ge1,
                    torch.full_like(e1, -math.sqrt(10.0)),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # Declining VP(1e8, 1e-3) cancellation-free at t=0.0 & unselected T_t < 0 isolation
                vp_cancel = AffineProbPath(VPScheduler(1e8, 1e-3))
                out_c = vp_cancel.epsilon_to_velocity(
                    torch.tensor([[0.5, 1.5]], device=dev),
                    torch.tensor([[1.0, -2.0]], device=dev),
                    torch.tensor([0.0], device=dev),
                )
                torch.testing.assert_close(
                    out_c,
                    torch.tensor([[0.00025, -0.00175]], device=dev),
                    rtol=1e-4,
                    atol=1e-6,
                )
                vp_dec = AffineProbPath(VPScheduler(20.0, 0.1))
                t_dec = torch.tensor([0.5, -5.0], device=dev, requires_grad=True)
                v_dec = vp_dec.epsilon_to_velocity(
                    torch.tensor([[0.5], [0.25]], device=dev),
                    torch.tensor([[1.0], [2.0]], device=dev),
                    t_dec,
                )
                (gt_dec,) = torch.autograd.grad(v_dec[0].sum(), (t_dec,))
                self.assertTrue(torch.isfinite(gt_dec).all())
                self.assertEqual(gt_dec[1].item(), 0.0)
                # VP(0, 1e40) at t=1.0 in FP32 stays finite (-sqrt(B/2) * eps) & VP(0, 20) unselected t=inf isolates grad
                vp_huge = AffineProbPath(VPScheduler(0.0, 1e40))
                out_h = vp_huge.epsilon_to_velocity(
                    torch.tensor([[0.5, 1.5]], device=dev),
                    torch.tensor([[1.0, -2.0]], device=dev),
                    torch.tensor([1.0], device=dev),
                )
                torch.testing.assert_close(
                    out_h,
                    torch.tensor([[-0.5, -1.5]], device=dev) * math.sqrt(0.5e40),
                    rtol=1e-5,
                    atol=0.0,
                )
                t_hi_iso = torch.tensor([0.5, 1.0], device=dev, requires_grad=True)
                v_hi_iso = vp_huge.epsilon_to_velocity(
                    torch.tensor([[0.5, 1.5], [0.5, 1.5]], device=dev),
                    torch.ones((2, 2), device=dev),
                    t_hi_iso,
                )
                (gt_hi_iso,) = torch.autograd.grad(v_hi_iso[1].sum(), (t_hi_iso,))
                self.assertEqual(gt_hi_iso[0].item(), 0.0)
                t_inf = torch.tensor(
                    [0.5, float("inf")], device=dev, requires_grad=True
                )
                v_inf = vp0.epsilon_to_velocity(
                    torch.tensor([[0.5], [0.25]], device=dev),
                    torch.tensor([[1.0], [2.0]], device=dev),
                    t_inf,
                )
                (gt_inf,) = torch.autograd.grad(v_inf[0].sum(), (t_inf,))
                self.assertTrue(torch.isfinite(gt_inf).all())
                self.assertEqual(gt_inf[1].item(), 0.0)
                # VP(0.1, 1e40) at t=0.0 matches between no_grad and requires_grad (T_t == +inf -> sigma_w == 1.0)
                vp_hi = AffineProbPath(VPScheduler(0.1, 1e40))
                t_hi = torch.tensor([0.0], device=dev, requires_grad=True)
                x_hi = torch.tensor([[1.0, -2.0]], device=dev)
                e_hi = torch.tensor([[0.5, 1.5]], device=dev)
                with torch.no_grad():
                    v_hi_ng = vp_hi.epsilon_to_velocity(e_hi, x_hi, t_hi.detach())
                v_hi_g = vp_hi.epsilon_to_velocity(e_hi, x_hi, t_hi)
                self.assertTrue(torch.equal(v_hi_ng.isnan(), v_hi_g.detach().isnan()))
                self.assertTrue(torch.equal(v_hi_ng.isinf(), v_hi_g.detach().isinf()))
                # Extreme VP parameters whose final coefficients fit in FP32 match analytic closed forms
                x_e1 = torch.tensor([[1.0, 0.0]], device=dev)
                e_e1 = torch.tensor([[0.0, 1.0]], device=dev)
                for b_ex in (0.1, 0.0):
                    v_ex = AffineProbPath(VPScheduler(b_ex, 1e40)).epsilon_to_velocity(
                        e_e1, x_e1, torch.tensor([1.0 - 2.0**-10], device=dev)
                    )
                    torch.testing.assert_close(
                        v_ex,
                        torch.tensor([[4.8828125e36, -4.8828125e36]], device=dev),
                        rtol=1e-5,
                        atol=0.0,
                    )
                v_sm = AffineProbPath(VPScheduler(1e-40, 1e-40)).epsilon_to_velocity(
                    e_e1, x_e1, torch.tensor([1.0 - 2.0**-24], device=dev)
                )
                torch.testing.assert_close(
                    v_sm,
                    torch.tensor([[5.0e-41, -2.048e-17]], device=dev),
                    rtol=1e-3,
                    atol=0.0,
                )

    def test_affine_subclass_custom_scheduler_pickle_and_copy(self) -> None:
        """AffineProbPath subclasses overriding scheduler (property or plain attribute) support pickle, copy, and deepcopy."""
        for sub in (
            _PropOverrideAffinePath(CondOTScheduler()),
            _PlainAttrAffinePath(CosineScheduler()),
        ):
            for rt_name, clone_fn in (
                ("pickle", lambda o: pickle.loads(pickle.dumps(o))),  # noqa: S301
                ("copy", copy.copy),
                ("deepcopy", copy.deepcopy),
            ):
                with self.subTest(subclass=type(sub).__name__, round_trip=rt_name):
                    cloned = clone_fn(sub)
                    self.assertIsNotNone(cloned.scheduler)
                    out = cloned.target_to_velocity(
                        torch.tensor([[2.0]]),
                        torch.tensor([[1.0]]),
                        torch.tensor([0.5]),
                    )
                    self.assertTrue(torch.isfinite(out).all())

    def test_schedule_transform_poly_subnormal_float64_r_and_grad(self) -> None:
        """ScheduleTransformedModel(Poly(n > 1) -> Cosine / LinearVP / custom) stays finite for float64-subnormal r without regressing r.grad or leaking unselected NaN."""
        vel = _ConstVelModel()
        x = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
        r_sub = torch.tensor([1e-312], dtype=torch.float64)
        for new_sched in (CosineScheduler(), LinearVPScheduler()):
            stm = ScheduleTransformedModel(
                vel, PolynomialConvexScheduler(2.0), new_sched
            )
            out = stm(x, r_sub)
            self.assertTrue(torch.isfinite(out).all())
            slope = (0.5 * math.pi) if isinstance(new_sched, CosineScheduler) else 1.0
            expected = 0.5 * math.sqrt(slope) / math.sqrt(1e-312)
            torch.testing.assert_close(
                out,
                torch.full_like(x, expected),
                rtol=1e-6,
                atol=0.0,
            )
            # Unselected subnormal row in [1e-312, 0.5] must not leak NaN into r.grad
            r2 = torch.tensor([1e-312, 0.5], dtype=torch.float64, requires_grad=True)
            out2 = stm(torch.ones((2, 2), dtype=torch.float64), r2)
            (gr2,) = torch.autograd.grad(out2[1].sum(), (r2,))
            self.assertTrue(torch.isfinite(gr2).all())
            self.assertEqual(gr2[0].item(), 0.0)
            # Selected subnormal row detaches consistently (0.0 subgradient surrogate, never wrong-sign +inf/+1e156)
            r_sel = torch.tensor([1e-312], dtype=torch.float64, requires_grad=True)
            (gr_sel,) = torch.autograd.grad(stm(x, r_sel).sum(), (r_sel,))
            self.assertEqual(gr_sel.item(), 0.0)
            # Under torch.no_grad(), forward-mode AD (torch.func.jvp and native dual_level)
            # must also keep 0.0 tangent on subnormal row (never NaN).
            x2_j = torch.ones((2, 1), dtype=torch.float64)
            r_j = torch.tensor([1e-312, 0.5], dtype=torch.float64)
            dr_j = torch.tensor([0.0, 1.0], dtype=torch.float64)
            with torch.no_grad():
                out_ng_sub = stm(x2_j, r_j)
                self.assertTrue(torch.isfinite(out_ng_sub).all())
                torch.testing.assert_close(
                    out_ng_sub[0, 0].item(), out[0, 0].item(), rtol=1e-12, atol=0.0
                )
            with torch.no_grad():
                jvp_ng = torch.func.jvp(lambda rr: stm(x2_j, rr), (r_j,), (dr_j,))
                self.assertTrue(torch.isfinite(jvp_ng[1]).all())
                self.assertEqual(jvp_ng[1][0, 0].item(), 0.0)
                with torch.autograd.forward_ad.dual_level():
                    r_dual = torch.autograd.forward_ad.make_dual(r_j, dr_j)
                    out_dual = stm(x2_j, r_dual)
                    tan_dual = torch.autograd.forward_ad.unpack_dual(out_dual).tangent
                    assert tan_dual is not None
                    self.assertTrue(torch.isfinite(tan_dual).all())
                    self.assertEqual(tan_dual[0, 0].item(), 0.0)

        # FlatSubnormalSched at r=0.0 preserves exact finite gradient 2e156 (no regression vs parent!)
        stm_flat = ScheduleTransformedModel(
            vel, PolynomialConvexScheduler(2.0), _FlatSubnormalSched()
        )
        r0 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        (gr0,) = torch.autograd.grad(stm_flat(x, r0).sum(), (r0,))
        torch.testing.assert_close(
            gr0, torch.tensor([2.0e156], dtype=torch.float64), rtol=1e-6, atol=0.0
        )

        # When k^(1/n - 2) overflows on a selected subnormal row, dt_alt detaches cleanly
        # as a whole (0.0 subgradient surrogate instead of wrong-sign +2e156 partial term)
        class _IncreasingDkSched(Scheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                a = 1e-312 + t + t * t
                return SchedulerOutput(a, 1.0 - a, 1.0 + 2.0 * t, -(1.0 + 2.0 * t))

            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return snr / (1.0 + snr)

        stm_inc = ScheduleTransformedModel(
            vel, PolynomialConvexScheduler(2.0), _IncreasingDkSched()
        )
        r_inc = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        (gr_inc,) = torch.autograd.grad(stm_inc(x, r_inc).sum(), (r_inc,))
        self.assertEqual(gr_inc.item(), 0.0)

        # Quotient-derivative overflow (k^2 underflows while dk/k is finite): r=1e-308 & r=1e-200
        stm_lvp = ScheduleTransformedModel(
            vel, PolynomialConvexScheduler(2.0), LinearVPScheduler()
        )
        x2_q = torch.ones((2, 1), dtype=torch.float64)
        r_308 = torch.tensor([1e-308, 0.5], dtype=torch.float64, requires_grad=True)
        y_308 = stm_lvp(x2_q, r_308)
        (g_308_sib,) = torch.autograd.grad(y_308[1, 0], (r_308,), retain_graph=True)
        self.assertEqual(g_308_sib[0].item(), 0.0)
        (g_308_sel,) = torch.autograd.grad(y_308[0, 0], (r_308,))
        self.assertEqual(g_308_sel[0].item(), 0.0)
        r_200 = torch.tensor([1e-200], dtype=torch.float64, requires_grad=True)
        y_200 = stm_lvp(torch.ones((1, 1), dtype=torch.float64), r_200)
        (g_200,) = torch.autograd.grad(y_200.sum(), (r_200,))
        torch.testing.assert_close(
            g_200.item(), -0.25 * (1e-200**-1.5), rtol=1e-6, atol=0.0
        )

    def test_vp_beta_min_zero_epsilon_to_velocity_float64_near_t1(self) -> None:
        """VP(0, B) epsilon_to_velocity stays within a few float64 eps inside the small-T series."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for B, T in ((20.0, 0.0099), (1e4, 0.0099)):
                with self.subTest(device=dev, beta_max=B, T=T):
                    path = AffineProbPath(VPScheduler(0.0, B))
                    t_val = 1.0 - math.sqrt(2.0 * T / B)
                    beta = B * (1.0 - t_val)
                    sigma = math.sqrt(-math.expm1(-0.5 * (1.0 - t_val) * beta))
                    t = torch.tensor([t_val], dtype=torch.float64, device=dev)
                    x_t = torch.tensor([[0.7]], dtype=torch.float64, device=dev)
                    eps = torch.tensor([[-1.3]], dtype=torch.float64, device=dev)
                    got = path.epsilon_to_velocity(eps, x_t, t)
                    ref = 0.5 * beta * 0.7 + 0.5 * beta / sigma * 1.3
                    torch.testing.assert_close(
                        got, torch.full_like(got, ref), rtol=1e-14, atol=0.0
                    )

    def test_half_precision_generic_target_and_epsilon_conversions(self) -> None:
        """Generic epsilon_to_target, target_to_epsilon and velocity_to_target evaluate the schedule in float32 for half t."""

        def cosine(t: float) -> tuple[float, float, float, float]:
            a, s = math.sin(0.5 * math.pi * t), math.cos(0.5 * math.pi * t)
            return a, s, 0.5 * math.pi * s, -0.5 * math.pi * a

        def linear_vp(t: float) -> tuple[float, float, float, float]:
            s = math.sqrt(1.0 - t * t)
            return t, s, 1.0, -t / s

        cases = (
            ("epsilon_to_target", CosineScheduler(), cosine, 0.0089263916015625),
            ("epsilon_to_target", LinearVPScheduler(), linear_vp, 0.014129638671875),
            ("target_to_epsilon", CosineScheduler(), cosine, 0.98779296875),
            ("velocity_to_target", CosineScheduler(), cosine, 0.400634765625),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, sched, fns, t_val in cases:
                with self.subTest(
                    device=dev, method=name, scheduler=type(sched).__name__
                ):
                    path = AffineProbPath(sched)
                    t16 = torch.tensor([t_val], device=dev, dtype=torch.float16)
                    x_0 = torch.tensor([[0.8, -1.2]], device=dev, dtype=torch.float16)
                    x_1 = torch.tensor([[0.3, 0.5]], device=dev, dtype=torch.float16)
                    smp = path.sample(x_0=x_0, x_1=x_1, t=t16)
                    y = {
                        "epsilon_to_target": x_0,
                        "target_to_epsilon": x_1,
                        "velocity_to_target": smp.dx_t,
                    }[name]
                    got = getattr(path, name)(y, smp.x_t, t16)
                    self.assertEqual(got.dtype, torch.float16)
                    a, s, da, ds = fns(float(t16))
                    xt64, y64 = smp.x_t.double().cpu(), y.double().cpu()
                    if name == "epsilon_to_target":
                        ref = (xt64 - s * y64) / a
                    elif name == "target_to_epsilon":
                        ref = (xt64 - a * y64) / s
                    else:
                        ref = (s * y64 - ds * xt64) / (da * s - ds * a)
                    torch.testing.assert_close(
                        got.double().cpu(), ref, rtol=2.0**-10, atol=0.0
                    )


if __name__ == "__main__":
    unittest.main()
