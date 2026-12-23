# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
    VPScheduler,
)


class TestSchedulerRound2EndpointsAndValidation(unittest.TestCase):
    def test_polynomial_validation_and_exact_selected_and_unselected_cusp_grads(
        self,
    ) -> None:
        for bad_n in (
            True,
            False,
            float("inf"),
            float("-inf"),
            float("nan"),
            10**400,
        ):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(AssertionError):
                    PolynomialConvexScheduler(bad_n)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    PolynomialConvexScheduler(bad_n)  # type: ignore[arg-type]

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for n_val in (1, 1.0):
                with self.subTest(device=dev, n=n_val, case="poly_one_semantics"):
                    t_f = torch.tensor(
                        [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    out1 = PolynomialConvexScheduler(n_val)(t_f)
                    self.assertIsNot(out1.alpha_t, t_f)
                    self.assertTrue(out1.d_alpha_t.requires_grad)
                    (g1,) = torch.autograd.grad(out1.d_alpha_t.sum(), (t_f,))
                    torch.testing.assert_close(
                        g1, torch.zeros_like(t_f), rtol=0.0, atol=0.0
                    )

                    path = AffineProbPath(PolynomialConvexScheduler(n_val))
                    x0 = torch.full((2, 1), 3.0, device=dev)
                    x1 = torch.full((2, 1), 5.0, device=dev)
                    t_u8 = torch.tensor([0, 1], dtype=torch.uint8, device=dev)
                    s_u8 = path.sample(x_0=x0, x_1=x1, t=t_u8)
                    torch.testing.assert_close(
                        s_u8.dx_t,
                        torch.full((2, 1), 2.0, device=dev),
                        rtol=0.0,
                        atol=0.0,
                    )

            with self.subTest(device=dev, case="poly_1.5_cusp"):
                t = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                out = PolynomialConvexScheduler(1.5)(t)
                (g_u,) = torch.autograd.grad(out.d_alpha_t[1], (t,), retain_graph=True)
                (g_s,) = torch.autograd.grad(out.d_alpha_t[0], (t,))
                self.assertEqual(g_u[0].item(), 0.0)
                torch.testing.assert_close(
                    g_u[1].item(), 1.5 * 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )
                self.assertEqual(g_s[0].item(), 0.0)

            with self.subTest(device=dev, case="poly_0.5_cusp"):
                t = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                out = PolynomialConvexScheduler(0.5)(t)
                self.assertEqual(out.alpha_t[0].item(), 0.0)
                self.assertEqual(out.d_alpha_t[0].item(), float("inf"))
                (ga_u,) = torch.autograd.grad(out.alpha_t[1], (t,), retain_graph=True)
                (gda_u,) = torch.autograd.grad(
                    out.d_alpha_t[1], (t,), retain_graph=True
                )
                (ga_s,) = torch.autograd.grad(out.alpha_t[0], (t,), retain_graph=True)
                (gda_s,) = torch.autograd.grad(out.d_alpha_t[0], (t,))
                self.assertEqual(ga_u[0].item(), 0.0)
                self.assertEqual(gda_u[0].item(), 0.0)
                self.assertEqual(ga_s[0].item(), 0.0)
                self.assertEqual(gda_s[0].item(), 0.0)

                t_j = torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev)
                j_act = torch.func.jvp(
                    lambda tt: PolynomialConvexScheduler(0.5)(tt).alpha_t,
                    (t_j,),
                    (torch.ones_like(t_j),),
                )[1]
                self.assertEqual(j_act[0].item(), 0.0)

            with self.subTest(device=dev, case="poly_2_kappa_inv"):
                k = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                tk = PolynomialConvexScheduler(2.0).kappa_inverse(k)
                (gk_u,) = torch.autograd.grad(tk[1], (k,), retain_graph=True)
                (gk_s,) = torch.autograd.grad(tk[0], (k,))
                self.assertEqual(gk_u[0].item(), 0.0)
                self.assertEqual(gk_s[0].item(), 0.0)
                torch.testing.assert_close(
                    gk_u[1].item(), 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )

    def test_vp_and_linear_vp_exact_selected_and_unselected_t_one_grads(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, sched in (
                ("LinearVP", LinearVPScheduler()),
                ("VP_default", VPScheduler(0.1, 20.0)),
                ("VP_declining_1_0", VPScheduler(1.0, 0.0)),
                ("VP_declining_20_01", VPScheduler(20.0, 0.1)),
            ):
                with self.subTest(device=dev, scheduler=name):
                    t = torch.tensor(
                        [0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    out = sched(t)
                    self.assertEqual(out.sigma_t[1].item(), 0.0)
                    self.assertEqual(out.d_sigma_t[1].item(), float("-inf"))
                    (gs_u,) = torch.autograd.grad(
                        out.sigma_t[0], (t,), retain_graph=True
                    )
                    (gds_u,) = torch.autograd.grad(
                        out.d_sigma_t[0], (t,), retain_graph=True
                    )
                    (gs_s,) = torch.autograd.grad(
                        out.sigma_t[1], (t,), retain_graph=True
                    )
                    (gds_s,) = torch.autograd.grad(out.d_sigma_t[1], (t,))
                    self.assertEqual(gs_u[1].item(), 0.0)
                    self.assertEqual(gds_u[1].item(), 0.0)
                    self.assertTrue(torch.isfinite(gs_u).all())
                    self.assertTrue(torch.isfinite(gds_u).all())
                    self.assertEqual(gs_s[1].item(), 0.0)
                    self.assertEqual(gds_s[1].item(), 0.0)

                    t_j = torch.tensor([0.5, 1.0], dtype=torch.float64, device=dev)
                    v_z = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
                    v_a = torch.tensor([1.0, 1.0], dtype=torch.float64, device=dev)
                    j_sig_z = torch.func.jvp(
                        lambda tt: sched(tt).sigma_t, (t_j,), (v_z,)
                    )[1]
                    j_dsig_z = torch.func.jvp(
                        lambda tt: sched(tt).d_sigma_t, (t_j,), (v_z,)
                    )[1]
                    j_sig_a = torch.func.jvp(
                        lambda tt: sched(tt).sigma_t, (t_j,), (v_a,)
                    )[1]
                    self.assertEqual(j_sig_z[1].item(), 0.0)
                    self.assertEqual(j_dsig_z[1].item(), 0.0)
                    self.assertEqual(j_sig_a[1].item(), 0.0)

            with self.subTest(device=dev, case="affine_linear_vp_active_jvp"):
                path = AffineProbPath(LinearVPScheduler())
                x0 = torch.tensor([[3.0]], dtype=torch.float64, device=dev)
                x1 = torch.tensor([[5.0]], dtype=torch.float64, device=dev)
                t1 = torch.tensor([1.0], dtype=torch.float64, device=dev)
                j_xt = torch.func.jvp(
                    lambda tt: path.sample(x0, x1, tt).x_t,
                    (t1,),
                    (torch.ones_like(t1),),
                )[1]
                self.assertEqual(j_xt.item(), 5.0)

            with self.subTest(device=dev, case="linear_vp_interior_and_complex"):
                lvp = LinearVPScheduler()
                t9999 = torch.tensor([0.9999], dtype=torch.float64, device=dev)
                exact_9999 = math.sqrt((1.0 - 0.9999) * (1.0 + 0.9999))
                torch.testing.assert_close(
                    lvp(t9999).sigma_t.item(), exact_9999, rtol=1e-15, atol=0.0
                )

                for dt, tv in (
                    (torch.bfloat16, 1e-3),
                    (torch.float16, 1e-7),
                    (torch.float32, 1e-7),
                ):
                    ts = torch.tensor([tv], dtype=dt, device=dev, requires_grad=True)
                    (gs_small,) = torch.autograd.grad(lvp(ts).sigma_t.sum(), (ts,))
                    td = ts.detach().double()
                    exact_g = (-td / torch.sqrt(1.0 - td * td)).to(dtype=dt)
                    self.assertEqual(gs_small.item(), exact_g.item())

                t_fp16 = torch.tensor(
                    [0.999, 0.99951171875],
                    dtype=torch.float16,
                    device=dev,
                    requires_grad=True,
                )
                o16 = lvp(t_fp16)
                (g16,) = torch.autograd.grad(
                    (6000.0 * (o16.sigma_t + o16.d_sigma_t)).sum(), (t_fp16,)
                )
                self.assertTrue(torch.isneginf(g16).all())

                t_c = torch.tensor([0.2 + 0.1j], dtype=torch.complex128, device=dev)
                oc = lvp(t_c)
                torch.testing.assert_close(
                    oc.sigma_t, torch.sqrt(1.0 - t_c**2), rtol=1e-12, atol=1e-12
                )

            backend = "inductor" if dev == "cuda" else "aot_eager"
            for name, c_sched in (
                ("Poly05", PolynomialConvexScheduler(0.5)),
                ("Poly15", PolynomialConvexScheduler(1.5)),
                ("LinearVP", LinearVPScheduler()),
                ("VP_def", VPScheduler(0.1, 20.0)),
                ("VP_dec", VPScheduler(1.0, 0.0)),
            ):
                with self.subTest(device=dev, compile_sched=name):
                    try:
                        fn_c = torch.compile(
                            lambda tt: c_sched(tt).sigma_t + c_sched(tt).alpha_t,
                            backend=backend,
                            fullgraph=True,
                        )
                        tc = torch.tensor(
                            [0.0, 0.5, 1.0],
                            dtype=torch.float64,
                            device=dev,
                            requires_grad=True,
                        )
                        yc = fn_c(tc)
                        (gc,) = torch.autograd.grad(yc[1], (tc,))
                        self.assertEqual(gc[0].item(), 0.0)
                        self.assertEqual(gc[2].item(), 0.0)
                        self.assertTrue(torch.isfinite(gc).all())
                    finally:
                        torch._dynamo.reset()

    def test_half_precision_snr_inverse_and_singular_isolation(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, dtype=torch.float16, scheduler="Cosine"):
                snr_inf = torch.tensor([float("inf")], device=dev, dtype=torch.float16)
                t_cos = CosineScheduler().snr_inverse(snr_inf)
                self.assertEqual(t_cos.dtype, torch.float16)
                self.assertEqual(t_cos.item(), 1.0)

            for dt, snr_val in ((torch.float16, 4092.0), (torch.bfloat16, 508.0)):
                with self.subTest(device=dev, dtype=dt, snr=snr_val):
                    snr_t = torch.tensor([snr_val], device=dev, dtype=dt)
                    t_ot = CondOTScheduler().snr_inverse(snr_t)
                    expected = torch.tensor(
                        [snr_val / (1.0 + snr_val)], device=dev, dtype=torch.float32
                    ).to(dtype=dt)
                    self.assertEqual(t_ot.dtype, dt)
                    self.assertEqual(t_ot.item(), expected.item())

            for dt, snr_val, exp_val in (
                (torch.float16, 4096.0, 0.998046875),
                (torch.bfloat16, 512.0, 0.984375),
            ):
                with self.subTest(device=dev, dtype=dt, poly_snr=snr_val):
                    t_inv = PolynomialConvexScheduler(0.125).snr_inverse(
                        torch.tensor([snr_val], dtype=dt, device=dev)
                    )
                    self.assertEqual(t_inv.dtype, dt)
                    self.assertEqual(t_inv.item(), exp_val)

            with self.subTest(device=dev, case="snr_inverse_singular_isolation"):
                snr_c = torch.tensor(
                    [1.0, float("inf")],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                y_c = CosineScheduler().snr_inverse(snr_c)
                (g1_c,) = torch.autograd.grad(y_c[0], (snr_c,), create_graph=True)
                (g2_c,) = torch.autograd.grad(g1_c[0], (snr_c,))
                self.assertEqual(g2_c[1].item(), 0.0)
                self.assertTrue(torch.isfinite(g2_c).all())

                snr_ot = torch.tensor(
                    [1.0, -1.0, float("-inf")],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                y_ot = CondOTScheduler().snr_inverse(snr_ot)
                (g_ot,) = torch.autograd.grad(y_ot[0], (snr_ot,))
                self.assertEqual(g_ot[1].item(), 0.0)
                self.assertEqual(g_ot[2].item(), 0.0)

    def test_all_four_hessian_pairings_and_fp16_high_beta_vp_backward(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            t_int = torch.tensor([0.25, 0.5], dtype=torch.float64, device=dev)
            poly05 = PolynomialConvexScheduler(0.5)
            vp_def = VPScheduler(0.1, 20.0)
            lvp = LinearVPScheduler()

            for label, fn in (
                ("poly05_alpha", lambda z: poly05(z).alpha_t.sum()),
                ("poly05_d_alpha", lambda z: poly05(z).d_alpha_t.sum()),
                ("vp_sigma", lambda z: vp_def(z).sigma_t.sum()),
                ("vp_d_sigma", lambda z: vp_def(z).d_sigma_t.sum()),
                ("lvp_sigma", lambda z: lvp(z).sigma_t.sum()),
                ("lvp_d_sigma", lambda z: lvp(z).d_sigma_t.sum()),
            ):
                with self.subTest(device=dev, field=label):
                    h_rr = torch.func.jacrev(torch.func.jacrev(fn))(t_int)
                    h_rf = torch.func.jacrev(torch.func.jacfwd(fn))(t_int)
                    h_fr = torch.func.jacfwd(torch.func.jacrev(fn))(t_int)
                    h_ff = torch.func.jacfwd(torch.func.jacfwd(fn))(t_int)
                    torch.testing.assert_close(h_rf, h_rr, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(h_fr, h_rr, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(h_ff, h_rr, rtol=1e-12, atol=1e-12)
                    self.assertTrue((h_ff.diag().abs() > 1e-3).all())

            # FP16 VPScheduler(300.0, 300.0) d_sigma_t backward must not overflow dT^2 to NaN.
            with self.subTest(device=dev, case="fp16_high_beta_vp"):
                t_hb = torch.tensor(
                    [0.5, 0.99], dtype=torch.float16, device=dev, requires_grad=True
                )
                out_hb = VPScheduler(300.0, 300.0)(t_hb)
                (g_hb,) = torch.autograd.grad(out_hb.d_sigma_t[-1], (t_hb,))
                self.assertEqual(g_hb[0].item(), 0.0)
                self.assertTrue(torch.isfinite(g_hb).all())
                self.assertAlmostEqual(g_hb[1].item(), -2540.0, delta=32.0)

            # Unselected singular endpoint rows under torch.func.hessian (= jacfwd(jacrev))
            # and jacfwd(jacfwd) must not leak NaN into interior rows.
            z0 = torch.zeros((), dtype=torch.float64, device=dev)
            for label, fn_u, expected_h in (
                (
                    "poly05_unselected_hessian",
                    lambda z: poly05(torch.stack((z.square(), 0.5 + z))).alpha_t[-1],
                    -0.25 * (0.5**-1.5),
                ),
                (
                    "vp_unselected_hessian",
                    lambda z: vp_def(torch.stack((1.0 - z.square(), 0.5 + z))).sigma_t[
                        -1
                    ],
                    torch.func.hessian(
                        lambda z: vp_def((0.5 + z).unsqueeze(0)).sigma_t[0]
                    )(z0).item(),
                ),
                (
                    "lvp_unselected_hessian",
                    lambda z: lvp(torch.stack((1.0 - z.square(), 0.5 + z))).sigma_t[-1],
                    torch.func.hessian(
                        lambda z: lvp((0.5 + z).unsqueeze(0)).sigma_t[0]
                    )(z0).item(),
                ),
            ):
                with self.subTest(device=dev, case=label):
                    h_fr = torch.func.hessian(fn_u)(z0)
                    h_ff = torch.func.jacfwd(torch.func.jacfwd(fn_u))(z0)
                    torch.testing.assert_close(
                        h_fr.item(), expected_h, rtol=1e-12, atol=1e-12
                    )
                    torch.testing.assert_close(
                        h_ff.item(), expected_h, rtol=1e-12, atol=1e-12
                    )

    def test_jvp_vmap_jit_trace_third_order_and_extreme_fp16_scales(self) -> None:
        from flow_matching.path import AffineProbPath

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="fp16_poly05_scaled_loss"):
                path = AffineProbPath(PolynomialConvexScheduler(0.5))
                x0 = torch.tensor([[-1.0]], dtype=torch.float16, device=dev)
                x1 = torch.tensor([[1.0]], dtype=torch.float16, device=dev)
                t = torch.tensor(
                    [0.75], dtype=torch.float16, device=dev, requires_grad=True
                )
                s = path.sample(x0, x1, t)
                (gx,) = torch.autograd.grad(
                    32768.0 * s.x_t.sum(), (t,), retain_graph=True
                )
                (gd,) = torch.autograd.grad(32768.0 * s.dx_t.sum(), (t,))
                self.assertTrue(torch.isfinite(gx).all())
                self.assertTrue(torch.isfinite(gd).all())

            with self.subTest(device=dev, case="jvp_vmap"):
                tv = torch.tensor([0.25, 0.75], dtype=torch.float64, device=dev)
                dv = torch.ones_like(tv)
                for sched in (
                    VPScheduler(),
                    LinearVPScheduler(),
                    PolynomialConvexScheduler(0.5),
                ):
                    jv_vm = torch.func.jvp(
                        torch.vmap(lambda z: sched(z).sigma_t), (tv,), (dv,)
                    )
                    p_out, t_out = jv_vm[0], jv_vm[1]
                    self.assertTrue(torch.isfinite(p_out).all())
                    self.assertTrue(torch.isfinite(t_out).all())

            for dt_ext in (torch.float32, torch.float64):
                with self.subTest(
                    device=dev, dtype=dt_ext, case="extreme_vp_beta_scales"
                ):
                    t_hi = torch.tensor(
                        0.5, dtype=dt_ext, device=dev, requires_grad=True
                    )
                    (g_hi,) = torch.autograd.grad(
                        VPScheduler(1e20, 1e20)(t_hi).d_sigma_t, (t_hi,)
                    )
                    self.assertEqual(g_hi.item(), 0.0)
                    t_lo = torch.tensor(
                        0.5, dtype=dt_ext, device=dev, requires_grad=True
                    )
                    (g_lo,) = torch.autograd.grad(
                        VPScheduler(1e-23, 1e-23)(t_lo).d_sigma_t, (t_lo,)
                    )
                    torch.testing.assert_close(
                        g_lo.double().item(),
                        -0.25 * math.sqrt(2.0 * 1e-23) / 0.5,
                        rtol=1e-5,
                        atol=0.0,
                    )

            with self.subTest(
                device=dev, case="non_integer_poly_higher_order_hessians"
            ):
                z0 = torch.zeros((), dtype=torch.float64, device=dev)
                h_p15 = torch.func.hessian(
                    lambda q: PolynomialConvexScheduler(1.5)(
                        torch.stack((q.square(), 0.5 + q))
                    ).alpha_t[1]
                )(z0)
                torch.testing.assert_close(
                    h_p15.item(), 1.5 * 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )
                h_p25 = torch.func.hessian(
                    lambda q: PolynomialConvexScheduler(2.5)(
                        torch.stack((q.square(), 0.5 + q))
                    ).d_alpha_t[1]
                )(z0)
                torch.testing.assert_close(
                    h_p25.item(),
                    2.5 * 1.5 * 0.5 * (0.5**-0.5),
                    rtol=1e-12,
                    atol=1e-12,
                )
                h_k23 = torch.func.hessian(
                    lambda q: PolynomialConvexScheduler(2.0 / 3.0).kappa_inverse(
                        torch.stack((q.square(), 0.5 + q))
                    )[1]
                )(z0)
                torch.testing.assert_close(
                    h_k23.item(), 1.5 * 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )

            with self.subTest(device=dev, case="mixed_third_derivatives"):
                t5 = torch.tensor(0.5, dtype=torch.float64, device=dev)
                for sched in (LinearVPScheduler(), VPScheduler()):
                    fn = lambda z: sched(z).sigma_t
                    d3_mixed = torch.func.jacfwd(
                        torch.func.jacfwd(torch.func.grad(fn))
                    )(t5)
                    d3_rev = torch.func.grad(torch.func.grad(torch.func.grad(fn)))(t5)
                    torch.testing.assert_close(d3_mixed, d3_rev, rtol=1e-11, atol=1e-11)

            if dev == "cpu" and hasattr(torch.jit, "trace"):
                with self.subTest(device=dev, case="jit_trace_save_to_buffer"):
                    t_ex = torch.tensor([0.25, 0.75], dtype=torch.float32)
                    for sched in (
                        PolynomialConvexScheduler(0.5),
                        VPScheduler(),
                        LinearVPScheduler(),
                    ):
                        tr = getattr(torch.jit, "trace")(
                            lambda z: sched(z).sigma_t, (t_ex,)
                        )
                        buf = tr.save_to_buffer()
                        self.assertGreater(len(buf), 0)

    def test_custom_convex_scheduler_preserves_kappa_inverse_dtype(self) -> None:
        """Custom kappa_inverse overrides (direct, mixin MRO, instance-bound) receive snr.dtype."""

        class _CustomConvex(ConvexScheduler):
            def __init__(self) -> None:
                self.seen_dtypes: list[torch.dtype] = []

            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                k = 3.0 * t**2 - 2.0 * t**3
                dk = 6.0 * t * (1.0 - t)
                return SchedulerOutput(
                    alpha_t=k, sigma_t=1.0 - k, d_alpha_t=dk, d_sigma_t=-dk
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                self.seen_dtypes.append(kappa.dtype)
                return kappa

        class _CustomCondOT(CondOTScheduler):
            def __init__(self) -> None:
                self.seen_dtypes: list[torch.dtype] = []

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                self.seen_dtypes.append(kappa.dtype)
                return kappa

        class _CustomPoly(PolynomialConvexScheduler):
            def __init__(self) -> None:
                super().__init__(n=2.0)
                self.seen_dtypes: list[torch.dtype] = []

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                self.seen_dtypes.append(kappa.dtype)
                return kappa.to(dtype=torch.float64)

        class _InverseMixin:
            seen_dtypes: list[torch.dtype]

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                self.seen_dtypes.append(kappa.dtype)
                return kappa

        class _MixinCondOT(_InverseMixin, CondOTScheduler):
            def __init__(self) -> None:
                self.seen_dtypes = []

        class _InstanceBoundPoly(PolynomialConvexScheduler):
            def __init__(self) -> None:
                super().__init__(n=1.0)
                self.seen_dtypes: list[torch.dtype] = []
                self.kappa_inverse = self._typed_inverse  # type: ignore[method-assign]

            def _typed_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                self.seen_dtypes.append(kappa.dtype)
                return kappa

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.float32, torch.bfloat16, torch.float16):
                snr = torch.tensor([0.25, 1.0, 4.0], dtype=dt, device=dev)
                for cls, exp_out_dt in (
                    (_CustomConvex, dt),
                    (_CustomCondOT, dt),
                    (_CustomPoly, torch.float64),
                    (_MixinCondOT, dt),
                    (_InstanceBoundPoly, dt),
                ):
                    with self.subTest(device=dev, dtype=dt, cls=cls.__name__):
                        sched = cls()
                        out = sched.snr_inverse(snr)
                        self.assertEqual(sched.seen_dtypes, [dt])
                        self.assertEqual(out.dtype, exp_out_dt)
                # Direct monkey-patch on a concrete built-in instance also receives snr.dtype.
                with self.subTest(device=dev, dtype=dt, cls="monkey_patched_condot"):
                    seen_mp: list[torch.dtype] = []

                    def _mp_inv(kappa: torch.Tensor) -> torch.Tensor:
                        seen_mp.append(kappa.dtype)
                        return kappa

                    mp = CondOTScheduler()
                    mp.kappa_inverse = _mp_inv  # type: ignore[method-assign]
                    out_mp = mp.snr_inverse(snr)
                    self.assertEqual(seen_mp, [dt])
                    self.assertEqual(out_mp.dtype, dt)
            # Concrete built-in construction inside torch.compile(fullgraph=True) stays supported.
            with self.subTest(device=dev, cls="compile_in_graph_condot_construct"):
                self.assertIs(CondOTScheduler.__setattr__, object.__setattr__)
                fn_c = torch.compile(
                    lambda x: CondOTScheduler().snr_inverse(x),
                    backend="aot_eager",
                    fullgraph=True,
                )
                try:
                    x_c = torch.tensor([0.25, 0.5, 1.0], device=dev)
                    torch.testing.assert_close(
                        fn_c(x_c),
                        CondOTScheduler().snr_inverse(x_c),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

    def test_vp_half_sigma_is_correctly_rounded(self) -> None:
        b, big_b, t = 0.1, 20.0, 0.75
        big_t = b * (1.0 - t) + 0.5 * (big_b - b) * (1.0 - t) ** 2
        exact = math.sqrt(-math.expm1(-big_t))
        out = VPScheduler(b, big_b)(torch.tensor([t], dtype=torch.bfloat16))
        self.assertEqual(
            out.sigma_t.item(), torch.tensor(exact).to(torch.bfloat16).item()
        )

    def test_cosine_half_snr_inverse_is_correctly_rounded(self) -> None:
        snr = torch.tensor([3.0, 30.0], dtype=torch.float16)
        exact = torch.tensor(
            [2.0 / math.pi * math.atan(3.0), 2.0 / math.pi * math.atan(30.0)],
            dtype=torch.float64,
        )
        self.assertTrue(
            torch.equal(CosineScheduler().snr_inverse(snr), exact.to(torch.float16))
        )

    def test_cosine_snr_inverse_keeps_complex_input(self) -> None:
        out = CosineScheduler().snr_inverse(torch.tensor([1.0 + 0j]))
        self.assertEqual(out.dtype, torch.complex64)
        torch.testing.assert_close(out, torch.tensor([0.5 + 0j]), rtol=0.0, atol=1e-7)

    def test_r3_poly_near_one_vp_fp16_tiny_beta_and_linear_vp_int(self) -> None:
        """Cover Poly near-1 sigma_t, VP fp16 d_alpha_t backward, tiny/huge/declining VP, LinearVP int, and compiled monkey-patch."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Poly(0.25) sigma_t at t = 1 - 2^-24 stays strictly positive and accurate (not 0.0)
            with self.subTest(device=dev, case="poly_near_one_sigma_t"):
                t32 = torch.tensor(
                    [1.0 - 2.0**-24, 1.0],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                out = PolynomialConvexScheduler(0.25)(t32)
                expected_sig0 = -math.expm1(0.25 * math.log1p(-(2.0**-24)))
                torch.testing.assert_close(
                    out.sigma_t[0].item(), expected_sig0, rtol=1e-5, atol=0.0
                )
                self.assertEqual(out.sigma_t[1].item(), 0.0)
                self.assertFalse(math.copysign(1.0, out.sigma_t[1].item()) < 0.0)
                (gt,) = torch.autograd.grad(out.sigma_t.sum(), (t32,))
                torch.testing.assert_close(
                    gt, torch.tensor([-0.25, -0.25], device=dev), rtol=1e-4, atol=1e-5
                )

            # 2. VPScheduler FP16 d_alpha_t scaled backward does not overflow (exact ~11599.44)
            with self.subTest(device=dev, case="vp_fp16_d_alpha_t_grad"):
                t16 = torch.tensor(
                    [0.125], device=dev, dtype=torch.float16, requires_grad=True
                )
                out_vp = VPScheduler()(t16)
                (gt16,) = torch.autograd.grad((8192.0 * out_vp.d_alpha_t).sum(), (t16,))
                self.assertTrue(torch.isfinite(gt16).all())
                t64 = torch.tensor(
                    [0.125], device=dev, dtype=torch.float64, requires_grad=True
                )
                (gt64,) = torch.autograd.grad(
                    (8192.0 * VPScheduler()(t64).d_alpha_t).sum(), (t64,)
                )
                torch.testing.assert_close(
                    gt16.float().item(), gt64.float().item(), rtol=2e-2, atol=0.0
                )

            # 3. Tiny beta VP round-trip at t=0.5, declining VP snr=0 -> nan, huge beta VP(0, 1e40) t=1 -> 1.0
            with self.subTest(device=dev, case="vp_tiny_declining_huge"):
                for b_v, big_b_v in ((0.0, 1e-25), (1e-25, 1e-25)):
                    vp = VPScheduler(b_v, big_b_v)
                    so = vp(torch.tensor([0.5], device=dev, dtype=torch.float32))
                    rt = vp.snr_inverse(so.alpha_t / so.sigma_t)
                    torch.testing.assert_close(rt.item(), 0.5, rtol=1e-4, atol=1e-4)
                dec = VPScheduler(20.0, 0.1).snr_inverse(
                    torch.tensor([0.0, 1e-10], device=dev, dtype=torch.float64)
                )
                self.assertTrue(torch.isnan(dec).all())
                huge_out = VPScheduler(0.0, 1e40)(
                    torch.tensor([1.0], device=dev, dtype=torch.float32)
                )
                self.assertEqual(huge_out.alpha_t.item(), 1.0)
                self.assertEqual(huge_out.sigma_t.item(), 0.0)

            # 4. LinearVPScheduler.snr_inverse supports integer tensors
            with self.subTest(device=dev, case="linear_vp_int_snr_inverse"):
                got_i = LinearVPScheduler().snr_inverse(
                    torch.tensor([0, 1, 2], device=dev, dtype=torch.int64)
                )
                expected_i = torch.tensor(
                    [0.0, 1.0 / math.sqrt(2.0), 2.0 / math.sqrt(5.0)],
                    device=dev,
                    dtype=torch.get_default_dtype(),
                )
                torch.testing.assert_close(got_i, expected_i, rtol=1e-5, atol=1e-6)

            # 5. Monkey-patched CondOTScheduler eager vs compile parity on PyTorch >= 2.4
            torch_mm = tuple(
                int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
            )
            if torch_mm >= (2, 9):
                with self.subTest(device=dev, case="compiled_monkey_patch_parity"):
                    s_mp = CondOTScheduler()
                    seen_dt: list[torch.dtype] = []

                    def _custom_k(kappa: torch.Tensor) -> torch.Tensor:
                        seen_dt.append(kappa.dtype)
                        return (kappa * 0.5).to(dtype=torch.float32)

                    s_mp.kappa_inverse = _custom_k  # type: ignore[method-assign]
                    snr16 = torch.tensor([1.0, 2.0], device=dev, dtype=torch.float16)
                    oe = s_mp.snr_inverse(snr16)
                    fn_c = torch.compile(
                        s_mp.snr_inverse, backend="aot_eager", fullgraph=True
                    )
                    try:
                        oc = fn_c(snr16)
                        self.assertEqual(oe.dtype, torch.float32)
                        self.assertEqual(oc.dtype, torch.float32)
                        self.assertEqual(seen_dt, [torch.float16, torch.float16])
                        torch.testing.assert_close(oc, oe, rtol=1e-5, atol=1e-5)
                    finally:
                        torch._dynamo.reset()

            # 6. VPScheduler(1e155, 1e155).snr_inverse does not overflow b**2
            with self.subTest(device=dev, case="vp_huge_b_1e155_snr_inverse"):
                rt_big = VPScheduler(1e155, 1e155).snr_inverse(
                    torch.tensor([1.0], device=dev, dtype=torch.float64)
                )
                self.assertTrue(torch.isfinite(rt_big).all())
                torch.testing.assert_close(rt_big.item(), 1.0, rtol=1e-12, atol=1e-12)

            # 7. VP(0, 20) at t=1 preserves exact curvature -10, and tiny b with ordinary B stays accurate
            with self.subTest(
                device=dev, case="vp_tiny_b_ordinary_B_and_zero_bmin_curvature"
            ):
                t_c = torch.tensor(
                    [1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                (g_da,) = torch.autograd.grad(
                    VPScheduler(0.0, 20.0)(t_c).d_alpha_t.sum(), (t_c,)
                )
                torch.testing.assert_close(g_da.item(), -10.0, rtol=1e-12, atol=1e-12)
                for b_t, dt_t in ((1e-25, torch.float32), (1e-170, torch.float64)):
                    vp_m = VPScheduler(b_t, 20.0)
                    so_m = vp_m(torch.tensor([0.5], device=dev, dtype=dt_t))
                    snr_m = (so_m.alpha_t / so_m.sigma_t).detach().requires_grad_(True)
                    rt_m = vp_m.snr_inverse(snr_m)
                    torch.testing.assert_close(rt_m.item(), 0.5, rtol=1e-4, atol=1e-4)
                    (gs_m,) = torch.autograd.grad(rt_m.sum(), (snr_m,))
                    self.assertTrue(torch.isfinite(gs_m).all())
                    self.assertGreater(gs_m.item(), 0.5)

            # 8. CosineScheduler half-precision forward/backward promotion prevents fp16 overflow
            with self.subTest(device=dev, case="cosine_half_precision_promotion"):
                t_cos = torch.tensor(
                    [0.125], device=dev, dtype=torch.float16, requires_grad=True
                )
                out_cos = CosineScheduler()(t_cos)
                self.assertEqual(out_cos.alpha_t.dtype, torch.float16)
                (g_cos,) = torch.autograd.grad(
                    (45000.0 * out_cos.d_alpha_t).sum(), (t_cos,)
                )
                self.assertTrue(torch.isfinite(g_cos).all())
                expected_g_cos = (
                    -45000.0
                    * ((math.pi / 2.0) ** 2)
                    * math.cos((math.pi / 2.0) * (1.0 - 0.125))
                )
                torch.testing.assert_close(
                    g_cos.float().item(), expected_g_cos, rtol=1e-2, atol=0.0
                )

            # 9. Poly(64) at t=0.75 keeps exact AD/JVP/Hessian (no expm1 -> -1 zero grad),
            #    and small-n Poly(0.001) bf16 / Poly(1e-8) fp32 at t=0.5 stay accurate without discontinuity
            with self.subTest(device=dev, case="poly_large_n_ad_and_small_n_at_half"):
                s64 = PolynomialConvexScheduler(64)
                t64 = torch.tensor(
                    [0.75], device=dev, dtype=torch.float32, requires_grad=True
                )
                o64 = s64(t64)
                (g1_64,) = torch.autograd.grad(
                    o64.sigma_t.sum(), (t64,), create_graph=True
                )
                (g2_64,) = torch.autograd.grad(g1_64.sum(), (t64,))
                exp_g1 = -64.0 * (0.75**63)
                exp_g2 = -64.0 * 63.0 * (0.75**62)
                torch.testing.assert_close(g1_64.item(), exp_g1, rtol=1e-5, atol=1e-12)
                torch.testing.assert_close(g2_64.item(), exp_g2, rtol=1e-5, atol=1e-10)
                jvp_out = torch.func.jvp(
                    lambda z: s64(z).sigma_t, (t64.detach(),), (torch.ones_like(t64),)
                )
                jvp_64 = jvp_out[1]
                torch.testing.assert_close(jvp_64.item(), exp_g1, rtol=1e-5, atol=1e-12)

                for n_sm, dt_sm in (
                    (0.001, torch.bfloat16),
                    (1e-8, torch.float32),
                ):
                    t_sm = torch.tensor(
                        [0.5], device=dev, dtype=dt_sm, requires_grad=True
                    )
                    o_sm = PolynomialConvexScheduler(n_sm)(t_sm)
                    exp_sm = -math.expm1(n_sm * math.log(0.5))
                    torch.testing.assert_close(
                        o_sm.sigma_t.float().item(),
                        exp_sm,
                        rtol=2e-2 if dt_sm == torch.bfloat16 else 1e-5,
                        atol=0.0,
                    )
                t_1e8 = torch.tensor(
                    [1.0 - 3.0 * (2.0**-24)],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                (g_1e8,) = torch.autograd.grad(
                    PolynomialConvexScheduler(1e8)(t_1e8).sigma_t.sum(), (t_1e8,)
                )
                torch.testing.assert_close(
                    g_1e8.item(),
                    -1e8 * ((1.0 - 3.0 * (2.0**-24)) ** (1e8 - 1.0)),
                    rtol=1e-4,
                    atol=1e-5,
                )
                t_3e8 = torch.tensor(
                    [1.0 - (2.0**-24)],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                (g_3e8,) = torch.autograd.grad(
                    PolynomialConvexScheduler(300_000_000)(t_3e8).sigma_t.sum(),
                    (t_3e8,),
                )
                torch.testing.assert_close(
                    g_3e8.item(),
                    -300_000_000.0 * ((1.0 - (2.0**-24)) ** (300_000_000.0 - 1.0)),
                    rtol=1e-4,
                    atol=1e-4,
                )
                if dev == "cpu":
                    o_1e39 = PolynomialConvexScheduler(1e39)(
                        torch.tensor([1.0], device=dev, dtype=torch.float32)
                    )
                    self.assertEqual(o_1e39.sigma_t.item(), 0.0)

            # 10. VPScheduler.snr_inverse masks underflowed T/scale == 0 and disc_s == 0
            #     before sqrt (plus 0.0/+inf endpoints) so unselected rows never poison
            #     shared parameter gradients or t.sum() gradients.
            with self.subTest(
                device=dev, case="vp_snr_inverse_underflowed_disc_sqrt_isolation"
            ):
                for b_u, dt_u, big_snr in (
                    (0.0, torch.float32, 1e22),
                    (0.0, torch.float64, 3e161),
                    (1e-30, torch.float32, 1e22),
                ):
                    sched_u = VPScheduler(beta_min=b_u, beta_max=20.0)
                    # Analytic derivative of VPScheduler(0, 20).snr_inverse at snr=3.0:
                    # T = log(1 + 1/9), q = sqrt(2*T/20), dq/dsnr = (1/(10*q)) * (-2/(3*(9+1)))
                    # -> dt/dsnr = -dq/dsnr, dw = 3.0 * dt/dsnr = 0.0974229007
                    T3 = math.log1p(1.0 / 9.0)
                    q3 = math.sqrt(2.0 * T3 / 20.0)
                    exp_dt3 = 1.0 / (100.0 * q3 * 3.0)
                    exp_dw = 3.0 * exp_dt3

                    w_u = torch.tensor(1.0, device=dev, dtype=dt_u, requires_grad=True)
                    x_u = w_u * torch.tensor([big_snr, 3.0], device=dev, dtype=dt_u)
                    y_u = sched_u.snr_inverse(x_u)
                    (dw_u,) = torch.autograd.grad(y_u[1], (w_u,))
                    self.assertTrue(torch.isfinite(dw_u))
                    torch.testing.assert_close(
                        dw_u.item(), exp_dw, rtol=1e-4, atol=1e-5
                    )

                    t_sum = torch.tensor(
                        [big_snr, 3.0], device=dev, dtype=dt_u, requires_grad=True
                    )
                    (g_sum,) = torch.autograd.grad(
                        sched_u.snr_inverse(t_sum).sum(), (t_sum,)
                    )
                    self.assertTrue(torch.isfinite(g_sum).all())
                    self.assertEqual(g_sum[0].item(), 0.0)
                    torch.testing.assert_close(
                        g_sum[1].item(), exp_dt3, rtol=1e-4, atol=1e-5
                    )

                # Actual 0.0 and +inf endpoints also keep selected-row & t.sum() finite
                sched_ep = VPScheduler(beta_min=0.0, beta_max=20.0)
                t_ep = torch.tensor(
                    [0.0, 3.0, float("inf")],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                y_ep = sched_ep.snr_inverse(t_ep)
                self.assertEqual(y_ep[0].item(), float("-inf"))
                self.assertEqual(y_ep[2].item(), 1.0)
                (g_ep_sel,) = torch.autograd.grad(y_ep[1], (t_ep,), retain_graph=True)
                self.assertTrue(torch.isfinite(g_ep_sel).all())
                self.assertEqual(g_ep_sel[0].item(), 0.0)
                self.assertEqual(g_ep_sel[2].item(), 0.0)
                (g_ep_sum,) = torch.autograd.grad(y_ep.sum(), (t_ep,))
                self.assertTrue(torch.isfinite(g_ep_sum).all())

                # Huge beta scales must keep is_inf_T precedence over T/scale == 0 at snr = 0.0
                for b_h, big_b_h, expect_nan in (
                    (0.0, 1e39, False),
                    (1e39, 1e39, False),
                    (1e39, 0.0, True),
                ):
                    y_hb = VPScheduler(beta_min=b_h, beta_max=big_b_h).snr_inverse(
                        torch.tensor(
                            [0.0, float("inf")], device=dev, dtype=torch.float32
                        )
                    )
                    if expect_nan:
                        self.assertTrue(torch.isnan(y_hb[0]))
                    else:
                        self.assertEqual(y_hb[0].item(), float("-inf"))
                    self.assertEqual(y_hb[1].item(), 1.0)
