# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import Euclidean, FlatTorus, ProductManifold, Sphere


class TestManifoldNumerics(unittest.TestCase):
    def test_sphere_logmap_propagates_nonfinite_and_overflow_without_silent_zeros(
        self,
    ) -> None:
        sphere = Sphere()
        x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        # inf / -inf / large overflowing inputs must return NaN, never silent zeros.
        for label, xa, yb in (
            ("inf_y", x, torch.tensor([[float("inf"), 0.0, 0.0]])),
            ("neg_inf_x", torch.tensor([[float("-inf"), 0.0, 0.0]]), x),
            (
                "overflow_1e25",
                torch.tensor([[1e25, 0.0, 0.0]]),
                torch.tensor([[0.0, 1e25, 0.0]]),
            ),
            (
                "parallel_overflow_1e25",
                x,
                torch.tensor([[1e25, 0.0, 0.0]]),
            ),
        ):
            with self.subTest(case=label):
                out = sphere.logmap(xa, yb)
                self.assertTrue(torch.isnan(out).all(), f"{label} returned {out}")

        # GeodesicProbPath must propagate NaN when an endpoint is inf.
        path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=sphere)
        sample = path.sample(
            x_0=x,
            x_1=torch.tensor([[float("inf"), 0.0, 0.0]]),
            t=torch.tensor([0.5]),
        )
        self.assertTrue(torch.isnan(sample.x_t).all())
        self.assertTrue(torch.isnan(sample.dx_t).all())

        # Exact antipodes still return exact zero tangent.
        antipode = sphere.logmap(x, -x)
        torch.testing.assert_close(antipode, torch.zeros_like(x), rtol=0.0, atol=0.0)

        # Broadcast backward on a valid row must not be poisoned by inf or
        # overflowing finite sibling rows (both _angle and proju overflow cases).
        for label, xa_data, yb_data in (
            (
                "inf_y",
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor(
                    [[0.0, 1.0, 0.0], [float("inf"), 0.0, 0.0]], dtype=torch.float64
                ),
            ),
            (
                "angle_overflow_1e25",
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
                torch.tensor([[0.0, 1.0, 0.0], [1e25, 1e25, 0.0]], dtype=torch.float32),
            ),
            (
                "proju_overflow_1e15",
                torch.tensor([[1.0, 0.0, 0.0], [1e15, 0.0, 0.0]], dtype=torch.float32),
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32),
            ),
        ):
            with self.subTest(broadcast_grad=label):
                xa_g = xa_data.clone().requires_grad_(True)
                yb_g = yb_data.clone().requires_grad_(True)
                log_mix = sphere.logmap(xa_g, yb_g)
                self.assertTrue(torch.isfinite(log_mix[0]).all())
                self.assertTrue(torch.isnan(log_mix[1]).all())
                gx, gy = torch.autograd.grad(log_mix[0].sum(), (xa_g, yb_g))
                self.assertTrue(torch.isfinite(gx[0]).all())
                self.assertTrue(torch.isfinite(gy[0]).all())

    def test_sphere_expmap_second_order_grad_at_zero_and_large_scale_ops(self) -> None:
        sphere = Sphere()

        # 1. Second-order gradient at u = 0 must be finite in all 4 float dtypes.
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
                u = torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
                y = sphere.expmap(x, u)
                (g1,) = torch.autograd.grad(y.sum(), (u,), create_graph=True)
                (g2,) = torch.autograd.grad(g1.sum(), (u,))
                self.assertTrue(torch.isfinite(g1).all(), f"{dtype}: g1={g1}")
                self.assertTrue(torch.isfinite(g2).all(), f"{dtype}: g2={g2}")

        # 2. Large and tiny finite inputs in projx / expmap must not overflow or underflow.
        for scale in (1e25, 1e-25):
            with self.subTest(projx_scale=scale):
                p = sphere.projx(torch.tensor([[scale, scale, 0.0]]))
                expected = torch.tensor([[math.sqrt(0.5), math.sqrt(0.5), 0.0]])
                torch.testing.assert_close(p, expected, rtol=1e-5, atol=1e-6)

        # Direct projx in fp16 must not overflow backward under large upstream gradients.
        x_p16 = torch.tensor([[4.0, 2.0]], dtype=torch.float16, requires_grad=True)
        y_p16 = sphere.projx(x_p16)
        (g_p16,) = torch.autograd.grad(y_p16, (x_p16,), torch.full_like(y_p16, 60000.0))
        self.assertTrue(torch.isfinite(g_p16).all(), f"g_p16={g_p16}")
        torch.testing.assert_close(
            g_p16.float(),
            torch.tensor([[-2683.2815, 5366.5630]]),
            rtol=1e-2,
            atol=10.0,
        )

        x_fp32 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        u_huge = torch.tensor([[0.0, 1e20, 0.0]], dtype=torch.float32)
        exp_big = sphere.expmap(x_fp32, u_huge)
        self.assertTrue(torch.isfinite(exp_big).all())
        expected_huge = torch.tensor(
            [[math.cos(u_huge[0, 1].item()), math.sin(u_huge[0, 1].item()), 0.0]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(exp_big, expected_huge, rtol=1e-5, atol=1e-5)
        if torch.cuda.is_available():
            exp_big_cuda = sphere.expmap(x_fp32.cuda(), u_huge.cuda())
            torch.testing.assert_close(
                exp_big_cuda, expected_huge.cuda(), rtol=1e-5, atol=1e-5
            )

        # Multi-coordinate representable large tangent (13, 84) * 2^18 has exact norm
        # 85 * 2^18 = 22282240; power-of-two scaling preserves exact phase (no rounding).
        u_pyth = torch.tensor([[0.0, 13.0, 84.0]], dtype=torch.float32) * (2**18)
        exp_pyth = sphere.expmap(x_fp32, u_pyth)
        self.assertAlmostEqual(
            float(exp_pyth[0, 0].item()), math.cos(85 * (2**18)), delta=1e-5
        )
        if torch.cuda.is_available():
            exp_pyth_g = sphere.expmap(x_fp32.cuda(), u_pyth.cuda())
            self.assertAlmostEqual(
                float(exp_pyth_g[0, 0].item()), math.cos(85 * (2**18)), delta=1e-5
            )

        # Extreme top-binade (>= 2^127 fp32/bf16, >= 2^1023 fp64) and subnormal
        # inputs must stay finite with exact normal power-of-two scaling (including
        # under CUDA Inductor, where exp2(-127) flushes to 0 without min_exp clamp).
        for tb_dtype, tb_val in (
            (torch.float32, 2e38),
            (torch.bfloat16, 2e38),
            (torch.float64, 1e308),
            (torch.float32, 2.0**-149),
            (torch.float32, 2.0**-127),
            (torch.bfloat16, 2.0**-133),
            (torch.bfloat16, 2.0**-127),
            (torch.float64, 2.0**-1074),
        ):
            with self.subTest(extreme_dtype=tb_dtype, extreme_val=tb_val):
                p_tb = sphere.projx(torch.tensor([[tb_val, 0.0]], dtype=tb_dtype))
                torch.testing.assert_close(
                    p_tb,
                    torch.tensor([[1.0, 0.0]], dtype=tb_dtype),
                    rtol=1e-3,
                    atol=1e-3,
                )
                e_tb = sphere.expmap(
                    torch.tensor([[1.0, 0.0, 0.0]], dtype=tb_dtype),
                    torch.tensor([[0.0, tb_val, 0.0]], dtype=tb_dtype),
                )
                self.assertTrue(torch.isfinite(e_tb).all(), f"{tb_dtype}: {e_tb}")
                if torch.cuda.is_available():
                    try:
                        c_proj = torch.compile(
                            sphere.projx, backend="inductor", fullgraph=True
                        )
                        p_tb_g = c_proj(
                            torch.tensor([[tb_val, 0.0]], dtype=tb_dtype, device="cuda")
                        )
                        torch.testing.assert_close(
                            p_tb_g,
                            torch.tensor([[1.0, 0.0]], dtype=tb_dtype, device="cuda"),
                            rtol=1e-3,
                            atol=1e-3,
                        )
                    finally:
                        torch._dynamo.reset()

        # Unselected retraction branch must not divide 0 / 0 in backward when x + u == 0.
        x_opp = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        u_opp = torch.tensor(
            [[-1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
        )
        gx_opp, gu_opp = torch.autograd.grad(
            sphere.expmap(x_opp, u_opp).sum(), (x_opp, u_opp)
        )
        self.assertTrue(torch.isfinite(gx_opp).all() and torch.isfinite(gu_opp).all())

        x_fp16 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float16)
        exp_fp16 = sphere.expmap(
            x_fp16, torch.tensor([[0.0, 300.0, 0.0]], dtype=torch.float16)
        )
        self.assertTrue(torch.isfinite(exp_fp16).all())

        # Large representable fp16 norm (~65503.625) and large upstream backward grad
        # must stay finite (fp32 intermediate promotion).
        exp_fp16_max = sphere.expmap(
            x_fp16, torch.tensor([[0.0, 5408.0, 65280.0]], dtype=torch.float16)
        )
        self.assertTrue(torch.isfinite(exp_fp16_max).all())
        u_fp16_g = torch.tensor(
            [[0.0, 2.0, 0.0]], dtype=torch.float16, requires_grad=True
        )
        (g_fp16_big,) = torch.autograd.grad(
            (40000.0 * sphere.expmap(x_fp16, u_fp16_g)[0, 0]), (u_fp16_g,)
        )
        self.assertTrue(torch.isfinite(g_fp16_big).all(), f"g_fp16_big={g_fp16_big}")

        # Second-order derivative of expmap(e1, [0, r, 0])[1] == sin(r) must match
        # -sin(r) on both sides of the small-angle transition (no 1/r^3 cancellation).
        for h_dtype, r_val in (
            (torch.bfloat16, 0.01477),
            (torch.float32, 0.00015),
            (torch.float32, 0.02),
            (torch.float64, 0.005),
            (torch.float64, 0.02),
        ):
            with self.subTest(hess_dtype=h_dtype, r_val=r_val):
                x_h = torch.tensor([[1.0, 0.0, 0.0]], dtype=h_dtype)
                u_h = torch.tensor(
                    [[0.0, r_val, 0.0]], dtype=h_dtype, requires_grad=True
                )
                (g1_h,) = torch.autograd.grad(
                    sphere.expmap(x_h, u_h)[0, 1], (u_h,), create_graph=True
                )
                (g2_h,) = torch.autograd.grad(g1_h[0, 1], (u_h,))
                expected_h2 = -math.sin(float(u_h[0, 1].item()))
                tol_h = 2e-3 if h_dtype == torch.bfloat16 else 1e-4
                self.assertAlmostEqual(
                    float(g2_h[0, 1].item()), expected_h2, delta=tol_h
                )

        # Subclass EPS override must agree between eager and torch.compile on PyTorch 2.3+.
        if getattr(getattr(torch, "compiler", None), "is_compiling", None) is not None:

            class _CoarseSphere(Sphere):
                EPS = {
                    torch.float16: 1.0,
                    torch.bfloat16: 1.0,
                    torch.float32: 1.0,
                    torch.float64: 1.0,
                }

            cs = _CoarseSphere()
            x_cs = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
            u_cs = torch.tensor([[0.0, 0.9, 0.0]], dtype=torch.float32)
            try:
                c_cs = torch.compile(cs.expmap, backend="aot_eager", fullgraph=True)
                torch.testing.assert_close(
                    c_cs(x_cs, u_cs), cs.expmap(x_cs, u_cs), rtol=1e-6, atol=1e-6
                )
            finally:
                torch._dynamo.reset()

        # Empty feature dimension (B, 0) must not crash and must preserve dtype/grad.
        empty_x = torch.empty(2, 0, dtype=torch.float32)
        empty_u = torch.empty(2, 0, dtype=torch.float64, requires_grad=True)
        self.assertEqual(sphere.projx(empty_x).shape, (2, 0))
        empty_exp = sphere.expmap(empty_x, empty_u)
        self.assertEqual(empty_exp.shape, (2, 0))
        self.assertEqual(empty_exp.dtype, torch.float64)
        self.assertTrue(empty_exp.requires_grad)

        # Verify torch.func.jvp, vmap, and torch.compile(fullgraph=True).
        x0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        u0 = torch.tensor([[0.0, 0.5, 0.0]], dtype=torch.float64)
        jvp_out = torch.func.jvp(
            lambda a: sphere.expmap(x0, a * u0),
            (torch.tensor(0.5, dtype=torch.float64),),
            (torch.tensor(1.0, dtype=torch.float64),),
        )
        primal, tangent = jvp_out[0], jvp_out[1]
        self.assertTrue(torch.isfinite(primal).all() and torch.isfinite(tangent).all())
        self.assertTrue(torch.isfinite(torch.vmap(sphere.expmap)(x0, u0)).all())
        try:
            compiled = torch.compile(
                lambda a, b: sphere.expmap(a, sphere.logmap(a, b)),
                backend="aot_eager",
                fullgraph=True,
            )
            out_c = compiled(x0, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64))
            torch.testing.assert_close(
                out_c,
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
                rtol=0.0,
                atol=1e-12,
            )
        finally:
            torch._dynamo.reset()

    def test_flat_torus_and_euclidean_unsigned_int_and_half_open_wrap(self) -> None:
        torus = FlatTorus()
        euclidean = Euclidean()

        # 1. Unsigned integer wrap-around must not corrupt FlatTorus or Euclidean ops.
        uint_dtypes = [
            dt
            for name in ("uint8", "uint16", "uint32", "uint64")
            if (dt := getattr(torch, name, None)) is not None
        ]
        for udt in uint_dtypes:
            with self.subTest(uint_dtype=udt):
                x_u = torch.tensor([[2, 5]], dtype=udt)
                y_u = torch.tensor([[1, 3]], dtype=udt)

                # FlatTorus.logmap matches wrapped signed displacement [-1.0, -2.0] and dist.
                u_torus = torus.logmap(x_u, y_u)
                torch.testing.assert_close(
                    u_torus, torch.tensor([[-1.0, -2.0]]), rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    u_torus.norm(dim=-1), torus.dist(x_u, y_u), rtol=1e-5, atol=1e-6
                )

                # Euclidean.logmap and geodesic_and_velocity match [-1.0, -2.0].
                u_euc = euclidean.logmap(x_u, y_u)
                torch.testing.assert_close(
                    u_euc, torch.tensor([[-1.0, -2.0]]), rtol=0.0, atol=1e-6
                )
                xt, dxt = euclidean.geodesic_and_velocity(
                    x_u, y_u, torch.tensor([[0.5]]), torch.tensor([[1.0]])
                )
                torch.testing.assert_close(
                    xt, torch.tensor([[1.5, 4.0]]), rtol=0.0, atol=1e-6
                )
                torch.testing.assert_close(
                    dxt, torch.tensor([[-1.0, -2.0]]), rtol=0.0, atol=1e-6
                )

        # Large uint32 endpoints with fp64 coefficients must preserve full precision
        # in Euclidean.geodesic_and_velocity (no premature float32 base cast).
        if hasattr(torch, "uint32"):
            x0_big = torch.full((3, 1), 2**24 + 1, dtype=torch.uint32)
            x1_big = torch.full((3, 1), 2**24 + 2, dtype=torch.uint32)
            a_fp64 = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64)
            da_fp64 = torch.ones_like(a_fp64)
            xt_big, dxt_big = euclidean.geodesic_and_velocity(
                x0_big, x1_big, a_fp64, da_fp64
            )
            torch.testing.assert_close(
                xt_big,
                torch.tensor(
                    [[16777217.0], [16777217.5], [16777218.0]], dtype=torch.float64
                ),
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                dxt_big,
                torch.ones((3, 1), dtype=torch.float64),
                rtol=0.0,
                atol=0.0,
            )

        # Large uint64 endpoints beyond 2**53 must match norm(logmap) == dist on FlatTorus.
        if hasattr(torch, "uint64"):
            for xa_v, yb_v in ((2**53 + 1, 2**53), (2**64 - 1, 2**64 - 2)):
                x64 = torch.tensor([[xa_v]], dtype=torch.uint64)
                y64 = torch.tensor([[yb_v]], dtype=torch.uint64)
                u64 = torus.logmap(x64, y64)
                d64 = torus.dist(x64, y64)
                torch.testing.assert_close(
                    u64, torch.tensor([[-1.0]]), rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    d64, torch.tensor([1.0]), rtol=1e-5, atol=1e-6
                )

        # Subclass of FlatTorus overriding logmap must preserve override dispatch
        # on mixed integer+float inputs in both direct dist() and ProductManifold.
        class _DoubleLogTorus(FlatTorus):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return 2.0 * super().logmap(x, y)

        sub_torus = _DoubleLogTorus()
        for m_obj in (sub_torus, ProductManifold((sub_torus, 1))):
            x_int = torch.tensor([[1]], dtype=torch.int64)
            y_flt = torch.tensor([[2.0]], dtype=torch.float32, requires_grad=True)
            d_sub = m_obj.dist(x_int, y_flt)
            (g_sub,) = torch.autograd.grad(d_sub.sum(), (y_flt,))
            torch.testing.assert_close(d_sub, torch.tensor([2.0]), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                g_sub, torch.tensor([[2.0]]), rtol=1e-5, atol=1e-6
            )

        # Small negative integer vs close fp64 value (-1 vs -1 + 2^-48) must preserve
        # exact 53-bit precision and unit gradient in both operand orders on FlatTorus.
        for swap in (False, True):
            xi_neg = torch.tensor([[-1]], dtype=torch.int64)
            yf_close = torch.tensor(
                [[-1.0 + 2.0**-48]], dtype=torch.float64, requires_grad=True
            )
            a_arg, b_arg = (yf_close, xi_neg) if swap else (xi_neg, yf_close)
            u_neg = torus.logmap(a_arg, b_arg)
            d_neg = torus.dist(a_arg, b_arg)
            (g_neg,) = torch.autograd.grad(d_neg.sum(), (yf_close,))
            expected_u = -(2.0**-48) if swap else (2.0**-48)
            torch.testing.assert_close(
                u_neg,
                torch.tensor([[expected_u]], dtype=torch.float64),
                rtol=1e-6,
                atol=1e-18,
            )
            torch.testing.assert_close(
                d_neg,
                torch.tensor([2.0**-48], dtype=torch.float64),
                rtol=1e-6,
                atol=1e-18,
            )
            torch.testing.assert_close(
                g_neg, torch.tensor([[1.0]], dtype=torch.float64), rtol=1e-6, atol=1e-12
            )

        # Mixed uint8 + float32 must also avoid wrap-around.
        u_mix = torus.logmap(
            torch.tensor([[2]], dtype=torch.uint8),
            torch.tensor([[1.0]], dtype=torch.float32),
        )
        torch.testing.assert_close(u_mix, torch.tensor([[-1.0]]), rtol=1e-5, atol=1e-6)
        e_mix = euclidean.logmap(
            torch.tensor([[2]], dtype=torch.uint8),
            torch.tensor([[1.0]], dtype=torch.float32),
        )
        torch.testing.assert_close(e_mix, torch.tensor([[-1.0]]), rtol=0.0, atol=1e-6)

        # 2. FlatTorus.projx and expmap stay strictly inside half-open [0, 2*pi)
        #    while preserving unit derivative at the seam (autograd and jvp).
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(wrap_dtype=dtype):
                limit = torch.tensor(2.0 * math.pi, dtype=dtype)
                vals = torch.tensor(
                    [-1e-20, -1e-7, -1e-4, 0.0, 2.0 * math.pi], dtype=dtype
                )
                proj = torus.projx(vals)
                exp = torus.expmap(torch.zeros_like(vals), vals)
                self.assertTrue(
                    ((proj >= 0.0) & (proj < limit)).all(), f"{dtype}: {proj}"
                )
                self.assertTrue(((exp >= 0.0) & (exp < limit)).all(), f"{dtype}: {exp}")

        for dtype in (torch.float32, torch.float64):
            with self.subTest(seam_deriv_dtype=dtype):
                x_seam = torch.tensor(
                    [-torch.finfo(dtype).eps / 8.0], dtype=dtype, requires_grad=True
                )
                out_seam = torus.projx(x_seam)
                self.assertEqual(out_seam.item(), 0.0)
                (g_seam,) = torch.autograd.grad(torch.sin(out_seam).sum(), (x_seam,))
                torch.testing.assert_close(
                    g_seam, torch.ones_like(g_seam), rtol=1e-6, atol=1e-6
                )
                jvp_seam = torch.func.jvp(
                    lambda z: torch.sin(torus.projx(z)),
                    (x_seam.detach(),),
                    (torch.ones_like(x_seam),),
                )
                torch.testing.assert_close(
                    jvp_seam[1], torch.ones_like(x_seam), rtol=1e-6, atol=1e-6
                )

        if torch.cuda.is_available():
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(inductor_wrap_dtype=dtype):
                    try:
                        c_proj = torch.compile(
                            torus.projx, backend="inductor", fullgraph=True
                        )
                        vals_g = torch.tensor(
                            [-1e-20, -1e-7, -1e-4, 0.0, 2.0 * math.pi],
                            dtype=dtype,
                            device="cuda",
                        )
                        out_g = c_proj(vals_g)
                        lim_g = torch.tensor(2.0 * math.pi, dtype=dtype, device="cuda")
                        self.assertTrue(
                            ((out_g >= 0.0) & (out_g < lim_g)).all(),
                            f"inductor {dtype}: {out_g}",
                        )
                    finally:
                        torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
