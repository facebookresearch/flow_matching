# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Literal, Tuple

import torch
import torch.nn.functional as F
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    geodesic,
    ProductManifold,
    Sphere,
)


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

        # Empty feature dimension (B, 0) preserves shape and dtype.
        empty_log = sphere.logmap(
            torch.empty(2, 0, dtype=torch.float32),
            torch.empty(2, 0, dtype=torch.float64),
        )
        self.assertEqual(empty_log.shape, (2, 0))
        self.assertEqual(empty_log.dtype, torch.float64)

    def test_sphere_expmap_second_order_grad_eps_and_fp16_stability(self) -> None:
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

        # 2. Direct projx in fp16 must not overflow backward when g / |x| > 65504.
        xh = torch.tensor([[0.4, 0.2]], dtype=torch.float16, requires_grad=True)
        yh = sphere.projx(xh)
        (gh,) = torch.autograd.grad(yh, (xh,), torch.full_like(yh, 60000.0))
        x64 = xh.detach().double()
        g64 = torch.full((1, 2), 60000.0, dtype=torch.float64)
        n64 = x64.norm()
        expected_gh = g64 / n64 - x64 * (x64 * g64).sum() / (n64**3)
        self.assertTrue(torch.isfinite(gh).all(), f"gh={gh}")
        torch.testing.assert_close(gh.double(), expected_gh, rtol=1e-2, atol=20.0)

        # Multi-coordinate representable large tangent (13, 84) * 2^18 has exact norm
        # 85 * 2^18 = 22282240 and must preserve exact phase on CPU and CUDA.
        x_fp32 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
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

        # Overflowing or non-finite sibling tangent rows (u_norm_sq == inf / nan)
        # must return NaN without poisoning a valid sibling row's broadcast gradient.
        for bad_val in (1e20, float("inf")):
            with self.subTest(expmap_broadcast_bad=bad_val):
                x_bcast = torch.tensor(
                    [[1.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True
                )
                u_bcast = torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, bad_val, 0.0]],
                    dtype=torch.float32,
                    requires_grad=True,
                )
                z_bcast = sphere.expmap(x_bcast, u_bcast)
                self.assertTrue(torch.isfinite(z_bcast[0]).all())
                self.assertTrue(torch.isnan(z_bcast[1]).all())
                gx_bcast, gu_bcast = torch.autograd.grad(
                    z_bcast[0, 0], (x_bcast, u_bcast)
                )
                torch.testing.assert_close(
                    gx_bcast,
                    torch.tensor([[math.cos(1.0), 0.0, 0.0]], dtype=torch.float32),
                    rtol=1e-5,
                    atol=1e-6,
                )
                self.assertTrue(torch.isfinite(gu_bcast[0]).all())

        # Unselected retraction branch must not divide 0 / 0 in backward when x + u == 0.
        x_opp = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        u_opp = torch.tensor(
            [[-1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
        )
        gx_opp, gu_opp = torch.autograd.grad(
            sphere.expmap(x_opp, u_opp).sum(), (x_opp, u_opp)
        )
        self.assertTrue(torch.isfinite(gx_opp).all() and torch.isfinite(gu_opp).all())

        # Large representable fp16 norms and large upstream backward grads must stay finite.
        x_fp16 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float16)
        for u_vals in ([0.0, 300.0, 0.0], [0.0, 5408.0, 65280.0]):
            exp_h = sphere.expmap(x_fp16, torch.tensor([u_vals], dtype=torch.float16))
            self.assertTrue(torch.isfinite(exp_h).all(), f"u={u_vals}: {exp_h}")
        u_fp16_g = torch.tensor(
            [[0.0, 2.0, 0.0]], dtype=torch.float16, requires_grad=True
        )
        (g_fp16_big,) = torch.autograd.grad(
            (40000.0 * sphere.expmap(x_fp16, u_fp16_g)[0, 0]), (u_fp16_g,)
        )
        self.assertTrue(torch.isfinite(g_fp16_big).all(), f"g_fp16_big={g_fp16_big}")

        # Integer tangents promote cleanly to the promoted float dtype (no KeyError).
        exp_int_u = sphere.expmap(x_fp32, torch.tensor([[0, 1, 0]], dtype=torch.int64))
        torch.testing.assert_close(
            exp_int_u,
            torch.tensor([[math.cos(1.0), math.sin(1.0), 0.0]], dtype=torch.float32),
            rtol=1e-5,
            atol=1e-6,
        )

        # Second-order derivative of expmap(e1, [0, r, 0])[1] == sin(r) matches -sin(r).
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

        # 3. Subclass and instance EPS overrides must work across expmap & logmap,
        #    and compile with fullgraph=True (instance overrides on ALL PyTorch >= 2.1,
        #    class overrides on PyTorch >= 2.5 where Dynamo traces class dicts).
        class _CoarseSphere(Sphere):
            EPS = {  # noqa: RUF012
                torch.float16: 1.0,
                torch.bfloat16: 1.0,
                torch.float32: 1.0,
                torch.float64: 1.0,
            }

        cs = _CoarseSphere()
        u_cs = torch.tensor([[0.0, 0.9, 0.0]], dtype=torch.float32)
        expected_retr = F.normalize(x_fp32 + u_cs, dim=-1)
        torch.testing.assert_close(
            cs.expmap(x_fp32, u_cs), expected_retr, rtol=1e-6, atol=1e-6
        )
        y_small = torch.tensor([[math.cos(0.1), math.sin(0.1), 0.0]])
        # CoarseSphere EPS=1.0 > 0.1 takes the coincident branch (norm == sin(0.1) != 0.1).
        self.assertAlmostEqual(
            float(cs.logmap(x_fp32, y_small).norm().item()), math.sin(0.1), delta=1e-5
        )

        # Instance EPS override must compile with fullgraph=True on ALL PyTorch versions
        # (including PyTorch 2.1.2), match geodesic() in geodesic_and_velocity, and
        # leave __dict__ clean when deleted.
        inst_s = Sphere()
        inst_s.EPS = {torch.float32: 1.0}
        try:
            c_inst = torch.compile(inst_s.expmap, backend="aot_eager", fullgraph=True)
            torch.testing.assert_close(
                c_inst(x_fp32, u_cs), expected_retr, rtol=1e-6, atol=1e-6
            )
        finally:
            torch._dynamo.reset()
        x1_09 = torch.tensor([[math.cos(0.9), math.sin(0.9), 0.0]], dtype=torch.float32)
        a_one = torch.tensor([[1.0]], dtype=torch.float32)
        g_ref = geodesic(inst_s, x_fp32, x1_09)(torch.tensor([1.0]))[:, 0, :]
        cs_xt, cs_dxt = cs.geodesic_and_velocity(x_fp32, x1_09, a_one, a_one)
        inst_xt, inst_dxt = inst_s.geodesic_and_velocity(x_fp32, x1_09, a_one, a_one)
        torch.testing.assert_close(cs_xt, g_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(inst_xt, g_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(inst_dxt, cs_dxt, rtol=1e-5, atol=1e-6)
        del inst_s.EPS
        self.assertNotIn("_has_instance_eps", inst_s.__dict__)
        torch.testing.assert_close(
            inst_s.expmap(x_fp32, u_cs),
            torch.tensor([[math.cos(0.9), math.sin(0.9), 0.0]]),
            rtol=1e-6,
            atol=1e-6,
        )

        _torch_ver = tuple(
            int(v) for v in torch.__version__.split("+")[0].split(".")[:2]
        )
        if _torch_ver >= (2, 5):
            try:
                c_cs = torch.compile(cs.expmap, backend="aot_eager", fullgraph=True)
                torch.testing.assert_close(
                    c_cs(x_fp32, u_cs), expected_retr, rtol=1e-6, atol=1e-6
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

        # Verify torch.func.jvp, vmap, and fullgraph compile of expmap/logmap/geodesic
        # across all supported PyTorch versions (2.1 through 2.16).
        x0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        u0 = torch.tensor([[0.0, 0.5, 0.0]], dtype=torch.float64)
        jvp_out = torch.func.jvp(
            lambda a: sphere.expmap(x0, a * u0),
            (torch.tensor(0.5, dtype=torch.float64),),
            (torch.tensor(1.0, dtype=torch.float64),),
        )
        self.assertTrue(
            torch.isfinite(jvp_out[0]).all() and torch.isfinite(jvp_out[1]).all()
        )
        self.assertTrue(torch.isfinite(torch.vmap(sphere.expmap)(x0, u0)).all())

        # Subclass without EPS override must also compile with fullgraph=True on all
        # PyTorch versions (2.1 through 2.16) via _eps_is_default.
        class _DefaultSubSphere(Sphere):
            pass

        sub_s = _DefaultSubSphere()
        try:
            c_sub = torch.compile(
                lambda a, b: sub_s.expmap(a, sub_s.logmap(a, b)),
                backend="aot_eager",
                fullgraph=True,
            )
            y0 = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
            torch.testing.assert_close(c_sub(x0, y0), y0, rtol=0.0, atol=1e-12)
        finally:
            torch._dynamo.reset()

        try:
            compiled = torch.compile(
                lambda a, b: geodesic(sphere, a, b)(
                    torch.tensor([0.5, 1.0], dtype=torch.float64)
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            y0 = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
            out_c = compiled(x0, y0)
            torch.testing.assert_close(out_c[:, -1, :], y0, rtol=0.0, atol=1e-12)
        finally:
            torch._dynamo.reset()

    def test_flat_torus_and_euclidean_int_precision_and_half_open_wrap(self) -> None:
        torus = FlatTorus()
        euclidean = Euclidean()

        # 1. Unsigned integer wrap-around must not corrupt FlatTorus or Euclidean ops.
        for name in ("uint8", "uint16", "uint32", "uint64"):
            udt = getattr(torch, name, None)
            if udt is None:
                continue
            with self.subTest(uint_dtype=udt):
                x_u = torch.tensor([[2, 5]], dtype=udt)
                y_u = torch.tensor([[1, 3]], dtype=udt)

                u_torus = torus.logmap(x_u, y_u)
                torch.testing.assert_close(
                    u_torus, torch.tensor([[-1.0, -2.0]]), rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    u_torus.norm(dim=-1), torus.dist(x_u, y_u), rtol=1e-5, atol=1e-6
                )

                u_euc = euclidean.logmap(x_u, y_u)
                torch.testing.assert_close(
                    u_euc.to(torch.float64),
                    torch.tensor([[-1.0, -2.0]], dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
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

        # Signed integer overflow (int8: 100 -> -100, int32: MAX -> MIN) must not wrap
        # in Euclidean.logmap, geodesic_and_velocity, or GeodesicProbPath.
        a_i8 = torch.tensor([[100]], dtype=torch.int8)
        b_i8 = torch.tensor([[-100]], dtype=torch.int8)
        self.assertEqual(int(euclidean.logmap(a_i8, b_i8).item()), -200)
        s_i8 = GeodesicProbPath(CondOTScheduler(), euclidean).sample(
            x_0=a_i8, x_1=b_i8, t=torch.tensor([0.5])
        )
        torch.testing.assert_close(s_i8.x_t, torch.tensor([[0.0]]), rtol=0.0, atol=1e-6)
        torch.testing.assert_close(
            s_i8.dx_t, torch.tensor([[-200.0]]), rtol=0.0, atol=1e-6
        )
        a_i32 = torch.tensor([[2**31 - 1]], dtype=torch.int32)
        b_i32 = torch.tensor([[-(2**31)]], dtype=torch.int32)
        self.assertEqual(int(euclidean.logmap(a_i32, b_i32).item()), -(2**32 - 1))

        # Public geodesic() helper and geodesic_and_velocity must both retain exact
        # float64 precision for integer and mixed low-precision+int endpoints with fp64 times.
        t_fp64 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        for label, x_ep, y_ep, expected_vals in (
            (
                "uint8_int32",
                torch.tensor([[0]], dtype=torch.uint8),
                torch.tensor([[2**24 + 1]], dtype=torch.int32),
                [[[0.0], [8388608.5], [16777217.0]]],
            ),
            (
                "fp16_int32",
                torch.tensor([[0.0]], dtype=torch.float16),
                torch.tensor([[100000]], dtype=torch.int32),
                [[[0.0], [50000.0], [100000.0]]],
            ),
            (
                "bf16_int32",
                torch.tensor([[0.0]], dtype=torch.bfloat16),
                torch.tensor([[257]], dtype=torch.int32),
                [[[0.0], [128.5], [257.0]]],
            ),
        ):
            with self.subTest(public_geodesic_case=label):
                g_curve = geodesic(euclidean, x_ep, y_ep)(t_fp64)
                torch.testing.assert_close(
                    g_curve,
                    torch.tensor(expected_vals, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
        # Instance logmap override on Euclidean must not be bypassed by geodesic(),
        # geodesic_and_velocity(), or dist(), and deleting it must clean __dict__.
        m_euc_ov = Euclidean()
        base_log = m_euc_ov.logmap
        setattr(m_euc_ov, "logmap", lambda a, b: 3.0 * base_log(a, b))
        x_ov = torch.tensor([[1, 2]], dtype=torch.int32)
        y_ov = torch.tensor([[2.0, 3.0]], dtype=torch.float64, requires_grad=True)
        z_ov = geodesic(m_euc_ov, x_ov, y_ov)(torch.tensor([0.5], dtype=torch.float64))
        (gy_ov,) = torch.autograd.grad(z_ov.sum(), (y_ov,))
        torch.testing.assert_close(
            z_ov, torch.tensor([[[2.5, 3.5]]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            gy_ov, torch.tensor([[1.5, 1.5]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        delattr(m_euc_ov, "logmap")
        self.assertNotIn("_has_instance_logmap", m_euc_ov.__dict__)

        # Compiled Euclidean geodesic/dist must respect instance logmap overrides
        # (pre-warmup on all PyTorch versions; post-warmup guard invalidation on 2.5+).
        m_euc_c = Euclidean()
        x_ec = torch.tensor([[0, 0]], dtype=torch.int32)
        y_ec = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
        t_ec = torch.tensor(0.5, dtype=torch.float64)
        _torch_ver = tuple(
            int(v) for v in torch.__version__.split("+")[0].split(".")[:2]
        )
        try:
            f_geo = torch.compile(
                lambda a, b: geodesic(m_euc_c, a, b)(t_ec),
                backend="aot_eager",
                fullgraph=True,
            )
            f_dist = torch.compile(m_euc_c.dist, backend="aot_eager", fullgraph=True)
            torch.testing.assert_close(
                f_geo(x_ec, y_ec),
                torch.tensor([[1.5, 2.0]], dtype=torch.float64),
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                f_dist(x_ec, y_ec),
                torch.tensor([5.0], dtype=torch.float64),
                rtol=0.0,
                atol=0.0,
            )
            old_euc_log = m_euc_c.logmap
            setattr(m_euc_c, "logmap", lambda a, b: 2.0 * old_euc_log(a, b))
            if _torch_ver >= (2, 5):
                torch.testing.assert_close(
                    f_geo(x_ec, y_ec),
                    torch.tensor([[3.0, 4.0]], dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    f_dist(x_ec, y_ec),
                    torch.tensor([10.0], dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
            else:
                f_geo_pre = torch.compile(
                    lambda a, b: geodesic(m_euc_c, a, b)(t_ec),
                    backend="aot_eager",
                    fullgraph=True,
                )
                torch.testing.assert_close(
                    f_geo_pre(x_ec, y_ec),
                    torch.tensor([[3.0, 4.0]], dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
        finally:
            torch._dynamo.reset()

        # Integer endpoints with fp16 t preserve fp16 dtype; complex raises TypeError eagerly.
        g_fp16 = geodesic(
            euclidean,
            torch.tensor([[0]], dtype=torch.int32),
            torch.tensor([[10]], dtype=torch.int32),
        )(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float16))
        self.assertEqual(g_fp16.dtype, torch.float16)
        with self.assertRaises(TypeError):
            geodesic(
                euclidean,
                torch.tensor([[1.0 + 0.0j]], dtype=torch.complex64),
                torch.tensor([[2.0 + 0.0j]], dtype=torch.complex64),
            )
        if hasattr(torch, "uint32"):
            x0_big = torch.full((3, 1), 2**24 + 1, dtype=torch.uint32)
            x1_big = torch.full((3, 1), 2**24 + 2, dtype=torch.uint32)
            a_fp64 = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64)
            xt_big, dxt_big = euclidean.geodesic_and_velocity(
                x0_big, x1_big, a_fp64, torch.ones_like(a_fp64)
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
                dxt_big, torch.ones((3, 1), dtype=torch.float64), rtol=0.0, atol=0.0
            )

        # Mixed int64 + fp64 on Euclidean (beyond 2**53) must preserve exact low bit
        # and float gradient in both logmap and geodesic_and_velocity; complex inputs
        # must raise TypeError cleanly.
        xi_e53 = torch.tensor([[2**53 + 1]], dtype=torch.int64)
        yf_e53 = torch.tensor([[float(2**53)]], dtype=torch.float64, requires_grad=True)
        u_e53 = euclidean.logmap(xi_e53, yf_e53)
        torch.testing.assert_close(
            u_e53, torch.tensor([[-1.0]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        (g_e53,) = torch.autograd.grad(u_e53.sum(), (yf_e53,))
        torch.testing.assert_close(
            g_e53, torch.tensor([[1.0]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        a_half = torch.tensor([[0.5]], dtype=torch.float64)
        xt_e53, dxt_e53 = euclidean.geodesic_and_velocity(
            xi_e53, yf_e53, a_half, torch.ones_like(a_half)
        )
        torch.testing.assert_close(
            dxt_e53, torch.tensor([[-1.0]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        (g_ge53,) = torch.autograd.grad((xt_e53 + dxt_e53).sum(), (yf_e53,))
        torch.testing.assert_close(
            g_ge53, torch.tensor([[1.5]], dtype=torch.float64), rtol=0.0, atol=0.0
        )
        z_c = torch.tensor([[1.0 + 0.0j]], dtype=torch.complex64)
        with self.assertRaises(TypeError):
            euclidean.logmap(z_c, z_c)
        with self.assertRaises(TypeError):
            euclidean.geodesic_and_velocity(
                z_c, z_c, torch.tensor([[0.5]]), torch.tensor([[1.0]])
            )

        # Large 64-bit integer and mixed int64+fp64 displacements on FlatTorus
        # must preserve exact low bits (beyond 2**53) in both logmap and dist.
        xi_53 = torch.tensor([[2**53 + 1]], dtype=torch.int64)
        yf_53 = torch.tensor([[float(2**53)]], dtype=torch.float64)
        torch.testing.assert_close(
            torus.logmap(xi_53, yf_53),
            torch.tensor([[-1.0]], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        torch.testing.assert_close(
            torus.dist(xi_53, yf_53),
            torch.tensor([1.0], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        a_60 = torch.tensor([[2**60 + 7]], dtype=torch.int64)
        b_60 = torch.tensor([[2**60 + 1]], dtype=torch.int64)
        torch.testing.assert_close(
            torus.dist(a_60, b_60),
            torch.tensor([2.0 * math.pi - 6.0]),
            rtol=1e-5,
            atol=1e-5,
        )
        if hasattr(torch, "uint64"):
            for xa_v, yb_v in ((2**53 + 1, 2**53), (2**64 - 1, 2**64 - 2)):
                x64 = torch.tensor([[xa_v]], dtype=torch.uint64)
                y64 = torch.tensor([[yb_v]], dtype=torch.uint64)
                torch.testing.assert_close(
                    torus.logmap(x64, y64), torch.tensor([[-1.0]]), rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    torus.dist(x64, y64), torch.tensor([1.0]), rtol=1e-5, atol=1e-6
                )

        # Both subclass and instance logmap overrides on FlatTorus must keep working
        # for mixed integer+float inputs in direct dist() and ProductManifold.
        class _DoubleLogTorus(FlatTorus):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return 2.0 * super().logmap(x, y)

        inst_torus = FlatTorus()
        setattr(inst_torus, "logmap", lambda x, y: 2.0 * (y - x))
        for m_obj in (
            _DoubleLogTorus(),
            ProductManifold((_DoubleLogTorus(), 1)),
            inst_torus,
            ProductManifold((inst_torus, 1)),
        ):
            x_int = torch.tensor([[1]], dtype=torch.int64)
            y_flt = torch.tensor([[2.0]], dtype=torch.float32, requires_grad=True)
            d_sub = m_obj.dist(x_int, y_flt)
            (g_sub,) = torch.autograd.grad(d_sub.sum(), (y_flt,))
            torch.testing.assert_close(d_sub, torch.tensor([2.0]), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                g_sub, torch.tensor([[2.0]]), rtol=1e-5, atol=1e-6
            )

        # Mixed integer + float with a NaN row in FlatTorus.dist must return NaN
        # on the bad row and keep valid sibling gradients finite in both operand orders.
        for swap_nan in (False, True):
            xi_m = torch.tensor([[1], [1]], dtype=torch.int64)
            yf_m = torch.tensor(
                [[2.0], [float("nan")]], dtype=torch.float32, requires_grad=True
            )
            a_m, b_m = (yf_m, xi_m) if swap_nan else (xi_m, yf_m)
            d_m = torus.dist(a_m, b_m)
            torch.testing.assert_close(d_m[0], torch.tensor(1.0), rtol=1e-5, atol=1e-6)
            self.assertTrue(torch.isnan(d_m[1]))
            (g_m,) = torch.autograd.grad(d_m[0], (yf_m,))
            torch.testing.assert_close(
                g_m[0], torch.tensor([1.0]), rtol=1e-5, atol=1e-6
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
            # Verify eager CUDA half-open wrapping for both low-precision dtypes.
            for dtype in (torch.float16, torch.bfloat16):
                vals_g = torch.tensor(
                    [-1e-20, -1e-7, -1e-4, 0.0, 2.0 * math.pi],
                    dtype=dtype,
                    device="cuda",
                )
                out_eager_g = torus.projx(vals_g)
                lim_g = torch.tensor(2.0 * math.pi, dtype=dtype, device="cuda")
                self.assertTrue(
                    ((out_eager_g >= 0.0) & (out_eager_g < lim_g)).all(),
                    f"cuda eager {dtype}: {out_eager_g}",
                )

            # PyTorch Dynamo skips CUDA bfloat16 frames on pre-Ampere GPUs
            # (sm < 80, e.g. T4 sm_75) and raises under fullgraph=True in 2.16+.
            inductor_dtypes = (
                (torch.float16, torch.bfloat16)
                if torch.cuda.get_device_capability()[0] >= 8
                else (torch.float16,)
            )
            for dtype in inductor_dtypes:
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

    def test_sphere_expmap_fast_path_broadcast_inference_mode_and_cuda_peak_memory(
        self,
    ) -> None:
        sp = Sphere()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        for dev in devices:
            with self.subTest(device=dev):
                # 1. Mixed geodesic (r > eps), retraction (r <= eps), and non-finite rows
                #    against independent closed-form float64 oracle.
                x = torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                    ],
                    device=dev,
                    dtype=torch.float32,
                )
                u = torch.tensor(
                    [
                        [0.0, 0.7, 0.0],  # geodesic branch
                        [0.0, 1e-6, 0.0],  # retraction branch (<= eps=1e-4)
                        [0.0, 0.0, 0.0],  # exact zero tangent
                        [0.0, float("inf"), 0.0],  # non-finite tangent -> NaN
                        [0.0, 1e20, 0.0],  # norm overflow -> NaN
                    ],
                    device=dev,
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    out_ng = sp.expmap(x, u)
                out_g = sp.expmap(
                    x.clone().requires_grad_(True), u.clone().requires_grad_(True)
                ).detach()
                torch.testing.assert_close(
                    out_ng[:3],
                    torch.tensor(
                        [
                            [math.cos(0.7), math.sin(0.7), 0.0],
                            [1.0, 1e-6, 0.0],
                            [1.0, 0.0, 0.0],
                        ],
                        device=dev,
                        dtype=torch.float32,
                    ),
                    rtol=1e-5,
                    atol=1e-6,
                )
                torch.testing.assert_close(out_ng[:3], out_g[:3], rtol=1e-6, atol=1e-6)
                self.assertTrue(torch.isnan(out_ng[3:]).all())
                self.assertTrue(torch.isnan(out_g[3:]).all())

                # 2. Asymmetric broadcasting: (4, 1) + (4, 3), (4, 3) + (3,), (3,) + (4, 3),
                #    0-D scalar u broadcast against (3,) and (4, 3), and (0, 3).
                with torch.no_grad():
                    out_a = sp.expmap(
                        torch.ones(4, 1, device=dev),
                        torch.tensor([[0.0, 0.5, 0.0]], device=dev).expand(4, 3),
                    )
                    self.assertEqual(out_a.shape, (4, 3))
                    out_b = sp.expmap(
                        torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(4, 3),
                        torch.tensor([0.0, 0.5, 0.0], device=dev),
                    )
                    self.assertEqual(out_b.shape, (4, 3))
                    out_c = sp.expmap(
                        torch.tensor([1.0, 0.0, 0.0], device=dev),
                        torch.tensor([[0.0, 0.5, 0.0]], device=dev).expand(4, 3),
                    )
                    self.assertEqual(out_c.shape, (4, 3))
                    torch.testing.assert_close(out_b, out_c, rtol=1e-6, atol=1e-6)
                    self.assertEqual(
                        sp.expmap(
                            torch.empty(0, 3, device=dev),
                            torch.empty(0, 3, device=dev),
                        ).shape,
                        (0, 3),
                    )

                # Event-axis broadcast parity (0-D scalar u and singleton-event u=(1, 1))
                # between no_grad and grad-enabled execution (must stay on unit sphere).
                for x_sc, u_sc, dt_sc in (
                    (
                        torch.tensor([1.0, 0.0, 0.0], device=dev),
                        torch.tensor(0.25, device=dev),
                        torch.float32,
                    ),
                    (
                        torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(4, 3),
                        torch.tensor(0.25, device=dev),
                        torch.float32,
                    ),
                    (
                        torch.tensor([[1.0, -1.0, 0.0]], device=dev) / math.sqrt(2.0),
                        torch.ones(1, 1, device=dev),
                        torch.float32,
                    ),
                    (
                        torch.tensor([[1.0, -1.0]], device=dev, dtype=torch.float64)
                        / math.sqrt(2.0),
                        torch.tensor([[0.5]], device=dev, dtype=torch.float64),
                        torch.float64,
                    ),
                ):
                    with torch.no_grad():
                        out_sc_ng = sp.expmap(x_sc, u_sc)
                    out_sc_g = sp.expmap(
                        x_sc.clone().requires_grad_(True),
                        u_sc.clone().requires_grad_(True),
                    ).detach()
                    self.assertEqual(out_sc_ng.shape, x_sc.shape)
                    tol_sc = 1e-12 if dt_sc == torch.float64 else 1e-6
                    torch.testing.assert_close(
                        out_sc_ng, out_sc_g, rtol=tol_sc, atol=tol_sc
                    )
                    # For orthogonal broadcast tangents (<x, u_b> == 0), ||expmap|| == 1.
                    if (
                        x_sc.shape[-1] in (2, 3)
                        and abs(float(x_sc.sum().item())) < 1e-6
                    ):
                        torch.testing.assert_close(
                            out_sc_g.norm(dim=-1),
                            torch.ones(out_sc_g.shape[:-1], device=dev, dtype=dt_sc),
                            rtol=tol_sc,
                            atol=tol_sc,
                        )

                # 2b. Large finite norm_u phase alignment (sin(r)/r vs cos(r) keeps
                #     ||expmap|| == 1.0 even at norm_u = 1e3, 1e7 in fp32 and 1e15 in fp64).
                for dt_lg, r_lg, norm_tol in (
                    (torch.float32, 1e3, 1e-6),
                    (torch.float32, 10_000_001.0, 1e-6),
                    (torch.float64, 1e15, 1e-13),
                ):
                    x_lg = torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=dt_lg)
                    u_lg = torch.tensor([[0.0, r_lg, 0.0]], device=dev, dtype=dt_lg)
                    with torch.no_grad():
                        y_lg_ng = sp.expmap(x_lg, u_lg)
                    y_lg_g = sp.expmap(
                        x_lg.clone().requires_grad_(True),
                        u_lg.clone().requires_grad_(True),
                    ).detach()
                    for y_lg in (y_lg_ng, y_lg_g):
                        self.assertAlmostEqual(
                            float(y_lg.double().norm(dim=-1).item()),
                            1.0,
                            delta=norm_tol,
                        )
                    torch.testing.assert_close(
                        y_lg_ng, y_lg_g, rtol=norm_tol, atol=norm_tol
                    )

                # Multi-component large FP32 tangent (||u|| ~ 2e7): no_grad and grad
                # must compute identical norm_u (zero phase divergence).
                x_mc = torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
                u_mc = torch.tensor(
                    [[0.0, -1975236.5, -19378622.0]], device=dev, dtype=torch.float32
                )
                with torch.no_grad():
                    y_mc_ng = sp.expmap(x_mc, u_mc)
                y_mc_g = sp.expmap(
                    x_mc.clone().requires_grad_(True),
                    u_mc.clone().requires_grad_(True),
                ).detach()
                torch.testing.assert_close(y_mc_ng, y_mc_g, rtol=1e-6, atol=1e-6)

                # 2c. Degenerate & extreme retraction (u == 0) matches grad path bitwise.
                for dt_deg, x_vals in (
                    (torch.float32, [0.0, 0.0, 0.0]),
                    (torch.float32, [1e-25, 0.0, 0.0]),
                    (torch.float32, [1e38, 0.0, 0.0]),
                    (torch.float32, [float("inf"), 0.0, 0.0]),
                    (torch.float32, [float("nan"), 0.0, 0.0]),
                    (torch.float64, [1e-200, 0.0, 0.0]),
                    (torch.float64, [1e300, 0.0, 0.0]),
                ):
                    x_d = torch.tensor([x_vals], device=dev, dtype=dt_deg)
                    u_d = torch.zeros_like(x_d)
                    with torch.no_grad():
                        y_d_ng = sp.expmap(x_d, u_d)
                    y_d_g = sp.expmap(
                        x_d.clone().requires_grad_(True),
                        u_d.clone().requires_grad_(True),
                    ).detach()
                    torch.testing.assert_close(
                        y_d_ng, y_d_g, rtol=0.0, atol=0.0, equal_nan=True
                    )

                # 2d. Tiny non-zero u (1e-20 fp32, 1e-155 fp64) 2nd-order AD stays finite
                #     (norm_u is already masked to 1.0 outside use_trig before sin(r)/r),
                #     and asymmetric D == 0 broadcast (4, 0) + () / (4, 1) returns (4, 0).
                for dt_t2, u_val_t2 in (
                    (torch.float32, 1e-20),
                    (torch.float64, 1e-155),
                ):
                    x_t2 = torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=dt_t2)
                    u_t2 = torch.tensor(
                        [[0.0, u_val_t2, 0.0]],
                        device=dev,
                        dtype=dt_t2,
                        requires_grad=True,
                    )
                    (g1_t2,) = torch.autograd.grad(
                        sp.expmap(x_t2, u_t2)[0, 1], (u_t2,), create_graph=True
                    )
                    (g2_t2,) = torch.autograd.grad(g1_t2.sum(), (u_t2,))
                    self.assertTrue(torch.isfinite(g1_t2).all())
                    self.assertTrue(torch.isfinite(g2_t2).all())

                # 2e. Second-order HVP accuracy just above the 0.02 Taylor switch
                #     (0.02 < ||u|| < 1.0 uses sinc(r/pi) to avoid sin(r)/r double-
                #     backward cancellation; verified vs exact float64 Taylor oracle).
                for dt_h, radii, h_tol in (
                    (torch.float32, (0.025, 0.05), 1.5e-6),
                    (torch.float64, (0.0201, 0.025), 1e-14),
                ):
                    for r_val in radii:
                        x_h = torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=dt_h)
                        u_h = torch.tensor(
                            [[0.0, 0.6 * r_val, 0.8 * r_val]],
                            device=dev,
                            dtype=dt_h,
                            requires_grad=True,
                        )
                        (g_h,) = torch.autograd.grad(
                            sp.expmap(x_h, u_h).sum(), (u_h,), create_graph=True
                        )
                        (h_h,) = torch.autograd.grad(g_h.sum(), (u_h,))
                        # Independent closed-form Taylor oracle (exact to <1e-16 for
                        # r <= 0.05) for H @ ones of f(u) = sum(expmap(e1, u)).
                        u0_f = [float(v) for v in u_h[0].detach().cpu()]
                        r2_f = sum(v * v for v in u0_f)
                        su = sum(u0_f)
                        g1 = (
                            -1.0
                            + r2_f / 6.0
                            - r2_f**2 / 120.0
                            + r2_f**3 / 5040.0
                            - r2_f**4 / 362880.0
                        )
                        g2 = (
                            1.0 / 3.0
                            - r2_f / 30.0
                            + r2_f**2 / 840.0
                            - r2_f**3 / 45360.0
                            + r2_f**4 / 3991680.0
                        )
                        s1 = -g2
                        s2 = (
                            1.0 / 15.0
                            - r2_f / 210.0
                            + r2_f**2 / 7560.0
                            - r2_f**3 / 498960.0
                            + r2_f**4 / 51891840.0
                        )
                        h_ref = torch.tensor(
                            [
                                [
                                    (g1 + su * s1)
                                    + (g2 + su * s2) * su * ui
                                    + s1 * (3.0 * ui + su)
                                    for ui in u0_f
                                ]
                            ],
                            device=dev,
                            dtype=torch.float64,
                        )
                        torch.testing.assert_close(
                            h_h.double(), h_ref, rtol=0.0, atol=h_tol
                        )
                self.assertEqual(
                    sp.expmap(
                        torch.empty(4, 0, device=dev), torch.tensor(0.0, device=dev)
                    ).shape,
                    (4, 0),
                )
                self.assertEqual(
                    sp.expmap(
                        torch.empty(4, 0, device=dev), torch.zeros(4, 1, device=dev)
                    ).shape,
                    (4, 0),
                )

                # 2f. Mixed-rank broadcast in Sphere.logmap ((2, 3) with (3,) and
                #     reverse (3,) with (2, 3) containing an inf row): each operand
                #     must reduce on its own event axis without poisoning valid rows.
                x_lr1 = torch.tensor(
                    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=dev, dtype=torch.float64
                )
                y_lr1 = torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float64)
                expected_pi2 = torch.tensor(
                    [0.0, math.pi / 2.0, 0.0], device=dev, dtype=torch.float64
                )
                out_lr1 = sp.logmap(x_lr1, y_lr1)
                torch.testing.assert_close(
                    out_lr1,
                    expected_pi2.unsqueeze(0).expand(2, 3),
                    rtol=1e-12,
                    atol=1e-12,
                )
                x_lr2 = torch.tensor(
                    [1.0, 0.0, 0.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                y_lr2 = torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, float("inf"), 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                out_lr2 = sp.logmap(x_lr2, y_lr2)
                torch.testing.assert_close(
                    out_lr2[0], expected_pi2, rtol=1e-12, atol=1e-12
                )
                self.assertTrue(torch.isnan(out_lr2[1]).all())
                (gx_lr2,) = torch.autograd.grad(out_lr2[0].sum(), (x_lr2,))
                self.assertTrue(torch.isfinite(gx_lr2).all())

                # 3. Inference mode inside AND inference tensor passed outside inference_mode().
                with torch.inference_mode():
                    x_inf = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
                    u_inf = torch.tensor([[0.0, 0.5, 0.0]], device=dev)
                    out_in = sp.expmap(x_inf, u_inf)
                out_out = sp.expmap(x_inf, u_inf)
                exp_05 = torch.tensor([[math.cos(0.5), math.sin(0.5), 0.0]], device=dev)
                torch.testing.assert_close(out_in, exp_05, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(out_out, exp_05, rtol=1e-6, atol=1e-6)

                # 4. Eager (and torch.jit.trace when available) shared-broadcast
                #    isolation: an inf/NaN/overflowing row in u must NOT poison
                #    1st/2nd-order gradients into shared broadcast inputs x or w.
                x_sh = torch.tensor(
                    [1.0, 0.0, 0.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                w_sh = torch.zeros(
                    3, device=dev, dtype=torch.float64, requires_grad=True
                )
                u_sh = (
                    torch.tensor(
                        [[0.0, 0.0, 0.0], [0.0, float("inf"), 0.0]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    + w_sh
                )
                y_sh = sp.expmap(x_sh, u_sh)
                self.assertTrue(torch.isnan(y_sh[1]).all())
                gx_sh1, gw_sh1 = torch.autograd.grad(
                    y_sh[0, 1], (x_sh, w_sh), create_graph=True
                )
                torch.testing.assert_close(
                    gw_sh1,
                    torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertTrue(torch.isfinite(gx_sh1).all())
                gx_sh2, gw_sh2 = torch.autograd.grad(
                    gx_sh1.sum() + gw_sh1.sum(), (x_sh, w_sh)
                )
                self.assertTrue(torch.isfinite(gx_sh2).all())
                self.assertTrue(torch.isfinite(gw_sh2).all())

                jit_trace = getattr(torch.jit, "trace", None)
                if jit_trace is not None:
                    with torch.no_grad():
                        traced = jit_trace(
                            lambda a, b: sp.expmap(a, b),
                            (x[:2].double(), u[:2].double()),
                        )
                    x_tr = torch.tensor(
                        [1.0, 0.0, 0.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    u_tr = torch.tensor(
                        [[0.0, 0.0, 0.0], [0.0, float("inf"), 0.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y_tr = traced(x_tr, u_tr)
                    gx1, gu1 = torch.autograd.grad(
                        y_tr[0, 1], (x_tr, u_tr), create_graph=True
                    )
                    self.assertTrue(torch.isfinite(gx1).all())
                    self.assertTrue(torch.isfinite(gu1).all())
                    gx2, gu2 = torch.autograd.grad(gx1.sum() + gu1.sum(), (x_tr, u_tr))
                    self.assertTrue(torch.isfinite(gx2).all())
                    self.assertTrue(torch.isfinite(gu2).all())

                # 5. Forward AD (jvp & dual_level) and vmap parity.
                xf = torch.tensor(
                    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                uf = torch.tensor(
                    [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                tu = torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                jvp_res = torch.func.jvp(
                    lambda a, b: sp.expmap(a, b), (xf, uf), (torch.zeros_like(xf), tu)
                )
                self.assertTrue(torch.isfinite(jvp_res[0]).all())
                self.assertTrue(torch.isfinite(jvp_res[1]).all())
                with torch.autograd.forward_ad.dual_level():
                    du = torch.autograd.forward_ad.make_dual(uf, tu)
                    pr_d, tan_d = torch.autograd.forward_ad.unpack_dual(
                        sp.expmap(xf, du)
                    )
                    assert tan_d is not None
                    torch.testing.assert_close(pr_d, jvp_res[0], rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(
                        tan_d, jvp_res[1], rtol=1e-12, atol=1e-12
                    )
                vm_exp = torch.vmap(lambda a, b: sp.expmap(a, b))(xf, uf)
                torch.testing.assert_close(vm_exp, jvp_res[0], rtol=1e-12, atol=1e-12)

        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            bsz, dim = 4096, 1024
            single_buf_bytes = bsz * dim * 4  # 16 MiB
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(812)
                xc = sp.projx(torch.randn(bsz, dim, device="cuda"))
                uc = sp.proju(xc, torch.randn(bsz, dim, device="cuda") * 0.5)
                # Independent float64 great-circle oracle.
                xd, ud = xc.double(), uc.double()
                rd = ud.norm(dim=-1, keepdim=True)
                oracle = (xd * torch.cos(rd) + ud * (torch.sin(rd) / rd)).float()
                with torch.no_grad():
                    _ = sp.expmap(xc, uc)
                    torch.cuda.synchronize()
                    base_ng = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    out_ng = sp.expmap(xc, uc)
                    torch.cuda.synchronize()
                    peak_ng = torch.cuda.max_memory_allocated() - base_ng
                torch.testing.assert_close(out_ng, oracle, rtol=1e-5, atol=1e-6)
                # Baseline allocated ~3.0x single_buf_bytes (48 MiB); fused vector_norm
                # + in-place retraction/selection allocates ~2.0x single_buf_bytes (32 MiB).
                self.assertLess(peak_ng, int(2.5 * single_buf_bytes))

    def test_euclidean_sphere_and_geodesic_extreme_precision_and_scale(self) -> None:
        from flow_matching.path import GeodesicProbPath
        from flow_matching.path.scheduler import CondOTScheduler
        from flow_matching.utils.manifolds import PoincareBall

        euc = Euclidean()
        sp = Sphere()
        ball = PoincareBall()
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

        for dev in devices:
            with self.subTest(device=dev):
                # 1. Euclidean FP16 opposite-sign (-60000 -> +60000) with FP32 time AND all-FP16!
                x_big = torch.tensor([[-60000.0]] * 3, dtype=torch.float16, device=dev)
                t_fp32 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, device=dev)
                sample = GeodesicProbPath(CondOTScheduler(), euc).sample(
                    x_big, -x_big, t_fp32
                )
                self.assertEqual(sample.x_t.dtype, torch.float32)
                self.assertEqual(sample.dx_t.dtype, torch.float32)
                torch.testing.assert_close(
                    sample.x_t.flatten(),
                    torch.tensor([-60000.0, 0.0, 60000.0], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    sample.dx_t.flatten(),
                    torch.tensor([120000.0, 120000.0, 120000.0], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # All-FP16 Euclidean geodesic_and_velocity, exact x_0 == x_1 bitwise preservation,
                # and 0-D scalar alpha_t dtype parity with PyTorch!
                xt16, _ = euc.geodesic_and_velocity(
                    x_big,
                    -x_big,
                    t_fp32.half().unsqueeze(-1),
                    torch.full((3, 1), 0.5, dtype=torch.float16, device=dev),
                )
                torch.testing.assert_close(
                    xt16.flatten(),
                    torch.tensor(
                        [-60000.0, 0.0, 60000.0], dtype=torch.float16, device=dev
                    ),
                    rtol=1e-3,
                    atol=1e-3,
                )
                xt_0d, dx_0d = euc.geodesic_and_velocity(
                    x_big,
                    -x_big,
                    torch.tensor(0.5, dtype=torch.float32, device=dev),
                    torch.tensor(0.5, dtype=torch.float32, device=dev),
                )
                self.assertEqual(xt_0d.dtype, torch.float16)
                self.assertEqual(dx_0d.dtype, torch.float16)
                x_eq = torch.tensor([[0.3, -1.7, 2.9]], device=dev)
                xt_eq, _ = euc.geodesic_and_velocity(
                    x_eq,
                    x_eq,
                    torch.tensor([[0.3]], device=dev),
                    torch.tensor([[1.0]], device=dev),
                )
                self.assertTrue(torch.equal(xt_eq, x_eq))
                # 1b. Euclidean exact endpoint t=1.0 (a=1e8 -> b=1.0), FP32 -3e38 -> +3e38
                #     with FP64 t (no premature FP32 subtraction overflow), instance expmap
                #     override dispatch, and complex t rejection across manifolds!
                a_1e8 = torch.full((3, 1), 1e8, device=dev)
                b_1 = torch.ones_like(a_1e8)
                t_051 = torch.tensor([0.0, 0.5, 1.0], device=dev)
                g_euc = GeodesicProbPath(CondOTScheduler(), euc)
                s_1e8 = g_euc.sample(a_1e8, b_1, t_051)
                self.assertEqual(float(s_1e8.x_t[-1, 0].item()), 1.0)
                self.assertEqual(float(s_1e8.x_t[0, 0].item()), 1e8)
                geo_1e8 = geodesic(euc, a_1e8[0], b_1[0])(t_051)
                self.assertEqual(float(geo_1e8[-1, 0].item()), 1.0)
                self.assertEqual(float(geo_1e8[0, 0].item()), 1e8)

                a_3e38 = torch.full((3, 1), -3e38, dtype=torch.float32, device=dev)
                b_3e38 = torch.full((3, 1), 3e38, dtype=torch.float32, device=dev)
                t_64 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, device=dev)
                s_3e38 = g_euc.sample(a_3e38, b_3e38, t_64)
                torch.testing.assert_close(
                    s_3e38.x_t.flatten(),
                    torch.tensor([-3e38, 0.0, 3e38], dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    s_3e38.dx_t.flatten(),
                    torch.full(
                        (3,),
                        float(
                            b_3e38[0, 0].double().item() - a_3e38[0, 0].double().item()
                        ),
                        dtype=torch.float64,
                        device=dev,
                    ),
                    rtol=1e-6,
                    atol=0.0,
                )
                geo_3e38 = geodesic(euc, a_3e38[0], b_3e38[0])(t_64)
                torch.testing.assert_close(
                    geo_3e38.flatten(),
                    torch.tensor([-3e38, 0.0, 3e38], dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )

                m_ex = Euclidean()
                setattr(m_ex, "expmap", lambda x, u: x + 2.0 * u)
                s_ex = GeodesicProbPath(CondOTScheduler(), m_ex).sample(
                    torch.zeros(1, 2, device=dev),
                    torch.ones(1, 2, device=dev),
                    torch.tensor([0.25], device=dev),
                )
                torch.testing.assert_close(
                    s_ex.x_t, torch.full((1, 2), 0.5, device=dev), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    s_ex.dx_t, torch.full((1, 2), 2.0, device=dev), rtol=1e-6, atol=1e-6
                )
                geo_ex = geodesic(
                    m_ex, torch.zeros(2, device=dev), torch.ones(2, device=dev)
                )(torch.tensor([0.25], device=dev))
                torch.testing.assert_close(
                    geo_ex, torch.full((1, 2), 0.5, device=dev), rtol=1e-6, atol=1e-6
                )
                delattr(m_ex, "expmap")
                self.assertNotIn("_has_instance_expmap", m_ex.__dict__)
                # Post-creation instance expmap override on a cached geodesic closure
                # is observed cleanly, same-dtype +-0.75*finfo.max spans stay finite
                # across [0, 0.125, 0.5, 0.75, 1], and bool alpha_t still works!
                m_late = Euclidean()
                g_late = geodesic(
                    m_late, torch.zeros(2, device=dev), torch.ones(2, device=dev)
                )
                setattr(m_late, "expmap", lambda x, u: x + 2.0 * u)
                torch.testing.assert_close(
                    g_late(torch.tensor([0.25], device=dev)),
                    torch.full((1, 2), 0.5, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                for dt_ov in (torch.bfloat16, torch.float32, torch.float64):
                    mag = 0.75 * float(torch.finfo(dt_ov).max)
                    a_ov = torch.full((5, 1), mag, dtype=dt_ov, device=dev)
                    t_ov = torch.tensor(
                        [0.0, 0.125, 0.5, 0.75, 1.0], dtype=dt_ov, device=dev
                    )
                    s_ov = g_euc.sample(a_ov, -a_ov, t_ov)
                    exp_ov = torch.tensor(
                        [mag, 0.75 * mag, 0.0, -0.5 * mag, -mag],
                        dtype=dt_ov,
                        device=dev,
                    )
                    torch.testing.assert_close(
                        s_ov.x_t.flatten(), exp_ov, rtol=1e-2, atol=0.0
                    )
                    geo_ov = geodesic(euc, a_ov[0], -a_ov[0])(t_ov)
                    torch.testing.assert_close(
                        geo_ov.flatten(), exp_ov, rtol=1e-2, atol=0.0
                    )
                xt_b, dx_b = euc.geodesic_and_velocity(
                    torch.zeros(1, 2, device=dev),
                    torch.ones(1, 2, device=dev),
                    torch.tensor([True], device=dev),
                    torch.tensor([True], device=dev),
                )
                torch.testing.assert_close(xt_b, torch.ones(1, 2, device=dev))
                torch.testing.assert_close(dx_b, torch.ones(1, 2, device=dev))
                # Late FP16 expmap override keeps float32 promotion (-60000 -> +60000),
                # AND Poly(2) velocity with +-0.75*finfo.max stays finite & isolates sibling grad!
                m_late_h = Euclidean()
                g_late_h = geodesic(
                    m_late_h,
                    torch.tensor([-60000.0], dtype=torch.float16, device=dev),
                    torch.tensor([60000.0], dtype=torch.float16, device=dev),
                )
                setattr(m_late_h, "expmap", lambda x, u: x + u)
                torch.testing.assert_close(
                    g_late_h(
                        torch.tensor([0.0, 0.5, 1.0], dtype=torch.float16, device=dev)
                    ).flatten(),
                    torch.tensor(
                        [-60000.0, 0.0, 60000.0], dtype=torch.float16, device=dev
                    ),
                    rtol=1e-3,
                    atol=1e-3,
                )
                from flow_matching.path.scheduler import PolynomialConvexScheduler

                for dt_v in (torch.float32, torch.float64):
                    b_v = 0.75 * float(torch.finfo(dt_v).max)
                    z_v = torch.tensor(0.0, dtype=dt_v, device=dev, requires_grad=True)
                    t_v = torch.tensor([0.125, 0.25], dtype=dt_v, device=dev) + z_v
                    s_v = GeodesicProbPath(
                        PolynomialConvexScheduler(n=2.0), euc
                    ).sample(
                        torch.tensor([[-b_v], [0.0]], dtype=dt_v, device=dev),
                        torch.tensor([[b_v], [2.0]], dtype=dt_v, device=dev),
                        t_v,
                    )
                    torch.testing.assert_close(
                        s_v.dx_t[0, 0],
                        torch.tensor(0.5 * b_v, dtype=dt_v, device=dev),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    gz_v = torch.autograd.grad(s_v.dx_t[1, 0], z_v)[0]
                    torch.testing.assert_close(
                        gz_v,
                        torch.tensor(4.0, dtype=dt_v, device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                # Extrapolation beyond [0, 1] with overflowing u stays accurate, and
                # late logmap override on integer geodesic() is observed dynamically!
                fmax32 = float(torch.finfo(torch.float32).max)
                g_ext = geodesic(
                    euc,
                    torch.tensor([0.75 * fmax32], device=dev),
                    torch.tensor([-0.375 * fmax32], device=dev),
                )(torch.tensor([0.5, 1.0, 1.25], device=dev))
                torch.testing.assert_close(
                    g_ext.flatten() / fmax32,
                    torch.tensor([0.1875, -0.375, -0.65625], device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                m_late_log = Euclidean()
                g_late_int = geodesic(
                    m_late_log,
                    torch.tensor([1], device=dev),
                    torch.tensor([5], device=dev),
                )
                setattr(m_late_log, "logmap", lambda x, y: 2.0 * (y - x))
                torch.testing.assert_close(
                    g_late_int(torch.tensor(0.25, device=dev)),
                    torch.tensor([3.0], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # Non-finite endpoints (NaN / +inf) must propagate through Euclidean
                # interpolation rather than collapsing via safe_u = 0!
                a_nf = torch.tensor([[1.0], [float("nan")]], device=dev)
                b_nf = a_nf.flip(0)
                t_nf = torch.tensor([0.25, 0.75], device=dev)
                self.assertTrue(
                    torch.isnan(g_euc.sample(a_nf, b_nf, t_nf).x_t).all().item()
                )
                self.assertTrue(
                    torch.isnan(
                        geodesic(euc, a_nf[0], b_nf[0])(torch.tensor(0.25, device=dev))
                    )
                    .all()
                    .item()
                )
                a_inf = torch.tensor([[1.0], [float("inf")]], device=dev)
                self.assertTrue(
                    torch.isposinf(g_euc.sample(a_inf, a_inf.flip(0), t_nf).x_t)
                    .all()
                    .item()
                )
                # 0-D complex coefficients raise TypeError (no silent imaginary drop)!
                with self.assertRaises(TypeError):
                    euc.geodesic_and_velocity(
                        torch.zeros(1, 2, device=dev),
                        torch.ones(1, 2, device=dev),
                        torch.tensor(0.5 + 0.5j, device=dev),
                        torch.tensor(0.5 + 0.5j, device=dev),
                    )
                # 0-D geodesic() endpoint, FP64 promotion on float32 endpoints, and
                # integer-endpoint anchoring (kills all 4 precision/anchoring mutants)!
                geo_0d = geodesic(euc, a_1e8[0], b_1[0])(torch.tensor(1.0, device=dev))
                self.assertEqual(float(geo_0d.item()), 1.0)
                x_a = torch.ones(1, 1, device=dev)
                x_b = torch.full((1, 1), 2.0**-30, device=dev)
                half64 = torch.full((1, 1), 0.5, dtype=torch.float64, device=dev)
                xt_p, dx_p = euc.geodesic_and_velocity(
                    x_a, x_b, half64, torch.ones_like(half64)
                )
                self.assertEqual(xt_p.item(), 0.5 + 2.0**-31)
                self.assertEqual(dx_p.item(), 2.0**-30 - 1.0)
                geo_p = geodesic(euc, x_a[0], x_b[0])(
                    torch.tensor(0.5, dtype=torch.float64, device=dev)
                )
                self.assertEqual(geo_p.item(), 0.5 + 2.0**-31)
                one64 = torch.ones(1, 1, dtype=torch.float64, device=dev)
                xt_i, _ = euc.geodesic_and_velocity(
                    torch.tensor([[2**60]], device=dev),
                    torch.tensor([[1]], device=dev),
                    one64,
                    one64,
                )
                self.assertEqual(xt_i.item(), 1.0)
                # Huge d_alpha (0.75 * finfo.max on b=[0.25, 0.0]) AND fp16 d_alpha=40000
                # with fp32 points must NOT overflow d_alpha * 2 -> inf -> inf * 0 = NaN!
                for dt_hd in (torch.float32, torch.float64):
                    n_hd = 0.75 * float(torch.finfo(dt_hd).max)
                    z_hd = torch.zeros(1, 2, dtype=dt_hd, device=dev)
                    b_hd = torch.tensor([[0.25, 0.0]], dtype=dt_hd, device=dev)
                    s_hd = GeodesicProbPath(
                        PolynomialConvexScheduler(n=n_hd), euc
                    ).sample(z_hd, b_hd, torch.ones(1, dtype=dt_hd, device=dev))
                    torch.testing.assert_close(
                        s_hd.dx_t,
                        torch.tensor([[0.25 * n_hd, 0.0]], dtype=dt_hd, device=dev),
                        rtol=1e-5,
                        atol=0.0,
                    )
                x_h32 = torch.zeros(
                    1, 2, dtype=torch.float32, device=dev, requires_grad=True
                )
                _, dx_h32 = euc.geodesic_and_velocity(
                    x_h32,
                    torch.tensor([[0.25, 0.0]], dtype=torch.float32, device=dev),
                    torch.tensor([[0.25]], dtype=torch.float16, device=dev),
                    torch.tensor([[40000.0]], dtype=torch.float16, device=dev),
                )
                torch.testing.assert_close(
                    dx_h32,
                    torch.tensor([[10000.0, 0.0]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                (gx_h32,) = torch.autograd.grad(dx_h32[0, 0], (x_h32,))
                torch.testing.assert_close(
                    gx_h32,
                    torch.tensor([[-40000.0, 0.0]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                # Huge extrapolation t = 2^127 on 0 -> 0.25 stays exact 2^125 (no inf)!
                geo_big_t = geodesic(
                    euc,
                    torch.tensor([0.0], device=dev),
                    torch.tensor([0.25], device=dev),
                )(torch.tensor(2.0**127, device=dev))
                torch.testing.assert_close(
                    geo_big_t,
                    torch.tensor([2.0**125], device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                # Finite VJPs for huge d_alpha (2^127 / 2^1023), huge upstream
                # cotangent (0.75 * finfo.max), and subnormal Poly(0.75*fmax) dx_t!
                for dt_vj, big_da_v in (
                    (torch.float32, 2.0**127),
                    (torch.float64, 2.0**1023),
                ):
                    x_vj = torch.zeros(
                        1, 2, dtype=dt_vj, device=dev, requires_grad=True
                    )
                    y_vj = torch.tensor([[0.25, 0.0]], dtype=dt_vj, device=dev)
                    _, v_vj = euc.geodesic_and_velocity(
                        x_vj,
                        y_vj,
                        torch.tensor([[0.25]], dtype=dt_vj, device=dev),
                        torch.tensor([[big_da_v]], dtype=dt_vj, device=dev),
                    )
                    (gx_vj,) = torch.autograd.grad(v_vj[0, 0], (x_vj,))
                    self.assertEqual(float(gx_vj[0, 0].item()), -big_da_v)
                    a_up = torch.zeros(
                        1, 1, dtype=dt_vj, device=dev, requires_grad=True
                    )
                    b_up = torch.ones(1, 1, dtype=dt_vj, device=dev, requires_grad=True)
                    g_up = 0.75 * float(torch.finfo(dt_vj).max)
                    s_up = g_euc.sample(
                        a_up, b_up, torch.tensor([0.5], dtype=dt_vj, device=dev)
                    )
                    ga_up, gb_up = torch.autograd.grad(
                        s_up.dx_t.sum() * g_up, (a_up, b_up)
                    )
                    torch.testing.assert_close(
                        ga_up,
                        torch.tensor([[-g_up]], dtype=dt_vj, device=dev),
                        rtol=1e-6,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        gb_up,
                        torch.tensor([[g_up]], dtype=dt_vj, device=dev),
                        rtol=1e-6,
                        atol=0.0,
                    )
                    sub_b = torch.nextafter(
                        torch.zeros(1, 1, dtype=dt_vj, device=dev),
                        torch.ones(1, 1, dtype=dt_vj, device=dev),
                    )
                    s_sub_v = GeodesicProbPath(
                        PolynomialConvexScheduler(n=g_up), euc
                    ).sample(
                        torch.zeros_like(sub_b),
                        sub_b,
                        torch.ones(1, dtype=dt_vj, device=dev),
                    )
                    self.assertGreater(float(s_sub_v.dx_t.item()), 0.0)
                # Translation invariance on offset adjacent floats (1e8->1e8+8 FP32,
                # 1e16->1e16+2 FP64 under Poly(2) at t=0.35 -> 5.6 and 1.4, NOT 8 / 1)!
                for dt_ti, base_ti, delta_ti in (
                    (torch.float32, 1e8, 8.0),
                    (torch.float64, 1e16, 2.0),
                ):
                    s_ti = GeodesicProbPath(
                        PolynomialConvexScheduler(n=2.0), euc
                    ).sample(
                        torch.tensor([[base_ti]], dtype=dt_ti, device=dev),
                        torch.tensor([[base_ti + delta_ti]], dtype=dt_ti, device=dev),
                        torch.tensor([0.35], dtype=dt_ti, device=dev),
                    )
                    torch.testing.assert_close(
                        s_ti.dx_t,
                        torch.tensor([[0.7 * delta_ti]], dtype=dt_ti, device=dev),
                        rtol=1e-6,
                        atol=0.0,
                    )

                for man_ct in (euc, FlatTorus(), sp, ball):
                    p0_ct = man_ct.projx(torch.tensor([0.1, 0.2, 0.3], device=dev))
                    p1_ct = man_ct.projx(torch.tensor([0.2, 0.1, 0.3], device=dev))
                    with self.assertRaises(TypeError):
                        geodesic(man_ct, p0_ct, p1_ct)(
                            torch.tensor([0.5 + 1j], device=dev)
                        )

                # 2. Sphere.proju FP16 & FP32 large tangent vectors + small-component & grad preservation!
                x_sp = torch.full((4,), 0.5, dtype=torch.float16, device=dev)
                u_sp = torch.tensor(
                    [60000.0, 60000.0, 40000.0, 40000.0],
                    dtype=torch.float16,
                    device=dev,
                )
                p_sp = sp.proju(x_sp, u_sp)
                self.assertEqual(p_sp.dtype, torch.float16)
                torch.testing.assert_close(
                    p_sp,
                    torch.tensor(
                        [10000.0, 10000.0, -10000.0, -10000.0],
                        dtype=torch.float16,
                        device=dev,
                    ),
                    rtol=1e-3,
                    atol=1.0,
                )
                u_sp32 = torch.tensor(
                    [3e38, 3e38, 2e38, 2e38], dtype=torch.float32, device=dev
                )
                p_sp32 = sp.proju(torch.full((4,), 0.5, device=dev), u_sp32)
                torch.testing.assert_close(
                    p_sp32,
                    torch.tensor([5e37, 5e37, -5e37, -5e37], device=dev),
                    rtol=1e-6,
                    atol=1e31,
                )
                # Large + tiny mixed components keep tiny component exact AND grad finite!
                x_e0 = torch.tensor([1.0, 0.0], device=dev)
                u_mix = torch.tensor([3e38, 1.0], device=dev, requires_grad=True)
                p_mix = sp.proju(x_e0, u_mix)
                g_mix = torch.autograd.grad(2.0 * p_mix[1], u_mix)[0]
                torch.testing.assert_close(
                    g_mix, torch.tensor([0.0, 2.0], device=dev), rtol=1e-6, atol=1e-6
                )
                p_tiny = sp.proju(x_e0, torch.tensor([1e38, 1e-8], device=dev))
                torch.testing.assert_close(
                    p_tiny, torch.tensor([0.0, 1e-8], device=dev), rtol=1e-6, atol=0.0
                )
                p_tiny2 = sp.proju(x_e0, torch.tensor([3e38, 1e-10], device=dev))
                torch.testing.assert_close(
                    p_tiny2, torch.tensor([0.0, 1e-10], device=dev), rtol=1e-6, atol=0.0
                )
                # Correction dot*x > fmax on x=[0.8, 0.6], u=[3.2e38, 3.2e38] stays finite!
                p_corr = sp.proju(
                    torch.tensor([0.8, 0.6], device=dev),
                    torch.tensor([3.2e38, 3.2e38], device=dev),
                )
                torch.testing.assert_close(
                    p_corr,
                    torch.tensor([-3.84e37, 5.12e37], device=dev),
                    rtol=1e-5,
                    atol=1e32,
                )
                # Sphere.proju compiles under fullgraph=True (including dynamic=True)!
                try:
                    c_proju = torch.compile(
                        sp.proju, backend="aot_eager", fullgraph=True, dynamic=True
                    )
                    torch.testing.assert_close(
                        c_proju(
                            torch.tensor([[0.8, 0.6]], device=dev),
                            torch.tensor([[3.2e38, 3.2e38]], device=dev),
                        ),
                        p_corr.unsqueeze(0),
                        rtol=1e-5,
                        atol=1e32,
                    )
                finally:
                    torch._dynamo.reset()

                # 3. Sphere.projx extreme magnitudes (fp32/bf16/fp64) + exact grads
                #    + unchanged zero/inf -> NaN contract!
                inv_sqrt2 = math.sqrt(0.5)
                # Explicit bfloat16 extreme-scale & float64-accumulation parity tests
                # (catches both missing bf16 promotion and falling back to gated bf16!).
                for bf_mag in (1e25, 1e-25):
                    v_bf = sp.projx(
                        torch.tensor([bf_mag, bf_mag], dtype=torch.bfloat16, device=dev)
                    )
                    self.assertEqual(v_bf.dtype, torch.bfloat16)
                    torch.testing.assert_close(
                        v_bf,
                        torch.tensor(
                            [inv_sqrt2, inv_sqrt2], dtype=torch.bfloat16, device=dev
                        ),
                        rtol=1e-2,
                        atol=1e-2,
                    )
                x_bf16 = (
                    (
                        torch.randn(4096, 3, generator=torch.Generator().manual_seed(0))
                        * 3
                    )
                    .bfloat16()
                    .to(dev)
                )
                self.assertTrue(
                    torch.equal(sp.projx(x_bf16), sp.projx(x_bf16.float()).bfloat16())
                )
                for mag in (1e25, 1e-25, 1e-44):
                    v_in = torch.tensor(
                        [mag, mag], dtype=torch.float32, device=dev, requires_grad=True
                    )
                    v_out = sp.projx(v_in)
                    torch.testing.assert_close(
                        v_out,
                        torch.tensor([inv_sqrt2, inv_sqrt2], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    if mag >= 1e-25:
                        g_v = torch.autograd.grad(v_out[0], v_in)[0]
                        self.assertTrue(torch.isfinite(g_v).all())
                        expected_g = 0.5 * inv_sqrt2 / mag
                        torch.testing.assert_close(
                            g_v,
                            torch.tensor([expected_g, -expected_g], device=dev),
                            rtol=1e-5,
                            atol=0.0,
                        )
                self.assertTrue(
                    torch.isnan(sp.projx(torch.zeros(2, device=dev))).all().item()
                )
                inf_out = sp.projx(torch.tensor([float("inf"), 1.0], device=dev))
                self.assertTrue(torch.isnan(inf_out[0]).item())
                self.assertEqual(float(inf_out[1].item()), 0.0)

                # 4. geodesic() FP16 near-boundary PoincareBall antipodes (midpoint 0, endpoint -x!).
                x_pb = torch.tensor(
                    [0.59814453125, 0.79736328125], dtype=torch.float16, device=dev
                )
                pts_pb = geodesic(ball, x_pb, -x_pb)(
                    torch.tensor([0.5, 1.0], dtype=torch.float32, device=dev)
                )
                self.assertEqual(pts_pb.dtype, torch.float32)
                torch.testing.assert_close(
                    pts_pb[0], torch.zeros(2, device=dev), rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    pts_pb[1], (-x_pb).float(), rtol=1e-4, atol=1e-4
                )
                # All-FP16 geodesic() preserves FP16 output dtype & exact midpoint/endpoint!
                pts_pb16 = geodesic(ball, x_pb, -x_pb)(
                    torch.tensor([0.5, 1.0], dtype=torch.float16, device=dev)
                )
                self.assertEqual(pts_pb16.dtype, torch.float16)
                torch.testing.assert_close(
                    pts_pb16[0],
                    torch.zeros(2, dtype=torch.float16, device=dev),
                    rtol=1e-3,
                    atol=1e-3,
                )
                torch.testing.assert_close(pts_pb16[1], -x_pb, rtol=1e-3, atol=1e-3)
                # Half-precision FlatTorus geodesic() stays strictly inside [0, 2*pi) (invariant
                # under projx, never rounding to dtype(2*pi)!) for both 1-D and 0-D scalar times!
                torus = FlatTorus()
                for dt_half in (torch.float16, torch.bfloat16):
                    g_tor = geodesic(
                        torus,
                        torch.tensor([0.0], dtype=dt_half, device=dev),
                        torch.tensor([6.25], dtype=dt_half, device=dev),
                    )
                    pts_1d = g_tor(
                        torch.tensor([0.0, 0.01, 1.0], dtype=dt_half, device=dev)
                    )
                    self.assertTrue(torch.equal(pts_1d, torus.projx(pts_1d)))
                    self.assertEqual(float(pts_1d[1].item()), 0.0)
                    pt_0d = g_tor(torch.tensor(0.01, dtype=dt_half, device=dev))
                    self.assertTrue(torch.equal(pt_0d, torus.projx(pt_0d)))
                    self.assertEqual(float(pt_0d.item()), 0.0)

                # Custom Euclidean subclass must NOT receive an unexpected projx call in geodesic()!
                class _NoProjxEuclidean(Euclidean):
                    def projx(self, x: torch.Tensor) -> torch.Tensor:
                        raise AssertionError("custom projx must not be called")

                pt_custom = geodesic(
                    _NoProjxEuclidean(),
                    torch.tensor([0.0], dtype=torch.float16, device=dev),
                    torch.tensor([2.0], dtype=torch.float16, device=dev),
                )(torch.tensor(0.5, dtype=torch.float16, device=dev))
                torch.testing.assert_close(
                    pt_custom,
                    torch.tensor([1.0], dtype=torch.float16, device=dev),
                    rtol=1e-3,
                    atol=1e-3,
                )
                # Mixed & nested ProductManifold reprojects ONLY FlatTorus/PoincareBall slices!
                from flow_matching.utils.manifolds import ProductManifold

                pm_mix = ProductManifold(
                    (_NoProjxEuclidean(), 1),
                    (ProductManifold((_NoProjxEuclidean(), 1), (torus, 1)), 2),
                )
                g_pm = geodesic(
                    pm_mix,
                    torch.tensor([0.0, 0.0, 0.0], dtype=torch.float16, device=dev),
                    torch.tensor([2.0, 2.0, 6.25], dtype=torch.float16, device=dev),
                )
                pt_pm0 = g_pm(torch.tensor(0.01, dtype=torch.float16, device=dev))
                self.assertEqual(float(pt_pm0[2].item()), 0.0)
                pt_pm1 = g_pm(
                    torch.tensor([0.01, 0.5], dtype=torch.float16, device=dev)
                )
                self.assertEqual(float(pt_pm1[0, 2].item()), 0.0)
                torch.testing.assert_close(
                    pt_pm1[1, :2],
                    torch.tensor([1.0, 1.0], dtype=torch.float16, device=dev),
                    rtol=1e-3,
                    atol=1e-3,
                )
                # Fullgraph torch.compile of half-precision ProductManifold geodesic (no Tensor is_not)!
                for pm_comp in (
                    ProductManifold((euc, 1), (euc, 1)),
                    ProductManifold((euc, 1), (torus, 1)),
                ):
                    try:
                        c_geo = torch.compile(
                            lambda a, b, tt, _m=pm_comp: geodesic(_m, a, b)(tt),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        out_cg = c_geo(
                            torch.zeros(2, dtype=torch.float16, device=dev),
                            torch.full((2,), 2.0, dtype=torch.float16, device=dev),
                            torch.tensor([0.25, 0.5], dtype=torch.float16, device=dev),
                        )
                        torch.testing.assert_close(
                            out_cg,
                            torch.tensor(
                                [[0.5, 0.5], [1.0, 1.0]],
                                dtype=torch.float16,
                                device=dev,
                            ),
                            rtol=1e-3,
                            atol=1e-3,
                        )
                    finally:
                        torch._dynamo.reset()

    def test_sphere_projx_proju_fast_path_extreme_scales_grads_and_zero_syncs(
        self,
    ) -> None:
        """Verify Sphere.projx/proju fast paths preserve extreme scales (2^127, 2^-129), grads, and 0 syncs."""
        sp = Sphere()
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Overflowing norm x = [2^127]*4 (fp32 & bf16) -> [0.5]*4,
                #    subnormal x = [2^-129]*4 & [1e-44]*4 -> [0.5]*4, and
                #    proju([0.5]*4, [2^127]*4) -> [0]*4 with grad = [0.75, -0.25, -0.25, -0.25]!
                for dt in (torch.float32, torch.bfloat16):
                    x_hi = torch.full(
                        (1, 4), 2.0**127, dtype=dt, device=dev, requires_grad=True
                    )
                    p_hi = sp.projx(x_hi)
                    torch.testing.assert_close(
                        p_hi, torch.full((1, 4), 0.5, dtype=dt, device=dev)
                    )
                    (g_hi,) = torch.autograd.grad(p_hi[0, 0], (x_hi,))
                    self.assertTrue(torch.isfinite(g_hi).all())

                    x_u = torch.full((1, 4), 0.5, dtype=dt, device=dev)
                    u_hi = torch.full(
                        (1, 4), 2.0**127, dtype=dt, device=dev, requires_grad=True
                    )
                    pu = sp.proju(x_u, u_hi)
                    torch.testing.assert_close(
                        pu, torch.zeros((1, 4), dtype=dt, device=dev)
                    )
                    (gu,) = torch.autograd.grad(pu[0, 0], (u_hi,))
                    torch.testing.assert_close(
                        gu,
                        torch.tensor(
                            [[0.75, -0.25, -0.25, -0.25]], dtype=dt, device=dev
                        ),
                    )

                for val_lo in (2.0**-129, 1e-44, 1e-25, 1e25):
                    x_lo = torch.full((1, 4), val_lo, dtype=torch.float32, device=dev)
                    torch.testing.assert_close(
                        sp.projx(x_lo),
                        torch.full((1, 4), 0.5, dtype=torch.float32, device=dev),
                        rtol=1e-2,
                        atol=1e-2,
                    )

                # 2. Normal inputs match float64 oracle in forward & backward (CPU fast path + CUDA).
                with torch.random.fork_rng(
                    devices=[torch.cuda.current_device()] if dev == "cuda" else []
                ):
                    if dev == "cuda":
                        torch.cuda.manual_seed(99)
                    else:
                        torch.default_generator.manual_seed(99)
                    xn = torch.randn(32, 64, dtype=torch.float32, device=dev)
                    un = torch.randn(32, 64, dtype=torch.float32, device=dev)
                xn_g = xn.clone().requires_grad_(True)
                un_g = un.clone().requires_grad_(True)
                pn = sp.projx(xn_g)
                pn_ref = sp.projx(xn.double()).float()
                torch.testing.assert_close(pn.detach(), pn_ref, rtol=1e-6, atol=1e-6)
                with torch.no_grad():
                    torch.testing.assert_close(
                        sp.projx(xn), pn_ref, rtol=1e-6, atol=1e-6
                    )
                    torch.testing.assert_close(
                        sp.projx(xn.to(torch.bfloat16)),
                        pn_ref.to(torch.bfloat16),
                        rtol=1e-2,
                        atol=1e-2,
                    )
                (gxn,) = torch.autograd.grad(pn.sum(), (xn_g,))
                xn_d = xn.double().requires_grad_(True)
                (gxn_ref,) = torch.autograd.grad(sp.projx(xn_d).sum(), (xn_d,))
                torch.testing.assert_close(gxn, gxn_ref.float(), rtol=1e-5, atol=1e-5)

                pun = sp.proju(pn.detach(), un_g)
                pun_ref = sp.proju(pn_ref.double(), un.double()).float()
                torch.testing.assert_close(pun.detach(), pun_ref, rtol=1e-5, atol=1e-5)
                (gun,) = torch.autograd.grad(pun.sum(), (un_g,))
                un_d = un.double().requires_grad_(True)
                (gun_ref,) = torch.autograd.grad(
                    sp.proju(pn_ref.double(), un_d).sum(), (un_d,)
                )
                torch.testing.assert_close(gun, gun_ref.float(), rtol=1e-5, atol=1e-5)

                # 3. Cancellation-prone proju (u=[2^25+4, 2^25, 2^25, 2^25], x=[0.5]*4)
                #    must keep both dot and subtraction wide (-> [3, -1, -1, -1], x.out==0),
                #    and subnormal 2^-149 pairs in >16M projx must normalize to [1/sqrt(2)]*2!
                x_canc = torch.full((1, 4), 0.5, dtype=torch.float32, device=dev)
                u_canc = torch.tensor(
                    [[2.0**25 + 4.0, 2.0**25, 2.0**25, 2.0**25]],
                    dtype=torch.float32,
                    device=dev,
                )
                exp_canc = torch.tensor(
                    [[3.0, -1.0, -1.0, -1.0]], dtype=torch.float32, device=dev
                )
                out_canc = sp.proju(x_canc, u_canc)
                self.assertTrue(torch.equal(out_canc, exp_canc))
                self.assertEqual(float((x_canc * out_canc).sum().item()), 0.0)

                # Large tensors (>16M elements, B=3907 x D=4096) and medium tensors (>1M)
                # hit the float32 scaled / in-place paths with 0 CUDA host syncs and exact
                # extreme-row handling ([2^127]*4, [2^-149]*2, and cancellation row!).
                x_big = torch.zeros((3907, 4096), dtype=torch.float32, device=dev)
                x_big[:, 0] = 1.0
                x_big[0, :2] = 2.0**-149
                x_big[1, :4] = 2.0**127
                u_big = torch.zeros((300, 4096), dtype=torch.float32, device=dev)
                u_big[0, :4] = u_canc[0]
                u_big[1, :4] = 2.0**127
                x_big_u = torch.zeros((300, 4096), dtype=torch.float32, device=dev)
                x_big_u[:, :4] = 0.5
                prev_sync_mode = (
                    torch.cuda.get_sync_debug_mode() if dev == "cuda" else None
                )
                if dev == "cuda":
                    torch.cuda.set_sync_debug_mode("error")
                try:
                    with torch.no_grad():
                        p_big = sp.projx(x_big)
                        pu_big = sp.proju(x_big_u, u_big)
                        # Broadcasted (1, D) vs (B, D) large proju must never fail in-place!
                        pu_bcast = sp.proju(x_big_u[:1], u_big)
                finally:
                    if prev_sync_mode is not None:
                        torch.cuda.set_sync_debug_mode(prev_sync_mode)
                torch.testing.assert_close(
                    p_big[0, :2],
                    torch.full((2,), 0.5**0.5, dtype=torch.float32, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    p_big[1, :4],
                    torch.full((4,), 0.5, dtype=torch.float32, device=dev),
                )
                self.assertTrue(torch.equal(pu_big[0, :4], exp_canc[0]))
                torch.testing.assert_close(
                    pu_big[1, :4],
                    torch.zeros((4,), dtype=torch.float32, device=dev),
                )
                self.assertTrue(torch.equal(pu_bcast[0, :4], exp_canc[0]))

                # 4. Nonuniform tail rows (both contiguous and transposed at D=2048 inside
                #    the CPU D>=32 fast-path band, plus wide D=65536) must keep wide float64
                #    norm accumulation so tail terms (2^-12)^2 are never dropped on any Torch build.
                for x_tail in (
                    torch.full((2, 2048), 2.0**-12, dtype=torch.float32, device=dev),
                    torch.full(
                        (2048, 2), 2.0**-12, dtype=torch.float32, device=dev
                    ).t(),
                ):
                    x_tail[:, 0] = 1.0
                    p_tail = sp.projx(x_tail)
                    exp_p0 = 1.0 / ((1.0 + 2047.0 * (2.0**-24)) ** 0.5)
                    torch.testing.assert_close(
                        p_tail[0, 0],
                        torch.tensor(exp_p0, dtype=torch.float32, device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        p_tail[0].double().norm(),
                        torch.tensor(1.0, dtype=torch.float64, device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    self.assertLess(
                        float(sp.proju(p_tail, p_tail)[0].double().norm().item()),
                        1e-6,
                    )

                x_wide = torch.full(
                    (1, 65536), 2.0**-12, dtype=torch.float32, device=dev
                )
                x_wide[:, :16] = 1.0
                y_wide = sp.projx(x_wide)
                exp_wide_norm = (16.0 + (65536 - 16) * (2.0**-24)) ** 0.5
                torch.testing.assert_close(
                    y_wide[0, 0],
                    torch.tensor(1.0 / exp_wide_norm, dtype=torch.float32, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    y_wide.double().norm(),
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # 5. Mid-width D=64 (inside 32<=D<=2048 CPU fast-path band) mixed extreme
                #    rows must fall back cleanly to float64, and make_fx at D=64 must trace
                #    cleanly without GuardOnDataDependentSymNode from CPU .item() checks.
                x_mid_mix = torch.zeros((4, 64), dtype=torch.float32, device=dev)
                x_mid_mix[0, 0] = 3.0
                x_mid_mix[0, 1] = 4.0
                x_mid_mix[1, :4] = 2.0**127
                x_mid_mix[2, :4] = 2.0**-129
                x_mid_mix[3, 0] = float("nan")
                p_mid_mix = sp.projx(x_mid_mix)
                torch.testing.assert_close(
                    p_mid_mix[0, :2],
                    torch.tensor([0.6, 0.8], dtype=torch.float32, device=dev),
                )
                torch.testing.assert_close(
                    p_mid_mix[1, :4],
                    torch.full((4,), 0.5, dtype=torch.float32, device=dev),
                )
                torch.testing.assert_close(
                    p_mid_mix[2, :4],
                    torch.full((4,), 0.5, dtype=torch.float32, device=dev),
                )
                self.assertTrue(torch.isnan(p_mid_mix[3]).all())

                # Radial 1e38 upstream gradient on unit D=64 rows must stay exact zero
                # (requires_grad=True stays on float64 division on CPU and CUDA).
                x_rad = torch.full(
                    (2, 64), 0.125, dtype=torch.float32, device=dev, requires_grad=True
                )
                (g_rad,) = torch.autograd.grad(
                    sp.projx(x_rad), (x_rad,), grad_outputs=torch.full_like(x_rad, 1e38)
                )
                self.assertTrue(torch.equal(g_rad, torch.zeros_like(x_rad)))

                if dev == "cpu":
                    from torch.fx.experimental.proxy_tensor import make_fx

                    x_fx = torch.full((1, 64), 0.125, dtype=torch.float32)
                    for mode in ("fake", "symbolic"):
                        gm_x = make_fx(lambda a: sp.projx(a), tracing_mode=mode)(x_fx)
                        gm_u = make_fx(lambda a, b: sp.proju(a, b), tracing_mode=mode)(
                            x_fx, x_fx
                        )
                        torch.testing.assert_close(gm_x(x_fx), x_fx)
                        torch.testing.assert_close(
                            gm_u(x_fx, x_fx), torch.zeros_like(x_fx)
                        )

                # 6. CUDA peak HBM regression check (4096x1024 float32, no_grad):
                #    fused out= avoids the extra float64 quotient/difference buffer
                #    (projx <= 2.3x single_buf vs 3.0x; proju <= 3.3x vs 4.0x).
                if dev == "cuda":
                    x_mem = torch.ones((4096, 1024), dtype=torch.float32, device=dev)
                    u_mem = torch.ones((4096, 1024), dtype=torch.float32, device=dev)
                    single_bytes = x_mem.numel() * x_mem.element_size()
                    with torch.no_grad():
                        _ = sp.projx(x_mem)
                        _ = sp.proju(x_mem, u_mem)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats(dev)
                        b0 = torch.cuda.memory_allocated(dev)
                        _ = sp.projx(x_mem)
                        torch.cuda.synchronize()
                        peak_projx = torch.cuda.max_memory_allocated(dev) - b0

                        torch.cuda.reset_peak_memory_stats(dev)
                        b1 = torch.cuda.memory_allocated(dev)
                        _ = sp.proju(x_mem, u_mem)
                        torch.cuda.synchronize()
                        peak_proju = torch.cuda.max_memory_allocated(dev) - b1
                    self.assertLess(peak_projx, int(2.3 * single_bytes))
                    self.assertLess(peak_proju, int(3.3 * single_bytes))

    def test_sphere_projx_float32_correctly_rounded_and_dynamic_compile_no_recompiles(
        self,
    ) -> None:
        """float32 Sphere.projx is correctly rounded (<=0.5 ULP) on every path, and dynamic compile builds 1 graph across 1M."""
        sp = Sphere()
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            for B, D in (
                (4096, 3),
                (2048, 31),
                (2048, 32),
                (512, 64),
                (16, 2048),
                (262_144, 64),
            ):
                with self.subTest(device=dev, B=B, D=D):
                    with torch.random.fork_rng(
                        devices=[torch.cuda.current_device()] if dev == "cuda" else []
                    ):
                        if dev == "cuda":
                            torch.cuda.manual_seed(7)
                        else:
                            torch.default_generator.manual_seed(7)
                        x = torch.randn(B, D, device=dev) * 3.0
                    with torch.no_grad():
                        out = sp.projx(x)
                    x64 = x.double()
                    exact = x64 / torch.linalg.vector_norm(x64, dim=-1, keepdim=True)
                    self.assertTrue(torch.equal(out, exact.to(torch.float32)))

            # Dynamic-shape torch.compile must not guard on the 1M numel threshold!
            with self.subTest(device=dev, case="dynamic_compile_single_graph"):
                counts = [0]

                def _counting_backend(gm: torch.fx.GraphModule, _ex: object) -> object:
                    counts[0] += 1
                    return gm.forward

                try:
                    c_projx = torch.compile(
                        lambda a: sp.projx(a),
                        fullgraph=True,
                        dynamic=True,
                        backend=_counting_backend,
                    )
                    for b_sz in (1024, 4096, 30_000):
                        _ = c_projx(torch.ones((b_sz, 64), device=dev))
                    self.assertEqual(counts[0], 1)

                    counts[0] = 0
                    c_proju = torch.compile(
                        lambda a, b: sp.proju(a, b),
                        fullgraph=True,
                        dynamic=True,
                        backend=_counting_backend,
                    )
                    for b_sz in (1024, 4096, 400_000):
                        a_t = torch.ones((b_sz, 3), device=dev)
                        _ = c_proju(a_t, a_t)
                    self.assertEqual(counts[0], 1)
                finally:
                    torch._dynamo.reset()

    def test_sphere_projx_int_complex_logmap_empty_gv_precision_overrides_and_nonfinite_isolation(
        self,
    ) -> None:
        """Verify Sphere projx int/complex, logmap broadcast empty dim, half-endpoint gv accuracy, 2nd-order AD, overrides, and sibling grad isolation."""
        sp = Sphere()
        # 1. projx promotes integers (incl. D=0) and rejects complex tensors
        torch.testing.assert_close(
            sp.projx(torch.tensor([[3, 4]], dtype=torch.int64)),
            torch.tensor([[0.6, 0.8]]),
            rtol=1e-6,
            atol=1e-6,
        )
        self.assertEqual(
            sp.projx(torch.empty((2, 0), dtype=torch.int64)).dtype,
            torch.get_default_dtype(),
        )
        with self.assertRaises(TypeError):
            sp.projx(torch.tensor([[1.0 + 1.0j, 0.0j]]))

        # 2. logmap handles broadcastable empty event dimension (x.shape[-1]==1, y.shape[-1]==0)
        lm_e = sp.logmap(torch.ones((2, 1)), torch.empty((2, 0)))
        self.assertEqual(tuple(lm_e.shape), (2, 0))

        # 3. Half-precision endpoints with fp32 coefficients keep fp32 geodesic accuracy (no bf16/fp16 logmap rounding)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            p0_raw = sp.projx(torch.randn(16, 8, dtype=torch.float64))
            p1_raw = sp.projx(torch.randn(16, 8, dtype=torch.float64))
        a32 = torch.full((16, 1), 0.37, dtype=torch.float32)
        da32 = torch.ones((16, 1), dtype=torch.float32)
        for half_dt in (torch.float16, torch.bfloat16):
            p0_h = p0_raw.to(dtype=half_dt)
            p1_h = p1_raw.to(dtype=half_dt)
            xt_ref, dxt_ref = sp.geodesic_and_velocity(
                p0_h.double(), p1_h.double(), a32.double(), da32.double()
            )
            xt_got, dxt_got = sp.geodesic_and_velocity(p0_h, p1_h, a32, da32)
            self.assertEqual(xt_got.dtype, torch.float32)
            self.assertEqual(dxt_got.dtype, torch.float32)
            torch.testing.assert_close(xt_got, xt_ref.float(), rtol=0.0, atol=1e-5)
            torch.testing.assert_close(dxt_got, dxt_ref.float(), rtol=0.0, atol=1e-5)

        # 4. Regression check for fp32 2nd-order geodesic derivative near theta=2e-4
        x0_s = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        x1_s = torch.tensor(
            [[math.cos(2e-4), math.sin(2e-4), 0.0]], dtype=torch.float32
        )
        a_s = torch.tensor([[0.8]], dtype=torch.float32, requires_grad=True)
        xt_s, _ = sp.geodesic_and_velocity(x0_s, x1_s, a_s, torch.ones(1, 1))
        (g1_s,) = torch.autograd.grad(xt_s[0, 1], (a_s,), create_graph=True)
        (g2_s,) = torch.autograd.grad(g1_s, (a_s,))
        expected_g2 = -((2e-4) ** 2) * math.sin(0.8 * 2e-4)
        torch.testing.assert_close(g2_s.item(), expected_g2, rtol=1e-3, atol=1e-15)

        # 5. Instance expmap/logmap overrides respected in geodesic_and_velocity (+ delattr restores fast path)
        sp_ov = Sphere()
        sp_ov.expmap = lambda x, u: Sphere.expmap(sp_ov, x, 2.0 * u)  # type: ignore[method-assign]
        p0_o = torch.tensor([[1.0, 0.0, 0.0]])
        p1_o = torch.tensor([[0.0, 1.0, 0.0]])
        xt_ov, _ = sp_ov.geodesic_and_velocity(
            p0_o, p1_o, torch.tensor([[0.25]]), torch.tensor([[1.0]])
        )
        torch.testing.assert_close(
            xt_ov,
            sp_ov.expmap(p0_o, 0.25 * sp_ov.logmap(p0_o, p1_o)),
            rtol=1e-6,
            atol=1e-6,
        )
        del sp_ov.expmap
        sp_ov.logmap = lambda x, y: 0.5 * Sphere.logmap(sp_ov, x, y)  # type: ignore[method-assign]
        xt_ov2, _ = sp_ov.geodesic_and_velocity(
            p0_o, p1_o, torch.tensor([[0.5]]), torch.tensor([[1.0]])
        )
        torch.testing.assert_close(
            xt_ov2,
            sp_ov.expmap(p0_o, 0.5 * sp_ov.logmap(p0_o, p1_o)),
            rtol=1e-6,
            atol=1e-6,
        )
        del sp_ov.logmap
        self.assertFalse(sp_ov._has_instance_expmap)
        self.assertFalse(sp_ov._has_instance_logmap)

        # 6. Integer alpha_t/d_alpha_t do not leak default_dtype into geodesic_and_velocity output
        orig_def = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            xt_i, dxt_i = sp.geodesic_and_velocity(
                p0_o, p1_o, torch.tensor([[1]]), torch.tensor([[1]])
            )
            self.assertEqual(xt_i.dtype, torch.float32)
            self.assertEqual(dxt_i.dtype, torch.float32)
            xt_ii, _ = sp.geodesic_and_velocity(
                torch.tensor([[1, 0, 0]]),
                torch.tensor([[0, 1, 0]]),
                torch.tensor([[1]]),
                torch.tensor([[1]]),
            )
            self.assertEqual(xt_ii.dtype, torch.float64)
        finally:
            torch.set_default_dtype(orig_def)

        # 7. Non-finite x in expmap/proju and non-finite/overflowing alpha_t in geodesic_and_velocity isolate sibling grads
        with self.assertRaises(TypeError):
            sp.geodesic_and_velocity(
                torch.tensor([[1.0 + 0.0j, 0.0, 0.0]]),
                torch.tensor([[0.0, 1.0 + 0.0j, 0.0]]),
                torch.tensor([[0.5]]),
                torch.tensor([[1.0]]),
            )
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devs:
            for dt_nf in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                x_nf = torch.tensor(
                    [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]],
                    dtype=dt_nf,
                    device=dev,
                    requires_grad=True,
                )
                u_sh = torch.tensor(
                    [[0.0, 0.5, 0.0]], dtype=dt_nf, device=dev, requires_grad=True
                )
                gu_exp = torch.autograd.grad(sp.expmap(x_nf, u_sh)[1].sum(), (u_sh,))[0]
                gu_prj = torch.autograd.grad(sp.proju(x_nf, u_sh)[1].sum(), (u_sh,))[0]
                self.assertTrue(torch.isfinite(gu_exp).all())
                self.assertTrue(torch.isfinite(gu_prj).all())
                # Exact no_grad == grad == compile == vmap parity on non-finite proju rows
                for xv, uv in (
                    ([[float("inf"), 0.0, 0.0]], [[1.0, 0.5, 0.0]]),
                    ([[0.6, 0.8, 0.0]], [[0.0, float("inf"), 0.0]]),
                    (
                        [[float("inf"), float("inf"), float("inf")]],
                        [[1.0, 1.0, 1.0]],
                    ),
                ):
                    xp = torch.tensor(xv, dtype=dt_nf, device=dev)
                    up = torch.tensor(uv, dtype=dt_nf, device=dev)
                    with torch.no_grad():
                        out_ng = sp.proju(xp, up)
                    out_g = sp.proju(xp.clone().requires_grad_(True), up).detach()
                    out_v = torch.func.vmap(sp.proju)(xp, up)
                    self.assertTrue(torch.isnan(out_ng).all())
                    self.assertTrue(torch.isnan(out_g).all())
                    self.assertTrue(torch.isnan(out_v).all())
                try:
                    xp0 = torch.tensor(
                        [[float("inf"), 0.0, 0.0]], dtype=dt_nf, device=dev
                    )
                    up0 = torch.tensor([[1.0, 0.5, 0.0]], dtype=dt_nf, device=dev)
                    out_c = torch.compile(
                        lambda a, b: sp.proju(a, b),
                        fullgraph=True,
                        backend="aot_eager",
                    )(xp0, up0)
                    self.assertTrue(torch.isnan(out_c).all())
                finally:
                    torch._dynamo.reset()

        x0_sh = torch.tensor([[1.0, 0.0, 0.0]], requires_grad=True)
        x1_nf = torch.tensor([[0.0, 1.0, 0.0], [float("nan"), 0.0, 0.0]])
        gx0_nf = torch.autograd.grad(
            sp.geodesic_and_velocity(
                x0_sh, x1_nf, torch.full((2, 1), 0.5), torch.ones(2, 1)
            )[0][0].sum(),
            (x0_sh,),
        )[0]
        self.assertTrue(torch.isfinite(gx0_nf).all())

        x1_ok = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
        gx0_ov = torch.autograd.grad(
            sp.geodesic_and_velocity(
                x0_sh, x1_ok, torch.tensor([[2e19], [0.5]]), torch.ones(2, 1)
            )[0][1].sum(),
            (x0_sh,),
        )[0]
        self.assertTrue(torch.isfinite(gx0_ov).all())

    def test_sphere_override_closed_form_compile_and_nonfinite_row_values(self) -> None:
        """Instance logmap overrides keep the compilable closed form; bad rows return NaN in every mode."""
        sp = Sphere()
        try:
            out_int = sp.projx(torch.tensor([[3, 4]], dtype=torch.int64))
        except TypeError as exc:
            self.fail(f"Sphere.projx rejected integer points: {exc}")
        torch.testing.assert_close(
            out_int, torch.tensor([[0.6, 0.8]]), rtol=0.0, atol=1e-7
        )

        # Integer endpoints with half-precision coefficients return float32 (matching Euclidean/FlatTorus/main).
        for half_dt in (torch.float16, torch.bfloat16):
            xt_ih, dxt_ih = sp.geodesic_and_velocity(
                torch.tensor([[1, 0, 0]]),
                torch.tensor([[0, 1, 0]]),
                torch.tensor([[0.5]], dtype=half_dt),
                torch.ones(1, 1, dtype=half_dt),
            )
            self.assertEqual(xt_ih.dtype, torch.float32)
            self.assertEqual(dxt_ih.dtype, torch.float32)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(276)
            x0 = F.normalize(torch.randn(6, 3), dim=-1)
            x1 = F.normalize(torch.randn(6, 3), dim=-1)
            t = torch.rand(6)

        # 1. An instance logmap override is used by the closed form (exact against
        #    jvp of expmap(x0, alpha * log)), and the path compiles with fullgraph=True
        #    on every supported PyTorch version (no vmap/jvp fallback).
        sp_log = Sphere()
        sp_log.logmap = lambda x, y: 0.5 * Sphere.logmap(sp_log, x, y)  # type: ignore[method-assign]
        u = sp_log.logmap(x0, x1)
        a = t.unsqueeze(-1)
        ref = torch.func.jvp(
            lambda aa: Sphere.expmap(sp_log, x0, aa * u), (a,), (torch.ones_like(a),)
        )
        ref_xt, ref_dxt = ref[0], ref[1]
        path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=sp_log)
        eager = path.sample(x_0=x0, x_1=x1, t=t)
        torch.testing.assert_close(eager.x_t, ref_xt, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(eager.dx_t, ref_dxt, rtol=0.0, atol=1e-6)
        try:
            compiled = torch.compile(
                lambda a0, a1, tt: path.sample(x_0=a0, x_1=a1, t=tt).x_t,
                backend="aot_eager",
                fullgraph=True,
            )
            try:
                xt_c = compiled(x0, x1, t)
            except Exception as exc:
                self.fail(
                    f"compiled sample with an instance logmap override failed: {exc}"
                )
            torch.testing.assert_close(xt_c, eager.x_t, rtol=0.0, atol=1e-6)
        finally:
            torch._dynamo.reset()

        # 2. del removes the tracking key, so ProductManifold batches the factor again.
        sp_exp = Sphere()
        sp_exp.expmap = lambda x, u: Sphere.expmap(sp_exp, x, u)  # type: ignore[method-assign]
        del sp_exp.expmap
        self.assertNotIn("_has_instance_expmap", sp_exp.__dict__)

        # 3. expmap returns the same NaN rows with and without autograd.
        x_nf = torch.tensor([[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0]])
        u_nf = torch.tensor([[0.0, 0.5, 0.0], [0.0, 0.5, 0.0]])
        with torch.no_grad():
            out_ng = sp.expmap(x_nf, u_nf)
        out_g = sp.expmap(x_nf.clone().requires_grad_(True), u_nf).detach()
        self.assertTrue(bool(torch.isnan(out_ng[0]).all()))
        self.assertTrue(torch.equal(torch.isnan(out_ng), torch.isnan(out_g)))
        torch.testing.assert_close(out_ng[1], out_g[1], rtol=0.0, atol=1e-7)

        # 4. geodesic_and_velocity returns NaN on bad rows and finite values elsewhere.
        e1 = torch.tensor([[1.0, 0.0, 0.0]])
        x1_rows = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [float("nan"), 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        a_rows = torch.tensor([[0.5], [0.5], [2e19], [0.5]])
        da_rows = torch.tensor([[1.0], [1.0], [1.0], [float("inf")]])
        xt_r, dxt_r = sp.geodesic_and_velocity(e1, x1_rows, a_rows, da_rows)
        self.assertTrue(
            bool(torch.isfinite(xt_r[0]).all() and torch.isfinite(dxt_r[0]).all())
        )
        self.assertTrue(
            bool(torch.isnan(xt_r[1:3]).all() and torch.isnan(dxt_r[1:]).all())
        )
        self.assertTrue(bool(torch.isfinite(xt_r[3]).all()))

    def test_euclidean_cpu_fast_path_op_count_parity_and_transforms(self) -> None:
        from flow_matching.utils.manifolds.manifold import (
            _euclidean_half_disp,
            _euclidean_interp,
            _euclidean_vel,
        )
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.utils._python_dispatch import TorchDispatchMode

        views = {
            "view",
            "_unsafe_view",
            "expand",
            "unsqueeze",
            "squeeze",
            "detach",
            "alias",
            "permute",
            "transpose",
            "t",
            "slice",
            "select",
            "as_strided",
            "lift_fresh",
        }

        class _CountFullSize(TorchDispatchMode):
            def __init__(self, numel: int) -> None:
                super().__init__()
                self.numel = numel
                self.ops = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                out = func(*args, **(kwargs or {}))
                if (
                    func.overloadpacket.__name__ not in views
                    and isinstance(out, torch.Tensor)
                    and out.numel() >= self.numel
                ):
                    self.ops += 1
                return out

        euc = Euclidean()
        path = GeodesicProbPath(CondOTScheduler(), euc)
        gen = torch.Generator().manual_seed(2660)
        x0 = torch.randn(256, 64, generator=gen)
        x1 = torch.randn(256, 64, generator=gen)
        t = torch.rand(256, generator=gen)
        with torch.no_grad():
            with _CountFullSize(256 * 64) as c_sample:
                smp = path.sample(x_0=x0, x_1=x1, t=t)
            # Direct CPU u = x1 - x0 path runs 5 full-size ops (down from 9).
            self.assertLessEqual(c_sample.ops, 5)
            with _CountFullSize(256 * 64) as c_geo:
                g_out = geodesic(euc, x0, x1)(torch.tensor(0.3))
            # Direct 0-D CPU geodesic runs 3 full-size ops (matching 1.0.10).
            self.assertLessEqual(c_geo.ops, 3)

            # Bitwise equality with the half-displacement fallback on normal spans.
            a = t.view(-1, 1)
            da = torch.ones_like(a)
            hu = _euclidean_half_disp(x0, x1)
            self.assertTrue(torch.equal(smp.x_t, _euclidean_interp(x0, x1, a, hu)))
            self.assertTrue(torch.equal(smp.dx_t, _euclidean_vel(x0, x1, da, hu)))
            self.assertTrue(
                torch.equal(g_out, _euclidean_interp(x0, x1, torch.tensor(0.3), hu))
            )

        # Transforms (vmap, jvp, make_fx fake/symbolic, torch.compile fullgraph) stay safe.
        x0_s = x0[:4]
        x1_s = x1[:4]
        t_s = t[:4]
        vm_x, vm_dx = torch.vmap(
            lambda p0, p1, ti: euc.geodesic_and_velocity(
                p0, p1, ti, torch.ones_like(ti)
            )
        )(x0_s, x1_s, t_s)
        ref_x, ref_dx = euc.geodesic_and_velocity(
            x0_s, x1_s, t_s.view(-1, 1), torch.ones(4, 1)
        )
        torch.testing.assert_close(vm_x, ref_x, rtol=0.0, atol=0.0)
        torch.testing.assert_close(vm_dx, ref_dx, rtol=0.0, atol=0.0)

        jvp_out = torch.func.jvp(
            lambda p0, p1: euc.geodesic_and_velocity(
                p0, p1, t_s.view(-1, 1), torch.ones(4, 1)
            )[0],
            (x0_s, x1_s),
            (torch.ones_like(x0_s), torch.zeros_like(x1_s)),
        )
        prim, tang = jvp_out[0], jvp_out[1]
        torch.testing.assert_close(prim, ref_x, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            tang, (1.0 - t_s.view(-1, 1)).expand_as(x0_s), rtol=1e-6, atol=1e-6
        )

        for mode in ("real", "fake", "symbolic"):
            gm_gv = make_fx(
                lambda p0, p1, ti: euc.geodesic_and_velocity(
                    p0, p1, ti, torch.ones_like(ti)
                )[0],
                tracing_mode=mode,
            )(x0_s, x1_s, t_s.view(-1, 1))
            torch.testing.assert_close(
                gm_gv(x0_s, x1_s, t_s.view(-1, 1)), ref_x, rtol=0.0, atol=0.0
            )
            gm_geo = make_fx(
                lambda p0, p1, a0: geodesic(euc, p0, p1)(a0),
                tracing_mode=mode,
            )(x0_s, x1_s, torch.tensor(0.25))
            torch.testing.assert_close(
                gm_geo(x0_s, x1_s, torch.tensor(0.25)),
                geodesic(euc, x0_s, x1_s)(torch.tensor(0.25)),
                rtol=0.0,
                atol=0.0,
            )
            gm_smp = make_fx(
                lambda p0, p1, ti: path.sample(x_0=p0, x_1=p1, t=ti).x_t,
                tracing_mode=mode,
            )(x0_s, x1_s, t_s)
            torch.testing.assert_close(
                gm_smp(x0_s, x1_s, t_s), ref_x, rtol=0.0, atol=0.0
            )

        # make_fx(pre_dispatch=True): on PyTorch 2.1-2.4 its proxy mode is not on the
        # regular mode stack, so the eager-only data branch must stay out of the graph.
        x0_n = torch.tensor([[0.25, 0.0, 1.0], [0.5, 1.0, 2.0]])
        x1_n = torch.tensor([[0.75, 0.0, 1.0], [1.5, 1.0, 0.0]])
        # Row 0: x_1 - x_0 overflows float32 (exact midpoint 0). Row 1: x_t must equal
        # x_1 exactly at alpha = 1.
        x0_r = torch.tensor([[-3e38, 0.0, 1.0], [1.0, 0.0, 1.0]])
        x1_r = torch.tensor([[3e38, 0.0, 1.0], [1e-8, 0.0, 1.0]])
        t_r = torch.tensor([0.5, 1.0])
        pd_modes: Tuple[Literal["real", "fake", "symbolic"], ...] = (
            "real",
            "fake",
            "symbolic",
        )
        for pd_mode in pd_modes:
            with torch.no_grad():
                gm_gv_pd = make_fx(
                    lambda p0, p1, ti: euc.geodesic_and_velocity(
                        p0, p1, ti.view(-1, 1), torch.ones(2, 1)
                    )[0],
                    tracing_mode=pd_mode,
                    pre_dispatch=True,
                )(x0_n, x1_n, torch.tensor([0.3, 0.7]))
                gm_smp_pd = make_fx(
                    lambda p0, p1, ti: path.sample(x_0=p0, x_1=p1, t=ti).x_t,
                    tracing_mode=pd_mode,
                    pre_dispatch=True,
                )(x0_n, x1_n, torch.tensor([0.3, 0.7]))
            torch.testing.assert_close(
                gm_gv_pd(x0_r, x1_r, t_r),
                euc.geodesic_and_velocity(
                    x0_r, x1_r, t_r.view(-1, 1), torch.ones(2, 1)
                )[0],
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                gm_smp_pd(x0_r, x1_r, t_r),
                path.sample(x_0=x0_r, x_1=x1_r, t=t_r).x_t,
                rtol=0.0,
                atol=0.0,
            )
            # 0-D time: the eager-only branch reads the value with .item().
            with torch.no_grad():
                gm_geo_pd = make_fx(
                    lambda p0, p1, a0: geodesic(euc, p0, p1)(a0),
                    tracing_mode=pd_mode,
                    pre_dispatch=True,
                )(x0_n[:1], x1_n[:1], torch.tensor(0.3))
            for row, a_val in ((0, 0.5), (1, 1.0)):
                p0, p1 = x0_r[row : row + 1], x1_r[row : row + 1]
                torch.testing.assert_close(
                    gm_geo_pd(p0, p1, torch.tensor(a_val)),
                    geodesic(euc, p0, p1)(torch.tensor(a_val)),
                    rtol=0.0,
                    atol=0.0,
                )

        try:
            torch._dynamo.reset()
            comp_gv = torch.compile(
                lambda p0, p1, ti: euc.geodesic_and_velocity(
                    p0, p1, ti, torch.ones_like(ti)
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            cx, cdx = comp_gv(x0_s, x1_s, t_s.view(-1, 1))
            torch.testing.assert_close(cx, ref_x, rtol=0.0, atol=0.0)
            torch.testing.assert_close(cdx, ref_dx, rtol=0.0, atol=0.0)
        finally:
            torch._dynamo.reset()

    def test_euclidean_cpu_fast_path_guards_endpoints_and_coefficient_grads(
        self,
    ) -> None:
        from flow_matching.utils.manifolds.manifold import (
            _euclidean_half_disp,
            _euclidean_interp,
            _euclidean_vel,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode

        euc = Euclidean()
        gen = torch.Generator().manual_seed(2911)
        x0 = torch.randn(6, 5, generator=gen)
        x1 = torch.randn(6, 5, generator=gen)
        hu = _euclidean_half_disp(x0, x1)

        # 1. Exact endpoints and bitwise half-displacement parity on both sides
        #    of (and exactly at) 0.5 for 0-D, (B, 1), 1-D geodesic times, and
        #    float64 coefficients with float32 points.
        for a_val in (0.0, 0.3, 0.5, 0.75, 0.9, 1.0):
            for c_dtype in (torch.float32, torch.float64):
                a = torch.tensor(a_val, dtype=c_dtype)
                d = torch.tensor(0.25, dtype=c_dtype)
                x_t, dx_t = euc.geodesic_and_velocity(x0, x1, a, d)
                self.assertTrue(torch.equal(x_t, _euclidean_interp(x0, x1, a, hu)))
                self.assertTrue(torch.equal(dx_t, _euclidean_vel(x0, x1, d, hu)))
                if c_dtype == torch.float32:
                    self.assertTrue(torch.equal(geodesic(euc, x0, x1)(a), x_t))
        one, zero = torch.tensor(1.0), torch.tensor(0.0)
        self.assertTrue(torch.equal(euc.geodesic_and_velocity(x0, x1, one, one)[0], x1))
        self.assertTrue(
            torch.equal(euc.geodesic_and_velocity(x0, x1, zero, one)[0], x0)
        )
        a_col = torch.tensor([[0.0], [0.25], [0.5], [0.5000001], [0.75], [1.0]])
        x_t, _ = euc.geodesic_and_velocity(x0, x1, a_col, torch.ones_like(a_col))
        self.assertTrue(torch.equal(x_t, _euclidean_interp(x0, x1, a_col, hu)))
        ts = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertTrue(
            torch.equal(
                geodesic(euc, x0, x1)(ts),
                _euclidean_interp(
                    x0.unsqueeze(-2),
                    x1.unsqueeze(-2),
                    ts.unsqueeze(-1),
                    hu.unsqueeze(-2),
                ),
            )
        )

        # 2. The direct path is skipped whenever one argument is transformed
        #    (vmap over only the coefficient, only x_0, or only t), under
        #    FakeTensorMode with real inputs, and under torch.jit.trace.
        alphas = torch.tensor([0.3, 0.8])
        a_r, d_r = torch.tensor(0.8), torch.tensor(1.0)
        big = 0.9 * torch.finfo(torch.float32).max
        xb0, xb1 = torch.full((2, 3), -big), torch.full((2, 3), big)
        try:
            vm_x, _ = torch.vmap(
                lambda a: euc.geodesic_and_velocity(x0, x1, a, torch.ones_like(a))
            )(alphas)
            vm_x0, _ = torch.vmap(
                lambda p0: euc.geodesic_and_velocity(p0, x1[0], alphas[1], one)
            )(x0)
            vm_t = torch.vmap(lambda ti: geodesic(euc, x0, x1)(ti))(alphas)
            with FakeTensorMode(allow_non_fake_inputs=True):
                f_x, f_dx = euc.geodesic_and_velocity(x0, x1, a_r, d_r)
                f_g = geodesic(euc, x0, x1)(a_r)
        except Exception as exc:
            self.fail(f"data-dependent read on a traced call: {exc!r}"[:300])
        for i in range(2):
            ref_i = euc.geodesic_and_velocity(x0, x1, alphas[i], one)[0]
            self.assertTrue(torch.equal(vm_x[i], ref_i))
            self.assertTrue(torch.equal(vm_t[i], ref_i))
        self.assertTrue(
            torch.equal(vm_x0, euc.geodesic_and_velocity(x0, x1[0], alphas[1], one)[0])
        )
        self.assertEqual((f_x.shape, f_dx.shape, f_g.shape), (x0.shape,) * 3)
        jit_trace = getattr(torch.jit, "trace", None)
        if jit_trace is not None:
            traced = jit_trace(
                lambda p0, p1, a: euc.geodesic_and_velocity(p0, p1, a, a)[0],
                (x0, x1, torch.tensor(0.3)),
                check_trace=False,
            )
            self.assertTrue(torch.equal(traced(x0, x1, one), x1))
            self.assertTrue(torch.equal(traced(xb0, xb1, torch.tensor(0.5)), xb0 * 0))

        # 3. Integer endpoints beyond 2**53 use the exact deferred displacement:
        #    3 + 0.25 * (2**53 + 1 - 3) = 2**51 + 2.5 exactly (x_1 rounds to 2**53).
        g_int = geodesic(euc, torch.tensor([3]), torch.tensor([2**53 + 1]))(
            torch.tensor(0.25, dtype=torch.float64)
        )
        self.assertEqual(g_int.dtype, torch.float64)
        self.assertEqual(g_int.item(), 2.0**51 + 2.5)

        # 4. Coefficient VJPs keep the halved form: finite where a partial
        #    product |grad * (x_1 - x_0)| exceeds finfo.max but the sum fits.
        xl0 = torch.tensor([[-1.5e38, 1.5e38, -1.5e38]])
        xl1 = -xl0
        cot = torch.tensor([[2.0, 2.0, -1.0]])
        exact = sum(
            c * (q - p)
            for c, p, q in zip((2.0, 2.0, -1.0), xl0[0].tolist(), xl1[0].tolist())
        )
        for c_shape in ((), (1, 1)):
            for a_grad in (True, False):
                a = torch.full(c_shape, 0.25, requires_grad=a_grad)
                d = torch.full(c_shape, 0.25, requires_grad=True)
                x_t, dx_t = euc.geodesic_and_velocity(xl0, xl1, a, d)
                if a_grad:
                    grads = torch.autograd.grad((x_t, dx_t), (a, d), (cot, cot))
                else:
                    grads = torch.autograd.grad(dx_t, d, cot)
                for g in grads:
                    torch.testing.assert_close(
                        g.double().reshape(()),
                        torch.tensor(exact, dtype=torch.float64),
                        rtol=1e-6,
                        atol=0.0,
                    )
            t_g = torch.full(c_shape, 0.25, requires_grad=True)
            (g_t,) = torch.autograd.grad(
                geodesic(euc, xl0, xl1)(t_g.reshape(())), t_g, cot
            )
            torch.testing.assert_close(
                g_t.double().reshape(()),
                torch.tensor(exact, dtype=torch.float64),
                rtol=1e-6,
                atol=0.0,
            )


if __name__ == "__main__":
    unittest.main()
