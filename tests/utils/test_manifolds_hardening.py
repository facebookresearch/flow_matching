# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)
from torch.fx.experimental.proxy_tensor import make_fx


class TestManifoldsHardening(unittest.TestCase):
    """Regression tests for PoincareBall, SO3, ProductManifold, and FlatTorus."""

    def test_poincare_symbolic_make_fx_and_integer_geodesic_coefficients(self) -> None:
        """Verify PoincareBall make_fx(symbolic) does not specialize D and integer coefficients keep endpoint dtype."""
        for c_val in (1.0, 2.0):
            mp = PoincareBall(c=c_val)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0)
                x3 = torch.randn(2, 3) * 0.05
                y3 = torch.randn(2, 3) * 0.05
                u3 = torch.randn(2, 3) * 0.05
                x7 = torch.randn(5, 7) * 0.05
                y7 = torch.randn(5, 7) * 0.05
                u7 = torch.randn(5, 7) * 0.05
            gm_exp = make_fx(
                lambda x, u: mp.expmap(mp.projx(x), u), tracing_mode="symbolic"
            )(x3, u3)
            torch.testing.assert_close(
                gm_exp(x7, u7), mp.expmap(mp.projx(x7), u7), rtol=1e-5, atol=1e-6
            )
            a3, da3 = torch.full((2, 1), 0.5), torch.ones(2, 1)
            a7, da7 = torch.full((5, 1), 0.5), torch.ones(5, 1)
            gm_gv = make_fx(
                lambda x0, x1, a, da: mp.geodesic_and_velocity(x0, x1, a, da),
                tracing_mode="symbolic",
            )(x3, y3, a3, da3)
            xt_s, dxt_s = gm_gv(x7, y7, a7, da7)
            xt_e, dxt_e = mp.geodesic_and_velocity(x7, y7, a7, da7)
            torch.testing.assert_close(xt_s, xt_e, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(dxt_s, dxt_e, rtol=1e-5, atol=1e-6)

        # c=1e12 fp16 D=288 stays strictly inside open ball 1/sqrt(c) under symbolic make_fx
        mp12 = PoincareBall(c=1e12)
        gm_p = make_fx(lambda x: mp12.projx(x), tracing_mode="symbolic")(
            torch.ones(2, 3, dtype=torch.float16)
        )
        x288 = torch.ones(2, 288, dtype=torch.float16) * 0.1
        self.assertLess(
            gm_p(x288).double().norm(dim=-1).max().item(), 1.0 / math.sqrt(1e12)
        )

        # Integer alpha_t/d_alpha_t do not leak torch.get_default_dtype(); complex raises TypeError
        mp1 = PoincareBall(c=1.0)
        with self.assertRaises(TypeError):
            mp1.geodesic_and_velocity(
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.tensor(1),
                torch.tensor(1),
            )
        x0_h = torch.zeros(2, 3, dtype=torch.float16)
        x1_h = torch.full((2, 3), 0.1, dtype=torch.float16)
        xt_h, dxt_h = mp1.geodesic_and_velocity(
            x0_h, x1_h, torch.tensor(1), torch.tensor(1)
        )
        self.assertEqual(xt_h.dtype, torch.float16)
        self.assertEqual(dxt_h.dtype, torch.float16)
        orig_def = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            xt_f, dxt_f = mp1.geodesic_and_velocity(
                x0_h.float(), x1_h.float(), torch.tensor(1), torch.tensor(1)
            )
            self.assertEqual(xt_f.dtype, torch.float32)
            self.assertEqual(dxt_f.dtype, torch.float32)
            xt_all_int, _ = mp1.geodesic_and_velocity(
                torch.zeros(2, 3, dtype=torch.int64),
                torch.zeros(2, 3, dtype=torch.int64),
                torch.tensor(1),
                torch.tensor(1),
            )
            self.assertEqual(xt_all_int.dtype, torch.float64)
        finally:
            torch.set_default_dtype(orig_def)

    def test_so3_large_tangent_scale_safety_and_integer_geodesic_coefficients(
        self,
    ) -> None:
        """Verify SO3 expmap and geodesic_and_velocity handle large finite tangents (incl. 2e38 & 2nd-order AD)."""
        m = SO3()
        k_mat = torch.tensor(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
        )
        for mag in (1e20, 2e38):
            x_sh = SO3.from_matrix(torch.eye(3).unsqueeze(0)).requires_grad_(True)
            u_mix = SO3.from_matrix(
                torch.stack([mag * k_mat, 0.5 * k_mat])
            ).requires_grad_(True)
            out = m.expmap(x_sh, u_mix)
            self.assertTrue(torch.isfinite(out).all())
            r0 = out[0].reshape(3, 3)
            torch.testing.assert_close(r0.T @ r0, torch.eye(3), rtol=1e-5, atol=1e-5)
            (gx,) = torch.autograd.grad(out[1].sum(), (x_sh,))
            self.assertTrue(torch.isfinite(gx).all())

        # 1st- and 2nd-order AD isolation for both large finite (1e20) and overflowing (2.5e38) alpha_t
        r90 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        r_mid = m.expmap(
            SO3.from_matrix(torch.eye(3).unsqueeze(0)),
            SO3.from_matrix(
                torch.tensor([[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]])
            ),
        ).detach()
        for a0, expect_row0_finite in ((1e20, True), (2.5e38, False)):
            x0_sh = SO3.from_matrix(torch.eye(3).unsqueeze(0)).requires_grad_(True)
            x1_pair = torch.cat(
                [r_mid, SO3.from_matrix(r90.unsqueeze(0))], dim=0
            ).requires_grad_(True)
            a_t = torch.tensor([[a0], [0.5]], requires_grad=True)
            da_t = torch.tensor([[1.0], [1.0]], requires_grad=True)
            xt, dxt = m.geodesic_and_velocity(x0_sh, x1_pair, a_t, da_t)
            if expect_row0_finite:
                self.assertTrue(torch.isfinite(xt).all())
            else:
                self.assertTrue(torch.isnan(xt[0]).all())
            self.assertTrue(torch.isfinite(xt[1]).all())
            g1 = torch.autograd.grad(
                xt[1].sum() + dxt[1].sum(),
                (x0_sh, x1_pair, a_t, da_t),
                create_graph=True,
            )
            self.assertTrue(all(torch.isfinite(g).all() for g in g1))
            g2 = torch.autograd.grad(
                torch.stack([g.sum() for g in g1]).sum(), (x0_sh, x1_pair, a_t, da_t)
            )
            self.assertTrue(all(torch.isfinite(g).all() for g in g2))

        orig_def = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            xt_i, dxt_i = m.geodesic_and_velocity(
                SO3.from_matrix(torch.eye(3, dtype=torch.float32).unsqueeze(0)),
                SO3.from_matrix(torch.eye(3, dtype=torch.float32).unsqueeze(0)),
                torch.tensor(1),
                torch.tensor(1),
            )
            self.assertEqual(xt_i.dtype, torch.float32)
            self.assertEqual(dxt_i.dtype, torch.float32)
        finally:
            torch.set_default_dtype(orig_def)

    def test_product_manifold_instance_dist_expmap_and_logmap_overrides(self) -> None:
        """Verify ProductManifold respects instance-level dist (eager & compiled), expmap, and logmap overrides."""

        def _const_dist(
            x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
        ) -> torch.Tensor:
            return torch.full(
                (*x.shape[:-1], 1) if keepdim else x.shape[:-1],
                7.0,
                dtype=x.dtype,
                device=x.device,
            )

        for factor, dim in (
            (Sphere(), 3),
            (Euclidean(), 3),
            (FlatTorus(), 3),
            (ProductManifold((Euclidean(), 2), (Sphere(), 1)), 3),
        ):
            factor.dist = _const_dist  # type: ignore[method-assign]
            pm = ProductManifold((factor, dim), (Euclidean(), 2))
            x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
            torch.testing.assert_close(
                pm.dist(x, x), torch.tensor([7.0]), rtol=1e-6, atol=1e-6
            )
            try:
                comp = torch.compile(
                    lambda a, b: pm.dist(a, b),
                    fullgraph=True,
                    dynamic=True,
                    backend="aot_eager",
                )
                torch.testing.assert_close(
                    comp(x, x), torch.tensor([7.0]), rtol=1e-6, atol=1e-6
                )
            finally:
                torch._dynamo.reset()
            del factor.dist
            torch.testing.assert_close(
                pm.dist(x, x), torch.tensor([0.0]), rtol=1e-6, atol=1e-6
            )

        pm_ov = ProductManifold((Euclidean(), 2), (Sphere(), 3))
        pm_ov.expmap = lambda x, u: x + 2.0 * u  # type: ignore[method-assign]
        x0 = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
        x1 = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0]])
        xt, _ = pm_ov.geodesic_and_velocity(
            x0, x1, torch.tensor([[0.5]]), torch.tensor([[1.0]])
        )
        torch.testing.assert_close(
            xt, pm_ov.expmap(x0, 0.5 * pm_ov.logmap(x0, x1)), rtol=1e-6, atol=1e-6
        )
        del pm_ov.expmap
        pm_ov.logmap = lambda x, y: 0.5 * ProductManifold.logmap(pm_ov, x, y)  # type: ignore[method-assign]
        xt2, _ = pm_ov.geodesic_and_velocity(
            x0, x1, torch.tensor([[0.5]]), torch.tensor([[1.0]])
        )
        torch.testing.assert_close(
            xt2, pm_ov.expmap(x0, 0.5 * pm_ov.logmap(x0, x1)), rtol=1e-6, atol=1e-6
        )
        del pm_ov.logmap
        self.assertFalse(pm_ov._has_instance_expmap)
        self.assertFalse(pm_ov._has_instance_logmap)

    def test_flat_torus_high_precision_wrap_neg_zero_scalar_dtype_and_alpha_grad_invariance(
        self,
    ) -> None:
        """Verify FlatTorus high-precision wrapping, int/mixed expmap [0, 2*pi), -0.0, 0-D promotion, and alpha_t.requires_grad."""
        m = FlatTorus()
        two_pi = 2.0 * math.pi
        # 1. Half-precision & float32/float64 large-angle projx and expmap accuracy
        for dt_h in (torch.float16, torch.bfloat16):
            p8 = m.projx(torch.tensor([8192.0], dtype=dt_h))
            self.assertAlmostEqual(p8.item(), 8192.0 % two_pi, delta=0.05)
            e8 = m.expmap(
                torch.tensor([0.125], dtype=dt_h), torch.tensor([8192.0], dtype=dt_h)
            )
            self.assertAlmostEqual(e8.item(), 8192.125 % two_pi, delta=0.05)

        for v32 in (1e7, 1e8, 2.0**127):
            x32 = torch.tensor([v32], dtype=torch.float32)
            px = m.projx(x32).item()
            ref = m.logmap(torch.zeros_like(x32), x32).item() % two_pi
            self.assertAlmostEqual(px, ref, delta=1e-4)

        # float64 exact Payne-Hanek accuracy at 1e10 (threshold 1e3)
        x64_1e10 = torch.tensor([1e10], dtype=torch.float64)
        self.assertAlmostEqual(
            m.projx(x64_1e10).item(),
            m.logmap(torch.zeros_like(x64_1e10), x64_1e10).item() % two_pi,
            delta=1e-12,
        )

        # 2. Integer & mixed-dtype expmap strictly stays in half-open [0, 2*pi)
        out32 = m.expmap(
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([-1e-8], dtype=torch.float32),
        )
        self.assertLess(out32.item(), two_pi)
        out16 = m.expmap(
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([-1e-4], dtype=torch.float16),
        )
        self.assertLess(out16.float().item(), 6.279296875)
        outbf = m.expmap(
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([-1e-2], dtype=torch.bfloat16),
        )
        self.assertLessEqual(outbf.float().item(), 6.265625)
        out_fi = m.expmap(
            torch.tensor([0.25], dtype=torch.float64),
            torch.tensor([2**60], dtype=torch.int64),
        )
        self.assertLess(out_fi.item(), two_pi)

        orig_def = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            p_i32 = m.projx(torch.tensor([100000], dtype=torch.int32))
            self.assertTrue(torch.isfinite(p_i32).all())
            self.assertAlmostEqual(p_i32.item(), 100000 % two_pi, delta=0.02)
            e_m710 = m.expmap(
                torch.tensor([-710], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
            )
            p_m710 = m.projx(torch.tensor([-710], dtype=torch.int64))
            self.assertEqual(e_m710.item(), p_m710.item())
        finally:
            torch.set_default_dtype(orig_def)

        p_i64 = m.projx(torch.tensor([2**60, 2**60 + 1], dtype=torch.int64))
        self.assertGreater(abs(p_i64[1].item() - p_i64[0].item()), 0.5)

        # 3. -0.0 and -2*pi canonicalize to +0.0 (signbit False)
        px0 = m.projx(torch.tensor([-0.0, -two_pi], dtype=torch.float64))
        self.assertFalse(torch.signbit(px0).any().item())

        # 4. alpha_t.requires_grad never alters dx_t.dtype or poisons dx_t with 0 * inf = NaN
        x0 = torch.tensor([[0.5, 1.0]], dtype=torch.float16)
        x1 = torch.tensor([[1.5, 2.0]], dtype=torch.float16)
        da = torch.tensor([[1.0]], dtype=torch.float16)
        _, dxt_ng = m.geodesic_and_velocity(
            x0, x1, torch.tensor([[0.5]], dtype=torch.float32), da
        )
        _, dxt_rg = m.geodesic_and_velocity(
            x0, x1, torch.tensor([[0.5]], dtype=torch.float32, requires_grad=True), da
        )
        self.assertEqual(dxt_ng.dtype, torch.float16)
        self.assertEqual(dxt_rg.dtype, torch.float16)
        _, v_rg = m.geodesic_and_velocity(
            x0.float(),
            x1.float(),
            torch.tensor([[float("inf")]], requires_grad=True),
            torch.tensor([[0.0]]),
        )
        torch.testing.assert_close(v_rg, torch.zeros_like(v_rg), rtol=0.0, atol=0.0)

        # 5. 0-D half endpoints with 0-D float64 coefficients promote to float64
        xt0, dxt0 = m.geodesic_and_velocity(
            torch.tensor(0.5, dtype=torch.float16),
            torch.tensor(1.5, dtype=torch.float16),
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        self.assertEqual(xt0.dtype, torch.float64)
        self.assertEqual(dxt0.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
