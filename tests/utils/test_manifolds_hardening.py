# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import types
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

        # Integer alpha_t/d_alpha_t keep endpoint dtype; integer endpoints + half coeff return float32
        mp1 = PoincareBall(c=1.0)
        with self.assertRaises(TypeError):
            mp1.geodesic_and_velocity(
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.tensor(1),
                torch.tensor(1),
            )
        with self.assertRaises(TypeError):
            mp1.geodesic_and_velocity(
                torch.zeros(2, 3),
                torch.zeros(2, 3),
                torch.tensor(0.5 + 0.0j),
                torch.tensor(1.0),
            )
        x0_h = torch.zeros(2, 3, dtype=torch.float16)
        x1_h = torch.full((2, 3), 0.1, dtype=torch.float16)
        xt_h, dxt_h = mp1.geodesic_and_velocity(
            x0_h, x1_h, torch.tensor(1), torch.tensor(1)
        )
        self.assertEqual(xt_h.dtype, torch.float16)
        self.assertEqual(dxt_h.dtype, torch.float16)
        xt_ih, _ = mp1.geodesic_and_velocity(
            torch.zeros(2, 3, dtype=torch.int64),
            torch.zeros(2, 3, dtype=torch.int64),
            torch.tensor(0.5, dtype=torch.float16),
            torch.tensor(1.0, dtype=torch.float16),
        )
        self.assertEqual(xt_ih.dtype, torch.float32)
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

    def test_poincare_symbolic_replay_at_other_dims_matches_eager_bitwise(self) -> None:
        """make_fx(symbolic) traced at D=3 and replayed at D=64 and D=288 equals eager bitwise."""
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            for c in (1.0, 0.5, 2.0):
                m = PoincareBall(c)
                maps = {
                    "geodesic_and_velocity": lambda x0, x1, a: m.geodesic_and_velocity(
                        x0, x1, a, torch.ones_like(a)
                    ),
                    "logmap": lambda x0, x1, a: (m.logmap(x0, x1),),
                    "dist": lambda x0, x1, a: (m.dist(x0, x1),),
                }
                pts3 = m.projx(0.1 * torch.randn(2, 3))
                for name, fn in maps.items():
                    gm = make_fx(fn, tracing_mode="symbolic")(
                        pts3, pts3.flip(0), torch.full((2, 1), 0.5)
                    )
                    for dim in (64, 288):
                        scale = 0.5 / math.sqrt(c * dim)
                        x0 = m.projx(scale * torch.randn(256, dim))
                        x1 = m.projx(scale * torch.randn(256, dim))
                        a = torch.rand(256, 1)
                        for got, ref in zip(gm(x0, x1, a), fn(x0, x1, a)):
                            self.assertTrue(
                                torch.equal(got, ref), f"{name} c={c} D={dim}"
                            )

    def test_so3_large_tangent_expmap_and_integer_geodesic_coefficients(
        self,
    ) -> None:
        """Verify SO3 expmap handles large finite tangents accurately with finite sibling grads."""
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
            # exp(theta * K) is the z-rotation by the exact float32 theta (libm reduces it exactly).
            theta = float(torch.tensor(mag, dtype=torch.float32))
            c, s = math.cos(theta), math.sin(theta)
            rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            torch.testing.assert_close(r0, rz, rtol=0.0, atol=1e-6)
            (gx,) = torch.autograd.grad(out[1].sum(), (x_sh,))
            self.assertTrue(torch.isfinite(gx).all())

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
            self.assertFalse(ProductManifold._uses_custom_dist(factor))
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

    def test_flat_torus_int_wrap_scalar_dtype_and_alpha_grad_invariance(
        self,
    ) -> None:
        """Verify FlatTorus integer/mixed wrapping in [0, 2*pi), 0-D promotion, and alpha_t.requires_grad."""
        m = FlatTorus()
        two_pi = 2.0 * math.pi

        # 1. Integer & mixed-dtype expmap strictly stays in half-open [0, 2*pi) and keeps int64 low bits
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
        e_i64 = m.expmap(
            torch.tensor([2**60, 2**60 + 1], dtype=torch.int64),
            torch.tensor([0.25, 0.25], dtype=torch.float64),
        )
        self.assertGreater(abs(e_i64[1].item() - e_i64[0].item()), 0.5)
        # Mixed int64 + canceling float64 (both argument orders) matches exact [0, 1, 2]
        for k_big in (2**50, 2**60):
            x_k = torch.tensor([k_big, k_big + 1, k_big + 2], dtype=torch.int64)
            u_k = torch.full((3,), -float(k_big), dtype=torch.float64)
            exp_012 = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
            torch.testing.assert_close(
                m.expmap(x_k, u_k), exp_012, rtol=0.0, atol=1e-12
            )
            torch.testing.assert_close(
                m.expmap(u_k, x_k), exp_012, rtol=0.0, atol=1e-12
            )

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

        # 2. alpha_t.requires_grad never alters dx_t.dtype or poisons dx_t with 0 * inf = NaN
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

        # 3. 0-D half endpoints with 0-D float64 coefficients promote to float64
        xt0, dxt0 = m.geodesic_and_velocity(
            torch.tensor(0.5, dtype=torch.float16),
            torch.tensor(1.5, dtype=torch.float16),
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        self.assertEqual(xt0.dtype, torch.float64)
        self.assertEqual(dxt0.dtype, torch.float64)

    def test_flat_torus_integer_and_mixed_wrap_match_exact_values(self) -> None:
        """Integer and mixed int64/float64 FlatTorus wraps match exact (x + u) mod 2*pi."""
        m = FlatTorus()
        # Expected: exact rational x + u reduced mod 2*pi with 80-digit arithmetic.
        cases = [
            (2**53 - 1, -(2.0**54), 1.1276428765770465),
            (2**60 + 1, 0.25, 5.37186531403986),
            (2**62 - 7, 1.0, 4.204275948979851),
            (-(2**61) - 5, 2.0**40 + 0.375, 3.2569826825372523),
            # A plain % two_pi reduction of parts in (4 * pi, 1e3] is off by up to 54 eps * 2 * pi.
            (-1547787449115620435, 1000.0, 0.48719099140158123),
            # An unreduced low-part sum is off by up to 220 eps * 2 * pi.
            (2**56 - 1, 1e-08, 0.8284129189223878),
        ]
        x = torch.tensor([c[0] for c in cases], dtype=torch.int64)
        u = torch.tensor([c[1] for c in cases], dtype=torch.float64)
        expected = torch.tensor([c[2] for c in cases], dtype=torch.float64)
        # 5e-15 is about 3.6 eps * 2 * pi; the exact reduction stays within 1.8 eps * 2 * pi.
        torch.testing.assert_close(m.expmap(x, u), expected, rtol=0.0, atol=5e-15)
        torch.testing.assert_close(m.expmap(u, x), expected, rtol=0.0, atol=5e-15)
        p = m.projx(torch.tensor([2**62 + 3, -(2**61) - 5], dtype=torch.int64))
        expected_p = torch.tensor(
            [0.6379053346206781, 5.6058252934590405], dtype=p.dtype
        )
        torch.testing.assert_close(p, expected_p, rtol=0.0, atol=1e-6)

    def test_product_manifold_methodtype_dist_override_eager_and_compiled(self) -> None:
        """A types.MethodType instance dist override on a factor is used in eager and compiled mode."""

        def _const(
            self_m: object, x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
        ) -> torch.Tensor:
            shape = (*x.shape[:-1], 1) if keepdim else x.shape[:-1]
            return torch.full(shape, 7.0, dtype=x.dtype, device=x.device)

        torch_mm = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
        for factor in (Sphere(), Euclidean(), FlatTorus()):
            factor.dist = types.MethodType(_const, factor)  # type: ignore[method-assign]
            pm = ProductManifold((factor, 3), (Euclidean(), 2))
            x = torch.zeros(2, 5)
            x[:, 0] = 1.0
            expected = torch.full((2,), 7.0)
            torch.testing.assert_close(pm.dist(x, x), expected, rtol=0.0, atol=0.0)
            if not isinstance(factor, Euclidean) or torch_mm >= (2, 4):
                torch._dynamo.reset()
                try:
                    compiled = torch.compile(
                        lambda a, b: pm.dist(a, b), fullgraph=True, backend="aot_eager"
                    )
                    torch.testing.assert_close(
                        compiled(x, x), expected, rtol=0.0, atol=0.0
                    )
                finally:
                    torch._dynamo.reset()
            del factor.dist
            self.assertFalse(ProductManifold._uses_custom_dist(factor))
            torch.testing.assert_close(
                pm.dist(x, x), torch.zeros(2), rtol=0.0, atol=0.0
            )


if __name__ == "__main__":
    unittest.main()
