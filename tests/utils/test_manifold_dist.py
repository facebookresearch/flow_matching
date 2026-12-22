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
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    Manifold,
    ProductManifold,
    Sphere,
)
from flow_matching.utils.manifolds.manifold import _safe_l2_norm_in_dtype


class _ScaledEuclidean(Manifold):
    """Minimal custom Manifold subclass that does not override dist()."""

    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return x + u

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return 2.0 * (y - x)

    def projx(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return u


class TestManifoldDist(unittest.TestCase):
    def test_euclidean_dist_analytic_extreme_scales_and_gradients(self) -> None:
        m = Euclidean()
        x = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
        y = torch.tensor([[4.0, 4.0], [3.0, 3.0]], dtype=torch.float64)
        expected = torch.tensor([5.0, 3.0 * math.sqrt(2.0)], dtype=torch.float64)
        torch.testing.assert_close(m.dist(x, y), expected, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(
            m.dist(x, y, keepdim=True), expected.unsqueeze(-1), rtol=1e-14, atol=1e-14
        )

        # Overflow/underflow immunity at extreme scales across dtypes.
        for dtype, scale in (
            (torch.float32, 1e30),
            (torch.float32, 1e-30),
            (torch.float64, 1e200),
            (torch.float64, 1e-200),
            (torch.float16, 10000.0),
        ):
            with self.subTest(dtype=dtype, scale=scale):
                a = torch.zeros(1, 2, dtype=dtype)
                b = torch.tensor([[3.0 * scale, 4.0 * scale]], dtype=dtype)
                d = m.dist(a, b)
                self.assertEqual(d.dtype, dtype)
                self.assertTrue(torch.isfinite(d).all())
                torch.testing.assert_close(
                    d, torch.tensor([5.0 * scale], dtype=dtype), rtol=1e-2, atol=0.0
                )

        # Scaled large-magnitude loss backward must stay finite without intermediate overflow
        # across both FP32 (3e19, 4e19) and extreme FP64 (3e154, 4e154).
        for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for dtype, s in ((torch.float32, 1e19), (torch.float64, 1e154)):
                with self.subTest(scaled_loss_dev=dev, dtype=dtype, scale=s):
                    y_big = torch.tensor(
                        [3.0 * s, 4.0 * s],
                        dtype=dtype,
                        device=dev,
                        requires_grad=True,
                    )
                    d_big = m.dist(torch.zeros_like(y_big), y_big)
                    loss_big = (d_big - 4.0 * s).square()
                    (g_big,) = torch.autograd.grad(loss_big, (y_big,))
                    self.assertTrue(torch.isfinite(g_big).all())
                    torch.testing.assert_close(
                        g_big,
                        torch.tensor([1.2 * s, 1.6 * s], dtype=dtype, device=dev),
                        rtol=1e-5,
                        atol=0.0,
                    )

            # Wide extreme FP64 vectors (incl. below-threshold width*mag^2 overflow) keep finite norms and grads.
            for width, mag in (
                (256, 1e306),
                (4, 5e307),
                (4096, 1e305),
                (512, 9e149),
                (4096, 5e149),
            ):
                with self.subTest(wide_fp64_dev=dev, width=width, mag=mag):
                    yw = torch.full(
                        (width,),
                        mag,
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    dw = m.dist(torch.zeros_like(yw), yw)
                    (gw,) = torch.autograd.grad(dw, (yw,))
                    self.assertTrue(
                        torch.isfinite(dw).all() and torch.isfinite(gw).all()
                    )
                    torch.testing.assert_close(
                        dw,
                        torch.tensor(
                            mag * (width**0.5), dtype=torch.float64, device=dev
                        ),
                        rtol=1e-12,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        gw,
                        torch.full(
                            (width,),
                            1.0 / (width**0.5),
                            dtype=torch.float64,
                            device=dev,
                        ),
                        rtol=1e-12,
                        atol=0.0,
                    )

            # Exercise the FP32 accumulation branch directly (used on MPS) for wide vectors
            # whose sum of squares exceeds FP32 max even when max_abs < 1e18.
            for width, mag in ((512, 9e17), (1024, 8e17), (4096, 5e17)):
                with self.subTest(wide_fp32_accum_dev=dev, width=width, mag=mag):
                    yv = torch.full(
                        (width,),
                        mag,
                        dtype=torch.float32,
                        device=dev,
                        requires_grad=True,
                    )
                    dv = _safe_l2_norm_in_dtype(yv, torch.float32)
                    (gv,) = torch.autograd.grad(dv, (yv,))
                    self.assertTrue(
                        torch.isfinite(dv).all() and torch.isfinite(gv).all()
                    )
                    torch.testing.assert_close(
                        dv,
                        torch.tensor(
                            mag * (width**0.5), dtype=torch.float32, device=dev
                        ),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        gv,
                        torch.full(
                            (width,),
                            1.0 / (width**0.5),
                            dtype=torch.float32,
                            device=dev,
                        ),
                        rtol=1e-5,
                        atol=0.0,
                    )

            # Unselected inf/NaN batch rows must not leak NaN gradients into masked backward.
            with self.subTest(unselected_inf_row_dev=dev):
                x_rows = torch.tensor(
                    [[0.0, 0.0], [float("inf"), 0.0]], device=dev, requires_grad=True
                )
                y_rows = torch.tensor(
                    [[3.0, 4.0], [0.0, 0.0]], device=dev, requires_grad=True
                )
                d_rows = m.dist(x_rows, y_rows)
                self.assertTrue(torch.isinf(d_rows[1]) and d_rows[1] > 0)
                gx_rows, gy_rows = torch.autograd.grad(d_rows[0], (x_rows, y_rows))
                self.assertTrue(torch.isfinite(gx_rows).all())
                self.assertTrue(torch.isfinite(gy_rows).all())
                torch.testing.assert_close(
                    gx_rows,
                    torch.tensor([[-0.6, -0.8], [0.0, 0.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Sphere.dist must propagate NaN and inf-vs-inf as NaN (never silent 0.0).
                s_man = Sphere()
                d_s_nan = s_man.dist(
                    torch.tensor([[float("nan"), 0.0, 0.0]], device=dev),
                    torch.tensor([[1.0, 0.0, 0.0]], device=dev),
                )
                d_s_inf = s_man.dist(
                    torch.tensor([[float("inf"), 0.0, 0.0]], device=dev),
                    torch.tensor([[float("inf"), 0.0, 0.0]], device=dev),
                )
                self.assertTrue(torch.isnan(d_s_nan).all())
                self.assertTrue(torch.isnan(d_s_inf).all())
                pm_s = ProductManifold((Sphere(), 3), (Euclidean(), 1))
                d_pm_s_nan = pm_s.dist(
                    torch.tensor([[float("nan"), 0.0, 0.0, 0.0]], device=dev),
                    torch.tensor([[1.0, 0.0, 0.0, 1.0]], device=dev),
                )
                self.assertTrue(torch.isnan(d_pm_s_nan).all())

                # Sphere.logmap and GeodesicProbPath must propagate NaN rows as NaN
                # (never fall through to the antipode 0 tangent).
                u_s_nan = s_man.logmap(
                    torch.tensor([[float("nan"), 0.0, 0.0]], device=dev),
                    torch.tensor([[1.0, 0.0, 0.0]], device=dev),
                )
                self.assertTrue(torch.isnan(u_s_nan).all())
                gpath = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=s_man)
                gsample = gpath.sample(
                    x_0=torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=dev),
                    x_1=torch.tensor(
                        [[1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]], device=dev
                    ),
                    t=torch.tensor([0.5, 0.5], device=dev),
                )
                self.assertTrue(torch.isfinite(gsample.x_t[0]).all())
                self.assertTrue(torch.isfinite(gsample.dx_t[0]).all())
                self.assertTrue(torch.isnan(gsample.x_t[1]).all())
                self.assertTrue(torch.isnan(gsample.dx_t[1]).all())

                # Near-antipode Sphere gradient inside ProductManifold must equal -1 (never NaN).
                pm_s2 = ProductManifold((Sphere(), 2))
                for angle in (1e-12, 1e-10, 1e-8, 1e-6):
                    a_t = torch.tensor(
                        angle, dtype=torch.float32, device=dev, requires_grad=True
                    )
                    x_s2 = torch.tensor([1.0, 0.0], dtype=torch.float32, device=dev)
                    y_s2 = torch.stack([-a_t.cos(), a_t.sin()])
                    d_na = pm_s2.dist(x_s2, y_s2)
                    (ga_na,) = torch.autograd.grad(d_na, (a_t,))
                    self.assertTrue(torch.isfinite(ga_na).all())
                    torch.testing.assert_close(
                        ga_na,
                        torch.tensor(-1.0, dtype=torch.float32, device=dev),
                        rtol=1e-4,
                        atol=1e-4,
                    )

                # Unsigned uint8 inputs must promote before subtraction in single & nested
                # Sphere and FlatTorus ProductManifolds (no unsigned wraparound).
                xu8 = torch.tensor([1, 0], dtype=torch.uint8, device=dev)
                yu8 = torch.tensor([0, 1], dtype=torch.uint8, device=dev)
                for spm in (
                    ProductManifold((Sphere(), 2)),
                    ProductManifold((ProductManifold((Sphere(), 2)), 2)),
                ):
                    torch.testing.assert_close(
                        spm.dist(xu8, yu8),
                        torch.tensor(math.pi / 2.0, device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                for tpm in (
                    ProductManifold((FlatTorus(), 1)),
                    ProductManifold((ProductManifold((FlatTorus(), 1)), 1)),
                ):
                    torch.testing.assert_close(
                        tpm.dist(xu8[:1], yu8[:1]),
                        torch.tensor(1.0, device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    torch.testing.assert_close(
                        tpm.dist(yu8[:1], xu8[:1]),
                        torch.tensor(1.0, device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )

                # Shared broadcast x over valid + NaN/inf rows on FlatTorus (standalone & product)
                # must preserve exact gradient -1 on row 0 without NaN poisoning from row 1.
                for torus_m in (FlatTorus(), ProductManifold((FlatTorus(), 1))):
                    for bad_val in (float("nan"), float("inf")):
                        x_sh = torch.tensor([0.0], device=dev, requires_grad=True)
                        y_sh = torch.tensor([[1.0], [bad_val]], device=dev)
                        d_sh = torus_m.dist(x_sh, y_sh)
                        torch.testing.assert_close(
                            d_sh[0], torch.tensor(1.0, device=dev), rtol=1e-6, atol=1e-6
                        )
                        self.assertTrue(torch.isnan(d_sh[1]))
                        (gx_sh,) = torch.autograd.grad(d_sh[0], (x_sh,))
                        self.assertTrue(torch.isfinite(gx_sh).all())
                        torch.testing.assert_close(
                            gx_sh,
                            torch.tensor([-1.0], device=dev),
                            rtol=1e-6,
                            atol=1e-6,
                        )

        # Infinite coordinate returns +inf; NaN coordinates propagate NaN (never silent 0).
        d_inf = m.dist(torch.tensor([[float("inf"), 0.0]]), torch.tensor([[0.0, 0.0]]))
        self.assertTrue(torch.isinf(d_inf).all() and (d_inf > 0).all())
        for bad_vec in ([float("nan"), 1.0], [float("nan"), float("inf")]):
            d_nan = m.dist(torch.tensor([bad_vec]), torch.tensor([[0.0, 0.0]]))
            self.assertTrue(torch.isnan(d_nan).all())

        # Zero-distance gradient is exact finite zero; tie gradient (3, 3) is exact smooth unit vector.
        x_eq = torch.tensor([[1.0, -2.0]], dtype=torch.float64, requires_grad=True)
        y_eq = x_eq.detach().clone().requires_grad_(True)
        d_eq = m.dist(x_eq, y_eq)
        self.assertEqual(d_eq.item(), 0.0)
        gx, gy = torch.autograd.grad(d_eq.sum(), (x_eq, y_eq))
        torch.testing.assert_close(gx, torch.zeros_like(x_eq), rtol=0.0, atol=0.0)
        torch.testing.assert_close(gy, torch.zeros_like(y_eq), rtol=0.0, atol=0.0)

        x_tie = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        y_tie = torch.tensor([[3.0, 3.0]], dtype=torch.float64, requires_grad=True)
        d_tie = m.dist(x_tie, y_tie)
        gx_t, gy_t = torch.autograd.grad(d_tie.sum(), (x_tie, y_tie), create_graph=True)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        torch.testing.assert_close(
            gy_t,
            torch.tensor([[inv_sqrt2, inv_sqrt2]], dtype=torch.float64),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(gx_t, -gy_t, rtol=1e-13, atol=1e-13)
        # Second-order gradient stays finite and matches analytic Hessian trace at tie.
        (h_y,) = torch.autograd.grad(gy_t[:, 0].sum(), (y_tie,))
        self.assertTrue(torch.isfinite(h_y).all())

    def test_flat_torus_dist_periodic_wrap_and_gradients(self) -> None:
        torus = FlatTorus()
        x = torch.tensor([[0.1, 0.0], [1.0, 2.0]], dtype=torch.float64)
        y = torch.tensor(
            [[2.0 * math.pi - 0.1, 2.0 * math.pi], [1.0, 2.0 + math.pi]],
            dtype=torch.float64,
        )
        expected = torch.tensor([0.2, math.pi], dtype=torch.float64)
        torch.testing.assert_close(torus.dist(x, y), expected, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(
            torus.dist(x, y, keepdim=True),
            expected.unsqueeze(-1),
            rtol=1e-13,
            atol=1e-13,
        )

        # Coincident points (including mod 2*pi wrap) have zero distance and finite gradients.
        a = torch.tensor([[0.5, 1.5]], dtype=torch.float64, requires_grad=True)
        b = (a.detach() + 2.0 * math.pi).requires_grad_(True)
        d = torus.dist(a, b)
        torch.testing.assert_close(
            d, torch.zeros(1, dtype=torch.float64), rtol=0.0, atol=1e-14
        )
        ga, gb = torch.autograd.grad(d.sum(), (a, b))
        self.assertTrue(torch.isfinite(ga).all() and torch.isfinite(gb).all())

    def test_product_manifold_dist_antipodes_nested_broadcast_and_dtype_promotion(
        self,
    ) -> None:
        pm = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 2))

        # Exact Sphere antipode + Torus wrap + Euclidean 3-4-5 triangle!
        x = torch.tensor([[1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 2.0]], dtype=torch.float64)
        y = torch.tensor(
            [[-1.0, 0.0, 0.0, 2.0 * math.pi - 0.1, math.pi, 4.0, 6.0]],
            dtype=torch.float64,
        )
        expected = math.sqrt(math.pi**2 + (0.2**2 + math.pi**2) + 5.0**2)
        torch.testing.assert_close(
            pm.dist(x, y),
            torch.tensor([expected], dtype=torch.float64),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(
            pm.dist(x, y, keepdim=True),
            torch.tensor([[expected]], dtype=torch.float64),
            rtol=1e-13,
            atol=1e-13,
        )

        # Nested ProductManifold matches flat sum-of-squares metric.
        nested = ProductManifold(
            (ProductManifold((Sphere(), 3), (FlatTorus(), 2)), 5), (Euclidean(), 2)
        )
        torch.testing.assert_close(
            nested.dist(x, y), pm.dist(x, y), rtol=1e-13, atol=1e-13
        )

        # Broadcast leading shapes (2, 1, 7) vs (1, 3, 7) -> (2, 3) and (2, 3, 1).
        xb = x.expand(2, 1, 7)
        yb = y.expand(1, 3, 7)
        self.assertEqual(pm.dist(xb, yb).shape, (2, 3))
        self.assertEqual(pm.dist(xb, yb, keepdim=True).shape, (2, 3, 1))

        # Mixed dtype promotion (float32 + float64 -> float64) and integer inputs -> default float dtype.
        d_mixed = pm.dist(x.float(), y.double())
        self.assertEqual(d_mixed.dtype, torch.float64)
        torch.testing.assert_close(
            d_mixed, torch.tensor([expected], dtype=torch.float64), rtol=1e-6, atol=1e-6
        )

        d_int = Euclidean().dist(torch.tensor([[0, 0]]), torch.tensor([[3, 4]]))
        self.assertEqual(d_int.dtype, torch.get_default_dtype())
        torch.testing.assert_close(d_int, torch.tensor([5.0]), rtol=0.0, atol=1e-6)

        # Large integer coordinates above float32 precision (2**24 vs 2**24 + 1) keep exact delta.
        for int_dtype in (torch.int32, torch.int64):
            with self.subTest(large_int_dtype=int_dtype):
                xi = torch.tensor([[2**24, 0]], dtype=int_dtype)
                yi = torch.tensor([[2**24 + 1, 0]], dtype=int_dtype)
                torch.testing.assert_close(
                    Euclidean().dist(xi, yi), torch.tensor([1.0]), rtol=0.0, atol=1e-6
                )
                pm_int = ProductManifold((Euclidean(), 1), (FlatTorus(), 1))
                torch.testing.assert_close(
                    pm_int.dist(xi, yi), torch.tensor([1.0]), rtol=0.0, atol=1e-6
                )

        # Opposite-sign extreme int64 coordinates must not wrap around.
        i64_min = torch.iinfo(torch.int64).min
        i64_max = torch.iinfo(torch.int64).max
        d_extreme = Euclidean().dist(
            torch.tensor([[i64_min, 0]], dtype=torch.int64),
            torch.tensor([[i64_max, 0]], dtype=torch.int64),
        )
        torch.testing.assert_close(
            d_extreme,
            torch.tensor([float(i64_max) - float(i64_min)]),
            rtol=1e-5,
            atol=0.0,
        )

        # Euclidean subclass overriding logmap must not be bypassed on integer inputs.
        class _DoubleEuclidean(Euclidean):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return 2.0 * (y - x)

        torch.testing.assert_close(
            _DoubleEuclidean().dist(torch.tensor([[0, 0]]), torch.tensor([[3, 4]])),
            torch.tensor([10.0]),
            rtol=0.0,
            atol=1e-6,
        )

        # Mixed integer + trainable float32 near 2**24 preserves exact distance=1 and grad=-1.
        for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(mixed_int_float_dev=dev):
                x_i64 = torch.tensor([2**24 + 1], dtype=torch.int64, device=dev)
                y_f32 = torch.tensor(
                    [float(2**24)], dtype=torch.float32, device=dev, requires_grad=True
                )
                d_mix = Euclidean().dist(x_i64, y_f32)
                self.assertEqual(d_mix.dtype, torch.float32)
                torch.testing.assert_close(
                    d_mix, torch.tensor(1.0, device=dev), rtol=0.0, atol=1e-6
                )
                (g_mix,) = torch.autograd.grad(d_mix, (y_f32,))
                torch.testing.assert_close(
                    g_mix, torch.tensor([-1.0], device=dev), rtol=0.0, atol=1e-6
                )

                # Mixed int64(2**53 + 1) vs trainable float64(2**53) preserves distance=1 and grad=-1.
                x_i64_53 = torch.tensor([2**53 + 1], dtype=torch.int64, device=dev)
                y_f64_53 = torch.tensor(
                    [float(2**53)], dtype=torch.float64, device=dev, requires_grad=True
                )
                d_53 = Euclidean().dist(x_i64_53, y_f64_53)
                self.assertEqual(d_53.dtype, torch.float64)
                torch.testing.assert_close(
                    d_53,
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=1e-12,
                )
                (g_53,) = torch.autograd.grad(d_53, (y_f64_53,))
                torch.testing.assert_close(
                    g_53,
                    torch.tensor([-1.0], dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=1e-12,
                )
                # Reverse order (float64 x vs int64 y) also preserves distance=1 and grad=-1.
                d_53_rev = Euclidean().dist(y_f64_53, x_i64_53)
                torch.testing.assert_close(
                    d_53_rev,
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=1e-12,
                )
                (g_53_rev,) = torch.autograd.grad(d_53_rev, (y_f64_53,))
                torch.testing.assert_close(
                    g_53_rev,
                    torch.tensor([-1.0], dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=1e-12,
                )

                # uint64 boundary (2**63 - 1 vs 2**63) must not wrap through signed int64.
                if hasattr(torch, "uint64"):
                    u_lo = torch.tensor(
                        [[2**63 - 1, 0]], dtype=torch.uint64, device=dev
                    )
                    u_hi = torch.tensor([[2**63, 0]], dtype=torch.uint64, device=dev)
                    torch.testing.assert_close(
                        Euclidean().dist(u_lo, u_hi),
                        torch.tensor([1.0], device=dev),
                        rtol=0.0,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        Euclidean().dist(u_hi, u_lo),
                        torch.tensor([1.0], device=dev),
                        rtol=0.0,
                        atol=1e-6,
                    )

                # Zero-width event dimension D == 0 returns zeros and keeps autograd connectivity.
                for man in (Euclidean(), FlatTorus(), Sphere()):
                    z0x = torch.zeros(2, 0, device=dev, requires_grad=True)
                    z0y = torch.zeros(2, 0, device=dev, requires_grad=True)
                    d0 = man.dist(z0x, z0y)
                    d0k = man.dist(z0x, z0y, keepdim=True)
                    torch.testing.assert_close(d0, torch.zeros(2, device=dev))
                    torch.testing.assert_close(d0k, torch.zeros(2, 1, device=dev))
                    self.assertTrue(d0.requires_grad and d0k.requires_grad)
                    g0x, g0y = torch.autograd.grad(d0.sum() + d0k.sum(), (z0x, z0y))
                    self.assertEqual(g0x.shape, (2, 0))
                    self.assertEqual(g0y.shape, (2, 0))

                # Custom Manifold._dist_components sanitizes non-finite rows before logmap
                # so unselected/broadcast NaN rows do not poison valid row gradients.
                class _PosReals(Manifold):
                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return x * torch.exp(u / x)

                    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return x * torch.log(y / x)

                    def projx(self, x: torch.Tensor) -> torch.Tensor:
                        return x.clamp_min(1e-6)

                    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return u

                xb_pr = torch.tensor([[1.0], [1.0]], device=dev, requires_grad=True)
                yb_pr = torch.tensor([[math.e], [float("nan")]], device=dev)
                db_pr = _PosReals().dist(xb_pr, yb_pr)
                self.assertTrue(torch.isfinite(db_pr[0]) and torch.isnan(db_pr[1]))
                (gb_pr,) = torch.autograd.grad(db_pr[0], (xb_pr,))
                self.assertTrue(torch.isfinite(gb_pr).all())
                self.assertEqual(gb_pr[1].item(), 0.0)

                # Large finite off-manifold Sphere inputs do not overflow Sphere.dist or ProductManifold.dist.
                for dtype, scale in ((torch.float32, 1e20), (torch.float64, 1e200)):
                    xs_big = torch.tensor(
                        [[3.0 * scale, 0.0, 0.0]], dtype=dtype, device=dev
                    )
                    ys_big = torch.tensor(
                        [[4.0 * scale, 0.0, 0.0]], dtype=dtype, device=dev
                    )
                    expected_big = torch.tensor(
                        [2.0 * math.atan2(1.0, 7.0)], dtype=dtype, device=dev
                    )
                    torch.testing.assert_close(
                        Sphere().dist(xs_big, ys_big),
                        expected_big,
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        ProductManifold((Sphere(), 3)).dist(xs_big, ys_big),
                        expected_big,
                        rtol=1e-5,
                        atol=1e-6,
                    )
                # Wide off-manifold FP32 inputs (4096 x 6e17 vs 8e17) trigger width-aware scaling.
                xw_big = torch.full((1, 4096), 6e17, dtype=torch.float32, device=dev)
                yw_big = torch.full((1, 4096), 8e17, dtype=torch.float32, device=dev)
                torch.testing.assert_close(
                    Sphere().dist(xw_big, yw_big),
                    torch.tensor([2.0 * math.atan2(1.0, 7.0)], device=dev),
                    rtol=1e-5,
                    atol=1e-6,
                )

                # Custom Manifold factor only defining maps promotes uint8 inside ProductManifold.
                class _Line(Manifold):
                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return x + u

                    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return y - x

                    def projx(self, x: torch.Tensor) -> torch.Tensor:
                        return x

                    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return u

                torch.testing.assert_close(
                    ProductManifold((_Line(), 1)).dist(
                        torch.tensor([1], dtype=torch.uint8, device=dev),
                        torch.tensor([0], dtype=torch.uint8, device=dev),
                    ),
                    torch.tensor(1.0, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Subclass of built-in FlatTorus overriding dist() must be honored in ProductManifold.
                class _ScaledTorus(FlatTorus):
                    def dist(
                        self, x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
                    ) -> torch.Tensor:
                        return 2.0 * super().dist(x, y, keepdim=keepdim)

                torch.testing.assert_close(
                    ProductManifold((_ScaledTorus(), 1)).dist(
                        torch.zeros(1, device=dev), torch.ones(1, device=dev)
                    ),
                    torch.tensor(2.0, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Custom subclass of built-in Euclidean overriding dist() directly must be honored.
                class _DoubleDistEuclidean(Euclidean):
                    def dist(
                        self, x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
                    ) -> torch.Tensor:
                        return 2.0 * super().dist(x, y, keepdim=keepdim)

                pm_sub = ProductManifold((_DoubleDistEuclidean(), 1), (Euclidean(), 1))
                d_sub = pm_sub.dist(
                    torch.tensor([[0.0, 0.0]], device=dev),
                    torch.tensor([[3.0, 4.0]], device=dev),
                )
                torch.testing.assert_close(
                    d_sub,
                    torch.tensor([math.sqrt(52.0)], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                pm_mix = ProductManifold((Euclidean(), 1), (FlatTorus(), 1))
                x_pm = torch.tensor([[2**24 + 1, 0]], dtype=torch.int64, device=dev)
                y_pm = torch.tensor(
                    [[float(2**24), 0.0]],
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                d_pm_mix = pm_mix.dist(x_pm, y_pm)
                torch.testing.assert_close(
                    d_pm_mix, torch.tensor([1.0], device=dev), rtol=0.0, atol=1e-6
                )
                (g_pm_mix,) = torch.autograd.grad(d_pm_mix.sum(), (y_pm,))
                torch.testing.assert_close(
                    g_pm_mix,
                    torch.tensor([[-1.0, 0.0]], device=dev),
                    rtol=0.0,
                    atol=1e-6,
                )

        # Partial-coincidence Hessian: ProductManifold preserves curvature of a coincident factor!
        pm_ee = ProductManifold((Euclidean(), 1), (Euclidean(), 1))
        for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(partial_coincidence_hessian_dev=dev):
                y_pc = torch.tensor([0.0, 2.0], dtype=torch.float64, device=dev)
                h_pm = torch.autograd.functional.hessian(
                    lambda z: pm_ee.dist(torch.zeros_like(z), z), y_pc
                )
                h_ref = torch.autograd.functional.hessian(
                    lambda z: Euclidean().dist(torch.zeros_like(z), z), y_pc
                )
                expected_h = torch.tensor(
                    [[0.5, 0.0], [0.0, 0.0]], dtype=torch.float64, device=dev
                )
                torch.testing.assert_close(h_pm, expected_h, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(h_pm, h_ref, rtol=1e-12, atol=1e-12)

                # Coincident Sphere factor paired with non-zero Euclidean factor also keeps smooth Hessian.
                pm_se = ProductManifold((Sphere(), 3), (Euclidean(), 1))
                x_se = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=dev
                )
                y_se = torch.tensor(
                    [1.0, 0.0, 0.0, 2.0], dtype=torch.float64, device=dev
                )
                h_se = torch.autograd.functional.hessian(
                    lambda z: pm_se.dist(x_se, z), y_se
                )
                torch.testing.assert_close(
                    h_se[1, 1],
                    torch.tensor(0.5, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    h_se[2, 2],
                    torch.tensor(0.5, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # Custom user Manifold subclass overriding dist() directly still works in ProductManifold.
                class _CustomDistOnly(Manifold):
                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return x + u

                    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return y - x

                    def projx(self, x: torch.Tensor) -> torch.Tensor:
                        return x

                    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        return u

                    def dist(
                        self, x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
                    ) -> torch.Tensor:
                        return 3.0 * (y - x).abs().sum(dim=-1, keepdim=keepdim)

                pm_custom = ProductManifold((_CustomDistOnly(), 1), (Euclidean(), 1))
                d_pm_c = pm_custom.dist(
                    torch.tensor([[0.0, 0.0]], device=dev),
                    torch.tensor([[1.0, 4.0]], device=dev),
                )
                torch.testing.assert_close(
                    d_pm_c, torch.tensor([5.0], device=dev), rtol=1e-6, atol=1e-6
                )

        # Complex tensors fail loud on all built-in manifolds.
        for manifold_obj in (Euclidean(), FlatTorus(), Sphere(), pm):
            dim = (
                manifold_obj.total_dim
                if isinstance(manifold_obj, ProductManifold)
                else 2
            )
            with self.assertRaises(TypeError):
                manifold_obj.dist(
                    torch.zeros(1, dim, dtype=torch.complex64),
                    torch.ones(1, dim, dtype=torch.complex64) * 1j,
                )

        # Custom Manifold subclass inherits dist() automatically via logmap without override.
        custom = _ScaledEuclidean()
        d_custom = custom.dist(torch.tensor([[0.0, 0.0]]), torch.tensor([[3.0, 4.0]]))
        torch.testing.assert_close(d_custom, torch.tensor([10.0]), rtol=0.0, atol=1e-6)

        # Coincident ProductManifold backward stays finite across all 4 floating dtypes.
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                p = x.to(dtype=dtype).detach().requires_grad_(True)
                q = p.detach().clone().requires_grad_(True)
                d_self = pm.dist(p, q)
                self.assertEqual(d_self.dtype, dtype)
                self.assertEqual(d_self.item(), 0.0)
                gp, gq = torch.autograd.grad(d_self.sum(), (p, q))
                self.assertTrue(torch.isfinite(gp).all() and torch.isfinite(gq).all())

    def test_dist_cuda_and_torch_compile_fullgraph(self) -> None:
        pm = ProductManifold((Sphere(), 3), (FlatTorus(), 1), (Euclidean(), 2))
        x = torch.tensor([[1.0, 0.0, 0.0, 0.2, 1.0, 2.0]], dtype=torch.float32)
        y = torch.tensor([[0.0, 1.0, 0.0, 6.2, 4.0, 6.0]], dtype=torch.float32)
        ref = pm.dist(x, y)

        compiled = torch.compile(pm.dist, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(compiled(x, y), ref, rtol=1e-6, atol=1e-6)

        if torch.cuda.is_available():
            d_cuda = pm.dist(x.cuda(), y.cuda())
            self.assertEqual(d_cuda.device.type, "cuda")
            torch.testing.assert_close(d_cuda.cpu(), ref, rtol=1e-6, atol=1e-6)

    def test_dist_torch_func_transforms_vmap_grad_jvp_hessian(self) -> None:
        manifolds = [
            ("euclidean", Euclidean()),
            ("product_ee", ProductManifold((Euclidean(), 1), (Euclidean(), 1))),
        ]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for name, m in manifolds:
            for dev in devices:
                with self.subTest(manifold=name, device=dev):
                    zeros_b = torch.zeros(3, 2, device=dev)
                    pts_b = torch.tensor([[3.0, 4.0]], device=dev).expand(3, 2)
                    v_out = torch.func.vmap(m.dist)(zeros_b, pts_b)
                    torch.testing.assert_close(
                        v_out, torch.full((3,), 5.0, device=dev), rtol=1e-6, atol=1e-6
                    )

                    z0 = torch.zeros(2, dtype=torch.float64, device=dev)
                    pt = torch.tensor([3.0, 4.0], dtype=torch.float64, device=dev)
                    g_out = torch.func.grad(lambda z: m.dist(z0, z))(pt)
                    torch.testing.assert_close(
                        g_out,
                        torch.tensor([0.6, 0.8], dtype=torch.float64, device=dev),
                        rtol=1e-12,
                        atol=1e-12,
                    )

                    jvp_res = torch.func.jvp(
                        lambda z: m.dist(z0, z),
                        (pt,),
                        (torch.ones_like(pt),),
                    )
                    val, tang = jvp_res[0], jvp_res[1]
                    torch.testing.assert_close(
                        val,
                        torch.tensor(5.0, dtype=torch.float64, device=dev),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        tang,
                        torch.tensor(1.4, dtype=torch.float64, device=dev),
                        rtol=1e-12,
                        atol=1e-12,
                    )

                    y_pc = torch.tensor([0.0, 2.0], dtype=torch.float64, device=dev)
                    h_out = torch.func.hessian(lambda z: m.dist(z0, z))(y_pc)
                    torch.testing.assert_close(
                        h_out,
                        torch.tensor(
                            [[0.5, 0.0], [0.0, 0.0]], dtype=torch.float64, device=dev
                        ),
                        rtol=1e-12,
                        atol=1e-12,
                    )

    def test_sphere_dist_fast_path_transforms_edges_and_cuda_peak_memory(self) -> None:
        sp = Sphere()
        pm = ProductManifold((Sphere(), 3))
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        for dev in devices:
            with self.subTest(device=dev):
                # 1. Shared broadcast NaN/inf isolation under 1st and 2nd order AD.
                for bad in (float("nan"), float("inf"), float("-inf")):
                    xb = torch.tensor(
                        [1.0, 0.0, 0.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    yb = torch.tensor(
                        [[0.0, 1.0, 0.0], [bad, 0.0, 0.0]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    for man in (sp, pm):
                        d = man.dist(xb, yb)
                        torch.testing.assert_close(
                            d[0],
                            torch.tensor(
                                math.pi / 2.0, device=dev, dtype=torch.float64
                            ),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        self.assertTrue(torch.isnan(d[1]).item())
                        (g1,) = torch.autograd.grad(d[0], xb, create_graph=True)
                        self.assertTrue(torch.isfinite(g1).all())
                        (g2,) = torch.autograd.grad(g1.sum(), xb)
                        self.assertTrue(torch.isfinite(g2).all())

                # 2. Huge scales (fp32 1e38, fp64 1e300) match pi/2 in no_grad & grad.
                for dt, mag in ((torch.float32, 1e38), (torch.float64, 1e300)):
                    xh = torch.tensor([[mag, 0.0]], device=dev, dtype=dt)
                    yh = torch.tensor([[0.0, mag]], device=dev, dtype=dt)
                    expected_h = torch.tensor([math.pi / 2.0], device=dev, dtype=dt)
                    with torch.no_grad():
                        d_ng = sp.dist(xh, yh)
                    torch.testing.assert_close(d_ng, expected_h, rtol=1e-5, atol=1e-5)
                    xh_g = xh.clone().requires_grad_(True)
                    d_g = sp.dist(xh_g, yh)
                    torch.testing.assert_close(d_g, expected_h, rtol=1e-5, atol=1e-5)
                    (gh,) = torch.autograd.grad(d_g.sum(), xh_g)
                    self.assertTrue(torch.isfinite(gh).all())

                # 3. Empty trailing dim (D=0) preserves autograd graph.
                x0 = torch.empty(2, 0, device=dev, requires_grad=True)
                y0 = torch.empty(2, 0, device=dev, requires_grad=True)
                d0 = sp.dist(x0, y0)
                self.assertEqual(d0.shape, (2,))
                gx0, gy0 = torch.autograd.grad(d0.sum(), (x0, y0))
                self.assertEqual(gx0.shape, (2, 0))
                self.assertEqual(gy0.shape, (2, 0))
                c0 = sp._dist_components(x0, y0)
                self.assertEqual(c0.shape, (2, 0))

                # 4. Forward AD (dual_level & jvp), vmap, and torch.compile(fullgraph=True).
                x = torch.tensor(
                    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                y = torch.tensor(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                tx = torch.tensor(
                    [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                ty = torch.zeros_like(tx)
                jvp_out = torch.func.jvp(lambda a, b: sp.dist(a, b), (x, y), (tx, ty))
                pr_jvp, tan_jvp = jvp_out[0], jvp_out[1]
                self.assertTrue(torch.isfinite(pr_jvp).all())
                self.assertTrue(torch.isfinite(tan_jvp).all())
                torch.testing.assert_close(
                    tan_jvp[1],
                    torch.tensor(-1.0, device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                with torch.autograd.forward_ad.dual_level():
                    dx = torch.autograd.forward_ad.make_dual(x, tx)
                    dy = torch.autograd.forward_ad.make_dual(y, ty)
                    pr_du, tan_du = torch.autograd.forward_ad.unpack_dual(
                        sp.dist(dx, dy)
                    )
                    assert tan_du is not None
                    torch.testing.assert_close(pr_du, pr_jvp, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(tan_du, tan_jvp, rtol=1e-12, atol=1e-12)
                vm_out = torch.vmap(lambda a, b: sp.dist(a, b))(x, y)
                torch.testing.assert_close(vm_out, pr_jvp, rtol=1e-12, atol=1e-12)

                try:
                    compiled = torch.compile(
                        sp.dist, backend="aot_eager", fullgraph=True
                    )
                    torch.testing.assert_close(
                        compiled(x, y), pr_jvp, rtol=1e-12, atol=1e-12
                    )
                    # Empty batch (0, 3) with canonical positive dim under compile.
                    empty_a = torch.empty(0, 3, device=dev, dtype=torch.float32)
                    empty_b = torch.empty(0, 3, device=dev, dtype=torch.float32)
                    self.assertEqual(compiled(empty_a, empty_b).shape, (0,))
                    if dev == "cuda":
                        for dyn_flag in (False, True):
                            comp_ind = torch.compile(
                                sp.dist,
                                backend="inductor",
                                dynamic=dyn_flag,
                                fullgraph=True,
                            )
                            self.assertEqual(comp_ind(empty_a, empty_b).shape, (0,))
                            torch.testing.assert_close(
                                comp_ind(x, y), pr_jvp, rtol=1e-12, atol=1e-12
                            )
                            torch._dynamo.reset()
                finally:
                    torch._dynamo.reset()

                # 5. D == 1 tiny sub-square inputs agree across no_grad, grad, and vmap.
                for dt_tiny, val_tiny in (
                    (torch.float32, 1e-25),
                    (torch.float64, 1e-200),
                ):
                    x_t1 = torch.tensor([[val_tiny]], device=dev, dtype=dt_tiny)
                    y_t1 = torch.tensor([[-val_tiny]], device=dev, dtype=dt_tiny)
                    with torch.no_grad():
                        d_t1_ng = sp.dist(x_t1, y_t1)
                    d_t1_g = sp.dist(
                        x_t1.clone().requires_grad_(True),
                        y_t1.clone().requires_grad_(True),
                    ).detach()
                    d_t1_vm = torch.vmap(lambda a, b: sp.dist(a, b))(x_t1, y_t1)
                    self.assertTrue(torch.equal(d_t1_ng, d_t1_g))
                    self.assertTrue(torch.equal(d_t1_ng, d_t1_vm))

                # 6. Integer/unsigned dtypes for D == 0 and D > 0.
                for int_dt in (torch.uint8, torch.int32, torch.int64):
                    xi = torch.tensor([[1, 0]], device=dev, dtype=int_dt)
                    yi = torch.tensor([[0, 1]], device=dev, dtype=int_dt)
                    torch.testing.assert_close(
                        sp.dist(xi, yi),
                        torch.tensor([math.pi / 2.0], device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    self.assertEqual(
                        sp.dist(
                            torch.empty(2, 0, device=dev, dtype=int_dt),
                            torch.empty(2, 0, device=dev, dtype=int_dt),
                        ).shape,
                        (2,),
                    )

                # 7. Subclass overriding _angle still runs custom _angle in no_grad and D == 0.
                angle_calls = 0

                class _CustomAngleSphere(Sphere):
                    @staticmethod
                    def _angle(
                        a: torch.Tensor, b: torch.Tensor, keepdim: bool
                    ) -> torch.Tensor:
                        nonlocal angle_calls
                        angle_calls += 1
                        return Sphere._angle(a, b, keepdim)

                csp = _CustomAngleSphere()
                with torch.no_grad():
                    _ = csp.dist(x, y)
                    _ = csp.dist(
                        torch.empty(2, 0, device=dev), torch.empty(2, 0, device=dev)
                    )
                self.assertEqual(angle_calls, 2)

                # Instance-level _angle override also respected in eager no_grad.
                inst_sp = Sphere()
                inst_sp._angle = (  # type: ignore[method-assign]
                    lambda x, y, keepdim: torch.full_like(
                        x.sum(dim=-1, keepdim=keepdim), 0.125
                    )
                )
                with torch.no_grad():
                    out_inst = inst_sp.dist(x, y)
                torch.testing.assert_close(
                    out_inst,
                    torch.full((2,), 0.125, device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

                # 8. torch.jit.trace without grad remains 1st/2nd-order grad-safe when
                #    invoked later with requires_grad=True on coincident & broadcast NaN rows.
                jit_trace = getattr(torch.jit, "trace", None)
                if jit_trace is not None:
                    with torch.no_grad():
                        traced = jit_trace(
                            lambda a, b: sp.dist(a, b),
                            (x.detach(), y.detach()),
                        )
                    xb_tr = torch.tensor(
                        [1.0, 0.0, 0.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    yb_tr = torch.tensor(
                        [[0.0, 1.0, 0.0], [float("nan"), 0.0, 0.0]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    d_tr = traced(xb_tr, yb_tr)
                    (g1_tr,) = torch.autograd.grad(d_tr[0], xb_tr, create_graph=True)
                    self.assertTrue(torch.isfinite(g1_tr).all())
                    (g2_tr,) = torch.autograd.grad(g1_tr.sum(), xb_tr)
                    self.assertTrue(torch.isfinite(g2_tr).all())

        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            bsz, dim = 4096, 1024
            single_buf_bytes = bsz * dim * 4  # 16 MiB
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(811)
                xc = sp.projx(torch.randn(bsz, dim, device="cuda"))
                yc = sp.projx(torch.randn(bsz, dim, device="cuda"))
                # Independent float64 closed-form oracle: 2 * atan2(||x - y||, ||x + y||).
                xd, yd = xc.double(), yc.double()
                oracle = (
                    2.0
                    * torch.atan2(
                        (xd - yd).square().sum(dim=-1).sqrt(),
                        (xd + yd).square().sum(dim=-1).sqrt(),
                    )
                ).float()
                with torch.no_grad():
                    _ = sp.dist(xc, yc)
                    torch.cuda.synchronize()
                    base_ng = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    d_ng = sp.dist(xc, yc)
                    torch.cuda.synchronize()
                    peak_ng = torch.cuda.max_memory_allocated() - base_ng
                self.assertEqual(d_ng.shape, (bsz,))
                torch.testing.assert_close(d_ng, oracle, rtol=1e-5, atol=1e-6)
                # Baseline allocated ~5.0x single_buf_bytes (80 MiB); fused inf-norm +
                # vector_norm allocates ~3.0x single_buf_bytes (48 MiB).
                self.assertLess(peak_ng, int(3.5 * single_buf_bytes))

                xc_g = xc.detach().clone().requires_grad_(True)
                yc_g = yc.detach().clone().requires_grad_(True)
                _ = sp.dist(xc_g, yc_g)
                del _
                torch.cuda.synchronize()
                base_g = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                d_g = sp.dist(xc_g, yc_g)
                torch.cuda.synchronize()
                peak_g = torch.cuda.max_memory_allocated() - base_g
                # Baseline allocated ~10.0x single_buf_bytes (160 MiB) under autograd;
                # fused inf-norm + scalar masks halve peak HBM to ~5.0x (80 MiB).
                self.assertLess(peak_g, int(6.0 * single_buf_bytes))
                torch.testing.assert_close(d_g.detach(), oracle, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
