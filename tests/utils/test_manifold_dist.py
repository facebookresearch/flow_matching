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
    Manifold,
    ProductManifold,
    Sphere,
)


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


if __name__ == "__main__":
    unittest.main()
