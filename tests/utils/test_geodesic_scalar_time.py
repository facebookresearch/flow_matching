# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    geodesic,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)


class TestGeodesicScalarTime(unittest.TestCase):
    """Regression tests for 0-D scalar time evaluation and validation in geodesic()."""

    def test_scalar_time_matches_1d_slice_with_gradients_across_manifolds(self) -> None:
        cases = (
            (
                "Euclidean",
                Euclidean(),
                torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64),
                torch.tensor([[-1.0, 3.0, 2.5]], dtype=torch.float64),
            ),
            (
                "Sphere",
                Sphere(),
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
            ),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.8, 0.2]], dtype=torch.float64),
            ),
            (
                "ProductManifold",
                ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
                torch.tensor([[1.0, 0.0, 0.0, 0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0, 0.8, 0.2]], dtype=torch.float64),
            ),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, manifold, x0, x1 in cases:
                with self.subTest(device=dev, manifold=name):
                    x0_d = x0.to(dev)
                    x1_d = x1.to(dev)
                    curve = geodesic(manifold, x0_d, x1_d)

                    t0 = torch.tensor(
                        0.35, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    t1 = torch.tensor(
                        [0.35], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    p0 = curve(t0)
                    p1 = curve(t1).squeeze(-2)

                    self.assertEqual(p0.shape, x0_d.shape)
                    torch.testing.assert_close(p0, p1, rtol=0.0, atol=1e-12)

                    (g0,) = torch.autograd.grad(p0.sum(), (t0,))
                    (g1,) = torch.autograd.grad(p1.sum(), (t1,))
                    self.assertTrue(torch.isfinite(g0).all())
                    torch.testing.assert_close(g0, g1.squeeze(0), rtol=0.0, atol=1e-12)

    def test_higher_dim_time_raises_value_error(self) -> None:
        curve = geodesic(
            Euclidean(),
            torch.zeros(2, 3, dtype=torch.float32),
            torch.ones(2, 3, dtype=torch.float32),
        )
        with self.assertRaises(ValueError):
            curve(torch.zeros(2, 2, dtype=torch.float32))

    def test_mixed_precision_scalar_matches_length_one_dtype_and_gradient(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x0 = torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float16)
                x1 = torch.tensor([[40000.0, 40000.0]], device=dev, dtype=torch.float16)
                curve = geodesic(Euclidean(), x0, x1)

                t0 = torch.tensor(
                    0.5, device=dev, dtype=torch.float32, requires_grad=True
                )
                t1 = torch.tensor(
                    [0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                p0 = curve(t0)
                p1 = curve(t1).squeeze(-2)

                self.assertEqual(p0.dtype, torch.float32)
                self.assertEqual(p0.dtype, p1.dtype)
                torch.testing.assert_close(p0, p1, rtol=0.0, atol=0.0)

                (g0,) = torch.autograd.grad(p0.sum(), (t0,))
                (g1,) = torch.autograd.grad(p1.sum(), (t1,))
                self.assertTrue(torch.isfinite(g0).all())
                torch.testing.assert_close(
                    g0,
                    torch.tensor(80000.0, device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-2,
                )
                torch.testing.assert_close(g0, g1.squeeze(0), rtol=0.0, atol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_scalar_cpu_time_on_cuda_matches_cuda_time_across_manifolds(self) -> None:
        eye9 = torch.eye(3, dtype=torch.float64).reshape(1, 9)
        rot9 = torch.tensor(
            [[0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
        )
        cases = (
            (
                "Euclidean",
                Euclidean(),
                torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64),
                torch.tensor([[-1.0, 3.0, 2.5]], dtype=torch.float64),
            ),
            (
                "Sphere",
                Sphere(),
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
            ),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.8, 0.2]], dtype=torch.float64),
            ),
            ("SO3", SO3(), eye9, rot9),
            (
                "PoincareBall",
                PoincareBall(),
                torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.2, -0.1, 0.15]], dtype=torch.float64),
            ),
            (
                "ProductManifold",
                ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
                torch.tensor([[1.0, 0.0, 0.0, 0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0, 0.8, 0.2]], dtype=torch.float64),
            ),
        )
        for name, manifold, x0, x1 in cases:
            with self.subTest(manifold=name):
                x0_c = x0.cuda()
                x1_c = x1.cuda()
                curve = geodesic(manifold, x0_c, x1_c)
                t_cpu = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)
                t_cuda = torch.tensor(
                    0.35, device="cuda", dtype=torch.float64, requires_grad=True
                )
                p_cpu = curve(t_cpu)
                p_cuda = curve(t_cuda)
                self.assertEqual(p_cpu.device.type, "cuda")
                torch.testing.assert_close(p_cpu, p_cuda, rtol=0.0, atol=1e-12)
                (g_cpu,) = torch.autograd.grad(p_cpu.sum(), (t_cpu,))
                (g_cuda,) = torch.autograd.grad(p_cuda.sum(), (t_cuda,))
                self.assertEqual(g_cpu.device.type, "cpu")
                torch.testing.assert_close(g_cpu, g_cuda.cpu(), rtol=0.0, atol=1e-12)
                # Non-scalar 1-D CPU time on CUDA endpoints still fails loudly!
                with self.assertRaises(RuntimeError):
                    curve(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
