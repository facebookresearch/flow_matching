# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    geodesic,
    ProductManifold,
    Sphere,
)


class _ProductConstantVelocity(ModelWrapper):
    torus_v: torch.Tensor
    euc_v: torch.Tensor

    def __init__(self, omega: float, torus_v: torch.Tensor, euc_v: torch.Tensor):
        super().__init__(torch.nn.Identity())
        self.omega = omega
        self.register_buffer("torus_v", torus_v)
        self.register_buffer("euc_v", euc_v)

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        xs, xt, xe = torch.split(x, [3, 2, 2], dim=-1)
        vs = torch.stack(
            [
                -self.omega * xs[..., 1],
                self.omega * xs[..., 0],
                torch.zeros_like(xs[..., 2]),
            ],
            dim=-1,
        )
        vt = self.torus_v.expand_as(xt)
        ve = self.euc_v.expand_as(xe)
        return torch.cat([vs, vt, ve], dim=-1)


class TestProductManifold(unittest.TestCase):
    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ProductManifold()
        with self.assertRaises(ValueError):
            ProductManifold((Sphere(),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ProductManifold(("not_a_manifold", 3))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ProductManifold((Sphere(), True))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ProductManifold((Sphere(), 3.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ProductManifold((Sphere(), 0))
        with self.assertRaises(ValueError):
            ProductManifold((Sphere(), -2))
        with self.assertRaises(ValueError):
            ProductManifold((ProductManifold((Sphere(), 3), (FlatTorus(), 2)), 4))

        product = ProductManifold((Sphere(), 3), (FlatTorus(), 2))
        self.assertEqual(product.dims, (3, 2))
        self.assertEqual(product.total_dim, 5)
        with self.assertRaises(ValueError):
            product.projx(torch.zeros(2, 4))
        with self.assertRaises(ValueError):
            product.projx(torch.tensor(1.0))
        with self.assertRaises(ValueError):
            product.expmap(torch.zeros(2, 4), torch.zeros(2, 5))
        with self.assertRaises(ValueError):
            product.expmap(torch.zeros(2, 5), torch.zeros(2, 4))

    def test_live_module_list_mutation_and_broadcast_leading_shapes(self) -> None:
        # Mutating self.manifolds must take effect immediately (no stale shadow tuple).
        p = ProductManifold((Euclidean(), 2), (Euclidean(), 1))
        p.manifolds[0] = FlatTorus()
        raw = torch.tensor([[-0.5, 7.0, -3.0]], dtype=torch.float64)
        proj = p.projx(raw)
        expected = torch.tensor(
            [[(-0.5) % (2 * math.pi), 7.0 % (2 * math.pi), -3.0]], dtype=torch.float64
        )
        torch.testing.assert_close(proj, expected, rtol=0.0, atol=1e-12)

        # Removing a factor from self.manifolds fails loud instead of silently truncating.
        del p.manifolds[1]
        with self.assertRaises(ValueError):
            p.projx(raw)

        # Broadcastable leading shapes work across mixed Sphere x Euclidean factors.
        mixed = ProductManifold((Sphere(), 3), (Euclidean(), 1))
        x = torch.tensor(
            [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 0.0, -1.0]], dtype=torch.float64
        )
        u = torch.tensor([[3.0, 4.0, 5.0, 6.0]], dtype=torch.float64)
        proj_u = mixed.proju(x, u)
        expected_u = torch.tensor(
            [[0.0, 4.0, 5.0, 6.0], [3.0, 0.0, 5.0, 6.0]], dtype=torch.float64
        )
        torch.testing.assert_close(proj_u, expected_u, rtol=0.0, atol=1e-12)

    def test_componentwise_ops_match_analytic_oracles_and_nested_products(self) -> None:
        sphere = Sphere()
        torus = FlatTorus()
        euclidean = Euclidean()
        product = ProductManifold((sphere, 3), (torus, 2), (euclidean, 2))

        # S^2: e1 -> e2 (angle pi/2); T^2: 6.1 -> 0.2 (wrap delta = 0.2 - 6.1 + 2*pi); R^2: [-1, 2] -> [3, -4]
        x = torch.tensor([[1.0, 0.0, 0.0, 6.1, 0.3, -1.0, 2.0]], dtype=torch.float64)
        y = torch.tensor([[0.0, 1.0, 0.0, 0.2, 6.0, 3.0, -4.0]], dtype=torch.float64)

        # projx & proju
        raw = torch.tensor(
            [[3.0, 4.0, 0.0, -0.5, 2 * math.pi + 1.0, 5.0, -2.0]], dtype=torch.float64
        )
        proj = product.projx(raw)
        expected_proj = torch.tensor(
            [[0.6, 0.8, 0.0, (-0.5) % (2 * math.pi), 1.0, 5.0, -2.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(proj, expected_proj, rtol=0.0, atol=1e-12)

        vec = torch.tensor([[2.0, 3.0, -1.0, 0.5, -0.4, 7.0, 8.0]], dtype=torch.float64)
        tangent = product.proju(x, vec)
        expected_tangent = torch.tensor(
            [[0.0, 3.0, -1.0, 0.5, -0.4, 7.0, 8.0]], dtype=torch.float64
        )
        torch.testing.assert_close(tangent, expected_tangent, rtol=0.0, atol=1e-12)

        # logmap & expmap closed-form oracles
        u = product.logmap(x, y)
        d_torus_0 = 0.2 - 6.1 + 2 * math.pi
        d_torus_1 = 6.0 - 0.3 - 2 * math.pi
        expected_u = torch.tensor(
            [[0.0, math.pi / 2, 0.0, d_torus_0, d_torus_1, 4.0, -6.0]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(u, expected_u, rtol=0.0, atol=1e-12)

        y_rec = product.expmap(x, u)
        torch.testing.assert_close(y_rec, y, rtol=0.0, atol=1e-12)

        # Closed-form geodesic at t = 0.5 (geodesic prepends time dimension)
        mid = geodesic(product, x, y)(torch.tensor([0.5], dtype=torch.float64))
        self.assertEqual(mid.shape, (1, 1, 7))
        expected_mid = torch.tensor(
            [
                [
                    math.cos(math.pi / 4),
                    math.sin(math.pi / 4),
                    0.0,
                    (6.1 + 0.5 * d_torus_0) % (2 * math.pi),
                    (0.3 + 0.5 * d_torus_1) % (2 * math.pi),
                    1.0,
                    -1.0,
                ]
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(mid[0], expected_mid, rtol=0.0, atol=1e-12)

        # Nested ProductManifold matches flat ProductManifold
        nested = ProductManifold(
            (ProductManifold((sphere, 3), (torus, 2)), 5), (euclidean, 2)
        )
        torch.testing.assert_close(nested.logmap(x, y), u, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(nested.expmap(x, u), y_rec, rtol=0.0, atol=1e-12)

    def test_geodesic_prob_path_vmap_jvp_and_gradients(self) -> None:
        product = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 2))
        path = GeodesicProbPath(
            manifold=product, scheduler=PolynomialConvexScheduler(n=2.0)
        )
        # Test both 2D (B, D) and 3D (B, N, D) tensor events
        for shape in ((2, 7), (2, 3, 7)):
            with self.subTest(shape=shape):
                x0 = torch.zeros(shape, dtype=torch.float64)
                x0[..., 0] = 1.0  # e1 on S^2
                x0[..., 3] = 0.2
                x0[..., 4] = 6.1
                x0[..., 5] = -1.0
                x0[..., 6] = 2.0

                x1 = torch.zeros(shape, dtype=torch.float64)
                x1[..., 1] = 1.0  # e2 on S^2
                x1[..., 3] = 1.0
                x1[..., 4] = 0.2
                x1[..., 5] = 3.0
                x1[..., 6] = -2.0

                t = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
                sample = path.sample(x_0=x0, x_1=x1, t=t)

                # Closed-form oracle: alpha(t) = t^2, d_alpha(t) = 2*t
                t_b = t.reshape((2,) + (1,) * (len(shape) - 1))
                theta = (t_b**2) * (math.pi / 2)
                d_theta = (2 * t_b) * (math.pi / 2)
                d_t4 = 0.2 - 6.1 + 2 * math.pi

                expected_xt = torch.empty(shape, dtype=torch.float64)
                expected_xt[..., 0] = torch.cos(theta).squeeze(-1)
                expected_xt[..., 1] = torch.sin(theta).squeeze(-1)
                expected_xt[..., 2] = 0.0
                expected_xt[..., 3] = (0.2 + (t_b**2) * 0.8).squeeze(-1) % (2 * math.pi)
                expected_xt[..., 4] = (6.1 + (t_b**2) * d_t4).squeeze(-1) % (
                    2 * math.pi
                )
                expected_xt[..., 5] = (-1.0 + (t_b**2) * 4.0).squeeze(-1)
                expected_xt[..., 6] = (2.0 + (t_b**2) * (-4.0)).squeeze(-1)

                expected_dx = torch.empty(shape, dtype=torch.float64)
                expected_dx[..., 0] = (-torch.sin(theta) * d_theta).squeeze(-1)
                expected_dx[..., 1] = (torch.cos(theta) * d_theta).squeeze(-1)
                expected_dx[..., 2] = 0.0
                expected_dx[..., 3] = (2 * t_b * 0.8).squeeze(-1)
                expected_dx[..., 4] = (2 * t_b * d_t4).squeeze(-1)
                expected_dx[..., 5] = (2 * t_b * 4.0).squeeze(-1)
                expected_dx[..., 6] = (2 * t_b * (-4.0)).squeeze(-1)

                torch.testing.assert_close(
                    sample.x_t, expected_xt, rtol=0.0, atol=1e-12
                )
                torch.testing.assert_close(
                    sample.dx_t, expected_dx, rtol=0.0, atol=1e-12
                )
                (grad_t,) = torch.autograd.grad(sample.dx_t.square().sum(), (t,))
                self.assertTrue(torch.isfinite(grad_t).all())

    def test_riemannian_ode_solver_analytic_trajectory_on_product_manifold(
        self,
    ) -> None:
        product = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 2))
        omega = math.pi / 2
        torus_v = torch.tensor([0.7, -0.5], dtype=torch.float64)
        euc_v = torch.tensor([1.5, -2.0], dtype=torch.float64)
        model = _ProductConstantVelocity(omega=omega, torus_v=torus_v, euc_v=euc_v)
        solver = RiemannianODESolver(manifold=product, velocity_model=model)

        x0 = torch.tensor([[1.0, 0.0, 0.0, 6.0, 0.2, 1.0, -3.0]], dtype=torch.float64)
        out = solver.sample(
            x_init=x0,
            step_size=0.05,
            method="rk4",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
        expected = torch.tensor(
            [
                [
                    math.cos(omega),
                    math.sin(omega),
                    0.0,
                    (6.0 + 0.7) % (2 * math.pi),
                    (0.2 - 0.5) % (2 * math.pi),
                    2.5,
                    -5.0,
                ]
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_parity(self) -> None:
        product = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 2))
        path = GeodesicProbPath(manifold=product, scheduler=CondOTScheduler())
        x0 = torch.tensor([[1.0, 0.0, 0.0, 6.1, 0.3, -1.0, 2.0]], dtype=torch.float32)
        x1 = torch.tensor([[0.0, 1.0, 0.0, 0.2, 6.0, 3.0, -4.0]], dtype=torch.float32)
        t = torch.tensor([0.4], dtype=torch.float32)

        cpu_s = path.sample(x_0=x0, x_1=x1, t=t)
        gpu_s = path.sample(x_0=x0.cuda(), x_1=x1.cuda(), t=t.cuda())
        self.assertEqual(gpu_s.x_t.device.type, "cuda")
        torch.testing.assert_close(gpu_s.x_t.cpu(), cpu_s.x_t, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gpu_s.dx_t.cpu(), cpu_s.dx_t, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
