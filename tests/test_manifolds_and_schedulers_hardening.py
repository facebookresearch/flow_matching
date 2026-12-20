# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import math
import unittest

import torch

from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
)
from flow_matching.utils.manifolds import Sphere


class TestManifoldsAndSchedulersHardening(unittest.TestCase):
    def test_sphere_dist_coincident_antipodal_and_small_angle_precision(self) -> None:
        sphere = Sphere()
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(701)
                x = sphere.projx(torch.randn(512, 8, dtype=dtype))
                # Coincident points must yield exact 0.0 with zero NaNs (old acos gave ~18% NaN).
                d_self = sphere.dist(x, x)
                self.assertTrue(torch.isfinite(d_self).all())
                torch.testing.assert_close(
                    d_self, torch.zeros_like(d_self), rtol=0.0, atol=0.0
                )

                # Antipodal points must yield finite pi.
                d_anti = sphere.dist(x, -x)
                self.assertTrue(torch.isfinite(d_anti).all())
                atol = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
                torch.testing.assert_close(
                    d_anti, torch.full_like(d_anti, math.pi), rtol=0.0, atol=atol
                )

        # Small-angle precision in float32 (acos loses all digits near theta = 1e-6).
        theta = 1e-6
        x0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        y0 = torch.tensor(
            [[math.cos(theta), math.sin(theta), 0.0]], dtype=torch.float32
        )
        d_small = sphere.dist(x0, y0)
        torch.testing.assert_close(
            d_small, torch.tensor([theta], dtype=torch.float32), rtol=1e-4, atol=0.0
        )

    def test_sphere_half_precision_and_coincident_logmap_gradients(self) -> None:
        sphere = Sphere()
        # float16 and bfloat16 must not raise KeyError on Sphere.EPS
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
                y = torch.tensor([[0.0, 1.0, 0.0]], dtype=dtype)
                u = sphere.logmap(x, y)
                y_rec = sphere.expmap(x, u)
                self.assertEqual(u.dtype, dtype)
                self.assertEqual(y_rec.dtype, dtype)
                self.assertTrue(torch.isfinite(u).all())
                torch.testing.assert_close(y_rec, y, rtol=1e-2, atol=2e-2)

        # Reverse-mode Jacobian of logmap(x, y) at y == x equals proju(x, I) with zero NaNs.
        for dtype in (torch.float32, torch.float64):
            with self.subTest(grad_dtype=dtype):
                x = torch.tensor([0.6, 0.8, 0.0], dtype=dtype, requires_grad=True)
                y = x.detach().clone().requires_grad_(True)
                u = sphere.logmap(x, y)
                torch.testing.assert_close(u, torch.zeros_like(u), rtol=0.0, atol=0.0)
                # Differentiate each component of u w.r.t. x and y
                jac_y = torch.stack(
                    [
                        torch.autograd.grad(u[i], y, retain_graph=True)[0]
                        for i in range(3)
                    ]
                )
                jac_x = torch.stack(
                    [
                        torch.autograd.grad(u[i], x, retain_graph=True)[0]
                        for i in range(3)
                    ]
                )
                expected_proj = torch.eye(3, dtype=dtype) - torch.outer(
                    x.detach(), x.detach()
                )
                self.assertTrue(torch.isfinite(jac_y).all())
                self.assertTrue(torch.isfinite(jac_x).all())
                torch.testing.assert_close(jac_y, expected_proj, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(jac_x, -expected_proj, rtol=1e-6, atol=1e-6)

                # Sphere.dist backward at coincident and antipodal points stays finite
                d_self = sphere.dist(x, y)
                gx_s, gy_s = torch.autograd.grad(d_self, (x, y))
                self.assertTrue(torch.isfinite(gx_s).all())
                self.assertTrue(torch.isfinite(gy_s).all())

    def test_sphere_distance_and_logmap_promote_coordinates(self) -> None:
        sphere = Sphere()
        axes = torch.tensor([[1, 0], [0, 1]])
        other = torch.tensor([[0, 1], [0, -1]])
        torch.testing.assert_close(
            sphere.dist(axes, other),
            torch.tensor([math.pi / 2, math.pi]),
            rtol=0.0,
            atol=1e-6,
        )
        for left, right in (
            (torch.float32, torch.float64),
            (torch.float64, torch.float32),
        ):
            with self.subTest(left=left, right=right):
                x = torch.tensor([[1.0, 0.0]], dtype=left)
                y = torch.tensor([[0.0, 1.0]], dtype=right)
                torch.testing.assert_close(
                    sphere.dist(x, y),
                    torch.tensor([math.pi / 2], dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-14,
                )
                torch.testing.assert_close(
                    sphere.logmap(x, y),
                    torch.tensor([[0.0, math.pi / 2]], dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-14,
                )

    def test_sphere_logmap_and_geodesic_path_near_antipodes(self) -> None:
        sphere = Sphere()
        path = GeodesicProbPath(manifold=sphere, scheduler=CondOTScheduler())
        cases = [
            (torch.float64, 1e-7, 1e-8),
            (torch.float32, 1e-4, 1e-3),
            (torch.float16, 5e-3, 2e-2),
            (torch.bfloat16, 5e-3, 3e-2),
        ]
        for dtype, delta, tol in cases:
            with self.subTest(dtype=dtype, delta=delta):
                x = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
                y = sphere.projx(
                    torch.tensor(
                        [[-math.cos(delta), math.sin(delta), 0.0]], dtype=dtype
                    )
                )
                u = sphere.logmap(x, y)
                self.assertTrue(torch.isfinite(u).all())
                torch.testing.assert_close(
                    u.norm(dim=-1),
                    torch.tensor([math.pi - delta], dtype=dtype),
                    rtol=0.0,
                    atol=tol,
                )
                y_rec = sphere.expmap(x, u)
                self.assertLess((y_rec - y).norm().item(), tol)

                # GeodesicProbPath at t=1 must arrive at y (not the opposite pole)
                sample = path.sample(x_0=x, x_1=y, t=torch.tensor([1.0], dtype=dtype))
                self.assertLess((sample.x_t - y).norm().item(), tol)

    def test_cosine_scheduler_exact_zero_at_t_one(self) -> None:
        sched = CosineScheduler()
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                t = torch.tensor([0.0, 0.5, 1.0], dtype=dtype)
                out = sched(t)
                self.assertEqual(out.sigma_t[2].item(), 0.0)
                self.assertGreaterEqual(out.sigma_t[2].item(), 0.0)
                self.assertEqual(out.d_alpha_t[2].item(), 0.0)
                self.assertEqual(out.alpha_t[0].item(), 0.0)
                self.assertEqual(out.alpha_t[2].item(), 1.0)
                self.assertEqual(out.sigma_t[0].item(), 1.0)

    def test_linear_vp_scheduler_snr_inverse_overflow_and_gradients(self) -> None:
        sched = LinearVPScheduler()
        cases = [
            (torch.float16, [0.0, 1.0, 60000.0, float("inf")]),
            (torch.float32, [0.0, 1.0, 1e20, 1e38, float("inf")]),
            (torch.float64, [0.0, 1.0, 1e150, 1e300, float("inf")]),
        ]
        for dtype, vals in cases:
            with self.subTest(dtype=dtype):
                snr = torch.tensor(vals, dtype=dtype, requires_grad=True)
                t = sched.snr_inverse(snr)
                self.assertTrue(torch.isfinite(t).all())
                self.assertEqual(t[0].item(), 0.0)
                self.assertEqual(t[-1].item(), 1.0)
                self.assertEqual(t[-2].item(), 1.0)
                atol = 1e-3 if dtype == torch.float16 else 1e-6
                torch.testing.assert_close(
                    t[1],
                    torch.tensor(1.0 / math.sqrt(2.0), dtype=dtype),
                    rtol=0.0,
                    atol=atol,
                )
                # Finite gradient at interior points even when +inf is in the same batch
                (grad,) = torch.autograd.grad(t[0] + t[1], (snr,))
                self.assertTrue(torch.isfinite(grad[:2]).all())
                torch.testing.assert_close(
                    grad[0], torch.tensor(1.0, dtype=dtype), rtol=0.0, atol=atol
                )
                torch.testing.assert_close(
                    grad[1],
                    torch.tensor(2.0 ** (-1.5), dtype=dtype),
                    rtol=0.0,
                    atol=atol,
                )

    def test_public_package_all_exports_resolve(self) -> None:
        for mod_name in (
            "flow_matching.loss",
            "flow_matching.path",
            "flow_matching.path.scheduler",
            "flow_matching.solver",
            "flow_matching.utils",
            "flow_matching.utils.manifolds",
        ):
            mod = importlib.import_module(mod_name)
            for sym in getattr(mod, "__all__", []):
                self.assertTrue(
                    hasattr(mod, sym), f"{mod_name}.__all__ exports missing {sym!r}"
                )


if __name__ == "__main__":
    unittest.main()
