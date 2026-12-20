# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.utils.manifolds import Euclidean, FlatTorus, geodesic, Sphere


class TestManifolds(unittest.TestCase):
    def test_euclidean_operations(self) -> None:
        m = Euclidean()
        x = torch.tensor([[1.0, -2.0, 3.0], [0.5, 0.0, -1.5]], dtype=torch.float64)
        y = torch.tensor([[-1.0, 4.0, 0.0], [2.5, -3.0, 1.5]], dtype=torch.float64)
        u = m.logmap(x, y)
        torch.testing.assert_close(u, y - x)
        torch.testing.assert_close(m.expmap(x, u), y)
        torch.testing.assert_close(m.projx(x), x)
        torch.testing.assert_close(m.proju(x, u), u)

    def test_flat_torus_operations_and_seam_wrapping(self) -> None:
        m = FlatTorus()
        two_pi = 2.0 * math.pi

        raw = torch.tensor(
            [[-1.0, 0.5, two_pi + 0.3, -two_pi - 0.7]], dtype=torch.float64
        )
        proj = m.projx(raw)
        self.assertTrue((proj >= 0.0).all() and (proj < two_pi).all())
        torch.testing.assert_close(
            proj,
            torch.tensor([[two_pi - 1.0, 0.5, 0.3, two_pi - 0.7]], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        v = torch.tensor([[1.2, -3.4, 0.5, 2.0]], dtype=torch.float64)
        torch.testing.assert_close(m.proju(proj, v), v)

        x = torch.tensor([[0.1, two_pi - 0.2, 1.0]], dtype=torch.float64)
        y = torch.tensor([[two_pi - 0.3, 0.2, 2.5]], dtype=torch.float64)
        u = m.logmap(x, y)
        expected_u = torch.tensor([[-0.4, 0.4, 1.5]], dtype=torch.float64)
        torch.testing.assert_close(u, expected_u, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(m.expmap(x, u), y, rtol=1e-12, atol=1e-12)

    def test_sphere_operations_and_identities(self) -> None:
        m = Sphere()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(55)
            x = m.projx(torch.randn(12, 4, dtype=torch.float64))
            y = m.projx(torch.randn(12, 4, dtype=torch.float64))
            ambient = torch.randn(12, 4, dtype=torch.float64)

        torch.testing.assert_close(
            x.norm(dim=-1),
            torch.ones(12, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        u = m.proju(x, ambient)
        torch.testing.assert_close(
            (x * u).sum(dim=-1),
            torch.zeros(12, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(m.proju(x, u), u, rtol=1e-12, atol=1e-12)

        v_xy = m.logmap(x, y)
        torch.testing.assert_close(
            (x * v_xy).sum(dim=-1),
            torch.zeros(12, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            v_xy.norm(dim=-1), m.dist(x, y), rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(m.expmap(x, v_xy), y, rtol=1e-10, atol=1e-10)

        u_small = u / u.norm(dim=-1, keepdim=True) * 0.75
        z = m.expmap(x, u_small)
        torch.testing.assert_close(
            z.norm(dim=-1),
            torch.ones(12, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(m.logmap(x, z), u_small, rtol=1e-10, atol=1e-10)

        e1 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        e2 = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
        torch.testing.assert_close(
            m.dist(e1, e2),
            torch.tensor([math.pi / 2.0], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_geodesic_endpoints_and_closed_form_trajectories(self) -> None:
        t_grid = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)

        sphere = Sphere()
        e1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        e2 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        pts = geodesic(sphere, e1, e2)(t_grid)
        angles = t_grid * (math.pi / 2.0)
        expected = torch.stack(
            [torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1
        )
        torch.testing.assert_close(pts, expected, rtol=1e-12, atol=1e-12)

        # FlatTorus geodesic compared directly against closed-form wrapped coordinates.
        torus = FlatTorus()
        p0 = torch.tensor([6.1, 0.5], dtype=torch.float64)
        p1 = torch.tensor([0.2, 1.5], dtype=torch.float64)
        t_pts = geodesic(torus, p0, p1)(t_grid)
        delta = torch.tensor([0.2 - 6.1 + 2.0 * math.pi, 1.0], dtype=torch.float64)
        expected_torus = (p0 + t_grid[:, None] * delta) % (2.0 * math.pi)
        torch.testing.assert_close(t_pts, expected_torus, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
