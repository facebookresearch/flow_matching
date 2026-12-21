# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import math
import unittest
from typing import Tuple

import torch
from flow_matching.path import (
    AffineProbPath,
    CondOTProbPath,
    GeodesicProbPath,
    MixtureDiscreteProbPath,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    VPScheduler,
)
from flow_matching.utils.manifolds import Euclidean, FlatTorus, Sphere


def _closed_form_schedule(
    kind: str, t: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent closed-form (alpha_t, sigma_t, d_alpha_t, d_sigma_t) oracle."""
    if kind == "cond_ot":
        return t, 1.0 - t, torch.ones_like(t), -torch.ones_like(t)
    if kind == "cosine":
        half_pi = 0.5 * math.pi
        return (
            torch.sin(half_pi * t),
            torch.cos(half_pi * t),
            half_pi * torch.cos(half_pi * t),
            -half_pi * torch.sin(half_pi * t),
        )
    if kind == "vp":
        b, big_b = 0.1, 20.0
        s = 1.0 - t
        big_t = 0.5 * (s**2) * (big_b - b) + s * b
        d_big_t = -s * (big_b - b) - b
        alpha = torch.exp(-0.5 * big_t)
        sigma = torch.sqrt(-torch.expm1(-big_t))
        return (
            alpha,
            sigma,
            -0.5 * d_big_t * alpha,
            0.5 * d_big_t * torch.exp(-big_t) / sigma,
        )
    if kind == "linear_vp":
        sigma = torch.sqrt(1.0 - t**2)
        return t, sigma, torch.ones_like(t), -t / sigma
    if kind == "poly_2":
        return t**2, 1.0 - t**2, 2.0 * t, -2.0 * t
    raise ValueError(f"Unknown scheduler kind: {kind}")


class TestAffineProbPath(unittest.TestCase):
    def setUp(self) -> None:
        rng_ctx = torch.random.fork_rng(devices=[])
        rng_ctx.__enter__()
        self.addCleanup(rng_ctx.__exit__, None, None, None)
        torch.default_generator.manual_seed(1001)

    def test_affine_prob_path_sample(self) -> None:
        scheduler = CondOTScheduler()
        affine_prob_path = AffineProbPath(scheduler)
        x_0 = torch.randn(10, 5)
        x_1 = torch.randn(10, 5)
        t = torch.randn(10)
        sample = affine_prob_path.sample(x_0, x_1, t)
        self.assertEqual(sample.x_t.shape, x_0.shape)
        self.assertEqual(sample.dx_t.shape, x_0.shape)
        self.assertTrue((sample.t == t).all())
        self.assertTrue((sample.x_0 == x_0).all())
        self.assertTrue((sample.x_1 == x_1).all())

    def test_affine_prob_path_sample_matches_closed_form_across_schedulers(
        self,
    ) -> None:
        schedulers = [
            ("cond_ot", CondOTScheduler()),
            ("cosine", CosineScheduler()),
            ("vp", VPScheduler()),
            ("linear_vp", LinearVPScheduler()),
            ("poly_2", PolynomialConvexScheduler(n=2.0)),
        ]
        shapes = [(6, 5), (4, 3, 8, 8)]
        for name, scheduler in schedulers:
            path = AffineProbPath(scheduler)
            for shape in shapes:
                with self.subTest(scheduler=name, shape=shape):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(11)
                        x_0 = torch.randn(shape, dtype=torch.float64)
                        x_1 = torch.randn(shape, dtype=torch.float64)
                        t = torch.linspace(0.1, 0.9, shape[0], dtype=torch.float64)
                    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
                    alpha_t, sigma_t, d_alpha_t, d_sigma_t = _closed_form_schedule(
                        name, t
                    )
                    view_shape = (shape[0],) + (1,) * (len(shape) - 1)
                    expected_xt = (
                        alpha_t.reshape(view_shape) * x_1
                        + sigma_t.reshape(view_shape) * x_0
                    )
                    expected_dxt = (
                        d_alpha_t.reshape(view_shape) * x_1
                        + d_sigma_t.reshape(view_shape) * x_0
                    )
                    torch.testing.assert_close(
                        sample.x_t, expected_xt, rtol=1e-12, atol=1e-12
                    )
                    torch.testing.assert_close(
                        sample.dx_t, expected_dxt, rtol=1e-12, atol=1e-12
                    )

    def test_affine_endpoints_cond_ot(self) -> None:
        path = CondOTProbPath()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            x_0 = torch.randn(5, 3, 4, dtype=torch.float64)
            x_1 = torch.randn(5, 3, 4, dtype=torch.float64)
        s0 = path.sample(x_0, x_1, torch.zeros(5, dtype=torch.float64))
        s1 = path.sample(x_0, x_1, torch.ones(5, dtype=torch.float64))
        torch.testing.assert_close(s0.x_t, x_0)
        torch.testing.assert_close(s1.x_t, x_1)
        torch.testing.assert_close(s0.dx_t, x_1 - x_0)
        torch.testing.assert_close(s1.dx_t, x_1 - x_0)

    def test_assert_sample_shape(self) -> None:
        scheduler = CondOTScheduler()
        path = AffineProbPath(scheduler)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(23)
            x_0 = torch.randn(10, 5)
            x_1 = torch.randn(10, 5)
            t = torch.randn(10)
            path.assert_sample_shape(x_0, x_1, t)

            with self.assertRaises(AssertionError):
                path.assert_sample_shape(x_0, x_1, torch.randn(5))

            with self.assertRaises(AssertionError):
                path.assert_sample_shape(x_0, x_1, torch.tensor(0.5))

            with self.assertRaises(AssertionError):
                path.assert_sample_shape(x_0, x_1, torch.randn(10, 1))

            with self.assertRaises(AssertionError):
                path.assert_sample_shape(torch.randn(9, 5), x_1, torch.randn(10))

    def test_cond_ot_prob_path_sample(self) -> None:
        cond_ot_prob_path = CondOTProbPath()
        scheduler = CondOTScheduler()
        affine_path = AffineProbPath(scheduler)
        x_0 = torch.randn(10, 5)
        x_1 = torch.randn(10, 5)
        t = torch.randn(10)
        sample1 = cond_ot_prob_path.sample(x_0, x_1, t)
        sample2 = affine_path.sample(x_0, x_1, t)
        self.assertTrue(torch.allclose(sample1.x_t, sample2.x_t))

    def test_to_velocity(self) -> None:
        path = CondOTProbPath()
        x_1 = torch.randn(10, 5, dtype=torch.float64)
        x_t = torch.randn(10, 5, dtype=torch.float64)
        t = torch.randn(10, 5, dtype=torch.float64)
        velocity = path.target_to_velocity(x_1, x_t, t)
        target = path.velocity_to_target(velocity, x_t, t)
        self.assertTrue(torch.allclose(target, x_1))

    def test_to_epsilon(self) -> None:
        path = CondOTProbPath()
        x_1 = torch.randn(10, 5, dtype=torch.float64)
        x_t = torch.randn(10, 5, dtype=torch.float64)
        t = torch.randn(10, 5, dtype=torch.float64)
        epsilon = path.target_to_epsilon(x_1, x_t, t)
        target = path.epsilon_to_target(epsilon, x_t, t)
        self.assertTrue(torch.allclose(target, x_1))

    def test_epsilson_velocity(self) -> None:
        path = CondOTProbPath()
        velocity = torch.randn(10, 5, dtype=torch.float64)
        x_t = torch.randn(10, 5, dtype=torch.float64)
        t = torch.randn(10, 5, dtype=torch.float64)

        epsilon = path.velocity_to_epsilon(velocity, x_t, t)
        v = path.epsilon_to_velocity(epsilon, x_t, t)
        self.assertTrue(torch.allclose(v, velocity))

    def test_all_six_conversions_match_independent_ground_truth(self) -> None:
        """Verify all 6 conversions against independent (x_0, x_1, dx_t) formulas across all schedulers."""
        schedulers = [
            ("cond_ot", CondOTScheduler()),
            ("cosine", CosineScheduler()),
            ("vp", VPScheduler()),
            ("linear_vp", LinearVPScheduler()),
            ("poly_2", PolynomialConvexScheduler(n=2.0)),
        ]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            x_0 = torch.randn(8, 5, dtype=torch.float64)
            x_1 = torch.randn(8, 5, dtype=torch.float64)
            t_col = torch.linspace(0.15, 0.85, 8, dtype=torch.float64).unsqueeze(-1)

        for name, scheduler in schedulers:
            with self.subTest(scheduler=name):
                path = AffineProbPath(scheduler)
                alpha_t, sigma_t, d_alpha_t, d_sigma_t = _closed_form_schedule(
                    name, t_col
                )
                x_t = alpha_t * x_1 + sigma_t * x_0
                dx_t = d_alpha_t * x_1 + d_sigma_t * x_0

                torch.testing.assert_close(
                    path.target_to_velocity(x_1=x_1, x_t=x_t, t=t_col),
                    dx_t,
                    rtol=1e-10,
                    atol=1e-10,
                )
                torch.testing.assert_close(
                    path.epsilon_to_velocity(epsilon=x_0, x_t=x_t, t=t_col),
                    dx_t,
                    rtol=1e-10,
                    atol=1e-10,
                )
                torch.testing.assert_close(
                    path.velocity_to_target(velocity=dx_t, x_t=x_t, t=t_col),
                    x_1,
                    rtol=1e-10,
                    atol=1e-10,
                )
                torch.testing.assert_close(
                    path.epsilon_to_target(epsilon=x_0, x_t=x_t, t=t_col),
                    x_1,
                    rtol=1e-10,
                    atol=1e-10,
                )
                torch.testing.assert_close(
                    path.velocity_to_epsilon(velocity=dx_t, x_t=x_t, t=t_col),
                    x_0,
                    rtol=1e-10,
                    atol=1e-10,
                )
                torch.testing.assert_close(
                    path.target_to_epsilon(x_1=x_1, x_t=x_t, t=t_col),
                    x_0,
                    rtol=1e-10,
                    atol=1e-10,
                )


class TestGeodesicProbPath(unittest.TestCase):
    def setUp(self) -> None:
        rng_ctx = torch.random.fork_rng(devices=[])
        rng_ctx.__enter__()
        self.addCleanup(rng_ctx.__exit__, None, None, None)
        torch.default_generator.manual_seed(1002)

    def test_sphere(self) -> None:
        manifold = Sphere()
        path = GeodesicProbPath(manifold=manifold, scheduler=CondOTScheduler())

        def wrap(samples: torch.Tensor) -> torch.Tensor:
            center = torch.cat(
                [torch.zeros_like(samples), torch.ones_like(samples[..., 0:1])], dim=-1
            )
            samples = (
                torch.cat([samples, torch.zeros_like(samples[..., 0:1])], dim=-1) / 2
            )
            return manifold.expmap(center, samples)

        x1 = manifold.projx(torch.rand(5, 5, dtype=torch.float64))
        x0 = torch.randn_like(x1)
        x0 = wrap(x0)
        x1 = wrap(x1)
        t = torch.rand(x0.size(0), dtype=torch.float64)

        sample = path.sample(t=t, x_0=x0, x_1=x1)

        # Check that x_t is on the sphere and dx_t lies in the tangent plane at x_t.
        self.assertTrue(
            torch.allclose(
                sample.x_t.norm(2, -1), torch.ones(x0.size(0), dtype=torch.float64)
            )
        )
        torch.testing.assert_close(
            (sample.x_t * sample.dx_t).sum(dim=-1),
            torch.zeros(x0.size(0), dtype=torch.float64),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_sphere_analytic_great_circle(self) -> None:
        """Great-circle geodesic from (cos phi, sin phi, 0) to (cos(phi+theta), sin(phi+theta), 0)."""
        manifold = Sphere()
        for n in (1.0, 2.0):
            with self.subTest(n=n):
                path = GeodesicProbPath(
                    manifold=manifold, scheduler=PolynomialConvexScheduler(n=n)
                )
                phi = torch.tensor([-0.4, 0.2, 0.9, 1.5], dtype=torch.float64)
                theta = torch.tensor([0.5, 1.1, 0.8, 1.4], dtype=torch.float64)
                t = torch.tensor([0.2, 0.4, 0.7, 0.9], dtype=torch.float64)

                x_0 = torch.stack(
                    [torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)], dim=-1
                )
                x_1 = torch.stack(
                    [
                        torch.cos(phi + theta),
                        torch.sin(phi + theta),
                        torch.zeros_like(phi),
                    ],
                    dim=-1,
                )
                sample = path.sample(x_0=x_0, x_1=x_1, t=t)

                alpha = t**n
                d_alpha = n * (t ** (n - 1.0))
                angle = phi + alpha * theta
                expected_xt = torch.stack(
                    [torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)],
                    dim=-1,
                )
                expected_dxt = torch.stack(
                    [-torch.sin(angle), torch.cos(angle), torch.zeros_like(angle)],
                    dim=-1,
                ) * (d_alpha * theta).unsqueeze(-1)

                torch.testing.assert_close(
                    sample.x_t, expected_xt, rtol=1e-10, atol=1e-10
                )
                torch.testing.assert_close(
                    sample.dx_t, expected_dxt, rtol=1e-10, atol=1e-10
                )

    def test_torus(self) -> None:
        manifold = FlatTorus()
        path = GeodesicProbPath(manifold=manifold, scheduler=CondOTScheduler())

        def wrap(samples: torch.Tensor) -> torch.Tensor:
            center = torch.zeros_like(samples)
            return manifold.expmap(center, samples)

        batch_size = 5
        coord1 = torch.rand(batch_size, dtype=torch.float64) * 4 - 2
        coord2_ = (
            torch.rand(batch_size, dtype=torch.float64)
            - torch.randint(high=2, size=(batch_size,), dtype=torch.float64) * 2
        )
        coord2 = coord2_ + (torch.floor(coord1) % 2)

        x1 = torch.stack([coord1, coord2], dim=1)
        x0 = torch.randn_like(x1)
        x0 = wrap(x0)
        x1 = wrap(x1)
        t = torch.rand(x0.size(0), dtype=torch.float64)

        sample = path.sample(t=t, x_0=x0, x_1=x1)

        self.assertTrue((sample.x_t < 2 * math.pi).all())

    def test_torus_analytic_wrap_around(self) -> None:
        manifold = FlatTorus()
        path = GeodesicProbPath(
            manifold=manifold, scheduler=PolynomialConvexScheduler(n=2.0)
        )
        # Crosses the 2*pi seam with shortest displacement +0.4.
        x_0 = torch.tensor([[6.1, 0.2], [6.2, 6.0]], dtype=torch.float64)
        delta = torch.tensor([[0.4, -0.5], [0.3, 0.6]], dtype=torch.float64)
        x_1 = (x_0 + delta) % (2.0 * math.pi)
        t = torch.tensor([0.3, 0.8], dtype=torch.float64)

        sample = path.sample(x_0=x_0, x_1=x_1, t=t)
        alpha = (t**2).unsqueeze(-1)
        d_alpha = (2.0 * t).unsqueeze(-1)
        expected_xt = (x_0 + alpha * delta) % (2.0 * math.pi)
        expected_dxt = d_alpha * delta

        torch.testing.assert_close(sample.x_t, expected_xt, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(sample.dx_t, expected_dxt, rtol=1e-10, atol=1e-10)

    def test_euclidean_analytic(self) -> None:
        path = GeodesicProbPath(
            manifold=Euclidean(), scheduler=PolynomialConvexScheduler(n=2.0)
        )
        x_0 = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]], dtype=torch.float64)
        x_1 = torch.tensor([[-1.0, 4.0, 2.5], [2.0, -1.0, 3.0]], dtype=torch.float64)
        t = torch.tensor([0.25, 0.75], dtype=torch.float64)
        sample = path.sample(x_0=x_0, x_1=x_1, t=t)
        alpha = (t**2).unsqueeze(-1)
        d_alpha = (2.0 * t).unsqueeze(-1)
        torch.testing.assert_close(
            sample.x_t, x_0 + alpha * (x_1 - x_0), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            sample.dx_t, d_alpha * (x_1 - x_0), rtol=1e-12, atol=1e-12
        )


class TestMixtureDiscreteProbPath(unittest.TestCase):
    def setUp(self) -> None:
        rng_ctx = torch.random.fork_rng(devices=[])
        rng_ctx.__enter__()
        self.addCleanup(rng_ctx.__exit__, None, None, None)
        torch.default_generator.manual_seed(1003)

    def test_requires_convex_scheduler(self) -> None:
        with self.assertRaises(AssertionError):
            MixtureDiscreteProbPath(scheduler=CosineScheduler())  # type: ignore[arg-type]
        with self.assertRaises(AssertionError):
            MixtureDiscreteProbPath(scheduler=VPScheduler())  # type: ignore[arg-type]

    def test_mixture_discrete_prob_path_sample(self) -> None:
        scheduler = CondOTScheduler()
        discrete_prob_path = MixtureDiscreteProbPath(scheduler)
        x_0 = torch.randn(10, 5)
        x_1 = torch.randn(10, 5)
        t = torch.randn(10)
        sample = discrete_prob_path.sample(x_0, x_1, t)
        self.assertEqual(sample.x_t.shape, x_0.shape)
        self.assertTrue((sample.t == t).all())
        self.assertTrue((sample.x_0 == x_0).all())
        self.assertTrue((sample.x_1 == x_1).all())

        # Test at t=0
        t = torch.zeros(10)
        sample = discrete_prob_path.sample(x_0, x_1, t)
        self.assertTrue(torch.allclose(sample.x_t, x_0))
        # Test at t=1
        t = torch.ones(10)
        sample = discrete_prob_path.sample(x_0, x_1, t)
        self.assertTrue(torch.allclose(sample.x_t, x_1))

    def test_mixture_discrete_empirical_flip_rate(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        n = 40000
        x_0 = torch.zeros(n, dtype=torch.long)
        x_1 = torch.ones(n, dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(2025)
            for t_val in (0.2, 0.5, 0.8):
                with self.subTest(t=t_val):
                    t = torch.full((n,), t_val)
                    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
                    observed = (sample.x_t == 1).float().mean().item()
                    expected = t_val**2
                    sigma = math.sqrt(expected * (1.0 - expected) / n)
                    self.assertLessEqual(abs(observed - expected), 5.0 * sigma)

    def test_mixture_discrete_independent_coordinate_draws(self) -> None:
        """Each coordinate in a sequence must flip independently, not share one coin flip."""
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        n = 32768
        x_0 = torch.zeros((n, 2), dtype=torch.long)
        x_1 = torch.ones((n, 2), dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(643)
            sample = path.sample(x_0=x_0, x_1=x_1, t=torch.full((n,), 0.5))
        joint_code = sample.x_t[:, 0] + 2 * sample.x_t[:, 1]
        probs = torch.bincount(joint_code, minlength=4).float() / n
        # All 4 joint outcomes (0,0), (1,0), (0,1), (1,1) must occur with probability 0.25.
        torch.testing.assert_close(probs, torch.full((4,), 0.25), rtol=0.0, atol=0.015)

    def test_posterior_to_velocity(self) -> None:
        scheduler = CondOTScheduler()
        discrete_prob_path = MixtureDiscreteProbPath(scheduler)
        posterior_logits = torch.randn(10, 5)
        x_t = torch.randint(0, 5, size=[10])
        t = torch.randn(10)
        x_t_one_hot = torch.nn.functional.one_hot(x_t, num_classes=5)
        velocity = discrete_prob_path.posterior_to_velocity(posterior_logits, x_t, t)
        expected_velocity = (torch.softmax(posterior_logits, dim=-1) - x_t_one_hot) / (
            1 - t
        ).unsqueeze(-1)
        self.assertTrue(torch.allclose(velocity, expected_velocity))

    def test_posterior_to_velocity_3d_and_rate_conservation(self) -> None:
        scheduler = PolynomialConvexScheduler(n=2.0)
        path = MixtureDiscreteProbPath(scheduler)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(77)
            logits = torch.randn(4, 7, 6, dtype=torch.float64)
            x_t = torch.randint(0, 6, (4, 7))
            t = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float64)

        velocity = path.posterior_to_velocity(logits, x_t, t)
        self.assertEqual(velocity.shape, (4, 7, 6))

        # CTMC generator rows must sum to 0 (probability mass conservation).
        torch.testing.assert_close(
            velocity.sum(dim=-1),
            torch.zeros(4, 7, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        # Match independent formula: (2t / (1 - t^2)) * (softmax(logits) - one_hot(x_t)).
        coeff = (2.0 * t / (1.0 - t**2)).reshape(4, 1, 1)
        expected = coeff * (
            torch.softmax(logits, dim=-1)
            - torch.nn.functional.one_hot(x_t, num_classes=6)
        )
        torch.testing.assert_close(velocity, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
