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
    Scheduler,
    SchedulerOutput,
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


_COMPILED_REASSIGN_PATH: AffineProbPath = AffineProbPath(LinearVPScheduler())


def _compiled_v2t_global(
    v: torch.Tensor, x: torch.Tensor, tm: torch.Tensor
) -> torch.Tensor:
    return _COMPILED_REASSIGN_PATH.velocity_to_target(v, x, tm)


class TestAffineProbPathR3Endpoints(unittest.TestCase):
    def test_r3_removable_endpoint_singularities_and_fp16_conversions(self) -> None:
        """Verify exact endpoint limits and sibling-grad isolation in velocity_to_target, velocity_to_epsilon, sample, and fp16 conversions."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, sched in (
                ("vp_default", VPScheduler()),
                ("vp_zero_bmin", VPScheduler(0.0, 20.0)),
                ("linear_vp", LinearVPScheduler()),
            ):
                with self.subTest(device=dev, case="v2t_t1", sched=name):
                    path = AffineProbPath(sched)
                    t = torch.tensor(
                        [0.5, 1.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x_t = torch.tensor(
                        [[1.25, -0.5], [2.0, 3.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    v = torch.tensor(
                        [[0.75, 0.25], [1.5, -2.5]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x1 = path.velocity_to_target(v, x_t, t)
                    torch.testing.assert_close(x1[1], x_t[1], rtol=1e-12, atol=1e-12)
                    gt, gx, gv = torch.autograd.grad(x1[0].sum(), (t, x_t, v))
                    self.assertTrue(torch.isfinite(gt).all())
                    self.assertEqual(gt[1].item(), 0.0)
                    self.assertTrue(torch.isfinite(gx).all())
                    self.assertTrue(torch.isfinite(gv).all())

            for n_val in (0.5, 1.0, 2.0):
                with self.subTest(device=dev, case="v2e_t0", n=n_val):
                    path = AffineProbPath(PolynomialConvexScheduler(n_val))
                    t = torch.tensor(
                        [0.0, 0.5],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x_t = torch.tensor(
                        [[1.25, -0.5], [2.0, 3.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    v = torch.tensor(
                        [[0.75, 0.25], [1.5, -2.5]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    eps = path.velocity_to_epsilon(v, x_t, t)
                    torch.testing.assert_close(eps[0], x_t[0], rtol=1e-12, atol=1e-12)
                    gt, gx, gv = torch.autograd.grad(eps[1].sum(), (t, x_t, v))
                    self.assertTrue(torch.isfinite(gt).all())
                    self.assertEqual(gt[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(gx).all())
                    self.assertTrue(torch.isfinite(gv).all())

            with self.subTest(device=dev, case="sample_coincident_and_zero_endpoint"):
                x = torch.tensor([[1.0, -2.0], [3.0, 4.0]], device=dev)
                s_poly = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    x, x, torch.tensor([0.0, 0.5], device=dev)
                )
                torch.testing.assert_close(
                    s_poly.dx_t, torch.zeros_like(x), rtol=0.0, atol=0.0
                )
                s_lvp = AffineProbPath(LinearVPScheduler()).sample(
                    torch.zeros_like(x), x, torch.tensor([0.5, 1.0], device=dev)
                )
                torch.testing.assert_close(s_lvp.dx_t[1], x[1], rtol=1e-6, atol=1e-6)

            with self.subTest(device=dev, case="fp16_factored_t2e"):
                # At t = 1 - 2^-10, x_1 = 256 and x_t = 256 - 0.125: old (1/sigma)*x_t
                # overflows fp16 (1024 * 256 > 65504 -> inf - inf = NaN), while factored
                # (x_t - alpha_t * x_1) / sigma_t stays finite and accurate.
                path_ot = CondOTProbPath()
                t16 = torch.tensor([1.0 - 2.0**-10], device=dev, dtype=torch.float16)
                x1 = torch.tensor([[256.0, -256.0]], device=dev, dtype=torch.float16)
                x_t = torch.tensor(
                    [[255.875, -255.875]], device=dev, dtype=torch.float16
                )
                eps_hat = path_ot.target_to_epsilon(x1, x_t, t16)
                self.assertEqual(eps_hat.dtype, torch.float16)
                self.assertTrue(torch.isfinite(eps_hat).all())
                torch.testing.assert_close(
                    eps_hat.float(),
                    torch.tensor([[128.0, -128.0]], device=dev),
                    rtol=5e-2,
                    atol=5e-2,
                )

            # 5. Unselected endpoint grads and exact removable slopes at t = 1
            with self.subTest(device=dev, case="unselected_zeros_and_exact_t1_slopes"):
                t3 = torch.tensor(
                    [0.0, 0.5, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                v3 = torch.ones((3, 1), device=dev, dtype=torch.float64)
                x3 = torch.zeros_like(v3)
                for sc in (CondOTScheduler(), PolynomialConvexScheduler(1.0)):
                    out_v2t = AffineProbPath(sc).velocity_to_target(v3, x3, t3)
                    (gt3,) = torch.autograd.grad(out_v2t[1].sum(), (t3,))
                    torch.testing.assert_close(
                        gt3,
                        torch.tensor([0.0, -1.0, 0.0], device=dev, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                out_v2e = AffineProbPath(VPScheduler(0.0, 20.0)).velocity_to_epsilon(
                    v3, x3, t3
                )
                (gt3_e,) = torch.autograd.grad(out_v2e[1].sum(), (t3,))
                self.assertEqual(gt3_e[2].item(), 0.0)
                self.assertTrue(torch.isfinite(gt3_e).all())

                for sc_s, expected_slope in (
                    (VPScheduler(0.0, 20.0), -1.0),
                    (LinearVPScheduler(), -2.0),
                    (VPScheduler(0.1, 20.0), -2.0),
                ):
                    t_s = torch.tensor(
                        [1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_s = AffineProbPath(sc_s).velocity_to_target(
                        torch.ones((1, 1), device=dev, dtype=torch.float64),
                        torch.zeros((1, 1), device=dev, dtype=torch.float64),
                        t_s,
                    )
                    (g_slope,) = torch.autograd.grad(out_s.sum(), (t_s,))
                    torch.testing.assert_close(
                        g_slope.item(), expected_slope, rtol=1e-10, atol=1e-10
                    )

                # Poly(0.5) sample() at t=0 for unequal pairs gives exact signed +-inf (not NaN)
                s_un = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.tensor([[0.0], [1.0], [2.0]], device=dev),
                    torch.tensor([[1.0], [2.0], [1.0]], device=dev),
                    torch.zeros(3, device=dev),
                )
                self.assertTrue(torch.isposinf(s_un.dx_t[0]).all())
                self.assertTrue(torch.isposinf(s_un.dx_t[1]).all())
                self.assertTrue(torch.isneginf(s_un.dx_t[2]).all())

            # 6. CondOT complex64/bool sample, Poly(0.5) uint8 t=0 signs, and VP(0, 360) fp32 sinhc without overflow
            with self.subTest(device=dev, case="condot_complex_bool_uint8_and_vp360"):
                c_s = CondOTProbPath().sample(
                    torch.tensor(
                        [[1.0 + 0j, 0.0 + 0j]], device=dev, dtype=torch.complex64
                    ),
                    torch.tensor(
                        [[0.0 + 0j, 1.0 + 0j]], device=dev, dtype=torch.complex64
                    ),
                    torch.tensor([0.5], device=dev),
                )
                torch.testing.assert_close(
                    c_s.dx_t,
                    torch.tensor(
                        [[-1.0 + 0j, 1.0 + 0j]], device=dev, dtype=torch.complex64
                    ),
                )
                b_s = CondOTProbPath().sample(
                    torch.tensor([[True, False]], device=dev),
                    torch.tensor([[False, True]], device=dev),
                    torch.tensor([0.5], device=dev),
                )
                self.assertTrue(torch.isfinite(b_s.dx_t).all())
                u8_s = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.tensor([[1, 0]], device=dev, dtype=torch.uint8),
                    torch.tensor([[0, 1]], device=dev, dtype=torch.uint8),
                    torch.zeros(1, device=dev),
                )
                self.assertTrue(torch.isneginf(u8_s.dx_t[0, 0]))
                self.assertTrue(torch.isposinf(u8_s.dx_t[0, 1]))
                for b_big in (360.0, 375.0):
                    vp_big = AffineProbPath(VPScheduler(0.0, b_big)).velocity_to_target(
                        torch.ones((1, 1), device=dev, dtype=torch.float32),
                        torch.zeros((1, 1), device=dev, dtype=torch.float32),
                        torch.zeros(1, device=dev, dtype=torch.float32),
                    )
                    self.assertTrue(torch.isfinite(vp_big).all())
                    u_ex = 0.25 * b_big
                    torch.testing.assert_close(
                        vp_big.item(), math.sinh(u_ex) / u_ex, rtol=1e-5, atol=0.0
                    )
                vp_ext = AffineProbPath(VPScheduler(0.0, 20.0)).velocity_to_target(
                    torch.ones((1, 1), device=dev, dtype=torch.float64),
                    torch.zeros((1, 1), device=dev, dtype=torch.float64),
                    torch.tensor([1.5], device=dev, dtype=torch.float64),
                )
                self.assertLess(vp_ext.item(), 0.0)

            # 7. Poly(0.5) v2t at t=0, LinearVP/VP(b>0) v2e unselected t=1 grad, _combine fp16/mixed dtypes,
            #    epsilon_to_target fp16, and custom scheduler hitting rem_sing == True
            with self.subTest(
                device=dev,
                case="poly05_v2t_lvp_vp_v2e_half_combine_and_custom_rem_sing",
            ):
                from flow_matching.path.scheduler import Scheduler, SchedulerOutput

                # (a) Poly(0.5) velocity_to_target at t = 0 returns exact x_t (not NaN)
                t_p0 = torch.tensor(
                    [0.0, 0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                x_p0 = torch.tensor([[1.0], [2.0]], device=dev, dtype=torch.float64)
                v_p0 = torch.tensor([[0.5], [1.5]], device=dev, dtype=torch.float64)
                out_p0 = AffineProbPath(
                    PolynomialConvexScheduler(0.5)
                ).velocity_to_target(v_p0, x_p0, t_p0)
                torch.testing.assert_close(out_p0[0], x_p0[0], rtol=1e-12, atol=1e-12)
                (gt_p0,) = torch.autograd.grad(out_p0[1].sum(), (t_p0,))
                self.assertEqual(gt_p0[0].item(), 0.0)
                self.assertTrue(torch.isfinite(gt_p0).all())

                # (b) LinearVP & VP(0.1, 20) velocity_to_epsilon unselected t=1 does not leak NaN
                for sc_e in (LinearVPScheduler(), VPScheduler(0.1, 20.0)):
                    t_e1 = torch.tensor(
                        [0.5, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    eps_e1 = AffineProbPath(sc_e).velocity_to_epsilon(
                        torch.tensor([[1.5], [2.5]], device=dev, dtype=torch.float64),
                        torch.tensor([[2.0], [3.0]], device=dev, dtype=torch.float64),
                        t_e1,
                    )
                    (gt_e1,) = torch.autograd.grad(eps_e1[0].sum(), (t_e1,))
                    self.assertEqual(gt_e1[1].item(), 0.0)
                    self.assertTrue(torch.isfinite(gt_e1).all())

                # (c) _combine fp16 promotion (target_to_velocity), epsilon_to_target fp16,
                #     and mixed fp16+bf16 / fp16+int64 dtype paths
                t16_c = torch.tensor([1.0 - 2.0**-10], device=dev, dtype=torch.float16)
                x1_c = torch.tensor([[256.0, -256.0]], device=dev, dtype=torch.float16)
                xt_c = torch.tensor(
                    [[255.875, -255.875]], device=dev, dtype=torch.float16
                )
                v_hat = CondOTProbPath().target_to_velocity(x1_c, xt_c, t16_c)
                self.assertEqual(v_hat.dtype, torch.float16)
                torch.testing.assert_close(
                    v_hat.float(),
                    torch.tensor([[128.0, -128.0]], device=dev),
                    rtol=5e-2,
                    atol=5e-2,
                )
                t16_0 = torch.tensor([2.0**-10], device=dev, dtype=torch.float16)
                x1_e = CondOTProbPath().epsilon_to_target(x1_c, xt_c, t16_0)
                self.assertEqual(x1_e.dtype, torch.float16)
                self.assertTrue(torch.isfinite(x1_e).all())
                v_mix = CondOTProbPath().target_to_velocity(
                    x1_c.to(dtype=torch.bfloat16), xt_c, t16_c
                )
                self.assertEqual(v_mix.dtype, torch.float32)
                v_int = CondOTProbPath().target_to_velocity(
                    torch.tensor([[1, 2]], device=dev, dtype=torch.int64),
                    xt_c,
                    torch.tensor([0.5], device=dev, dtype=torch.float16),
                )
                self.assertEqual(v_int.dtype, torch.float16)

                # (d) Custom scheduler hitting general rem_sing == True in both v2t & v2e
                class _CustomSqrtSched(Scheduler):
                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        a = torch.sqrt(t)
                        s = torch.sqrt(1.0 - t)
                        return SchedulerOutput(
                            alpha_t=a,
                            sigma_t=s,
                            d_alpha_t=0.5 / a,
                            d_sigma_t=-0.5 / s,
                        )

                    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                        s2 = snr * snr
                        return s2 / (1.0 + s2)

                p_cust = AffineProbPath(_CustomSqrtSched())
                x_c1 = torch.tensor([[3.0, -1.0]], device=dev, dtype=torch.float64)
                v_c1 = torch.tensor([[0.5, 0.5]], device=dev, dtype=torch.float64)
                torch.testing.assert_close(
                    p_cust.velocity_to_target(
                        v_c1, x_c1, torch.tensor([1.0], device=dev, dtype=torch.float64)
                    ),
                    x_c1,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    p_cust.velocity_to_epsilon(
                        v_c1, x_c1, torch.tensor([0.0], device=dev, dtype=torch.float64)
                    ),
                    x_c1,
                    rtol=1e-12,
                    atol=1e-12,
                )

            # 8. Poly(4e-8) t=0.4 & Poly(0.25) t=1-2^-24 v2t residual, and VP(0.1, 500/4000) v2e alpha cancellation
            with self.subTest(
                device=dev, case="poly_small_n_near1_v2t_and_vp_large_B_v2e"
            ):
                p_tiny_n = AffineProbPath(PolynomialConvexScheduler(4e-8))
                v2t_tiny = p_tiny_n.velocity_to_target(
                    torch.ones((1, 1), device=dev, dtype=torch.float32),
                    torch.zeros((1, 1), device=dev, dtype=torch.float32),
                    torch.tensor([0.4], device=dev, dtype=torch.float32),
                )
                expected_tiny = 0.4 * math.expm1(-4e-8 * math.log(0.4)) / 4e-8
                torch.testing.assert_close(
                    v2t_tiny.item(), expected_tiny, rtol=1e-4, atol=0.0
                )
                t_pred = 1.0 - 2.0**-24
                v2t_near1 = AffineProbPath(
                    PolynomialConvexScheduler(0.25)
                ).velocity_to_target(
                    torch.full(
                        (1, 1), 1.0 / (1.0 - t_pred), device=dev, dtype=torch.float32
                    ),
                    torch.zeros((1, 1), device=dev, dtype=torch.float32),
                    torch.tensor([t_pred], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(v2t_near1.item(), 1.0, rtol=1e-4, atol=0.0)
                for big_b, dt_b, exp_b in (
                    (500.0, torch.float32, 0.996),
                    (4000.0, torch.float64, 0.9995),
                ):
                    eps_big = AffineProbPath(
                        VPScheduler(0.1, big_b)
                    ).velocity_to_epsilon(
                        torch.ones((1, 1), device=dev, dtype=dt_b),
                        torch.ones((1, 1), device=dev, dtype=dt_b),
                        torch.zeros(1, device=dev, dtype=dt_b),
                    )
                    self.assertTrue(torch.isfinite(eps_big).all())
                    torch.testing.assert_close(
                        eps_big.item(), exp_b, rtol=1e-5, atol=1e-5
                    )

            # 9. VP(0, 20) complex64 t in v2t, Poly(0.5) NaN/inf sample at t=0, and Poly(0.01) tiny t>0 sibling grad
            with self.subTest(device=dev, case="vp0_complex_and_poly_nan_inf_sample"):
                c_out = AffineProbPath(VPScheduler(0.0, 20.0)).velocity_to_target(
                    torch.ones((1, 2), device=dev, dtype=torch.complex64),
                    torch.zeros((1, 2), device=dev, dtype=torch.complex64),
                    torch.tensor([0.5 + 0.1j], device=dev, dtype=torch.complex64),
                )
                self.assertEqual(c_out.dtype, torch.complex64)
                self.assertTrue(torch.isfinite(c_out).all())

                nan_s = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.tensor([[float("nan"), float("inf"), 1.0]], device=dev),
                    torch.tensor([[1.0, float("inf"), float("nan")]], device=dev),
                    torch.tensor([0.0], device=dev),
                )
                self.assertTrue(torch.isnan(nan_s.dx_t).all())

                t_ov = torch.tensor(
                    [0.0, 0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                s_ov = AffineProbPath(PolynomialConvexScheduler(0.01)).sample(
                    torch.zeros((2, 1), device=dev, dtype=torch.float32),
                    torch.ones((2, 1), device=dev, dtype=torch.float32),
                    t_ov,
                )
                (gt_ov,) = torch.autograd.grad(s_ov.dx_t[1].sum(), (t_ov,))
                self.assertEqual(gt_ov[0].item(), 0.0)
                self.assertTrue(torch.isfinite(gt_ov).all())

    def test_r3_bool_factored_fp16_poly_declining_vp_and_linear_vp_grad(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Bool x_t in target_to_epsilon and epsilon_to_target (r5019085367)
            with self.subTest(device=dev, case="bool_xt_factored_conversions"):
                p_ot = AffineProbPath(CondOTScheduler())
                xb = torch.tensor([[True, False]], device=dev)
                yb = ~xb
                tb = torch.tensor([0.5], device=dev)
                exp_bb = torch.tensor([[2.0, -1.0]], device=dev)
                torch.testing.assert_close(
                    p_ot.target_to_epsilon(yb, xb, tb), exp_bb, rtol=0.0, atol=1e-6
                )
                torch.testing.assert_close(
                    p_ot.epsilon_to_target(yb, xb, tb), exp_bb, rtol=0.0, atol=1e-6
                )
                torch.testing.assert_close(
                    p_ot.target_to_epsilon(xb.float(), xb, tb),
                    torch.tensor([[1.0, 0.0]], device=dev),
                    rtol=0.0,
                    atol=1e-6,
                )

            # 2. Positive small FP16 t with Poly(n<1) sample() (r5019085872)
            with self.subTest(device=dev, case="fp16_positive_small_t_poly_sample"):
                s25 = AffineProbPath(PolynomialConvexScheduler(0.25)).sample(
                    torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float16),
                    torch.tensor([[0.5, 1.5]], device=dev, dtype=torch.float16),
                    torch.tensor([2.0**-24], device=dev, dtype=torch.float16),
                )
                torch.testing.assert_close(
                    s25.dx_t,
                    torch.tensor([[32768.0, 32768.0]], device=dev, dtype=torch.float16),
                    rtol=1e-3,
                    atol=0.0,
                )
                t30 = torch.tensor(
                    [2.0**-24, 0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                s30 = AffineProbPath(PolynomialConvexScheduler(0.3)).sample(
                    torch.zeros((2, 1), device=dev, dtype=torch.float16),
                    torch.full((2, 1), 0.25, device=dev, dtype=torch.float16),
                    t30,
                )
                exp_dx30 = 0.25 * 0.3 * ((2.0**-24) ** (-0.7))
                torch.testing.assert_close(
                    s30.dx_t[0].float().item(), exp_dx30, rtol=1e-2, atol=0.0
                )
                (gt30,) = torch.autograd.grad(s30.dx_t[1].sum(), (t30,))
                self.assertEqual(gt30[0].item(), 0.0)

                t50 = torch.tensor(
                    [2.0**-24, 0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                s50 = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.zeros((2, 1), device=dev, dtype=torch.float16),
                    torch.ones((2, 1), device=dev, dtype=torch.float16),
                    t50,
                )
                (gt50,) = torch.autograd.grad(s50.dx_t[1].sum(), (t50,))
                self.assertEqual(gt50[0].item(), 0.0)

                # Mixed half + float64 keeps float64 precision (fp32 is floor, not ceiling)
                t64 = torch.tensor([0.25 + 1e-12], device=dev, dtype=torch.float64)
                s_mix64 = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.float16),
                    torch.ones((1, 1), device=dev, dtype=torch.float64),
                    t64,
                )
                self.assertEqual(s_mix64.dx_t.dtype, torch.float64)
                torch.testing.assert_close(
                    s_mix64.dx_t.item(),
                    0.5 * ((0.25 + 1e-12) ** (-0.5)),
                    rtol=1e-12,
                    atol=1e-12,
                )

            # 3. Declining VP & tiny beta_min cancellation-free beta(t) (r5019126826)
            with self.subTest(device=dev, case="vp_declining_and_tiny_betamin"):
                p_dec = AffineProbPath(VPScheduler(beta_min=1.0, beta_max=0.0))
                t_d = torch.tensor(
                    [2.0**-26, 0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                x_d = torch.zeros((2, 1), device=dev, dtype=torch.float32)
                v_d = torch.full((2, 1), 2.0**-26, device=dev, dtype=torch.float32)
                tgt_d = p_dec.velocity_to_target(v_d, x_d, t_d)
                eps_d = p_dec.velocity_to_epsilon(v_d, x_d, t_d)
                torch.testing.assert_close(
                    tgt_d[0].item(), 1.010449, rtol=1e-4, atol=1e-4
                )
                torch.testing.assert_close(
                    eps_d[0].item(), -1.254543, rtol=1e-4, atol=1e-4
                )
                (gt_td,) = torch.autograd.grad(
                    tgt_d[1].sum(), (t_d,), retain_graph=True
                )
                (gt_ed,) = torch.autograd.grad(eps_d[1].sum(), (t_d,))
                self.assertEqual(gt_td[0].item(), 0.0)
                self.assertEqual(gt_ed[0].item(), 0.0)

                p_bf = AffineProbPath(VPScheduler(beta_min=20.0, beta_max=0.1))
                eps_bf = p_bf.velocity_to_epsilon(
                    torch.ones((1, 1), device=dev, dtype=torch.bfloat16),
                    torch.zeros((1, 1), device=dev, dtype=torch.bfloat16),
                    torch.tensor([0.01], device=dev, dtype=torch.bfloat16),
                )
                torch.testing.assert_close(
                    eps_bf.float().item(), -6.68447, rtol=1e-2, atol=0.05
                )

                p_tiny = AffineProbPath(VPScheduler(beta_min=1e-8, beta_max=20.0))
                eps_tiny = p_tiny.velocity_to_epsilon(
                    torch.ones((1, 1), device=dev, dtype=torch.float16),
                    torch.full((1, 1), 2.0, device=dev, dtype=torch.float16),
                    torch.tensor([1.0], device=dev, dtype=torch.float16),
                )
                self.assertEqual(eps_tiny.item(), 0.0)

            # 4. LinearVP velocity_to_target half-precision grad precision & scaling (r5019127405)
            with self.subTest(device=dev, case="linear_vp_half_grad_precision"):
                p_lvp = AffineProbPath(LinearVPScheduler())
                t_bf = torch.tensor(
                    [2.0**-10], device=dev, dtype=torch.bfloat16, requires_grad=True
                )
                out_bf = p_lvp.velocity_to_target(
                    torch.ones((1, 1), device=dev, dtype=torch.bfloat16),
                    torch.zeros((1, 1), device=dev, dtype=torch.bfloat16),
                    t_bf,
                )
                (g_bf,) = torch.autograd.grad(out_bf.sum(), (t_bf,))
                torch.testing.assert_close(
                    g_bf.float().item(), -2.0 * (2.0**-10), rtol=1e-2, atol=0.0
                )

                t_fp = torch.tensor(
                    [0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                out_fp = p_lvp.velocity_to_target(
                    torch.ones((1, 1), device=dev, dtype=torch.float16),
                    torch.zeros((1, 1), device=dev, dtype=torch.float16),
                    t_fp,
                )
                (g_fp,) = torch.autograd.grad(
                    out_fp,
                    (t_fp,),
                    grad_outputs=torch.full_like(out_fp, 49152.0),
                )
                torch.testing.assert_close(
                    g_fp.float().item(), -49152.0, rtol=1e-3, atol=0.0
                )

            # 5. Built-in subclasses (exact grad), overriding subclass negative control,
            #    scheduler reassignment, and legacy pickle __setstate__ compatibility
            with self.subTest(
                device=dev, case="builtin_scheduler_subclasses_and_pickle"
            ):
                import pickle

                class _SubLinearVP(LinearVPScheduler):
                    pass

                class _SubVP(VPScheduler):
                    pass

                class _OverridingLinearVP(LinearVPScheduler):
                    def __call__(self, t: torch.Tensor):
                        return CondOTScheduler()(t)

                x_s = torch.tensor([[0.7]], device=dev, dtype=torch.float64)
                u_s = torch.tensor([[-1.3]], device=dev, dtype=torch.float64)
                for base_s, sub_s in (
                    (LinearVPScheduler(), _SubLinearVP()),
                    (VPScheduler(0.1, 20.0), _SubVP(0.1, 20.0)),
                ):
                    t_b = torch.tensor(
                        [1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    t_sub = torch.tensor(
                        [1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    y_b = AffineProbPath(base_s).velocity_to_target(u_s, x_s, t_b)
                    y_sub = AffineProbPath(sub_s).velocity_to_target(u_s, x_s, t_sub)
                    (gb,) = torch.autograd.grad(y_b.sum(), (t_b,))
                    (gsub,) = torch.autograd.grad(y_sub.sum(), (t_sub,))
                    torch.testing.assert_close(y_sub, y_b, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(gsub, gb, rtol=0.0, atol=1e-12)

                # Negative control: overriding __call__ uses actual schedule, NOT LinearVP closed form
                t_ov = torch.tensor([0.5], device=dev, dtype=torch.float64)
                y_ov = AffineProbPath(_OverridingLinearVP()).velocity_to_target(
                    u_s, x_s, t_ov
                )
                y_ot = AffineProbPath(CondOTScheduler()).velocity_to_target(
                    u_s, x_s, t_ov
                )
                torch.testing.assert_close(y_ov, y_ot, rtol=0.0, atol=1e-12)

                # Scheduler reassignment & legacy pickle without _builtin_scheduler_kind
                p_re = AffineProbPath(CondOTScheduler())
                p_re.scheduler = LinearVPScheduler()
                t_r = torch.tensor(
                    [1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                y_r = p_re.velocity_to_target(u_s, x_s, t_r)
                (gr,) = torch.autograd.grad(y_r.sum(), (t_r,))
                torch.testing.assert_close(gr.item(), 3.3, rtol=0.0, atol=1e-12)

                p_pkl = pickle.loads(pickle.dumps(p_re))
                p_pkl.__setstate__({"scheduler": VPScheduler(0.1, 20.0)})
                self.assertEqual(p_pkl._builtin_scheduler_kind, "vp")

                # CondOT subclasses (plain and with unrelated n=3.0 attribute) use n=1.0
                class _SubCondOT(CondOTScheduler):
                    pass

                class _SubCondOTWithN(CondOTScheduler):
                    n = 3.0

                for cot_s in (_SubCondOT(), _SubCondOTWithN()):
                    t_c = torch.tensor([0.5], device=dev, dtype=torch.float64)
                    p_cot = AffineProbPath(cot_s)
                    p_ref = AffineProbPath(CondOTScheduler())
                    torch.testing.assert_close(
                        p_cot.velocity_to_target(u_s, x_s, t_c),
                        p_ref.velocity_to_target(u_s, x_s, t_c),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        p_cot.velocity_to_epsilon(u_s, x_s, t_c),
                        p_ref.velocity_to_epsilon(u_s, x_s, t_c),
                        rtol=0.0,
                        atol=1e-12,
                    )

                # Reassigning path.scheduler on a module-global compiled path must re-guard
                # on PyTorch 2.1-2.2 Dynamo (compare against independent analytical values)
                orig_sched = _COMPILED_REASSIGN_PATH.scheduler
                try:
                    _COMPILED_REASSIGN_PATH.scheduler = LinearVPScheduler()
                    c_v2t = torch.compile(
                        _compiled_v2t_global,
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    x_g = torch.tensor([[0.2], [0.2]], device=dev, dtype=torch.float64)
                    v_g = torch.tensor([[0.3], [0.3]], device=dev, dtype=torch.float64)
                    t_g = torch.tensor([0.3, 1.0], device=dev, dtype=torch.float64)
                    # Analytical targets at t = [0.3, 1.0], x = 0.2, v = 0.3:
                    # - LinearVP: t*x + (1-t^2)*v -> [0.333, 0.2]
                    # - CondOT:   x + (1-t)*v     -> [0.41, 0.2]
                    # - VP(0.1, 20): alpha*x + (-expm1(-T)/d_alpha)*v
                    t0 = 0.3
                    T0 = 0.5 * ((1.0 - t0) ** 2) * (20.0 - 0.1) + (1.0 - t0) * 0.1
                    beta0 = 0.1 * t0 + 20.0 * (1.0 - t0)
                    a0 = math.exp(-0.5 * T0)
                    vp_0 = a0 * 0.2 + (-math.expm1(-T0) / (0.5 * beta0 * a0)) * 0.3
                    for new_s, exp_vals in (
                        (LinearVPScheduler(), [[0.333], [0.2]]),
                        (VPScheduler(0.1, 20.0), [[vp_0], [0.2]]),
                        (CondOTScheduler(), [[0.41], [0.2]]),
                    ):
                        _COMPILED_REASSIGN_PATH.scheduler = new_s
                        torch.testing.assert_close(
                            c_v2t(v_g, x_g, t_g),
                            torch.tensor(exp_vals, device=dev, dtype=torch.float64),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                finally:
                    _COMPILED_REASSIGN_PATH.scheduler = orig_sched
                    torch._dynamo.reset()

    def test_r4_factored_conversions_vp_zero_betamin_compiled_ctor_and_grad_isolation(
        self,
    ) -> None:
        """Verify factored CondOT/Poly conversions, VP(0, B)/FP16 v2e, compiled ctor, and singular-row grad isolation."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Factored epsilon_to_velocity: n * (x_t - epsilon) / t avoids t^n underflow
            #    (Poly(4) FP16 2^-7, Poly(2) FP16 2^-13, Poly(16) FP32/BF16 2^-10, Poly(128) FP64 2^-10)
            #    and CondOT FP16 1/t overflow at 2^-17 while preserving true t == 0 semantics.
            with self.subTest(device=dev, case="epsilon_to_velocity_factored_small_t"):
                for n_p, dt_p, t_val, exp_diff in (
                    (4.0, torch.float16, 2.0**-7, 512.0),
                    (2.0, torch.float16, 2.0**-13, 16384.0),
                    (16.0, torch.float32, 2.0**-10, 16384.0),
                    (16.0, torch.bfloat16, 2.0**-10, 16384.0),
                    (128.0, torch.float64, 2.0**-10, 131072.0),
                    (1.0, torch.float16, 2.0**-17, float("inf")),
                ):
                    sched = (
                        CondOTScheduler()
                        if n_p == 1.0
                        else PolynomialConvexScheduler(n_p)
                    )
                    path = AffineProbPath(sched)
                    t_s = torch.tensor([t_val], device=dev, dtype=dt_p)
                    x_s = torch.ones_like(t_s)
                    self.assertEqual(
                        path.epsilon_to_velocity(x_s, x_s, t_s).item(), 0.0
                    )
                    out_d = path.epsilon_to_velocity(torch.zeros_like(x_s), x_s, t_s)
                    if math.isfinite(exp_diff):
                        torch.testing.assert_close(
                            out_d.item(), exp_diff, rtol=1e-2, atol=0.0
                        )
                    else:
                        self.assertEqual(out_d.item(), float("inf"))
                # True t == 0 keeps singular 0 / 0 = NaN and (1 - 0) / 0 = +inf
                p4 = AffineProbPath(PolynomialConvexScheduler(4.0))
                t0 = torch.zeros(1, device=dev, dtype=torch.float32)
                self.assertTrue(
                    torch.isnan(
                        p4.epsilon_to_velocity(
                            torch.ones(1, device=dev), torch.ones(1, device=dev), t0
                        )
                    ).all()
                )
                self.assertEqual(
                    p4.epsilon_to_velocity(
                        torch.zeros(1, device=dev), torch.ones(1, device=dev), t0
                    ).item(),
                    float("inf"),
                )

            # 2. Complementary residual in target_to_epsilon & epsilon_to_target preserves
            #    exact value 1 and zero time derivative when x_t == x_1 / epsilon.
            with self.subTest(device=dev, case="complementary_residual_conversions"):
                t_c1 = torch.tensor(
                    [1.0 - 2.0**-24],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                o_c1 = AffineProbPath(
                    PolynomialConvexScheduler(0.25)
                ).target_to_epsilon(
                    torch.ones(1, device=dev), torch.ones(1, device=dev), t_c1
                )
                (g_c1,) = torch.autograd.grad(o_c1.sum(), (t_c1,))
                self.assertEqual(o_c1.item(), 1.0)
                self.assertEqual(g_c1.item(), 0.0)

                t_c2 = torch.tensor(
                    [2.0**-7], device=dev, dtype=torch.float16, requires_grad=True
                )
                o_c2 = AffineProbPath(PolynomialConvexScheduler(2.0)).epsilon_to_target(
                    torch.ones(1, device=dev, dtype=torch.float16),
                    torch.ones(1, device=dev, dtype=torch.float16),
                    t_c2,
                )
                (g_c2,) = torch.autograd.grad(o_c2.sum(), (t_c2,))
                self.assertEqual(o_c2.item(), 1.0)
                self.assertEqual(g_c2.item(), 0.0)

            # 3. Mixed BF16/FP16 target_to_velocity, Poly(8) FP16 velocity_to_target,
            #    VP FP16 spatial-sum backward, and VP(0, 500) velocity_to_epsilon.
            with self.subTest(device=dev, case="mixed_half_poly8_and_vp_v2e"):
                o_mix = AffineProbPath(CondOTScheduler()).target_to_velocity(
                    torch.tensor([256.0], device=dev, dtype=torch.bfloat16),
                    torch.tensor([255.875], device=dev, dtype=torch.float16),
                    torch.tensor([1.0 - 2.0**-10], device=dev, dtype=torch.float16),
                )
                self.assertEqual(o_mix.dtype, torch.float32)
                torch.testing.assert_close(o_mix.item(), 128.0, rtol=0.0, atol=1e-4)

                o_p8 = AffineProbPath(
                    PolynomialConvexScheduler(8.0)
                ).velocity_to_target(
                    torch.tensor([2.0**-18], device=dev, dtype=torch.float16),
                    torch.tensor([0.0], device=dev, dtype=torch.float16),
                    torch.tensor([0.125], device=dev, dtype=torch.float16),
                )
                torch.testing.assert_close(o_p8.item(), 1.0, rtol=1e-2, atol=0.0)

                t_sp = torch.tensor(
                    [0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                o_sp = AffineProbPath(VPScheduler()).velocity_to_epsilon(
                    torch.zeros((1, 256, 256), device=dev, dtype=torch.float16),
                    torch.ones((1, 256, 256), device=dev, dtype=torch.float16),
                    t_sp,
                )
                (g_sp,) = torch.autograd.grad(o_sp.float().sum(), (t_sp,))
                self.assertTrue(torch.isfinite(g_sp).all())
                # Exact analytical d(sum sigma(0.5))/dt = 65536 * (-0.5*10.05*exp(-2.5375)/sqrt(1-exp(-2.5375)))
                T_05 = 0.5 * 0.25 * (20.0 - 0.1) + 0.5 * 0.1
                exp_gsp = (
                    65536.0
                    * (-0.5 * 10.05 * math.exp(-T_05))
                    / math.sqrt(-math.expm1(-T_05))
                )
                torch.testing.assert_close(g_sp.item(), exp_gsp, rtol=2e-2, atol=1.0)

                o_vp0 = AffineProbPath(VPScheduler(0.0, 500.0)).velocity_to_epsilon(
                    torch.ones(1, device=dev),
                    torch.ones(1, device=dev),
                    torch.tensor([0.0, 1.0], device=dev),
                )
                torch.testing.assert_close(o_vp0[0].item(), 0.996, rtol=1e-6, atol=0.0)
                torch.testing.assert_close(
                    o_vp0[1].item(), -math.sqrt(2.0 / 500.0), rtol=1e-6, atol=0.0
                )

            # 4. Constructing AffineProbPath(s) inside torch.compile(fullgraph=True)
            #    preserves removable singularity handling on PyTorch 2.1.2-2.16.
            with self.subTest(device=dev, case="compiled_constructor_fullgraph"):
                s_c = PolynomialConvexScheduler(0.5)
                t_c = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32)

                def _ctor_fn(t_in: torch.Tensor) -> torch.Tensor:
                    return AffineProbPath(s_c).velocity_to_target(
                        torch.ones_like(t_in), torch.zeros_like(t_in), t_in
                    )

                try:
                    c_ctor = torch.compile(
                        _ctor_fn, backend="aot_eager", fullgraph=True
                    )
                    out_c = c_ctor(t_c)
                    exp_c = torch.tensor(
                        [0.0, (math.sqrt(0.5) - 0.5) / 0.5, 0.0],
                        device=dev,
                        dtype=torch.float32,
                    )
                    torch.testing.assert_close(out_c, exp_c, rtol=1e-5, atol=1e-5)
                finally:
                    torch._dynamo.reset()

            # 5. Unselected singular endpoint rows never poison shared parameter or
            #    time gradients across sample().dx_t and all 6 conversions.
            with self.subTest(
                device=dev, case="unselected_singular_row_grad_isolation"
            ):
                w_lvp = torch.tensor([1.0], device=dev, requires_grad=True)
                y_lvp = (
                    AffineProbPath(LinearVPScheduler())
                    .sample(
                        w_lvp.expand(2),
                        torch.zeros(2, device=dev),
                        torch.tensor([0.5, 1.0], device=dev),
                    )
                    .dx_t
                )
                (gw_lvp,) = torch.autograd.grad(y_lvp[0], (w_lvp,))
                torch.testing.assert_close(
                    gw_lvp.item(), -1.0 / math.sqrt(3.0), rtol=1e-5, atol=1e-5
                )

                # Catch #1: denom == 1 with huge base returns exact x_t (no base + (x-base) cancel/overflow)
                x_huge = torch.tensor([[1.0], [-3e38]], device=dev, dtype=torch.float32)
                b_huge = torch.tensor([[1e8], [3e38]], device=dev, dtype=torch.float32)
                for s_h in (CondOTScheduler(), PolynomialConvexScheduler(2.0)):
                    p_h = AffineProbPath(s_h)
                    self.assertTrue(
                        torch.equal(
                            p_h.epsilon_to_target(
                                b_huge, x_huge, torch.ones(2, device=dev)
                            ),
                            x_huge,
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            p_h.target_to_epsilon(
                                b_huge, x_huge, torch.zeros(2, device=dev)
                            ),
                            x_huge,
                        )
                    )

                # Catch #2: uint8 operands elevate before subtracting (no unsigned wrap)
                u1 = torch.tensor([[1]], device=dev, dtype=torch.uint8)
                u2 = torch.tensor([[2]], device=dev, dtype=torch.uint8)
                t05 = torch.tensor([0.5], device=dev, dtype=torch.float32)
                torch.testing.assert_close(
                    AffineProbPath(CondOTScheduler())
                    .target_to_velocity(u1, u2, t05)
                    .item(),
                    -2.0,
                    rtol=1e-6,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    AffineProbPath(PolynomialConvexScheduler(2.0))
                    .target_to_velocity(u1, u2, t05)
                    .item(),
                    -4.0 / 3.0,
                    rtol=1e-6,
                    atol=0.0,
                )

                # Catch #3: x1 - x_t overflow on Poly(2) small t stays finite
                o_big_d = AffineProbPath(
                    PolynomialConvexScheduler(2.0)
                ).target_to_velocity(
                    torch.tensor([3e38], device=dev, dtype=torch.float32),
                    torch.tensor([-3e38], device=dev, dtype=torch.float32),
                    torch.tensor([0.01], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    o_big_d.item(),
                    (2.0 * 0.01 / (1.0 - 0.0001)) * 6e38,
                    rtol=1e-5,
                    atol=0.0,
                )

                # Catch #4: sample().dx_t at t=1 with x0=0 keeps live grad w.r.t. x1
                for s_live, exp_gx1 in (
                    (LinearVPScheduler(), 1.0),
                    (VPScheduler(), 0.05),
                ):
                    x1_l = torch.tensor([[2.0]], device=dev, requires_grad=True)
                    dx_l = (
                        AffineProbPath(s_live)
                        .sample(
                            torch.zeros((1, 1), device=dev),
                            x1_l,
                            torch.ones(1, device=dev),
                        )
                        .dx_t
                    )
                    (gx1_l,) = torch.autograd.grad(dx_l.sum(), (x1_l,))
                    torch.testing.assert_close(
                        gx1_l.item(), exp_gx1, rtol=1e-6, atol=1e-6
                    )

                # Catch #5: VP(0, 20) velocity_to_epsilon at t=1 preserves exact d/dt = -sqrt(10)
                t_v1 = torch.ones(1, device=dev, requires_grad=True)
                o_v1 = AffineProbPath(VPScheduler(0.0, 20.0)).velocity_to_epsilon(
                    torch.zeros((1, 1), device=dev),
                    torch.ones((1, 1), device=dev),
                    t_v1,
                )
                (gt_v1,) = torch.autograd.grad(o_v1.sum(), (t_v1,))
                torch.testing.assert_close(
                    gt_v1.item(), -math.sqrt(10.0), rtol=1e-5, atol=1e-5
                )

                # Inactive overflowing residual/diff rows must not poison shared scalar t grad
                for s_ov, exp_g1, exp_g0 in (
                    (CondOTScheduler(), 1e8, -1e8),
                    (PolynomialConvexScheduler(2.0), 2e8, -1e8),
                ):
                    p_ov = AffineProbPath(s_ov)
                    a1 = torch.tensor(1.0, device=dev, requires_grad=True)
                    y_e2t = p_ov.epsilon_to_target(b_huge, x_huge, a1)
                    (ga1,) = torch.autograd.grad(y_e2t[0].sum(), (a1,))
                    torch.testing.assert_close(ga1.item(), exp_g1, rtol=1e-4, atol=0.0)
                    if isinstance(s_ov, CondOTScheduler):
                        a0 = torch.tensor(0.0, device=dev, requires_grad=True)
                        y_t2e = p_ov.target_to_epsilon(b_huge, x_huge, a0)
                        (ga0,) = torch.autograd.grad(y_t2e[0].sum(), (a0,))
                        torch.testing.assert_close(
                            ga0.item(), exp_g0, rtol=1e-4, atol=0.0
                        )

                t_ov = torch.tensor(0.01, device=dev, requires_grad=True)
                x1_ov = torch.tensor([[3e38], [1.0]], device=dev)
                xt_ov = torch.tensor([[-3e38], [0.0]], device=dev)
                y_ov = AffineProbPath(
                    PolynomialConvexScheduler(2.0)
                ).target_to_velocity(x1_ov, xt_ov, t_ov)
                self.assertTrue(torch.isfinite(y_ov).all())
                (gt_ov,) = torch.autograd.grad(y_ov[1].sum(), (t_ov,))
                # Analytic d/dt [2*t / (1 - t^2)] at t = 0.01 = 2*(1 + t^2)/(1 - t^2)^2
                exp_gt_ov = 2.0 * (1.0 + 0.0001) / ((1.0 - 0.0001) ** 2)
                torch.testing.assert_close(
                    gt_ov.item(), exp_gt_ov, rtol=1e-5, atol=1e-5
                )

                # CondOTProbPath() and PolynomialConvexScheduler(0.5) inside torch.compile on 2.1.2
                try:
                    c_inline = torch.compile(
                        lambda t_in: AffineProbPath(
                            PolynomialConvexScheduler(0.5)
                        ).velocity_to_target(
                            torch.ones_like(t_in), torch.zeros_like(t_in), t_in
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    c_cot = torch.compile(
                        lambda t_in: CondOTProbPath().velocity_to_target(
                            torch.ones_like(t_in), torch.zeros_like(t_in), t_in
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    t_c2 = torch.tensor([0.0, 0.5, 1.0], device=dev)
                    self.assertTrue(torch.isfinite(c_inline(t_c2)).all())
                    torch.testing.assert_close(
                        c_cot(t_c2),
                        torch.tensor([1.0, 0.5, 0.0], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

                # small positive t (1e-25 equal operands; subnormal 1e-42 unequal) in epsilon_to_velocity
                p_cot_s = AffineProbPath(CondOTScheduler())
                t_sm1 = torch.tensor([1e-25, 0.5], device=dev, requires_grad=True)
                y_sm1 = p_cot_s.epsilon_to_velocity(
                    torch.ones((2, 1), device=dev),
                    torch.ones((2, 1), device=dev),
                    t_sm1,
                )
                (g_sm1,) = torch.autograd.grad(y_sm1[0].sum(), (t_sm1,))
                self.assertEqual(g_sm1[0].item(), 0.0)
                t_sm2 = torch.tensor([1e-42, 0.5], device=dev, requires_grad=True)
                w_sm2 = torch.tensor(1.0, device=dev, requires_grad=True)
                y_sm2 = p_cot_s.epsilon_to_velocity(
                    w_sm2 * torch.ones((2, 1), device=dev),
                    w_sm2 * torch.full((2, 1), 2.0, device=dev),
                    t_sm2,
                )
                gw_sm2, gt_sm2 = torch.autograd.grad(y_sm2[1].sum(), (w_sm2, t_sm2))
                self.assertTrue(torch.isfinite(gw_sm2).all())
                self.assertTrue(torch.isfinite(gt_sm2).all())
                self.assertEqual(gt_sm2[0].item(), 0.0)

                # declining VPScheduler(20, 0) at t=0 isolates unselected beta(0)==0 row
                p_d20 = AffineProbPath(VPScheduler(20.0, 0.0))
                t_d20 = torch.tensor(
                    [0.0, 0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                x_d20 = torch.ones((2, 2), device=dev, dtype=torch.float64)
                v_d20 = torch.full((2, 2), 0.7, device=dev, dtype=torch.float64)
                (ge_d20,) = torch.autograd.grad(
                    p_d20.velocity_to_epsilon(v_d20, x_d20, t_d20)[1].sum(), (t_d20,)
                )
                (gt_d20,) = torch.autograd.grad(
                    p_d20.velocity_to_target(v_d20, x_d20, t_d20)[1].sum(), (t_d20,)
                )
                self.assertTrue(torch.isfinite(ge_d20).all())
                self.assertTrue(torch.isfinite(gt_d20).all())
                self.assertEqual(ge_d20[0].item(), 0.0)
                self.assertEqual(gt_d20[0].item(), 0.0)

                # overflowing unselected row in _combine_convex_div at both t=0.25 and t=0.75
                b_c4 = torch.tensor([[3e38], [1.0]], device=dev)
                x_c4 = torch.tensor([[-3e38], [2.0]], device=dev)
                for tv_c4 in (0.25, 0.75):
                    t_c4 = torch.tensor(tv_c4, device=dev, requires_grad=True)
                    y_c4 = p_cot_s.epsilon_to_target(b_c4, x_c4, t_c4)
                    (g_c4,) = torch.autograd.grad(y_c4[1].sum(), (t_c4,))
                    torch.testing.assert_close(
                        g_c4.item(), -1.0 / (tv_c4 * tv_c4), rtol=1e-5, atol=1e-5
                    )

                # FP16 Poly(8) velocity_to_target at t = [2^-12, 0.5] isolates 1/da^2 overflow
                t_p8g = torch.tensor(
                    [2.0**-12, 0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                x_p8g = torch.ones((2, 1), device=dev, dtype=torch.float16)
                y_p8g = AffineProbPath(
                    PolynomialConvexScheduler(8.0)
                ).velocity_to_target(x_p8g, x_p8g, t_p8g)
                (g_p8g,) = torch.autograd.grad(y_p8g[1].sum(), (t_p8g,))
                self.assertTrue(torch.isfinite(g_p8g).all())
                self.assertEqual(g_p8g[0].item(), 0.0)

                # Preserves finite input partials (dx, de) and scaled dt even when q/d > float32 max
                x_20 = torch.tensor([[2.0]], device=dev, requires_grad=True)
                e_20 = torch.tensor([[1.0]], device=dev, requires_grad=True)
                t_20 = torch.tensor([1e-20], device=dev, requires_grad=True)
                y_v20 = CondOTProbPath().epsilon_to_velocity(e_20, x_20, t_20)
                gx_v, ge_v, gt_v = torch.autograd.grad(
                    (y_v20 * 1e-20).sum(), (x_20, e_20, t_20)
                )
                torch.testing.assert_close(gx_v.item(), 1.0, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(ge_v.item(), -1.0, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(gt_v.item(), -1e20, rtol=1e-5, atol=0.0)
                gx_raw, ge_raw = torch.autograd.grad(
                    CondOTProbPath().epsilon_to_velocity(e_20, x_20, t_20).sum(),
                    (x_20, e_20),
                )
                torch.testing.assert_close(gx_raw.item(), 1e20, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(ge_raw.item(), -1e20, rtol=1e-5, atol=0.0)
                gx_t20, ge_t20 = torch.autograd.grad(
                    CondOTProbPath().epsilon_to_target(e_20, x_20, t_20).sum(),
                    (x_20, e_20),
                )
                torch.testing.assert_close(gx_t20.item(), 1e20, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(ge_t20.item(), -1e20, rtol=1e-5, atol=0.0)

                # Inline compiled AffineProbPath(s).target_to_velocity works on PyTorch 2.1.2-2.16
                s_p2 = PolynomialConvexScheduler(2.0)
                try:
                    c_p2_t2v = torch.compile(
                        lambda t_in: AffineProbPath(s_p2).target_to_velocity(
                            torch.ones_like(t_in), torch.zeros_like(t_in), t_in
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    t_p2 = torch.tensor([0.2, 0.5, 0.8], device=dev)
                    torch.testing.assert_close(
                        c_p2_t2v(t_p2),
                        (2.0 * t_p2) / (1.0 - t_p2 * t_p2),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                finally:
                    torch._dynamo.reset()

                # Subclass overriding scheduler setter or getter preserves property dispatch
                class _SetterOverridePath(AffineProbPath):
                    @property
                    def scheduler(self) -> Scheduler:
                        return super().scheduler

                    @scheduler.setter
                    def scheduler(self, value: Scheduler) -> None:
                        AffineProbPath.scheduler.fset(  # type: ignore[attr-defined]
                            self, PolynomialConvexScheduler(2.0)
                        )

                class _GetterOverridePath(AffineProbPath):
                    @property
                    def scheduler(self) -> Scheduler:
                        return PolynomialConvexScheduler(2.0)

                    @scheduler.setter
                    def scheduler(self, value: Scheduler) -> None:
                        AffineProbPath.scheduler.fset(  # type: ignore[attr-defined]
                            self, value
                        )

                for sub_p in (
                    _SetterOverridePath(CondOTScheduler()),
                    _GetterOverridePath(CondOTScheduler()),
                ):
                    ps_sub = sub_p.sample(
                        torch.zeros((1, 1), device=dev),
                        torch.ones((1, 1), device=dev),
                        torch.tensor([0.5], device=dev),
                    )
                    torch.testing.assert_close(
                        ps_sub.x_t.item(), 0.25, rtol=1e-6, atol=1e-6
                    )

                # Mixed FP16 operands + FP32 t and large FP32 classical fallback in epsilon_to_target
                t_q = torch.tensor(
                    [0.25], device=dev, dtype=torch.float32, requires_grad=True
                )
                o_h_f = CondOTProbPath().epsilon_to_target(
                    torch.tensor([[49152.0]], device=dev, dtype=torch.float16),
                    torch.tensor([[-49152.0]], device=dev, dtype=torch.float16),
                    t_q,
                )
                torch.testing.assert_close(o_h_f.item(), -344064.0, rtol=1e-5, atol=0.0)
                (gt_q,) = torch.autograd.grad(o_h_f.sum(), (t_q,))
                torch.testing.assert_close(gt_q.item(), 1572864.0, rtol=1e-5, atol=0.0)
                o_3e38 = CondOTProbPath().epsilon_to_target(
                    torch.tensor([[3e38]], device=dev, dtype=torch.float32),
                    torch.tensor([[2e38]], device=dev, dtype=torch.float32),
                    torch.tensor([0.25], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(o_3e38.item(), -1e38, rtol=1e-5, atol=0.0)

                # Plain subclass AP(SP(0.5)) compiled fullgraph=True on PyTorch 2.1.2-2.16
                class _PlainAP(AffineProbPath):
                    pass

                class _PlainSP(PolynomialConvexScheduler):
                    pass

                ap_sub = _PlainAP(_PlainSP(0.5))
                try:
                    c_sub_ap = torch.compile(
                        lambda t_in: ap_sub.velocity_to_target(
                            torch.ones_like(t_in), torch.zeros_like(t_in), t_in
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    torch.testing.assert_close(
                        c_sub_ap(torch.tensor([0.0, 1.0], device=dev)),
                        torch.zeros(2, device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

                # torch.func.grad(vmap) over scalar times with overflowing unselected row
                b_vm = torch.tensor([3e38, 1.0], device=dev)
                x_vm = torch.tensor([-3e38, 2.0], device=dev)
                g_vm = torch.func.grad(
                    lambda r_in: torch.func.vmap(
                        lambda ri: CondOTProbPath().epsilon_to_target(b_vm, x_vm, ri)[1]
                    )(r_in).sum()
                )(torch.ones(2, device=dev))
                torch.testing.assert_close(
                    g_vm, torch.tensor([-1.0, -1.0], device=dev), rtol=1e-5, atol=1e-5
                )

                # Mixed-batch & near-1 interior VP(0, 1e40) FP32 velocity_to_epsilon
                t_40m = torch.tensor(
                    [1.0, 0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                out_40m = AffineProbPath(VPScheduler(0.0, 1e40)).velocity_to_epsilon(
                    torch.tensor([1.0, 1e38], device=dev, dtype=torch.float32),
                    torch.zeros(2, device=dev, dtype=torch.float32),
                    t_40m,
                )
                torch.testing.assert_close(
                    out_40m[0].item(), -math.sqrt(2.0) / 1e20, rtol=1e-5, atol=0.0
                )
                torch.testing.assert_close(
                    out_40m[1].item(), -0.04, rtol=1e-5, atol=0.0
                )
                (g_40m,) = torch.autograd.grad(out_40m[0].sum(), (t_40m,))
                self.assertTrue(torch.isfinite(g_40m).all())
                self.assertEqual(g_40m[0].item(), 0.0)
                self.assertEqual(g_40m[1].item(), 0.0)

                t_40i = torch.tensor(
                    [1.0 - 2.0**-24],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                out_40i = AffineProbPath(VPScheduler(0.0, 1e40)).velocity_to_epsilon(
                    torch.ones(1, device=dev, dtype=torch.float32),
                    torch.zeros(1, device=dev, dtype=torch.float32),
                    t_40i,
                )
                torch.testing.assert_close(
                    out_40i.item(), -2.0 / (1e40 * 2.0**-24), rtol=1e-5, atol=0.0
                )
                (g_40i,) = torch.autograd.grad(out_40i.sum(), (t_40i,))
                self.assertTrue(torch.isfinite(g_40i).all())

                # Complex operands on VP(0, 1e32) preserve imaginary parts when widening
                for c_dt in (torch.complex64, torch.complex128):
                    out_c32 = AffineProbPath(
                        VPScheduler(0.0, 1e32)
                    ).velocity_to_epsilon(
                        torch.tensor([1e16j, 0j], device=dev, dtype=c_dt),
                        torch.tensor([0j, 2j], device=dev, dtype=c_dt),
                        torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32),
                    )
                    self.assertEqual(out_c32.dtype, c_dt)
                    torch.testing.assert_close(
                        out_c32,
                        torch.tensor(
                            [-math.sqrt(2.0) * 1j, 2j], device=dev, dtype=c_dt
                        ),
                        rtol=1e-5,
                        atol=1e-5,
                    )

                # Minor #1: selected singular row keeps inf/NaN value with documented 0 grad
                t_sel = torch.tensor([1.0, 0.5], device=dev, requires_grad=True)
                y_sel = torch.tensor([[2.0], [2.0]], device=dev, requires_grad=True)
                out_sel = CondOTProbPath().target_to_velocity(
                    y_sel, torch.ones((2, 1), device=dev), t_sel
                )
                gy_sel, gt_sel = torch.autograd.grad(out_sel[0].sum(), (y_sel, t_sel))
                self.assertTrue(torch.isinf(out_sel[0]).all())
                self.assertEqual(gy_sel[0].item(), 0.0)
                self.assertEqual(gt_sel[0].item(), 0.0)

                # Minor #2: custom scheduler general v2t / v2e isolates unselected singular row
                class _CustomQuad(Scheduler):
                    def __call__(self, t_in: torch.Tensor) -> SchedulerOutput:
                        return SchedulerOutput(
                            alpha_t=t_in * t_in,
                            sigma_t=1 - t_in * t_in,
                            d_alpha_t=2 * t_in,
                            d_sigma_t=-2 * t_in,
                        )

                    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                        raise NotImplementedError

                p_cq = AffineProbPath(_CustomQuad())
                w_cq = torch.tensor(0.25, device=dev, requires_grad=True)
                t_cq = torch.tensor([0.0, 0.3, 0.7], device=dev, requires_grad=True)
                bv_cq = torch.ones((3, 2), device=dev)
                bx_cq = torch.full((3, 2), 0.5, device=dev)
                for fn_cq in (p_cq.velocity_to_target, p_cq.velocity_to_epsilon):
                    out_cq = fn_cq(bv_cq + w_cq, bx_cq + w_cq, t_cq)
                    gw_cq, gt_cq = torch.autograd.grad(out_cq[1:].sum(), (w_cq, t_cq))
                    self.assertTrue(
                        torch.isfinite(gw_cq).all() and torch.isfinite(gt_cq).all()
                    )
                    self.assertEqual(gt_cq[0].item(), 0.0)

                # Minor #3: inline CondOTProbPath() passes all 7 methods on PyTorch 2.1.2-2.16
                try:
                    t_c7 = torch.tensor([0.25, 0.75], device=dev)
                    x_c7 = torch.ones((2, 2), device=dev)
                    y_c7 = torch.zeros((2, 2), device=dev)
                    for fn7 in (
                        lambda a, b, tm: CondOTProbPath().sample(a, b, tm).x_t,
                        lambda a, b, tm: CondOTProbPath().target_to_epsilon(a, b, tm),
                        lambda a, b, tm: CondOTProbPath().epsilon_to_target(a, b, tm),
                    ):
                        c7 = torch.compile(fn7, backend="aot_eager", fullgraph=True)
                        torch.testing.assert_close(
                            c7(x_c7, y_c7, t_c7), fn7(x_c7, y_c7, t_c7)
                        )
                finally:
                    torch._dynamo.reset()

                # Minor #5: overflow diff_div with grad, ratio form with grad, factored t2v, VP(0, 20) d/dt at t=1
                x_ov = torch.tensor([[3e38]], device=dev, requires_grad=True)
                y_ov = torch.tensor([[-3e38]], device=dev, requires_grad=True)
                out_ov2 = AffineProbPath(
                    PolynomialConvexScheduler(0.5)
                ).epsilon_to_velocity(
                    y_ov, x_ov, torch.tensor([1.0], device=dev, requires_grad=True)
                )
                torch.testing.assert_close(out_ov2.item(), 3e38, rtol=1e-5, atol=0.0)
                gx_ov, gy_ov = torch.autograd.grad(out_ov2.sum(), (x_ov, y_ov))
                torch.testing.assert_close(gx_ov.item(), 0.5, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(gy_ov.item(), -0.5, rtol=1e-5, atol=0.0)
                t_p30g = torch.tensor([0.5], device=dev, requires_grad=True)
                x1_p30 = torch.tensor([1e-20], device=dev, requires_grad=True)
                o_p30g = AffineProbPath(
                    PolynomialConvexScheduler(1e-30)
                ).target_to_velocity(x1_p30, torch.zeros(1, device=dev), t_p30g)
                gx1_p30, gt_p30 = torch.autograd.grad(o_p30g.sum(), (x1_p30, t_p30g))
                torch.testing.assert_close(
                    gx1_p30.item(), 2.0 / math.log(2.0), rtol=1e-5, atol=0.0
                )
                self.assertTrue(torch.isfinite(gt_p30).all())
                t_v0g = torch.tensor(
                    [1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                o_v0g = AffineProbPath(VPScheduler(0.0, 20.0)).velocity_to_epsilon(
                    torch.zeros(1, device=dev, dtype=torch.float64),
                    torch.ones(1, device=dev, dtype=torch.float64),
                    t_v0g,
                )
                (gt_v0g,) = torch.autograd.grad(o_v0g.sum(), (t_v0g,))
                torch.testing.assert_close(
                    gt_v0g.item(), -math.sqrt(10.0), rtol=1e-12, atol=1e-12
                )

                # Tiny nonzero denominator (1/d overflow) matches identically in grad & no_grad
                for n_tiny, t_tiny, dt_tiny in (
                    (65.0, [0.25, 0.5], torch.float32),
                    (10.0, [2.0**-13, 0.5], torch.float32),
                    (103.0, [2.0**-10, 0.5], torch.float64),
                ):
                    p_tn = AffineProbPath(PolynomialConvexScheduler(n_tiny))
                    x_tn = torch.tensor(
                        [1.0, 2.0], device=dev, dtype=dt_tiny, requires_grad=True
                    )
                    t_tn = torch.tensor(
                        t_tiny, device=dev, dtype=dt_tiny, requires_grad=True
                    )
                    with torch.no_grad():
                        o_tn_ng = p_tn.epsilon_to_target(x_tn, x_tn, t_tn)
                    o_tn_g = p_tn.epsilon_to_target(x_tn, x_tn, t_tn)
                    self.assertTrue(torch.equal(o_tn_ng, o_tn_g))
                    torch.testing.assert_close(
                        o_tn_g,
                        torch.tensor([1.0, 2.0], device=dev, dtype=dt_tiny),
                        rtol=1e-6,
                        atol=1e-6,
                    )

                # Subnormal operands survive division without 0.5 underflow, and large grad_outputs stay finite
                for dt_sub, x_sub, t_sub, exp_sub in (
                    (
                        torch.float32,
                        [2.0**-149, 3.0 * 2.0**-149],
                        2.0**-121,
                        [2.0**-28, 3.0 * 2.0**-28],
                    ),
                    (
                        torch.float64,
                        [2.0**-1074, 3.0 * 2.0**-1074],
                        2.0**-1000,
                        [2.0**-74, 3.0 * 2.0**-74],
                    ),
                ):
                    x_s = torch.tensor(x_sub, device=dev, dtype=dt_sub)
                    e_s = torch.zeros_like(x_s)
                    t_s = torch.full((2,), t_sub, device=dev, dtype=dt_sub)
                    exp_s = torch.tensor(exp_sub, device=dev, dtype=dt_sub)
                    torch.testing.assert_close(
                        CondOTProbPath().epsilon_to_velocity(e_s, x_s, t_s),
                        exp_s,
                        rtol=1e-6,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        CondOTProbPath().epsilon_to_target(e_s, x_s, t_s),
                        exp_s,
                        rtol=1e-6,
                        atol=0.0,
                    )
                fmax = torch.finfo(torch.float32).max
                e_lm = torch.tensor([1.0], device=dev, requires_grad=True)
                x_lm = torch.tensor([1.0], device=dev, requires_grad=True)
                t_lm = torch.tensor([0.75], device=dev)
                o_lm = CondOTProbPath().epsilon_to_target(e_lm, x_lm, t_lm)
                ge_lm, gx_lm = torch.autograd.grad(
                    o_lm,
                    (e_lm, x_lm),
                    grad_outputs=torch.tensor([0.55 * fmax], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(ge_lm).all() and torch.isfinite(gx_lm).all()
                )

                # Residual-branch intermediate overflow with exact binary powers (FP32 & FP64, grad & no_grad)
                for dt_ov, b_val in (
                    (torch.float32, 3.0 * 2.0**126),
                    (torch.float64, 3.0 * 2.0**1022),
                ):
                    for rg_ov in (False, True):
                        b_ov = torch.tensor(
                            [b_val], device=dev, dtype=dt_ov, requires_grad=rg_ov
                        )
                        x_ov_b = (0.9375 * b_ov).detach().requires_grad_(rg_ov)
                        d_ov = torch.tensor(
                            [0.03125], device=dev, dtype=dt_ov, requires_grad=rg_ov
                        )
                        o_e2t = CondOTProbPath().epsilon_to_target(b_ov, x_ov_b, d_ov)
                        o_t2e = CondOTProbPath().target_to_epsilon(
                            b_ov, x_ov_b, 1.0 - d_ov
                        )
                        torch.testing.assert_close(
                            o_e2t.item(), -b_val, rtol=1e-6, atol=0.0
                        )
                        torch.testing.assert_close(
                            o_t2e.item(), -b_val, rtol=1e-6, atol=0.0
                        )

                # Adjacent same-sign operands when |scale| < 1 avoid non-power-of-2 cancellation
                p_p2 = AffineProbPath(PolynomialConvexScheduler(2.0))
                o_adj2 = p_p2.target_to_velocity(
                    torch.tensor([1.8750439882278442], device=dev, dtype=torch.float32),
                    torch.tensor([1.8750438690185547], device=dev, dtype=torch.float32),
                    torch.tensor([0.25], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    o_adj2.item(), 6.3578291e-8, rtol=1e-5, atol=0.0
                )
                y_adj3 = 1.5 + 2.0 * 2.0**-23
                o_adj3 = AffineProbPath(
                    PolynomialConvexScheduler(0.375)
                ).epsilon_to_velocity(
                    torch.tensor([y_adj3], device=dev, dtype=torch.float32),
                    torch.tensor([y_adj3 + 2.0**-23], device=dev, dtype=torch.float32),
                    torch.tensor([0.5], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    o_adj3.item(), 0.75 * 2.0**-23, rtol=1e-6, atol=0.0
                )

                # Global default dtype float64 must never promote all-float32 e2t / t2e
                prev_dt = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float64)
                    for rg_d64 in (False, True):
                        a32 = torch.tensor(
                            [1.0], device=dev, dtype=torch.float32, requires_grad=rg_d64
                        )
                        b32 = torch.tensor(
                            [2.0], device=dev, dtype=torch.float32, requires_grad=rg_d64
                        )
                        t32 = torch.tensor(
                            [0.25],
                            device=dev,
                            dtype=torch.float32,
                            requires_grad=rg_d64,
                        )
                        self.assertEqual(
                            CondOTProbPath().epsilon_to_target(a32, b32, t32).dtype,
                            torch.float32,
                        )
                        self.assertEqual(
                            CondOTProbPath().target_to_epsilon(a32, b32, t32).dtype,
                            torch.float32,
                        )
                finally:
                    torch.set_default_dtype(prev_dt)

                # Large grad_outputs VJPs stay finite on residual (d=1/32) and |scale|<1 branches
                b_v1 = torch.tensor([2.0], device=dev, requires_grad=True)
                x_v1 = torch.tensor([2.0], device=dev, requires_grad=True)
                y_v1 = CondOTProbPath().epsilon_to_target(
                    b_v1, x_v1, torch.tensor([1.0 / 32.0], device=dev)
                )
                gb_v1, gx_v1 = torch.autograd.grad(
                    y_v1,
                    (b_v1, x_v1),
                    grad_outputs=torch.tensor([0.75 / 32.0 * fmax], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(gb_v1).all() and torch.isfinite(gx_v1).all()
                )

                b_v2 = torch.tensor([2.0], device=dev, requires_grad=True)
                x_v2 = torch.tensor([1.0], device=dev, requires_grad=True)
                y_v2 = AffineProbPath(
                    PolynomialConvexScheduler(2.0)
                ).target_to_velocity(b_v2, x_v2, torch.tensor([0.375], device=dev))
                gb_v2, gx_v2 = torch.autograd.grad(
                    y_v2,
                    (b_v2, x_v2),
                    grad_outputs=torch.tensor([0.75 * fmax], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(gb_v2).all() and torch.isfinite(gx_v2).all()
                )

                e_v3 = torch.tensor([1.0], device=dev, requires_grad=True)
                x_v3 = torch.tensor([2.0], device=dev, requires_grad=True)
                y_v3 = AffineProbPath(
                    PolynomialConvexScheduler(0.375)
                ).epsilon_to_velocity(e_v3, x_v3, torch.tensor([0.5], device=dev))
                ge_v3, gx_v3 = torch.autograd.grad(
                    y_v3,
                    (e_v3, x_v3),
                    grad_outputs=torch.tensor([0.875 * fmax], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(ge_v3).all() and torch.isfinite(gx_v3).all()
                )

                # Mid-scale binary-power residual overflow (b=2^125 FP32, 2^1021 FP64) & opposite-sign large-seed VJP
                for dt_ov2, b_val2 in (
                    (torch.float32, 2.0**125),
                    (torch.float64, 2.0**1021),
                ):
                    for rg_ov2 in (False, True):
                        b_ov2 = torch.tensor(
                            [b_val2], device=dev, dtype=dt_ov2, requires_grad=rg_ov2
                        )
                        x_ov2 = ((47.0 / 64.0) * b_ov2).detach().requires_grad_(rg_ov2)
                        d_ov2 = torch.tensor(
                            [1.0 / 32.0],
                            device=dev,
                            dtype=dt_ov2,
                            requires_grad=rg_ov2,
                        )
                        torch.testing.assert_close(
                            (
                                CondOTProbPath().epsilon_to_target(b_ov2, x_ov2, d_ov2)
                                / b_ov2
                            ).item(),
                            -7.5,
                            rtol=1e-6,
                            atol=0.0,
                        )
                        torch.testing.assert_close(
                            (
                                CondOTProbPath().target_to_epsilon(
                                    b_ov2, x_ov2, 1.0 - d_ov2
                                )
                                / b_ov2
                            ).item(),
                            -7.5,
                            rtol=1e-6,
                            atol=0.0,
                        )
                for e_v4_val, x_v4_val in (
                    (2.0**125, 2.0**126),
                    (-5.0 * 2.0**125, 5.0 * 2.0**125),
                ):
                    e_v4 = torch.tensor([e_v4_val], device=dev, requires_grad=True)
                    x_v4 = torch.tensor([x_v4_val], device=dev, requires_grad=True)
                    y_v4 = AffineProbPath(
                        PolynomialConvexScheduler(0.375)
                    ).epsilon_to_velocity(e_v4, x_v4, torch.tensor([0.5], device=dev))
                    ge_v4, gx_v4 = torch.autograd.grad(
                        y_v4,
                        (e_v4, x_v4),
                        grad_outputs=torch.tensor([0.875 * fmax], device=dev),
                    )
                    self.assertTrue(
                        torch.isfinite(ge_v4).all() and torch.isfinite(gx_v4).all()
                    )
                # Non-finite unselected operand does not leak 0*inf into shared time grad
                t_nf = torch.tensor([0.5], device=dev, requires_grad=True)
                x_nf = torch.tensor([[2.0, float("inf")]], device=dev)
                e_nf = torch.ones_like(x_nf)
                z_nf = AffineProbPath(
                    PolynomialConvexScheduler(0.375)
                ).epsilon_to_velocity(e_nf, x_nf, t_nf)
                (gt_nf,) = torch.autograd.grad(z_nf[0, 0], (t_nf,))
                torch.testing.assert_close(gt_nf.item(), -1.5, rtol=1e-5, atol=1e-5)
                # grad vs no_grad bitwise parity across all 4 conversions in both operand-grad & time-grad modes
                x_bp = torch.linspace(-1.0, 1.0, 32, device=dev).reshape(8, 4)
                y_bp = torch.linspace(0.5, 1.5, 32, device=dev).reshape(8, 4)
                t_bp = torch.linspace(0.1, 0.9, 8, device=dev)
                for p_bp in (
                    CondOTProbPath(),
                    AffineProbPath(PolynomialConvexScheduler(2.0)),
                ):
                    for name_bp in (
                        "target_to_velocity",
                        "epsilon_to_velocity",
                        "target_to_epsilon",
                        "epsilon_to_target",
                    ):
                        fn_bp = getattr(p_bp, name_bp)
                        with torch.no_grad():
                            ref_bp = fn_bp(y_bp, x_bp, t_bp)
                        for y_in, t_in in (
                            (y_bp.clone().requires_grad_(True), t_bp),
                            (y_bp, t_bp.clone().requires_grad_(True)),
                        ):
                            self.assertTrue(
                                torch.equal(fn_bp(y_in, x_bp, t_in).detach(), ref_bp)
                            )
                # x = t * finfo.max stays finite when t.requires_grad=True across all 4 CondOT ops
                for dt_m, num_m in ((torch.float32, 2039), (torch.float64, 3403)):
                    tm = torch.tensor(
                        [num_m / 4096.0], device=dev, dtype=dt_m, requires_grad=True
                    )
                    xm = (tm.detach() * torch.finfo(dt_m).max).clone()
                    zm = torch.zeros_like(xm)
                    for out_m in (
                        CondOTProbPath().epsilon_to_target(zm, xm, tm),
                        CondOTProbPath().target_to_epsilon(zm, xm, 1.0 - tm),
                        CondOTProbPath().epsilon_to_velocity(zm, xm, tm),
                        CondOTProbPath().target_to_velocity(xm, zm, 1.0 - tm),
                    ):
                        self.assertTrue(torch.isfinite(out_m).all())
                # Sibling _combine_convex_div check: Poly(1) & Poly(2) x = t^n * finfo.max stays finite under t.requires_grad
                for n_pm, k_pm in ((1.0, 2039), (2.0, 1320)):
                    t_pm = torch.tensor(
                        [k_pm / 4096.0],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    x_pm = (
                        (t_pm.detach() ** n_pm) * torch.finfo(torch.float32).max
                    ).clone()
                    z_pm = torch.zeros_like(x_pm)
                    out_pm = AffineProbPath(
                        PolynomialConvexScheduler(n_pm)
                    ).epsilon_to_target(z_pm, x_pm, t_pm)
                    self.assertTrue(torch.isfinite(out_pm).all())

                # Extreme VP(0, 1e40) FP32 & VP(0, 1e-310) FP64 velocity_to_epsilon at t = 1.0
                torch.testing.assert_close(
                    AffineProbPath(VPScheduler(0.0, 1e40))
                    .velocity_to_epsilon(
                        torch.ones(1, device=dev, dtype=torch.float32),
                        torch.zeros(1, device=dev, dtype=torch.float32),
                        torch.ones(1, device=dev, dtype=torch.float32),
                    )
                    .item(),
                    -math.sqrt(2.0) / 1e20,
                    rtol=1e-5,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    AffineProbPath(VPScheduler(0.0, 1e-310))
                    .velocity_to_epsilon(
                        torch.ones(1, device=dev, dtype=torch.float64),
                        torch.zeros(1, device=dev, dtype=torch.float64),
                        torch.ones(1, device=dev, dtype=torch.float64),
                    )
                    .item(),
                    -math.sqrt(2.0) / math.sqrt(1e-310),
                    rtol=1e-12,
                    atol=0.0,
                )

                # Tiny-n Poly(1e-30) FP32 target_to_velocity avoids d_alpha * diff underflow
                o_p30 = AffineProbPath(
                    PolynomialConvexScheduler(1e-30)
                ).target_to_velocity(
                    torch.tensor([1e-20], device=dev, dtype=torch.float32),
                    torch.zeros(1, device=dev, dtype=torch.float32),
                    torch.tensor([0.5], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    o_p30.item(),
                    (2.0 / math.log(2.0)) * 1e-20,
                    rtol=1e-5,
                    atol=0.0,
                )

                for sched_iso in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(0.5),
                    PolynomialConvexScheduler(2.0),
                    VPScheduler(0.1, 20.0),
                    VPScheduler(0.0, 20.0),
                    VPScheduler(20.0, 0.1),
                    LinearVPScheduler(),
                    CosineScheduler(),
                ):
                    path_iso = AffineProbPath(sched_iso)
                    for bad_t in (0.0, 1.0):
                        w = torch.tensor(
                            1.0, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        t_i = torch.tensor(
                            [bad_t, 0.5],
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        ps_i = path_iso.sample(
                            w * torch.ones((2, 2), device=dev, dtype=torch.float64),
                            w
                            * torch.full((2, 2), 2.0, device=dev, dtype=torch.float64),
                            t_i,
                        )
                        gw, gt = torch.autograd.grad(
                            ps_i.dx_t[1].sum(), (w, t_i), allow_unused=True
                        )
                        if gw is not None:
                            self.assertTrue(torch.isfinite(gw).all())
                        if gt is not None:
                            self.assertTrue(torch.isfinite(gt).all())
                            self.assertEqual(gt[0].item(), 0.0)
                        for mname in (
                            "target_to_velocity",
                            "epsilon_to_velocity",
                            "velocity_to_target",
                            "epsilon_to_target",
                            "velocity_to_epsilon",
                            "target_to_epsilon",
                        ):
                            w = torch.tensor(
                                1.0,
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            t_i = torch.tensor(
                                [bad_t, 0.5],
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            out_m = getattr(path_iso, mname)(
                                w * torch.ones((2, 2), device=dev, dtype=torch.float64),
                                w
                                * torch.full(
                                    (2, 2), 0.7, device=dev, dtype=torch.float64
                                ),
                                t_i,
                            )
                            gw, gt = torch.autograd.grad(
                                out_m[1].sum(), (w, t_i), allow_unused=True
                            )
                            if gw is not None:
                                self.assertTrue(torch.isfinite(gw).all())
                            if gt is not None:
                                self.assertTrue(torch.isfinite(gt).all())
                                self.assertEqual(gt[0].item(), 0.0)

    def test_v2_affine_column_time_alignment_coincident_poly_dx_and_zero_sync_fast_paths(
        self,
    ) -> None:
        """Verify column-t (B, 1) alignment, shared-state (4,) + (3, 1), Poly(0.15) coincident dx_t, and zero-sync VP/LinearVP/Poly fast paths."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        schedulers = (
            CondOTScheduler(),
            PolynomialConvexScheduler(2.0),
            CosineScheduler(),
            LinearVPScheduler(),
            VPScheduler(),
        )
        conversions = (
            "target_to_velocity",
            "epsilon_to_velocity",
            "velocity_to_target",
            "epsilon_to_target",
            "velocity_to_epsilon",
            "target_to_epsilon",
        )
        for dev in devices:
            with self.subTest(device=dev, case="column_t_1d_states_all_30_pairs"):
                a_1d = torch.tensor([1.0, 2.0, 3.0], device=dev, dtype=torch.float64)
                b_1d = torch.tensor([0.2, 0.5, 0.8], device=dev, dtype=torch.float64)
                t_flat = torch.tensor([0.2, 0.5, 0.8], device=dev, dtype=torch.float64)
                t_col = t_flat.unsqueeze(-1)
                t_col3 = t_flat.reshape(3, 1, 1)
                a_sh = torch.tensor(
                    [1.0, 2.0, 3.0, 4.0], device=dev, dtype=torch.float64
                )
                b_sh = torch.tensor(
                    [0.1, 0.2, 0.3, 0.4], device=dev, dtype=torch.float64
                )
                for sched in schedulers:
                    path = AffineProbPath(sched)
                    for name in conversions:
                        fn = getattr(path, name)
                        ref = fn(a_1d, b_1d, t_flat)
                        got_col = fn(a_1d, b_1d, t_col)
                        got_col3 = fn(a_1d, b_1d, t_col3)
                        self.assertEqual(tuple(got_col.shape), (3,))
                        self.assertEqual(tuple(got_col3.shape), (3,))
                        torch.testing.assert_close(got_col, ref, rtol=0.0, atol=0.0)
                        torch.testing.assert_close(got_col3, ref, rtol=0.0, atol=0.0)
                        got_sh = fn(a_sh, b_sh, t_col)
                        self.assertEqual(tuple(got_sh.shape), (3, 4))
                        with self.assertRaises(ValueError):
                            fn(
                                a_1d,
                                b_1d,
                                torch.full(
                                    (3, 2), 0.5, device=dev, dtype=torch.float64
                                ),
                            )

            with self.subTest(device=dev, case="coincident_endpoints_dx_t_and_grads"):
                t_na = torch.nextafter(
                    torch.tensor([0.0], device=dev, dtype=torch.float32),
                    torch.tensor([1.0], device=dev, dtype=torch.float32),
                )
                x20 = torch.tensor([[20.0]], device=dev, dtype=torch.float32)
                s_na = AffineProbPath(PolynomialConvexScheduler(0.15)).sample(
                    x20, x20, t_na
                )
                self.assertTrue(torch.equal(s_na.dx_t, torch.zeros_like(x20)))
                s_big = AffineProbPath(PolynomialConvexScheduler(0.15)).sample(
                    torch.tensor([[-3e38]], device=dev, dtype=torch.float32),
                    torch.tensor([[3e38]], device=dev, dtype=torch.float32),
                    torch.tensor([1.0], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    s_big.dx_t.item(), 0.9e38, rtol=1e-5, atol=0.0
                )
                x0_g = torch.tensor(
                    [[1.5]], device=dev, dtype=torch.float64, requires_grad=True
                )
                x1_g = torch.tensor(
                    [[1.5]], device=dev, dtype=torch.float64, requires_grad=True
                )
                t_g = torch.tensor([0.3], device=dev, dtype=torch.float64)
                s_p2 = AffineProbPath(PolynomialConvexScheduler(2.0)).sample(
                    x0_g, x1_g, t_g
                )
                self.assertEqual(s_p2.dx_t.item(), 0.0)
                gx0, gx1 = torch.autograd.grad(s_p2.dx_t.sum(), (x0_g, x1_g))
                torch.testing.assert_close(gx1.item(), 0.6, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(gx0.item(), -0.6, rtol=0.0, atol=1e-12)
                x_cos = torch.tensor([[2.0]], device=dev, dtype=torch.float64)
                s_cos = AffineProbPath(CosineScheduler()).sample(
                    x_cos, x_cos, torch.tensor([1.0], device=dev, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    s_cos.dx_t.item(), -math.pi, rtol=0.0, atol=1e-12
                )

            with self.subTest(device=dev, case="no_grad_fast_paths_and_cuda_zero_sync"):
                x0_e = torch.tensor([[0.0, 2.0], [1.0, 0.0]], device=dev)
                x1_e = torch.tensor([[3.0, 4.0], [5.0, 6.0]], device=dev)
                t_e = torch.tensor([0.5, 1.0], device=dev)
                with torch.no_grad():
                    for s_e, exp_11 in (
                        (VPScheduler(), 0.3),
                        (LinearVPScheduler(), 6.0),
                    ):
                        out_e = AffineProbPath(s_e).sample(x0_e, x1_e, t_e)
                        torch.testing.assert_close(
                            out_e.dx_t[1, 1].item(), exp_11, rtol=1e-5, atol=1e-5
                        )
                        self.assertTrue(torch.isneginf(out_e.dx_t[1, 0]))
                    if dev == "cuda":
                        prev_sync = torch.cuda.get_sync_debug_mode()
                        torch.cuda.set_sync_debug_mode("error")
                        try:
                            for s_z in (
                                VPScheduler(),
                                LinearVPScheduler(),
                                PolynomialConvexScheduler(2.0),
                            ):
                                _ = AffineProbPath(s_z).sample(x0_e, x1_e, t_e)
                            _ = AffineProbPath(
                                PolynomialConvexScheduler(2.0)
                            ).target_to_velocity(x1_e, x0_e, t_e)
                        finally:
                            torch.cuda.set_sync_debug_mode(prev_sync)
            # 4. Edge regressions: uint8/int8 Poly(0.5), grad-mode large opposite endpoints,
            #    symmetric Poly(2) x0==x1 == exact 0, complex64 LinearVP/VP at t=1,
            #    0-D scalar states + 1-D/2-D t, and make_fx(tracing_mode="fake")!
            with self.subTest(device=dev, case="edge_regressions_all_6"):
                # (1) uint8 / int8 promotion before subtraction
                s_u8 = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    torch.tensor([[255]], device=dev, dtype=torch.uint8),
                    torch.tensor([[0]], device=dev, dtype=torch.uint8),
                    torch.tensor([0.25], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    s_u8.dx_t.item(), -255.0, rtol=1e-6, atol=1e-6
                )
                # (2) Poly(0.5) large opposite-sign endpoints with requires_grad=True
                x0_lg = torch.tensor(
                    [[-(2.0**127)]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                x1_lg = torch.tensor(
                    [[2.0**127]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                s_lg = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    x0_lg, x1_lg, torch.tensor([1.0], device=dev, dtype=torch.float32)
                )
                torch.testing.assert_close(
                    s_lg.dx_t.item(), 2.0**127, rtol=1e-5, atol=0.0
                )
                # (3) Poly(2) x0 == x1 symmetric exact 0 across FP16/BF16/FP32
                for dt_sym in (torch.float16, torch.bfloat16, torch.float32):
                    x_eq = torch.full((2, 16), 123.45, device=dev, dtype=dt_sym)
                    s_eq = AffineProbPath(PolynomialConvexScheduler(2.0)).sample(
                        x_eq,
                        x_eq,
                        torch.tensor([0.7, 0.9], device=dev, dtype=dt_sym),
                    )
                    self.assertTrue(torch.equal(s_eq.dx_t, torch.zeros_like(x_eq)))
                # (4) Complex64 LinearVP & VP at t=1 with x0=0j stays finite (no NaN)
                x0_c = torch.tensor([[0.0j]], device=dev, dtype=torch.complex64)
                x1_c = torch.tensor([[1.0 + 1.0j]], device=dev, dtype=torch.complex64)
                t1_f = torch.tensor([1.0], device=dev, dtype=torch.float32)
                torch.testing.assert_close(
                    AffineProbPath(LinearVPScheduler()).sample(x0_c, x1_c, t1_f).dx_t,
                    x1_c,
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    AffineProbPath(VPScheduler(0.1, 20.0))
                    .sample(x0_c, x1_c, t1_f)
                    .dx_t,
                    0.05 * x1_c,
                    rtol=1e-6,
                    atol=1e-6,
                )
                # (5) 0-D scalar states with 1-D and 2-D t keep standard scalar broadcasting
                t_sc = torch.tensor([0.25, 0.5, 0.75], device=dev)
                out_sc = CondOTProbPath().velocity_to_target(
                    torch.tensor(1.0, device=dev),
                    torch.tensor(2.0, device=dev),
                    t_sc,
                )
                torch.testing.assert_close(
                    out_sc,
                    torch.tensor([2.75, 2.5, 2.25], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                out_sc2 = CondOTProbPath().velocity_to_target(
                    torch.tensor(1.0, device=dev),
                    torch.tensor(2.0, device=dev),
                    t_sc[:, None],
                )
                self.assertEqual(tuple(out_sc2.shape), (3, 1))
                # (6) make_fx(tracing_mode="fake") traces Poly(0.5), LinearVP, and Poly(0.5) t2v
                from torch.fx.experimental.proxy_tensor import make_fx

                for sched_fx in (
                    PolynomialConvexScheduler(0.5),
                    LinearVPScheduler(),
                ):
                    p_fx = AffineProbPath(sched_fx)
                    gm_s = make_fx(
                        lambda a, b, tm: p_fx.sample(a, b, tm).dx_t,
                        tracing_mode="fake",
                    )(
                        torch.tensor([[1.0], [2.0]], device=dev),
                        torch.tensor([[3.0], [4.0]], device=dev),
                        torch.tensor([0.25, 0.75], device=dev),
                    )
                    self.assertTrue(
                        torch.isfinite(
                            gm_s(
                                torch.tensor([[1.0], [2.0]], device=dev),
                                torch.tensor([[3.0], [4.0]], device=dev),
                                torch.tensor([0.25, 0.75], device=dev),
                            )
                        ).all()
                    )
                p_p05 = AffineProbPath(PolynomialConvexScheduler(0.5))
                gm_t2v = make_fx(
                    lambda a, b, tm: p_p05.target_to_velocity(a, b, tm),
                    tracing_mode="fake",
                )(
                    torch.tensor([[1.0], [2.0]], device=dev),
                    torch.tensor([[3.0], [4.0]], device=dev),
                    torch.tensor([0.25, 0.75], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(
                        gm_t2v(
                            torch.tensor([[1.0], [2.0]], device=dev),
                            torch.tensor([[3.0], [4.0]], device=dev),
                            torch.tensor([0.25, 0.75], device=dev),
                        )
                    ).all()
                )
                # (7) Native forward_ad dual tensors under no_grad (both x and t tangents)
                fw = torch.autograd.forward_ad
                with torch.no_grad():
                    for n_fad in (2.0, 0.5):
                        p_fad = AffineProbPath(PolynomialConvexScheduler(n_fad))
                        xf = torch.ones((1, 1), device=dev, dtype=torch.float32)
                        zf = torch.zeros_like(xf)
                        tf = torch.tensor([0.25], device=dev, dtype=torch.float32)
                        with fw.dual_level():
                            y_dx = p_fad.target_to_velocity(
                                fw.make_dual(xf, torch.ones_like(xf)), zf, tf
                            )
                            pr_x, tan_x = fw.unpack_dual(y_dx)
                            self.assertIsNotNone(tan_x)
                            self.assertTrue(
                                torch.isfinite(pr_x).all()
                                and torch.isfinite(tan_x).all()
                            )
                            y_dt = p_fad.target_to_velocity(
                                xf, zf, fw.make_dual(tf, torch.ones_like(tf))
                            )
                            pr_t, tan_t = fw.unpack_dual(y_dt)
                            self.assertIsNotNone(tan_t)
                            self.assertTrue(
                                torch.isfinite(pr_t).all()
                                and torch.isfinite(tan_t).all()
                            )
                            if n_fad == 2.0:
                                torch.testing.assert_close(
                                    pr_x.item(), 8.0 / 15.0, rtol=1e-5, atol=1e-5
                                )
                                torch.testing.assert_close(
                                    tan_x.item(), 8.0 / 15.0, rtol=1e-5, atol=1e-5
                                )
                                torch.testing.assert_close(
                                    tan_t.item(), 544.0 / 225.0, rtol=1e-5, atol=1e-5
                                )
                # (8) Poly(0.5) unselected row diff_x overflow at safe_da >= 1.0 leaks no NaN into t.grad
                x0_u = torch.tensor(
                    [[-(2.0**127)], [1.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                x1_u = torch.tensor(
                    [[2.0**127], [2.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                t_u = torch.tensor(
                    [0.25, 0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                s_u = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    x0_u, x1_u, t_u
                )
                (gt_u,) = torch.autograd.grad(s_u.dx_t[1].sum(), (t_u,))
                self.assertTrue(torch.isfinite(gt_u).all())
                self.assertEqual(gt_u[0].item(), 0.0)
                # (9) Extreme VP(0, 1e12) and VP(2e5, 2e5) fp16 at t=1 keep inf*0 -> 0 and no grad leak
                t_vp1 = torch.tensor(
                    [1.0, 0.5], device=dev, dtype=torch.float16, requires_grad=True
                )
                x0_vp1 = torch.tensor(
                    [[0.0], [1.0]],
                    device=dev,
                    dtype=torch.float16,
                    requires_grad=True,
                )
                x1_vp1 = torch.tensor(
                    [[1.0], [2.0]],
                    device=dev,
                    dtype=torch.float16,
                    requires_grad=True,
                )
                s_vp1 = AffineProbPath(VPScheduler(0.0, 1e12)).sample(
                    x0_vp1, x1_vp1, t_vp1
                )
                (gx0_vp1,) = torch.autograd.grad(s_vp1.dx_t[1].sum(), (x0_vp1,))
                self.assertEqual(s_vp1.dx_t[0].item(), 0.0)
                self.assertEqual(gx0_vp1[0].item(), 0.0)
                s_vp2 = AffineProbPath(VPScheduler(2e5, 2e5)).sample(
                    torch.zeros((1, 2), device=dev, dtype=torch.float16),
                    torch.zeros((1, 2), device=dev, dtype=torch.float16),
                    torch.tensor([1.0], device=dev, dtype=torch.float16),
                )
                self.assertTrue(torch.equal(s_vp2.dx_t, torch.zeros_like(s_vp2.dx_t)))
                # (10) Real (default) make_fx traces Poly(0.5), LinearVP, VP, and Poly(0.5) t2v on 2.1.2+
                for sched_rfx in (
                    PolynomialConvexScheduler(0.5),
                    LinearVPScheduler(),
                    VPScheduler(),
                ):
                    p_rfx = AffineProbPath(sched_rfx)
                    gm_r = make_fx(
                        lambda a, b, tm: p_rfx.sample(a, b, tm).dx_t,
                    )(
                        torch.tensor([[1.0], [2.0]], device=dev),
                        torch.tensor([[3.0], [4.0]], device=dev),
                        torch.tensor([0.25, 0.75], device=dev),
                    )
                    self.assertTrue(
                        torch.isfinite(
                            gm_r(
                                torch.tensor([[1.0], [2.0]], device=dev),
                                torch.tensor([[3.0], [4.0]], device=dev),
                                torch.tensor([0.25, 0.75], device=dev),
                            )
                        ).all()
                    )
                gm_rt2v = make_fx(
                    lambda a, b, tm: p_p05.target_to_velocity(a, b, tm),
                )(
                    torch.tensor([[1.0], [2.0]], device=dev),
                    torch.tensor([[3.0], [4.0]], device=dev),
                    torch.tensor([0.25, 0.75], device=dev),
                )
                self.assertTrue(
                    torch.isfinite(
                        gm_rt2v(
                            torch.tensor([[1.0], [2.0]], device=dev),
                            torch.tensor([[3.0], [4.0]], device=dev),
                            torch.tensor([0.25, 0.75], device=dev),
                        )
                    ).all()
                )
                # (11) BF16 Poly(0.5) opposite endpoints +-2^127 at t=1 stay finite without unselected NaN leak
                x0_bf = torch.tensor(
                    [[-(2.0**127)], [1.0]],
                    device=dev,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                x1_bf = torch.tensor(
                    [[2.0**127], [2.0]],
                    device=dev,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                t_bf = torch.tensor(
                    [1.0, 0.5],
                    device=dev,
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                s_bf = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                    x0_bf, x1_bf, t_bf
                )
                (gt_bf,) = torch.autograd.grad(s_bf.dx_t[1].sum(), (t_bf,))
                self.assertTrue(torch.isfinite(s_bf.dx_t).all())
                self.assertTrue(torch.isfinite(gt_bf).all())
                self.assertEqual(gt_bf[0].item(), 0.0)

    def test_v2_p2a_vp_sample_grad_mixed_combine_complex_condot_subnormal_poly_and_coverage(
        self,
    ) -> None:
        """Verify VP/LinearVP sample grad parity & create_graph, mixed FP16+FP32 _combine, complex CondOT grad isolation, subnormal Poly dx_t, and uncovered branches."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Inherited bug (a): mixed-dtype FP16 + FP32 _combine in LinearVP & Cosine epsilon_to_velocity
            with self.subTest(device=dev, case="mixed_fp16_fp32_combine_no_overflow"):
                eps32 = torch.tensor([0.0], device=dev, dtype=torch.float32)
                xt16 = torch.tensor([32.0], device=dev, dtype=torch.float16)
                t16_col = torch.tensor(
                    [[2.0**-12], [0.5]], device=dev, dtype=torch.float16
                )
                for sched, exp0, exp1 in (
                    (LinearVPScheduler(), 131072.0, 64.0),
                    (CosineScheduler(), 131071.992, 50.25),
                ):
                    out_m = AffineProbPath(sched).epsilon_to_velocity(
                        eps32, xt16, t16_col
                    )
                    self.assertEqual(out_m.dtype, torch.float32)
                    torch.testing.assert_close(
                        out_m[0, 0].item(), exp0, rtol=1e-4, atol=1e-2
                    )
                    torch.testing.assert_close(
                        out_m[1, 0].item(), exp1, rtol=1e-3, atol=1e-3
                    )

            # 2. Inherited bug (b): complex64/128 CondOT singular-row backward isolation
            for cdt in (torch.complex64, torch.complex128):
                with self.subTest(
                    device=dev, case="complex_condot_singular_grad", dtype=cdt
                ):
                    eps_c = torch.tensor(
                        [1.0j], device=dev, dtype=cdt, requires_grad=True
                    )
                    xt_c = torch.tensor(
                        [2.0j], device=dev, dtype=cdt, requires_grad=True
                    )
                    t_c = torch.tensor(
                        [[0.0], [0.5]],
                        device=dev,
                        dtype=(
                            torch.float32 if cdt == torch.complex64 else torch.float64
                        ),
                    )
                    v_c = CondOTProbPath().epsilon_to_velocity(eps_c, xt_c, t_c)
                    ge_c, gx_c = torch.autograd.grad(v_c[1].imag.sum(), (eps_c, xt_c))
                    torch.testing.assert_close(
                        ge_c, torch.tensor([-2.0j], device=dev, dtype=cdt)
                    )
                    torch.testing.assert_close(
                        gx_c, torch.tensor([2.0j], device=dev, dtype=cdt)
                    )
                    # Also check complex target_to_epsilon at t=[[1.0], [0.5]]
                    x1_c = torch.tensor(
                        [1.0j], device=dev, dtype=cdt, requires_grad=True
                    )
                    xt2_c = torch.tensor(
                        [2.0j], device=dev, dtype=cdt, requires_grad=True
                    )
                    t2_c = torch.tensor(
                        [[1.0], [0.5]],
                        device=dev,
                        dtype=(
                            torch.float32 if cdt == torch.complex64 else torch.float64
                        ),
                    )
                    e_c = CondOTProbPath().target_to_epsilon(x1_c, xt2_c, t2_c)
                    gx1_c, gxt2_c = torch.autograd.grad(
                        e_c[1].imag.sum(), (x1_c, xt2_c)
                    )
                    torch.testing.assert_close(
                        gx1_c, torch.tensor([-1.0j], device=dev, dtype=cdt)
                    )
                    torch.testing.assert_close(
                        gxt2_c, torch.tensor([2.0j], device=dev, dtype=cdt)
                    )

            # 3. Extreme subnormal Poly(n < 1) positive-t derivatives & scaled products
            with self.subTest(device=dev, case="subnormal_poly_sample_dx_t"):
                # Poly(1/16), t = 2^-140, x0 = 0, x1 = 1 -> finite 2.023331e38 (not +inf)
                s_140 = AffineProbPath(PolynomialConvexScheduler(1.0 / 16.0)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.float32),
                    torch.ones((1, 1), device=dev, dtype=torch.float32),
                    torch.tensor([2.0**-140], device=dev, dtype=torch.float32),
                )
                self.assertTrue(torch.isfinite(s_140.dx_t).all())
                torch.testing.assert_close(
                    s_140.dx_t.item(),
                    (1.0 / 16.0) * (2.0 ** (-140.0 * (1.0 / 16.0 - 1.0))),
                    rtol=1e-4,
                    atol=0.0,
                )
                # Poly(0.01), t = 2^-149, x0 = 0, x1 = 2^-149 -> finite 0.0035601255 (not +inf)
                s_149 = AffineProbPath(PolynomialConvexScheduler(0.01)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.float32),
                    torch.tensor([[2.0**-149]], device=dev, dtype=torch.float32),
                    torch.tensor([2.0**-149], device=dev, dtype=torch.float32),
                )
                self.assertTrue(torch.isfinite(s_149.dx_t).all())
                torch.testing.assert_close(
                    s_149.dx_t.item(),
                    0.01 * (2.0 ** (-149.0 * 0.01)),
                    rtol=1e-4,
                    atol=0.0,
                )
                # FP64 Poly(0.01), t = 2^-1074, x1 = 2^-1074 -> finite 5.84706e-6
                s_1074 = AffineProbPath(PolynomialConvexScheduler(0.01)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.float64),
                    torch.tensor([[2.0**-1074]], device=dev, dtype=torch.float64),
                    torch.tensor([2.0**-1074], device=dev, dtype=torch.float64),
                )
                self.assertTrue(torch.isfinite(s_1074.dx_t).all())
                torch.testing.assert_close(
                    s_1074.dx_t.item(),
                    0.01 * (2.0 ** (-1074.0 * 0.01)),
                    rtol=1e-6,
                    atol=0.0,
                )
                # BF16 Poly(0.01), t = 2^-132, x0 = 0, x1 = 1 -> finite ~2.18e37
                s_bf132 = AffineProbPath(PolynomialConvexScheduler(0.01)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.bfloat16),
                    torch.ones((1, 1), device=dev, dtype=torch.bfloat16),
                    torch.tensor([2.0**-132], device=dev, dtype=torch.bfloat16),
                )
                self.assertTrue(torch.isfinite(s_bf132.dx_t).all())

            # 4. VP/LinearVP sample grad (_ZeroSafeScaleMulSampleFn): x1-only grad, x0+x1+t grad,
            #    broadcast x0/x1, endpoint t=1 isolation, and create_graph=True 2nd-order grads!
            with self.subTest(device=dev, case="vp_lvp_sample_grad_custom_fn"):
                for sched_vp in (
                    VPScheduler(),
                    LinearVPScheduler(),
                    VPScheduler(2e5, 2e5),
                ):
                    path = AffineProbPath(sched_vp)
                    dt_s = (
                        torch.float16
                        if isinstance(sched_vp, VPScheduler)
                        and sched_vp.beta_min == 2e5
                        else torch.float64
                    )
                    x0_s = torch.tensor(
                        [[0.0, 1.0], [2.0, -1.0]],
                        device=dev,
                        dtype=dt_s,
                        requires_grad=True,
                    )
                    x1_s = torch.tensor(
                        [[0.0, 3.0], [-2.0, 4.0]],
                        device=dev,
                        dtype=dt_s,
                        requires_grad=True,
                    )
                    t_s = torch.tensor(
                        [1.0, 0.4], device=dev, dtype=dt_s, requires_grad=True
                    )
                    ps = path.sample(x0_s, x1_s, t_s)
                    self.assertTrue(torch.isfinite(ps.dx_t[1]).all())
                    gx0, gx1, gt = torch.autograd.grad(
                        ps.dx_t[1].sum(),
                        (x0_s, x1_s, t_s),
                        create_graph=(dt_s == torch.float64),
                    )
                    self.assertTrue(
                        torch.isfinite(gx0).all()
                        and torch.isfinite(gx1).all()
                        and torch.isfinite(gt).all()
                    )
                    self.assertTrue(torch.equal(gx0[0], torch.zeros_like(gx0[0])))
                    if dt_s == torch.float64:
                        # 2nd-order derivative through _ZeroSafeScaleMulSampleFn
                        (g2_t,) = torch.autograd.grad(
                            (gx0.sum() + gx1.sum() + gt.sum()), (t_s,)
                        )
                        self.assertTrue(torch.isfinite(g2_t).all())
                    # Also x1-only grad (typical training call where x0, t do not require grad)
                    x1_only = torch.tensor(
                        [[1.0, 2.0], [3.0, 4.0]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    ps_o = path.sample(
                        torch.zeros_like(x1_only),
                        x1_only,
                        torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32),
                    )
                    (gx1_o,) = torch.autograd.grad(ps_o.dx_t[1].sum(), (x1_only,))
                    self.assertTrue(torch.isfinite(gx1_o).all())
                    self.assertTrue(torch.equal(gx1_o[0], torch.zeros_like(gx1_o[0])))

            # 5. Targeted branch coverage for affine.py: _combine_div half & bool inputs,
            #    _condot_diff_div integer operands, broadcast _combine_diff_div CPU/CUDA, and meta proxy guard!
            with self.subTest(device=dev, case="affine_branch_coverage_targets"):
                from flow_matching.path.affine import (
                    _align_coef_to_rank,
                    _broadcasts_into,
                    _is_proxy_or_fake,
                )

                # _combine_div half-precision & bool x (via CosineScheduler target_to_epsilon)
                cos_p = AffineProbPath(CosineScheduler())
                out_ch = cos_p.target_to_epsilon(
                    torch.ones((2, 2), device=dev, dtype=torch.float16),
                    torch.zeros((2, 2), device=dev, dtype=torch.float16),
                    torch.tensor([0.25, 0.75], device=dev, dtype=torch.float16),
                )
                self.assertEqual(out_ch.dtype, torch.float16)
                out_cb = cos_p.target_to_epsilon(
                    torch.ones((2, 2), device=dev, dtype=torch.float32),
                    torch.tensor([[True, False], [False, True]], device=dev),
                    torch.tensor([0.25, 0.75], device=dev, dtype=torch.float32),
                )
                self.assertTrue(torch.isfinite(out_cb).all())
                # _condot_diff_div integer operands
                out_ci = CondOTProbPath().target_to_velocity(
                    torch.tensor([[2, 4]], device=dev, dtype=torch.int64),
                    torch.tensor([[0, 2]], device=dev, dtype=torch.int64),
                    torch.tensor([0], device=dev, dtype=torch.int64),
                )
                self.assertTrue(torch.isfinite(out_ci).all())
                # _combine_diff_div broadcast-shaped operands & overflow fallback under no_grad
                p2 = AffineProbPath(PolynomialConvexScheduler(2.0))
                with torch.no_grad():
                    out_br = p2.target_to_velocity(
                        torch.ones((2, 1), device=dev),
                        torch.zeros((2, 4), device=dev),
                        torch.tensor([0.25, 0.5], device=dev),
                    )
                    self.assertEqual(tuple(out_br.shape), (2, 4))
                    out_ov_ng = AffineProbPath(
                        PolynomialConvexScheduler(0.5)
                    ).epsilon_to_velocity(
                        torch.tensor([[-3e38]], device=dev),
                        torch.tensor([[3e38]], device=dev),
                        torch.tensor([1.0], device=dev),
                    )
                    torch.testing.assert_close(
                        out_ov_ng.item(), 3e38, rtol=1e-5, atol=0.0
                    )
                # _is_proxy_or_fake on meta tensor, _broadcasts_into mismatch cases, _align_coef_to_rank
                self.assertTrue(_is_proxy_or_fake(torch.empty((2,), device="meta")))
                self.assertFalse(
                    _broadcasts_into(
                        torch.Size([2, 3]), torch.empty((2, 3, 4), device=dev)
                    )
                )
                self.assertFalse(
                    _broadcasts_into(
                        torch.Size([2, 3]), torch.empty((2, 4), device=dev)
                    )
                )
                self.assertEqual(
                    tuple(
                        _align_coef_to_rank(
                            torch.ones((1, 1), device=dev), torch.Size([3])
                        ).shape
                    ),
                    (1,),
                )
                from flow_matching.path.affine import _ZeroSafeScaleMulSampleFn

                sc_b = torch.tensor(
                    [[2.0], [float("inf")]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                xb_b = torch.tensor(
                    [[3.0], [0.0]], device=dev, dtype=torch.float16, requires_grad=True
                )
                out_z = _ZeroSafeScaleMulSampleFn.apply(sc_b, xb_b, False)
                self.assertEqual(out_z[1, 0].item(), 0.0)
                gsc_b, gxb_b = torch.autograd.grad(out_z.sum(), (sc_b, xb_b))
                self.assertTrue(
                    torch.isfinite(gsc_b).all() and torch.isfinite(gxb_b).all()
                )
                sc_b2 = torch.tensor(
                    [[2.0, 3.0], [1.0, 4.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                xb_b2 = torch.tensor(
                    [[5.0], [6.0]], device=dev, dtype=torch.float32, requires_grad=True
                )
                out_z2 = _ZeroSafeScaleMulSampleFn.apply(sc_b2, xb_b2, True)
                gsc2, gxb2 = torch.autograd.grad(out_z2.sum(), (sc_b2, xb_b2))
                torch.testing.assert_close(
                    gxb2, torch.tensor([[5.0], [5.0]], device=dev)
                )
                torch.testing.assert_close(
                    gsc2, torch.tensor([[5.0, 5.0], [6.0, 6.0]], device=dev)
                )
                vp_p = AffineProbPath(VPScheduler())
                x0_v = torch.tensor(
                    [[[0.0, 1.0], [2.0, 3.0]]], device=dev, requires_grad=True
                )
                x1_v = torch.tensor(
                    [[[1.0, 2.0], [3.0, 4.0]]], device=dev, requires_grad=True
                )
                t_v = torch.tensor([[1.0, 0.5]], device=dev, requires_grad=True)
                out_vm = torch.func.vmap(lambda a, b, tm: vp_p.sample(a, b, tm).dx_t)(
                    x0_v, x1_v, t_v
                )
                self.assertTrue(torch.isfinite(out_vm[:, 1]).all())
                with torch.no_grad():
                    out_vm_ng = torch.func.vmap(
                        lambda a, b, tm: vp_p.sample(a, b, tm).dx_t
                    )(x0_v.detach(), x1_v.detach(), t_v.detach())
                    self.assertTrue(torch.isfinite(out_vm_ng[:, 1]).all())
                    out_vm_ex = torch.func.vmap(
                        lambda a, b, tm: AffineProbPath(VPScheduler(2e5, 2e5))
                        .sample(a, b, tm)
                        .dx_t
                    )(
                        torch.zeros((1, 2, 2), device=dev, dtype=torch.float16),
                        torch.zeros((1, 2, 2), device=dev, dtype=torch.float16),
                        torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float16),
                    )
                    self.assertTrue(torch.equal(out_vm_ex, torch.zeros_like(out_vm_ex)))
                    s_ex = AffineProbPath(VPScheduler(2e5, 2e5)).sample(
                        torch.zeros((2, 1), device=dev, dtype=torch.float16),
                        torch.zeros((2, 3), device=dev, dtype=torch.float16),
                        torch.tensor([1.0, 0.0], device=dev, dtype=torch.float16),
                    )
                    self.assertTrue(torch.equal(s_ex.dx_t, torch.zeros_like(s_ex.dx_t)))
                    s_ov = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                        torch.tensor([[-(2.0**127)]], device=dev, dtype=torch.float32),
                        torch.tensor([[2.0**127]], device=dev, dtype=torch.float32),
                        torch.tensor([1.0], device=dev, dtype=torch.float32),
                    )
                    torch.testing.assert_close(
                        s_ov.dx_t.item(), 2.0**127, rtol=1e-5, atol=0.0
                    )
                    # _combine_diff_div broadcast overflow (x_w (1, 1) vs y_w (1, 2))
                    out_ov_br = AffineProbPath(
                        PolynomialConvexScheduler(0.5)
                    ).epsilon_to_velocity(
                        torch.tensor([[-3e38]], device=dev),
                        torch.tensor([[3e38, 3e38]], device=dev),
                        torch.tensor([1.0], device=dev),
                    )
                    torch.testing.assert_close(
                        out_ov_br,
                        torch.full((1, 2), 3e38, device=dev),
                        rtol=1e-5,
                        atol=0.0,
                    )
                # x0-only grad on VP(2e5, 2e5) FP16 & LinearVP (covers non-grad da_term paths)
                x0_exg = torch.tensor(
                    [[0.0, 1.0], [2.0, 3.0]],
                    device=dev,
                    dtype=torch.float16,
                    requires_grad=True,
                )
                s_exg = AffineProbPath(VPScheduler(2e5, 2e5)).sample(
                    x0_exg,
                    torch.zeros_like(x0_exg),
                    torch.tensor([1.0, 0.5], device=dev, dtype=torch.float16),
                )
                (gx0_exg,) = torch.autograd.grad(s_exg.dx_t[1].sum(), (x0_exg,))
                self.assertTrue(torch.isfinite(gx0_exg).all())
                x0_lvg = torch.tensor(
                    [[0.0, 1.0], [2.0, 3.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                s_lvg = AffineProbPath(LinearVPScheduler()).sample(
                    x0_lvg,
                    torch.ones_like(x0_lvg),
                    torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32),
                )
                (gx0_lvg,) = torch.autograd.grad(s_lvg.dx_t[1].sum(), (x0_lvg,))
                self.assertTrue(torch.isfinite(gx0_lvg).all())
                # Complex Cosine/LinearVP/VP real-coefficient _combine/_combine_div singular-row grad isolation
                w_cx = torch.tensor([1.0 + 2.0j], device=dev, requires_grad=True)
                z_cx = torch.tensor([2.0 - 1.0j], device=dev, requires_grad=True)
                v_cx = AffineProbPath(CosineScheduler()).target_to_epsilon(
                    w_cx.expand(2, 1),
                    z_cx.expand(2, 1),
                    torch.tensor([1.0, 0.5], device=dev),
                )
                gw_cx, gz_cx = torch.autograd.grad(v_cx[1].real.sum(), (w_cx, z_cx))
                self.assertTrue(
                    torch.isfinite(gw_cx.real).all()
                    and torch.isfinite(gz_cx.real).all()
                )
                # _ZeroSafeScaleMulSampleFn squared-loss non-finite grad_out isolation on singular row
                w_sq = torch.tensor(1.0, device=dev, requires_grad=True)
                v_sq = (
                    AffineProbPath(LinearVPScheduler())
                    .sample(
                        w_sq.expand(2),
                        torch.tensor([1.0, 2.0], device=dev),
                        torch.tensor([1.0, 0.5], device=dev),
                    )
                    .dx_t
                )
                (gw_sq,) = torch.autograd.grad(v_sq.square().sum(), (w_sq,))
                self.assertTrue(torch.isfinite(gw_sq).all())
                # VP batch-independent cancellation (symmetric mul + add without FMA drift)
                t_can = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
                so_can = VPScheduler()(t_can)
                dx_can_1 = (
                    AffineProbPath(VPScheduler())
                    .sample(so_can.d_alpha_t, -so_can.d_sigma_t, t_can)
                    .dx_t
                )
                dx_can_2 = (
                    AffineProbPath(VPScheduler())
                    .sample(
                        torch.cat([so_can.d_alpha_t, torch.zeros_like(t_can)]),
                        torch.cat([-so_can.d_sigma_t, torch.zeros_like(t_can)]),
                        torch.cat([t_can, torch.ones_like(t_can)]),
                    )
                    .dx_t[:1]
                )
                self.assertTrue(torch.equal(dx_can_1, dx_can_2))
                # inference_mode t and post-sample mutated t stay safe for backward
                from flow_matching.path.scheduler import Scheduler, SchedulerOutput

                class _IdDerivSched(Scheduler):
                    def __call__(self, tm: torch.Tensor) -> SchedulerOutput:
                        return SchedulerOutput(
                            alpha_t=tm, sigma_t=1.0 - tm, d_alpha_t=tm, d_sigma_t=tm
                        )

                    def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                        return snr

                with torch.inference_mode():
                    t_inf = torch.tensor([1.0, 0.5], device=dev)
                x0_im = torch.tensor([[1.0], [2.0]], device=dev, requires_grad=True)
                x1_im = torch.tensor([[3.0], [4.0]], device=dev, requires_grad=True)
                ps_im = AffineProbPath(_IdDerivSched()).sample(x0_im, x1_im, t_inf)
                gx0_im, gx1_im = torch.autograd.grad(ps_im.dx_t.sum(), (x0_im, x1_im))
                self.assertTrue(
                    torch.isfinite(gx0_im).all() and torch.isfinite(gx1_im).all()
                )
                t_mut = torch.tensor([1.0, 0.5], device=dev)
                ps_mut = AffineProbPath(_IdDerivSched()).sample(x0_im, x1_im, t_mut)
                t_mut.fill_(99.0)
                gx0_m, gx1_m = torch.autograd.grad(ps_mut.dx_t.sum(), (x0_im, x1_im))
                self.assertTrue(
                    torch.isfinite(gx0_m).all() and torch.isfinite(gx1_m).all()
                )
                # Subnormal Poly(n < 1) grad isolation when exp overflows and t requires grad
                for n_sub, t0_sub, x1_0 in (
                    (0.01, 2.0**-149, 1.0),
                    (0.01, 2.0**-149, 2.0**-149),
                    (1.0 / 16.0, 2.0**-140, 1.0),
                ):
                    x0_sg = torch.zeros((2, 1), device=dev, requires_grad=True)
                    x1_sg = torch.tensor(
                        [[x1_0], [1.0]], device=dev, requires_grad=True
                    )
                    t_sg = torch.tensor([t0_sub, 0.5], device=dev, requires_grad=True)
                    ps_sg = AffineProbPath(PolynomialConvexScheduler(n_sub)).sample(
                        x0_sg, x1_sg, t_sg
                    )
                    gx0_sg, gx1_sg, gt_sg = torch.autograd.grad(
                        ps_sg.dx_t[1].sum(), (x0_sg, x1_sg, t_sg)
                    )
                    self.assertEqual(gx0_sg[0, 0].item(), 0.0)
                    self.assertEqual(gx1_sg[0, 0].item(), 0.0)
                    self.assertEqual(gt_sg[0].item(), 0.0)
                # Mixed half x0 with float32 subnormal x1=t=2^-149 recovers finite scaled dx_t
                s_hm = AffineProbPath(PolynomialConvexScheduler(0.01)).sample(
                    torch.zeros((1, 1), device=dev, dtype=torch.float16),
                    torch.tensor([[2.0**-149]], device=dev, dtype=torch.float32),
                    torch.tensor([2.0**-149], device=dev, dtype=torch.float32),
                )
                self.assertTrue(torch.isfinite(s_hm.dx_t).all())
                torch.testing.assert_close(
                    s_hm.dx_t.item(),
                    0.01 * (2.0 ** (-149.0 * 0.01)),
                    rtol=1e-4,
                    atol=0.0,
                )
                # Out-of-domain t < 0 and t = NaN on Poly(n < 1) stay NaN even when x0 == x1
                t_bad = torch.tensor(
                    [-0.5, -1.0, float("-inf"), float("nan")],
                    device=dev,
                    requires_grad=True,
                )
                x0_b = torch.zeros((4, 1), device=dev, requires_grad=True)
                x1_b = torch.ones((4, 1), device=dev, requires_grad=True)
                dx_bg = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(x0_b, x1_b, t_bad)
                    .dx_t
                )
                self.assertTrue(torch.isnan(dx_bg).all())
                dx_beq = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(x1_b, x1_b, t_bad)
                    .dx_t
                )
                self.assertTrue(torch.isnan(dx_beq).all())
                # Normal t=2^-74 n=0.25 PowBackward0 and active subnormal t=x1=2^-140 LogBackward0 grads
                t_74 = torch.tensor([2.0**-74, 0.5], device=dev, requires_grad=True)
                ps_74 = AffineProbPath(PolynomialConvexScheduler(0.25)).sample(
                    torch.zeros((2, 1), device=dev),
                    torch.ones((2, 1), device=dev),
                    t_74,
                )
                (gt_74_un,) = torch.autograd.grad(
                    ps_74.dx_t[1].sum(), (t_74,), retain_graph=True
                )
                (gt_74_ac,) = torch.autograd.grad(ps_74.dx_t[0].sum(), (t_74,))
                self.assertEqual(gt_74_un[0].item(), 0.0)
                torch.testing.assert_close(
                    gt_74_ac[0].item(),
                    0.25 * (0.25 - 1.0) * (2.0 ** (-74.0 * (0.25 - 2.0))),
                    rtol=1e-4,
                    atol=0.0,
                )
                t_140a = torch.tensor([2.0**-140, 0.5], device=dev, requires_grad=True)
                x1_140a = torch.tensor([[2.0**-140], [1.0]], device=dev)
                ps_140a = AffineProbPath(PolynomialConvexScheduler(1.0 / 16.0)).sample(
                    torch.zeros((2, 1), device=dev), x1_140a, t_140a
                )
                (gt_140a,) = torch.autograd.grad(ps_140a.dx_t[0].sum(), (t_140a,))
                self.assertTrue(torch.isfinite(gt_140a).all())
                torch.testing.assert_close(
                    gt_140a[0].item(), -1.89687287e38, rtol=1e-4, atol=0.0
                )
                # Complex CondOT finite large components whose |z| overflows keep nonzero grads
                z_big = 0.75 * torch.finfo(torch.float32).max
                xc_big = torch.tensor(
                    [complex(z_big, z_big)],
                    device=dev,
                    dtype=torch.complex64,
                    requires_grad=True,
                )
                ec_big = torch.zeros_like(xc_big, requires_grad=True)
                tc_big = torch.ones(1, device=dev, requires_grad=True)
                vc_big = CondOTProbPath().epsilon_to_velocity(ec_big, xc_big, tc_big)
                gxc_b, gec_b, gtc_b = torch.autograd.grad(
                    vc_big.real.sum(), (xc_big, ec_big, tc_big)
                )
                torch.testing.assert_close(gxc_b.real.item(), 1.0, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gec_b.real.item(), -1.0, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gtc_b.item(), -z_big, rtol=1e-5, atol=0.0)
                # BF16 Poly(0.5) large multi-element x1 scales per-element before reducing t.grad
                t_bf_red = torch.tensor([0.5], device=dev, requires_grad=True)
                x_bf_red = torch.full(
                    (1, 2), 2.0**127, device=dev, dtype=torch.bfloat16
                )
                y_bf_red = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(torch.zeros_like(x_bf_red), x_bf_red, t_bf_red)
                    .dx_t
                )
                (gt_bf_red,) = torch.autograd.grad(y_bf_red.sum(), (t_bf_red,))
                self.assertTrue(torch.isfinite(gt_bf_red).all())
                torch.testing.assert_close(
                    gt_bf_red.item(), -2.40615965e38, rtol=1e-3, atol=0.0
                )
                # Poly(0.5) t=2^-90 with requires_grad=True preserves exact finite forward 2^44 * x
                t_90 = torch.tensor([2.0**-90], device=dev, requires_grad=True)
                x_90 = torch.tensor(
                    [(1.0 - 2.0**-23) * (2.0**84)], device=dev, dtype=torch.float32
                )
                dx_90_g = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(torch.zeros_like(x_90), x_90, t_90)
                    .dx_t
                )
                dx_90_ng = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(torch.zeros_like(x_90), x_90, t_90.detach())
                    .dx_t
                )
                self.assertTrue(torch.isfinite(dx_90_g).all())
                self.assertTrue(torch.equal(dx_90_g, dx_90_ng))
                # Subnormal half-factor mid-overflow isolation (x1=2^64 and x0=-2^127, x1=2^127)
                t_mo = torch.tensor([2.0**-149, 0.5], device=dev, requires_grad=True)
                x_mo = torch.tensor([2.0**64, 1.0], device=dev)
                s_mo = AffineProbPath(PolynomialConvexScheduler(1.0 / 16.0)).sample(
                    torch.zeros_like(x_mo), x_mo, t_mo
                )
                (gt_mo,) = torch.autograd.grad(s_mo.dx_t[1], (t_mo,))
                self.assertEqual(gt_mo[0].item(), 0.0)
                self.assertTrue(torch.isfinite(gt_mo).all())
                x0_mo2 = torch.tensor(
                    [[-(2.0**127)], [0.0]], device=dev, requires_grad=True
                )
                x1_mo2 = torch.tensor(
                    [[2.0**127], [1.0]], device=dev, requires_grad=True
                )
                t_mo2 = torch.tensor([2.0**-149, 0.5], device=dev, requires_grad=True)
                s_mo2 = AffineProbPath(PolynomialConvexScheduler(1.0 / 16.0)).sample(
                    x0_mo2, x1_mo2, t_mo2
                )
                gx0_mo2, gx1_mo2, gt_mo2 = torch.autograd.grad(
                    s_mo2.dx_t[1].sum(), (x0_mo2, x1_mo2, t_mo2)
                )
                self.assertEqual(gx0_mo2[0, 0].item(), 0.0)
                self.assertEqual(gx1_mo2[0, 0].item(), 0.0)
                self.assertEqual(gt_mo2[0].item(), 0.0)
                # Empty event dimensions (2, 0) and (2, 0, 3) succeed under grad on Poly(n < 1)
                for emp_shape in ((2, 0), (2, 0, 3)):
                    x0_e = torch.empty(emp_shape, device=dev, requires_grad=True)
                    x1_e = torch.empty(emp_shape, device=dev, requires_grad=True)
                    t_e = torch.tensor([0.5, 0.25], device=dev, requires_grad=True)
                    ps_e = AffineProbPath(PolynomialConvexScheduler(0.5)).sample(
                        x0_e, x1_e, t_e
                    )
                    self.assertEqual(tuple(ps_e.dx_t.shape), emp_shape)
                    gx0_e, gx1_e, gt_e = torch.autograd.grad(
                        ps_e.dx_t.sum(), (x0_e, x1_e, t_e)
                    )
                    self.assertTrue(
                        torch.equal(gt_e, torch.zeros_like(gt_e))
                        and tuple(gx0_e.shape) == emp_shape
                        and tuple(gx1_e.shape) == emp_shape
                    )
                # Sibling overflow in same subnormal row keeps finite VJP on finite element
                t_sib = torch.tensor([2.0**-140], device=dev, requires_grad=True)
                x1_sib = torch.tensor([[1e20, 2.0**-149]], device=dev)
                dx_sib = (
                    AffineProbPath(PolynomialConvexScheduler(0.01))
                    .sample(torch.zeros_like(x1_sib), x1_sib, t_sib)
                    .dx_t
                )
                (gt_sib,) = torch.autograd.grad(dx_sib[0, 1], (t_sib,))
                torch.testing.assert_close(
                    gt_sib[0].item(), -1.02122781e37, rtol=1e-4, atol=0.0
                )
                t_sib16 = torch.tensor([2.0**-149], device=dev, requires_grad=True)
                x1_sib16 = torch.tensor([[2.0**-149, 1.0]], device=dev)
                dx_sib16 = (
                    AffineProbPath(PolynomialConvexScheduler(1.0 / 16.0))
                    .sample(torch.zeros_like(x1_sib16), x1_sib16, t_sib16)
                    .dx_t
                )
                (gt_sib16,) = torch.autograd.grad(
                    dx_sib16[0, 0] * (2.0**-16), (t_sib16,)
                )
                torch.testing.assert_close(
                    gt_sib16[0].item(), -1.00345727e36, rtol=1e-4, atol=0.0
                )
                t_sib64 = torch.tensor(
                    [2.0**-1050], device=dev, dtype=torch.float64, requires_grad=True
                )
                x1_sib64 = torch.tensor(
                    [[1e200, 2.0**-1074]], device=dev, dtype=torch.float64
                )
                dx_sib64 = (
                    AffineProbPath(PolynomialConvexScheduler(0.01))
                    .sample(torch.zeros_like(x1_sib64), x1_sib64, t_sib64)
                    .dx_t
                )
                (gt_sib64,) = torch.autograd.grad(dx_sib64[0, 1], (t_sib64,))
                torch.testing.assert_close(
                    gt_sib64[0].item(), -4.9158e303, rtol=1e-3, atol=0.0
                )
                # Same isolation under torch.func (non-eager fallback path)
                p01_fg = AffineProbPath(PolynomialConvexScheduler(0.01))
                t_fg = torch.tensor([2.0**-149, 0.5], device=dev)
                x_fg = torch.tensor([[2.0**64], [1.0]], device=dev)
                g_sh_fg = torch.func.grad(
                    lambda s: p01_fg.sample(torch.zeros_like(x_fg), x_fg, t_fg + s)
                    .dx_t[1]
                    .sum()
                )(torch.zeros((), device=dev))
                self.assertTrue(torch.isfinite(g_sh_fg).all())
                x_fs = torch.tensor([[1e20, 2.0**-149]], device=dev)
                g_sib_fg = torch.func.grad(
                    lambda c: p01_fg.sample(torch.zeros_like(x_fs), x_fs, c).dx_t[0, 1]
                )(torch.tensor([2.0**-140], device=dev))
                torch.testing.assert_close(
                    g_sib_fg.item(), -1.02122781e37, rtol=1e-4, atol=0.0
                )

    def test_sample_unit_slope_and_poly_sub1_fast_paths(self) -> None:
        """Verify CondOT/Poly(1) dx_t=x1-x0 and Poly(n<1) sample fast paths keep op budgets and exact parity."""
        from typing import Literal

        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.utils._python_dispatch import TorchDispatchMode

        class _BigOps(TorchDispatchMode):
            def __init__(self, numel: int) -> None:
                super().__init__()
                self.numel = numel
                self.count = 0

            def __torch_dispatch__(
                self,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                kw = kwargs if isinstance(kwargs, dict) else {}
                out = func(*args, **kw)  # type: ignore[operator]
                # Count only ops that produce new full-size data (skip views such as
                # expand, which allocate nothing).
                rets = getattr(getattr(func, "_schema", None), "returns", ())
                is_view = any(
                    r.alias_info is not None and not r.alias_info.is_write for r in rets
                )
                if (
                    not is_view
                    and isinstance(out, torch.Tensor)
                    and out.numel() == self.numel
                ):
                    self.count += 1
                return out

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        int_view = {
            torch.float16: torch.int16,
            torch.bfloat16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }
        modes: tuple[Literal["real", "fake", "symbolic"], ...] = (
            "real",
            "fake",
            "symbolic",
        )

        for dev in devices:
            x0_b = torch.linspace(-2.0, 2.0, 16 * 32, device=dev).reshape(16, 32)
            x1_b = torch.linspace(1.5, -1.5, 16 * 32, device=dev).reshape(16, 32)
            t_b = torch.linspace(0.1, 0.9, 16, device=dev)

            # 1. Deterministic full-size op-count budgets, views not counted (CondOT and
            #    Poly(1) with non-diff t: 4 ops vs 6 on main; Poly(0.5) without t = 0 rows:
            #    <= 8 CPU (main 23) / <= 23 CUDA (main 30; singular rows use main's where)).
            for sched_u in (CondOTScheduler(), PolynomialConvexScheduler(1.0)):
                path_u = AffineProbPath(sched_u)
                for grad_m in (False, True):
                    if grad_m:
                        x0_g = x0_b.clone().requires_grad_(True)
                        x1_g = x1_b.clone().requires_grad_(True)
                        t_g = t_b.clone().requires_grad_(
                            isinstance(sched_u, CondOTScheduler)
                        )
                        rec = _BigOps(x0_b.numel())
                        with rec:
                            path_u.sample(x0_g, x1_g, t_g)
                        # 4 full-size compute ops (vs 6 on main)
                        self.assertLessEqual(
                            rec.count, 4, msg=f"{sched_u} grad=True dev={dev}"
                        )
                    else:
                        rec = _BigOps(x0_b.numel())
                        with torch.no_grad(), rec:
                            path_u.sample(x0_b, x1_b, t_b)
                        # 4 full-size compute ops (vs 6 on main)
                        self.assertLessEqual(
                            rec.count, 4, msg=f"{sched_u} grad=False dev={dev}"
                        )

            for n_sub in (0.5, 0.25):
                path_s = AffineProbPath(PolynomialConvexScheduler(n_sub))
                rec_s = _BigOps(x0_b.numel())
                with torch.no_grad(), rec_s:
                    path_s.sample(x0_b, x1_b, t_b)
                cap = 8 if dev == "cpu" else 23
                self.assertLessEqual(
                    rec_s.count, cap, msg=f"Poly({n_sub}) dev={dev} count={rec_s.count}"
                )

            # 2. Bitwise no_grad == grad parity across all 4 dtypes and IEEE edge values
            #    (+-0, +-inf, NaN, overflow diff, t=0, t=1, t<0, t=-inf).
            for dt, iv in int_view.items():
                fi = torch.finfo(dt)
                vals = [
                    0.0,
                    -0.0,
                    1e-4,
                    -1e-4,
                    1.0,
                    -1.0,
                    0.75 * float(fi.max),
                    -0.75 * float(fi.max),
                    float("inf"),
                    float("-inf"),
                    float("nan"),
                ]
                e0 = torch.tensor([a for a in vals for _ in vals], dtype=dt, device=dev)
                e1 = torch.tensor([b for _ in vals for b in vals], dtype=dt, device=dev)
                t_e = torch.tensor(
                    [0.0, -0.0, 0.5, 1.0, -0.5, float("-inf"), float("nan")],
                    dtype=dt,
                    device=dev,
                )
                x0_e = e0.unsqueeze(0).expand(len(t_e), -1).contiguous()
                x1_e = e1.unsqueeze(0).expand(len(t_e), -1).contiguous()
                for sc_p in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(1.0),
                    PolynomialConvexScheduler(0.5),
                    PolynomialConvexScheduler(0.25),
                    PolynomialConvexScheduler(0.1),
                    CosineScheduler(),
                    VPScheduler(),
                    LinearVPScheduler(),
                ):
                    pp = AffineProbPath(sc_p)
                    with torch.no_grad():
                        s_ng = pp.sample(x0_e, x1_e, t_e)
                    s_g = pp.sample(
                        x0_e.clone().requires_grad_(True),
                        x1_e.clone().requires_grad_(True),
                        t_e.clone().requires_grad_(True),
                    )
                    for fname in ("x_t", "dx_t"):
                        a = getattr(s_ng, fname)
                        b = getattr(s_g, fname).detach()
                        na, nb = torch.isnan(a), torch.isnan(b)
                        self.assertTrue(
                            torch.equal(na, nb), msg=f"{dev} {dt} {sc_p} {fname}"
                        )
                        self.assertTrue(
                            torch.equal(
                                torch.where(na, a.new_zeros(()), a).view(iv),
                                torch.where(nb, b.new_zeros(()), b).view(iv),
                            ),
                            msg=f"bitwise diff {dev} {dt} {sc_p} {fname}",
                        )

            # 3. Mutant killers: CondOT mixed-dtype/uint8/bool; Poly(0.5) t=-inf, ov_diff, t=0;
            #    Poly(0.1) subnormal recovery; Cosine mixed-dtype no_grad; Poly(0.5) half grad;
            #    zero CUDA host syncs; make_fx + compile.
            p_cos = AffineProbPath(CosineScheduler())
            with torch.no_grad():
                s_cos_mix = p_cos.sample(
                    torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float32),
                    torch.tensor([[3.0, 5.0]], device=dev, dtype=torch.float64),
                    torch.tensor([0.5], device=dev, dtype=torch.float32),
                )
            self.assertEqual(s_cos_mix.x_t.dtype, torch.float64)
            self.assertEqual(s_cos_mix.dx_t.dtype, torch.float64)
            # Cosine no_grad broadcast shape (B, 1) vs (B, D)
            with torch.no_grad():
                s_cos_bc = p_cos.sample(
                    torch.ones((2, 1), device=dev),
                    torch.full((2, 4), 2.0, device=dev),
                    torch.tensor([0.25, 0.75], device=dev),
                )
            self.assertEqual(s_cos_bc.x_t.shape, (2, 4))
            self.assertEqual(s_cos_bc.dx_t.shape, (2, 4))
            p_05_h = AffineProbPath(PolynomialConvexScheduler(0.5))
            x1_h16 = torch.tensor(
                [[2.0, 3.0]], device=dev, dtype=torch.float16, requires_grad=True
            )
            s_h16 = p_05_h.sample(
                torch.zeros_like(x1_h16),
                x1_h16,
                torch.tensor([0.5], device=dev, dtype=torch.float16),
            )
            self.assertEqual(s_h16.dx_t.dtype, torch.float16)
            (gh16,) = torch.autograd.grad(s_h16.dx_t.sum(), (x1_h16,))
            self.assertTrue(torch.isfinite(gh16).all())

            # Poly(1.0) with differentiable t keeps zero t-grad and zero forward-AD tangent.
            import torch.autograd.forward_ad as fw_ad

            p_p1 = AffineProbPath(PolynomialConvexScheduler(1.0))
            t_p1 = torch.tensor(
                [0.25, 0.5, 0.75], device=dev, dtype=torch.float64, requires_grad=True
            )
            dx_p1 = p_p1.sample(
                torch.zeros((3, 4), device=dev, dtype=torch.float64),
                torch.ones((3, 4), device=dev, dtype=torch.float64),
                t_p1,
            ).dx_t
            self.assertTrue(dx_p1.requires_grad)
            (gt_p1,) = torch.autograd.grad(dx_p1.sum(), (t_p1,))
            self.assertTrue(torch.equal(gt_p1, torch.zeros_like(t_p1)))
            with fw_ad.dual_level():
                t_dual = fw_ad.make_dual(
                    torch.tensor([0.5], device=dev, dtype=torch.float64),
                    torch.ones(1, device=dev, dtype=torch.float64),
                )
                dx_dual = p_p1.sample(
                    torch.zeros((1, 2), device=dev, dtype=torch.float64),
                    torch.ones((1, 2), device=dev, dtype=torch.float64),
                    t_dual,
                ).dx_t
                tang_p1 = fw_ad.unpack_dual(dx_dual).tangent
            self.assertIsNotNone(tang_p1)
            self.assertTrue(torch.equal(tang_p1, torch.zeros_like(tang_p1)))

            # CondOT mixed/uint8/complex parity (kills dtype guard removal)
            p_co = AffineProbPath(CondOTScheduler())
            s_f64t = p_co.sample(
                torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float32),
                torch.tensor([[3.0, 5.0]], device=dev, dtype=torch.float32),
                torch.tensor([0.5], device=dev, dtype=torch.float64),
            )
            self.assertEqual(s_f64t.dx_t.dtype, torch.float64)
            torch.testing.assert_close(
                s_f64t.dx_t,
                torch.tensor([[2.0, 3.0]], device=dev, dtype=torch.float64),
                rtol=0.0,
                atol=0.0,
            )
            s_u8t = p_co.sample(
                torch.tensor([[1, 2]], device=dev, dtype=torch.uint8),
                torch.tensor([[3, 5]], device=dev, dtype=torch.uint8),
                torch.tensor([1], device=dev, dtype=torch.uint8),
            )
            self.assertEqual(s_u8t.dx_t.dtype, torch.uint8)
            self.assertEqual(s_u8t.dx_t.tolist(), [[2, 3]])
            s_u8_f32 = p_co.sample(
                torch.tensor([[1.0]], device=dev, dtype=torch.float32),
                torch.tensor([[3.0]], device=dev, dtype=torch.float32),
                torch.tensor([1], device=dev, dtype=torch.uint8),
            )
            self.assertEqual(s_u8_f32.dx_t.item(), 258.0)
            # Complex CondOT keeps (-1+0j)*x0 + (1+0j)*x1 bitwise semantics (incl. inf/signed zero)
            x0_cx = torch.tensor(
                [[complex(-0.0, 0.0), complex(float("inf"), 0.0)]],
                device=dev,
                dtype=torch.complex64,
            )
            x1_cx = torch.tensor(
                [[complex(0.0, -0.0), complex(0.0, float("inf"))]],
                device=dev,
                dtype=torch.complex64,
            )
            t_cx = torch.tensor([0.5], device=dev, dtype=torch.float32)
            s_cx = p_co.sample(x0_cx, x1_cx, t_cx)
            exp_cx = (-torch.ones_like(t_cx)).unsqueeze(-1) * x0_cx + torch.ones_like(
                t_cx
            ).unsqueeze(-1) * x1_cx
            self.assertTrue(
                torch.equal(torch.isnan(s_cx.dx_t.real), torch.isnan(exp_cx.real))
                and torch.equal(torch.isnan(s_cx.dx_t.imag), torch.isnan(exp_cx.imag))
            )
            self.assertEqual(
                s_cx.dx_t.imag[0, 0].view(torch.int32).item(),
                exp_cx.imag[0, 0].view(torch.int32).item(),
            )

            p_05 = AffineProbPath(PolynomialConvexScheduler(0.5))
            # t = -inf must yield NaN for Poly(0.25) too (kills dropping is_neg_or_nan mask,
            # because Poly(0.25)(-inf).d_alpha_t is 0.0 whereas Poly(0.5)(-inf) is already NaN).
            for n_ni in (0.5, 0.25):
                s_ninf = AffineProbPath(PolynomialConvexScheduler(n_ni)).sample(
                    torch.tensor([[1.0, 0.0]], device=dev),
                    torch.tensor([[2.0, 0.0]], device=dev),
                    torch.tensor([float("-inf")], device=dev),
                )
                self.assertTrue(torch.isnan(s_ninf.dx_t).all(), msg=f"n={n_ni}")
            # Broadcast shapes in Poly(0.5) direct path (x0 larger than x1, both CPU ov_diff & CUDA)
            with torch.no_grad():
                s_bc_05 = p_05.sample(
                    torch.full((2, 4), -2e38, device=dev),
                    torch.full((2, 1), 2e38, device=dev),
                    torch.tensor([0.5, 0.5], device=dev),
                )
            self.assertEqual(s_bc_05.dx_t.shape, (2, 4))
            self.assertTrue(torch.isfinite(s_bc_05.dx_t).all())
            # Large int64 operands at t=0 keep exact integer equality (not float32 rounding)
            with torch.no_grad():
                s_i64 = p_05.sample(
                    torch.tensor([[2**60, 2**60]], device=dev, dtype=torch.int64),
                    torch.tensor([[2**60, 2**60 + 1]], device=dev, dtype=torch.int64),
                    torch.tensor([0.0], device=dev, dtype=torch.float32),
                )
            self.assertEqual(s_i64.dx_t[0, 0].item(), 0.0)
            self.assertTrue(torch.isposinf(s_i64.dx_t[0, 1]))
            # ov_diff recovery at t=0.5 (da = 0.5 / sqrt(0.5) < 1.0)
            s_ov = p_05.sample(
                torch.tensor([[-2e38]], device=dev),
                torch.tensor([[2e38]], device=dev),
                torch.tensor([0.5], device=dev),
            )
            self.assertTrue(torch.isfinite(s_ov.dx_t).all())
            torch.testing.assert_close(
                s_ov.dx_t,
                torch.tensor([[4e38 * 0.5 / math.sqrt(0.5)]], device=dev),
                rtol=1e-5,
                atol=0.0,
            )
            # t = 0 exact +0.0 on +-0.0 equal, +-inf on unequal, NaN on inf==inf
            s_t0 = p_05.sample(
                torch.tensor([[0.0, 1.0, 2.0, float("inf")]], device=dev),
                torch.tensor([[-0.0, 2.0, 1.0, float("inf")]], device=dev),
                torch.tensor([0.0], device=dev),
            )
            self.assertEqual(s_t0.dx_t[0, 0].view(torch.int32).item(), 0)
            self.assertTrue(torch.isposinf(s_t0.dx_t[0, 1]))
            self.assertTrue(torch.isneginf(s_t0.dx_t[0, 2]))
            self.assertTrue(torch.isnan(s_t0.dx_t[0, 3]))
            # Unscaled-pow overflow boundary: fp32 n=0.12 at t=2^-149 and fp64 n=0.0465 at t=2^-1074
            # (t^(n-1) overflows before n rescales it; kills loose _poly_sub1_can_overflow_da cutoffs).
            for n_ov, dt_ov, t_ov_v, x1_ov_v, exp_ov in (
                (
                    0.12,
                    torch.float32,
                    2.0**-149,
                    2.0**-100,
                    0.12 * (2.0 ** (149.0 * 0.88 - 100.0)),
                ),
                (0.0465, torch.float64, 2.0**-1074, 1.0, 8.708217799364438e306),
            ):
                p_ov_n = AffineProbPath(PolynomialConvexScheduler(n_ov))
                for gm_ov in (False, True):
                    x0_ov = torch.zeros((1, 3), device=dev, dtype=dt_ov)
                    x1_ov = torch.tensor(
                        [[x1_ov_v, 0.0, -x1_ov_v]], device=dev, dtype=dt_ov
                    )
                    t_ov = torch.tensor(
                        [t_ov_v], device=dev, dtype=dt_ov, requires_grad=gm_ov
                    )
                    if gm_ov:
                        s_ov_n = p_ov_n.sample(x0_ov, x1_ov, t_ov)
                    else:
                        with torch.no_grad():
                            s_ov_n = p_ov_n.sample(x0_ov, x1_ov, t_ov)
                    self.assertTrue(torch.isfinite(s_ov_n.dx_t).all())
                    self.assertEqual(s_ov_n.dx_t[0, 1].item(), 0.0)
                    torch.testing.assert_close(
                        s_ov_n.dx_t[0, 0].double(),
                        torch.tensor(exp_ov, device=dev, dtype=torch.float64),
                        rtol=1e-4,
                        atol=0.0,
                    )

            # Functional Tensor subclass rejecting in-place add_/sub_/masked_fill_ stays safe.
            class _NoInplaceTensor(torch.Tensor):
                @classmethod
                def __torch_function__(
                    cls,
                    func: object,
                    types: object,
                    args: tuple = (),
                    kwargs: object = None,
                ) -> object:
                    name = getattr(func, "__name__", "")
                    if name.endswith("_") and not name.endswith("__"):
                        raise RuntimeError(f"in-place op {name} forbidden")
                    kw = kwargs if isinstance(kwargs, dict) else {}
                    res = super().__torch_function__(func, types, args, kw)  # type: ignore[misc]
                    return res

            x0_sub = torch.ones((2, 3), device=dev).as_subclass(_NoInplaceTensor)
            x1_sub = torch.full((2, 3), 2.0, device=dev).as_subclass(_NoInplaceTensor)
            t_sub_t = torch.tensor([0.25, 0.75], device=dev).as_subclass(
                _NoInplaceTensor
            )
            for sc_sub in (
                CondOTScheduler(),
                CosineScheduler(),
                PolynomialConvexScheduler(0.5),
                VPScheduler(),
            ):
                with torch.no_grad():
                    s_sub_t = AffineProbPath(sc_sub).sample(x0_sub, x1_sub, t_sub_t)
                self.assertEqual(s_sub_t.dx_t.shape, (2, 3))

            # Custom scheduler returning bad shapes (e.g. (1,) or (B, 1)) must raise AssertionError
            # for ALL four fields in both no_grad and grad modes.
            for bad_field in ("alpha_t", "sigma_t", "d_alpha_t", "d_sigma_t"):
                for bad_shape in ("len1", "rank2"):

                    class _BadShapeSched(Scheduler):
                        def __call__(self, tm: torch.Tensor) -> SchedulerOutput:
                            vals_d = {
                                "alpha_t": tm,
                                "sigma_t": 1.0 - tm,
                                "d_alpha_t": torch.ones_like(tm),
                                "d_sigma_t": -torch.ones_like(tm),
                            }
                            vals_d[bad_field] = (
                                tm[:1] if bad_shape == "len1" else tm.unsqueeze(-1)
                            )
                            return SchedulerOutput(**vals_d)

                        def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                            return snr

                    p_bad = AffineProbPath(_BadShapeSched())
                    with torch.no_grad():
                        with self.assertRaises(AssertionError):
                            p_bad.sample(x0_b[:2, :4], x1_b[:2, :4], t_b[:2])
                    with self.assertRaises(AssertionError):
                        p_bad.sample(
                            x0_b[:2, :4].clone().requires_grad_(True),
                            x1_b[:2, :4],
                            t_b[:2],
                        )

            # _ZeroSafeScaleMulSampleFn.backward: 2nd-order create_graph + mixed-dtype grad_out
            from flow_matching.path.affine import (
                _poly_sub1_can_overflow_da,
                _ZeroSafeScaleMulSampleFn,
            )

            self.assertTrue(_poly_sub1_can_overflow_da(0.5, torch.float16))
            sc_2 = torch.tensor(
                [[1.0], [2.0]], device=dev, dtype=torch.float64, requires_grad=True
            )
            x_2 = torch.tensor(
                [[3.0, -1.0], [2.0, 4.0]],
                device=dev,
                dtype=torch.float64,
                requires_grad=True,
            )
            y_2 = _ZeroSafeScaleMulSampleFn.apply(sc_2, x_2, False)
            g_sc2, g_x2 = torch.autograd.grad(y_2.sum(), (sc_2, x_2), create_graph=True)
            g2_sc, g2_x = torch.autograd.grad((g_sc2.sum() + g_x2.sum()), (sc_2, x_2))
            self.assertTrue(torch.isfinite(g2_sc).all() and torch.isfinite(g2_x).all())
            sc_m = torch.tensor([[2.0]], device=dev, dtype=torch.float64)
            x_m = torch.tensor(
                [[3.0, 4.0]], device=dev, dtype=torch.float32, requires_grad=True
            )
            y_m = _ZeroSafeScaleMulSampleFn.apply(sc_m, x_m, False)
            (gx_m,) = torch.autograd.grad(
                y_m,
                (x_m,),
                grad_outputs=torch.ones((1, 2), device=dev, dtype=torch.float32),
            )
            torch.testing.assert_close(
                gx_m, torch.full((1, 2), 2.0, device=dev, dtype=torch.float32)
            )

            if dev == "cpu":
                # make_fx (real/fake/symbolic x pre_dispatch) + compile on CondOT, Poly(1), Poly(0.5), Poly(0.1)
                for sc_fx in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(1.0),
                    PolynomialConvexScheduler(0.5),
                    PolynomialConvexScheduler(0.1),
                ):
                    p_fx = AffineProbPath(sc_fx)
                    for mode in modes:
                        for pre_d in (False, True):
                            gm = make_fx(
                                lambda a, b, tm: p_fx.sample(a, b, tm).dx_t,
                                tracing_mode=mode,
                                pre_dispatch=pre_d,
                            )(x0_b[:2, :4], x1_b[:2, :4], t_b[:2])
                            out_fx = gm(x0_b[:2, :4], x1_b[:2, :4], t_b[:2])
                            ref_fx = p_fx.sample(
                                x0_b[:2, :4], x1_b[:2, :4], t_b[:2]
                            ).dx_t
                            torch.testing.assert_close(
                                out_fx, ref_fx, rtol=0.0, atol=0.0
                            )
                            if (
                                isinstance(sc_fx, PolynomialConvexScheduler)
                                and float(sc_fx.n) == 1.0
                            ):
                                u_p1 = t_b[:2].clone().requires_grad_(True)
                                out_p1_fx = gm(x0_b[:2, :4], x1_b[:2, :4], u_p1)
                                self.assertTrue(out_p1_fx.requires_grad)
                                (gu_p1_fx,) = torch.autograd.grad(
                                    out_p1_fx.sum(), (u_p1,)
                                )
                                self.assertTrue(
                                    torch.equal(gu_p1_fx, torch.zeros_like(u_p1))
                                )
                try:
                    for sc_c in (CondOTScheduler(), PolynomialConvexScheduler(0.5)):
                        p_c = AffineProbPath(sc_c)
                        c_fn = torch.compile(
                            lambda a, b, tm: p_c.sample(a, b, tm).dx_t,
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        torch.testing.assert_close(
                            c_fn(x0_b[:2, :4], x1_b[:2, :4], t_b[:2]),
                            p_c.sample(x0_b[:2, :4], x1_b[:2, :4], t_b[:2]).dx_t,
                            rtol=0.0,
                            atol=0.0,
                        )
                finally:
                    torch._dynamo.reset()
            else:
                # Zero CUDA host syncs across CondOT, Poly(0.5), Poly(0.1), VP, LinearVP
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    for sc_sy in (
                        CondOTScheduler(),
                        PolynomialConvexScheduler(0.5),
                        PolynomialConvexScheduler(0.1),
                        VPScheduler(),
                        LinearVPScheduler(),
                    ):
                        with torch.no_grad():
                            _ = AffineProbPath(sc_sy).sample(x0_b, x1_b, t_b)
                finally:
                    torch.cuda.set_sync_debug_mode(0)

    def test_sample_fast_paths_keep_main_semantics(self) -> None:
        """Eager sample() fast paths keep main's results under FTZ, for subclasses, NaN bits and replays."""
        from torch.fx.experimental.proxy_tensor import make_fx

        class _NoInplace(torch.Tensor):
            @classmethod
            def __torch_function__(
                cls,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                name = getattr(func, "__name__", "")
                if name.endswith("_") and not name.endswith("__"):
                    raise RuntimeError(f"in-place op {name} forbidden")
                kw = kwargs if isinstance(kwargs, dict) else {}
                return super().__torch_function__(func, types, args, kw)  # type: ignore[misc]

        class _PlainSub(torch.Tensor):
            pass

        int_view = {
            torch.float16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }

        def _bits(z: torch.Tensor) -> torch.Tensor:
            z = z.detach().as_subclass(torch.Tensor)
            if z.dtype.is_complex:
                z = torch.view_as_real(z)
            return z.contiguous().view(int_view[z.dtype])

        with self.subTest(part=1):
            # 1. Flush-to-zero (isolated in a subprocess so the parent process's
            #    MXCSR FTZ state is never mutated): x1 - x0 of two close normal
            #    numbers flushes to 0, but rows with t = 0 must still give +inf / -inf
            #    from the order of the endpoints.
            import subprocess
            import sys

            ftz_script = (
                "import math, torch\n"
                "from flow_matching.path import AffineProbPath\n"
                "from flow_matching.path.scheduler import PolynomialConvexScheduler\n"
                "if torch.set_flush_denormal(True):\n"
                "    for dt_f in (torch.float32, torch.float64):\n"
                "        fi = torch.finfo(dt_f)\n"
                "        tiny = fi.tiny\n"
                "        near = float(torch.tensor(tiny, dtype=dt_f) * (1 + fi.eps))\n"
                "        x0_f = torch.tensor([[tiny, near]], dtype=dt_f)\n"
                "        x1_f = torch.tensor([[near, tiny]], dtype=dt_f)\n"
                "        with torch.no_grad():\n"
                "            dx_f = (\n"
                "                AffineProbPath(PolynomialConvexScheduler(0.5))\n"
                "                .sample(x0_f, x1_f, torch.zeros(1, dtype=dt_f))\n"
                "                .dx_t\n"
                "            )\n"
                "        if dx_f.tolist() != [[math.inf, -math.inf]]:\n"
                "            raise AssertionError(f'{dt_f}: {dx_f.tolist()}')\n"
            )
            res_ftz = subprocess.run(
                [sys.executable, "-c", ftz_script],
                check=False,
                capture_output=True,
                text=True,
            )
            msg_ftz = res_ftz.stderr or res_ftz.stdout
            self.assertEqual(res_ftz.returncode, 0, msg=msg_ftz)

        with self.subTest(part=2):
            # 2. A cotangent subclass that rejects in-place ops (VPScheduler VJP, t = 1 rows).
            x0_v = torch.tensor([[0.5, -1.0], [2.0, 0.0]], dtype=torch.float64)
            x1_v = torch.tensor(
                [[1.5, 3.0], [-2.0, 1.0]], dtype=torch.float64, requires_grad=True
            )
            s_v = AffineProbPath(VPScheduler()).sample(
                x0_v, x1_v, torch.tensor([1.0, 0.25], dtype=torch.float64)
            )
            cot_v = torch.ones_like(s_v.dx_t)
            (g_plain,) = torch.autograd.grad(s_v.dx_t, x1_v, cot_v, retain_graph=True)
            # A user-held grad_outputs tensor is never written to.
            self.assertTrue(torch.equal(cot_v, torch.ones_like(cot_v)))
            try:
                (g_sub,) = torch.autograd.grad(
                    s_v.dx_t,
                    x1_v,
                    torch.ones_like(s_v.dx_t).as_subclass(_NoInplace),
                )
            except RuntimeError as err:
                self.fail(f"VJP with a cotangent subclass raised: {err}")
            self.assertTrue(torch.equal(_bits(g_sub), _bits(g_plain)))

        with self.subTest(part=3):
            # 3. Tensor-subclass inputs with a differentiable t keep the plain-tensor values
            #    (here 0.5 and float32 max, not 0.5 + 1 ulp and inf).
            fmax32 = torch.finfo(torch.float32).max
            x0_s = torch.tensor([[1.0, -fmax32]])
            x1_s = torch.tensor([[2.0, fmax32]])
            t_s = torch.tensor([1.0 - 2.0**-24])
            path_s = AffineProbPath(PolynomialConvexScheduler(0.5))
            ref_s = path_s.sample(x0_s, x1_s, t_s.clone().requires_grad_(True)).dx_t
            sub_s = path_s.sample(
                x0_s.as_subclass(_PlainSub),
                x1_s.as_subclass(_PlainSub),
                t_s.clone().as_subclass(_PlainSub).requires_grad_(True),
            ).dx_t
            self.assertTrue(torch.equal(_bits(sub_s), _bits(ref_s)))
            self.assertEqual(ref_s.tolist(), [[0.5, fmax32]])

        with self.subTest(part=4):
            # 4. Complex t: the singular-row -inf keeps main's imaginary -0.0.
            with torch.no_grad():
                dx_c = (
                    AffineProbPath(PolynomialConvexScheduler(0.5))
                    .sample(
                        torch.tensor([[2.0]], dtype=torch.float64),
                        torch.tensor([[1.0]], dtype=torch.float64),
                        torch.zeros(1, dtype=torch.complex128),
                    )
                    .dx_t
                )
            self.assertEqual(dx_c.real.item(), -math.inf)
            self.assertLess(math.copysign(1.0, dx_c.imag.item()), 0.0)

        with self.subTest(part=5):
            # 5. NaN bits of no-grad results equal the grad path for float16 t, float32 x.
            t_h = torch.tensor([math.nan, 0.5], dtype=torch.float16)
            x0_h = torch.ones(2, 8)
            x1_h = torch.full((2, 8), 2.0)
            for sc_h in (
                CondOTScheduler(),
                PolynomialConvexScheduler(0.5),
                CosineScheduler(),
            ):
                with torch.no_grad():
                    s_ng = AffineProbPath(sc_h).sample(x0_h, x1_h, t_h)
                s_gr = AffineProbPath(sc_h).sample(
                    x0_h, x1_h.clone().requires_grad_(True), t_h
                )
                self.assertTrue(torch.equal(_bits(s_ng.x_t), _bits(s_gr.x_t)))
                self.assertTrue(torch.equal(_bits(s_ng.dx_t), _bits(s_gr.dx_t)))

        with self.subTest(part=6):
            # 6. A graph traced with float32 inputs keeps main's dtype promotion on replay.
            path_r = AffineProbPath(CondOTScheduler())
            with torch.no_grad():
                gm_r = make_fx(lambda a, b, c: path_r.sample(a, b, c).dx_t)(
                    torch.ones(1, 1), torch.ones(1, 1), torch.full((1,), 0.5)
                )
                v_r = gm_r(
                    torch.tensor([[-40000.0]], dtype=torch.float16),
                    torch.tensor([[40000.0]], dtype=torch.float16),
                    torch.tensor([0.5]),
                )
            self.assertEqual(v_r.dtype, torch.float32)
            self.assertEqual(v_r.item(), 80000.0)


if __name__ == "__main__":
    unittest.main()
