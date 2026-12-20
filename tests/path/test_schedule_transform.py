# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import unittest

import torch
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class DummyModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return x * t**2


class ConditionalTargetModel(ModelWrapper):
    """Exact conditional velocity model u_t(x | x_1) for an affine path."""

    def __init__(self, scheduler: Scheduler) -> None:
        super().__init__(torch.nn.Identity())
        self.path = AffineProbPath(scheduler=scheduler)

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.path.target_to_velocity(x_1=extras["x_1"], x_t=x, t=t)


class TestScheduleTransformedModel(unittest.TestCase):
    def setUp(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.batch_size = 10
            self.data_dim = 2
            self.num_steps = 1000
            self.x_0 = torch.randn([self.batch_size, self.data_dim])
        self.model = DummyModel()
        self.original_scheduler = CondOTScheduler()
        self.new_scheduler = CosineScheduler()

    def test_schedule_transformation(self) -> None:
        time_grid = torch.tensor([0.0, 1.0])
        solver_original = ODESolver(velocity_model=self.model)
        x_1_original = solver_original.sample(
            time_grid=time_grid,
            x_init=self.x_0,
            step_size=1 / self.num_steps,
            method="euler",
        )
        assert isinstance(x_1_original, torch.Tensor)
        transformed_model = ScheduleTransformedModel(
            velocity_model=self.model,
            original_scheduler=self.original_scheduler,
            new_scheduler=self.new_scheduler,
        )

        solver_transformed = ODESolver(velocity_model=transformed_model)
        x_1_transformed = solver_transformed.sample(
            time_grid=time_grid,
            x_init=self.x_0,
            step_size=1 / self.num_steps,
            method="euler",
        )
        assert isinstance(x_1_transformed, torch.Tensor)

        self.assertEqual(x_1_original.shape, self.x_0.shape)
        self.assertTrue(
            torch.allclose(x_1_original, x_1_transformed, atol=1e-2),
            "The samples with and without the transformed scheduler should be approximately equal.",
        )

    def test_transformed_conditional_velocity_matches_analytic_oracle(self) -> None:
        """Scale-time transformation maps u_t(x | x_1) under orig_sched directly to d(alpha_r) x_1 + d(sigma_r) x_0."""
        pairs = [
            ("CondOT->Cosine", CondOTScheduler(), CosineScheduler()),
            ("Cosine->CondOT", CosineScheduler(), CondOTScheduler()),
            ("CondOT->LinearVP", CondOTScheduler(), LinearVPScheduler()),
            ("LinearVP->CondOT", LinearVPScheduler(), CondOTScheduler()),
            ("CondOT->Poly2", CondOTScheduler(), PolynomialConvexScheduler(n=2.0)),
            ("Cosine->VP", CosineScheduler(), VPScheduler()),
            ("VP->Cosine", VPScheduler(), CosineScheduler()),
        ]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(123)
            x_0 = torch.randn(6, 4, dtype=torch.float64)
            x_1 = torch.randn(6, 4, dtype=torch.float64)

        for name, orig_sched, new_sched in pairs:
            with self.subTest(pair=name):
                orig_model = ConditionalTargetModel(orig_sched)
                transformed = ScheduleTransformedModel(
                    velocity_model=orig_model,
                    original_scheduler=orig_sched,
                    new_scheduler=new_sched,
                )
                for r_val in (0.2, 0.5, 0.8):
                    r = torch.tensor(r_val, dtype=torch.float64)
                    out_r = new_sched(r)
                    x_r = out_r.alpha_t * x_1 + out_r.sigma_t * x_0
                    actual_u_r = transformed(x=x_r, t=r, x_1=x_1)
                    # Direct path derivative oracle (independent of target_to_velocity).
                    expected_u_r = out_r.d_alpha_t * x_1 + out_r.d_sigma_t * x_0
                    torch.testing.assert_close(
                        actual_u_r, expected_u_r, rtol=1e-10, atol=1e-10
                    )

    def test_ode_pushforward_matches_across_scheduler_pairs(self) -> None:
        """Integrating the transformed conditional velocity over interior [0.05, 0.95] matches target x_r."""
        pairs = [
            ("CondOT->Cosine", CondOTScheduler(), CosineScheduler()),
            ("CondOT->LinearVP", CondOTScheduler(), LinearVPScheduler()),
            ("Cosine->VP", CosineScheduler(), VPScheduler()),
        ]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            x_0 = torch.randn(5, 3, dtype=torch.float64)
            x_1 = torch.randn(5, 3, dtype=torch.float64)

        r_start = torch.tensor(0.05, dtype=torch.float64)
        r_end = torch.tensor(0.95, dtype=torch.float64)
        for name, orig_sched, new_sched in pairs:
            with self.subTest(pair=name):
                orig_model = ConditionalTargetModel(orig_sched)
                transformed = ScheduleTransformedModel(
                    velocity_model=orig_model,
                    original_scheduler=orig_sched,
                    new_scheduler=new_sched,
                )
                out_start = new_sched(r_start)
                out_end = new_sched(r_end)
                x_init = out_start.alpha_t * x_1 + out_start.sigma_t * x_0
                expected_end = out_end.alpha_t * x_1 + out_end.sigma_t * x_0

                sol = ODESolver(velocity_model=transformed).sample(
                    x_init=x_init,
                    step_size=0.01,
                    method="midpoint",
                    time_grid=torch.tensor([0.05, 0.95], dtype=torch.float64),
                    x_1=x_1,
                )
                assert isinstance(sol, torch.Tensor)
                torch.testing.assert_close(sol, expected_end, rtol=1e-4, atol=1e-4)

    def test_missing_snr_inverse_raises(self) -> None:
        class BadScheduler:
            def __call__(self, t: torch.Tensor):
                return CondOTScheduler()(t)

        with self.assertRaises(AssertionError):
            ScheduleTransformedModel(
                velocity_model=self.model,
                original_scheduler=BadScheduler(),  # type: ignore[arg-type]
                new_scheduler=CosineScheduler(),
            )


if __name__ == "__main__":
    unittest.main()
