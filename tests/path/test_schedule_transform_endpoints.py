# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    PolynomialConvexScheduler,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper, unsqueeze_to_match


class _ExactGaussianVelocity(ModelWrapper):
    """Exact velocity field for a deterministic coupling X_t = alpha_t * target + sigma_t * (target - 1)."""

    def __init__(self, scheduler, target: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.scheduler = scheduler
        self.target = target

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        out = self.scheduler(t)
        d_alpha_t = unsqueeze_to_match(out.d_alpha_t, x)
        d_sigma_t = unsqueeze_to_match(out.d_sigma_t, x)
        x_0 = self.target - 1.0
        return d_alpha_t * self.target + d_sigma_t * x_0


class TestScheduleTransformEndpoints(unittest.TestCase):
    """Regression tests for ScheduleTransformedModel stability at r = 1.0 and under RK4."""

    def test_endpoint_r_one_matches_closed_form_without_nan(self) -> None:
        for dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            for new_sched in (
                CondOTScheduler(),
                PolynomialConvexScheduler(n=2.0),
                PolynomialConvexScheduler(n=3.0),
            ):
                with self.subTest(dtype=dtype, new_scheduler=type(new_sched).__name__):
                    orig_sched = CosineScheduler()
                    target = torch.tensor([[2.0, -1.5, 0.5]], dtype=dtype)
                    x_0 = target - 1.0
                    base_model = _ExactGaussianVelocity(orig_sched, target)
                    st_model = ScheduleTransformedModel(
                        velocity_model=base_model,
                        original_scheduler=orig_sched,
                        new_scheduler=new_sched,
                    )
                    r = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtype)
                    r_out = new_sched(r)
                    # X_r along the transformed path for each time in r.
                    x_r = r_out.alpha_t[:, None] * target + r_out.sigma_t[:, None] * x_0
                    expected_u_r = (
                        r_out.d_alpha_t[:, None] * target
                        + r_out.d_sigma_t[:, None] * x_0
                    )
                    actual_u_r = st_model(x=x_r, t=r)
                    self.assertTrue(torch.isfinite(actual_u_r).all())
                    torch.testing.assert_close(
                        actual_u_r, expected_u_r, rtol=0.0, atol=atol
                    )

    def test_rk4_ode_integration_to_r_one_and_backward_likelihood_stay_finite(
        self,
    ) -> None:
        orig_sched = CosineScheduler()
        new_sched = CondOTScheduler()
        target = torch.tensor([[1.5, -0.5]], dtype=torch.float64)
        x_0 = target - 1.0
        base_model = _ExactGaussianVelocity(orig_sched, target)
        st_model = ScheduleTransformedModel(
            velocity_model=base_model,
            original_scheduler=orig_sched,
            new_scheduler=new_sched,
        )
        solver = ODESolver(velocity_model=st_model)

        # Forward RK4 evaluates r = 1.0 on the final step; must match target without NaN.
        x_1_hat = solver.sample(
            x_init=x_0,
            step_size=0.1,
            method="rk4",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
        assert isinstance(x_1_hat, torch.Tensor)
        self.assertTrue(torch.isfinite(x_1_hat).all())
        torch.testing.assert_close(x_1_hat, target, rtol=0.0, atol=1e-6)

        # Backward compute_likelihood starts at r = 1.0; must stay finite.
        x_0_rec, log_p = solver.compute_likelihood(
            x_1=target,
            log_p0=lambda x: -0.5 * x.square().sum(dim=-1),
            step_size=0.1,
            method="rk4",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        assert isinstance(x_0_rec, torch.Tensor)
        self.assertTrue(torch.isfinite(x_0_rec).all())
        self.assertTrue(torch.isfinite(log_p).all())
        torch.testing.assert_close(x_0_rec, x_0, rtol=0.0, atol=1e-5)

    def test_interior_gradients_remain_finite_across_alpha_sigma_handoff(self) -> None:
        orig_sched = VPScheduler(beta_min=0.1, beta_max=20.0)
        new_sched = CondOTScheduler()
        target = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
        base_model = _ExactGaussianVelocity(orig_sched, target)
        st_model = ScheduleTransformedModel(
            velocity_model=base_model,
            original_scheduler=orig_sched,
            new_scheduler=new_sched,
        )
        # Span across r = 0.5 where alpha_r > sigma_r switches branches.
        r = torch.tensor([0.1, 0.49, 0.5, 0.51, 0.9], dtype=torch.float64)
        x = torch.ones((5, 2), dtype=torch.float64, requires_grad=True)
        u = st_model(x=x, t=r)
        (grad_x,) = torch.autograd.grad(u.sum(), (x,))
        self.assertTrue(torch.isfinite(u).all())
        self.assertTrue(torch.isfinite(grad_x).all())

    def test_backward_dr_at_endpoint_r_one_for_condot_and_cosine_pairs(self) -> None:
        class LinearXTModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for orig_cls, new_cls in (
                (CondOTScheduler, CondOTScheduler),
                (CosineScheduler, CosineScheduler),
                (CondOTScheduler, CosineScheduler),
                (CosineScheduler, CondOTScheduler),
            ):
                with self.subTest(
                    device=dev, orig=orig_cls.__name__, new=new_cls.__name__
                ):
                    st_model = ScheduleTransformedModel(
                        velocity_model=LinearXTModel(),
                        original_scheduler=orig_cls(),
                        new_scheduler=new_cls(),
                    )
                    x = torch.ones((2, 1), device=dev, dtype=torch.float64)
                    r = torch.tensor(
                        [0.75, 1.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y = st_model(x=x, t=r)
                    (grad_r,) = torch.autograd.grad(y.sum(), (r,))
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertTrue(torch.isfinite(grad_r).all())
                    if orig_cls is new_cls:
                        torch.testing.assert_close(
                            y,
                            torch.tensor(
                                [[1.75], [2.0]], device=dev, dtype=torch.float64
                            ),
                            rtol=0.0,
                            atol=1e-12,
                        )
                        torch.testing.assert_close(
                            grad_r,
                            torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
                            rtol=0.0,
                            atol=1e-12,
                        )


if __name__ == "__main__":
    unittest.main()
