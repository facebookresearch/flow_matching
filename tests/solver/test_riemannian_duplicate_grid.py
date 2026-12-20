# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, FlatTorus, Sphere


class _CountingConstVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.calls = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        self.calls += 1
        return torch.ones_like(x)


class TestRiemannianDuplicateTimeGrid(unittest.TestCase):
    """Regression tests for duplicate timestamps and zero-length steps in RiemannianODESolver."""

    def test_duplicate_initial_and_singleton_time_grids_do_not_produce_nan(
        self,
    ) -> None:
        for grid, expected_vals, expected_calls in (
            ([0.0, 0.0], [0.0, 0.0], 0),
            ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 1),
            ([0.0, 0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0], 2),
            ([0.0, 1.0, 1.0], [0.0, 1.0, 1.0], 1),
        ):
            with self.subTest(grid=grid):
                model = _CountingConstVelocity()
                solver = RiemannianODESolver(Euclidean(), model)
                x0 = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
                out = solver.sample(
                    x_init=x0,
                    step_size=None,
                    method="euler",
                    time_grid=torch.tensor(grid, dtype=torch.float64),
                    return_intermediates=True,
                    enable_grad=True,
                )
                self.assertEqual(model.calls, expected_calls)
                self.assertEqual(out.shape, (len(grid), 2, 3))
                self.assertTrue(torch.isfinite(out).all())
                expected = (
                    torch.tensor(expected_vals, dtype=torch.float64)
                    .view(-1, 1, 1)
                    .expand(len(grid), 2, 3)
                )
                torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-12)
                (grad_x0,) = torch.autograd.grad(out.sum(), (x0,))
                torch.testing.assert_close(
                    grad_x0,
                    torch.full_like(x0, float(len(grid))),
                    rtol=0.0,
                    atol=1e-12,
                )

    def test_singleton_grid_detaches_when_enable_grad_false_and_respects_projx(
        self,
    ) -> None:
        # enable_grad=False must detach x_init for both return_intermediates=False and True.
        model = _CountingConstVelocity()
        solver_euc = RiemannianODESolver(Euclidean(), model)
        x_req = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        for ret_inter in (False, True):
            with self.subTest(return_intermediates=ret_inter):
                out = solver_euc.sample(
                    x_init=x_req,
                    step_size=None,
                    time_grid=torch.tensor([0.0, 0.0], dtype=torch.float64),
                    return_intermediates=ret_inter,
                    enable_grad=False,
                )
                self.assertFalse(out.requires_grad)
                self.assertNotEqual(out.data_ptr(), x_req.data_ptr())

        # projx=True must still project onto the manifold when zero steps remain.
        for name, manifold, x_off in (
            ("Sphere", Sphere(), torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float64)),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[10.0, -1.0]], dtype=torch.float64),
            ),
        ):
            solver = RiemannianODESolver(manifold, _CountingConstVelocity())
            expected_proj = manifold.projx(x_off)
            for projx in (True, False):
                for ret_inter in (False, True):
                    with self.subTest(
                        manifold=name, projx=projx, return_intermediates=ret_inter
                    ):
                        out = solver.sample(
                            x_init=x_off,
                            step_size=None,
                            projx=projx,
                            time_grid=torch.tensor([0.0, 0.0], dtype=torch.float64),
                            return_intermediates=ret_inter,
                        )
                        target = expected_proj if projx else x_off
                        if ret_inter:
                            target = torch.stack([target, target], dim=0)
                        torch.testing.assert_close(out, target, rtol=0.0, atol=1e-12)

    def test_fixed_step_rounding_does_not_execute_zero_length_terminal_step(
        self,
    ) -> None:
        # In float32, ceil((1.0 - 0.7) / 0.1) == 4 creates a duplicate terminal 1.0.
        model = _CountingConstVelocity()
        solver = RiemannianODESolver(Euclidean(), model)
        x0 = torch.zeros(2, 3, dtype=torch.float32)
        out = solver.sample(
            x_init=x0,
            step_size=0.1,
            method="euler",
            time_grid=torch.tensor([0.7, 1.0], dtype=torch.float32),
            return_intermediates=True,
        )
        self.assertEqual(model.calls, 3)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[0], torch.zeros_like(x0), rtol=0.0, atol=1e-6)
        torch.testing.assert_close(
            out[1], torch.full_like(x0, 0.3), rtol=0.0, atol=1e-6
        )

    def test_autograd_through_time_grid_is_preserved_for_strict_and_duplicate_grids(
        self,
    ) -> None:
        class LinearTimeVelocity(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x) * (2.0 * t)

        solver = RiemannianODESolver(Euclidean(), LinearTimeVelocity())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for grid_vals, expected_grad in (
                ([0.0, 0.5, 1.0], [0.0, 0.0, 2.0]),
                ([0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.0, 2.0]),
            ):
                with self.subTest(device=dev, grid=grid_vals):
                    t = torch.tensor(
                        grid_vals,
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x0 = torch.ones((1, 1), device=dev, dtype=torch.float64)
                    y = solver.sample(
                        x_init=x0,
                        step_size=None,
                        method="midpoint",
                        time_grid=t,
                        return_intermediates=True,
                        enable_grad=True,
                    )
                    self.assertEqual(y.shape, (len(grid_vals), 1, 1))
                    self.assertTrue(torch.isfinite(y).all())
                    torch.testing.assert_close(
                        y[-1],
                        torch.full((1, 1), 2.0, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    (grad_t,) = torch.autograd.grad(y[-1].sum(), (t,))
                    torch.testing.assert_close(
                        grad_t,
                        torch.tensor(expected_grad, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )


if __name__ == "__main__":
    unittest.main()
