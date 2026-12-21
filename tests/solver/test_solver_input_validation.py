# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class _ZeroVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.zeros_like(x)


class TestODESolverInputValidation(unittest.TestCase):
    def test_ode_solver_validates_bool_flags_and_time_grid_shape(self) -> None:
        solver = ODESolver(_ZeroVelocity())
        x = torch.ones(2, 3)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        for bad_flag in ("false", 1, 0):
            with self.subTest(sample_exact=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    log_p0=_log_p0,
                    exact_divergence=bad_flag,
                )
            with self.subTest(ll_exact=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    exact_divergence=bad_flag,  # type: ignore[arg-type]
                )
            with self.subTest(sample_interm=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    return_intermediates=bad_flag,
                )
            with self.subTest(ll_interm=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    return_intermediates=bad_flag,  # type: ignore[arg-type]
                )

        for bad_grid in (
            torch.tensor([]),
            torch.tensor(0.0),
            torch.tensor([[0.0, 1.0]]),
        ):
            with self.subTest(sample_grid=tuple(bad_grid.shape)), self.assertRaises(
                ValueError
            ):
                solver.sample(x, step_size=0.5, time_grid=bad_grid)
            with self.subTest(ll_grid=tuple(bad_grid.shape)), self.assertRaises(
                ValueError
            ):
                solver.compute_likelihood(
                    x, log_p0=_log_p0, step_size=0.5, time_grid=bad_grid
                )


if __name__ == "__main__":
    unittest.main()
