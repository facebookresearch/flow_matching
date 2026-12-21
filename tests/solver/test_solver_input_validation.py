# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver, ODESolver
from flow_matching.utils import ModelWrapper


class _ZeroVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.zeros_like(x)


class _UniformPosterior(ModelWrapper):
    def __init__(self, vocab_size: int = 4) -> None:
        super().__init__(torch.nn.Identity())
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.full(
            (*x.shape, self.vocab_size),
            1.0 / self.vocab_size,
            device=x.device,
            dtype=torch.float32,
        )


class TestSolverInputValidation(unittest.TestCase):
    def test_discrete_solver_validates_vocabulary_size_step_size_time_grid_and_div_free(
        self,
    ) -> None:
        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
        model = _UniformPosterior(vocab_size=4)

        for bad_vocab in (0, -3):
            with self.subTest(bad_vocab=bad_vocab), self.assertRaises(ValueError):
                MixtureDiscreteEulerSolver(model, path, vocabulary_size=bad_vocab)
        for bad_vocab_type in (True, 4.0, "4"):
            with self.subTest(bad_vocab_type=bad_vocab_type), self.assertRaises(
                TypeError
            ):
                MixtureDiscreteEulerSolver(
                    model, path, vocabulary_size=bad_vocab_type  # type: ignore[arg-type]
                )

        solver = MixtureDiscreteEulerSolver(
            model,
            path,
            vocabulary_size=4,
            source_distribution_p=torch.full((4,), 0.25),
        )
        x_init = torch.zeros(2, 3, dtype=torch.long)

        # Negative, zero, or non-finite step_size must raise ValueError (not silently skip steps).
        for bad_step in (-0.5, 0.0, float("nan"), float("inf")):
            with self.subTest(bad_step=bad_step), self.assertRaises(ValueError):
                solver.sample(x_init, step_size=bad_step)
        for bad_step_type in (True, "0.5"):
            with self.subTest(bad_step_type=bad_step_type), self.assertRaises(
                TypeError
            ):
                solver.sample(x_init, step_size=bad_step_type)  # type: ignore[arg-type]

        # Empty, non-1D, or non-finite time_grid must raise ValueError.
        for bad_grid in (
            torch.tensor([]),
            torch.tensor(0.5),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([0.0, float("nan"), 1.0]),
            torch.tensor([0.0, float("inf")]),
        ):
            with self.subTest(bad_grid=tuple(bad_grid.shape)), self.assertRaises(
                ValueError
            ):
                solver.sample(x_init, step_size=None, time_grid=bad_grid)

        # Non-finite float or bool div_free must fail loud (not silently fall through to 0).
        for bad_df in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_df=bad_df), self.assertRaises(ValueError):
                solver.sample(x_init, step_size=0.5, div_free=bad_df)
        with self.assertRaises(TypeError):
            solver.sample(x_init, step_size=0.5, div_free=True)  # type: ignore[arg-type]

    def test_ode_solver_validates_exact_divergence_bool_and_time_grid_shape(
        self,
    ) -> None:
        solver = ODESolver(_ZeroVelocity())
        x = torch.ones(2, 3)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        for bad_flag in ("false", 1, 0):
            with self.subTest(sample_flag=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    log_p0=_log_p0,
                    exact_divergence=bad_flag,
                )
            with self.subTest(ll_flag=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    exact_divergence=bad_flag,  # type: ignore[arg-type]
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
