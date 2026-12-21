# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np
import torch
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class _ZeroVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.zeros_like(x)


class _LinearVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return 0.5 * x


class TestODESolverInputValidation(unittest.TestCase):
    def test_ode_solver_validates_bool_flags_step_size_and_time_grid(self) -> None:
        solver = ODESolver(_ZeroVelocity())
        x = torch.ones(2, 3)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        # Exact bool validation for all boolean flags across sample() and compute_likelihood().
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
            with self.subTest(sample_grad=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    enable_grad=bad_flag,
                )
            with self.subTest(ll_grad=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    enable_grad=bad_flag,  # type: ignore[arg-type]
                )
            with self.subTest(sample_unused=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    allow_unused_x=bad_flag,
                )
            with self.subTest(ll_unused=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    allow_unused_x=bad_flag,  # type: ignore[arg-type]
                )

        # Reject bool/non-real and non-positive/non-finite step_size (active under python -O).
        for bad_step_type in (True, False, "0.5"):
            with self.subTest(bad_step_type=bad_step_type), self.assertRaises(
                TypeError
            ):
                solver.sample(x, step_size=bad_step_type)  # type: ignore[arg-type]
            with self.subTest(ll_step_type=bad_step_type), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=bad_step_type,  # type: ignore[arg-type]
                )
        for bad_step_val in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_step_val=bad_step_val), self.assertRaises(ValueError):
                solver.sample(x, step_size=bad_step_val)
            with self.subTest(ll_step_val=bad_step_val), self.assertRaises(ValueError):
                solver.compute_likelihood(x, log_p0=_log_p0, step_size=bad_step_val)

        # Reject empty, 0-D, 2-D, single-element, non-floating, non-finite, and non-monotonic time_grid.
        for bad_grid in (
            torch.tensor([]),
            torch.tensor(0.0),
            torch.tensor([0.5]),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([False, True], dtype=torch.bool),
            torch.tensor([0.0, float("nan"), 1.0]),
            torch.tensor([0.0, float("inf")]),
            torch.tensor([0.0, 0.5, 0.5, 1.0]),
            torch.tensor([1.0, 2.0, 0.0]),
        ):
            with self.subTest(sample_grid=bad_grid.tolist()), self.assertRaises(
                ValueError
            ):
                solver.sample(x, step_size=0.5, time_grid=bad_grid)
            with self.subTest(ll_grid=bad_grid.tolist()), self.assertRaises(ValueError):
                solver.compute_likelihood(
                    x, log_p0=_log_p0, step_size=0.5, time_grid=bad_grid
                )

    def test_ode_solver_accepts_numpy_real_step_sizes_with_exact_parity(self) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 3, dtype=torch.float64)
        grid = torch.tensor([0.0, 1.0], dtype=torch.float64)
        expected = solver.sample(x, step_size=0.25, method="euler", time_grid=grid)

        for np_step in (np.float16(0.25), np.float32(0.25), np.float64(0.25)):
            with self.subTest(step_type=type(np_step).__name__):
                actual = solver.sample(
                    x,
                    step_size=np_step,  # type: ignore[arg-type]
                    method="euler",
                    time_grid=grid,
                )
                torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_ode_solver_validation_skips_data_dependent_checks_under_fake_and_make_fx(
        self,
    ) -> None:
        from flow_matching.solver.ode_solver import (
            _is_in_transform,
            _validate_time_grid_values,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        # Concrete floating grid is validated eagerly; meta / FakeTensorMode / make_fx skip host syncs.
        concrete = torch.tensor([0.0, 1.0])
        self.assertFalse(_is_in_transform(concrete))
        _validate_time_grid_values(concrete)

        meta_grid = torch.empty(2, device="meta")
        self.assertTrue(_is_in_transform(meta_grid))
        _validate_time_grid_values(meta_grid)

        with FakeTensorMode():
            t_fake = torch.tensor([0.0, 1.0])
            self.assertTrue(_is_in_transform(t_fake))
            _validate_time_grid_values(t_fake)

        def _traced_validate(tg: torch.Tensor) -> torch.Tensor:
            _validate_time_grid_values(tg)
            return tg + 0.0

        for tracing_mode in ("fake", "symbolic", "real"):
            with self.subTest(tracing_mode=tracing_mode):
                gm = make_fx(
                    _traced_validate,
                    tracing_mode=tracing_mode,
                )(torch.tensor([0.0, 1.0]))
                torch.testing.assert_close(
                    gm(torch.tensor([0.0, 1.0])),
                    torch.tensor([0.0, 1.0]),
                    rtol=0.0,
                    atol=0.0,
                )


if __name__ == "__main__":
    unittest.main()
