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


class _LinearVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return -0.5 * x


class TestODESolverInputValidation(unittest.TestCase):
    def test_ode_solver_validates_bool_flags_step_size_and_time_grid(self) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 3)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        # Reject non-bool flags on paths that previously coerced them silently.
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
            with self.subTest(sample_unused=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    allow_unused_x=bad_flag,
                )

        # Reject bool and non-real/multi-element/empty Tensor or ndarray step_size with TypeError.
        for bad_step_type in (
            True,
            False,
            torch.tensor(True),
            torch.tensor([]),
            torch.tensor([0.25, 0.5]),
            torch.tensor(0.25 + 0j),
            np.array(True),
            np.array([]),
            np.array([0.25, 0.5]),
            np.array(0.25 + 0j),
        ):
            with self.subTest(sample_step_type=bad_step_type), self.assertRaises(
                TypeError
            ):
                solver.sample(x, step_size=bad_step_type)  # type: ignore[arg-type]
            with self.subTest(ll_step_type=bad_step_type), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=bad_step_type,  # type: ignore[arg-type]
                )

        # Reject non-positive and non-finite step_size (including 0-D tensors) with ValueError.
        for bad_step_val in (
            0.0,
            -0.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            torch.tensor(0.0),
            torch.tensor(float("nan")),
        ):
            with self.subTest(sample_step_val=bad_step_val), self.assertRaises(
                ValueError
            ):
                solver.sample(x, step_size=bad_step_val)  # type: ignore[arg-type]
            with self.subTest(ll_step_val=bad_step_val), self.assertRaises(ValueError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=bad_step_val,  # type: ignore[arg-type]
                )

        # Reject non-floating time_grid with TypeError (active under python -O).
        for bad_dtype_grid in (
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([False, True], dtype=torch.bool),
        ):
            with self.subTest(sample_dtype=bad_dtype_grid.dtype), self.assertRaises(
                TypeError
            ):
                solver.sample(x, step_size=0.5, time_grid=bad_dtype_grid)
            with self.subTest(ll_dtype=bad_dtype_grid.dtype), self.assertRaises(
                TypeError
            ):
                solver.compute_likelihood(
                    x, log_p0=_log_p0, step_size=0.5, time_grid=bad_dtype_grid
                )

        # Reject empty, non-1D, non-finite, and non-monotonic time_grid with ValueError.
        for bad_grid in (
            torch.tensor([]),
            torch.tensor(0.0),
            torch.tensor([[0.0, 1.0]]),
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

    def test_ode_solver_preserves_numpy_real_0d_tensor_step_size_and_single_point_grid(
        self,
    ) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 3, dtype=torch.float64)
        grid = torch.tensor([0.0, 1.0], dtype=torch.float64)
        expected = solver.sample(x, step_size=0.25, method="euler", time_grid=grid)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        for real_step in (
            np.float16(0.25),
            np.float32(0.25),
            np.float64(0.25),
            np.array(0.25, dtype=np.float64),
            np.array([0.25], dtype=np.float64),
            torch.tensor(0.25, dtype=torch.float64),
            torch.tensor([0.25], dtype=torch.float64),
        ):
            with self.subTest(
                step_type=type(real_step).__name__,
                shape=getattr(real_step, "shape", ()),
            ):
                actual = solver.sample(
                    x,
                    step_size=real_step,  # type: ignore[arg-type]
                    method="euler",
                    time_grid=grid,
                )
                torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

        # Differentiable 0-D and 1-element Tensor step_size must preserve gradients through odeint.
        # For u(x, t) = x on [0, 1] with Euler step h = 0.3, y(h) = (1 + h)^3 * (2 - 3h)
        # and dy/dh = 3*(1 + h)^2*(2 - 3h) - 3*(1 + h)^3 = -1.014 at h = 0.3.
        pos_solver = ODESolver(lambda x, t: x)
        for h_raw in (0.3, [0.3], [[0.3]]):
            with self.subTest(grad_h=h_raw):
                x_g = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
                h_g = torch.tensor(h_raw, dtype=torch.float64, requires_grad=True)
                y_g = pos_solver.sample(  # type: ignore[call-overload]
                    x_g,
                    step_size=h_g,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                    enable_grad=True,
                )
                grad_h = torch.autograd.grad(y_g.sum(), h_g, allow_unused=True)[0]
                self.assertIsNotNone(grad_h)
                assert grad_h is not None
                self.assertEqual(grad_h.shape, h_g.shape)
                torch.testing.assert_close(
                    grad_h.reshape(()),
                    torch.tensor(-1.014, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

        # 0-D tensor step_size also works for compute_likelihood.
        _, ll_float = solver.compute_likelihood(
            x,
            _log_p0,
            step_size=0.25,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        _, ll_tensor = solver.compute_likelihood(
            x,
            _log_p0,
            step_size=torch.tensor(0.25),  # type: ignore[arg-type]
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        torch.testing.assert_close(ll_tensor, ll_float, rtol=0.0, atol=0.0)

        # Single-point time_grid returns x_init (or shape (1, *x.shape) for intermediates).
        single_grid = torch.tensor([0.5], dtype=torch.float64)
        out_final = solver.sample(x, step_size=None, time_grid=single_grid)
        torch.testing.assert_close(out_final, x, rtol=0.0, atol=0.0)
        out_interm = solver.sample(
            x, step_size=None, time_grid=single_grid, return_intermediates=True
        )
        self.assertEqual(tuple(out_interm.shape), (1, 2, 3))
        torch.testing.assert_close(out_interm[0], x, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
