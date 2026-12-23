# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper
from torch import Tensor


class LinearSystemModel(ModelWrapper):
    """Linear velocity field u(x, t) = x @ A^T with exact closed-form flow and divergence tr(A)."""

    def __init__(self, matrix: Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.matrix = torch.nn.Parameter(matrix.clone())

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        scale = float(extras.get("scale", 1.0))
        return scale * (x @ self.matrix.T)


def _isotropic_gaussian_log_p0(x: Tensor) -> Tensor:
    d = x.shape[-1]
    return -0.5 * (x.square().sum(dim=-1) + d * math.log(2.0 * math.pi))


class TestODESolverStrict(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = torch.tensor(
            [
                [0.25, -0.40, 0.15],
                [0.30, -0.10, 0.20],
                [-0.15, 0.25, 0.35],
            ],
            dtype=torch.float64,
        )
        self.model = LinearSystemModel(self.matrix)
        self.solver = ODESolver(velocity_model=self.model)

    def test_sample_linear_ode_matches_matrix_exp_and_method_order(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(10)
            x_init = torch.randn(6, 3, dtype=torch.float64)
        time_grid = torch.tensor([0.0, 1.0], dtype=torch.float64)
        expected = x_init @ torch.matrix_exp(self.matrix).T

        errors = {}
        for method in ("euler", "midpoint", "heun3", "rk4", "dopri5"):
            with self.subTest(method=method):
                sol = self.solver.sample(
                    x_init=x_init,
                    step_size=None if method == "dopri5" else 0.05,
                    method=method,
                    atol=1e-9,
                    rtol=1e-9,
                    time_grid=time_grid,
                )
                assert isinstance(sol, Tensor)
                self.assertEqual(sol.shape, x_init.shape)
                errors[method] = (sol - expected).abs().max().item()
                tol = 2e-2 if method == "euler" else 1e-4
                torch.testing.assert_close(sol, expected, rtol=tol, atol=tol)

        self.assertLess(errors["midpoint"], errors["euler"])
        self.assertLess(errors["heun3"], errors["midpoint"])
        self.assertLess(errors["rk4"], errors["heun3"])

    def test_sample_tracks_final_state_inside_no_grad(self) -> None:
        # One Euler step: x_out = x + h * x @ A.T, including descending grids.
        for direction in (1.0, -1.0):
            with self.subTest(direction=direction):
                x = torch.tensor(
                    [[1.0, 2.0, -0.5]], dtype=torch.float64, requires_grad=True
                )
                times = [0.0, 1.0] if direction > 0 else [1.0, 0.0]
                grid = torch.tensor(times, dtype=x.dtype, requires_grad=True)
                with torch.no_grad():
                    out = self.solver.sample(x, None, time_grid=grid, enable_grad=True)
                    self.assertFalse(torch.is_grad_enabled())
                self.assertIsNotNone(out.grad_fn)
                grad_x, grad_a, grad_t = torch.autograd.grad(
                    out.sum(), (x, self.model.matrix, grid)
                )
                torch.testing.assert_close(
                    grad_x,
                    1 + direction * self.matrix.sum(0, keepdim=True),
                    rtol=0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    grad_a, direction * x.expand_as(self.matrix), rtol=0, atol=1e-12
                )
                rate = (x @ self.matrix.T).sum()
                torch.testing.assert_close(
                    grad_t, torch.stack((-rate, rate)), rtol=0, atol=1e-12
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_enable_grad_tracks_cpu_grid_for_cuda_states(self) -> None:
        solver = ODESolver(lambda x, t: 0.25 * x)
        x = torch.tensor([[1.0, 2.0]], device="cuda", requires_grad=True)
        for mode in ("sample", "sample_with_density", "likelihood"):
            with self.subTest(mode=mode):
                times = [1.0, 0.0] if mode == "likelihood" else [0.0, 1.0]
                grid = torch.tensor(times, device="cpu", requires_grad=True)
                with torch.no_grad():
                    if mode == "likelihood":
                        out, _ = solver.compute_likelihood(
                            x,
                            _isotropic_gaussian_log_p0,
                            None,
                            time_grid=grid,
                            enable_grad=True,
                            exact_divergence=True,
                        )
                    else:
                        result = solver.sample(
                            x,
                            None,
                            time_grid=grid,
                            enable_grad=True,
                            exact_divergence=True,
                            log_p0=(
                                _isotropic_gaussian_log_p0
                                if mode == "sample_with_density"
                                else None
                            ),
                        )
                        out = result[0] if isinstance(result, tuple) else result
                grad = torch.autograd.grad(out.sum(), grid, allow_unused=True)[0]
                self.assertIsNotNone(grad)
                # Sum of a single Euler step = 3 + 0.75 * (t_end - t_start).
                torch.testing.assert_close(
                    grad, torch.tensor([-0.75, 0.75]), rtol=0, atol=0
                )

    def test_sample_return_intermediates_and_descending_round_trip(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(12)
            x_init = torch.randn(5, 3, dtype=torch.float64)
        time_grid = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=torch.float64)

        traj = self.solver.sample(
            x_init=x_init,
            step_size=0.05,
            method="rk4",
            time_grid=time_grid,
            return_intermediates=True,
        )
        assert isinstance(traj, Tensor)
        self.assertEqual(traj.shape, (4, 5, 3))
        for idx, t_val in enumerate(time_grid.tolist()):
            expected_t = x_init @ torch.matrix_exp(self.matrix * t_val).T
            torch.testing.assert_close(traj[idx], expected_t, rtol=1e-7, atol=1e-7)

        x_back = self.solver.sample(
            x_init=traj[-1],
            step_size=0.05,
            method="rk4",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
        )
        assert isinstance(x_back, Tensor)
        torch.testing.assert_close(x_back, x_init, rtol=1e-7, atol=1e-7)

    def test_sample_explicit_nonuniform_time_grid_and_extras_and_plain_callable(
        self,
    ) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(13)
            x_init = torch.randn(4, 3, dtype=torch.float64)
        grid = torch.tensor([0.0, 0.1, 0.35, 0.6, 1.0], dtype=torch.float64)
        sol = self.solver.sample(
            x_init=x_init,
            step_size=None,
            method="rk4",
            time_grid=grid,
            scale=0.5,
        )
        assert isinstance(sol, Tensor)
        expected = x_init @ torch.matrix_exp(0.5 * self.matrix).T
        torch.testing.assert_close(sol, expected, rtol=1e-5, atol=1e-5)

        plain_solver = ODESolver(
            velocity_model=lambda x, t, **kw: 0.5 * (x @ self.matrix.T)
        )
        sol_plain = plain_solver.sample(
            x_init=x_init, step_size=None, method="rk4", time_grid=grid
        )
        assert isinstance(sol_plain, Tensor)
        torch.testing.assert_close(sol_plain, sol, rtol=1e-12, atol=1e-12)

    def test_compute_likelihood_nonzero_divergence_exact_and_gradients(self) -> None:
        """For u(x) = A x, exact log p_1(x_1) = log p_0(exp(-A) x_1) - tr(A)."""
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(21)
            x_1_data = torch.randn(5, 3, dtype=torch.float64)
        time_grid = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)

        for enable_grad in (False, True):
            for return_intermediates in (False, True):
                with self.subTest(
                    enable_grad=enable_grad,
                    return_intermediates=return_intermediates,
                ):
                    model = LinearSystemModel(self.matrix)
                    solver = ODESolver(velocity_model=model)
                    x_1 = x_1_data.clone().requires_grad_(enable_grad)

                    sol, log_p = solver.compute_likelihood(
                        x_1=x_1,
                        log_p0=_isotropic_gaussian_log_p0,
                        step_size=0.05,
                        method="rk4",
                        time_grid=time_grid,
                        return_intermediates=return_intermediates,
                        exact_divergence=True,
                        enable_grad=enable_grad,
                        scale=1.0,
                    )
                    assert isinstance(sol, Tensor)
                    expected_x0 = x_1 @ torch.matrix_exp(-model.matrix).T
                    expected_log_p = _isotropic_gaussian_log_p0(
                        expected_x0
                    ) - torch.trace(model.matrix)

                    if return_intermediates:
                        self.assertEqual(sol.shape, (3, 5, 3))
                        torch.testing.assert_close(
                            sol[-1], expected_x0, rtol=1e-6, atol=1e-6
                        )
                    else:
                        self.assertEqual(sol.shape, (5, 3))
                        torch.testing.assert_close(
                            sol, expected_x0, rtol=1e-6, atol=1e-6
                        )

                    torch.testing.assert_close(
                        log_p, expected_log_p, rtol=1e-6, atol=1e-6
                    )

                    if not enable_grad:
                        self.assertFalse(sol.requires_grad)
                        self.assertFalse(log_p.requires_grad)
                    else:
                        weights = torch.tensor(
                            [0.2, -0.5, 0.8, 0.3, -0.1], dtype=torch.float64
                        )
                        actual_grads = torch.autograd.grad(
                            (log_p * weights).sum(), (x_1, model.matrix)
                        )
                        expected_grads = torch.autograd.grad(
                            (expected_log_p * weights).sum(), (x_1, model.matrix)
                        )
                        for actual_g, expected_g in zip(actual_grads, expected_grads):
                            torch.testing.assert_close(
                                actual_g, expected_g, rtol=1e-5, atol=1e-5
                            )

    def test_compute_likelihood_hutchinson_unbiased_against_closed_form(self) -> None:
        """Batched 512-probe Hutchinson mean matches closed-form log p_1(x_1) with ~5.9 sigma margin."""
        mat_f32 = self.matrix.float()
        model = LinearSystemModel(mat_f32)
        solver = ODESolver(velocity_model=model)
        n_probes = 512
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(33)
            x_1 = torch.randn(4, 3, dtype=torch.float32)
            x_1_rep = x_1.repeat(n_probes, 1)
            _, lp_rep = solver.compute_likelihood(
                x_1=x_1_rep,
                log_p0=_isotropic_gaussian_log_p0,
                step_size=0.1,
                method="rk4",
                exact_divergence=False,
                enable_grad=False,
            )

        mc_mean = lp_rep.view(n_probes, 4).mean(dim=0)
        expected_x0 = x_1 @ torch.matrix_exp(-mat_f32).T
        expected_lp = _isotropic_gaussian_log_p0(expected_x0) - torch.trace(mat_f32)
        # SE = 0.461 / sqrt(512) = 0.0204 -> atol=0.12 gives ~5.9 sigma per item.
        torch.testing.assert_close(mc_mean, expected_lp, rtol=0.0, atol=0.12)

    def test_compute_likelihood_hutchinson_support_and_trace_gradient_at_fixed_point(
        self,
    ) -> None:
        """At fixed point x_1 = 0, source density has zero grad so matrix grad tests trace autograd directly."""
        mat_2d = torch.tensor([[0.25, 0.50], [0.25, -0.125]], dtype=torch.float32)
        model = LinearSystemModel(mat_2d)
        solver = ODESolver(velocity_model=model)
        n = 64
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(643)
            _, log_p = solver.compute_likelihood(
                x_1=torch.zeros(n, 2, dtype=torch.float32),
                log_p0=_isotropic_gaussian_log_p0,
                step_size=0.25,
                method="midpoint",
                exact_divergence=False,
                enable_grad=True,
            )

        # For z in {-1, +1}^2, z^T A z = tr(A) + z_0 z_1 (A_01 + A_10) = 0.125 +/- 0.75.
        # log_p(0) = log_p0(0) - z^T A z = -log(2*pi) - 0.125 -/+ 0.75.
        off_diag_term = -log_p - math.log(2.0 * math.pi) - 0.125
        torch.testing.assert_close(
            off_diag_term.abs(), torch.full_like(off_diag_term, 0.75)
        )
        # Both Rademacher signs must appear (fails if exact divergence was used instead).
        self.assertTrue((off_diag_term > 0).any() and (off_diag_term < 0).any())

        (grad_m,) = torch.autograd.grad(log_p.mean(), (model.matrix,))
        # d/dA_ii (-z^T A z) = -z_i^2 = -1; d/dA_01 = d/dA_10 = -mean(z_0 * z_1).
        torch.testing.assert_close(
            grad_m.diagonal(), -torch.ones(2), rtol=0.0, atol=1e-6
        )
        torch.testing.assert_close(
            grad_m[0, 1], -off_diag_term.sign().mean(), rtol=0.0, atol=1e-6
        )
        torch.testing.assert_close(grad_m[1, 0], grad_m[0, 1], rtol=0.0, atol=1e-6)

    def test_compute_likelihood_invalid_time_grid_raises(self) -> None:
        x_1 = torch.zeros(2, 3)
        for bad_grid in (
            torch.tensor([0.0, 1.0]),
            torch.tensor([0.9, 0.0]),
            torch.tensor([1.0, 0.1]),
        ):
            with self.subTest(bad_grid=bad_grid.tolist()):
                with self.assertRaises(AssertionError):
                    self.solver.compute_likelihood(
                        x_1=x_1,
                        log_p0=_isotropic_gaussian_log_p0,
                        step_size=0.1,
                        time_grid=bad_grid,
                    )


if __name__ == "__main__":
    unittest.main()
