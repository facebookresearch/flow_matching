# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import math
import unittest
from typing import Sequence
from unittest.mock import patch

import flow_matching.solver.riemannian_ode_solver as riemannian_mod
import torch
from flow_matching.solver.riemannian_ode_solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, FlatTorus, Sphere


class HundredVelocityModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.ones_like(x) * 100.0


class ZeroVelocityModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.zeros_like(x)


class ExtraModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, must_be_true: bool = False, **extras
    ) -> torch.Tensor:
        if not must_be_true:
            raise AssertionError("must_be_true must be True")
        return torch.zeros_like(x)


class RotationVelocityModel(ModelWrapper):
    """Exact tangent rotation on S^2 around z-axis: d/dt (x, y, z) = omega * (-y, x, 0)."""

    def __init__(self, omega: float = 1.0) -> None:
        super().__init__(torch.nn.Identity())
        self.omega = torch.nn.Parameter(torch.tensor(omega, dtype=torch.float64))

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.omega * torch.stack(
            [-x[..., 1], x[..., 0], torch.zeros_like(x[..., 2])], dim=-1
        )


class ConstantTorusVelocityModel(ModelWrapper):
    def __init__(self, v: Sequence[float]) -> None:
        super().__init__(torch.nn.Identity())
        self.v = torch.nn.Parameter(torch.tensor(v, dtype=torch.float64))

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.v.expand_as(x)


class LinearTimeVelocityModel(ModelWrapper):
    """Time-dependent velocity field u(x, t) = 2 * t with exact integral x_0 + t^2."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return 2.0 * t * torch.ones_like(x)


class TestRiemannianODESolver(unittest.TestCase):
    def setUp(self) -> None:
        rng_ctx = torch.random.fork_rng(devices=[])
        rng_ctx.__enter__()
        self.addCleanup(rng_ctx.__exit__, None, None, None)
        torch.default_generator.manual_seed(1006)
        self.manifold = Sphere()
        self.velocity_model = HundredVelocityModel()
        self.solver = RiemannianODESolver(self.manifold, self.velocity_model)
        self.extra_model = ExtraModel()
        self.extra_solver = RiemannianODESolver(self.manifold, self.extra_model)

    def test_init(self) -> None:
        self.assertEqual(self.solver.manifold, self.manifold)
        self.assertEqual(self.solver.velocity_model, self.velocity_model)

    def test_sample_euler(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="euler", time_grid=time_grid
        )
        self.assertTrue(
            torch.allclose(
                result,
                torch.nn.functional.normalize(
                    torch.tensor([1.0, 1.0, 1.0]), dim=0, p=2.0
                ),
                rtol=1e-3,
            )
        )

    def test_sample_midpoint(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="midpoint", time_grid=time_grid
        )
        self.assertTrue(
            torch.allclose(
                result,
                torch.nn.functional.normalize(
                    torch.tensor([1.0, 1.0, 1.0]), dim=0, p=2.0
                ),
                rtol=1e-3,
            )
        )

    def test_sample_rk4(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="rk4", time_grid=time_grid
        )
        self.assertTrue(
            torch.allclose(
                result,
                torch.nn.functional.normalize(
                    torch.tensor([1.0, 1.0, 1.0]), dim=0, p=2.0
                ),
                rtol=1e-3,
            )
        )

    def test_zero_velocity_euler(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        zero_velocity_model = ZeroVelocityModel()
        solver = RiemannianODESolver(self.manifold, zero_velocity_model)
        result = solver.sample(x_init, step_size, method="euler", time_grid=time_grid)
        self.assertTrue(torch.allclose(result, x_init))

    def test_zero_velocity_midpoint(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        zero_velocity_model = ZeroVelocityModel()
        solver = RiemannianODESolver(self.manifold, zero_velocity_model)
        result = solver.sample(
            x_init, step_size, method="midpoint", time_grid=time_grid
        )
        self.assertTrue(torch.allclose(result, x_init))

    def test_zero_velocity_rk4(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        zero_velocity_model = ZeroVelocityModel()
        solver = RiemannianODESolver(self.manifold, zero_velocity_model)
        result = solver.sample(x_init, step_size, method="rk4", time_grid=time_grid)
        self.assertTrue(torch.allclose(result, x_init))

    def test_sample_euler_step_size_none(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        time_grid = torch.linspace(0.0, 1.0, steps=100)
        result = self.solver.sample(
            x_init,
            None,  # type: ignore[arg-type]
            method="euler",
            time_grid=time_grid,
        )
        self.assertTrue(
            torch.allclose(
                result,
                torch.nn.functional.normalize(
                    torch.tensor([1.0, 1.0, 1.0]), dim=0, p=2.0
                ),
                rtol=1e-3,
            )
        )

    @unittest.skipUnless(
        riemannian_mod.TQDM_AVAILABLE, "Requires optional tqdm dependency"
    )
    def test_sample_euler_verbose(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="euler", time_grid=time_grid, verbose=True
        )
        self.assertTrue(isinstance(result, torch.Tensor))

    def test_sample_return_intermediates_euler(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 0.5, 1.0])
        result = self.solver.sample(
            x_init,
            step_size,
            method="euler",
            time_grid=time_grid,
            return_intermediates=True,
        )
        self.assertEqual(result.shape, (3, 1, 3))  # Three grid points

    def test_model_extras(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3))
        step_size = 0.01
        time_grid = torch.tensor([0.0, 0.5, 1.0])
        result = self.extra_solver.sample(
            x_init,
            step_size,
            method="euler",
            time_grid=time_grid,
            return_intermediates=True,
            must_be_true=True,
        )
        self.assertEqual(result.shape, (3, 1, 3))

        with self.assertRaises(AssertionError):
            self.extra_solver.sample(
                x_init,
                step_size,
                method="euler",
                time_grid=time_grid,
                return_intermediates=True,
            )

    def test_gradient(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3)).detach().clone()
        x_init.requires_grad_(True)
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="euler", time_grid=time_grid, enable_grad=True
        )
        result.sum().backward()
        self.assertIsInstance(x_init.grad, torch.Tensor)

    def test_no_gradient(self) -> None:
        x_init = self.manifold.projx(torch.randn(1, 3)).detach().clone()
        x_init.requires_grad_(True)
        step_size = 0.01
        time_grid = torch.tensor([0.0, 1.0])
        result = self.solver.sample(
            x_init, step_size, method="euler", time_grid=time_grid, enable_grad=False
        )
        with self.assertRaises(RuntimeError):
            result.sum().backward()

    def test_analytic_sphere_rotation_and_method_accuracy(self) -> None:
        """Rotation around z-axis on S^2 has exact trajectory (cos(omega*t), sin(omega*t), 0)."""
        omega = math.pi / 2.0
        model = RotationVelocityModel(omega=omega)
        solver = RiemannianODESolver(Sphere(), model)
        x_init = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        time_grid = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        expected = torch.tensor(
            [
                [[1.0, 0.0, 0.0]],
                [[math.cos(omega * 0.5), math.sin(omega * 0.5), 0.0]],
                [[math.cos(omega), math.sin(omega), 0.0]],
            ],
            dtype=torch.float64,
        )

        errors = {}
        for method in ("euler", "midpoint", "rk4"):
            with self.subTest(method=method):
                sol = solver.sample(
                    x_init=x_init,
                    step_size=0.05,
                    method=method,
                    time_grid=time_grid,
                    return_intermediates=True,
                )
                self.assertEqual(sol.shape, expected.shape)
                torch.testing.assert_close(
                    sol.norm(dim=-1),
                    torch.ones(3, 1, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                errors[method] = (sol[-1] - expected[-1]).abs().max().item()
                torch.testing.assert_close(sol, expected, rtol=1e-2, atol=1e-2)

        self.assertLess(errors["midpoint"], errors["euler"])
        self.assertLess(errors["rk4"], errors["midpoint"])

    def test_analytic_flat_torus_and_parameter_gradients(self) -> None:
        model = ConstantTorusVelocityModel([1.2, -0.7])
        solver = RiemannianODESolver(FlatTorus(), model)
        x_init = torch.tensor([[1.0, 2.0], [0.5, 3.0]], dtype=torch.float64)
        time_grid = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)

        sol = solver.sample(
            x_init=x_init,
            step_size=0.125,
            method="rk4",
            time_grid=time_grid,
            return_intermediates=True,
            enable_grad=True,
        )
        expected = (
            x_init.unsqueeze(0) + time_grid[:, None, None] * model.v.view(1, 1, 2)
        ) % (2.0 * math.pi)
        torch.testing.assert_close(sol, expected, rtol=1e-10, atol=1e-10)

        (grad_v,) = torch.autograd.grad(sol[-1].sum(), model.v)
        torch.testing.assert_close(
            grad_v,
            torch.tensor([2.0, 2.0], dtype=torch.float64),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_analytic_euclidean_linear_ode_and_time_dependent_field(self) -> None:
        class LinearField(ModelWrapper):
            def __init__(self, matrix: torch.Tensor) -> None:
                super().__init__(torch.nn.Identity())
                self.matrix = matrix

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x @ self.matrix.T

        mat = torch.tensor([[0.2, -0.5], [0.3, -0.1]], dtype=torch.float64)
        solver = RiemannianODESolver(Euclidean(), LinearField(mat))
        x_init = torch.tensor([[1.0, -0.5], [0.2, 1.3]], dtype=torch.float64)
        sol = solver.sample(
            x_init=x_init,
            step_size=0.05,
            method="rk4",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
        expected = x_init @ torch.matrix_exp(mat).T
        torch.testing.assert_close(sol, expected, rtol=1e-6, atol=1e-6)

        # Time-dependent velocity u(x, t) = 2 * t has exact trajectory x_0 + t^2
        # on an explicit FP64 grid (verifies stage times are passed to the model).
        time_solver = RiemannianODESolver(Euclidean(), LinearTimeVelocityModel())
        times = torch.linspace(0.0, 1.0, 9, dtype=torch.float64)
        x0_td = torch.tensor([[2.0, -0.25]], dtype=torch.float64)
        for method in ("midpoint", "rk4"):
            with self.subTest(method=method):
                out = time_solver.sample(
                    x0_td,
                    step_size=None,  # type: ignore[arg-type]
                    method=method,
                    time_grid=times,
                    return_intermediates=True,
                )
                torch.testing.assert_close(
                    out, x0_td[None] + times[:, None, None] ** 2, rtol=0.0, atol=1e-12
                )

    def test_projx_and_proju_flags(self) -> None:
        class RadialModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x  # Purely normal to the unit sphere.

        solver = RiemannianODESolver(Sphere(), RadialModel())
        x_init = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)

        # With proju=True and projx=False, normal velocity projects to 0 -> stays fixed.
        out_proju = solver.sample(
            x_init, step_size=0.1, method="euler", projx=False, proju=True
        )
        torch.testing.assert_close(out_proju, x_init, rtol=1e-12, atol=1e-12)

        # With projx=True and proju=False, radial step is renormalized onto unit sphere.
        out_projx = solver.sample(
            x_init, step_size=0.1, method="euler", projx=True, proju=False
        )
        torch.testing.assert_close(out_projx, x_init, rtol=1e-12, atol=1e-12)

        # With projx=False and proju=False, x grows exponentially off the sphere.
        out_free = solver.sample(
            x_init, step_size=0.1, method="euler", projx=False, proju=False
        )
        expected_free = x_init * ((1.0 + 0.1) ** 10)
        torch.testing.assert_close(out_free, expected_free, rtol=1e-10, atol=1e-10)

    def test_validation_errors_and_missing_tqdm(self) -> None:
        x_init = torch.tensor([[1.0, 0.0, 0.0]])
        with self.assertRaises(AssertionError):
            self.solver.sample(x_init, step_size=0.1, method="unknown_method")
        with self.assertRaises(AssertionError):
            self.solver.sample(
                x_init, step_size=1.0, time_grid=torch.tensor([0.0, 1.0])
            )
        with patch.object(riemannian_mod, "TQDM_AVAILABLE", False):
            with self.assertRaises(ImportError):
                self.solver.sample(x_init, step_size=0.1, verbose=True)


if __name__ == "__main__":
    unittest.main()
