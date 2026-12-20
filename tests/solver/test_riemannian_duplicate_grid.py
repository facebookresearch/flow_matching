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

    def test_vmap_and_compile_preserve_fixed_shape_on_strict_grids(self) -> None:
        class ConstOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 0.0 + 1.0

        solver = RiemannianODESolver(Euclidean(), ConstOne())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                grids = torch.tensor(
                    [[0.0, 1.0], [0.25, 1.0]], device=dev, dtype=torch.float32
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
                batched = torch.vmap(lambda g: solver.sample(x0, None, time_grid=g))(
                    grids
                )
                torch.testing.assert_close(
                    batched.squeeze(),
                    torch.tensor([1.0, 0.75], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-6,
                )

        try:
            torch._dynamo.reset()
            x0_cpu = torch.zeros((1, 1), dtype=torch.float32)
            compiled = torch.compile(
                lambda g: solver.sample(x0_cpu, None, time_grid=g),
                backend="aot_eager",
                fullgraph=True,
            )
            out = compiled(torch.tensor([0.25, 1.0], dtype=torch.float32))
            torch.testing.assert_close(
                out, torch.tensor([[0.75]], dtype=torch.float32), rtol=0.0, atol=1e-6
            )
        finally:
            torch._dynamo.reset()

    def test_duplicate_terminal_time_grad_agrees_across_return_modes(self) -> None:
        class ConstOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 0.0 + 1.0

        solver = RiemannianODESolver(Euclidean(), ConstOne())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float64)
                t_a = torch.tensor(
                    [0.0, 1.0, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                y_final = solver.sample(
                    x0,
                    None,
                    time_grid=t_a,
                    return_intermediates=False,
                    enable_grad=True,
                )
                (g_final,) = torch.autograd.grad(y_final.sum(), (t_a,))

                t_b = torch.tensor(
                    [0.0, 1.0, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                y_all = solver.sample(
                    x0,
                    None,
                    time_grid=t_b,
                    return_intermediates=True,
                    enable_grad=True,
                )
                (g_inter,) = torch.autograd.grad(y_all[-1].sum(), (t_b,))

                expected = torch.tensor(
                    [-1.0, 0.0, 1.0], device=dev, dtype=torch.float64
                )
                torch.testing.assert_close(g_final, expected, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(g_inter, expected, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(g_final, g_inter, rtol=0.0, atol=0.0)

    def test_column_time_grid_and_multivalued_rejection(self) -> None:
        class LinearTimeVelocity(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return 2.0 * t * torch.ones_like(x)

        solver = RiemannianODESolver(Euclidean(), LinearTimeVelocity())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for ret_inter in (False, True):
                with self.subTest(device=dev, return_intermediates=ret_inter):
                    t_col = torch.tensor(
                        [[0.0], [0.5], [1.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x0 = torch.zeros((2, 3, 4), device=dev, dtype=torch.float64)
                    y = solver.sample(
                        x_init=x0,
                        step_size=None,
                        method="midpoint",
                        time_grid=t_col,
                        return_intermediates=ret_inter,
                        enable_grad=True,
                    )
                    y_final = y[-1] if ret_inter else y
                    torch.testing.assert_close(
                        y_final, torch.ones_like(x0), rtol=0.0, atol=1e-12
                    )
                    (g_col,) = torch.autograd.grad(y_final.mean(), (t_col,))
                    torch.testing.assert_close(
                        g_col,
                        torch.tensor(
                            [[0.0], [0.0], [2.0]], device=dev, dtype=torch.float64
                        ),
                        rtol=0.0,
                        atol=1e-12,
                    )

        with self.assertRaises(ValueError):
            solver.sample(
                torch.zeros((1, 2)),
                step_size=None,
                time_grid=torch.tensor([[0.0, 0.25], [0.5, 1.0]]),
            )
        with self.assertRaises(ValueError):
            solver.sample(
                torch.zeros((1, 2)),
                step_size=None,
                time_grid=torch.tensor(0.5),
            )

    def test_vmap_and_compile_mask_singular_duplicate_endpoint(self) -> None:
        class SingularAtOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x) / (1.0 - t)

        solver = RiemannianODESolver(Euclidean(), SingularAtOne())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                grids = torch.tensor(
                    [[0.0, 1.0, 1.0], [0.5, 1.0, 1.0]],
                    device=dev,
                    dtype=torch.float32,
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
                out = torch.vmap(lambda g: solver.sample(x0, None, time_grid=g))(grids)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(
                    out.squeeze(),
                    torch.tensor([1.0, 1.0], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-6,
                )

    def test_vmap_of_grad_preserves_fixed_shape_path(self) -> None:
        class ConstOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 0.0 + 1.0

        solver = RiemannianODESolver(Euclidean(), ConstOne())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                grids = torch.tensor(
                    [[0.0, 1.0], [0.25, 1.0]], device=dev, dtype=torch.float32
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)

                def loss_fn(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    return solver.sample(x, None, time_grid=g, enable_grad=True).sum()

                g_grid = torch.vmap(
                    torch.func.grad(loss_fn, argnums=1), in_dims=(None, 0)
                )(x0, grids)
                g_x = torch.vmap(
                    torch.func.grad(loss_fn, argnums=0), in_dims=(None, 0)
                )(x0, grids)
                torch.testing.assert_close(
                    g_grid,
                    torch.tensor(
                        [[-1.0, 1.0], [-1.0, 1.0]], device=dev, dtype=torch.float32
                    ),
                    rtol=0.0,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    g_x,
                    torch.ones((2, 1, 1), device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-6,
                )

    def test_duplicate_grid_backward_and_projx_agree_across_eager_vmap_and_compile(
        self,
    ) -> None:
        class SingularLinear(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x / (1.0 - t)

        class ConstOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 0.0 + 1.0

        solver_sing = RiemannianODESolver(Euclidean(), SingularLinear())
        solver_const = RiemannianODESolver(Euclidean(), ConstOne())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        for dev in devices:
            with self.subTest(case="singular_duplicate_grad", device=dev):
                x0 = torch.ones(
                    (1, 1), device=dev, dtype=torch.float32, requires_grad=True
                )
                g0 = torch.tensor(
                    [0.0, 1.0, 1.0], device=dev, dtype=torch.float32, requires_grad=True
                )

                def f_sing(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    return solver_sing.sample(
                        x, None, time_grid=g, enable_grad=True
                    ).sum()

                # Eager
                y_e = f_sing(x0, g0)
                gx_e, gg_e = torch.autograd.grad(y_e, (x0, g0))
                torch.testing.assert_close(
                    y_e, torch.tensor(2.0, device=dev), rtol=0.0, atol=1e-6
                )
                torch.testing.assert_close(
                    gx_e, torch.tensor([[2.0]], device=dev), rtol=0.0, atol=1e-6
                )
                torch.testing.assert_close(
                    gg_e, torch.tensor([0.0, 0.0, 1.0], device=dev), rtol=0.0, atol=1e-6
                )

                # torch.func.grad
                gx_f, gg_f = torch.func.grad(f_sing, argnums=(0, 1))(
                    x0.detach(), g0.detach()
                )
                torch.testing.assert_close(gx_f, gx_e, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gg_f, gg_e, rtol=0.0, atol=1e-6)

                # torch.compile fullgraph
                try:
                    torch._dynamo.reset()
                    f_c = torch.compile(f_sing, backend="aot_eager", fullgraph=True)
                    xc = torch.ones(
                        (1, 1), device=dev, dtype=torch.float32, requires_grad=True
                    )
                    gc = torch.tensor(
                        [0.0, 1.0, 1.0],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    yc = f_c(xc, gc)
                    gx_c, gg_c = torch.autograd.grad(yc, (xc, gc))
                    torch.testing.assert_close(yc, y_e, rtol=0.0, atol=1e-6)
                    torch.testing.assert_close(gx_c, gx_e, rtol=0.0, atol=1e-6)
                    torch.testing.assert_close(gg_c, gg_e, rtol=0.0, atol=1e-6)
                finally:
                    torch._dynamo.reset()

            with self.subTest(case="const_duplicate_grad_parity", device=dev):

                def f_const(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    return solver_const.sample(
                        x, None, time_grid=g, enable_grad=True
                    ).sum()

                x1 = torch.zeros(
                    (1, 1), device=dev, dtype=torch.float32, requires_grad=True
                )
                g1 = torch.tensor(
                    [0.0, 1.0, 1.0], device=dev, dtype=torch.float32, requires_grad=True
                )
                (gg_e,) = torch.autograd.grad(f_const(x1, g1), (g1,))
                gg_f = torch.func.grad(f_const, argnums=1)(x1.detach(), g1.detach())
                expected_g = torch.tensor(
                    [-1.0, 0.0, 1.0], device=dev, dtype=torch.float32
                )
                torch.testing.assert_close(gg_e, expected_g, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gg_f, expected_g, rtol=0.0, atol=1e-6)

            with self.subTest(case="sphere_projx_duplicate_vmap", device=dev):
                solver_sp = RiemannianODESolver(Sphere(), ConstOne())
                x_off = torch.tensor([[2.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
                out_e = solver_sp.sample(
                    x_off,
                    None,
                    projx=True,
                    time_grid=torch.tensor([0.4, 0.4], device=dev),
                )
                out_v = torch.vmap(
                    lambda g: solver_sp.sample(x_off, None, projx=True, time_grid=g)
                )(torch.tensor([[0.4, 0.4]], device=dev))[0]
                expected_p = torch.tensor(
                    [[1.0, 0.0, 0.0]], device=dev, dtype=torch.float32
                )
                torch.testing.assert_close(out_e, expected_p, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(out_v, expected_p, rtol=0.0, atol=1e-6)

    def test_vmap_all_equal_singular_interior_singular_and_duplicate_start_projx(
        self,
    ) -> None:
        class SingularAtOne(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x / (1.0 - t)

        class SingularAtHalf(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x / (0.5 - t)

        class ConstY(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.tensor([[0.0, 1.0, 0.0]], device=x.device, dtype=x.dtype)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(case="all_equal_singular_at_one", device=dev):
                s1 = RiemannianODESolver(Euclidean(), SingularAtOne())
                g11 = torch.tensor([1.0, 1.0], device=dev, dtype=torch.float32)
                x1 = torch.ones((1, 1), device=dev, dtype=torch.float32)
                gx = torch.func.grad(
                    lambda x: s1.sample(x, None, time_grid=g11, enable_grad=True).sum()
                )(x1)
                torch.testing.assert_close(gx, torch.ones_like(x1), rtol=0.0, atol=1e-6)

            with self.subTest(case="interior_singular_at_half_untouched", device=dev):
                sh = RiemannianODESolver(Euclidean(), SingularAtHalf())
                g011 = torch.tensor([0.0, 1.0, 1.0], device=dev, dtype=torch.float32)
                x1 = torch.ones((1, 1), device=dev, dtype=torch.float32)
                gx = torch.func.grad(
                    lambda x: sh.sample(x, None, time_grid=g011, enable_grad=True).sum()
                )(x1)
                torch.testing.assert_close(
                    gx, torch.full_like(x1, 3.0), rtol=0.0, atol=1e-6
                )

            with self.subTest(
                case="duplicate_start_sphere_projx_matches_eager", device=dev
            ):
                sp = RiemannianODESolver(Sphere(), ConstY())
                x_off = torch.tensor([[2.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
                g001 = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
                out_e = sp.sample(x_off, None, projx=True, time_grid=g001)
                out_v = torch.vmap(
                    lambda g: sp.sample(x_off, None, projx=True, time_grid=g)
                )(g001.unsqueeze(0))[0]
                torch.testing.assert_close(out_v, out_e, rtol=0.0, atol=1e-6)

    def test_state_time_coupled_singularity_paired_with_x_init_on_zero_width_step(
        self,
    ) -> None:
        class CoupledSingular(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return 1.0 / (1.0 - x + t)

        solver = RiemannianODESolver(Euclidean(), CoupledSingular())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):

                def f(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    return solver.sample(x, None, time_grid=g, enable_grad=True).sum()

                x0 = torch.zeros(
                    (1, 1), device=dev, dtype=torch.float32, requires_grad=True
                )
                g0 = torch.tensor(
                    [0.0, 1.0, 1.0], device=dev, dtype=torch.float32, requires_grad=True
                )
                y_e = f(x0, g0)
                gx_e, gg_e = torch.autograd.grad(y_e, (x0, g0))
                exp_gx = torch.tensor([[2.0]], device=dev, dtype=torch.float32)
                exp_gg = torch.tensor([-2.0, 0.0, 1.0], device=dev, dtype=torch.float32)
                torch.testing.assert_close(gx_e, exp_gx, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gg_e, exp_gg, rtol=0.0, atol=1e-6)

                gx_f, gg_f = torch.func.grad(f, argnums=(0, 1))(
                    x0.detach(), g0.detach()
                )
                torch.testing.assert_close(gx_f, exp_gx, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(gg_f, exp_gg, rtol=0.0, atol=1e-6)

                try:
                    torch._dynamo.reset()
                    f_c = torch.compile(f, backend="aot_eager", fullgraph=True)
                    xc = torch.zeros(
                        (1, 1), device=dev, dtype=torch.float32, requires_grad=True
                    )
                    gc = torch.tensor(
                        [0.0, 1.0, 1.0],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    yc = f_c(xc, gc)
                    gx_c, gg_c = torch.autograd.grad(yc, (xc, gc))
                    torch.testing.assert_close(gx_c, exp_gx, rtol=0.0, atol=1e-6)
                    torch.testing.assert_close(gg_c, exp_gg, rtol=0.0, atol=1e-6)
                finally:
                    torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
