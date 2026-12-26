# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import io
import unittest
from unittest import mock

import flow_matching.solver.riemannian_ode_solver as ros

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


class _StateTimeField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.sin(x) * (1.0 + t) + t**2


class TestRiemannianDuplicateTimeGrid(unittest.TestCase):
    """Regression tests for duplicate grids, interp 0/0, fixed-step rounding, and grid shapes."""

    def test_duplicate_time_grid_intermediates_avoid_zero_over_zero_nan(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for manifold_name, manifold, x0_vals in (
                ("Euclidean", Euclidean(), [[0.3, -0.7, 0.5]]),
                ("Sphere", Sphere(), [[1.0, 0.0, 0.0]]),
            ):
                for grid_vals in (
                    [0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.5, 0.5, 1.0],
                    [0.0, 1.0, 1.0],
                ):
                    with self.subTest(
                        device=dev, manifold=manifold_name, grid=grid_vals
                    ):
                        solver = RiemannianODESolver(manifold, _StateTimeField())
                        x0 = torch.tensor(
                            x0_vals, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        t = torch.tensor(
                            grid_vals,
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        out = solver.sample(
                            x_init=x0,
                            step_size=None,
                            method="midpoint",
                            time_grid=t,
                            return_intermediates=True,
                            enable_grad=True,
                        )
                        self.assertEqual(out.shape, (len(grid_vals), 1, 3))
                        self.assertTrue(torch.isfinite(out).all())
                        gx, gt = torch.autograd.grad(out.sum(), (x0, t))
                        self.assertTrue(torch.isfinite(gx).all())
                        self.assertTrue(torch.isfinite(gt).all())

    def test_duplicate_time_grid_gradients_match_one_sided_finite_differences(
        self,
    ) -> None:
        # State- and time-dependent field where both left and right duplicate partials are nonzero.
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        eps = 1e-6
        for dev in devices:
            for method in ("euler", "midpoint", "rk4"):
                for manifold_name, manifold, x0_vals in (
                    ("Euclidean", Euclidean(), [[0.3, -0.7, 0.5]]),
                    ("Sphere", Sphere(), [[0.6, 0.8, 0.0]]),
                ):
                    solver = RiemannianODESolver(manifold, _StateTimeField())
                    x0 = torch.tensor(x0_vals, device=dev, dtype=torch.float64)

                    def eval_final(grid_list):
                        t = torch.tensor(
                            grid_list,
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        y = solver.sample(
                            x_init=x0,
                            step_size=None,
                            method=method,
                            time_grid=t,
                            return_intermediates=False,
                            enable_grad=True,
                        )
                        (gt,) = torch.autograd.grad(y.sum(), (t,))
                        return y.sum().item(), gt

                    for grid_vals, idx_right, idx_left in (
                        ([0.0, 0.7, 1.0, 1.0], 3, 2),
                        ([0.0, 0.5, 0.5, 1.0], 2, 1),
                        ([0.5, 0.5], 1, 0),
                    ):
                        with self.subTest(
                            device=dev,
                            method=method,
                            manifold=manifold_name,
                            grid=grid_vals,
                        ):
                            y0, g = eval_final(grid_vals)
                            bumped_r = list(grid_vals)
                            bumped_r[idx_right] += eps
                            yr, _ = eval_final(bumped_r)
                            fd_r = (yr - y0) / eps

                            bumped_l = list(grid_vals)
                            bumped_l[idx_left] -= eps
                            yl, _ = eval_final(bumped_l)
                            fd_l = (y0 - yl) / eps

                            self.assertAlmostEqual(g[idx_right].item(), fd_r, places=4)
                            self.assertAlmostEqual(g[idx_left].item(), fd_l, places=4)

                            # return_intermediates=True[-1] must match final-only grad identically.
                            t_inter = torch.tensor(
                                grid_vals,
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            y_inter = solver.sample(
                                x_init=x0,
                                step_size=None,
                                method=method,
                                time_grid=t_inter,
                                return_intermediates=True,
                                enable_grad=True,
                            )
                            (g_inter,) = torch.autograd.grad(
                                y_inter[-1].sum(), (t_inter,)
                            )
                            torch.testing.assert_close(g_inter, g, rtol=0.0, atol=1e-12)

    def test_singleton_time_grid_respects_projx_and_detaches_when_enable_grad_false(
        self,
    ) -> None:
        solver_euc = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
        x_req = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        for ret_inter in (False, True):
            with self.subTest(return_intermediates=ret_inter):
                out = solver_euc.sample(
                    x_init=x_req,
                    step_size=None,
                    time_grid=torch.tensor([0.5], dtype=torch.float64),
                    return_intermediates=ret_inter,
                    enable_grad=False,
                )
                self.assertFalse(out.requires_grad)
                self.assertNotEqual(out.data_ptr(), x_req.data_ptr())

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
                            time_grid=torch.tensor([0.5], dtype=torch.float64),
                            return_intermediates=ret_inter,
                        )
                        target = expected_proj if projx else x_off
                        if ret_inter:
                            target = target.unsqueeze(0)
                        torch.testing.assert_close(out, target, rtol=0.0, atol=1e-12)

    def test_fixed_step_rounding_avoids_zero_or_negative_terminal_step(self) -> None:
        # float32: ceil((1.0 - 0.7) / 0.1) == 4 creates a duplicate terminal 1.0 on main.
        m32 = _CountingConstVelocity()
        solver32 = RiemannianODESolver(Euclidean(), m32)
        x0 = torch.zeros(2, 3, dtype=torch.float32)
        out32 = solver32.sample(
            x_init=x0,
            step_size=0.1,
            method="euler",
            time_grid=torch.tensor([0.7, 1.0], dtype=torch.float32),
            return_intermediates=True,
        )
        self.assertEqual(m32.calls, 3)
        torch.testing.assert_close(
            out32[1], torch.full_like(x0, 0.3), rtol=0.0, atol=1e-6
        )
        m32_f = _CountingConstVelocity()
        RiemannianODESolver(Euclidean(), m32_f).sample(
            x_init=x0,
            step_size=0.1,
            method="euler",
            time_grid=torch.tensor([0.7, 1.0], dtype=torch.float32),
            return_intermediates=False,
        )
        self.assertEqual(m32_f.calls, 3)

        # float64: (0.9 - 0.3) / 0.1 = 6.000000000000001 creates a negative dt step on main.
        m64 = _CountingConstVelocity()
        solver64 = RiemannianODESolver(Euclidean(), m64)
        x0_64 = torch.zeros(2, 3, dtype=torch.float64)
        out64 = solver64.sample(
            x_init=x0_64,
            step_size=0.1,
            method="euler",
            time_grid=torch.tensor([0.3, 0.9], dtype=torch.float64),
            return_intermediates=True,
        )
        self.assertEqual(m64.calls, 6)
        torch.testing.assert_close(
            out64[1], torch.full_like(x0_64, 0.6), rtol=0.0, atol=1e-12
        )
        m64_f = _CountingConstVelocity()
        RiemannianODESolver(Euclidean(), m64_f).sample(
            x_init=x0_64,
            step_size=0.1,
            method="euler",
            time_grid=torch.tensor([0.3, 0.9], dtype=torch.float64),
            return_intermediates=False,
        )
        self.assertEqual(m64_f.calls, 6)

    def test_column_time_grid_validation_vmap_compile_and_cuda_graph_capture(
        self,
    ) -> None:
        solver = RiemannianODESolver(Euclidean(), _StateTimeField())
        # Unsorted column grid (N, 1) sorts cleanly and matches exact closed form (main crashes).
        solver_ones = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
        t_col = torch.tensor(
            [[1.0], [0.0], [0.5]], dtype=torch.float64, requires_grad=True
        )
        x0 = torch.zeros((2, 3), dtype=torch.float64)
        y_col = solver_ones.sample(
            x_init=x0,
            step_size=None,
            method="euler",
            time_grid=t_col,
            return_intermediates=True,
            enable_grad=True,
        )
        self.assertEqual(y_col.shape, (3, 2, 3))
        torch.testing.assert_close(
            y_col[:, 0, 0],
            torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )
        (g_col,) = torch.autograd.grad(y_col[-1].sum(), (t_col,))
        self.assertEqual(g_col.shape, (3, 1))
        self.assertTrue(torch.isfinite(g_col).all())

        # Non-positive step_size must raise ValueError in both return modes.
        for bad_step in (-0.1, 0.0, float("nan")):
            for ret_inter in (False, True):
                with self.assertRaises(ValueError):
                    solver_ones.sample(
                        x0,
                        step_size=bad_step,
                        time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                        return_intermediates=ret_inter,
                    )

        # Reject 0-D and genuinely multivalued grids.
        with self.assertRaises(ValueError):
            solver.sample(x0, None, time_grid=torch.tensor(0.5))
        with self.assertRaises(ValueError):
            solver.sample(x0, None, time_grid=torch.tensor([[0.0, 0.25], [0.5, 1.0]]))

        # torch.vmap over time_grid works in both return_intermediates modes.
        grids_vmap = torch.tensor(
            [[0.0, 0.5, 1.0], [0.25, 0.5, 1.0]], dtype=torch.float32
        )
        x0_vmap = torch.zeros((1, 2), dtype=torch.float32)
        out_v = torch.vmap(
            lambda g: solver.sample(x0_vmap, None, method="midpoint", time_grid=g)
        )(grids_vmap)
        out_vi = torch.vmap(
            lambda g: solver.sample(
                x0_vmap, None, method="midpoint", time_grid=g, return_intermediates=True
            )
        )(grids_vmap)
        self.assertEqual(out_vi.shape, (2, 3, 1, 2))
        torch.testing.assert_close(out_vi[:, -1], out_v, rtol=0.0, atol=1e-6)

        # Full-graph compile without .keys() set check (PyTorch 2.1 compatibility).
        try:
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda g: solver.sample(
                    torch.zeros((1, 2), dtype=torch.float32),
                    None,
                    method="midpoint",
                    time_grid=g,
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            out_c = compiled(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32))
            self.assertTrue(torch.isfinite(out_c).all())
        finally:
            torch._dynamo.reset()

        # CUDA graph capture must succeed with zero device-to-host syncs.
        if torch.cuda.is_available():
            x_gpu = torch.zeros((4, 3), device="cuda", dtype=torch.float32)
            grid_gpu = torch.linspace(0.0, 1.0, 9, device="cuda", dtype=torch.float32)
            ref = solver.sample(x_gpu, None, method="midpoint", time_grid=grid_gpu)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                solver.sample(x_gpu, None, method="midpoint", time_grid=grid_gpu)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out_g = solver.sample(
                    x_gpu, None, method="midpoint", time_grid=grid_gpu
                )
            graph.replay()
            torch.testing.assert_close(out_g, ref, rtol=0.0, atol=0.0)

    def test_explicit_grid_intermediates_preserve_manifold_and_dtype_semantics(
        self,
    ) -> None:
        class ZeroField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.zeros_like(x)

        class ConstThree(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.full_like(x, 3.0)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(case="sphere_initial_proj", device=dev):
                s_sp = RiemannianODESolver(Sphere(), ZeroField())
                out = s_sp.sample(
                    torch.tensor([[0.6, 0.8, 0.0]], device=dev),
                    step_size=None,
                    projx=True,
                    time_grid=torch.tensor([0.0, 0.0, 1.0], device=dev),
                    return_intermediates=True,
                )
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(
                    out[0],
                    torch.tensor([[0.6, 0.8, 0.0]], device=dev),
                    rtol=0.0,
                    atol=1e-6,
                )

            with self.subTest(case="flat_torus_wrap_projx_false", device=dev):
                s_ft = RiemannianODESolver(FlatTorus(), ConstThree())
                out = s_ft.sample(
                    torch.tensor([[5.0, 5.5]], device=dev),
                    step_size=None,
                    projx=False,
                    time_grid=torch.tensor([0.0, 0.0, 1.0], device=dev),
                    return_intermediates=True,
                )
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((out >= 0.0).all() and (out < 2.0 * torch.pi).all())
                expected_end = torch.remainder(
                    torch.tensor([[8.0, 8.5]], device=dev), 2.0 * torch.pi
                )
                torch.testing.assert_close(out[-1], expected_end, rtol=0.0, atol=1e-5)

            with self.subTest(case="mixed_and_int_dtype_promotion", device=dev):
                s_euc = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
                for x_dt, g_dt, exp_dt in (
                    (torch.float32, torch.float64, torch.float64),
                    (torch.float16, torch.float32, torch.float32),
                    (torch.int64, torch.int64, torch.get_default_dtype()),
                ):
                    out = s_euc.sample(
                        torch.tensor([[1, 2]], device=dev, dtype=x_dt),
                        step_size=None,
                        time_grid=torch.tensor([0, 1], device=dev, dtype=g_dt),
                        return_intermediates=True,
                    )
                    self.assertEqual(out.dtype, exp_dt)

    def test_nontrainable_repeated_terminal_time_avoids_singular_endpoint_call(
        self,
    ) -> None:
        class CondOTTargetField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.calls = 0

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                self.calls += 1
                return (1.0 - x) / (1.0 - t)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                field = CondOTTargetField()
                solver = RiemannianODESolver(Euclidean(), field)
                x0 = torch.zeros((1, 1), device=dev, requires_grad=True)
                y = solver.sample(
                    x0,
                    None,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0, 1.0], device=dev),
                    return_intermediates=True,
                    enable_grad=True,
                )
                self.assertEqual(field.calls, 1)
                torch.testing.assert_close(
                    y.flatten(),
                    torch.tensor([0.0, 1.0, 1.0], device=dev),
                    rtol=0.0,
                    atol=1e-6,
                )
                (gx,) = torch.autograd.grad(y.sum(), (x0,))
                torch.testing.assert_close(
                    gx, torch.ones((1, 1), device=dev), rtol=0.0, atol=1e-6
                )

    @unittest.skipUnless(ros.TQDM_AVAILABLE, "Requires optional tqdm dependency")
    def test_verbose_tqdm_bar_reaches_total_with_return_intermediates(self) -> None:
        # verbose=True tqdm bar must reach 100% (10/10, 2/2, 2/2) with return_intermediates=True.
        solver_v = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
        bars = []
        real_tqdm = ros.tqdm

        def _track_bar(it):
            bar = real_tqdm(it, file=io.StringIO(), disable=False)
            bars.append(bar)
            return bar

        with mock.patch.object(ros, "tqdm", _track_bar):
            for step, grid, expected_total in (
                (0.1, [0.0, 1.0], 10),
                (None, [0.0, 0.5, 1.0], 2),
                (None, [0.0, 1.0, 1.0], 2),
            ):
                solver_v.sample(
                    torch.zeros(1, 2),
                    step,
                    time_grid=torch.tensor(grid),
                    return_intermediates=True,
                    verbose=True,
                )
                self.assertEqual(bars[-1].n, expected_total)
                self.assertEqual(bars[-1].total, expected_total)

    def test_native_forward_ad_dual_time_grid_matches_right_finite_difference(
        self,
    ) -> None:
        solver = RiemannianODESolver(Euclidean(), _StateTimeField())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x0 = torch.tensor([[0.3, -0.7, 0.5]], device=dev, dtype=torch.float64)
            g = torch.tensor([0.0, 0.7, 1.0, 1.0], device=dev, dtype=torch.float64)
            v = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=torch.float64)
            for enable_grad in (False, True):
                with self.subTest(device=dev, enable_grad=enable_grad):
                    with torch.autograd.forward_ad.dual_level():
                        dual_g = torch.autograd.forward_ad.make_dual(g, v)
                        y_final = solver.sample(
                            x0,
                            None,
                            method="euler",
                            time_grid=dual_g,
                            return_intermediates=False,
                            enable_grad=enable_grad,
                        )
                        y_inter = solver.sample(
                            x0,
                            None,
                            method="euler",
                            time_grid=dual_g,
                            return_intermediates=True,
                            enable_grad=enable_grad,
                        )
                        t_final = torch.autograd.forward_ad.unpack_dual(
                            y_final.sum()
                        ).tangent
                        t_inter = torch.autograd.forward_ad.unpack_dual(
                            y_inter[-1].sum()
                        ).tangent
                    assert t_final is not None and t_inter is not None
                    torch.testing.assert_close(t_inter, t_final, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(
                        t_inter,
                        torch.tensor(4.534749102, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-5,
                    )

    def test_fixed_shape_return_intermediates_handles_trailing_duplicate_under_capture_compile_and_vmap(
        self,
    ) -> None:
        class ScaledCondOTField(ModelWrapper):
            def __init__(self, device: str) -> None:
                super().__init__(torch.nn.Identity())
                self.scale = torch.nn.Parameter(
                    torch.tensor(1.0, device=device, dtype=torch.float32)
                )

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return self.scale * (1.0 - x) / (1.0 - t)

        class ScaledStateSingularField(ModelWrapper):
            def __init__(self, device: str) -> None:
                super().__init__(torch.nn.Identity())
                self.scale = torch.nn.Parameter(
                    torch.tensor(1.0, device=device, dtype=torch.float32)
                )

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return self.scale / (1.0 - x + t)

        ver_parts = torch.__version__.split("+", 1)[0].split(".")
        torch_ver = (
            (int(ver_parts[0]), int(ver_parts[1]))
            if len(ver_parts) >= 2 and ver_parts[0].isdigit() and ver_parts[1].isdigit()
            else (0, 0)
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                field_t = ScaledCondOTField(dev)
                field_x = ScaledStateSingularField(dev)
                solver = RiemannianODESolver(Euclidean(), field_t)
                solver_x = RiemannianODESolver(Euclidean(), field_x)
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
                g_dup = torch.tensor([0.0, 1.0, 1.0], device=dev, dtype=torch.float32)
                exp_dup = torch.tensor([0.0, 1.0, 1.0], device=dev, dtype=torch.float32)

                # vmap: forward and parameter gradients for both safe_t0 and safe_xt substitutions.
                for s_case, f_case in ((solver, field_t), (solver_x, field_x)):
                    out_v = torch.vmap(
                        lambda g: s_case.sample(
                            x0,
                            None,
                            time_grid=g,
                            return_intermediates=True,
                            enable_grad=True,
                        )
                    )(g_dup.unsqueeze(0))
                    torch.testing.assert_close(
                        out_v.flatten(), exp_dup, rtol=0.0, atol=1e-6
                    )
                    (gs_v,) = torch.autograd.grad(out_v.sum(), (f_case.scale,))
                    torch.testing.assert_close(
                        gs_v,
                        torch.tensor(2.0, device=dev, dtype=torch.float32),
                        rtol=0.0,
                        atol=1e-6,
                    )

                # Ordinary fullgraph compile on a smooth grid works on all PyTorch >= 2.1.
                solver_ones = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
                try:
                    torch._dynamo.reset()
                    f_smooth = torch.compile(
                        lambda x, g: solver_ones.sample(
                            x, None, time_grid=g, return_intermediates=True
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    out_sm = f_smooth(
                        x0,
                        torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32),
                    )
                    torch.testing.assert_close(
                        out_sm.flatten(),
                        torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32),
                        rtol=0.0,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

                # Compiled singular-field masking (forward, x-grad, and parameter grads for both
                # safe_t0 and safe_xt) requires PyTorch >= 2.5 where functorch depth is Dynamo-safe.
                if torch_ver >= (2, 5):
                    for s_case, f_case in ((solver, field_t), (solver_x, field_x)):
                        try:
                            torch._dynamo.reset()
                            f_c = torch.compile(
                                lambda x, g: s_case.sample(
                                    x,
                                    None,
                                    time_grid=g,
                                    return_intermediates=True,
                                    enable_grad=True,
                                ),
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            x_req = torch.zeros(
                                (1, 1),
                                device=dev,
                                dtype=torch.float32,
                                requires_grad=True,
                            )
                            out_c = f_c(x_req, g_dup)
                            torch.testing.assert_close(
                                out_c.flatten(), exp_dup, rtol=0.0, atol=1e-6
                            )
                            (gs_c,) = torch.autograd.grad(
                                out_c.sum(), (f_case.scale,), retain_graph=True
                            )
                            torch.testing.assert_close(
                                gs_c,
                                torch.tensor(2.0, device=dev, dtype=torch.float32),
                                rtol=0.0,
                                atol=1e-6,
                            )
                            if s_case is solver:
                                (gx_c,) = torch.autograd.grad(out_c.sum(), (x_req,))
                                torch.testing.assert_close(
                                    gx_c,
                                    torch.ones((1, 1), device=dev, dtype=torch.float32),
                                    rtol=0.0,
                                    atol=1e-6,
                                )
                        finally:
                            torch._dynamo.reset()

        # Re-bind solver for the CUDA-graph replay block below.
        solver = RiemannianODESolver(
            Euclidean(),
            ScaledCondOTField("cuda" if torch.cuda.is_available() else "cpu"),
        )

        # CUDA-graph capture and replay across [0, 1, 1] -> [0, 0.5, 1] -> [0, 1, 1] in one buffer.
        if torch.cuda.is_available():
            x_gpu = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
            g_buf = torch.tensor([0.0, 1.0, 1.0], device="cuda", dtype=torch.float32)
            ref_dup = solver.sample(
                x_gpu, None, time_grid=g_buf, return_intermediates=True
            )
            torch.testing.assert_close(
                ref_dup.flatten(),
                torch.tensor([0.0, 1.0, 1.0], device="cuda"),
                rtol=0.0,
                atol=1e-6,
            )
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                solver.sample(x_gpu, None, time_grid=g_buf, return_intermediates=True)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out_buf = solver.sample(
                    x_gpu, None, time_grid=g_buf, return_intermediates=True
                )

            # Replay [0, 1, 1]
            graph.replay()
            torch.testing.assert_close(
                out_buf.flatten(),
                torch.tensor([0.0, 1.0, 1.0], device="cuda"),
                rtol=0.0,
                atol=1e-6,
            )
            # Mutate g_buf in place to [0, 0.5, 1] and replay
            g_buf[1] = 0.5
            graph.replay()
            torch.testing.assert_close(
                out_buf.flatten(),
                torch.tensor([0.0, 0.5, 1.0], device="cuda"),
                rtol=0.0,
                atol=1e-6,
            )
            # Mutate g_buf back to [0, 1, 1] and replay
            g_buf[1] = 1.0
            graph.replay()
            torch.testing.assert_close(
                out_buf.flatten(),
                torch.tensor([0.0, 1.0, 1.0], device="cuda"),
                rtol=0.0,
                atol=1e-6,
            )

    def test_composable_vmap_and_ad_preserve_trainable_and_constant_grid_semantics(
        self,
    ) -> None:
        class CondOTTargetField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return (1.0 - x) / (1.0 - t)

        solver_ones = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
        solver_sing = RiemannianODESolver(Euclidean(), CondOTTargetField())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x0 = torch.zeros((1, 1), device=dev, dtype=torch.float64)
            grids = torch.tensor(
                [[0.0, 0.5, 0.5], [0.0, 0.25, 1.0]],
                device=dev,
                dtype=torch.float64,
                requires_grad=True,
            )
            expected = torch.tensor(
                [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
                device=dev,
                dtype=torch.float64,
            )
            for method in ("euler", "midpoint", "rk4"):
                with self.subTest(device=dev, method=method):

                    def f(q: torch.Tensor) -> torch.Tensor:
                        return solver_ones.sample(
                            x0,
                            None,
                            method=method,
                            time_grid=q,
                            return_intermediates=True,
                            enable_grad=True,
                        )[-1].sum()

                    def loss(qs: torch.Tensor) -> torch.Tensor:
                        return torch.vmap(f)(qs).sum()

                    # autograd.grad(vmap), func.grad(vmap), and jvp(vmap)
                    (g_auto,) = torch.autograd.grad(loss(grids), (grids,))
                    torch.testing.assert_close(g_auto, expected, rtol=0.0, atol=1e-12)
                    g_func = torch.func.grad(loss)(grids.detach())
                    torch.testing.assert_close(g_func, expected, rtol=0.0, atol=1e-12)
                    jvp_out = torch.func.jvp(
                        loss,
                        (grids.detach(),),
                        (
                            torch.tensor(
                                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                                device=dev,
                                dtype=torch.float64,
                            ),
                        ),
                    )
                    torch.testing.assert_close(
                        jvp_out[1],
                        torch.tensor(2.0, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )

            # Compiled autograd(vmap), func.grad(vmap), and jvp(vmap) preserve exact partials
            # on PyTorch >= 2.5 (PyTorch 2.1 disables Dynamo capture of torch.func.vmap).
            ver_parts = torch.__version__.split("+", 1)[0].split(".")
            torch_ver = (
                (int(ver_parts[0]), int(ver_parts[1]))
                if len(ver_parts) >= 2
                and ver_parts[0].isdigit()
                and ver_parts[1].isdigit()
                else (0, 0)
            )
            if torch_ver >= (2, 5):
                with self.subTest(device=dev, case="compiled_vmap_ad"):

                    def f_e(q: torch.Tensor) -> torch.Tensor:
                        return solver_ones.sample(
                            x0,
                            None,
                            method="euler",
                            time_grid=q,
                            return_intermediates=True,
                            enable_grad=True,
                        )[-1].sum()

                    def loss_e(qs: torch.Tensor) -> torch.Tensor:
                        return torch.vmap(f_e)(qs).sum()

                    try:
                        torch._dynamo.reset()
                        c_loss = torch.compile(
                            loss_e, backend="aot_eager", fullgraph=True
                        )
                        (gc_auto,) = torch.autograd.grad(c_loss(grids), (grids,))
                        torch.testing.assert_close(
                            gc_auto, expected, rtol=0.0, atol=1e-12
                        )

                        torch._dynamo.reset()
                        c_grad = torch.compile(
                            torch.func.grad(loss_e), backend="aot_eager", fullgraph=True
                        )
                        torch.testing.assert_close(
                            c_grad(grids.detach()), expected, rtol=0.0, atol=1e-12
                        )

                        torch._dynamo.reset()
                        c_jvp = torch.compile(
                            lambda q, v: torch.func.jvp(loss_e, (q,), (v,))[1],
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        v_last = torch.tensor(
                            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
                            device=dev,
                            dtype=torch.float64,
                        )
                        torch.testing.assert_close(
                            c_jvp(grids.detach(), v_last),
                            torch.tensor(1.0, device=dev, dtype=torch.float64),
                            rtol=0.0,
                            atol=1e-12,
                        )
                    finally:
                        torch._dynamo.reset()
            # func.grad over x alone with a closed-over constant [0, 1, 1] grid stays finite.
            with self.subTest(device=dev, case="func_grad_x_closed_over_grid"):
                g_const = torch.tensor([0.0, 1.0, 1.0], device=dev, dtype=torch.float64)
                gx = torch.func.grad(
                    lambda x_in: solver_sing.sample(
                        x_in,
                        None,
                        method="euler",
                        time_grid=g_const,
                        return_intermediates=True,
                        enable_grad=True,
                    ).sum()
                )(x0)
                torch.testing.assert_close(
                    gx, torch.ones_like(x0), rtol=0.0, atol=1e-12
                )

    def test_sphere_antipode_boundary_snapshots_match_final_state_on_duplicate_grid(
        self,
    ) -> None:
        class AntipodeField(ModelWrapper):
            def __init__(self, device: str, dtype: torch.dtype) -> None:
                super().__init__(torch.nn.Identity())
                self.k = torch.tensor(
                    [[0.0, 0.0], [0.0, 1.0], [-2.0, 2.0], [-9.0, -9.0]],
                    device=device,
                    dtype=dtype,
                )

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                weights = torch.relu(
                    1.0
                    - (3.0 * t - torch.arange(4, device=x.device, dtype=t.dtype)).abs()
                )
                return (weights @ self.k).expand_as(x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dtype in (torch.float32, torch.float64):
                solver = RiemannianODESolver(Sphere(), AntipodeField(dev, dtype))
                x0 = torch.tensor([[1.0, 0.0]], device=dev, dtype=dtype)
                expected_end = torch.tensor([[-1.0, 0.0]], device=dev, dtype=dtype)
                for req_grad in (False, True):
                    with self.subTest(device=dev, dtype=dtype, requires_grad=req_grad):
                        g = torch.tensor(
                            [0.0, 1.0, 1.0],
                            device=dev,
                            dtype=dtype,
                            requires_grad=req_grad,
                        )
                        y_final = solver.sample(
                            x0,
                            None,
                            method="rk4",
                            time_grid=g,
                            return_intermediates=False,
                            enable_grad=req_grad,
                        )
                        y_inter = solver.sample(
                            x0,
                            None,
                            method="rk4",
                            time_grid=g,
                            return_intermediates=True,
                            enable_grad=req_grad,
                        )
                        tol = 1e-5 if dtype == torch.float32 else 1e-12
                        torch.testing.assert_close(
                            y_final, expected_end, rtol=0.0, atol=tol
                        )
                        torch.testing.assert_close(y_inter[0], x0, rtol=0.0, atol=tol)
                        torch.testing.assert_close(
                            y_inter[1], expected_end, rtol=0.0, atol=tol
                        )
                        torch.testing.assert_close(
                            y_inter[2], expected_end, rtol=0.0, atol=tol
                        )
                        if req_grad:
                            (gf,) = torch.autograd.grad(
                                y_final.sum(), (g,), retain_graph=True
                            )
                            (gi,) = torch.autograd.grad(y_inter[-1].sum(), (g,))
                            torch.testing.assert_close(gi, gf, rtol=0.0, atol=tol)

            # Fixed-step boundary query preserves time_grid derivative (reverse & JVP).
            with self.subTest(device=dev, case="fixed_step_boundary_query_grad"):
                s_euc = RiemannianODESolver(Euclidean(), _CountingConstVelocity())
                x_e = torch.zeros(
                    (1, 1), device=dev, dtype=torch.float64, requires_grad=True
                )
                for q_val in (0.49, 0.5):
                    g_q = torch.tensor(
                        [0.0, q_val, 1.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    out_q = s_euc.sample(
                        x_e,
                        step_size=0.25,
                        time_grid=g_q,
                        return_intermediates=True,
                        enable_grad=True,
                    )
                    (gq,) = torch.autograd.grad(out_q[1].sum(), (g_q,))
                    torch.testing.assert_close(
                        gq,
                        torch.tensor([-1.0, 1.0, 0.0], device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    jvp_q = torch.func.jvp(
                        lambda g_in: s_euc.sample(
                            x_e.detach(),
                            step_size=0.25,
                            time_grid=g_in,
                            return_intermediates=True,
                            enable_grad=True,
                        )[1].sum(),
                        (g_q.detach(),),
                        (
                            torch.tensor(
                                [0.0, 1.0, 0.0], device=dev, dtype=torch.float64
                            ),
                        ),
                    )
                    torch.testing.assert_close(
                        jvp_q[1],
                        torch.tensor(1.0, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )

            # Initial snapshot casts to promoted snap_dtype BEFORE projx (FP16 FlatTorus & int64 Sphere).
            with self.subTest(device=dev, case="initial_snapshot_cast_before_projx"):

                class ZeroField(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return torch.zeros_like(x)

                s_ft = RiemannianODESolver(FlatTorus(), ZeroField())
                out_ft = s_ft.sample(
                    torch.tensor([[6.28125]], device=dev, dtype=torch.float16),
                    step_size=None,
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float32),
                    return_intermediates=True,
                )
                self.assertEqual(out_ft.dtype, torch.float32)
                torch.testing.assert_close(
                    out_ft[0],
                    torch.tensor([[6.28125]], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-5,
                )

                s_sp = RiemannianODESolver(Sphere(), ZeroField())
                out_sp = s_sp.sample(
                    torch.tensor([[1, 0]], device=dev, dtype=torch.int64),
                    step_size=None,
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float32),
                    return_intermediates=True,
                )
                self.assertEqual(out_sp.dtype, torch.float32)
                torch.testing.assert_close(
                    out_sp[0],
                    torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-6,
                )

                # vmap on int64 Sphere [[1, 0]] with proju=False, projx=True and float32 grid casts before projx.
                class FloatZeroField(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return torch.zeros_like(x, dtype=torch.float32)

                s_sp_f = RiemannianODESolver(Sphere(), FloatZeroField())
                out_sp_vmap = torch.vmap(
                    lambda q: s_sp_f.sample(
                        torch.tensor([[1, 0]], device=dev, dtype=torch.int64),
                        None,
                        projx=True,
                        proju=False,
                        time_grid=q,
                        return_intermediates=True,
                    )
                )(torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float32))[0]
                torch.testing.assert_close(
                    out_sp_vmap,
                    torch.tensor(
                        [[[1.0, 0.0]], [[1.0, 0.0]]], device=dev, dtype=torch.float32
                    ),
                    rtol=0.0,
                    atol=1e-6,
                )

                # FP16 FlatTorus [[6.28125]] on triple [0.4, 0.4, 0.4] FP32 grid preserves
                # 6.28125 in ALL snapshots (carried state + outputs) across eager, trainable eager, and vmap.
                x_ft16 = torch.tensor([[6.28125]], device=dev, dtype=torch.float16)
                g_ft_dup = torch.tensor(
                    [0.4, 0.4, 0.4], device=dev, dtype=torch.float32
                )
                exp_ft_dup = torch.tensor(
                    [6.28125, 6.28125, 6.28125], device=dev, dtype=torch.float32
                )
                out_ft_eager = s_ft.sample(
                    x_ft16,
                    None,
                    projx=True,
                    time_grid=g_ft_dup,
                    return_intermediates=True,
                )
                torch.testing.assert_close(
                    out_ft_eager.flatten(), exp_ft_dup, rtol=0.0, atol=1e-5
                )
                g_ft_req = g_ft_dup.clone().requires_grad_(True)
                out_ft_req = s_ft.sample(
                    x_ft16,
                    None,
                    projx=True,
                    time_grid=g_ft_req,
                    return_intermediates=True,
                    enable_grad=True,
                )
                torch.testing.assert_close(
                    out_ft_req.flatten(), exp_ft_dup, rtol=0.0, atol=1e-5
                )
                out_ft_vmap = torch.vmap(
                    lambda q: s_ft.sample(
                        x_ft16,
                        None,
                        projx=True,
                        time_grid=q,
                        return_intermediates=True,
                    )
                )(g_ft_dup.unsqueeze(0))[0]
                torch.testing.assert_close(
                    out_ft_vmap.flatten(), exp_ft_dup, rtol=0.0, atol=1e-5
                )

                # Final-only and return_intermediates=True must agree with the non-duplicate
                # grid on FP16 FlatTorus [0, 0, 1] with smooth periodic a * sin(x) across all methods.
                class PeriodicField(ModelWrapper):
                    def __init__(self, device_str: str) -> None:
                        super().__init__(torch.nn.Identity())
                        self.a = torch.nn.Parameter(
                            torch.tensor(8.0, device=device_str, dtype=torch.float16)
                        )

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return self.a * torch.sin(x)

                for method in ("euler", "midpoint", "rk4"):
                    f_per = PeriodicField(dev)
                    s_per = RiemannianODESolver(FlatTorus(), f_per)
                    x_ref = torch.tensor(
                        [[6.28125]],
                        device=dev,
                        dtype=torch.float16,
                        requires_grad=True,
                    )
                    y_nodup = s_per.sample(
                        x_ref,
                        None,
                        method=method,
                        time_grid=torch.tensor(
                            [0.0, 1.0], device=dev, dtype=torch.float32
                        ),
                        return_intermediates=False,
                        enable_grad=True,
                    ).flatten()[-1]
                    dx_ref, da_ref = torch.autograd.grad(y_nodup, (x_ref, f_per.a))
                    g_dup_per = torch.tensor(
                        [0.0, 0.0, 1.0], device=dev, dtype=torch.float32
                    )
                    for ret_inter in (False, True):
                        x_ref_m = torch.tensor(
                            [[6.28125]],
                            device=dev,
                            dtype=torch.float16,
                            requires_grad=True,
                        )
                        y_nodup_m = s_per.sample(
                            x_ref_m,
                            None,
                            method=method,
                            time_grid=torch.tensor(
                                [0.0, 1.0], device=dev, dtype=torch.float32
                            ),
                            return_intermediates=ret_inter,
                            enable_grad=True,
                        ).flatten()[-1]
                        x_in = torch.tensor(
                            [[6.28125]],
                            device=dev,
                            dtype=torch.float16,
                            requires_grad=True,
                        )
                        y_dup = s_per.sample(
                            x_in,
                            None,
                            method=method,
                            time_grid=g_dup_per,
                            return_intermediates=ret_inter,
                            enable_grad=True,
                        ).flatten()[-1]
                        dx_d, da_d = torch.autograd.grad(y_dup, (x_in, f_per.a))
                        torch.testing.assert_close(
                            y_dup.to(dtype=torch.float32),
                            y_nodup_m.to(dtype=torch.float32),
                            rtol=0.0,
                            atol=1e-5,
                        )
                        torch.testing.assert_close(
                            y_dup.to(dtype=torch.float16),
                            y_nodup,
                            rtol=0.0,
                            atol=0.0,
                        )
                        torch.testing.assert_close(dx_d, dx_ref, rtol=0.0, atol=1e-3)
                        torch.testing.assert_close(da_d, da_ref, rtol=0.0, atol=1e-4)

                # Strict CPU float32 grid with bf16 state must skip per-step zero-width correction.
                if dev == "cpu":
                    from torch.utils._python_dispatch import TorchDispatchMode

                    class _CountOps(TorchDispatchMode):
                        def __init__(self) -> None:
                            super().__init__()
                            self.n = 0

                        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                            self.n += 1
                            return func(*args, **(kwargs or {}))

                    g_strict = torch.linspace(0.0, 1.0, 51, dtype=torch.float32)
                    s_cnt = RiemannianODESolver(Sphere(), _StateTimeField())
                    x_cnt = Sphere().projx(torch.ones((8, 3), dtype=torch.float32))
                    with _CountOps() as c32:
                        s_cnt.sample(x_cnt, None, time_grid=g_strict)
                    with _CountOps() as cbf:
                        s_cnt.sample(x_cnt.to(torch.bfloat16), None, time_grid=g_strict)
                    # Allow ~3 per-step fp32<->bf16 casts (x, t, vt) over 50 steps
                    # while still catching per-step zero-width correction overhead.
                    self.assertLess(cbf.n, c32.n + 200)

                    # Mixed-dtype final-only sample traces cleanly under make_fx (fake, symbolic, real)
                    # with cross-grid replay, including when get_proxy_mode is absent (PyTorch 2.1).
                    import torch.fx.experimental.proxy_tensor as proxy_tensor_mod

                    class _EightSinField(ModelWrapper):
                        def __init__(self) -> None:
                            super().__init__(torch.nn.Identity())

                        def forward(
                            self, x: torch.Tensor, t: torch.Tensor, **extras
                        ) -> torch.Tensor:
                            return 8.0 * torch.sin(x)

                    s_fx = RiemannianODESolver(FlatTorus(), _EightSinField())
                    x_fx = torch.tensor([[6.28125]], dtype=torch.float16)
                    g_dup_fx = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
                    g_str_fx = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
                    for trace_g in (g_dup_fx, g_str_fx):
                        for tmode in ("fake", "symbolic", "real"):
                            gm = proxy_tensor_mod.make_fx(
                                lambda xi, gi: s_fx.sample(xi, None, time_grid=gi),
                                tracing_mode=tmode,
                            )(x_fx, trace_g)
                            torch.testing.assert_close(
                                gm(x_fx, g_dup_fx).item(),
                                6.265625,
                                rtol=0.0,
                                atol=1e-4,
                            )
                            torch.testing.assert_close(
                                gm(x_fx, g_str_fx).item(),
                                6.234375,
                                rtol=0.0,
                                atol=1e-4,
                            )

                # Mixed-dtype trainable Euclidean (FP16 x, FP32 grid) must not double dx/dg/param grad.
                class ScaledOneField(ModelWrapper):
                    def __init__(self, device_str: str) -> None:
                        super().__init__(torch.nn.Identity())
                        self.scale = torch.nn.Parameter(
                            torch.tensor(1.0, device=device_str, dtype=torch.float16)
                        )

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return self.scale * torch.ones_like(x)

                f_sc = ScaledOneField(dev)
                s_euc_sc = RiemannianODESolver(Euclidean(), f_sc)
                x_h = torch.tensor(
                    [[1.0]], device=dev, dtype=torch.float16, requires_grad=True
                )
                g_m = torch.tensor(
                    [0.0, 0.5, 0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                y_m = s_euc_sc.sample(
                    x_h,
                    None,
                    time_grid=g_m,
                    return_intermediates=True,
                    enable_grad=True,
                )
                dx_m, dg_m, ds_m = torch.autograd.grad(
                    y_m[-1].sum(), (x_h, g_m, f_sc.scale)
                )
                torch.testing.assert_close(
                    dx_m, torch.ones_like(x_h), rtol=0.0, atol=1e-3
                )
                torch.testing.assert_close(
                    dg_m,
                    torch.tensor([-1.0, 0.0, 1.0], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-3,
                )
                torch.testing.assert_close(
                    ds_m,
                    torch.tensor(0.5, device=dev, dtype=torch.float16),
                    rtol=0.0,
                    atol=1e-3,
                )
                jvp_x = torch.func.jvp(
                    lambda x_in: s_euc_sc.sample(
                        x_in,
                        None,
                        time_grid=g_m.detach(),
                        return_intermediates=True,
                        enable_grad=True,
                    )[-1].sum(),
                    (x_h.detach(),),
                    (torch.ones_like(x_h),),
                )
                torch.testing.assert_close(
                    jvp_x[1],
                    torch.tensor(1.0, device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-3,
                )

                # Off-manifold Sphere zero-width step under vmap matches eager projx=True.
                x_off = torch.tensor([[2.0, 0.0, 0.0]], device=dev, dtype=torch.float32)
                g_off = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
                eager_off = s_sp.sample(
                    x_off, None, projx=True, time_grid=g_off, return_intermediates=True
                )
                vmap_off = torch.vmap(
                    lambda q: s_sp.sample(
                        x_off, None, projx=True, time_grid=q, return_intermediates=True
                    )
                )(g_off.unsqueeze(0))[0]
                torch.testing.assert_close(vmap_off, eager_off, rtol=0.0, atol=1e-6)

                # Empty 1-D time_grid and eager NaN time_grid raise ValueError.
                with self.assertRaises(ValueError):
                    s_sp.sample(
                        x_off,
                        None,
                        time_grid=torch.empty(0, device=dev, dtype=torch.float32),
                    )
                for bad_grid in ([0.0, float("nan"), 1.0], [float("nan")]):
                    with self.assertRaises(ValueError):
                        s_sp.sample(
                            x_off,
                            None,
                            time_grid=torch.tensor(
                                bad_grid, device=dev, dtype=torch.float32
                            ),
                            return_intermediates=True,
                        )
                # Eager NaN raises ValueError regardless of requires_grad or step_size.
                with self.assertRaises(ValueError):
                    s_sp.sample(
                        x_off,
                        None,
                        time_grid=torch.tensor(
                            [0.0, float("nan"), 1.0],
                            device=dev,
                            dtype=torch.float32,
                            requires_grad=True,
                        ),
                        return_intermediates=True,
                        enable_grad=True,
                    )
                with self.assertRaises(ValueError):
                    s_sp.sample(
                        x_off,
                        0.25,
                        time_grid=torch.tensor(
                            [0.0, float("nan"), 1.0], device=dev, dtype=torch.float32
                        ),
                        return_intermediates=True,
                    )


if __name__ == "__main__":
    unittest.main()
