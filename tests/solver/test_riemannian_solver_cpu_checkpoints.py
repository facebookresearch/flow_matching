# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Any
from unittest.mock import patch

import flow_matching.solver.riemannian_ode_solver as riemannian_mod
import torch
from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, FlatTorus, ProductManifold, Sphere
from torch import Tensor


class _RotationModel(ModelWrapper):
    def __init__(self, omega: float = 1.0) -> None:
        super().__init__(torch.nn.Identity())
        self.omega = torch.nn.Parameter(torch.tensor(omega, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return self.omega * torch.stack(
            [-x[..., 1], x[..., 0], torch.zeros_like(x[..., 2])], dim=-1
        )


class TestRiemannianSolverCPUCheckpoints(unittest.TestCase):
    def test_boundary_queries_bypass_interp_and_match_closed_form_orbit(self) -> None:
        omega = 1.2
        model = _RotationModel(omega=omega)
        solver = RiemannianODESolver(manifold=Sphere(), velocity_model=model)
        x_init = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        # 1. Exact step-aligned query grid (0.0, 0.25, 0.5, 0.75, 1.0) with step_size=0.05
        # must invoke interp 0 times and match the exact great-circle orbit.
        aligned_grid = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
        with patch.object(
            riemannian_mod, "interp", wraps=riemannian_mod.interp
        ) as interp_spy:
            traj = solver.sample(
                x_init=x_init,
                step_size=0.05,
                method="rk4",
                time_grid=aligned_grid,
                return_intermediates=True,
            )
        self.assertEqual(interp_spy.call_count, 0)
        self.assertEqual(traj.shape, (5, 1, 3))
        for idx, t_val in enumerate(aligned_grid.tolist()):
            expected = torch.tensor(
                [[math.cos(omega * t_val), math.sin(omega * t_val), 0.0]],
                dtype=torch.float64,
            )
            torch.testing.assert_close(traj[idx], expected, rtol=1e-6, atol=1e-6)

        # 2. Mixed boundary + interior query grid calls interp ONLY for strictly
        # interior query times (0.125 and 0.625 -> exactly 2 interp calls).
        mixed_grid = torch.tensor([0.0, 0.125, 0.25, 0.625, 1.0], dtype=torch.float64)
        with patch.object(
            riemannian_mod, "interp", wraps=riemannian_mod.interp
        ) as interp_spy:
            traj_mixed = solver.sample(
                x_init=x_init,
                step_size=0.25,
                method="rk4",
                time_grid=mixed_grid,
                return_intermediates=True,
            )
        self.assertEqual(interp_spy.call_count, 2)
        self.assertEqual(traj_mixed.shape, (5, 1, 3))
        for idx, t_val in enumerate(mixed_grid.tolist()):
            expected = torch.tensor(
                [[math.cos(omega * t_val), math.sin(omega * t_val), 0.0]],
                dtype=torch.float64,
            )
            torch.testing.assert_close(traj_mixed[idx], expected, rtol=1e-3, atol=1e-3)

        # 3. step_size=None uses time_grid directly -> all queries land on boundaries -> 0 interp calls.
        with patch.object(
            riemannian_mod, "interp", wraps=riemannian_mod.interp
        ) as interp_spy:
            traj_explicit = solver.sample(
                x_init=x_init,
                step_size=None,  # type: ignore[arg-type]
                method="rk4",
                time_grid=aligned_grid,
                return_intermediates=True,
            )
        self.assertEqual(interp_spy.call_count, 0)
        self.assertEqual(traj_explicit.shape, (5, 1, 3))

    def test_enable_grad_and_trainable_time_grid_and_off_manifold_init(self) -> None:
        # 1. enable_grad=True with trainable x_init and model parameter.
        model = _RotationModel(omega=0.8)
        solver = RiemannianODESolver(manifold=Sphere(), velocity_model=model)
        x_init = torch.tensor(
            [[1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
        )
        grid = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        traj = solver.sample(
            x_init=x_init,
            step_size=0.25,
            method="midpoint",
            time_grid=grid,
            return_intermediates=True,
            enable_grad=True,
        )
        g_x, g_omega = torch.autograd.grad(traj.square().sum(), (x_init, model.omega))
        self.assertTrue(torch.isfinite(g_x).all())
        self.assertTrue(torch.isfinite(g_omega).all())

        # 2. Trainable time_grid with enable_grad=True must retain time_grid gradients.
        class _ConstField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                return torch.ones_like(x)

        euc_solver = RiemannianODESolver(
            manifold=Euclidean(), velocity_model=_ConstField()
        )
        t_req = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, requires_grad=True)
        euc_traj = euc_solver.sample(
            x_init=torch.zeros((2, 3), dtype=torch.float64),
            step_size=0.25,
            method="euler",
            time_grid=t_req,
            return_intermediates=True,
            enable_grad=True,
        )
        (g_t,) = torch.autograd.grad(euc_traj[1].sum(), t_req)
        torch.testing.assert_close(
            g_t,
            torch.tensor([-6.0, 6.0, 0.0], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        # 3. Off-manifold x_init with projx=True projects initial snapshot at t=0.
        torus_solver = RiemannianODESolver(
            manifold=FlatTorus(), velocity_model=_ConstField()
        )
        off_x = torch.tensor([[7.0, -1.0]], dtype=torch.float64)
        torus_traj = torus_solver.sample(
            x_init=off_x,
            step_size=0.5,
            projx=True,
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            return_intermediates=True,
        )
        torch.testing.assert_close(
            torus_traj[0], FlatTorus().projx(off_x), rtol=0.0, atol=1e-12
        )

        # 3b. Promote step-0 checkpoint dtype BEFORE projx so fp16 FlatTorus near
        # 2*pi (6.28125) does not wrap to 0 and int64 Sphere [1, 0] does not crash.
        fp16_seam = torch.tensor([[6.28125]], dtype=torch.float16)
        seam_traj = torus_solver.sample(
            x_init=fp16_seam,
            step_size=None,
            return_intermediates=True,
        )
        self.assertEqual(seam_traj.dtype, torch.float32)
        torch.testing.assert_close(
            seam_traj[0],
            torch.tensor([[6.28125]], dtype=torch.float32),
            rtol=0.0,
            atol=1e-6,
        )

        # Wider velocity output dtype (e.g. fp32 field with fp16/bf16 x_init
        # and fp16/bf16 time_grid) must also promote step-0 projx to xt_next.dtype.
        class _WiderFp32ZeroField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                return x.float() * 0.0

        wider_solver = RiemannianODESolver(
            manifold=FlatTorus(), velocity_model=_WiderFp32ZeroField()
        )
        for low_dtype in (torch.float16, torch.bfloat16):
            for method in ("euler", "midpoint", "rk4"):
                with self.subTest(wider_field_dtype=low_dtype, method=method):
                    x_low = torch.tensor([[6.28125]], dtype=low_dtype)
                    g_low = torch.tensor([0.0, 1.0], dtype=low_dtype)
                    w_traj = wider_solver.sample(
                        x_init=x_low,
                        step_size=None,
                        method=method,
                        time_grid=g_low,
                        return_intermediates=True,
                    )
                    self.assertEqual(w_traj.dtype, torch.float32)
                    exp_val = float(x_low.float().item())
                    torch.testing.assert_close(
                        w_traj,
                        torch.tensor([[[exp_val]], [[exp_val]]], dtype=torch.float32),
                        rtol=0.0,
                        atol=1e-6,
                    )

        int_sphere_solver = RiemannianODESolver(
            manifold=Sphere(), velocity_model=_ConstField()
        )
        int_sphere_traj = int_sphere_solver.sample(
            x_init=torch.tensor([[1, 0]], dtype=torch.int64),
            step_size=None,
            return_intermediates=True,
        )
        self.assertEqual(int_sphere_traj.dtype, torch.float32)
        torch.testing.assert_close(
            int_sphere_traj[0],
            torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            rtol=0.0,
            atol=1e-6,
        )

        # 3c. Non-1-D non-singleton time_grid must fail loudly with ValueError.
        for bad_grid in (torch.tensor(0.5), torch.tensor([[0.0, 0.5], [0.5, 1.0]])):
            with self.subTest(bad_grid_shape=tuple(bad_grid.shape)):
                with self.assertRaises(ValueError):
                    torus_solver.sample(
                        x_init=torch.zeros(2, 1),
                        step_size=None,
                        time_grid=bad_grid,
                        return_intermediates=True,
                    )

        # 4. projx=False on FlatTorus mixed grid must stay wrapped continuously
        # (no 2*pi sawtooth jumps at boundary vs interior points).
        class _Const3(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                return torch.full_like(x, 3.0)

        torus_noproj = RiemannianODESolver(
            manifold=FlatTorus(), velocity_model=_Const3()
        )
        noproj_traj = torus_noproj.sample(
            x_init=torch.tensor([[5.0, 5.5]], dtype=torch.float64),
            step_size=0.5,
            projx=False,
            time_grid=torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64),
            return_intermediates=True,
        )
        # Every returned state must lie in [0, 2*pi) matching interp/expmap.
        self.assertTrue(((noproj_traj >= 0.0) & (noproj_traj < 2.0 * math.pi)).all())

        # 5. Mixed x_init / time_grid dtypes must produce identical promoted dtype
        # on both aligned and mixed grids, plus handle unsorted & duplicate grids
        # and ProductManifold cleanly.
        prod_m = ProductManifold((Sphere(), 3), (FlatTorus(), 2))
        prod_solver = RiemannianODESolver(manifold=prod_m, velocity_model=_ConstField())
        px0 = prod_m.projx(
            torch.tensor([[1.0, 0.0, 0.0, 0.5, 1.0]], dtype=torch.float32)
        )
        aligned_f64 = prod_solver.sample(
            x_init=px0,
            step_size=0.25,
            time_grid=torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            return_intermediates=True,
        )
        mixed_f64 = prod_solver.sample(
            x_init=px0,
            step_size=0.25,
            time_grid=torch.tensor([1.0, 0.13, 0.5, 0.5, 0.0], dtype=torch.float64),
            return_intermediates=True,
        )
        self.assertEqual(aligned_f64.dtype, torch.float64)
        self.assertEqual(mixed_f64.dtype, torch.float64)
        self.assertEqual(mixed_f64.shape, (5, 1, 5))
        torch.testing.assert_close(mixed_f64[2], mixed_f64[3], rtol=0.0, atol=0.0)
        torch.testing.assert_close(mixed_f64[2], aligned_f64[1], rtol=0.0, atol=0.0)

        # 6. Forward-AD (torch.func.jvp) tangent on time_grid must stay intact
        # even at step boundaries, for both enable_grad=True and False.
        g_jvp = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float32)
        tg_jvp = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        for eg in (False, True):
            with self.subTest(jvp_enable_grad=eg):
                jvp_out = torch.func.jvp(
                    lambda q: euc_solver.sample(
                        x_init=torch.zeros((1, 2), dtype=torch.float32),
                        step_size=0.25,
                        method="euler",
                        time_grid=q,
                        return_intermediates=True,
                        enable_grad=eg,
                    )[1].sum(),
                    (g_jvp,),
                    (tg_jvp,),
                )
                torch.testing.assert_close(
                    jvp_out[1], torch.tensor(2.0), rtol=1e-6, atol=1e-6
                )

        # 7. Integer x_init and integer time_grid with step_size=None must
        # promote to default float dtype matching true division in interp.
        int_traj = euc_solver.sample(
            x_init=torch.tensor([[1, 2]], dtype=torch.int64),
            step_size=None,  # type: ignore[arg-type]
            time_grid=torch.tensor([0, 1], dtype=torch.int64),
            return_intermediates=True,
        )
        self.assertEqual(int_traj.dtype, torch.get_default_dtype())
        torch.testing.assert_close(
            int_traj,
            torch.tensor([[[1.0, 2.0]], [[2.0, 3.0]]], dtype=torch.get_default_dtype()),
            rtol=0.0,
            atol=0.0,
        )

        # 8. Column-shaped time_grid [[0.0], [0.5], [1.0]] (sorted and unsorted)
        # must normalize singleton trailing axes cleanly for both fixed and explicit steps.
        for col_grid in (
            torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0], [0.5]], dtype=torch.float64),
        ):
            for ss in (0.25, None):
                with self.subTest(col_grid=col_grid.tolist(), step_size=ss):
                    col_traj = euc_solver.sample(
                        x_init=torch.zeros((1, 2), dtype=torch.float64),
                        step_size=ss,  # type: ignore[arg-type]
                        time_grid=col_grid,
                        return_intermediates=True,
                    )
                    torch.testing.assert_close(
                        col_traj,
                        torch.tensor(
                            [[[0.0, 0.0]], [[0.5, 0.5]], [[1.0, 1.0]]],
                            dtype=torch.float64,
                        ),
                        rtol=0.0,
                        atol=1e-12,
                    )

        # 9. Final-only sampling (return_intermediates=False) must stay
        # compatible with torch.compile(fullgraph=True, backend="aot_eager").
        if hasattr(torch, "compile") and hasattr(torch, "_dynamo"):
            is_supported = getattr(torch._dynamo, "is_dynamo_supported", None)
            if not callable(is_supported) or is_supported():
                try:
                    torch._dynamo.reset()

                    def _final_only(x: Tensor, g: Tensor) -> Tensor:
                        return euc_solver.sample(
                            x_init=x,
                            step_size=None,
                            time_grid=g,
                            return_intermediates=False,
                        )

                    compiled_final = torch.compile(
                        _final_only, fullgraph=True, backend="aot_eager"
                    )
                    out_c = compiled_final(
                        torch.zeros((1, 2), dtype=torch.float32),
                        torch.tensor([0.0, 0.25, 1.0], dtype=torch.float32),
                    )
                    torch.testing.assert_close(
                        out_c,
                        torch.ones((1, 2), dtype=torch.float32),
                        rtol=0.0,
                        atol=1e-6,
                    )

                    # return_intermediates=True with explicit step_size=None must
                    # also compile cleanly with fullgraph=True (bypassing CPU plan).
                    torch._dynamo.reset()

                    def _with_interm(x: Tensor, g: Tensor) -> Tensor:
                        return euc_solver.sample(
                            x_init=x,
                            step_size=None,
                            time_grid=g,
                            return_intermediates=True,
                        )

                    compiled_interm = torch.compile(
                        _with_interm, fullgraph=True, backend="aot_eager"
                    )
                    out_ci = compiled_interm(
                        torch.zeros((1, 2), dtype=torch.float32),
                        torch.tensor([0.0, 0.25, 1.0], dtype=torch.float32),
                    )
                    torch.testing.assert_close(
                        out_ci,
                        torch.tensor(
                            [[[0.0, 0.0]], [[0.25, 0.25]], [[1.0, 1.0]]],
                            dtype=torch.float32,
                        ),
                        rtol=0.0,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_return_intermediates_zero_host_syncs_in_loop(self) -> None:
        device = torch.device("cuda")

        class _SyncGuardedModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Linear(3, 3))
                self.arm_sync_error = False

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                if self.arm_sync_error:
                    torch.cuda.set_sync_debug_mode("error")
                return self.model(x)

        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.default_generator.manual_seed(950)
            torch.cuda.manual_seed(950)
            model = _SyncGuardedModel().to(device)
            solver = RiemannianODESolver(manifold=Sphere(), velocity_model=model)
            x_init = Sphere().projx(torch.randn(16, 3, device=device))

        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            for grid in (
                torch.linspace(0.0, 1.0, 11, device=device),
                torch.tensor([0.0, 0.13, 0.5, 0.77, 1.0], device=device),
            ):
                with self.subTest(n_queries=len(grid)):
                    torch.cuda.set_sync_debug_mode(0)
                    torch.cuda.synchronize()
                    model.arm_sync_error = True
                    traj = solver.sample(
                        x_init=x_init,
                        step_size=0.05,
                        method="euler",
                        time_grid=grid,
                        return_intermediates=True,
                        verbose=False,
                    )
                    torch.cuda.set_sync_debug_mode(0)
                    torch.cuda.synchronize()
                    self.assertEqual(traj.shape, (len(grid), 16, 3))
                    self.assertEqual(traj.device.type, "cuda")

            # CUDA graph capture with return_intermediates=True must bypass CPU
            # planning (no CPU-CUDA copy during capture) and match eager output.
            torch.cuda.set_sync_debug_mode(0)
            model.arm_sync_error = False
            cap_grid = torch.linspace(0.0, 1.0, 5, device=device)
            ref_cap = solver.sample(
                x_init=x_init,
                step_size=None,
                method="euler",
                time_grid=cap_grid,
                return_intermediates=True,
                verbose=False,
            )
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                solver.sample(
                    x_init=x_init,
                    step_size=None,
                    method="euler",
                    time_grid=cap_grid,
                    return_intermediates=True,
                    verbose=False,
                )
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cap_out = solver.sample(
                    x_init=x_init,
                    step_size=None,
                    method="euler",
                    time_grid=cap_grid,
                    return_intermediates=True,
                    verbose=False,
                )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cap_out, ref_cap, rtol=0.0, atol=0.0)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)


if __name__ == "__main__":
    unittest.main()
