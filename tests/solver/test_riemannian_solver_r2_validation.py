# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import numpy as np

import torch

from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, Sphere


class _LinearVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.scale = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.scale * x + 0.25 * t


class TestRiemannianSolverEnableGradAndValidation(unittest.TestCase):
    def test_enable_grad_inside_no_grad_tracks_intermediates_and_time_grid(
        self,
    ) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for step_size in (None, 0.25):
                with self.subTest(device=dev, step_size=step_size):
                    model = _LinearVelocity().to(dev)
                    solver = RiemannianODESolver(Euclidean(), model)
                    x0 = torch.tensor(
                        [[1.0, 2.0]],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    # Keep time_grid on CPU even when x0 is on CUDA to verify .to(device)
                    # runs inside set_grad_enabled(True).
                    tg = torch.tensor(
                        [0.0, 0.5, 1.0], dtype=torch.float64, requires_grad=True
                    )
                    out_ref = solver.sample(
                        x_init=x0,
                        step_size=step_size,
                        method="euler",
                        time_grid=tg,
                        return_intermediates=True,
                        enable_grad=True,
                    )
                    g_ref = torch.autograd.grad(out_ref.sum(), (x0, model.scale, tg))

                    x0_ng = x0.detach().clone().requires_grad_(True)
                    tg_ng = tg.detach().clone().requires_grad_(True)
                    with torch.no_grad():
                        out_ng = solver.sample(
                            x_init=x0_ng,
                            step_size=step_size,
                            method="euler",
                            time_grid=tg_ng,
                            return_intermediates=True,
                            enable_grad=True,
                        )
                    self.assertTrue(out_ng.requires_grad)
                    torch.testing.assert_close(out_ng, out_ref, rtol=0.0, atol=1e-12)
                    g_ng = torch.autograd.grad(
                        out_ng.sum(), (x0_ng, model.scale, tg_ng)
                    )
                    for actual_g, expected_g in zip(g_ng, g_ref):
                        torch.testing.assert_close(
                            actual_g, expected_g, rtol=0.0, atol=1e-12
                        )

    def test_step_size_and_time_grid_validation(self) -> None:
        model = _LinearVelocity()
        solver = RiemannianODESolver(Sphere(), model)
        x0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)

        for bad_step in (True, False, "0.1"):
            with self.subTest(bad_step=bad_step):
                with self.assertRaises(TypeError):
                    solver.sample(
                        x0,
                        step_size=bad_step,  # type: ignore[arg-type]
                        time_grid=torch.tensor([0.0, 2.0]),
                    )

        for nonfin_step in (float("inf"), float("-inf"), float("nan"), 0.0, -0.1):
            with self.subTest(nonfin_step=nonfin_step):
                with self.assertRaises(ValueError):
                    solver.sample(
                        x0, step_size=nonfin_step, time_grid=torch.tensor([0.0, 2.0])
                    )

        for bad_grid in (
            torch.tensor([0.0, float("inf")]),
            torch.tensor([float("-inf"), 1.0]),
            torch.tensor([0.0, float("nan")]),
        ):
            with self.subTest(bad_grid=bad_grid.tolist()):
                with self.assertRaises(ValueError):
                    solver.sample(x0, step_size=0.1, time_grid=bad_grid)

        for bad_dtype_grid in (
            torch.tensor([False, True]),
            torch.tensor([0.0 + 0.0j, 1.0 + 0.0j]),
        ):
            with self.subTest(bad_dtype=bad_dtype_grid.dtype):
                with self.assertRaises(TypeError):
                    solver.sample(x0, step_size=None, time_grid=bad_dtype_grid)

    def test_fixed_step_time_grid_gradients_match_analytic_oracles(self) -> None:
        class _UnitVelocity(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x)

        solver = RiemannianODESolver(Euclidean(), _UnitVelocity())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for wrap_no_grad in (False, True):
                for return_intermediates, expected_gt in (
                    (False, [-3.0, 0.0, 3.0]),
                    (True, [-6.0, 3.0, 3.0]),
                ):
                    with self.subTest(
                        device=dev,
                        wrap_no_grad=wrap_no_grad,
                        return_intermediates=return_intermediates,
                    ):
                        x0 = torch.zeros(
                            (3, 1),
                            dtype=torch.float64,
                            device=dev,
                            requires_grad=True,
                        )
                        # Keep trainable time_grid on CPU even for CUDA x0.
                        tg = torch.tensor(
                            [0.1, 0.42, 1.0],
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        if wrap_no_grad:
                            with torch.no_grad():
                                out = solver.sample(
                                    x_init=x0,
                                    step_size=0.26,
                                    method="euler",
                                    time_grid=tg,
                                    return_intermediates=return_intermediates,
                                    enable_grad=True,
                                )
                        else:
                            out = solver.sample(
                                x_init=x0,
                                step_size=0.26,
                                method="euler",
                                time_grid=tg,
                                return_intermediates=return_intermediates,
                                enable_grad=True,
                            )
                        self.assertTrue(out.requires_grad)
                        (gt,) = torch.autograd.grad(out.sum(), (tg,))
                        torch.testing.assert_close(
                            gt,
                            torch.tensor(expected_gt, dtype=torch.float64),
                            rtol=0.0,
                            atol=1e-12,
                        )

    def test_float32_fixed_step_preserves_strictly_positive_terminal_step(self) -> None:
        class _SingularAtEnd(ModelWrapper):
            def __init__(self, t_end: float) -> None:
                super().__init__(torch.nn.Identity())
                self.t_end = t_end
                self.seen_t: list[float] = []

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                self.seen_t.append(float(t.item()))
                return (1.0 - x) / (self.t_end - t)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. float32 [0.0, 1.0] with step_size = 0.0099999995 must never hit t = 1.0.
            with self.subTest(device=dev, case="zero_width_terminal_step"):
                m = _SingularAtEnd(1.0)
                s = RiemannianODESolver(Euclidean(), m)
                x0 = torch.zeros((1, 2), dtype=torch.float32, device=dev)
                tg = torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev)
                out = s.sample(x0, step_size=0.0099999995, method="euler", time_grid=tg)
                self.assertTrue(torch.isfinite(out).all())
                self.assertLess(max(m.seen_t), 1.0)

            # 2. float32 [0.1, 0.9571428894996643] with step_size = 1/7 must keep dt > 0
            #    and never step past t_final.
            with self.subTest(device=dev, case="negative_terminal_dt"):
                t_end = 0.9571428894996643

                class _StepPastField(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())
                        self.seen_t: list[float] = []

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        self.seen_t.append(float(t.item()))
                        return torch.where(
                            t > t_end, torch.full_like(x, -10.0), torch.ones_like(x)
                        )

                mf = _StepPastField()
                sf = RiemannianODESolver(Euclidean(), mf)
                x0 = torch.zeros((1, 2), dtype=torch.float32, device=dev)
                tg = torch.tensor([0.1, t_end], dtype=torch.float32, device=dev)
                out_f = sf.sample(x0, step_size=1.0 / 7.0, method="euler", time_grid=tg)
                out_i = sf.sample(
                    x0,
                    step_size=1.0 / 7.0,
                    method="euler",
                    time_grid=tg,
                    return_intermediates=True,
                )
                self.assertLess(max(mf.seen_t), t_end)
                torch.testing.assert_close(out_f, out_i[-1], rtol=0.0, atol=1e-6)

    def test_step_size_accepts_numpy_and_0d_tensor_scalars(self) -> None:

        class _ConstTwo(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.full_like(x, 2.0)

        solver = RiemannianODESolver(Euclidean(), _ConstTwo())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x0 = torch.zeros((1, 2), dtype=torch.float32, device=dev)
            tg = torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev)
            ref = solver.sample(x0, step_size=0.25, method="euler", time_grid=tg)
            for ss in (
                np.float16(0.25),
                np.float32(0.25),
                np.float64(0.25),
                np.array(0.25),
                np.array([0.25]),
                torch.tensor(0.25, device=dev),
                torch.tensor([0.25], device=dev),
            ):
                with self.subTest(
                    device=dev, ss=f"{type(ss).__name__}:{getattr(ss, 'shape', ())}"
                ):
                    out = solver.sample(
                        x0,
                        step_size=ss,  # type: ignore[arg-type]
                        method="euler",
                        time_grid=tg,
                    )
                    torch.testing.assert_close(out, ref, rtol=0.0, atol=1e-6)

            for bad_t in (
                np.bool_(True),
                np.array(True),
                torch.tensor(True, device=dev),
                torch.tensor(1.0 + 0.0j, device=dev),
                torch.tensor([0.25, 0.5], device=dev),
                np.array([0.25, 0.5]),
            ):
                with self.subTest(device=dev, bad_type=repr(bad_t)):
                    with self.assertRaises(TypeError):
                        solver.sample(
                            x0,
                            step_size=bad_t,  # type: ignore[arg-type]
                            method="euler",
                            time_grid=tg,
                        )

    def test_fixed_step_antipodal_sphere_terminal_checkpoint_matches_final_and_ad(
        self,
    ) -> None:

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            v = torch.tensor(
                [[0.0, 0.0], [0.0, 4.0], [-8.0, 8.0], [-36.0, -36.0]],
                dtype=torch.float64,
                device=dev,
            )

            class _PiecewiseVel(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, **extras
                ) -> torch.Tensor:
                    idx = (12.0 * t - 6.0).round().long().clamp(0, 3)
                    return v[idx].reshape_as(x)

            s = RiemannianODESolver(Sphere(), _PiecewiseVel())
            x0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=dev)
            g = torch.tensor(
                [0.0, 0.5, 0.75], dtype=torch.float64, device=dev, requires_grad=True
            )
            with torch.no_grad():
                y_inter = s.sample(
                    x0,
                    step_size=0.5,
                    method="rk4",
                    time_grid=g,
                    enable_grad=True,
                    return_intermediates=True,
                )
                y_end = s.sample(
                    x0,
                    step_size=0.5,
                    method="rk4",
                    time_grid=g,
                    enable_grad=True,
                    return_intermediates=False,
                )
            torch.testing.assert_close(y_inter[-1], y_end, rtol=0.0, atol=1e-12)
            torch.testing.assert_close(
                y_inter[-1],
                torch.tensor([[-1.0, 0.0]], dtype=torch.float64, device=dev),
                rtol=0.0,
                atol=1e-12,
            )
            (g_inter,) = torch.autograd.grad(y_inter[-1, 0, 1], (g,), retain_graph=True)
            (g_end,) = torch.autograd.grad(y_end[0, 1], (g,))
            torch.testing.assert_close(g_inter, g_end, rtol=0.0, atol=1e-12)
            self.assertAlmostEqual(g_inter[-1].item(), -9.428571428571429, places=6)

            g_j = torch.tensor([0.0, 0.5, 0.75], dtype=torch.float64, device=dev)
            v_j = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
            j_inter = torch.func.jvp(
                lambda tg: s.sample(
                    x0,
                    step_size=0.5,
                    method="rk4",
                    time_grid=tg,
                    enable_grad=True,
                    return_intermediates=True,
                )[-1, 0, 1],
                (g_j,),
                (v_j,),
            )[1]
            self.assertAlmostEqual(j_inter.item(), -9.428571428571429, places=6)

            # Repeated terminal timestamp [0.0, 0.5, 0.75, 0.75] must return [-1, 0]
            # at BOTH terminal entries in reverse AD and JVP while preserving
            # independent query-time derivatives on well-defined manifolds.
            with self.subTest(device=dev, case="repeated_terminal_antipodal"):
                g_dup = torch.tensor(
                    [0.0, 0.5, 0.75, 0.75],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                with torch.no_grad():
                    y_dup = s.sample(
                        x0,
                        step_size=0.5,
                        method="rk4",
                        time_grid=g_dup,
                        enable_grad=True,
                        return_intermediates=True,
                    )
                exp_neg = torch.tensor([[-1.0, 0.0]], dtype=torch.float64, device=dev)
                torch.testing.assert_close(y_dup[-2], exp_neg, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(y_dup[-1], exp_neg, rtol=0.0, atol=1e-12)

                # Forward-AD / JVP also returns [-1, 0] at both terminal entries.
                g_dup_j = torch.tensor(
                    [0.0, 0.5, 0.75, 0.75], dtype=torch.float64, device=dev
                )
                v_dup_j = torch.tensor(
                    [0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device=dev
                )
                jvp_dup = torch.func.jvp(
                    lambda tg: s.sample(
                        x0,
                        step_size=0.5,
                        method="rk4",
                        time_grid=tg,
                        enable_grad=True,
                        return_intermediates=True,
                    ),
                    (g_dup_j,),
                    (v_dup_j,),
                )
                y_dup_p, j_dup = jvp_dup[0], jvp_dup[1]
                torch.testing.assert_close(y_dup_p[-2], exp_neg, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(y_dup_p[-1], exp_neg, rtol=0.0, atol=1e-12)
                self.assertAlmostEqual(
                    j_dup[-1, 0, 1].item(), -9.428571428571429, places=6
                )

                # On Euclidean with constant velocity 2.0, duplicate terminal query g[-2]
                # retains its independent query-time derivative d(y[-2])/d(g[-2]) == 2.0!
                class _ConstTwoLocal(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras
                    ) -> torch.Tensor:
                        return torch.full_like(x, 2.0)

                s_euc = RiemannianODESolver(Euclidean(), _ConstTwoLocal())
                g_e = torch.tensor(
                    [0.0, 0.5, 0.75, 0.75],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                y_e = s_euc.sample(
                    torch.zeros((1, 1), dtype=torch.float64, device=dev),
                    step_size=0.5,
                    method="euler",
                    time_grid=g_e,
                    enable_grad=True,
                    return_intermediates=True,
                )
                (ge_penult,) = torch.autograd.grad(y_e[-2].sum(), (g_e,))
                self.assertAlmostEqual(ge_penult[-2].item(), 2.0, places=12)

    def test_duplicate_antipodal_terminal_preserves_parameter_grad(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="antipodal_dup_param_grad"):
                v_base = torch.tensor(
                    [[0.0, 0.0], [0.0, 4.0], [-8.0, 8.0], [-36.0, -36.0]],
                    dtype=torch.float64,
                    device=dev,
                )
                x0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=dev)

                def _solve(p_val: torch.Tensor, g_val: torch.Tensor) -> torch.Tensor:
                    class _PerturbedAntipodalVel(ModelWrapper):
                        def __init__(self) -> None:
                            super().__init__(torch.nn.Identity())

                        def forward(
                            self, x: torch.Tensor, t: torch.Tensor, **extras
                        ) -> torch.Tensor:
                            idx = (12.0 * t - 6.0).round().long().clamp(0, 3)
                            base = v_base[idx].unsqueeze(0)
                            pert = torch.where(
                                idx == 3,
                                torch.stack([torch.zeros_like(p_val), p_val]),
                                torch.zeros(2, dtype=p_val.dtype, device=p_val.device),
                            ).unsqueeze(0)
                            return base + pert

                    solver = RiemannianODESolver(Sphere(), _PerturbedAntipodalVel())
                    return solver.sample(
                        x0,
                        step_size=0.5,
                        method="rk4",
                        time_grid=g_val,
                        return_intermediates=True,
                        enable_grad=True,
                    )

                p_param = torch.zeros(
                    (), dtype=torch.float64, device=dev, requires_grad=True
                )
                g_dup = torch.tensor(
                    [0.0, 0.5, 0.75, 0.75],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                sol = _solve(p_param, g_dup)
                antipode = torch.tensor([-1.0, 0.0], dtype=torch.float64, device=dev)
                torch.testing.assert_close(sol[-2, 0], antipode, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(sol[-1, 0], antipode, rtol=0.0, atol=1e-12)

                # Reverse-mode parameter gradients on BOTH duplicate terminal
                # checkpoints equal exact 1/56 and match central differences.
                (gp_pen,) = torch.autograd.grad(
                    sol[-2, 0, 1], (p_param,), retain_graph=True
                )
                (gp_fin,) = torch.autograd.grad(sol[-1, 0, 1], (p_param,))
                eps = 1e-5
                with torch.no_grad():
                    fd = (
                        _solve(
                            torch.tensor(eps, dtype=torch.float64, device=dev),
                            g_dup.detach(),
                        )[-2, 0, 1]
                        - _solve(
                            torch.tensor(-eps, dtype=torch.float64, device=dev),
                            g_dup.detach(),
                        )[-2, 0, 1]
                    ) / (2.0 * eps)
                expected_gp = 1.0 / 56.0
                torch.testing.assert_close(
                    gp_pen.item(), expected_gp, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    gp_fin.item(), expected_gp, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(fd.item(), expected_gp, rtol=1e-6, atol=1e-8)

                # Forward-mode joint JVP over (p_param, g_dup) (exercising use_eager_while).
                jvp_res = torch.func.jvp(
                    _solve,
                    (p_param.detach(), g_dup.detach()),
                    (
                        torch.ones_like(p_param),
                        torch.zeros_like(g_dup),
                    ),
                )
                torch.testing.assert_close(
                    jvp_res[1][-2, 0, 1].item(), expected_gp, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    jvp_res[1][-1, 0, 1].item(), expected_gp, rtol=1e-12, atol=1e-12
                )

            with self.subTest(device=dev, case="euclidean_boundary_mixed_hessian"):

                def _mid_state(pq: torch.Tensor) -> torch.Tensor:
                    p_v, q_v = pq[0], pq[1]

                    class _ParamVel(ModelWrapper):
                        def __init__(self) -> None:
                            super().__init__(torch.nn.Identity())

                        def forward(
                            self, x: torch.Tensor, t: torch.Tensor, **extras
                        ) -> torch.Tensor:
                            return p_v.expand_as(x)

                    sol_e = RiemannianODESolver(Euclidean(), _ParamVel()).sample(
                        torch.ones((1, 1), dtype=torch.float64, device=dev),
                        step_size=0.5,
                        method="euler",
                        time_grid=torch.stack(
                            [
                                torch.zeros((), dtype=torch.float64, device=dev),
                                q_v,
                                torch.ones((), dtype=torch.float64, device=dev),
                            ]
                        ),
                        return_intermediates=True,
                        enable_grad=True,
                    )
                    return sol_e[1, 0, 0]

                pq0 = torch.tensor([2.0, 0.5], dtype=torch.float64, device=dev)
                expected_h = torch.tensor(
                    [[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64, device=dev
                )
                for h_fn in (
                    torch.func.hessian(_mid_state),
                    torch.func.jacrev(torch.func.jacrev(_mid_state)),
                ):
                    torch.testing.assert_close(
                        h_fn(pq0), expected_h, rtol=1e-12, atol=1e-12
                    )

    def test_r3_half_precision_fp32_accum_projx_init_dup_final_and_nonfinite_grid(
        self,
    ) -> None:
        """Verify fp32 state accumulation for bf16/fp16, step-0 projx, [0,1,1] final-only, and inf/NaN grid rejection."""
        from typing import Callable

        from flow_matching.utils.manifolds import PoincareBall, SO3

        class _FnModel(ModelWrapper):
            def __init__(
                self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
            ) -> None:
                super().__init__(torch.nn.Identity())
                self._fn = fn

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return self._fn(x, t)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Half-precision states accumulate in float32 (1000 steps of 1e-3 -> 2.0)
            for dt in (torch.bfloat16, torch.float16):
                with self.subTest(device=dev, dtype=dt, case="half_1000_steps"):
                    seen_x_dtypes: list[torch.dtype] = []

                    def _one_v(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                        seen_x_dtypes.append(x.dtype)
                        return torch.ones_like(x)

                    x0 = torch.ones((2, 3), device=dev, dtype=dt, requires_grad=True)
                    tg = torch.tensor([0.0, 1.0], device=dev, dtype=dt)
                    y = RiemannianODESolver(Euclidean(), _FnModel(_one_v)).sample(
                        x0,
                        step_size=1e-3,
                        method="euler",
                        time_grid=tg,
                        enable_grad=True,
                    )
                    self.assertEqual(y.dtype, dt)
                    self.assertTrue(all(d == dt for d in seen_x_dtypes))
                    torch.testing.assert_close(
                        y.float(),
                        torch.full((2, 3), 2.0, device=dev),
                        rtol=1e-3,
                        atol=1e-3,
                    )
                    (gx,) = torch.autograd.grad(y.sum(), (x0,))
                    torch.testing.assert_close(
                        gx.float(),
                        torch.ones((2, 3), device=dev),
                        rtol=1e-2,
                        atol=1e-2,
                    )

            # 2. projx=True projects off-manifold x_init BEFORE step 0 and step-0 interp
            with self.subTest(device=dev, case="projx_init_so3_sphere_poincare"):
                zero_v = _FnModel(lambda x, t: torch.zeros_like(x))
                tg3 = torch.tensor([0.0, 0.25, 1.0], device=dev, dtype=torch.float64)
                traj_so3 = RiemannianODESolver(SO3(), zero_v).sample(
                    (2.0 * torch.eye(3, device=dev, dtype=torch.float64)).reshape(1, 9),
                    step_size=0.5,
                    method="euler",
                    time_grid=tg3,
                    return_intermediates=True,
                    projx=True,
                )
                for k in range(3):
                    mat = SO3.to_matrix(traj_so3[k])
                    torch.testing.assert_close(
                        torch.linalg.det(mat),
                        torch.ones(1, device=dev, dtype=torch.float64),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        mat.mT @ mat,
                        torch.eye(3, device=dev, dtype=torch.float64).unsqueeze(0),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                traj_sph = RiemannianODESolver(Sphere(), zero_v).sample(
                    torch.tensor([[2.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
                    step_size=0.5,
                    method="euler",
                    time_grid=tg3,
                    return_intermediates=True,
                    projx=True,
                )
                torch.testing.assert_close(
                    traj_sph.norm(dim=-1),
                    torch.ones((3, 1), device=dev, dtype=torch.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )
                pb = PoincareBall(1.0)
                x_pb = torch.tensor([[2.0, 0.0]], device=dev, dtype=torch.float64)
                neg3 = _FnModel(
                    lambda x, t: torch.tensor(
                        [[-3.0, 0.0]], dtype=x.dtype, device=x.device
                    ).expand_as(x)
                )
                r_pb = RiemannianODESolver(pb, neg3)
                tg_pb = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float64)
                t_obs = r_pb.sample(
                    x_pb,
                    step_size=0.5,
                    method="euler",
                    time_grid=tg_pb,
                    return_intermediates=True,
                    projx=True,
                )
                t_exp = r_pb.sample(
                    pb.projx(x_pb),
                    step_size=0.5,
                    method="euler",
                    time_grid=tg_pb,
                    return_intermediates=True,
                    projx=True,
                )
                torch.testing.assert_close(t_obs, t_exp, rtol=1e-12, atol=1e-12)

            # 3. Duplicate terminal [0, 1, 1] with step_size=None and return_intermediates=False
            for method in ("euler", "midpoint"):
                with self.subTest(
                    device=dev, case="dup_terminal_final_only", method=method
                ):
                    p = torch.tensor(
                        1.0, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    x = torch.tensor(
                        [[0.25]], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    rs = RiemannianODESolver(
                        Euclidean(),
                        _FnModel(lambda xx, tt, p_ref=p: (p_ref - xx) / (1.0 - tt)),  # type: ignore[misc]
                    )
                    out_f = rs.sample(
                        x,
                        step_size=None,
                        method=method,
                        time_grid=torch.tensor(
                            [0.0, 1.0, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=False,
                        enable_grad=True,
                    )
                    torch.testing.assert_close(
                        out_f,
                        torch.ones((1, 1), device=dev, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    gx, gp = torch.autograd.grad(out_f.sum(), (x, p))
                    torch.testing.assert_close(
                        gx,
                        torch.zeros((1, 1), device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        gp,
                        torch.tensor(1.0, device=dev, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )

            # 4. Non-finite time_grid (NaN and +/-inf) raises ValueError in ALL modes
            rs0 = RiemannianODESolver(
                Euclidean(), _FnModel(lambda x, t: torch.zeros_like(x))
            )
            for bad_grid in (
                torch.tensor([0.0, float("nan"), 1.0], device=dev),
                torch.tensor([0.0, float("inf")], device=dev),
                torch.tensor([float("-inf"), 1.0], device=dev),
            ):
                for ri in (False, True):
                    with self.subTest(device=dev, case="nonfinite_grid", ri=ri):
                        with self.assertRaises(ValueError):
                            rs0.sample(
                                torch.zeros((1, 2), device=dev),
                                step_size=None,
                                time_grid=bad_grid,
                                return_intermediates=ri,
                            )

            # 5. Singleton 1-point grid still wraps int64 FlatTorus and preserves half-precision dtype
            with self.subTest(device=dev, case="singleton_int64_flattorus_and_half"):
                from flow_matching.utils.manifolds import FlatTorus

                rs_ft = RiemannianODESolver(
                    FlatTorus(), _FnModel(lambda x, t: torch.zeros_like(x))
                )
                out_ft7 = rs_ft.sample(
                    torch.tensor([[7]], device=dev, dtype=torch.int64),
                    step_size=None,
                    time_grid=torch.tensor([0.0], device=dev),
                )
                torch.testing.assert_close(
                    out_ft7.item(), 7.0 % (2.0 * math.pi), rtol=1e-5, atol=1e-5
                )
                out_h1 = rs0.sample(
                    torch.ones((1, 2), device=dev, dtype=torch.bfloat16),
                    step_size=None,
                    time_grid=torch.tensor([0.0], device=dev, dtype=torch.float32),
                    return_intermediates=True,
                )
                self.assertEqual(out_h1.dtype, torch.bfloat16)

            # 6. All-duplicate [0.0, 0.0] CPU grid wraps FlatTorus int64, promotes Euclidean int64,
            #    does not alias x_init when projx=False, and bf16 grid return_intermediates keeps bf16
            with self.subTest(
                device=dev, case="all_duplicate_cpu_grid_and_bf16_intermediates"
            ):
                from flow_matching.utils.manifolds import FlatTorus

                rs_ft2 = RiemannianODESolver(
                    FlatTorus(), _FnModel(lambda x, t: torch.zeros_like(x))
                )
                out_ft_dup = rs_ft2.sample(
                    torch.tensor([[7]], device=dev, dtype=torch.int64),
                    step_size=None,
                    time_grid=torch.tensor([0.0, 0.0]),
                    return_intermediates=False,
                )
                torch.testing.assert_close(
                    out_ft_dup.item(), 7.0 % (2.0 * math.pi), rtol=1e-5, atol=1e-5
                )
                out_eu_int = rs0.sample(
                    torch.tensor([[7]], device=dev, dtype=torch.int64),
                    step_size=None,
                    time_grid=torch.tensor([0.0, 0.0]),
                    return_intermediates=False,
                )
                self.assertEqual(out_eu_int.dtype, torch.float32)
                x_noalias = torch.ones((1, 2), device=dev, dtype=torch.float32)
                out_noalias = rs0.sample(
                    x_noalias,
                    step_size=None,
                    time_grid=torch.tensor([0.0, 0.0]),
                    return_intermediates=False,
                    projx=False,
                )
                self.assertIsNot(out_noalias, x_noalias)
                self.assertNotEqual(out_noalias.data_ptr(), x_noalias.data_ptr())
                out_bf_inter = RiemannianODESolver(
                    Euclidean(), _FnModel(lambda x, t: torch.ones_like(x))
                ).sample(
                    torch.ones((1, 2), device=dev, dtype=torch.bfloat16),
                    step_size=None,
                    time_grid=torch.tensor(
                        [0.0, 0.5, 1.0], device=dev, dtype=torch.bfloat16
                    ),
                    return_intermediates=True,
                )
                self.assertEqual(out_bf_inter.dtype, torch.bfloat16)

            # 7. Mixed half dtypes (fp16 state + bf16 velocity, and bf16 state + fp16 velocity)
            #    keep promoted float32 output instead of narrowing back to state_dtype
            with self.subTest(device=dev, case="mixed_half_fp16_bf16_promotes_to_fp32"):
                y_16_bf = RiemannianODESolver(
                    Euclidean(),
                    _FnModel(
                        lambda x, t: torch.full_like(x, 100000.0, dtype=torch.bfloat16)
                    ),
                ).sample(
                    torch.zeros((1, 2), device=dev, dtype=torch.float16),
                    step_size=None,
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float16),
                )
                self.assertEqual(y_16_bf.dtype, torch.float32)
                self.assertTrue(torch.isfinite(y_16_bf).all())
                torch.testing.assert_close(
                    y_16_bf,
                    torch.full((1, 2), 99840.0, device=dev, dtype=torch.float32),
                    rtol=1e-4,
                    atol=1.0,
                )
                y_bf_16 = RiemannianODESolver(
                    Euclidean(),
                    _FnModel(
                        lambda x, t: torch.full_like(x, 1.001, dtype=torch.float16)
                    ),
                ).sample(
                    torch.zeros((1, 2), device=dev, dtype=torch.bfloat16),
                    step_size=None,
                    time_grid=torch.tensor(
                        [0.0, 1.0], device=dev, dtype=torch.bfloat16
                    ),
                )
                self.assertEqual(y_bf_16.dtype, torch.float32)
                torch.testing.assert_close(
                    y_bf_16,
                    torch.full(
                        (1, 2),
                        float(torch.tensor(1.001, dtype=torch.float16).item()),
                        device=dev,
                        dtype=torch.float32,
                    ),
                    rtol=1e-6,
                    atol=1e-6,
                )

            # 8. PoincareBall FP16/BF16 states stay strictly inside open ball (norm < 1)
            #    on singleton grids, multi-step outputs, and velocity_model inputs
            for dt_pb in (torch.float16, torch.bfloat16):
                with self.subTest(
                    device=dev,
                    dtype=dt_pb,
                    case="poincare_half_precision_stays_strictly_inside_open_ball",
                ):
                    pb_h = PoincareBall(1.0)
                    seen_norms: list[float] = []

                    def _check_pb(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                        seen_norms.append(float(x.float().norm(dim=-1).max().item()))
                        return torch.zeros_like(x)

                    rs_pb_h = RiemannianODESolver(pb_h, _FnModel(_check_pb))
                    x_out_ball = torch.tensor([[2.0, 0.0]], device=dev, dtype=dt_pb)
                    y_1 = rs_pb_h.sample(
                        x_out_ball,
                        step_size=None,
                        time_grid=torch.tensor([0.0], device=dev, dtype=dt_pb),
                    )
                    self.assertEqual(y_1.dtype, dt_pb)
                    self.assertLess(y_1.float().norm(dim=-1).max().item(), 1.0)
                    y_2 = rs_pb_h.sample(
                        x_out_ball,
                        step_size=None,
                        time_grid=torch.tensor(
                            [0.0, 0.5, 1.0], device=dev, dtype=dt_pb
                        ),
                    )
                    self.assertEqual(y_2.dtype, dt_pb)
                    self.assertLess(y_2.float().norm(dim=-1).max().item(), 1.0)
                    self.assertTrue(all(n < 1.0 for n in seen_norms))

            # 9. Model returning fp32 on half-precision x_init receives fp32 accumulator
            #    after step 0 (matching main accuracy on 2*(x.float()-0.5)+0.0016 & 1000-step decay)
            with self.subTest(
                device=dev, case="wider_fp32_velocity_receives_fp32_accumulator"
            ):
                y_w = RiemannianODESolver(
                    Euclidean(),
                    _FnModel(lambda x, t: 2.0 * (x.float() - 0.5) + 0.0016),
                ).sample(
                    torch.full((1, 1), 0.5, device=dev, dtype=torch.bfloat16),
                    step_size=0.5,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                )
                self.assertEqual(y_w.dtype, torch.float32)
                torch.testing.assert_close(
                    y_w,
                    torch.tensor([[0.5024]], device=dev, dtype=torch.float32),
                    rtol=1e-5,
                    atol=1e-5,
                )
                for s_dt, v_dt, d_val in (
                    (torch.bfloat16, torch.float16, 2.0**-10),
                    (torch.float16, torch.bfloat16, 2.0**-13),
                ):

                    def _mh_fn(
                        x: torch.Tensor,
                        t: torch.Tensor,
                        dv: float = d_val,
                        od: torch.dtype = v_dt,
                    ) -> torch.Tensor:
                        return (2.0 * (x.float() - 0.5) + 2.0 * dv).to(dtype=od)

                    y_mh = RiemannianODESolver(
                        Euclidean(),
                        _FnModel(_mh_fn),
                    ).sample(
                        torch.full((1, 1), 0.5, device=dev, dtype=s_dt),
                        step_size=None,
                        method="euler",
                        time_grid=torch.tensor([0.0, 0.5, 1.0], device=dev),
                    )
                    self.assertEqual(y_mh.dtype, torch.float32)
                    torch.testing.assert_close(
                        y_mh,
                        torch.tensor(
                            [[0.5 + 3.0 * d_val]], device=dev, dtype=torch.float32
                        ),
                        rtol=1e-6,
                        atol=1e-6,
                    )

    def test_r4_duplicate_intermediates_int_projx_functorch_ptd_half_layers_and_flags(
        self,
    ) -> None:
        """Verify duplicate-grid intermediates without NaN, int x_init pre-step projx, functorch grad, preserve_time_dtype, half layers, and strict validation."""

        class _SingAt1(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return x / (1.0 - t)

        class _RecordX(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.seen_x: list[torch.Tensor] = []

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                self.seen_x.append(x.detach().clone())
                return torch.zeros_like(x)

        class _StrictNoExtras(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.seen_t_dtypes: list[torch.dtype] = []

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                if extras:
                    raise TypeError(f"Unexpected extras: {sorted(extras.keys())}")
                self.seen_t_dtypes.append(t.dtype)
                return torch.zeros_like(x)

        class _HalfLinearFloatOut(ModelWrapper):
            def __init__(self, dtype: torch.dtype, device: str) -> None:
                super().__init__(torch.nn.Identity())
                with torch.random.fork_rng(
                    devices=[] if device == "cpu" else [torch.cuda.current_device()]
                ):
                    if device == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    self.lin = torch.nn.Linear(
                        3, 3, bias=False, device=device, dtype=dtype
                    )
                with torch.no_grad():
                    self.lin.weight.copy_(
                        torch.eye(3, device=device).to(dtype=dtype) * 0.5
                    )

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return self.lin(x).float()

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. return_intermediates=True on all-duplicate time_grid = ones(2) avoids 0 * inf = NaN
            for px in (True, False):
                with self.subTest(
                    device=dev, case="all_dup_ones2_intermediates", projx=px
                ):
                    out_dup = RiemannianODESolver(Euclidean(), _SingAt1()).sample(
                        torch.zeros((1, 2), device=dev),
                        step_size=None,
                        projx=px,
                        time_grid=torch.ones(2, device=dev),
                        return_intermediates=True,
                    )
                    self.assertEqual(tuple(out_dup.shape), (2, 1, 2))
                    self.assertTrue(torch.equal(out_dup, torch.zeros_like(out_dup)))

            # 2. Integer x_init = [[3, 4]] on Sphere projects BEFORE step 0
            with self.subTest(device=dev, case="int_x_init_pre_step_projx"):
                rec = _RecordX()
                out_i = RiemannianODESolver(Sphere(), rec).sample(
                    torch.tensor([[3, 4]], device=dev, dtype=torch.int64),
                    step_size=None,
                    projx=True,
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                )
                self.assertTrue(rec.seen_x[0].is_floating_point())
                torch.testing.assert_close(
                    rec.seen_x[0],
                    torch.tensor([[0.6, 0.8]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    out_i,
                    torch.tensor([[0.6, 0.8]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # Large int64 [[98304, 131072]] + FP16 grid promotes to >= float32 (no FP16 overflow!)
                out_i_big = RiemannianODESolver(Sphere(), _StrictNoExtras()).sample(
                    torch.tensor([[98304, 131072]], device=dev, dtype=torch.int64),
                    step_size=None,
                    projx=True,
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float16),
                )
                torch.testing.assert_close(
                    out_i_big,
                    torch.tensor([[0.6, 0.8]], device=dev, dtype=torch.float32),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # FlatTorus projx=False on [0, 0, 1] wraps all intermediate snapshots via interp
                from flow_matching.utils.manifolds import FlatTorus

                out_ft_dup = RiemannianODESolver(FlatTorus(), _StrictNoExtras()).sample(
                    torch.tensor([[7.0, -1.0]], device=dev),
                    step_size=None,
                    projx=False,
                    time_grid=torch.tensor([0.0, 0.0, 1.0], device=dev),
                    return_intermediates=True,
                )
                exp_ft = FlatTorus().projx(torch.tensor([[7.0, -1.0]], device=dev))
                torch.testing.assert_close(
                    out_ft_dup,
                    exp_ft.unsqueeze(0).expand(3, 1, 2),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Default widen_model_input=True keeps main's fp32 state accuracy with BF16 conditioning Linear
                class _CondLinRiem(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())
                        with torch.random.fork_rng(
                            devices=(
                                [] if dev == "cpu" else [torch.cuda.current_device()]
                            )
                        ):
                            if dev == "cpu":
                                torch.default_generator.manual_seed(0)
                            else:
                                torch.cuda.manual_seed(0)
                            self.lin = torch.nn.Linear(
                                1, 1, bias=False, device=dev, dtype=torch.bfloat16
                            )
                        with torch.no_grad():
                            self.lin.weight.fill_(2.0**-10)

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        c = self.lin(torch.ones_like(x, dtype=torch.bfloat16)).float()
                        return c + 8.0 * (x.float() - 1.0)

                y_cr = RiemannianODESolver(Euclidean(), _CondLinRiem()).sample(
                    torch.ones((1, 1), device=dev, dtype=torch.bfloat16),
                    step_size=None,
                    method="euler",
                    time_grid=torch.linspace(0.0, 1.0, 9, device=dev),
                )
                torch.testing.assert_close(
                    y_cr.float().item(), 1.03112793, rtol=1e-3, atol=1e-3
                )

            # 3. make_fx & torch.func.grad over x_init + bfloat16 torch.compile(fullgraph=True) work cleanly
            with self.subTest(device=dev, case="make_fx_grad_and_bf16_compile_over_x"):
                from torch.fx.experimental.proxy_tensor import make_fx

                s_fg = RiemannianODESolver(Sphere(), _StrictNoExtras())
                x_fg = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
                traced_fx = make_fx(
                    lambda xi: s_fg.sample(
                        xi,
                        step_size=None,
                        time_grid=torch.tensor([0.0, 0.5, 1.0], device=dev),
                        return_intermediates=True,
                    )
                )(x_fg)
                torch.testing.assert_close(
                    traced_fx(x_fg), x_fg.unsqueeze(0).expand(3, 1, 3)
                )
                g_fg = torch.func.grad(
                    lambda xi: s_fg.sample(
                        xi,
                        step_size=None,
                        time_grid=torch.tensor([0.0, 0.5, 1.0], device=dev),
                        return_intermediates=True,
                        enable_grad=True,
                    ).sum()
                )(x_fg)
                self.assertTrue(torch.isfinite(g_fg).all())
                s_c = RiemannianODESolver(Euclidean(), _StrictNoExtras())
                try:
                    c_bf = torch.compile(
                        lambda xi, g: s_c.sample(
                            xi,
                            step_size=None,
                            time_grid=g,
                            return_intermediates=True,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    out_cbf = c_bf(
                        torch.ones((1, 2), device=dev, dtype=torch.bfloat16),
                        torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.bfloat16),
                    )
                    self.assertEqual(tuple(out_cbf.shape), (3, 1, 2))
                finally:
                    torch._dynamo.reset()

            # 4. preserve_time_dtype is consumed (not forwarded in **model_extras) & respected
            with self.subTest(device=dev, case="preserve_time_dtype_param"):
                for ptd, tg_dt, exp_t_dt in (
                    (True, torch.bfloat16, torch.float32),
                    (False, torch.float32, torch.bfloat16),
                    (None, torch.float32, torch.bfloat16),
                ):
                    m_st = _StrictNoExtras()
                    RiemannianODESolver(Euclidean(), m_st).sample(
                        torch.ones((1, 2), device=dev, dtype=torch.bfloat16),
                        step_size=None,
                        time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=tg_dt),
                        preserve_time_dtype=ptd,
                    )
                    self.assertEqual(m_st.seen_t_dtypes, [exp_t_dt])

                # preserve_time_dtype=True promotes half grid BEFORE midpoint so t0 + 0.5*dt != 1.0
                class _SingMid(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return torch.ones_like(x, dtype=torch.float32) / (1.0 - t)

                for h_dt_m in (torch.bfloat16, torch.float16):
                    eps_m = torch.finfo(h_dt_m).eps
                    tg_m = torch.tensor(
                        [1.0 - eps_m / 2.0, 1.0], device=dev, dtype=h_dt_m
                    )
                    y_m = RiemannianODESolver(Euclidean(), _SingMid()).sample(
                        torch.zeros((1, 1), device=dev, dtype=h_dt_m),
                        step_size=None,
                        method="midpoint",
                        time_grid=tg_m,
                        preserve_time_dtype=True,
                    )
                    torch.testing.assert_close(y_m.item(), 2.0, rtol=1e-4, atol=1e-4)
                # ProductManifold(Euclidean, PoincareBall) FP16 midpoint with preserve_time_dtype=True
                # keeps ball norm strictly < 1 on narrowed first call and integrates exact 3 + 2 = 5!
                from flow_matching.utils.manifolds import PoincareBall, ProductManifold

                pm_m = ProductManifold((Euclidean(), 1), (PoincareBall(), 2))
                seen_ball_norms: list[float] = []

                class _PMField(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        seen_ball_norms.append(float(x[..., 1:].float().norm().item()))
                        base = torch.tensor(
                            [[1.0, 0.0, 0.0]], device=x.device, dtype=torch.float32
                        )
                        return base.expand_as(x) / (1.0 - t.float())

                y_pm = RiemannianODESolver(pm_m, _PMField()).sample(
                    torch.tensor([[3.0, 1.0, 0.0]], device=dev, dtype=torch.float16),
                    step_size=None,
                    time_grid=torch.tensor(
                        [1.0 - 2.0**-11, 1.0], device=dev, dtype=torch.float16
                    ),
                    method="midpoint",
                    preserve_time_dtype=True,
                )
                self.assertTrue(all(n < 1.0 for n in seen_ball_norms))
                self.assertTrue(torch.isfinite(y_pm).all())
                torch.testing.assert_close(
                    float(y_pm[0, 0].item()), 5.0, rtol=1e-3, atol=1e-3
                )
                with self.assertRaises(TypeError):
                    RiemannianODESolver(Euclidean(), _StrictNoExtras()).sample(
                        torch.ones((1, 2), device=dev),
                        step_size=0.5,
                        preserve_time_dtype=1,  # type: ignore[arg-type]
                    )

            # 5. Half-weight nn.Linear returning float32 does not crash on step 1+
            for h_dt in (torch.bfloat16, torch.float16):
                if dev == "cpu" and h_dt == torch.float16:
                    continue
                with self.subTest(device=dev, case="half_linear_fp32_out", dtype=h_dt):
                    y_hl = RiemannianODESolver(
                        Euclidean(), _HalfLinearFloatOut(h_dt, dev)
                    ).sample(
                        torch.ones((1, 3), device=dev, dtype=h_dt),
                        step_size=0.25,
                        method="euler",
                        widen_model_input=False,
                    )
                    self.assertEqual(y_hl.dtype, torch.float32)
                    torch.testing.assert_close(
                        y_hl,
                        torch.full((1, 3), 1.125**4, device=dev),
                        rtol=2e-2,
                        atol=2e-2,
                    )

            # Also verify BatchNorm1d(affine=False) with half running stats does not crash
            class _HalfBNFloatOut(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())
                    self.bn = torch.nn.BatchNorm1d(
                        3, affine=False, device=dev, dtype=torch.bfloat16
                    ).eval()

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, **extras: object
                ) -> torch.Tensor:
                    return self.bn(x).float()

            y_bn = RiemannianODESolver(Euclidean(), _HalfBNFloatOut()).sample(
                torch.ones((2, 3), device=dev, dtype=torch.bfloat16),
                step_size=0.25,
                method="euler",
                widen_model_input=False,
            )
            self.assertEqual(y_bn.dtype, torch.float32)
            self.assertTrue(torch.isfinite(y_bn).all())

            # 6. Reject complex/bool x_init and non-bool flags with TypeError
            with self.subTest(device=dev, case="strict_x_init_and_flag_validation"):
                s_val = RiemannianODESolver(Euclidean(), _StrictNoExtras())
                for bad_x in (
                    torch.ones((1, 2), device=dev, dtype=torch.complex64),
                    torch.ones((1, 2), device=dev, dtype=torch.bool),
                ):
                    with self.assertRaises(TypeError):
                        s_val.sample(bad_x, step_size=0.5)
                for flag_kw in (
                    {"projx": 1},
                    {"proju": 0},
                    {"return_intermediates": 1},
                    {"verbose": 1},
                    {"enable_grad": 1},
                    {"widen_model_input": 1},
                ):
                    with self.assertRaises(TypeError):
                        s_val.sample(
                            torch.ones((1, 2), device=dev),
                            step_size=0.5,
                            **flag_kw,  # type: ignore[arg-type]
                        )

    def test_v2_riemannian_unified_preserve_time_dtype_and_projx_false_int_x_init(
        self,
    ) -> None:
        """Verify RiemannianODESolver passes x.dtype t by default (matching ODESolver/SDESolver) and promotes int x_init when projx=False."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="projx_false_int_x_init_linear"):
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    lin = torch.nn.Linear(2, 2, bias=False, device=dev)
                with torch.no_grad():
                    lin.weight.copy_(torch.eye(2, device=dev))

                class _LinWrap(ModelWrapper):
                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return self.model(x)

                y_int = RiemannianODESolver(Euclidean(), _LinWrap(lin)).sample(
                    torch.tensor([[1, 2]], device=dev, dtype=torch.int64),
                    step_size=None,
                    projx=False,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                )
                torch.testing.assert_close(
                    y_int,
                    torch.tensor([[2.0, 4.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Integer x_init=100000 + integer time_grid under half default_dtype clamps to >= float32
                class _ZeroFp32(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        return torch.zeros_like(x, dtype=torch.float32)

                prev_dt = torch.get_default_dtype()
                for half_def in (torch.float16, torch.bfloat16):
                    try:
                        torch.set_default_dtype(half_def)
                        y_hd = RiemannianODESolver(
                            Euclidean(),
                            _ZeroFp32(),
                        ).sample(
                            torch.tensor([[100000]], device=dev, dtype=torch.int64),
                            step_size=None,
                            projx=False,
                            time_grid=torch.tensor(
                                [0, 1], device=dev, dtype=torch.int64
                            ),
                        )
                    finally:
                        torch.set_default_dtype(prev_dt)
                    self.assertEqual(y_hd.dtype, torch.float32)
                    self.assertEqual(y_hd.item(), 100000.0)

            with self.subTest(device=dev, case="default_none_cat_x_t_half_model"):

                class _CatXT(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())
                        self.seen_t: list[torch.dtype] = []

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        self.seen_t.append(t.dtype)
                        if x.dtype != t.dtype:
                            raise AssertionError(
                                f"Expected t.dtype == x.dtype, got {t.dtype} vs {x.dtype}"
                            )
                        # Requires x.dtype == t.dtype on strict half-precision models
                        cat = torch.cat([x, t.expand_as(x)], dim=-1)
                        return cat[..., : x.shape[-1]] * 0.0

                for h_dt in (torch.bfloat16, torch.float16):
                    m_cat = _CatXT()
                    y_c = RiemannianODESolver(Euclidean(), m_cat).sample(
                        torch.ones((2, 2), device=dev, dtype=h_dt),
                        step_size=None,
                        method="euler",
                        time_grid=torch.tensor(
                            [0.0, 0.5, 1.0], device=dev, dtype=torch.float32
                        ),
                    )
                    self.assertEqual(y_c.dtype, h_dt)
                    self.assertTrue(all(d == h_dt for d in m_cat.seen_t))
