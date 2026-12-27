# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import numpy as np
import torch
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CosineScheduler, VPScheduler
from flow_matching.solver import ODESolver, RiemannianODESolver
from flow_matching.solver.ode_solver import _normalize_single_state_tol
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean


class _CubicTimeField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.seen_t: list[torch.dtype] = []

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        self.seen_t.append(t.dtype)
        return 3.0 * t * t * torch.ones_like(x)


class _DoubleOutTimeRecorder(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.seen: list[tuple[torch.dtype, torch.dtype]] = []

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        self.seen.append((x.dtype, t.dtype))
        return (-0.5 * x + torch.sin(3.0 * t + 0.1)).double()


class TestPostMergeV2Polish(unittest.TestCase):
    def test_riemannian_float64_state_uses_float64_step_times(self) -> None:
        """RiemannianODESolver promotes floating grids to float64 for float64 states while preserving exact int64 grid differences."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x0 = torch.zeros((2, 2), device=dev, dtype=torch.float64)
            for ptd in (None, True, False):
                with self.subTest(device=dev, preserve_time_dtype=ptd):
                    field_step = _CubicTimeField()
                    sol_step = RiemannianODESolver(Euclidean(), field_step).sample(
                        x0,
                        step_size=1.0 / 30.0,
                        method="rk4",
                        time_grid=torch.tensor(
                            [0.0, 1.0], device=dev, dtype=torch.float32
                        ),
                        preserve_time_dtype=ptd,
                    )
                    self.assertTrue(
                        all(dt == torch.float64 for dt in field_step.seen_t)
                    )
                    torch.testing.assert_close(
                        sol_step, torch.ones_like(x0), rtol=0.0, atol=1e-13
                    )
                    field_grid = _CubicTimeField()
                    sol_grid = RiemannianODESolver(Euclidean(), field_grid).sample(
                        x0,
                        step_size=None,
                        method="rk4",
                        time_grid=torch.tensor(
                            [0.0, 0.5, 1.0], device=dev, dtype=torch.float32
                        ),
                        preserve_time_dtype=ptd,
                    )
                    self.assertTrue(
                        all(dt == torch.float64 for dt in field_grid.seen_t)
                    )
                    torch.testing.assert_close(
                        sol_grid, torch.ones_like(x0), rtol=0.0, atol=1e-13
                    )

            # Large int64 grids above 2^53 keep exact integer differences instead of collapsing in float64
            class _UnitField(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, **extras: object
                ) -> torch.Tensor:
                    return torch.ones_like(x)

            unit_sol = RiemannianODESolver(Euclidean(), _UnitField())
            for start in (2**53, 2**53 + 1, -(2**53) - 1):
                with self.subTest(device=dev, int64_start=start):
                    tg_int = torch.tensor(
                        [start, start + 1], device=dev, dtype=torch.int64
                    )
                    y_int = unit_sol.sample(
                        torch.zeros((1, 1), device=dev, dtype=torch.float64),
                        step_size=None,
                        method="euler",
                        time_grid=tg_int,
                        return_intermediates=True,
                    )
                    torch.testing.assert_close(
                        y_int,
                        torch.tensor(
                            [[[0.0]], [[1.0]]], device=dev, dtype=torch.float64
                        ),
                        rtol=0.0,
                        atol=0.0,
                    )

    def test_ode_single_state_tol_ndarray_tuple_and_nonhalf_preserve_time_dtype(
        self,
    ) -> None:
        """Same-shape ndarray tolerance tuples keep 1.0.10 (N, 1) shape, mixed-shape give (N,), and non-half ODESolver respects preserve_time_dtype."""
        for tup, expected in (
            ((np.array([1e-5]), np.array([1.0])), [[1e-5], [1.0]]),
            ((np.array([1e-5]), np.array(1.0)), [1e-5, 1.0]),
            ((np.array([[1e-5]]), np.array([1.0])), [1e-5, 1.0]),
        ):
            with self.subTest(shapes=[e.shape for e in tup]):
                torch.testing.assert_close(
                    _normalize_single_state_tol(tup, "atol"),
                    torch.tensor(expected, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

        # Non-half float32 state promoted to float64 by velocity_model:
        # - preserve_time_dtype=False forces state_dtype (float32) on every step;
        # - preserve_time_dtype=None matches live x.dtype (keeps evolving (x @ t).double() working);
        # - preserve_time_dtype=True keeps the integration dtype.
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            x = torch.full((2, 2), 0.5, device=dev, dtype=torch.float32)
            for tg_dtype in (torch.float32, torch.float64):
                tg = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=tg_dtype)
                for method in ("euler", "dopri5"):
                    for ptd in (None, False, True):
                        with self.subTest(
                            device=dev, tg_dtype=tg_dtype, method=method, ptd=ptd
                        ):
                            rec = _DoubleOutTimeRecorder()
                            ODESolver(rec).sample(
                                x,
                                None,
                                method=method,
                                time_grid=tg,
                                preserve_time_dtype=ptd,
                            )
                            self.assertIn(torch.float64, [xd for xd, _ in rec.seen])
                            if ptd is False:
                                self.assertTrue(
                                    all(td == torch.float32 for _, td in rec.seen)
                                )
                            elif ptd is None:
                                self.assertTrue(all(td == xd for xd, td in rec.seen))
            # Evolving matmul (x @ t.reshape(1, 1)).double() keeps working under default preserve_time_dtype=None
            y_ev = ODESolver(lambda x, t: (x @ t.reshape(1, 1)).double()).sample(
                torch.ones((2, 1), device=dev, dtype=torch.float32),
                None,
                method="euler",
                time_grid=torch.tensor(
                    [0.0, 0.5, 1.0], device=dev, dtype=torch.float64
                ),
            )
            torch.testing.assert_close(
                y_ev,
                torch.full((2, 1), 1.25, device=dev, dtype=torch.float32),
                rtol=0.0,
                atol=1e-6,
            )

    def test_extreme_vp_float64_combine_and_vp_v2t_fp16(self) -> None:
        """Extreme VP conversions stay finite & inverse in float32, declining VP avoids diff overflow, and VP(0, 60) v2t stays finite in float16."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            eps = torch.tensor([[0.5, -1.5], [2.0, 0.25]], device=dev)
            t_hi = torch.tensor([0.5, 0.999], device=dev)
            for b, B in ((0.1, 1e40), (0.0, 1e40)):
                with self.subTest(device=dev, beta_min=b, beta_max=B):
                    path = AffineProbPath(VPScheduler(b, B))
                    v = path.epsilon_to_velocity(eps, eps, t_hi)
                    torch.testing.assert_close(
                        v, torch.zeros_like(v), rtol=0.0, atol=0.0
                    )
                    # Shared FP32 tensor gives exact 0.0 gradient in eager mode (and compiled >= 2.2)
                    x_sh = torch.tensor([[1.25]], device=dev, requires_grad=True)
                    v_sh = path.epsilon_to_velocity(
                        x_sh, x_sh, torch.tensor([0.5], device=dev)
                    )
                    (g_sh,) = torch.autograd.grad(v_sh.sum(), (x_sh,))
                    self.assertTrue(torch.equal(g_sh, torch.zeros_like(g_sh)))
                    if dev == "cpu" and b == 0.1:
                        c_e2v = torch.compile(
                            lambda ee, xx, tt: path.epsilon_to_velocity(ee, xx, tt),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        try:
                            out_c212 = c_e2v(eps.clone(), eps, t_hi)
                            self.assertTrue(
                                torch.equal(out_c212, torch.zeros_like(out_c212))
                            )
                            major_minor = tuple(
                                int(p) for p in torch.__version__.split(".")[:2]
                            )
                            if major_minor >= (2, 2):
                                torch._dynamo.reset()
                                x_c = torch.tensor([[1.25]], requires_grad=True)
                                v_c = c_e2v(x_c, x_c, torch.tensor([0.5]))
                                (g_c,) = torch.autograd.grad(v_c.sum(), (x_c,))
                                self.assertTrue(torch.equal(g_c, torch.zeros_like(g_c)))
                        finally:
                            torch._dynamo.reset()
                    for dt_g in (torch.float32, torch.float64):
                        tg = torch.tensor(
                            [0.5, float("inf")],
                            device=dev,
                            dtype=dt_g,
                            requires_grad=True,
                        )
                        xg = torch.tensor(
                            [[1.0, -2.0], [0.5, 1.5]],
                            device=dev,
                            dtype=dt_g,
                            requires_grad=True,
                        )
                        eg = xg.detach().clone().requires_grad_(True)
                        vg = path.epsilon_to_velocity(eg, xg, tg)
                        gx, ge = torch.autograd.grad(vg[0].sum(), (xg, eg))
                        self.assertTrue(torch.equal(gx[1], torch.zeros_like(gx[1])))
                        self.assertTrue(torch.equal(ge[1], torch.zeros_like(ge[1])))
            # Declining extreme VP with opposite-sign 1e308 operands must not overflow x_t - epsilon
            for b_max, exp_val in ((0.5, 5e307), (0.0, 0.0)):
                with self.subTest(device=dev, declining_bmax=b_max):
                    p_dec = AffineProbPath(VPScheduler(1e40, b_max))
                    t_dec = torch.tensor(
                        [0.0, 0.5], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    x_dec = torch.tensor(
                        [[1e308], [1.0]], device=dev, dtype=torch.float64
                    )
                    e_dec = torch.tensor(
                        [[-1e308], [1.0]], device=dev, dtype=torch.float64
                    )
                    v_dec = p_dec.epsilon_to_velocity(e_dec, x_dec, t_dec)
                    torch.testing.assert_close(
                        v_dec[0, 0].item(), exp_val, rtol=1e-12, atol=0.0
                    )
                    (gt_dec,) = torch.autograd.grad(v_dec[1].sum(), (t_dec,))
                    self.assertEqual(gt_dec[0].item(), 0.0)
            with self.subTest(device=dev, beta_min=1e-40, beta_max=1e-40):
                path = AffineProbPath(VPScheduler(1e-40, 1e-40))
                x_t = torch.tensor([[1.0, -2.0], [0.5, 1.5]], device=dev)
                t_sm = torch.tensor([0.999, 1.0 - 2.0**-24], device=dev)
                v = path.epsilon_to_velocity(eps, x_t, t_sm)
                eps_rt = path.velocity_to_epsilon(v, x_t, t_sm)
                torch.testing.assert_close(eps_rt, eps, rtol=1e-5, atol=1e-6)
            # VP(0, 60) velocity_to_target at t=fp16([0.0]) stays finite (~54496) instead of inf
            with self.subTest(device=dev, case="vp_0_60_v2t_fp16"):
                path60 = AffineProbPath(VPScheduler(0.0, 60.0))
                v16 = torch.tensor([[0.5, 0.5]], device=dev, dtype=torch.float16)
                x16 = torch.tensor([[1.0, -2.0]], device=dev, dtype=torch.float16)
                t16 = torch.tensor([0.0], device=dev, dtype=torch.float16)
                out16 = path60.velocity_to_target(v16, x16, t16)
                self.assertEqual(out16.dtype, torch.float16)
                self.assertTrue(torch.isfinite(out16).all())
                ref = 0.5 * math.sinh(15.0) / 15.0
                torch.testing.assert_close(
                    out16.double().cpu(),
                    torch.full((1, 2), ref, dtype=torch.float64),
                    rtol=2e-3,
                    atol=0.0,
                )

    def test_vp_velocity_to_target_int_time_preserves_half_default_dtype(self) -> None:
        """velocity_to_target preserves half output dtype for integer t when default dtype is half."""
        orig = torch.get_default_dtype()
        try:
            for dt in (torch.float16, torch.bfloat16):
                torch.set_default_dtype(dt)
                for sched in (
                    VPScheduler(0.0, 20.0),
                    VPScheduler(0.1, 20.0),
                    CosineScheduler(),
                ):
                    with self.subTest(
                        dtype=dt,
                        sched=type(sched).__name__,
                        beta_min=getattr(sched, "beta_min", None),
                    ):
                        out = AffineProbPath(sched).velocity_to_target(
                            torch.tensor([[0.5, 0.5]], dtype=dt),
                            torch.tensor([[1.0, -2.0]], dtype=dt),
                            torch.tensor([0], dtype=torch.int64),
                        )
                        self.assertEqual(out.dtype, dt)
                        self.assertTrue(torch.isfinite(out).all())
        finally:
            torch.set_default_dtype(orig)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Inductor check")
    def test_extreme_vp_epsilon_to_velocity_cuda_inductor_exact_zero(self) -> None:
        """CUDA Inductor torch.compile keeps exact 0.0 for VP(0.1/0.0, 1e40) when x_t == epsilon."""
        np_state = np.random.get_state()
        try:
            for dt in (torch.float32, torch.float64):
                eps = torch.tensor([[0.5, -1.5], [2.0, 0.25]], device="cuda", dtype=dt)
                t_hi = torch.tensor([0.5, 0.999], device="cuda", dtype=dt)
                for b in (0.1, 0.0):
                    with self.subTest(dtype=dt, beta_min=b):
                        path = AffineProbPath(VPScheduler(b, 1e40))
                        compiled = torch.compile(
                            lambda e, x, t: path.epsilon_to_velocity(e, x, t),
                            backend="inductor",
                            fullgraph=True,
                        )
                        try:
                            out = compiled(eps, eps, t_hi)
                            self.assertTrue(torch.equal(out, torch.zeros_like(out)))
                        finally:
                            torch._dynamo.reset()
        finally:
            np.random.set_state(np_state)


if __name__ == "__main__":
    unittest.main()
