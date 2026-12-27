# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import numpy as np
import torch
from flow_matching.path import AffineProbPath, GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler, CosineScheduler, VPScheduler
from flow_matching.solver import ODESolver, RiemannianODESolver
from flow_matching.solver.ode_solver import _normalize_single_state_tol
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, Sphere


class _CubicTimeField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.seen_t: list[torch.dtype] = []

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        self.seen_t.append(t.dtype)
        return 3.0 * t * t * torch.ones_like(x)


class _Fp32LinearDoubleOut(ModelWrapper):
    def __init__(self, lin: torch.nn.Linear) -> None:
        super().__init__(lin)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return self.model(torch.cat((x.float(), t.expand_as(x)), dim=-1)).double()


class TestPostMergeV2Polish(unittest.TestCase):
    def test_riemannian_float64_state_uses_float64_step_times(self) -> None:
        """RiemannianODESolver promotes step times to float64 for float64 states (step_size, explicit grid, and preserve_time_dtype=True)."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x0 = torch.zeros((2, 2), device=dev, dtype=torch.float64)
                # 1. Fixed step_size on default float32 time_grid integrates u=3t^2 to exact 1.0 in float64
                field_step = _CubicTimeField()
                sol_step = RiemannianODESolver(Euclidean(), field_step).sample(
                    x0,
                    step_size=1.0 / 30.0,
                    method="rk4",
                    time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=torch.float32),
                )
                self.assertTrue(all(dt == torch.float64 for dt in field_step.seen_t))
                torch.testing.assert_close(
                    sol_step, torch.ones_like(x0), rtol=0.0, atol=1e-13
                )
                # 2. Explicit float32 grid with preserve_time_dtype=True passes float64 t for float64 states
                field_grid = _CubicTimeField()
                sol_grid = RiemannianODESolver(Euclidean(), field_grid).sample(
                    x0,
                    step_size=None,
                    method="rk4",
                    time_grid=torch.tensor(
                        [0.0, 0.5, 1.0], device=dev, dtype=torch.float32
                    ),
                    preserve_time_dtype=True,
                )
                self.assertTrue(all(dt == torch.float64 for dt in field_grid.seen_t))
                torch.testing.assert_close(
                    sol_grid, torch.ones_like(x0), rtol=0.0, atol=1e-13
                )

    def test_ode_single_state_tol_ndarray_tuple_and_nonhalf_preserve_time_dtype(
        self,
    ) -> None:
        """Tuples of 1-D ndarrays normalize to 1-D (N,), and non-half ODESolver casts t to state_dtype when preserve_time_dtype is not True."""
        # 1-D and mixed-rank 1-element ndarray tuples normalize consistently to shape (2,)
        for tup in (
            (np.array([1e-5]), np.array([1.0])),
            (np.array([1e-5]), np.array(1.0)),
            (np.array([[1e-5]]), np.array([1.0])),
        ):
            norm = _normalize_single_state_tol(tup, "atol")
            self.assertEqual(tuple(norm.shape), (2,))
            torch.testing.assert_close(
                norm, torch.tensor([1e-5, 1.0], dtype=torch.float64), rtol=0.0, atol=0.0
            )

        # Non-half FP32 x_init with float64-returning velocity casts t to float32 for preserve_time_dtype in (None, False)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with torch.random.fork_rng(
                devices=[torch.cuda.current_device()] if dev == "cuda" else []
            ):
                if dev == "cuda":
                    torch.cuda.manual_seed(0)
                else:
                    torch.default_generator.manual_seed(0)
                lin = torch.nn.Linear(2, 1).to(device=dev, dtype=torch.float32)
            with torch.no_grad():
                lin.weight.fill_(1.0)
                lin.bias.zero_()
            solver = ODESolver(_Fp32LinearDoubleOut(lin))
            x = torch.ones((1, 1), device=dev, dtype=torch.float32)
            tg32 = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32)
            tg64 = tg32.double()
            for tg in (tg32, tg64):
                for ptd in (None, False):
                    with self.subTest(device=dev, tg_dtype=tg.dtype, ptd=ptd):
                        out = solver.sample(
                            x,
                            None,
                            method="euler",
                            time_grid=tg,
                            preserve_time_dtype=ptd,
                        )
                        self.assertTrue(torch.isfinite(out).all())
                # compute_likelihood with non-half float32 state & float64 time_grid respects preserve_time_dtype=False/None
                for ptd in (None, False):
                    with self.subTest(
                        device=dev, mode="likelihood", tg_dtype=tg.dtype, ptd=ptd
                    ):
                        sol_l, ll = solver.compute_likelihood(
                            x,
                            log_p0=lambda z: -0.5 * z.square().sum(dim=1),
                            step_size=None,
                            method="euler",
                            time_grid=tg.flip(0),
                            exact_divergence=True,
                            preserve_time_dtype=ptd,
                        )
                        self.assertTrue(torch.isfinite(sol_l).all())
                        self.assertTrue(torch.isfinite(ll).all())

    def test_extreme_vp_float64_combine_and_vp_v2t_fp16(self) -> None:
        """Extreme VP epsilon/velocity conversions stay finite & inverse in float32, and VP(0, 60) velocity_to_target stays finite in float16."""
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
                    # Shared FP32 tensor (epsilon is x_t) gives exact 0.0 gradient, and unselected t=inf row isolates grads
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

    def test_geodesic_mixed_rank_preserves_explicit_singleton_event_axis(self) -> None:
        """GeodesicProbPath keeps (B, 1, D) broadcast shape for x_0=(B, 1, D), x_1=(B, D) while preserving (B,) for 1-D x_1."""
        t = torch.tensor([0.25, 0.75], dtype=torch.float64)
        for manifold in (Euclidean(), Sphere()):
            path = GeodesicProbPath(CondOTScheduler(), manifold)
            x0 = manifold.projx(
                torch.tensor(
                    [[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]],
                    dtype=torch.float64,
                )
            )
            x1 = manifold.projx(
                torch.tensor(
                    [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64
                )
            )
            s_fwd = path.sample(x_0=x0, x_1=x1, t=t)
            s_rev = path.sample(x_0=x1, x_1=x0, t=t)
            self.assertEqual(tuple(s_fwd.x_t.shape), (2, 1, 4))
            self.assertEqual(tuple(s_fwd.dx_t.shape), (2, 1, 4))
            self.assertEqual(tuple(s_rev.x_t.shape), (2, 1, 4))
            self.assertEqual(tuple(s_rev.dx_t.shape), (2, 1, 4))

    def test_vp_velocity_to_target_int_time_preserves_half_default_dtype(self) -> None:
        """VP velocity_to_target preserves half output dtype for integer t when default dtype is half."""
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
