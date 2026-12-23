# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.solver import score_to_velocity, SDESolver, Solver, velocity_to_score
from flow_matching.utils import ModelWrapper
from torch import nn, Tensor


class _AnalyticGaussianFlow(ModelWrapper):
    """Exact marginal velocity & score for X_0 ~ N(0, I), X_1 ~ N(mu1, std1^2 I)."""

    mu1: Tensor

    def __init__(self, mu1: Tensor, std1: float, scheduler: Scheduler) -> None:
        super().__init__(nn.Identity())
        self.register_buffer("mu1", mu1.clone())
        self.std1 = std1
        self.scheduler = scheduler

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        s = self.scheduler(t.to(device=x.device, dtype=x.dtype))
        mu1 = self.mu1.to(device=x.device, dtype=x.dtype)
        a, sig, da, dsig = s.alpha_t, s.sigma_t, s.d_alpha_t, s.d_sigma_t
        mu_t = a * mu1
        var_t = (a * self.std1).square() + sig.square()
        d_var_t = 2.0 * (a * da * (self.std1**2) + sig * dsig)
        return da * mu1 + (0.5 * d_var_t / var_t) * (x - mu_t)

    def exact_score(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        s = self.scheduler(t.to(device=x.device, dtype=x.dtype))
        mu1 = self.mu1.to(device=x.device, dtype=x.dtype)
        mu_t = s.alpha_t * mu1
        var_t = (s.alpha_t * self.std1).square() + s.sigma_t.square()
        return -(x - mu_t) / var_t


class TestSDESolverAndScoreConversions(unittest.TestCase):
    def _devices(self) -> tuple[str, ...]:
        return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

    def test_velocity_score_closed_form_oracle_and_endpoint_stability(self) -> None:
        schedulers = (
            CondOTScheduler(),
            CosineScheduler(),
            PolynomialConvexScheduler(n=2.0),
            PolynomialConvexScheduler(n=0.5),
            LinearVPScheduler(),
            VPScheduler(beta_min=0.1, beta_max=20.0),
        )
        for dev in self._devices():
            mu1 = torch.tensor([1.5, -2.0, 0.75], dtype=torch.float64, device=dev)
            x = torch.tensor(
                [[0.3, -1.1, 2.2], [-0.8, 0.5, -0.4]],
                dtype=torch.float64,
                device=dev,
            )
            t = torch.tensor([0.25, 0.75], dtype=torch.float64, device=dev)
            for sched in schedulers:
                with self.subTest(device=dev, scheduler=type(sched).__name__):
                    flow = _AnalyticGaussianFlow(mu1, std1=0.6, scheduler=sched).to(dev)
                    t_col = t.unsqueeze(-1)
                    u_exact = flow(x, t_col)
                    s_exact = flow.exact_score(x, t_col)

                    s_from_u = velocity_to_score(u_exact, x, t, sched)
                    torch.testing.assert_close(
                        s_from_u, s_exact, rtol=1e-12, atol=1e-12
                    )

                    u_from_s = score_to_velocity(s_exact, x, t, sched)
                    torch.testing.assert_close(
                        u_from_s, u_exact, rtol=1e-12, atol=1e-12
                    )

                    # t=0 source limit & finite autograd (incl. Poly(n=0.5) where d_alpha_0=+inf!).
                    if type(sched) is not VPScheduler:
                        x_req = x.clone().requires_grad_(True)
                        t0 = torch.zeros(
                            2, dtype=torch.float64, device=dev, requires_grad=True
                        )
                        s0 = velocity_to_score(
                            torch.zeros_like(x_req), x_req, t0, sched
                        )
                        torch.testing.assert_close(s0, -x_req, rtol=1e-12, atol=1e-12)
                        gx0, gt0 = torch.autograd.grad(s0.sum(), (x_req, t0))
                        self.assertTrue(torch.isfinite(gx0).all())
                        self.assertFalse(torch.isnan(gt0).any())
                        if not (
                            isinstance(sched, PolynomialConvexScheduler)
                            and sched.n < 1.0
                        ):
                            self.assertTrue(torch.isfinite(gt0).all())
                        torch.testing.assert_close(gx0, -torch.ones_like(x_req))

            # Variance-preserving schedules (LinearVP & VP(beta_min>0)) stay finite at t=1.0
            # AND preserve exact ds/dt at t=0.0 (LinearVP: x=1, u=2 => ds/dt = 2.0)!
            for vp_sched in (
                LinearVPScheduler(),
                VPScheduler(beta_min=0.1, beta_max=20.0),
            ):
                t1 = torch.ones(2, dtype=torch.float64, device=dev, requires_grad=True)
                s1 = velocity_to_score(torch.zeros_like(x), x, t1, vp_sched)
                torch.testing.assert_close(s1, -x, rtol=1e-12, atol=1e-12)
                (gt1,) = torch.autograd.grad(s1.sum(), (t1,))
                torch.testing.assert_close(
                    gt1, torch.zeros_like(t1), rtol=1e-12, atol=1e-12
                )
                u1 = score_to_velocity(-x, x, t1.detach(), vp_sched)
                torch.testing.assert_close(
                    u1, torch.zeros_like(x), rtol=1e-12, atol=1e-12
                )
            t0_lvp = torch.zeros(1, dtype=torch.float64, device=dev, requires_grad=True)
            s0_lvp = velocity_to_score(
                torch.tensor([[2.0]], dtype=torch.float64, device=dev),
                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
                t0_lvp,
                LinearVPScheduler(),
            )
            (gt0_lvp,) = torch.autograd.grad(s0_lvp.sum(), (t0_lvp,))
            torch.testing.assert_close(
                gt0_lvp,
                torch.tensor([2.0], dtype=torch.float64, device=dev),
                rtol=1e-12,
                atol=1e-12,
            )
            # Singular CondOT t=1 row must NOT poison interior row t=0.5 backward gradient!
            t_mix = torch.tensor(
                [0.0, 0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
            )
            s_mix = velocity_to_score(
                torch.full((3, 1), 2.0, dtype=torch.float64, device=dev),
                torch.ones((3, 1), dtype=torch.float64, device=dev),
                t_mix,
                CondOTScheduler(),
            )
            (gt_mix,) = torch.autograd.grad(s_mix[1].sum(), (t_mix,))
            torch.testing.assert_close(
                gt_mix,
                torch.tensor([0.0, 4.0, 0.0], dtype=torch.float64, device=dev),
                rtol=1e-12,
                atol=1e-12,
            )
            # PolynomialConvex(1.0) at t=0 matches CondOT exact ds/dt = 1.0 in reverse & JVP!
            t_p1 = torch.zeros(
                (1,), dtype=torch.float64, device=dev, requires_grad=True
            )
            s_p1 = velocity_to_score(
                torch.full((1, 1), 2.0, dtype=torch.float64, device=dev),
                torch.ones((1, 1), dtype=torch.float64, device=dev),
                t_p1,
                PolynomialConvexScheduler(n=1.0),
            )
            (gt_p1,) = torch.autograd.grad(s_p1.sum(), (t_p1,))
            self.assertAlmostEqual(float(gt_p1.item()), 1.0, delta=1e-12)
            jvp_p1 = torch.func.jvp(
                lambda tt: velocity_to_score(
                    torch.full((1, 1), 2.0, dtype=torch.float64, device=dev),
                    torch.ones((1, 1), dtype=torch.float64, device=dev),
                    tt,
                    PolynomialConvexScheduler(n=1.0),
                ).sum(),
                (torch.zeros((1,), dtype=torch.float64, device=dev),),
                (torch.ones((1,), dtype=torch.float64, device=dev),),
            )
            self.assertAlmostEqual(float(jvp_p1[1].item()), 1.0, delta=1e-12)
            # PolynomialConvex(2.0) at t=0 has exact ds/dt = u / n = 1.0;
            # PolynomialConvex(0.5) on t=[0, 0.5, 1] isolates interior y[1] grad cleanly!
            t_p2 = torch.tensor(
                [0.0, 0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
            )
            s_p2 = velocity_to_score(
                torch.full((3, 1), 2.0, dtype=torch.float64, device=dev),
                torch.ones((3, 1), dtype=torch.float64, device=dev),
                t_p2,
                PolynomialConvexScheduler(n=2.0),
            )
            (gt_p2_0,) = torch.autograd.grad(s_p2[0].sum(), (t_p2,))
            torch.testing.assert_close(
                gt_p2_0,
                torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=dev),
                rtol=1e-12,
                atol=1e-12,
            )
            t_p05 = torch.tensor(
                [0.0, 0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
            )
            s_p05 = velocity_to_score(
                torch.full((3, 1), 2.0, dtype=torch.float64, device=dev),
                torch.ones((3, 1), dtype=torch.float64, device=dev),
                t_p05,
                PolynomialConvexScheduler(n=0.5),
            )
            (gt_p05_1,) = torch.autograd.grad(s_p05[1].sum(), (t_p05,))
            self.assertEqual(gt_p05_1[0].item(), 0.0)
            self.assertTrue(torch.isfinite(gt_p05_1[1]))
            self.assertEqual(gt_p05_1[2].item(), 0.0)
            # PolynomialConvex(0.25) at interior FP32 t = nextafter(1, 0) stays finite via -expm1(n*log1p(t-1))!
            t_near1 = torch.nextafter(
                torch.tensor([1.0], dtype=torch.float32, device=dev),
                torch.tensor([0.0], dtype=torch.float32, device=dev),
            )
            s_near1 = velocity_to_score(
                torch.tensor([[2.0]], dtype=torch.float32, device=dev),
                torch.tensor([[1.0]], dtype=torch.float32, device=dev),
                t_near1,
                PolynomialConvexScheduler(n=0.25),
            )
            self.assertTrue(torch.isfinite(s_near1).all())
            expected_near1 = (float(t_near1.item()) * 8.0 - 1.0) / (
                -math.expm1(0.25 * math.log1p(float(t_near1.item()) - 1.0))
            )
            self.assertAlmostEqual(
                float(s_near1.item()), expected_near1, delta=1e-4 * expected_near1
            )
            # Tiny n=1e-8 at t=0.5 stays finite via -expm1(n*log(t)) (no t^n -> 1 collapse)!
            s_tiny_n = velocity_to_score(
                torch.zeros((1, 1), dtype=torch.float32, device=dev),
                torch.ones((1, 1), dtype=torch.float32, device=dev),
                torch.tensor([0.5], dtype=torch.float32, device=dev),
                PolynomialConvexScheduler(n=1e-8),
            )
            expected_tiny_n = -1.0 / (-math.expm1(1e-8 * math.log(0.5)))
            self.assertAlmostEqual(
                float(s_tiny_n.item()),
                expected_tiny_n,
                delta=1e-4 * abs(expected_tiny_n),
            )
            # Small-power score_to_velocity avoids (x + s) cancellation at small t!
            u_small1 = score_to_velocity(
                torch.tensor([[-1.0]], dtype=torch.float32, device=dev),
                torch.tensor([[1.0]], dtype=torch.float32, device=dev),
                torch.tensor([2.0**-26], dtype=torch.float32, device=dev),
                PolynomialConvexScheduler(n=1.0),
            )
            self.assertAlmostEqual(float(u_small1.item()), 1.0, delta=1e-6)
            u_small2 = score_to_velocity(
                torch.tensor([[-1.0]], dtype=torch.float32, device=dev),
                torch.tensor([[1.0]], dtype=torch.float32, device=dev),
                torch.tensor([2.0**-15], dtype=torch.float32, device=dev),
                PolynomialConvexScheduler(n=2.0),
            )
            self.assertAlmostEqual(float(u_small2.item()), 2.0**-14, delta=1e-9)
            # score_to_velocity isolates singular t=0 row so interior u[1] grad w.r.t. shared weight is exact!
            for s_iso in (
                CondOTScheduler(),
                LinearVPScheduler(),
                PolynomialConvexScheduler(n=0.5),
                PolynomialConvexScheduler(n=2.0),
            ):
                w_iso = torch.tensor(
                    1.0, dtype=torch.float64, device=dev, requires_grad=True
                )
                x_iso = torch.ones((2, 1), dtype=torch.float64, device=dev)
                t_iso = torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev)
                u_iso = score_to_velocity(-w_iso * x_iso, x_iso, t_iso, s_iso)
                (gw_iso,) = torch.autograd.grad(u_iso[1].sum(), (w_iso,))
                u_ref = score_to_velocity(
                    -w_iso * x_iso[1:], x_iso[1:], t_iso[1:], s_iso
                )
                (gw_ref,) = torch.autograd.grad(u_ref.sum(), (w_iso,))
                torch.testing.assert_close(gw_iso, gw_ref, rtol=1e-12, atol=1e-12)

            # Excess trailing singleton dim on t squeezes cleanly instead of expanding output!
            t_extra = torch.tensor([[0.5], [0.5]], dtype=torch.float64, device=dev)
            x_1d = torch.tensor([1.0, 2.0], dtype=torch.float64, device=dev)
            s_1d = velocity_to_score(
                torch.zeros_like(x_1d), x_1d, t_extra, CondOTScheduler()
            )
            self.assertEqual(s_1d.shape, (2,))

    def test_sde_fokker_planck_marginal_invariance_euler_and_heun(self) -> None:
        for dev in self._devices():
            mu1 = torch.tensor([2.0, -1.5], dtype=torch.float64, device=dev)
            std1 = 0.5
            sched = CondOTScheduler()
            flow = _AnalyticGaussianFlow(mu1, std1=std1, scheduler=sched).to(dev)

            for method, g_sched in (
                ("euler_maruyama", lambda t: 0.6 * (1.0 - t)),
                ("heun", lambda t: 0.6 * (1.0 - t)),
                ("heun", 0.3),
            ):
                with self.subTest(device=dev, method=method, g=str(g_sched)):
                    gen = torch.Generator(device=dev).manual_seed(2026)
                    x0 = torch.randn(
                        (16000, 2), generator=gen, device=dev, dtype=torch.float64
                    )
                    solver = SDESolver(velocity_model=flow, scheduler=sched)
                    self.assertIsInstance(solver, Solver)
                    t_end = 1.0 if callable(g_sched) else 0.99
                    grid = torch.linspace(
                        0.0, t_end, 41, device=dev, dtype=torch.float64
                    )
                    x_end = solver.sample(
                        x_init=x0,
                        step_size=None,
                        method=method,
                        diffusion_coeff=g_sched,
                        time_grid=grid,
                        generator=gen,
                    )
                    self.assertTrue(torch.isfinite(x_end).all())
                    expected_mean = t_end * mu1
                    expected_var = (t_end * std1) ** 2 + (1.0 - t_end) ** 2
                    torch.testing.assert_close(
                        x_end.mean(dim=0), expected_mean, rtol=0.0, atol=0.05
                    )
                    torch.testing.assert_close(
                        x_end.var(dim=0),
                        torch.full((2,), expected_var, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=0.04,
                    )

            # LinearVP & VP(0.1, 20) stationary N(0, I) Heun SDE all the way to t=1.0 with g=1.0!
            for vp_sched in (
                LinearVPScheduler(),
                VPScheduler(beta_min=0.1, beta_max=20.0),
            ):
                gen = torch.Generator(device=dev).manual_seed(88)
                x0 = torch.randn(
                    (4000, 2), generator=gen, device=dev, dtype=torch.float64
                )
                vp_solver = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    scheduler=vp_sched,
                )
                x1 = vp_solver.sample(
                    x_init=x0,
                    step_size=0.05,
                    method="heun",
                    diffusion_coeff=1.0,
                    generator=gen,
                )
                self.assertTrue(torch.isfinite(x1).all())
                torch.testing.assert_close(
                    x1.mean(dim=0),
                    torch.zeros(2, dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=0.08,
                )
                torch.testing.assert_close(
                    x1.var(dim=0),
                    torch.ones(2, dtype=torch.float64, device=dev),
                    rtol=0.0,
                    atol=0.1,
                )

    def test_deterministic_zero_diffusion_state_dict_and_batch_diffusion(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. No duplicate state_dict keys when velocity_model/score_model are nn.Modules!
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(101)
                    vel_mod = ModelWrapper(nn.Linear(2, 2)).to(dev)
                    score_mod = ModelWrapper(nn.Linear(2, 2)).to(dev)
                s_mod = SDESolver(velocity_model=vel_mod, score_model=score_mod)
                sd_keys = list(s_mod.state_dict().keys())
                self.assertEqual(
                    set(sd_keys),
                    {
                        "velocity_model.model.weight",
                        "velocity_model.model.bias",
                        "score_model.model.weight",
                        "score_model.model.bias",
                    },
                )

                # 2. Deterministic Euler & Heun at g=0 consume zero RNG & match analytic exp(0.5)*x0.
                x0 = torch.tensor(
                    [[0.5, -0.5], [-1.0, 1.5]], dtype=torch.float64, device=dev
                )
                lin_solver = SDESolver(velocity_model=lambda x, t, **kw: 0.5 * x)
                t_grid_lin = torch.linspace(
                    0.0, 1.0, 101, device=dev, dtype=torch.float64
                )
                y_euler = lin_solver.sample(
                    x_init=x0,
                    step_size=None,
                    method="euler_maruyama",
                    diffusion_coeff=0.0,
                    time_grid=t_grid_lin,
                )
                y_heun = lin_solver.sample(
                    x_init=x0,
                    step_size=None,
                    method="heun",
                    diffusion_coeff=0.0,
                    time_grid=t_grid_lin,
                )
                torch.testing.assert_close(
                    y_euler, x0 * math.exp(0.5), rtol=1e-2, atol=1e-2
                )
                torch.testing.assert_close(
                    y_heun, x0 * math.exp(0.5), rtol=1e-4, atol=1e-4
                )

                # 3. Non-scalar batch diffusion_coeff (B,) aligns along batch dim 0 (NOT feature dim)!
                zero_solver = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=lambda x, t, **kw: torch.zeros_like(x),
                )
                g_row = torch.tensor([0.0, 1.0], dtype=torch.float64, device=dev)
                for shape in ((2, 2), (2, 3)):
                    gen = torch.Generator(device=dev).manual_seed(42)
                    y_batch_g = zero_solver.sample(
                        x_init=torch.zeros(shape, dtype=torch.float64, device=dev),
                        step_size=None,
                        method="euler_maruyama",
                        diffusion_coeff=lambda t: g_row,
                        time_grid=torch.tensor(
                            [0.0, 0.5, 1.0], dtype=torch.float64, device=dev
                        ),
                        generator=gen,
                    )
                    self.assertEqual(y_batch_g.shape, shape)
                    # Row 0 has g=0.0 so it MUST remain exact zeros!
                    self.assertTrue(
                        torch.equal(
                            y_batch_g[0],
                            torch.zeros(shape[1], dtype=torch.float64, device=dev),
                        )
                    )
                    self.assertGreater(y_batch_g[1].abs().sum().item(), 0.0)

                # 4. Fixed step_size on float32 grid [0, 0.3, 0.6, 0.9, 1.0] has ZERO duplicate dt=0 steps!
                seen_t: list[float] = []

                def _counting_vel(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    seen_t.append(float(t.item()))
                    return torch.zeros_like(x)

                c_solver = SDESolver(velocity_model=_counting_vel)
                req_f32 = torch.tensor(
                    [0.0, 0.3, 0.6, 0.9, 1.0], dtype=torch.float32, device=dev
                )
                traj_f32 = c_solver.sample(
                    x_init=torch.zeros(2, 2, dtype=torch.float32, device=dev),
                    step_size=0.1,
                    method="euler_maruyama",
                    diffusion_coeff=0.0,
                    time_grid=req_f32,
                    return_intermediates=True,
                )
                self.assertEqual(traj_f32.shape, (5, 2, 2))
                self.assertTrue(
                    all(seen_t[i + 1] > seen_t[i] for i in range(len(seen_t) - 1))
                )

                # 5. CondOT with constant OR callable g(1) > 0 at singular t = 1.0 fails FAST (0 velocity calls)!
                n_calls = 0

                def _fail_fast_vel(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    nonlocal n_calls
                    n_calls += 1
                    return 2.0 * x

                condot_solver = SDESolver(
                    velocity_model=_fail_fast_vel,
                    scheduler=CondOTScheduler(),
                )
                for diff_arg in (0.3, lambda t: 0.3 * torch.ones_like(t)):
                    with self.assertRaisesRegex(ValueError, "singular"):
                        condot_solver.sample(
                            x_init=torch.ones(2, 2, device=dev),
                            step_size=0.01,
                            method="heun",
                            diffusion_coeff=diff_arg,
                            time_grid=torch.tensor([0.0, 1.0], device=dev),
                            generator=torch.Generator(device=dev).manual_seed(5),
                        )
                self.assertEqual(n_calls, 0)

                # 6. Single-step hand-computed oracles killing all 5 SDE + 7 polynomial/endpoint mutants!
                m1 = torch.tensor([2.0, -1.0], dtype=torch.float64, device=dev)
                v1, n_p = 0.25, 2.0

                def _p_coef(t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
                    a = t.pow(n_p)
                    da = n_p * t.pow(n_p - 1.0)
                    return a, 1.0 - a, da, -da

                def _p_vel(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    a, s, da, ds = _p_coef(t)
                    return da * m1 + (a * da * v1 + s * ds) / (a * a * v1 + s * s) * (
                        x - a * m1
                    )

                def _p_score(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    a, s, _, _ = _p_coef(t)
                    return -(x - a * m1) / (a * a * v1 + s * s)

                x0_m = torch.tensor(
                    [[0.3, -1.1], [-0.8, 0.5]], dtype=torch.float64, device=dev
                )
                t0_m, t1_m, g_m = 0.4, 0.5, 0.7
                T0 = torch.tensor(t0_m, dtype=torch.float64, device=dev)
                T1 = torch.tensor(t1_m, dtype=torch.float64, device=dev)
                dt_m = t1_m - t0_m
                eps_m = torch.randn(
                    x0_m.shape,
                    generator=torch.Generator(device=dev).manual_seed(9),
                    dtype=torch.float64,
                    device=dev,
                )
                # (a) Polynomial Euler-Maruyama drift branch matches exact hand formula!
                exp_poly = (
                    x0_m
                    + dt_m * (_p_vel(x0_m, T0) + 0.5 * g_m * g_m * _p_score(x0_m, T0))
                    + g_m * math.sqrt(dt_m) * eps_m
                )
                poly_solver = SDESolver(
                    _p_vel, scheduler=PolynomialConvexScheduler(n=n_p)
                )
                out_poly = poly_solver.sample(
                    x0_m,
                    None,
                    diffusion_coeff=g_m,
                    time_grid=torch.tensor(
                        [t0_m, t1_m], dtype=torch.float64, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(9),
                )
                torch.testing.assert_close(out_poly, exp_poly, rtol=0.0, atol=1e-12)
                # (b) Explicit score_model drift sign + noise scaling + Heun time-varying g_rms oracle!
                score_solver = SDESolver(_p_vel, score_model=_p_score)
                g_fn = lambda tt: 0.4 + 1.2 * tt  # noqa: E731
                g0_v, g1_v = g_fn(T0), g_fn(T1)
                b0_h = _p_vel(x0_m, T0) + 0.5 * g0_v * g0_v * _p_score(x0_m, T0)
                x_pred_h = x0_m + dt_m * b0_h + g0_v * math.sqrt(dt_m) * eps_m
                b1_h = _p_vel(x_pred_h, T1) + 0.5 * g1_v * g1_v * _p_score(x_pred_h, T1)
                g_rms_h = torch.sqrt(0.5 * (g0_v * g0_v + g1_v * g1_v))
                exp_heun = (
                    x0_m
                    + 0.5 * dt_m * (b0_h + b1_h)
                    + g_rms_h * math.sqrt(dt_m) * eps_m
                )
                out_heun = score_solver.sample(
                    x0_m,
                    None,
                    method="heun",
                    diffusion_coeff=g_fn,
                    time_grid=torch.tensor(
                        [t0_m, t1_m], dtype=torch.float64, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(9),
                )
                torch.testing.assert_close(out_heun, exp_heun, rtol=0.0, atol=1e-12)
                # (c) Source t=0 step on CosineScheduler (needs_source branch, alpha_0=0, d_alpha_0=0)!
                cos_solver = SDESolver(
                    lambda x, t, **kw: torch.ones_like(x),
                    scheduler=CosineScheduler(),
                )
                out_cos0 = cos_solver.sample(
                    x0_m,
                    None,
                    method="euler_maruyama",
                    diffusion_coeff=g_m,
                    time_grid=torch.tensor([0.0, 0.1], dtype=torch.float64, device=dev),
                    generator=torch.Generator(device=dev).manual_seed(9),
                )
                exp_cos0 = (
                    x0_m
                    + 0.1 * (torch.ones_like(x0_m) + 0.5 * g_m * g_m * (-x0_m))
                    + g_m * math.sqrt(0.1) * eps_m
                )
                torch.testing.assert_close(out_cos0, exp_cos0, rtol=0.0, atol=1e-12)
                # (d) Singular polynomial endpoint with g(1) > 0 fails loud!
                with self.assertRaisesRegex(ValueError, "singular"):
                    poly_solver.sample(
                        x0_m,
                        None,
                        method="heun",
                        diffusion_coeff=g_m,
                        time_grid=torch.tensor(
                            [0.5, 1.0], dtype=torch.float64, device=dev
                        ),
                        generator=torch.Generator(device=dev).manual_seed(9),
                    )
                # (e) Undefined endpoints return NaN (not masked t=0.5 value)!
                ones2 = torch.ones((2, 1), dtype=torch.float64, device=dev)
                for s_chk in (CondOTScheduler(), PolynomialConvexScheduler(n=n_p)):
                    sc = velocity_to_score(
                        2.0 * ones2,
                        ones2,
                        torch.tensor([0.5, 1.0], dtype=torch.float64, device=dev),
                        s_chk,
                    )
                    self.assertTrue(torch.isnan(sc[1]).all())
                    vv = score_to_velocity(
                        -ones2,
                        ones2,
                        torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev),
                        s_chk,
                    )
                    self.assertTrue(torch.isnan(vv[0]).all())
                # (f) CondOT Euler-Maruyama d x_end / d t0 at t0=0 matches t0=1e-12 continuously!
                const5_solver = SDESolver(
                    lambda x, t, **kw: torch.full_like(x, 5.0),
                    scheduler=CondOTScheduler(),
                )
                grads_t0: list[float] = []
                for t0_start in (0.0, 1e-12):
                    tg_c = torch.tensor(
                        [t0_start, 0.1],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    x_end_c = const5_solver.sample(
                        torch.full((1, 1), 2.0, dtype=torch.float64, device=dev),
                        None,
                        method="euler_maruyama",
                        diffusion_coeff=1.0,
                        time_grid=tg_c,
                        enable_grad=True,
                        generator=torch.Generator(device=dev).manual_seed(0),
                    )
                    (gt_c,) = torch.autograd.grad(x_end_c.sum(), (tg_c,))
                    grads_t0.append(float(gt_c[0].item()))
                self.assertAlmostEqual(grads_t0[0], grads_t0[1], delta=1e-6)

                # (g) CondOT & Poly(1) exact cancellation-free parity at small t (2^-26 FP32, 2^-55 FP64),
                #     near t=1 (u == x == 3 at nextafter(1,0)), and mixed FP32 state + FP64 t=1-2^-27!
                for sched_c1 in (CondOTScheduler(), PolynomialConvexScheduler(n=1.0)):
                    x3_32 = torch.full((1, 1), 3.0, dtype=torch.float32, device=dev)
                    u_small_c = score_to_velocity(
                        -x3_32,
                        x3_32,
                        torch.tensor([2.0**-26], dtype=torch.float32, device=dev),
                        sched_c1,
                    )
                    self.assertAlmostEqual(float(u_small_c.item()), 3.0, delta=1e-6)
                    x1_64 = torch.ones((1, 1), dtype=torch.float64, device=dev)
                    u_small_64 = score_to_velocity(
                        -x1_64,
                        x1_64,
                        torch.tensor([2.0**-55], dtype=torch.float64, device=dev),
                        sched_c1,
                    )
                    self.assertAlmostEqual(float(u_small_64.item()), 1.0, delta=1e-12)
                    t_na = torch.nextafter(
                        torch.ones((1,), dtype=torch.float32, device=dev),
                        torch.zeros((1,), dtype=torch.float32, device=dev),
                    ).requires_grad_(True)
                    s_na = velocity_to_score(x3_32, x3_32, t_na, sched_c1)
                    (gt_na,) = torch.autograd.grad(s_na.sum(), (t_na,))
                    self.assertAlmostEqual(float(s_na.item()), -3.0, delta=1e-6)
                    self.assertAlmostEqual(float(gt_na.item()), 0.0, delta=1e-6)
                    # Mixed FP32 x + FP64 t = 1 - 2^-27 preserves FP64 time precision (no NaN)!
                    s_mix = velocity_to_score(
                        x3_32,
                        x3_32,
                        torch.tensor([1.0 - 2.0**-27], dtype=torch.float64, device=dev),
                        sched_c1,
                    )
                    self.assertAlmostEqual(float(s_mix.item()), -3.0, delta=1e-6)

                # (h) Default preserve_time_dtype=False preserves x.dtype when concatenating (x, t) for
                #     bf16/fp16/fp32 (using real nn.Linear where CPU/CUDA kernels exist, and elementwise
                #     weighted sum + explicit cat dtype assertion on CPU float16 for PyTorch 2.1.2!),
                #     while preserve_time_dtype=True keeps FP32 t precision for bf16/fp16 near t = 1!
                all_cuda = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                for st_dt, tg_dt in (
                    (torch.bfloat16, torch.float32),
                    (torch.float16, torch.float32),
                    (torch.float32, torch.float64),
                ):
                    if dev == "cpu" and st_dt == torch.float16:
                        w_fp16 = torch.ones((3, 2), device=dev, dtype=st_dt) * 0.25

                        def _cat_fn(
                            x: Tensor,
                            t: Tensor,
                            _w: Tensor = w_fp16,
                            _dt: torch.dtype = st_dt,
                            **kw: object,
                        ) -> Tensor:
                            cat = torch.cat(
                                (x, t.reshape(-1, 1).expand(x.shape[0], 1)), dim=-1
                            )
                            self.assertEqual(cat.dtype, _dt)
                            return (cat.unsqueeze(-1) * _w.unsqueeze(0)).sum(dim=-2)

                        s_cat = SDESolver(velocity_model=_cat_fn, score_model=_cat_fn)
                    else:
                        with torch.random.fork_rng(devices=all_cuda):
                            torch.manual_seed(0)
                            lin = nn.Linear(3, 2, device=dev, dtype=st_dt)

                        def _lin_fn(
                            x: Tensor,
                            t: Tensor,
                            _l: nn.Linear = lin,
                            _dt: torch.dtype = st_dt,
                            **kw: object,
                        ) -> Tensor:
                            cat = torch.cat(
                                (x, t.reshape(-1, 1).expand(x.shape[0], 1)), dim=-1
                            )
                            self.assertEqual(cat.dtype, _dt)
                            return _l(cat)

                        s_cat = SDESolver(velocity_model=_lin_fn, score_model=_lin_fn)
                    out_cat = s_cat.sample(
                        torch.ones((3, 2), dtype=st_dt, device=dev),
                        step_size=None,
                        method="heun",
                        diffusion_coeff=0.1,
                        time_grid=torch.tensor([0.125, 0.5], dtype=tg_dt, device=dev),
                        generator=torch.Generator(device=dev).manual_seed(0),
                    )
                    self.assertEqual(out_cat.dtype, st_dt)
                    self.assertTrue(torch.isfinite(out_cat).all())

                for lo_dt, delta_t in (
                    (torch.bfloat16, 2.0**-10),
                    (torch.float16, 2.0**-13),
                ):
                    lo_solver = SDESolver(
                        velocity_model=lambda x, t, **kw: (1.0 - x) / (1.0 - t)
                    )
                    out_lo_t = lo_solver.sample(
                        torch.zeros((1, 1), dtype=lo_dt, device=dev),
                        step_size=None,
                        method="euler_maruyama",
                        diffusion_coeff=0.0,
                        time_grid=torch.tensor(
                            [1.0 - delta_t, 1.0], dtype=torch.float32, device=dev
                        ),
                        preserve_time_dtype=True,
                    )
                    self.assertEqual(out_lo_t.dtype, lo_dt)
                    self.assertAlmostEqual(float(out_lo_t.item()), 1.0, delta=1e-2)

                # (h2) Large-magnitude CondOT/Poly(1) velocity_to_score avoids BOTH t=0 overflow
                #      (x=0.65*max, u=-x, t=0) AND t=0.75 quotient overflow (x=0.55*max, u=1.7*x)!
                for dt_ov in (torch.float32, torch.float64):
                    x_big = torch.full(
                        (1, 1), 0.65 * torch.finfo(dt_ov).max, dtype=dt_ov, device=dev
                    )
                    x_hi = torch.full(
                        (1, 1), 0.55 * torch.finfo(dt_ov).max, dtype=dt_ov, device=dev
                    )
                    u_hi = 1.7 * x_hi
                    t_hi = torch.tensor([0.75], dtype=dt_ov, device=dev)
                    ref_hi = 1.1 * x_hi
                    for sched_ov in (
                        CondOTScheduler(),
                        PolynomialConvexScheduler(n=1.0),
                    ):
                        s_ov = velocity_to_score(
                            -x_big,
                            x_big,
                            torch.zeros((1,), dtype=dt_ov, device=dev),
                            sched_ov,
                        )
                        torch.testing.assert_close(s_ov, -x_big, rtol=1e-6, atol=0.0)
                        s_hi = velocity_to_score(u_hi, x_hi, t_hi, sched_ov)
                        self.assertTrue(torch.isfinite(s_hi).all())
                        torch.testing.assert_close(s_hi, ref_hi, rtol=1e-5, atol=0.0)

                # (h2b) VPScheduler(0.1, 2000) FP32 safe surrogate avoids NaN grads on finite rows!
                vp_big = VPScheduler(beta_min=0.1, beta_max=2000.0)
                x_vp = torch.ones(
                    (2, 1), dtype=torch.float32, device=dev, requires_grad=True
                )
                u_vp = torch.zeros_like(x_vp)
                t_vp = torch.tensor([0.99, 0.995], dtype=torch.float32, device=dev)
                (g_vp,) = torch.autograd.grad(
                    velocity_to_score(u_vp, x_vp, t_vp, vp_big).sum(), (x_vp,)
                )
                self.assertTrue(torch.isfinite(g_vp).all())

                # (h3) Non-tensor time_grid raises TypeError (not AttributeError)!
                with self.assertRaises(TypeError):
                    condot_solver.sample(
                        torch.zeros((2, 1), device=dev),
                        step_size=None,
                        time_grid=[0.0, 1.0],  # type: ignore[arg-type]
                    )
                with self.assertRaises(TypeError):
                    condot_solver.sample(
                        torch.zeros((2, 1), device=dev),
                        step_size=None,
                        preserve_time_dtype=1,  # type: ignore[arg-type]
                    )

                # (i) Velocity / score shape mismatch raises ValueError (no silent (B,1)+(B,)->(B,B))!
                bad_v_solver = SDESolver(
                    velocity_model=lambda x, t, **kw: x[:, 0] + 1.0
                )
                with self.assertRaisesRegex(ValueError, "velocity_model"):
                    bad_v_solver.sample(
                        torch.zeros((2, 1), device=dev),
                        step_size=None,
                        diffusion_coeff=0.0,
                    )
                bad_s_solver = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=lambda x, t, **kw: x[:, 0],
                )
                with self.assertRaisesRegex(ValueError, "score_model"):
                    bad_s_solver.sample(
                        torch.zeros((2, 1), device=dev),
                        step_size=None,
                        diffusion_coeff=0.2,
                        generator=torch.Generator(device=dev).manual_seed(1),
                    )

                # (j) Explicit singular score_model=-x/(1-t) with g(t)=1-t under enable_grad=True skips
                #     score_model at g(1)==0 -> exact grad_x=0.75 (NOT NaN)!
                x_sg = torch.ones(
                    (2, 1), dtype=torch.float64, device=dev, requires_grad=True
                )
                sg_solver = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=lambda x, t, **kw: -x / (1.0 - t),
                )
                out_sg = sg_solver.sample(
                    x_sg,
                    step_size=None,
                    method="heun",
                    diffusion_coeff=lambda t: 1.0 - t,
                    time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64, device=dev),
                    enable_grad=True,
                    generator=torch.Generator(device=dev).manual_seed(0),
                )
                (gx_sg,) = torch.autograd.grad(out_sg.sum(), (x_sg,))
                torch.testing.assert_close(
                    gx_sg, torch.full_like(x_sg, 0.75), rtol=1e-12, atol=1e-12
                )

                # (k) Multi-interval callable diffusion_coeff(t) is evaluated EXACTLY ONCE per grid point!
                g_seen: list[float] = []

                def _track_g(t: Tensor) -> Tensor:
                    g_seen.append(float(t.item()))
                    return 1.0 - t

                SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    scheduler=CondOTScheduler(),
                ).sample(
                    torch.zeros((2, 1), dtype=torch.float64, device=dev),
                    step_size=None,
                    method="heun",
                    diffusion_coeff=_track_g,
                    time_grid=torch.tensor(
                        [0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(0),
                )
                self.assertEqual(g_seen, [0.0, 0.25, 0.5, 0.75, 1.0])

                # (k2) Zero CUDA syncs for constant g > 0 + explicit score_model + enable_grad=True!
                if dev == "cuda":
                    sync_score_solver = SDESolver(
                        velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                        score_model=lambda x, t, **kw: -x,
                    )
                    x_sync = torch.ones((4, 2), device="cuda", requires_grad=True)
                    gen_sync = torch.Generator(device="cuda").manual_seed(4)
                    for m_sync in ("euler_maruyama", "heun"):
                        _ = sync_score_solver.sample(
                            x_sync,
                            step_size=None,
                            method=m_sync,
                            diffusion_coeff=0.1,
                            enable_grad=True,
                            generator=gen_sync,
                        )
                    torch.cuda.synchronize()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        for m_sync in ("euler_maruyama", "heun"):
                            _ = sync_score_solver.sample(
                                x_sync,
                                step_size=None,
                                method=m_sync,
                                diffusion_coeff=0.1,
                                enable_grad=True,
                                generator=gen_sync,
                            )
                    finally:
                        torch.cuda.set_sync_debug_mode(0)

                # (l) Extreme tiny (1e-24), huge (2e19), and near-finfo.max (0.8*finfo.max) diffusion!
                z_s = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=lambda x, t, **kw: torch.zeros_like(x),
                )
                out_tiny_g = z_s.sample(
                    torch.zeros((2, 1), dtype=torch.float32, device=dev),
                    step_size=None,
                    method="heun",
                    diffusion_coeff=1e-24,
                    time_grid=torch.tensor([0.0, 0.5], dtype=torch.float32, device=dev),
                    generator=torch.Generator(device=dev).manual_seed(2),
                )
                self.assertGreater(out_tiny_g.abs().max().item(), 0.0)
                for big_g in (2e19, 0.8 * torch.finfo(torch.float32).max):
                    out_huge_g = z_s.sample(
                        torch.zeros((2, 1), dtype=torch.float32, device=dev),
                        step_size=None,
                        method="heun",
                        diffusion_coeff=big_g,
                        time_grid=torch.tensor(
                            [0.0, 0.01], dtype=torch.float32, device=dev
                        ),
                        generator=torch.Generator(device=dev).manual_seed(2),
                    )
                    self.assertTrue(torch.isfinite(out_huge_g).all())

    def test_enable_grad_inside_no_grad_compile_fp16_and_zero_cuda_syncs(self) -> None:
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        try:
            for dev in self._devices():
                with self.subTest(device=dev):
                    param = nn.Parameter(torch.tensor(0.5, device=dev))
                    g_param = nn.Parameter(torch.tensor(0.0, device=dev))
                    solver = SDESolver(
                        velocity_model=lambda x, t, **kw: param * x,
                        scheduler=CondOTScheduler(),
                    )
                    x0 = torch.tensor([[1.0, -2.0]], device=dev, requires_grad=True)
                    # Trainable CPU time_grid works with BOTH step_size=None AND step_size=0.25 under outer no_grad!
                    for ss in (None, 0.25):
                        t_grid = torch.tensor([0.0, 0.5, 0.9], requires_grad=True)
                        with torch.no_grad():
                            g = torch.Generator(device=dev).manual_seed(7)
                            traj = solver.sample(
                                x_init=x0,
                                step_size=ss,
                                method="heun",
                                diffusion_coeff=lambda t: g_param.abs() * (1.0 - t),
                                time_grid=t_grid,
                                return_intermediates=True,
                                enable_grad=True,
                                generator=g,
                            )
                        self.assertTrue(traj.requires_grad)
                        gx, gp, gg, gt = torch.autograd.grad(
                            traj[-1].square().sum(), (x0, param, g_param, t_grid)
                        )
                        # Note: g_param=0.0 tests double-where g_rms sqrt(0) finite gradient!
                        self.assertTrue(
                            torch.isfinite(gx).all()
                            and torch.isfinite(gp).all()
                            and torch.isfinite(gg).all()
                            and torch.isfinite(gt).all()
                        )
                        self.assertGreater(gt.abs().sum().item(), 0.0)

                    # LinearVP, VP(0.1, 20), and Poly(0.5) vanishing-g Heun to t=1.0 have finite gx & non-NaN gt!
                    for sched in (
                        LinearVPScheduler(),
                        VPScheduler(beta_min=0.1, beta_max=20.0),
                        PolynomialConvexScheduler(n=0.5),
                    ):
                        s_grad = SDESolver(
                            velocity_model=lambda x, t, **kw: 0.5 * x,
                            scheduler=sched,
                        )
                        x_g = torch.ones(
                            2, 2, dtype=torch.float64, device=dev, requires_grad=True
                        )
                        tg_g = torch.tensor(
                            [0.0, 0.5, 1.0],
                            dtype=torch.float64,
                            device=dev,
                            requires_grad=True,
                        )
                        g = torch.Generator(device=dev).manual_seed(3)
                        out_g = s_grad.sample(
                            x_init=x_g,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=lambda t: 0.4 * (1.0 - t),
                            time_grid=tg_g,
                            enable_grad=True,
                            generator=g,
                        )
                        gx_g, gt_g = torch.autograd.grad(
                            out_g.square().sum(), (x_g, tg_g)
                        )
                        self.assertTrue(torch.isfinite(gx_g).all())
                        self.assertFalse(torch.isnan(gt_g).any())
                        if not (
                            isinstance(sched, PolynomialConvexScheduler)
                            and sched.n < 1.0
                        ):
                            self.assertTrue(torch.isfinite(gt_g).all())

                    # Empty batch B=0 and float16/bfloat16 dtypes work cleanly.
                    for dt in (torch.float16, torch.bfloat16):
                        x_lo = torch.ones(2, 3, device=dev, dtype=dt)
                        g_lo = torch.Generator(device=dev).manual_seed(11)
                        out_lo = solver.sample(
                            x_init=x_lo,
                            step_size=None,
                            method="euler_maruyama",
                            diffusion_coeff=lambda t: 0.2 * (1.0 - t),
                            time_grid=torch.linspace(0.0, 1.0, 5, device=dev),
                            generator=g_lo,
                        )
                        self.assertEqual(out_lo.dtype, dt)
                        self.assertTrue(torch.isfinite(out_lo).all())
                    x_empty = torch.empty(0, 3, device=dev)
                    self.assertEqual(
                        solver.sample(
                            x_init=x_empty, step_size=None, diffusion_coeff=0.0
                        ).shape,
                        (0, 3),
                    )

                    # Fullgraph torch.compile & zero CUDA syncs!
                    t_dev = torch.linspace(0.0, 1.0, 5, device=dev)

                    def _compiled_step(x_in: Tensor, tg: Tensor) -> Tensor:
                        return solver.sample(
                            x_init=x_in,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=lambda t: 0.3 * (1.0 - t),
                            time_grid=tg,
                        )

                    compiled = torch.compile(
                        _compiled_step, backend="aot_eager", fullgraph=True
                    )
                    with torch.random.fork_rng(devices=all_cuda):
                        torch.manual_seed(21)
                        out_c = compiled(x0.detach(), t_dev)
                    self.assertEqual(out_c.shape, x0.shape)
                    self.assertTrue(torch.isfinite(out_c).all())

                    # Compiled constant non-zero g on terminal-singular CondOT MUST fail loud (never -inf)!
                    bad_compiled = torch.compile(
                        lambda x_in, tg: solver.sample(
                            x_init=x_in,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=0.1,
                            time_grid=tg,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with self.assertRaises((ValueError, torch._dynamo.exc.Unsupported)):
                        bad_compiled(x0.detach(), t_dev)
                    # Compiled non-vanishing callable g(1) > 0 on terminal-singular CondOT returns NaN
                    # (never silently substitutes the masked t=0.5 placeholder score)!
                    bad_callable_compiled = torch.compile(
                        lambda x_in, tg: solver.sample(
                            x_init=x_in,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=lambda t: 0.1 * torch.ones_like(t),
                            time_grid=tg,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with torch.random.fork_rng(devices=all_cuda):
                        torch.manual_seed(21)
                        out_bad_cb = bad_callable_compiled(x0.detach(), t_dev)
                    self.assertTrue(torch.isnan(out_bad_cb).all())
                    # Compiled constant g > 0 succeeds on terminal-nonsingular LinearVP & VP(0.1, 20),
                    # and fails loud on terminal-singular VP(0.0, 20) (kills _is_terminal_nonsingular mutants)!
                    for ok_sched in (
                        LinearVPScheduler(),
                        VPScheduler(beta_min=0.1, beta_max=20.0),
                    ):
                        ok_s = SDESolver(
                            velocity_model=lambda x, t, **kw: param * x,
                            scheduler=ok_sched,
                        )
                        ok_comp = torch.compile(
                            lambda x_in, tg, slv=ok_s: slv.sample(
                                x_init=x_in,
                                step_size=None,
                                method="heun",
                                diffusion_coeff=0.2,
                                time_grid=tg,
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        with torch.random.fork_rng(devices=all_cuda):
                            torch.manual_seed(21)
                            out_ok = ok_comp(x0.detach(), t_dev)
                        self.assertTrue(torch.isfinite(out_ok).all())
                    vp0_s = SDESolver(
                        velocity_model=lambda x, t, **kw: param * x,
                        scheduler=VPScheduler(beta_min=0.0, beta_max=20.0),
                    )
                    vp0_comp = torch.compile(
                        lambda x_in, tg: vp0_s.sample(
                            x_init=x_in,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=0.2,
                            time_grid=tg,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with self.assertRaises((ValueError, torch._dynamo.exc.Unsupported)):
                        vp0_comp(x0.detach(), t_dev)
                    # Compiled polynomial callable g(1) > 0 returns NaN (kills polynomial singular mask mutant)!
                    poly_s = SDESolver(
                        velocity_model=lambda x, t, **kw: param * x,
                        scheduler=PolynomialConvexScheduler(n=2.0),
                    )
                    poly_comp = torch.compile(
                        lambda x_in, tg: poly_s.sample(
                            x_init=x_in,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=lambda t: 0.1 * torch.ones_like(t),
                            time_grid=tg,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    with torch.random.fork_rng(devices=all_cuda):
                        torch.manual_seed(21)
                        out_poly_bad = poly_comp(x0.detach(), t_dev)
                    self.assertTrue(torch.isnan(out_poly_bad).all())

                    if dev == "cuda":
                        # Compiled graph runs with 0 CUDA syncs; eager default grid + const g=0 also 0 syncs!
                        with torch.random.fork_rng(devices=all_cuda):
                            torch.manual_seed(21)
                            _ = compiled(x0.detach(), t_dev)
                            _ = solver.sample(
                                x_init=x0.detach(),
                                step_size=None,
                                method="heun",
                                diffusion_coeff=0.0,
                            )
                            torch.cuda.synchronize()
                            torch.cuda.set_sync_debug_mode("error")
                            try:
                                _ = compiled(x0.detach(), t_dev)
                                _ = solver.sample(
                                    x_init=x0.detach(),
                                    step_size=None,
                                    method="heun",
                                    diffusion_coeff=0.0,
                                )
                            finally:
                                torch.cuda.set_sync_debug_mode(0)
        finally:
            torch._dynamo.reset()

    def test_validation_errors(self) -> None:
        sched = CondOTScheduler()
        vel = lambda x, t, **kw: x  # noqa: E731

        with self.assertRaises(TypeError):
            SDESolver(velocity_model="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SDESolver(velocity_model=vel, scheduler="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SDESolver(velocity_model=vel, score_model=123)  # type: ignore[arg-type]

        solver_no_sched = SDESolver(velocity_model=vel)
        x = torch.zeros(2, 3)
        with self.assertRaisesRegex(ValueError, "scheduler or score_model"):
            solver_no_sched.sample(x, step_size=None, diffusion_coeff=0.2)

        solver = SDESolver(velocity_model=vel, scheduler=sched)
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, method="rk4")
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, return_intermediates=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, enable_grad=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            solver.sample(torch.zeros(2, 3, dtype=torch.int64), step_size=None)
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, generator="bad")  # type: ignore[arg-type]
        if torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                solver.sample(
                    x.cuda(), step_size=None, generator=torch.Generator(device="cpu")
                )
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=0.0)
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=-0.1)
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=10**400)
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, diffusion_coeff=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, diffusion_coeff=-0.1)
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, diffusion_coeff=float("nan"))
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, diffusion_coeff=lambda t: -1.0)
        with self.assertRaises(ValueError):
            solver.sample(
                x,
                step_size=None,
                diffusion_coeff=lambda t: torch.tensor(-0.5),
                generator=torch.Generator().manual_seed(0),
            )
        with self.assertRaises(TypeError):
            solver.sample(
                x, step_size=None, diffusion_coeff=lambda t: torch.tensor(0.2 + 1j)
            )
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, time_grid=torch.tensor([False, True]))
        with self.assertRaises(TypeError):
            solver.sample(x, step_size=None, time_grid=torch.tensor([0.0 + 1j, 1.0]))
        # Unrepresentable FP32 subdivision raises ValueError BEFORE consuming RNG!
        with self.assertRaisesRegex(ValueError, "non-representable"):
            solver.sample(
                torch.zeros(2, 2, dtype=torch.float32),
                step_size=2.0**-25,
                diffusion_coeff=0.2,
                time_grid=torch.tensor([0.5, 0.5 + 2.0**-24], dtype=torch.float32),
            )
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, time_grid=torch.tensor([0.5]))
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, time_grid=torch.tensor([0.5, 0.5]))
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=0.1, time_grid=torch.tensor([0.5, 0.5]))
        with self.assertRaises(ValueError):
            solver.sample(
                x, step_size=None, time_grid=torch.tensor([0.0, float("nan")])
            )
        with self.assertRaises(ValueError):
            velocity_to_score(
                torch.zeros(2, 3), torch.zeros(2, 4), torch.tensor(0.5), sched
            )
        with self.assertRaises(ValueError):
            score_to_velocity(
                torch.zeros(2, 3), torch.zeros(2, 4), torch.tensor(0.5), sched
            )
        with self.assertRaises(ValueError):
            velocity_to_score(x, x, torch.ones(2, 3, 2), sched)
        with self.assertRaises(ValueError):
            velocity_to_score(x, x, torch.ones(4), sched)
        with self.assertRaises(TypeError):
            velocity_to_score(x, x, 0.5, sched)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            velocity_to_score(x, x, torch.tensor(0.5 + 1j), sched)
        with self.assertRaises(TypeError):
            velocity_to_score(x, x, torch.tensor(0.5), "bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            score_to_velocity(x, x, torch.tensor(0.5), "bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            velocity_to_score(
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.zeros(2, 3, dtype=torch.complex64),
                torch.tensor(0.5),
                sched,
            )


if __name__ == "__main__":
    unittest.main()
