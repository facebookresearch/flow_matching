# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Optional

import torch

from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    SchedulerOutput,
    VPScheduler,
)
from flow_matching.solver import score_to_velocity, SDESolver, velocity_to_score
from torch import Tensor


class _RawSqrtCuspScheduler(Scheduler):
    """Custom scheduler with a singular derivative cusp at t = 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = t**0.5
        d = 0.5 * (t ** (-0.5))
        return SchedulerOutput(alpha_t=a, sigma_t=1.0 - a, d_alpha_t=d, d_sigma_t=-d)

    def snr_inverse(self, snr: Tensor) -> Tensor:
        return snr


class TestSDESolverPrecomputeAndNumerics(unittest.TestCase):
    """Regression suite for SDESolver schedule precomputation, zero-diffusion score skipping, and numerics."""

    def test_score_skip_no_grad_mixed_batch_vp_poly_and_bf16_consistency(
        self,
    ) -> None:
        """Verify precomputed schedule score inference, zero-diffusion skipping, and endpoint stability."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Eager score_model calls are skipped at g(t) == 0 even when
                #    enable_grad=False (e.g. deterministic tail & Heun g(1) == 0).
                score_calls = 0

                def _counting_score(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    nonlocal score_calls
                    score_calls += 1
                    if float(t.item()) >= 0.75:
                        raise AssertionError(f"score_model must be skipped at t={t}")
                    return -x

                grid5 = torch.tensor(
                    [0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float32, device=dev
                )
                s_skip = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=_counting_score,
                )
                out_skip = s_skip.sample(
                    torch.ones((2, 3), dtype=torch.float32, device=dev),
                    step_size=None,
                    method="heun",
                    diffusion_coeff=lambda t: torch.where(
                        t < 0.75, t.new_full((), 0.2), t.new_zeros(())
                    ),
                    time_grid=grid5,
                    enable_grad=False,
                    generator=torch.Generator(device=dev).manual_seed(0),
                )
                self.assertTrue(torch.isfinite(out_skip).all())
                self.assertEqual(score_calls, 5)

                # Invalid callable diffusion_coeff with explicit score_model must raise ValueError.
                with self.assertRaisesRegex(ValueError, "finite non-negative"):
                    s_skip.sample(
                        torch.ones((2, 2), dtype=torch.float32, device=dev),
                        step_size=None,
                        diffusion_coeff=lambda t: t.new_full((), -0.1),
                        time_grid=torch.tensor(
                            [0.0, 0.5], dtype=torch.float32, device=dev
                        ),
                    )

                # 2. Mixed-batch g == 0 row with score == +inf must not leak 0 * inf = NaN
                #    in forward or backward (mask score BEFORE g * s).
                x_mb = torch.ones(
                    (2, 2), dtype=torch.float64, device=dev, requires_grad=True
                )
                g_scale = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )

                def _bad_row_score(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    return torch.stack(
                        (
                            torch.full_like(x[0], float("inf")),
                            -x[1],
                        ),
                        dim=0,
                    )

                s_mb = SDESolver(
                    velocity_model=lambda x, t, **kw: torch.zeros_like(x),
                    score_model=_bad_row_score,
                )
                out_mb = s_mb.sample(
                    x_mb,
                    step_size=None,
                    method="euler_maruyama",
                    diffusion_coeff=lambda _t: g_scale,
                    time_grid=torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev),
                    enable_grad=True,
                    generator=torch.Generator(device=dev).manual_seed(1),
                )
                self.assertTrue(torch.isfinite(out_mb).all())
                gx_mb, gg_mb = torch.autograd.grad(out_mb.sum(), (x_mb, g_scale))
                self.assertTrue(torch.isfinite(gx_mb).all())
                self.assertTrue(torch.isfinite(gg_mb).all())

                # 3. score_to_velocity Poly(2) at float32 t = 2^-80 with s = -x must not
                #    underflow t^2 = 2^-160 to 0.0, and large near-finfo.max s/x must stay finite.
                t_tiny = torch.tensor([2.0**-80], dtype=torch.float32, device=dev)
                x_t80 = torch.tensor([[1.5]], dtype=torch.float32, device=dev)
                v_t80 = score_to_velocity(
                    -x_t80, x_t80, t_tiny, PolynomialConvexScheduler(2.0)
                )
                torch.testing.assert_close(
                    v_t80,
                    2.0 * t_tiny.unsqueeze(-1) * x_t80,
                    rtol=1e-6,
                    atol=0.0,
                )
                for dt_ov in (torch.float32, torch.float64):
                    fmax = float(torch.finfo(dt_ov).max)
                    s_big = torch.tensor([[0.99 * fmax]], dtype=dt_ov, device=dev)
                    self.assertTrue(
                        torch.isfinite(
                            score_to_velocity(
                                s_big,
                                -(1.0 - 0.6**2) * s_big,
                                torch.tensor([0.6], dtype=dt_ov, device=dev),
                                PolynomialConvexScheduler(2.0),
                            )
                        ).all()
                    )
                    self.assertTrue(
                        torch.isfinite(
                            score_to_velocity(
                                s_big,
                                -(1.0 - 0.01**0.5) * s_big,
                                torch.tensor([0.01], dtype=dt_ov, device=dev),
                                PolynomialConvexScheduler(0.5),
                            )
                        ).all()
                    )
                    self.assertTrue(
                        torch.isfinite(
                            score_to_velocity(
                                torch.tensor([[fmax]], dtype=dt_ov, device=dev),
                                torch.tensor(
                                    [[-0.9959 * fmax]], dtype=dt_ov, device=dev
                                ),
                                torch.tensor([0.004], dtype=dt_ov, device=dev),
                                CondOTScheduler(),
                            )
                        ).all()
                    )

                # 3b. Poly(2) score_to_velocity t-gradient at t=2^-80 (selected AND sibling isolation!).
                t_g80 = torch.tensor(
                    [2.0**-80], dtype=torch.float32, device=dev, requires_grad=True
                )
                x_g80 = torch.tensor([[2.0**80]], dtype=torch.float32, device=dev)
                v_g80 = score_to_velocity(
                    -x_g80, x_g80, t_g80, PolynomialConvexScheduler(2.0)
                )
                torch.testing.assert_close(
                    v_g80, torch.tensor([[2.0]], dtype=torch.float32, device=dev)
                )
                (gt_g80,) = torch.autograd.grad(v_g80.sum(), (t_g80,))
                torch.testing.assert_close(
                    gt_g80,
                    torch.tensor([2.0**81], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                t_sib = torch.tensor(
                    [2.0**-80, 0.25],
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                x_sib = torch.tensor([[1.5], [1.5]], dtype=torch.float32, device=dev)
                v_sib = score_to_velocity(
                    -x_sib, x_sib, t_sib, PolynomialConvexScheduler(2.0)
                )
                (gt_sib,) = torch.autograd.grad(v_sib[1].sum(), (t_sib,))
                torch.testing.assert_close(
                    gt_sib,
                    torch.tensor([0.0, 3.0], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # 4. velocity_to_score Poly(n != 1) near t = 1 - 1e-6 with u = n * x keeps
                #    exact values AND exact t-derivatives at prev1 (x / (1 + t)^2 == 0.3125 for n=2)!
                import math as _math

                for dt_p1 in (torch.float32, torch.float64):
                    t_p1 = torch.tensor(
                        [
                            (
                                _math.nextafter(1.0, 0.0)
                                if dt_p1 == torch.float64
                                else float(
                                    torch.nextafter(
                                        torch.tensor(1.0, dtype=torch.float32),
                                        torch.tensor(0.0, dtype=torch.float32),
                                    ).item()
                                )
                            )
                        ],
                        dtype=dt_p1,
                        device=dev,
                        requires_grad=True,
                    )
                    x_p1 = torch.tensor([[1.25]], dtype=dt_p1, device=dev)
                    s_p1 = velocity_to_score(
                        2.0 * x_p1, x_p1, t_p1, PolynomialConvexScheduler(2.0)
                    )
                    (gt_p1,) = torch.autograd.grad(s_p1.sum(), (t_p1,))
                    torch.testing.assert_close(
                        gt_p1,
                        x_p1.reshape(1) / (1.0 + t_p1.detach()).square(),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                t_n1 = torch.tensor([1.0 - 1e-6], dtype=torch.float32, device=dev)
                x_n1 = torch.tensor([[2.0, -3.0]], dtype=torch.float32, device=dev)
                for n_p in (2.0, 3.0):
                    sc_p = PolynomialConvexScheduler(n_p)
                    u_n1 = n_p * x_n1
                    got_s = velocity_to_score(u_n1, x_n1, t_n1, sc_p)
                    ref_s = velocity_to_score(
                        u_n1.double(), x_n1.double(), t_n1.double(), sc_p
                    )
                    torch.testing.assert_close(
                        got_s.double(), ref_s, rtol=1e-5, atol=1e-5
                    )
                fmax32 = float(torch.finfo(torch.float32).max)
                s_n5 = velocity_to_score(
                    torch.tensor([[0.99 * fmax32]], dtype=torch.float32, device=dev),
                    torch.tensor([[0.21 * fmax32]], dtype=torch.float32, device=dev),
                    torch.tensor([0.99], dtype=torch.float32, device=dev),
                    PolynomialConvexScheduler(5.0),
                )
                self.assertTrue(torch.isfinite(s_n5).all())
                for dt_tn, n_tn in (
                    (torch.float32, 1e-20),
                    (torch.float32, 1e-25),
                    (torch.float64, 1e-170),
                ):
                    sc_tiny = PolynomialConvexScheduler(n_tn)
                    u_tn = torch.tensor([[n_tn]], dtype=dt_tn, device=dev)
                    x_tn = torch.tensor([[1.0]], dtype=dt_tn, device=dev)
                    t_tn = torch.tensor([0.75], dtype=dt_tn, device=dev)
                    with torch.no_grad():
                        s_tn_ng = velocity_to_score(u_tn, x_tn, t_tn, sc_tiny)
                    s_tn_rg = velocity_to_score(
                        u_tn.clone().requires_grad_(True), x_tn, t_tn, sc_tiny
                    )
                    self.assertTrue(
                        torch.isfinite(s_tn_ng).all() and torch.isfinite(s_tn_rg).all()
                    )

                # 5. VPScheduler & LinearVPScheduler exact closed-form conversions:
                #    beta_max=1000 underflow at t=0, beta_max=1e40 at t=1 raises in sample(),
                #    declining VP at t=-inf -> nan, and +-inf sibling gradient isolation.
                vp_hi = VPScheduler(beta_min=0.1, beta_max=1000.0)
                t0_f32 = torch.tensor([0.0], dtype=torch.float32, device=dev)
                u_vp = torch.tensor([[500.0, -250.0]], dtype=torch.float32, device=dev)
                x_vp = torch.tensor([[1.0, -2.0]], dtype=torch.float32, device=dev)
                s_vp = velocity_to_score(u_vp, x_vp, t0_f32, vp_hi)
                torch.testing.assert_close(
                    s_vp, (2.0 / 1000.0) * u_vp - x_vp, rtol=1e-6, atol=1e-6
                )
                v_vp_rt = score_to_velocity(s_vp, x_vp, t0_f32, vp_hi)
                torch.testing.assert_close(v_vp_rt, u_vp, rtol=1e-5, atol=1e-4)

                t_inf = torch.tensor(
                    [float("-inf"), 0.5],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                x_inf = torch.tensor(
                    [[1.5], [1.2]], dtype=torch.float64, device=dev, requires_grad=True
                )
                s_inf = torch.tensor(
                    [[2.0], [0.8]], dtype=torch.float64, device=dev, requires_grad=True
                )
                v_inf = score_to_velocity(s_inf, x_inf, t_inf, VPScheduler(0.1, 20.0))
                self.assertTrue(torch.isnan(v_inf[0]).all())
                gs_i, gx_i, gt_i = torch.autograd.grad(
                    v_inf[1].sum(), (s_inf, x_inf, t_inf)
                )
                self.assertTrue(
                    torch.isfinite(gs_i).all()
                    and torch.isfinite(gx_i).all()
                    and torch.isfinite(gt_i).all()
                )
                self.assertTrue(
                    torch.isnan(
                        score_to_velocity(
                            s_inf[:1],
                            x_inf[:1],
                            torch.tensor(
                                [float("inf")], dtype=torch.float64, device=dev
                            ),
                            VPScheduler(0.1, 20.0),
                        )
                    ).all()
                )
                self.assertTrue(
                    torch.isnan(
                        velocity_to_score(
                            s_inf[:1],
                            x_inf[:1],
                            torch.tensor(
                                [float("-inf")], dtype=torch.float64, device=dev
                            ),
                            VPScheduler(20.0, 0.0),
                        )
                    ).all()
                )
                t_linf = torch.tensor(
                    [float("inf"), 0.5],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                u_linf = torch.tensor(
                    [[2.0], [0.8]], dtype=torch.float64, device=dev, requires_grad=True
                )
                sc_linf = velocity_to_score(
                    u_linf, x_inf.detach(), t_linf, LinearVPScheduler()
                )
                (gu_linf,) = torch.autograd.grad(sc_linf[1].sum(), (u_linf,))
                self.assertTrue(torch.isfinite(gu_linf).all())

                with self.assertRaisesRegex(ValueError, "singular schedule endpoint"):
                    SDESolver(
                        lambda x, t, **kw: 0.5 * x,
                        scheduler=VPScheduler(beta_min=0.0, beta_max=1e40),
                    ).sample(
                        torch.ones((2, 2), dtype=torch.float32, device=dev),
                        step_size=None,
                        method="heun",
                        diffusion_coeff=0.2,
                        time_grid=torch.tensor(
                            [0.0, 1.0], dtype=torch.float32, device=dev
                        ),
                        generator=torch.Generator(device=dev).manual_seed(0),
                    )

                # 5b. Declining VP(1.0, 1e-8) at t=0 (no b_min + (1-t)*(b_max-b_min) cancellation!)
                #     and tiny VP(1e-40, 1e-40) with u=0 (no 2/beta overflow * 0 = NaN!).
                for vp_edge, exp_s2v in (
                    (VPScheduler(beta_min=1.0, beta_max=1e-8), 1e-8),
                    (VPScheduler(beta_min=1e-40, beta_max=1e-40), 1e-40),
                ):
                    x_ve = torch.ones((2, 1), dtype=torch.float32, device=dev)
                    u_ve = torch.zeros_like(x_ve)
                    t_ve = torch.tensor(0.0, dtype=torch.float32, device=dev)
                    torch.testing.assert_close(
                        velocity_to_score(u_ve, x_ve, t_ve, vp_edge),
                        -x_ve,
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        score_to_velocity(x_ve, x_ve, t_ve, vp_edge),
                        torch.full_like(x_ve, exp_s2v),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    out_ve = SDESolver(
                        lambda x, t, **kw: torch.zeros_like(x), scheduler=vp_edge
                    ).sample(
                        x_ve,
                        step_size=None,
                        diffusion_coeff=0.2,
                        generator=torch.Generator(device=dev).manual_seed(8),
                    )
                    self.assertTrue(torch.isfinite(out_ve).all())

                # 5c. Overflow-safe VP(1, 1) at b=2^125 (fp32) / 2^1021 (fp64),
                #     subnormal VP(2^-128), VP(0, 1e50), VP(1e10, 1), Poly(2^-128),
                #     float64 Poly(2) t=2^-550 dt=2^551, and 0-D derivative custom Scheduler!
                for dt_b, b_val in (
                    (torch.float32, 2.0**125),
                    (torch.float64, 2.0**1021),
                ):
                    vp11 = VPScheduler(beta_min=1.0, beta_max=1.0)
                    tb1 = torch.tensor([1.0], dtype=dt_b, device=dev)
                    b_t = torch.tensor([[b_val]], dtype=dt_b, device=dev)
                    torch.testing.assert_close(
                        velocity_to_score(5.0 * b_t, 4.0 * b_t, tb1, vp11),
                        6.0 * b_t,
                        rtol=1e-5,
                        atol=0.0,
                    )
                    # Masking inactive score_div prevents 0 * inf = NaN in t.grad when 2 * u overflows!
                    t_d21 = torch.tensor(
                        [1.0], dtype=dt_b, device=dev, requires_grad=True
                    )
                    y_d21 = velocity_to_score(
                        5.0 * b_t,
                        torch.zeros_like(b_t),
                        t_d21,
                        VPScheduler(beta_min=2.0, beta_max=1.0),
                    )
                    (gt_d21,) = torch.autograd.grad(y_d21.sum(), (t_d21,))
                    torch.testing.assert_close(
                        gt_d21,
                        (-0.5 * 5.0 * b_t).reshape(1),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        score_to_velocity(6.0 * b_t, 6.0 * b_t, tb1, vp11),
                        6.0 * b_t,
                        rtol=1e-5,
                        atol=0.0,
                    )
                    # u = 0.75 * finfo.max with VP(4, 4) must give exact u / 2 without 2 * u overflow!
                    u_hi = torch.tensor(
                        [[0.75 * float(torch.finfo(dt_b).max)]], dtype=dt_b, device=dev
                    )
                    torch.testing.assert_close(
                        velocity_to_score(
                            u_hi,
                            torch.zeros_like(u_hi),
                            torch.tensor([0.5], dtype=dt_b, device=dev),
                            VPScheduler(beta_min=4.0, beta_max=4.0),
                        ),
                        0.5 * u_hi,
                        rtol=1e-5,
                        atol=0.0,
                    )
                    # VP(2, 2) VJP with grad_output = 0.75 * finfo.max & minsub must not overflow/flush!
                    vp22 = VPScheduler(beta_min=2.0, beta_max=2.0)
                    u_vjp = torch.ones(
                        (1, 1), dtype=dt_b, device=dev, requires_grad=True
                    )
                    x_vjp = torch.ones(
                        (1, 1), dtype=dt_b, device=dev, requires_grad=True
                    )
                    t_vjp = torch.tensor([1.0], dtype=dt_b, device=dev)
                    g_big = torch.full_like(u_vjp, 0.75 * float(torch.finfo(dt_b).max))
                    gu_s, gx_s = torch.autograd.grad(
                        velocity_to_score(u_vjp, x_vjp, t_vjp, vp22),
                        (u_vjp, x_vjp),
                        grad_outputs=g_big,
                    )
                    torch.testing.assert_close(gu_s, g_big, rtol=1e-5, atol=0.0)
                    torch.testing.assert_close(gx_s, -g_big, rtol=1e-5, atol=0.0)
                    gu_v, gx_v = torch.autograd.grad(
                        score_to_velocity(u_vjp, x_vjp, t_vjp, vp22),
                        (u_vjp, x_vjp),
                        grad_outputs=g_big,
                    )
                    torch.testing.assert_close(gu_v, g_big, rtol=1e-5, atol=0.0)
                    torch.testing.assert_close(gx_v, g_big, rtol=1e-5, atol=0.0)
                    # Opposite-sign s = -x must cancel to exact 0.0 (no FMA noise or 2*0.75*fmax overflow!).
                    for vp_c, x_c_val in (
                        (
                            VPScheduler(beta_min=4.0, beta_max=4.0),
                            0.75 * float(torch.finfo(dt_b).max),
                        ),
                        (VPScheduler(beta_min=1e10, beta_max=1e10), 1.234567),
                        (VPScheduler(beta_min=1e40, beta_max=1e40), 1.234567),
                    ):
                        xc_t = torch.tensor([[x_c_val]], dtype=dt_b, device=dev)
                        torch.testing.assert_close(
                            score_to_velocity(
                                -xc_t,
                                xc_t,
                                torch.tensor([0.5], dtype=dt_b, device=dev),
                                vp_c,
                            ),
                            torch.zeros_like(xc_t),
                            rtol=0.0,
                            atol=0.0,
                        )
                    # Poly(0.5) score_to_velocity at t=0.5, x=0.75*fmax must return x (not inf)!
                    x_p5 = torch.full(
                        (1, 1),
                        0.75 * float(torch.finfo(dt_b).max),
                        dtype=dt_b,
                        device=dev,
                    )
                    torch.testing.assert_close(
                        score_to_velocity(
                            torch.zeros_like(x_p5),
                            x_p5,
                            torch.tensor([0.5], dtype=dt_b, device=dev),
                            PolynomialConvexScheduler(0.5),
                        ),
                        x_p5,
                        rtol=1e-5,
                        atol=0.0,
                    )
                    # Poly(0.5) at t=0.25, x=3*b (0.375*fmax) must return 6*b (not inf from numer/t)!
                    x_p25 = 3.0 * b_t
                    torch.testing.assert_close(
                        score_to_velocity(
                            torch.zeros_like(x_p25),
                            x_p25,
                            torch.tensor([0.25], dtype=dt_b, device=dev),
                            PolynomialConvexScheduler(0.5),
                        ),
                        6.0 * b_t,
                        rtol=1e-5,
                        atol=0.0,
                    )
                    # Interior VP(3, 5), u=6*b, x=0, t=0.5 -> value=3*b, dt/b=1.5!
                    t_35 = torch.tensor(
                        [0.5], dtype=dt_b, device=dev, requires_grad=True
                    )
                    y_35 = velocity_to_score(
                        6.0 * b_t,
                        torch.zeros_like(b_t),
                        t_35,
                        VPScheduler(beta_min=3.0, beta_max=5.0),
                    )
                    torch.testing.assert_close(y_35, 3.0 * b_t, rtol=1e-5, atol=0.0)
                    (gt_35,) = torch.autograd.grad(y_35.sum(), (t_35,))
                    torch.testing.assert_close(
                        gt_35,
                        (1.5 * b_t).reshape(1),
                        rtol=1e-5,
                        atol=0.0,
                    )
                # CondOT/Poly(0.5) at subnormal t = 2^-132 must not overflow n / t -> inf/NaN!
                t_132 = torch.tensor([2.0**-132], dtype=torch.float32, device=dev)
                z_132 = torch.zeros((1, 1), dtype=torch.float32, device=dev)
                torch.testing.assert_close(
                    score_to_velocity(z_132, z_132, t_132, CondOTScheduler()),
                    z_132,
                    rtol=0.0,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    score_to_velocity(
                        z_132,
                        torch.tensor([[2.0**-131]], dtype=torch.float32, device=dev),
                        t_132,
                        PolynomialConvexScheduler(0.5),
                    ),
                    torch.ones((1, 1), dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                # VP(2^124) with subnormal x=s=2^-149 -> 2^-25 (no 0.5*subnormal flush!),
                # and ultra-tiny Poly(1e-40) with x=u=0 & Poly(2^-128) SDESolver.sample stay finite!
                x_s149 = torch.tensor([[2.0**-149]], dtype=torch.float32, device=dev)
                torch.testing.assert_close(
                    score_to_velocity(
                        x_s149,
                        x_s149,
                        torch.tensor([0.5], dtype=torch.float32, device=dev),
                        VPScheduler(beta_min=2.0**124, beta_max=2.0**124),
                    ),
                    torch.tensor([[2.0**-25]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                z_40 = torch.zeros((1, 1), dtype=torch.float32, device=dev)
                sc_40 = PolynomialConvexScheduler(1e-40)
                torch.testing.assert_close(
                    velocity_to_score(
                        z_40,
                        z_40,
                        torch.tensor([0.5], dtype=torch.float32, device=dev),
                        sc_40,
                    ),
                    z_40,
                    rtol=0.0,
                    atol=0.0,
                )
                out_p128 = SDESolver(
                    lambda x, t, **kw: torch.zeros_like(x),
                    scheduler=PolynomialConvexScheduler(2.0**-128),
                ).sample(
                    torch.tensor([[0.125]], dtype=torch.float32, device=dev),
                    step_size=None,
                    diffusion_coeff=0.5,
                    time_grid=torch.tensor(
                        [0.5, 0.75], dtype=torch.float32, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(0),
                )
                self.assertTrue(torch.isfinite(out_p128).all())
                b_sub = 2.0**-128
                vp_sub = VPScheduler(beta_min=b_sub, beta_max=b_sub)
                torch.testing.assert_close(
                    velocity_to_score(
                        torch.tensor([[b_sub]], dtype=torch.float32, device=dev),
                        torch.zeros((1, 1), dtype=torch.float32, device=dev),
                        torch.tensor([0.5], dtype=torch.float32, device=dev),
                        vp_sub,
                    ),
                    torch.tensor([[2.0]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    velocity_to_score(
                        torch.tensor([[1e38]], dtype=torch.float32, device=dev),
                        torch.zeros((1, 1), dtype=torch.float32, device=dev),
                        torch.tensor([0.0], dtype=torch.float32, device=dev),
                        VPScheduler(beta_min=0.0, beta_max=1e50),
                    ),
                    torch.tensor([[2e-12]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                if dev == "cpu":
                    with torch.no_grad():
                        s_p128 = velocity_to_score(
                            torch.tensor([[b_sub]], dtype=torch.float32, device=dev),
                            torch.ones((1, 1), dtype=torch.float32, device=dev),
                            torch.tensor([0.75], dtype=torch.float32, device=dev),
                            PolynomialConvexScheduler(b_sub),
                        )
                    self.assertTrue(torch.isfinite(s_p128).all())
                # Poly(8192), Poly(1e4), Poly(1e5) at t = 1 - 2^-11 keep exact E(z)/(n*E(n*z)) value & dt!
                for n_big in (8192.0, 1e4, 1e5):
                    t_8k = torch.tensor(
                        [1.0 - 2.0**-11],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    x_8k = torch.ones((1, 1), dtype=torch.float64, device=dev)
                    s_8k = velocity_to_score(
                        n_big * x_8k, x_8k, t_8k, PolynomialConvexScheduler(n_big)
                    )
                    (gt_8k,) = torch.autograd.grad(s_8k.sum(), (t_8k,))
                    t_ref_8k = t_8k.detach().clone().requires_grad_(True)
                    ref_8k = -(1.0 - t_ref_8k) / (
                        -torch.expm1(n_big * torch.log1p(t_ref_8k - 1.0))
                    )
                    (gt_ref_8k,) = torch.autograd.grad(ref_8k.sum(), (t_ref_8k,))
                    torch.testing.assert_close(
                        s_8k.reshape(1), ref_8k.detach(), rtol=1e-10, atol=1e-10
                    )
                    torch.testing.assert_close(gt_8k, gt_ref_8k, rtol=1e-10, atol=1e-10)
                # torch.func.grad on SDESolver.sample must not crash on .cpu().tolist()!
                s_fg = SDESolver(
                    lambda x, t, **kw: torch.zeros_like(x), scheduler=CondOTScheduler()
                )
                g_fg = torch.func.grad(
                    lambda xx: s_fg.sample(
                        xx,
                        step_size=None,
                        diffusion_coeff=0.5,
                        enable_grad=True,
                        generator=torch.Generator(device=dev).manual_seed(0),
                    ).sum()
                )(torch.ones((1, 1), dtype=torch.float32, device=dev))
                torch.testing.assert_close(
                    g_fg,
                    torch.tensor([[0.875]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # Under torch.func.grad, negative callable g(t) must still raise BEFORE any model/RNG call,
                # and g(t) == 0 must still skip explicit score_model!
                neg_calls = 0

                def _never_model(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    nonlocal neg_calls
                    neg_calls += 1
                    return torch.zeros_like(x)

                s_neg = SDESolver(_never_model, scheduler=CondOTScheduler())
                with self.assertRaisesRegex(ValueError, "finite non-negative"):
                    torch.func.grad(
                        lambda xx: s_neg.sample(
                            xx,
                            step_size=None,
                            diffusion_coeff=lambda t: t * 0.0 - 0.5,
                            enable_grad=True,
                        ).sum()
                    )(torch.ones((1, 1), dtype=torch.float32, device=dev))
                self.assertEqual(neg_calls, 0)

                fg_score_calls = 0

                def _fg_score(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    nonlocal fg_score_calls
                    fg_score_calls += 1
                    return -x

                s_fg0 = SDESolver(
                    lambda x, t, **kw: torch.zeros_like(x), score_model=_fg_score
                )
                _ = torch.func.grad(
                    lambda xx: s_fg0.sample(
                        xx,
                        step_size=None,
                        diffusion_coeff=lambda t: t * 0.0,
                        time_grid=torch.tensor(
                            [0.0, 0.5], dtype=torch.float32, device=dev
                        ),
                        enable_grad=True,
                        generator=torch.Generator(device=dev).manual_seed(0),
                    ).sum()
                )(torch.ones((1, 1), dtype=torch.float32, device=dev))
                self.assertEqual(fg_score_calls, 0)
                # Forward-mode torch.func.jvp also unwraps cleanly without .cpu() storage crashes!
                jvp_res = torch.func.jvp(
                    lambda xx: s_fg.sample(
                        xx,
                        step_size=None,
                        diffusion_coeff=0.5,
                        enable_grad=True,
                        generator=torch.Generator(device=dev).manual_seed(0),
                    ).sum(),
                    (torch.ones((1, 1), dtype=torch.float32, device=dev),),
                    (torch.ones((1, 1), dtype=torch.float32, device=dev),),
                )
                torch.testing.assert_close(
                    jvp_res[1],
                    torch.tensor(0.875, dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                t_550 = torch.tensor(
                    [2.0**-550], dtype=torch.float64, device=dev, requires_grad=True
                )
                x_550 = torch.tensor([[2.0**550]], dtype=torch.float64, device=dev)
                v_550 = score_to_velocity(
                    -x_550, x_550, t_550, PolynomialConvexScheduler(2.0)
                )
                (gt_550,) = torch.autograd.grad(v_550.sum(), (t_550,))
                torch.testing.assert_close(
                    gt_550,
                    torch.tensor([2.0**551], dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=0.0,
                )

                class _ScalarDerivSched(Scheduler):
                    def __call__(self, t: Tensor) -> SchedulerOutput:
                        return SchedulerOutput(
                            alpha_t=t,
                            sigma_t=1.0 - t,
                            d_alpha_t=t.new_tensor(1.0),
                            d_sigma_t=t.new_tensor(-1.0),
                        )

                    def snr_inverse(self, snr: Tensor) -> Tensor:
                        return snr / (1.0 + snr)

                out_sd = SDESolver(
                    lambda x, t, **kw: x, scheduler=_ScalarDerivSched()
                ).sample(
                    torch.ones((2, 1), dtype=torch.float32, device=dev),
                    step_size=None,
                    method="heun",
                    diffusion_coeff=0.2,
                    time_grid=torch.tensor(
                        [0.1, 0.2, 0.3], dtype=torch.float32, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(8),
                )
                out_cot = SDESolver(
                    lambda x, t, **kw: x, scheduler=CondOTScheduler()
                ).sample(
                    torch.ones((2, 1), dtype=torch.float32, device=dev),
                    step_size=None,
                    method="heun",
                    diffusion_coeff=0.2,
                    time_grid=torch.tensor(
                        [0.1, 0.2, 0.3], dtype=torch.float32, device=dev
                    ),
                    generator=torch.Generator(device=dev).manual_seed(8),
                )
                torch.testing.assert_close(out_sd, out_cot, rtol=1e-5, atol=1e-5)

                # 6. BF16 SDESolver.sample near t = 1 with u(x) = x avoids 1/(1-t)
                #    amplification of (x - x_model) rounding mismatch.
                bf_grid = torch.tensor(
                    [0.0, 0.99, 0.9999], dtype=torch.float32, device=dev
                )
                s_bf = SDESolver(
                    velocity_model=lambda x, t, **kw: x,
                    scheduler=CondOTScheduler(),
                )
                out_bf = s_bf.sample(
                    torch.tensor([[1.0]], dtype=torch.bfloat16, device=dev),
                    step_size=None,
                    method="euler_maruyama",
                    diffusion_coeff=0.05,
                    time_grid=bf_grid,
                    preserve_time_dtype=True,
                    generator=torch.Generator(device=dev).manual_seed(7),
                )
                self.assertTrue(torch.isfinite(out_bf).all())
                self.assertLess(abs(float(out_bf.item())), 10.0)

                # 7. Precomputed vectorized schedule table preserves time_grid autograd
                #    (including skipped g(0) == 0 cusp step on custom scheduler) and compile parity.
                tg_cusp = torch.tensor(
                    [0.0, 0.5, 0.75],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                x_cusp = torch.tensor(
                    [[1.1, -0.7]], dtype=torch.float64, device=dev, requires_grad=True
                )
                out_cusp = SDESolver(
                    lambda x, t, **kw: 0.5 * x, scheduler=_RawSqrtCuspScheduler()
                ).sample(
                    x_cusp,
                    step_size=None,
                    method="heun",
                    diffusion_coeff=lambda t: torch.where(
                        t > 0.0, t.new_full((), 0.2), t.new_zeros(())
                    ),
                    time_grid=tg_cusp,
                    enable_grad=True,
                    generator=torch.Generator(device=dev).manual_seed(3),
                )
                (gt_cusp,) = torch.autograd.grad(out_cusp.sum(), (tg_cusp,))
                self.assertTrue(torch.isfinite(gt_cusp).all())
                # Same skipped g(0) == 0 cusp step must keep finite time_grid.grad under torch.compile too!
                s_cusp_c = SDESolver(
                    lambda x, t, **kw: 0.5 * x, scheduler=_RawSqrtCuspScheduler()
                )
                try:
                    c_cusp = torch.compile(
                        lambda xx, tt: s_cusp_c.sample(
                            xx,
                            step_size=None,
                            method="heun",
                            diffusion_coeff=lambda t_in: torch.where(
                                t_in > 0.0, t_in.new_full((), 0.2), t_in.new_zeros(())
                            ),
                            time_grid=tt,
                            enable_grad=True,
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    tg_cc = tg_cusp.detach().clone().requires_grad_(True)
                    x_cc = x_cusp.detach().clone().requires_grad_(True)
                    rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devs):
                        if dev == "cuda":
                            torch.cuda.manual_seed(5)
                        else:
                            torch.default_generator.manual_seed(5)
                        out_cc = c_cusp(x_cc, tg_cc)
                    (gt_cc,) = torch.autograd.grad(out_cc.sum(), (tg_cc,))
                    self.assertTrue(torch.isfinite(gt_cc).all())
                finally:
                    torch._dynamo.reset()

                for sched_obj in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(2.0),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    LinearVPScheduler(),
                    CosineScheduler(),
                ):
                    tg_g = torch.tensor(
                        [0.0, 0.25, 0.5, 0.75],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    s_pre = SDESolver(
                        velocity_model=lambda x, t, **kw: 0.5 * x,
                        scheduler=sched_obj,
                    )
                    out_tg = s_pre.sample(
                        torch.ones((2, 2), dtype=torch.float64, device=dev),
                        step_size=None,
                        method="heun",
                        diffusion_coeff=0.2,
                        time_grid=tg_g,
                        enable_grad=True,
                        generator=torch.Generator(device=dev).manual_seed(3),
                    )
                    (gtg,) = torch.autograd.grad(out_tg.sum(), (tg_g,))
                    self.assertTrue(torch.isfinite(gtg).all())

                for sched_c in (
                    PolynomialConvexScheduler(2.0),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    CosineScheduler(),
                ):
                    s_cmp = SDESolver(
                        velocity_model=lambda x, t, **kw: 0.5 * x,
                        scheduler=sched_c,
                    )
                    xc = torch.ones((2, 2), dtype=torch.float32, device=dev)
                    tc = torch.tensor([0.0, 0.5, 0.9], dtype=torch.float32, device=dev)
                    try:
                        c_fn = torch.compile(
                            lambda xx, tt: s_cmp.sample(
                                xx,
                                step_size=None,
                                method="heun",
                                diffusion_coeff=lambda t_in: 0.2 * (1.0 - t_in),
                                time_grid=tt,
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        rng_devs = (
                            [torch.cuda.current_device()] if dev == "cuda" else []
                        )
                        with torch.random.fork_rng(devices=rng_devs):
                            if dev == "cuda":
                                torch.cuda.manual_seed(11)
                            else:
                                torch.default_generator.manual_seed(11)
                            o_c = c_fn(xc, tc)
                        with torch.random.fork_rng(devices=rng_devs):
                            if dev == "cuda":
                                torch.cuda.manual_seed(11)
                            else:
                                torch.default_generator.manual_seed(11)
                            o_e = s_cmp.sample(
                                xc,
                                step_size=None,
                                method="heun",
                                diffusion_coeff=lambda t_in: 0.2 * (1.0 - t_in),
                                time_grid=tc,
                            )
                        torch.testing.assert_close(o_c, o_e, rtol=1e-5, atol=1e-5)
                    finally:
                        torch._dynamo.reset()

    def test_subdivide_float_diffusion_vmap_forward_ad_and_compile_guard(self) -> None:
        """Cover float-returning g(t), n_sub==1/compiled subdivision, vmap/dual unwrapping, and compile guard."""
        x0 = torch.ones((2, 2), dtype=torch.float32)
        sol_cot = SDESolver(lambda x, t, **kw: 0.5 * x, scheduler=CondOTScheduler())
        sol_exp = SDESolver(
            lambda x, t, **kw: 0.5 * x, score_model=lambda x, t, **kw: -x
        )

        # 1. Callable diffusion_coeff returning a Python float + n_sub == 1 segment.
        out_f = sol_cot.sample(
            x0,
            step_size=0.5,
            method="euler_maruyama",
            diffusion_coeff=lambda _t: 0.2,
            time_grid=torch.tensor([0.0, 0.25, 0.9], dtype=torch.float32),
            generator=torch.Generator().manual_seed(0),
        )
        self.assertTrue(torch.isfinite(out_f).all())

        # 2. Terminal-singular constant-g guard under torch.compile.
        try:
            with self.assertRaisesRegex(ValueError, "terminal-singular"):
                torch.compile(
                    lambda xx: sol_cot.sample(
                        xx,
                        step_size=None,
                        diffusion_coeff=0.2,
                        time_grid=None,
                    ),
                    backend="aot_eager",
                )(x0)
        finally:
            torch._dynamo.reset()

        # 3. Ultra-tiny float64 n < 4 / fmax exercises direct (t * u) / n - x path.
        z64 = torch.zeros((1, 1), dtype=torch.float64)
        s64 = velocity_to_score(
            z64,
            z64,
            torch.tensor([0.5], dtype=torch.float64),
            PolynomialConvexScheduler(1e-310),
        )
        torch.testing.assert_close(s64, z64, rtol=0.0, atol=0.0)

        # 4. torch.vmap over batched callable diffusion scales (both scheduler & score_model)
        #    and native forward-AD dual time_grid/diffusion_coeff unwrapping.
        g_scales = torch.tensor([0.1, 0.2], dtype=torch.float32)
        tg_s = torch.tensor([0.0, 0.5], dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            vm_exp = torch.vmap(
                lambda gs: sol_exp.sample(
                    x0,
                    step_size=None,
                    method="euler_maruyama",
                    diffusion_coeff=lambda tt: gs * (tt * 0.0 + 1.0),
                    time_grid=tg_s,
                    enable_grad=False,
                ),
                randomness="same",
            )(g_scales)
            vm_cot = torch.vmap(
                lambda gs: sol_cot.sample(
                    x0,
                    step_size=None,
                    method="euler_maruyama",
                    diffusion_coeff=lambda tt: gs * (tt * 0.0 + 1.0),
                    time_grid=tg_s,
                    enable_grad=False,
                ),
                randomness="same",
            )(g_scales)
        self.assertTrue(torch.isfinite(vm_exp).all())
        self.assertTrue(torch.isfinite(vm_cot).all())

        # Forward-AD dual tensor on time_grid (both outside and inside torch.func.jvp):
        # analytical sensitivity is -0.005 per entry (-0.02 sum for 2x2 state).
        with torch.autograd.forward_ad.dual_level():
            tg_dual = torch.autograd.forward_ad.make_dual(tg_s, torch.ones_like(tg_s))
            out_d = sol_cot.sample(
                x0,
                step_size=None,
                method="euler_maruyama",
                diffusion_coeff=0.2,
                time_grid=tg_dual,
                enable_grad=True,
                generator=torch.Generator().manual_seed(0),
            )
            tang_d = torch.autograd.forward_ad.unpack_dual(out_d).tangent
            self.assertIsNotNone(tang_d)
            assert tang_d is not None
            torch.testing.assert_close(
                tang_d, torch.full_like(x0, -0.005), rtol=1e-4, atol=1e-6
            )
        jvp_tg = torch.func.jvp(
            lambda tt: sol_cot.sample(
                x0,
                step_size=None,
                method="euler_maruyama",
                diffusion_coeff=0.2,
                time_grid=tt,
                enable_grad=True,
                generator=torch.Generator().manual_seed(0),
            ).sum(),
            (tg_s,),
            (torch.ones_like(tg_s),),
        )
        torch.testing.assert_close(
            jvp_tg[1], torch.tensor(-0.02, dtype=torch.float32), rtol=1e-4, atol=1e-6
        )

    def test_partial_zero_rows_vp_poly_near_one_half_state_and_mode_bitwise_parity(
        self,
    ) -> None:
        """Verify partial-zero rows never skip score, VP(300)/Poly(2) oracles, bf16 Heun, and no_grad==grad parity."""

        def _ref_sde(
            x_in: Tensor,
            grid: Tensor,
            g: float,
            drift_fn,
            heun: bool,
        ) -> Tensor:
            gen = torch.Generator().manual_seed(0)
            draws = [
                torch.randn(x_in.shape, generator=gen, dtype=torch.float32)
                for _ in range(grid.shape[0] - 1)
            ]
            x_cur = x_in.double()
            for i, eps in enumerate(draws):
                t0, t1 = grid[i].double(), grid[i + 1].double()
                dt = t1 - t0
                noise = g * dt.sqrt() * eps.double()
                b0 = drift_fn(x_cur, t0)
                if heun:
                    x_cur = (
                        x_cur
                        + 0.5 * dt * (b0 + drift_fn(x_cur + dt * b0 + noise, t1))
                        + noise
                    )
                else:
                    x_cur = x_cur + dt * b0 + noise
            return x_cur

        # 1. Partial-zero rows must NEVER skip score_model (detects .any() -> .all()).
        calls = 0

        def _score(x: Tensor, t: Tensor, **kw: object) -> Tensor:
            nonlocal calls
            calls += 1
            return -x

        rows = torch.tensor([[0.0], [0.5]])
        solver_s = SDESolver(lambda x, t, **kw: torch.zeros_like(x), score_model=_score)
        for enable_grad in (False, True):
            calls = 0
            solver_s.sample(
                torch.ones(2, 1),
                step_size=None,
                method="heun",
                diffusion_coeff=lambda _t: rows,
                time_grid=torch.tensor([0.0, 0.25, 0.5]),
                enable_grad=enable_grad,
                generator=torch.Generator().manual_seed(0),
            )
            self.assertEqual(calls, 4)

        # 2. Large-beta VP(300, 300) sample matches float64 closed-form oracle.
        grid_vp = torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8])
        x0_8 = torch.linspace(-2.0, 2.0, 8).reshape(8, 1)
        out_vp = SDESolver(
            lambda x, t, **kw: torch.tanh(x), scheduler=VPScheduler(300.0, 300.0)
        ).sample(
            x0_8,
            step_size=None,
            diffusion_coeff=0.3,
            time_grid=grid_vp,
            generator=torch.Generator().manual_seed(0),
        )
        ref_vp = _ref_sde(
            x0_8,
            grid_vp,
            0.3,
            lambda x, t: torch.tanh(x) + 0.5 * 0.09 * (2.0 * torch.tanh(x) / 300.0 - x),
            heun=False,
        )
        torch.testing.assert_close(out_vp.double(), ref_vp, rtol=1e-5, atol=1e-6)

        # 3. Poly(2) near-1 no_grad sample matches float64 closed-form oracle.
        grid_p2 = torch.tensor([0.0, 0.5, 0.999, 0.999999])
        out_p2 = SDESolver(
            lambda x, t, **kw: 2.0 * x, scheduler=PolynomialConvexScheduler(2.0)
        ).sample(
            x0_8,
            step_size=None,
            method="heun",
            diffusion_coeff=2.0,
            time_grid=grid_p2,
            generator=torch.Generator().manual_seed(0),
        )
        ref_p2 = _ref_sde(
            x0_8,
            grid_p2,
            2.0,
            lambda x, t: 2.0 * x - 2.0 * x / (1.0 + t),
            heun=True,
        )
        torch.testing.assert_close(out_p2.double(), ref_p2, rtol=2e-6, atol=1e-6)

        # 4. BF16 Heun near t = 1 matches float32 state run (score uses rounded x_model).
        solver_bf = SDESolver(lambda x, t, **kw: x, scheduler=CondOTScheduler())
        grid_bf = torch.tensor([0.0, 0.99, 0.9999])
        x0_64 = torch.linspace(-2.0, 2.0, 64).reshape(64, 1)
        outs_bf = [
            solver_bf.sample(
                x_i,
                step_size=None,
                method="heun",
                diffusion_coeff=1.0,
                time_grid=grid_bf,
                preserve_time_dtype=True,
                generator=torch.Generator().manual_seed(0),
            ).float()
            for x_i in (x0_64, x0_64.to(torch.bfloat16))
        ]
        err_bf = (
            (outs_bf[1] - outs_bf[0]).abs() / outs_bf[0].abs().clamp_min(0.1)
        ).median()
        self.assertLess(float(err_bf), 0.02)

        # 5. CondOT & Poly(0.5) outputs are bitwise equal across no_grad and enable_grad/requires_grad.
        u_m = torch.linspace(-1.0, 1.0, 64).reshape(32, 2)
        x_m = torch.linspace(0.5, -0.5, 64).reshape(32, 2)
        t_m = torch.linspace(0.05, 0.95, 32)
        for sch_m in (CondOTScheduler(), PolynomialConvexScheduler(0.5)):
            with torch.no_grad():
                s_ng = velocity_to_score(u_m, x_m, t_m, sch_m)
            s_rg = velocity_to_score(
                u_m.clone().requires_grad_(True), x_m, t_m, sch_m
            ).detach()
            self.assertTrue(torch.equal(s_ng, s_rg))

        # 6. Tiny-n (2^-64, 2^-80 fp32 and 2^-512, 2^-550 fp64) time_grid.grad stays finite
        #    for both standalone velocity_to_score(0, 0, t) and Euler SDESolver.sample!
        for dt_t, exps in ((torch.float32, (64, 80)), (torch.float64, (512, 550))):
            for exp_n in exps:
                p_tn = PolynomialConvexScheduler(2.0 ** (-exp_n))
                t_tn = torch.tensor([0.75, 0.875], dtype=dt_t, requires_grad=True)
                z_tn = torch.zeros((2, 1), dtype=dt_t)
                sc_tn = velocity_to_score(z_tn, z_tn, t_tn, p_tn)
                (gt_sc,) = torch.autograd.grad(sc_tn.sum(), (t_tn,))
                torch.testing.assert_close(
                    gt_sc, torch.zeros_like(t_tn), rtol=0.0, atol=0.0
                )
                t_eu = torch.tensor([0.75, 0.875], dtype=dt_t, requires_grad=True)
                y_eu = SDESolver(
                    lambda x, t, **kw: torch.zeros_like(x), scheduler=p_tn
                ).sample(
                    z_tn[:1],
                    step_size=None,
                    diffusion_coeff=0.125,
                    time_grid=t_eu,
                    enable_grad=True,
                    generator=torch.Generator().manual_seed(321),
                )
                (gt_eu,) = torch.autograd.grad(y_eu.sum(), (t_eu,))
                exp_g = torch.stack(
                    (-4.0 * y_eu.detach().reshape(()), 4.0 * y_eu.detach().reshape(()))
                )
                torch.testing.assert_close(gt_eu, exp_g, rtol=1e-4, atol=1e-5)

    def test_step_size_tensor_numpy_and_preserve_time_dtype_optional_parity(
        self,
    ) -> None:
        """Verify SDESolver.sample accepts 0-D/1-elem Tensor/ndarray/NumPy step_size and Optional[bool] preserve_time_dtype."""
        import numpy as np

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                seen_t_dtypes: list[torch.dtype] = []

                def _rec_vel(x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    seen_t_dtypes.append(t.dtype)
                    return 0.5 * x

                sol = SDESolver(_rec_vel, scheduler=CondOTScheduler())
                x0 = torch.ones((2, 2), dtype=torch.float32, device=dev)
                tg = torch.tensor([0.0, 0.5], dtype=torch.float32, device=dev)
                ref = sol.sample(
                    x0,
                    step_size=0.25,
                    method="heun",
                    diffusion_coeff=0.2,
                    time_grid=tg,
                    generator=torch.Generator(device=dev).manual_seed(42),
                )

                # 1. Valid step_size scalar / 0-D / 1-element Tensor & NumPy variants match float 0.25 bitwise!
                for ss in (
                    torch.tensor(0.25, dtype=torch.float32, device=dev),
                    torch.tensor([0.25], dtype=torch.float64, device=dev),
                    torch.tensor(0.25, dtype=torch.float32, device="cpu"),
                    np.float32(0.25),
                    np.float64(0.25),
                    np.array(0.25, dtype=np.float32),
                    np.array([0.25], dtype=np.float64),
                ):
                    got = sol.sample(
                        x0,
                        step_size=ss,
                        method="heun",
                        diffusion_coeff=0.2,
                        time_grid=tg,
                        generator=torch.Generator(device=dev).manual_seed(42),
                    )
                    self.assertTrue(torch.equal(got, ref))

                # Integer NumPy scalar & Tensor step_size (1 -> single step over [0, 0.5]).
                ref_1 = sol.sample(
                    x0,
                    step_size=1.0,
                    time_grid=tg,
                    diffusion_coeff=0.0,
                )
                for ss_i in (np.int64(1), np.array(1, dtype=np.int32), torch.tensor(1)):
                    got_i = sol.sample(
                        x0, step_size=ss_i, time_grid=tg, diffusion_coeff=0.0
                    )
                    self.assertTrue(torch.equal(got_i, ref_1))

                # 2. Invalid step_size variants raise TypeError / ValueError cleanly.
                for bad_type in (
                    torch.tensor([0.2, 0.3], device=dev),
                    torch.empty((0,), device=dev),
                    torch.tensor(True, device=dev),
                    torch.tensor(0.2 + 1j, device=dev),
                    np.array([0.2, 0.3]),
                    np.array([], dtype=np.float32),
                    np.array(True),
                    np.array(0.2 + 1j),
                    np.bool_(True),
                    "0.25",
                ):
                    with self.assertRaises(TypeError):
                        sol.sample(
                            x0, step_size=bad_type, time_grid=tg  # type: ignore[arg-type]
                        )
                for bad_val in (
                    torch.tensor(0.0, device=dev),
                    torch.tensor(-0.1, device=dev),
                    torch.tensor(float("nan"), device=dev),
                    torch.tensor(float("inf"), device=dev),
                    np.array(0.0),
                    np.array(-0.2),
                    np.array(np.nan),
                    np.float32(np.inf),
                ):
                    with self.assertRaises(ValueError):
                        sol.sample(x0, step_size=bad_val, time_grid=tg)

                # 3. preserve_time_dtype: Optional[bool] = None (None & False cast t to x_init.dtype;
                #    True preserves time_grid/acc_dtype; non-bool/non-None raises TypeError).
                xh = torch.ones((2, 2), dtype=torch.bfloat16, device=dev)
                tg64 = torch.tensor([0.0, 0.5], dtype=torch.float64, device=dev)
                for ptd, exp_dt in (
                    (None, torch.bfloat16),
                    (False, torch.bfloat16),
                    (True, torch.float64),
                ):
                    seen_t_dtypes.clear()
                    _ = sol.sample(
                        xh,
                        step_size=None,
                        diffusion_coeff=0.0,
                        time_grid=tg64,
                        preserve_time_dtype=ptd,
                    )
                    self.assertTrue(seen_t_dtypes)
                    self.assertTrue(all(dt == exp_dt for dt in seen_t_dtypes))
                with self.assertRaises(TypeError):
                    sol.sample(
                        xh,
                        step_size=None,
                        preserve_time_dtype=1,  # type: ignore[arg-type]
                    )

    def test_dynamic_fullgraph_compile_default_and_literal_diffusion_coeff(
        self,
    ) -> None:
        """Verify torch.compile(fullgraph=True, dynamic=True) works with omitted default diffusion_coeff=0.0."""
        from flow_matching.path.scheduler import ScheduleTransformedModel
        from flow_matching.utils import CFGModelWrapper, ModelWrapper

        class _ScaleVel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
                return 0.25 * x

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            backends = ["aot_eager"] + (["inductor"] if dev == "cuda" else [])
            for backend in backends:
                with self.subTest(device=dev, backend=backend):
                    s = SDESolver(lambda x, t: 0.25 * x)
                    s_st_cfg = SDESolver(
                        ScheduleTransformedModel(
                            CFGModelWrapper(_ScaleVel(), uncond_kwargs={"cond": None}),
                            original_scheduler=CondOTScheduler(),
                            new_scheduler=PolynomialConvexScheduler(n=2.0),
                        )
                    )
                    try:
                        # 1. Omitted default diffusion_coeff=0.0 across varying & strided batch sizes
                        c_default = torch.compile(
                            lambda x: s.sample(x, None),
                            fullgraph=True,
                            dynamic=True,
                            backend=backend,
                        )
                        # 2. Explicit literal diffusion_coeff=0.0
                        c_explicit = torch.compile(
                            lambda x: s.sample(x, None, diffusion_coeff=0.0),
                            fullgraph=True,
                            dynamic=True,
                            backend=backend,
                        )
                        # 3. ScheduleTransformedModel x CFGModelWrapper x SDESolver with omitted default
                        c_comp = torch.compile(
                            lambda x: s_st_cfg.sample(
                                x, None, guidance_scale=1.5, cond=1.0
                            ),
                            fullgraph=True,
                            dynamic=True,
                            backend=backend,
                        )
                        x7 = torch.ones((7, 3), device=dev)
                        x11_strided = (
                            torch.arange(33, dtype=torch.float32, device=dev)
                            .reshape(3, 11)
                            .t()
                        )
                        for x_in in (x7, x11_strided):
                            ref = s.sample(x_in, None)
                            torch.testing.assert_close(
                                c_default(x_in), ref, rtol=1e-5, atol=1e-5
                            )
                            torch.testing.assert_close(
                                c_explicit(x_in), ref, rtol=1e-5, atol=1e-5
                            )
                            ref_comp = s_st_cfg.sample(
                                x_in, None, guidance_scale=1.5, cond=1.0
                            )
                            torch.testing.assert_close(
                                c_comp(x_in), ref_comp, rtol=1e-5, atol=1e-5
                            )

                        # 4. Positive literal diffusion_coeff=0.1 with dynamic=True
                        #    (must not dispatch to aten::randn.generator with SymInt shape).
                        s_diff = SDESolver(
                            lambda x, t: 0.25 * x, scheduler=LinearVPScheduler()
                        )
                        c_diff = torch.compile(
                            lambda x: s_diff.sample(x, None, diffusion_coeff=0.1),
                            fullgraph=True,
                            dynamic=True,
                            backend=backend,
                        )
                        with torch.random.fork_rng(
                            devices=(
                                [torch.cuda.current_device()] if dev == "cuda" else []
                            )
                        ):
                            if dev == "cuda":
                                torch.cuda.manual_seed(17)
                            else:
                                torch.default_generator.manual_seed(17)
                            for x_in in (x7, x11_strided):
                                out_d = c_diff(x_in)
                                self.assertEqual(out_d.shape, x_in.shape)
                                self.assertTrue(torch.isfinite(out_d).all())
                    finally:
                        torch._dynamo.reset()

                    # Validation remains strict (nan/inf/-inf/negative still raise ValueError).
                    for bad_g in (
                        float("nan"),
                        float("inf"),
                        float("-inf"),
                        -0.1,
                        10**400,
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "diffusion_coeff must be (finite|>= 0)"
                        ):
                            s.sample(
                                torch.ones((2, 3), device=dev),
                                None,
                                diffusion_coeff=bad_g,
                            )

    def test_differentiable_wider_time_grid_default_casts_and_true_preserves(
        self,
    ) -> None:
        """Verify None/False cast t to x_init.dtype for a differentiable wider time_grid in every AD mode, and True gives exact time derivatives."""
        torch_mm = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                seen_dt: list[torch.dtype] = []

                def _vel(x: Tensor, t: Tensor) -> Tensor:
                    seen_dt.append(t.dtype)
                    return torch.ones_like(x, dtype=torch.float32) * (
                        4096.0 * t.float()
                    )

                solver = SDESolver(_vel)
                x = torch.zeros((1, 32), device=dev, dtype=torch.float16)

                def _grid(u: Tensor) -> Tensor:
                    return torch.stack([u.new_zeros(()), u, u.new_ones(())])

                # 1. Reverse mode at u = 0.5: z.sum() = 32 * 4096 * u * (1 - u), so
                #    d/du = 131072 * (1 - 2u) = 0. Through a float16 t the model's own
                #    backward rounds the time gradient to float16 and overflows to inf.
                for ptd in (None, False, True):
                    u = torch.tensor(0.5, device=dev, requires_grad=True)
                    seen_dt.clear()
                    z = solver.sample(
                        x,
                        None,
                        time_grid=_grid(u),
                        enable_grad=True,
                        preserve_time_dtype=ptd,
                    )
                    want_dt = torch.float32 if ptd else torch.float16
                    self.assertEqual(seen_dt, [want_dt, want_dt])
                    (gu,) = torch.autograd.grad(z.sum(), (u,))
                    if ptd:
                        torch.testing.assert_close(
                            gu, torch.zeros((), device=dev), rtol=0.0, atol=1e-5
                        )
                    else:
                        self.assertTrue(bool(torch.isinf(gu)))

                # 2. Forward mode at u = 0.5 + 2^-13: the analytic tangent is -1.0, while
                #    a float16 t (0.5 + 2^-13 rounds to 0.5) gives -0.5. None and False
                #    must agree in every mode, eager and compiled. Prebuild grids and
                #    tangents outside transforms so compiled jvp(vmap) avoids torch.stack
                #    inside functorch across PyTorch 2.4-2.16.
                g_j = torch.tensor([0.0, 0.5 + 2.0**-13, 1.0], device=dev)
                t_j = torch.tensor([0.0, 1.0, 0.0], device=dev)
                gb = torch.tensor(
                    [[0.0, 0.4, 1.0], [0.0, 0.5 + 2.0**-13, 1.0]], device=dev
                )
                tb = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=dev)

                def _f_grid(g_in: Tensor, ptd: Optional[bool]) -> Tensor:
                    return solver.sample(
                        x,
                        None,
                        time_grid=g_in,
                        enable_grad=True,
                        preserve_time_dtype=ptd,
                    )[0, 0].float()

                def _jvp(g_in: Tensor, tang_in: Tensor, ptd: Optional[bool]) -> Tensor:
                    return torch.func.jvp(
                        lambda g_arg: _f_grid(g_arg, ptd), (g_in,), (tang_in,)
                    )[1]

                def _jvp_vmap(
                    g_in: Tensor, tang_in: Tensor, ptd: Optional[bool]
                ) -> Tensor:
                    return torch.func.jvp(
                        torch.func.vmap(lambda g_arg: _f_grid(g_arg, ptd)),
                        (g_in,),
                        (tang_in,),
                    )[1][1]

                for ptd, want_tan in ((None, -0.5), (False, -0.5), (True, -1.0)):
                    want = torch.tensor(want_tan, device=dev)
                    with torch.autograd.forward_ad.dual_level():
                        g_dual = torch.autograd.forward_ad.make_dual(g_j, t_j)
                        tan_dual = torch.autograd.forward_ad.unpack_dual(
                            _f_grid(g_dual, ptd)
                        ).tangent
                    self.assertIsNotNone(tan_dual)
                    if tan_dual is not None:
                        torch.testing.assert_close(tan_dual, want, rtol=0.0, atol=1e-3)
                    torch.testing.assert_close(
                        _jvp(g_j, t_j, ptd), want, rtol=0.0, atol=1e-3
                    )
                    if torch_mm >= (2, 4):
                        try:
                            for fn, g_arg, tang_arg in (
                                (_jvp, g_j, t_j),
                                (_jvp_vmap, gb, tb),
                            ):
                                compiled = torch.compile(
                                    lambda a, b, fn=fn, ptd=ptd: fn(a, b, ptd),
                                    backend="aot_eager",
                                    fullgraph=True,
                                )
                                torch.testing.assert_close(
                                    compiled(g_arg, tang_arg),
                                    want,
                                    rtol=0.0,
                                    atol=1e-3,
                                )
                        finally:
                            torch._dynamo.reset()

                # 3. A model that concatenates x and t into one low-precision layer keeps
                #    working under the default, and its output does not depend on
                #    whether time_grid requires grad.
                lp = torch.float16 if dev == "cuda" else torch.bfloat16
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(0)
                    w_lp = torch.randn(4, 5).to(device=dev, dtype=lp)
                    x_lp = torch.randn(8, 4).to(device=dev, dtype=lp)
                cat_solver = SDESolver(
                    lambda x, t: torch.nn.functional.linear(
                        torch.cat([x, t.reshape(1, 1).expand(x.shape[0], 1)], dim=-1),
                        w_lp,
                    )
                )
                tg = torch.tensor([0.0, 0.25, 0.5 + 2.0**-13, 1.0], device=dev)
                out_rg = cat_solver.sample(
                    x_lp,
                    None,
                    time_grid=tg.clone().requires_grad_(True),
                    enable_grad=True,
                )
                out_det = cat_solver.sample(x_lp, None, time_grid=tg, enable_grad=True)
                self.assertTrue(torch.equal(out_rg, out_det))

                # 4. Compiled pure vmap over a detached wider time_grid must match the
                #    stacked scalar loop (t cast to float16 -> [0, 0]).
                if torch_mm >= (2, 4):
                    s_vm = SDESolver(
                        lambda x, t: x.float() + torch.relu(8192.0 * (t.float() - 0.5))
                    )
                    xs_vm = torch.zeros(
                        (2, 1, 32), device=dev, dtype=torch.float16, requires_grad=True
                    )
                    gs_vm = torch.tensor(
                        [[0.0, 0.5 + 2.0**-13, 1.0], [0.0, 0.5 + 2.0**-14, 1.0]],
                        device=dev,
                    )
                    try:
                        c_pure_vmap = torch.compile(
                            torch.func.vmap(
                                lambda xi, gi: s_vm.sample(
                                    xi, None, time_grid=gi, enable_grad=True
                                )
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        vm_got = c_pure_vmap(xs_vm, gs_vm)[:, 0, 0]
                    finally:
                        torch._dynamo.reset()
                    vm_ref = torch.stack(
                        [
                            s_vm.sample(
                                xs_vm[i], None, time_grid=gs_vm[i], enable_grad=True
                            )[0, 0]
                            for i in range(2)
                        ]
                    )
                    self.assertTrue(torch.equal(vm_got, vm_ref))

    def test_linear_vp_domain_vmap_time_grid_compiled_step_size_and_scan_hardening(
        self,
    ) -> None:
        """Verify LinearVP domain NaN, vmap time_grid, fullgraph step_size compile, and VP/Poly edge fixes."""
        lvp = LinearVPScheduler()
        x = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64, requires_grad=True)
        s = torch.tensor([[0.5], [0.5], [0.5]], dtype=torch.float64, requires_grad=True)
        t_out = torch.tensor(
            [float("inf"), 2.0, 0.5], dtype=torch.float64, requires_grad=True
        )
        # 1. LinearVP score_to_velocity & velocity_to_score return NaN for +-inf and |t| > 1 with finite valid grad
        v_lvp = score_to_velocity(s, x, t_out, lvp)
        self.assertTrue(torch.isnan(v_lvp[0]).all() and torch.isnan(v_lvp[1]).all())
        torch.testing.assert_close(v_lvp[2], torch.tensor([7.0], dtype=torch.float64))
        (gt_v,) = torch.autograd.grad(v_lvp[2].sum(), (t_out,), retain_graph=True)
        self.assertTrue(torch.isfinite(gt_v).all())
        torch.testing.assert_close(
            gt_v[:2], torch.zeros(2, dtype=torch.float64), rtol=0.0, atol=0.0
        )
        sc_lvp = velocity_to_score(s, x, t_out, lvp)
        self.assertTrue(torch.isnan(sc_lvp[0]).all() and torch.isnan(sc_lvp[1]).all())
        self.assertTrue(torch.isfinite(sc_lvp[2]).all())
        # SDESolver preflight also rejects a LinearVP grid beyond |t| = 1 at 0 model calls
        for method_lvp in ("euler_maruyama", "heun"):
            calls_lvp = [0]

            def _count_lvp(x: Tensor, t: Tensor) -> Tensor:
                calls_lvp[0] += 1
                return 0.5 * x

            with self.assertRaisesRegex(ValueError, "time domain"):
                SDESolver(_count_lvp, scheduler=LinearVPScheduler()).sample(
                    torch.ones((2, 1)),
                    None,
                    method=method_lvp,
                    time_grid=torch.tensor([0.0, 1.2, 1.5]),
                    diffusion_coeff=0.1,
                )
            self.assertEqual(calls_lvp[0], 0)

        # 2. Uncompiled vmap over time_grid (both step_size=None and singular_hit path) has no .item() crash
        solver_vm = SDESolver(lambda x, t: x * (1.0 + t), scheduler=CondOTScheduler())
        xs_vm = torch.ones((2, 1, 2))
        gs_vm = torch.tensor([[0.0, 0.5, 0.9], [0.0, 0.25, 0.8]])
        out_vm = torch.func.vmap(
            lambda xi, gi: solver_vm.sample(xi, None, time_grid=gi, diffusion_coeff=0.0)
        )(xs_vm, gs_vm)
        self.assertEqual(tuple(out_vm.shape), (2, 1, 2))
        for i_vm in range(2):
            torch.testing.assert_close(
                out_vm[i_vm],
                solver_vm.sample(
                    xs_vm[i_vm], None, time_grid=gs_vm[i_vm], diffusion_coeff=0.0
                ),
                rtol=0.0,
                atol=0.0,
            )

        # 3. torch.compile(fullgraph=True) with step_size=0.25 and default time_grid=None
        solver_ss = SDESolver(lambda x, t: 0.5 * x, scheduler=LinearVPScheduler())
        try:
            c_ss = torch.compile(
                lambda xi: solver_ss.sample(xi, step_size=0.25, diffusion_coeff=0.0),
                backend="aot_eager",
                fullgraph=True,
            )
            x_ss = torch.ones((2, 3))
            torch.testing.assert_close(
                c_ss(x_ss),
                solver_ss.sample(x_ss, step_size=0.25, diffusion_coeff=0.0),
                rtol=0.0,
                atol=0.0,
            )
            # Compiled step_size with a custom time_grid (fullgraph=False) graph-breaks
            # into the host-side subdivision and matches eager.
            g_cus = torch.tensor([0.0, 0.5, 1.0])
            c_cus = torch.compile(
                lambda xi, g: solver_ss.sample(xi, step_size=0.25, time_grid=g),
                backend="aot_eager",
            )
            try:
                got_cus = c_cus(x_ss, g_cus)
            except ValueError as exc:
                self.fail(f"compiled step_size with a custom time_grid raised: {exc}")
            torch.testing.assert_close(
                got_cus,
                solver_ss.sample(x_ss, step_size=0.25, time_grid=g_cus),
                rtol=0.0,
                atol=0.0,
            )
        finally:
            torch._dynamo.reset()

        # 4. Tiny step_size raises ValueError instead of OverflowError/OOM, and default
        #    [0, 1] grid pins exact t = 1.0 (so CondOT Heun with g > 0 fails preflight
        #    at 0 model calls even when CUDA div_scalar rounds n * (1 / n) < 1.0)
        with self.assertRaises(ValueError):
            solver_ss.sample(torch.ones((1, 2)), step_size=1e-320)
        with self.assertRaises(ValueError):
            solver_ss.sample(
                torch.ones((1, 2)), step_size=1e-320, time_grid=torch.tensor([0.0, 1.0])
            )
        devs_pin = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev_p in devs_pin:
            for dt_pin, step_pin in (
                (torch.float32, 1.0 / 40.75),
                (torch.float64, 1.0 / 48.75),
            ):
                calls = [0]

                def _count_vel(x: Tensor, t: Tensor) -> Tensor:
                    calls[0] += 1
                    return torch.ones_like(x)

                s_pin = SDESolver(_count_vel, scheduler=CondOTScheduler())
                with self.assertRaises(ValueError):
                    s_pin.sample(
                        torch.zeros((2, 1), device=dev_p, dtype=dt_pin),
                        step_size=step_pin,
                        method="heun",
                        diffusion_coeff=0.125,
                    )
                self.assertEqual(calls[0], 0)

        # 5. VP(b_min == b_max) uses beta == b exactly; Poly(2) at t=-0.9 stays finite;
        #    CondOT score_to_velocity at t=1e-25 with x+s==0 has finite backward grad
        vp_eq = VPScheduler(beta_min=2.0, beta_max=2.0)
        # VP(b, b): beta(t) == b exactly, so the score (2 / beta) * u - x is the same
        # at every t in [0, 1] (b * t + b * (1 - t) rounds differently for b = 0.1).
        t_grid_eq = torch.linspace(0.0, 1.0, 1001)
        sc_eq = velocity_to_score(
            torch.full((1001, 1), 0.3),
            torch.ones(1001, 1),
            t_grid_eq,
            VPScheduler(beta_min=0.1, beta_max=0.1),
        )
        torch.testing.assert_close(
            sc_eq, sc_eq[:1].expand_as(sc_eq), rtol=0.0, atol=0.0
        )
        for conv_fn in (velocity_to_score, score_to_velocity):
            t_eq = torch.tensor([0.25, 0.75], requires_grad=True)
            out_eq = conv_fn(
                torch.tensor([[0.5], [1.0]]), torch.ones(2, 1), t_eq, vp_eq
            )
            (gt_eq,) = torch.autograd.grad(out_eq.sum(), (t_eq,))
            torch.testing.assert_close(
                gt_eq, torch.zeros_like(t_eq), rtol=0.0, atol=0.0
            )
        sc_neg = velocity_to_score(
            torch.ones(1, 2),
            torch.ones(1, 2),
            torch.tensor([-0.9]),
            PolynomialConvexScheduler(n=2.0),
        )
        self.assertTrue(torch.isfinite(sc_neg).all())
        t_tiny = torch.tensor([1e-25], dtype=torch.float32, requires_grad=True)
        x_z = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
        s_z = torch.tensor([[-1.0]], dtype=torch.float32, requires_grad=True)
        v_z = score_to_velocity(s_z, x_z, t_tiny, CondOTScheduler())
        (gt_z,) = torch.autograd.grad(v_z.sum(), (t_tiny,))
        self.assertTrue(torch.isfinite(gt_z).all())
        # Poly(0.5) at t=finfo.tiny: x=6 keeps 3/t finite AND x=min_subnormal avoids n*x underflow!
        for dt_p, exp_sub in ((torch.float32, 2.0**-24), (torch.float64, 2.0**-53)):
            finfo_p = torch.finfo(dt_p)
            t_min = float(finfo_p.tiny)
            x_sub = float(finfo_p.tiny) * float(finfo_p.eps)
            v_p5 = score_to_velocity(
                torch.zeros((2, 1), dtype=dt_p),
                torch.tensor([[6.0], [x_sub]], dtype=dt_p),
                torch.tensor([t_min, t_min], dtype=dt_p),
                PolynomialConvexScheduler(n=0.5),
            )
            torch.testing.assert_close(
                v_p5,
                torch.tensor([[3.0 / t_min], [exp_sub]], dtype=dt_p),
                rtol=1e-5,
                atol=0.0,
            )
        # Extreme tiny n (n * scale < 1): x=finfo.tiny, t=finfo.tiny keeps y=n and gt=-n/t exact
        for dt_tn, n_tn in ((torch.float32, 2.0**-100), (torch.float64, 2.0**-600)):
            t_min_n = float(torch.finfo(dt_tn).tiny)
            x_tn = torch.tensor([[t_min_n]], dtype=dt_tn, requires_grad=True)
            t_tn = torch.tensor([t_min_n], dtype=dt_tn, requires_grad=True)
            v_tn = score_to_velocity(
                torch.zeros_like(x_tn),
                x_tn,
                t_tn,
                PolynomialConvexScheduler(n=n_tn),
            )
            torch.testing.assert_close(
                v_tn, torch.tensor([[n_tn]], dtype=dt_tn), rtol=1e-5, atol=0.0
            )
            (gt_tn,) = torch.autograd.grad(v_tn.sum(), (t_tn,))
            torch.testing.assert_close(
                gt_tn,
                torch.tensor([-n_tn / t_min_n], dtype=dt_tn),
                rtol=1e-5,
                atol=0.0,
            )
            # Rows where numer / t overflows (subnormal t): d/dx = n / t stays finite
            t_sub = float(torch.finfo(dt_tn).tiny) * float(torch.finfo(dt_tn).eps) * 4
            x_q = torch.ones((1, 1), dtype=dt_tn, requires_grad=True)
            v_q = score_to_velocity(
                torch.zeros_like(x_q),
                x_q,
                torch.tensor([t_sub], dtype=dt_tn),
                PolynomialConvexScheduler(n=n_tn),
            )
            (gx_q,) = torch.autograd.grad(v_q.sum(), (x_q,))
            exp_q = torch.tensor([[n_tn / t_sub]], dtype=dt_tn)
            torch.testing.assert_close(v_q.detach(), exp_q, rtol=1e-5, atol=0.0)
            torch.testing.assert_close(gx_q, exp_q, rtol=1e-5, atol=0.0)
        # Reusing scale on q_ovf rows keeps large |numer| near fmax finite (even just above 2^-600)
        n_next = math.nextafter(2.0**-600, 1.0)
        v_nx = score_to_velocity(
            torch.zeros((1, 1), dtype=torch.float64),
            torch.full(
                (1, 1), float(torch.finfo(torch.float64).max), dtype=torch.float64
            ),
            torch.tensor([2.0**-550], dtype=torch.float64),
            PolynomialConvexScheduler(n=n_next),
        )
        self.assertTrue(torch.isfinite(v_nx).all())
        # A subnormal numer (min_subnormal at t = finfo.tiny) with a non-dyadic extreme n
        # keeps n * (numer / t) exact instead of rounding numer * (n * scale)
        for dt_sn, n_sn in ((torch.float32, 3e-31), (torch.float64, 3e-301)):
            fi_sn = torch.finfo(dt_sn)
            x_sn = float(fi_sn.tiny) * float(fi_sn.eps)
            v_sn = score_to_velocity(
                torch.zeros((1, 1), dtype=dt_sn),
                torch.full((1, 1), x_sn, dtype=dt_sn),
                torch.tensor([float(fi_sn.tiny)], dtype=dt_sn),
                PolynomialConvexScheduler(n=n_sn),
            )
            torch.testing.assert_close(
                v_sn,
                torch.tensor([[n_sn * (x_sn / float(fi_sn.tiny))]], dtype=dt_sn),
                rtol=1e-5,
                atol=0.0,
            )

        # Regression subtests for extreme tiny n range/VJP/sibling-isolation/jvp/compile cases:
        r_ext = 1.0 + 2.0**-24 + 2.0**-48
        # 1. fp32 near-fmax forward with non-dyadic subnormal-scale n
        t_r1 = torch.tensor([2.0**-127], dtype=torch.float32)
        x_r1 = torch.tensor([[2.0**128 * (1.0 - 2.0**-23)]], dtype=torch.float32)
        v_r1 = score_to_velocity(
            torch.zeros_like(x_r1),
            x_r1,
            t_r1,
            PolynomialConvexScheduler(n=2.0**-127 * r_ext),
        )
        torch.testing.assert_close(
            v_r1,
            torch.tensor(
                [[float(torch.finfo(torch.float32).max)]], dtype=torch.float32
            ),
            rtol=1e-6,
            atol=0.0,
        )
        # 2. fp32 near-fmax time VJP with non-dyadic subnormal-scale n
        t_r2 = torch.tensor([2.0**-127], dtype=torch.float32, requires_grad=True)
        x_r2 = torch.tensor([[4.0 * (1.0 - 2.0**-23)]], dtype=torch.float32)
        v_r2 = score_to_velocity(
            torch.zeros_like(x_r2),
            x_r2,
            t_r2,
            PolynomialConvexScheduler(n=2.0**-128 * r_ext),
        )
        (gt_r2,) = torch.autograd.grad(v_r2.sum(), (t_r2,))
        torch.testing.assert_close(
            gt_r2,
            torch.tensor([-float(torch.finfo(torch.float32).max)], dtype=torch.float32),
            rtol=1e-6,
            atol=0.0,
        )
        # 3. fp32 n = 2^-151: coordinate 0 recovers 2^95 AND unselected sibling grad(v[0,1], t) == 0
        t_r3 = torch.tensor([2.0**-126], dtype=torch.float32, requires_grad=True)
        x_r3 = torch.tensor([[2.0**120, 0.0]], dtype=torch.float32)
        v_r3 = score_to_velocity(
            torch.zeros_like(x_r3),
            x_r3,
            t_r3,
            PolynomialConvexScheduler(n=2.0**-151),
        )
        torch.testing.assert_close(
            v_r3.detach(),
            torch.tensor([[2.0**95, 0.0]], dtype=torch.float32),
            rtol=1e-6,
            atol=0.0,
        )
        (gt_r3,) = torch.autograd.grad(v_r3[0, 1], (t_r3,))
        self.assertEqual(gt_r3[0].item(), 0.0)
        # Subnormal fp64 sibling isolation (bypasses t_safe.pow(n) backward overflow)
        t_r3b = torch.tensor(
            [
                float(torch.finfo(torch.float64).tiny)
                * float(torch.finfo(torch.float64).eps)
                * 4
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        x_r3b = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        v_r3b = score_to_velocity(
            torch.zeros_like(x_r3b),
            x_r3b,
            t_r3b,
            PolynomialConvexScheduler(n=2.0**-600),
        )
        (gt_r3b,) = torch.autograd.grad(v_r3b[0, 1], (t_r3b,))
        self.assertEqual(gt_r3b[0].item(), 0.0)
        # 4. Scaled tiny cotangent time VJP in fp64 (n = g = 2^-1074) and fp32 (n = g = 2^-149)
        for dt_g, n_g, t_gv, x_gv, exp_gt in (
            (torch.float64, 2.0**-1074, 2.0**-538, 2.0**487, -(2.0**-585)),
            (torch.float32, 2.0**-149, 2.0**-76, 2.0**53, -(2.0**-93)),
        ):
            t_g = torch.tensor([t_gv], dtype=dt_g, requires_grad=True)
            x_g = torch.tensor([[x_gv]], dtype=dt_g)
            v_g = score_to_velocity(
                torch.zeros_like(x_g),
                x_g,
                t_g,
                PolynomialConvexScheduler(n=n_g),
            )
            (gt_g,) = torch.autograd.grad(
                v_g, (t_g,), grad_outputs=torch.full_like(v_g, n_g)
            )
            torch.testing.assert_close(
                gt_g, torch.tensor([exp_gt], dtype=dt_g), rtol=1e-5, atol=0.0
            )
        # 5. Stationary Hessian, mixed jvp(grad), single/joint jvp, and compiled jvp/backward
        for dt_h, n_h in ((torch.float32, 2.0**-100), (torch.float64, 2.0**-600)):
            x_h = torch.tensor([[1.0]], dtype=dt_h, requires_grad=True)
            t_h = torch.tensor([n_h], dtype=dt_h)
            v_h = score_to_velocity(
                torch.zeros_like(x_h), x_h, t_h, PolynomialConvexScheduler(n=n_h)
            )
            (g1_h,) = torch.autograd.grad(
                ((v_h - 1.0) ** 2).sum(), (x_h,), create_graph=True
            )
            (g2_h,) = torch.autograd.grad(g1_h.sum(), (x_h,))
            torch.testing.assert_close(
                g2_h, torch.tensor([[2.0]], dtype=dt_h), rtol=1e-5, atol=0.0
            )
            # Batched VJP (is_grads_batched=True) and mixed d^2 v / (dx dt) = -n / t^2 at x = [0, 1]
            x_bm = torch.tensor([[0.0, 1.0]], dtype=dt_h, requires_grad=True)
            t_bm = torch.tensor([0.5], dtype=dt_h, requires_grad=True)
            v_bm = score_to_velocity(
                torch.zeros_like(x_bm), x_bm, t_bm, PolynomialConvexScheduler(n=n_h)
            )
            gx_b, gt_b = torch.autograd.grad(
                v_bm,
                (x_bm, t_bm),
                grad_outputs=torch.eye(2, dtype=dt_h).view(2, 1, 2),
                is_grads_batched=True,
                retain_graph=True,
            )
            self.assertTrue(torch.isfinite(gx_b).all() and torch.isfinite(gt_b).all())
            (gt_m,) = torch.autograd.grad(v_bm.sum(), (t_bm,), create_graph=True)
            (gxt_m,) = torch.autograd.grad(gt_m.sum(), (x_bm,))
            torch.testing.assert_close(
                gxt_m,
                torch.full_like(x_bm, -n_h / 0.25),
                rtol=1e-5,
                atol=0.0,
            )
        # Nonzero-score fp32 tiny-n preserves (1 - t^n) * s after widening to float64
        v_nzs = score_to_velocity(
            torch.tensor([[2.0**120]], dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
            torch.tensor([2.0**-126], dtype=torch.float32),
            PolynomialConvexScheduler(n=2.0**-151),
        )
        torch.testing.assert_close(
            v_nzs,
            torch.tensor([[1.2120381e-15]], dtype=torch.float32),
            rtol=1e-4,
            atol=0.0,
        )
        sched_ex = PolynomialConvexScheduler(n=2.0**-600)
        sched_g64 = PolynomialConvexScheduler(n=2.0**-1074)
        x_ex = torch.tensor([[1.5]], dtype=torch.float64)
        s_ex = torch.zeros_like(x_ex)
        t_ex = torch.tensor([2.0**-600], dtype=torch.float64)
        # func.grad / jacrev / vjp(2^100) at x = 2^1023, jvp at x = 2^-1074, vjp at n = g = 2^-1074
        x_big = torch.tensor([[2.0**1023]], dtype=torch.float64)
        dx_fg = torch.func.grad(
            lambda xx: score_to_velocity(torch.zeros_like(xx), xx, t_ex, sched_ex).sum()
        )(x_big)
        dx_jr = torch.func.jacrev(
            lambda xx: score_to_velocity(torch.zeros_like(xx), xx, t_ex, sched_ex).sum()
        )(x_big)
        torch.testing.assert_close(dx_fg, torch.ones_like(x_big), rtol=1e-6, atol=0.0)
        torch.testing.assert_close(dx_jr, torch.ones_like(x_big), rtol=1e-6, atol=0.0)
        vjp_big = torch.func.vjp(
            lambda xx: score_to_velocity(torch.zeros_like(xx), xx, t_ex, sched_ex),
            x_big,
        )[1]
        torch.testing.assert_close(
            vjp_big(torch.full_like(x_big, 2.0**100))[0],
            torch.full_like(x_big, 2.0**100),
            rtol=1e-6,
            atol=0.0,
        )
        x_min = torch.tensor([[2.0**-1074]], dtype=torch.float64)
        jvp_min = torch.func.jvp(
            lambda xx: score_to_velocity(torch.zeros_like(xx), xx, t_ex, sched_ex),
            (x_min,),
            (torch.ones_like(x_min),),
        )[1]
        torch.testing.assert_close(jvp_min, torch.ones_like(x_min), rtol=1e-6, atol=0.0)
        vjp_t2 = torch.func.vjp(
            lambda tt: score_to_velocity(
                torch.zeros((1, 1), dtype=torch.float64),
                torch.tensor([[2.0**487]], dtype=torch.float64),
                tt,
                sched_g64,
            ),
            torch.tensor([2.0**-538], dtype=torch.float64),
        )[1]
        torch.testing.assert_close(
            vjp_t2(torch.full((1, 1), 2.0**-1074, dtype=torch.float64))[0],
            torch.tensor([-(2.0**-585)], dtype=torch.float64),
            rtol=1e-5,
            atol=0.0,
        )
        # make_fx (real/fake/symbolic) traced under no_grad replayed with grad on both cases
        from torch.fx.experimental.proxy_tensor import make_fx

        for mode_fx in ("real", "fake", "symbolic"):
            with torch.no_grad():
                gm1 = make_fx(
                    lambda xx, tt: score_to_velocity(
                        torch.zeros_like(xx), xx, tt, sched_ex
                    ),
                    tracing_mode=mode_fx,
                )(
                    torch.ones((1, 1), dtype=torch.float64),
                    torch.tensor([0.5], dtype=torch.float64),
                )
                gm2 = make_fx(
                    lambda xx, tt: score_to_velocity(
                        torch.zeros_like(xx), xx, tt, sched_g64
                    ),
                    tracing_mode=mode_fx,
                )(
                    torch.ones((1, 1), dtype=torch.float64),
                    torch.tensor([0.5], dtype=torch.float64),
                )
            x1_r = x_big.clone().requires_grad_(True)
            (gx1_r,) = torch.autograd.grad(gm1(x1_r, t_ex).sum(), (x1_r,))
            torch.testing.assert_close(
                gx1_r, torch.ones_like(x1_r), rtol=1e-6, atol=0.0
            )
            t2_r = torch.tensor([2.0**-538], dtype=torch.float64, requires_grad=True)
            v2_r = gm2(torch.tensor([[2.0**487]], dtype=torch.float64), t2_r)
            (gt2_r,) = torch.autograd.grad(
                v2_r, (t2_r,), grad_outputs=torch.full_like(v2_r, 2.0**-1074)
            )
            torch.testing.assert_close(
                gt2_r,
                torch.tensor([-(2.0**-585)], dtype=torch.float64),
                rtol=1e-5,
                atol=0.0,
            )
        if hasattr(torch.jit, "trace"):
            tr_ex = torch.jit.trace(
                lambda xx, tt: score_to_velocity(
                    torch.zeros_like(xx), xx, tt, sched_ex
                ),
                (
                    torch.ones((1, 1), dtype=torch.float64),
                    torch.tensor([0.5], dtype=torch.float64),
                ),
            )
            x1_tr = x_big.clone().requires_grad_(True)
            (gx1_tr,) = torch.autograd.grad(tr_ex(x1_tr, t_ex).sum(), (x1_tr,))
            torch.testing.assert_close(
                gx1_tr, torch.ones_like(x1_tr), rtol=1e-6, atol=0.0
            )
        jvp_grad_ex = torch.func.jvp(
            lambda tt: torch.func.grad(
                lambda xx: score_to_velocity(
                    torch.zeros_like(xx), xx, tt, sched_ex
                ).sum()
            )(torch.ones((1, 1), dtype=torch.float64)),
            (t_ex,),
            (t_ex,),
        )[1]
        torch.testing.assert_close(
            jvp_grad_ex,
            torch.tensor([[-1.0]], dtype=torch.float64),
            rtol=1e-6,
            atol=0.0,
        )
        jvp_x = torch.func.jvp(
            lambda xx: score_to_velocity(s_ex, xx, t_ex, sched_ex),
            (x_ex.clone().requires_grad_(True),),
            (torch.ones_like(x_ex),),
        )[1]
        torch.testing.assert_close(
            jvp_x, torch.tensor([[1.0]], dtype=torch.float64), rtol=1e-6, atol=0.0
        )
        jvp_t = torch.func.jvp(
            lambda tt: score_to_velocity(s_ex, x_ex, tt, sched_ex),
            (t_ex.clone().requires_grad_(True),),
            (torch.full_like(t_ex, 2.0**-600),),
        )[1]
        torch.testing.assert_close(
            jvp_t, torch.tensor([[-1.5]], dtype=torch.float64), rtol=1e-6, atol=0.0
        )
        try:
            torch_mm = tuple(
                int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
            )
            if torch_mm >= (2, 4):
                comp_jvp = torch.compile(
                    lambda xx, tt: torch.func.jvp(
                        lambda a, b: score_to_velocity(
                            torch.zeros_like(a), a, b, sched_ex
                        ),
                        (xx, tt),
                        (torch.ones_like(xx), tt),
                    )[1],
                    fullgraph=True,
                    backend="aot_eager",
                )
                torch.testing.assert_close(
                    comp_jvp(
                        x_ex.clone().requires_grad_(True),
                        t_ex.clone().requires_grad_(True),
                    ),
                    torch.tensor([[-0.5]], dtype=torch.float64),
                    rtol=1e-6,
                    atol=0.0,
                )
            for dt_c, n_c in ((torch.float32, 2.0**-100), (torch.float64, 2.0**-600)):
                p_c = PolynomialConvexScheduler(n=n_c)
                comp_c = torch.compile(
                    lambda xx, tt, _p=p_c: score_to_velocity(
                        torch.zeros_like(xx), xx, tt, _p
                    ),
                    fullgraph=True,
                    backend="aot_eager",
                )
                x_c = torch.tensor([[0.0, 1.0]], dtype=dt_c, requires_grad=True)
                t_c = torch.tensor([n_c], dtype=dt_c)
                (gx_c,) = torch.autograd.grad(comp_c(x_c, t_c).sum(), (x_c,))
                torch.testing.assert_close(
                    gx_c, torch.ones_like(x_c), rtol=1e-6, atol=0.0
                )
            comp_g64 = torch.compile(
                lambda xx, tt: score_to_velocity(
                    torch.zeros_like(xx), xx, tt, sched_g64
                ),
                fullgraph=True,
                backend="aot_eager",
            )
            t_cg = torch.tensor([2.0**-538], dtype=torch.float64, requires_grad=True)
            x_cg = torch.tensor([[2.0**487]], dtype=torch.float64)
            v_cg = comp_g64(x_cg, t_cg)
            (gt_cg,) = torch.autograd.grad(
                v_cg, (t_cg,), grad_outputs=torch.full_like(v_cg, 2.0**-1074)
            )
            torch.testing.assert_close(
                gt_cg,
                torch.tensor([-(2.0**-585)], dtype=torch.float64),
                rtol=1e-5,
                atol=0.0,
            )
        finally:
            torch._dynamo.reset()

        # Extreme fp64 n keep main's derivative headroom (zero score, v = n * x / t):
        # unit jvp and a 2^524 cotangent at t = 0.5, off-dyadic t with n = 2^-1074,
        # and a tiny t-tangent on a normal-t row where numer / t overflows.
        for n_e, x_e, t_e, kind, scale_e, want in (
            (2.0**-600, 2.0**100, 0.5, "jvp_x", 1.0, 2.0**-599),
            (2.0**-600, 2.0**100, 0.5, "vjp_x", 2.0**524, 2.0**-75),
            (2.0**-600, 2.0**100, 0.5, "vjp_t", 2.0**524, -(2.0**26)),
            (2.0**-1074, 2.0**180, 0.625, "vjp_t", 1.0, -(2.0**-894) / 0.390625),
            (
                2.0**-1074,
                2.0**-300,
                1.25 * 2.0**-512,
                "vjp_x",
                2.0**-15,
                0.8 * 2.0**-577,
            ),
            (2.0**-600, 2.0**600, 2.0**-540, "jvp_t", 2.0**-1074, -64.0),
        ):
            with self.subTest(n=n_e, x=x_e, t=t_e, kind=kind):
                p_e = PolynomialConvexScheduler(n=n_e)
                xv_e = torch.tensor([[x_e]], dtype=torch.float64)
                tv_e = torch.tensor([t_e], dtype=torch.float64)
                sv_e = torch.zeros_like(xv_e)
                if kind == "jvp_x":
                    got_e = torch.func.jvp(
                        lambda xx: score_to_velocity(sv_e, xx, tv_e, p_e),
                        (xv_e,),
                        (torch.full_like(xv_e, scale_e),),
                    )[1]
                elif kind == "jvp_t":
                    got_e = torch.func.jvp(
                        lambda tt: score_to_velocity(sv_e, xv_e, tt, p_e),
                        (tv_e,),
                        (torch.full_like(tv_e, scale_e),),
                    )[1]
                elif kind == "vjp_x":
                    xv_g = xv_e.clone().requires_grad_(True)
                    v_e = score_to_velocity(sv_e, xv_g, tv_e, p_e)
                    (got_e,) = torch.autograd.grad(
                        v_e, (xv_g,), grad_outputs=torch.full_like(v_e, scale_e)
                    )
                else:
                    tv_g = tv_e.clone().requires_grad_(True)
                    v_e = score_to_velocity(sv_e, xv_e, tv_g, p_e)
                    (got_e,) = torch.autograd.grad(
                        v_e, (tv_g,), grad_outputs=torch.full_like(v_e, scale_e)
                    )
                torch.testing.assert_close(
                    got_e.reshape(()),
                    torch.tensor(want, dtype=torch.float64),
                    rtol=1e-12,
                    atol=0.0,
                )

        # Extreme n near float64 / float32 max, zero score: keep main's rounding of
        # v = n * x / t (finite or inf) on q_ovf rows with subnormal t and under the
        # float32 -> float64 widening (exact v 1/7 ulp below fmax; exact ties to inf).
        x_ceil = float.fromhex("0x1.8e38e38e38e38p+1023")
        for dt_k, n_k, t_k, x_k, want_k in (
            (torch.float64, 9 * 2.0**-1029, 7 * 2.0**-1029, x_ceil, None),
            (torch.float64, 9 * 2.0**-1074, 7 * 2.0**-1074, x_ceil, None),
            (
                torch.float64,
                12 * 2.0**-1074,
                11 * 2.0**-1074,
                float.fromhex("0x1.d555555555555p+1023"),
                math.inf,
            ),
            (
                torch.float32,
                31 * 2.0**-149,
                3 * 2.0**-149,
                3247203 * 2.0**103,
                math.inf,
            ),
        ):
            with self.subTest(dtype=dt_k, n=n_k, t=t_k, x=x_k):
                x_k1 = torch.tensor([[x_k]], dtype=dt_k)
                v_k = score_to_velocity(
                    torch.zeros_like(x_k1),
                    x_k1,
                    torch.tensor([t_k], dtype=dt_k),
                    PolynomialConvexScheduler(n=n_k),
                )
                want_k1 = torch.finfo(dt_k).max if want_k is None else want_k
                self.assertEqual(v_k.item(), want_k1)

        # torch.jit.trace replays keep the q_ovf scaling order (case F: v = 2^472).
        if hasattr(torch.jit, "trace"):
            sch_j = PolynomialConvexScheduler(n=2.0**-600)
            tr_j = torch.jit.trace(
                lambda xx, tt: score_to_velocity(torch.zeros_like(xx), xx, tt, sch_j),
                (
                    torch.ones((1, 1), dtype=torch.float64),
                    torch.tensor([0.5], dtype=torch.float64),
                ),
            )
            v_j = tr_j(
                torch.ones((1, 1), dtype=torch.float64),
                torch.tensor([4 * 2.0**-1074], dtype=torch.float64),
            )
            self.assertEqual(v_j.item(), 2.0**472)

        # float32 extreme n under the float64 widening keeps NaN at t = 0.
        x_z = torch.ones(2, 1)
        v_z = score_to_velocity(
            torch.zeros_like(x_z),
            x_z,
            torch.tensor([0.0, 0.5]),
            PolynomialConvexScheduler(n=2.0**-100),
        )
        self.assertTrue(math.isnan(v_z[0, 0].item()))
        self.assertEqual(v_z[1, 0].item(), 2.0**-99)

        # Ordinary n take the scaled path: <= 14 full-size outputs (fallback gives > 14)
        from torch.utils._python_dispatch import TorchDispatchMode

        class _FullSizeOps(TorchDispatchMode):
            def __init__(self, numel: int) -> None:
                super().__init__()
                self.numel = numel
                self.count = 0
                self.f64 = 0

            def __torch_dispatch__(
                self,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                kw = kwargs if isinstance(kwargs, dict) else {}
                out = func(*args, **kw)  # type: ignore[operator]
                if isinstance(out, torch.Tensor) and out.numel() == self.numel:
                    self.count += 1
                    self.f64 += int(out.dtype == torch.float64)
                return out

        x_ops = torch.linspace(-2.0, 2.0, 64 * 32).reshape(64, 32)
        t_ops = torch.linspace(1e-30, 0.9, 64)
        for sched_ops in (CondOTScheduler(), PolynomialConvexScheduler(n=0.5)):
            rec_ops = _FullSizeOps(x_ops.numel())
            with rec_ops:
                score_to_velocity(-0.5 * x_ops, x_ops, t_ops, sched_ops)
            self.assertLessEqual(rec_ops.count, 14)
            # float32 ordinary n never take the float64 extreme-n widening
            self.assertEqual(rec_ops.f64, 0)

        # Concise extra_repr() shows scheduler class name stably without calling user __repr__
        self.assertEqual(repr(solver_ss), "SDESolver(scheduler=LinearVPScheduler)")
        self.assertEqual(repr(SDESolver(lambda x, t: x)), "SDESolver(scheduler=None)")


if __name__ == "__main__":
    unittest.main()
