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
    VPScheduler,
)


class TestSchedulerRound2EndpointsAndValidation(unittest.TestCase):
    def test_polynomial_rejects_nonfinite_exponent_and_isolates_zero_cusp_grads(
        self,
    ) -> None:
        for bad_n in (float("inf"), float("-inf"), float("nan"), 10**400):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(AssertionError):
                    PolynomialConvexScheduler(bad_n)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="poly_1.0_t0"):
                t = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                out = PolynomialConvexScheduler(1.0)(t)
                torch.testing.assert_close(out.alpha_t, t, rtol=0.0, atol=0.0)
                torch.testing.assert_close(
                    out.d_alpha_t, torch.ones_like(t), rtol=0.0, atol=0.0
                )

            with self.subTest(device=dev, case="poly_1.5_unselected_t0"):
                t = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                out = PolynomialConvexScheduler(1.5)(t)
                (g,) = torch.autograd.grad(out.d_alpha_t[1], (t,))
                self.assertEqual(g[0].item(), 0.0)
                torch.testing.assert_close(
                    g[1].item(), 1.5 * 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )

            with self.subTest(device=dev, case="poly_0.5_unselected_t0"):
                t = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                out = PolynomialConvexScheduler(0.5)(t)
                self.assertEqual(out.alpha_t[0].item(), 0.0)
                self.assertTrue(math.isinf(out.d_alpha_t[0].item()))
                (ga,) = torch.autograd.grad(out.alpha_t[1], (t,), retain_graph=True)
                (gda,) = torch.autograd.grad(out.d_alpha_t[1], (t,))
                self.assertEqual(ga[0].item(), 0.0)
                self.assertEqual(gda[0].item(), 0.0)
                torch.testing.assert_close(
                    ga[1].item(), 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )

            with self.subTest(device=dev, case="poly_2_kappa_inv_unselected_0"):
                k = torch.tensor(
                    [0.0, 0.5], dtype=torch.float64, device=dev, requires_grad=True
                )
                tk = PolynomialConvexScheduler(2.0).kappa_inverse(k)
                (gk,) = torch.autograd.grad(tk[1], (k,))
                self.assertEqual(gk[0].item(), 0.0)
                torch.testing.assert_close(
                    gk[1].item(), 0.5 * (0.5**-0.5), rtol=1e-12, atol=1e-12
                )

    def test_vp_and_linear_vp_isolate_unselected_t_one_grads(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, sched in (
                ("LinearVP", LinearVPScheduler()),
                ("VP_default", VPScheduler(0.1, 20.0)),
                ("VP_declining_1_0", VPScheduler(1.0, 0.0)),
                ("VP_declining_20_01", VPScheduler(20.0, 0.1)),
            ):
                with self.subTest(device=dev, scheduler=name):
                    t = torch.tensor(
                        [0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
                    )
                    out = sched(t)
                    self.assertEqual(out.sigma_t[1].item(), 0.0)
                    self.assertTrue(
                        math.isinf(out.d_sigma_t[1].item())
                        and out.d_sigma_t[1].item() < 0
                    )
                    (gs,) = torch.autograd.grad(out.sigma_t[0], (t,), retain_graph=True)
                    (gds,) = torch.autograd.grad(out.d_sigma_t[0], (t,))
                    self.assertEqual(gs[1].item(), 0.0)
                    self.assertEqual(gds[1].item(), 0.0)
                    self.assertTrue(torch.isfinite(gs).all())
                    self.assertTrue(torch.isfinite(gds).all())

                    # JVP with zero tangent on t = 1.0 must stay finite at t = 1.0.
                    t_j = torch.tensor([0.5, 1.0], dtype=torch.float64, device=dev)
                    v_j = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
                    j_sig = torch.func.jvp(
                        lambda tt: sched(tt).sigma_t, (t_j,), (v_j,)
                    )[1]
                    j_dsig = torch.func.jvp(
                        lambda tt: sched(tt).d_sigma_t, (t_j,), (v_j,)
                    )[1]
                    self.assertEqual(j_sig[1].item(), 0.0)
                    self.assertEqual(j_dsig[1].item(), 0.0)

    def test_half_precision_snr_inverse_endpoints_and_interior_rounding(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, dtype=torch.float16, scheduler="Cosine"):
                snr_inf = torch.tensor([float("inf")], device=dev, dtype=torch.float16)
                t_cos = CosineScheduler().snr_inverse(snr_inf)
                self.assertEqual(t_cos.dtype, torch.float16)
                self.assertEqual(t_cos.item(), 1.0)

            for dt, snr_val in ((torch.float16, 4092.0), (torch.bfloat16, 508.0)):
                with self.subTest(device=dev, dtype=dt, snr=snr_val):
                    snr_t = torch.tensor([snr_val], device=dev, dtype=dt)
                    t_ot = CondOTScheduler().snr_inverse(snr_t)
                    expected = torch.tensor(
                        [snr_val / (1.0 + snr_val)], device=dev, dtype=torch.float32
                    ).to(dtype=dt)
                    self.assertEqual(t_ot.dtype, dt)
                    self.assertEqual(t_ot.item(), expected.item())
