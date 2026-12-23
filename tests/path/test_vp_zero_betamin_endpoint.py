# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.path.scheduler import VPScheduler


class TestVPSchedulerZeroBetaMinEndpoint(unittest.TestCase):
    """Regression tests for removable 0/0 d_sigma_t and sigma_t grad at t=1 when beta_min == 0."""

    def test_d_sigma_and_sigma_autograd_at_and_near_t_one(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for beta_max in (1.0, 2.0, 20.0):
                sched = VPScheduler(beta_min=0.0, beta_max=beta_max)
                expected_end = -math.sqrt(beta_max / 2.0)
                for dtype, atol in (
                    (torch.float16, 2e-2),
                    (torch.bfloat16, 5e-2),
                    (torch.float32, 1e-5),
                    (torch.float64, 1e-12),
                ):
                    with self.subTest(device=dev, beta_max=beta_max, dtype=dtype):
                        eps = torch.finfo(dtype).eps
                        prev_one = 1.0 - eps / 2.0
                        next_one = 1.0 + eps
                        t = torch.tensor(
                            [
                                0.0,
                                0.5,
                                1.0 - 1e-4,
                                prev_one,
                                1.0,
                                next_one,
                                1.5,
                            ],
                            device=dev,
                            dtype=dtype,
                            requires_grad=True,
                        )
                        out = sched(t)
                        self.assertTrue(torch.isfinite(out.sigma_t).all())
                        self.assertTrue(torch.isfinite(out.d_sigma_t).all())
                        self.assertEqual(out.sigma_t[4].item(), 0.0)
                        torch.testing.assert_close(
                            out.d_sigma_t[4],
                            torch.tensor(expected_end, device=dev, dtype=dtype),
                            rtol=0.0,
                            atol=atol,
                        )
                        # Symmetric positive slope for t > 1.
                        self.assertGreater(out.d_sigma_t[5].item(), 0.0)
                        self.assertGreater(out.d_sigma_t[6].item(), 0.0)

                        # Reverse-mode autograd through sigma_t must be finite and match d_sigma_t.
                        (grad_sigma,) = torch.autograd.grad(
                            out.sigma_t.sum(), (t,), retain_graph=True
                        )
                        self.assertTrue(torch.isfinite(grad_sigma).all())
                        torch.testing.assert_close(
                            grad_sigma, out.d_sigma_t, rtol=0.0, atol=atol
                        )

                        # Reverse-mode autograd through d_sigma_t must stay finite everywhere.
                        (grad_dsigma,) = torch.autograd.grad(out.d_sigma_t.sum(), (t,))
                        self.assertTrue(torch.isfinite(grad_dsigma).all())
                        self.assertEqual(grad_dsigma[4].item(), 0.0)
                        if dtype == torch.float64:
                            # Near t = 1-, d^2(sigma)/dt^2 = -0.75 * sqrt(B/2) * B * (1 - t) + O((1-t)^3).
                            dt_small = 1.0 - prev_one
                            expected_d2_prev = (
                                -0.75 * math.sqrt(beta_max / 2.0) * beta_max * dt_small
                            )
                            torch.testing.assert_close(
                                grad_dsigma[3],
                                torch.tensor(expected_d2_prev, device=dev, dtype=dtype),
                                rtol=0.0,
                                atol=1e-12,
                            )

                        # Forward-mode JVP through sigma_t at t=1 must match -sqrt(B / 2).
                        t_eval = t.detach()
                        jvp_sigma = torch.func.jvp(
                            lambda x: sched(x).sigma_t,
                            (t_eval,),
                            (torch.ones_like(t_eval),),
                        )[1]
                        self.assertTrue(torch.isfinite(jvp_sigma).all())
                        torch.testing.assert_close(
                            jvp_sigma[4],
                            torch.tensor(expected_end, device=dev, dtype=dtype),
                            rtol=0.0,
                            atol=atol,
                        )

    def test_large_t_overflow_in_float16_does_not_produce_nan(self) -> None:
        sched = VPScheduler(beta_min=0.0, beta_max=20.0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                t = torch.tensor([-4000.0, 4000.0], device=dev, dtype=torch.float16)
                out = sched(t)
                self.assertTrue(torch.isfinite(out.sigma_t).all())
                self.assertTrue(torch.isfinite(out.d_alpha_t).all())
                self.assertTrue(torch.isfinite(out.d_sigma_t).all())
                self.assertEqual(out.sigma_t[0].item(), 1.0)
                self.assertEqual(out.sigma_t[1].item(), 1.0)
                self.assertEqual(out.d_alpha_t[0].item(), 0.0)
                self.assertEqual(out.d_alpha_t[1].item(), 0.0)
                self.assertEqual(out.d_sigma_t[0].item(), 0.0)
                self.assertEqual(out.d_sigma_t[1].item(), 0.0)

    def test_compile_fullgraph_with_zero_beta_min(self) -> None:
        sched = VPScheduler(beta_min=0.0, beta_max=20.0)
        try:
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda x: (sched(x).sigma_t, sched(x).d_sigma_t),
                backend="aot_eager",
                fullgraph=True,
            )
            t = torch.tensor([0.0, 0.5, 1.0 - 1e-4, 1.0], dtype=torch.float32)
            s_c, ds_c = compiled(t)
            out_e = sched(t)
            torch.testing.assert_close(s_c, out_e.sigma_t, rtol=0.0, atol=0.0)
            torch.testing.assert_close(ds_c, out_e.d_sigma_t, rtol=0.0, atol=0.0)
        finally:
            torch._dynamo.reset()

    def test_scaled_fp16_backward_and_default_beta_min_graph_preserved(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # Default beta_min > 0 graph must preserve exact finite fp16 grad for combined loss.
                t0 = torch.tensor(
                    0.0, device=dev, dtype=torch.float16, requires_grad=True
                )
                o0 = VPScheduler()(t0)
                (g0,) = torch.autograd.grad(6000.0 * (o0.alpha_t + o0.d_alpha_t), (t0,))
                self.assertTrue(torch.isfinite(g0).all())
                # Exact analytic value: 6000 * 100.05 * exp(-5.025) = 3944.93 -> fp16 3944.0.
                torch.testing.assert_close(
                    g0,
                    torch.tensor(3944.0, device=dev, dtype=torch.float16),
                    rtol=0.0,
                    atol=8.0,
                )

                # Zero-beta_min scaled backward and large beta_max in fp16 at t=1 must stay exact 0.
                t1 = torch.tensor(
                    1.0, device=dev, dtype=torch.float16, requires_grad=True
                )
                (g1,) = torch.autograd.grad(
                    2048.0 * VPScheduler(0.0, 20.0)(t1).d_sigma_t, (t1,)
                )
                self.assertTrue(torch.isfinite(g1).all())
                self.assertEqual(g1.item(), 0.0)

                t2 = torch.tensor(
                    1.0, device=dev, dtype=torch.float16, requires_grad=True
                )
                (g2,) = torch.autograd.grad(
                    VPScheduler(0.0, 4096.0)(t2).d_sigma_t, (t2,)
                )
                self.assertTrue(torch.isfinite(g2).all())
                self.assertEqual(g2.item(), 0.0)

    def test_bf16_interior_d_sigma_second_derivative_accuracy(self) -> None:
        sched = VPScheduler(beta_min=0.0, beta_max=1.0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                t = torch.tensor(
                    [0.7890625], device=dev, dtype=torch.bfloat16, requires_grad=True
                )
                out = sched(t)
                (g,) = torch.autograd.grad(out.d_sigma_t.sum(), (t,))
                self.assertTrue(torch.isfinite(g).all())
                torch.testing.assert_close(
                    g,
                    torch.tensor([-0.11015028], device=dev, dtype=torch.bfloat16),
                    rtol=0.0,
                    atol=2e-3,
                )

    def test_integer_time_follows_default_dtype_and_zero_snr_inf_time_is_finite(
        self,
    ) -> None:
        sched = VPScheduler(beta_min=0.0, beta_max=20.0)
        # Integer t must follow torch.get_default_dtype() just like beta_min > 0.
        prev_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            out_i = sched(torch.tensor([0, 1]))
            self.assertEqual(out_i.alpha_t.dtype, torch.float64)
            self.assertEqual(out_i.sigma_t.dtype, torch.float64)
            self.assertEqual(out_i.d_alpha_t.dtype, torch.float64)
            self.assertEqual(out_i.d_sigma_t.dtype, torch.float64)
            torch.testing.assert_close(
                out_i.d_sigma_t[1],
                torch.tensor(-math.sqrt(10.0), dtype=torch.float64),
                rtol=0.0,
                atol=1e-12,
            )
        finally:
            torch.set_default_dtype(prev_default)

        # Round-trip from snr=[0, 1] gives t=[-inf, finite]; forward values and
        # unselected-row gradients must stay finite with exact 0 at t[0].
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.float32, torch.float64):
                with self.subTest(device=dev, dtype=dt):
                    t_pair = (
                        sched.snr_inverse(
                            torch.tensor([0.0, 1.0], device=dev, dtype=dt)
                        )
                        .detach()
                        .requires_grad_(True)
                    )
                    out_inf = sched(t_pair)
                    self.assertEqual(out_inf.alpha_t[0].item(), 0.0)
                    self.assertEqual(out_inf.sigma_t[0].item(), 1.0)
                    self.assertEqual(out_inf.d_alpha_t[0].item(), 0.0)
                    self.assertEqual(out_inf.d_sigma_t[0].item(), 0.0)
                    for field in (
                        out_inf.alpha_t,
                        out_inf.sigma_t,
                        out_inf.d_alpha_t,
                        out_inf.d_sigma_t,
                    ):
                        (g,) = torch.autograd.grad(
                            field[1], (t_pair,), retain_graph=True
                        )
                        self.assertTrue(torch.isfinite(g).all())
                        self.assertEqual(g[0].item(), 0.0)

            # Extreme finite t (-3e38 fp32, -2e37 bf16) must not leak NaN into
            # unselected-row 1st/2nd-order backward or JVP.
            for extreme_val, dt in ((-3e38, torch.float32), (-2e37, torch.bfloat16)):
                with self.subTest(
                    case="extreme_finite_unselected", device=dev, dtype=dt
                ):
                    t_ext = torch.tensor(
                        [extreme_val, 0.5], device=dev, dtype=dt, requires_grad=True
                    )
                    out_ext = sched(t_ext)
                    self.assertEqual(out_ext.alpha_t[0].item(), 0.0)
                    self.assertEqual(out_ext.sigma_t[0].item(), 1.0)
                    (g1,) = torch.autograd.grad(
                        out_ext.alpha_t[1], (t_ext,), create_graph=True
                    )
                    self.assertTrue(torch.isfinite(g1).all())
                    self.assertEqual(g1[0].item(), 0.0)
                    (g2,) = torch.autograd.grad(g1[1], (t_ext,))
                    self.assertTrue(torch.isfinite(g2).all())
                    self.assertEqual(g2[0].item(), 0.0)
                    jvp_ext = torch.func.jvp(
                        lambda z: sched(z).alpha_t,
                        (t_ext.detach(),),
                        (torch.tensor([1.0, 0.0], device=dev, dtype=dt),),
                    )
                    self.assertEqual(jvp_ext[1][0].item(), 0.0)

            # Near-threshold interior control (B = 4096, t = 0.9 -> T = 20.48) must stay
            # unmasked and match the exact closed form to rtol=1e-12.
            with self.subTest(case="inside_tail_threshold_control", device=dev):
                sched_hi = VPScheduler(beta_min=0.0, beta_max=4096.0)
                out_hi = sched_hi(torch.tensor([0.9], device=dev, dtype=torch.float64))
                T_ref = 0.5 * 4096.0 * (0.1**2)
                alpha_ref = math.exp(-0.5 * T_ref)
                d_alpha_ref = 0.5 * 4096.0 * 0.1 * alpha_ref
                torch.testing.assert_close(
                    out_hi.alpha_t,
                    torch.tensor([alpha_ref], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    out_hi.d_alpha_t,
                    torch.tensor([d_alpha_ref], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=0.0,
                )

    def test_complex_and_bool_time_fall_through_to_standard_path(self) -> None:
        sched = VPScheduler(beta_min=0.0, beta_max=20.0)
        z = torch.tensor([0.25 + 0.5j], dtype=torch.complex128)
        out_z = sched(z)
        self.assertTrue(out_z.alpha_t.dtype.is_complex)
        expected_T = 0.5 * (1.0 - z) ** 2 * 20.0
        torch.testing.assert_close(
            out_z.alpha_t, torch.exp(-0.5 * expected_T), rtol=0.0, atol=1e-12
        )
        with self.assertRaises(RuntimeError):
            sched(torch.tensor([True]))


if __name__ == "__main__":
    unittest.main()
