# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from fractions import Fraction
from typing import Any

import numpy as np
import torch

from flow_matching.path.scheduler import VPScheduler


class TestVPSchedulerValidation(unittest.TestCase):
    """Regression tests for startup parameter validation in VPScheduler."""

    def test_invalid_beta_values_raise_value_error(self) -> None:
        invalid_pairs: tuple[tuple[Any, Any], ...] = (
            (-1.0, 1.0),
            (0.0, 0.0),
            (0.1, -0.5),
            (float("nan"), 20.0),
            (0.1, float("inf")),
            (float("-inf"), 20.0),
            (np.float32("nan"), np.float32(20.0)),
            (10**400, 10**401),
            (Fraction(-1, 10**400), 1.0),
        )
        for beta_min, beta_max in invalid_pairs:
            with self.subTest(beta_min=beta_min, beta_max=beta_max):
                with self.assertRaises(ValueError):
                    VPScheduler(beta_min=beta_min, beta_max=beta_max)

    def test_bool_and_non_real_parameters_raise_type_error(self) -> None:
        bad_pairs: tuple[tuple[Any, Any], ...] = (
            (True, 20.0),
            (0.1, True),
            (False, 1.0),
            (np.bool_(True), 20.0),
            ("0.1", 20.0),
            (0.1, None),
            (1 + 0j, 20.0),
            (torch.tensor(0.1), 20.0),
        )
        for beta_min, beta_max in bad_pairs:
            with self.subTest(beta_min=beta_min, beta_max=beta_max):
                with self.assertRaises(TypeError):
                    VPScheduler(beta_min=beta_min, beta_max=beta_max)

    def test_valid_python_and_numpy_real_scalars_work(self) -> None:
        valid_pairs: tuple[tuple[Any, Any], ...] = (
            (0.0, 1.0),
            (0.1, 20.0),
            (2.0, 2.0),
            (5.0, 1.0),
            (20.0, 0.0),
            (1.0, 0.0),
            (1, 20),
            (np.float32(1.0), np.float32(20.0)),
            (np.float64(0.1), np.float64(20.0)),
            (np.int64(1), np.int64(20)),
        )
        for beta_min, beta_max in valid_pairs:
            with self.subTest(beta_min=beta_min, beta_max=beta_max):
                sched = VPScheduler(beta_min=beta_min, beta_max=beta_max)
                self.assertIs(type(sched.beta_min), float)
                self.assertIs(type(sched.beta_max), float)
                out = sched(torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
                self.assertTrue(torch.isfinite(out.alpha_t).all())
                self.assertTrue(torch.isfinite(out.sigma_t).all())
                self.assertTrue((out.sigma_t > 0).all())
                t_rec = sched.snr_inverse(out.alpha_t / out.sigma_t)
                torch.testing.assert_close(
                    t_rec,
                    torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

    def test_declining_schedule_t_zero_snr_inverse_round_trip_stays_finite(
        self,
    ) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases = (
            (1.0, 0.0, torch.float16, 1e-2),
            (1.0, 0.0, torch.bfloat16, 5e-2),
            (1.0, 0.0, torch.float32, 1e-3),
            (0.1, 0.0, torch.float16, 1e-2),
            (0.1, 0.0, torch.bfloat16, 0.125),
            (0.1, 0.0, torch.float32, 1e-3),
            (0.5, 1e-5, torch.float32, 1e-3),
            (3.0, 1e-8, torch.float64, 1e-6),
        )
        for dev in devices:
            for b, B, dt, atol in cases:
                with self.subTest(device=dev, beta_min=b, beta_max=B, dtype=dt):
                    sched = VPScheduler(beta_min=b, beta_max=B)
                    t0 = torch.zeros(1, device=dev, dtype=dt)
                    out = sched(t0)
                    t_rec = sched.snr_inverse(out.alpha_t / out.sigma_t)
                    self.assertTrue(torch.isfinite(t_rec).all())
                    torch.testing.assert_close(t_rec, t0, rtol=0.0, atol=atol)
            # Genuinely out-of-domain SNRs below snr(0) still return NaN, including small beta_min.
            oob_cases = (
                (1.0, 0.0, 0.1, torch.float32),
                (1.0, 0.0, 1.1875, torch.bfloat16),
                (1.0, 0.0, 1.234375, torch.float16),
                (1e-4, 0.0, 30.0, torch.float32),
                (0.1, 0.0, 2.0, torch.bfloat16),
                (0.1, 0.0, 3.0, torch.float16),
                (1e-9, 0.0, 1000.0, torch.float64),
            )
            for b_o, B_o, rho, dt_o in oob_cases:
                with self.subTest(
                    device=dev,
                    case="out_of_domain_snr_stays_nan",
                    beta_min=b_o,
                    rho=rho,
                    dtype=dt_o,
                ):
                    sched = VPScheduler(beta_min=b_o, beta_max=B_o)
                    t_oob = sched.snr_inverse(
                        torch.tensor([rho], device=dev, dtype=dt_o)
                    )
                    self.assertTrue(torch.isnan(t_oob).all())
            # Clamped boundary row must not leak NaN into unselected-row backward.
            for b_g, dt_g in (
                (0.1, torch.float32),
                (1.0, torch.float16),
                (1.0, torch.float32),
                (2.0, torch.float64),
            ):
                with self.subTest(
                    device=dev,
                    case="vertex_row_unselected_backward_finite",
                    beta_min=b_g,
                    dtype=dt_g,
                ):
                    sched = VPScheduler(beta_min=b_g, beta_max=0.0)
                    out0 = sched(torch.zeros(1, device=dev, dtype=dt_g))
                    r0 = out0.alpha_t / out0.sigma_t
                    x_pair = torch.cat((r0, 2.0 * r0)).detach().requires_grad_(True)
                    y_pair = sched.snr_inverse(x_pair)
                    self.assertTrue(torch.isfinite(y_pair).all())
                    (gx,) = torch.autograd.grad(y_pair[1], (x_pair,))
                    self.assertTrue(torch.isfinite(gx).all())
                    self.assertEqual(gx[0].item(), 0.0)

            # Tiny/huge declining schedules and complex inputs must not crash or corrupt snr=+inf.
            with self.subTest(device=dev, case="extreme_declining_and_complex_snr"):
                y_tiny = VPScheduler(beta_min=1e-170, beta_max=0.0).snr_inverse(
                    torch.tensor([1.0], device=dev, dtype=torch.float64)
                )
                self.assertTrue(torch.isnan(y_tiny).all())

                # Also exercise snr_v > finfo(float32).max (b = 1e-80 -> snr_v ~ 1.4e40 > 3.4e38).
                y_v_ovf = VPScheduler(beta_min=1e-80, beta_max=0.0).snr_inverse(
                    torch.tensor([float("inf")], device=dev, dtype=torch.float32)
                )
                self.assertEqual(y_v_ovf.item(), 1.0)

                y_inf = VPScheduler(beta_min=1e-23, beta_max=0.0).snr_inverse(
                    torch.tensor([float("inf"), 1e15], device=dev, dtype=torch.float32)
                )
                torch.testing.assert_close(
                    y_inf,
                    torch.tensor([1.0, 1.0], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-5,
                )

                y_huge_tv = VPScheduler(beta_min=2000.0, beta_max=0.0).snr_inverse(
                    torch.tensor([float("inf")], device=dev, dtype=torch.float64)
                )
                self.assertEqual(y_huge_tv.item(), 1.0)

            # Separate complex probe on a declining pair (1.0, 0.0) so it exercises the
            # `not out_dtype.is_complex` guard; runs on CPU and on CUDA backends that
            # implement complex logaddexp.
            with self.subTest(device=dev, case="declining_complex_snr"):
                z_probe = torch.tensor([1.0 + 2.0j], device=dev, dtype=torch.complex64)
                supports_complex_logaddexp = True
                if dev == "cuda":
                    try:
                        torch.logaddexp(torch.zeros_like(z_probe), z_probe)
                    except RuntimeError:
                        supports_complex_logaddexp = False
                if supports_complex_logaddexp:
                    y_cplx = VPScheduler(beta_min=1.0, beta_max=0.0).snr_inverse(
                        z_probe
                    )
                    self.assertEqual(y_cplx.dtype, torch.complex64)
                    self.assertNotEqual(y_cplx.imag.item(), 0.0)

            # High-beta B=0 schedules (e.g., VP(32.4, 0) FP32 at t=0 and VP(20, 0) FP16 at t=0.01)
            # must produce finite round-trips and 0.0 unselected-row backward without widening OOB.
            with self.subTest(device=dev, case="high_beta_zero_max_round_trips"):
                s324 = VPScheduler(beta_min=32.4, beta_max=0.0)
                o324 = s324(torch.zeros(1, device=dev, dtype=torch.float32))
                r324 = o324.alpha_t / o324.sigma_t
                x324 = torch.cat((r324, 2.0 * r324)).detach().requires_grad_(True)
                y324 = s324.snr_inverse(x324)
                self.assertTrue(torch.isfinite(y324).all())
                self.assertEqual(y324[0].item(), 0.0)
                (g324,) = torch.autograd.grad(y324[1], (x324,))
                self.assertTrue(torch.isfinite(g324).all())
                self.assertEqual(g324[0].item(), 0.0)

                s20 = VPScheduler(beta_min=20.0, beta_max=0.0)
                o20 = s20(torch.tensor([0.01], device=dev, dtype=torch.float16))
                y20 = s20.snr_inverse(o20.alpha_t / o20.sigma_t)
                self.assertTrue(torch.isfinite(y20).all())

                # Positive-B declining schedules (VP(25.1, 0.0001) and VP(20.0, 0.005))
                # at FP16 t=0.01 must give finite round-trips and 0.0 unselected-row backward.
                for b_pos, B_pos in ((25.1, 0.0001), (20.0, 0.005)):
                    s_pos = VPScheduler(beta_min=b_pos, beta_max=B_pos)
                    o_pos = s_pos(torch.tensor([0.01], device=dev, dtype=torch.float16))
                    r_pos = o_pos.alpha_t / o_pos.sigma_t
                    z_pos = (
                        torch.cat((r_pos, 2.0 * r_pos)).detach().requires_grad_(True)
                    )
                    y_pos = s_pos.snr_inverse(z_pos)
                    self.assertTrue(torch.isfinite(y_pos).all())
                    (g_pos,) = torch.autograd.grad(y_pos[1], (z_pos,))
                    self.assertTrue(torch.isfinite(g_pos).all())
                    self.assertEqual(g_pos[0].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
