# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

"""VP coefficients and their inverse remain conditioned near the data endpoint."""

import math
import unittest
from itertools import product

import torch
from flow_matching.path.scheduler import VPScheduler


def _case_test_near_endpoint_noise_and_derivatives_use_nonzero_variance(
    dtype, betas, offset
):
    time = torch.tensor(
        1 - offset * torch.finfo(dtype).eps / 2, dtype=dtype, requires_grad=True
    )
    value = time.item()
    b, maximum = betas
    integral = 0.5 * (1 - value) ** 2 * (maximum - b) + (1 - value) * b
    integral_derivative = -(1 - value) * (maximum - b) - b
    sigma = math.sqrt(-math.expm1(-integral))
    expected = [
        math.exp(-integral / 2),
        sigma,
        -0.5 * integral_derivative * math.exp(-integral / 2),
        0.5 * integral_derivative * math.exp(-integral) / sigma,
    ]
    result = VPScheduler(beta_min=b, beta_max=maximum)(time)
    tolerance = 3e-6 if dtype == torch.float32 else 3e-13
    for actual, reference in zip(
        (result.alpha_t, result.sigma_t, result.d_alpha_t, result.d_sigma_t), expected
    ):
        assert torch.isfinite(actual) and actual != 0
        torch.testing.assert_close(
            actual, torch.tensor(reference, dtype=dtype), rtol=tolerance, atol=0.0
        )
    (sigma_derivative,) = torch.autograd.grad(result.sigma_t, (time,))
    torch.testing.assert_close(
        sigma_derivative,
        torch.tensor(expected[-1], dtype=dtype),
        rtol=tolerance,
        atol=0.0,
    )


def _case_test_inverse_matches_independent_integrated_rate_root_and_gradient(
    dtype, betas, snr_value
):
    b, maximum = betas
    snr = torch.tensor(snr_value, dtype=dtype, requires_grad=True)
    integral = math.log1p((1 / snr.item()) ** 2)
    deficit = 2 * integral / (b + math.sqrt(b * b + 2 * (maximum - b) * integral))
    expected = 1 - deficit
    actual = VPScheduler(beta_min=b, beta_max=maximum).snr_inverse(snr)
    assert torch.isfinite(actual)
    tolerance = 5e-6 if dtype == torch.float32 else 5e-13
    torch.testing.assert_close(
        actual,
        torch.tensor(expected, dtype=dtype),
        rtol=0.0,
        atol=4 * torch.finfo(dtype).eps,
    )
    (derivative,) = torch.autograd.grad(actual, (snr,))
    # Differentiate the integral constraint b*q + .5*(B-b)*q^2 = log(1+snr^-2).
    expected_derivative = 2 / (
        snr.item() * (snr.item() ** 2 + 1) * (b + (maximum - b) * deficit)
    )
    assert torch.isfinite(derivative)
    torch.testing.assert_close(
        derivative,
        torch.tensor(expected_derivative, dtype=dtype),
        rtol=tolerance,
        atol=torch.finfo(dtype).tiny,
    )


def _case_test_regular_time_round_trip_control(dtype, betas):
    scheduler = VPScheduler(beta_min=betas[0], beta_max=betas[1])
    times = torch.tensor([0.1, 0.3, 0.7, 0.9], dtype=dtype)
    result = scheduler(times)
    torch.testing.assert_close(
        scheduler.snr_inverse(result.alpha_t / result.sigma_t),
        times,
        rtol=3e-6,
        atol=3e-6,
    )


class TestVpSchedulerConditioning(unittest.TestCase):
    """Analytic parameter cases collected by the repository unittest workflow."""

    def test_snr_inverse_handles_fp16_small_snr_zero_snr_and_zero_beta_min(
        self,
    ) -> None:
        # fp16 with beta_max=25 has valid t=0 SNR ~ 0.00188 where 1/snr^2 overflows fp16 max 65504.
        sched_fp16 = VPScheduler(beta_min=0.1, beta_max=25.0)
        out0 = sched_fp16(torch.tensor(0.0, dtype=torch.float16))
        t_rec = sched_fp16.snr_inverse(out0.alpha_t / out0.sigma_t)
        self.assertTrue(torch.isfinite(t_rec))
        torch.testing.assert_close(
            t_rec, torch.tensor(0.0, dtype=torch.float16), rtol=0.0, atol=1e-2
        )

        # snr == 0 should return -inf rather than NaN (important for ScheduleTransformedModel).
        t_zero_snr = VPScheduler(beta_min=0.1, beta_max=20.0).snr_inverse(
            torch.tensor([0.0, 1.0], dtype=torch.float64)
        )
        self.assertFalse(torch.isnan(t_zero_snr).any())
        self.assertTrue(torch.isneginf(t_zero_snr[0]))

        # beta_min == 0 with snr == +inf (T == 0) must return 1.0 rather than 0/0 NaN,
        # and gradients at interior points in the same batch must stay finite.
        snr_batch = torch.tensor(
            [float("inf"), 1.0], dtype=torch.float64, requires_grad=True
        )
        t_zero_b = VPScheduler(beta_min=0.0, beta_max=20.0).snr_inverse(snr_batch)
        self.assertEqual(t_zero_b[0].item(), 1.0)
        (grad_batch,) = torch.autograd.grad(t_zero_b[1], (snr_batch,))
        self.assertTrue(torch.isfinite(grad_batch[1]))

    def test_high_beta_max_float64_round_trip_avoids_softplus_threshold_error(
        self,
    ) -> None:
        sched = VPScheduler(beta_min=0.1, beta_max=50.0)
        t = torch.tensor(0.1, dtype=torch.float64)
        out = sched(t)
        t_rec = sched.snr_inverse(out.alpha_t / out.sigma_t)
        torch.testing.assert_close(t_rec, t, rtol=0.0, atol=1e-14)


def _install_parameter_cases(case_class, function, names, parameter_values):
    for index, values in enumerate(product(*parameter_values)):
        arguments = dict(zip(names, values))

        def run(self, function=function, arguments=arguments):
            function(**arguments)

        setattr(case_class, f"test_{function.__name__}_{index:03d}", run)


_install_parameter_cases(
    TestVpSchedulerConditioning,
    _case_test_near_endpoint_noise_and_derivatives_use_nonzero_variance,
    ["dtype", "betas", "offset"],
    [[torch.float32, torch.float64], [(0.1, 20.0), (0.4, 0.4)], [1, 4, 32, 1024]],
)
_install_parameter_cases(
    TestVpSchedulerConditioning,
    _case_test_inverse_matches_independent_integrated_rate_root_and_gradient,
    ["dtype", "betas", "snr_value"],
    [
        [torch.float32, torch.float64],
        [(0.1, 20.0), (0.4, 0.4)],
        [1.0, 10.0, 100.0, 1e5, 1e20],
    ],
)
_install_parameter_cases(
    TestVpSchedulerConditioning,
    _case_test_regular_time_round_trip_control,
    ["dtype", "betas"],
    [[torch.float32, torch.float64], [(0.1, 20.0), (0.4, 0.4)]],
)
