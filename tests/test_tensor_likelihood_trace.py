# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

"""The exact divergence is a trace over every non-batch coordinate."""

import math
import unittest
from itertools import product

import torch
from flow_matching.solver import ODESolver


class DiagonalFlow(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.rates = torch.nn.Parameter(
            torch.linspace(-0.2, 0.3, math.prod(shape), dtype=torch.float64).reshape(
                shape
            )
        )

    def forward(self, x, t, **extras):
        return x * self.rates


def gaussian_log_density(x):
    flat = x.flatten(1)
    return -0.5 * (flat.square().sum(1) + flat.shape[1] * math.log(2 * math.pi))


def _case_test_linear_pushforward_density_and_gradients_for_tensor_states(
    shape, exact, enable_grad
):
    model = DiagonalFlow(shape[1:])
    x1 = (
        torch.linspace(-0.7, 0.9, math.prod(shape), dtype=torch.float64)
        .reshape(shape)
        .requires_grad_()
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(913)
        source, likelihood = ODESolver(model).compute_likelihood(
            x_1=x1,
            log_p0=gaussian_log_density,
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=exact,
            enable_grad=enable_grad,
            rtol=1e-10,
            atol=1e-12,
        )
    # The Gaussian pushforward under x1 = exp(rates) * x0 is available in closed form.
    expected_source = x1 * torch.exp(-model.rates)
    expected_likelihood = gaussian_log_density(expected_source) - model.rates.sum()
    torch.testing.assert_close(source, expected_source, rtol=2e-8, atol=2e-10)
    torch.testing.assert_close(likelihood, expected_likelihood, rtol=2e-8, atol=2e-10)
    if enable_grad:
        weights = torch.linspace(0.4, 1.0, shape[0], dtype=torch.float64)
        actual_gradients = torch.autograd.grad(
            (likelihood * weights).sum(), (x1, model.rates)
        )
        expected_gradients = torch.autograd.grad(
            (expected_likelihood * weights).sum(), (x1, model.rates)
        )
        for actual, expected in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual, expected, rtol=3e-7, atol=3e-9)
    else:
        assert not source.requires_grad and not likelihood.requires_grad


class TestTensorLikelihoodTrace(unittest.TestCase):
    """Analytic parameter cases collected by the repository unittest workflow."""

    def test_low_precision_state_preserves_dtype_through_ode_step(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(914)
                    linear = torch.nn.Linear(3, 3, bias=False).to(dtype=dtype)
                    with torch.no_grad():
                        linear.weight.copy_(torch.eye(3, dtype=dtype) * 0.25)

                    class LinearField(torch.nn.Module):
                        def forward(self, x, t, **extras):
                            return linear(x)

                    x1 = torch.linspace(-0.5, 0.5, 6, dtype=dtype).reshape(2, 3)
                    source, likelihood = ODESolver(LinearField()).compute_likelihood(
                        x_1=x1,
                        log_p0=gaussian_log_density,
                        step_size=0.25,
                        method="euler",
                        exact_divergence=False,
                    )
                assert isinstance(source, torch.Tensor)
                self.assertEqual(source.dtype, dtype)
                self.assertEqual(likelihood.dtype, torch.float32)
                self.assertTrue(torch.isfinite(source).all())
                self.assertTrue(torch.isfinite(likelihood).all())

    def test_low_precision_exact_divergence_trace_does_not_saturate(self) -> None:
        class ScaledField(torch.nn.Module):
            def forward(self, x, t, **extras):
                return x * 0.25

        for dtype, dim in ((torch.bfloat16, 512), (torch.float16, 4096)):
            with self.subTest(dtype=dtype, dim=dim):
                x1 = torch.zeros(2, dim, dtype=dtype)
                source, likelihood = ODESolver(ScaledField()).compute_likelihood(
                    x_1=x1,
                    log_p0=lambda x: -0.5 * x.flatten(start_dim=1).square().sum(dim=1),
                    step_size=None,
                    method="euler",
                    exact_divergence=True,
                )
                assert isinstance(source, torch.Tensor)
                self.assertEqual(source.dtype, dtype)
                self.assertEqual(likelihood.dtype, torch.float32)
                expected = torch.full((2,), -dim * 0.25, dtype=torch.float32)
                torch.testing.assert_close(likelihood, expected, rtol=0.0, atol=0.0)

    def test_low_precision_long_step_integration_does_not_saturate(self) -> None:
        class ScaledField(torch.nn.Module):
            def forward(self, x, t, **extras):
                return x * 0.25

        for dtype, step_size in ((torch.bfloat16, 1 / 512), (torch.float16, 1 / 4096)):
            for exact in (True, False):
                with self.subTest(dtype=dtype, step_size=step_size, exact=exact):
                    x1 = torch.zeros(2, 1, dtype=dtype)
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(915)
                        source, likelihood = ODESolver(
                            ScaledField()
                        ).compute_likelihood(
                            x_1=x1,
                            log_p0=lambda x: -0.5 * x.square().sum(dim=1),
                            step_size=step_size,
                            method="euler",
                            exact_divergence=exact,
                        )
                    assert isinstance(source, torch.Tensor)
                    self.assertEqual(source.dtype, dtype)
                    self.assertEqual(likelihood.dtype, torch.float32)
                    expected = torch.full((2,), -0.25, dtype=torch.float32)
                    torch.testing.assert_close(
                        likelihood, expected, rtol=0.0, atol=1e-5
                    )

    def test_log_p0_uses_unrounded_integrated_state_and_preserves_callback_precision(
        self,
    ) -> None:
        class ZeroField(torch.nn.Module):
            def forward(self, x, t, **extras):
                return x * 0.0

        # FP16 x_1 = 8.0 across D=1024 has sum(x^2) = 65536 (overflows FP16 max 65504
        # if sol[-1] is cast back to FP16 before calling log_p0).
        x_fp16 = torch.full((2, 1024), 8.0, dtype=torch.float16)
        for exact in (True, False):
            with self.subTest(exact=exact), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(916)
                source, ll = ODESolver(ZeroField()).compute_likelihood(
                    x_1=x_fp16,
                    log_p0=lambda x: -0.5 * x.square().sum(dim=-1),
                    step_size=None,
                    method="euler",
                    exact_divergence=exact,
                )
                assert isinstance(source, torch.Tensor)
                self.assertEqual(source.dtype, torch.float16)
                torch.testing.assert_close(
                    ll,
                    torch.full((2,), -32768.0, dtype=torch.float32),
                    rtol=0.0,
                    atol=0.0,
                )

        # A float64 log_p0 callback on float32 states must not be narrowed to float32.
        x_fp32 = torch.zeros(2, 3, dtype=torch.float32)
        expected_val = -4.623456789
        _, ll_fp64 = ODESolver(ZeroField()).compute_likelihood(
            x_1=x_fp32,
            log_p0=lambda x: torch.full(
                (x.shape[0],), expected_val, dtype=torch.float64
            ),
            step_size=None,
            method="euler",
            exact_divergence=True,
        )
        self.assertEqual(ll_fp64.dtype, torch.float64)
        torch.testing.assert_close(
            ll_fp64,
            torch.full((2,), expected_val, dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )


def _install_parameter_cases(case_class, function, names, parameter_values):
    for index, values in enumerate(product(*parameter_values)):
        arguments = dict(zip(names, values))

        def run(self, function=function, arguments=arguments):
            function(**arguments)

        setattr(case_class, f"test_{function.__name__}_{index:03d}", run)


_install_parameter_cases(
    TestTensorLikelihoodTrace,
    _case_test_linear_pushforward_density_and_gradients_for_tensor_states,
    ["shape", "exact", "enable_grad"],
    [[(2, 3), (2, 2, 3), (2, 2, 2, 2), (3, 1, 2, 2)], [True, False], [True, False]],
)
