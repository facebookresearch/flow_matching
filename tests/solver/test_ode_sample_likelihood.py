# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.solver import ODESolver
from flow_matching.utils import gradient, ModelWrapper


def _gaussian_log_p(x: torch.Tensor) -> torch.Tensor:
    flat = x.flatten(start_dim=1)
    return -0.5 * (flat.square().sum(dim=1) + flat.shape[1] * math.log(2.0 * math.pi))


class _LinearField(ModelWrapper):
    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.matrix = torch.nn.Parameter(matrix.clone())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return (x.flatten(start_dim=1) @ self.matrix.T).reshape(x.shape)


class _TranslationField(ModelWrapper):
    def __init__(self, shift: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.shift = torch.nn.Parameter(shift.clone())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return self.shift.expand_as(x)


class _DetachedNonConstantField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return (2.0 * x).detach()


class TestODESampleLikelihoodAndZeroJacobian(unittest.TestCase):
    def test_sample_without_log_p0_does_not_touch_rng(self) -> None:
        matrix = torch.tensor([[0.2, -0.1], [0.05, 0.3]], dtype=torch.float64)
        solver = ODESolver(_LinearField(matrix))
        x0 = torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float64)

        cpu_before = torch.get_rng_state().clone()
        cuda_before = (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        )
        out = solver.sample(x_init=x0, step_size=0.1, method="midpoint")
        assert isinstance(out, torch.Tensor)
        self.assertTrue(torch.equal(cpu_before, torch.get_rng_state()))
        if torch.cuda.is_available():
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(cuda_before, torch.cuda.get_rng_state_all())
                )
            )
        expected = x0 @ torch.matrix_exp(matrix).T
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)

    def test_sample_with_log_p0_matches_closed_form_and_compute_likelihood(
        self,
    ) -> None:
        # u(x) = A x with non-zero trace: x_1 = expm(A) x_0, log p_1(x_1) = log p_0(x_0) - tr(A).
        matrix = torch.tensor(
            [[0.3, -0.15, 0.05], [0.1, -0.2, 0.08], [-0.05, 0.04, 0.5]],
            dtype=torch.float64,
        )
        model = _LinearField(matrix)
        solver = ODESolver(model)
        x0 = torch.tensor(
            [[0.5, -0.8, 0.3], [-0.4, 0.9, -0.2]],
            dtype=torch.float64,
            requires_grad=True,
        )

        # Exact divergence forward sampling with enable_grad=True + intermediates
        result = solver.sample(
            x_init=x0,
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            return_intermediates=True,
            enable_grad=True,
            log_p0=_gaussian_log_p,
            exact_divergence=True,
            rtol=1e-10,
            atol=1e-12,
        )
        assert isinstance(result, tuple)
        traj, ll_forward = result
        assert isinstance(traj, torch.Tensor)
        self.assertEqual(traj.shape, (3, 2, 3))
        x1_expected = x0 @ torch.matrix_exp(model.matrix).T
        ll_expected = _gaussian_log_p(x0) - torch.trace(model.matrix)
        torch.testing.assert_close(traj[-1], x1_expected, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(ll_forward, ll_expected, rtol=1e-8, atol=1e-10)

        # Verify parameter AND input gradients flow through sample(..., enable_grad=True)
        weights = torch.tensor([0.7, 1.3], dtype=torch.float64)
        gx, gm = torch.autograd.grad((ll_forward * weights).sum(), (x0, model.matrix))
        gx_ref, gm_ref = torch.autograd.grad(
            (ll_expected * weights).sum(), (x0, model.matrix)
        )
        torch.testing.assert_close(gx, gx_ref, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(gm, gm_ref, rtol=1e-6, atol=1e-8)

        # Round-trip consistency with backward compute_likelihood on the generated sample
        x0_rec, ll_backward = solver.compute_likelihood(
            x_1=traj[-1].detach(),
            log_p0=_gaussian_log_p,
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            rtol=1e-10,
            atol=1e-12,
        )
        assert isinstance(x0_rec, torch.Tensor)
        torch.testing.assert_close(x0_rec, x0.detach(), rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(
            ll_backward, ll_forward.detach(), rtol=1e-8, atol=1e-10
        )

        # Descending time_grid with log_p0 must fail loud
        with self.assertRaises(AssertionError):
            solver.sample(
                x_init=x0.detach(),
                step_size=0.1,
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                log_p0=_gaussian_log_p,
                exact_divergence=True,
            )

    def test_sample_with_log_p0_multidimensional_and_hutchinson(self) -> None:
        class DiagFlow(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.rates = torch.nn.Parameter(
                    torch.tensor(
                        [[0.2, -0.1, 0.3], [0.15, 0.05, -0.2]], dtype=torch.float64
                    )
                )

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * self.rates

        model = DiagFlow()
        solver = ODESolver(model)
        x0 = torch.linspace(-0.5, 0.5, 12, dtype=torch.float64).reshape(2, 2, 3)

        # Diagonal Jacobian: single Hutchinson Rademacher probe z_i^2 == 1 is exact!
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(801)
            res = solver.sample(
                x_init=x0,
                step_size=None,
                method="dopri5",
                time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                log_p0=_gaussian_log_p,
                exact_divergence=False,
                rtol=1e-10,
                atol=1e-12,
            )
        assert isinstance(res, tuple)
        x1, ll = res
        assert isinstance(x1, torch.Tensor)
        torch.testing.assert_close(
            x1, x0 * torch.exp(model.rates), rtol=1e-8, atol=1e-10
        )
        torch.testing.assert_close(
            ll, _gaussian_log_p(x0) - model.rates.sum(), rtol=1e-8, atol=1e-10
        )

    def test_allow_unused_x_safety_and_translation_fields(self) -> None:
        # 1. Detached non-constant model MUST raise RuntimeError by default (never silent log_det=0).
        bad_solver = ODESolver(_DetachedNonConstantField())
        x = torch.ones(2, 3, dtype=torch.float64)
        for exact in (True, False):
            with (
                self.subTest(detached_exact=exact),
                torch.random.fork_rng(devices=[]),
                self.assertRaises(RuntimeError),
            ):
                torch.default_generator.manual_seed(800)
                bad_solver.compute_likelihood(
                    x_1=x,
                    log_p0=_gaussian_log_p,
                    step_size=0.5,
                    exact_divergence=exact,
                )

        # 2. Translation field u(x, t) = shift fails by default, succeeds with allow_unused_x=True.
        shift = torch.tensor([0.5, -1.0, 0.25], dtype=torch.float64)
        trans_model = _TranslationField(shift)
        trans_solver = ODESolver(trans_model)

        with self.assertRaises(RuntimeError):
            trans_solver.compute_likelihood(
                x_1=x,
                log_p0=_gaussian_log_p,
                step_size=0.25,
                exact_divergence=True,
            )

        for exact in (True, False):
            with self.subTest(trans_exact=exact), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(802)
                x0_rec, ll_back = trans_solver.compute_likelihood(
                    x_1=x,
                    log_p0=_gaussian_log_p,
                    step_size=0.25,
                    exact_divergence=exact,
                    enable_grad=True,
                    allow_unused_x=True,
                )
                assert isinstance(x0_rec, torch.Tensor)
                expected_x0 = x - trans_model.shift
                expected_ll = _gaussian_log_p(expected_x0)
                torch.testing.assert_close(x0_rec, expected_x0, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(ll_back, expected_ll, rtol=1e-10, atol=1e-12)
                (g_shift,) = torch.autograd.grad(ll_back.sum(), (trans_model.shift,))
                (g_ref,) = torch.autograd.grad(expected_ll.sum(), (trans_model.shift,))
                torch.testing.assert_close(g_shift, g_ref, rtol=1e-10, atol=1e-12)

                # Forward sample with log_p0 and allow_unused_x=True
                res_f = trans_solver.sample(
                    x_init=x,
                    step_size=0.25,
                    log_p0=_gaussian_log_p,
                    exact_divergence=exact,
                    allow_unused_x=True,
                )
                assert isinstance(res_f, tuple)
                x1_f, ll_f = res_f
                assert isinstance(x1_f, torch.Tensor)
                torch.testing.assert_close(x1_f, x + shift, rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(
                    ll_f, _gaussian_log_p(x), rtol=1e-10, atol=1e-12
                )

        # 3. gradient(..., allow_unused=True) returns zeros for detached output and validates shape
        out_detached = torch.ones(2, 3)
        x_req = torch.ones(2, 3, requires_grad=True)
        g_zero = gradient(out_detached, x_req, allow_unused=True)
        torch.testing.assert_close(g_zero, torch.zeros_like(x_req), rtol=0.0, atol=0.0)
        with self.assertRaises(RuntimeError):
            gradient(
                out_detached,
                x_req,
                grad_outputs=torch.ones(2, 4),
                allow_unused=True,
            )

    def test_sample_with_log_p0_preserves_low_precision_state_dtype(self) -> None:
        class ScaledField(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 0.25

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x0 = torch.zeros(2, 16, dtype=dtype)
                res = ODESolver(ScaledField()).sample(
                    x_init=x0,
                    step_size=0.5,
                    method="euler",
                    log_p0=lambda x: -0.5 * x.flatten(start_dim=1).square().sum(dim=1),
                    exact_divergence=True,
                )
                assert isinstance(res, tuple)
                x1, ll = res
                assert isinstance(x1, torch.Tensor)
                self.assertEqual(x1.dtype, dtype)
                self.assertEqual(ll.dtype, torch.float32)
                torch.testing.assert_close(
                    ll, torch.full((2,), -4.0, dtype=torch.float32), rtol=0.0, atol=1e-5
                )

    def test_inference_mode_outer_no_grad_and_log_p0_shape_guards(self) -> None:
        matrix = torch.tensor([[0.25, 0.0], [0.0, 0.25]], dtype=torch.float32)
        model = _LinearField(matrix)
        solver = ODESolver(model)
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)

        # 1. torch.inference_mode() must fail loud even with allow_unused_x=True.
        for exact in (True, False):
            with (
                self.subTest(inference_mode_exact=exact),
                torch.inference_mode(),
                self.assertRaisesRegex(RuntimeError, "inference_mode"),
            ):
                solver.compute_likelihood(
                    x_1=x,
                    log_p0=_gaussian_log_p,
                    step_size=None,
                    exact_divergence=exact,
                    allow_unused_x=True,
                )
            with (
                self.subTest(sample_inference_mode_exact=exact),
                torch.inference_mode(),
                self.assertRaisesRegex(RuntimeError, "inference_mode"),
            ):
                solver.sample(
                    x_init=x,
                    step_size=None,
                    log_p0=_gaussian_log_p,
                    exact_divergence=exact,
                    allow_unused_x=True,
                )

        # 2. enable_grad=True inside outer torch.no_grad() must still propagate gradients.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(outer_no_grad_dtype=dtype):
                m_dt = _LinearField(matrix.to(dtype=dtype))
                s_dt = ODESolver(m_dt)
                x_req = x.to(dtype=dtype).detach().requires_grad_(True)
                with torch.no_grad():
                    res = s_dt.sample(
                        x_init=x_req,
                        step_size=0.5,
                        method="euler",
                        log_p0=_gaussian_log_p,
                        exact_divergence=True,
                        enable_grad=True,
                    )
                    assert isinstance(res, tuple)
                    y_f, ll_f = res
                    assert isinstance(y_f, torch.Tensor)
                    x0_b, ll_b = s_dt.compute_likelihood(
                        x_1=x_req,
                        log_p0=_gaussian_log_p,
                        step_size=0.5,
                        method="euler",
                        exact_divergence=True,
                        enable_grad=True,
                    )
                    assert isinstance(x0_b, torch.Tensor)
                self.assertTrue(y_f.requires_grad)
                self.assertTrue(ll_f.requires_grad)
                self.assertTrue(x0_b.requires_grad)
                self.assertTrue(ll_b.requires_grad)
                gx_f, gm_f = torch.autograd.grad(
                    (y_f.float().sum() + ll_f.sum()), (x_req, m_dt.matrix)
                )
                self.assertTrue(torch.isfinite(gx_f).all())
                self.assertTrue(torch.isfinite(gm_f).all())

        # 3. enable_grad=False must not track gradients on a trainable log_p0 callback.
        bias = torch.nn.Parameter(torch.tensor(0.5))
        _, ll_ng = solver.compute_likelihood(
            x_1=x,
            log_p0=lambda z: _gaussian_log_p(z) + bias,
            step_size=0.5,
            exact_divergence=True,
            enable_grad=False,
        )
        self.assertFalse(ll_ng.requires_grad)

        # 4. log_p0 returning (B, 1) must raise ValueError instead of broadcasting to (B, B).
        with self.assertRaises(ValueError):
            solver.compute_likelihood(
                x_1=x,
                log_p0=lambda z: _gaussian_log_p(z).unsqueeze(-1),
                step_size=0.5,
                exact_divergence=True,
            )
        with self.assertRaises(ValueError):
            solver.sample(
                x_init=x,
                step_size=0.5,
                log_p0=lambda z: _gaussian_log_p(z).unsqueeze(-1),
                exact_divergence=True,
            )

        # 5. Non-bool allow_unused_x / allow_unused values (e.g. "false", 1) must raise TypeError.
        for bad_flag in ("false", 1, 0):
            with self.subTest(bad_flag=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x_1=x,
                    log_p0=_gaussian_log_p,
                    step_size=0.5,
                    exact_divergence=True,
                    allow_unused_x=bad_flag,  # type: ignore[arg-type]
                )
            with self.subTest(sample_bad_flag=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x_init=x,
                    step_size=0.5,
                    log_p0=_gaussian_log_p,
                    exact_divergence=True,
                    allow_unused_x=bad_flag,
                )
            with self.subTest(grad_bad_flag=bad_flag), self.assertRaises(TypeError):
                gradient(
                    torch.ones(2, 3),
                    torch.ones(2, 3, requires_grad=True),
                    allow_unused=bad_flag,  # type: ignore[arg-type]
                )


if __name__ == "__main__":
    unittest.main()
