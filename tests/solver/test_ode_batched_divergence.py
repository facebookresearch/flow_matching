# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any, List
from unittest.mock import patch

import torch

from flow_matching.solver import ODESolver
from flow_matching.utils import gradient, ModelWrapper


class _NonlinearField(ModelWrapper):
    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.weight = torch.nn.Parameter(matrix.clone())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras: Any) -> torch.Tensor:
        flat = x.flatten(start_dim=1)
        out = flat @ self.weight.T + 0.1 * torch.sin(flat).square()
        return out.reshape_as(x)


class _ParamOnlyField(ModelWrapper):
    def __init__(self, dim: int) -> None:
        super().__init__(torch.nn.Identity())
        self.bias = torch.nn.Parameter(torch.full((dim,), 0.25, dtype=torch.float64))

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras: Any) -> torch.Tensor:
        return self.bias.unsqueeze(0).expand_as(x)


class TestOdeBatchedDivergence(unittest.TestCase):
    def test_default_exact_divergence_supports_sparse_coo_csr_and_grad_hooks(
        self,
    ) -> None:
        # Default batched_divergence=False must preserve sparse COO/CSR and grad hooks.
        dense_a = torch.diag(torch.tensor([0.25, 0.5]))
        x_1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        log_p0 = lambda x: -0.5 * x.square().sum(dim=-1)
        expected = torch.tensor([-1.53125, -5.28125])

        for name, mat in (
            ("dense", dense_a),
            ("coo", dense_a.to_sparse_coo()),
            ("csr", dense_a.to_sparse_csr()),
        ):
            with self.subTest(layout=name):
                solver = ODESolver(
                    velocity_model=lambda x, t, _m=mat, **extras: torch.mm(_m, x.T).T
                )
                _, ll = solver.compute_likelihood(
                    x_1=x_1,
                    log_p0=log_p0,
                    step_size=1.0,
                    method="euler",
                    exact_divergence=True,
                )
                torch.testing.assert_close(ll, expected, rtol=0.0, atol=1e-6)
                if name != "dense":
                    # Opt-in batched_divergence=True fails loudly on sparse COO/CSR
                    # (and fails behaviorally on main where the flag is ignored).
                    with self.assertRaises(RuntimeError):
                        solver.compute_likelihood(
                            x_1=x_1,
                            log_p0=log_p0,
                            step_size=1.0,
                            method="euler",
                            exact_divergence=True,
                            batched_divergence=True,
                        )

        hook_seen: List[bool] = []

        def _check_finite_hook(g: torch.Tensor) -> torch.Tensor:
            hook_seen.append(bool(torch.isfinite(g).all()))
            return g

        def hooked_velocity(
            x: torch.Tensor, t: torch.Tensor, **extras: Any
        ) -> torch.Tensor:
            y = x * torch.tensor([0.25, 0.5], dtype=x.dtype, device=x.device)
            if y.requires_grad:
                y.register_hook(_check_finite_hook)
            return y

        hook_solver = ODESolver(velocity_model=hooked_velocity)
        _, ll_hook = hook_solver.compute_likelihood(
            x_1=x_1,
            log_p0=log_p0,
            step_size=1.0,
            method="euler",
            exact_divergence=True,
            batched_divergence=False,
        )
        self.assertTrue(hook_seen and all(hook_seen))
        torch.testing.assert_close(ll_hook, expected, rtol=0.0, atol=1e-6)

    def test_batched_divergence_chunks_and_matches_default_on_nonlinear_field(
        self,
    ) -> None:
        # dim=100 crosses chunk size 64 -> 2 batched grad calls instead of 100.
        dim = 100
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(731)
            matrix = torch.randn(dim, dim, dtype=torch.float64) * 0.05
            x_base = torch.randn(2, dim, dtype=torch.float64)

        model = _NonlinearField(matrix)
        solver = ODESolver(velocity_model=model)
        log_p0 = lambda x: -0.5 * x.flatten(start_dim=1).square().sum(dim=1)

        orig_grad = torch.autograd.grad
        recorded_batched: List[bool] = []

        def spy_grad(*args: Any, **kwargs: Any) -> Any:
            recorded_batched.append(bool(kwargs.get("is_grads_batched", False)))
            return orig_grad(*args, **kwargs)

        with patch("torch.autograd.grad", side_effect=spy_grad):
            x0_bat, ll_bat = solver.compute_likelihood(
                x_1=x_base,
                log_p0=log_p0,
                step_size=None,
                method="euler",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                exact_divergence=True,
                batched_divergence=True,
                enable_grad=False,
            )
        self.assertEqual(recorded_batched, [True, True])
        x0_ref, ll_ref = solver.compute_likelihood(
            x_1=x_base,
            log_p0=log_p0,
            step_size=None,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            batched_divergence=False,
            enable_grad=False,
        )
        assert isinstance(x0_bat, torch.Tensor) and isinstance(x0_ref, torch.Tensor)
        torch.testing.assert_close(x0_bat, x0_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(ll_bat, ll_ref, rtol=1e-12, atol=1e-12)

        # Forward sampling with non-diagonal nonlinear field + enable_grad=True:
        # verifies off-diagonal Jacobian exclusion and non-zero spatial & weight grads.
        x_a = x_base.detach().clone().requires_grad_(True)
        x_b = x_base.detach().clone().requires_grad_(True)
        _, ll_fwd_bat = solver.sample(
            x_init=x_a,
            step_size=None,
            method="euler",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            log_p0=log_p0,
            exact_divergence=True,
            batched_divergence=True,
            enable_grad=True,
        )
        _, ll_fwd_ref = solver.sample(
            x_init=x_b,
            step_size=None,
            method="euler",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            log_p0=log_p0,
            exact_divergence=True,
            batched_divergence=False,
            enable_grad=True,
        )
        torch.testing.assert_close(ll_fwd_bat, ll_fwd_ref, rtol=1e-12, atol=1e-12)
        gx_bat, gw_bat = torch.autograd.grad(ll_fwd_bat.sum(), (x_a, model.weight))
        gx_ref, gw_ref = torch.autograd.grad(ll_fwd_ref.sum(), (x_b, model.weight))
        torch.testing.assert_close(gx_bat, gx_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gw_bat, gw_ref, rtol=1e-12, atol=1e-12)

        # exact_divergence=False ignores batched_divergence cleanly.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(732)
            _, ll_h0 = solver.compute_likelihood(
                x_1=x_base,
                log_p0=log_p0,
                step_size=None,
                exact_divergence=False,
                batched_divergence=False,
            )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(732)
            _, ll_h1 = solver.compute_likelihood(
                x_1=x_base,
                log_p0=log_p0,
                step_size=None,
                exact_divergence=False,
                batched_divergence=True,
            )
        self.assertTrue(torch.equal(ll_h0, ll_h1))

    def test_batched_divergence_allow_unused_x_and_bool_validation(self) -> None:
        log_p0 = lambda x: -0.5 * x.flatten(start_dim=1).square().sum(dim=1)

        # 1. Detached x-independent field: succeeds with allow_unused_x=True, raises with False.
        trans_solver = ODESolver(
            velocity_model=lambda x, t, **extras: torch.ones_like(x) * 0.5
        )
        _, ll_trans = trans_solver.compute_likelihood(
            x_1=torch.ones(2, 4),
            log_p0=log_p0,
            step_size=None,
            method="euler",
            exact_divergence=True,
            allow_unused_x=True,
            batched_divergence=True,
        )
        torch.testing.assert_close(
            ll_trans, log_p0(torch.full((2, 4), 0.5)), rtol=1e-6, atol=1e-6
        )
        with self.assertRaises(RuntimeError):
            trans_solver.compute_likelihood(
                x_1=torch.ones(2, 4),
                log_p0=log_p0,
                step_size=None,
                method="euler",
                exact_divergence=True,
                allow_unused_x=False,
                batched_divergence=True,
            )

        # 2. Parameter-only x-independent field (ut.requires_grad=True, grads is None,
        # dim=100 breaks after chunk 1): succeeds with allow_unused_x=True and preserves param grad;
        # raises RuntimeError with allow_unused_x=False.
        pmodel = _ParamOnlyField(dim=100)
        psolver = ODESolver(velocity_model=pmodel)
        x_p = torch.ones(2, 100, dtype=torch.float64)
        _, ll_p = psolver.compute_likelihood(
            x_1=x_p,
            log_p0=log_p0,
            step_size=None,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            allow_unused_x=True,
            batched_divergence=True,
            enable_grad=True,
        )
        (g_bias,) = torch.autograd.grad(ll_p.sum(), (pmodel.bias,))
        # x_0 = 1 - b, ll = -0.5 * sum((1 - b)^2) -> d(ll)/db = 2 * (1 - b) = 1.5
        torch.testing.assert_close(
            g_bias, torch.full((100,), 1.5, dtype=torch.float64), rtol=1e-12, atol=1e-12
        )
        with self.assertRaises(RuntimeError):
            psolver.compute_likelihood(
                x_1=x_p,
                log_p0=log_p0,
                step_size=None,
                method="euler",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                exact_divergence=True,
                allow_unused_x=False,
                batched_divergence=True,
            )

        # 3. Exact bool validation across compute_likelihood, sample(log_p0=...), and sample(log_p0=None).
        zero_solver = ODESolver(velocity_model=lambda x, t, **extras: x * 0.0)
        for bad in (1, 0, "true", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    zero_solver.compute_likelihood(
                        x_1=torch.zeros(2, 2),
                        log_p0=log_p0,
                        step_size=None,
                        time_grid=torch.tensor([0.0, 1.0]),
                        exact_divergence=True,
                        batched_divergence=bad,  # type: ignore[arg-type]
                    )
                with self.assertRaises(TypeError):
                    zero_solver.sample(  # type: ignore[call-overload]
                        x_init=torch.zeros(2, 2),
                        step_size=None,
                        log_p0=log_p0,
                        exact_divergence=True,
                        batched_divergence=bad,
                    )
                with self.assertRaises(TypeError):
                    zero_solver.sample(  # type: ignore[call-overload]
                        x_init=torch.zeros(2, 2),
                        step_size=None,
                        log_p0=None,
                        batched_divergence=bad,
                    )

    def test_hutchinson_direct_vjp_bounded_basis_and_unbatched_early_exit(
        self,
    ) -> None:
        log_p0 = lambda x: -0.5 * x.flatten(start_dim=1).square().sum(dim=1)

        # 1. Hutchinson divergence passes grad_outputs=z directly (0 einsum calls),
        # preserves exact gradients with enable_grad=True across dtypes and 4-D states.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(740)
            a_mat = torch.randn(16, 16, dtype=torch.float64) * 0.05
            x_4d = torch.randn(2, 2, 2, 4, dtype=torch.float64)

        model = _NonlinearField(a_mat)
        solver = ODESolver(velocity_model=model)
        einsum_calls = 0
        orig_einsum = torch.einsum

        def spy_einsum(*args: Any, **kwargs: Any) -> Any:
            nonlocal einsum_calls
            einsum_calls += 1
            return orig_einsum(*args, **kwargs)

        x_in = x_4d.clone().requires_grad_(True)
        with patch("torch.einsum", side_effect=spy_einsum), torch.random.fork_rng(
            devices=[]
        ):
            torch.default_generator.manual_seed(741)
            _, ll_hutch = solver.compute_likelihood(
                x_1=x_in,
                log_p0=log_p0,
                step_size=0.5,
                method="euler",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                exact_divergence=False,
                enable_grad=True,
            )
        self.assertEqual(einsum_calls, 0)
        gx_h, gw_h = torch.autograd.grad(ll_hutch.sum(), (x_in, model.weight))
        self.assertTrue(torch.isfinite(gx_h).all() and torch.isfinite(gw_h).all())

        # Independent oracle on linear diagonal field: for u(x) = diag(d) @ x,
        # Rademacher z satisfies z^T diag(d) z == sum(d) identically for EVERY draw z.
        diag_vals = torch.tensor([0.2, -0.3, 0.5, 0.1], dtype=torch.float64)
        x_lin = torch.tensor([[[1.0, -2.0], [0.5, 1.5]]], dtype=torch.float64)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(hutch_dtype=dtype), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(742)
                w_dt = torch.nn.Parameter(diag_vals.to(dtype=dtype))
                s_dt = ODESolver(
                    velocity_model=lambda x, t, _w=w_dt, **extras: x * _w.view(1, 2, 2)
                )
                x_dt = x_lin.to(dtype=dtype)
                x0_dt, ll_dt = s_dt.compute_likelihood(
                    x_1=x_dt,
                    log_p0=log_p0,
                    step_size=1.0,
                    method="euler",
                    time_grid=torch.tensor([1.0, 0.0], dtype=dtype),
                    exact_divergence=False,
                    enable_grad=True,
                )
                # 1 backward Euler step: x_0 = x_1 - u(x_1) = (1 - d) * x_1,
                # log_det = -sum(d).
                exp_x0 = (1.0 - diag_vals).view(1, 2, 2) * x_lin
                exp_ll = log_p0(exp_x0) - diag_vals.sum()
                tol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
                torch.testing.assert_close(
                    x0_dt.to(torch.float64), exp_x0, rtol=tol, atol=tol
                )
                torch.testing.assert_close(
                    ll_dt.to(torch.float64), exp_ll, rtol=tol, atol=tol
                )
                (gw_lin,) = torch.autograd.grad(ll_dt.sum(), (w_dt,))
                # d/dw [-0.5 * sum((1-w)^2 * x^2) - sum(w)] = (1 - w) * x^2 - 1
                exp_gw = (1.0 - diag_vals) * x_lin.flatten().square() - 1.0
                gtol = 5e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
                if dtype == torch.float64:
                    gtol = 1e-12
                torch.testing.assert_close(
                    gw_lin.to(torch.float64), exp_gw, rtol=gtol, atol=gtol
                )

        # Numerical precision regression under CPU bfloat16 autocast: with
        # u(x, t) = x at D=3001, main's einsum rounds the trace to -3008 whereas
        # direct VJP + fp32 sum recovers the exact trace -3001.
        id_solver = ODESolver(velocity_model=lambda x, t, **extras: x)
        x_3001 = torch.zeros(1, 3001, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]), torch.autocast(
            "cpu", dtype=torch.bfloat16
        ):
            torch.default_generator.manual_seed(745)
            _, ll_3001 = id_solver.compute_likelihood(
                x_1=x_3001,
                log_p0=log_p0,
                step_size=1.0,
                method="euler",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float32),
                exact_divergence=False,
            )
        torch.testing.assert_close(
            ll_3001, torch.tensor([-3001.0], dtype=torch.float32), rtol=0.0, atol=0.0
        )

        # 2. Batched exact divergence uses O(64 * D) per-chunk bases (zero upfront
        # O(D^2) storage and zero torch.arange allocations inside the chunk loop),
        # allocates no basis on detached allow_unused_x=True, and supports empty batches.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(743)
            m80 = _NonlinearField(torch.randn(80, 80, dtype=torch.float64) * 0.02)
            x80 = torch.randn(2, 80, dtype=torch.float64)
        s80 = ODESolver(velocity_model=m80)
        _, ll_multi = s80.compute_likelihood(
            x_1=x80,
            log_p0=log_p0,
            step_size=0.25,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            batched_divergence=True,
        )
        _, ll_multi_ref = s80.compute_likelihood(
            x_1=x80,
            log_p0=log_p0,
            step_size=0.25,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            batched_divergence=False,
        )
        torch.testing.assert_close(ll_multi, ll_multi_ref, rtol=1e-12, atol=1e-12)

        x_emp, ll_emp = s80.compute_likelihood(
            x_1=torch.empty(0, 80, dtype=torch.float64),
            log_p0=log_p0,
            step_size=None,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
            batched_divergence=True,
        )
        self.assertEqual(x_emp.shape, (0, 80))
        self.assertEqual(ll_emp.shape, (0,))

        # Bounded O(64 * D) storage check on CUDA: detached allow_unused_x=True at
        # D=4096 must allocate < 2 MiB (not 64 MiB from an upfront O(D^2) basis).
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            det_solver = ODESolver(
                velocity_model=lambda x, t, **extras: torch.zeros_like(x)
            )
            x_big = torch.ones(1, 4096, device=dev, dtype=torch.float32)
            torch.cuda.synchronize()
            b0 = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            det_solver.compute_likelihood(
                x_1=x_big,
                log_p0=log_p0,
                step_size=None,
                method="euler",
                exact_divergence=True,
                batched_divergence=True,
                allow_unused_x=True,
            )
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated(dev) - b0) / (1024**2)
            self.assertLess(peak_mb, 2.0)

        # 3. Unbatched exact divergence with allow_unused_x=True exits immediately
        # when ut does not require grad (0 calls to gradient()).
        trans_solver = ODESolver(
            velocity_model=lambda x, t, **extras: torch.ones_like(x) * 0.5
        )
        with patch(
            "flow_matching.solver.ode_solver.gradient", wraps=gradient
        ) as mock_grad:
            _, ll_u = trans_solver.compute_likelihood(
                x_1=torch.ones(2, 16),
                log_p0=log_p0,
                step_size=None,
                method="euler",
                exact_divergence=True,
                allow_unused_x=True,
                batched_divergence=False,
            )
        self.assertEqual(mock_grad.call_count, 0)
        torch.testing.assert_close(
            ll_u, log_p0(torch.full((2, 16), 0.5)), rtol=1e-6, atol=1e-6
        )

        # 4. Flattened (B, D) model output for higher-rank (B, 2, 2) state must
        # work in Hutchinson divergence for both compute_likelihood and sample(log_p0=...).
        flat_solver = ODESolver(
            velocity_model=lambda x, t, **extras: 0.25 * x.flatten(start_dim=1)
        )
        x_3d = torch.zeros(3, 2, 2, dtype=torch.float64)
        expected_ll_flat = torch.full((3,), -1.0, dtype=torch.float64)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(744)
            _, ll_cl_flat = flat_solver.compute_likelihood(
                x_1=x_3d,
                log_p0=log_p0,
                step_size=None,
                method="euler",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                exact_divergence=False,
            )
            _, ll_sp_flat = flat_solver.sample(
                x_init=x_3d,
                step_size=None,
                method="euler",
                time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                log_p0=log_p0,
                exact_divergence=False,
            )
        torch.testing.assert_close(ll_cl_flat, expected_ll_flat, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(ll_sp_flat, expected_ll_flat, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
