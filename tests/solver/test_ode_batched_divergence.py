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
from flow_matching.utils import ModelWrapper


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


if __name__ == "__main__":
    unittest.main()
