# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from unittest import mock

import flow_matching.solver.riemannian_ode_solver as ros_mod

import numpy as np
import torch
from flow_matching.solver import ODESolver, RiemannianODESolver
from flow_matching.solver.ode_solver import _promote_ode_time_grid
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, Manifold, Sphere
from torch.func import vmap
from torch.fx.experimental.proxy_tensor import make_fx


class _NegIdentityVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return -x


class _CubicTimeVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.ones_like(x) * (3.0 * (t.to(dtype=x.dtype) ** 2))


class _ZeroVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.zeros_like(x)


class _ConstHalfVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.ones_like(x) * 0.5


class _StateTimeField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return torch.sin(x) * (1.0 + t) + t**2


class _RaisingVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        raise RuntimeError("velocity failed mid-loop")


class _RaisingProjManifold(Manifold):
    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return x + u

    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return y - x

    def projx(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("projx failed")

    def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return u


class TestOdeExplicitAdamsF64TolAndRiemannianVmap(unittest.TestCase):
    def test_explicit_adams_order_four_convergence_sample_and_likelihood(self) -> None:
        """explicit_adams converges at order >= 3.5 from N=16 to N=64 on both sample() and compute_likelihood()."""
        solver = ODESolver(_NegIdentityVel())
        x0 = torch.ones((2, 2), dtype=torch.float64)
        exact_x = math.exp(-1.0)
        errs_s = {}
        for n in (16, 32, 64):
            out = solver.sample(
                x0,
                step_size=1.0 / n,
                method="explicit_adams",
                time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            )
            errs_s[n] = float((out - exact_x).abs().max().item())
        self.assertLess(errs_s[32], errs_s[16])
        self.assertLess(errs_s[64], errs_s[32])
        order_s = math.log2(errs_s[16] / errs_s[64]) / 2.0
        self.assertGreaterEqual(order_s, 3.5, f"sample order={order_s}, errs={errs_s}")

        def lp0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.square().sum(dim=1)

        exact_ll = -0.5 * (2.0 * (math.e**2)) + 2.0
        errs_l = {}
        for n in (16, 32, 64):
            _, ll = solver.compute_likelihood(
                x0,
                log_p0=lp0,
                step_size=1.0 / n,
                method="explicit_adams",
                time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
                exact_divergence=True,
            )
            errs_l[n] = float((ll - exact_ll).abs().max().item())
        self.assertLess(errs_l[32], errs_l[16])
        self.assertLess(errs_l[64], errs_l[32])
        order_l = math.log2(errs_l[16] / errs_l[64]) / 2.0
        self.assertGreaterEqual(
            order_l, 3.5, f"likelihood order={order_l}, errs={errs_l}"
        )

    def test_float64_fixed_step_grid_precision_and_promote_compile(self) -> None:
        """Float64 states integrate fixed-step default float32 grids in float64 precision, and _promote_ode_time_grid compiles cleanly."""
        solver = ODESolver(_CubicTimeVel())
        x0 = torch.zeros((2, 2), dtype=torch.float64)
        out = solver.sample(x0, step_size=1.0 / 30.0, method="rk4")
        err = float((out - 1.0).abs().max().item())
        self.assertLess(err, 1e-13, f"Expected float64 precision < 1e-13, got {err}")

        try:
            c_fn = torch.compile(
                lambda tg: _promote_ode_time_grid(
                    tg, torch.device("cpu"), torch.float64
                ),
                fullgraph=True,
                backend="aot_eager",
            )
            promoted = c_fn(torch.tensor([0.0, 1.0], dtype=torch.float32))
            self.assertEqual(promoted.dtype, torch.float64)
            # Non-float64 states take the float32 branch (no torch.promote_types).
            c_fn32 = torch.compile(
                lambda tg: _promote_ode_time_grid(
                    tg, torch.device("cpu"), torch.float32
                ),
                fullgraph=True,
                backend="aot_eager",
            )
            promoted32 = c_fn32(torch.tensor([0.0, 1.0], dtype=torch.float16))
            self.assertEqual(promoted32.dtype, torch.float32)
        finally:
            torch._dynamo.reset()

    def test_empty_likelihood_transforms_and_tolerance_and_overflow_validation(
        self,
    ) -> None:
        """B=0 likelihood compiles, vmaps, and traces via make_fx; 2-D augmented tolerances and 10**400 raise ValueError."""
        solver = ODESolver(_ZeroVel())

        def lp0(z: torch.Tensor) -> torch.Tensor:
            return torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)

        x_empty = torch.empty((0, 2))
        tg_rev = torch.tensor([1.0, 0.0])
        tg_fwd = torch.tensor([0.0, 1.0])
        try:
            c_ll = torch.compile(
                lambda x, t: solver.compute_likelihood(
                    x, log_p0=lp0, step_size=None, method="euler", time_grid=t
                )[1],
                fullgraph=True,
                backend="aot_eager",
            )
            self.assertEqual(tuple(c_ll(x_empty, tg_rev).shape), (0,))
            c_sf = torch.compile(
                lambda x, t: solver.sample(
                    x, step_size=None, method="euler", time_grid=t, log_p0=lp0
                )[1],
                fullgraph=True,
                backend="aot_eager",
            )
            self.assertEqual(tuple(c_sf(x_empty, tg_fwd).shape), (0,))
        finally:
            torch._dynamo.reset()

        gm = make_fx(
            lambda x, t: solver.compute_likelihood(
                x, log_p0=lp0, step_size=None, method="euler", time_grid=t
            )[1]
        )(x_empty, tg_rev)
        self.assertEqual(tuple(gm(x_empty, tg_rev).shape), (0,))

        # vmap over time_grid with B=0 likelihood
        vm_ll = vmap(
            lambda tg: solver.compute_likelihood(
                x_empty, log_p0=lp0, step_size=None, method="euler", time_grid=tg
            )[1]
        )(tg_rev.unsqueeze(0))
        self.assertEqual(tuple(vm_ll.shape), (1, 0))

        # 2-D (2, 3) and (2, 1) atol/rtol on augmented likelihoods raise ValueError
        x2 = torch.ones((2, 3))
        for bad_tol in (
            torch.full((2, 3), 1e-4),
            torch.full((2, 1), 1e-4),
            np.full((2, 3), 1e-4),
        ):
            with self.assertRaises(ValueError):
                solver.compute_likelihood(
                    x2, log_p0=lp0, step_size=None, method="dopri5", atol=bad_tol
                )
            with self.assertRaises(ValueError):
                solver.sample(
                    x2, step_size=None, method="dopri5", log_p0=lp0, rtol=bad_tol
                )

        # 10**400 step_size / atol / rtol raise ValueError (not OverflowError)
        with self.assertRaises(ValueError):
            solver.sample(x2, step_size=10**400, method="euler")
        with self.assertRaises(ValueError):
            solver.sample(x2, step_size=None, method="dopri5", atol=10**400)
        with self.assertRaises(ValueError):
            RiemannianODESolver(Euclidean(), _ZeroVel()).sample(
                x2, step_size=10**400, method="euler"
            )

    def test_riemannian_duplicate_grid_vmap_compile_diff_grads_and_tqdm_cleanup(
        self,
    ) -> None:
        """projx=False duplicate grids agree across eager/vmap/compile, preserve exact time_grid derivatives, and close tqdm bars on exceptions."""
        sol_sp = RiemannianODESolver(Sphere(), _ConstHalfVel())
        x0 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
        tg = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float64)
        oe = sol_sp.sample(
            x0,
            step_size=None,
            method="euler",
            projx=False,
            time_grid=tg,
            return_intermediates=True,
        )
        ov = vmap(
            lambda xi: sol_sp.sample(
                xi,
                step_size=None,
                method="euler",
                projx=False,
                time_grid=tg,
                return_intermediates=True,
            )
        )(x0).transpose(0, 1)
        try:
            oc = torch.compile(
                lambda x, t: sol_sp.sample(
                    x,
                    step_size=None,
                    method="euler",
                    projx=False,
                    time_grid=t,
                    return_intermediates=True,
                ),
                fullgraph=True,
                backend="aot_eager",
            )(x0, tg)
        finally:
            torch._dynamo.reset()
        torch.testing.assert_close(ov[1], ov[2], rtol=0.0, atol=0.0)
        torch.testing.assert_close(oc[1], oc[2], rtol=0.0, atol=0.0)
        torch.testing.assert_close(ov, oe, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(oc, oe, rtol=1e-12, atol=1e-12)
        # torch.compile(fullgraph=True) with return_intermediates=False must not hit uninitialized closure cells
        oe_fin = sol_sp.sample(
            x0,
            None,
            method="euler",
            projx=False,
            time_grid=tg,
            return_intermediates=False,
        )
        try:
            c_fin = torch.compile(
                lambda x, t: sol_sp.sample(
                    x,
                    None,
                    method="euler",
                    projx=False,
                    time_grid=t,
                    return_intermediates=False,
                ),
                fullgraph=True,
                backend="aot_eager",
            )(x0, tg)
            torch.testing.assert_close(c_fin, oe_fin, rtol=1e-12, atol=1e-12)
            sol_euc_c = RiemannianODESolver(Euclidean(), _StateTimeField())
            x_ec = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
            t_ec = torch.tensor(
                [0.0, 0.5, 1.0], dtype=torch.float64, requires_grad=True
            )
            c_tr = torch.compile(
                lambda x, t: sol_euc_c.sample(
                    x,
                    None,
                    method="euler",
                    projx=True,
                    time_grid=t,
                    return_intermediates=False,
                    enable_grad=True,
                ),
                fullgraph=True,
                backend="aot_eager",
            )(x_ec, t_ec)
            self.assertTrue(torch.isfinite(c_tr).all())
        finally:
            torch._dynamo.reset()

        # Differentiable projx=False duplicate grids must preserve exact one-sided time_grid derivatives
        sol_diff = RiemannianODESolver(Euclidean(), _StateTimeField())
        xd = torch.tensor([[0.3, -0.7, 0.5]], dtype=torch.float64)
        for grid_vals in ([0.0, 0.7, 1.0, 1.0], [0.0, 0.5, 0.5, 1.0], [0.5, 0.5]):
            t_fin = torch.tensor(grid_vals, dtype=torch.float64, requires_grad=True)
            t_int = torch.tensor(grid_vals, dtype=torch.float64, requires_grad=True)
            yf = sol_diff.sample(
                xd,
                None,
                method="euler",
                projx=False,
                time_grid=t_fin,
                return_intermediates=False,
                enable_grad=True,
            )
            yi = sol_diff.sample(
                xd,
                None,
                method="euler",
                projx=False,
                time_grid=t_int,
                return_intermediates=True,
                enable_grad=True,
            )
            (gf,) = torch.autograd.grad(yf.sum(), (t_fin,))
            (gi,) = torch.autograd.grad(yi[-1].sum(), (t_int,))
            torch.testing.assert_close(gi, gf, rtol=0.0, atol=1e-12)
            if grid_vals == [0.0, 0.5, 0.5, 1.0]:
                t_mid = torch.tensor(grid_vals, dtype=torch.float64, requires_grad=True)
                yi_mid = sol_diff.sample(
                    xd,
                    None,
                    method="euler",
                    projx=False,
                    time_grid=t_mid,
                    return_intermediates=True,
                    enable_grad=True,
                )
                (g_mid,) = torch.autograd.grad(yi_mid[2].sum(), (t_mid,))
                self.assertGreater(abs(g_mid[2].item()), 1.0)

        # verbose=True must neither create a tqdm bar before projx fails nor leak one on mid-loop failure
        events: list[str] = []

        class _FakeTqdm:
            def __init__(self, iterable: object) -> None:
                events.append("open")
                self._iterable = iterable

            def __iter__(self) -> object:
                return iter(self._iterable)  # type: ignore[call-overload]

            def close(self) -> None:
                events.append("close")

        with mock.patch.object(ros_mod, "TQDM_AVAILABLE", True), mock.patch.object(
            ros_mod, "tqdm", _FakeTqdm, create=True
        ):
            # Pre-loop projx failure: tqdm bar must never even be opened
            events.clear()
            with self.assertRaises(RuntimeError):
                RiemannianODESolver(_RaisingProjManifold(), _ZeroVel()).sample(
                    torch.ones((2, 2)),
                    step_size=None,
                    method="euler",
                    projx=True,
                    verbose=True,
                    time_grid=torch.tensor([0.0, 1.0]),
                )
            self.assertEqual(events, [])

            # Mid-loop velocity failure: opened tqdm bar must be closed immediately in finally
            events.clear()
            with self.assertRaises(RuntimeError):
                RiemannianODESolver(Euclidean(), _RaisingVel()).sample(
                    torch.ones((2, 2)),
                    step_size=None,
                    method="euler",
                    projx=False,
                    verbose=True,
                    time_grid=torch.tensor([0.0, 1.0]),
                )
            self.assertEqual(events, ["open", "close"])

    def test_likelihood_time_grid_checks_still_raise_under_compile(self) -> None:
        """Non-empty likelihoods keep the time_grid endpoint check under torch.compile."""
        solver = ODESolver(_NegIdentityVel())
        x = torch.ones((2, 2))

        def lp0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.square().sum(dim=1)

        try:
            with self.assertRaises(AssertionError):
                torch.compile(
                    lambda x_, t_: solver.compute_likelihood(
                        x_, log_p0=lp0, step_size=None, method="euler", time_grid=t_
                    )[1],
                    backend="aot_eager",
                )(x, torch.tensor([0.9, 0.0]))
            torch._dynamo.reset()
            with self.assertRaises(AssertionError):
                torch.compile(
                    lambda x_, t_: solver.sample(
                        x_, step_size=None, method="euler", time_grid=t_, log_p0=lp0
                    )[1],
                    backend="aot_eager",
                )(x, torch.tensor([0.0, 0.5]))
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
