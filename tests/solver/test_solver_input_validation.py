# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from dataclasses import dataclass

import numpy as np
import torch
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper


class _LinearVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return -0.5 * x


class TestODESolverInputValidation(unittest.TestCase):
    def test_tensor_step_gradient_inside_no_grad(self) -> None:
        devices = [("cpu", "cpu")]
        if torch.cuda.is_available():
            devices.extend([("cuda", "cpu"), ("cpu", "cuda"), ("cuda", "cuda")])
        for state_device, step_device in devices:
            for shape in ((1,), (1, 1)):
                with self.subTest(state=state_device, step=step_device, shape=shape):
                    x = torch.ones(
                        1,
                        1,
                        dtype=torch.float64,
                        device=state_device,
                        requires_grad=True,
                    )
                    h = torch.full(
                        shape,
                        0.3,
                        dtype=x.dtype,
                        device=step_device,
                        requires_grad=True,
                    )
                    self._check_step_gradient(x, h)

    def _check_step_gradient(self, x: torch.Tensor, h: torch.Tensor) -> None:
        solver = ODESolver(lambda x, t: x)

        def log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.square().sum(dim=1)

        # Euler takes three full steps and one remainder. The final state is
        # (1+h)^3 * (2-3h) forward and (1-h)^3 * 3h backward at h=0.3.
        for mode in ("sample", "forward_density", "backward_density"):
            with self.subTest(mode=mode):
                grid = x.new_tensor([0.0, 1.0])
                with torch.no_grad():
                    if mode == "sample":
                        y = solver.sample(
                            x,
                            step_size=h,
                            method="euler",
                            time_grid=grid,
                            enable_grad=True,
                        )
                    elif mode == "forward_density":
                        y, _ = solver.sample(
                            x,
                            step_size=h,
                            method="euler",
                            time_grid=grid,
                            log_p0=log_p0,
                            exact_divergence=True,
                            enable_grad=True,
                        )
                    else:
                        y, _ = solver.compute_likelihood(
                            x,
                            log_p0=log_p0,
                            step_size=h,
                            method="euler",
                            time_grid=grid.flip(0),
                            exact_divergence=True,
                            enable_grad=True,
                        )
                (grad_h,) = torch.autograd.grad(y.sum(), h, allow_unused=True)
                self.assertIsNotNone(grad_h)
                expected = -0.294 if mode == "backward_density" else -1.014
                torch.testing.assert_close(
                    grad_h, torch.full_like(h, expected), rtol=0.0, atol=1e-12
                )

    def test_ode_solver_validates_state_dtype_and_likelihood_ndim(self) -> None:
        solver = ODESolver(_LinearVelocity())

        def log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.square().sum(dim=1)

        for bad_state in (
            torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            torch.tensor([[True, False]], dtype=torch.bool),
        ):
            with self.subTest(kind="sample_bad_dtype", dtype=bad_state.dtype):
                with self.assertRaises(TypeError):
                    solver.sample(bad_state, step_size=0.5, method="euler")
            with self.subTest(kind="likelihood_bad_dtype", dtype=bad_state.dtype):
                with self.assertRaises(TypeError):
                    solver.compute_likelihood(
                        bad_state, log_p0=log_p0, step_size=0.5, method="euler"
                    )

        # Complex states are rejected on likelihood paths, but supported in plain sampling.
        x_cplx_bad = torch.complex(torch.ones(2, 2), torch.zeros(2, 2))
        with self.assertRaises(TypeError):
            solver.sample(x_cplx_bad, step_size=0.5, method="euler", log_p0=log_p0)
        with self.assertRaises(TypeError):
            solver.compute_likelihood(
                x_cplx_bad, log_p0=log_p0, step_size=0.5, method="euler"
            )

        rot_solver = ODESolver(lambda x, t: 1j * x)
        for c_dt, t_dt in (
            (torch.complex64, torch.float32),
            (torch.complex128, torch.float64),
        ):
            for method, ss in (("euler", 0.01), ("rk4", 0.01), ("dopri5", None)):
                with self.subTest(kind="complex_rotation", dtype=c_dt, method=method):
                    x0_c = torch.tensor(
                        [[1.0 + 2.0j, 3.0 - 1.0j]], dtype=c_dt, requires_grad=True
                    )
                    y_c = rot_solver.sample(
                        x0_c,
                        step_size=ss,
                        method=method,
                        time_grid=torch.tensor([0.0, 1.0], dtype=t_dt),
                        enable_grad=True,
                    )
                    self.assertEqual(y_c.dtype, c_dt)
                    expected_y = x0_c.detach() * torch.exp(torch.tensor(1j, dtype=c_dt))
                    tol = (
                        2e-2
                        if method == "euler"
                        else (
                            1e-4
                            if c_dt == torch.complex64 or method == "dopri5"
                            else 1e-6
                        )
                    )
                    torch.testing.assert_close(
                        y_c.detach(), expected_y, rtol=tol, atol=tol
                    )
                    (gx_c,) = torch.autograd.grad(y_c.real.sum(), (x0_c,))
                    expected_g = torch.full_like(
                        x0_c, complex(torch.exp(torch.tensor(-1j, dtype=c_dt)).item())
                    )
                    torch.testing.assert_close(gx_c, expected_g, rtol=tol, atol=tol)

        for bad_low_dim in (torch.tensor(1.0), torch.ones(4)):
            with self.subTest(
                kind="sample_log_p0_ndim", shape=tuple(bad_low_dim.shape)
            ):
                with self.assertRaises(ValueError):
                    solver.sample(
                        bad_low_dim,
                        step_size=0.5,
                        method="euler",
                        log_p0=log_p0,
                        exact_divergence=True,
                    )
            with self.subTest(
                kind="compute_likelihood_ndim", shape=tuple(bad_low_dim.shape)
            ):
                with self.assertRaises(ValueError):
                    solver.compute_likelihood(
                        bad_low_dim,
                        log_p0=log_p0,
                        step_size=0.5,
                        method="euler",
                        exact_divergence=True,
                    )

    def test_ode_solver_half_precision_accumulates_in_float32(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.bfloat16, torch.float16):
                with self.subTest(device=dev, dtype=dt, case="1000_small_steps"):
                    seen_dtypes: list[torch.dtype] = []

                    def _const_one(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                        seen_dtypes.append(x.dtype)
                        return torch.ones_like(x)

                    x0 = torch.ones((2, 3), device=dev, dtype=dt, requires_grad=True)
                    y = ODESolver(_const_one).sample(
                        x0,
                        step_size=1e-3,
                        method="euler",
                        time_grid=torch.tensor(
                            [0.0, 1.0], device=dev, dtype=torch.float32
                        ),
                        enable_grad=True,
                    )
                    self.assertEqual(y.dtype, dt)
                    self.assertTrue(all(d == dt for d in seen_dtypes))
                    torch.testing.assert_close(
                        y.float(),
                        torch.full((2, 3), 2.0, device=dev),
                        rtol=1e-3,
                        atol=1e-3,
                    )
                    (gx,) = torch.autograd.grad(y.sum(), (x0,))
                    torch.testing.assert_close(
                        gx.float(),
                        torch.ones((2, 3), device=dev),
                        rtol=1e-2,
                        atol=1e-2,
                    )
                with self.subTest(device=dev, dtype=dt, case="half_linear_cat_xt"):
                    if dev == "cpu" and dt == torch.float16:
                        continue
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(0)
                        else:
                            torch.cuda.manual_seed(0)
                        lin = torch.nn.Linear(3, 2, bias=False, device=dev, dtype=dt)
                    with torch.no_grad():
                        lin.weight.zero_()
                        lin.weight[:, :2].copy_(
                            torch.eye(2, device=dev, dtype=torch.float32)
                        )
                        lin.weight[:, 2].fill_(1.0)
                    x0_l = torch.ones((2, 2), device=dev, dtype=dt)
                    cat_solver = ODESolver(
                        lambda x, t: lin(
                            torch.cat(
                                (x, t.reshape(-1, 1).expand(x.shape[0], 1)), dim=-1
                            )
                        )
                    )
                    # Default (omitted) time_grid keeps half-precision t compatibility
                    y_def = cat_solver.sample(x0_l, step_size=0.5, method="euler")
                    self.assertEqual(y_def.dtype, dt)
                    self.assertTrue(torch.isfinite(y_def).all())
                    y_l = cat_solver.sample(
                        x0_l,
                        step_size=None,
                        method="euler",
                        time_grid=torch.linspace(
                            0.0, 0.125, 5, device=dev, dtype=torch.float32
                        ),
                    )
                    self.assertEqual(y_l.dtype, dt)
                    torch.testing.assert_close(
                        y_l.float(),
                        torch.full((2, 2), 1.125, device=dev),
                        rtol=2e-2,
                        atol=2e-2,
                    )
                    # Also verify _integrate_with_divergence passes t in x_init.dtype
                    # for both sample(..., log_p0=...) and compute_likelihood(...).
                    log_p0_h = lambda z: -0.5 * z.float().square().sum(dim=1)
                    y_fwd, lp_fwd = cat_solver.sample(
                        x0_l,
                        step_size=None,
                        method="euler",
                        time_grid=torch.tensor([0.0, 1.0], device=dev, dtype=dt),
                        log_p0=log_p0_h,
                        exact_divergence=True,
                        preserve_time_dtype=False,
                    )
                    self.assertEqual(y_fwd.dtype, dt)
                    self.assertTrue(torch.isfinite(lp_fwd).all())
                    y_bwd, lp_bwd = cat_solver.compute_likelihood(
                        x0_l,
                        log_p0=log_p0_h,
                        step_size=None,
                        method="euler",
                        time_grid=torch.tensor(
                            [1.0, 0.0], device=dev, dtype=torch.float32
                        ),
                        exact_divergence=True,
                        preserve_time_dtype=False,
                    )
                    self.assertEqual(y_bwd.dtype, dt)
                    self.assertTrue(torch.isfinite(lp_bwd).all())
        # FP32 time_grid preserves full-precision interior stage times on plain sample,
        # forward likelihood, and backward compute_likelihood (no rounding to t=1 or t=0).
        for dev in devices:
            for dt, eps in ((torch.bfloat16, 2.0**-10), (torch.float16, 2.0**-13)):
                with self.subTest(
                    device=dev,
                    dtype=dt,
                    case="fp32_time_grid_preserves_interior_stage_time",
                ):
                    x0_z = torch.zeros((1, 1), device=dev, dtype=dt)
                    grid_hi = torch.tensor(
                        [0.0, 1.0 - eps, 1.0], device=dev, dtype=torch.float32
                    )
                    log_p0_fn = lambda z: -0.5 * z.float().square().sum(dim=-1)

                    sol_sing = ODESolver(
                        lambda x, t: (1.0 - x.float()) / (1.0 - t.float())
                    )
                    y_plain = sol_sing.sample(
                        x0_z,
                        step_size=None,
                        method="euler",
                        time_grid=grid_hi,
                        preserve_time_dtype=True,
                    )
                    y_fwd_s, lp_fwd_s = sol_sing.sample(
                        x0_z,
                        step_size=None,
                        method="euler",
                        time_grid=grid_hi,
                        log_p0=log_p0_fn,
                        exact_divergence=True,
                        preserve_time_dtype=True,
                    )
                    # preserve_time_dtype=True keeps fp32 stage times in likelihood paths
                    y_def_hi, lp_def_hi = sol_sing.sample(
                        x0_z,
                        step_size=1.0 - eps,
                        method="euler",
                        log_p0=log_p0_fn,
                        exact_divergence=True,
                        preserve_time_dtype=True,
                    )
                    self.assertTrue(torch.isfinite(y_def_hi).all())
                    self.assertTrue(torch.isfinite(lp_def_hi).all())
                    self.assertTrue(torch.isfinite(y_plain).all())
                    self.assertTrue(torch.isfinite(y_fwd_s).all())
                    self.assertTrue(torch.isfinite(lp_fwd_s).all())
                    torch.testing.assert_close(
                        y_plain.float(),
                        torch.ones((1, 1), device=dev),
                        rtol=0.0,
                        atol=1e-2,
                    )
                    torch.testing.assert_close(
                        y_fwd_s.float(),
                        torch.ones((1, 1), device=dev),
                        rtol=0.0,
                        atol=1e-2,
                    )

                    sol_iso = ODESolver(
                        lambda x, t: 0.0 * x.float() + 1.0 / (1.0 - t.float())
                    )
                    y_iso = sol_iso.sample(
                        x0_z,
                        step_size=None,
                        method="euler",
                        time_grid=grid_hi,
                        preserve_time_dtype=True,
                    )
                    y_iso_f, _ = sol_iso.sample(
                        x0_z,
                        step_size=None,
                        method="euler",
                        time_grid=grid_hi,
                        log_p0=log_p0_fn,
                        exact_divergence=True,
                        allow_unused_x=True,
                        preserve_time_dtype=True,
                    )
                    torch.testing.assert_close(
                        y_iso.float(),
                        torch.full((1, 1), 2.0, device=dev),
                        rtol=0.0,
                        atol=2e-2,
                    )
                    torch.testing.assert_close(
                        y_iso_f.float(),
                        torch.full((1, 1), 2.0, device=dev),
                        rtol=0.0,
                        atol=2e-2,
                    )

            with self.subTest(
                device=dev, case="fp32_reverse_grid_preserves_near_zero_time"
            ):
                sol_rev = ODESolver(lambda x, t: 0.0 * x.float() + 1.0 / t.float())
                x1_z = torch.zeros((1, 1), device=dev, dtype=torch.float16)
                grid_lo = torch.tensor(
                    [1.0, 2.0**-26, 0.0], device=dev, dtype=torch.float32
                )
                x0_rev, lp_rev = sol_rev.compute_likelihood(
                    x_1=x1_z,
                    log_p0=lambda z: -0.5 * z.square().sum(dim=1),
                    step_size=None,
                    method="euler",
                    time_grid=grid_lo,
                    exact_divergence=True,
                    allow_unused_x=True,
                    preserve_time_dtype=True,
                )
                torch.testing.assert_close(
                    x0_rev.float(),
                    torch.full((1, 1), -2.0, device=dev),
                    rtol=0.0,
                    atol=1e-2,
                )
                torch.testing.assert_close(
                    lp_rev.float(),
                    torch.full((1,), -2.0, device=dev),
                    rtol=0.0,
                    atol=1e-2,
                )

        # Plain sample passes fp32 accumulator to fp32-returning models after step 0
        for dev in devices:
            for dt, c_val, exp_val in (
                (torch.bfloat16, 0.0016, 0.50390625),
                (torch.float16, 0.0002, 0.50048828125),
            ):
                with self.subTest(
                    device=dev, dtype=dt, case="wider_fp32_velocity_keeps_fp32_state"
                ):
                    y_w = ODESolver(
                        lambda x, t, c=c_val: 2.0 * (x.float() - 0.5) + c
                    ).sample(
                        torch.full((1, 1), 0.5, device=dev, dtype=dt),
                        step_size=0.5,
                        method="euler",
                    )
                    self.assertEqual(y_w.dtype, dt)
                    torch.testing.assert_close(
                        y_w.float().item(), exp_val, rtol=0.0, atol=1e-6
                    )
                    other_h = torch.float16 if dt == torch.bfloat16 else torch.bfloat16
                    d_m = 2.0**-10 if dt == torch.bfloat16 else 2.0**-13

                    def _mh_ode(
                        x: torch.Tensor,
                        t: torch.Tensor,
                        dv: float = d_m,
                        od: torch.dtype = other_h,
                    ) -> torch.Tensor:
                        return (2.0 * (x.float() - 0.5) + 2.0 * dv).to(dtype=od)

                    y_mh = ODESolver(_mh_ode).sample(
                        torch.full((1, 1), 0.5, device=dev, dtype=dt),
                        step_size=0.5,
                        method="euler",
                    )
                    self.assertEqual(y_mh.dtype, dt)
                    torch.testing.assert_close(
                        y_mh.float().item(), exp_val, rtol=0.0, atol=1e-6
                    )
                    y_tprom = ODESolver(
                        lambda x, t: 0.0 * x.float() + 1.0 / (1.0 - t.float())
                    ).sample(
                        torch.zeros((1, 1), device=dev, dtype=dt),
                        step_size=(1.0 - d_m) / 2.0,
                        method="euler",
                    )
                    self.assertTrue(torch.isfinite(y_tprom).all())
                    torch.testing.assert_close(
                        y_tprom.float().item(), 2.5, rtol=0.0, atol=2e-2
                    )

        # Unpromoted FP32 states preserve FP64 velocity precision and Python scalar returns.
        y_fp64_v = ODESolver(
            lambda x, t: torch.full_like(x, 1e39, dtype=torch.float64)
        ).sample(
            torch.zeros(1, 1, dtype=torch.float32),
            step_size=None,
            method="euler",
            time_grid=torch.tensor([0.0, 0.01]),
        )
        self.assertTrue(torch.isfinite(y_fp64_v).all())
        torch.testing.assert_close(
            y_fp64_v, torch.tensor([[1e37]], dtype=torch.float32), rtol=1e-4, atol=0.0
        )
        y_scalar_v = ODESolver(lambda x, t: 3.0).sample(
            torch.zeros(1, 1, dtype=torch.float32),
            step_size=None,
            method="euler",
            time_grid=torch.tensor([0.0, 0.5]),
        )
        torch.testing.assert_close(
            y_scalar_v, torch.tensor([[1.5]], dtype=torch.float32), rtol=1e-6, atol=0.0
        )

    def test_ode_solver_validates_atol_and_rtol(self) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 2)
        for bad_type in (True, False, "1e-5", None):
            with self.subTest(kind="atol_type", val=bad_type):
                with self.assertRaises(TypeError):
                    solver.sample(x, step_size=None, method="dopri5", atol=bad_type)  # type: ignore[arg-type]
            with self.subTest(kind="rtol_type", val=bad_type):
                with self.assertRaises(TypeError):
                    solver.sample(x, step_size=None, method="dopri5", rtol=bad_type)  # type: ignore[arg-type]
        for bad_val in (-1e-5, float("nan"), float("inf"), float("-inf")):
            with self.subTest(kind="atol_val", val=bad_val):
                with self.assertRaises(ValueError):
                    solver.sample(x, step_size=None, method="dopri5", atol=bad_val)
            with self.subTest(kind="rtol_val", val=bad_val):
                with self.assertRaises(ValueError):
                    solver.compute_likelihood(
                        x,
                        log_p0=lambda z: -0.5 * z.square().sum(dim=1),
                        step_size=None,
                        method="dopri5",
                        rtol=bad_val,
                    )
        with self.assertRaises(ValueError):
            solver.sample(x, step_size=None, method="dopri5", atol=0.0, rtol=0.0)
        # Absolute-only (rtol=0, atol>0) and relative-only (atol=0, rtol>0) remain valid.
        y_abs = ODESolver(lambda x, t: x).sample(
            torch.ones(2, 2, dtype=torch.float64),
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            atol=1e-9,
            rtol=0.0,
        )
        torch.testing.assert_close(
            y_abs,
            torch.full((2, 2), math.e, dtype=torch.float64),
            rtol=0.0,
            atol=1e-7,
        )
        y_rel = ODESolver(lambda x, t: x).sample(
            torch.ones(2, 2, dtype=torch.float64),
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
            atol=0.0,
            rtol=1e-9,
        )
        torch.testing.assert_close(
            y_rel,
            torch.full((2, 2), math.e, dtype=torch.float64),
            rtol=0.0,
            atol=1e-7,
        )
        # Valid tensor, ndarray, per-element tensor, and tuple tolerances remain supported
        for tol_pair in (
            (torch.tensor(1e-8), torch.tensor(1e-8)),
            (np.array(1e-8), np.array(1e-8)),
            (torch.full((2, 2), 1e-8), 1e-8),
        ):
            y_t = ODESolver(lambda x, t: x).sample(
                torch.ones(2, 2, dtype=torch.float64),
                step_size=None,
                method="dopri5",
                time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                atol=tol_pair[0],
                rtol=tol_pair[1],
            )
            torch.testing.assert_close(
                y_t,
                torch.full((2, 2), math.e, dtype=torch.float64),
                rtol=0.0,
                atol=1e-6,
            )
        x0_tup, lp_tup = ODESolver(lambda x, t: x).compute_likelihood(
            torch.ones(2, 2, dtype=torch.float64),
            log_p0=lambda z: -0.5 * z.square().sum(dim=1),
            step_size=None,
            method="dopri5",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            atol=(1e-8, 1e-6),
            rtol=(1e-8, 1e-6),
            exact_divergence=True,
        )
        self.assertTrue(torch.isfinite(x0_tup).all())
        self.assertTrue(torch.isfinite(lp_tup).all())
        for bad_t_type in (
            torch.tensor(True),
            torch.tensor(1e-5 + 0j),
            np.array(True),
            np.array(1e-5 + 0j),
            (True, 1e-5),
        ):
            with self.assertRaises(TypeError):
                solver.sample(x, step_size=None, method="dopri5", atol=bad_t_type)  # type: ignore[arg-type]
        for bad_t_val in (
            torch.tensor([]),
            torch.tensor(-1e-5),
            torch.tensor(float("nan")),
            np.array([]),
            np.array(-1e-5),
            (),
            (1e-5, -1e-5),
        ):
            with self.assertRaises(ValueError):
                solver.sample(x, step_size=None, method="dopri5", atol=bad_t_val)
        with self.assertRaises(ValueError):
            solver.sample(
                x,
                step_size=None,
                method="dopri5",
                atol=torch.tensor(0.0),
                rtol=torch.tensor(0.0),
            )
        for bad_ptd in (1, "true"):
            with self.assertRaises(TypeError):
                solver.sample(
                    x, step_size=0.5, preserve_time_dtype=bad_ptd  # type: ignore[call-overload]
                )
            with self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=lambda z: -0.5 * z.square().sum(dim=1),
                    step_size=0.5,
                    preserve_time_dtype=bad_ptd,  # type: ignore[arg-type]
                )

    def test_ode_solver_validates_bool_flags_step_size_and_time_grid(self) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 3)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        # Reject non-bool flags on paths that previously coerced them silently.
        for bad_flag in ("false", 1, 0):
            with self.subTest(sample_exact=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    log_p0=_log_p0,
                    exact_divergence=bad_flag,
                )
            with self.subTest(ll_exact=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    exact_divergence=bad_flag,  # type: ignore[arg-type]
                )
            with self.subTest(sample_interm=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    return_intermediates=bad_flag,
                )
            with self.subTest(ll_interm=bad_flag), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=0.5,
                    return_intermediates=bad_flag,  # type: ignore[arg-type]
                )
            with self.subTest(sample_unused=bad_flag), self.assertRaises(TypeError):
                solver.sample(  # type: ignore[call-overload]
                    x,
                    step_size=0.5,
                    allow_unused_x=bad_flag,
                )

        # Reject bool and non-real/multi-element/empty Tensor or ndarray step_size with TypeError.
        for bad_step_type in (
            True,
            False,
            torch.tensor(True),
            torch.tensor([]),
            torch.tensor([0.25, 0.5]),
            torch.tensor(0.25 + 0j),
            np.array(True),
            np.array([]),
            np.array([0.25, 0.5]),
            np.array(0.25 + 0j),
        ):
            with self.subTest(sample_step_type=bad_step_type), self.assertRaises(
                TypeError
            ):
                solver.sample(x, step_size=bad_step_type)  # type: ignore[arg-type]
            with self.subTest(ll_step_type=bad_step_type), self.assertRaises(TypeError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=bad_step_type,  # type: ignore[arg-type]
                )

        # Reject non-positive and non-finite step_size (including 0-D tensors) with ValueError.
        for bad_step_val in (
            0.0,
            -0.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            torch.tensor(0.0),
            torch.tensor(float("nan")),
        ):
            with self.subTest(sample_step_val=bad_step_val), self.assertRaises(
                ValueError
            ):
                solver.sample(x, step_size=bad_step_val)
            with self.subTest(ll_step_val=bad_step_val), self.assertRaises(ValueError):
                solver.compute_likelihood(
                    x,
                    log_p0=_log_p0,
                    step_size=bad_step_val,
                )

        # Reject non-floating time_grid with TypeError (active under python -O).
        for bad_dtype_grid in (
            torch.tensor([0, 1], dtype=torch.int64),
            torch.tensor([False, True], dtype=torch.bool),
        ):
            with self.subTest(sample_dtype=bad_dtype_grid.dtype), self.assertRaises(
                TypeError
            ):
                solver.sample(x, step_size=0.5, time_grid=bad_dtype_grid)
            with self.subTest(ll_dtype=bad_dtype_grid.dtype), self.assertRaises(
                TypeError
            ):
                solver.compute_likelihood(
                    x, log_p0=_log_p0, step_size=0.5, time_grid=bad_dtype_grid
                )

        # Reject empty, non-1D, non-finite, and non-monotonic time_grid with ValueError.
        for bad_grid in (
            torch.tensor([]),
            torch.tensor(0.0),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([0.0, float("nan"), 1.0]),
            torch.tensor([0.0, float("inf")]),
            torch.tensor([0.0, 0.5, 0.5, 1.0]),
            torch.tensor([1.0, 2.0, 0.0]),
        ):
            with self.subTest(sample_grid=bad_grid.tolist()), self.assertRaises(
                ValueError
            ):
                solver.sample(x, step_size=0.5, time_grid=bad_grid)
            with self.subTest(ll_grid=bad_grid.tolist()), self.assertRaises(ValueError):
                solver.compute_likelihood(
                    x, log_p0=_log_p0, step_size=0.5, time_grid=bad_grid
                )

    def test_ode_solver_preserves_numpy_real_0d_tensor_step_size_and_single_point_grid(
        self,
    ) -> None:
        solver = ODESolver(_LinearVelocity())
        x = torch.ones(2, 3, dtype=torch.float64)
        grid = torch.tensor([0.0, 1.0], dtype=torch.float64)
        expected = solver.sample(x, step_size=0.25, method="euler", time_grid=grid)

        def _log_p0(z: torch.Tensor) -> torch.Tensor:
            return -0.5 * z.flatten(start_dim=1).square().sum(dim=1)

        for real_step in (
            np.float16(0.25),
            np.float32(0.25),
            np.float64(0.25),
            np.array(0.25, dtype=np.float64),
            np.array([0.25], dtype=np.float64),
            torch.tensor(0.25, dtype=torch.float64),
            torch.tensor([0.25], dtype=torch.float64),
        ):
            with self.subTest(
                step_type=type(real_step).__name__,
                shape=getattr(real_step, "shape", ()),
            ):
                actual = solver.sample(
                    x,
                    step_size=real_step,
                    method="euler",
                    time_grid=grid,
                )
                torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

        # Differentiable 0-D and 1-element Tensor step_size must preserve gradients through odeint.
        # For u(x, t) = x on [0, 1] with Euler step h = 0.3, y(h) = (1 + h)^3 * (2 - 3h)
        # and dy/dh = 3*(1 + h)^2*(2 - 3h) - 3*(1 + h)^3 = -1.014 at h = 0.3.
        pos_solver = ODESolver(lambda x, t: x)
        for h_raw in (0.3, [0.3], [[0.3]]):
            with self.subTest(grad_h=h_raw):
                x_g = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
                h_g = torch.tensor(h_raw, dtype=torch.float64, requires_grad=True)
                y_g = pos_solver.sample(
                    x_g,
                    step_size=h_g,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
                    enable_grad=True,
                )
                grad_h = torch.autograd.grad(y_g.sum(), h_g, allow_unused=True)[0]
                self.assertIsNotNone(grad_h)
                assert grad_h is not None
                self.assertEqual(grad_h.shape, h_g.shape)
                torch.testing.assert_close(
                    grad_h.reshape(()),
                    torch.tensor(-1.014, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

        # 0-D tensor step_size also works for compute_likelihood.
        _, ll_float = solver.compute_likelihood(
            x,
            _log_p0,
            step_size=0.25,
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        _, ll_tensor = solver.compute_likelihood(
            x,
            _log_p0,
            step_size=torch.tensor(0.25),
            method="euler",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        torch.testing.assert_close(ll_tensor, ll_float, rtol=0.0, atol=0.0)

        # Single-point time_grid returns x_init (or shape (1, *x.shape) for intermediates).
        single_grid = torch.tensor([0.5], dtype=torch.float64)
        out_final = solver.sample(x, step_size=None, time_grid=single_grid)
        torch.testing.assert_close(out_final, x, rtol=0.0, atol=0.0)
        out_interm = solver.sample(
            x, step_size=None, time_grid=single_grid, return_intermediates=True
        )
        self.assertEqual(tuple(out_interm.shape), (1, 2, 3))
        torch.testing.assert_close(out_interm[0], x, rtol=0.0, atol=0.0)

    def test_r4_ode_empty_states_tolerances_half_time_grid_scalar_log_p0_and_half_module(
        self,
    ) -> None:
        """Verify empty-state adaptive ODEs, pairwise/tuple tolerance checks, half time_grid promotion, B=1 0-D float64 log_p0, and half-weight fp32-output nn.Module."""

        class _ZeroField(torch.nn.Module):
            def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(x)

        class _HalfWeightFloatOut(torch.nn.Module):
            def __init__(self, dtype: torch.dtype, device: str) -> None:
                super().__init__()
                with torch.random.fork_rng(
                    devices=[] if device == "cpu" else [torch.cuda.current_device()]
                ):
                    if device == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    self.lin = torch.nn.Linear(
                        4, 4, bias=False, device=device, dtype=dtype
                    )
                with torch.no_grad():
                    self.lin.weight.copy_(
                        torch.eye(4, device=device).to(dtype=dtype) * 0.5
                    )

            def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return self.lin(x).float()

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            zero_solver = ODESolver(_ZeroField())

            # 1. Empty states (0, 4) and (2, 0) work cleanly on adaptive dopri5 (sample + likelihood, no hang!)
            for e_shape in ((0, 4), (2, 0)):
                with self.subTest(device=dev, case="empty_dopri5", shape=e_shape):
                    x_e = torch.empty(e_shape, device=dev, requires_grad=True)
                    tg3 = torch.tensor([0.0, 0.5, 1.0], device=dev)
                    out_e = zero_solver.sample(
                        x_e,
                        step_size=None,
                        method="dopri5",
                        time_grid=tg3,
                        return_intermediates=True,
                        enable_grad=True,
                    )
                    self.assertEqual(tuple(out_e.shape), (3, *e_shape))
                    self.assertTrue(out_e.requires_grad)
                    out_ef = zero_solver.sample(
                        x_e, step_size=None, method="dopri5", time_grid=tg3
                    )
                    self.assertEqual(tuple(out_ef.shape), e_shape)
                    self.assertFalse(out_ef.requires_grad)
                    sol_l, ll_l = zero_solver.compute_likelihood(
                        x_e,
                        lambda z: torch.full(
                            (z.shape[0],), -1.25, device=z.device, dtype=torch.float64
                        ),
                        step_size=None,
                        method="dopri5",
                        time_grid=torch.tensor([1.0, 0.0], device=dev),
                        exact_divergence=True,
                        allow_unused_x=True,
                    )
                    self.assertEqual(tuple(sol_l.shape), e_shape)
                    self.assertEqual(tuple(ll_l.shape), (e_shape[0],))
                    self.assertEqual(ll_l.dtype, torch.float64)
                    # Invalid method still fails loudly even on empty states
                    with self.assertRaises(ValueError):
                        zero_solver.sample(x_e, step_size=None, method="nonexistent")

            # 2. Pairwise/elementwise partial-zero tolerances & wrong tuple lengths raise ValueError
            x_tol = torch.ones((2, 2), device=dev)
            with self.subTest(device=dev, case="tolerance_partial_zero_and_tuple_len"):
                for bad_a, bad_r in (
                    (
                        torch.tensor([0.0, 1e-5], device=dev),
                        torch.tensor([0.0, 1e-5], device=dev),
                    ),
                    (
                        np.array([0.0, 1e-5], dtype=np.float32),
                        np.array([0.0, 1e-5], dtype=np.float32),
                    ),
                    (torch.tensor([0.0, 1e-5], device=dev), 0.0),
                    (0.0, torch.tensor([0.0, 1e-5], device=dev)),
                    (
                        torch.tensor([1e-5, 1e-5], device=dev),
                        torch.tensor([1e-5, 1e-5, 1e-5], device=dev),
                    ),
                    ((0.0, 1e-5), (0.0, 1e-5)),
                    ((torch.tensor([1e-5, 1e-5]), torch.tensor([1e-5, 1e-5])), 1e-5),
                ):
                    with self.assertRaises(ValueError):
                        zero_solver.sample(
                            x_tol,
                            step_size=None,
                            method="dopri5",
                            atol=bad_a,
                            rtol=bad_r,
                        )
                # Disjoint zero coordinates (atol=[0, 1e-5], rtol=[1e-5, 0]) are valid!
                ok_disjoint = zero_solver.sample(
                    x_tol,
                    step_size=None,
                    method="dopri5",
                    atol=torch.tensor([0.0, 1e-5], device=dev),
                    rtol=torch.tensor([1e-5, 0.0], device=dev),
                )
                torch.testing.assert_close(ok_disjoint, x_tol)
                # Coordinate scalar tuple & length-1 unwrapped tensor/scalar tuples work on plain sample
                ok_coord_t = ODESolver(lambda x, t: x).sample(
                    torch.ones((3, 2), device=dev),
                    step_size=None,
                    method="dopri5",
                    atol=(1e-5, 2e-5),
                )
                ok_coord_ref = ODESolver(lambda x, t: x).sample(
                    torch.ones((3, 2), device=dev),
                    step_size=None,
                    method="dopri5",
                    atol=torch.tensor([1e-5, 2e-5], device=dev),
                )
                torch.testing.assert_close(
                    ok_coord_t, ok_coord_ref, rtol=1e-5, atol=1e-5
                )
                ok_1t = ODESolver(lambda x, t: 0.5 * x).sample(
                    torch.ones((2, 3), device=dev),
                    step_size=None,
                    method="dopri5",
                    atol=(torch.tensor([1e-5, 1e-5, 1e-5], device=dev),),
                )
                self.assertEqual(tuple(ok_1t.shape), (2, 3))
                for st_atol in (
                    (torch.tensor(1e-5, device=dev), torch.tensor(2e-5, device=dev)),
                    (
                        torch.tensor([1e-5], device=dev),
                        torch.tensor([2e-5], device=dev),
                    ),
                ):
                    ok_st = ODESolver(lambda x, t: x).sample(
                        torch.ones((3, 2), device=dev),
                        step_size=None,
                        method="dopri5",
                        atol=st_atol,
                    )
                    torch.testing.assert_close(
                        ok_st, ok_coord_ref, rtol=1e-5, atol=1e-5
                    )
                # Zero initial adaptive error scale (atol=0 where x0=0, or augmented log_det atol=0) raises ValueError
                with self.assertRaises(ValueError):
                    ODESolver(lambda x, t: x).sample(
                        torch.tensor([[0.0, 1.0]], device=dev),
                        step_size=None,
                        method="dopri5",
                        atol=(0.0, 1e-5),
                        rtol=(1e-5, 0.0),
                    )
                with self.assertRaises(ValueError):
                    ODESolver(lambda x, t: x).compute_likelihood(
                        torch.ones((3, 2), device=dev),
                        lambda z: z.sum(dim=-1),
                        step_size=None,
                        method="dopri5",
                        atol=(1e-5, 0.0),
                        rtol=(1e-5, 1e-5),
                        exact_divergence=True,
                    )
                if dev == "cuda":
                    with torch.device("cuda"):
                        x_cd = torch.ones((3, 2))
                        for cd_atol in (
                            (1e-5, 2e-5),
                            torch.full((2,), 1e-5),
                            (1e-5, x_cd.new_tensor(2e-5)),
                        ):
                            out_cd = ODESolver(lambda x, t: x).sample(
                                x_cd, step_size=None, method="dopri5", atol=cd_atol
                            )
                            self.assertEqual(out_cd.device.type, "cuda")
                # Likelihood (2 state tensors) rejects length-1 or length-3 tuples and slot-0 both-zero
                for bad_la, bad_lr in (
                    ((0.0, 1e-5), (0.0, 1e-5)),
                    ((1e-5,), 1e-5),
                    ((1e-5, 1e-5, 1e-5), 1e-5),
                ):
                    with self.assertRaises(ValueError):
                        zero_solver.compute_likelihood(
                            x_tol,
                            lambda z: torch.zeros(z.shape[0], device=z.device),
                            step_size=None,
                            method="dopri5",
                            atol=bad_la,
                            rtol=bad_lr,
                            allow_unused_x=True,
                        )

            # 3. Half-precision time_grid promotes to float32 before odeint (no bf16 midpoint rounding to 1.0)
            with self.subTest(device=dev, case="half_time_grid_promoted_for_odeint"):
                seen_stage_t: list[tuple[torch.dtype, float]] = []

                def _record_t(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    seen_stage_t.append((t.dtype, float(t.item())))
                    return torch.ones_like(x) * (2.0 * t)

                tg_bf = torch.tensor(
                    [0.0, 0.99609375, 1.0], device=dev, dtype=torch.bfloat16
                )
                y_bf = ODESolver(_record_t).sample(
                    torch.zeros((1, 2), device=dev, dtype=torch.float32),
                    step_size=None,
                    method="midpoint",
                    time_grid=tg_bf,
                )
                self.assertTrue(all(dt == torch.float32 for dt, _ in seen_stage_t))
                self.assertTrue(any(0.997 < tv < 0.999 for _, tv in seen_stage_t))
                torch.testing.assert_close(
                    y_bf, torch.ones((1, 2), device=dev), rtol=1e-4, atol=1e-4
                )

            # 4. B = 1 0-D float64 log_p0 reshapes to (1,) and preserves float64 promotion
            with self.subTest(device=dev, case="b1_scalar_fp64_log_p0_promotion"):
                _, ll_b1 = zero_solver.compute_likelihood(
                    torch.ones((1, 2), device=dev, dtype=torch.float32),
                    lambda z: torch.tensor(-1.5, device=z.device, dtype=torch.float64),
                    step_size=0.5,
                    exact_divergence=True,
                    allow_unused_x=True,
                )
                self.assertEqual(tuple(ll_b1.shape), (1,))
                self.assertEqual(ll_b1.dtype, torch.float64)
                torch.testing.assert_close(ll_b1.item(), -1.5, rtol=0.0, atol=1e-12)

            # 5. Half-weight nn.Module returning fp32 does not crash on step 2
            for h_dt in (torch.bfloat16, torch.float16):
                if dev == "cpu" and h_dt == torch.float16:
                    continue
                with self.subTest(device=dev, case="half_weight_fp32_out", dtype=h_dt):
                    mod_hf = _HalfWeightFloatOut(h_dt, dev)
                    x_hf = torch.ones((2, 4), device=dev, dtype=h_dt)
                    y_hf = ODESolver(mod_hf).sample(
                        x_hf, step_size=0.25, method="euler", widen_model_input=False
                    )
                    self.assertEqual(y_hf.dtype, h_dt)
                    # Exact 4-step Euler for dx/dt = 0.5*x: (1 + 0.125)^4 = 1.601806640625
                    torch.testing.assert_close(
                        y_hf.float(),
                        torch.full((2, 4), 1.125**4, device=dev),
                        rtol=2e-2,
                        atol=2e-2,
                    )

            # 6. Unrelated half metadata buffer & unhashable @dataclass nn.Module keep fp32 widening
            class _BufModule(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.register_buffer(
                        "stats", torch.ones(1, device=dev, dtype=torch.float16)
                    )

                def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    return 2.0**-11 + 8.0 * (x.float() - 1.0)

            @dataclass
            class _DataclassModule(_BufModule):
                scale: float = 1.0

                def __post_init__(self) -> None:
                    super().__init__()

            for mod_w in (_BufModule(), _DataclassModule()):
                y_mw = ODESolver(mod_w).sample(
                    torch.ones((2, 1), device=dev, dtype=torch.float16),
                    step_size=0.25,
                    method="euler",
                )
                torch.testing.assert_close(
                    y_mw.float(),
                    torch.full((2, 1), 1.0048828125, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )

            # 7. BF16 scalar-parameter model that upcasts via .float() keeps fp32 state/time precision,
            #    empty-batch keeps time_grid gradient live, and likelihood/tuple shapes match torchdiffeq.
            class _Bf16ScalarParamField(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.scale = torch.nn.Parameter(
                        torch.tensor(1.0, device=dev, dtype=torch.bfloat16)
                    )

                def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    return 0.0 * x.float() + self.scale.float() / (1.0 - t.float())

            f_sp = _Bf16ScalarParamField()
            y_sp = ODESolver(f_sp).sample(
                torch.zeros((1, 1), device=dev, dtype=torch.bfloat16),
                step_size=None,
                method="euler",
                time_grid=torch.tensor(
                    [0.0, 1.0 - 2.0**-10, 1.0], device=dev, dtype=torch.float32
                ),
                enable_grad=True,
            )
            torch.testing.assert_close(y_sp.float().item(), 2.0, rtol=1e-2, atol=1e-2)
            (g_sp,) = torch.autograd.grad(y_sp.float().sum(), (f_sp.scale,))
            self.assertTrue(torch.isfinite(g_sp).all())

            tg_eg = torch.tensor([0.0, 1.0], device=dev, requires_grad=True)
            out_eg = zero_solver.sample(
                torch.empty((0, 4), device=dev),
                step_size=0.5,
                method="euler",
                time_grid=tg_eg,
                enable_grad=True,
            )
            (g_tg_e,) = torch.autograd.grad(out_eg.sum(), (tg_eg,), allow_unused=True)
            self.assertIsNotNone(g_tg_e)

            # compute_likelihood per-state rtol tensor paired with tuple atol
            _, ll_pt = ODESolver(lambda x, t: x).compute_likelihood(
                torch.ones((2, 3), device=dev, dtype=torch.float64),
                lambda z: torch.zeros(z.shape[0], device=z.device, dtype=torch.float64),
                step_size=None,
                method="dopri5",
                atol=(0.0, 1e-5),
                rtol=torch.tensor([1e-5, 0.0], device=dev, dtype=torch.float64),
                exact_divergence=True,
            )
            self.assertTrue(torch.isfinite(ll_pt).all())

            # Plain sample normalizes tuple of 1-element ndarrays to 1-D (2,) consistently with tensors/floats
            w_u = torch.tensor(
                [[0.0, 0.0], [4.0, 0.0]], device=dev, dtype=torch.float64
            )
            out_2 = ODESolver(lambda x, t: x * w_u).sample(
                torch.ones((2, 2), device=dev, dtype=torch.float64),
                step_size=None,
                method="dopri5",
                atol=(np.array([1e-5]), np.array([1.0])),
                rtol=0.0,
            )
            torch.testing.assert_close(
                out_2[1, 0].item(), math.exp(4.0), rtol=1e-3, atol=1e-3
            )

            # Stateful half-Conv1d never replays a step, and flattened (6,) zero scale raises ValueError
            class _CountingHalfLinear(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.calls = 0
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(0)
                        else:
                            torch.cuda.manual_seed(0)
                        self.lin = torch.nn.Linear(
                            2, 2, bias=False, device=dev, dtype=torch.bfloat16
                        )
                    with torch.no_grad():
                        self.lin.weight.zero_()

                def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    self.calls += 1
                    return self.lin(x).float() + float(self.calls)

            mod_cc = _CountingHalfLinear()
            y_cc = ODESolver(mod_cc).sample(
                torch.zeros((2, 2), device=dev, dtype=torch.bfloat16),
                step_size=0.5,
                method="euler",
                widen_model_input=False,
            )
            self.assertEqual(mod_cc.calls, 2)
            torch.testing.assert_close(
                y_cc.float(),
                torch.full((2, 2), 1.5, device=dev),
                rtol=1e-2,
                atol=1e-2,
            )
            with self.assertRaises(ValueError):
                ODESolver(lambda x, t: x).compute_likelihood(
                    torch.tensor(
                        [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                        device=dev,
                        dtype=torch.float64,
                    ),
                    lambda z: torch.zeros(
                        z.shape[0], device=z.device, dtype=torch.float64
                    ),
                    step_size=None,
                    method="dopri5",
                    atol=(
                        torch.tensor(
                            [0.0, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5],
                            device=dev,
                            dtype=torch.float64,
                        ),
                        1e-5,
                    ),
                    rtol=1e-5,
                    exact_divergence=True,
                )
            # Valid flat augmented mask where atol=0 aligns only with nonzero x0=[1.] must succeed
            x_fl = torch.tensor([[0.0], [1.0]], device=dev, dtype=torch.float64)
            a_fl = torch.tensor([1e-5, 0.0], device=dev, dtype=torch.float64)
            r_fl = torch.full_like(a_fl, 1e-5)
            t1e5 = torch.tensor(1e-5, device=dev, dtype=torch.float64)
            sol_fl, ll_fl = ODESolver(lambda x, t: 0.1 * x).compute_likelihood(
                x_1=x_fl,
                log_p0=lambda z: -z.square().flatten(1).sum(1),
                step_size=None,
                method="dopri5",
                atol=(a_fl, t1e5),
                rtol=(r_fl, t1e5),
                exact_divergence=True,
            )
            self.assertTrue(
                torch.isfinite(sol_fl).all() and torch.isfinite(ll_fl).all()
            )
            with self.assertRaises(ValueError):
                ODESolver(lambda x, t: 0.1 * x).compute_likelihood(
                    x_1=x_fl,
                    log_p0=lambda z: -z.square().flatten(1).sum(1),
                    step_size=None,
                    method="dopri5",
                    atol=(a_fl.flip(0), t1e5),
                    rtol=(r_fl, t1e5),
                    exact_divergence=True,
                )

            # Default widen_model_input=True preserves main's fp32 state/time precision even when
            # the module holds a BF16 Linear used only on conditioning (no heuristic suppression)
            class _CondLinearField(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(0)
                        else:
                            torch.cuda.manual_seed(0)
                        self.proj = torch.nn.Linear(
                            1, 1, bias=False, device=dev, dtype=torch.bfloat16
                        )
                    with torch.no_grad():
                        self.proj.weight.fill_(1.0)

                def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    c = self.proj(torch.ones_like(x, dtype=torch.bfloat16)).float()
                    return c / (1.0 - x.float())

            y_cl = ODESolver(_CondLinearField()).sample(
                torch.zeros((2, 1), device=dev, dtype=torch.bfloat16),
                step_size=None,
                method="euler",
                time_grid=torch.tensor(
                    [0.0, 1.0 - 2.0**-10, 1.0], device=dev, dtype=torch.float32
                ),
                preserve_time_dtype=True,
            )
            torch.testing.assert_close(
                y_cl.float(), torch.full((2, 1), 2.0, device=dev), rtol=2e-2, atol=2e-2
            )
            with self.assertRaises(TypeError):
                zero_solver.sample(  # type: ignore[call-overload]
                    torch.ones((1, 2), device=dev),
                    step_size=0.5,
                    widen_model_input=1,
                )
            # Empty likelihood still rejects wrong-length iterable tolerances (r5058307619)
            for bad_el_tol in (
                torch.tensor([1e-5], device=dev),
                np.array([1e-5, 1e-5, 1e-5], dtype=np.float32),
            ):
                with self.assertRaises(ValueError):
                    zero_solver.compute_likelihood(
                        torch.empty((0, 4), device=dev),
                        lambda z: torch.zeros(z.shape[0], device=z.device),
                        step_size=None,
                        method="dopri5",
                        atol=bad_el_tol,
                        exact_divergence=True,
                    )

    def test_v2_unified_preserve_time_dtype_and_fixed_step_tolerances(self) -> None:
        """Verify None/False preserve_time_dtype pass x.dtype t across all ODESolver entry points and fixed-step ignores unused tolerances."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.bfloat16, torch.float16):
                if dev == "cpu" and dt == torch.float16:
                    continue
                with self.subTest(
                    device=dev, dtype=dt, case="default_none_matches_state_dtype"
                ):
                    seen_plain: list[torch.dtype] = []
                    seen_fwd_ll: list[torch.dtype] = []
                    seen_bwd_ll: list[torch.dtype] = []

                    def _mk(log: list[torch.dtype]):
                        def _fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                            log.append(t.dtype)
                            # Fails if t.dtype != x.dtype under strict cat/dtype check
                            self.assertEqual(t.dtype, x.dtype)
                            return 0.5 * x

                        return _fn

                    x_h = torch.ones((2, 2), device=dev, dtype=dt)
                    tg_f = torch.tensor(
                        [0.0, 0.5, 1.0], device=dev, dtype=torch.float32
                    )
                    tg_b = torch.tensor(
                        [1.0, 0.5, 0.0], device=dev, dtype=torch.float32
                    )
                    lp0 = lambda z: -0.5 * z.float().square().sum(dim=-1)

                    ODESolver(_mk(seen_plain)).sample(
                        x_h, step_size=None, method="euler", time_grid=tg_f
                    )
                    ODESolver(_mk(seen_fwd_ll)).sample(
                        x_h,
                        step_size=None,
                        method="euler",
                        time_grid=tg_f,
                        log_p0=lp0,
                        exact_divergence=True,
                    )
                    ODESolver(_mk(seen_bwd_ll)).compute_likelihood(
                        x_h,
                        log_p0=lp0,
                        step_size=None,
                        method="euler",
                        time_grid=tg_b,
                        exact_divergence=True,
                    )
                    self.assertTrue(all(d == dt for d in seen_plain))
                    self.assertTrue(all(d == dt for d in seen_fwd_ll))
                    self.assertTrue(all(d == dt for d in seen_bwd_ll))

                    # preserve_time_dtype=True keeps fp32 integration t across all 3 paths
                    for path_kind in ("plain", "fwd_ll", "bwd_ll"):
                        seen_true: list[torch.dtype] = []

                        def _rec_true(
                            x: torch.Tensor,
                            t: torch.Tensor,
                            _log: list[torch.dtype] = seen_true,
                        ) -> torch.Tensor:
                            _log.append(t.dtype)
                            return 0.5 * x

                        s_t = ODESolver(_rec_true)
                        if path_kind == "plain":
                            s_t.sample(
                                x_h,
                                step_size=None,
                                method="euler",
                                time_grid=tg_f,
                                preserve_time_dtype=True,
                            )
                        elif path_kind == "fwd_ll":
                            s_t.sample(
                                x_h,
                                step_size=None,
                                method="euler",
                                time_grid=tg_f,
                                log_p0=lp0,
                                exact_divergence=True,
                                preserve_time_dtype=True,
                            )
                        else:
                            s_t.compute_likelihood(
                                x_h,
                                log_p0=lp0,
                                step_size=None,
                                method="euler",
                                time_grid=tg_b,
                                exact_divergence=True,
                                preserve_time_dtype=True,
                            )
                        self.assertTrue(all(d == torch.float32 for d in seen_true))

            with self.subTest(device=dev, case="fixed_step_ignores_unused_tolerances"):
                x_e = torch.ones((2, 2), device=dev, dtype=torch.float32)
                lp0_e = lambda z: -0.5 * z.square().sum(dim=-1)
                y_eu = ODESolver(lambda x, t: x).sample(
                    x_e, step_size=0.5, method="euler", atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(
                    y_eu, torch.full_like(x_e, 2.25), rtol=1e-6, atol=1e-6
                )
                x0_eu, ll_eu = ODESolver(lambda x, t: x).compute_likelihood(
                    x_e,
                    log_p0=lp0_e,
                    step_size=0.5,
                    method="euler",
                    atol=0.0,
                    rtol=0.0,
                    exact_divergence=True,
                )
                self.assertTrue(
                    torch.isfinite(x0_eu).all() and torch.isfinite(ll_eu).all()
                )
                # Euler likelihood with unused tuple atol=(0.,) does not leak AssertionError
                x0_et, ll_et = ODESolver(lambda x, t: x).compute_likelihood(
                    x_e,
                    log_p0=lp0_e,
                    step_size=0.5,
                    method="euler",
                    atol=(0.0,),
                    rtol=0.0,
                    exact_divergence=True,
                )
                self.assertTrue(
                    torch.isfinite(x0_et).all() and torch.isfinite(ll_et).all()
                )
                # heun2 (torchdiffeq >= 0.2.5) is also tolerance-free, and method=None handles empty compute_likelihood
                from flow_matching.solver.ode_solver import _ODEINT_SOLVERS

                if _ODEINT_SOLVERS is not None and "heun2" in _ODEINT_SOLVERS:
                    y_h2 = ODESolver(lambda x, t: x).sample(
                        torch.ones((1, 1), device=dev, dtype=torch.float64),
                        step_size=0.5,
                        method="heun2",
                        atol=0.0,
                        rtol=0.0,
                    )
                    torch.testing.assert_close(
                        y_h2.item(), 2.640625, rtol=1e-12, atol=1e-12
                    )
                x0_ne, ll_ne = ODESolver(lambda x, t: x).compute_likelihood(
                    torch.empty((0, 1), device=dev, dtype=torch.float32),
                    log_p0=lambda z: z.sum(dim=-1) * 0.0,
                    step_size=None,
                    method=None,  # type: ignore[arg-type]
                    exact_divergence=True,
                )
                self.assertEqual(tuple(x0_ne.shape), (0, 1))
                self.assertEqual(tuple(ll_ne.shape), (0,))
                # Adaptive, implicit/fixed Adams, and method=None still reject invalid tolerances
                for tol_method in ("dopri5", "implicit_adams", "fixed_adams", None):
                    with self.assertRaises(ValueError):
                        ODESolver(lambda x, t: x).sample(
                            x_e,
                            step_size=(
                                0.25
                                if tol_method in ("implicit_adams", "fixed_adams")
                                else None
                            ),
                            method=tol_method,  # type: ignore[arg-type]
                            atol=0.0,
                            rtol=0.0,
                        )
                    with self.assertRaises(ValueError):
                        ODESolver(lambda x, t: x).compute_likelihood(
                            x_e,
                            log_p0=lp0_e,
                            step_size=(
                                0.25
                                if tol_method in ("implicit_adams", "fixed_adams")
                                else None
                            ),
                            method=tol_method,  # type: ignore[arg-type]
                            atol=(1e-5, 1e-5, 1e-5),
                            exact_divergence=True,
                        )


if __name__ == "__main__":
    unittest.main()
