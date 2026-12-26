# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import subprocess
import sys
import unittest
from typing import Callable, List

import torch

from flow_matching.solver import ODESolver, RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean


class _FnModel(ModelWrapper):
    def __init__(
        self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ) -> None:
        super().__init__(torch.nn.Identity())
        self._fn = fn

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        return self._fn(x, t)


class _RecordingZeroModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.seen_t: List[torch.dtype] = []

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        self.seen_t.append(t.dtype)
        return torch.zeros_like(x)


class TestAdaptiveProgressGuardAndSolverTimeDtypes(unittest.TestCase):
    def test_adaptive_nonfinite_velocity_raises_floating_point_error_under_python_O(
        self,
    ) -> None:
        """Under python -O, adaptive RK ODE methods raise FloatingPointError on stalls while passing valid ascending/descending controls."""
        script = (
            "import torch\n"
            "from flow_matching.solver import ODESolver\n"
            "def nan_vel(x, t, **kw):\n"
            "    return x * float('nan')\n"
            "def lp0(z):\n"
            "    return -0.5 * z.square().sum(dim=-1)\n"
            "x = torch.ones((2, 2))\n"
            "for method in ('dopri5', 'adaptive_heun', None):\n"
            "    try:\n"
            "        ODESolver(nan_vel).sample(x, None, method=method, time_grid=torch.tensor([0.0, 1.0]))\n"
            "        raise SystemExit(f'sample({method}) did not raise')\n"
            "    except FloatingPointError:\n"
            "        pass\n"
            "    try:\n"
            "        ODESolver(nan_vel).sample(x, None, method=method, time_grid=torch.tensor([0.0, 1.0]), log_p0=lp0, exact_divergence=True)\n"
            "        raise SystemExit(f'sample_ll({method}) did not raise')\n"
            "    except FloatingPointError:\n"
            "        pass\n"
            "    try:\n"
            "        ODESolver(nan_vel).compute_likelihood(x, log_p0=lp0, step_size=None, method=method, time_grid=torch.tensor([1.0, 0.0]), exact_divergence=True)\n"
            "        raise SystemExit(f'compute_likelihood({method}) did not raise')\n"
            "    except FloatingPointError:\n"
            "        pass\n"
            "# Positive controls under -O: ascending small-step rotation and descending power-of-2 ULP boundary\n"
            "x_r = torch.tensor([[1.0, 0.0]], dtype=torch.float32)\n"
            "g_r = torch.tensor([0.5, 0.5 + 2.0**-24], dtype=torch.float32)\n"
            "o_r = ODESolver(lambda x, t, **kw: torch.stack((-x[:, 1], x[:, 0]), -1) * (2.0**30)).sample(x_r, None, method='dopri5', atol=1e-6, rtol=1e-6, time_grid=g_r)\n"
            "if not torch.isfinite(o_r).all():\n"
            "    raise SystemExit(f'o_r non-finite: {o_r}')\n"
            "x_d = torch.ones((1, 1), dtype=torch.float64)\n"
            "g_d = torch.tensor([1.0, 1.0 - 2.0**-53], dtype=torch.float64)\n"
            "o_d = ODESolver(lambda x, t, **kw: torch.full_like(x, 2.0**53)).sample(x_d, None, method='dopri5', atol=1e-6, rtol=1e-6, time_grid=g_d)\n"
            "if o_d.item() != 0.0:\n"
            "    raise SystemExit(f'o_d != 0.0: {o_d}')\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-O", "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"python -O adaptive guard failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("OK", proc.stdout)

    def test_adaptive_progress_guard_callback_step_and_positive_controls(
        self,
    ) -> None:
        """Verify callback_step detects float64 underflow/non-finite states while passing valid small-step rotations, scipy_solver, and torch.compile."""
        from flow_matching.solver.ode_solver import _AdaptiveProgressGuard

        guard = _AdaptiveProgressGuard(lambda t, y: y)
        guard.callback_step(
            torch.tensor(0.5, dtype=torch.float64),
            torch.ones(2),
            torch.tensor(2.0**-35, dtype=torch.float64),
        )
        guard.callback_step(
            torch.tensor(0.5, device="meta"),
            torch.ones(2, device="meta"),
            torch.tensor(0.0, device="meta"),
        )
        with self.assertRaises(FloatingPointError):
            guard.callback_step(
                torch.tensor(0.5, dtype=torch.float64),
                torch.ones(2),
                torch.tensor(0.0, dtype=torch.float64),
            )
        with self.assertRaises(FloatingPointError):
            guard.callback_step(
                torch.tensor(0.0, dtype=torch.float64),
                torch.tensor([float("nan")]),
                torch.tensor(0.1, dtype=torch.float64),
            )
        with self.assertRaises(FloatingPointError):
            guard.callback_step(
                torch.tensor(0.0, dtype=torch.float64),
                (torch.ones(1), torch.tensor([float("inf")])),
                torch.tensor(0.1, dtype=torch.float64),
            )
        # Descending guard passes at power-of-2 boundary t=1.0, dt=2^-53
        guard_desc = _AdaptiveProgressGuard(lambda t, y: y, descending=True)
        guard_desc.callback_step(
            torch.tensor(1.0, dtype=torch.float64),
            torch.ones(1, dtype=torch.float64),
            torch.tensor(2.0**-53, dtype=torch.float64),
        )

        x_rot = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
        g_rot = torch.tensor([0.5, 0.5 + 2.0**-24], dtype=torch.float32)
        rot_fn = _FnModel(
            lambda x_, t_: torch.stack((-x_[:, 1], x_[:, 0]), dim=-1) * (2.0**30)
        )
        out_rot = ODESolver(rot_fn).sample(
            x_rot, None, method="dopri5", atol=1e-6, rtol=1e-6, time_grid=g_rot
        )
        expected_rot = torch.tensor(
            [
                [
                    torch.cos(torch.tensor(64.0)).item(),
                    torch.sin(torch.tensor(64.0)).item(),
                ]
            ]
        )
        torch.testing.assert_close(out_rot, expected_rot, rtol=1e-3, atol=1e-3)

        if importlib.util.find_spec("scipy") is not None:
            out_sc = ODESolver(_FnModel(lambda x_, t_: -50.0 * x_)).sample(
                torch.ones((16, 32), dtype=torch.float32),
                None,
                method="scipy_solver",
                time_grid=torch.tensor([0.0, 1.0]),
            )
            self.assertTrue(torch.isfinite(out_sc).all())

        ver_parts = tuple(
            int(p) for p in torch.__version__.split("+")[0].split(".")[:2]
        )
        if ver_parts >= (2, 6):
            try:
                compiled = torch.compile(
                    lambda x_: ODESolver(_FnModel(lambda a, b: -a)).sample(
                        x_, None, method="dopri5", time_grid=torch.tensor([0.0, 1.0])
                    ),
                    backend="aot_eager",
                )
                out_c = compiled(torch.ones((2, 2)))
                self.assertTrue(torch.isfinite(out_c).all())
            finally:
                torch._dynamo.reset()

    def test_preserve_time_dtype_default_and_explicit_true_for_differentiable_grids(
        self,
    ) -> None:
        """preserve_time_dtype=None unconditionally passes half t to half models (even on requires_grad grids), while explicit preserve_time_dtype=True avoids FP16 time-gradient overflow."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                u = torch.tensor(
                    0.5, device=dev, dtype=torch.float32, requires_grad=True
                )
                g_fwd = torch.stack([u.new_zeros(()), u, u.new_ones(())])
                g_rev = torch.stack([u.new_ones(()), u, u.new_zeros(())])
                x = torch.zeros((1, 32), device=dev, dtype=torch.float16)

                def lp0(z: torch.Tensor) -> torch.Tensor:
                    return -0.5 * z.square().sum(dim=1)

                # Default preserve_time_dtype=None keeps half t unconditionally (half Linear(cat([x, t])) works even with requires_grad time_grid)
                lin_dt = torch.bfloat16 if dev == "cpu" else torch.float16
                x_lin = torch.zeros((1, 32), device=dev, dtype=lin_dt)
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    lin_h = torch.nn.Linear(
                        33, 32, bias=False, device=dev, dtype=lin_dt
                    )
                with torch.no_grad():
                    lin_h.weight.fill_(0.0)
                half_cat_model = _FnModel(
                    lambda x_, t_: lin_h(
                        torch.cat([x_, t_.reshape(1, 1).expand(x_.shape[0], 1)], dim=-1)
                    )
                )
                y_hc_ode = ODESolver(half_cat_model).sample(
                    x_lin, None, method="euler", time_grid=g_fwd, enable_grad=True
                )
                self.assertEqual(y_hc_ode.dtype, lin_dt)
                y_hc_riem = RiemannianODESolver(Euclidean(), half_cat_model).sample(
                    x_lin, None, method="euler", time_grid=g_fwd, enable_grad=True
                )
                self.assertEqual(y_hc_riem.dtype, lin_dt)

                # Explicit preserve_time_dtype=True avoids FP16 time-gradient overflow on all 4 routes, jvp, and step_size
                const_field = _FnModel(
                    lambda x_, t_: torch.ones_like(x_, dtype=torch.float32)
                    * (4096.0 * t_.float())
                )
                lin_field = _FnModel(lambda x_, t_: x_.float() * (4096.0 * t_.float()))

                y_ode = ODESolver(const_field).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    preserve_time_dtype=True,
                    widen_model_input=False,
                )
                (gu_ode,) = torch.autograd.grad(y_ode.float().sum(), (u,))
                torch.testing.assert_close(gu_ode.item(), 0.0, rtol=0.0, atol=1e-4)

                _, ll_fwd = ODESolver(lin_field).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    log_p0=lp0,
                    exact_divergence=True,
                    preserve_time_dtype=True,
                )
                (gu_fwd,) = torch.autograd.grad(ll_fwd.sum(), (u,))
                torch.testing.assert_close(gu_fwd.item(), 0.0, rtol=0.0, atol=1e-4)

                _, ll_rev = ODESolver(lin_field).compute_likelihood(
                    x,
                    log_p0=lp0,
                    step_size=None,
                    method="euler",
                    time_grid=g_rev,
                    enable_grad=True,
                    exact_divergence=True,
                    preserve_time_dtype=True,
                )
                (gu_rev,) = torch.autograd.grad(ll_rev.sum(), (u,))
                torch.testing.assert_close(gu_rev.item(), 0.0, rtol=0.0, atol=1e-4)

                y_riem = RiemannianODESolver(Euclidean(), const_field).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    preserve_time_dtype=True,
                    widen_model_input=False,
                )
                (gu_riem,) = torch.autograd.grad(y_riem.float().sum(), (u,))
                torch.testing.assert_close(gu_riem.item(), 0.0, rtol=0.0, atol=1e-4)

                h = torch.tensor(
                    0.625, device=dev, dtype=torch.float32, requires_grad=True
                )
                lin8 = _FnModel(lambda x_, t_: x_.float() * (8192.0 * t_.float()))
                _, ll_hf = ODESolver(lin8).sample(
                    x,
                    step_size=h,
                    method="euler",
                    enable_grad=True,
                    log_p0=lp0,
                    exact_divergence=True,
                    preserve_time_dtype=True,
                )
                (gh_f,) = torch.autograd.grad(ll_hf.double().sum(), (h,))
                torch.testing.assert_close(gh_f.item(), 65536.0, rtol=1e-3, atol=1.0)

    def test_riemannian_float64_velocity_keeps_fp32_t_and_fp64_state_gets_fp64_t(
        self,
    ) -> None:
        """Verify widen_model_input never widens float32 t to float64 and float64 states get float64 t."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    lin = torch.nn.Linear(
                        2, 1, bias=False, device=dev, dtype=torch.float32
                    )
                with torch.no_grad():
                    lin.weight.fill_(1.0)
                seen_t: List[torch.dtype] = []

                def vel_fp64(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    seen_t.append(t.dtype)
                    return lin(torch.cat([x.float(), t.expand_as(x)], dim=-1)).double()

                x16 = torch.ones((1, 1), device=dev, dtype=torch.float16)
                g32 = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32)
                out = RiemannianODESolver(Euclidean(), _FnModel(vel_fp64)).sample(
                    x16, None, method="euler", time_grid=g32
                )
                self.assertEqual(seen_t, [torch.float16, torch.float32])
                torch.testing.assert_close(out.float().item(), 2.5, rtol=0.0, atol=1e-3)
                # fp16 x_init + fp64 time_grid + fp32 velocity keeps widened t_m in float32 (both solvers)
                seen_t64: List[torch.dtype] = []

                def vel_fp32_on_g64(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    seen_t64.append(t.dtype)
                    return lin(torch.cat([x.float(), t.expand_as(x)], dim=-1))

                g64 = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float64)
                out64 = RiemannianODESolver(
                    Euclidean(), _FnModel(vel_fp32_on_g64)
                ).sample(x16, None, method="euler", time_grid=g64)
                self.assertEqual(seen_t64, [torch.float16, torch.float32])
                torch.testing.assert_close(
                    out64.float().item(), 2.5, rtol=0.0, atol=1e-3
                )
                seen_t64.clear()
                out64_ode = ODESolver(_FnModel(vel_fp32_on_g64)).sample(
                    x16, None, method="euler", time_grid=g64
                )
                self.assertEqual(seen_t64, [torch.float16, torch.float32])
                torch.testing.assert_close(
                    out64_ode.float().item(), 2.5, rtol=0.0, atol=1e-3
                )
                # fp32 x_init + fp64 time_grid + fp32 layer passes under preserve_time_dtype=None (matches state_dtype)
                out32_g64 = RiemannianODESolver(
                    Euclidean(),
                    _FnModel(
                        lambda x_, t_: lin(torch.cat([x_, t_.expand_as(x_)], dim=-1))
                    ),
                ).sample(
                    torch.ones((1, 1), device=dev, dtype=torch.float32),
                    None,
                    method="euler",
                    time_grid=g64,
                )
                torch.testing.assert_close(
                    out32_g64.float().item(), 2.5, rtol=0.0, atol=1e-3
                )

                rec_f64 = _RecordingZeroModel()
                RiemannianODESolver(Euclidean(), rec_f64).sample(
                    torch.ones((2, 2), device=dev, dtype=torch.float64),
                    None,
                    method="euler",
                    time_grid=g32,
                )
                self.assertTrue(all(dt == torch.float64 for dt in rec_f64.seen_t))

                rec_f32 = _RecordingZeroModel()
                RiemannianODESolver(Euclidean(), rec_f32).sample(
                    torch.ones((2, 2), device=dev, dtype=torch.float32),
                    None,
                    method="euler",
                    time_grid=g32.double(),
                    preserve_time_dtype=False,
                )
                self.assertTrue(all(dt == torch.float32 for dt in rec_f32.seen_t))


if __name__ == "__main__":
    unittest.main()
