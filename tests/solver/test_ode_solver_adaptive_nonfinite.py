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


class TestAdaptiveProgressGuardAndDiffTimeGrid(unittest.TestCase):
    def test_adaptive_nonfinite_velocity_raises_floating_point_error_under_python_O(
        self,
    ) -> None:
        """Under python -O, adaptive ODE methods raise FloatingPointError instead of hanging forever."""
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
        # Normal advancing float64 step passes
        guard.callback_step(
            torch.tensor(0.5, dtype=torch.float64),
            torch.ones(2),
            torch.tensor(2.0**-35, dtype=torch.float64),
        )
        # Meta tensor skips without error
        guard.callback_step(
            torch.tensor(0.5, device="meta"),
            torch.ones(2, device="meta"),
            torch.tensor(0.0, device="meta"),
        )
        # True float64 underflow raises FloatingPointError
        with self.assertRaises(FloatingPointError):
            guard.callback_step(
                torch.tensor(0.5, dtype=torch.float64),
                torch.ones(2),
                torch.tensor(0.0, dtype=torch.float64),
            )
        # Non-finite state tensor or tuple raises FloatingPointError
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

        # Positive control (fast rotation on [0.5, 0.5 + 2^-24]): >1000 float64 steps where float32 t stays 0.5!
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

        # Positive control: scipy_solver with N >= 512 (dense FD Jacobian calls same t 512+ times)
        if importlib.util.find_spec("scipy") is not None:
            out_sc = ODESolver(_FnModel(lambda x_, t_: -50.0 * x_)).sample(
                torch.ones((16, 32), dtype=torch.float32),
                None,
                method="scipy_solver",
                time_grid=torch.tensor([0.0, 1.0]),
            )
            self.assertTrue(torch.isfinite(out_sc).all())

        # Positive control: torch.compile(dopri5, backend="aot_eager") on PyTorch >= 2.6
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

    def test_differentiable_wider_time_grid_preserves_precision_on_half_states(
        self,
    ) -> None:
        """With preserve_time_dtype=None, enable_grad=True, and wider requires_grad time_grid, avoid FP16 time-grad overflow."""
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
                    widen_model_input=False,
                )
                (gu_ode,) = torch.autograd.grad(y_ode.float().sum(), (u,))
                self.assertTrue(torch.isfinite(gu_ode).all())
                torch.testing.assert_close(gu_ode.item(), 0.0, rtol=0.0, atol=1e-4)

                _, ll_fwd = ODESolver(lin_field).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    log_p0=lp0,
                    exact_divergence=True,
                )
                (gu_fwd,) = torch.autograd.grad(ll_fwd.sum(), (u,))
                self.assertTrue(torch.isfinite(gu_fwd).all())
                torch.testing.assert_close(gu_fwd.item(), 0.0, rtol=0.0, atol=1e-4)

                _, ll_rev = ODESolver(lin_field).compute_likelihood(
                    x,
                    log_p0=lp0,
                    step_size=None,
                    method="euler",
                    time_grid=g_rev,
                    enable_grad=True,
                    exact_divergence=True,
                )
                (gu_rev,) = torch.autograd.grad(ll_rev.sum(), (u,))
                self.assertTrue(torch.isfinite(gu_rev).all())
                torch.testing.assert_close(gu_rev.item(), 0.0, rtol=0.0, atol=1e-4)

                y_riem = RiemannianODESolver(Euclidean(), const_field).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    widen_model_input=False,
                )
                (gu_riem,) = torch.autograd.grad(y_riem.float().sum(), (u,))
                self.assertTrue(torch.isfinite(gu_riem).all())
                torch.testing.assert_close(gu_riem.item(), 0.0, rtol=0.0, atol=1e-4)

                rec_false = _RecordingZeroModel()
                ODESolver(rec_false).sample(
                    x,
                    None,
                    method="euler",
                    time_grid=g_fwd,
                    enable_grad=True,
                    preserve_time_dtype=False,
                )
                self.assertEqual(rec_false.seen_t[0], torch.float16)
                # 6. torch.func.jvp (forward-mode without requires_grad) preserves FP32 stage t
                u_jvp = torch.tensor(0.5 + 2.0**-13, device=dev, dtype=torch.float32)
                for solver_jvp in (
                    ODESolver(const_field),
                    RiemannianODESolver(Euclidean(), const_field),
                ):
                    jvp_res = torch.func.jvp(
                        lambda u_: solver_jvp.sample(
                            x,
                            None,
                            method="euler",
                            time_grid=torch.stack(
                                [u_.new_zeros(()), u_, u_.new_ones(())]
                            ),
                            enable_grad=True,
                            widen_model_input=False,
                        ),
                        (u_jvp,),
                        (torch.ones_like(u_jvp),),
                    )
                    tan_jvp = jvp_res[1]
                    torch.testing.assert_close(
                        tan_jvp[0, 0].float().item(), -1.0, rtol=0.0, atol=1e-2
                    )

                # 7. Differentiable step_size Tensor with default time_grid across all 3 ODE routes
                h = torch.tensor(
                    0.625, device=dev, dtype=torch.float32, requires_grad=True
                )
                lin8 = _FnModel(lambda x_, t_: x_.float() * (8192.0 * t_.float()))
                const8 = _FnModel(
                    lambda x_, t_: torch.ones_like(x_, dtype=torch.float32)
                    * (8192.0 * t_.float())
                )
                _, ll_hf = ODESolver(lin8).sample(
                    x,
                    step_size=h,
                    method="euler",
                    enable_grad=True,
                    log_p0=lp0,
                    exact_divergence=True,
                )
                (gh_f,) = torch.autograd.grad(ll_hf.double().sum(), (h,))
                torch.testing.assert_close(gh_f.item(), 65536.0, rtol=1e-3, atol=1.0)
                _, ll_hr = ODESolver(lin8).compute_likelihood(
                    x,
                    log_p0=lp0,
                    step_size=h,
                    method="euler",
                    enable_grad=True,
                    exact_divergence=True,
                )
                (gh_r,) = torch.autograd.grad(ll_hr.double().sum(), (h,))
                torch.testing.assert_close(gh_r.item(), -65536.0, rtol=1e-3, atol=1.0)
                y_hp = ODESolver(const8).sample(
                    x,
                    step_size=h,
                    method="euler",
                    enable_grad=True,
                    widen_model_input=False,
                )
                (gh_p,) = torch.autograd.grad(y_hp.double().sum(), (h,))
                torch.testing.assert_close(gh_p.item(), -65536.0, rtol=1e-3, atol=1.0)
                # 8. Pure torch.vmap over non-differentiable FP32 grids keeps half t (matching loop)
                s_vm = RiemannianODESolver(
                    Euclidean(),
                    _FnModel(
                        lambda x_, t_: x_.float()
                        + torch.relu(8192.0 * (t_.float() - 0.5))
                    ),
                )
                xs_vm = torch.zeros(
                    (2, 1, 32), device=dev, dtype=torch.float16, requires_grad=True
                )
                gs_vm = torch.tensor(
                    [[0.0, 0.5 + 2.0**-13, 1.0], [0.0, 0.5 + 2.0**-14, 1.0]],
                    device=dev,
                    dtype=torch.float32,
                )
                out_vm = torch.vmap(
                    lambda xv, gv: s_vm.sample(
                        xv,
                        None,
                        method="euler",
                        time_grid=gv,
                        enable_grad=True,
                        widen_model_input=False,
                    )
                )(xs_vm, gs_vm)
                torch.testing.assert_close(
                    out_vm[:, 0, 0].float(),
                    torch.zeros(2, device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-4,
                )
                # 9. torch.compile(fullgraph=True) on half RiemannianODESolver with enable_grad=True
                s_cmp = RiemannianODESolver(
                    Euclidean(), _FnModel(lambda x_, t_: x_ * t_)
                )
                x16_c = torch.ones(
                    (2, 2), device=dev, dtype=torch.float16, requires_grad=True
                )
                g32_c = torch.tensor([0.0, 0.5, 1.0], device=dev, dtype=torch.float32)
                try:
                    c_fn = torch.compile(
                        lambda xc, gc: s_cmp.sample(
                            xc, None, method="euler", time_grid=gc, enable_grad=True
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    out_cmp = c_fn(x16_c, g32_c)
                    self.assertEqual(out_cmp.dtype, torch.float16)

                    # 10. Compiled nested jvp(vmap) with x-only tangent (PyTorch >= 2.4 Dynamo jvp support)
                    ver_nv = tuple(
                        int(p) for p in torch.__version__.split("+")[0].split(".")[:2]
                    )
                    if ver_nv >= (2, 4):
                        s_nv = RiemannianODESolver(
                            Euclidean(), _FnModel(lambda x_, t_: torch.zeros_like(x_))
                        )
                        x_nv = torch.ones((2, 2), device=dev, dtype=torch.float16)
                        g_nv = torch.tensor(
                            [[0.0, 0.5, 1.0], [0.0, 0.25, 1.0]],
                            device=dev,
                            dtype=torch.float32,
                        )

                        def _vmap_nv(xv: torch.Tensor) -> torch.Tensor:
                            return torch.vmap(
                                lambda xi, gi: s_nv.sample(
                                    xi,
                                    None,
                                    method="euler",
                                    time_grid=gi,
                                    enable_grad=True,
                                )
                            )(xv, g_nv)

                        fn_nv = torch.compile(
                            lambda xv: torch.func.jvp(
                                _vmap_nv, (xv,), (torch.ones_like(xv),)
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        jvp_nv = fn_nv(x_nv)
                        torch.testing.assert_close(
                            jvp_nv[0].float(),
                            torch.ones((2, 2), device=dev, dtype=torch.float32),
                        )
                        torch.testing.assert_close(
                            jvp_nv[1].float(),
                            torch.ones((2, 2), device=dev, dtype=torch.float32),
                        )
                finally:
                    torch._dynamo.reset()

                # 11. x-only torch.func.jvp / torch.func.grad with detached or inline constant
                #     FP32 grid keeps half-precision t (matching plain eager f(x)).
                v_xo = _FnModel(
                    lambda x_, t_: x_.float() * torch.relu(8192.0 * (t_.float() - 0.5))
                )
                x_xo = torch.ones((1, 1), device=dev, dtype=torch.float16)
                g_xo = torch.tensor(
                    [0.0, 0.5 + 2.0**-13, 1.0], device=dev, dtype=torch.float32
                )
                for s_xo in (ODESolver(v_xo), RiemannianODESolver(Euclidean(), v_xo)):
                    for mk_grid in (
                        lambda: g_xo.detach(),
                        lambda: torch.tensor(
                            [0.0, 0.5 + 2.0**-13, 1.0],
                            device=dev,
                            dtype=torch.float32,
                        ),
                    ):

                        def _f_xo(
                            z: torch.Tensor,
                            mg: Callable[[], torch.Tensor] = mk_grid,
                            sl: object = s_xo,
                        ) -> torch.Tensor:
                            return sl.sample(  # type: ignore[attr-defined]
                                z,
                                None,
                                method="euler",
                                time_grid=mg(),
                                enable_grad=True,
                                widen_model_input=False,
                            )

                        base_xo = _f_xo(x_xo)
                        jvp_xo = torch.func.jvp(_f_xo, (x_xo,), (x_xo,))
                        grad_xo = torch.func.grad(lambda z: _f_xo(z).sum())(x_xo)
                        torch.testing.assert_close(
                            jvp_xo[0].float(), base_xo.float(), rtol=0.0, atol=1e-4
                        )
                        torch.testing.assert_close(
                            jvp_xo[1].float(), base_xo.float(), rtol=0.0, atol=1e-4
                        )
                        torch.testing.assert_close(
                            grad_xo.float(), base_xo.float(), rtol=0.0, atol=1e-4
                        )

    def test_is_differentiable_wider_time_branches(self) -> None:
        """Cover eager, functorch, forward_ad, and compiled branches of _is_differentiable_wider_time."""
        from flow_matching.solver.utils import _is_differentiable_wider_time

        t32 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
        self.assertFalse(_is_differentiable_wider_time(t32.half().requires_grad_(True)))
        self.assertFalse(_is_differentiable_wider_time(torch.tensor([0, 1])))
        self.assertFalse(_is_differentiable_wider_time(t32))
        self.assertTrue(_is_differentiable_wider_time(t32.clone().requires_grad_(True)))
        # Native forward_ad dual_level (eager)
        with torch.autograd.forward_ad.dual_level():
            td = torch.autograd.forward_ad.make_dual(t32, torch.ones_like(t32))
            self.assertTrue(_is_differentiable_wider_time(td))
            self.assertFalse(_is_differentiable_wider_time(t32))

        def _rec(g: torch.Tensor, sink: List[bool]) -> torch.Tensor:
            sink.append(_is_differentiable_wider_time(g))
            return g

        # Eager vmap over plain vs requires_grad vs forward_ad dual
        seen_vm: List[bool] = []
        torch.func.vmap(lambda g: _rec(g, seen_vm))(t32.unsqueeze(0))
        self.assertEqual(seen_vm, [False])
        seen_vg: List[bool] = []
        torch.func.vmap(lambda g: _rec(g, seen_vg))(
            t32.unsqueeze(0).clone().requires_grad_(True)
        )
        self.assertEqual(seen_vg, [True])
        seen_vj: List[bool] = []
        torch.func.jvp(
            lambda g: torch.func.vmap(lambda gi: _rec(gi, seen_vj))(g),
            (t32.unsqueeze(0),),
            (torch.ones_like(t32.unsqueeze(0)),),
        )
        self.assertEqual(seen_vj, [True])
        # Compiled branches (plain + unbatched dual_level on PyTorch >= 2.8)
        ver_u = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
        try:
            c_plain = torch.compile(
                lambda g: g + (1.0 if _is_differentiable_wider_time(g) else 0.0),
                backend="aot_eager",
                fullgraph=True,
            )
            torch.testing.assert_close(c_plain(t32), t32)
            if ver_u >= (2, 8):

                def _c_dl(g: torch.Tensor) -> torch.Tensor:
                    with torch.autograd.forward_ad.dual_level():
                        gd = torch.autograd.forward_ad.make_dual(g, torch.ones_like(g))
                        p_out = gd + (1.0 if _is_differentiable_wider_time(gd) else 0.0)
                        return torch.autograd.forward_ad.unpack_dual(p_out).primal

                torch.testing.assert_close(
                    torch.compile(_c_dl, backend="aot_eager", fullgraph=True)(t32),
                    t32 + 1.0,
                )
        finally:
            torch._dynamo.reset()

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
