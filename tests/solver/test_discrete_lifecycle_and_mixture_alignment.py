# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import io
import unittest

import numpy as np

import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
)
from flow_matching.solver import MixtureDiscreteEulerSolver, ODESolver
from flow_matching.utils import ModelWrapper
from torch import nn


class _ConstProbModel(ModelWrapper):
    def __init__(self, probs: torch.Tensor) -> None:
        super().__init__(nn.Identity())
        self.register_buffer("_probs", probs)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, **extras: object
    ) -> torch.Tensor:
        probs = self._buffers["_probs"]
        assert probs is not None
        return probs.to(device=x.device).expand(*x.shape, -1)


class _NeuralConvexScheduler(ConvexScheduler, nn.Module):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        s = self.scale.to(device=t.device, dtype=t.dtype)
        alpha = t * (s / s.detach())
        return SchedulerOutput(
            alpha_t=alpha,
            sigma_t=1.0 - alpha,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-torch.ones_like(t),
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return kappa


class _QuadSigmaScheduler(ConvexScheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        om = 1.0 - t
        sigma = om * om
        return SchedulerOutput(
            alpha_t=1.0 - sigma,
            sigma_t=sigma,
            d_alpha_t=2.0 * om,
            d_sigma_t=-2.0 * om,
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.sqrt(1.0 - kappa)


class _BF16CondOTScheduler(ConvexScheduler):
    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
        tb = t.to(dtype=torch.bfloat16)
        return SchedulerOutput(
            alpha_t=tb,
            sigma_t=1.0 - tb,
            d_alpha_t=torch.ones_like(tb),
            d_sigma_t=-torch.ones_like(tb),
        )

    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
        return kappa


class TestDiscreteLifecycleAndMixtureAlignment(unittest.TestCase):
    def test_solver_module_attribute_reassignment_to_plain_callable(self) -> None:
        """Reassigning an nn.Module attribute on any Solver to a plain callable must succeed."""

        class _Wrap(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                return -x

        ode = ODESolver(_Wrap())
        ode.velocity_model = lambda x, t, **kw: 2.0 * x  # type: ignore[assignment]
        out = ode.sample(
            torch.ones((2, 2)),
            step_size=None,
            method="euler",
            time_grid=torch.tensor([0.0, 1.0]),
        )
        torch.testing.assert_close(out, torch.full((2, 2), 3.0))
        ode.velocity_model = _Wrap()
        self.assertIn("velocity_model", ode._modules)
        with self.assertRaises(TypeError):
            ode.velocity_model = 12  # type: ignore[assignment]
        self.assertIn("velocity_model", ode._modules)

    def test_discrete_solver_registers_source_buffer_and_neural_scheduler_and_validates_inputs(
        self,
    ) -> None:
        """source_distribution_p is a registered buffer preserved across .half()/.to(), neural path.scheduler is registered, and bool/complex/overflow inputs raise cleanly."""
        p0 = torch.tensor([0.999, 1e-3, 1e-6], dtype=torch.float64)
        model = _ConstProbModel(torch.tensor([0.0, 1.0, 0.0]))
        sched = _NeuralConvexScheduler()
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(sched),
            vocabulary_size=3,
            source_distribution_p=p0,
        )
        self.assertIn("source_distribution_p", solver.state_dict())
        self.assertIn("_path_scheduler.scale", solver.state_dict())
        self.assertEqual(len(list(solver.parameters())), 1)

        # .half() / .bfloat16() must keep source_distribution_p >= float32
        solver.half()
        self.assertIsNotNone(solver.source_distribution_p)
        assert solver.source_distribution_p is not None
        self.assertEqual(solver.source_distribution_p.dtype, torch.float64)
        torch.testing.assert_close(solver.source_distribution_p, p0, rtol=0.0, atol=0.0)
        solver.bfloat16()
        assert solver.source_distribution_p is not None
        self.assertEqual(solver.source_distribution_p.dtype, torch.float64)
        torch.testing.assert_close(solver.source_distribution_p, p0, rtol=0.0, atol=0.0)
        solver.float()

        # Reassigning path to non-nn.Module scheduler deregisters _path_scheduler
        solver.path = MixtureDiscreteProbPath(CondOTScheduler())
        self.assertNotIn("_path_scheduler", solver._modules)

        # Device round-trip and torch.save/load
        if torch.cuda.is_available():
            solver_gpu = MixtureDiscreteEulerSolver(
                model=_ConstProbModel(torch.tensor([0.0, 1.0, 0.0])),
                path=MixtureDiscreteProbPath(_NeuralConvexScheduler()),
                vocabulary_size=3,
                source_distribution_p=p0.clone(),
            ).to("cuda")
            assert solver_gpu.source_distribution_p is not None
            self.assertEqual(solver_gpu.source_distribution_p.device.type, "cuda")
            self.assertEqual(next(solver_gpu.parameters()).device.type, "cuda")
            solver_cpu = solver_gpu.to("cpu")
            assert solver_cpu.source_distribution_p is not None
            self.assertEqual(solver_cpu.source_distribution_p.device.type, "cpu")
            buf = io.BytesIO()
            torch.save(solver_cpu.state_dict(), buf)
            buf.seek(0)
            sd = torch.load(buf, map_location="cpu", weights_only=True)
            self.assertIn("source_distribution_p", sd)
            self.assertEqual(sd["source_distribution_p"].device.type, "cpu")

        # Legacy strict load (including wrapped in nn.Sequential) succeeds without source_distribution_p / _path_scheduler keys,
        # while an incomplete new checkpoint still raises RuntimeError under strict=True!
        seq_s = nn.Sequential(
            MixtureDiscreteEulerSolver(
                model=_ConstProbModel(torch.tensor([0.0, 1.0, 0.0])),
                path=MixtureDiscreteProbPath(_NeuralConvexScheduler()),
                vocabulary_size=3,
                source_distribution_p=p0.clone(),
            )
        )
        legacy_sd = {"0.model._probs": torch.tensor([0.0, 0.0, 1.0])}
        seq_s.load_state_dict(legacy_sd, strict=True)
        incomplete_new_sd = {
            "0.model._probs": torch.tensor([0.0, 0.0, 1.0]),
            "0.source_distribution_p": p0.clone(),
        }
        with self.assertRaises(RuntimeError):
            seq_s.load_state_dict(incomplete_new_sd, strict=True)
        # Corrupt v2 checkpoint with CondOT (no neural scheduler) and missing source_distribution_p must fail strict load
        for wrap_seq in (False, True):
            s_v2 = MixtureDiscreteEulerSolver(
                model=_ConstProbModel(torch.tensor([0.0, 1.0])),
                path=MixtureDiscreteProbPath(CondOTScheduler()),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([0.5, 0.5]),
            )
            mod_v2: nn.Module = nn.Sequential(s_v2) if wrap_seq else s_v2
            sd_v2 = mod_v2.state_dict()
            key_p = "0.source_distribution_p" if wrap_seq else "source_distribution_p"
            sd_v2.pop(key_p)
            s_v2.source_distribution_p = torch.tensor([0.3, 0.7])
            with self.assertRaises(RuntimeError):
                mod_v2.load_state_dict(sd_v2, strict=True)

        # Mutating solver.path.scheduler directly syncs eval()/double()/parameters()/state_dict()
        sched_new = _NeuralConvexScheduler()
        s_dyn = MixtureDiscreteEulerSolver(
            model=_ConstProbModel(torch.tensor([0.0, 1.0, 0.0])),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=p0.clone(),
        )
        s_dyn.path.scheduler = sched_new
        s_dyn.eval().double()
        self.assertFalse(sched_new.training)
        self.assertEqual(sched_new.scale.dtype, torch.float64)
        self.assertIn("_path_scheduler.scale", s_dyn.state_dict())

        # nn.Parameter source_distribution_p stores its detached data as the buffer
        s_par = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=nn.Parameter(torch.tensor([0.5, 0.3, 0.2])),
        )
        self.assertIn("source_distribution_p", s_par._buffers)
        self.assertNotIn("source_distribution_p", s_par._parameters)
        s_par.load_state_dict(
            {
                **s_par.state_dict(),
                "source_distribution_p": torch.tensor([0.2, 0.3, 0.5]),
            },
            strict=True,
        )
        assert s_par.source_distribution_p is not None
        torch.testing.assert_close(
            s_par.source_distribution_p, torch.tensor([0.2, 0.3, 0.5])
        )
        solver.source_distribution_p = nn.Parameter(torch.tensor([0.5, 0.3, 0.2]))
        self.assertIn("source_distribution_p", solver._buffers)
        self.assertNotIn("source_distribution_p", solver._parameters)

        # Reject bool and complex source_distribution_p
        for bad_p in (
            torch.tensor([True, False, True]),
            torch.tensor([0.5 + 0.1j, 0.5, 0.0], dtype=torch.complex64),
        ):
            with self.assertRaises(TypeError):
                MixtureDiscreteEulerSolver(
                    model=model,
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                    source_distribution_p=bad_p,
                )
            with self.assertRaises(TypeError):
                solver.source_distribution_p = bad_p

        # Extreme 10**400 step_size and div_free raise ValueError (not OverflowError)
        x0 = torch.zeros((2, 2), dtype=torch.long)
        with self.assertRaises(ValueError):
            solver.sample(x0, step_size=10**400)
        with self.assertRaises(ValueError):
            solver.sample(x0, step_size=None, div_free=10**400)
        # 1-element 1-D numpy array div_free works; multi-element raises ValueError
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            out_np_df = solver.sample(x0, step_size=None, div_free=np.array([0.0]))
        self.assertEqual(tuple(out_np_df.shape), (2, 2))

        # Reassigning wrong-shape source_distribution_p raises AssertionError upfront
        for bad_shape_p in (
            torch.tensor([0.25, 0.25, 0.25, 0.25]),
            torch.tensor([0.5, 0.5]),
            torch.tensor([[0.5, 0.3, 0.2]]),
        ):
            with self.assertRaises(AssertionError):
                solver.source_distribution_p = bad_shape_p
        with self.assertRaises(ValueError):
            solver.sample(x0, step_size=None, div_free=np.array([0.2, 0.3]))

    def test_discrete_solver_div_free_inplace_mutation_and_half_scheduler_uniforms(
        self,
    ) -> None:
        """Callable div_free cannot mutate solver times, and half-precision custom schedulers do not bias div_free=0 uniforms."""
        seen_t: list[float] = []

        class _RecModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                seen_t.append(float(t[0].item()))
                out = torch.zeros((*x.shape, 2), device=x.device)
                out[..., 1] = 1.0
                return out

        solver_mut = MixtureDiscreteEulerSolver(
            model=_RecModel(),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=2,
            source_distribution_p=torch.tensor([0.5, 0.5]),
        )
        grid = torch.tensor([0.25, 0.5, 0.75, 1.0])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            solver_mut.sample(
                torch.zeros((2, 1), dtype=torch.long),
                step_size=None,
                div_free=lambda t: t.mul_(0.5),
                time_grid=grid,
            )
        self.assertEqual(seen_t, [0.25, 0.5, 0.75])

        # BF16 custom CondOT scheduler with tiny h=2^-16 should produce ~2 jumps (not ~250-500!)
        solver_bf = MixtureDiscreteEulerSolver(
            model=_ConstProbModel(torch.tensor([0.0, 1.0])),
            path=MixtureDiscreteProbPath(_BF16CondOTScheduler()),
            vocabulary_size=2,
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(73)
            traj = solver_bf.sample(
                torch.zeros((131072, 1), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.0, 2.0**-16, 1.0]),
                return_intermediates=True,
            )
        n_jumps = int((traj[1] == 1).sum().item())
        self.assertLess(n_jumps, 25, f"Expected ~2 jumps, got {n_jumps}")
        # Subnormal float64 source_distribution_p stays unbiased (50/50, not 25/75!)
        sub = 2.0**-1074
        p0_sub = torch.tensor([sub, sub, 1.0], dtype=torch.float64)
        solver_sub = MixtureDiscreteEulerSolver(
            model=_ConstProbModel(torch.tensor([0.0, 0.0, 1.0])),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=p0_sub,
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            mid_sub = solver_sub.sample(
                x_init=torch.full((10000,), 2, dtype=torch.long),
                step_size=None,
                div_free=1e300,
                time_grid=torch.tensor([1e-25, 0.5, 1.0], dtype=torch.float64),
                return_intermediates=True,
            )[1]
        p_tok0 = float((mid_sub == 0).float().mean().item())
        self.assertGreater(p_tok0, 0.45, f"Subnormal p0 left-side bias: P(0)={p_tok0}")
        self.assertLess(p_tok0, 0.55, f"Subnormal p0 left-side bias: P(0)={p_tok0}")
        # Entrance marginal with all-subnormal p0=[2^-1074, 2^-1074] is also unbiased 50/50
        solver_sub_ent = MixtureDiscreteEulerSolver(
            model=_ConstProbModel(torch.tensor([1.0, 0.0])),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=2,
            source_distribution_p=torch.tensor([sub, sub], dtype=torch.float64),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1)
            ent_sub = solver_sub_ent.sample(
                x_init=torch.zeros((10000,), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.0, 1e-6, 1.0], dtype=torch.float64),
                return_intermediates=True,
            )[1]
        p_ent0 = float((ent_sub == 0).float().mean().item())
        self.assertGreater(p_ent0, 0.45, f"Subnormal p0 entrance bias: P(0)={p_ent0}")
        self.assertLess(p_ent0, 0.55, f"Subnormal p0 entrance bias: P(0)={p_ent0}")
        # Poly(16) div_free=0 at small t draws uniforms in float64 (seed=87 jumps on parent float32, 0 jumps in float64)
        solver_p16 = MixtureDiscreteEulerSolver(
            model=_ConstProbModel(torch.tensor([0.0, 1.0])),
            path=MixtureDiscreteProbPath(PolynomialConvexScheduler(16.0)),
            vocabulary_size=2,
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(87)
            traj_p16 = solver_p16.sample(
                torch.zeros((262144,), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.125, 0.1875, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
        self.assertEqual(int((traj_p16[-2] == 1).sum().item()), 0)

        # CUDA zero-sync audit for subnormal source_distribution_p (entrance k_t==0 & interior)
        if torch.cuda.is_available():
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(0)
                for p0_case, grid_case in (
                    (
                        torch.tensor([sub, sub], dtype=torch.float64),
                        torch.tensor([0.0, 1e-6, 1.0], dtype=torch.float64),
                    ),
                    (
                        torch.tensor([sub, sub, 1.0], dtype=torch.float64),
                        torch.tensor([0.0, 1e-6, 0.5, 1.0], dtype=torch.float64),
                    ),
                ):
                    v_sz = int(p0_case.numel())
                    probs_c = torch.zeros(v_sz)
                    probs_c[-1] = 1.0
                    sol_cu = MixtureDiscreteEulerSolver(
                        model=_ConstProbModel(probs_c),
                        path=MixtureDiscreteProbPath(CondOTScheduler()),
                        vocabulary_size=v_sz,
                        source_distribution_p=p0_case,
                    ).to("cuda")
                    orig_fwd = sol_cu.model.forward

                    def _strict_fwd(
                        x: torch.Tensor, t: torch.Tensor, **kw: object
                    ) -> torch.Tensor:
                        torch.cuda.set_sync_debug_mode("error")
                        return orig_fwd(x, t, **kw)

                    sol_cu.model.forward = _strict_fwd  # type: ignore[method-assign]
                    try:
                        out_cu = sol_cu.sample(
                            torch.zeros((16,), dtype=torch.long, device="cuda"),
                            step_size=None,
                            div_free=1.0,
                            time_grid=grid_case,
                        )
                    finally:
                        torch.cuda.set_sync_debug_mode("default")
                    self.assertEqual(out_cu.device.type, "cuda")

    def test_mixture_posterior_to_velocity_alignment_half_consistency_and_custom_zero_sigma(
        self,
    ) -> None:
        """Verify MixtureDiscreteProbPath.posterior_to_velocity time alignment, FP16/BF16 consistency, CondOT half-t grad, and custom zero-sigma point mass."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Size-independent right-aligned broadcasting for higher-rank t
                p_ot = MixtureDiscreteProbPath(CondOTScheduler())
                lg4 = torch.zeros((4, 10), device=dev)
                x4 = torch.zeros((4,), device=dev, dtype=torch.long)
                t_flat = torch.tensor([0.2, 0.4, 0.6, 0.8], device=dev)
                u_flat = p_ot.posterior_to_velocity(lg4, x4, t_flat)
                self.assertTrue(
                    torch.equal(
                        u_flat, p_ot.posterior_to_velocity(lg4, x4, t_flat[:, None])
                    )
                )
                for k_t in (1, 3, 4, 5):
                    t_k = torch.linspace(0.1, 0.9, k_t, device=dev)
                    u_k3 = p_ot.posterior_to_velocity(lg4, x4, t_k[:, None, None])
                    self.assertEqual(tuple(u_k3.shape), (k_t, 4, 10))
                    for j in range(k_t):
                        torch.testing.assert_close(
                            u_k3[j],
                            p_ot.posterior_to_velocity(lg4, x4, t_k[j].expand(4)),
                        )
                with self.assertRaises(ValueError):
                    p_ot.posterior_to_velocity(
                        lg4, x4, torch.full((4, 1, 2), 0.5, device=dev)
                    )
                with self.assertRaises(RuntimeError):
                    p_ot.posterior_to_velocity(
                        lg4, x4, torch.full((4, 2, 1), 0.5, device=dev)
                    )
                # Broadcast batch_shape[0]==1: z=(1, 2, 2), x=[[0, 1]], t=(3, 2, 1) -> (3, 2, 2), u[..., 1].sum() == -3.5
                z_b1 = torch.zeros((1, 2, 2), device=dev)
                x_b1 = torch.tensor([[0, 1]], device=dev, dtype=torch.long)
                t_b1 = torch.tensor(
                    [[0.0, 0.5], [0.75, 0.875], [0.5, 0.75]], device=dev
                )
                u_b1 = p_ot.posterior_to_velocity(z_b1, x_b1, t_b1[..., None])
                self.assertEqual(tuple(u_b1.shape), (3, 2, 2))
                torch.testing.assert_close(
                    u_b1[..., 1].sum().item(), -3.5, rtol=0.0, atol=1e-5
                )
                # 4-D leading broadcast t=(K, 2, 1, 1) on (2, 4, 5) preserves (K, 2, 4, 5) while (2, 4, 1, 1) squeezes to (2, 4, 5)
                z_245 = torch.zeros((2, 4, 5), device=dev)
                x_24 = torch.zeros((2, 4), device=dev, dtype=torch.long)
                for k_lead in (1, 3):
                    u_k = p_ot.posterior_to_velocity(
                        z_245, x_24, torch.full((k_lead, 2, 1, 1), 0.5, device=dev)
                    )
                    self.assertEqual(tuple(u_k.shape), (k_lead, 2, 4, 5))
                with self.assertRaises(RuntimeError):
                    p_ot.posterior_to_velocity(
                        z_245, x_24, torch.full((2, 4, 1, 1), 0.5, device=dev)
                    )
                # When B == L == 2, explicit leading broadcast t=(K, 2, 1, 1) for K=1, 2, 3 preserves (K, 2, 2, 5) and per-batch grads
                z_225 = torch.zeros((2, 2, 5), device=dev)
                x_22 = torch.zeros((2, 2), device=dev, dtype=torch.long)
                for k_eq in (1, 2, 3):
                    t_eq = (
                        torch.tensor([0.25, 0.75], device=dev)
                        .view(1, 2, 1, 1)
                        .expand(k_eq, 2, 1, 1)
                        .clone()
                        .requires_grad_(True)
                    )
                    u_eq = p_ot.posterior_to_velocity(z_225, x_22, t_eq)
                    self.assertEqual(tuple(u_eq.shape), (k_eq, 2, 2, 5))
                    torch.testing.assert_close(
                        u_eq[0, :, 0, 1],
                        torch.tensor([0.2 / 0.75, 0.2 / 0.25], device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    (gt_eq,) = torch.autograd.grad(u_eq[0, :, 0, 1].sum(), (t_eq,))
                    torch.testing.assert_close(
                        gt_eq[0].flatten(),
                        torch.tensor([0.2 / (0.75**2), 0.2 / (0.25**2)], device=dev),
                        rtol=1e-4,
                        atol=1e-4,
                    )

                # 2. CondOT FP32 logits + FP16 t=[255/256] requires_grad -> finite 32768 and point-mass 0
                t16 = torch.tensor(
                    [255.0 / 256.0], device=dev, dtype=torch.float16, requires_grad=True
                )
                u_c = p_ot.posterior_to_velocity(
                    torch.zeros((1, 2), device=dev, dtype=torch.float32),
                    torch.tensor([0], device=dev, dtype=torch.long),
                    t16,
                )
                (gt_c,) = torch.autograd.grad(u_c[0, 1], (t16,))
                torch.testing.assert_close(
                    gt_c.float().item(), 32768.0, rtol=1e-2, atol=1.0
                )
                u_pm = p_ot.posterior_to_velocity(
                    torch.tensor(
                        [[0.0, float("-inf")]], device=dev, dtype=torch.float32
                    ),
                    torch.tensor([0], device=dev, dtype=torch.long),
                    t16,
                )
                (gt_pm,) = torch.autograd.grad(u_pm[0, 1], (t16,))
                self.assertEqual(gt_pm.item(), 0.0)

                # 3. BF16 common logit shift invariance with FP32 t -> exact 0 derivative wrt b
                b = torch.tensor(
                    0.0, device=dev, dtype=torch.bfloat16, requires_grad=True
                )
                z_bf = torch.tensor([[7.0, 0.0]], device=dev, dtype=torch.bfloat16) + b
                u_bf = p_ot.posterior_to_velocity(
                    z_bf,
                    torch.tensor([1], device=dev, dtype=torch.long),
                    torch.tensor([1.0 - 2.0**-10], device=dev, dtype=torch.float32),
                )
                (gb,) = torch.autograd.grad(u_bf[0, 0], (b,))
                torch.testing.assert_close(gb.float().item(), 0.0, rtol=0.0, atol=1e-4)

                # 4. Custom convex sigma=(1-t)^2 at t=1 with exact point mass -> 0 (not NaN)
                p_q = MixtureDiscreteProbPath(_QuadSigmaScheduler())
                u_q = p_q.posterior_to_velocity(
                    torch.tensor(
                        [[0.0, float("-inf")]], device=dev, dtype=torch.float32
                    ),
                    torch.tensor([0], device=dev, dtype=torch.long),
                    torch.tensor([1.0], device=dev, dtype=torch.float32),
                )
                self.assertTrue(torch.equal(u_q, torch.zeros_like(u_q)))

                # 5. Poly(0.5) FP16 no_grad == grad consistency (no all-zero no_grad collapse)
                p_05 = MixtureDiscreteProbPath(PolynomialConvexScheduler(0.5))
                z_big = torch.zeros((1, 4096), device=dev, dtype=torch.float16)
                z_big[0, 0] = 18.0
                t_05 = torch.tensor([1.0 - 2.0**-11], device=dev, dtype=torch.float16)
                x_05 = torch.tensor([0], device=dev, dtype=torch.long)
                with torch.no_grad():
                    u_ng = p_05.posterior_to_velocity(z_big, x_05, t_05)
                z_big_g = z_big.clone().requires_grad_(True)
                u_g = p_05.posterior_to_velocity(z_big_g, x_05, t_05)
                self.assertTrue(torch.equal(u_ng, u_g.detach()))
                self.assertLess(u_ng[0, 0].float().item(), -0.05)
                # 6. Normal FP32 Poly(0.5) at small t=[0.5, 1e-26] does not leak NaN into shared time param
                s_p = torch.tensor(
                    1.0, device=dev, dtype=torch.float32, requires_grad=True
                )
                t_sm = torch.stack([s_p * 0.5, s_p * 1e-26])
                lg_sm = torch.tensor(
                    [[1.0, 2.0, -0.5], [100.0, -100.0, -100.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                v_sm = p_05.posterior_to_velocity(
                    lg_sm, torch.tensor([1, 0], device=dev, dtype=torch.long), t_sm
                )
                (gs_sm,) = torch.autograd.grad((v_sm**2).sum(), (s_p,))
                self.assertTrue(torch.isfinite(gs_sm).all())
                # Poly(1/16) at t=2^-140 stays finite and matches between no_grad and grad
                p_116 = MixtureDiscreteProbPath(PolynomialConvexScheduler(1.0 / 16.0))
                z_116 = torch.zeros((1, 2), device=dev, dtype=torch.float32)
                x_116 = torch.tensor([0], device=dev, dtype=torch.long)
                t_116 = torch.tensor([2.0**-140], device=dev, dtype=torch.float32)
                with torch.no_grad():
                    u_116_ng = p_116.posterior_to_velocity(z_116, x_116, t_116)
                u_116_g = p_116.posterior_to_velocity(
                    z_116, x_116, t_116.clone().requires_grad_(True)
                )
                self.assertTrue(torch.isfinite(u_116_ng).all())
                self.assertTrue(torch.equal(u_116_ng, u_116_g.detach()))
                # Poly(0.5) at t=1e-26 func.jvp tangent is finite (-1.25e38, not -inf)
                jvp_out = torch.func.jvp(
                    lambda tt: p_05.posterior_to_velocity(
                        torch.zeros((1, 2), device=dev, dtype=torch.float32),
                        torch.tensor([0], device=dev, dtype=torch.long),
                        tt,
                    )[0, 1],
                    (torch.tensor([1e-26], device=dev, dtype=torch.float32),),
                    (torch.ones((1,), device=dev, dtype=torch.float32),),
                )
                self.assertTrue(torch.isfinite(jvp_out[1]).all())


if __name__ == "__main__":
    unittest.main()
