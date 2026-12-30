# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import math
import unittest
from typing import Callable, List, Tuple, Union

import numpy as np
import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
)
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper
from torch import Tensor


class _ConstantPosterior(ModelWrapper):
    def __init__(self, probs: Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.register_buffer("probs", probs)
        self.call_count = 0

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        self.call_count += 1
        probs: Tensor = self.probs  # type: ignore[assignment]
        return probs.to(device=x.device).expand(*x.shape, probs.shape[-1])


class _SyncArmingPosterior(ModelWrapper):
    """Arms torch.cuda.set_sync_debug_mode('error') on the first model forward."""

    def __init__(self, probs: Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.register_buffer("probs", probs)
        self.armed = False

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        if not self.armed and x.is_cuda:
            torch.cuda.set_sync_debug_mode("error")
            self.armed = True
        probs: Tensor = self.probs  # type: ignore[assignment]
        return probs.to(device=x.device).expand(*x.shape, probs.shape[-1])


class _CustomQuadraticConvex(ConvexScheduler):
    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t * t,
            sigma_t=1.0 - t * t,
            d_alpha_t=2.0 * t,
            d_sigma_t=-2.0 * t,
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return torch.sqrt(kappa)


class TestDiscreteDenoiseFinalStep(unittest.TestCase):
    def test_signature_default_and_upfront_validation(self) -> None:
        """denoise_final_step defaults to True and validates types and final-step div_free with 0 model calls."""
        sig = inspect.signature(MixtureDiscreteEulerSolver.sample)
        self.assertIn("denoise_final_step", sig.parameters)
        self.assertIs(sig.parameters["denoise_final_step"].default, True)

        probs = torch.tensor([0.1, 0.9], dtype=torch.float32)
        model = _ConstantPosterior(probs)
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=2,
        )
        x_init = torch.zeros((2, 3), dtype=torch.long)
        for bad in (0, 1, None, "true", torch.tensor(True), np.bool_(True)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    solver.sample(
                        x_init=x_init,
                        step_size=0.5,
                        denoise_final_step=bad,  # type: ignore[arg-type]
                    )
        self.assertEqual(model.call_count, 0)

        with self.assertRaises(AssertionError):
            solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=lambda t: 1.0 if float(t.item()) >= 0.4 else 0.0,
                time_grid=torch.tensor([0.0, 0.5, 0.8]),
                denoise_final_step=False,
            )
        self.assertEqual(model.call_count, 0)

        with self.assertRaises(ValueError):
            solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=lambda t: float("nan") if float(t.item()) >= 0.4 else 0.0,
                time_grid=torch.tensor([0.0, 0.5, 0.8]),
                denoise_final_step=False,
            )
        self.assertEqual(model.call_count, 0)

    def test_prefix_parity_intermediates_step_size_and_empty_batches(self) -> None:
        """denoise_final_step=False matches prefix states, return_intermediates, float step_size, and empty batches."""
        probs = torch.tensor([0.1, 0.3, 0.6], dtype=torch.float32)
        p0 = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        schedulers = [
            ("condot", CondOTScheduler()),
            ("poly2", PolynomialConvexScheduler(2.0)),
            ("poly05", PolynomialConvexScheduler(0.5)),
            ("poly200", PolynomialConvexScheduler(200.0)),
            ("custom_quad", _CustomQuadraticConvex()),
        ]
        grids = [
            (
                "single_step_prefix",
                torch.tensor([0.0, 0.5]),
                torch.tensor([0.0, 0.5, 1.0]),
            ),
            (
                "multi_step_prefix",
                torch.tensor([0.0, 0.25, 0.5]),
                torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
            ),
            (
                "interior_prefix",
                torch.tensor([0.2, 0.6]),
                torch.tensor([0.2, 0.6, 1.0]),
            ),
        ]
        div_frees: List[Tuple[str, Union[float, Callable[[Tensor], float]]]] = [
            ("zero", 0.0),
            ("const_pos", 1.5),
            ("callable_pos", lambda t: 0.5 + float(t.item())),
        ]

        for dev in devices:
            fork_devs = [torch.cuda.current_device()] if dev == "cuda" else []
            for sched_name, sched in schedulers:
                solver = MixtureDiscreteEulerSolver(
                    model=_ConstantPosterior(probs),
                    path=MixtureDiscreteProbPath(sched),
                    vocabulary_size=3,
                    source_distribution_p=p0,
                ).to(dev)
                x_init = torch.zeros((8, 16), dtype=torch.long, device=dev)
                for grid_name, short_grid, full_grid in grids:
                    for df_name, df in div_frees:
                        with self.subTest(
                            device=dev, sched=sched_name, grid=grid_name, df=df_name
                        ):
                            with torch.random.fork_rng(devices=fork_devs):
                                if dev == "cuda":
                                    torch.cuda.manual_seed(1234)
                                else:
                                    torch.default_generator.manual_seed(1234)
                                short_out = solver.sample(
                                    x_init=x_init,
                                    step_size=None,
                                    div_free=df,
                                    time_grid=short_grid,
                                    denoise_final_step=False,
                                )
                            with torch.random.fork_rng(devices=fork_devs):
                                if dev == "cuda":
                                    torch.cuda.manual_seed(1234)
                                else:
                                    torch.default_generator.manual_seed(1234)
                                full_traj = solver.sample(
                                    x_init=x_init,
                                    step_size=None,
                                    div_free=df,
                                    time_grid=full_grid,
                                    return_intermediates=True,
                                    denoise_final_step=True,
                                )
                            prefix_idx = len(short_grid) - 1
                            self.assertTrue(
                                torch.equal(short_out, full_traj[prefix_idx])
                            )

                with self.subTest(
                    device=dev, sched=sched_name, mode="intermediates_and_step_size"
                ):
                    dup_grid = torch.tensor([0.0, 0.25, 0.5, 0.5])
                    with torch.random.fork_rng(devices=fork_devs):
                        if dev == "cuda":
                            torch.cuda.manual_seed(5678)
                        else:
                            torch.default_generator.manual_seed(5678)
                        traj = solver.sample(
                            x_init=x_init,
                            step_size=0.25,
                            div_free=1.0,
                            time_grid=dup_grid,
                            return_intermediates=True,
                            denoise_final_step=False,
                        )
                    with torch.random.fork_rng(devices=fork_devs):
                        if dev == "cuda":
                            torch.cuda.manual_seed(5678)
                        else:
                            torch.default_generator.manual_seed(5678)
                        final_only = solver.sample(
                            x_init=x_init,
                            step_size=None,
                            div_free=1.0,
                            time_grid=torch.tensor([0.0, 0.25, 0.5]),
                            return_intermediates=False,
                            denoise_final_step=False,
                        )
                    self.assertEqual(traj.shape, (4, *x_init.shape))
                    self.assertTrue(torch.equal(traj[-1], final_only))
                    self.assertTrue(torch.equal(traj[-2], final_only))

                for empty_shape in ((0, 3), (2, 0)):
                    with self.subTest(
                        device=dev, sched=sched_name, empty_shape=empty_shape
                    ):
                        x_empty = torch.zeros(empty_shape, dtype=torch.long, device=dev)
                        out_e = solver.sample(
                            x_init=x_empty,
                            step_size=None,
                            div_free=1.0,
                            time_grid=torch.tensor([0.0, 0.5]),
                            denoise_final_step=False,
                        )
                        self.assertEqual(out_e.shape, empty_shape)
                        self.assertEqual(out_e.device.type, dev)

    def test_analytical_oracles_endpoints_and_zero_cuda_syncs(self) -> None:
        """Closed-form CTMC Euler oracles, t=1 endpoints, Poly(0.5)/Poly(200), and real CUDA sync checks."""
        n_samples = 20000
        probs = torch.tensor([0.0, 1.0], dtype=torch.float32)
        solver = MixtureDiscreteEulerSolver(
            model=_ConstantPosterior(probs),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=2,
            source_distribution_p=torch.tensor([0.7, 0.3], dtype=torch.float64),
        )
        x_init = torch.zeros((n_samples,), dtype=torch.long)

        expected_p = -math.expm1(-0.5)
        se = math.sqrt(expected_p * (1.0 - expected_p) / n_samples)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            out_false = solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.0, 0.5]),
                denoise_final_step=False,
            )
            out_true = solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.0, 0.5]),
                denoise_final_step=True,
            )
        self.assertLess(
            abs((out_false == 1).float().mean().item() - expected_p), 6.0 * se
        )
        self.assertTrue(bool((out_true == 1).all()))

        expected_e1 = -math.expm1(-1.0)
        se_e1 = math.sqrt(expected_e1 * (1.0 - expected_e1) / n_samples)
        for grid in (torch.tensor([0.0, 1.0]), torch.tensor([0.5, 1.0])):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(55)
                out_end = solver.sample(
                    x_init=x_init,
                    step_size=None,
                    div_free=0.0,
                    time_grid=grid,
                    denoise_final_step=False,
                )
            self.assertLess(
                abs((out_end == 1).float().mean().item() - expected_e1), 6.0 * se_e1
            )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(56)
            out_01_df = solver.sample(
                x_init=x_init[:64],
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.0, 1.0]),
                denoise_final_step=False,
            )
        self.assertTrue(bool((out_01_df == 1).all()))

        out_deg = solver.sample(
            x_init=x_init[:4],
            step_size=None,
            time_grid=torch.tensor([0.5]),
            denoise_final_step=False,
        )
        self.assertTrue(torch.equal(out_deg, x_init[:4]))

        expected_ent = 0.5 * 0.3 + 0.5
        se_ent = math.sqrt(expected_ent * (1.0 - expected_ent) / n_samples)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(77)
            out_ent = solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.0, 0.5]),
                denoise_final_step=False,
            )
        self.assertLess(
            abs((out_ent == 1).float().mean().item() - expected_ent), 6.0 * se_ent
        )

        poly05_solver = MixtureDiscreteEulerSolver(
            model=_ConstantPosterior(probs),
            path=MixtureDiscreteProbPath(PolynomialConvexScheduler(0.5)),
            vocabulary_size=2,
            source_distribution_p=torch.tensor([0.7, 0.3], dtype=torch.float64),
        )
        for df_val, exp_p in ((0.0, 0.5), (1.0, 0.65)):
            se_s = math.sqrt(exp_p * (1.0 - exp_p) / n_samples)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(88)
                out_s = poly05_solver.sample(
                    x_init=x_init,
                    step_size=None,
                    div_free=df_val,
                    time_grid=torch.tensor([0.0, 0.25]),
                    denoise_final_step=False,
                )
            self.assertLess(abs((out_s == 1).float().mean().item() - exp_p), 6.0 * se_s)

        poly200_solver = MixtureDiscreteEulerSolver(
            model=_ConstantPosterior(probs),
            path=MixtureDiscreteProbPath(PolynomialConvexScheduler(200.0)),
            vocabulary_size=2,
            source_distribution_p=torch.tensor([0.2, 0.8], dtype=torch.float64),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(99)
            out_p200 = poly200_solver.sample(
                x_init=torch.zeros((n_samples,), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.0, 0.5]),
                denoise_final_step=False,
            )
            out_p200_int = poly200_solver.sample(
                x_init=torch.zeros((32,), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.5, 0.75]),
                denoise_final_step=False,
            )
        se_p200 = math.sqrt(0.8 * 0.2 / n_samples)
        self.assertLess(abs((out_p200 == 1).float().mean().item() - 0.8), 6.0 * se_p200)
        self.assertEqual(out_p200_int.shape, (32,))

        if torch.cuda.is_available():
            prev_mode = torch.cuda.get_sync_debug_mode()
            x_cuda = torch.zeros((4, 8), dtype=torch.long, device="cuda")
            cuda_scheds = [
                ("condot", CondOTScheduler()),
                ("poly2", PolynomialConvexScheduler(2.0)),
                ("poly05", PolynomialConvexScheduler(0.5)),
                ("poly200", PolynomialConvexScheduler(200.0)),
            ]
            cuda_grids = [
                torch.tensor([0.0, 0.5]),
                torch.tensor([0.5, 1.0]),
                torch.tensor([0.0, 0.25, 0.5]),
            ]
            cuda_dfs: List[Tuple[str, Union[float, Callable[[Tensor], Tensor]]]] = [
                ("zero", 0.0),
                ("const_pos", 1.0),
                ("cuda_tensor_cb", lambda t: t.new_full((), 1.0) + t.reshape(())),
            ]
            for s_name, sched in cuda_scheds:
                for g in cuda_grids:
                    for df_name, df in cuda_dfs:
                        with self.subTest(
                            cuda_sync=True, sched=s_name, grid=g.tolist(), df=df_name
                        ):
                            sync_model = _SyncArmingPosterior(
                                torch.tensor([0.2, 0.8], dtype=torch.float32)
                            )
                            cuda_solver = MixtureDiscreteEulerSolver(
                                model=sync_model,
                                path=MixtureDiscreteProbPath(sched),
                                vocabulary_size=2,
                                source_distribution_p=torch.tensor(
                                    [0.5, 0.5], dtype=torch.float64
                                ),
                            ).to("cuda")
                            try:
                                with torch.random.fork_rng(
                                    devices=[torch.cuda.current_device()]
                                ):
                                    torch.cuda.manual_seed(101)
                                    out_c = cuda_solver.sample(
                                        x_init=x_cuda,
                                        step_size=None,
                                        div_free=df,
                                        time_grid=g,
                                        denoise_final_step=False,
                                    )
                            finally:
                                torch.cuda.set_sync_debug_mode(prev_mode)
                            self.assertTrue(sync_model.armed)
                            self.assertEqual(out_c.device.type, "cuda")
                            self.assertEqual(out_c.shape, x_cuda.shape)


if __name__ == "__main__":
    unittest.main()
