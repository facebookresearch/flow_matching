# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from unittest.mock import patch

import flow_matching.solver.discrete_solver as discrete_mod
import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.solver.utils import get_nearest_times
from flow_matching.utils import ModelWrapper
from torch.overrides import TorchFunctionMode


class DeterministicTargetModel(ModelWrapper):
    def __init__(self, target_token: int, vocab_size: int) -> None:
        super().__init__(torch.nn.Identity())
        self.target_token = target_token
        self.vocab_size = vocab_size
        self.seen_extras: List[Dict[str, Any]] = []

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        if extras:
            self.seen_extras.append(extras)
        return torch.nn.functional.one_hot(
            torch.full_like(x, self.target_token), num_classes=self.vocab_size
        ).float()


class _MultinomialDtypeObserver(TorchFunctionMode):
    """Records input tensor dtypes passed to torch.multinomial without mocking sampling."""

    def __init__(self) -> None:
        super().__init__()
        self.dtypes: List[torch.dtype] = []

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if func is torch.multinomial:
            self.dtypes.append(args[0].dtype)
        return func(*args, **(kwargs or {}))


class TestDiscreteSolverStrict(unittest.TestCase):
    def test_get_nearest_times(self) -> None:
        disc = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        queries = torch.tensor([0.0, 0.1, 0.4, 0.63, 0.99, 0.4])
        nearest = get_nearest_times(time_grid=queries, t_discretization=disc)
        expected = torch.tensor([0.0, 0.0, 0.5, 0.75, 1.0, 0.5])
        torch.testing.assert_close(nearest, expected, rtol=0.0, atol=0.0)

    def test_intermediate_marginal_matches_analytic_mixture_path(self) -> None:
        """With deterministic x_1 = 2 and div_free = 0, intermediate X_t has exact marginal (1 - kappa_t) p_0 + kappa_t delta_2."""
        p_0 = torch.tensor([0.2, 0.3, 0.5])
        target_dist = torch.tensor([0.0, 0.0, 1.0])
        n_samples = 25000

        for name, scheduler, kappa_fn in [
            ("cond_ot", CondOTScheduler(), lambda t: t),
            ("poly_2", PolynomialConvexScheduler(n=2.0), lambda t: t**2),
        ]:
            with self.subTest(scheduler=name):
                model = DeterministicTargetModel(target_token=2, vocab_size=3)
                solver = MixtureDiscreteEulerSolver(
                    model=model,
                    path=MixtureDiscreteProbPath(scheduler=scheduler),
                    vocabulary_size=3,
                    source_distribution_p=p_0,
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(2026)
                    x_init = torch.multinomial(p_0, n_samples, replacement=True).view(
                        n_samples, 1
                    )
                    traj = solver.sample(
                        x_init=x_init,
                        step_size=0.01,
                        time_grid=torch.tensor([0.0, 0.4, 0.7, 1.0]),
                        return_intermediates=True,
                        dtype_categorical=torch.float64,
                    )

                self.assertEqual(traj.shape, (4, n_samples, 1))
                self.assertTrue((traj[-1] == 2).all())

                for idx, t_val in [(1, 0.4), (2, 0.7)]:
                    k_t = kappa_fn(t_val)
                    expected = (1.0 - k_t) * p_0 + k_t * target_dist
                    counts = (
                        torch.bincount(traj[idx].reshape(-1), minlength=3).float()
                        / n_samples
                    )
                    for tok in range(3):
                        self.assertAlmostEqual(
                            counts[tok].item(), expected[tok].item(), delta=0.02
                        )

    def test_div_free_preserves_marginal_on_smooth_vanishing_and_interior_start(
        self,
    ) -> None:
        """Adding divergence-free velocity preserves the exact marginal distribution p_t."""
        p_0 = torch.tensor([0.25, 0.35, 0.40])
        target_dist = torch.tensor([0.0, 0.0, 1.0])
        n_samples = 20000
        model = DeterministicTargetModel(target_token=2, vocab_size=3)
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=path,
            vocabulary_size=3,
            source_distribution_p=p_0,
        )

        # Case 1: smooth div_free(t) = 2 * t^2 vanishing at t=0 (step_size=0.005 keeps Euler bias < 0.002).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(77)
            x_init = torch.multinomial(p_0, n_samples, replacement=True).view(
                n_samples, 1
            )
            traj = solver.sample(
                x_init=x_init,
                step_size=0.005,
                div_free=lambda t: 2.0 * (t**2),
                time_grid=torch.tensor([0.0, 0.5, 1.0]),
                return_intermediates=True,
            )
        k_half = 0.5**2
        expected = (1.0 - k_half) * p_0 + k_half * target_dist
        counts = torch.bincount(traj[1].reshape(-1), minlength=3).float() / n_samples
        for tok in range(3):
            self.assertAlmostEqual(counts[tok].item(), expected[tok].item(), delta=0.02)

        # Case 2: constant positive div_free starting at interior t_init = 0.3
        # (step_size=0.005 keeps Euler bias ~0.0034 -> >5 sigma margin at delta=0.02).
        k_start = 0.3**2
        p_start = (1.0 - k_start) * p_0 + k_start * target_dist
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(88)
            x_start = torch.multinomial(p_start, n_samples, replacement=True).view(
                n_samples, 1
            )
            traj2 = solver.sample(
                x_init=x_start,
                step_size=0.005,
                div_free=1.0,
                time_grid=torch.tensor([0.3, 0.7, 1.0]),
                return_intermediates=True,
            )
        k_07 = 0.7**2
        expected2 = (1.0 - k_07) * p_0 + k_07 * target_dist
        counts2 = torch.bincount(traj2[1].reshape(-1), minlength=3).float() / n_samples
        for tok in range(3):
            self.assertAlmostEqual(
                counts2[tok].item(), expected2[tok].item(), delta=0.02
            )

    def test_div_free_conditional_outflow_and_dtype_categorical(self) -> None:
        """Already-correct tokens jump away ONLY when div_free > 0; torch.multinomial uses dtype_categorical."""
        p_0 = torch.tensor([0.25, 0.35, 0.40])
        solver = MixtureDiscreteEulerSolver(
            model=DeterministicTargetModel(target_token=2, vocab_size=3),
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=p_0,
        )
        n = 16384
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(643)
            start = torch.multinomial(
                torch.tensor([0.125, 0.175, 0.700]), n, replacement=True
            ).view(n, 1)
            eligible = start == 2
            # At t=0.5, h=0.25, CondOT: k_t=0.5, d_k_t=1.0 -> outflow rate from token 2 is
            # c * (1 / 0.5) * (p_0[0] + p_0[1]) = c * 2.0 * 0.6 = 1.2 * c.
            cases: List[Tuple[Union[float, Callable[[float], float]], float]] = [
                (0.0, 0.0),
                (1.0, 1.0),
                (lambda t: 2.0 * t**2, 0.5),
            ]
            for coeff, at_half in cases:
                with self.subTest(rate=at_half), _MultinomialDtypeObserver() as obs:
                    states = solver.sample(
                        x_init=start,
                        step_size=None,
                        div_free=coeff,
                        time_grid=torch.tensor([0.5, 0.75, 1.0]),
                        return_intermediates=True,
                        dtype_categorical=torch.float64,
                    )
                    outflow = (states[1][eligible] != 2).float().mean().item()
                    expected = -math.expm1(-0.25 * 1.2 * at_half)
                    self.assertAlmostEqual(outflow, expected, delta=0.025)
                    self.assertTrue(obs.dtypes)
                    self.assertEqual(set(obs.dtypes), {torch.float64})

    def test_multidimensional_state_dtype_categorical_and_model_extras(self) -> None:
        model = DeterministicTargetModel(target_token=3, vocab_size=4)
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=4,
        )
        x_init = torch.zeros((2, 3, 4), dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(91)
            result = solver.sample(
                x_init=x_init,
                step_size=0.25,
                dtype_categorical=torch.float64,
                time_grid=torch.tensor([0.0, 1.0]),
                cond_flag="active",
            )
        self.assertEqual(result.shape, (2, 3, 4))
        self.assertTrue((result == 3).all())
        self.assertGreater(len(model.seen_extras), 0)
        self.assertTrue(all(e["cond_flag"] == "active" for e in model.seen_extras))

    def test_validation_errors_and_missing_tqdm(self) -> None:
        model = DeterministicTargetModel(target_token=1, vocab_size=3)
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())

        with self.assertRaises(AssertionError):
            MixtureDiscreteEulerSolver(
                model=model,
                path=path,
                vocabulary_size=3,
                source_distribution_p=torch.tensor([0.5, 0.5]),
            )

        solver = MixtureDiscreteEulerSolver(model=model, path=path, vocabulary_size=3)

        with self.assertRaises(AssertionError):
            solver.sample(
                x_init=torch.zeros(2, 2, dtype=torch.long),
                step_size=0.1,
                div_free=0.5,
            )

        with self.assertRaises(AssertionError):
            solver.sample(
                x_init=torch.zeros(2, 2, dtype=torch.long),
                step_size=1.0,
                time_grid=torch.tensor([0.0, 1.0]),
            )

        with patch.object(discrete_mod, "TQDM_AVAILABLE", False):
            with self.assertRaises(ImportError):
                solver.sample(
                    x_init=torch.zeros(2, 2, dtype=torch.long),
                    step_size=0.25,
                    verbose=True,
                )


if __name__ == "__main__":
    unittest.main()
