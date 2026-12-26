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
            cases: List[
                Tuple[
                    Union[float, Callable[[torch.Tensor], Union[float, torch.Tensor]]],
                    float,
                ]
            ] = [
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

        # Out-of-range token IDs and non-int64 x_init must fail loudly before sampling.
        with self.assertRaises(ValueError):
            solver.sample(
                x_init=torch.tensor([[-1, 0], [3, 5]], dtype=torch.long),
                step_size=None,
                time_grid=torch.tensor([0.0, 0.01, 1.0]),
                div_free=0.0,
            )
        with self.assertRaises(ValueError):
            solver.sample(
                x_init=torch.zeros(2, 2, dtype=torch.int32),
                step_size=0.25,
                div_free=0.0,
            )

        # Model outputs with mismatched shape (wrong vocab or leading dims) must fail loudly.
        bad_vocab_solver = MixtureDiscreteEulerSolver(
            model=DeterministicTargetModel(target_token=3, vocab_size=4),
            path=path,
            vocabulary_size=3,
        )
        with self.assertRaises(ValueError):
            bad_vocab_solver.sample(
                x_init=torch.zeros(2, 2, dtype=torch.long),
                step_size=0.25,
                div_free=0.0,
            )

        for bad_shape in ((2, 1, 3), (3, 3)):

            class _BadShapeModel(ModelWrapper):
                def __init__(self, shape: tuple[int, ...]) -> None:
                    super().__init__(torch.nn.Identity())
                    self._shape = shape

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, **extras: Any
                ) -> torch.Tensor:
                    probs = torch.zeros(self._shape, device=x.device)
                    probs[..., 0] = 1.0
                    return probs

            bad_shape_solver = MixtureDiscreteEulerSolver(
                model=_BadShapeModel(bad_shape),
                path=path,
                vocabulary_size=3,
            )
            with self.subTest(bad_shape=bad_shape), self.assertRaises(ValueError):
                bad_shape_solver.sample(
                    x_init=torch.zeros(2, 3, dtype=torch.long),
                    step_size=0.25,
                    div_free=0.0,
                )

    def test_zero_div_free_fast_path_avoids_one_hot_and_supports_piecewise_callable(
        self,
    ) -> None:
        class _OneHotCounter(TorchFunctionMode):
            def __init__(self) -> None:
                self.one_hot_calls = 0

            def __torch_function__(
                self, func: Any, types: Any, args: Any = (), kwargs: Any = None
            ) -> Any:
                if func is torch.nn.functional.one_hot:
                    self.one_hot_calls += 1
                return func(*args, **(kwargs or {}))

        class _ConstantTargetModel(ModelWrapper):
            def __init__(self, target_token: int, vocab_size: int) -> None:
                super().__init__(torch.nn.Identity())
                self.probs = torch.zeros(vocab_size, dtype=torch.float32)
                self.probs[target_token] = 1.0

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: Any
            ) -> torch.Tensor:
                return self.probs.to(device=x.device).expand(*x.shape, -1)

        source_p = torch.tensor([0.2, 0.4, 0.4])
        model = _ConstantTargetModel(target_token=2, vocab_size=3)
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=source_p,
        )
        # 1. Zero constant div_free (float 0.0, int 0) must
        # never invoke F.one_hot and must match exact -expm1 rates at both
        # k_t = 0 and k_t = 0.25 (catching a missing 1 / (1 - k_t) factor).
        for const_div_free in (0.0, 0):
            with self.subTest(div_free=const_div_free), torch.random.fork_rng(
                devices=[]
            ):
                torch.default_generator.manual_seed(511)
                x_init = torch.zeros((4096, 2), dtype=torch.long)
                with _OneHotCounter() as obs:
                    traj = solver.sample(
                        x_init=x_init,
                        step_size=None,
                        div_free=const_div_free,
                        time_grid=torch.tensor([0.0, 0.25, 0.5, 1.0]),
                        return_intermediates=True,
                    )
                self.assertEqual(obs.one_hot_calls, 0)
                # Step 0 (t=0 -> 0.25, k_t=0): p_jump = 1 - exp(-0.25).
                p1 = -math.expm1(-0.25)
                rate_step1 = (traj[1] == 2).float().mean().item()
                self.assertAlmostEqual(rate_step1, p1, delta=0.025)
                # Step 1 (t=0.25 -> 0.5, k_t=0.25): conditional jump rate is 1 - exp(-0.25 / 0.75).
                p2 = -math.expm1(-0.25 / 0.75)
                expected_cum2 = 1.0 - (1.0 - p1) * (1.0 - p2)
                rate_step2 = (traj[2] == 2).float().mean().item()
                self.assertAlmostEqual(rate_step2, expected_cum2, delta=0.025)
                self.assertTrue((traj[-1] == 2).all())

        # 2. Callable div_free returning a 1-D (1,) tensor that is 0 on step 0
        # and 1.0 at t=0.5 takes the O(1) path on step 0 (no one_hot) and the
        # general path at t=0.5.
        def _piecewise_tensor_div_free(t: Any) -> Any:
            return torch.where(t < 0.5, torch.zeros_like(t), torch.ones_like(t))

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(512)
            start = torch.full((16384, 1), 2, dtype=torch.long)
            with _OneHotCounter() as obs_pw:
                states = solver.sample(
                    x_init=start,
                    step_size=None,
                    div_free=_piecewise_tensor_div_free,
                    time_grid=torch.tensor([0.0, 0.5, 0.75, 1.0]),
                    return_intermediates=True,
                )
        # Neither step invokes F.one_hot under the O(1) rate-update paths.
        self.assertEqual(obs_pw.one_hot_calls, 0)
        # Step 0 (t=0 -> 0.5, div_free=0) keeps already-correct tokens at 2.
        self.assertTrue((states[1] == 2).all())
        # Step 1 (t=0.5 -> 0.75, div_free=1.0) produces exact outflow rate 1.2.
        outflow = (states[2] != 2).float().mean().item()
        self.assertAlmostEqual(outflow, -math.expm1(-0.25 * 1.2), delta=0.025)

        # 3. Singular initial derivative (PolynomialConvexScheduler(n=0.5) at t=0)
        # must match the exact integrated conditional probability kappa(0.01) = 0.1.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(515)
            poly_half_solver = MixtureDiscreteEulerSolver(
                model=model,
                path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(0.5)),
                vocabulary_size=3,
            )
            half_states = poly_half_solver.sample(
                x_init=torch.zeros((16384, 1), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.0, 0.01, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
            half_jump = (half_states[1] == 2).float().mean().item()
            self.assertAlmostEqual(half_jump, 0.1, delta=0.02)

        # 4. Near-t=1 small complement in fp32 (PolynomialConvexScheduler(0.125)
        # at u = 1 - 2^-23, h = 2^-24) must preserve 1 - kappa via -expm1(n*log(u)).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(516)
            u = 1.0 - 2.0**-23
            h = 2.0**-24
            expected_p = -math.expm1(
                -h * (0.125 * (u**-0.875)) / (-math.expm1(0.125 * math.log(u)))
            )
            poly_eighth_solver = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=3),
                path=MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(0.125)
                ),
                vocabulary_size=3,
            )
            eighth_states = poly_eighth_solver.sample(
                x_init=torch.zeros((65536, 1), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([u, u + h, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
            eighth_jump = (eighth_states[1] == 1).float().mean().item()
            self.assertAlmostEqual(eighth_jump, expected_p, delta=0.015)

        # 5. Near-t=1 complement also preserves exact rate in dense div_free > 0.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(517)
            u, h = 1.0 - 2.0**-23, 2.0**-24
            k_dot = 0.125 * (u**-0.875)
            one_minus_k = -math.expm1(0.125 * math.log(u))
            lam = 2.0 * k_dot / one_minus_k + k_dot / (1.0 - one_minus_k) * (2.0 / 3.0)
            pos_solver = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=3),
                path=MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(0.125)
                ),
                vocabulary_size=3,
                source_distribution_p=torch.full((3,), 1.0 / 3.0),
            )
            pos_states = pos_solver.sample(
                x_init=torch.zeros((65536, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([u, u + h, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
            moved = (pos_states[1] != 0).float().mean().item()
            self.assertAlmostEqual(moved, -math.expm1(-h * lam), delta=0.015)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_zero_div_free_cuda_zero_host_syncs_and_low_peak_memory(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        vocab = 16384
        batch, seq_len = 4, 256

        class _UniformProbModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.probs = torch.full(
                    (batch, seq_len, vocab),
                    1.0 / vocab,
                    device=device,
                    dtype=torch.float32,
                )
                self.arm_sync_error = False

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: Any
            ) -> torch.Tensor:
                # Enforce zero CUDA host syncs across the entire solver loop
                # (including D2H transfers like .cpu(), .item(), and mask.sum()).
                if self.arm_sync_error:
                    torch.cuda.set_sync_debug_mode("error")
                return self.probs

        model = _UniformProbModel()
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=vocab,
            source_distribution_p=torch.full((vocab,), 1.0 / vocab),
        )
        x_init = torch.zeros((batch, seq_len), dtype=torch.long, device=device)
        p_1t_bytes = model.probs.numel() * model.probs.element_size()

        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            for div_free_val in (
                0.0,
                torch.tensor(0.0, device=device),
            ):
                with self.subTest(div_free=div_free_val):
                    torch.cuda.set_sync_debug_mode(0)
                    torch.cuda.synchronize()
                    base_alloc = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    model.arm_sync_error = True
                    with torch.random.fork_rng(devices=[dev_idx]):
                        torch.cuda.manual_seed(513)
                        out = solver.sample(
                            x_init=x_init,
                            step_size=0.25,
                            div_free=div_free_val,  # type: ignore[arg-type]
                            time_grid=torch.tensor([0.0, 1.0]),
                            return_intermediates=False,
                            verbose=False,
                        )
                    torch.cuda.set_sync_debug_mode(0)
                    torch.cuda.synchronize()
                    peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

                    self.assertEqual(out.shape, (batch, seq_len))
                    self.assertEqual(out.device.type, "cuda")
                    # Baseline F.one_hot allocates >= 4x p_1t_bytes; O(1) path uses
                    # only torch.multinomial's internal ~1x CDF buffer (< 1.5x).
                    self.assertLess(peak_delta, int(1.5 * p_1t_bytes))

            # Positive div_free with PolynomialConvexScheduler(2.0) must keep dense
            # vocabulary rate tensors in float32 (not promote them to float64,
            # which would exceed 7.5x p_1t_bytes).
            model.arm_sync_error = False
            poly_pos_solver = MixtureDiscreteEulerSolver(
                model=model,
                path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(2.0)),
                vocabulary_size=vocab,
                source_distribution_p=torch.full((vocab,), 1.0 / vocab),
            )
            torch.cuda.set_sync_debug_mode(0)
            torch.cuda.synchronize()
            base_pos = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(514)
                pos_out = poly_pos_solver.sample(
                    x_init=x_init,
                    step_size=None,
                    div_free=1.0,
                    time_grid=torch.tensor([0.25, 0.75, 1.0]),
                    return_intermediates=True,
                    verbose=False,
                )
            torch.cuda.synchronize()
            pos_peak = torch.cuda.max_memory_allocated(device) - base_pos
            self.assertEqual(pos_out.shape, (3, batch, seq_len))
            self.assertLess(pos_peak, int(7.5 * p_1t_bytes))
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)

    def test_r3_scale_free_ratio_x1_and_strict_validation(self) -> None:
        """Verify scale-free ratio_x1 (no inf/inf NaN), strict init/sample validation, 1-D step_size, and n_steps==1 div_free."""
        import numpy as np

        class _ConstTarget1(ModelWrapper):
            def __init__(self, vocab: int = 3) -> None:
                super().__init__(torch.nn.Identity())
                self._vocab = vocab

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                p = torch.zeros(
                    *x.shape, self._vocab, device=x.device, dtype=torch.float32
                )
                p[..., 1] = 1.0
                return p

        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        for bad_v_type in (True, False, 3.0, "3", None):
            with self.subTest(case="bad_vocab_type", val=bad_v_type):
                with self.assertRaises(TypeError):
                    MixtureDiscreteEulerSolver(_ConstTarget1(), path, vocabulary_size=bad_v_type)  # type: ignore[arg-type]
        for bad_v_val in (0, -1, -5):
            with self.subTest(case="bad_vocab_val", val=bad_v_val):
                with self.assertRaises(ValueError):
                    MixtureDiscreteEulerSolver(
                        _ConstTarget1(), path, vocabulary_size=bad_v_val
                    )

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            solver = MixtureDiscreteEulerSolver(
                _ConstTarget1(3),
                path,
                vocabulary_size=3,
                source_distribution_p=torch.tensor([0.5, 0.25, 0.25], device=dev),
            )
            x0 = torch.zeros((4, 2), device=dev, dtype=torch.long)

            for bad_flag in (1, 0, "true", None):
                with self.assertRaises(TypeError):
                    solver.sample(x0, step_size=0.5, return_intermediates=bad_flag)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    solver.sample(x0, step_size=0.5, verbose=bad_flag)  # type: ignore[arg-type]

            for bad_tg_type in (
                torch.tensor([False, True], device=dev),
                torch.tensor([0.0 + 0j, 1.0 + 0j], device=dev),
                [0.0, 1.0],
            ):
                with self.assertRaises(TypeError):
                    solver.sample(x0, step_size=None, time_grid=bad_tg_type)  # type: ignore[arg-type]
            for bad_tg_val in (
                torch.tensor(0.5, device=dev),
                torch.empty(0, device=dev),
                torch.tensor([[0.0, 1.0]], device=dev),
                torch.tensor([0.0, float("nan"), 1.0], device=dev),
                torch.tensor([0.0, float("inf")], device=dev),
            ):
                with self.assertRaises(ValueError):
                    solver.sample(x0, step_size=None, time_grid=bad_tg_val)

            for ss in (
                torch.tensor([0.5], device=dev),
                torch.tensor([0.5], device="cpu"),
                np.array([0.5]),
            ):
                with self.subTest(
                    device=dev, case="1d_step_size", ss=type(ss).__name__
                ):
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(0)
                        else:
                            torch.cuda.manual_seed(0)
                        out_ss = solver.sample(x0, step_size=ss)
                    self.assertTrue((out_ss == 1).all())

            with self.assertRaises(ValueError):
                solver.sample(
                    x0,
                    step_size=None,
                    div_free=lambda t: float("nan"),
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                )

            for bad_ss in (
                torch.tensor([0.25, 0.5], device=dev),
                torch.tensor([True], device=dev),
                torch.tensor([0.5 + 0j], device=dev),
                np.array([0.25, 0.5]),
                np.array([True]),
                np.array([0.5 + 0j]),
                np.array(["0.5"]),
            ):
                with self.assertRaises(TypeError):
                    solver.sample(x0, step_size=bad_ss)  # type: ignore[arg-type]

            for t_exp in (1025, 1040):
                with self.subTest(
                    device=dev, case="scale_free_ratio_x1_poly_small_n", t_exp=t_exp
                ):
                    s_tiny = MixtureDiscreteEulerSolver(
                        _ConstTarget1(3),
                        MixtureDiscreteProbPath(PolynomialConvexScheduler(0.01)),
                        vocabulary_size=3,
                        source_distribution_p=torch.tensor(
                            [0.9, 0.0, 0.1], device=dev, dtype=torch.float64
                        ),
                    )
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(42)
                        else:
                            torch.cuda.manual_seed(42)
                        x_big = torch.zeros((2000,), device=dev, dtype=torch.long)
                        grid_t = torch.tensor(
                            [2.0**-t_exp, 0.5, 1.0], device=dev, dtype=torch.float64
                        )
                        traj = s_tiny.sample(
                            x_big,
                            step_size=None,
                            div_free=1e-4,
                            time_grid=grid_t,
                            return_intermediates=True,
                        )
                    frac_x1 = (traj[1] == 1).float().mean().item()
                    self.assertGreater(frac_x1, 0.95)

            with self.subTest(device=dev, case="subnormal_q_matching_div_free_50_50"):
                q = 2.0**-1025
                s_sub = MixtureDiscreteEulerSolver(
                    _ConstTarget1(3),
                    MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                    source_distribution_p=torch.tensor(
                        [0.0, 0.0, 1.0], device=dev, dtype=torch.float64
                    ),
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(17)
                    else:
                        torch.cuda.manual_seed(17)
                    traj_sub = s_sub.sample(
                        torch.zeros((8192, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        div_free=q,
                        time_grid=torch.tensor(
                            [q, 0.25, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                mid = traj_sub[1]
                n1 = int((mid == 1).sum().item())
                n2 = int((mid == 2).sum().item())
                # h1 ~ h0 ~ 0.25 -> ~50/50 split among jumps (~1600 each out of 8192)
                self.assertGreater(n1, 1200)
                self.assertGreater(n2, 1200)

            # 6. Overflow-safe dimensionless jump probability before drawing mask_jump:
            #    (a) CondOT q = div_free = 2^-1025 on [q, 0.5, 1.0] -> P(stay)=exp(-1), 50/50 split;
            #    (b) Poly(0.01) q = 2^-1040 on [q, 2*q, 1.0], div_free=1e-4 -> jump_prob ~ 8.41e-6.
            with self.subTest(device=dev, case="overflow_safe_dimensionless_jump_prob"):
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(2025)
                    else:
                        torch.cuda.manual_seed(2025)
                    n_s = 65536
                    x0_s = torch.zeros((n_s, 1), device=dev, dtype=torch.long)
                    p0_s = torch.tensor(
                        [0.0, 0.0, 1.0], device=dev, dtype=torch.float64
                    )

                    class _TargetOne(ModelWrapper):
                        def __init__(self) -> None:
                            super().__init__(torch.nn.Identity())

                        def forward(
                            self, x: torch.Tensor, t: torch.Tensor, **extras
                        ) -> torch.Tensor:
                            out = torch.zeros(
                                (*x.shape, 3), device=x.device, dtype=torch.float32
                            )
                            out[..., 1] = 1.0
                            return out

                    q_c = 2.0**-1025
                    for sched_c in (
                        CondOTScheduler(),
                        PolynomialConvexScheduler(1.0),
                        PolynomialConvexScheduler(1.001),
                    ):
                        sol_c = MixtureDiscreteEulerSolver(
                            model=_TargetOne(),
                            path=MixtureDiscreteProbPath(sched_c),
                            vocabulary_size=3,
                            source_distribution_p=p0_s,
                        )
                        traj_c = sol_c.sample(
                            x0_s,
                            step_size=None,
                            div_free=q_c,
                            time_grid=torch.tensor(
                                [q_c, 0.5, 1.0], device=dev, dtype=torch.float64
                            ),
                            return_intermediates=True,
                        )
                        mid_c = traj_c[1]
                        n_stay = int((mid_c == 0).sum().item())
                        n_t1 = int((mid_c == 1).sum().item())
                        n_t2 = int((mid_c == 2).sum().item())
                        if isinstance(sched_c, CondOTScheduler) or sched_c.n == 1.0:
                            self.assertAlmostEqual(
                                n_stay / n_s, math.exp(-1.0), delta=0.015
                            )
                            self.assertAlmostEqual(
                                n_t1 / n_s, 0.5 * (1.0 - math.exp(-1.0)), delta=0.015
                            )
                            self.assertAlmostEqual(
                                n_t2 / n_s, 0.5 * (1.0 - math.exp(-1.0)), delta=0.015
                            )
                        else:
                            self.assertAlmostEqual(n_t1 / n_s, 0.1733, delta=0.015)
                        traj_z = sol_c.sample(
                            x0_s,
                            step_size=None,
                            div_free=0.0,
                            time_grid=torch.tensor(
                                [q_c, 0.25, 1.0], device=dev, dtype=torch.float64
                            ),
                            return_intermediates=True,
                        )
                        if isinstance(sched_c, CondOTScheduler) or sched_c.n == 1.0:
                            self.assertAlmostEqual(
                                int((traj_z[1] == 1).sum().item()) / n_s,
                                1.0 - math.exp(-0.25),
                                delta=0.015,
                            )
                        else:
                            self.assertGreater(
                                int((traj_z[1] == 1).sum().item()), n_s // 10
                            )

                    q_p = 2.0**-1040
                    sol_p = MixtureDiscreteEulerSolver(
                        model=_TargetOne(),
                        path=MixtureDiscreteProbPath(PolynomialConvexScheduler(0.01)),
                        vocabulary_size=3,
                        source_distribution_p=p0_s,
                    )
                    traj_p = sol_p.sample(
                        x0_s,
                        step_size=None,
                        div_free=1e-4,
                        time_grid=torch.tensor(
                            [q_p, 2.0 * q_p, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                    n_jumps = int((traj_p[1] != 0).sum().item())
                    self.assertLess(n_jumps, 20)

                    # Subnormal start t = 2^-1074 with h = 0.5 overflows both hazards
                    # and exercises the scale-free fallback_ratio (~0.983 target rate)
                    p0_f = torch.tensor(
                        [0.9, 0.0, 0.1], device=dev, dtype=torch.float64
                    )
                    sol_1074 = MixtureDiscreteEulerSolver(
                        model=_TargetOne(),
                        path=MixtureDiscreteProbPath(PolynomialConvexScheduler(0.01)),
                        vocabulary_size=3,
                        source_distribution_p=p0_f,
                    )
                    traj_1074 = sol_1074.sample(
                        torch.zeros((4096, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        div_free=1e-4,
                        time_grid=torch.tensor(
                            [2.0**-1074, 0.5, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                    self.assertGreater(
                        int((traj_1074[1] == 1).sum().item()) / 4096.0, 0.95
                    )

                    # Custom ConvexScheduler zero-div-free handles both small-num/small-den
                    # (sigma=exp(-1488*t) at t=0.5) and large-num (q=2^-1024) without underflow/overflow
                    from flow_matching.path.scheduler import (
                        ConvexScheduler,
                        SchedulerOutput,
                    )

                    class _TinyTailSched(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            sig = torch.exp(-1488.0 * t)
                            return SchedulerOutput(
                                alpha_t=1.0 - sig,
                                sigma_t=sig,
                                d_alpha_t=1488.0 * sig,
                                d_sigma_t=-1488.0 * sig,
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return -torch.log1p(-kappa) / 1488.0

                    class _HugeRateSched(ConvexScheduler):
                        def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                            q_t = torch.tensor(
                                2.0**-1024, device=t.device, dtype=t.dtype
                            )
                            a = (t / q_t).clamp(max=50.0)
                            sig = torch.exp(-(a * a))
                            return SchedulerOutput(
                                alpha_t=1.0 - sig,
                                sigma_t=sig,
                                d_alpha_t=(2.0 * a * sig) / q_t,
                                d_sigma_t=-(2.0 * a * sig) / q_t,
                            )

                        def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                            return kappa

                    sol_sm = MixtureDiscreteEulerSolver(
                        model=_TargetOne(),
                        path=MixtureDiscreteProbPath(_TinyTailSched()),
                        vocabulary_size=3,
                    )
                    traj_sm = sol_sm.sample(
                        torch.zeros((8192, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        div_free=0.0,
                        time_grid=torch.tensor(
                            [0.5, 0.5001, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                    self.assertAlmostEqual(
                        int((traj_sm[1] == 1).sum().item()) / 8192.0,
                        -math.expm1(-0.1488),
                        delta=0.02,
                    )

                    q_h = 2.0**-1024
                    sol_lg = MixtureDiscreteEulerSolver(
                        model=_TargetOne(),
                        path=MixtureDiscreteProbPath(_HugeRateSched()),
                        vocabulary_size=3,
                    )
                    traj_lg = sol_lg.sample(
                        torch.zeros((8192, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        div_free=0.0,
                        time_grid=torch.tensor(
                            [q_h, 2.0 * q_h, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                    self.assertAlmostEqual(
                        int((traj_lg[1] == 1).sum().item()) / 8192.0,
                        -math.expm1(-2.0),
                        delta=0.02,
                    )

    def test_r4_h0_overflow_tiny_other_mass_time_grid_bounds_dtype_cat_and_subclasses(
        self,
    ) -> None:
        """Verify tiny other_mass log-space h0_norm, [0, 1] time_grid bounds, dtype_categorical validation, and unmodified built-in subclasses."""

        class _ConstPointMassModel(ModelWrapper):
            def __init__(self, target_tok: int, vocab_size: int) -> None:
                super().__init__(torch.nn.Identity())
                self.target_tok = target_tok
                self.vocab_size = vocab_size

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras: object
            ) -> torch.Tensor:
                out = torch.zeros(
                    (*x.shape, self.vocab_size), device=x.device, dtype=torch.float32
                )
                out[..., self.target_tok] = 1.0
                return out

        class _MyCondOT(CondOTScheduler):
            pass

        class _MyPoly(PolynomialConvexScheduler):
            pass

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. [SLV-P1-4] h0_coef overflow (h=0.5, t=2^-1025) * tiny other_mass (q=2^-1026) -> exact hazard 0.25
            #    so jump probability is 1 - exp(-0.25) = 0.221199... (not 1.0!).
            with self.subTest(device=dev, case="h0_overflow_tiny_other_mass"):
                q = 2.0**-1026
                src_p = torch.tensor([1.0, 0.0, q], device=dev, dtype=torch.float64)
                model0 = _ConstPointMassModel(target_tok=0, vocab_size=3)
                solver_q = MixtureDiscreteEulerSolver(
                    model=model0,
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                    source_distribution_p=src_p,
                )
                n_samples = 4000
                x0_q = torch.zeros((n_samples, 1), device=dev, dtype=torch.long)
                tg_q = torch.tensor(
                    [2.0**-1025, 2.0**-1025 + 0.5, 1.0],
                    device=dev,
                    dtype=torch.float64,
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(2026)
                    else:
                        torch.cuda.manual_seed(2026)
                    traj_q = solver_q.sample(
                        x_init=x0_q,
                        step_size=None,
                        div_free=1.0,
                        time_grid=tg_q,
                        return_intermediates=True,
                    )
                # At step 1 (t = 0.5 + 2^-1025), expected jump fraction to token 2 is 1 - exp(-0.25) ~= 0.2212
                # (SE ~= 0.0066; 5-sigma band [0.18, 0.26]; parent 6a91fa8 gives 1.0!).
                emp_jump = float((traj_q[1] == 2).float().mean().item())
                expected_jump = -math.expm1(-0.25)
                self.assertAlmostEqual(emp_jump, expected_jump, delta=0.04)
                # Split-log product: c=2^-35 * q=2^-1040 underflows to 0 if multiplied before log,
                # yet h * c * q / t = 0.5 * 2^-35 * 2^-1040 / 2^-1074 = 0.25!
                src_p2 = torch.tensor(
                    [1.0, 0.0, 2.0**-1040], device=dev, dtype=torch.float64
                )
                solver_q2 = MixtureDiscreteEulerSolver(
                    model=model0,
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                    source_distribution_p=src_p2,
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(459)
                    else:
                        torch.cuda.manual_seed(459)
                    traj_q2 = solver_q2.sample(
                        x_init=x0_q,
                        step_size=None,
                        div_free=2.0**-35,
                        time_grid=torch.tensor(
                            [2.0**-1074, 0.5, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                self.assertAlmostEqual(
                    float((traj_q2[1] == 2).float().mean().item()),
                    expected_jump,
                    delta=0.04,
                )
                # Direct regression check: h1_coef == inf sets check_fallback=True while c*q underflows
                model_t1 = _ConstPointMassModel(target_tok=1, vocab_size=3)
                solver_p01 = MixtureDiscreteEulerSolver(
                    model=model_t1,
                    path=MixtureDiscreteProbPath(PolynomialConvexScheduler(0.01)),
                    vocabulary_size=3,
                    source_distribution_p=torch.tensor(
                        [1.0, 0.0, 1e-30], device=dev, dtype=torch.float64
                    ),
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(460)
                    else:
                        torch.cuda.manual_seed(460)
                    traj_p01 = solver_p01.sample(
                        x_init=torch.zeros((256, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        div_free=1e-300,
                        time_grid=torch.tensor(
                            [2.0**-1074, 0.5, 1.0], device=dev, dtype=torch.float64
                        ),
                        return_intermediates=True,
                    )
                self.assertEqual(float((traj_p01[1] == 1).float().mean().item()), 1.0)
                # Both h1_norm=0.5 and h0_norm~=0.1012 finite when c=1e-10, q=1e-314, t=2^-1074
                solver_mix = MixtureDiscreteEulerSolver(
                    model=model_t1,
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                    source_distribution_p=torch.tensor(
                        [1.0, 0.0, 1e-314], device=dev, dtype=torch.float64
                    ),
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(461)
                    else:
                        torch.cuda.manual_seed(461)
                    traj_mix = solver_mix.sample(
                        x_init=x0_q,
                        step_size=None,
                        div_free=1e-10,
                        time_grid=torch.tensor(
                            [2.0**-1074, 0.5 + 2.0**-1074, 1.0],
                            device=dev,
                            dtype=torch.float64,
                        ),
                        return_intermediates=True,
                    )
                self.assertAlmostEqual(
                    float((traj_mix[1] == 1).float().mean().item()), 0.3757, delta=0.04
                )
                self.assertAlmostEqual(
                    float((traj_mix[1] == 2).float().mean().item()), 0.0761, delta=0.03
                )

            # 2. time_grid outside [0, 1] raises ValueError
            with self.subTest(device=dev, case="time_grid_out_of_unit_interval"):
                base_solver = MixtureDiscreteEulerSolver(
                    model=_ConstPointMassModel(target_tok=0, vocab_size=3),
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                )
                x_s = torch.zeros((2, 1), device=dev, dtype=torch.long)
                for bad_tg in (
                    torch.tensor([-0.1, 1.0], device=dev),
                    torch.tensor([0.0, 1.1], device=dev),
                    torch.tensor([-0.5, 0.5], device=dev),
                ):
                    with self.assertRaises(ValueError):
                        base_solver.sample(x_s, step_size=None, time_grid=bad_tg)
                    with self.assertRaises(ValueError):
                        base_solver.sample(x_s, step_size=0.2, time_grid=bad_tg)

            # 3. Upfront dtype_categorical validation rejects non-floating dtypes and non-dtypes
            with self.subTest(device=dev, case="dtype_categorical_validation"):
                called = False

                class _FailIfCalled(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(torch.nn.Identity())

                    def forward(
                        self, x: torch.Tensor, t: torch.Tensor, **extras: object
                    ) -> torch.Tensor:
                        nonlocal called
                        called = True
                        return torch.ones((*x.shape, 3), device=x.device) / 3.0

                s_dt = MixtureDiscreteEulerSolver(
                    model=_FailIfCalled(),
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                )
                for bad_dt in (torch.int64, torch.bool, torch.complex64, "float32"):
                    with self.assertRaises(TypeError):
                        s_dt.sample(
                            torch.empty((0, 2), device=dev, dtype=torch.long),
                            step_size=0.5,
                            dtype_categorical=bad_dt,  # type: ignore[arg-type]
                        )
                self.assertFalse(called)

            # 4. Unmodified CondOT / Poly subclasses use exact built-in rate components & vectorized precomputation
            with self.subTest(device=dev, case="unmodified_builtin_subclasses"):
                model1 = _ConstPointMassModel(target_tok=1, vocab_size=3)
                src_u = torch.tensor([0.5, 0.25, 0.25], device=dev, dtype=torch.float64)
                for sub_s, ref_s in (
                    (_MyCondOT(), CondOTScheduler()),
                    (_MyPoly(16.0), PolynomialConvexScheduler(16.0)),
                ):
                    s_sub = MixtureDiscreteEulerSolver(
                        model=model1,
                        path=MixtureDiscreteProbPath(sub_s),
                        vocabulary_size=3,
                        source_distribution_p=src_u,
                    )
                    s_ref = MixtureDiscreteEulerSolver(
                        model=model1,
                        path=MixtureDiscreteProbPath(ref_s),
                        vocabulary_size=3,
                        source_distribution_p=src_u,
                    )
                    t_sub = torch.tensor([2.0**-10], device=dev, dtype=torch.float32)
                    c_sub = s_sub._scheduler_rate_components(t_sub)
                    c_ref = s_ref._scheduler_rate_components(t_sub)
                    for a_c, b_c in zip(c_sub, c_ref):
                        self.assertTrue(torch.equal(a_c, b_c))
                    x_b = torch.zeros((4, 2), device=dev, dtype=torch.long)
                    tg_b = torch.tensor([0.0, 2.0**-10, 0.5, 1.0], device=dev)
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(77)
                        else:
                            torch.cuda.manual_seed(77)
                        out_sub = s_sub.sample(
                            x_b, step_size=None, div_free=1.0, time_grid=tg_b
                        )
                    with torch.random.fork_rng(
                        devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                    ):
                        if dev == "cpu":
                            torch.default_generator.manual_seed(77)
                        else:
                            torch.cuda.manual_seed(77)
                        out_ref = s_ref.sample(
                            x_b, step_size=None, div_free=1.0, time_grid=tg_b
                        )
                    self.assertTrue(torch.equal(out_sub, out_ref))
                # Overridden __call__ subclass must NOT match built-in fast path
                custom_called = False

                class _CustomPoly(PolynomialConvexScheduler):
                    def __call__(self, t: torch.Tensor):  # type: ignore[override]
                        nonlocal custom_called
                        custom_called = True
                        return super().__call__(t)

                s_cp = MixtureDiscreteEulerSolver(
                    model=model1,
                    path=MixtureDiscreteProbPath(_CustomPoly(2.0)),
                    vocabulary_size=3,
                )
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(78)
                    else:
                        torch.cuda.manual_seed(78)
                    s_cp.sample(
                        torch.zeros((2, 1), device=dev, dtype=torch.long),
                        step_size=None,
                        time_grid=torch.tensor([0.0, 0.5, 1.0], device=dev),
                    )
                self.assertTrue(custom_called)


if __name__ == "__main__":
    unittest.main()
