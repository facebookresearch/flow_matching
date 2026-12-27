# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Any

import torch
import torch.nn.functional as F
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
from torch.overrides import TorchFunctionMode


def _cpu_multinomial_supports(dtype: torch.dtype) -> bool:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        try:
            torch.multinomial(torch.tensor([0.5, 0.5], dtype=dtype), 1)
            return True
        except RuntimeError:
            return False


class _ConstantTargetModel(ModelWrapper):
    def __init__(self, target_token: int, vocab_size: int) -> None:
        super().__init__(torch.nn.Identity())
        self.probs = torch.zeros(vocab_size, dtype=torch.float32)
        self.probs[target_token] = 1.0

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return self.probs.to(device=x.device).expand(*x.shape, -1)


class _OneHotCounter(TorchFunctionMode):
    def __init__(self) -> None:
        self.calls = 0

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        if func is F.one_hot:
            self.calls += 1
        return func(*args, **(kwargs or {}))


_Q_TRUE = torch.tensor([0.05, 0.15, 0.3, 0.5], dtype=torch.float64)
_P0_TRUE = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)


class _IndependentCouplingPosterior(ModelWrapper):
    """Exact p(x_1 | x_t) for independent x_0 ~ _P0_TRUE, x_1 ~ _Q_TRUE under CondOT."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        k = t.to(torch.float64).reshape(-1, *([1] * x.ndim))
        same = F.one_hot(x, 4).to(torch.float64)
        num = k * _Q_TRUE * same + (1 - k) * _P0_TRUE[x].unsqueeze(-1) * _Q_TRUE
        return (num / num.sum(-1, keepdim=True)).to(torch.float32)


class TestDiscreteSolverPositiveDivFreeO1(unittest.TestCase):
    def test_power_of_two_rescaled_source_weights_give_identical_samples(
        self,
    ) -> None:
        # The base weights sum to exactly 1 and scaling by a power of two is exact,
        # so the normalized weights are bitwise equal and the same seed must give
        # the same samples (from t = 0, which uses the entrance step, and from an
        # interior start).
        model = _IndependentCouplingPosterior()
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        base = torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float32)
        for t0 in (0.0, 0.1):
            outs = []
            for scale in (1.0, 2.0, 0.25):
                solver = MixtureDiscreteEulerSolver(
                    model=model,
                    path=path,
                    vocabulary_size=4,
                    source_distribution_p=base * scale,
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(31)
                    x0 = torch.multinomial(base, 4096, replacement=True)
                    outs.append(
                        solver.sample(
                            x_init=x0,
                            step_size=None,
                            div_free=0.7,
                            time_grid=torch.linspace(t0, 1.0, 17),
                            return_intermediates=True,
                        )
                    )
            for scale, out in zip((2.0, 0.25), outs[1:]):
                with self.subTest(t0=t0, scale=scale):
                    self.assertTrue(torch.equal(outs[0], out))

    def test_source_weights_near_unit_sum_are_used_as_given(self) -> None:
        # Weights whose sum is within 2^-10 of 1 (rounded probabilities) are used as
        # given, so their fixed-seed draws do not change. Renormalizing them would
        # change the divergence-free rates by about 2^-11 here and flip some draws.
        model = _IndependentCouplingPosterior()
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        w = _P0_TRUE * (1.0 + 2.0**-11)
        outs = []
        for p in (w, w / w.sum()):
            solver = MixtureDiscreteEulerSolver(
                model=model, path=path, vocabulary_size=4, source_distribution_p=p
            )
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(32)
                x0 = torch.multinomial(_P0_TRUE.float(), 65536, replacement=True)
                outs.append(
                    solver.sample(
                        x_init=x0,
                        step_size=None,
                        div_free=1.5,
                        time_grid=torch.linspace(0.1, 1.0, 17),
                        return_intermediates=True,
                    )
                )
        self.assertFalse(torch.equal(outs[0], outs[1]))

    def test_div_free_marginal_does_not_depend_on_source_weight_scale(self) -> None:
        expected = 0.5 * _P0_TRUE + 0.5 * _Q_TRUE  # path marginal at t = 0.5
        n = 200_000
        for scale in (1.0, 3.0, 0.3):
            with self.subTest(scale=scale):
                solver = MixtureDiscreteEulerSolver(
                    model=_IndependentCouplingPosterior(),
                    path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                    vocabulary_size=4,
                    source_distribution_p=(scale * _P0_TRUE).to(torch.float32),
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(0)
                    x_0 = torch.multinomial(_P0_TRUE.float(), n, replacement=True)
                    states = solver.sample(
                        x_init=x_0,
                        step_size=0.01,
                        div_free=0.7,
                        time_grid=torch.tensor([0.0, 0.5, 1.0]),
                        return_intermediates=True,
                    )
                freq = torch.bincount(states[1], minlength=4).double() / n
                # 5 sigma (<= 0.0052) plus the Euler bias (<= 0.0026 at h = 0.01).
                torch.testing.assert_close(freq, expected, rtol=0.0, atol=0.01)

    def test_exact_ctmc_distribution_for_nonuniform_and_sparse_support_source_p(
        self,
    ) -> None:
        # Test three challenging source distributions:
        #   1) non-uniform dense support
        #   2) leading, interior, and trailing zero-probability tokens
        #   3) single-token deterministic mask source p_0 = [0, 0, 1, 0, 0]
        cases = [
            (
                "nonuniform_x_t_ne_x_1",
                torch.tensor([0.05, 0.35, 0.10, 0.45, 0.05], dtype=torch.float64),
                1,
                3,
            ),
            (
                "nonuniform_x_t_eq_x_1",
                torch.tensor([0.05, 0.35, 0.10, 0.45, 0.05], dtype=torch.float64),
                3,
                3,
            ),
            (
                "zeros_at_edges_and_middle_starting_at_last_nonzero",
                torch.tensor([0.0, 0.3, 0.0, 0.7, 0.0], dtype=torch.float64),
                3,
                1,
            ),
            (
                "zeros_at_edges_and_middle_starting_at_zero_prob_token",
                torch.tensor([0.0, 0.3, 0.0, 0.7, 0.0], dtype=torch.float64),
                0,
                1,
            ),
            (
                "deterministic_mask_starting_at_mask",
                torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
                2,
                4,
            ),
            (
                "deterministic_mask_starting_off_mask",
                torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float64),
                4,
                4,
            ),
        ]
        n_samples = 65536
        t0, t1 = 0.4, 0.55
        h = t1 - t0
        div_free = 1.5

        for name, source_p, start_tok, target_tok in cases:
            for dtype_cat in (torch.float32, torch.float64):
                with self.subTest(case=name, dtype=dtype_cat), torch.random.fork_rng(
                    devices=[]
                ):
                    torch.default_generator.manual_seed(901)
                    vocab = source_p.numel()
                    solver = MixtureDiscreteEulerSolver(
                        model=_ConstantTargetModel(target_tok, vocab),
                        path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                        vocabulary_size=vocab,
                        source_distribution_p=source_p.float(),
                    )
                    x_init = torch.full((n_samples, 1), start_tok, dtype=torch.long)
                    with _OneHotCounter() as obs:
                        states = solver.sample(
                            x_init=x_init,
                            step_size=None,
                            div_free=div_free,
                            dtype_categorical=dtype_cat,
                            time_grid=torch.tensor([t0, t1, 1.0]),
                            return_intermediates=True,
                        )
                    self.assertEqual(obs.calls, 0)
                    out = states[1].squeeze(-1)

                    # Independent analytic CTMC transition probability for single step t0 -> t1.
                    a = (1.0 / (1.0 - t0)) * (1.0 + div_free)
                    b = div_free / t0
                    u = b * source_p.clone()
                    u[target_tok] += a
                    u[start_tok] = 0.0
                    lam = float(u.sum().item())
                    p_jump = -math.expm1(-h * lam)
                    expected = torch.zeros(vocab, dtype=torch.float64)
                    expected[start_tok] = 1.0 - p_jump
                    if lam > 0:
                        expected += p_jump * (u / lam)

                    empirical = (
                        torch.bincount(out, minlength=vocab).double() / n_samples
                    )
                    # Zero-probability tokens (excluding start_tok) must receive exact 0 hits.
                    for tok in range(vocab):
                        if expected[tok].item() == 0.0:
                            self.assertEqual(int((out == tok).sum().item()), 0)
                    # > 6 sigma headroom (SE <= 0.5 / sqrt(65536) = 0.00195).
                    torch.testing.assert_close(
                        empirical, expected, rtol=0.0, atol=0.015
                    )

    def test_invalid_source_distribution_p_and_empty_batch(self) -> None:
        model = _ConstantTargetModel(target_token=1, vocab_size=3)
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        for bad_p in (
            torch.tensor([-0.1, 0.6, 0.5]),
            torch.tensor([0.0, 0.0, 0.0]),
            torch.tensor([float("nan"), 0.5, 0.5]),
            torch.tensor([1e308, 1e308, 0.0], dtype=torch.float64),
        ):
            with self.subTest(bad_p=bad_p.tolist()):
                solver = MixtureDiscreteEulerSolver(
                    model=model,
                    path=path,
                    vocabulary_size=3,
                    source_distribution_p=bad_p,
                )
                with self.assertRaises(ValueError):
                    solver.sample(
                        x_init=torch.zeros((2, 2), dtype=torch.long),
                        step_size=0.25,
                        div_free=1.0,
                    )

        # Unnormalized weights (and fp16-overflowing weights [40000, 40000, 0]
        # that stay finite in float32) are normalized once: p0 = [0.2, 0.6, 0.2].
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(905)
            unnorm_p = torch.tensor([2.0, 6.0, 2.0], dtype=torch.float32)
            unnorm_solver = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=2, vocab_size=3),
                path=path,
                vocabulary_size=3,
                source_distribution_p=unnorm_p,
            )
            states_u = unnorm_solver.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.5, 0.6, 1.0]),
                return_intermediates=True,
            )
            out_u = states_u[1].squeeze(-1)
            # a = 1/(1-0.5)*(1+1) = 4.0, b = 1/0.5 = 2.0; u = [0, 1.2, 4.4], lam = 5.6.
            lam_u = 5.6
            pj_u = -math.expm1(-0.1 * lam_u)
            exp_u = torch.tensor(
                [1.0 - pj_u, pj_u * 1.2 / 5.6, pj_u * 4.4 / 5.6], dtype=torch.float64
            )
            emp_u = torch.bincount(out_u, minlength=3).double() / 32768
            torch.testing.assert_close(emp_u, exp_u, rtol=0.0, atol=0.02)

            if _cpu_multinomial_supports(torch.float16):
                # 1) Interior step [0.5, 0.75, 1.0] with fp16-overflowing weights.
                fp16_large_solver = MixtureDiscreteEulerSolver(
                    model=_ConstantTargetModel(target_token=1, vocab_size=3),
                    path=path,
                    vocabulary_size=3,
                    source_distribution_p=torch.tensor(
                        [40000.0, 40000.0, 0.0], dtype=torch.float32
                    ),
                )
                out_fp16 = fp16_large_solver.sample(
                    x_init=torch.zeros((16, 1), dtype=torch.long),
                    step_size=None,
                    div_free=1.0,
                    dtype_categorical=torch.float16,
                    time_grid=torch.tensor([0.5, 0.75, 1.0]),
                    return_intermediates=True,
                )
                self.assertEqual(int((out_fp16[1] == 2).sum().item()), 0)

                # 2) t=0 entrance marginal with weights that overflow/underflow fp16:
                # verify empirical out_ent[1] matches 0.5 * normalized_p0 + 0.5 * delta_2.
                for p_ext, exp_mid in (
                    (
                        torch.tensor([70000.0, 70000.0, 0.0], dtype=torch.float32),
                        torch.tensor([0.25, 0.25, 0.5], dtype=torch.float64),
                    ),
                    (
                        torch.tensor([1e-8, 2e-8, 0.0], dtype=torch.float32),
                        torch.tensor([1.0 / 6.0, 1.0 / 3.0, 0.5], dtype=torch.float64),
                    ),
                ):
                    with self.subTest(entrance_fp16_p=p_ext.tolist()):
                        fp16_ext_solver = MixtureDiscreteEulerSolver(
                            model=_ConstantTargetModel(target_token=2, vocab_size=3),
                            path=path,
                            vocabulary_size=3,
                            source_distribution_p=p_ext,
                        )
                        out_ent = fp16_ext_solver.sample(
                            x_init=torch.zeros((16384, 1), dtype=torch.long),
                            step_size=0.5,
                            div_free=1.0,
                            dtype_categorical=torch.float16,
                            time_grid=torch.tensor([0.0, 0.5, 1.0]),
                            return_intermediates=True,
                        )
                        emp_mid = (
                            torch.bincount(out_ent[1].squeeze(-1), minlength=3).double()
                            / 16384
                        )
                        torch.testing.assert_close(
                            emp_mid, exp_mid, rtol=0.0, atol=0.02
                        )
                        self.assertTrue((out_ent[-1] == 2).all())

        # Trailing-zero gap at x_t == p0_last_nonzero and uniform_1000 across all
        # supported CPU categorical dtypes must never self-hit or bias the tail.
        for dtype_cat in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            if not _cpu_multinomial_supports(dtype_cat):
                continue
            with self.subTest(trailing_dtype=dtype_cat), torch.random.fork_rng(
                devices=[]
            ):
                torch.default_generator.manual_seed(906)
                p_trail = torch.tensor(
                    [1.0 / 7.0] * 7 + [0.0, 0.0], dtype=torch.float32
                )
                s_trail = MixtureDiscreteEulerSolver(
                    model=_ConstantTargetModel(target_token=6, vocab_size=9),
                    path=path,
                    vocabulary_size=9,
                    source_distribution_p=p_trail,
                )
                # Large div_free forces jump_prob == 1.0; starting at x_t == x_1 == 6
                # (p0_last_nonzero) must NEVER self-hit token 6 or hit zeros 7, 8.
                res_t = s_trail.sample(
                    x_init=torch.full((4096, 1), 6, dtype=torch.long),
                    step_size=None,
                    div_free=100.0,
                    dtype_categorical=dtype_cat,
                    time_grid=torch.tensor([0.5, 0.75, 1.0]),
                    return_intermediates=True,
                )[1].squeeze(-1)
                self.assertEqual(int((res_t >= 6).sum().item()), 0)

                # Uniform 1000-token p_0 in bf16/fp16 must not pile mass onto token 999.
                p_unif = torch.full((1000,), 1e-3, dtype=torch.float32)
                s_unif = MixtureDiscreteEulerSolver(
                    model=_ConstantTargetModel(target_token=999, vocab_size=1000),
                    path=path,
                    vocabulary_size=1000,
                    source_distribution_p=p_unif,
                )
                res_u = s_unif.sample(
                    x_init=torch.full((8192, 1), 999, dtype=torch.long),
                    step_size=None,
                    div_free=100.0,
                    dtype_categorical=dtype_cat,
                    time_grid=torch.tensor([0.5, 0.75, 1.0]),
                    return_intermediates=True,
                )[1].squeeze(-1)
                self.assertEqual(int((res_u == 999).sum().item()), 0)
                self.assertLess((res_u == 998).float().mean().item(), 0.005)

        # Empty batch (0, 3) with div_free > 0 must succeed cleanly.
        valid_solver = MixtureDiscreteEulerSolver(
            model=model,
            path=path,
            vocabulary_size=3,
            source_distribution_p=torch.tensor([0.2, 0.3, 0.5]),
        )
        empty = valid_solver.sample(
            x_init=torch.empty((0, 3), dtype=torch.long),
            step_size=0.25,
            div_free=1.0,
            time_grid=torch.tensor([0.25, 1.0]),
        )
        self.assertEqual(empty.shape, (0, 3))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_sparse_interior_zeros_and_trailing_zero_no_illegal_hits(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        vocab = 8192
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        with torch.random.fork_rng(devices=[dev_idx]):
            torch.default_generator.manual_seed(907)
            torch.cuda.manual_seed(907)
            weights = torch.rand(vocab, dtype=torch.float32)
            # Zero out every even token plus the last 64 trailing tokens.
            zero_mask = (torch.arange(vocab) % 2 == 0) | (
                torch.arange(vocab) >= vocab - 64
            )
            weights[zero_mask] = 0.0
            weights = weights / weights.sum()
            last_nz = vocab - 65  # odd index

            class _TargetLastNZ(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())
                    self.probs = torch.zeros(vocab, device=device, dtype=torch.float32)
                    self.probs[last_nz] = 1.0

                def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                    return self.probs.expand(*x.shape, -1)

            solver = MixtureDiscreteEulerSolver(
                model=_TargetLastNZ(),
                path=path,
                vocabulary_size=vocab,
                source_distribution_p=weights,
            )
            zero_mask_gpu = zero_mask.to(device)
            for dtype_cat in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                with self.subTest(dtype_cat=dtype_cat):
                    x_init = torch.full(
                        (16384, 1), last_nz, dtype=torch.long, device=device
                    )
                    out = solver.sample(
                        x_init=x_init,
                        step_size=None,
                        div_free=100.0,
                        dtype_categorical=dtype_cat,
                        time_grid=torch.tensor([0.5, 0.75, 1.0]),
                        return_intermediates=True,
                    )[1].squeeze(-1)
                    # Zero illegal hits on any interior/trailing zero token AND zero self-hits.
                    self.assertEqual(int(zero_mask_gpu[out].sum().item()), 0)
                    self.assertEqual(int((out == last_nz).sum().item()), 0)

    def test_dominant_token_extreme_tail_mass_is_order_invariant(self) -> None:
        # Both [1 - eps, eps] (dominant first) and [eps, 1 - eps] (dominant last)
        # must preserve exact outflow ~ 1 - exp(-0.5) = 39.35% without 1 - (1 - eps)
        # cancellation across float32 (eps=1e-8) and float64 (eps=1e-18).
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        expected_outflow = -math.expm1(-0.5)
        n_samples = 65536
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for device in devices:
            for eps, dtype_cat in (
                (1e-8, torch.float32),
                (1e-18, torch.float32),
                (1e-18, torch.float64),
            ):
                for dom_idx, p_vals in (
                    (0, [1.0 - eps, eps]),
                    (1, [eps, 1.0 - eps]),
                ):
                    with self.subTest(
                        device=device.type,
                        eps=eps,
                        dtype_cat=dtype_cat,
                        dom_idx=dom_idx,
                    ):
                        rng_devs = (
                            [torch.cuda.current_device()]
                            if device.type == "cuda"
                            else []
                        )
                        with torch.random.fork_rng(devices=rng_devs):
                            if device.type == "cuda":
                                torch.cuda.manual_seed(911)
                            else:
                                torch.default_generator.manual_seed(911)
                            source_p = torch.tensor(p_vals, dtype=torch.float64)
                            solver = MixtureDiscreteEulerSolver(
                                model=_ConstantTargetModel(dom_idx, vocab_size=2),
                                path=path,
                                vocabulary_size=2,
                                source_distribution_p=source_p,
                            )
                            x_init = torch.full(
                                (n_samples, 1),
                                dom_idx,
                                dtype=torch.long,
                                device=device,
                            )
                            states = solver.sample(
                                x_init=x_init,
                                step_size=None,
                                div_free=1.0,
                                dtype_categorical=dtype_cat,
                                time_grid=torch.tensor(
                                    [eps, 0.5, 1.0], dtype=torch.float64
                                ),
                                return_intermediates=True,
                            )
                            outflow = (states[1] != dom_idx).float().mean().item()
                            # > 6 sigma headroom (SE ~ 0.0019).
                            self.assertAlmostEqual(
                                outflow, expected_outflow, delta=0.015
                            )

    def test_singleton_multidim_div_free_callback_preserves_state_shape(self) -> None:
        vocab = 5
        solver = MixtureDiscreteEulerSolver(
            model=_ConstantTargetModel(target_token=2, vocab_size=vocab),
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=vocab,
            source_distribution_p=torch.full((vocab,), 1.0 / vocab),
        )

        def _singleton_3d_div_free(t: Any) -> Any:
            return (1.0 + t).reshape(1, 1, 1)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(912)
            x_init = torch.zeros((32, 128), dtype=torch.long)
            traj = solver.sample(
                x_init=x_init,
                step_size=None,
                div_free=_singleton_3d_div_free,
                time_grid=torch.tensor([0.25, 0.5, 1.0]),
                return_intermediates=True,
            )
        self.assertEqual(traj.shape, (3, 32, 128))
        self.assertTrue((traj[-1] == 2).all())

    def test_near_endpoint_polynomial_complement_and_large_vocab_fp64_intervals(
        self,
    ) -> None:
        # 1. Near-t=1 small complement in fp32 with div_free=1.0
        # (PolynomialConvexScheduler(0.125), u = 1 - 2^-23, h = 2^-24):
        # must preserve 1 - kappa_t via -expm1(n * log(u)) so token 1 gets
        # ~63.21% mass and token 2 stays near 0 (not 100% token 2 from inf/inf).
        u = 1.0 - 2.0**-23
        h = 2.0**-24
        a_true = (0.125 * (u**-0.875)) / (-math.expm1(0.125 * math.log(u))) * 2.0
        b_true = (0.125 * (u**-0.875)) / (u**0.125)
        lam_true = a_true + b_true * 0.5
        pj_true = -math.expm1(-h * lam_true)
        exp_tok1 = pj_true * (a_true / lam_true)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(920)
            s_poly = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=3),
                path=MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(0.125)
                ),
                vocabulary_size=3,
                source_distribution_p=torch.tensor([0.5, 0.0, 0.5]),
            )
            mid = s_poly.sample(
                x_init=torch.zeros((65536, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([u, u + h, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )[1].squeeze(-1)
            counts = torch.bincount(mid, minlength=3).double() / 65536
            self.assertAlmostEqual(counts[1].item(), exp_tok1, delta=0.015)
            self.assertLess(counts[2].item(), 1e-3)

        # 2. K=65536 small positive tokens (2^-25) beside large endpoints must
        # keep strictly positive interval widths in float64 cumulative tables so
        # all residue classes remain reachable with default float32 categorical.
        k_mid = 65536
        p_large = torch.full((k_mid + 2,), 2.0**-25, dtype=torch.float32)
        p_large[0] = 0.75 - k_mid * (2.0**-25)
        p_large[-1] = 0.25
        # Deterministic check: float64 prefix/suffix tables have 0 zero-width intervals.
        p_f64 = p_large.double()
        pref_f64 = torch.cumsum(p_f64, dim=0)
        suff_f64 = torch.cumsum(p_f64.flip(0), dim=0)
        self.assertEqual(int((pref_f64[1:-1] == pref_f64[:-2]).sum().item()), 0)
        self.assertEqual(int((suff_f64[1:-1] == suff_f64[:-2]).sum().item()), 0)

        # Deterministic check: solver uses float64 for both CDF tables and
        # within-side searchsorted draws even when dtype_categorical=float32.
        class _SearchsortedDtypeObserver(TorchFunctionMode):
            def __init__(self) -> None:
                self.dtypes: list[torch.dtype] = []

            def __torch_function__(
                self, func: Any, types: Any, args: Any = (), kwargs: Any = None
            ) -> Any:
                if func is torch.searchsorted and len(args) >= 2:
                    self.dtypes.append(args[0].dtype)
                    self.dtypes.append(args[1].dtype)
                return func(*args, **(kwargs or {}))

        with torch.random.fork_rng(devices=[]), _SearchsortedDtypeObserver() as ss_obs:
            torch.default_generator.manual_seed(921)
            s_small = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=2, vocab_size=3),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=3,
                source_distribution_p=torch.tensor(
                    [0.2, 0.3, 0.5], dtype=torch.float32
                ),
            )
            s_small.sample(
                x_init=torch.zeros((8, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                dtype_categorical=torch.float32,
                time_grid=torch.tensor([0.25, 0.75, 1.0]),
            )
        self.assertTrue(ss_obs.dtypes)
        self.assertEqual(set(ss_obs.dtypes), {torch.float64})

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(921)
                s_large = MixtureDiscreteEulerSolver(
                    model=_ConstantTargetModel(
                        target_token=k_mid + 1, vocab_size=k_mid + 2
                    ),
                    path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                    vocabulary_size=k_mid + 2,
                    source_distribution_p=p_large,
                )
                # Chunk 32768 draws as 64 x 512 so peak test VRAM stays ~256 MiB
                # instead of 8 GiB for p_1t at V=65538.
                residue_counts = torch.zeros(4, dtype=torch.long, device=dev)
                x_chunk = torch.full((512, 1), k_mid + 1, dtype=torch.long, device=dev)
                grid_chunk = torch.tensor([0.25, 0.75, 1.0])
                for _ in range(64):
                    y_mid = s_large.sample(
                        x_init=x_chunk,
                        step_size=None,
                        div_free=20.0,
                        time_grid=grid_chunk,
                        return_intermediates=True,
                    )[1].squeeze(-1)
                    interior = y_mid[(y_mid >= 1) & (y_mid <= k_mid)]
                    if interior.numel() > 0:
                        residue_counts += torch.bincount(interior % 4, minlength=4)
                self.assertTrue(
                    (residue_counts > 0).all(),
                    msg=f"residues={residue_counts.tolist()}",
                )

    def test_inf_base_rate_tiny_time_overflow_and_cuda_zero_sync(
        self,
    ) -> None:
        # 1. When sigma_t underflows to 0 on a non-final step while d_alpha_t > 0,
        # lam_1 == +inf must select x_1 (ratio 1.0), NOT fall through to random
        # source noise via inf / inf == NaN.
        class _UnderflowComplementScheduler(ConvexScheduler):
            def __call__(self, t: Tensor) -> SchedulerOutput:
                alpha_t = 1.0 - (1.0 - t) ** 4
                return SchedulerOutput(
                    alpha_t=alpha_t,
                    sigma_t=1.0 - alpha_t,
                    d_alpha_t=4.0 * (1.0 - t) ** 3,
                    d_sigma_t=-4.0 * (1.0 - t) ** 3,
                )

            def kappa_inverse(self, kappa: Tensor) -> Tensor:
                return 1.0 - (1.0 - kappa) ** 0.25

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(930)
            s_inf = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=5),
                path=MixtureDiscreteProbPath(scheduler=_UnderflowComplementScheduler()),
                vocabulary_size=5,
                source_distribution_p=torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
            )
            # At t=0.99 in fp32, (1 - 0.99)^4 = 1e-8 so 1 - alpha_t rounds to 0.0
            # while d_alpha_t = 4e-6 > 0 -> base_rate = +inf.
            out_inf = s_inf.sample(
                x_init=torch.zeros((100, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([0.99, 0.995, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
            self.assertTrue((out_inf[1] == 1).all())

        # 2. Near-zero fp32 time (t=1e-39) with point-mass p0=[1, 0] and x_init=0:
        # b_coef must divide in rate_dtype (float64) and guard other_mass == 0 so
        # inf * 0 does not poison intensity to NaN (expected jump prob ~0.39347).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(934)
            s_tiny = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            tiny_traj = s_tiny.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor([1e-39, 0.25, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )
            jump_frac = (tiny_traj[1] == 1).float().mean().item()
            self.assertAlmostEqual(jump_frac, -math.expm1(-0.25 * 2.0), delta=0.015)

        # 2b. High-degree PolynomialConvexScheduler(16) at t=2^-10 in fp32 where
        # k_t = t^16 underflows to 0.0: must NOT trigger entrance branch and must
        # evaluate d_k_t / k_t = n / t directly (analytic jump prob 1 - exp(-1)).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(935)
            t0_p = 2.0**-10
            s_poly16 = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(16.0)),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            p16_traj = s_poly16.sample(
                x_init=torch.ones((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor(
                    [t0_p, t0_p + t0_p / 16.0, 1.0], dtype=torch.float32
                ),
                return_intermediates=True,
            )
            jump_p16 = (p16_traj[1] == 0).float().mean().item()
            self.assertAlmostEqual(jump_p16, -math.expm1(-1.0), delta=0.015)

        # 2c. Custom ConvexScheduler returning direct sigma_t = (1 - t)^4 (not
        # 1 - alpha_t): div_free=0 must use sigma_t (analytic 1 - exp(-2) ≈ 0.8647,
        # not 1.0 from fp32 complement underflow).
        class _DirectQuarticScheduler(ConvexScheduler):
            def __call__(self, t: Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    alpha_t=1.0 - (1.0 - t) ** 4,
                    sigma_t=(1.0 - t) ** 4,
                    d_alpha_t=4.0 * (1.0 - t) ** 3,
                    d_sigma_t=-4.0 * (1.0 - t) ** 3,
                )

            def kappa_inverse(self, kappa: Tensor) -> Tensor:
                return 1.0 - (1.0 - kappa) ** 0.25

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(936)
            s_q = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=5),
                path=MixtureDiscreteProbPath(scheduler=_DirectQuarticScheduler()),
                vocabulary_size=5,
                source_distribution_p=torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
            )
            q_mid = s_q.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor([0.99, 0.995, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )[1]
            self.assertAlmostEqual(
                (q_mid == 1).double().mean().item(), -math.expm1(-2.0), delta=0.015
            )

        # 2d. Extreme div_free rates:
        # - 2e38 (float32 a_coef overflow -> 2/3 via float64)
        # - 7e307 (float64 sum lam_1 + lam_0 overflow -> 2/3 via max_rate scaling)
        # - 1e300 with point-mass p0=[1, 0] (other_mass == 0 mask -> 1.0, not NaN/0.0)
        # - int8(127) callback (promoted before 1 + div_free -> 100% jumps, not 0%)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(937)
            s_ext = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=3),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=3,
                source_distribution_p=torch.tensor([0.5, 0.0, 0.5]),
            )
            for c_val in (2e38, 7e307, 9e307):
                with self.subTest(extreme_div_free=c_val):
                    mid_ext = s_ext.sample(
                        x_init=torch.zeros((32768, 1), dtype=torch.long),
                        step_size=None,
                        div_free=c_val,
                        time_grid=torch.tensor([0.5, 0.75, 1.0], dtype=torch.float32),
                        return_intermediates=True,
                    )[1]
                    self.assertAlmostEqual(
                        (mid_ext == 1).double().mean().item(), 2.0 / 3.0, delta=0.015
                    )

            s_mask = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            mid_mask = s_mask.sample(
                x_init=torch.zeros((4096, 1), dtype=torch.long),
                step_size=None,
                div_free=1e300,
                time_grid=torch.tensor([1e-9, 0.25, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )[1]
            self.assertTrue((mid_mask == 1).all())

            mid_i8 = s_mask.sample(
                x_init=torch.zeros((4096, 1), dtype=torch.long),
                step_size=None,
                div_free=lambda t: torch.full_like(t, 127, dtype=torch.int8),
                time_grid=torch.tensor([0.5, 0.75, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )[1]
            self.assertTrue((mid_i8 == 1).all())

        # 2e. Entrance mixture gate uses explicit cdf_dtype (not global default dtype):
        # Poly(4) on [0, 1/16, 1] has k_next = 1/65536; BF16 default dtype must NOT
        # bias the gate draw into ~140 target hits out of 65536.
        prev_default = torch.get_default_dtype()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(311)
                s_ent = MixtureDiscreteEulerSolver(
                    model=_ConstantTargetModel(target_token=1, vocab_size=3),
                    path=MixtureDiscreteProbPath(
                        scheduler=PolynomialConvexScheduler(4.0)
                    ),
                    vocabulary_size=3,
                    source_distribution_p=torch.tensor(
                        [1.0, 0.0, 0.0], dtype=torch.float32
                    ),
                )
                grid_ent = torch.tensor([0.0, 1.0 / 16.0, 1.0], dtype=torch.float32)
                x0_ent = torch.zeros((65536, 1), dtype=torch.long)
                torch.set_default_dtype(torch.bfloat16)
                ent_mid = s_ent.sample(
                    x_init=x0_ent,
                    step_size=None,
                    div_free=1.0,
                    dtype_categorical=torch.float32,
                    time_grid=grid_ent,
                    return_intermediates=True,
                )[1]
                self.assertLess(int((ent_mid == 1).sum().item()), 15)
        finally:
            torch.set_default_dtype(prev_default)

        # 2f. step_size validation accepts NumPy real scalars (float16/float32/float64)
        # and rejects non-positive/NaN/inf/bool with ValueError; float64 fixed-step
        # grid (0.03, 0.15, 0.3) trims rounding overshoot cleanly.
        import numpy as np

        s_step = MixtureDiscreteEulerSolver(
            model=_ConstantTargetModel(target_token=1, vocab_size=3),
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=torch.tensor([0.5, 0.25, 0.25]),
        )
        for bad_step in (-0.1, 0.0, float("nan"), float("inf")):
            with self.subTest(bad_step=bad_step), self.assertRaises(ValueError):
                s_step.sample(
                    x_init=torch.zeros((4, 1), dtype=torch.long),
                    step_size=bad_step,
                    div_free=0.0,
                )
        for bad_step_type in (True, "0.5", torch.tensor(True), np.array(True)):
            with self.subTest(bad_step_type=repr(bad_step_type)), self.assertRaises(
                TypeError
            ):
                s_step.sample(
                    x_init=torch.zeros((4, 1), dtype=torch.long),
                    step_size=bad_step_type,  # type: ignore[arg-type]
                    div_free=0.0,
                )
        for np_step in (
            np.float16(0.25),
            np.float32(0.25),
            np.float64(0.25),
            np.array(0.25),
            torch.tensor(0.25, dtype=torch.float32),
            torch.tensor(0.25, dtype=torch.float64),
        ):
            with self.subTest(np_step=repr(np_step)):
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(938)
                    out_np = s_step.sample(
                        x_init=torch.zeros((4, 1), dtype=torch.long),
                        step_size=np_step,  # type: ignore[arg-type]
                        div_free=0.0,
                    )
                self.assertTrue((out_np == 1).all())

        # 2g. SOL-7 validation: 0-D x_init -> ValueError; non-scalar / NaN /
        # negative / inf div_free (constant or callable) -> ValueError; bool or
        # non-real div_free -> TypeError; lambda t: 0.0 without source_distribution_p
        # succeeds while lambda t: 1.0 raises AssertionError BEFORE any model call.
        model_calls = 0

        class _CountingTargetModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                nonlocal model_calls
                model_calls += 1
                p = torch.zeros(*x.shape, 3, device=x.device, dtype=torch.float32)
                p[..., 1] = 1.0
                return p

        s_cnt = MixtureDiscreteEulerSolver(
            model=_CountingTargetModel(),
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=torch.tensor([0.5, 0.25, 0.25]),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(940)
            with self.assertRaises(ValueError):
                s_cnt.sample(x_init=torch.tensor(0, dtype=torch.long), step_size=0.5)
            for bad_df_val in (
                -1.0,
                float("nan"),
                float("inf"),
                torch.tensor([1.0, 2.0]),
                torch.tensor(-0.5),
                torch.tensor(float("nan")),
            ):
                with self.subTest(bad_div_free_val=repr(bad_df_val)):
                    with self.assertRaises(ValueError):
                        s_cnt.sample(
                            x_init=torch.zeros((4, 1), dtype=torch.long),
                            step_size=None,
                            div_free=bad_df_val,  # type: ignore[arg-type]
                            time_grid=torch.tensor([0.0, 0.5, 1.0]),
                        )
                    with self.assertRaises(ValueError):
                        s_cnt.sample(
                            x_init=torch.zeros((4, 1), dtype=torch.long),
                            step_size=None,
                            div_free=lambda t, _v=bad_df_val: _v,  # type: ignore[arg-type,misc]
                            time_grid=torch.tensor([0.0, 0.5, 1.0]),
                        )
            for bad_df_type in (True, False, torch.tensor(True), 1 + 0j, "0.5"):
                with self.subTest(bad_div_free_type=repr(bad_df_type)):
                    with self.assertRaises(TypeError):
                        s_cnt.sample(
                            x_init=torch.zeros((4, 1), dtype=torch.long),
                            step_size=None,
                            div_free=bad_df_type,  # type: ignore[arg-type]
                            time_grid=torch.tensor([0.0, 0.5, 1.0]),
                        )
                    with self.assertRaises(TypeError):
                        s_cnt.sample(
                            x_init=torch.zeros((4, 1), dtype=torch.long),
                            step_size=None,
                            div_free=lambda t, _v=bad_df_type: _v,  # type: ignore[arg-type,misc]
                            time_grid=torch.tensor([0.0, 0.5, 1.0]),
                        )
            self.assertEqual(model_calls, 0)

            s_no_src = MixtureDiscreteEulerSolver(
                model=_CountingTargetModel(),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=3,
                source_distribution_p=None,
            )
            with self.assertRaises(AssertionError):
                s_no_src.sample(
                    x_init=torch.zeros((4, 1), dtype=torch.long),
                    step_size=None,
                    div_free=lambda t: 1.0,
                    time_grid=torch.tensor([0.0, 0.5, 1.0]),
                )
            self.assertEqual(model_calls, 0)
            out_zero_fn = s_no_src.sample(
                x_init=torch.zeros((4, 1), dtype=torch.long),
                step_size=None,
                div_free=lambda t: 0.0,
                time_grid=torch.tensor([0.0, 0.5, 1.0]),
            )
            self.assertTrue((out_zero_fn == 1).all())

        # 2h. Dimensionless jump hazard regressions:
        # - CondOT subnormal t=2^-1025, h=4*t, c=0.25 (h / t = 4 -> hazard = 1.0,
        #   jump prob 63.21%, must not overflow 1/t before multiplying by h/c);
        # - Poly(1/64) at fp32 t=2^-140, h=2^-136, c=1.0 (base_rate stays float64 ->
        #   13.12%, not 100% from fp32 overflow);
        # - Poly(16) at fp32 t=2^-11, h=0.25, c=2^163 (base_rate stays float64 ->
        #   63.21%, not 0% from fp32 underflow).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(941)
            t_sub = 2.0**-1025
            s_sub = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            sub_mid = s_sub.sample(
                x_init=torch.ones((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=0.25,
                time_grid=torch.tensor([t_sub, 5.0 * t_sub, 1.0], dtype=torch.float64),
                return_intermediates=True,
            )[1]
            self.assertAlmostEqual(
                (sub_mid == 0).double().mean().item(), -math.expm1(-1.0), delta=0.015
            )

            s_p_low = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(1.0 / 64.0)
                ),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            t_low, h_low = 2.0**-140, 2.0**-136
            low_mid = s_p_low.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=1.0,
                time_grid=torch.tensor(
                    [t_low, t_low + h_low, 1.0], dtype=torch.float32
                ),
                return_intermediates=True,
            )[1]
            exp_low = -math.expm1(
                -h_low
                * 2.0
                * (1.0 / 64.0)
                * (t_low ** (1.0 / 64.0 - 1.0))
                / (-math.expm1((1.0 / 64.0) * math.log(t_low)))
            )
            self.assertAlmostEqual(
                (low_mid == 1).double().mean().item(), exp_low, delta=0.015
            )
            # Also verify div_free == 0 fast path preserves float64 hazard on Poly(1/64).
            low_mid_zero = s_p_low.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=0.0,
                time_grid=torch.tensor(
                    [t_low, t_low + h_low, 1.0], dtype=torch.float32
                ),
                return_intermediates=True,
            )[1]
            exp_low_zero = -math.expm1(
                -h_low
                * (1.0 / 64.0)
                * (t_low ** (1.0 / 64.0 - 1.0))
                / (-math.expm1((1.0 / 64.0) * math.log(t_low)))
            )
            self.assertAlmostEqual(
                (low_mid_zero == 1).double().mean().item(), exp_low_zero, delta=0.015
            )

            s_p_hi = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=1, vocab_size=2),
                path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(16.0)),
                vocabulary_size=2,
                source_distribution_p=torch.tensor([1.0, 0.0]),
            )
            t_hi = 2.0**-11
            hi_mid = s_p_hi.sample(
                x_init=torch.zeros((32768, 1), dtype=torch.long),
                step_size=None,
                div_free=2.0**163,
                time_grid=torch.tensor([t_hi, t_hi + 0.25, 1.0], dtype=torch.float32),
                return_intermediates=True,
            )[1]
            self.assertAlmostEqual(
                (hi_mid == 1).double().mean().item(), -math.expm1(-1.0), delta=0.015
            )

        seen_t: list[float] = []

        class _TimeRecordingModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                seen_t.append(float(t[0].item()))
                p = torch.zeros(*x.shape, 3, device=x.device, dtype=torch.float32)
                p[..., 1] = 1.0
                return p

        s_f64 = MixtureDiscreteEulerSolver(
            model=_TimeRecordingModel(),
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=3,
            source_distribution_p=torch.tensor([0.5, 0.25, 0.25]),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(939)
            traj_f64 = s_f64.sample(
                x_init=torch.zeros((4, 1), dtype=torch.long),
                step_size=0.03,
                div_free=1.0,
                time_grid=torch.tensor([0.03, 0.15, 0.3], dtype=torch.float64),
                return_intermediates=True,
            )
        self.assertEqual(traj_f64.shape, (3, 4, 1))
        self.assertEqual(len(seen_t), 9)
        self.assertLess(seen_t[-1], 0.3)
        self.assertTrue(
            all(seen_t[j] < seen_t[j + 1] for j in range(len(seen_t) - 1)),
            msg=f"Non-monotonic times: {seen_t}",
        )

        # 3. Scalar-only custom ConvexScheduler (rejecting multi-element t) still
        # works because vectorized precompute runs only on exact built-in classes.
        class _SingleElementOnlyScheduler(CondOTScheduler):
            def __call__(self, t: Tensor) -> SchedulerOutput:
                if t.numel() != 1:
                    raise ValueError("Only 1-element t supported.")
                return super().__call__(t)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(932)
            s_single = MixtureDiscreteEulerSolver(
                model=_ConstantTargetModel(target_token=2, vocab_size=3),
                path=MixtureDiscreteProbPath(scheduler=_SingleElementOnlyScheduler()),
                vocabulary_size=3,
                source_distribution_p=torch.tensor([0.5, 0.5, 0.0]),
            )
            out_single = s_single.sample(
                x_init=torch.zeros((8, 1), dtype=torch.long),
                step_size=0.25,
                div_free=1.0,
                time_grid=torch.tensor([0.0, 1.0]),
            )
            self.assertTrue((out_single == 2).all())

        # 5. CUDA div_free > 0 loop must execute with ZERO GPU-CPU host syncs
        # across both t_init == 0.0 (entrance step) and interior grids.
        if torch.cuda.is_available():
            device = torch.device("cuda")
            dev_idx = torch.cuda.current_device()

            class _SyncArmedModel(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())
                    self.probs = torch.full(
                        (4, 32, 64), 1.0 / 64.0, device=device, dtype=torch.float32
                    )
                    self.arm = False

                def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                    if self.arm:
                        torch.cuda.set_sync_debug_mode("error")
                    return self.probs

            m_sync = _SyncArmedModel()
            s_sync = MixtureDiscreteEulerSolver(
                model=m_sync,
                path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
                vocabulary_size=64,
                source_distribution_p=torch.full((64,), 1.0 / 64.0),
            )
            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                for grid in (
                    torch.tensor([0.0, 1.0]),
                    torch.tensor([0.2, 1.0]),
                ):
                    with self.subTest(cuda_sync_grid=grid.tolist()):
                        torch.cuda.set_sync_debug_mode(0)
                        torch.cuda.synchronize()
                        m_sync.arm = True
                        with torch.random.fork_rng(devices=[dev_idx]):
                            torch.cuda.manual_seed(933)
                            out_sync = s_sync.sample(
                                x_init=torch.zeros(
                                    (4, 32), dtype=torch.long, device=device
                                ),
                                step_size=0.1,
                                div_free=1.0,
                                time_grid=grid,
                                verbose=False,
                            )
                        torch.cuda.set_sync_debug_mode(0)
                        torch.cuda.synchronize()
                        self.assertEqual(out_sync.shape, (4, 32))
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_positive_div_free_avoids_vocab_rate_buffers(self) -> None:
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

            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                return self.probs

        model = _UniformProbModel()
        source_p = torch.full((vocab,), 1.0 / vocab, dtype=torch.float32)
        solver = MixtureDiscreteEulerSolver(
            model=model,
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()),
            vocabulary_size=vocab,
            source_distribution_p=source_p,
        )
        x_init = torch.zeros((batch, seq_len), dtype=torch.long, device=device)
        p_1t_bytes = model.probs.numel() * model.probs.element_size()

        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.random.fork_rng(devices=[dev_idx]):
            torch.cuda.manual_seed(902)
            out = solver.sample(
                x_init=x_init,
                step_size=0.25,
                div_free=1.0,
                time_grid=torch.tensor([0.25, 1.0]),
                return_intermediates=False,
                verbose=False,
            )
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

        self.assertEqual(out.shape, (batch, seq_len))
        self.assertEqual(out.device.type, "cuda")
        # Baseline F.one_hot + u allocates >= 5x p_1t_bytes; O(1) inverse-CDF uses
        # only torch.multinomial's ~1x CDF buffer plus O(B*L + V) (< 1.5x p_1t_bytes).
        self.assertLess(peak_delta, int(1.5 * p_1t_bytes))


if __name__ == "__main__":
    unittest.main()
