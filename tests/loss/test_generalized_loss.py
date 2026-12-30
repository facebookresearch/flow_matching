# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Any, List, Tuple

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode


def _assert_same_values(a: torch.Tensor, b: torch.Tensor) -> None:
    # Exact values with NaN positions; the sign of a zero may differ between paths.
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0, equal_nan=True)


class _ExpInputObserver(TorchFunctionMode):
    """Records input shapes passed to torch.exp / Tensor.exp."""

    def __init__(self) -> None:
        self.shapes: List[Tuple[int, ...]] = []

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        if func in (torch.exp, torch.Tensor.exp) and args:
            self.shapes.append(tuple(args[0].shape))
        return func(*args, **(kwargs or {}))


def _scalar_generalized_kl_oracle(
    logits_row: List[float], x1_val: int, xt_val: int, k_t: float, dk_t: float
) -> Tuple[float, List[float]]:
    """Independent scalar math oracle for MixturePathGeneralizedKL."""
    max_l = max(logits_row)
    exps = [math.exp(v - max_l) for v in logits_row]
    z = sum(exps)
    probs = [e / z for e in exps]
    log_probs = [v - max_l - math.log(z) for v in logits_row]

    jump_coeff = dk_t / (1.0 - k_t)
    delta = 1.0 if xt_val == x1_val else 0.0
    loss_val = -jump_coeff * (probs[xt_val] - delta + (1.0 - delta) * log_probs[x1_val])

    grads = []
    for j, p_j in enumerate(probs):
        d_p_xt = probs[xt_val] * ((1.0 if j == xt_val else 0.0) - p_j)
        d_log_x1 = (1.0 if j == x1_val else 0.0) - p_j
        grads.append(-jump_coeff * (d_p_xt + (1.0 - delta) * d_log_x1))
    return loss_val, grads


class TestMixturePathGeneralizedKL(unittest.TestCase):
    def test_matches_independent_scalar_oracle_values_and_gradients(self) -> None:
        schedulers = [
            ("cond_ot", CondOTScheduler(), lambda t: (t, 1.0)),
            ("poly_2", PolynomialConvexScheduler(n=2.0), lambda t: (t**2, 2.0 * t)),
            (
                "poly_3",
                PolynomialConvexScheduler(n=3.0),
                lambda t: (t**3, 3.0 * t**2),
            ),
        ]
        shapes = [(3, 4), (2, 2, 3)]
        vocab = 5
        for sched_name, scheduler, coeff_fn in schedulers:
            path = MixtureDiscreteProbPath(scheduler=scheduler)
            for shape in shapes:
                for reduction in ("none", "mean", "sum"):
                    for dtype in (torch.float32, torch.float64):
                        with self.subTest(
                            scheduler=sched_name,
                            shape=shape,
                            reduction=reduction,
                            dtype=dtype,
                        ):
                            with torch.random.fork_rng(devices=[]):
                                torch.default_generator.manual_seed(17)
                                logits_data = torch.randn(*shape, vocab, dtype=dtype)
                                x_1 = torch.randint(0, vocab, shape)
                                x_t = torch.randint(0, vocab, shape)
                                # Force both aligned and unaligned coordinates.
                                x_t.reshape(-1)[0] = x_1.reshape(-1)[0]
                                x_t.reshape(-1)[-1] = (x_1.reshape(-1)[-1] + 1) % vocab
                                t = torch.linspace(0.15, 0.85, shape[0], dtype=dtype)

                            logits = logits_data.clone().requires_grad_(True)
                            loss_fn = MixturePathGeneralizedKL(
                                path=path, reduction=reduction
                            )
                            actual = loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)

                            # Compute independent scalar oracle element-by-element.
                            n_elem = x_1.numel()
                            per_batch = n_elem // shape[0]
                            flat_logits = logits_data.reshape(n_elem, vocab).tolist()
                            flat_x1 = x_1.reshape(-1).tolist()
                            flat_xt = x_t.reshape(-1).tolist()
                            t_list = t.tolist()

                            expected_losses = []
                            expected_grads = []
                            for idx in range(n_elem):
                                b_idx = idx // per_batch
                                k_t, dk_t = coeff_fn(t_list[b_idx])
                                l_val, g_row = _scalar_generalized_kl_oracle(
                                    flat_logits[idx],
                                    flat_x1[idx],
                                    flat_xt[idx],
                                    k_t,
                                    dk_t,
                                )
                                expected_losses.append(l_val)
                                expected_grads.append(g_row)

                            expected_elem = torch.tensor(
                                expected_losses, dtype=dtype
                            ).reshape(shape)
                            expected_grad = torch.tensor(
                                expected_grads, dtype=dtype
                            ).reshape(*shape, vocab)

                            tol = 1e-5 if dtype == torch.float32 else 1e-11
                            if reduction == "none":
                                self.assertEqual(actual.shape, shape)
                                torch.testing.assert_close(
                                    actual, expected_elem, rtol=tol, atol=tol
                                )
                                (grad,) = torch.autograd.grad(actual.sum(), logits)
                                torch.testing.assert_close(
                                    grad, expected_grad, rtol=tol, atol=tol
                                )
                            elif reduction == "sum":
                                self.assertEqual(actual.shape, torch.Size([]))
                                torch.testing.assert_close(
                                    actual, expected_elem.sum(), rtol=tol, atol=tol
                                )
                                (grad,) = torch.autograd.grad(actual, logits)
                                torch.testing.assert_close(
                                    grad, expected_grad, rtol=tol, atol=tol
                                )
                            else:
                                self.assertEqual(actual.shape, torch.Size([]))
                                torch.testing.assert_close(
                                    actual, expected_elem.mean(), rtol=tol, atol=tol
                                )
                                (grad,) = torch.autograd.grad(actual, logits)
                                torch.testing.assert_close(
                                    grad,
                                    expected_grad / n_elem,
                                    rtol=tol,
                                    atol=tol,
                                )

    def test_non_negativity_and_near_zero_for_one_hot_target(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        vocab = 6
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(99)
            logits = torch.randn(4, 8, vocab, dtype=torch.float64)
            x_1 = torch.randint(0, vocab, (4, 8))
            x_t = torch.randint(0, vocab, (4, 8))
            t = torch.tensor([0.1, 0.3, 0.6, 0.9], dtype=torch.float64)

        # Generalized KL is always >= 0 for every coordinate (Bregman non-negativity).
        losses = loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)
        self.assertTrue((losses >= -1e-12).all())

        # Placing probability ~1 on x_1 achieves the exact minimum loss of 0.
        perfect_logits = torch.full((4, 8, vocab), -40.0, dtype=torch.float64)
        perfect_logits.scatter_(-1, x_1.unsqueeze(-1), 40.0)
        perfect_loss = loss_fn(logits=perfect_logits, x_1=x_1, x_t=x_t, t=t)
        torch.testing.assert_close(
            perfect_loss, torch.zeros_like(perfect_loss), rtol=0.0, atol=1e-12
        )

    def test_invalid_reduction_raises(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="invalid")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            logits = torch.randn(2, 3, 4)
            x_1 = torch.randint(0, 4, (2, 3))
            x_t = torch.randint(0, 4, (2, 3))
        t = torch.tensor([0.2, 0.7])
        with self.assertRaises(ValueError):
            loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)

        # Non-1D or batch-mismatched t must fail loudly instead of broadcasting,
        # while shared 0-D and (1,) times remain supported and match (batch,) t.
        valid_loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")
        for bad_t in (
            torch.tensor([[0.2], [0.7]]),
            torch.tensor([0.2, 0.5, 0.7]),
        ):
            with self.subTest(bad_t_shape=tuple(bad_t.shape)), self.assertRaises(
                ValueError
            ):
                valid_loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=bad_t)

        batch_shared_loss = valid_loss_fn(
            logits=logits, x_1=x_1, x_t=x_t, t=torch.tensor([0.5, 0.5])
        )
        for shared_t in (torch.tensor(0.5), torch.tensor([0.5])):
            with self.subTest(shared_t_shape=tuple(shared_t.shape)):
                shared_loss = valid_loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=shared_t)
                torch.testing.assert_close(
                    shared_loss, batch_shared_loss, rtol=0.0, atol=0.0
                )

        # Scalar 0-D x_1 must fail loudly with ValueError.
        with self.assertRaises(ValueError):
            valid_loss_fn(
                logits=torch.zeros(4),
                x_1=torch.tensor(1),
                x_t=torch.tensor(2),
                t=torch.tensor(0.5),
            )

        # Mixed-precision fp32 logits + fp16 t with zero-copy
        # .expand(1 if t.ndim == 0 else t.shape[0], *x_1_shape[1:]) must match
        # the repeat-based parent gradient bitwise (no reduction-order drift).
        sum_loss_fn = MixturePathGeneralizedKL(path=path, reduction="sum")
        mp_logits = torch.tensor([[[0.0, 1.0], [2.0, 3.0]]], dtype=torch.float32)
        mp_x1 = torch.tensor([[0, 0]], dtype=torch.long)
        mp_xt = torch.tensor([[0, 1]], dtype=torch.long)
        mp_t = torch.tensor([0.5], dtype=torch.float16, requires_grad=True)
        mp_loss = sum_loss_fn(logits=mp_logits, x_1=mp_x1, x_t=mp_xt, t=mp_t)
        (g_mp_t,) = torch.autograd.grad(mp_loss, mp_t)

        mp_t_ref = torch.tensor([0.5], dtype=torch.float16, requires_grad=True)
        log_p_ref = torch.log_softmax(mp_logits, dim=-1)
        p_xt_ref = torch.gather(torch.exp(log_p_ref), -1, mp_xt.unsqueeze(-1)).view(
            1, 2
        )
        log_x1_ref = torch.gather(log_p_ref, -1, mp_x1.unsqueeze(-1)).view(1, 2)
        jc_ref = (1.0 / (1.0 - mp_t_ref)).unsqueeze(-1).repeat(1, 2)
        loss_ref = (
            -jc_ref
            * (
                p_xt_ref
                - (mp_xt == mp_x1).to(torch.float32)
                + torch.where(mp_xt != mp_x1, log_x1_ref, torch.zeros_like(log_x1_ref))
            )
        ).sum()
        (g_mp_t_ref,) = torch.autograd.grad(loss_ref, mp_t_ref)
        torch.testing.assert_close(mp_loss, loss_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(g_mp_t, g_mp_t_ref, rtol=1e-3, atol=5e-3)

        # Shared 0-D and (1,) mixed-precision t.grad must also match repeat-based parent.
        sh_logits = torch.tensor([0.0, 1.0], dtype=torch.float32).expand(2, 2, 2)
        sh_x1 = torch.zeros(2, 2, dtype=torch.long)
        sh_xt = torch.tensor([[1, 1], [0, 0]], dtype=torch.long)
        for sh_shape in ((), (1,)):
            with self.subTest(shared_mp_t_shape=sh_shape):
                st = torch.full(sh_shape, 0.5, dtype=torch.float16, requires_grad=True)
                sl = sum_loss_fn(logits=sh_logits, x_1=sh_x1, x_t=sh_xt, t=st)
                (g_st,) = torch.autograd.grad(sl, st)

                st_ref = torch.full(
                    sh_shape, 0.5, dtype=torch.float16, requires_grad=True
                )
                lp = torch.log_softmax(sh_logits, dim=-1)
                pxt = torch.gather(torch.exp(lp), -1, sh_xt.unsqueeze(-1)).view(2, 2)
                lx1 = torch.gather(lp, -1, sh_x1.unsqueeze(-1)).view(2, 2)
                jc = (1.0 / (1.0 - st_ref))[(...,) + (None,)].repeat(1, 2)
                sl_ref = (
                    -jc
                    * (
                        pxt
                        - (sh_xt == sh_x1).to(torch.float32)
                        + torch.where(sh_xt != sh_x1, lx1, torch.zeros_like(lx1))
                    )
                ).sum()
                (g_st_ref,) = torch.autograd.grad(sl_ref, st_ref)
                torch.testing.assert_close(sl, sl_ref, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(g_st, g_st_ref, rtol=0.0, atol=0.0)

    def test_avoids_full_vocab_exp_and_supports_1d_through_3d_shapes(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        vocab = 64
        for shape in ((4,), (4, 8), (2, 3, 4)):
            for reduction in ("none", "mean", "sum"):
                with self.subTest(shape=shape, reduction=reduction):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(211)
                        logits_data = torch.randn(*shape, vocab, dtype=torch.float64)
                        x_1 = torch.randint(0, vocab, shape)
                        x_t = torch.randint(0, vocab, shape)
                        t = torch.linspace(0.15, 0.85, shape[0], dtype=torch.float64)

                    logits = logits_data.clone().requires_grad_(True)
                    loss_fn = MixturePathGeneralizedKL(path=path, reduction=reduction)
                    with _ExpInputObserver() as obs:
                        actual = loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)

                    self.assertLessEqual(len(obs.shapes), 1)
                    for sh in obs.shapes:
                        self.assertEqual(math.prod(sh), x_1.numel())

                    # Compare against unreduced explicit reference over full vocab.
                    logits_ref = logits_data.clone().requires_grad_(True)
                    log_p = torch.log_softmax(logits_ref, dim=-1)
                    p = torch.exp(log_p)
                    log_p_x1 = torch.gather(log_p, -1, x_1.unsqueeze(-1)).view(*shape)
                    p_xt = torch.gather(p, -1, x_t.unsqueeze(-1)).view(*shape)
                    coeff = (2.0 * t / (1.0 - t**2)).reshape(
                        shape[0], *([1] * (len(shape) - 1))
                    )
                    delta = (x_t == x_1).to(torch.float64)
                    log_term = torch.where(
                        x_t != x_1, log_p_x1, torch.zeros_like(log_p_x1)
                    )
                    expected = -coeff * (p_xt - delta + log_term)
                    if reduction == "mean":
                        expected = expected.mean()
                    elif reduction == "sum":
                        expected = expected.sum()

                    self.assertEqual(actual.shape, expected.shape)
                    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
                    (g_act,) = torch.autograd.grad(actual.sum(), logits)
                    (g_ref,) = torch.autograd.grad(expected.sum(), logits_ref)
                    torch.testing.assert_close(g_act, g_ref, rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_forward_peak_memory_avoids_full_vocab_exp_buffer(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")
        batch, seq_len, vocab = 8, 512, 16384
        with torch.random.fork_rng(devices=[dev_idx]):
            torch.cuda.manual_seed(212)
            logits = torch.randn(
                batch, seq_len, vocab, device=device, dtype=torch.float32
            )
            x_1 = torch.randint(0, vocab, (batch, seq_len), device=device)
            x_t = torch.randint(0, vocab, (batch, seq_len), device=device)
            t = torch.linspace(0.1, 0.9, batch, device=device, dtype=torch.float32)

        logits_bytes = logits.numel() * logits.element_size()
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            loss = loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

        self.assertTrue(torch.isfinite(loss))
        # Baseline exp(log_p_1t) allocates >= 2 * logits_bytes (log_p_1t + p_1t);
        # gathering before exp allocates only log_p_1t (~1 * logits_bytes).
        self.assertLess(peak_delta, int(1.3 * logits_bytes))

    def test_half_precision_returns_fp32_without_overflow_all_reductions(self) -> None:
        """Verify float16/bfloat16 inputs return float32 across mean/sum/none without FP16 overflow."""
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Plain FP16 CondOT sum reduction = 65536 (> FP16 max 65504) must stay exact 65536.0 in FP32.
                kl_sum = MixturePathGeneralizedKL(path=path, reduction="sum")
                logits_sum = torch.zeros(
                    (64, 1024, 2), device=dev, dtype=torch.float16, requires_grad=True
                )
                tok_sum = torch.zeros((64, 1024), device=dev, dtype=torch.long)
                t_sum = torch.full(
                    (64,), 0.5, device=dev, dtype=torch.float16, requires_grad=True
                )
                loss_sum = kl_sum(logits_sum, tok_sum, tok_sum, t_sum)
                self.assertEqual(loss_sum.dtype, torch.float32)
                torch.testing.assert_close(
                    loss_sum,
                    torch.tensor(65536.0, device=dev, dtype=torch.float32),
                    rtol=1e-5,
                    atol=1e-3,
                )
                g_lg, g_t = torch.autograd.grad(loss_sum, (logits_sum, t_sum))
                self.assertEqual(g_lg.dtype, torch.float16)
                self.assertEqual(g_t.dtype, torch.float16)
                torch.testing.assert_close(
                    g_lg[0, 0],
                    torch.tensor([-0.5, 0.5], device=dev, dtype=torch.float16),
                    rtol=1e-3,
                    atol=1e-3,
                )
                self.assertTrue(torch.isfinite(g_t).all())

                # 2. All 3 reductions (mean/sum/none) on >65504 per-token loss return finite float32
                #    across float16 & bfloat16; float64 stays float64.
                for dt, z_val, t_val in (
                    (torch.float16, 50.0, 1.0 - 2.0**-11),
                    (torch.bfloat16, 1024.0, 1.0 - 2.0**-7),
                ):
                    for red in ("mean", "sum", "none"):
                        kl_r = MixturePathGeneralizedKL(path=path, reduction=red)
                        z_hi = torch.tensor(
                            [[[z_val, 0.0]]],
                            device=dev,
                            dtype=dt,
                            requires_grad=True,
                        )
                        x1_hi = torch.tensor([[1]], device=dev, dtype=torch.long)
                        xt_hi = torch.tensor([[0]], device=dev, dtype=torch.long)
                        t_hi = torch.tensor([t_val], device=dev, dtype=dt)
                        out_e = kl_r(z_hi, x1_hi, xt_hi, t_hi)
                        self.assertEqual(out_e.dtype, torch.float32)
                        self.assertTrue(torch.isfinite(out_e).all())
                        self.assertGreater(float(out_e.item()), 100000.0)
                        (gz_hi,) = torch.autograd.grad(out_e.sum(), (z_hi,))
                        self.assertEqual(gz_hi.dtype, dt)
                        self.assertTrue(torch.isfinite(gz_hi).all())

                # Fullgraph compile parity on the 65536 FP16 sum case!
                try:
                    c_sum = torch.compile(
                        lambda lg, x1, xt, tt: kl_sum(lg, x1, xt, tt),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    out_c = c_sum(logits_sum.detach(), tok_sum, tok_sum, t_sum.detach())
                    self.assertEqual(out_c.dtype, torch.float32)
                    torch.testing.assert_close(
                        out_c, loss_sum.detach(), rtol=1e-5, atol=1e-3
                    )
                finally:
                    torch._dynamo.reset()

                # float64 logits or float64 t preserves float64 output dtype across all reductions.
                for lg_dt, t_dt in (
                    (torch.float64, torch.float64),
                    (torch.float16, torch.float64),
                    (torch.float64, torch.float16),
                ):
                    for red in ("mean", "sum", "none"):
                        kl64 = MixturePathGeneralizedKL(path=path, reduction=red)
                        out64 = kl64(
                            torch.zeros((2, 3, 4), device=dev, dtype=lg_dt),
                            torch.zeros((2, 3), device=dev, dtype=torch.long),
                            torch.ones((2, 3), device=dev, dtype=torch.long),
                            torch.full((2,), 0.5, device=dev, dtype=t_dt),
                        )
                        self.assertEqual(out64.dtype, torch.float64)

    def test_one_pass_backward_nonfinite_row_masking_and_peak_memory(self) -> None:
        """Verify merged in-place non-finite row masking matches pure backward bitwise with 0 extra HBM and 0 syncs."""
        from flow_matching.loss.generalized_loss import _kl_bracket_pure

        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        kl_none = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(device=dev, dtype=dt):
                    # 5 rows: [valid unaligned, valid aligned, +inf with g=0, -inf all with g!=0, NaN with g=NaN]
                    lg = torch.tensor(
                        [
                            [[0.2, -0.5, 1.1, -0.3]],
                            [[1.5, -0.2, 0.1, -0.4]],
                            [[float("inf"), 0.0, 0.0, 0.0]],
                            [
                                [
                                    float("-inf"),
                                    float("-inf"),
                                    float("-inf"),
                                    float("-inf"),
                                ]
                            ],
                            [[float("nan"), 0.2, -0.1, 0.3]],
                        ],
                        device=dev,
                        dtype=dt,
                        requires_grad=True,
                    )
                    x1 = torch.tensor(
                        [[0], [1], [0], [1], [2]], device=dev, dtype=torch.long
                    )
                    xt = torch.tensor(
                        [[1], [1], [1], [0], [1]], device=dev, dtype=torch.long
                    )
                    t = torch.full((5,), 0.4, device=dev, dtype=dt)
                    g_out = torch.tensor(
                        [[1.0], [0.5], [0.0], [2.0], [float("nan")]],
                        device=dev,
                        dtype=(
                            torch.float32
                            if dt in (torch.float16, torch.bfloat16)
                            else dt
                        ),
                    )
                    out = kl_none(lg, x1, xt, t)
                    (g_lg,) = torch.autograd.grad(out, (lg,), grad_outputs=(g_out,))
                    # Row 2 (+inf, g=0) -> exact 0.0; rows 3 & 4 (non-finite, g!=0 or NaN) -> all NaN.
                    self.assertTrue(torch.equal(g_lg[2], torch.zeros_like(g_lg[2])))
                    self.assertTrue(torch.isnan(g_lg[3]).all())
                    self.assertTrue(torch.isnan(g_lg[4]).all())
                    # NaN rows keep main's bits: masked_fill_ converts the NaN scalar on
                    # the host (0x7FC0 in bfloat16, where a CUDA cast gives 0x7FFF).
                    # float16 gradients are cast from a float32 buffer, as on main.
                    if dt != torch.float16:
                        bits_dt = {
                            torch.bfloat16: torch.int16,
                            torch.float32: torch.int32,
                            torch.float64: torch.int64,
                        }[dt]
                        nan_bits = torch.full_like(g_lg[3], float("nan")).view(bits_dt)
                        self.assertTrue(torch.equal(g_lg[3].view(bits_dt), nan_bits))
                        self.assertTrue(torch.equal(g_lg[4].view(bits_dt), nan_bits))

                    # Valid rows (0, 1) match pure reference accurately!
                    lg_ref = lg[:2].detach().clone().requires_grad_(True)
                    acc_dt = (
                        torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
                    )
                    out_ref = -(
                        1.0 / (1.0 - t[:2].to(acc_dt).unsqueeze(-1))
                    ) * _kl_bracket_pure(lg_ref, x1[:2], xt[:2], acc_dt)
                    (g_ref,) = torch.autograd.grad(
                        out_ref, (lg_ref,), grad_outputs=(g_out[:2],)
                    )
                    tol = (
                        1e-2
                        if dt == torch.bfloat16
                        else (1e-3 if dt == torch.float16 else 1e-5)
                    )
                    torch.testing.assert_close(g_lg[:2], g_ref, rtol=tol, atol=tol)

            # Forward-over-reverse dual grad_out: must return a valid dual with exact
            # non-zero tangent == primal * arange(3)[:, None] (no where_out error).
            with self.subTest(device=dev, case="forward_over_reverse_dual_grad_out"):
                x_fr = (
                    torch.arange(9.0, device=dev, dtype=torch.float32)
                    .reshape(3, 3)
                    .requires_grad_(True)
                )
                x1_fr = torch.tensor([0, 1, 2], device=dev, dtype=torch.long)
                xt_fr = torch.tensor([0, 0, 1], device=dev, dtype=torch.long)
                t_fr = torch.tensor([0.1, 0.5, 0.75], device=dev, dtype=torch.float32)
                v_fr = kl_none(x_fr, x1_fr, xt_fr, t_fr)
                (g_primal_ref,) = torch.autograd.grad(
                    v_fr,
                    (x_fr,),
                    grad_outputs=(torch.ones(3, device=dev),),
                    retain_graph=True,
                )
                tang_scale = torch.arange(3.0, device=dev, dtype=torch.float32)
                with torch.autograd.forward_ad.dual_level():
                    g_dual = torch.autograd.forward_ad.make_dual(
                        torch.ones(3, device=dev, dtype=torch.float32), tang_scale
                    )
                    (grad_dual,) = torch.autograd.grad(
                        v_fr, (x_fr,), grad_outputs=(g_dual,)
                    )
                    pr_got, tg_got = torch.autograd.forward_ad.unpack_dual(grad_dual)
                self.assertIsNotNone(tg_got)
                assert tg_got is not None
                torch.testing.assert_close(pr_got, g_primal_ref, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(
                    tg_got, g_primal_ref * tang_scale[:, None], rtol=1e-5, atol=1e-6
                )
                self.assertGreater(float(tg_got.abs().max().item()), 0.0)

            # Exactly one full-vocabulary masking pass in backward (no masked_fill_,
            # no out-of-place where): fails if the two-pass form comes back.
            with self.subTest(device=dev, case="one_full_vocab_masking_pass"):

                class _FullVocabOps(TorchDispatchMode):
                    def __init__(self, numel: int) -> None:
                        super().__init__()
                        self.numel = numel
                        self.names: List[str] = []

                    def __torch_dispatch__(
                        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
                    ) -> Any:
                        out = func(*args, **(kwargs or {}))
                        if isinstance(out, torch.Tensor) and out.numel() == self.numel:
                            self.names.append(str(func.__name__))
                        return out

                kl_mean_ops = MixturePathGeneralizedKL(path=path, reduction="mean")
                for dt in (torch.float16, torch.bfloat16, torch.float32):
                    lg_ops = torch.zeros(
                        (2, 3, 257), device=dev, dtype=dt, requires_grad=True
                    )
                    loss_ops = kl_mean_ops(
                        lg_ops,
                        torch.zeros((2, 3), device=dev, dtype=torch.long),
                        torch.ones((2, 3), device=dev, dtype=torch.long),
                        torch.full((2,), 0.5, device=dev, dtype=dt),
                    )
                    rec = _FullVocabOps(lg_ops.numel())
                    with rec:
                        loss_ops.backward()
                    self.assertEqual(
                        [
                            n
                            for n in rec.names
                            if n.startswith(("masked_fill", "where"))
                        ],
                        ["where.self_out"],
                    )

            if dev == "cuda":
                with self.subTest(device=dev, case="cuda_bwd_hbm_and_zero_syncs"):
                    kl_mean = MixturePathGeneralizedKL(path=path, reduction="mean")
                    for dt in (torch.bfloat16, torch.float32):
                        logits = torch.zeros(
                            (8, 512, 16384), device=dev, dtype=dt, requires_grad=True
                        )
                        x1_b = torch.zeros((8, 512), device=dev, dtype=torch.long)
                        xt_b = torch.ones((8, 512), device=dev, dtype=torch.long)
                        t_b = torch.full((8,), 0.5, device=dev, dtype=dt)
                        logits_bytes = logits.numel() * logits.element_size()
                        prev_sync = torch.cuda.get_sync_debug_mode()
                        torch.cuda.set_sync_debug_mode("error")
                        try:
                            loss = kl_mean(logits, x1_b, xt_b, t_b)
                            loss.backward()
                            logits.grad = None
                        finally:
                            torch.cuda.set_sync_debug_mode(prev_sync)
                        torch.cuda.synchronize(dev)
                        torch.cuda.reset_peak_memory_stats(dev)
                        base = torch.cuda.memory_allocated(dev)
                        loss = kl_mean(logits, x1_b, xt_b, t_b)
                        loss.backward()
                        torch.cuda.synchronize(dev)
                        peak = torch.cuda.max_memory_allocated(dev) - base
                        # Backward returns its private softmax scratch p as logits.grad (no
                        # copy for float32/bfloat16), so the peak above the inputs is ~1x
                        # logits bytes; an extra full-vocabulary buffer would make it ~2x.
                        self.assertLess(peak, int(1.3 * logits_bytes))

    def test_t_type_validation_nonfinite_poly_sibling_grad_and_mixed_f64_t_backward(
        self,
    ) -> None:
        """Verify bool/complex t rejection, Poly non-finite t sibling isolation, and float32 logits + float64 t backward."""
        path_p = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        kl = MixturePathGeneralizedKL(path=path_p, reduction="none")
        lg = torch.tensor(
            [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=torch.float32, requires_grad=True
        )
        x1 = torch.tensor([0, 1], dtype=torch.long)
        xt = torch.tensor([1, 0], dtype=torch.long)

        # 1. Reject bool and complex t upfront
        with self.assertRaises(TypeError):
            kl(lg, x1, xt, torch.tensor([True, False]))
        with self.assertRaises(TypeError):
            kl(lg, x1, xt, torch.tensor([0.5 + 0.0j, 0.5 + 0.0j]))

        # 2. Non-finite t row on PolynomialConvexScheduler(n != 1) isolates valid sibling
        #    gradient (gt_nf[0] == 0.0, all finite) and keeps NaN when the NaN row is selected.
        #    n = 3.0 also covers d_kappa = 3 t^2, whose backward at t = inf is 0 * inf.
        for n_nf in (2.0, 3.0):
            kl_nf = MixturePathGeneralizedKL(
                path=MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(n=n_nf)
                ),
                reduction="none",
            )
            for bad in (float("inf"), float("nan")):
                with self.subTest(n=n_nf, bad=bad):
                    t_nf = torch.tensor(
                        [bad, 0.5], dtype=torch.float64, requires_grad=True
                    )
                    out_nf = kl_nf(lg, x1, xt, t_nf)
                    self.assertTrue(torch.isnan(out_nf[0]).all())
                    self.assertTrue(torch.isfinite(out_nf[1]).all())
                    (gt_nf,) = torch.autograd.grad(
                        out_nf[1].sum(), (t_nf,), retain_graph=True
                    )
                    self.assertTrue(torch.isfinite(gt_nf).all())
                    self.assertEqual(gt_nf[0].item(), 0.0)
                    (gt_sel,) = torch.autograd.grad(out_nf[0].sum(), (t_nf,))
                    self.assertTrue(torch.isnan(gt_sel[0]).all())
                    self.assertEqual(gt_sel[1].item(), 0.0)

        # 3. Mixed float32 logits + float64 t preserves forward/backward float64 softmax
        #    consistency and common-logit-shift invariance (grad.sum() == 0) at extreme gaps
        kl_cot = MixturePathGeneralizedKL(
            path=MixtureDiscreteProbPath(scheduler=CondOTScheduler()), reduction="none"
        )
        lg_m = torch.tensor([[0.0, -104.0]], dtype=torch.float32, requires_grad=True)
        t_f64 = torch.tensor([1.0 - 2.0**-52], dtype=torch.float64)
        tok0 = torch.tensor([0], dtype=torch.long)
        out_m = kl_cot(lg_m, tok0, tok0, t_f64)
        (g_m,) = torch.autograd.grad(out_m.sum(), (lg_m,))
        e_neg = float(torch.exp(torch.tensor(-104.0, dtype=torch.float64)).item())
        p1_ref = e_neg / (1.0 + e_neg)
        exp_val = (1.0 / (2.0**-52)) * p1_ref
        torch.testing.assert_close(
            out_m, torch.tensor([exp_val], dtype=torch.float64), rtol=1e-6, atol=0.0
        )
        exp_grad = torch.tensor([[-exp_val, exp_val]], dtype=torch.float32)
        torch.testing.assert_close(g_m, exp_grad, rtol=1e-5, atol=0.0)
        torch.testing.assert_close(
            g_m.sum(), torch.tensor(0.0, dtype=torch.float32), rtol=0.0, atol=1e-35
        )

    def test_hot_path_op_count_budget_and_scale_mul_parity(self) -> None:
        """Verify MixturePathGeneralizedKL stays within deterministic op-count budgets and matches t-grad/jvp/vmap."""
        from torch.utils._python_dispatch import TorchDispatchMode

        class _OpCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0

            def __torch_dispatch__(
                self,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                self.count += 1
                kw = kwargs if isinstance(kwargs, dict) else {}
                return func(*args, **kw)  # type: ignore[operator]

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            lg_base = torch.randn(4, 32, 16, dtype=torch.float32)
            x1 = torch.randint(0, 16, (4, 32), dtype=torch.long)
            xt = torch.randint(0, 16, (4, 32), dtype=torch.long)
            t = torch.tensor([0.1, 0.4, 0.7, 0.9], dtype=torch.float32)

        for sched, max_total in (
            (CondOTScheduler(), 145),
            (PolynomialConvexScheduler(n=2.0), 198),
        ):
            with self.subTest(sched=type(sched).__name__):
                kl = MixturePathGeneralizedKL(MixtureDiscreteProbPath(sched))
                lg = lg_base.clone().requires_grad_(True)
                with _OpCounter() as c_fwd:
                    loss = kl(lg, x1, xt, t)
                with _OpCounter() as c_bwd:
                    loss.backward()
                self.assertLessEqual(c_fwd.count + c_bwd.count, max_total)

                # Fast non-differentiated-t scale path matches t.requires_grad=True bitwise
                lg2 = lg_base.clone().requires_grad_(True)
                t_rg = t.clone().requires_grad_(True)
                loss2 = kl(lg2, x1, xt, t_rg)
                (g_lg2,) = torch.autograd.grad(loss2, (lg2,))
                self.assertTrue(torch.equal(loss.detach(), loss2.detach()))
                self.assertTrue(torch.equal(lg.grad, g_lg2))  # type: ignore[arg-type]

                # Unselected singular t=1 row stays isolated under fast scale path (t.requires_grad=False)
                kl_none = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(sched), reduction="none"
                )
                lg_iso = lg_base[:2].clone().requires_grad_(True)
                t_iso = torch.tensor([1.0, 0.5], dtype=torch.float32)
                out_iso = kl_none(lg_iso, x1[:2], xt[:2], t_iso)
                (g_iso,) = torch.autograd.grad(out_iso[1].sum(), (lg_iso,))
                self.assertTrue(torch.isfinite(g_iso).all())
                self.assertTrue(torch.equal(g_iso[0], torch.zeros_like(g_iso[0])))

                # Non-uniform tangent jvp, nested jvp(jvp(grad)), and dual_level + grad_and_value(t_dual)
                v_lg = torch.linspace(
                    -1.0, 1.0, lg_base.numel(), dtype=lg_base.dtype
                ).reshape_as(lg_base)
                jvp_out = torch.func.jvp(
                    lambda z: kl(z, x1, xt, t), (lg_base,), (v_lg,)
                )
                torch.testing.assert_close(
                    jvp_out[1], (g_lg2 * v_lg).sum(), rtol=1e-5, atol=1e-5
                )
                grad_fn = torch.func.grad(lambda z: kl(z, x1, xt, t))
                nested_jvp = torch.func.jvp(
                    lambda z: torch.func.jvp(grad_fn, (z,), (v_lg,))[1],
                    (lg_base,),
                    (v_lg,),
                )
                self.assertTrue(torch.isfinite(nested_jvp[1]).all())
                self.assertGreater(nested_jvp[1].abs().max().item(), 0.0)
                with torch.autograd.forward_ad.dual_level():
                    t_dual = torch.autograd.forward_ad.make_dual(
                        t.double(), torch.ones_like(t, dtype=torch.float64)
                    )
                    _, val_dual = torch.func.grad_and_value(
                        lambda z: kl(z, x1, xt, t_dual)
                    )(lg_base.double())
                    _, tang_t = torch.autograd.forward_ad.unpack_dual(val_dual)
                t_fd = t.double().requires_grad_(True)
                (gt_ref,) = torch.autograd.grad(
                    kl(lg_base.double(), x1, xt, t_fd), (t_fd,)
                )
                torch.testing.assert_close(tang_t, gt_ref.sum(), rtol=1e-5, atol=1e-5)

        # Concise extra_repr() displays reduction and scheduler (even if path is None)
        kl_repr = MixturePathGeneralizedKL(MixtureDiscreteProbPath(CondOTScheduler()))
        self.assertIn(
            "MixturePathGeneralizedKL(reduction='mean', path=MixtureDiscreteProbPath(scheduler=",
            repr(kl_repr),
        )
        kl_uninit = object.__new__(MixturePathGeneralizedKL)
        self.assertEqual(kl_uninit.extra_repr(), "reduction=None, path=None")

    def test_fast_path_hazard_masks_isolation_and_rate_rounding(self) -> None:
        """t without grad (fast path) equals t with grad on the #233 hazards and isolates them."""
        inf, nan = float("inf"), float("nan")
        point_mass = [-1e4, -1e4, 0.0, -1e4, -1e4]  # aligned at token 2 -> bracket == 0
        plain = [0.3, -0.2, 0.1, 0.0, 0.5]
        cases = (
            ("zero_over_zero_condot", CondOTScheduler(), point_mass, 2, 2, 1.0, True),
            (
                "zero_over_zero_poly2",
                PolynomialConvexScheduler(n=2.0),
                point_mass,
                2,
                2,
                1.0,
                True,
            ),
            (
                "zero_rate_inf_poly2",
                PolynomialConvexScheduler(n=2.0),
                [0.3, -inf, 0.1, 0.0, 0.5],
                1,
                3,
                0.0,
                True,
            ),
            (
                "inf_rate_zero_poly05",
                PolynomialConvexScheduler(n=0.5),
                point_mass,
                2,
                2,
                0.0,
                True,
            ),
            (
                "t1_unaligned_poly2",
                PolynomialConvexScheduler(n=2.0),
                plain,
                1,
                3,
                1.0,
                False,
            ),
            ("nan_t_condot", CondOTScheduler(), plain, 1, 3, nan, False),
        )
        gen = torch.Generator().manual_seed(11)
        z_rest = torch.randn(3, 5, generator=gen, dtype=torch.float64)
        x1_rest, xt_rest = torch.tensor([0, 4, 1]), torch.tensor([0, 2, 3])
        # t = 0.3: -dk / den and -dk * (1 / den) round differently for Poly(2) and Poly(0.5).
        t_rest = torch.tensor([0.3, 0.3, 0.9], dtype=torch.float64)
        for name, sched, row, x1_h, xt_h, t_h, masked in cases:
            with self.subTest(case=name):
                z = torch.cat([torch.tensor([row], dtype=torch.float64), z_rest])
                x1 = torch.cat([torch.tensor([x1_h]), x1_rest])
                xt = torch.cat([torch.tensor([xt_h]), xt_rest])
                t = torch.cat([torch.tensor([t_h], dtype=torch.float64), t_rest])
                kl = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(sched), reduction="none"
                )
                res = {}
                for t_grad in (False, True):
                    zz = z.clone().requires_grad_(True)
                    w = torch.zeros(5, dtype=torch.float64, requires_grad=True)
                    out = kl(zz + w, x1, xt, t.clone().requires_grad_(t_grad))
                    # Hazard row unselected: shared bias and sibling rows equal the
                    # ordinary-rows-only reference exactly.
                    g_z, g_w = torch.autograd.grad(
                        out[1:].sum(), (zz, w), retain_graph=True
                    )
                    out_ref = kl(
                        zz[1:] + w,
                        x1[1:],
                        xt[1:],
                        t[1:].clone().requires_grad_(t_grad),
                    )
                    g_zr, g_wr = torch.autograd.grad(out_ref.sum(), (zz, w))
                    self.assertTrue(torch.equal(g_z, g_zr))
                    self.assertTrue(torch.equal(g_w, g_wr))
                    self.assertTrue(
                        torch.equal(g_z[0], torch.zeros(5, dtype=torch.float64))
                    )
                    # Hazard row selected.
                    (sel,) = torch.autograd.grad(out.sum(), (zz,))
                    if masked:
                        self.assertEqual(out[0].item(), 0.0)
                        self.assertTrue(torch.isfinite(sel).all())
                        self.assertTrue(
                            torch.equal(sel[0], torch.zeros(5, dtype=torch.float64))
                        )
                    else:
                        self.assertFalse(torch.isfinite(sel[0]).all())
                    res[t_grad] = (out.detach(), g_z, g_w, sel)
                # Fast path == general path: exact values (including the -dk / den rate).
                for a, b in zip(res[False], res[True]):
                    _assert_same_values(a, b)

    def test_poly1_matches_condot_and_t_only_gradient_oracle(self) -> None:
        """Poly(1) equals CondOT exactly; d/dt without logits grad matches -bracket / (1 - t)^2."""
        gen = torch.Generator().manual_seed(12)
        z = torch.randn(3, 4, 6, generator=gen, dtype=torch.float64)
        x1 = torch.randint(0, 6, (3, 4), generator=gen)
        xt = torch.randint(0, 6, (3, 4), generator=gen)
        xt[:, 0] = x1[:, 0]
        # 0.75: 1 - t and -expm1(log(t)) differ, so a non-CondOT Poly(1) rate shows.
        t = torch.tensor([0.3, 0.55, 0.75], dtype=torch.float64)
        outs = {}
        for name, sched in (
            ("condot", CondOTScheduler()),
            ("poly1", PolynomialConvexScheduler(n=1.0)),
        ):
            kl = MixturePathGeneralizedKL(
                MixtureDiscreteProbPath(sched), reduction="none"
            )
            zz = z.clone().requires_grad_(True)
            out = kl(zz, x1, xt, t)
            (g,) = torch.autograd.grad(out.sum(), (zz,))
            tt = t.clone().requires_grad_(True)
            out_t = kl(z, x1, xt, tt)  # logits without grad: only the time path
            (g_t,) = torch.autograd.grad(out_t.sum(), (tt,), allow_unused=True)
            self.assertIsNotNone(g_t)
            outs[name] = (out.detach(), g, g_t)
            bracket = out.detach() * -(1.0 - t)[:, None]  # loss = -bracket / (1 - t)
            oracle = (-bracket / (1.0 - t)[:, None] ** 2).sum(-1)
            torch.testing.assert_close(g_t, oracle, rtol=1e-12, atol=0.0)
        for a, b in zip(outs["condot"], outs["poly1"]):
            _assert_same_values(a, b)

    def test_extra_repr_is_concise_and_never_raises(self) -> None:
        """extra_repr prints type names (and n) and never runs user repr/getattr code."""

        class _RaisingReprScheduler(CondOTScheduler):
            def __repr__(self) -> str:
                raise RuntimeError("scheduler repr")

        class _RaisingPath:
            def __getattr__(self, name: str) -> object:
                raise RuntimeError(f"path attribute {name}")

        class _RaisingRepr:
            def __repr__(self) -> str:
                raise RuntimeError("reduction repr")

        poly = MixturePathGeneralizedKL(
            MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0)), reduction="sum"
        )
        self.assertEqual(
            repr(poly),
            "MixturePathGeneralizedKL(reduction='sum', "
            "path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0)))",
        )
        kl = MixturePathGeneralizedKL(MixtureDiscreteProbPath(_RaisingReprScheduler()))
        uninit = object.__new__(MixturePathGeneralizedKL)
        odd = MixturePathGeneralizedKL(MixtureDiscreteProbPath(CondOTScheduler()))
        odd.path = _RaisingPath()  # type: ignore[assignment]
        bad_red = MixturePathGeneralizedKL(MixtureDiscreteProbPath(CondOTScheduler()))
        bad_red.reduction = _RaisingRepr()  # type: ignore[assignment]
        expected = (
            (
                kl,
                "reduction='mean', path=MixtureDiscreteProbPath(scheduler=_RaisingReprScheduler)",
            ),
            (uninit, "reduction=None, path=None"),
            (odd, "reduction='mean', path=_RaisingPath(scheduler=None)"),
            (
                bad_red,
                "reduction=_RaisingRepr, path=MixtureDiscreteProbPath(scheduler=CondOTScheduler)",
            ),
        )
        for module, text in expected:
            try:
                got = module.extra_repr()
            except Exception as exc:
                self.fail(f"extra_repr raised {type(exc).__name__}: {exc}")
            self.assertEqual(got, text)

    def test_make_fx_and_jit_trace_fixed_t_replay_at_aligned_t_one(self) -> None:
        """Graph capture (make_fx, jit.trace, torch.export) preserves finite t=1 replay grads."""
        from torch.fx.experimental.proxy_tensor import make_fx

        torch_mm = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])

        x0 = torch.zeros((2, 1), dtype=torch.long)
        lg_ex = torch.tensor(
            [[[0.0, float("-inf")]], [[0.0, 0.0]]], dtype=torch.float64
        )
        t_sample = torch.tensor([0.2, 0.5], dtype=torch.float64)
        for sched, exp_dz in (
            (CondOTScheduler(), 2.0),
            (PolynomialConvexScheduler(n=2.0), 20.0 / 9.0),
        ):
            kl = MixturePathGeneralizedKL(
                MixtureDiscreteProbPath(sched), reduction="sum"
            )
            for pre_disp in (False, True):
                with self.subTest(sched=type(sched).__name__, pre_dispatch=pre_disp):
                    gm = make_fx(
                        lambda tt: kl(lg_ex, x0, x0, tt),
                        tracing_mode="real",
                        pre_dispatch=pre_disp,
                    )(t_sample)
                    z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
                    (gz,) = torch.autograd.grad(
                        gm(torch.tensor([1.0, 0.5], dtype=torch.float64) + z), (z,)
                    )
                    torch.testing.assert_close(
                        gz,
                        torch.tensor(exp_dz, dtype=torch.float64),
                        rtol=1e-6,
                        atol=1e-6,
                    )
            if hasattr(torch.jit, "trace"):
                tr = torch.jit.trace(lambda tt: kl(lg_ex, x0, x0, tt), (t_sample,))
                z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
                (gz_tr,) = torch.autograd.grad(
                    tr(torch.tensor([1.0, 0.5], dtype=torch.float64) + z), (z,)
                )
                torch.testing.assert_close(
                    gz_tr,
                    torch.tensor(exp_dz, dtype=torch.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )
            # torch.export graphs (strict and non-strict), PyTorch >= 2.5.
            for strict in (True, False) if torch_mm >= (2, 5) else ():
                with self.subTest(sched=type(sched).__name__, export_strict=strict):
                    try:
                        ep = torch.export.export(
                            kl, (lg_ex, x0, x0.clone(), t_sample), strict=strict
                        )
                        z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
                        t_one = torch.tensor([1.0, 0.5], dtype=torch.float64) + z
                        (gz_ep,) = torch.autograd.grad(
                            ep.module()(lg_ex, x0, x0.clone(), t_one), (z,)
                        )
                    finally:
                        torch._dynamo.reset()
                    torch.testing.assert_close(
                        gz_ep,
                        torch.tensor(exp_dz, dtype=torch.float64),
                        rtol=1e-6,
                        atol=1e-6,
                    )

    def test_make_fx_differentiable_logits_interior_endpoint_and_nonfinite(
        self,
    ) -> None:
        """make_fx (real/fake/symbolic x pre_dispatch x grad) replays logit and t grads cleanly."""
        from typing import Literal

        from torch.fx.experimental.proxy_tensor import make_fx

        def _replay_grad(
            out: torch.Tensor, inputs: tuple[torch.Tensor, ...]
        ) -> tuple[torch.Tensor, ...]:
            # An in-place op inlined into the graph makes backward through a replay
            # raise; report that as a failed check, not as a test error.
            try:
                return torch.autograd.grad(out, inputs)
            except RuntimeError as exc:
                self.fail(f"backward through the replayed graph raised: {exc}")

        modes: tuple[Literal["real", "fake", "symbolic"], ...] = (
            "real",
            "fake",
            "symbolic",
        )
        z_int = torch.zeros((2, 3, 2), dtype=torch.float64)
        idx_int = torch.zeros((2, 3), dtype=torch.long)
        t_int = torch.tensor([0.25, 0.5], dtype=torch.float64)
        kl_co = MixturePathGeneralizedKL(
            MixtureDiscreteProbPath(CondOTScheduler()), reduction="sum"
        )
        # Closed-form oracle for uniform 2-class aligned logits:
        # bracket = -0.5, loss = 3 * 0.5 / (1 - t_0) + 3 * 0.5 / (1 - t_1) = 2 + 3 = 5;
        # d(loss)/dz = [-0.25, +0.25] / (1 - t) per token.
        exp_loss = torch.tensor(5.0, dtype=torch.float64)
        exp_gz = torch.tensor([-0.25, 0.25], dtype=torch.float64) / (1.0 - t_int).view(
            2, 1, 1
        )
        exp_gz = exp_gz.expand(2, 3, 2)
        for mode in modes:
            for pre_disp in (False, True):
                for cap_grad in (False, True):
                    with self.subTest(
                        case="interior",
                        mode=mode,
                        pre_dispatch=pre_disp,
                        capture_grad=cap_grad,
                    ):
                        z_cap = z_int.clone().requires_grad_(cap_grad)
                        gm = make_fx(kl_co, tracing_mode=mode, pre_dispatch=pre_disp)(
                            z_cap, idx_int, idx_int.clone(), t_int
                        )
                        # Pure bracket must record zero in-place scatter_ ops.
                        self.assertFalse(
                            any(
                                "scatter_" in str(node.target)
                                for node in gm.graph.nodes
                            )
                        )
                        u = z_int.clone().requires_grad_(True)
                        out = gm(u, idx_int, idx_int.clone(), t_int)
                        torch.testing.assert_close(out, exp_loss, rtol=1e-12, atol=0.0)
                        (gu,) = _replay_grad(out, (u,))
                        torch.testing.assert_close(gu, exp_gz, rtol=1e-12, atol=0.0)

        # Endpoint replay (aligned point mass at t=1 or t=0 + interior row) with BOTH
        # differentiable logits AND differentiable time across CondOT, Poly(2), Poly(0.5).
        x0_ep = torch.zeros((2, 1), dtype=torch.long)
        lg_ep = torch.tensor(
            [[[0.0, float("-inf")]], [[0.0, 0.0]]], dtype=torch.float64
        )
        t_cap_ep = torch.tensor([0.25, 0.5], dtype=torch.float64)
        s05 = math.sqrt(0.5)
        exp_gt1_p05 = 0.25 * (1.0 - 0.5 / s05) / ((s05 - 0.5) ** 2)
        for sched, t_rep_vals, exp_gt0, exp_gt1 in (
            (CondOTScheduler(), [1.0, 0.5], 0.0, 2.0),
            (PolynomialConvexScheduler(n=2.0), [1.0, 0.5], 0.0, 20.0 / 9.0),
            (PolynomialConvexScheduler(n=0.5), [0.0, 0.5], 0.0, exp_gt1_p05),
        ):
            kl_ep = MixturePathGeneralizedKL(
                MixtureDiscreteProbPath(sched), reduction="sum"
            )
            t_rep = torch.tensor(t_rep_vals, dtype=torch.float64)
            u_ref = lg_ep.clone().requires_grad_(True)
            t_ref = t_rep.clone().requires_grad_(True)
            gu_ref, gt_ref = torch.autograd.grad(
                kl_ep(u_ref, x0_ep, x0_ep.clone(), t_ref), (u_ref, t_ref)
            )
            for mode in modes:
                for pre_disp in (False, True):
                    with self.subTest(
                        case="endpoint",
                        sched=type(sched).__name__,
                        mode=mode,
                        pre_dispatch=pre_disp,
                    ):
                        gm = make_fx(kl_ep, tracing_mode=mode, pre_dispatch=pre_disp)(
                            lg_ep, x0_ep, x0_ep.clone(), t_cap_ep
                        )
                        u_in = lg_ep.clone().requires_grad_(True)
                        t_in = t_rep.clone().requires_grad_(True)
                        out_ep = gm(u_in, x0_ep, x0_ep.clone(), t_in)
                        gu_ep, gt_ep = _replay_grad(out_ep, (u_in, t_in))
                        torch.testing.assert_close(
                            gu_ep, gu_ref, rtol=1e-12, atol=1e-12
                        )
                        torch.testing.assert_close(
                            gt_ep, gt_ref, rtol=1e-12, atol=1e-12
                        )
                        self.assertEqual(gt_ep[0].item(), exp_gt0)
                        torch.testing.assert_close(
                            gt_ep[1],
                            torch.tensor(exp_gt1, dtype=torch.float64),
                            rtol=1e-12,
                            atol=0.0,
                        )

        # Non-finite (-inf, +inf, NaN) logit row keeps NaN gradient on bad row even when
        # make_fx captures with logits.requires_grad=True (_ZeroSafeNanPropagateTraceFn).
        for mode in modes:
            for cap_grad in (False, True):
                for pre_disp in (False, True):
                    for bad_val in (float("-inf"), float("inf"), float("nan")):
                        with self.subTest(
                            case="nonfinite_logits",
                            mode=mode,
                            capture_grad=cap_grad,
                            pre_dispatch=pre_disp,
                            bad_val=bad_val,
                        ):
                            z_cap = z_int.clone().requires_grad_(cap_grad)
                            gm = make_fx(
                                kl_co, tracing_mode=mode, pre_dispatch=pre_disp
                            )(z_cap, idx_int, idx_int.clone(), t_int)
                            u_nf = torch.zeros((2, 3, 2), dtype=torch.float64)
                            u_nf[0] = bad_val
                            u_nf.requires_grad_(True)
                            (gu_nf,) = _replay_grad(
                                gm(u_nf, idx_int, idx_int.clone(), t_int), (u_nf,)
                            )
                            self.assertTrue(torch.isnan(gu_nf[0]).all())
                            torch.testing.assert_close(
                                gu_nf[1], exp_gz[1], rtol=1e-12, atol=0.0
                            )

        # Endpoint capture with requires_grad=True, Poly(2) zero_rate_inf, half/fp32, custom ConvexScheduler.
        for dt_m in (torch.float16, torch.bfloat16, torch.float32):
            z_dt = torch.zeros((2, 2, 3), dtype=dt_m)
            i_dt = torch.zeros((2, 2), dtype=torch.long)
            t_dt = torch.tensor([0.25, 0.5], dtype=dt_m)
            gm_dt = make_fx(kl_co, tracing_mode="real", pre_dispatch=False)(
                z_dt.clone().requires_grad_(True), i_dt, i_dt.clone(), t_dt
            )
            u_dt = z_dt.clone().requires_grad_(True)
            (gu_dt,) = _replay_grad(gm_dt(u_dt, i_dt, i_dt.clone(), t_dt), (u_dt,))
            u_dt_r = z_dt.clone().requires_grad_(True)
            (gu_dt_r,) = torch.autograd.grad(
                kl_co(u_dt_r, i_dt, i_dt.clone(), t_dt), (u_dt_r,)
            )
            torch.testing.assert_close(gu_dt, gu_dt_r, rtol=1e-3, atol=1e-3)

        kl_p2 = MixturePathGeneralizedKL(
            MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0)), reduction="sum"
        )
        z_zri = torch.tensor(
            [[[0.0, float("-inf")]], [[0.0, 0.0]]], dtype=torch.float64
        )
        x1_zri = torch.tensor([[1], [0]], dtype=torch.long)
        xt_zri = torch.tensor([[0], [0]], dtype=torch.long)
        gm_zri = make_fx(kl_p2, tracing_mode="real", pre_dispatch=False)(
            z_zri.clone().requires_grad_(True),
            x1_zri,
            xt_zri,
            t_cap_ep.clone().requires_grad_(True),
        )
        u_zri = z_zri.clone().requires_grad_(True)
        t_zri = torch.tensor([0.0, 0.5], dtype=torch.float64, requires_grad=True)
        gu_zri, gt_zri = _replay_grad(
            gm_zri(u_zri, x1_zri, xt_zri, t_zri), (u_zri, t_zri)
        )
        self.assertTrue(torch.isfinite(gu_zri).all() and torch.isfinite(gt_zri).all())
        self.assertEqual(gt_zri[0].item(), 0.0)

        from flow_matching.path.scheduler import ConvexScheduler, SchedulerOutput

        class _CosineSqConvex(ConvexScheduler):
            def __call__(self, tm: torch.Tensor) -> SchedulerOutput:
                a = torch.sin(0.5 * math.pi * tm) ** 2
                s = torch.cos(0.5 * math.pi * tm) ** 2
                da = 0.5 * math.pi * torch.sin(math.pi * tm)
                return SchedulerOutput(
                    alpha_t=a, sigma_t=s, d_alpha_t=da, d_sigma_t=-da
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                return (2.0 / math.pi) * torch.asin(torch.sqrt(kappa))

        kl_cust = MixturePathGeneralizedKL(
            MixtureDiscreteProbPath(_CosineSqConvex()), reduction="sum"
        )
        gm_cust = make_fx(kl_cust, tracing_mode="real", pre_dispatch=False)(
            z_int, idx_int, idx_int.clone(), t_int
        )
        u_c = z_int.clone().requires_grad_(True)
        t_c = t_int.clone().requires_grad_(True)
        gu_c, gt_c = _replay_grad(
            gm_cust(u_c, idx_int, idx_int.clone(), t_c), (u_c, t_c)
        )
        u_cr = z_int.clone().requires_grad_(True)
        t_cr = t_int.clone().requires_grad_(True)
        gu_cr, gt_cr = torch.autograd.grad(
            kl_cust(u_cr, idx_int, idx_int.clone(), t_cr), (u_cr, t_cr)
        )
        torch.testing.assert_close(gu_c, gu_cr, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gt_c, gt_cr, rtol=1e-12, atol=1e-12)

        # Joint make_fx and aot_function isolate unselected singular-t and non-finite logit
        # rows from shared weights w (_ZeroSafeRateMulJvpFn + _ZeroSafeNanPropagateTraceFn).
        import importlib

        aot_mod = importlib.import_module("functorch.compile")
        aot_function = aot_mod.aot_function
        nop = aot_mod.nop
        from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing

        kl_none = MixturePathGeneralizedKL(
            MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
        )
        x1_iso = torch.tensor([[0], [0]], dtype=torch.long)
        xt_iso = torch.tensor([[1], [0]], dtype=torch.long)
        z_iso = torch.tensor(
            [[[0.2, -0.3, 0.1]], [[0.2, -0.3, 0.1]]], dtype=torch.float64
        )
        w_iso = torch.zeros(3, dtype=torch.float64)
        for case_iso, z_val, t_val in (
            ("unselected_t1_unaligned", z_iso, [1.0, 0.5]),
            (
                "unselected_all_neginf",
                torch.tensor(
                    [[[float("-inf")] * 3], [[0.2, -0.3, 0.1]]], dtype=torch.float64
                ),
                [0.25, 0.5],
            ),
        ):
            t_v = torch.tensor(t_val, dtype=torch.float64)
            # Joint make_fx
            for pre_disp in (False, True):
                with self.subTest(case=f"joint_{case_iso}", pre_dispatch=pre_disp):

                    def _joint_fn(
                        zz: torch.Tensor, ww: torch.Tensor, tt: torch.Tensor
                    ) -> tuple[torch.Tensor, ...]:
                        return torch.autograd.grad(
                            kl_none(zz + ww, x1_iso, xt_iso, tt)[1].sum(), (zz, ww, tt)
                        )

                    gm_j = make_fx(_joint_fn, pre_dispatch=pre_disp)(
                        z_val.clone().requires_grad_(True),
                        w_iso.clone().requires_grad_(True),
                        t_v.clone().requires_grad_(True),
                    )
                    gz_j, gw_j, gt_j = gm_j(z_val, w_iso, t_v)
                    self.assertTrue(
                        torch.isfinite(gw_j).all()
                        and torch.equal(gz_j[0], torch.zeros_like(gz_j[0]))
                        and gt_j[0].item() == 0.0
                    )
            # aot_function
            with self.subTest(case=f"aot_{case_iso}"):
                aot_fn = aot_function(
                    lambda zz, ww, x1_a, xt_a, tt: kl_none(zz + ww, x1_a, xt_a, tt)[
                        1
                    ].sum(),
                    fw_compiler=nop,
                    bw_compiler=nop,
                )
                zz_a = z_val.clone().requires_grad_(True)
                ww_a = w_iso.clone().requires_grad_(True)
                tt_a = t_v.clone().requires_grad_(True)
                gz_a, gw_a, gt_a = torch.autograd.grad(
                    aot_fn(zz_a, ww_a, x1_iso, xt_iso, tt_a), (zz_a, ww_a, tt_a)
                )
                self.assertTrue(
                    torch.isfinite(gw_a).all()
                    and torch.equal(gz_a[0], torch.zeros_like(gz_a[0]))
                    and gt_a[0].item() == 0.0
                )

        # disable_proxy_modes_tracing() inside make_fx keeps the eager one-pass path
        # (0 full-vocab torch.exp calls) and singular-row isolation on 2.1.2+.
        gw_dis: list[torch.Tensor] = []
        exp_dis: list[int] = []

        class _VocabExpCount(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.full_exp = 0

            def __torch_dispatch__(
                self,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                kw = kwargs if isinstance(kwargs, dict) else {}
                out = func(*args, **kw)  # type: ignore[operator]
                if (
                    func is torch.ops.aten.exp.default
                    and isinstance(out, torch.Tensor)
                    and out.shape == z_iso.shape
                ):
                    self.full_exp += 1
                return out

        def _with_disabled(x_in: torch.Tensor) -> torch.Tensor:
            with disable_proxy_modes_tracing():
                ww_d = torch.zeros(3, dtype=torch.float64, requires_grad=True)
                t_d = torch.tensor([1.0, 0.5], dtype=torch.float64)
                obs = _VocabExpCount()
                with obs:
                    loss_d = kl_none(z_iso + ww_d, x1_iso, xt_iso, t_d)
                exp_dis.append(obs.full_exp)
                (gw_d,) = torch.autograd.grad(loss_d[1].sum(), (ww_d,))
                gw_dis.append(gw_d)
            return x_in + 1.0

        torch_mm = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
        for pre_disp in (False, True):
            with self.subTest(
                case="disable_proxy_modes_tracing", pre_dispatch=pre_disp
            ):
                exp_dis.clear()
                gw_dis.clear()
                _ = make_fx(_with_disabled, tracing_mode="real", pre_dispatch=pre_disp)(
                    torch.zeros(2, dtype=torch.float64)
                )
                # PyTorch 2.1-2.2 still record ops inside the context under
                # pre_dispatch=True, so the capture-safe pure path is expected there.
                still_recorded = pre_disp and torch_mm < (2, 3)
                self.assertEqual(exp_dis, [1 if still_recorded else 0])
                self.assertEqual(len(gw_dis), 1)
                self.assertTrue(torch.isfinite(gw_dis[0]).all())


if __name__ == "__main__":
    unittest.main()
