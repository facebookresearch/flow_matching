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
        log_xt_ref = torch.gather(log_p_ref, -1, mp_xt.unsqueeze(-1)).view(1, 2)
        log_x1_ref = torch.gather(log_p_ref, -1, mp_x1.unsqueeze(-1)).view(1, 2)
        jc_ref = (1.0 / (1.0 - mp_t_ref)).unsqueeze(-1).repeat(1, 2)
        loss_ref = (
            -jc_ref
            * torch.where(
                mp_xt == mp_x1,
                torch.expm1(log_xt_ref),
                torch.exp(log_xt_ref) + log_x1_ref,
            )
        ).sum()
        (g_mp_t_ref,) = torch.autograd.grad(loss_ref, mp_t_ref)
        torch.testing.assert_close(mp_loss, loss_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(g_mp_t, g_mp_t_ref, rtol=0.0, atol=0.0)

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
                lxt = torch.gather(lp, -1, sh_xt.unsqueeze(-1)).view(2, 2)
                lx1 = torch.gather(lp, -1, sh_x1.unsqueeze(-1)).view(2, 2)
                jc = (1.0 / (1.0 - st_ref))[(...,) + (None,)].repeat(1, 2)
                sl_ref = (
                    -jc
                    * torch.where(
                        sh_xt == sh_x1,
                        torch.expm1(lxt),
                        torch.exp(lxt) + lx1,
                    )
                ).sum()
                (g_st_ref,) = torch.autograd.grad(sl_ref, st_ref)
                torch.testing.assert_close(sl, sl_ref, rtol=0.0, atol=0.0)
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

                    self.assertEqual(len(obs.shapes), 1)
                    self.assertEqual(math.prod(obs.shapes[0]), x_1.numel())

                    # Compare against an independent explicit reference.
                    logits_ref = logits_data.clone().requires_grad_(True)
                    log_p = torch.log_softmax(logits_ref, dim=-1)
                    log_p_x1 = torch.gather(log_p, -1, x_1.unsqueeze(-1)).view(*shape)
                    log_p_xt = torch.gather(log_p, -1, x_t.unsqueeze(-1)).view(*shape)
                    coeff = (2.0 * t / (1.0 - t**2)).reshape(
                        shape[0], *([1] * (len(shape) - 1))
                    )
                    expected = -coeff * torch.where(
                        x_t == x_1,
                        torch.expm1(log_p_xt),
                        torch.exp(log_p_xt) + log_p_x1,
                    )
                    if reduction == "mean":
                        expected = expected.mean()
                    elif reduction == "sum":
                        expected = expected.sum()

                    self.assertEqual(actual.shape, expected.shape)
                    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
                    (g_act,) = torch.autograd.grad(actual.sum(), logits)
                    (g_ref,) = torch.autograd.grad(expected.sum(), logits_ref)
                    torch.testing.assert_close(g_act, g_ref, rtol=0.0, atol=0.0)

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

    def test_expm1_prevents_bfloat16_aligned_cancellation_and_supports_integer_indices(
        self,
    ) -> None:
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")

        # 1. Near-confident aligned tokens: on CUDA (where log_softmax accumulates
        # in float32), exp(log_p) rounds to 1.0 in float16/bfloat16 so exp(log_p) - 1
        # collapses to 0.0 (100% error), whereas expm1(log_p) preserves the exact
        # non-zero loss. Use exact dyadic t=0.9375 (1/(1-t)=16.0) for zero t-quantization.
        if torch.cuda.is_available():
            for dt, logit_val in (
                (torch.float16, 12.0),
                (torch.bfloat16, 8.0),
                (torch.bfloat16, 10.0),
            ):
                with self.subTest(device="cuda", dtype=dt, logit_val=logit_val):
                    logits_f64 = torch.zeros(
                        4, 16, 10, device="cuda", dtype=torch.float64
                    )
                    logits_f64[..., 0] = logit_val
                    x1 = torch.zeros(4, 16, device="cuda", dtype=torch.long)
                    xt = torch.zeros(4, 16, device="cuda", dtype=torch.long)
                    t_f64 = torch.full((4,), 0.9375, device="cuda", dtype=torch.float64)

                    expected = loss_fn(logits=logits_f64, x_1=x1, x_t=xt, t=t_f64)
                    actual_lp = loss_fn(
                        logits=logits_f64.to(dt),
                        x_1=x1,
                        x_t=xt,
                        t=t_f64.to(dt),
                    )
                    self.assertGreater(actual_lp.item(), 0.0)
                    torch.testing.assert_close(
                        actual_lp.double(), expected, rtol=2e-2, atol=1e-6
                    )

        # 2. Non-int64 integer token indices (uint8, int8, int16, int32) match
        # int64 bitwise; bool, float, and complex indices raise TypeError.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(213)
            logits_i = torch.randn(3, 5, 12, dtype=torch.float64)
            x1_i64 = torch.randint(0, 12, (3, 5), dtype=torch.long)
            xt_i64 = torch.randint(0, 12, (3, 5), dtype=torch.long)
            t_i = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64)
        ref_i = loss_fn(logits=logits_i, x_1=x1_i64, x_t=xt_i64, t=t_i)
        for idx_dtype in (torch.uint8, torch.int8, torch.int16, torch.int32):
            with self.subTest(idx_dtype=idx_dtype):
                act_i = loss_fn(
                    logits=logits_i,
                    x_1=x1_i64.to(idx_dtype),
                    x_t=xt_i64.to(idx_dtype),
                    t=t_i,
                )
                torch.testing.assert_close(act_i, ref_i, rtol=0.0, atol=0.0)
                # Mixed integer token dtypes (e.g. idx_dtype x_1 with int64 x_t).
                act_mix = loss_fn(
                    logits=logits_i,
                    x_1=x1_i64.to(idx_dtype),
                    x_t=xt_i64,
                    t=t_i,
                )
                torch.testing.assert_close(act_mix, ref_i, rtol=0.0, atol=0.0)

        for uname in ("uint16", "uint32", "uint64"):
            udtype = getattr(torch, uname, None)
            if udtype is not None:
                with self.subTest(mixed_unsigned=uname):
                    act_u = loss_fn(
                        logits=logits_i,
                        x_1=x1_i64.to(udtype),
                        x_t=xt_i64,
                        t=t_i,
                    )
                    torch.testing.assert_close(act_u, ref_i, rtol=0.0, atol=0.0)

        for bad_dtype in (torch.bool, torch.float32, torch.complex64):
            with self.subTest(bad_x1=bad_dtype), self.assertRaises(TypeError):
                loss_fn(
                    logits=logits_i,
                    x_1=x1_i64.to(bad_dtype),
                    x_t=xt_i64,
                    t=t_i,
                )
            with self.subTest(bad_xt=bad_dtype), self.assertRaises(TypeError):
                loss_fn(
                    logits=logits_i,
                    x_1=x1_i64,
                    x_t=xt_i64.to(bad_dtype),
                    t=t_i,
                )

        # 3. Masked -inf target logit on an aligned token (x_t == x_1) must
        # keep both forward loss and reverse-mode gradients finite.
        m_logits = torch.tensor(
            [[[-float("inf"), 0.5, -0.2]]], dtype=torch.float64, requires_grad=True
        )
        m_t = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
        m_loss = loss_fn(
            logits=m_logits,
            x_1=torch.tensor([[0]], dtype=torch.int32),
            x_t=torch.tensor([[0]], dtype=torch.int32),
            t=m_t,
        )
        g_ml, g_mt = torch.autograd.grad(m_loss, (m_logits, m_t))
        self.assertTrue(torch.isfinite(m_loss))
        self.assertTrue(torch.isfinite(g_ml).all())
        self.assertTrue(torch.isfinite(g_mt).all())

        # 4. torch.compile(fullgraph=True, backend="aot_eager") with int32 indices.
        try:
            torch._dynamo.reset()
            compiled = torch.compile(loss_fn, fullgraph=True, backend="aot_eager")
            out_c = compiled(
                logits_i, x1_i64.to(torch.int32), xt_i64.to(torch.int32), t_i
            )
            torch.testing.assert_close(out_c, ref_i, rtol=1e-12, atol=1e-12)
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
