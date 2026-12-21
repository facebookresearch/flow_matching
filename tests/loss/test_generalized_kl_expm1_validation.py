# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler


class TestGeneralizedKLExpm1AndValidation(unittest.TestCase):
    def test_aligned_tokens_near_one_preserve_low_precision_accuracy(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dt, gap in ((torch.bfloat16, 8.0), (torch.float16, 10.0)):
                with self.subTest(device=dev, dtype=dt, gap=gap):
                    logits = torch.tensor(
                        [[[gap, 0.0, 0.0, 0.0]]],
                        device=dev,
                        dtype=dt,
                        requires_grad=True,
                    )
                    x = torch.tensor([[0]], device=dev, dtype=torch.long)
                    t = torch.tensor([0.5], device=dev, dtype=dt)

                    actual = loss_fn(logits, x, x, t)
                    self.assertEqual(actual.dtype, dt)

                    # Independent float64 closed-form oracle:
                    # l = - (d_kappa / (1 - kappa)) * (p(x_t) - 1) = 2 * (1 - p_0)
                    #   = 2 * (3 / (exp(gap) + 3)).
                    lg64 = logits.detach().double().requires_grad_(True)
                    p64 = torch.softmax(lg64, dim=-1)[0, 0, 0]
                    ref = 2.0 * (1.0 - p64)
                    (ref_g,) = torch.autograd.grad(ref, (lg64,))
                    (act_g,) = torch.autograd.grad(actual.sum(), (logits,))

                    self.assertGreater(actual.item(), 0.0)
                    rel_err = abs(actual.item() - ref.item()) / ref.item()
                    self.assertLess(rel_err, 0.02)
                    self.assertTrue(torch.isfinite(act_g).all())
                    torch.testing.assert_close(
                        act_g.double(), ref_g, rtol=0.05, atol=1e-4
                    )

    def test_zero_jump_rate_with_neg_inf_target_stays_zero(self) -> None:
        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(2.0))
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                logits = torch.tensor(
                    [[[float("-inf"), 1.0, 2.0]]], device=dev, requires_grad=True
                )
                x_1 = torch.tensor([[0]], device=dev, dtype=torch.long)
                x_t = torch.tensor([[1]], device=dev, dtype=torch.long)
                t = torch.tensor([0.0], device=dev)
                out = loss_fn(logits, x_1, x_t, t)
                self.assertEqual(out.item(), 0.0)
                (g,) = torch.autograd.grad(out.sum(), (logits,))
                self.assertTrue(torch.isfinite(g).all())
                self.assertTrue(torch.equal(g, torch.zeros_like(logits)))

                # Finite logits at t = 0.0 must preserve exact non-zero d(loss)/dt and JVP.
                lg_fin = torch.zeros((2, 1, 2), dtype=torch.float64, device=dev)
                x1_fin = torch.tensor([[0], [1]], dtype=torch.long, device=dev)
                xt_fin = torch.tensor([[0], [0]], dtype=torch.long, device=dev)
                t_fin = torch.zeros(
                    (2,), dtype=torch.float64, device=dev, requires_grad=True
                )
                loss_fin = loss_fn(lg_fin, x1_fin, xt_fin, t_fin)
                (gt_fin,) = torch.autograd.grad(loss_fin.sum(), (t_fin,))
                jvp_fin = torch.func.jvp(
                    lambda tt: loss_fn(lg_fin, x1_fin, xt_fin, tt),
                    (t_fin.detach(),),
                    (torch.ones_like(t_fin),),
                )
                expected_gt = torch.tensor(
                    [1.0, 2.0 * math.log(2.0) - 1.0],
                    dtype=torch.float64,
                    device=dev,
                )
                torch.testing.assert_close(gt_fin, expected_gt, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(
                    jvp_fin[1].squeeze(-1), expected_gt, rtol=0.0, atol=1e-12
                )

                # NaN logits at t = 0.0 must still propagate NaN (not be hidden as 0.0).
                lg_nan = torch.tensor(
                    [[[float("nan"), 1.0, 2.0]]], dtype=torch.float64, device=dev
                )
                t_nan = torch.tensor(
                    [0.0], dtype=torch.float64, device=dev, requires_grad=True
                )
                loss_nan = loss_fn(lg_nan, x_1, x_t, t_nan)
                (gt_nan,) = torch.autograd.grad(loss_nan.sum(), (t_nan,))
                self.assertTrue(torch.isnan(loss_nan).all())
                self.assertTrue(torch.isnan(gt_nan).all())

    def test_narrow_and_unsigned_integer_tokens_and_invalid_dtypes(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        int_dtypes = [
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ]
        for extra in ("uint16", "uint32", "uint64"):
            if hasattr(torch, extra):
                int_dtypes.append(getattr(torch, extra))

        for dev in devices:
            logits = torch.tensor(
                [[[1.2, -0.3, 0.5, -1.0], [-0.4, 0.8, 0.1, 0.2]]],
                device=dev,
                dtype=torch.float64,
            )
            x1_ref = torch.tensor([[0, 2]], device=dev, dtype=torch.long)
            xt_ref = torch.tensor([[0, 1]], device=dev, dtype=torch.long)
            t = torch.tensor([0.4], device=dev, dtype=torch.float64)
            expected = loss_fn(logits, x1_ref, xt_ref, t)

            for dt in int_dtypes:
                with self.subTest(device=dev, dtype=dt):
                    out = loss_fn(logits, x1_ref.to(dt), xt_ref.to(dt), t)
                    torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-12)

            for bad_dt in (torch.bool, torch.float32, torch.complex64):
                with self.subTest(device=dev, bad_dtype=bad_dt):
                    with self.assertRaises(TypeError):
                        loss_fn(logits, x1_ref.to(bad_dt), xt_ref, t)
                    with self.assertRaises(TypeError):
                        loss_fn(logits, x1_ref, xt_ref.to(bad_dt), t)

    def test_mismatched_logits_and_xt_shapes_raise_value_error(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x = torch.zeros((2, 4), device=dev, dtype=torch.long)
                t = torch.tensor([0.3, 0.7], device=dev)
                # Oversized logits must raise instead of silently truncating rows 2..3.
                with self.assertRaises(ValueError):
                    loss_fn(torch.zeros(4, 8, 10, device=dev), x, x, t)
                # Wrong rank logits.
                with self.assertRaises(ValueError):
                    loss_fn(torch.zeros(2, 10, device=dev), x, x, t)
                # Mismatched x_t shape.
                with self.assertRaises(ValueError):
                    loss_fn(
                        torch.zeros(2, 4, 10, device=dev),
                        x,
                        torch.zeros((2, 3), device=dev, dtype=torch.long),
                        t,
                    )
                # Invalid reduction fails before computing log_softmax (even on invalid logits).
                bad_loss = MixturePathGeneralizedKL(path=path, reduction="bogus")
                with self.assertRaises(ValueError):
                    bad_loss(torch.zeros(4, 8, 10, device=dev), x, x, t)
