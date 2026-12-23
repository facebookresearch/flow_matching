# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler


class TestConvexSchedulerSnrInverse(unittest.TestCase):
    """Regression tests for ConvexScheduler.snr_inverse at infinite SNR (t = 1)."""

    def test_positive_infinite_snr_maps_to_one_with_finite_gradients(self) -> None:
        schedulers = (
            ("CondOT", CondOTScheduler(), 1.0),
            ("Poly(2)", PolynomialConvexScheduler(n=2.0), 2.0),
            ("Poly(3)", PolynomialConvexScheduler(n=3.0), 3.0),
        )
        for name, sched, n in schedulers:
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(scheduler=name, dtype=dtype):
                    snr = torch.tensor(
                        [1.0, 3.0, float("inf")], dtype=dtype, requires_grad=True
                    )
                    out = sched.snr_inverse(snr)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertEqual(out[-1].item(), 1.0)

                    expected = torch.tensor(
                        [(0.5) ** (1.0 / n), (0.75) ** (1.0 / n), 1.0], dtype=dtype
                    )
                    atol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
                    torch.testing.assert_close(out, expected, rtol=0.0, atol=atol)

                    (grad,) = torch.autograd.grad(out.sum(), (snr,))
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertEqual(grad[-1].item(), 0.0)
                    if dtype == torch.float64:
                        expected_g0 = (1.0 / n) * (0.5 ** (1.0 / n - 1.0)) * 0.25
                        expected_g1 = (
                            (1.0 / n) * (0.75 ** (1.0 / n - 1.0)) * (1.0 / 16.0)
                        )
                        torch.testing.assert_close(
                            grad,
                            torch.tensor(
                                [expected_g0, expected_g1, 0.0], dtype=torch.float64
                            ),
                            rtol=0.0,
                            atol=1e-12,
                        )

    def test_zero_and_endpoint_round_trip(self) -> None:
        for sched in (CondOTScheduler(), PolynomialConvexScheduler(n=2.0)):
            with self.subTest(scheduler=type(sched).__name__):
                t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
                out = sched(t)
                recovered = sched.snr_inverse(out.alpha_t / out.sigma_t)
                torch.testing.assert_close(recovered, t, rtol=0.0, atol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_positive_infinite_snr_on_cuda(self) -> None:
        dev = torch.device("cuda")
        for sched in (CondOTScheduler(), PolynomialConvexScheduler(n=2.0)):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(scheduler=type(sched).__name__, dtype=dtype):
                    snr = torch.tensor(
                        [1.0, float("inf")],
                        device=dev,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    out = sched.snr_inverse(snr)
                    (grad,) = torch.autograd.grad(out.sum(), (snr,))
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertEqual(out[-1].item(), 1.0)
                    self.assertEqual(grad[-1].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
