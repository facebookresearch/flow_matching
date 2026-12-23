# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.path.scheduler import LinearVPScheduler


class TestLinearVPSnrInverseNegInf(unittest.TestCase):
    """Regression test for odd continuity of LinearVPScheduler.snr_inverse at -inf."""

    def test_negative_infinite_and_negative_finite_snr_preserve_odd_symmetry(
        self,
    ) -> None:
        lvp = LinearVPScheduler()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(device=dev, dtype=dtype):
                    snr = torch.tensor(
                        [float("-inf"), -1.0, 0.0, 1.0, float("inf")],
                        device=dev,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    out = lvp.snr_inverse(snr)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertEqual(out[0].item(), -1.0)
                    self.assertEqual(out[2].item(), 0.0)
                    self.assertEqual(out[-1].item(), 1.0)
                    torch.testing.assert_close(out[1], -out[3], rtol=0.0, atol=0.0)

                    (grad,) = torch.autograd.grad(out.sum(), (snr,))
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertEqual(grad[0].item(), 0.0)
                    self.assertEqual(grad[-1].item(), 0.0)
                    torch.testing.assert_close(grad[1], grad[3], rtol=0.0, atol=0.0)

    def test_half_and_bfloat16_finite_values_match_float64_rounded_oracle(self) -> None:
        lvp = LinearVPScheduler()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(device=dev, dtype=dtype):
                    raw = torch.arange(-32768, 32768, device=dev, dtype=torch.int32)
                    x = raw.to(dtype=torch.int16).view(dtype)
                    x = x[torch.isfinite(x)]
                    actual = lvp.snr_inverse(x)
                    x64 = x.to(dtype=torch.float64)
                    expected = (x64 / torch.hypot(x64, torch.ones_like(x64))).to(
                        dtype=dtype
                    )
                    self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
