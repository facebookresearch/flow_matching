# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler


class TestMixturePosteriorToVelocityDtypes(unittest.TestCase):
    """Regression tests for integer token dtype handling in posterior_to_velocity."""

    def test_integer_token_dtypes_match_independent_oracle_on_cpu_and_cuda(
        self,
    ) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        int_dtypes = [
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ]
        for extra_name in ("uint16", "uint32", "uint64"):
            extra_dt = getattr(torch, extra_name, None)
            if extra_dt is not None:
                int_dtypes.append(extra_dt)

        for dev in devices:
            logits = torch.tensor(
                [[[1.0, -0.5, 0.2, 0.0], [-1.0, 2.0, 0.3, -0.2]]],
                device=dev,
                dtype=torch.float32,
            )
            t = torch.tensor([0.4], device=dev, dtype=torch.float32)
            x_ref = torch.tensor([[0, 3]], device=dev, dtype=torch.int64)
            expected = (1.0 / (1.0 - t))[:, None, None] * (
                torch.softmax(logits, dim=-1)
                - F.one_hot(x_ref, num_classes=logits.shape[-1])
            )

            for tok_dtype in int_dtypes:
                with self.subTest(device=dev, tok_dtype=tok_dtype):
                    x_t = x_ref.to(dtype=tok_dtype)
                    actual = path.posterior_to_velocity(logits, x_t, t)
                    self.assertEqual(actual.dtype, expected.dtype)
                    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_non_integer_token_dtypes_raise_type_error(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        logits = torch.zeros((2, 3, 4), dtype=torch.float32)
        t = torch.tensor([0.5, 0.5], dtype=torch.float32)
        for bad_dtype in (torch.float32, torch.float64, torch.bool, torch.complex64):
            with self.subTest(bad_dtype=bad_dtype):
                with self.assertRaises(TypeError):
                    path.posterior_to_velocity(
                        logits, torch.zeros((2, 3), dtype=bad_dtype), t
                    )


if __name__ == "__main__":
    unittest.main()
