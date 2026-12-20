# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.solver.utils import get_nearest_times


class TestGetNearestTimes(unittest.TestCase):
    """Regression tests for dtype support and validation in get_nearest_times."""

    def test_supports_half_bfloat16_float_int_and_mixed_dtypes_on_cpu(self) -> None:
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                grid = torch.tensor([0.0, 0.24, 0.76, 1.0], dtype=dtype)
                disc = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtype)
                out = get_nearest_times(grid, disc)
                self.assertEqual(out.dtype, dtype)
                expected = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=dtype)
                torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)

        # Integer and unsigned integer tensors.
        for int_dtype in (torch.uint8, torch.int32, torch.int64):
            with self.subTest(int_dtype=int_dtype):
                grid = torch.tensor([1, 4, 9], dtype=int_dtype)
                disc = torch.tensor([0, 3, 5, 10], dtype=int_dtype)
                out = get_nearest_times(grid, disc)
                self.assertEqual(out.dtype, int_dtype)
                torch.testing.assert_close(
                    out, torch.tensor([0, 3, 10], dtype=int_dtype), rtol=0, atol=0
                )

        # Mixed floating dtypes preserve t_discretization.dtype.
        grid_f32 = torch.tensor([0.1, 0.6, 0.9], dtype=torch.float32)
        disc_f64 = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        out_mixed = get_nearest_times(grid_f32, disc_f64)
        self.assertEqual(out_mixed.dtype, torch.float64)
        torch.testing.assert_close(
            out_mixed,
            torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64),
            rtol=0.0,
            atol=0.0,
        )

    def test_empty_time_grid_and_invalid_inputs(self) -> None:
        disc = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
        empty_out = get_nearest_times(torch.empty(0, dtype=torch.float32), disc)
        self.assertEqual(empty_out.shape, (0,))
        self.assertEqual(empty_out.dtype, torch.float32)

        with self.assertRaises(ValueError):
            get_nearest_times(torch.tensor([0.0]), torch.empty(0))
        with self.assertRaises(ValueError):
            get_nearest_times(torch.tensor([[0.0, 0.5]]), disc)
        with self.assertRaises(ValueError):
            get_nearest_times(torch.tensor([0.0]), torch.tensor([[0.0, 1.0]]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_all_floating_dtypes_on_cuda(self) -> None:
        dev = torch.device("cuda")
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                grid = torch.tensor([0.0, 0.24, 0.76, 1.0], device=dev, dtype=dtype)
                disc = torch.tensor(
                    [0.0, 0.25, 0.5, 0.75, 1.0], device=dev, dtype=dtype
                )
                out = get_nearest_times(grid, disc)
                self.assertEqual(out.device.type, "cuda")
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(
                    out,
                    torch.tensor([0.0, 0.25, 0.75, 1.0], device=dev, dtype=dtype),
                    rtol=0.0,
                    atol=0.0,
                )

    def test_low_precision_and_large_int64_do_not_round_away_nearest_neighbor(
        self,
    ) -> None:
        # fp16 / bf16 queries must compute distances in >= float32 so small grid offsets are not rounded away.
        for dtype, offset in ((torch.float16, 2.0**-13), (torch.bfloat16, 2.0**-10)):
            with self.subTest(dtype=dtype):
                query = torch.tensor([0.875], dtype=dtype)
                disc = torch.tensor([0.0, offset], dtype=dtype)
                out = get_nearest_times(query, disc)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, disc[1:2], rtol=0.0, atol=0.0)

        # Mixed fp16 query with int64 grid must resolve exact match without rounding to neighbor.
        out_mixed = get_nearest_times(
            torch.tensor([2048.0], dtype=torch.float16),
            torch.tensor([2049, 2048], dtype=torch.int64),
        )
        self.assertEqual(out_mixed.dtype, torch.int64)
        self.assertEqual(out_mixed.item(), 2048)

        # Pure int64 around 2**53 must keep 1-unit resolution without float64 rounding.
        big = 1 << 53
        out_int64 = get_nearest_times(
            torch.tensor([big + 1], dtype=torch.int64),
            torch.tensor([big, big + 1], dtype=torch.int64),
        )
        self.assertEqual(out_int64.dtype, torch.int64)
        self.assertEqual(out_int64.item(), big + 1)

        # Exact tie selects the first matching grid entry.
        out_tie = get_nearest_times(
            torch.tensor([0.5], dtype=torch.float32),
            torch.tensor([0.0, 1.0], dtype=torch.float32),
        )
        self.assertEqual(out_tie.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
