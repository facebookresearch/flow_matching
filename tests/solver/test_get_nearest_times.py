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

        for int_dtype in (torch.uint8, torch.int32, torch.int64):
            with self.subTest(int_dtype=int_dtype):
                grid = torch.tensor([1, 4, 9], dtype=int_dtype)
                disc = torch.tensor([0, 3, 5, 10], dtype=int_dtype)
                out = get_nearest_times(grid, disc)
                self.assertEqual(out.dtype, int_dtype)
                torch.testing.assert_close(
                    out, torch.tensor([0, 3, 10], dtype=int_dtype), rtol=0, atol=0
                )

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
        for dtype, offset in (
            (torch.float16, 2.0**-13),
            (torch.bfloat16, 2.0**-10),
            (torch.float32, 2.0**-26),
        ):
            with self.subTest(dtype=dtype):
                query = torch.tensor([0.875], dtype=dtype)
                disc = torch.tensor([0.0, offset], dtype=dtype)
                out = get_nearest_times(query, disc)
                self.assertEqual(out.dtype, dtype)
                torch.testing.assert_close(out, disc[1:2], rtol=0.0, atol=0.0)

        out_mixed = get_nearest_times(
            torch.tensor([2048.0], dtype=torch.float16),
            torch.tensor([2049, 2048], dtype=torch.int64),
        )
        self.assertEqual(out_mixed.dtype, torch.int64)
        self.assertEqual(out_mixed.item(), 2048)

        big = 1 << 53
        out_int64 = get_nearest_times(
            torch.tensor([big + 1], dtype=torch.int64),
            torch.tensor([big, big + 1], dtype=torch.int64),
        )
        self.assertEqual(out_int64.dtype, torch.int64)
        self.assertEqual(out_int64.item(), big + 1)

        out_tie = get_nearest_times(
            torch.tensor([0.5], dtype=torch.float32),
            torch.tensor([0.0, 1.0], dtype=torch.float32),
        )
        self.assertEqual(out_tie.item(), 0.0)

    def test_extreme_int64_mixed_range_rejection_and_empty_query_autograd(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        i64_min = torch.iinfo(torch.int64).min
        i64_max = torch.iinfo(torch.int64).max
        big = 1 << 53
        for dev in devices:
            with self.subTest(device=dev):
                out_min = get_nearest_times(
                    torch.tensor([0], device=dev, dtype=torch.int64),
                    torch.tensor([i64_min, 0], device=dev, dtype=torch.int64),
                )
                self.assertEqual(out_min.item(), 0)

                out_max = get_nearest_times(
                    torch.tensor([i64_max], device=dev, dtype=torch.int64),
                    torch.tensor([i64_min, i64_max - 2], device=dev, dtype=torch.int64),
                )
                self.assertEqual(out_max.item(), i64_max - 2)

                out_neg = get_nearest_times(
                    torch.tensor([0], device=dev, dtype=torch.int64),
                    torch.tensor([-1e-30, 0.0], device=dev, dtype=torch.float64),
                )
                self.assertEqual(out_neg.item(), 0.0)

                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([float(big)], device=dev, dtype=torch.float64),
                        torch.tensor([big + 1, big], device=dev, dtype=torch.int64),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([-(big + 1)], device=dev, dtype=torch.int64),
                        torch.tensor(
                            [0.0, float(-big)], device=dev, dtype=torch.float64
                        ),
                    )

                disc_grad = torch.tensor(
                    [0.0, 0.5, 1.0],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                empty_out = get_nearest_times(
                    torch.empty(0, device=dev, dtype=torch.float32), disc_grad
                )
                self.assertTrue(empty_out.requires_grad)
                (g_disc,) = torch.autograd.grad(empty_out.sum(), (disc_grad,))
                torch.testing.assert_close(
                    g_disc, torch.zeros_like(disc_grad), rtol=0.0, atol=0.0
                )

    def test_uint64_rejected_and_mixed_vmap_and_compile_work(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        uint64_dtype = getattr(torch, "uint64", None)
        for dev in devices:
            if uint64_dtype is not None:
                with self.subTest(case="uint64_rejected", device=dev):
                    q_u64 = torch.tensor(
                        [(1 << 64) - 1], device=dev, dtype=uint64_dtype
                    )
                    with self.assertRaises(ValueError):
                        get_nearest_times(q_u64, torch.tensor([0.0, 2.0], device=dev))
                    with self.assertRaises(ValueError):
                        get_nearest_times(
                            q_u64, torch.tensor([0, 2], device=dev, dtype=torch.int64)
                        )

            with self.subTest(case="mixed_vmap_int64", device=dev):
                q_batch = torch.tensor([[0, 1], [1, 0]], device=dev, dtype=torch.int64)
                disc = torch.tensor([0.25, 0.75], device=dev, dtype=torch.float32)
                out = torch.vmap(get_nearest_times, in_dims=(0, None))(q_batch, disc)
                torch.testing.assert_close(
                    out,
                    torch.tensor([[0.25, 0.75], [0.75, 0.25]], device=dev),
                    rtol=0.0,
                    atol=0.0,
                )

            with self.subTest(case="mixed_fullgraph_compile_int32", device=dev):
                try:
                    torch._dynamo.reset()
                    compiled = torch.compile(
                        get_nearest_times, backend="aot_eager", fullgraph=True
                    )
                    out_c = compiled(
                        torch.tensor([0, 1], device=dev, dtype=torch.int32),
                        torch.tensor([0.25, 0.75], device=dev, dtype=torch.float32),
                    )
                    torch.testing.assert_close(
                        out_c,
                        torch.tensor([0.25, 0.75], device=dev),
                        rtol=0.0,
                        atol=0.0,
                    )
                finally:
                    torch._dynamo.reset()

    def test_complex_bool_and_non_finite_inputs_are_rejected(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                with self.assertRaises(TypeError):
                    get_nearest_times(
                        torch.tensor([1 + 5j], device=dev),
                        torch.tensor([0j, 2 + 5j], device=dev),
                    )
                with self.assertRaises(TypeError):
                    get_nearest_times(
                        torch.tensor([True], device=dev),
                        torch.tensor([False, True], device=dev),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([float("nan")], device=dev),
                        torch.tensor([0.25, 0.75], device=dev),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([0.75], device=dev),
                        torch.tensor([0.25, float("nan"), 0.75], device=dev),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([float("inf")], device=dev),
                        torch.tensor([float("-inf"), 0.0, 1.0], device=dev),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.empty(0, device=dev, dtype=torch.float32),
                        torch.tensor([float("nan")], device=dev),
                    )
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.empty(0, device=dev, dtype=torch.float64),
                        torch.tensor([(1 << 53) + 1], device=dev, dtype=torch.int64),
                    )
                # float32 subtraction overflow near 3e38 must resolve via float64.
                out_big = get_nearest_times(
                    torch.tensor([3e38], device=dev, dtype=torch.float32),
                    torch.tensor([-3e38, -2e38], device=dev, dtype=torch.float32),
                )
                self.assertEqual(
                    out_big.item(), torch.tensor(-2e38, dtype=torch.float32).item()
                )

    def test_uint16_and_uint32_queries_and_candidates_work_on_cpu_and_cuda(
        self,
    ) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        uint_dtypes = [
            dt
            for name in ("uint16", "uint32")
            if (dt := getattr(torch, name, None)) is not None
        ]
        for dev in devices:
            for udt in uint_dtypes:
                max_val = torch.iinfo(udt).max
                with self.subTest(device=dev, dtype=udt):
                    # Candidate side (including exact tie and max value).
                    out_cand = get_nearest_times(
                        torch.tensor([1, 3, max_val], device=dev, dtype=torch.int64),
                        torch.tensor([0, 2, 3, max_val], device=dev, dtype=udt),
                    )
                    self.assertEqual(out_cand.dtype, udt)
                    self.assertEqual(out_cand.tolist(), [0, 3, max_val])

                    # Float query with uint16/uint32 candidates.
                    out_flt = get_nearest_times(
                        torch.tensor([0.9, 2.6], device=dev, dtype=torch.float32),
                        torch.tensor([0, 2, 3], device=dev, dtype=udt),
                    )
                    self.assertEqual(out_flt.dtype, udt)
                    self.assertEqual(out_flt.tolist(), [0, 3])

                    # Query side with float candidates.
                    out_q = get_nearest_times(
                        torch.tensor([0, 2], device=dev, dtype=udt),
                        torch.tensor([0.25, 1.75], device=dev, dtype=torch.float32),
                    )
                    self.assertEqual(out_q.dtype, torch.float32)
                    torch.testing.assert_close(
                        out_q,
                        torch.tensor([0.25, 1.75], device=dev, dtype=torch.float32),
                        rtol=0.0,
                        atol=0.0,
                    )

    def test_large_float64_no_overflow_and_meta_fake_tensor_tracing(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(case="float64_1e308", device=dev):
                out = get_nearest_times(
                    torch.tensor([1.0e308], device=dev, dtype=torch.float64),
                    torch.tensor([-1.5e308, -1.0e308], device=dev, dtype=torch.float64),
                )
                torch.testing.assert_close(
                    out,
                    torch.tensor([-1.0e308], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
            with self.subTest(case="float64_subnormal_5e-324", device=dev):
                v = 5e-324
                q_sub = torch.tensor([v], device=dev, dtype=torch.float64)
                d_sub = torch.tensor([0.0, v], device=dev, dtype=torch.float64)
                out_sub = get_nearest_times(q_sub, d_sub)
                self.assertTrue(torch.equal(out_sub, q_sub))

        # Meta tensors trace cleanly without calling .item() on meta storage.
        out_meta = get_nearest_times(
            torch.empty(3, device="meta", dtype=torch.float32),
            torch.empty(5, device="meta", dtype=torch.float32),
        )
        self.assertEqual(out_meta.device.type, "meta")
        self.assertEqual(out_meta.shape, (3,))
        self.assertEqual(out_meta.dtype, torch.float32)

        # FakeTensorMode tracing works cleanly without data-dependent errors.
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            out_fake = get_nearest_times(
                torch.tensor([0.1, 0.9], dtype=torch.float32),
                torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32),
            )
            self.assertEqual(out_fake.shape, (2,))
            self.assertEqual(out_fake.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
