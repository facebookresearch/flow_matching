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

    def test_unsorted_duplicates_exact_tie_breaking_vmap_and_subquadratic_memory(
        self,
    ) -> None:
        # 1. Exact first-index tie-breaking on unsorted + duplicate grids verified
        # via autograd gradients w.r.t. t_discretization (proving exact index choice).
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(tie_device=dev):
                # Tie at 0.5 between 0.0 (first at idx 1, dup at idx 2) and 1.0 (idx 0):
                # argmin must pick idx 0 (1.0), NOT idx 1 (0.0); query -1.0 must pick
                # idx 1 (first 0.0), NOT idx 2 (second 0.0).
                d = torch.tensor(
                    [1.0, 0.0, 0.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                q = torch.tensor([0.5, -1.0, 2.0], device=dev, dtype=torch.float64)
                out = get_nearest_times(q, d)
                torch.testing.assert_close(
                    out,
                    torch.tensor([1.0, 0.0, 1.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
                (g_d,) = torch.autograd.grad(out.sum(), (d,))
                torch.testing.assert_close(
                    g_d,
                    torch.tensor([2.0, 1.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

                # Right-clamped duplicate: query 5.0 must pick first occurrence of 1.0 (idx 1).
                d2 = torch.tensor(
                    [0.0, 1.0, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out2 = get_nearest_times(
                    torch.tensor([5.0], device=dev, dtype=torch.float64), d2
                )
                (g_d2,) = torch.autograd.grad(out2.sum(), (d2,))
                torch.testing.assert_close(
                    g_d2,
                    torch.tensor([0.0, 1.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

                # Same-side float64 subtraction rounding plateau: q=1.0 with
                # d=[0.0, 2**-56] selects the mathematically closer bracketing
                # neighbor 2**-56 (idx 1) rather than tying at rounded dist 1.0.
                d_plat = torch.tensor(
                    [0.0, 2.0**-56],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_plat = get_nearest_times(
                    torch.tensor([1.0], device=dev, dtype=torch.float64), d_plat
                )
                self.assertEqual(out_plat.item(), 2.0**-56)
                (g_plat,) = torch.autograd.grad(out_plat.sum(), (d_plat,))
                torch.testing.assert_close(
                    g_plat,
                    torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

                # Two-sided float64 rounding plateau: q=0.5 with unsorted
                # d=[0.0, 1.0, 2**-56] has rounded distances all equal to 0.5;
                # TwoSum residual selects the mathematically closest 2**-56 (idx 2).
                for dt_two in (torch.float64, torch.float32):
                    d_two = torch.tensor(
                        [0.0, 1.0, 2.0**-56],
                        device=dev,
                        dtype=dt_two,
                        requires_grad=True,
                    )
                    out_two = get_nearest_times(
                        torch.tensor([0.5], device=dev, dtype=dt_two), d_two
                    )
                    self.assertEqual(out_two.item(), d_two[2].item())
                    (g_two,) = torch.autograd.grad(out_two.sum(), (d_two,))
                    torch.testing.assert_close(
                        g_two,
                        torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=dt_two),
                        rtol=0.0,
                        atol=0.0,
                    )

                    # Upper-closer two-sided rounding plateau: q=0.5 with
                    # d=[-(2**-56), 1.0] has |0.5 - 1.0| = 0.5 < 0.5 + 2**-56,
                    # so e_lo == e_hi is False and upper neighbor 1.0 (idx 1) wins.
                    d_up = torch.tensor(
                        [-(2.0**-56), 1.0],
                        device=dev,
                        dtype=dt_two,
                        requires_grad=True,
                    )
                    out_up = get_nearest_times(
                        torch.tensor([0.5], device=dev, dtype=dt_two), d_up
                    )
                    self.assertEqual(out_up.item(), 1.0)
                    (g_up,) = torch.autograd.grad(out_up.sum(), (d_up,))
                    torch.testing.assert_close(
                        g_up,
                        torch.tensor([0.0, 1.0], device=dev, dtype=dt_two),
                        rtol=0.0,
                        atol=0.0,
                    )

                # Overflowing query above a duplicated maximum (v_lo == v_hi,
                # both distances +inf, TwoSum residuals NaN): must still pick
                # the first duplicate (idx 0 -> grad [1, 0, 0]).
                d_ovf = torch.tensor(
                    [-1e308, -1e308, -1.1e308],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_ovf = get_nearest_times(
                    torch.tensor([1e308], device=dev, dtype=torch.float64), d_ovf
                )
                (g_ovf,) = torch.autograd.grad(out_ovf.sum(), (d_ovf,))
                torch.testing.assert_close(
                    g_ovf,
                    torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )

                # Lower-neighbor duplicate first-index lookup (interior query
                # strictly between duplicate lower value and higher value): must
                # select index 0 for both autograd gradient and signed -0.0.
                d_lo_dup = torch.tensor(
                    [0.0, 0.0, 1.0],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out_lo_dup = get_nearest_times(
                    torch.tensor([0.1], device=dev, dtype=torch.float64), d_lo_dup
                )
                (g_lo_dup,) = torch.autograd.grad(out_lo_dup.sum(), (d_lo_dup,))
                torch.testing.assert_close(
                    g_lo_dup,
                    torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=0.0,
                )
                out_neg0 = get_nearest_times(
                    torch.tensor([0.25], device=dev, dtype=torch.float32),
                    torch.tensor([-0.0, 0.0, 1.0], device=dev, dtype=torch.float32),
                )
                self.assertTrue(
                    bool(torch.signbit(out_neg0).item()),
                    msg="Expected -0.0 (first index of duplicate run)",
                )

                # vmap over (0, 0) and (None, 0) must produce zero UserWarnings.
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("error", UserWarning)
                    qb = torch.tensor(
                        [[0.5, -1.0], [0.5, 5.0]], device=dev, dtype=torch.float32
                    )
                    db = torch.tensor(
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
                        device=dev,
                        dtype=torch.float32,
                    )
                    out_v = torch.vmap(get_nearest_times, in_dims=(0, 0))(qb, db)
                    torch.testing.assert_close(
                        out_v,
                        torch.tensor(
                            [[1.0, 0.0], [0.0, 1.0]], device=dev, dtype=torch.float32
                        ),
                        rtol=0.0,
                        atol=0.0,
                    )
                    out_vn = torch.vmap(get_nearest_times, in_dims=(None, 0))(
                        torch.tensor([0.1, 0.7, 0.4], device=dev, dtype=torch.float32),
                        torch.tensor(
                            [[0.0, 0.5, 1.0], [0.2, 0.3, 0.9]],
                            device=dev,
                            dtype=torch.float32,
                        ),
                    )
                    torch.testing.assert_close(
                        out_vn,
                        torch.tensor(
                            [[0.0, 0.5, 0.5], [0.2, 0.9, 0.3]],
                            device=dev,
                            dtype=torch.float32,
                        ),
                        rtol=0.0,
                        atol=0.0,
                    )
                    # Non-zero batch dims with physically contiguous batch-last tensors
                    # (in_dims=(None, 1), (1, None), (1, 1), (0, 1), (1, 0)) and strided
                    # views must emit zero searchsorted UserWarnings. Because PyTorch
                    # uses TORCH_WARN_ONCE per process, verify the batch-last cases in
                    # fresh interpreters so an earlier warning cannot mask regressions.
                    q_1d = torch.tensor(
                        [0.1, 0.7, 0.4], device=dev, dtype=torch.float32
                    )
                    d_last = (
                        torch.tensor(
                            [[0.0, 0.5, 1.0], [0.2, 0.3, 0.9]],
                            device=dev,
                            dtype=torch.float32,
                        )
                        .t()
                        .contiguous()
                    )
                    q_last = (
                        torch.tensor(
                            [[0.5, -1.0], [0.5, 5.0]], device=dev, dtype=torch.float32
                        )
                        .t()
                        .contiguous()
                    )
                    db_last = db.t().contiguous()
                    out_n1 = torch.vmap(get_nearest_times, in_dims=(None, 1))(
                        q_1d, d_last
                    )
                    torch.testing.assert_close(out_n1, out_vn, rtol=0.0, atol=0.0)
                    out_11 = torch.vmap(get_nearest_times, in_dims=(1, 1))(
                        q_last, db_last
                    )
                    torch.testing.assert_close(out_11, out_v, rtol=0.0, atol=0.0)
                    out_01 = torch.vmap(get_nearest_times, in_dims=(0, 1))(qb, db_last)
                    torch.testing.assert_close(out_01, out_v, rtol=0.0, atol=0.0)
                    out_10 = torch.vmap(get_nearest_times, in_dims=(1, 0))(q_last, db)
                    torch.testing.assert_close(out_10, out_v, rtol=0.0, atol=0.0)
                    out_1n = torch.vmap(get_nearest_times, in_dims=(1, None))(
                        q_last, db[0]
                    )
                    torch.testing.assert_close(
                        out_1n,
                        torch.tensor(
                            [[1.0, 0.0], [1.0, 1.0]], device=dev, dtype=torch.float32
                        ),
                        rtol=0.0,
                        atol=0.0,
                    )
                    # Non-contiguous strided eager views (float64).
                    q_strided = torch.tensor(
                        [0.1, 9.0, 0.7, 9.0, 0.4], device=dev, dtype=torch.float64
                    )[::2]
                    d_strided = torch.tensor(
                        [0.0, 9.0, 0.5, 9.0, 1.0], device=dev, dtype=torch.float64
                    )[::2]
                    torch.testing.assert_close(
                        get_nearest_times(q_strided, d_strided),
                        torch.tensor([0.0, 0.5, 0.5], device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=0.0,
                    )

                import subprocess
                import sys

                for in_dims in ((None, 1), (1, None), (1, 1)):
                    sub_code = (
                        "import warnings, torch\n"
                        "from flow_matching.solver.utils import get_nearest_times\n"
                        f"dev = torch.device({str(dev)!r})\n"
                        "q = torch.tensor([[0.1, 0.7, 0.4], [0.6, 0.2, 0.9]], device=dev)\n"
                        "d = torch.tensor([[0.0, 0.5, 1.0, 0.3], [0.2, 0.3, 0.9, 0.0]], device=dev)\n"
                        f"in_dims = {in_dims!r}\n"
                        "qa = q.t().contiguous() if in_dims[0] == 1 else q[0]\n"
                        "da = d.t().contiguous() if in_dims[1] == 1 else d[0]\n"
                        "warnings.filterwarnings('error', message='.*searchsorted.*', category=UserWarning)\n"
                        "out = torch.vmap(get_nearest_times, in_dims=in_dims)(qa, da)\n"
                        "ref = torch.stack([get_nearest_times(q[i] if in_dims[0] == 1 else q[0], "
                        "d[i] if in_dims[1] == 1 else d[0]) for i in range(2)])\n"
                        "assert torch.equal(out, ref)\n"
                    )
                    res = subprocess.run(
                        [sys.executable, "-c", sub_code],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode,
                        0,
                        msg=f"in_dims={in_dims}, dev={dev}: {res.stderr[-400:]}",
                    )

        # make_fx(..., tracing_mode="real") must trace cleanly via proxy-mode guard.
        from torch.fx.experimental.proxy_tensor import make_fx

        gm_real = make_fx(get_nearest_times, tracing_mode="real")(
            torch.tensor([0.25, 0.75]), torch.tensor([0.0, 0.5, 1.0])
        )
        torch.testing.assert_close(
            gm_real(torch.tensor([0.25, 0.75]), torch.tensor([0.0, 0.5, 1.0])),
            torch.tensor([0.0, 0.5]),
            rtol=0.0,
            atol=0.0,
        )

        # 2. Subquadratic memory: on CUDA (N=2000, M=10000), O(N*M) float64
        # allocates ~458 MiB while O((N+M) log M) stays well below 10 MiB.
        if torch.cuda.is_available():
            cuda_dev = torch.device("cuda")
            q_big = torch.linspace(0.0, 1.0, 2000, device=cuda_dev, dtype=torch.float32)
            d_big = torch.linspace(
                0.0, 1.0, 10000, device=cuda_dev, dtype=torch.float32
            )
            torch.cuda.synchronize()
            b0 = torch.cuda.memory_allocated(cuda_dev)
            torch.cuda.reset_peak_memory_stats(cuda_dev)
            out_big = get_nearest_times(q_big, d_big)
            torch.cuda.synchronize()
            peak_mb = (torch.cuda.max_memory_allocated(cuda_dev) - b0) / (1024**2)
            self.assertEqual(out_big.shape, (2000,))
            self.assertLess(peak_mb, 10.0)


if __name__ == "__main__":
    unittest.main()
