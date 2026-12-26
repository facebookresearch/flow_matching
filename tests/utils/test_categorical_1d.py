# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.utils import categorical


class TestCategoricalSamplerEdgeCases(unittest.TestCase):
    """Regression tests for 1-D support, validation, and dynamic compile in categorical()."""

    def test_1d_probability_vector_returns_scalar_matching_distribution(self) -> None:
        probs = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(201)
            sample = categorical(probs)
        self.assertEqual(sample.shape, ())
        self.assertEqual(sample.dtype, torch.long)
        self.assertEqual(sample.item(), 1)

        probs_mix = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(202)
            draws = torch.stack([categorical(probs_mix) for _ in range(4000)])
        freqs = torch.bincount(draws, minlength=3).double() / 4000.0
        torch.testing.assert_close(freqs, probs_mix, rtol=0.0, atol=0.04)

    def test_invalid_inputs_raise_expected_errors(self) -> None:
        with self.assertRaises(ValueError):
            categorical(torch.tensor(1.0))
        with self.assertRaises(ValueError):
            categorical(torch.empty(2, 0))
        for bad_dtype in (torch.int32, torch.int64, torch.bool, torch.complex64):
            with self.subTest(bad_dtype=bad_dtype):
                with self.assertRaises(RuntimeError):
                    categorical(torch.empty(0, 3, dtype=bad_dtype))
                with self.assertRaises(RuntimeError):
                    categorical(torch.ones(2, 3, dtype=bad_dtype))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_1d_and_empty_on_cuda(self) -> None:
        dev = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        probs = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
        with torch.random.fork_rng(devices=[dev_idx]):
            torch.cuda.manual_seed(204)
            out = categorical(probs)
        self.assertEqual(out.device.type, "cuda")
        self.assertEqual(out.shape, ())
        self.assertEqual(out.item(), 2)

        out_empty = categorical(torch.empty(0, 3, device=dev, dtype=torch.float32))
        self.assertEqual(out_empty.device.type, "cuda")
        self.assertEqual(out_empty.shape, (0,))
        self.assertEqual(out_empty.dtype, torch.long)

    def test_dynamic_compile_masked_empty_and_nonempty_rows_in_one_graph(self) -> None:
        try:
            torch._dynamo.reset()
            with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
                compiled = torch.compile(
                    lambda p, m: categorical(p[m]),
                    dynamic=True,
                    fullgraph=True,
                    backend="aot_eager",
                )
                probs = torch.tensor([[0.0, 1.0]], dtype=torch.float32).expand(10, 2)
                idx = torch.arange(10)
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(205)
                    for count in (6, 0, 1, 9):
                        out = compiled(probs, idx < count)
                        self.assertEqual(out.shape, (count,))
                        self.assertEqual(out.dtype, torch.long)
                        if count > 0:
                            self.assertTrue((out == 1).all())
        finally:
            torch._dynamo.reset()

        # Dynamic masking along the category axis must not guard on Eq(u0, 0).
        if getattr(torch, "_check", None) is not None:
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                p_eye = torch.eye(2, 4, device=dev)
                idx_cat = torch.arange(4, device=dev)
                fork_devs = [] if dev == "cpu" else [torch.cuda.current_device()]
                try:
                    torch._dynamo.reset()
                    with torch._dynamo.config.patch(
                        capture_dynamic_output_shape_ops=True
                    ):
                        compiled_cat = torch.compile(
                            lambda p, m: categorical(p[:, m]),
                            dynamic=True,
                            fullgraph=True,
                            backend="aot_eager",
                        )
                        with torch.random.fork_rng(devices=fork_devs):
                            if dev == "cpu":
                                torch.default_generator.manual_seed(206)
                            else:
                                torch.cuda.manual_seed(206)
                            for k in (3, 2, 4):
                                out_k = compiled_cat(p_eye, idx_cat < k)
                                self.assertEqual(out_k.tolist(), [0, 1])
                finally:
                    torch._dynamo.reset()

    def test_subnormal_and_large_unnormalized_weights_never_bias_or_sample_zero(
        self,
    ) -> None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for dev in devices:
            fork_devs = [torch.cuda.current_device()] if dev == "cuda" else []
            with self.subTest(device=dev), torch.random.fork_rng(devices=fork_devs):
                if dev == "cuda":
                    torch.cuda.manual_seed(301)
                else:
                    torch.default_generator.manual_seed(301)
                # 1. Subnormal FP32 [0, 2^-149, 2^-149] and FP64 [0, 2^-1074, 2^-1074]
                #    must NEVER sample zero-weight token 0 and must stay ~50/50!
                for dt, sub in (
                    (torch.float32, 2.0**-149),
                    (torch.float64, 2.0**-1074),
                ):
                    w_sub = torch.tensor(
                        [[0.0, sub, sub]], dtype=dt, device=dev
                    ).expand(8192, 3)
                    draws = categorical(w_sub)
                    self.assertEqual(int((draws == 0).sum().item()), 0)
                    c1 = int((draws == 1).sum().item())
                    self.assertAlmostEqual(c1 / 8192.0, 0.5, delta=0.04)

                # 2. Large unnormalized weights [1e38]*4 & [2e38, 2e38, 0] must NOT
                #    overflow internal cumsum into skewed distributions!
                w_big4 = torch.full((8192, 4), 1e38, dtype=torch.float32, device=dev)
                d_big4 = categorical(w_big4)
                for tok in range(4):
                    self.assertAlmostEqual(
                        int((d_big4 == tok).sum().item()) / 8192.0, 0.25, delta=0.03
                    )
                w_big2 = torch.tensor(
                    [[2e38, 2e38, 0.0]], dtype=torch.float32, device=dev
                ).expand(8192, 3)
                d_big2 = categorical(w_big2)
                self.assertEqual(int((d_big2 == 2).sum().item()), 0)
                self.assertAlmostEqual(
                    int((d_big2 == 0).sum().item()) / 8192.0, 0.5, delta=0.04
                )

                # 3. Rows with large positive + tiny negative weights must STILL be
                #    rejected (never underflowed to -0.0 and silently accepted). Run on
                #    CPU because CUDA torch.multinomial aborts the device context via a
                #    device-side assert on negative probabilities.
                if dev == "cpu":
                    neg_cases = [
                        (
                            torch.float32,
                            [torch.finfo(torch.float32).max, -(2.0**-149)],
                        ),
                        (torch.float32, [1e38, -1e-10]),
                        (
                            torch.float64,
                            [torch.finfo(torch.float64).max, -(2.0**-1074)],
                        ),
                        (torch.float64, [1e308, -1e-20]),
                        (torch.float16, [65504.0, -(2.0**-24)]),
                    ]
                    for neg_dt, neg_vals in neg_cases:
                        w_neg = torch.tensor([neg_vals], dtype=neg_dt, device=dev)
                        # CPU PyTorch 2.1.x raises NotImplementedError for half multinomial;
                        # newer builds raise RuntimeError for negative probabilities.
                        with self.assertRaises((RuntimeError, NotImplementedError)):
                            categorical(w_neg)

                # 4. Ordinary FP16 probability simplexes: on CUDA stay bitwise unscaled
                #    matching torch.multinomial(p_h); on CPU promote to float32 so zero-prob
                #    classes are NEVER sampled (and PyTorch 2.1.x CPU works without error)!
                p_h = torch.tensor(
                    [0.1, 0.2, 0.3, 0.4], dtype=torch.float16, device=dev
                ).expand(4096, 4)
                p_h_ref = p_h.float() if dev == "cpu" else p_h
                with torch.random.fork_rng(devices=fork_devs):
                    if dev == "cuda":
                        torch.cuda.manual_seed(213)
                    else:
                        torch.default_generator.manual_seed(213)
                    ref_h = torch.multinomial(p_h_ref, 1, replacement=True).squeeze(-1)
                with torch.random.fork_rng(devices=fork_devs):
                    if dev == "cuda":
                        torch.cuda.manual_seed(213)
                    else:
                        torch.default_generator.manual_seed(213)
                    got_h = categorical(p_h)
                self.assertTrue(torch.equal(got_h, ref_h))

                # CPU float16 masked softmax over 50k tokens with half -inf must NEVER
                # sample any zero-probability class (catches PyTorch 2.2-2.14 CPU half bug)!
                if dev == "cpu":
                    logits_50k = torch.zeros(1, 50000, dtype=torch.float16)
                    logits_50k[:, :25000] = float("-inf")
                    probs_50k = logits_50k.softmax(dim=-1).expand(64, 50000)
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(20)
                        draws_50k = categorical(probs_50k)
                    self.assertTrue((draws_50k >= 25000).all().item())
                    # Also sparse single-mass half vector (8192 tokens, p[-1]=1.0)!
                    p_one = torch.zeros(64, 8192, dtype=torch.float16)
                    p_one[:, -1] = 1.0
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(20)
                        self.assertTrue((categorical(p_one) == 8191).all().item())

                # 5. Large chunked table (> 2M elements) stays vmap-safe (no in-place slice write)!
                p_vmap = torch.full(
                    (2, 4097, 512), 1.0 / 512.0, dtype=torch.float32, device=dev
                )
                out_vmap = torch.func.vmap(categorical, randomness="different")(p_vmap)
                self.assertEqual(tuple(out_vmap.shape), (2, 4097))
                self.assertEqual(out_vmap.dtype, torch.long)


if __name__ == "__main__":
    unittest.main()
