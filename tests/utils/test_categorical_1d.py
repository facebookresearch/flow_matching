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


if __name__ == "__main__":
    unittest.main()
