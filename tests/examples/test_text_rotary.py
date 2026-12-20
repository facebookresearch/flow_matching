# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import os
import sys
import types
import unittest
from contextlib import contextmanager
from typing import Iterator

import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_TEXT_DIR = os.path.join(_REPO_ROOT, "examples", "text")
_ROTARY_PATH = os.path.join(_TEXT_DIR, "model", "rotary.py")


@contextmanager
def _load_rotary_module() -> Iterator[types.ModuleType]:
    had_einops = "einops" in sys.modules
    prev_einops = sys.modules.get("einops")
    stubbed = False
    if not had_einops and importlib.util.find_spec("einops") is None:
        einops_stub = types.ModuleType("einops")
        einops_stub.repeat = lambda tensor, *a, **kw: tensor  # type: ignore[attr-defined]
        sys.modules["einops"] = einops_stub
        stubbed = True
    try:
        spec = importlib.util.spec_from_file_location(
            "_test_examples_text_rotary", _ROTARY_PATH
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        if stubbed:
            if prev_einops is None:
                sys.modules.pop("einops", None)
            else:
                sys.modules["einops"] = prev_einops


class TestTextRotaryCache(unittest.TestCase):
    def test_rotary_cache_rebuilds_on_dtype_and_inference_mode_transitions(
        self,
    ) -> None:
        with _load_rotary_module() as rotary_mod:
            rotary = rotary_mod.Rotary(dim=16)
            self.assertEqual(list(rotary.state_dict().keys()), ["inv_freq"])

            x_f32 = torch.zeros(2, 16, 3, 4, 16, dtype=torch.float32)
            with torch.inference_mode():
                cos1, sin1 = rotary(x_f32)
            self.assertEqual(cos1.dtype, torch.float32)
            self.assertFalse(cos1.is_inference())
            self.assertFalse(sin1.is_inference())
            self.assertEqual(list(rotary.state_dict().keys()), ["inv_freq"])

            # Moving to float64 with identical seq_len must invalidate cache.
            rotary.to(dtype=torch.float64)
            cos2, sin2 = rotary(x_f32.double())
            self.assertEqual(cos2.dtype, torch.float64)
            self.assertEqual(sin2.dtype, torch.float64)
            # Value channel (qkv index 2) must remain identity (cos=1, sin=0).
            torch.testing.assert_close(
                cos2[:, :, 2], torch.ones_like(cos2[:, :, 2]), rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                sin2[:, :, 2], torch.zeros_like(sin2[:, :, 2]), rtol=0.0, atol=0.0
            )

    def test_rotary_cache_invalidates_on_load_state_dict_including_parent_module(
        self,
    ) -> None:
        with _load_rotary_module() as rotary_mod:
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))
            for device in devices:
                with self.subTest(device=device.type):
                    parent = torch.nn.Sequential(
                        rotary_mod.Rotary(dim=16, base=10_000)
                    ).to(device)
                    alt_parent = torch.nn.Sequential(
                        rotary_mod.Rotary(dim=16, base=500)
                    ).to(device)
                    x = torch.zeros(2, 128, 3, 4, 16, device=device)

                    # Warm cache with base=10_000.
                    cos_old, sin_old = parent[0](x)
                    # Loading parent state_dict with new inv_freq must clear cached cos/sin.
                    parent.load_state_dict(alt_parent.state_dict())
                    cos_loaded, sin_loaded = parent[0](x)
                    cos_ref, sin_ref = alt_parent[0](x)

                    self.assertFalse(torch.equal(cos_loaded, cos_old))
                    self.assertTrue(torch.equal(cos_loaded, cos_ref))
                    self.assertTrue(torch.equal(sin_loaded, sin_ref))

    def test_rotary_cache_invalidates_on_roundtrip_dtype_cast_and_compile_inference(
        self,
    ) -> None:
        with _load_rotary_module() as rotary_mod:
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))
            for device in devices:
                with self.subTest(case="bf16_roundtrip", device=device.type):
                    rotary = rotary_mod.Rotary(dim=64).to(device)
                    x = torch.zeros(1, 1024, 3, 1, 64, device=device)
                    # Warm FP32 cache, then quantize inv_freq via .bfloat16().float()
                    # without an intervening forward call.
                    _ = rotary(x)
                    rotary = rotary.bfloat16().float()
                    cos_after, _ = rotary(x)
                    t = torch.arange(1024, device=device, dtype=rotary.inv_freq.dtype)
                    expected_cos = torch.cos(t[:, None] * rotary.inv_freq[None, :])
                    torch.testing.assert_close(
                        cos_after[0, :, 0, 0, :32],
                        expected_cos,
                        rtol=1e-5,
                        atol=1e-6,
                    )

                for low_dtype, max_tol in (
                    (torch.bfloat16, 5e-3),
                    (torch.float16, 1e-3),
                ):
                    with self.subTest(
                        case="low_prec_long_seq",
                        dtype=str(low_dtype),
                        device=device.type,
                    ):
                        rotary = rotary_mod.Rotary(dim=32).to(device)
                        x_f32 = torch.zeros(1, 1024, 3, 2, 32, device=device)
                        # Compare against an independent float64 unquantized reference.
                        ref_rotary = rotary_mod.Rotary(dim=32).to(
                            device=device, dtype=torch.float64
                        )
                        ref_cos, ref_sin = ref_rotary(x_f32.double())

                        _ = rotary(x_f32)
                        rotary = rotary.to(low_dtype)
                        cos_low, sin_low = rotary(x_f32.to(low_dtype))
                        self.assertEqual(cos_low.dtype, low_dtype)
                        self.assertEqual(sin_low.dtype, low_dtype)
                        cos_rows = cos_low[0, :, 0, 0, :16]
                        self.assertEqual(torch.unique(cos_rows, dim=0).shape[0], 1024)
                        self.assertLess(
                            (cos_low.double() - ref_cos).abs().max().item(), max_tol
                        )
                        self.assertLess(
                            (sin_low.double() - ref_sin).abs().max().item(), max_tol
                        )
                        self.assertNotEqual(
                            cos_rows[256, 0].item(), cos_rows[257, 0].item()
                        )
                        # Partial strict=False load omitting inv_freq must preserve
                        # unquantized _inv_freq_fp32 accuracy.
                        rotary.load_state_dict({}, strict=False)
                        cos_partial, _ = rotary(x_f32.to(low_dtype))
                        self.assertLess(
                            (cos_partial.double() - ref_cos).abs().max().item(), max_tol
                        )
                        # Loading an FP32 base=500 state_dict AFTER casting to low_dtype
                        # (and BEFORE casting) must preserve unquantized base=500 accuracy.
                        ref_500 = rotary_mod.Rotary(dim=32, base=500).to(
                            device=device, dtype=torch.float64
                        )
                        ref_500_cos, _ = ref_500(x_f32.double())
                        ckpt_500 = rotary_mod.Rotary(dim=32, base=500).state_dict()
                        r_after = rotary_mod.Rotary(dim=32).to(
                            device=device, dtype=low_dtype
                        )
                        r_after.load_state_dict(ckpt_500)
                        cos_after_500, _ = r_after(x_f32.to(low_dtype))
                        self.assertLess(
                            (cos_after_500.double() - ref_500_cos).abs().max().item(),
                            max_tol,
                        )
                        r_before = rotary_mod.Rotary(dim=32).to(device=device)
                        r_before.load_state_dict(ckpt_500)
                        r_before = r_before.to(low_dtype)
                        cos_before_500, _ = r_before(x_f32.to(low_dtype))
                        self.assertLess(
                            (cos_before_500.double() - ref_500_cos).abs().max().item(),
                            max_tol,
                        )
                        # Compiled fullgraph=True path must also pass for bf16/fp16.
                        compiled_low = torch.compile(
                            r_after, backend="aot_eager", fullgraph=True
                        )
                        try:
                            cos_cl, _ = compiled_low(x_f32[:, :32].to(low_dtype))
                            self.assertEqual(cos_cl.dtype, low_dtype)
                        finally:
                            torch._dynamo.reset()

                if device.type == "cuda":
                    r_dev = rotary_mod.Rotary(dim=32).to("cuda")
                    self.assertEqual(r_dev._inv_freq_fp32.device, r_dev.inv_freq.device)
                    r_dev = r_dev.to("cpu")
                    self.assertEqual(r_dev._inv_freq_fp32.device, r_dev.inv_freq.device)

                with self.subTest(case="to_empty_recurse", device=device.type):
                    rotary = rotary_mod.Rotary(dim=64).to(device)
                    _ = rotary(torch.zeros(1, 16, 3, 1, 64, device=device))
                    self.assertIsNotNone(rotary.cos_cached)
                    rotary.to_empty(device=device)
                    self.assertIsNone(rotary.cos_cached)
                    self.assertIsNone(rotary.sin_cached)

                for warm_eager in (False, True):
                    with self.subTest(
                        case="compile_inference_to_grad",
                        warm_eager=warm_eager,
                        device=device.type,
                    ):
                        rotary = rotary_mod.Rotary(dim=16).to(device)
                        x = torch.zeros(2, 32, 3, 2, 16, device=device)
                        if warm_eager:
                            with torch.inference_mode():
                                _ = rotary(x)
                        compiled = torch.compile(
                            rotary, backend="aot_eager", fullgraph=True
                        )
                        try:
                            with torch.inference_mode():
                                _ = compiled(x)
                            cos_grad, sin_grad = compiled(x)
                            self.assertFalse(cos_grad.is_inference())
                            self.assertFalse(sin_grad.is_inference())
                            w = torch.nn.Parameter(torch.ones_like(cos_grad))
                            (cos_grad * w).sum().backward()
                            self.assertIsNotNone(w.grad)
                        finally:
                            torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rotary_cache_rebuilds_after_cpu_to_cuda_move_same_seq_len(self) -> None:
        with _load_rotary_module() as rotary_mod:
            rotary = rotary_mod.Rotary(dim=16)
            x_cpu = torch.zeros(3, 128, 3, 4, 16, device="cpu")
            cos_cpu, sin_cpu = rotary(x_cpu)
            self.assertEqual(cos_cpu.device.type, "cpu")
            self.assertEqual(sin_cpu.device.type, "cpu")

            rotary = rotary.to("cuda")
            x_cuda = x_cpu.to("cuda")
            cos_cuda, sin_cuda = rotary(x_cuda)
            self.assertEqual(cos_cuda.device.type, "cuda")
            self.assertEqual(sin_cuda.device.type, "cuda")
            torch.testing.assert_close(cos_cuda.cpu(), cos_cpu, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(sin_cuda.cpu(), sin_cpu, rtol=1e-5, atol=1e-6)
            # Cache must remain rank-local (never registered as a DDP buffer).
            self.assertEqual(list(rotary.state_dict().keys()), ["inv_freq"])


if __name__ == "__main__":
    unittest.main()
