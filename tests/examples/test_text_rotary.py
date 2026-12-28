# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import importlib.util
import inspect
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from typing import Any, Dict, Iterator

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module spec for {_ROTARY_PATH}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        if stubbed:
            if prev_einops is None:
                sys.modules.pop("einops", None)
            else:
                sys.modules["einops"] = prev_einops


def _ddp_rotary_worker(rank: int, world_size: int, tmpdir: str) -> None:
    store_path = os.path.join(tmpdir, "gloo_store")
    with _load_rotary_module() as rotary_mod:

        class _Wrap(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(1))
                self.rot = rotary_mod.Rotary(dim=32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                cos, _ = self.rot(x)
                return cos * self.scale

        model = _Wrap()
        # Pre-warm a second Rotary updated only via dist.broadcast (never wrapped in
        # DDP) so rank 1's inv_freq._version never changes across the broadcast.
        probe = rotary_mod.Rotary(dim=32)
        x = torch.zeros(1, 64, 3, 2, 32)
        # Pre-warm eager cache before DDP starts.
        _ = model(x)
        _ = probe(x)

        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store_path}",
            rank=rank,
            world_size=world_size,
        )
        try:
            # Phase 1: default DDP(broadcast_buffers=True) syncs rank 0 -> rank 1
            # and clears any pre-warmed eager cache.
            ddp = torch.nn.parallel.DistributedDataParallel(model)
            _ = ddp(x)
            if rank == 0:
                with torch.no_grad():
                    model.rot.inv_freq.copy_(
                        rotary_mod.Rotary(dim=32, base=500).inv_freq
                    )
            out_ddp = ddp(x).detach()

            # Phase 2: version-preserving collective broadcast (matching PyTorch
            # builds where DDP wraps buffer broadcasts in _unsafe_preserve_version_counter).
            if rank == 0:
                with torch.no_grad():
                    ref_250_freq = rotary_mod.Rotary(dim=32, base=250).inv_freq
                    model.rot.inv_freq.copy_(ref_250_freq)
                    probe.inv_freq.copy_(ref_250_freq)
            dist.broadcast(model.rot.inv_freq, src=0)
            ddp_sig = inspect.signature(
                torch.nn.parallel.DistributedDataParallel.__init__
            ).parameters
            ddp_nobuf_kw: Dict[str, Any] = (
                {"forward_sync_buffers": False, "init_sync": False}
                if "forward_sync_buffers" in ddp_sig
                else {"broadcast_buffers": False}
            )
            ddp_nobuf = torch.nn.parallel.DistributedDataParallel(model, **ddp_nobuf_kw)
            out_bcast = ddp_nobuf(x).detach()

            dist.broadcast(probe.inv_freq, src=0)
            out_probe = probe(x)[0].detach()
            dist.barrier()
        finally:
            dist.destroy_process_group()

        # Post-teardown single-rank forward must not reuse any stale pre-DDP cache.
        out_post = model(x).detach()
        out_probe_post = probe(x)[0].detach()
        torch.save(
            {
                "out_ddp": out_ddp,
                "out_bcast": out_bcast,
                "out_post": out_post,
                "out_probe": out_probe,
                "out_probe_post": out_probe_post,
            },
            os.path.join(tmpdir, f"rank_{rank}.pt"),
        )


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
                    # Warm FP32 cache, then round-trip via .bfloat16().float()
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
                        # Independent closed-form float64 oracle (not a second Rotary).
                        def _oracle_cos_sin(dim_v: int, base_v: int, seq_len_v: int):
                            inv_f64 = float(base_v) ** (
                                -torch.arange(
                                    0, dim_v, 2, dtype=torch.float64, device=device
                                )
                                / float(dim_v)
                            )
                            pos64 = torch.arange(
                                seq_len_v, dtype=torch.float64, device=device
                            )
                            ph = torch.einsum("i,j->ij", pos64, inv_f64)
                            return torch.cos(ph), torch.sin(ph)

                        ref_cos_qk, ref_sin_qk = _oracle_cos_sin(32, 10_000, 1024)
                        rotary = rotary_mod.Rotary(dim=32).to(device)
                        x_f32 = torch.zeros(1, 1024, 3, 2, 32, device=device)
                        _ = rotary(x_f32)
                        rotary = rotary.to(low_dtype)
                        x_low = x_f32.to(low_dtype)
                        cos_low, sin_low = rotary(x_low)
                        self.assertEqual(cos_low.dtype, low_dtype)
                        self.assertEqual(sin_low.dtype, low_dtype)
                        cos_rows = cos_low[0, :, 0, 0, :16]
                        sin_rows = sin_low[0, :, 0, 0, :16]
                        self.assertEqual(torch.unique(cos_rows, dim=0).shape[0], 1024)
                        self.assertLess(
                            (cos_rows.double() - ref_cos_qk).abs().max().item(), max_tol
                        )
                        self.assertLess(
                            (sin_rows.double() - ref_sin_qk).abs().max().item(), max_tol
                        )
                        self.assertNotEqual(
                            cos_rows[256, 0].item(), cos_rows[257, 0].item()
                        )

                        # Low-precision checkpoint round-trip (direct & parent module,
                        # self & fresh instance, assign=False & assign=True) must have
                        # ZERO reload drift!
                        for assign_flag in (False, True):
                            sd_direct = copy.deepcopy(rotary.state_dict())
                            rotary.load_state_dict(sd_direct, assign=assign_flag)
                            c_self, s_self = rotary(x_low)
                            self.assertEqual(c_self.dtype, low_dtype)
                            self.assertTrue(torch.equal(c_self, cos_low))
                            self.assertTrue(torch.equal(s_self, sin_low))

                            fresh_parent = torch.nn.Sequential(
                                rotary_mod.Rotary(dim=32).to(
                                    device=device, dtype=low_dtype
                                )
                            )
                            src_parent = torch.nn.Sequential(rotary)
                            sd_parent = copy.deepcopy(src_parent.state_dict())
                            fresh_parent.load_state_dict(sd_parent, assign=assign_flag)
                            c_fp, s_fp = fresh_parent[0](x_low)
                            self.assertEqual(c_fp.dtype, low_dtype)
                            self.assertTrue(torch.equal(c_fp, cos_low))
                            self.assertTrue(torch.equal(s_fp, sin_low))

                        # Loading a genuine FP32 checkpoint with assign=True into a
                        # low-precision module must adopt FP32 output dtype (both with
                        # metadata and for legacy plain dicts); assign=False keeps low_dtype.
                        fp32_src = rotary_mod.Rotary(dim=32, base=500).to(device)
                        fp32_cos_ref, fp32_sin_ref = fp32_src(x_f32)
                        for fp32_sd in (
                            copy.deepcopy(fp32_src.state_dict()),
                            {"inv_freq": fp32_src.inv_freq.detach().clone()},
                        ):
                            r_mixed_asgn = rotary_mod.Rotary(dim=32).to(
                                device=device, dtype=low_dtype
                            )
                            r_mixed_asgn.load_state_dict(
                                copy.deepcopy(fp32_sd), assign=True
                            )
                            c_ma, s_ma = r_mixed_asgn(x_f32)
                            self.assertEqual(c_ma.dtype, torch.float32)
                            self.assertTrue(torch.equal(c_ma, fp32_cos_ref))
                            self.assertTrue(torch.equal(s_ma, fp32_sin_ref))

                            r_mixed_copy = rotary_mod.Rotary(dim=32).to(
                                device=device, dtype=low_dtype
                            )
                            r_mixed_copy.load_state_dict(
                                copy.deepcopy(fp32_sd), assign=False
                            )
                            c_mc, _ = r_mixed_copy(x_low)
                            self.assertEqual(c_mc.dtype, low_dtype)

                        # Partial strict=False load omitting inv_freq must preserve
                        # authoritative float32 inv_freq accuracy.
                        rotary.load_state_dict({}, strict=False)
                        cos_partial, _ = rotary(x_low)
                        self.assertTrue(torch.equal(cos_partial, cos_low))

                        # Loading an FP32 base=500 state_dict AFTER casting to low_dtype
                        # (and BEFORE casting) must match the closed-form base=500 oracle.
                        ref_500_cos, _ = _oracle_cos_sin(32, 500, 1024)
                        ckpt_500 = rotary_mod.Rotary(dim=32, base=500).state_dict()
                        r_after = rotary_mod.Rotary(dim=32).to(
                            device=device, dtype=low_dtype
                        )
                        r_after.load_state_dict(ckpt_500)
                        cos_after_500, _ = r_after(x_low)
                        self.assertLess(
                            (cos_after_500[0, :, 0, 0, :16].double() - ref_500_cos)
                            .abs()
                            .max()
                            .item(),
                            max_tol,
                        )
                        # Reloading r_after from its own state_dict must stay bitwise equal.
                        r_after_reload = rotary_mod.Rotary(dim=32).to(
                            device=device, dtype=low_dtype
                        )
                        r_after_reload.load_state_dict(
                            {k: v.clone() for k, v in r_after.state_dict().items()}
                        )
                        c_500_re, _ = r_after_reload(x_low)
                        self.assertTrue(torch.equal(c_500_re, cos_after_500))

                        r_before = rotary_mod.Rotary(dim=32).to(device=device)
                        r_before.load_state_dict(ckpt_500)
                        r_before = r_before.to(low_dtype)
                        cos_before_500, _ = r_before(x_low)
                        self.assertLess(
                            (cos_before_500[0, :, 0, 0, :16].double() - ref_500_cos)
                            .abs()
                            .max()
                            .item(),
                            max_tol,
                        )
                        # Compiled fullgraph=True path must also pass for bf16/fp16.
                        compiled_low = torch.compile(
                            r_after, backend="aot_eager", fullgraph=True
                        )
                        try:
                            cos_cl, _ = compiled_low(x_low[:, :32])
                            self.assertEqual(cos_cl.dtype, low_dtype)
                        finally:
                            torch._dynamo.reset()

                if device.type == "cuda":
                    r_dev = rotary_mod.Rotary(dim=32).to("cuda").bfloat16()
                    self.assertEqual(r_dev.inv_freq.device.type, "cuda")
                    self.assertEqual(r_dev.inv_freq.dtype, torch.float32)
                    r_dev = r_dev.to("cpu")
                    self.assertEqual(r_dev.inv_freq.device.type, "cpu")

                # Upcast round-trip save/load (.bfloat16().float() -> state_dict ->
                # load -> .bfloat16()) must stay bitwise equal with zero precision loss.
                with self.subTest(case="upcast_save_then_downcast", device=device.type):
                    x_bf = torch.zeros(
                        1, 1024, 3, 2, 32, device=device, dtype=torch.bfloat16
                    )
                    src_r = (
                        rotary_mod.Rotary(dim=32, base=500)
                        .to(device)
                        .bfloat16()
                        .float()
                    )
                    dst_r = rotary_mod.Rotary(dim=32).to(device)
                    dst_r.load_state_dict(src_r.state_dict())
                    self.assertTrue(
                        torch.equal(src_r(x_bf.float())[0], dst_r(x_bf.float())[0])
                    )
                    self.assertTrue(
                        torch.equal(
                            src_r.bfloat16()(x_bf)[0], dst_r.bfloat16()(x_bf)[0]
                        )
                    )
                    # Direct in-place inv_freq.copy_ and register_buffer replacement
                    # after cache warmup must both invalidate the cache immediately.
                    r_mut = rotary_mod.Rotary(dim=32).to(device).bfloat16()
                    _ = r_mut(x_bf)
                    with torch.no_grad():
                        r_mut.inv_freq.copy_(src_r.inv_freq)
                    self.assertTrue(torch.equal(r_mut(x_bf)[0], dst_r(x_bf)[0]))
                    r_mut.register_buffer(
                        "inv_freq",
                        rotary_mod.Rotary(dim=32, base=10_000).inv_freq.to(device),
                    )
                    self.assertFalse(torch.equal(r_mut(x_bf)[0], dst_r(x_bf)[0]))

                    # Compiled call (both cold-first and after warm eager cache) must
                    # clear any pre-warmed eager cache so post-compiled eager calls
                    # never observe a stale cache.
                    r_cmp_warm = rotary_mod.Rotary(dim=32).to(device)
                    _ = r_cmp_warm(x_f32[:, :32])
                    self.assertIsNotNone(r_cmp_warm.cos_cached)
                    compiled_warm = torch.compile(
                        r_cmp_warm, backend="aot_eager", fullgraph=True
                    )
                    try:
                        c_cw, _ = compiled_warm(x_f32[:, :32])
                        self.assertIsNone(r_cmp_warm.cos_cached)
                        # Re-warm eagerly, then replay the ALREADY-COMPILED graph:
                        # epilogue side-effect must still clear the eager cache.
                        _ = r_cmp_warm(x_f32[:, :32])
                        self.assertIsNotNone(r_cmp_warm.cos_cached)
                        c_cw2, _ = compiled_warm(x_f32[:, :32])
                        self.assertIsNone(r_cmp_warm.cos_cached)
                        self.assertTrue(torch.equal(c_cw, c_cw2))
                    finally:
                        torch._dynamo.reset()

                    # Constructing/casting/assigning Rotary inside torch.inference_mode()
                    # must not fail on inference-tensor _version access.
                    with torch.inference_mode():
                        r_inf = rotary_mod.Rotary(dim=32).to(device)
                        c_inf, s_inf = r_inf(x_bf.float()[:, :16])
                        self.assertEqual(c_inf.shape, (1, 16, 3, 1, 32))
                        self.assertEqual(s_inf.shape, (1, 16, 3, 1, 32))
                        r_inf = r_inf.double()
                        c_inf64, _ = r_inf(x_bf.double()[:, :16])
                        self.assertEqual(c_inf64.dtype, torch.float64)
                        r_inf.load_state_dict(
                            {
                                "inv_freq": rotary_mod.Rotary(dim=32, base=500)
                                .inv_freq.to(device)
                                .double()
                            },
                            assign=True,
                        )
                        c_inf500, _ = r_inf(x_bf.double()[:, :16])
                        self.assertFalse(torch.equal(c_inf500, c_inf64))

                    # Dtype-preserving _apply calls (share_memory, live to_empty) must
                    # still run fn on inv_freq even when Rotary is in bfloat16.
                    if device.type == "cpu":
                        r_sm = rotary_mod.Rotary(dim=32).bfloat16()
                        r_sm.share_memory()
                        self.assertTrue(r_sm.inv_freq.is_shared())
                        old_ptr = r_sm.inv_freq.data_ptr()
                        r_sm.to_empty(device="cpu")
                        self.assertNotEqual(r_sm.inv_freq.data_ptr(), old_ptr)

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

    def test_rotary_preserves_fp32_phases_under_amp_autocast(self) -> None:
        with _load_rotary_module() as rotary_mod:
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))

            for device in devices:
                ac_dtypes = (
                    (torch.bfloat16, torch.float16)
                    if device.type == "cuda"
                    else (torch.bfloat16,)
                )
                # Independent closed-form FP32 oracle: positions[:, None] * inv_freq[None, :].
                inv_ref = 1.0 / (
                    10_000.0
                    ** (torch.arange(0, 32, 2, device=device, dtype=torch.float32) / 32)
                )
                pos_ref = torch.arange(1024, device=device, dtype=torch.float32)
                ph_ref = pos_ref[:, None] * inv_ref[None, :]
                cos_ref = torch.cos(ph_ref)
                sin_ref = torch.sin(ph_ref)

                for ac_dtype in ac_dtypes:
                    with self.subTest(device=device.type, autocast_dtype=str(ac_dtype)):
                        rotary = rotary_mod.Rotary(dim=32).to(device)
                        x = torch.zeros(
                            1, 1024, 3, 2, 32, device=device, dtype=torch.float32
                        )
                        with torch.amp.autocast(
                            device_type=device.type, dtype=ac_dtype
                        ):
                            cos_ac, sin_ac = rotary(x)
                        cos_after, sin_after = rotary(x)

                        for cos_t, sin_t in (
                            (cos_ac, sin_ac),
                            (cos_after, sin_after),
                        ):
                            self.assertEqual(cos_t.dtype, torch.float32)
                            self.assertEqual(sin_t.dtype, torch.float32)
                            cos_rows = cos_t[0, :, 0, 0, :16]
                            sin_rows = sin_t[0, :, 0, 0, :16]
                            self.assertEqual(
                                torch.unique(cos_rows, dim=0).shape[0], 1024
                            )
                            self.assertNotEqual(
                                cos_rows[256, 0].item(), cos_rows[257, 0].item()
                            )
                            torch.testing.assert_close(
                                cos_rows, cos_ref, rtol=0.0, atol=1e-5
                            )
                            torch.testing.assert_close(
                                sin_rows, sin_ref, rtol=0.0, atol=1e-5
                            )
                        self.assertTrue(torch.equal(cos_ac, cos_after))
                        self.assertTrue(torch.equal(sin_ac, sin_after))

                        # Compiled fullgraph=True inside autocast must also stay exact.
                        r_cmp = rotary_mod.Rotary(dim=32).to(device)
                        compiled = torch.compile(
                            r_cmp, backend="aot_eager", fullgraph=True
                        )
                        try:
                            with torch.amp.autocast(
                                device_type=device.type, dtype=ac_dtype
                            ):
                                cos_c, sin_c = compiled(x)
                            torch.testing.assert_close(
                                cos_c[0, :, 0, 0, :16], cos_ref, rtol=0.0, atol=1e-5
                            )
                            torch.testing.assert_close(
                                sin_c[0, :, 0, 0, :16], sin_ref, rtol=0.0, atol=1e-5
                            )
                        finally:
                            torch._dynamo.reset()

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "Requires Gloo distributed backend",
    )
    def test_rotary_ddp_broadcast_and_post_teardown_sync(self) -> None:
        with _load_rotary_module() as rotary_mod, tempfile.TemporaryDirectory() as tmpdir:
            x = torch.zeros(1, 64, 3, 2, 32)
            ref_cos_500, _ = rotary_mod.Rotary(dim=32, base=500)(x)
            ref_cos_250, _ = rotary_mod.Rotary(dim=32, base=250)(x)

            mp.spawn(_ddp_rotary_worker, args=(2, tmpdir), nprocs=2, join=True)

            r0 = torch.load(os.path.join(tmpdir, "rank_0.pt"), weights_only=True)
            r1 = torch.load(os.path.join(tmpdir, "rank_1.pt"), weights_only=True)
            self.assertTrue(torch.equal(r0["out_ddp"], ref_cos_500))
            self.assertTrue(torch.equal(r1["out_ddp"], ref_cos_500))
            self.assertTrue(torch.equal(r0["out_bcast"], ref_cos_250))
            self.assertTrue(torch.equal(r1["out_bcast"], ref_cos_250))
            self.assertTrue(torch.equal(r0["out_post"], ref_cos_250))
            self.assertTrue(torch.equal(r1["out_post"], ref_cos_250))
            for r in (r0, r1):
                self.assertTrue(torch.equal(r["out_probe"], ref_cos_250))
                self.assertTrue(torch.equal(r["out_probe_post"], ref_cos_250))


if __name__ == "__main__":
    unittest.main()
