# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import math
import unittest
from typing import Any, List
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

if __package__:
    from ._example_test_utils import scoped_image_env as _scoped_image_path
else:
    from _example_test_utils import (  # type: ignore[import-not-found,no-redef]
        scoped_image_env as _scoped_image_path,
    )


class TestImageForeachEmaAndGradNorm(unittest.TestCase):
    def test_ema_foreach_lerp_matches_reference_and_tracks_num_updates_mutations(
        self,
    ) -> None:
        with _scoped_image_path():
            ema_mod = importlib.import_module("models.ema")
            EMA = ema_mod.EMA

            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                with self.subTest(device=dev):
                    rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devs):
                        torch.default_generator.manual_seed(810)
                        if dev == "cuda":
                            torch.cuda.manual_seed(810)
                        model = nn.Sequential(
                            nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4)
                        ).to(dev)
                    ema = EMA(model, decay=0.95)
                    # Independent shadow reference computed step-by-step in float64.
                    ref_shadows = [
                        p.detach().double().clone() for p in model.parameters()
                    ]

                    orig_sub = torch._foreach_sub
                    orig_sub_ = torch._foreach_sub_
                    foreach_calls = 0

                    def spy_sub(*args, **kwargs):
                        nonlocal foreach_calls
                        foreach_calls += 1
                        return orig_sub(*args, **kwargs)

                    with (
                        patch("torch._foreach_sub", side_effect=spy_sub),
                        patch("torch._foreach_sub_", side_effect=orig_sub_) as spy_sub_,
                    ):
                        for step in range(1, 5):
                            with torch.no_grad():
                                for idx, p in enumerate(model.parameters()):
                                    p.add_(0.1 * step + 0.01 * idx)
                            ema.update_ema()
                            decay = min(0.95, (1 + step) / (10 + step))
                            for rs, p in zip(ref_shadows, model.parameters()):
                                rs.sub_((1.0 - decay) * (rs - p.detach().double()))

                    # Check value and bitwise parity with main's update formula
                    # BEFORE checking foreach spy counts so main hits value
                    # regressions directly.
                    self.assertEqual(int(ema.num_updates.item()), 4)
                    for sh, rs in zip(ema.shadow_params, ref_shadows):
                        torch.testing.assert_close(
                            sh.double(), rs, rtol=1e-6, atol=1e-6
                        )

                    # 60-step bitwise equality vs main's s.sub_((1 - decay) * (s - p))
                    # for both fp32 and fp64.
                    for bw_dt in (torch.float32, torch.float64):
                        with self.subTest(bitwise_main_dev=dev, dtype=bw_dt):
                            with torch.random.fork_rng(devices=rng_devs):
                                torch.default_generator.manual_seed(814)
                                if dev == "cuda":
                                    torch.cuda.manual_seed(814)
                                bw_model = nn.Linear(32, 32).to(device=dev, dtype=bw_dt)
                                step_deltas = [
                                    [
                                        0.05 * torch.randn_like(p)
                                        for p in bw_model.parameters()
                                    ]
                                    for _ in range(60)
                                ]
                            bw_ema = EMA(bw_model, decay=0.999)
                            bw_ref = [p.detach().clone() for p in bw_ema.shadow_params]
                            for step_idx, dlist in enumerate(step_deltas, start=1):
                                with torch.no_grad():
                                    for p, dp in zip(bw_model.parameters(), dlist):
                                        p.add_(dp)
                                bw_ema.update_ema()
                                dec_m = min(0.999, (1 + step_idx) / (10 + step_idx))
                                for r, p in zip(bw_ref, bw_model.parameters()):
                                    r.sub_((1.0 - dec_m) * (r - p.detach()))
                            for sh, r in zip(bw_ema.shadow_params, bw_ref):
                                self.assertTrue(torch.equal(sh, r))

                    # Wide-range fp16 update (-40000 -> +40000) through BOTH the
                    # foreach path AND the per-tensor fallback path (mixed dtype):
                    # difference 80000 exceeds fp16 max (65504), so fp32 scratch
                    # must keep both finite (~25455, not inf).
                    expected_wide = -40000.0 - (1.0 - 2.0 / 11.0) * (-40000.0 - 40000.0)
                    wide_p = nn.Parameter(
                        torch.full((4,), -40000.0, device=dev, dtype=torch.float16)
                    )
                    wide_ema = EMA(nn.ParameterList([wide_p]), decay=0.999)
                    with torch.no_grad():
                        wide_p.fill_(40000.0)
                    wide_ema.update_ema()
                    torch.testing.assert_close(
                        wide_ema.shadow_params[0].float(),
                        torch.full((4,), expected_wide, device=dev),
                        rtol=1e-2,
                        atol=64.0,
                    )

                    # Force per-tensor fallback via mixed dtype (fp16 shadow, fp32 param).
                    fb_p = nn.Parameter(
                        torch.full((4,), -40000.0, device=dev, dtype=torch.float32)
                    )
                    fb_ema = EMA(nn.ParameterList([fb_p]), decay=0.999)
                    with torch.no_grad():
                        fb_ema.shadow_params[0].data = fb_ema.shadow_params[
                            0
                        ].data.half()
                        fb_p.fill_(40000.0)
                    fb_ema.update_ema()
                    torch.testing.assert_close(
                        fb_ema.shadow_params[0].float(),
                        torch.full((4,), expected_wide, device=dev),
                        rtol=1e-2,
                        atol=64.0,
                    )

                    self.assertEqual(foreach_calls, 4)
                    self.assertGreaterEqual(spy_sub_.call_count, 4)

                    # External storage mutation of num_updates without version bump
                    # (e.g. via DLPack) must still drive decay authoritatively.
                    zero_model = nn.ParameterList(
                        [nn.Parameter(torch.zeros(4, device=dev, dtype=torch.float32))]
                    )
                    ema_dl = EMA(zero_model, decay=0.999).to(dev)
                    ema_dl.update_ema()
                    torch.from_dlpack(ema_dl.num_updates).fill_(99)
                    with torch.no_grad():
                        zero_model[0].fill_(1.0)
                    ema_dl.update_ema()
                    self.assertEqual(int(ema_dl.num_updates.item()), 100)
                    expected_dl = 1.0 - min(0.999, 101.0 / 110.0)
                    torch.testing.assert_close(
                        ema_dl.shadow_params[0],
                        torch.full((4,), expected_dl, device=dev, dtype=torch.float32),
                        rtol=1e-6,
                        atol=1e-6,
                    )

                    # Overlapping storage views installed by load_state_dict(assign=True)
                    # must fall back cleanly to out-of-place sequential update.
                    ov_len = 2**16 if dev == "cpu" else 2**20
                    a_ov = torch.arange(ov_len + 1, device=dev, dtype=torch.float32) % 2
                    ov_model = nn.ParameterList(
                        [nn.Parameter(torch.zeros(ov_len, device=dev))]
                    )
                    ema_ov = EMA(ov_model, decay=0.9).to(dev)
                    ema_ov.load_state_dict(
                        {"model.0": a_ov[1:], "shadow_params.0": a_ov[:-1]},
                        strict=False,
                        assign=True,
                    )
                    p_snap = ov_model[0].detach().clone()
                    s_snap = ema_ov.shadow_params[0].detach().clone()
                    ema_ov.update_ema()
                    decay_ov = min(0.9, 2.0 / 11.0)
                    expected_ov = s_snap - (1.0 - decay_ov) * (s_snap - p_snap)
                    torch.testing.assert_close(
                        ema_ov.shadow_params[0], expected_ov, rtol=1e-5, atol=1e-5
                    )

                    # Fixed-point invariance: calling update_ema 50 times without
                    # changing model weights must leave shadow_params bitwise
                    # unchanged across bf16, fp16, fp32, and fp64.
                    for fp_dt in (
                        torch.bfloat16,
                        torch.float16,
                        torch.float32,
                        torch.float64,
                    ):
                        with self.subTest(fixed_point_dev=dev, dtype=fp_dt):
                            fp_m = nn.ParameterList(
                                [
                                    nn.Parameter(
                                        torch.linspace(
                                            0.5, 2.0, 4096, device=dev, dtype=fp_dt
                                        ).unsqueeze(0)
                                    )
                                ]
                            )
                            fp_ema = EMA(fp_m, decay=0.999).to(dev)
                            orig_sh = fp_ema.shadow_params[0].clone()
                            for _ in range(50):
                                fp_ema.update_ema()
                            self.assertTrue(
                                torch.equal(fp_ema.shadow_params[0], orig_sh)
                            )

                    # Sparse COO parameters must fall back cleanly (never sparse lerp_).
                    sp_model = nn.ParameterList(
                        [nn.Parameter(torch.eye(2, device=dev).to_sparse())]
                    )
                    ema_sp = EMA(sp_model, decay=0.9).to(dev)
                    ema_sp.update_ema()
                    self.assertEqual(int(ema_sp.num_updates.item()), 1)

                    # Direct Parameter replacement on ema.model must be observed
                    # immediately on update_ema() and eval() (no stale cache).
                    first_layer = model[0]
                    if not isinstance(first_layer, nn.Linear):
                        self.fail(
                            f"Expected nn.Linear, got {type(first_layer).__name__}"
                        )
                    first_layer.weight = nn.Parameter(
                        torch.full_like(first_layer.weight, 100.0)
                    )
                    before_w = ema.shadow_params[0].clone()
                    ema.update_ema()
                    self.assertGreater(
                        ema.shadow_params[0].mean().item(), before_w.mean().item() + 1.0
                    )

                    # Mixed-dtype shadow/param fallback must still succeed cleanly.
                    with torch.no_grad():
                        ema.shadow_params[0].data = ema.shadow_params[0].data.double()
                    ema.update_ema()
                    self.assertEqual(int(ema.num_updates.item()), 6)

    def test_get_grad_norm_foreach_matches_oracle_across_norms_and_dtypes(
        self,
    ) -> None:
        with _scoped_image_path():
            gs_mod = importlib.import_module("training.grad_scaler")
            get_grad_norm_ = gs_mod.get_grad_norm_

            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                for dtype in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float64,
                ):
                    rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devs):
                        torch.default_generator.manual_seed(811)
                        if dev == "cuda":
                            torch.cuda.manual_seed(811)
                        params = [
                            nn.Parameter(torch.zeros(4, 8, device=dev, dtype=dtype)),
                            nn.Parameter(torch.zeros(16, device=dev, dtype=dtype)),
                            nn.Parameter(torch.zeros(2, 3, 5, device=dev, dtype=dtype)),
                        ]
                        for p in params:
                            p.grad = torch.randn_like(p)

                    flat_all = torch.cat(
                        [
                            p.grad.detach().double().reshape(-1)
                            for p in params
                            if p.grad is not None
                        ]
                    )
                    for norm_type in (2.0, 1.0, math.inf, 3.0, 0.0):
                        with self.subTest(device=dev, dtype=dtype, norm_type=norm_type):
                            orig_fn = torch._foreach_norm
                            fn_calls = 0

                            def spy_fn(*args, **kwargs):
                                nonlocal fn_calls
                                fn_calls += 1
                                return orig_fn(*args, **kwargs)

                            with patch("torch._foreach_norm", side_effect=spy_fn):
                                act = get_grad_norm_(params, norm_type=norm_type)
                            if norm_type in (1.0, 2.0, math.inf):
                                self.assertGreaterEqual(fn_calls, 1)
                            else:
                                self.assertEqual(fn_calls, 0)
                            exp = torch.linalg.vector_norm(flat_all, ord=norm_type)
                            tol = (
                                5e-2
                                if dtype in (torch.float16, torch.bfloat16)
                                else 1e-5
                            )
                            torch.testing.assert_close(
                                act.double(), exp, rtol=tol, atol=tol
                            )

                # Empty gradients and 0-element gradients return 0.0.
                p_none = nn.Parameter(torch.zeros(4, device=dev))
                self.assertEqual(get_grad_norm_([p_none]).item(), 0.0)
                p_empty = nn.Parameter(torch.empty(0, device=dev))
                p_empty.grad = torch.empty(0, device=dev)
                self.assertEqual(get_grad_norm_([p_empty]).item(), 0.0)

                # Autocast accumulation policy: fp16 gradients whose combined norm
                # exceeds fp16 max (65504) must accumulate in fp32 (matching torch.norm
                # under autocast), and ord=inf under CPU autocast must not crash.
                p_big = nn.Parameter(torch.zeros(4, device=dev, dtype=torch.float16))
                p_big.grad = torch.full((4,), 40000.0, device=dev, dtype=torch.float16)
                with torch.autocast(device_type=dev):
                    n2_ac = get_grad_norm_([p_big], norm_type=2.0)
                    n1_ac = get_grad_norm_([p_big], norm_type=1.0)
                    ninf_ac = get_grad_norm_([p_big], norm_type=math.inf)
                    n3_ac = get_grad_norm_([p_big], norm_type=3.0)
                self.assertAlmostEqual(n2_ac.item(), 80000.0, delta=1.0)
                self.assertAlmostEqual(n1_ac.item(), 160000.0, delta=1.0)
                self.assertAlmostEqual(ninf_ac.item(), 40000.0, delta=1.0)
                self.assertTrue(torch.isfinite(n3_ac))

                # Non-finite gradients propagate inf/NaN cleanly (never masked).
                p_inf = nn.Parameter(torch.zeros(4, device=dev))
                p_inf.grad = torch.tensor([1.0, float("inf"), 0.0, 0.0], device=dev)
                self.assertTrue(torch.isinf(get_grad_norm_([p_inf], 2.0)))
                self.assertTrue(torch.isinf(get_grad_norm_([p_inf], math.inf)))
                p_nan = nn.Parameter(torch.zeros(4, device=dev))
                p_nan.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0], device=dev)
                self.assertTrue(torch.isnan(get_grad_norm_([p_nan], 2.0)))
                self.assertTrue(torch.isnan(get_grad_norm_([p_nan], math.inf)))

                # Global L0 norm (norm_type=0.0) must not overflow fp16 (> 65504)
                # or round in bf16.
                for l0_dt in (torch.float16, torch.bfloat16, torch.float32):
                    with self.subTest(l0_dev=dev, dtype=l0_dt):
                        p_a = nn.Parameter(
                            torch.zeros(256, 256, device=dev, dtype=l0_dt)
                        )
                        p_b = nn.Parameter(torch.zeros(1000, device=dev, dtype=l0_dt))
                        p_a.grad = torch.ones_like(p_a)
                        p_b.grad = torch.ones_like(p_b)
                        l0_val = get_grad_norm_([p_a, p_b], norm_type=0.0)
                        self.assertEqual(l0_val.item(), 66536.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_ema_update_and_grad_norm_zero_host_syncs(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        with _scoped_image_path():
            ema_mod = importlib.import_module("models.ema")
            gs_mod = importlib.import_module("training.grad_scaler")

            with torch.random.fork_rng(devices=[dev_idx]):
                torch.default_generator.manual_seed(812)
                torch.cuda.manual_seed(812)
                model = nn.Sequential(
                    nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32)
                ).to(device)
                for p in model.parameters():
                    p.grad = torch.randn_like(p)
            # Construct EMA directly around an already-on-CUDA model WITHOUT
            # calling ema.to(device): num_updates must start on CUDA so step 1
            # has ZERO CUDA host syncs (same for get_grad_norm_ 2.0, inf, 0.0).
            ema = ema_mod.EMA(model, decay=0.999)
            self.assertEqual(ema.num_updates.device, next(model.parameters()).device)
            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                for _ in range(5):
                    ema.update_ema()
                n2 = gs_mod.get_grad_norm_(model.parameters(), norm_type=2.0)
                ninf = gs_mod.get_grad_norm_(model.parameters(), norm_type=math.inf)
                n0 = gs_mod.get_grad_norm_(model.parameters(), norm_type=0.0)
                torch.cuda.set_sync_debug_mode(0)
                torch.cuda.synchronize()
                self.assertTrue(torch.isfinite(n2))
                self.assertTrue(torch.isfinite(ninf))
                self.assertTrue(torch.isfinite(n0))

                # Multi-device model (CPU + CUDA layers, counter on CPU) must
                # also run update_ema() with ZERO CUDA host syncs (host float weight).
                with torch.random.fork_rng(devices=[dev_idx]):
                    torch.default_generator.manual_seed(815)
                    torch.cuda.manual_seed(815)
                    mixed_model = nn.ModuleList(
                        [nn.Linear(32, 32), nn.Linear(32, 32).to(device)]
                    )
                mixed_ema = ema_mod.EMA(mixed_model, decay=0.999)
                self.assertEqual(mixed_ema.num_updates.device.type, "cpu")
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                for _ in range(3):
                    mixed_ema.update_ema()
                torch.cuda.set_sync_debug_mode(0)
                torch.cuda.synchronize()
                self.assertEqual(int(mixed_ema.num_updates.item()), 3)
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)

    def test_cifar10_unet_ema_update_dispatch_count_and_zero_cuda_syncs(self) -> None:
        """Lock in <= 40 dispatched ops and 0 CUDA host syncs on real 390-param CIFAR-10 UNet."""

        # The number of aten.detach dispatches per Tensor.detach() differs between
        # PyTorch releases; detach only creates an alias, so it is not counted.
        alias_ops = ("aten.detach.default",)

        class _DispatchCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0
                self.ops: List[str] = []

            def __torch_dispatch__(
                self, func: Any, types: Any, args: Any = (), kwargs: Any = None
            ) -> Any:
                name = str(func)
                self.ops.append(name)
                if name not in alias_ops:
                    self.count += 1
                return func(*args, **(kwargs or {}))

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        with _scoped_image_path():
            cfg_mod = importlib.import_module("models.model_configs")
            for dev in devices:
                with self.subTest(device=dev):
                    rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devs):
                        torch.default_generator.manual_seed(820)
                        if dev == "cuda":
                            torch.cuda.manual_seed(820)
                        ema = cfg_mod.instantiate_model(
                            architecture="cifar10",
                            is_discrete=False,
                            use_ema=True,
                        ).to(dev)
                    self.assertGreaterEqual(len(ema.shadow_params), 300)
                    tracked = [p for p in ema.model.parameters() if p.requires_grad]
                    self.assertEqual(len(tracked), len(ema.shadow_params))
                    before_shadows = [s.detach().clone() for s in ema.shadow_params]
                    with torch.no_grad():
                        # Move every parameter so a skipped foreach chunk is visible.
                        torch._foreach_add_(tracked, 1.0)

                    expected_weight = 1.0 - min(ema.decay, 2.0 / 11.0)
                    if dev == "cuda":
                        prev_mode = torch.cuda.get_sync_debug_mode()
                        try:
                            torch.cuda.synchronize()
                            torch.cuda.set_sync_debug_mode("error")
                            with _DispatchCounter() as dc:
                                ema.update_ema()
                            torch.cuda.set_sync_debug_mode(0)
                            torch.cuda.synchronize()
                        finally:
                            torch.cuda.set_sync_debug_mode(prev_mode)
                    else:
                        with _DispatchCounter() as dc:
                            ema.update_ema()

                    foreach_ops = [op for op in dc.ops if "_foreach_" in op]
                    self.assertGreaterEqual(len(foreach_ops), 1)
                    # 22 (CPU) / 29 (CUDA) non-detach dispatches on PyTorch 2.1.2, 2.4.1,
                    # 2.5.1, 2.14.1 and 2.16; per-tensor updates need >= 3 per parameter
                    # (>= 1,170 here), so the bound leaves room for version drift.
                    self.assertLessEqual(
                        dc.count,
                        40,
                        f"Real CIFAR-10 UNet EMA.update_ema() dispatched {dc.count} non-detach ops on {dev} (expected <= 40)",
                    )
                    self.assertEqual(int(ema.num_updates.item()), 1)
                    # torch.amax propagates NaN, so a NaN in any shadow fails below
                    # (Python's max() would skip a NaN after the first element).
                    max_err = (
                        torch.stack(
                            [
                                (sh.detach() - b - expected_weight).abs().amax()
                                for sh, b in zip(ema.shadow_params, before_shadows)
                            ]
                        )
                        .amax()
                        .item()
                    )
                    self.assertLess(max_err, 1e-5)
                    del ema, before_shadows, tracked


if __name__ == "__main__":
    unittest.main()
