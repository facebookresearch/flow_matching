# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import math
import os
import sys
import unittest
from contextlib import contextmanager
from typing import Iterable, Iterator
from unittest.mock import patch

import torch
import torch.nn as nn

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_IMAGE_DIR = os.path.join(_REPO_ROOT, "examples", "image")


def _path_is_under(path: str, directory: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), directory]) == directory
    except ValueError:
        return False


def _module_under_directory(mod: object, directory: str) -> bool:
    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str) and _path_is_under(mod_file, directory):
        return True
    mod_path = getattr(mod, "__path__", None)
    if isinstance(mod_path, Iterable):
        return any(
            isinstance(entry, str) and _path_is_under(entry, directory)
            for entry in mod_path
        )
    return False


@contextmanager
def _scoped_image_path() -> Iterator[None]:
    prev_modules = set(sys.modules.keys())
    sys.path.insert(0, _IMAGE_DIR)
    try:
        yield
    finally:
        if _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)
        for name in list(sys.modules.keys()):
            if name not in prev_modules and _module_under_directory(
                sys.modules[name], _IMAGE_DIR
            ):
                sys.modules.pop(name, None)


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

                    orig_lerp = torch._foreach_lerp_
                    foreach_calls = 0

                    def spy_lerp(*args, **kwargs):
                        nonlocal foreach_calls
                        foreach_calls += 1
                        return orig_lerp(*args, **kwargs)

                    with patch("torch._foreach_lerp_", side_effect=spy_lerp):
                        for step in range(1, 5):
                            with torch.no_grad():
                                for idx, p in enumerate(model.parameters()):
                                    p.add_(0.1 * step + 0.01 * idx)
                            ema.update_ema()
                            decay = min(0.95, (1 + step) / (10 + step))
                            for rs, p in zip(ref_shadows, model.parameters()):
                                rs.sub_((1.0 - decay) * (rs - p.detach().double()))

                    self.assertEqual(foreach_calls, 4)
                    self.assertEqual(int(ema.num_updates.item()), 4)
                    for sh, rs in zip(ema.shadow_params, ref_shadows):
                        torch.testing.assert_close(
                            sh.double(), rs, rtol=1e-6, atol=1e-6
                        )

                    # Manual in-place mutation AND direct buffer replacement of
                    # num_updates must invalidate the host counter cache cleanly.
                    with torch.no_grad():
                        ema.num_updates.fill_(50)
                    ema.update_ema()
                    self.assertEqual(int(ema.num_updates.item()), 51)
                    self.assertEqual(ema._num_updates_host, 51)

                    ema.num_updates = torch.tensor(100, device=dev)
                    ema.update_ema()
                    self.assertEqual(int(ema.num_updates.item()), 101)
                    self.assertEqual(ema._num_updates_host, 101)

                    # Direct Parameter replacement on ema.model must be observed
                    # immediately on update_ema() and eval() (no stale cache).
                    first_layer = model[0]
                    assert isinstance(first_layer, nn.Linear)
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
                    self.assertEqual(int(ema.num_updates.item()), 103)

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

                # Empty gradients return 0.0.
                p_none = nn.Parameter(torch.zeros(4, device=dev))
                self.assertEqual(get_grad_norm_([p_none]).item(), 0.0)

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
            ema = ema_mod.EMA(model, decay=0.999).to(device)
            # First step after .to(cuda) primes the host counter; subsequent steps
            # and get_grad_norm_ (2.0 & inf) must execute with ZERO CUDA host syncs.
            ema.update_ema()

            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                for _ in range(5):
                    ema.update_ema()
                n2 = gs_mod.get_grad_norm_(model.parameters(), norm_type=2.0)
                ninf = gs_mod.get_grad_norm_(model.parameters(), norm_type=math.inf)
                torch.cuda.set_sync_debug_mode(0)
                torch.cuda.synchronize()
                self.assertTrue(torch.isfinite(n2))
                self.assertTrue(torch.isfinite(ninf))
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)


if __name__ == "__main__":
    unittest.main()
