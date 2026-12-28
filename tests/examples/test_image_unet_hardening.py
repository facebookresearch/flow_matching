# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import importlib
import io
import math
import pathlib
import pickle
import sys
import unittest
from contextlib import contextmanager
from typing import Iterator

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")


@contextmanager
def _scoped_image_env() -> Iterator[None]:
    saved_path = list(sys.path)
    saved_mods = {
        k: v
        for k, v in sys.modules.items()
        if k in ("train", "train_arg_parser", "models", "training")
        or k.startswith(("models.", "training."))
    }
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    sys.path.insert(0, _IMAGE_DIR)
    try:
        yield
    finally:
        for k in list(sys.modules):
            if k in ("train", "train_arg_parser", "models", "training") or k.startswith(
                ("models.", "training.")
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


class TestImageUNetHardening(unittest.TestCase):
    """Regression tests for examples/image/models/unet.py numerics, lifecycle, and validation."""

    def test_math_sdpa_fp16_jvp_and_autocast_preserve_small_weights(self) -> None:
        """Verify _math_sdpa keeps softmax weights and value reduction in acc_dtype before narrowing."""
        with _scoped_image_env():
            unet_mod = importlib.import_module("models.unet")
            expected = 32.0 / (1.0 + math.exp(13.0))

            for attn_cls in (unet_mod.QKVAttention, unet_mod.QKVAttentionLegacy):
                attn = attn_cls(1)
                q = torch.ones((1, 64, 256), dtype=torch.float16)
                k = torch.zeros_like(q)
                k[:, :, :128] = -1.625
                v = torch.zeros_like(q)
                v[:, :, :128] = 32.0
                x = torch.cat([q, k, v], dim=1)
                d = torch.cat([torch.zeros_like(q), torch.zeros_like(k), v], dim=1)
                y_eager = attn(x)
                jvp_out = torch.func.jvp(attn, (x,), (d,))
                primal, tangent = jvp_out[0], jvp_out[1]
                self.assertAlmostEqual(
                    float(primal[0, 0, 0].item()), expected, delta=2e-6
                )
                self.assertAlmostEqual(
                    float(tangent[0, 0, 0].item()), expected, delta=2e-6
                )
                self.assertAlmostEqual(
                    float(y_eager[0, 0, 0].item()), expected, delta=2e-6
                )

                # Same test under FP16 CPU/CUDA autocast with FP32 inputs.
                devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
                for dev in devices:
                    x32 = x.to(device=dev, dtype=torch.float32)
                    d32 = d.to(device=dev, dtype=torch.float32)
                    with torch.amp.autocast(device_type=dev, dtype=torch.float16):
                        jvp_ac = torch.func.jvp(attn, (x32,), (d32,))
                    p_ac, j_ac = jvp_ac[0], jvp_ac[1]
                    self.assertEqual(p_ac.dtype, torch.float16)
                    self.assertAlmostEqual(
                        float(p_ac[0, 0, 0].item()), expected, delta=2e-6
                    )
                    self.assertAlmostEqual(
                        float(j_ac[0, 0, 0].item()), expected, delta=2e-6
                    )

    def test_ignore_time_pickling_strict_state_dict_and_fourier_replace(self) -> None:
        """Verify ignore_time pickling/torch.save, strict _time_factor rejection, and dataclasses.replace."""
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")

            # 1. ignore_time=True UNetModel & DiscreteUNetModel pickle (protocols 2..5) & torch.save cleanly
            m_it = unet_mod.UNetModel(
                in_channels=4,
                model_channels=32,
                out_channels=4,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                ignore_time=True,
            )
            m_disc = disc_mod.DiscreteUNetModel(
                vocab_size=16,
                in_channels=1,
                out_channels=1,
                model_channels=32,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
            )
            for mod in (m_it, m_disc):
                for proto in range(2, pickle.HIGHEST_PROTOCOL + 1):
                    rt = pickle.loads(pickle.dumps(mod, protocol=proto))
                    self.assertEqual(list(rt.state_dict()), list(mod.state_dict()))
                buf = io.BytesIO()
                torch.save(mod, buf)
                buf.seek(0)
                rt_t = torch.load(buf, weights_only=False)
                self.assertEqual(list(rt_t.state_dict()), list(mod.state_dict()))

            # 2. ignore_time=True rejects unexpected _time_factor under strict=True
            sd = m_it.state_dict()
            sd["_time_factor"] = torch.tensor(1000.0)
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                m_it.load_state_dict(sd, strict=True)

            # 3. with_fourier_features=True preserves self.in_channels and supports dataclasses.replace
            m_ff = unet_mod.UNetModel(
                in_channels=4,
                model_channels=32,
                out_channels=4,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                with_fourier_features=True,
            )
            self.assertEqual(m_ff.in_channels, 4)
            m_ff2 = dataclasses.replace(m_ff)
            self.assertEqual(m_ff2.in_channels, 4)
            out_ff2 = m_ff2(torch.randn(2, 4, 8, 8), torch.tensor([0.2, 0.8]))
            self.assertEqual(tuple(out_ff2.shape), (2, 4, 8, 8))

    def test_empty_batch_meta_device_and_attention_pool_validation(self) -> None:
        """Verify B=0 empty batch, meta-device forward, and AttentionPool2d num_heads_channels validation."""
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1)
            unet_mod = importlib.import_module("models.unet")

            # 1. Empty batch (B=0) works on UNetModel and AttentionPool2d
            m = unet_mod.UNetModel(
                in_channels=4,
                model_channels=32,
                out_channels=4,
                num_res_blocks=1,
                attention_resolutions=(2,),
                channel_mult=(1, 2),
            )
            out0 = m(torch.randn(0, 4, 8, 8), torch.zeros(0))
            self.assertEqual(tuple(out0.shape), (0, 4, 8, 8))
            ap = unet_mod.AttentionPool2d(
                spacial_dim=4, embed_dim=32, num_heads_channels=16
            )
            ap0 = ap(torch.randn(0, 32, 4, 4))
            self.assertEqual(tuple(ap0.shape), (0, 32))

            # 2. meta-device construction and forward work cleanly
            with torch.device("meta"):
                m_meta = unet_mod.UNetModel(
                    in_channels=4,
                    model_channels=32,
                    out_channels=4,
                    num_res_blocks=1,
                    attention_resolutions=(2,),
                    channel_mult=(1, 2),
                )
                out_meta = m_meta(torch.empty(2, 4, 8, 8), torch.empty(2))
                self.assertEqual(out_meta.device.type, "meta")
                self.assertEqual(tuple(out_meta.shape), (2, 4, 8, 8))
                # Double backward and forward-mode AD reach _autocast_context too.
                x_meta = torch.empty(2, 4, 8, 8, requires_grad=True)
                (g_meta,) = torch.autograd.grad(
                    m_meta(x_meta, torch.empty(2)).sum(), x_meta, create_graph=True
                )
                g_meta.sum().backward()
                jvp_meta = torch.func.jvp(
                    lambda xx: m_meta(xx, torch.empty(2)),
                    (torch.empty(2, 4, 8, 8),),
                    (torch.empty(2, 4, 8, 8),),
                )
                self.assertEqual(jvp_meta[1].device.type, "meta")

            # 3. AttentionPool2d validates num_heads_channels upfront
            for bad_hc in (0, -4, True, 10, 12, 16.0):
                with self.assertRaises(ValueError):
                    unet_mod.AttentionPool2d(
                        spacial_dim=4, embed_dim=32, num_heads_channels=bad_hc
                    )

    @unittest.skipUnless(
        hasattr(torch.amp, "is_autocast_available")
        and torch.amp.is_autocast_available("xla"),
        "needs torch.amp.is_autocast_available",
    )
    def test_autocast_capable_backends_keep_autocast_handling(self) -> None:
        """Only backends without autocast (such as 'meta') skip the autocast handling."""
        with _scoped_image_env():
            unet_mod = importlib.import_module("models.unet")
            with torch.autocast("xla", dtype=torch.bfloat16):
                self.assertEqual(
                    unet_mod._capture_autocast_state("xla"),
                    ("xla", True, torch.bfloat16),
                )
                with unet_mod._autocast_context("xla", enabled=False):
                    self.assertFalse(torch.is_autocast_enabled("xla"))
            self.assertEqual(
                unet_mod._capture_autocast_state("meta"),
                ("meta", False, torch.float32),
            )


if __name__ == "__main__":
    unittest.main()
