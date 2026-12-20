# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import math
import pathlib
import re
import unittest

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(rel_path: str, name: str):
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestTimestepScaling(unittest.TestCase):
    def test_text_timestep_embedder_default_scaling_activates_frequency_spectrum(
        self,
    ) -> None:
        mod = _load_module(
            "examples/text/model/timestep_embedder.py", "_test_timestep_embedder"
        )
        TimestepEmbedder = mod.TimestepEmbedder

        times = torch.linspace(0.0, 1.0, 256)
        unscaled = TimestepEmbedder.timestep_embedding(times, dim=256, time_factor=1.0)
        scaled = TimestepEmbedder.timestep_embedding(times, dim=256)

        # Scaled default (time_factor=1000.0) matches unscaled evaluated at times * 1000.0.
        torch.testing.assert_close(
            scaled,
            TimestepEmbedder.timestep_embedding(
                times * 1000.0, dim=256, time_factor=1.0
            ),
            rtol=0.0,
            atol=1e-6,
        )

        # Issue #17: unscaled [0, 1] leaves >70% of dimensions nearly constant (var < 1e-4),
        # whereas time_factor=1000.0 activates ~95% of dimensions across [0, 1].
        active_unscaled = (unscaled.var(dim=0) > 1e-4).float().mean().item()
        active_scaled = (scaled.var(dim=0) > 1e-4).float().mean().item()
        self.assertLess(active_unscaled, 0.35)
        self.assertGreater(active_scaled, 0.90)

        # Forward pass through TimestepEmbedder preserves default time_factor=1000.0 and gradients.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            embedder = TimestepEmbedder(hidden_size=32, frequency_embedding_size=64)
            t_req = torch.tensor([0.1, 0.5, 0.9], requires_grad=True)
            out = embedder(t_req)
        self.assertEqual(embedder.time_factor, 1000.0)
        self.assertEqual(out.shape, (3, 32))
        (grad_t,) = torch.autograd.grad(out.square().sum(), (t_req,))
        self.assertTrue(torch.isfinite(grad_t).all())
        self.assertGreater(grad_t.abs().sum().item(), 0.0)

        # Odd dim zero-padding and closed-form oracle check.
        emb_odd = TimestepEmbedder.timestep_embedding(
            torch.tensor([0.25]), dim=5, max_period=100.0, time_factor=10.0
        )
        f0, f1 = 1.0, math.exp(-math.log(100.0) * 1 / 2)
        expected_odd = torch.tensor(
            [
                [
                    math.cos(2.5 * f0),
                    math.cos(2.5 * f1),
                    math.sin(2.5 * f0),
                    math.sin(2.5 * f1),
                    0.0,
                ]
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(emb_odd, expected_odd, rtol=1e-6, atol=1e-6)

    def test_text_config_sets_time_factor_1000(self) -> None:
        cfg_text = (_REPO_ROOT / "examples/text/configs/config.yaml").read_text(
            encoding="utf-8"
        )
        self.assertRegex(cfg_text, re.compile(r"^\s*time_factor:\s*1000\.0\b", re.M))

    def test_image_timestep_embedding_preserves_default_and_supports_time_factor(
        self,
    ) -> None:
        nn_mod = _load_module("examples/image/models/nn.py", "_test_image_nn")
        times = torch.tensor([0.0, 0.25, 0.75, 1.0])

        # Default time_factor=1.0 preserves compatibility with released image checkpoints.
        emb_default = nn_mod.timestep_embedding(times, dim=64)
        emb_one = nn_mod.timestep_embedding(times, dim=64, time_factor=1.0)
        torch.testing.assert_close(emb_default, emb_one, rtol=0.0, atol=0.0)

        # Optional time_factor=1000.0 matches evaluating unscaled at times * 1000.0.
        emb_scaled = nn_mod.timestep_embedding(times, dim=64, time_factor=1000.0)
        emb_ref = nn_mod.timestep_embedding(times * 1000.0, dim=64, time_factor=1.0)
        torch.testing.assert_close(emb_scaled, emb_ref, rtol=0.0, atol=1e-6)

    def test_invalid_time_factor_and_max_period_fail_loud(self) -> None:
        mod = _load_module(
            "examples/text/model/timestep_embedder.py", "_test_timestep_embedder_val"
        )
        nn_mod = _load_module("examples/image/models/nn.py", "_test_image_nn_val")
        t = torch.tensor([0.5])

        for bad in (0.0, -10.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                mod.TimestepEmbedder(hidden_size=16, time_factor=bad)
            with self.assertRaises(ValueError):
                mod.TimestepEmbedder.timestep_embedding(t, dim=16, max_period=bad)
            with self.assertRaises(ValueError):
                nn_mod.timestep_embedding(t, dim=16, time_factor=bad)
            with self.assertRaises(ValueError):
                nn_mod.timestep_embedding(t, dim=16, max_period=bad)

        for bad_type in (True, "1000"):
            with self.assertRaises(TypeError):
                mod.TimestepEmbedder(hidden_size=16, time_factor=bad_type)
            with self.assertRaises(TypeError):
                nn_mod.timestep_embedding(t, dim=16, time_factor=bad_type)


if __name__ == "__main__":
    unittest.main()
