# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import json
import math
import pathlib
import re
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(rel_path: str, name: str):
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def _import_text_transformer():
    """Import real examples/text/model/transformer.py cleanly even without optional deps."""
    text_dir = str(_REPO_ROOT / "examples" / "text")
    added_path = text_dir not in sys.path
    if added_path:
        sys.path.insert(0, text_dir)

    saved_modules = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in ("einops", "omegaconf", "omegaconf.dictconfig", "model")
        or k.startswith("model.")
    }
    injected = []

    class _AttrDict(dict):
        def __getattr__(self, key: str):
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

    try:
        if "einops" not in sys.modules:
            try:
                importlib.import_module("einops")
            except ModuleNotFoundError:
                einops_mod = types.ModuleType("einops")
                einops_mod.rearrange = lambda x, *args, **kwargs: x  # type: ignore[attr-defined]
                einops_mod.repeat = lambda x, *args, **kwargs: x  # type: ignore[attr-defined]
                sys.modules["einops"] = einops_mod
                injected.append("einops")

        if "omegaconf" not in sys.modules:
            try:
                importlib.import_module("omegaconf")
            except ModuleNotFoundError:
                oc_mod = types.ModuleType("omegaconf")
                oc_dict_mod = types.ModuleType("omegaconf.dictconfig")

                class _OmegaConf:
                    @staticmethod
                    def create(data):
                        return _AttrDict(data)

                oc_mod.OmegaConf = _OmegaConf  # type: ignore[attr-defined]
                oc_dict_mod.DictConfig = _AttrDict  # type: ignore[attr-defined]
                sys.modules["omegaconf"] = oc_mod
                sys.modules["omegaconf.dictconfig"] = oc_dict_mod
                injected.extend(["omegaconf", "omegaconf.dictconfig"])

        for k in [
            k for k in list(sys.modules) if k == "model" or k.startswith("model.")
        ]:
            sys.modules.pop(k, None)

        transformer_mod = importlib.import_module("model.transformer")
        yield transformer_mod
    finally:
        for k in [
            k for k in list(sys.modules) if k == "model" or k.startswith("model.")
        ]:
            sys.modules.pop(k, None)
        for k in injected:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        if added_path and text_dir in sys.path:
            sys.path.remove(text_dir)


@contextmanager
def _import_image_unet():
    """Import real examples/image/models/unet.py cleanly with restored sys.modules."""
    image_dir = str(_REPO_ROOT / "examples" / "image")
    added_path = image_dir not in sys.path
    if added_path:
        sys.path.insert(0, image_dir)
    saved_modules = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in ("models", "training")
        or k.startswith("models.")
        or k.startswith("training.")
    }
    try:
        for k in list(saved_modules):
            sys.modules.pop(k, None)
        unet_mod = importlib.import_module("models.unet")
        yield unet_mod
    finally:
        for k in [
            k
            for k in list(sys.modules)
            if k in ("models", "training")
            or k.startswith("models.")
            or k.startswith("training.")
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        if added_path and image_dir in sys.path:
            sys.path.remove(image_dir)


@contextmanager
def _import_image_train():
    """Import real examples/image/train.py cleanly even without optional vision deps."""
    optional_names = (
        "torchvision",
        "torchvision.datasets",
        "torchvision.transforms",
        "torchvision.transforms.v2",
        "torchvision.utils",
        "torchmetrics",
        "torchmetrics.aggregation",
        "torchmetrics.image",
        "torchmetrics.image.fid",
        "PIL",
        "PIL.Image",
    )
    saved_parser = sys.modules.pop("train_arg_parser", None)
    injected = []
    with _import_image_unet():
        try:
            for mod_name in optional_names:
                if mod_name not in sys.modules:
                    try:
                        importlib.import_module(mod_name)
                    except ModuleNotFoundError:
                        stub = types.ModuleType(mod_name)
                        stub.__path__ = []  # type: ignore[attr-defined]
                        if mod_name in (
                            "torchvision.transforms",
                            "torchvision.transforms.v2",
                        ):
                            stub.Compose = object  # type: ignore[attr-defined]
                            stub.RandomHorizontalFlip = object  # type: ignore[attr-defined]
                            stub.ToDtype = object  # type: ignore[attr-defined]
                            stub.ToImage = object  # type: ignore[attr-defined]
                        elif mod_name == "torchvision.utils":
                            stub.save_image = lambda *a, **kw: None  # type: ignore[attr-defined]
                        elif mod_name == "torchmetrics.aggregation":
                            stub.MeanMetric = object  # type: ignore[attr-defined]
                        elif mod_name == "torchmetrics.image.fid":
                            stub.FrechetInceptionDistance = object  # type: ignore[attr-defined]
                        elif mod_name == "PIL.Image":
                            stub.Image = object  # type: ignore[attr-defined]
                        sys.modules[mod_name] = stub
                        injected.append(mod_name)
            train_mod = _load_module("examples/image/train.py", "_test_image_train")
            yield train_mod
        finally:
            sys.modules.pop("train_arg_parser", None)
            if saved_parser is not None:
                sys.modules["train_arg_parser"] = saved_parser
            for mod_name in injected:
                sys.modules.pop(mod_name, None)


class TestTimestepScaling(unittest.TestCase):
    def test_text_timestep_embedder_default_scaling_activates_frequency_spectrum(
        self,
    ) -> None:
        mod = _load_module(
            "examples/text/model/timestep_embedder.py", "_test_timestep_embedder"
        )
        TimestepEmbedder = mod.TimestepEmbedder

        times = torch.linspace(0.0, 1.0, 256)
        unscaled_default = TimestepEmbedder.timestep_embedding(times, dim=256)
        unscaled = TimestepEmbedder.timestep_embedding(times, dim=256, time_factor=1.0)
        scaled = TimestepEmbedder.timestep_embedding(times, dim=256, time_factor=1000.0)

        # Default TimestepEmbedder.timestep_embedding preserves backward-compatible time_factor=1.0.
        self.assertTrue(torch.equal(unscaled_default, unscaled))

        # Scaled time_factor=1000.0 matches unscaled evaluated at times * 1000.0.
        torch.testing.assert_close(
            scaled,
            TimestepEmbedder.timestep_embedding(
                times * 1000.0, dim=256, time_factor=1.0
            ),
            rtol=0.0,
            atol=1e-6,
        )

        # Issue #17: unscaled [0, 1] activates 66/256 (25.8%) channels (var > 1e-4),
        # whereas time_factor=1000.0 activates 243/256 (94.9%) channels across [0, 1].
        active_unscaled = (unscaled.var(dim=0) > 1e-4).sum().item()
        active_scaled = (scaled.var(dim=0) > 1e-4).sum().item()
        self.assertEqual(active_unscaled, 66)
        self.assertEqual(active_scaled, 243)

        # Forward pass preserves default time_factor=1.0 and explicit time_factor=1000.0 with finite grads.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            embedder_default = TimestepEmbedder(
                hidden_size=32, frequency_embedding_size=64
            )
            embedder_scaled = TimestepEmbedder(
                hidden_size=32, frequency_embedding_size=64, time_factor=1000.0
            )
            t_req = torch.tensor([0.1, 0.5, 0.9], requires_grad=True)
            out = embedder_scaled(t_req)
        self.assertEqual(embedder_default.time_factor, 1.0)
        self.assertEqual(embedder_scaled.time_factor, 1000.0)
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
        match = re.search(r"^\s*time_factor:\s*([0-9]+(?:\.[0-9]+)?)\b", cfg_text, re.M)
        self.assertIsNotNone(match)
        assert match is not None
        cfg_time_factor = float(match.group(1))
        self.assertEqual(cfg_time_factor, 1000.0)

        base_cfg = {
            "hidden_size": 16,
            "cond_dim": 16,
            "n_blocks": 1,
            "n_heads": 2,
            "dropout": 0.0,
        }
        new_cfg = {**base_cfg, "time_factor": cfg_time_factor}
        t = torch.tensor([0.05, 0.5, 0.95])

        with _import_text_transformer() as transformer_mod, torch.random.fork_rng(
            devices=[]
        ):
            torch.default_generator.manual_seed(170)
            legacy_model = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=base_cfg
            )
            # Simulate a legacy pre-PR checkpoint (no _time_factor_buffer in state_dict)
            # with non-zero weights (as after AdamW training steps).
            with torch.no_grad():
                for p in legacy_model.parameters():
                    p.normal_(0.0, 0.1)
            legacy_sd = {
                k: v.clone()
                for k, v in legacy_model.state_dict().items()
                if not k.endswith("_time_factor")
            }
            explicit_legacy = transformer_mod.Transformer(
                vocab_size=32,
                masked=True,
                config={**base_cfg, "time_factor": 1.0},
            )
            resumed_from_new_cfg = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=new_cfg
            )
            fresh_new_model = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=new_cfg
            )
            # Parameter-only strict=False copy must preserve configured time_factor=1000.0!
            fresh_new_model.load_state_dict(
                dict(legacy_model.named_parameters()), strict=False
            )

            # Strict load of legacy checkpoint succeeds on legacy-config (1.0) and fails loud on 1000.0.
            explicit_legacy.load_state_dict(legacy_sd, strict=True)
            with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                resumed_from_new_cfg.load_state_dict(legacy_sd, strict=True)

            self.assertEqual(legacy_model.time_embedding.time_factor, 1.0)
            self.assertEqual(explicit_legacy.time_embedding.time_factor, 1.0)
            self.assertEqual(fresh_new_model.time_embedding.time_factor, 1000.0)

            with torch.no_grad():
                emb_legacy = legacy_model.time_embedding(t)
                emb_explicit_legacy = explicit_legacy.time_embedding(t)
                emb_fresh_new = fresh_new_model.time_embedding(t)
                emb_legacy_at_scaled_t = legacy_model.time_embedding(t * 1000.0)

            self.assertTrue(torch.equal(emb_legacy, emb_explicit_legacy))
            torch.testing.assert_close(
                emb_fresh_new, emb_legacy_at_scaled_t, rtol=0.0, atol=1e-5
            )
            self.assertGreater((emb_fresh_new - emb_legacy).abs().max().item(), 1e-2)

            # Parameter-only strict=False copy between identically configured 1000.0 models stays 1000.0.
            param_copy = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=new_cfg
            )
            param_copy.load_state_dict(
                dict(fresh_new_model.named_parameters()), strict=False
            )
            self.assertEqual(param_copy.time_embedding.time_factor, 1000.0)
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(param_copy.time_embedding(t), emb_fresh_new)
                )

            # New-run checkpoint saves _time_factor=1000.0: loads cleanly into 1000.0, fails loud on 1.0.
            new_sd = {k: v.clone() for k, v in fresh_new_model.state_dict().items()}
            resumed_match = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=new_cfg
            )
            resumed_match.load_state_dict(new_sd, strict=True)
            self.assertEqual(resumed_match.time_embedding.time_factor, 1000.0)
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(resumed_match.time_embedding(t), emb_fresh_new)
                )

            mismatched_legacy_cfg = transformer_mod.Transformer(
                vocab_size=32, masked=True, config=base_cfg
            )
            with self.assertRaisesRegex(ValueError, "time_factor"):
                mismatched_legacy_cfg.load_state_dict(new_sd, strict=True)
            self.assertEqual(mismatched_legacy_cfg.time_embedding.time_factor, 1.0)

            # Module dtype casts (.bfloat16().float(), .half()) must never corrupt saved time_factor.
            for factor, cast_fn in (
                (1001.0, lambda m: m.bfloat16().float()),
                (65536.0, lambda m: m.half()),
                (1e-9, lambda m: m.half()),
            ):
                with self.subTest(cast_preserved_factor=factor):
                    m_cast = transformer_mod.TimestepEmbedder(
                        hidden_size=16, frequency_embedding_size=32, time_factor=factor
                    )
                    cast_fn(m_cast)
                    sd_cast = m_cast.state_dict()
                    m_reloaded = transformer_mod.TimestepEmbedder(
                        hidden_size=16,
                        frequency_embedding_size=32,
                        time_factor=factor,
                    )
                    m_reloaded.load_state_dict(sd_cast, strict=True)
                    self.assertEqual(m_reloaded.time_factor, factor)

            # Meta-initialized embedder + strict legacy load with matching 1.0 and assign=True moves cleanly to device.
            with torch.device("meta"):
                meta_emb = transformer_mod.TimestepEmbedder(
                    hidden_size=16, frequency_embedding_size=256, time_factor=1.0
                )
            emb_legacy_sd = {
                k.removeprefix("time_embedding."): v.clone()
                for k, v in legacy_sd.items()
                if k.startswith("time_embedding.")
            }
            meta_emb.load_state_dict(emb_legacy_sd, strict=True, assign=True)
            meta_emb = meta_emb.to("cpu")
            self.assertEqual(meta_emb.time_factor, 1.0)
            with torch.no_grad():
                self.assertTrue(torch.equal(meta_emb(t), emb_legacy))

            # Compiled TimestepEmbedder forward stays fullgraph-clean (no struct calls).
            compiled_emb = torch.compile(
                fresh_new_model.time_embedding, backend="aot_eager", fullgraph=True
            )
            with torch.no_grad():
                torch.testing.assert_close(
                    compiled_emb(t), emb_fresh_new, rtol=0.0, atol=0.0
                )

    def test_image_unet_time_factor_default_and_scaling(self) -> None:
        with _import_image_unet() as unet_mod, torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(171)
            unet_default = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
            )
            # UNetModel zero-initializes its output projection; populate non-zero
            # weights so forward outputs depend non-trivially on time embeddings.
            with torch.no_grad():
                for p in unet_default.parameters():
                    if p.abs().max().item() == 0.0:
                        p.normal_(0.0, 0.2)
            state = {
                k: v.clone()
                for k, v in unet_default.state_dict().items()
                if not k.endswith("_time_factor")
            }
            unet_scaled = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
                time_factor=1000.0,
            )
            # Parameter-only strict=False copy keeps configured time_factor=1000.0 intact!
            unet_scaled.load_state_dict(
                dict(unet_default.named_parameters()), strict=False
            )
            unet_default.eval()
            unet_scaled.eval()

            self.assertEqual(unet_default.time_factor, 1.0)
            self.assertEqual(unet_scaled.time_factor, 1000.0)

            x = torch.randn(2, 3, 8, 8)
            t = torch.tensor([0.2, 0.8])
            with torch.no_grad():
                out_default_at_scaled_t = unet_default(x, t * 1000.0)
                out_scaled = unet_scaled(x, t)
                out_default = unet_default(x, t)

            torch.testing.assert_close(
                out_scaled, out_default_at_scaled_t, rtol=1e-5, atol=1e-5
            )
            self.assertGreater((out_scaled - out_default).abs().max().item(), 1e-3)

            # Parameter-only strict=False copy between identically configured 1000.0 UNets preserves 1000.0.
            unet_param_copy = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
                time_factor=1000.0,
            ).eval()
            unet_param_copy.load_state_dict(
                dict(unet_scaled.named_parameters()), strict=False
            )
            self.assertEqual(unet_param_copy.time_factor, 1000.0)
            with torch.no_grad():
                self.assertTrue(torch.equal(unet_param_copy(x, t), out_scaled))

            # Loading a time_factor=1000.0 checkpoint succeeds into 1000.0 and fails loud into 1.0.
            scaled_sd = {k: v.clone() for k, v in unet_scaled.state_dict().items()}
            resumed_match = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
                time_factor=1000.0,
            ).eval()
            resumed_match.load_state_dict(scaled_sd, strict=True)
            with torch.no_grad():
                self.assertTrue(torch.equal(resumed_match(x, t), out_scaled))

            resumed_mismatch = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
            )
            with self.assertRaisesRegex(ValueError, "time_factor"):
                resumed_mismatch.load_state_dict(scaled_sd, strict=True)
            self.assertEqual(resumed_mismatch.time_factor, 1.0)

            # EMA wrapper validates time_factor on strict load (matching succeeds, mismatch fails loud).
            ema_mod = importlib.import_module("models.ema")
            ema_src = ema_mod.EMA(model=unet_scaled)
            ema_sd = {k: v.clone() for k, v in ema_src.state_dict().items()}
            ema_match = ema_mod.EMA(
                model=unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    use_scale_shift_norm=True,
                    time_factor=1000.0,
                )
            )
            ema_match.load_state_dict(ema_sd, strict=True)
            self.assertEqual(ema_match.model.time_factor, 1000.0)

            ema_mismatch = ema_mod.EMA(
                model=unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    use_scale_shift_norm=True,
                )
            )
            with self.assertRaisesRegex(ValueError, "time_factor"):
                ema_mismatch.load_state_dict(ema_sd, strict=True)

            # Strict load of a legacy checkpoint (no _time_factor) succeeds into 1.0 and fails loud into 1000.0.
            legacy_into_default = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
            ).eval()
            legacy_into_default.load_state_dict(state, strict=True)
            with torch.no_grad():
                self.assertTrue(torch.equal(legacy_into_default(x, t), out_default))

            legacy_into_scaled = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                use_scale_shift_norm=True,
                time_factor=1000.0,
            )
            with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                legacy_into_scaled.load_state_dict(state, strict=True)

            # Legacy positional arguments must preserve existing field binding (image_size=32, time_factor=1.0).
            unet_pos = unet_mod.UNetModel(
                3,
                32,
                3,
                1,
                (),
                0.0,
                (1,),
                True,
                2,
                None,
                False,
                1,
                -1,
                -1,
                True,
                False,
                False,
                False,
                False,
                True,
                32,
            )
            self.assertEqual(unet_pos.image_size, 32)
            self.assertEqual(unet_pos.time_factor, 1.0)

            for bad_tf in (0.0, 1e-50, 1e39):
                with self.assertRaises(ValueError):
                    unet_mod.UNetModel(
                        in_channels=3,
                        model_channels=32,
                        out_channels=3,
                        num_res_blocks=1,
                        attention_resolutions=(),
                        channel_mult=(1,),
                        time_factor=bad_tf,
                    )
            with self.assertRaises(TypeError):
                unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    time_factor=True,  # type: ignore[arg-type]
                )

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

        for bad in (0.0, -10.0, float("inf"), float("nan"), 1e39):
            with self.assertRaises(ValueError):
                mod.TimestepEmbedder(hidden_size=16, time_factor=bad)
            with self.assertRaises(ValueError):
                nn_mod.timestep_embedding(t, dim=16, time_factor=bad)

        for bad_period in (0.0, -10.0, float("inf"), float("nan"), 1e-45):
            with self.assertRaises(ValueError):
                mod.TimestepEmbedder.timestep_embedding(
                    t, dim=32, max_period=bad_period
                )
            with self.assertRaises(ValueError):
                nn_mod.timestep_embedding(t, dim=32, max_period=bad_period)

        # Factors that round to 0 in float32 must fail loud before training.
        with self.assertRaises(ValueError):
            mod.TimestepEmbedder(hidden_size=16, time_factor=1e-50)
        with self.assertRaises(ValueError):
            mod.TimestepEmbedder.timestep_embedding(t, dim=32, time_factor=1e-50)
        with self.assertRaises(ValueError):
            nn_mod.timestep_embedding(t, dim=32, time_factor=1e-50)

        # Unsafe combined (max_period < 1, large time_factor) phase overflow must fail loud,
        # including float32 exp rounding boundaries.
        for bad_period, bad_tf in (
            (0.01, 1e38),
            (0.001, 5.240097595374605e35),
            (0.123, 4.771176262462429e37),
        ):
            with self.subTest(bad_period=bad_period, bad_tf=bad_tf):
                with self.assertRaises(ValueError):
                    mod.TimestepEmbedder(
                        hidden_size=16,
                        frequency_embedding_size=32,
                        max_period=bad_period,
                        time_factor=bad_tf,
                    )
                with self.assertRaises(ValueError):
                    mod.TimestepEmbedder.timestep_embedding(
                        t, dim=32, max_period=bad_period, time_factor=bad_tf
                    )
                with self.assertRaises(ValueError):
                    nn_mod.timestep_embedding(
                        t, dim=32, max_period=bad_period, time_factor=bad_tf
                    )

        # dim == 1 must return shape (N, 1) of zeros (not (N, 0)); dim <= 0 / non-int must fail loud.
        t_two = torch.tensor([0.2, 0.8])
        for helper in (
            mod.TimestepEmbedder.timestep_embedding,
            nn_mod.timestep_embedding,
        ):
            emb_1 = helper(t_two, dim=1)
            self.assertEqual(emb_1.shape, (2, 1))
            torch.testing.assert_close(emb_1, torch.zeros(2, 1), rtol=0.0, atol=0.0)
            for bad_dim in (0, -2):
                with self.assertRaises(ValueError):
                    helper(t_two, dim=bad_dim)
            for bad_dim_type in (True, 1.5):
                with self.assertRaises(TypeError):
                    helper(t_two, dim=bad_dim_type)  # type: ignore[arg-type]

        # Image CLI parser and model factory expose and forward time_factor cleanly.
        with _import_image_unet() as _, torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(172)
            parser_mod = _load_module(
                "examples/image/train_arg_parser.py", "_test_image_parser"
            )
            default_args = parser_mod.get_args_parser().parse_args([])
            self.assertEqual(default_args.time_factor, 1.0)
            scaled_args = parser_mod.get_args_parser().parse_args(
                ["--time_factor", "1000.0"]
            )
            self.assertEqual(scaled_args.time_factor, 1000.0)

            cfg_mod = importlib.import_module("models.model_configs")
            m_default = cfg_mod.instantiate_model(
                architecture="cifar10", is_discrete=False
            )
            m_scaled = cfg_mod.instantiate_model(
                architecture="cifar10", is_discrete=False, time_factor=1000.0
            )
            self.assertEqual(m_default.time_factor, 1.0)
            self.assertEqual(m_scaled.time_factor, 1000.0)
            with self.assertRaises(ValueError):
                cfg_mod.instantiate_model(
                    architecture="cifar10", is_discrete=True, time_factor=1000.0
                )

        # Rejected --resume with mismatched --time_factor must leave existing args.json intact.
        import numpy as np

        np_state = np.random.get_state()
        try:
            cuda_devices = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with _import_image_train() as train_mod, torch.random.fork_rng(
                devices=cuda_devices
            ):
                torch.default_generator.manual_seed(173)
                parser_mod = _load_module(
                    "examples/image/train_arg_parser.py", "_test_image_parser_resume"
                )
                cfg_mod = importlib.import_module("models.model_configs")
                with tempfile.TemporaryDirectory() as tmpdir:
                    out_dir = pathlib.Path(tmpdir)
                    ckpt_path = out_dir / "checkpoint.pth"
                    args_path = out_dir / "args.json"
                    args_path.write_text(
                        json.dumps({"dataset": "cifar10", "time_factor": 1000.0}),
                        encoding="utf-8",
                    )
                    scaled_m = cfg_mod.instantiate_model(
                        architecture="cifar10", is_discrete=False, time_factor=1000.0
                    )
                    torch.save(
                        {
                            "model": scaled_m.state_dict(),
                            "optimizer": torch.optim.AdamW(
                                scaled_m.parameters()
                            ).state_dict(),
                            "epoch": 0,
                        },
                        ckpt_path,
                    )

                    orig_build_ds = train_mod._build_dataset
                    try:
                        train_mod._build_dataset = (
                            lambda a: torch.utils.data.TensorDataset(
                                torch.zeros(4, 3, 32, 32),
                                torch.zeros(4, dtype=torch.long),
                            )
                        )
                        bad_args = parser_mod.get_args_parser().parse_args(
                            [
                                "--dataset",
                                "cifar10",
                                "--device",
                                "cpu",
                                "--num_workers",
                                "0",
                                "--batch_size",
                                "2",
                                "--output_dir",
                                str(out_dir),
                                "--resume",
                                str(ckpt_path),
                                "--epochs",
                                "1",
                            ]
                        )
                        bad_args.distributed = False
                        with self.assertRaisesRegex(ValueError, "time_factor"):
                            train_mod._run(bad_args)
                        saved_meta = json.loads(args_path.read_text(encoding="utf-8"))
                        self.assertEqual(saved_meta["time_factor"], 1000.0)

                        # A matching --time_factor resume must be forwarded to UNetModel and accepted.
                        good_args = parser_mod.get_args_parser().parse_args(
                            [
                                "--dataset",
                                "cifar10",
                                "--device",
                                "cpu",
                                "--num_workers",
                                "0",
                                "--batch_size",
                                "2",
                                "--output_dir",
                                str(out_dir),
                                "--resume",
                                str(ckpt_path),
                                "--epochs",
                                "1",
                                "--time_factor",
                                "1000",
                            ]
                        )
                        good_args.distributed = False
                        train_mod._run(good_args)
                        self.assertEqual(good_args.start_epoch, 1)
                        resumed_meta = json.loads(args_path.read_text(encoding="utf-8"))
                        self.assertEqual(resumed_meta["time_factor"], 1000.0)
                        self.assertEqual(resumed_meta["start_epoch"], 1)

                        # Meta-device load_state_dict(..., assign=True) with _time_factor present succeeds.
                        emb_src = mod.TimestepEmbedder(
                            hidden_size=16,
                            frequency_embedding_size=32,
                            time_factor=1000.0,
                        )
                        emb_ckpt = out_dir / "emb.pt"
                        torch.save(emb_src.state_dict(), emb_ckpt)
                        sd_meta = torch.load(
                            emb_ckpt, map_location="meta", weights_only=True
                        )
                        with torch.device("meta"):
                            emb_meta = mod.TimestepEmbedder(
                                hidden_size=16,
                                frequency_embedding_size=32,
                                time_factor=1000.0,
                            )
                        emb_meta.load_state_dict(sd_meta, strict=True, assign=True)

                        unet_ckpt = out_dir / "unet.pt"
                        torch.save(scaled_m.state_dict(), unet_ckpt)
                        unet_meta_sd = torch.load(
                            unet_ckpt, map_location="meta", weights_only=True
                        )
                        with torch.device("meta"):
                            unet_meta = cfg_mod.instantiate_model(
                                architecture="cifar10",
                                is_discrete=False,
                                time_factor=1000.0,
                            )
                        unet_meta.load_state_dict(
                            unet_meta_sd, strict=True, assign=True
                        )

                        # Calling state_dict() inside `with torch.device("meta"):` must still
                        # emit CPU _time_factor and reject mismatched assign=True loads!
                        with torch.device("meta"):
                            emb_meta_mismatch = mod.TimestepEmbedder(
                                hidden_size=16,
                                frequency_embedding_size=32,
                                time_factor=1.0,
                            )
                            sd_inside_meta = emb_src.state_dict()
                            self.assertFalse(sd_inside_meta["_time_factor"].is_meta)
                            with self.assertRaisesRegex(ValueError, "time_factor"):
                                emb_meta_mismatch.load_state_dict(
                                    sd_inside_meta, strict=True, assign=True
                                )
                            unet_meta_mismatch = cfg_mod.instantiate_model(
                                architecture="cifar10",
                                is_discrete=False,
                                time_factor=1.0,
                            )
                            unet_sd_inside_meta = scaled_m.state_dict()
                            self.assertFalse(
                                unet_sd_inside_meta["_time_factor"].is_meta
                            )
                            with self.assertRaisesRegex(ValueError, "time_factor"):
                                unet_meta_mismatch.load_state_dict(
                                    unet_sd_inside_meta, strict=True, assign=True
                                )

                        # Meta _time_factor mixed with real materialized weights is rejected loudly.
                        mixed_meta_sd = dict(emb_src.state_dict())
                        mixed_meta_sd["_time_factor"] = torch.empty(
                            (), dtype=torch.float64, device="meta"
                        )
                        with self.assertRaisesRegex(RuntimeError, "meta metadata"):
                            emb_src.load_state_dict(mixed_meta_sd, strict=True)
                        mixed_meta_unet_sd = dict(scaled_m.state_dict())
                        mixed_meta_unet_sd["_time_factor"] = torch.empty(
                            (), dtype=torch.float64, device="meta"
                        )
                        unet_default = cfg_mod.instantiate_model(
                            architecture="cifar10", is_discrete=False
                        )
                        with self.assertRaisesRegex(RuntimeError, "meta metadata"):
                            unet_default.load_state_dict(
                                mixed_meta_unet_sd, strict=True
                            )

                        # Boolean _time_factor tensor in state_dict is rejected.
                        bad_bool_sd = dict(emb_src.state_dict())
                        bad_bool_sd["_time_factor"] = torch.tensor(True)
                        with self.assertRaisesRegex(RuntimeError, "numeric scalar"):
                            emb_src.load_state_dict(bad_bool_sd, strict=True)
                    finally:
                        train_mod._build_dataset = orig_build_ds
        finally:
            np.random.set_state(np_state)

        # Subnormal float32 time_factor (e.g. 2^-149) and non-1D time tensors fail loud.
        with self.assertRaises(ValueError):
            mod.TimestepEmbedder.timestep_embedding(
                torch.tensor([0.5]), dim=8, time_factor=2.0**-149
            )
        with self.assertRaises(ValueError):
            nn_mod.timestep_embedding(torch.tensor([0.5]), dim=8, time_factor=2.0**-149)
        for bad_t in (torch.tensor(0.5), torch.tensor([[0.2], [0.8]])):
            with self.assertRaisesRegex(ValueError, "1-D"):
                mod.TimestepEmbedder.timestep_embedding(bad_t, dim=4)
            with self.assertRaisesRegex(ValueError, "1-D"):
                nn_mod.timestep_embedding(bad_t, dim=5)

        # Safe max_period < 1 combinations remain supported with finite embeddings.
        t_pair = torch.tensor([0.0, 1.0])
        emb_sub_text = mod.TimestepEmbedder.timestep_embedding(
            t_pair, dim=32, max_period=0.01, time_factor=1.0
        )
        emb_sub_img = nn_mod.timestep_embedding(
            t_pair, dim=32, max_period=0.01, time_factor=1.0
        )
        self.assertTrue(torch.isfinite(emb_sub_text).all())
        self.assertTrue(torch.isfinite(emb_sub_img).all())
        self.assertGreater((emb_sub_text[1] - emb_sub_text[0]).abs().max().item(), 0.5)
        torch.testing.assert_close(emb_sub_text, emb_sub_img, rtol=0.0, atol=0.0)

        for bad_type in (True, "1000"):
            with self.assertRaises(TypeError):
                mod.TimestepEmbedder(hidden_size=16, time_factor=bad_type)
            with self.assertRaises(TypeError):
                nn_mod.timestep_embedding(t, dim=16, time_factor=bad_type)


if __name__ == "__main__":
    unittest.main()
