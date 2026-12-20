# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from typing import Iterator

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_IMAGE_DIR = os.path.join(_REPO_ROOT, "examples", "image")
_TEXT_DIR = os.path.join(_REPO_ROOT, "examples", "text")


def _module_under_directory(mod: object, directory: str) -> bool:
    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str) and mod_file.startswith(directory):
        return True
    mod_path = getattr(mod, "__path__", None)
    if mod_path is not None:
        return any(
            isinstance(entry, str) and entry.startswith(directory) for entry in mod_path
        )
    return False


@contextmanager
def _scoped_sys_path(directory: str) -> Iterator[None]:
    """Temporarily prepend `directory` to sys.path and clean up example modules including namespace packages."""
    prev_modules = set(sys.modules.keys())
    sys.path.insert(0, directory)
    try:
        yield
    finally:
        if directory in sys.path:
            sys.path.remove(directory)
        for name in list(sys.modules.keys() - prev_modules):
            mod = sys.modules.get(name)
            if mod is not None and _module_under_directory(mod, directory):
                sys.modules.pop(name, None)


def _load_module_from_file(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestImageExampleComponents(unittest.TestCase):
    def test_unet_and_discrete_unet_forward_and_input_gradients(self) -> None:
        """Multi-step SGD verifies gradients cross zero_module heads to input conv, class emb, and pixel emb."""
        with _scoped_sys_path(_IMAGE_DIR):
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(401)
                t = torch.tensor([0.2, 0.8])
                labels = torch.tensor([1, 5], dtype=torch.long)
                x_cont = torch.randn(2, 3, 16, 16)
                target_cont = torch.randn(2, 3, 16, 16)
                x_disc = torch.randint(0, 17, (2, 3, 16, 16))

                unet = unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(2,),
                    channel_mult=(1, 2),
                    num_classes=10,
                    num_heads=2,
                    use_scale_shift_norm=True,
                    use_new_attention_order=True,
                )
                opt_cont = torch.optim.SGD(unet.parameters(), lr=0.05)
                # 3 steps move zero_module heads off zero so gradients reach backbone & embeddings.
                for _ in range(3):
                    opt_cont.zero_grad(set_to_none=True)
                    out = unet(x_cont, t, extra={"label": labels})
                    self.assertEqual(out.shape, (2, 3, 16, 16))
                    self.assertTrue(torch.isfinite(out).all())
                    loss = torch.nn.functional.mse_loss(out, target_cont)
                    loss.backward()
                    opt_cont.step()

                for param in (unet.input_blocks[0][0].weight, unet.label_emb.weight):
                    self.assertIsNotNone(param.grad)
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.abs().sum().item(), 0.0)
                del unet, opt_cont

                # Discrete UNet: model_channels * channel_mult[0] must divide 32 (GroupNorm) and 3 (RGB).
                dunet = disc_mod.DiscreteUNetModel(
                    vocab_size=17,
                    in_channels=3,
                    model_channels=96,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(2,),
                    channel_mult=(1, 2),
                    num_heads=2,
                )
                opt_disc = torch.optim.SGD(dunet.parameters(), lr=0.05)
                for _ in range(3):
                    opt_disc.zero_grad(set_to_none=True)
                    logits = dunet(x_disc, t, extra={})
                    self.assertEqual(logits.shape, (2, 3, 16, 16, 17))
                    self.assertTrue(torch.isfinite(logits).all())
                    dloss = torch.nn.functional.cross_entropy(
                        logits.flatten(0, -2), x_disc.flatten()
                    )
                    dloss.backward()
                    opt_disc.step()

                pix_grad = dunet.pixel_embedding.embedding_table.weight.grad
                self.assertIsNotNone(pix_grad)
                assert pix_grad is not None
                self.assertTrue(torch.isfinite(pix_grad).all())
                self.assertGreater(pix_grad.abs().sum().item(), 0.0)

    def test_ema_update_backup_and_restore(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            ema_mod = importlib.import_module("models.ema")
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(402)
                base = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                base.weight.fill_(1.0)
            ema = ema_mod.EMA(base, decay=0.9)

            with torch.no_grad():
                base.weight.fill_(3.0)
            ema.update_ema()
            expected_shadow = 1.0 - (1.0 - 2.0 / 11.0) * (1.0 - 3.0)
            torch.testing.assert_close(
                ema.shadow_params[0],
                torch.full_like(base.weight, expected_shadow),
                rtol=1e-6,
                atol=1e-6,
            )

            ema.train(False)
            torch.testing.assert_close(
                base.weight, torch.full_like(base.weight, expected_shadow)
            )
            ema.train(True)
            torch.testing.assert_close(base.weight, torch.full_like(base.weight, 3.0))

    def test_edm_time_discretization_and_grad_norm(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            edm_mod = importlib.import_module("training.edm_time_discretization")
            gs_mod = importlib.import_module("training.grad_scaler")

            ts = edm_mod.get_time_discretization(nfes=20, rho=7)
            self.assertEqual(ts.shape, (21,))
            # Exact endpoints: sigma_max=80 -> 1 - 80/81 = 1/81; sigma_min=0.002 -> 1 - 0.002/1.002 = 1/1.002.
            torch.testing.assert_close(
                ts[0],
                torch.tensor(1.0 / 81.0, dtype=torch.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            torch.testing.assert_close(
                ts[-2],
                torch.tensor(1.0 / 1.002, dtype=torch.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            torch.testing.assert_close(
                ts[-1],
                torch.tensor(1.0, dtype=torch.float64),
                rtol=0.0,
                atol=1e-12,
            )
            self.assertTrue((torch.diff(ts) > 0).all())

            p1 = torch.nn.Parameter(torch.zeros(2))
            p2 = torch.nn.Parameter(torch.zeros(2))
            p1.grad = torch.tensor([3.0, 0.0])
            p2.grad = torch.tensor([0.0, 4.0])
            torch.testing.assert_close(
                gs_mod.get_grad_norm_([p1, p2], norm_type=2.0),
                torch.tensor(5.0),
            )
            torch.testing.assert_close(
                gs_mod.get_grad_norm_([p1, p2], norm_type=float("inf")),
                torch.tensor(4.0),
            )

    def test_model_configs_instantiate_cifar10_variants(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            cfg_mod = importlib.import_module("models.model_configs")
            ema_mod = importlib.import_module("models.ema")
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(403)
                cont = cfg_mod.instantiate_model(
                    architechture="cifar10", is_discrete=False, use_ema=False
                )
                self.assertIsInstance(cont, unet_mod.UNetModel)
                del cont

                cont_ema = cfg_mod.instantiate_model(
                    architechture="cifar10", is_discrete=False, use_ema=True
                )
                self.assertIsInstance(cont_ema, ema_mod.EMA)
                self.assertIsInstance(cont_ema.model, unet_mod.UNetModel)
                del cont_ema

                disc = cfg_mod.instantiate_model(
                    architechture="cifar10", is_discrete=True, use_ema=False
                )
                self.assertIsInstance(disc, disc_mod.DiscreteUNetModel)
                del disc

            with self.assertRaises(AssertionError):
                cfg_mod.instantiate_model(
                    architechture="unknown", is_discrete=False, use_ema=False
                )

    def test_image_save_model_writes_expected_checkpoint_files(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            ls_mod = importlib.import_module("training.load_and_save")

            class _DummyScaler:
                def state_dict(self):
                    return {"scale": 1024.0}

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(404)
                model = torch.nn.Linear(4, 2)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
                # A fresh optimizer has no momentum buffers to save.
                model(torch.ones(2, 4)).sum().backward()
                optimizer.step()
                sched.step()
                with tempfile.TemporaryDirectory() as tmpdir:
                    args = argparse.Namespace(output_dir=tmpdir)
                    ls_mod.save_model(
                        args=args,
                        epoch=7,
                        model=model,
                        model_without_ddp=model,
                        optimizer=optimizer,
                        lr_schedule=sched,
                        loss_scaler=_DummyScaler(),
                    )
                    for filename in ("checkpoint-7.pth", "checkpoint.pth"):
                        with self.subTest(filename=filename):
                            path = os.path.join(tmpdir, filename)
                            self.assertTrue(os.path.isfile(path))
                            # Only inspect the file this test wrote. This checks
                            # the saved payload, not compatibility with load_model.
                            loaded = torch.load(
                                path, map_location="cpu", weights_only=False
                            )
                            self.assertIn("epoch", loaded)
                            self.assertEqual(loaded["epoch"], 7)
                            self.assertEqual(loaded["scaler"], {"scale": 1024.0})
                            self.assertIn("model", loaded)
                            self.assertIn("optimizer", loaded)
                            self.assertIn("lr_schedule", loaded)
                            torch.testing.assert_close(
                                loaded["model"], model.state_dict(), rtol=0.0, atol=0.0
                            )
                            torch.testing.assert_close(
                                loaded["optimizer"],
                                optimizer.state_dict(),
                                rtol=0.0,
                                atol=0.0,
                            )
                            self.assertEqual(loaded["lr_schedule"], sched.state_dict())


class TestTextExampleComponents(unittest.TestCase):
    def test_source_distributions_path_and_loss_helpers(self) -> None:
        with _scoped_sys_path(_TEXT_DIR):
            flow_mod = importlib.import_module("logic.flow")

            masked = flow_mod.get_source_distribution("mask", vocab_size=100)
            self.assertTrue(masked.masked)
            ms = masked.sample((3, 5), device=torch.device("cpu"))
            self.assertEqual(ms.shape, (3, 5))
            self.assertEqual(ms.dtype, torch.long)
            self.assertTrue((ms == 100).all())

            unif = flow_mod.get_source_distribution("uniform", vocab_size=100)
            self.assertFalse(unif.masked)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(405)
                us = unif.sample_like(ms)
            self.assertEqual(us.shape, (3, 5))
            self.assertTrue((us >= 0).all() and (us < 100).all())

            path = flow_mod.get_path("polynomial", exponent=2.0)
            self.assertIsInstance(path, MixtureDiscreteProbPath)
            loss_ce = flow_mod.get_loss_function("cross_entropy")
            self.assertIsInstance(loss_ce, torch.nn.CrossEntropyLoss)
            loss_kl = flow_mod.get_loss_function("generalized_kl", path=path)
            self.assertIsInstance(loss_kl, MixturePathGeneralizedKL)

            with self.assertRaises(ValueError):
                flow_mod.get_source_distribution("unknown", vocab_size=10)
            with self.assertRaises(ValueError):
                flow_mod.get_path("unknown")
            with self.assertRaises(ValueError):
                flow_mod.get_loss_function("unknown")

    def test_wt_detokenizer_and_stateful_sampler_resume(self) -> None:
        tok_mod = _load_module_from_file(
            "_text_tokenizer", os.path.join(_TEXT_DIR, "data", "tokenizer.py")
        )
        data_utils = _load_module_from_file(
            "_text_data_utils", os.path.join(_TEXT_DIR, "data", "utils.py")
        )

        cleaned = tok_mod.wt_detokenizer("Hello , world ! 1 @-@ 2 ( test ) . ")
        self.assertIn("Hello, world!", cleaned)
        self.assertIn("1-2", cleaned)
        self.assertIn("(test)", cleaned)

        ds = list(range(20))
        sampler = data_utils.StatefulDistributedSampler(
            dataset=ds, num_replicas=1, rank=0, shuffle=True, seed=42
        )
        full_order = list(sampler)
        self.assertEqual(len(full_order), 20)

        it = iter(sampler)
        first_half = [next(it) for _ in range(7)]
        ckpt = sampler.state_dict()
        self.assertEqual(ckpt["yielded"], 7)

        resumed = data_utils.StatefulDistributedSampler(
            dataset=ds, num_replicas=1, rank=0, shuffle=True, seed=42
        )
        resumed.load_state_dict(ckpt)
        second_half = list(resumed)
        self.assertEqual(first_half + second_half, full_order)

        with self.assertRaises(ValueError):
            resumed.load_state_dict({"bad": 0})
        with self.assertRaises(ValueError):
            resumed.load_state_dict({"yielded": -1})


if __name__ == "__main__":
    unittest.main()
