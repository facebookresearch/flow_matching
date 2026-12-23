# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from typing import Any, Dict, Iterator, List
from unittest.mock import patch

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath

_HAS_IMAGE_EXTRAS = (
    importlib.util.find_spec("torchvision") is not None
    and importlib.util.find_spec("torchmetrics") is not None
    and importlib.util.find_spec("PIL") is not None
)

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

                # Calling UNetModel without "label" must not mutate caller's extra dict.
                caller_extra: Dict[str, torch.Tensor] = {}
                out_uncond = unet(x_cont, t, extra=caller_extra)
                self.assertEqual(out_uncond.shape, (2, 3, 16, 16))
                self.assertEqual(caller_extra, {})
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

            self.assertIs(ema.eval(), ema)
            torch.testing.assert_close(
                base.weight, torch.full_like(base.weight, expected_shadow)
            )
            self.assertIs(ema.train(), ema)
            torch.testing.assert_close(base.weight, torch.full_like(base.weight, 3.0))

            # Frozen parameters must not misalign backup/restore against tracked params.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(406)
                frozen_layer = torch.nn.Linear(4, 4, bias=False)
                trainable_layer = torch.nn.Linear(4, 2, bias=False)
                mixed = torch.nn.Sequential(frozen_layer, trainable_layer)
            frozen_layer.weight.requires_grad_(False)
            with torch.no_grad():
                frozen_layer.weight.fill_(7.0)
                trainable_layer.weight.fill_(1.0)
            mixed_ema = ema_mod.EMA(mixed, decay=0.9)
            with torch.no_grad():
                trainable_layer.weight.fill_(5.0)
            mixed_ema.update_ema()
            mixed_ema.eval()
            torch.testing.assert_close(
                frozen_layer.weight, torch.full_like(frozen_layer.weight, 7.0)
            )
            mixed_ema.train()
            torch.testing.assert_close(
                trainable_layer.weight, torch.full_like(trainable_layer.weight, 5.0)
            )

            # Freezing an equal-shaped layer between eval() and train() must not
            # misalign restored parameters, and eval() inside inference_mode()
            # must not cache inference-mode backups that fail outside inference_mode().
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(408)
                layer_a = torch.nn.Linear(4, 4, bias=False)
                layer_b = torch.nn.Linear(4, 4, bias=False)
                pair = torch.nn.Sequential(layer_a, layer_b)
            with torch.no_grad():
                layer_a.weight.fill_(1.0)
                layer_b.weight.fill_(2.0)
            pair_ema = ema_mod.EMA(pair, decay=0.9)
            with torch.no_grad():
                layer_a.weight.fill_(10.0)
                layer_b.weight.fill_(20.0)
            with torch.inference_mode():
                pair_ema.eval()
                torch.testing.assert_close(
                    layer_a.weight, torch.full_like(layer_a.weight, 1.0)
                )
                torch.testing.assert_close(
                    layer_b.weight, torch.full_like(layer_b.weight, 2.0)
                )
            layer_a.weight.requires_grad_(False)
            pair_ema.train()
            torch.testing.assert_close(
                layer_a.weight, torch.full_like(layer_a.weight, 10.0)
            )
            torch.testing.assert_close(
                layer_b.weight, torch.full_like(layer_b.weight, 20.0)
            )
            # Re-entering eval() outside inference_mode() must reuse/update backups cleanly.
            pair_ema.eval()
            torch.testing.assert_close(
                layer_a.weight, torch.full_like(layer_a.weight, 1.0)
            )
            pair_ema.train()
            torch.testing.assert_close(
                layer_a.weight, torch.full_like(layer_a.weight, 10.0)
            )

            # load_state_dict(..., assign=True) combined with freezing an equal-shaped
            # layer between eval() and train() must resolve replaced Parameters by name
            # and keep shadow/backup alignment intact (fails on main where requires_grad
            # is re-enumerated dynamically).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(409)
                asgn_a = torch.nn.Linear(2, 2, bias=False)
                asgn_b = torch.nn.Linear(2, 2, bias=False)
                assigned_ema = ema_mod.EMA(
                    torch.nn.Sequential(asgn_a, asgn_b), decay=0.9
                )
            new_state = {
                "num_updates": torch.tensor(0),
                "model.0.weight": torch.full((2, 2), 10.0),
                "model.1.weight": torch.full((2, 2), 20.0),
                "shadow_params.0": torch.full((2, 2), 1.0),
                "shadow_params.1": torch.full((2, 2), 2.0),
            }
            assigned_ema.load_state_dict(new_state, assign=True)
            assigned_ema.eval()
            torch.testing.assert_close(
                assigned_ema.model.get_parameter("0.weight"),
                torch.full((2, 2), 1.0),
                rtol=0.0,
                atol=1e-6,
            )
            assigned_ema.model.get_parameter("0.weight").requires_grad_(False)
            assigned_ema.train()
            torch.testing.assert_close(
                assigned_ema.model.get_parameter("0.weight"),
                torch.full((2, 2), 10.0),
                rtol=0.0,
                atol=1e-6,
            )
            torch.testing.assert_close(
                assigned_ema.model.get_parameter("1.weight"),
                torch.full((2, 2), 20.0),
                rtol=0.0,
                atol=1e-6,
            )
            assigned_ema.update_ema()
            # num_updates=1 -> decay = 2/11 -> shadow[1] = 2/11 * 2 + 9/11 * 20 = 184/11
            torch.testing.assert_close(
                assigned_ema.shadow_params[1],
                torch.full((2, 2), 184.0 / 11.0),
                rtol=1e-5,
                atol=1e-5,
            )

            # Eval inside torch.inference_mode() after assign=True followed by
            # train() and eval() outside inference_mode() must allocate ordinary backups
            # (fails on main where backups become inference tensors).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(410)
                inf_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
            inf_state = {
                "num_updates": torch.tensor(0),
                "model.weight": torch.zeros(1, 2),
                "model.bias": torch.tensor([10.0]),
                "shadow_params.0": torch.zeros(1, 2),
                "shadow_params.1": torch.tensor([2.0]),
            }
            inf_ema.load_state_dict(inf_state, assign=True)
            with torch.inference_mode():
                inf_ema.eval()
            inf_ema.train()
            inf_ema.eval()
            inf_ema.train()
            torch.testing.assert_close(
                inf_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )

            # Backup reuse must reallocate on dtype change (fp16 -> fp32 must not truncate).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(411)
                dtype_ema = ema_mod.EMA(torch.nn.Linear(2, 1, bias=False), decay=0.9)
            dtype_ema.half()
            dtype_ema.eval()
            dtype_ema.train()
            dtype_ema.float()
            exact_val = torch.tensor(
                [[1.0003000498, 2.0007000000]], dtype=torch.float32
            )
            with torch.no_grad():
                dtype_ema.model.weight.copy_(exact_val)
            dtype_ema.eval()
            dtype_ema.train()
            torch.testing.assert_close(
                dtype_ema.model.weight, exact_val, rtol=0.0, atol=0.0
            )

            # load_state_dict during eval() must refresh backups from incoming live
            # weights (10.0) and activate incoming shadow weights (2.0), not stale (3.0).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(412)
                eval_load_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
            with torch.no_grad():
                eval_load_ema.model.bias.fill_(3.0)
            eval_load_ema.eval()
            eval_load_state = {
                "num_updates": torch.tensor(0),
                "model.weight": torch.zeros(1, 2),
                "model.bias": torch.tensor([10.0]),
                "shadow_params.0": torch.zeros(1, 2),
                "shadow_params.1": torch.tensor([2.0]),
            }
            eval_load_ema.load_state_dict(eval_load_state)
            torch.testing.assert_close(
                eval_load_ema.model.bias, torch.tensor([2.0]), rtol=0.0, atol=0.0
            )
            eval_load_ema.train()
            torch.testing.assert_close(
                eval_load_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )

            # Partial eval-mode load (direct and via parent module) must preserve
            # backups for omitted live keys rather than overwriting them with shadows.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(413)
                p_la = torch.nn.Linear(2, 2, bias=False)
                p_lb = torch.nn.Linear(2, 2, bias=False)
                p_seq = torch.nn.Sequential(p_la, p_lb)
            with torch.no_grad():
                p_la.weight.fill_(1.0)
                p_lb.weight.fill_(2.0)
            partial_ema = ema_mod.EMA(p_seq, decay=0.9)
            with torch.no_grad():
                p_la.weight.fill_(10.0)
                p_lb.weight.fill_(20.0)
            parent_wrap = torch.nn.Sequential(partial_ema)
            parent_wrap.eval()
            # Unrelated partial load via parent must preserve both live backups (10, 20).
            parent_wrap.load_state_dict(
                {"0.num_updates": torch.tensor(1)}, strict=False
            )
            parent_wrap.train()
            torch.testing.assert_close(
                p_la.weight, torch.full_like(p_la.weight, 10.0), rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                p_lb.weight, torch.full_like(p_lb.weight, 20.0), rtol=0.0, atol=0.0
            )
            # Loading ONLY layer 0 live weight=30 during eval() must restore (30, 20).
            partial_ema.eval()
            partial_ema.load_state_dict(
                {"model.0.weight": torch.full_like(p_la.weight, 30.0)}, strict=False
            )
            torch.testing.assert_close(
                p_la.weight, torch.full_like(p_la.weight, 1.0), rtol=0.0, atol=0.0
            )
            partial_ema.train()
            torch.testing.assert_close(
                p_la.weight, torch.full_like(p_la.weight, 30.0), rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                p_lb.weight, torch.full_like(p_lb.weight, 20.0), rtol=0.0, atol=0.0
            )

            # Eval-mode assign=True load must never mutate source live weights or
            # increment source autograd version counters (pending backward must pass).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(414)
                src_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
                dst_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
            with torch.no_grad():
                src_ema.shadow_params[0].zero_()
                src_ema.shadow_params[1].fill_(2.0)
                src_ema.model.weight.zero_()
                src_ema.model.bias.fill_(10.0)
            pending_loss = src_ema(torch.ones(1, 2)).sum()
            dst_ema.eval()
            dst_ema.load_state_dict(src_ema.state_dict(), assign=True)
            # Source live bias must still be 10.0 and pending backward must succeed.
            torch.testing.assert_close(
                src_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )
            pending_loss.backward()
            self.assertIsNotNone(src_ema.model.bias.grad)
            # Destination eval outputs shadow 2.0 and train() restores live 10.0.
            torch.testing.assert_close(
                dst_ema.model.bias, torch.tensor([2.0]), rtol=0.0, atol=0.0
            )
            dst_ema.train()
            torch.testing.assert_close(
                dst_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )

            # Saving while in eval() mode must still serialize live weights (10.0) under
            # model.* so reloading into either the same or a fresh EMA restores 10.0.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(415)
                save_eval_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
                fresh_eval_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
                fresh_train_ema = ema_mod.EMA(torch.nn.Linear(2, 1), decay=0.9)
            with torch.no_grad():
                save_eval_ema.shadow_params[0].zero_()
                save_eval_ema.shadow_params[1].fill_(2.0)
                save_eval_ema.model.weight.zero_()
                save_eval_ema.model.bias.fill_(10.0)
            save_eval_ema.eval()
            eval_ckpt_sd = save_eval_ema.state_dict()
            torch.testing.assert_close(
                eval_ckpt_sd["model.bias"], torch.tensor([10.0]), rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                eval_ckpt_sd["shadow_params.1"], torch.tensor([2.0]), rtol=0.0, atol=0.0
            )
            # Same instance reload during eval -> train() restores live 10.0.
            save_eval_ema.load_state_dict(eval_ckpt_sd)
            save_eval_ema.train()
            torch.testing.assert_close(
                save_eval_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )
            # Fresh instance reload during eval -> eval uses 2.0, train() restores 10.0.
            fresh_eval_ema.eval()
            fresh_eval_ema.load_state_dict(eval_ckpt_sd)
            torch.testing.assert_close(
                fresh_eval_ema.model.bias, torch.tensor([2.0]), rtol=0.0, atol=0.0
            )
            fresh_eval_ema.train()
            torch.testing.assert_close(
                fresh_eval_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )
            # Fresh train-mode instance reload gets live 10.0 directly.
            fresh_train_ema.load_state_dict(eval_ckpt_sd)
            torch.testing.assert_close(
                fresh_train_ema.model.bias, torch.tensor([10.0]), rtol=0.0, atol=0.0
            )

            # Tied/shared parameters (Sequential(layer, layer)): eval state_dict must
            # serialize live 10.0 under BOTH aliases (model.0.weight and model.1.weight),
            # and partial alias load (model.1.weight=30) must update backup to 30.0.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(416)
                shared_layer = torch.nn.Linear(2, 2, bias=False)
                tied_ema = ema_mod.EMA(
                    torch.nn.Sequential(shared_layer, shared_layer), decay=0.9
                )
                fresh_tied_layer = torch.nn.Linear(2, 2, bias=False)
                fresh_tied_ema = ema_mod.EMA(
                    torch.nn.Sequential(fresh_tied_layer, fresh_tied_layer), decay=0.9
                )
            with torch.no_grad():
                tied_ema.shadow_params[0].fill_(2.0)
                shared_layer.weight.fill_(10.0)
            tied_ema.eval()
            with torch.inference_mode():
                tied_sd = tied_ema.state_dict()
            self.assertFalse(tied_sd["model.0.weight"].is_inference())
            torch.testing.assert_close(
                tied_sd["model.0.weight"],
                torch.full((2, 2), 10.0),
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                tied_sd["model.1.weight"],
                torch.full((2, 2), 10.0),
                rtol=0.0,
                atol=0.0,
            )
            # Load outside inference_mode with assign=True into fresh tied model.
            fresh_tied_ema.load_state_dict(tied_sd, assign=True)
            torch.testing.assert_close(
                fresh_tied_layer.weight, torch.full((2, 2), 10.0), rtol=0.0, atol=0.0
            )
            # Partial load via alias key model.1.weight=30 during eval restores 30.0.
            tied_ema.load_state_dict(
                {"model.1.weight": torch.full((2, 2), 30.0)}, strict=False
            )
            torch.testing.assert_close(
                shared_layer.weight, torch.full((2, 2), 2.0), rtol=0.0, atol=0.0
            )
            tied_ema.train()
            torch.testing.assert_close(
                shared_layer.weight, torch.full((2, 2), 30.0), rtol=0.0, atol=0.0
            )

            # Distinct layers sharing one Parameter (b.weight = a.weight): eval
            # load_state_dict(..., assign=True) must preserve parameter identity,
            # apply shadow to both layers (output 2*2=4), and keep one shared weight for SGD.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(419)

                def _make_distinct_tied():
                    la = torch.nn.Linear(1, 1, bias=False)
                    lb = torch.nn.Linear(1, 1, bias=False)
                    lb.weight = la.weight
                    em = ema_mod.EMA(torch.nn.Sequential(la, lb), decay=0.9)
                    with torch.no_grad():
                        la.weight.fill_(10.0)
                        em.shadow_params[0].fill_(2.0)
                    return em.eval(), la, lb

                src_dt, _, _ = _make_distinct_tied()
                dst_dt, dst_a, dst_b = _make_distinct_tied()
            # Also test with independent (deserialized) tensors for both alias keys.
            dt_sd = {k: v.clone() for k, v in src_dt.state_dict().items()}
            dst_dt.load_state_dict(dt_sd, assign=True)
            self.assertIs(dst_a.weight, dst_b.weight)
            torch.testing.assert_close(
                dst_dt(torch.ones(1, 1)), torch.tensor([[4.0]]), rtol=0.0, atol=1e-6
            )
            dst_dt.train()
            self.assertIs(dst_a.weight, dst_b.weight)
            torch.testing.assert_close(
                dst_a.weight, torch.tensor([[10.0]]), rtol=0.0, atol=0.0
            )
            dt_opt = torch.optim.SGD(dst_dt.model.parameters(), lr=0.1)
            dst_dt(torch.ones(1, 1)).sum().backward()
            dt_opt.step()
            # y = w^2 at w=10 -> dy/dw = 20 -> w_new = 10 - 0.1 * 20 = 8.0 on shared weight
            self.assertIs(dst_a.weight, dst_b.weight)
            torch.testing.assert_close(
                dst_a.weight, torch.tensor([[8.0]]), rtol=0.0, atol=1e-5
            )

            # Views sharing a data_ptr (base vs base.t()) and shared source tensors
            # loaded into untied layers with assign=True must stay independent.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(420)
                va = torch.nn.Linear(2, 2, bias=False)
                vb = torch.nn.Linear(2, 2, bias=False)
                view_ema = ema_mod.EMA(torch.nn.Sequential(va, vb), decay=0.9)
            base_mat = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            view_ema.eval()
            view_ema.load_state_dict(
                {
                    "num_updates": torch.tensor(0),
                    "model.0.weight": base_mat,
                    "model.1.weight": base_mat.t(),
                    "shadow_params.0": torch.full((2, 2), 2.0),
                    "shadow_params.1": torch.full((2, 2), 5.0),
                },
                assign=True,
            )
            torch.testing.assert_close(
                va.weight, torch.full((2, 2), 2.0), rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                vb.weight, torch.full((2, 2), 5.0), rtol=0.0, atol=0.0
            )
            view_ema.train()
            torch.testing.assert_close(va.weight, base_mat, rtol=0.0, atol=0.0)
            torch.testing.assert_close(vb.weight, base_mat.t(), rtol=0.0, atol=0.0)

            # half().eval().float() must convert backup_params dtype so eval state_dict
            # emits float32 live weights matching float32 shadows.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(417)
                cast_ema = ema_mod.EMA(torch.nn.Linear(2, 2, bias=False), decay=0.9)
            cast_ema = cast_ema.half().eval().float()
            cast_sd = cast_ema.state_dict()
            self.assertEqual(cast_sd["model.weight"].dtype, torch.float32)
            self.assertEqual(cast_sd["shadow_params.0"].dtype, torch.float32)

            # swap_tensors + eval assign=True must keep attached SGD optimizer synced.
            prev_swap = torch.__future__.get_swap_module_params_on_conversion()
            torch.__future__.set_swap_module_params_on_conversion(True)
            try:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(418)
                    swap_ema = ema_mod.EMA(torch.nn.Linear(1, 1, bias=False), decay=0.9)
                swap_opt = torch.optim.SGD(swap_ema.model.parameters(), lr=1.0)
                swap_ema.eval()
                swap_ema.load_state_dict(
                    {
                        "num_updates": torch.tensor(0),
                        "model.weight": torch.tensor([[10.0]]),
                        "shadow_params.0": torch.tensor([[2.0]]),
                    },
                    assign=True,
                )
                swap_ema.train()
                swap_ema(torch.ones(1, 1)).sum().backward()
                swap_opt.step()
                torch.testing.assert_close(
                    swap_ema.model.weight, torch.tensor([[9.0]]), rtol=0.0, atol=1e-6
                )
            finally:
                torch.__future__.set_swap_module_params_on_conversion(prev_swap)

            # meta -> to_empty(cpu/cuda) must preserve tied parameter alias groups so
            # ordinary strict load_state_dict(..., assign=False) keeps both tied weights
            # linked to the single EMA shadow and gradient.
            meta_devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for target_dev in meta_devices:
                with self.subTest(case="meta_to_empty_tied", device=target_dev):

                    def _make_tied_ema() -> Any:
                        la = torch.nn.Linear(1, 1, bias=False)
                        lb = torch.nn.Linear(1, 1, bias=False)
                        lb.weight = la.weight
                        return ema_mod.EMA(torch.nn.Sequential(la, lb))

                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(419)
                        src_meta = _make_tied_ema()
                    with torch.no_grad():
                        src_meta.model[0].weight.fill_(10.0)
                        src_meta.shadow_params[0].fill_(2.0)

                    with torch.device("meta"):
                        dst_meta = _make_tied_ema()
                    dst_meta.to_empty(device=target_dev)
                    self.assertIs(dst_meta.model[0].weight, dst_meta.model[1].weight)
                    dst_meta.load_state_dict(
                        src_meta.state_dict(), strict=True, assign=False
                    )
                    dst_meta.eval()
                    x_one = torch.ones(1, 1, device=target_dev)
                    torch.testing.assert_close(
                        dst_meta(x_one),
                        torch.tensor([[4.0]], device=target_dev),
                        rtol=0.0,
                        atol=1e-6,
                    )
                    dst_meta.train()
                    dst_meta(x_one).sum().backward()
                    torch.testing.assert_close(
                        dst_meta.model[0].weight.grad,
                        torch.tensor([[20.0]], device=target_dev),
                        rtol=0.0,
                        atol=1e-6,
                    )

            # Directly splitting aliases on ema.model (bypassing EMA._apply) must fail
            # loud instead of silently applying EMA to only one half of a tied pair.
            with torch.device("meta"):
                a_s = torch.nn.Linear(1, 1, bias=False)
                b_s = torch.nn.Linear(1, 1, bias=False)
                b_s.weight = a_s.weight
                split_ema = ema_mod.EMA(torch.nn.Sequential(a_s, b_s))
            split_ema.model.to_empty(device="cpu")
            with self.assertRaisesRegex(RuntimeError, "split"):
                split_ema.eval()

            # load_state_dict(..., assign=True) inside torch.inference_mode() must
            # materialize ordinary autograd-capable Parameters so subsequent training
            # backward() succeeds in both train and eval load modes.
            for eval_before_load in (False, True):
                with self.subTest(
                    case="assign_inside_inference_mode",
                    eval_before_load=eval_before_load,
                ):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(423)
                        inf_ema = ema_mod.EMA(
                            torch.nn.Linear(2, 1, bias=False), decay=0.9
                        )
                    if eval_before_load:
                        inf_ema.eval()
                    with torch.inference_mode():
                        inf_ema.load_state_dict(
                            {
                                "num_updates": torch.tensor(0),
                                "model.weight": torch.ones(1, 2),
                                "shadow_params.0": torch.full((1, 2), 2.0),
                            },
                            assign=True,
                        )
                    inf_ema.train()
                    self.assertFalse(inf_ema.model.weight.is_inference())
                    self.assertTrue(inf_ema.model.weight.requires_grad)
                    self.assertFalse(inf_ema.shadow_params[0].is_inference())
                    self.assertFalse(inf_ema.num_updates.is_inference())
                    inf_ema(torch.ones(1, 2)).sum().backward()
                    torch.testing.assert_close(
                        inf_ema.model.weight.grad,
                        torch.ones(1, 2),
                        rtol=0.0,
                        atol=1e-6,
                    )

                    # Untracked frozen params (frozen BEFORE EMA.__init__) and model
                    # buffers (BatchNorm running stats) must also be materialized as
                    # ordinary tensors so backward() and in-place stats updates succeed.
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(424)
                        l_train = torch.nn.Linear(2, 2, bias=False)
                        bn = torch.nn.BatchNorm1d(2)
                        l_frozen = torch.nn.Linear(2, 1, bias=False)
                        l_frozen.weight.requires_grad_(False)
                        bn_ema = ema_mod.EMA(
                            torch.nn.Sequential(l_train, bn, l_frozen), decay=0.9
                        )
                    if eval_before_load:
                        bn_ema.eval()
                    sd_bn = {
                        k: v.detach().clone() for k, v in bn_ema.state_dict().items()
                    }
                    with torch.inference_mode():
                        sd_bn_inf = {k: v.clone() for k, v in sd_bn.items()}
                        bn_ema.load_state_dict(sd_bn_inf, assign=True)
                    bn_ema.train()
                    self.assertFalse(bn_ema.model[2].weight.is_inference())
                    self.assertFalse(bn_ema.model[2].weight.requires_grad)
                    self.assertFalse(bn_ema.model[1].running_mean.is_inference())
                    bn_ema(torch.tensor([[1.0, 2.0], [3.0, 4.0]])).sum().backward()
                    self.assertIsNotNone(bn_ema.model[0].weight.grad)

                    # Untracked parameter frozen at EMA.__init__ and unfrozen BEFORE
                    # inference-mode assign=True load must keep requires_grad=True.
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(425)
                        unfrozen_layer = torch.nn.Linear(2, 1)
                        unfrozen_layer.bias.requires_grad_(False)
                        unfrozen_ema = ema_mod.EMA(unfrozen_layer, decay=0.9)
                    unfrozen_ema.model.bias.requires_grad_(True)
                    if eval_before_load:
                        unfrozen_ema.eval()
                    with torch.inference_mode():
                        sd_unfr = {
                            k: v.detach().clone()
                            for k, v in unfrozen_ema.state_dict().items()
                        }
                        unfrozen_ema.load_state_dict(sd_unfr, assign=True)
                    unfrozen_ema.train()
                    self.assertFalse(unfrozen_ema.model.bias.is_inference())
                    self.assertTrue(unfrozen_ema.model.bias.requires_grad)
                    unfrozen_ema(torch.ones(3, 2)).sum().backward()
                    torch.testing.assert_close(
                        unfrozen_ema.model.bias.grad,
                        torch.tensor([3.0]),
                        rtol=0.0,
                        atol=1e-6,
                    )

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
            empty_norm = gs_mod.get_grad_norm_([])
            self.assertEqual(empty_norm.shape, ())
            torch.testing.assert_close(
                empty_norm, torch.tensor(0.0), rtol=0.0, atol=0.0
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
                    architecture="cifar10", is_discrete=False, use_ema=False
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
                    architecture="cifar10", is_discrete=True, use_ema=False
                )
                self.assertIsInstance(disc, disc_mod.DiscreteUNetModel)
                del disc

            with self.assertRaises(ValueError):
                cfg_mod.instantiate_model(
                    architecture="unknown", is_discrete=False, use_ema=False
                )
            with self.assertRaises(ValueError):
                cfg_mod.instantiate_model(
                    architecture="cifar10", architechture="cifar10"
                )

    def test_image_save_and_load_model_round_trip_and_no_scaler(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            ls_mod = importlib.import_module("training.load_and_save")

            class _DummyScaler:
                def __init__(self, scale: float = 1024.0) -> None:
                    self.scale = scale

                def state_dict(self):
                    return {"scale": self.scale}

                def load_state_dict(self, state):
                    self.scale = state["scale"]

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(404)
                model = torch.nn.Linear(4, 2)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
                model(torch.ones(2, 4)).sum().backward()
                optimizer.step()
                sched.step()
                with tempfile.TemporaryDirectory() as tmpdir:
                    args = argparse.Namespace(
                        output_dir=tmpdir, resume="", start_epoch=0, eval_only=False
                    )
                    ls_mod.save_model(
                        args=args,
                        epoch=7,
                        model=model,
                        model_without_ddp=model,
                        optimizer=optimizer,
                        lr_schedule=sched,
                        loss_scaler=_DummyScaler(1024.0),
                    )
                    for filename in ("checkpoint-7.pth", "checkpoint.pth"):
                        with self.subTest(filename=filename):
                            path = os.path.join(tmpdir, filename)
                            self.assertTrue(os.path.isfile(path))
                            loaded = torch.load(
                                path, map_location="cpu", weights_only=True
                            )
                            self.assertEqual(loaded["epoch"], 7)
                            self.assertEqual(loaded["scaler"], {"scale": 1024.0})
                            self.assertIsInstance(loaded["args"], dict)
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

                    # Full resume via real load_model under weights_only=True.
                    restored = torch.nn.Linear(4, 2)
                    restored_opt = torch.optim.SGD(
                        restored.parameters(), lr=0.01, momentum=0.9
                    )
                    restored_sched = torch.optim.lr_scheduler.StepLR(
                        restored_opt, step_size=1
                    )
                    restored_scaler = _DummyScaler(1.0)
                    resume_args = argparse.Namespace(
                        resume=os.path.join(tmpdir, "checkpoint-7.pth"),
                        start_epoch=0,
                        eval_only=False,
                    )
                    ls_mod.load_model(
                        args=resume_args,
                        model_without_ddp=restored,
                        optimizer=restored_opt,
                        loss_scaler=restored_scaler,
                        lr_schedule=restored_sched,
                    )
                    self.assertEqual(resume_args.start_epoch, 8)
                    self.assertEqual(restored_scaler.scale, 1024.0)
                    torch.testing.assert_close(
                        restored.weight, model.weight, rtol=0.0, atol=0.0
                    )
                    torch.testing.assert_close(
                        restored_opt.state_dict(),
                        optimizer.state_dict(),
                        rtol=0.0,
                        atol=0.0,
                    )

                    # eval_only=True must load model weights without touching start_epoch or optimizer.
                    eval_model = torch.nn.Linear(4, 2)
                    eval_opt = torch.optim.SGD(eval_model.parameters(), lr=0.01)
                    eval_args = argparse.Namespace(
                        resume=os.path.join(tmpdir, "checkpoint-7.pth"),
                        start_epoch=0,
                        eval_only=True,
                    )
                    ls_mod.load_model(
                        args=eval_args,
                        model_without_ddp=eval_model,
                        optimizer=eval_opt,
                        loss_scaler=_DummyScaler(1.0),
                        lr_schedule=torch.optim.lr_scheduler.StepLR(eval_opt, 1),
                    )
                    self.assertEqual(eval_args.start_epoch, 0)
                    self.assertEqual(eval_opt.state_dict()["state"], {})
                    torch.testing.assert_close(
                        eval_model.weight, model.weight, rtol=0.0, atol=0.0
                    )

                    # Issue #92: save_model with loss_scaler=None must not call model.save_checkpoint.
                    no_scaler_dir = os.path.join(tmpdir, "no_scaler")
                    no_scaler_args = argparse.Namespace(output_dir=no_scaler_dir)
                    ls_mod.save_model(
                        args=no_scaler_args,
                        epoch=3,
                        model=model,
                        model_without_ddp=model,
                        optimizer=optimizer,
                        lr_schedule=sched,
                        loss_scaler=None,
                    )
                    no_scaler_ckpt = torch.load(
                        os.path.join(no_scaler_dir, "checkpoint-3.pth"),
                        map_location="cpu",
                        weights_only=True,
                    )
                    self.assertEqual(no_scaler_ckpt["epoch"], 3)
                    self.assertNotIn("scaler", no_scaler_ckpt)

                    # Weights-only checkpoint (no optimizer/scheduler/scaler) must NOT
                    # advance start_epoch, keeping fresh training enabled.
                    weights_only_dir = os.path.join(tmpdir, "weights_only")
                    ls_mod.save_model(
                        args=argparse.Namespace(output_dir=weights_only_dir),
                        epoch=7,
                        model=model,
                        model_without_ddp=model,
                        optimizer=None,
                        lr_schedule=None,
                        loss_scaler=None,
                    )
                    wo_target = torch.nn.Linear(4, 2)
                    wo_opt = torch.optim.SGD(wo_target.parameters(), lr=0.01)
                    wo_sched = torch.optim.lr_scheduler.StepLR(wo_opt, step_size=1)
                    wo_args = argparse.Namespace(
                        resume=os.path.join(weights_only_dir, "checkpoint-7.pth"),
                        start_epoch=0,
                        eval_only=False,
                    )
                    ls_mod.load_model(
                        args=wo_args,
                        model_without_ddp=wo_target,
                        optimizer=wo_opt,
                        loss_scaler=_DummyScaler(1.0),
                        lr_schedule=wo_sched,
                    )
                    self.assertEqual(wo_args.start_epoch, 0)
                    torch.testing.assert_close(
                        wo_target.weight, model.weight, rtol=0.0, atol=0.0
                    )

                    # Scheduler-only / scaler-only checkpoint without optimizer must NOT
                    # advance start_epoch either.
                    sched_only_dir = os.path.join(tmpdir, "sched_only")
                    ls_mod.save_model(
                        args=argparse.Namespace(output_dir=sched_only_dir),
                        epoch=5,
                        model=model,
                        model_without_ddp=model,
                        optimizer=None,
                        lr_schedule=sched,
                        loss_scaler=_DummyScaler(2.0),
                    )
                    so_args = argparse.Namespace(
                        resume=os.path.join(sched_only_dir, "checkpoint-5.pth"),
                        start_epoch=0,
                        eval_only=False,
                    )
                    so_scaler = _DummyScaler(1.0)
                    ls_mod.load_model(
                        args=so_args,
                        model_without_ddp=wo_target,
                        optimizer=wo_opt,
                        loss_scaler=so_scaler,
                        lr_schedule=wo_sched,
                    )
                    self.assertEqual(so_args.start_epoch, 0)
                    self.assertEqual(wo_sched.last_epoch, 0)
                    self.assertEqual(so_scaler.scale, 1.0)

                    # Disabled CPU scaler's empty {} state_dict must not crash when
                    # loaded into an enabled GradScaler.
                    class _StrictScaler:
                        def __init__(self) -> None:
                            self.loaded = False

                        def state_dict(self):
                            return {}

                        def load_state_dict(self, state):
                            if not state:
                                raise AssertionError(
                                    "Empty scaler state must be skipped"
                                )
                            self.loaded = True

                    empty_scaler_dir = os.path.join(tmpdir, "empty_scaler")
                    ls_mod.save_model(
                        args=argparse.Namespace(output_dir=empty_scaler_dir),
                        epoch=1,
                        model=model,
                        model_without_ddp=model,
                        optimizer=optimizer,
                        lr_schedule=sched,
                        loss_scaler=_StrictScaler(),
                    )
                    strict_scaler = _StrictScaler()
                    ls_mod.load_model(
                        args=argparse.Namespace(
                            resume=os.path.join(empty_scaler_dir, "checkpoint-1.pth"),
                            start_epoch=0,
                            eval_only=False,
                        ),
                        model_without_ddp=torch.nn.Linear(4, 2),
                        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                        loss_scaler=strict_scaler,
                        lr_schedule=torch.optim.lr_scheduler.StepLR(optimizer, 1),
                    )
                    self.assertFalse(strict_scaler.loaded)

                    # Legacy checkpoint containing argparse.Namespace still loads safely.
                    legacy_path = os.path.join(tmpdir, "legacy.pth")
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "epoch": 2,
                            "args": argparse.Namespace(dataset="cifar10"),
                        },
                        legacy_path,
                    )
                    legacy_target = torch.nn.Linear(4, 2)
                    ls_mod.load_model(
                        args=argparse.Namespace(
                            resume=legacy_path, start_epoch=0, eval_only=True
                        ),
                        model_without_ddp=legacy_target,
                    )
                    torch.testing.assert_close(
                        legacy_target.weight, model.weight, rtol=0.0, atol=0.0
                    )

    def test_image_arg_parser_validation(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            parser_mod = importlib.import_module("train_arg_parser")
            parser = parser_mod.get_args_parser()
            parsed = parser.parse_args(
                ["--dataset", "cifar10", "--ode_method", "euler"]
            )
            self.assertEqual(parsed.dataset, "cifar10")
            self.assertEqual(parsed.ode_method, "euler")
            self.assertEqual(parsed.optimizer_betas, [0.9, 0.95])
            with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--help"])
            self.assertEqual(ctx.exception.code, 0)
            for bad_args in (
                ["--dataset", "cifar10_discrete"],
                ["--ode_method", "edm_heun"],
                ["--optimizer_betas", "0.9"],
            ):
                with self.subTest(bad_args=bad_args), redirect_stderr(
                    io.StringIO()
                ), self.assertRaises(SystemExit):
                    parser.parse_args(bad_args)

    def test_submitit_relative_shared_dir_and_checkpoint_requeue(self) -> None:
        import types

        submitit_stub = types.ModuleType("submitit")
        helpers_stub = types.ModuleType("submitit.helpers")

        class _DelayedSubmission:
            def __init__(self, trainer: Any) -> None:
                self.trainer = trainer

        helpers_stub.DelayedSubmission = _DelayedSubmission  # type: ignore[attr-defined]
        submitit_stub.helpers = helpers_stub  # type: ignore[attr-defined]
        train_stub = types.ModuleType("train")

        prev_submitit = sys.modules.get("submitit")
        prev_helpers = sys.modules.get("submitit.helpers")
        prev_train = sys.modules.get("train")
        sys.modules["submitit"] = submitit_stub
        sys.modules["submitit.helpers"] = helpers_stub
        sys.modules["train"] = train_stub
        old_cwd = os.getcwd()
        try:
            with _scoped_sys_path(_IMAGE_DIR), tempfile.TemporaryDirectory() as tmpdir:
                os.chdir(tmpdir)
                rel_dir = os.path.join(".", "checkpoints")
                os.makedirs(rel_dir, exist_ok=True)
                sub_mod = importlib.import_module("submitit_train")

                with patch.dict(os.environ, {"USER": ""}):
                    init_path = sub_mod.get_init_file(rel_dir)
                    self.assertTrue(init_path.is_absolute())
                    self.assertTrue(init_path.as_uri().startswith("file://"))

                    out_dir = os.path.join(tmpdir, "run_out")
                    os.makedirs(out_dir, exist_ok=True)
                    ckpt_file = os.path.join(out_dir, "checkpoint.pth")
                    with open(ckpt_file, "wb") as f:
                        f.write(b"stub")

                    args = argparse.Namespace(
                        shared_dir=rel_dir,
                        output_dir=out_dir,
                        eval_only=False,
                        resume="",
                        dist_url="",
                    )
                    trainer = sub_mod.Trainer(args)
                    delayed = trainer.checkpoint()
                    self.assertTrue(delayed.trainer.args.dist_url.startswith("file://"))
                    self.assertEqual(delayed.trainer.args.resume, ckpt_file)
        finally:
            os.chdir(old_cwd)
            for key, prev in (
                ("submitit", prev_submitit),
                ("submitit.helpers", prev_helpers),
                ("train", prev_train),
            ):
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev

    def test_distributed_cleanup_preserves_caller_owned_process_group(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR):
            dist_mod = importlib.import_module("training.distributed_mode")
            args = argparse.Namespace(
                device="cpu", world_size=1, dist_url="env://", distributed=False
            )
            with patch.dict(os.environ, {}, clear=False), patch.object(
                dist_mod.dist, "is_initialized", return_value=True
            ), patch.object(dist_mod.dist, "get_rank", return_value=1), patch.object(
                dist_mod.dist, "get_world_size", return_value=2
            ), patch.object(
                dist_mod.dist, "destroy_process_group"
            ) as mock_destroy:
                os.environ.pop("RANK", None)
                os.environ.pop("WORLD_SIZE", None)
                os.environ.pop("SLURM_PROCID", None)
                created = dist_mod.init_distributed_mode(args)
                self.assertFalse(created)
                self.assertTrue(args.distributed)
                self.assertEqual(args.rank, 1)
                self.assertEqual(args.world_size, 2)
                if created:
                    dist_mod.cleanup_distributed_mode()
                mock_destroy.assert_not_called()

            # Explicit --device cuda:0 with LOCAL_RANK=3 on a caller-owned group must
            # respect explicit device index 0 (runs on both CPU-only and CUDA CI hosts).
            cuda_args = argparse.Namespace(
                device="cuda:0", world_size=1, dist_url="env://", distributed=False
            )
            with patch.dict(os.environ, {"LOCAL_RANK": "3"}, clear=False), patch.object(
                dist_mod.dist, "is_initialized", return_value=True
            ), patch.object(dist_mod.dist, "get_rank", return_value=0), patch.object(
                dist_mod.dist, "get_world_size", return_value=2
            ), patch.object(
                torch.cuda, "is_available", return_value=True
            ), patch.object(
                torch.cuda, "current_device", return_value=0
            ), patch.object(
                torch.cuda, "device_count", return_value=4
            ), patch.object(
                torch.cuda, "set_device"
            ) as mock_set_dev0:
                os.environ.pop("RANK", None)
                os.environ.pop("WORLD_SIZE", None)
                os.environ.pop("SLURM_PROCID", None)
                created_cuda = dist_mod.init_distributed_mode(cuda_args)
                self.assertFalse(created_cuda)
                self.assertTrue(cuda_args.distributed)
                self.assertEqual(cuda_args.gpu, 0)
                mock_set_dev0.assert_called_once_with(0)

            # Without explicit device index on a 2-GPU host, valid LOCAL_RANK=1
            # must be respected so ranks do not all collide on cuda:0.
            cuda_args2 = argparse.Namespace(
                device="cuda", world_size=1, dist_url="env://", distributed=False
            )
            with patch.dict(
                os.environ, {"RANK": "1", "LOCAL_RANK": "1"}, clear=False
            ), patch.object(
                dist_mod.dist, "is_initialized", return_value=True
            ), patch.object(
                dist_mod.dist, "get_rank", return_value=1
            ), patch.object(
                dist_mod.dist, "get_world_size", return_value=2
            ), patch.object(
                torch.cuda, "is_available", return_value=True
            ), patch.object(
                torch.cuda, "current_device", return_value=0
            ), patch.object(
                torch.cuda, "device_count", return_value=2
            ), patch.object(
                torch.cuda, "set_device"
            ) as mock_set_dev1:
                created_cuda2 = dist_mod.init_distributed_mode(cuda_args2)
                self.assertFalse(created_cuda2)
                self.assertTrue(cuda_args2.distributed)
                self.assertEqual(cuda_args2.gpu, 1)
                mock_set_dev1.assert_called_once_with(1)

            # eval_model must unwrap DistributedDataParallel before CFGScaledModel
            # so uneven per-rank sample counts do not hang DDP (stub optional image
            # extras cleanly so this runs on minimal CPU CI without PIL/torchvision/torchmetrics).
            import types

            def _mk_stub(mod_name: str) -> types.ModuleType:
                m = types.ModuleType(mod_name)
                m.__spec__ = importlib.util.spec_from_loader(mod_name, None)
                return m

            pil_stub = _mk_stub("PIL")
            pil_img_stub = _mk_stub("PIL.Image")
            pil_stub.Image = pil_img_stub  # type: ignore[attr-defined]
            tv_stub = _mk_stub("torchvision")
            tv_utils = _mk_stub("torchvision.utils")
            tv_utils.save_image = lambda *a, **kw: None  # type: ignore[attr-defined]
            tv_datasets = _mk_stub("torchvision.datasets")
            tv_transforms = _mk_stub("torchvision.transforms")
            tv_stub.utils = tv_utils  # type: ignore[attr-defined]
            tv_stub.datasets = tv_datasets  # type: ignore[attr-defined]
            tv_stub.transforms = tv_transforms  # type: ignore[attr-defined]
            tl_stub = _mk_stub("training.train_loop")
            tl_stub.MASK_TOKEN = 256  # type: ignore[attr-defined]
            tl_stub.VOCAB_SIZE = 257  # type: ignore[attr-defined]
            tl_stub.train_one_epoch = lambda *a, **kw: {}  # type: ignore[attr-defined]
            dt_stub = _mk_stub("training.data_transform")
            dt_stub.get_train_transform = lambda *a, **kw: None  # type: ignore[attr-defined]

            _missing = object()
            stubs = {
                "PIL": pil_stub,
                "PIL.Image": pil_img_stub,
                "torchvision": tv_stub,
                "torchvision.utils": tv_utils,
                "torchvision.datasets": tv_datasets,
                "torchvision.transforms": tv_transforms,
                "training.train_loop": tl_stub,
                "training.data_transform": dt_stub,
            }
            saved_mods = {k: sys.modules.get(k, _missing) for k in stubs}
            saved_eval = sys.modules.get("training.eval_loop", _missing)
            saved_train = sys.modules.get("train", _missing)
            sys.modules.update(stubs)
            sys.modules.pop("training.eval_loop", None)
            sys.modules.pop("train", None)
            try:
                eval_mod = importlib.import_module("training.eval_loop")
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(421)
                    inner = torch.nn.Linear(2, 2)

                class _FakeDDP(torch.nn.parallel.DistributedDataParallel):
                    def __init__(self, mod: torch.nn.Module) -> None:
                        torch.nn.Module.__init__(self)
                        self.module = mod

                wrapped = _FakeDDP(inner)
                seen_models: List[Any] = []

                class _ProbeCFG(torch.nn.Module):
                    def __init__(self, model: torch.nn.Module) -> None:
                        super().__init__()
                        seen_models.append(model)

                with patch.object(eval_mod, "CFGScaledModel", _ProbeCFG):
                    res = eval_mod.eval_model(
                        model=wrapped,
                        data_loader=[],
                        device=torch.device("cpu"),
                        epoch=0,
                        fid_samples=0,
                        args=argparse.Namespace(
                            compute_fid=False,
                            save_fid_samples=False,
                            output_dir="",
                            discrete_flow_matching=False,
                            sampling_dtype="float32",
                            ode_method="euler",
                            ode_options={"step_size": 1.0},
                            edm_schedule=False,
                            cfg_scale=0.0,
                            sym=0.0,
                            sym_func=False,
                            test_run=True,
                        ),
                    )
                self.assertEqual(res, {})
                self.assertEqual(len(seen_models), 1)
                self.assertIs(seen_models[0], inner)

                # Calling the real examples/image/train.py:main() with a caller-created
                # process group must leave the process group initialized on return,
                # while a process group created by main() itself must be destroyed on
                # both normal return and raised exceptions.
                train_img_mod = importlib.import_module("train")
                self.assertFalse(torch.distributed.is_initialized())
                with tempfile.TemporaryDirectory() as pg_dir:
                    torch.distributed.init_process_group(
                        "gloo",
                        init_method=f"file://{os.path.join(pg_dir, 'store')}",
                        rank=0,
                        world_size=1,
                    )
                    try:
                        caller_args = argparse.Namespace(
                            device="cpu",
                            world_size=1,
                            dist_url="env://",
                            distributed=False,
                        )
                        with patch.object(
                            train_img_mod, "_run", lambda a: None
                        ), patch.object(train_img_mod.logging, "basicConfig"):
                            train_img_mod.main(caller_args)
                        self.assertTrue(torch.distributed.is_initialized())
                    finally:
                        if torch.distributed.is_initialized():
                            torch.distributed.destroy_process_group()

                for should_raise in (False, True):
                    with tempfile.TemporaryDirectory() as pg_dir2:
                        seen_init: List[bool] = []

                        def _owned_run(_a: Any, _raise: bool = should_raise) -> None:
                            seen_init.append(torch.distributed.is_initialized())
                            if _raise:
                                raise RuntimeError("boom")

                        owned_args = argparse.Namespace(
                            device="cpu",
                            world_size=1,
                            dist_url=f"file://{os.path.join(pg_dir2, 'store')}",
                            distributed=False,
                        )
                        try:
                            with patch.dict(
                                os.environ,
                                {"RANK": "0", "WORLD_SIZE": "1"},
                                clear=False,
                            ), patch.object(
                                train_img_mod, "_run", side_effect=_owned_run
                            ), patch.object(
                                train_img_mod.logging, "basicConfig"
                            ):
                                if should_raise:
                                    with self.assertRaisesRegex(RuntimeError, "boom"):
                                        train_img_mod.main(owned_args)
                                else:
                                    train_img_mod.main(owned_args)
                            self.assertEqual(seen_init, [True])
                            self.assertFalse(torch.distributed.is_initialized())
                        finally:
                            if torch.distributed.is_initialized():
                                torch.distributed.destroy_process_group()

                # If dist.barrier() raises inside init_distributed_mode(), the newly
                # created process group must be destroyed before the error propagates.
                with tempfile.TemporaryDirectory() as pg_dir3:
                    barrier_args = argparse.Namespace(
                        device="cpu",
                        world_size=1,
                        dist_url=f"file://{os.path.join(pg_dir3, 'store')}",
                        distributed=False,
                    )
                    try:
                        with patch.dict(
                            os.environ,
                            {"RANK": "0", "WORLD_SIZE": "1"},
                            clear=False,
                        ), patch.object(
                            dist_mod.dist,
                            "barrier",
                            side_effect=RuntimeError("barrier_boom"),
                        ):
                            with self.assertRaisesRegex(RuntimeError, "barrier_boom"):
                                dist_mod.init_distributed_mode(barrier_args)
                        self.assertFalse(torch.distributed.is_initialized())
                    finally:
                        if torch.distributed.is_initialized():
                            torch.distributed.destroy_process_group()
            finally:
                for key, prev_mod in (
                    ("train", saved_train),
                    ("training.eval_loop", saved_eval),
                ):
                    if prev_mod is _missing:
                        sys.modules.pop(key, None)
                    else:
                        sys.modules[key] = prev_mod  # type: ignore[assignment]
                for k, prev_v in saved_mods.items():
                    if prev_v is _missing:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = prev_v  # type: ignore[assignment]

    @unittest.skipUnless(
        _HAS_IMAGE_EXTRAS, "Requires optional torchvision, torchmetrics, and PIL"
    )
    def test_image_train_and_eval_loops_end_to_end(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        with _scoped_sys_path(_IMAGE_DIR):
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")
            ema_mod = importlib.import_module("models.ema")
            gs_mod = importlib.import_module("training.grad_scaler")
            train_loop = importlib.import_module("training.train_loop")
            eval_loop = importlib.import_module("training.eval_loop")
            parser_mod = importlib.import_module("train_arg_parser")

            for device in devices:
                with self.subTest(device=device.type):
                    fork_devices = (
                        [torch.cuda.current_device()] if device.type == "cuda" else []
                    )
                    with torch.random.fork_rng(devices=fork_devices):
                        torch.default_generator.manual_seed(407)
                        if device.type == "cuda":
                            torch.cuda.manual_seed(407)

                        images = torch.rand(4, 3, 16, 16)
                        labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
                        loader = torch.utils.data.DataLoader(
                            torch.utils.data.TensorDataset(images, labels),
                            batch_size=2,
                        )

                        # Continuous train + EDM eval + rtol-only ode_options check.
                        base_unet = unet_mod.UNetModel(
                            in_channels=3,
                            model_channels=32,
                            out_channels=3,
                            num_res_blocks=1,
                            attention_resolutions=(2,),
                            channel_mult=(1, 2),
                            num_classes=4,
                            num_heads=2,
                        ).to(device)
                        model = ema_mod.EMA(base_unet, decay=0.9).to(device)
                        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                        sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0)
                        scaler = gs_mod.NativeScalerWithGradNormCount(
                            device=device.type
                        )

                        with tempfile.TemporaryDirectory() as tmpdir:
                            args = parser_mod.get_args_parser().parse_args(
                                [
                                    "--dataset",
                                    "cifar10",
                                    "--output_dir",
                                    tmpdir,
                                    "--device",
                                    device.type,
                                    "--use_ema",
                                    "--edm_schedule",
                                    "--ode_method",
                                    "euler",
                                    "--ode_options",
                                    '{"nfe": 3, "rtol": 1e-3}',
                                    "--cfg_scale",
                                    "0.5",
                                    "--test_run",
                                ]
                            )
                            train_stats = train_loop.train_one_epoch(
                                model=model,
                                data_loader=loader,
                                optimizer=opt,
                                lr_schedule=sched,
                                device=device,
                                epoch=0,
                                loss_scaler=scaler,
                                args=args,
                            )
                            self.assertTrue(
                                torch.isfinite(torch.tensor(train_stats["loss"]))
                            )
                            self.assertEqual(model.num_updates.item(), 1)

                            # Verify compute_fid=False skips FID and passes rtol=1e-3 cleanly.
                            seen_rtols: List[Any] = []
                            orig_sample = eval_loop.ODESolver.sample

                            def _spy_sample(self_solver, *s_args, **s_kwargs):
                                seen_rtols.append(s_kwargs.get("rtol"))
                                return orig_sample(self_solver, *s_args, **s_kwargs)

                            with patch.object(
                                eval_loop.ODESolver, "sample", _spy_sample
                            ):
                                eval_stats = eval_loop.eval_model(
                                    model=model,
                                    data_loader=loader,
                                    device=device,
                                    epoch=0,
                                    fid_samples=2,
                                    args=args,
                                )
                            self.assertEqual(eval_stats, {})
                            self.assertEqual(seen_rtols, [1e-3])
                            self.assertTrue(
                                os.path.isfile(
                                    os.path.join(tmpdir, "snapshots", "0_0.png")
                                )
                            )
                        del model, base_unet, opt

                        # Discrete flow matching train + eval smoke test.
                        dunet = disc_mod.DiscreteUNetModel(
                            vocab_size=257,
                            in_channels=3,
                            model_channels=96,
                            out_channels=3,
                            num_res_blocks=1,
                            attention_resolutions=(2,),
                            channel_mult=(1, 2),
                            num_heads=2,
                        ).to(device)
                        dopt = torch.optim.AdamW(dunet.parameters(), lr=1e-3)
                        dsched = torch.optim.lr_scheduler.ConstantLR(dopt, factor=1.0)
                        dscaler = gs_mod.NativeScalerWithGradNormCount(
                            device=device.type
                        )
                        with tempfile.TemporaryDirectory() as tmpdir:
                            dargs = parser_mod.get_args_parser().parse_args(
                                [
                                    "--dataset",
                                    "cifar10",
                                    "--output_dir",
                                    tmpdir,
                                    "--device",
                                    device.type,
                                    "--discrete_flow_matching",
                                    "--discrete_fm_steps",
                                    "2",
                                    "--cfg_scale",
                                    "0.0",
                                    "--sym_func",
                                    "--test_run",
                                ]
                            )
                            dstats = train_loop.train_one_epoch(
                                model=dunet,
                                data_loader=loader,
                                optimizer=dopt,
                                lr_schedule=dsched,
                                device=device,
                                epoch=0,
                                loss_scaler=dscaler,
                                args=dargs,
                            )
                            self.assertTrue(
                                torch.isfinite(torch.tensor(dstats["loss"]))
                            )
                            deval = eval_loop.eval_model(
                                model=dunet,
                                data_loader=loader,
                                device=device,
                                epoch=0,
                                fid_samples=2,
                                args=dargs,
                            )
                            self.assertEqual(deval, {})
                            self.assertTrue(
                                os.path.isfile(
                                    os.path.join(tmpdir, "snapshots", "0_0.png")
                                )
                            )
                        del dunet, dopt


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
