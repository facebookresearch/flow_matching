# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import gc
import importlib
import importlib.util
import pathlib
import sys
import unittest
import weakref
from contextlib import contextmanager
from typing import Iterator, List

import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_TIMESTEP_EMBEDDER_PATH = (
    _REPO_ROOT / "examples" / "text" / "model" / "timestep_embedder.py"
)
_HAS_EINOPS = importlib.util.find_spec("einops") is not None
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None


def _load_timestep_embedder_module():
    """Load timestep_embedder.py directly without pulling optional einops via model/__init__.py."""
    spec = importlib.util.spec_from_file_location(
        "_test_r3_timestep_embedder", _TIMESTEP_EMBEDDER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def _scoped_dir(directory: str, top_names: tuple) -> Iterator[None]:
    added = directory not in sys.path
    if added:
        sys.path.insert(0, directory)
    prefixes = tuple(f"{name}." for name in top_names)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
    try:
        for k in list(saved):
            sys.modules.pop(k, None)
        yield
    finally:
        for k in [
            k for k in list(sys.modules) if k in top_names or k.startswith(prefixes)
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if added and directory in sys.path:
            sys.path.remove(directory)


class TestExamplesR3Models(unittest.TestCase):
    def test_no_hook_reference_cycles_freed_immediately_on_del(self) -> None:
        was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            with _scoped_dir(_IMAGE_DIR, ("models",)), torch.random.fork_rng(
                devices=[]
            ):
                torch.default_generator.manual_seed(5)
                unet_mod = importlib.import_module("models.unet")
                ema_mod = importlib.import_module("models.ema")

                kw = dict(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    time_factor=1000.0,
                )
                u = unet_mod.UNetModel(**kw)
                u_ref = weakref.ref(u)
                del u
                self.assertIsNone(
                    u_ref(), "UNetModel kept alive by hook reference cycle"
                )

                e = ema_mod.EMA(unet_mod.UNetModel(**kw))
                e_ref = weakref.ref(e)
                m_ref = weakref.ref(e.model)
                del e
                self.assertIsNone(
                    e_ref(), "EMA(UNetModel) kept alive by hook reference cycle"
                )
                self.assertIsNone(
                    m_ref(), "EMA inner UNetModel kept alive by hook cycle"
                )

                # ignore_time=True and DiscreteUNetModel must also free without cyclic GC.
                u_ign = unet_mod.UNetModel(**{**kw, "ignore_time": True})
                u_ign_ref = weakref.ref(u_ign)
                del u_ign
                self.assertIsNone(
                    u_ign_ref(),
                    "UNetModel(ignore_time=True) kept alive by closure cycle",
                )
                disc_mod = importlib.import_module("models.discrete_unet")
                du = disc_mod.DiscreteUNetModel(
                    vocab_size=8,
                    in_channels=3,
                    model_channels=96,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                )
                du_ref = weakref.ref(du)
                du_unet_ref = weakref.ref(du.unet)
                del du
                self.assertIsNone(du_ref(), "DiscreteUNetModel kept alive by cycle")
                self.assertIsNone(
                    du_unet_ref(), "DiscreteUNetModel.unet kept alive by closure cycle"
                )

            with _scoped_dir(_TEXT_DIR, ("model",)), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(6)
                te_mod = _load_timestep_embedder_module()
                te = te_mod.TimestepEmbedder(
                    hidden_size=16, frequency_embedding_size=32
                )
                te_ref = weakref.ref(te)
                del te
                self.assertIsNone(
                    te_ref(), "TimestepEmbedder kept alive by hook reference cycle"
                )

                if _HAS_EINOPS and _HAS_OMEGACONF:
                    OmegaConf = importlib.import_module("omegaconf").OmegaConf
                    tf_mod = importlib.import_module("model.transformer")
                    cfg = OmegaConf.create(
                        {
                            "hidden_size": 32,
                            "cond_dim": 16,
                            "n_heads": 4,
                            "n_blocks": 1,
                            "dropout": 0.0,
                            "time_factor": 1000.0,
                        }
                    )
                    tf = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                    tf_ref = weakref.ref(tf)
                    del tf
                    self.assertIsNone(
                        tf_ref(), "Transformer kept alive by hook reference cycle"
                    )
        finally:
            if was_enabled:
                gc.enable()
            gc.collect()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_no_cuda_memory_leak_across_unet_recreation_without_gc(self) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        was_enabled = gc.isenabled()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_alloc = torch.cuda.memory_allocated()
        gc.disable()
        try:
            with (
                _scoped_dir(_IMAGE_DIR, ("models",)),
                torch.random.fork_rng(devices=cuda_devs),
            ):
                torch.default_generator.manual_seed(11)
                torch.cuda.manual_seed_all(11)
                unet_mod = importlib.import_module("models.unet")
                for _ in range(4):
                    m = unet_mod.UNetModel(
                        in_channels=3,
                        model_channels=64,
                        out_channels=3,
                        num_res_blocks=1,
                        attention_resolutions=(),
                        channel_mult=(1, 2),
                    ).cuda()
                    ref = weakref.ref(m)
                    del m
                    self.assertIsNone(ref())
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)
        finally:
            if was_enabled:
                gc.enable()
            gc.collect()

    def test_composite_ema_preflight_atomic_and_complex_time_factor(self) -> None:
        with _scoped_dir(_IMAGE_DIR, ("models",)), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            unet_mod = importlib.import_module("models.unet")
            ema_mod = importlib.import_module("models.ema")

            kw = dict(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                time_factor=1000.0,
            )
            l_src = nn.Linear(4, 4, bias=False)
            l_dst = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                l_src.weight.fill_(99.0)
                l_dst.weight.fill_(10.0)
            ema_src = ema_mod.EMA(nn.Sequential(l_src, unet_mod.UNetModel(**kw)))
            ema_dst = ema_mod.EMA(nn.Sequential(l_dst, unet_mod.UNetModel(**kw)))
            with torch.no_grad():
                ema_dst.shadow_params[0].fill_(2.0)
            ema_dst.eval()

            bad_sd = {f"0.{k}": v.clone() for k, v in ema_src.state_dict().items()}
            bad_sd["0.model.1._time_factor"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                nn.Sequential(ema_dst).load_state_dict(bad_sd, strict=True)
            self.assertFalse(hasattr(ema_dst, "_pending_load_info"))
            self.assertEqual(float(l_dst.weight[0, 0].item()), 2.0)
            self.assertEqual(float(ema_dst.backup_params[0][0, 0].item()), 10.0)

            # Aliased submodule (self.a = self.b = UNetModel) must preflight BOTH paths!
            class _AliasedWrapper(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.a = unet_mod.UNetModel(**kw)
                    self.b = self.a

            ema_alias = ema_mod.EMA(_AliasedWrapper())
            with torch.no_grad():
                for p in ema_alias.model.parameters():
                    p.fill_(10.0)
                for sp in ema_alias.shadow_params:
                    sp.fill_(2.0)
            ema_alias.eval()
            alias_sd = {f"0.{k}": v.clone() for k, v in ema_alias.state_dict().items()}
            for k in alias_sd:
                if k.startswith("0.model.a.") and not k.endswith("_time_factor"):
                    alias_sd[k] = torch.full_like(alias_sd[k], 99.0)
            alias_sd["0.model.b._time_factor"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                nn.Sequential(ema_alias).load_state_dict(alias_sd, strict=True)
            self.assertFalse(hasattr(ema_alias, "_pending_load_info"))
            self.assertEqual(
                float(ema_alias.model.a.input_blocks[0][0].weight.detach().view(-1)[0]),
                2.0,
            )

            # Complex _time_factor raises RuntimeError (not TypeError) on UNetModel.
            u = unet_mod.UNetModel(**kw)
            bad_cplx = u.state_dict()
            bad_cplx["_time_factor"] = torch.tensor(1000.0 + 0j)
            with self.assertRaisesRegex(RuntimeError, "numeric scalar"):
                u.load_state_dict(bad_cplx)

            # User migration pre-hook renaming legacy_scale -> _time_factor on
            # nn.Sequential(UNetModel) must reject mismatched value before copying weights.
            u_mig = unet_mod.UNetModel(**kw)
            with torch.no_grad():
                for p in u_mig.parameters():
                    p.fill_(5.0)

            def _migrate_child_key(_mod, sd, prefix, *_):
                if prefix + "legacy_scale" in sd:
                    sd[prefix + "_time_factor"] = sd.pop(prefix + "legacy_scale")

            u_mig.register_load_state_dict_pre_hook(_migrate_child_key)
            seq_mig = nn.Sequential(u_mig)
            mig_bad = {
                k: (
                    torch.full_like(v, 77.0)
                    if not k.endswith("_time_factor")
                    else v.clone()
                )
                for k, v in seq_mig.state_dict().items()
            }
            mig_bad.pop("0._time_factor")
            mig_bad["0.legacy_scale"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                seq_mig.load_state_dict(mig_bad, strict=True)
            self.assertEqual(
                float(u_mig.input_blocks[0][0].weight.detach().view(-1)[0]), 5.0
            )

            # EMA(nn.Sequential(Linear, UNetModel)) with container migration pre-hook:
            # matching migrated key succeeds; mismatching migrated key rolls back EMA & Linear cleanly.
            def _migrate_container_key(_mod, sd, prefix, *_):
                src = prefix + "1.legacy_scale"
                if src in sd:
                    sd[prefix + "1._time_factor"] = sd.pop(src)

            lin_m = nn.Linear(4, 4, bias=False)
            unet_m = unet_mod.UNetModel(**kw)
            with torch.no_grad():
                lin_m.weight.fill_(10.0)
                for p in unet_m.parameters():
                    p.fill_(10.0)
            seq_inner = nn.Sequential(lin_m, unet_m)
            seq_inner.register_load_state_dict_pre_hook(_migrate_container_key)
            ema_mig = ema_mod.EMA(seq_inner)
            with torch.no_grad():
                ema_mig.num_updates.fill_(3)
                for sp in ema_mig.shadow_params:
                    sp.fill_(2.0)
            ema_mig.eval()

            # (a) Mismatched migrated key raises ValueError AND leaves EMA/Linear untouched.
            sd_ema_bad = {
                k: (
                    torch.full_like(v, 88.0)
                    if (k != "num_updates" and not k.endswith("_time_factor"))
                    else v.clone()
                )
                for k, v in ema_mig.state_dict().items()
            }
            sd_ema_bad["num_updates"] = torch.tensor(
                99, dtype=ema_mig.num_updates.dtype
            )
            sd_ema_bad.pop("model.1._time_factor")
            sd_ema_bad["model.1.legacy_scale"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                ema_mig.load_state_dict(sd_ema_bad, strict=True)
            self.assertEqual(int(ema_mig.num_updates.item()), 3)
            self.assertEqual(float(ema_mig.shadow_params[0].view(-1)[0]), 2.0)
            self.assertEqual(float(lin_m.weight.detach().view(-1)[0]), 2.0)
            self.assertEqual(float(ema_mig.backup_params[0].view(-1)[0]), 10.0)
            self.assertFalse(hasattr(ema_mig, "_pending_load_info"))

            # (b) Direct EMA rollback under assign=False, assign=True, AND
            # swap_module_params_on_conversion(True) + assign=True with an
            # inference-tensor buffer registered on seq_inner.
            with torch.inference_mode():
                seq_inner.register_buffer("inf_buf", torch.ones(2))
            prev_swap = torch.__future__.get_swap_module_params_on_conversion()
            try:
                for assign_mode, swap_mode in (
                    (False, False),
                    (True, False),
                    (True, True),
                ):
                    with self.subTest(assign=assign_mode, swap=swap_mode):
                        torch.__future__.set_swap_module_params_on_conversion(swap_mode)
                        orig_lin_param = lin_m.weight
                        sd_bad_m = {
                            k: (
                                torch.full_like(v, 99.0)
                                if (
                                    k != "num_updates"
                                    and k != "model.inf_buf"
                                    and not k.endswith("_time_factor")
                                )
                                else v.clone()
                            )
                            for k, v in ema_mig.state_dict().items()
                        }
                        sd_bad_m["num_updates"] = torch.tensor(
                            123, dtype=ema_mig.num_updates.dtype
                        )
                        sd_bad_m.pop("model.1._time_factor")
                        sd_bad_m["model.1.legacy_scale"] = torch.tensor(
                            7.0, dtype=torch.float64
                        )
                        with self.assertRaisesRegex(ValueError, "time_factor"):
                            ema_mig.load_state_dict(
                                sd_bad_m, strict=True, assign=assign_mode
                            )
                        self.assertIs(lin_m.weight, orig_lin_param)
                        self.assertEqual(int(ema_mig.num_updates.item()), 3)
                        self.assertEqual(
                            float(ema_mig.shadow_params[0].view(-1)[0]), 2.0
                        )
                        self.assertEqual(float(lin_m.weight.detach().view(-1)[0]), 2.0)
                        self.assertEqual(
                            float(ema_mig.backup_params[0].view(-1)[0]), 10.0
                        )
                        self.assertFalse(hasattr(ema_mig, "_pending_load_info"))
            finally:
                torch.__future__.set_swap_module_params_on_conversion(prev_swap)

            # (b2) Direct EMA load inside torch.inference_mode() with assign=False
            # on destination inference-mode parameter & buffer must also roll back cleanly.
            with torch.inference_mode():
                inf_lin = nn.Linear(4, 4, bias=False)
                inf_lin.weight.fill_(11.0)
                inf_unet = unet_mod.UNetModel(**kw)
                inf_seq = nn.Sequential(inf_lin, inf_unet)
                inf_seq.register_buffer("ibuf", torch.full((2,), 13.0))
                inf_seq.register_load_state_dict_pre_hook(_migrate_container_key)
                ema_inf = ema_mod.EMA(inf_seq)
                sd_inf_bad = {
                    k: (
                        torch.full_like(v, 42.0)
                        if (k != "num_updates" and not k.endswith("_time_factor"))
                        else v.clone()
                    )
                    for k, v in ema_inf.state_dict().items()
                }
                sd_inf_bad.pop("model.1._time_factor")
                sd_inf_bad["model.1.legacy_scale"] = torch.tensor(
                    1.0, dtype=torch.float64
                )
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    ema_inf.load_state_dict(sd_inf_bad, strict=True, assign=False)
                self.assertEqual(float(inf_lin.weight.view(-1)[0]), 11.0)
                self.assertEqual(float(inf_seq.get_buffer("ibuf").view(-1)[0]), 13.0)

            # (b3) Cross-dtype rollback under swap_module_params_on_conversion(True) + assign=True
            # must restore exact FP64 dtype and value (2.0000001) without FP32 truncation.
            prev_swap2 = torch.__future__.get_swap_module_params_on_conversion()
            try:
                torch.__future__.set_swap_module_params_on_conversion(True)
                lin_f64 = nn.Linear(4, 4, bias=False, dtype=torch.float64)
                unet_f64 = unet_mod.UNetModel(**kw)
                seq_f64 = nn.Sequential(lin_f64, unet_f64)
                seq_f64.register_load_state_dict_pre_hook(_migrate_container_key)
                ema_f64 = ema_mod.EMA(seq_f64)
                with torch.no_grad():
                    ema_f64.shadow_params[0].fill_(2.0000001)
                ema_f64.eval()
                orig_f64_param = lin_f64.weight
                sd_xdtype = {k: v.clone() for k, v in ema_f64.state_dict().items()}
                sd_xdtype["model.0.weight"] = torch.full(
                    (4, 4), 99.0, dtype=torch.float32
                )
                sd_xdtype.pop("model.1._time_factor")
                sd_xdtype["model.1.legacy_scale"] = torch.tensor(
                    7.0, dtype=torch.float64
                )
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    ema_f64.load_state_dict(sd_xdtype, strict=True, assign=True)
                self.assertIs(lin_f64.weight, orig_f64_param)
                self.assertEqual(lin_f64.weight.dtype, torch.float64)
                self.assertTrue(lin_f64.weight.requires_grad)
                self.assertEqual(float(lin_f64.weight.detach().view(-1)[0]), 2.0000001)
                self.assertEqual(sd_xdtype["model.0.weight"].dtype, torch.float32)
                self.assertEqual(float(sd_xdtype["model.0.weight"].view(-1)[0]), 99.0)

                # Same-dtype training-mode swap+assign rollback must ALSO leave caller's
                # checkpoint tensors (weights, buffers, num_updates) 100% untouched for retry.
                lin_tr = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    lin_tr.weight.fill_(11.0)
                unet_tr = unet_mod.UNetModel(**kw)
                seq_tr = nn.Sequential(lin_tr, unet_tr)
                seq_tr.register_buffer("buf", torch.full((2,), 8.0))
                seq_tr.register_load_state_dict_pre_hook(_migrate_container_key)
                ema_tr = ema_mod.EMA(seq_tr)
                sd_caller = {
                    k: (
                        torch.full_like(v, 42.0)
                        if (
                            k != "num_updates"
                            and k != "model.buf"
                            and not k.endswith("_time_factor")
                        )
                        else v.clone()
                    )
                    for k, v in ema_tr.state_dict().items()
                }
                sd_caller["num_updates"] = torch.tensor(
                    123, dtype=ema_tr.num_updates.dtype
                )
                sd_caller["model.buf"] = torch.full((2,), 20.0)
                sd_caller.pop("model.1._time_factor")
                sd_caller["model.1.legacy_scale"] = torch.tensor(
                    1.0, dtype=torch.float64
                )
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    ema_tr.load_state_dict(sd_caller, strict=True, assign=True)
                self.assertEqual(float(lin_tr.weight.detach().view(-1)[0]), 11.0)
                self.assertEqual(int(ema_tr.num_updates.item()), 0)
                self.assertEqual(float(seq_tr.get_buffer("buf").view(-1)[0]), 8.0)
                # Caller's checkpoint dict must still hold 42 / 123 / 20!
                self.assertEqual(float(sd_caller["model.0.weight"].view(-1)[0]), 42.0)
                self.assertEqual(int(sd_caller["num_updates"].item()), 123)
                self.assertEqual(float(sd_caller["model.buf"].view(-1)[0]), 20.0)
                # Correcting legacy_scale to 1000.0 and retrying succeeds with the untouched checkpoint!
                sd_caller.pop("model.1._time_factor", None)
                sd_caller["model.1.legacy_scale"] = torch.tensor(
                    1000.0, dtype=torch.float64
                )
                ema_tr.load_state_dict(sd_caller, strict=True, assign=True)
                self.assertEqual(float(lin_tr.weight.detach().view(-1)[0]), 42.0)
                self.assertEqual(int(ema_tr.num_updates.item()), 123)
                self.assertEqual(float(seq_tr.get_buffer("buf").view(-1)[0]), 20.0)

                # Transposed view sharing data_ptr in sd["shadow_params.0"] must NEVER
                # be swapped into the live Parameter (must keep Parameter + requires_grad + exact values).
                lin_tv = nn.Linear(8, 8, bias=False)
                orig_mat = torch.arange(64, dtype=torch.float32).reshape(8, 8)
                with torch.no_grad():
                    lin_tv.weight.copy_(orig_mat)
                unet_tv = unet_mod.UNetModel(**kw)
                seq_tv = nn.Sequential(lin_tv, unet_tv)
                seq_tv.register_load_state_dict_pre_hook(_migrate_container_key)
                ema_tv = ema_mod.EMA(seq_tv)
                sd_tv = {k: v.clone() for k, v in ema_tv.state_dict().items()}
                sd_tv["model.0.weight"] = torch.full_like(lin_tv.weight, 42.0)
                sd_tv["shadow_params.0"] = lin_tv.weight.detach().T
                sd_tv.pop("model.1._time_factor")
                sd_tv["model.1.legacy_scale"] = torch.tensor(1.0, dtype=torch.float64)
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    ema_tv.load_state_dict(sd_tv, strict=True, assign=True)
                self.assertIsInstance(lin_tv.weight, nn.Parameter)
                self.assertTrue(lin_tv.weight.requires_grad)
                self.assertTrue(torch.equal(lin_tv.weight.detach(), orig_mat))
                self.assertTrue(torch.equal(sd_tv["shadow_params.0"], orig_mat.T))
                self.assertTrue(
                    torch.equal(sd_tv["model.0.weight"], torch.full((8, 8), 42.0))
                )
            finally:
                torch.__future__.set_swap_module_params_on_conversion(prev_swap2)

            # (b4) Non-strided sparse COO buffer + no-op pre-hook loads cleanly AND
            # rolls back sparse buffer values (9 -> 1) on rejected default assign=False load.
            m_sp = nn.Linear(4, 4)
            m_sp.register_buffer("adj", torch.eye(4).to_sparse())
            m_sp.register_load_state_dict_pre_hook(lambda *_a: None)
            ema_sp = ema_mod.EMA(m_sp)
            ema_sp.load_state_dict(
                {k: v.clone() for k, v in ema_sp.state_dict().items()}
            )

            m_sp2 = nn.Linear(4, 4)
            m_sp2.register_buffer("adj", torch.eye(4).to_sparse())
            seq_sp = nn.Sequential(m_sp2, unet_mod.UNetModel(**kw))
            seq_sp.register_load_state_dict_pre_hook(_migrate_container_key)
            ema_sp2 = ema_mod.EMA(seq_sp)
            sd_sp_bad = {k: v.clone() for k, v in ema_sp2.state_dict().items()}
            sd_sp_bad["model.0.adj"] = (9.0 * torch.eye(4)).to_sparse()
            sd_sp_bad.pop("model.1._time_factor")
            sd_sp_bad["model.1.legacy_scale"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                ema_sp2.load_state_dict(sd_sp_bad, strict=True, assign=False)
            self.assertTrue(
                torch.equal(m_sp2.get_buffer("adj").to_dense(), torch.eye(4))
            )
            self.assertTrue(
                torch.equal(sd_sp_bad["model.0.adj"].to_dense(), 9.0 * torch.eye(4))
            )

            # (c) Repeated failing user pre-hook in parent container must NEVER accumulate
            # dynamic hooks or break subsequent recovery loads with OrderedDict errors.
            hooks_before = len(unet_m._load_state_dict_pre_hooks)
            fail_handle = unet_m.register_load_state_dict_pre_hook(
                lambda *_a: (_ for _ in ()).throw(
                    ValueError("unsupported legacy format")
                )
            )
            outer_rep = nn.Sequential(ema_mig)
            try:
                for _ in range(3):
                    sd_rep = {
                        f"0.{k}": v.clone() for k, v in ema_mig.state_dict().items()
                    }
                    with self.assertRaisesRegex(
                        ValueError, "unsupported legacy format"
                    ):
                        outer_rep.load_state_dict(sd_rep, strict=True, assign=True)
                self.assertEqual(
                    len(unet_m._load_state_dict_pre_hooks), hooks_before + 1
                )
            finally:
                fail_handle.remove()
            self.assertEqual(len(unet_m._load_state_dict_pre_hooks), hooks_before)
            # Recovery load after removing failing hook succeeds with zero RuntimeError.
            sd_rec = {f"0.{k}": v.clone() for k, v in ema_mig.state_dict().items()}
            outer_rep.load_state_dict(sd_rec, strict=True, assign=True)
            self.assertFalse(hasattr(ema_mig, "_pending_load_info"))

            # (d) Matching migrated key (1000.0) succeeds cleanly (with inference buffer under assign=True)!
            sd_ema_ok = {
                k: (
                    torch.full_like(v, 42.0)
                    if (
                        k != "num_updates"
                        and k != "model.inf_buf"
                        and not k.endswith("_time_factor")
                    )
                    else v.clone()
                )
                for k, v in ema_mig.state_dict().items()
            }
            sd_ema_ok["num_updates"] = torch.tensor(7, dtype=ema_mig.num_updates.dtype)
            sd_ema_ok.pop("model.1._time_factor")
            sd_ema_ok["model.1.legacy_scale"] = torch.tensor(
                1000.0, dtype=torch.float64
            )
            ema_mig.load_state_dict(sd_ema_ok, strict=True, assign=True)
            self.assertEqual(int(ema_mig.num_updates.item()), 7)
            self.assertEqual(float(ema_mig.shadow_params[0].view(-1)[0]), 42.0)
            self.assertEqual(float(lin_m.weight.detach().view(-1)[0]), 42.0)

            # (e) Migration pre-hook registered directly on EMA wrapper itself (matching & mismatching),
            # plus repeated parent-mediated failures never grow child hook counts.
            ema_self_hook = ema_mod.EMA(nn.Sequential(unet_mod.UNetModel(**kw)))

            def _migrate_on_ema(_mod, sd, prefix, *_):
                src = prefix + "model.0.legacy"
                if src in sd:
                    sd[prefix + "model.0._time_factor"] = sd.pop(src)

            ema_self_hook.register_load_state_dict_pre_hook(_migrate_on_ema)
            sd_self_ok = {k: v.clone() for k, v in ema_self_hook.state_dict().items()}
            sd_self_ok.pop("model.0._time_factor")
            sd_self_ok["model.0.legacy"] = torch.tensor(1000.0, dtype=torch.float64)
            ema_self_hook.load_state_dict(sd_self_ok, strict=True)
            child_hooks_before = len(ema_self_hook.model[0]._load_state_dict_pre_hooks)
            for _ in range(3):
                sd_self_bad = {
                    k: v.clone() for k, v in ema_self_hook.state_dict().items()
                }
                sd_self_bad.pop("model.0._time_factor")
                sd_self_bad["model.0.legacy"] = torch.tensor(1.0, dtype=torch.float64)
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    ema_self_hook.load_state_dict(sd_self_bad, strict=True)
            self.assertEqual(
                len(ema_self_hook.model[0]._load_state_dict_pre_hooks),
                child_hooks_before,
            )

        with _scoped_dir(_TEXT_DIR, ("model",)), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(20)
            te_mod = _load_timestep_embedder_module()
            te = te_mod.TimestepEmbedder(
                hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
            )
            bad_te = te.state_dict()
            bad_te["_time_factor"] = torch.tensor(1000.0 + 0j)
            with self.assertRaisesRegex(RuntimeError, "numeric scalar"):
                te.load_state_dict(bad_te)

            # User migration pre-hook on nn.Sequential(TimestepEmbedder) rejects mismatch atomically.
            with torch.no_grad():
                for p in te.parameters():
                    p.fill_(6.0)
            te.register_load_state_dict_pre_hook(_migrate_child_key)
            seq_te = nn.Sequential(te)
            te_mig_bad = {
                k: (
                    torch.full_like(v, 55.0)
                    if not k.endswith("_time_factor")
                    else v.clone()
                )
                for k, v in seq_te.state_dict().items()
            }
            te_mig_bad.pop("0._time_factor")
            te_mig_bad["0.legacy_scale"] = torch.tensor(1.0, dtype=torch.float64)
            with self.assertRaisesRegex(ValueError, "time_factor"):
                seq_te.load_state_dict(te_mig_bad, strict=True)
            self.assertEqual(float(te.mlp[0].weight.detach().view(-1)[0]), 6.0)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_ema_cross_device_update_float32_and_float64(self) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with (
            _scoped_dir(_IMAGE_DIR, ("models",)),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(23)
            torch.cuda.manual_seed_all(23)
            ema_mod = importlib.import_module("models.ema")
            for dtype in (torch.float16, torch.float32, torch.float64):
                with self.subTest(dtype=str(dtype)):
                    m = nn.Linear(4, 4).to(device="cuda", dtype=dtype)
                    ema = ema_mod.EMA(m, decay=0.9)
                    for sp in ema.shadow_params:
                        sp.data = sp.data.cpu()
                    with torch.no_grad():
                        m.weight.add_(1.0)
                    ema.update_ema()
                    self.assertEqual(int(ema.num_updates.item()), 1)
                    self.assertEqual(ema.shadow_params[0].device.type, "cpu")
                    self.assertTrue(bool(torch.isfinite(ema.shadow_params[0]).all()))

    def test_timestep_embedding_meta_context_and_float64_gradchecks(self) -> None:
        with _scoped_dir(_IMAGE_DIR, ("models",)), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            nn_mod = importlib.import_module("models.nn")

            # timestep_embedding inside `with torch.device("meta"):` must not raise NotImplementedError.
            with torch.device("meta"):
                emb_cpu = nn_mod.timestep_embedding(
                    torch.tensor([0.2, 0.8], device="cpu"), dim=32
                )
            self.assertEqual(emb_cpu.device.type, "cpu")
            self.assertEqual(tuple(emb_cpu.shape), (2, 32))

            # nn.timestep_embedding preserves float64 precision (passes gradcheck).
            t64_img = torch.tensor(
                [0.25, 0.75], dtype=torch.float64, requires_grad=True
            )
            emb64 = nn_mod.timestep_embedding(t64_img, dim=16, time_factor=1000.0)
            self.assertEqual(emb64.dtype, torch.float64)
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda t: nn_mod.timestep_embedding(t, dim=16, time_factor=1000.0),
                    (t64_img,),
                    eps=1e-6,
                    atol=1e-4,
                )
            )

            # base2_fourier_features computes phases in float32 (no bf16 collapse / fp16 NaN).
            unet_mod = importlib.import_module("models.unet")
            x_bf = torch.tensor([[[[0.37, -0.61]]]], dtype=torch.bfloat16)
            ref_f32 = unet_mod.base2_fourier_features(x_bf.float(), start=6, stop=8)
            got_bf = unet_mod.base2_fourier_features(x_bf, start=6, stop=8)
            self.assertEqual(got_bf.dtype, torch.bfloat16)
            torch.testing.assert_close(got_bf.float(), ref_f32, rtol=2e-2, atol=2e-2)
            got_fp16 = unet_mod.base2_fourier_features(
                torch.tensor([[[[0.25]]]], dtype=torch.float16), start=14, stop=16
            )
            self.assertEqual(got_fp16.dtype, torch.float16)
            self.assertTrue(bool(torch.isfinite(got_fp16).all()))
            # Integral inputs must stay floating (float32), never truncated to uint8 zeros.
            got_u8 = unet_mod.base2_fourier_features(
                torch.tensor([[[[127, 255]]]], dtype=torch.uint8), start=6, stop=8
            )
            self.assertEqual(got_u8.dtype, torch.float32)
            torch.testing.assert_close(
                got_u8[:, 4:, :, :],
                torch.ones_like(got_u8[:, 4:, :, :]),
                rtol=0.0,
                atol=1e-4,
            )

            # GroupNorm32 preserves float64 precision (passes gradcheck).
            gn = nn_mod.GroupNorm32(2, 4).double()
            x64 = torch.randn(2, 4, 4, 4, dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(gn, (x64,), eps=1e-6, atol=1e-4))

        with _scoped_dir(_TEXT_DIR, ("model",)), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            te_mod = _load_timestep_embedder_module()
            te = te_mod.TimestepEmbedder(
                hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
            ).double()
            t64 = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(te, (t64,), eps=1e-6, atol=1e-4))

            if _HAS_EINOPS and _HAS_OMEGACONF:
                tf_mod = importlib.import_module("model.transformer")
                rot_mod = importlib.import_module("model.rotary")
                blk = tf_mod.DDiTBlock(
                    dim=8, n_heads=2, cond_dim=8, dropout=0.0
                ).double()
                with torch.no_grad():
                    for p in blk.parameters():
                        p.normal_(0.0, 0.25)
                rot = rot_mod.Rotary(dim=4).double()
                x_seq = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
                c_seq = torch.randn(1, 8, dtype=torch.float64, requires_grad=True)
                rcos, rsin = rot(x_seq)
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda xi, ci: blk(xi, (rcos, rsin), ci),
                        (x_seq, c_seq),
                        eps=1e-6,
                        atol=1e-4,
                    )
                )

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_image_timestep_embedding_zero_cuda_sync(self) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with (
            _scoped_dir(_IMAGE_DIR, ("models",)),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            nn_mod = importlib.import_module("models.nn")
            t_cu = torch.tensor([0.2, 0.8], device="cuda")
            # Warm up CUDA allocator/kernels first.
            _ = nn_mod.timestep_embedding(t_cu, dim=64)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                emb = nn_mod.timestep_embedding(t_cu, dim=64)
            finally:
                torch.cuda.set_sync_debug_mode(0)
                torch.cuda.synchronize()
            self.assertEqual(emb.device.type, "cuda")
            self.assertEqual(tuple(emb.shape), (2, 64))

    @unittest.skipUnless(
        torch.cuda.is_available() and _HAS_EINOPS and _HAS_OMEGACONF,
        "Requires CUDA, einops, and omegaconf",
    )
    def test_transformer_respects_outer_cuda_fp16_autocast(self) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with (
            _scoped_dir(_TEXT_DIR, ("model",)),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(37)
            torch.cuda.manual_seed_all(37)
            OmegaConf = importlib.import_module("omegaconf").OmegaConf
            tf_mod = importlib.import_module("model.transformer")
            cfg = OmegaConf.create(
                {
                    "hidden_size": 32,
                    "cond_dim": 16,
                    "n_heads": 4,
                    "n_blocks": 1,
                    "dropout": 0.0,
                    "time_factor": 1000.0,
                }
            )
            m = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg).cuda()
            with torch.no_grad():
                m.output_layer.linear.weight.zero_()
                m.output_layer.linear.bias.fill_(1.001953125)
            x = torch.randint(0, 16, (2, 8), device="cuda")
            t = torch.tensor([0.25, 0.75], device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m(x, t)
            self.assertEqual(out.dtype, torch.float16)
            torch.testing.assert_close(
                out,
                torch.full_like(out, 1.001953125),
                rtol=0.0,
                atol=0.0,
            )

    def test_sdpa_partial_requires_grad_double_backward_and_unet_guards(self) -> None:
        devices: List[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with (
            _scoped_dir(_IMAGE_DIR, ("models",)),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(41)
            if cuda_devs:
                torch.cuda.manual_seed_all(41)
            unet_mod = importlib.import_module("models.unet")

            for dev in devices:
                with self.subTest(sdpa_dev=dev):
                    q = torch.randn(2, 2, 8, 16, device=dev, requires_grad=True)
                    k = torch.randn(2, 2, 8, 16, device=dev, requires_grad=False)
                    v = torch.randn(2, 2, 8, 16, device=dev, requires_grad=True)
                    gq, gv = torch.autograd.grad(
                        unet_mod._sdpa(q, k, v).sum(), (q, v), create_graph=True
                    )
                    (g2q,) = torch.autograd.grad(
                        gq.square().sum() + gv.square().sum(), (q,)
                    )
                    self.assertTrue(bool(torch.isfinite(g2q).all()))

                    # Aliased/dependent inputs (_sdpa(q, q, frozen_v) and k = 2 * q) must
                    # match explicit math oracle for BOTH 1st-order grad and 2nd-order HVP.
                    def _explicit_attn(qi, ki, vi):
                        scale = qi.shape[-1] ** -0.5
                        return (qi @ ki.transpose(-2, -1) * scale).softmax(dim=-1) @ vi

                    q0 = torch.tensor(
                        [0.0, 1.0], device=dev, dtype=torch.float64
                    ).reshape(1, 1, 2, 1)
                    v0 = torch.tensor(
                        [1.0, 3.0], device=dev, dtype=torch.float64
                    ).reshape(1, 1, 2, 1)
                    for mode in ("aliased_qq", "scaled_2q"):
                        q_act = q0.clone().requires_grad_(True)
                        q_ref = q0.clone().requires_grad_(True)
                        k_act = q_act if mode == "aliased_qq" else 2.0 * q_act
                        k_ref = q_ref if mode == "aliased_qq" else 2.0 * q_ref
                        (g1_act,) = torch.autograd.grad(
                            unet_mod._sdpa(q_act, k_act, v0).sum(),
                            (q_act,),
                            create_graph=True,
                        )
                        (g1_ref,) = torch.autograd.grad(
                            _explicit_attn(q_ref, k_ref, v0).sum(),
                            (q_ref,),
                            create_graph=True,
                        )
                        torch.testing.assert_close(g1_act, g1_ref, rtol=0.0, atol=1e-12)
                        (g2_act,) = torch.autograd.grad(g1_act.square().sum(), (q_act,))
                        (g2_ref,) = torch.autograd.grad(g1_ref.square().sum(), (q_ref,))
                        torch.testing.assert_close(g2_act, g2_ref, rtol=0.0, atol=1e-12)

            with self.assertRaises(ValueError):
                unet_mod.AttentionBlock(96, num_head_channels=64)
            with self.assertRaises(ValueError):
                unet_mod.Downsample(32, False, out_channels=64)
            with self.assertRaises(ValueError):
                unet_mod.Upsample(32, False)(torch.randn(1, 16, 4, 4))
            with self.assertRaises(ValueError):
                unet_mod.Downsample(32, False)(torch.randn(1, 16, 4, 4))
            for bad_h in (0, -2, True):
                with self.assertRaises(ValueError):
                    unet_mod.QKVAttention(bad_h)
                with self.assertRaises(ValueError):
                    unet_mod.QKVAttentionLegacy(bad_h)
            u_cls = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                num_classes=10,
            )
            with self.assertRaises(ValueError):
                u_cls(
                    torch.randn(2, 3, 8, 8),
                    torch.tensor([0.2, 0.8]),
                    extra={"label": torch.zeros(3, dtype=torch.long)},
                )


if __name__ == "__main__":
    unittest.main()
