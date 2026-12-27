# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.machinery
import importlib.util
import pathlib
import sys
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None
_HAS_EINOPS = importlib.util.find_spec("einops") is not None

_TEXT_ROOT_NAMES = ("data", "logic", "model", "scripts", "utils", "train", "run_train")


def _make_stub_module(name: str, is_package: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(
        name, loader=None, is_package=is_package
    )
    if is_package:
        mod.__path__ = []  # type: ignore[attr-defined]
    return mod


def _dummy_hf_stubs() -> Dict[str, Any]:
    ds_mod = _make_stub_module("datasets")
    ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
    ds_mod.load_dataset = lambda *a, **kw: None  # type: ignore[attr-defined]
    tr_mod = _make_stub_module("transformers", is_package=True)
    tr_mod.GPT2TokenizerFast = SimpleNamespace(from_pretrained=lambda *a, **kw: None)  # type: ignore[attr-defined]
    tu_mod = _make_stub_module("transformers.tokenization_utils")
    tu_mod.PreTrainedTokenizer = object  # type: ignore[attr-defined]
    tr_mod.tokenization_utils = tu_mod  # type: ignore[attr-defined]
    return {
        "datasets": ds_mod,
        "transformers": tr_mod,
        "transformers.tokenization_utils": tu_mod,
    }


@contextmanager
def _scoped_text_env(stubs: Optional[Dict[str, Any]] = None) -> Iterator[None]:
    saved_path = list(sys.path)
    stub_keys = set(stubs.keys()) if stubs else set()
    saved_mods = {
        k: v
        for k, v in sys.modules.items()
        if k in _TEXT_ROOT_NAMES
        or any(k.startswith(f"{r}.") for r in _TEXT_ROOT_NAMES)
        or k in stub_keys
    }
    for k in list(saved_mods.keys()):
        sys.modules.pop(k, None)
    if stubs:
        sys.modules.update(stubs)
    sys.path.insert(0, _TEXT_DIR)
    try:
        yield
    finally:
        for k in list(sys.modules.keys()):
            if (
                k in _TEXT_ROOT_NAMES
                or any(k.startswith(f"{r}.") for r in _TEXT_ROOT_NAMES)
                or k in stub_keys
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


class TestTextOvernightFixes(unittest.TestCase):
    def test_shipped_config_disables_wandb_and_clears_private_entity(self) -> None:
        cfg_text = (
            _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn("enable_wandb: False", cfg_text)
        self.assertIn("entity: null", cfg_text)
        self.assertNotIn("entity: flows", cfg_text)
        if _HAS_OMEGACONF:
            OmegaConf = importlib.import_module("omegaconf").OmegaConf
            cfg = OmegaConf.load(
                _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
            )
            self.assertIs(cfg.logging.enable_wandb, False)
            self.assertIsNone(cfg.logging.entity)

    def test_data_validation_rejects_bool_float_batch_and_negative_workers(
        self,
    ) -> None:
        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        with _scoped_text_env(stubs):
            data_mod = importlib.import_module("data.data")
            with patch.object(
                data_mod,
                "load_dataset",
                side_effect=AssertionError("load_dataset must not be called"),
            ) as mock_load:
                for bad_workers in (-1, True, 1.5):
                    with self.assertRaisesRegex(ValueError, "num_proc"):
                        data_mod._get_hf_dataset(
                            name="wikitext103",
                            mode="train",
                            cache_dir="/tmp",
                            block_size=16,
                            num_proc=bad_workers,  # type: ignore[arg-type]
                        )
                for bad_bs, bad_ngpus in (
                    (True, 1),
                    (4.0, 1),
                    (4, True),
                    (4, 1.0),
                    (0, 1),
                    (5, 2),
                ):
                    with self.assertRaisesRegex(ValueError, "batch size"):
                        data_mod._get_dataset(
                            name="wikitext103",
                            mode="train",
                            cache_dir="/tmp",
                            block_size=16,
                            num_proc=0,
                            batch_size=bad_bs,  # type: ignore[arg-type]
                            ngpus=bad_ngpus,  # type: ignore[arg-type]
                        )
                mock_load.assert_not_called()

    def test_stateful_sampler_detects_dataset_len_drift_and_cycle_loader_closes_workers(
        self,
    ) -> None:
        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        with _scoped_text_env(stubs):
            du_mod = importlib.import_module("data.utils")

            class _SeqDS(torch.utils.data.Dataset):
                def __init__(self, n: int) -> None:
                    self._n = n

                def __len__(self) -> int:
                    return self._n

                def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
                    return {"input_ids": torch.tensor([idx])}

            # 1) StatefulDistributedSampler persists dataset_len and rejects drift on load
            s_orig = du_mod.StatefulDistributedSampler(
                _SeqDS(100), num_replicas=2, rank=0, seed=42
            )
            sd = s_orig.state_dict()
            self.assertIn("dataset_len", sd)
            self.assertEqual(sd["dataset_len"], 100)

            s_drifted = du_mod.StatefulDistributedSampler(
                _SeqDS(101), num_replicas=2, rank=0, seed=42
            )
            with self.assertRaisesRegex(ValueError, "dataset_len mismatch"):
                s_drifted.load_state_dict(sd)

            # Reject bool / negative dataset_len
            for bad_len in (True, -5, "100"):
                with self.assertRaisesRegex(ValueError, "dataset_len"):
                    s_orig.load_state_dict({**sd, "dataset_len": bad_len})

            # Legacy checkpoints without dataset_len still load cleanly
            legacy_sd = {k: v for k, v in sd.items() if k != "dataset_len"}
            s_drifted.load_state_dict(legacy_sd)

            # 2) cycle_loader shuts down persistent DataLoader _iterator on close()
            shutdown_calls: List[bool] = []

            class _FakeIter:
                def _shutdown_workers(self) -> None:
                    shutdown_calls.append(True)

            class _FakeLoader:
                sampler = None
                _iterator: Any = None

                def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
                    self._iterator = _FakeIter()
                    yield {"input_ids": torch.zeros(2, 4, dtype=torch.long)}

            fake_dl = _FakeLoader()
            gen = du_mod.cycle_loader(fake_dl)  # type: ignore[arg-type]
            _ = next(gen)
            self.assertEqual(shutdown_calls, [])
            gen.close()
            self.assertEqual(shutdown_calls, [True])
            self.assertIsNone(fake_dl._iterator)

            # 2b) Non-__dict__ iterables (e.g. plain list) still work cleanly
            list_gen = du_mod.cycle_loader(
                [{"input_ids": torch.tensor([[1, 2]])}]  # type: ignore[arg-type]
            )
            self.assertEqual(next(list_gen)["input_ids"].tolist(), [[1, 2]])
            list_gen.close()

            # 3) Handover: closing older cycle_loader(dl) does NOT shut down a newer
            #    cycle_loader(dl) iterator sharing the same persistent DataLoader!
            shutdown_calls.clear()
            a_fake = du_mod.cycle_loader(fake_dl)  # type: ignore[arg-type]
            _ = next(a_fake)
            b_fake = du_mod.cycle_loader(fake_dl)  # type: ignore[arg-type]
            _ = next(b_fake)
            a_fake.close()
            self.assertEqual(shutdown_calls, [])
            self.assertIsNotNone(fake_dl._iterator)
            b_fake.close()
            self.assertEqual(shutdown_calls, [True])
            self.assertIsNone(fake_dl._iterator)

            with torch.random.fork_rng(devices=[]):
                handover_sampler = du_mod.StatefulDistributedSampler(
                    _SeqDS(64), num_replicas=1, rank=0, shuffle=False
                )
                dl_real = torch.utils.data.DataLoader(
                    _SeqDS(64),
                    batch_size=4,
                    sampler=handover_sampler,
                    num_workers=0,
                    generator=torch.Generator().manual_seed(0),
                )
                a = du_mod.cycle_loader(dl_real)
                b1 = next(a)
                self.assertEqual(b1["input_ids"].squeeze(-1).tolist(), [0, 1, 2, 3])
                handover_sampler.load_state_dict(handover_sampler.state_dict())
                b = du_mod.cycle_loader(dl_real)
                b2 = next(b)
                self.assertEqual(b2["input_ids"].squeeze(-1).tolist(), [4, 5, 6, 7])
                a.close()  # must NOT disrupt b!
                b3 = next(b)
                self.assertEqual(b3["input_ids"].squeeze(-1).tolist(), [8, 9, 10, 11])
                self.assertEqual(handover_sampler.state_dict()["yielded"], 12)
                self.assertEqual(handover_sampler.state_dict()["epoch"], 0)
                b.close()

    def test_generate_wrapped_model_preserves_float64_precision(self) -> None:
        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        with _scoped_text_env(stubs):
            gen_mod = importlib.import_module("logic.generate")

            class _ConstLogits(nn.Module):
                def __init__(self, out: torch.Tensor) -> None:
                    super().__init__()
                    self._out = out

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return self._out

            # float64 logits [2**26 + 2, 2**26]: float32 cast loses the +2 -> 0.5 vs sigmoid(2) ~= 0.880797
            base = float(2**26)
            logits_f64 = torch.tensor([[[base + 2.0, base]]], dtype=torch.float64)
            wm_f64 = gen_mod.WrappedModel(_ConstLogits(logits_f64))
            probs_f64 = wm_f64(torch.zeros(1, 1, dtype=torch.long), torch.tensor([0.5]))
            self.assertEqual(probs_f64.dtype, torch.float64)
            expected_p0 = 1.0 / (1.0 + float(torch.exp(torch.tensor(-2.0)).item()))
            self.assertAlmostEqual(
                float(probs_f64[0, 0, 0].item()), expected_p0, places=6
            )

            # bfloat16 logits still upcast to float32
            logits_bf16 = torch.tensor([[[1.0, 0.0]]], dtype=torch.bfloat16)
            wm_bf16 = gen_mod.WrappedModel(_ConstLogits(logits_bf16))
            probs_bf16 = wm_bf16(
                torch.zeros(1, 1, dtype=torch.long), torch.tensor([0.5])
            )
            self.assertEqual(probs_bf16.dtype, torch.float32)

    @unittest.skipUnless(
        _HAS_OMEGACONF and _HAS_EINOPS, "Requires omegaconf and einops"
    )
    def test_transformer_failed_assign_load_restores_rotary_out_dtype(self) -> None:
        stubs = {**_dummy_hf_stubs()}
        with _scoped_text_env(stubs):
            OmegaConf = importlib.import_module("omegaconf").OmegaConf
            tf_mod = importlib.import_module("model.transformer")

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                torch.default_generator.manual_seed(0)
                cfg = OmegaConf.create(
                    {
                        "hidden_size": 32,
                        "cond_dim": 16,
                        "length": 8,
                        "n_blocks": 1,
                        "n_heads": 4,
                        "dropout": 0.0,
                        "compile": False,
                        "time_factor": 1000.0,
                    }
                )
                for with_user_hook in (False, True):
                    with self.subTest(with_user_hook=with_user_hook):
                        model = tf_mod.Transformer(
                            vocab_size=16, masked=True, config=cfg
                        )
                        # Warm rotary cache first so rollback must genuinely clear it.
                        _ = model.rotary_emb(torch.zeros(1, 4, 32))
                        self.assertIsNotNone(model.rotary_emb.cos_cached)
                        self.assertEqual(model.rotary_emb._out_dtype, torch.float32)
                        if with_user_hook:
                            model.register_load_state_dict_pre_hook(
                                lambda *_a, **_kw: None
                            )
                        src_half = tf_mod.Transformer(
                            vocab_size=16, masked=True, config=cfg
                        ).half()
                        bad_sd = src_half.state_dict()
                        # Break a late key so rotary_emb loads first with half metadata, then strict load fails!
                        bad_sd.pop("output_layer.linear.weight")
                        with self.assertRaises(RuntimeError):
                            model.load_state_dict(bad_sd, strict=True, assign=True)
                        self.assertEqual(model.rotary_emb._out_dtype, torch.float32)
                        self.assertIsNone(model.rotary_emb.cos_cached)
                        for p_name, p_val in model.named_parameters():
                            self.assertEqual(
                                p_val.dtype,
                                torch.float32,
                                f"Failed assign=True left {p_name} as {p_val.dtype}",
                            )

    def test_eval_script_releases_outer_ddp_wrapper_before_evaluation(self) -> None:
        import gc
        import tempfile
        import weakref

        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        model_stub = _make_stub_module("model")
        model_stub.Transformer = object  # type: ignore[attr-defined]
        stubs["model"] = model_stub
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        if importlib.util.find_spec("tqdm") is None:
            tqdm_stub = _make_stub_module("tqdm")
            tqdm_stub.tqdm = lambda it, **_kw: it  # type: ignore[attr-defined]
            stubs["tqdm"] = tqdm_stub
        if importlib.util.find_spec("wandb") is None:
            stubs["wandb"] = _make_stub_module("wandb")
        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            ev_mod = importlib.import_module("scripts.eval")

            class _FakeDDP:
                def __init__(self, inner: nn.Module) -> None:
                    self.module = inner

            wrapper_alive_during_eval: List[bool] = []
            wrapper_ref_box: List[Any] = []

            def _fake_load(**_kw: Any) -> Any:
                w = _FakeDDP(nn.Linear(4, 4))
                wrapper_ref_box.append(weakref.ref(w))
                return w

            def _fake_generate(**_kw: Any) -> torch.Tensor:
                gc.collect()
                wrapper_alive_during_eval.append(wrapper_ref_box[0]() is not None)
                return torch.zeros(2, 4, dtype=torch.long)

            fake_cfg = SimpleNamespace(
                flow=SimpleNamespace(
                    scheduler_type="polynomial",
                    exponent=1.0,
                    loss_function="cross_entropy",
                    source_distribution="uniform",
                ),
                model=SimpleNamespace(length=4, compile=False),
                eval=SimpleNamespace(perplexity_batch_size=2),
            )
            fake_wd = SimpleNamespace(
                checkpoint=pathlib.Path(td) / "ckpt.pth",
                samples=pathlib.Path(td) / "samples",
            )
            fake_tok = SimpleNamespace(
                vocab_size=16,
                batch_decode=lambda s: ["ok"] * len(s),
            )
            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with (
                torch.random.fork_rng(devices=cuda_devs),
                patch.object(ev_mod, "DDP", _FakeDDP),
                patch.object(
                    ev_mod.checkpointing, "get_work_dirs", return_value=fake_wd
                ),
                patch.object(
                    ev_mod.checkpointing, "load_cfg_from_path", return_value=fake_cfg
                ),
                patch.object(
                    ev_mod.checkpointing, "load_model_from_path", side_effect=_fake_load
                ),
                patch.object(
                    ev_mod,
                    "GPT2TokenizerFast",
                    SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_tok),
                ),
                patch.object(
                    ev_mod.generate, "generate_samples", side_effect=_fake_generate
                ),
                patch.object(
                    ev_mod.evaluate,
                    "compute_perplexity",
                    return_value=torch.tensor(2.0),
                ),
                patch.object(
                    ev_mod.evaluate,
                    "compute_entropy",
                    return_value=torch.tensor(1.0),
                ),
                patch.object(ev_mod.dist, "barrier"),
                patch.object(ev_mod.dist, "all_reduce"),
                patch.object(ev_mod.torch.cuda, "is_available", return_value=False),
            ):
                ev_mod.run_eval(
                    rank=0,
                    world_size=1,
                    seed=0,
                    work_dir=td,
                    batch_size=2,
                    sampling_steps=2,
                    eval_elbo=False,
                    eval_perplexity=True,
                    elbo_data="wikitext103",
                    perplexity_n_samples=2,
                )
            self.assertEqual(wrapper_alive_during_eval, [False])

    def test_rejected_load_leaves_sampler_unchanged(self) -> None:
        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        with _scoped_text_env(stubs):
            du_mod = importlib.import_module("data.utils")

            class _SeqDS(torch.utils.data.Dataset):
                def __init__(self, n: int) -> None:
                    self._n = n

                def __len__(self) -> int:
                    return self._n

                def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
                    return {"input_ids": torch.tensor([idx])}

            sampler = du_mod.StatefulDistributedSampler(
                _SeqDS(100), num_replicas=2, rank=0, seed=42
            )
            with self.assertRaisesRegex(ValueError, "seed"):
                sampler.load_state_dict({"yielded": 4, "epoch": 5, "seed": "bad"})
            self.assertEqual(
                (sampler.epoch, sampler.seed, sampler.yielded, sampler.consumed),
                (0, 42, 0, 0),
            )

    def test_train_state_restore_preflights_samplers_and_handles_fifo_and_symlink(
        self,
    ) -> None:
        import os
        import tempfile

        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            stubs["omegaconf"] = SimpleNamespace(
                OmegaConf=SimpleNamespace(), DictConfig=dict
            )
        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            du_mod = importlib.import_module("data.utils")
            state_mod = importlib.import_module("logic.state")

            class _SeqDS(torch.utils.data.Dataset):
                def __init__(self, n: int) -> None:
                    self._n = n

                def __len__(self) -> int:
                    return self._n

                def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
                    return {"input_ids": torch.tensor([idx])}

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                # 1) Save checkpoint with train_len=12, test_len=8, weight=3, lr=0.3, step=3, seeds=3
                m_src = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    m_src.weight.fill_(3.0)
                opt_src = torch.optim.SGD(m_src.parameters(), lr=0.3)
                ds_src = SimpleNamespace(
                    train=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(12), num_replicas=1, rank=0, seed=3
                        )
                    ),
                    test=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(8), num_replicas=1, rank=0, seed=3
                        )
                    ),
                )
                ts_src = state_mod.TrainState(
                    model=m_src, optimizer=opt_src, step=3, data_state=ds_src
                )
                ckpt_path = pathlib.Path(td) / "checkpoint.pth"
                ts_src.save_checkpoint(ckpt_path, rank=0)

                # 2) Restore into train_len=13, test_len=8: must raise ValueError WITHOUT
                #    mutating weight, lr, step, test_seed, or train_seed!
                m_dst = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    m_dst.weight.fill_(1.0)
                opt_dst = torch.optim.SGD(m_dst.parameters(), lr=0.1)
                ds_dst = SimpleNamespace(
                    train=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(13), num_replicas=1, rank=0, seed=1
                        )
                    ),
                    test=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(8), num_replicas=1, rank=0, seed=1
                        )
                    ),
                )
                ts_dst = state_mod.TrainState(
                    model=m_dst, optimizer=opt_dst, step=1, data_state=ds_dst
                )
                with self.assertRaisesRegex(ValueError, "dataset_len mismatch"):
                    ts_dst.restore_checkpoint(
                        ckpt_path, device=torch.device("cpu"), rank=0
                    )
                self.assertEqual(float(m_dst.weight[0, 0].item()), 1.0)
                self.assertEqual(float(opt_dst.param_groups[0]["lr"]), 0.1)
                self.assertEqual(ts_dst.step, 1)
                self.assertEqual(ds_dst.test.sampler.seed, 1)
                self.assertEqual(ds_dst.train.sampler.seed, 1)

                # 3) Symlinked regular checkpoint still loads cleanly!
                sym_ckpt = pathlib.Path(td) / "linked_checkpoint.pth"
                sym_ckpt.symlink_to(ckpt_path)
                m_ok = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    m_ok.weight.fill_(1.0)
                opt_ok = torch.optim.SGD(m_ok.parameters(), lr=0.1)
                ds_ok = SimpleNamespace(
                    train=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(12), num_replicas=1, rank=0, seed=1
                        )
                    ),
                    test=SimpleNamespace(
                        sampler=du_mod.StatefulDistributedSampler(
                            _SeqDS(8), num_replicas=1, rank=0, seed=1
                        )
                    ),
                )
                ts_ok = state_mod.TrainState(
                    model=m_ok, optimizer=opt_ok, step=1, data_state=ds_ok
                )
                ts_ok.restore_checkpoint(sym_ckpt, device=torch.device("cpu"), rank=0)
                self.assertEqual(float(m_ok.weight[0, 0].item()), 3.0)
                self.assertEqual(ts_ok.step, 3)

                # 4) FIFO at checkpoint path fails immediately without blocking!
                if hasattr(os, "mkfifo"):
                    import threading

                    fifo_ckpt = pathlib.Path(td) / "fifo_checkpoint.pth"
                    os.mkfifo(fifo_ckpt)
                    box: Dict[str, Any] = {}

                    def _restore_fifo() -> None:
                        try:
                            ts_ok.restore_checkpoint(
                                fifo_ckpt, device=torch.device("cpu"), rank=0
                            )
                        except BaseException as exc:
                            box["exc"] = exc

                    th = threading.Thread(target=_restore_fifo, daemon=True)
                    th.start()
                    th.join(timeout=20)
                    if th.is_alive():
                        os.close(os.open(fifo_ckpt, os.O_WRONLY | os.O_NONBLOCK))
                        th.join(timeout=20)
                        self.fail("restore_checkpoint blocked on a FIFO")
                    self.assertIsInstance(box.get("exc"), ValueError)
                    self.assertIn("regular file", str(box["exc"]))

                # 5) A dangling symlink must fail loud instead of restarting at step 1!
                dangling = pathlib.Path(td) / "dangling_checkpoint.pth"
                dangling.symlink_to(pathlib.Path(td) / "missing" / "checkpoint.pth")
                with self.assertRaisesRegex(FileNotFoundError, "missing file"):
                    ts_ok.restore_checkpoint(
                        dangling, device=torch.device("cpu"), rank=0
                    )
                self.assertEqual(ts_ok.step, 3)

    def _train_test_stubs(self) -> Dict[str, Any]:
        stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        model_stub = _make_stub_module("model")
        model_stub.Transformer = object  # type: ignore[attr-defined]
        stubs["model"] = model_stub
        if not _HAS_OMEGACONF:
            oc_stub = _make_stub_module("omegaconf", is_package=True)
            oc_stub.OmegaConf = SimpleNamespace(is_config=lambda _x: False)  # type: ignore[attr-defined]
            oc_stub.DictConfig = dict  # type: ignore[attr-defined]
            dc_stub = _make_stub_module("omegaconf.dictconfig")
            dc_stub.DictConfig = dict  # type: ignore[attr-defined]
            oc_stub.dictconfig = dc_stub  # type: ignore[attr-defined]
            stubs["omegaconf"] = oc_stub
            stubs["omegaconf.dictconfig"] = dc_stub
        if importlib.util.find_spec("tqdm") is None:
            tqdm_stub = _make_stub_module("tqdm")
            tqdm_stub.tqdm = lambda it, **_kw: it  # type: ignore[attr-defined]
            stubs["tqdm"] = tqdm_stub
        if importlib.util.find_spec("wandb") is None:
            stubs["wandb"] = _make_stub_module("wandb")
        return stubs

    def _train_test_cfg(self, td: str, opt_name: Any) -> Any:
        class _DictNS(dict):
            def __getattr__(self, item: str) -> Any:
                try:
                    return self[item]
                except KeyError as exc:
                    raise AttributeError(item) from exc

        return _DictNS(
            work_dir=td,
            compute=_DictNS(ngpus=1, nodes=1),
            logging=_DictNS(
                log_freq=1,
                log_lr_every=1,
                log_file_name="stdout.log",
                enable_wandb=False,
                entity=None,
                project="p",
                group=None,
            ),
            data=_DictNS(train="d", valid="d", cache_dir=td, num_workers=0),
            training=_DictNS(
                batch_size=2,
                snapshot=1,
                eval_freq=1,
                perplexity_freq=1,
                seed=0,
            ),
            eval=_DictNS(
                batch_size=2,
                sample_batch_size=2,
                perplexity=False,
                perplexity_batch_size=2,
            ),
            optim=_DictNS(
                optimizer=opt_name,
                lr=1e-3,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.0,
                fused=False,
                warmup=0,
                grad_clip=1.0,
                eta_min_ratio=0.1,
                n_iters=1,
                log_lr_every=1,
            ),
            flow=_DictNS(
                source_distribution="uniform",
                loss_function="cross_entropy",
                exponent=1.0,
                scheduler_type="polynomial",
                sampling_steps=2,
            ),
            model=_DictNS(
                hidden_size=16,
                cond_dim=8,
                length=4,
                n_blocks=1,
                n_heads=2,
                dropout=0.0,
                compile=False,
                time_factor=1000.0,
            ),
        )

    def test_train_rejects_unsupported_optimizer_before_logger_and_tokenizer(
        self,
    ) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            stubs = self._train_test_stubs()
            with _scoped_text_env(stubs):
                tr_mod = importlib.import_module("train")
                logger_calls: List[bool] = []
                tok_calls: List[bool] = []

                def _fail_logger(**_kw: Any) -> Any:
                    logger_calls.append(True)
                    raise AssertionError("TrainLogger must not be initialized")

                def _fail_tok(*_a: Any, **_kw: Any) -> Any:
                    tok_calls.append(True)
                    raise AssertionError("Tokenizer must not be loaded")

                cuda_devs = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(
                        tr_mod.logging, "TrainLogger", side_effect=_fail_logger
                    ),
                    patch.object(
                        tr_mod,
                        "GPT2TokenizerFast",
                        SimpleNamespace(from_pretrained=_fail_tok),
                    ),
                ):
                    for bad_opt in ("SGD", "Adam", "adamw", None, 123):
                        bad_cfg = self._train_test_cfg(td, bad_opt)
                        with self.assertRaisesRegex(
                            ValueError, "Unsupported optim.optimizer"
                        ):
                            tr_mod.run_train(rank=0, cfg=bad_cfg)
                self.assertEqual(logger_calls, [])
                self.assertEqual(tok_calls, [])

    def test_train_closes_iterators_in_finally(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            stubs = self._train_test_stubs()
            cfg = self._train_test_cfg(td, "AdamW")
            with _scoped_text_env(stubs):
                tr_mod = importlib.import_module("train")
                closed: List[str] = []

                class _TrackedIter:
                    def __init__(self, tag: str) -> None:
                        self._tag = tag

                    def close(self) -> None:
                        closed.append(self._tag)

                class _TinyMod(nn.Module):
                    def __init__(self, *_a: Any, **_kw: Any) -> None:
                        super().__init__()
                        self.w = nn.Parameter(torch.ones(2))

                class _DummyDDP(nn.Module):
                    def __init__(self, m: nn.Module, **_kw: Any) -> None:
                        super().__init__()
                        self.module = m

                class _DummyLogger:
                    def __init__(self, **_kw: Any) -> None:
                        pass

                    def info(self, *_a: Any, **_kw: Any) -> None:
                        pass

                    def log_devices(self, *_a: Any, **_kw: Any) -> None:
                        pass

                    def finish(self, **_kw: Any) -> None:
                        pass

                cuda_devs = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(tr_mod.logging, "TrainLogger", _DummyLogger),
                    patch.object(tr_mod, "Transformer", _TinyMod),
                    patch.object(tr_mod, "DDP", _DummyDDP),
                    patch.object(
                        tr_mod,
                        "GPT2TokenizerFast",
                        SimpleNamespace(
                            from_pretrained=lambda *_a, **_kw: SimpleNamespace(
                                vocab_size=16
                            )
                        ),
                    ),
                    patch.object(
                        tr_mod.data,
                        "get_data_state",
                        return_value=SimpleNamespace(
                            train=SimpleNamespace(
                                sampler=SimpleNamespace(num_replicas=1)
                            ),
                            test=SimpleNamespace(
                                sampler=SimpleNamespace(num_replicas=1)
                            ),
                        ),
                    ),
                    patch.object(
                        tr_mod.data,
                        "get_data_loaders",
                        return_value=(_TrackedIter("train"), _TrackedIter("eval")),
                    ),
                    patch.object(
                        tr_mod.training,
                        "step",
                        side_effect=RuntimeError("boom"),
                    ),
                    patch.object(tr_mod.torch.cuda, "is_available", return_value=False),
                ):
                    with self.assertRaisesRegex(RuntimeError, "boom"):
                        tr_mod.run_train(rank=0, cfg=cfg)
                self.assertEqual(closed, ["train", "eval"])


if __name__ == "__main__":
    unittest.main()
