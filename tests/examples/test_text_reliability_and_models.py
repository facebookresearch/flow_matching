# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import logging
import os
import pathlib
import subprocess
import sys
import tempfile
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
_HAS_HYDRA = importlib.util.find_spec("hydra") is not None
_HAS_EINOPS = importlib.util.find_spec("einops") is not None
_HAS_TQDM = importlib.util.find_spec("tqdm") is not None

_TEXT_ROOT_NAMES = ("data", "logic", "model", "scripts", "utils", "train", "run_train")


@contextmanager
def _scoped_text_env(stubs: Optional[Dict[str, Any]] = None) -> Iterator[None]:
    saved_path = list(sys.path)
    stub_keys = set(stubs.keys()) if stubs else set()
    saved_mods = {
        k: v
        for k, v in sys.modules.items()
        if k in _TEXT_ROOT_NAMES
        or k.startswith(tuple(f"{n}." for n in _TEXT_ROOT_NAMES))
        or k in stub_keys
    }
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    if stubs:
        sys.modules.update(stubs)
    sys.path.insert(0, _TEXT_DIR)
    try:
        yield
    finally:
        for k in list(sys.modules):
            if (
                k in _TEXT_ROOT_NAMES
                or k.startswith(tuple(f"{n}." for n in _TEXT_ROOT_NAMES))
                or k in stub_keys
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def _dummy_hf_stubs() -> Dict[str, Any]:
    ds_mod = types.ModuleType("datasets")
    ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
    ds_mod.load_dataset = lambda *a, **kw: None  # type: ignore[attr-defined]

    tf_mod = types.ModuleType("transformers")
    tf_mod.GPT2TokenizerFast = object  # type: ignore[attr-defined]
    tf_mod.GPT2LMHeadModel = object  # type: ignore[attr-defined]

    tf_tok = types.ModuleType("transformers.tokenization_utils")
    tf_tok.PreTrainedTokenizer = object  # type: ignore[attr-defined]

    stubs: Dict[str, Any] = {
        "datasets": ds_mod,
        "transformers": tf_mod,
        "transformers.tokenization_utils": tf_tok,
    }
    if not _HAS_OMEGACONF:
        oc_stub = types.ModuleType("omegaconf")
        oc_stub.__path__ = []  # type: ignore[attr-defined]
        oc_stub.OmegaConf = SimpleNamespace(is_config=lambda _x: False)  # type: ignore[attr-defined]
        oc_dc = types.ModuleType("omegaconf.dictconfig")
        oc_dc.DictConfig = dict  # type: ignore[attr-defined]
        stubs["omegaconf"] = oc_stub
        stubs["omegaconf.dictconfig"] = oc_dc
    if not _HAS_TQDM:
        tq = types.ModuleType("tqdm")
        tq.tqdm = lambda it, **kw: it  # type: ignore[attr-defined]
        stubs["tqdm"] = tq
    for mod_name, mod_obj in stubs.items():
        if getattr(mod_obj, "__spec__", None) is None:
            mod_obj.__spec__ = importlib.util.spec_from_loader(mod_name, None)
    return stubs


class TestTextReliabilityAndModels(unittest.TestCase):
    @unittest.skipUnless(_HAS_OMEGACONF and _HAS_HYDRA, "Requires omegaconf and hydra")
    def test_optim_eps_zero_hydra_escapes_struct_cfg_and_no_fresh_override_leak(
        self,
    ) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf
        stubs = {
            **_dummy_hf_stubs(),
            "wandb": types.SimpleNamespace(
                init=lambda **kw: None, finish=lambda exit_code=None: None
            ),
        }
        if not _HAS_EINOPS:
            e_stub = types.ModuleType("einops")
            e_stub.rearrange = lambda x, *a, **kw: x  # type: ignore[attr-defined]
            e_stub.repeat = lambda x, *a, **kw: x  # type: ignore[attr-defined]
            stubs["einops"] = e_stub
        if not _HAS_TQDM:
            t_stub = types.ModuleType("tqdm")
            t_stub.tqdm = lambda it, **kw: it  # type: ignore[attr-defined]
            stubs["tqdm"] = t_stub

        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            rt = importlib.import_module("run_train")
            tr = importlib.import_module("train")
            st_mod = importlib.import_module("logic.state")

            # 1) optim.eps == 0, negative eps, and FP32-underflowing eps=1e-50 are rejected everywhere.
            self.assertFalse(rt._is_valid_optim_override_value("eps", 0))
            self.assertFalse(rt._is_valid_optim_override_value("eps", 0.0))
            self.assertFalse(rt._is_valid_optim_override_value("eps", -1e-8))
            self.assertFalse(rt._is_valid_optim_override_value("eps", 1e-50))
            self.assertTrue(rt._is_valid_optim_override_value("eps", 1e-8))

            for bad_eps_v in (0.0, 1e-50):
                bad_eps_cfg = OmegaConf.create(
                    {"optim": {"beta1": 0.9, "beta2": 0.95, "eps": bad_eps_v}}
                )
                with self.assertRaisesRegex(ValueError, "optim.eps"):
                    tr._validate_and_normalize_optim_betas(bad_eps_cfg)

            # 2) _parse_resume_override_cfg unescapes Hydra strings and prevents YAML 1.1 bool coercion.
            p_esc = rt._parse_resume_override_cfg(r"logging.group=exp\=2")
            self.assertEqual(p_esc.logging.group, "exp=2")
            p_no = rt._parse_resume_override_cfg("logging.group=no")
            self.assertEqual(p_no.logging.group, "no")
            self.assertIs(type(p_no.logging.group), str)
            p_yes = rt._parse_resume_override_cfg("optim.fused=yes")
            self.assertIs(type(p_yes.optim.fused), str)
            self.assertFalse(
                rt._is_valid_optim_override_value("fused", p_yes.optim.fused)
            )

            # 3) _delete_dotted_key unescapes conditional delete values.
            del_cfg = OmegaConf.create({"logging": {"group": "exp=1"}})
            rt._delete_dotted_key(del_cfg, r"logging.group=exp\=1")
            self.assertNotIn("group", del_cfg.logging)

            # 4) _resolve_effective_optim_cfg & _apply_resume_optim_state work on child-only
            # struct DictConfig (OmegaConf.set_struct(cfg.optim, True)), and reject restored eps=0.
            ckpt_p = pathlib.Path(td) / "ckpt.pth"
            torch.save(
                {
                    "checkpoint_version": st_mod.CHECKPOINT_FORMAT_VERSION,
                    "optim_schedule": {
                        "lr": 2e-4,
                        "warmup": 10,
                        "eta_min_ratio": 0.05,
                        "n_iters": 50,
                        "grad_clip": 0.5,
                        "fused": False,
                    },
                    "optimizer": {
                        "param_groups": [
                            {
                                "lr": 2e-4,
                                "weight_decay": 0.01,
                                "eps": 0.0,
                                "betas": (0.85, 0.98),
                                "fused": False,
                            }
                        ]
                    },
                },
                ckpt_p,
            )
            cfg_s = OmegaConf.create(
                {
                    "optim": {
                        "lr": 1e-3,
                        "warmup": 0,
                        "n_iters": 10,
                        "eps": 1e-8,
                        "grad_clip": 1.0,
                    }
                }
            )
            OmegaConf.set_struct(cfg_s.optim, True)
            tr._resolve_effective_optim_cfg(cfg_s, ckpt_p)
            self.assertEqual(cfg_s.optim.eta_min_ratio, 0.05)
            self.assertEqual(cfg_s.optim.fused, False)
            self.assertEqual(cfg_s.optim.eps, 1e-8)

            # Malformed eps=None or string in checkpoint param_groups must not raise TypeError.
            for malformed_eps in (None, "bad", 1e-50):
                ckpt_mal = (
                    pathlib.Path(td) / f"ckpt_mal_{type(malformed_eps).__name__}.pth"
                )
                torch.save(
                    {
                        "checkpoint_version": st_mod.CHECKPOINT_FORMAT_VERSION,
                        "optimizer": {"param_groups": [{"eps": malformed_eps}]},
                    },
                    ckpt_mal,
                )
                cfg_mal = OmegaConf.create({"optim": {"eps": 1e-8}})
                tr._resolve_effective_optim_cfg(cfg_mal, ckpt_mal)
                self.assertEqual(cfg_mal.optim.eps, 1e-8)

            cfg_s2 = OmegaConf.create(
                {
                    "optim": {
                        "lr": 1e-3,
                        "warmup": 0,
                        "n_iters": 10,
                        "eps": 1e-8,
                        "grad_clip": 1.0,
                    }
                }
            )
            OmegaConf.set_struct(cfg_s2.optim, True)
            p_dummy = nn.Parameter(torch.ones(2))
            opt_bad_eps = torch.optim.AdamW([p_dummy], lr=1e-3, eps=1e-8)
            opt_bad_eps.param_groups[0]["eps"] = 0.0
            fake_state = SimpleNamespace(
                optim_schedule={
                    "lr": 2e-4,
                    "warmup": 5,
                    "eta_min_ratio": 0.05,
                    "n_iters": 20,
                    "grad_clip": 0.5,
                    "fused": False,
                }
            )
            with self.assertRaisesRegex(ValueError, "eps"):
                tr._apply_resume_optim_state(
                    cfg_s2,
                    fake_state,
                    opt_bad_eps,
                    [{"lr": 1e-3, "eps": 1e-8, "weight_decay": 0.0, "fused": False}],
                )
            self.assertEqual(cfg_s2.optim.eta_min_ratio, 0.05)
            self.assertEqual(cfg_s2.optim.fused, False)

            # 5) Fresh run: rejects optim.eps=0 without CLI override, rejects compute.nodes=2,
            # and does NOT leak _resume_optim_overrides into cfg on CLI optim.lr override.
            captured: List[Any] = []
            fresh_dir = pathlib.Path(td) / "fresh"
            fresh_cfg = OmegaConf.create(
                {
                    "compute": {"ngpus": 1, "nodes": 1},
                    "optim": {"lr": 1e-4, "eps": 1e-8},
                    "flow": {"exponent": 1.0},
                    "data": {"train": "wikitext103"},
                    "model": {"hidden_size": 32, "compile": False},
                }
            )
            fake_hydra = SimpleNamespace(
                mode=rt.RunMode.RUN,
                run=SimpleNamespace(dir=str(fresh_dir)),
                runtime=SimpleNamespace(output_dir=str(fresh_dir)),
                overrides=SimpleNamespace(task=["optim.lr=1e-4"]),
            )
            with (
                patch.object(rt.HydraConfig, "get", return_value=fake_hydra),
                patch.object(
                    rt,
                    "run_mp_training",
                    side_effect=lambda **kw: captured.append(kw["cfg"]),
                ),
                patch.object(rt, "_find_free_port", return_value=29500),
            ):
                rt._run_with_cfg(fresh_cfg, cli_mode=True)
            self.assertEqual(len(captured), 1)
            self.assertNotIn("_resume_optim_overrides", captured[0])

            bad_eps_fresh = OmegaConf.create(
                {
                    "compute": {"ngpus": 1, "nodes": 1},
                    "optim": {"lr": 1e-4, "eps": 0.0},
                    "flow": {"exponent": 1.0},
                    "data": {"train": "wikitext103"},
                    "model": {"hidden_size": 32, "compile": False},
                }
            )
            fake_hydra_no_ov = SimpleNamespace(
                mode=rt.RunMode.RUN,
                run=SimpleNamespace(dir=str(pathlib.Path(td) / "bad_eps")),
                runtime=SimpleNamespace(output_dir=str(pathlib.Path(td) / "bad_eps")),
                overrides=SimpleNamespace(task=[]),
            )
            with patch.object(rt.HydraConfig, "get", return_value=fake_hydra_no_ov):
                with self.assertRaisesRegex(ValueError, "optim.eps"):
                    rt._run_with_cfg(bad_eps_fresh, cli_mode=True)

            bad_nodes_dir = pathlib.Path(td) / "bad_nodes"
            fake_hydra_bad_nodes = SimpleNamespace(
                mode=rt.RunMode.RUN,
                run=SimpleNamespace(dir=str(bad_nodes_dir)),
                runtime=SimpleNamespace(output_dir=str(bad_nodes_dir)),
                overrides=SimpleNamespace(task=[]),
            )
            bad_nodes_fresh = OmegaConf.create(
                {
                    "compute": {"ngpus": 1, "nodes": 2},
                    "optim": {"lr": 1e-4, "eps": 1e-8},
                    "flow": {"exponent": 1.0},
                    "data": {"train": "wikitext103"},
                    "model": {"hidden_size": 32, "compile": False},
                }
            )
            with patch.object(rt.HydraConfig, "get", return_value=fake_hydra_bad_nodes):
                with self.assertRaisesRegex(ValueError, "compute.nodes"):
                    rt._run_with_cfg(bad_nodes_fresh, cli_mode=True)
            self.assertFalse(
                (bad_nodes_dir / "checkpoints" / "run_config.yaml").exists()
            )

            # 6) _write_text_atomic does NOT delete a pre-existing file on FileExistsError.
            target_f = pathlib.Path(td) / "run_config.yaml"
            preexisting = (
                pathlib.Path(td) / f".run_config.yaml.{os.getpid()}.aaaaaaaaaaaa.tmp"
            )
            preexisting.write_text("keep-me", encoding="utf-8")
            with patch.object(rt.secrets, "token_hex", return_value="aaaaaaaaaaaa"):
                with self.assertRaises(FileExistsError):
                    rt._write_text_atomic(target_f, "new-content")
            self.assertTrue(preexisting.exists())
            self.assertEqual(preexisting.read_text(encoding="utf-8"), "keep-me")

    def test_cross_entropy_bf16_upcast_and_state_atomic_file_exists(self) -> None:
        stubs = {
            **_dummy_hf_stubs(),
            "wandb": SimpleNamespace(
                init=lambda **kw: None, finish=lambda exit_code=None: None
            ),
        }
        with (
            _scoped_text_env(stubs),
            torch.random.fork_rng(devices=[]),
            tempfile.TemporaryDirectory() as td,
        ):
            torch.default_generator.manual_seed(0)
            tr_step = importlib.import_module("logic.training")
            flow_mod = importlib.import_module("logic.flow")
            state_mod = importlib.import_module("logic.state")

            # 1) BF16 sharp logits with CrossEntropyLoss: upcast to FP32 preserves exact
            # target gradient (without upcast, BF16 CE zeroes target gradient at logit=17, V=50257).
            vocab = 50257
            bias_param = nn.Parameter(torch.zeros(vocab, dtype=torch.bfloat16))
            with torch.no_grad():
                bias_param[0] = 17.0
            captured_grads: List[torch.Tensor] = []
            bias_param.register_hook(
                lambda g: captured_grads.append(g.detach().clone())
            )

            class _BiasLogitsModel(nn.Module):
                def __init__(self, b: nn.Parameter) -> None:
                    super().__init__()
                    self.b = b

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return self.b.view(1, 1, -1).expand(x_t.shape[0], x_t.shape[1], -1)

            m = _BiasLogitsModel(bias_param)
            opt = torch.optim.SGD([bias_param], lr=0.0)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            state = SimpleNamespace(
                model=m,
                optimizer=opt,
                step=1,
                train=lambda: None,
                eval=lambda: None,
            )
            batch = {"input_ids": torch.zeros((2, 8), dtype=torch.long)}
            path = flow_mod.get_path("polynomial", 1.0)
            src_dist = flow_mod.get_source_distribution("uniform", vocab)
            optim_params = SimpleNamespace(
                lr=0.0,
                warmup=0,
                n_iters=10,
                eta_min_ratio=0.1,
                grad_clip=100.0,
                log_lr_every=10,
            )
            logger = SimpleNamespace(log_lr=lambda *a, **kw: None)
            loss = tr_step.step(
                state=state,
                loss_fn=nn.CrossEntropyLoss(),
                path=path,
                scaler=scaler,
                iterator=iter([batch]),
                device=torch.device("cpu"),
                source_distribution=src_dist,
                logger=logger,
                training=True,
                optim_params=optim_params,
            )
            self.assertEqual(loss.dtype, torch.float32)
            self.assertEqual(len(captured_grads), 1)
            # Independent FP32 CE oracle on identical logits.
            b_ref = bias_param.detach().float().requires_grad_(True)
            logits_ref = b_ref.view(1, 1, -1).expand(2, 8, -1)
            loss_ref = nn.CrossEntropyLoss()(
                logits_ref.flatten(0, 1), torch.zeros(16, dtype=torch.long)
            )
            loss_ref.backward()
            assert b_ref.grad is not None
            g0 = captured_grads[0][0]
            self.assertLess(float(g0.item()), -1e-6)
            torch.testing.assert_close(g0.float(), b_ref.grad[0], rtol=1e-2, atol=1e-7)

            # 1b) Float64 logits are NOT downcasted (exact FP64 CE & FP64 weighted CE &
            # WrappedModel FP64), and BF16-weighted CE promotes both logits & weights cleanly.
            class _ConstFP64Model(nn.Module):
                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return torch.tensor([[[1e8 + 1.0, 1e8]]], dtype=torch.float64)

            fp64_state = SimpleNamespace(
                model=_ConstFP64Model(),
                optimizer=opt,
                step=1,
                train=lambda: None,
                eval=lambda: None,
            )
            fp64_batch = {"input_ids": torch.zeros((1, 1), dtype=torch.long)}
            src2 = flow_mod.get_source_distribution("uniform", 2)
            expected_fp64 = nn.CrossEntropyLoss(
                weight=torch.ones(2, dtype=torch.float64)
            )(
                torch.tensor([[1e8 + 1.0, 1e8]], dtype=torch.float64),
                torch.zeros(1, dtype=torch.long),
            )
            loss_fp64 = tr_step.step(
                state=fp64_state,
                loss_fn=nn.CrossEntropyLoss(weight=torch.ones(2, dtype=torch.float64)),
                path=path,
                scaler=scaler,
                iterator=iter([fp64_batch]),
                device=torch.device("cpu"),
                source_distribution=src2,
                logger=logger,
                training=False,
                optim_params=optim_params,
            )
            self.assertEqual(loss_fp64.dtype, torch.float64)
            torch.testing.assert_close(loss_fp64, expected_fp64, rtol=0.0, atol=1e-12)

            # BF16/FP16 weighted CrossEntropyLoss upcasts both logits & weight to FP32
            # (preventing zero loss/grad on sharp logits) AND preserves registered forward hooks!
            class _SharpBF16Model(nn.Module):
                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return torch.tensor([[[7.0, 0.0]]], dtype=torch.bfloat16).expand(
                        x_t.shape[0], x_t.shape[1], 2
                    )

            bf16_w_state = SimpleNamespace(
                model=_SharpBF16Model(),
                optimizer=opt,
                step=1,
                train=lambda: None,
                eval=lambda: None,
            )
            hook_calls: List[int] = []
            w_bf16 = torch.ones(2, dtype=torch.bfloat16)
            ce_bf16_w = nn.CrossEntropyLoss(weight=w_bf16)

            def _double_out_hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                hook_calls.append(1)
                return out * 2.0

            ce_bf16_w.register_forward_hook(_double_out_hook)
            base_ce_fp32 = nn.CrossEntropyLoss(
                weight=torch.ones(2, dtype=torch.float32)
            )(
                torch.tensor([[7.0, 0.0]], dtype=torch.float32).expand(16, 2),
                torch.zeros(16, dtype=torch.long),
            )
            loss_bf16_w = tr_step.step(
                state=bf16_w_state,
                loss_fn=ce_bf16_w,
                path=path,
                scaler=scaler,
                iterator=iter([{"input_ids": torch.zeros((1, 16), dtype=torch.long)}]),
                device=torch.device("cpu"),
                source_distribution=src2,
                logger=logger,
                training=False,
                optim_params=optim_params,
            )
            self.assertEqual(hook_calls, [1])
            self.assertIs(ce_bf16_w.weight, w_bf16)
            self.assertEqual(loss_bf16_w.dtype, torch.float32)
            self.assertGreater(float(loss_bf16_w.item()), 1e-3)
            torch.testing.assert_close(
                loss_bf16_w, base_ce_fp32 * 2.0, rtol=0.0, atol=1e-6
            )

            eval_mod = importlib.import_module("logic.evaluate")
            wm = eval_mod.WrappedModel(_ConstFP64Model())
            self.assertEqual(
                wm(torch.zeros((1, 1), dtype=torch.long), torch.tensor([0.5])).dtype,
                torch.float64,
            )

            # 2) TrainState.save_checkpoint does NOT delete a pre-existing file on FileExistsError.
            lin = nn.Linear(2, 2)
            fake_sampler = SimpleNamespace(state_dict=lambda: {"yielded": 0})
            st = state_mod.TrainState(
                model=lin,
                optimizer=torch.optim.SGD(lin.parameters(), lr=1e-2),
                step=1,
                data_state=SimpleNamespace(
                    train=SimpleNamespace(sampler=fake_sampler),
                    test=SimpleNamespace(sampler=fake_sampler),
                ),
                scaler=torch.amp.GradScaler("cuda", enabled=False),
            )
            ckpt_p = pathlib.Path(td) / "checkpoint.pth"
            pre = pathlib.Path(td) / f".checkpoint.pth.{os.getpid()}.bbbbbbbbbbbb.tmp"
            pre.write_bytes(b"existing-tmp")
            with patch.object(
                state_mod.secrets, "token_hex", return_value="bbbbbbbbbbbb"
            ):
                with self.assertRaises(FileExistsError):
                    st.save_checkpoint(ckpt_dir=ckpt_p, rank=0)
            self.assertTrue(pre.exists())
            self.assertEqual(pre.read_bytes(), b"existing-tmp")

    def test_logger_finish_idempotency_keyboard_interrupt_and_lc_all_c_utf8(
        self,
    ) -> None:
        finishes: List[Any] = []
        inits: List[Dict[str, Any]] = []
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = SimpleNamespace(generate_id=lambda: "id123456")  # type: ignore[attr-defined]

        def _fake_init(**kw: Any) -> Any:
            inits.append(kw)
            return SimpleNamespace(log=lambda **_: None)

        wandb_stub.init = _fake_init  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: finishes.append(exit_code)  # type: ignore[attr-defined]

        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = SimpleNamespace(is_config=lambda _x: False)  # type: ignore[attr-defined]
        stubs = {
            "wandb": wandb_stub,
            **({} if _HAS_OMEGACONF else {"omegaconf": oc_stub}),
        }
        root = logging.getLogger()
        before_handlers = list(root.handlers)
        self.addCleanup(root.setLevel, root.level)

        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            log_mod = importlib.import_module("utils.logging")
            cfg = SimpleNamespace(
                logging=SimpleNamespace(
                    log_file_name="stdout.log",
                    enable_wandb=True,
                    project="p",
                    group=None,
                    entity=None,
                ),
                _resume_optim_overrides=["lr"],
            )
            # 1) Repeated tl_a.finish() must NOT invoke wandb.finish a second time.
            tl_a = log_mod.TrainLogger(log_dir=pathlib.Path(td) / "a", rank=0, cfg=cfg)
            self.assertNotIn("_resume_optim_overrides", inits[-1]["config"])
            tl_a.finish()
            tl_b = log_mod.TrainLogger(log_dir=pathlib.Path(td) / "b", rank=0, cfg=cfg)
            tl_a.finish()
            self.assertEqual(len(finishes), 1)
            tl_b.finish(exit_code=1)
            self.assertEqual(finishes, [None, 1])

            # 2) KeyboardInterrupt during wandb.init cleans up owned root handlers.
            def _kb(**_kw):
                raise KeyboardInterrupt("ctrl-c")

            wandb_stub.init = _kb  # type: ignore[attr-defined]
            with self.assertRaises(KeyboardInterrupt):
                log_mod.TrainLogger(log_dir=pathlib.Path(td) / "c", rank=0, cfg=cfg)
            self.assertEqual([h for h in root.handlers if h not in before_handlers], [])

            # 3) UTF-8 output writing under LC_ALL=C / PYTHONUTF8=0 succeeds cleanly.
            out_dir = pathlib.Path(td) / "utf8_out"
            prior_pypath = os.environ.get("PYTHONPATH", "")
            pypath = f"{_TEXT_DIR}:{_REPO_ROOT}" + (
                f":{prior_pypath}" if prior_pypath else ""
            )
            env = {
                **os.environ,
                "LC_ALL": "C",
                "LANG": "C",
                "PYTHONUTF8": "0",
                "PYTHONPATH": pypath,
            }
            code = (
                "import pathlib, sys, types\n"
                "from types import SimpleNamespace\n"
                "import torch, torch.nn as nn\n"
                "ds = types.ModuleType('datasets'); ds.DatasetDict = dict; ds.load_dataset = lambda *a, **k: None\n"
                "tf = types.ModuleType('transformers'); tf.GPT2TokenizerFast = object; tf.GPT2LMHeadModel = object\n"
                "tft = types.ModuleType('transformers.tokenization_utils'); tft.PreTrainedTokenizer = object\n"
                "tq = types.ModuleType('tqdm'); tq.tqdm = lambda it, **k: it\n"
                "sys.modules.update({'datasets': ds, 'transformers': tf, 'transformers.tokenization_utils': tft, 'tqdm': tq})\n"
                "from logic import flow, generate\n"
                "class M(nn.Module):\n"
                "    def forward(self, x_t, time): return torch.zeros(*x_t.shape, 8)\n"
                "tok = SimpleNamespace(batch_decode=lambda s: ['caf\\xe9 \\u2603'] * s.shape[0])\n"
                "p = flow.get_path('polynomial', 1.0)\n"
                "sd = flow.get_source_distribution('uniform', 8)\n"
                f"out = pathlib.Path({str(out_dir)!r})\n"
                "generate.generate_samples(model=M(), step=0, sample_dir=out, vocab_size=8, "
                "tokenizer=tok, rank=0, device=torch.device('cpu'), path=p, source_distribution=sd, "
                "sample_batch_size=1, sequence_length=2, sampling_steps=2, verbose=False)\n"
                "txt = (out / 'iter_0' / 'sample_0.txt').read_text(encoding='utf-8')\n"
                "assert 'caf\\xe9 \\u2603' in txt, repr(txt)\n"
                "wb = types.ModuleType('wandb'); wb.init = lambda **k: None; wb.finish = lambda exit_code=None: None\n"
                "oc = types.ModuleType('omegaconf'); oc.OmegaConf = SimpleNamespace(is_config=lambda _x: False)\n"
                "sys.modules.setdefault('wandb', wb); sys.modules.setdefault('omegaconf', oc)\n"
                "from utils.logging import get_logger\n"
                "log_f = out / 'utf8.log'\n"
                "lg = get_logger(log_path=log_f, rank=0)\n"
                "lg.info('caf\\xe9 \\u2603 log line')\n"
                "for h in list(lg.handlers): h.flush(); h.close()\n"
                "assert 'caf\\xe9 \\u2603 log line' in log_f.read_text(encoding='utf-8')\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")

    def test_rotary_interleaved_partial_dim_timestep_prehooks_layernorm_and_guards(
        self,
    ) -> None:
        stubs = {**_dummy_hf_stubs()}
        if not _HAS_EINOPS:
            e_stub = types.ModuleType("einops")
            e_stub.rearrange = lambda x, *a, **kw: x  # type: ignore[attr-defined]
            e_stub.repeat = lambda x, *a, **kw: x  # type: ignore[attr-defined]
            stubs["einops"] = e_stub
        with _scoped_text_env(stubs), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            te_mod = importlib.import_module("model.timestep_embedder")
            eval_mod = importlib.import_module("logic.evaluate")
            du_mod = importlib.import_module("data.utils")
            data_mod = importlib.import_module("data.data")

            # 1) TimestepEmbedder direct load_state_dict accepts valid user migration pre-hooks
            # AND rejects legacy factor-1 checkpoints without _time_factor even when an MLP key
            # is renamed via a pre-hook.
            te = te_mod.TimestepEmbedder(
                hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
            )

            def _migrate_tf(_m, sd, prefix, *_rest):
                lk = f"{prefix}legacy_scale"
                if lk in sd:
                    sd[f"{prefix}_time_factor"] = sd.pop(lk)

            te.register_load_state_dict_pre_hook(_migrate_tf)
            sd_ok = {k: v.clone() for k, v in te.state_dict().items()}
            sd_ok["legacy_scale"] = sd_ok.pop("_time_factor")
            te.load_state_dict(sd_ok, strict=True)

            te2 = te_mod.TimestepEmbedder(
                hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
            )

            def _rename_mlp(_m, sd, prefix, *_rest):
                lk = f"{prefix}old_mlp_bias"
                if lk in sd:
                    sd[f"{prefix}mlp.2.bias"] = sd.pop(lk)

            te2.register_load_state_dict_pre_hook(_rename_mlp)
            sd_legacy_ren = {k: v.clone() for k, v in te2.state_dict().items()}
            sd_legacy_ren.pop("_time_factor")
            sd_legacy_ren["old_mlp_bias"] = sd_legacy_ren.pop("mlp.2.bias")
            with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                te2.load_state_dict(sd_legacy_ren, strict=True)

            # 2) Input guards: compute_entropy 1-D & empty (2, 0), StatefulDistributedSampler
            # non-mapping, _get_hf_dataset block_size=0.
            with self.assertRaisesRegex(ValueError, "2-D"):
                eval_mod.compute_entropy(torch.tensor([1, 2, 3]))
            with self.assertRaisesRegex(ValueError, "2-D"):
                eval_mod.compute_entropy(torch.zeros((2, 0), dtype=torch.long))
            smp = du_mod.StatefulDistributedSampler(
                [0, 1, 2, 3], num_replicas=1, rank=0, shuffle=False
            )
            with self.assertRaisesRegex(ValueError, "Invalid state_dict"):
                smp.load_state_dict(123)  # type: ignore[arg-type]
            with self.assertRaisesRegex(ValueError, "block_size"):
                data_mod._get_hf_dataset("wikitext103", "validation", block_size=0)

            if _HAS_EINOPS:
                rot_mod = importlib.import_module("model.rotary")
                tr_mod = importlib.import_module("model.transformer")

                # 3) Rotary interleaved=True matches exact adjacent-pair rotation oracle in FP64,
                # preserves vector norms, keeps unrotated tail for ro_dim < D, and rejects ro_dim > D.
                rot = rot_mod.Rotary(dim=8).double()
                x_full = torch.randn(2, 6, 4, 8, dtype=torch.float64)
                cos, sin = rot(x_full)
                out_inter = rot_mod.apply_rotary_emb_torch(
                    x_full, cos, sin, interleaved=True
                )
                c_half = cos[0, :, 0, 0, :4].unsqueeze(0).unsqueeze(2)
                s_half = sin[0, :, 0, 0, :4].unsqueeze(0).unsqueeze(2)
                x_even, x_odd = x_full[..., ::2], x_full[..., 1::2]
                exp_even = x_even * c_half - x_odd * s_half
                exp_odd = x_even * s_half + x_odd * c_half
                expected = torch.stack((exp_even, exp_odd), dim=-1).flatten(-2)
                torch.testing.assert_close(out_inter, expected, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(
                    out_inter.norm(dim=-1), x_full.norm(dim=-1), rtol=0.0, atol=1e-12
                )

                x_part = torch.randn(2, 6, 4, 16, dtype=torch.float64)
                out_part = rot_mod.apply_rotary_emb_torch(
                    x_part, cos, sin, interleaved=False
                )
                self.assertEqual(tuple(out_part.shape), (2, 6, 4, 16))
                self.assertTrue(torch.equal(out_part[..., 8:], x_part[..., 8:]))
                with self.assertRaisesRegex(ValueError, "Rotary dimension"):
                    rot_mod.apply_rotary_emb_torch(
                        torch.randn(2, 6, 4, 4, dtype=torch.float64), cos, sin
                    )

                # 4) LayerNorm preserves 2-D shape; Transformer validates n_heads/n_blocks
                # and accepts direct load_state_dict user migration pre-hooks.
                ln = tr_mod.LayerNorm(8)
                self.assertEqual(tuple(ln(torch.randn(3, 8)).shape), (3, 8))

                bad_h = SimpleNamespace(
                    hidden_size=16,
                    cond_dim=8,
                    n_heads=0,
                    n_blocks=1,
                    dropout=0.0,
                    get=lambda k, d=None: 1000.0 if k == "time_factor" else d,
                )
                with self.assertRaisesRegex(ValueError, "n_heads"):
                    tr_mod.Transformer(vocab_size=16, masked=False, config=bad_h)
                bad_b = SimpleNamespace(
                    hidden_size=16,
                    cond_dim=8,
                    n_heads=2,
                    n_blocks=-1,
                    dropout=0.0,
                    get=lambda k, d=None: 1000.0 if k == "time_factor" else d,
                )
                with self.assertRaisesRegex(ValueError, "n_blocks"):
                    tr_mod.Transformer(vocab_size=16, masked=False, config=bad_b)

                ok_cfg = SimpleNamespace(
                    hidden_size=16,
                    cond_dim=8,
                    n_heads=2,
                    n_blocks=1,
                    dropout=0.0,
                    get=lambda k, d=None: 1000.0 if k == "time_factor" else d,
                )
                tf_m = tr_mod.Transformer(vocab_size=16, masked=False, config=ok_cfg)

                def _migrate_tf_top(_m, sd, prefix, *_rest):
                    lk = f"{prefix}time_embedding.legacy_scale"
                    if lk in sd:
                        sd[f"{prefix}time_embedding._time_factor"] = sd.pop(lk)

                tf_m.register_load_state_dict_pre_hook(_migrate_tf_top)
                sd_tf = {k: v.clone() for k, v in tf_m.state_dict().items()}
                sd_tf["time_embedding.legacy_scale"] = sd_tf.pop(
                    "time_embedding._time_factor"
                )
                tf_m.load_state_dict(sd_tf, strict=True)

                # 5) Atomic preflight with time_embedding pre-hook & descendant mlp[2] pre-hook
                # across assign=False/True, direct/nested/Transformer (vocab_embed untouched).
                for assign_flag in (False, True):
                    with self.subTest(tf_atomic_assign=assign_flag):
                        tf_a = tr_mod.Transformer(
                            vocab_size=16, masked=False, config=ok_cfg
                        )
                        orig_vocab = tf_a.vocab_embed.weight.detach().clone()

                        def _te_hook(_m, sd, pfx, *_r):
                            if f"{pfx}legacy_scale" in sd:
                                sd[f"{pfx}_time_factor"] = sd.pop(f"{pfx}legacy_scale")

                        tf_a.time_embedding.register_load_state_dict_pre_hook(_te_hook)
                        sd_missing = {
                            k: (v.clone() + 1.0 if "vocab_embed" in k else v.clone())
                            for k, v in tf_a.state_dict().items()
                        }
                        sd_missing.pop("time_embedding._time_factor")
                        with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                            tf_a.load_state_dict(
                                sd_missing, strict=True, assign=assign_flag
                            )
                        self.assertTrue(
                            torch.equal(tf_a.vocab_embed.weight.detach(), orig_vocab)
                        )

                        sd_wrong = dict(sd_missing)
                        sd_wrong["time_embedding.legacy_scale"] = torch.tensor(
                            1.0, dtype=torch.float64
                        )
                        with self.assertRaisesRegex(ValueError, "time_factor"):
                            tf_a.load_state_dict(
                                sd_wrong, strict=True, assign=assign_flag
                            )
                        self.assertTrue(
                            torch.equal(tf_a.vocab_embed.weight.detach(), orig_vocab)
                        )

                        # Descendant mlp[2] pre-hook restoring old_bias -> bias on factor-1
                        # checkpoint without _time_factor fails strictly on direct, nested, and Transformer.
                        def _mlp2_hook(_m, sd, pfx, *_r):
                            if f"{pfx}old_bias" in sd:
                                sd[f"{pfx}bias"] = sd.pop(f"{pfx}old_bias")

                        te_desc = te_mod.TimestepEmbedder(
                            hidden_size=8,
                            frequency_embedding_size=16,
                            time_factor=1000.0,
                        )
                        te_desc.mlp[2].register_load_state_dict_pre_hook(_mlp2_hook)
                        sd_d = {k: v.clone() for k, v in te_desc.state_dict().items()}
                        sd_d.pop("_time_factor")
                        sd_d["mlp.2.old_bias"] = sd_d.pop("mlp.2.bias")
                        with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                            te_desc.load_state_dict(
                                sd_d, strict=True, assign=assign_flag
                            )
                        # Verify failed direct TimestepEmbedder load rolls back shifted weights atomically.
                        orig_te = {
                            k: v.detach().clone()
                            for k, v in te_desc.state_dict().items()
                        }
                        sd_shift = {
                            k: (v + 1.0 if v.is_floating_point() else v)
                            for k, v in sd_d.items()
                        }
                        with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                            te_desc.load_state_dict(
                                sd_shift, strict=True, assign=assign_flag
                            )
                        for k, v in te_desc.state_dict().items():
                            self.assertTrue(torch.equal(v, orig_te[k]), k)
                        seq_d = nn.Sequential(te_desc)
                        sd_seq = {f"0.{k}": v.clone() for k, v in sd_d.items()}
                        with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                            seq_d.load_state_dict(
                                sd_seq, strict=True, assign=assign_flag
                            )
                        tf_d = tr_mod.Transformer(
                            vocab_size=16, masked=False, config=ok_cfg
                        )
                        orig_v2 = tf_d.vocab_embed.weight.detach().clone()
                        tf_d.time_embedding.mlp[2].register_load_state_dict_pre_hook(
                            _mlp2_hook
                        )
                        sd_tfd = {
                            k: (v.clone() + 1.0 if "vocab_embed" in k else v.clone())
                            for k, v in tf_d.state_dict().items()
                        }
                        sd_tfd.pop("time_embedding._time_factor")
                        sd_tfd["time_embedding.mlp.2.old_bias"] = sd_tfd.pop(
                            "time_embedding.mlp.2.bias"
                        )
                        with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                            tf_d.load_state_dict(
                                sd_tfd, strict=True, assign=assign_flag
                            )
                        self.assertTrue(
                            torch.equal(tf_d.vocab_embed.weight.detach(), orig_v2)
                        )

                # 6) Side-effecting pre-hook (add_(1) + local_metadata['version']) on
                # TimestepEmbedder.mlp[2] & Transformer.time_embedding.mlp[2] runs EXACTLY ONCE!
                from collections import OrderedDict

                te_once = te_mod.TimestepEmbedder(
                    hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
                )
                te_vers: List[Any] = []

                def _inc_te_hook(
                    _m: Any, sd: Any, pfx: str, meta: Any, *_r: Any
                ) -> None:
                    te_vers.append(meta["version"])
                    sd[f"{pfx}bias"].add_(1.0)

                te_once.mlp[2].register_load_state_dict_pre_hook(_inc_te_hook)
                sd_te1 = OrderedDict(
                    (k, v.clone()) for k, v in te_once.state_dict().items()
                )
                sd_te1["mlp.2.bias"].zero_()
                sd_te1._metadata = {"": {"version": 1}, "mlp": {"version": 1}, "mlp.2": {"version": 1}}  # type: ignore[attr-defined]
                te_once.load_state_dict(sd_te1, strict=True)
                self.assertEqual(te_vers, [1])
                self.assertTrue(
                    torch.equal(te_once.mlp[2].bias.detach(), torch.ones(8))
                )

                tf_once = tr_mod.Transformer(vocab_size=16, masked=False, config=ok_cfg)
                tf_vers: List[Any] = []

                def _inc_tf_hook(
                    _m: Any, sd: Any, pfx: str, meta: Any, *_r: Any
                ) -> None:
                    tf_vers.append(meta["version"])
                    sd[f"{pfx}bias"].add_(1.0)

                tf_once.time_embedding.mlp[2].register_load_state_dict_pre_hook(
                    _inc_tf_hook
                )
                sd_tf1 = OrderedDict(
                    (k, v.clone()) for k, v in tf_once.state_dict().items()
                )
                sd_tf1["time_embedding.mlp.2.bias"].zero_()
                sd_tf1._metadata = {  # type: ignore[attr-defined]
                    "": {"version": 1},
                    "time_embedding": {"version": 1},
                    "time_embedding.mlp": {"version": 1},
                    "time_embedding.mlp.2": {"version": 1},
                }
                tf_once.load_state_dict(sd_tf1, strict=True)
                self.assertEqual(tf_vers, [1])
                self.assertTrue(
                    torch.equal(
                        tf_once.time_embedding.mlp[2].bias.detach(), torch.ones(8)
                    )
                )

                # 7) TimestepEmbedder constructed INSIDE torch.inference_mode() with child
                # mlp[2] pre-hook renaming old_bias -> bias rejects scale-free legacy weights
                # strictly (both direct and wrapped in nn.Sequential) and leaves 0 leaked hooks!
                with torch.inference_mode():
                    te_inf = te_mod.TimestepEmbedder(
                        hidden_size=4, frequency_embedding_size=16, time_factor=1000.0
                    )
                te_inf.mlp[2].register_load_state_dict_pre_hook(
                    lambda _m, sd, pfx, *_r: (
                        sd.__setitem__(f"{pfx}bias", sd.pop(f"{pfx}old_bias"))
                        if f"{pfx}old_bias" in sd
                        else None
                    )
                )
                sd_inf = {k: v.clone() for k, v in te_inf.state_dict().items()}
                sd_inf.pop("_time_factor")
                sd_inf["mlp.2.old_bias"] = sd_inf.pop("mlp.2.bias")
                with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                    te_inf.load_state_dict(sd_inf, strict=True)
                self.assertEqual(len(te_inf.mlp[2]._load_state_dict_pre_hooks), 1)
                seq_inf = nn.Sequential(te_inf)
                sd_seq_inf = {f"0.{k}": v.clone() for k, v in sd_inf.items()}
                with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                    seq_inf.load_state_dict(sd_seq_inf, strict=True)
                self.assertEqual(len(te_inf.mlp[2]._load_state_dict_pre_hooks), 1)

                # 8) Failed parent-mediated nn.Sequential loads leave ZERO leaked hooks
                # and keep the model 100% pickleable (both time_factor ValueError and
                # child pre-hook raising RuntimeError)!
                import pickle

                te_bad = te_mod.TimestepEmbedder(
                    hidden_size=4, frequency_embedding_size=16, time_factor=1000.0
                )
                w_bad_tf = nn.Sequential(te_bad)
                sd_w_bad = {k: v.clone() for k, v in w_bad_tf.state_dict().items()}
                sd_w_bad["0._time_factor"] = torch.tensor(1.0)
                with self.assertRaisesRegex(ValueError, "time_factor"):
                    w_bad_tf.load_state_dict(sd_w_bad)
                self.assertEqual(len(te_bad.mlp[0]._load_state_dict_pre_hooks), 0)
                self.assertEqual(len(te_bad.mlp[2]._load_state_dict_pre_hooks), 0)
                self.assertFalse(hasattr(te_bad, "_temp_obs_handles"))
                self.assertGreater(len(pickle.dumps(w_bad_tf)), 0)

                te_raise = te_mod.TimestepEmbedder(
                    hidden_size=4, frequency_embedding_size=16, time_factor=1000.0
                )
                w_raise = nn.Sequential(te_raise)

                def _boom(*_a: Any) -> None:
                    raise RuntimeError("child hook boom")

                h_boom = te_raise.mlp[2].register_load_state_dict_pre_hook(_boom)
                with self.assertRaisesRegex(RuntimeError, "child hook boom"):
                    w_raise.load_state_dict(
                        {k: v.clone() for k, v in w_raise.state_dict().items()}
                    )
                h_boom.remove()
                self.assertEqual(len(te_raise.mlp[0]._load_state_dict_pre_hooks), 0)
                self.assertEqual(len(te_raise.mlp[2]._load_state_dict_pre_hooks), 0)
                self.assertFalse(hasattr(te_raise, "_temp_obs_handles"))
                self.assertGreater(len(pickle.dumps(w_raise)), 0)

                # 9) Child module replacement inside te.mlp pre-hook on a scale-free
                # legacy checkpoint still enforces missing _time_factor under strict=True
                # across both assign=False and assign=True!
                for assign_r in (False, True):
                    te_repl = te_mod.TimestepEmbedder(
                        hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
                    )

                    def _replace_mlp2(mod: Any, sd: Any, pfx: str, *_r: Any) -> None:
                        mod[2] = nn.Linear(8, 8)
                        if f"{pfx}2.old_bias" in sd:
                            sd[f"{pfx}2.bias"] = sd.pop(f"{pfx}2.old_bias")

                    te_repl.mlp.register_load_state_dict_pre_hook(_replace_mlp2)
                    sd_repl = {k: v.clone() for k, v in te_repl.state_dict().items()}
                    sd_repl.pop("_time_factor")
                    sd_repl["mlp.2.old_bias"] = sd_repl.pop("mlp.2.bias")
                    with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                        te_repl.load_state_dict(sd_repl, strict=True, assign=assign_r)

                # 10) Root user pre-hook calling list(module.named_children()) does not
                # prematurely disarm observers before child mlp[2] migration runs!
                te_nc = te_mod.TimestepEmbedder(
                    hidden_size=8, frequency_embedding_size=16, time_factor=1000.0
                )
                te_nc.register_load_state_dict_pre_hook(
                    lambda mod, *_r: list(mod.named_children())
                )
                te_nc.mlp[2].register_load_state_dict_pre_hook(
                    lambda _m, sd, pfx, *_r: (
                        sd.__setitem__(f"{pfx}bias", sd.pop(f"{pfx}old_bias"))
                        if f"{pfx}old_bias" in sd
                        else None
                    )
                )
                sd_nc = {k: v.clone() for k, v in te_nc.state_dict().items()}
                sd_nc.pop("_time_factor")
                sd_nc["mlp.2.old_bias"] = sd_nc.pop("mlp.2.bias")
                with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                    te_nc.load_state_dict(sd_nc, strict=True)

    @unittest.skipUnless(
        _HAS_OMEGACONF and _HAS_EINOPS, "Requires omegaconf and einops"
    )
    def test_train_gradscaler_disabled_float_metrics_and_master_env_restore(
        self,
    ) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf
        stubs = {
            **_dummy_hf_stubs(),
            "wandb": SimpleNamespace(
                init=lambda **kw: None, finish=lambda exit_code=None: None
            ),
        }
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with (
            _scoped_text_env(stubs),
            torch.random.fork_rng(devices=all_cuda),
            tempfile.TemporaryDirectory() as td,
        ):
            torch.default_generator.manual_seed(0)
            tr = importlib.import_module("train")
            ev_script = importlib.import_module("scripts.eval")

            # 1) setup/run_mp_training and scripts.eval.run_mp_eval bind 127.0.0.1 and
            # restore MASTER_ADDR/MASTER_PORT in finally:.
            seen_addrs: List[str] = []

            def _fake_init_pg(*_a: Any, **_kw: Any) -> None:
                seen_addrs.append(os.environ.get("MASTER_ADDR", ""))

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MASTER_ADDR", None)
                os.environ.pop("MASTER_PORT", None)
                with (
                    patch.object(
                        tr.dist, "init_process_group", side_effect=_fake_init_pg
                    ),
                    patch.object(tr.dist, "is_initialized", return_value=False),
                    patch.object(tr.torch.cuda, "is_available", return_value=False),
                    patch.object(tr, "run_train", return_value=None),
                ):
                    tr.run_mp_training(rank=0, world_size=1, cfg=None, port=31337)
                self.assertEqual(seen_addrs, ["127.0.0.1"])
                self.assertNotIn("MASTER_ADDR", os.environ)
                self.assertNotIn("MASTER_PORT", os.environ)

                with (
                    patch.object(
                        ev_script.dist, "init_process_group", side_effect=_fake_init_pg
                    ),
                    patch.object(ev_script.dist, "is_initialized", return_value=False),
                    patch.object(
                        ev_script.torch.cuda, "is_available", return_value=False
                    ),
                    patch.object(ev_script, "run_eval", return_value=None),
                ):
                    ev_script.run_mp_eval(
                        rank=0,
                        world_size=1,
                        seed=0,
                        work_dir=td,
                        batch_size=1,
                        sampling_steps=2,
                        eval_elbo=False,
                        eval_perplexity=False,
                        elbo_data="wikitext103",
                        perplexity_n_samples=1,
                        port=31338,
                    )
                self.assertEqual(seen_addrs, ["127.0.0.1", "127.0.0.1"])
                self.assertNotIn("MASTER_ADDR", os.environ)
                self.assertNotIn("MASTER_PORT", os.environ)

                # Failed setup() must not destroy an already-initialized caller process group.
                destroyed: List[bool] = []
                with (
                    patch.object(
                        tr.dist,
                        "init_process_group",
                        side_effect=RuntimeError("rendezvous failed"),
                    ),
                    patch.object(tr.dist, "is_initialized", return_value=True),
                    patch.object(
                        tr.dist,
                        "destroy_process_group",
                        side_effect=lambda *a, **k: destroyed.append(True),
                    ),
                    patch.object(tr.torch.cuda, "is_available", return_value=False),
                ):
                    with self.assertRaisesRegex(RuntimeError, "rendezvous failed"):
                        tr.run_mp_training(rank=0, world_size=1, cfg=None, port=31339)
                self.assertEqual(destroyed, [])
                self.assertNotIn("MASTER_ADDR", os.environ)

            # TrainState warns through its module logger (logic.state), not the root logger.
            st_mod = importlib.import_module("logic.state")
            lin = nn.Linear(2, 2)
            ts = st_mod.TrainState(
                model=lin,
                optimizer=torch.optim.SGD(lin.parameters(), lr=0.1),
                step=1,
                data_state=None,
            )
            with self.assertLogs(st_mod.__name__, level="WARNING"):
                ts.restore_checkpoint(
                    ckpt_dir=pathlib.Path(td) / "missing" / "checkpoint.pth",
                    device=torch.device("cpu"),
                    rank=0,
                )

            # 2) train.run_train constructs GradScaler("cuda", enabled=False) even when
            # CUDA is available, and logs Python floats (not 0-D Tensors) to logger.log_metric.
            scaler_calls: List[bool] = []
            logged_metrics: List[Any] = []
            real_grad_scaler = torch.amp.GradScaler

            def _spy_scaler(*a: Any, **kw: Any) -> Any:
                scaler_calls.append(bool(kw.get("enabled", True)))
                return real_grad_scaler(*a, **kw)

            class _SpyLogger:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def info(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def warning(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_devices(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_lr(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_metric(
                    self, value: Any, name: str, stage: str, step: int
                ) -> None:
                    logged_metrics.append((stage, name, value))

                def finish(self, exit_code: Optional[int] = None) -> None:
                    pass

            class _DummyTok:
                vocab_size = 16

                def __len__(self) -> int:
                    return 16

            batch_data = {"input_ids": torch.zeros((2, 4), dtype=torch.long)}

            class _DummySampler:
                def state_dict(self) -> Dict[str, Any]:
                    return {"yielded": 0}

            cfg = OmegaConf.create(
                {
                    "work_dir": td,
                    "compute": {"ngpus": 1, "nodes": 1},
                    "logging": {
                        "log_file_name": "stdout.log",
                        "log_freq": 1,
                        "enable_wandb": False,
                        "project": "p",
                        "group": None,
                        "entity": None,
                    },
                    "training": {
                        "batch_size": 2,
                        "seed": 42,
                        "eval_freq": 1,
                        "perplexity_freq": 1,
                        "snapshot": 1,
                    },
                    "eval": {
                        "batch_size": 2,
                        "perplexity": False,
                        "sample_batch_size": 2,
                        "perplexity_batch_size": 2,
                    },
                    "data": {
                        "train": "dummy",
                        "valid": "dummy",
                        "cache_dir": td,
                        "num_workers": 0,
                    },
                    "model": {
                        "hidden_size": 16,
                        "cond_dim": 8,
                        "length": 4,
                        "n_blocks": 1,
                        "n_heads": 2,
                        "dropout": 0.0,
                        "compile": False,
                        "time_factor": 1000.0,
                    },
                    "flow": {
                        "source_distribution": "mask",
                        "scheduler_type": "polynomial",
                        "exponent": 1.0,
                        "loss_function": "generalized_kl",
                        "sampling_steps": 2,
                    },
                    "optim": {
                        "lr": 1e-3,
                        "beta1": 0.9,
                        "beta2": 0.95,
                        "eps": 1e-8,
                        "weight_decay": 0.0,
                        "fused": False,
                        "warmup": 0,
                        "eta_min_ratio": 0.1,
                        "n_iters": 1,
                        "grad_clip": 1.0,
                        "log_lr_every": 1,
                    },
                }
            )
            fake_ds = SimpleNamespace(
                train=SimpleNamespace(sampler=_DummySampler()),
                test=SimpleNamespace(sampler=_DummySampler()),
            )
            with (
                patch.object(tr.logging, "TrainLogger", _SpyLogger),
                patch.object(
                    tr,
                    "GPT2TokenizerFast",
                    SimpleNamespace(from_pretrained=lambda *_a, **_kw: _DummyTok()),
                ),
                patch.object(tr, "DDP", side_effect=lambda m, **_kw: m),
                patch.object(tr.torch.amp, "GradScaler", side_effect=_spy_scaler),
                patch.object(tr.data, "get_data_state", return_value=fake_ds),
                patch.object(
                    tr.data,
                    "get_data_loaders",
                    return_value=(
                        iter([batch_data]),
                        iter([batch_data]),
                    ),
                ),
                patch.object(tr, "_all_reduce_mean", side_effect=lambda x: x),
            ):
                tr.run_train(rank=0, cfg=cfg)
            self.assertEqual(scaler_calls, [False])
            self.assertGreaterEqual(len(logged_metrics), 2)
            for stage, name, val in logged_metrics:
                self.assertIs(type(val), float, f"{stage}/{name} got {type(val)}")

    def test_ddp_per_rank_rng_checkpoint_restore_and_fallbacks(self) -> None:
        """TrainState saves/restores per-rank RNG bitwise and falls back safely on legacy/mismatched checkpoints."""
        state_stubs: Dict[str, Any] = {**_dummy_hf_stubs()}
        if not _HAS_OMEGACONF:
            state_stubs["omegaconf"] = SimpleNamespace(
                DictConfig=dict, OmegaConf=SimpleNamespace()
            )
        with _scoped_text_env(state_stubs), tempfile.TemporaryDirectory() as td:
            st_mod = importlib.import_module("logic.state")
            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )

            class _Sampler:
                def __init__(self, world_size: int) -> None:
                    self.num_replicas = world_size

                def state_dict(self) -> Dict[str, Any]:
                    return {"epoch": 0, "step": 0}

                def load_state_dict(self, state: Dict[str, Any]) -> None:
                    pass

            def _make_state(world_size: int) -> Any:
                lin = nn.Linear(4, 4)
                opt = torch.optim.SGD(lin.parameters(), lr=0.1)
                ds = SimpleNamespace(
                    train=SimpleNamespace(sampler=_Sampler(world_size)),
                    test=SimpleNamespace(sampler=_Sampler(world_size)),
                )
                return st_mod.TrainState(
                    model=lin, optimizer=opt, step=4, data_state=ds
                )

            with torch.random.fork_rng(devices=cuda_devs):
                # Create distinct CPU (and CUDA when available) RNG snapshots for rank 0 and rank 1.
                torch.default_generator.manual_seed(1111)
                _ = torch.randn(7)
                r0_cpu = torch.get_rng_state().clone()
                r0_cuda = (
                    torch.cuda.get_rng_state(device=torch.device("cuda:0")).clone()
                    if cuda_devs
                    else None
                )

                torch.default_generator.manual_seed(2222)
                _ = torch.randn(13)
                r1_cpu = torch.get_rng_state().clone()
                r1_cuda = None
                if cuda_devs:
                    torch.cuda.manual_seed(2222)
                    _ = torch.randn(5, device="cuda:0")
                    r1_cuda = torch.cuda.get_rng_state(
                        device=torch.device("cuda:0")
                    ).clone()

                # Reject malformed rank_rng_states at save time before writing to disk.
                ts_save = _make_state(world_size=2)
                ckpt_per_rank = pathlib.Path(td) / "per_rank.pth"
                bad_payloads: List[Any] = [
                    "bad",
                    [{"cpu": r0_cpu, "cuda": r0_cuda}],
                    [
                        {"cpu": torch.zeros(4, dtype=torch.uint8), "cuda": r0_cuda},
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                    [
                        {"cpu": torch.zeros_like(r0_cpu), "cuda": r0_cuda},
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                    [
                        {
                            "cpu": torch.empty(
                                r0_cpu.numel(), dtype=torch.uint8, device="meta"
                            ),
                            "cuda": r0_cuda,
                        },
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                    [
                        {
                            "cpu": torch.sparse_coo_tensor(
                                torch.zeros((1, 1), dtype=torch.long),
                                torch.ones(1, dtype=torch.uint8),
                                (r0_cpu.numel(),),
                            ),
                            "cuda": r0_cuda,
                        },
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                    [
                        {
                            "cpu": torch.zeros(r0_cpu.numel(), dtype=torch.float32),
                            "cuda": r0_cuda,
                        },
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                    [
                        {"cpu": r0_cpu, "cuda": "corrupt"},
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                ]
                if cuda_devs:
                    bad_payloads.append(
                        [
                            {"cpu": r0_cpu, "cuda": r0_cuda},
                            {
                                "cpu": r1_cpu,
                                "cuda": torch.zeros(4, dtype=torch.uint8),
                            },
                        ]
                    )
                for bad_p in bad_payloads:
                    with self.assertRaisesRegex(ValueError, "rank_rng_states"):
                        ts_save.save_checkpoint(
                            ckpt_dir=ckpt_per_rank,
                            rank=0,
                            rank_rng_states=bad_p,
                        )
                    self.assertFalse(ckpt_per_rank.exists())

                ts_save.save_checkpoint(
                    ckpt_dir=ckpt_per_rank,
                    rank=0,
                    rank_rng_states=[
                        {"cpu": r0_cpu, "cuda": r0_cuda},
                        {"cpu": r1_cpu, "cuda": r1_cuda},
                    ],
                )

                # 1) Exact bitwise restore of rank 1 CPU (+ CUDA when available) RNG state!
                torch.default_generator.manual_seed(9999)
                if cuda_devs:
                    torch.cuda.manual_seed(9999)
                ts_r1 = _make_state(world_size=2)
                dev = torch.device("cuda:0") if cuda_devs else torch.device("cpu")
                ts_r1.restore_checkpoint(ckpt_dir=ckpt_per_rank, device=dev, rank=1)
                self.assertTrue(torch.equal(torch.get_rng_state(), r1_cpu))
                if cuda_devs and r1_cuda is not None:
                    self.assertTrue(
                        torch.equal(
                            torch.cuda.get_rng_state(device=dev),
                            r1_cuda,
                        )
                    )

                # 2) Fallback when len(rng_state_per_rank) != current_world_size (while
                # saved world_size mismatch still raises ValueError as before).
                ts_ws_err = _make_state(world_size=3)
                with self.assertRaisesRegex(ValueError, "world_size"):
                    ts_ws_err.restore_checkpoint(
                        ckpt_dir=ckpt_per_rank, device=torch.device("cpu"), rank=1
                    )
                raw_short = torch.load(
                    ckpt_per_rank, map_location="cpu", weights_only=True
                )
                raw_short["rng_state_per_rank"] = raw_short["rng_state_per_rank"][:1]
                ckpt_short = pathlib.Path(td) / "short_per_rank.pth"
                torch.save(raw_short, ckpt_short)
                ts_mismatch = _make_state(world_size=2)
                ts_mismatch.restore_checkpoint(
                    ckpt_dir=ckpt_short, device=torch.device("cpu"), rank=1
                )
                self.assertFalse(torch.equal(torch.get_rng_state(), r1_cpu))

                # 3) Fallback on legacy checkpoint without rng_state_per_rank key:
                # rank 0 restores saved rank-0 CPU RNG; rank 1 derives deterministic seed cleanly.
                ts_legacy_save = _make_state(world_size=2)
                torch.default_generator.manual_seed(3333)
                legacy_r0_cpu = torch.get_rng_state().clone()
                ckpt_legacy = pathlib.Path(td) / "legacy.pth"
                ts_legacy_save.save_checkpoint(ckpt_dir=ckpt_legacy, rank=0)
                torch.default_generator.manual_seed(8888)
                ts_legacy_r0 = _make_state(world_size=2)
                ts_legacy_r0.restore_checkpoint(
                    ckpt_dir=ckpt_legacy, device=torch.device("cpu"), rank=0
                )
                self.assertTrue(torch.equal(torch.get_rng_state(), legacy_r0_cpu))
                ts_legacy_r1 = _make_state(world_size=2)
                ts_legacy_r1.restore_checkpoint(
                    ckpt_dir=ckpt_legacy, device=torch.device("cpu"), rank=1
                )
                self.assertFalse(torch.equal(torch.get_rng_state(), legacy_r0_cpu))

                # 4) Out-of-bounds rank or malformed per-rank CPU/CUDA entries preflight
                # cleanly without crashing or partial CPU mutation, falling back
                # deterministically to legacy rng_state (independent of ambient seed).
                corrupt_entries: List[Dict[str, Any]] = [
                    {"cpu": "corrupt", "cuda": None},
                    {"cpu": torch.zeros(4, dtype=torch.uint8), "cuda": r1_cuda},
                    {"cpu": torch.zeros_like(r1_cpu), "cuda": r1_cuda},
                    {
                        "cpu": torch.empty(
                            r1_cpu.numel(), dtype=torch.uint8, device="meta"
                        ),
                        "cuda": r1_cuda,
                    },
                    {
                        "cpu": torch.sparse_coo_tensor(
                            torch.zeros((1, 1), dtype=torch.long),
                            torch.ones(1, dtype=torch.uint8),
                            (r1_cpu.numel(),),
                        ),
                        "cuda": r1_cuda,
                    },
                    {
                        "cpu": r1_cpu,
                        "cuda": torch.empty(16, dtype=torch.uint8, device="meta"),
                    },
                    {
                        "cpu": torch.zeros(r1_cpu.numel(), dtype=torch.float32),
                        "cuda": r1_cuda,
                    },
                    {"cpu": r1_cpu, "cuda": "corrupt_cuda"},
                ]
                if cuda_devs:
                    corrupt_entries.append(
                        {"cpu": r1_cpu, "cuda": torch.zeros(4, dtype=torch.uint8)}
                    )
                for idx_c, bad_entry in enumerate(corrupt_entries):
                    raw_ckpt = torch.load(
                        ckpt_per_rank, map_location="cpu", weights_only=True
                    )
                    raw_ckpt["rng_state_per_rank"][1] = bad_entry
                    ckpt_corrupt = pathlib.Path(td) / f"corrupt_entry_{idx_c}.pth"
                    torch.save(raw_ckpt, ckpt_corrupt)
                    seen_cpu: List[torch.Tensor] = []
                    seen_cuda: List[torch.Tensor] = []
                    for ambient in (44, 77):
                        torch.default_generator.manual_seed(ambient)
                        if cuda_devs:
                            torch.cuda.manual_seed(ambient)
                        ts_corrupt = _make_state(world_size=2)
                        ts_corrupt.restore_checkpoint(
                            ckpt_dir=ckpt_corrupt, device=dev, rank=1
                        )
                        self.assertFalse(torch.equal(torch.get_rng_state(), r1_cpu))
                        seen_cpu.append(torch.get_rng_state().clone())
                        if cuda_devs:
                            seen_cuda.append(
                                torch.cuda.get_rng_state(device=dev).clone()
                            )
                    self.assertTrue(torch.equal(seen_cpu[0], seen_cpu[1]))
                    if cuda_devs:
                        self.assertTrue(torch.equal(seen_cuda[0], seen_cuda[1]))

                ts_oob = _make_state(world_size=2)
                ts_oob.restore_checkpoint(
                    ckpt_dir=ckpt_per_rank, device=torch.device("cpu"), rank=5
                )

                # 4b) Non-contiguous valid 1-D uint8 RNG tensors restore cleanly!
                raw_nc = torch.load(
                    ckpt_per_rank, map_location="cpu", weights_only=True
                )
                raw_nc["rng_state_per_rank"][1]["cpu"] = torch.stack(
                    (r1_cpu, r1_cpu), dim=-1
                )[:, 0]
                if cuda_devs and r1_cuda is not None:
                    raw_nc["rng_state_per_rank"][1]["cuda"] = torch.stack(
                        (r1_cuda, r1_cuda), dim=-1
                    )[:, 0]
                ckpt_nc = pathlib.Path(td) / "noncontig.pth"
                torch.save(raw_nc, ckpt_nc)
                torch.default_generator.manual_seed(9999)
                if cuda_devs:
                    torch.cuda.manual_seed(9999)
                ts_nc = _make_state(world_size=2)
                ts_nc.restore_checkpoint(ckpt_dir=ckpt_nc, device=dev, rank=1)
                self.assertTrue(torch.equal(torch.get_rng_state(), r1_cpu))
                if cuda_devs and r1_cuda is not None:
                    self.assertTrue(
                        torch.equal(torch.cuda.get_rng_state(device=dev), r1_cuda)
                    )

            # 5) Real 2-rank CPU Gloo DDP periodic save -> reload -> resume bitwise parity!
            if _HAS_OMEGACONF and _HAS_EINOPS:
                import torch.multiprocessing as mp

                unint_out = pathlib.Path(td) / "ddp_unint"
                part_out = pathlib.Path(td) / "ddp_part"
                unint_out.mkdir()
                part_out.mkdir()
                mp.spawn(
                    _text_ddp_rng_worker,
                    args=(
                        2,
                        str(pathlib.Path(td) / "store_1"),
                        str(unint_out),
                        4,
                        2,
                        False,
                    ),
                    nprocs=2,
                    join=True,
                )
                mp.spawn(
                    _text_ddp_rng_worker,
                    args=(
                        2,
                        str(pathlib.Path(td) / "store_2"),
                        str(part_out),
                        4,
                        2,
                        True,
                    ),
                    nprocs=2,
                    join=True,
                )
                mp.spawn(
                    _text_ddp_rng_worker,
                    args=(
                        2,
                        str(pathlib.Path(td) / "store_3"),
                        str(part_out),
                        4,
                        2,
                        False,
                    ),
                    nprocs=2,
                    join=True,
                )
                s_full = torch.load(
                    unint_out / "checkpoints" / "checkpoint.pth",
                    map_location="cpu",
                    weights_only=True,
                )
                s_res = torch.load(
                    part_out / "checkpoints" / "checkpoint.pth",
                    map_location="cpu",
                    weights_only=True,
                )
                self.assertIn("rng_state_per_rank", s_full)
                self.assertEqual(len(s_full["rng_state_per_rank"]), 2)
                for k, v in s_full["model"].items():
                    self.assertTrue(
                        torch.equal(v, s_res["model"][k]),
                        f"2-rank DDP resumed model param {k} diverged!",
                    )
                for r in range(2):
                    self.assertTrue(
                        torch.equal(
                            s_full["rng_state_per_rank"][r]["cpu"],
                            s_res["rng_state_per_rank"][r]["cpu"],
                        ),
                        f"2-rank DDP resumed rank-{r} CPU RNG diverged!",
                    )

                # Non-periodic final save (n_iters=3, snapshot=10) also gathers per-rank RNG!
                final_out = pathlib.Path(td) / "ddp_nonperiodic_final"
                final_out.mkdir()
                mp.spawn(
                    _text_ddp_rng_worker,
                    args=(
                        2,
                        str(pathlib.Path(td) / "store_4"),
                        str(final_out),
                        3,
                        10,
                        False,
                    ),
                    nprocs=2,
                    join=True,
                )
                s_fin = torch.load(
                    final_out / "checkpoints" / "checkpoint.pth",
                    map_location="cpu",
                    weights_only=True,
                )
                self.assertEqual(s_fin["step"], 4)
                self.assertIn("rng_state_per_rank", s_fin)
                self.assertEqual(len(s_fin["rng_state_per_rank"]), 2)


def _text_ddp_rng_worker(
    rank: int,
    world_size: int,
    store_path: str,
    work_dir: str,
    n_iters: int,
    snapshot: int,
    stop_after_first_save: bool,
) -> None:
    import gc

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        worker_stubs: Dict[str, Any] = {
            **_dummy_hf_stubs(),
            "wandb": SimpleNamespace(
                init=lambda **kw: None, finish=lambda exit_code=None: None
            ),
        }
        with _scoped_text_env(worker_stubs):
            OmegaConf = importlib.import_module("omegaconf").OmegaConf

            data_mod = importlib.import_module("data.data")
            du_mod = importlib.import_module("data.utils")
            tr_mod = importlib.import_module("train")

            vocab = 32
            seq_len = 8
            cfg = OmegaConf.create(
                {
                    "work_dir": work_dir,
                    "compute": {"ngpus": world_size, "nodes": 1},
                    "logging": {
                        "log_freq": 100,
                        "log_lr_every": 100,
                        "log_file_name": "stdout.log",
                        "enable_wandb": False,
                        "entity": None,
                        "project": "test",
                        "group": None,
                    },
                    "data": {
                        "train": "wikitext103",
                        "valid": "wikitext103",
                        "cache_dir": work_dir,
                        "num_workers": 0,
                    },
                    "training": {
                        "batch_size": 4,
                        "snapshot": snapshot,
                        "eval_freq": 100,
                        "perplexity_freq": 100,
                        "seed": 42,
                    },
                    "eval": {
                        "batch_size": 4,
                        "sample_batch_size": 2,
                        "perplexity": False,
                        "perplexity_batch_size": 2,
                    },
                    "optim": {
                        "lr": 1e-3,
                        "beta1": 0.9,
                        "beta2": 0.95,
                        "eps": 1e-8,
                        "weight_decay": 0.0,
                        "fused": False,
                        "warmup": 0,
                        "grad_clip": 1.0,
                        "eta_min_ratio": 0.1,
                        "n_iters": n_iters,
                        "log_lr_every": 100,
                    },
                    "flow": {
                        "source_distribution": "mask",
                        "loss_function": "generalized_kl",
                        "exponent": 1.0,
                        "scheduler_type": "polynomial",
                        "sampling_steps": 4,
                    },
                    "model": {
                        "hidden_size": 32,
                        "cond_dim": 16,
                        "length": seq_len,
                        "n_blocks": 1,
                        "n_heads": 2,
                        "dropout": 0.0,
                        "compile": False,
                        "time_factor": 1000.0,
                    },
                }
            )
            data_gen = torch.Generator().manual_seed(777)
            items = [
                {"input_ids": torch.randint(0, vocab, (seq_len,), generator=data_gen)}
                for _ in range(16)
            ]

            class _DS(torch.utils.data.Dataset):
                def __len__(self) -> int:
                    return len(items)

                def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
                    return items[idx]

            ds_obj = _DS()
            tr_sampler = du_mod.StatefulDistributedSampler(
                dataset=ds_obj, num_replicas=world_size, rank=rank, seed=42
            )
            te_sampler = du_mod.StatefulDistributedSampler(
                dataset=ds_obj, num_replicas=world_size, rank=rank, seed=42
            )
            data_state = data_mod.DataState(
                train=data_mod.Dataset(dataset=ds_obj, sampler=tr_sampler),
                test=data_mod.Dataset(dataset=ds_obj, sampler=te_sampler),
            )

            class _Tok:
                vocab_size = vocab

            class _QuietLogger:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def info(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def warning(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_devices(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_lr(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_metric(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def finish(self, *_a: Any, **_kw: Any) -> None:
                    pass

            class _StopAfterSnapshot(RuntimeError):
                pass

            orig_save = tr_mod.TrainState.save_checkpoint

            def _save_and_maybe_stop(self_ts: Any, *a: Any, **kw: Any) -> Any:
                out = orig_save(self_ts, *a, **kw)
                if stop_after_first_save:
                    dist.barrier()
                    raise _StopAfterSnapshot("simulated kill after step-2 snapshot")
                return out

            with (
                patch.object(tr_mod.torch.cuda, "is_available", return_value=False),
                patch.object(tr_mod.logging, "TrainLogger", _QuietLogger),
                patch.object(
                    tr_mod,
                    "GPT2TokenizerFast",
                    SimpleNamespace(from_pretrained=lambda *_a, **_kw: _Tok()),
                ),
                patch.object(tr_mod.data, "get_data_state", return_value=data_state),
                patch.object(
                    tr_mod.TrainState, "save_checkpoint", _save_and_maybe_stop
                ),
            ):
                try:
                    tr_mod.run_train(rank=rank, cfg=cfg)
                except _StopAfterSnapshot:
                    pass
            gc.collect()
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
