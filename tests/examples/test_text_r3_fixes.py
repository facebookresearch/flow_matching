# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import io
import logging
import os
import pathlib
import socket
import sys
import tempfile
import time
import types
import unittest
from contextlib import contextmanager, redirect_stderr
from types import SimpleNamespace
from typing import Any, Iterator, List
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None
_HAS_HYDRA = importlib.util.find_spec("hydra") is not None
_HAS_EINOPS = importlib.util.find_spec("einops") is not None
_HAS_TQDM = importlib.util.find_spec("tqdm") is not None
_HAS_WANDB = importlib.util.find_spec("wandb") is not None


@contextmanager
def _scoped_text_env(extra_stubs: dict | None = None) -> Iterator[None]:
    added = _TEXT_DIR not in sys.path
    if added:
        sys.path.insert(0, _TEXT_DIR)
    top_names = ("data", "logic", "model", "scripts", "utils", "train", "run_train")
    prefixes = tuple(f"{n}." for n in top_names)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
    saved_stubs = {}
    if extra_stubs:
        for k, v in extra_stubs.items():
            saved_stubs[k] = sys.modules.get(k)
            sys.modules[k] = v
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
        for k, orig in saved_stubs.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig
        if added and _TEXT_DIR in sys.path:
            sys.path.remove(_TEXT_DIR)


def _dummy_hf_stubs() -> dict:
    ds_mod = types.ModuleType("datasets")
    ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
    ds_mod.load_dataset = lambda *a, **kw: None  # type: ignore[attr-defined]

    tf_mod = types.ModuleType("transformers")
    tf_mod.GPT2TokenizerFast = object  # type: ignore[attr-defined]
    tf_mod.GPT2LMHeadModel = object  # type: ignore[attr-defined]

    tf_tok = types.ModuleType("transformers.tokenization_utils")
    tf_tok.PreTrainedTokenizer = object  # type: ignore[attr-defined]

    return {
        "datasets": ds_mod,
        "transformers": tf_mod,
        "transformers.tokenization_utils": tf_tok,
    }


class TestTextR3Fixes(unittest.TestCase):
    def test_wandb_032_runid_fallback_cleanup_rank_silence_and_step0(self) -> None:
        # Simulate wandb 0.32 where wandb.util has NO generate_id attribute.
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = types.ModuleType("wandb.util")  # type: ignore[attr-defined]
        sdk_mod = types.ModuleType("wandb.sdk")
        lib_mod = types.ModuleType("wandb.sdk.lib")
        runid_mod = types.ModuleType("wandb.sdk.lib.runid")
        runid_mod.generate_id = lambda: "sdk032id"  # type: ignore[attr-defined]

        inits: List[dict] = []
        finish_exit_codes: List[Any] = []

        def _fake_init(**kw):
            inits.append(kw)
            return SimpleNamespace(log=lambda **_: None)

        wandb_stub.init = _fake_init  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: finish_exit_codes.append(exit_code)  # type: ignore[attr-defined]

        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = SimpleNamespace(is_config=lambda _x: False)  # type: ignore[attr-defined]
        oc_stub.DictConfig = dict  # type: ignore[attr-defined]

        stubs = {
            "wandb": wandb_stub,
            "wandb.util": wandb_stub.util,
            "wandb.sdk": sdk_mod,
            "wandb.sdk.lib": lib_mod,
            "wandb.sdk.lib.runid": runid_mod,
            **({} if _HAS_OMEGACONF else {"omegaconf": oc_stub}),
        }
        root = logging.getLogger()
        before_handlers = list(root.handlers)
        self.addCleanup(root.setLevel, root.level)

        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            log_mod = importlib.import_module("utils.logging")
            cfg = SimpleNamespace(
                logging=SimpleNamespace(
                    log_file_name="sub/stdout.log",
                    enable_wandb=True,
                    project="p",
                    group=None,
                    entity=None,
                )
            )
            # 1) Nonexistent subdir + wandb 0.32 sdk runid fallback + step=0 prefix.
            nested_dir = pathlib.Path(td) / "fresh_run"
            tl = log_mod.TrainLogger(log_dir=nested_dir, rank=0, cfg=cfg)
            try:
                self.assertEqual(inits[-1]["id"], "sdk032id")
                self.assertEqual(
                    (nested_dir / "wandb_run.id").read_text(encoding="utf-8"),
                    "sdk032id",
                )
                tl.info("hello at zero", step=0)
            finally:
                tl.finish()
            log_text = (nested_dir / "sub" / "stdout.log").read_text(encoding="utf-8")
            self.assertIn("[0] hello at zero", log_text)

            # 2) Trailing newline / whitespace-only wandb_run.id is stripped or regenerated.
            (nested_dir / "wandb_run.id").write_text("  abc999  \n", encoding="utf-8")
            tl2 = log_mod.TrainLogger(log_dir=nested_dir, rank=0, cfg=cfg)
            tl2.finish()
            self.assertEqual(inits[-1]["id"], "abc999")

            (nested_dir / "wandb_run.id").write_text("   \n", encoding="utf-8")
            tl3 = log_mod.TrainLogger(log_dir=nested_dir, rank=0, cfg=cfg)
            tl3.finish(exit_code=1)
            self.assertEqual(inits[-1]["id"], "sdk032id")
            self.assertEqual(finish_exit_codes[-1], 1)

            # 3) Failed wandb.init closes and removes owned root handlers (no FD leak).
            def _boom(**_kw):
                raise RuntimeError("wandb-init-boom")

            wandb_stub.init = _boom  # type: ignore[attr-defined]
            with self.assertRaisesRegex(RuntimeError, "wandb-init-boom"):
                log_mod.TrainLogger(log_dir=nested_dir, rank=0, cfg=cfg)
            leaked = [h for h in root.handlers if h not in before_handlers]
            self.assertEqual(leaked, [])

            # 4) rank != 0 uses a private unregistered logger: silent on stderr AND
            # never mutates or emits to a caller-owned logging.getLogger("dummy").
            caller_dummy = logging.getLogger("dummy")
            dummy_buf = io.StringIO()
            caller_handler = logging.StreamHandler(dummy_buf)
            caller_dummy.addHandler(caller_handler)
            prev_dummy_prop = caller_dummy.propagate
            try:
                buf = io.StringIO()
                with redirect_stderr(buf):
                    r1 = log_mod.TrainLogger(log_dir=nested_dir, rank=1, cfg=cfg)
                    r1.warning("rank1-warning")
                    r1.info("rank1-info", step=0)
                    r1.finish()
                self.assertEqual(buf.getvalue(), "")
                self.assertEqual(dummy_buf.getvalue(), "")
                self.assertEqual(caller_dummy.propagate, prev_dummy_prop)
            finally:
                caller_dummy.removeHandler(caller_handler)
                caller_handler.close()

            # 5) _to_plain_container handles cyclic objects without RecursionError.
            cyc: dict[str, Any] = {}
            cyc["self"] = cyc
            plain = log_mod._to_plain_container(cyc)
            self.assertEqual(plain["self"], "<cycle>")
            if _HAS_OMEGACONF:
                OmegaConf = importlib.import_module("omegaconf").OmegaConf
                nested = SimpleNamespace(cfg=OmegaConf.create({"a": 1}))
                self.assertEqual(log_mod._to_plain_container(nested), {"cfg": {"a": 1}})

        # 6) When real wandb is installed, verify offline run_id generation & relaunch reuse
        # without adding a separate skipUnless test (zero-skip CI lanes do not install wandb).
        if _HAS_WANDB and _HAS_OMEGACONF:
            OmegaConf = importlib.import_module("omegaconf").OmegaConf
            with (
                _scoped_text_env(),
                tempfile.TemporaryDirectory() as td_real,
                patch.dict(os.environ, {"WANDB_MODE": "offline"}, clear=False),
            ):
                log_mod = importlib.import_module("utils.logging")
                real_cfg = OmegaConf.create(
                    {
                        "logging": {
                            "log_file_name": "stdout.log",
                            "enable_wandb": True,
                            "project": "fm-test",
                            "group": None,
                            "entity": None,
                        }
                    }
                )
                tl1 = log_mod.TrainLogger(log_dir=td_real, rank=0, cfg=real_cfg)
                try:
                    id1 = (pathlib.Path(td_real) / "wandb_run.id").read_text(
                        encoding="utf-8"
                    )
                    self.assertTrue(len(id1) >= 8 and id1 == id1.strip())
                finally:
                    tl1.finish()
                tl2 = log_mod.TrainLogger(log_dir=td_real, rank=0, cfg=real_cfg)
                try:
                    id2 = (pathlib.Path(td_real) / "wandb_run.id").read_text(
                        encoding="utf-8"
                    )
                    self.assertEqual(id1, id2)
                finally:
                    tl2.finish(exit_code=1)
                self.assertEqual(
                    [h for h in root.handlers if h not in before_handlers], []
                )

    def test_run_eval_dynamic_port_sampling_steps_and_repeated_multigpu(self) -> None:
        recorded: List[dict] = []
        spawn_calls: List[tuple] = []

        eval_stub = types.ModuleType("scripts.eval")
        eval_stub.run_mp_eval = lambda **kw: recorded.append(kw)  # type: ignore[attr-defined]
        stubs = {**_dummy_hf_stubs(), "scripts.eval": eval_stub}

        with _scoped_text_env(stubs):
            run_eval = importlib.import_module("scripts.run_eval")
            dist_utils = importlib.import_module("utils.dist_utils")

            # Verify find_free_port picks a usable free port (avoiding an ephemeral
            # busy listener without touching hardcoded port 12346) and run_eval forwards it.
            busy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            busy_sock.bind(("127.0.0.1", 0))
            busy_sock.listen(1)
            busy_port = int(busy_sock.getsockname()[1])
            try:
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("MASTER_PORT", None)
                    free_port = dist_utils.find_free_port()
                self.assertNotEqual(free_port, busy_port)
                self.assertTrue(1 <= free_port <= 65535)

                with (
                    patch.dict(os.environ, {}, clear=False),
                    patch.object(run_eval, "find_free_port", return_value=31789),
                ):
                    os.environ.pop("MASTER_PORT", None)
                    run_eval.main(
                        argparse.Namespace(
                            work_dir="/tmp/unused",
                            seed=42,
                            batch_size=2,
                            ngpus=1,
                            eval_elbo=False,
                            eval_perplexity=False,
                            sampling_steps=4,
                            perplexity_n_samples=2,
                            elbo_data="wikitext103",
                        )
                    )
                self.assertEqual(recorded[-1]["port"], 31789)

                with patch.dict(os.environ, {"MASTER_PORT": "29431"}):
                    run_eval.main(
                        argparse.Namespace(
                            work_dir="/tmp/unused",
                            seed=42,
                            batch_size=2,
                            ngpus=1,
                            eval_elbo=False,
                            eval_perplexity=False,
                            sampling_steps=4,
                            perplexity_n_samples=2,
                            elbo_data="wikitext103",
                        )
                    )
                self.assertEqual(recorded[-1]["port"], 29431)
            finally:
                busy_sock.close()

            # Invalid sampling_steps fails fast.
            for bad_steps in (0, -3, True):
                with self.assertRaisesRegex(ValueError, "sampling_steps"):
                    run_eval.main(
                        argparse.Namespace(
                            work_dir="/tmp/unused",
                            seed=42,
                            batch_size=2,
                            ngpus=1,
                            eval_elbo=False,
                            eval_perplexity=True,
                            sampling_steps=bad_steps,
                            perplexity_n_samples=2,
                            elbo_data="wikitext103",
                        )
                    )

            # Repeated ngpus=2 calls must succeed AND never overwrite the process-wide start method.
            start_method_before = run_eval.mp.get_start_method(allow_none=True)
            with patch.object(
                run_eval.mp,
                "spawn",
                side_effect=lambda fn, args, nprocs, join: spawn_calls.append(
                    (nprocs, args[-1])
                ),
            ):
                for _ in range(2):
                    run_eval.main(
                        argparse.Namespace(
                            work_dir="/tmp/unused",
                            seed=42,
                            batch_size=4,
                            ngpus=2,
                            eval_elbo=False,
                            eval_perplexity=False,
                            sampling_steps=4,
                            perplexity_n_samples=4,
                            elbo_data="wikitext103",
                        )
                    )
            self.assertEqual(len(spawn_calls), 2)
            self.assertEqual(
                run_eval.mp.get_start_method(allow_none=True), start_method_before
            )

    @unittest.skipUnless(_HAS_OMEGACONF and _HAS_HYDRA, "Requires omegaconf and hydra")
    def test_run_train_rejects_nonpositive_ngpus_null_load_dir_and_null_optim(
        self,
    ) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf
        train_stub = types.ModuleType("train")
        train_stub.run_mp_training = lambda *a, **kw: None  # type: ignore[attr-defined]
        stubs = {**_dummy_hf_stubs(), "train": train_stub}

        with _scoped_text_env(stubs), tempfile.TemporaryDirectory() as td:
            rt = importlib.import_module("run_train")
            fake_hc = SimpleNamespace(
                get=lambda: SimpleNamespace(
                    mode="RUN",
                    run=SimpleNamespace(dir=td),
                    overrides=SimpleNamespace(task=[]),
                )
            )
            with (
                patch.object(rt, "HydraConfig", fake_hc),
                patch.object(rt, "RunMode", SimpleNamespace(RUN="RUN")),
            ):
                base_optim = {
                    "lr": 1e-3,
                    "beta1": 0.9,
                    "beta2": 0.95,
                    "eps": 1e-8,
                    "weight_decay": 0.0,
                    "fused": False,
                    "warmup": 0,
                    "eta_min_ratio": 0.1,
                    "n_iters": 10,
                    "grad_clip": 1.0,
                }
                for bad_ngpus in (0, -1, True):
                    with self.assertRaisesRegex(ValueError, "compute.ngpus"):
                        rt.main(
                            OmegaConf.create(
                                {"compute": {"ngpus": bad_ngpus}, "optim": base_optim}
                            )
                        )
                self.assertFalse(
                    (pathlib.Path(td) / "checkpoints" / "run_config.yaml").exists()
                )

                with self.assertRaisesRegex(ValueError, "load_dir"):
                    rt.main(
                        OmegaConf.create(
                            {
                                "load_dir": None,
                                "compute": {"ngpus": 1},
                                "optim": base_optim,
                            }
                        )
                    )

                with self.assertRaisesRegex(ValueError, "cfg.optim"):
                    rt.main(OmegaConf.create({"compute": {"ngpus": 1}, "optim": None}))

                # Repeated ngpus=2 calls (e.g. Hydra --multirun) succeed cleanly.
                spawns: List[int] = []
                with patch.object(
                    rt.mp,
                    "spawn",
                    side_effect=lambda fn, args, nprocs, join: spawns.append(nprocs),
                ):
                    for _ in range(2):
                        rt.main(
                            OmegaConf.create(
                                {"compute": {"ngpus": 2}, "optim": base_optim}
                            )
                        )
                self.assertEqual(spawns, [2, 2])

    def test_training_step_avoids_singular_t0_with_sublinear_exponent(self) -> None:
        oc_dict_stub = types.ModuleType("omegaconf.dictconfig")
        oc_dict_stub.DictConfig = dict  # type: ignore[attr-defined]
        log_stub = types.ModuleType("utils.logging")
        log_stub.TrainLogger = object  # type: ignore[attr-defined]
        data_stub = types.ModuleType("data")
        data_stub.DataState = object  # type: ignore[attr-defined]
        stubs = {
            **_dummy_hf_stubs(),
            "utils.logging": log_stub,
            "data": data_stub,
            **({} if _HAS_OMEGACONF else {"omegaconf.dictconfig": oc_dict_stub}),
        }
        with _scoped_text_env(stubs), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            flow_mod = importlib.import_module("logic.flow")
            training_mod = importlib.import_module("logic.training")
            state_mod = importlib.import_module("logic.state")

            class _TinyModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.emb = nn.Embedding(9, 8)
                    self.head = nn.Linear(8, 9)

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return self.head(self.emb(x_t)) + time[:, None, None] * 0.0

            model = _TinyModel()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            smp = SimpleNamespace(
                num_replicas=1, state_dict=lambda: {"yielded": 0, "epoch": 0}
            )
            ts = state_mod.TrainState(
                model=model,
                optimizer=opt,
                step=1,
                data_state=SimpleNamespace(
                    train=SimpleNamespace(sampler=smp),
                    test=SimpleNamespace(sampler=smp),
                ),
            )
            path = flow_mod.get_path("polynomial", exponent=0.5)
            loss_fn = flow_mod.get_loss_function("generalized_kl", path=path)
            src = flow_mod.get_source_distribution("mask", vocab_size=8)
            optim_params = SimpleNamespace(
                lr=1e-2,
                warmup=0,
                n_iters=10,
                eta_min_ratio=0.1,
                log_lr_every=1,
                grad_clip=1.0,
            )
            logger = SimpleNamespace(log_lr=lambda **_: None)
            batch_iter = iter([{"input_ids": torch.randint(0, 8, (2, 4))}])

            # Force torch.rand == 0.0 (exact lower endpoint): previously produced
            # d_alpha_t(0) = inf and turned every model parameter into NaN.
            with patch.object(
                torch, "rand", side_effect=lambda *sz, **kw: torch.zeros(*sz, **kw)
            ):
                loss = training_mod.step(
                    state=ts,
                    loss_fn=loss_fn,
                    path=path,
                    scaler=scaler,
                    iterator=batch_iter,
                    device=torch.device("cpu"),
                    source_distribution=src,
                    logger=logger,
                    training=True,
                    optim_params=optim_params,
                    time_epsilon=1e-3,
                )
            self.assertTrue(bool(torch.isfinite(loss)))
            for p in model.parameters():
                self.assertTrue(bool(torch.isfinite(p).all()))

            # Small positive draw below time_epsilon (e.g. 5e-4 < 1e-3) must be
            # preserved verbatim (not truncated to [time_epsilon, 1 - time_epsilon)).
            seen_t: List[torch.Tensor] = []
            orig_fwd = model.forward

            def _record_t(x_t, time):
                seen_t.append(time.detach().clone())
                return orig_fwd(x_t, time)

            with (
                patch.object(model, "forward", side_effect=_record_t),
                patch.object(
                    torch,
                    "rand",
                    side_effect=lambda *sz, **kw: torch.zeros(*sz, **kw).fill_(5e-4),
                ),
            ):
                _ = training_mod.step(
                    state=ts,
                    loss_fn=loss_fn,
                    path=path,
                    scaler=scaler,
                    iterator=iter([{"input_ids": torch.randint(0, 8, (2, 4))}]),
                    device=torch.device("cpu"),
                    source_distribution=src,
                    logger=logger,
                    training=False,
                    time_epsilon=1e-3,
                )
            torch.testing.assert_close(
                seen_t[-1],
                torch.full((2,), 5e-4 * (1.0 - 1e-3)),
                rtol=0.0,
                atol=1e-7,
            )

            # python -O guards: missing optim_params and path=None raise ValueError.
            with self.assertRaises(ValueError):
                training_mod.step(
                    state=ts,
                    loss_fn=loss_fn,
                    path=path,
                    scaler=scaler,
                    iterator=iter([]),
                    device=torch.device("cpu"),
                    source_distribution=src,
                    logger=logger,
                    training=True,
                    optim_params=None,
                )
            with self.assertRaises(ValueError):
                flow_mod.get_loss_function("generalized_kl", path=None)

            # Large mask_token (> 2**24) and narrow int16 tensor_like stay exact.
            big_mask = flow_mod.MaskedSourceDistribution(16_777_217)
            self.assertEqual(
                big_mask.sample((2,), torch.device("cpu")).tolist(),
                [16_777_217, 16_777_217],
            )
            int16_like = torch.zeros((2, 4), dtype=torch.int16)
            m_sample = flow_mod.MaskedSourceDistribution(50257).sample_like(int16_like)
            self.assertEqual(m_sample.dtype, torch.long)
            self.assertTrue(bool((m_sample == 50257).all()))
            u_sample = flow_mod.UniformSourceDistribution(50257).sample_like(int16_like)
            self.assertEqual(u_sample.dtype, torch.long)

    def test_generate_evaluate_mask_logit_and_boundary_guards(self) -> None:
        tqdm_stub = types.ModuleType("tqdm")
        tqdm_stub.tqdm = lambda it, **kw: it  # type: ignore[attr-defined]
        stubs = {
            **_dummy_hf_stubs(),
            **({} if _HAS_TQDM else {"tqdm": tqdm_stub}),
        }
        with _scoped_text_env(stubs), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(13)
            flow_mod = importlib.import_module("logic.flow")
            gen_mod = importlib.import_module("logic.generate")
            eval_mod = importlib.import_module("logic.evaluate")

            class _ZeroLogits(nn.Module):
                def __init__(self, out_dim: int) -> None:
                    super().__init__()
                    self.out_dim = out_dim

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return torch.zeros(*x_t.shape, self.out_dim, device=x_t.device)

            tok = SimpleNamespace(batch_decode=lambda s: ["x"] * s.shape[0])
            path = flow_mod.get_path("polynomial", 1.0)
            u_src = flow_mod.get_source_distribution("uniform", 16)

            # Float64 vs float32 boundary near 1/sampling_steps must not raise AssertionError.
            s = gen_mod.generate_samples(
                model=_ZeroLogits(16),
                step=0,
                vocab_size=16,
                tokenizer=tok,
                rank=0,
                device=torch.device("cpu"),
                path=path,
                source_distribution=u_src,
                sample_batch_size=2,
                sequence_length=4,
                sampling_steps=2,
                time_epsilon=0.5 - 1e-9,
                verbose=False,
            )
            self.assertEqual(tuple(s.shape), (2, 4))

            for bad_eps in (-0.1, 1.0, float("nan"), True):
                with self.assertRaisesRegex(ValueError, "time_epsilon"):
                    gen_mod.generate_samples(
                        model=_ZeroLogits(16),
                        step=0,
                        vocab_size=16,
                        tokenizer=tok,
                        rank=0,
                        device=torch.device("cpu"),
                        path=path,
                        source_distribution=u_src,
                        sample_batch_size=2,
                        sequence_length=4,
                        sampling_steps=2,
                        time_epsilon=bad_eps,
                        verbose=False,
                    )

            # evaluate.WrappedModel masks [MASK] logit so a model predicting x_t when
            # unmasked and uniform valid tokens (+ arbitrary mask logit) when masked
            # matches the exact closed-form oracle sum((x_t == mask) / (1 - t)) * log(V).
            import math

            recorded_draws: List[tuple] = []

            class _MaskedOracleModel(nn.Module):
                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    recorded_draws.append((x_t.detach().clone(), time.detach().clone()))
                    logits = torch.zeros(*x_t.shape, 17, device=x_t.device)
                    # Unmasked positions put full confidence on x_t; masked positions
                    # carry a large raw logit on [MASK] that WrappedModel must zero out.
                    unmasked = x_t != 16
                    if bool(unmasked.any()):
                        logits[unmasked] = -1e4
                        logits[unmasked, x_t[unmasked]] = 1e4
                    logits[..., 16] = 10.0
                    return logits

            m_src = flow_mod.get_source_distribution("mask", 16)
            dl = [{"input_ids": torch.randint(0, 16, (4, 8))}]
            elbo, nel = eval_mod.estimate_likelihood(
                model=_MaskedOracleModel(),
                dataloader=dl,
                source_distribution=m_src,
                path=path,
                n_discretization=4,
                device=torch.device("cpu"),
                epsilon=1e-3,
            )
            oracle_sum = 0.0
            for x_t_draw, t_draw in recorded_draws:
                is_mask = (x_t_draw == 16).double()
                inv_1_minus_t = 1.0 / (1.0 - t_draw.double()).unsqueeze(-1)
                oracle_sum += float(
                    (is_mask * inv_1_minus_t * math.log(16)).sum().item()
                )
            self.assertAlmostEqual(
                float(elbo.item()), oracle_sum, delta=1e-4 * max(1.0, oracle_sum)
            )
            self.assertEqual(int(nel.item()), 4 * 8 * 4)

            # compute_perplexity rejects seq_len < 2; estimate_likelihood rejects bad n_discretization/epsilon.
            with self.assertRaisesRegex(ValueError, "sequence length >= 2"):
                eval_mod.compute_perplexity(torch.tensor([[3], [5]]), 2)
            for bad_nd in (0, -1, True):
                with self.assertRaisesRegex(ValueError, "n_discretization"):
                    eval_mod.estimate_likelihood(
                        _ZeroLogits(16), dl, u_src, path, bad_nd, torch.device("cpu")
                    )
            for bad_eps in (-0.1, 1.0, float("nan")):
                with self.assertRaisesRegex(ValueError, "epsilon"):
                    eval_mod.estimate_likelihood(
                        _ZeroLogits(16),
                        dl,
                        u_src,
                        path,
                        4,
                        torch.device("cpu"),
                        epsilon=bad_eps,
                    )

    def test_data_empty_split_extra_columns_cycle_loader_and_seed(self) -> None:
        class _MiniDS:
            def __init__(self, cols: dict) -> None:
                self._cols = {k: list(v) for k, v in cols.items()}
                self.features = {k: None for k in self._cols}

            def __len__(self) -> int:
                return len(next(iter(self._cols.values()))) if self._cols else 0

            def __getitem__(self, idx: int) -> dict:
                return {k: v[idx] for k, v in self._cols.items()}

            def map(self, fn, **kw):
                out = fn(dict(self._cols))
                merged = dict(self._cols)
                merged.update(out)
                return _MiniDS(merged)

            def remove_columns(self, cols):
                if isinstance(cols, str):
                    cols = [cols]
                d = {k: v for k, v in self._cols.items() if k not in cols}
                return _MiniDS(d)

            def with_format(self, _fmt):
                return self

        class _Tok:
            eos_token = "<eos>"

            def encode(self, _s):
                return [0]

            def __call__(self, texts, return_attention_mask=False):
                return {"input_ids": [[1, 2, 3, 4] for _ in texts]}

        ds_mod = types.ModuleType("datasets")
        ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
        ds_mod.load_dataset = lambda name, **kw: {  # type: ignore[attr-defined]
            "train": (
                _MiniDS({"id": [101, 102], "text": ["a b", "c d"]})
                if name == "custom_extra"
                else _MiniDS({"text": ["short"]})
            ),
            "validation": _MiniDS({"id": [1], "text": ["a b"]}),
        }
        tf_mod = types.ModuleType("transformers")
        tf_mod.GPT2TokenizerFast = SimpleNamespace(from_pretrained=lambda _: _Tok())  # type: ignore[attr-defined]
        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = object  # type: ignore[attr-defined]

        stubs = {
            "datasets": ds_mod,
            "transformers": tf_mod,
            **({} if _HAS_OMEGACONF else {"omegaconf": oc_stub}),
        }

        with _scoped_text_env(stubs), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            data_mod = importlib.import_module("data.data")
            utils_mod = importlib.import_module("data.utils")

            # 1) Custom dataset with extra non-'text' column ('id') succeeds.
            ds_ok = data_mod._get_hf_dataset(
                "custom_extra", "train", block_size=4, num_proc=0
            )
            self.assertEqual(len(ds_ok), 2)

            # 2) Empty preprocessed split (block_size larger than all tokens) fails loud.
            with self.assertRaisesRegex(ValueError, "empty"):
                data_mod._get_dataset(
                    name="too_short",
                    mode="train",
                    cache_dir="/tmp",
                    block_size=100,
                    num_proc=0,
                    batch_size=2,
                    ngpus=1,
                )

            # 3) get_data_state propagates config.training.seed into StatefulDistributedSampler.
            def _make_cfg(seed: int):
                return SimpleNamespace(
                    data=SimpleNamespace(
                        train="custom_extra",
                        valid="custom_extra",
                        cache_dir="/tmp",
                        num_workers=0,
                    ),
                    model=SimpleNamespace(length=4),
                    training=SimpleNamespace(batch_size=2, seed=seed),
                    eval=SimpleNamespace(batch_size=2),
                    compute=SimpleNamespace(ngpus=1),
                )

            with (
                patch("torch.distributed.is_available", return_value=True),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=1),
                patch("torch.distributed.get_rank", return_value=0),
            ):
                s1 = data_mod.get_data_state(_make_cfg(42))
                s2 = data_mod.get_data_state(_make_cfg(9999))
                self.assertEqual(s1.train.sampler.seed, 42)
                self.assertEqual(s2.train.sampler.seed, 9999)

            # 3b) StatefulDistributedSampler persists seed across resume AND defaults
            # missing legacy checkpoints (without 'seed' key) to seed=0 without duplicates.
            ds12 = TensorDataset(torch.arange(12))
            legacy_src = utils_mod.StatefulDistributedSampler(
                ds12, num_replicas=1, rank=0, shuffle=True, seed=0
            )
            full_legacy_order = list(iter(legacy_src))
            resumed_from_legacy = utils_mod.StatefulDistributedSampler(
                ds12, num_replicas=1, rank=0, shuffle=True, seed=42
            )
            resumed_from_legacy.load_state_dict({"yielded": 6, "epoch": 0})
            self.assertEqual(resumed_from_legacy.seed, 0)
            self.assertEqual(list(iter(resumed_from_legacy)), full_legacy_order[6:])

            new_src = utils_mod.StatefulDistributedSampler(
                ds12, num_replicas=1, rank=0, shuffle=True, seed=42
            )
            full_new_order = list(iter(new_src))
            saved_sd = {"yielded": 6, "epoch": 0, "seed": 42}
            resumed_override = utils_mod.StatefulDistributedSampler(
                ds12, num_replicas=1, rank=0, shuffle=True, seed=999
            )
            resumed_override.load_state_dict(saved_sd)
            self.assertEqual(resumed_override.seed, 42)
            self.assertEqual(list(iter(resumed_override)), full_new_order[6:])

            # 4) cycle_loader fails loud on empty DataLoader instead of infinite spin.
            empty_ds = TensorDataset(torch.empty(0, dtype=torch.long))
            empty_smp = utils_mod.StatefulDistributedSampler(
                empty_ds, num_replicas=1, rank=0, shuffle=False
            )
            with self.assertRaisesRegex(ValueError, "zero batches"):
                next(
                    utils_mod.cycle_loader(
                        DataLoader(empty_ds, batch_size=2, sampler=empty_smp)
                    )
                )

            # 5) cycle_loader advances epoch on standard DistributedSampler even when sampler arg omitted.
            small_ds = TensorDataset(torch.arange(6))
            std_smp: DistributedSampler[Any] = DistributedSampler(
                small_ds, num_replicas=1, rank=0, shuffle=True, seed=0
            )
            cyc = utils_mod.cycle_loader(
                DataLoader(small_ds, batch_size=3, sampler=std_smp)
            )
            _ = [next(cyc), next(cyc)]
            _ = next(cyc)
            self.assertEqual(std_smp.epoch, 1)

    def test_state_stale_tmp_cleanup_exact_pattern_and_glob_metacharacters(
        self,
    ) -> None:
        data_stub = types.ModuleType("data")
        data_stub.DataState = object  # type: ignore[attr-defined]
        with (
            _scoped_text_env({"data": data_stub}),
            tempfile.TemporaryDirectory() as td,
            torch.random.fork_rng(devices=[]),
        ):
            torch.default_generator.manual_seed(21)
            state_mod = importlib.import_module("logic.state")
            d = pathlib.Path(td)
            old = time.time() - 7200.0
            unrelated = d / ".checkpoint.pth.user_backup.tmp"
            unrelated.write_bytes(b"keep")
            os.utime(unrelated, (old, old))
            bracket_stale = d / ".ckpt[1].pth.12345.abcdef012345.tmp"
            bracket_stale.write_bytes(b"stale")
            os.utime(bracket_stale, (old, old))

            m = nn.Linear(2, 2)
            smp = SimpleNamespace(
                num_replicas=1, state_dict=lambda: {"yielded": 0, "epoch": 0}
            )
            ts = state_mod.TrainState(
                m,
                torch.optim.SGD(m.parameters(), lr=0.1),
                1,
                SimpleNamespace(
                    train=SimpleNamespace(sampler=smp),
                    test=SimpleNamespace(sampler=smp),
                ),
            )
            ts.save_checkpoint(d / "checkpoint.pth", rank=0)
            ts.save_checkpoint(d / "ckpt[1].pth", rank=0)
            self.assertTrue(unrelated.exists(), "Unrelated .tmp file was deleted")
            self.assertFalse(
                bracket_stale.exists(), "Stale bracketed checkpoint .tmp not reclaimed"
            )

    @unittest.skipUnless(
        _HAS_OMEGACONF and _HAS_EINOPS, "Requires omegaconf and einops"
    )
    def test_train_respects_eval_perplexity_false_freq_guards_and_logger_cleanup(
        self,
    ) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf

        gpt2_calls = 0

        class _BoomGPT2:
            @staticmethod
            def from_pretrained(_name):
                nonlocal gpt2_calls
                gpt2_calls += 1
                raise AssertionError(
                    "GPT2LMHeadModel should not load when eval.perplexity=False"
                )

        class _FakeTok:
            vocab_size = 16

            def batch_decode(self, s):
                return ["x"] * s.shape[0]

        tf_mod = types.ModuleType("transformers")
        tf_mod.GPT2LMHeadModel = _BoomGPT2  # type: ignore[attr-defined]
        tf_mod.GPT2TokenizerFast = SimpleNamespace(from_pretrained=lambda _: _FakeTok())  # type: ignore[attr-defined]
        tf_tok = types.ModuleType("transformers.tokenization_utils")
        tf_tok.PreTrainedTokenizer = object  # type: ignore[attr-defined]
        ds_mod = types.ModuleType("datasets")
        ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
        ds_mod.load_dataset = lambda *a, **kw: None  # type: ignore[attr-defined]
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.init = lambda **kw: None  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: None  # type: ignore[attr-defined]

        stubs = {
            "transformers": tf_mod,
            "transformers.tokenization_utils": tf_tok,
            "datasets": ds_mod,
            "wandb": wandb_stub,
        }
        root = logging.getLogger()
        before_handlers = list(root.handlers)
        self.addCleanup(root.setLevel, root.level)

        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with (
            _scoped_text_env(stubs),
            tempfile.TemporaryDirectory() as td,
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(29)
            train_mod = importlib.import_module("train")
            utils_mod = importlib.import_module("data.utils")

            def _base_cfg(work_dir: str, **overrides):
                cfg = OmegaConf.create(
                    {
                        "work_dir": work_dir,
                        "compute": {"ngpus": 1},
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
                            "cache_dir": work_dir,
                            "num_workers": 0,
                        },
                        "model": {
                            "hidden_size": 32,
                            "cond_dim": 16,
                            "length": 4,
                            "n_blocks": 1,
                            "n_heads": 4,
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
                for k, v in overrides.items():
                    OmegaConf.update(cfg, k, v)
                return cfg

            # 1) Frequency == 0 and quoted string booleans ("false") raise ValueError cleanly.
            for bad_bool_key in ("eval.perplexity", "logging.enable_wandb"):
                with self.assertRaisesRegex(ValueError, "must be a bool"):
                    train_mod.run_train(
                        rank=0, cfg=_base_cfg(td, **{bad_bool_key: "false"})
                    )
            for freq_key in (
                "logging.log_freq",
                "training.eval_freq",
                "training.snapshot",
                "optim.log_lr_every",
            ):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    train_mod.run_train(rank=0, cfg=_base_cfg(td, **{freq_key: 0}))

            # 2) Exception after logger init still closes root handlers cleanly (try..finally).
            with (
                patch.object(
                    train_mod.GPT2TokenizerFast,
                    "from_pretrained",
                    side_effect=RuntimeError("tok-boom"),
                ),
                self.assertRaisesRegex(RuntimeError, "tok-boom"),
            ):
                train_mod.run_train(rank=0, cfg=_base_cfg(td))
            self.assertEqual([h for h in root.handlers if h not in before_handlers], [])

            # 3) eval.perplexity=False skips GPT2LMHeadModel load completely.
            class _DictDS(torch.utils.data.Dataset):
                def __len__(self) -> int:
                    return 4

                def __getitem__(self, idx: int) -> dict:
                    return {"input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long)}

            ds = _DictDS()
            smp_tr = utils_mod.StatefulDistributedSampler(
                ds, num_replicas=1, rank=0, shuffle=False
            )
            smp_ev = utils_mod.StatefulDistributedSampler(
                ds, num_replicas=1, rank=0, shuffle=False
            )
            fake_ds_state = SimpleNamespace(
                train=SimpleNamespace(dataset=ds, sampler=smp_tr),
                test=SimpleNamespace(dataset=ds, sampler=smp_ev),
            )
            with (
                patch.object(torch.cuda, "is_available", return_value=False),
                patch.object(train_mod, "DDP", side_effect=lambda m, **kw: m),
                patch.object(train_mod, "_all_reduce_mean", side_effect=lambda t: t),
                patch.object(
                    train_mod.data, "get_data_state", return_value=fake_ds_state
                ),
            ):
                train_mod.run_train(rank=0, cfg=_base_cfg(td))
            self.assertEqual(gpt2_calls, 0)
            self.assertEqual([h for h in root.handlers if h not in before_handlers], [])


if __name__ == "__main__":
    unittest.main()
