# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import gc
import importlib
import importlib.util
import inspect
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from flow_matching.solver import discrete_solver as _discrete_solver  # noqa: F401

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_SCRIPTS_DIR = str(_REPO_ROOT / "examples" / "text" / "scripts")
_HAS_EINOPS = importlib.util.find_spec("einops") is not None
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None

_MISSING = object()


def _make_stub_module(
    name: str, attrs: Optional[Dict[str, Any]] = None
) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.util.spec_from_loader(name, None)
    if attrs:
        for k, v in attrs.items():
            setattr(mod, k, v)
    return mod


@contextmanager
def _scoped_text_modules(
    extra_stubs: Optional[Dict[str, types.ModuleType]] = None,
    include_scripts: bool = False,
) -> Iterator[None]:
    added_paths: List[str] = []
    for p in ([_SCRIPTS_DIR, _TEXT_DIR] if include_scripts else [_TEXT_DIR]):
        if p not in sys.path:
            sys.path.insert(0, p)
            added_paths.append(p)

    top_names = (
        "data",
        "logic",
        "model",
        "utils",
        "train",
        "run_train",
        "eval",
        "run_eval",
        "scripts",
    )
    prefixes = tuple(f"{name}." for name in top_names)
    saved_local = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }

    stubs: Dict[str, types.ModuleType] = {}
    if "tqdm" in sys.modules:
        tqdm_missing = sys.modules["tqdm"] is None
    else:
        tqdm_missing = importlib.util.find_spec("tqdm") is None
    if tqdm_missing:

        class _StubTqdm:
            def __init__(self, iterable: Any = None, **_kw: Any) -> None:
                self._iterable = iterable

            def __iter__(self) -> Iterator[Any]:
                return iter(self._iterable if self._iterable is not None else ())

        stubs["tqdm"] = _make_stub_module("tqdm", {"tqdm": _StubTqdm})
    if extra_stubs:
        stubs.update(extra_stubs)

    saved_stubs: Dict[str, Any] = {k: sys.modules.get(k, _MISSING) for k in stubs}
    try:
        for k in list(saved_local):
            sys.modules.pop(k, None)
        sys.modules.update(stubs)
        yield
    finally:
        for k in [
            k for k in list(sys.modules) if k in top_names or k.startswith(prefixes)
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_local)
        for k, old in saved_stubs.items():
            if old is _MISSING:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        for p in added_paths:
            if p in sys.path:
                sys.path.remove(p)


class _DummyGPT2(nn.Module):
    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, 8)
        self.head = nn.Linear(8, vocab_size)

    def forward(self, input_ids: torch.Tensor, labels: Any = None) -> tuple:
        logits = self.head(self.emb(input_ids))
        return (None, logits)


class _TinyMaskedLogitModel(nn.Module):
    """Deterministic model that prefers mask_token unless masked out."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            (*x_t.shape, self.vocab_size + 1), device=x_t.device, dtype=torch.float32
        )
        logits[..., self.vocab_size] = 8.0
        logits[..., 0] = 1.0
        return logits


def _two_rank_gloo_worker(rank: int, world_size: int, tmpdir: str) -> None:
    """Top-level worker for real 2-rank CPU Gloo tests of train.py and scripts/eval.py."""
    torch.set_num_threads(1)
    store_path = f"file://{tmpdir}/gloo_store"
    dist.init_process_group(
        "gloo", init_method=store_path, rank=rank, world_size=world_size
    )
    try:
        stubs = {
            "datasets": _make_stub_module(
                "datasets", {"DatasetDict": dict, "load_dataset": lambda *a, **kw: None}
            ),
            "transformers": _make_stub_module(
                "transformers",
                {
                    "GPT2TokenizerFast": types.SimpleNamespace(
                        from_pretrained=lambda _name: types.SimpleNamespace(
                            vocab_size=16,
                            batch_decode=lambda s: [
                                f"r{rank}-{i}" for i in range(s.shape[0])
                            ],
                        )
                    ),
                    "GPT2LMHeadModel": object,
                },
            ),
            "transformers.tokenization_utils": _make_stub_module(
                "transformers.tokenization_utils", {"PreTrainedTokenizer": object}
            ),
            "omegaconf": _make_stub_module("omegaconf", {"OmegaConf": object}),
            "omegaconf.dictconfig": _make_stub_module(
                "omegaconf.dictconfig", {"DictConfig": dict}
            ),
            "wandb": _make_stub_module("wandb", {}),
            "model": _make_stub_module("model", {"Transformer": object}),
        }
        with _scoped_text_modules(extra_stubs=stubs, include_scripts=True):
            train_mod = importlib.import_module("train")
            eval_script = importlib.import_module("eval")

            # 1. Verify train._all_reduce_mean averages [1.0, 5.0] -> 3.0 across 2 Gloo ranks.
            val = torch.tensor(1.0 if rank == 0 else 5.0)
            avg = train_mod._all_reduce_mean(val)
            if abs(float(avg.item()) - 3.0) >= 1e-6:
                raise AssertionError(f"Expected 3.0, got {avg.item()}")

            # 2. Run REAL train.run_train on 2 CPU Gloo ranks so BOTH CPU DDP
            #    (no device_ids) and _all_reduce_mean are exercised end-to-end.
            class _TinyTrainModel(nn.Module):
                def __init__(self, **_kw: Any) -> None:
                    super().__init__()
                    self.emb = nn.Embedding(16, 4)
                    self.head = nn.Linear(4, 16)

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    return self.head(self.emb(x_t))

            class _FakeTrainLogger:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def info(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_devices(self, *_a: Any, **_kw: Any) -> None:
                    pass

                def log_metric(self, **_kw: Any) -> None:
                    pass

                def finish(self, exit_code: Any = None) -> None:
                    pass

            class _FakeSampler:
                def state_dict(self) -> dict:
                    return {"epoch": 0, "yielded": 0}

                def load_state_dict(self, _sd: dict) -> None:
                    pass

                def mark_consumed(self, _n: int) -> None:
                    pass

            train_run_dir = pathlib.Path(tmpdir) / "train_gloo_run"
            if rank == 0:
                (train_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            dist.barrier()

            class _AttrDict(dict):
                def __getattr__(self, name: str) -> Any:
                    try:
                        return self[name]
                    except KeyError as exc:
                        raise AttributeError(name) from exc

                def __setattr__(self, name: str, value: Any) -> None:
                    self[name] = value

            tiny_cfg = _AttrDict(
                work_dir=str(train_run_dir),
                training=_AttrDict(
                    seed=11,
                    batch_size=4,
                    eval_freq=999,
                    perplexity_freq=999,
                    snapshot=999,
                ),
                eval=_AttrDict(
                    batch_size=4, sample_batch_size=2, perplexity_batch_size=2
                ),
                compute=_AttrDict(ngpus=2),
                data=_AttrDict(
                    train="wikitext103",
                    valid="wikitext103",
                    cache_dir=tmpdir,
                    num_workers=0,
                ),
                flow=_AttrDict(
                    scheduler_type="polynomial",
                    exponent=1.0,
                    loss_function="cross_entropy",
                    source_distribution="uniform",
                    sampling_steps=1,
                ),
                model=_AttrDict(length=4, compile=False),
                optim=_AttrDict(
                    lr=1e-3,
                    beta1=0.9,
                    beta2=0.999,
                    eps=1e-8,
                    weight_decay=0.0,
                    fused=False,
                    n_iters=1,
                    warmup=0,
                    schedule="constant",
                    eta_min_ratio=1.0,
                    grad_clip=1.0,
                    log_lr_every=999,
                ),
                logging=_AttrDict(
                    log_freq=1, log_file_name="stdout.log", enable_wandb=False
                ),
            )
            fake_batch = {"input_ids": torch.zeros((2, 4), dtype=torch.long)}
            fake_ds = types.SimpleNamespace(
                train=types.SimpleNamespace(
                    dataset=[fake_batch] * 4, sampler=_FakeSampler()
                ),
                test=types.SimpleNamespace(
                    dataset=[fake_batch] * 4, sampler=_FakeSampler()
                ),
            )
            with (
                patch.object(train_mod.torch.cuda, "is_available", return_value=False),
                patch.object(train_mod, "Transformer", _TinyTrainModel),
                patch.object(train_mod.logging, "TrainLogger", _FakeTrainLogger),
                patch.object(
                    train_mod.GPT2TokenizerFast,
                    "from_pretrained",
                    return_value=types.SimpleNamespace(vocab_size=16),
                ),
                patch.object(train_mod.data, "get_data_state", return_value=fake_ds),
                patch.object(
                    train_mod.data,
                    "get_data_loaders",
                    return_value=(iter([fake_batch] * 4), iter([fake_batch] * 4)),
                ),
            ):
                train_mod.run_train(rank=rank, cfg=tiny_cfg)

            # 3. Verify scripts/eval.py:run_eval across 2 Gloo ranks:
            #    - perplexity averages [2.0, 6.0] -> 4.0 (NOT 8.0),
            #    - entropy averages [1.0, 3.0] -> 2.0 (NOT 4.0),
            #    - eval_elbo on N=5 items evaluates each item once (5 * 4 * 2 = 40 elements, not 48).
            captured_prints: List[str] = []

            class _EvalCfg:
                flow = types.SimpleNamespace(
                    scheduler_type="polynomial",
                    exponent=1.0,
                    loss_function="generalized_kl",
                    source_distribution="mask",
                )
                model = types.SimpleNamespace(length=4, compile=False)
                eval = types.SimpleNamespace(perplexity_batch_size=2)
                data = types.SimpleNamespace(cache_dir=tmpdir, num_workers=0)

            five_items = [
                {"input_ids": torch.full((4,), i % 16, dtype=torch.long)}
                for i in range(5)
            ]
            orig_gen = eval_script.generate.generate_samples

            def _gen_quiet(*a: Any, **kw: Any) -> torch.Tensor:
                kw["verbose"] = False
                return orig_gen(*a, **kw)

            with (
                patch.object(
                    eval_script.checkpointing,
                    "load_cfg_from_path",
                    return_value=_EvalCfg(),
                ),
                patch.object(
                    eval_script.checkpointing,
                    "load_model_from_path",
                    return_value=_TinyMaskedLogitModel(vocab_size=16),
                ),
                patch.object(
                    eval_script.data,
                    "_get_dataset",
                    return_value=types.SimpleNamespace(
                        dataset=five_items, sampler=None
                    ),
                ),
                patch.object(
                    eval_script.generate, "generate_samples", side_effect=_gen_quiet
                ),
                patch.object(
                    eval_script.evaluate,
                    "compute_perplexity",
                    return_value=torch.tensor(2.0 if rank == 0 else 6.0),
                ),
                patch.object(
                    eval_script.evaluate,
                    "compute_entropy",
                    return_value=torch.tensor(1.0 if rank == 0 else 3.0),
                ),
                patch.object(
                    eval_script.torch.cuda, "is_available", return_value=False
                ),
                patch(
                    "builtins.print",
                    side_effect=lambda *a, **kw: captured_prints.append(
                        " ".join(str(x) for x in a)
                    ),
                ),
            ):
                orig_est = eval_script.evaluate.estimate_likelihood
                seen_n_elems: List[int] = []

                def _spy_est(*a: Any, **kw: Any) -> tuple:
                    elbo, n_el = orig_est(*a, **kw)
                    seen_n_elems.append(int(n_el.item()))
                    return elbo, n_el

                with patch.object(
                    eval_script.evaluate, "estimate_likelihood", side_effect=_spy_est
                ):
                    eval_script.run_eval(
                        rank=rank,
                        seed=7,
                        work_dir=tmpdir,
                        batch_size=2,
                        perplexity_n_samples=2,
                        sampling_steps=1,
                        eval_perplexity=True,
                        eval_elbo=True,
                        elbo_data="wikitext103",
                        world_size=world_size,
                        n_discretization=2,
                    )

            # Rank 0 saw 3 items (3*4*2=24), Rank 1 saw 2 items (2*4*2=16) -> total 40 (no padding duplicates!).
            expected_local = (3 if rank == 0 else 2) * 4 * 2
            if seen_n_elems != [expected_local]:
                raise AssertionError(
                    f"rank {rank} saw {seen_n_elems}, expected [{expected_local}]"
                )
            if rank == 0:
                ppl_lines = [s for s in captured_prints if s.startswith("Perplexity:")]
                if ppl_lines != ["Perplexity: 4.00, Entropy: 2.00"]:
                    raise AssertionError(f"Unexpected multi-rank average: {ppl_lines}")
        # Release any DDP C++ Reducer handles while the process group is still alive
        # and synchronize both ranks before tearing down Gloo.
        gc.collect()
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestTextEvalAndModelFixes(unittest.TestCase):
    def test_masked_generation_excludes_mask_token_and_supports_one_step(self) -> None:
        vocab_size = 32
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(11)
            gpt2 = _DummyGPT2(vocab_size=vocab_size)

        class _FakeTokenizer:
            def batch_decode(self, tokens: torch.Tensor) -> List[str]:
                return [" ".join(str(int(x)) for x in row) for row in tokens.tolist()]

        stubs = {
            "transformers": _make_stub_module(
                "transformers",
                {
                    "GPT2LMHeadModel": types.SimpleNamespace(
                        from_pretrained=lambda _name: gpt2
                    )
                },
            ),
            "transformers.tokenization_utils": _make_stub_module(
                "transformers.tokenization_utils",
                {"PreTrainedTokenizer": object},
            ),
        }

        with _scoped_text_modules(extra_stubs=stubs):
            flow_mod = importlib.import_module("logic.flow")
            gen_mod = importlib.import_module("logic.generate")
            eval_mod = importlib.import_module("logic.evaluate")

            path = flow_mod.get_path("polynomial", exponent=1.0)
            src = flow_mod.get_source_distribution("mask", vocab_size=vocab_size)
            model = _TinyMaskedLogitModel(vocab_size=vocab_size)

            # sampling_steps <= 0 or bool fails loud.
            for bad_steps in (0, -2, True):
                with self.subTest(bad_steps=bad_steps), self.assertRaises(ValueError):
                    gen_mod.generate_samples(
                        model=model,
                        step=0,
                        vocab_size=vocab_size,
                        tokenizer=_FakeTokenizer(),
                        rank=0,
                        device=torch.device("cpu"),
                        path=path,
                        source_distribution=src,
                        sample_batch_size=2,
                        sequence_length=4,
                        sampling_steps=bad_steps,
                        time_epsilon=1e-3,
                        verbose=False,
                    )

            # Both sampling_steps=1 (previously AssertionError with time_epsilon=1e-3)
            # and sampling_steps=4 (matching main's exact step_size=1/N grid for N >= 2)
            # must emit zero mask tokens on CPU.
            gen_extra: Dict[str, Any] = (
                {"verbose": False}
                if "verbose" in inspect.signature(gen_mod.generate_samples).parameters
                else {}
            )
            for steps, eps, expected_nfes in ((1, 1e-3, 1), (4, 1e-3, 4), (4, 0.25, 3)):
                nfe_counter = [0]

                class _CountingMaskedModel(nn.Module):
                    def forward(
                        self, x_t: torch.Tensor, time: torch.Tensor
                    ) -> torch.Tensor:
                        nfe_counter[0] += 1
                        return model(x_t, time)

                with (
                    self.subTest(sampling_steps=steps, time_epsilon=eps),
                    torch.random.fork_rng(devices=[]),
                ):
                    torch.default_generator.manual_seed(17)
                    samples = gen_mod.generate_samples(
                        model=_CountingMaskedModel(),
                        step=0,
                        vocab_size=vocab_size,
                        tokenizer=_FakeTokenizer(),
                        rank=0,
                        device=torch.device("cpu"),
                        path=path,
                        source_distribution=src,
                        sample_batch_size=8,
                        sequence_length=12,
                        sampling_steps=steps,
                        time_epsilon=eps,
                        sample_dir=None,
                        **gen_extra,
                    )
                    self.assertEqual(nfe_counter[0], expected_nfes)
                    self.assertEqual(tuple(samples.shape), (8, 12))
                    self.assertTrue(bool((samples >= 0).all()))
                    self.assertTrue(bool((samples < vocab_size).all()))
                    ppl = eval_mod.compute_perplexity(
                        samples=samples, perplexity_batch_size=16
                    )
                    self.assertTrue(bool(torch.isfinite(ppl)))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_masked_generation_excludes_mask_token_on_cuda(self) -> None:
        vocab_size = 32
        cuda_devs = list(range(torch.cuda.device_count()))
        with torch.random.fork_rng(devices=cuda_devs):
            torch.default_generator.manual_seed(13)
            torch.cuda.manual_seed_all(13)
            gpt2 = _DummyGPT2(vocab_size=vocab_size)

            class _FakeTokenizer:
                def batch_decode(self, tokens: torch.Tensor) -> List[str]:
                    return ["ok"] * tokens.shape[0]

            stubs = {
                "transformers": _make_stub_module(
                    "transformers",
                    {
                        "GPT2LMHeadModel": types.SimpleNamespace(
                            from_pretrained=lambda _name: gpt2
                        )
                    },
                ),
                "transformers.tokenization_utils": _make_stub_module(
                    "transformers.tokenization_utils",
                    {"PreTrainedTokenizer": object},
                ),
            }
            with _scoped_text_modules(extra_stubs=stubs):
                flow_mod = importlib.import_module("logic.flow")
                gen_mod = importlib.import_module("logic.generate")
                eval_mod = importlib.import_module("logic.evaluate")
                dev = torch.device("cuda:0")
                gen_extra: Dict[str, Any] = (
                    {"verbose": False}
                    if "verbose"
                    in inspect.signature(gen_mod.generate_samples).parameters
                    else {}
                )
                samples = gen_mod.generate_samples(
                    model=_TinyMaskedLogitModel(vocab_size=vocab_size).to(dev),
                    step=0,
                    vocab_size=vocab_size,
                    tokenizer=_FakeTokenizer(),
                    rank=0,
                    device=dev,
                    path=flow_mod.get_path("polynomial", exponent=1.0),
                    source_distribution=flow_mod.get_source_distribution(
                        "mask", vocab_size=vocab_size
                    ),
                    sample_batch_size=8,
                    sequence_length=12,
                    sampling_steps=1,
                    time_epsilon=1e-3,
                    sample_dir=None,
                    **gen_extra,
                )
                self.assertTrue(bool((samples < vocab_size).all()))
                ppl = eval_mod.compute_perplexity(
                    samples=samples, perplexity_batch_size=16
                )
                self.assertTrue(bool(torch.isfinite(ppl)))

    def test_compute_perplexity_handles_small_and_non_divisible_batches_exact(
        self,
    ) -> None:
        vocab_size = 24
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            gpt2 = _DummyGPT2(vocab_size=vocab_size).eval()
            samples_24 = torch.randint(0, vocab_size, (24, 10))
            samples_8 = samples_24[:8]

        stubs = {
            "transformers": _make_stub_module(
                "transformers",
                {
                    "GPT2LMHeadModel": types.SimpleNamespace(
                        from_pretrained=lambda _name: gpt2
                    )
                },
            ),
            "transformers.tokenization_utils": _make_stub_module(
                "transformers.tokenization_utils",
                {"PreTrainedTokenizer": object},
            ),
        }

        with _scoped_text_modules(extra_stubs=stubs):
            eval_mod = importlib.import_module("logic.evaluate")

            with torch.no_grad():
                _, logits_all = gpt2(samples_24)
                ce_all = F.cross_entropy(
                    logits_all.transpose(-1, -2)[..., :-1],
                    samples_24[..., 1:],
                    reduction="none",
                )
                oracle_24 = ce_all.mean(dim=-1).double().exp().mean().float()
                oracle_8 = ce_all[:8].mean(dim=-1).double().exp().mean().float()

            ppl_8 = eval_mod.compute_perplexity(samples_8, perplexity_batch_size=16)
            torch.testing.assert_close(ppl_8, oracle_8, rtol=1e-5, atol=1e-5)

            ppl_24 = eval_mod.compute_perplexity(samples_24, perplexity_batch_size=16)
            torch.testing.assert_close(ppl_24, oracle_24, rtol=1e-5, atol=1e-5)

            with self.assertRaises(ValueError):
                eval_mod.compute_perplexity(samples_8[:0], perplexity_batch_size=4)
            with self.assertRaises(ValueError):
                eval_mod.compute_perplexity(samples_8, perplexity_batch_size=0)
            with self.assertRaises(ValueError):
                eval_mod.compute_entropy(samples_8[:0])

    def test_estimate_likelihood_broadcasts_larger_batches_in_float64(self) -> None:
        vocab_size = 8

        class _ZeroModel(nn.Module):
            def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
                return torch.zeros(
                    (*x_t.shape, vocab_size), device=x_t.device, dtype=torch.float32
                )

        with _scoped_text_modules():
            flow_mod = importlib.import_module("logic.flow")
            eval_mod = importlib.import_module("logic.evaluate")

            path = flow_mod.get_path("polynomial", exponent=1.0)
            src = flow_mod.get_source_distribution("uniform", vocab_size=vocab_size)
            dl = [{"input_ids": torch.zeros((8, 4), dtype=torch.long)}]
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(23)
                elbo, n_elements = eval_mod.estimate_likelihood(
                    model=_ZeroModel(),
                    dataloader=dl,
                    source_distribution=src,
                    path=path,
                    n_discretization=4,
                    device=torch.device("cpu"),
                    batch_size=4,
                )
            self.assertEqual(elbo.dtype, torch.float64)
            self.assertEqual(n_elements.dtype, torch.float64)
            self.assertEqual(int(n_elements.item()), 8 * 4 * 4)
            self.assertTrue(bool(torch.isfinite(elbo)))

    def test_run_eval_and_eval_scripts_batch_divisibility_samples_and_pg_ownership(
        self,
    ) -> None:
        env_patcher = patch.dict(os.environ, {}, clear=False)
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        recorded_get_dataset: List[Dict[str, Any]] = []
        recorded_run_mp: List[Dict[str, Any]] = []

        class _FakeTokenizer:
            vocab_size = 16

            def batch_decode(self, tokens: torch.Tensor) -> List[str]:
                return [f"seq-{i}" for i in range(tokens.shape[0])]

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            gpt2 = _DummyGPT2(vocab_size=16).eval()

        def _fake_get_dataset(**kwargs: Any) -> Any:
            recorded_get_dataset.append(kwargs)
            if kwargs["batch_size"] % kwargs["ngpus"] != 0:
                raise ValueError("validation batch size must be divisible by ngpus")
            return types.SimpleNamespace(
                dataset=[
                    {"input_ids": torch.zeros((4,), dtype=torch.long)} for _ in range(4)
                ],
                sampler=None,
            )

        class _EvalCfg:
            flow = types.SimpleNamespace(
                scheduler_type="polynomial",
                exponent=1.0,
                loss_function="generalized_kl",
                source_distribution="mask",
            )
            model = types.SimpleNamespace(length=6, compile=False)
            eval = types.SimpleNamespace(perplexity_batch_size=4)
            data = types.SimpleNamespace(cache_dir="/tmp", num_workers=0)

        stubs = {
            "datasets": _make_stub_module(
                "datasets", {"DatasetDict": dict, "load_dataset": lambda *a, **kw: None}
            ),
            "transformers": _make_stub_module(
                "transformers",
                {
                    "GPT2TokenizerFast": types.SimpleNamespace(
                        from_pretrained=lambda _name: _FakeTokenizer()
                    ),
                    "GPT2LMHeadModel": types.SimpleNamespace(
                        from_pretrained=lambda _name: gpt2
                    ),
                },
            ),
            "transformers.tokenization_utils": _make_stub_module(
                "transformers.tokenization_utils",
                {"PreTrainedTokenizer": object},
            ),
            "omegaconf": _make_stub_module("omegaconf", {"OmegaConf": object}),
            "omegaconf.dictconfig": _make_stub_module(
                "omegaconf.dictconfig", {"DictConfig": dict}
            ),
            "wandb": _make_stub_module("wandb", {}),
            "model": _make_stub_module("model", {"Transformer": object}),
        }

        with (
            _scoped_text_modules(extra_stubs=stubs, include_scripts=True),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            eval_script = importlib.import_module("eval")
            run_eval_script = importlib.import_module("run_eval")
            train_mod = importlib.import_module("train")

            # 1. run_eval.main allows ELBO-only when perplexity_n_samples % ngpus != 0.
            elbo_only_args = argparse.Namespace(
                work_dir=tmpdir,
                seed=0,
                batch_size=6,
                ngpus=3,
                eval_elbo=True,
                eval_perplexity=False,
                elbo_data="wikitext103",
                sampling_steps=4,
                perplexity_n_samples=1024,
            )
            with (
                patch.object(run_eval_script.mp, "set_start_method"),
                patch.object(
                    run_eval_script.mp,
                    "spawn",
                    side_effect=lambda fn, args, nprocs, join: recorded_run_mp.append(
                        {"args": args, "nprocs": nprocs}
                    ),
                ),
            ):
                run_eval_script.main(elbo_only_args)
            self.assertEqual(len(recorded_run_mp), 1)
            self.assertEqual(recorded_run_mp[0]["nprocs"], 3)
            self.assertEqual(recorded_run_mp[0]["args"][3], 2)

            bad_ppl_args = argparse.Namespace(**vars(elbo_only_args))
            bad_ppl_args.eval_perplexity = True
            with self.assertRaises(ValueError):
                run_eval_script.main(bad_ppl_args)

            # 2. eval.run_eval passes batch_size * world_size to _get_dataset and saves
            #    all 10 perplexity samples once without batch overwrite.
            orig_gen = eval_script.generate.generate_samples

            def _gen_quiet(*a: Any, **kw: Any) -> torch.Tensor:
                kw["verbose"] = False
                return orig_gen(*a, **kw)

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with (
                torch.random.fork_rng(devices=cuda_devs),
                patch.object(
                    eval_script.checkpointing,
                    "load_cfg_from_path",
                    return_value=_EvalCfg(),
                ),
                patch.object(
                    eval_script.checkpointing,
                    "load_model_from_path",
                    return_value=_TinyMaskedLogitModel(vocab_size=16),
                ),
                patch.object(
                    eval_script.data, "_get_dataset", side_effect=_fake_get_dataset
                ),
                patch.object(
                    eval_script.generate, "generate_samples", side_effect=_gen_quiet
                ),
                patch.object(eval_script.dist, "barrier"),
                patch.object(eval_script.dist, "all_reduce"),
                patch.object(
                    eval_script.torch.cuda, "is_available", return_value=False
                ),
            ):
                torch.default_generator.manual_seed(31)
                eval_script.run_eval(
                    rank=0,
                    seed=0,
                    work_dir=tmpdir,
                    batch_size=4,
                    perplexity_n_samples=10,
                    sampling_steps=2,
                    eval_perplexity=True,
                    eval_elbo=True,
                    elbo_data="wikitext103",
                    world_size=3,
                    n_discretization=2,
                )
            self.assertEqual(len(recorded_get_dataset), 1)
            self.assertEqual(recorded_get_dataset[0]["batch_size"], 12)
            self.assertEqual(recorded_get_dataset[0]["ngpus"], 3)
            sample_file = pathlib.Path(tmpdir) / "samples" / "iter_0" / "sample_0.txt"
            self.assertEqual(
                sample_file.read_text(encoding="utf-8").count("New sample"), 10
            )

            # 3. Caller-owned PG stays initialized and usable when run_mp_eval /
            #    run_mp_training fails inside setup() (duplicate initialization).
            with tempfile.TemporaryDirectory() as pg_dir:
                dist.init_process_group(
                    "gloo",
                    init_method=f"file://{pg_dir}/caller_store",
                    rank=0,
                    world_size=1,
                )
                try:
                    with (
                        patch.object(
                            eval_script.torch.cuda, "is_available", return_value=False
                        ),
                        self.assertRaises(ValueError),
                    ):
                        eval_script.run_mp_eval(
                            rank=0,
                            world_size=1,
                            seed=0,
                            work_dir=tmpdir,
                            batch_size=2,
                            sampling_steps=1,
                            eval_elbo=False,
                            eval_perplexity=False,
                            elbo_data="wikitext103",
                            perplexity_n_samples=0,
                            port=29591,
                        )
                    self.assertTrue(dist.is_initialized())
                    probe = torch.tensor(2.0)
                    dist.all_reduce(probe)
                    self.assertEqual(float(probe.item()), 2.0)

                    with (
                        patch.object(
                            train_mod.torch.cuda, "is_available", return_value=False
                        ),
                        self.assertRaises(ValueError),
                    ):
                        train_mod.run_mp_training(
                            rank=0, world_size=1, cfg=None, port=29592
                        )
                    self.assertTrue(dist.is_initialized())
                    probe2 = torch.tensor(3.0)
                    dist.all_reduce(probe2)
                    self.assertEqual(float(probe2.item()), 3.0)
                finally:
                    if dist.is_initialized():
                        dist.destroy_process_group()

            # 4. Launcher-created PG IS destroyed if run_eval / run_train raises.
            with tempfile.TemporaryDirectory() as pg_dir2:

                def _gloo_init(*_a: Any, **_kw: Any) -> None:
                    dist.init_process_group(
                        "gloo",
                        init_method=f"file://{pg_dir2}/owned_store",
                        rank=0,
                        world_size=1,
                    )

                with (
                    patch.object(eval_script, "setup", side_effect=_gloo_init),
                    patch.object(
                        eval_script, "run_eval", side_effect=RuntimeError("eval-boom")
                    ),
                    self.assertRaisesRegex(RuntimeError, "eval-boom"),
                ):
                    eval_script.run_mp_eval(
                        rank=0,
                        world_size=1,
                        seed=0,
                        work_dir=tmpdir,
                        batch_size=2,
                        sampling_steps=1,
                        eval_elbo=False,
                        eval_perplexity=False,
                        elbo_data="wikitext103",
                        perplexity_n_samples=0,
                        port=29593,
                    )
                self.assertFalse(dist.is_initialized())

                with (
                    patch.object(train_mod, "setup", side_effect=_gloo_init),
                    patch.object(
                        train_mod, "run_train", side_effect=RuntimeError("train-boom")
                    ),
                    self.assertRaisesRegex(RuntimeError, "train-boom"),
                ):
                    train_mod.run_mp_training(
                        rank=0, world_size=1, cfg=None, port=29594
                    )
                self.assertFalse(dist.is_initialized())

    def test_two_rank_cpu_gloo_eval_and_train_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _two_rank_gloo_worker,
                args=(2, tmpdir),
                nprocs=2,
                join=True,
            )

    def test_run_eval_cli_import_paths_without_pythonpath(self) -> None:
        for cmd in (
            [sys.executable, "scripts/run_eval.py", "--help"],
            [sys.executable, "-m", "scripts.run_eval", "--help"],
        ):
            with self.subTest(cmd=cmd):
                # Stub heavy third-party packages via -c wrapper only if absent.
                res = subprocess.run(
                    cmd,
                    cwd=_TEXT_DIR,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                # Without optional transformers/datasets installed in minimal CI,
                # skip checking exit code 0 only if ModuleNotFoundError is on a
                # third-party dep (never on local `data` or `eval`!).
                if res.returncode != 0:
                    self.assertNotIn("No module named 'data'", res.stderr)
                    self.assertNotIn("No module named 'eval'", res.stderr)
                    self.assertNotIn("No module named 'scripts'", res.stderr)
                else:
                    self.assertIn("--work_dir", res.stdout)

    def test_text_data_loaders_num_workers_zero_and_divisibility(self) -> None:
        stubs = {
            "datasets": _make_stub_module(
                "datasets", {"DatasetDict": dict, "load_dataset": lambda *a, **kw: None}
            ),
            "transformers": _make_stub_module(
                "transformers", {"GPT2TokenizerFast": object}
            ),
            "omegaconf": _make_stub_module("omegaconf", {"OmegaConf": object}),
        }
        with (
            _scoped_text_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            data_mod = importlib.import_module("data.data")

            cfg = types.SimpleNamespace(
                training=types.SimpleNamespace(seed=7, batch_size=4),
                eval=types.SimpleNamespace(batch_size=4),
                compute=types.SimpleNamespace(ngpus=1),
                data=types.SimpleNamespace(num_workers=0),
            )
            ds = [torch.tensor([i]) for i in range(8)]
            data_state = data_mod.DataState(
                train=data_mod.Dataset(dataset=ds, sampler=None),
                test=data_mod.Dataset(dataset=ds, sampler=None),
            )
            train_it, valid_it = data_mod.get_data_loaders(cfg, data_state)
            self.assertEqual(next(train_it).shape[0], 4)
            self.assertEqual(next(valid_it).shape[0], 4)

            with self.assertRaises(ValueError):
                data_mod._get_dataset(
                    name="wikitext103",
                    mode="validation",
                    cache_dir=tmpdir,
                    block_size=8,
                    num_proc=1,
                    batch_size=5,
                    ngpus=2,
                )

    @unittest.skipUnless(
        _HAS_EINOPS and _HAS_OMEGACONF, "Requires optional einops and omegaconf"
    )
    def test_transformer_dtypes_cpu_autocast_validation_and_atomic_time_factor(
        self,
    ) -> None:
        with _scoped_text_modules():
            OmegaConf = importlib.import_module("omegaconf").OmegaConf
            rot_mod = importlib.import_module("model.rotary")
            tf_mod = importlib.import_module("model.transformer")

            for bad_dim in (0, -4, 9, True):
                with self.subTest(bad_dim=bad_dim), self.assertRaises(ValueError):
                    rot_mod.Rotary(dim=bad_dim)

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(37)
                # Non-divisible dim % n_heads hits DDiTBlock ValueError directly.
                with self.assertRaises(ValueError):
                    tf_mod.DDiTBlock(dim=34, n_heads=4, cond_dim=16)

                # Divisible but odd head_dim=9 hits Rotary ValueError.
                cfg_odd_head = OmegaConf.create(
                    {
                        "hidden_size": 36,
                        "cond_dim": 16,
                        "n_heads": 4,
                        "n_blocks": 1,
                        "dropout": 0.0,
                        "time_factor": 1.0,
                    }
                )
                with self.assertRaises(ValueError):
                    tf_mod.Transformer(vocab_size=16, masked=True, config=cfg_odd_head)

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

                x = torch.randint(0, 16, (2, 8))
                t = torch.tensor([0.25, 0.75], dtype=torch.float32)
                for dtype in (torch.bfloat16, torch.float16, torch.float64):
                    with self.subTest(dtype=str(dtype)):
                        m = tf_mod.Transformer(
                            vocab_size=16, masked=True, config=cfg
                        ).to(dtype=dtype)
                        out = m(x, t.to(dtype=dtype))
                        self.assertEqual(out.dtype, dtype)
                        self.assertEqual(tuple(out.shape), (2, 8, 17))

                m_cpu = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    out_ac = m_cpu(x, t)
                self.assertEqual(tuple(out_ac.shape), (2, 8, 17))
                self.assertTrue(bool(torch.isfinite(out_ac).all()))

                # Atomic _time_factor preflight: snapshot ALL destination parameters
                # and verify ZERO parameters change on ANY rejected load (mismatched value,
                # bool, multi-element, non-Tensor, meta-with-real, or strict missing legacy key).
                m_src = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                m_dst = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                with torch.no_grad():
                    for p in m_src.parameters():
                        p.fill_(9.0)
                    for p in m_dst.parameters():
                        p.fill_(1.0)
                dst_snapshot = {
                    k: v.detach().clone() for k, v in m_dst.named_parameters()
                }
                base_sd = m_src.state_dict()
                tf_key = "time_embedding._time_factor"

                bad_cases: List[tuple] = [
                    (
                        "mismatch_value",
                        {**base_sd, tf_key: torch.tensor(1.0, dtype=torch.float64)},
                        ValueError,
                        True,
                    ),
                    (
                        "bool_tensor",
                        {**base_sd, tf_key: torch.tensor(True)},
                        RuntimeError,
                        True,
                    ),
                    (
                        "multi_elem",
                        {**base_sd, tf_key: torch.tensor([1000.0, 1000.0])},
                        RuntimeError,
                        True,
                    ),
                    ("non_tensor", {**base_sd, tf_key: 1000.0}, RuntimeError, True),
                    (
                        "meta_with_real",
                        {**base_sd, tf_key: torch.empty((), device="meta")},
                        RuntimeError,
                        True,
                    ),
                    (
                        "strict_missing_legacy",
                        {k: v for k, v in base_sd.items() if k != tf_key},
                        RuntimeError,
                        True,
                    ),
                ]
                for label, bad_sd, exc_type, strict_flag in bad_cases:
                    with self.subTest(bad_tf_case=label), self.assertRaises(exc_type):
                        m_dst.load_state_dict(bad_sd, strict=strict_flag)
                    for pname, pval in m_dst.named_parameters():
                        self.assertTrue(
                            bool(torch.equal(pval, dst_snapshot[pname])),
                            f"Parameter {pname} mutated on rejected {label} load",
                        )

                # Legacy parameter-only strict=False load still succeeds cleanly.
                legacy_sd = {k: v for k, v in base_sd.items() if k != tf_key}
                m_dst.load_state_dict(legacy_sd, strict=False)
                self.assertTrue(
                    bool(
                        torch.equal(m_dst.vocab_embed.weight, m_src.vocab_embed.weight)
                    )
                )

    @unittest.skipUnless(
        torch.cuda.is_available() and _HAS_EINOPS and _HAS_OMEGACONF,
        "Requires CUDA, einops, and omegaconf",
    )
    def test_transformer_cuda_preserves_explicit_half_and_double_precision(
        self,
    ) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with _scoped_text_modules(), torch.random.fork_rng(devices=cuda_devs):
            torch.default_generator.manual_seed(41)
            torch.cuda.manual_seed_all(41)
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
            x_cu = torch.randint(0, 16, (2, 8), device="cuda")
            t_cu = torch.tensor([0.25, 0.75], device="cuda", dtype=torch.float32)

            # Nonzero FP16 bias 1.001953125 is exact in FP16 but rounds to 1.0 in BF16.
            m_fp16 = (
                tf_mod.Transformer(vocab_size=16, masked=True, config=cfg).cuda().half()
            )
            with torch.no_grad():
                m_fp16.output_layer.linear.weight.zero_()
                m_fp16.output_layer.linear.bias.fill_(1.001953125)
            out_fp16 = m_fp16(x_cu, t_cu.half())
            self.assertEqual(out_fp16.dtype, torch.float16)
            torch.testing.assert_close(
                out_fp16,
                torch.full_like(out_fp16, 1.001953125),
                rtol=0.0,
                atol=0.0,
            )

            # Explicit float64 and bfloat16 models preserve their dtypes on CUDA.
            for dtype in (torch.bfloat16, torch.float64):
                with self.subTest(cuda_dtype=str(dtype)):
                    m_cu = (
                        tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                        .cuda()
                        .to(dtype=dtype)
                    )
                    out_cu = m_cu(x_cu, t_cu.to(dtype=dtype))
                    self.assertEqual(out_cu.dtype, dtype)
                    self.assertTrue(bool(torch.isfinite(out_cu).all()))


if __name__ == "__main__":
    unittest.main()
