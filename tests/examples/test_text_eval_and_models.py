# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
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

            def __enter__(self) -> "_StubTqdm":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def update(self, _n: Any = 1) -> None:
                return None

            def set_description(self, _desc: str = "") -> None:
                return None

            def refresh(self) -> None:
                return None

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
        # Put large positive logit on mask_token so unmasked softmax would emit it.
        logits[..., self.vocab_size] = 8.0
        logits[..., 0] = 1.0
        return logits


class TestTextEvalAndModelFixes(unittest.TestCase):
    def test_masked_generation_excludes_mask_token_for_perplexity(self) -> None:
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
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))

        with _scoped_text_modules(extra_stubs=stubs):
            flow_mod = importlib.import_module("logic.flow")
            gen_mod = importlib.import_module("logic.generate")
            eval_mod = importlib.import_module("logic.evaluate")

            path = flow_mod.get_path("polynomial", exponent=1.0)
            src = flow_mod.get_source_distribution("mask", vocab_size=vocab_size)
            model = _TinyMaskedLogitModel(vocab_size=vocab_size)

            for dev in devices:
                rng_devs = [dev.index] if dev.type == "cuda" else []
                with (
                    self.subTest(device=str(dev)),
                    torch.random.fork_rng(devices=rng_devs),
                ):
                    if dev.type == "cuda":
                        torch.cuda.manual_seed(17)
                    else:
                        torch.default_generator.manual_seed(17)
                    samples = gen_mod.generate_samples(
                        model=model.to(dev),
                        step=0,
                        vocab_size=vocab_size,
                        tokenizer=_FakeTokenizer(),
                        rank=0,
                        device=dev,
                        path=path,
                        source_distribution=src,
                        sample_batch_size=8,
                        sequence_length=12,
                        sampling_steps=4,
                        time_epsilon=1e-3,
                        sample_dir=None,
                    )
                    self.assertEqual(tuple(samples.shape), (8, 12))
                    self.assertTrue(bool((samples >= 0).all()))
                    self.assertTrue(bool((samples < vocab_size).all()))
                    ppl = eval_mod.compute_perplexity(
                        samples=samples, perplexity_batch_size=16
                    )
                    self.assertTrue(bool(torch.isfinite(ppl)))

            # Verify generate_samples succeeds when tqdm is unavailable and
            # discrete_solver has TQDM_AVAILABLE=False without a tqdm attribute.
            no_tqdm_ds = types.SimpleNamespace(TQDM_AVAILABLE=False)
            with (
                patch.object(gen_mod, "_discrete_solver", no_tqdm_ds),
                torch.random.fork_rng(devices=[]),
            ):
                torch.default_generator.manual_seed(18)
                samples_no_tqdm = gen_mod.generate_samples(
                    model=model.to("cpu"),
                    step=0,
                    vocab_size=vocab_size,
                    tokenizer=_FakeTokenizer(),
                    rank=0,
                    device=torch.device("cpu"),
                    path=path,
                    source_distribution=src,
                    sample_batch_size=4,
                    sequence_length=8,
                    sampling_steps=2,
                    time_epsilon=1e-3,
                    sample_dir=None,
                )
                self.assertTrue(bool((samples_no_tqdm < vocab_size).all()))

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

            # Independent oracle: per-sequence exp(mean cross-entropy) averaged over all N.
            with torch.no_grad():
                _, logits_all = gpt2(samples_24)
                ce_all = F.cross_entropy(
                    logits_all.transpose(-1, -2)[..., :-1],
                    samples_24[..., 1:],
                    reduction="none",
                )
                oracle_24 = ce_all.mean(dim=-1).double().exp().mean().float()
                oracle_8 = ce_all[:8].mean(dim=-1).double().exp().mean().float()

            # Case 1: samples < perplexity_batch_size (previously ZeroDivisionError).
            ppl_8 = eval_mod.compute_perplexity(samples_8, perplexity_batch_size=16)
            torch.testing.assert_close(ppl_8, oracle_8, rtol=1e-5, atol=1e-5)

            # Case 2: non-divisible batch (24 with batch 16 previously dropped last 8).
            ppl_24 = eval_mod.compute_perplexity(samples_24, perplexity_batch_size=16)
            torch.testing.assert_close(ppl_24, oracle_24, rtol=1e-5, atol=1e-5)

            # Empty samples / non-positive batch size fail loud.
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
            # Cur batch size (8) intentionally exceeds batch_size hint (4).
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

    def test_run_eval_and_eval_scripts_batch_divisibility_samples_and_cleanup(
        self,
    ) -> None:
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
            "model": _make_stub_module("model", {"Transformer": object}),
        }

        with (
            _scoped_text_modules(extra_stubs=stubs, include_scripts=True),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            eval_script = importlib.import_module("eval")
            run_eval_script = importlib.import_module("run_eval")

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
            self.assertEqual(recorded_run_mp[0]["args"][3], 2)  # per-GPU batch_size

            # Invalid batch_size / perplexity_n_samples fail loud with ValueError (even under -O).
            bad_ppl_args = argparse.Namespace(**vars(elbo_only_args))
            bad_ppl_args.eval_perplexity = True
            with self.assertRaises(ValueError):
                run_eval_script.main(bad_ppl_args)

            # 2. eval.run_eval with world_size=4, per-GPU batch_size=2 passes total
            #    batch_size=8 to data._get_dataset (no ngpus**2 divisibility bug) AND
            #    writes all 10 perplexity samples (3 batches: 4, 4, 2) without overwriting.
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
            content = sample_file.read_text(encoding="utf-8")
            self.assertEqual(content.count("New sample"), 10)

            # 3. cleanup() does not mask setup() failures when PG is uninitialized,
            #    and setup() uses gloo when CUDA is unavailable.
            with (
                patch.object(
                    eval_script, "setup", side_effect=RuntimeError("boom-setup")
                ),
                self.assertRaisesRegex(RuntimeError, "boom-setup"),
            ):
                eval_script.run_mp_eval(
                    rank=0,
                    world_size=1,
                    seed=0,
                    work_dir=tmpdir,
                    batch_size=2,
                    sampling_steps=2,
                    eval_elbo=False,
                    eval_perplexity=False,
                    elbo_data="wikitext103",
                    perplexity_n_samples=0,
                    port=29591,
                )

            init_calls: List[str] = []
            with (
                patch.object(
                    eval_script.torch.cuda, "is_available", return_value=False
                ),
                patch.object(
                    eval_script.dist,
                    "init_process_group",
                    side_effect=lambda backend, **kw: init_calls.append(backend),
                ),
            ):
                eval_script.setup(rank=0, world_size=1, port=29592)
            self.assertEqual(init_calls, ["gloo"])

    def test_text_data_loaders_num_workers_zero_and_divisibility(
        self,
    ) -> None:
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

            # 1. num_workers=0 must not raise ValueError on persistent_workers=True.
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

            # _get_dataset fails loud with ValueError (even under -O) on non-divisible batch.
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
    def test_transformer_dtypes_cpu_autocast_odd_rotary_and_atomic_time_factor(
        self,
    ) -> None:
        with _scoped_text_modules():
            OmegaConf = importlib.import_module("omegaconf").OmegaConf

            rot_mod = importlib.import_module("model.rotary")
            tf_mod = importlib.import_module("model.transformer")

            # Odd / non-positive Rotary dim raises ValueError.
            for bad_dim in (0, -4, 9, True):
                with self.subTest(bad_dim=bad_dim), self.assertRaises(ValueError):
                    rot_mod.Rotary(dim=bad_dim)

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                torch.default_generator.manual_seed(37)
                cfg_bad_heads = OmegaConf.create(
                    {
                        "hidden_size": 36,
                        "cond_dim": 16,
                        "n_heads": 4,  # head_dim=9 (odd)
                        "n_blocks": 1,
                        "dropout": 0.0,
                        "time_factor": 1.0,
                    }
                )
                with self.assertRaises(ValueError):
                    tf_mod.Transformer(vocab_size=16, masked=True, config=cfg_bad_heads)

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

                # Native dtypes (.bfloat16, .half, .double) on CPU (and CUDA if available).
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

                # Outer CPU bfloat16 autocast must not crash inside Transformer.forward.
                m_cpu = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    out_ac = m_cpu(x, t)
                self.assertEqual(tuple(out_ac.shape), (2, 8, 17))
                self.assertTrue(bool(torch.isfinite(out_ac).all()))

                # Atomic _time_factor rejection: vocab_embed must stay untouched on mismatch.
                cfg_tf1 = OmegaConf.create({**dict(cfg), "time_factor": 1.0})
                m_src = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg)
                m_dst = tf_mod.Transformer(vocab_size=16, masked=True, config=cfg_tf1)
                with torch.no_grad():
                    m_src.vocab_embed.weight.fill_(99.0)
                    m_dst.vocab_embed.weight.fill_(1.0)
                with self.assertRaises(ValueError):
                    m_dst.load_state_dict(m_src.state_dict())
                self.assertTrue(
                    bool(
                        torch.equal(
                            m_dst.vocab_embed.weight,
                            torch.ones_like(m_dst.vocab_embed.weight),
                        )
                    )
                )

                # Same check on CUDA if available.
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(41)
                    x_cu = x.cuda()
                    t_cu = t.cuda()
                    for dtype in (torch.bfloat16, torch.float16, torch.float64):
                        with self.subTest(cuda_dtype=str(dtype)):
                            m_cu = (
                                tf_mod.Transformer(
                                    vocab_size=16, masked=True, config=cfg
                                )
                                .cuda()
                                .to(dtype=dtype)
                            )
                            out_cu = m_cu(x_cu, t_cu.to(dtype=dtype))
                            self.assertEqual(out_cu.device.type, "cuda")
                            self.assertTrue(bool(torch.isfinite(out_cu).all()))

    def test_text_train_setup_gloo_fallback_and_cleanup_preserves_errors(self) -> None:
        stubs = {
            "datasets": _make_stub_module(
                "datasets", {"DatasetDict": dict, "load_dataset": lambda *a, **kw: None}
            ),
            "transformers": _make_stub_module(
                "transformers", {"GPT2TokenizerFast": object}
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
        with _scoped_text_modules(extra_stubs=stubs):
            train_mod = importlib.import_module("train")
            with (
                patch.object(
                    train_mod, "setup", side_effect=RuntimeError("boom-train-setup")
                ),
                self.assertRaisesRegex(RuntimeError, "boom-train-setup"),
            ):
                train_mod.run_mp_training(rank=0, world_size=1, cfg=None, port=29593)

            backends: List[str] = []
            with (
                patch.object(train_mod.torch.cuda, "is_available", return_value=False),
                patch.object(
                    train_mod.dist,
                    "init_process_group",
                    side_effect=lambda backend, **kw: backends.append(backend),
                ),
            ):
                train_mod.setup(rank=0, world_size=1, port=29594)
            self.assertEqual(backends, ["gloo"])
            self.assertFalse(dist.is_initialized())

            # Real single-rank CPU Gloo PG verifies _all_reduce_mean works without
            # ReduceOp.AVG and DDP runs cleanly on CPU without device_ids.
            with tempfile.TemporaryDirectory() as pg_dir:
                dist.init_process_group(
                    "gloo",
                    init_method=f"file://{pg_dir}/store",
                    rank=0,
                    world_size=1,
                )
                try:
                    reduced = train_mod._all_reduce_mean(torch.tensor(3.5))
                    torch.testing.assert_close(
                        reduced, torch.tensor(3.5), rtol=0.0, atol=1e-6
                    )
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(43)
                        cpu_ddp = train_mod.DDP(nn.Linear(4, 4), static_graph=True)
                        out = cpu_ddp(torch.ones(2, 4))
                        out.sum().backward()
                finally:
                    train_mod.cleanup()
                self.assertFalse(dist.is_initialized())


if __name__ == "__main__":
    unittest.main()
