# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import importlib
import importlib.util
import logging
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional
from unittest.mock import patch

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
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


if __package__:
    from ._example_test_utils import load_module_from_file as _shared_load_module
else:
    from _example_test_utils import (  # type: ignore[import-not-found,no-redef]
        load_module_from_file as _shared_load_module,
    )


def _load_module_from_file(module_name: str, file_path: str):
    return _shared_load_module(file_path, module_name)


_SHADOWED_TOPLEVEL = ("data", "logic", "model", "utils")


@contextmanager
def _scoped_text_env(stub_modules: Optional[dict] = None) -> Iterator[None]:
    """Temporarily add examples/text to sys.path and isolate shadowed package names."""
    prev_modules = dict(sys.modules)
    stashed = {}
    for name in list(sys.modules.keys()):
        if name in _SHADOWED_TOPLEVEL or any(
            name.startswith(f"{pkg}.") for pkg in _SHADOWED_TOPLEVEL
        ):
            stashed[name] = sys.modules.pop(name)

    sys.path.insert(0, _TEXT_DIR)
    eff_stubs = dict(stub_modules) if stub_modules else {}
    if "tqdm" not in eff_stubs:
        tqdm_blocked = "tqdm" in sys.modules and sys.modules["tqdm"] is None
        tqdm_missing = False
        if not tqdm_blocked and "tqdm" not in sys.modules:
            try:
                tqdm_missing = importlib.util.find_spec("tqdm") is None
            except ValueError:
                tqdm_missing = True
        if tqdm_blocked or tqdm_missing:
            tqdm_stub = types.ModuleType("tqdm")
            tqdm_stub.tqdm = lambda iterable, *a, **kw: iterable  # type: ignore[attr-defined]
            eff_stubs["tqdm"] = tqdm_stub
    for name, mod in eff_stubs.items():
        if isinstance(mod, types.ModuleType) and getattr(mod, "__spec__", None) is None:
            mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
        sys.modules[name] = mod
    try:
        yield
    finally:
        if _TEXT_DIR in sys.path:
            sys.path.remove(_TEXT_DIR)
        for name in list(sys.modules.keys()):
            if name not in prev_modules:
                mod = sys.modules.get(name)
                if (
                    name in eff_stubs
                    or name in _SHADOWED_TOPLEVEL
                    or any(name.startswith(f"{pkg}.") for pkg in _SHADOWED_TOPLEVEL)
                    or (mod is not None and _module_under_directory(mod, _TEXT_DIR))
                ):
                    sys.modules.pop(name, None)
            elif name in eff_stubs:
                sys.modules[name] = prev_modules[name]
        for name, mod in stashed.items():
            sys.modules[name] = mod


def _make_hydra_override_parser_stubs() -> dict:
    """Minimal Hydra OverridesParser stub supporting dotted and unspaced/spaced dict syntax."""

    class _StubOverride:
        def __init__(self, raw: str) -> None:
            self._delete = raw.startswith("~")
            body = raw.lstrip("+~")
            key, _, val_raw = body.partition("=")
            self.key_or_group = key.strip()
            self._val_raw = val_raw.strip()

        def is_delete(self) -> bool:
            return self._delete

        @staticmethod
        def _parse_scalar(raw: str) -> Any:
            s = raw.strip()
            if s in ("true", "True"):
                return True
            if s in ("false", "False"):
                return False
            if s in ("null", "None"):
                return None
            try:
                return int(s)
            except ValueError:
                pass
            try:
                return float(s)
            except ValueError:
                return s

        def value(self) -> Any:
            s = self._val_raw
            if s.startswith("{") and s.endswith("}"):
                inner = s[1:-1].strip()
                out: dict = {}
                for part in inner.split(",") if inner else []:
                    mk, _, mv = part.partition(":")
                    out[mk.strip()] = self._parse_scalar(mv)
                return out
            return self._parse_scalar(s)

    class _StubOverridesParser:
        @classmethod
        def create(cls) -> "_StubOverridesParser":
            return cls()

        def parse_overrides(self, overrides: List[str]) -> List[_StubOverride]:
            return [_StubOverride(str(o)) for o in overrides]

    pkg = types.ModuleType("hydra.core.override_parser")
    pkg.__spec__ = importlib.util.spec_from_loader("hydra.core.override_parser", None)
    mod = types.ModuleType("hydra.core.override_parser.overrides_parser")
    mod.__spec__ = importlib.util.spec_from_loader(
        "hydra.core.override_parser.overrides_parser", None
    )
    mod.OverridesParser = _StubOverridesParser  # type: ignore[attr-defined]
    pkg.overrides_parser = mod  # type: ignore[attr-defined]
    return {
        "hydra.core.override_parser": pkg,
        "hydra.core.override_parser.overrides_parser": mod,
    }


class TestTextExampleFixes(unittest.TestCase):
    def test_train_state_save_and_restore_preserves_both_samplers(self) -> None:
        data_utils = _load_module_from_file(
            "_text_data_utils_state", os.path.join(_TEXT_DIR, "data", "utils.py")
        )

        @dataclass
        class _SplitState:
            dataset: Any
            sampler: Any

        @dataclass
        class _DataState:
            train: _SplitState
            test: _SplitState

        data_stub = types.ModuleType("data")
        data_stub.DataState = _DataState  # type: ignore[attr-defined]

        with _scoped_text_env({"data": data_stub}):
            state_mod = importlib.import_module("logic.state")

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(501)
                model = torch.nn.Linear(4, 2)
                opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
                model(torch.ones(2, 4)).sum().backward()
                opt.step()

                train_sampler = data_utils.StatefulDistributedSampler(
                    list(range(20)), num_replicas=1, rank=0, shuffle=True, seed=11
                )
                test_sampler = data_utils.StatefulDistributedSampler(
                    list(range(12)), num_replicas=1, rank=0, shuffle=True, seed=22
                )
                train_it = iter(train_sampler)
                test_it = iter(test_sampler)
                train_first = [next(train_it) for _ in range(5)]
                test_first = [next(test_it) for _ in range(3)]
                train_rest = list(train_it)
                test_rest = list(test_it)

                # Reset yielded counts back to exact checkpoint positions (5 and 3).
                train_sampler.yielded = 5
                test_sampler.yielded = 3

                data_state = _DataState(
                    train=_SplitState(dataset=None, sampler=train_sampler),
                    test=_SplitState(dataset=None, sampler=test_sampler),
                )
                train_state = state_mod.TrainState(
                    model=model, optimizer=opt, step=42, data_state=data_state
                )

                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_path = Path(tmpdir) / "checkpoints" / "checkpoint.pth"
                    train_state.save_checkpoint(ckpt_dir=ckpt_path, rank=0)

                    restored_model = torch.nn.Linear(4, 2)
                    restored_opt = torch.optim.SGD(
                        restored_model.parameters(), lr=0.05, momentum=0.9
                    )
                    restored_train_sampler = data_utils.StatefulDistributedSampler(
                        list(range(20)), num_replicas=1, rank=0, shuffle=True, seed=11
                    )
                    restored_test_sampler = data_utils.StatefulDistributedSampler(
                        list(range(12)), num_replicas=1, rank=0, shuffle=True, seed=22
                    )
                    restored_data_state = _DataState(
                        train=_SplitState(dataset=None, sampler=restored_train_sampler),
                        test=_SplitState(dataset=None, sampler=restored_test_sampler),
                    )
                    restored_state = state_mod.TrainState(
                        model=restored_model,
                        optimizer=restored_opt,
                        step=1,
                        data_state=restored_data_state,
                    )
                    restored_state.restore_checkpoint(
                        ckpt_dir=ckpt_path, device=torch.device("cpu"), rank=0
                    )

                    self.assertEqual(restored_state.step, 42)
                    self.assertEqual(len(train_first), 5)
                    self.assertEqual(len(test_first), 3)
                    self.assertEqual(list(restored_train_sampler), train_rest)
                    self.assertEqual(list(restored_test_sampler), test_rest)
                    torch.testing.assert_close(
                        restored_model.weight, model.weight, rtol=0.0, atol=0.0
                    )

    def test_estimate_likelihood_keeps_uniform_stratification_across_batches(
        self,
    ) -> None:
        with _scoped_text_env():
            eval_mod = importlib.import_module("logic.evaluate")
            flow_mod = importlib.import_module("logic.flow")

            recorded_times: List[torch.Tensor] = []

            class _RecordingModel(torch.nn.Module):
                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    recorded_times.append(time.detach().clone())
                    return torch.zeros(*x_t.shape, 5, device=x_t.device)

            n_disc = 8
            epsilon = 1e-3
            n_batches = 6
            dataloader = [
                {"input_ids": torch.zeros((2, 4), dtype=torch.long)}
                for _ in range(n_batches)
            ]
            path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=1.0))
            source = flow_mod.UniformSourceDistribution(vocab_size=5)

            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(502)
                elbo, n_elements = eval_mod.estimate_likelihood(
                    model=_RecordingModel(),
                    dataloader=dataloader,
                    source_distribution=source,
                    path=path,
                    n_discretization=n_disc,
                    device=torch.device("cpu"),
                    batch_size=2,
                    epsilon=epsilon,
                )

            self.assertEqual(int(n_elements.item()), n_batches * n_disc * 2 * 4)
            self.assertTrue(torch.isfinite(elbo).all())
            expected_step = (1.0 - epsilon) / n_disc
            for b in range(n_batches):
                batch_times = torch.stack(
                    recorded_times[b * n_disc : (b + 1) * n_disc], dim=0
                )
                for col in range(2):
                    sorted_t, _ = torch.sort(batch_times[:, col])
                    gaps = torch.diff(sorted_t)
                    torch.testing.assert_close(
                        gaps,
                        torch.full_like(gaps, expected_step),
                        rtol=0.0,
                        atol=1e-5,
                    )

    def test_checkpointing_load_model_from_path_respects_explicit_file(self) -> None:
        class _DummyTransformer(torch.nn.Module):
            def __init__(self, config: Any, vocab_size: int, masked: bool) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        model_stub = types.ModuleType("model")
        model_stub.Transformer = _DummyTransformer  # type: ignore[attr-defined]
        omegaconf_stub = types.ModuleType("omegaconf")
        omegaconf_stub.OmegaConf = object  # type: ignore[attr-defined]

        with _scoped_text_env({"model": model_stub, "omegaconf": omegaconf_stub}):
            ckpt_mod = importlib.import_module("utils.checkpointing")
            flow_mod = importlib.import_module("logic.flow")

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_dir = Path(tmpdir) / "checkpoints"
                ckpt_dir.mkdir(parents=True)
                default_ckpt = ckpt_dir / "checkpoint.pth"
                custom_ckpt = ckpt_dir / "custom_step_100.pth"
                torch.save({"model": {"weight": torch.tensor([1.0])}}, default_ckpt)
                torch.save({"model": {"weight": torch.tensor([5.0])}}, custom_ckpt)

                source = flow_mod.UniformSourceDistribution(vocab_size=10)
                loaded_custom = ckpt_mod.load_model_from_path(
                    work_dir=str(custom_ckpt),
                    source_distribution=source,
                    device=torch.device("cpu"),
                    vocab_size=10,
                    cfg={},
                )
                torch.testing.assert_close(
                    loaded_custom.weight, torch.tensor([5.0]), rtol=0.0, atol=0.0
                )

                loaded_default = ckpt_mod.load_model_from_path(
                    work_dir=tmpdir,
                    source_distribution=source,
                    device=torch.device("cpu"),
                    vocab_size=10,
                    cfg={},
                )
                torch.testing.assert_close(
                    loaded_default.weight, torch.tensor([1.0]), rtol=0.0, atol=0.0
                )

                # Passing a checkpoint file path to get_work_dirs must resolve root &
                # samples to directories rather than treating the .pth file as a dir.
                work_dirs = ckpt_mod.get_work_dirs(str(custom_ckpt), rank=0)
                self.assertEqual(work_dirs.root, Path(tmpdir))
                self.assertEqual(work_dirs.checkpoint, custom_ckpt)
                self.assertEqual(work_dirs.samples, Path(tmpdir) / "samples")
                self.assertTrue(work_dirs.samples.is_dir())

    def test_training_step_upcasts_bfloat16_logits_for_generalized_kl_and_lr_schedule(
        self,
    ) -> None:
        omegaconf_stub = types.ModuleType("omegaconf")
        dictconfig_stub = types.ModuleType("omegaconf.dictconfig")
        dictconfig_stub.DictConfig = Any  # type: ignore[attr-defined]
        logging_stub = types.ModuleType("utils.logging")
        logging_stub.TrainLogger = Any  # type: ignore[attr-defined]
        utils_stub = types.ModuleType("utils")
        utils_stub.__path__ = []  # type: ignore[attr-defined]
        data_stub = types.ModuleType("data")
        data_stub.DataState = Any  # type: ignore[attr-defined]

        with _scoped_text_env(
            {
                "omegaconf": omegaconf_stub,
                "omegaconf.dictconfig": dictconfig_stub,
                "utils": utils_stub,
                "utils.logging": logging_stub,
                "data": data_stub,
            }
        ):
            train_mod = importlib.import_module("logic.training")
            state_mod = importlib.import_module("logic.state")

            # Verify _get_lr handles warmup=0 and step >= n_iters without ZeroDivisionError.
            self.assertAlmostEqual(
                train_mod._get_lr(
                    lr=1e-3, step=0, warmup=0, n_iters=10, eta_min_ratio=0.1
                ),
                1e-3,
                places=12,
            )
            self.assertAlmostEqual(
                train_mod._get_lr(
                    lr=1e-3, step=10, warmup=0, n_iters=10, eta_min_ratio=0.1
                ),
                1e-4,
                places=12,
            )

            # Craft bfloat16 logits where aligned token has p ~ 0.9985 (rounds to 1.0 in bf16
            # under exp(log_softmax) if not upcast to float32 before MixturePathGeneralizedKL).
            class _BF16LogitsModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.dummy = torch.nn.Parameter(torch.zeros(1))

                def forward(
                    self, x_t: torch.Tensor, time: torch.Tensor
                ) -> torch.Tensor:
                    # With V=2, logits=[6.5, 0.0] gives softmax[0] ~= 0.9985 in fp32,
                    # which rounds to 1.0 in bfloat16.
                    base = torch.tensor(
                        [6.5, 0.0], dtype=torch.bfloat16, device=x_t.device
                    )
                    return (
                        base.view(1, 1, 2).expand(*x_t.shape, 2)
                        + self.dummy.to(torch.bfloat16) * 0.0
                    )

            path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=1.0))
            loss_fn = MixturePathGeneralizedKL(path=path)
            model = _BF16LogitsModel()
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            state = state_mod.TrainState(
                model=model, optimizer=opt, step=1, data_state=None
            )
            scaler = torch.amp.GradScaler("cuda", enabled=False)

            # Force x_0 == x_1 == 0 so x_t == x_1 == 0 at all tokens; aligned penalty is
            # (1 - p(0)) / (1 - t) > 0 in float32, whereas bfloat16 rounds p(0) -> 1.0 (loss == 0).
            class _ZeroSource:
                def sample_like(self, tensor_like: torch.Tensor) -> torch.Tensor:
                    return torch.zeros_like(tensor_like)

            batch_iter = iter([{"input_ids": torch.zeros((2, 4), dtype=torch.long)}])
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(503)
                loss_val = train_mod.step(
                    state=state,
                    loss_fn=loss_fn,
                    path=path,
                    scaler=scaler,
                    iterator=batch_iter,
                    device=torch.device("cpu"),
                    source_distribution=_ZeroSource(),
                    logger=None,
                    training=False,
                    time_epsilon=1e-3,
                )
            self.assertGreater(loss_val.item(), 0.0)

            # reduction="none" loss functions must reduce to a scalar and support backward.
            @dataclass
            class _OptimParams:
                lr: float = 1e-3
                warmup: int = 0
                n_iters: int = 10
                eta_min_ratio: float = 0.1
                log_lr_every: int = 1
                grad_clip: float = 1.0

            class _NoOpLogger:
                def log_lr(self, *args: Any, **kwargs: Any) -> None:
                    pass

            optim_params = _OptimParams()
            for non_scalar_fn in (
                torch.nn.CrossEntropyLoss(reduction="none"),
                MixturePathGeneralizedKL(path=path, reduction="none"),
            ):
                batch_iter_ns = iter(
                    [{"input_ids": torch.zeros((2, 4), dtype=torch.long)}]
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(504)
                    scalar_loss = train_mod.step(
                        state=state,
                        loss_fn=non_scalar_fn,
                        path=path,
                        scaler=scaler,
                        iterator=batch_iter_ns,
                        device=torch.device("cpu"),
                        source_distribution=_ZeroSource(),
                        logger=_NoOpLogger(),
                        training=True,
                        optim_params=optim_params,
                        time_epsilon=1e-3,
                    )
                self.assertEqual(scalar_loss.ndim, 0)

    def test_stateful_sampler_multiworker_consumed_cursor_and_compiled_unwrap(
        self,
    ) -> None:
        rng_devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with torch.random.fork_rng(devices=rng_devices):
            torch.default_generator.manual_seed(505)
            data_utils = _load_module_from_file(
                "_text_data_utils_mw", os.path.join(_TEXT_DIR, "data", "utils.py")
            )
            dataset = torch.utils.data.TensorDataset(torch.arange(20))
            sampler = data_utils.StatefulDistributedSampler(
                dataset=dataset, num_replicas=1, rank=0, shuffle=False
            )
            loader = data_utils.cycle_loader(
                torch.utils.data.DataLoader(
                    dataset,
                    batch_size=2,
                    sampler=sampler,
                    num_workers=2,
                )
            )
            first_batch = next(loader)
            self.assertEqual(first_batch[0].tolist(), [0, 1])
            # Multi-worker prefetch advances sampler.yielded past 2, but state_dict
            # must record the consumed cursor (2), not prefetched yields.
            ckpt = sampler.state_dict()
            self.assertEqual(ckpt["yielded"], 2)
            loader.close()

            resumed_sampler = data_utils.StatefulDistributedSampler(
                dataset=dataset, num_replicas=1, rank=0, shuffle=False
            )
            resumed_sampler.load_state_dict(ckpt)
            # Checkpointing BEFORE stepping the restored iterator must preserve cursor.
            self.assertEqual(resumed_sampler.state_dict()["yielded"], 2)
            resumed_loader = data_utils.cycle_loader(
                torch.utils.data.DataLoader(
                    dataset,
                    batch_size=2,
                    sampler=resumed_sampler,
                    num_workers=2,
                )
            )
            self.assertEqual(resumed_sampler.state_dict()["yielded"], 2)
            second_batch = next(resumed_loader)
            self.assertEqual(second_batch[0].tolist(), [2, 3])
            resumed_loader.close()

            # drop_last=True epoch wrap-around must reset consumed cursor to 0 at
            # epoch boundary so epoch 2 resumes cleanly without off-by-one drift.
            short_ds = torch.utils.data.TensorDataset(torch.arange(5))
            dl_sampler = data_utils.StatefulDistributedSampler(
                dataset=short_ds, num_replicas=1, rank=0, shuffle=False
            )
            dl_loader = data_utils.cycle_loader(
                torch.utils.data.DataLoader(
                    short_ds,
                    batch_size=2,
                    sampler=dl_sampler,
                    num_workers=2,
                    drop_last=True,
                )
            )
            cursors = []
            for _ in range(4):
                next(dl_loader)
                cursors.append(dl_sampler.state_dict()["yielded"])
            dl_loader.close()
            self.assertEqual(cursors, [2, 4, 2, 4])

            # Shuffled mid-epoch resume after epoch 0 must persist and restore
            # sampler.epoch so resumed batches match an uninterrupted shuffled run.
            shuf_ds = torch.utils.data.TensorDataset(torch.arange(10))
            full_s = data_utils.StatefulDistributedSampler(
                shuf_ds, num_replicas=1, rank=0, shuffle=True, seed=17
            )
            full_it = data_utils.cycle_loader(
                torch.utils.data.DataLoader(shuf_ds, batch_size=2, sampler=full_s)
            )
            # Consume full epoch 0 (5 batches = 10 items) + 2 batches of epoch 1 (4 items).
            full_prefix = [next(full_it)[0].tolist() for _ in range(7)]
            shuf_ckpt = full_s.state_dict()
            self.assertEqual(shuf_ckpt["epoch"], 1)
            self.assertEqual(shuf_ckpt["yielded"], 4)
            full_suffix = [next(full_it)[0].tolist() for _ in range(8)]
            # Verify epoch 1 differs from epoch 0 (proving shuffle actually changed).
            self.assertNotEqual(full_prefix[:5], full_prefix[5:] + full_suffix[:3])

            resumed_s = data_utils.StatefulDistributedSampler(
                shuf_ds, num_replicas=1, rank=0, shuffle=True, seed=17
            )
            resumed_s.load_state_dict(shuf_ckpt)
            resumed_it = data_utils.cycle_loader(
                torch.utils.data.DataLoader(shuf_ds, batch_size=2, sampler=resumed_s)
            )
            resumed_suffix = [next(resumed_it)[0].tolist() for _ in range(8)]
            self.assertEqual(resumed_suffix, full_suffix)
            for bad_ep in (-1, True, 1.5):
                with self.assertRaises(ValueError):
                    resumed_s.load_state_dict({"yielded": 0, "epoch": bad_ep})

            # Verify TrainState unwraps _orig_mod (compiled non-DDP), preserves scaler + RNG.
            @dataclass
            class _SplitState:
                dataset: Any
                sampler: Any

            @dataclass
            class _DataState:
                train: _SplitState
                test: _SplitState

            class _CompiledWrapper(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module) -> None:
                    super().__init__()
                    self._orig_mod = inner

            class _DummyScaler:
                def __init__(self, scale: float) -> None:
                    self.scale = scale

                def state_dict(self):
                    return {"scale": self.scale}

                def load_state_dict(self, state):
                    self.scale = state["scale"]

            data_stub = types.ModuleType("data")
            data_stub.DataState = _DataState  # type: ignore[attr-defined]
            with _scoped_text_env({"data": data_stub}):
                state_mod = importlib.import_module("logic.state")
                inner = torch.nn.Linear(3, 2)
                wrapped = _CompiledWrapper(inner)
                opt = torch.optim.SGD(inner.parameters(), lr=0.01)
                scaler = _DummyScaler(512.0)
                s_tr = data_utils.StatefulDistributedSampler(
                    dataset=dataset, num_replicas=1, rank=0, shuffle=False
                )
                s_te = data_utils.StatefulDistributedSampler(
                    dataset=dataset, num_replicas=1, rank=0, shuffle=False
                )
                ts = state_mod.TrainState(
                    model=wrapped,
                    optimizer=opt,
                    step=4,
                    data_state=_DataState(
                        _SplitState(None, s_tr), _SplitState(None, s_te)
                    ),
                    scaler=scaler,
                    optim_schedule={"lr": 0.002, "warmup": 1, "eta_min_ratio": 0.1},
                )
                with tempfile.TemporaryDirectory() as tmpdir:
                    ckpt_path = Path(tmpdir) / "checkpoints" / "checkpoint.pth"
                    ts.save_checkpoint(ckpt_path, rank=0)
                    expected_draw = torch.randn(4)
                    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    self.assertTrue(
                        all(not k.startswith("_orig_mod.") for k in saved["model"])
                    )
                    # Eager reload into unwrapped inner model restores weights, scaler, and RNG.
                    eager = torch.nn.Linear(3, 2)
                    eager_opt = torch.optim.SGD(eager.parameters(), lr=0.01)
                    eager_scaler = _DummyScaler(1.0)
                    ts2 = state_mod.TrainState(
                        model=eager,
                        optimizer=eager_opt,
                        step=1,
                        data_state=_DataState(
                            _SplitState(None, s_tr), _SplitState(None, s_te)
                        ),
                        scaler=eager_scaler,
                    )
                    torch.default_generator.manual_seed(999)
                    ts2.restore_checkpoint(
                        ckpt_path, device=torch.device("cpu"), rank=0
                    )
                    self.assertEqual(ts2.step, 4)
                    self.assertEqual(eager_scaler.scale, 512.0)
                    self.assertEqual(
                        ts2.optim_schedule,
                        {"lr": 0.002, "warmup": 1, "eta_min_ratio": 0.1},
                    )
                    torch.testing.assert_close(
                        eager.weight, inner.weight, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        torch.randn(4), expected_draw, rtol=0, atol=0
                    )
                    # Non-zero ranks must receive distinct RNG streams on resume.
                    ts2.restore_checkpoint(
                        ckpt_path, device=torch.device("cpu"), rank=1
                    )
                    rank1_draw = torch.randn(4)
                    ts2.restore_checkpoint(
                        ckpt_path, device=torch.device("cpu"), rank=2
                    )
                    rank2_draw = torch.randn(4)
                    self.assertFalse(torch.equal(rank1_draw, expected_draw))
                    self.assertFalse(torch.equal(rank1_draw, rank2_draw))

                    # Legacy v1, future v3, missing/fractional world_size, fractional
                    # step, and out-of-bounds/fractional sampler cursors must all fail.
                    for bad_name, mutator in (
                        ("legacy_v1", lambda p: p.pop("checkpoint_version", None)),
                        (
                            "float_v2",
                            lambda p: p.__setitem__("checkpoint_version", 2.0),
                        ),
                        ("future_v3", lambda p: p.__setitem__("checkpoint_version", 3)),
                        ("missing_ws", lambda p: p.pop("world_size", None)),
                        ("frac_ws", lambda p: p.__setitem__("world_size", 1.5)),
                        ("ws2", lambda p: p.__setitem__("world_size", 2)),
                        ("frac_step", lambda p: p.__setitem__("step", 2.5)),
                        (
                            "oob_cursor",
                            lambda p: p.__setitem__("train_sampler", {"yielded": 42}),
                        ),
                        (
                            "frac_cursor",
                            lambda p: p.__setitem__("train_sampler", {"yielded": 2.75}),
                        ),
                    ):
                        bad_ckpt = Path(tmpdir) / "checkpoints" / f"{bad_name}.pth"
                        bad_payload = dict(saved)
                        mutator(bad_payload)
                        torch.save(bad_payload, bad_ckpt)
                        with self.subTest(bad_case=bad_name), self.assertRaises(
                            ValueError
                        ):
                            ts2.restore_checkpoint(
                                bad_ckpt, device=torch.device("cpu"), rank=0
                            )

                    # Non-dict checkpoint payload must raise ValueError, not AttributeError.
                    nondict_ckpt = Path(tmpdir) / "checkpoints" / "nondict.pth"
                    torch.save([1, 2, 3], nondict_ckpt)
                    with self.assertRaises(ValueError):
                        ts2.restore_checkpoint(
                            nondict_ckpt, device=torch.device("cpu"), rank=0
                        )

                    # Missing explicit checkpoint with require_exists=True must fail fast.
                    missing_ckpt = Path(tmpdir) / "checkpoints" / "typo.pth"
                    with self.assertRaises(FileNotFoundError):
                        ts2.restore_checkpoint(
                            missing_ckpt,
                            device=torch.device("cpu"),
                            rank=0,
                            require_exists=True,
                        )
                    self.assertFalse(missing_ckpt.exists())

    @unittest.skipUnless(
        importlib.util.find_spec("omegaconf") is not None,
        "Requires optional omegaconf",
    )
    def test_resolve_resume_config_overrides_and_guards(self) -> None:
        omegaconf_mod = importlib.import_module("omegaconf")
        OmegaConf = omegaconf_mod.OmegaConf
        open_dict = omegaconf_mod.open_dict

        hydra_stub = types.ModuleType("hydra")
        hydra_stub.main = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
        hc_stub = types.ModuleType("hydra.core.hydra_config")
        hc_stub.HydraConfig = object  # type: ignore[attr-defined]
        ht_stub = types.ModuleType("hydra.types")
        ht_stub.RunMode = object  # type: ignore[attr-defined]
        train_stub = types.ModuleType("train")
        train_stub.run_mp_training = lambda *a, **kw: None  # type: ignore[attr-defined]
        model_stub = types.ModuleType("model")
        model_stub.Transformer = object  # type: ignore[attr-defined]
        with _scoped_text_env(
            {
                "hydra": hydra_stub,
                "hydra.core": types.ModuleType("hydra.core"),
                "hydra.core.hydra_config": hc_stub,
                "hydra.types": ht_stub,
                "train": train_stub,
                "model": model_stub,
                **_make_hydra_override_parser_stubs(),
            }
        ), tempfile.TemporaryDirectory() as tmpdir:
            hydra_dir = Path(tmpdir) / ".hydra"
            hydra_dir.mkdir(parents=True)
            ckpt_dir = Path(tmpdir) / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "checkpoint.pth").write_bytes(b"stub")
            OmegaConf.save(
                OmegaConf.create(
                    {
                        "optim": {"n_iters": 100, "lr": 1e-4},
                        "training": {"snapshot": 50},
                        "logging": {"group": "g1", "tag": "t1"},
                    }
                ),
                hydra_dir / "config.yaml",
            )
            run_mod = importlib.import_module("run_train")
            # Missing explicit checkpoint path must fail before spawning workers.
            typo_ckpt = str(ckpt_dir / "typo.pth")
            with self.assertRaises(FileNotFoundError):
                run_mod.resolve_resume_config(
                    OmegaConf.create({"load_dir": typo_ckpt}),
                    task_overrides=["+load_dir=" + typo_ckpt],
                )
            self.assertFalse(Path(typo_ckpt).exists())
            # Also verify nested struct mode preservation and ~key deletes.
            orig_load = run_mod.checkpointing.load_cfg_from_path

            def _load_strict(path: str):
                loaded = orig_load(path)
                OmegaConf.set_struct(loaded, True)
                OmegaConf.set_struct(loaded.optim, True)
                return loaded

            with patch.object(
                run_mod.checkpointing,
                "load_cfg_from_path",
                side_effect=_load_strict,
            ):
                merged_cfg, work_dir = run_mod.resolve_resume_config(
                    OmegaConf.create({"load_dir": tmpdir}),
                    task_overrides=[
                        "+load_dir=" + tmpdir,
                        "optim.n_iters=500",
                        "+logging.new_field=42",
                        "~logging.group=g1",
                        "~logging.tag",
                        "+logging.tag=t2",
                    ],
                )
            self.assertEqual(work_dir, tmpdir)
            self.assertEqual(merged_cfg.optim.n_iters, 500)
            self.assertEqual(merged_cfg.optim.lr, 1e-4)
            self.assertEqual(merged_cfg.logging.new_field, 42)
            self.assertNotIn("group", merged_cfg.logging)
            self.assertEqual(merged_cfg.logging.tag, "t2")
            self.assertTrue(OmegaConf.is_struct(merged_cfg))
            self.assertTrue(merged_cfg.optim._get_node_flag("struct"))
            self.assertIsNone(merged_cfg.training._get_node_flag("struct"))
            self.assertEqual(list(merged_cfg._resume_optim_overrides), ["n_iters"])
            # Resuming without any optim.* override must not set _resume_optim_overrides.
            with patch.object(
                run_mod.checkpointing,
                "load_cfg_from_path",
                side_effect=_load_strict,
            ):
                plain_cfg, _ = run_mod.resolve_resume_config(
                    OmegaConf.create({"load_dir": tmpdir}),
                    task_overrides=["+load_dir=" + tmpdir],
                )
            self.assertNotIn("_resume_optim_overrides", plain_cfg)
            # Explicit optimizer overrides are recorded individually so a later
            # resume without optimizer overrides does not clobber saved state.
            with patch.object(
                run_mod.checkpointing,
                "load_cfg_from_path",
                side_effect=_load_strict,
            ):
                opt_cfg, _ = run_mod.resolve_resume_config(
                    OmegaConf.create({"load_dir": tmpdir}),
                    task_overrides=[
                        "+load_dir=" + tmpdir,
                        "optim.lr=5e-4",
                        "optim.weight_decay=0.123",
                    ],
                )
            self.assertEqual(
                list(opt_cfg._resume_optim_overrides), ["lr", "weight_decay"]
            )
            # Grouped optim overrides (both spaced and compact Hydra dict syntax,
            # across both directory and explicit .pth checkpoint load_dir) must record
            # individual overridden keys.
            for target_load in (tmpdir, str(ckpt_dir / "checkpoint.pth")):
                for grouped_ov in (
                    "optim={lr: 0.01, weight_decay: 0.5}",
                    "optim={lr:0.01,weight_decay:0.5}",
                ):
                    with self.subTest(
                        target_load=target_load, grouped_ov=grouped_ov
                    ), patch.object(
                        run_mod.checkpointing,
                        "load_cfg_from_path",
                        side_effect=_load_strict,
                    ):
                        grp_cfg, _ = run_mod.resolve_resume_config(
                            OmegaConf.create({"load_dir": target_load}),
                            task_overrides=["+load_dir=" + target_load, grouped_ov],
                        )
                    self.assertEqual(
                        sorted(grp_cfg._resume_optim_overrides), ["lr", "weight_decay"]
                    )
                    self.assertAlmostEqual(grp_cfg.optim.lr, 0.01, places=8)
                    self.assertAlmostEqual(grp_cfg.optim.weight_decay, 0.5, places=8)

            # Incompatible flow/model/data-layout & invalid/unknown optim overrides must fail.
            for bad_override in (
                "flow.exponent=2",
                "flow={exponent:2}",
                "model.length=4",
                "model={length:4}",
                "model.compile=bad",
                "data.train=other",
                "data.num_workers=2",
                "data={num_workers:2}",
                "~flow.exponent",
                "~optim",
                "~optim.lr",
                "+optim.lrr=0.01",
                "++optim.lrr=0.01",
                "optim={typo:0.01}",
                "optim.eta_min_ratio=1.5",
                "optim.lr=-1.0",
                "optim.n_iters=0",
                "optim.fused=1",
                "optim.beta1=1.0",
                "optim.weight_decay=-0.1",
            ):
                with self.subTest(bad_override=bad_override), patch.object(
                    run_mod.checkpointing,
                    "load_cfg_from_path",
                    side_effect=_load_strict,
                ), self.assertRaises(ValueError):
                    run_mod.resolve_resume_config(
                        OmegaConf.create({"load_dir": tmpdir}),
                        task_overrides=["+load_dir=" + tmpdir, bad_override],
                    )

            # OmegaConf interpolations across saved/overridden keys must resolve
            # against the complete merged config before validation, and freeze as scalars.
            with patch.object(
                run_mod.checkpointing,
                "load_cfg_from_path",
                side_effect=_load_strict,
            ):
                interp_cfg, _ = run_mod.resolve_resume_config(
                    OmegaConf.create({"load_dir": tmpdir}),
                    task_overrides=[
                        "+load_dir=" + tmpdir,
                        "optim.warmup=${training.snapshot}",
                        "training.snapshot=500",
                        "optim.lr=${optim.eps}",
                        "optim.eps=0.125",
                        "optim.eta_min_ratio=${optim.beta1}",
                        "optim.beta1=0.5",
                        "+my_compile=true",
                        "model.compile=${my_compile}",
                    ],
                )
            self.assertEqual(interp_cfg.optim.warmup, 500)
            self.assertAlmostEqual(interp_cfg.optim.lr, 0.125, places=8)
            self.assertAlmostEqual(interp_cfg.optim.eta_min_ratio, 0.5, places=8)
            self.assertIs(interp_cfg.model.compile, True)
            self.assertIs(type(interp_cfg.optim.beta1), float)
            # Mutating referenced keys afterward must not change frozen overrides.
            interp_cfg.training.snapshot = 123
            self.assertEqual(interp_cfg.optim.warmup, 500)

            for bad_interp in (
                ["optim.warmup=${training.snapshot}", "training.snapshot=-2"],
                ["+my_compile=bad", "model.compile=${my_compile}"],
            ):
                with self.subTest(bad_interp=bad_interp), patch.object(
                    run_mod.checkpointing,
                    "load_cfg_from_path",
                    side_effect=_load_strict,
                ), self.assertRaises(ValueError):
                    run_mod.resolve_resume_config(
                        OmegaConf.create({"load_dir": tmpdir}),
                        task_overrides=["+load_dir=" + tmpdir] + bad_interp,
                    )

            with open_dict(merged_cfg):
                merged_cfg.training.extra = 99
            self.assertEqual(merged_cfg.training.extra, 99)

            # Same-dir relaunch via real run_train.main (WITHOUT load_dir) with real
            # OmegaConf: spaced grouped optim overrides must record _resume_optim_overrides,
            # while unspaced malformed grouped overrides and invalid values must fail loud.
            captured_relaunch: List[Any] = []
            relaunch_base = OmegaConf.create(
                {
                    "compute": {"ngpus": 1},
                    "optim": {
                        "lr": 0.002,
                        "weight_decay": 0.5,
                        "n_iters": 8,
                        "eta_min_ratio": 0.1,
                        "beta1": 0.9,
                        "beta2": 0.95,
                    },
                }
            )
            # Same-dir relaunch via real run_train.main (WITHOUT load_dir) with real
            # OmegaConf: both spaced and unspaced valid Hydra dict overrides must record
            # _resume_optim_overrides, while invalid values must fail loud.
            for grouped_task in (
                ["optim={lr: 0.002, weight_decay: 0.5}"],
                ["optim={lr:0.002,weight_decay:0.5}"],
            ):
                captured_relaunch.clear()
                with self.subTest(grouped_relaunch=grouped_task), patch.object(
                    run_mod,
                    "HydraConfig",
                    types.SimpleNamespace(
                        get=lambda t=grouped_task: types.SimpleNamespace(
                            mode="RUN",
                            run=types.SimpleNamespace(dir=tmpdir),
                            overrides=types.SimpleNamespace(task=t),
                        )
                    ),
                ), patch.object(
                    run_mod, "RunMode", types.SimpleNamespace(RUN="RUN")
                ), patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda *a, **kw: captured_relaunch.append(kw["cfg"]),
                ):
                    run_mod.main(OmegaConf.create(relaunch_base))
                self.assertEqual(len(captured_relaunch), 1)
                self.assertEqual(
                    sorted(captured_relaunch[0]._resume_optim_overrides),
                    ["lr", "weight_decay"],
                )

            for bad_task, bad_field_val in (
                (["optim.eta_min_ratio=1.5"], ("eta_min_ratio", 1.5)),
                (["optim.beta1=false"], ("beta1", False)),
            ):
                bad_cfg = OmegaConf.create(relaunch_base)
                if bad_field_val is not None:
                    bad_cfg.optim[bad_field_val[0]] = bad_field_val[1]
                with self.subTest(bad_relaunch=bad_task), patch.object(
                    run_mod,
                    "HydraConfig",
                    types.SimpleNamespace(
                        get=lambda t=bad_task: types.SimpleNamespace(
                            mode="RUN",
                            run=types.SimpleNamespace(dir=tmpdir),
                            overrides=types.SimpleNamespace(task=t),
                        )
                    ),
                ), patch.object(
                    run_mod, "RunMode", types.SimpleNamespace(RUN="RUN")
                ), self.assertRaises(
                    ValueError
                ):
                    run_mod.main(bad_cfg)

    def test_resolve_resume_config_core_override_logic_without_omegaconf(self) -> None:
        """Exercise real run_train.resolve_resume_config even in minimal CI without omegaconf."""

        class _ShimDictConfig(dict):
            def __init__(self, data: dict, struct: Optional[bool] = None) -> None:
                super().__init__()
                self._struct = struct
                for k, v in data.items():
                    self[k] = _ShimDictConfig(v) if isinstance(v, dict) else v

            def __getattr__(self, name: str) -> Any:
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name: str, value: Any) -> None:
                if name.startswith("_") and name != "_resume_optim_overrides":
                    super().__setattr__(name, value)
                else:
                    self[name] = value

            def _get_node(self, key: str) -> Any:
                return self[key]

            def _get_node_flag(self, flag: str) -> Optional[bool]:
                return self._struct if flag == "struct" else None

        def _parse_scalar(raw: str) -> Any:
            s = raw.strip()
            if s in ("true", "True"):
                return True
            if s in ("false", "False"):
                return False
            if s in ("null", "None"):
                return None
            try:
                return int(s)
            except ValueError:
                pass
            try:
                return float(s)
            except ValueError:
                return s

        def _from_dotlist(items: List[str]) -> _ShimDictConfig:
            root = _ShimDictConfig({})
            for item in items:
                k, _, raw_v = item.partition("=")
                raw_v = raw_v.strip()
                val: Any
                if raw_v.startswith("{") and raw_v.endswith("}"):
                    inner = raw_v[1:-1].strip()
                    mapping: dict = {}
                    for part in inner.split(",") if inner else []:
                        part = part.strip()
                        if ": " in part:
                            mk, mv = part.split(": ", 1)
                            mapping[mk.strip()] = _parse_scalar(mv)
                        else:
                            # Mimic OmegaConf YAML parsing of unspaced `k:v`: literal key with None.
                            mapping[part] = None
                    val = _ShimDictConfig(mapping)
                else:
                    val = _parse_scalar(raw_v)
                node = root
                parts = k.split(".")
                for p in parts[:-1]:
                    if p not in node or not isinstance(node[p], _ShimDictConfig):
                        node[p] = _ShimDictConfig({})
                    node = node[p]
                node[parts[-1]] = val
            return root

        def _merge(base: _ShimDictConfig, over: _ShimDictConfig) -> _ShimDictConfig:
            out = _ShimDictConfig(
                {
                    k: (
                        _merge(v, _ShimDictConfig({}))
                        if isinstance(v, _ShimDictConfig)
                        else v
                    )
                    for k, v in base.items()
                },
                struct=base._struct,
            )
            for k, v in over.items():
                if (
                    k in out
                    and isinstance(out[k], _ShimDictConfig)
                    and isinstance(v, _ShimDictConfig)
                ):
                    out[k] = _merge(out[k], v)
                else:
                    out[k] = v
            return out

        class _ShimOmegaConf:
            @staticmethod
            def create(obj: dict) -> _ShimDictConfig:
                return _ShimDictConfig(obj)

            @staticmethod
            def set_struct(node: _ShimDictConfig, val: Optional[bool]) -> None:
                node._struct = val

            @staticmethod
            def is_struct(node: _ShimDictConfig) -> Optional[bool]:
                return node._struct

            @staticmethod
            def from_dotlist(items: List[str]) -> _ShimDictConfig:
                return _from_dotlist(items)

            @staticmethod
            def merge(a: _ShimDictConfig, b: _ShimDictConfig) -> _ShimDictConfig:
                return _merge(a, b)

        @contextmanager
        def _shim_open_dict(node: _ShimDictConfig) -> Iterator[None]:
            prev = node._struct
            node._struct = False
            try:
                yield
            finally:
                node._struct = prev

        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = _ShimOmegaConf  # type: ignore[attr-defined]
        oc_stub.open_dict = _shim_open_dict  # type: ignore[attr-defined]
        oc_dc_stub = types.ModuleType("omegaconf.dictconfig")
        oc_dc_stub.DictConfig = _ShimDictConfig  # type: ignore[attr-defined]
        hydra_stub = types.ModuleType("hydra")
        hydra_stub.main = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
        hc_stub = types.ModuleType("hydra.core.hydra_config")
        hc_stub.HydraConfig = object  # type: ignore[attr-defined]
        ht_stub = types.ModuleType("hydra.types")
        ht_stub.RunMode = object  # type: ignore[attr-defined]
        train_stub = types.ModuleType("train")
        train_stub.run_mp_training = lambda *a, **kw: None  # type: ignore[attr-defined]
        model_stub = types.ModuleType("model")
        model_stub.Transformer = object  # type: ignore[attr-defined]

        with _scoped_text_env(
            {
                "omegaconf": oc_stub,
                "omegaconf.dictconfig": oc_dc_stub,
                "hydra": hydra_stub,
                "hydra.core": types.ModuleType("hydra.core"),
                "hydra.core.hydra_config": hc_stub,
                "hydra.types": ht_stub,
                "train": train_stub,
                "model": model_stub,
                **_make_hydra_override_parser_stubs(),
            }
        ), tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "checkpoint.pth").write_bytes(b"stub")
            run_mod = importlib.import_module("run_train")

            def _fake_load(_path: str) -> _ShimDictConfig:
                loaded = _ShimDictConfig(
                    {
                        "optim": {"n_iters": 100, "lr": 1e-4},
                        "training": {"snapshot": 50},
                        "logging": {"group": "g1", "tag": "t1"},
                        "compute": {"ngpus": 1},
                    },
                    struct=True,
                )
                loaded["optim"]._struct = True
                return loaded

            # Missing explicit checkpoint fails fast before spawn.
            with self.assertRaises(FileNotFoundError):
                run_mod.resolve_resume_config(
                    _ShimDictConfig({"load_dir": str(ckpt_dir / "typo.pth")}),
                    task_overrides=["+load_dir=" + str(ckpt_dir / "typo.pth")],
                )

            with patch.object(
                run_mod.checkpointing, "load_cfg_from_path", side_effect=_fake_load
            ):
                merged, wd = run_mod.resolve_resume_config(
                    _ShimDictConfig({"load_dir": tmpdir}),
                    task_overrides=[
                        "+load_dir=" + tmpdir,
                        "optim.n_iters=500",
                        "~logging.group=g1",
                        "~logging.tag",
                        "+logging.tag=t2",
                    ],
                )
                self.assertEqual(wd, tmpdir)
                self.assertEqual(merged.optim.n_iters, 500)
                self.assertNotIn("group", merged.logging)
                self.assertEqual(merged.logging.tag, "t2")
                self.assertTrue(merged._get_node_flag("struct"))
                self.assertTrue(merged.optim._get_node_flag("struct"))
                self.assertIsNone(merged.training._get_node_flag("struct"))
                self.assertEqual(list(merged._resume_optim_overrides), ["n_iters"])

                for grouped_ov in (
                    "optim={lr: 0.01, weight_decay: 0.5}",
                    "optim={lr:0.01,weight_decay:0.5}",
                ):
                    grp, _ = run_mod.resolve_resume_config(
                        _ShimDictConfig({"load_dir": tmpdir}),
                        task_overrides=["+load_dir=" + tmpdir, grouped_ov],
                    )
                    self.assertEqual(
                        sorted(grp._resume_optim_overrides), ["lr", "weight_decay"]
                    )
                    self.assertAlmostEqual(grp.optim.lr, 0.01, places=8)
                    self.assertAlmostEqual(grp.optim.weight_decay, 0.5, places=8)

                # Integer zero betas (optim.beta1=0, optim.beta2=0) must normalize to
                # Python floats so torch.optim.AdamW accepts them across PyTorch versions.
                zero_beta_cfg, _ = run_mod.resolve_resume_config(
                    _ShimDictConfig({"load_dir": tmpdir}),
                    task_overrides=[
                        "+load_dir=" + tmpdir,
                        "optim.beta1=0",
                        "optim.beta2=0",
                    ],
                )
                self.assertIs(type(zero_beta_cfg.optim.beta1), float)
                self.assertIs(type(zero_beta_cfg.optim.beta2), float)
                self.assertEqual(zero_beta_cfg.optim.beta1, 0.0)
                self.assertEqual(zero_beta_cfg.optim.beta2, 0.0)
                _ = torch.optim.AdamW(
                    [torch.nn.Parameter(torch.zeros(1))],
                    betas=(zero_beta_cfg.optim.beta1, zero_beta_cfg.optim.beta2),
                )

                for bad_ov in (
                    "flow.exponent=2",
                    "flow={exponent:2}",
                    "model.length=4",
                    "model={length:4}",
                    "model.compile=yes",
                    "data.num_workers=2",
                    "data={num_workers:2}",
                    "~data.train",
                    "~optim",
                    "~optim.lr",
                    "+optim.typo=1",
                    "++optim.typo=1",
                    "optim={typo:0.01}",
                    "optim.eta_min_ratio=1.5",
                    "optim.lr=-1.0",
                    "optim.n_iters=0",
                    "optim.fused=1",
                    "optim.beta1=1.0",
                    "optim.weight_decay=-0.1",
                ):
                    with self.subTest(bad_override=bad_ov), self.assertRaises(
                        ValueError
                    ):
                        run_mod.resolve_resume_config(
                            _ShimDictConfig({"load_dir": tmpdir}),
                            task_overrides=["+load_dir=" + tmpdir, bad_ov],
                        )

                # Calling the real run_train.main(cfg) entrypoint on resume must
                # forward Hydra task overrides into resolve_resume_config and set
                # require_resume_checkpoint before spawning training.
                captured_main: List[Any] = []

                class _FakeHydraCfg:
                    @staticmethod
                    def get() -> Any:
                        return types.SimpleNamespace(
                            mode="RUN",
                            overrides=types.SimpleNamespace(
                                task=["+load_dir=" + tmpdir, "optim.lr=0.002"]
                            ),
                        )

                with patch.object(run_mod, "HydraConfig", _FakeHydraCfg), patch.object(
                    run_mod, "RunMode", types.SimpleNamespace(MULTIRUN="MULTIRUN")
                ), patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda *a, **kw: captured_main.append(kw["cfg"]),
                ):
                    run_mod.main(_ShimDictConfig({"load_dir": tmpdir}))
                self.assertEqual(len(captured_main), 1)
                self.assertAlmostEqual(captured_main[0].optim.lr, 0.002, places=8)
                self.assertTrue(captured_main[0].require_resume_checkpoint)

    def test_run_train_interrupted_periodic_resume_runs_each_step_once(self) -> None:
        """Behavioral loop test: real train.run_train executes [1..5] once across snapshot resume."""
        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)

        def _restore_root_handlers() -> None:
            for handler in list(root_logger.handlers):
                if handler not in orig_handlers:
                    root_logger.removeHandler(handler)
                    handler.close()
            root_logger.handlers[:] = orig_handlers

        self.addCleanup(_restore_root_handlers)

        class _AttrDict(dict):
            def __getattr__(self, name: str) -> Any:
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name: str, value: Any) -> None:
                self[name] = value

        class _Preempt(Exception):
            pass

        @dataclass
        class _Split:
            dataset: Any
            sampler: Any

        @dataclass
        class _DS:
            train: _Split
            test: _Split

        @dataclass
        class _WorkDirs:
            root: Path
            checkpoint: Path
            samples: Path

        class _TinyModel(torch.nn.Module):
            def __init__(self, config: Any, vocab_size: int, masked: bool) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(vocab_size + (1 if masked else 0), 4)
                self.head = torch.nn.Linear(4, vocab_size + (1 if masked else 0))

            def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
                return self.head(self.emb(x_t))

        class _FakeDDP(torch.nn.Module):
            def __init__(self, module: torch.nn.Module, **kwargs: Any) -> None:
                super().__init__()
                self.module = module

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self.module(*args, **kwargs)

        class _FakeTokenizer:
            vocab_size = 8

            @classmethod
            def from_pretrained(cls, _name: str) -> "_FakeTokenizer":
                return cls()

        logger_init_snapshots: List[tuple] = []
        logger_info_cfg_snapshots: List[tuple] = []
        logger_info_messages: List[str] = []

        class _RecordingLogger:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                c = kwargs.get("cfg")
                if c is not None and hasattr(c, "optim"):
                    logger_init_snapshots.append(
                        (
                            float(c.optim.lr),
                            int(c.optim.n_iters),
                            float(c.optim.weight_decay),
                            float(c.optim.beta1),
                            float(c.optim.beta2),
                            float(c.optim.eps),
                        )
                    )

            def info(self, *args: Any, **kwargs: Any) -> None:
                if args:
                    msg = args[0]
                    if hasattr(msg, "optim"):
                        logger_info_cfg_snapshots.append(
                            (
                                float(msg.optim.lr),
                                int(msg.optim.n_iters),
                                float(msg.optim.weight_decay),
                                float(msg.optim.beta1),
                                float(msg.optim.beta2),
                                float(msg.optim.eps),
                            )
                        )
                    else:
                        logger_info_messages.append(str(msg))

            def log_devices(self, *args: Any, **kwargs: Any) -> None:
                pass

            def log_lr(self, *args: Any, **kwargs: Any) -> None:
                pass

            def log_metric(self, *args: Any, **kwargs: Any) -> None:
                pass

            def finish(self, exit_code: Optional[int] = None) -> None:
                pass

        data_utils = _load_module_from_file(
            "_text_data_utils_loop", os.path.join(_TEXT_DIR, "data", "utils.py")
        )
        ds_items = [
            {"input_ids": torch.full((4,), i % 8, dtype=torch.long)} for i in range(24)
        ]

        def _get_data_state(config: Any) -> _DS:
            return _DS(
                train=_Split(
                    dataset=ds_items,
                    sampler=data_utils.StatefulDistributedSampler(
                        ds_items, num_replicas=1, rank=0, shuffle=False
                    ),
                ),
                test=_Split(
                    dataset=ds_items,
                    sampler=data_utils.StatefulDistributedSampler(
                        ds_items, num_replicas=1, rank=0, shuffle=False
                    ),
                ),
            )

        def _get_data_loaders(config: Any, data_state: _DS):
            tr_it = data_utils.cycle_loader(
                torch.utils.data.DataLoader(
                    data_state.train.dataset,
                    batch_size=2,
                    sampler=data_state.train.sampler,
                    num_workers=0,
                )
            )
            te_it = data_utils.cycle_loader(
                torch.utils.data.DataLoader(
                    data_state.test.dataset,
                    batch_size=2,
                    sampler=data_state.test.sampler,
                    num_workers=0,
                )
            )
            return iter(tr_it), iter(te_it)

        data_mod_stub = types.ModuleType("data.data")
        data_mod_stub.get_data_state = _get_data_state  # type: ignore[attr-defined]
        data_mod_stub.get_data_loaders = _get_data_loaders  # type: ignore[attr-defined]
        data_pkg_stub = types.ModuleType("data")
        data_pkg_stub.DataState = _DS  # type: ignore[attr-defined]
        data_pkg_stub.data = data_mod_stub  # type: ignore[attr-defined]
        model_stub = types.ModuleType("model")
        model_stub.Transformer = _TinyModel  # type: ignore[attr-defined]
        tf_stub = types.ModuleType("transformers")
        tf_stub.GPT2TokenizerFast = _FakeTokenizer  # type: ignore[attr-defined]
        tf_tok_stub = types.ModuleType("transformers.tokenization_utils")
        tf_tok_stub.PreTrainedTokenizer = object  # type: ignore[attr-defined]
        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = object  # type: ignore[attr-defined]
        oc_dc_stub = types.ModuleType("omegaconf.dictconfig")
        oc_dc_stub.DictConfig = object  # type: ignore[attr-defined]
        log_stub = types.ModuleType("utils.logging")
        log_stub.TrainLogger = _RecordingLogger  # type: ignore[attr-defined]

        ckpt_stub = types.ModuleType("utils.checkpointing")

        def _get_work_dirs(work_dir: str, rank: int) -> _WorkDirs:
            root = Path(work_dir)
            ckpt = root / "checkpoints" / "checkpoint.pth"
            samples = root / "samples"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            samples.mkdir(parents=True, exist_ok=True)
            return _WorkDirs(root=root, checkpoint=ckpt, samples=samples)

        ckpt_stub.get_work_dirs = _get_work_dirs  # type: ignore[attr-defined]
        dist_utils_stub = types.ModuleType("utils.dist_utils")
        dist_utils_stub.find_free_port = lambda: 29500  # type: ignore[attr-defined]
        cv_stub = types.ModuleType("utils.config_validation")
        cv_stub.validate_if_wandb_enabled = lambda *a, **k: None  # type: ignore[attr-defined]
        utils_stub = types.ModuleType("utils")
        utils_stub.logging = log_stub  # type: ignore[attr-defined]
        utils_stub.checkpointing = ckpt_stub  # type: ignore[attr-defined]
        utils_stub.dist_utils = dist_utils_stub  # type: ignore[attr-defined]
        utils_stub.config_validation = cv_stub  # type: ignore[attr-defined]

        rng_devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with _scoped_text_env(
            {
                "data": data_pkg_stub,
                "data.data": data_mod_stub,
                "model": model_stub,
                "transformers": tf_stub,
                "transformers.tokenization_utils": tf_tok_stub,
                "omegaconf": oc_stub,
                "omegaconf.dictconfig": oc_dc_stub,
                "utils": utils_stub,
                "utils.logging": log_stub,
                "utils.checkpointing": ckpt_stub,
                "utils.dist_utils": dist_utils_stub,
                "utils.config_validation": cv_stub,
            }
        ), torch.random.fork_rng(
            devices=rng_devices
        ), tempfile.TemporaryDirectory() as tmpdir:
            torch.default_generator.manual_seed(701)
            train_entry = importlib.import_module("train")
            step_mod = importlib.import_module("logic.training")
            state_mod = importlib.import_module("logic.state")

            def _make_cfg() -> _AttrDict:
                return _AttrDict(
                    work_dir=tmpdir,
                    logging=_AttrDict(log_freq=999),
                    training=_AttrDict(
                        seed=7,
                        log_freq=999,
                        eval_freq=999,
                        perplexity_freq=999,
                        snapshot=2,
                        batch_size=2,
                    ),
                    eval=_AttrDict(
                        batch_size=2, sample_batch_size=2, perplexity_batch_size=2
                    ),
                    compute=_AttrDict(ngpus=1),
                    data=_AttrDict(num_workers=0),
                    flow=_AttrDict(
                        source_distribution="uniform",
                        scheduler_type="polynomial",
                        exponent=1.0,
                        loss_function="cross_entropy",
                        sampling_steps=2,
                    ),
                    model=_AttrDict(length=4, compile=False),
                    optim=_AttrDict(
                        lr=1e-3,
                        beta1=0.9,
                        beta2=0.999,
                        eps=1e-8,
                        weight_decay=0.0,
                        fused=False,
                        warmup=1,
                        n_iters=5,
                        eta_min_ratio=0.1,
                        log_lr_every=999,
                        grad_clip=1.0,
                    ),
                )

            executed_steps: List[int] = []
            orig_step = step_mod.step
            orig_save = state_mod.TrainState.save_checkpoint
            preempt_after_first_save = [True]

            def _tracked_step(*args: Any, **kwargs: Any) -> torch.Tensor:
                if kwargs.get("training", False):
                    executed_steps.append(int(kwargs["state"].step))
                return orig_step(*args, **kwargs)

            def _preempting_save(self_state: Any, ckpt_dir: Path, rank: int) -> None:
                orig_save(self_state, ckpt_dir, rank)
                if preempt_after_first_save[0]:
                    preempt_after_first_save[0] = False
                    raise _Preempt()

            with patch.object(train_entry, "DDP", _FakeDDP), patch.object(
                train_entry.dist, "all_reduce", lambda *a, **kw: None
            ), patch.object(
                train_entry.dist, "get_world_size", lambda: 1
            ), patch.object(
                train_entry.dist, "barrier", lambda *a, **kw: None
            ), patch.object(
                step_mod, "step", side_effect=_tracked_step
            ), patch.object(
                state_mod.TrainState, "save_checkpoint", _preempting_save
            ):
                # Run 1: interrupts immediately after step 2's periodic snapshot.
                # First verify fresh-run beta validation fails loud on bool/str/out-of-range
                # BEFORE TrainLogger construction, while int 0 normalizes cleanly to float 0.0.
                for bad_field, bad_val in (
                    ("beta1", False),
                    ("beta2", True),
                    ("beta1", "0.8"),
                    ("beta2", 1.0),
                ):
                    bad_cfg = _make_cfg()
                    bad_cfg.optim[bad_field] = bad_val
                    logger_init_snapshots.clear()
                    with self.subTest(bad_beta=(bad_field, bad_val)), self.assertRaises(
                        ValueError
                    ):
                        train_entry.run_train(rank=0, cfg=bad_cfg)
                    self.assertEqual(logger_init_snapshots, [])

                with tempfile.TemporaryDirectory() as zero_dir:
                    zero_cfg = _make_cfg()
                    zero_cfg["work_dir"] = zero_dir
                    zero_cfg.optim.n_iters = 1
                    zero_cfg.optim.snapshot = 1
                    zero_cfg.optim.beta1 = 0
                    zero_cfg.optim.beta2 = 0
                    preempt_after_first_save[0] = False
                    logger_init_snapshots.clear()
                    train_entry.run_train(rank=0, cfg=zero_cfg)
                    self.assertIs(type(zero_cfg.optim.beta1), float)
                    self.assertIs(type(zero_cfg.optim.beta2), float)
                    self.assertEqual(zero_cfg.optim.beta1, 0.0)
                    self.assertEqual(zero_cfg.optim.beta2, 0.0)
                executed_steps.clear()
                preempt_after_first_save[0] = True

                with self.assertRaises(_Preempt):
                    train_entry.run_train(rank=0, cfg=_make_cfg())
                self.assertEqual(executed_steps, [1, 2])
                ckpt_path = Path(tmpdir) / "checkpoints" / "checkpoint.pth"
                mid_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self.assertEqual(mid_ckpt["step"], 3)

                # Run 2: resumes and finishes steps 3..5 without repeating step 2.
                train_entry.run_train(rank=0, cfg=_make_cfg())
                self.assertEqual(executed_steps, [1, 2, 3, 4, 5])
                final_ckpt = torch.load(
                    ckpt_path, map_location="cpu", weights_only=True
                )
                self.assertEqual(final_ckpt["step"], 6)
                adam_steps = [
                    int(v["step"].item())
                    for v in final_ckpt["optimizer"]["state"].values()
                    if "step" in v
                ]
                self.assertTrue(adam_steps)
                self.assertTrue(all(s == 5 for s in adam_steps))

                # Run 3: resuming a completed run executes zero additional steps.
                train_entry.run_train(rank=0, cfg=_make_cfg())
                self.assertEqual(executed_steps, [1, 2, 3, 4, 5])

                # Run 4: resume with explicit optim overrides (n_iters=8, weight_decay=0.5),
                # interrupting after step 6's periodic snapshot, then Run 5: plain resume
                # (with original config n_iters=5, weight_decay=0.0) must preserve both
                # weight_decay=0.5 and the persisted n_iters=8 horizon via _resolve_effective_optim_cfg
                # and _apply_resume_optim_state inside real train.run_train().
                seen_wds: List[float] = []
                orig_tracked = _tracked_step

                def _wd_tracked_step(*args: Any, **kwargs: Any) -> torch.Tensor:
                    if kwargs.get("training", False):
                        seen_wds.append(
                            float(
                                kwargs["state"].optimizer.param_groups[0][
                                    "weight_decay"
                                ]
                            )
                        )
                    return orig_tracked(*args, **kwargs)

                override_cfg = _make_cfg()
                override_cfg.optim.lr = 2e-3
                override_cfg.optim.n_iters = 8
                override_cfg.optim.weight_decay = 0.5
                override_cfg.optim.beta1 = 0.85
                override_cfg.optim.beta2 = 0.99
                override_cfg.optim.eps = 1e-6
                override_cfg._resume_optim_overrides = [
                    "lr",
                    "n_iters",
                    "weight_decay",
                    "beta1",
                    "beta2",
                    "eps",
                ]
                preempt_after_first_save[0] = True
                with patch.object(step_mod, "step", side_effect=_wd_tracked_step):
                    with self.assertRaises(_Preempt):
                        train_entry.run_train(rank=0, cfg=override_cfg)
                    self.assertEqual(executed_steps, [1, 2, 3, 4, 5, 6])
                    self.assertEqual(seen_wds, [0.5])

                    # Run 5: plain resume without overrides must resolve persisted lr=2e-3
                    # and optimizer params (wd, beta1, beta2, eps) BEFORE TrainLogger and
                    # AdamW (_resolve_effective_optim_cfg) and finish steps 7..8.
                    orig_adamw = train_entry.optim.AdamW
                    adamw_lrs: List[float] = []

                    def _recording_adamw(*args: Any, **kwargs: Any) -> Any:
                        adamw_lrs.append(float(kwargs["lr"]))
                        return orig_adamw(*args, **kwargs)

                    logger_init_snapshots.clear()
                    logger_info_cfg_snapshots.clear()
                    logger_info_messages.clear()
                    with patch.object(
                        train_entry.optim, "AdamW", side_effect=_recording_adamw
                    ):
                        train_entry.run_train(rank=0, cfg=_make_cfg())
                    self.assertEqual(adamw_lrs, [2e-3])
                    self.assertEqual(
                        logger_init_snapshots, [(2e-3, 8, 0.5, 0.85, 0.99, 1e-6)]
                    )
                    self.assertEqual(
                        logger_info_cfg_snapshots, [(2e-3, 8, 0.5, 0.85, 0.99, 1e-6)]
                    )
                    self.assertTrue(
                        any(
                            "Effective optimizer param_group[0]" in m
                            and "weight_decay=0.5" in m
                            for m in logger_info_messages
                        )
                    )
                    self.assertEqual(executed_steps, [1, 2, 3, 4, 5, 6, 7, 8])
                    self.assertEqual(seen_wds, [0.5, 0.5, 0.5])

                    # Run 6: relaunching run_train.main() in the existing run directory
                    # WITHOUT load_dir (e.g. `hydra.run.dir=<run> optim.n_iters=10
                    # optim.lr=0.004 optim.weight_decay=0.25`) must record CLI optim.*
                    # overrides so steps 9..10 execute with the new CLI values while
                    # preserving un-overridden persisted params (beta1, beta2, eps).
                    @contextmanager
                    def _shim_open_dict(_node: Any) -> Iterator[None]:
                        yield

                    class _MiniDC(dict):
                        pass

                    def _mini_from_dotlist(items: List[str]) -> _MiniDC:
                        root = _MiniDC()
                        for it in items:
                            k, _, _v = it.partition("=")
                            parts = k.split(".")
                            cur = root
                            for p in parts[:-1]:
                                cur = cur.setdefault(p, _MiniDC())
                            cur[parts[-1]] = _v
                        return root

                    oc_stub.open_dict = _shim_open_dict  # type: ignore[attr-defined]
                    oc_stub.OmegaConf = types.SimpleNamespace(  # type: ignore[attr-defined]
                        from_dotlist=_mini_from_dotlist
                    )
                    oc_dc_stub.DictConfig = _MiniDC  # type: ignore[attr-defined]
                    hydra_stub = types.ModuleType("hydra")
                    hydra_stub.__spec__ = importlib.util.spec_from_loader("hydra", None)
                    hydra_stub.main = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
                    hc_stub = types.ModuleType("hydra.core.hydra_config")
                    hc_stub.__spec__ = importlib.util.spec_from_loader(
                        "hydra.core.hydra_config", None
                    )
                    hc_stub.HydraConfig = object  # type: ignore[attr-defined]
                    ht_stub = types.ModuleType("hydra.types")
                    ht_stub.__spec__ = importlib.util.spec_from_loader(
                        "hydra.types", None
                    )
                    ht_stub.RunMode = types.SimpleNamespace(RUN="RUN")  # type: ignore[attr-defined]
                    hcore_stub = types.ModuleType("hydra.core")
                    hcore_stub.__spec__ = importlib.util.spec_from_loader(
                        "hydra.core", None
                    )
                    op_stubs = _make_hydra_override_parser_stubs()
                    prev_h = {
                        k: sys.modules.get(k)
                        for k in (
                            "hydra",
                            "hydra.core",
                            "hydra.core.hydra_config",
                            "hydra.core.override_parser",
                            "hydra.core.override_parser.overrides_parser",
                            "hydra.types",
                            "run_train",
                        )
                    }
                    sys.modules["hydra"] = hydra_stub
                    sys.modules["hydra.core"] = hcore_stub
                    sys.modules["hydra.core.hydra_config"] = hc_stub
                    sys.modules.update(op_stubs)
                    sys.modules["hydra.types"] = ht_stub
                    sys.modules.pop("run_train", None)
                    try:
                        run_entry = importlib.import_module("run_train")

                        class _RelaunchHydraCfg:
                            @staticmethod
                            def get() -> Any:
                                return types.SimpleNamespace(
                                    mode="RUN",
                                    run=types.SimpleNamespace(dir=tmpdir),
                                    overrides=types.SimpleNamespace(
                                        task=[
                                            "optim.n_iters=10",
                                            "optim.lr=0.004",
                                            "optim.weight_decay=0.25",
                                        ]
                                    ),
                                )

                        relaunch_cfg = _make_cfg()
                        relaunch_cfg.optim.n_iters = 10
                        relaunch_cfg.optim.lr = 0.004
                        relaunch_cfg.optim.weight_decay = 0.25
                        adamw_lrs.clear()
                        logger_init_snapshots.clear()
                        logger_info_cfg_snapshots.clear()
                        with patch.object(
                            run_entry, "HydraConfig", _RelaunchHydraCfg
                        ), patch.object(
                            run_entry, "RunMode", types.SimpleNamespace(RUN="RUN")
                        ), patch.object(
                            run_entry,
                            "run_mp_training",
                            side_effect=lambda rank, world_size, cfg, port: train_entry.run_train(
                                rank=rank, cfg=cfg
                            ),
                        ), patch.object(
                            train_entry.optim, "AdamW", side_effect=_recording_adamw
                        ):
                            run_entry.main(relaunch_cfg)
                        self.assertEqual(adamw_lrs, [0.004])
                        self.assertEqual(
                            logger_init_snapshots,
                            [(0.004, 10, 0.25, 0.85, 0.99, 1e-6)],
                        )
                        self.assertEqual(
                            executed_steps, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                        )
                        self.assertEqual(seen_wds, [0.5, 0.5, 0.5, 0.25, 0.25])
                    finally:
                        for k, v in prev_h.items():
                            if v is None:
                                sys.modules.pop(k, None)
                            else:
                                sys.modules[k] = v

    def test_get_data_loaders_preserves_global_cpu_rng(self) -> None:
        """Calling the real data.get_data_loaders(num_workers=2) must not advance global CPU RNG."""

        class _AttrDict(dict):
            def __getattr__(self, name: str) -> Any:
                return self[name]

        ds_stub = types.ModuleType("datasets")
        ds_stub.DatasetDict = dict  # type: ignore[attr-defined]
        ds_stub.load_dataset = None  # type: ignore[attr-defined]
        tf_stub = types.ModuleType("transformers")
        tf_stub.GPT2TokenizerFast = object  # type: ignore[attr-defined]
        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = object  # type: ignore[attr-defined]

        with _scoped_text_env(
            {"datasets": ds_stub, "transformers": tf_stub, "omegaconf": oc_stub}
        ), torch.random.fork_rng(devices=[]):
            data_mod = importlib.import_module("data.data")
            data_utils = importlib.import_module("data.utils")
            dataset = torch.utils.data.TensorDataset(torch.arange(16))
            data_state = data_mod.DataState(
                train=data_mod.Dataset(
                    dataset=dataset,
                    sampler=data_utils.StatefulDistributedSampler(
                        dataset, num_replicas=1, rank=0, shuffle=False
                    ),
                ),
                test=data_mod.Dataset(
                    dataset=dataset,
                    sampler=data_utils.StatefulDistributedSampler(
                        dataset, num_replicas=1, rank=0, shuffle=False
                    ),
                ),
            )
            cfg = _AttrDict(
                training=_AttrDict(seed=42, batch_size=2),
                eval=_AttrDict(batch_size=2),
                compute=_AttrDict(ngpus=1),
                data=_AttrDict(num_workers=2),
            )
            torch.default_generator.manual_seed(777)
            expected_draw = torch.randn(4)

            torch.default_generator.manual_seed(777)
            train_iter, valid_iter = data_mod.get_data_loaders(
                config=cfg, data_state=data_state
            )
            try:
                _ = next(train_iter)
                _ = next(valid_iter)
                torch.testing.assert_close(
                    torch.randn(4), expected_draw, rtol=0.0, atol=0.0
                )
            finally:
                train_iter.close()
                valid_iter.close()

    def test_run_train_and_train_entrypoints_fix_known_bugs(self) -> None:
        run_train_src = Path(_TEXT_DIR, "run_train.py").read_text(encoding="utf-8")
        self.assertIn("load_cfg_from_path", run_train_src)
        self.assertIn("resolve_resume_config", run_train_src)
        self.assertNotIn("load_hydra_config_from_run", run_train_src)
        ast.parse(run_train_src, filename="run_train.py", feature_version=(3, 10))

        train_src = Path(_TEXT_DIR, "train.py").read_text(encoding="utf-8")
        self.assertNotIn("state.step == num_train_steps", train_src)
        ast.parse(train_src, filename="train.py", feature_version=(3, 10))

        eval_src = Path(_TEXT_DIR, "scripts", "eval.py").read_text(encoding="utf-8")
        self.assertIn("torch.exp(mean_kl_tensor.double())", eval_src)
        self.assertNotIn("math.exp(", eval_src)
        ast.parse(eval_src, filename="eval.py", feature_version=(3, 10))
        self.assertTrue(
            torch.isinf(
                torch.exp(torch.tensor(807.109802, dtype=torch.float32).double())
            ).item()
        )
        self.assertTrue(
            torch.isfinite(
                torch.exp(torch.tensor(100.0, dtype=torch.float32).double())
            ).item()
        )

    def test_train_resume_preserves_overridden_lr_schedule_across_two_resumes(
        self,
    ) -> None:
        """Behavioral 2-resume proof: train.py applies saved optim_schedule to real steps."""

        @dataclass
        class _SplitState:
            dataset: Any
            sampler: Any

        @dataclass
        class _DataState:
            train: _SplitState
            test: _SplitState

        class _OptimCfg(dict):
            def __getattr__(self, name: str) -> Any:
                return self[name]

            def __setattr__(self, name: str, value: Any) -> None:
                self[name] = value

        class _RunCfg(dict):
            @property
            def optim(self) -> _OptimCfg:
                return self["optim"]

        class _NoOpLogger:
            def log_lr(self, *args: Any, **kwargs: Any) -> None:
                pass

        class _ZeroSource:
            def sample_like(self, tensor_like: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(tensor_like)

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(4, 4)
                self.head = torch.nn.Linear(4, 4)

            def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
                return self.head(self.emb(x_t))

        data_utils = _load_module_from_file(
            "_text_data_utils_lr2", os.path.join(_TEXT_DIR, "data", "utils.py")
        )
        data_stub = types.ModuleType("data")
        data_stub.DataState = _DataState  # type: ignore[attr-defined]
        data_stub.data = types.ModuleType("data.data")  # type: ignore[attr-defined]
        model_stub = types.ModuleType("model")
        model_stub.Transformer = object  # type: ignore[attr-defined]
        tf_stub = types.ModuleType("transformers")
        tf_stub.GPT2TokenizerFast = object  # type: ignore[attr-defined]
        tf_tok_stub = types.ModuleType("transformers.tokenization_utils")
        tf_tok_stub.PreTrainedTokenizer = object  # type: ignore[attr-defined]
        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = object  # type: ignore[attr-defined]
        oc_dc_stub = types.ModuleType("omegaconf.dictconfig")
        oc_dc_stub.DictConfig = object  # type: ignore[attr-defined]
        utils_stub = types.ModuleType("utils")
        log_stub = types.ModuleType("utils.logging")
        log_stub.TrainLogger = object  # type: ignore[attr-defined]
        ckpt_stub = types.ModuleType("utils.checkpointing")
        cv_stub = types.ModuleType("utils.config_validation")
        cv_stub.validate_if_wandb_enabled = lambda *a, **k: None  # type: ignore[attr-defined]
        utils_stub.logging = log_stub  # type: ignore[attr-defined]
        utils_stub.checkpointing = ckpt_stub  # type: ignore[attr-defined]
        utils_stub.config_validation = cv_stub  # type: ignore[attr-defined]

        rng_devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with _scoped_text_env(
            {
                "data": data_stub,
                "data.data": data_stub.data,
                "model": model_stub,
                "transformers": tf_stub,
                "transformers.tokenization_utils": tf_tok_stub,
                "omegaconf": oc_stub,
                "omegaconf.dictconfig": oc_dc_stub,
                "utils": utils_stub,
                "utils.logging": log_stub,
                "utils.checkpointing": ckpt_stub,
                "utils.config_validation": cv_stub,
            }
        ), torch.random.fork_rng(
            devices=rng_devices
        ), tempfile.TemporaryDirectory() as tmpdir:
            torch.default_generator.manual_seed(610)
            train_entry = importlib.import_module("train")
            step_mod = importlib.import_module("logic.training")
            state_mod = importlib.import_module("logic.state")
            path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=1.0))
            loss_fn = torch.nn.CrossEntropyLoss()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
            ds = torch.utils.data.TensorDataset(torch.arange(8))

            def _make_state(cfg_obj: _RunCfg, step_val: int):
                m = _TinyModel().to(device)
                opt = torch.optim.AdamW(
                    m.parameters(),
                    lr=cfg_obj.optim.lr,
                    fused=cfg_obj.optim.fused,
                )
                s_tr = data_utils.StatefulDistributedSampler(
                    ds, num_replicas=1, rank=0, shuffle=False
                )
                s_te = data_utils.StatefulDistributedSampler(
                    ds, num_replicas=1, rank=0, shuffle=False
                )
                st = state_mod.TrainState(
                    model=m,
                    optimizer=opt,
                    step=step_val,
                    data_state=_DataState(
                        _SplitState(None, s_tr), _SplitState(None, s_te)
                    ),
                    scaler=scaler,
                    optim_schedule=train_entry._build_optim_schedule_snapshot(cfg_obj),
                )
                hparams = [
                    {
                        k: g[k]
                        for k in ("lr", "betas", "eps", "weight_decay", "fused")
                        if k in g
                    }
                    for g in opt.param_groups
                ]
                return st, opt, hparams

            ckpt_path = Path(tmpdir) / "checkpoints" / "checkpoint.pth"
            # Initial run saved at step=3 with base lr=0.0003, n_iters=10, grad_clip=1.0,
            # and fused=True on CUDA (False on CPU).
            cfg0 = _RunCfg(
                optim=_OptimCfg(
                    lr=0.0003,
                    warmup=1,
                    n_iters=10,
                    eta_min_ratio=0.1,
                    log_lr_every=1,
                    grad_clip=1.0,
                    fused=(device.type == "cuda"),
                )
            )
            st0, _, _ = _make_state(cfg0, 3)
            st0.save_checkpoint(ckpt_path, rank=0)

            # Resume #1: override optim.lr=0.002, n_iters=20, grad_clip=0.5, fused=False.
            cfg1 = _RunCfg(
                optim=_OptimCfg(
                    lr=0.002,
                    warmup=1,
                    n_iters=20,
                    eta_min_ratio=0.1,
                    log_lr_every=1,
                    grad_clip=0.5,
                    fused=False,
                ),
                _resume_optim_overrides=["lr", "n_iters", "grad_clip", "fused"],
            )
            train_entry._resolve_effective_optim_cfg(cfg1, ckpt_path)
            st1, opt1, hp1 = _make_state(cfg1, 1)
            st1.restore_checkpoint(ckpt_path, device, rank=0)
            train_entry._apply_resume_optim_state(cfg1, st1, opt1, hp1)
            step_mod.step(
                state=st1,
                loss_fn=loss_fn,
                path=path,
                scaler=scaler,
                iterator=iter([{"input_ids": torch.zeros((2, 4), dtype=torch.long)}]),
                device=device,
                source_distribution=_ZeroSource(),
                logger=_NoOpLogger(),
                training=True,
                optim_params=cfg1.optim,
                time_epsilon=0.0,
            )
            st1.step = 13
            st1.save_checkpoint(ckpt_path, rank=0)
            expected_cpu_draw = torch.randn(4)

            # Resume #2: original .hydra config (lr=0.0003, n_iters=10, grad_clip=1.0,
            # fused=True on CUDA) with NO overrides -> must resolve fused=False BEFORE
            # AdamW construction (so CUDA GradScaler.step succeeds), keep n_iters=20 and
            # grad_clip=0.5, and keep base lr=0.002!
            cfg2 = _RunCfg(
                optim=_OptimCfg(
                    lr=0.0003,
                    warmup=1,
                    n_iters=10,
                    eta_min_ratio=0.1,
                    log_lr_every=1,
                    grad_clip=1.0,
                    fused=(device.type == "cuda"),
                ),
            )
            train_entry._resolve_effective_optim_cfg(cfg2, ckpt_path)
            self.assertFalse(cfg2.optim.fused)
            self.assertEqual(cfg2.optim.n_iters, 20)
            self.assertAlmostEqual(cfg2.optim.grad_clip, 0.5, places=8)
            self.assertAlmostEqual(cfg2.optim.lr, 0.002, places=8)
            st2, opt2, hp2 = _make_state(cfg2, 1)
            st2.restore_checkpoint(ckpt_path, device, rank=0)
            train_entry._apply_resume_optim_state(cfg2, st2, opt2, hp2)
            # Dedicated multi-worker DataLoader generator must not consume global CPU RNG.
            local_gen = torch.Generator().manual_seed(0)
            dl_it = iter(
                torch.utils.data.DataLoader(
                    ds, batch_size=2, num_workers=2, generator=local_gen
                )
            )
            _ = next(dl_it)
            del dl_it
            torch.testing.assert_close(
                torch.randn(4), expected_cpu_draw, rtol=0.0, atol=0.0
            )
            # Scaled optimizer step on Resume #2 must succeed on CUDA & CPU and use base lr=0.002.
            step_mod.step(
                state=st2,
                loss_fn=loss_fn,
                path=path,
                scaler=scaler,
                iterator=iter([{"input_ids": torch.zeros((2, 4), dtype=torch.long)}]),
                device=device,
                source_distribution=_ZeroSource(),
                logger=_NoOpLogger(),
                training=True,
                optim_params=cfg2.optim,
                time_epsilon=0.0,
            )
            expected_lr_step13 = step_mod._get_lr(
                lr=0.002, step=13, warmup=1, n_iters=20, eta_min_ratio=0.1
            )
            self.assertAlmostEqual(
                opt2.param_groups[0]["lr"], expected_lr_step13, places=8
            )

            # Earlier 3-field v2 checkpoint without `fused` in optim_schedule must
            # derive effective `fused` from saved optimizer param_groups before AdamW init.
            v2_3field_ckpt = Path(tmpdir) / "v2_3field.pth"
            saved_v2 = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            saved_v2["optim_schedule"] = {
                "lr": 0.002,
                "warmup": 1,
                "eta_min_ratio": 0.1,
            }
            saved_v2["optimizer"]["param_groups"][0]["fused"] = False
            torch.save(saved_v2, v2_3field_ckpt)
            cfg_3f = _RunCfg(
                optim=_OptimCfg(
                    lr=0.0003,
                    warmup=1,
                    n_iters=10,
                    eta_min_ratio=0.1,
                    log_lr_every=1,
                    grad_clip=1.0,
                    fused=True,
                )
            )
            train_entry._resolve_effective_optim_cfg(cfg_3f, v2_3field_ckpt)
            self.assertFalse(cfg_3f.optim.fused)

            # _resolve_effective_optim_cfg must safely ignore float-version, non-dict,
            # and corrupt checkpoint files so restore_checkpoint raises cleanly.
            for bad_label, writer in (
                (
                    "float_v2",
                    lambda p: torch.save(
                        {"checkpoint_version": 2.0, "optim_schedule": {"lr": -5.0}}, p
                    ),
                ),
                ("non_dict", lambda p: torch.save([1, 2, 3], p)),
                ("corrupt", lambda p: p.write_bytes(b"not a checkpoint")),
            ):
                bad_p = Path(tmpdir) / f"{bad_label}.pth"
                writer(bad_p)
                probe_cfg = _RunCfg(optim=_OptimCfg(lr=0.0003, fused=False))
                train_entry._resolve_effective_optim_cfg(probe_cfg, bad_p)
                self.assertAlmostEqual(probe_cfg.optim.lr, 0.0003, places=8)


if __name__ == "__main__":
    unittest.main()
