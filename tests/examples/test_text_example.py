# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional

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


def _load_module_from_file(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    if stub_modules:
        for name, mod in stub_modules.items():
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
                    (stub_modules and name in stub_modules)
                    or name in _SHADOWED_TOPLEVEL
                    or any(name.startswith(f"{pkg}.") for pkg in _SHADOWED_TOPLEVEL)
                    or (mod is not None and _module_under_directory(mod, _TEXT_DIR))
                ):
                    sys.modules.pop(name, None)
            elif stub_modules and name in stub_modules:
                sys.modules[name] = prev_modules[name]
        for name, mod in stashed.items():
            sys.modules[name] = mod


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

    def test_run_train_and_train_entrypoints_fix_known_bugs(self) -> None:
        run_train_src = Path(_TEXT_DIR, "run_train.py").read_text(encoding="utf-8")
        self.assertIn("load_cfg_from_path", run_train_src)
        self.assertNotIn("load_hydra_config_from_run", run_train_src)
        ast.parse(run_train_src, filename="run_train.py", feature_version=(3, 9))

        train_src = Path(_TEXT_DIR, "train.py").read_text(encoding="utf-8")
        self.assertNotIn("state.step == num_train_steps", train_src)
        self.assertIn("last_saved_step < num_train_steps", train_src)
        ast.parse(train_src, filename="train.py", feature_version=(3, 9))


if __name__ == "__main__":
    unittest.main()
