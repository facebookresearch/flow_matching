# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None
_HAS_HYDRA = importlib.util.find_spec("hydra") is not None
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
) -> Iterator[None]:
    added = _TEXT_DIR not in sys.path
    if added:
        sys.path.insert(0, _TEXT_DIR)
    top_names = ("data", "logic", "model", "utils", "train", "run_train")
    prefixes = tuple(f"{name}." for name in top_names)
    saved_local = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
    stubs: Dict[str, types.ModuleType] = {}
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
        if added and _TEXT_DIR in sys.path:
            sys.path.remove(_TEXT_DIR)


class _DummySampler:
    def __init__(self, num_replicas: int = 1) -> None:
        self.num_replicas = num_replicas
        self.state: Dict[str, int] = {"epoch": 0, "yielded": 0}

    def state_dict(self) -> Dict[str, int]:
        return dict(self.state)

    def load_state_dict(self, sd: Dict[str, int]) -> None:
        self.state = dict(sd)


class TestTextTrainReliability(unittest.TestCase):
    def test_atomic_checkpoint_save_preserves_existing_file_on_write_failure(
        self,
    ) -> None:
        stubs = {
            "data": _make_stub_module("data", {"DataState": object}),
        }
        with (
            _scoped_text_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
            torch.random.fork_rng(devices=[]),
        ):
            torch.default_generator.manual_seed(42)
            state_mod = importlib.import_module("logic.state")
            model = nn.Linear(4, 4)
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            ds = types.SimpleNamespace(
                train=types.SimpleNamespace(sampler=_DummySampler()),
                test=types.SimpleNamespace(sampler=_DummySampler()),
            )
            ts = state_mod.TrainState(model=model, optimizer=opt, step=3, data_state=ds)
            ckpt_path = pathlib.Path(tmpdir) / "checkpoints" / "checkpoint.pth"

            # Initial atomic save succeeds, matches default umask permissions (not 0o600),
            # reclaims stale temp files (> 1h old), leaves zero temp files, and does not
            # unlink another active concurrent writer's fresh temp file.
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            stale_tmp = ckpt_path.parent / ".checkpoint.pth.99999.deadbeef.tmp"
            stale_tmp.write_bytes(b"stale-sigkill-partial")
            old_ts = os.path.getmtime(stale_tmp) - 7200.0
            os.utime(stale_tmp, (old_ts, old_ts))
            ref_file = ckpt_path.parent / "umask_probe.bin"
            ref_file.write_bytes(b"x")
            expected_mode = ref_file.stat().st_mode & 0o777
            ref_file.unlink()

            ts.save_checkpoint(ckpt_path, rank=0)
            self.assertTrue(ckpt_path.is_file())
            self.assertFalse(stale_tmp.exists())
            self.assertEqual(ckpt_path.stat().st_mode & 0o777, expected_mode)
            self.assertEqual(
                [p.name for p in ckpt_path.parent.iterdir()], ["checkpoint.pth"]
            )
            original_bytes = ckpt_path.read_bytes()

            # Concurrent writer safety: pause writer A right before os.replace, run writer B
            # to completion, then release writer A — both must finish with zero FileNotFoundError!
            orig_replace = os.replace
            interleaved = [False]

            def _interleaving_replace(src: Any, dst: Any) -> None:
                if not interleaved[0]:
                    interleaved[0] = True
                    ts_b = state_mod.TrainState(
                        model=model, optimizer=opt, step=30, data_state=ds
                    )
                    ts_b.save_checkpoint(ckpt_path, rank=0)
                orig_replace(src, dst)

            ts_a = state_mod.TrainState(
                model=model, optimizer=opt, step=31, data_state=ds
            )
            with patch.object(os, "replace", side_effect=_interleaving_replace):
                ts_a.save_checkpoint(ckpt_path, rank=0)
            self.assertEqual(
                [p.name for p in ckpt_path.parent.iterdir()], ["checkpoint.pth"]
            )
            self.assertEqual(
                torch.load(ckpt_path, map_location="cpu", weights_only=True)["step"], 31
            )

            # Restore step=3 snapshot before testing mid-write failure preservation.
            ts.save_checkpoint(ckpt_path, rank=0)
            original_bytes = ckpt_path.read_bytes()

            # Simulated mid-write disk error must preserve original checkpoint byte-for-byte
            # and clean up any temporary file (supports both path-like and file-like targets
            # so parent commits writing directly to ckpt_path fail behaviorally).
            def _failing_torch_save(
                _obj: Any, target: Any, *_a: Any, **_kw: Any
            ) -> None:
                if isinstance(target, (str, os.PathLike)):
                    pathlib.Path(target).write_bytes(b"partial-corrupt-bytes")
                else:
                    target.write(b"partial-corrupt-bytes")
                    target.flush()
                raise OSError("Simulated disk full during checkpoint save")

            ts.step = 4
            with (
                patch.object(state_mod.torch, "save", side_effect=_failing_torch_save),
                self.assertRaisesRegex(OSError, "Simulated disk full"),
            ):
                ts.save_checkpoint(ckpt_path, rank=0)

            self.assertEqual(ckpt_path.read_bytes(), original_bytes)
            self.assertEqual(
                [p.name for p in ckpt_path.parent.iterdir()], ["checkpoint.pth"]
            )
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["step"], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_train_state_cuda_rng_restore_exact_and_rotary_device_transition(
        self,
    ) -> None:
        stubs = {
            "data": _make_stub_module("data", {"DataState": object}),
        }
        cuda_devs = list(range(torch.cuda.device_count()))
        with (
            _scoped_text_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(77)
            torch.cuda.manual_seed_all(77)
            state_mod = importlib.import_module("logic.state")

            dev = torch.device("cuda:0")
            model = nn.Linear(4, 4).to(dev)
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            ds = types.SimpleNamespace(
                train=types.SimpleNamespace(sampler=_DummySampler()),
                test=types.SimpleNamespace(sampler=_DummySampler()),
            )
            ts = state_mod.TrainState(model=model, optimizer=opt, step=5, data_state=ds)
            ckpt_path = pathlib.Path(tmpdir) / "checkpoints" / "checkpoint.pth"

            # Save checkpoint, draw reference CUDA tensor, advance RNG, then restore.
            ts.save_checkpoint(ckpt_path, rank=0)
            ref_cuda_draw = torch.randn(4, 4, device=dev)
            _ = torch.randn(32, 32, device=dev)

            model2 = nn.Linear(4, 4).to(dev)
            ts2 = state_mod.TrainState(
                model=model2,
                optimizer=torch.optim.SGD(model2.parameters(), lr=0.1),
                step=0,
                data_state=types.SimpleNamespace(
                    train=types.SimpleNamespace(sampler=_DummySampler()),
                    test=types.SimpleNamespace(sampler=_DummySampler()),
                ),
            )
            ts2.restore_checkpoint(ckpt_path, device=dev, rank=0, require_exists=True)
            restored_cuda_draw = torch.randn(4, 4, device=dev)
            self.assertTrue(bool(torch.equal(ref_cuda_draw, restored_cuda_draw)))

            # Load examples/text/model/rotary.py directly (without requiring optional
            # einops/omegaconf on CUDA runners) and verify CPU -> CUDA cache transition.
            rotary_path = _REPO_ROOT / "examples" / "text" / "model" / "rotary.py"
            need_einops_stub = importlib.util.find_spec("einops") is None
            prev_einops: Any = sys.modules.get("einops", _MISSING)
            try:
                if need_einops_stub:
                    sys.modules["einops"] = _make_stub_module(
                        "einops", {"repeat": lambda tensor, *_a, **_kw: tensor}
                    )
                spec = importlib.util.spec_from_file_location(
                    "_test_text_rotary_isolated", rotary_path
                )
                assert spec is not None and spec.loader is not None
                rot_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(rot_mod)
            finally:
                if need_einops_stub:
                    if prev_einops is _MISSING:
                        sys.modules.pop("einops", None)
                    else:
                        sys.modules["einops"] = prev_einops

            rot = rot_mod.Rotary(dim=8)
            x_cpu = torch.randn(2, 6, 8)
            cos_cpu, sin_cpu = rot(x_cpu)
            self.assertEqual(cos_cpu.device.type, "cpu")
            # Exercise forward()'s cos_cached.device != x.device check directly WITHOUT
            # calling rot.to(dev) (so _apply() does not pre-clear the CPU cache).
            x_cuda = x_cpu.to(dev)
            cos_cuda_direct, sin_cuda_direct = rot(x_cuda)
            self.assertEqual(cos_cuda_direct.device, dev)
            self.assertEqual(sin_cuda_direct.device, dev)
            torch.testing.assert_close(
                cos_cuda_direct.cpu(), cos_cpu, rtol=1e-6, atol=1e-6
            )
            torch.testing.assert_close(
                sin_cuda_direct.cpu(), sin_cpu, rtol=1e-6, atol=1e-6
            )
            # Also verify after rot.to(dev).
            rot = rot.to(dev)
            cos_cuda, sin_cuda = rot(x_cuda)
            self.assertEqual(cos_cuda.device, dev)
            self.assertEqual(sin_cuda.device, dev)
            torch.testing.assert_close(cos_cuda.cpu(), cos_cpu, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(sin_cuda.cpu(), sin_cpu, rtol=1e-6, atol=1e-6)

    def test_find_free_port_avoids_busy_12346_and_validates_master_port(self) -> None:
        @contextmanager
        def _noop_open_dict(_c: Any) -> Iterator[None]:
            yield

        class _FakeParser:
            @staticmethod
            def create() -> "_FakeParser":
                return _FakeParser()

            def parse_overrides(self, _items: Any) -> List[Any]:
                return []

        real_dist_utils = importlib.util.spec_from_file_location(
            "utils.dist_utils",
            pathlib.Path(_TEXT_DIR) / "utils" / "dist_utils.py",
        )
        assert real_dist_utils is not None and real_dist_utils.loader is not None
        dist_utils_mod = importlib.util.module_from_spec(real_dist_utils)
        real_dist_utils.loader.exec_module(dist_utils_mod)

        stubs: Dict[str, types.ModuleType] = {
            "train": _make_stub_module(
                "train", {"run_mp_training": lambda *a, **kw: None}
            ),
            "utils": _make_stub_module(
                "utils", {"checkpointing": object(), "dist_utils": dist_utils_mod}
            ),
            "utils.dist_utils": dist_utils_mod,
            "hydra": _make_stub_module(
                "hydra", {"main": lambda **_kw: (lambda fn: fn)}
            ),
            "hydra.core": _make_stub_module("hydra.core"),
            "hydra.core.hydra_config": _make_stub_module(
                "hydra.core.hydra_config", {"HydraConfig": object}
            ),
            "hydra.core.override_parser": _make_stub_module(
                "hydra.core.override_parser"
            ),
            "hydra.core.override_parser.overrides_parser": _make_stub_module(
                "hydra.core.override_parser.overrides_parser",
                {"OverridesParser": _FakeParser},
            ),
            "hydra.types": _make_stub_module(
                "hydra.types", {"RunMode": types.SimpleNamespace(RUN="RUN")}
            ),
            "omegaconf": _make_stub_module(
                "omegaconf", {"OmegaConf": object, "open_dict": _noop_open_dict}
            ),
            "omegaconf.dictconfig": _make_stub_module(
                "omegaconf.dictconfig", {"DictConfig": dict}
            ),
        }
        with (
            _scoped_text_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            run_mod = importlib.import_module("run_train")

            class _MinCfg(dict):
                def __init__(self) -> None:
                    super().__init__()
                    self.compute = types.SimpleNamespace(ngpus=1)
                    self.work_dir = tmpdir

            captured_ports: List[int] = []
            hc = types.SimpleNamespace(
                get=lambda: types.SimpleNamespace(
                    mode="RUN",
                    run=types.SimpleNamespace(dir=tmpdir),
                    overrides=types.SimpleNamespace(task=[]),
                )
            )

            # 1. Explicit MASTER_PORT flows through run_train.main() into run_mp_training.
            with (
                patch.dict(os.environ, {"MASTER_PORT": "29517"}, clear=False),
                patch.object(run_mod, "HydraConfig", hc),
                patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda rank, world_size, cfg, port: captured_ports.append(
                        port
                    ),
                ),
            ):
                run_mod.main(_MinCfg())
            self.assertEqual(captured_ports, [29517])

            # 2. Without MASTER_PORT, run_train.main() avoids occupied port 12346.
            captured_ports.clear()
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("MASTER_PORT", None)
                sock_12346 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    try:
                        sock_12346.bind(("127.0.0.1", 12346))
                    except OSError:
                        pass  # Port 12346 is already occupied by another process!
                    with (
                        patch.object(run_mod, "HydraConfig", hc),
                        patch.object(
                            run_mod,
                            "run_mp_training",
                            side_effect=lambda rank, world_size, cfg, port: captured_ports.append(
                                port
                            ),
                        ),
                    ):
                        run_mod.main(_MinCfg())
                finally:
                    sock_12346.close()
            self.assertEqual(len(captured_ports), 1)
            self.assertTrue(1 <= captured_ports[0] <= 65535)
            self.assertNotEqual(captured_ports[0], 12346)

            for bad_port in ("0", "65536", "-1", "abc", "\u00b2"):
                with (
                    self.subTest(bad_port=bad_port),
                    patch.dict(os.environ, {"MASTER_PORT": bad_port}, clear=False),
                    patch.object(run_mod, "HydraConfig", hc),
                    patch.object(run_mod, "run_mp_training"),
                    self.assertRaises(ValueError),
                ):
                    run_mod.main(_MinCfg())

    @unittest.skipUnless(
        _HAS_OMEGACONF and _HAS_HYDRA, "Requires optional omegaconf and hydra"
    )
    def test_same_dir_relaunch_enforces_resume_guards_and_preserves_hydra_config(
        self,
    ) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf
        stubs = {
            "train": _make_stub_module(
                "train", {"run_mp_training": lambda *a, **kw: None}
            ),
        }
        with (
            _scoped_text_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            run_mod = importlib.import_module("run_train")
            work_path = pathlib.Path(tmpdir)
            (work_path / ".hydra").mkdir(parents=True)

            original_cfg_dict = {
                "compute": {"ngpus": 1},
                "flow": {"scheduler_type": "polynomial", "exponent": 1.0},
                "model": {"hidden_size": 32, "time_factor": 1.0, "compile": False},
                "data": {"num_workers": 2},
                "optim": {
                    "lr": 1e-3,
                    "beta1": 0.9,
                    "beta2": 0.999,
                    "eps": 1e-8,
                    "weight_decay": 0.0,
                    "fused": False,
                    "warmup": 10,
                    "eta_min_ratio": 0.1,
                    "n_iters": 100,
                    "grad_clip": 1.0,
                },
            }
            orig_cfg = OmegaConf.create(original_cfg_dict)
            (work_path / ".hydra" / "config.yaml").write_text(
                OmegaConf.to_yaml(orig_cfg), encoding="utf-8"
            )

            launched: List[tuple] = []

            def _make_hydra(task: List[str]) -> Any:
                return types.SimpleNamespace(
                    get=lambda: types.SimpleNamespace(
                        mode=run_mod.RunMode.RUN,
                        run=types.SimpleNamespace(dir=tmpdir),
                        overrides=types.SimpleNamespace(task=task),
                    )
                )

            # 1a. Failed fresh attempt (invalid optim.lr=-1.0) must NOT write a stale
            #     checkpoints/run_config.yaml; corrected attempt 2 writes clean run_config.yaml.
            bad_fresh = OmegaConf.create(original_cfg_dict)
            bad_fresh.optim.lr = -1.0
            with (
                patch.object(run_mod, "HydraConfig", _make_hydra(["optim.lr=-1.0"])),
                patch.object(run_mod, "run_mp_training"),
                self.assertRaises(ValueError),
            ):
                run_mod.main(bad_fresh)
            run_cfg_file = work_path / "checkpoints" / "run_config.yaml"
            self.assertFalse(run_cfg_file.exists())

            # 1b. Fresh launch writes checkpoints/run_config.yaml and uses a dynamic port.
            with (
                patch.object(run_mod, "HydraConfig", _make_hydra([])),
                patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda rank, world_size, cfg, port: launched.append(
                        (cfg, port)
                    ),
                ),
            ):
                run_mod.main(orig_cfg)
            self.assertTrue(run_cfg_file.is_file())
            self.assertEqual(len(launched), 1)

            # Simulate an existing checkpoint and Hydra overwriting .hydra/config.yaml
            # on same-dir relaunch with a drifted default (time_factor=1000.0).
            (work_path / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
            drifted_cfg = OmegaConf.create(original_cfg_dict)
            drifted_cfg.model.time_factor = 1000.0
            (work_path / ".hydra" / "config.yaml").write_text(
                OmegaConf.to_yaml(drifted_cfg), encoding="utf-8"
            )

            # 2. Forbidden same-dir relaunch overrides fail loud AND restore .hydra/config.yaml!
            for bad_task in (
                ["flow.exponent=2.0"],
                ["model.hidden_size=64"],
                ["model.time_factor=1000.0"],
                ["data.num_workers=4"],
                ["~flow.exponent"],
                ["~optim.lr"],
            ):
                (work_path / ".hydra" / "config.yaml").write_text(
                    OmegaConf.to_yaml(drifted_cfg), encoding="utf-8"
                )
                with (
                    self.subTest(forbidden_relaunch=bad_task),
                    patch.object(run_mod, "HydraConfig", _make_hydra(bad_task)),
                    patch.object(run_mod, "run_mp_training"),
                    self.assertRaises(ValueError),
                ):
                    run_mod.main(OmegaConf.create(original_cfg_dict))
                restored_hydra = OmegaConf.load(work_path / ".hydra" / "config.yaml")
                self.assertEqual(float(restored_hydra.model.time_factor), 1.0)

            # 3. Explicit +load_dir=<same_dir> with drifted .hydra/config.yaml ALSO loads
            #    original run_config.yaml (time_factor=1.0) and restores .hydra/config.yaml!
            launched.clear()
            drifted_load = OmegaConf.create(original_cfg_dict)
            drifted_load.model.time_factor = 1000.0
            OmegaConf.set_struct(drifted_load, False)
            drifted_load.load_dir = tmpdir
            (work_path / ".hydra" / "config.yaml").write_text(
                OmegaConf.to_yaml(drifted_load), encoding="utf-8"
            )
            with (
                patch.object(
                    run_mod, "HydraConfig", _make_hydra([f"+load_dir={tmpdir}"])
                ),
                patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda rank, world_size, cfg, port: launched.append(
                        (cfg, port)
                    ),
                ),
            ):
                run_mod.main(drifted_load)
            self.assertEqual(float(launched[0][0].model.time_factor), 1.0)
            self.assertEqual(
                float(
                    OmegaConf.load(
                        work_path / ".hydra" / "config.yaml"
                    ).model.time_factor
                ),
                1.0,
            )

            # 4a. SLURM/Submitit requeue repeating the original CLI overrides verbatim
            #     into the same directory must SUCCEED cleanly (while +load_dir stays strict!).
            launched.clear()
            requeue_overrides = [
                "flow.exponent=1.0",
                "model.hidden_size=32",
                "model.time_factor=1.0",
                "data.num_workers=2",
                "optim.lr=0.001",
            ]
            with (
                patch.object(run_mod, "HydraConfig", _make_hydra(requeue_overrides)),
                patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda rank, world_size, cfg, port: launched.append(
                        (cfg, port)
                    ),
                ),
            ):
                run_mod.main(drifted_cfg)
            self.assertEqual(len(launched), 1)
            self.assertEqual(float(launched[0][0].model.time_factor), 1.0)
            self.assertEqual(int(launched[0][0].data.num_workers), 2)

            # Explicit +load_dir with protected key remains strictly rejected even if unchanged.
            with (
                patch.object(
                    run_mod,
                    "HydraConfig",
                    _make_hydra([f"+load_dir={tmpdir}", "data.num_workers=2"]),
                ),
                patch.object(run_mod, "run_mp_training"),
                self.assertRaises(ValueError),
            ):
                run_mod.main(OmegaConf.create({"load_dir": tmpdir}))

            # Bool vs int mismatch (1 vs True) AND float-for-saved-int (32.0 for
            # hidden_size=32) must both be rejected on same-dir relaunch.
            for bad_type_ov in (["flow.exponent=true"], ["model.hidden_size=32.0"]):
                with (
                    self.subTest(bad_type_ov=bad_type_ov),
                    patch.object(
                        run_mod,
                        "HydraConfig",
                        _make_hydra(bad_type_ov),
                    ),
                    patch.object(run_mod, "run_mp_training"),
                    self.assertRaises(ValueError),
                ):
                    run_mod.main(drifted_cfg)

            # 4b. Safe same-dir relaunch preserves original model.time_factor=1.0,
            #    applies optim.lr + model.compile overrides, and restores .hydra/config.yaml!
            launched.clear()
            (work_path / ".hydra" / "config.yaml").write_text(
                OmegaConf.to_yaml(drifted_cfg), encoding="utf-8"
            )
            with (
                patch.object(
                    run_mod,
                    "HydraConfig",
                    _make_hydra(["optim.lr=0.002", "model.compile=true"]),
                ),
                patch.object(
                    run_mod,
                    "run_mp_training",
                    side_effect=lambda rank, world_size, cfg, port: launched.append(
                        (cfg, port)
                    ),
                ),
            ):
                run_mod.main(drifted_cfg)
            self.assertEqual(len(launched), 1)
            relaunch_cfg = launched[0][0]
            self.assertEqual(float(relaunch_cfg.model.time_factor), 1.0)
            self.assertTrue(bool(relaunch_cfg.model.compile))
            self.assertAlmostEqual(float(relaunch_cfg.optim.lr), 0.002, places=8)
            restored_hydra = OmegaConf.load(work_path / ".hydra" / "config.yaml")
            self.assertEqual(float(restored_hydra.model.time_factor), 1.0)

            # 5. Pre-PR checkpoint directory (no run_config.yaml) blocks forbidden flow/model/data
            #    AND Hydra-composed unknown optim overrides even when Hydra already added the
            #    unknown key onto cfg.optim before main(cfg) ran!
            run_cfg_file.unlink()
            for bad_prepr, extra_key in (
                (["flow.exponent=2.0"], None),
                (["optim=null"], "null"),
                (["+optim.lrr=0.01"], "lrr"),
                (["++optim.lrr=0.01"], "lrr"),
                (["+optim={typo: 1}"], "typo"),
                (["++optim={lr: 0.002, typo: 1}"], "typo"),
            ):
                prepr_cfg = OmegaConf.create(original_cfg_dict)
                OmegaConf.set_struct(prepr_cfg, False)
                if extra_key == "null":
                    prepr_cfg.optim = None
                elif extra_key is not None:
                    prepr_cfg.optim[extra_key] = 0.01
                with (
                    self.subTest(bad_prepr=bad_prepr),
                    patch.object(run_mod, "HydraConfig", _make_hydra(bad_prepr)),
                    patch.object(run_mod, "run_mp_training"),
                    self.assertRaises(ValueError),
                ):
                    run_mod.main(prepr_cfg)

            # 6. Indirect interpolation drift:
            #    (a) Fresh run with env-var interpolation (flow.exponent=${oc.decode:${oc.env:...}})
            #        freezes concrete resolved exponent=2 in run_config.yaml so relaunching with
            #        a different env value (1) still resumes with exponent=2.0!
            #    (b) Legacy unresolved .hydra/config.yaml with flow.exponent=${power} rejects
            #        relaunch overrides (+power=1 or +load_dir with +power=3) loudly!
            with tempfile.TemporaryDirectory() as interp_dir:
                ip = pathlib.Path(interp_dir)
                (ip / ".hydra").mkdir(parents=True)
                env_dict = {
                    **original_cfg_dict,
                    "flow": {
                        "scheduler_type": "polynomial",
                        "exponent": "${oc.decode:${oc.env:FM_TEST_DEMO_EXP}}",
                    },
                }
                hc_interp = lambda task: types.SimpleNamespace(
                    get=lambda: types.SimpleNamespace(
                        mode=run_mod.RunMode.RUN,
                        run=types.SimpleNamespace(dir=interp_dir),
                        overrides=types.SimpleNamespace(task=task),
                    )
                )
                with (
                    patch.dict(os.environ, {"FM_TEST_DEMO_EXP": "2"}, clear=False),
                    patch.object(run_mod, "HydraConfig", hc_interp([])),
                    patch.object(run_mod, "run_mp_training"),
                ):
                    run_mod.main(OmegaConf.create(env_dict))
                (ip / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
                # Even if .hydra/config.yaml still holds the unresolved oc.env expression,
                # evaluation via checkpointing.load_cfg_from_path immediately sees frozen 2.0
                # after DEMO_EXPONENT changes to 1 (both before relaunch AND after +load_dir)!
                (ip / ".hydra" / "config.yaml").write_text(
                    OmegaConf.to_yaml(OmegaConf.create(env_dict)), encoding="utf-8"
                )
                with patch.dict(os.environ, {"FM_TEST_DEMO_EXP": "1"}, clear=False):
                    eval_cfg_immediate = run_mod.checkpointing.load_cfg_from_path(
                        interp_dir
                    )
                    self.assertEqual(float(eval_cfg_immediate.flow.exponent), 2.0)

                    sep_launched: List[Any] = []
                    with tempfile.TemporaryDirectory() as sep_out:
                        hc_sep = types.SimpleNamespace(
                            get=lambda: types.SimpleNamespace(
                                mode=run_mod.RunMode.RUN,
                                run=types.SimpleNamespace(dir=sep_out),
                                overrides=types.SimpleNamespace(
                                    task=[f"+load_dir={interp_dir}"]
                                ),
                            )
                        )
                        with (
                            patch.object(run_mod, "HydraConfig", hc_sep),
                            patch.object(
                                run_mod,
                                "run_mp_training",
                                side_effect=lambda rank, world_size, cfg, port: sep_launched.append(
                                    cfg
                                ),
                            ),
                        ):
                            run_mod.main(OmegaConf.create({"load_dir": interp_dir}))
                    self.assertEqual(float(sep_launched[0].flow.exponent), 2.0)
                    eval_cfg_after_sep = run_mod.checkpointing.load_cfg_from_path(
                        interp_dir
                    )
                    self.assertEqual(float(eval_cfg_after_sep.flow.exponent), 2.0)

                env_launched: List[Any] = []
                with (
                    patch.dict(os.environ, {"FM_TEST_DEMO_EXP": "1"}, clear=False),
                    patch.object(run_mod, "HydraConfig", hc_interp([])),
                    patch.object(
                        run_mod,
                        "run_mp_training",
                        side_effect=lambda rank, world_size, cfg, port: env_launched.append(
                            cfg
                        ),
                    ),
                ):
                    run_mod.main(OmegaConf.create(env_dict))
                self.assertEqual(float(env_launched[0].flow.exponent), 2.0)

                # Legacy unresolved .hydra/config.yaml (no run_config.yaml) with ${power}:
                # +load_dir with +power=3 must raise ValueError!
                (ip / "checkpoints" / "run_config.yaml").unlink()
                power_dict = {
                    **original_cfg_dict,
                    "power": 2,
                    "flow": {"scheduler_type": "polynomial", "exponent": "${power}"},
                }
                (ip / ".hydra" / "config.yaml").write_text(
                    OmegaConf.to_yaml(OmegaConf.create(power_dict)), encoding="utf-8"
                )
                with (
                    patch.object(
                        run_mod,
                        "HydraConfig",
                        hc_interp([f"+load_dir={interp_dir}", "+power=3"]),
                    ),
                    patch.object(run_mod, "run_mp_training"),
                    self.assertRaises(ValueError),
                ):
                    run_mod.main(OmegaConf.create({"load_dir": interp_dir}))

            # 7. Real decorated @hydra.main CLI on legacy checkpoint dirs (NO run_config.yaml):
            #    Hydra must NEVER overwrite .hydra/config.yaml on any existing directory —
            #    covering oc.env interpolation, YAML-defined hydra_dir interpolation, CLI
            #    interpolation, same-dir +load_dir, AND distinct output dir B with +load_dir=A!
            with (
                tempfile.TemporaryDirectory() as legacy_parent,
                tempfile.TemporaryDirectory() as cfg_dir,
            ):
                lp = pathlib.Path(legacy_parent) / "interpolated"
                run_b = pathlib.Path(legacy_parent) / "run_b"
                (pathlib.Path(cfg_dir) / "config.yaml").write_text(
                    OmegaConf.to_yaml(
                        OmegaConf.create({**original_cfg_dict, "hydra_dir": str(lp)})
                    ),
                    encoding="utf-8",
                )
                for target_dir, exp_val, tf_val in ((lp, 2.0, 1.0), (run_b, 3.0, 1.0)):
                    (target_dir / ".hydra").mkdir(parents=True)
                    (target_dir / "checkpoints").mkdir(parents=True)
                    (target_dir / "checkpoints" / "checkpoint.pth").write_bytes(
                        b"legacy-ckpt"
                    )
                    cfg_obj = OmegaConf.create(original_cfg_dict)
                    cfg_obj.flow.exponent = exp_val
                    cfg_obj.model.time_factor = tf_val
                    (target_dir / ".hydra" / "config.yaml").write_text(
                        OmegaConf.to_yaml(cfg_obj), encoding="utf-8"
                    )

                runner_code = (
                    "import sys, types; "
                    "sys.modules['train'] = types.SimpleNamespace(run_mp_training=lambda *a, **kw: None); "
                    "import run_train; run_train.main()"
                )
                prior_pypath = os.environ.get("PYTHONPATH", "")
                pypath_parts = [_TEXT_DIR, str(_REPO_ROOT)]
                if prior_pypath:
                    pypath_parts.append(prior_pypath)
                base_env = dict(
                    os.environ,
                    HYDRA_FULL_ERROR="1",
                    PYTHONPATH=os.pathsep.join(pypath_parts),
                    FM_TEST_DEMO_OUT=str(lp),
                )
                for cli_args in (
                    [
                        f"--config-path={cfg_dir}",
                        "hydra.run.dir=${oc.env:FM_TEST_DEMO_OUT}",
                        "flow.exponent=4",
                    ],
                    [
                        f"--config-path={cfg_dir}",
                        "hydra.run.dir=${hydra_dir}",
                        "flow.exponent=4",
                    ],
                    [
                        f"--config-path={cfg_dir}",
                        f"+load_dir={str(lp)}",
                        f"hydra.run.dir={str(lp)}",
                        "+optim.lrr=0.01",
                    ],
                    [
                        f"--config-path={cfg_dir}",
                        f"+load_dir={str(lp)}",
                        f"hydra.run.dir={str(run_b)}",
                        "+optim.lrr=0.01",
                    ],
                ):
                    with self.subTest(legacy_cli=cli_args):
                        res = subprocess.run(
                            [sys.executable, "-c", runner_code, *cli_args],
                            cwd=_TEXT_DIR,
                            env=base_env,
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        self.assertNotEqual(res.returncode, 0)
                        self.assertIn("ValueError", res.stderr)
                        preserved_a = OmegaConf.load(lp / ".hydra" / "config.yaml")
                        self.assertEqual(float(preserved_a.flow.exponent), 2.0)
                        self.assertEqual(float(preserved_a.model.time_factor), 1.0)
                        preserved_b = OmegaConf.load(run_b / ".hydra" / "config.yaml")
                        self.assertEqual(float(preserved_b.flow.exponent), 3.0)
                        self.assertEqual(float(preserved_b.model.time_factor), 1.0)

                # Legacy same-dir SLURM requeue repeating original values (exponent=2.0,
                # time_factor=1.0, num_workers=2) succeeds cleanly without modifying .hydra!
                res_leg_req = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        f"--config-path={cfg_dir}",
                        f"hydra.run.dir={lp}",
                        "flow.exponent=2.0",
                        "model.time_factor=1.0",
                        "data.num_workers=2",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_leg_req.returncode, 0, res_leg_req.stderr)
                preserved_leg = OmegaConf.load(lp / ".hydra" / "config.yaml")
                self.assertEqual(float(preserved_leg.flow.exponent), 2.0)
                self.assertEqual(float(preserved_leg.model.time_factor), 1.0)

                # 8. Fresh-run Hydra metadata parity through decorated entry point:
                #    - default run records config.yaml, hydra.yaml, overrides.yaml + run_config.yaml,
                #    - YAML hydra.output_subdir: null writes NO .hydra/ dir,
                #    - YAML hydra.output_subdir: metadata writes metadata/{config,hydra,overrides}.yaml,
                #    - CLI interpolated hydra.output_subdir=${hydra_dir} writes metadata/ (not literal ${hydra_dir}),
                #    - 2-value --multirun records all 3 metadata files in BOTH job directories!
                fresh_root = pathlib.Path(legacy_parent) / "fresh_checks"
                fresh_root.mkdir()

                # (a) Default single run
                out_def = fresh_root / "default_run"
                res_def = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        f"--config-path={cfg_dir}",
                        f"hydra.run.dir={out_def}",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_def.returncode, 0, res_def.stderr)
                self.assertEqual(
                    sorted(p.name for p in (out_def / ".hydra").iterdir()),
                    ["config.yaml", "hydra.yaml", "overrides.yaml"],
                )
                self.assertTrue((out_def / "checkpoints" / "run_config.yaml").is_file())

                # (b) YAML hydra.output_subdir: null -> no .hydra directory created
                cfg_null_dir = fresh_root / "cfg_null"
                cfg_null_dir.mkdir()
                (cfg_null_dir / "config.yaml").write_text(
                    OmegaConf.to_yaml(
                        OmegaConf.create(
                            {**original_cfg_dict, "hydra": {"output_subdir": None}}
                        )
                    ),
                    encoding="utf-8",
                )
                out_null = fresh_root / "null_run"
                res_null = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        f"--config-path={cfg_null_dir}",
                        f"hydra.run.dir={out_null}",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_null.returncode, 0, res_null.stderr)
                self.assertFalse((out_null / ".hydra").exists())
                self.assertTrue(
                    (out_null / "checkpoints" / "run_config.yaml").is_file()
                )

                # (c) YAML hydra.output_subdir: metadata -> writes metadata/ (not .hydra/)
                cfg_meta_dir = fresh_root / "cfg_meta"
                cfg_meta_dir.mkdir()
                (cfg_meta_dir / "config.yaml").write_text(
                    OmegaConf.to_yaml(
                        OmegaConf.create(
                            {
                                **original_cfg_dict,
                                "hydra": {"output_subdir": "metadata"},
                            }
                        )
                    ),
                    encoding="utf-8",
                )
                out_meta = fresh_root / "meta_run"
                res_meta = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        f"--config-path={cfg_meta_dir}",
                        f"hydra.run.dir={out_meta}",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_meta.returncode, 0, res_meta.stderr)
                self.assertFalse((out_meta / ".hydra").exists())
                self.assertEqual(
                    sorted(p.name for p in (out_meta / "metadata").iterdir()),
                    ["config.yaml", "hydra.yaml", "overrides.yaml"],
                )

                # (d) CLI interpolated hydra.output_subdir=${hydra_dir}
                out_interp = fresh_root / "interp_meta_run"
                res_interp = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        f"--config-path={cfg_dir}",
                        f"hydra.run.dir={out_interp}",
                        "hydra_dir=metadata",
                        "hydra.output_subdir=${hydra_dir}",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_interp.returncode, 0, res_interp.stderr)
                self.assertFalse((out_interp / "${hydra_dir}").exists())
                self.assertEqual(
                    sorted(p.name for p in (out_interp / "metadata").iterdir()),
                    ["config.yaml", "hydra.yaml", "overrides.yaml"],
                )

                # (e) Local 2-value --multirun with CLI-interpolated hydra.sweep.subdir=${hydra.job.num}
                #     runs cleanly without resolving unresolved Hydra job interpolations in parent,
                #     and records all 3 metadata files in both jobs!
                out_sweep = fresh_root / "sweep_run"
                res_sweep = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        runner_code,
                        "--multirun",
                        f"--config-path={cfg_dir}",
                        f"hydra.sweep.dir={out_sweep}",
                        "hydra.sweep.subdir=${hydra.job.num}",
                        "optim.lr=0.001,0.002",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_sweep.returncode, 0, res_sweep.stderr)
                for job_idx in ("0", "1"):
                    self.assertEqual(
                        sorted(
                            p.name for p in (out_sweep / job_idx / ".hydra").iterdir()
                        ),
                        ["config.yaml", "hydra.yaml", "overrides.yaml"],
                    )
                    self.assertTrue(
                        (
                            out_sweep / job_idx / "checkpoints" / "run_config.yaml"
                        ).is_file()
                    )

                # (f) Out-of-process worker lifecycle (Submitit / Joblib pattern):
                #     run_train.main() runs in the parent; BasicLauncher.launch spawns a
                #     FRESH worker subprocess per job (no parent monkeypatches!) that
                #     restores resolvers from Singleton.get_state() and executes load_sweep_config
                #     + run_job. Job 0 (legacy checkpoint dir, forbidden flow.exponent=4) must
                #     fail with ValueError while leaving .hydra/config.yaml untouched (2.0, 1.0);
                #     Job 1 (fresh dir) must succeed and write all 3 Hydra metadata files!
                worker_sweep = fresh_root / "worker_sweep"
                w_job0 = worker_sweep / "0"
                (w_job0 / ".hydra").mkdir(parents=True)
                (w_job0 / "checkpoints").mkdir(parents=True)
                (w_job0 / "checkpoints" / "checkpoint.pth").write_bytes(b"legacy-ckpt")
                w_orig = OmegaConf.create(original_cfg_dict)
                w_orig.flow.exponent = 2.0
                w_orig.model.time_factor = 1.0
                (w_job0 / ".hydra" / "config.yaml").write_text(
                    OmegaConf.to_yaml(w_orig), encoding="utf-8"
                )
                worker_runner_file = fresh_root / "worker_runner.py"
                worker_runner_file.write_text(
                    "\n".join(
                        [
                            "import importlib, pathlib, subprocess, sys, types",
                            "sys.modules['train'] = types.SimpleNamespace(run_mp_training=lambda *a, **kw: None)",
                            "import run_train",
                            "from hydra.core.plugins import Plugins",
                            "from hydra.core.singleton import Singleton",
                            "from hydra.core.utils import JobReturn, JobStatus",
                            "from hydra.plugins.launcher import Launcher",
                            "from omegaconf import OmegaConf",
                            f"CFG_DIR = {str(cfg_dir)!r}",
                            f"CHILD_DIR = {str(fresh_root)!r}",
                            "def _out_of_proc_launch(self, job_overrides, initial_job_idx):",
                            "    state = Singleton.get_state()",
                            "    res_fn = state['omegaconf_resolvers']['_fm_safe_output_subdir']",
                            "    master_yaml = OmegaConf.to_yaml(self.config)",
                            "    rets = []",
                            "    for i, ovs in enumerate(job_overrides):",
                            "        idx = initial_job_idx + i",
                            "        child_py = pathlib.Path(CHILD_DIR) / f'worker_{idx}.py'",
                            "        child_py.write_text('\\n'.join([",
                            "            'import importlib, sys, types',",
                            "            'sys.modules[\"train\"] = types.SimpleNamespace(run_mp_training=lambda *a, **kw: None)',",
                            "            'import run_train',",
                            "            'from hydra._internal.callbacks import Callbacks',",
                            "            'from hydra._internal.hydra import Hydra',",
                            "            'from hydra._internal.utils import create_config_search_path',",
                            "            'from hydra.core.utils import JobStatus, run_job',",
                            "            'from hydra.types import HydraContext',",
                            "            'from omegaconf import OmegaConf, open_dict',",
                            "            'from omegaconf.basecontainer import BaseContainer',",
                            "            f'mod = importlib.import_module({res_fn.__module__!r})',",
                            "            f'BaseContainer._resolvers[\"_fm_safe_output_subdir\"] = getattr(mod, {res_fn.__name__!r})',",
                            "            f'sp = create_config_search_path({CFG_DIR!r})',",
                            "            'h = Hydra.create_main_hydra2(task_name=\"run_train\", config_search_path=sp)',",
                            "            f'master = OmegaConf.create({master_yaml!r})',",
                            "            'hc = HydraContext(config_loader=h.config_loader, callbacks=Callbacks(master))',",
                            "            f'sc = h.config_loader.load_sweep_config(master, {list(ovs)!r})',",
                            "            'with open_dict(sc):',",
                            "            f'    sc.hydra.job.id = {idx}',",
                            "            f'    sc.hydra.job.num = {idx}',",
                            '            \'r = run_job(hydra_context=hc, task_function=run_train._cli_main.__wrapped__, config=sc, job_dir_key="hydra.sweep.dir", job_subdir_key="hydra.sweep.subdir")\',',
                            "            f'if {idx} == 0:',",
                            "            '    if not (r.status == JobStatus.FAILED and isinstance(r._return_value, ValueError)):',",
                            "            '        raise AssertionError(repr(r))',",
                            "            'else:',",
                            "            '    if r.status != JobStatus.COMPLETED:',",
                            "            '        raise AssertionError(repr(r))',",
                            "        ]), encoding='utf-8')",
                            "        cp = subprocess.run([sys.executable, str(child_py)], capture_output=True, text=True)",
                            "        if cp.returncode != 0:",
                            "            raise RuntimeError(f'worker {idx} failed: {cp.stderr}')",
                            "        jr = JobReturn()",
                            "        jr.status = JobStatus.COMPLETED",
                            "        jr.return_value = None",
                            "        rets.append(jr)",
                            "    return rets",
                            "for cls in Plugins.instance().discover(Launcher):",
                            "    if cls.__name__ == 'BasicLauncher':",
                            "        cls.launch = _out_of_proc_launch",
                            "run_train.main()",
                        ]
                    ),
                    encoding="utf-8",
                )
                res_oop = subprocess.run(
                    [
                        sys.executable,
                        str(worker_runner_file),
                        "--multirun",
                        f"--config-path={cfg_dir}",
                        f"hydra.sweep.dir={worker_sweep}",
                        "flow.exponent=4,1",
                    ],
                    cwd=_TEXT_DIR,
                    env=base_env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(res_oop.returncode, 0, res_oop.stderr)
                preserved_w0 = OmegaConf.load(w_job0 / ".hydra" / "config.yaml")
                self.assertEqual(float(preserved_w0.flow.exponent), 2.0)
                self.assertEqual(float(preserved_w0.model.time_factor), 1.0)
                self.assertEqual(
                    sorted(p.name for p in (worker_sweep / "1" / ".hydra").iterdir()),
                    ["config.yaml", "hydra.yaml", "overrides.yaml"],
                )
                self.assertTrue(
                    (worker_sweep / "1" / "checkpoints" / "run_config.yaml").is_file()
                )

    def test_scoped_sys_path_helper_cleans_up_on_normal_and_error_exit(self) -> None:
        ddp_test_mod = (
            importlib.import_module(".test_ddp_and_real_deps", __package__)
            if __package__
            else importlib.import_module("test_ddp_and_real_deps")
        )
        sentinel = _make_stub_module("models")
        prev_models: Any = sys.modules.get("models", _MISSING)
        sys.modules["models"] = sentinel
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                pkg = pathlib.Path(tmpdir) / "models"
                pkg.mkdir()
                (pkg / "helper_probe.py").write_text("VALUE = 123\n", encoding="utf-8")

                with ddp_test_mod._scoped_sys_path(tmpdir, ("models",)):
                    probe = importlib.import_module("models.helper_probe")
                    self.assertEqual(probe.VALUE, 123)
                    self.assertIn(tmpdir, sys.path)
                self.assertNotIn(tmpdir, sys.path)
                self.assertNotIn("models.helper_probe", sys.modules)
                self.assertIs(sys.modules.get("models"), sentinel)

                with self.assertRaisesRegex(RuntimeError, "boom"):
                    with ddp_test_mod._scoped_sys_path(tmpdir, ("models",)):
                        importlib.import_module("models.helper_probe")
                        raise RuntimeError("boom")
                self.assertNotIn(tmpdir, sys.path)
                self.assertNotIn("models.helper_probe", sys.modules)
                self.assertIs(sys.modules.get("models"), sentinel)
        finally:
            if prev_models is _MISSING:
                sys.modules.pop("models", None)
            else:
                sys.modules["models"] = prev_models


if __name__ == "__main__":
    unittest.main()
