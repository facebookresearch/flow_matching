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
import sys
import tempfile
import threading
import time
import types
import unittest
from typing import Any
from unittest.mock import patch

import torch

if __package__:
    from .test_examples_security import _scoped_sys_path, _TEXT_DIR
else:
    from test_examples_security import (  # type: ignore[import-not-found, no-redef]
        _scoped_sys_path,
        _TEXT_DIR,
    )


def _call_unblocked(test: unittest.TestCase, fifo: pathlib.Path, fn: Any) -> Any:
    """Run fn() in a thread; if it blocks on the FIFO, unblock it and fail fast."""
    box: dict[str, Any] = {}

    def _run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:
            box["exc"] = exc

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=20)
    if th.is_alive():
        fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        os.close(fd)
        th.join(timeout=20)
        test.fail(f"opening {fifo.name} blocked on a FIFO")
    if "exc" in box:
        raise box["exc"]
    return box.get("value")


class TestTextSecurityOvernight(unittest.TestCase):
    def test_config_validation_slots_type_and_linear_time_spans(self) -> None:
        with _scoped_sys_path(_TEXT_DIR, ("utils",)):
            cv_mod = importlib.import_module("utils.config_validation")

            # 1. Non-dataclass __slots__ wrappers (including name-mangled __priv and
            # exhausted generator __slots__) must not bypass validate_no_unsafe_resolvers.
            class _SlottedWrapper:
                __slots__ = ("secret_field", "__priv")

                def __init__(self, val: Any, priv: Any = "ok") -> None:
                    self.secret_field = val
                    self.__priv = priv

            class _GenSlotsWrapper:
                __slots__ = (s for s in ("gen_secret",))

                def __init__(self, val: Any) -> None:
                    self.gen_secret = val

            with self.assertRaises(ValueError):
                cv_mod.validate_no_unsafe_resolvers(
                    _SlottedWrapper("${oc.env:AUDIT_SLOTS_SECRET}")
                )
            with self.assertRaises(ValueError):
                cv_mod.validate_no_unsafe_resolvers(
                    _SlottedWrapper("ok", priv="${oc.env:AUDIT_SLOTS_SECRET}")
                )
            with self.assertRaises(ValueError):
                cv_mod.validate_no_unsafe_resolvers(
                    _GenSlotsWrapper("${oc.env:AUDIT_SLOTS_SECRET}")
                )

            # 2. Strict O(N) runtime on pathological unclosed `${` and brace/colon runs.
            # Measure only this thread's CPU time so unrelated PyTorch/CUDA/OpenMP worker
            # threads in the pytest process do not inflate the elapsed reading.
            cpu_clock = getattr(time, "thread_time", time.process_time)
            for pathological_ok in (
                "${" * 20000,
                "{" * 20000 + ":" * 20000 + "${a}",
            ):
                t0 = cpu_clock()
                cv_mod.validate_no_unsafe_resolvers({"x": pathological_ok})
                self.assertLess(cpu_clock() - t0, 1.0)

            for pathological_bad in (
                "${" * 20000 + "oc.env:SECRET",
                "${" + "{" * 10000 + ":" * 10000,
            ):
                t1 = cpu_clock()
                with self.assertRaises(ValueError):
                    cv_mod.validate_no_unsafe_resolvers({"x": pathological_bad})
                self.assertLess(cpu_clock() - t1, 1.0)

            # Nested & unclosed resolver checks remain enforced.
            for bad_val in (
                "${a:${oc.env:SECRET}}",
                "${x:{a:b}}",
                "${oc.env:SECRET",
            ):
                with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                    cv_mod.validate_no_unsafe_resolvers({"k": bad_val})

            # `\${...}` is an escaped literal in OmegaConf (accepted); `\\${...}` is an
            # escaped backslash followed by a real resolver call (rejected).
            cv_mod.validate_no_unsafe_resolvers({"k": "\\${oc.env:SECRET}"})
            with self.assertRaises(ValueError):
                cv_mod.validate_no_unsafe_resolvers({"k": "\\\\${oc.env:SECRET}"})

            # Safe interpolations and hydra now: remain allowed.
            cv_mod.validate_no_unsafe_resolvers(
                {"a": "${b.c}", "hydra": {"dir": "${now:%Y-%m-%d}"}}
            )

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_train_logger_early_validation_type_exclusion_and_wandb_symlink_safety(
        self,
    ) -> None:
        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level

        wandb_stub = types.ModuleType("wandb")
        wandb_uploads: list[Any] = []
        setattr(
            wandb_stub,
            "util",
            types.SimpleNamespace(generate_id=lambda: "run_overnight_42"),
        )
        setattr(wandb_stub, "init", lambda **kw: wandb_uploads.append(kw))
        setattr(wandb_stub, "finish", lambda exit_code=None: None)

        try:
            with (
                patch.dict(
                    os.environ,
                    {"AUDIT_WANDB_LOG_SECRET": "TOP_SECRET_VALUE_987"},
                ),
                patch.dict(sys.modules, {"wandb": wandb_stub}),
                _scoped_sys_path(_TEXT_DIR, ("utils",)),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                log_mod = importlib.import_module("utils.logging")

                # 1. Resolver in logging.log_file_name must be rejected BEFORE creating
                # <SECRET>.log on disk or leaking <SECRET> in an exception message.
                log_dir_1 = pathlib.Path(tmpdir) / "run1"
                log_dir_1.mkdir()
                cfg_log = OmegaConf.create(
                    {
                        "logging": {
                            "enable_wandb": True,
                            "log_file_name": "${oc.env:AUDIT_WANDB_LOG_SECRET}.log",
                            "project": "p",
                            "group": "g",
                            "entity": "e",
                        }
                    }
                )
                with self.assertRaises(ValueError) as ctx1:
                    log_mod.TrainLogger(log_dir=log_dir_1, rank=0, cfg=cfg_log)
                self.assertNotIn("TOP_SECRET_VALUE_987", str(ctx1.exception))
                self.assertEqual(list(log_dir_1.iterdir()), [])

                # 2. Direct AND indirect resolvers in logging.enable_wandb or logging
                # itself must fail BEFORE evaluation or secret leakage.
                for bad_ew_cfg in (
                    OmegaConf.create(
                        {
                            "logging": {
                                "enable_wandb": "${oc.env:AUDIT_WANDB_LOG_SECRET}",
                                "log_file_name": "train.log",
                                "project": "p",
                                "group": "g",
                                "entity": "e",
                            }
                        }
                    ),
                    OmegaConf.create(
                        {
                            "my_flag": "${oc.env:AUDIT_WANDB_LOG_SECRET}",
                            "logging": {
                                "enable_wandb": "${my_flag}",
                                "log_file_name": "train.log",
                                "project": "p",
                                "group": "g",
                                "entity": "e",
                            },
                        }
                    ),
                    OmegaConf.create(
                        {
                            "alt": {
                                "enable_wandb": "${oc.env:AUDIT_WANDB_LOG_SECRET}",
                                "log_file_name": "train.log",
                            },
                            "logging": "${alt}",
                        }
                    ),
                ):
                    with self.assertRaises(ValueError) as ctx2:
                        log_mod.TrainLogger(log_dir=log_dir_1, rank=0, cfg=bad_ew_cfg)
                    self.assertNotIn("TOP_SECRET_VALUE_987", str(ctx2.exception))

                # 2b. Shipped config.yaml containing hydra.run.dir=${now:...} must upload
                # cleanly without UnsupportedInterpolationType and leave no orphan run.id on failure.
                shipped_cfg = OmegaConf.load(
                    pathlib.Path(_TEXT_DIR) / "configs" / "config.yaml"
                )
                shipped_cfg.logging.enable_wandb = True
                log_dir_shipped = pathlib.Path(tmpdir) / "run_shipped"
                log_dir_shipped.mkdir()
                tl_ship = log_mod.TrainLogger(
                    log_dir=log_dir_shipped, rank=0, cfg=shipped_cfg
                )
                try:
                    self.assertNotIn("hydra", wandb_uploads[-1]["config"])
                    self.assertNotIn("defaults", wandb_uploads[-1]["config"])
                finally:
                    tl_ship.finish()

                # Failing config serialization must NOT leave an orphan wandb_run.id.
                bad_missing_cfg = OmegaConf.create(
                    {
                        "bad": "${missing_key_xyz}",
                        "logging": {
                            "enable_wandb": True,
                            "log_file_name": "train.log",
                            "project": "p",
                            "group": "g",
                            "entity": "e",
                        },
                    }
                )
                log_dir_orphan = pathlib.Path(tmpdir) / "run_orphan"
                log_dir_orphan.mkdir()
                with self.assertRaises((KeyError, ValueError, AttributeError)):
                    log_mod.TrainLogger(
                        log_dir=log_dir_orphan, rank=0, cfg=bad_missing_cfg
                    )
                self.assertFalse((log_dir_orphan / "wandb_run.id").exists())

                # 3. _to_plain_container must NOT walk class (`type`) attributes so a class
                # holding a DictConfig cannot exfiltrate ${oc.env:...} past validation.
                class _HolderClass:
                    secret_cfg = OmegaConf.create(
                        {"k": "${oc.env:AUDIT_WANDB_LOG_SECRET}"}
                    )

                plain = log_mod._to_plain_container({"cls": _HolderClass})
                self.assertIs(plain["cls"], _HolderClass)

                # 4. Dangling symlink at wandb_run.id must fail (ELOOP) and must NEVER
                # create or overwrite the external target file.
                log_dir_sym = pathlib.Path(tmpdir) / "run_sym"
                log_dir_sym.mkdir()
                outside_target = pathlib.Path(tmpdir) / "outside_victim.txt"
                os.symlink(outside_target, log_dir_sym / "wandb_run.id")
                cfg_ok = OmegaConf.create(
                    {
                        "logging": {
                            "enable_wandb": True,
                            "log_file_name": "train.log",
                            "project": "p",
                            "group": "g",
                            "entity": "e",
                        }
                    }
                )
                with self.assertRaises(OSError):
                    log_mod.TrainLogger(log_dir=log_dir_sym, rank=0, cfg=cfg_ok)
                self.assertFalse(outside_target.exists())

                # 4b. A FIFO at wandb_run.id must fail at once (not hang or be replaced).
                if hasattr(os, "mkfifo"):
                    log_dir_fifo = pathlib.Path(tmpdir) / "run_fifo"
                    log_dir_fifo.mkdir()
                    os.mkfifo(log_dir_fifo / "wandb_run.id")
                    with self.assertRaises(ValueError):
                        _call_unblocked(
                            self,
                            log_dir_fifo / "wandb_run.id",
                            lambda: log_mod.TrainLogger(
                                log_dir=log_dir_fifo, rank=0, cfg=cfg_ok
                            ),
                        )

                # 4c. A dangling symlink created after the read (race) is replaced by
                # the atomic write, never followed to create the outside target.
                log_dir_race = pathlib.Path(tmpdir) / "run_race"
                log_dir_race.mkdir()
                race_target = pathlib.Path(tmpdir) / "race_victim.txt"
                orig_read = log_mod._read_regular_text_nofollow

                def _read_then_plant(path: pathlib.Path) -> str:
                    try:
                        return orig_read(path)
                    finally:
                        os.symlink(race_target, path)

                with patch.object(
                    log_mod, "_read_regular_text_nofollow", _read_then_plant
                ):
                    tl_race = log_mod.TrainLogger(
                        log_dir=log_dir_race, rank=0, cfg=cfg_ok
                    )
                tl_race.finish()
                self.assertFalse(race_target.exists())
                self.assertFalse((log_dir_race / "wandb_run.id").is_symlink())
                wandb_uploads.clear()

                # 4d. The O_NONBLOCK of the FIFO-safe open is cleared before reading.
                if hasattr(os, "O_NONBLOCK"):
                    plain_id = pathlib.Path(tmpdir) / "plain_run.id"
                    plain_id.write_text("run_plain_7", encoding="utf-8")
                    blocking_seen: list[bool] = []
                    real_fdopen = os.fdopen

                    def _spy_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
                        blocking_seen.append(os.get_blocking(fd))
                        return real_fdopen(fd, *args, **kwargs)

                    with patch.object(os, "fdopen", _spy_fdopen):
                        self.assertEqual(
                            log_mod._read_regular_text_nofollow(plain_id), "run_plain_7"
                        )
                    self.assertEqual(blocking_seen, [True])

                # 5. Legitimate W&B run writes wandb_run.id atomically and uploads clean cfg.
                log_dir_ok = pathlib.Path(tmpdir) / "run_ok"
                log_dir_ok.mkdir()
                tl = log_mod.TrainLogger(log_dir=log_dir_ok, rank=0, cfg=cfg_ok)
                try:
                    self.assertEqual(
                        (log_dir_ok / "wandb_run.id").read_text(encoding="utf-8"),
                        "run_overnight_42",
                    )
                    self.assertEqual(len(wandb_uploads), 1)
                finally:
                    tl.finish()

                # 6. Local W&B-off runs with ${oc.env:...} remain supported (intentional contract).
                log_dir_off = pathlib.Path(tmpdir) / "run_off"
                log_dir_off.mkdir()
                cfg_off = OmegaConf.create(
                    {
                        "data": {
                            "cache_dir": f"{tmpdir}/${{oc.env:AUDIT_WANDB_LOG_SECRET}}"
                        },
                        "logging": {
                            "enable_wandb": False,
                            "log_file_name": "local.log",
                            "project": "p",
                            "group": "g",
                            "entity": "e",
                        },
                    }
                )
                tl_off = log_mod.TrainLogger(log_dir=log_dir_off, rank=0, cfg=cfg_off)
                tl_off.finish()
        finally:
            for h in list(root_logger.handlers):
                if h not in orig_handlers:
                    root_logger.removeHandler(h)
                    h.close()
            root_logger.setLevel(orig_level)

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_checkpointing_fifo_symlink_quoting_and_run_train_snapshot_validation(
        self,
    ) -> None:
        from omegaconf import OmegaConf  # type: ignore[import-not-found]
        from omegaconf.basecontainer import (  # type: ignore[import-not-found]
            BaseContainer,
        )

        einops_stub = types.SimpleNamespace(
            rearrange=lambda x, *a, **k: x,
            repeat=lambda x, *a, **k: x,
        )
        hydra_stub = types.ModuleType("hydra")
        setattr(hydra_stub, "main", lambda *a, **k: (lambda fn: fn))
        hc_pkg = types.ModuleType("hydra.core")
        hhc_mod = types.ModuleType("hydra.core.hydra_config")
        setattr(hhc_mod, "HydraConfig", types.SimpleNamespace(get=lambda: None))
        hop_pkg = types.ModuleType("hydra.core.override_parser")
        hop_mod = types.ModuleType("hydra.core.override_parser.overrides_parser")
        setattr(hop_mod, "OverridesParser", types.SimpleNamespace(create=lambda: None))
        htypes_mod = types.ModuleType("hydra.types")
        setattr(htypes_mod, "RunMode", types.SimpleNamespace(RUN=1, MULTIRUN=2))
        train_stub = types.ModuleType("train")
        setattr(train_stub, "run_mp_training", lambda **kw: None)

        stub_mods: dict[str, Any] = {
            "einops": einops_stub,
            "train": train_stub,
        }
        if importlib.util.find_spec("hydra") is None:
            stub_mods.update(
                {
                    "hydra": hydra_stub,
                    "hydra.core": hc_pkg,
                    "hydra.core.hydra_config": hhc_mod,
                    "hydra.core.override_parser": hop_pkg,
                    "hydra.core.override_parser.overrides_parser": hop_mod,
                    "hydra.types": htypes_mod,
                }
            )

        with (
            patch.dict(os.environ, {"AUDIT_SNAPSHOT_SECRET": "SNAP_SECRET_XYZ"}),
            patch.dict(sys.modules, stub_mods),
            _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model", "run_train")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            ckpt_mod = importlib.import_module("utils.checkpointing")
            rt_mod = importlib.import_module("run_train")

            # 1. _run_with_cfg, _freeze_protected_sections_for_snapshot & _snapshot_protected_sections
            # must reject ${oc.env:...} when enable_wandb=True BEFORE resolving ngpus/optim/YAML.
            bad_snap_cfg = OmegaConf.create(
                {
                    "data": {"cache_dir": "/cache/${oc.env:AUDIT_SNAPSHOT_SECRET}"},
                    "logging": {"enable_wandb": True},
                }
            )
            with self.assertRaises(ValueError):
                rt_mod._freeze_protected_sections_for_snapshot(bad_snap_cfg)
            with self.assertRaises(ValueError):
                rt_mod._snapshot_protected_sections(bad_snap_cfg)

            bad_fresh_cfg = OmegaConf.create(
                {
                    "compute": {"ngpus": "${oc.env:AUDIT_SNAPSHOT_SECRET}"},
                    "optim": {"eps": 1e-8},
                    "logging": {"enable_wandb": True},
                }
            )
            fresh_out = pathlib.Path(tmpdir) / "fresh_out"
            fake_fresh_hydra = types.SimpleNamespace(
                mode=rt_mod.RunMode.RUN,
                run=types.SimpleNamespace(dir=str(fresh_out)),
                runtime=types.SimpleNamespace(
                    output_dir=str(fresh_out), cwd=str(tmpdir)
                ),
                overrides=types.SimpleNamespace(task=[]),
            )
            with (
                patch.object(rt_mod.HydraConfig, "get", return_value=fake_fresh_hydra),
                patch.object(rt_mod, "run_mp_training", lambda **kw: None),
                self.assertRaisesRegex(
                    ValueError, "Disallowed OmegaConf resolver"
                ) as fresh_ctx,
            ):
                rt_mod._run_with_cfg(bad_fresh_cfg)
            self.assertNotIn("SNAP_SECRET_XYZ", str(fresh_ctx.exception))
            self.assertFalse((fresh_out / "checkpoints").exists())

            # A relative load_dir is resolved against Hydra's launch cwd
            # (hydra.job.chdir=true moves the process into the new output dir).
            launch_cwd = pathlib.Path(tmpdir) / "launch_cwd"
            rel_run = "rel_saved_run_7f3c"
            (launch_cwd / rel_run / "checkpoints").mkdir(parents=True)
            self.assertFalse(os.path.exists(rel_run))
            seen_load_dirs: list[str] = []

            class _StopAfterResolve(Exception):
                pass

            def _record_resume(
                cfg: Any, task_overrides: Any = None, **kwargs: Any
            ) -> Any:
                seen_load_dirs.append(str(cfg.load_dir))
                raise _StopAfterResolve()

            chdir_out = pathlib.Path(tmpdir) / "chdir_out"

            def _resume_load_dir(load_dir: str) -> str:
                fake_chdir_hydra = types.SimpleNamespace(
                    mode=rt_mod.RunMode.RUN,
                    run=types.SimpleNamespace(dir=str(chdir_out)),
                    runtime=types.SimpleNamespace(
                        output_dir=str(chdir_out), cwd=str(launch_cwd)
                    ),
                    overrides=types.SimpleNamespace(task=[f"+load_dir={load_dir}"]),
                )
                seen_load_dirs.clear()
                with (
                    patch.object(
                        rt_mod.HydraConfig, "get", return_value=fake_chdir_hydra
                    ),
                    patch.object(rt_mod, "resolve_resume_config", _record_resume),
                    self.assertRaises(_StopAfterResolve),
                ):
                    rt_mod._run_with_cfg(
                        OmegaConf.create(
                            {"load_dir": load_dir, "logging": {"enable_wandb": False}}
                        )
                    )
                self.assertEqual(len(seen_load_dirs), 1)
                return seen_load_dirs[0]

            self.assertEqual(_resume_load_dir(rel_run), str(launch_cwd / rel_run))
            self.assertEqual(
                _resume_load_dir(f"./{rel_run}"), str(launch_cwd / rel_run)
            )
            abs_run = f"{launch_cwd}/./{rel_run}"
            self.assertEqual(_resume_load_dir(abs_run), abs_run)
            # Inside the new output dir (hydra.job.chdir=true), a path that exists only
            # there is kept; a missing path and a path present in both places resolve
            # against the launch cwd.
            job_cwd = pathlib.Path(tmpdir) / "job_cwd"
            (job_cwd / "only_in_job_cwd").mkdir(parents=True)
            (job_cwd / rel_run).mkdir()
            prev_cwd = os.getcwd()
            os.chdir(job_cwd)
            try:
                self.assertEqual(_resume_load_dir("only_in_job_cwd"), "only_in_job_cwd")
                self.assertEqual(
                    _resume_load_dir("missing_run"), str(launch_cwd / "missing_run")
                )
                self.assertEqual(_resume_load_dir(rel_run), str(launch_cwd / rel_run))
            finally:
                os.chdir(prev_cwd)

            # main() wraps hydra.output_subdir with ${oc.select:load_dir,null} so a
            # same-dir relaunch from a legacy custom .pth does not overwrite .hydra/config.yaml.
            legacy_out = pathlib.Path(tmpdir) / "legacy_custom_ckpt_run"
            (legacy_out / ".hydra").mkdir(parents=True)
            (legacy_out / ".hydra" / "config.yaml").write_text(
                "data:\n  train: wikitext103\n", encoding="utf-8"
            )
            custom_pth = legacy_out / "custom_step10.pth"
            custom_pth.write_bytes(b"legacy")

            composed_holder: list[Any] = []
            legacy_hydra = {
                "output_subdir": ".hydra",
                "runtime": {"output_dir": str(legacy_out)},
                "overrides": {"hydra": []},
            }
            # Composed configs, in call order: the legacy resume, then a fresh run.
            composed_specs: list[dict[str, Any]] = [
                {"load_dir": str(custom_pth), "hydra": legacy_hydra},
                {"hydra": legacy_hydra},
            ]

            class _FakeHydra:
                def compose_config(self, *args: Any, **kwargs: Any) -> Any:
                    return OmegaConf.create(composed_specs.pop(0))

            orig_fake_compose = _FakeHydra.compose_config

            def _fake_cli_main() -> None:
                c = _FakeHydra().compose_config()
                raw_wrapped = c.hydra._get_node("output_subdir")._value()
                resolved_sub = c.hydra.output_subdir
                fresh = _FakeHydra().compose_config()
                try:
                    fresh_sub = fresh.hydra.output_subdir
                except Exception as exc:
                    fresh_sub = f"unresolvable: {exc!r}"
                # A re-compose that already carries the wrapper (from the recorded
                # hydra.output_subdir override) must not wrap it again.
                composed_specs.append(
                    {
                        "load_dir": str(custom_pth),
                        "hydra": {**legacy_hydra, "output_subdir": raw_wrapped},
                    }
                )
                again = _FakeHydra().compose_config()
                composed_holder.append(
                    (
                        raw_wrapped,
                        resolved_sub,
                        fresh_sub,
                        again.hydra._get_node("output_subdir")._value(),
                        OmegaConf.to_container(c.hydra.overrides.hydra, resolve=False),
                    )
                )

            fake_internal = types.ModuleType("hydra._internal")
            fake_internal_hydra = types.ModuleType("hydra._internal.hydra")
            setattr(fake_internal_hydra, "Hydra", _FakeHydra)
            setattr(fake_internal, "hydra", fake_internal_hydra)
            prev_internal = {
                k: sys.modules.get(k)
                for k in ("hydra._internal", "hydra._internal.hydra")
            }
            sys.modules["hydra._internal"] = fake_internal
            sys.modules["hydra._internal.hydra"] = fake_internal_hydra
            prev_res_before = BaseContainer._resolvers.get("_fm_safe_output_subdir")
            try:
                with patch.object(rt_mod, "_cli_main", _fake_cli_main):
                    rt_mod.main(cfg=None)
            finally:
                for k, prev in prev_internal.items():
                    if prev is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = prev
            self.assertEqual(len(composed_holder), 1)
            raw_wrapped, resolved_sub, fresh_sub, rewrapped, h_ovs = composed_holder[0]
            self.assertIn("${oc.select:load_dir,null}", raw_wrapped)
            self.assertIsNone(resolved_sub)
            self.assertEqual(fresh_sub, ".hydra")
            self.assertEqual(rewrapped, raw_wrapped)
            self.assertEqual(
                [o for o in h_ovs if o.startswith("hydra.output_subdir=")],
                [
                    "hydra.output_subdir="
                    + ckpt_mod._quote_hydra_single_override(raw_wrapped)
                ],
            )
            self.assertIs(_FakeHydra.__dict__["compose_config"], orig_fake_compose)
            self.assertIs(
                BaseContainer._resolvers.get("_fm_safe_output_subdir"), prev_res_before
            )

            # _resolve_hydra_output_dir prefers runtime.output_dir (safe under hydra.job.chdir=true).
            fake_hcfg = types.SimpleNamespace(
                mode=rt_mod.RunMode.RUN,
                run=types.SimpleNamespace(dir="rel_exp"),
                runtime=types.SimpleNamespace(output_dir="/abs/workspace/rel_exp"),
            )
            self.assertEqual(
                rt_mod._resolve_hydra_output_dir(fake_hcfg), "/abs/workspace/rel_exp"
            )

            # Local W&B-off snapshot remains allowed.
            ok_snap_cfg = OmegaConf.create(
                {
                    "data": {"cache_dir": "/cache/${oc.env:AUDIT_SNAPSHOT_SECRET}"},
                    "logging": {"enable_wandb": False},
                }
            )
            frozen = rt_mod._freeze_protected_sections_for_snapshot(ok_snap_cfg)
            self.assertEqual(frozen.data.cache_dir, "/cache/SNAP_SECRET_XYZ")

            # 2. FIFO (direct or via symlink) at checkpoint path must fail immediately
            # without blocking, while a symlink to a regular checkpoint loads cleanly,
            # and load_model_from_path defaults to wrap_ddp=False (avoiding DDP on eval/CPU).
            ckpt_dir = pathlib.Path(tmpdir) / "checkpoints"
            ckpt_dir.mkdir()
            if hasattr(os, "mkfifo"):
                fifo_ckpt = ckpt_dir / "checkpoint.pth"
                os.mkfifo(fifo_ckpt)
                with self.assertRaises(ValueError):
                    _call_unblocked(
                        self,
                        fifo_ckpt,
                        lambda: ckpt_mod._open_regular_checkpoint_readonly(fifo_ckpt),
                    )
                fifo_link = ckpt_dir / "fifo_link.pth"
                os.symlink(fifo_ckpt, fifo_link)
                with self.assertRaises(ValueError):
                    _call_unblocked(
                        self,
                        fifo_ckpt,
                        lambda: ckpt_mod._open_regular_checkpoint_readonly(fifo_link),
                    )

            real_ckpt = pathlib.Path(tmpdir) / "real.pth"
            torch.save({"model": {}}, real_ckpt)
            sym_ckpt = ckpt_dir / "sym.pth"
            os.symlink(real_ckpt, sym_ckpt)
            with ckpt_mod._open_regular_checkpoint_readonly(sym_ckpt) as sym_fp:
                self.assertEqual(sym_fp.read(), real_ckpt.read_bytes())
                if hasattr(os, "O_NONBLOCK"):
                    # The FIFO-safe open uses O_NONBLOCK; the returned reader must block.
                    self.assertTrue(os.get_blocking(sym_fp.fileno()))

            with patch.dict(
                sys.modules, {"data": types.SimpleNamespace(DataState=object)}
            ):
                state_mod = importlib.import_module("logic.state")
                with state_mod._open_regular_checkpoint_readonly(sym_ckpt) as st_fp:
                    self.assertEqual(st_fp.read(), real_ckpt.read_bytes())
                    if hasattr(os, "O_NONBLOCK"):
                        self.assertTrue(os.get_blocking(st_fp.fileno()))

            class _TinyEvalModel(torch.nn.Module):
                def __init__(self, config: Any, vocab_size: int, masked: bool) -> None:
                    super().__init__()
                    self.w = torch.nn.Parameter(torch.zeros(1))

            class _FailDDP(torch.nn.Module):
                def __init__(self, *a: Any, **kw: Any) -> None:
                    raise AssertionError("eval load must not wrap in DDP")

            eval_ckpt = pathlib.Path(tmpdir) / "eval_ckpt.pth"
            torch.save({"model": {"w": torch.tensor([3.0])}}, eval_ckpt)
            with (
                patch.object(ckpt_mod, "Transformer", _TinyEvalModel),
                patch.object(torch.distributed, "is_initialized", return_value=True),
                patch.object(ckpt_mod, "DDP", _FailDDP),
            ):
                loaded_m = ckpt_mod.load_model_from_path(
                    work_dir=str(eval_ckpt),
                    source_distribution=types.SimpleNamespace(masked=False),
                    device=torch.device("cpu"),
                    vocab_size=8,
                    cfg={},
                )
            self.assertIsInstance(loaded_m, _TinyEvalModel)

            # 3. _quote_omegaconf_resolver_arg & _quote_hydra_single_override preserve
            # quoted interpolations (including quoted `{` / `}`), trailing `\\\n`, and `???`,
            # and _safe_output_subdir_resolver protects legacy custom-named .pth checkpoints.
            resolver_name = "_fm_safe_output_subdir"
            prev_resolver = BaseContainer._resolvers.get(resolver_name)
            BaseContainer._resolvers[resolver_name] = (
                ckpt_mod._safe_output_subdir_resolver
            )
            try:
                nonexistent = str(pathlib.Path(tmpdir) / "no_ckpt_here")
                for raw_val, expected in (
                    ('${oc.select:missing,"fallback"}', "fallback"),
                    ('${oc.select:missing,"}"}', "}"),
                    ('${oc.select:missing,"{"}', "{"),
                    ("a\\\n", "a\\\n"),
                    ("???", "???"),
                    ("a,b", "a,b"),
                    (r"foo\bar", r"foo\bar"),
                ):
                    with self.subTest(raw_val=raw_val):
                        quoted = ckpt_mod._quote_omegaconf_resolver_arg(raw_val)
                        wrapped = f"${{{resolver_name}:${{out_dir}},{quoted}}}"
                        test_cfg = OmegaConf.create(
                            {"out_dir": nonexistent, "sub": wrapped}
                        )
                        self.assertEqual(test_cfg.sub, expected)

                legacy_dir = pathlib.Path(tmpdir) / "legacy_run"
                (legacy_dir / "checkpoints").mkdir(parents=True)
                custom_pth = legacy_dir / "checkpoints" / "custom_step_50.pth"
                custom_pth.write_bytes(b"ckpt")
                legacy_cfg = OmegaConf.create(
                    {
                        "out_dir": str(legacy_dir),
                        "load_dir": str(custom_pth),
                        "sub": f'${{{resolver_name}:${{out_dir}},".hydra",${{oc.select:load_dir,null}}}}',
                    }
                )
                self.assertIsNone(legacy_cfg.sub)
                # Only a checkpoint of the output dir itself disables output_subdir.
                other_run = pathlib.Path(tmpdir) / "other_run"
                (other_run / "checkpoints").mkdir(parents=True)
                (other_run / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
                no_ckpt_run = pathlib.Path(tmpdir) / "no_ckpt_run"
                for out_dir, resume_dir in (
                    (pathlib.Path(tmpdir) / "new_out", other_run),
                    (no_ckpt_run, no_ckpt_run),
                ):
                    with self.subTest(out_dir=out_dir.name):
                        resume_cfg = OmegaConf.create(
                            {
                                "out_dir": str(out_dir),
                                "load_dir": str(resume_dir),
                                "sub": f'${{{resolver_name}:${{out_dir}},".hydra",${{oc.select:load_dir,null}}}}',
                            }
                        )
                        self.assertEqual(resume_cfg.sub, ".hydra")
            finally:
                if prev_resolver is None:
                    BaseContainer._resolvers.pop(resolver_name, None)
                else:
                    BaseContainer._resolvers[resolver_name] = prev_resolver

            # _quote_hydra_single_override must not double backslashes before trailing `\n`.
            self.assertEqual(ckpt_mod._quote_hydra_single_override("a\\\n"), "'a\\\n'")
            self.assertEqual(ckpt_mod._quote_hydra_single_override("a\\"), "'a\\\\'")

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_same_dir_relaunch_validates_resolvers_when_saved_run_enables_wandb(
        self,
    ) -> None:
        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        einops_stub = types.SimpleNamespace(
            rearrange=lambda x, *a, **k: x,
            repeat=lambda x, *a, **k: x,
        )
        train_stub = types.ModuleType("train")
        setattr(train_stub, "run_mp_training", lambda **kw: None)
        stub_mods: dict[str, Any] = {"einops": einops_stub, "train": train_stub}
        if importlib.util.find_spec("hydra") is None:
            hydra_stub = types.ModuleType("hydra")
            setattr(hydra_stub, "main", lambda *a, **k: (lambda fn: fn))
            hc_pkg = types.ModuleType("hydra.core")
            hhc_mod = types.ModuleType("hydra.core.hydra_config")
            setattr(hhc_mod, "HydraConfig", types.SimpleNamespace(get=lambda: None))
            hop_pkg = types.ModuleType("hydra.core.override_parser")
            hop_mod = types.ModuleType("hydra.core.override_parser.overrides_parser")

            class _MiniOverride:
                def __init__(self, raw: str) -> None:
                    k, _, v = raw.lstrip("+").partition("=")
                    self.key_or_group = k
                    self._v = v

                def is_delete(self) -> bool:
                    return False

                def value(self) -> str:
                    return self._v

            class _MiniParser:
                @staticmethod
                def create() -> "_MiniParser":
                    return _MiniParser()

                def parse_overrides(self, items: Any) -> list[Any]:
                    return [_MiniOverride(str(x)) for x in items]

            setattr(hop_mod, "OverridesParser", _MiniParser)
            htypes_mod = types.ModuleType("hydra.types")
            setattr(htypes_mod, "RunMode", types.SimpleNamespace(RUN=1, MULTIRUN=2))
            stub_mods.update(
                {
                    "hydra": hydra_stub,
                    "hydra.core": hc_pkg,
                    "hydra.core.hydra_config": hhc_mod,
                    "hydra.core.override_parser": hop_pkg,
                    "hydra.core.override_parser.overrides_parser": hop_mod,
                    "hydra.types": htypes_mod,
                }
            )

        with (
            patch.dict(os.environ, {"AUDIT_RELAUNCH_SECRET": "RELAUNCH_SECRET_XYZ"}),
            patch.dict(sys.modules, stub_mods),
            _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model", "run_train")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            rt_mod = importlib.import_module("run_train")
            # The run was started with W&B on (saved run config) and is relaunched
            # with the shipped defaults (W&B off) plus an override that reads an
            # environment variable. Check both saved-config layouts.
            saved = {
                "compute": {"ngpus": 1, "nodes": 1},
                "logging": {"enable_wandb": True, "group": None},
                "optim": {"lr": 3e-4, "eps": 1e-8},
            }
            override = "logging.group=${oc.env:AUDIT_RELAUNCH_SECRET}"
            for layout in ("checkpoints/run_config.yaml", ".hydra/config.yaml"):
                with self.subTest(layout=layout):
                    run_dir = pathlib.Path(tmpdir) / layout.split("/")[0].strip(".")
                    (run_dir / "checkpoints").mkdir(parents=True)
                    (run_dir / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
                    (run_dir / layout).parent.mkdir(parents=True, exist_ok=True)
                    (run_dir / layout).write_text(
                        OmegaConf.to_yaml(OmegaConf.create(saved)), encoding="utf-8"
                    )
                    composed = OmegaConf.create(
                        {
                            "compute": {"ngpus": 1, "nodes": 1},
                            "logging": {
                                "enable_wandb": False,
                                "group": "${oc.env:AUDIT_RELAUNCH_SECRET}",
                            },
                            "optim": {"lr": 3e-4, "eps": 1e-8},
                        }
                    )
                    fake_hydra = types.SimpleNamespace(
                        mode=rt_mod.RunMode.RUN,
                        run=types.SimpleNamespace(dir=str(run_dir)),
                        runtime=types.SimpleNamespace(
                            output_dir=str(run_dir), cwd=tmpdir
                        ),
                        # Hydra stores the task overrides in a ListConfig.
                        overrides=OmegaConf.create({"task": [override]}),
                    )
                    launched: list[Any] = []
                    with (
                        patch.object(
                            rt_mod.HydraConfig, "get", return_value=fake_hydra
                        ),
                        patch.object(
                            rt_mod,
                            "run_mp_training",
                            lambda launched=launched, **kw: launched.append(kw),
                        ),
                        self.assertRaisesRegex(
                            ValueError, "Disallowed OmegaConf resolver"
                        ) as exc_ctx,
                    ):
                        rt_mod._run_with_cfg(composed, cli_mode=True)
                    self.assertNotIn("RELAUNCH_SECRET_XYZ", str(exc_ctx.exception))
                    self.assertEqual(launched, [])

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_mapping_wandb_validation_yaml_fifo_toctou_and_logger_fifo_safety(
        self,
    ) -> None:
        import logging as std_logging

        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        einops_stub = types.SimpleNamespace(
            rearrange=lambda x, *a, **k: x,
            repeat=lambda x, *a, **k: x,
        )
        wandb_stub = types.ModuleType("wandb")
        train_stub = types.ModuleType("train")
        setattr(train_stub, "run_mp_training", lambda **kw: None)
        stub_mods: dict[str, Any] = {
            "einops": einops_stub,
            "wandb": wandb_stub,
            "train": train_stub,
        }
        if importlib.util.find_spec("hydra") is None:
            hydra_stub = types.ModuleType("hydra")
            setattr(hydra_stub, "main", lambda *a, **k: (lambda fn: fn))
            hc_pkg = types.ModuleType("hydra.core")
            hhc_mod = types.ModuleType("hydra.core.hydra_config")
            setattr(hhc_mod, "HydraConfig", types.SimpleNamespace(get=lambda: None))
            hop_pkg = types.ModuleType("hydra.core.override_parser")
            hop_mod = types.ModuleType("hydra.core.override_parser.overrides_parser")
            setattr(
                hop_mod, "OverridesParser", types.SimpleNamespace(create=lambda: None)
            )
            htypes_mod = types.ModuleType("hydra.types")
            setattr(htypes_mod, "RunMode", types.SimpleNamespace(RUN=1, MULTIRUN=2))
            stub_mods.update(
                {
                    "hydra": hydra_stub,
                    "hydra.core": hc_pkg,
                    "hydra.core.hydra_config": hhc_mod,
                    "hydra.core.override_parser": hop_pkg,
                    "hydra.core.override_parser.overrides_parser": hop_mod,
                    "hydra.types": htypes_mod,
                }
            )

        with (
            patch.dict(os.environ, {"AUDIT_MAPPING_SECRET": "MAP_SECRET_777"}),
            patch.dict(sys.modules, stub_mods),
            _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model", "run_train")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cv_mod = importlib.import_module("utils.config_validation")
            ckpt_mod = importlib.import_module("utils.checkpointing")
            log_mod = importlib.import_module("utils.logging")
            rt_mod = importlib.import_module("run_train")

            # 1. validate_if_wandb_enabled must NOT execute resolvers when a plain Mapping
            # wraps a DictConfig logging section, and must validate when a plain Mapping
            # wraps an object logging section with enable_wandb=True.
            hits: list[str] = []
            resolver_name = "_fm_audit_probe_mapping"

            def _probe_resolver(x: Any = "") -> str:
                hits.append(str(x))
                return f"HIT:{x}"

            OmegaConf.register_new_resolver(
                resolver_name, _probe_resolver, replace=True
            )
            try:
                # Top-level DictConfig (both struct=False and struct=True) AND plain Mapping
                # wrapping DictConfig must never execute resolvers inside logging/enable_wandb.
                top_dc_struct = OmegaConf.create(
                    {"logging": {"enable_wandb": f"${{{resolver_name}:top_dc_struct}}"}}
                )
                OmegaConf.set_struct(top_dc_struct, True)
                for label, bad_cfg in (
                    (
                        "top_level_dc",
                        OmegaConf.create(
                            {
                                "logging": {
                                    "enable_wandb": f"${{{resolver_name}:top_dc}}"
                                }
                            }
                        ),
                    ),
                    ("top_level_dc_struct", top_dc_struct),
                    (
                        "dict_wrapping_dc",
                        {
                            "logging": OmegaConf.create(
                                {"enable_wandb": f"${{{resolver_name}:ran_before_val}}"}
                            )
                        },
                    ),
                ):
                    with (
                        self.subTest(case=label),
                        self.assertRaisesRegex(
                            ValueError, "Disallowed OmegaConf resolver"
                        ),
                    ):
                        cv_mod.validate_if_wandb_enabled(
                            bad_cfg, omegaconf_module=OmegaConf
                        )
                    self.assertEqual(hits, [])

                cfg_ns_in_dict = {
                    "logging": types.SimpleNamespace(enable_wandb=True),
                    "secret": OmegaConf.create(
                        {"val": "${oc.env:AUDIT_MAPPING_SECRET}"}
                    ),
                }
                with self.assertRaisesRegex(
                    ValueError, "Disallowed OmegaConf resolver"
                ):
                    cv_mod.validate_if_wandb_enabled(
                        cfg_ns_in_dict, omegaconf_module=OmegaConf
                    )
            finally:
                OmegaConf.clear_resolver(resolver_name)

            # 2. load_cfg_from_path and run_train single-read YAML loading:
            # FIFOs (direct or symlinked) fail fast with ValueError instead of hanging
            # or silently falling through; symlinked regular YAML loads cleanly;
            # run_config.yaml is read once (no double-read TOCTOU).
            sym_run = pathlib.Path(tmpdir) / "sym_yaml_run"
            (sym_run / "checkpoints").mkdir(parents=True)
            real_yaml = pathlib.Path(tmpdir) / "real_run_config.yaml"
            real_yaml.write_text("optim:\n  lr: 0.001\n", encoding="utf-8")
            os.symlink(real_yaml, sym_run / "checkpoints" / "run_config.yaml")
            loaded_sym_cfg = ckpt_mod.load_cfg_from_path(str(sym_run))
            self.assertAlmostEqual(float(loaded_sym_cfg.optim.lr), 0.001)

            if hasattr(os, "mkfifo"):
                fifo_hydra_run = pathlib.Path(tmpdir) / "fifo_hydra_run"
                (fifo_hydra_run / ".hydra").mkdir(parents=True)
                fifo_hydra_yaml = fifo_hydra_run / ".hydra" / "config.yaml"
                os.mkfifo(fifo_hydra_yaml)
                with self.assertRaises(ValueError):
                    _call_unblocked(
                        self,
                        fifo_hydra_yaml,
                        lambda: ckpt_mod.load_cfg_from_path(str(fifo_hydra_run)),
                    )

                # FIFO at checkpoints/run_config.yaml must fail loud rather than silently
                # falling through to .hydra/config.yaml.
                fifo_run_cfg_dir = pathlib.Path(tmpdir) / "fifo_run_cfg"
                (fifo_run_cfg_dir / "checkpoints").mkdir(parents=True)
                (fifo_run_cfg_dir / ".hydra").mkdir(parents=True)
                (fifo_run_cfg_dir / ".hydra" / "config.yaml").write_text(
                    "optim:\n  lr: 0.5\n", encoding="utf-8"
                )
                fifo_run_cfg = fifo_run_cfg_dir / "checkpoints" / "run_config.yaml"
                os.mkfifo(fifo_run_cfg)
                with self.assertRaises(ValueError):
                    _call_unblocked(
                        self,
                        fifo_run_cfg,
                        lambda: ckpt_mod.load_cfg_from_path(str(fifo_run_cfg_dir)),
                    )

            # Single-read TOCTOU check in run_train._run_with_cfg: swapping run_config.yaml
            # right after _read_regular_text_bounded must not change base_cfg.
            toctou_dir = pathlib.Path(tmpdir) / "toctou_run"
            (toctou_dir / "checkpoints").mkdir(parents=True)
            (toctou_dir / ".hydra").mkdir(parents=True)
            (toctou_dir / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
            rc_path = toctou_dir / "checkpoints" / "run_config.yaml"
            rc_path.write_text(
                "compute:\n  ngpus: 1\n  nodes: 1\n"
                "logging:\n  enable_wandb: false\n"
                "optim:\n  lr: 0.001\n  eps: 1.0e-8\n",
                encoding="utf-8",
            )
            real_read_bounded = ckpt_mod._read_regular_text_bounded
            read_count = [0]

            def _read_once_then_swap(p: pathlib.Path, *a: Any, **kw: Any) -> str:
                txt = real_read_bounded(p, *a, **kw)
                if p == rc_path:
                    read_count[0] += 1
                    rc_path.write_text(
                        "compute:\n  ngpus: 1\n  nodes: 1\n"
                        "logging:\n  enable_wandb: false\n"
                        "optim:\n  lr: 999.0\n  eps: 1.0e-8\n",
                        encoding="utf-8",
                    )
                return txt

            seen_cfgs: list[Any] = []
            fake_toctou_hydra = types.SimpleNamespace(
                mode=rt_mod.RunMode.RUN,
                run=types.SimpleNamespace(dir=str(toctou_dir)),
                runtime=types.SimpleNamespace(output_dir=str(toctou_dir), cwd=tmpdir),
                overrides=types.SimpleNamespace(task=[]),
            )
            with (
                patch.object(
                    ckpt_mod,
                    "_read_regular_text_bounded",
                    side_effect=_read_once_then_swap,
                ),
                patch.object(rt_mod.HydraConfig, "get", return_value=fake_toctou_hydra),
                patch.object(
                    rt_mod, "run_mp_training", lambda **kw: seen_cfgs.append(kw["cfg"])
                ),
            ):
                rt_mod._run_with_cfg(
                    OmegaConf.create(
                        {
                            "compute": {"ngpus": 1, "nodes": 1},
                            "logging": {"enable_wandb": False},
                            "optim": {"lr": 0.001, "eps": 1e-8},
                        }
                    ),
                    cli_mode=True,
                )
            self.assertEqual(read_count[0], 1)
            self.assertEqual(len(seen_cfgs), 1)
            self.assertAlmostEqual(float(seen_cfgs[0].optim.lr), 0.001)

            # 3. get_logger / _RegularFileHandler must reject FIFOs (direct or symlinked,
            # with or without open reader) without blocking, while preserving symlinks
            # (including pre-created dangling links) and process umask modes.
            root_logger = std_logging.getLogger()
            orig_handlers = list(root_logger.handlers)
            orig_level = root_logger.level
            try:
                if hasattr(os, "mkfifo"):
                    log_fifo = pathlib.Path(tmpdir) / "train.fifo.log"
                    os.mkfifo(log_fifo)

                    # Unblock writer with O_RDONLY if _open blocks.
                    def _call_unblocked_write(fifo_p: pathlib.Path, fn: Any) -> Any:
                        box: dict[str, Any] = {}

                        def _run() -> None:
                            try:
                                box["value"] = fn()
                            except BaseException as exc:
                                box["exc"] = exc

                        th = threading.Thread(target=_run, daemon=True)
                        th.start()
                        th.join(timeout=20)
                        if th.is_alive():
                            try:
                                os.close(os.open(fifo_p, os.O_RDONLY | os.O_NONBLOCK))
                            except OSError:
                                pass
                            th.join(timeout=20)
                            self.fail(f"opening {fifo_p.name} blocked on a FIFO")
                        if "exc" in box:
                            raise box["exc"]
                        return box.get("value")

                    # assertRaises(Exception) also catches the hang failure; the
                    # exact type check keeps ENXIO from passing as "failed fast".
                    with self.assertRaises(Exception) as fifo_ctx:
                        _call_unblocked_write(
                            log_fifo, lambda: log_mod.get_logger(log_fifo, rank=0)
                        )
                    self.assertIsInstance(fifo_ctx.exception, ValueError)
                    reader_fd = os.open(log_fifo, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        with self.assertRaises(ValueError):
                            log_mod.get_logger(log_fifo, rank=0)
                        self.assertEqual(os.read(reader_fd, 64), b"")
                    finally:
                        os.close(reader_fd)

                    sym_fifo_log = pathlib.Path(tmpdir) / "sym_fifo.log"
                    os.symlink(log_fifo, sym_fifo_log)
                    with self.assertRaises(ValueError):
                        _call_unblocked_write(
                            log_fifo, lambda: log_mod.get_logger(sym_fifo_log, rank=0)
                        )

                # Pre-created dangling symlink creates target with umask mode and keeps link.
                link_run_dir = pathlib.Path(tmpdir) / "log_link_run"
                (link_run_dir / "logs").mkdir(parents=True)
                dangling_log = link_run_dir / "train.log"
                os.symlink(pathlib.Path("logs") / "out.log", dangling_log)
                old_umask = os.umask(0o022)
                try:
                    try:
                        lg = log_mod.get_logger(dangling_log, rank=0)
                    except OSError as exc:
                        self.fail(
                            f"get_logger did not follow the dangling link: {exc!r}"
                        )
                    lg.info("hello_dangling_link")
                finally:
                    os.umask(old_umask)
                    log_mod._close_owned_handlers(root_logger)
                self.assertTrue(dangling_log.is_symlink())
                target_log = link_run_dir / "logs" / "out.log"
                self.assertEqual(target_log.stat().st_mode & 0o777, 0o644)
                self.assertIn(
                    "hello_dangling_link", target_log.read_text(encoding="utf-8")
                )
            finally:
                log_mod._close_owned_handlers(root_logger)
                root_logger.handlers[:] = orig_handlers
                root_logger.setLevel(orig_level)

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_resume_reads_run_config_once_names_yaml_errors_and_bounds_size(
        self,
    ) -> None:
        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        einops_stub = types.SimpleNamespace(
            rearrange=lambda x, *a, **k: x,
            repeat=lambda x, *a, **k: x,
        )
        train_stub = types.ModuleType("train")
        setattr(train_stub, "run_mp_training", lambda **kw: None)
        stub_mods: dict[str, Any] = {"einops": einops_stub, "train": train_stub}
        if importlib.util.find_spec("hydra") is None:
            hydra_stub = types.ModuleType("hydra")
            setattr(hydra_stub, "main", lambda *a, **k: (lambda fn: fn))
            hc_pkg = types.ModuleType("hydra.core")
            hhc_mod = types.ModuleType("hydra.core.hydra_config")
            setattr(hhc_mod, "HydraConfig", types.SimpleNamespace(get=lambda: None))
            hop_pkg = types.ModuleType("hydra.core.override_parser")
            hop_mod = types.ModuleType("hydra.core.override_parser.overrides_parser")
            setattr(
                hop_mod, "OverridesParser", types.SimpleNamespace(create=lambda: None)
            )
            htypes_mod = types.ModuleType("hydra.types")
            setattr(htypes_mod, "RunMode", types.SimpleNamespace(RUN=1, MULTIRUN=2))
            stub_mods.update(
                {
                    "hydra": hydra_stub,
                    "hydra.core": hc_pkg,
                    "hydra.core.hydra_config": hhc_mod,
                    "hydra.core.override_parser": hop_pkg,
                    "hydra.core.override_parser.overrides_parser": hop_mod,
                    "hydra.types": htypes_mod,
                }
            )

        with (
            patch.dict(sys.modules, stub_mods),
            _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model", "run_train")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cv_mod = importlib.import_module("utils.config_validation")
            ckpt_mod = importlib.import_module("utils.checkpointing")
            rt_mod = importlib.import_module("run_train")

            # 0. An object whose logging attribute is a DictConfig is checked without
            # running resolvers, like DictConfig and Mapping candidates.
            hits: list[str] = []

            def _probe_object(x: Any = "") -> str:
                hits.append(str(x))
                return f"HIT:{x}"

            OmegaConf.register_new_resolver(
                "_fm_audit_probe_object", _probe_object, replace=True
            )
            try:
                with self.assertRaisesRegex(
                    ValueError, "Disallowed OmegaConf resolver"
                ):
                    cv_mod.validate_if_wandb_enabled(
                        types.SimpleNamespace(
                            logging=OmegaConf.create(
                                {"enable_wandb": "${_fm_audit_probe_object:obj}"}
                            )
                        ),
                        omegaconf_module=OmegaConf,
                    )
                self.assertEqual(hits, [])
            finally:
                OmegaConf.clear_resolver("_fm_audit_probe_object")

            saved_yaml = (
                "compute:\n  ngpus: 1\n  nodes: 1\n"
                "logging:\n  enable_wandb: false\n"
                "optim:\n  lr: 0.001\n  eps: 1.0e-08\n"
            )
            composed: dict[str, Any] = {
                "compute": {"ngpus": 1, "nodes": 1},
                "logging": {"enable_wandb": False},
                "optim": {"lr": 0.001, "eps": 1e-8},
            }

            def _make_run(name: str) -> pathlib.Path:
                run_dir = pathlib.Path(tmpdir) / name
                (run_dir / "checkpoints").mkdir(parents=True)
                (run_dir / ".hydra").mkdir()
                (run_dir / "checkpoints" / "checkpoint.pth").write_bytes(b"ckpt")
                return run_dir

            def _hydra(run_dir: pathlib.Path, task: list[str]) -> Any:
                return types.SimpleNamespace(
                    mode=rt_mod.RunMode.RUN,
                    run=types.SimpleNamespace(dir=str(run_dir)),
                    runtime=types.SimpleNamespace(output_dir=str(run_dir), cwd=tmpdir),
                    overrides=types.SimpleNamespace(task=task),
                )

            # 1. An explicit load_dir in the output dir (run root or checkpoint file)
            # reads run_config.yaml once: a swap after that read changes neither the
            # training config nor the .hydra/config.yaml copy.
            real_read = ckpt_mod._read_regular_text_bounded
            for label in ("root", "checkpoint_file"):
                with self.subTest(explicit_load_dir=label):
                    run_dir = _make_run(f"explicit_{label}")
                    rc_path = run_dir / "checkpoints" / "run_config.yaml"
                    rc_path.write_text(saved_yaml, encoding="utf-8")
                    load_dir = str(
                        run_dir
                        if label == "root"
                        else run_dir / "checkpoints" / "checkpoint.pth"
                    )
                    rc_reads: list[str] = []

                    def _read_then_swap(
                        p: Any,
                        *a: Any,
                        rc_path: pathlib.Path = rc_path,
                        rc_reads: list[str] = rc_reads,
                        **kw: Any,
                    ) -> str:
                        txt = real_read(p, *a, **kw)
                        if pathlib.Path(p) == rc_path:
                            rc_reads.append(txt)
                            rc_path.write_text(
                                saved_yaml.replace("lr: 0.001", "lr: 999.0"),
                                encoding="utf-8",
                            )
                        return txt

                    launched: list[Any] = []
                    with (
                        patch.object(
                            ckpt_mod,
                            "_read_regular_text_bounded",
                            side_effect=_read_then_swap,
                        ),
                        patch.object(
                            rt_mod.HydraConfig,
                            "get",
                            return_value=_hydra(run_dir, [f"+load_dir={load_dir}"]),
                        ),
                        patch.object(
                            rt_mod,
                            "run_mp_training",
                            lambda launched=launched, **kw: launched.append(kw["cfg"]),
                        ),
                    ):
                        rt_mod._run_with_cfg(
                            OmegaConf.create(dict(composed, load_dir=load_dir)),
                            cli_mode=True,
                        )
                    self.assertEqual(len(rc_reads), 1)
                    self.assertEqual(len(launched), 1)
                    self.assertEqual(float(launched[0].optim.lr), 0.001)
                    self.assertEqual(
                        (run_dir / ".hydra" / "config.yaml").read_text(
                            encoding="utf-8"
                        ),
                        saved_yaml,
                    )

            # 2. YAML errors name the file, as OmegaConf.load(path) did.
            bad_run = _make_run("bad_yaml")
            bad_rc = bad_run / "checkpoints" / "run_config.yaml"
            bad_rc.write_text("optim: [1, 2\nlr: 3\n", encoding="utf-8")
            for label, call in (
                (
                    "load_cfg_from_path",
                    lambda: ckpt_mod.load_cfg_from_path(str(bad_run)),
                ),
                (
                    "same_dir_relaunch",
                    lambda: rt_mod._run_with_cfg(
                        OmegaConf.create(composed), cli_mode=True
                    ),
                ),
            ):
                with (
                    self.subTest(yaml_error=label),
                    patch.object(
                        rt_mod.HydraConfig, "get", return_value=_hydra(bad_run, [])
                    ),
                    patch.object(rt_mod, "run_mp_training", lambda **kw: None),
                ):
                    try:
                        call()
                    except Exception as exc:
                        self.assertIn(os.path.abspath(bad_rc), str(exc))
                    else:
                        self.fail("a malformed run_config.yaml loaded")

            # 3. A dangling run_config.yaml symlink fails instead of silently loading
            # .hydra/config.yaml.
            dangling_run = _make_run("dangling_link")
            (dangling_run / ".hydra" / "config.yaml").write_text(
                "optim:\n  lr: 0.5\n", encoding="utf-8"
            )
            os.symlink(
                pathlib.Path(tmpdir) / "deleted_shared.yaml",
                dangling_run / "checkpoints" / "run_config.yaml",
            )
            try:
                fallback_cfg = ckpt_mod.load_cfg_from_path(str(dangling_run))
            except ValueError as exc:
                self.assertIn("dangling symlink", str(exc))
            else:
                self.fail(
                    f"loaded .hydra/config.yaml instead (lr={fallback_cfg.optim.lr})"
                )

            # 4. A FIFO at run_config.yaml (or at .hydra/config.yaml without a
            # run_config.yaml) fails a same-dir relaunch at once instead of hanging or
            # resuming from another config.
            if hasattr(os, "mkfifo"):
                fifo_rc_run = _make_run("fifo_run_config")
                (fifo_rc_run / ".hydra" / "config.yaml").write_text(
                    saved_yaml, encoding="utf-8"
                )
                os.mkfifo(fifo_rc_run / "checkpoints" / "run_config.yaml")
                fifo_hydra_run = _make_run("fifo_hydra_config")
                os.mkfifo(fifo_hydra_run / ".hydra" / "config.yaml")
                for label, run_dir, fifo in (
                    (
                        "run_config",
                        fifo_rc_run,
                        fifo_rc_run / "checkpoints" / "run_config.yaml",
                    ),
                    (
                        "hydra_config",
                        fifo_hydra_run,
                        fifo_hydra_run / ".hydra" / "config.yaml",
                    ),
                ):
                    launched_fifo: list[Any] = []
                    with self.subTest(fifo=label):
                        # assertRaises(Exception) also catches the hang failure; the
                        # type check keeps another error from passing as "failed fast".
                        with (
                            patch.object(
                                rt_mod.HydraConfig,
                                "get",
                                return_value=_hydra(run_dir, []),
                            ),
                            patch.object(
                                rt_mod,
                                "run_mp_training",
                                lambda launched_fifo=launched_fifo, **kw: (
                                    launched_fifo.append(kw)
                                ),
                            ),
                            self.assertRaises(Exception) as fifo_ctx,
                        ):
                            _call_unblocked(
                                self,
                                fifo,
                                lambda: rt_mod._run_with_cfg(
                                    OmegaConf.create(composed), cli_mode=True
                                ),
                            )
                        self.assertIsInstance(fifo_ctx.exception, ValueError)
                        self.assertEqual(launched_fifo, [])

            # 5. Size bound: one byte over 10 MiB (sparse file) fails before parsing;
            # a file of exactly max_bytes still loads.
            big_run = _make_run("oversized")
            with open(big_run / "checkpoints" / "run_config.yaml", "wb") as big_fp:
                big_fp.truncate(10 * 1024 * 1024 + 1)
            try:
                ckpt_mod.load_cfg_from_path(str(big_run))
            except Exception as exc:
                self.assertIsInstance(exc, ValueError)
                self.assertIn("exceeded maximum allowed size", str(exc))
            else:
                self.fail("an oversized run_config.yaml loaded")
            small_yaml = pathlib.Path(tmpdir) / "small.yaml"
            small_yaml.write_text("a: 1\n", encoding="utf-8")
            self.assertEqual(
                ckpt_mod._read_regular_text_bounded(small_yaml, max_bytes=5), "a: 1\n"
            )
            with self.assertRaisesRegex(ValueError, "exceeded maximum allowed size"):
                ckpt_mod._read_regular_text_bounded(small_yaml, max_bytes=4)

    @unittest.skipIf(
        importlib.util.find_spec("omegaconf") is None,
        "Requires optional omegaconf dependency",
    )
    def test_run_train_rejects_resolvers_before_reading_any_cfg_value(self) -> None:
        import importlib.machinery

        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        def _mk(name: str, is_pkg: bool = False) -> types.ModuleType:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(
                name, loader=None, is_package=is_pkg
            )
            if is_pkg:
                setattr(mod, "__path__", [])
            return mod

        stub_mods: dict[str, Any] = {}
        for pkg in ("datasets", "transformers", "einops", "wandb", "tqdm"):
            if importlib.util.find_spec(pkg) is None:
                stub_mods[pkg] = _mk(pkg, is_pkg=pkg == "transformers")
        if "datasets" in stub_mods:
            setattr(stub_mods["datasets"], "load_dataset", lambda *a, **k: None)
            setattr(stub_mods["datasets"], "DatasetDict", dict)
        if "transformers" in stub_mods:
            setattr(
                stub_mods["transformers"],
                "GPT2TokenizerFast",
                types.SimpleNamespace(from_pretrained=lambda *a, **k: None),
            )
            tok_utils = _mk("transformers.tokenization_utils")
            setattr(tok_utils, "PreTrainedTokenizer", object)
            stub_mods["transformers.tokenization_utils"] = tok_utils
        if "einops" in stub_mods:
            setattr(stub_mods["einops"], "rearrange", lambda x, *a, **k: x)
            setattr(stub_mods["einops"], "repeat", lambda x, *a, **k: x)
        if "tqdm" in stub_mods:
            setattr(stub_mods["tqdm"], "tqdm", lambda it=None, *a, **k: it)

        saved_mods = {name: sys.modules.get(name) for name in stub_mods}
        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        try:
            with (
                patch.dict(os.environ, {"AUDIT_TRAIN_SECRET": "TRAIN_SECRET_31"}),
                _scoped_sys_path(
                    _TEXT_DIR, ("data", "logic", "model", "scripts", "utils", "train")
                ),
                tempfile.TemporaryDirectory() as tmpdir,
                torch.random.fork_rng(devices=cuda_devs),
            ):
                # Not patch.dict(sys.modules, ...): its exit also drops C extensions
                # first imported by train (numpy.fft via torchdiffeq and scipy), and
                # those cannot be imported twice in one process.
                sys.modules.update(stub_mods)
                tr_mod = importlib.import_module("train")
                # Each field is read (and its bad value echoed) before TrainLogger.
                for field in (
                    "eval.perplexity",
                    "logging.log_freq",
                    "optim.beta1",
                    "work_dir",
                ):
                    with self.subTest(field=field):
                        cfg: Any = OmegaConf.load(
                            pathlib.Path(_TEXT_DIR) / "configs" / "config.yaml"
                        )
                        OmegaConf.set_struct(cfg, False)
                        cfg.pop("defaults", None)
                        cfg.pop("hydra", None)
                        run_dir = pathlib.Path(tmpdir) / field.replace(".", "_")
                        cfg.work_dir = str(run_dir)
                        cfg.compute.ngpus = 1
                        cfg.logging.enable_wandb = True
                        secret_ref = "${oc.env:AUDIT_TRAIN_SECRET}"
                        OmegaConf.update(
                            cfg,
                            field,
                            (
                                f"{run_dir}/{secret_ref}"
                                if field == "work_dir"
                                else secret_ref
                            ),
                            force_add=True,
                        )
                        try:
                            tr_mod.run_train(rank=0, cfg=cfg)
                        except Exception as exc:
                            self.assertIn(
                                "Disallowed OmegaConf resolver interpolation", str(exc)
                            )
                            self.assertNotIn("TRAIN_SECRET_31", str(exc))
                        else:
                            self.fail("run_train accepted a resolver with W&B enabled")
                        self.assertEqual(
                            [
                                str(p)
                                for p in pathlib.Path(tmpdir).rglob("*")
                                if "TRAIN_SECRET_31" in p.name
                            ],
                            [],
                        )
        finally:
            for name, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig
            for h in list(root_logger.handlers):
                if h not in orig_handlers:
                    root_logger.removeHandler(h)
                    h.close()
            root_logger.setLevel(orig_level)


if __name__ == "__main__":
    unittest.main()
