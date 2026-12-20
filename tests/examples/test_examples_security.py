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
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_TEXT_LOGGING_PATH = _REPO_ROOT / "examples" / "text" / "utils" / "logging.py"


@contextmanager
def _scoped_image_path():
    added = _IMAGE_DIR not in sys.path
    if added:
        sys.path.insert(0, _IMAGE_DIR)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in ("training", "models", "submitit_train")
        or k.startswith(("training.", "models."))
    }
    try:
        for k in list(saved):
            sys.modules.pop(k, None)
        yield
    finally:
        for k in [
            k
            for k in list(sys.modules)
            if k in ("training", "models", "submitit_train")
            or k.startswith(("training.", "models."))
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if added and _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)


class TestExamplesSecurity(unittest.TestCase):
    def test_load_checkpoint_rejects_insecure_url_schemes_and_allows_https(
        self,
    ) -> None:
        with _scoped_image_path():
            ls_mod = importlib.import_module("training.load_and_save")

            with patch.object(
                torch.hub, "load_state_dict_from_url", return_value={"model": {}}
            ) as mock_bad_load:
                for bad_url in (
                    "http://example.com/checkpoint.pth",
                    "HTTP://example.com/checkpoint.pth",
                    "ftp://example.com/checkpoint.pth",
                    "file:///etc/passwd",
                    "https:///missing-host.pth",
                    "https://:443/missing-host.pth",
                    "https://user@/missing-host.pth",
                ):
                    with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                        ls_mod._load_checkpoint(bad_url)
                mock_bad_load.assert_not_called()

            with patch.object(
                torch.hub, "load_state_dict_from_url", return_value={"model": {}}
            ) as mock_load:
                res = ls_mod._load_checkpoint("https://example.com/ckpt-12345678.pth")
            self.assertEqual(res, {"model": {}})
            mock_load.assert_called_once_with(
                "https://example.com/ckpt-12345678.pth",
                map_location="cpu",
                check_hash=True,
                weights_only=True,
            )

    def test_submitit_get_shared_folder_blocks_user_path_traversal(self) -> None:
        submitit_stub = types.ModuleType("submitit")
        helpers_stub = types.ModuleType("submitit.helpers")
        train_stub = types.ModuleType("train")
        prev = {
            k: sys.modules.get(k) for k in ("submitit", "submitit.helpers", "train")
        }
        sys.modules["submitit"] = submitit_stub
        sys.modules["submitit.helpers"] = helpers_stub
        sys.modules["train"] = train_stub
        try:
            with _scoped_image_path(), tempfile.TemporaryDirectory() as tmpdir:
                sub_mod = importlib.import_module("submitit_train")

                for bad_user in (
                    "..",
                    ".",
                    "../escape",
                    "a/b",
                    r"a\b",
                    "/tmp/escape",
                ):
                    with (
                        self.subTest(bad_user=bad_user),
                        patch.dict(os.environ, {"USER": bad_user}),
                        self.assertRaises(ValueError),
                    ):
                        sub_mod.get_shared_folder(tmpdir)

                with (
                    patch.object(sub_mod.os, "getenv", return_value="user\x00evil"),
                    self.assertRaises(ValueError),
                ):
                    sub_mod.get_shared_folder(tmpdir)

                # Symlink escape outside shared_dir or pointing back to base must fail.
                outside = pathlib.Path(tmpdir).parent / "outside_submitit_target"
                sym_user = pathlib.Path(tmpdir) / "symuser"
                sym_user.symlink_to(outside)
                with (
                    patch.dict(os.environ, {"USER": "symuser"}),
                    self.assertRaises(ValueError),
                ):
                    sub_mod.get_shared_folder(tmpdir)
                sym_user.unlink()

                base_loop_user = pathlib.Path(tmpdir) / "loopuser"
                base_loop_user.mkdir()
                (base_loop_user / "experiments").symlink_to(pathlib.Path(tmpdir))
                with (
                    patch.dict(os.environ, {"USER": "loopuser"}),
                    self.assertRaises(ValueError),
                ):
                    sub_mod.get_shared_folder(tmpdir)

                with patch.dict(os.environ, {"USER": "alice"}):
                    out = sub_mod.get_shared_folder(tmpdir)
                self.assertEqual(
                    out, (pathlib.Path(tmpdir).resolve() / "alice" / "experiments")
                )
                self.assertTrue(out.is_dir())
        finally:
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

    def test_text_train_logger_blocks_log_path_traversal_and_disables_wandb_resolve(
        self,
    ) -> None:
        recorded_resolve = []
        recorded_wandb_init = []

        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = SimpleNamespace(generate_id=lambda: "run123")  # type: ignore[attr-defined]
        wandb_stub.init = lambda **kwargs: recorded_wandb_init.append(kwargs)  # type: ignore[attr-defined]
        wandb_stub.finish = lambda: None  # type: ignore[attr-defined]

        oc_stub = types.ModuleType("omegaconf")

        class _OmegaConfStub:
            @staticmethod
            def to_container(cfg, resolve=False):
                recorded_resolve.append(resolve)
                return {"logging": {"log_file_name": cfg.logging.log_file_name}}

        oc_stub.OmegaConf = _OmegaConfStub  # type: ignore[attr-defined]

        prev = {k: sys.modules.get(k) for k in ("wandb", "omegaconf")}
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        sys.modules["wandb"] = wandb_stub
        sys.modules["omegaconf"] = oc_stub
        try:
            spec = importlib.util.spec_from_file_location(
                "_test_text_logging", _TEXT_LOGGING_PATH
            )
            assert spec is not None and spec.loader is not None
            log_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(log_mod)

            with tempfile.TemporaryDirectory() as tmpdir:
                log_dir = pathlib.Path(tmpdir) / "run"
                log_dir.mkdir()

                outside_abs = str(pathlib.Path(tmpdir) / "outside.log")
                for bad_name in (
                    "",
                    "..",
                    ".",
                    "../outside.log",
                    outside_abs,
                    "bad\x00.log",
                ):
                    cfg = SimpleNamespace(
                        logging=SimpleNamespace(
                            log_file_name=bad_name,
                            enable_wandb=False,
                            project="p",
                            group=None,
                            entity="e",
                        )
                    )
                    with self.subTest(bad_name=bad_name), self.assertRaises(ValueError):
                        log_mod.TrainLogger(log_dir=log_dir, rank=0, cfg=cfg)

                # Symlink inside log_dir pointing outside log_dir must fail loud.
                sym_log = log_dir / "escape.log"
                sym_log.symlink_to(pathlib.Path(tmpdir) / "outside.log")
                sym_cfg = SimpleNamespace(
                    logging=SimpleNamespace(
                        log_file_name="escape.log",
                        enable_wandb=False,
                        project="p",
                        group=None,
                        entity="e",
                    )
                )
                with self.assertRaises(ValueError):
                    log_mod.TrainLogger(log_dir=log_dir, rank=0, cfg=sym_cfg)

                good_cfg = SimpleNamespace(
                    logging=SimpleNamespace(
                        log_file_name="stdout.log",
                        enable_wandb=True,
                        project="p",
                        group=None,
                        entity="e",
                    )
                )
                tl = log_mod.TrainLogger(log_dir=log_dir, rank=0, cfg=good_cfg)
                tl.finish()
                self.assertEqual(recorded_resolve, [False])
                self.assertEqual(len(recorded_wandb_init), 1)
                self.assertTrue((log_dir / "stdout.log").is_file())
        finally:
            for handler in list(root_logger.handlers):
                if handler not in prev_handlers:
                    handler.close()
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


if __name__ == "__main__":
    unittest.main()
