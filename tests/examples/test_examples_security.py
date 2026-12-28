# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import email.message
import hashlib
import importlib
import importlib.util
import io
import logging
import os
import pathlib
import sys
import tempfile
import types
import unittest
import urllib.request
import urllib.response
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None


@contextmanager
def _scoped_sys_path(directory: str, top_names):
    added = directory not in sys.path
    if added:
        sys.path.insert(0, directory)
    prefixes = tuple(f"{name}." for name in top_names)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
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
        if added and directory in sys.path:
            sys.path.remove(directory)


class TestExamplesSecurity(unittest.TestCase):
    def test_load_checkpoint_url_validation_and_local_path_compatibility(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models", "submitit_train")):
            ls_mod = importlib.import_module("training.load_and_save")

            cd_mod = importlib.import_module("training.checkpoint_download")
            with patch.object(
                cd_mod,
                "download_https_checkpoint",
                side_effect=AssertionError("rejected URL reached the downloader"),
            ) as mock_bad_load:
                for bad_url in (
                    "http://example.com/checkpoint.pth",
                    "HTTP://example.com/checkpoint.pth",
                    "ftp://example.com/checkpoint.pth",
                    "file:///etc/passwd",
                    "file:/etc/passwd",
                    "https:///missing-host.pth",
                    "https://./ckpt.pth",
                    "https://:443/missing-host.pth",
                    "https://user@/missing-host.pth",
                    "https://huggingface.co@evil.example.com/ckpt.pth",
                    "https://example.org/run1/ckpt.pth?X-Amz-Signature=SECRET123",
                    "https://example.org/run1/ckpt.pth#fragment",
                    "https://example.com:notaport/ckpt.pth",
                    "https://example.com:99999/ckpt.pth",
                    "https://127.0.0.1/ckpt.pth",
                    "https://127.1/ckpt.pth",
                    "https://2130706433/ckpt.pth",
                    "https://0x7f000001/ckpt.pth",
                    "https://0177.0.0.1/ckpt.pth",
                    "https://0/ckpt.pth",
                    "https://0.0.0.1/ckpt.pth",
                    "https://1/ckpt.pth",
                    "https://100.100.100.200/latest/meta-data/",
                    "https://169.254.169.254/latest/meta-data/",
                    "https://0xa9fea9fe/latest/meta-data/",
                    "https://[::127.0.0.1]/ckpt.pth",
                    "https://[::169.254.169.254]/latest/meta-data/",
                    "https://[::ffff:169.254.169.254]/latest/meta-data/",
                    "https://[::ffff:127.0.0.1]/ckpt.pth",
                    "https://[::ffff:0:127.0.0.1]/ckpt.pth",
                    "https://[64:ff9b::169.254.169.254]/latest/meta-data/",
                    "https://[64:ff9b:1::127.0.0.1]/ckpt.pth",
                    "https://[fd00:ec2::254]/latest/meta-data/",
                    "https://[2002:7f00:0001::]/ckpt.pth",
                    "https://[fe80::1%25eth0]/ckpt.pth",
                    "https://127.0.0.\xb9/ckpt.pth",
                    "https://\xb969.\xb254.\xb969.\xb254/latest/meta-data/",
                    "https://169.254.169.254\xad/latest/meta-data/",
                    "https://loc\xadalhost/ckpt.pth",
                    "https://0x7f00000\xb9/ckpt.pth",
                    "https://127\u30020\u30020\u30021/ckpt.pth",
                    "https://metadata.google.internal/computeMetadata/v1/",
                    "https://example.com/\x80ckpt.pth",
                    "https://example.com/\x9fckpt.pth",
                    "https://localhost/ckpt.pth",
                    "https://localhost./ckpt.pth",
                    "https://sub.localhost./ckpt.pth",
                    "https://example.com/ckpt.pth\nX-Injected: 1",
                ):
                    with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                        ls_mod._load_checkpoint(bad_url)
                mock_bad_load.assert_not_called()

            with tempfile.TemporaryDirectory() as dl_tmpdir:
                dl_buf = io.BytesIO()
                torch.save({"model": {}}, dl_buf)
                dl_bytes = dl_buf.getvalue()
                dl_prefix = hashlib.sha256(dl_bytes).hexdigest()[:8]
                dl_name = f"ckpt-{dl_prefix}.pth"
                dl_ckpt = pathlib.Path(dl_tmpdir) / dl_name
                dl_ckpt.write_bytes(dl_bytes)
                dl_url = f"https://example.com/{dl_name}"
                with patch.object(
                    cd_mod, "download_https_checkpoint", return_value=dl_ckpt
                ) as mock_dl:
                    res = ls_mod._load_checkpoint(dl_url)
                self.assertEqual(res, {"model": {}})
                mock_dl.assert_called_once_with(
                    dl_url,
                    url_validator=ls_mod._validate_download_hop,
                    ip_checker=ls_mod._is_disallowed_ip,
                )

            # End-to-end HTTPS -> HTTP downgrade redirect through the real urllib handler
            # chain must raise ValueError before HTTPHandler.http_open is ever invoked,
            # while HTTPS -> HTTPS redirects to server-issued signed CDN URLs (e.g.
            # Hugging Face resolve/main or GitHub release assets) must succeed.
            buf = io.BytesIO()
            torch.save({"model": {}, "epoch": 3}, buf)
            payload = buf.getvalue()

            def _make_resp(
                url: str, code: int, msg: str, body: bytes = b"", location=None
            ):
                hdrs = email.message.Message()
                if location is not None:
                    hdrs["Location"] = location
                resp = urllib.response.addinfourl(io.BytesIO(body), hdrs, url, code)
                setattr(resp, "msg", msg)
                return resp

            with (
                tempfile.TemporaryDirectory() as torch_home,
                patch.dict(os.environ, {"TORCH_HOME": torch_home}),
                patch.object(
                    urllib.request.HTTPSHandler,
                    "https_open",
                    lambda _self, req: _make_resp(
                        req.full_url,
                        302,
                        "Found",
                        location="http://example.org/downgraded.pth",
                    ),
                ),
                patch.object(
                    urllib.request.HTTPHandler,
                    "http_open",
                    lambda _self, req: _make_resp(
                        req.full_url, 200, "OK", body=payload
                    ),
                ),
            ):
                with self.assertRaises(ValueError):
                    ls_mod._load_checkpoint("https://example.org/run/checkpoint.pth")

            signed_cdn = (
                "https://cdn.example.org/obj/123?Expires=1&Signature=SIG&Key-Pair-Id=K"
            )

            def _signed_https_open(_self, req):
                if req.full_url.startswith("https://hub.example.org/"):
                    return _make_resp(req.full_url, 302, "Found", location=signed_cdn)
                return _make_resp(req.full_url, 200, "OK", body=payload)

            with (
                tempfile.TemporaryDirectory() as torch_home,
                patch.dict(os.environ, {"TORCH_HOME": torch_home}),
                patch.object(
                    urllib.request.HTTPSHandler, "https_open", _signed_https_open
                ),
            ):
                try:
                    ckpt = ls_mod._load_checkpoint(
                        "https://hub.example.org/org/model/resolve/main/checkpoint.pth"
                    )
                except ValueError as exc:
                    self.fail(f"redirect to a signed URL was rejected: {exc}")
                self.assertEqual(ckpt["epoch"], 3)
                # Direct user-supplied URLs with query parameters remain rejected.
                with self.assertRaises(ValueError):
                    ls_mod._load_checkpoint(signed_cdn)

            # Local pathlib.Path and colon-containing relative paths must load cleanly.
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = pathlib.Path(tmpdir) / "ckpt.pth"
                torch.save({"epoch": 1}, ckpt_path)
                self.assertEqual(ls_mod._load_checkpoint(ckpt_path), {"epoch": 1})

                colon_dir = pathlib.Path(tmpdir) / "http:run1"
                colon_dir.mkdir()
                colon_ckpt = colon_dir / "ckpt.pth"
                torch.save({"epoch": 2}, colon_ckpt)
                old_cwd = os.getcwd()
                try:
                    os.chdir(tmpdir)
                    self.assertEqual(
                        ls_mod._load_checkpoint("http:run1/ckpt.pth"), {"epoch": 2}
                    )
                finally:
                    os.chdir(old_cwd)

    def test_submitit_get_shared_folder_blocks_traversal_and_allows_cluster_layouts(
        self,
    ) -> None:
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
            with (
                _scoped_sys_path(_IMAGE_DIR, ("training", "models", "submitit_train")),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                # Keep shared_dir inside tmpdir so even a regressed guard never writes outside.
                shared_dir = pathlib.Path(tmpdir) / "shared"
                shared_dir.mkdir()
                abs_escape = str(pathlib.Path(tmpdir) / "abs_escape")
                sub_mod = importlib.import_module("submitit_train")

                for bad_user in (
                    "..",
                    ".",
                    "../escape",
                    "a/b",
                    abs_escape,
                ):
                    with (
                        self.subTest(bad_user=bad_user),
                        patch.dict(os.environ, {"USER": bad_user}),
                        self.assertRaises(ValueError),
                    ):
                        sub_mod.get_shared_folder(str(shared_dir))

                with (
                    patch.object(sub_mod.os, "getenv", return_value="user\x00evil"),
                    self.assertRaises(ValueError),
                ):
                    sub_mod.get_shared_folder(str(shared_dir))

                # Legitimate cluster layout: per-user symlink pointing to scratch disk works.
                scratch_alice = pathlib.Path(tmpdir) / "scratch" / "alice"
                scratch_alice.mkdir(parents=True)
                (shared_dir / "alice").symlink_to(scratch_alice)
                with patch.dict(os.environ, {"USER": "alice"}):
                    out = sub_mod.get_shared_folder(str(shared_dir))
                self.assertEqual(out, shared_dir.resolve() / "alice" / "experiments")
                self.assertTrue((scratch_alice / "experiments").is_dir())

                # On POSIX (os.altsep is None), winbind domain usernames like CORP\alice work.
                if os.altsep is None:
                    with patch.dict(os.environ, {"USER": r"CORP\bob"}):
                        out_dom = sub_mod.get_shared_folder(str(shared_dir))
                    self.assertEqual(
                        out_dom, shared_dir.resolve() / r"CORP\bob" / "experiments"
                    )
                    self.assertTrue(out_dom.is_dir())
        finally:
            for k, old in prev.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old

    def test_text_train_logger_blocks_path_traversal_and_unsafe_resolvers(self) -> None:
        recorded_wandb_init = []

        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = SimpleNamespace(generate_id=lambda: "run123")  # type: ignore[attr-defined]
        wandb_stub.init = lambda **kwargs: recorded_wandb_init.append(kwargs)  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: None  # type: ignore[attr-defined]

        prev_wandb = sys.modules.get("wandb")
        prev_oc = sys.modules.get("omegaconf")
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        sys.modules["wandb"] = wandb_stub
        if not _HAS_OMEGACONF:
            oc_stub = types.ModuleType("omegaconf")

            class _OmegaConfStub:
                @staticmethod
                def is_config(obj):
                    return False

                @staticmethod
                def to_container(cfg, resolve=False, enum_to_str=False):
                    return {}

            oc_stub.OmegaConf = _OmegaConfStub  # type: ignore[attr-defined]
            sys.modules["omegaconf"] = oc_stub

        try:
            with (
                _scoped_sys_path(_TEXT_DIR, ("utils",)),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                log_mod = importlib.import_module("utils.logging")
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

                # Unsafe resolver strings (including inside lists) are rejected before W&B.
                for bad_resolver_cfg in (
                    SimpleNamespace(
                        logging=SimpleNamespace(
                            log_file_name="stdout.log",
                            enable_wandb=True,
                            project="p",
                            group="${oc.env:SECRET_TOKEN}",
                            entity="e",
                        )
                    ),
                    SimpleNamespace(
                        logging=SimpleNamespace(
                            log_file_name="stdout.log",
                            enable_wandb=True,
                            project="p",
                            group="g",
                            entity="e",
                            tags=["safe", "${oc.env:SECRET_TOKEN}"],
                        )
                    ),
                ):
                    with self.assertRaises(ValueError):
                        log_mod.TrainLogger(
                            log_dir=log_dir, rank=0, cfg=bad_resolver_cfg
                        )
                self.assertEqual(recorded_wandb_init, [])

                # When W&B is disabled, legitimate resolvers in other fields are allowed.
                wb_off_dir = pathlib.Path(tmpdir) / "wb_off_run"
                wb_off_dir.mkdir()
                wb_off_cfg = SimpleNamespace(
                    data=SimpleNamespace(cache_dir="${oc.env:HOME}/hf_cache"),
                    logging=SimpleNamespace(
                        log_file_name="stdout.log",
                        enable_wandb=False,
                        project="p",
                        group="run-${now:%Y%m%d}",
                        entity="e",
                    ),
                )
                tl_off = log_mod.TrainLogger(log_dir=wb_off_dir, rank=0, cfg=wb_off_cfg)
                tl_off.finish()

                # Plain str log_dir + non-DictConfig cfg + legitimate symlink log file all work.
                sym_log_dir = pathlib.Path(tmpdir) / "sym_run"
                sym_log_dir.mkdir()
                ext_log = pathlib.Path(tmpdir) / "external_stdout.log"
                (sym_log_dir / "stdout.log").symlink_to(ext_log)
                good_cfg = SimpleNamespace(
                    logging=SimpleNamespace(
                        log_file_name="stdout.log",
                        enable_wandb=True,
                        project="p",
                        group="g",
                        entity="e",
                    )
                )
                tl = log_mod.TrainLogger(log_dir=str(sym_log_dir), rank=0, cfg=good_cfg)
                tl.finish()
                self.assertEqual(len(recorded_wandb_init), 1)
                self.assertTrue(ext_log.is_file())
        finally:
            for handler in list(root_logger.handlers):
                if handler not in prev_handlers:
                    handler.close()
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)
            if prev_wandb is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = prev_wandb
            if not _HAS_OMEGACONF:
                if prev_oc is None:
                    sys.modules.pop("omegaconf", None)
                else:
                    sys.modules["omegaconf"] = prev_oc

    @unittest.skipUnless(_HAS_OMEGACONF, "Requires optional omegaconf")
    def test_real_omegaconf_resolves_safe_refs_and_blocks_resolvers_before_execution(
        self,
    ) -> None:
        oc_mod = importlib.import_module("omegaconf")
        OmegaConf = oc_mod.OmegaConf

        recorded = {}
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = SimpleNamespace(generate_id=lambda: "run456")  # type: ignore[attr-defined]
        wandb_stub.init = lambda **kwargs: recorded.update(kwargs)  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: None  # type: ignore[attr-defined]

        prev_wandb = sys.modules.get("wandb")
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        resolver_calls = []
        resolver_name = "fm-sec-test-counter"

        def _counting_resolver(arg: str) -> str:
            resolver_calls.append(arg)
            return f"leaked-{arg}"

        try:
            sys.modules["wandb"] = wandb_stub
            OmegaConf.register_new_resolver(
                resolver_name, _counting_resolver, replace=True
            )
            with (
                _scoped_sys_path(_TEXT_DIR, ("utils",)),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                log_mod = importlib.import_module("utils.logging")
                cfg_val_mod = importlib.import_module("utils.config_validation")

                # 1. Shipped config.yaml resolves normal key references (${logging.log_freq} -> 100).
                cfg = OmegaConf.load(
                    _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
                )
                del cfg["hydra"], cfg["defaults"]
                cfg.logging.enable_wandb = True
                log_dir = pathlib.Path(tmpdir) / "ok_run"
                log_dir.mkdir()
                tl = log_mod.TrainLogger(log_dir=log_dir, rank=0, cfg=cfg)
                tl.finish()
                self.assertEqual(recorded["config"]["optim"]["log_lr_every"], 100)
                self.assertEqual(recorded["config"]["logging"]["log_lr_every"], 100)

                # 2. When W&B is disabled, configs with ${oc.env:...} or ${now:...}
                #    construct TrainLogger cleanly (no values leave the machine).
                for field, value in (
                    ("data.cache_dir", "${oc.env:HOME}/hf_cache"),
                    ("logging.group", "run-${now:%Y%m%d}"),
                ):
                    wb_off_cfg = OmegaConf.load(
                        _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
                    )
                    del wb_off_cfg["hydra"], wb_off_cfg["defaults"]
                    wb_off_cfg.logging.enable_wandb = False
                    OmegaConf.update(wb_off_cfg, field, value)
                    with self.subTest(wb_off_field=field):
                        tl_off = log_mod.TrainLogger(
                            log_dir=log_dir, rank=0, cfg=wb_off_cfg
                        )
                        tl_off.finish()

                # 3. With W&B enabled, custom (including hyphenated), dynamic
                #    (${${r}:...}), list-valued, or ${oc.env:...} resolvers must fail
                #    BEFORE any resolver executes or wandb.init runs.
                for payload, extra_key, target_field in (
                    (f"${{{resolver_name}:probe}}", None, "group"),
                    ("${oc.env:FM_TEST_SECRET_TOKEN}", None, "group"),
                    ("${${r}:FM_TEST_SECRET_TOKEN}", "oc.env", "group"),
                    (["safe", "${oc.env:FM_TEST_SECRET_TOKEN}"], None, "tags"),
                ):
                    recorded.clear()
                    resolver_calls.clear()
                    bad_cfg = OmegaConf.load(
                        _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
                    )
                    del bad_cfg["hydra"], bad_cfg["defaults"]
                    if extra_key is not None:
                        bad_cfg["r"] = extra_key
                    bad_cfg.logging.enable_wandb = True
                    bad_cfg.logging[target_field] = payload
                    with (
                        self.subTest(payload=payload, target_field=target_field),
                        patch.dict(os.environ, {"FM_TEST_SECRET_TOKEN": "s3cr3t"}),
                        self.assertRaises(ValueError),
                    ):
                        log_mod.TrainLogger(log_dir=log_dir, rank=0, cfg=bad_cfg)
                    self.assertEqual(resolver_calls, [])
                    self.assertEqual(recorded, {})

                # 4. Direct config_validation rejects oc.env in saved checkpoint YAML,
                #    while allowing hydra's shipped ${now:...} timestamp pattern.
                full_cfg = OmegaConf.load(
                    _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
                )
                cfg_val_mod.validate_no_unsafe_resolvers(
                    full_cfg, omegaconf_module=OmegaConf
                )
                full_cfg.optim.lr = "${oc.env:FM_TEST_SECRET_TOKEN}"
                with self.assertRaises(ValueError):
                    cfg_val_mod.validate_no_unsafe_resolvers(
                        full_cfg, omegaconf_module=OmegaConf
                    )
        finally:
            if OmegaConf.has_resolver(resolver_name):
                OmegaConf.clear_resolver(resolver_name)
            for handler in list(root_logger.handlers):
                if handler not in prev_handlers:
                    handler.close()
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)
            if prev_wandb is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = prev_wandb


if __name__ == "__main__":
    unittest.main()
