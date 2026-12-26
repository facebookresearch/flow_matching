# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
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
import time
import types
import unittest
import urllib.request
import urllib.response
from contextlib import redirect_stderr
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from .test_examples_security import _scoped_sys_path
else:
    from test_examples_security import (  # type: ignore[import-not-found,no-redef]
        _scoped_sys_path,
    )

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")


def _ddp_digest_mismatch_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cache_dir: str,
    result_queue: Any,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=5),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([float(rank + 1)])}}, buf)
            payload = buf.getvalue()
            url = "https://example.org/multinode/checkpoint.pth"

            class _MemResp(io.BytesIO):
                def geturl(self) -> str:
                    return url

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self.close()

            class _RankOpener:
                def open(self, request, timeout=None):
                    return _MemResp(payload)

            orig_dl = cd_mod.download_https_checkpoint
            orig_isfile = os.path.isfile
            rank_cache = os.path.join(cache_dir, f"rank{rank}")

            def _wrapped_dl(
                u: str,
                *,
                url_validator,
                ip_checker=None,
                model_dir=None,
                opener=None,
            ):
                return orig_dl(
                    u,
                    url_validator=url_validator,
                    ip_checker=ip_checker,
                    model_dir=rank_cache,
                    opener=_RankOpener(),
                )

            def _fake_isfile(path: Any) -> bool:
                if rank == 1 and "rank0" in str(path):
                    return False
                return orig_isfile(path)

            with (
                patch.object(
                    cd_mod, "download_https_checkpoint", side_effect=_wrapped_dl
                ),
                patch.object(os.path, "isfile", side_effect=_fake_isfile),
            ):
                try:
                    ls_mod._load_checkpoint(url)
                    err = "unexpected_success"
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"

            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe)
            result_queue.put((rank, err, int(probe.item())))
    finally:
        dist.destroy_process_group()


def _ddp_same_path_diff_inode_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cache_dir: str,
    result_queue: Any,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=5),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            # Simulate two nodes with the exact same pathname string ("local-model.pth")
            # pointing to two different local files (distinct inodes & contents).
            rank_dir = pathlib.Path(cache_dir) / f"node{rank}"
            rank_dir.mkdir(parents=True, exist_ok=True)
            local_file = rank_dir / "local-model.pth"
            torch.save({"model": {"w": torch.tensor([float(rank + 11)])}}, local_file)
            old_cwd = os.getcwd()
            os.chdir(rank_dir)
            try:
                with (
                    patch.object(
                        cd_mod,
                        "download_https_checkpoint",
                        return_value=pathlib.Path("local-model.pth"),
                    ),
                    patch.object(
                        pathlib.Path,
                        "resolve",
                        lambda self, strict=False: self,
                    ),
                    patch.object(
                        ls_mod.socket,
                        "gethostname",
                        return_value=f"node-{rank}",
                    ),
                ):
                    try:
                        ls_mod._load_checkpoint(
                            "https://example.org/multinode/local-model.pth"
                        )
                        err = "unexpected_success"
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
            finally:
                os.chdir(old_cwd)

            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe)
            result_queue.put((rank, err, int(probe.item())))
    finally:
        dist.destroy_process_group()


def _ddp_toctou_replace_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cache_dir: str,
    mode: str,
    result_queue: Any,
) -> None:
    """Test concurrent path replacement during DDP checkpoint load (TOCTOU guard)."""
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=5),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            shared_ckpt = pathlib.Path(cache_dir) / "shared_checkpoint.pth"
            swapped_ckpt = pathlib.Path(cache_dir) / "swapped_epoch9.pth"
            if rank == 0:
                shared_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": {}, "epoch": 2}, shared_ckpt)
                torch.save({"model": {}, "epoch": 9}, swapped_ckpt)
            dist.barrier()

            orig_torch_load = torch.load
            replaced = False

            def _swap_before_load(f: Any, *args: Any, **kwargs: Any):
                nonlocal replaced
                # Synchronize both ranks once inside torch.load (after both have opened fp)
                # so rank 1 deterministically replaces the pathname without racing rank 0's open():
                # - If _load_checkpoint passed a pathname (TOCTOU bug), torch.load
                #   opens the replaced file and silently returns epoch=9!
                # - If _load_checkpoint holds an already-verified open FD, torch.load
                #   reads the original verified inode and returns epoch=2!
                if mode == "after_open" and not replaced:
                    replaced = True
                    dist.barrier()
                    if rank == 1:
                        os.replace(swapped_ckpt, shared_ckpt)
                    dist.barrier()
                return orig_torch_load(f, *args, **kwargs)

            orig_isfile = os.path.isfile

            def _swap_before_open(path: Any) -> bool:
                nonlocal replaced
                ok = orig_isfile(path)
                if (
                    rank == 1
                    and mode == "before_open"
                    and not replaced
                    and str(path) == str(shared_ckpt.resolve())
                ):
                    replaced = True
                    os.replace(swapped_ckpt, shared_ckpt)
                return ok

            with (
                patch.object(
                    cd_mod,
                    "download_https_checkpoint",
                    return_value=shared_ckpt,
                ),
                patch.object(torch, "load", side_effect=_swap_before_load),
                patch.object(os.path, "isfile", side_effect=_swap_before_open),
            ):
                try:
                    loaded = ls_mod._load_checkpoint(
                        "https://example.org/toctou/shared_checkpoint.pth"
                    )
                    outcome: Any = ("ok", int(loaded["epoch"]))
                except Exception as exc:
                    outcome = ("err", f"{type(exc).__name__}: {exc}")

            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe)
            result_queue.put((rank, outcome, int(probe.item())))
    finally:
        dist.destroy_process_group()


def _ddp_stale_local_cache_refresh_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cache_dir: str,
    result_queue: Any,
) -> None:
    """Two-node DDP where node 1 holds a stale v1 cache at rank 0's pathname refreshes to v2."""
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=5),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            buf_v2 = io.BytesIO()
            torch.save({"model": {}, "epoch": 20}, buf_v2)
            v2_bytes = buf_v2.getvalue()

            rank_dir = pathlib.Path(cache_dir) / f"node{rank}"
            rank_dir.mkdir(parents=True, exist_ok=True)
            local_file = rank_dir / "checkpoint.pth"
            if rank == 1:
                # Stale v1 file already exists at the exact same pathname on node 1.
                torch.save({"model": {}, "epoch": 1}, local_file)

            dl_calls = 0

            def _fake_dl(*args: Any, **kwargs: Any) -> pathlib.Path:
                nonlocal dl_calls
                dl_calls += 1
                local_file.write_bytes(v2_bytes)
                return pathlib.Path("checkpoint.pth")

            old_cwd = os.getcwd()
            os.chdir(rank_dir)
            try:
                with (
                    patch.object(
                        cd_mod,
                        "download_https_checkpoint",
                        side_effect=_fake_dl,
                    ),
                    patch.object(
                        pathlib.Path,
                        "resolve",
                        lambda self, strict=False: self,
                    ),
                    patch.object(
                        ls_mod.socket,
                        "gethostname",
                        return_value=f"node-{rank}",
                    ),
                ):
                    loaded = ls_mod._load_checkpoint(
                        "https://example.org/multinode/checkpoint.pth"
                    )
                    epoch_loaded = int(loaded["epoch"])
            finally:
                os.chdir(old_cwd)

            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe)
            result_queue.put((rank, epoch_loaded, dl_calls, int(probe.item())))
    finally:
        dist.destroy_process_group()


class TestCheckpointHardening(unittest.TestCase):
    def test_redirect_location_percent_encodes_spaces_and_utf8_while_blocking_controls(
        self,
    ) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")

            buf = io.BytesIO()
            torch.save({"model": {}, "epoch": 4}, buf)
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

            for raw_loc in (
                "https://cdn.example.org/my file.pth",
                "https://cdn.example.org/caf\xe9.pth",
                "https://cdn.example.org/caf\u2603.pth",
            ):
                with self.subTest(raw_loc=raw_loc):

                    def _https_open(_self, req, _loc=raw_loc):
                        if req.full_url.startswith("https://hub.example.org/"):
                            return _make_resp(req.full_url, 302, "Found", location=_loc)
                        return _make_resp(req.full_url, 200, "OK", body=payload)

                    with (
                        tempfile.TemporaryDirectory() as home,
                        patch.dict(os.environ, {"TORCH_HOME": home}),
                        patch.object(
                            urllib.request.HTTPSHandler, "https_open", _https_open
                        ),
                    ):
                        loaded = ls_mod._load_checkpoint(
                            "https://hub.example.org/run/checkpoint.pth"
                        )
                        self.assertEqual(loaded["epoch"], 4)

            # Raw CR/LF/TAB control chars (even without spaces, which urljoin would
            # otherwise strip!), protocol-relative credentials, relative signed queries,
            # and non-authority scheme tokens (data:...?token=...) must fail loud with
            # redacted ValueError and closed response fp (never echoing secrets).
            for bad_loc in (
                "https://cdn.example.org/a\r\nX-Evil:1?token=TOK999",
                "https://cdn.example.org/a\nb.pth?token=TOK999",
                "https://cdn.example.org/a\rb.pth?token=TOK999",
                "https://cdn.example.org/a\tb.pth?token=TOK999",
                "//user:SECRETPW@cdn.example.org/ckpt.pth?X-Amz-Signature=TOK999\r",
                "//user:SECRETPW@cdn.example.org/ckpt.pth?X-Amz-Signature=TOK999",
                "/signed/ckpt.pth?X-Amz-Signature=TOK999\t",
                "https://user:SECRETPW@cdn.example.org\uff0f/ckpt.pth?X-Amz-Signature=TOK999",
                "//user:SECRETPW@cdn.example.org\uff20evil/ckpt.pth?X-Amz-Signature=TOK999",
                "https://user:SECRETPW\uff20cdn.example.org/ckpt.pth?X-Amz-Signature=TOK999",
                "//user:SECRETPW\ufe6bcdn.example.org/ckpt.pth",
                "https://cdn.example.org\uff1fX-Amz-Signature=TOK999/ckpt.pth",
                "https://cdn.example.org\uff03TOK999/ckpt.pth",
                "data:text/plain?token=TOK999",
            ):
                with self.subTest(bad_loc=bad_loc):
                    created_resps: list[Any] = []

                    def _bad_https_open(_self, req, _loc=bad_loc, _out=created_resps):
                        resp = _make_resp(req.full_url, 302, "Found", location=_loc)
                        _out.append(resp)
                        return resp

                    with (
                        tempfile.TemporaryDirectory() as home,
                        patch.dict(os.environ, {"TORCH_HOME": home}),
                        patch.object(
                            urllib.request.HTTPSHandler, "https_open", _bad_https_open
                        ),
                        self.assertRaises(ValueError) as ctx,
                    ):
                        ls_mod._load_checkpoint(
                            "https://hub.example.org/run/checkpoint.pth"
                        )
                    self.assertNotIn("TOK999", str(ctx.exception))
                    self.assertNotIn("SECRETPW", str(ctx.exception))
                    self.assertTrue(created_resps and created_resps[0].fp.closed)

            # Verify redact_checkpoint_url directly on protocol-relative, malformed
            # authority, embedded C0/CR/LF/TAB, relative query/fragment/params, and plain paths.
            cd_mod = importlib.import_module("training.checkpoint_download")
            self.assertEqual(
                cd_mod.redact_checkpoint_url(
                    "//user:SECRETPW@cdn.example.org:443/ckpt.pth?X-Amz-Signature=TOK999#f"
                ),
                "//cdn.example.org:443/ckpt.pth",
            )
            self.assertEqual(
                cd_mod.redact_checkpoint_url(
                    "//user:SECRETPW@[bad/a://b/ckpt.pth?X-Amz-Signature=TOK999"
                ),
                "//[bad/a://b/ckpt.pth",
            )
            for ctl_url in (
                "https:\r//user:SECRETPW@cdn.example.org/ckpt.pth?sig=TOK999",
                "/\r/user:SECRETPW@cdn.example.org/ckpt.pth?sig=TOK999",
                "\x00//user:SECRETPW@cdn.example.org/ckpt.pth?sig=TOK999",
                "https://user:SECRETPW@cdn.example.org/run;v=TOK999/ckpt.pth;token=TOK999",
                "https:/user:SECRETPW@cdn.example.org/ckpt.pth",
                "https:user:SECRETPW@cdn.example.org/ckpt.pth",
                "https:\\\\user:SECRETPW@cdn.example.org/ckpt.pth",
                "https:////user:SECRETPW@cdn.example.org/ckpt.pth",
                "http\x00s://user:SECRETPW@cdn.example.org/ckpt.pth",
                "s3:/\x0c/user:SECRETPW@cdn.example.org/ckpt.pth",
            ):
                redacted_ctl = str(cd_mod.redact_checkpoint_url(ctl_url))
                self.assertNotIn("SECRETPW", redacted_ctl)
                self.assertNotIn("TOK999", redacted_ctl)
            self.assertEqual(
                cd_mod.redact_checkpoint_url(
                    "https://example.org/run;v=1/weights.pt;v=2?sig=TOK999"
                ),
                "https://example.org/run/weights.pt",
            )
            for rel_url, expected in (
                ("/signed/ckpt.pth?X-Amz-Signature=TOK999#frag", "/signed/ckpt.pth"),
                ("/signed/ckpt.pth;sid=TOK999", "/signed/ckpt.pth"),
                ("/a;sid=TOK999/ckpt.pth?x=1", "/a/ckpt.pth"),
                ("file:/run;tok=TOK999/ckpt.pth?x=1", "file:/run/ckpt.pth"),
                (
                    " //user:SECRETPW@cdn.example.org/ckpt.pth",
                    "//cdn.example.org/ckpt.pth",
                ),
            ):
                with self.subTest(rel_url=rel_url):
                    self.assertEqual(
                        cd_mod.redact_checkpoint_url(rel_url, assume_url=True), expected
                    )
            for bad_direct_url in (
                "/signed/ckpt.pth?X-Amz-Signature=TOK999",
                "https://user:SECRETPW\uff20cdn.example.org/ckpt.pth",
                "https://user:SECRETPW@cdn.example.org\uff0f/ckpt.pth",
                "https:/user:SECRETPW@cdn.example.org/ckpt.pth",
            ):
                with (
                    self.subTest(bad_direct_url=bad_direct_url),
                    self.assertRaises(ValueError) as rel_vc,
                ):
                    ls_mod._validate_checkpoint_url(bad_direct_url)
                self.assertNotIn("TOK999", str(rel_vc.exception))
                self.assertNotIn("SECRETPW", str(rel_vc.exception))

            # Local filesystem paths containing `#`, `;`, or `?` (including leading `//`)
            # must be preserved intact by _serialized_args and save_model() -> torch.load()!
            with tempfile.TemporaryDirectory() as local_tmp:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(303)
                    tiny_model = torch.nn.Linear(2, 2)
                for idx, (dirname, double_slash) in enumerate(
                    (
                        ("train#2", False),
                        ("train;2", False),
                        ("train?2", False),
                        ("train#3", True),
                        ("a;b", True),
                    )
                ):
                    local_dir = pathlib.Path(local_tmp) / dirname
                    local_dir.mkdir()
                    real_resume = local_dir / "weights.pt"
                    real_resume.write_bytes(b"stub")
                    local_resume = (
                        "/" + str(real_resume) if double_slash else str(real_resume)
                    )
                    out_dir = pathlib.Path(local_tmp) / f"out_{idx}"
                    out_dir.mkdir()
                    save_args = argparse.Namespace(
                        output_dir=str(out_dir), resume=local_resume
                    )
                    self.assertEqual(
                        ls_mod._serialized_args(save_args)["resume"], local_resume
                    )
                    ls_mod.save_model(save_args, 7, tiny_model, tiny_model, None, None)
                    for ckpt_name in ("checkpoint.pth", "checkpoint-7.pth"):
                        reloaded = torch.load(
                            out_dir / ckpt_name, map_location="cpu", weights_only=True
                        )
                        self.assertEqual(reloaded["args"]["resume"], local_resume)

    def test_image_save_model_writes_atomically_preserving_prior_checkpoint_on_failure(
        self,
    ) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            ls_mod = importlib.import_module("training.load_and_save")
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(302)
                model = torch.nn.Linear(2, 2)

            args = argparse.Namespace(output_dir=tmpdir, resume="")
            ls_mod.save_model(args, 0, model, model, None, None)
            ckpt_path = pathlib.Path(tmpdir) / "checkpoint.pth"
            orig_bytes = ckpt_path.read_bytes()

            def _partial_crash(obj, f, *a, **kw):
                if isinstance(f, (str, os.PathLike)):
                    with open(f, "wb") as fp:
                        fp.write(b"CORRUPTED_PARTIAL")
                else:
                    f.write(b"CORRUPTED_PARTIAL")
                raise OSError("simulated disk full / preemption")

            with (
                patch.object(torch, "save", side_effect=_partial_crash),
                self.assertRaises(OSError),
            ):
                ls_mod.save_model(args, 1, model, model, None, None)

            # Also verify keyword f= calls write atomically and preserve prior checkpoint.
            with (
                patch.object(torch, "save", side_effect=_partial_crash),
                self.assertRaises(OSError),
            ):
                ls_mod.save_on_master(obj={"epoch": 2}, f=ckpt_path)

            # Original checkpoint.pth must remain intact and zero .tmp files left behind.
            self.assertEqual(ckpt_path.read_bytes(), orig_bytes)
            self.assertEqual(list(pathlib.Path(tmpdir).glob("*.tmp")), [])

            # FileExistsError on colliding temp name must NOT delete the pre-existing file.
            preexisting = (
                pathlib.Path(tmpdir) / f".checkpoint.pth.{os.getpid()}.aaaaaaaaaaaa.tmp"
            )
            preexisting.write_bytes(b"KEEP_ME")
            with (
                patch.object(ls_mod.secrets, "token_hex", return_value="aaaaaaaaaaaa"),
                self.assertRaises(FileExistsError),
            ):
                ls_mod.save_on_master({"v": 1}, ckpt_path)
            self.assertTrue(preexisting.exists())
            self.assertEqual(preexisting.read_bytes(), b"KEEP_ME")
            preexisting.unlink()

            # Stale (>1h) owned .tmp files from killed saves (including epoch siblings
            # like .checkpoint-3.pth.<pid>.<hex12>.tmp) are pruned on next save, while
            # fresh (<1h) owned .tmp files, unrelated .tmp files (even >2h old), and
            # symlinks matching the tmp naming pattern remain untouched.
            stale_tmp = pathlib.Path(tmpdir) / ".checkpoint.pth.99999.0123456789ab.tmp"
            stale_epoch_tmp = (
                pathlib.Path(tmpdir) / ".checkpoint-3.pth.99999.0123456789ac.tmp"
            )
            fresh_tmp = pathlib.Path(tmpdir) / ".checkpoint.pth.99999.abcdef012345.tmp"
            unrelated_tmp = pathlib.Path(tmpdir) / ".checkpoint.pth.notes.tmp"
            symlink_target = pathlib.Path(tmpdir) / "keep_target.bin"
            symlink_tmp = (
                pathlib.Path(tmpdir) / ".checkpoint.pth.99999.deadbeefcafe.tmp"
            )
            stale_tmp.write_bytes(b"stale")
            stale_epoch_tmp.write_bytes(b"stale-epoch")
            fresh_tmp.write_bytes(b"fresh")
            unrelated_tmp.write_bytes(b"user-notes")
            symlink_target.write_bytes(b"do-not-delete")
            os.symlink(symlink_target, symlink_tmp)
            old_ts = time.time() - 7200.0
            os.utime(stale_tmp, (old_ts, old_ts))
            os.utime(stale_epoch_tmp, (old_ts, old_ts))
            os.utime(unrelated_tmp, (old_ts, old_ts))
            os.utime(symlink_target, (old_ts, old_ts))
            ls_mod.save_on_master({"epoch": 3}, ckpt_path)
            self.assertFalse(stale_tmp.exists())
            self.assertFalse(stale_epoch_tmp.exists())
            self.assertTrue(fresh_tmp.exists())
            self.assertTrue(unrelated_tmp.exists())
            self.assertEqual(unrelated_tmp.read_bytes(), b"user-notes")
            self.assertTrue(symlink_tmp.is_symlink())
            self.assertEqual(symlink_target.read_bytes(), b"do-not-delete")
            fresh_tmp.unlink()
            unrelated_tmp.unlink()
            symlink_tmp.unlink()
            symlink_target.unlink()

            # Filenames with glob metacharacters (e.g. ckpt[0].pth) prune owned stale tmps cleanly.
            bracket_ckpt = pathlib.Path(tmpdir) / "ckpt[0].pth"
            bracket_stale = pathlib.Path(tmpdir) / ".ckpt[0].pth.99999.0123456789ad.tmp"
            bracket_stale.write_bytes(b"stale-bracket")
            os.utime(bracket_stale, (old_ts, old_ts))
            ls_mod.save_on_master({"epoch": 4}, bracket_ckpt)
            self.assertTrue(bracket_ckpt.is_file())
            self.assertFalse(bracket_stale.exists())

            # Negative checkpoint epoch must raise ValueError BEFORE mutating model weights.
            neg_ckpt_path = pathlib.Path(tmpdir) / "neg_epoch.pth"
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            orig_weight = model.weight.detach().clone()
            torch.save(
                {
                    "model": {
                        "weight": torch.full_like(model.weight, 99.0),
                        "bias": torch.zeros_like(model.bias),
                    },
                    "optimizer": opt.state_dict(),
                    "epoch": -5,
                },
                neg_ckpt_path,
            )
            neg_args = argparse.Namespace(
                resume=str(neg_ckpt_path), eval_only=False, start_epoch=0
            )
            with self.assertRaises(ValueError):
                ls_mod.load_model(neg_args, model, optimizer=opt)
            self.assertTrue(torch.equal(model.weight.detach(), orig_weight))
            self.assertEqual(neg_args.start_epoch, 0)

            # _open_regular_checkpoint_readonly must reject leaf symlinks and FIFOs immediately.
            ckpt_symlink = pathlib.Path(tmpdir) / "link_ckpt.pth"
            os.symlink(ckpt_path, ckpt_symlink)
            with self.assertRaises(OSError):
                ls_mod._open_regular_checkpoint_readonly(ckpt_symlink)
            ckpt_symlink.unlink()
            if hasattr(os, "mkfifo"):
                fifo_path = pathlib.Path(tmpdir) / "pipe_ckpt.pth"
                os.mkfifo(fifo_path)
                try:
                    with self.assertRaises(ValueError):
                        ls_mod._open_regular_checkpoint_readonly(fifo_path)
                finally:
                    fifo_path.unlink()

    def test_submitit_positive_bounds_requeue_redaction_and_empty_output_dir(
        self,
    ) -> None:
        submitit_stub = types.ModuleType("submitit")
        helpers_stub = types.ModuleType("submitit.helpers")
        helpers_stub.DelayedSubmission = lambda t: t  # type: ignore[attr-defined]
        submitit_stub.helpers = helpers_stub  # type: ignore[attr-defined]
        prev_submitit = sys.modules.get("submitit")
        prev_helpers = sys.modules.get("submitit.helpers")
        prev_argv = list(sys.argv)
        sys.modules["submitit"] = submitit_stub
        sys.modules["submitit.helpers"] = helpers_stub

        try:
            with (
                _scoped_sys_path(
                    _IMAGE_DIR,
                    (
                        "training",
                        "models",
                        "train_arg_parser",
                        "train",
                        "submitit_train",
                    ),
                ),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                parser_mod = importlib.import_module("train_arg_parser")
                train_stub = types.ModuleType("train")
                train_stub.get_args_parser = parser_mod.get_args_parser  # type: ignore[attr-defined]
                sys.modules["train"] = train_stub
                submitit_mod = importlib.import_module("submitit_train")

                # Reject non-positive --ngpus, --nodes, --timeout at parse time.
                for bad_cli in (
                    ["submitit_train.py", "--ngpus", "0"],
                    ["submitit_train.py", "--ngpus", "-2"],
                    ["submitit_train.py", "--nodes", "0"],
                    ["submitit_train.py", "--timeout", "0"],
                ):
                    sys.argv = bad_cli
                    with (
                        self.subTest(bad_cli=bad_cli),
                        redirect_stderr(io.StringIO()),
                        self.assertRaises(SystemExit),
                    ):
                        submitit_mod.parse_args()

                # Trainer.checkpoint() must redact query-string tokens from requeue log
                # and must NOT resume an unrelated ./checkpoint.pth when output_dir == "".
                secret_url = (
                    "https://example.org/run/checkpoint.pth?X-Amz-Signature=SUBSECRET"
                )
                trainer = submitit_mod.Trainer(
                    argparse.Namespace(
                        shared_dir=tmpdir,
                        output_dir=tmpdir,
                        resume=secret_url,
                        eval_only=True,
                        dist_url="",
                    )
                )
                with self.assertLogs(submitit_mod.logger, level=logging.INFO) as logs:
                    trainer.checkpoint()
                joined = "\n".join(logs.output)
                self.assertIn("https://example.org/run/checkpoint.pth", joined)
                self.assertNotIn("SUBSECRET", joined)

                # With output_dir="" and a ./checkpoint.pth in CWD, requeue must NOT touch resume.
                cwd_ckpt = pathlib.Path(tmpdir) / "checkpoint.pth"
                cwd_ckpt.write_bytes(b"unrelated")
                old_cwd = os.getcwd()
                try:
                    os.chdir(tmpdir)
                    empty_out_trainer = submitit_mod.Trainer(
                        argparse.Namespace(
                            shared_dir=tmpdir,
                            output_dir="",
                            resume="",
                            eval_only=False,
                            dist_url="",
                        )
                    )
                    empty_out_trainer.checkpoint()
                    self.assertEqual(empty_out_trainer.args.resume, "")
                finally:
                    os.chdir(old_cwd)
        finally:
            sys.argv[:] = prev_argv
            if prev_submitit is None:
                sys.modules.pop("submitit", None)
            else:
                sys.modules["submitit"] = prev_submitit
            if prev_helpers is None:
                sys.modules.pop("submitit.helpers", None)
            else:
                sys.modules["submitit.helpers"] = prev_helpers

    def test_text_checkpointing_schema_hydra_quoting_and_root_validation(
        self,
    ) -> None:
        # Stub optional dependencies so this test runs cleanly in core-deps CI too.
        saved_opt = {}
        stubs = {}
        for mod_name in ("omegaconf", "logic", "logic.flow", "model"):
            saved_opt[mod_name] = sys.modules.get(mod_name)

        oc_stub = types.ModuleType("omegaconf")
        oc_stub.OmegaConf = SimpleNamespace(load=lambda p: {})  # type: ignore[attr-defined]
        stubs["omegaconf"] = oc_stub

        flow_stub = types.ModuleType("logic.flow")
        flow_stub.SourceDistribution = object  # type: ignore[attr-defined]
        logic_stub = types.ModuleType("logic")
        logic_stub.flow = flow_stub  # type: ignore[attr-defined]
        stubs["logic"] = logic_stub
        stubs["logic.flow"] = flow_stub

        class _DummyTransformer(torch.nn.Module):
            def __init__(self, config, vocab_size, masked):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

        model_stub = types.ModuleType("model")
        model_stub.Transformer = _DummyTransformer  # type: ignore[attr-defined]
        stubs["model"] = model_stub

        try:
            with (
                _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model")),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                for k, v in stubs.items():
                    sys.modules[k] = v

                ckpt_mod = importlib.import_module("utils.checkpointing")
                src_dist = SimpleNamespace(masked=False)
                for idx, bad_payload in enumerate(
                    ([1, 2, 3], ["model"], 123, {"step": 1})
                ):
                    bad_path = pathlib.Path(tmpdir) / f"bad_{idx}.pth"
                    torch.save(bad_payload, bad_path)
                    with (
                        self.subTest(bad_payload=bad_payload),
                        self.assertRaises(ValueError),
                    ):
                        ckpt_mod.load_model_from_path(
                            work_dir=str(bad_path),
                            source_distribution=src_dist,
                            device=torch.device("cpu"),
                            vocab_size=4,
                            cfg={},
                        )

                # _quote_omegaconf_resolver_arg + _safe_output_subdir_resolver preserve
                # commas, spaces, booleans, and null prefixes in output_subdir on fresh dirs
                # while still disabling writes on existing checkpoint dirs.
                fresh_dir = pathlib.Path(tmpdir) / "fresh_run"
                fresh_dir.mkdir()
                self.assertEqual(
                    ckpt_mod._safe_output_subdir_resolver(
                        None, None, None, [str(fresh_dir), "foo, 2026"], ""
                    ),
                    "foo, 2026",
                )
                ckpt_dir = fresh_dir / "checkpoints"
                ckpt_dir.mkdir()
                (ckpt_dir / "checkpoint.pth").write_bytes(b"ok")
                self.assertIsNone(
                    ckpt_mod._safe_output_subdir_resolver(
                        None, None, None, [str(fresh_dir), "foo, 2026"], ""
                    )
                )
        finally:
            for mod_name, prev in saved_opt.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev

        # Real OmegaConf composition round-trip (runs whenever omegaconf is installed).
        if importlib.util.find_spec("omegaconf") is not None:
            from omegaconf import OmegaConf  # type: ignore[import-not-found]
            from omegaconf.basecontainer import (  # type: ignore[import-not-found]
                BaseContainer,
            )

            resolver_name = "_fm_test_safe_output_subdir"
            saved_real = {}
            for mod_name in ("logic", "logic.flow", "model"):
                saved_real[mod_name] = sys.modules.get(mod_name)
            try:
                with (
                    _scoped_sys_path(_TEXT_DIR, ("utils", "logic", "model")),
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    for k in ("logic", "logic.flow", "model"):
                        sys.modules[k] = stubs[k]
                    ckpt_mod = importlib.import_module("utils.checkpointing")
                    BaseContainer._resolvers[resolver_name] = (
                        ckpt_mod._safe_output_subdir_resolver
                    )
                    try:
                        fresh_dir = pathlib.Path(tmpdir) / "fresh"
                        fresh_dir.mkdir()
                        existing_dir = pathlib.Path(tmpdir) / "existing"
                        (existing_dir / "checkpoints").mkdir(parents=True)
                        (existing_dir / "checkpoints" / "checkpoint.pth").write_bytes(
                            b"ckpt"
                        )
                        for raw_sub, expected in (
                            ("foo, 2026", "foo, 2026"),
                            ("foo,true", "foo,true"),
                            ("null,bar", "null,bar"),
                            ("${job_name}", "myjob"),
                            ("a, ${job_name}", "a, myjob"),
                        ):
                            quoted = ckpt_mod._quote_omegaconf_resolver_arg(raw_sub)
                            wrapped = f"${{{resolver_name}:${{out_dir}},{quoted}}}"
                            fresh_cfg = OmegaConf.create(
                                {
                                    "job_name": "myjob",
                                    "out_dir": str(fresh_dir),
                                    "sub": wrapped,
                                }
                            )
                            self.assertEqual(fresh_cfg.sub, expected)
                            existing_cfg = OmegaConf.create(
                                {
                                    "job_name": "myjob",
                                    "out_dir": str(existing_dir),
                                    "sub": wrapped,
                                }
                            )
                            self.assertIsNone(existing_cfg.sub)

                        # Child DictConfig subtree validation must inspect _get_root() so
                        # parent-defined resolvers referenced via ${leaked} cannot bypass checks.
                        cv_mod = importlib.import_module("utils.config_validation")
                        parent_cfg = OmegaConf.create(
                            {
                                "leaked": "${oc.env:SECRET_TOKEN}",
                                "logging": {"tag": "${leaked}"},
                            }
                        )
                        with self.assertRaises(ValueError):
                            cv_mod.validate_no_unsafe_resolvers(
                                parent_cfg.logging, omegaconf_module=OmegaConf
                            )

                        # Real Hydra RUN + MULTIRUN (load_sweep_config) round-trip
                        # when hydra-core is installed: verify commas, spaces, quotes,
                        # and single/trailing backslashes survive BOTH composition modes.
                        if importlib.util.find_spec("hydra") is not None:
                            from hydra._internal.hydra import (  # type: ignore[import-not-found]
                                Hydra,
                            )
                            from hydra._internal.utils import (  # type: ignore[import-not-found]
                                create_config_search_path,
                            )
                            from hydra.core.global_hydra import (  # type: ignore[import-not-found]
                                GlobalHydra,
                            )
                            from hydra.core.singleton import (  # type: ignore[import-not-found]
                                Singleton,
                            )
                            from hydra.types import (  # type: ignore[import-not-found]
                                RunMode,
                            )

                            cfg_dir = pathlib.Path(tmpdir) / "hydra_cfg"
                            cfg_dir.mkdir()
                            (cfg_dir / "config.yaml").write_text(
                                "x: 1\n", encoding="utf-8"
                            )
                            sp = create_config_search_path(str(cfg_dir))
                            saved_hydra_state = Singleton.get_state()
                            try:
                                GlobalHydra.instance().clear()
                                h = Hydra.create_main_hydra2(
                                    task_name="test_task", config_search_path=sp
                                )
                                for raw_sub, expected in (
                                    ("foo, 2026", "foo, 2026"),
                                    ("foo,true", "foo,true"),
                                    ("null,bar", "null,bar"),
                                    ("a, ${hydra.job.name}", "a, test_task"),
                                    (r"foo\bar", r"foo\bar"),
                                    (r"foo\\bar", r"foo\\bar"),
                                    ('foo"bar', 'foo"bar'),
                                    ("foo'bar", "foo'bar"),
                                    (r"foo\'bar", r"foo\'bar"),
                                    (r"foo\"bar", r"foo\"bar"),
                                ):
                                    ov_raw = ckpt_mod._quote_hydra_single_override(
                                        raw_sub
                                    )
                                    run_cfg = h.compose_config(
                                        config_name="config",
                                        overrides=[
                                            f"hydra.run.dir={fresh_dir}",
                                            f"hydra.sweep.dir={fresh_dir}",
                                            "hydra.sweep.subdir=0",
                                            f"hydra.output_subdir={ov_raw}",
                                        ],
                                        run_mode=RunMode.RUN,
                                        with_log_configuration=False,
                                    )
                                    raw_node = run_cfg.hydra._get_node("output_subdir")
                                    raw_val = raw_node._value()
                                    q_sub = ckpt_mod._quote_omegaconf_resolver_arg(
                                        str(raw_val)
                                    )
                                    wrapped_h = (
                                        f"${{{resolver_name}:"
                                        f"${{hydra.runtime.output_dir}},{q_sub}}}"
                                    )
                                    q_ov = ckpt_mod._quote_hydra_single_override(
                                        wrapped_h
                                    )
                                    run_cfg.hydra.output_subdir = wrapped_h
                                    run_cfg.hydra.runtime.output_dir = str(fresh_dir)
                                    self.assertEqual(
                                        run_cfg.hydra.output_subdir, expected
                                    )
                                    sweep_cfg = h.config_loader.load_sweep_config(
                                        master_config=run_cfg,
                                        sweep_overrides=[f"hydra.output_subdir={q_ov}"],
                                    )
                                    sweep_cfg.hydra.runtime.output_dir = str(fresh_dir)
                                    self.assertEqual(
                                        sweep_cfg.hydra.output_subdir, expected
                                    )
                                    sweep_cfg.hydra.runtime.output_dir = str(
                                        existing_dir
                                    )
                                    self.assertIsNone(sweep_cfg.hydra.output_subdir)
                            finally:
                                Singleton.set_state(saved_hydra_state)
                    finally:
                        BaseContainer._resolvers.pop(resolver_name, None)
            finally:
                for mod_name, prev in saved_real.items():
                    if prev is None:
                        sys.modules.pop(mod_name, None)
                    else:
                        sys.modules[mod_name] = prev

    def test_checkpoint_download_all_digit_sha256_redaction_and_ddp_digest_check(
        self,
    ) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            buf = io.BytesIO()
            torch.save({"model": {}, "epoch": 1}, buf)
            payload = buf.getvalue()

            class _FakeResp(io.BytesIO):
                def __init__(self, data: bytes, final_url: str) -> None:
                    super().__init__(data)
                    self._final_url = final_url

                def geturl(self) -> str:
                    return self._final_url

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self.close()

            class _FakeOpener:
                def __init__(self, data: bytes, final_url: str) -> None:
                    self._data = data
                    self._final_url = final_url

                def open(self, request, timeout=None):
                    return _FakeResp(self._data, self._final_url)

            # Fail closed on all-digit SHA-256 prefixes (e.g. a real digest whose first
            # 8 chars have no a-f letters): matching bytes load, mismatched bytes raise.
            # Find a small deterministic payload whose SHA-256 starts with 8 decimal digits.
            all_digit_payload = None
            all_digit_prefix = ""
            for nonce in range(10000):
                candidate = f"all-digit-sha-probe-{nonce}".encode("utf-8")
                prefix = hashlib.sha256(candidate).hexdigest()[:8]
                if prefix.isdigit():
                    all_digit_payload = candidate
                    all_digit_prefix = prefix
                    break
            self.assertIsNotNone(all_digit_payload)
            assert all_digit_payload is not None
            for tmpl in (
                f"https://example.org/run/ckpt-{all_digit_prefix}.pth",
                f"https://example.org/run/ckpt-sha256-{all_digit_prefix}.pth",
            ):
                ok_path = cd_mod.download_https_checkpoint(
                    tmpl,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_FakeOpener(all_digit_payload, tmpl),
                )
                self.assertTrue(ok_path.is_file())
            mismatch_all_digit_url = (
                f"https://example.org/run/mismatch-{all_digit_prefix}.pth"
            )
            with self.assertRaises(RuntimeError) as digit_ctx:
                cd_mod.download_https_checkpoint(
                    mismatch_all_digit_url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_FakeOpener(payload, mismatch_all_digit_url),
                )
            self.assertIn("date or step number", str(digit_ctx.exception))

            # Date-stamped 8-digit suffixes fail loud with clear rename guidance.
            date_url = "https://example.org/run/ckpt-20261222.pth"
            with self.assertRaises(RuntimeError) as date_ctx:
                cd_mod.download_https_checkpoint(
                    date_url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_FakeOpener(payload, date_url),
                )
            self.assertIn("date or step number", str(date_ctx.exception))

            # Uppercase / mixed-case SHA-256 prefixes and multi-dot names must NOT fail
            # open: every `-<8+ hex>.` segment fails closed (with explicit `-sha256-`
            # taking precedence over an earlier date segment).
            payload_prefix = hashlib.sha256(payload).hexdigest()[:8]
            wrong_upper = "CAFEBABE" if payload_prefix == "deadbeef" else "DEADBEEF"
            for bad_upper_url in (
                f"https://example.org/run/ckpt-sha256-{wrong_upper}.pth",
                f"https://example.org/run/ckpt-{wrong_upper}.pth",
                f"https://example.org/run/ckpt-SHA256-{wrong_upper}.pth",
                f"https://example.org/run/ckpt-{wrong_upper}.pth.tar",
                f"https://example.org/run/ckpt-sha256-{wrong_upper}.tar.gz",
                f"https://example.org/run/ckpt-{wrong_upper.lower()}.v2.pth",
                f"https://example.org/run/ckpt-{wrong_upper.lower()}.pth.zip",
                f"https://example.org/run/ckpt-sha256-{wrong_upper}.pth.tar.gz",
                "https://example.org/run/release-20261225.v1.pth",
                "https://example.org/run/release-20261225.v1.tar.gz",
                f"https://example.org/run/release-20261225.v1-{payload_prefix.upper()}.pth.tar",
            ):
                with (
                    self.subTest(bad_upper_url=bad_upper_url),
                    self.assertRaises(RuntimeError),
                ):
                    cd_mod.download_https_checkpoint(
                        bad_upper_url,
                        url_validator=ls_mod._validate_download_hop,
                        model_dir=tmpdir,
                        opener=_FakeOpener(payload, bad_upper_url),
                    )
            for ok_multi_or_upper in (
                f"https://example.org/run/ckpt-sha256-{payload_prefix.upper()}.pth",
                f"https://example.org/run/release-20261225.v1-sha256-{payload_prefix.upper()}.pth",
                f"https://example.org/run/release-20261225.v1-sha256-{payload_prefix.upper()}.pth.tar",
                f"https://example.org/run/ckpt-{payload_prefix}.v2.pth",
                f"https://example.org/run/model-{payload_prefix}.part-00000001.bin",
            ):
                with self.subTest(ok_url=ok_multi_or_upper):
                    ok_p = cd_mod.download_https_checkpoint(
                        ok_multi_or_upper,
                        url_validator=ls_mod._validate_download_hop,
                        model_dir=tmpdir,
                        opener=_FakeOpener(payload, ok_multi_or_upper),
                    )
                    self.assertTrue(ok_p.is_file())

            # Cached uppercase SHA-256 checkpoint must be served on match and fail loud if tampered.
            cached_upper_url = (
                f"https://example.org/run/ckpt-sha256-{payload_prefix.upper()}.pth"
            )

            class _NoDownloadOpener:
                def open(self, request, timeout=None):
                    raise AssertionError("Should have served matching cached file")

            cached_p = cd_mod.download_https_checkpoint(
                cached_upper_url,
                url_validator=ls_mod._validate_download_hop,
                model_dir=tmpdir,
                opener=_NoDownloadOpener(),
            )
            self.assertTrue(cached_p.is_file())
            cached_p.write_bytes(b"TAMPERED_BYTES")
            with self.assertRaises(RuntimeError):
                cd_mod.download_https_checkpoint(
                    cached_upper_url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_NoDownloadOpener(),
                )

            # _extract_safe_filename and SHA256 errors must never leak signed query tokens.
            for bad_url in (
                "https://cdn.example.org/a/%2e%2e/ckpt.pth?X-Amz-Signature=SIGLEAK",
                "https://cdn.example.org/a/ckpt%00.pth?X-Amz-Signature=SIGLEAK",
                "https://cdn.example.org/?X-Amz-Signature=SIGLEAK",
            ):
                with self.subTest(bad_url=bad_url), self.assertRaises(ValueError) as vc:
                    cd_mod._extract_safe_filename(bad_url)
                self.assertNotIn("SIGLEAK", str(vc.exception))

            bad_sha_signed = (
                "https://cdn.example.org/ckpt-deadbeef.pth?X-Amz-Signature=SIGLEAK"
            )
            with self.assertRaises(RuntimeError) as rc:
                cd_mod.download_https_checkpoint(
                    bad_sha_signed,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_FakeOpener(payload, bad_sha_signed),
                )
            self.assertNotIn("SIGLEAK", str(rc.exception))

        # Multi-node DDP with separate local caches serving different weights must fail BOTH ranks
        # (both when rank 1 downloads separately and when both nodes have distinct files at the
        # exact same pathname string).
        if dist.is_available() and dist.is_gloo_available():
            ctx = mp.get_context("spawn")
            for worker_fn in (
                _ddp_digest_mismatch_worker,
                _ddp_same_path_diff_inode_worker,
            ):
                with (
                    self.subTest(worker=worker_fn.__name__),
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    init_file = str(pathlib.Path(tmpdir) / "ddp_digest_init")
                    cache_dir = str(pathlib.Path(tmpdir) / "cache")
                    q: Any = ctx.Queue()
                    procs = [
                        ctx.Process(
                            target=worker_fn,
                            args=(rank, 2, init_file, cache_dir, q),
                        )
                        for rank in range(2)
                    ]
                    for p in procs:
                        p.start()
                    for p in procs:
                        p.join(timeout=20)
                        self.assertEqual(p.exitcode, 0)
                    results = sorted([q.get(timeout=5), q.get(timeout=5)])
                    self.assertEqual([r[2] for r in results], [3, 3])
                    self.assertIn("digest mismatch", results[0][1])
                    self.assertIn("digest mismatch", results[1][1])

            # Concurrent path replacement during DDP load must never cause silent cross-rank divergence:
            # - Replacing after rank 1 opens the verified FD still deserializes epoch 2 on both ranks.
            # - Replacing before rank 1 opens triggers inode/SHA-256 mismatch and fails both ranks.
            for mode in ("after_open", "before_open"):
                with (
                    self.subTest(toctou_mode=mode),
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    init_file = str(pathlib.Path(tmpdir) / "ddp_toctou_init")
                    cache_dir = str(pathlib.Path(tmpdir) / "cache")
                    q2: Any = ctx.Queue()
                    procs = [
                        ctx.Process(
                            target=_ddp_toctou_replace_worker,
                            args=(rank, 2, init_file, cache_dir, mode, q2),
                        )
                        for rank in range(2)
                    ]
                    for p in procs:
                        p.start()
                    for p in procs:
                        p.join(timeout=20)
                        self.assertEqual(p.exitcode, 0)
                    results = sorted([q2.get(timeout=5), q2.get(timeout=5)])
                    self.assertEqual([r[2] for r in results], [3, 3])
                    if mode == "after_open":
                        self.assertEqual(results[0][1], ("ok", 2))
                        self.assertEqual(results[1][1], ("ok", 2))
                    else:
                        self.assertEqual(results[0][1][0], "err")
                        self.assertEqual(results[1][1][0], "err")
                        self.assertIn("digest mismatch", results[0][1][1])
                        self.assertIn("digest mismatch", results[1][1][1])

            # Two-node DDP where node 1 holds a stale v1 cache at the same pathname as
            # rank 0's v2 download must refresh once and succeed with epoch 20 on both ranks.
            with (
                self.subTest(stale_cache_refresh=True),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                init_file = str(pathlib.Path(tmpdir) / "ddp_stale_init")
                cache_dir = str(pathlib.Path(tmpdir) / "cache")
                q3: Any = ctx.Queue()
                procs = [
                    ctx.Process(
                        target=_ddp_stale_local_cache_refresh_worker,
                        args=(rank, 2, init_file, cache_dir, q3),
                    )
                    for rank in range(2)
                ]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join(timeout=20)
                    self.assertEqual(p.exitcode, 0)
                results = sorted([q3.get(timeout=5), q3.get(timeout=5)])
                self.assertEqual([r[3] for r in results], [3, 3])
                self.assertEqual([r[1] for r in results], [20, 20])
                self.assertEqual([r[2] for r in results], [1, 1])


if __name__ == "__main__":
    unittest.main()
