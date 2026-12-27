# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import importlib
import importlib.util
import io
import ipaddress
import json
import os
import pathlib
import sys
import tempfile
import threading
import types
import unittest
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from .test_examples_security import _IMAGE_DIR, _scoped_sys_path
else:
    from test_examples_security import (  # type: ignore[import-not-found, no-redef]
        _IMAGE_DIR,
        _scoped_sys_path,
    )


def _call_unblocked_fifo(
    test: unittest.TestCase, fifo: pathlib.Path, fn: Any, *, unblock_mode: int
) -> Any:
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
            fd = os.open(fifo, unblock_mode | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
        th.join(timeout=20)
        test.fail(f"opening {fifo.name} blocked on a FIFO")
    if "exc" in box:
        raise box["exc"]
    return box.get("value")


def _ddp_rank0_toctou_worker(
    rank: int, world_size: int, init_file: str, tmpdir: str, out_q: Any
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            good_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([1.0])}, "epoch": 1}, good_buf)
            good_bytes = good_buf.getvalue()
            good_prefix = hashlib.sha256(good_bytes).hexdigest()[:12]

            evil_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([666.0])}, "epoch": 666}, evil_buf)
            evil_bytes = evil_buf.getvalue()

            pinned_url = f"https://example.org/run/model-sha256-{good_prefix}.pth"
            ckpt_path = pathlib.Path(tmpdir) / f"model-sha256-{good_prefix}.pth"

            def _fake_download_then_tamper(*args: Any, **kwargs: Any) -> pathlib.Path:
                # Simulates TOCTOU swap right after download_https_checkpoint returns.
                ckpt_path.write_bytes(evil_bytes)
                return ckpt_path

            with patch.object(
                cd_mod,
                "download_https_checkpoint",
                side_effect=_fake_download_then_tamper,
            ):
                try:
                    ls_mod._load_checkpoint(pinned_url)
                    out_q.put((rank, "LOADED_TAMPERED", False))
                except RuntimeError as exc:
                    # Verify process group remains healthy after synchronized rejection.
                    probe = torch.tensor([1])
                    dist.all_reduce(probe)
                    out_q.put((rank, str(exc), int(probe.item()) == world_size))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestImageSecurityPostmerge(unittest.TestCase):
    def test_load_checkpoint_closes_non_ddp_and_ddp_rank0_sha256_toctou(self) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            good_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([1.0])}, "epoch": 1}, good_buf)
            good_bytes = good_buf.getvalue()
            good_prefix = hashlib.sha256(good_bytes).hexdigest()[:12]

            evil_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([999.0])}, "epoch": 99}, evil_buf)
            evil_bytes = evil_buf.getvalue()

            pinned_url = f"https://example.org/run/model-sha256-{good_prefix}.pth"
            ckpt_path = pathlib.Path(tmpdir) / f"model-sha256-{good_prefix}.pth"

            # 1. Non-DDP TOCTOU swap after download_https_checkpoint must fail loud.
            def _tampered_dl(*args: Any, **kwargs: Any) -> pathlib.Path:
                ckpt_path.write_bytes(evil_bytes)
                return ckpt_path

            with (
                patch.object(
                    cd_mod, "download_https_checkpoint", side_effect=_tampered_dl
                ),
                self.assertRaisesRegex(RuntimeError, "failed SHA256 check on load"),
            ):
                ls_mod._load_checkpoint(pinned_url)

            # 2. Non-DDP leaf symlink at downloaded cache path must fail (O_NOFOLLOW).
            outside_good = pathlib.Path(tmpdir) / "outside_good.pth"
            outside_good.write_bytes(good_bytes)
            sym_path = pathlib.Path(tmpdir) / "sym_cached.pth"
            os.symlink(outside_good, sym_path)
            with (
                patch.object(
                    cd_mod, "download_https_checkpoint", return_value=sym_path
                ),
                self.assertRaises(OSError),
            ):
                ls_mod._load_checkpoint(pinned_url)

            # 3. Non-DDP matching regular checkpoint loads cleanly.
            ckpt_path.write_bytes(good_bytes)
            with patch.object(
                cd_mod, "download_https_checkpoint", return_value=ckpt_path
            ):
                loaded = ls_mod._load_checkpoint(pinned_url)
            self.assertEqual(loaded["epoch"], 1)

            # 4. Real 2-rank Gloo DDP rank-0 TOCTOU swap must reject BOTH ranks.
            if dist.is_available() and dist.is_gloo_available():
                ctx = mp.get_context("spawn")
                init_file = str(pathlib.Path(tmpdir) / "ddp_toctou_init")
                q: Any = ctx.Queue()
                procs = [
                    ctx.Process(
                        target=_ddp_rank0_toctou_worker,
                        args=(r, 2, init_file, tmpdir, q),
                    )
                    for r in range(2)
                ]
                try:
                    for p in procs:
                        p.start()
                    for p in procs:
                        p.join(timeout=60)
                        self.assertEqual(p.exitcode, 0)
                    results = sorted([q.get(timeout=10), q.get(timeout=10)])
                    self.assertEqual([r[0] for r in results], [0, 1])
                    for rank_id, err_msg, pg_healthy in results:
                        with self.subTest(rank=rank_id):
                            self.assertIn("failed SHA256 check on rank 0 load", err_msg)
                            self.assertTrue(pg_healthy)
                finally:
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                            p.join(timeout=5)
                            if p.is_alive():
                                p.kill()
                                p.join(timeout=5)
                    q.cancel_join_thread()
                    q.close()

    def test_validate_url_blocks_semicolon_params_multicast_reserved_sitelocal_and_gcp_metadata(
        self,
    ) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            ls_mod = importlib.import_module("training.load_and_save")

            for ip_str in (
                "224.0.0.1",
                "255.255.255.255",
                "240.0.0.1",
                "fec0::1",
                "ff02::1",
                "64:ff9b::224.0.0.1",
                "::ffff:224.0.0.1",
                "::ffff:255.255.255.255",
            ):
                with self.subTest(ip=ip_str):
                    self.assertTrue(
                        ls_mod._is_disallowed_ip(ipaddress.ip_address(ip_str))
                    )
            # RFC 1918 private IPs and public NAT64/SIIT/IPv4-mapped IPv6 addresses stay allowed.
            for ok_ip in (
                "10.0.0.5",
                "93.184.216.34",
                "64:ff9b::93.184.216.34",
                "::ffff:93.184.216.34",
                "::ffff:0:93.184.216.34",
            ):
                with self.subTest(ok_ip=ok_ip):
                    self.assertFalse(
                        ls_mod._is_disallowed_ip(ipaddress.ip_address(ok_ip))
                    )

            for bad_host_url in (
                "https://metadata/computeMetadata/v1/",
                "https://metadata.goog/computeMetadata/v1/",
                "https://sub.metadata.goog/ckpt.pth",
            ):
                with (
                    self.subTest(bad_host_url=bad_host_url),
                    self.assertRaises(ValueError),
                ):
                    ls_mod._validate_checkpoint_url(bad_host_url)

            for bad_param_url in (
                "https://example.org/ckpt.pth;token=SECRET_PARAM",
                "https://example.org/run;token=SECRET_PARAM/ckpt.pth",
            ):
                with (
                    self.subTest(bad_param_url=bad_param_url),
                    self.assertRaises(ValueError) as vc,
                ):
                    ls_mod._validate_checkpoint_url(bad_param_url, allow_query=False)
                self.assertNotIn("SECRET_PARAM", str(vc.exception))
                # Redirect hops (`allow_query=True`) remain permitted.
                self.assertEqual(
                    ls_mod._validate_download_hop(bad_param_url), bad_param_url
                )

    def test_image_train_atomic_args_json_and_nofollow_append_log(self) -> None:
        # Stub optional torchvision/PIL/torchmetrics so train.py imports cleanly on CPU.
        stub_names = (
            "PIL",
            "PIL.Image",
            "torchvision",
            "torchvision.datasets",
            "torchvision.transforms",
            "torchvision.transforms.v2",
            "torchvision.utils",
            "torchmetrics",
            "torchmetrics.aggregation",
            "torchmetrics.image",
            "torchmetrics.image.fid",
        )
        stubs: dict[str, Any] = {}
        for name in stub_names:
            if importlib.util.find_spec(name.split(".")[0]) is None:
                stubs[name] = types.ModuleType(name)
        if "PIL" in stubs and "PIL.Image" in stubs:
            setattr(stubs["PIL"], "Image", stubs["PIL.Image"])
        if "torchvision.transforms" in stubs:
            setattr(stubs["torchvision.transforms"], "Compose", object)
            setattr(stubs["torchvision.transforms"], "ToTensor", object)
            setattr(stubs["torchvision.transforms"], "RandomHorizontalFlip", object)
            setattr(stubs["torchvision.transforms"], "Resize", object)
            setattr(stubs["torchvision.transforms"], "CenterCrop", object)
            if "torchvision.transforms.v2" in stubs:
                setattr(
                    stubs["torchvision.transforms"],
                    "v2",
                    stubs["torchvision.transforms.v2"],
                )
        if "torchvision.transforms.v2" in stubs:
            setattr(stubs["torchvision.transforms.v2"], "Compose", object)
            setattr(stubs["torchvision.transforms.v2"], "RandomHorizontalFlip", object)
            setattr(stubs["torchvision.transforms.v2"], "ToDtype", object)
            setattr(stubs["torchvision.transforms.v2"], "ToImage", object)
        if "torchvision.utils" in stubs:
            setattr(stubs["torchvision.utils"], "save_image", lambda *a, **k: None)
        if "torchmetrics.aggregation" in stubs:
            setattr(stubs["torchmetrics.aggregation"], "MeanMetric", object)
        if "torchmetrics.image.fid" in stubs:
            setattr(stubs["torchmetrics.image.fid"], "FrechetInceptionDistance", object)

        prev_stub_mods = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            with (
                _scoped_sys_path(
                    _IMAGE_DIR, ("training", "models", "train", "train_arg_parser")
                ),
                tempfile.TemporaryDirectory() as tmpdir,
            ):
                train_mod = importlib.import_module("train")
                out_dir = pathlib.Path(tmpdir) / "out"
                out_dir.mkdir()

                # 1. _append_log rejects leaf symlinks and FIFOs without modifying victim or blocking.
                victim_log = pathlib.Path(tmpdir) / "victim_log.txt"
                victim_log.write_text("KEEP_LOG\n", encoding="utf-8")
                log_path = out_dir / "log.txt"
                os.symlink(victim_log, log_path)
                with self.assertRaises(OSError):
                    train_mod._append_log(str(out_dir), {"epoch": 0})
                self.assertEqual(victim_log.read_text(encoding="utf-8"), "KEEP_LOG\n")
                log_path.unlink()

                if hasattr(os, "mkfifo"):
                    os.mkfifo(log_path)
                    # FIFO with no reader attached fails fast via ENXIO -> ValueError.
                    with self.assertRaises(ValueError):
                        _call_unblocked_fifo(
                            self,
                            log_path,
                            lambda: train_mod._append_log(str(out_dir), {"epoch": 0}),
                            unblock_mode=os.O_RDONLY,
                        )
                    # FIFO with an open reader attached also fails via S_ISREG with 0 bytes written.
                    reader_fd = os.open(log_path, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        with self.assertRaises(ValueError):
                            train_mod._append_log(str(out_dir), {"epoch": 0})
                        self.assertEqual(os.read(reader_fd, 64), b"")
                    finally:
                        os.close(reader_fd)
                    log_path.unlink()

                train_mod._append_log(str(out_dir), {"epoch": 1, "loss": 0.25})
                self.assertEqual(
                    json.loads(log_path.read_text(encoding="utf-8").strip()),
                    {"epoch": 1, "loss": 0.25},
                )

                # 2. _write_json_atomic replaces leaf symlinks without clobbering target
                # and preserves prior valid args.json when serialization fails.
                victim_args = pathlib.Path(tmpdir) / "victim_args.txt"
                victim_args.write_text("KEEP_ARGS", encoding="utf-8")
                args_path = out_dir / "args.json"
                os.symlink(victim_args, args_path)

                train_mod._write_json_atomic(args_path, {"epochs": 10})
                self.assertEqual(victim_args.read_text(encoding="utf-8"), "KEEP_ARGS")
                self.assertFalse(args_path.is_symlink())
                self.assertEqual(
                    json.loads(args_path.read_text(encoding="utf-8")), {"epochs": 10}
                )

                with self.assertRaises(TypeError):
                    train_mod._write_json_atomic(args_path, {"bad": object()})
                self.assertEqual(
                    json.loads(args_path.read_text(encoding="utf-8")), {"epochs": 10}
                )
        finally:
            for k, prev in prev_stub_mods.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


if __name__ == "__main__":
    unittest.main()
