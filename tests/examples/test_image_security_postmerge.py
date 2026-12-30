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
import time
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


_PEER_REFRESH_MODES = ("peer_refresh_rewrite", "peer_refresh_touch_after_hash")
_PEER_RANK_MODES = ("peer_rewrite_during_load",) + _PEER_REFRESH_MODES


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


def _load_or_fail(test: unittest.TestCase, fn: Any) -> Any:
    try:
        return fn()
    except Exception as exc:  # a valid local checkpoint must load
        test.fail(f"local checkpoint load raised {type(exc).__name__}: {exc}")


def _assert_non_regular_rejected(test: unittest.TestCase, fn: Any) -> None:
    try:
        fn()
    except test.failureException:
        raise
    except ValueError as exc:
        test.assertIn("non-regular checkpoint file", str(exc))
    except Exception as exc:  # another error means the file was opened and read
        test.fail(f"expected ValueError, got {type(exc).__name__}: {exc}")
    else:
        test.fail("a non-regular checkpoint file was loaded")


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


def _ddp_rank0_cache_hit_worker(
    rank: int, world_size: int, init_file: str, hub_dir: str, mode: str, out_q: Any
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")
            url = pathlib.Path(hub_dir, "url.txt").read_text(encoding="utf-8")
            evil_bytes = pathlib.Path(hub_dir, "evil.bin").read_bytes()
            real_dl = cd_mod.download_https_checkpoint
            real_load = torch.load
            cached = (
                pathlib.Path(hub_dir)
                / "checkpoints"
                / hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                / url.rsplit("/", 1)[1]
            )

            def _dl_then_swap(*args: Any, **kwargs: Any) -> pathlib.Path:
                path = real_dl(*args, **kwargs)
                if rank == 0:
                    swap = path.parent / "swap.tmp"
                    swap.write_bytes(evil_bytes)
                    os.replace(swap, path)
                return path

            def _load_then_append(f: Any, *args: Any, **kwargs: Any) -> Any:
                out = real_load(f, *args, **kwargs)
                target_rank = 1 if mode in _PEER_RANK_MODES else 0
                if rank == target_rank:
                    with open(cached, "ab") as g:
                        g.write(b"tamper")
                return out

            class _MemResp(io.BytesIO):
                def geturl(self) -> str:
                    return url

                def __enter__(self) -> "_MemResp":
                    return self

                def __exit__(self, *exc: Any) -> None:
                    self.close()

            class _MemOpener:
                def open(self, request: Any, timeout: Any = None) -> _MemResp:
                    return _MemResp(pathlib.Path(hub_dir, "good.bin").read_bytes())

            def _dl_in_memory(*args: Any, **kwargs: Any) -> pathlib.Path:
                if mode in _PEER_REFRESH_MODES and rank == 1:
                    cached.unlink(missing_ok=True)
                kwargs["opener"] = _MemOpener()
                return real_dl(*args, **kwargs)

            real_bcast = dist.broadcast_object_list

            def _link_then_bcast(obj: Any, *args: Any, **kwargs: Any) -> Any:
                # Rank 0 holds its verified FD; the path rank 1 reuses is now a leaf
                # symlink to a valid copy (as a node-local cache entry on a peer node).
                if rank == 0:
                    copy = cached.parent.parent / "valid_copy.pth"
                    copy.write_bytes(pathlib.Path(hub_dir, "good.bin").read_bytes())
                    link_tmp = cached.parent / "link.tmp"
                    os.symlink(copy, link_tmp)
                    os.replace(link_tmp, cached)
                return real_bcast(obj, *args, **kwargs)

            patches = [patch.object(torch.hub, "get_dir", return_value=hub_dir)]
            if mode == "swap_after_download":
                patches.append(
                    patch.object(
                        cd_mod, "download_https_checkpoint", side_effect=_dl_then_swap
                    )
                )
            elif mode == "peer_finds_live_link":
                patches.append(
                    patch.object(
                        dist, "broadcast_object_list", side_effect=_link_then_bcast
                    )
                )
                patches.append(
                    patch.object(
                        cd_mod, "download_https_checkpoint", side_effect=_dl_in_memory
                    )
                )
            elif mode in _PEER_REFRESH_MODES:
                # Force rank 1 into needs_refresh by planting stale bytes before broadcast,
                # then let _dl_in_memory refresh it and mutate the inode during rank 1's load.
                def _stale_then_bcast(obj: Any, *args: Any, **kwargs: Any) -> Any:
                    if rank == 0:
                        stale_tmp = cached.parent / "stale.tmp"
                        stale_tmp.write_bytes(evil_bytes)
                        os.replace(stale_tmp, cached)
                    return real_bcast(obj, *args, **kwargs)

                patches.append(
                    patch.object(
                        dist, "broadcast_object_list", side_effect=_stale_then_bcast
                    )
                )
                patches.append(
                    patch.object(
                        cd_mod, "download_https_checkpoint", side_effect=_dl_in_memory
                    )
                )
                if mode == "peer_refresh_rewrite":
                    patches.append(
                        patch.object(
                            ls_mod.torch, "load", side_effect=_load_then_append
                        )
                    )
                else:
                    # Change the refreshed inode right after rank 1 hashes it: the
                    # content stamp must date from before the hash.
                    real_sha = cd_mod._sha256_stream
                    sha_calls = [0]

                    def _sha_then_touch(f: Any) -> str:
                        digest = real_sha(f)
                        sha_calls[0] += 1
                        if rank == 1 and sha_calls[0] == 2:
                            st = os.stat(cached)
                            os.utime(
                                cached, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9)
                            )
                        return digest

                    patches.append(
                        patch.object(
                            cd_mod, "_sha256_stream", side_effect=_sha_then_touch
                        )
                    )
            else:
                patches.append(
                    patch.object(ls_mod.torch, "load", side_effect=_load_then_append)
                )
            for p in patches:
                p.start()
            try:
                ls_mod._load_checkpoint(url)
                outcome = "LOADED"
            except (OSError, RuntimeError) as exc:
                outcome = str(exc)
            finally:
                for p in patches:
                    p.stop()
            probe = torch.tensor([1])
            dist.all_reduce(probe)
            out_q.put((rank, outcome, int(probe.item()) == world_size))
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

    def test_pinned_cache_hit_is_hashed_once_and_swaps_or_changes_still_fail(
        self,
    ) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            good_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([1.0])}, "epoch": 1}, good_buf)
            good_bytes = good_buf.getvalue()
            evil_buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([999.0])}, "epoch": 99}, evil_buf)
            evil_bytes = evil_buf.getvalue()
            name = f"model-sha256-{hashlib.sha256(good_bytes).hexdigest()[:16]}.pth"
            url = f"https://example.org/run/{name}"
            url_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
            cached = pathlib.Path(tmpdir) / "checkpoints" / url_key / name

            def _fresh_cache() -> None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(good_bytes)
                # Backdate mtime by 2s so same-size in-place rewrites always advance
                # st_mtime_ns even on coarse-tick filesystems (Linux <= 6.12 jiffies).
                past = time.time() - 2.0
                os.utime(cached, (past, past))

            real_stream = cd_mod._sha256_stream
            real_dl = cd_mod.download_https_checkpoint
            real_load = torch.load
            with patch.object(torch.hub, "get_dir", return_value=tmpdir):
                # 1. A real pinned cache hit hashes the file once (no second full read).
                _fresh_cache()
                with patch.object(
                    cd_mod, "_sha256_stream", side_effect=real_stream
                ) as spy:
                    loaded = ls_mod._load_checkpoint(url)
                self.assertEqual(loaded["epoch"], 1)
                self.assertEqual(spy.call_count, 1)

                # 2. A swap right after the verified download is still rejected.
                def _dl_then_swap(*args: Any, **kwargs: Any) -> pathlib.Path:
                    path = real_dl(*args, **kwargs)
                    swap = path.parent / "swap.tmp"
                    swap.write_bytes(evil_bytes)
                    os.replace(swap, path)
                    return path

                _fresh_cache()
                with (
                    patch.object(
                        cd_mod, "download_https_checkpoint", side_effect=_dl_then_swap
                    ),
                    self.assertRaisesRegex(RuntimeError, "failed SHA256 check on load"),
                ):
                    ls_mod._load_checkpoint(url)

                # 3. An in-place change to the same inode while torch.load reads it fails loud.
                def _load_then_append(*args: Any, **kwargs: Any) -> Any:
                    out = real_load(*args, **kwargs)
                    with open(cached, "ab") as f:
                        f.write(b"tamper")
                    return out

                _fresh_cache()
                with (
                    patch.object(ls_mod.torch, "load", side_effect=_load_then_append),
                    self.assertRaisesRegex(
                        RuntimeError, "changed while it was being loaded"
                    ),
                ):
                    ls_mod._load_checkpoint(url)

                # 3b. A same-size rewrite of the open inode is caught through st_mtime_ns.
                def _load_then_rewrite(*args: Any, **kwargs: Any) -> Any:
                    out = real_load(*args, **kwargs)
                    with open(cached, "r+b") as f:
                        f.write(evil_bytes)
                    return out

                _fresh_cache()
                with (
                    patch.object(ls_mod.torch, "load", side_effect=_load_then_rewrite),
                    self.assertRaisesRegex(
                        RuntimeError, "changed while it was being loaded"
                    ),
                ):
                    ls_mod._load_checkpoint(url)

                # 4. torch.load reads the verified open file: replacing the path just
                # before the load must not change what is loaded.
                def _swap_then_load(f: Any, *args: Any, **kwargs: Any) -> Any:
                    swap = cached.parent / "swap.tmp"
                    swap.write_bytes(evil_bytes)
                    os.replace(swap, cached)
                    return real_load(f, *args, **kwargs)

                _fresh_cache()
                with patch.object(ls_mod.torch, "load", side_effect=_swap_then_load):
                    loaded = ls_mod._load_checkpoint(url)
                self.assertEqual(loaded["epoch"], 1)

                # 5. An explicit -sha256- marker wins over an earlier date-like field.
                dated = (
                    "ckpt-20261225.v1-sha256-"
                    f"{hashlib.sha256(good_bytes).hexdigest()[:16]}.pth"
                )
                dated_url = f"https://example.org/run/{dated}"
                dated_key = hashlib.sha256(dated_url.encode("utf-8")).hexdigest()[:16]
                dated_path = pathlib.Path(tmpdir) / "checkpoints" / dated_key / dated
                dated_path.parent.mkdir(parents=True, exist_ok=True)
                dated_path.write_bytes(good_bytes)
                dated_epoch = ls_mod._load_checkpoint(dated_url)["epoch"]
                self.assertEqual(dated_epoch, 1)

                # 6. A same-size rewrite that restores mtime after the verified download
                # is still caught (st_ctime_ns is part of the reused identity).
                def _dl_then_rewrite_keep_mtime(
                    *args: Any, **kwargs: Any
                ) -> pathlib.Path:
                    path = real_dl(*args, **kwargs)
                    st = os.stat(path)
                    with open(path, "r+b") as f:
                        f.write(evil_bytes)
                    # Advance past one clock tick on coarse-timestamp kernels so
                    # st_ctime_ns updates deterministically when restoring st_mtime_ns.
                    deadline = time.monotonic() + 0.5
                    while True:
                        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
                        if (
                            os.stat(path).st_ctime_ns != st.st_ctime_ns
                            or time.monotonic() >= deadline
                        ):
                            break
                        time.sleep(0.001)
                    return path

                self.assertEqual(len(evil_bytes), len(good_bytes))
                _fresh_cache()
                with (
                    patch.object(
                        cd_mod,
                        "download_https_checkpoint",
                        side_effect=_dl_then_rewrite_keep_mtime,
                    ),
                    self.assertRaisesRegex(RuntimeError, "failed SHA256 check on load"),
                ):
                    ls_mod._load_checkpoint(url)

                # 7. A change while the cache hit is being hashed: the digest is not reused.
                hashed = [0]

                def _hash_then_rewrite(fp: Any) -> str:
                    digest = real_stream(fp)
                    hashed[0] += 1
                    if hashed[0] == 1:
                        with open(cached, "r+b") as f:
                            f.write(evil_bytes)
                    return digest

                _fresh_cache()
                with (
                    patch.object(
                        cd_mod, "_sha256_stream", side_effect=_hash_then_rewrite
                    ),
                    self.assertRaisesRegex(RuntimeError, "failed SHA256 check on load"),
                ):
                    ls_mod._load_checkpoint(url)

                # 8. A fresh download is hashed once, while it streams (no second pass).
                class _MemResp(io.BytesIO):
                    def geturl(self) -> str:
                        return url

                    def __enter__(self) -> "_MemResp":
                        return self

                    def __exit__(self, *exc: Any) -> None:
                        self.close()

                class _MemOpener:
                    def open(self, request: Any, timeout: Any = None) -> _MemResp:
                        return _MemResp(good_bytes)

                def _fresh_dl(*args: Any, **kwargs: Any) -> pathlib.Path:
                    kwargs["opener"] = _MemOpener()
                    return real_dl(*args, **kwargs)

                cached.unlink()
                with (
                    patch.object(
                        cd_mod, "download_https_checkpoint", side_effect=_fresh_dl
                    ),
                    patch.object(
                        cd_mod, "_sha256_stream", side_effect=real_stream
                    ) as spy,
                ):
                    loaded = ls_mod._load_checkpoint(url)
                self.assertEqual(loaded["epoch"], 1)
                self.assertEqual(spy.call_count, 0)

                # Local --resume must follow user symlinks to regular checkpoints,
                # but fail fast with ValueError on FIFOs (direct or symlinked) and /dev/zero.
                local_ckpt = pathlib.Path(tmpdir) / "local_good.pth"
                local_ckpt.write_bytes(good_bytes)
                local_sym = pathlib.Path(tmpdir) / "local_link.pth"
                os.symlink(local_ckpt, local_sym)
                self.assertEqual(
                    _load_or_fail(self, lambda: ls_mod._load_checkpoint(local_sym))[
                        "epoch"
                    ],
                    1,
                )

                # torch.load needs a path for mmap loads: a global mmap setting must keep
                # local --resume working (as on the parent commit).
                try:
                    ser_config: Any = importlib.import_module(
                        "torch.utils.serialization"
                    ).config
                except ModuleNotFoundError:
                    ser_config = None
                if ser_config is not None:
                    prev_mmap = ser_config.load.mmap
                    ser_config.load.mmap = True
                    try:
                        for mmap_path in (local_ckpt, local_sym):
                            with self.subTest(mmap_local=mmap_path.name):
                                mmap_loaded = _load_or_fail(
                                    self,
                                    lambda p=mmap_path: ls_mod._load_checkpoint(p),
                                )
                                self.assertEqual(mmap_loaded["epoch"], 1)
                                self.assertEqual(
                                    mmap_loaded["model"]["w"].tolist(), [1.0]
                                )
                    finally:
                        ser_config.load.mmap = prev_mmap

                if hasattr(os, "mkfifo"):
                    local_fifo = pathlib.Path(tmpdir) / "local_fifo.pth"
                    os.mkfifo(local_fifo)
                    local_fifo_sym = pathlib.Path(tmpdir) / "local_fifo_link.pth"
                    os.symlink(local_fifo, local_fifo_sym)
                    for target_fifo in (local_fifo, local_fifo_sym):
                        with self.subTest(local_fifo=target_fifo.name):
                            _assert_non_regular_rejected(
                                self,
                                lambda p=target_fifo: _call_unblocked_fifo(
                                    self,
                                    local_fifo,
                                    lambda: ls_mod._load_checkpoint(p),
                                    unblock_mode=os.O_WRONLY,
                                ),
                            )
                if os.path.exists("/dev/zero"):
                    with self.subTest(local_device="/dev/zero"):
                        _assert_non_regular_rejected(
                            self, lambda: ls_mod._load_checkpoint("/dev/zero")
                        )

                # 9. DDP rank 0 (real download, pinned cache hit): a swap after the
                # download, a change during rank 0 or peer rank's torch.load, and a
                # peer live symlink.
                if dist.is_available() and dist.is_gloo_available():
                    (pathlib.Path(tmpdir) / "url.txt").write_text(url, encoding="utf-8")
                    (pathlib.Path(tmpdir) / "evil.bin").write_bytes(evil_bytes)
                    (pathlib.Path(tmpdir) / "good.bin").write_bytes(good_bytes)
                    for mode, expected in (
                        ("swap_after_download", "failed SHA256 check on rank 0 load"),
                        ("rewrite_during_load", "changed while rank 0 was loading it"),
                        (
                            "peer_rewrite_during_load",
                            "changed while rank 1 was loading it",
                        ),
                        ("peer_refresh_rewrite", "changed while rank 1 was loading it"),
                        (
                            "peer_refresh_touch_after_hash",
                            "changed while rank 1 was loading it",
                        ),
                        ("peer_finds_live_link", "LOADED"),
                    ):
                        _fresh_cache()
                        ctx = mp.get_context("spawn")
                        q: Any = ctx.Queue()
                        init_file = str(pathlib.Path(tmpdir) / f"ddp_init_{mode}")
                        procs = [
                            ctx.Process(
                                target=_ddp_rank0_cache_hit_worker,
                                args=(r, 2, init_file, tmpdir, mode, q),
                            )
                            for r in range(2)
                        ]
                        try:
                            for p in procs:
                                p.start()
                            for p in procs:
                                p.join(timeout=60)
                                self.assertFalse(p.is_alive())
                                self.assertEqual(p.exitcode, 0)
                            results = sorted([q.get(timeout=10), q.get(timeout=10)])
                        finally:
                            for p in procs:
                                if p.is_alive():
                                    p.kill()
                                    p.join(timeout=5)
                            q.cancel_join_thread()
                            q.close()
                        for rank_id, outcome, pg_ok in results:
                            with self.subTest(ddp_mode=mode, rank=rank_id):
                                if expected == "LOADED":
                                    self.assertEqual(outcome, "LOADED")
                                else:
                                    self.assertNotEqual(outcome, "LOADED")
                                if (
                                    rank_id == (1 if mode in _PEER_RANK_MODES else 0)
                                    or mode == "swap_after_download"
                                ):
                                    self.assertIn(expected, outcome)
                                self.assertTrue(pg_ok)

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
                "fd20:ce::254",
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
                "::93.184.216.34",
            ):
                with self.subTest(ok_ip=ok_ip):
                    self.assertFalse(
                        ls_mod._is_disallowed_ip(ipaddress.ip_address(ok_ip))
                    )

            for bad_host_url in (
                "https://metadata/computeMetadata/v1/",
                "https://metadata.goog/computeMetadata/v1/",
                "https://sub.metadata.goog/ckpt.pth",
                "https://169.254.169.254\\evil.com/ckpt.pth",
            ):
                with (
                    self.subTest(bad_host_url=bad_host_url),
                    self.assertRaises(ValueError),
                ):
                    ls_mod._validate_checkpoint_url(bad_host_url)
                with (
                    self.subTest(bad_hop_url=bad_host_url),
                    self.assertRaises(ValueError),
                ):
                    ls_mod._validate_download_hop(bad_host_url)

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

            # Only a backslash inside the authority splits the host between urllib and
            # WHATWG parsers; redirect hops with one in the path, query, or fragment
            # stay accepted as before.
            for bs_hop_url in (
                "https://cdn.example.org/run\\a/ckpt.pth",
                "https://cdn.example.org/ckpt.pth?sig=a\\b",
                "https://cdn.example.org/ckpt.pth#a\\b",
            ):
                with self.subTest(backslash_hop_url=bs_hop_url):
                    try:
                        accepted_hop = ls_mod._validate_download_hop(bs_hop_url)
                    except ValueError as exc:
                        self.fail(f"redirect hop rejected: {exc}")
                    self.assertEqual(accepted_hop, bs_hop_url)

    def test_image_train_atomic_args_json_and_fifo_safe_append_log(self) -> None:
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

                # 1. _append_log follows a leaf symlink to a regular file (logs on shared
                # storage) and keeps earlier lines; FIFOs (direct or symlinked) fail fast.
                shared_log = pathlib.Path(tmpdir) / "shared_log.txt"
                shared_log.write_text("KEEP_LOG\n", encoding="utf-8")
                log_path = out_dir / "log.txt"
                os.symlink(shared_log, log_path)
                train_mod._append_log(str(out_dir), {"epoch": 0})
                self.assertTrue(log_path.is_symlink())
                self.assertEqual(
                    shared_log.read_text(encoding="utf-8"), 'KEEP_LOG\n{"epoch": 0}\n'
                )
                log_path.unlink()

                # 1b. First append through a pre-created symlink (relative or absolute)
                # whose target file does not yet exist must create the target with umask
                # permissions while preserving the symlink.
                for link_kind in ("relative", "absolute"):
                    for umask, expected in (
                        (0o022, 0o644),
                        (0o002, 0o664),
                        (0o077, 0o600),
                    ):
                        with self.subTest(first_link=link_kind, umask=oct(umask)):
                            link_run = (
                                pathlib.Path(tmpdir) / f"link_{link_kind}_{umask:o}"
                            )
                            (link_run / "logs").mkdir(parents=True)
                            target_abs = link_run / "logs" / "epoch.jsonl"
                            link_src = (
                                pathlib.Path("logs") / "epoch.jsonl"
                                if link_kind == "relative"
                                else target_abs
                            )
                            pre_link = link_run / "log.txt"
                            os.symlink(link_src, pre_link)
                            old_umask = os.umask(umask)
                            try:
                                train_mod._append_log(str(link_run), {"epoch": 1})
                                train_mod._append_log(str(link_run), {"epoch": 2})
                            finally:
                                os.umask(old_umask)
                            self.assertTrue(pre_link.is_symlink())
                            self.assertEqual(
                                target_abs.stat().st_mode & 0o777, expected
                            )
                            lines = [
                                json.loads(ln)["epoch"]
                                for ln in target_abs.read_text(
                                    encoding="utf-8"
                                ).splitlines()
                            ]
                            self.assertEqual(lines, [1, 2])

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

                    # A symlink to a FIFO is rejected the same way.
                    fifo_target = pathlib.Path(tmpdir) / "fifo_target"
                    os.mkfifo(fifo_target)
                    os.symlink(fifo_target, log_path)
                    with self.assertRaises(ValueError):
                        _call_unblocked_fifo(
                            self,
                            fifo_target,
                            lambda: train_mod._append_log(str(out_dir), {"epoch": 0}),
                            unblock_mode=os.O_RDONLY,
                        )
                    log_path.unlink()

                train_mod._append_log(str(out_dir), {"epoch": 1, "loss": 0.25})
                self.assertEqual(
                    json.loads(log_path.read_text(encoding="utf-8").strip()),
                    {"epoch": 1, "loss": 0.25},
                )

                # 2. _write_json_atomic replaces the file a leaf symlink names (keeping the link)
                # and preserves prior valid args.json when serialization fails.
                shared_args = pathlib.Path(tmpdir) / "shared_args.json"
                shared_args.write_text("{}", encoding="utf-8")
                args_path = out_dir / "args.json"
                os.symlink(shared_args, args_path)

                train_mod._write_json_atomic(args_path, {"epochs": 10})
                self.assertTrue(args_path.is_symlink())
                self.assertEqual(
                    json.loads(shared_args.read_text(encoding="utf-8")), {"epochs": 10}
                )

                with self.assertRaises(TypeError):
                    train_mod._write_json_atomic(args_path, {"bad": object()})
                self.assertEqual(
                    json.loads(shared_args.read_text(encoding="utf-8")), {"epochs": 10}
                )
                self.assertEqual(
                    sorted(p.name for p in pathlib.Path(tmpdir).glob(".*.tmp")), []
                )
                args_path.unlink()
                args_path.write_text("{}", encoding="utf-8")
                old_ino = args_path.stat().st_ino
                train_mod._write_json_atomic(args_path, {"a": 3})
                self.assertNotEqual(args_path.stat().st_ino, old_ino)
                args_path.unlink()

                # A regular file or FIFO planted between ENOENT and open("x").
                real_open = open

                def _plant_then_open(
                    plant: Any, file: Any, mode: str = "r", *a: Any, **k: Any
                ) -> Any:
                    if mode == "x":
                        plant(os.fspath(file))
                    return real_open(file, mode, *a, **k)

                race_dir = pathlib.Path(tmpdir) / "race"
                race_dir.mkdir()

                def _plant_regular(path: str) -> None:
                    with real_open(path, "w", encoding="utf-8") as f:
                        f.write("RACE\n")

                with patch.object(
                    train_mod,
                    "open",
                    side_effect=lambda *a, **k: _plant_then_open(
                        _plant_regular, *a, **k
                    ),
                    create=True,
                ):
                    train_mod._append_log(str(race_dir), {"epoch": 0})
                self.assertEqual(
                    (race_dir / "log.txt").read_text(encoding="utf-8"),
                    'RACE\n{"epoch": 0}\n',
                )
                if hasattr(os, "mkfifo"):
                    fifo_race = pathlib.Path(tmpdir) / "race_fifo"
                    fifo_race.mkdir()
                    with (
                        patch.object(
                            train_mod,
                            "open",
                            side_effect=lambda *a, **k: _plant_then_open(
                                os.mkfifo, *a, **k
                            ),
                            create=True,
                        ),
                        self.assertRaises(ValueError),
                    ):
                        _call_unblocked_fifo(
                            self,
                            fifo_race / "log.txt",
                            lambda: train_mod._append_log(str(fifo_race), {"epoch": 0}),
                            unblock_mode=os.O_RDONLY,
                        )

                # 3. Modes follow the umask like open(); existing files keep their modes.
                for umask, expected in ((0o022, 0o644), (0o002, 0o664), (0o077, 0o600)):
                    mode_dir = pathlib.Path(tmpdir) / f"modes_{umask:o}"
                    mode_dir.mkdir()
                    old_umask = os.umask(umask)
                    try:
                        train_mod._append_log(str(mode_dir), {"epoch": 0})
                        train_mod._write_json_atomic(mode_dir / "args.json", {"a": 1})
                    finally:
                        os.umask(old_umask)
                    for created in ("log.txt", "args.json"):
                        with self.subTest(umask=oct(umask), created=created):
                            self.assertEqual(
                                (mode_dir / created).stat().st_mode & 0o777, expected
                            )
                kept = pathlib.Path(tmpdir) / "kept"
                kept.mkdir()
                (kept / "args.json").write_text("{}", encoding="utf-8")
                (kept / "args.json").chmod(0o664)
                (kept / "log.txt").write_text("", encoding="utf-8")
                (kept / "log.txt").chmod(0o664)
                old_umask = os.umask(0o077)
                try:
                    train_mod._write_json_atomic(kept / "args.json", {"a": 2})
                    train_mod._append_log(str(kept), {"epoch": 0})
                finally:
                    os.umask(old_umask)
                for name in ("args.json", "log.txt"):
                    with self.subTest(kept=name):
                        self.assertEqual((kept / name).stat().st_mode & 0o777, 0o664)
        finally:
            for k, prev in prev_stub_mods.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


if __name__ == "__main__":
    unittest.main()
