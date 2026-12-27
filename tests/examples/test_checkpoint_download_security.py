# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import hashlib
import importlib
import io
import os
import pathlib
import socket
import sys
import tempfile
import unittest
import urllib.request
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")


@contextmanager
def _scoped_image_path():
    added = _IMAGE_DIR not in sys.path
    if added:
        sys.path.insert(0, _IMAGE_DIR)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in ("training", "models") or k.startswith(("training.", "models."))
    }
    try:
        for k in list(saved):
            sys.modules.pop(k, None)
        yield
    finally:
        for k in [
            k
            for k in list(sys.modules)
            if k in ("training", "models") or k.startswith(("training.", "models."))
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if added and _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)


def _ddp_load_checkpoint_worker(
    rank: int,
    world_size: int,
    init_file: str,
    cache_dir: str,
    mode: str,
    result_queue: Any,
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
        with _scoped_image_path():
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            buf = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([3.0, 4.0])}}, buf)
            payload = buf.getvalue()
            url = "https://example.org/ddp/checkpoint.pth"

            class _MemResp(io.BytesIO):
                def geturl(self) -> str:
                    return url

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self.close()

            class _OkOpener:
                def open(self, request, timeout=None):
                    return _MemResp(payload)

            class _ErrOpener:
                def open(self, request, timeout=None):
                    raise OSError("simulated network failure")

            if mode in ("ok", "ok_separate_caches"):
                opener: Any = _OkOpener()
            elif mode == "error":
                opener = _ErrOpener()
            else:
                opener = _OkOpener() if rank == 0 else _ErrOpener()

            orig_dl = cd_mod.download_https_checkpoint
            orig_isfile = os.path.isfile
            rank_cache_dir = (
                os.path.join(cache_dir, f"rank{rank}")
                if mode in ("rank1_error", "ok_separate_caches")
                else cache_dir
            )

            def _wrapped_dl(
                u: str,
                *,
                url_validator,
                ip_checker=None,
                model_dir=None,
                opener=opener,
            ):
                return orig_dl(
                    u,
                    url_validator=url_validator,
                    ip_checker=ip_checker,
                    model_dir=rank_cache_dir,
                    opener=opener,
                )

            def _fake_isfile(path: Any) -> bool:
                if (
                    mode in ("rank1_error", "ok_separate_caches")
                    and rank == 1
                    and "rank0" in str(path)
                ):
                    return False
                return orig_isfile(path)

            with (
                patch.object(
                    cd_mod, "download_https_checkpoint", side_effect=_wrapped_dl
                ),
                patch.object(os.path, "isfile", side_effect=_fake_isfile),
            ):
                if mode in ("ok", "ok_separate_caches"):
                    loaded = ls_mod._load_checkpoint(url)
                    w = loaded["model"]["w"].tolist()
                    err = None
                else:
                    w = None
                    try:
                        ls_mod._load_checkpoint(url)
                        err = "unexpected_success"
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"

            # Verify process group remains healthy for subsequent collectives on both ranks.
            probe = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(probe)
            result_queue.put((rank, w, err, int(probe.item())))
    finally:
        dist.destroy_process_group()


class TestCheckpointDownloadSecurity(unittest.TestCase):
    def test_redirect_handler_blocks_downgrade_ssrf_loops_and_closes_fp(self) -> None:
        with _scoped_image_path():
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            for bad_target in (
                "http://example.com/ckpt.pth",
                "https://169.254.169.254/latest/meta-data/",
                "https://127.0.0.1/ckpt.pth",
                "https://localhost./ckpt.pth",
                "file:///etc/passwd",
            ):
                with self.subTest(redirect_target=bad_target):
                    handler = cd_mod.HTTPSOnlyRedirectHandler(
                        url_validator=ls_mod._validate_checkpoint_url
                    )
                    req = urllib.request.Request("https://example.com/start.pth")
                    fp = io.BytesIO()
                    with self.assertRaises(ValueError):
                        handler.redirect_request(req, fp, 302, "Found", {}, bad_target)
                    self.assertTrue(fp.closed)

            loop_handler = cd_mod.HTTPSOnlyRedirectHandler(
                url_validator=ls_mod._validate_checkpoint_url, max_redirects=2
            )
            req = urllib.request.Request("https://example.com/a.pth")
            for _ in range(2):
                req = loop_handler.redirect_request(
                    req, io.BytesIO(), 302, "Found", {}, "https://example.com/b.pth"
                )
            loop_fp = io.BytesIO()
            with self.assertRaises(ValueError):
                loop_handler.redirect_request(
                    req, loop_fp, 302, "Found", {}, "https://example.com/c.pth"
                )
            self.assertTrue(loop_fp.closed)

            # Reusing the same handler on a fresh request starts at redirect count 0.
            fresh_req = urllib.request.Request("https://example.com/fresh.pth")
            redirected = loop_handler.redirect_request(
                fresh_req,
                io.BytesIO(),
                302,
                "Found",
                {},
                "https://example.com/next.pth",
            )
            self.assertEqual(redirected.full_url, "https://example.com/next.pth")

    def test_download_https_checkpoint_sha256_fd_cleanup_and_schema_validation(
        self,
    ) -> None:
        with _scoped_image_path(), tempfile.TemporaryDirectory() as tmpdir:
            ls_mod = importlib.import_module("training.load_and_save")
            cd_mod = importlib.import_module("training.checkpoint_download")

            buf = io.BytesIO()
            torch.save({"model": {"w": torch.ones(2)}}, buf)
            payload = buf.getvalue()
            good_prefix = hashlib.sha256(payload).hexdigest()[:8]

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
                    self.timeouts: list[object] = []

                def open(self, request, timeout=None):
                    self.timeouts.append(timeout)
                    return _FakeResp(self._data, self._final_url)

            ok_url = (
                f"https://example.com/ckpt-sha256-{good_prefix}.pth"
                if good_prefix.isdigit()
                else f"https://example.com/ckpt-{good_prefix}.pth"
            )
            ok_opener = _FakeOpener(payload, ok_url)
            cached = cd_mod.download_https_checkpoint(
                ok_url,
                url_validator=ls_mod._validate_checkpoint_url,
                model_dir=tmpdir,
                opener=ok_opener,
            )
            self.assertEqual(
                ok_opener.timeouts, [cd_mod.CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS]
            )
            self.assertTrue(cached.is_file())
            # Hash-pinned URL hits cache on second call without re-downloading.
            cached_again = cd_mod.download_https_checkpoint(
                ok_url,
                url_validator=ls_mod._validate_checkpoint_url,
                model_dir=tmpdir,
                opener=ok_opener,
            )
            self.assertEqual(cached_again, cached)
            self.assertEqual(len(ok_opener.timeouts), 1)
            loaded = torch.load(cached, map_location="cpu", weights_only=True)
            torch.testing.assert_close(
                loaded["model"]["w"], torch.ones(2), rtol=0.0, atol=0.0
            )

            # Epoch-numbered filenames like checkpoint-899.pth must NOT be treated as hash-pinned.
            epoch_url = "https://example.com/run/checkpoint-899.pth"
            try:
                epoch_path = cd_mod.download_https_checkpoint(
                    epoch_url,
                    url_validator=ls_mod._validate_checkpoint_url,
                    model_dir=tmpdir,
                    opener=_FakeOpener(payload, epoch_url),
                )
            except RuntimeError as exc:
                self.fail(f"checkpoint-899.pth treated as hash-pinned: {exc}")
            self.assertTrue(epoch_path.is_file())

            # Bad SHA256 prefix (both hex `-deadbeef.` and explicit `-sha256-00000000.`)
            # must fail loud and leave no cached file behind.
            bad_hex_url = (
                "https://example.com/ckpt-cafebabe.pth"
                if good_prefix == "deadbeef"
                else "https://example.com/ckpt-deadbeef.pth"
            )
            bad_explicit_url = (
                "https://example.com/ckpt-sha256-11111111.pth"
                if good_prefix == "00000000"
                else "https://example.com/ckpt-sha256-00000000.pth"
            )
            for bad_hash_url in (bad_hex_url, bad_explicit_url):
                bad_opener = _FakeOpener(payload, bad_hash_url)
                with self.subTest(bad_hash_url=bad_hash_url), self.assertRaises(
                    RuntimeError
                ):
                    cd_mod.download_https_checkpoint(
                        bad_hash_url,
                        url_validator=ls_mod._validate_checkpoint_url,
                        model_dir=tmpdir,
                        opener=bad_opener,
                    )
                self.assertFalse(
                    (pathlib.Path(tmpdir) / os.path.basename(bad_hash_url)).exists()
                )

            # Final URL downgrade or empty final URL rejected cleanly.
            for bad_final in ("http://example.com/downgrade.pth", ""):
                downgrade_opener = _FakeOpener(payload, bad_final)
                with self.assertRaises(ValueError):
                    cd_mod.download_https_checkpoint(
                        "https://example.com/downgrade.pth",
                        url_validator=ls_mod._validate_checkpoint_url,
                        model_dir=tmpdir,
                        opener=downgrade_opener,
                    )
                self.assertFalse((pathlib.Path(tmpdir) / "downgrade.pth").exists())

            # Failing opener.open() leaks zero FDs and leaves zero .partial files.
            class _FailingOpener:
                def open(self, request, timeout=None):
                    raise ValueError("blocked redirect")

            fd_dir = pathlib.Path("/proc/self/fd")
            fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None
            for i in range(5):
                with self.assertRaises(ValueError):
                    cd_mod.download_https_checkpoint(
                        f"https://example.com/fail-{i}.pth",
                        url_validator=ls_mod._validate_checkpoint_url,
                        model_dir=tmpdir,
                        opener=_FailingOpener(),
                    )
            self.assertEqual(list(pathlib.Path(tmpdir).glob("*.partial")), [])
            if fds_before is not None:
                self.assertEqual(len(list(fd_dir.iterdir())), fds_before)

            # Distinct URLs sharing a basename (e.g. .../A/checkpoint.pth vs .../B/checkpoint.pth)
            # use separate URL-keyed paths, and unhashed URLs always fetch fresh content
            # (so A -> B -> A makes 3 requests and same-URL updates are never stale).
            buf_a = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([1.0, 2.0])}, "epoch": 0}, buf_a)
            buf_b = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([9.0, 8.0])}, "epoch": 1}, buf_b)
            url_a = "https://example.org/A/checkpoint.pth"
            url_b = "https://example.org/B/checkpoint.pth"
            payloads = {url_a: buf_a.getvalue(), url_b: buf_b.getvalue()}

            class _RoutingOpener:
                def __init__(self) -> None:
                    self.requested: list[str] = []

                def open(self, request, timeout=None):
                    self.requested.append(request.full_url)
                    return _FakeResp(payloads[request.full_url], request.full_url)

            routing_opener = _RoutingOpener()
            path_a1 = cd_mod.download_https_checkpoint(
                url_a,
                url_validator=ls_mod._validate_checkpoint_url,
                model_dir=tmpdir,
                opener=routing_opener,
            )
            path_b = cd_mod.download_https_checkpoint(
                url_b,
                url_validator=ls_mod._validate_checkpoint_url,
                model_dir=tmpdir,
                opener=routing_opener,
            )
            # Replace server content at url_a (simulating epoch 0 -> epoch 1 save) and re-fetch.
            buf_a_v2 = io.BytesIO()
            torch.save({"model": {"w": torch.tensor([5.0, 6.0])}, "epoch": 2}, buf_a_v2)
            payloads[url_a] = buf_a_v2.getvalue()
            path_a2 = cd_mod.download_https_checkpoint(
                url_a,
                url_validator=ls_mod._validate_checkpoint_url,
                model_dir=tmpdir,
                opener=routing_opener,
            )
            self.assertEqual(routing_opener.requested, [url_a, url_b, url_a])
            self.assertNotEqual(path_a1, path_b)
            self.assertEqual(path_a1, path_a2)
            torch.testing.assert_close(
                torch.load(path_b, map_location="cpu", weights_only=True)["model"]["w"],
                torch.tensor([9.0, 8.0]),
                rtol=0.0,
                atol=0.0,
            )
            loaded_a2 = torch.load(path_a2, map_location="cpu", weights_only=True)
            self.assertEqual(loaded_a2["epoch"], 2)
            torch.testing.assert_close(
                loaded_a2["model"]["w"],
                torch.tensor([5.0, 6.0]),
                rtol=0.0,
                atol=0.0,
            )

            # Percent-encoded path traversal in filename must be rejected BEFORE opening.
            class _MustNotOpen:
                def open(self, request, timeout=None):
                    raise AssertionError(f"unexpected download of {request.full_url}")

            for traversal_url in (
                "https://example.com/a/%2e%2e/evil.pth",
                "https://example.com/a/..%5cevil.pth",
                "https://example.com/a/ckpt%00.pth",
            ):
                with self.subTest(traversal_url=traversal_url), self.assertRaises(
                    ValueError
                ):
                    cd_mod.download_https_checkpoint(
                        traversal_url,
                        url_validator=ls_mod._validate_checkpoint_url,
                        model_dir=tmpdir,
                        opener=_MustNotOpen(),
                    )

            # save_model must strip query-string tokens and fragments from persisted args.resume (EX-10).
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(167)
                save_lin = torch.nn.Linear(1, 1)
            secret_url = (
                "https://example.org/run1/ckpt.pth?X-Amz-Signature=SECRET123#tok"
            )
            ls_mod.save_model(
                args=argparse.Namespace(resume=secret_url, output_dir=tmpdir),
                epoch=0,
                model=None,
                model_without_ddp=save_lin,
                optimizer=None,
                lr_schedule=None,
            )
            saved_ckpt = torch.load(
                pathlib.Path(tmpdir) / "checkpoint.pth",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(
                saved_ckpt["args"]["resume"], "https://example.org/run1/ckpt.pth"
            )
            self.assertNotIn("SECRET123", str(saved_ckpt["args"]))

            # Validation errors from both _validate_checkpoint_url and _validate_download_hop
            # must never leak query tokens or userinfo passwords (EX-10).
            for leaky_url in (
                "http://example.org/run/checkpoint.pth?X-Amz-Signature=SECRET123",
                "ftp://user:SECRETPW@example.org/run/checkpoint.pth",
                "s3://bucket/run/checkpoint.pth?X-Amz-Signature=SECRET123",
                "https://user:SECRETPW@example.org/run/checkpoint.pth?X-Amz-Signature=SECRET123",
                "https://example.org/run/check point.pth?X-Amz-Signature=SECRET123",
                "https://example.org:notaport/run/checkpoint.pth?X-Amz-Signature=SECRET123",
                "https:///run/checkpoint.pth?X-Amz-Signature=SECRET123",
            ):
                for validate in (
                    ls_mod._validate_checkpoint_url,
                    ls_mod._validate_download_hop,
                ):
                    with self.subTest(leaky_url=leaky_url, validator=validate.__name__):
                        with self.assertRaises(ValueError) as err_ctx:
                            validate(leaky_url)
                        msg = str(err_ctx.exception)
                        self.assertNotIn("SECRET123", msg)
                        self.assertNotIn("SECRETPW", msg)

            # Non-HTTP redirect target (e.g. s3:// with query token) must raise a
            # redacted ValueError before urllib's own HTTPError prints the raw Location.
            s3_handler = cd_mod.HTTPSOnlyRedirectHandler(
                url_validator=ls_mod._validate_download_hop
            )
            s3_req = urllib.request.Request("https://hub.example.org/ckpt.pth")
            s3_fp = io.BytesIO()
            with self.assertRaises(ValueError) as s3_ctx:
                s3_handler.http_error_302(
                    s3_req,
                    s3_fp,
                    302,
                    "Found",
                    {"location": "s3://bucket/obj?X-Amz-Signature=SIGSECRET"},
                )
            self.assertTrue(s3_fp.closed)
            self.assertNotIn("SIGSECRET", str(s3_ctx.exception))

            # Post-connect peer IP check rejects connections resolving to loopback (e.g. localhost4)
            # before TLS or request bytes are ever sent, including when tunneling via HTTPS proxy.
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            try:
                peer_cls: Any = cd_mod._PeerCheckedHTTPSConnection

                class _CheckedConn(peer_cls):
                    _ip_checker = staticmethod(ls_mod._is_disallowed_ip)

                conn = _CheckedConn("127.0.0.1", port)
                with self.assertRaises(ValueError):
                    conn._checked_create_connection(("127.0.0.1", port), timeout=2)

                class _FakePrivateSock:
                    def __init__(self) -> None:
                        self.closed = False

                    def getpeername(self):
                        return ("10.0.0.5", 443)

                    def close(self) -> None:
                        self.closed = True

                # Tunneled proxy connection checks _tunnel_host resolution before CONNECT.
                proxy_conn = _CheckedConn("proxy.local", 8080)
                proxy_conn.set_tunnel("localhost4", 443)
                fake_proxy_sock = _FakePrivateSock()
                with (
                    patch.object(
                        socket, "create_connection", return_value=fake_proxy_sock
                    ),
                    patch.object(
                        socket,
                        "getaddrinfo",
                        return_value=[
                            (
                                socket.AF_INET,
                                socket.SOCK_STREAM,
                                6,
                                "",
                                ("127.0.0.1", 443),
                            )
                        ],
                    ),
                    self.assertRaises(ValueError),
                ):
                    proxy_conn._checked_create_connection(("proxy.local", 8080))
                self.assertTrue(fake_proxy_sock.closed)

                fake_priv = _FakePrivateSock()
                with (
                    patch.object(
                        socket,
                        "getaddrinfo",
                        return_value=[
                            (
                                socket.AF_INET,
                                socket.SOCK_STREAM,
                                6,
                                "",
                                ("10.0.0.5", 443),
                            )
                        ],
                    ),
                    patch.object(socket, "create_connection", return_value=fake_priv),
                ):
                    res_sock = conn._checked_create_connection(("private.local", 443))
                self.assertIs(res_sock, fake_priv)
                self.assertFalse(fake_priv.closed)
            finally:
                srv.close()

            # load_model must validate schema & epoch BEFORE mutating model weights,
            # optimizer state, or args.start_epoch.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(166)
                live_model = torch.nn.Linear(2, 1, bias=False)
                src_model = torch.nn.Linear(2, 1, bias=False)
            with torch.no_grad():
                live_model.weight.fill_(1.0)
                src_model.weight.fill_(4.0)
            for idx, bad_payload in enumerate(([1, 2, 3], {"other": 1})):
                bad_schema_path = pathlib.Path(tmpdir) / f"bad_schema_{idx}.pth"
                torch.save(bad_payload, bad_schema_path)
                with self.subTest(
                    bad_schema=type(bad_payload).__name__
                ), self.assertRaises(ValueError):
                    ls_mod.load_model(
                        SimpleNamespace(resume=str(bad_schema_path), eval_only=True),
                        live_model,
                    )
                torch.testing.assert_close(
                    live_model.weight.detach(),
                    torch.ones(1, 2),
                    rtol=0.0,
                    atol=0.0,
                )

            src_opt = torch.optim.SGD(src_model.parameters(), lr=0.5, momentum=0.9)
            for bad_epoch in ("7", 7.0, True):
                bad_epoch_path = (
                    pathlib.Path(tmpdir) / f"bad_epoch_{type(bad_epoch).__name__}.pth"
                )
                torch.save(
                    {
                        "model": src_model.state_dict(),
                        "optimizer": src_opt.state_dict(),
                        "epoch": bad_epoch,
                    },
                    bad_epoch_path,
                )
                live_opt = torch.optim.SGD(
                    live_model.parameters(), lr=0.1, momentum=0.5
                )
                live_args = SimpleNamespace(
                    resume=str(bad_epoch_path), eval_only=False, start_epoch=3
                )
                with self.subTest(bad_epoch=bad_epoch), self.assertRaises(ValueError):
                    ls_mod.load_model(live_args, live_model, optimizer=live_opt)
                torch.testing.assert_close(
                    live_model.weight.detach(),
                    torch.ones(1, 2),
                    rtol=0.0,
                    atol=0.0,
                )
                self.assertEqual(live_opt.param_groups[0]["lr"], 0.1)
                self.assertEqual(live_args.start_epoch, 3)

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "Requires PyTorch Gloo distributed backend",
    )
    def test_ddp_checkpoint_download_synchronizes_success_and_failure_cleanly(
        self,
    ) -> None:
        ctx = mp.get_context("spawn")
        for mode in ("ok", "ok_separate_caches", "error", "rank1_error"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmpdir:
                init_file = str(pathlib.Path(tmpdir) / "ddp_init")
                cache_dir = str(pathlib.Path(tmpdir) / "cache")
                q: Any = ctx.Queue()
                procs = [
                    ctx.Process(
                        target=_ddp_load_checkpoint_worker,
                        args=(rank, 2, init_file, cache_dir, mode, q),
                    )
                    for rank in range(2)
                ]
                try:
                    for p in procs:
                        p.start()
                    for p in procs:
                        p.join(timeout=60)
                        self.assertEqual(
                            p.exitcode,
                            0,
                            f"DDP worker failed or timed out (mode={mode}, exitcode={p.exitcode})",
                        )
                    results = sorted([q.get(timeout=15), q.get(timeout=15)])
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
                self.assertEqual([r[0] for r in results], [0, 1])
                # Both ranks completed the subsequent dist.all_reduce(1 + 2 == 3).
                self.assertEqual([r[3] for r in results], [3, 3])
                if mode in ("ok", "ok_separate_caches"):
                    self.assertEqual(results[0][1], [3.0, 4.0])
                    self.assertEqual(results[1][1], [3.0, 4.0])
                    self.assertEqual([r[2] for r in results], [None, None])
                elif mode == "error":
                    self.assertIn("OSError", str(results[0][2]))
                    self.assertIn("RuntimeError", str(results[1][2]))
                    self.assertIn("simulated network failure", str(results[1][2]))
                else:
                    # Non-shared cache: rank 1 failure must fail rank 0 too before returning.
                    self.assertIn("RuntimeError", str(results[0][2]))
                    self.assertIn("simulated network failure", str(results[0][2]))
                    self.assertIn("OSError", str(results[1][2]))


if __name__ == "__main__":
    unittest.main()
