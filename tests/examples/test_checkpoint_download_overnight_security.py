# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import base64
import email.message
import errno
import hashlib
import importlib
import io
import os
import pathlib
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import urllib.response
from typing import Any, Optional
from unittest.mock import patch

if __package__:
    from .test_examples_security import _IMAGE_DIR, _scoped_sys_path
else:
    from test_examples_security import (  # type: ignore[import-not-found, no-redef]
        _IMAGE_DIR,
        _scoped_sys_path,
    )


def _make_redirect_response(
    url: str, code: int, msg: str, location: Optional[str] = None
) -> tuple[urllib.response.addinfourl, list[Optional[int]]]:
    read_calls: list[Optional[int]] = []

    class _TrackingBytesIO(io.BytesIO):
        def read(self, size: Optional[int] = -1) -> bytes:
            read_calls.append(size)
            return super().read(size)

    hdrs = email.message.Message()
    if location is not None:
        hdrs["Location"] = location
    resp = urllib.response.addinfourl(
        _TrackingBytesIO(b"redirect body"), hdrs, url, code
    )
    setattr(resp, "msg", msg)
    return resp, read_calls


class TestCheckpointDownloadOvernightSecurity(unittest.TestCase):
    def test_redirect_strips_proxy_auth_headers_avoids_unbounded_read_and_honors_max_redirects(
        self,
    ) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            # 1. Strip Proxy-Authorization, Authorization, and Cookie across redirects
            # (prevents HTTPS_PROXY credentials leaking to a NO_PROXY origin server).
            handler = cd_mod.HTTPSOnlyRedirectHandler(
                url_validator=ls_mod._validate_download_hop, max_redirects=5
            )
            proxy_auth_val = "Basic " + base64.b64encode(
                b"proxy-user:proxy-pass"
            ).decode("ascii")
            unred_proxy_val = "Basic " + base64.b64encode(b"unred:pass").decode("ascii")
            req = urllib.request.Request(
                "https://hub.example.org/ckpt.pth",
                headers={
                    "User-Agent": "flow_matching",
                    "Proxy-authorization": proxy_auth_val,
                    "Authorization": "Bearer TOPSECRET",
                    "Cookie": "session=TOPSECRET",
                },
            )
            req.timeout = 5  # type: ignore[attr-defined]
            req.add_unredirected_header("Proxy-Authorization", unred_proxy_val)
            fp, read_calls = _make_redirect_response(
                req.full_url,
                302,
                "Found",
                location="https://cdn.noproxy.example.org/ckpt.pth",
            )
            captured: list[urllib.request.Request] = []

            class _FakeParent:
                def open(self, new_req: urllib.request.Request, timeout: Any = None):
                    captured.append(new_req)
                    return io.BytesIO(b"ok")

            handler.parent = _FakeParent()
            handler.http_error_302(req, fp, 302, "Found", fp.headers)
            self.assertTrue(fp.closed)
            # Must NOT call unbounded fp.read() (-1) on redirect bodies.
            self.assertEqual(read_calls, [])
            self.assertEqual(len(captured), 1)
            next_req = captured[0]
            all_hdr_keys = {k.lower() for k, _ in next_req.header_items()}
            self.assertNotIn("proxy-authorization", all_hdr_keys)
            self.assertNotIn("authorization", all_hdr_keys)
            self.assertNotIn("cookie", all_hdr_keys)

            # 1b. HTTP 308 Permanent Redirect must work on Python 3.10 (where stdlib
            # HTTPRedirectHandler.redirect_request rejects code 308 with HTTPError),
            # and any HTTPError raised inside redirect_request must redact query secrets.
            seen_codes: list[int] = []
            real_super_redirect = urllib.request.HTTPRedirectHandler.redirect_request

            def _py310_super_redirect(
                self_h: Any,
                r: urllib.request.Request,
                r_fp: Any,
                code: int,
                msg: str,
                hdrs: Any,
                newurl: str,
            ) -> Any:
                seen_codes.append(code)
                if code == 308:
                    raise urllib.error.HTTPError(r.full_url, code, msg, hdrs, r_fp)
                return real_super_redirect(self_h, r, r_fp, code, msg, hdrs, newurl)

            req_308 = urllib.request.Request(
                "https://hub.example.org/a?token=SECRET_308"
            )
            fp_308, _ = _make_redirect_response(
                req_308.full_url,
                308,
                "Permanent Redirect",
                location="https://cdn.example.org/b?sig=SECRET_SIG",
            )
            captured.clear()
            with patch.object(
                urllib.request.HTTPRedirectHandler,
                "redirect_request",
                _py310_super_redirect,
            ):
                try:
                    handler.http_error_308(
                        req_308, fp_308, 308, "Permanent Redirect", fp_308.headers
                    )
                except urllib.error.HTTPError as exc:
                    self.fail(f"HTTP 308 GET redirect was not followed: {exc}")
            self.assertTrue(fp_308.closed)
            self.assertEqual(seen_codes, [307])
            self.assertEqual(len(captured), 1)
            self.assertEqual(
                captured[0].full_url, "https://cdn.example.org/b?sig=SECRET_SIG"
            )
            self.assertEqual(captured[0].get_method(), "GET")

            # HEAD method must be preserved across 307 and 308 redirects (not downgraded to GET).
            for head_code, head_msg in (
                (307, "Temporary Redirect"),
                (308, "Permanent Redirect"),
            ):
                head_req = urllib.request.Request(
                    "https://hub.example.org/a?token=SECRET_HEAD", method="HEAD"
                )
                head_fp, _ = _make_redirect_response(
                    head_req.full_url,
                    head_code,
                    head_msg,
                    location="https://cdn.example.org/b?sig=SECRET_SIG",
                )
                captured.clear()
                handler.http_error_308(
                    head_req, head_fp, head_code, head_msg, head_fp.headers
                )
                self.assertTrue(head_fp.closed)
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0].get_method(), "HEAD")

            # HTTPError raised by super().redirect_request (POST 307/308) must preserve
            # the original status code, redact exc.url / exc.filename, and close exc & fp.
            for post_code, post_msg in (
                (307, "Temporary Redirect"),
                (308, "Permanent Redirect"),
            ):
                post_req = urllib.request.Request(
                    "https://hub.example.org/upload?token=POST_SECRET_99",
                    data=b"payload",
                    method="POST",
                )
                post_fp, _ = _make_redirect_response(
                    post_req.full_url,
                    post_code,
                    post_msg,
                    location="https://cdn.example.org/upload?sig=SIG_SECRET",
                )
                with self.assertRaises(urllib.error.HTTPError) as post_exc:
                    handler.http_error_308(
                        post_req, post_fp, post_code, post_msg, post_fp.headers
                    )
                self.assertEqual(post_exc.exception.code, post_code)
                self.assertTrue(post_fp.closed)
                self.assertTrue(post_exc.exception.closed)
                self.assertNotIn("POST_SECRET_99", str(post_exc.exception.url))
                self.assertNotIn("POST_SECRET_99", str(post_exc.exception.filename))
                self.assertNotIn(
                    "POST_SECRET_99", str(getattr(post_exc.exception.fp, "url"))
                )

            # Direct redirect_request with fp=None also closes the HTTPError stream.
            with self.assertRaises(urllib.error.HTTPError) as none_fp_exc:
                handler.redirect_request(
                    post_req,
                    None,
                    308,
                    "Permanent Redirect",
                    post_fp.headers,
                    "https://cdn.example.org/upload?sig=SIG_SECRET",
                )
            self.assertEqual(none_fp_exc.exception.code, 308)
            self.assertTrue(none_fp_exc.exception.closed)
            self.assertNotIn("POST_SECRET_99", str(none_fp_exc.exception.url))

            # HTTPError.__init__ up to Python 3.10.10 skips the addinfourl base when fp is
            # None (.url, .closed and .close() then raise KeyError): emulate it on every
            # version so both empty-stream fallbacks stay covered.
            class _LegacyHTTPError(urllib.error.HTTPError):
                def __init__(
                    self, url: str, code: int, msg: str, hdrs: Any, fp: Any
                ) -> None:
                    self.code = code
                    self.msg = msg
                    self.hdrs = hdrs
                    self.fp = fp
                    self.filename = url
                    if fp is not None:
                        urllib.response.addinfourl.__init__(self, fp, hdrs, url, code)

            def _raised(fn: Any) -> BaseException:
                try:
                    fn()
                except Exception as exc:  # the type is checked by the caller
                    return exc
                self.fail("no exception was raised")

            legacy_fp, _ = _make_redirect_response(
                "https://cdn.example.org/ckpt.pth?X-Amz-Signature=MISS_SECRET",
                302,
                "Found",
                location=None,
            )
            with (
                patch.object(urllib.request, "HTTPError", _LegacyHTTPError),
                patch.object(urllib.error, "HTTPError", _LegacyHTTPError),
            ):
                legacy_cases = (
                    (
                        "redirect_request_fp_none",
                        _raised(
                            lambda: handler.redirect_request(
                                post_req,
                                None,
                                308,
                                "Permanent Redirect",
                                post_fp.headers,
                                "https://cdn.example.org/upload?sig=SIG_SECRET",
                            )
                        ),
                    ),
                    (
                        "missing_location",
                        _raised(
                            lambda: handler.http_error_302(
                                urllib.request.Request(
                                    "https://cdn.example.org/ckpt.pth?X-Amz-Signature=MISS_SECRET"
                                ),
                                legacy_fp,
                                302,
                                "Found",
                                legacy_fp.headers,
                            )
                        ),
                    ),
                )
            for legacy_name, legacy_exc in legacy_cases:
                with self.subTest(legacy_http_error=legacy_name):
                    self.assertIsInstance(legacy_exc, _LegacyHTTPError)
                    self.assertIn("file", vars(legacy_exc))
                    self.assertTrue(getattr(legacy_exc, "closed"))
                    self.assertNotIn("SECRET", str(getattr(legacy_exc, "url")))

            # 2. Enforce exact max_redirects via redacted ValueError even on repeated
            # URLs (5 hops must raise ValueError, not HTTPError from max_repeats=4,
            # and max_redirects=12 must allow 12 hops rather than stopping at 10).
            rep_handler = cd_mod.HTTPSOnlyRedirectHandler(
                url_validator=ls_mod._validate_download_hop, max_redirects=5
            )
            hop_seen = 0

            class _RepeatParent:
                def open(self, r: urllib.request.Request, timeout: Any = None):
                    nonlocal hop_seen
                    hop_seen += 1
                    r_fp, _ = _make_redirect_response(
                        r.full_url,
                        302,
                        "Found",
                        location="https://cdn.example.org/ckpt.pth?X-Amz-Signature=SIGNED_SECRET",
                    )
                    return rep_handler.http_error_302(
                        r, r_fp, 302, "Found", r_fp.headers
                    )

            rep_handler.parent = _RepeatParent()
            init_fp, _ = _make_redirect_response(
                "https://cdn.example.org/ckpt.pth?X-Amz-Signature=SIGNED_SECRET",
                302,
                "Found",
                location="https://cdn.example.org/ckpt.pth?X-Amz-Signature=SIGNED_SECRET",
            )
            with self.assertRaises(ValueError) as rep_ctx:
                rep_handler.http_error_302(
                    urllib.request.Request("https://hub.example.org/ckpt.pth"),
                    init_fp,
                    302,
                    "Found",
                    init_fp.headers,
                )
            self.assertEqual(hop_seen, 5)
            self.assertNotIn("SIGNED_SECRET", str(rep_ctx.exception))

            high_handler = cd_mod.HTTPSOnlyRedirectHandler(
                url_validator=ls_mod._validate_download_hop, max_redirects=12
            )
            high_hops = 0

            class _ChainParent:
                def open(self, r: urllib.request.Request, timeout: Any = None):
                    nonlocal high_hops
                    high_hops += 1
                    if high_hops == 12:
                        return "DONE"
                    c_fp, _ = _make_redirect_response(
                        r.full_url,
                        302,
                        "Found",
                        location=f"https://cdn.example.org/hop-{high_hops}.pth",
                    )
                    return high_handler.http_error_302(
                        r, c_fp, 302, "Found", c_fp.headers
                    )

            high_handler.parent = _ChainParent()
            h0_fp, _ = _make_redirect_response(
                "https://hub.example.org/ckpt.pth",
                302,
                "Found",
                location="https://cdn.example.org/hop-0.pth",
            )
            self.assertEqual(
                high_handler.http_error_302(
                    urllib.request.Request("https://hub.example.org/ckpt.pth"),
                    h0_fp,
                    302,
                    "Found",
                    h0_fp.headers,
                ),
                "DONE",
            )
            self.assertEqual(high_hops, 12)

            # 3. Missing Location header preserves HTTPMessage and redacts HTTPError.url.
            missing_fp, _ = _make_redirect_response(
                "https://cdn.example.org/ckpt.pth?X-Amz-Signature=MISS_SECRET",
                302,
                "Found",
                location=None,
            )
            with self.assertRaises(urllib.error.HTTPError) as miss_ctx:
                handler.http_error_302(
                    urllib.request.Request(
                        "https://cdn.example.org/ckpt.pth?X-Amz-Signature=MISS_SECRET"
                    ),
                    missing_fp,
                    302,
                    "Found",
                    missing_fp.headers,
                )
            self.assertTrue(missing_fp.closed)
            self.assertIsInstance(miss_ctx.exception.headers, email.message.Message)
            self.assertNotIn("MISS_SECRET", str(miss_ctx.exception.url))

    def test_preconnect_dns_blocks_tcp_ssrf_and_idna_proxy_bypass(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("training", "models")):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            peer_cls: Any = cd_mod._PeerCheckedHTTPSConnection

            class _CheckedConn(peer_cls):
                _ip_checker = staticmethod(ls_mod._is_disallowed_ip)

            # Multi-record DNS containing a disallowed IP must fail BEFORE any TCP connect()!
            connect_calls: list[Any] = []

            def _record_connect(addr, *a, **kw):
                connect_calls.append(addr)
                raise AssertionError(
                    "socket.create_connection must not run for disallowed IP"
                )

            conn = _CheckedConn("scan.attacker.example", 443)
            with (
                patch.object(
                    socket,
                    "getaddrinfo",
                    return_value=[
                        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
                        (
                            socket.AF_INET,
                            socket.SOCK_STREAM,
                            6,
                            "",
                            ("93.184.216.34", 443),
                        ),
                    ],
                ),
                patch.object(socket, "create_connection", side_effect=_record_connect),
                self.assertRaises(ValueError),
            ):
                conn._checked_create_connection(("scan.attacker.example", 443))
            self.assertEqual(connect_calls, [])

            # Transient getaddrinfo failure (e.g. SERVFAIL) must fail closed without
            # falling back to an unchecked second lookup inside socket.create_connection.
            with (
                patch.object(
                    socket,
                    "getaddrinfo",
                    side_effect=socket.gaierror(socket.EAI_AGAIN, "temporary failure"),
                ),
                patch.object(socket, "create_connection", side_effect=_record_connect),
                self.assertRaises(socket.gaierror),
            ):
                conn._checked_create_connection(("rebind.attacker.example", 443))
            self.assertEqual(connect_calls, [])

            # Validated DNS must connect directly to the validated IP literal (preventing
            # DNS rebinding between pre-check and connect).
            class _FakePublicSock:
                def __init__(self) -> None:
                    self.closed = False

                def getpeername(self):
                    return ("93.184.216.34", 443)

                def close(self) -> None:
                    self.closed = True

            fake_pub = _FakePublicSock()
            connected_addrs: list[Any] = []

            def _ok_connect(addr, *a, **kw):
                connected_addrs.append(addr)
                return fake_pub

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
                            ("93.184.216.34", 443),
                        )
                    ],
                ),
                patch.object(socket, "create_connection", side_effect=_ok_connect),
            ):
                res = conn._checked_create_connection(("public.example.org", 443))
            self.assertIs(res, fake_pub)
            self.assertEqual(connected_addrs, [("93.184.216.34", 443)])

            # Post-connect peer check must still reject and close a socket whose connected
            # peer is disallowed even when DNS returned a public address.
            class _FakeLoopbackPeerSock(_FakePublicSock):
                def getpeername(self):
                    return ("127.0.0.1", 443)

            loop_sock = _FakeLoopbackPeerSock()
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
                            ("93.184.216.34", 443),
                        )
                    ],
                ),
                patch.object(socket, "create_connection", return_value=loop_sock),
                self.assertRaises(ValueError),
            ):
                conn._checked_create_connection(("public.example.org", 443))
            self.assertTrue(loop_sock.closed)

            # Proxy tunnel check rejects non-ASCII IDNA hostnames resolving to disallowed IPs
            # and closes the proxy socket cleanly.
            proxy_conn = _CheckedConn("proxy.local", 8080)
            proxy_conn.set_tunnel("münchen.example", 443)
            proxy_sock = _FakePublicSock()
            looked_up: list[str] = []

            def _cpython_like_gai(h: str, p: Any, *a: Any, **kw: Any):
                # socket.getaddrinfo IDNA-encodes str hosts before the resolver sees them.
                looked_up.append(h.encode("idna").decode("ascii"))
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))]

            with (
                patch.object(socket, "create_connection", return_value=proxy_sock),
                patch.object(socket, "getaddrinfo", side_effect=_cpython_like_gai),
                self.assertRaises(ValueError),
            ):
                proxy_conn._checked_create_connection(("proxy.local", 8080))
            self.assertEqual(looked_up, ["xn--mnchen-3ya.example"])
            self.assertTrue(proxy_sock.closed)

            # Invalid IDNA hostnames fail loud with ValueError.
            with self.assertRaises(ValueError):
                cd_mod._idna_ascii_host("a" * 64 + "ü.example")

    def test_cached_symlink_fifo_rejection_httperror_redaction_and_nfkc_scheme_userinfo(
        self,
    ) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            class _MemResp(io.BytesIO):
                def __init__(self, body: bytes, final_url: str) -> None:
                    super().__init__(body)
                    self._final_url = final_url

                def geturl(self) -> str:
                    return self._final_url

                def __enter__(self) -> "_MemResp":
                    return self

                def __exit__(self, *exc: Any) -> None:
                    self.close()

            class _MemOpener:
                def __init__(self, body: bytes, final_url: str) -> None:
                    self._body = body
                    self._final_url = final_url

                def open(self, req: Any, timeout: Any = None) -> _MemResp:
                    return _MemResp(self._body, self._final_url)

            # 1. Leaf symlink at cached_file is treated as a cache miss (never read or
            # hashed): a wrong download raises RuntimeError without leaking the symlink
            # target's SHA-256, and a valid download atomically replaces the link itself
            # (self-repairing stale or dangling links without modifying the target).
            secret_target = pathlib.Path(tmpdir) / "outside_secret.txt"
            secret_target.write_bytes(b"SECRET_LOCAL_FILE_CONTENT")
            secret_sha = hashlib.sha256(secret_target.read_bytes()).hexdigest()

            bad_pin_url = f"https://example.org/run/ckpt-sha256-{'0' * 64}.pth"
            bad_pin_dir = (
                pathlib.Path(tmpdir)
                / hashlib.sha256(bad_pin_url.encode("utf-8")).hexdigest()[:16]
            )
            bad_pin_dir.mkdir(parents=True, exist_ok=True)
            bad_cached_link = bad_pin_dir / f"ckpt-sha256-{'0' * 64}.pth"
            os.symlink(secret_target, bad_cached_link)

            with self.assertRaises(RuntimeError) as sym_ctx:
                cd_mod.download_https_checkpoint(
                    bad_pin_url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_MemOpener(b"wrong-download-bytes", bad_pin_url),
                )
            self.assertNotIn(secret_sha[:8], str(sym_ctx.exception))
            self.assertEqual(secret_target.read_bytes(), b"SECRET_LOCAL_FILE_CONTENT")

            good_bytes = b"VERIFIED_CHECKPOINT_PAYLOAD"
            good_prefix = hashlib.sha256(good_bytes).hexdigest()[:12]
            for link_case, link_target in (
                ("dangling", pathlib.Path(tmpdir) / "missing_target.pth"),
                ("live_target", secret_target),
            ):
                with self.subTest(link_case=link_case):
                    ok_url = (
                        f"https://example.org/{link_case}/ckpt-sha256-{good_prefix}.pth"
                    )
                    ok_dir = (
                        pathlib.Path(tmpdir)
                        / hashlib.sha256(ok_url.encode("utf-8")).hexdigest()[:16]
                    )
                    ok_dir.mkdir(parents=True, exist_ok=True)
                    ok_link = ok_dir / f"ckpt-sha256-{good_prefix}.pth"
                    os.symlink(link_target, ok_link)
                    repaired = cd_mod.download_https_checkpoint(
                        ok_url,
                        url_validator=ls_mod._validate_download_hop,
                        model_dir=tmpdir,
                        opener=_MemOpener(good_bytes, ok_url),
                    )
                    self.assertFalse(repaired.is_symlink())
                    self.assertEqual(repaired.read_bytes(), good_bytes)
                    self.assertEqual(
                        secret_target.read_bytes(), b"SECRET_LOCAL_FILE_CONTENT"
                    )

            # 1b. A peer process (another DDP rank on this node) may repair the link right
            # after this process's O_NOFOLLOW open failed: still a cache miss, never ELOOP.
            race_url = f"https://example.org/race/ckpt-sha256-{good_prefix}.pth"
            race_dir = (
                pathlib.Path(tmpdir)
                / hashlib.sha256(race_url.encode("utf-8")).hexdigest()[:16]
            )
            race_dir.mkdir(parents=True, exist_ok=True)
            race_link = race_dir / f"ckpt-sha256-{good_prefix}.pth"
            os.symlink(pathlib.Path(tmpdir) / "missing_target.pth", race_link)
            real_open_nofollow = cd_mod.open_regular_file_readonly_nofollow

            def _open_then_peer_repairs(path: pathlib.Path) -> Any:
                try:
                    return real_open_nofollow(path)
                finally:
                    peer_tmp = path.with_name("peer.tmp")
                    peer_tmp.write_bytes(good_bytes)
                    os.replace(peer_tmp, path)

            with patch.object(
                cd_mod,
                "open_regular_file_readonly_nofollow",
                side_effect=_open_then_peer_repairs,
            ):
                try:
                    raced = cd_mod.download_https_checkpoint(
                        race_url,
                        url_validator=ls_mod._validate_download_hop,
                        model_dir=tmpdir,
                        opener=_MemOpener(good_bytes, race_url),
                    )
                except OSError as exc:
                    self.fail(f"a concurrent repair made the cache miss fail: {exc!r}")
            self.assertFalse(raced.is_symlink())
            self.assertEqual(raced.read_bytes(), good_bytes)

            # 1c. Non-symlink OSErrors (e.g. EACCES) must still fail closed (never cache miss).
            with (
                patch.object(
                    cd_mod,
                    "open_regular_file_readonly_nofollow",
                    side_effect=OSError(errno.EACCES, "Permission denied"),
                ),
                self.assertRaises(OSError) as eacces_ctx,
            ):
                cd_mod.download_https_checkpoint(
                    race_url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_MemOpener(good_bytes, race_url),
                )
            self.assertEqual(eacces_ctx.exception.errno, errno.EACCES)

            # 2. FIFO at cached_file must fail immediately (non-blocking) with ValueError
            # without attempting any network fetch.
            if hasattr(os, "mkfifo"):
                fifo_url = "https://example.org/run/fifo-sha256-deadbeef.pth"
                fifo_digest = hashlib.sha256(fifo_url.encode("utf-8")).hexdigest()[:16]
                fifo_dir = pathlib.Path(tmpdir) / fifo_digest
                fifo_dir.mkdir(parents=True, exist_ok=True)
                fifo_path = fifo_dir / "fifo-sha256-deadbeef.pth"
                os.mkfifo(fifo_path)
                fifo_result: list[BaseException] = []

                class _NoNetworkOpener:
                    def open(self, req: Any, timeout: Any = None):
                        raise AssertionError(
                            "a FIFO cache entry must not be re-fetched"
                        )

                def _open_fifo_entry() -> None:
                    try:
                        cd_mod.download_https_checkpoint(
                            fifo_url,
                            url_validator=ls_mod._validate_download_hop,
                            model_dir=tmpdir,
                            opener=_NoNetworkOpener(),
                        )
                    except Exception as exc:
                        fifo_result.append(exc)

                worker = threading.Thread(target=_open_fifo_entry, daemon=True)
                worker.start()
                worker.join(timeout=10)
                if worker.is_alive():
                    os.close(os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK))
                    worker.join(timeout=5)
                    self.fail("opening a FIFO cache entry blocked")
                self.assertEqual(len(fifo_result), 1)
                self.assertIsInstance(fifo_result[0], ValueError)
                # The message names the cache entry to remove (its directory is a URL hash).
                self.assertIn(str(fifo_path), str(fifo_result[0]))

            # 3. 4xx/5xx HTTPError after redirect to signed CDN URL must redact exc.url,
            # exc.filename, and exc.fp.url, AND close exc.fp cleanly.
            err_signed_url = (
                "https://cdn.example.org/obj/ckpt.pth?X-Amz-Signature=CDN_SECRET_999"
            )
            err_fp = urllib.response.addinfourl(
                io.BytesIO(b"Forbidden"), email.message.Message(), err_signed_url, 403
            )

            class _Error403Opener:
                def open(self, req: Any, timeout: Any = None):
                    raise urllib.error.HTTPError(
                        err_signed_url,
                        403,
                        "Forbidden",
                        email.message.Message(),
                        err_fp,
                    )

            with self.assertRaises(urllib.error.HTTPError) as http_ctx:
                cd_mod.download_https_checkpoint(
                    "https://hub.example.org/run/checkpoint.pth",
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                    opener=_Error403Opener(),
                )
            self.assertTrue(err_fp.closed)
            self.assertNotIn("CDN_SECRET_999", str(http_ctx.exception.url))
            self.assertNotIn("CDN_SECRET_999", str(http_ctx.exception.filename))
            self.assertNotIn("CDN_SECRET_999", str(getattr(err_fp, "url", "")))

            # 4. NFKC look-alike `@` and look-alike delimiters before `@` (including `//`)
            # must be redacted across redaction and validation.
            for bad_url in (
                "https:/user:SECRETPW\uff20cdn.example.org/ckpt.pth?token=TOK999",
                "https:user:SECRETPW\uff20cdn.example.org/ckpt.pth?token=TOK999",
                "https:\\\\user:SECRETPW\uff20cdn.example.org/ckpt.pth",
                "https:/user:SECRETPW\ufe6bcdn.example.org/ckpt.pth",
                "https://user:SECRETPW\uff0f@cdn.example.org/ckpt.pth",
                "https://user:SECRETPW\uff1f@cdn.example.org/ckpt.pth",
                "https://user:SECRETPW\uff03@cdn.example.org/ckpt.pth",
                "https:/user:SECRETPW\uff3c@cdn.example.org/ckpt.pth",
                "//user:SECRETPW\uff0f@cdn.example.org/ckpt.pth",
                "https://user:SECRETPW\uff0f\uff20cdn.example.org/ckpt.pth",
                "//user:SECRETPW\uff0f\uff20cdn.example.org/ckpt.pth?token=TOK999",
                "//SECRETPW\uff1f:pw\uff20cdn.example.org",
                "https:/a@SECRETPW\uff0f\uff20cdn.example.org/ckpt.pth",
                "https:a@SECRETPW\uff20cdn.example.org/ckpt.pth",
                # NFKC expands U+2105 / U+2100 inside a `;param` to `c/o` / `a/c`.
                "//user:SECRETPW\uff20cdn.example.org/run;\u2105sid=TOK999/ckpt.pth",
                "https://cdn.example.org\uff0fx/run;\u2100sid=TOK999/ckpt.pth",
            ):
                with self.subTest(bad_url=bad_url):
                    redacted = str(
                        cd_mod.redact_checkpoint_url(bad_url, assume_url=True)
                    )
                    self.assertNotIn("SECRETPW", redacted)
                    self.assertNotIn("TOK999", redacted)
                    with self.assertRaises(ValueError) as vc:
                        ls_mod._validate_checkpoint_url(bad_url)
                    self.assertNotIn("SECRETPW", str(vc.exception))


if __name__ == "__main__":
    unittest.main()
