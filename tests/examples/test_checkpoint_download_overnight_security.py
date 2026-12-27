# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import base64
import email.message
import hashlib
import importlib
import io
import os
import pathlib
import socket
import tempfile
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
            all_hdr_keys = {k.lower() for k in next_req.headers} | {
                k.lower() for k in next_req.unredirected_hdrs
            }
            self.assertNotIn("proxy-authorization", all_hdr_keys)
            self.assertNotIn("authorization", all_hdr_keys)
            self.assertNotIn("cookie", all_hdr_keys)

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

            # Proxy tunnel check must convert non-ASCII hostnames to IDNA punycode before
            # calling socket.getaddrinfo (so Linux glibc never raises gaierror and skips check).
            proxy_conn = _CheckedConn("proxy.local", 8080)
            proxy_conn.set_tunnel("münchen.example", 443)
            proxy_sock = _FakePublicSock()
            seen_hosts: list[str] = []

            def _fake_gai(h, p, *a, **kw):
                seen_hosts.append(h)
                if not h.isascii():
                    raise socket.gaierror("non-ASCII lookup failed")
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))]

            with (
                patch.object(socket, "create_connection", return_value=proxy_sock),
                patch.object(socket, "getaddrinfo", side_effect=_fake_gai),
                self.assertRaises(ValueError),
            ):
                proxy_conn._checked_create_connection(("proxy.local", 8080))
            self.assertEqual(seen_hosts, ["xn--mnchen-3ya.example"])
            self.assertTrue(proxy_sock.closed)

    def test_cached_symlink_fifo_rejection_httperror_redaction_and_nfkc_scheme_userinfo(
        self,
    ) -> None:
        with (
            _scoped_sys_path(_IMAGE_DIR, ("training", "models")),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            cd_mod = importlib.import_module("training.checkpoint_download")
            ls_mod = importlib.import_module("training.load_and_save")

            # 1. Leaf symlink at cached_file must fail with OSError (ELOOP) WITHOUT
            # hashing or leaking the target file's SHA-256 digest.
            secret_target = pathlib.Path(tmpdir) / "outside_secret.txt"
            secret_target.write_bytes(b"SECRET_LOCAL_FILE_CONTENT")
            secret_sha = hashlib.sha256(secret_target.read_bytes()).hexdigest()

            url = f"https://example.org/run/ckpt-sha256-{'0' * 64}.pth"
            url_digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
            cache_dir = pathlib.Path(tmpdir) / url_digest
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_link = cache_dir / f"ckpt-sha256-{'0' * 64}.pth"
            os.symlink(secret_target, cached_link)

            with self.assertRaises(OSError) as sym_ctx:
                cd_mod.download_https_checkpoint(
                    url,
                    url_validator=ls_mod._validate_download_hop,
                    model_dir=tmpdir,
                )
            self.assertNotIn(secret_sha[:8], str(sym_ctx.exception))

            # 2. FIFO at cached_file must fail immediately (non-blocking) with ValueError.
            if hasattr(os, "mkfifo"):
                fifo_url = "https://example.org/run/fifo-sha256-deadbeef.pth"
                fifo_digest = hashlib.sha256(fifo_url.encode("utf-8")).hexdigest()[:16]
                fifo_dir = pathlib.Path(tmpdir) / fifo_digest
                fifo_dir.mkdir(parents=True, exist_ok=True)
                fifo_path = fifo_dir / "fifo-sha256-deadbeef.pth"
                os.mkfifo(fifo_path)
                with self.assertRaises(ValueError):
                    cd_mod.download_https_checkpoint(
                        fifo_url,
                        url_validator=ls_mod._validate_download_hop,
                        model_dir=tmpdir,
                    )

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

            # 4. NFKC look-alike `@` and look-alike delimiters before `@` must be redacted.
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
