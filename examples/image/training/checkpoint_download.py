# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import errno
import hashlib
import http.client
import io
import ipaddress
import os
import re
import socket
import stat
import string
import tempfile
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, BinaryIO, Callable, Optional, Tuple, Union
from urllib.parse import quote, unquote, urljoin, urlparse, urlunparse

import torch

CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS = 30
MAX_CHECKPOINT_REDIRECTS = 5
_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_WHATWG_C0_AND_SPACE = "".join(chr(c) for c in range(33))
_URL_STRIP_CTL_TABLE = {9: None, 10: None, 13: None}
_SPECIAL_URL_SCHEMES = frozenset({"file", "ftp", "http", "https", "ws", "wss"})
_URL_SCHEME_CHARS = frozenset(string.ascii_lowercase + string.digits + "+-.")
_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {"proxy-authorization", "authorization", "cookie"}
)
# Verify the first explicit `-sha256-<8+ hex>.` segment, or else the first
# torch.hub-style `-<8+ hex>.` segment (case-insensitive, failing closed even for
# all-digit prefixes). Mark the hash as `-sha256-<hash>` when an earlier segment such
# as a date also looks like hex (`release-20261225.v1-sha256-<hash>.pth`).
_HASH_REGEX = re.compile(r"-(?:sha256-)?([0-9a-f]{8,})\.", re.IGNORECASE)


def _strip_url_path_params(path: str) -> str:
    return "/".join(seg.split(";", 1)[0] for seg in path.split("/"))


def _strip_scheme_userinfo(text: str) -> str:
    # WHATWG parsers read an authority after a special scheme even without `//`
    # (`https:/u:p@h`, `https:\\u:p@h`, `https:u:p@h`), and a stray control or space
    # in the scheme or before `//` hides it from urllib; drop any `userinfo@` there
    # in linear time (including NFKC look-alikes such as U+FF20 / U+FE6B).
    colon = text.find(":")
    if colon <= 0:
        return text
    scheme = "".join(
        ch for ch in text[:colon] if ch.isprintable() and not ch.isspace()
    ).lower()
    if not scheme[:1].isalpha() or not set(scheme) <= _URL_SCHEME_CHARS:
        return text
    start = colon + 1
    slashes = 0
    while start < len(text) and (
        text[start] in "/\\" or text[start].isspace() or not text[start].isprintable()
    ):
        slashes += text[start] in "/\\"
        start += 1
    if slashes < 2 and scheme not in _SPECIAL_URL_SCHEMES:
        return text
    tail = text[start:]
    # Find the ASCII authority stop boundary FIRST so NFKC look-alike delimiters
    # (e.g. U+FF0F '／', U+FF1F '？', U+FF03 '＃') inside userinfo cannot mask `@`.
    stops = [i for i in (tail.find(ch) for ch in "/\\?#") if i != -1]
    stop = min(stops, default=len(tail))
    auth_raw = tail[:stop]
    at = auth_raw.rfind("@")
    if at != -1:
        auth_raw = auth_raw[at + 1 :]
    if not auth_raw.isascii():
        norm_auth = unicodedata.normalize("NFKC", auth_raw)
        norm_at = norm_auth.rfind("@")
        if norm_at != -1:
            return text[:start] + norm_auth[norm_at + 1 :] + tail[stop:]
    if at != -1:
        return text[:start] + auth_raw + tail[stop:]
    return text


def redact_checkpoint_url(value: object, *, assume_url: bool = False) -> object:
    if not isinstance(value, str):
        return value
    # Match urllib.parse.urlsplit's WHATWG C0-prefix and TAB/CR/LF stripping so
    # embedded control characters before/inside `://` or `//` cannot bypass redaction.
    normalized = value.translate(_URL_STRIP_CTL_TABLE).lstrip(_WHATWG_C0_AND_SPACE)
    scrubbed = _strip_scheme_userinfo(normalized)
    if scrubbed != normalized:
        value = normalized = scrubbed
    if "://" in normalized or (
        normalized.startswith("//")
        and (
            assume_url
            or "@" in unicodedata.normalize("NFKC", normalized[2:].split("/", 1)[0])
        )
    ):
        try:
            parsed = urlparse(normalized)
            host = parsed.hostname or ""
        except ValueError:
            # Strip any raw ASCII `userinfo@` before NFKC splitting so look-alike
            # delimiters inside userinfo (e.g. `//user:pw\uff0f@host`) cannot mask `@`,
            # then split the NFKC form so look-alike `@`, `?`, `#`, `/` are redacted too.
            raw_head = re.split(r"[?#]", normalized, maxsplit=1)[0]
            if raw_head.startswith("//"):
                raw_auth_start = 2
            else:
                raw_sep = raw_head.find("://")
                raw_auth_start = raw_sep + 3 if raw_sep != -1 else 0
            raw_path_start = raw_head.find("/", raw_auth_start)
            raw_auth = (
                raw_head[raw_auth_start:]
                if raw_path_start == -1
                else raw_head[raw_auth_start:raw_path_start]
            )
            # Strip `;params` on the raw path too: NFKC can expand a character inside a
            # parameter into `/` (U+2100 `a/c`, U+2105 `c/o`, U+FF0F) and split it.
            raw_rest = (
                ""
                if raw_path_start == -1
                else _strip_url_path_params(raw_head[raw_path_start:])
            )
            raw_host = raw_auth.rsplit("@", 1)[-1]
            # The ASCII authority may still hold a look-alike `@` after look-alike
            # delimiters (e.g. `//user:pw\uff0f\uff20host`): drop NFKC userinfo too.
            nfkc_host = unicodedata.normalize("NFKC", raw_host)
            if "@" in nfkc_host:
                raw_host = nfkc_host.rsplit("@", 1)[-1]
            raw_pre = raw_head[:raw_auth_start] + raw_host + raw_rest

            head = re.split(
                r"[?#]", unicodedata.normalize("NFKC", raw_pre), maxsplit=1
            )[0]
            if head.startswith("//"):
                auth_start = 2
            else:
                scheme_sep = head.find("://")
                auth_start = scheme_sep + 3 if scheme_sep != -1 else 0
            path_start = head.find("/", auth_start)
            auth = (
                head[auth_start:] if path_start == -1 else head[auth_start:path_start]
            )
            rest = "" if path_start == -1 else _strip_url_path_params(head[path_start:])
            clean_auth = auth.rsplit("@", 1)[-1]
            return head[:auth_start] + clean_auth + rest
        netloc = f"[{host}]" if ":" in host else host
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            netloc = f"{netloc}:{port}"
        clean_path = _strip_url_path_params(parsed.path)
        return urlunparse(
            parsed._replace(
                netloc=netloc, path=clean_path, params="", query="", fragment=""
            )
        )
    if "?" in normalized or "#" in normalized or ";" in normalized:
        try:
            parsed = urlparse(normalized)
            has_scheme = bool(parsed.scheme)
        except ValueError:
            has_scheme = False
        if assume_url or has_scheme:
            head = re.split(r"[?#]", normalized, maxsplit=1)[0]
            if has_scheme:
                scheme_prefix, sep, tail = head.partition(":")
                return f"{scheme_prefix}{sep}{_strip_url_path_params(tail)}"
            return _strip_url_path_params(head)
    return value


IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def _idna_ascii_host(host: str) -> str:
    if ":" in host or host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise ValueError(f"Checkpoint hostname is not valid IDNA: {host!r}") from exc


class _PeerCheckedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that verifies resolved and connected peer IPs before TLS."""

    _ip_checker: Optional[Callable[[IPAddress], bool]] = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = self._checked_create_connection

    def _checked_create_connection(self, address, *args, **kwargs):
        checker = self._ip_checker
        if checker is None:
            return socket.create_connection(address, *args, **kwargs)

        tunnel_host: Optional[str] = getattr(self, "_tunnel_host", None)
        if tunnel_host is None:
            host, port = address[0], address[1]
            lookup_host = _idna_ascii_host(host)
            # Fail closed on DNS errors so a transient failure (e.g. SERVFAIL) never
            # falls back to an unchecked second lookup inside socket.create_connection.
            infos = socket.getaddrinfo(lookup_host, port, type=socket.SOCK_STREAM)
            if not infos:
                raise OSError(f"Checkpoint host {host!r} resolved to no addresses.")

            validated_ips: list[str] = []
            seen: set[str] = set()
            for info in infos:
                raw_ip = str(info[4][0])
                ip_obj = ipaddress.ip_address(raw_ip.split("%", 1)[0])
                if checker(ip_obj):
                    raise ValueError(
                        f"Checkpoint host {host!r} resolved to disallowed IP {ip_obj}."
                    )
                if raw_ip not in seen:
                    seen.add(raw_ip)
                    validated_ips.append(raw_ip)

            last_exc: Optional[OSError] = None
            sock = None
            for ip_str in validated_ips:
                try:
                    sock = socket.create_connection((ip_str, port), *args, **kwargs)
                    break
                except OSError as exc:
                    last_exc = exc
            if sock is None:
                if last_exc is not None:
                    raise last_exc
                raise OSError(f"Failed to connect to checkpoint host {host!r}.")

            try:
                peer_ip_str = sock.getpeername()[0].split("%", 1)[0]
                peer = ipaddress.ip_address(peer_ip_str)
                if checker(peer):
                    raise ValueError(
                        f"Checkpoint host {host!r} resolved to disallowed IP {peer}."
                    )
            except BaseException:
                sock.close()
                raise
            return sock

        # Behind an HTTPS proxy the TCP peer is the proxy itself. This client-side
        # check is best-effort: names the client cannot resolve are skipped so
        # proxy-only DNS environments still work, and a remote proxy may resolve
        # DNS independently (TOCTOU), so the proxy's own egress policy must still
        # block internal addresses.
        sock = socket.create_connection(address, *args, **kwargs)
        try:
            lookup_tunnel = _idna_ascii_host(tunnel_host)
            tunnel_port = getattr(self, "_tunnel_port", None)
            for info in socket.getaddrinfo(lookup_tunnel, tunnel_port):
                target_ip_str = str(info[4][0]).split("%", 1)[0]
                target = ipaddress.ip_address(target_ip_str)
                if checker(target):
                    raise ValueError(
                        f"Checkpoint host {tunnel_host!r} resolved to disallowed IP {target}."
                    )
        except OSError:
            pass
        except BaseException:
            sock.close()
            raise
        return sock


class _PeerCheckedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler that swaps in _PeerCheckedHTTPSConnection in do_open."""

    def __init__(self, *, ip_checker: Callable[[IPAddress], bool]) -> None:
        super().__init__()
        self._ip_checker = ip_checker

    def do_open(self, http_class, req, **http_conn_args):
        checker = self._ip_checker

        class _BoundConnection(_PeerCheckedHTTPSConnection):
            _ip_checker = staticmethod(checker)

        return super().do_open(_BoundConnection, req, **http_conn_args)


class HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that re-validates every hop against HTTPS and SSRF rules."""

    def __init__(
        self,
        url_validator: Callable[[str], str],
        max_redirects: int = MAX_CHECKPOINT_REDIRECTS,
    ) -> None:
        super().__init__()
        self._url_validator = url_validator
        self._max_redirects = max_redirects

    def http_error_302(self, req, fp, code, msg, headers):
        # Validate (with redacted messages) and dispatch redirects directly without
        # calling HTTPRedirectHandler.http_error_302's unbounded `fp.read()` (preventing
        # OOM DoS on large 30x bodies), honoring self._max_redirects accurately and
        # keeping headers untouched (never downgrading HTTPMessage to a dict).
        header_key = (
            "location"
            if "location" in headers
            else ("uri" if "uri" in headers else None)
        )
        newurl = headers[header_key] if header_key is not None else None
        if newurl is None or header_key is None:
            if fp is not None:
                fp.close()
            # Pass an empty BytesIO (closed immediately) rather than None so Python 3.10.9
            # HTTPError.__init__ still initializes addinfourl attributes (`.url`/`.closed`).
            missing_err = urllib.error.HTTPError(
                str(redact_checkpoint_url(req.full_url, assume_url=True)),
                code,
                msg,
                headers,
                io.BytesIO(),
            )
            missing_err.close()
            raise missing_err

        try:
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in newurl):
                raise ValueError(
                    "Checkpoint redirect Location must not contain control characters."
                )
            try:
                urlparts = urlparse(newurl)
            except ValueError:
                raise ValueError(
                    "Invalid checkpoint redirect Location: "
                    f"{redact_checkpoint_url(newurl, assume_url=True)!r}"
                ) from None
            if not urlparts.path and urlparts.netloc:
                urlparts = urlparts._replace(path="/")
            raw_target = urlunparse(urlparts)
            try:
                encoded_target = quote(
                    raw_target, encoding="iso-8859-1", safe=string.punctuation
                )
            except UnicodeEncodeError:
                encoded_target = quote(
                    raw_target, encoding="utf-8", safe=string.punctuation
                )
            candidate = urljoin(req.full_url, encoded_target)
            validated = self._url_validator(candidate)
            new_req = self.redirect_request(req, fp, code, msg, headers, validated)
        except BaseException:
            if fp is not None and not getattr(fp, "closed", False):
                fp.close()
            raise

        if fp is not None and not getattr(fp, "closed", False):
            fp.close()
        if new_req is None:
            return None
        timeout = getattr(req, "timeout", CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS)
        return self.parent.open(new_req, timeout=timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirect_count = getattr(req, "_fm_redirect_count", 0) + 1
        try:
            if redirect_count > self._max_redirects:
                raise ValueError(
                    f"Checkpoint download exceeded maximum redirects ({self._max_redirects})."
                )
            resolved = urljoin(req.full_url, newurl)
            validated = self._url_validator(resolved)
            # Python 3.10's HTTPRedirectHandler.redirect_request accepts (301, 302, 303, 307)
            # only (308 was added in 3.11); 307 preserves GET/HEAD semantics identically
            # while non-GET/HEAD methods keep code 308 for accurate HTTPError reporting.
            # Pass an empty BytesIO when fp is None so Python 3.10.9 HTTPError.__init__
            # initializes addinfourl attributes (`.url`/`.closed`) without KeyError('file').
            effective_code = (
                307 if code == 308 and req.get_method() in ("GET", "HEAD") else code
            )
            super_fp = fp if fp is not None else io.BytesIO()
            new_req = super().redirect_request(
                req, super_fp, effective_code, msg, headers, validated
            )
        except urllib.error.HTTPError as exc:
            redacted_exc_url = str(redact_checkpoint_url(exc.url, assume_url=True))
            exc.url = redacted_exc_url
            exc.filename = redacted_exc_url
            if getattr(exc, "fp", None) is not None and hasattr(exc.fp, "url"):
                exc.fp.url = redacted_exc_url
            exc.close()
            if fp is not None and not getattr(fp, "closed", False):
                fp.close()
            raise
        except BaseException:
            if fp is not None and not getattr(fp, "closed", False):
                fp.close()
            raise
        if new_req is not None:
            # stdlib HTTPRedirectHandler constructs a new Request without method=,
            # silently downgrading HEAD to GET on 307/308; preserve HEAD per RFC 9110.
            if code in (307, 308) and req.get_method() == "HEAD":
                new_req.method = "HEAD"
            # Never forward Proxy-Authorization, Authorization, or Cookie across redirects
            # (prevents HTTPS_PROXY credentials leaking to a NO_PROXY origin server).
            for key in list(new_req.headers.keys()):
                if key.lower() in _SENSITIVE_REDIRECT_HEADERS:
                    del new_req.headers[key]
            setattr(new_req, "_fm_redirect_count", redirect_count)
        return new_req


_PATH_BASE: Any = type(Path())
StatIdentity = Tuple[int, int, int, int, int]


class VerifiedCheckpointPath(_PATH_BASE):
    """Cached checkpoint path returned by ``download_https_checkpoint``.

    ``sha256`` is the hex digest of the bytes checked against the pinned prefix
    (``None`` when the filename pins no digest) and ``verified_stat`` is the
    ``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` identity of that exact
    inode, so a caller opening the path and seeing the same identity skips a second
    full hash pass.
    """

    sha256: Optional[str] = None
    verified_stat: Optional[StatIdentity] = None


def _stat_identity(st: os.stat_result) -> StatIdentity:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _sha256_stream(fp: BinaryIO) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = fp.read(_DOWNLOAD_CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def open_regular_file_readonly_nofollow(
    path: Path, *, follow_symlinks: bool = False
) -> BinaryIO:
    """Open a checkpoint file without blocking on FIFOs (and without following leaf symlinks by default)."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(
                f"Refusing to load non-regular checkpoint file: {os.fspath(path)!r}."
            )
        if hasattr(os, "O_NONBLOCK") and hasattr(os, "set_blocking"):
            os.set_blocking(fd, True)
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _extract_hash_prefix(filename: str) -> Optional[str]:
    """Return the lowercased SHA-256 prefix pinned in ``filename``, prioritizing ``-sha256-``."""
    hash_matches = list(_HASH_REGEX.finditer(filename))
    marked = [m for m in hash_matches if m.group(0)[:8].lower() == "-sha256-"]
    hash_match = (marked or hash_matches)[0] if hash_matches else None
    return hash_match.group(1).lower() if hash_match else None


def _extract_safe_filename(url: str) -> str:
    redacted = redact_checkpoint_url(url, assume_url=True)
    raw_path = urlparse(url).path
    decoded_path = unquote(raw_path)
    if "\x00" in decoded_path or "\\" in decoded_path:
        raise ValueError(
            f"Checkpoint URL path contains disallowed characters: {redacted!r}"
        )
    parts = [part for part in decoded_path.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise ValueError(
            f"Checkpoint URL path must not contain traversal segments: {redacted!r}"
        )
    filename = os.path.basename(decoded_path)
    if (
        not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
    ):
        raise ValueError(f"Checkpoint URL must end with a valid filename: {redacted!r}")
    return filename


def download_https_checkpoint(
    url: str,
    *,
    url_validator: Callable[[str], str],
    ip_checker: Optional[Callable[[IPAddress], bool]] = None,
    model_dir: Optional[Union[str, os.PathLike]] = None,
    opener: Optional[urllib.request.OpenerDirector] = None,
) -> Path:
    """Download an HTTPS checkpoint with per-hop redirect validation and SHA256 checks."""
    validated = url_validator(url)
    filename = _extract_safe_filename(validated)

    base_cache_dir = (
        Path(model_dir)
        if model_dir is not None
        else Path(torch.hub.get_dir()) / "checkpoints"
    )
    # Key cached files by the validated source URL so distinct URLs sharing a basename
    # (e.g. .../A/checkpoint.pth vs .../B/checkpoint.pth) never collide in the cache.
    url_digest = hashlib.sha256(validated.encode("utf-8")).hexdigest()[:16]
    cache_dir = base_cache_dir / url_digest
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / filename

    hash_prefix = _extract_hash_prefix(filename)

    # Serve from cache only when the filename pins content with a SHA-256 prefix so
    # mutable URLs (such as .../checkpoint.pth) always fetch the latest checkpoint.
    # Open directly with O_NOFOLLOW | O_NONBLOCK + S_ISREG (never is_file(), which
    # follows symlinks and creates a SHA-256 oracle or blocks on a FIFO).
    if hash_prefix is not None:
        cached_fp: Optional[BinaryIO] = None
        try:
            cached_fp = open_regular_file_readonly_nofollow(cached_file)
        except FileNotFoundError:
            cached_fp = None
        except OSError as exc:
            # O_NOFOLLOW reports a leaf symlink (dangling or valid) as ELOOP (EMLINK on
            # FreeBSD, EFTYPE on NetBSD; a looping parent directory already failed in
            # mkdir above). Never read or hash it: treat it as a cache miss so the
            # verified download below atomically replaces the link itself. No second
            # islink() check: a peer process may already have replaced the link.
            nofollow_errnos = (
                errno.ELOOP,
                errno.EMLINK,
                getattr(errno, "EFTYPE", -1),
            )
            if exc.errno not in nofollow_errnos:
                raise
            cached_fp = None
        if cached_fp is not None:
            with cached_fp:
                before = _stat_identity(os.fstat(cached_fp.fileno()))
                actual = _sha256_stream(cached_fp)
                after = _stat_identity(os.fstat(cached_fp.fileno()))
            if not actual.startswith(hash_prefix):
                raise RuntimeError(
                    f"Cached checkpoint {cached_file} failed SHA256 check "
                    f"(expected prefix {hash_prefix!r}, got {actual[:len(hash_prefix)]!r}). "
                    "File names of the form '<name>-<8+ hex digits>.<ext>' or "
                    "'<name>-sha256-<8+ hex digits>.<ext>' are verified as SHA-256 prefixes; "
                    f"rename the file if '-{hash_prefix}' is a date or step number."
                )
            hit = VerifiedCheckpointPath(cached_file)
            if before == after:
                hit.sha256 = actual
                hit.verified_stat = after
            return hit

    if opener is not None:
        active_opener = opener
    else:
        handlers: list[urllib.request.BaseHandler] = [
            HTTPSOnlyRedirectHandler(url_validator=url_validator)
        ]
        if ip_checker is not None:
            handlers.append(_PeerCheckedHTTPSHandler(ip_checker=ip_checker))
        active_opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(validated, headers={"User-Agent": "flow_matching"})

    tmp_name: Optional[str] = None
    ident_fd: Optional[int] = None
    result = VerifiedCheckpointPath(cached_file)
    try:
        digest = hashlib.sha256() if hash_prefix is not None else None
        try:
            resp_cm = active_opener.open(
                req, timeout=CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS
            )
        except urllib.error.HTTPError as exc:
            redacted_exc_url = str(redact_checkpoint_url(exc.url, assume_url=True))
            exc.url = redacted_exc_url
            exc.filename = redacted_exc_url
            if getattr(exc, "fp", None) is not None and hasattr(exc.fp, "url"):
                exc.fp.url = redacted_exc_url
            exc.close()
            raise
        with resp_cm as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else None
            if not isinstance(final_url, str) or not final_url:
                raise ValueError("Checkpoint download response missing final URL.")
            url_validator(final_url)

            fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), suffix=".partial")
            try:
                tmp_file = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with tmp_file:
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
                    if digest is not None:
                        digest.update(chunk)
                tmp_file.flush()
                # Keep a handle on the verified inode to record its identity after rename.
                ident_fd = os.dup(tmp_file.fileno())

        if digest is not None and hash_prefix is not None:
            actual = digest.hexdigest()
            if not actual.startswith(hash_prefix):
                raise RuntimeError(
                    f"Downloaded checkpoint from {redact_checkpoint_url(validated, assume_url=True)!r} failed SHA256 check "
                    f"(expected prefix {hash_prefix!r}, got {actual[:len(hash_prefix)]!r}). "
                    "File names of the form '<name>-<8+ hex digits>.<ext>' or "
                    "'<name>-sha256-<8+ hex digits>.<ext>' are verified as SHA-256 prefixes; "
                    f"rename the file if '-{hash_prefix}' is a date or step number."
                )
        if tmp_name is None:
            raise RuntimeError("Checkpoint download failed to create temporary file.")
        os.replace(tmp_name, cached_file)
        if digest is not None and ident_fd is not None:
            result.sha256 = digest.hexdigest()
            result.verified_stat = _stat_identity(os.fstat(ident_fd))
    except BaseException:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    finally:
        if ident_fd is not None:
            os.close(ident_fd)

    return result
