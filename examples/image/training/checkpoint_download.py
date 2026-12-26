# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import http.client
import ipaddress
import os
import re
import socket
import string
import tempfile
import unicodedata
import urllib.request
from pathlib import Path
from typing import BinaryIO, Callable, Optional, Union
from urllib.parse import quote, unquote, urljoin, urlparse, urlunparse

import torch

CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS = 30
MAX_CHECKPOINT_REDIRECTS = 5
_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_WHATWG_C0_AND_SPACE = "".join(chr(c) for c in range(33))
_URL_STRIP_CTL_TABLE = {9: None, 10: None, 13: None}
_SPECIAL_URL_SCHEMES = frozenset({"file", "ftp", "http", "https", "ws", "wss"})
_URL_SCHEME_CHARS = frozenset(string.ascii_lowercase + string.digits + "+-.")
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
    # in linear time.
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
    stops = [i for i in (text.find(ch, start) for ch in "/\\?#") if i != -1]
    at = text.rfind("@", start, min(stops, default=len(text)))
    return text if at == -1 else text[:start] + text[at + 1 :]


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
            # Split the NFKC form: urllib rejected the netloc because NFKC (as applied
            # by IDNA) maps look-alikes such as U+FF20 to '@', '?', '#', '/' or ':'.
            head = re.split(
                r"[?#]", unicodedata.normalize("NFKC", normalized), maxsplit=1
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


class _PeerCheckedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that verifies the connected peer IP before TLS or request bytes."""

    _ip_checker: Optional[Callable[[IPAddress], bool]] = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = self._checked_create_connection

    def _checked_create_connection(self, address, *args, **kwargs):
        sock = socket.create_connection(address, *args, **kwargs)
        checker = self._ip_checker
        if checker is not None:
            if self._tunnel_host is None:
                peer_ip_str = sock.getpeername()[0].split("%", 1)[0]
                peer = ipaddress.ip_address(peer_ip_str)
                if checker(peer):
                    sock.close()
                    raise ValueError(
                        f"Checkpoint host {address[0]!r} resolved to disallowed IP {peer}."
                    )
            else:
                # Behind an HTTPS proxy the TCP peer is the proxy itself. This client-side
                # check is best-effort: names the client cannot resolve are skipped so
                # proxy-only DNS environments still work, and a remote proxy may resolve
                # DNS independently (TOCTOU), so the proxy's own egress policy must still
                # block internal addresses.
                try:
                    for info in socket.getaddrinfo(
                        self._tunnel_host, self._tunnel_port
                    ):
                        target_ip_str = str(info[4][0]).split("%", 1)[0]
                        target = ipaddress.ip_address(target_ip_str)
                        if checker(target):
                            sock.close()
                            raise ValueError(
                                f"Checkpoint host {self._tunnel_host!r} resolved to disallowed IP {target}."
                            )
                except ValueError:
                    raise
                except OSError:
                    pass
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
        # Validate (with redacted messages) before urllib's own scheme check, whose
        # HTTPError message would contain the full Location URL including query strings.
        # Reject raw C0/DEL control characters BEFORE urljoin() (which strips \r, \n, \t),
        # and percent-encode spaces / non-ASCII bytes into a header copy so super() handles
        # both ISO-8859-1 and non-Latin-1 UTF-8 redirect targets cleanly without leaking fp.
        header_key = (
            "location"
            if "location" in headers
            else ("uri" if "uri" in headers else None)
        )
        newurl = headers[header_key] if header_key is not None else None
        effective_headers = headers
        if newurl is not None and header_key is not None:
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
                self._url_validator(candidate)
                if encoded_target != newurl:
                    if hasattr(headers, "copy"):
                        effective_headers = headers.copy()
                    else:
                        effective_headers = dict(headers)
                    if hasattr(effective_headers, "replace_header"):
                        effective_headers.replace_header(header_key, encoded_target)
                    else:
                        effective_headers[header_key] = encoded_target
            except BaseException:
                if fp is not None:
                    fp.close()
                raise
        try:
            return super().http_error_302(req, fp, code, msg, effective_headers)
        except BaseException:
            if fp is not None and not getattr(fp, "closed", False):
                fp.close()
            raise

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
            new_req = super().redirect_request(req, fp, code, msg, headers, validated)
        except BaseException:
            if fp is not None:
                fp.close()
            raise
        if new_req is not None:
            new_req._fm_redirect_count = redirect_count
        return new_req


def _sha256_stream(fp: BinaryIO) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = fp.read(_DOWNLOAD_CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return _sha256_stream(f)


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

    hash_matches = list(_HASH_REGEX.finditer(filename))
    marked = [m for m in hash_matches if m.group(0)[:8].lower() == "-sha256-"]
    hash_match = (marked or hash_matches)[0] if hash_matches else None
    hash_prefix = hash_match.group(1).lower() if hash_match else None

    # Serve from cache only when the filename pins content with a SHA-256 prefix so
    # mutable URLs (such as .../checkpoint.pth) always fetch the latest checkpoint.
    if hash_prefix is not None and cached_file.is_file():
        actual = _sha256_file(cached_file)
        if not actual.startswith(hash_prefix):
            raise RuntimeError(
                f"Cached checkpoint {cached_file} failed SHA256 check "
                f"(expected prefix {hash_prefix!r}, got {actual[:len(hash_prefix)]!r}). "
                "File names of the form '<name>-<8+ hex digits>.<ext>' or "
                "'<name>-sha256-<8+ hex digits>.<ext>' are verified as SHA-256 prefixes; "
                f"rename the file if '-{hash_prefix}' is a date or step number."
            )
        return cached_file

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
    try:
        digest = hashlib.sha256() if hash_prefix is not None else None
        with active_opener.open(
            req, timeout=CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS
        ) as resp:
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
    except BaseException:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return cached_file
