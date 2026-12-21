# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import hashlib
import ipaddress
import logging
import os
import re
import socket
import tempfile
import urllib.request
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional, Union
from urllib.parse import urljoin, urlparse

import torch
from training.distributed_mode import is_main_process

logger = logging.getLogger(__name__)

_CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS = 30
_MAX_CHECKPOINT_REDIRECTS = 5
_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_HASH_REGEX = re.compile(r"-([a-f0-9]{8,})\.")


def _serialized_args(args: Any) -> Dict[str, Any]:
    return dict(vars(args)) if isinstance(args, argparse.Namespace) else dict(args)


def _parse_ip_address(
    host: str,
) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Parse canonical IPv4/IPv6 as well as shorthand/integer/hex/octal IPv4 forms."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(host)
    except OSError:
        return None
    return ipaddress.IPv4Address(packed)


def _validate_checkpoint_url(url: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in url):
        raise ValueError(
            f"Checkpoint URL must not contain whitespace or control characters: {url!r}"
        )
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise ValueError(
            f"Insecure or unsupported checkpoint URL {url!r}; "
            "use an 'https://' URL or a local file path."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Checkpoint URL must not contain credentials: {url!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Checkpoint URL contains an invalid port: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Checkpoint URL port out of range: {port}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Checkpoint URL must include a valid host: {url!r}")
    host_lower = hostname.lower().rstrip(".")
    if not host_lower:
        raise ValueError(f"Checkpoint URL must include a valid host: {url!r}")
    if host_lower == "localhost" or host_lower.endswith(".localhost"):
        raise ValueError(f"Loopback checkpoint host is not allowed: {hostname!r}")
    ip = _parse_ip_address(host_lower)
    if ip is not None:
        mapped_v4 = getattr(ip, "ipv4_mapped", None)
        effective_ip = mapped_v4 if mapped_v4 is not None else ip
        if (
            effective_ip.is_loopback
            or effective_ip.is_link_local
            or effective_ip.is_unspecified
        ):
            raise ValueError(
                f"Loopback, link-local, or unspecified IP is not allowed: {hostname!r}"
            )
    return url


class _HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that re-validates every hop against HTTPS and SSRF rules."""

    def __init__(self, max_redirects: int = _MAX_CHECKPOINT_REDIRECTS) -> None:
        super().__init__()
        self._max_redirects = max_redirects

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirect_count = getattr(req, "_fm_redirect_count", 0) + 1
        try:
            if redirect_count > self._max_redirects:
                raise ValueError(
                    f"Checkpoint download exceeded maximum redirects ({self._max_redirects})."
                )
            resolved = urljoin(req.full_url, newurl)
            validated = _validate_checkpoint_url(resolved)
            new_req = super().redirect_request(req, fp, code, msg, headers, validated)
        except BaseException:
            if fp is not None:
                fp.close()
            raise
        if new_req is not None:
            new_req._fm_redirect_count = redirect_count
        return new_req


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download_https_checkpoint(
    url: str,
    *,
    model_dir: Optional[Union[str, os.PathLike]] = None,
    opener: Optional[urllib.request.OpenerDirector] = None,
) -> Path:
    validated = _validate_checkpoint_url(url)
    filename = os.path.basename(urlparse(validated).path)
    if not filename or filename in (".", ".."):
        raise ValueError(f"Checkpoint URL must end with a valid filename: {url!r}")

    cache_dir = (
        Path(model_dir)
        if model_dir is not None
        else Path(torch.hub.get_dir()) / "checkpoints"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / filename

    hash_match = _HASH_REGEX.search(filename)
    hash_prefix = hash_match.group(1) if hash_match else None

    if cached_file.is_file():
        if hash_prefix is not None:
            actual = _sha256_file(cached_file)
            if not actual.startswith(hash_prefix):
                raise RuntimeError(
                    f"Cached checkpoint {cached_file} failed SHA256 check "
                    f"(expected prefix {hash_prefix!r}, got {actual[:len(hash_prefix)]!r})."
                )
        return cached_file

    active_opener = (
        opener
        if opener is not None
        else urllib.request.build_opener(_HTTPSOnlyRedirectHandler())
    )
    req = urllib.request.Request(validated, headers={"User-Agent": "flow_matching"})

    tmp_name: Optional[str] = None
    try:
        digest = hashlib.sha256() if hash_prefix is not None else None
        with active_opener.open(
            req, timeout=_CHECKPOINT_DOWNLOAD_TIMEOUT_SECONDS
        ) as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else None
            if not isinstance(final_url, str) or not final_url:
                raise ValueError("Checkpoint download response missing final URL.")
            _validate_checkpoint_url(final_url)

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
                    f"Downloaded checkpoint from {validated!r} failed SHA256 check "
                    f"(expected prefix {hash_prefix!r}, got {actual[:len(hash_prefix)]!r})."
                )
        assert tmp_name is not None
        os.replace(tmp_name, cached_file)
    except BaseException:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return cached_file


def _load_checkpoint(resume: Union[str, os.PathLike]) -> Dict[str, Any]:
    resume_str = os.fspath(resume)
    # Allow argparse.Namespace so checkpoints saved by earlier versions still load
    # safely under weights_only=True on PyTorch 2.6+.
    safe_ctx = (
        torch.serialization.safe_globals([argparse.Namespace])
        if hasattr(torch.serialization, "safe_globals")
        else nullcontext()
    )
    is_url = "://" in resume_str or resume_str.lower().startswith("file:/")
    with safe_ctx:
        if is_url:
            cached_path = _download_https_checkpoint(resume_str)
            return torch.load(cached_path, map_location="cpu", weights_only=True)
        return torch.load(resume_str, map_location="cpu", weights_only=True)


def save_on_master(*args, **kwargs) -> None:
    if is_main_process():
        torch.save(*args, **kwargs)


def save_model(
    args: Any,
    epoch: int,
    model: Optional[torch.nn.Module],
    model_without_ddp: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    lr_schedule: Optional[Any],
    loss_scaler: Optional[Any] = None,
) -> None:
    if not args.output_dir:
        return
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    to_save: Dict[str, Any] = {
        "model": model_without_ddp.state_dict(),
        "epoch": epoch,
        "args": _serialized_args(args),
    }
    if optimizer is not None:
        to_save["optimizer"] = optimizer.state_dict()
    if lr_schedule is not None:
        to_save["lr_schedule"] = lr_schedule.state_dict()
    if loss_scaler is not None:
        to_save["scaler"] = loss_scaler.state_dict()

    for checkpoint_path in (
        output_dir / f"checkpoint-{epoch}.pth",
        output_dir / "checkpoint.pth",
    ):
        save_on_master(to_save, checkpoint_path)


def load_model(
    args: Any,
    model_without_ddp: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_scaler: Optional[Any] = None,
    lr_schedule: Optional[Any] = None,
) -> None:
    if not args.resume:
        return

    checkpoint = _load_checkpoint(args.resume)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            f"Checkpoint {args.resume!r} must be a dict containing a 'model' key."
        )
    model_without_ddp.load_state_dict(checkpoint["model"])
    logger.info("Resumed checkpoint %s", args.resume)

    eval_only = bool(getattr(args, "eval_only", False))
    if eval_only or "epoch" not in checkpoint:
        return

    if optimizer is not None and "optimizer" in checkpoint:
        epoch_val = checkpoint["epoch"]
        if type(epoch_val) is not int:
            raise ValueError(
                f"Checkpoint 'epoch' must be an int, got {type(epoch_val).__name__}."
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        if lr_schedule is not None and "lr_schedule" in checkpoint:
            lr_schedule.load_state_dict(checkpoint["lr_schedule"])
        if loss_scaler is not None and checkpoint.get("scaler"):
            loss_scaler.load_state_dict(checkpoint["scaler"])
        args.start_epoch = epoch_val + 1
        logger.info(
            "Restored optimizer, scheduler, and start_epoch=%d", args.start_epoch
        )
