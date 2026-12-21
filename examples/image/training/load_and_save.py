# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import ipaddress
import logging
import os
import socket
import unicodedata
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse, urlunparse

import torch
from training.distributed_mode import is_main_process

logger = logging.getLogger(__name__)

_THIS_NETWORK_V4 = ipaddress.IPv4Network("0.0.0.0/8")
_METADATA_V4 = frozenset({ipaddress.IPv4Address("100.100.100.200")})
_METADATA_V6 = frozenset({ipaddress.IPv6Address("fd00:ec2::254")})
_IPV4_COMPAT_NET = ipaddress.IPv6Network("::/96")
_SIIT_TRANSLATED_NET = ipaddress.IPv6Network("::ffff:0:0:0/96")
_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_USE_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
_DISALLOWED_HOSTNAMES = ("localhost", "metadata.google.internal")


def _redact_checkpoint_url(value: Any) -> Any:
    if not isinstance(value, str) or "://" not in value:
        return value
    parsed = urlparse(value)
    netloc = parsed.hostname or ""
    if ":" in netloc:
        netloc = f"[{netloc}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunparse(parsed._replace(netloc=netloc, query="", fragment=""))


def _serialized_args(args: Any) -> Dict[str, Any]:
    data = dict(vars(args)) if isinstance(args, argparse.Namespace) else dict(args)
    if "resume" in data:
        data["resume"] = _redact_checkpoint_url(data["resume"])
    return data


def _parse_ip_literal(
    host: str,
) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Parse canonical IPv4/IPv6 as well as shorthand/decimal/hex/octal IPv4 forms."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(host)
    except OSError:
        return None
    return ipaddress.IPv4Address(packed)


def _is_disallowed_ip(
    ip: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
) -> bool:
    candidates: List[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _METADATA_V6 or ip in _NAT64_LOCAL_USE_NET:
            return True
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)
        if (
            ip in _IPV4_COMPAT_NET
            or ip in _SIIT_TRANSLATED_NET
            or ip in _NAT64_WELL_KNOWN_NET
        ):
            candidates.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    for cand in candidates:
        if cand.is_loopback or cand.is_link_local or cand.is_unspecified:
            return True
        if isinstance(cand, ipaddress.IPv4Address) and (
            cand in _THIS_NETWORK_V4 or cand in _METADATA_V4
        ):
            return True
    return False


def _validate_checkpoint_url(url: str, *, allow_query: bool = False) -> str:
    redacted = _redact_checkpoint_url(url)
    if any(unicodedata.category(ch) == "Cc" or ch.isspace() for ch in url):
        raise ValueError(
            f"Checkpoint URL must not contain whitespace or control characters: {redacted!r}"
        )
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise ValueError(
            f"Insecure or unsupported checkpoint URL {redacted!r}; "
            "use an 'https://' URL or a local file path."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Checkpoint URL must not contain credentials: {redacted!r}")
    if not allow_query and (parsed.query or parsed.fragment):
        raise ValueError(
            "Checkpoint URL must not contain query parameters or fragments "
            f"(to prevent credential leakage): {redacted!r}"
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            f"Checkpoint URL contains an invalid port: {redacted!r}"
        ) from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Checkpoint URL port out of range: {port}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Checkpoint URL must include a valid host: {redacted!r}")
    if "%" in hostname:
        raise ValueError(
            f"Checkpoint URL host must not contain zone identifiers: {hostname!r}"
        )
    if ":" not in hostname:
        try:
            hostname_ascii = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise ValueError(
                f"Checkpoint URL contains an invalid hostname: {hostname!r}"
            ) from exc
    else:
        if not hostname.isascii():
            raise ValueError(
                f"Checkpoint URL contains an invalid IPv6 host: {hostname!r}"
            )
        hostname_ascii = hostname
    host_lower = hostname_ascii.lower().rstrip(".")
    if not host_lower:
        raise ValueError(f"Checkpoint URL must include a valid host: {redacted!r}")
    if any(
        host_lower == blocked or host_lower.endswith(f".{blocked}")
        for blocked in _DISALLOWED_HOSTNAMES
    ):
        raise ValueError(f"Disallowed checkpoint host: {hostname!r}")
    ip = _parse_ip_literal(host_lower)
    if ip is not None and _is_disallowed_ip(ip):
        raise ValueError(
            f"Loopback, link-local, metadata, or unspecified IP is not allowed: {hostname!r}"
        )
    return url


def _validate_download_hop(url: str) -> str:
    # Server-issued redirect targets (such as Hugging Face and GitHub release asset
    # signed CDN URLs) legitimately carry query parameters and are never persisted or
    # logged; only the user-supplied URL must be query-free.
    return _validate_checkpoint_url(url, allow_query=True)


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
            from training.checkpoint_download import download_https_checkpoint

            _validate_checkpoint_url(resume_str)
            dist_ready = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            if not dist_ready:
                cached_path = download_https_checkpoint(
                    resume_str,
                    url_validator=_validate_download_hop,
                    ip_checker=_is_disallowed_ip,
                )
            else:
                status: List[Optional[str]] = [None, None]
                rank0_exc: Optional[BaseException] = None
                if is_main_process():
                    try:
                        status[0] = str(
                            download_https_checkpoint(
                                resume_str,
                                url_validator=_validate_download_hop,
                                ip_checker=_is_disallowed_ip,
                            )
                        )
                    except Exception as exc:
                        rank0_exc = exc
                        status[1] = f"{type(exc).__name__}: {exc}"
                torch.distributed.broadcast_object_list(status, src=0)
                if status[1] is not None:
                    if rank0_exc is not None:
                        raise rank0_exc
                    raise RuntimeError(
                        f"Rank 0 failed to download checkpoint {_redact_checkpoint_url(resume_str)!r}: {status[1]}"
                    )

                loaded: Optional[Dict[str, Any]] = None
                local_exc: Optional[BaseException] = None
                local_err: Optional[str] = None
                try:
                    if status[0] is not None and os.path.isfile(status[0]):
                        cached_path = Path(status[0])
                    else:
                        cached_path = download_https_checkpoint(
                            resume_str,
                            url_validator=_validate_download_hop,
                            ip_checker=_is_disallowed_ip,
                        )
                    loaded = torch.load(
                        cached_path, map_location="cpu", weights_only=True
                    )
                except Exception as exc:
                    local_exc = exc
                    local_err = (
                        f"rank {torch.distributed.get_rank()}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                peer_errors: List[Optional[str]] = [
                    None
                ] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(peer_errors, local_err)
                failed_peers = [err for err in peer_errors if err is not None]
                if failed_peers:
                    if local_exc is not None:
                        raise local_exc
                    raise RuntimeError(
                        f"Distributed checkpoint load failed for {resume_str!r}: "
                        f"{'; '.join(failed_peers)}"
                    )
                if loaded is None:
                    raise RuntimeError(
                        f"Distributed checkpoint load returned no data for {resume_str!r}."
                    )
                return loaded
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

    eval_only = bool(getattr(args, "eval_only", False))
    restore_training_state = (
        not eval_only
        and "epoch" in checkpoint
        and optimizer is not None
        and "optimizer" in checkpoint
    )
    if restore_training_state:
        epoch_val = checkpoint["epoch"]
        if type(epoch_val) is not int:
            raise ValueError(
                f"Checkpoint 'epoch' must be an int, got {type(epoch_val).__name__}."
            )

    model_without_ddp.load_state_dict(checkpoint["model"])
    logger.info("Resumed checkpoint %s", _redact_checkpoint_url(args.resume))

    if not restore_training_state or optimizer is None:
        return

    optimizer.load_state_dict(checkpoint["optimizer"])
    if lr_schedule is not None and "lr_schedule" in checkpoint:
        lr_schedule.load_state_dict(checkpoint["lr_schedule"])
    if loss_scaler is not None and checkpoint.get("scaler"):
        loss_scaler.load_state_dict(checkpoint["scaler"])
    args.start_epoch = checkpoint["epoch"] + 1
    logger.info("Restored optimizer, scheduler, and start_epoch=%d", args.start_epoch)
