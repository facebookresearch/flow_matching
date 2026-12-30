# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import ipaddress
import logging
import os
import re
import secrets
import socket
import stat
import time
import unicodedata
from contextlib import nullcontext
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union
from urllib.parse import urlparse

import torch
from training.checkpoint_download import (
    _extract_hash_prefix,
    _extract_safe_filename,
    open_regular_file_readonly_nofollow as _open_regular_checkpoint_readonly,
    redact_checkpoint_url as _redact_checkpoint_url,
)
from training.distributed_mode import is_main_process

logger = logging.getLogger(__name__)

_STALE_TMP_MAX_AGE_SECONDS = 3600.0
_EPOCH_CKPT_NAME_RE = re.compile(r"^checkpoint(?:-[0-9]+)?\.pth$")
_THIS_NETWORK_V4 = ipaddress.IPv4Network("0.0.0.0/8")
_METADATA_V4 = frozenset({ipaddress.IPv4Address("100.100.100.200")})
_METADATA_V6 = frozenset(
    {
        ipaddress.IPv6Address("fd00:ec2::254"),
        ipaddress.IPv6Address("fd20:ce::254"),
    }
)
_IPV4_COMPAT_NET = ipaddress.IPv6Network("::/96")
_SIIT_TRANSLATED_NET = ipaddress.IPv6Network("::ffff:0:0:0/96")
_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_USE_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
_DISALLOWED_HOSTNAMES = (
    "localhost",
    "metadata.google.internal",
    "metadata",
    "metadata.goog",
)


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
        is_v4_wrapper = isinstance(cand, ipaddress.IPv6Address) and (
            cand.ipv4_mapped is not None
            or cand in _IPV4_COMPAT_NET
            or cand in _SIIT_TRANSLATED_NET
            or cand in _NAT64_WELL_KNOWN_NET
        )
        if (
            cand.is_loopback
            or cand.is_link_local
            or cand.is_unspecified
            or cand.is_multicast
            or (cand.is_reserved and not is_v4_wrapper)
        ):
            return True
        if isinstance(cand, ipaddress.IPv6Address) and cand.is_site_local:
            return True
        if isinstance(cand, ipaddress.IPv4Address) and (
            cand in _THIS_NETWORK_V4 or cand in _METADATA_V4
        ):
            return True
    return False


def _validate_checkpoint_url(url: str, *, allow_query: bool = False) -> str:
    redacted = _redact_checkpoint_url(url, assume_url=True)
    if any(unicodedata.category(ch) == "Cc" or ch.isspace() for ch in url):
        raise ValueError(
            f"Checkpoint URL must not contain whitespace or control characters: {redacted!r}"
        )
    try:
        parsed = urlparse(url)
    except ValueError:
        # urllib's NFKC netloc error would echo the raw userinfo.
        raise ValueError(f"Checkpoint URL is malformed: {redacted!r}") from None
    # WHATWG parsers (such as many proxies) end the authority at a backslash, urllib
    # does not, so a backslash in urllib's netloc means the two disagree on the host.
    if "\\" in parsed.netloc:
        raise ValueError(
            f"Checkpoint URL host must not contain backslashes: {redacted!r}"
        )
    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise ValueError(
            f"Insecure or unsupported checkpoint URL {redacted!r}; "
            "use an 'https://' URL or a local file path."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Checkpoint URL must not contain credentials: {redacted!r}")
    if not allow_query and (
        parsed.query or parsed.fragment or parsed.params or ";" in parsed.path
    ):
        raise ValueError(
            "Checkpoint URL must not contain query parameters, path parameters, or fragments "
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
            "Loopback, link-local, metadata, multicast, reserved, site-local, or "
            f"unspecified IP is not allowed: {hostname!r}"
        )
    return url


def _validate_download_hop(url: str) -> str:
    # Server-issued redirect targets (such as Hugging Face and GitHub release asset
    # signed CDN URLs) legitimately carry query parameters and are never persisted or
    # logged; only the user-supplied URL must be query-free.
    return _validate_checkpoint_url(url, allow_query=True)


def _expected_url_hash_prefix(url: str) -> Optional[str]:
    return _extract_hash_prefix(_extract_safe_filename(url))


def _torch_load_mmap_requested() -> bool:
    # torch.load(mmap=None) follows torch.utils.serialization.config.load.mmap on newer
    # PyTorch, and an mmap load needs a file path (a file object raises ValueError).
    serialization = getattr(torch.utils, "serialization", None)
    load_config = getattr(getattr(serialization, "config", None), "load", None)
    return bool(getattr(load_config, "mmap", False))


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
            from training.checkpoint_download import (
                _sha256_stream,
                _stat_identity,
                download_https_checkpoint,
                VerifiedCheckpointPath,
            )

            def _content_stamp(fileobj: BinaryIO) -> Any:
                # Size and mtime change when the open inode is rewritten in place.
                # (ctime also changes when the path is merely replaced, which is harmless.)
                st = os.fstat(fileobj.fileno())
                return (st.st_size, st.st_mtime_ns)

            def _verified_digest(raw: Path, opened: Any) -> Optional[str]:
                # Reuse the digest download_https_checkpoint computed if `opened` is that
                # exact unchanged inode (avoids a second full read); otherwise re-hash.
                if (
                    isinstance(raw, VerifiedCheckpointPath)
                    and raw.verified_stat == opened
                ):
                    return raw.sha256
                return None

            _validate_checkpoint_url(resume_str)
            expected_hash_prefix = _expected_url_hash_prefix(resume_str)
            dist_ready = (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            )
            if not dist_ready:
                raw_dl = download_https_checkpoint(
                    resume_str,
                    url_validator=_validate_download_hop,
                    ip_checker=_is_disallowed_ip,
                )
                # Open once with O_NOFOLLOW | O_NONBLOCK + S_ISREG, reuse the verified
                # digest when the inode is unchanged, and verify content stamp after load.
                dl_path = raw_dl.parent.resolve() / raw_dl.name
                with _open_regular_checkpoint_readonly(dl_path) as fp:
                    opened = _stat_identity(os.fstat(fp.fileno()))
                    stamp = _content_stamp(fp)
                    if expected_hash_prefix is not None:
                        actual_digest = _verified_digest(raw_dl, opened)
                        if actual_digest is None:
                            actual_digest = _sha256_stream(fp)
                            fp.seek(0)
                        if not actual_digest.startswith(expected_hash_prefix):
                            raise RuntimeError(
                                f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                                f"failed SHA256 check on load (expected prefix "
                                f"{expected_hash_prefix!r}, got "
                                f"{actual_digest[:len(expected_hash_prefix)]!r})."
                            )
                    loaded_nd = torch.load(fp, map_location="cpu", weights_only=True)
                    if _content_stamp(fp) != stamp:
                        raise RuntimeError(
                            f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                            "changed while it was being loaded."
                        )
                    return loaded_nd
            else:
                status: List[Any] = [None, None, None, None]
                rank0_exc: Optional[BaseException] = None
                rank0_fp: Optional[BinaryIO] = None
                local_host = socket.gethostname()
                try:
                    if is_main_process():
                        try:
                            raw_dl = download_https_checkpoint(
                                resume_str,
                                url_validator=_validate_download_hop,
                                ip_checker=_is_disallowed_ip,
                            )
                            # Resolve parent directory symlinks without dereferencing
                            # the leaf so O_NOFOLLOW still rejects a leaf symlink on rank 0.
                            dl_path = raw_dl.parent.resolve() / raw_dl.name
                            rank0_fp = _open_regular_checkpoint_readonly(dl_path)
                            st0 = os.fstat(rank0_fp.fileno())
                            known0 = _verified_digest(raw_dl, _stat_identity(st0))
                            if known0 is not None:
                                digest0 = known0
                            else:
                                digest0 = _sha256_stream(rank0_fp)
                                rank0_fp.seek(0)
                            if (
                                expected_hash_prefix is not None
                                and not digest0.startswith(expected_hash_prefix)
                            ):
                                raise RuntimeError(
                                    f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                                    f"failed SHA256 check on rank 0 load (expected prefix "
                                    f"{expected_hash_prefix!r}, got "
                                    f"{digest0[:len(expected_hash_prefix)]!r})."
                                )
                            status[0] = str(dl_path)
                            status[1] = digest0
                            status[2] = (
                                local_host,
                                st0.st_dev,
                                st0.st_ino,
                                st0.st_size,
                                st0.st_mtime_ns,
                            )
                        except Exception as exc:
                            if rank0_fp is not None:
                                rank0_fp.close()
                                rank0_fp = None
                            rank0_exc = exc
                            status[3] = f"{type(exc).__name__}: {exc}"
                    torch.distributed.broadcast_object_list(status, src=0)
                    if status[3] is not None:
                        if rank0_exc is not None:
                            raise rank0_exc
                        raise RuntimeError(
                            f"Rank 0 failed to download checkpoint {_redact_checkpoint_url(resume_str)!r}: {status[3]}"
                        )

                    loaded: Optional[Dict[str, Any]] = None
                    local_exc: Optional[BaseException] = None
                    local_err: Optional[str] = None
                    try:
                        if rank0_fp is not None:
                            loaded = torch.load(
                                rank0_fp, map_location="cpu", weights_only=True
                            )
                            if _content_stamp(rank0_fp) != (
                                st0.st_size,
                                st0.st_mtime_ns,
                            ):
                                raise RuntimeError(
                                    f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                                    "changed while rank 0 was loading it."
                                )
                        else:
                            # A leaf symlink at rank 0's path (e.g. a node-local cache on a
                            # peer node) goes through download_https_checkpoint, which treats
                            # it as a cache miss instead of failing on O_NOFOLLOW below.
                            reused_path = (
                                status[0] is not None
                                and os.path.isfile(status[0])
                                and not os.path.islink(status[0])
                            )
                            if reused_path:
                                cached_path = Path(status[0])
                            else:
                                cached_path = download_https_checkpoint(
                                    resume_str,
                                    url_validator=_validate_download_hop,
                                    ip_checker=_is_disallowed_ip,
                                )
                            # Open once without following symlinks or blocking on FIFOs and
                            # use that exact file descriptor for fstat identity, optional
                            # SHA-256 verification, and torch.load() (zero TOCTOU window).
                            expected_digest = status[1]
                            needs_refresh = False
                            with _open_regular_checkpoint_readonly(cached_path) as fp:
                                st_local = os.fstat(fp.fileno())
                                same_host_same_inode = (
                                    status[2] is not None
                                    and (
                                        local_host,
                                        st_local.st_dev,
                                        st_local.st_ino,
                                        st_local.st_size,
                                        st_local.st_mtime_ns,
                                    )
                                    == status[2]
                                )
                                if (
                                    not same_host_same_inode
                                    and expected_digest is not None
                                ):
                                    actual_digest = _sha256_stream(fp)
                                    if actual_digest != expected_digest:
                                        if reused_path and not is_main_process():
                                            # Peer node may hold a stale local cache at the same
                                            # pathname as rank 0's download; refresh once before failing.
                                            needs_refresh = True
                                        else:
                                            raise RuntimeError(
                                                f"Checkpoint digest mismatch across DDP ranks for "
                                                f"{_redact_checkpoint_url(resume_str)!r} "
                                                f"(rank 0: {expected_digest[:12]}, "
                                                f"rank {torch.distributed.get_rank()}: {actual_digest[:12]})."
                                            )
                                    else:
                                        fp.seek(0)
                                if not needs_refresh:
                                    loaded = torch.load(
                                        fp, map_location="cpu", weights_only=True
                                    )
                                    if _content_stamp(fp) != (
                                        st_local.st_size,
                                        st_local.st_mtime_ns,
                                    ):
                                        raise RuntimeError(
                                            f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                                            f"changed while rank {torch.distributed.get_rank()} "
                                            "was loading it."
                                        )
                            if needs_refresh:
                                fresh_path = download_https_checkpoint(
                                    resume_str,
                                    url_validator=_validate_download_hop,
                                    ip_checker=_is_disallowed_ip,
                                )
                                with _open_regular_checkpoint_readonly(
                                    fresh_path
                                ) as fresh_fp:
                                    fresh_stamp = _content_stamp(fresh_fp)
                                    fresh_digest = _sha256_stream(fresh_fp)
                                    if (
                                        expected_digest is not None
                                        and fresh_digest != expected_digest
                                    ):
                                        raise RuntimeError(
                                            f"Checkpoint digest mismatch across DDP ranks for "
                                            f"{_redact_checkpoint_url(resume_str)!r} "
                                            f"(rank 0: {expected_digest[:12]}, "
                                            f"rank {torch.distributed.get_rank()}: {fresh_digest[:12]})."
                                        )
                                    fresh_fp.seek(0)
                                    loaded = torch.load(
                                        fresh_fp, map_location="cpu", weights_only=True
                                    )
                                    if _content_stamp(fresh_fp) != fresh_stamp:
                                        raise RuntimeError(
                                            f"Downloaded checkpoint {_redact_checkpoint_url(resume_str)!r} "
                                            f"changed while rank {torch.distributed.get_rank()} "
                                            "was loading it."
                                        )
                    except Exception as exc:
                        local_exc = exc
                        local_err = (
                            f"rank {torch.distributed.get_rank()}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                finally:
                    if rank0_fp is not None:
                        rank0_fp.close()

                peer_errors: List[Optional[str]] = [
                    None
                ] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(peer_errors, local_err)
                failed_peers = [err for err in peer_errors if err is not None]
                if failed_peers:
                    if local_exc is not None:
                        raise local_exc
                    raise RuntimeError(
                        f"Distributed checkpoint load failed for {_redact_checkpoint_url(resume_str)!r}: "
                        f"{'; '.join(failed_peers)}"
                    )
                if loaded is None:
                    raise RuntimeError(
                        f"Distributed checkpoint load returned no data for {_redact_checkpoint_url(resume_str)!r}."
                    )
                return loaded
        # Local checkpoints follow user symlinks but never block on FIFOs or read devices.
        with _open_regular_checkpoint_readonly(
            Path(resume_str), follow_symlinks=True
        ) as local_fp:
            if _torch_load_mmap_requested():
                # The open file is a regular file; mmap loads still need its path.
                return torch.load(resume_str, map_location="cpu", weights_only=True)
            return torch.load(local_fp, map_location="cpu", weights_only=True)


def save_on_master(*args, **kwargs) -> None:
    if not is_main_process():
        return
    raw_target: Any = None
    use_kw_f = False
    if len(args) >= 2 and isinstance(args[1], (str, os.PathLike)):
        raw_target = args[1]
    elif "f" in kwargs and isinstance(kwargs["f"], (str, os.PathLike)):
        raw_target = kwargs["f"]
        use_kw_f = True

    if raw_target is not None:
        target_path = Path(os.fspath(raw_target))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        if _EPOCH_CKPT_NAME_RE.fullmatch(target_path.name):
            owned_tmp_re = re.compile(
                r"^\.checkpoint(?:-[0-9]+)?\.pth\.[0-9]+\.[0-9a-f]{12}\.tmp$"
            )
        else:
            owned_tmp_re = re.compile(
                rf"^\.{re.escape(target_path.name)}\.[0-9]+\.[0-9a-f]{{12}}\.tmp$"
            )
        try:
            entries = list(target_path.parent.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not owned_tmp_re.fullmatch(entry.name):
                continue
            try:
                st = entry.lstat()
                if (
                    stat.S_ISREG(st.st_mode)
                    and now - st.st_mtime > _STALE_TMP_MAX_AGE_SECONDS
                ):
                    entry.unlink()
            except OSError:
                pass
        tmp_path: Optional[Path] = (
            target_path.parent
            / f".{target_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        )
        created = False
        try:
            with open(tmp_path, "xb") as tmp_file:
                created = True
                if use_kw_f:
                    save_kwargs = dict(kwargs)
                    save_kwargs["f"] = tmp_file
                    torch.save(*args, **save_kwargs)
                else:
                    torch.save(args[0], tmp_file, *args[2:], **kwargs)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target_path)
            created = False
        finally:
            if created and tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return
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
) -> Optional[int]:
    """Load ``args.resume`` and return the checkpoint's epoch (``None`` when absent or invalid)."""
    if not args.resume:
        return None

    checkpoint = _load_checkpoint(args.resume)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(
            f"Checkpoint {_redact_checkpoint_url(args.resume)!r} must be a dict containing a 'model' key."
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
        if type(epoch_val) is not int or epoch_val < 0:
            raise ValueError(
                f"Checkpoint 'epoch' must be a non-negative int, got {epoch_val!r}."
            )

    model_without_ddp.load_state_dict(checkpoint["model"])
    logger.info("Resumed checkpoint %s", _redact_checkpoint_url(args.resume))
    raw_epoch = checkpoint.get("epoch")
    checkpoint_epoch = raw_epoch if type(raw_epoch) is int and raw_epoch >= 0 else None

    if not restore_training_state or optimizer is None:
        return checkpoint_epoch

    optimizer.load_state_dict(checkpoint["optimizer"])
    if lr_schedule is not None and "lr_schedule" in checkpoint:
        lr_schedule.load_state_dict(checkpoint["lr_schedule"])
    if loss_scaler is not None and checkpoint.get("scaler"):
        loss_scaler.load_state_dict(checkpoint["scaler"])
    args.start_epoch = checkpoint["epoch"] + 1
    logger.info("Restored optimizer, scheduler, and start_epoch=%d", args.start_epoch)
    return checkpoint_epoch
