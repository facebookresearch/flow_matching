# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import io
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import torch
from logic.flow import SourceDistribution
from model import Transformer
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def _open_regular_checkpoint_readonly(path: Path) -> BinaryIO:
    # Follow symlinks (users commonly link checkpoints into run dirs), but never block
    # on or read from a FIFO or device: O_NONBLOCK returns immediately and fstat()
    # rejects any non-regular file (direct or via symlink).
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Checkpoint at {path} must be a regular file.")
        if hasattr(os, "O_NONBLOCK") and hasattr(os, "set_blocking"):
            os.set_blocking(fd, True)
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _quote_omegaconf_resolver_arg(value: str) -> str:
    """Quote a string as a single OmegaConf double-quoted resolver argument."""
    # Escape backslashes and double quotes ONLY outside balanced `${...}` spans so
    # nested interpolations like `${oc.select:missing,"fallback"}` remain valid,
    # use `\Z` (not `$`) so trailing `\\\n` is not corrupted, and escape literal
    # `???` so OmegaConf does not parse it as MISSING.
    if value == "???":
        # OmegaConf 2.4+ parses unescaped "???" inside resolver args as MISSING
        # (and unescapes "\???"), whereas OmegaConf 2.3.x keeps "???" literal.
        import omegaconf as _oc

        ver = tuple(
            int(p) for p in re.findall(r"\d+", getattr(_oc, "__version__", ""))[:2]
        )
        return r'"\???"' if ver >= (2, 4) else '"???"'
    parts: list[str] = []
    lit_start = 0
    i = 0
    n = len(value)
    while i < n:
        if value[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if value[i] == "$" and i + 1 < n and value[i + 1] == "{":
            # Scan balanced `${...}` span while tracking quoted `'...'` / `"..."` strings
            # so quoted `{` or `}` inside resolver arguments do not shift brace depth.
            span_start = i
            depth = 1
            in_quote: str = ""
            j = i + 2
            while j < n and depth > 0:
                if value[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if in_quote:
                    if value[j] == in_quote:
                        in_quote = ""
                    j += 1
                    continue
                if value[j] in ("'", '"'):
                    in_quote = value[j]
                    j += 1
                    continue
                if value[j] == "$" and j + 1 < n and value[j + 1] == "{":
                    depth += 1
                    j += 2
                    continue
                if value[j] == "{":
                    depth += 1
                elif value[j] == "}":
                    depth -= 1
                j += 1
            if depth == 0:
                if span_start > lit_start:
                    lit = value[lit_start:span_start]
                    parts.append(
                        re.sub(r'(\\+)(?=")', lambda m: m.group(1) * 2, lit).replace(
                            '"', r"\""
                        )
                    )
                parts.append(value[span_start:j])
                lit_start = j
                i = j
                continue
        i += 1
    if lit_start < n:
        lit = value[lit_start:]
        parts.append(
            re.sub(r'(\\+)(?="|\Z)', lambda m: m.group(1) * 2, lit).replace('"', r"\"")
        )
    escaped = "".join(parts)
    return f'"{escaped}"'


def _quote_hydra_single_override(value: str) -> str:
    """Quote a string as a single-quoted Hydra override value without corrupting backslashes."""
    escaped = re.sub(r"(\\+)(?='|\Z)", lambda m: m.group(1) * 2, value).replace(
        "'", r"\'"
    )
    return f"'{escaped}'"


def _safe_output_subdir_resolver(_config, _parent, _node, args, _args_str):
    """OmegaConf resolver that disables Hydra output_subdir writes on existing checkpoint dirs."""
    output_dir, requested_subdir = args[0], args[1]
    load_dir = args[2] if len(args) > 2 else None
    if requested_subdir is None:
        return None
    if output_dir:
        out_path = Path(str(output_dir))
        if (out_path / "checkpoints" / "checkpoint.pth").is_file():
            return None
        if load_dir:
            root_dir, ckpt_path = _resolve_root_and_checkpoint(str(load_dir))
            if ckpt_path.is_file() and root_dir.resolve() == out_path.resolve():
                return None
    return requested_subdir


def _resolve_root_and_checkpoint(work_dir: str) -> tuple:
    work_path = Path(work_dir)
    if work_path.is_file() or (not work_path.is_dir() and work_path.suffix == ".pth"):
        root_dir = (
            work_path.parents[1]
            if work_path.parent.name == "checkpoints"
            else work_path.parent
        )
        return root_dir, work_path
    return work_path, work_path / "checkpoints" / "checkpoint.pth"


_MAX_CONFIG_YAML_BYTES = 10 * 1024 * 1024


def _read_regular_text_bounded(
    path: Path, *, max_bytes: int = _MAX_CONFIG_YAML_BYTES
) -> str:
    """Read a UTF-8 config file following user symlinks without blocking on FIFOs."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except FileNotFoundError:
        # A dangling symlink is a broken config, not a missing one: never let
        # callers fall back to another config file.
        if os.path.islink(path):
            raise ValueError(f"Config file at {path} is a dangling symlink.") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Config file at {path} must be a regular file.")
        if hasattr(os, "O_NONBLOCK") and hasattr(os, "set_blocking"):
            os.set_blocking(fd, True)
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            raw = fp.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError(
                    f"Config file at {path} exceeded maximum allowed size ({max_bytes} bytes)."
                )
            return raw.decode("utf-8")
    finally:
        if fd >= 0:
            os.close(fd)


def _parse_cfg_text(yaml_text: str, path: Path) -> OmegaConf:
    """Parse config text read from path; YAML errors still name the file."""
    stream = io.StringIO(yaml_text)
    # PyYAML reports getattr(stream, "name", "<file>") in error marks.
    setattr(stream, "name", os.path.abspath(path))
    return OmegaConf.load(stream)


def load_cfg_from_path(work_dir: str) -> OmegaConf:
    root_dir, _ = _resolve_root_and_checkpoint(work_dir)
    cfg_path = root_dir / "checkpoints" / "run_config.yaml"
    try:
        yaml_text = _read_regular_text_bounded(cfg_path)
    except FileNotFoundError:
        cfg_path = root_dir / ".hydra/config.yaml"
        yaml_text = _read_regular_text_bounded(cfg_path)
    return _parse_cfg_text(yaml_text, cfg_path)


def load_model_from_path(
    work_dir: str,
    source_distribution: SourceDistribution,
    device: torch.device,
    vocab_size: int,
    cfg: OmegaConf,
    *,
    wrap_ddp: bool = False,
) -> nn.Module:
    _, ckpt_path = _resolve_root_and_checkpoint(work_dir)

    model: nn.Module = Transformer(
        config=cfg, vocab_size=vocab_size, masked=source_distribution.masked
    ).to(device)
    if (
        wrap_ddp
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        ddp_device_ids = [device] if device.type == "cuda" else None
        model = DDP(model, device_ids=ddp_device_ids)

    with _open_regular_checkpoint_readonly(ckpt_path) as ckpt_fp:
        loaded_state = torch.load(ckpt_fp, map_location=device, weights_only=True)
    if not isinstance(loaded_state, dict) or "model" not in loaded_state:
        raise ValueError(
            f"Checkpoint at {ckpt_path} must be a dict containing a 'model' key."
        )
    target = model.module if isinstance(model, DDP) else model
    target.load_state_dict(loaded_state["model"])

    return model


@dataclass
class WorkDirectory:
    root: Path = field(metadata={"help": "Root work directory"})
    checkpoint: Path = field(metadata={"help": "Checkpoint directory"})
    samples: Path = field(metadata={"help": "Samples directory"})


def get_work_dirs(work_dir: str, rank: int) -> WorkDirectory:
    root_dir, checkpoint_path = _resolve_root_and_checkpoint(work_dir)
    sample_dir = root_dir / "samples"

    if rank == 0:
        sample_dir.mkdir(exist_ok=True, parents=True)
        checkpoint_path.parent.mkdir(exist_ok=True, parents=True)

    return WorkDirectory(root=root_dir, checkpoint=checkpoint_path, samples=sample_dir)
