# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import re
from types import SimpleNamespace
from typing import Any, List, Tuple

_HYDRA_NOW_RE = re.compile(r"^\$\{\s*now:[^${}]*\}$")


def _extract_interpolation_spans(value: str) -> List[str]:
    """Extract all balanced `${...}` interpolation spans (including nested ones)."""
    spans: List[str] = []
    i = 0
    n = len(value)
    while i < n - 1:
        if value[i] == "$" and value[i + 1] == "{":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if value[j] == "\\" and j + 1 < n:
                    j += 2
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
            span = value[i:j]
            spans.append(span)
            i += 2
            continue
        i += 1
    return spans


def _check_string_for_resolvers(
    value: str, path: Tuple[str, ...], *, allow_hydra_now: bool
) -> None:
    for span in _extract_interpolation_spans(value):
        if ":" not in span:
            continue
        if (
            allow_hydra_now
            and path
            and path[0] == "hydra"
            and _HYDRA_NOW_RE.fullmatch(span)
        ):
            continue
        dotted = ".".join(path) or "<root>"
        raise ValueError(
            f"Disallowed OmegaConf resolver interpolation in config field "
            f"{dotted!r}: {value!r}"
        )


def _walk_unresolved(obj: Any, path: Tuple[str, ...]) -> None:
    if isinstance(obj, str):
        _check_string_for_resolvers(obj, path, allow_hydra_now=True)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            if isinstance(k, str):
                _check_string_for_resolvers(k, path + (key_str,), allow_hydra_now=True)
            _walk_unresolved(v, path + (key_str,))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _walk_unresolved(item, path + (str(idx),))
    elif isinstance(obj, SimpleNamespace):
        _walk_unresolved(vars(obj), path)


def validate_no_unsafe_resolvers(cfg: Any, omegaconf_module: Any = None) -> None:
    """Reject OmegaConf resolver interpolations before resolving config values."""
    if omegaconf_module is not None and hasattr(omegaconf_module, "is_config"):
        if omegaconf_module.is_config(cfg):
            raw = omegaconf_module.to_container(cfg, resolve=False)
            _walk_unresolved(raw, ())
            return
    _walk_unresolved(cfg, ())
