# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import re
import sys
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Any, List, Optional, Set, Tuple

_HYDRA_NOW_RE = re.compile(r"^\$\{\s*now:[^${}]*\}$")
_UNSET = object()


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


def _omegaconf_modules(omegaconf_module: Any) -> Tuple[Any, ...]:
    mods: List[Any] = []
    if omegaconf_module is not None:
        mods.append(omegaconf_module)
    oc_pkg = sys.modules.get("omegaconf")
    real_oc = getattr(oc_pkg, "OmegaConf", None) if oc_pkg is not None else None
    if real_oc is not None and real_oc not in mods:
        mods.append(real_oc)
    return tuple(mods)


def _omegaconf_value_node_type() -> Any:
    nodes_mod = sys.modules.get("omegaconf.nodes")
    if nodes_mod is not None:
        return getattr(nodes_mod, "ValueNode", None)
    return None


def _walk_unresolved(
    obj: Any,
    path: Tuple[str, ...],
    omegaconf_modules: Tuple[Any, ...] = (),
    seen: Optional[Set[int]] = None,
) -> None:
    if isinstance(obj, str):
        _check_string_for_resolvers(obj, path, allow_hydra_now=True)
        return
    if obj is None or isinstance(obj, (bool, int, float, bytes, bytearray)):
        return

    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)
    try:
        for oc in omegaconf_modules:
            if hasattr(oc, "is_config") and oc.is_config(obj):
                raw = oc.to_container(obj, resolve=False)
                _walk_unresolved(raw, path, omegaconf_modules, seen)
                get_root = getattr(obj, "_get_root", None)
                if callable(get_root):
                    root = get_root()
                    if root is not None and root is not obj:
                        _walk_unresolved(root, (), omegaconf_modules, seen)
                return

        value_node_cls = _omegaconf_value_node_type()
        if value_node_cls is not None and isinstance(obj, value_node_cls):
            _walk_unresolved(obj._val, path, omegaconf_modules, seen)
            get_root = getattr(obj, "_get_root", None)
            if callable(get_root):
                root = get_root()
                if root is not None and root is not obj:
                    _walk_unresolved(root, (), omegaconf_modules, seen)
            return

        if isinstance(obj, Mapping):
            for k, v in obj.items():
                key_str = str(k)
                if isinstance(k, str):
                    _check_string_for_resolvers(
                        k, path + (key_str,), allow_hydra_now=True
                    )
                _walk_unresolved(v, path + (key_str,), omegaconf_modules, seen)
        elif isinstance(obj, Sequence):
            for idx, item in enumerate(obj):
                _walk_unresolved(item, path + (str(idx),), omegaconf_modules, seen)
        elif isinstance(obj, AbstractSet):
            for idx, item in enumerate(obj):
                _walk_unresolved(item, path + (str(idx),), omegaconf_modules, seen)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            visited_fields = set()
            for f in dataclasses.fields(obj):
                visited_fields.add(f.name)
                val = getattr(obj, f.name, _UNSET)
                if val is not _UNSET:
                    _walk_unresolved(val, path + (f.name,), omegaconf_modules, seen)
            if hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if k not in visited_fields:
                        _walk_unresolved(v, path + (str(k),), omegaconf_modules, seen)
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            _walk_unresolved(vars(obj), path, omegaconf_modules, seen)
    finally:
        seen.remove(obj_id)


def validate_no_unsafe_resolvers(cfg: Any, omegaconf_module: Any = None) -> None:
    """Reject OmegaConf resolver interpolations before resolving config values."""
    _walk_unresolved(cfg, (), _omegaconf_modules(omegaconf_module), set())
