# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import re
import sys
import types
from collections.abc import Mapping, Sequence, Set as AbstractSet
from typing import Any, List, Optional, Set, Tuple

_HYDRA_NOW_RE = re.compile(r"^\$\{\s*now:[^${}]*\}$")
_UNSET = object()


def _extract_interpolation_spans(value: str) -> List[str]:
    """Extract all balanced `${...}` interpolation spans in linear O(N) time."""
    spans: List[str] = []
    stack: List[Tuple[str, int]] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "$" and i + 1 < n and value[i + 1] == "{":
            stack.append(("interp", i))
            i += 2
            continue
        if ch == "{":
            stack.append(("brace", i))
            i += 1
            continue
        if ch == "}" and stack:
            kind, start = stack.pop()
            if kind == "interp":
                spans.append(value[start : i + 1])
            i += 1
            continue
        i += 1
    # Unclosed `${...` spans: emit only the outermost unclosed span once so malformed
    # inputs like `"${" * 10000` stay O(N) instead of slicing O(N^2) tails.
    for kind, start in stack:
        if kind == "interp":
            spans.append(value[start:])
            break
    return spans


def _check_string_for_resolvers(
    value: str, path: Tuple[str, ...], *, allow_hydra_now: bool
) -> None:
    if "${" not in value or ":" not in value:
        return
    # Single-pass O(N) stack scan using a dedicated interp_stack so `:` marks the
    # innermost open `${...}` frame in O(1) time (eliminating quadratic scans on
    # inputs like `"{" * 20000 + ":" * 20000 + "${a}"`).
    stack: List[List[Any]] = []
    interp_stack: List[List[Any]] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "$" and i + 1 < n and value[i + 1] == "{":
            frame: List[Any] = ["interp", i, False]
            stack.append(frame)
            interp_stack.append(frame)
            i += 2
            continue
        if ch == "{":
            stack.append(["brace", i, False])
            i += 1
            continue
        if ch == ":" and interp_stack:
            interp_stack[-1][2] = True
            i += 1
            continue
        if ch == "}" and stack:
            kind, start, has_colon = stack.pop()
            if kind == "interp":
                interp_stack.pop()
                if has_colon:
                    span = value[start : i + 1]
                    if not (
                        allow_hydra_now
                        and path
                        and path[0] == "hydra"
                        and _HYDRA_NOW_RE.fullmatch(span)
                    ):
                        dotted = ".".join(path) or "<root>"
                        raise ValueError(
                            f"Disallowed OmegaConf resolver interpolation in config field "
                            f"{dotted!r}: {value!r}"
                        )
            i += 1
            continue
        i += 1
    for _kind, _start, has_colon in interp_stack:
        if has_colon:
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


def _iter_slots(obj: Any) -> Tuple[str, ...]:
    # Inspect MemberDescriptorType descriptors on the class MRO so both name-mangled
    # private slots (`__priv` -> `_Cls__priv`) and exhausted-iterator `__slots__`
    # definitions are always traversed.
    names: List[str] = []
    seen_names: Set[str] = set()
    for cls in type(obj).__mro__:
        for attr_name, attr_val in cls.__dict__.items():
            if (
                isinstance(attr_val, types.MemberDescriptorType)
                and attr_name not in ("__dict__", "__weakref__")
                and attr_name not in seen_names
            ):
                seen_names.add(attr_name)
                names.append(attr_name)
    return tuple(names)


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
        elif not isinstance(obj, type):
            visited_fields: Set[str] = set()
            if dataclasses.is_dataclass(obj):
                for f in dataclasses.fields(obj):
                    visited_fields.add(f.name)
                    val = getattr(obj, f.name, _UNSET)
                    if val is not _UNSET:
                        _walk_unresolved(val, path + (f.name,), omegaconf_modules, seen)
            if hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if k not in visited_fields:
                        visited_fields.add(k)
                        _walk_unresolved(v, path + (str(k),), omegaconf_modules, seen)
            for slot in _iter_slots(obj):
                if slot not in visited_fields:
                    visited_fields.add(slot)
                    try:
                        val = getattr(obj, slot)
                    except AttributeError:
                        continue
                    _walk_unresolved(val, path + (slot,), omegaconf_modules, seen)
    finally:
        seen.remove(obj_id)


def _get_unresolved_child_node(container: Any, key: str) -> Any:
    """Fetch a raw child node without resolving interpolations (compatible with OmegaConf and dict shims)."""
    if container is None:
        return None
    if isinstance(container, Mapping):
        if key not in container:
            return None
    get_node = getattr(container, "_get_node", None)
    if callable(get_node):
        try:
            return get_node(key)
        except Exception:
            return None
    return None


def _is_unresolved_interpolation(node: Any) -> bool:
    if node is None:
        return False
    is_interp = getattr(node, "_is_interpolation", None)
    if callable(is_interp):
        try:
            if is_interp():
                return True
        except Exception:
            pass
    raw_val = getattr(node, "_val", node)
    return isinstance(raw_val, str) and "${" in raw_val


def validate_if_wandb_enabled(
    cfg: Any, extra_cfg: Any = None, omegaconf_module: Any = None
) -> None:
    """Validate OmegaConf resolvers before resolving config values when W&B may be enabled.

    Inspects raw unresolved ``logging`` and ``logging.enable_wandb`` nodes first so
    direct or indirect interpolations (e.g. ``logging: "${alt}"`` or
    ``enable_wandb: "${my_flag}"``) cannot execute resolvers before validation.
    Leaves literal ``enable_wandb: false`` local runs untouched.
    """
    oc_mods = _omegaconf_modules(omegaconf_module)

    def _is_oc(obj: Any) -> bool:
        return any(hasattr(oc, "is_config") and oc.is_config(obj) for oc in oc_mods)

    needs_validation = False
    for candidate in (cfg, extra_cfg):
        if candidate is None:
            continue
        if _is_oc(candidate):
            log_node = _get_unresolved_child_node(candidate, "logging")
            if log_node is None:
                continue
            if _is_unresolved_interpolation(log_node):
                needs_validation = True
                break
            ew_node = _get_unresolved_child_node(log_node, "enable_wandb")
            if ew_node is None:
                continue
            if _is_unresolved_interpolation(ew_node):
                needs_validation = True
                break
            raw_ew = getattr(ew_node, "_val", ew_node)
            if raw_ew is True:
                needs_validation = True
                break
        elif isinstance(candidate, Mapping):
            log_sec = candidate.get("logging")
            if isinstance(log_sec, Mapping) and log_sec.get("enable_wandb") is True:
                needs_validation = True
                break
        else:
            log_sec = getattr(candidate, "logging", None)
            if log_sec is not None:
                if _is_oc(log_sec):
                    ew_node = _get_unresolved_child_node(log_sec, "enable_wandb")
                    if _is_unresolved_interpolation(ew_node) or (
                        ew_node is not None
                        and getattr(ew_node, "_val", ew_node) is True
                    ):
                        needs_validation = True
                        break
                elif getattr(log_sec, "enable_wandb", None) is True:
                    needs_validation = True
                    break

    if needs_validation:
        validate_no_unsafe_resolvers(cfg, omegaconf_module=omegaconf_module)
        if extra_cfg is not None:
            validate_no_unsafe_resolvers(extra_cfg, omegaconf_module=omegaconf_module)


def validate_no_unsafe_resolvers(cfg: Any, omegaconf_module: Any = None) -> None:
    """Reject OmegaConf resolver interpolations before resolving config values."""
    _walk_unresolved(cfg, (), _omegaconf_modules(omegaconf_module), set())
