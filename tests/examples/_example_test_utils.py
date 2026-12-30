# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.machinery
import importlib.util
import os
import pathlib
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
TEXT_DIR = str(_REPO_ROOT / "examples" / "text")

_MISSING = object()

_DEFAULT_IMAGE_PREFIXES: Tuple[str, ...] = (
    "models",
    "training",
    "train",
    "train_arg_parser",
    "submitit_train",
)
_DEFAULT_TEXT_PREFIXES: Tuple[str, ...] = (
    "data",
    "logic",
    "model",
    "scripts",
    "utils",
    "train",
    "run_train",
)


def _path_is_under(path_str: Any, root: str) -> bool:
    if not isinstance(path_str, (str, os.PathLike)):
        return False
    try:
        raw = os.fspath(path_str)
        norm = os.path.normpath(raw) if os.path.isabs(raw) else os.path.abspath(raw)
        prefix = root.rstrip(os.sep) + os.sep
        return norm == root or norm.startswith(prefix)
    except (ValueError, OSError):
        return False


def _module_under_directory(mod: Any, directory: str) -> bool:
    # Only inspect genuine ModuleType instances via raw __dict__ so custom
    # sys.modules entries and importlib.util._LazyModule never trigger __getattr__
    # or lazy execution during test cleanup.
    if type(mod) is not types.ModuleType:
        return False
    mod_dict = object.__getattribute__(mod, "__dict__")
    mod_file = mod_dict.get("__file__")
    if mod_file is not None and _path_is_under(mod_file, directory):
        return True
    mod_path = mod_dict.get("__path__")
    if isinstance(mod_path, Iterable):
        try:
            entries = list(mod_path)
        except (KeyError, AttributeError, TypeError):
            raw = getattr(mod_path, "_path", ())
            entries = list(raw) if isinstance(raw, Iterable) else []
        return any(_path_is_under(entry, directory) for entry in entries)
    return False


def make_stub_module(
    name: str,
    attrs: Optional[Mapping[str, Any]] = None,
    *,
    is_package: bool = False,
) -> types.ModuleType:
    """Create a synthetic module with a valid ModuleSpec (safe for torch._dynamo)."""
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(
        name, loader=None, is_package=is_package
    )
    if is_package:
        mod.__path__ = []  # type: ignore[attr-defined]
    if attrs:
        for k, v in attrs.items():
            setattr(mod, k, v)
    return mod


def dummy_hf_stubs() -> Dict[str, Any]:
    """Minimal HuggingFace datasets/transformers stubs for offline/minimal-deps tests."""
    ds_mod = make_stub_module("datasets")
    ds_mod.DatasetDict = dict  # type: ignore[attr-defined]
    ds_mod.load_dataset = lambda *a, **kw: None  # type: ignore[attr-defined]

    tr_mod = make_stub_module("transformers", is_package=True)
    tr_mod.GPT2TokenizerFast = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *a, **kw: None
    )
    tr_mod.GPT2LMHeadModel = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *a, **kw: None
    )
    tu_mod = make_stub_module("transformers.tokenization_utils")
    tu_mod.PreTrainedTokenizer = object  # type: ignore[attr-defined]
    tr_mod.tokenization_utils = tu_mod  # type: ignore[attr-defined]
    return {
        "datasets": ds_mod,
        "transformers": tr_mod,
        "transformers.tokenization_utils": tu_mod,
    }


@contextmanager
def scoped_sys_path(
    path: str,
    module_prefixes: Sequence[str] = (),
    stubs: Optional[Mapping[str, Any]] = None,
) -> Iterator[None]:
    """Temporarily prepend `path` to sys.path and isolate matching modules & stubs."""
    abs_dir = os.path.abspath(path)
    prefix_tuple = tuple(module_prefixes)
    stub_dict = dict(stubs) if stubs else {}
    saved_path = list(sys.path)
    saved_mods: Dict[str, Any] = {}
    # Keep references (not ids) so a module freed inside the scope cannot alias one.
    preexisting: Dict[str, Any] = dict(sys.modules)
    # Namespace packages can gain portions under `path`, and imports inside the
    # scope bind child modules on them; snapshot their namespaces to undo that.
    ns_parents: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for ns_name, ns_mod in preexisting.items():
        if type(ns_mod) is types.ModuleType:
            ns_dict = object.__getattribute__(ns_mod, "__dict__")
            if "__path__" in ns_dict and ns_dict.get("__file__") is None:
                ns_parents[ns_name] = (ns_dict, dict(ns_dict))

    def _matches_prefix_or_stub(name: str) -> bool:
        if name in stub_dict:
            return True
        return any(name == p or name.startswith(p + ".") for p in prefix_tuple)

    def _matches(name: str, mod: Any) -> bool:
        if _matches_prefix_or_stub(name):
            return True
        return _module_under_directory(mod, abs_dir)

    def _restore() -> None:
        removed: List[Tuple[str, Any]] = []
        scan_exc: Optional[BaseException] = None
        try:
            for name in list(sys.modules):
                mod = sys.modules.get(name, _MISSING)
                if mod is _MISSING or preexisting.get(name, _MISSING) is mod:
                    continue
                try:
                    matched = _matches_prefix_or_stub(name) or _module_under_directory(
                        mod, abs_dir
                    )
                except BaseException as exc:
                    # Keep scanning so every scoped module is removed; re-raise the
                    # first error, but never drop a KeyboardInterrupt or SystemExit.
                    if scan_exc is None or (
                        isinstance(scan_exc, Exception)
                        and not isinstance(exc, Exception)
                    ):
                        scan_exc = exc
                    continue
                if matched:
                    sys.modules.pop(name, None)
                    removed.append((name, mod))
            if scan_exc is not None:
                raise scan_exc
        finally:
            for name, orig in saved_mods.items():
                if orig is _MISSING:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig
            for name, mod in removed:
                parent_name, _, child = name.rpartition(".")
                parent = ns_parents.get(parent_name)
                if parent is None:
                    continue
                parent_dict, parent_before = parent
                if mod is not None and parent_dict.get(child, _MISSING) is mod:
                    if child in parent_before:
                        parent_dict[child] = parent_before[child]
                    else:
                        del parent_dict[child]
            sys.path[:] = saved_path

    try:
        for name in list(sys.modules):
            mod = sys.modules.get(name, _MISSING)
            if mod is not _MISSING and _matches(name, mod):
                saved_mods[name] = mod
                sys.modules.pop(name, None)
        for name in stub_dict:
            if name not in saved_mods:
                saved_mods[name] = sys.modules.get(name, _MISSING)
            sys.modules[name] = stub_dict[name]
        sys.path.insert(0, path)
    except BaseException:
        _restore()
        raise

    try:
        yield
    except BaseException as body_exc:
        try:
            _restore()
        except Exception as restore_exc:
            # Report the scope body's own error (e.g. a test assertion); keep the
            # exit-scan error as its cause.
            raise body_exc from restore_exc
        raise
    else:
        _restore()


@contextmanager
def scoped_image_env(
    stubs: Optional[Mapping[str, Any]] = None,
    prefixes: Sequence[str] = _DEFAULT_IMAGE_PREFIXES,
) -> Iterator[None]:
    with scoped_sys_path(IMAGE_DIR, prefixes, stubs=stubs):
        yield


@contextmanager
def scoped_text_env(
    stubs: Optional[Mapping[str, Any]] = None,
    prefixes: Sequence[str] = _DEFAULT_TEXT_PREFIXES,
) -> Iterator[None]:
    with scoped_sys_path(TEXT_DIR, prefixes, stubs=stubs):
        yield


def load_module_from_file(rel_or_abs_path: str, module_name: str) -> types.ModuleType:
    """Load a Python module directly from file path (safe under python -O)."""
    p = pathlib.Path(rel_or_abs_path)
    full_path = p if p.is_absolute() else (_REPO_ROOT / p)
    spec = importlib.util.spec_from_file_location(module_name, full_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {full_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
