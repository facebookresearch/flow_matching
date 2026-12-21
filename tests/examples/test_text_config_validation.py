# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import pathlib
import sys
import unittest
from contextlib import contextmanager
from dataclasses import dataclass, field as dc_field
from types import SimpleNamespace
from typing import Iterator

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None


@contextmanager
def _scoped_text_utils() -> Iterator[None]:
    added = _TEXT_DIR not in sys.path
    if added:
        sys.path.insert(0, _TEXT_DIR)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k == "utils" or k.startswith("utils.")
    }
    try:
        for k in list(saved):
            sys.modules.pop(k, None)
        yield
    finally:
        for k in [
            k for k in list(sys.modules) if k == "utils" or k.startswith("utils.")
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if added and _TEXT_DIR in sys.path:
            sys.path.remove(_TEXT_DIR)


class TestTextConfigValidation(unittest.TestCase):
    def test_plain_containers_dataclasses_sets_and_cycles_without_omegaconf(
        self,
    ) -> None:
        @dataclass(slots=True)
        class _SlottedBox:
            sub: object

        @dataclass
        class _DynAndUnsetBox:
            a: int = 1
            b: str = dc_field(init=False)

        with _scoped_text_utils():
            cfg_val_mod = importlib.import_module("utils.config_validation")

            # Unset init=False dataclass field must not raise AttributeError.
            dyn_box = _DynAndUnsetBox()
            cfg_val_mod.validate_no_unsafe_resolvers(dyn_box)
            dyn_box.extra = "${oc.env:FM_TEST_SECRET_TOKEN}"  # type: ignore[attr-defined]

            shared_now = {"x": "${now:%Y}"}
            for payload in (
                argparse.Namespace(sub={"x": "${oc.env:FM_TEST_SECRET_TOKEN}"}),
                _SlottedBox(sub={"x": "${oc.env:FM_TEST_SECRET_TOKEN}"}),
                dyn_box,
                {"${oc.env:FM_TEST_SECRET_TOKEN}"},
                frozenset({"${oc.env:FM_TEST_SECRET_TOKEN}"}),
                {"hydra": shared_now, "logging": shared_now},
            ):
                with (
                    self.subTest(payload=type(payload).__name__),
                    self.assertRaises(ValueError),
                ):
                    cfg_val_mod.validate_no_unsafe_resolvers(payload)

            # Safe hydra.${now:...} and cyclic containers must succeed without RecursionError.
            cfg_val_mod.validate_no_unsafe_resolvers({"hydra": shared_now})
            cyclic: dict = {"safe": "ok"}
            cyclic["self"] = cyclic
            cfg_val_mod.validate_no_unsafe_resolvers(cyclic)

    @unittest.skipUnless(_HAS_OMEGACONF, "Requires optional omegaconf")
    def test_omegaconf_default_arg_nested_siblings_and_value_nodes(self) -> None:
        OmegaConf = importlib.import_module("omegaconf").OmegaConf
        StringNode = importlib.import_module("omegaconf.nodes").StringNode

        resolver_calls = []
        resolver_name = "fm-cfg-val-test-counter"

        def _counting_resolver(arg: str) -> str:
            resolver_calls.append(arg)
            return f"leaked-{arg}"

        @dataclass(slots=True)
        class _SlottedBox:
            sub: object

        try:
            OmegaConf.register_new_resolver(
                resolver_name, _counting_resolver, replace=True
            )
            with _scoped_text_utils():
                cfg_val_mod = importlib.import_module("utils.config_validation")

                # Shipped config.yaml passes with default omegaconf_module=None.
                shipped = OmegaConf.load(
                    _REPO_ROOT / "examples" / "text" / "configs" / "config.yaml"
                )
                cfg_val_mod.validate_no_unsafe_resolvers(shipped)

                # Default omegaconf_module=None, nested containers, sibling DictConfigs,
                # and standalone ValueNode instances must all reject before execution.
                for idx, payload in enumerate(
                    (
                        OmegaConf.create({"x": f"${{{resolver_name}:top_default}}"}),
                        SimpleNamespace(
                            sub=OmegaConf.create({"x": f"${{{resolver_name}:ns}}"})
                        ),
                        argparse.Namespace(
                            sub=OmegaConf.create({"x": f"${{{resolver_name}:arg}}"})
                        ),
                        _SlottedBox(
                            sub=OmegaConf.create({"x": f"${{{resolver_name}:dc}}"})
                        ),
                        StringNode(f"${{{resolver_name}:val_node}}"),
                        {"sub": OmegaConf.create([f"${{{resolver_name}:dict_list}}"])},
                        [OmegaConf.create({"x": f"${{{resolver_name}:list_dict}}"})],
                        {
                            "first": OmegaConf.create({"a": "safe"}),
                            "second": OmegaConf.create(
                                {"a": f"${{{resolver_name}:sib_dict}}"}
                            ),
                        },
                        [
                            OmegaConf.create(["safe"]),
                            OmegaConf.create([f"${{{resolver_name}:sib_list}}"]),
                        ],
                        SimpleNamespace(
                            model=OmegaConf.create({"hidden": 768}),
                            logging=OmegaConf.create(
                                {"group": f"${{{resolver_name}:sib_ns}}"}
                            ),
                        ),
                    )
                ):
                    resolver_calls.clear()
                    with self.subTest(case=idx), self.assertRaises(ValueError):
                        cfg_val_mod.validate_no_unsafe_resolvers(payload)
                    self.assertEqual(resolver_calls, [])
        finally:
            if OmegaConf.has_resolver(resolver_name):
                OmegaConf.clear_resolver(resolver_name)


if __name__ == "__main__":
    unittest.main()
