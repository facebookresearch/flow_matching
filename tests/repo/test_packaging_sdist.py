# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import pathlib
import re
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestPackagingAndManifest(unittest.TestCase):
    def test_manifest_includes_library_and_prunes_non_library_trees(self) -> None:
        manifest_path = _REPO_ROOT / "MANIFEST.in"
        self.assertTrue(manifest_path.is_file(), "MANIFEST.in must exist at repo root")
        lines = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        joined = "\n".join(lines)
        for token in ("LICENSE", "README.md", "CHANGELOG.md", "setup.py", "py.typed"):
            self.assertIn(token, joined, f"MANIFEST.in missing {token}")
        for pruned in ("prune tests", "prune examples", "prune docs"):
            self.assertIn(pruned, lines, f"MANIFEST.in must contain '{pruned}'")

    def test_setup_py_declares_torch_floor_and_complete_dev_extras(self) -> None:
        setup_path = _REPO_ROOT / "setup.py"
        tree = ast.parse(
            setup_path.read_text(encoding="utf-8"),
            filename=str(setup_path),
            feature_version=(3, 10),
        )
        setup_call = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setup"
            ):
                setup_call = node
                break
        self.assertIsNotNone(setup_call, "Could not locate setuptools.setup() call")
        assert setup_call is not None
        kw = {
            k.arg: ast.literal_eval(k.value)
            for k in setup_call.keywords
            if k.arg in ("install_requires", "extras_require", "package_data")
        }

        install_requires = kw["install_requires"]
        self.assertIn("torch>=2.1.2", install_requires)
        self.assertIn("torchdiffeq>=0.2.4", install_requires)
        self.assertIn("numpy", install_requires)

        dev_names = {
            re.split(r"[<>=!~;\[\s]", req, maxsplit=1)[0].strip().lower()
            for req in kw["extras_require"]["dev"]
        }
        expected_dev = {
            "pre-commit",
            "black",
            "usort",
            "ufmt",
            "flake8",
            "pydoclint",
            "mypy",
            "pytest",
            "coverage",
            "ruff",
            "tqdm",
        }
        self.assertTrue(
            expected_dev <= dev_names,
            f"setup.py dev extras missing: {sorted(expected_dev - dev_names)}",
        )
        self.assertEqual(kw["package_data"], {"flow_matching": ["py.typed"]})


if __name__ == "__main__":
    unittest.main()
