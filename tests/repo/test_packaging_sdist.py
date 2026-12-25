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

    def test_init_version_is_valid_pep440_literal(self) -> None:
        init_path = _REPO_ROOT / "flow_matching" / "__init__.py"
        tree = ast.parse(
            init_path.read_text(encoding="utf-8"),
            filename=str(init_path),
            feature_version=(3, 10),
        )
        versions = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets
            ):
                versions.append(ast.literal_eval(node.value))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "__version__"
                and node.value is not None
            ):
                versions.append(ast.literal_eval(node.value))
        self.assertTrue(versions, "Missing __version__ in flow_matching/__init__.py")
        version = versions[-1]
        self.assertIsInstance(version, str)
        self.assertRegex(
            version,
            r"^(\d+!)?\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?(\+[a-z0-9]+(\.[a-z0-9]+)*)?$",
            f"__version__ must follow PEP 440 versioning, got {version!r}",
        )

    def test_ci_constraints_file_pins_core_pr_lane_tools(self) -> None:
        constraints_path = _REPO_ROOT / ".github" / "ci-constraints.txt"
        self.assertTrue(
            constraints_path.is_file(),
            ".github/ci-constraints.txt must exist for reproducible PR lanes",
        )
        entries = [
            line.strip()
            for line in constraints_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        pinned_names = {
            re.split(r"[<>=!~;\[\s]", entry, maxsplit=1)[0].strip().lower()
            for entry in entries
            if "==" in entry.split(";", 1)[0]
        }
        for pkg in ("torch", "torchvision", "mypy", "ruff"):
            self.assertIn(
                pkg,
                pinned_names,
                f".github/ci-constraints.txt must exact-pin {pkg}",
            )


if __name__ == "__main__":
    unittest.main()
