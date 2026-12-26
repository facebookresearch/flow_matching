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
_CONSTRAINED_WORKFLOWS = (
    "ci-python-optimized.yaml",
    "ci-rng-isolation.yaml",
    "gpu-tests.yaml",
    "notebooks.yaml",
)
_CONSTRAINT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9._-]+)==(?P<version>\d+(?:\.\d+)+)"
    r'(?:\s*;\s*python_version\s*(?P<op><|>=)\s*"3\.(?P<minor>[0-9]+)")?'
)
_PIP_INSTALL_RE = re.compile(r"\bpip[0-9.]*\s+install\b")
_BOOTSTRAP_INSTALL_RE = re.compile(
    r"python -m pip install "
    r"(?:--upgrade pip(?: setuptools)?|--no-deps --no-build-isolation -e \.)"
)
_CONSTRAINT_FLAG_RE = re.compile(
    r"(?:-c|--constraint)[ =]\.github/ci-constraints\.txt(?=\s|$)"
)


def _validate_ci_constraints(
    constraints_text: str, workflow_texts: dict[str, str]
) -> None:
    entries: list[re.Match[str]] = []
    for raw_line in constraints_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _CONSTRAINT_RE.fullmatch(line)
        if match is None:
            raise AssertionError(
                f"Invalid or non-exact constraint entry (no wildcards/unquoted markers): {line!r}"
            )
        entries.append(match)

    for workflow, text in workflow_texts.items():
        # Join backslash continuations so each shell command is validated as one line.
        commands = [
            line.strip()
            for line in re.sub(r"\\\n\s*", " ", text).splitlines()
            if not line.lstrip().startswith("#")
        ]
        installs = [
            cmd
            for cmd in commands
            if _PIP_INSTALL_RE.search(cmd) and not _BOOTSTRAP_INSTALL_RE.fullmatch(cmd)
        ]
        if not installs:
            raise AssertionError(f"{workflow}: no pip install lines found")
        for cmd in installs:
            if not _CONSTRAINT_FLAG_RE.search(cmd):
                raise AssertionError(
                    f"{workflow}: pip install missing '-c .github/ci-constraints.txt': {cmd}"
                )
        minors = re.findall(r"python-version:\s*[\"']?3\.([0-9]+)", text)
        if not minors:
            raise AssertionError(f"{workflow}: no python-version found")
        for minor in map(int, minors):
            pinned = {
                entry["name"].lower()
                for entry in entries
                if entry["op"] is None
                or (minor < int(entry["minor"])) == (entry["op"] == "<")
            }
            for pkg in ("torch", "torchvision", "mypy"):
                if pkg not in pinned:
                    raise AssertionError(
                        f"{workflow} (Python 3.{minor}) missing exact pin for {pkg}"
                    )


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
        github_dir = _REPO_ROOT / ".github"
        constraints_path = github_dir / "ci-constraints.txt"
        self.assertTrue(
            constraints_path.is_file(),
            ".github/ci-constraints.txt must exist for reproducible PR lanes",
        )
        constraints_text = constraints_path.read_text(encoding="utf-8")
        workflow_texts = {
            wf: (github_dir / "workflows" / wf).read_text(encoding="utf-8")
            for wf in _CONSTRAINED_WORKFLOWS
        }
        _validate_ci_constraints(constraints_text, workflow_texts)

        sample_wf = {
            "sample.yaml": (
                'python-version: "3.11"\n'
                "python -m pip install -c .github/ci-constraints.txt torch torchvision mypy\n"
            )
        }
        # Negative fixtures: missing >=3.11 marker branch, wildcard version,
        # unquoted marker, and missing -c flag must each fail validation.
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                'torch==2.14.1; python_version < "3.11"\n'
                'torchvision==0.29.2; python_version >= "3.11"\n'
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                'torch==2.*; python_version >= "3.11"\n'
                'torchvision==0.29.2; python_version >= "3.11"\n'
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                'torch==2.16.0; python_version >= "3.11"\n'
                "torchvision==0.29.2; python_version >= 3.11\n"
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install torch torchvision mypy\n"
                    )
                },
            )
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install --upgrade pip setuptools torch\n"
                    )
                },
            )
        with self.assertRaises(AssertionError):
            _validate_ci_constraints(
                constraints_text,
                {"sample.yaml": ('python-version: "3.11"\n' "pip3 install torch\n")},
            )
        # Positive fixtures: continuation lines, --constraint flag, and comments pass.
        _validate_ci_constraints(
            constraints_text,
            {
                "sample.yaml": (
                    'python-version: "3.11"\n'
                    "# Note: pip install order matters.\n"
                    "python -m pip install \\\n"
                    "  --constraint .github/ci-constraints.txt torch torchvision mypy\n"
                )
            },
        )


if __name__ == "__main__":
    unittest.main()
