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
_CONSTRAINED_JOB_SCOPES: dict[
    str, dict[str, tuple[tuple[int, ...], tuple[str, ...]]]
] = {
    "ci.yaml": {
        "test-cpu": ((10, 11, 12, 13, 14), ("torch", "mypy")),
        "package": ((12,), ("torch",)),
        "docs": ((10,), ("torch",)),
    },
    "ci-extended.yaml": {
        "static-hygiene": ((10,), ("ruff",)),
        "examples-full": ((12,), ("torch", "torchvision")),
        "test-isolation-and-warnings": ((12,), ("torch", "torchvision", "mypy")),
        "sdist-and-docs-snippets": ((12,), ("torch",)),
    },
}
_CONSTRAINT_RE = re.compile(
    r"(?P<name>[A-Za-z0-9._-]+)==(?P<version>\d+(?:\.\d+)+)"
    r'(?:\s*;\s*python_version\s*(?P<op><|>=)\s*"3\.(?P<minor>[0-9]+)")?'
)
_PIP_INSTALL_RE = re.compile(r"\bpip[0-9.]*[\"']?(?:\s+\S+)*?\s+install\b")
_YAML_METADATA_LINE_RE = re.compile(
    r"^-?\s*(?:name|uses|if|with|id|working-directory|shell)\s*:"
)
_BOOTSTRAP_INSTALL_RE = re.compile(
    r'(?:python|"\$VENV_DIR/bin/python") -m pip install '
    r"(?:--upgrade pip(?: setuptools| build(?: twine)?)?|"
    r"--no-deps --no-build-isolation -e \.)"
)
_DRY_RUN_DEV_RE = re.compile(
    r'python -m pip install --dry-run --no-build-isolation "\.\[dev\]"'
)
_CONSTRAINT_FLAG_RE = re.compile(
    r"(?:-c|--constraint)[ =]\.github/ci-constraints\.txt(?=\s|$)"
)


def _strip_unquoted_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote != "'":
            escaped = True
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line


def _split_shell_commands(line: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    idx = 0
    while idx < len(line):
        ch = line[idx]
        if escaped:
            buf.append(ch)
            escaped = False
            idx += 1
            continue
        if ch == "\\" and quote != "'":
            buf.append(ch)
            escaped = True
            idx += 1
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            idx += 1
            continue
        if ch in ("'", '"'):
            buf.append(ch)
            quote = ch
            idx += 1
            continue
        if ch == ";":
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            idx += 1
            continue
        if line[idx : idx + 2] in ("&&", "||"):
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            idx += 2
            continue
        if ch == "&" and (
            (idx > 0 and line[idx - 1] in (">", "<"))
            or (idx + 1 < len(line) and line[idx + 1] == ">")
        ):
            buf.append(ch)
            idx += 1
            continue
        if ch in ("|", "&"):
            part = "".join(buf).strip()
            if part:
                parts.append(part)
            buf = []
            idx += 1
            continue
        buf.append(ch)
        idx += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_job_block(workflow_text: str, job_name: str) -> str:
    lines = workflow_text.splitlines()
    jobs_start = None
    for idx, line in enumerate(lines):
        if re.match(r"^jobs:\s*(?:#.*)?$", line):
            jobs_start = idx + 1
            break
    if jobs_start is None:
        raise AssertionError("Could not locate top-level 'jobs:' section")
    start = None
    for idx in range(jobs_start, len(lines)):
        if re.match(rf"^  {re.escape(job_name)}:\s*(?:#.*)?$", lines[idx]):
            start = idx + 1
            break
    if start is None:
        raise AssertionError(f"Could not locate job {job_name!r}")
    end = len(lines)
    for idx in range(start, len(lines)):
        if re.match(r"^  [A-Za-z0-9_-]+:\s*(?:#.*)?$", lines[idx]):
            end = idx
            break
    return "\n".join(lines[start:end])


def _extract_pip_installs(text: str) -> list[str]:
    # Strip full-line and unquoted inline comments BEFORE joining continuations.
    cleaned_lines = [
        _strip_unquoted_comment(line)
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
    ]
    joined = re.sub(r"\\\n\s*", " ", "\n".join(cleaned_lines))
    installs: list[str] = []
    for raw_line in joined.splitlines():
        stripped = raw_line.strip()
        if _YAML_METADATA_LINE_RE.match(stripped):
            continue
        stripped = re.sub(r"^run:\s+", "", stripped)
        for cmd in _split_shell_commands(stripped):
            if (
                _PIP_INSTALL_RE.search(cmd)
                and not _BOOTSTRAP_INSTALL_RE.fullmatch(cmd)
                and not _DRY_RUN_DEV_RE.fullmatch(cmd)
            ):
                installs.append(cmd)
    return installs


def _validate_floor_job_constraints(
    floor_block: str,
    scope_label: str,
    expected_pins: tuple[str, ...],
) -> None:
    cleaned_block = "\n".join(
        _strip_unquoted_comment(line)
        for line in floor_block.splitlines()
        if not line.lstrip().startswith("#")
    )
    heredoc_match = re.search(
        r"cat\s+<<'EOF'\s*>\s*\"\$FLOOR_CONSTRAINTS\"\n(.*?)\n\s*EOF\b",
        cleaned_block,
        re.S,
    )
    if heredoc_match is None:
        raise AssertionError(f"{scope_label}: missing $FLOOR_CONSTRAINTS heredoc block")
    heredoc_lines = {
        line.strip() for line in heredoc_match.group(1).splitlines() if line.strip()
    }
    for pin in expected_pins:
        if pin not in heredoc_lines:
            raise AssertionError(
                f"{scope_label}: $FLOOR_CONSTRAINTS missing expected pin {pin!r}"
            )
    grep_marker = (
        "grep -E '^mypy==' .github/ci-constraints.txt >> \"$FLOOR_CONSTRAINTS\""
    )
    normalized_block = re.sub(r"\\\n\s*", " ", cleaned_block)
    norm_heredocs = list(
        re.finditer(
            r"cat\s+<<'EOF'\s*>\s*\"\$FLOOR_CONSTRAINTS\"\n(.*?)\n\s*EOF\b",
            normalized_block,
            re.S,
        )
    )
    if not norm_heredocs:
        raise AssertionError(f"{scope_label}: missing $FLOOR_CONSTRAINTS heredoc block")
    if grep_marker not in normalized_block:
        raise AssertionError(
            f"{scope_label}: must append mypy pin from .github/ci-constraints.txt to $FLOOR_CONSTRAINTS"
        )
    grep_pos = normalized_block.index(grep_marker)
    if grep_pos < norm_heredocs[-1].end():
        raise AssertionError(
            f"{scope_label}: mypy pin must be appended after $FLOOR_CONSTRAINTS heredoc"
        )
    mypy_installs = [
        cmd for cmd in _extract_pip_installs(floor_block) if re.search(r"\bmypy\b", cmd)
    ]
    if not mypy_installs:
        raise AssertionError(f"{scope_label}: no pip install command for mypy found")
    for cmd in mypy_installs:
        if '-c "$FLOOR_CONSTRAINTS"' not in cmd:
            raise AssertionError(
                f"{scope_label}: mypy install missing '-c \"$FLOOR_CONSTRAINTS\"': {cmd}"
            )
        if grep_pos >= normalized_block.index(cmd):
            raise AssertionError(
                f"{scope_label}: mypy pin must be written before mypy install: {cmd}"
            )


def _parse_constraints(constraints_text: str) -> list[re.Match[str]]:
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
    return entries


def _assert_pins_for_minors(
    entries: list[re.Match[str]],
    scope_label: str,
    minors: tuple[int, ...] | list[int],
    required_pkgs: tuple[str, ...],
) -> None:
    for minor in minors:
        pinned = {
            entry["name"].lower()
            for entry in entries
            if entry["op"] is None
            or (minor < int(entry["minor"])) == (entry["op"] == "<")
        }
        for pkg in required_pkgs:
            if pkg not in pinned:
                raise AssertionError(
                    f"{scope_label} (Python 3.{minor}) missing exact pin for {pkg}"
                )


def _validate_ci_constraints(
    constraints_text: str,
    workflow_texts: dict[str, str],
    job_scopes: (
        dict[str, dict[str, tuple[tuple[int, ...], tuple[str, ...]]]] | None
    ) = None,
) -> None:
    entries = _parse_constraints(constraints_text)

    for workflow, text in workflow_texts.items():
        if job_scopes and workflow in job_scopes:
            for job_name, (minors, required_pkgs) in job_scopes[workflow].items():
                block = _extract_job_block(text, job_name)
                installs = _extract_pip_installs(block)
                if not installs:
                    raise AssertionError(
                        f"{workflow}:{job_name}: no pip install lines found"
                    )
                for cmd in installs:
                    if not _CONSTRAINT_FLAG_RE.search(cmd):
                        raise AssertionError(
                            f"{workflow}:{job_name}: pip install missing '-c .github/ci-constraints.txt': {cmd}"
                        )
                _assert_pins_for_minors(
                    entries, f"{workflow}:{job_name}", minors, required_pkgs
                )
            continue

        installs = _extract_pip_installs(text)
        if not installs:
            raise AssertionError(f"{workflow}: no pip install lines found")
        for cmd in installs:
            if not _CONSTRAINT_FLAG_RE.search(cmd):
                raise AssertionError(
                    f"{workflow}: pip install missing '-c .github/ci-constraints.txt': {cmd}"
                )
        minors_found = [
            int(m) for m in re.findall(r"python-version:\s*[\"']?3\.([0-9]+)", text)
        ]
        if not minors_found:
            raise AssertionError(f"{workflow}: no python-version found")
        _assert_pins_for_minors(
            entries, workflow, minors_found, ("torch", "torchvision", "mypy")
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
        for token in (
            "LICENSE",
            "README.md",
            "CHANGELOG.md",
            "pyproject.toml",
            "setup.py",
            "py.typed",
        ):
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
            for wf in (*_CONSTRAINED_WORKFLOWS, *_CONSTRAINED_JOB_SCOPES)
        }
        _validate_ci_constraints(
            constraints_text, workflow_texts, job_scopes=_CONSTRAINED_JOB_SCOPES
        )

        sample_wf = {
            "sample.yaml": (
                'python-version: "3.11"\n'
                "python -m pip install -c .github/ci-constraints.txt torch torchvision mypy\n"
            )
        }
        # Negative fixtures check exact error messages so no fixture passes vacuously.
        with self.assertRaisesRegex(AssertionError, "missing exact pin for torch"):
            _validate_ci_constraints(
                'torch==2.14.1; python_version < "3.11"\n'
                'torchvision==0.29.2; python_version >= "3.11"\n'
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaisesRegex(AssertionError, "Invalid or non-exact constraint"):
            _validate_ci_constraints(
                'torch==2.*; python_version >= "3.11"\n'
                'torchvision==0.29.2; python_version >= "3.11"\n'
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaisesRegex(AssertionError, "Invalid or non-exact constraint"):
            _validate_ci_constraints(
                'torch==2.16.0; python_version >= "3.11"\n'
                "torchvision==0.29.2; python_version >= 3.11\n"
                "mypy==2.5.0\n",
                sample_wf,
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install torch torchvision mypy\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install --upgrade pip setuptools torch\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {"sample.yaml": ('python-version: "3.11"\n' "pip3 install torch\n")},
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install torch && "
                        "python -m pip install -c .github/ci-constraints.txt mypy\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip install torch # -c .github/ci-constraints.txt\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "# comment ending with \\\n"
                        "python -m pip install torch\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n'
                        "python -m pip --disable-pip-version-check install torch\n"
                    )
                },
            )
        with self.assertRaisesRegex(AssertionError, "pip install missing"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "sample.yaml": (
                        'python-version: "3.11"\n' "pip --timeout 90 install torch\n"
                    )
                },
            )
        c_flag = "-c .github/ci-constraints.txt"
        for unconstrained in (
            f"python -m pip install {c_flag} numpy; python -m pip install torch\n",
            f"python -m pip install {c_flag} numpy || python -m pip install torch\n",
            f"python -m pip install torch & python -m pip install {c_flag} numpy\n",
            f"python -m pip install {c_flag} numpy | python -m pip install torch\n",
            f"python -m pip install {c_flag} numpy\n"
            "python -m pip --proxy=http://h:3128 install torch\n",
            f"python -m pip install {c_flag} numpy\n"
            'python -m pip --cache-dir "/a b" install torch\n',
            f"python -m pip install {c_flag} numpy\n"
            '"$VENV_DIR/bin/pip" install torch\n',
        ):
            with self.assertRaisesRegex(
                AssertionError, r"pip install missing .*install torch$"
            ):
                _validate_ci_constraints(
                    constraints_text,
                    {"sample.yaml": 'python-version: "3.11"\n' + unconstrained},
                )
        scoped_wf = (
            "jobs:\n  build:\n    steps:\n"
            "      - name: Set up pip and install dependencies\n"
            "        run: |\n"
            f"          python -m pip install {c_flag} torch\n"
            "          python -m pip install mypy\n"
        )
        with self.assertRaisesRegex(AssertionError, r"scoped\.yaml:build: pip install"):
            _validate_ci_constraints(
                constraints_text,
                {"scoped.yaml": scoped_wf},
                job_scopes={"scoped.yaml": {"build": ((11,), ("torch",))}},
            )
        with self.assertRaisesRegex(AssertionError, r"missing exact pin for black"):
            _validate_ci_constraints(
                constraints_text,
                {
                    "scoped.yaml": scoped_wf.replace(
                        "install mypy", f"install {c_flag} mypy"
                    )
                },
                job_scopes={"scoped.yaml": {"build": ((11,), ("black",))}},
            )
        # Positive fixture: step name mentioning "pip ... install" must not trigger a false positive.
        _validate_ci_constraints(
            constraints_text,
            {
                "scoped.yaml": scoped_wf.replace(
                    "install mypy", f"install {c_flag} mypy"
                )
            },
            job_scopes={"scoped.yaml": {"build": ((11,), ("torch", "mypy"))}},
        )
        # Floor lanes must write expected floor pins and append the mypy pin before
        # every pip install of mypy, and pass -c "$FLOOR_CONSTRAINTS" on every mypy install.
        ext_wf = workflow_texts["ci-extended.yaml"]
        floor_specs = {
            "min-deps-core": ("torch==2.1.2", "numpy<2", "torchdiffeq==0.2.4"),
            "min-deps-examples": (
                "torch==2.5.1",
                "torchvision==0.20.1",
                "numpy<2",
                "torchdiffeq==0.2.4",
            ),
        }
        for floor_job, expected_pins in floor_specs.items():
            floor_block = _extract_job_block(ext_wf, floor_job)
            _validate_floor_job_constraints(
                floor_block, f"ci-extended.yaml:{floor_job}", expected_pins
            )
        # Negative fixtures for floor-lane validation:
        core_block = _extract_job_block(ext_wf, "min-deps-core")
        examples_block = _extract_job_block(ext_wf, "min-deps-examples")
        with self.assertRaisesRegex(AssertionError, "mypy install missing"):
            _validate_floor_job_constraints(
                core_block.replace(
                    'python -m pip install -c "$FLOOR_CONSTRAINTS" packaging pytest mypy',
                    "python -m pip install packaging pytest mypy",
                ),
                "ci-extended.yaml:min-deps-core",
                floor_specs["min-deps-core"],
            )
        grep_stmt = (
            "grep -E '^mypy==' .github/ci-constraints.txt >> \"$FLOOR_CONSTRAINTS\""
        )
        with self.assertRaisesRegex(AssertionError, "mypy pin must be written before"):
            _validate_floor_job_constraints(
                core_block.replace(grep_stmt, "") + f"\n{grep_stmt}\n",
                "ci-extended.yaml:min-deps-core",
                floor_specs["min-deps-core"],
            )
        with self.assertRaisesRegex(
            AssertionError, r"missing expected pin 'torch==2\.5\.1'"
        ):
            _validate_floor_job_constraints(
                examples_block.replace("torch==2.5.1\n", ""),
                "ci-extended.yaml:min-deps-examples",
                floor_specs["min-deps-examples"],
            )
        with self.assertRaisesRegex(AssertionError, "must be appended after"):
            _validate_floor_job_constraints(
                core_block.replace(grep_stmt, "").replace(
                    "cat <<'EOF' > \"$FLOOR_CONSTRAINTS\"",
                    f"{grep_stmt}\n          cat <<'EOF' > \"$FLOOR_CONSTRAINTS\"",
                ),
                "ci-extended.yaml:min-deps-core",
                floor_specs["min-deps-core"],
            )
        with self.assertRaisesRegex(AssertionError, "must append mypy pin"):
            _validate_floor_job_constraints(
                core_block.replace(grep_stmt, f"# {grep_stmt}"),
                "ci-extended.yaml:min-deps-core",
                floor_specs["min-deps-core"],
            )
        # Positive fixtures: continuation lines, --constraint flag, redirections before -c, and comments pass.
        redir_cmd = (
            "python -m pip install 2>&1 --constraint .github/ci-constraints.txt "
            "torch torchvision mypy"
        )
        self.assertEqual(_split_shell_commands(redir_cmd), [redir_cmd])
        _validate_ci_constraints(
            constraints_text,
            {
                "sample.yaml": (
                    'python-version: "3.11"\n'
                    "# Note: pip install order matters.\n"
                    "python -m pip install 2>&1 \\\n"
                    "  --constraint .github/ci-constraints.txt torch torchvision mypy\n"
                )
            },
        )

    def test_setup_py_declares_pypi_project_urls_keywords_and_python_classifiers(
        self,
    ) -> None:
        setup_path = _REPO_ROOT / "setup.py"
        setup_src = setup_path.read_text(encoding="utf-8")
        tree = ast.parse(setup_src, filename=str(setup_path))

        # Parse top-level URL & PROJECT_URLS constants plus setup(...) kwargs via AST.
        url_val: str | None = None
        project_urls: dict[str, str] = {}
        setup_call: ast.Call | None = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id == "URL":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str):
                        url_val = val
                elif isinstance(target, ast.Name) and target.id == "PROJECT_URLS":
                    self.assertIsInstance(node.value, ast.Dict)
                    assert isinstance(node.value, ast.Dict)
                    for k_node, v_node in zip(node.value.keys, node.value.values):
                        assert k_node is not None
                        k = ast.literal_eval(k_node)
                        if isinstance(v_node, ast.Name) and v_node.id == "URL":
                            assert url_val is not None
                            project_urls[k] = url_val
                        elif isinstance(v_node, ast.JoinedStr):
                            parts: list[str] = []
                            for p in v_node.values:
                                if isinstance(p, ast.Constant) and isinstance(
                                    p.value, str
                                ):
                                    parts.append(p.value)
                                elif (
                                    isinstance(p, ast.FormattedValue)
                                    and isinstance(p.value, ast.Name)
                                    and p.value.id == "URL"
                                ):
                                    assert url_val is not None
                                    parts.append(url_val)
                                else:
                                    self.fail(
                                        f"Unexpected expression in PROJECT_URLS[{k!r}]"
                                    )
                            project_urls[k] = "".join(parts)
                        else:
                            project_urls[k] = ast.literal_eval(v_node)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "setup"
            ):
                setup_call = node.value

        self.assertIsNotNone(setup_call, "Could not locate setuptools.setup(...) call")
        assert setup_call is not None
        kw = {k.arg: k.value for k in setup_call.keywords if k.arg is not None}

        for label in (
            "Homepage",
            "Documentation",
            "Repository",
            "Changelog",
            "Issue Tracker",
            "Paper",
        ):
            self.assertIn(label, project_urls, f"setup.py PROJECT_URLS missing {label}")
            self.assertTrue(
                project_urls[label].startswith("https://"),
                f"PROJECT_URLS[{label!r}] must use https://, got {project_urls[label]!r}",
            )
        self.assertIn("project_urls", kw, "setuptools.setup() must pass project_urls")
        self.assertTrue(
            isinstance(kw["project_urls"], ast.Name)
            and kw["project_urls"].id == "PROJECT_URLS",
            "setuptools.setup() must pass project_urls=PROJECT_URLS",
        )
        self.assertIn("keywords", kw, "setuptools.setup() must pass keywords")
        keywords = ast.literal_eval(kw["keywords"])
        self.assertIsInstance(keywords, list)
        self.assertGreaterEqual(len(keywords), 4)

        classifiers = ast.literal_eval(kw["classifiers"])
        self.assertIn("Operating System :: OS Independent", classifiers)
        self.assertIn("Intended Audience :: Science/Research", classifiers)
        ci_text = (_REPO_ROOT / ".github" / "workflows" / "ci.yaml").read_text(
            encoding="utf-8"
        )
        test_cpu_block = _extract_job_block(ci_text, "test-cpu")
        matrix_match = re.search(r"python-version:\s*\[([^\]]+)\]", test_cpu_block)
        self.assertIsNotNone(
            matrix_match, "Could not locate python-version matrix in ci.yaml:test-cpu"
        )
        assert matrix_match is not None
        matrix_versions = re.findall(r'"(3\.\d+)"', matrix_match.group(1))
        self.assertEqual(
            matrix_versions,
            ["3.10", "3.11", "3.12", "3.13", "3.14"],
            f"Unexpected ci.yaml:test-cpu Python matrix: {matrix_versions}",
        )
        for ver in matrix_versions:
            self.assertIn(
                f"Programming Language :: Python :: {ver}",
                classifiers,
                f"setup.py classifiers missing Python {ver} tested in ci.yaml:test-cpu",
            )


if __name__ == "__main__":
    unittest.main()
