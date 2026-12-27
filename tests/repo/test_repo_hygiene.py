# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import json
import pathlib
import re
import unittest
import warnings
from typing import Optional

try:
    import yaml  # type: ignore[import-untyped]
except ModuleNotFoundError:
    yaml = None

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DISALLOWED_NB_PATH_RE = re.compile(
    r"(?:/tmp/|/home/[^/\s]+/|/Users/[^/\s]+/|venv/lib/python)", re.IGNORECASE
)
_HARDCODED_CUDA_RE = re.compile(r"\bcuda:(?:0\d+|[1-9]\d*)\b")
_BINARY_NB_MIME_PREFIXES = ("image/png", "image/jpeg", "image/gif", "image/webp")


def _iter_notebook_strings(obj: object) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, str) for x in obj):
            found.append("".join(obj))
        else:
            for item in obj:
                found.extend(_iter_notebook_strings(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower().startswith(_BINARY_NB_MIME_PREFIXES):
                continue
            found.extend(_iter_notebook_strings(v))
    return found


def _fallback_jobs_missing_timeout(text: str) -> list[str]:
    """Check per-job timeout-minutes at the job property level without PyYAML."""
    lines = text.splitlines()
    jobs_idx: Optional[int] = None
    for idx, raw in enumerate(lines):
        stripped = raw.split("#", 1)[0].rstrip()
        if re.fullmatch(r"(?:['\"])?jobs(?:['\"])?:", stripped):
            jobs_idx = idx
            break
    if jobs_idx is None:
        return ["<no jobs block>"]

    job_indent: Optional[int] = None
    current_job: Optional[str] = None
    prop_indent: Optional[int] = None
    has_timeout = False
    missing: list[str] = []
    seen_any = False

    for raw in lines[jobs_idx + 1 :]:
        clean = raw.split("#", 1)[0].rstrip()
        stripped = clean.lstrip()
        if not stripped:
            continue
        indent = len(clean) - len(stripped)
        if indent == 0:
            break
        if job_indent is None:
            job_indent = indent
        if indent == job_indent and ":" in stripped:
            if current_job is not None and not has_timeout:
                missing.append(current_job)
            key_part, _, val_part = stripped.partition(":")
            current_job = key_part.strip().strip("'\"")
            prop_indent = None
            has_timeout = False
            seen_any = True
            rhs = val_part.strip()
            if rhs.startswith("{") and re.search(
                r"(?:['\"])?timeout-minutes(?:['\"])?\s*:", rhs
            ):
                has_timeout = True
        elif current_job is not None and indent > job_indent:
            if prop_indent is None and not stripped.startswith("-"):
                prop_indent = indent
            if prop_indent is not None and indent == prop_indent:
                if re.match(r"^(?:['\"])?timeout-minutes(?:['\"])?:", stripped):
                    has_timeout = True

    if current_job is not None and not has_timeout:
        missing.append(current_job)
    if not seen_any:
        return ["<no jobs>"]
    return missing


class TestRepoHygiene(unittest.TestCase):
    def test_all_python_files_have_license_header_and_py310_ast_without_syntax_warnings(
        self,
    ) -> None:
        checked = 0
        py_files = []
        for root_name in ("flow_matching", "tests", "examples", "docs"):
            root = _REPO_ROOT / root_name
            if not root.is_dir():
                continue
            py_files.extend(sorted(root.rglob("*.py")))
        setup_py = _REPO_ROOT / "setup.py"
        if setup_py.is_file():
            py_files.append(setup_py)
        for path in py_files:
            checked += 1
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=str(path.relative_to(_REPO_ROOT))):
                self.assertTrue(
                    "CC-by-NC" in text[:500] or "Copyright" in text[:500],
                    f"Missing license/copyright header in {path}",
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", SyntaxWarning)
                    ast.parse(text, filename=str(path), feature_version=(3, 10))
                    compile(text, str(path), "exec")
                syntax_warnings = [f"line {w.lineno}: {w.message}" for w in caught]
                self.assertEqual(
                    syntax_warnings,
                    [],
                    f"SyntaxWarning(s) in {path}: {syntax_warnings}",
                )
        self.assertGreater(checked, 0)

    def test_all_notebooks_static_hygiene_and_readme_index(self) -> None:
        examples_dir = _REPO_ROOT / "examples"
        if not examples_dir.is_dir():
            self.skipTest("Requires full git checkout (examples/ absent in sdist)")
        notebooks = sorted(examples_dir.rglob("*.ipynb"))
        self.assertGreater(len(notebooks), 0)

        examples_readme = (examples_dir / "README.md").read_text(encoding="utf-8")
        for nb_path in notebooks:
            rel = str(nb_path.relative_to(_REPO_ROOT))
            with self.subTest(notebook=rel):
                raw = nb_path.read_text(encoding="utf-8")
                nb = json.loads(raw)
                self.assertIn("cells", nb)

                if nb_path.parent == examples_dir:
                    self.assertIn(
                        nb_path.name,
                        examples_readme,
                        f"Top-level notebook {nb_path.name} missing from examples/README.md",
                    )

                for meta_str in _iter_notebook_strings(nb.get("metadata", {})):
                    self.assertIsNone(
                        _DISALLOWED_NB_PATH_RE.search(meta_str),
                        f"Local filesystem path leaked in {rel} notebook metadata",
                    )

                for cell_idx, cell in enumerate(nb["cells"]):
                    for meta_str in _iter_notebook_strings(cell.get("metadata", {})):
                        self.assertIsNone(
                            _DISALLOWED_NB_PATH_RE.search(meta_str),
                            f"Local filesystem path leaked in {rel}#cell{cell_idx} metadata",
                        )
                    if cell.get("cell_type") != "code":
                        continue
                    src = "".join(cell.get("source", []))
                    self.assertIsNone(
                        _HARDCODED_CUDA_RE.search(src),
                        f"Hardcoded non-zero CUDA device in {rel}#cell{cell_idx}",
                    )
                    self.assertIsNone(
                        _DISALLOWED_NB_PATH_RE.search(src),
                        f"Local filesystem path leaked in {rel}#cell{cell_idx} source",
                    )
                    cleaned = "\n".join(
                        "" if line.lstrip().startswith(("!", "%")) else line
                        for line in src.splitlines()
                    )
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", SyntaxWarning)
                        ast.parse(
                            cleaned,
                            filename=f"{rel}#cell{cell_idx}",
                            feature_version=(3, 10),
                        )
                        compile(cleaned, f"{rel}#cell{cell_idx}", "exec")
                    self.assertEqual(
                        caught,
                        [],
                        f"SyntaxWarning in {rel}#cell{cell_idx}: {[str(w.message) for w in caught]}",
                    )
                    for out in cell.get("outputs", []):
                        self.assertNotEqual(
                            out.get("output_type"),
                            "error",
                            f"Saved error traceback in {rel}#cell{cell_idx}",
                        )
                        for out_str in _iter_notebook_strings(out):
                            self.assertIsNone(
                                _DISALLOWED_NB_PATH_RE.search(out_str),
                                f"Local filesystem path leaked in {rel}#cell{cell_idx} output",
                            )

    def test_github_workflows_define_job_timeouts(self) -> None:
        wf_dir = _REPO_ROOT / ".github" / "workflows"
        if not wf_dir.is_dir():
            self.skipTest(
                "Requires full git checkout (.github/workflows absent in sdist)"
            )
        wf_files = sorted(list(wf_dir.glob("*.yaml")) + list(wf_dir.glob("*.yml")))
        self.assertGreater(len(wf_files), 0)

        for wf_path in wf_files:
            with self.subTest(workflow=wf_path.name):
                text = wf_path.read_text(encoding="utf-8")
                if yaml is not None:
                    parsed = yaml.safe_load(text)
                    self.assertIsInstance(parsed, dict)
                    jobs = parsed.get("jobs", {})
                    self.assertGreater(len(jobs), 0)
                    for job_name, job_cfg in jobs.items():
                        self.assertIn(
                            "timeout-minutes",
                            job_cfg,
                            f"{wf_path.name} job {job_name!r} must set timeout-minutes",
                        )
                else:
                    missing = _fallback_jobs_missing_timeout(text)
                    self.assertEqual(
                        missing,
                        [],
                        f"{wf_path.name} jobs missing timeout-minutes: {missing}",
                    )

    def test_repo_hygiene_helpers_catch_cuda_multi_digit_nb_data_and_missing_timeouts(
        self,
    ) -> None:
        for bad_cuda in ("cuda:1", "cuda:00", "cuda:01", "cuda:10", "cuda:12"):
            self.assertIsNotNone(_HARDCODED_CUDA_RE.search(bad_cuda))
        self.assertIsNone(_HARDCODED_CUDA_RE.search("cuda:0"))

        nb_out = {
            "output_type": "execute_result",
            "data": {
                "text/plain": ["/home/alice/project/ckpt.pth"],
                "image/png": "iVBORw0KGgo=",
            },
        }
        strs = _iter_notebook_strings(nb_out)
        self.assertTrue(any(_DISALLOWED_NB_PATH_RE.search(s) for s in strs))

        wf_missing = (
            "jobs:\n"
            "  job_a:\n"
            "    runs-on: ubuntu-24.04\n"
            "    timeout-minutes: 10\n"
            "  job_b:\n"
            "    runs-on: ubuntu-24.04\n"
            "    steps:\n"
            "      - name: Step-only timeout must not satisfy job timeout\n"
            "        timeout-minutes: 5\n"
            "        run: echo hi\n"
        )
        self.assertEqual(_fallback_jobs_missing_timeout(wf_missing), ["job_b"])


if __name__ == "__main__":
    unittest.main()
