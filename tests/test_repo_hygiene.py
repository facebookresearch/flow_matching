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

try:
    import yaml  # type: ignore[import-untyped]
except ModuleNotFoundError:
    yaml = None

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DISALLOWED_NB_PATH_RE = re.compile(
    r"(?:/tmp/|/home/[^/\s]+/|/Users/[^/\s]+/|venv/lib/python)", re.IGNORECASE
)
_HARDCODED_CUDA_RE = re.compile(r"\bcuda:[1-9]\b")
_UNTRUSTED_GH_EXPR_RE = re.compile(
    r"\$\{\{\s*github\.(event\.|head_ref|base_ref)", re.IGNORECASE
)


class TestRepoHygiene(unittest.TestCase):
    def test_all_python_files_have_license_header_and_py310_ast_without_syntax_warnings(
        self,
    ) -> None:
        checked = 0
        for root_name in ("flow_matching", "tests", "examples", "docs"):
            root = _REPO_ROOT / root_name
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.py")):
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

        examples_readme = (_REPO_ROOT / "examples" / "README.md").read_text(
            encoding="utf-8"
        )
        for nb_path in notebooks:
            rel = str(nb_path.relative_to(_REPO_ROOT))
            with self.subTest(notebook=rel):
                raw = nb_path.read_text(encoding="utf-8")
                nb = json.loads(raw)
                self.assertIn("cells", nb)

                if nb_path.parent == _REPO_ROOT / "examples":
                    self.assertIn(
                        nb_path.name,
                        examples_readme,
                        f"Top-level notebook {nb_path.name} missing from examples/README.md",
                    )

                for cell_idx, cell in enumerate(nb["cells"]):
                    if cell.get("cell_type") != "code":
                        continue
                    src = "".join(cell.get("source", []))
                    self.assertIsNone(
                        _HARDCODED_CUDA_RE.search(src),
                        f"Hardcoded non-zero CUDA device in {rel}#cell{cell_idx}",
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
                        out_text = "".join(out.get("text", []))
                        self.assertIsNone(
                            _DISALLOWED_NB_PATH_RE.search(out_text),
                            f"Local filesystem path leaked in {rel}#cell{cell_idx} output",
                        )

    def test_github_workflows_structure_permissions_and_timeouts(self) -> None:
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
                self.assertRegex(
                    text,
                    re.compile(r"^permissions:\n  contents: read\b", re.M),
                    f"{wf_path.name} must define top-level read-only permissions",
                )
                self.assertNotIn("write-all", text)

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
                        for step in job_cfg.get("steps", []):
                            run_cmd = step.get("run")
                            if isinstance(run_cmd, str):
                                self.assertIsNone(
                                    _UNTRUSTED_GH_EXPR_RE.search(run_cmd),
                                    f"Untrusted GitHub expression in {wf_path.name}/{job_name}",
                                )


if __name__ == "__main__":
    unittest.main()
