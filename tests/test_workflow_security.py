# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import pathlib
import re
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"
_PINNED_SHA_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_UNTRUSTED_EXPR_RE = re.compile(
    r"\$\{\{\s*github\.(event\.|head_ref|base_ref)", re.IGNORECASE
)


class TestWorkflowSecurity(unittest.TestCase):
    def test_all_workflow_actions_are_sha_pinned_and_checkout_disables_credentials(
        self,
    ) -> None:
        workflow_files = sorted(
            list(_WORKFLOWS_DIR.glob("*.yaml")) + list(_WORKFLOWS_DIR.glob("*.yml"))
        )
        self.assertGreater(len(workflow_files), 0)

        for wf_path in workflow_files:
            with self.subTest(workflow=wf_path.name):
                text = wf_path.read_text(encoding="utf-8")
                lines = text.splitlines()

                # Top-level least-privilege read-only permissions.
                self.assertRegex(
                    text,
                    re.compile(r"^permissions:\n  contents: read\b", re.M),
                    f"{wf_path.name} must set top-level 'permissions: contents: read'",
                )
                self.assertNotIn("write-all", text)

                uses_count = 0
                checkout_count = 0
                for idx, line in enumerate(lines):
                    uses_match = re.match(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)", line)
                    if uses_match:
                        uses_count += 1
                        action_ref = uses_match.group(1)
                        self.assertRegex(
                            action_ref,
                            _PINNED_SHA_RE,
                            f"{wf_path.name}:{idx + 1} uses unpinned action {action_ref!r}",
                        )
                        if action_ref.startswith("actions/checkout@"):
                            checkout_count += 1
                            # Inspect the step's indented block for persist-credentials: false.
                            step_indent = len(line) - len(line.lstrip())
                            block_lines = []
                            for follow in lines[idx + 1 :]:
                                if follow.strip() == "":
                                    continue
                                follow_indent = len(follow) - len(follow.lstrip())
                                if follow_indent <= step_indent:
                                    break
                                block_lines.append(follow.strip())
                            self.assertIn(
                                "persist-credentials: false",
                                block_lines,
                                f"{wf_path.name}:{idx + 1} actions/checkout must set "
                                "'persist-credentials: false'",
                            )

                self.assertGreater(uses_count, 0)
                self.assertGreater(checkout_count, 0)

    def test_no_untrusted_github_expressions_in_run_blocks(self) -> None:
        workflow_files = sorted(
            list(_WORKFLOWS_DIR.glob("*.yaml")) + list(_WORKFLOWS_DIR.glob("*.yml"))
        )
        for wf_path in workflow_files:
            with self.subTest(workflow=wf_path.name):
                lines = wf_path.read_text(encoding="utf-8").splitlines()
                in_run_block = False
                run_indent = 0
                for idx, line in enumerate(lines):
                    stripped = line.lstrip()
                    indent = len(line) - len(stripped)
                    if in_run_block:
                        if stripped != "" and indent <= run_indent:
                            in_run_block = False
                        else:
                            self.assertIsNone(
                                _UNTRUSTED_EXPR_RE.search(line),
                                f"Untrusted expression inside run block at "
                                f"{wf_path.name}:{idx + 1}: {line}",
                            )
                            continue
                    run_match = re.match(r"^(?:-\s*)?run:\s*(.*)$", stripped)
                    if run_match:
                        inline_val = run_match.group(1).strip()
                        if inline_val in ("|", "|-", "|+", ">", ">-", ">+"):
                            in_run_block = True
                            run_indent = indent
                        else:
                            self.assertIsNone(
                                _UNTRUSTED_EXPR_RE.search(inline_val),
                                f"Untrusted expression inside run step at "
                                f"{wf_path.name}:{idx + 1}: {line}",
                            )


if __name__ == "__main__":
    unittest.main()
