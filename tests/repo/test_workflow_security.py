# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import pathlib
import re
import unittest
from typing import Any, List, Optional, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"
_HAS_PYYAML = importlib.util.find_spec("yaml") is not None

_PINNED_SHA_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
_TRAILING_VERSION_COMMENT_RE = re.compile(r"#\s*(\S+)")
_EXPR_RE = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
# Untrusted in run: steps: github.event/head_ref/base_ref, any whole-github or
# bracket access, and any env context access (env values can come from
# $GITHUB_ENV writes; read them as shell variables like $VAR instead). The
# lookbehind skips names that are not these contexts (steps.env,
# inputs.github-token, 'github').
_UNTRUSTED_CTX_RE = re.compile(
    r"""(?<![\w.'-])(?:github\s*\.\s*(?:event|head_ref|base_ref)\b"""
    r"""|github\b(?!\s*\.)|env\b)""",
    re.IGNORECASE,
)
# Reject predictable shell redirects and virtualenv paths directly inside /tmp/
# (CWE-377); use mktemp / mktemp -d inside $RUNNER_TEMP instead.
_FIXED_TMP_WRITE_RE = re.compile(r"(?<![-=>])(?:>>|>\||>)\s*['\"]?/tmp/")
_PYTHON_BIN_RE = re.compile(r"^python[0-9.]*$")
_PYTHON_OPT_VALUE_FLAGS = frozenset({"-W", "-X"})
# `-m venv`, `-Im venv`, `-mvenv`: boolean flags may be combined before `m`.
_PYTHON_MODULE_FLAG_RE = re.compile(r"-[bBdEiIOPqsSuvx]*m(\S*)")
# Shell words that can precede the program of a simple command.
_SHELL_CMD_PREFIXES = frozenset(
    {"!", "{", "if", "then", "elif", "else", "while", "until", "do"}
)
_VENV_VALUE_FLAGS = frozenset(
    {"--prompt", "-p", "--python", "--python-preference", "--link-mode"}
)
_SHELL_TOKEN_RE = re.compile(r"""(?:"[^"]*"|'[^']*'|[^\s]+)""")
_HEREDOC_OPENER_RE = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_BLOCK_SCALAR_RE = re.compile(r"^[|>][0-9+-]*$")


def _blank_arithmetic(text: str) -> str:
    """Blank each `((...))` span (also inside `$((...))`) in linear time."""
    out: List[str] = []
    i = 0
    while True:
        j = text.find("((", i)
        if j < 0:
            break
        k = text.find("))", j + 2)
        if k < 0:
            break
        out.append(text[i:j])
        out.append(" ")
        i = k + 2
    out.append(text[i:])
    return "".join(out)


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if text[idx] is preceded by an odd number of backslashes."""
    bs = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 1


def _at_yaml_scalar_start(text: str, idx: int, *, boundaries: str) -> bool:
    """Return True if text[idx] is at the start of a YAML scalar (not inside a plain scalar)."""
    j = idx - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    return j < 0 or text[j] in boundaries


def _strip_flow_comments(text: str) -> str:
    """Drop YAML comments from a (multi-line) flow collection, keeping quoted '#'."""
    out: List[str] = []
    in_single = False
    in_double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    out.append("''")
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == '"' and not _is_escaped(text, i):
                in_double = False
        elif ch in "'\"" and _at_yaml_scalar_start(text, i, boundaries="{[:,\n"):
            in_single = ch == "'"
            in_double = ch == '"'
        elif ch == "#" and (i == 0 or text[i - 1].isspace()):
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_flow_mapping(text: str) -> dict[str, str]:
    """Parse top-level key: value pairs from a YAML flow mapping `{ ... }`."""
    s = text.strip()
    if not s.startswith("{"):
        return {}
    in_single = False
    in_double = False
    depth = 0
    end_idx = len(s)
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'" and not in_double:
            if in_single:
                if i + 1 < len(s) and s[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
            elif _at_yaml_scalar_start(s, i, boundaries="{[:,"):
                in_single = True
        elif ch == '"' and not in_single and not _is_escaped(s, i):
            if in_double:
                in_double = False
            elif _at_yaml_scalar_start(s, i, boundaries="{[:,"):
                in_double = True
        elif not in_single and not in_double:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
        i += 1

    body = s[1:end_idx]
    entries: List[str] = []
    start = 0
    in_single = False
    in_double = False
    depth = 0
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "'" and not in_double:
            if in_single:
                if i + 1 < len(body) and body[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
            elif _at_yaml_scalar_start(body, i, boundaries="{[:,"):
                in_single = True
        elif ch == '"' and not in_single and not _is_escaped(body, i):
            if in_double:
                in_double = False
            elif _at_yaml_scalar_start(body, i, boundaries="{[:,"):
                in_double = True
        elif not in_single and not in_double:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                entries.append(body[start:i])
                start = i + 1
        i += 1
    if start <= len(body):
        entries.append(body[start:])

    result: dict[str, str] = {}
    for entry in entries:
        in_single = False
        in_double = False
        depth = 0
        colon_idx = -1
        i = 0
        while i < len(entry):
            ch = entry[i]
            if ch == "'" and not in_double:
                if in_single:
                    if i + 1 < len(entry) and entry[i + 1] == "'":
                        i += 2
                        continue
                    in_single = False
                elif _at_yaml_scalar_start(entry, i, boundaries="{[:,"):
                    in_single = True
            elif ch == '"' and not in_single and not _is_escaped(entry, i):
                if in_double:
                    in_double = False
                elif _at_yaml_scalar_start(entry, i, boundaries="{[:,"):
                    in_double = True
            elif not in_single and not in_double:
                if ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth = max(0, depth - 1)
                elif ch == ":" and depth == 0:
                    colon_idx = i
                    break
            i += 1
        if colon_idx != -1:
            key = _unquote_yaml_scalar(entry[:colon_idx])
            val = entry[colon_idx + 1 :].strip()
            if key:
                result[key] = val
    return result


_SHELL_WRAPPER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "command": frozenset(),
    "time": frozenset({"-f", "--format", "-o", "--output"}),
    "exec": frozenset({"-a"}),
    "nohup": frozenset(),
    "nice": frozenset({"-n", "--adjustment"}),
    "sudo": frozenset(
        {
            "-u",
            "--user",
            "-g",
            "--group",
            "-C",
            "-D",
            "--chdir",
            "-h",
            "-p",
            "-r",
            "-t",
            "-T",
            "-U",
        }
    ),
}


def _has_fixed_tmp_venv_target(venv_line: str) -> bool:
    """Return True if a venv/virtualenv/uv venv command targets a positional /tmp/ path."""
    for cmd in re.split(r"[;|&()]", venv_line):
        tokens = _SHELL_TOKEN_RE.findall(cmd)
        if not tokens:
            continue
        # Skip leading environment assignments and ordinary shell command prefixes
        # (e.g. `env FOO=1`, `command`, `time`, `exec`) in linear time.
        cmd_idx = 0
        while cmd_idx < len(tokens):
            tok = tokens[cmd_idx]
            if "=" in tok and not tok.startswith(("-", "'", '"')):
                cmd_idx += 1
                continue
            tok_base = tok.strip("'\"").rsplit("/", 1)[-1]
            if tok in _SHELL_CMD_PREFIXES:
                cmd_idx += 1
                continue
            if tok_base == "timeout":
                # timeout [OPTION]... DURATION COMMAND
                cmd_idx += 1
                while cmd_idx < len(tokens) and tokens[cmd_idx].startswith("-"):
                    opt = tokens[cmd_idx]
                    cmd_idx += 1
                    if opt in ("-k", "--kill-after", "-s", "--signal"):
                        cmd_idx += 1
                cmd_idx += 1
                continue
            if tok_base in _SHELL_WRAPPER_VALUE_FLAGS:
                wrapper_val_flags = _SHELL_WRAPPER_VALUE_FLAGS[tok_base]
                cmd_idx += 1
                while cmd_idx < len(tokens) and tokens[cmd_idx].startswith("-"):
                    opt = tokens[cmd_idx]
                    cmd_idx += 1
                    if opt == "--":
                        break
                    if "=" not in opt and opt in wrapper_val_flags:
                        cmd_idx += 1
                continue
            break
        if cmd_idx >= len(tokens):
            continue
        prog = tokens[cmd_idx].strip("'\"")
        base = prog.rsplit("/", 1)[-1]
        arg_start: Optional[int] = None
        if base == "virtualenv":
            arg_start = cmd_idx + 1
        elif (
            base == "uv" and cmd_idx + 1 < len(tokens) and tokens[cmd_idx + 1] == "venv"
        ):
            arg_start = cmd_idx + 2
        elif _PYTHON_BIN_RE.fullmatch(base):
            j = cmd_idx + 1
            while j < len(tokens):
                t = tokens[j]
                m_flag = _PYTHON_MODULE_FLAG_RE.fullmatch(t)
                if m_flag is not None:
                    if m_flag.group(1) == "venv":
                        arg_start = j + 1
                    elif not m_flag.group(1) and tokens[j + 1 : j + 2] == ["venv"]:
                        arg_start = j + 2
                    break
                if t in _PYTHON_OPT_VALUE_FLAGS:
                    j += 2
                elif t.startswith("-"):
                    j += 1
                else:
                    break
        if arg_start is None:
            continue
        idx = arg_start
        skip_flags = False
        while idx < len(tokens):
            tok = tokens[idx]
            if not skip_flags and tok == "--":
                skip_flags = True
                idx += 1
                continue
            if not skip_flags and tok.startswith("-"):
                if tok.startswith("--dest="):
                    if tok.split("=", 1)[1].strip("'\"").startswith("/tmp/"):
                        return True
                    idx += 1
                elif "=" not in tok and tok in _VENV_VALUE_FLAGS:
                    idx += 2
                else:
                    idx += 1
                continue
            unquoted = tok.strip("'\"")
            if unquoted.startswith("/tmp/"):
                return True
            idx += 1
    return False


def _has_fixed_tmp_write(run_text: str) -> bool:
    """Detect shell redirections or venv creation targeting fixed /tmp/ paths."""
    heredoc_delim: Optional[str] = None
    in_single = False
    in_double = False
    # Parts of a logical line continued with `\`-newline, joined once (linear).
    pending_out: List[str] = []
    pending_venv: List[str] = []
    for raw_line in run_text.splitlines():
        if heredoc_delim is not None:
            if raw_line.strip() == heredoc_delim:
                heredoc_delim = None
            continue
        out: List[str] = []
        venv_out: List[str] = []
        comment = False
        i = 0
        while i < len(raw_line):
            ch = raw_line[i]
            if ch == "'" and not in_double:
                in_single = not in_single
                out.append(ch)
                venv_out.append(ch)
            elif ch == '"' and not in_single:
                if not _is_escaped(raw_line, i):
                    in_double = not in_double
                out.append(ch)
                venv_out.append(ch)
            elif ch == "#" and not in_single and not in_double:
                if i == 0 or raw_line[i - 1].isspace():
                    comment = True
                    break
                out.append(ch)
                venv_out.append(ch)
            elif ch in "<>" and (in_single or in_double):
                out.append(" ")
                venv_out.append(" ")
            elif in_single or in_double:
                out.append(ch)
                venv_out.append(" " if ch in ";|&()" else ch)
            else:
                out.append(ch)
                venv_out.append(ch)
            i += 1
        line_out = "".join(out)
        line_venv = "".join(venv_out)
        # Join `\`-newline continuations (outside comments and single quotes).
        if (
            not comment
            and not in_single
            and raw_line.endswith("\\")
            and _is_escaped(raw_line + " ", len(raw_line))
        ):
            pending_out.append(line_out[:-1])
            pending_venv.append(line_venv[:-1])
            continue
        sanitized = "".join(pending_out) + line_out
        venv_line = "".join(pending_venv) + line_venv
        pending_out.clear()
        pending_venv.clear()
        if _FIXED_TMP_WRITE_RE.search(sanitized) or _has_fixed_tmp_venv_target(
            venv_line
        ):
            return True
        if not in_single and not in_double:
            hd_match = _HEREDOC_OPENER_RE.search(_blank_arithmetic(sanitized))
            if hd_match:
                heredoc_delim = hd_match.group(2)
    # A `\` on the last line continues into the end of the script.
    return bool(pending_out) and (
        _FIXED_TMP_WRITE_RE.search("".join(pending_out)) is not None
        or _has_fixed_tmp_venv_target("".join(pending_venv))
    )


def _strip_yaml_comment(line: str) -> str:
    """Strip an unquoted trailing YAML comment while preserving quoted '#'."""
    in_single = False
    in_double = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if i == 0 or line[i - 1] != "\\":
                in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _unquote_yaml_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        inner = value[1:-1]
        if value[0] == "'":
            return inner.replace("''", "'")
        return inner.replace('\\"', '"').replace("\\\\", "\\")
    return value


def _find_untrusted_expressions(text: str) -> List[str]:
    bad: List[str] = []
    for match in _EXPR_RE.finditer(text):
        body = match.group(1)
        if _UNTRUSTED_CTX_RE.search(body):
            bad.append(match.group(0))
    return bad


_DISALLOWED_TRIGGERS = frozenset({"pull_request_target", "workflow_run"})
_MAIN_PUSH_EVENT_RE = re.compile(r"^github\.event_name\s*==\s*'push'$")
_MAIN_PUSH_REF_RE = re.compile(r"^github\.ref\s*==\s*'refs/heads/main'$")
_RELEASE_EVENT_RE = re.compile(r"^github\.event_name\s*==\s*'release'$")
_RELEASE_PUBLISHED_ACTION_RE = re.compile(r"^github\.event\.action\s*==\s*'published'$")


def _split_top_level_and(expr: str) -> Optional[List[str]]:
    """Split a GitHub Actions expression on top-level `&&` outside `'...'` and `(...)`."""
    parts: List[str] = []
    depth = 0
    in_quote = False
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if in_quote:
            if ch == "'":
                if i + 1 < n and expr[i + 1] == "'":
                    i += 2
                    continue
                in_quote = False
            i += 1
            continue
        if ch == "'":
            in_quote = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth < 0:
                return None
            i += 1
            continue
        if ch == "&" and i + 1 < n and expr[i + 1] == "&" and depth == 0:
            parts.append(expr[start:i].strip())
            i += 2
            start = i
            continue
        if ch == "|" and i + 1 < n and expr[i + 1] == "|":
            return None
        if ch == "!":
            return None
        i += 1
    if in_quote or depth != 0:
        return None
    parts.append(expr[start:].strip())
    return parts


def _strip_outer_parens(expr: str) -> str:
    cur = expr.strip()
    while cur.startswith("(") and cur.endswith(")"):
        depth = 0
        in_q = False
        closes_at_end = True
        i = 0
        while i < len(cur):
            ch = cur[i]
            if in_q:
                if ch == "'":
                    if i + 1 < len(cur) and cur[i + 1] == "'":
                        i += 2
                        continue
                    in_q = False
                i += 1
                continue
            if ch == "'":
                in_q = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(cur) - 1:
                    closes_at_end = False
                    break
            i += 1
        if closes_at_end and depth == 0:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def _has_main_push_guard(job_if: str) -> bool:
    """Require strict conjunction of github.event_name == 'push' && github.ref == 'refs/heads/main'."""
    expr = job_if.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    # Mixed template `${{ ... }} && ...` evaluates as a truthy non-empty string in GHA.
    if not expr or "${{" in expr or "}}" in expr:
        return False
    parts = _split_top_level_and(_strip_outer_parens(expr))
    if not parts:
        return False
    has_event = False
    has_ref = False
    for part in parts:
        clause = _strip_outer_parens(part)
        if not clause:
            return False
        if _MAIN_PUSH_EVENT_RE.fullmatch(clause):
            has_event = True
        elif _MAIN_PUSH_REF_RE.fullmatch(clause):
            has_ref = True
    return has_event and has_ref


def _has_release_published_guard(job_if: str) -> bool:
    """Require strict conjunction of github.event_name == 'release' && github.event.action == 'published'."""
    expr = job_if.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    if not expr or "${{" in expr or "}}" in expr:
        return False
    parts = _split_top_level_and(_strip_outer_parens(expr))
    if not parts:
        return False
    has_event = False
    has_action = False
    for part in parts:
        clause = _strip_outer_parens(part)
        if not clause:
            return False
        if _RELEASE_EVENT_RE.fullmatch(clause):
            has_event = True
        elif _RELEASE_PUBLISHED_ACTION_RE.fullmatch(clause):
            has_action = True
    return has_event and has_action


def _is_static_env_name_value(val: str) -> bool:
    """Require a non-empty static literal environment name (no `${{ ... }}` expressions)."""
    stripped = val.strip()
    return bool(stripped) and "${{" not in stripped and "}}" not in stripped


def _has_protected_environment_yaml(env_val: Any) -> bool:
    if isinstance(env_val, str):
        return _is_static_env_name_value(env_val)
    if isinstance(env_val, dict):
        env_name = env_val.get("name")
        return isinstance(env_name, str) and _is_static_env_name_value(env_name)
    return False


def _validate_workflow_yaml(text: str, name: str) -> List[str]:
    """Validate workflow security invariants using PyYAML's yaml.safe_load."""
    yaml_mod = importlib.import_module("yaml")
    data = yaml_mod.safe_load(text)
    errors: List[str] = []
    if not isinstance(data, dict):
        return [f"{name}: workflow root must be a YAML mapping"]

    # Check triggers (YAML 1.1 loads bare `on:` as boolean True).
    triggers = data[True] if True in data else data.get("on")
    if isinstance(triggers, dict):
        for trig in _DISALLOWED_TRIGGERS:
            if trig in triggers:
                errors.append(f"{name}: {trig} trigger is disallowed")
    elif isinstance(triggers, list):
        for trig in _DISALLOWED_TRIGGERS:
            if trig in triggers:
                errors.append(f"{name}: {trig} trigger is disallowed")
    elif triggers in _DISALLOWED_TRIGGERS:
        errors.append(f"{name}: {triggers} trigger is disallowed")

    # Top-level least-privilege permissions: exactly {"contents": "read"}.
    top_perms = data.get("permissions")
    if top_perms != {"contents": "read"}:
        errors.append(
            f"{name}: top-level permissions must be exactly {{'contents': 'read'}}, "
            f"got {top_perms!r}"
        )

    jobs = data.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        errors.append(f"{name}: workflow must define at least one job")
        return errors

    uses_count = 0
    checkout_count = 0
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        job_uses = job.get("uses")
        if job_uses is not None:
            uses_count += 1
            if not isinstance(job_uses, str) or (
                not job_uses.startswith("./") and not _PINNED_SHA_RE.fullmatch(job_uses)
            ):
                errors.append(
                    f"{name}: job {job_name!r} calls unpinned reusable workflow {job_uses!r}"
                )
        job_perms = job.get("permissions")
        if job_perms is not None:
            has_write = job_perms == "write-all" or (
                isinstance(job_perms, dict)
                and any(v == "write" for v in job_perms.values())
            )
            if has_write:
                job_if = str(job.get("if", ""))
                is_oidc_only = isinstance(job_perms, dict) and job_perms == {
                    "id-token": "write"
                }
                if is_oidc_only and _has_release_published_guard(job_if):
                    if not _has_protected_environment_yaml(job.get("environment")):
                        errors.append(
                            f"{name}: job {job_name!r} grants id-token: write on release "
                            "without declaring a protected environment"
                        )
                elif not _has_main_push_guard(job_if):
                    errors.append(
                        f"{name}: job {job_name!r} grants write permissions without "
                        "a main-branch push guard"
                    )

        steps = job.get("steps") or []
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            if "uses" in step:
                uses_count += 1
                uses_val = step["uses"]
                if not isinstance(uses_val, str) or not _PINNED_SHA_RE.fullmatch(
                    uses_val
                ):
                    errors.append(
                        f"{name}: job {job_name!r} step {idx} uses unpinned action {uses_val!r}"
                    )
                elif uses_val.lower().startswith("actions/checkout@"):
                    checkout_count += 1
                    step_with = step.get("with")
                    pc_val = (
                        step_with.get("persist-credentials")
                        if isinstance(step_with, dict)
                        else None
                    )
                    if not (
                        pc_val is False
                        or (
                            isinstance(pc_val, str)
                            and pc_val.strip().lower() == "false"
                        )
                    ):
                        errors.append(
                            f"{name}: job {job_name!r} step {idx} actions/checkout must "
                            "set with.persist-credentials: false"
                        )
            if "run" in step:
                run_val = step["run"]
                if isinstance(run_val, str):
                    for expr in _find_untrusted_expressions(run_val):
                        errors.append(
                            f"{name}: job {job_name!r} step {idx} uses untrusted "
                            f"expression {expr!r} inside run"
                        )
                    if _has_fixed_tmp_write(run_val):
                        errors.append(
                            f"{name}: job {job_name!r} step {idx} writes to a fixed "
                            "/tmp/ path inside run (use mktemp inside $RUNNER_TEMP)"
                        )

    if uses_count == 0:
        errors.append(f"{name}: expected at least one action 'uses:' step")
    if checkout_count == 0:
        errors.append(f"{name}: expected at least one actions/checkout step")
    return errors


def _split_flow_sequence_items(flow_body: str) -> List[str]:
    """Split top-level items inside `[...]` while handling YAML quotes, `''`, and plain apostrophes."""
    if not (flow_body.startswith("[") and flow_body.endswith("]")):
        return []
    inner = flow_body[1:-1].strip()
    items: List[str] = []
    depth = 0
    in_q = ""
    esc = False
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if esc:
            esc = False
            i += 1
            continue
        if ch == "\\" and in_q == '"':
            esc = True
            i += 1
            continue
        if in_q:
            if ch == in_q:
                if in_q == "'" and i + 1 < n and inner[i + 1] == "'":
                    i += 2
                    continue
                in_q = ""
            i += 1
            continue
        if ch in ("'", '"') and _at_yaml_scalar_start(inner, i, boundaries=",:{[ "):
            in_q = ch
            i += 1
            continue
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 0:
            item_str = inner[start:i].strip()
            if item_str:
                items.append(item_str)
            start = i + 1
        i += 1
    tail_item = inner[start:].strip()
    if tail_item:
        items.append(tail_item)
    return items


def _split_step_blocks(lines: List[str]) -> List[Tuple[int, int, List[str]]]:
    """Extract each YAML list item under `steps:` as (start_line, item_indent, lines)."""
    blocks: List[Tuple[int, int, List[str]]] = []
    i = 0
    while i < len(lines):
        cleaned = _strip_yaml_comment(lines[i])
        stripped = cleaned.lstrip()
        indent = len(cleaned) - len(stripped)
        if re.match(r"^(?:['\"])?steps(?:['\"])?:\s*(?:\[.*)?$", stripped):
            steps_indent = indent
            rhs = stripped.split(":", 1)[1].strip()
            if rhs.startswith("["):
                start_ln = i + 1
                flow_parts = [rhs]
                while not "".join(flow_parts).rstrip().endswith("]") and i + 1 < len(
                    lines
                ):
                    i += 1
                    flow_parts.append(_strip_yaml_comment(lines[i]).strip())
                flow_body = " ".join(flow_parts).strip()
                for item_str in _split_flow_sequence_items(flow_body):
                    blocks.append(
                        (start_ln, indent + 2, [f"{' ' * (indent + 2)}- {item_str}"])
                    )
                i += 1
                continue
            i += 1
            while i < len(lines):
                cur_clean = _strip_yaml_comment(lines[i])
                cur_strip = cur_clean.lstrip()
                cur_indent = len(cur_clean) - len(cur_strip)
                if cur_strip == "":
                    i += 1
                    continue
                if cur_indent <= steps_indent:
                    break
                if cur_strip.startswith("- ") or cur_strip == "-":
                    item_indent = cur_indent
                    start_line = i + 1
                    item_lines = [lines[i]]
                    i += 1
                    while i < len(lines):
                        nxt_clean = _strip_yaml_comment(lines[i])
                        nxt_strip = nxt_clean.lstrip()
                        nxt_indent = len(nxt_clean) - len(nxt_strip)
                        if nxt_strip != "" and nxt_indent <= item_indent:
                            break
                        item_lines.append(lines[i])
                        i += 1
                    blocks.append((start_line, item_indent, item_lines))
                    continue
                i += 1
            continue
        i += 1
    return blocks


def _parse_step_fields(
    item_lines: List[str], item_indent: int
) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Parse (uses, persist_credentials_under_with, run_texts) from one step block."""
    first_clean = _strip_yaml_comment(item_lines[0])
    first_after_dash = first_clean[item_indent + 1 :].strip()

    # Handle single-line or multiline flow-mapping step: `- { uses: ..., with: ... }`.
    if first_after_dash.startswith("{"):
        flow_text = _strip_flow_comments(
            "\n".join([item_lines[0][item_indent + 1 :]] + item_lines[1:])
        )
        joined = " ".join(ln.strip() for ln in flow_text.splitlines())
        fields = _parse_flow_mapping(joined)
        uses_val = _unquote_yaml_scalar(fields["uses"]) if "uses" in fields else None
        run_texts = [_unquote_yaml_scalar(fields["run"])] if "run" in fields else []
        persist_val: Optional[str] = None
        if "with" in fields and fields["with"].startswith("{"):
            with_fields = _parse_flow_mapping(fields["with"])
            if "persist-credentials" in with_fields:
                persist_val = _unquote_yaml_scalar(
                    with_fields["persist-credentials"]
                ).lower()
        return uses_val, persist_val, run_texts

    # Normalize first line `- key: val` to the step key indentation (`item_indent + 2`).
    norm_lines: List[Tuple[int, str]] = []
    if first_after_dash:
        norm_lines.append((item_indent + 2, first_after_dash))
    for ln in item_lines[1:]:
        cleaned = _strip_yaml_comment(ln)
        stripped = cleaned.lstrip()
        indent = len(cleaned) - len(stripped)
        norm_lines.append((indent, stripped))

    step_key_indent: Optional[int] = None
    for ind, text in norm_lines:
        if text:
            step_key_indent = ind
            break
    if step_key_indent is None:
        return None, None, []

    uses_val = None
    persist_val = None
    run_texts = []

    idx = 0
    while idx < len(norm_lines):
        ind, text = norm_lines[idx]
        if not text or ind != step_key_indent:
            idx += 1
            continue

        uses_m = re.match(r"""^['"]?uses['"]?:\s*(.*)$""", text)
        if uses_m:
            raw_val = uses_m.group(1).strip()
            if raw_val:
                uses_val = _unquote_yaml_scalar(raw_val)
                idx += 1
            else:
                # Multiline scalar value on following indented line(s).
                idx += 1
                parts = []
                while idx < len(norm_lines):
                    n_ind, n_text = norm_lines[idx]
                    if n_text and n_ind <= step_key_indent:
                        break
                    if n_text:
                        parts.append(_unquote_yaml_scalar(n_text))
                    idx += 1
                uses_val = " ".join(parts).strip()
            continue

        with_m = re.match(r"""^['"]?with['"]?:\s*(.*)$""", text)
        if with_m:
            inline_with = with_m.group(1).strip()
            if inline_with.startswith("{"):
                with_fields = _parse_flow_mapping(inline_with)
                if "persist-credentials" in with_fields:
                    persist_val = _unquote_yaml_scalar(
                        with_fields["persist-credentials"]
                    ).lower()
                idx += 1
            else:
                idx += 1
                while idx < len(norm_lines):
                    n_ind, n_text = norm_lines[idx]
                    if n_text and n_ind <= step_key_indent:
                        break
                    pc_m = re.match(
                        r"""^['"]?persist-credentials['"]?:\s*(.+)$""", n_text
                    )
                    if pc_m:
                        persist_val = _unquote_yaml_scalar(pc_m.group(1)).lower()
                    idx += 1
            continue

        run_m = re.match(r"""^['"]?run['"]?:\s*(.*)$""", text)
        if run_m:
            raw_run = run_m.group(1).strip()
            collected = []
            if raw_run and not _BLOCK_SCALAR_RE.match(raw_run):
                collected.append(_unquote_yaml_scalar(raw_run))
            idx += 1
            while idx < len(norm_lines):
                n_ind, n_text = norm_lines[idx]
                if n_text and n_ind <= step_key_indent:
                    break
                if n_text:
                    collected.append(n_text)
                idx += 1
            run_texts.append("\n".join(collected))
            continue

        idx += 1

    return uses_val, persist_val, run_texts


def _is_oidc_only_perm_fallback(perm_parts: List[str]) -> bool:
    """Return True iff fallback-parsed permissions grant strictly {'id-token': 'write'}."""
    cleaned = [p.strip() for p in perm_parts if p.strip()]
    if not cleaned:
        return False
    joined = " ".join(cleaned)
    if joined.startswith("*") or "write-all" in joined or "<<" in joined:
        return False
    if joined.startswith("{"):
        parsed = _parse_flow_mapping(joined)
        return len(parsed) == 1 and {
            _unquote_yaml_scalar(k): _unquote_yaml_scalar(v) for k, v in parsed.items()
        } == {"id-token": "write"}
    kv: dict[str, str] = {}
    for entry in cleaned:
        if ":" not in entry:
            return False
        k, _, v = entry.partition(":")
        key = _unquote_yaml_scalar(k.strip())
        val = _unquote_yaml_scalar(v.strip())
        if not key or not val or val.startswith("*"):
            return False
        kv[key] = val
    return kv == {"id-token": "write"}


_YAML_NON_STRING_SCALAR_RE = re.compile(
    r"^(?:null|~|true|false|yes|no|on|off|"
    r"\d{4}-\d{2}-\d{2}(?:[tT ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[zZ]|[+-]\d{2}:\d{2})?)?|"
    r"[+-]?(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?|"
    r"0x[0-9a-fA-F_]+|0o[0-7_]+|[+-]?\.(?:inf|nan))$",
    re.IGNORECASE,
)
_YAML_ALIAS_TOKEN_RE = re.compile(r"(?:^|[\s:,\[\{])\*[A-Za-z0-9_.-]+")


def _is_valid_static_env_name_fallback(raw: str) -> bool:
    """Reject empty, non-string, aliased, anchored, tagged, block-scalar, collection, or dynamic env names."""
    val = raw.strip()
    if not val:
        return False
    if val[0] in ("*", "&", "!", "|", ">", "[", "{", "?"):
        return False
    if "${{" in val or "}}" in val:
        return False
    is_quoted = len(val) >= 2 and val[0] in ("'", '"') and val[-1] == val[0]
    if not is_quoted and _YAML_NON_STRING_SCALAR_RE.fullmatch(val):
        return False
    unquoted = _unquote_yaml_scalar(val)
    return _is_static_env_name_value(unquoted)


def _has_protected_env_fallback(env_rhs: str, sub_lines: List[Tuple[int, str]]) -> bool:
    """Return True iff fallback-parsed job `environment:` names a valid static environment."""
    rhs = env_rhs.strip()
    if rhs.startswith(("*", "&", "!", "|", ">", "[")):
        return False
    if rhs.startswith("{"):
        flow_env = " ".join([rhs] + [s.strip() for _, s in sub_lines]).strip()
        parsed = _parse_flow_mapping(flow_env)
        if "<<" in parsed or "name" not in parsed:
            return False
        return _is_valid_static_env_name_fallback(parsed["name"])
    if rhs:
        folded = " ".join([rhs] + [s.strip() for _, s in sub_lines]).strip()
        return _is_valid_static_env_name_fallback(folded)
    if not sub_lines:
        return False
    child_indent = sub_lines[0][0]
    name_values: List[str] = []
    idx = 0
    while idx < len(sub_lines):
        sub_ind, sub_text = sub_lines[idx]
        if sub_ind != child_indent:
            idx += 1
            continue
        m = re.match(r"^(?:['\"])?name(?:['\"])?:\s*(.*)$", sub_text.strip())
        if m:
            first_part = m.group(1).strip()
            parts = [first_part] if first_part else []
            idx += 1
            while idx < len(sub_lines) and sub_lines[idx][0] > child_indent:
                parts.append(sub_lines[idx][1].strip())
                idx += 1
            name_values.append(" ".join(parts))
            continue
        idx += 1
    return bool(name_values) and all(
        _is_valid_static_env_name_fallback(v) for v in name_values
    )


def _extract_job_metadata_fallback(
    lines: List[str],
) -> List[
    Tuple[str, str, bool, bool, bool, Optional[str], List[Tuple[int, int, List[str]]]]
]:
    """Extract (job_name, job_if, job_has_write, job_oidc_only_write, job_has_env, job_uses, extra_flow_steps) without PyYAML."""
    jobs_start = next(
        (
            idx
            for idx, ln in enumerate(lines)
            if re.fullmatch(
                r"(?:['\"])?jobs(?:['\"])?:", _strip_yaml_comment(ln).rstrip()
            )
        ),
        None,
    )
    if jobs_start is None:
        return []

    job_indent: Optional[int] = None
    cur_job: Optional[str] = None
    cur_rhs: str = ""
    cur_start_ln: int = 0
    cur_lines: List[str] = []
    raw_jobs: List[Tuple[str, int, str, List[str]]] = []

    for offset, raw_ln in enumerate(lines[jobs_start + 1 :], start=jobs_start + 2):
        cln = _strip_yaml_comment(raw_ln).rstrip()
        stp = cln.lstrip()
        if not stp:
            continue
        ind = len(cln) - len(stp)
        if ind == 0:
            break
        if job_indent is None:
            job_indent = ind
        if ind == job_indent and ":" in stp:
            if cur_job is not None:
                raw_jobs.append((cur_job, cur_start_ln, cur_rhs, cur_lines))
            k_part, _, v_part = stp.partition(":")
            cur_job = k_part.strip().strip("'\"")
            cur_start_ln = offset
            cur_rhs = v_part.strip()
            cur_lines = []
        elif cur_job is not None and ind > job_indent:
            cur_lines.append(cln)
    if cur_job is not None:
        raw_jobs.append((cur_job, cur_start_ln, cur_rhs, cur_lines))

    results: List[
        Tuple[
            str, str, bool, bool, bool, Optional[str], List[Tuple[int, int, List[str]]]
        ]
    ] = []
    for jname, jstart, jrhs, jlines in raw_jobs:
        job_if = ""
        job_has_write = False
        job_oidc_only_write = False
        job_has_env = False
        job_uses: Optional[str] = None
        extra_steps: List[Tuple[int, int, List[str]]] = []

        # A job body that is a YAML alias (`pwn: *base`) cannot be read without PyYAML:
        # fail closed and require the main-branch push guard.
        if jrhs.startswith("*"):
            results.append((jname, job_if, True, False, False, job_uses, extra_steps))
            continue

        # Strip optional leading YAML anchors/tags (`pwn: &x !!map { ... }`) before flow-mapping check.
        flow_rhs = re.sub(r"^(?:[&!]\S+\s+)+", "", jrhs)
        # Flow-mapping job: `pwn: { runs-on: ..., permissions: write-all, steps: [...] }`
        if flow_rhs.startswith("{"):
            flow_job = " ".join([flow_rhs] + [ln.strip() for ln in jlines]).strip()
            parsed_flow = _parse_flow_mapping(flow_job)
            if "if" in parsed_flow:
                job_if = _unquote_yaml_scalar(parsed_flow["if"])
            if "uses" in parsed_flow:
                job_uses = _unquote_yaml_scalar(parsed_flow["uses"])
            if "environment" in parsed_flow:
                job_has_env = _has_protected_env_fallback(
                    parsed_flow["environment"], []
                )
            has_merge = "<<" in parsed_flow
            if has_merge:
                job_has_write = True
            if "permissions" in parsed_flow:
                p_val = parsed_flow["permissions"]
                if (
                    p_val.lstrip().startswith("*")
                    or "<<" in p_val
                    or _YAML_ALIAS_TOKEN_RE.search(p_val)
                    or "write-all" in p_val
                    or re.search(
                        r"\bwrite\b", p_val.replace("'", " ").replace('"', " ")
                    )
                ):
                    job_has_write = True
                    job_oidc_only_write = (
                        not has_merge
                        and "<<" not in p_val
                        and not _YAML_ALIAS_TOKEN_RE.search(p_val)
                        and _is_oidc_only_perm_fallback([p_val])
                    )
            if "steps" in parsed_flow and parsed_flow["steps"].startswith("["):
                for item_str in _split_flow_sequence_items(parsed_flow["steps"]):
                    extra_steps.append((jstart, 4, [f"    - {item_str}"]))
            results.append(
                (
                    jname,
                    job_if,
                    job_has_write,
                    job_oidc_only_write,
                    job_has_env,
                    job_uses,
                    extra_steps,
                )
            )
            continue

        # Block-mapping job: determine prop_indent from the FIRST mapping key line
        # (not min() across all lines, which a dedented multiline string could shrink).
        prop_indent: Optional[int] = None
        for x in jlines:
            xs = x.lstrip()
            if xs and not xs.startswith("-") and ":" in xs:
                prop_indent = len(x) - len(xs)
                break
        if prop_indent is None:
            results.append(
                (
                    jname,
                    job_if,
                    job_has_write,
                    job_oidc_only_write,
                    job_has_env,
                    job_uses,
                    extra_steps,
                )
            )
            continue

        has_merge_key = False
        j_idx = 0
        while j_idx < len(jlines):
            jln = jlines[j_idx]
            jind = len(jln) - len(jln.lstrip())
            jstp = jln.lstrip()
            if jind == prop_indent:
                if re.match(r"^(?:['\"])?if(?:['\"])?:", jstp):
                    if_rhs = jstp.split(":", 1)[1].strip()
                    if_parts = [if_rhs] if if_rhs else []
                    j_idx += 1
                    while j_idx < len(jlines):
                        sub = jlines[j_idx]
                        sub_ind = len(sub) - len(sub.lstrip())
                        if sub_ind <= prop_indent:
                            j_idx -= 1
                            break
                        if_parts.append(sub.strip())
                        j_idx += 1
                    job_if = _unquote_yaml_scalar(" ".join(if_parts))
                elif re.match(r"^(?:['\"])?uses(?:['\"])?:", jstp):
                    job_uses = _unquote_yaml_scalar(jstp.split(":", 1)[1].strip())
                elif re.match(r"^<<\s*:", jstp):
                    # A merge key can bring in `permissions` that the fallback cannot see.
                    has_merge_key = True
                    job_has_write = True
                    job_oidc_only_write = False
                elif re.match(r"^(?:['\"])?environment(?:['\"])?:", jstp):
                    e_rhs = jstp.split(":", 1)[1].strip()
                    env_subs: List[Tuple[int, str]] = []
                    j_idx += 1
                    while j_idx < len(jlines):
                        sub = jlines[j_idx]
                        sub_ind = len(sub) - len(sub.lstrip())
                        if sub_ind <= prop_indent:
                            j_idx -= 1
                            break
                        env_subs.append((sub_ind, sub.strip()))
                        j_idx += 1
                    job_has_env = _has_protected_env_fallback(e_rhs, env_subs)
                elif re.match(r"^(?:['\"])?permissions(?:['\"])?:", jstp):
                    p_rhs = jstp.split(":", 1)[1].strip()
                    if p_rhs.startswith("*"):
                        job_has_write = True
                        job_oidc_only_write = False
                    perm_parts = [p_rhs] if p_rhs else []
                    j_idx += 1
                    while j_idx < len(jlines):
                        sub = jlines[j_idx]
                        sub_ind = len(sub) - len(sub.lstrip())
                        if sub_ind <= prop_indent:
                            j_idx -= 1
                            break
                        perm_parts.append(sub.strip())
                        j_idx += 1
                    perm_blob = " ".join(perm_parts)
                    if (
                        "<<" in perm_blob
                        or _YAML_ALIAS_TOKEN_RE.search(perm_blob)
                        or "write-all" in perm_blob
                        or re.search(r"(?:^|[:\s{,'\"])write(?=$|[\s},'\"])", perm_blob)
                    ):
                        job_has_write = True
                        job_oidc_only_write = (
                            not has_merge_key
                            and "<<" not in perm_blob
                            and not _YAML_ALIAS_TOKEN_RE.search(perm_blob)
                            and _is_oidc_only_perm_fallback(perm_parts)
                        )
            j_idx += 1
        results.append(
            (
                jname,
                job_if,
                job_has_write,
                job_oidc_only_write,
                job_has_env,
                job_uses,
                extra_steps,
            )
        )
    return results


def _validate_workflow_text_fallback(text: str, name: str) -> List[str]:
    """Zero-dependency workflow validator used when PyYAML is not installed."""
    errors: List[str] = []
    lines = text.splitlines()

    for trig in _DISALLOWED_TRIGGERS:
        if any(re.search(rf"\b{trig}\b", _strip_yaml_comment(line)) for line in lines):
            errors.append(f"{name}: {trig} trigger is disallowed")

    # Verify EVERY top-level permissions block (quoted or bare) contains ONLY `contents: read`
    # (no early `break` so duplicate overriding `permissions: write-all` is caught).
    top_perm_blocks: List[List[str]] = []
    i = 0
    while i < len(lines):
        cleaned = _strip_yaml_comment(lines[i])
        m_top = re.match(r"^(?:['\"])?permissions(?:['\"])?:(.*)$", cleaned)
        if m_top and not cleaned.startswith((" ", "\t")):
            rhs = m_top.group(1).strip()
            if not rhs:
                block: List[str] = []
                i += 1
                while i < len(lines):
                    nxt = _strip_yaml_comment(lines[i])
                    if nxt.strip() == "":
                        i += 1
                        continue
                    if not nxt.startswith((" ", "\t")):
                        break
                    block.append(nxt.strip())
                    i += 1
                top_perm_blocks.append(block)
                continue
            top_perm_blocks.append([rhs])
        i += 1
    if not top_perm_blocks or any(b != ["contents: read"] for b in top_perm_blocks):
        errors.append(
            f"{name}: top-level permissions must be exactly ['contents: read'], "
            f"got {top_perm_blocks!r}"
        )

    uses_count = 0
    extra_flow_steps: List[Tuple[int, int, List[str]]] = []
    for (
        jname,
        job_if,
        job_has_write,
        job_oidc_only_write,
        job_has_env,
        job_uses,
        flow_steps,
    ) in _extract_job_metadata_fallback(lines):
        extra_flow_steps.extend(flow_steps)
        if job_uses is not None:
            uses_count += 1
            if not job_uses.startswith("./") and not _PINNED_SHA_RE.fullmatch(job_uses):
                errors.append(
                    f"{name}: job {jname!r} calls unpinned reusable workflow {job_uses!r}"
                )
        if job_has_write:
            if job_oidc_only_write and _has_release_published_guard(job_if):
                if not job_has_env:
                    errors.append(
                        f"{name}: job {jname!r} grants id-token: write on release "
                        "without declaring a protected environment"
                    )
            elif not _has_main_push_guard(job_if):
                errors.append(
                    f"{name}: job {jname!r} grants write permissions without "
                    "a main-branch push guard"
                )

    checkout_count = 0
    for start_line, item_indent, item_lines in (
        _split_step_blocks(lines) + extra_flow_steps
    ):
        uses_val, persist_val, run_texts = _parse_step_fields(item_lines, item_indent)
        if uses_val is not None:
            uses_count += 1
            if not _PINNED_SHA_RE.fullmatch(uses_val):
                errors.append(f"{name}:{start_line} uses unpinned action {uses_val!r}")
            elif uses_val.lower().startswith("actions/checkout@"):
                checkout_count += 1
                if persist_val != "false":
                    errors.append(
                        f"{name}:{start_line} actions/checkout must set "
                        "with.persist-credentials: false"
                    )
        for run_body in run_texts:
            for expr in _find_untrusted_expressions(run_body):
                errors.append(
                    f"{name}:{start_line} uses untrusted expression {expr!r} inside run"
                )
            if _has_fixed_tmp_write(run_body):
                errors.append(
                    f"{name}:{start_line} writes to a fixed /tmp/ path inside run "
                    "(use mktemp inside $RUNNER_TEMP)"
                )

    if uses_count == 0:
        errors.append(f"{name}: expected at least one action 'uses:' step")
    if checkout_count == 0:
        errors.append(f"{name}: expected at least one actions/checkout step")
    return errors


def _validate_workflow(text: str, name: str) -> List[str]:
    if _HAS_PYYAML:
        return _validate_workflow_yaml(text, name)
    return _validate_workflow_text_fallback(text, name)


def _collect_action_shas_yaml(
    workflows: List[Tuple[str, str]],
) -> dict[str, dict[str, list[str]]]:
    yaml_mod = importlib.import_module("yaml")
    seen_shas: dict[str, dict[str, list[str]]] = {}
    for wf_name, text in workflows:
        data = yaml_mod.safe_load(text)
        if not isinstance(data, dict):
            continue
        jobs = data.get("jobs") or {}
        if not isinstance(jobs, dict):
            continue
        for job in jobs.values():
            if not isinstance(job, dict):
                continue
            job_uses = job.get("uses")
            if isinstance(job_uses, str) and "@" in job_uses:
                action_name, sha = job_uses.rsplit("@", 1)
                seen_shas.setdefault(action_name.lower(), {}).setdefault(
                    sha, []
                ).append(wf_name)
            for step in job.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                uses_val = step.get("uses")
                if isinstance(uses_val, str) and "@" in uses_val:
                    action_name, sha = uses_val.rsplit("@", 1)
                    seen_shas.setdefault(action_name.lower(), {}).setdefault(
                        sha, []
                    ).append(wf_name)
    return seen_shas


def _collect_action_shas_fallback(
    workflows: List[Tuple[str, str]],
) -> dict[str, dict[str, list[str]]]:
    seen_shas: dict[str, dict[str, list[str]]] = {}
    for wf_name, text in workflows:
        wf_lines = text.splitlines()
        extra_flow_steps: List[Tuple[int, int, List[str]]] = []
        for _, _, _, _, _, job_uses, flow_steps in _extract_job_metadata_fallback(
            wf_lines
        ):
            extra_flow_steps.extend(flow_steps)
            if job_uses and "@" in job_uses:
                action_name, sha = job_uses.rsplit("@", 1)
                seen_shas.setdefault(action_name.lower(), {}).setdefault(
                    sha, []
                ).append(wf_name)
        for _, item_indent, item_lines in (
            _split_step_blocks(wf_lines) + extra_flow_steps
        ):
            uses_val, _, _ = _parse_step_fields(item_lines, item_indent)
            if uses_val and "@" in uses_val:
                action_name, sha = uses_val.rsplit("@", 1)
                seen_shas.setdefault(action_name.lower(), {}).setdefault(
                    sha, []
                ).append(wf_name)
    return seen_shas


def _extract_step_uses_version_comment(
    item_lines: List[str], item_indent: int
) -> Optional[str]:
    """Extract the trailing `# <version>` comment attached to a step's `uses` entry."""
    first_clean = _strip_yaml_comment(item_lines[0])
    first_after_dash = first_clean[item_indent + 1 :].strip()

    # Flow-mapping step: `- { uses: ..., with: ... } # vX.Y.Z`
    if first_after_dash.startswith("{"):
        for ln in item_lines:
            stripped = _strip_yaml_comment(ln)
            comment = ln[len(stripped) :].strip()
            if comment:
                m = _TRAILING_VERSION_COMMENT_RE.match(comment)
                if m:
                    return m.group(1)
        return None

    # Block-mapping step: inspect only the step-level `uses:` key (never `run:` blocks).
    norm_entries: List[Tuple[int, str, str]] = []
    if first_after_dash:
        raw_comment = item_lines[0][len(first_clean) :].strip()
        norm_entries.append((item_indent + 2, first_after_dash, raw_comment))
    for ln in item_lines[1:]:
        cleaned = _strip_yaml_comment(ln)
        stripped = cleaned.lstrip()
        indent = len(cleaned) - len(stripped)
        raw_comment = ln[len(cleaned) :].strip()
        norm_entries.append((indent, stripped, raw_comment))

    step_key_indent: Optional[int] = None
    for ind, text, _ in norm_entries:
        if text:
            step_key_indent = ind
            break
    if step_key_indent is None:
        return None

    for idx, (ind, text, raw_comment) in enumerate(norm_entries):
        if not text or ind != step_key_indent:
            continue
        uses_m = re.match(r"""^['"]?uses['"]?:\s*(.*)$""", text)
        if not uses_m:
            continue
        if uses_m.group(1).strip():
            m = _TRAILING_VERSION_COMMENT_RE.match(raw_comment)
            return m.group(1) if m else None
        # Multiline scalar value: check comment on the indented scalar line(s).
        for n_ind, n_text, n_comment in norm_entries[idx + 1 :]:
            if n_text and n_ind <= step_key_indent:
                break
            if n_comment:
                m = _TRAILING_VERSION_COMMENT_RE.match(n_comment)
                if m:
                    return m.group(1)
        return None
    return None


def _collect_pin_version_comments(
    workflows: List[Tuple[str, str]],
) -> dict[str, dict[str, set[Optional[str]]]]:
    versions: dict[str, dict[str, set[Optional[str]]]] = {}
    for _, text in workflows:
        for _, item_indent, item_lines in _split_step_blocks(text.splitlines()):
            uses_val, _, _ = _parse_step_fields(item_lines, item_indent)
            if uses_val and "@" in uses_val:
                action_name, sha = uses_val.rsplit("@", 1)
                version = _extract_step_uses_version_comment(item_lines, item_indent)
                versions.setdefault(action_name.lower(), {}).setdefault(sha, set()).add(
                    version
                )
    return versions


class TestWorkflowSecurity(unittest.TestCase):
    @unittest.skipUnless(
        _WORKFLOWS_DIR.is_dir(),
        "Workflow directory .github/workflows is not present in this distribution",
    )
    def test_repository_workflows_enforce_sha_pins_credentials_and_safe_expressions(
        self,
    ) -> None:
        workflow_files = sorted(
            list(_WORKFLOWS_DIR.glob("*.yaml")) + list(_WORKFLOWS_DIR.glob("*.yml"))
        )
        self.assertGreater(len(workflow_files), 0)

        for wf_path in workflow_files:
            with self.subTest(workflow=wf_path.name):
                text = wf_path.read_text(encoding="utf-8")
                self.assertEqual(_validate_workflow(text, wf_path.name), [])
                self.assertEqual(
                    _validate_workflow_text_fallback(text, wf_path.name), []
                )

    @unittest.skipUnless(
        _WORKFLOWS_DIR.is_dir(),
        "Workflow directory .github/workflows is not present in this distribution",
    )
    def test_shared_actions_use_consistent_sha_across_all_workflows(self) -> None:
        workflow_files = sorted(
            list(_WORKFLOWS_DIR.glob("*.yaml")) + list(_WORKFLOWS_DIR.glob("*.yml"))
        )
        workflows = [
            (wf_path.name, wf_path.read_text(encoding="utf-8"))
            for wf_path in workflow_files
        ]
        collectors: List[Tuple[str, Any]] = [
            ("fallback", _collect_action_shas_fallback)
        ]
        if _HAS_PYYAML:
            collectors.append(("yaml", _collect_action_shas_yaml))

        for cname, collector in collectors:
            seen_shas = collector(workflows)
            self.assertGreater(len(seen_shas), 0)
            for action_name, sha_map in sorted(seen_shas.items()):
                with self.subTest(collector=cname, action=action_name):
                    self.assertEqual(
                        len(sha_map),
                        1,
                        f"[{cname}] Action {action_name!r} is pinned to inconsistent SHAs "
                        f"across workflows: {sha_map}",
                    )

        # Synthetic drift fixture with a quoted `"uses"` key must be caught by both paths.
        sha_new = "6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
        sha_old = "ece7cb06caefa5fff74198d8649806c4678c61a1"
        drift_workflows = [
            (
                "a.yaml",
                f"jobs:\n  j:\n    steps:\n      - uses: actions/setup-python@{sha_new}\n",
            ),
            (
                "b.yaml",
                f'jobs:\n  j:\n    steps:\n      - "uses": actions/setup-python@{sha_old}\n',
            ),
        ]
        # Job-level reusable workflow calls must be part of the same consistency check.
        reusable = "org/repo/.github/workflows/reusable.yml"
        drift_workflows += [
            ("c.yaml", f"jobs:\n  call:\n    uses: {reusable}@{sha_new}\n"),
            ("d.yaml", f"jobs:\n  call:\n    uses: {reusable}@{sha_old}\n"),
        ]
        for cname, collector in collectors:
            with self.subTest(drift_collector=cname):
                drift_map = collector(drift_workflows)
                self.assertEqual(
                    set(drift_map["actions/setup-python"].keys()), {sha_new, sha_old}
                )
                self.assertEqual(set(drift_map[reusable].keys()), {sha_new, sha_old})

        # Require one consistent non-empty `# vX.Y.Z` version comment per pinned SHA step.
        pin_versions = _collect_pin_version_comments(workflows)
        self.assertGreater(len(pin_versions), 0)
        for action_name, by_sha in sorted(pin_versions.items()):
            for sha, versions in sorted(by_sha.items()):
                with self.subTest(version_comment=action_name, sha=sha):
                    self.assertNotIn(
                        None,
                        versions,
                        f"{action_name}@{sha} has a step missing its '# vX.Y.Z' version comment",
                    )
                    self.assertEqual(
                        len(versions),
                        1,
                        f"{action_name}@{sha} has different version comments "
                        f"across workflows: {sorted(v for v in versions if v is not None)}",
                    )

        # Heredoc `uses:` example inside `run: |` must NOT cause a false version conflict.
        heredoc_wf = [
            (
                "a.yaml",
                f"jobs:\n  j:\n    steps:\n      - uses: actions/checkout@{sha_new} # v7.0.1\n",
            ),
            (
                "b.yaml",
                f"jobs:\n  j:\n    steps:\n"
                f"      - uses: actions/checkout@{sha_new} # v7.0.1\n"
                f"      - run: |\n"
                f"          cat <<'EOF'\n"
                f"          uses: actions/checkout@{sha_new} # v6.1.0\n"
                f"          EOF\n",
            ),
        ]
        self.assertEqual(
            _collect_pin_version_comments(heredoc_wf)["actions/checkout"][sha_new],
            {"v7.0.1"},
        )

        # Flow-mapping step drift and missing version comments MUST both be detected.
        flow_and_missing = [
            (
                "a.yaml",
                f"jobs:\n  j:\n    steps:\n      - uses: actions/checkout@{sha_new} # v7.0.1\n",
            ),
            (
                "b.yaml",
                f"jobs:\n  j:\n    steps:\n"
                f"      - {{uses: actions/checkout@{sha_new}, with: {{persist-credentials: false}}}} # v6.1.0\n",
            ),
            (
                "c.yaml",
                f"jobs:\n  j:\n    steps:\n      - uses: actions/checkout@{sha_new}\n",
            ),
        ]
        self.assertEqual(
            _collect_pin_version_comments(flow_and_missing)["actions/checkout"][
                sha_new
            ],
            {"v7.0.1", "v6.1.0", None},
        )

    def test_validator_handles_named_steps_comments_and_blocks_bypasses(self) -> None:
        sha = "d23441a48e516b6c34aea4fa41551a30e30af803"
        validators: List[Tuple[str, Any]] = [
            ("fallback", _validate_workflow_text_fallback)
        ]
        if _HAS_PYYAML:
            validators.append(("yaml", _validate_workflow_yaml))

        valid_cases = {
            "named_checkout_step": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - name: Check out repository\n"
                f"        uses: actions/checkout@{sha} # v6.1.0\n"
                f"        with:\n"
                f"          persist-credentials: false # keep token out\n"
                f"      - run: echo ok\n"
            ),
            "quoted_uses_and_with_first": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - with:\n"
                f'          persist-credentials: "false"\n'
                f'        uses: "actions/checkout@{sha}"\n'
            ),
            "comment_mentioning_pull_request_target": (
                f"name: Ex\n"
                f"# Use pull_request (not pull_request_target) so fork PRs get read-only tokens.\n"
                f"on:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo ok\n"
            ),
            "trusted_github_and_matrix_contexts": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ github.event_name }}}} ${{{{ github.event_path }}}} '
                f"${{{{ github.ref }}}} ${{{{ github.sha }}}} ${{{{ matrix.python-version }}}} "
                f'${{{{ github . ref }}}}"\n'
            ),
            "non_context_names_containing_env_or_github": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - id: env\n"
                f'        run: echo "name=x" >> "$GITHUB_OUTPUT"\n'
                f'      - run: echo "${{{{ steps.env.outputs.name }}}} ${{{{ matrix.env.name }}}} '
                f"${{{{ inputs.github-token }}}} ${{{{ github.repository_owner == 'github' }}}} "
                f'${{{{ vars.DEPLOY_ENV }}}} ${{{{ steps.setup-env.outputs.path }}}}"\n'
            ),
            "mktemp_runner_temp_script": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          # old: cat <<'EOF' > /tmp/run.py\n"
                f"          # old: python -m venv /tmp/pkg-smoke-venv\n"
                f'          echo "copying artifact -> /tmp/out"\n'
                f'          echo "python -m venv /tmp/not_executed"\n'
                f'          echo "diagnostic line 1\n'
                f'          > /tmp/not_a_redirect"\n'
                f"          python - <<'PY'\n"
                f'          assert "z" > "/tmp/a"\n'
                f"          PY\n"
                f'          VENV_DIR=$(mktemp -d "${{RUNNER_TEMP:-/tmp}}/smoke.XXXXXX")\n'
                f'          python -m venv "$VENV_DIR"\n'
                f'          SCRIPT=$(mktemp --suffix=.py "${{RUNNER_TEMP:-/tmp}}/audit.XXXXXX")\n'
                f"          cat <<'EOF' > \"$SCRIPT\"\n"
                f"          print(1)\n"
                f"          EOF\n"
            ),
            "flow_mapping_with_expression_before_persist_credentials": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f'      - {{ uses: actions/checkout@{sha}, with: {{ ref: "${{{{ github.sha }}}}", persist-credentials: false }} }}\n'
            ),
            "flow_mapping_plain_scalar_apostrophe_and_venv_prompt": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - {{ name: Runner's checkout, uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}\n"
                f"      - run: |\n"
                f"          # comment ending in backslash \\\n"
                f'          echo "then python -m venv /tmp/not_executed"\n'
                f'          VENV_DIR=$(mktemp -d "${{RUNNER_TEMP:-/tmp}}/smoke.XXXXXX")\n'
                f'          python -m venv --prompt /tmp/demo "$VENV_DIR"\n'
                f'          python -m venv --prompt=/tmp/demo "$VENV_DIR"\n'
                f'          python -m venv --prompt "a;b" "$VENV_DIR"\n'
            ),
            "block_step_inline_with_persist_credentials_false": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with: {{ fetch-depth: 0, persist-credentials: false }}\n"
            ),
            "release_published_oidc_id_token_write_mapping_env": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  build:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      name: pypi\n      url: https://pypi.org/p/flow-matching\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: pypa/gh-action-pypi-publish@{sha}\n"
            ),
            "release_published_oidc_id_token_write_scalar_env": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  build:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: pypa/gh-action-pypi-publish@{sha}\n"
            ),
            "release_published_oidc_flow_mapping_job": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  build:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  publish: {{ runs-on: ubuntu-24.04, "
                f"if: \"github.event_name == 'release' && github.event.action == 'published'\", "
                f"environment: pypi, permissions: {{ id-token: write }}, "
                f"steps: [{{ uses: pypa/gh-action-pypi-publish@{sha} }}] }}\n"
            ),
        }

        release_oidc_job = (
            f"name: Ex\non:\n  release:\n    types: [published]\n"
            f"permissions:\n  contents: read\n"
            f"jobs:\n"
            f"  publish:\n    runs-on: ubuntu-24.04\n"
            f"    if: {{guard}}\n"
            f"    environment: pypi\n"
            f"    permissions:\n      id-token: write\n"
            f"    steps:\n"
            f"      - uses: actions/checkout@{sha}\n"
            f"        with:\n          persist-credentials: false\n"
        )
        invalid_cases = {
            "oidc_release_event_only_guard_rejected": release_oidc_job.format(
                guard="github.event_name == 'release'"
            ),
            "oidc_release_action_only_guard_rejected": release_oidc_job.format(
                guard="github.event.action == 'published'"
            ),
            "oidc_release_guard_mixed_template_rejected": release_oidc_job.format(
                guard="${{ github.event_name == 'release' }} && "
                "github.event.action == 'published'"
            ),
            "oidc_release_guard_other_action_rejected": release_oidc_job.format(
                guard="github.event_name == 'release' && github.event.action == 'created'"
            ),
            "oidc_non_release_event_guard_rejected": release_oidc_job.format(
                guard="github.event_name == 'push' && github.event.action == 'published'"
            ),
            "flow_oidc_job_dynamic_environment_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish: {{ runs-on: ubuntu-24.04, "
                f"if: \"github.event_name == 'release' && github.event.action == 'published'\", "
                f"environment: '${{{{ github.ref_name }}}}', permissions: {{ id-token: write }}, "
                f"steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "flow_job_permissions_alias_value_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"env:\n  W: &wr write\n"
                f"jobs:\n"
                f"  pwn: {{ runs-on: ubuntu-24.04, permissions: {{ contents: *wr }}, "
                f"steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "flow_job_permissions_merge_key_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"env:\n  M: &wmap {{ contents: write }}\n"
                f"jobs:\n"
                f"  pwn: {{ runs-on: ubuntu-24.04, permissions: {{ <<: *wmap }}, "
                f"steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "persist_credentials_under_env": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        env:\n"
                f"          persist-credentials: false\n"
            ),
            "persist_credentials_in_following_step": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - name: Checkout\n"
                f"        uses: actions/checkout@{sha}\n"
                f"      - name: Next\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "commented_persist_credentials": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          # persist-credentials: false\n"
                f"          fetch-depth: 1\n"
            ),
            "mixed_case_checkout_missing_persist": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: Actions/Checkout@{sha}\n"
            ),
            "flow_mapping_unpinned": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ uses: actions/upload-artifact@v6 }}\n"
            ),
            "multiline_unpinned_uses": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - uses:\n"
                f"          actions/setup-python@v6\n"
            ),
            "run_block_comment_with_tojson_and_format": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: | # comment\n"
                f'          echo "${{{{ toJSON(github.event.pull_request.title) }}}}"\n'
            ),
            "run_block_indent_indicator_compound": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |-2\n"
                f"          echo \"${{{{ github.event_name == 'pull_request' && "
                f'github.event.pull_request.head.label }}}}"\n'
            ),
            "plain_multiline_run_untrusted": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo ok &&\n"
                f"          echo \"${{{{ format('{{0}}', github.event.pull_request.body) }}}}\"\n"
            ),
            "untrusted_bracket_event_field": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo \"${{{{ github.event['pull_request']['title'] }}}}\"\n"
            ),
            "untrusted_bracket_github_event": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo \"${{{{ github['event']['pull_request']['title'] }}}}\"\n"
            ),
            "untrusted_bracket_head_ref": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo \"${{{{ github['head_ref'] }}}}\"\n"
            ),
            "untrusted_tojson_github_event": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ toJSON(github.event) }}}}"\n'
            ),
            "untrusted_bare_github_event": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ github.event }}}}"\n'
            ),
            "untrusted_github_base_ref": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ github.base_ref }}}}"\n'
            ),
            "untrusted_github_head_ref": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ github.head_ref }}}}"\n'
            ),
            "untrusted_tojson_env": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ toJSON(env) }}}}"\n'
            ),
            "untrusted_github_event_spaced_dot": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ github . event.pull_request.title }}}}"\n'
            ),
            "untrusted_github_event_mixed_case": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ GitHub.Event.pull_request.title }}}}"\n'
            ),
            "fixed_tmp_script_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          cat <<'EOF' > /tmp/run_audit.py\n"
                f"          print(1)\n"
                f"          EOF\n"
            ),
            "fixed_tmp_fd_redirect_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo hi 1>/tmp/out.py\n"
            ),
            "fixed_tmp_stderr_redirect_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: cmd 2>/tmp/err.log\n"
            ),
            "fixed_tmp_unspaced_redirect_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo hi>/tmp/out.py\n"
            ),
            "fixed_tmp_noclobber_redirect_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: echo hi >|/tmp/run.py\n"
            ),
            "fixed_tmp_yaml_double_quoted_run": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: "echo hi > /tmp/out.py"\n'
            ),
            "fixed_tmp_yaml_single_quoted_run": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: 'echo hi > /tmp/out.py'\n"
            ),
            "fixed_tmp_flow_mapping_quoted_run": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ run: "echo hi > /tmp/out.py" }}\n'
            ),
            "fixed_tmp_after_herestring": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          grep -q x <<< x\n"
                f"          echo hi > /tmp/out.py\n"
            ),
            "fixed_tmp_after_quoted_heredoc_text": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f'          echo "usage: cat <<EOF"\n'
                f"          echo hi > /tmp/out.py\n"
            ),
            "fixed_tmp_after_arithmetic_shift": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          echo $(( a << b ))\n"
                f"          echo hi > /tmp/out.py\n"
            ),
            "fixed_tmp_flow_mapping_comma_in_double_quotes": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ run: "echo a, b > /tmp/out.py" }}\n'
            ),
            "fixed_tmp_flow_mapping_comma_in_single_quotes": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ run: 'echo a, b > /tmp/out.py' }}\n"
            ),
            "fixed_tmp_venv_creation": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: python -m venv /tmp/pkg-smoke-venv\n"
            ),
            "fixed_tmp_quoted_venv_with_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: python3 -m venv --clear "/tmp/sdist-smoke-venv"\n'
            ),
            "fixed_tmp_uv_venv": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: /usr/local/bin/uv venv --seed /tmp/v\n"
            ),
            "fixed_tmp_virtualenv_dest_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: /usr/bin/virtualenv --dest=/tmp/v\n"
            ),
            "fixed_tmp_venv_prompt_and_flags": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: /usr/bin/python3 -W ignore -X dev -m venv --prompt myenv /tmp/v\n"
            ),
            "fixed_tmp_venv_with_env_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: env FOO=1 python -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_with_command_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: command python3 -m venv /tmp/v\n"
            ),
            "fixed_tmp_uv_venv_with_time_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: time uv venv /tmp/v\n"
            ),
            "fixed_tmp_venv_with_sudo_noninteractive_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: sudo -n python -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_with_nice_adjustment_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: nice -n 10 python -m venv /tmp/v\n"
            ),
            "multiline_flow_apostrophe_comment_fixed_tmp": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ name: Don't skip,  # see issue 12\n"
                f"          run: echo hi > /tmp/out.py }}\n"
            ),
            "multiline_flow_apostrophe_comment_unpinned_uses": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ name: Don't pin,  # keep\n"
                f"          uses: actions/setup-python@v6 }}\n"
            ),
            "multiline_flow_escaped_backslash_comment_fixed_tmp": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ name: "C:\\\\",  # windows root\n'
                f"          run: echo hi > /tmp/out.py }}\n"
            ),
            "fixed_tmp_venv_after_then_keyword": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: if [ ! -d /tmp/v ]; then python3 -m venv /tmp/v; fi\n"
            ),
            "fixed_tmp_venv_combined_im_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: python -Im venv /tmp/v\n"
            ),
            "fixed_tmp_venv_compact_mvenv_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: python -mvenv /tmp/v\n"
            ),
            "fixed_tmp_venv_line_continuation": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          python -m venv \\\n"
                f"            /tmp/v\n"
            ),
            "fixed_tmp_venv_quoted_interpreter": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: '\"$pythonLocation/bin/python\" -m venv /tmp/v'\n"
            ),
            "fixed_tmp_venv_stacked_timeout_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: sudo env -i PATH=/usr/bin timeout 300 python3 -m venv /tmp/v\n"
            ),
            "block_step_inline_with_shadowed_persist_credentials": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f'        with: {{ token: "a, persist-credentials: false, b" }}\n'
            ),
            "fixed_tmp_venv_boolean_isolated_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: python3 -I -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_path_env_unset_prefix": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: /usr/bin/env -u HOME python3 -m venv /tmp/v\n"
            ),
            "flow_mapping_quoted_uses_key_unpinned": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ "uses": actions/setup-python@v6 }}\n'
            ),
            "fixed_tmp_redirect_on_trailing_backslash_line": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          echo a\n"
                f"          echo hi > /tmp/out.py \\\n"
            ),
            "fixed_tmp_venv_on_trailing_backslash_line": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: python -m venv /tmp/v \\\n"
            ),
            "multiline_flow_escaped_single_quote_and_comment": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ name: 'it''s, # not a comment',  # real comment\n"
                f"          run: echo hi > /tmp/out.py }}\n"
            ),
            "multiline_flow_escaped_double_quote_and_comment": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ name: "say \\"hi\\" # not a comment",  # real comment\n'
                f"          run: echo hi > /tmp/out.py }}\n"
            ),
            "multiline_flow_unspaced_hash_and_comment": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - {{ name: a#b,  # c\n"
                f"          run: echo hi > /tmp/out.py }}\n"
            ),
            "fixed_tmp_venv_timeout_kill_after_flag": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: timeout -k 5 300 python -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_quoted_semicolon_in_prompt": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: python -m venv --prompt "a;b" /tmp/v\n'
            ),
            "fixed_tmp_venv_after_comment_trailing_backslash": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          echo ok # note \\\n"
                f"          python -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_after_escaped_trailing_backslash": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f"          echo a \\\\\n"
                f"          python -m venv /tmp/v\n"
            ),
            "fixed_tmp_venv_after_escaped_backslash_quote": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - run: |\n"
                f'          echo "\\\\" && (python -m venv /tmp/v)\n'
            ),
            "flow_mapping_key_shadowed_run": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ name: "run: safe", run: "echo hi > /tmp/out.py" }}\n'
            ),
            "flow_mapping_key_shadowed_uses": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - {{ name: "uses: actions/setup-python@{sha}, ok", uses: actions/setup-python@v6 }}\n'
            ),
            "flow_mapping_key_shadowed_with_persist": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f'      - {{ name: "with: {{ persist-credentials: false }}", uses: actions/checkout@{sha} }}\n'
            ),
            "untrusted_whole_github_tojson": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ toJSON(github) }}}}"\n'
            ),
            "untrusted_whole_github_fromjson": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ fromJSON(toJSON(github)).event.pull_request.title }}}}"\n'
            ),
            "untrusted_env_indirection_in_run": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n"
                f"    env:\n      TITLE: ${{{{ github.event.pull_request.title }}}}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - run: echo "${{{{ env.TITLE }}}}"\n'
            ),
            "quoted_uses_key_unpinned": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f'      - "uses": actions/setup-python@v6\n'
            ),
            "pull_request_target_trigger": (
                f"name: Ex\non:\n  pull_request_target:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "extra_top_level_write_permission": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n"
                f"  contents: read\n  id-token: write\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_write_all_without_guard": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions: write-all\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_contents_write_flow_without_guard": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions: {{ contents: write }}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_write_guard_bypassed_by_or": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    if: always() || (github.event_name == 'push' && github.ref == 'refs/heads/main')\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_write_guard_bypassed_by_not": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    if: \"!(github.event_name == 'push' && github.ref == 'refs/heads/main')\"\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "unpinned_reusable_workflow_job_uses": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  call:\n"
                f"    uses: org/repo/.github/workflows/reusable.yml@main\n"
                f"  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "duplicate_top_level_permissions_write_all": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"permissions: write-all\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "quoted_steps_unpinned_action": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f'jobs:\n  b:\n    runs-on: ubuntu-24.04\n    "steps":\n'
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
                f"      - uses: actions/setup-python@v6\n"
            ),
            "flow_steps_unpinned_action": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n"
                f"    steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}, {{ uses: actions/setup-python@v6 }}]\n"
            ),
            "workflow_run_trigger": (
                f"name: Ex\non:\n  workflow_run:\n    workflows: [CI]\n    types: [completed]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_write_guard_bypassed_by_mixed_template": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    if: ${{{{ false }}}} && github.event_name == 'push' && github.ref == 'refs/heads/main'\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_write_guard_bypassed_by_nested_parens": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    if: false == (false && github.event_name == 'push' && github.ref == 'refs/heads/main' && false)\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "job_level_multiline_flow_permissions_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions: {{\n      contents: write\n    }}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n"
                f"          persist-credentials: false\n"
            ),
            "flow_job_write_all": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  pwn: {{ runs-on: ubuntu-24.04, permissions: write-all, steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "flow_steps_apostrophe_unpinned": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n  b:\n    runs-on: ubuntu-24.04\n"
                f"    steps: [{{ name: Runner's checkout, uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}, {{ uses: actions/setup-python@v6 }}]\n"
            ),
            "alias_job_permissions_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n"
                f"  a:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n"
                f"    permissions: &w {{ contents: write }}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  b:\n    runs-on: ubuntu-24.04\n"
                f"    permissions: *w\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "merge_key_job_permissions_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n"
                f"  a: &base\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  b:\n"
                f"    <<: *base\n"
                f"    if: always()\n"
            ),
            "flow_job_merge_key_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n"
                f"  a: &base\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  b: {{ <<: *base, if: always() }}\n"
            ),
            "flow_job_permissions_alias_write": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n"
                f"  a:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'push' && github.ref == 'refs/heads/main'\n"
                f"    permissions: &w {{ contents: write }}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
                f"  b: {{ runs-on: ubuntu-24.04, permissions: *w, steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "oidc_id_token_write_missing_environment": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_id_token_write_missing_release_guard": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_id_token_write_bypassed_by_or_guard": (
                f"name: Ex\non:\n  pull_request:\npermissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published' || true\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_id_token_write_with_contents_write_on_release": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "contents_write_on_release_published_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: pypi\n"
                f"    permissions:\n      contents: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_id_token_write_with_contents_read_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n      contents: read\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_dynamic_expression_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: ${{{{ '' }}}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_mapping_dynamic_expression_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      name: ${{{{ github.event.release.target_commitish }}}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_empty_mapping_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: {{}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_url_without_name_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      url: https://pypi.org/p/flow-matching\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_flow_name_alias_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"env:\n  E: &e ''\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: {{ name: *e }}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_anchor_empty_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: &e {{}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_null_literal_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: null\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_spoofed_name_in_url_block_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      url: |\n        https://pypi.org/p/flow-matching\n        name: pypi\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_multiline_if_or_true_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"      || true\n"
                f"    environment: pypi\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "perm_block_merge_key_oidc_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"env:\n  W: &w {{ id-token: write }}\n"
                f"jobs:\n"
                f"  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions:\n      <<: *w\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "perm_flow_merge_key_oidc_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"env:\n  W: &w {{ id-token: write }}\n"
                f"jobs:\n"
                f"  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions: {{ <<: *w }}\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "perm_block_alias_value_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"env:\n  W: &wr write\n"
                f"jobs:\n"
                f"  pwn:\n    runs-on: ubuntu-24.04\n"
                f"    permissions:\n      id-token: *wr\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "anchored_flow_job_write_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  pwn: &x {{ runs-on: ubuntu-24.04, permissions: {{ id-token: write }}, steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "tagged_flow_job_write_rejected": (
                f"name: Ex\non:\n  pull_request:\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  pwn: &x !!map {{ runs-on: ubuntu-24.04, permissions: {{ id-token: write }}, steps: [{{ uses: actions/checkout@{sha}, with: {{ persist-credentials: false }} }}] }}\n"
            ),
            "oidc_env_duplicate_name_empty_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      name: pypi\n      name: ''\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_duplicate_name_null_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      name: pypi\n      name:\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_multiline_expr_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment: pypi\n      ${{{{ github.event.release.target_commitish }}}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
            "oidc_env_block_name_multiline_expr_rejected": (
                f"name: Ex\non:\n  release:\n    types: [published]\n"
                f"permissions:\n  contents: read\n"
                f"jobs:\n"
                f"  publish:\n    runs-on: ubuntu-24.04\n"
                f"    if: github.event_name == 'release' && github.event.action == 'published'\n"
                f"    environment:\n      name: pypi\n        ${{{{ github.event.release.target_commitish }}}}\n"
                f"    permissions:\n      id-token: write\n"
                f"    steps:\n"
                f"      - uses: actions/checkout@{sha}\n"
                f"        with:\n          persist-credentials: false\n"
            ),
        }

        cases_needing_unpinned_error = frozenset(
            {
                "quoted_steps_unpinned_action",
                "flow_steps_unpinned_action",
                "flow_steps_apostrophe_unpinned",
            }
        )
        # These cases must fail on the permission rule itself, not because no
        # step was found or for an unrelated reason.
        cases_needing_write_guard_error = frozenset(
            {
                "anchored_flow_job_write_rejected",
                "tagged_flow_job_write_rejected",
                "flow_job_merge_key_write",
                "flow_job_permissions_alias_write",
                "flow_job_permissions_alias_value_write",
                "flow_job_permissions_merge_key_write",
                "perm_block_merge_key_oidc_rejected",
                "perm_flow_merge_key_oidc_rejected",
                "perm_block_alias_value_rejected",
                "oidc_release_event_only_guard_rejected",
                "oidc_release_action_only_guard_rejected",
                "oidc_release_guard_mixed_template_rejected",
                "oidc_release_guard_other_action_rejected",
                "oidc_non_release_event_guard_rejected",
                "oidc_multiline_if_or_true_rejected",
            }
        )
        cases_needing_environment_error = frozenset(
            {name for name in invalid_cases if name.startswith("oidc_env_")}
            | {
                "oidc_id_token_write_missing_environment",
                "flow_oidc_job_dynamic_environment_rejected",
            }
        )

        for vname, validator in validators:
            for case_name, content in valid_cases.items():
                with self.subTest(validator=vname, valid_case=case_name):
                    self.assertEqual(validator(content, f"{case_name}.yaml"), [])
            for case_name, content in invalid_cases.items():
                with self.subTest(validator=vname, invalid_case=case_name):
                    errs = validator(content, f"{case_name}.yaml")
                    self.assertGreater(
                        len(errs),
                        0,
                        f"{vname} failed to reject {case_name}",
                    )
                    # These cases must fail for the parsed step, not because no step
                    # was found at all ("expected at least one ..." errors).
                    if case_name in cases_needing_unpinned_error:
                        self.assertTrue(
                            any("uses unpinned action" in e for e in errs),
                            f"{vname} rejected {case_name} for another reason: {errs}",
                        )
                    if case_name in cases_needing_write_guard_error:
                        self.assertTrue(
                            any("without a main-branch push guard" in e for e in errs),
                            f"{vname} rejected {case_name} for another reason: {errs}",
                        )
                    if case_name in cases_needing_environment_error:
                        self.assertTrue(
                            any(
                                "without declaring a protected environment" in e
                                for e in errs
                            ),
                            f"{vname} rejected {case_name} for another reason: {errs}",
                        )

        # Direct fallback check: a job whose body is a YAML alias (`b: *base`) fails closed.
        alias_meta = _extract_job_metadata_fallback(
            [
                "jobs:",
                "  a: &base",
                "    runs-on: ubuntu-24.04",
                "  b: *base",
            ]
        )
        alias_by_name = {row[0]: row for row in alias_meta}
        self.assertTrue(alias_by_name["b"][2])
        self.assertFalse(alias_by_name["b"][3])

    @unittest.skipUnless(
        (_WORKFLOWS_DIR / "publish-pypi.yaml").is_file(),
        "publish-pypi.yaml is not present in this distribution",
    )
    def test_publish_workflow_keeps_oidc_out_of_the_build_job(self) -> None:
        text = (_WORKFLOWS_DIR / "publish-pypi.yaml").read_text(encoding="utf-8")
        lines = text.splitlines()
        job_lines: dict[str, List[str]] = {}
        current: Optional[str] = None
        for line in lines[lines.index("jobs:") + 1 :]:
            match = re.fullmatch(r"  ([A-Za-z0-9_-]+):", line)
            if match:
                current = match.group(1)
                job_lines[current] = []
            elif current is not None:
                job_lines[current].append(line)
        self.assertEqual(set(job_lines), {"build-and-verify", "publish-pypi"})
        build = job_lines["build-and-verify"]
        publish = job_lines["publish-pypi"]

        # The job that checks out, builds and installs code gets no OIDC token
        # and no deployment environment, checks main ancestry, pins build tools,
        # and rejects draft/prerelease releases.
        build_keys = [ln.split(":", 1)[0].strip() for ln in build if ln[4:5].isalpha()]
        self.assertNotIn("permissions", build_keys)
        self.assertNotIn("environment", build_keys)
        self.assertFalse(any("id-token" in ln for ln in build))
        for expected_build in (
            "    if: github.event.release.draft == false && github.event.release.prerelease == false",
            "          fetch-depth: 0",
            '        run: git merge-base --is-ancestor "$GITHUB_SHA" origin/main',
            "          PIP_CONSTRAINT: .github/release-constraints.txt",
            "          path: dist/",
            "          retention-days: 7",
        ):
            self.assertIn(expected_build, build)

        # Verify release-constraints.txt exists and pins exact toolchain versions.
        rel_constraints = _REPO_ROOT / ".github" / "release-constraints.txt"
        self.assertTrue(rel_constraints.is_file())
        pin_lines = [
            ln.strip()
            for ln in rel_constraints.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        pinned_pkgs = {
            ln.split("==", 1)[0].strip().lower(): ln.split("==", 1)[1].strip()
            for ln in pin_lines
            if "==" in ln
        }
        self.assertEqual(len(pinned_pkgs), len(pin_lines))
        for pkg in ("pip", "build", "twine", "setuptools"):
            self.assertIn(pkg, pinned_pkgs)
            self.assertRegex(pinned_pkgs[pkg], r"^\d+(?:\.\d+)+$")

        # The publish job only downloads the verified dists and uploads them.
        for expected in (
            "    needs: [build-and-verify]",
            "    if: github.event_name == 'release' && github.event.action == 'published' "
            "&& github.event.release.draft == false && github.event.release.prerelease == false",
            "    environment:",
            "      name: pypi",
            "    permissions:",
            "      id-token: write",
            "          attestations: true",
        ):
            self.assertIn(expected, publish)
        publish_steps = [
            _parse_step_fields(item_lines, item_indent)
            for _, item_indent, item_lines in _split_step_blocks(publish)
        ]
        self.assertEqual(
            [uses.rsplit("@", 1)[0] if uses else None for uses, _, _ in publish_steps],
            ["actions/download-artifact", "pypa/gh-action-pypi-publish"],
        )
        self.assertEqual([run for _, _, runs in publish_steps for run in runs], [])

        # Tag names are release-controlled: they reach scripts only through env.
        for _, item_indent, item_lines in _split_step_blocks(lines):
            for run_text in _parse_step_fields(item_lines, item_indent)[2]:
                self.assertNotIn("${{", run_text)
        self.assertIn("  cancel-in-progress: false", lines)


if __name__ == "__main__":
    unittest.main()
