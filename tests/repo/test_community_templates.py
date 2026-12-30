# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import ipaddress
import pathlib
import re
import unittest
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_GITHUB_DIR = _REPO_ROOT / ".github"
_ISSUE_TEMPLATE_DIR = _GITHUB_DIR / "ISSUE_TEMPLATE"
_PR_TEMPLATE_PATH = _GITHUB_DIR / "PULL_REQUEST_TEMPLATE.md"


def _has_pyyaml() -> bool:
    try:
        return importlib.util.find_spec("yaml") is not None
    except ValueError:
        return False


_HAS_PYYAML = _has_pyyaml()

_ALLOWED_FORM_TOP_KEYS = frozenset(
    {"name", "description", "title", "labels", "assignees", "projects", "type", "body"}
)
_ALLOWED_BODY_TYPES = frozenset(
    {"markdown", "input", "textarea", "dropdown", "checkboxes"}
)
_ALLOWED_BODY_KEYS_BY_TYPE: Dict[str, Set[str]] = {
    "markdown": {"type", "attributes"},
    "input": {"type", "id", "attributes", "validations"},
    "textarea": {"type", "id", "attributes", "validations"},
    "dropdown": {"type", "id", "attributes", "validations"},
    "checkboxes": {"type", "id", "attributes"},
}
_ALLOWED_ATTR_KEYS_BY_TYPE: Dict[str, Set[str]] = {
    "markdown": {"value"},
    "input": {"label", "description", "placeholder", "value"},
    "textarea": {"label", "description", "placeholder", "value", "render"},
    "dropdown": {"label", "description", "multiple", "options", "default"},
    "checkboxes": {"label", "description", "options"},
}
_ALLOWED_VALIDATION_KEYS = frozenset({"required"})
_ALLOWED_CHECKBOX_OPTION_KEYS = frozenset({"label", "required"})
_ALLOWED_CONFIG_TOP_KEYS = frozenset({"blank_issues_enabled", "contact_links"})
_ALLOWED_CONTACT_LINK_KEYS = frozenset({"name", "url", "about"})

_FIELD_ID_RE = re.compile(r"^[A-Za-z0-9_-]+\Z")
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_DISALLOWED_HOST_SUFFIXES = (
    ".local",
    ".localhost",
    ".corp",
    ".internal",
    ".lan",
    ".home.arpa",
)
_DISALLOWED_HOST_LABELS = frozenset({"localhost", "internal", "intranet"})


def _strip_inline_comment(raw: str) -> str:
    """Strip an unquoted `# ...` YAML comment while preserving quoted `#`."""
    in_quote: Optional[str] = None
    i = 0
    while i < len(raw):
        ch = raw[i]
        if in_quote == '"':
            if ch == "\\" and i + 1 < len(raw):
                i += 2
                continue
            if ch == '"':
                in_quote = None
        elif in_quote == "'":
            if ch == "'" and i + 1 < len(raw) and raw[i + 1] == "'":
                i += 2
                continue
            if ch == "'":
                in_quote = None
        else:
            if ch in ('"', "'"):
                in_quote = ch
            elif ch == "#" and (i == 0 or raw[i - 1].isspace()):
                return raw[:i].rstrip()
        i += 1
    return raw.rstrip()


def _split_inline_list(inner: str) -> List[str]:
    """Split a YAML flow sequence body on unquoted commas."""
    parts: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    i = 0
    while i < len(inner):
        ch = inner[i]
        if in_quote == '"':
            buf.append(ch)
            if ch == "\\" and i + 1 < len(inner):
                buf.append(inner[i + 1])
                i += 2
                continue
            if ch == '"':
                in_quote = None
        elif in_quote == "'":
            buf.append(ch)
            if ch == "'" and i + 1 < len(inner) and inner[i + 1] == "'":
                buf.append("'")
                i += 2
                continue
            if ch == "'":
                in_quote = None
        else:
            if ch in ('"', "'"):
                in_quote = ch
                buf.append(ch)
            elif ch == ",":
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        i += 1
    if in_quote is not None:
        raise ValueError(f"Unterminated quote in inline YAML list: {inner!r}")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _unescape_double_quoted(body: str) -> str:
    """Decode standard escape sequences in a double-quoted YAML scalar."""
    escape_map = {
        '"': '"',
        "\\": "\\",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "/": "/",
    }
    out: List[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar or simple flow collection without PyYAML."""
    val = _strip_inline_comment(raw).strip()
    if val == "":
        return ""
    if val == "{}":
        return {}
    if val == "[]":
        return []
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return _unescape_double_quoted(val[1:-1])
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")
    if val[0] in ('"', "'"):
        raise ValueError(f"Unterminated quoted YAML scalar: {val!r}")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_list(inner)]
    if ": " in val or val.endswith(":"):
        raise ValueError(f"Unquoted colon in plain YAML scalar: {val!r}")
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"-?[0-9]+", val):
        return int(val)
    return val


def _fallback_parse_yaml(text: str) -> Any:
    """Parse the restricted block-YAML subset used by GitHub Issue Forms."""
    raw_lines = text.splitlines()

    def _next_meaningful(idx: int) -> int:
        while idx < len(raw_lines):
            stripped = raw_lines[idx].strip()
            if stripped and not stripped.startswith("#"):
                return idx
            idx += 1
        return len(raw_lines)

    def _parse_block_scalar(
        start_idx: int, parent_indent: int, *, style: str, chomp: str
    ) -> Tuple[str, int]:
        lines: List[str] = []
        block_indent: Optional[int] = None
        idx = start_idx
        while idx < len(raw_lines):
            line = raw_lines[idx]
            if not line.strip():
                lines.append("")
                idx += 1
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = indent
            lines.append(line[min(indent, block_indent) :])
            idx += 1
        while lines and lines[-1] == "":
            lines.pop()
        if not lines:
            return "", idx
        if style == ">":
            folded_parts: List[str] = []
            i = 0
            while i < len(lines):
                if lines[i] == "":
                    blanks = 0
                    while i < len(lines) and lines[i] == "":
                        blanks += 1
                        i += 1
                    folded_parts.append("\n" * blanks)
                else:
                    if folded_parts and not folded_parts[-1].endswith("\n"):
                        folded_parts.append(" ")
                    folded_parts.append(lines[i])
                    i += 1
            body = "".join(folded_parts)
        else:
            body = "\n".join(lines)
        if chomp != "-":
            body += "\n"
        return body, idx

    def _parse_node(idx: int) -> Tuple[Any, int]:
        idx = _next_meaningful(idx)
        if idx >= len(raw_lines):
            return {}, idx
        line = raw_lines[idx]
        indent = len(line) - len(line.lstrip(" "))
        if line[indent:].startswith("- "):
            return _parse_list(idx, indent)
        return _parse_mapping(idx, indent)

    def _parse_key_val(idx: int, key_indent: int, val_raw: str) -> Tuple[Any, int]:
        val_clean = _strip_inline_comment(val_raw).strip()
        if val_clean in ("|", ">", "|-", ">-"):
            return _parse_block_scalar(
                idx + 1,
                key_indent,
                style=val_clean[0],
                chomp="-" if val_clean.endswith("-") else "",
            )
        if val_clean:
            return _parse_scalar(val_clean), idx + 1
        nxt = _next_meaningful(idx + 1)
        if nxt < len(raw_lines):
            nxt_line = raw_lines[nxt]
            nxt_indent = len(nxt_line) - len(nxt_line.lstrip(" "))
            if nxt_indent > key_indent or (
                nxt_indent == key_indent and nxt_line[nxt_indent:].startswith("- ")
            ):
                return _parse_node(nxt)
        return None, idx + 1

    def _parse_list(idx: int, list_indent: int) -> Tuple[List[Any], int]:
        items: List[Any] = []
        while True:
            idx = _next_meaningful(idx)
            if idx >= len(raw_lines):
                break
            line = raw_lines[idx]
            indent = len(line) - len(line.lstrip(" "))
            if indent < list_indent or not line[indent:].startswith("- "):
                break
            if indent > list_indent:
                raise ValueError(f"Unexpected list indentation on line {idx + 1}.")
            rest = line[indent + 2 :]
            colon_match = re.match(r"^([A-Za-z0-9_-]+):(?:\s+(.*)|\s*)$", rest)
            if colon_match:
                item_indent = indent + 2
                mapping: Dict[str, Any] = {}
                key = colon_match.group(1)
                val_raw = colon_match.group(2) or ""
                mapping[key], idx = _parse_key_val(idx, item_indent, val_raw)
                more, idx = _parse_mapping(idx, item_indent, allow_empty=True)
                mapping.update(more)
                items.append(mapping)
            else:
                items.append(_parse_scalar(rest))
                idx += 1
        return items, idx

    def _parse_mapping(
        idx: int, map_indent: int, *, allow_empty: bool = False
    ) -> Tuple[Dict[str, Any], int]:
        result: Dict[str, Any] = {}
        while True:
            idx = _next_meaningful(idx)
            if idx >= len(raw_lines):
                break
            line = raw_lines[idx]
            indent = len(line) - len(line.lstrip(" "))
            if indent < map_indent:
                break
            if indent > map_indent:
                if allow_empty:
                    break
                raise ValueError(f"Unexpected mapping indentation on line {idx + 1}.")
            stripped = line[indent:]
            if stripped.startswith("- "):
                break
            colon_match = re.match(r"^([A-Za-z0-9_-]+):(?:\s+(.*)|\s*)$", stripped)
            if not colon_match:
                raise ValueError(
                    f"Invalid YAML mapping entry on line {idx + 1}: {line!r}"
                )
            key = colon_match.group(1)
            val_raw = colon_match.group(2) or ""
            result[key], idx = _parse_key_val(idx, map_indent, val_raw)
        return result, idx

    parsed, end_idx = _parse_node(0)
    if _next_meaningful(end_idx) < len(raw_lines):
        raise ValueError(f"Trailing unparsed YAML near line {end_idx + 1}.")
    return parsed


def _load_yaml(text: str, *, use_pyyaml: bool) -> Any:
    if use_pyyaml:
        yaml_mod = importlib.import_module("yaml")
        return yaml_mod.safe_load(text)
    return _fallback_parse_yaml(text)


def _extract_urls(text: str) -> List[str]:
    """Extract URLs from Markdown/YAML text, stripping trailing punctuation."""
    urls: List[str] = []
    for raw in _URL_RE.findall(text):
        cleaned = raw.rstrip(".,;:)`]")
        if cleaned:
            urls.append(cleaned)
    return urls


def _check_public_url(url: str, label: str) -> List[str]:
    """Verify a URL uses public https:// without credentials or private hosts."""
    if any(ch.isspace() for ch in url):
        return [f"{label}: URL must not contain whitespace: {url!r}"]
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        return [f"{label}: URL must use public https:// scheme, got {url!r}"]
    if parsed.username is not None or parsed.password is not None:
        return [f"{label}: URL must not embed credentials: {url!r}"]
    try:
        _ = parsed.port
    except ValueError:
        return [f"{label}: URL has an invalid port: {url!r}"]

    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return [f"{label}: URL must have a valid public hostname, got {url!r}"]

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        return [f"{label}: URL must use a public hostname, not IP literal {url!r}"]

    labels = host.split(".")
    if host.endswith(_DISALLOWED_HOST_SUFFIXES) or any(
        part in _DISALLOWED_HOST_LABELS for part in labels
    ):
        return [f"{label}: URL host appears non-public: {url!r}"]
    return []


def _check_no_internal_urls(text: str, label: str) -> List[str]:
    errors: List[str] = []
    for url in _extract_urls(text):
        errors.extend(_check_public_url(url, label))
    return errors


def _validate_string_or_list_field(
    data: Dict[str, Any], key: str, filename: str
) -> List[str]:
    if key not in data:
        return []
    val = data[key]
    if isinstance(val, str):
        return [] if val.strip() else [f"{filename}: '{key}' string must be non-empty"]
    if isinstance(val, list) and all(isinstance(x, str) and x.strip() for x in val):
        return []
    return [f"{filename}: '{key}' must be a non-empty string or list of strings"]


def _validate_issue_form(data: Any, filename: str) -> List[str]:
    """Validate one parsed GitHub Issue Form YAML mapping."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return [f"{filename}: root must be a YAML mapping"]

    unknown_top = set(data.keys()) - _ALLOWED_FORM_TOP_KEYS
    if unknown_top:
        errors.append(f"{filename}: unknown top-level keys {sorted(unknown_top)}")

    for key in ("name", "description"):
        val = data.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{filename}: '{key}' must be a non-empty string")

    for opt_str in ("title", "type"):
        if opt_str in data and (
            not isinstance(data[opt_str], str) or not data[opt_str].strip()
        ):
            errors.append(f"{filename}: '{opt_str}' must be a non-empty string")

    for list_or_str in ("labels", "assignees", "projects"):
        errors.extend(_validate_string_or_list_field(data, list_or_str, filename))

    body = data.get("body")
    if not isinstance(body, list) or not body:
        errors.append(f"{filename}: 'body' must be a non-empty list")
        return errors

    seen_ids: Set[str] = set()
    non_markdown_count = 0
    for idx, item in enumerate(body):
        prefix = f"{filename}: body[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix}: item must be a mapping")
            continue
        item_type = item.get("type")
        if item_type not in _ALLOWED_BODY_TYPES:
            errors.append(f"{prefix}: invalid type {item_type!r}")
            continue

        unknown_item_keys = set(item.keys()) - _ALLOWED_BODY_KEYS_BY_TYPE[item_type]
        if unknown_item_keys:
            errors.append(
                f"{prefix}: unexpected keys for '{item_type}': {sorted(unknown_item_keys)}"
            )

        attrs = item.get("attributes")
        if not isinstance(attrs, dict):
            errors.append(f"{prefix}: 'attributes' must be a mapping")
            continue
        unknown_attr_keys = set(attrs.keys()) - _ALLOWED_ATTR_KEYS_BY_TYPE[item_type]
        if unknown_attr_keys:
            errors.append(
                f"{prefix}: unexpected attribute keys for '{item_type}': "
                f"{sorted(unknown_attr_keys)}"
            )

        if item_type == "markdown":
            val = attrs.get("value")
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: markdown requires non-empty attributes.value")
            continue

        non_markdown_count += 1
        label = attrs.get("label")
        if not isinstance(label, str) or not label.strip():
            errors.append(
                f"{prefix}: '{item_type}' requires non-empty attributes.label"
            )

        if "id" in item:
            field_id = item["id"]
            if not isinstance(field_id, str) or not _FIELD_ID_RE.match(field_id):
                errors.append(f"{prefix}: invalid field id {field_id!r}")
            elif field_id in seen_ids:
                errors.append(f"{prefix}: duplicate field id {field_id!r}")
            else:
                seen_ids.add(field_id)

        if "validations" in item:
            validations = item["validations"]
            if not isinstance(validations, dict):
                errors.append(f"{prefix}: 'validations' must be a mapping")
            else:
                unknown_val_keys = set(validations.keys()) - _ALLOWED_VALIDATION_KEYS
                if unknown_val_keys:
                    errors.append(
                        f"{prefix}: unexpected validation keys {sorted(unknown_val_keys)}"
                    )
                if "required" in validations and not isinstance(
                    validations["required"], bool
                ):
                    errors.append(f"{prefix}: validations.required must be a boolean")

        if item_type == "dropdown":
            options = attrs.get("options")
            if (
                not isinstance(options, list)
                or not options
                or not all(isinstance(opt, str) and opt.strip() for opt in options)
            ):
                errors.append(
                    f"{prefix}: dropdown requires non-empty list of string options"
                )
            else:
                if len(set(options)) != len(options):
                    errors.append(f"{prefix}: dropdown options must not duplicate")
                if any(opt.strip() == "None" for opt in options):
                    errors.append(f"{prefix}: dropdown option 'None' is reserved")
                if "default" in attrs:
                    default = attrs["default"]
                    if (
                        isinstance(default, bool)
                        or not isinstance(default, int)
                        or not (0 <= default < len(options))
                    ):
                        errors.append(
                            f"{prefix}: dropdown default index out of range: {default!r}"
                        )
            if "multiple" in attrs and not isinstance(attrs["multiple"], bool):
                errors.append(f"{prefix}: dropdown attributes.multiple must be bool")
        elif item_type == "checkboxes":
            options = attrs.get("options")
            if not isinstance(options, list) or not options:
                errors.append(f"{prefix}: checkboxes requires non-empty options list")
            else:
                for opt_idx, opt in enumerate(options):
                    if not isinstance(opt, dict):
                        errors.append(
                            f"{prefix}: checkboxes options[{opt_idx}] must be a mapping"
                        )
                        continue
                    unknown_opt = set(opt.keys()) - _ALLOWED_CHECKBOX_OPTION_KEYS
                    if unknown_opt:
                        errors.append(
                            f"{prefix}: checkboxes options[{opt_idx}] unexpected keys "
                            f"{sorted(unknown_opt)}"
                        )
                    if (
                        not isinstance(opt.get("label"), str)
                        or not opt["label"].strip()
                    ):
                        errors.append(
                            f"{prefix}: checkboxes options[{opt_idx}] needs non-empty label"
                        )
                    if "required" in opt and not isinstance(opt["required"], bool):
                        errors.append(
                            f"{prefix}: checkboxes options[{opt_idx}].required must be bool"
                        )

    if non_markdown_count == 0:
        errors.append(f"{filename}: 'body' must contain at least one input element")

    return errors


def _validate_issue_config(data: Any, filename: str) -> List[str]:
    """Validate `.github/ISSUE_TEMPLATE/config.yml`."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return [f"{filename}: root must be a YAML mapping"]

    unknown_top = set(data.keys()) - _ALLOWED_CONFIG_TOP_KEYS
    if unknown_top:
        errors.append(f"{filename}: unknown top-level keys {sorted(unknown_top)}")

    if "blank_issues_enabled" not in data or not isinstance(
        data["blank_issues_enabled"], bool
    ):
        errors.append(f"{filename}: 'blank_issues_enabled' must be a boolean")

    if "contact_links" not in data:
        if data.get("blank_issues_enabled") is False:
            errors.append(
                f"{filename}: 'contact_links' should be provided when blank issues are disabled"
            )
        return errors

    links = data["contact_links"]
    if not isinstance(links, list) or not links:
        errors.append(f"{filename}: 'contact_links' must be a non-empty list")
        return errors

    for idx, link in enumerate(links):
        prefix = f"{filename}: contact_links[{idx}]"
        if not isinstance(link, dict):
            errors.append(f"{prefix}: entry must be a mapping")
            continue
        unknown_link_keys = set(link.keys()) - _ALLOWED_CONTACT_LINK_KEYS
        if unknown_link_keys:
            errors.append(
                f"{prefix}: unexpected contact link keys {sorted(unknown_link_keys)}"
            )
        for key in ("name", "url", "about"):
            if not isinstance(link.get(key), str) or not link[key].strip():
                errors.append(f"{prefix}: '{key}' must be a non-empty string")
        url = link.get("url")
        if isinstance(url, str) and url.strip():
            errors.extend(_check_public_url(url, prefix))

    return errors


def _validate_pr_template(text: str) -> List[str]:
    """Validate `.github/PULL_REQUEST_TEMPLATE.md` content and links."""
    errors: List[str] = []
    if not text.strip():
        return ["PULL_REQUEST_TEMPLATE.md: template must not be empty"]

    required_sections = (
        "## Summary",
        "## Type of change",
        "## Testing",
        "https://github.com/facebookresearch/flow_matching/blob/main/CONTRIBUTING.md",
    )
    for token in required_sections:
        if token not in text:
            errors.append(
                f"PULL_REQUEST_TEMPLATE.md: missing expected section/ref {token!r}"
            )

    errors.extend(_check_no_internal_urls(text, "PULL_REQUEST_TEMPLATE.md"))
    return errors


class TestCommunityTemplates(unittest.TestCase):
    def _parsers(self) -> List[Tuple[str, bool]]:
        parsers: List[Tuple[str, bool]] = [("fallback", False)]
        if _HAS_PYYAML:
            parsers.append(("pyyaml", True))
        return parsers

    def test_issue_template_directory_uses_yaml_forms_and_config(self) -> None:
        self.assertTrue(_ISSUE_TEMPLATE_DIR.is_dir())
        files = sorted(p.name for p in _ISSUE_TEMPLATE_DIR.iterdir() if p.is_file())
        self.assertEqual(
            files,
            ["bug_report.yml", "config.yml", "feature_request.yml"],
        )

    def test_issue_forms_and_config_are_valid(self) -> None:
        form_paths = [
            _ISSUE_TEMPLATE_DIR / "bug_report.yml",
            _ISSUE_TEMPLATE_DIR / "feature_request.yml",
        ]
        config_path = _ISSUE_TEMPLATE_DIR / "config.yml"

        for parser_name, use_pyyaml in self._parsers():
            with self.subTest(parser=parser_name):
                seen_names: Set[str] = set()
                for form_path in form_paths:
                    text = form_path.read_text(encoding="utf-8")
                    self.assertEqual(_check_no_internal_urls(text, form_path.name), [])
                    data = _load_yaml(text, use_pyyaml=use_pyyaml)
                    self.assertEqual(
                        _validate_issue_form(data, form_path.name),
                        [],
                    )
                    self.assertNotIn(
                        data["name"],
                        seen_names,
                        f"Duplicate issue form name: {data['name']!r}",
                    )
                    seen_names.add(data["name"])

                cfg_text = config_path.read_text(encoding="utf-8")
                self.assertEqual(
                    _check_no_internal_urls(cfg_text, config_path.name), []
                )
                cfg_data = _load_yaml(cfg_text, use_pyyaml=use_pyyaml)
                self.assertEqual(
                    _validate_issue_config(cfg_data, config_path.name),
                    [],
                )
                self.assertTrue(cfg_data["blank_issues_enabled"])
                self.assertGreaterEqual(len(cfg_data.get("contact_links", [])), 1)

                if _HAS_PYYAML and not use_pyyaml:
                    for path in (*form_paths, config_path):
                        raw = path.read_text(encoding="utf-8")
                        self.assertEqual(
                            _load_yaml(raw, use_pyyaml=False),
                            _load_yaml(raw, use_pyyaml=True),
                            f"Fallback YAML parser diverged from PyYAML on {path.name}",
                        )

    def test_pull_request_template_is_valid(self) -> None:
        self.assertTrue(_PR_TEMPLATE_PATH.is_file())
        text = _PR_TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertEqual(_validate_pr_template(text), [])

    def test_fallback_yaml_parser_matches_pyyaml_on_edge_cases(self) -> None:
        valid_cases = {
            "quoted_comma_list": 'labels: ["bug, urgent", "help wanted"]\n',
            "quoted_colon_list": 'labels: ["area: solver", "type: bug"]\n',
            "escaped_double_quotes": 'description: "Use \\"flow_matching\\" cleanly"\n',
            "escaped_single_quotes": "description: 'it''s a test'\n",
            "folded_block_scalar": "description: >\n  line one\n  line two\n",
            "folded_strip_scalar": "description: >-\n  line one\n  line two\n",
            "inline_comment": 'blank_issues_enabled: true # comment\ntitle: "[Bug]: " # prefix\n',
            "same_indent_list": "labels:\n- bug\n- enhancement\n",
            "empty_inline_mapping": "validations: {}\n",
            "uppercase_bool": "blank_issues_enabled: TRUE\n",
        }
        for name, snippet in valid_cases.items():
            with self.subTest(valid_yaml=name):
                got = _fallback_parse_yaml(snippet)
                if _HAS_PYYAML:
                    self.assertEqual(got, _load_yaml(snippet, use_pyyaml=True))

        for bad_name, bad_snippet in (
            ("unquoted_colon_space", "description: foo: bar\n"),
            ("trailing_colon", "description: foo:\n"),
            ("unterminated_quote", 'description: "oops\n'),
        ):
            with self.subTest(invalid_yaml=bad_name):
                with self.assertRaises(ValueError):
                    _fallback_parse_yaml(bad_snippet)

    def test_public_url_validator_allows_public_and_rejects_private_urls(self) -> None:
        for ok_url in (
            "https://facebookresearch.github.io/flow_matching/",
            "https://good.com/docs",
            "https://method.org/guide",
            "https://codesandbox.io/s/demo",
        ):
            with self.subTest(ok_url=ok_url):
                self.assertEqual(_check_public_url(ok_url, "test"), [])

        for bad_url in (
            "HTTP://insecure.example.org/foo",
            "https://service.local./api",
            "https://wiki.corp./page",
            "https://wiki.internal.example.org/page",
            "https://127.0.0.1/admin",
            "https://10.0.0.1/secret",
            "https://169.254.169.254/latest/meta-data/",
            "https://user:pass@example.org/",
            "https://example.org:99999/",
            "https://example.org/a b",
        ):
            with self.subTest(bad_url=bad_url):
                self.assertTrue(_check_public_url(bad_url, "test"))

        self.assertTrue(
            _check_no_internal_urls("See HTTP://insecure.example.org.", "doc")
        )
        self.assertTrue(_check_no_internal_urls("See https://wiki.corp.", "doc"))

    def test_validators_reject_malformed_templates_and_unsafe_urls(self) -> None:
        bad_forms = {
            "missing_name": {
                "description": "d",
                "body": [{"type": "input", "attributes": {"label": "x"}}],
            },
            "empty_body": {"name": "n", "description": "d", "body": []},
            "markdown_only_body": {
                "name": "n",
                "description": "d",
                "body": [{"type": "markdown", "attributes": {"value": "hello"}}],
            },
            "unknown_top_key": {
                "name": "n",
                "description": "d",
                "extra": 1,
                "body": [{"type": "input", "attributes": {"label": "x"}}],
            },
            "non_string_title": {
                "name": "n",
                "description": "d",
                "title": 123,
                "body": [{"type": "input", "attributes": {"label": "x"}}],
            },
            "invalid_body_type": {
                "name": "n",
                "description": "d",
                "body": [{"type": "slider", "attributes": {"label": "x"}}],
            },
            "typo_validation_key": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "input",
                        "attributes": {"label": "x"},
                        "validation": {"required": True},
                    }
                ],
            },
            "typo_validations_required_key": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "input",
                        "attributes": {"label": "x"},
                        "validations": {"requried": True},
                    }
                ],
            },
            "newline_in_id": {
                "name": "n",
                "description": "d",
                "body": [
                    {"type": "input", "id": "bad\n", "attributes": {"label": "x"}}
                ],
            },
            "duplicate_id": {
                "name": "n",
                "description": "d",
                "body": [
                    {"type": "input", "id": "dup", "attributes": {"label": "a"}},
                    {"type": "textarea", "id": "dup", "attributes": {"label": "b"}},
                ],
            },
            "markdown_with_id": {
                "name": "n",
                "description": "d",
                "body": [
                    {"type": "markdown", "id": "bad", "attributes": {"value": "hi"}}
                ],
            },
            "checkboxes_with_item_validations": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "checkboxes",
                        "id": "cb",
                        "attributes": {"label": "c", "options": [{"label": "ok"}]},
                        "validations": {"required": True},
                    }
                ],
            },
            "empty_dropdown": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "dropdown",
                        "id": "d",
                        "attributes": {"label": "x", "options": []},
                    }
                ],
            },
            "duplicate_dropdown_option": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "dropdown",
                        "id": "d",
                        "attributes": {"label": "x", "options": ["foo", "foo"]},
                    }
                ],
            },
            "reserved_none_dropdown_option": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "dropdown",
                        "id": "d",
                        "attributes": {"label": "x", "options": ["None", "CPU"]},
                    }
                ],
            },
            "non_bool_required": {
                "name": "n",
                "description": "d",
                "body": [
                    {
                        "type": "input",
                        "id": "a",
                        "attributes": {"label": "x"},
                        "validations": {"required": "yes"},
                    }
                ],
            },
        }
        for case, payload in bad_forms.items():
            with self.subTest(bad_form=case):
                self.assertTrue(_validate_issue_form(payload, f"{case}.yml"))

        bad_configs = {
            "non_bool_blank": {
                "blank_issues_enabled": "yes",
                "contact_links": [
                    {"name": "Docs", "url": "https://example.org", "about": "Docs"}
                ],
            },
            "blank_disabled_no_links": {"blank_issues_enabled": False},
            "unknown_contact_link_key": {
                "blank_issues_enabled": True,
                "contact_links": [
                    {
                        "name": "Docs",
                        "url": "https://example.org",
                        "about": "Docs",
                        "extra": 1,
                    }
                ],
            },
            "http_contact_link": {
                "blank_issues_enabled": True,
                "contact_links": [
                    {"name": "Docs", "url": "http://example.org", "about": "Docs"}
                ],
            },
            "internal_host_link": {
                "blank_issues_enabled": True,
                "contact_links": [
                    {
                        "name": "Internal",
                        "url": "https://wiki.internal.example.org/page",
                        "about": "Internal",
                    }
                ],
            },
        }
        for case, payload in bad_configs.items():
            with self.subTest(bad_config=case):
                self.assertTrue(_validate_issue_config(payload, f"{case}.yml"))

        self.assertTrue(_validate_pr_template(""))
        valid_pr_with_bad_url = (
            "## Summary\n"
            "## Type of change\n"
            "## Testing\n"
            "See https://github.com/facebookresearch/flow_matching/blob/main/CONTRIBUTING.md\n"
            "and HTTP://insecure.example.org/docs\n"
        )
        pr_errors = _validate_pr_template(valid_pr_with_bad_url)
        self.assertEqual(len(pr_errors), 1)
        self.assertIn("https://", pr_errors[0])


if __name__ == "__main__":
    unittest.main()
