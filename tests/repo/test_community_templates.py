# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import importlib
import importlib.util
import pathlib
import re
import unittest
from typing import Any, Dict, List, Set, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_GITHUB_DIR = _REPO_ROOT / ".github"
_ISSUE_TEMPLATE_DIR = _GITHUB_DIR / "ISSUE_TEMPLATE"
_PR_TEMPLATE_PATH = _GITHUB_DIR / "PULL_REQUEST_TEMPLATE.md"
_HAS_PYYAML = importlib.util.find_spec("yaml") is not None

# Fields that maintainers rely on, keyed by id: (type, id, required). Wording is
# not pinned. Adding, removing, reordering, or retyping a field must update this.
_FORM_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "bug_report.yml": {
        "labels": ["bug"],
        "fields": [
            ("dropdown", "component", True),
            ("textarea", "description", True),
            ("textarea", "reproducer", True),
            ("textarea", "expected", True),
            ("input", "flow-matching-version", True),
            ("textarea", "environment", True),
            ("textarea", "context", False),
        ],
        "attributes": {"reproducer": {"render": "python"}},
    },
    "feature_request.yml": {
        "labels": ["enhancement"],
        "fields": [
            ("textarea", "problem", True),
            ("textarea", "proposal", True),
            ("textarea", "alternatives", False),
            ("textarea", "context", False),
        ],
        "attributes": {},
    },
}
_CONTACT_LINK_URLS = [
    "https://facebookresearch.github.io/flow_matching/",
    "https://arxiv.org/abs/2412.06264",
    "https://www.facebook.com/whitehat",
]
_PR_TEMPLATE_URLS = [
    "https://github.com/facebookresearch/flow_matching/blob/main/CONTRIBUTING.md",
    "https://code.facebook.com/cla",
]
_PR_TEMPLATE_SECTIONS = ("## Summary", "## Type of change", "## Testing")
_GATE_PREFIXES = ("git ls-files ", "flake8 ", "pydoclint ", "ruff ", "mypy ")
_COMMAND_PREFIXES = _GATE_PREFIXES + ("python ", "pytest ", "coverage ")
_TEST_COMMANDS = ("python -m unittest discover tests -v", "pytest -q tests")
# A plain release version (no pre-, post- or dev-release suffix).
_PLAIN_VERSION = r"([0-9]+(?:\.[0-9]+)*)(?![0-9A-Za-z.+-])"

# GitHub form schema for the element types used here (docs.github.com:
# "Syntax for GitHub's form schema", "Common validation errors").
_TOP_LEVEL_KEYS = set(
    "name description title labels assignees projects type body".split()
)
_ELEMENT_KEYS = {
    "markdown": {"type", "attributes"},
    "input": {"type", "id", "attributes", "validations"},
    "textarea": {"type", "id", "attributes", "validations"},
    "dropdown": {"type", "id", "attributes", "validations"},
}
_ATTRIBUTE_KEYS = {
    "markdown": {"value"},
    "input": {"label", "description", "placeholder", "value"},
    "textarea": {"label", "description", "placeholder", "value", "render"},
    "dropdown": {"label", "description", "multiple", "options", "default"},
}
_STRING_ATTRIBUTES = ("label", "description", "placeholder", "value", "render")
_VALIDATION_KEYS = {
    "input": {"required", "min_length"},
    "textarea": {"required", "min_length"},
    "dropdown": {"required"},
}
_ID_RE = re.compile(r"[A-Za-z0-9_-]+")
_URL_RE = re.compile(r"https?://[^\s<>()`\"']+")


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _element_errors(where: str, elem: Any) -> List[str]:
    """Check one body element against GitHub's form schema."""
    if not isinstance(elem, dict) or elem.get("type") not in _ELEMENT_KEYS:
        return [f"{where}: unsupported element type {elem!r}"[:120]]
    kind = elem["type"]
    errors = [
        f"{where}: {kind} does not allow key {key!r}"
        for key in sorted(set(elem) - _ELEMENT_KEYS[kind])
    ]
    attrs = elem.get("attributes")
    if not isinstance(attrs, dict):
        return errors + [f"{where}: attributes must be a mapping"]
    errors += [
        f"{where}: {kind} does not allow attribute {key!r}"
        for key in sorted(set(attrs) - _ATTRIBUTE_KEYS[kind])
    ]
    if kind == "markdown":
        if not _is_text(attrs.get("value")):
            errors.append(f"{where}: markdown value must be a non-empty string")
        return errors
    for key in _STRING_ATTRIBUTES:
        if (key == "label" or key in attrs) and not _is_text(attrs.get(key)):
            errors.append(f"{where}: {key} must be a non-empty string")
    if "id" in elem and not (
        isinstance(elem["id"], str) and _ID_RE.fullmatch(elem["id"])
    ):
        errors.append(f"{where}: id must use only letters, digits, '-' and '_'")
    validations = elem.get("validations", {})
    if not isinstance(validations, dict):
        return errors + [f"{where}: validations must be a mapping"]
    errors += [
        f"{where}: {kind} does not allow validation {key!r}"
        for key in sorted(set(validations) - _VALIDATION_KEYS[kind])
    ]
    if type(validations.get("required", False)) is not bool:
        errors.append(f"{where}: required must be a boolean")
    min_length = validations.get("min_length", 0)
    if type(min_length) is not int or min_length < 0:
        errors.append(f"{where}: min_length must be a non-negative integer")
    if kind == "dropdown":
        options = attrs.get("options")
        if not (isinstance(options, list) and options and all(map(_is_text, options))):
            return errors + [f"{where}: options must be a non-empty list of strings"]
        if len(set(options)) != len(options):
            errors.append(f"{where}: options must be unique")
        reserved = {"none", "n/a"} if "default" in attrs else {"none"}
        if any(opt.strip().lower() in reserved for opt in options):
            errors.append(f"{where}: options must not include {sorted(reserved)}")
        default = attrs.get("default", 0)
        if type(default) is not int or not 0 <= default < len(options):
            errors.append(f"{where}: default must be an index into options")
        if type(attrs.get("multiple", False)) is not bool:
            errors.append(f"{where}: multiple must be a boolean")
    return errors


def _form_errors(form: Any, contract: Dict[str, Any]) -> List[str]:
    """Check an issue form against GitHub's schema and the repository contract."""
    if not isinstance(form, dict):
        return ["form must be a mapping"]
    errors = [
        f"unknown top-level key {key!r}" for key in sorted(set(form) - _TOP_LEVEL_KEYS)
    ]
    name = form.get("name")
    if not (isinstance(name, str) and len(name.strip()) > 3):
        errors.append("name must be a string longer than 3 characters")
    if not _is_text(form.get("description")):
        errors.append("description must be a non-empty string")
    if "title" in form and not _is_text(form["title"]):
        errors.append("title must be a non-empty string")
    if form.get("labels") != contract["labels"]:
        errors.append(f"labels must be {contract['labels']!r}")
    body = form.get("body")
    if not isinstance(body, list):
        return errors + ["body must be a list"]
    fields: List[Tuple[Any, Any, Any]] = []
    labels: List[Any] = []
    attrs_by_id: Dict[Any, Any] = {}
    for idx, elem in enumerate(body):
        errors += _element_errors(f"body[{idx}]", elem)
        if isinstance(elem, dict) and elem.get("type") != "markdown":
            validations = elem.get("validations", {})
            required = (
                validations.get("required", False)
                if isinstance(validations, dict)
                else None
            )
            fields.append((elem.get("type"), elem.get("id"), required))
            attrs = elem.get("attributes")
            if isinstance(attrs, dict):
                labels.append(attrs.get("label"))
                attrs_by_id[elem.get("id")] = attrs
    ids = [elem["id"] for elem in body if isinstance(elem, dict) and "id" in elem]
    if len(set(map(repr, ids))) != len(ids):
        errors.append(f"ids must be unique: {ids!r}")
    if len(set(map(repr, labels))) != len(labels):
        errors.append(f"labels must be unique: {labels!r}")
    if fields != contract["fields"]:
        errors.append(f"fields {fields!r} differ from contract {contract['fields']!r}")
    for field_id, pinned in contract["attributes"].items():
        for key, value in pinned.items():
            if attrs_by_id.get(field_id, {}).get(key) != value:
                errors.append(f"{field_id}: {key} must be {value!r}")
    return errors


def _version(text: str, pattern: str) -> Tuple[int, ...]:
    match = re.search(pattern, text)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def _padded(version: Tuple[int, ...], width: int) -> Tuple[int, ...]:
    return version + (0,) * (width - len(version))


def _floor_errors(form: Any, setup_text: str) -> List[str]:
    """Check the example environment against the floors in setup.py."""
    body = form.get("body", []) if isinstance(form, dict) else []
    example = "".join(
        str(elem.get("attributes", {}).get("placeholder", ""))
        for elem in body
        if isinstance(elem, dict) and elem.get("id") == "environment"
    )
    errors: List[str] = []
    for tool, floor_re, example_re in (
        ("Python", 'REQUIRES_PYTHON = ">=' + _PLAIN_VERSION + '"', "Python: "),
        ("PyTorch", '"torch>=' + _PLAIN_VERSION + '"', "PyTorch: "),
    ):
        floor = _version(setup_text, floor_re)
        shown = _version(example, example_re + _PLAIN_VERSION)
        width = max(len(floor), len(shown))
        if not floor:
            errors.append(f"no plain {tool} floor found in setup.py")
        elif not shown:
            errors.append(f"{tool} example is missing or not a plain version")
        elif _padded(shown, width) < _padded(floor, width):
            errors.append(f"{tool} example {shown} is below the setup.py floor {floor}")
    return errors


def _config_errors(config: Any) -> List[str]:
    """Check config.yml against the template-chooser schema and the link list."""
    if not isinstance(config, dict):
        return ["config must be a mapping"]
    errors = [
        f"unknown config key {key!r}"
        for key in sorted(set(config) - {"blank_issues_enabled", "contact_links"})
    ]
    if config.get("blank_issues_enabled") is not True:
        errors.append("blank_issues_enabled must be true")
    links = config.get("contact_links")
    if not isinstance(links, list):
        return errors + ["contact_links must be a list"]
    for idx, link in enumerate(links):
        if not isinstance(link, dict) or set(link) != {"name", "url", "about"}:
            errors.append(f"contact_links[{idx}] must have exactly name, url, about")
        elif not all(_is_text(link[key]) for key in ("name", "url", "about")):
            errors.append(f"contact_links[{idx}] values must be non-empty strings")
    urls = [link.get("url") for link in links if isinstance(link, dict)]
    if urls != _CONTACT_LINK_URLS:
        errors.append(f"contact link URLs {urls!r} != {_CONTACT_LINK_URLS!r}")
    return errors


def _command_lines(texts: List[str]) -> Set[str]:
    """Return every command line in shell blocks and workflow `run:` steps."""
    lines: Set[str] = set()
    for text in texts:
        for line in re.sub(r"\\\n\s*", " ", text).splitlines():
            line = re.sub(r"^\s*(?:-\s+)?(?:run:\s+)?", "", line)
            lines.add(re.sub(r"\s+", " ", line).strip())
    return lines


def _pr_template_errors(text: str, ci_lines: Set[str], gates: Set[str]) -> List[str]:
    """Check sections, links, and commands of the pull request template."""
    errors = [
        f"missing section {section!r}"
        for section in _PR_TEMPLATE_SECTIONS
        if not re.search(rf"^{re.escape(section)}", text, re.M)
    ]
    urls = [url.rstrip(".,;:") for url in _URL_RE.findall(text)]
    if urls != _PR_TEMPLATE_URLS:
        errors.append(f"template URLs {urls!r} != {_PR_TEMPLATE_URLS!r}")
    spans = set(re.findall(r"`([^`\n]+)`", text))
    commands = {span for span in spans if span.startswith(_COMMAND_PREFIXES)}
    errors += [f"not a CI command: {cmd!r}" for cmd in sorted(commands - ci_lines)]
    errors += [f"missing CI gate: {cmd!r}" for cmd in sorted(gates - commands)]
    return errors


def _repo_commands(agents: str, workflows: List[str]) -> Tuple[Set[str], Set[str]]:
    """Return (all CI command lines, lint/type gates listed in AGENTS.md)."""
    blocks = "\n".join(re.findall(r"^```bash\n(.*?)^```", agents, re.M | re.S))
    gates = {cmd for cmd in _command_lines([blocks]) if cmd.startswith(_GATE_PREFIXES)}
    return _command_lines([blocks, *workflows]), gates


def _toy_form() -> Dict[str, Any]:
    return {
        "name": "Bug Report",
        "description": "Report a bug.",
        "labels": ["bug"],
        "body": [
            {"type": "markdown", "attributes": {"value": "Thanks."}},
            {
                "type": "dropdown",
                "id": "area",
                "attributes": {"label": "Area", "options": ["solver", "path"]},
                "validations": {"required": True},
            },
            {
                "type": "textarea",
                "id": "repro",
                "attributes": {"label": "Reproducer", "render": "python"},
                "validations": {"required": True, "min_length": 20},
            },
            {"type": "input", "id": "version", "attributes": {"label": "Version"}},
        ],
    }


_TOY_CONTRACT: Dict[str, Any] = {
    "labels": ["bug"],
    "fields": [
        ("dropdown", "area", True),
        ("textarea", "repro", True),
        ("input", "version", False),
    ],
    "attributes": {"repro": {"render": "python"}},
}


_DROP = object()


def _mutated(data: Dict[str, Any], path: Tuple[Any, ...], value: Any) -> Any:
    """Return a deep copy of `data` with `path` set to `value` (or deleted)."""
    out = copy.deepcopy(data)
    node: Any = out
    for key in path[:-1]:
        node = node[key]
    if value is _DROP:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return out


_NA_DEFAULT = {"label": "Area", "options": ["solver", "n/a"], "default": 0}
# (path, new value or _DROP, expected error fragment) applied to _toy_form().
_BAD_FORMS: List[Tuple[Tuple[Any, ...], Any, str]] = [
    (("body", 2), _DROP, "differ from contract"),
    (("body", 2, "validations", "required"), False, "differ from contract"),
    (("body", 3, "id"), _DROP, "differ from contract"),
    (("body", 3, "id"), "flow matching", "id must use only"),
    (("body", 3, "id"), "repro", "ids must be unique"),
    (("body", 3, "attributes", "label"), "Reproducer", "labels must be unique"),
    (("body", 3, "attributes", "label"), _DROP, "label must be"),
    (("body", 2, "attributes", "render"), True, "render must be a"),
    (("body", 2, "attributes", "render"), "bash", "render must be 'python'"),
    (("body", 2, "validations", "min_length"), -1, "min_length must be"),
    (("body", 2, "validations", "min_length"), True, "min_length must be"),
    (("body", 1, "validations", "min_length"), 5, "allow validation 'min_length'"),
    (("body", 1, "validations", "required"), "yes", "required must be a boolean"),
    (("body", 3, "validations"), {"requried": True}, "allow validation 'requried'"),
    (("body", 0, "validations"), {}, "markdown does not allow key 'validations'"),
    (("body", 0, "id"), "intro", "markdown does not allow key 'id'"),
    (("body", 0, "attributes", "value"), " ", "markdown value"),
    (("body", 3, "type"), "slider", "unsupported element"),
    (("body", 1, "attributes", "placeholder"), "x", "allow attribute 'placeholder'"),
    (("body", 1, "attributes", "options"), [], "options must be a"),
    (("body", 1, "attributes", "options"), [True, False], "options must be a"),
    (("body", 1, "attributes", "options"), ["a", "a"], "options must be unique"),
    (("body", 1, "attributes", "options"), ["None", "a"], "must not include"),
    (("body", 1, "attributes"), _NA_DEFAULT, "must not include"),
    (("body", 1, "attributes", "default"), 2, "default must be an index"),
    (("body", 1, "attributes", "default"), True, "default must be an index"),
    (("body", 1, "attributes", "multiple"), "yes", "multiple must be a boolean"),
    (("name",), "Bug", "longer than 3"),
    (("description",), _DROP, "description must be"),
    (("title",), " ", "title must be"),
    (("labels",), ["bugs"], "labels must be"),
    (("version",), 2, "unknown top-level key"),
]


class TestCommunityTemplates(unittest.TestCase):
    def _read(self, path: pathlib.Path) -> str:
        self.assertTrue(path.is_file(), f"missing {path.relative_to(_REPO_ROOT)}")
        return path.read_text(encoding="utf-8")

    def _load_yaml(self, path: pathlib.Path) -> Any:
        yaml_mod = importlib.import_module("yaml")
        text = self._read(path)
        try:
            return yaml_mod.safe_load(text)
        except yaml_mod.YAMLError as exc:
            self.fail(f"{path.name} is not valid YAML: {exc}")

    def test_issue_template_directory_holds_only_the_forms_and_config(self) -> None:
        self.assertTrue(_ISSUE_TEMPLATE_DIR.is_dir())
        self.assertEqual(
            sorted(p.name for p in _ISSUE_TEMPLATE_DIR.iterdir()),
            sorted([*_FORM_CONTRACTS, "config.yml"]),
        )

    @unittest.skipUnless(_HAS_PYYAML, "PyYAML is required to parse the issue forms")
    def test_issue_forms_and_config_follow_schema_and_contract(self) -> None:
        setup_text = self._read(_REPO_ROOT / "setup.py")
        names: List[str] = []
        for filename, contract in _FORM_CONTRACTS.items():
            with self.subTest(form=filename):
                form = self._load_yaml(_ISSUE_TEMPLATE_DIR / filename)
                if isinstance(form, dict):
                    names.append(str(form.get("name", "")).strip().lower())
                self.assertEqual(_form_errors(form, contract), [])
                if ("textarea", "environment", True) in contract["fields"]:
                    self.assertEqual(_floor_errors(form, setup_text), [])
        self.assertEqual(len(set(names)), len(_FORM_CONTRACTS), names)
        config = self._load_yaml(_ISSUE_TEMPLATE_DIR / "config.yml")
        self.assertEqual(_config_errors(config), [])

    def test_pull_request_template_sections_links_and_commands(self) -> None:
        workflow_dir = _GITHUB_DIR / "workflows"
        workflows = [
            self._read(path)
            for path in sorted(
                [*workflow_dir.glob("*.yaml"), *workflow_dir.glob("*.yml")]
            )
        ]
        ci_lines, gates = _repo_commands(
            self._read(_REPO_ROOT / "AGENTS.md"), workflows
        )
        self.assertGreaterEqual(len(gates), 5, gates)
        self.assertLessEqual(set(_TEST_COMMANDS), ci_lines)
        required = gates | set(_TEST_COMMANDS)
        self.assertEqual(
            _pr_template_errors(self._read(_PR_TEMPLATE_PATH), ci_lines, required), []
        )

    def test_validators_accept_valid_and_reject_invalid_inputs(self) -> None:
        self.assertEqual(_form_errors(_toy_form(), _TOY_CONTRACT), [])
        for path, value, reason in _BAD_FORMS:
            with self.subTest(form=path, value=value):
                errors = _form_errors(_mutated(_toy_form(), path, value), _TOY_CONTRACT)
                self.assertTrue(any(reason in err for err in errors), errors)

        setup_text = 'REQUIRES_PYTHON = ">=3.10.0"\n"torch>=2.1.2"\n'
        env: Dict[str, Any] = {"id": "environment", "attributes": {}}
        for example, ok in (
            ("- Python: 3.10\n- PyTorch: 2.1.2", True),
            ("- Python: 3.9\n- PyTorch: 2.5.1", False),
            ("- Python: 3.12\n- PyTorch: 2.0.1", False),
            ("- Python: 3.12", False),
            ("- Python: 3.10.0\n- PyTorch: 2.10", True),
            ("- Python: 3.10\n- PyTorch: 2.1", False),
            ("- Python: 3.10\n- PyTorch: 2.1.2rc1", False),
            ("- Python: 3.10\n- PyTorch: 2.1.2.post1", False),
            ("- Python: 3\n- PyTorch: 2.1.2", False),
        ):
            with self.subTest(environment=example):
                env["attributes"] = {"placeholder": example}
                errors = _floor_errors({"body": [env]}, setup_text)
                self.assertEqual(errors == [], ok, errors)

        good_config: Dict[str, Any] = {
            "blank_issues_enabled": True,
            "contact_links": [
                {"name": "n", "url": url, "about": "a"} for url in _CONTACT_LINK_URLS
            ],
        }
        self.assertEqual(_config_errors(good_config), [])
        for path, value, reason in (
            (("blank_issues_enabled",), False, "must be true"),
            (("blank_issues_enabled",), "yes", "must be true"),
            (("issue_forms",), True, "unknown config key"),
            (("contact_links", 0, "url"), "http://x.org", "URLs"),
            (("contact_links", 1, "icon"), "x", "exactly name, url, about"),
            (("contact_links", 2, "about"), "", "non-empty"),
        ):
            with self.subTest(config=path, value=value):
                errors = _config_errors(_mutated(good_config, path, value))
                self.assertTrue(any(reason in err for err in errors), errors)

        gates = {"flake8 flow_matching tests", "mypy tests/", "pytest -q tests"}
        ci_lines = set(gates)
        good_pr = (
            "## Summary\n## Type of change\n## Testing\n"
            "`pytest -q tests`, `flake8 flow_matching tests`, `mypy tests/`\n"
            + "\n".join(f"<{url}>" for url in _PR_TEMPLATE_URLS)
        )
        self.assertEqual(_pr_template_errors(good_pr, ci_lines, gates), [])
        for case, old, new, reason in (
            ("no_summary", "## Summary\n", "", "missing section"),
            (
                "wrong_command",
                "`flake8 flow_matching tests`",
                "`flake8 flow_matching`",
                "not a CI command",
            ),
            ("missing_gate", ", `mypy tests/`", "", "missing CI gate"),
            ("wrong_test_command", "`pytest -q tests`", "`pytest tests`", "not a CI"),
            ("test_command_typo", "`pytest -q tests`", "`pytes -q tests`", "missing"),
            ("no_test_command", "`pytest -q tests`, ", "", "missing CI gate"),
            ("http_link", "<https://code", "<http://code", "template URLs"),
            (
                "extra_link",
                "## Testing\n",
                "## Testing\nhttps://example.org\n",
                "template URLs",
            ),
        ):
            with self.subTest(pr_template=case):
                self.assertIn(old, good_pr)
                errors = _pr_template_errors(good_pr.replace(old, new), ci_lines, gates)
                self.assertTrue(any(reason in err for err in errors), errors)


if __name__ == "__main__":
    unittest.main()
