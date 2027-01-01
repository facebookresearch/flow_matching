# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

"""Fast static AST and repository structural guardrails.

These checks prevent recurring classes of past breakages (mutable Tensor default
arguments, heavy dependency leaks into ``flow_matching/``, unsafe deserialization
or dynamic execution, Python 3.10 syntax regressions in ``examples/`` or ``docs/``,
CUDA RNG test leaks, weak ``torch.allclose`` tolerances, missing ``__init__.py``
files under ``tests/``, undocumented public ``__all__`` exports, and too-tight
serial CI timeout budgets) in under one second without external dependencies.
"""

import ast
import pathlib
import re
import sys
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

_ALLOWED_CORE_IMPORTS = frozenset(
    set(sys.stdlib_module_names)
    | {
        "flow_matching",
        "numpy",
        "torch",
        "torchdiffeq",
        "tqdm",
        "typing_extensions",
    }
)

_TORCH_TENSOR_FACTORIES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_like",
        "eye",
        "full",
        "full_like",
        "linspace",
        "logspace",
        "ones",
        "ones_like",
        "rand",
        "randint",
        "randn",
        "tensor",
        "zeros",
        "zeros_like",
    }
)

_PUBLIC_SUBPACKAGES: Tuple[str, ...] = (
    "flow_matching.loss",
    "flow_matching.path",
    "flow_matching.path.scheduler",
    "flow_matching.solver",
    "flow_matching.utils",
    "flow_matching.utils.manifolds",
)

_NONZERO_CUDA_LITERAL_RE = re.compile(r'["\']cuda:[1-9]\d*["\']')

_SERIAL_JOB_TIMEOUT_FLOORS: Dict[Tuple[str, str], int] = {
    ("ci.yaml", "test-cpu"): 30,
    ("ci.yaml", "docs"): 30,
    ("ci-extended.yaml", "test-isolation-and-warnings"): 30,
}


def _find_forbidden_core_imports(source: str, label: str) -> List[str]:
    """Return violations for top-level imports outside the minimal core allowlist."""
    tree = ast.parse(source, filename=label)
    errors: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in _ALLOWED_CORE_IMPORTS:
                    errors.append(f"{label}:{node.lineno}: forbidden import '{top}'")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".", 1)[0]
            if top not in _ALLOWED_CORE_IMPORTS:
                errors.append(
                    f"{label}:{node.lineno}: forbidden import from '{node.module}'"
                )
    return errors


def _find_mutable_or_tensor_defaults(source: str, label: str) -> List[str]:
    """Return violations for mutable collection or torch-factory default arguments."""
    tree = ast.parse(source, filename=label)
    errors: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        defaults: List[ast.expr] = list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]
        for default in defaults:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                errors.append(
                    f"{label}:{default.lineno}: mutable literal default in '{node.name}'"
                )
            elif isinstance(default, ast.Call):
                fn = ast.unparse(default.func)
                if fn in ("list", "dict", "set"):
                    errors.append(
                        f"{label}:{default.lineno}: mutable {fn}() default in '{node.name}'"
                    )
                elif (
                    fn.startswith("torch.")
                    and fn.split(".")[-1] in _TORCH_TENSOR_FACTORIES
                ):
                    errors.append(
                        f"{label}:{default.lineno}: mutable Tensor default '{fn}()' in '{node.name}'"
                    )
    return errors


def _find_runtime_security_violations(source: str, label: str) -> List[str]:
    """Return violations for unsafe dynamic execution, shell, YAML, or pickle/torch.load calls."""
    tree = ast.parse(source, filename=label)
    errors: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = ast.unparse(node.func)
        if fn in ("eval", "exec", "os.system", "pickle.load", "pickle.loads"):
            errors.append(f"{label}:{node.lineno}: banned call '{fn}()'")
            continue
        if fn == "torch.load":
            kw_names = {kw.arg for kw in node.keywords}
            if "weights_only" not in kw_names:
                errors.append(
                    f"{label}:{node.lineno}: torch.load() missing explicit weights_only= argument"
                )
            continue
        if fn == "yaml.load":
            loader_val = next(
                (kw.value for kw in node.keywords if kw.arg == "Loader"), None
            )
            loader_str = ast.unparse(loader_val) if loader_val is not None else ""
            if loader_str not in (
                "SafeLoader",
                "CSafeLoader",
                "yaml.SafeLoader",
                "yaml.CSafeLoader",
            ):
                errors.append(
                    f"{label}:{node.lineno}: yaml.load() must use yaml.safe_load or SafeLoader"
                )
            continue
        if fn.startswith("subprocess."):
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    errors.append(f"{label}:{node.lineno}: {fn}(..., shell=True)")
    return errors


def _find_test_engineering_violations(source: str, label: str) -> List[str]:
    """Return violations for CUDA RNG seed leaks and hidden-rtol torch.allclose calls."""
    tree = ast.parse(source, filename=label)
    errors: List[str] = []
    for node in ast.walk(tree):
        # 1. torch.manual_seed() inside fork_rng(devices=[]) resets global CUDA RNG.
        if isinstance(node, ast.With):
            has_empty_fork = False
            for item in node.items:
                ctx = item.context_expr
                if not isinstance(ctx, ast.Call):
                    continue
                if "fork_rng" not in ast.unparse(ctx.func):
                    continue
                for kw in ctx.keywords:
                    if (
                        kw.arg == "devices"
                        and isinstance(kw.value, (ast.List, ast.Tuple))
                        and len(kw.value.elts) == 0
                    ):
                        has_empty_fork = True
            if has_empty_fork:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and ast.unparse(sub.func) == "torch.manual_seed"
                    ):
                        errors.append(
                            f"{label}:{sub.lineno}: torch.manual_seed() inside "
                            "fork_rng(devices=[]) leaks CUDA RNG state; use "
                            "torch.default_generator.manual_seed()"
                        )

        # 2. torch.allclose(..., atol=<tight>) without explicit rtol uses hidden rtol=1e-5.
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "torch.allclose"
            and len(node.args) < 3
        ):
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            if "atol" in kw_map and "rtol" not in kw_map:
                try:
                    atol_val = ast.literal_eval(kw_map["atol"])
                except (ValueError, SyntaxError):
                    atol_val = None
                if isinstance(atol_val, (int, float)) and atol_val < 1e-5:
                    errors.append(
                        f"{label}:{node.lineno}: torch.allclose(..., atol={atol_val}) "
                        "omits explicit rtol= (hidden default rtol=1e-5 masks tight tolerances)"
                    )
    return errors


def _find_nonzero_cuda_ordinals(source: str, label: str) -> List[str]:
    """Return violations for hardcoded non-zero CUDA device strings (cuda:1..)."""
    errors: List[str] = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        if _NONZERO_CUDA_LITERAL_RE.search(line):
            errors.append(
                f"{label}:{lineno}: hardcoded non-zero CUDA device literal: {stripped}"
            )
    return errors


def _extract_job_timeout_minutes(workflow_text: str, job_name: str) -> Optional[int]:
    """Extract integer timeout-minutes for a top-level GitHub Actions job without PyYAML."""
    lines = workflow_text.splitlines()
    in_jobs = False
    in_target_job = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            in_jobs = stripped == "jobs:"
            in_target_job = False
            continue
        if not in_jobs:
            continue
        if indent == 2 and stripped.endswith(":"):
            in_target_job = stripped[:-1].strip() == job_name
            continue
        if in_target_job and indent == 4:
            m = re.match(r"^timeout-minutes:\s*(\d+)\b", stripped)
            if m:
                return int(m.group(1))
    return None


def _iter_python_files(roots: Sequence[str]) -> List[pathlib.Path]:
    """Collect sorted Python files across repository directories and single files."""
    found: List[pathlib.Path] = []
    for rel in roots:
        target = _REPO_ROOT / rel
        if target.is_file() and target.suffix == ".py":
            found.append(target)
        elif target.is_dir():
            found.extend(sorted(target.rglob("*.py")))
    return found


class TestStaticGuardrails(unittest.TestCase):
    def test_core_library_dependency_boundary(self) -> None:
        """flow_matching/ must only import stdlib, numpy, torch, torchdiffeq, and optional tqdm."""
        violations: List[str] = []
        for path in _iter_python_files(("flow_matching",)):
            violations.extend(
                _find_forbidden_core_imports(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(_REPO_ROOT)),
                )
            )
        self.assertEqual(violations, [], f"Core dependency violations:\n{violations}")

        # Negative probes: verify forbidden heavy dependencies are caught.
        for bad_src in (
            "import einops\n",
            "from transformers import AutoModel\n",
            "import wandb.sdk\n",
        ):
            with self.subTest(bad_src=bad_src.strip()):
                self.assertGreater(
                    len(_find_forbidden_core_imports(bad_src, "probe.py")), 0
                )

    def test_no_mutable_or_tensor_factory_default_arguments(self) -> None:
        """No runtime function or method may declare a mutable collection or Tensor default."""
        violations: List[str] = []
        for path in _iter_python_files(
            ("flow_matching", "examples", "docs", "setup.py")
        ):
            violations.extend(
                _find_mutable_or_tensor_defaults(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(_REPO_ROOT)),
                )
            )
        self.assertEqual(
            violations, [], f"Mutable default argument violations:\n{violations}"
        )

        # Negative probes: reproduce #307 mutable time_grid default and collection defaults.
        for bad_src in (
            "def sample(self, time_grid=torch.tensor([0.0, 1.0])): pass\n",
            "def f(*, items=[]): pass\n",
            "def g(cfg={}): pass\n",
            "def h(buf=torch.zeros(4)): pass\n",
        ):
            with self.subTest(bad_src=bad_src.strip()):
                self.assertGreater(
                    len(_find_mutable_or_tensor_defaults(bad_src, "probe.py")), 0
                )

    def test_runtime_security_ast_invariants(self) -> None:
        """Runtime trees must not use eval/exec/os.system/shell=True/unsafe yaml/pickle/torch.load."""
        violations: List[str] = []
        for path in _iter_python_files(
            ("flow_matching", "examples", "docs", "setup.py")
        ):
            violations.extend(
                _find_runtime_security_violations(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(_REPO_ROOT)),
                )
            )
        self.assertEqual(violations, [], f"Security AST violations:\n{violations}")

        # Negative probes: each banned construct must be rejected.
        for bad_src in (
            "exec('x = 1')\n",
            "eval('1 + 1')\n",
            "os.system('ls')\n",
            "subprocess.run('ls', shell=True)\n",
            "yaml.load(stream)\n",
            "torch.load(ckpt_path)\n",
            "pickle.loads(data)\n",
        ):
            with self.subTest(bad_src=bad_src.strip()):
                self.assertGreater(
                    len(_find_runtime_security_violations(bad_src, "probe.py")), 0
                )
        # Positive controls: safe calls pass.
        for ok_src in (
            "torch.load(ckpt_path, map_location='cpu', weights_only=True)\n",
            "yaml.safe_load(stream)\n",
            "yaml.load(stream, Loader=yaml.SafeLoader)\n",
            "subprocess.run(['echo', 'ok'], check=True)\n",
        ):
            with self.subTest(ok_src=ok_src.strip()):
                self.assertEqual(_find_runtime_security_violations(ok_src, "ok.py"), [])

    def test_all_python_trees_parse_under_python_310_ast(self) -> None:
        """All repository Python files (including examples/ and docs/) must be Python 3.10 valid."""
        errors: List[str] = []
        for path in _iter_python_files(
            ("flow_matching", "tests", "examples", "docs", "setup.py")
        ):
            try:
                ast.parse(
                    path.read_text(encoding="utf-8"),
                    filename=str(path),
                    feature_version=(3, 10),
                )
            except SyntaxError as exc:
                errors.append(f"{path.relative_to(_REPO_ROOT)}: {exc}")
        self.assertEqual(errors, [], f"Python 3.10 AST syntax errors:\n{errors}")

    def test_test_engineering_ast_invariants_and_nonzero_cuda_ordinals(self) -> None:
        """Enforce tests/ __init__.py, fork_rng CUDA hygiene, explicit rtol, and no cuda:1.. literals."""
        tests_dir = _REPO_ROOT / "tests"
        missing_init: List[str] = []
        for directory in sorted(tests_dir.rglob("*")):
            if (
                directory.is_dir()
                and directory.name != "__pycache__"
                and any(directory.glob("*.py"))
                and not (directory / "__init__.py").is_file()
            ):
                missing_init.append(str(directory.relative_to(_REPO_ROOT)))
        self.assertEqual(
            missing_init,
            [],
            f"tests/ directories missing __init__.py (hidden from unittest discover): {missing_init}",
        )

        test_violations: List[str] = []
        for path in _iter_python_files(("tests",)):
            test_violations.extend(
                _find_test_engineering_violations(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(_REPO_ROOT)),
                )
            )
        self.assertEqual(
            test_violations, [], f"Test engineering AST violations:\n{test_violations}"
        )

        cuda_violations: List[str] = []
        for path in _iter_python_files(
            ("flow_matching", "examples", "docs", "setup.py")
        ):
            cuda_violations.extend(
                _find_nonzero_cuda_ordinals(
                    path.read_text(encoding="utf-8"),
                    str(path.relative_to(_REPO_ROOT)),
                )
            )
        self.assertEqual(
            cuda_violations,
            [],
            f"Hardcoded non-zero CUDA device literals:\n{cuda_violations}",
        )

        # Negative probes for test-engineering rules and cuda:N guard.
        self.assertGreater(
            len(
                _find_test_engineering_violations(
                    "with torch.random.fork_rng(devices=[]):\n    torch.manual_seed(0)\n",
                    "probe.py",
                )
            ),
            0,
        )
        self.assertEqual(
            _find_test_engineering_violations(
                "with torch.random.fork_rng(devices=[]):\n"
                "    torch.default_generator.manual_seed(0)\n",
                "ok.py",
            ),
            [],
        )
        self.assertGreater(
            len(
                _find_test_engineering_violations(
                    "assert torch.allclose(a, b, atol=1e-12)\n", "probe.py"
                )
            ),
            0,
        )
        self.assertEqual(
            _find_test_engineering_violations(
                "assert torch.allclose(a, b, rtol=0.0, atol=1e-12)\n", "ok.py"
            ),
            [],
        )
        self.assertGreater(
            len(
                _find_nonzero_cuda_ordinals(
                    'dev = torch.device("cuda:6")\n', "probe.py"
                )
            ),
            0,
        )

    def test_ci_workflow_serial_job_timeout_floors(self) -> None:
        """Full-suite serial CPU CI jobs must retain >= 30 minute timeout floors."""
        workflows_dir = _REPO_ROOT / ".github" / "workflows"
        if not workflows_dir.is_dir():
            self.skipTest(".github/workflows is not present in this distribution")
        for (wf_name, job_name), min_minutes in _SERIAL_JOB_TIMEOUT_FLOORS.items():
            wf_path = workflows_dir / wf_name
            self.assertTrue(wf_path.is_file(), f"Missing workflow file: {wf_name}")
            timeout = _extract_job_timeout_minutes(
                wf_path.read_text(encoding="utf-8"), job_name
            )
            self.assertIsNotNone(
                timeout, f"Missing timeout-minutes on {wf_name}:{job_name}"
            )
            assert timeout is not None
            self.assertGreaterEqual(
                timeout,
                min_minutes,
                f"{wf_name}:{job_name} timeout-minutes={timeout} < floor {min_minutes}",
            )

        # Negative probe: verify parser detects a regressed 20-minute timeout.
        sample_wf = (
            "jobs:\n  test-cpu:\n    runs-on: ubuntu-24.04\n    timeout-minutes: 20\n"
        )
        self.assertEqual(_extract_job_timeout_minutes(sample_wf, "test-cpu"), 20)

    def test_public_all_exports_resolve_and_are_documented_in_sphinx(self) -> None:
        """Every public flow_matching subpackage __all__ export must be bound in __init__.py and documented in Sphinx."""
        docs_source = _REPO_ROOT / "docs" / "source"
        rst_text = (
            "\n".join(
                p.read_text(encoding="utf-8") for p in sorted(docs_source.glob("*.rst"))
            )
            if docs_source.is_dir()
            else None
        )
        for pkg_name in _PUBLIC_SUBPACKAGES:
            init_path = _REPO_ROOT / pathlib.Path(*pkg_name.split(".")) / "__init__.py"
            self.assertTrue(init_path.is_file(), f"Missing {init_path}")
            tree = ast.parse(
                init_path.read_text(encoding="utf-8"), filename=str(init_path)
            )
            exports: Optional[Sequence[str]] = None
            bound_names: Set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        bound_names.add(alias.asname or alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        bound_names.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    bound_names.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            bound_names.add(target.id)
                            if target.id == "__all__":
                                raw = ast.literal_eval(node.value)
                                self.assertIsInstance(
                                    raw,
                                    (list, tuple),
                                    f"{pkg_name}.__all__ must be a list or tuple",
                                )
                                exports = raw
                elif (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.value is not None
                ):
                    bound_names.add(node.target.id)
                    if node.target.id == "__all__":
                        raw = ast.literal_eval(node.value)
                        self.assertIsInstance(
                            raw,
                            (list, tuple),
                            f"{pkg_name}.__all__ must be a list or tuple",
                        )
                        exports = raw

            self.assertIsNotNone(exports, f"{pkg_name} must define __all__")
            if exports is None:
                continue
            self.assertGreater(len(exports), 0, f"{pkg_name}.__all__ must be non-empty")
            self.assertEqual(
                len(exports),
                len(set(exports)),
                f"{pkg_name}.__all__ contains duplicate symbols",
            )
            for sym in exports:
                self.assertIn(
                    sym,
                    bound_names,
                    f"{pkg_name}.__all__ declares unbound symbol {sym!r}",
                )
                if rst_text is not None:
                    self.assertIn(
                        sym,
                        rst_text,
                        f"Public export {pkg_name}.{sym} is undocumented in docs/source/*.rst",
                    )


if __name__ == "__main__":
    unittest.main()
