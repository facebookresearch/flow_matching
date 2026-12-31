# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from typing import Any, Dict

if __package__:
    from ._example_test_utils import (
        dummy_hf_stubs,
        IMAGE_DIR,
        scoped_image_env,
        scoped_sys_path,
        scoped_text_env,
    )
else:
    from _example_test_utils import (  # type: ignore[import-not-found,no-redef]
        dummy_hf_stubs,
        IMAGE_DIR,
        scoped_image_env,
        scoped_sys_path,
        scoped_text_env,
    )

_MISSING = object()


def _is_under(path: Any, directory: str) -> bool:
    return isinstance(path, str) and os.path.abspath(path).startswith(
        os.path.abspath(directory) + os.sep
    )


class TestExampleTestUtils(unittest.TestCase):
    def _save(self, *names: str) -> Dict[str, Any]:
        saved: Dict[str, Any] = {n: sys.modules.get(n, _MISSING) for n in names}

        def _restore() -> None:
            for n, v in saved.items():
                if v is _MISSING:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = v

        self.addCleanup(_restore)
        return saved

    def test_stub_scope_preserves_blocked_none_entries_and_restores_modules(
        self,
    ) -> None:
        self._save("datasets", "transformers", "transformers.tokenization_utils")
        sys.modules["datasets"] = None  # type: ignore[assignment]
        sys.modules.pop("transformers", None)
        sys.modules.pop("transformers.tokenization_utils", None)
        stubs = dummy_hf_stubs()
        with scoped_text_env(stubs=stubs):
            self.assertIs(sys.modules["datasets"], stubs["datasets"])
            self.assertIs(sys.modules["transformers"], stubs["transformers"])
        self.assertIn("datasets", sys.modules)
        self.assertIsNone(sys.modules["datasets"])
        self.assertNotIn("transformers", sys.modules)
        self.assertNotIn("transformers.tokenization_utils", sys.modules)

    def _save_and_pop(self, *names: str) -> Dict[str, Any]:
        saved = self._save(*names)
        for name in names:
            sys.modules.pop(name, None)
        return saved

    def test_scope_restores_sys_path_and_removes_directory_modules(self) -> None:
        path_before = list(sys.path)
        alias = "_test_example_utils_alias_nn"
        names = (
            "models",
            "models.nn",
            "training",
            "training.edm_time_discretization",
            alias,
        )
        # Save and pop the target example names so a pre-cached unrelated regular
        # `training` or `models` package cannot shadow examples/image/ or retain a
        # leaked child attribute after this directory-only scope test.
        self._save_and_pop(*names)
        with scoped_sys_path(IMAGE_DIR):
            sys.path.append(os.path.join(IMAGE_DIR, "_not_a_real_dir"))
            try:
                nn_mod = importlib.import_module("models.nn")
                edm_mod = importlib.import_module("training.edm_time_discretization")
            except ImportError as exc:
                self.fail(f"examples/image modules not importable in scope: {exc}")
            self.assertTrue(_is_under(nn_mod.__file__, IMAGE_DIR))
            self.assertTrue(_is_under(edm_mod.__file__, IMAGE_DIR))
            spec = importlib.util.spec_from_file_location(
                alias, os.path.join(IMAGE_DIR, "models", "nn.py")
            )
            if spec is None or spec.loader is None:
                self.fail("could not build a module spec for models/nn.py")
            alias_mod = importlib.util.module_from_spec(spec)
            sys.modules[alias] = alias_mod
            spec.loader.exec_module(alias_mod)
        self.assertEqual(sys.path, path_before)
        for name in names:
            self.assertNotIn(name, sys.modules)

    def test_scope_replaces_stale_prefix_package_and_restores_it(self) -> None:
        nn_before = self._save("models", "models.nn")["models.nn"]
        stale = types.ModuleType("models")
        stale.__path__ = []  # type: ignore[attr-defined]
        sys.modules["models"] = stale
        with scoped_image_env():
            try:
                nn_mod = importlib.import_module("models.nn")
            except ImportError as exc:
                self.fail(f"stale 'models' package shadowed examples/image: {exc}")
            self.assertTrue(_is_under(nn_mod.__file__, IMAGE_DIR))
            self.assertIsNot(nn_mod, nn_before)
        self.assertIs(sys.modules.get("models"), stale)
        self.assertIs(sys.modules.get("models.nn", _MISSING), nn_before)

    def test_scope_rolls_back_when_the_entry_scan_raises(self) -> None:
        class _FailingPath:
            def __iter__(self) -> Any:
                raise ValueError("unreadable __path__")

        failing_name = "_test_example_utils_failing_path"
        self._save("models", failing_name)
        stale = types.ModuleType("models")
        stale.__path__ = []  # type: ignore[attr-defined]
        sys.modules["models"] = stale
        failing = types.ModuleType(failing_name)
        setattr(failing, "__path__", _FailingPath())
        sys.modules[failing_name] = failing  # scanned after `models`
        path_before = list(sys.path)
        with self.assertRaises(ValueError):
            with scoped_image_env():
                pass
        self.assertEqual(sys.path, path_before)
        self.assertIs(sys.modules.get("models"), stale)

    def test_scope_restores_state_when_exit_scan_raises(self) -> None:
        class _FailingPath:
            def __iter__(self) -> Any:
                raise ValueError("unreadable exit __path__")

        failing_name = "_test_example_utils_exit_failing_path"
        pkg_name = "_test_exit_scan_ns_parent"
        self._save_and_pop(
            "models",
            "models.nn",
            failing_name,
            pkg_name,
            f"{pkg_name}.other",
            f"{pkg_name}.inner",
        )
        with tempfile.TemporaryDirectory() as td:
            root_a = os.path.join(td, "a")
            root_b = os.path.join(td, "b")
            os.makedirs(os.path.join(root_a, pkg_name))
            os.makedirs(os.path.join(root_b, pkg_name))
            with open(
                os.path.join(root_a, pkg_name, "other.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write("VAL = 1\n")
            with open(
                os.path.join(root_b, pkg_name, "inner.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write("VAL = 2\n")
            saved_path = list(sys.path)
            sys.path.insert(0, root_a)
            try:
                other_mod = importlib.import_module(f"{pkg_name}.other")
                parent_before = sys.modules[pkg_name]
                sentinel = object()
                setattr(parent_before, "inner", sentinel)
                path_before = list(sys.path)
                # Insert the failing module BEFORE importing a prefix module and a
                # namespace-parent child so _restore() must continue scanning past it.
                with self.assertRaises(ValueError):
                    with scoped_sys_path(root_b, ("models",)):
                        failing = types.ModuleType(failing_name)
                        setattr(failing, "__path__", _FailingPath())
                        sys.modules[failing_name] = failing
                        sys.modules["models.nn"] = types.ModuleType("models.nn")
                        inner_mod = importlib.import_module(f"{pkg_name}.inner")
                        self.assertEqual(inner_mod.VAL, 2)
                self.assertEqual(sys.path, path_before)
                self.assertNotIn("models.nn", sys.modules)
                self.assertIs(sys.modules.get(pkg_name), parent_before)
                self.assertIs(sys.modules.get(f"{pkg_name}.other"), other_mod)
                self.assertNotIn(f"{pkg_name}.inner", sys.modules)
                self.assertIs(vars(parent_before).get("inner"), sentinel)
            finally:
                sys.path[:] = saved_path

    def test_exit_scan_does_not_drop_a_later_keyboard_interrupt(self) -> None:
        class _FailingPath:
            def __init__(self, exc: BaseException) -> None:
                self.exc = exc

            def __iter__(self) -> Any:
                raise self.exc

        first = "_test_example_utils_scan_error"
        second = "_test_example_utils_scan_interrupt"
        self._save_and_pop(first, second, "models", "models.nn")
        path_before = list(sys.path)
        try:
            with scoped_sys_path(IMAGE_DIR, ("models",)):
                # Scanned in insertion order: an error first, then an interrupt.
                for name, exc in (
                    (first, ValueError("unreadable __path__")),
                    (second, KeyboardInterrupt()),
                ):
                    mod = types.ModuleType(name)
                    setattr(mod, "__path__", _FailingPath(exc))
                    sys.modules[name] = mod
                sys.modules["models.nn"] = types.ModuleType("models.nn")
        except BaseException as exc:  # the interrupt must not escape this test
            raised: BaseException = exc
        else:
            self.fail("the exit scan swallowed both errors")
        self.assertIsInstance(raised, KeyboardInterrupt)
        self.assertEqual(sys.path, path_before)
        self.assertNotIn("models.nn", sys.modules)

    def test_exit_scan_error_does_not_replace_the_body_error(self) -> None:
        class _FailingPath:
            def __iter__(self) -> Any:
                raise ValueError("unreadable __path__")

        failing_name = "_test_example_utils_scan_error_after_body"
        self._save_and_pop(failing_name, "models", "models.nn")
        path_before = list(sys.path)
        try:
            with scoped_sys_path(IMAGE_DIR, ("models",)):
                failing = types.ModuleType(failing_name)
                setattr(failing, "__path__", _FailingPath())
                sys.modules[failing_name] = failing
                sys.modules["models.nn"] = types.ModuleType("models.nn")
                raise AssertionError("body failure")
        except AssertionError as exc:
            self.assertEqual(str(exc), "body failure")
            self.assertIsInstance(exc.__cause__, ValueError)
        except Exception as exc:
            self.fail(f"the exit scan error replaced the body error: {exc!r}")
        else:
            self.fail("the body error was swallowed")
        self.assertEqual(sys.path, path_before)
        self.assertNotIn("models.nn", sys.modules)

    def test_directory_scope_test_fixture_isolates_preloaded_regular_packages(
        self,
    ) -> None:
        # Simulate an unrelated regular `training` package already cached in sys.modules
        # (r5088931316) and run the actual directory-scope test method against it.
        names = (
            "models",
            "models.nn",
            "training",
            "training.other",
            "training.edm_time_discretization",
        )
        self._save(*names)
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "training")
            os.makedirs(pkg_dir)
            with open(
                os.path.join(pkg_dir, "__init__.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write("")
            with open(os.path.join(pkg_dir, "other.py"), "w", encoding="utf-8") as fh:
                fh.write("TAG = 'foreign'\n")
            with open(
                os.path.join(pkg_dir, "edm_time_discretization.py"),
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write("TAG = 'foreign_edm'\n")
            saved_path = list(sys.path)
            sys.path.insert(0, td)
            try:
                for k in names:
                    sys.modules.pop(k, None)
                foreign_other = importlib.import_module("training.other")
                foreign_pkg = sys.modules["training"]
            finally:
                sys.path[:] = saved_path

            sub_case = TestExampleTestUtils(
                "test_scope_restores_sys_path_and_removes_directory_modules"
            )
            res = unittest.TestResult()
            sub_case.run(res)
            self.assertTrue(
                res.wasSuccessful(),
                f"directory-scope test failed under foreign training pkg: "
                f"failures={res.failures} errors={res.errors}",
            )
            self.assertIs(sys.modules.get("training"), foreign_pkg)
            self.assertIs(sys.modules.get("training.other"), foreign_other)
            self.assertNotIn("training.edm_time_discretization", sys.modules)
            self.assertNotIn("edm_time_discretization", vars(foreign_pkg))

    def test_scope_does_not_trigger_lazy_module_loader(self) -> None:
        lazy_name = "_test_example_utils_lazy_probe"
        self._save(lazy_name)
        with tempfile.TemporaryDirectory() as td:
            marker = os.path.join(td, "executed.txt")
            src = os.path.join(td, f"{lazy_name}.py")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(
                    f"with open({marker!r}, 'w', encoding='utf-8') as f: f.write('ran')\n"
                )
            spec = importlib.util.spec_from_file_location(lazy_name, src)
            if spec is None or spec.loader is None:
                self.fail("could not build lazy module spec")
            spec.loader = importlib.util.LazyLoader(spec.loader)
            lazy_mod = importlib.util.module_from_spec(spec)
            sys.modules[lazy_name] = lazy_mod
            spec.loader.exec_module(lazy_mod)
            with scoped_image_env():
                pass
            self.assertFalse(
                os.path.exists(marker),
                "scoped_image_env triggered importlib.util.LazyLoader execution",
            )
            self.assertIs(sys.modules.get(lazy_name), lazy_mod)

    def test_scope_preserves_preexisting_unrelated_namespace_parent(self) -> None:
        for raise_in_body in (False, True):
            for with_sentinel in (False, True):
                with self.subTest(
                    raise_in_body=raise_in_body, with_sentinel=with_sentinel
                ):
                    self._check_namespace_parent(raise_in_body, with_sentinel)

    def _check_namespace_parent(self, raise_in_body: bool, with_sentinel: bool) -> None:
        pkg_name = f"_test_ns_parent_probe_{int(raise_in_body)}{int(with_sentinel)}"
        self._save(pkg_name, f"{pkg_name}.other", f"{pkg_name}.inner")
        with tempfile.TemporaryDirectory() as td:
            root_a = os.path.join(td, "a")
            root_b = os.path.join(td, "b")
            os.makedirs(os.path.join(root_a, pkg_name))
            os.makedirs(os.path.join(root_b, pkg_name))
            with open(
                os.path.join(root_a, pkg_name, "other.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write("VAL = 1\n")
            with open(
                os.path.join(root_b, pkg_name, "inner.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write("VAL = 2\n")
            saved_path = list(sys.path)
            sys.path.insert(0, root_a)
            try:
                other_mod = importlib.import_module(f"{pkg_name}.other")
                parent_before = sys.modules[pkg_name]
                sentinel = object()
                if with_sentinel:
                    setattr(parent_before, "inner", sentinel)
                try:
                    with scoped_sys_path(root_b):
                        inner_mod = importlib.import_module(f"{pkg_name}.inner")
                        self.assertEqual(inner_mod.VAL, 2)
                        if raise_in_body:
                            raise KeyError("scope body failure")
                except KeyError:
                    if not raise_in_body:
                        raise
                self.assertIs(sys.modules.get(pkg_name), parent_before)
                self.assertIs(sys.modules.get(f"{pkg_name}.other"), other_mod)
                self.assertNotIn(f"{pkg_name}.inner", sys.modules)
                # The import inside the scope bound `inner` on the preserved parent;
                # that binding must not outlive the scope.
                if with_sentinel:
                    self.assertIs(vars(parent_before).get("inner"), sentinel)
                else:
                    self.assertNotIn("inner", vars(parent_before))
            finally:
                sys.path[:] = saved_path


if __name__ == "__main__":
    unittest.main()
