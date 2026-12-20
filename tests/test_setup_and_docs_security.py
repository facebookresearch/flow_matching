# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import importlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SETUP_PATH = _REPO_ROOT / "setup.py"
_DIRECTIVES_PATH = _REPO_ROOT / "docs" / "custom_directives.py"

_HAS_DOCS_DEPS = (
    importlib.util.find_spec("docutils") is not None
    and importlib.util.find_spec("requests") is not None
    and importlib.util.find_spec("sphinx") is not None
)


def _load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSetupAndDocsSecurity(unittest.TestCase):
    def test_setup_py_has_no_exec_or_eval_and_reads_version_safely(self) -> None:
        source = _SETUP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(_SETUP_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(
                    node.func.id,
                    {"exec", "eval"},
                    f"setup.py must not call {node.func.id}()",
                )

        setup_mod = _load_module(_SETUP_PATH, "_test_setup_module")
        self.assertRegex(setup_mod.VERSION, r"^\d+\.\d+\.\d+")

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_init = pathlib.Path(tmpdir) / "__init__.py"
            bad_init.write_text(
                '__version__ = __import__("os").getcwd()\n', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                setup_mod._read_version(str(bad_init))

            non_str_init = pathlib.Path(tmpdir) / "non_str.py"
            non_str_init.write_text("__version__ = 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                setup_mod._read_version(str(non_str_init))

            missing_init = pathlib.Path(tmpdir) / "missing.py"
            missing_init.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                setup_mod._read_version(str(missing_init))

    @unittest.skipUnless(
        _HAS_DOCS_DEPS, "Requires optional docutils, requests, and sphinx"
    )
    def test_custom_card_escapes_html_blocks_rst_breakout_and_unsafe_urls(
        self,
    ) -> None:
        docutils_core = importlib.import_module("docutils.core")
        rst = importlib.import_module("docutils.parsers.rst")

        mod = _load_module(_DIRECTIVES_PATH, "_test_custom_directives")
        item = object.__new__(mod.CustomCardItem)
        item.options = {
            "header": '<script>alert("x")</script>',
            "card_description": 'a & b <img src="x" onerror="y">',
            "link": "notebooks/demo.html?a=1&b=2",
            "image": "_static/demo.png",
            "tags": 'tag" onclick="alert(1)',
        }
        result_nodes = item.run()
        self.assertEqual(len(result_nodes), 1)
        rendered = result_nodes[0].astext()
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;", rendered)
        self.assertIn('data-tags="tag&quot; onclick=&quot;alert(1)"', rendered)
        self.assertIn('href="notebooks/demo.html?a=1&amp;b=2"', rendered)
        self.assertIn('<img src="_static/demo.png">', rendered)

        # Multiline card_description must NOT break out into reStructuredText directives.
        rst.directives.register_directive("customcardstart", mod.CustomCardStart)
        rst.directives.register_directive("customcarditem", mod.CustomCardItem)
        rst.directives.register_directive("customcardend", mod.CustomCardEnd)
        multiline_rst = (
            ".. customcardstart::\n\n"
            ".. customcarditem::\n"
            "   :header: Safe Card\n"
            "   :card_description: First line\n"
            "      .. image:: https://evil.example.com/pwn.png\n"
            "         :target: javascript:alert(1)\n"
            "   :image: _static/ok.png\n"
            "   :link: notebooks/ok.html\n\n"
            ".. customcardend::\n"
        )
        warnings_stream = io.StringIO()
        parts = docutils_core.publish_parts(
            source=multiline_rst,
            writer_name="html5",
            settings_overrides={"warning_stream": warnings_stream},
        )
        self.assertEqual(warnings_stream.getvalue(), "")
        self.assertNotIn('href="javascript:', parts["html_body"])
        self.assertNotIn(
            "evil.example.com/pwn.png", parts["html_body"].split("First line")[0]
        )
        self.assertNotIn(
            '<img alt="https://evil.example.com/pwn.png"', parts["html_body"]
        )

        # All 7 real cards in docs/source/notebooks.rst render cleanly with 0 warnings.
        real_rst = (_REPO_ROOT / "docs" / "source" / "notebooks.rst").read_text(
            encoding="utf-8"
        )
        real_warnings = io.StringIO()
        real_parts = docutils_core.publish_parts(
            source=real_rst,
            writer_name="html5",
            settings_overrides={"warning_stream": real_warnings},
        )
        self.assertEqual(real_warnings.getvalue(), "")
        self.assertEqual(real_parts["html_body"].count("tutorials-card-container"), 7)

        for field_name in ("link", "image"):
            for bad_url in (
                "javascript:alert(1)",
                "  JaVaScRiPt:alert(1)",
                "data:text/html,<script>alert(1)</script>",
                "http://example.com/x",
                "//evil.example.com/x",
                r"/\evil.example.com/x",
                r"\\evil.example.com/x",
                "https://:443/foo",
                "https://user@/foo",
                "file:///etc/passwd",
                "notebooks/demo.html\n<script>",
            ):
                with self.subTest(field_name=field_name, bad_url=bad_url):
                    bad_item = object.__new__(mod.CustomCardItem)
                    bad_item.options = {
                        "header": "Safe",
                        "card_description": "Safe desc",
                        "link": "notebooks/ok.html",
                        "image": "_static/ok.png",
                    }
                    bad_item.options[field_name] = bad_url
                    with self.assertRaises(ValueError):
                        bad_item.run()

    @unittest.skipUnless(
        _HAS_DOCS_DEPS, "Requires optional docutils, requests, and sphinx"
    )
    def test_shield_download_enforces_https_host_status_timeout_and_size_limit(
        self,
    ) -> None:
        mod = _load_module(_DIRECTIVES_PATH, "_test_custom_directives_dl")

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = pathlib.Path(tmpdir) / "badge.svg"

            for bad_url in (
                "http://img.shields.io/static/v1?label=a",
                "https://169.254.169.254/latest/meta-data/",
                "https://evil.example.com/badge.svg",
                "https://:443/static/v1",
                "https://user@/static/v1",
                "file:///etc/passwd",
            ):
                with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                    mod._download(bad_url, dest)

            # 3xx redirect responses must be rejected and never cached as an SVG file.
            redirect_resp = MagicMock()
            redirect_resp.__enter__.return_value = redirect_resp
            redirect_resp.status_code = 302
            redirect_resp.iter_content.return_value = [b"<html>302 Found</html>"]
            with (
                patch.object(mod.requests, "get", return_value=redirect_resp),
                self.assertRaises(ValueError),
            ):
                mod._download("https://img.shields.io/static/v1?label=redir", dest)
            self.assertFalse(dest.exists())

            # Oversized payload must be rejected before creating destination file.
            oversized_resp = MagicMock()
            oversized_resp.__enter__.return_value = oversized_resp
            oversized_resp.status_code = 200
            oversized_resp.iter_content.return_value = [b"x" * (600 * 1024)] * 2
            with (
                patch.object(mod.requests, "get", return_value=oversized_resp) as mget,
                self.assertRaises(ValueError),
            ):
                mod._download("https://img.shields.io/static/v1?label=ok", dest)
            self.assertFalse(dest.exists())
            _, kwargs = mget.call_args
            self.assertEqual(kwargs["timeout"], mod._DOWNLOAD_TIMEOUT_SECONDS)
            self.assertFalse(kwargs["allow_redirects"])
            self.assertTrue(kwargs["stream"])

            # Valid small HTTP 200 SVG writes atomically.
            ok_resp = MagicMock()
            ok_resp.__enter__.return_value = ok_resp
            ok_resp.status_code = 200
            ok_resp.iter_content.return_value = [b"<svg/>"]
            with patch.object(mod.requests, "get", return_value=ok_resp):
                mod._download("https://img.shields.io/static/v1?label=ok", dest)
            self.assertEqual(dest.read_bytes(), b"<svg/>")


if __name__ == "__main__":
    unittest.main()
