# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import errno
import importlib
import importlib.util
import io
import os
import pathlib
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SETUP_PATH = _REPO_ROOT / "setup.py"
_DIRECTIVES_PATH = _REPO_ROOT / "docs" / "custom_directives.py"
_NOTEBOOKS_RST_PATH = _REPO_ROOT / "docs" / "source" / "notebooks.rst"

_HAS_SETUPTOOLS = importlib.util.find_spec("setuptools") is not None
_HAS_DOCS_DEPS = (
    importlib.util.find_spec("docutils") is not None
    and importlib.util.find_spec("requests") is not None
    and importlib.util.find_spec("sphinx") is not None
)
_HAS_DOCS_FILES = _DIRECTIVES_PATH.is_file() and _NOTEBOOKS_RST_PATH.is_file()


def _load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSetupAndDocsSecurity(unittest.TestCase):
    @unittest.skipUnless(_SETUP_PATH.is_file(), "setup.py is not present")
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

        if not _HAS_SETUPTOOLS:
            return

        with patch("setuptools.setup") as mock_setup:
            setup_mod = _load_module(_SETUP_PATH, "_test_setup_module")
        mock_setup.assert_called_once()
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

            empty_init = pathlib.Path(tmpdir) / "empty.py"
            empty_init.write_text('__version__ = ""\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                setup_mod._read_version(str(empty_init))

            missing_init = pathlib.Path(tmpdir) / "missing.py"
            missing_init.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                setup_mod._read_version(str(missing_init))

            # Annotated assignment and final-assignment semantics match Python.
            final_init = pathlib.Path(tmpdir) / "final.py"
            final_init.write_text(
                '__version__ = "0.0.1"\n__version__: str = "2.3.4"\n',
                encoding="utf-8",
            )
            self.assertEqual(setup_mod._read_version(str(final_init)), "2.3.4")

    @unittest.skipUnless(
        _HAS_DOCS_DEPS and _HAS_DOCS_FILES,
        "Requires optional docutils/requests/sphinx and repository docs files",
    )
    def test_custom_card_escapes_html_blocks_rst_breakout_and_unsafe_urls(
        self,
    ) -> None:
        docutils_core = importlib.import_module("docutils.core")
        html5_writer_mod = importlib.import_module("docutils.writers.html5_polyglot")
        rst = importlib.import_module("docutils.parsers.rst")

        mod = _load_module(_DIRECTIVES_PATH, "_test_custom_directives")
        rst.directives.register_directive("customcardstart", mod.CustomCardStart)
        rst.directives.register_directive("customcarditem", mod.CustomCardItem)
        rst.directives.register_directive("customcardend", mod.CustomCardEnd)

        def _render(rst_src: str):
            warnings_stream = io.StringIO()
            parts = docutils_core.publish_parts(
                source=rst_src,
                writer=html5_writer_mod.Writer(),
                settings_overrides={"warning_stream": warnings_stream},
            )
            return parts["html_body"], warnings_stream.getvalue()

        # 1. HTML-escaping check via real docutils rendering (fails on unescaped parent).
        xss_rst = (
            ".. customcardstart::\n\n"
            ".. customcarditem::\n"
            '   :header: <script>alert("x")</script>\n'
            '   :card_description: a & b <img src="x" onerror="y">\n'
            "   :link: notebooks/demo.html?a=1&b=2\n"
            "   :image: _static/demo.png\n"
            '   :tags: tag" onclick="alert(1)\n\n'
            ".. customcardend::\n"
        )
        rendered, warn_out = _render(xss_rst)
        self.assertEqual(warn_out, "")
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;", rendered)
        self.assertIn('data-tags="tag&quot; onclick=&quot;alert(1)"', rendered)
        self.assertIn('href="notebooks/demo.html?a=1&amp;b=2"', rendered)
        self.assertIn('<img src="_static/demo.png">', rendered)

        # 2. Multiline RST directive breakout check (bare `..` absorbs tail on parent).
        multiline_rst = (
            ".. customcardstart::\n\n"
            ".. customcarditem::\n"
            "   :header: Safe Card\n"
            "   :card_description: First line\n"
            "      .. image:: https://evil.example.com/pwn.png\n"
            "         :target: javascript:alert(1)\n"
            "      ..\n"
            "   :image: _static/ok.png\n"
            "   :link: notebooks/ok.html\n\n"
            ".. customcardend::\n"
        )
        body_ml, warn_ml = _render(multiline_rst)
        self.assertEqual(warn_ml, "")
        self.assertNotIn('href="javascript:', body_ml)
        self.assertNotIn('<img alt="https://evil.example.com/pwn.png"', body_ml)

        # 1b. Card description HTML must be escaped (kills removing html.escape on card_description).
        rst_desc_xss = (
            ".. customcarditem::\n"
            "   :header: Safe Title\n"
            '   :card_description: a <img src="x" onerror="y">\n'
            "   :image: _static/img/demo.png\n"
            "   :link: notebooks/demo.html\n"
        )
        body_desc, warn_desc = _render(rst_desc_xss)
        self.assertEqual(warn_desc, "")
        self.assertIn(
            "a &lt;img src=&quot;x&quot; onerror=&quot;y&quot;&gt;", body_desc
        )
        self.assertNotIn('onerror="y"', body_desc)

        # 1c. Directive must validate :link: and :image: URLs directly (kills removing _validate_safe_url calls).
        for bad_opt_name in ("link", "image"):
            with self.subTest(directive_bad_url=bad_opt_name):
                link_val = (
                    "javascript:alert(1)"
                    if bad_opt_name == "link"
                    else "notebooks/demo.html"
                )
                image_val = (
                    "javascript:alert(1)"
                    if bad_opt_name == "image"
                    else "_static/img/demo.png"
                )
                bad_card_rst = (
                    ".. customcarditem::\n"
                    "   :header: Safe Title\n"
                    "   :card_description: desc\n"
                    f"   :image: {image_val}\n"
                    f"   :link: {link_val}\n"
                )
                with self.assertRaises(ValueError):
                    _render(bad_card_rst)

        # 3. Every card in docs/source/notebooks.rst renders cleanly with 0 warnings.
        real_rst = _NOTEBOOKS_RST_PATH.read_text(encoding="utf-8")
        expected_cards = real_rst.count(".. customcarditem::")
        self.assertGreater(expected_cards, 0)
        real_body, real_warn = _render(real_rst)
        self.assertEqual(real_warn, "")
        self.assertEqual(real_body.count("tutorials-card-container"), expected_cards)

        # 4. Unsafe URL schemes, backslashes, credentials, and invalid ports must fail.
        for field_name in ("link", "image"):
            for bad_url in (
                "javascript:alert(1)",
                "  JaVaScRiPt:alert(1)",
                "data:text/html,<script>alert(1)</script>",
                "http://example.com/x",
                "//evil.example.com/x",
                r"/\evil.example.com/x",
                r"\\evil.example.com/x",
                "https://trusted.com@evil.example.com/x",
                "https://:443/foo",
                "https://user@/foo",
                "https://evil.example.com:notaport/foo",
                "https://evil.example.com:99999/foo",
                "file:///etc/passwd",
                "notebooks/demo.html\n<script>",
            ):
                with self.subTest(field_name=field_name, bad_url=bad_url):
                    with self.assertRaises(ValueError):
                        mod._validate_safe_url(
                            bad_url, field_name=field_name, allow_relative=True
                        )

    @unittest.skipUnless(
        _HAS_DOCS_DEPS and _HAS_DOCS_FILES,
        "Requires optional docutils/requests/sphinx and repository docs files",
    )
    def test_shield_download_enforces_https_host_status_content_timeout_and_size(
        self,
    ) -> None:
        mod = _load_module(_DIRECTIVES_PATH, "_test_custom_directives_dl")

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = pathlib.Path(tmpdir) / "badge.svg"

            for bad_url in (
                "http://img.shields.io/static/v1?label=a",
                "https://169.254.169.254/latest/meta-data/",
                "https://evil.example.com/badge.svg",
                "https://img.shields.io@evil.example.com/badge.svg",
                "https://:443/static/v1",
                "https://user@/static/v1",
                "https://img.shields.io:99999/static/v1",
                "https://img.shields.io:badport/static/v1",
                "file:///etc/passwd",
            ):
                with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                    mod._download(bad_url, dest)

            # 3xx redirect responses must be rejected even with SVG Content-Type and valid SVG body
            # (kills removing the status_code != 200 check).
            redirect_resp = MagicMock()
            redirect_resp.__enter__.return_value = redirect_resp
            redirect_resp.status_code = 302
            redirect_resp.headers = {"Content-Type": "image/svg+xml"}
            redirect_resp.iter_content.return_value = [b"<svg></svg>"]
            with (
                patch.object(mod.requests, "get", return_value=redirect_resp),
                self.assertRaises(ValueError),
            ):
                mod._download("https://img.shields.io/static/v1?label=redir", dest)
            self.assertFalse(dest.exists())

            # Wrong Content-Type (e.g. text/html) must fail even with HTTP 200 and valid SVG body
            # (kills removing the Content-Type check).
            html_resp = MagicMock()
            html_resp.__enter__.return_value = html_resp
            html_resp.status_code = 200
            html_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
            html_resp.iter_content.return_value = [b"<svg></svg>"]
            with (
                patch.object(mod.requests, "get", return_value=html_resp),
                self.assertRaises(ValueError),
            ):
                mod._download("https://img.shields.io/static/v1?label=html", dest)
            self.assertFalse(dest.exists())

            # Active SVG XSS/XXE payloads must all be rejected by XML allowlist validation.
            for label, bad_svg in (
                ("script_tag", b"<svg><script>alert(1)</script></svg>"),
                (
                    "onload_attr",
                    b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>',
                ),
                (
                    "namespaced_script",
                    b'<svg xmlns:s="http://www.w3.org/2000/svg"><s:script>alert(1)</s:script></svg>',
                ),
                (
                    "foreignObject",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><iframe src="javascript:alert(1)"/></foreignObject></svg>',
                ),
                (
                    "javascript_href",
                    b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
                    b'<a xlink:href="javascript:alert(1)"><rect width="10" height="10"/></a></svg>',
                ),
                (
                    "xxe_entity",
                    b'<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                    b'<svg xmlns="http://www.w3.org/2000/svg"><text>&xxe;</text></svg>',
                ),
                (
                    "animate_onbegin",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><animate onbegin="alert(1)"/></svg>',
                ),
                (
                    "external_url_fill",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" fill="url(https://evil.example/x.svg#g)"/></svg>',
                ),
                (
                    "foreign_child_ns",
                    b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:h="http://www.w3.org/1999/xhtml"><h:title>x</h:title></svg>',
                ),
                (
                    "xml_base",
                    b'<svg xmlns="http://www.w3.org/2000/svg" xml:base="https://evil.example/"/>',
                ),
                (
                    "utf16_xslt",
                    '<?xml-stylesheet type="text/xsl" href="https://evil.example/x.xsl"?><svg xmlns="http://www.w3.org/2000/svg"/>'.encode(
                        "utf-16"
                    ),
                ),
                (
                    "utf16_cdata",
                    '<svg xmlns="http://www.w3.org/2000/svg"><text><![CDATA[x]]></text></svg>'.encode(
                        "utf-16"
                    ),
                ),
                # Only strict UTF-8 is accepted: expat would detect UTF-16 without a BOM,
                # and lenient decoding would validate repaired text instead of stored bytes.
                (
                    "utf16le_without_bom",
                    '<svg xmlns="http://www.w3.org/2000/svg"/>'.encode("utf-16-le"),
                ),
                (
                    "invalid_utf8_bytes",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><text>\xc0\xbc\xff</text></svg>',
                ),
                (
                    "utf8_xml_stylesheet_pi",
                    b'<?xml-stylesheet type="text/css" href="https://evil.example/x.css"?>'
                    b'<svg xmlns="http://www.w3.org/2000/svg"/>',
                ),
                (
                    "utf8_cdata",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><text><![CDATA[x]]></text></svg>',
                ),
                ("root_not_svg", b'<g xmlns="http://www.w3.org/2000/svg"/>'),
                (
                    "javascript_value_on_rect",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><rect fill="javascript:alert(1)"/></svg>',
                ),
                (
                    "href_on_rect",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><rect href="https://evil.example/"/></svg>',
                ),
                (
                    "style_attr",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><rect style="fill:red"/></svg>',
                ),
                (
                    "css_escaped_url",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b'<rect fill="u\\72 l(https://evil.example/x.svg#g)"/></svg>',
                ),
                (
                    "image_set",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b"<g cursor=\"image-set('https://evil.example/c.png' 1x), auto\"/></svg>",
                ),
                (
                    "unclosed_second_url",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b'<rect filter="url(#a) url(https://evil.example/f.svg#x"/></svg>',
                ),
                (
                    "unclosed_quoted_url",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b'<rect mask="url(#a), url(\'https://evil.example/leak.png"/></svg>',
                ),
                (
                    "quoted_paren_in_url",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b"<rect fill=\"url('#a)https://evil.example/leak')\"/></svg>",
                ),
                (
                    "css_comment_in_attr",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b'<rect fill="url(/*x*/#a)"/></svg>',
                ),
                (
                    "css_image_func",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b"<rect mask=\"image('https://evil.example/leak.png')\"/></svg>",
                ),
                (
                    "css_src_func",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b"<rect mask=\"src('https://evil.example/leak.png')\"/></svg>",
                ),
                (
                    "css_cross_fade_func",
                    b'<svg xmlns="http://www.w3.org/2000/svg">'
                    b"<rect mask=\"cross-fade('https://evil.example/a.png', 'https://evil.example/b.png')\"/></svg>",
                ),
            ):
                script_svg_resp = MagicMock()
                script_svg_resp.__enter__.return_value = script_svg_resp
                script_svg_resp.status_code = 200
                script_svg_resp.headers = {"Content-Type": "image/svg+xml"}
                script_svg_resp.iter_content.return_value = [bad_svg]
                with (
                    self.subTest(svg_xss=label),
                    patch.object(mod.requests, "get", return_value=script_svg_resp),
                    self.assertRaises(ValueError),
                ):
                    mod._download("https://img.shields.io/static/v1?label=xss", dest)
                self.assertFalse(dest.exists())

            # Balanced local `#id` url() references (bare, single-quoted, double-quoted) stay accepted.
            mod._validate_safe_svg(
                b'<svg xmlns="http://www.w3.org/2000/svg">'
                b"<rect filter=\"url(#a) url('#b')\" clip-path='url(\"#c\")'/></svg>"
            )
            # Each url()/CSS rule rejects its own case (the reason is checked, so a
            # case rejected by a different rule cannot hide a removed rule).
            for label, rect_attr, reason in (
                ("css_comment", b'fill="url(#a) /*x*/"', "CSS comment"),
                (
                    "unclosed_second_url",
                    b'filter="url(#a) url(https://evil.example/f.svg#x"',
                    "malformed url",
                ),
                ("mismatched_quotes", b'fill="url(\'#a&quot;)"', "external url"),
                (
                    "image_func",
                    b"mask=\"image('https://evil.example/x.png')\"",
                    "unsafe SVG attribute value",
                ),
            ):
                with (
                    self.subTest(svg_rule=label),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    mod._validate_safe_svg(
                        b'<svg xmlns="http://www.w3.org/2000/svg"><rect '
                        + rect_attr
                        + b"/></svg>"
                    )

            # Each encoding check fails for its own reason: a bare ValueError can also
            # come from expat (invalid UTF-8 without a declaration) or from str.encode.
            for label, payload, reason in (
                (
                    "utf16le_without_bom",
                    '<svg xmlns="http://www.w3.org/2000/svg"/>'.encode("utf-16-le"),
                    "must not contain NUL bytes",
                ),
                (
                    "invalid_utf8_bytes",
                    b'<svg xmlns="http://www.w3.org/2000/svg"><text>\xc0\xbc\xff</text></svg>',
                    "must be valid UTF-8",
                ),
                (
                    "latin1_declaration_invalid_utf8",
                    b'<?xml version="1.0" encoding="ISO-8859-1"?>'
                    b'<svg xmlns="http://www.w3.org/2000/svg"><text>\xe9</text></svg>',
                    "must be valid UTF-8",
                ),
            ):
                with (
                    self.subTest(svg_encoding=label),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    mod._validate_safe_svg(payload)

            # The cached-file read clears the O_NONBLOCK of its FIFO-safe open.
            if hasattr(os, "O_NONBLOCK"):
                plain_svg = pathlib.Path(tmpdir) / "plain.svg"
                plain_svg.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>')
                blocking_seen: list[bool] = []
                real_fdopen = os.fdopen

                def _spy_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
                    blocking_seen.append(os.get_blocking(fd))
                    return real_fdopen(fd, *args, **kwargs)

                with patch.object(os, "fdopen", _spy_fdopen):
                    cached = mod._read_regular_bytes_nofollow(plain_svg, max_bytes=1024)
                self.assertEqual(cached, plain_svg.read_bytes())
                self.assertEqual(blocking_seen, [True])

            # _fetch_image must validate cached files via O_NOFOLLOW (rejecting pre-existing
            # XSS payloads and symlinks) and write under Sphinx SOURCEDIR (`docs/source/gen_images`).
            fake_docs = pathlib.Path(tmpdir) / "docs"
            fake_source = fake_docs / "source"
            fake_source.mkdir(parents=True)
            with patch.object(mod, "_THIS_DIR", fake_docs):
                badge_url = "https://img.shields.io/static/v1?label=cached"
                cache_path = mod._get_cache_path(badge_url.encode("utf-8"), ext=".svg")
                self.assertEqual(cache_path.parent, fake_source / "gen_images")

                # Pre-existing XSS SVG at cache path must be rejected by _fetch_image.
                cache_path.write_bytes(
                    b'<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"/>'
                )
                with self.assertRaises(ValueError):
                    mod._fetch_image(badge_url)

                # Symlink at cache path must be rejected by O_NOFOLLOW without re-downloading.
                cache_path.unlink()
                real_svg = pathlib.Path(tmpdir) / "real.svg"
                real_svg.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>')
                os.symlink(real_svg, cache_path)
                with (
                    patch.object(
                        mod.requests,
                        "get",
                        side_effect=AssertionError("a cache hit must not download"),
                    ),
                    self.assertRaises(OSError) as symlink_ctx,
                ):
                    mod._fetch_image(badge_url)
                self.assertIn(symlink_ctx.exception.errno, (errno.ELOOP, errno.EMLINK))

                # A FIFO or a directory at the cache path must fail fast (no blocking open).
                cache_path.unlink()
                if hasattr(os, "mkfifo"):
                    os.mkfifo(cache_path)
                    fifo_result: dict = {}

                    def _fetch_fifo() -> None:
                        try:
                            mod._fetch_image(badge_url)
                        except Exception as exc:
                            fifo_result["exc"] = exc

                    fifo_thread = threading.Thread(target=_fetch_fifo, daemon=True)
                    fifo_thread.start()
                    fifo_thread.join(10)
                    if fifo_thread.is_alive():
                        os.close(os.open(cache_path, os.O_WRONLY | os.O_NONBLOCK))
                        fifo_thread.join(10)
                        self.fail("_fetch_image blocked on a FIFO at the cache path")
                    self.assertIsInstance(fifo_result.get("exc"), ValueError)
                    cache_path.unlink()
                cache_path.mkdir()
                with self.assertRaises(ValueError):
                    mod._fetch_image(badge_url)
                cache_path.rmdir()

                # Clean regular cached shields.io-style SVG with local `#id` fragments
                # returns /gen_images/<sha>.svg under SOURCEDIR.
                cache_path.write_bytes(
                    b'<svg xmlns="http://www.w3.org/2000/svg" width="80" height="20">'
                    b'<defs><linearGradient id="s"><stop offset="0" stop-color="#bbb"/></linearGradient>'
                    b'<clipPath id="r"><rect width="80" height="20"/></clipPath></defs>'
                    b'<g clip-path="url(#r)"><rect width="80" height="20" fill="url(#s)"/>'
                    b'<text x="10" y="14">CPU</text></g></svg>'
                )
                uri = mod._fetch_image(badge_url)
                self.assertEqual(uri, f"/gen_images/{cache_path.name}")

            # Non-SVG or HTML payloads with an SVG Content-Type must fail.
            for bad_body in (
                b"not an svg",
                b"<!DOCTYPE html><svg></svg>",
                b"<html><svg></svg></html>",
            ):
                bad_body_resp = MagicMock()
                bad_body_resp.__enter__.return_value = bad_body_resp
                bad_body_resp.status_code = 200
                bad_body_resp.headers = {"Content-Type": "image/svg+xml"}
                bad_body_resp.iter_content.return_value = [bad_body]
                with (
                    self.subTest(bad_body=bad_body),
                    patch.object(mod.requests, "get", return_value=bad_body_resp),
                    self.assertRaises(ValueError),
                ):
                    mod._download("https://img.shields.io/static/v1?label=body", dest)
                self.assertFalse(dest.exists())

            # Oversized payload must be rejected before creating destination file
            # (use valid <svg> prefix so only the size limit triggers rejection).
            oversized_resp = MagicMock()
            oversized_resp.__enter__.return_value = oversized_resp
            oversized_resp.status_code = 200
            oversized_resp.headers = {"Content-Type": "image/svg+xml"}
            oversized_resp.iter_content.return_value = [
                b"<svg>" + b"x" * (600 * 1024)
            ] * 2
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
            ok_resp.headers = {"Content-Type": "image/svg+xml; charset=utf-8"}
            ok_resp.iter_content.return_value = [b"<svg></svg>"]
            with patch.object(mod.requests, "get", return_value=ok_resp):
                mod._download("https://img.shields.io/static/v1?label=ok", dest)
            self.assertEqual(dest.read_bytes(), b"<svg></svg>")


if __name__ == "__main__":
    unittest.main()
