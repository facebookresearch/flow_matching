# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import ast
import os


def _read_package_version() -> str:
    init_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "..", "..", "flow_matching", "__init__.py"
        )
    )
    with open(init_path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=init_path)
    # Same rules as setup.py's _read_version: the last assignment wins (as at
    # import time) and a non-string value is an error.
    version = None
    for node in tree.body:
        value_node = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets
            ):
                value_node = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
            and node.value is not None
        ):
            value_node = node.value
        if value_node is not None:
            parsed = ast.literal_eval(value_node)
            if not isinstance(parsed, str) or not parsed.strip():
                raise ValueError(
                    f"__version__ must be a non-empty string literal, got {parsed!r}."
                )
            version = parsed
    if version is None:
        raise RuntimeError(f"Could not find __version__ assignment in {init_path}.")
    return version


project = "Flow Matching"
copyright = "2024-2026 Meta Platforms, Inc."
author = "FAIR"
release = _read_package_version()
version = release

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.katex",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["refs.bib"]
bibtex_default_style = "unsrt"

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static", "_images"]

# katex config (let sphinxcontrib-katex load matching CSS & bundled JS versions)
katex_js_path = "katex.min.js"
katex_autorender_path = "auto-render.min.js"
katex_inline = [r"\(", r"\)"]
katex_display = [r"\[", r"\]"]
katex_prerender = False
katex_options = ""

# autodoc config
autodoc_member_order = "bysource"
autosummary_generate = True  # Turn on sphinx.ext.autosummary

from custom_directives import (
    CustomCardEnd,
    CustomCardItem,
    CustomCardStart,
    SupportedDevices,
    SupportedProperties,
)

# Register custom directives

from docutils.parsers import rst

rst.directives.register_directive("devices", SupportedDevices)
rst.directives.register_directive("properties", SupportedProperties)
rst.directives.register_directive("customcardstart", CustomCardStart)
rst.directives.register_directive("customcarditem", CustomCardItem)
rst.directives.register_directive("customcardend", CustomCardEnd)


def setup(app):
    app.add_css_file("css/custom.css")  # may also be an URL
