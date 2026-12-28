# AGENTS.md — `docs/`

Guide for building and updating the Sphinx documentation site (`https://facebookresearch.github.io/flow_matching/`).

## Files & Structure

- `docs/Makefile` — `links` target creates symlinks under `docs/source/notebooks/` and `docs/source/_images/teaser.png`, then delegates to `sphinx-build`.
- `docs/deps.yml` — Sphinx dependencies (`pandoc`, `ipython`, `requests`, `sphinx`, `sphinxcontrib-katex`, `nbsphinx`, `sphinxcontrib.bibtex`, `pydata-sphinx-theme`); CI docs builds also install `coverage`, `coverage-badge`, and `setuptools<81`.
- `docs/source/conf.py` — Sphinx config (`pydata_sphinx_theme`, `autodoc`, `autosummary`, `napoleon`, `katex` using `sphinxcontrib-katex`'s matching CDN CSS and bundled JS, `nbsphinx`, `bibtex`, and `custom_directives`; reads `version`/`release` safely via AST from `flow_matching/__init__.py`).
- `docs/custom_directives.py` — Hardened card/shield directives with strict XML SVG allowlist and cache directory `docs/source/gen_images/` (gitignored).
- `docs/source/_templates/` — `classtemplate.rst`, `inheritedclasstemplate.rst` (`:inherited-members: Module, ABC` and `:special-members: __call__` for `Manifold` subclasses, `CondOTProbPath`, `CondOTScheduler`, `PolynomialConvexScheduler`), and `functiontemplate.rst`.
- `docs/source/user_guide.rst` — Conceptual guide, runnable examples for continuous, discrete, and Riemannian Flow Matching, and solver/loss contracts.
- `docs/source/numerics_and_dtypes.rst` — Authoritative reference for model `t`-shapes, unified `preserve_time_dtype`/`widen_model_input` matrix, half-precision policy, endpoint `NaN`/backward-masking rules, ODE tolerance & Adams caveats, `torch.compile`/CUDA-graph tips, and measured trade-offs.
- `docs/source/migration_v2.rst` — `v1.x` to `v2.0` migration guide with runnable before/after examples.
- `docs/source/modules.rst` — Top-level API reference toctree (`flow_matching.loss`, `flow_matching.path`, `flow_matching.path.scheduler`, `flow_matching.solver`, `flow_matching.utils`, `flow_matching.utils.model_wrapper`, `flow_matching.utils.manifolds`).
- `docs/source/notebooks.rst` & `docs/source/dummy.rst` — Card gallery and orphan toctree for rendered example notebooks.
- `docs/source/refs.bib` & `docs/source/references.rst` — BibTeX references page.

## Build Command

```bash
cd docs
SPHINXOPTS="-W --keep-going" PYTHONPATH=../:. make html
```

## Rules for Documentation Edits

1. **Sync API `.rst` files with `flow_matching/`:** Add every new public class or function to the matching `docs/source/flow_matching.*.rst` `.. autosummary::` block (preserving existing live URLs such as `path_sample.PathSample`), and add a new module page to `modules.rst`. Use `classtemplate.rst` for classes, `inheritedclasstemplate.rst` for classes whose inherited public methods must render, and `functiontemplate.rst` for functions (a missing `:template:` falls back to the default autosummary template without a warning).
2. **Keep Google-style docstrings clean:** CI runs `pydoclint --style=google flow_matching`; match `Args`, `Returns`, and `Raises` exactly to signatures and type hints.
3. **Do not commit generated artifacts or symlinks:** `docs/build/`, `docs/source/generated/`, `docs/source/gen_images/`, `docs/source/notebooks/`, and `docs/source/_images/teaser.png` are generated during build.
4. **Keep `README.md` PyPI-safe:** Use only absolute `https://` URLs for links and images in `README.md`.
5. **GitHub Pages deployment is CI-only:** `.github/workflows/ci.yaml` (`deploy-docs`) handles `gh-pages` deployment automatically on `main`.
