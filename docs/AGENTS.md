# AGENTS.md — `docs/`

Guide for building and updating the Sphinx documentation site (`https://facebookresearch.github.io/flow_matching/`).

## Files & Structure

- `docs/Makefile` — `links` target creates symlinks under `docs/source/notebooks/` and `docs/source/_images/teaser.png`, then delegates to `sphinx-build`.
- `docs/deps.yml` — Sphinx dependencies (`pandoc`, `ipython`, `requests`, `sphinx`, `sphinxcontrib-katex`, `nbsphinx`, `sphinxcontrib.bibtex`, `pydata-sphinx-theme`); CI docs builds also install `coverage`, `coverage-badge`, and `setuptools<81`.
- `docs/source/conf.py` — Sphinx config (`pydata_sphinx_theme`, `autodoc`, `autosummary`, `napoleon`, `katex`, `nbsphinx`, `bibtex`, and `custom_directives`).
- `docs/source/_templates/` — `classtemplate.rst` (`.. autoclass::` with `:special-members: __call__`), `inheritedclasstemplate.rst` (`.. autoclass::` with `:inherited-members: Module, ABC` and `:special-members: __call__` for classes whose inherited public methods must render, such as `Manifold` subclasses, `CondOTProbPath`, `CondOTScheduler`, and `PolynomialConvexScheduler`), and `functiontemplate.rst` (`.. autofunction::`).
- `docs/source/user_guide.rst` — Conceptual guide and minimal examples for continuous, discrete, and Riemannian Flow Matching plus solver/loss contracts.
- `docs/source/modules.rst` — Top-level API reference toctree listing:
  - `flow_matching.loss.rst`
  - `flow_matching.path.rst`
  - `flow_matching.path.scheduler.rst`
  - `flow_matching.solver.rst`
  - `flow_matching.utils.rst`
  - `flow_matching.utils.model_wrapper.rst`
  - `flow_matching.utils.manifolds.rst`
- `docs/source/notebooks.rst` & `docs/source/dummy.rst` — Card gallery and orphan toctree for rendered example notebooks.
- `docs/source/refs.bib` & `docs/source/references.rst` — BibTeX papers page.

## Build Command

```bash
cd docs
SPHINXOPTS="-W --keep-going" PYTHONPATH=../:. make html
```

## Rules for Documentation Edits

1. **Sync API `.rst` files with `flow_matching/`:** When adding a public class or function to `flow_matching/`, add it to the appropriate `docs/source/flow_matching.*.rst` `.. autosummary::` block (and `modules.rst` if adding a new module). Use `classtemplate.rst` for classes, `inheritedclasstemplate.rst` for classes whose inherited public methods must render (such as `Manifold` subclasses and `CondOTProbPath`), and `functiontemplate.rst` for functions (such as `geodesic` and `flow_matching.utils` helpers).
2. **Keep Google-style docstrings clean:** CI runs `pydoclint --style=google flow_matching` in the lint job. The docs build runs independently, but deployment requires all `ci.yaml` jobs to pass. Match `Args`, `Returns`, and `Raises` exactly to function signatures and type hints.
3. **Do not commit generated artifacts or symlinks:** `docs/build/`, `docs/source/generated/`, `docs/source/notebooks/`, and `docs/source/_images/teaser.png` are generated during build.
4. **GitHub Pages deployment is CI-only:** `.github/workflows/ci.yaml` (`deploy-docs`) handles `gh-pages` deployment automatically on `main`.
