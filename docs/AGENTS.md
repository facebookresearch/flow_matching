# AGENTS.md — `docs/`

Guide for building and updating the Sphinx documentation site (`https://facebookresearch.github.io/flow_matching/`).

## Files & Structure

- `docs/Makefile` — `links` target creates symlinks under `docs/source/notebooks/` and `docs/source/_images/teaser.png`, then delegates to `sphinx-build`.
- `docs/deps.yml` — Sphinx dependencies (`pandoc`, `sphinx`, `sphinxcontrib-katex`, `nbsphinx`, `sphinxcontrib.bibtex`, `pydata-sphinx-theme`).
- `docs/source/conf.py` — Sphinx config (`pydata_sphinx_theme`, `autodoc`, `autosummary`, `napoleon`, `katex`, `nbsphinx`, `bibtex`, and `custom_directives`).
- `docs/source/modules.rst` — Top-level API reference toctree listing:
  - `flow_matching.loss.rst`
  - `flow_matching.path.rst`
  - `flow_matching.path.scheduler.rst`
  - `flow_matching.solver.rst`
  - `flow_matching.utils.model_wrapper.rst`
  - `flow_matching.utils.manifolds.rst`
- `docs/source/notebooks.rst` & `docs/source/dummy.rst` — Card gallery and toctree for rendered example notebooks.
- `docs/source/refs.bib` & `docs/source/references.rst` — BibTeX papers page.

## Build Command

```bash
cd docs
PYTHONPATH=../:. make html
```

## Rules for Documentation Edits

1. **Sync API `.rst` files with `flow_matching/`:** When adding a public class or function to `flow_matching/`, add it to the appropriate `docs/source/flow_matching.*.rst` `.. autosummary::` block (and `modules.rst` if adding a new module). Note that functions (such as `geodesic`) should not use `classtemplate.rst` (`.. autoclass::`).
2. **Keep Google-style docstrings clean:** CI runs `pydoclint --style=google flow_matching` in the lint job. The docs build runs independently, but deployment requires both jobs to pass. Match `Args`, `Returns`, and `Raises` exactly to function signatures and type hints.
3. **Do not commit generated artifacts or symlinks:** `docs/build/`, `docs/source/generated/`, `docs/source/notebooks/`, and `docs/source/_images/teaser.png` are generated during build.
4. **Never run `docs/deploy.py` manually:** `.github/workflows/ci.yaml` handles `gh-pages` deployment automatically on `main`. (Note: `docs/deploy.py:13` contains a hardcoded remote URL and force-pushes `gh-pages`.)
