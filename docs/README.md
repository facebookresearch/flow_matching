## How to build docs

Install `pandoc` and the Sphinx dependencies from `deps.yml`:

```bash
conda env update --file deps.yml
```

Build HTML locally (from inside `docs/`):

```bash
PYTHONPATH=../:. make html
```

To fail on any Sphinx warning:

```bash
SPHINXOPTS="-W --keep-going" PYTHONPATH=../:. make html
```

Start a local server to preview the built HTML:

```bash
cd build/html && python3 -m http.server 8000
```

To run the auto-reloading server (`pip install "fastapi[standard]"`):

```bash
make serve
```

## Adding to Papers

The References page lists relevant papers. Add a BibTeX entry to `source/refs.bib`; entries render in the order they appear in that file.

## Deploy

Documentation is automatically built and deployed to GitHub Pages (`gh-pages`) by `.github/workflows/ci.yaml` on pushes to `main` after all CI checks pass.
