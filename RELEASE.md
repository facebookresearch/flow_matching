# Release Instructions

1. Bump `__version__` in `flow_matching/__init__.py` and move the release notes from `[Unreleased]` to a dated version heading in `CHANGELOG.md`.

2. Install build and upload tools:

```bash
pip install build twine
```

3. Build the source distribution and wheel, then validate metadata:

```bash
rm -rf dist
python -m build
twine check dist/*
```

4. Configure PyPI credentials in `~/.pypirc`:

```ini
[pypi]
username = __token__
password = <token>
```

5. Upload the distributions:

```bash
twine upload dist/*
```
