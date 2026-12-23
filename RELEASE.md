# Release Instructions

1. Install build and upload tools:

```bash
pip install build twine
```

2. Build the source distribution and wheel, then validate metadata:

```bash
rm -rf dist
python -m build
twine check dist/*
```

3. Configure PyPI credentials in `~/.pypirc`:

```ini
[pypi]
username = __token__
password = <token>
```

4. Upload the distributions:

```bash
twine upload dist/*
```
