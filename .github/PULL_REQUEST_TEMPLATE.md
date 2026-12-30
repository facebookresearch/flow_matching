## Summary

<!-- Describe what this pull request changes and why. Link related issues (e.g., Fixes #123). -->

## Type of change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Breaking change (behavior or API change affecting existing callers)
- [ ] Documentation / examples / tests / CI

## Testing & Verification

<!-- Describe how you tested the change (e.g., unit tests, analytic oracles, CUDA/compile checks, Sphinx build). -->

- [ ] Added or updated tests covering the change (`python -m unittest discover tests -v` / `pytest -q tests`)
- [ ] Checked formatting and linting (`git ls-files -z -- '*.py' | xargs -0 ufmt check`, `flake8 flow_matching tests`, `pydoclint --style=google flow_matching`)
- [ ] Checked typing (`mypy --ignore-missing-imports --follow-imports=silent --check-untyped-defs --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unused-configs flow_matching/`)
- [ ] Updated relevant documentation / docstrings (if public APIs or behavior changed)

## Contributor Checklist

- [ ] Reviewed [CONTRIBUTING.md](https://github.com/facebookresearch/flow_matching/blob/main/CONTRIBUTING.md) and signed the Meta Contributor License Agreement (<https://code.facebook.com/cla>)
- [ ] Confirmed new files carry the repository `CC-by-NC` license header where required
