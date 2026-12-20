# Testing and CI Rules

## 1. Pre-PR Verification Checklist
Run all commands below before opening or updating any PR:

```bash
# Formatting, lint, docstring lint (exact CI commands; pinned in .pre-commit-config.yaml)
ufmt check flow_matching/ examples/
flake8 flow_matching
pydoclint --style=google flow_matching

# Unit tests + coverage (GPU if available, and CPU-only)
coverage run --include='flow_matching/**/*.py' -m unittest discover tests -v
coverage report -m
CUDA_VISIBLE_DEVICES="" CXX=/nonexistent CC=/nonexistent python -m unittest discover tests -v

# Recommended local checks (not run by ci.yaml; run if installed)
flake8 tests
mypy --follow-imports=silent tests/
```

For every new or modified test file, also run it **alone** in a fresh process on both GPU and CPU to catch test-order and RNG dependencies.

## 2. Test Design Standards
- **Independent oracles:** Compare every mathematical output and gradient against a closed-form analytic formula, finite difference, or exact inverse identity — never against the implementation itself.
- **Explicit tolerances:** Pass explicit `rtol` and `atol` to `torch.testing.assert_close` (do not rely on `torch.allclose`'s hidden `rtol=1e-5` default).
- **RNG isolation:**
  - CPU tests: `with torch.random.fork_rng(devices=[]): torch.default_generator.manual_seed(seed)`. Never call bare `torch.manual_seed(...)` inside `fork_rng(devices=[])` because it mutates global CUDA RNG state.
  - CUDA tests: `with torch.random.fork_rng(devices=[torch.cuda.current_device()]): torch.cuda.manual_seed(seed)`.
- **Statistical margin:** Require **>= 5 sigma** headroom after accounting for discretization bias and Monte Carlo SE.
- **Mutation proof for bug fixes:** Verify each new regression test fails a behavioral assertion on the parent commit and passes only with the fix.
- **CI portability:** Keep Python 3.9 syntax compatibility (`ast.parse(..., feature_version=(3, 9))`), keep `unittest` discovery working (`__init__.py` in every `tests/` subfolder), use `backend="aot_eager"` for CPU `torch.compile` tests, and do not depend on optional `examples/` packages in core tests.
