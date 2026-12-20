# PR and Repository Hygiene Rules

## 1. PR Scope & Independence
- Keep one logical change per PR. Do not mix unrelated refactors, notebook re-executions, or formatting sweeps into bug-fix PRs.
- Default to draft PRs until local checks, CI checks, and an independent read-only review pass with 0 blocking findings.
- Never push directly to `main`, merge a PR, or comment on/close external issues without explicit maintainer approval.

## 2. Dependencies & Packaging
- Keep core package dependencies (`setup.py` `install_requires`) minimal: `numpy`, `torch`, and `torchdiffeq` (target `>=0.2.4` for `heun3`, currently unpinned on `main`), with `tqdm` optional for `verbose=True`.
- Do not import optional packages (`einops`, `transformers`, `datasets`, `omegaconf`, `hydra`, `torchvision`, `torchmetrics`, `wandb`, `submitit`) inside `flow_matching/`.
- When updating packaging (`setup.py` or a future `pyproject.toml`), restrict `packages` to `flow_matching*` (currently `setup.py:56` calls un-excluded `find_packages()`) and align Trove classifiers with `LICENSE` (`CC-by-NC 4.0`; `setup.py:73` currently carries a stale MIT classifier).

## 3. Code & Doc Hygiene
- Include the Meta `CC-by-NC` license header at the top of every new Python file in `flow_matching/` and `tests/`.
- Keep `__all__` in every `__init__.py` strictly aligned with imported symbols.
- Keep Google-style docstrings in sync with signatures and mathematical implementations (`pydoclint --style=google flow_matching` must report 0 violations).
- Update `docs/source/*.rst` and `examples/README.md` whenever public APIs or top-level notebooks are added or renamed.
- Never commit internal URLs, private cluster paths, non-public org remotes, or non-zero hardcoded CUDA ordinals (`cuda:6`).
