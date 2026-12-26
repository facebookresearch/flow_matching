# AGENTS.md — `facebookresearch/flow_matching`

Guide for coding agents navigating and modifying `flow_matching`, the PyTorch library accompanying *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/pdf/2412.06264)). All theoretical context, notation, and mathematical derivations for this codebase come from that guide.

Read the nearest subdirectory `AGENTS.md` before editing code.

## Repository Map

| Directory | Purpose | Local Guide |
|---|---|---|
| `flow_matching/` | Core PyTorch library (`loss`, `path`, `path/scheduler`, `solver`, `utils`, `utils/manifolds`). Keep minimal and dependency-light. | [flow_matching/AGENTS.md](flow_matching/AGENTS.md) |
| `tests/` | `unittest` / `pytest` tests for paths, solvers, loss, utilities, and examples. See `tests/test_compile_and_device.py` for device and compilation checks. | [tests/AGENTS.md](tests/AGENTS.md) |
| `examples/` | 2D Jupyter notebooks (`examples/*.ipynb`), CIFAR-10 / ImageNet image trainer (`examples/image/`), and FineWeb-EDU / WikiText-103 discrete text trainer (`examples/text/`). | [examples/AGENTS.md](examples/AGENTS.md) |
| `docs/` | Sphinx + KaTeX + `nbsphinx` API reference and notebook docs deployed to GitHub Pages. | [docs/AGENTS.md](docs/AGENTS.md) |
| `.github/workflows/` | `ci.yaml` (lint, Python 3.10–3.13 CPU tests constrained via `.github/ci-constraints.txt` with `pytest` on 3.12, `.[dev]` resolution, ≥95% combined line and branch coverage at `--precision=2`, tightened core & test `mypy`, PEP 517 packaging with `$RUNNER_TEMP` `mktemp -d` smoke venvs, strict Sphinx `-W` docs, and stale-guarded serialized `deploy-docs`), `gpu-tests.yaml` (T4 `sm_75` CUDA tests pinned via `.github/ci-constraints.txt` to `torch==2.16.0` `cu132`, deduplicated single-pass 14 required CUDA tests, 40m timeout, zero skips, randomized-order and warning guards, and compilation checks), `notebooks.yaml` (T4 runner pinned via `.github/ci-constraints.txt` for `examples/*.ipynb`, 600s per cell), `ci-extended.yaml` (real examples, offline W&B SDK check, DDP, `MANIFEST.in`/sdist with `$RUNNER_TEMP` smoke venv, doc snippets, real `pip` floor `tqdm`-free `torch>=2.1.2` min-deps, `flake8`/`ruff` Bandit & idiom checks, `ResourceWarning`/env/logging/`sys.path` isolation, weekly `latest-deps-drift`, repo hygiene, constrained via `.github/ci-constraints.txt`), `ci-rng-isolation.yaml` (zero CPU/CUDA RNG leaks, constrained via `.github/ci-constraints.txt`), and `ci-python-optimized.yaml` (`python -O` with full deps constrained via `.github/ci-constraints.txt` and zero non-CUDA skips). | — |

## Core Mathematical Conventions

Always preserve these time and direction conventions across all core modules and examples:
- **Time horizon:** $t \in [0, 1]$, where $t = 0$ is the **source** distribution ($X_0$, typically Gaussian noise, uniform tokens, or mask tokens) and $t = 1$ is the **target / data** distribution ($X_1$).
- **Continuous affine path (`AffineProbPath`):** $X_t = \alpha_t X_1 + \sigma_t X_0$, $\dot{X}_t = \dot{\alpha}_t X_1 + \dot{\sigma}_t X_0$ (arXiv:2412.06264 Eqs. 4.50–4.51), with $\alpha_0 = 0, \sigma_0 = 1$ and $\alpha_1 = 1, \sigma_1 = 0$ (except `VPScheduler`, where $\alpha_0 = e^{-T(0)/2} > 0$ and $\sigma_0 = \sqrt{1 - e^{-T(0)}} < 1$).
- **Discrete mixture path (`MixtureDiscreteProbPath`):** Given the endpoints and time, each coordinate independently selects the target token with probability $\kappa_t = \alpha_t$ and the source token with probability $1 - \kappa_t$ (arXiv:2412.06264 §7.5.4 Eqs. 7.21–7.23). These are selection probabilities, not probabilities that the whole state equals an endpoint. A coordinate with identical source and target tokens always equals both.
- **Riemannian geodesic path (`GeodesicProbPath`):** $X_t = \exp_{X_0}(\alpha_t \log_{X_0}(X_1))$ (arXiv:2412.06264 Eq. 5.17) with conditional velocity $\dot{X}_t \in T_{X_t}\mathcal{M}$ computed via the closed-form `Manifold.geodesic_and_velocity()` fast path on built-in manifolds (falling back to `torch.func.jvp` for custom manifolds).
- **Likelihood direction (`ODESolver`):** `compute_likelihood` integrates **backward** from `time_grid[0] == 1.0` to `time_grid[-1] == 0.0` (arXiv:2412.06264 §3.6 Eqs. 3.30–3.34), returning `(x_0_or_traj, log_p0(x_0) + log_det[-1])`; `sample(..., log_p0=...)` also supports forward sampling with log-likelihood evaluation.

## Commands (Test, Lint, Format, Docs)

`pyproject.toml` specifies PEP 517 `[build-system]` metadata (`setuptools>=66.1`), while `setup.py` declares Python `>=3.10.0` and runtime requirements `numpy`, `torch>=2.1.2`, and `torchdiffeq>=0.2.4` (required for `heun3`). Use PyTorch 2.1.2 or newer per `README.md` (`numpy<2` on PyTorch `2.1.2–2.2.x`). `tqdm` is optional for installation but required for `verbose=True`. CI tests Python 3.10–3.13 on CPU (including `.[dev]` resolution) and Python 3.11 on CUDA T4 (`gpu-tests.yaml`, `notebooks.yaml`, and the GPU job of `ci-rng-isolation.yaml`, with `cu132` wheels). `.github/ci-constraints.txt` pins `torch==2.14.1` (for Python `< 3.11`), `torch==2.16.0` and `torchvision==0.29.2` (for Python `>= 3.11`), `mypy==2.5.0`, and `ruff==0.17.8` across all six PR-lane workflows (`ci.yaml`, `ci-extended.yaml`, `gpu-tests.yaml`, `ci-rng-isolation.yaml`, `ci-python-optimized.yaml`, and `notebooks.yaml`).

```bash
# Run full unit test suite with whole-package branch coverage (exact CI command)
coverage run --source=flow_matching --branch -m unittest discover tests -v
coverage report -m --precision=2 --fail-under=95

# Run with pytest (exact CI command)
pytest -q tests

# CPU-only check without C++ compiler (verified in CI on Python 3.12)
CUDA_VISIBLE_DEVICES="" CXX=/nonexistent CC=/nonexistent python -m unittest tests/test_compile_and_device.py -v

# Formatting, linting & typing (exact CI commands; formatter/linter pins match .pre-commit-config.yaml)
git ls-files -z -- '*.py' | xargs -0 ufmt check
flake8 flow_matching tests
flake8 examples docs
pydoclint --style=google flow_matching
ruff check --select F,E9,W605,C4,PIE,S,A flow_matching
ruff check --select F,E9,W605 --extend-exclude '*.ipynb' tests examples docs setup.py
ruff check --select F821,E9,W605 examples
mypy --ignore-missing-imports --follow-imports=silent --check-untyped-defs --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unused-configs flow_matching/
mypy --follow-imports=silent --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unreachable tests/

# Build & validate wheel/sdist (exact CI package job)
python -m build && twine check dist/*

# Build Sphinx docs after installing the dependencies in docs/deps.yml
cd docs && SPHINXOPTS="-W --keep-going" PYTHONPATH=../:. make html
```

## Non-Negotiable Architecture & PR Rules

1. **Keep `flow_matching/` minimal and composable:** The library intentionally provides small, composable primitives (`ProbPath`, `Scheduler`, `Solver`, `ModelWrapper`, `Manifold`, `Loss`). Do not add heavy training frameworks or third-party dependencies (`einops`, `transformers`, `datasets`, `omegaconf`, `hydra`, `torchvision`, `torchmetrics`, `wandb`, `submitit`) to `flow_matching/`.
2. **Respect the repository license (`LICENSE`):** Every Python source file in `flow_matching/` and `tests/` carries the repository's `CC-by-NC` license header. Keep `setup.py` `packages` restricted to `flow_matching*` (`include=["flow_matching", "flow_matching.*"]`) and license metadata aligned with `LICENSE` (`CC-by-NC`).
3. **One logical change per PR:** Keep bug fixes, refactors, and formatting sweeps separate; never push directly to `main`; never commit machine-specific paths or hardcoded non-zero CUDA ordinals (`cuda:6`).
4. **GitHub Pages deployment is CI-only:** Never push directly to `gh-pages`; deployment is handled automatically by `.github/workflows/ci.yaml` (`deploy-docs`).
5. **Preserve Python 3.10 syntax compatibility** (unless the Python floor is explicitly bumped in `setup.py` and `.github/workflows/ci.yaml`): avoid Python 3.11+ syntax such as `except*` or `typing.Self` without guards.

## Known Pitfalls to Watch For

- **`t` tensor shape differs across solvers:** `ODESolver`, `SDESolver`, and `RiemannianODESolver` pass a 0-D scalar tensor `t` to `velocity_model(x=x, t=t, **extras)`, whereas `MixtureDiscreteEulerSolver` passes a 1-D tensor `t` of shape `(batch_size,)`.
- **Mutable default `time_grid` arguments:** Existing `ODESolver`, `MixtureDiscreteEulerSolver`, and `RiemannianODESolver` APIs use `time_grid: Tensor = torch.tensor([0.0, 1.0])` (or `[1.0, 0.0]`), whereas `SDESolver` uses `Optional[Tensor] = None`. Never mutate `time_grid` in place; prefer `Optional[Tensor] = None` in new APIs.
- **Keep `torch.manual_seed` out of CPU-only `fork_rng(devices=[])`:** `torch.manual_seed` resets CUDA RNG too; use `torch.default_generator.manual_seed(seed)` inside `fork_rng(devices=[])`.
- **Zero-initialized heads in image UNets:** `examples/image/models/nn.py:zero_module` zeros residual, attention, and output projections, so gradients do not reach input convolutions or embeddings on step 1 of training.
- **Example optional dependencies:** The CI test jobs install dependencies directly with `pip`, not from `environment.yml`. Tests discovered by `unittest discover tests` must run without `datasets`, `transformers`, `einops`, `omegaconf`, `torchvision`, or `torchmetrics`.
