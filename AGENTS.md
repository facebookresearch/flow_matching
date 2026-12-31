# AGENTS.md — `facebookresearch/flow_matching`

Guide for coding agents navigating and modifying `flow_matching`, the PyTorch library accompanying *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/pdf/2412.06264)). All theoretical context, notation, and mathematical derivations come from that guide.

Read the nearest subdirectory `AGENTS.md` before editing code.

## Repository Map

| Directory | Purpose | Local Guide |
|---|---|---|
| `flow_matching/` | Core PyTorch library (`loss`, `path`, `path/scheduler`, `solver`, `utils`, `utils/manifolds`). Keep minimal and dependency-light. | [flow_matching/AGENTS.md](flow_matching/AGENTS.md) |
| `tests/` | `unittest` / `pytest` tests for paths, solvers, losses, utilities, repo hygiene, and examples. | [tests/AGENTS.md](tests/AGENTS.md) |
| `examples/` | 2D Jupyter notebooks (`examples/*.ipynb`), CIFAR-10 / ImageNet image trainer (`examples/image/`), and FineWeb-EDU / WikiText-103 discrete text trainer (`examples/text/`). | [examples/AGENTS.md](examples/AGENTS.md) |
| `docs/` | Sphinx + KaTeX + `nbsphinx` user guide, numerics reference, migration guide, API reference, and notebook gallery deployed to GitHub Pages. | [docs/AGENTS.md](docs/AGENTS.md) |
| `.github/workflows/` | `ci.yaml` (lint, Python 3.10–3.14 CPU tests, `pytest` on 3.12, `.[dev]` resolution, ≥95% line+branch coverage at `--precision=2`, tightened core & test `mypy`, PEP 517 build + `twine check --strict` + constrained `$RUNNER_TEMP` smoke venvs, strict Sphinx `-W` docs, serialized `deploy-docs`), `gpu-tests.yaml` (T4 `sm_75` CUDA tests, 16 required CUDA tests, 40m timeout, zero skips), `notebooks.yaml` (T4 execution of `examples/*.ipynb`, 600s/cell), `ci-extended.yaml` (real examples, offline W&B check, DDP, sdist/doc snippets, `python -I` real `pip` floor `torch>=2.1.2` min-deps, `ruff` Bandit/idiom checks, warning/env/logging/`sys.path` isolation, weekly `latest-deps-drift`, repo hygiene), `ci-rng-isolation.yaml` (zero CPU/CUDA RNG leaks), `ci-python-optimized.yaml` (`python -O`, zero non-CUDA skips), and the release-only `publish-pypi.yaml` (published non-prerelease `v<__version__>` GitHub Releases on `main`: build, `twine check --strict`, and smoke tests without OIDC, then Trusted Publishing with PEP 740 attestations from an `id-token: write` job in the `pypi` environment; see `RELEASE.md`). All six PR-lane workflows share `.github/ci-constraints.txt`. | — |

## Core Mathematical Conventions

Always preserve these time and direction conventions across all core modules and examples:
- **Time horizon:** $t \in [0, 1]$, where $t = 0$ is the **source** distribution ($X_0$: Gaussian noise, uniform tokens, or mask tokens) and $t = 1$ is the **target / data** distribution ($X_1$).
- **Continuous affine path (`AffineProbPath`):** $X_t = \alpha_t X_1 + \sigma_t X_0$, $\dot{X}_t = \dot{\alpha}_t X_1 + \dot{\sigma}_t X_0$ (arXiv:2412.06264 Eqs. 4.50–4.51), with $\alpha_0 = 0, \sigma_0 = 1$ and $\alpha_1 = 1, \sigma_1 = 0$ (except `VPScheduler`, where $\alpha_0 = e^{-T(0)/2} > 0$ and $\sigma_0 = \sqrt{1 - e^{-T(0)}} < 1$).
- **Discrete mixture path (`MixtureDiscreteProbPath`):** Each coordinate independently selects $X_1$ with probability $\kappa_t = \alpha_t$ and $X_0$ with probability $1 - \kappa_t$ (arXiv:2412.06264 §7.5.4 Eqs. 7.21–7.23).
- **Riemannian geodesic path (`GeodesicProbPath`):** $X_t = \exp_{X_0}(\alpha_t \log_{X_0}(X_1))$ (Eq. 5.17) with closed-form `Manifold.geodesic_and_velocity()` on built-in manifolds and `torch.func.jvp` fallback on custom manifolds.
- **Likelihood direction (`ODESolver`):** `compute_likelihood` integrates **backward** from `1.0` to `0.0` (§3.6 Eqs. 3.30–3.34), returning `(x_0_or_traj, log_p0(x_0) + log_det[-1])`; `sample(..., log_p0=...)` supports forward sampling with log-likelihoods.

## Commands (Test, Lint, Format, Docs)

`pyproject.toml` declares PEP 517 `[build-system]` (`setuptools>=66.1`); `setup.py` requires Python `>=3.10.0`, `numpy`, `torch>=2.1.2`, and `torchdiffeq>=0.2.4` (`tqdm` is optional unless `verbose=True`; `numpy<2` on PyTorch `2.1.2–2.2.x` is a user pin documented in `README.md`, not a `setup.py` requirement). CI tests Python 3.10–3.14 on CPU and Python 3.11 on CUDA T4 (`cu132`); `.github/ci-constraints.txt` pins `torch==2.14.1` (`<3.11`), `torch==2.16.0` and `torchvision==0.29.2` (`>=3.11`), `mypy==2.5.0`, and `ruff==0.17.8` across all six PR-lane workflows.

```bash
# Full unit test suite with whole-package branch coverage (exact CI command)
coverage run --source=flow_matching --branch -m unittest discover tests -v
coverage report -m --precision=2 --fail-under=95

# Pytest run (exact CI command)
pytest -q tests

# CPU-only check without C++ compiler
CUDA_VISIBLE_DEVICES="" CXX=/nonexistent CC=/nonexistent python -m unittest tests/test_compile_and_device.py -v

# Formatting, linting & typing (exact CI commands; pins match .pre-commit-config.yaml)
git ls-files -z -- '*.py' | xargs -0 ufmt check
flake8 flow_matching tests
flake8 examples docs
pydoclint --style=google flow_matching
ruff check --select F,E9,W605,C4,PIE,S,A flow_matching
ruff check --select F,E9,W605 --extend-exclude '*.ipynb' tests examples docs setup.py
ruff check --select F821,E9,W605 examples
mypy --ignore-missing-imports --follow-imports=silent --check-untyped-defs --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unused-configs flow_matching/
mypy --follow-imports=silent --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unreachable tests/

# Build & strictly validate wheel/sdist (exact CI package job)
python -m build && twine check --strict dist/*

# Build Sphinx docs (install docs/deps.yml first)
cd docs && SPHINXOPTS="-W --keep-going" PYTHONPATH=../:. make html
```

## Non-Negotiable Architecture & PR Rules

1. **Keep `flow_matching/` minimal and composable:** Do not add heavy training frameworks or third-party dependencies (`einops`, `transformers`, `datasets`, `omegaconf`, `hydra`, `torchvision`, `torchmetrics`, `wandb`, `submitit`) to `flow_matching/`.
2. **Respect `LICENSE` (`CC-by-NC`):** Every `.py` file in `flow_matching/` and `tests/` carries the repository license header. Keep `setup.py` `packages` restricted to `flow_matching*` and the license metadata (`license="CC-by-NC"`) aligned with `LICENSE`.
3. **One logical change per PR:** Never push directly to `main`; never commit machine-specific paths or hardcoded non-zero CUDA ordinals (`cuda:6`).
4. **GitHub Pages deployment is CI-only:** Never push directly to `gh-pages`; `.github/workflows/ci.yaml` (`deploy-docs`) deploys automatically on `main`.
5. **Preserve Python 3.10 syntax compatibility:** Avoid unguarded Python 3.11+ syntax (`except*`, `typing.Self`).

## Known Pitfalls

- **`t` tensor shape differs across solvers:** `ODESolver`, `SDESolver`, and `RiemannianODESolver` pass a 0-D scalar tensor `t` to models, whereas `MixtureDiscreteEulerSolver` passes a 1-D tensor `(batch_size,)`.
- **Default `time_grid=None` across all solvers:** `ODESolver`, `MixtureDiscreteEulerSolver`, and `RiemannianODESolver` default `time_grid: Optional[Tensor] = None` (preserving the import-time default dtype), and `SDESolver` defaults `time_grid: Optional[Tensor] = None` (building `[0.0, 1.0]` in `acc_dtype`); never mutate caller `time_grid` tensors in place or reintroduce mutable `Tensor` defaults.
- **CPU-only `fork_rng(devices=[])`:** Never call `torch.manual_seed` inside `fork_rng(devices=[])` (it resets CUDA RNG too); seed `torch.default_generator.manual_seed(seed)`.
- **Zero-initialized heads in image UNets:** `examples/image/models/nn.py:zero_module` zeros residual/attention/output projections, so gradients reach early layers only after step 1 updates weights off zero.
- **Optional example dependencies:** Tests discovered by `unittest discover tests` must run without `datasets`, `transformers`, `einops`, `omegaconf`, `torchvision`, or `torchmetrics`.
