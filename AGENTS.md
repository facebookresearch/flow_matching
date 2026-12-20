# AGENTS.md — `facebookresearch/flow_matching`

Guide for coding agents navigating and modifying `flow_matching`, Meta FAIR's PyTorch library accompanying *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/abs/2412.06264)).

Read the nearest subdirectory `AGENTS.md` and `.llms/rules/*.md` before editing code.

## Repository Map

| Directory | Purpose | Local Guide |
|---|---|---|
| `flow_matching/` | Core PyTorch library (`loss`, `path`, `path/scheduler`, `solver`, `utils`, `utils/manifolds`). Keep minimal and dependency-light. | [flow_matching/AGENTS.md](flow_matching/AGENTS.md) |
| `tests/` | `unittest` / `pytest` test suite (`tests/path/`, `tests/solver/`, `tests/utils/`, and target directories `tests/loss/`, `tests/examples/` for new tests). | [tests/AGENTS.md](tests/AGENTS.md) |
| `examples/` | 2D Jupyter notebooks (`examples/*.ipynb`), CIFAR-10 / ImageNet image trainer (`examples/image/`), and FineWeb-EDU / WikiText-103 discrete text trainer (`examples/text/`). | [examples/AGENTS.md](examples/AGENTS.md) |
| `docs/` | Sphinx + KaTeX + `nbsphinx` API reference and notebook docs deployed to GitHub Pages. | [docs/AGENTS.md](docs/AGENTS.md) |
| `.llms/rules/` | Modular rules for math/numerics, testing/CI, and PR/repo hygiene. | [math-and-numerics.md](.llms/rules/math-and-numerics.md), [testing-and-ci.md](.llms/rules/testing-and-ci.md), [pr-and-repo-hygiene.md](.llms/rules/pr-and-repo-hygiene.md) |
| `.github/workflows/` | `ci.yaml` (format, flake8, unittest + coverage, pydoclint, Sphinx docs) and `notebooks.yaml` (GPU execution of `examples/*.ipynb`, 600s timeout). | — |

## Core Mathematical Conventions

Always preserve these time and direction conventions across all core modules and examples:
- **Time horizon:** $t \in [0, 1]$, where $t = 0$ is the **source** distribution ($X_0$, typically Gaussian noise, uniform tokens, or mask tokens) and $t = 1$ is the **target / data** distribution ($X_1$).
- **Continuous affine path (`AffineProbPath`):** $X_t = \alpha_t X_1 + \sigma_t X_0$, $\dot{X}_t = \dot{\alpha}_t X_1 + \dot{\sigma}_t X_0$, with $\alpha_0 = 0, \sigma_0 = 1$ and $\alpha_1 = 1, \sigma_1 = 0$ (except `VPScheduler`, where $\alpha_0 = e^{-T(0)/2} > 0$ and $\sigma_0 = \sqrt{1 - e^{-T(0)}} < 1$).
- **Discrete mixture path (`MixtureDiscreteProbPath`):** Factorized categorical path with $P(X_t = X_0) = \sigma_t = 1 - \kappa_t$ and $P(X_t = X_1) = \kappa_t = \alpha_t$ using a `ConvexScheduler`.
- **Riemannian geodesic path (`GeodesicProbPath`):** $X_t = \exp_{X_0}(\alpha_t \log_{X_0}(X_1))$ with conditional velocity $\dot{X}_t \in T_{X_t}\mathcal{M}$ computed by `torch.func.jvp`.
- **Likelihood direction (`ODESolver.compute_likelihood`):** Integrates **backward** from `time_grid[0] == 1.0` to `time_grid[-1] == 0.0`, returning `(x_0_or_traj, log_p0(x_0) + log_det[-1])`.

## Commands (Test, Lint, Format, Docs)

Core dependencies (`setup.py`): `numpy`, `torch` (`>=2.1` per `README.md`), `torchdiffeq` (`>=0.2.4` required for `heun3`). Optional: `tqdm` (required for `verbose=True` tests and progress bars). Python target in current CI: `>=3.9`.

```bash
# Run full unit test suite (exact CI command)
coverage run --include='flow_matching/**/*.py' -m unittest discover tests -v
coverage report -m

# Run with pytest (if installed)
pytest -v tests

# CPU-only check (no CUDA)
CUDA_VISIBLE_DEVICES="" python -m unittest discover tests -v

# Formatting & linting (exact CI commands; pinned in .pre-commit-config.yaml)
ufmt check flow_matching/ examples/
flake8 flow_matching
pydoclint --style=google flow_matching

# Extra local checks (not run by ci.yaml; require optional tools if installed)
flake8 tests
mypy --follow-imports=silent tests/  # optional; note `flow_matching/` currently has 7 pre-existing mypy errors

# Build Sphinx docs
cd docs && PYTHONPATH=../:. make html
```

## Non-Negotiable Architecture Rules

1. **Keep `flow_matching/` minimal and composable:** The library intentionally provides small, composable primitives (`ProbPath`, `Scheduler`, `Solver`, `ModelWrapper`, `Manifold`, `Loss`). Do not add heavy training frameworks or third-party dependencies (`einops`, `transformers`, `hydra`, `torchvision`) to `flow_matching/`.
2. **Respect the `CC-by-NC` license:** Every Python source file in `flow_matching/` and `tests/` carries the Meta `CC-by-NC` license header. Do not copy non-compatible code without attribution and license alignment.
3. **Never touch `docs/deploy.py` to push directly:** GitHub Pages deployment is handled by `.github/workflows/ci.yaml`.
4. **Preserve Python 3.9 syntax compatibility** (unless Python floor is explicitly bumped in `setup.py` and `.github/workflows/ci.yaml`): avoid PEP 604 `X | Y` unions without `from __future__ import annotations`, `match`/`case`, and `zip(..., strict=True)`.

## Known Pitfalls to Watch For

- **`t` tensor shape differs across solvers:** `ODESolver` and `RiemannianODESolver` pass a 0-D scalar tensor `t` to `velocity_model(x=x, t=t, **extras)`, whereas `MixtureDiscreteEulerSolver` passes a 1-D tensor `t` of shape `(batch_size,)`.
- **Mutable default `time_grid` arguments:** Existing solvers use `time_grid: Tensor = torch.tensor([0.0, 1.0])` (or `[1.0, 0.0]`). Never mutate `time_grid` in place; prefer `Optional[Tensor] = None` in new APIs.
- **Keep `torch.manual_seed` out of CPU-only `fork_rng(devices=[])`:** `torch.manual_seed` resets CUDA RNG too; use `torch.default_generator.manual_seed(seed)` inside `fork_rng(devices=[])`.
- **Zero-initialized heads in image UNets:** `examples/image/models/nn.py:zero_module` zeros residual and output projections, so gradients do not reach input convolutions or embeddings on step 1 of training.
- **Example optional dependencies:** Core CI (`environment.yml`) does not install `datasets`, `transformers`, `einops`, `omegaconf`, `torchvision`, or `torchmetrics`. Tests discovered by `unittest discover tests` must run without them.
