# AGENTS.md — `flow_matching/` Core Library

This directory contains the installable Python package implementing the algorithms and notation in *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/pdf/2412.06264)). Keep every module self-contained, well-typed, Google-docstring compliant (`pydoclint --style=google flow_matching`), and free of external dependencies beyond `numpy`, `torch`, `torchdiffeq`, and optional `tqdm`.

## Subpackage Architecture & Dependency Direction

```
utils/ (no internal deps)
  ├── utils.py               # unsqueeze_to_match, expand_tensor_like, gradient
  ├── categorical_sampler.py # categorical (torch.multinomial wrapper)
  ├── model_wrapper.py       # ModelWrapper(ABC, nn.Module)
  └── manifolds/             # Manifold, Euclidean, Sphere, FlatTorus, geodesic
        ↑
path/ (depends on utils/)
  ├── path.py                # ProbPath(ABC) + assert_sample_shape
  ├── path_sample.py         # PathSample, DiscretePathSample dataclasses
  ├── scheduler/
  │     ├── scheduler.py           # Scheduler, ConvexScheduler, CondOT, PolynomialConvex, VP, LinearVP, Cosine
  │     └── schedule_transform.py  # ScheduleTransformedModel(ModelWrapper)
  ├── affine.py              # AffineProbPath, CondOTProbPath + 6 representation conversions
  ├── geodesic.py            # GeodesicProbPath (uses torch.func.vmap + jvp)
  └── mixture.py             # MixtureDiscreteProbPath + posterior_to_velocity
        ┌───────────────────────────────────────┴───────────────────────────────────────┐
        ↓                                                                               ↓
loss/ (depends on path/)                                                 solver/ (depends on path/, utils/)
  └── generalized_loss.py    # MixturePathGeneralizedKL(_Loss)             ├── solver.py                # Solver(ABC, nn.Module)
                                                                           ├── utils.py                 # get_nearest_times
                                                                           ├── ode_solver.py            # ODESolver (torchdiffeq.odeint, exact & Hutchinson likelihood)
                                                                           ├── discrete_solver.py       # MixtureDiscreteEulerSolver (CTMC Euler + divergence-free term)
                                                                           └── riemannian_ode_solver.py # RiemannianODESolver (euler, midpoint, rk4 + geodesic interp)
```

Do not introduce circular imports across layers (`utils` <- `path` <- `loss`/`solver`).

## Module Contracts & Subtle Details

### `flow_matching/path/scheduler/`
- Every `Scheduler.__call__(t)` returns `SchedulerOutput(alpha_t, sigma_t, d_alpha_t, d_sigma_t)` matching `t.shape`.
- Every `Scheduler` must implement `snr_inverse(snr)` where $\text{snr} = \alpha_t / \sigma_t$.
- Every `ConvexScheduler` additionally enforces $\sigma_t = 1 - \alpha_t$ ($\kappa_t \equiv \alpha_t$) and implements `kappa_inverse(kappa)`.
- `ScheduleTransformedModel` wraps a velocity `ModelWrapper` trained on `original_scheduler` and evaluates the scale-time (ST) transformed velocity under `new_scheduler`:
  $$\bar{u}_r(x) = \frac{\dot{s}_r}{s_r} x + s_r \dot{t}_r u_{t_r}\!\left(\frac{x}{s_r}\right), \quad t_r = \rho^{-1}(\bar{\rho}(r)), \quad s_r = \frac{\bar{\sigma}_r}{\sigma_{t_r}}.$$
- **Watch out for endpoints:** `CosineScheduler` in `float32` gives negative $\cos(\pi/2)$ at $t = 1.0$; `VPScheduler` near $t = 1$ requires `-torch.expm1(-T)` and careful handling of `beta_min == beta_max`; `LinearVPScheduler.snr_inverse` overflows at large `snr` if squaring directly.

### `flow_matching/path/`
- `ProbPath.sample(x_0, x_1, t)` validates `t.ndim == 1` and `t.shape[0] == x_0.shape[0] == x_1.shape[0]`.
- `AffineProbPath` provides 6 conversions between `(x_1, epsilon, velocity)`: `target_to_velocity`, `epsilon_to_velocity`, `velocity_to_target`, `epsilon_to_target`, `velocity_to_epsilon`, `target_to_epsilon`. Always broadcast 1-D per-example `t` coefficients along trailing non-batch axes (e.g., via `unsqueeze_to_match`) so `(B, D)` with `B == D` never broadcasts across feature columns.
- `GeodesicProbPath` shoots from `x_0` to `x_1` (`expmap(x_0, alpha_t * logmap(x_0, x_1))`). Test `(B, D)` and `(B, N, D)` separately: expanding `t` across `N` before `vmap` can break the one-dimensional time input to `geodesic` (issue #73).
- `MixtureDiscreteProbPath` requires a `ConvexScheduler`. `posterior_to_velocity(posterior_logits, x_t, t)` applies softmax to logits and returns a CTMC rate tensor whose last-axis sum is 0.

### `flow_matching/loss/generalized_loss.py`
- `MixturePathGeneralizedKL` evaluates:
  $$\ell_i(x_1, x_t, t) = -\frac{\dot{\kappa}_t}{1 - \kappa_t}\left[p_{1|t}(x_t^i \mid x_t) - \delta_{x_1^i}(x_t^i) + \bigl(1 - \delta_{x_1^i}(x_t^i)\bigr)\log p_{1|t}(x_1^i \mid x_t)\right].$$
- **Performance & numerics traps:**
  - When you need only indexed probabilities, gather the log probabilities before `exp`. A full probability buffer costs `B * L * V * element_size` bytes. Verify peak allocation, values, and gradients at the target shape and dtype.
  - For masked targets, select the log term with `torch.where(x_t != x_1, log_p_1t_x1, 0)` before arithmetic to avoid `0 * (-inf)`.
  - In `bfloat16`, a probability near one can round to one. Compare against `float32` when checking the aligned-token penalty near the endpoint.

### `flow_matching/solver/`
- `ODESolver`: wraps `torchdiffeq.odeint`.
  - `sample` accepts ascending or descending `time_grid`, optional `step_size` (`None` for adaptive solvers like `dopri5` or explicit grid stepping), `return_intermediates`, and `enable_grad`.
  - `compute_likelihood` requires a grid from `1.0` to `0.0`. The current exact trace indexes `ut[:, i]` and the gradient as if the state were 2-D. For tensor events, flatten both over `start_dim=1` before indexing. Match `z` and the initial log-density state to `x_1`'s dtype and device. Move `time_grid` to that device without narrowing its precision. Use `retain_graph` for repeated coordinate gradients in inference, not `create_graph=True`.
- `MixtureDiscreteEulerSolver`: runs `@torch.no_grad()` Euler CTMC sampling.
  - `model` must return **probabilities** (post-softmax), not raw logits.
  - `source_distribution_p` (shape `[vocabulary_size]`) is required whenever `div_free != 0`. Keep it on `x_init.device` (prefer `register_buffer`).
  - Watch the `k_t == 0` singularity when `div_free > 0` at `t = 0`, and note that the final step currently assigns `x_t = x_1`.
  - Avoid GPU-CPU syncs (`mask_jump.sum() > 0`, `.item()`) and `(B, L, V)` one-hot allocations in performance-critical changes.
- `RiemannianODESolver`: supports `method` in `{"euler", "midpoint", "rk4"}` with optional `projx` / `proju` projections and geodesic interpolation (`interp`) for `return_intermediates=True`. Always preserve `t_init` and `time_grid.dtype` when constructing `t_discretization`.
- Note: `flow_matching/solver/__init__.py` currently lists `"ModelWrapper"` in `__all__` without importing it; keep `__all__` synchronized with actual imports whenever editing `__init__.py`.

### `flow_matching/utils/manifolds/`
- Every `Manifold` subclass implements `expmap`, `logmap`, `projx`, `proju` and must remain compatible with `torch.func.vmap` and `torch.func.jvp`.
- `Sphere`: watch `acos` clamping in `dist`, `sin(r)/r` (`torch.sinc(r / torch.pi)`) at `u = 0` in `expmap`, and `EPS` dictionary keys for `float16`/`bfloat16`.
- `FlatTorus`: lives on $[0, 2\pi)^D$; `logmap` uses `atan2(sin(y - x), cos(y - x))` for shortest signed displacement across the $0 / 2\pi$ seam.

## Numerics, Performance & Public API Checklist

- **Event shapes:** Support arbitrary non-batch event shapes `(B, D)`, `(B, L, D)`, and `(B, C, H, W)`. Never assume states are 2-D `(B, D)`.
- **Boundary stability:** Prefer `-torch.expm1(-T)` over `1 - torch.exp(-T)`, `torch.expm1(log_p)` over `torch.exp(log_p) - 1`, `torch.log1p` / `F.softplus` over unstable SNR squaring, and `torch.where` masking before `0 * (-inf)`. Verify both forward values and reverse-mode autograd gradients at $t = 0$, $t = 1$, coincident points ($x = y$), and zero tangents ($u = 0$).
- **Device, dtype & compile:** Preserve input `dtype` and `device`, use `register_buffer` for persistent tensors on `nn.Module`/`Solver` subclasses, avoid per-step GPU-CPU syncs (`.item()`, `tensor.sum() > 0`, `t in time_grid`), and keep core `ProbPath`, `Scheduler`, and `Loss` forward paths compatible with `torch.compile(..., fullgraph=True)`.
- **Public API & docs:** Whenever you add, rename, or change a public class/function/parameter in `flow_matching/`:
  1. Update `__all__` in the package's `__init__.py`.
  2. Keep Google-style docstrings strictly valid for `pydoclint --style=google flow_matching` (`Args`, `Returns`, `Raises` must match signature).
  3. Update the matching `.rst` file in `docs/source/` (see [docs/AGENTS.md](../docs/AGENTS.md)).
