# AGENTS.md — `flow_matching/` Core Library

This directory contains the installable Python package implementing the algorithms and notation in *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/pdf/2412.06264)). Keep every module self-contained, well-typed, Google-docstring compliant (`pydoclint --style=google flow_matching`), and free of external dependencies beyond `numpy`, `torch`, `torchdiffeq`, and optional `tqdm`.

## Subpackage Architecture & Dependency Direction

```
utils/ (no internal deps)
  ├── utils.py               # unsqueeze_to_match, expand_tensor_like, gradient
  ├── categorical_sampler.py # categorical (torch.multinomial wrapper)
  ├── model_wrapper.py       # ModelWrapper(ABC, nn.Module)
  ├── cfg_wrapper.py         # CFGModelWrapper (classifier-free guidance)
  └── manifolds/             # Manifold, Euclidean, Sphere, FlatTorus, SO3, PoincareBall, ProductManifold, geodesic
        ↑
path/ (depends on utils/)
  ├── path.py                # ProbPath(ABC) + assert_sample_shape
  ├── path_sample.py         # PathSample, DiscretePathSample dataclasses
  ├── scheduler/
  │     ├── scheduler.py           # Scheduler, ConvexScheduler, SchedulerOutput, CondOT, PolynomialConvex, VP, LinearVP, Cosine
  │     ├── schedule_transform.py  # ScheduleTransformedModel(ModelWrapper)
  │     └── time_samplers.py       # sample_logit_normal, sample_u_shaped, edm_time_grid, logsnr_time_grid
  ├── affine.py              # AffineProbPath, CondOTProbPath + 6 representation conversions
  ├── geodesic.py            # GeodesicProbPath (closed-form geodesic_and_velocity + jvp fallback)
  ├── mixture.py             # MixtureDiscreteProbPath + posterior_to_velocity
  └── ot_coupling.py         # sinkhorn_plan, sample_ot_coupling (minibatch OT coupling)
        ┌───────────────────────────────────────┴───────────────────────────────────────┐
        ↓                                                                               ↓
loss/ (depends on path/, utils/)                                         solver/ (depends on path/, utils/)
  └── generalized_loss.py    # MixturePathGeneralizedKL(_Loss)             ├── solver.py                # Solver(ABC, nn.Module)
                                                                           ├── utils.py                 # get_nearest_times
                                                                           ├── ode_solver.py            # ODESolver (torchdiffeq.odeint, exact & Hutchinson likelihood)
                                                                           ├── sde_solver.py            # SDESolver + velocity_to_score / score_to_velocity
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
- **Watch out for endpoints:** `CosineScheduler` uses the complementary sine formula $\sin(\frac{\pi}{2}(1 - t))$ for exact zero at $t = 1.0$ and promotes `float16`/`bfloat16` intermediates to `float32` (as does `VPScheduler`); `VPScheduler` validates parameters, handles `beta_min == 0` at $t = 1$ and declining schedules (returning `NaN` at `snr == 0` when `beta_min > beta_max`), and uses `-torch.expm1(-T)` and `torch.logaddexp(0, -2 * log(snr))` for stability; `PolynomialConvexScheduler` uses `-expm1` when `sigma_t < 0.05`; `LinearVPScheduler.snr_inverse` promotes integer `snr` and uses `torch.hypot` / sign-preserving asymptotics to avoid overflow; concrete `CondOTScheduler`/`PolynomialConvexScheduler` promote half-precision `snr_inverse` (and `#187` isolates endpoint backward graphs for `PolynomialConvexScheduler`, `VPScheduler`, and `LinearVPScheduler`; on PyTorch `< 2.9`, implement custom compiled `kappa_inverse` via a subclass or mixin rather than monkey-patching a concrete instance).
- `ScheduleTransformedModel` fast-paths same-instance identity (`original_scheduler is new_scheduler`), preserves identity `x`/`r` dtype promotion while masking non-finite `r` to `NaN`, and isolates VP endpoints and `sqrt` cusps (`#212`).
- `time_samplers.py` (`sample_logit_normal`, `sample_u_shaped`, `edm_time_grid`, `logsnr_time_grid`) rounds open-unit bounds strictly inside `(0, 1)` for `out_dtype` when `eps > 0` (`eps == 0` applies no open-interval clamp), enforces a 16-ULP strict-increase check on grids, and raises `ValueError` in `edm_time_grid` on `grid[0]` underflow or `sigma^(1/rho)` overflow (`#195`).

### `flow_matching/path/`
- `ProbPath.assert_sample_shape(x_0, x_1, t)` validates `x_0.ndim >= 1`, `x_1.ndim >= 1`, `t.ndim == 1`, and `t.shape[0] == x_0.shape[0] == x_1.shape[0]` (raising `AssertionError`).
- `AffineProbPath` provides 6 conversions between `(x_1, epsilon, velocity)`: `target_to_velocity`, `epsilon_to_velocity`, `velocity_to_target`, `epsilon_to_target`, `velocity_to_epsilon`, `target_to_epsilon`, promoting `float16`/`bfloat16` intermediates to `float32` and returning finite removable endpoint limits (`#215`). `AffineProbPath.sample` aligns schedule coefficients with `expand_tensor_like` (which requires `expand_to.ndim >= 1` via `AssertionError` and returns a zero-copy broadcast view when autograd is disabled and not JIT-tracing, `#205`) while `MixtureDiscreteProbPath.sample` evaluates and reshapes `alpha_t` in `float32`/`float64` directly (selecting `x_1` where `u < alpha_t`, `#216`); both `sample()` methods preserve batch axis 0 even when `B == L`. `AffineProbPath` conversions and `MixtureDiscreteProbPath.posterior_to_velocity` align schedule coefficients directly to target rank, raise `ValueError` for ambiguous mixed-rank operand shapes when `t` is non-scalar (pass explicit axes such as `v[:, None]` or `v[None]`; scalar `t` keeps right-aligned broadcasting), and reject unbacked data-dependent mixed-rank shapes at trace time.
- `GeodesicProbPath` shoots from `x_0` to `x_1` (`expmap(x_0, alpha_t * logmap(x_0, x_1))`) and aligns batched tensor events `(B, ..., D)` via `unsqueeze_to_match` (keeping `sample.t` as `t.unsqueeze(-1).clone()` in the autograd graph).
- `MixtureDiscreteProbPath` requires a `ConvexScheduler`. `posterior_to_velocity(posterior_logits, x_t, t)` applies softmax to logits, raises `ValueError` when `t.ndim > len(batch_shape)` with a non-singleton last axis, computes the diagonal as `-sum_{j != x_t} p_j` when `p_xt > 0.75`, and returns a CTMC rate tensor whose last-axis sum is 0 (`#216`).
- `ot_coupling.py` (`sinkhorn_plan`, `sample_ot_coupling`, multisample couplings in arXiv:2412.06264 §4.9.2, `#207`) implements pure-PyTorch log-domain epsilon-scaling Sinkhorn with Altschuler-Weed-Rigollet marginal rounding across 4 costs (`"sq_euclidean"`, `"euclidean"`, `"manifold_sq"`, `"manifold"`, requiring 2-D `(B, D)` inputs for manifold costs), enforces `reg >= finfo(acc_dtype).tiny` for `B >= 2` (`B == 0`/`1` return early), and runs with zero CUDA syncs and `torch.compile(fullgraph=True)` support. On non-finite inputs, `sinkhorn_plan` returns an all-`NaN` plan on all devices/modes, whereas `sample_ot_coupling` raises `ValueError` on CPU eager mode and returns all-`NaN` tensors on non-CPU devices or under `torch.compile`. In `sample_ot_coupling`, `replace=True` (default) preserves every `x_0[i]` once, whereas `replace=False` samples `B` distinct **pairs** `(i_k, j_k)` without replacement from the flattened coupling (not a 1-to-1 permutation).

### `flow_matching/loss/generalized_loss.py`
- `MixturePathGeneralizedKL` evaluates:
  $$\ell_i(x_1, x_t, t) = -\frac{\dot{\kappa}_t}{1 - \kappa_t}\left[p_{1|t}(x_t^i \mid x_t) - \delta_{x_1^i}(x_t^i) + \bigl(1 - \delta_{x_1^i}(x_t^i)\bigr)\log p_{1|t}(x_1^i \mid x_t)\right].$$
- **Performance & numerics traps:**
  - Eager mode (`_OnePassSoftmaxKLBracketFn`) runs one `F.softmax` per forward pass (`float16` promoted to `float32`; `bfloat16`/`float32`/`float64` native), reuses the buffer in place via `scatter_` to accumulate tail sums `s_other`/`s_rest` in `acc_dtype`, frees `p` before backward (saving no additional full-vocab probability buffer beyond the input logits), and recomputes one `F.softmax` in backward; compiled/JIT/functorch/forward-AD calls use `_kl_bracket_pure` with shifted `exp` and masked tail sums.
  - Aligned vs unaligned branches are selected via `torch.where(aligned, al_val, un_val)`, jump rates use `scheduler_output.sigma_t` for non-`PolynomialConvexScheduler` schedulers, and `0 / 0`, `0 * (-inf)`, and `inf * 0` (`PolynomialConvexScheduler(n < 1)` at `t = 0` with point-mass logits) hazards are masked via `zero_over_zero`, `zero_rate_inf`, and `inf_rate_zero`, with `_ZeroSafeRateMulFn`/`_ZeroSafeNanPropagateFn` isolating unselected singular/all-`-inf` rows from shared gradients (`#217`).
  - For aligned tokens with `x_t == argmax`, the loss sums `-s_other` in `acc_dtype` (`float32` for `float16`/`bfloat16`) to avoid `p_xt - 1.0` cancellation near `1.0`.

### `flow_matching/solver/`
- `ODESolver`: wraps `torchdiffeq.odeint`.
  - `sample` accepts ascending or descending `time_grid`, optional `step_size` (`None` for adaptive solvers like `dopri5` or explicit grid stepping; moved to `x_init.device` under `set_grad_enabled`), `return_intermediates`, `enable_grad`, optional `log_p0` (forward sampling with log-likelihoods), `exact_divergence`, `batched_divergence` (opt-in 64-coord chunked VJP mode), `allow_unused_x`, and `preserve_time_dtype: Optional[bool] = None`. Accumulates `float16`/`bfloat16` states in `float32` and validates `x_init`/`x_1`, `ndim < 2` (likelihoods), `atol`/`rtol`, and `preserve_time_dtype` (`#213`).
  - `compute_likelihood` requires a grid from `1.0` to `0.0` and supports batched states `(B, D, ...)` with at least one event axis (pass `(B, 1)` rather than 1-D `(B,)`), `exact_divergence`, `batched_divergence`, `allow_unused_x`, and `preserve_time_dtype`. It flattens `ut` and coordinate gradients over `start_dim=1`, moves `time_grid` to `x_1.device` without narrowing its precision, preserves pure `float64`, integrates `float16`/`bfloat16` states and `log_det` in `float32` while evaluating `velocity_model` in `x_1.dtype` inside the autograd graph, evaluates `log_p0(sol[-1])` before casting the returned state back to `x_1.dtype`, and keeps native `log_p0` dtype promotion.
- `SDESolver`: continuous-time stochastic differential equation sampler with `velocity_to_score` / `score_to_velocity` conversions (for affine Gaussian paths with standard Gaussian source $X_0 \sim \mathcal{N}(0, I)$ independent of $X_1$, arXiv:2412.06264 §4.8.3). Supports `preserve_time_dtype`, validates model output shapes against `x_init.shape`, promotes `acc_dtype` to `float64` when `time_grid`/`t` is `float64`, pre-evaluates pure deterministic callable `diffusion_coeff(t)` once per required evaluation time before model calls in eager mode, and skips `score_model` in eager grad-enabled mode when `g(t) == 0` (`#195`).
- `MixtureDiscreteEulerSolver`: runs `@torch.no_grad()` Euler CTMC sampling.
  - `model` must return **probabilities** (post-softmax), not raw logits. `__init__` validates positive integer `vocabulary_size` (`TypeError`/`ValueError`); `sample` validates `return_intermediates`/`verbose` (`TypeError`), `time_grid` (`TypeError`/`ValueError`, including non-finite values), accepts 1-element `Tensor`/`np.ndarray` `step_size` of any rank, and evaluates callable `div_free` at `t_0` when `n_steps == 1` (`#214`).
  - `source_distribution_p` (shape `[vocabulary_size]`) is required whenever `div_free > 0` (negative `div_free` raises `ValueError`); precomputed prefix/suffix CDFs are transferred once from CPU to `x_init.device` per `sample()` call.
  - At `k_t == 0` with `div_free > 0`, samples the per-coordinate entrance marginal `(1 - k_next) * p0 + k_next * p_{1|0}` on non-final steps (note the final step `i == n_steps - 1` still assigns `x_t = x_1` before the entrance branch). Consecutive duplicate integration times are collapsed via `torch.unique_consecutive` and checkpoint indices are planned once on CPU via `torch.searchsorted`; decreasing explicit `time_grid` (`step_size=None`) raises `ValueError`.
  - Uses an $O(1)$ `div_free == 0` fast path, scale-free `ratio_x1` fallback, vectorized hazard precomputation, eliminates per-step CUDA syncs on built-in schedules, and avoids allocating vocab-sized rate buffers for `div_free > 0`; keep new changes free of per-step GPU-CPU syncs and `(B, L, V)` temporary buffers.
- `RiemannianODESolver`: supports `method` in `{"euler", "midpoint", "rk4"}` with optional `projx` (projecting floating-point `x_init` before step 0 and states after each step) / `proju` projections, `step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]`, `float32` accumulation for `float16`/`bfloat16` states (with open-domain re-projection on `PoincareBall`/`ProductManifold` when `projx=True`), duplicate-checkpoint interpolation handling (skipping duplicate zero-width steps when `return_intermediates=False` and time gradients are inactive), non-finite `time_grid` rejection on concrete eager inputs, CPU checkpoint planning, boundary bypass for geodesic `interp`, and `torch.promote_types(time_grid.dtype, torch.float32)` fixed-step promotion (`#211`).
- `get_nearest_times` (`solver/utils.py`): passes contiguous operands to `torch.searchsorted` for warning-free `vmap` across all `in_dims` (`#204`).
- Keep package `__all__` lists synchronized with actual imports whenever editing `__init__.py`.

### `flow_matching/utils/` and `flow_matching/utils/manifolds/`
- `CFGModelWrapper`: rejects reserved keys `("x", "t", "guidance_scale")` in `uncond_kwargs` (`ValueError`), requires opt-in `batched_extras=` to auto-concatenate unreplaced non-scalar tensor `extras` when `batched=True`, preserves common `-inf`/`+inf` entries in `mode="linear"`, and masks mutually-zero entries on positive-mass rows in `mode="log_prob"` (`#195`).
- `expand_tensor_like`: returns a zero-copy broadcast view when autograd is disabled and not JIT-tracing (keeping an `O(B)` `.clone()` when grad is enabled or under `torch.jit.trace`, `#205`).
- Every `Manifold` subclass implements `expmap`, `logmap`, `projx`, `proju` (plus gradient-safe `dist()` and optional closed-form `geodesic_and_velocity()`) and must remain compatible with `torch.func.vmap` and `torch.func.jvp`.
- Built-in manifolds include `Euclidean`, `Sphere`, `FlatTorus`, `SO3`, `PoincareBall`, and `ProductManifold` (which batches contiguous runs of unmodified `Euclidean`, `FlatTorus`, and equal-dimension `Sphere` factors—up to 8 per `Sphere` chunk—in eager mode; `SO3` and `PoincareBall` are not batched).
- `Sphere`: `dist` uses a fused `torch.linalg.vector_norm` `2 * atan2` fast path for eager non-differentiated calls with `D > 1` (and `Sphere._angle` otherwise); `expmap` broadcasts `(x, u)` before norm evaluation, using an in-place `cos(r)` + `sin(r)/r` fast path for eager non-differentiated CPU/CUDA calls with `D > 1` and `r > eps`, and on differentiable/compiled/traced/`D <= 1` paths using normalized retraction for $r \le \text{eps}$, a scalar Taylor series for $\text{eps} < r \le 0.02$, `torch.sinc(r / torch.pi)` for $0.02 < r < 1.0$, and `torch.sin(r) / r` for $r \ge 1.0$ (`#200`); `EPS` overrides apply consistently across `expmap`, `logmap`, and `geodesic_and_velocity` (post-class `cls.EPS` reassignment is tracked under `torch.compile` on PyTorch `>= 2.5`).
- `SO3` & `PoincareBall`: `SO3.projx` uses zero-sync 4x4 Davenport cyclic Jacobi (`#198`); `PoincareBall` rescales onto the open ball, promotes non-unit curvature `c != 1.0` math to `float64` (off MPS), masks non-finite `x`/`u` rows to `NaN` in `proju`, handles empty event dims, and defines `extra_repr`; both share `_TrackedOverrideMixin` (`#198`).
- `FlatTorus`: lives on half-open $[0, 2\pi)^D$; `logmap` uses `atan2(sin(y - x), cos(y - x))` for shortest signed displacement across the $0 / 2\pi$ seam.
- **Older PyTorch `torch.compile` construction note:** Instantiate `Sphere()`, `Euclidean()`, `SO3()`, and `PoincareBall()` outside compiled functions on PyTorch `2.1–2.3` (`#181`, `#182`, `#198`).

## Numerics, Performance & Public API Checklist

- **Event shapes:** Support arbitrary non-batch event shapes `(B, D)`, `(B, L, D)`, and `(B, C, H, W)`. Never assume states are 2-D `(B, D)`.
- **Boundary stability:** Prefer `-torch.expm1(-T)` over `1 - torch.exp(-T)`, `torch.expm1(log_p)` over `torch.exp(log_p) - 1`, `torch.log1p` / `F.softplus` over unstable SNR squaring, and `torch.where` masking before `0 * (-inf)`. Verify both forward values and reverse-mode autograd gradients at $t = 0$, $t = 1$, coincident points ($x = y$), and zero tangents ($u = 0$).
- **Device, dtype & compile:** Preserve input `dtype` and `device`, use `register_buffer` for persistent tensors on `nn.Module`/`Solver` subclasses, avoid per-step GPU-CPU syncs (`.item()`, `tensor.sum() > 0`, `t in time_grid`), and keep core `ProbPath`, `Scheduler`, and `Loss` forward paths compatible with `torch.compile(..., fullgraph=True)`.
- **Public API & docs:** Whenever you add, rename, or change a public class/function/parameter in `flow_matching/`:
  1. Update `__all__` in the package's `__init__.py`.
  2. Keep Google-style docstrings strictly valid for `pydoclint --style=google flow_matching` (`Args`, `Returns`, `Raises` must match signature).
  3. Update the matching `.rst` file in `docs/source/` (see [docs/AGENTS.md](../docs/AGENTS.md)).
