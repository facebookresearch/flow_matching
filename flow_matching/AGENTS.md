# AGENTS.md — `flow_matching/` Core Library

Installable PyTorch package implementing *Flow Matching Guide and Code* ([arXiv:2412.06264](https://arxiv.org/pdf/2412.06264)). Keep every module self-contained, well-typed, Google-docstring compliant (`pydoclint --style=google flow_matching`), and free of external dependencies beyond `numpy`, `torch`, `torchdiffeq`, and optional `tqdm`.

For full precision tables, endpoint `NaN` rules, and `torch.compile` compatibility matrices, see [docs/source/numerics_and_dtypes.rst](../docs/source/numerics_and_dtypes.rst).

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
  ├── cfm_loss.py            # ConditionalFlowMatchingLoss(_Loss)          ├── solver.py                # Solver(ABC, nn.Module)
  └── generalized_loss.py    # MixturePathGeneralizedKL(_Loss)             ├── utils.py                 # get_nearest_times
                                                                           ├── ode_solver.py            # ODESolver (torchdiffeq.odeint, exact & Hutchinson likelihood)
                                                                           ├── sde_solver.py            # SDESolver + velocity_to_score / score_to_velocity
                                                                           ├── discrete_solver.py       # MixtureDiscreteEulerSolver (CTMC Euler + divergence-free term)
                                                                           └── riemannian_ode_solver.py # RiemannianODESolver (euler, midpoint, rk4 + geodesic interp)
```

Do not introduce circular imports across layers (`utils` <- `path` <- `loss`/`solver`). Keep every package `__all__` synchronized with its imports.

## Module Contracts & Invariants

### `flow_matching/path/scheduler/`
- Every `Scheduler.__call__(t)` returns `SchedulerOutput(alpha_t, sigma_t, d_alpha_t, d_sigma_t)` matching `t.shape` and implements `snr_inverse(snr)` ($\text{snr} = \alpha_t / \sigma_t$). Every `ConvexScheduler` enforces $\sigma_t = 1 - \alpha_t$ ($\kappa_t \equiv \alpha_t$) and implements `kappa_inverse(kappa)`. All built-in schedulers support dynamic `fullgraph=True` `torch.compile`.
- **Precision & endpoints:**
  - `CosineScheduler` uses $\sin(\frac{\pi}{2}(1 - t))$ for exact zero at $t = 1$ and promotes half intermediates to `float32`.
  - `VPScheduler` validates real non-negative non-both-zero betas, handles `beta_min == 0`, declining schedules (`snr_inverse(0) = NaN`, cancellation-free derivatives near `t = 0`), extreme/subnormal betas (`T >= 1600` -> `alpha=0, sigma=1, d=0`), and casts integer `t` to default float dtype.
  - `PolynomialConvexScheduler` rejects bool/non-`int`/`float`/non-positive/non-finite `n`, evaluates half `t` (`n != 1`) in `float32` (powers `< 1` in `float64` off MPS; `n > float32.max` in `float64`), evaluates `float32` `n < 1` and every half `kappa_inverse` in `float64` off MPS, uses factored `n = 2, 3` forms and large-SNR `log1p` `snr_inverse`, and isolates `t = 0` backward graphs.
  - `LinearVPScheduler.snr_inverse` handles integers, complex inputs, and overflow via `torch.hypot` / asymptotics.
- **`ScheduleTransformedModel`:** evaluates $\bar{u}_r(x) = \frac{\dot{s}_r}{s_r} x + s_r \dot{t}_r u_{t_r}(x / s_r)$ with $t_r = \rho^{-1}(\bar{\rho}(r)), s_r = \bar{\sigma}_r / \sigma_{t_r}$. Fast-paths identical schedulers and unmodified built-in subclasses; passes floating/complex `x` to `self.model` in `x.dtype`; 0-D `r` promotes output with `(x.dtype, u_t.dtype)` while batched `r` (`r.ndim > 0`) promotes with `r.dtype`; accepts 0-D CPU `r` on CUDA/MPS; refreshes cached metadata on `__setattr__`/`__setstate__` (call `torch._dynamo.reset()` on PyTorch `2.1–2.3`). Positive-to-zero initial-SNR transforms (`VP -> Poly`) have a `1/r` singularity at `r = 0`; custom-scheduler indeterminate `0 / 0` endpoints remain `NaN`.
- **`time_samplers.py`:** `sample_logit_normal`, `sample_u_shaped`, `edm_time_grid`, `logsnr_time_grid` accept `Sequence[int]` shapes (rejecting byte-like types with `TypeError` and unsupported floating dtypes like `float8` with `ValueError`), enforce an unconditional 16-ULP strict-increase check covering both single and double rounding across all PyTorch versions, normalize subnormal VP betas and `T == 0 -> 1.0`, clamp only the upper side (`+700`) of `CosineScheduler` log-SNR inversion, honor instance inverse overrides (eager everywhere; compiled on PyTorch `>= 2.7`), and support dynamic `fullgraph=True` `torch.compile` (symbolic `num_steps` requires PyTorch `>= 2.6`).

### `flow_matching/path/`
- `ProbPath.assert_sample_shape(x_0, x_1, t)` checks `x_0.ndim >= 1`, `x_1.ndim >= 1`, `t.ndim == 1`, and matching `shape[0]` (`AssertionError`).
- **`AffineProbPath`:** `scheduler` is a property backed by `_scheduler` whose setter refreshes closed-form fast paths. Provides 6 conversions (`target_to_velocity`, `epsilon_to_velocity`, `velocity_to_target`, `epsilon_to_target`, `velocity_to_epsilon`, `target_to_epsilon`) with factored `CondOT`/`Poly` paths, half intermediate promotion to `float32`, cancellation-free `VP` `epsilon_to_velocity`, 0-D CPU `t`/`x_t` non-blocking transfer on CUDA/MPS, finite removable endpoint limits, and reverse-mode masking for undefined endpoint divisions (`t = 0` / `t = 1`; low-precision finite-coefficient overflow is not masked; compiled extreme-VP shared-input `x is epsilon` correction is enabled on PyTorch `>= 2.2`). Conversions align trailing singleton axes on `t` when `t.shape[0] in (target_shape[0], 1)` (`(B, 1)` + `(B,)` -> `(B,)`), raise `ValueError` for ambiguous mixed-rank operands or non-singleton trailing axes beyond rank `>= 1` operands, and support inline `torch.compile(fullgraph=True)`.
- **`GeodesicProbPath`:** `expmap(x_0, alpha_t * logmap(x_0, x_1))`, preserving mixed-rank event axes (including size-1 axes) and keeping `sample.t` as `(B, 1)` in the autograd graph; maps coincident finite endpoints under singular `d_alpha_t` to `0.0` velocity; isolates singular endpoint rows in backward; supports complex endpoints only on compatible custom manifolds (built-ins raise `TypeError`).
- **`MixtureDiscreteProbPath`:** requires `ConvexScheduler`. `sample()` draws `u < alpha_t` in `float64` off MPS (`float32` on MPS) selecting `x_1`. `posterior_to_velocity` promotes `float16`/`bfloat16` softmax appropriately, reads `scheduler_output.sigma_t` for jump rates, keeps size-independent right-aligned `t` broadcasting (`(K, 1, 1)` -> `(K, B, V)`, raising `ValueError` when `t.ndim > len(batch_shape)` with non-singleton last axis), zeroes exact point-mass `0 * inf -> 0` when concentrated **at `x_t`**, isolates singular-row backward grads, uses `-sum_{j != x_t} p_j` when `p_xt > 0.75`, and yields zero last-axis sum for **finite** rates (up to roundoff).
- **`ot_coupling.py` (`sinkhorn_plan`, `sample_ot_coupling`, arXiv:2412.06264 §4.9.2):** pure-PyTorch log-domain epsilon-scaling Sinkhorn with Altschuler-Weed-Rigollet rounding across 4 costs (`"sq_euclidean"`, `"euclidean"`, `"manifold_sq"`, `"manifold"`), `O(B * D)` `_SqEuclideanCdistFn` backward, `float64` off MPS for unnormalized `sq_euclidean` when `x_0.numel() <= 1M` or `B*B*D <= 16M` (and for normalized Euclidean with `reg < 1e-3`), zero CUDA syncs, and dynamic `fullgraph=True` `torch.compile` + `make_fx` support. Non-finite inputs give all-`NaN` plans in `sinkhorn_plan`, and raise `ValueError` in CPU eager `sample_ot_coupling` (all-`NaN` on non-CPU / compiled / `vmap`). `replace=True` keeps every `x_0[i]` once; `replace=False` samples `B` distinct **pairs** without replacement (Gumbel-top-k for `B > 4096`).

### `flow_matching/loss/`
- **`ConditionalFlowMatchingLoss`:** keyword-only constructor (`prediction_type` in `{"velocity", "x_1", "x_0"}`, optional `path: AffineProbPath`, optional `manifold: Manifold`, `loss_weight` in `{None, "uniform", "velocity_equivalent", "min_snr"}` or callable `w(t)`, `min_snr_gamma=5.0`, `eps=1e-5`, `reduction="mean"`). Registers an `nn.Module` `path.scheduler` as `_scheduler_module`. `forward(prediction, path_sample, *, mask=None)` disables autocast, validates complex/non-`Tensor` `x_t` (`TypeError`) when `manifold` is set (Riemannian mode), supports inference-mode tensors, accumulates half inputs in `float32` and returns `float32` (`float64` only when `prediction` or target is `float64`), does **not** call `manifold.proju`, sums exact Riemannian squared norms along `dim=-1` (`SO3` $\frac{1}{2}\|e\|_F^2$, `PoincareBall` conformal metric in `float64` off MPS, recursive `ProductManifold`), rescales extreme float masks with power-of-2 scaling, passes batch times verbatim to custom callable `loss_weight(t)`, and supports dynamic `fullgraph=True` `torch.compile`.
- **`MixturePathGeneralizedKL`:** evaluates $\ell_i = -\frac{\dot{\kappa}_t}{1 - \kappa_t}[p_{1|t}(x_t^i|x_t) - \delta_{x_1^i}(x_t^i) + (1 - \delta_{x_1^i}(x_t^i))\log p_{1|t}(x_1^i|x_t)]$. Eager mode (`_OnePassSoftmaxKLBracketFn`) runs one `F.softmax` and one full-vocab sum (`s_other = torch.where(xt_is_max, s_rest, s_rest + p_xt)`), frees `p` before backward, fuses backward NaN masking in place, and evaluates jump rates in `float64` off MPS; compiled/JIT/functorch/forward-AD calls use `_kl_bracket_pure`. **Always returns at least `float32`** across all reductions (`"mean"`, `"sum"`, `"none"`; `float64` when `logits` or `t` is `float64`). Masks `0/0`, `0 * (-inf)`, and `inf * 0` hazards and isolates unselected singular/all-`-inf` rows (including 1st-order forward-AD/`torch.func.grad`).

### `flow_matching/solver/`
- **Unified `preserve_time_dtype: Optional[bool] = None` across all 5 continuous solver entry points** (`ODESolver.sample` with/without `log_p0`, `ODESolver.compute_likelihood`, `SDESolver.sample`, `RiemannianODESolver.sample`):
  - `None` (default): passes `t` in the current **model input dtype** (`state_dtype`, or `float32` after Step 0 once `widen_model_input=True` widens half-precision `x` in plain `ODESolver.sample(..., log_p0=None)` and `RiemannianODESolver.sample`).
  - `False`: always casts `t` to `state_dtype`.
  - `True`: keeps wider integration `t` (`compute_dtype` in `ODESolver` — `float32` for half/`float32` states and `float64` for `float64` states; `promote(time_grid, compute_dtype)` in `SDESolver` and `RiemannianODESolver`).
- **`ODESolver`:** wraps `torchdiffeq.odeint`. `sample` supports ascending/descending `time_grid`, optional `log_p0`, `exact_divergence`, `batched_divergence` (64-coord chunked VJPs), `allow_unused_x`, `preserve_time_dtype`, and `widen_model_input`. `compute_likelihood` requires `time_grid` from `1.0` to `0.0` on `(B, D, ...)` states (`ndim >= 2`), evaluates `velocity_model` in `x_1.dtype`, integrates half states/`log_det` in `float32`, returns `x_0` in `x_1.dtype` and `log_likelihood` in `float32`. `float64` states promote `time_grid` to `float64`. Explicit fixed-step methods (`euler`, `midpoint`, `rk4`, `heun2`, `heun3`, `explicit_adams`) ignore `atol`/`rtol`; adaptive methods, `implicit_adams`, `fixed_adams`, and `method=None` validate them strictly. `explicit_adams` caps `max_order=5` (note Adams methods assume uniform steps and lose accuracy on nonuniform grids such as EDM). Under `python -O`, eager adaptive RK methods raise `FloatingPointError` on step underflow or non-finite states.
- **`SDESolver`:** continuous-time SDE sampler with standard-Gaussian affine `velocity_to_score` / `score_to_velocity` (§4.8.3; requires independent $X_0 \sim \mathcal{N}(0, I)$, so OT-coupled models need an explicit `score_model` for nonzero diffusion). Accepts real scalar or single-element `Tensor`/`np.ndarray` `step_size`, precomputes schedule tables, masks `LinearVP` outside `[-1, 1]`, skips `score_model` / inferred scores in eager mode whenever `g(t) == 0` under both `enable_grad=False` and `True`, and supports `vmap` and dynamic `fullgraph=True` `torch.compile` (including `step_size`).
- **`MixtureDiscreteEulerSolver`:** `@torch.no_grad()` CTMC Euler sampler expecting **post-softmax probabilities**. Validates `vocabulary_size`, `x_init`, `time_grid` in `[0, 1]`, floating `dtype_categorical`, `step_size`, `div_free`, and `source_distribution_p` (registered as a buffer, normalized once per `sample()` in `float64` when `|sum - 1| > 2^-10`; `nn.Module` `path.scheduler` registered as `_path_scheduler` with `_version = 2`). Draws `div_free == 0` uniforms in `float64` off MPS; uses entrance marginal `(1 - k_next) * p0 + k_next * p_{1|0}` at `k_t == 0` with `div_free > 0` on non-final steps (note the final step `i == n_steps - 1` always assigns `x_t = x_1` even when `time_grid[-1] < 1.0`). Keep changes free of per-step GPU-CPU syncs and `(B, L, V)` temporary buffers.
- **`RiemannianODESolver`:** supports `euler`, `midpoint`, `rk4` with `projx`/`proju`, promotes integer `x_init` to `>= float32` even with `projx=False`, promotes step times to `float64` for `float64` states, accumulates half states in `float32` (casting final state back to `x_init.dtype` only when `velocity_model` returns `x_init.dtype`; `return_intermediates=True` returns the promoted snapshot dtype whenever `t_discretization.dtype != x_init.dtype` or the model widened), skips duplicate zero-width steps on non-differentiable explicit grids, plans checkpoints on CPU, and wraps `tqdm` with `contextlib.closing`.
- **`get_nearest_times`:** passes contiguous operands to `torch.searchsorted` for warning-free `vmap` across all `in_dims`.

### `flow_matching/utils/` and `flow_matching/utils/manifolds/`
- **`CFGModelWrapper`:** rejects `("x", "t", "guidance_scale")` in `uncond_kwargs` (`ValueError`), requires opt-in `batched_extras=` to auto-concatenate unreplaced non-scalar tensor `extras` when `batched=True`, registers nested `uncond_kwargs` tensor leaves as non-persistent buffers (with legacy unpickling preserved), supports complex inputs in `mode="linear"` (`TypeError` in `mode="log_prob"`), retains exact `log(u)` for positive subnormals in `mode="log_prob"`, and supports `torch.compile(vmap(cfg))`.
- **`categorical(probs, rescale=False)`:** promotes CPU `float16` probabilities to `float32` before `torch.multinomial`, with opt-in `rescale: bool = False`.
- **`expand_tensor_like`:** zero-copy broadcast view when autograd is disabled and not JIT-tracing (`O(B)` `.clone()` otherwise); `AssertionError` for 0-D `expand_to`.
- **Manifolds (`Euclidean`, `Sphere`, `FlatTorus`, `SO3`, `PoincareBall`, `ProductManifold`, `geodesic()`):** implement `expmap`, `logmap`, `projx`, `proju`, gradient-safe `dist()`, and closed-form `geodesic_and_velocity()`, compatible with `vmap`, `jvp`, and `torch.compile`.
  - `ProductManifold` batches contiguous unmodified `Euclidean`, `FlatTorus`, equal-dim `Sphere`, `SO3`, and equal-`(dim, c)` `PoincareBall` runs (up to 8 per `Sphere`/`SO3`/`PoincareBall` chunk) in eager mode and honors factor instance `dist`/`expmap`/`logmap` overrides (call `torch._dynamo.reset()` on PyTorch `2.1–2.11` after mutating a factor `dist` override).
  - `Sphere`: `projx`/`proju` widen norms/dots (`fp16 -> fp32`, `bf16`/`fp32 -> fp64` off MPS, fused `out=` on large CUDA tensors); `projx` promotes integers, rejects complex (`TypeError`), and covers `~1e-154..1e154` in `float64`; `expmap`/`logmap`/`proju`/`geodesic_and_velocity` isolate non-finite rows to `NaN` and honor `EPS`/instance overrides.
  - `SO3`: `projx` uses zero-sync 4-sweep (`fp32`/half) or 5-sweep (`fp64`) disjoint block-Jacobi (pivoted Schur-complement refinement under grad/compile/functorch); `expmap` uses scale-safe Rodrigues.
  - `PoincareBall`: keeps moderate curvatures `1e-12 <= c <= 1e12` in `float32` for `projx`/`logmap`/`dist`/`geodesic_and_velocity` (`float64` off MPS for `expmap` `c != 1`, extreme `c`, and `float64` inputs) with `SymInt`-safe `D`-aware open-ball clamp.
  - `FlatTorus`: half-open $[0, 2\pi)^D$ with exact 64-bit integer wrapping off MPS and half-precision `logmap` seam promotion.
  - `Euclidean`: midpoint-anchored exact `t = 0, 1` geodesics, FP64 time promotion, and instance `expmap`/`logmap` override support.
  - **Older PyTorch `torch.compile`:** instantiate built-in manifolds outside compiled regions on PyTorch `2.1–2.3`.

## Numerics, Performance & Public API Checklist

- **Event shapes:** Support arbitrary non-batch event shapes `(B, D)`, `(B, L, D)`, and `(B, C, H, W)`.
- **Boundary stability:** Prefer `-torch.expm1(-T)`, `torch.expm1(log_p)`, `torch.log1p` / `F.softplus`, and `torch.where` masking before `0 * (-inf)`. Check both forward values and reverse-mode gradients at $t = 0$, $t = 1$, $x = y$, and $u = 0$.
- **Device, dtype & compile:** Preserve input `dtype`/`device`, use `register_buffer` for persistent tensors on `nn.Module`/`Solver` subclasses, avoid per-step GPU-CPU syncs, and keep core forward paths compatible with `torch.compile(..., fullgraph=True)`.
- **Public API & docs:** When adding or changing a public symbol, update `__all__`, keep Google-style docstrings `pydoclint`-clean, and update the matching `docs/source/flow_matching.*.rst` file.
