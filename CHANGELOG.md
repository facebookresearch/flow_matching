# Change log

## [Unreleased]

### Breaking and behavior changes
- Minimum supported PyTorch version is now `>= 2.1.2` (#167).
- `AffineProbPath` conversions (#183) and `MixtureDiscreteProbPath.posterior_to_velocity` (#184) now raise `ValueError` for ambiguous mixed-rank operand shapes when `t` is non-scalar (where the lower-rank tensor could be read as either a batch or a shared tensor; insert missing axes explicitly with `v[:, None]` or `v[None]`; scalar `t` keeps standard right-aligned broadcasting), and reject unbacked data-dependent mixed-rank shapes at trace time.
- `expand_tensor_like` now raises `AssertionError` when `expand_to.ndim == 0` (scalar target), and `ProbPath.assert_sample_shape` raises `AssertionError` for 0-D endpoints (#186).
- `ODESolver` (#162) now validates boolean flags, `step_size`, and `time_grid` with `TypeError`/`ValueError`, and `RiemannianODESolver` (#188) validates `step_size` and `time_grid` with `TypeError`/`ValueError` (including under `python -O`).
- `VPScheduler` now requires real-number betas: 0-D tensors and `bool` raise `TypeError`; negative, non-finite, or both-zero betas raise `ValueError`; betas are stored as `float` (#138).
- `PolynomialConvexScheduler` now rejects `bool` or non-`float`/`int` `n` (e.g. NumPy `float32`/`int64` scalars) and non-positive or non-finite `n` with an exception that subclasses both `ValueError` and `AssertionError` (#152, #187); `n=True` previously acted as `n=1`.
- `MixtureDiscreteEulerSolver.sample` now raises `ValueError` for non-`torch.long` `x_init`, 0-D `x_init`, token IDs outside `[0, vocabulary_size)`, model outputs not shaped `(*x_t.shape, vocabulary_size)` (#123, #159), negative/non-finite/non-scalar `div_free`, non-positive/non-finite `step_size` (`TypeError` for `bool`/non-real `div_free` or `step_size`) (#159), and non-finite, negative, zero-sum, or CDF-overflowing `source_distribution_p` when `div_free > 0` (#147, #159); callable `div_free` is evaluated upfront before any model calls (#159).
- `MixtureDiscreteEulerSolver.sample` replaced the singular `k_t == 0` step when `div_free > 0` with the per-coordinate entrance marginal `(1 - k_next) * p0 + k_next * p_{1|0}` (#110), changing the `t = 0` transition probabilities relative to `1.0.10`; separately, fixed-seed RNG draw order changed for `div_free == 0` (#123), `div_free > 0` (#147), and `div_free > 0` at `t = 0` or on `float64` fixed-step grids (#159) while preserving the post-#110 transition law.
- `RiemannianODESolver.sample` now raises `ValueError` for `step_size <= 0`, 0-D, empty, or `(1, N)` `time_grid`, and NaN times when `return_intermediates=True` (previously returned `x_init` unchanged or raised other errors) (#125).
- `Sphere.dist` returns `NaN` for rows containing `inf` or `NaN` while rescaling large finite inputs (#132), whereas `Sphere.logmap` and `Sphere.expmap` mask non-finite and overflowing finite rows/tangent norms to `NaN` (never silent zeros) (#181); all three raise `TypeError` for complex inputs, and `Sphere.EPS` overrides now apply consistently across `expmap`, `logmap`, and `geodesic_and_velocity` (#181; previously ignored in `logmap` after #144; post-class `cls.EPS` reassignment is tracked under `torch.compile` on PyTorch `>= 2.5`).
- `FlatTorus.projx` and `FlatTorus.expmap` now wrap strictly into half-open `[0, 2 * pi)` (returning `0.0` instead of `dtype(2 * pi)`), and `Euclidean.logmap` returns exact `int64` for narrow integer pairs, `float64` for 64-bit integer pairs, and raises `TypeError` on complex tensors (#181).
- On older PyTorch versions, instantiate `Sphere()` / `Euclidean()` outside `torch.compile` regions on PyTorch `2.1–2.3` (#181) and `SO3()` / `PoincareBall()` outside `torch.compile` regions on PyTorch `2.1–2.4` (#182).
- `ODESolver.sample` and `ODESolver.compute_likelihood` now consume the `batched_divergence=` keyword themselves instead of forwarding it in `**model_extras` (#133).
- `MixturePathGeneralizedKL` now raises `ValueError` for 0-D `x_1`, `logits.ndim < 2`, empty vocabulary, or mismatched `x_1`/`x_t`/`t` shapes (#119, #172), and `TypeError` for non-integer token dtypes or non-floating `logits` (#172).
- `Solver.sample` changed its ABC signature to `(x_init, step_size, *args, **kwargs)`; with `py.typed`, static type checkers validate subclasses against this signature (#131).

### Core library features and fixes
- Added `SO3` and `PoincareBall` Riemannian manifolds with `dist()`, `geodesic_and_velocity()`, and full Sphinx API docs (#182).
- Added continuous-time `SDESolver` and standard-Gaussian affine `velocity_to_score` / `score_to_velocity` conversions (#178).
- Added `CFGModelWrapper` for classifier-free guidance and time-sampling distributions / non-uniform inference grids (`sample_logit_normal`, `sample_u_shaped`, `edm_time_grid`, `logsnr_time_grid`) (#170).
- Batched contiguous runs of unmodified `Euclidean`, `FlatTorus`, and equal-dimension `Sphere` factors (up to 8 per `Sphere` chunk) in `ProductManifold` (`4.5×–7.6×` CUDA speedup on the `fp32`, `B = 131072`, `Sphere(3) × 64` benchmark) (#174).
- Fixed `Sphere`, `FlatTorus`, `Euclidean`, and `geodesic()` boundary, overflow, 2nd-order gradient, half-open seam, integer precision, and `EPS` compile numerics (#181).
- Fixed aligned low-precision `expm1` cancellation (using one `softmax` per eager pass, with `float16` promoted), integer token dtypes, and shape validation in `MixturePathGeneralizedKL` (#172).
- Hardened scheduler endpoint backward isolation (`PolynomialConvexScheduler`, `VPScheduler`, `LinearVPScheduler`), `PolynomialConvexScheduler` finite `n` validation, and half-precision `snr_inverse` promotion on concrete `CondOTScheduler`/`PolynomialConvexScheduler` (use a subclass or mixin for custom compiled `kappa_inverse`) (#187), plus fixed `PolynomialConvex` `r = 0`, `VP`-to-`LinearVP` `r = 1`, and custom `ConvexScheduler` `r = 1` in `ScheduleTransformedModel` (#173).
- Fixed mixed-rank batch and time broadcasting in `AffineProbPath` (#183) and `MixtureDiscreteProbPath` (#184) (preserving batch axis 0 in both `sample()` methods even when `B == L`) and validated `expand_to.ndim >= 1` in `expand_tensor_like` (#186).
- Optimized `ODESolver` Hutchinson VJP and zero-copy batched divergence diagonal (#158), validated `ODESolver` flags/grids under `python -O` (#162), kept final selection and `time_grid` transfer inside `set_grad_enabled` (#176), eliminated per-step CUDA syncs on built-in schedules and infinite-rate hazards in `MixtureDiscreteEulerSolver` (#159), fixed `RiemannianODESolver` `enable_grad` inside `no_grad` and live fixed-step `time_grid` gradients (#188), and optimized `get_nearest_times` to $O((N + M) \log M)$ (#163).
- Added PEP 561 `py.typed` typing marker, fixed `Solver` and `ProbPath` ABC signatures, and enforced `mypy` on `flow_matching/` in CI (#131).
- Added consistent gradient-safe geodesic distance `Manifold.dist()` across `Manifold`, `Euclidean`, `FlatTorus`, and `ProductManifold`, and updated `Sphere.dist` for non-finite and complex inputs (#132).
- Added closed-form `Manifold.geodesic_and_velocity()` fast path for `GeodesicProbPath` (preserving `torch.func.jvp` fallback for custom manifolds) (#144).
- Added opt-in chunked `batched_divergence=True` exact-divergence mode to `ODESolver.sample` and `ODESolver.compute_likelihood` (#133).
- Eliminated vocab-sized transition-update temporary buffers in `MixtureDiscreteEulerSolver` for `div_free == 0` (#123) and `div_free > 0` (#147).
- Optimized `MixtureDiscreteProbPath.posterior_to_velocity` to avoid `int64` `F.one_hot` allocations on eager paths (#146) and supported all integer token dtypes (`int8`–`int64`, `uint8`–`uint64`) with explicit `TypeError` validation (#139).
- Optimized `MixturePathGeneralizedKL` by gathering `x_t` before `exp` to avoid allocating a full `(B, ..., V)` probability buffer (#119; eager path later updated to one `softmax` per eager pass with `float16` promoted in #172).
- Planned `RiemannianODESolver` checkpoints once on CPU and bypassed boundary geodesic `interp` (#149), and fixed duplicate-checkpoint interpolation NaNs and `Optional[float]` `step_size` typing (#125).
- Hardened `VPScheduler` parameter validation, declining-schedule forward/`snr_inverse` stability, and removable `0/0` NaN at `t = 1` when `beta_min = 0` (#138, #145).
- Fixed several removable endpoint singularities at `r = 1.0` in `ScheduleTransformedModel` (#129), infinite SNR (`t = 1`) in `ConvexScheduler.snr_inverse` (#128), and sign preservation at `-inf` in `LinearVPScheduler.snr_inverse` (#130).
- Fixed `get_nearest_times` on `float16`, `bfloat16`, integer, and mixed dtypes (#127), added 1-D probability support and shape validation in `categorical()` (#126), and added 0-D scalar time support and rank validation in `geodesic()` (#135).
- Replaced runtime validation `assert` statements with explicit `AssertionError` raises (and `typing.cast` for internal type narrowing) and added `python -O` CI verification (#152).
- Added `ProductManifold` for Cartesian products of Riemannian manifolds with dimension validation and `torch.func.vmap`/`jvp` support (`68d3273`, closes #60).
- Added forward sampling likelihoods (`ODESolver.sample(..., log_p0=...)`), opt-in zero-spatial-Jacobian support (`allow_unused_x=True`), and `retain_graph`/`allow_unused` options on `gradient()` (#118).
- Hardened `Sphere.dist`/`logmap`/`expmap` (including `float16`/`bfloat16` epsilon tables), used the complementary sine formula `sin(pi/2 * (1 - t))` in `CosineScheduler` for exact zero at `t = 1.0`, stabilized `LinearVPScheduler.snr_inverse` for large SNR, and synchronized `flow_matching.solver.__all__` (#117).
- Fixed multidimensional exact divergence, `time_grid` device placement, pure `float64` likelihoods, and `float32` ODE integration for `float16`/`bfloat16` states in `ODESolver.compute_likelihood`, and pinned `torchdiffeq>=0.2.4` (#108).
- Fixed missing `t_init` offset and internal grid dtype promotion in `RiemannianODESolver`, and stabilized `VPScheduler` near `t = 1` and for `beta_min == beta_max` via `-expm1(-T)` and `logaddexp` (#109).
- Fixed singular `k_t == 0` discrete sampling with `div_free > 0` using the per-coordinate entrance marginal, planned deduplicated checkpoints once on CPU, validated nondecreasing explicit grids, and fixed `source_distribution_p` device placement and `verbose=True` with `step_size=None` (#110).
- Broadcast per-example 1-D schedule coefficients in `AffineProbPath` (subsequently replaced in conversions by explicit mixed-rank axis alignment and rank unsqueezing in #183) and `ScheduleTransformedModel` (#93).
- Masked `0 * (-inf)` terms in `MixturePathGeneralizedKL` with `torch.where` (#95).
- Fixed 1st-order zero-tangent gradients in `Sphere.expmap` with `torch.sinc` (#97).
- Fixed higher-rank manifold tensor sampling in `GeodesicProbPath.sample` (#100) and `target_to_epsilon` docstring (#90).
- Fixed `ODESolver.compute_likelihood` gradient propagation with `enable_grad=True` and added `examples/2d_cnf_maximum_likelihood.ipynb` (#91).
- Detached intermediate likelihood tensors when `enable_grad=False` (#76), merged conditional flow matching into `examples/standalone_flow_matching.ipynb` and removed `einops` from that notebook (#74, #81), and fixed docstring escape `SyntaxWarning`s (#42).

### Examples, testing, CI, security, and documentation
- Added `examples/2d_rectified_flows.ipynb` for 2D Reflow (Rectified Flows) few-step generation (#148, addresses #86) and added it to the Sphinx notebook gallery, root `README.md`, and `examples/AGENTS.md` (#220).
- Added `examples/2d_multimodal_flow_matching.ipynb` for 2D multimodal (discrete + continuous) Flow Matching with its Sphinx gallery card (#218), and listed it in `examples/AGENTS.md` (#220).
- Added `MANIFEST.in` for clean sdists, verified sdist and `torch>=2.1.2` in CI, tightened core `mypy`, and gated the coverage badge (#167); upgraded GPU CI workflows to `cu132` (`PyTorch >= 2.16`, zero skips, eager `bfloat16` + `float16` Inductor on T4 `sm_75`, `bfloat16` Inductor on `sm >= 80`, #168, #192); hardened `ci-extended.yaml`, `ci-python-optimized.yaml`, optional `tqdm` solver tests, and Sphinx directive security tests (#161, #169, #189, #190).
- Hardened image and text examples: contiguous SDPA in image UNet attention (#171), vectorized foreach EMA and `get_grad_norm_` (#175), image UNet checkpointing/dtypes/Fourier/submitit and CLI validation (#165, #180), checkpoint URL/peer-IP/redirect security and token redaction (#166), text masked generation/eval/Transformer dtypes/DDP cleanup/atomic checkpointing/config validation (#164, #177, #191), and 2D example notebook fixes (#185).
- Added `examples/2d_riemannian_flow_matching_product_manifold.ipynb` for Riemannian Flow Matching on $S^2 \times S^1$ (#124) and added it to the Sphinx notebook gallery (#160).
- Added configurable `time_factor` timestep scaling for continuous `[0, 1]` embeddings in image and text examples (#121, closes #17).
- Hardened `examples/image/` and `examples/text/` EMA, DDP, checkpoint, resume, URL, path, and W&B config serialization edge cases (#141, #142), fixed `examples/text/` `Rotary` cache invalidation on device/dtype changes (#143), and fixed $O(N^3)$ ReDoS in `wt_detokenizer` (#136).
- Removed `exec()` from `setup.py` and hardened Sphinx custom directives against XSS and SSRF (#140).
- Pinned GitHub Actions to commit SHAs with `persist-credentials: false` (#137), updated Actions via Dependabot (#154–#157), added extended CI (`ci-extended.yaml`, #150), enforced zero CPU/CUDA RNG leaks (`ci-rng-isolation.yaml`, #151), and enforced strict Sphinx `-W` builds, zero unexpected CUDA skips in GPU tests, and expanded `fullgraph=True` compile checks (#153).
- Updated `README.md` and Sphinx User Guide quickstarts with optimizer steps and endpoint/precision notes (#122), and synced `CHANGELOG.md` and the MeanFlows gallery card (#134).
- Added `examples/2d_mean_flows.ipynb` for 1-step and few-step MeanFlow generation (#120, closes #65) and added it to the Sphinx notebook gallery.
- Fixed `examples/text/` dataloader-state resume attribute lookup, checkpoint directory handling, ELBO time-grid drift, and `bfloat16` → `float32` loss precision (#116).
- Fixed `examples/image/` evaluation `rtol` lookup, checkpoint save/load, `EMA.train` default/return value, `UNetModel` `extra`-dict mutation, and checkpoint loading notebook (#115).
- Added runnable Sphinx User Guide covering continuous, discrete, and Riemannian workflows and fixed missing/copy-pasted API docstrings (#114).
- Required Python `>=3.10`, upgraded `black` to `26.10.1`, and restricted wheel packaging to `flow_matching*` (#112).
- Expanded unit, analytic oracle, CUDA parity, `torch.compile`, and example smoke tests (`>=95%` CI coverage gate; `99%` at #105) (#105).
- Added scoped `AGENTS.md` guides for repository navigation (#106).
- Upgraded GitHub Actions CI with parallel lint, multi-version CPU matrix, wheel/sdist packaging checks, dedicated CUDA T4 unit tests, path-scoped notebook CI, and gated read-only docs builds (#107).
- Updated `README.md`, `examples/README.md`, `examples/text/README.md`, `RELEASE.md`, and Sphinx API documentation to cover all public exports, feature the top-level gallery notebooks, and build with zero Sphinx warnings (#113).

## [1.0.10] - 2024-12-18

- Minor release (`__version__ = "1.0.10"`).

## [1.0.9] - 2024-12-10

- Initial public PyPI release accompanying *Flow Matching Guide and Code* (arXiv:2412.06264).
