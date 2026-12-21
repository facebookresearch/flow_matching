# Change log

## [Unreleased]

### Core library features and fixes
- Added PEP 561 `py.typed` typing marker, fixed `Solver` and `ProbPath` ABC signatures, and enforced `mypy` on `flow_matching/` in CI (#131).
- Added consistent gradient-safe geodesic distance `Manifold.dist()` across `Manifold`, `Euclidean`, `Sphere`, `FlatTorus`, and `ProductManifold` (#132).
- Added closed-form `Manifold.geodesic_and_velocity()` fast path for `GeodesicProbPath` (preserving `torch.func.jvp` fallback for custom manifolds) (#144).
- Added opt-in chunked `batched_divergence=True` exact-divergence mode to `ODESolver.sample` and `ODESolver.compute_likelihood` (#133).
- Optimized `MixtureDiscreteEulerSolver` with an $O(1)$ `div_free == 0` fast path (#123) and eliminated vocab-sized rate buffers for `div_free > 0` (#147).
- Optimized `MixtureDiscreteProbPath.posterior_to_velocity` to avoid `int64` `F.one_hot` allocations on eager paths (#146) and supported all integer token dtypes (`int8`–`int64`, `uint8`–`uint64`) with explicit `TypeError` validation (#139).
- Optimized `MixturePathGeneralizedKL` by gathering `x_t` before `exp` to avoid allocating a full `(B, ..., V)` probability buffer (#119).
- Planned `RiemannianODESolver` checkpoints once on CPU and bypassed boundary geodesic `interp` (#149), and fixed duplicate `time_grid` NaNs and `Optional[float]` `step_size` typing (#125).
- Hardened `VPScheduler` parameter validation, declining-schedule forward/`snr_inverse` stability, and removable `0/0` NaN at `t = 1` when `beta_min = 0` (#138, #145).
- Fixed `r = 1.0` forward and backward NaNs in `ScheduleTransformedModel` (#129), infinite SNR (`t = 1`) in `ConvexScheduler.snr_inverse` (#128), and sign preservation at `-inf` in `LinearVPScheduler.snr_inverse` (#130).
- Fixed `get_nearest_times` on `float16`, `bfloat16`, integer, and mixed dtypes (#127), added 1-D probability support and shape validation in `categorical()` (#126), and added 0-D scalar time support and rank validation in `geodesic()` (#135).
- Replaced runtime validation `assert` statements with explicit `AssertionError` raises (and `typing.cast` for internal type narrowing) and added `python -O` CI verification (#152).
- Added `ProductManifold` for Cartesian products of Riemannian manifolds with dimension validation and `torch.func.vmap`/`jvp` support (`68d3273`, closes #60).
- Added forward sampling likelihoods (`ODESolver.sample(..., log_p0=...)`), opt-in zero-spatial-Jacobian support (`allow_unused_x=True`), and `retain_graph`/`allow_unused` options on `gradient()` (#118).
- Hardened `Sphere.dist`/`logmap`/`expmap` (including `float16`/`bfloat16` epsilon tables), used the complementary sine formula `sin(pi/2 * (1 - t))` in `CosineScheduler` for exact zero at `t = 1.0`, stabilized `LinearVPScheduler.snr_inverse` for large SNR, and synchronized `flow_matching.solver.__all__` (#117).
- Fixed multidimensional exact divergence, `time_grid` device placement, pure `float64` likelihoods, and `float32` ODE integration for `float16`/`bfloat16` states in `ODESolver.compute_likelihood`, and pinned `torchdiffeq>=0.2.4` (#108).
- Fixed missing `t_init` offset and internal grid dtype promotion in `RiemannianODESolver`, and stabilized `VPScheduler` near `t = 1` and for `beta_min == beta_max` via `-expm1(-T)` and `logaddexp` (#109).
- Fixed singular `k_t == 0` discrete sampling with `div_free > 0` using the per-coordinate entrance marginal, planned deduplicated checkpoints once on CPU, validated nondecreasing explicit grids, and fixed `source_distribution_p` device placement and `verbose=True` with `step_size=None` (#110).
- Broadcast per-example 1-D schedule coefficients with `unsqueeze_to_match` in `AffineProbPath` and `ScheduleTransformedModel` (#93).
- Masked `0 * (-inf)` terms in `MixturePathGeneralizedKL` with `torch.where` (#95).
- Fixed 1st-order zero-tangent gradients in `Sphere.expmap` with `torch.sinc` (#97).
- Fixed higher-rank manifold tensor sampling in `GeodesicProbPath.sample` (#100) and `target_to_epsilon` docstring (#90).
- Fixed `ODESolver.compute_likelihood` gradient propagation with `enable_grad=True` and added `examples/2d_cnf_maximum_likelihood.ipynb` (#91).
- Detached intermediate likelihood tensors when `enable_grad=False` (#76), merged conditional flow matching into `examples/standalone_flow_matching.ipynb` and removed `einops` from that notebook (#74, #81), and fixed docstring escape `SyntaxWarning`s (#42).

### Examples, testing, CI, security, and documentation
- Added `examples/2d_riemannian_flow_matching_product_manifold.ipynb` for Riemannian Flow Matching on $S^2 \times S^1$ (#124) and added it to the Sphinx notebook gallery.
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
- Expanded unit, analytic oracle, CUDA parity, `torch.compile`, and example smoke tests (`>=95%` CI coverage gate; `99%` whole-package line and combined line+branch coverage) (#105).
- Added scoped `AGENTS.md` guides for repository navigation (#106).
- Upgraded GitHub Actions CI with parallel lint, multi-version CPU matrix, wheel/sdist packaging checks, dedicated CUDA T4 unit tests, path-scoped notebook CI, and gated read-only docs builds (#107).
- Updated `README.md`, `examples/README.md`, `examples/text/README.md`, `RELEASE.md`, and Sphinx API documentation to cover all public exports, feature the top-level gallery notebooks, and build with zero Sphinx warnings (#113).

## [1.0.10] - 2024-12-18

- Minor release (`__version__ = "1.0.10"`).

## [1.0.9] - 2024-12-10

- Initial public PyPI release accompanying *Flow Matching Guide and Code* (arXiv:2412.06264).
