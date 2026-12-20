# Change log

## [Unreleased]

### Core library features and fixes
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

### Examples, testing, CI, and documentation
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
