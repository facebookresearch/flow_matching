# Change log

## [Unreleased]

### Core library fixes
- Fixed multidimensional exact divergence, `time_grid` device placement, pure `float64` likelihoods, and `float32` ODE integration for `float16`/`bfloat16` states in `ODESolver.compute_likelihood`, and pinned `torchdiffeq>=0.2.4` (#108).
- Fixed missing `t_init` offset and internal grid dtype promotion in `RiemannianODESolver`, and stabilized `VPScheduler` near `t = 1` and for `beta_min == beta_max` via `-expm1(-T)` and `logaddexp` (#109).
- Fixed singular `k_t == 0` discrete sampling with `div_free > 0` using the per-coordinate entrance marginal, planned deduplicated checkpoints once on CPU, validated nondecreasing explicit grids, and fixed `source_distribution_p` device placement and `verbose=True` with `step_size=None` (#110).
- Broadcast per-example 1-D schedule coefficients with `unsqueeze_to_match` in `AffineProbPath` and `ScheduleTransformedModel` (#93).
- Masked `0 * (-inf)` terms in `MixturePathGeneralizedKL` with `torch.where` (#95).
- Fixed 1st-order zero-tangent gradients in `Sphere.expmap` with `torch.sinc` (#97).
- Fixed higher-rank manifold tensor sampling in `GeodesicProbPath.sample` (#100) and `target_to_epsilon` docstring (#90).
- Fixed `ODESolver.compute_likelihood` gradient propagation with `enable_grad=True` and added `examples/2d_cnf_maximum_likelihood.ipynb` (#91).
- Detached intermediate likelihood tensors when `enable_grad=False` (#76), merged conditional flow matching into `examples/standalone_flow_matching.ipynb` and removed `einops` from that notebook (#74, #81), and fixed docstring escape `SyntaxWarning`s (#42).

### Testing, CI, and documentation
- Expanded unit, analytic oracle, CUDA parity, `torch.compile`, and example smoke tests (`>=95%` CI coverage gate; `99%` whole-package line and combined line+branch coverage) (#105).
- Added scoped `AGENTS.md` guides for repository navigation (#106).
- Upgraded GitHub Actions CI with parallel lint, multi-version CPU matrix, wheel/sdist packaging checks, dedicated CUDA T4 unit tests, path-scoped notebook CI, and gated read-only docs builds (#107).
- Updated `README.md`, `examples/README.md`, `examples/text/README.md`, `RELEASE.md`, and Sphinx API documentation to cover all public exports, feature all 7 notebooks, and build with zero Sphinx warnings.

## [1.0.10] - 2024-12-18

- Minor release (`__version__ = "1.0.10"`).

## [1.0.9] - 2024-12-10

- Initial public PyPI release accompanying *Flow Matching Guide and Code* (arXiv:2412.06264).
