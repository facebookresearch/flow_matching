# AGENTS.md — `tests/` Suite

Guide for writing, running, and reviewing tests in `flow_matching`.

## Directory Layout

Every subdirectory under `tests/` **must** contain an `__init__.py` file so `python -m unittest discover tests -v` (used by `.github/workflows/ci.yaml`) discovers it.

```
tests/
├── __init__.py
├── test_compile_and_device.py  # CPU/CUDA parity, CUDA solvers, torch.compile
├── test_no_runtime_asserts.py  # python -O runtime validation checks
├── test_typing_and_package.py  # PEP 561 py.typed & ABC typing checks
├── test_*.py                   # Regression & coverage suites (affine batch, core branch coverage in `test_core_branch_coverage.py`, discrete checkpoints, generalized KL, manifolds & schedulers hardening, Riemannian time origin, sphere expmap, tensor likelihood trace, VP conditioning)
├── examples/                   # Example smoke, security, checkpoint hardening, DDP/real-deps, notebook math, image/text reliability & models, Rotary & time-factor tests
├── loss/                       # test_cfm_loss.py, test_generalized_loss.py, test_generalized_kl_expm1_validation.py
├── path/                       # Path, scheduler, schedule_transform, time_samplers, ot_coupling, geodesic fast path, mixture broadcast/dtypes/posterior_to_velocity
├── repo/                       # Repo hygiene, packaging/sdist, setup/docs security, workflow security
├── solver/                     # ODE (incl. batched_divergence & validation), SDE (incl. precompute), discrete (incl. fast paths & strict), Riemannian (incl. validation), get_nearest_times
└── utils/                      # Manifolds (incl. SO3, PoincareBall numerics in `test_poincare_r4_numerics.py`, FlatTorus dispatch/numerics in `test_flat_torus_r4_dispatch.py`/`test_flat_torus_r4_numerics.py`, ProductManifold, dist & numerics), CFGModelWrapper, utils, categorical
```

Place new tests in the matching subdirectory. Keep example smoke tests independent of optional training dependencies.

Write tests as `unittest.TestCase` subclasses (with `self.subTest(...)` for parameter matrices) so they run identically under both `python -m unittest discover tests -v` and `pytest -v tests`.

## Commands

```bash
# Exact CI test + whole-package branch coverage run
coverage run --source=flow_matching --branch -m unittest discover tests -v
coverage report -m --precision=2 --fail-under=95

# Exact CI pytest run
pytest -q tests

# CPU-only + no C++ compiler check (verified in CI on Python 3.12)
CUDA_VISIBLE_DEVICES="" CXX=/nonexistent CC=/nonexistent python -m unittest tests/test_compile_and_device.py -v

# Run a single test file in isolation (verify zero test-order or RNG dependencies)
python -m unittest tests/path/test_scheduler.py
CUDA_VISIBLE_DEVICES="" python -m unittest tests/path/test_scheduler.py

# Lint, formatting & type checks on tests (exact CI commands; pinned ufmt==2.3.0 / black==26.10.1 / usort==1.0.4)
git ls-files -z -- '*.py' | xargs -0 ufmt check
flake8 flow_matching tests
mypy --ignore-missing-imports --follow-imports=silent --check-untyped-defs --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unused-configs flow_matching/
mypy --follow-imports=silent --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unreachable tests/
```

## Mandatory Test Engineering Rules

1. **Independent math oracles only:** Never test a module against itself or another helper under test.
   - Schedulers: verify `alpha_t`, `sigma_t`, `d_alpha_t`, `d_sigma_t`, `kappa_inverse`, and `snr_inverse` against independent scalar closed-form expressions, `torch.autograd.grad`, and central finite differences in `float64`.
   - ODE / Riemannian solvers: test against closed-form trajectories (`x_init @ torch.matrix_exp(A).T`, great-circle rotation $(\cos\omega t, \sin\omega t, 0)$, wrapped torus displacement, time-dependent $u(x,t)=2t \to x_0 + t^2$) and check on smooth test problems that errors decrease from `euler` to `midpoint` to `rk4`.
   - Likelihoods: test **non-zero divergence** flows ($u(x) = A x$ with $\operatorname{tr}(A) \ne 0$, closed-form $\log p_1(x_1) = \log p_0(e^{-A}x_1) - \operatorname{tr}(A)$) and fixed-point $x_1 = 0$ Hutchinson probes so source-density gradients cannot mask a broken trace gradient.
   - Discrete CTMC: verify conditional outflow away from an already-correct token (distinguishing `div_free = 0` from `div_free > 0`), empirical marginal distributions, and actual `torch.multinomial` dtypes.
2. **Explicit tolerances:** Never rely on `torch.allclose`'s hidden default `rtol=1e-5` when asserting tight `atol=1e-12`. Use `torch.testing.assert_close(..., rtol=0.0, atol=1e-12)` (or explicit `rtol`).
3. **Zero RNG state leaks (CPU and CUDA):**
   - For CPU tests: wrap random draws in `with torch.random.fork_rng(devices=[]):` and seed **`torch.default_generator.manual_seed(seed)`** (never bare `torch.manual_seed`, which resets global CUDA RNG!).
   - For CUDA tests: wrap in `with torch.random.fork_rng(devices=[torch.cuda.current_device()]):` and call `torch.cuda.manual_seed(seed)`.
4. **Statistical headroom:** Give Monte Carlo tests **>= 5 sigma** headroom (accounting for both discretization bias and sampling SE) to reduce flake risk across PyTorch versions and CPU SIMD targets.
5. **Portable `torch.compile` testing:** Use `backend="aot_eager"` for CPU/portable `fullgraph=True` tests (no `g++` dependency on CPU CI runners), guard `backend="inductor"` with `@unittest.skipUnless(torch.cuda.is_available(), ...)` (and gate CUDA `bfloat16` Inductor on `torch.cuda.get_device_capability()[0] >= 8`, keeping eager `bfloat16` and `float16` Inductor active on T4 `sm_75` with zero skips), and call `torch._dynamo.reset()` in `finally:`.
6. **Bug-fix PR proof:** Every bug-fix PR must include a regression test that fails a behavioral assertion (not `ImportError`/`TypeError`) on the parent commit and passes after the fix.
7. **No optional third-party imports required in core tests:** The CI test jobs install their dependencies directly with `pip`. Guard or isolate any test touching `examples/` so missing `datasets`, `transformers`, `einops`, `omegaconf`, `torchvision`, or `torchmetrics` never breaks `unittest discover tests`. When adding example paths to `sys.path`, clean up both file-backed modules and PEP 420 namespace packages (`__path__`) afterward.
8. **Environment, logging, warning, and `-O` isolation:** CI (`ci-extended.yaml`, `gpu-tests.yaml`, `ci-python-optimized.yaml`) enforces zero per-test `os.environ` leaks, zero root-logger handler mutations, zero `ResourceWarning` / `PytestUnraisableExceptionWarning` errors, and zero non-CUDA skips under `python -O` with full dependencies. Always restore env vars, close file/socket handles, and use `unittest` assertions (`self.assert*`) instead of bare `assert` in tests.
