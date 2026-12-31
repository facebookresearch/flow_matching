# AGENTS.md — `tests/` Suite

Guide for writing, running, and reviewing tests in `flow_matching`.

## Directory Layout

Every subdirectory under `tests/` **must** contain an `__init__.py` file so `python -m unittest discover tests -v` discovers it.

```
tests/
├── __init__.py
├── test_compile_and_device.py      # CPU/CUDA parity, CUDA solvers, torch.compile
├── test_core_branch_coverage.py    # Whole-package branch coverage regression suite
├── test_no_runtime_asserts.py      # python -O runtime validation checks
├── test_postmerge_v2_polish.py     # Cross-module solver/path/geodesic regression suite
├── test_typing_and_package.py      # PEP 561 py.typed, ABC typing & downstream mypy --strict across all 45 public exports
├── test_*.py                       # Targeted regression suites (affine batch, discrete checkpoints, generalized KL, manifolds & schedulers hardening, Riemannian time origin, sphere expmap, tensor likelihood trace, VP conditioning)
├── examples/                       # Example smoke, checkpoint/text security, DDP/real-deps, notebook math, image/text reliability & UNet hardening, Rotary & time-factor tests
├── loss/                           # test_cfm_loss.py, test_generalized_loss.py, test_generalized_kl_expm1_validation.py
├── path/                           # Path, scheduler, schedule_transform, time_samplers, ot_coupling, geodesic fast path, mixture broadcast/dtypes, CPU scalar time & half subnormals
├── repo/                           # Community templates, repo hygiene, packaging/sdist, setup/docs security, workflow security
├── solver/                         # ODE (incl. batched_divergence, explicit_adams, adaptive nonfinite, validation), SDE (incl. precompute & compile), discrete (incl. fast paths, lifecycle & normalization), Riemannian (incl. vmap & validation), get_nearest_times
└── utils/                          # Manifolds (SO3, PoincareBall, FlatTorus, Sphere, Euclidean, ProductManifold, dist & hardening), CFGModelWrapper, utils, categorical
```

Place new tests in the matching subdirectory and write them as `unittest.TestCase` subclasses (with `self.subTest(...)`) so they run identically under both `unittest` and `pytest`.

## Commands

```bash
# Exact CI test + whole-package branch coverage run
coverage run --source=flow_matching --branch -m unittest discover tests -v
coverage report -m --precision=2 --fail-under=95

# Exact CI pytest run
pytest -q tests

# CPU-only + no C++ compiler check
CUDA_VISIBLE_DEVICES="" CXX=/nonexistent CC=/nonexistent python -m unittest tests/test_compile_and_device.py -v

# Single test file in isolation (verify zero test-order or RNG leaks)
python -m unittest tests/path/test_scheduler.py
CUDA_VISIBLE_DEVICES="" python -m unittest tests/path/test_scheduler.py

# Lint, formatting & type checks on tests (exact CI commands)
git ls-files -z -- '*.py' | xargs -0 ufmt check
flake8 flow_matching tests
mypy --ignore-missing-imports --follow-imports=silent --check-untyped-defs --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unused-configs flow_matching/
mypy --follow-imports=silent --warn-redundant-casts --no-implicit-optional --strict-equality --warn-unreachable tests/
```

## Mandatory Test Engineering Rules

1. **Independent math oracles only:** Never test a module against itself or another helper under test.
   - Schedulers: verify against independent scalar closed-form expressions, `torch.autograd.grad`, and central finite differences in `float64`.
   - ODE / Riemannian solvers: verify against closed-form trajectories (`x_init @ torch.matrix_exp(A).T`, great-circle rotation, wrapped torus displacement, $u(x,t)=2t \to x_0 + t^2$) and check order of convergence from `euler` -> `midpoint` -> `rk4`.
   - Likelihoods: test **non-zero divergence** flows ($u(x) = A x$ with $\operatorname{tr}(A) \ne 0$) and fixed-point $x_1 = 0$ Hutchinson probes.
   - Discrete CTMC: verify conditional outflow away from an already-correct token (covering both `div_free = 0` and `div_free > 0`), empirical marginal distributions, and `torch.multinomial` dtypes.
2. **Explicit tolerances:** Never rely on `torch.allclose`'s hidden default `rtol=1e-5` when asserting tight `atol=1e-12`; use `torch.testing.assert_close(..., rtol=0.0, atol=1e-12)`.
3. **Zero RNG state leaks (CPU and CUDA):**
   - CPU: wrap random draws in `with torch.random.fork_rng(devices=[]):` and seed `torch.default_generator.manual_seed(seed)` (never bare `torch.manual_seed`).
   - CUDA: wrap in `with torch.random.fork_rng(devices=[torch.cuda.current_device()]):` and call `torch.cuda.manual_seed(seed)`.
4. **Statistical headroom:** Give Monte Carlo tests **>= 5 sigma** headroom, counting discretization bias as well as sampling SE.
5. **Portable `torch.compile` testing:** Use `backend="aot_eager"` for CPU `fullgraph=True` tests, guard `backend="inductor"` with `@unittest.skipUnless(torch.cuda.is_available(), ...)` (gate CUDA `bfloat16` Inductor subtests on `sm >= 80` inside the test instead of skipping, so eager `bfloat16` and `float16` Inductor stay active on the T4 `sm_75` job, which allows zero skips), and call `torch._dynamo.reset()` in `finally:`.
6. **Bug-fix proof:** Every bug-fix PR must include a regression test that fails a behavioral assertion on the parent commit and passes after the fix.
7. **No optional third-party imports in core tests:** Guard or isolate example tests so missing `datasets`, `transformers`, `einops`, `omegaconf`, `torchvision`, or `torchmetrics` never breaks `unittest discover tests`, and clean up any temporary `sys.path` entries, the example modules they import into `sys.modules` (`models`, `training`, `data`, `logic`, `model`, `utils`), and PEP 420 namespace packages afterward.
8. **Environment, logging, warning, `sys.path`, and `-O` isolation:** CI enforces zero per-test `os.environ` leaks, zero `sys.path` leaks, zero root-logger handler mutations, zero `ResourceWarning` / `PytestUnraisableExceptionWarning` errors, and zero non-CUDA skips under `python -O`. Always use `self.assert*` instead of bare `assert`.
