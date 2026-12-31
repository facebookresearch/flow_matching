Migration Guide (v1.x to v2.0)
==============================

This guide summarizes what is new, what changed, and how to update code written for
``flow_matching`` ``1.0.x`` (``1.0.10``) to the upcoming ``2.0`` release. For the full
precision, dtype, endpoint, and ``torch.compile`` contracts, see :doc:`numerics_and_dtypes`.

Prerequisites & Packaging
-------------------------

- Python ``>= 3.10`` (was ``>= 3.9`` in ``1.0.10``).
- PyTorch ``>= 2.1.2`` (if using PyTorch ``2.1.2``–``2.2.x``, pin ``numpy<2`` for PyTorch NumPy interop and ``scipy_solver``; PyTorch ``2.3+`` supports NumPy ``2.x``).
- ``torchdiffeq >= 0.2.4`` (required for ``"heun3"``).
- ``tqdm`` is optional for installation and required only when ``verbose=True``.
- **Packaging & public exports:** PEP 517 ``pyproject.toml`` build metadata (``setuptools>=66.1``), a PEP 561 ``py.typed`` marker, and ``packages`` restricted to ``flow_matching*``. Top-level ``flow_matching`` exports ``__version__``; all public classes and functions live in the subpackages' ``__all__`` (``flow_matching.loss``, ``flow_matching.path``, ``flow_matching.path.scheduler``, ``flow_matching.solver``, ``flow_matching.utils``, ``flow_matching.utils.manifolds``).
- Preserved ``1.0.10`` constructor order: existing positional argument order is preserved for compatibility (for example ``GeodesicProbPath(scheduler, manifold)`` vs. ``RiemannianODESolver(manifold, velocity_model)``); prefer keyword arguments when constructing both side by side.

What's New
----------

``flow_matching`` adds composable training, coupling, guidance, manifold, and sampling primitives while keeping the dependency footprint unchanged:

.. list-table:: New Primitives Since 1.0.10
   :header-rows: 1

   * - Capability
     - Symbols
     - Module
   * - Weighted & Riemannian CFM Loss
     - :class:`~flow_matching.loss.ConditionalFlowMatchingLoss`
     - :doc:`flow_matching.loss`
   * - Minibatch OT Coupling (Guide §4.9.2)
     - :func:`~flow_matching.path.sinkhorn_plan`, :func:`~flow_matching.path.sample_ot_coupling`
     - :doc:`flow_matching.path`
   * - Continuous-Time SDE Sampler & Score Conversions
     - :class:`~flow_matching.solver.SDESolver`, :func:`~flow_matching.solver.velocity_to_score`, :func:`~flow_matching.solver.score_to_velocity`
     - :doc:`flow_matching.solver`
   * - Classifier-Free Guidance Wrapper
     - :class:`~flow_matching.utils.CFGModelWrapper`
     - :doc:`flow_matching.utils`
   * - Time Samplers & Non-Uniform Inference Grids
     - :func:`~flow_matching.path.scheduler.sample_logit_normal`, :func:`~flow_matching.path.scheduler.sample_u_shaped`, :func:`~flow_matching.path.scheduler.edm_time_grid`, :func:`~flow_matching.path.scheduler.logsnr_time_grid`
     - :doc:`flow_matching.path.scheduler`
   * - New Riemannian Manifolds & Geodesic Helpers
     - :class:`~flow_matching.utils.manifolds.SO3`, :class:`~flow_matching.utils.manifolds.PoincareBall`, :class:`~flow_matching.utils.manifolds.ProductManifold`, :meth:`~flow_matching.utils.manifolds.Manifold.dist`, :meth:`~flow_matching.utils.manifolds.Manifold.geodesic_and_velocity`
     - :doc:`flow_matching.utils.manifolds`
   * - Forward Likelihoods & Batched Exact Divergence
     - :meth:`~flow_matching.solver.ODESolver.sample` (``log_p0``, ``batched_divergence``, ``allow_unused_x``)
     - :doc:`flow_matching.solver`

Minimal runnable tour of the new continuous training, coupling, guidance, SDE, and manifold primitives:

.. code-block:: python

    import torch
    from flow_matching.loss import ConditionalFlowMatchingLoss
    from flow_matching.path import CondOTProbPath, sample_ot_coupling
    from flow_matching.path.scheduler import (
        CondOTScheduler,
        logsnr_time_grid,
        sample_logit_normal,
    )
    from flow_matching.solver import SDESolver
    from flow_matching.utils import CFGModelWrapper, ModelWrapper
    from flow_matching.utils.manifolds import PoincareBall, ProductManifold, SO3


    class CondVelocityNet(ModelWrapper):
        def __init__(self, dim: int) -> None:
            super().__init__(torch.nn.Linear(dim + 2, dim))

        def forward(
            self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            t_in = t.expand(x.shape[0], 1) if t.ndim == 0 else t.reshape(-1, 1)
            y_in = y.expand(x.shape[0], -1)
            return self.model(torch.cat([x, t_in, y_in], dim=-1))


    # 1. Minibatch OT coupling + logit-normal time sampling + Min-SNR weighted x_1 loss
    path = CondOTProbPath()
    x_0, x_1 = sample_ot_coupling(torch.randn(8, 3), torch.randn(8, 3) + 1.0, reg=0.05)
    t = sample_logit_normal((8,), mean=0.0, std=1.0)
    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
    cfm_loss = ConditionalFlowMatchingLoss(
        prediction_type="x_1", path=path, loss_weight="min_snr", min_snr_gamma=5.0
    )
    loss_val = cfm_loss(torch.zeros_like(sample.x_1), sample)

    # 2. Classifier-free guidance + SDE sampling on a log-SNR grid
    base_net = CondVelocityNet(dim=3)
    cfg_net = CFGModelWrapper(
        base_net, uncond_kwargs={"y": torch.zeros(1, 1)}, guidance_scale=2.0
    )
    grid = logsnr_time_grid(4, scheduler=CondOTScheduler(), include_endpoints=True)
    sde_solver = SDESolver(velocity_model=cfg_net, scheduler=CondOTScheduler())
    with torch.no_grad():
        # Note: OT-coupled models should pass an explicit score_model for nonzero diffusion.
        sde_out = sde_solver.sample(
            x_init=torch.randn(4, 3),
            step_size=None,
            time_grid=grid,
            diffusion_coeff=0.0,
            y=torch.ones(4, 1),
        )

    # 3. Cartesian product of SO(3) rotations (9-D flattened 3x3) and PoincareBall(c=1.0)
    prod = ProductManifold((SO3(), 9), (PoincareBall(c=1.0), 3))
    p = prod.projx(0.2 * torch.randn(4, 12))
    q = prod.projx(0.2 * torch.randn(4, 12))
    dist = prod.dist(p, q)

Breaking and Behavior Changes
-----------------------------

1. Unified ``preserve_time_dtype`` and Half-Precision Solver Behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All continuous solvers (:class:`~flow_matching.solver.ODESolver`, :class:`~flow_matching.solver.SDESolver`,
and :class:`~flow_matching.solver.RiemannianODESolver`) now share ``preserve_time_dtype: Optional[bool] = None``
and accumulate ``float16`` / ``bfloat16`` states in ``float32``. ``ODESolver`` and ``SDESolver`` cast
returned samples back to ``x_init.dtype``; ``RiemannianODESolver`` casts the final state back to
``x_init.dtype`` only when ``velocity_model`` returns ``x_init.dtype`` (returning the wider accumulated
dtype if the model returns a wider/different floating dtype, even when ``widen_model_input=False``, and
returning the promoted snapshot dtype for ``return_intermediates=True`` whenever
``t_discretization.dtype != x_init.dtype`` or the model widened).

- Default (``preserve_time_dtype=None``): passes ``t`` in the current model input dtype
  (``x_init.dtype`` / ``x_1.dtype``, or ``float32`` once ``widen_model_input=True`` widens half ``x``
  in plain ``ODESolver.sample(..., log_p0=None)`` and ``RiemannianODESolver.sample``; ``t`` stays ``float32`` when
  a ``float64``-returning model widens ``x`` to ``float64``). For half-precision ``x_init``, ``RiemannianODESolver``
  passed ``float32`` ``t`` in ``1.0.10`` and now passes ``x_init.dtype`` ``t`` by default; pass
  ``preserve_time_dtype=True`` to keep ``float32`` stage times.
- When to pass ``preserve_time_dtype=True``: half precision can round interior stage times near
  endpoints (for example ``bfloat16(0.999) == 1.0``, causing ``1 / (1 - t)`` singularities) and can
  truncate or overflow gradients with respect to ``time_grid`` (or ``step_size`` in ``ODESolver``;
  ``SDESolver`` and ``RiemannianODESolver`` detach tensor ``step_size`` before planning). Pass
  ``preserve_time_dtype=True`` whenever your model needs ``float32``/``float64`` stage times or
  differentiable time grids.
- When to pass ``widen_model_input=False``: if a half-precision model (such as ``nn.Linear(...).half()``)
  returns ``float32`` (for example, to avoid overflow in a steep ``ScheduleTransformedModel``) yet requires
  half-precision ``x`` inputs on subsequent steps, pass ``widen_model_input=False`` on plain
  ``ODESolver.sample`` or ``RiemannianODESolver.sample``.
- ``ODESolver.compute_likelihood`` with half-precision ``x_1``: in ``1.0.10``, half-precision ``x_1``
  was converted to ``float32`` before calling ``velocity_model`` and returned ``float32`` ``x_0``.
  Now ``velocity_model`` receives ``x_1.dtype`` states (and ``x_1.dtype`` ``t`` under default
  ``preserve_time_dtype=None``), ``log_det`` accumulates in ``float32``, and the returned ``x_0``
  matches ``x_1.dtype`` while ``log_likelihood`` follows native promotion of ``log_det`` with ``log_p0``
  (``float32`` for half/``float32`` ``log_p0``, ``float64`` when ``log_p0`` returns ``float64``). To
  reproduce ``1.0.10`` behavior with a ``float32``-weight model, cast ``x_1`` explicitly:

.. code-block:: python

    import math
    import torch
    from flow_matching.solver import ODESolver
    from flow_matching.utils import ModelWrapper


    class FP32Velocity(ModelWrapper):
        def __init__(self) -> None:
            super().__init__(torch.nn.Linear(2, 2))  # float32 weights

        def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
            return self.model(x)


    def log_p0(x: torch.Tensor) -> torch.Tensor:
        return -0.5 * (x.square().sum(dim=1) + x.shape[1] * math.log(2.0 * math.pi))


    solver = ODESolver(FP32Velocity())
    x_1_half = torch.randn(4, 2, dtype=torch.float16)

    # Migration for float32-weight models receiving float16/bfloat16 x_1:
    x_0_fp32, log_lik = solver.compute_likelihood(
        x_1=x_1_half.float(), log_p0=log_p0, step_size=0.5, method="euler"
    )
    assert x_0_fp32.dtype == torch.float32 and log_lik.dtype == torch.float32

- **Consumed solver kwargs:** ``batched_divergence``, ``preserve_time_dtype``, and ``widen_model_input``
  are now consumed by the solvers instead of forwarded in ``**model_extras``.
- Default ``time_grid=None`` across all solvers: ``ODESolver.sample``, ``ODESolver.compute_likelihood``,
  ``MixtureDiscreteEulerSolver.sample``, and ``RiemannianODESolver.sample`` now default to
  ``time_grid: Optional[Tensor] = None`` (matching ``SDESolver.sample``), removing shared mutable default
  ``Tensor`` objects while preserving the default dtype active when ``flow_matching.solver`` was imported
  (``float32`` unless ``torch.set_default_dtype`` was called beforehand).
- ``RiemannianODESolver`` integer ``x_init``: integer ``x_init`` is now promoted to at least ``float32``
  for both ``projx=True`` and ``projx=False``.
- ``ODESolver`` ``float64`` grids & ``explicit_adams``: ``float64`` states automatically promote
  ``time_grid`` to ``float64``. Explicit fixed-step methods (``euler``, ``midpoint``, ``rk4``, ``heun2``,
  ``heun3``, ``explicit_adams``) ignore ``atol``/``rtol``, while adaptive methods, ``implicit_adams``,
  ``fixed_adams``, and ``method=None`` validate them strictly. ``explicit_adams`` caps ``max_order=5``
  for stability on uniform grids (see :doc:`numerics_and_dtypes` for the Adams uniform-step caveat).

2. ``AffineProbPath`` Column-``t`` Alignment and Mixed-Rank Broadcasting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``1.0.10``, passing a 2-D column time tensor ``t`` of shape ``(B, 1)`` together with 1-D operands
of shape ``(B,)`` cross-broadcast to ``(B, B)``. ``AffineProbPath`` conversions now treat trailing
singleton axes on ``t`` as per-sample times when ``t.shape[0]`` matches ``target_shape[0]`` or ``1``:

- ``velocity_to_target(v (B,), x_t (B,), t (B, 1))`` now returns shape ``(B,)`` (was ``(B, B)``).
- Shared vectors with ``D != B`` (``v (D,)``, ``t (B, 1)``) still broadcast to ``(B, D)``. If ``D == B``
  and you intend a shared vector rather than per-sample scalars, insert the leading singleton explicitly:
  ``v[None]`` of shape ``(1, D)``.
- Ambiguous mixed-rank operand pairs with non-scalar ``t`` and non-singleton trailing axes on ``t``
  beyond the operand rank (for rank ``>= 1`` operands) now raise ``ValueError``.
- ``AffineProbPath.scheduler`` is now a property backed by ``_scheduler`` whose setter re-derives
  closed-form fast paths (pickles storing ``scheduler`` still load).

.. code-block:: python

    import torch
    from flow_matching.path import CondOTProbPath

    path = CondOTProbPath()
    t_col = torch.full((4, 1), 0.5)

    # Per-sample 1-D operands with column t -> (4,)
    out_per_sample = path.velocity_to_target(torch.ones(4), torch.zeros(4), t_col)
    assert out_per_sample.shape == (4,)

    # Shared vector when D == B -> pass explicit leading singleton (1, 4) -> (4, 4)
    out_shared = path.velocity_to_target(torch.ones(1, 4), torch.zeros(1, 4), t_col)
    assert out_shared.shape == (4, 4)

3. ``MixturePathGeneralizedKL`` Return Dtype and Validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Return dtype:** :class:`~flow_matching.loss.MixturePathGeneralizedKL` now always accumulates and
  returns at least ``float32`` across all reductions (``"mean"``, ``"sum"``, and ``"none"``), preventing
  ``float16`` / ``bfloat16`` overflow (``float64`` logits or ``float64`` ``t`` return ``float64``;
  gradients keep input dtypes). ``1.0.10`` already returned ``float32`` for half logits with ``float32`` ``t``;
  code that asserted ``loss.dtype == torch.float16`` or ``torch.bfloat16`` (half ``t``) should expect ``torch.float32``.
- **Strict validation:** 0-D ``x_1``, ``logits.ndim < 2``, empty vocabulary, mismatched shapes, or
  ``t`` with shape outside ``(B,)``, ``(1,)``, or ``()`` raise ``ValueError``; ``bool`` or ``complex``
  ``t`` (or non-integer token dtypes / non-floating ``logits``) raise ``TypeError`` (real integer and
  floating ``t`` of shapes ``()``, ``(1,)``, or ``(B,)`` are accepted).

4. Discrete Path & ``MixtureDiscreteEulerSolver`` Changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``MixtureDiscreteProbPath.sample``: draws ``u < alpha_t`` in ``float64`` off MPS (``float32`` on
  MPS) selecting ``x_1`` (instead of ``u < sigma_t`` selecting ``x_0``), changing fixed-seed samples
  relative to ``1.0.10`` across all ``t`` dtypes, fixing the sampled target distribution where ``1 - t``
  previously rounded to ``1`` (for example ``bfloat16`` ``t = 2**-9``), and changing target probabilities
  for custom schedulers where ``sigma_t != 1 - alpha_t``.
- ``MixtureDiscreteProbPath.posterior_to_velocity``: built-in ``CondOTScheduler`` and
  ``PolynomialConvexScheduler`` now promote ``float16`` softmax to ``float32`` before rate scaling even
  when ``t`` is ``float16`` (preserving small tail rates; pass ``t.float()`` before calling if you need
  ``float32`` output with near-zero CTMC row-sum residual).
- ``MixtureDiscreteEulerSolver.sample``:

  - Keyword-only ``denoise_final_step: bool = True`` controls the final integration step: by default
    (``denoise_final_step=True``) the final step applies a terminal denoising jump (``x_t = x_1``) even
    when ``time_grid[-1] < 1.0``; pass ``denoise_final_step=False`` to run a regular CTMC Euler step on
    the final step instead (see :doc:`numerics_and_dtypes` for prefix-discretization alignment).
  - At ``k_t == 0`` with ``div_free > 0``, replaced the singular step with the per-coordinate entrance
    marginal ``(1 - k_next) * p0 + k_next * p_{1|0}``.
  - For ``div_free == 0``, draws uniforms and jump probabilities in ``float64`` off MPS (``float32`` on
    MPS), changing fixed-seed samples relative to ``1.0.10``.
  - When ``div_free > 0``, normalizes ``source_distribution_p`` once per ``sample()`` in ``float64``
    whenever ``|sum - 1| > 2**-10`` (sums within ``2**-10`` of ``1`` stay unchanged for sampling
    compatibility, and the registered ``source_distribution_p`` buffer retains the weights as passed in
    ``state_dict()``). Thus ``div_free`` rates no longer depend on the scale of unnormalized weights
    outside ``2**-10`` (Euler discretization error still applies).
  - Enforces strict ``TypeError`` / ``ValueError`` validation on ``vocabulary_size``, ``x_init``,
    ``time_grid`` within ``[0, 1]``, standard floating-point ``dtype_categorical`` (``None`` raises
    ``TypeError``), ``step_size``, ``div_free``, and ``source_distribution_p`` (note: omitting
    ``source_distribution_p`` when ``div_free > 0`` and passing a ``step_size`` greater than or equal
    to the ``time_grid`` span still raise ``AssertionError``).
  - Registers an ``nn.Module`` ``path.scheduler`` as ``_path_scheduler`` (legacy ``state_dict`` checkpoints
    still load cleanly via ``_version = 2``).

5. Schedulers, ``ScheduleTransformedModel``, and ``ConditionalFlowMatchingLoss``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``VPScheduler`` & ``PolynomialConvexScheduler`` validation: ``VPScheduler`` rejects ``bool``/0-D
  tensors (``TypeError``) and negative, non-finite, or both-zero betas (``ValueError``);
  ``PolynomialConvexScheduler`` rejects ``bool``, non-``int``/``float`` ``n``, and non-positive or
  non-finite ``n`` (raising an exception subclassing both ``ValueError`` and ``AssertionError``).
- **Precision upgrades:** ``PolynomialConvexScheduler`` evaluates half-precision ``t`` (``n != 1``) in
  ``float32`` (powers ``< 1`` in ``float64`` off MPS), evaluates every half-precision ``kappa_inverse`` in
  ``float64`` off MPS, and fixes declining-VP derivative cancellation near ``t = 0``. Integer ``uint8``
  times (and all integer times on ``VPScheduler``) cast to the default floating dtype.
- ``ScheduleTransformedModel``: passes floating/complex ``x`` to the wrapped model in ``x.dtype``
  (not promoted with ``r.dtype``); 0-D ``r`` promotes output with ``(x.dtype, u_t.dtype)``, whereas
  batched ``r`` (``r.ndim > 0``) promotes output with ``r.dtype``. Indeterminate ``0 / 0`` endpoints of
  custom schedulers remain ``NaN`` (start at a small ``r > 0`` or use a built-in scheduler).
- ``ConditionalFlowMatchingLoss`` checkpoints (pre-release builds only; the loss is new since ``1.0.10``):
  an ``nn.Module`` ``path.scheduler`` is registered as submodule ``_scheduler_module``; loading an older loss
  ``state_dict`` without it requires ``strict=False``.

6. Manifolds, ``expand_tensor_like``, and ``Solver`` ABC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``expand_tensor_like``: returns a zero-copy broadcast view when autograd is disabled and not
  JIT-tracing (in-place writes to ``input_tensor`` now affect the view under ``torch.no_grad()`` /
  ``torch.inference_mode()``); raises ``AssertionError`` for 0-D ``expand_to``.
- ``Solver.sample`` ABC: signature is now ``(x_init, step_size, *args, **kwargs)``; with ``py.typed``,
  static type checkers validate custom ``Solver`` subclasses against this signature.
- **Manifolds:** ``FlatTorus.projx`` and ``expmap`` wrap strictly into half-open ``[0, 2 * pi)``;
  ``Sphere.projx`` promotes integer inputs and rejects complex inputs (``TypeError``);
  ``Euclidean.logmap`` returns exact ``int64`` /
  ``float64`` for integers and rejects complex tensors (``TypeError``); ``geodesic()`` accepts a 0-D CPU
  scalar ``t`` with non-CPU endpoints on every manifold (plain ``Euclidean`` under ``torch.compile`` with
  ``vmap`` / ``jacfwd`` still needs ``t`` on the endpoint device; a 1-D cross-device ``t`` still raises
  ``RuntimeError``).

7. Examples Breaking Defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``examples/text/configs/config.yaml``: disables Weights & Biases by default
  (``logging.enable_wandb: False``, ``logging.entity: null``; was ``True`` / ``flows``). Pass
  ``logging.enable_wandb=True logging.entity=<your-entity>`` to enable W&B logging.
- ``examples/text/`` optimizer: ``cfg.optim.optimizer`` now requires the exact string ``"AdamW"``
  (``1.0.10`` ignored it and always used AdamW); relaunch a saved run with another value (such as ``adamw``)
  with ``optim.optimizer=AdamW``.
- ``examples/text/`` time scaling: ``configs/config.yaml`` now sets ``model.time_factor: 1000.0`` for new runs
  (``1.0.10`` used unscaled ``[0, 1]`` times). Resuming or evaluating a ``1.0.10`` run with the example scripts
  reads its saved config, which has no ``time_factor`` entry (so ``1.0``), and the weights load strictly as
  before; do not pass ``model.time_factor`` on resume (``run_train.py`` rejects ``model.*`` overrides other
  than ``model.compile``). Only a model built with ``time_factor != 1.0`` (such as the new default ``1000.0``)
  cannot strictly load a ``1.0.10`` checkpoint (``RuntimeError`` for the missing ``_time_factor`` entry);
  build such a model with ``time_factor=1.0``.
- ``examples/image/`` & ``examples/text/`` ``time_factor``: mismatched ``_time_factor`` buffers in
  checkpoints raise ``ValueError`` (even with ``strict=False``).

Performance and Memory Trade-Offs vs. 1.0.10
--------------------------------------------

Hardening boundary numerics and eliminating silent overflows introduced measured trade-offs on some
paths alongside major memory reductions on others. See :doc:`numerics_and_dtypes` for the full paired
benchmark summary and tuning tips.
