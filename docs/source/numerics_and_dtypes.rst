Numerics, Precision & Compile Guarantees
========================================

This reference documents the exact tensor shapes, dtype rules, endpoint contracts,
solver validation rules, ``torch.compile`` guidance, and performance/memory trade-offs
across ``flow_matching``.

Time Tensor Shapes
------------------

.. list-table:: Model and Path ``t`` Shape Conventions
   :header-rows: 1

   * - Component
     - ``t`` Shape Passed to Model / Produced
     - Notes
   * - :class:`~flow_matching.solver.ODESolver`, :class:`~flow_matching.solver.SDESolver`, :class:`~flow_matching.solver.RiemannianODESolver`
     - 0-D scalar ``()``
     - Expand to ``(B, 1)`` or broadcast inside ``ModelWrapper.forward``.
   * - :class:`~flow_matching.solver.MixtureDiscreteEulerSolver`
     - 1-D vector ``(B,)``
     - Matches batch dimension of ``x_t``.
   * - :meth:`~flow_matching.path.AffineProbPath.sample` / :meth:`~flow_matching.path.MixtureDiscreteProbPath.sample`
     - ``PathSample.t`` / ``DiscretePathSample.t`` has shape ``(B,)``
     - Preserves batch axis 0 even when ``B == L``.
   * - :meth:`~flow_matching.path.GeodesicProbPath.sample`
     - ``PathSample.t`` has shape ``(B, 1)``
     - ``ConditionalFlowMatchingLoss`` accepts both ``(B,)`` and ``(B, 1)``.

Unified ``preserve_time_dtype`` and ``widen_model_input`` Matrix
----------------------------------------------------------------

All continuous solvers accept ``preserve_time_dtype: Optional[bool] = None``.
Plain :meth:`~flow_matching.solver.ODESolver.sample` (with ``log_p0=None``) and
:meth:`~flow_matching.solver.RiemannianODESolver.sample` also accept ``widen_model_input: bool = True``,
which, after Step 0, passes ``x`` to ``velocity_model`` in the live integration state dtype (typically
``float32``, or ``float64`` when a ``float64`` velocity promotes a stage state) when ``float16`` /
``bfloat16`` states are integrated in ``float32`` and the model returns a wider or different floating dtype.

The table below lists the exact ``t.dtype`` delivered to ``velocity_model`` (and ``score_model``) along
with live ``x.dtype`` behavior:

.. list-table:: Exact ``t.dtype`` (and ``x.dtype``) Passed to Models
   :header-rows: 1

   * - Solver Entry Point
     - ``preserve_time_dtype=None`` (Default)
     - ``preserve_time_dtype=False``
     - ``preserve_time_dtype=True``
   * - ``ODESolver.sample(..., log_p0=None)``
     - Matches live ``x.dtype`` for non-half states; for half states, ``x_init.dtype`` at Step 0 and ``float32`` after ``widen_model_input=True`` widens ``x``
     - Always casts ``t`` to ``x_init.dtype`` (even if live ``x`` widens)
     - ``compute_dtype`` at Step 0 (``float32`` for half/``float32`` states, ``float64`` for ``float64`` states); if the model returns ``float64`` on a half/``float32`` state, ``torchdiffeq`` can promote subsequent stage ``x`` and ``t`` to ``float64``
   * - ``ODESolver.sample(..., log_p0=...)`` & ``ODESolver.compute_likelihood``
     - ``x`` and ``t`` both in ``state_dtype`` (no ``widen_model_input``)
     - ``x`` and ``t`` both in ``state_dtype``
     - ``x`` in ``state_dtype``; ``t`` in ``compute_dtype`` (``float32`` for half/``float32`` states, ``float64`` for ``float64`` states)
   * - ``SDESolver.sample``
     - ``x`` and ``t`` both in ``state_dtype`` (no ``widen_model_input``)
     - ``x`` and ``t`` both in ``state_dtype``
     - ``x`` in ``state_dtype``; ``t`` in ``promote(grid, compute)`` (``float32`` on ``float32`` grid with half/``float32`` states; ``float64`` whenever either ``time_grid`` or ``x_init`` is ``float64``)
   * - ``RiemannianODESolver.sample``
     - Non-half states keep ``t`` in ``state_dtype``; half states pass ``state_dtype`` before widening and ``float32`` once ``widen_model_input=True`` widens ``x`` (even if live ``x`` becomes ``float64``)
     - Always casts ``t`` to ``state_dtype`` (even if live ``x`` widens)
     - ``t`` in ``promote(grid, compute)`` (``float32`` on ``float32`` grid with half/``float32`` states; ``float64`` when either ``time_grid`` or ``x_init`` is ``float64``; an explicit integer ``time_grid`` with ``step_size=None`` passes integer ``t`` at Stage 0)

**Practical rules:**

- Pass ``preserve_time_dtype=True`` when using half-precision states with models sensitive to time rounding
  near endpoints (e.g., ``bfloat16(0.999) == 1.0``) or when differentiating with respect to ``time_grid``
  (or ``step_size`` in ``ODESolver``; ``SDESolver`` and ``RiemannianODESolver`` detach tensor ``step_size``
  before planning).
- For half-precision models (such as ``nn.Linear(...).half()``) that upcast their output to ``float32``
  (for example inside a steep ``ScheduleTransformedModel``), pass **both** ``preserve_time_dtype=True``
  and ``widen_model_input=False`` on plain ``ODESolver.sample`` / ``RiemannianODESolver.sample``.

Half-Precision Accumulation & Return Dtype Policy
-------------------------------------------------

.. list-table:: Module Precision & Return Dtype Policy
   :header-rows: 1

   * - Module / API
     - Internal Accumulation
     - Return Dtype
   * - :class:`~flow_matching.loss.ConditionalFlowMatchingLoss`
     - Autocast disabled; half inputs promoted to ``float32``; ``PoincareBall`` conformal metric in ``float64`` off MPS
     - ``float32`` for ``float16``/``bfloat16``/``float32`` predictions & targets; ``float64`` when prediction or target is ``float64`` (not promoted by ``path_sample.t`` alone)
   * - :class:`~flow_matching.loss.MixturePathGeneralizedKL`
     - Eager ``float16`` promoted to ``float32``; jump rates in ``float64`` off MPS; reductions in ``acc_dtype``
     - At least ``float32`` across all reductions (``"mean"``, ``"sum"``, ``"none"``); ``float64`` when ``logits`` or ``t`` is ``float64``
   * - :meth:`~flow_matching.solver.ODESolver.sample` / :meth:`~flow_matching.solver.ODESolver.compute_likelihood`
     - ``float16``/``bfloat16`` states and ``log_det`` integrated in ``float32``; ``float64`` states promote ``time_grid`` to ``float64``
     - Samples cast back to ``x_init.dtype`` / ``x_1.dtype``; ``log_likelihood`` follows native promotion of ``log_det`` (``float32`` for half/``float32`` states, ``float64`` for ``float64`` states) with ``log_p0`` (so a ``float64`` ``log_p0`` returns ``float64`` even for half ``x_1``)
   * - :meth:`~flow_matching.solver.SDESolver.sample`
     - Half states integrated in ``float32`` (``float64`` when ``time_grid`` or ``x_init`` is ``float64``)
     - Cast back to ``x_init.dtype``
   * - :meth:`~flow_matching.solver.RiemannianODESolver.sample`
     - Half states integrated in ``float32`` (re-projected on ``PoincareBall``/``ProductManifold`` when ``projx=True``); integer ``x_init`` promoted to ``>= float32`` even when ``projx=False``
     - Half ``x_init`` casts final state back to ``x_init.dtype`` only if ``velocity_model`` returns ``x_init.dtype`` (returns the wider accumulated dtype if the model returns a wider/different floating dtype, even with ``widen_model_input=False``); integer ``x_init`` returns ``>= float32``; ``return_intermediates=True`` returns the promoted snapshot dtype (``t_discretization.dtype`` / accumulated dtype) whenever ``t_discretization.dtype != x_init.dtype`` or the model widened
   * - :meth:`~flow_matching.solver.MixtureDiscreteEulerSolver.sample`
     - Jump hazards and ``div_free == 0`` uniform draws in ``float64`` off MPS (``float32`` on MPS)
     - ``torch.long`` token indices
   * - :class:`~flow_matching.path.scheduler.ScheduleTransformedModel`
     - Floating/complex ``x`` passed to wrapped model in ``x.dtype``
     - 0-D ``r`` promotes ``(x.dtype, u_t.dtype)``; batched ``r`` (``r.ndim > 0``) promotes ``(x.dtype, r.dtype, u_t.dtype)``
   * - :class:`~flow_matching.path.AffineProbPath` conversions
     - Half-precision intermediates promoted to ``float32``; extreme VP (``max(|beta_min|, |beta_max|) > 1e30`` or ``< 1e-30``) widened to ``float64``/``complex128``
     - Matches PyTorch promotion of operands and ``t``
   * - :func:`~flow_matching.path.sinkhorn_plan`
     - ``float32`` for half/``float32``, ``float64`` for ``float64``; off MPS, unnormalized ``sq_euclidean`` uses ``float64`` when ``x_0.numel() <= 1M`` or ``B*B*D <= 16M``, and for half/``float32`` inputs, ``normalize_cost=True`` ``"sq_euclidean"`` / ``"euclidean"`` costs with ``reg < 1e-3`` run pairwise cost, normalization, and centering in ``float64`` while the Sinkhorn iterations stay in ``float32`` (``float64`` inputs iterate in ``float64``)
     - Matches promoted input floating dtype
   * - :class:`~flow_matching.utils.manifolds.Sphere` / :class:`~flow_matching.utils.manifolds.PoincareBall` / :class:`~flow_matching.utils.manifolds.SO3` / :class:`~flow_matching.utils.manifolds.FlatTorus`
     - ``Sphere`` ``projx``/``proju`` use ``float32`` (``fp16``) / ``float64`` off MPS (``bf16``/``fp32``); ``PoincareBall`` keeps moderate ``1e-12 <= c <= 1e12`` in ``float32`` (``expmap`` ``c != 1`` and extreme ``c`` in ``float64`` off MPS); ``SO3.projx`` uses 4-sweep (``fp32``/half) or 5-sweep (``fp64``) Jacobi; ``FlatTorus.logmap`` promotes half inputs before ``y - x``
     - Matches promoted input floating dtype

Endpoint ``NaN``, Singularities, and Backward-Masking Contracts
---------------------------------------------------------------

- ``ScheduleTransformedModel``:

  - Built-in scheduler pairs handle removable limits analytically.
  - Transforming from a positive-initial-SNR schedule (such as ``VPScheduler``) to a zero-initial-SNR
    schedule (such as ``PolynomialConvexScheduler``) has a ``1 / r`` singularity at ``r = 0`` (returning
    ``NaN`` at ``r = 0``); start sampling at ``r > 0``.
  - For custom schedulers, an exact endpoint where both schedulers produce an indeterminate ``0 / 0``
    ratio returns ``NaN`` (start at a small ``r > 0`` or stop just before such a final endpoint).
  - When ``new_scheduler`` is ``LinearVPScheduler``, non-identity transforms return ``NaN`` at its left
    domain boundary ``r = -1`` by policy (the formula is singular there, and the one-sided limit depends
    on the model — it can diverge or stay finite — so it is not estimated). Negative ``r`` is an
    extrapolation outside ``[0, 1]``: ``CondOTScheduler`` and ``PolynomialConvexScheduler(n=1)`` originals
    call the wrapped model at ``t < 0`` on ``(-1/sqrt(2), 0)`` and ``t > 1`` on ``(-1, -1/sqrt(2))``
    (with a pole at ``r = -1/sqrt(2)`` where ``alpha_r + sigma_r = 0``), and ``CosineScheduler`` originals
    call it at ``t < 0`` on ``(-1, 0)``; ``VPScheduler`` originals have no real ``t_r`` for ``r <= 0`` and
    return ``NaN``; and ``PolynomialConvexScheduler`` originals with ``n != 1`` return ``NaN`` for ``r``
    in ``(-1/sqrt(2), 0)``, where ``kappa < 0`` is outside the supported inverse branch (``kappa**(1/n)``
    is not extended to negative ``kappa``, even where a real root exists such as odd integer ``n``), while
    extrapolating to ``t > 1`` on ``(-1, -1/sqrt(2))`` (where ``kappa > 1``). The wrapped model receives
    the time in ``r.dtype``, so in low precision (for example ``bfloat16`` or ``float16``) a time slightly
    above ``1`` can round to exactly ``1`` before the model call, and a very large extrapolated time can
    overflow to ``inf`` on cast (triggering the non-finite ``t_r`` mask below). In non-identity transforms,
    rows with a non-finite ``t_r`` (after conversion to ``r.dtype``) and ``LinearVPScheduler`` ``r = -1``
    rows return ``NaN`` and call the wrapped model at ``t = 0.5``; for row-independent models and
    schedulers with finite, nonsingular placeholder evaluations, the ``LinearVPScheduler`` ``r = -1`` rows,
    the ``VPScheduler`` rows in ``[-1, 0]`` (inside ``LinearVPScheduler``'s domain ``[-1, 1]``), and the
    ``PolynomialConvexScheduler(n != 1)`` rows in ``(-1/sqrt(2), 0)`` add nothing to the gradients of
    other rows.

- Declining ``VPScheduler`` (``beta_min > beta_max``): ``snr_inverse(0)`` returns ``NaN``; derivative
  evaluation near ``t = 0`` avoids cancellation; where ``T >= 1600``, ``alpha_t = 0, sigma_t = 1`` with
  zero derivatives.

- Singular-endpoint backward masking (``AffineProbPath``, ``GeodesicProbPath``, ``MixtureDiscreteProbPath.posterior_to_velocity``, ``MixturePathGeneralizedKL``):

  - Undefined endpoint divisions at ``t = 0`` or ``t = 1`` are masked in reverse-mode AD so unselected
    singular endpoint rows do not leak ``NaN`` into shared gradients (this does **not** cover low-precision
    overflow of finite coefficients, such as extreme ``Poly(n = 2**-17)`` ``float16`` ``velocity_to_epsilon``).
  - Selected singular endpoint rows keep their ``inf``/``NaN`` forward outputs and receive zero gradients
    through the singular coefficient while regular-branch terms retain finite gradients. With finite
    upstream derivatives (e.g., ``.sum()``), parameter gradients can remain finite even for a non-finite
    loss, so ``torch.amp.GradScaler`` may still step; with non-finite upstream derivatives (e.g., a squared
    loss reaching a regular ``VPScheduler`` ``x_1`` branch or eager ``posterior_to_velocity`` with
    ``inf``/``NaN`` ``grad_out``), optimizer gradients are non-finite and ``GradScaler`` skips the step.
  - In ``MixtureDiscreteProbPath.posterior_to_velocity``, exact point-mass ``0 * inf -> 0`` applies when
    the point mass is concentrated at ``x_t``; a point mass at ``j != x_t`` at ``t = 1`` yields
    ``[-inf, +inf, NaN]``. Last-axis sums equal ``0`` for **finite** rates (up to roundoff). For
    built-in ``CondOTScheduler`` and ``PolynomialConvexScheduler``, ``float16`` softmax is promoted to
    ``float32`` before rate scaling even when ``t`` is ``float16``, preserving small tail values; however,
    casting the final output back to ``float16`` can still introduce large relative CTMC row-sum errors
    when many tiny off-diagonal rates round to ``0`` or ``2**-24`` (promote ``t`` to ``float32`` *before*
    calling ``posterior_to_velocity``, rather than casting the returned tensor afterward, to retain small
    rates and keep row-sum residuals near ``float32`` precision).

- ``ConditionalFlowMatchingLoss``:

  - For endpoint predictions (``"x_1"`` / ``"x_0"``), ``loss_weight="velocity_equivalent"`` grows like
    ``1 / (1 - t)**2`` or ``1 / t**2`` on ``CondOTScheduler`` until clamped at ``eps``. Under ``float16``
    training, sample ``t`` away from the singular endpoint (for example ``[0.02, 1]`` for ``"x_0"`` or
    ``[0, 0.98]`` for ``"x_1"``) or use ``"min_snr"`` / ``"uniform"`` weighting.
  - Custom callable ``loss_weight(t)`` receives 1-D batch times ``(B,)`` verbatim (squeezing 2-D
    ``(B, 1)`` ``PathSample.t`` first) and must be finite and differentiable at masked-out entries if
    gradients through ``t`` or callable parameters are needed.

- ``sinkhorn_plan`` / ``sample_ot_coupling``:

  - On non-finite inputs, ``sinkhorn_plan`` returns an all-``NaN`` plan everywhere; ``sample_ot_coupling``
    raises ``ValueError`` in CPU eager mode (outside functorch) and returns all-``NaN`` tensors on non-CPU
    devices, under ``torch.compile``, or under ``vmap``.
  - With ``normalize_cost=True``, pairwise cost spread depends on both dimension and data geometry (often
    shrinking in high dimensions); on CIFAR-10-sized images (``3 * 32 * 32``), ``reg ≈ 0.002`` is a useful
    starting point to tune rather than a fixed guarantee.
  - With ``normalize_cost=True`` and ``cost="sq_euclidean"`` or ``"euclidean"``, ``float32`` / half
    inputs with ``reg < 1e-3`` run only the pairwise cost, normalization, and centering in ``float64``
    (off MPS); the Sinkhorn iterations stay in ``float32``. This ``reg`` threshold does not apply to the
    other cost modes. For every cost, ``float32`` iterations cap annealing at 40 steps; only ``float64``
    inputs extend it logarithmically for ``reg < 0.5 / 2**10``, so unrolled ``float32`` gradients do not
    overflow.

- ``MixtureDiscreteEulerSolver`` partial vs. terminal sampling: by default (``denoise_final_step=True``),
  the final integration step (``i == n_steps - 1``) applies a terminal denoising jump (``x_t = x_1``),
  even when ``time_grid[-1] < 1.0``. Passing a truncated grid such as ``torch.tensor([0.0, 0.25])`` with
  the default returns denoised target predictions rather than the path marginal at ``t = 0.25``. You have
  two options to inspect an intermediate CTMC state at ``t < 1.0``:

  - Pass keyword-only ``denoise_final_step=False`` so the final step runs a regular CTMC Euler step
    instead of denoising (note: with ``denoise_final_step=False``, even at ``time_grid[-1] == 1.0`` a
    coordinate may remain un-jumped, and a shorter run matches a longer run's checkpoint at
    ``time_grid[-1]`` only when both runs share the same discretization points and random draws up to
    ``time_grid[-1]`` — for example, with ``step_size=0.3``, ``[0.0, 0.4]`` ends at ``0.4`` whereas
    ``[0.0, 0.4, 1.0]`` snaps the ``0.4`` checkpoint to ``0.3``).
  - Or keep ``denoise_final_step=True`` and ensure the requested checkpoint maps to an integration step
    **before the final step** — either pass an explicit grid with ``step_size=None`` and at least one
    later time point (e.g., ``torch.tensor([0.0, 0.25, 0.5])`` or ``[0.0, 0.25, 1.0]``), or align
    ``step_size`` so ``0.25`` does not snap to the final step — with ``return_intermediates=True``, and
    index that checkpoint.
- ``Sphere.projx``: normalizes finite nonzero vectors to unit L2 norm without overflow or underflow
  for input L2 norms in ``~1e-154`` to ``1e154`` in ``float64``.

ODE Tolerance Validation & Fixed-Step Adams Caveat
--------------------------------------------------

- Which methods validate ``atol`` / ``rtol``: explicit fixed-step methods (``"euler"``, ``"midpoint"``,
  ``"rk4"``, ``"heun2"``, ``"heun3"``, ``"explicit_adams"``) ignore and do not validate ``atol``/``rtol``.
  Adaptive methods (``"dopri5"``, ``"dopri8"``, ``"bosh3"``, ``"fehlberg2"``, ``"adaptive_heun"``,
  ``"scipy_solver"``), ``"implicit_adams"``, ``"fixed_adams"``, and ``method=None`` reject negative,
  non-finite, non-broadcast-compatible, or coordinate-wise both-zero (``atol == 0 and rtol == 0``)
  tolerances with ``ValueError``.

- **Tuple and augmented-state tolerance shapes:**

  - In plain ``ODESolver.sample(..., log_p0=None)``, a tuple of scalars becomes a 1-D tensor ``(N,)``
    broadcasting against the last axis of ``x_init``, except a tuple of same-shape 1-element NumPy arrays
    keeps ``1.0.10`` conversion (``(N, 1)`` for ``(1,)``-shaped arrays, one tolerance per batch row).
  - In likelihood mode (``sample(..., log_p0=...)`` and ``compute_likelihood``), a tensor or array
    tolerance must be 0-D or 1-D with exactly 2 entries ``(state_tol, log_lik_tol)``; adaptive methods
    also reject ``atol == 0`` where initial ``y0 == 0`` (always true for initial ``log_det == 0``).

- **Adams uniform-step caveat:** ``explicit_adams`` uses ``max_order=5`` for stability on uniform grids
  that evenly divide the integration interval. Because ``torchdiffeq`` applies equal-step Adams-Bashforth
  history weights in ``explicit_adams``, ``implicit_adams``, and ``fixed_adams``, nonuniform explicit
  grids (such as EDM grids) or a ``step_size`` that shortens the final step remain allowed but drop to
  lower order of accuracy. Use ``midpoint``, ``rk4``, ``heun2``, or ``heun3`` on nonuniform grids.
- ``python -O`` adaptive guard: on concrete eager calls, adaptive RK methods raise
  ``FloatingPointError`` if step size underflows or the state becomes non-finite (disabled under
  ``torch.compile`` and functorch transforms).

``torch.compile``, ``vmap``, and CUDA-Graph Tips
------------------------------------------------

- CUDA graphs (``torch.compile(..., mode="reduce-overhead")``): methods that keep an earlier model output
  while they call the model again (for example ``rk4``, ``heun2``, ``heun3``, ``explicit_adams``, ``bosh3``
  and ``dopri5`` in ``ODESolver``, ``rk4`` in ``RiemannianODESolver``, and ``heun`` in ``SDESolver``) need
  the output cloned **outside** the compiled region, for example with
  ``ODESolver(lambda x, t: compiled_model(x, t).clone())``. A ``clone()`` inside the compiled function is
  itself a CUDA-graph output and does not help (depending on the graph and PyTorch version, reusing it
  may silently overwrite earlier stage outputs or raise ``RuntimeError: Error: accessing tensor output of
  CUDAGraphs that has been overwritten by a subsequent run``). ``euler`` and ``midpoint`` (and
  ``SDESolver`` ``euler_maruyama``) do not need the clone.
- Dynamic ``fullgraph=True`` compilation: core paths, schedulers, ``ConditionalFlowMatchingLoss``,
  ``MixturePathGeneralizedKL``, ``sinkhorn_plan``, ``sample_ot_coupling``, and built-in manifolds support
  ``torch.compile(fullgraph=True, dynamic=True)``. ``SDESolver`` supports ``fullgraph=True`` with
  ``step_size=None`` on custom grids or with a static ``step_size`` on the default ``[0, 1]`` grid;
  pairing a custom ``time_grid`` with ``step_size`` runs host subdivision and breaks the graph (precompute
  the grid and pass ``step_size=None``, or allow graph breaks). Symbolic ``num_steps`` in ``time_samplers``
  and symbolic ``num_iters`` in ``sinkhorn_plan`` / ``sample_ot_coupling`` (when annealing with
  ``reg < 0.5``) require PyTorch ``>= 2.6`` (on PyTorch ``2.1``–``2.5``, keep ``num_iters`` static inside
  a wrapper such as ``torch.compile(lambda x, y: sinkhorn_plan(x, y, num_iters=12), ...)``).

- **Instance override & constructor rules on older PyTorch:**

  - Instantiate ``Sphere()``, ``Euclidean()``, ``FlatTorus()``, ``SO3()``, and ``PoincareBall()`` outside
    compiled functions on PyTorch ``2.1``–``2.3``.
  - Call ``torch._dynamo.reset()`` after mutating ``ScheduleTransformedModel`` scheduler attributes on
    PyTorch ``2.1``–``2.3``, and after setting, replacing, or deleting any ``ProductManifold`` factor
    ``dist`` override on PyTorch ``2.1``–``2.11`` (pre-installed bound-method ``Euclidean`` ``dist``
    overrides are untracked on PyTorch ``2.1``–``2.3``).
  - For custom compiled ``kappa_inverse`` on PyTorch ``< 2.9`` (or compiled ``time_samplers`` custom
    inverses on PyTorch ``< 2.7``), use a subclass rather than monkey-patching an instance.
  - Extreme-beta ``VPScheduler`` compiled shared-input (``x is epsilon``) VJP correction is enabled on
    PyTorch ``>= 2.2`` (verified on ``2.2.2``–``2.16``; eager passes on all versions ``>= 2.1.2``).

Documented Performance & Memory Trade-Offs (vs. 1.0.10 / Prior Baseline)
------------------------------------------------------------------------

.. list-table:: Measured Trade-Offs from Numerical Hardening and Optimizations
   :header-rows: 1

   * - Component
     - Measured Impact
     - Reason
   * - ``MixturePathGeneralizedKL``
     - CPU small vocab ``~1.8×–2.1×`` wall time; CUDA 32k vocab ``~2.2×–2.5×`` (``fp32``) / ``~3×–3.5×`` (``bf16``) time with ``~2.5×`` less peak memory (fused backward recovers ``~13%`` on CUDA); text training step ``+7%`` time / ``-26%`` peak memory
     - Eliminates full-vocab probability buffer, masks ``0 * (-inf)``/``inf * 0`` & ``expm1`` cancellation, returns ``>= float32``
   * - ``AffineProbPath`` grad conversions & ``Poly(n < 1)`` ``sample()``
     - Up to ``6.8×–9.5×`` slower on ``Poly(2/3)`` ``target_to_velocity`` with grad; CUDA ``Poly(n < 1)`` ``t``-grad adds ``~14%`` full-size work with lower peak HBM
     - Factored half/endpoint stability and singular-endpoint reverse-mode gradient isolation
   * - ``PolynomialConvexScheduler(n < 1).snr_inverse``
     - ``1.2×–2.2×`` wall time on measured ``n < 1`` calls
     - Evaluates both branches elementwise for large-SNR ``log1p`` accuracy
   * - ``MixtureDiscreteProbPath.sample``
     - ``1.24×–1.71×`` (``3.2×–3.6×`` for ``Poly(n < 1)``)
     - Mostly the hardened scheduler evaluation (``Poly(n < 1)`` powers in ``float64``); the ``float64`` uniforms add little on CUDA
   * - ``AffineProbPath(VPScheduler()).sample``
     - CUDA ``1.23×–1.26×`` time without grad (peak ``416`` vs ``512 MiB``) and ``1.30×–1.32×`` with ``x_1`` grad (peak ``1.05×``) at ``(64, 1024, 512)`` ``float32``; CPU ``~1.0×``
     - Exact ``t = 1`` endpoint handling and singular-row gradient isolation
   * - ``ScheduleTransformedModel``
     - ``2.3×–3.7×`` wrapper overhead on CPU with a trivial model (``~1.09×`` end-to-end)
     - Analytic removable endpoint limits and extreme/declining VP stability
   * - ``SDESolver`` on large ``Poly(n != 1)`` states
     - ``0.93×`` speed at ``65536 × 128`` and ``0.82×`` at ``262144 × 128`` on CUDA
     - Near-``t = 1`` accuracy guard
   * - ``sinkhorn_plan``
     - ``normalize_cost=False`` grad peak memory ``~12.5 GiB -> ~320 MiB`` at ``B=1024, D=3072`` (the default ``normalize_cost=True`` keeps ``~12.5 GiB``); normalized ``reg < 1e-3`` up to about ``2.4×`` the peak memory of ``reg = 1e-3``; small default-cost ``17 -> 4 MiB`` at ``B=256, D=32``; ``normalize_cost=False`` ``1.03×–1.21×`` CUDA time (up to ``+320 MiB`` at ``B=4096, D=3072``)
     - ``O(B * D)`` custom backward + ``float64`` unnormalized ``sq_euclidean`` precision envelope
   * - ``Sphere`` / ``SO3`` / ``PoincareBall`` / ``ProductManifold``
     - ``RiemannianODESolver`` on ``Sphere`` ``1.23×–1.30×`` the ``1.0.10`` CUDA time (small launch-bound states; single ``Sphere`` maps ``1.5×–3.8×``); ``SO3`` sampling ``1.25×–1.31×`` vs. its initial cuSOLVER-SVD baseline (``SO3`` is new in ``2.0``); ``PoincareBall`` moderate ``c`` cuts CUDA peak memory ``1.66×–2.35×`` (up to ``~3.4`` ULP error in ``float32`` normal range); ``ProductManifold`` batched ``SO3``/``PoincareBall`` is ``5.3×–8.0×`` faster on CUDA (up to ``7.0×``/``7.5×`` ``no_grad`` peak memory for 2–8 batched factors, ``<= 1.8×`` with autograd)
     - Wider norm/dot accumulation, zero-sync block-Jacobi, moderate-curvature ``float32``, and batched eager factor runs
