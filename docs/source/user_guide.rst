User Guide
==========

``flow_matching`` provides small, composable PyTorch primitives that implement the
framework in *Flow Matching Guide and Code* (`arXiv:2412.06264 <https://arxiv.org/abs/2412.06264>`_).

Time and Direction Convention
-----------------------------

All paths and solvers share the same time convention over :math:`t \in [0, 1]`:

- :math:`t = 0` is the **source** distribution :math:`X_0` (for example, standard Gaussian noise, uniform tokens, or mask tokens).
- :math:`t = 1` is the **target / data** distribution :math:`X_1`.
- Forward sampling integrates from :math:`t = 0` to :math:`t = 1` (and optionally computes sample log-likelihoods via :meth:`~flow_matching.solver.ODESolver.sample` with ``log_p0``).
- Exact and Hutchinson likelihood evaluation (:meth:`~flow_matching.solver.ODESolver.compute_likelihood`) integrates **backward** from :math:`t = 1` to :math:`t = 0`.

With finite noise rates, ``VPScheduler`` only approximates the source endpoint:
:math:`\alpha_0 > 0`, so the state at :math:`t = 0` still contains some target signal.

Core Abstractions
-----------------

The examples below use four components. Each shows one optimizer update on synthetic data.
Train on many batches of real data before you use the model to generate samples.

1. **Scheduler** (:doc:`flow_matching.path.scheduler`) defines :math:`(\alpha_t, \sigma_t)` and their time derivatives.
2. **Probability Path** (:doc:`flow_matching.path`) samples conditional bridges :math:`X_t \sim p_t(\cdot \mid X_0, X_1)` and computes training targets.
3. **ModelWrapper** (:class:`~flow_matching.utils.model_wrapper.ModelWrapper`) adapts your PyTorch model to the ``forward(x, t, **extras)`` interface.
4. **Solver** (:doc:`flow_matching.solver`) integrates the learned field or CTMC rates at inference time (paired with a loss such as :class:`~flow_matching.loss.ConditionalFlowMatchingLoss` or :class:`~flow_matching.loss.MixturePathGeneralizedKL`).

Top-level ``flow_matching`` exports ``__version__``; import public classes and functions from the subpackages above. Note that existing positional constructor orders follow ``1.0.x`` (``GeodesicProbPath(scheduler, manifold)`` vs. ``RiemannianODESolver(manifold, velocity_model)``), so keyword arguments are recommended.

.. list-table:: Choosing a Path, Loss, and Solver
   :header-rows: 1

   * - Modality
     - Scheduler
     - Probability Path
     - Typical Loss
     - Solver
   * - Continuous (Euclidean)
     - ``CondOTScheduler``, ``CosineScheduler``, ``VPScheduler``, ``LinearVPScheduler``, ``PolynomialConvexScheduler``
     - ``AffineProbPath`` / ``CondOTProbPath``
     - ``ConditionalFlowMatchingLoss`` (velocity, ``x_1``, or ``x_0``; uniform, ``velocity_equivalent``, or ``min_snr`` weights) or MSE
     - ``ODESolver`` / ``SDESolver``
   * - Discrete (Tokens)
     - Any ``ConvexScheduler`` (e.g., ``CondOTScheduler``, ``PolynomialConvexScheduler``)
     - ``MixtureDiscreteProbPath``
     - ``MixturePathGeneralizedKL`` or Cross-Entropy
     - ``MixtureDiscreteEulerSolver``
   * - Riemannian (Manifolds)
     - Any ``ConvexScheduler``
     - ``GeodesicProbPath`` + ``Sphere`` / ``FlatTorus`` / ``SO3`` / ``PoincareBall`` / ``Euclidean`` / ``ProductManifold``
     - ``ConditionalFlowMatchingLoss(manifold=...)`` (exact Riemannian metric norm) or tangent-space MSE on ``dx_t``
     - ``RiemannianODESolver``

Continuous Flow Matching
------------------------

For Euclidean states :math:`X_t = \alpha_t X_1 + \sigma_t X_0`, train a velocity model against ``sample.dx_t`` and sample with :class:`~flow_matching.solver.ODESolver`:

.. code-block:: python

    import math
    import torch
    from flow_matching.path import CondOTProbPath
    from flow_matching.solver import ODESolver
    from flow_matching.utils import ModelWrapper


    class VelocityNet(ModelWrapper):
        def __init__(self, dim: int) -> None:
            super().__init__(
                torch.nn.Sequential(
                    torch.nn.Linear(dim + 1, 64),
                    torch.nn.SiLU(),
                    torch.nn.Linear(64, dim),
                )
            )

        def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
            # ODESolver passes a 0-D scalar tensor `t`; training passes shape (B,).
            t_in = t.expand(x.shape[0], 1) if t.ndim == 0 else t.reshape(-1, 1)
            return self.model(torch.cat([x, t_in], dim=-1))


    path = CondOTProbPath()
    model = VelocityNet(dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    sample = path.sample(x_0=torch.randn(16, 2), x_1=torch.randn(16, 2), t=torch.rand(16))
    loss = torch.nn.functional.mse_loss(model(sample.x_t, sample.t), sample.dx_t)
    loss.backward()
    optimizer.step()

    solver = ODESolver(velocity_model=model)
    with torch.no_grad():
        generated = solver.sample(x_init=torch.randn(8, 2), step_size=0.1, method="midpoint")

    # Likelihood evaluation expects batched states (B, D, ...) with at least one event axis.
    def log_p0(x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(start_dim=1)
        return -0.5 * (flat.square().sum(dim=1) + flat.shape[1] * math.log(2.0 * math.pi))

    x_0_est, log_lik = solver.compute_likelihood(
        x_1=generated, log_p0=log_p0, step_size=0.1, method="midpoint", exact_divergence=True
    )

Minibatch Optimal Transport Coupling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To straighten the learned marginal trajectories (multisample couplings, `arXiv:2412.06264 <https://arxiv.org/abs/2412.06264>`_ §4.9.2, motivated by §4.7),
pair minibatches with :func:`~flow_matching.path.sample_ot_coupling` (backed by
:func:`~flow_matching.path.sinkhorn_plan`) before calling ``path.sample(...)``.
With ``replace=True`` (default), every source element ``x_0[i]`` is kept once and paired from row ``i`` of the plan;
with ``replace=False``, ``B`` distinct **pairs** ``(i_k, j_k)`` are sampled without replacement from the flattened coupling (rather than a 1-to-1 permutation, so an individual source or target index may appear in more than one pair).
Note that :func:`~flow_matching.solver.velocity_to_score` (used by ``SDESolver(scheduler=...)``) assumes an **independent** standard Gaussian source :math:`X_0 \sim \mathcal{N}(0, I)` independent of :math:`X_1` (Guide §4.8.3), so models trained with OT-coupled minibatches require an explicit ``score_model`` for nonzero SDE diffusion:

.. code-block:: python

    import torch
    from flow_matching.path import CondOTProbPath, sample_ot_coupling, sinkhorn_plan

    x_0 = torch.randn(16, 2)
    x_1 = torch.randn(16, 2) + 2.0
    plan = sinkhorn_plan(x_0, x_1, reg=0.05)  # shape (16, 16), marginals 1/16
    x_0_ot, x_1_ot = sample_ot_coupling(x_0, x_1, reg=0.05, replace=True)
    ot_sample = CondOTProbPath().sample(x_0=x_0_ot, x_1=x_1_ot, t=torch.rand(16))

Discrete Flow Matching
----------------------

For discrete sequences over a vocabulary of size :math:`V`, sample conditional mixture bridges with :class:`~flow_matching.path.MixtureDiscreteProbPath`, train on **raw logits** with :class:`~flow_matching.loss.MixturePathGeneralizedKL`, and pass **probabilities** (post-softmax) to :class:`~flow_matching.solver.MixtureDiscreteEulerSolver`:

.. code-block:: python

    import torch
    from flow_matching.loss import MixturePathGeneralizedKL
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver
    from flow_matching.utils import ModelWrapper


    class TokenLogitsNet(ModelWrapper):
        def __init__(self, vocab_size: int) -> None:
            super().__init__(torch.nn.Embedding(vocab_size, 32))
            self.head = torch.nn.Linear(33, vocab_size)

        def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
            emb = self.model(x)
            t_feat = t.reshape(-1, *([1] * (x.ndim - 1)), 1).expand(*x.shape, 1)
            return self.head(torch.cat([emb, t_feat], dim=-1))


    class PosteriorProbWrapper(ModelWrapper):
        def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
            return torch.softmax(self.model(x, t, **extras), dim=-1)


    vocab_size = 8
    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
    logits_model = TokenLogitsNet(vocab_size=vocab_size)
    optimizer = torch.optim.Adam(logits_model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss_fn = MixturePathGeneralizedKL(path=path)

    x_0 = torch.randint(0, vocab_size, (4, 6))
    x_1 = torch.randint(0, vocab_size, (4, 6))
    t = torch.rand(4)
    sample = path.sample(x_0=x_0, x_1=x_1, t=t)

    # MixturePathGeneralizedKL expects raw logits (cast to float32 under bf16 autocast).
    logits = logits_model(sample.x_t, sample.t)
    loss = loss_fn(logits=logits.float(), x_1=sample.x_1, x_t=sample.x_t, t=sample.t)
    loss.backward()
    optimizer.step()

    # MixtureDiscreteEulerSolver expects post-softmax probabilities.
    solver = MixtureDiscreteEulerSolver(
        model=PosteriorProbWrapper(logits_model),
        path=path,
        vocabulary_size=vocab_size,
    )
    sampled_tokens = solver.sample(x_init=torch.randint(0, vocab_size, (4, 6)), step_size=0.1)

    # To inspect a true intermediate CTMC state at t = 0.25 (rather than the default
    # denoise_final_step=True denoising jump to x_1 that a truncated grid [0.0, 0.25]
    # performs), either pass denoise_final_step=False on [0.0, 0.25] or align the
    # requested time with a non-terminal step (e.g. step_size=0.05 on [0.0, 0.25, 1.0],
    # or an explicit grid with step_size=None such as [0.0, 0.25, 0.5]):
    traj = solver.sample(
        x_init=torch.randint(0, vocab_size, (4, 6)),
        step_size=0.05,
        time_grid=torch.tensor([0.0, 0.25, 1.0]),
        return_intermediates=True,
    )
    state_at_025 = traj[1]

Riemannian Flow Matching
------------------------

For manifold-valued data (:class:`~flow_matching.utils.manifolds.Sphere`, :class:`~flow_matching.utils.manifolds.FlatTorus`, :class:`~flow_matching.utils.manifolds.SO3`, :class:`~flow_matching.utils.manifolds.PoincareBall`, :class:`~flow_matching.utils.manifolds.Euclidean`, or Cartesian products via :class:`~flow_matching.utils.manifolds.ProductManifold`), project source samples onto the manifold, train on tangent velocities ``sample.dx_t``, and integrate with :class:`~flow_matching.solver.RiemannianODESolver`. Every built-in manifold also provides gradient-safe geodesic distance (:meth:`~flow_matching.utils.manifolds.Manifold.dist`) and a closed-form geodesic fast path (:meth:`~flow_matching.utils.manifolds.Manifold.geodesic_and_velocity`):

.. code-block:: python

    import torch
    from flow_matching.path import GeodesicProbPath
    from flow_matching.path.scheduler import CondOTScheduler
    from flow_matching.solver import RiemannianODESolver
    from flow_matching.utils import ModelWrapper
    from flow_matching.utils.manifolds import Sphere


    class TangentVelocityNet(ModelWrapper):
        def __init__(self, manifold: Sphere, dim: int) -> None:
            super().__init__(
                torch.nn.Sequential(
                    torch.nn.Linear(dim + 1, 64),
                    torch.nn.SiLU(),
                    torch.nn.Linear(64, dim),
                )
            )
            self.manifold = manifold

        def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
            t_in = t.expand(x.shape[0], 1) if t.ndim == 0 else t.reshape(-1, 1)
            raw = self.model(torch.cat([x, t_in], dim=-1))
            return self.manifold.proju(x, raw)


    manifold = Sphere()
    path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=manifold)
    model = TangentVelocityNet(manifold=manifold, dim=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()

    x_0 = manifold.projx(torch.randn(16, 3))
    x_1 = manifold.projx(torch.randn(16, 3))
    t = torch.rand(16)
    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
    loss = torch.nn.functional.mse_loss(model(sample.x_t, sample.t), sample.dx_t)
    loss.backward()
    optimizer.step()

    solver = RiemannianODESolver(manifold=manifold, velocity_model=model)
    with torch.no_grad():
        on_sphere = solver.sample(
            x_init=manifold.projx(torch.randn(8, 3)), step_size=0.1, method="midpoint"
        )

Weighted & Riemannian CFM Loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~flow_matching.loss.ConditionalFlowMatchingLoss` wraps continuous (``velocity``, ``x_1``, or ``x_0`` predictions with ``uniform``, ``velocity_equivalent``, ``min_snr``, or callable time weights and optional ``mask``) and Riemannian (exact metric norm on ``Sphere``, ``FlatTorus``, ``SO3``, ``PoincareBall``, ``Euclidean``, or ``ProductManifold``) training objectives:

.. code-block:: python

    import torch
    from flow_matching.loss import ConditionalFlowMatchingLoss
    from flow_matching.path import CondOTProbPath, GeodesicProbPath
    from flow_matching.path.scheduler import CondOTScheduler
    from flow_matching.utils.manifolds import PoincareBall

    # Continuous Min-SNR weighted target-prediction loss
    affine_path = CondOTProbPath()
    affine_sample = affine_path.sample(x_0=torch.randn(8, 4), x_1=torch.randn(8, 4), t=torch.rand(8))
    cfm_loss = ConditionalFlowMatchingLoss(
        prediction_type="x_1", path=affine_path, loss_weight="min_snr", min_snr_gamma=5.0
    )
    loss_euclid = cfm_loss(torch.zeros_like(affine_sample.x_1), affine_sample)

    # Riemannian conformal-metric velocity loss on PoincareBall
    ball = PoincareBall(c=1.0)
    geo_sample = GeodesicProbPath(CondOTScheduler(), ball).sample(
        x_0=ball.projx(0.3 * torch.randn(8, 4)),
        x_1=ball.projx(0.3 * torch.randn(8, 4)),
        t=torch.rand(8),
    )
    riem_loss = ConditionalFlowMatchingLoss(manifold=ball)
    loss_ball = riem_loss(torch.zeros_like(geo_sample.dx_t), geo_sample)

Key Solver and Loss Contracts
-----------------------------

Keep these contracts in mind when writing custom models (see :doc:`numerics_and_dtypes` for the
complete ``preserve_time_dtype`` matrix, endpoint ``NaN`` rules, and ``torch.compile`` guidance, and
:doc:`migration_v2` for upgrading from ``1.0.x``):

.. list-table:: Solver & Loss Input Contracts
   :header-rows: 1

   * - Component
     - ``t`` Shape (Model / Loss Input)
     - Expected Model / Loss Input
     - Notes
   * - ``ODESolver``
     - 0-D scalar ``()``
     - Velocity tensor matching ``x.shape``
     - ``sample(..., log_p0=...)`` computes forward likelihoods; ``compute_likelihood`` integrates from ``1.0`` to ``0.0`` on batched states ``(B, D, ...)``. Accumulates ``float16``/``bfloat16`` states in ``float32`` and returns ``x_init.dtype`` / ``x_1.dtype`` (pass ``x_1.float()`` in ``compute_likelihood`` for ``float32``-weight models); ``preserve_time_dtype: Optional[bool] = None`` matches the model input dtype by default (pass ``True`` for high-precision stage times or ``time_grid`` gradients), with ``widen_model_input=True`` on plain ``sample(..., log_p0=None)``. Explicit fixed-step methods ignore ``atol``/``rtol``; fixed-step Adams methods (``explicit_adams``, ``implicit_adams``, ``fixed_adams``) assume uniform steps and lose accuracy on nonuniform grids (such as EDM). Pass ``exact_divergence=True`` and ``batched_divergence=True`` together to batch exact VJPs on compatible dense models, or ``allow_unused_x=True`` for ``x``-independent velocity fields.
   * - ``SDESolver``
     - 0-D scalar ``()``
     - Velocity tensor matching ``x.shape`` (plus optional score tensor)
     - Integrates continuous-time SDEs over ``[0.0, 1.0]`` by default (or any strictly increasing finite ``time_grid``; accepts real scalar or single-element ``Tensor``/``np.ndarray`` ``step_size``; ``preserve_time_dtype: Optional[bool] = None`` casts ``t`` to ``x_init.dtype`` by default; pass ``True`` for ``time_grid`` gradients or high-precision stage times), using either an explicit ``score_model`` or affine ``velocity_to_score`` via ``scheduler`` (which requires an independent standard Gaussian source :math:`X_0 \sim \mathcal{N}(0, I)` independent of :math:`X_1`, Guide §4.8.3; after OT coupling, pass an explicit ``score_model`` for nonzero diffusion; zero diffusion skips score calls in eager mode under both ``enable_grad=False`` and ``enable_grad=True``).
   * - ``RiemannianODESolver``
     - 0-D scalar ``()``
     - Tangent velocity matching ``x.shape``
     - Accumulates ``float16``/``bfloat16`` states in ``float32`` (with ``widen_model_input=True`` and ``preserve_time_dtype: Optional[bool] = None`` matching the model input dtype; half ``x_init`` casts back to ``x_init.dtype`` only when ``velocity_model`` returns ``x_init.dtype``, and ``return_intermediates=True`` returns the promoted snapshot dtype whenever ``t_discretization.dtype != x_init.dtype`` or the model widened). Integer ``x_init`` is promoted to at least ``float32`` for both ``projx=True`` and ``projx=False``; ``projx=True`` projects states before step 0 and after each step; ``proju=True`` projects tangent velocities onto the tangent space.
   * - ``MixtureDiscreteEulerSolver``
     - 1-D vector ``(B,)``
     - **Probabilities** (post-softmax), shape ``(*x.shape, V)``
     - Requires ``time_grid`` within ``[0, 1]`` (defaults to ``None`` -> ``[0.0, 1.0]``) and standard floating-point ``dtype_categorical`` (``float16``, ``bfloat16``, ``float32``, or ``float64``). Supply ``source_distribution_p`` whenever ``div_free > 0`` (unnormalized weights with ``|sum - 1| > 2^-10`` are normalized once per ``sample()`` in ``float64`` while the buffer keeps the weights as given; negative ``div_free`` raises ``ValueError``). By default (``denoise_final_step=True``), the final integration step applies a terminal denoising jump to ``x_1`` even if ``time_grid[-1] < 1.0``; pass keyword-only ``denoise_final_step=False`` for a regular CTMC final step, or map the requested checkpoint to a non-terminal step with ``return_intermediates=True``.
   * - ``ConditionalFlowMatchingLoss``
     - 1-D ``(B,)`` or 2-D ``(B, 1)`` via ``PathSample.t``
     - Model prediction matching ``PathSample`` target shape (does **not** call ``manifold.proju``)
     - Accumulates half-precision inputs in ``float32`` and returns ``float32`` (``float64`` only when prediction or target is ``float64``); with ``manifold=None`` averages over non-batch axes, while with ``manifold`` set (``prediction_type="velocity"`` only) sums the exact Riemannian squared norm along ``dim=-1`` (averaging remaining spatial axes). ``loss_weight="min_snr"`` always requires an ``AffineProbPath`` ``path``, as does ``"velocity_equivalent"`` with ``prediction_type`` ``"x_0"`` or ``"x_1"`` (under ``float16``, sample ``t`` away from the singular endpoint for ``"velocity_equivalent"``). Supports optional ``mask``.
   * - ``MixturePathGeneralizedKL``
     - 1-D ``(B,)``, ``(1,)``, or 0-D ``()``
     - **Raw logits**, shape ``(*x.shape, V)``
     - Accumulates and returns at least ``float32`` across all reductions (``"mean"``, ``"sum"``, ``"none"``; ``float64`` when ``logits`` or ``t`` is ``float64``). Under ``bfloat16`` autocast, casting logits to ``float32`` before the loss further reduces rounding near ``1.0``.
