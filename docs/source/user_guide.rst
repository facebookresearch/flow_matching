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
4. **Solver** (:doc:`flow_matching.solver`) integrates the learned field or CTMC rates at inference time (paired with a loss such as MSE or :class:`~flow_matching.loss.MixturePathGeneralizedKL`).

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
     - MSE on velocity (or target / noise via path conversions)
     - ``ODESolver`` / ``SDESolver``
   * - Discrete (Tokens)
     - Any ``ConvexScheduler`` (e.g., ``CondOTScheduler``, ``PolynomialConvexScheduler``)
     - ``MixtureDiscreteProbPath``
     - ``MixturePathGeneralizedKL`` or Cross-Entropy
     - ``MixtureDiscreteEulerSolver``
   * - Riemannian (Manifolds)
     - Any ``ConvexScheduler``
     - ``GeodesicProbPath`` + ``Sphere`` / ``FlatTorus`` / ``SO3`` / ``PoincareBall`` / ``Euclidean`` / ``ProductManifold``
     - Tangent-space MSE on ``dx_t``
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

Key Solver and Loss Contracts
-----------------------------

Keep these contracts in mind when writing custom models:

.. list-table:: Solver & Loss Input Contracts
   :header-rows: 1

   * - Component
     - ``t`` Shape (Model / Loss Input)
     - Expected Model / Loss Input
     - Notes
   * - ``ODESolver``
     - 0-D scalar ``()``
     - Velocity tensor matching ``x.shape``
     - ``sample(..., log_p0=...)`` computes forward likelihoods; ``compute_likelihood`` integrates from ``1.0`` to ``0.0`` on batched states ``(B, D, ...)``. Pass ``exact_divergence=True`` and ``batched_divergence=True`` together to batch exact VJPs on compatible multi-dimensional dense models, or ``allow_unused_x=True`` when the velocity does not depend on ``x``.
   * - ``SDESolver``
     - 0-D scalar ``()``
     - Velocity tensor matching ``x.shape`` (plus optional score tensor)
     - Integrates continuous-time SDEs over ``[0.0, 1.0]`` by default (or any strictly increasing finite ``time_grid``), using either an explicit ``score_model`` or affine standard-Gaussian ``velocity_to_score`` via ``scheduler`` (zero diffusion needs no score).
   * - ``RiemannianODESolver``
     - 0-D scalar ``()``
     - Tangent velocity matching ``x.shape``
     - ``projx=True`` / ``proju=True`` project states and velocities onto the manifold and tangent space.
   * - ``MixtureDiscreteEulerSolver``
     - 1-D vector ``(B,)``
     - **Probabilities** (post-softmax), shape ``(*x.shape, V)``
     - Supply ``source_distribution_p`` whenever ``div_free > 0`` (negative ``div_free`` raises ``ValueError``).
   * - ``MixturePathGeneralizedKL``
     - 1-D vector ``(B,)``
     - **Raw logits**, shape ``(*x.shape, V)``
     - Under ``bfloat16`` autocast, cast logits to ``float32`` before the loss to reduce rounding near ``1.0``.
