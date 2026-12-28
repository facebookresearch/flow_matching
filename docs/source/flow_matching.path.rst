``flow_matching.path``
=============================

.. currentmodule:: flow_matching.path


Probability Paths
--------------------------------

Conditional probability paths for Euclidean affine bridges (:class:`AffineProbPath` exposes a ``scheduler`` property whose setter refreshes closed-form fast paths), discrete mixtures, and Riemannian geodesics.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   ProbPath
   AffineProbPath
   MixtureDiscreteProbPath
   GeodesicProbPath

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: inheritedclasstemplate.rst

   CondOTProbPath


Path Sample
--------------------------------

Corresponds to an instance of a sample drawn from the probability path.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   path_sample.PathSample
   path_sample.DiscretePathSample


Optimal Transport Coupling
--------------------------------

Pure-PyTorch log-domain entropic minibatch optimal transport plans and coupled sampling (multisample couplings, `arXiv:2412.06264 <https://arxiv.org/abs/2412.06264>`_ §4.9.2). Supports Euclidean and Riemannian manifold costs with ``torch.compile(fullgraph=True, dynamic=True)``; for high-dimensional inputs with ``normalize_cost=True`` (such as CIFAR-10 images), ``reg ≈ 0.002`` is a useful starting point to tune.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: functiontemplate.rst

   sinkhorn_plan
   sample_ot_coupling
