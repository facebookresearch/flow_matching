``flow_matching.path``
=============================

.. currentmodule:: flow_matching.path


Probability Paths
--------------------------------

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

Entropic minibatch optimal transport plans and coupled sampling (multisample couplings, arXiv:2412.06264 §4.9.2).

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: functiontemplate.rst

   sinkhorn_plan
   sample_ot_coupling
   
