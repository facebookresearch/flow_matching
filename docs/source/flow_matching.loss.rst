``flow_matching.loss``
=============================

.. currentmodule:: flow_matching.loss

Training losses for continuous, Riemannian, and discrete Flow Matching (see :doc:`numerics_and_dtypes` for half-precision return dtypes and endpoint weighting guidance).

ConditionalFlowMatchingLoss
--------------------------------

Weighted continuous (``velocity``, ``x_1``, ``x_0``) and exact-metric Riemannian Conditional Flow Matching loss.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   ConditionalFlowMatchingLoss


MixturePathGeneralizedKL
--------------------------------

Generalized KL loss for discrete mixture paths on raw logits (returns at least ``float32`` across all reductions).

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   MixturePathGeneralizedKL
