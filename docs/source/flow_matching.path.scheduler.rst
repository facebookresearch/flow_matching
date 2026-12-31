``flow_matching.path.scheduler``
================================

.. currentmodule:: flow_matching.path.scheduler

Schedulers
----------

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   Scheduler
   ConvexScheduler
   SchedulerOutput
   CosineScheduler
   VPScheduler
   LinearVPScheduler

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: inheritedclasstemplate.rst

   CondOTScheduler
   PolynomialConvexScheduler

ScheduleTransformedModel
------------------------

``ScheduleTransformedModel`` wraps a velocity model trained on one scheduler and transforms its velocity analytically to another scheduler (see :doc:`numerics_and_dtypes` for endpoint limits and half-precision rules).

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   ScheduleTransformedModel

Time Samplers & Grids
---------------------

Training time-sampling distributions (:func:`sample_logit_normal`, :func:`sample_u_shaped`) and non-uniform inference time grids (:func:`edm_time_grid`, :func:`logsnr_time_grid`) with ``torch.compile(fullgraph=True, dynamic=True)`` support.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: functiontemplate.rst

   sample_logit_normal
   sample_u_shaped
   edm_time_grid
   logsnr_time_grid
