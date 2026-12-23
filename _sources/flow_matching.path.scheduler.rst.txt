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

``ScheduleTransformedModel`` wraps a velocity model and transforms it between schedulers.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: classtemplate.rst

   ScheduleTransformedModel

Time Samplers & Grids
---------------------

Training time-sampling distributions and non-uniform inference time grids.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: functiontemplate.rst

   sample_logit_normal
   sample_u_shaped
   edm_time_grid
   logsnr_time_grid
