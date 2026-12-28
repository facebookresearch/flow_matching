# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Any, List

import torch
import torch.fx.experimental.proxy_tensor as _pt

from flow_matching.path import AffineProbPath, CondOTProbPath, GeodesicProbPath
from flow_matching.path.affine import _is_proxy_or_fake
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    PolynomialConvexScheduler,
    Scheduler,
)
from flow_matching.utils.manifolds import Sphere
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, make_fx
from torch.utils._python_dispatch import TorchDispatchMode


class _OpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        self.count = 0
        self.isinf_count = 0
        self.lt_one_count = 0

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.count += 1
        name = str(func)
        if name == "aten.isinf.default":
            self.isinf_count += 1
        elif name == "aten.lt.Scalar" and len(args) > 1 and args[1] == 1.0:
            self.lt_one_count += 1
        return func(*args, **(kwargs or {}))


class TestPathReprAndOpCounts(unittest.TestCase):
    def test_path_reprs_docstrings_and_error_messages(self) -> None:
        """Affine, CondOT, and Geodesic paths expose safe reprs, scheduler docstrings, and clear shape errors."""
        aff = AffineProbPath(CosineScheduler())
        self.assertIn("AffineProbPath(scheduler=", repr(aff))
        self.assertIsNotNone(AffineProbPath.scheduler.__doc__)
        cond = CondOTProbPath()
        self.assertEqual(repr(cond), "CondOTProbPath()")
        cond.scheduler = CosineScheduler()
        self.assertIn("CondOTProbPath(scheduler=", repr(cond))
        geo = GeodesicProbPath(CondOTScheduler(), Sphere())
        self.assertIn("GeodesicProbPath(scheduler=", repr(geo))
        self.assertIn("manifold=", repr(geo))

        # Subclasses overriding scheduler (via @property or plain attribute) report the active scheduler.
        class _PropOverrideAffinePath(AffineProbPath):
            def __init__(self, sched: Scheduler) -> None:
                self._custom_sched = sched

            @property
            def scheduler(self) -> Scheduler:
                return self._custom_sched

            @scheduler.setter
            def scheduler(self, value: Scheduler) -> None:
                self._custom_sched = value

        class _PlainAttrAffinePath(AffineProbPath):
            def __init__(self, sched: Scheduler) -> None:
                self.scheduler = sched  # type: ignore[misc]

        self.assertIn(
            "CosineScheduler", repr(_PropOverrideAffinePath(CosineScheduler()))
        )
        self.assertIn("CosineScheduler", repr(_PlainAttrAffinePath(CosineScheduler())))

        # assert_sample_shape reports 0-D endpoints and all three mismatched batch sizes.
        with self.assertRaisesRegex(AssertionError, "batch dimension"):
            aff.assert_sample_shape(
                torch.tensor(0.0), torch.zeros(2), torch.tensor([0.5, 0.5])
            )
        with self.assertRaisesRegex(AssertionError, "x_0=2, x_1=3, t=2"):
            aff.assert_sample_shape(
                torch.zeros((2, 1)), torch.zeros((3, 1)), torch.tensor([0.5, 0.5])
            )

        # __repr__ never compares user objects (__eq__ raising or returning Tensor)
        # and never raises on partially initialized instances (object.__new__).
        class _RaisingEqScheduler(CondOTScheduler):
            def __eq__(self, other: object) -> bool:
                raise RuntimeError("boom")

        class _TensorEqScheduler(CondOTScheduler):
            def __eq__(self, other: object) -> Any:
                return torch.tensor([True, False])

        for sched_h in (_RaisingEqScheduler(), _TensorEqScheduler()):
            self.assertIn("AffineProbPath(scheduler=", repr(AffineProbPath(sched_h)))
            self.assertIn(
                "GeodesicProbPath(scheduler=",
                repr(GeodesicProbPath(sched_h, Sphere())),
            )
        self.assertIn("AffineProbPath(", repr(object.__new__(AffineProbPath)))
        self.assertEqual(repr(object.__new__(CondOTProbPath)), "CondOTProbPath()")
        self.assertIn("GeodesicProbPath(", repr(object.__new__(GeodesicProbPath)))

    def test_condot_and_poly_sample_hot_path_op_counts_and_pre_dispatch_proxy(
        self,
    ) -> None:
        """CondOT/Poly(0.5) sample skip wasted ov_diff ops under grad and detect pre_dispatch make_fx."""
        x0 = torch.zeros((4, 8), dtype=torch.float32)
        x1 = torch.ones((4, 8), dtype=torch.float32)
        t = torch.full((4,), 0.5, dtype=torch.float32)

        condot = CondOTProbPath()
        with torch.no_grad(), _OpRecorder() as rec_condot:
            _ = condot.sample(x_0=x0, x_1=x1, t=t)
        self.assertLessEqual(rec_condot.count, 20)

        poly = AffineProbPath(PolynomialConvexScheduler(0.5))
        x0_g = x0.clone().requires_grad_(True)
        x1_g = x1.clone().requires_grad_(True)
        t_g = t.clone().requires_grad_(True)
        with _OpRecorder() as rec_poly_g:
            s = poly.sample(x_0=x0_g, x_1=x1_g, t=t_g)
        self.assertTrue(torch.isfinite(s.dx_t).all())
        self.assertTrue(math.isfinite(s.dx_t.sum().item()))
        # Moving ov_diff into the no-grad branch removes the dead isinf and (< 1.0) checks.
        self.assertLessEqual(rec_poly_g.isinf_count, 3)
        self.assertEqual(rec_poly_g.lt_one_count, 0)

        # _is_proxy_or_fake tracks make_fx (including pre_dispatch=True) and respects
        # disable_proxy_modes_tracing() across PyTorch 2.1-2.16.
        self.assertFalse(_is_proxy_or_fake(x0))
        has_get_proxy_mode = hasattr(_pt, "get_proxy_mode")
        for pre in (False, True):
            seen: List[bool] = []
            seen_disabled: List[bool] = []

            def _trace_fn(x: torch.Tensor) -> torch.Tensor:
                seen.append(_is_proxy_or_fake(x))
                with disable_proxy_modes_tracing():
                    seen_disabled.append(_is_proxy_or_fake(x))
                return x + 1.0

            make_fx(_trace_fn, pre_dispatch=pre)(torch.zeros(2))
            self.assertEqual(seen, [True])
            if not pre or has_get_proxy_mode:
                self.assertEqual(seen_disabled, [False])


if __name__ == "__main__":
    unittest.main()
