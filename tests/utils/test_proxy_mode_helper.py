# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any, List
from unittest import mock

import flow_matching.path.path as path_mod
import flow_matching.solver.utils as solver_utils
import flow_matching.utils.utils as utils_mod

import torch
import torch.fx.experimental.proxy_tensor as _pt
from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, make_fx
from torch.utils._python_dispatch import TorchDispatchMode


class _ConstOneVel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        return torch.ones_like(x)


class NonProxyTorchDispatchMode(TorchDispatchMode):
    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        return func(*args, **(kwargs or {}))


class TestProxyModeHelper(unittest.TestCase):
    def test_single_canonical_helper_identity(self) -> None:
        """path.path and solver.utils re-export the utils.utils helpers (same objects)."""
        self.assertIs(path_mod._is_compiling, utils_mod._is_compiling)
        self.assertIs(path_mod._is_fake_tensor, utils_mod._is_fake_tensor)
        self.assertIs(path_mod._has_active_proxy_mode, utils_mod._has_active_proxy_mode)
        self.assertIs(solver_utils._is_compiling, utils_mod._is_compiling)
        self.assertIs(solver_utils._is_fake_tensor, utils_mod._is_fake_tensor)
        self.assertIs(
            solver_utils._has_active_proxy_mode, utils_mod._has_active_proxy_mode
        )

    def test_is_compiling_and_is_fake_tensor(self) -> None:
        """_is_compiling detects torch.compile traces and _is_fake_tensor detects FakeTensor."""
        self.assertFalse(utils_mod._is_compiling())
        x = torch.zeros(2)
        self.assertFalse(utils_mod._is_fake_tensor(x))
        with FakeTensorMode():
            self.assertTrue(utils_mod._is_fake_tensor(torch.zeros(2)))

        seen_compiling: List[bool] = []

        def _fn(a: Tensor) -> Tensor:
            seen_compiling.append(utils_mod._is_compiling())
            return a + 1.0

        compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
        try:
            _ = compiled(x)
        finally:
            torch._dynamo.reset()
        self.assertEqual(seen_compiling, [True])

    def test_has_active_proxy_mode(self) -> None:
        """Unified helper tracks make_fx modes and disable_proxy_modes_tracing()."""
        self.assertFalse(utils_mod._has_active_proxy_mode())
        disable_stops_pre_dispatch = hasattr(_pt, "get_proxy_mode") or hasattr(
            torch._ops, "_get_dispatch_mode_pre_dispatch"
        )
        for mode in ("real", "fake", "symbolic"):
            for pre in (False, True):
                with self.subTest(mode=mode, pre_dispatch=pre):
                    seen_active: List[bool] = []
                    seen_disabled: List[bool] = []
                    seen_fake: List[bool] = []

                    def _trace_fn(x: Tensor) -> Tensor:
                        seen_active.append(utils_mod._has_active_proxy_mode())
                        seen_fake.append(utils_mod._is_fake_tensor(x))
                        with disable_proxy_modes_tracing():
                            seen_disabled.append(utils_mod._has_active_proxy_mode())
                        return x + 1.0

                    make_fx(_trace_fn, tracing_mode=mode, pre_dispatch=pre)(
                        torch.zeros(2)
                    )
                    self.assertEqual(seen_active, [True])
                    self.assertEqual(seen_fake, [mode != "real"])
                    if not pre or disable_stops_pre_dispatch:
                        self.assertEqual(seen_disabled, [False])

        # Patching both get_proxy_mode and get_innermost_proxy_mode simulates
        # PyTorch fallback paths where only the dispatch-mode stack is checked:
        # a custom mode whose name contains "ProxyTorchDispatchMode" is not a proxy mode.
        with (
            mock.patch.object(_pt, "get_proxy_mode", None, create=True),
            mock.patch.object(_pt, "get_innermost_proxy_mode", None, create=True),
        ):
            with NonProxyTorchDispatchMode():
                self.assertFalse(utils_mod._has_active_proxy_mode())

    def test_riemannian_solver_proxy_guards(self) -> None:
        """RiemannianODESolver keeps its guards under pre_dispatch tracing and disable_proxy_modes_tracing().

        Uses only the public solver API, so it fails by assertion on the parent
        (PyTorch 2.1-2.4 replay, PyTorch 2.1.2 disable check, and the fallback
        check on every version).
        """
        solver = RiemannianODESolver(
            manifold=Euclidean(), velocity_model=_ConstOneVel()
        )
        x0 = torch.zeros((2, 3))
        bad_grid = torch.tensor([0.0, float("nan")])

        # Public-path replay under make_fx(..., tracing_mode="real", pre_dispatch=True):
        # tracing a duplicate grid [0.0, 0.0, 1.0] must NOT bake skip_zero_steps_cpu
        # into the graph when replayed on a non-duplicate grid [0.0, 0.5, 1.0]
        # (integral of u=1 over [0, 1] is 1.0, not 0.5).
        with torch.no_grad():
            gm = make_fx(
                lambda x, g: solver.sample(x_init=x, step_size=None, time_grid=g),
                tracing_mode="real",
                pre_dispatch=True,
            )(x0, torch.tensor([0.0, 0.0, 1.0]))
            out = gm(x0, torch.tensor([0.0, 0.5, 1.0]))
        torch.testing.assert_close(out, torch.ones_like(x0), rtol=0.0, atol=1e-6)

        # Inside disable_proxy_modes_tracing() (pre_dispatch=False), NaN
        # time_grid validation in RiemannianODESolver must still raise ValueError
        # on PyTorch 2.1.2-2.16.
        nan_raised: List[bool] = []

        def _check_disabled_nan(x: Tensor) -> Tensor:
            with disable_proxy_modes_tracing():
                try:
                    solver.sample(x_init=x0, step_size=None, time_grid=bad_grid)
                    nan_raised.append(False)
                except ValueError:
                    nan_raised.append(True)
            return x + 1.0

        make_fx(_check_disabled_nan, tracing_mode="real", pre_dispatch=False)(
            torch.zeros(2)
        )
        self.assertEqual(nan_raised, [True])

        # With only the dispatch-mode stack fallback, the spoofed name must NOT
        # suppress NaN time_grid validation in RiemannianODESolver.
        with (
            mock.patch.object(_pt, "get_proxy_mode", None, create=True),
            mock.patch.object(_pt, "get_innermost_proxy_mode", None, create=True),
        ):
            with NonProxyTorchDispatchMode():
                with self.assertRaises(ValueError):
                    solver.sample(x_init=x0, step_size=None, time_grid=bad_grid)


if __name__ == "__main__":
    unittest.main()
