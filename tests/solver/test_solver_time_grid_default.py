# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import subprocess
import sys
import textwrap
import unittest
from typing import Any, Callable, List
from unittest import mock

import torch
import torch.fx.experimental.proxy_tensor as _pt

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.solver import (
    MixtureDiscreteEulerSolver,
    ODESolver,
    RiemannianODESolver,
)
from flow_matching.solver.utils import _has_active_proxy_mode, get_nearest_times
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, Sphere
from torch import Tensor
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, make_fx
from torch.utils._python_dispatch import TorchDispatchMode

_IMPORT_DTYPE_SCRIPT = textwrap.dedent("""
    import torch

    torch.set_default_dtype(torch.float64)
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import CondOTScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver, ODESolver, RiemannianODESolver
    from flow_matching.utils import ModelWrapper
    from flow_matching.utils.manifolds import Euclidean

    torch.set_default_dtype(torch.float32)
    seen = []


    class Vel(ModelWrapper):
        def __init__(self):
            super().__init__(torch.nn.Identity())

        def forward(self, x, t, **extras):
            seen.append(t.dtype)
            return x * torch.cos(3.0 * t).to(x.dtype) + t.to(x.dtype)


    class Prob(ModelWrapper):
        def __init__(self):
            super().__init__(torch.nn.Identity())

        def forward(self, x, t, **extras):
            seen.append(t.dtype)
            return torch.full((*x.shape, 2), 0.5)


    x = torch.linspace(-1.0, 1.0, 6).reshape(2, 3)
    fwd = torch.tensor([0.0, 1.0], dtype=torch.float64)
    bwd = torch.tensor([1.0, 0.0], dtype=torch.float64)
    lp0 = lambda z: -0.5 * (z * z).sum(dim=-1)
    ode = ODESolver(Vel())
    riem = RiemannianODESolver(Euclidean(), Vel())
    disc = MixtureDiscreteEulerSolver(Prob(), MixtureDiscreteProbPath(CondOTScheduler()), 2)
    pairs = [
        (ode.sample(x, 0.1), ode.sample(x, 0.1, time_grid=fwd)),
        (ode.compute_likelihood(x, lp0, 0.1)[1], ode.compute_likelihood(x, lp0, 0.1, time_grid=bwd)[1]),
        (riem.sample(x, 0.1, preserve_time_dtype=True), riem.sample(x, 0.1, time_grid=fwd, preserve_time_dtype=True)),
    ]
    seen.clear()
    disc.sample(torch.zeros(2, 3, dtype=torch.long), 0.25)
    disc_dtypes = set(seen)
    if not all(a.dtype == b.dtype and torch.equal(a, b) for a, b in pairs) or disc_dtypes != {torch.float64}:
        raise SystemExit("omitted time_grid differs from the import-time default dtype grid")
    """)

_IMPORT_HALF_AUTOCAST_SCRIPT = textwrap.dedent("""
    import torch

    torch.set_default_dtype(torch.float16)
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import CondOTScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver, ODESolver, RiemannianODESolver
    from flow_matching.utils import ModelWrapper
    from flow_matching.utils.manifolds import Euclidean

    torch.set_default_dtype(torch.float32)


    class Vel(ModelWrapper):
        def __init__(self):
            super().__init__(torch.nn.Identity())

        def forward(self, x, t, **extras):
            return 0.25 * x + torch.sin(t)


    class Prob(ModelWrapper):
        def __init__(self):
            super().__init__(torch.nn.Identity())

        def forward(self, x, t, **extras):
            return torch.full((*x.shape, 2), 0.5)


    def seeded(fn):
        torch.manual_seed(0)
        return fn()


    fwd = torch.tensor([0.0, 1.0], dtype=torch.float16)
    bwd = torch.tensor([1.0, 0.0], dtype=torch.float16)
    lp0 = lambda z: -0.5 * (z * z).sum(dim=-1)
    ode = ODESolver(Vel())
    riem = RiemannianODESolver(Euclidean(), Vel())
    disc = MixtureDiscreteEulerSolver(Prob(), MixtureDiscreteProbPath(CondOTScheduler()), 2)
    x = torch.linspace(-1.0, 1.0, 6).reshape(2, 3)
    xd = torch.zeros(2, 3, dtype=torch.long)
    # float16 grids under CPU bfloat16 autocast: torch.cat of such grids raises.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pairs = [
            (ode.sample(x, 0.25), ode.sample(x, 0.25, time_grid=fwd)),
            (
                ode.sample(x, 0.25, log_p0=lp0, exact_divergence=True)[1],
                ode.sample(x, 0.25, time_grid=fwd, log_p0=lp0, exact_divergence=True)[1],
            ),
            (
                ode.compute_likelihood(x, lp0, 0.25, exact_divergence=True)[1],
                ode.compute_likelihood(x, lp0, 0.25, time_grid=bwd, exact_divergence=True)[1],
            ),
            (riem.sample(x, 0.25), riem.sample(x, 0.25, time_grid=fwd)),
            (
                seeded(lambda: disc.sample(xd, 0.25)),
                seeded(lambda: disc.sample(xd, 0.25, time_grid=fwd)),
            ),
        ]
    if not all(a.dtype == b.dtype and torch.equal(a, b) for a, b in pairs):
        raise SystemExit("omitted time_grid differs from the float16 grid under autocast")
    """)


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        self.count = 0

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.count += 1
        return func(*args, **(kwargs or {}))


class _LinearVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return 0.5 * x + 1.0


class _DeterministicTokenOneModel(ModelWrapper):
    def __init__(self, vocab_size: int = 2) -> None:
        super().__init__(torch.nn.Identity())
        self.vocab_size = vocab_size

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        probs = torch.zeros(
            (*x.shape, self.vocab_size), device=x.device, dtype=torch.float32
        )
        probs[..., 1] = 1.0
        return probs


class TestSolverTimeGridDefault(unittest.TestCase):
    def test_solvers_have_no_mutable_default_time_grid_and_match_explicit_grids(
        self,
    ) -> None:
        """All 4 solver entry points default time_grid to None and match explicit grids bitwise."""
        for fn in (
            ODESolver.sample,
            ODESolver.compute_likelihood,
            RiemannianODESolver.sample,
            MixtureDiscreteEulerSolver.sample,
        ):
            self.assertIsNone(inspect.signature(fn).parameters["time_grid"].default)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        log_p0: Callable[[Tensor], Tensor] = lambda z: -0.5 * (z * z).sum(dim=-1)

        for dev in devices:
            with self.subTest(device=dev):
                x0 = torch.zeros((2, 3), device=dev, dtype=torch.float32)
                tg_fwd = torch.tensor([0.0, 1.0], device=dev, dtype=torch.float32)
                tg_bwd = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float32)

                ode = ODESolver(_LinearVelocity())
                # Keyword default vs explicit
                y_ode_def = ode.sample(x0, step_size=0.25, method="euler")
                y_ode_exp = ode.sample(
                    x0, step_size=0.25, method="euler", time_grid=tg_fwd
                )
                self.assertTrue(torch.equal(y_ode_def, y_ode_exp))

                # Positional call without log_p0 (time_grid=None)
                y_ode_pos = ode.sample(x0, 0.25, "euler", 1e-5, 1e-5, None)
                self.assertTrue(torch.equal(y_ode_pos, y_ode_exp))

                # Positional overload 3 with log_p0 and time_grid=None (verified by mypy too!)
                y_ll_pos, ll_pos = ode.sample(
                    x0, 0.25, "euler", 1e-5, 1e-5, None, False, False, log_p0, True
                )
                y_ll_exp, ll_exp = ode.sample(
                    x0,
                    step_size=0.25,
                    method="euler",
                    time_grid=tg_fwd,
                    log_p0=log_p0,
                    exact_divergence=True,
                )
                self.assertTrue(torch.equal(y_ll_pos, y_ll_exp))
                self.assertTrue(torch.equal(ll_pos, ll_exp))

                # compute_likelihood default vs explicit (keyword & positional)
                x1_ode, ll_def = ode.compute_likelihood(
                    x_1=x0,
                    log_p0=log_p0,
                    step_size=0.25,
                    method="euler",
                    exact_divergence=True,
                )
                x1_ode_pos, ll_pos_cl = ode.compute_likelihood(
                    x0, log_p0, 0.25, "euler", 1e-5, 1e-5, None, False, True
                )
                x1_ode_exp, ll_exp_cl = ode.compute_likelihood(
                    x_1=x0,
                    log_p0=log_p0,
                    step_size=0.25,
                    method="euler",
                    time_grid=tg_bwd,
                    exact_divergence=True,
                )
                self.assertTrue(torch.equal(x1_ode, x1_ode_exp))
                self.assertTrue(torch.equal(ll_def, ll_exp_cl))
                self.assertTrue(torch.equal(x1_ode_pos, x1_ode_exp))
                self.assertTrue(torch.equal(ll_pos_cl, ll_exp_cl))

                # RiemannianODESolver default vs explicit (keyword & positional)
                riem = RiemannianODESolver(Euclidean(), _LinearVelocity())
                y_riem_def = riem.sample(x0, step_size=0.25, method="euler")
                y_riem_pos = riem.sample(x0, 0.25, True, True, "euler", None)
                y_riem_exp = riem.sample(
                    x0, step_size=0.25, method="euler", time_grid=tg_fwd
                )
                self.assertTrue(torch.equal(y_riem_def, y_riem_exp))
                self.assertTrue(torch.equal(y_riem_pos, y_riem_exp))

                # MixtureDiscreteEulerSolver default vs explicit (keyword & positional)
                disc = MixtureDiscreteEulerSolver(
                    model=_DeterministicTokenOneModel(3),
                    path=MixtureDiscreteProbPath(CondOTScheduler()),
                    vocabulary_size=3,
                )
                x_disc = torch.zeros((4, 5), device=dev, dtype=torch.long)
                with torch.random.fork_rng(
                    devices=[torch.cuda.current_device()] if dev == "cuda" else []
                ):
                    if dev == "cuda":
                        torch.cuda.manual_seed(11)
                    else:
                        torch.default_generator.manual_seed(11)
                    y_disc_def = disc.sample(x_init=x_disc, step_size=0.25)
                with torch.random.fork_rng(
                    devices=[torch.cuda.current_device()] if dev == "cuda" else []
                ):
                    if dev == "cuda":
                        torch.cuda.manual_seed(11)
                    else:
                        torch.default_generator.manual_seed(11)
                    y_disc_pos = disc.sample(x_disc, 0.25, 0.0, torch.float32, None)
                with torch.random.fork_rng(
                    devices=[torch.cuda.current_device()] if dev == "cuda" else []
                ):
                    if dev == "cuda":
                        torch.cuda.manual_seed(11)
                    else:
                        torch.default_generator.manual_seed(11)
                    y_disc_exp = disc.sample(
                        x_init=x_disc, step_size=0.25, time_grid=tg_fwd
                    )
                self.assertTrue(torch.equal(y_disc_def, y_disc_exp))
                self.assertTrue(torch.equal(y_disc_pos, y_disc_exp))

                # Non-Tensor time_grid (and bool/complex 0-D time_grid on Riemannian) raise TypeError.
                with self.assertRaises(TypeError):
                    ode.sample(x0, step_size=0.25, time_grid=[0.0, 1.0])  # type: ignore[call-overload]
                with self.assertRaises(TypeError):
                    ode.compute_likelihood(
                        x_1=x0,
                        log_p0=log_p0,
                        step_size=0.25,
                        time_grid=[1.0, 0.0],  # type: ignore[arg-type]
                    )
                with self.assertRaises(TypeError):
                    riem.sample(x0, step_size=0.25, time_grid=[0.0, 1.0])  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    riem.sample(x0, step_size=None, time_grid=torch.tensor(True))
                with self.assertRaises(TypeError):
                    disc.sample(
                        x_init=x_disc,
                        step_size=0.25,
                        time_grid=[0.0, 1.0],  # type: ignore[arg-type]
                    )
                with self.assertRaises(TypeError):
                    disc.sample(x_init=[0, 1], step_size=0.25)  # type: ignore[arg-type]

    def test_omitted_time_grid_keeps_import_time_default_dtype(self) -> None:
        """A default dtype set before import still sets the omitted grid dtype, as in 1.x."""
        res = subprocess.run(
            [sys.executable, "-c", _IMPORT_DTYPE_SCRIPT],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])

    def test_omitted_time_grid_with_half_import_dtype_under_autocast(self) -> None:
        """A float16 default dtype set before import still works under bfloat16 autocast."""
        res = subprocess.run(
            [sys.executable, "-c", _IMPORT_HALF_AUTOCAST_SCRIPT],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])

    def test_proxy_fallback_ignores_non_proxy_modes(self) -> None:
        """The PyTorch < 2.5 fallback matches ProxyTorchDispatchMode by type, not by name."""

        class NonProxyTorchDispatchMode(TorchDispatchMode):
            def __torch_dispatch__(
                self, func: Any, types: Any, args: Any = (), kwargs: Any = None
            ) -> Any:
                return func(*args, **(kwargs or {}))

        # Hide get_proxy_mode (PyTorch >= 2.5) so every CI version runs the fallback.
        with mock.patch.object(_pt, "get_proxy_mode", None, create=True):
            with NonProxyTorchDispatchMode():
                self.assertFalse(_has_active_proxy_mode())
                with self.assertRaises(ValueError):
                    get_nearest_times(
                        torch.tensor([float("nan")]), torch.tensor([0.0, 1.0])
                    )

    def test_proxy_mode_detection_extra_repr_and_op_count_bounds(self) -> None:
        """_has_active_proxy_mode tracks make_fx modes, solver repr is getattr-safe, and op counts stay bounded."""
        self.assertFalse(_has_active_proxy_mode())
        has_get_proxy_mode = hasattr(_pt, "get_proxy_mode")
        for mode in ("real", "fake", "symbolic"):
            for pre in (False, True):
                seen: List[bool] = []
                seen_disabled: List[bool] = []
                nan_raised: List[bool] = []

                def _trace_fn(x: Tensor) -> Tensor:
                    seen.append(_has_active_proxy_mode())
                    with disable_proxy_modes_tracing():
                        seen_disabled.append(_has_active_proxy_mode())
                        if mode == "real" and (not pre or has_get_proxy_mode):
                            try:
                                get_nearest_times(
                                    torch.tensor([float("nan")]),
                                    torch.tensor([0.0, 1.0]),
                                )
                                nan_raised.append(False)
                            except ValueError:
                                nan_raised.append(True)
                    return x + 1.0

                make_fx(_trace_fn, tracing_mode=mode, pre_dispatch=pre)(torch.zeros(2))
                self.assertEqual(seen, [True])
                if not pre or has_get_proxy_mode:
                    self.assertEqual(seen_disabled, [False])
                    if mode == "real":
                        self.assertEqual(nan_raised, [True])

        riem = RiemannianODESolver(Sphere(), _LinearVelocity())
        self.assertEqual(repr(riem).count("Sphere()"), 1)
        disc = MixtureDiscreteEulerSolver(
            model=_DeterministicTokenOneModel(4),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=4,
        )
        self.assertIn("vocabulary_size=4", repr(disc))
        self.assertEqual(
            object.__new__(MixtureDiscreteEulerSolver).extra_repr(),
            "vocabulary_size=None",
        )

        # Deterministic TorchDispatchMode op-count regression bounds (total + per-step delta).
        x0 = torch.zeros((2, 4), dtype=torch.float32)
        ode = ODESolver(_LinearVelocity())
        with torch.no_grad(), _OpCounter() as cnt_ode4:
            _ = ode.sample(x0, step_size=0.25, method="euler")
        with torch.no_grad(), _OpCounter() as cnt_ode8:
            _ = ode.sample(x0, step_size=0.125, method="euler")
        self.assertLessEqual(cnt_ode4.count, 100)
        self.assertLessEqual(cnt_ode8.count - cnt_ode4.count, 40)

        riem_euc = RiemannianODESolver(Euclidean(), _LinearVelocity())
        with torch.no_grad(), _OpCounter() as cnt_riem4:
            _ = riem_euc.sample(x0, step_size=0.25, method="euler")
        with torch.no_grad(), _OpCounter() as cnt_riem8:
            _ = riem_euc.sample(x0, step_size=0.125, method="euler")
        self.assertLessEqual(cnt_riem4.count, 95)
        self.assertLessEqual(cnt_riem8.count - cnt_riem4.count, 60)

        x_disc = torch.zeros((4, 8), dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            with _OpCounter() as cnt_disc4:
                _ = disc.sample(x_init=x_disc, step_size=0.25)
            with _OpCounter() as cnt_disc8:
                _ = disc.sample(x_init=x_disc, step_size=0.125)
        self.assertLessEqual(cnt_disc4.count, 180)
        self.assertLessEqual(cnt_disc8.count - cnt_disc4.count, 120)


if __name__ == "__main__":
    unittest.main()
