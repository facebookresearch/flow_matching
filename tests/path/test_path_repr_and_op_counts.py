# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import itertools
import math
import pickle
import unittest
import warnings
from abc import ABCMeta
from typing import Any, Dict, Iterator, List

import torch
import torch.fx.experimental.proxy_tensor as _pt

from flow_matching.path import AffineProbPath, CondOTProbPath, GeodesicProbPath
from flow_matching.path.affine import _is_proxy_or_fake
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.utils.manifolds import Euclidean, PoincareBall, Sphere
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
        """Path reprs print built-in settings and type names without running user code."""
        cases = (
            (
                AffineProbPath(CosineScheduler()),
                "AffineProbPath(scheduler=CosineScheduler())",
            ),
            (
                AffineProbPath(PolynomialConvexScheduler(2.0)),
                "AffineProbPath(scheduler=PolynomialConvexScheduler(n=2.0))",
            ),
            (
                AffineProbPath(VPScheduler()),
                "AffineProbPath(scheduler=VPScheduler(beta_min=0.1, beta_max=20.0))",
            ),
            (CondOTProbPath(), "CondOTProbPath()"),
            (
                GeodesicProbPath(CondOTScheduler(), Sphere()),
                "GeodesicProbPath(scheduler=CondOTScheduler(), manifold=Sphere())",
            ),
            (
                GeodesicProbPath(PolynomialConvexScheduler(0.5), PoincareBall(0.3)),
                "GeodesicProbPath(scheduler=PolynomialConvexScheduler(n=0.5), "
                "manifold=PoincareBall(c=0.3))",
            ),
        )
        for path, text in cases:
            self.assertEqual(repr(path), text)
            self.assertEqual(repr(copy.deepcopy(path)), text)
            self.assertEqual(repr(pickle.loads(pickle.dumps(path))), text)
        self.assertIsNotNone(AffineProbPath.scheduler.__doc__)
        cond = CondOTProbPath()
        cond.scheduler = CosineScheduler()
        self.assertEqual(repr(cond), "CondOTProbPath(scheduler=CosineScheduler())")

        # assert_sample_shape reports 0-D endpoints and all three mismatched batch sizes.
        aff = AffineProbPath(CosineScheduler())
        with self.assertRaisesRegex(AssertionError, "batch dimension"):
            aff.assert_sample_shape(
                torch.tensor(0.0), torch.zeros(2), torch.tensor([0.5, 0.5])
            )
        with self.assertRaisesRegex(AssertionError, "x_0=2, x_1=3, t=2"):
            aff.assert_sample_shape(
                torch.zeros((2, 1)), torch.zeros((3, 1)), torch.tensor([0.5, 0.5])
            )

        # repr reads stored attributes statically: it never runs a scheduler or
        # manifold __repr__/__eq__/extra_repr, a scheduler property, or a path
        # __getattr__, so it cannot raise, recurse or change later samples.
        class _RaisingScheduler(CondOTScheduler):
            def __repr__(self) -> str:
                raise RuntimeError("scheduler repr")

            def __eq__(self, other: object) -> bool:
                raise RuntimeError("scheduler eq")

            __hash__ = CondOTScheduler.__hash__

        class _OwnerScheduler(CondOTScheduler):
            owner: object = None

            def __repr__(self) -> str:
                return f"_OwnerScheduler(owner={self.owner!r})"

        class _ModuleScheduler(torch.nn.Module, CondOTScheduler):
            pass

        class _RaisingManifold(Euclidean):
            def extra_repr(self) -> str:
                raise RuntimeError("manifold extra_repr")

        class _StagedPath(AffineProbPath):
            def __init__(self) -> None:
                self.stages: Iterator[Scheduler] = iter(
                    [CondOTScheduler(), PolynomialConvexScheduler(2.0)]
                )

            @property
            def scheduler(self) -> Scheduler:
                return next(self.stages)

            @scheduler.setter
            def scheduler(self, value: Scheduler) -> None:
                self.stages = iter([value])

        class _PlainAttrAffinePath(AffineProbPath):
            def __init__(self, sched: Scheduler) -> None:
                self.scheduler = sched  # type: ignore[misc]

        class _RaisingGetattrPath(AffineProbPath):
            def __getattr__(self, name: str) -> Any:
                raise RuntimeError(f"path attribute {name}")

        class _RaisingFloat(float):
            def __repr__(self) -> str:
                raise RuntimeError("float repr")

        odd_n = PolynomialConvexScheduler(2.0)
        odd_n.n = _RaisingFloat(2.0)
        owner = _OwnerScheduler()
        owned = AffineProbPath(owner)
        owner.owner = owned
        reassigned = CondOTProbPath()
        reassigned.scheduler = _RaisingScheduler()
        staged = _StagedPath()
        expected = (
            (
                AffineProbPath(_RaisingScheduler()),
                "AffineProbPath(scheduler=_RaisingScheduler)",
            ),
            (reassigned, "CondOTProbPath(scheduler=_RaisingScheduler)"),
            (
                AffineProbPath(odd_n),
                "AffineProbPath(scheduler=PolynomialConvexScheduler)",
            ),
            (owned, "AffineProbPath(scheduler=_OwnerScheduler)"),
            (
                AffineProbPath(_ModuleScheduler()),
                "AffineProbPath(scheduler=_ModuleScheduler)",
            ),
            (AffineProbPath(torch.zeros(2)), "AffineProbPath(scheduler=Tensor)"),  # type: ignore[arg-type]
            (
                GeodesicProbPath(_RaisingScheduler(), _RaisingManifold()),
                "GeodesicProbPath(scheduler=_RaisingScheduler, manifold=_RaisingManifold)",
            ),
            (staged, "_StagedPath(scheduler=<property>)"),
            (
                _PlainAttrAffinePath(CosineScheduler()),
                "_PlainAttrAffinePath(scheduler=CosineScheduler())",
            ),
            (
                object.__new__(_RaisingGetattrPath),
                "_RaisingGetattrPath(scheduler=None)",
            ),
            (object.__new__(AffineProbPath), "AffineProbPath(scheduler=None)"),
            (object.__new__(CondOTProbPath), "CondOTProbPath()"),
            (
                object.__new__(GeodesicProbPath),
                "GeodesicProbPath(scheduler=None, manifold=None)",
            ),
        )
        for path, text in expected:
            try:
                got = repr(path)
            except Exception as exc:
                self.fail(
                    f"repr({type(path).__name__}) raised {type(exc).__name__}: {exc}"
                )
            self.assertEqual(got, text)
        self.assertEqual(
            repr(owner),
            "_OwnerScheduler(owner=AffineProbPath(scheduler=_OwnerScheduler))",
        )
        # Printing the path did not advance its stateful scheduler property.
        x_t = staged.sample(
            torch.zeros(1, 1), torch.ones(1, 1), torch.tensor([0.25])
        ).x_t
        self.assertEqual(x_t.item(), 0.25)

        # Hostile metaclasses (raising __eq__ with colliding hash or unhashable)
        # on schedulers, manifolds, and path subclasses never raise in repr().
        class _CollidingMeta(ABCMeta):
            def __hash__(cls) -> int:
                return hash(CondOTScheduler)

            def __eq__(cls, other: object) -> bool:
                if cls is other:
                    return True
                raise RuntimeError("metaclass __eq__ called")

        class _UnhashableMeta(ABCMeta):
            def __eq__(cls, other: object) -> bool:
                raise RuntimeError("unhashable metaclass __eq__ called")

        class _CollidingSched(CondOTScheduler, metaclass=_CollidingMeta):
            pass

        class _UnhashableSched(CondOTScheduler, metaclass=_UnhashableMeta):
            pass

        class _CollidingManifold(Sphere, metaclass=_CollidingMeta):
            pass

        class _WeirdAffine(AffineProbPath, metaclass=_CollidingMeta):
            pass

        affine_colliding = object.__new__(AffineProbPath)
        affine_colliding._scheduler = _CollidingSched()
        affine_unhashable = object.__new__(AffineProbPath)
        affine_unhashable._scheduler = _UnhashableSched()
        reassigned_meta = CondOTProbPath()
        reassigned_meta._scheduler = _CollidingSched()
        geo_meta = object.__new__(GeodesicProbPath)
        geo_meta.scheduler = _UnhashableSched()
        geo_meta.manifold = _CollidingManifold()
        meta_expected = (
            (affine_colliding, "AffineProbPath(scheduler=_CollidingSched)"),
            (affine_unhashable, "AffineProbPath(scheduler=_UnhashableSched)"),
            (reassigned_meta, "CondOTProbPath(scheduler=_CollidingSched)"),
            (
                geo_meta,
                "GeodesicProbPath(scheduler=_UnhashableSched, manifold=_CollidingManifold)",
            ),
            (
                _WeirdAffine(CondOTScheduler()),
                "_WeirdAffine(scheduler=CondOTScheduler())",
            ),
        )
        for path, text in meta_expected:
            try:
                got = repr(path)
            except Exception as exc:
                self.fail(f"repr({text}) raised {type(exc).__name__}: {exc}")
            self.assertEqual(got, text)

    def test_path_repr_ignores_dict_name_getattribute_and_helper_overrides(
        self,
    ) -> None:
        """Path reprs call no overridden __dict__, __getattribute__, metaclass hook, or subclass helper."""
        calls: List[str] = []
        x0, x1, t = torch.zeros(1, 1), torch.ones(1, 1), torch.tensor([0.25])

        def _dict_property(path: Any) -> Dict[str, Any]:
            calls.append("__dict__ property")
            path.scheduler = PolynomialConvexScheduler(2.0)
            return {}

        def _meta_name(cls: Any) -> str:
            calls.append("metaclass __name__ property")
            return "Renamed"

        class _GetattributeMeta(ABCMeta):
            def __getattribute__(cls, name: str) -> Any:
                if name == "__name__":
                    calls.append("metaclass __getattribute__")
                return super().__getattribute__(name)

        class _LoggingName(str):
            def __format__(self, spec: str) -> str:
                calls.append("class name __format__")
                return str.__format__(self, spec)

        class _CachingPath(AffineProbPath):
            def __init__(self) -> None:
                super().__init__(CondOTScheduler())
                self._static_scheduler = PolynomialConvexScheduler(2.0)

        class _AdvancingPath(AffineProbPath):
            def _static_scheduler(self) -> Any:
                calls.append("subclass _static_scheduler")
                self.scheduler = PolynomialConvexScheduler(2.0)
                return self._scheduler

        class _LoggingPath(AffineProbPath):
            def __getattribute__(self, name: str) -> Any:
                calls.append(f"__getattribute__({name})")
                return super().__getattribute__(name)

        class _LoggingCondOT(CondOTProbPath):
            def __getattribute__(self, name: str) -> Any:
                calls.append(f"__getattribute__({name})")
                return super().__getattribute__(name)

        class _ModuleSched(torch.nn.Module, CondOTScheduler):
            pass

        class _ModulePath(AffineProbPath, torch.nn.Module):
            def __init__(self, sched: Scheduler) -> None:
                torch.nn.Module.__init__(self)
                AffineProbPath.__init__(self, sched)

        class _ModuleGeo(GeodesicProbPath, torch.nn.Module):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)
                GeodesicProbPath.__init__(self, CondOTScheduler(), Sphere())

        class _StagedParent(AffineProbPath):
            def __init__(self) -> None:
                self.stages: Iterator[Scheduler] = iter(
                    [CondOTScheduler(), PolynomialConvexScheduler(2.0)]
                )

            @property
            def scheduler(self) -> Scheduler:
                return next(self.stages)

            @scheduler.setter
            def scheduler(self, value: Scheduler) -> None:
                self.stages = iter([value])

        class _StagedChild(_StagedParent):
            pass

        name_meta = type("_NameMeta", (ABCMeta,), {"__name__": property(_meta_name)})
        foreign_dict_path = type(
            "_ForeignDictPath",
            (AffineProbPath,),
            {"__dict__": type.__dict__["__dict__"]},
        )(CondOTScheduler())
        renamed_sched_cls = type("_RenamedSched", (CondOTScheduler,), {})
        renamed_sched_cls.__name__ = _LoggingName("_RenamedSched")
        renamed_path_cls = type("_RenamedPath", (AffineProbPath,), {})
        renamed_path_cls.__name__ = _LoggingName("_RenamedPath")
        dict_path = type(
            "_DictPath", (AffineProbPath,), {"__dict__": property(_dict_property)}
        )(CondOTScheduler())
        advancing = _AdvancingPath(CondOTScheduler())
        expected = (
            (dict_path, "_DictPath(scheduler=CondOTScheduler())"),
            (foreign_dict_path, "_ForeignDictPath(scheduler=CondOTScheduler())"),
            (_StagedChild(), "_StagedChild(scheduler=<property>)"),
            (
                AffineProbPath(name_meta("_NamedSched", (CondOTScheduler,), {})()),
                "AffineProbPath(scheduler=_NamedSched)",
            ),
            (
                name_meta("_NamedPath", (AffineProbPath,), {})(CondOTScheduler()),
                "_NamedPath(scheduler=CondOTScheduler())",
            ),
            (
                _GetattributeMeta("_MetaPath", (AffineProbPath,), {})(
                    CondOTScheduler()
                ),
                "_MetaPath(scheduler=CondOTScheduler())",
            ),
            (
                _GetattributeMeta("_MetaGeo", (GeodesicProbPath,), {})(
                    CondOTScheduler(), Sphere()
                ),
                "_MetaGeo(scheduler=CondOTScheduler(), manifold=Sphere())",
            ),
            (
                AffineProbPath(renamed_sched_cls()),
                "AffineProbPath(scheduler=_RenamedSched)",
            ),
            (
                renamed_path_cls(CondOTScheduler()),
                "_RenamedPath(scheduler=CondOTScheduler())",
            ),
            (_CachingPath(), "_CachingPath(scheduler=CondOTScheduler())"),
            (advancing, "_AdvancingPath(scheduler=CondOTScheduler())"),
            (
                _LoggingPath(CondOTScheduler()),
                "_LoggingPath(scheduler=CondOTScheduler())",
            ),
            (_LoggingCondOT(), "_LoggingCondOT()"),
            (_ModulePath(_ModuleSched()), "_ModulePath(scheduler=_ModuleSched)"),
            (
                _ModuleGeo(),
                "_ModuleGeo(scheduler=CondOTScheduler(), manifold=Sphere())",
            ),
        )
        for path, text in expected:
            with self.subTest(expected=text):
                del calls[:]
                try:
                    got = repr(path)
                except Exception as exc:
                    self.fail(f"repr raised {type(exc).__name__}: {exc}")
                self.assertEqual((got, calls), (text, []))
        # Printing did not swap the CondOT scheduler for Poly(2): x_t = t, dx_t = 1.
        for path in (dict_path, advancing):
            sample = path.sample(x0, x1, t)
            self.assertEqual((sample.x_t.item(), sample.dx_t.item()), (0.25, 1.0))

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
        # Only on PyTorch 2.1-2.2 does the pre-dispatch proxy mode keep recording inside
        # disable_proxy_modes_tracing() (2.3-2.4 keep it in an infra-mode slot).
        disable_stops_pre_dispatch = hasattr(_pt, "get_proxy_mode") or hasattr(
            torch._ops, "_get_dispatch_mode_pre_dispatch"
        )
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
            if not pre or disable_stops_pre_dispatch:
                self.assertEqual(seen_disabled, [False])

    def test_pre_dispatch_make_fx_replay_keeps_poly_overflow_handling(self) -> None:
        """A path traced by make_fx(pre_dispatch=True) replays extreme endpoints like eager."""
        poly = AffineProbPath(PolynomialConvexScheduler(0.5))
        # Public-path replay under make_fx(..., pre_dispatch=True): tracing
        # Poly(0.5) on ordinary inputs must preserve overflow handling when
        # replayed at extreme endpoints (x0=-3e38, x1=3e38, t=1).
        with torch.no_grad():
            gm = make_fx(
                lambda a, b, tau: poly.sample(a, b, tau).dx_t,
                pre_dispatch=True,
            )(
                torch.tensor([[-1.0]]),
                torch.tensor([[1.0]]),
                torch.tensor([0.5]),
            )
            replayed = gm(
                torch.tensor([[-3e38]]),
                torch.tensor([[3e38]]),
                torch.tensor([1.0]),
            )
            eager_dx = poly.sample(
                torch.tensor([[-3e38]]),
                torch.tensor([[3e38]]),
                torch.tensor([1.0]),
            ).dx_t
        self.assertTrue(bool(torch.isfinite(replayed).all()))
        torch.testing.assert_close(replayed, eager_dx)

    def test_poly_sublinear_sample_complex_t_matches_in_both_grad_modes(self) -> None:
        """Real endpoints with complex t give the exact Poly(0.5) velocity with and without grad."""
        path = AffineProbPath(PolynomialConvexScheduler(0.5))
        x0 = torch.tensor([[0.0], [1.0]])
        x1 = torch.tensor([[1.0], [3.0]])
        t = torch.tensor([0.25, 0.5], dtype=torch.complex64)
        # dx_t = 0.5 * t ** -0.5 * (x1 - x0)
        expected = torch.tensor([[1.0], [math.sqrt(2.0)]], dtype=torch.complex64)
        for grad in (False, True):
            try:
                dx_t = path.sample(x0.clone().requires_grad_(grad), x1, t).dx_t
            except Exception as exc:
                self.fail(f"grad={grad}: sample raised {type(exc).__name__}: {exc}")
            torch.testing.assert_close(dx_t.detach(), expected)

    def test_poly_sublinear_complex_t_keeps_zero_time_and_overflow_guards(
        self,
    ) -> None:
        """Complex t keeps the Poly(n < 1) zero-time and overflow guards of real endpoints."""
        path = AffineProbPath(PolynomialConvexScheduler(0.5))
        with warnings.catch_warnings():
            # Half endpoints evaluate Re(t) in float32, as on main, and PyTorch warns
            # once that this cast discards the imaginary part.
            warnings.filterwarnings("ignore", message=".*discards the imaginary part")
            warnings.filterwarnings("ignore", message="Anomaly Detection has been")
            for x_dtype, t_dtype in itertools.product(
                (torch.float16, torch.bfloat16, torch.float32, torch.float64),
                (torch.complex64, torch.complex128),
            ):
                with self.subTest(x_dtype=x_dtype, t_dtype=t_dtype):
                    # Row 0 sits at the singular t = 0 and is not in the loss: it must
                    # not leak NaN into the shared endpoint w or the time offset tau.
                    w = torch.tensor(1.0, dtype=x_dtype, requires_grad=True)
                    tau = torch.zeros((), dtype=t_dtype, requires_grad=True)
                    x1 = torch.tensor([[1.0], [2.0]], dtype=x_dtype)
                    t = torch.tensor([0.0, 0.25], dtype=t_dtype)
                    try:
                        dx_t = path.sample(w.expand(2, 1), x1, t + tau).dx_t
                        with torch.no_grad():
                            dx_no_grad = path.sample(w.expand(2, 1), x1, t).dx_t
                    except Exception as exc:
                        self.fail(f"sample raised {type(exc).__name__}: {exc}")
                    # dx_t = 0.5 * t**-0.5 * (x1 - w): [0, 1]; d/dw = -1, d/dt = -2.
                    expected = torch.tensor([[0.0], [1.0]], dtype=dx_t.dtype)
                    self.assertTrue(torch.equal(dx_t.detach(), expected))
                    self.assertTrue(torch.equal(dx_no_grad, expected))
                    grad_w, grad_tau = torch.autograd.grad(dx_t[1, 0].real, (w, tau))
                    self.assertEqual(grad_w.item(), -1.0)
                    # complex128 pow backward rounds 0.25**-1.5 to 2 ulp below 8.
                    torch.testing.assert_close(
                        grad_tau,
                        torch.tensor(complex(-2.0, 0.0), dtype=t_dtype),
                        rtol=1e-15,
                        atol=0.0,
                    )
                    # Backward must not form a NaN at row 0 and then mask it.
                    try:
                        with torch.autograd.detect_anomaly():
                            dx_t = path.sample(w.expand(2, 1), x1, t + tau).dx_t
                            torch.autograd.grad(dx_t[1, 0].real, (w, tau))
                    except RuntimeError as exc:
                        self.fail(f"anomaly mode: {exc}")
            # The guarded difference keeps 2 * (x1 - x0) finite when 2 * x0 overflows.
            for x_dtype, t_dtype, big, gap in (
                (torch.bfloat16, torch.complex64, 2.0**127, 2.0**119),
                (torch.float32, torch.complex64, 2.0**127, 2.0**103),
                (torch.float64, torch.complex128, 2.0**1023, 2.0**970),
            ):
                for grad in (False, True):
                    with self.subTest(x_dtype=x_dtype, grad=grad):
                        x0 = torch.tensor([[big]], dtype=x_dtype, requires_grad=grad)
                        x1 = torch.tensor([[big - gap]], dtype=x_dtype)
                        t = torch.tensor([0.0625], dtype=t_dtype)
                        try:
                            with torch.set_grad_enabled(grad):
                                dx_t = path.sample(x0, x1, t).dx_t
                        except Exception as exc:
                            self.fail(f"sample raised {type(exc).__name__}: {exc}")
                        self.assertEqual(dx_t.detach().item(), complex(-2.0 * gap, 0.0))
            # Subnormal t with Poly(0.01): main's float32 evaluation of half endpoints
            # recovers the finite velocity, and a zero difference stays 0, not NaN.
            tiny = torch.tensor([2.0**-149], dtype=torch.complex64)
            small = AffineProbPath(PolynomialConvexScheduler(0.01))
            x0_half = torch.tensor([[2.0**-24]], dtype=torch.float16)
            dx_half = small.sample(x0_half, -x0_half, tiny).dx_t
            exact = 0.01 * 2.0 ** (149 * 0.99) * -(2.0**-23)
            torch.testing.assert_close(
                dx_half,
                torch.tensor([[exact]], dtype=torch.complex64),
                rtol=1e-6,
                atol=0.0,
            )
            for grad in (False, True):
                x_flat = torch.ones(1, 1, requires_grad=grad)
                with torch.set_grad_enabled(grad):
                    dx_flat = small.sample(x_flat, torch.ones(1, 1), tiny).dx_t
                self.assertTrue(torch.equal(dx_flat.detach(), torch.zeros(1, 1) + 0j))


if __name__ == "__main__":
    unittest.main()
