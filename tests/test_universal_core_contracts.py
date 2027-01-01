# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

"""Auto-discovering universal contract guardrails for ``flow_matching``.

Instead of testing only one-off historical bugs, this suite dynamically discovers
every concrete ``Scheduler``, ``Manifold``, ``ProbPath``, ``Solver``, and ``_Loss``
subclass exported under ``flow_matching`` (failing loudly if a newly added class
is not covered) and enforces universal invariants across all of them:

1. Numerical stability at boundaries/endpoints and ``float64`` central-difference
   derivative consistency.
2. Unselected sibling-row backward gradient isolation (a singular or non-finite
   row in batch slot 0 must never poison gradients of healthy batch slot 1).
3. Half-precision (``float16``/``bfloat16``) and ``float32``/``float64`` dtype
   preservation and overflow-free loss accumulation.
4. Arbitrary event ranks (``(B, D)``, ``(B, L, D)``, ``(B, C, H, W)``) and
   ``B = 0`` / ``B = 1`` edge shapes.
5. Execution-mode & lifecycle safety: ``torch.compile(fullgraph=True)``,
   ``torch.func.vmap``, ``torch.no_grad()``, ``torch.inference_mode()``,
   ``pickle`` round-trip, zero RNG leaks, and safe ``extra_repr()`` / ``repr()``.
6. Zero accidental CUDA host syncs under ``torch.cuda.set_sync_debug_mode("error")``
   and 0-D CPU scalar time compatibility on CUDA devices.
"""

import importlib
import inspect
import pickle
import pkgutil
import unittest
import warnings
from typing import Any, Dict, List, Set, Tuple, Type

import flow_matching

import torch
from flow_matching.loss import ConditionalFlowMatchingLoss, MixturePathGeneralizedKL
from flow_matching.path import (
    AffineProbPath,
    CondOTProbPath,
    GeodesicProbPath,
    MixtureDiscreteProbPath,
    ProbPath,
    sample_ot_coupling,
    sinkhorn_plan,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    edm_time_grid,
    LinearVPScheduler,
    logsnr_time_grid,
    PolynomialConvexScheduler,
    sample_logit_normal,
    sample_u_shaped,
    Scheduler,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import (
    MixtureDiscreteEulerSolver,
    ODESolver,
    RiemannianODESolver,
    SDESolver,
    Solver,
)
from flow_matching.utils import CFGModelWrapper, ModelWrapper
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    geodesic,
    Manifold,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)
from torch import nn, Tensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.modules.loss import _Loss


def _discover_concrete_subclasses(base_cls: Type[Any]) -> Set[Type[Any]]:
    """Dynamically discover every concrete public subclass of ``base_cls`` in ``flow_matching``."""
    found: Set[Type[Any]] = set()
    for mod_info in pkgutil.walk_packages(
        flow_matching.__path__, prefix="flow_matching."
    ):
        mod = importlib.import_module(mod_info.name)
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                name.startswith("_")
                or obj is base_cls
                or getattr(obj, "__module__", None) != mod_info.name
            ):
                continue
            if issubclass(obj, base_cls) and not inspect.isabstract(obj):
                found.add(obj)
    return found


class _ZeroVelocity(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return torch.zeros_like(x)


class _LinearVelocity(ModelWrapper):
    def __init__(self, scale: float = 0.25) -> None:
        super().__init__(nn.Identity())
        self.scale = scale

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return self.scale * x


class _UniformProbModel(ModelWrapper):
    def __init__(self, vocab_size: int) -> None:
        super().__init__(nn.Identity())
        self.vocab_size = vocab_size

    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return torch.full(
            (*x.shape, self.vocab_size),
            1.0 / self.vocab_size,
            device=x.device,
            dtype=torch.float32,
        )


class _HostileReprModule(nn.Module):
    def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
        return torch.zeros_like(x)

    def __repr__(self) -> str:
        raise RuntimeError("Hostile __repr__ must not be called by extra_repr()")


def _make_manifold_points(
    manifold: Manifold,
    shape_prefix: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Generate two valid points ``(x, y)`` and a small tangent ``u`` on ``manifold``."""
    if isinstance(manifold, SO3):
        dim = 9
    elif isinstance(manifold, ProductManifold):
        dim = sum(manifold.dims)
    else:
        dim = 3

    def _draw() -> Tuple[Tensor, Tensor, Tensor]:
        if isinstance(manifold, PoincareBall):
            raw_x = 0.25 * torch.randn(*shape_prefix, dim, dtype=dtype, device=device)
            raw_y = 0.25 * torch.randn(*shape_prefix, dim, dtype=dtype, device=device)
        elif isinstance(manifold, ProductManifold):
            raw_x = 0.25 * torch.randn(*shape_prefix, dim, dtype=dtype, device=device)
            raw_y = 0.25 * torch.randn(*shape_prefix, dim, dtype=dtype, device=device)
        elif isinstance(manifold, SO3):
            eye = (
                torch.eye(3, dtype=torch.float32, device=device)
                .to(dtype=dtype)
                .reshape(9)
            )
            raw_x = eye + 0.15 * torch.randn(
                *shape_prefix, dim, dtype=dtype, device=device
            )
            raw_y = eye + 0.15 * torch.randn(
                *shape_prefix, dim, dtype=dtype, device=device
            )
        else:
            raw_x = torch.randn(*shape_prefix, dim, dtype=dtype, device=device) + 0.3
            raw_y = torch.randn(*shape_prefix, dim, dtype=dtype, device=device) - 0.3
        x = manifold.projx(raw_x)
        y = manifold.projx(raw_y)
        u = manifold.proju(
            x, 0.1 * torch.randn(*shape_prefix, dim, dtype=dtype, device=device)
        )
        return x, y, u

    if device.type == "cuda":
        with torch.random.fork_rng(devices=[device.index or 0]):
            torch.cuda.manual_seed(seed)
            return _draw()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return _draw()


class TestUniversalCoreContracts(unittest.TestCase):
    def test_all_schedulers_universal_math_dtype_isolation_compile_and_lifecycle(
        self,
    ) -> None:
        """Auto-discover every Scheduler and enforce endpoints, derivatives, dtypes, isolation, compile, vmap, pickle, and repr."""
        discovered = _discover_concrete_subclasses(Scheduler)
        registry: Dict[Type[Scheduler], List[Scheduler]] = {
            CondOTScheduler: [CondOTScheduler()],
            PolynomialConvexScheduler: [
                PolynomialConvexScheduler(n=0.5),
                PolynomialConvexScheduler(n=2.0),
            ],
            VPScheduler: [
                VPScheduler(beta_min=0.1, beta_max=20.0),
                VPScheduler(beta_min=0.0, beta_max=20.0),
            ],
            LinearVPScheduler: [LinearVPScheduler()],
            CosineScheduler: [CosineScheduler()],
        }
        self.assertEqual(
            discovered,
            set(registry),
            f"Unregistered concrete Scheduler subclass(es): {discovered ^ set(registry)}",
        )

        try:
            for cls, instances in registry.items():
                for sched in instances:
                    with self.subTest(scheduler=repr(sched)):
                        # 1. Float64 central-difference derivative & inverse oracles.
                        t_int = torch.tensor([0.15, 0.5, 0.85], dtype=torch.float64)
                        out = sched(t_int)
                        h = 1e-6
                        out_p = sched(t_int + h)
                        out_m = sched(t_int - h)
                        d_alpha_fd = (out_p.alpha_t - out_m.alpha_t) / (2.0 * h)
                        d_sigma_fd = (out_p.sigma_t - out_m.sigma_t) / (2.0 * h)
                        torch.testing.assert_close(
                            out.d_alpha_t, d_alpha_fd, rtol=1e-5, atol=1e-6
                        )
                        torch.testing.assert_close(
                            out.d_sigma_t, d_sigma_fd, rtol=1e-5, atol=1e-6
                        )

                        snr = out.alpha_t / out.sigma_t
                        t_rec = sched.snr_inverse(snr)
                        torch.testing.assert_close(t_rec, t_int, rtol=1e-5, atol=1e-6)
                        self.assertTrue(
                            bool(
                                torch.isfinite(
                                    sched.snr_inverse(
                                        torch.tensor(
                                            [float("inf")], dtype=torch.float64
                                        )
                                    )
                                ).all()
                            )
                        )
                        if isinstance(sched, ConvexScheduler):
                            torch.testing.assert_close(
                                sched.kappa_inverse(out.alpha_t),
                                t_int,
                                rtol=1e-5,
                                atol=1e-6,
                            )

                        # 2. Dtype preservation across fp16/bf16/fp32/fp64.
                        for dt in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                            torch.float64,
                        ):
                            t_dt = torch.tensor([0.2, 0.8], dtype=dt)
                            o_dt = sched(t_dt)
                            for field in (
                                o_dt.alpha_t,
                                o_dt.sigma_t,
                                o_dt.d_alpha_t,
                                o_dt.d_sigma_t,
                            ):
                                self.assertEqual(field.dtype, dt)
                                self.assertTrue(bool(torch.isfinite(field).all()))

                        # 3. Sibling-row backward gradient isolation:
                        # singular/NaN row 0 must NEVER poison healthy row 1's gradient.
                        t_ref = torch.tensor(
                            [0.45], dtype=torch.float64, requires_grad=True
                        )
                        o_ref = sched(t_ref)
                        (g_ref,) = torch.autograd.grad(
                            (
                                o_ref.alpha_t
                                + o_ref.sigma_t
                                + o_ref.d_alpha_t
                                + o_ref.d_sigma_t
                            ).sum(),
                            t_ref,
                        )
                        for bad_t in (0.0, 1.0, float("nan")):
                            t_pair = torch.tensor(
                                [bad_t, 0.45], dtype=torch.float64, requires_grad=True
                            )
                            o_pair = sched(t_pair)
                            loss_good = (
                                o_pair.alpha_t[1]
                                + o_pair.sigma_t[1]
                                + o_pair.d_alpha_t[1]
                                + o_pair.d_sigma_t[1]
                            )
                            (g_pair,) = torch.autograd.grad(loss_good, t_pair)
                            self.assertTrue(bool(torch.isfinite(g_pair[1])))
                            torch.testing.assert_close(
                                g_pair[1:2], g_ref, rtol=1e-6, atol=1e-6
                            )

                        # 4. torch.compile(fullgraph=True, dynamic=True) & vmap.
                        def _eval_sched(tt: Tensor) -> Tensor:
                            so = sched(tt)
                            return so.alpha_t + so.sigma_t + so.d_alpha_t + so.d_sigma_t

                        compiled = torch.compile(
                            _eval_sched,
                            backend="aot_eager",
                            fullgraph=True,
                            dynamic=True,
                        )
                        t_c = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)
                        torch.testing.assert_close(
                            compiled(t_c), _eval_sched(t_c), rtol=1e-5, atol=1e-6
                        )
                        torch.testing.assert_close(
                            torch.func.vmap(_eval_sched)(t_c.unsqueeze(-1)).squeeze(-1),
                            _eval_sched(t_c),
                            rtol=1e-5,
                            atol=1e-6,
                        )

                        # 5. Pickle round-trip & concise repr.
                        reloaded = pickle.loads(pickle.dumps(sched))
                        torch.testing.assert_close(
                            reloaded(t_c).alpha_t,
                            sched(t_c).alpha_t,
                            rtol=0.0,
                            atol=0.0,
                        )
                        self.assertIsInstance(repr(sched), str)
                        self.assertGreater(len(repr(sched)), 0)
        finally:
            torch._dynamo.reset()

    def test_all_manifolds_universal_geometry_ranks_dtypes_isolation_and_compile(
        self,
    ) -> None:
        """Auto-discover every Manifold and enforce geometry, ranks, dtypes, coincident grads, isolation, compile, vmap, and pickle."""
        discovered = _discover_concrete_subclasses(Manifold)
        registry: Dict[Type[Manifold], Manifold] = {
            Euclidean: Euclidean(),
            Sphere: Sphere(),
            FlatTorus: FlatTorus(),
            SO3: SO3(),
            PoincareBall: PoincareBall(c=1.0),
            ProductManifold: ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
        }
        self.assertEqual(
            discovered,
            set(registry),
            f"Unregistered concrete Manifold subclass(es): {discovered ^ set(registry)}",
        )

        cpu = torch.device("cpu")
        try:
            for cls, manifold in registry.items():
                with self.subTest(manifold=cls.__name__):
                    # 1. Geometry axioms & central-diff geodesic velocity in float64.
                    x, y, u = _make_manifold_points(
                        manifold, (3,), torch.float64, cpu, 11
                    )
                    torch.testing.assert_close(
                        manifold.projx(x), x, rtol=1e-6, atol=1e-6
                    )
                    torch.testing.assert_close(
                        manifold.proju(x, u), u, rtol=1e-6, atol=1e-6
                    )
                    torch.testing.assert_close(
                        manifold.expmap(x, manifold.logmap(x, y)),
                        y,
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    torch.testing.assert_close(
                        manifold.logmap(x, manifold.expmap(x, u)),
                        u,
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    d_xy = manifold.dist(x, y)
                    d_yx = manifold.dist(y, x)
                    self.assertTrue(bool((d_xy >= -1e-7).all()))
                    torch.testing.assert_close(d_xy, d_yx, rtol=1e-5, atol=1e-6)

                    # Coincident point dist(x, x) and zero-tangent expmap(x, 0) finite gradients.
                    x_c = x.clone().requires_grad_(True)
                    u_z = torch.zeros_like(x, requires_grad=True)
                    d_same = manifold.dist(x_c, x.detach())
                    torch.testing.assert_close(
                        d_same, torch.zeros_like(d_same), rtol=0.0, atol=1e-6
                    )
                    (g_dist,) = torch.autograd.grad(d_same.sum(), x_c)
                    self.assertTrue(bool(torch.isfinite(g_dist).all()))
                    exp_z = manifold.expmap(x.detach(), u_z)
                    (g_exp,) = torch.autograd.grad(exp_z.sum(), u_z)
                    self.assertTrue(bool(torch.isfinite(g_exp).all()))

                    # Central-diff geodesic velocity check.
                    t_g = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float64)
                    xt_g, dxt_g = manifold.geodesic_and_velocity(
                        x, y, t_g, torch.ones_like(t_g)
                    )
                    h = 1e-6
                    xp, _ = manifold.geodesic_and_velocity(
                        x, y, t_g + h, torch.ones_like(t_g)
                    )
                    xm, _ = manifold.geodesic_and_velocity(
                        x, y, t_g - h, torch.ones_like(t_g)
                    )
                    torch.testing.assert_close(
                        dxt_g, (xp - xm) / (2.0 * h), rtol=1e-4, atol=1e-5
                    )
                    self.assertEqual(xt_g.shape, x.shape)

                    # 2. Arbitrary event ranks (B, D), (B, L, D), (B, C, H, D) and B = 0.
                    for prefix in ((2,), (2, 3), (2, 2, 2), (0,)):
                        xr, yr, ur = _make_manifold_points(
                            manifold, prefix, torch.float32, cpu, 17
                        )
                        self.assertEqual(manifold.projx(xr).shape, xr.shape)
                        self.assertEqual(manifold.proju(xr, ur).shape, ur.shape)
                        self.assertEqual(manifold.expmap(xr, ur).shape, xr.shape)
                        self.assertEqual(manifold.logmap(xr, yr).shape, xr.shape)
                        self.assertEqual(manifold.dist(xr, yr).shape, prefix)

                    # 3. Dtype preservation across fp16/bf16/fp32/fp64.
                    for dt in (
                        torch.float16,
                        torch.bfloat16,
                        torch.float32,
                        torch.float64,
                    ):
                        xd, yd, ud = _make_manifold_points(manifold, (2,), dt, cpu, 23)
                        for res in (
                            manifold.projx(xd),
                            manifold.proju(xd, ud),
                            manifold.expmap(xd, ud),
                            manifold.logmap(xd, yd),
                            manifold.dist(xd, yd),
                        ):
                            self.assertEqual(res.dtype, dt)
                            self.assertTrue(bool(torch.isfinite(res).all()))

                    # 4. Sibling-row backward gradient isolation (NaN row 0 must not poison row 1).
                    x2, y2, u2 = _make_manifold_points(
                        manifold, (2,), torch.float32, cpu, 31
                    )
                    x2_bad = x2.clone()
                    x2_bad[0] = float("nan")
                    x2_bad.requires_grad_(True)
                    y2_bad = y2.clone()
                    y2_bad[0] = float("nan")
                    y2_bad.requires_grad_(True)
                    u2_bad = u2.clone()
                    u2_bad[0] = float("nan")
                    u2_bad.requires_grad_(True)
                    for name, out_t, inputs in (
                        ("projx", manifold.projx(x2_bad), (x2_bad,)),
                        ("proju", manifold.proju(x2_bad, u2_bad), (x2_bad, u2_bad)),
                        ("expmap", manifold.expmap(x2_bad, u2_bad), (x2_bad, u2_bad)),
                        ("logmap", manifold.logmap(x2_bad, y2_bad), (x2_bad, y2_bad)),
                        ("dist", manifold.dist(x2_bad, y2_bad), (x2_bad, y2_bad)),
                    ):
                        grads = torch.autograd.grad(
                            out_t[1].sum(),
                            inputs,
                            retain_graph=False,
                            allow_unused=True,
                        )
                        self.assertTrue(
                            any(g is not None for g in grads),
                            f"{cls.__name__}.{name} returned no gradients",
                        )
                        for g in grads:
                            if g is not None:
                                self.assertTrue(
                                    bool(torch.isfinite(g[1]).all()),
                                    f"{cls.__name__}.{name} leaked non-finite grad into healthy row 1",
                                )

                    # 5. torch.compile(fullgraph=True), vmap, pickle, repr.
                    x_c, y_c, u_c = _make_manifold_points(
                        manifold, (2,), torch.float32, cpu, 41
                    )

                    def _m_fn(a: Tensor, b: Tensor, v: Tensor) -> Tensor:
                        return manifold.expmap(a, v) + manifold.logmap(a, b)

                    c_fn = torch.compile(_m_fn, backend="aot_eager", fullgraph=True)
                    torch.testing.assert_close(
                        c_fn(x_c, y_c, u_c), _m_fn(x_c, y_c, u_c), rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        torch.func.vmap(_m_fn)(x_c, y_c, u_c),
                        _m_fn(x_c, y_c, u_c),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    reloaded = pickle.loads(pickle.dumps(manifold))
                    torch.testing.assert_close(
                        reloaded.dist(x_c, y_c),
                        manifold.dist(x_c, y_c),
                        rtol=0.0,
                        atol=0.0,
                    )
                    self.assertIsInstance(repr(manifold), str)
        finally:
            torch._dynamo.reset()

    def test_all_prob_paths_universal_shapes_dtypes_conservation_and_isolation(
        self,
    ) -> None:
        """Auto-discover every ProbPath and enforce ranks, dtypes, conversions, conservation, isolation, compile, and pickle."""
        discovered = _discover_concrete_subclasses(ProbPath)
        registry: Dict[Type[ProbPath], ProbPath] = {
            AffineProbPath: AffineProbPath(scheduler=VPScheduler(0.1, 20.0)),
            CondOTProbPath: CondOTProbPath(),
            GeodesicProbPath: GeodesicProbPath(
                scheduler=CondOTScheduler(), manifold=Sphere()
            ),
            MixtureDiscreteProbPath: MixtureDiscreteProbPath(
                scheduler=PolynomialConvexScheduler(n=2.0)
            ),
        }
        self.assertEqual(
            discovered,
            set(registry),
            f"Unregistered concrete ProbPath subclass(es): {discovered ^ set(registry)}",
        )

        try:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(101)
                for cls, path in registry.items():
                    with self.subTest(path=cls.__name__):
                        if isinstance(path, MixtureDiscreteProbPath):
                            for shape in ((2, 4), (2, 3, 4), (0, 4), (1, 3)):
                                for tok_dt in (
                                    torch.uint8,
                                    torch.int16,
                                    torch.int32,
                                    torch.int64,
                                ):
                                    x0 = torch.zeros(shape, dtype=tok_dt)
                                    x1 = torch.ones(shape, dtype=tok_dt)
                                    t = torch.linspace(0.2, 0.8, shape[0])
                                    smp = path.sample(x_0=x0, x_1=x1, t=t)
                                    self.assertEqual(smp.x_t.shape, shape)
                                    self.assertEqual(smp.x_t.dtype, tok_dt)
                            # Rate-sum conservation & sibling-row backward isolation.
                            logits = torch.randn(
                                2, 3, 5, dtype=torch.float32, requires_grad=True
                            )
                            xt = torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.long)
                            t_pair = torch.tensor(
                                [1.0, 0.4], dtype=torch.float32, requires_grad=True
                            )
                            rates = path.posterior_to_velocity(logits, xt, t_pair)
                            torch.testing.assert_close(
                                rates[1].sum(dim=-1),
                                torch.zeros(3, dtype=torch.float32),
                                rtol=0.0,
                                atol=1e-5,
                            )
                            gl, gt = torch.autograd.grad(
                                rates[1].sum(), (logits, t_pair)
                            )
                            self.assertTrue(bool(torch.isfinite(gl[1]).all()))
                            self.assertTrue(bool(torch.isfinite(gt[1])))
                            # Mixed-rank ambiguous shape rejected.
                            with self.assertRaises(ValueError):
                                path.posterior_to_velocity(
                                    torch.zeros(2, 3, 5),
                                    torch.zeros(2, 3, dtype=torch.long),
                                    torch.full((2, 3, 2), 0.5),
                                )
                        else:
                            shapes: Tuple[Tuple[int, ...], ...] = (
                                ((2, 3), (2, 4, 3), (0, 3), (1, 3))
                                if isinstance(path, GeodesicProbPath)
                                else ((2, 3), (2, 4, 3), (2, 2, 3, 3), (0, 3), (1, 3))
                            )
                            for c_shape in shapes:
                                for dt in (
                                    torch.float16,
                                    torch.bfloat16,
                                    torch.float32,
                                    torch.float64,
                                ):
                                    x0 = torch.randn(c_shape, dtype=dt)
                                    x1 = torch.randn(c_shape, dtype=dt)
                                    if isinstance(path, GeodesicProbPath):
                                        x0 = path.manifold.projx(x0 + 0.3)
                                        x1 = path.manifold.projx(x1 - 0.3)
                                    t = torch.linspace(0.2, 0.8, c_shape[0], dtype=dt)
                                    c_smp = path.sample(x_0=x0, x_1=x1, t=t)
                                    self.assertEqual(c_smp.x_t.shape, c_shape)
                                    self.assertEqual(c_smp.dx_t.shape, c_shape)
                                    self.assertEqual(c_smp.x_t.dtype, dt)
                                    self.assertEqual(c_smp.dx_t.dtype, dt)
                                    self.assertTrue(
                                        bool(torch.isfinite(c_smp.x_t).all())
                                    )
                                    self.assertTrue(
                                        bool(torch.isfinite(c_smp.dx_t).all())
                                    )

                            if isinstance(path, AffineProbPath):
                                # All 6 conversion round-trips + sibling-row isolation at t=0,1.
                                x0 = torch.randn(2, 4, dtype=torch.float64)
                                x1 = torch.randn(2, 4, dtype=torch.float64)
                                t_m = torch.tensor([0.3, 0.7], dtype=torch.float64)
                                a_smp = path.sample(x_0=x0, x_1=x1, t=t_m)
                                vel = path.target_to_velocity(x1, a_smp.x_t, t_m)
                                eps = path.velocity_to_epsilon(vel, a_smp.x_t, t_m)
                                x1_rec = path.epsilon_to_target(eps, a_smp.x_t, t_m)
                                vel_rec = path.epsilon_to_velocity(eps, a_smp.x_t, t_m)
                                x1_v = path.velocity_to_target(vel, a_smp.x_t, t_m)
                                eps_t = path.target_to_epsilon(x1, a_smp.x_t, t_m)
                                torch.testing.assert_close(
                                    x1_rec, x1, rtol=1e-5, atol=1e-5
                                )
                                torch.testing.assert_close(
                                    vel_rec, vel, rtol=1e-5, atol=1e-5
                                )
                                torch.testing.assert_close(
                                    x1_v, x1, rtol=1e-5, atol=1e-5
                                )
                                torch.testing.assert_close(
                                    eps_t, eps, rtol=1e-5, atol=1e-5
                                )

                                # Sibling-row backward isolation on conversion at singular t=1.
                                xt_p = a_smp.x_t.clone().requires_grad_(True)
                                x1_p = x1.clone().requires_grad_(True)
                                t_p = torch.tensor(
                                    [1.0, 0.5], dtype=torch.float64, requires_grad=True
                                )
                                v_p = path.target_to_velocity(x1_p, xt_p, t_p)
                                gx1, gxt, gt = torch.autograd.grad(
                                    v_p[1].sum(), (x1_p, xt_p, t_p)
                                )
                                self.assertTrue(bool(torch.isfinite(gx1[1]).all()))
                                self.assertTrue(bool(torch.isfinite(gxt[1]).all()))
                                self.assertTrue(bool(torch.isfinite(gt[1])))

                            # Compiled fullgraph sample check.
                            c_samp = torch.compile(
                                lambda a, b, tt: path.sample(x_0=a, x_1=b, t=tt).x_t,
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            x0_c = torch.ones(2, 3, dtype=torch.float32)
                            x1_c = torch.full((2, 3), 2.0, dtype=torch.float32)
                            if isinstance(path, GeodesicProbPath):
                                x0_c = path.manifold.projx(x0_c)
                                x1_c = path.manifold.projx(x1_c)
                            t_c = torch.tensor([0.25, 0.75], dtype=torch.float32)
                            torch.testing.assert_close(
                                c_samp(x0_c, x1_c, t_c),
                                path.sample(x_0=x0_c, x_1=x1_c, t=t_c).x_t,
                                rtol=1e-5,
                                atol=1e-5,
                            )

                        reloaded = pickle.loads(pickle.dumps(path))
                        self.assertIs(type(reloaded), cls)
                        self.assertIsInstance(repr(path), str)
        finally:
            torch._dynamo.reset()

    def test_all_solvers_universal_api_dtypes_grad_modes_pickle_and_hostile_repr(
        self,
    ) -> None:
        """Auto-discover every Solver and enforce default time_grid=None, dtypes, grad modes, B=0, RNG, pickle, and safe extra_repr."""
        discovered = _discover_concrete_subclasses(Solver)
        disc_path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        registry: Dict[Type[Solver], Solver] = {
            ODESolver: ODESolver(velocity_model=_LinearVelocity()),
            SDESolver: SDESolver(
                velocity_model=_LinearVelocity(), scheduler=CondOTScheduler()
            ),
            RiemannianODESolver: RiemannianODESolver(
                manifold=Sphere(), velocity_model=_ZeroVelocity()
            ),
            MixtureDiscreteEulerSolver: MixtureDiscreteEulerSolver(
                model=_UniformProbModel(vocab_size=4),
                path=disc_path,
                vocabulary_size=4,
            ),
        }
        self.assertEqual(
            discovered,
            set(registry),
            f"Unregistered concrete Solver subclass(es): {discovered ^ set(registry)}",
        )

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(202)
            for cls, solver in registry.items():
                with self.subTest(solver=cls.__name__):
                    # 1. No mutable Tensor default on sample().
                    sig = inspect.signature(cls.sample)
                    self.assertIn("time_grid", sig.parameters)
                    self.assertIsNone(sig.parameters["time_grid"].default)

                    if isinstance(solver, MixtureDiscreteEulerSolver):
                        x_tok = torch.zeros(2, 4, dtype=torch.long)
                        out = solver.sample(x_init=x_tok, step_size=0.5)
                        self.assertEqual(out.shape, x_tok.shape)
                        self.assertEqual(out.dtype, torch.long)
                        # inference_mode + B=0 + duplicate time_grid.
                        with torch.inference_mode():
                            out_inf = solver.sample(
                                x_init=x_tok,
                                step_size=None,
                                time_grid=torch.tensor([0.0, 0.5, 0.5, 1.0]),
                            )
                            self.assertEqual(out_inf.shape, x_tok.shape)
                        out_empty = solver.sample(
                            x_init=torch.empty(0, 4, dtype=torch.long), step_size=0.5
                        )
                        self.assertEqual(out_empty.shape, (0, 4))
                    else:
                        # 2. Half & full precision preservation + preserve_time_dtype.
                        for dt in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                            torch.float64,
                        ):
                            x = torch.tensor(
                                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=dt
                            )
                            for ptd in (None, False, True):
                                kwargs: Dict[str, Any] = {
                                    "x_init": x,
                                    "step_size": 0.5,
                                    "preserve_time_dtype": ptd,
                                }
                                if isinstance(solver, SDESolver):
                                    kwargs["diffusion_coeff"] = 0.0
                                out_c = solver.sample(**kwargs)
                                self.assertIsInstance(out_c, Tensor)
                                if not isinstance(out_c, Tensor):
                                    continue
                                self.assertEqual(out_c.shape, x.shape)
                                self.assertEqual(out_c.dtype, dt)
                                self.assertTrue(bool(torch.isfinite(out_c).all()))

                        # 3. enable_grad=True works even inside torch.no_grad().
                        x_g = torch.tensor(
                            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                            dtype=torch.float32,
                            requires_grad=True,
                        )
                        with torch.no_grad():
                            kw_g: Dict[str, Any] = {
                                "x_init": x_g,
                                "step_size": 0.5,
                                "enable_grad": True,
                            }
                            if isinstance(solver, SDESolver):
                                kw_g["diffusion_coeff"] = 0.0
                            out_g = solver.sample(**kw_g)
                        self.assertIsInstance(out_g, Tensor)
                        if isinstance(out_g, Tensor):
                            self.assertTrue(out_g.requires_grad)
                            (gx,) = torch.autograd.grad(out_g.sum(), x_g)
                            self.assertTrue(bool(torch.isfinite(gx).all()))

                        # 4. inference_mode & B=0.
                        with torch.inference_mode():
                            kw_i: Dict[str, Any] = {
                                "x_init": torch.empty(0, 3, dtype=torch.float32),
                                "step_size": 0.5,
                            }
                            if isinstance(solver, SDESolver):
                                kw_i["diffusion_coeff"] = 0.0
                            out_e = solver.sample(**kw_i)
                            self.assertIsInstance(out_e, Tensor)
                            if isinstance(out_e, Tensor):
                                self.assertEqual(out_e.shape, (0, 3))

                    # 5. Pickle round-trip & hostile child extra_repr() safety.
                    reloaded = pickle.loads(pickle.dumps(solver))
                    self.assertIs(type(reloaded), cls)
                    self.assertIsInstance(solver.extra_repr(), str)

            # Hostile __repr__ model must never crash extra_repr() on any solver.
            hostile = _HostileReprModule()
            for s_hostile in (
                ODESolver(velocity_model=hostile),  # type: ignore[arg-type]
                SDESolver(velocity_model=hostile, scheduler=CondOTScheduler()),  # type: ignore[arg-type]
                RiemannianODESolver(manifold=Sphere(), velocity_model=hostile),  # type: ignore[arg-type]
                MixtureDiscreteEulerSolver(
                    model=hostile, path=disc_path, vocabulary_size=4  # type: ignore[arg-type]
                ),
            ):
                self.assertIsInstance(s_hostile.extra_repr(), str)

    def test_all_losses_wrappers_and_utilities_universal_contracts(self) -> None:
        """Auto-discover every _Loss and enforce >=fp32 outputs, sibling-row grad isolation, compile, make_fx, pickle, and safe extra_repr."""
        discovered_losses = _discover_concrete_subclasses(_Loss)
        expected_losses = {ConditionalFlowMatchingLoss, MixturePathGeneralizedKL}
        self.assertEqual(
            discovered_losses,
            expected_losses,
            f"Unregistered concrete _Loss subclass(es): {discovered_losses ^ expected_losses}",
        )

        try:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(303)
                # 1. ConditionalFlowMatchingLoss: >=fp32, sibling-row isolation, compile, pickle, repr.
                cpath = CondOTProbPath()
                cfm = ConditionalFlowMatchingLoss(path=cpath, loss_weight="min_snr")
                for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    x0 = torch.randn(2, 3, dtype=dt)
                    x1 = torch.randn(2, 3, dtype=dt)
                    t = torch.tensor([0.25, 0.75], dtype=dt)
                    smp = cpath.sample(x_0=x0, x_1=x1, t=t)
                    pred = torch.randn(2, 3, dtype=dt, requires_grad=True)
                    loss_val = cfm(pred, smp)
                    expected_dt = (
                        torch.float64 if dt == torch.float64 else torch.float32
                    )
                    self.assertEqual(loss_val.dtype, expected_dt)
                    self.assertTrue(bool(torch.isfinite(loss_val)))
                # Masked-out NaN row 0 must not poison row 1 gradient.
                smp_i = cpath.sample(
                    x_0=torch.zeros(2, 3),
                    x_1=torch.ones(2, 3),
                    t=torch.tensor([0.3, 0.7]),
                )
                pred_i = torch.tensor(
                    [[float("nan"), 0.0, 0.0], [0.5, 0.5, 0.5]], requires_grad=True
                )
                mask_i = torch.tensor([0.0, 1.0])
                (gp,) = torch.autograd.grad(cfm(pred_i, smp_i, mask=mask_i), pred_i)
                self.assertTrue(bool(torch.isfinite(gp[1]).all()))
                # Compiled fullgraph & make_fx parity for ConditionalFlowMatchingLoss.
                pred_c = torch.randn(2, 3, dtype=torch.float32)
                x0_c = torch.randn(2, 3, dtype=torch.float32)
                x1_c = torch.randn(2, 3, dtype=torch.float32)
                t_c = torch.tensor([0.25, 0.75], dtype=torch.float32)

                def _eval_cfm(p: Tensor, a: Tensor, b: Tensor, tt: Tensor) -> Tensor:
                    return cfm(p, cpath.sample(x_0=a, x_1=b, t=tt))

                c_cfm = torch.compile(_eval_cfm, backend="aot_eager", fullgraph=True)
                fx_cfm = make_fx(_eval_cfm)(pred_c, x0_c, x1_c, t_c)
                eager_cfm = _eval_cfm(pred_c, x0_c, x1_c, t_c)
                torch.testing.assert_close(
                    c_cfm(pred_c, x0_c, x1_c, t_c), eager_cfm, rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    fx_cfm(pred_c, x0_c, x1_c, t_c), eager_cfm, rtol=1e-5, atol=1e-6
                )
                self.assertIsInstance(cfm.extra_repr(), str)
                self.assertIs(
                    type(pickle.loads(pickle.dumps(cfm))), ConditionalFlowMatchingLoss
                )

                # 2. MixturePathGeneralizedKL: >=fp32, sibling-row isolation at t=1 & all -inf, compile, make_fx, pickle, repr.
                dpath = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
                kl = MixturePathGeneralizedKL(path=dpath, reduction="none")
                for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    lg = torch.randn(2, 3, 5, dtype=dt)
                    x1_t = torch.zeros(2, 3, dtype=torch.long)
                    xt_t = torch.ones(2, 3, dtype=torch.long)
                    t_t = torch.tensor([0.25, 0.75], dtype=dt)
                    lv = kl(logits=lg, x_1=x1_t, x_t=xt_t, t=t_t)
                    expected_dt = (
                        torch.float64 if dt == torch.float64 else torch.float32
                    )
                    self.assertEqual(lv.dtype, expected_dt)
                    self.assertTrue(bool(torch.isfinite(lv).all()))
                lg_bad = torch.randn(2, 3, 5, dtype=torch.float32)
                lg_bad[0] = float("-inf")
                lg_bad.requires_grad_(True)
                t_bad = torch.tensor(
                    [1.0, 0.4], dtype=torch.float32, requires_grad=True
                )
                lv_bad = kl(
                    logits=lg_bad,
                    x_1=torch.zeros(2, 3, dtype=torch.long),
                    x_t=torch.ones(2, 3, dtype=torch.long),
                    t=t_bad,
                )
                gl_b, gt_b = torch.autograd.grad(lv_bad[1].sum(), (lg_bad, t_bad))
                self.assertTrue(bool(torch.isfinite(gl_b[1]).all()))
                self.assertTrue(bool(torch.isfinite(gt_b[1])))
                # Compiled fullgraph & make_fx parity for MixturePathGeneralizedKL.
                lg_c = torch.randn(2, 3, 5, dtype=torch.float32)
                x1_k = torch.zeros(2, 3, dtype=torch.long)
                xt_k = torch.ones(2, 3, dtype=torch.long)

                def _eval_kl(
                    lg_: Tensor, a_: Tensor, b_: Tensor, tt_: Tensor
                ) -> Tensor:
                    return kl(logits=lg_, x_1=a_, x_t=b_, t=tt_)

                c_kl = torch.compile(_eval_kl, backend="aot_eager", fullgraph=True)
                fx_kl = make_fx(_eval_kl)(lg_c, x1_k, xt_k, t_c)
                eager_kl = _eval_kl(lg_c, x1_k, xt_k, t_c)
                torch.testing.assert_close(
                    c_kl(lg_c, x1_k, xt_k, t_c), eager_kl, rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    fx_kl(lg_c, x1_k, xt_k, t_c), eager_kl, rtol=1e-5, atol=1e-6
                )
                self.assertIsInstance(kl.extra_repr(), str)
                self.assertIs(
                    type(pickle.loads(pickle.dumps(kl))), MixturePathGeneralizedKL
                )

                # 3. CFGModelWrapper, ScheduleTransformedModel, OT coupling, time_samplers.
                cfg = CFGModelWrapper(
                    _LinearVelocity(),
                    uncond_kwargs={"y": None},
                    guidance_scale=1.5,
                    guidance_interval=(0.2, 0.8),
                )
                x_cfg = torch.randn(2, 4, requires_grad=True)
                out_cfg = cfg(
                    x_cfg, torch.tensor([0.1, 0.5]), y=torch.zeros(2, dtype=torch.long)
                )
                self.assertTrue(bool(torch.isfinite(out_cfg).all()))
                self.assertIsInstance(cfg.extra_repr(), str)
                self.assertIs(type(pickle.loads(pickle.dumps(cfg))), CFGModelWrapper)

                stm = ScheduleTransformedModel(
                    _LinearVelocity(), CondOTScheduler(), CosineScheduler()
                )
                out_stm = stm(torch.randn(2, 3), torch.tensor([0.25, 0.75]))
                self.assertTrue(bool(torch.isfinite(out_stm).all()))
                self.assertIsInstance(stm.extra_repr(), str)
                self.assertIs(
                    type(pickle.loads(pickle.dumps(stm))), ScheduleTransformedModel
                )

                plan = sinkhorn_plan(torch.randn(4, 3), torch.randn(4, 3), reg=0.1)
                self.assertEqual(plan.shape, (4, 4))
                self.assertTrue(bool(torch.isfinite(plan).all()))
                c0, c1 = sample_ot_coupling(
                    torch.randn(4, 3), torch.randn(4, 3), reg=0.1
                )
                self.assertEqual(c0.shape, (4, 3))
                self.assertEqual(c1.shape, (4, 3))

                for fn_grid in (edm_time_grid, logsnr_time_grid):
                    g = fn_grid(6)
                    self.assertEqual(g.shape, (7,))
                    self.assertTrue(bool(torch.isfinite(g).all()))
                for fn_samp in (sample_logit_normal, sample_u_shaped):
                    s = fn_samp((8,))
                    self.assertEqual(s.shape, (8,))
                    self.assertTrue(bool(((s > 0.0) & (s < 1.0)).all()))
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_zero_host_syncs_and_cpu_scalar_time_across_core_apis(self) -> None:
        """Enforce zero CUDA host syncs across core hot paths and 0-D CPU scalar t on CUDA."""
        device = torch.device("cuda", torch.cuda.current_device())
        # Pre-initialize CUDA/allocator/RNG outside strict sync error mode.
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.manual_seed(404)
            t_cuda = torch.tensor([0.25, 0.75], device=device, dtype=torch.float32)
            x0 = torch.randn(4, 3, device=device, dtype=torch.float32)
            x1 = torch.randn(4, 3, device=device, dtype=torch.float32)
            t4 = torch.tensor([0.2, 0.4, 0.6, 0.8], device=device, dtype=torch.float32)
            x_tok = torch.randint(0, 5, (2, 4), device=device, dtype=torch.long)
            y_tok = torch.randint(0, 5, (2, 4), device=device, dtype=torch.long)
            logits = torch.randn(2, 4, 5, device=device, dtype=torch.float32)

            schedulers = [
                CondOTScheduler(),
                PolynomialConvexScheduler(n=2.0),
                VPScheduler(0.1, 20.0),
                LinearVPScheduler(),
                CosineScheduler(),
            ]
            manifolds: List[Manifold] = [
                Euclidean(),
                Sphere(),
                FlatTorus(),
                SO3(),
                PoincareBall(c=1.0),
                ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
            ]
            m_inputs = [
                _make_manifold_points(m, (2,), torch.float32, device, 500 + idx)
                for idx, m in enumerate(manifolds)
            ]
            cpath = CondOTProbPath()
            dpath = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
            cfm = ConditionalFlowMatchingLoss(path=cpath, loss_weight="min_snr")
            kl = MixturePathGeneralizedKL(path=dpath)
            cfg = CFGModelWrapper(
                _LinearVelocity(), uncond_kwargs={"y": None}, guidance_scale=1.5
            )
            stm = ScheduleTransformedModel(
                _LinearVelocity(), CondOTScheduler(), CosineScheduler()
            )
            sde = SDESolver(_LinearVelocity(), CondOTScheduler())
            disc_solver = MixtureDiscreteEulerSolver(
                model=_UniformProbModel(vocab_size=5),
                path=dpath,
                vocabulary_size=5,
            )
            y_cond = torch.zeros(4, device=device, dtype=torch.long)
            t_cpu_scalar = torch.tensor(0.5, device="cpu", dtype=torch.float32)

            # Warm up once before enabling strict sync debug mode.
            _ = sinkhorn_plan(x0, x1, reg=0.1)

            prev_mode = torch.cuda.get_sync_debug_mode()
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Synchronization debug mode is a prototype feature",
                        category=UserWarning,
                    )
                    torch.cuda.set_sync_debug_mode("error")

                for sched in schedulers:
                    _ = sched(t_cuda)
                for m, (xm, ym, um) in zip(manifolds, m_inputs, strict=True):
                    _ = m.projx(xm)
                    _ = m.proju(xm, um)
                    _ = m.expmap(xm, um)
                    _ = m.logmap(xm, ym)
                    _ = m.dist(xm, ym)
                smp = cpath.sample(x_0=x0, x_1=x1, t=t4)
                _ = cfm(torch.zeros_like(x0), smp)
                _ = dpath.posterior_to_velocity(logits, x_tok, t_cuda)
                _ = kl(logits=logits, x_1=y_tok, x_t=x_tok, t=t_cuda)
                _ = sinkhorn_plan(x0, x1, reg=0.1)
                _ = sample_ot_coupling(x0, x1, reg=0.1)
                _ = cfg(x0, t4, y=y_cond)
                _ = stm(x0, t4)
            finally:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Synchronization debug mode is a prototype feature",
                        category=UserWarning,
                    )
                    torch.cuda.set_sync_debug_mode(prev_mode)

            # 0-D CPU scalar t on CUDA states across core APIs (intentional H2D scalar transfer)
            # plus CUDA solver execution.
            out_sde = sde.sample(x_init=x0, step_size=0.5, diffusion_coeff=0.1)
            self.assertEqual(out_sde.device, device)
            self.assertTrue(bool(torch.isfinite(out_sde).all()))
            out_disc = disc_solver.sample(x_init=x_tok, step_size=0.5)
            self.assertEqual(out_disc.device, device)
            self.assertEqual(out_disc.shape, x_tok.shape)
            out_v = cpath.target_to_velocity(x1, smp.x_t, t_cpu_scalar)
            out_stm = stm(x0, t_cpu_scalar)
            self.assertEqual(out_v.device, device)
            self.assertEqual(out_stm.device, device)
            for m, (xm, ym, _) in zip(manifolds, m_inputs, strict=True):
                g_out = geodesic(m, xm, ym)(t_cpu_scalar)
                self.assertEqual(g_out.device, device)
                self.assertTrue(bool(torch.isfinite(g_out).all()))

        # Verify finite results after leaving strict sync mode.
        self.assertTrue(bool(torch.isfinite(smp.x_t).all()))


if __name__ == "__main__":
    unittest.main()
