# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import unittest
from typing import Any, Iterator, List, Tuple

import torch
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)


@contextlib.contextmanager
def _count_method_calls(cls: type, attr: str) -> Iterator[List[int]]:
    orig = getattr(cls, attr)
    counter = [0]

    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        counter[0] += 1
        return orig(self, *args, **kwargs)

    setattr(cls, attr, _wrapped)
    try:
        yield counter
    finally:
        setattr(cls, attr, orig)


def _reference_factor_loop(
    pm: ProductManifold,
    method: str,
    *tensors: torch.Tensor,
    alpha_t: torch.Tensor | None = None,
    d_alpha_t: torch.Tensor | None = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Independent per-factor reference matching unbatched ProductManifold math."""
    if method == "projx":
        (x,) = tensors
        xs = torch.split(x, list(pm.dims), dim=-1)
        return torch.cat(
            [m.projx(xi) for m, xi in zip(pm._iter_manifolds(), xs)], dim=-1
        )
    a, b = torch.broadcast_tensors(tensors[0], tensors[1])
    xs = torch.split(a, list(pm.dims), dim=-1)
    ys = torch.split(b, list(pm.dims), dim=-1)
    if method in ("expmap", "logmap", "proju"):
        return torch.cat(
            [
                getattr(m, method)(xi, yi)
                for m, xi, yi in zip(pm._iter_manifolds(), xs, ys)
            ],
            dim=-1,
        )
    if method == "dist":
        sq = [
            m.dist(xi.to(torch.float64), yi.to(torch.float64), keepdim=True).square()
            for m, xi, yi in zip(pm._iter_manifolds(), xs, ys)
        ]
        return torch.sqrt(torch.cat(sq, dim=-1).sum(dim=-1)).to(
            dtype=torch.result_type(a, b)
        )
    if method == "geodesic_and_velocity":
        assert alpha_t is not None and d_alpha_t is not None
        pairs = [
            m.geodesic_and_velocity(xi, yi, alpha_t, d_alpha_t)
            for m, xi, yi in zip(pm._iter_manifolds(), xs, ys)
        ]
        return (
            torch.cat([p[0] for p in pairs], dim=-1),
            torch.cat([p[1] for p in pairs], dim=-1),
        )
    raise ValueError(f"Unsupported method {method}")


class TestProductManifoldHomogeneousBatching(unittest.TestCase):
    def test_homogeneous_runs_collapse_calls_and_match_componentwise_oracle(
        self,
    ) -> None:
        # 1. Pure homogeneous Sphere(3) x 8 collapses to 1 single Sphere call per op.
        pm_spheres = ProductManifold(*[(Sphere(), 3)] * 8)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            x_raw = torch.randn(6, 24, dtype=torch.float64)
            y_raw = torch.randn(6, 24, dtype=torch.float64)
            u_raw = torch.randn(6, 24, dtype=torch.float64)

        x = pm_spheres.projx(x_raw)
        y = pm_spheres.projx(y_raw)
        u = pm_spheres.proju(x, u_raw)
        alpha_t = torch.linspace(0.1, 0.9, 6, dtype=torch.float64).unsqueeze(-1)
        d_alpha_t = torch.ones_like(alpha_t)

        for method_name, call_args, ref_args, ref_kwargs in (
            ("projx", (x_raw,), (x_raw,), {}),
            ("proju", (x, u_raw), (x, u_raw), {}),
            ("expmap", (x, u), (x, u), {}),
            ("logmap", (x, y), (x, y), {}),
            ("dist", (x, y), (x, y), {}),
            (
                "geodesic_and_velocity",
                (x, y, alpha_t, d_alpha_t),
                (x, y),
                {"alpha_t": alpha_t, "d_alpha_t": d_alpha_t},
            ),
        ):
            target_attr = "_dist_components" if method_name == "dist" else method_name
            with self.subTest(method=method_name):
                with _count_method_calls(Sphere, target_attr) as calls:
                    actual = getattr(pm_spheres, method_name)(*call_args)
                self.assertEqual(calls[0], 1)
                expected = _reference_factor_loop(
                    pm_spheres, method_name, *ref_args, **ref_kwargs
                )
                if isinstance(actual, tuple):
                    assert isinstance(expected, tuple)
                    torch.testing.assert_close(
                        actual[0], expected[0], rtol=0.0, atol=1e-12
                    )
                    torch.testing.assert_close(
                        actual[1], expected[1], rtol=0.0, atol=1e-12
                    )
                else:
                    assert isinstance(expected, torch.Tensor)
                    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)

        # 1b. Sphere runs cap chunk width at 8 factors to bound eager peak memory.
        pm_spheres_10 = ProductManifold(*[(Sphere(), 3)] * 10)
        x10 = pm_spheres_10.projx(torch.ones(2, 30, dtype=torch.float64))
        with _count_method_calls(Sphere, "projx") as calls_10:
            pm_spheres_10.projx(x10)
        self.assertEqual(calls_10[0], 2)

        # 2. Mixed runs: [Sphere(3), Sphere(3), Sphere(4), FlatTorus(2), FlatTorus(3),
        #    Euclidean(1), Euclidean(2)] -> 2 Sphere calls (batched 2x3 + single 4),
        #    1 FlatTorus call (fused 5), 1 Euclidean call (fused 3).
        pm_mixed = ProductManifold(
            (Sphere(), 3),
            (Sphere(), 3),
            (Sphere(), 4),
            (FlatTorus(), 2),
            (FlatTorus(), 3),
            (Euclidean(), 1),
            (Euclidean(), 2),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(102)
            cases = [
                ("1d", (18,), (18,), torch.tensor(0.4, dtype=torch.float64)),
                (
                    "2d",
                    (4, 18),
                    (4, 18),
                    torch.linspace(0.1, 0.9, 4, dtype=torch.float64).unsqueeze(-1),
                ),
                (
                    "3d",
                    (2, 3, 18),
                    (2, 3, 18),
                    torch.tensor([[[0.25]], [[0.75]]], dtype=torch.float64),
                ),
                (
                    "broadcast",
                    (4, 18),
                    (1, 18),
                    torch.tensor([0.5], dtype=torch.float64),
                ),
                ("empty", (0, 18), (0, 18), torch.tensor(0.5, dtype=torch.float64)),
            ]
            for case_name, shape_a, shape_b, a_t in cases:
                with self.subTest(case=case_name):
                    xa = pm_mixed.projx(torch.randn(*shape_a, dtype=torch.float64))
                    yb = pm_mixed.projx(torch.randn(*shape_b, dtype=torch.float64))
                    if case_name == "2d":
                        # Force non-contiguous transposed + strided last dimension.
                        xa = xa.T.contiguous().T
                        yb = torch.stack([yb, yb], dim=-1)[..., 0]
                    da_t = torch.ones_like(a_t)
                    with (
                        _count_method_calls(Sphere, "expmap") as s_calls,
                        _count_method_calls(FlatTorus, "expmap") as t_calls,
                        _count_method_calls(Euclidean, "expmap") as e_calls,
                    ):
                        u_vec = pm_mixed.logmap(xa, yb)
                        out_exp = pm_mixed.expmap(xa, u_vec)
                    self.assertEqual(s_calls[0], 2)
                    self.assertEqual(t_calls[0], 1)
                    self.assertEqual(e_calls[0], 1)
                    ref_exp = _reference_factor_loop(pm_mixed, "expmap", xa, u_vec)
                    assert isinstance(ref_exp, torch.Tensor)
                    torch.testing.assert_close(out_exp, ref_exp, rtol=0.0, atol=1e-12)

                    xa_g = xa.detach().clone().requires_grad_(True)
                    yb_g = yb.detach().clone().requires_grad_(True)
                    dist_act = pm_mixed.dist(xa_g, yb_g)
                    dist_ref = _reference_factor_loop(pm_mixed, "dist", xa, yb)
                    assert isinstance(dist_ref, torch.Tensor)
                    torch.testing.assert_close(dist_act, dist_ref, rtol=0.0, atol=1e-12)

                    xt_act, dxt_act = pm_mixed.geodesic_and_velocity(
                        xa_g, yb_g, a_t, da_t
                    )
                    xt_ref, dxt_ref = _reference_factor_loop(
                        pm_mixed,
                        "geodesic_and_velocity",
                        xa,
                        yb,
                        alpha_t=a_t,
                        d_alpha_t=da_t,
                    )
                    torch.testing.assert_close(xt_act, xt_ref, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(dxt_act, dxt_ref, rtol=0.0, atol=1e-12)
                    if xa_g.numel() > 0:
                        g_act = torch.autograd.grad(
                            (xt_act + dxt_act).sum(), (xa_g, yb_g)
                        )
                        xa_r = xa.detach().clone().requires_grad_(True)
                        yb_r = yb.detach().clone().requires_grad_(True)
                        xt_r, dxt_r = _reference_factor_loop(
                            pm_mixed,
                            "geodesic_and_velocity",
                            xa_r,
                            yb_r,
                            alpha_t=a_t,
                            d_alpha_t=da_t,
                        )
                        g_ref = torch.autograd.grad((xt_r + dxt_r).sum(), (xa_r, yb_r))
                        torch.testing.assert_close(
                            g_act[0], g_ref[0], rtol=0.0, atol=1e-11
                        )
                        torch.testing.assert_close(
                            g_act[1], g_ref[1], rtol=0.0, atol=1e-11
                        )

    def test_subclasses_instance_overrides_and_live_mutation_preserve_dispatch(
        self,
    ) -> None:
        # 1. Custom Sphere subclass overriding expmap must NEVER be merged.
        calls = 0

        class _CountingSphere(Sphere):
            def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                nonlocal calls
                calls += 1
                return super().expmap(x, u)

        pm_sub = ProductManifold((_CountingSphere(), 3), (_CountingSphere(), 3))
        x = pm_sub.projx(torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]))
        u = pm_sub.proju(x, torch.tensor([[0.0, 0.2, 0.0, 0.1, 0.0, 0.0]]))
        pm_sub.expmap(x, u)
        self.assertEqual(calls, 2)

        # 2. Instance-level override on middle factor must split the run cleanly.
        s0, s1, s2 = Sphere(), Sphere(), Sphere()
        middle_calls = 0
        orig_expmap = s1.expmap

        def _middle_expmap(xi: torch.Tensor, ui: torch.Tensor) -> torch.Tensor:
            nonlocal middle_calls
            middle_calls += 1
            return orig_expmap(xi, ui)

        setattr(s1, "expmap", _middle_expmap)
        pm_inst = ProductManifold((s0, 3), (s1, 3), (s2, 3))
        x3 = pm_inst.projx(
            torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        )
        u3 = pm_inst.proju(x3, torch.zeros_like(x3))
        pm_inst.expmap(x3, u3)
        self.assertEqual(middle_calls, 1)

        # 2b. Instance-level Sphere.EPS override must never be merged in either order.
        s_plain, s_eps = Sphere(), Sphere()
        s_eps.EPS = {
            torch.float16: 0.5,
            torch.bfloat16: 0.5,
            torch.float32: 0.5,
            torch.float64: 0.5,
        }
        x_eps = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        u_eps = torch.tensor([[0.0, 0.2, 0.0, 0.0, 0.2, 0.0]], dtype=torch.float64)
        for pair in (((s_plain, 3), (s_eps, 3)), ((s_eps, 3), (s_plain, 3))):
            pm_eps = ProductManifold(*pair)
            out_eps = pm_eps.expmap(x_eps, u_eps)
            ref_eps = _reference_factor_loop(pm_eps, "expmap", x_eps, u_eps)
            assert isinstance(ref_eps, torch.Tensor)
            torch.testing.assert_close(out_eps, ref_eps, rtol=0.0, atol=1e-12)

        # 2c. Single-run outputs must return fresh non-aliasing tensors (never mutate
        #     caller inputs or fail on broadcast zero-stride views).
        for pm_alias in (
            ProductManifold((Euclidean(), 2), (Euclidean(), 3)),
            ProductManifold((FlatTorus(), 2), (FlatTorus(), 3)),
        ):
            x_orig = torch.ones(3, 5, dtype=torch.float64)
            x_snap = x_orig.clone()
            out_px = pm_alias.projx(x_orig)
            out_px.add_(10.0)
            torch.testing.assert_close(x_orig, x_snap, rtol=0.0, atol=0.0)

            u_bcast = torch.full((1, 5), 2.0, dtype=torch.float64)
            u_snap = u_bcast.clone()
            out_pu = pm_alias.proju(x_orig, u_bcast)
            out_pu.add_(5.0)
            torch.testing.assert_close(u_bcast, u_snap, rtol=0.0, atol=0.0)

        # 3. Live mutation to self.manifolds must update batching immediately.
        pm_mut = ProductManifold((Sphere(), 3), (Sphere(), 3), (Sphere(), 3))
        with _count_method_calls(Sphere, "projx") as s_before:
            pm_mut.projx(x3)
        self.assertEqual(s_before[0], 1)

        pm_mut.manifolds[1] = FlatTorus()
        with (
            _count_method_calls(Sphere, "projx") as s_after,
            _count_method_calls(FlatTorus, "projx") as t_after,
        ):
            out_mut = pm_mut.projx(x3)
        self.assertEqual(s_after[0], 2)
        self.assertEqual(t_after[0], 1)
        ref_mut = _reference_factor_loop(pm_mut, "projx", x3)
        assert isinstance(ref_mut, torch.Tensor)
        torch.testing.assert_close(out_mut, ref_mut, rtol=0.0, atol=1e-12)

    def test_vmap_torch_compile_fullgraph_and_cuda_zero_syncs(self) -> None:
        pm = ProductManifold(*[(Sphere(), 3)] * 4, (FlatTorus(), 2), (FlatTorus(), 2))
        path = GeodesicProbPath(scheduler=CondOTScheduler(), manifold=pm)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(103)
            x0 = pm.projx(torch.randn(5, 16, dtype=torch.float32))
            x1 = pm.projx(torch.randn(5, 16, dtype=torch.float32))
            t = torch.linspace(0.1, 0.9, 5, dtype=torch.float32)

        # 1. torch.vmap parity across expmap, logmap, dist, and geodesic_and_velocity.
        with _count_method_calls(Sphere, "logmap") as vmap_calls:
            u_vmap = torch.vmap(pm.logmap)(x0, x1)
        self.assertEqual(vmap_calls[0], 1)
        torch.testing.assert_close(u_vmap, pm.logmap(x0, x1), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            torch.vmap(pm.dist)(x0, x1), pm.dist(x0, x1), rtol=1e-5, atol=1e-6
        )
        xt_v, dxt_v = torch.vmap(pm.geodesic_and_velocity)(
            x0, x1, t.unsqueeze(-1), torch.ones_like(t).unsqueeze(-1)
        )
        sample_ref = path.sample(x0, x1, t)
        torch.testing.assert_close(xt_v, sample_ref.x_t, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(dxt_v, sample_ref.dx_t, rtol=1e-5, atol=1e-6)

        # 2. torch.compile(fullgraph=True) with aot_eager on static and dynamic shapes.
        def _compiled_ops(
            a: torch.Tensor, b: torch.Tensor, ti: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            s = path.sample(a, b, ti)
            return s.x_t, s.dx_t, pm.dist(a, b)

        try:
            compiled = torch.compile(
                _compiled_ops, backend="aot_eager", fullgraph=True, dynamic=True
            )
            xt_c, dxt_c, d_c = compiled(x0, x1, t)
            torch.testing.assert_close(xt_c, sample_ref.x_t, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(dxt_c, sample_ref.dx_t, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(d_c, pm.dist(x0, x1), rtol=1e-5, atol=1e-6)

            _torch_ver = tuple(int(p) for p in torch.__version__.split(".")[:2])
            if _torch_ver >= (2, 5):
                # Post-warmup factor swap and EPS mutation on the same compiled
                # callable must stay in sync with eager dispatch (PyTorch 2.5+
                # guards ModuleList/attribute mutations and Sphere.expmap EPS).
                pm_swap = ProductManifold((Sphere(), 3), (Sphere(), 3))
                x_swap = torch.tensor([[1.0, 2.0, 0.0, -0.5, 7.0, 1.0]])
                comp_proj = torch.compile(
                    pm_swap.projx, backend="aot_eager", fullgraph=True, dynamic=True
                )
                torch.testing.assert_close(
                    comp_proj(x_swap), pm_swap.projx(x_swap), rtol=1e-5, atol=1e-6
                )
                pm_swap.manifolds[1] = FlatTorus()
                torch.testing.assert_close(
                    comp_proj(x_swap), pm_swap.projx(x_swap), rtol=1e-5, atol=1e-6
                )

                pm_mut_c = ProductManifold((Sphere(), 3), (Sphere(), 3))
                xc_m = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
                uc_m = torch.tensor([[0.0, 0.2, 0.0, 0.0, 0.2, 0.0]])
                comp_exp = torch.compile(
                    pm_mut_c.expmap, backend="aot_eager", fullgraph=True, dynamic=True
                )
                _ = comp_exp(xc_m, uc_m)
                setattr(pm_mut_c.manifolds[1], "EPS", {torch.float32: 0.5})
                torch.testing.assert_close(
                    comp_exp(xc_m, uc_m),
                    pm_mut_c.expmap(xc_m, uc_m),
                    rtol=1e-5,
                    atol=1e-6,
                )
        finally:
            torch._dynamo.reset()

        # 3. CUDA zero-sync check under set_sync_debug_mode("error") and parity.
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            dev_idx = torch.cuda.current_device()
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(104)
                x0_g = pm.projx(torch.randn(16, 16, device=dev, dtype=torch.float32))
                x1_g = pm.projx(torch.randn(16, 16, device=dev, dtype=torch.float32))
                t_g = torch.linspace(0.1, 0.9, 16, device=dev, dtype=torch.float32)
            _ = path.sample(x0_g, x1_g, t_g)
            _ = pm.dist(x0_g, x1_g)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                s_g = path.sample(x0_g, x1_g, t_g)
                u_g = pm.logmap(x0_g, x1_g)
                y_g = pm.expmap(x0_g, u_g)
                d_g = pm.dist(x0_g, x1_g)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            torch.testing.assert_close(y_g, x1_g, rtol=1e-4, atol=1e-5)
            self.assertEqual(s_g.x_t.shape, (16, 16))
            self.assertEqual(d_g.shape, (16,))

    def test_so3_and_poincare_homogeneous_batching_overrides_and_live_curvature(
        self,
    ) -> None:
        # 1. Pure 8x SO3 collapses every op to 1 batched SO3 call matching per-factor oracle.
        pm_so3 = ProductManifold(*[(SO3(), 9) for _ in range(8)])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(201)
            x_raw = torch.randn(4, 72, dtype=torch.float64)
            y_raw = torch.randn(4, 72, dtype=torch.float64)
            u_raw = torch.randn(4, 72, dtype=torch.float64)
        x_s = pm_so3.projx(x_raw)
        y_s = pm_so3.projx(y_raw)
        u_s = pm_so3.proju(x_s, u_raw)
        a_t = torch.linspace(0.1, 0.9, 4, dtype=torch.float64).unsqueeze(-1)
        da_t = torch.ones_like(a_t)

        for method_name, call_args, ref_args, ref_kwargs in (
            ("projx", (x_raw,), (x_raw,), {}),
            ("proju", (x_s, u_raw), (x_s, u_raw), {}),
            ("expmap", (x_s, u_s), (x_s, u_s), {}),
            ("logmap", (x_s, y_s), (x_s, y_s), {}),
            ("dist", (x_s, y_s), (x_s, y_s), {}),
            (
                "geodesic_and_velocity",
                (x_s, y_s, a_t, da_t),
                (x_s, y_s),
                {"alpha_t": a_t, "d_alpha_t": da_t},
            ),
        ):
            target_attr = "_dist_components" if method_name == "dist" else method_name
            with self.subTest(manifold="SO3", method=method_name):
                with _count_method_calls(SO3, target_attr) as calls:
                    actual = getattr(pm_so3, method_name)(*call_args)
                self.assertEqual(calls[0], 1)
                expected = _reference_factor_loop(
                    pm_so3, method_name, *ref_args, **ref_kwargs
                )
                if isinstance(actual, tuple):
                    assert isinstance(expected, tuple)
                    torch.testing.assert_close(
                        actual[0], expected[0], rtol=0.0, atol=1e-12
                    )
                    torch.testing.assert_close(
                        actual[1], expected[1], rtol=0.0, atol=1e-12
                    )
                else:
                    assert isinstance(expected, torch.Tensor)
                    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)

        # 1b. SO3 runs cap chunk width at 8 (10 factors -> 2 calls), and instance dist override splits run.
        pm_so3_10 = ProductManifold(*[(SO3(), 9) for _ in range(10)])
        with _count_method_calls(SO3, "logmap") as calls_10:
            x10 = pm_so3_10.projx(torch.eye(3).reshape(1, 9).repeat(2, 10))
            pm_so3_10.logmap(x10, x10)
        self.assertEqual(calls_10[0], 2)

        so3_a, so3_b, so3_c = SO3(), SO3(), SO3()
        custom_dist_calls = 0

        def _custom_so3_dist(
            x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
        ) -> torch.Tensor:
            nonlocal custom_dist_calls
            custom_dist_calls += 1
            return SO3.dist(so3_b, x, y, keepdim=keepdim) * 2.0

        setattr(so3_b, "dist", _custom_so3_dist)
        pm_so3_ov = ProductManifold((so3_a, 9), (so3_b, 9), (so3_c, 9))
        d_ov = pm_so3_ov.dist(x_s[:, :27], y_s[:, :27])
        self.assertEqual(custom_dist_calls, 1)
        d_ov_ref = _reference_factor_loop(pm_so3_ov, "dist", x_s[:, :27], y_s[:, :27])
        assert isinstance(d_ov_ref, torch.Tensor)
        torch.testing.assert_close(d_ov, d_ov_ref, rtol=0.0, atol=1e-12)

        # 2. Equal-(dim, c) PoincareBall runs collapse to 1 call; different c or dim split runs;
        #    live curvature mutation m.c = ... immediately splits the run on next call.
        pb1, pb2, pb3 = PoincareBall(c=2.0), PoincareBall(c=2.0), PoincareBall(c=2.0)
        pm_pb = ProductManifold(
            (pb1, 4),
            (pb2, 4),
            (pb3, 4),
            (PoincareBall(c=0.5), 4),
            (PoincareBall(c=0.5), 4),
            (PoincareBall(c=0.5), 3),
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(202)
            xp = pm_pb.projx(torch.randn(5, 23, dtype=torch.float64) * 0.2)
            yp = pm_pb.projx(torch.randn(5, 23, dtype=torch.float64) * 0.2)
            up = pm_pb.proju(xp, torch.randn(5, 23, dtype=torch.float64) * 0.1)
        ap = torch.linspace(0.1, 0.9, 5, dtype=torch.float64).unsqueeze(-1)
        dap = torch.ones_like(ap)

        # Expect 3 runs: [3x (4, c=2.0)], [2x (4, c=0.5)], [1x (3, c=0.5)].
        for method_name, call_args, ref_args, ref_kwargs in (
            ("projx", (xp,), (xp,), {}),
            ("proju", (xp, up), (xp, up), {}),
            ("expmap", (xp, up), (xp, up), {}),
            ("logmap", (xp, yp), (xp, yp), {}),
            ("dist", (xp, yp), (xp, yp), {}),
            (
                "geodesic_and_velocity",
                (xp, yp, ap, dap),
                (xp, yp),
                {"alpha_t": ap, "d_alpha_t": dap},
            ),
        ):
            target_attr = "_dist_components" if method_name == "dist" else method_name
            with self.subTest(manifold="PoincareBall", method=method_name):
                with _count_method_calls(PoincareBall, target_attr) as calls:
                    actual = getattr(pm_pb, method_name)(*call_args)
                self.assertEqual(calls[0], 3)
                expected = _reference_factor_loop(
                    pm_pb, method_name, *ref_args, **ref_kwargs
                )
                if isinstance(actual, tuple):
                    assert isinstance(expected, tuple)
                    torch.testing.assert_close(
                        actual[0], expected[0], rtol=0.0, atol=1e-12
                    )
                    torch.testing.assert_close(
                        actual[1], expected[1], rtol=0.0, atol=1e-12
                    )
                else:
                    assert isinstance(expected, torch.Tensor)
                    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)

        # Live curvature mutation on pb2 must split the first run immediately (3 -> 5 runs).
        pb2.c = 4.0
        with _count_method_calls(PoincareBall, "_dist_components") as calls_mut:
            d_mut = pm_pb.dist(xp, yp)
        self.assertEqual(calls_mut[0], 5)
        d_mut_ref = _reference_factor_loop(pm_pb, "dist", xp, yp)
        assert isinstance(d_mut_ref, torch.Tensor)
        torch.testing.assert_close(d_mut, d_mut_ref, rtol=0.0, atol=1e-12)

        # Instance override on PoincareBall.dist must not be merged.
        pb2.c = 2.0
        pb_dist_calls = 0

        def _custom_pb_dist(
            x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
        ) -> torch.Tensor:
            nonlocal pb_dist_calls
            pb_dist_calls += 1
            return PoincareBall.dist(pb2, x, y, keepdim=keepdim) * 3.0

        setattr(pb2, "dist", _custom_pb_dist)
        d_pb_ov = pm_pb.dist(xp, yp)
        self.assertEqual(pb_dist_calls, 1)
        d_pb_ov_ref = _reference_factor_loop(pm_pb, "dist", xp, yp)
        assert isinstance(d_pb_ov_ref, torch.Tensor)
        torch.testing.assert_close(d_pb_ov, d_pb_ov_ref, rtol=0.0, atol=1e-12)

        # 3. 1-D, broadcast, empty (0, D), vmap, torch.compile(fullgraph=True), and CUDA zero-sync.
        pm_se3 = ProductManifold(
            (SO3(), 9), (SO3(), 9), (PoincareBall(c=1.5), 4), (PoincareBall(c=1.5), 4)
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(203)
            x1d = pm_se3.projx(torch.randn(26, dtype=torch.float64) * 0.2)
            y1d = pm_se3.projx(torch.randn(26, dtype=torch.float64) * 0.2)
            x2d = pm_se3.projx(torch.randn(4, 26, dtype=torch.float32) * 0.2)
            y2d = pm_se3.projx(torch.randn(4, 26, dtype=torch.float32) * 0.2)
        torch.testing.assert_close(
            pm_se3.dist(x1d, y1d),
            _reference_factor_loop(pm_se3, "dist", x1d, y1d),  # type: ignore[arg-type]
            rtol=0.0,
            atol=1e-12,
        )
        self.assertEqual(pm_se3.dist(x2d[:0], y2d[:0]).shape, (0,))
        torch.testing.assert_close(
            torch.vmap(pm_se3.dist)(x2d, y2d),
            pm_se3.dist(x2d, y2d),
            rtol=1e-5,
            atol=1e-6,
        )
        try:
            comp_se3 = torch.compile(
                pm_se3.dist, backend="aot_eager", fullgraph=True, dynamic=True
            )
            torch.testing.assert_close(
                comp_se3(x2d, y2d), pm_se3.dist(x2d, y2d), rtol=1e-5, atol=1e-6
            )
        finally:
            torch._dynamo.reset()

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            xg, yg = x2d.to(dev), y2d.to(dev)
            _ = pm_se3.logmap(xg, yg)
            _ = pm_se3.dist(xg, yg)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                ug = pm_se3.logmap(xg, yg)
                outg = pm_se3.expmap(xg, ug)
                dg = pm_se3.dist(xg, yg)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            torch.testing.assert_close(outg, yg, rtol=1e-4, atol=1e-5)
            self.assertEqual(dg.shape, (4,))


if __name__ == "__main__":
    unittest.main()
