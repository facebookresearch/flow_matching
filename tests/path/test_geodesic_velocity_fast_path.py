# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import subprocess
import sys
import unittest
from unittest.mock import patch

import flow_matching.utils.manifolds.manifold as manifold_mod
import torch
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    Manifold,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)
from torch import Tensor
from torch.func import jvp as func_jvp, vmap as func_vmap


class _PositiveRealsManifold(Manifold):
    """Custom manifold on R_{>0} that relies on Manifold.geodesic_and_velocity."""

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        return x * torch.exp(u / x)

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        return x * torch.log(y / x)

    def projx(self, x: Tensor) -> Tensor:
        return x.clamp_min(1e-6)

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u


class _ConstantExpmapManifold(Manifold):
    """Degenerate custom manifold whose expmap ignores u (zero jvp tangent)."""

    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        return x

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        return y - x

    def projx(self, x: Tensor) -> Tensor:
        return x

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u


def _dynamo_supported() -> bool:
    if not hasattr(torch, "compile") or not hasattr(torch, "_dynamo"):
        return False
    is_supported = getattr(torch._dynamo, "is_dynamo_supported", None)
    return bool(is_supported()) if callable(is_supported) else True


class TestGeodesicVelocityFastPath(unittest.TestCase):
    def test_builtin_manifolds_match_finite_difference_and_autograd_oracles(
        self,
    ) -> None:
        sched = PolynomialConvexScheduler(n=2.0)
        manifolds = [
            ("euclidean", Euclidean(), (4, 5)),
            ("flat_torus", FlatTorus(), (4, 5)),
            ("sphere_2d", Sphere(), (4, 4)),
            ("sphere_3d", Sphere(), (3, 4, 3)),
            (
                "product",
                ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 3)),
                (4, 8),
            ),
            (
                "nested_product",
                ProductManifold(
                    (ProductManifold((Sphere(), 3), (FlatTorus(), 2)), 5),
                    (Euclidean(), 2),
                ),
                (3, 2, 7),
            ),
        ]
        eps = 1e-6
        for name, manifold, shape in manifolds:
            with self.subTest(manifold=name), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(601)
                x_0 = manifold.projx(torch.randn(shape, dtype=torch.float64))
                x_1 = manifold.projx(torch.randn(shape, dtype=torch.float64))
                t = torch.linspace(0.15, 0.85, shape[0], dtype=torch.float64)

                path = GeodesicProbPath(scheduler=sched, manifold=manifold)
                x0_req = x_0.clone().requires_grad_(True)
                x1_req = x_1.clone().requires_grad_(True)
                t_req = t.clone().requires_grad_(True)
                sample = path.sample(x_0=x0_req, x_1=x1_req, t=t_req)

                self.assertEqual(sample.x_t.shape, shape)
                self.assertEqual(sample.dx_t.shape, shape)
                self.assertEqual(sample.t.shape, (shape[0], 1))

                # Independent central finite difference on exp_{x_0}(alpha(t) * log_{x_0}(x_1)).
                u = manifold.logmap(x_0, x_1)
                a_plus = sched(t + eps).alpha_t.reshape(
                    shape[0], *([1] * (len(shape) - 1))
                )
                a_minus = sched(t - eps).alpha_t.reshape(
                    shape[0], *([1] * (len(shape) - 1))
                )
                x_plus = manifold.expmap(x_0, a_plus * u)
                x_minus = manifold.expmap(x_0, a_minus * u)

                # Independent central finite difference in ambient coordinates
                # (wrapping FlatTorus components across the 2*pi seam).
                def _ambient_diff(m: Manifold, a: Tensor, b: Tensor) -> Tensor:
                    if isinstance(m, FlatTorus):
                        return m.logmap(a, b)
                    if isinstance(m, ProductManifold):
                        a_parts, b_parts = m._split_pair(a, b)
                        return torch.cat(
                            [
                                _ambient_diff(mi, ai, bi)
                                for mi, ai, bi in zip(
                                    m._iter_manifolds(), a_parts, b_parts
                                )
                            ],
                            dim=-1,
                        )
                    return b - a

                fd_vel = _ambient_diff(manifold, x_minus, x_plus) / (2.0 * eps)
                torch.testing.assert_close(sample.dx_t, fd_vel, rtol=1e-9, atol=1e-9)

                # Reverse-mode gradients wrt x_0, x_1, t must be finite and match
                # the direct base Manifold batched-jvp implementation.
                grads = torch.autograd.grad(
                    (sample.x_t.square() + sample.dx_t.square()).sum(),
                    (x0_req, x1_req, t_req),
                )
                for g in grads:
                    self.assertTrue(torch.isfinite(g).all())

                x0_ref = x_0.clone().requires_grad_(True)
                x1_ref = x_1.clone().requires_grad_(True)
                t_ref = t.clone().requires_grad_(True)
                out_ref = sched(t_ref)
                al_ref = out_ref.alpha_t.reshape(shape[0], *([1] * (len(shape) - 1)))
                dal_ref = out_ref.d_alpha_t.reshape(shape[0], *([1] * (len(shape) - 1)))
                x_ref, dx_ref = Manifold.geodesic_and_velocity(
                    manifold, x0_ref, x1_ref, al_ref, dal_ref
                )
                torch.testing.assert_close(sample.x_t, x_ref, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(sample.dx_t, dx_ref, rtol=1e-12, atol=1e-12)
                ref_grads = torch.autograd.grad(
                    (x_ref.square() + dx_ref.square()).sum(),
                    (x0_ref, x1_ref, t_ref),
                )
                for g, rg in zip(grads, ref_grads):
                    torch.testing.assert_close(g, rg, rtol=1e-10, atol=1e-10)

    def test_sphere_coincident_small_tangent_and_endpoint_tangency_and_dtypes(
        self,
    ) -> None:
        sphere = Sphere()
        path = GeodesicProbPath(
            scheduler=PolynomialConvexScheduler(n=2.0), manifold=sphere
        )

        # Coincident points x_0 == x_1 must have exact zero velocity and finite
        # 1st- and 2nd-order reverse-mode gradients.
        x0 = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64, requires_grad=True
        )
        x1 = x0.detach().clone().requires_grad_(True)
        t = torch.tensor([0.0, 0.5], dtype=torch.float64, requires_grad=True)
        sample = path.sample(x_0=x0, x_1=x1, t=t)
        torch.testing.assert_close(sample.x_t, x0, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(
            sample.dx_t, torch.zeros_like(x0), rtol=0.0, atol=1e-12
        )
        g1 = torch.autograd.grad(
            (sample.x_t.square() + sample.dx_t.square()).sum(),
            (x0, x1, t),
            create_graph=True,
        )
        for g in g1:
            self.assertTrue(torch.isfinite(g).all())
        g2 = torch.autograd.grad(
            g1[0].square().sum() + g1[1].square().sum() + g1[2].square().sum(),
            (x0, x1, t),
        )
        for g in g2:
            self.assertTrue(torch.isfinite(g).all())

        # Endpoints t=0 and t=1 and all four floating dtypes (fp16, bf16, fp32, fp64).
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(602)
                xa = sphere.projx(torch.randn(4, 3, dtype=dtype))
                xb = sphere.projx(torch.randn(4, 3, dtype=dtype))
                ts = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=dtype)
                out = path.sample(x_0=xa, x_1=xb, t=ts)
                self.assertEqual(out.x_t.dtype, dtype)
                self.assertEqual(out.dx_t.dtype, dtype)
                self.assertTrue(torch.isfinite(out.x_t).all())
                self.assertTrue(torch.isfinite(out.dx_t).all())
                # Velocity must lie in the tangent space T_{x_t} S^{d-1}.
                dot = (out.x_t * out.dx_t).sum(dim=-1)
                tol = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-5
                torch.testing.assert_close(
                    dot, torch.zeros_like(dot), rtol=0.0, atol=tol
                )

    def test_custom_manifold_uses_batched_jvp_default_and_composability(
        self,
    ) -> None:
        sched = PolynomialConvexScheduler(n=2.0)
        manifold = _PositiveRealsManifold()
        path = GeodesicProbPath(scheduler=sched, manifold=manifold)

        x_0 = torch.tensor([[1.0, 2.0], [0.5, 4.0]], dtype=torch.float64)
        x_1 = torch.tensor([[3.0, 0.5], [2.0, 1.0]], dtype=torch.float64)
        t = torch.tensor([0.25, 0.75], dtype=torch.float64)

        x0_req = x_0.clone().requires_grad_(True)
        x1_req = x_1.clone().requires_grad_(True)
        t_req = t.clone().requires_grad_(True)
        sample = path.sample(x_0=x0_req, x_1=x1_req, t=t_req)

        # Analytic oracle: x_t = x_0 * (x_1 / x_0)^(t^2), dx_t = 2*t * ln(x_1/x_0) * x_t.
        alpha = (t**2).unsqueeze(-1)
        d_alpha = (2.0 * t).unsqueeze(-1)
        expected_x = x_0 * (x_1 / x_0) ** alpha
        expected_dx = d_alpha * torch.log(x_1 / x_0) * expected_x
        torch.testing.assert_close(sample.x_t, expected_x, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(sample.dx_t, expected_dx, rtol=1e-12, atol=1e-12)

        grads = torch.autograd.grad(
            (sample.x_t.square() + sample.dx_t.square()).sum(),
            (x0_req, x1_req, t_req),
        )
        for g in grads:
            self.assertTrue(torch.isfinite(g).all())

        # Degenerate custom manifold where expmap ignores u must return zeros.
        const_path = GeodesicProbPath(
            scheduler=CondOTScheduler(), manifold=_ConstantExpmapManifold()
        )
        const_sample = const_path.sample(x_0=x_0, x_1=x_1, t=t)
        torch.testing.assert_close(const_sample.x_t, x_0, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            const_sample.dx_t, torch.zeros_like(x_0), rtol=0.0, atol=0.0
        )

        # Must preserve exact velocities under torch.inference_mode() (both
        # normal tensors created outside and inference tensors created inside),
        # outer torch.func.vmap, and outer torch.func.jvp.
        with torch.inference_mode():
            inf_normal = path.sample(x_0=x_0, x_1=x_1, t=t)
            inf_sample = path.sample(x_0=x_0.clone(), x_1=x_1.clone(), t=t.clone())
        for inf_out in (inf_normal, inf_sample):
            torch.testing.assert_close(inf_out.x_t, expected_x, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                inf_out.dx_t, expected_dx, rtol=1e-12, atol=1e-12
            )

        # Expanded stride-0 t under CondOTScheduler and mismatched broadcastable
        # (alpha_t, d_alpha_t) shapes/dtypes must not fail inside jvp.
        t_expanded = torch.tensor(0.5, dtype=torch.float64).expand(x_0.shape[0])
        cond_ot_custom = GeodesicProbPath(
            scheduler=CondOTScheduler(), manifold=manifold
        )
        exp_sample = cond_ot_custom.sample(x_0=x_0, x_1=x_1, t=t_expanded)
        expected_mid = x_0 * (x_1 / x_0) ** 0.5
        torch.testing.assert_close(exp_sample.x_t, expected_mid, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            exp_sample.dx_t,
            torch.log(x_1 / x_0) * expected_mid,
            rtol=1e-12,
            atol=1e-12,
        )
        x_bcast, dx_bcast = manifold.geodesic_and_velocity(
            x_0=x_0,
            x_1=x_1,
            alpha_t=torch.tensor(0.5, dtype=torch.float32),
            d_alpha_t=torch.ones((x_0.shape[0], 1), dtype=torch.float64),
        )
        torch.testing.assert_close(x_bcast, expected_mid, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            dx_bcast, torch.log(x_1 / x_0) * expected_mid, rtol=1e-12, atol=1e-12
        )

        def _sample_pair(a: Tensor, b: Tensor, ti: Tensor) -> tuple[Tensor, Tensor]:
            s = path.sample(x_0=a, x_1=b, t=ti)
            return s.x_t, s.dx_t

        vmap_x, vmap_dx = func_vmap(_sample_pair)(
            x_0.unsqueeze(0), x_1.unsqueeze(0), t.unsqueeze(0)
        )
        torch.testing.assert_close(vmap_x[0], expected_x, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(vmap_dx[0], expected_dx, rtol=1e-12, atol=1e-12)

        jvp_out = func_jvp(
            lambda ti: path.sample(x_0=x_0, x_1=x_1, t=ti).dx_t,
            (t,),
            (torch.ones_like(t),),
        )
        outer_d2x = jvp_out[1]
        # d/dt (2*t * ln(x_1/x_0) * x_t) = (2 + 4*t^2 * ln(x_1/x_0)) * ln(x_1/x_0) * x_t.
        log_ratio = torch.log(x_1 / x_0)
        expected_d2x = (
            (2.0 + 4.0 * (t**2).unsqueeze(-1) * log_ratio) * log_ratio * expected_x
        )
        torch.testing.assert_close(outer_d2x, expected_d2x, rtol=1e-11, atol=1e-11)

    def test_builtin_manifolds_bypass_jvp_and_emit_no_future_warnings(self) -> None:
        sched = CondOTScheduler()
        with patch.object(
            manifold_mod, "jvp", side_effect=AssertionError("jvp should not be called")
        ):
            for manifold, shape in (
                (Euclidean(), (4, 3)),
                (FlatTorus(), (4, 3)),
                (Sphere(), (4, 3)),
                (ProductManifold((Sphere(), 3), (FlatTorus(), 2)), (4, 5)),
            ):
                with self.subTest(
                    manifold=type(manifold).__name__
                ), torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(603)
                    x_0 = manifold.projx(torch.randn(shape))
                    x_1 = manifold.projx(torch.randn(shape))
                    t = torch.linspace(0.1, 0.9, shape[0])
                    path = GeodesicProbPath(scheduler=sched, manifold=manifold)
                    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
                    self.assertEqual(sample.dx_t.shape, shape)

        # Fresh subprocess check ensures one-time import FutureWarnings are never masked
        # and importing manifolds does not eagerly import torch._dynamo.
        code = (
            "import sys, torch; "
            "from flow_matching.path import GeodesicProbPath; "
            "from flow_matching.path.scheduler import CondOTScheduler; "
            "from flow_matching.utils.manifolds import Euclidean, FlatTorus, ProductManifold, Sphere; "
            "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo eagerly imported'; "
            "m = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 2)); "
            "p = GeodesicProbPath(CondOTScheduler(), m); "
            "x0 = m.projx(torch.ones(2, 7)); x1 = m.projx(torch.full((2, 7), 2.0)); "
            "p.sample(x0, x1, torch.tensor([0.2, 0.8]))"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "error::FutureWarning", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    @unittest.skipUnless(_dynamo_supported(), "torch.compile not supported")
    def test_torch_compile_fullgraph_builtin_manifolds_cpu_and_cuda(self) -> None:
        sched = PolynomialConvexScheduler(n=2.0)
        manifold = ProductManifold((Sphere(), 3), (FlatTorus(), 2), (Euclidean(), 3))
        path = GeodesicProbPath(scheduler=sched, manifold=manifold)

        def step(x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
            s = path.sample(x_0=x0, x_1=x1, t=t)
            return s.x_t + s.dx_t

        try:
            torch._dynamo.reset()
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(604)
                x0 = manifold.projx(torch.randn(4, 8))
                x1 = manifold.projx(torch.randn(4, 8))
                t = torch.linspace(0.1, 0.9, 4)
            eager_cpu = step(x0, x1, t)
            compiled_cpu = torch.compile(step, fullgraph=True, backend="aot_eager")
            torch.testing.assert_close(
                compiled_cpu(x0, x1, t), eager_cpu, rtol=1e-5, atol=1e-5
            )

            if torch.cuda.is_available():
                torch._dynamo.reset()
                x0_g, x1_g, t_g = x0.cuda(), x1.cuda(), t.cuda()
                eager_gpu = step(x0_g, x1_g, t_g)
                compiled_gpu = torch.compile(step, fullgraph=True, backend="inductor")
                torch.testing.assert_close(
                    compiled_gpu(x0_g, x1_g, t_g), eager_gpu, rtol=1e-5, atol=1e-5
                )
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(_dynamo_supported(), "torch.compile not supported")
    def test_torch_compile_fullgraph_custom_manifold_cpu_and_cuda(self) -> None:
        # Custom Manifold fallback uses torch.func.vmap + jvp; PyTorch < 2.4
        # does not support full-graph Dynamo capture of nested func transforms.
        major_minor = tuple(int(p) for p in torch.__version__.split(".")[:2])
        if major_minor < (2, 4):
            self.skipTest(
                "torch.func.vmap capture in torch.compile requires PyTorch >= 2.4"
            )
        sched = PolynomialConvexScheduler(n=2.0)
        custom_path = GeodesicProbPath(
            scheduler=sched, manifold=_PositiveRealsManifold()
        )

        def custom_step(a: Tensor, b: Tensor, ti: Tensor) -> Tensor:
            s = custom_path.sample(x_0=a, x_1=b, t=ti)
            return s.x_t + s.dx_t

        try:
            torch._dynamo.reset()
            cx0 = torch.tensor([[1.0, 2.0], [0.5, 4.0]])
            cx1 = torch.tensor([[3.0, 0.5], [2.0, 1.0]])
            ct = torch.tensor([0.25, 0.75])
            eager_custom = custom_step(cx0, cx1, ct)
            compiled_custom = torch.compile(
                custom_step, fullgraph=True, backend="aot_eager"
            )
            torch.testing.assert_close(
                compiled_custom(cx0, cx1, ct), eager_custom, rtol=1e-5, atol=1e-5
            )
            if torch.cuda.is_available():
                torch._dynamo.reset()
                cxg, cyg, ctg = cx0.cuda(), cx1.cuda(), ct.cuda()
                compiled_custom_g = torch.compile(
                    custom_step, fullgraph=True, backend="inductor"
                )
                torch.testing.assert_close(
                    compiled_custom_g(cxg, cyg, ctg),
                    custom_step(cxg, cyg, ctg),
                    rtol=1e-5,
                    atol=1e-5,
                )
        finally:
            torch._dynamo.reset()

    def test_mixed_endpoint_ranks_sample_t_grad_and_builtin_subclasses(self) -> None:
        sched = CondOTScheduler()

        # 1. Mixed endpoint ranks with B == N and B != N must broadcast per
        # example after batch axis 0 without mixing batch entries.
        euc_path = GeodesicProbPath(scheduler=sched, manifold=Euclidean())
        x0 = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        t = torch.tensor([0.25, 0.75], dtype=torch.float64)

        x1_eq = torch.arange(10.0, 14.0, dtype=torch.float64).reshape(2, 2, 1)
        s_eq = euc_path.sample(x_0=x0, x_1=x1_eq, t=t)
        expected_eq = torch.tensor(
            [[[2.5], [2.75]], [[9.25], [10.0]]], dtype=torch.float64
        )
        torch.testing.assert_close(s_eq.x_t, expected_eq, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(
            s_eq.dx_t,
            torch.tensor([[[10.0], [11.0]], [[11.0], [12.0]]], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )

        x1_neq = torch.arange(10.0, 16.0, dtype=torch.float64).reshape(2, 3, 1)
        s_neq = euc_path.sample(x_0=x0, x_1=x1_neq, t=t)
        expected_neq = torch.tensor(
            [[[2.5], [2.75], [3.0]], [[10.0], [10.75], [11.5]]], dtype=torch.float64
        )
        torch.testing.assert_close(s_neq.x_t, expected_neq, rtol=0.0, atol=1e-12)

        # Reversed rank order (x_0 higher rank than x_1) must also broadcast per example.
        s_rev = euc_path.sample(x_0=x1_neq, x_1=x0, t=t)
        expected_rev = torch.tensor(
            [[[7.5], [8.25], [9.0]], [[4.0], [4.25], [4.5]]], dtype=torch.float64
        )
        torch.testing.assert_close(s_rev.x_t, expected_rev, rtol=0.0, atol=1e-12)

        # When singleton event axes were added to x_1 (same numel as x_1), preserve x_1 shape.
        x1_1d = torch.tensor([10.0, 11.0], dtype=torch.float64)
        s_1d = euc_path.sample(x_0=x0, x_1=x1_1d, t=t)
        self.assertEqual(s_1d.x_t.shape, x1_1d.shape)
        self.assertEqual(s_1d.dx_t.shape, x1_1d.shape)
        torch.testing.assert_close(
            s_1d.x_t,
            torch.tensor([2.5, 8.5], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )
        # The same rule for multi-dimensional x_1: x_0 = (B, 1, D) only adds a
        # singleton axis to x_1 = (B, D), so x_t keeps x_1's shape (B, D).
        x0_col = torch.tensor([[[0.0, 1.0]], [[1.0, 2.0]]], dtype=torch.float64)
        x1_2d = torch.tensor([[10.0, 11.0], [12.0, 13.0]], dtype=torch.float64)
        s_2d = euc_path.sample(x_0=x0_col, x_1=x1_2d, t=t)
        self.assertEqual(s_2d.x_t.shape, x1_2d.shape)
        self.assertEqual(s_2d.dx_t.shape, x1_2d.shape)

        # 2. sample.t and original t must both receive exact gradients from sample.x_t.
        t_req = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
        x1_same = torch.tensor([[10.0], [11.0]], dtype=torch.float64)
        s_grad = euc_path.sample(x_0=x0, x_1=x1_same, t=t_req)
        (g_sample_t,) = torch.autograd.grad(
            s_grad.x_t.sum(), s_grad.t, retain_graph=True, allow_unused=True
        )
        (g_orig_t,) = torch.autograd.grad(s_grad.x_t.sum(), t_req, allow_unused=True)
        self.assertIsNotNone(g_sample_t)
        self.assertIsNotNone(g_orig_t)
        assert g_sample_t is not None and g_orig_t is not None
        torch.testing.assert_close(
            g_sample_t,
            torch.tensor([[10.0], [10.0]], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )
        torch.testing.assert_close(
            g_orig_t,
            torch.tensor([10.0, 10.0], dtype=torch.float64),
            rtol=0.0,
            atol=1e-12,
        )

        # 2b. Empty-batch broadcast shapes (0, 4, 3) vs (0, 1, 3) or (0, 3) must
        # preserve (0, 4, 3) rather than shrinking to x_1 via numel == 0.
        sphere_path = GeodesicProbPath(scheduler=sched, manifold=Sphere())
        for empty_x1 in (torch.empty(0, 1, 3), torch.empty(0, 3)):
            s_emp = sphere_path.sample(
                x_0=torch.empty(0, 4, 3), x_1=empty_x1, t=torch.empty(0)
            )
            self.assertEqual(s_emp.x_t.shape, (0, 4, 3))
            self.assertEqual(s_emp.dx_t.shape, (0, 4, 3))

        # 2c. Direct custom subclass with broadcast x_0 (1, 2) vs x_1 (2, 2) must
        # broadcast endpoints before vmap so unbatched u.norm() stays per-example.
        class _NormScaledEuclidean(Euclidean):
            def expmap(self, x: Tensor, u: Tensor) -> Tensor:
                return x + u / (1.0 + u.norm())

        nse = _NormScaledEuclidean()
        nse_x, nse_dx = nse.geodesic_and_velocity(
            torch.zeros(1, 2, dtype=torch.float64),
            torch.tensor([[3.0, 0.0], [0.0, 4.0]], dtype=torch.float64),
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            nse_x,
            torch.tensor([[0.6, 0.0], [0.0, 2.0 / 3.0]], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            nse_dx,
            torch.tensor([[0.48, 0.0], [0.0, 4.0 / 9.0]], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        # 3. Subclasses inheriting Euclidean / FlatTorus / Sphere that override
        # expmap/logmap must route to generic jvp rather than closed-form parent formulas.
        for base_cls in (Euclidean, FlatTorus, Sphere):

            class _LogPositiveSubclass(base_cls):  # type: ignore[valid-type, misc]
                def expmap(self, x: Tensor, u: Tensor) -> Tensor:
                    return x * torch.exp(u / x)

                def logmap(self, x: Tensor, y: Tensor) -> Tensor:
                    return x * torch.log(y / x)

            with self.subTest(base=base_cls.__name__):
                sub_path = GeodesicProbPath(
                    scheduler=sched, manifold=_LogPositiveSubclass()
                )
                xa = torch.tensor([[1.0]], dtype=torch.float64)
                xb = torch.tensor([[4.0]], dtype=torch.float64)
                ts = torch.tensor([0.5], dtype=torch.float64)
                out = sub_path.sample(x_0=xa, x_1=xb, t=ts)
                torch.testing.assert_close(
                    out.x_t,
                    torch.tensor([[2.0]], dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    out.dx_t,
                    torch.tensor([[2.0 * math.log(4.0)]], dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )

        # ProductManifold subclasses overriding expmap/logmap must also route to jvp.
        class _LogProductSubclass(ProductManifold):
            def expmap(self, x: Tensor, u: Tensor) -> Tensor:
                return x * torch.exp(u / x)

            def logmap(self, x: Tensor, y: Tensor) -> Tensor:
                return x * torch.log(y / x)

        prod_sub_path = GeodesicProbPath(
            scheduler=sched,
            manifold=_LogProductSubclass((Euclidean(), 1), (Euclidean(), 1)),
        )
        prod_out = prod_sub_path.sample(
            x_0=torch.tensor([[1.0, 1.0]], dtype=torch.float64),
            x_1=torch.tensor([[4.0, 9.0]], dtype=torch.float64),
            t=torch.tensor([0.5], dtype=torch.float64),
        )
        torch.testing.assert_close(
            prod_out.x_t,
            torch.tensor([[2.0, 3.0]], dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            prod_out.dx_t,
            torch.tensor(
                [[2.0 * math.log(4.0), 3.0 * math.log(9.0)]], dtype=torch.float64
            ),
            rtol=1e-12,
            atol=1e-12,
        )

        # 4. Custom Sphere subclass using unbatched u.norm() (no dim=-1) must
        # run per example without mixing batch samples when sample 1's time changes.
        class _SinglePointSphere(Sphere):
            def expmap(self, x: Tensor, u: Tensor) -> Tensor:
                norm_u = u.norm()
                return x * torch.cos(norm_u) + u * torch.sinc(norm_u / torch.pi)

        sp_path = GeodesicProbPath(scheduler=sched, manifold=_SinglePointSphere())
        sx0 = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
        sx1 = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32)
        out_a = sp_path.sample(x_0=sx0, x_1=sx1, t=torch.tensor([0.25, 0.1]))
        out_b = sp_path.sample(x_0=sx0, x_1=sx1, t=torch.tensor([0.25, 0.9]))
        expected_pt0 = torch.tensor(
            [math.cos(0.25 * math.pi / 2.0), math.sin(0.25 * math.pi / 2.0)],
            dtype=torch.float32,
        )
        torch.testing.assert_close(out_a.x_t[0], expected_pt0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_a.x_t[0], out_b.x_t[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_a.dx_t[0], out_b.dx_t[0], rtol=0.0, atol=0.0)

        # 5. Both fixed AND trainable endpoints with trainable t under
        # CondOTScheduler must keep t in dx_t's autograd graph on Euclidean and FlatTorus.
        for flat_m in (Euclidean(), FlatTorus()):
            for ep_grad in (False, True):
                with self.subTest(
                    trainable_t_manifold=type(flat_m).__name__, ep_grad=ep_grad
                ):
                    t_only = torch.tensor(
                        [0.25, 0.75], dtype=torch.float64, requires_grad=True
                    )
                    ep0 = torch.tensor(
                        [[0.1], [0.2]], dtype=torch.float64, requires_grad=ep_grad
                    )
                    ep1 = torch.tensor(
                        [[0.8], [1.2]], dtype=torch.float64, requires_grad=ep_grad
                    )
                    s_flat = GeodesicProbPath(scheduler=sched, manifold=flat_m).sample(
                        x_0=ep0,
                        x_1=ep1,
                        t=t_only,
                    )
                    self.assertTrue(s_flat.dx_t.requires_grad)
                    (g_dx_t,) = torch.autograd.grad(
                        s_flat.dx_t.sum(), t_only, allow_unused=True
                    )
                    self.assertIsNotNone(g_dx_t)

        # 6. Direct custom Manifold.geodesic_and_velocity calls: empty batch B=0,
        # 1-D unbatched input, 0-D scalar alpha, (1, 1) alpha, and (L, 1) alpha on 3-D x_0.
        pos_m = _PositiveRealsManifold()
        ex_empty, edx_empty = pos_m.geodesic_and_velocity(
            torch.empty(0, 2, dtype=torch.float64),
            torch.empty(0, 2, dtype=torch.float64),
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        self.assertEqual(ex_empty.shape, (0, 2))
        self.assertEqual(edx_empty.shape, (0, 2))

        x1d_0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
        x1d_1 = torch.tensor([4.0, 8.0], dtype=torch.float64)
        x1d_t, dx1d_t = pos_m.geodesic_and_velocity(
            x1d_0,
            x1d_1,
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            x1d_t, torch.tensor([2.0, 4.0], dtype=torch.float64), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            dx1d_t,
            torch.tensor(
                [2.0 * math.log(4.0), 4.0 * math.log(4.0)], dtype=torch.float64
            ),
            rtol=1e-12,
            atol=1e-12,
        )

        # Right-aligned broadcast (L, 1) on 3-D (B, L, D) must broadcast over L, not B.
        x3_0 = torch.full((3, 2, 2), 1.0, dtype=torch.float64)
        x3_1 = torch.full((3, 2, 2), 4.0, dtype=torch.float64)
        a_l1 = torch.tensor([[0.25], [0.5]], dtype=torch.float64)
        da_l1 = torch.ones((2, 1), dtype=torch.float64)
        x3_t, dx3_t = pos_m.geodesic_and_velocity(x3_0, x3_1, a_l1, da_l1)
        expected_x3 = x3_0 * (x3_1 / x3_0) ** a_l1
        torch.testing.assert_close(x3_t, expected_x3, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            dx3_t, math.log(4.0) * expected_x3, rtol=1e-12, atol=1e-12
        )

        # 0-D scalar alpha and (1, 1) alpha on 2-D x_0.
        x2_0 = torch.tensor([[1.0, 2.0], [1.0, 2.0]], dtype=torch.float64)
        x2_1 = torch.tensor([[4.0, 8.0], [4.0, 8.0]], dtype=torch.float64)
        for a_in, da_in in (
            (
                torch.tensor(0.5, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            ),
            (
                torch.tensor([[0.5]], dtype=torch.float64),
                torch.tensor([[1.0]], dtype=torch.float64),
            ),
        ):
            xb_t, dxb_t = pos_m.geodesic_and_velocity(x2_0, x2_1, a_in, da_in)
            torch.testing.assert_close(
                xb_t,
                torch.tensor([[2.0, 4.0], [2.0, 4.0]], dtype=torch.float64),
                rtol=1e-12,
                atol=1e-12,
            )
            torch.testing.assert_close(
                dxb_t,
                torch.tensor(
                    [[2.0 * math.log(4.0), 4.0 * math.log(4.0)]] * 2,
                    dtype=torch.float64,
                ),
                rtol=1e-12,
                atol=1e-12,
            )

        # 7. High-dimensional float16 Sphere (D=4101) must match float32 closely
        # without squaring underflow/overflow sign flips.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(609)
            dim_hi = 4101
            sphere = Sphere()
            hx0_f32 = sphere.projx(torch.randn(2, dim_hi, dtype=torch.float32))
            hx1_f32 = sphere.projx(torch.randn(2, dim_hi, dtype=torch.float32))
            ht_f32 = torch.tensor([0.3, 0.7], dtype=torch.float32)
            s_ref = GeodesicProbPath(scheduler=sched, manifold=sphere).sample(
                hx0_f32, hx1_f32, ht_f32
            )
            s_f16 = GeodesicProbPath(scheduler=sched, manifold=sphere).sample(
                hx0_f32.half(), hx1_f32.half(), ht_f32.half()
            )
            torch.testing.assert_close(
                s_f16.dx_t.float(), s_ref.dx_t, rtol=5e-2, atol=2e-3
            )

        # 8. Direct geodesic_and_velocity calls must reject per-coordinate
        # coefficients AND coefficients that expand point axes (extra rank or
        # same-rank expansion) for both alpha_t and d_alpha_t across all manifolds.
        bad_coeffs = (
            ("per_coord", torch.tensor([[0.25, 0.75]], dtype=torch.float64)),
            ("same_rank_expand", torch.tensor([[0.25], [0.75]], dtype=torch.float64)),
            (
                "extra_axis_expand",
                torch.tensor([0.25, 0.75], dtype=torch.float64)[:, None, None],
            ),
        )
        good_alpha = torch.tensor([[0.5]], dtype=torch.float64)
        for m_cls_name, m_inst, pt0, pt1 in (
            (
                "Sphere",
                Sphere(),
                torch.tensor([[1.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0]], dtype=torch.float64),
            ),
            (
                "ProductManifold",
                ProductManifold((Euclidean(), 1), (Euclidean(), 1)),
                torch.tensor([[1.0, 2.0]], dtype=torch.float64),
                torch.tensor([[3.0, 4.0]], dtype=torch.float64),
            ),
            (
                "Euclidean",
                Euclidean(),
                torch.tensor([[1.0, 2.0]], dtype=torch.float64),
                torch.tensor([[3.0, 4.0]], dtype=torch.float64),
            ),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[1.0, 2.0]], dtype=torch.float64),
                torch.tensor([[3.0, 4.0]], dtype=torch.float64),
            ),
            (
                "CustomManifold",
                _PositiveRealsManifold(),
                torch.tensor([[1.0, 2.0]], dtype=torch.float64),
                torch.tensor([[3.0, 4.0]], dtype=torch.float64),
            ),
        ):
            for bad_name, bad_c in bad_coeffs:
                with self.subTest(bad_coeff_manifold=m_cls_name, case=bad_name):
                    with self.assertRaises(ValueError):
                        m_inst.geodesic_and_velocity(pt0, pt1, bad_c, good_alpha)
                    with self.assertRaises(ValueError):
                        m_inst.geodesic_and_velocity(pt0, pt1, good_alpha, bad_c)

    def test_r4_singular_d_alpha_coincident_endpoints_and_grad_isolation(
        self,
    ) -> None:
        """Verify Poly(n < 1) t = 0 coincident-endpoint velocity, complex operands, and singular-row grad isolation."""

        class _CustomEuclidean(Manifold):
            def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                return x + u

            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return y - x

            def projx(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                return u

        class _CustomDirectComplex(Manifold):
            def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                return x + u

            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return y - x

            def projx(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def proju(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                return u

            def geodesic_and_velocity(
                self,
                x_0: torch.Tensor,
                x_1: torch.Tensor,
                alpha_t: torch.Tensor,
                d_alpha_t: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                u = x_1 - x_0
                return x_0 + alpha_t * u, d_alpha_t * u

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            so3 = SO3()
            eye9 = SO3.from_matrix(
                torch.eye(3, device=dev, dtype=torch.float64)
            ).unsqueeze(0)
            u9 = torch.tensor(
                [[0.0, -0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]],
                device=dev,
                dtype=torch.float64,
            )
            rot9 = so3.expmap(eye9, u9)

            cases = [
                (
                    "Euclidean",
                    Euclidean(),
                    torch.tensor([[1.0, 2.0, 3.0]], device=dev, dtype=torch.float64),
                    torch.tensor([[4.0, 2.0, 3.0]], device=dev, dtype=torch.float64),
                ),
                (
                    "Sphere",
                    Sphere(),
                    torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=torch.float64),
                    torch.tensor([[0.0, 1.0, 0.0]], device=dev, dtype=torch.float64),
                ),
                (
                    "FlatTorus",
                    FlatTorus(),
                    torch.tensor([[0.5, 1.0]], device=dev, dtype=torch.float64),
                    torch.tensor([[1.5, 1.0]], device=dev, dtype=torch.float64),
                ),
                ("SO3", so3, eye9, rot9),
                (
                    "PoincareBall",
                    PoincareBall(),
                    torch.tensor([[0.1, 0.2]], device=dev, dtype=torch.float64),
                    torch.tensor([[0.3, 0.2]], device=dev, dtype=torch.float64),
                ),
                (
                    "Product",
                    ProductManifold((Sphere(), 3), (Euclidean(), 2)),
                    torch.tensor(
                        [[1.0, 0.0, 0.0, 0.5, 1.0]], device=dev, dtype=torch.float64
                    ),
                    torch.tensor(
                        [[0.0, 1.0, 0.0, 1.5, 1.0]], device=dev, dtype=torch.float64
                    ),
                ),
                (
                    "CustomJVP",
                    _CustomEuclidean(),
                    torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float64),
                    torch.tensor([[3.0, 2.0]], device=dev, dtype=torch.float64),
                ),
            ]
            sched = PolynomialConvexScheduler(0.5)
            t0 = torch.tensor([0.0], device=dev, dtype=torch.float64)
            for name, manifold, x0, x1_diff in cases:
                with self.subTest(device=dev, manifold=name):
                    gp = GeodesicProbPath(sched, manifold)
                    ps_same = gp.sample(x0, x0, t0)
                    self.assertTrue(
                        torch.equal(ps_same.dx_t, torch.zeros_like(ps_same.dx_t))
                    )
                    w0 = x0.clone().requires_grad_(True)
                    w1 = x1_diff.clone().requires_grad_(True)
                    t2 = torch.tensor(
                        [0.0, 0.5],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    ps2 = gp.sample(
                        w0.expand(2, *x0.shape[1:]),
                        w1.expand(2, *x1_diff.shape[1:]),
                        t2,
                    )
                    g0, g1, gt = torch.autograd.grad(
                        ps2.dx_t[1].sum() + ps2.x_t[1].sum(),
                        (w0, w1, t2),
                        create_graph=(name != "CustomJVP"),
                    )
                    self.assertTrue(torch.isfinite(g0).all())
                    self.assertTrue(torch.isfinite(g1).all())
                    self.assertTrue(torch.isfinite(gt).all())
                    self.assertEqual(gt[0].item(), 0.0)
                    w0_ref = x0.clone().requires_grad_(True)
                    w1_ref = x1_diff.clone().requires_grad_(True)
                    t_ref = torch.tensor(
                        [0.5], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    ps_ref = gp.sample(w0_ref, w1_ref, t_ref)
                    g0_r, g1_r, gt_r = torch.autograd.grad(
                        ps_ref.dx_t[0].sum() + ps_ref.x_t[0].sum(),
                        (w0_ref, w1_ref, t_ref),
                    )
                    torch.testing.assert_close(g0, g0_r, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(g1, g1_r, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(gt[1], gt_r[0], rtol=1e-12, atol=1e-12)
                    if name != "CustomJVP":
                        g2_0, g2_1, g2_t = torch.autograd.grad(
                            g0.sum() + g1.sum() + gt.sum(), (w0, w1, t2)
                        )
                        self.assertTrue(torch.isfinite(g2_0).all())
                        self.assertTrue(torch.isfinite(g2_1).all())
                        self.assertTrue(torch.isfinite(g2_t).all())
                        self.assertEqual(g2_t[0].item(), 0.0)

            gp_s = GeodesicProbPath(sched, Sphere())
            x_nan = torch.tensor(
                [[float("nan"), 0.0, 0.0]], device=dev, dtype=torch.float64
            )
            self.assertTrue(torch.isnan(gp_s.sample(x_nan, x_nan, t0).dx_t).all())
            x_h = torch.tensor([[1.0, 0.0, 0.0]], device=dev, dtype=torch.float16)
            ps_h = gp_s.sample(
                x_h, x_h, torch.tensor([0.0], device=dev, dtype=torch.float32)
            )
            self.assertEqual(ps_h.dx_t.dtype, ps_h.x_t.dtype)
            self.assertTrue(torch.equal(ps_h.dx_t, torch.zeros_like(ps_h.dx_t)))

            # Empty batches (0, 3) and (0, 1, 2, 2) preserve shape without reshape ambiguity
            for e_shape in ((0, 3), (0, 1, 2, 2)):
                z_emp = torch.empty(e_shape, device=dev, dtype=torch.float64)
                ps_emp = GeodesicProbPath(
                    PolynomialConvexScheduler(2.0), Euclidean()
                ).sample(z_emp, z_emp, torch.empty(0, device=dev, dtype=torch.float64))
                self.assertEqual(tuple(ps_emp.dx_t.shape), e_shape)

            # Transpose-invariant whole-example coincidence on 4-D (1, 1, 2, 2)
            x_tr0 = torch.zeros((1, 1, 2, 2), device=dev, dtype=torch.float64)
            y_tr1 = torch.tensor(
                [[[[0.0, 0.0], [1.0, 2.0]]]], device=dev, dtype=torch.float64
            )
            for m_tr in (Euclidean(), FlatTorus()):
                gp_tr = GeodesicProbPath(sched, m_tr)
                dx_n = gp_tr.sample(x_tr0, y_tr1, t0).dx_t
                dx_t = gp_tr.sample(
                    x_tr0.transpose(-1, -2), y_tr1.transpose(-1, -2), t0
                ).dx_t.transpose(-1, -2)
                self.assertTrue(torch.equal(torch.isnan(dx_n), torch.isnan(dx_t)))
                self.assertTrue(torch.equal(torch.isinf(dx_n), torch.isinf(dx_t)))

            # CPU time with CUDA SO3 / PoincareBall endpoints (manifolds move t to x.device)
            if dev == "cuda":
                t_cpu = torch.tensor([0.0, 0.5], device="cpu", dtype=torch.float64)
                ps_so3_m = GeodesicProbPath(sched, so3).sample(
                    eye9.expand(2, 9), eye9.expand(2, 9), t_cpu
                )
                self.assertEqual(ps_so3_m.dx_t.device.type, "cuda")
                self.assertTrue(
                    torch.equal(ps_so3_m.dx_t, torch.zeros_like(ps_so3_m.dx_t))
                )
                x_pb = torch.tensor(
                    [[0.1, 0.2], [0.1, 0.2]], device="cuda", dtype=torch.float64
                )
                ps_pb_m = GeodesicProbPath(
                    PolynomialConvexScheduler(2.0), PoincareBall()
                ).sample(x_pb, x_pb, torch.tensor([0.25, 0.5], dtype=torch.float64))
                self.assertEqual(ps_pb_m.dx_t.device.type, "cuda")

            gp_c = GeodesicProbPath(sched, _CustomDirectComplex())
            xc0 = torch.tensor(
                [[1.0 + 2.0j, 3.0 + 4.0j]], device=dev, dtype=torch.complex64
            )
            ps_c_same = gp_c.sample(
                xc0, xc0, torch.tensor([0.0], device=dev, dtype=torch.float32)
            )
            self.assertEqual(ps_c_same.dx_t.dtype, torch.complex64)
            self.assertTrue(
                torch.equal(ps_c_same.dx_t, torch.zeros_like(ps_c_same.dx_t))
            )

            class _MyCondOT(CondOTScheduler):
                pass

            ps_c_ot = GeodesicProbPath(_MyCondOT(), _CustomDirectComplex()).sample(
                xc0,
                xc0 + (1.0 - 1.0j),
                torch.tensor([0.5 + 0.0j], device=dev, dtype=torch.complex64),
            )
            torch.testing.assert_close(
                ps_c_ot.dx_t,
                torch.full_like(xc0, 1.0 - 1.0j),
                rtol=1e-6,
                atol=1e-6,
            )

            if _dynamo_supported():
                backends = ["aot_eager"] + (["inductor"] if dev == "cuda" else [])
                for backend in backends:
                    for m_name, manifold_c, x0_c, x1_c in (
                        (
                            "Euclidean",
                            Euclidean(),
                            torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float64),
                            torch.tensor([[3.0, 2.0]], device=dev, dtype=torch.float64),
                        ),
                        (
                            "Sphere",
                            Sphere(),
                            torch.tensor(
                                [[1.0, 0.0, 0.0]], device=dev, dtype=torch.float64
                            ),
                            torch.tensor(
                                [[0.0, 1.0, 0.0]], device=dev, dtype=torch.float64
                            ),
                        ),
                    ):
                        gp_cm = GeodesicProbPath(sched, manifold_c)
                        try:
                            c_geo = torch.compile(
                                lambda a, b, tm, p=gp_cm: p.sample(a, b, tm).dx_t,
                                backend=backend,
                                fullgraph=True,
                            )
                            w0_c = x0_c.clone().requires_grad_(True)
                            w1_c = x1_c.clone().requires_grad_(True)
                            t_c = torch.tensor(
                                [0.0, 0.5],
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            dx_c = c_geo(
                                w0_c.expand(2, *x0_c.shape[1:]),
                                w1_c.expand(2, *x1_c.shape[1:]),
                                t_c,
                            )
                            g0_c, g1_c, gt_c = torch.autograd.grad(
                                dx_c[1].sum(), (w0_c, w1_c, t_c)
                            )
                            w0_e = x0_c.clone().requires_grad_(True)
                            w1_e = x1_c.clone().requires_grad_(True)
                            t_e = torch.tensor(
                                [0.0, 0.5],
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            dx_e = gp_cm.sample(
                                w0_e.expand(2, *x0_c.shape[1:]),
                                w1_e.expand(2, *x1_c.shape[1:]),
                                t_e,
                            ).dx_t
                            g0_e, g1_e, gt_e = torch.autograd.grad(
                                dx_e[1].sum(), (w0_e, w1_e, t_e)
                            )
                            torch.testing.assert_close(
                                dx_c[1], dx_e[1], rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(
                                g0_c, g0_e, rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(
                                g1_c, g1_e, rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(
                                gt_c, gt_e, rtol=1e-12, atol=1e-12
                            )
                            dx_same_c = c_geo(x0_c, x0_c, t0)
                            self.assertTrue(
                                torch.equal(dx_same_c, torch.zeros_like(dx_same_c))
                            )
                        finally:
                            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
