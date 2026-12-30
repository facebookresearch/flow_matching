# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import List, Tuple

import torch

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
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode


class _OpNames(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.names: List[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


class TestGeodesicScalarTime(unittest.TestCase):
    """Regression tests for 0-D scalar time evaluation and validation in geodesic()."""

    def test_scalar_time_matches_1d_slice_with_gradients_across_manifolds(self) -> None:
        cases = (
            (
                "Euclidean",
                Euclidean(),
                torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64),
                torch.tensor([[-1.0, 3.0, 2.5]], dtype=torch.float64),
            ),
            (
                "Sphere",
                Sphere(),
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
            ),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.8, 0.2]], dtype=torch.float64),
            ),
            (
                "ProductManifold",
                ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
                torch.tensor([[1.0, 0.0, 0.0, 0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0, 0.8, 0.2]], dtype=torch.float64),
            ),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for name, manifold, x0, x1 in cases:
                with self.subTest(device=dev, manifold=name):
                    x0_d = x0.to(dev)
                    x1_d = x1.to(dev)
                    curve = geodesic(manifold, x0_d, x1_d)

                    t0 = torch.tensor(
                        0.35, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    t1 = torch.tensor(
                        [0.35], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    p0 = curve(t0)
                    p1 = curve(t1).squeeze(-2)

                    self.assertEqual(p0.shape, x0_d.shape)
                    torch.testing.assert_close(p0, p1, rtol=0.0, atol=1e-12)

                    (g0,) = torch.autograd.grad(p0.sum(), (t0,))
                    (g1,) = torch.autograd.grad(p1.sum(), (t1,))
                    self.assertTrue(torch.isfinite(g0).all())
                    torch.testing.assert_close(g0, g1.squeeze(0), rtol=0.0, atol=1e-12)

    def test_higher_dim_time_raises_value_error(self) -> None:
        curve = geodesic(
            Euclidean(),
            torch.zeros(2, 3, dtype=torch.float32),
            torch.ones(2, 3, dtype=torch.float32),
        )
        with self.assertRaises(ValueError):
            curve(torch.zeros(2, 2, dtype=torch.float32))

    def test_mixed_precision_scalar_matches_length_one_dtype_and_gradient(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x0 = torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float16)
                x1 = torch.tensor([[40000.0, 40000.0]], device=dev, dtype=torch.float16)
                curve = geodesic(Euclidean(), x0, x1)

                t0 = torch.tensor(
                    0.5, device=dev, dtype=torch.float32, requires_grad=True
                )
                t1 = torch.tensor(
                    [0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                p0 = curve(t0)
                p1 = curve(t1).squeeze(-2)

                self.assertEqual(p0.dtype, torch.float32)
                self.assertEqual(p0.dtype, p1.dtype)
                torch.testing.assert_close(p0, p1, rtol=0.0, atol=0.0)

                (g0,) = torch.autograd.grad(p0.sum(), (t0,))
                (g1,) = torch.autograd.grad(p1.sum(), (t1,))
                self.assertTrue(torch.isfinite(g0).all())
                torch.testing.assert_close(
                    g0,
                    torch.tensor(80000.0, device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-2,
                )
                torch.testing.assert_close(g0, g1.squeeze(0), rtol=0.0, atol=0.0)

    @staticmethod
    def _six_manifold_cases() -> Tuple[Tuple[str, Manifold, Tensor, Tensor], ...]:
        eye9 = torch.eye(3, dtype=torch.float64).reshape(1, 9)
        rot9 = torch.tensor(
            [[0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64
        )
        return (
            (
                "Euclidean",
                Euclidean(),
                torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64),
                torch.tensor([[-1.0, 3.0, 2.5]], dtype=torch.float64),
            ),
            (
                "Sphere",
                Sphere(),
                torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
            ),
            (
                "FlatTorus",
                FlatTorus(),
                torch.tensor([[0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.8, 0.2]], dtype=torch.float64),
            ),
            ("SO3", SO3(), eye9, rot9),
            (
                "PoincareBall",
                PoincareBall(),
                torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
                torch.tensor([[0.2, -0.1, 0.15]], dtype=torch.float64),
            ),
            (
                "ProductManifold",
                ProductManifold((Sphere(), 3), (FlatTorus(), 2)),
                torch.tensor([[1.0, 0.0, 0.0, 0.2, 6.1]], dtype=torch.float64),
                torch.tensor([[0.0, 1.0, 0.0, 0.8, 0.2]], dtype=torch.float64),
            ),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_scalar_cpu_time_on_cuda_matches_cuda_time_across_manifolds(self) -> None:
        # (endpoint dtype, t dtype): equal dtypes, float64 t with float32 endpoints,
        # float32 t with float16 endpoints, and an integer t.
        dtype_pairs = (
            (torch.float64, torch.float64),
            (torch.float32, torch.float64),
            (torch.float16, torch.float32),
            (torch.float32, torch.int64),
        )
        for name, manifold, x0, x1 in self._six_manifold_cases():
            for ep_dtype, t_dtype in dtype_pairs:
                with self.subTest(manifold=name, endpoints=ep_dtype, t=t_dtype):
                    curve = geodesic(
                        manifold,
                        x0.to(device="cuda", dtype=ep_dtype),
                        x1.to(device="cuda", dtype=ep_dtype),
                    )
                    grad = t_dtype.is_floating_point
                    t_val = 0.35 if grad else 1
                    t_cpu = torch.tensor(t_val, dtype=t_dtype, requires_grad=grad)
                    t_cuda = torch.tensor(
                        t_val, device="cuda", dtype=t_dtype, requires_grad=grad
                    )
                    try:
                        p_cpu = curve(t_cpu)
                    except RuntimeError as exc:
                        self.fail(f"0-D CPU t on CUDA endpoints raised: {exc}")
                    p_cuda = curve(t_cuda)
                    self.assertEqual(p_cpu.device.type, "cuda")
                    self.assertEqual(p_cpu.dtype, p_cuda.dtype)
                    self.assertTrue(torch.equal(p_cpu, p_cuda))
                    if grad:
                        self.assertTrue(p_cpu.requires_grad)
                        (g_cpu,) = torch.autograd.grad(p_cpu.double().sum(), (t_cpu,))
                        (g_cuda,) = torch.autograd.grad(
                            p_cuda.double().sum(), (t_cuda,)
                        )
                        self.assertEqual(g_cpu.device.type, "cpu")
                        self.assertTrue(torch.equal(g_cpu, g_cuda.cpu()))
            curve = geodesic(manifold, x0.cuda(), x1.cuda())
            with self.subTest(manifold=name, t="jacfwd and vmap over CPU times"):
                t_cpu = torch.tensor(0.35, dtype=torch.float64)
                ts_cpu = torch.tensor([0.25, 0.75], dtype=torch.float64)
                try:
                    j_cpu = torch.func.jacfwd(curve)(t_cpu)
                    v_cpu = torch.vmap(curve)(ts_cpu)
                except RuntimeError as exc:
                    self.fail(
                        f"jacfwd/vmap over a CPU t on CUDA endpoints raised: {exc}"
                    )
                self.assertTrue(
                    torch.equal(j_cpu, torch.func.jacfwd(curve)(t_cpu.cuda()))
                )
                self.assertTrue(torch.equal(v_cpu, torch.vmap(curve)(ts_cpu.cuda())))
            # Non-scalar 1-D CPU time on CUDA endpoints still fails loudly.
            with self.subTest(manifold=name, t="1-D CPU"):
                with self.assertRaises(RuntimeError):
                    curve(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64))

    def test_scalar_cpu_time_on_meta_endpoints_across_manifolds(self) -> None:
        # Meta endpoints cover the non-CPU device logic on CPU-only CI lanes.
        for name, manifold, x0, x1 in self._six_manifold_cases():
            with self.subTest(manifold=name):
                curve = geodesic(manifold, x0.to("meta"), x1.to("meta"))
                ts_cpu = torch.tensor([0.25, 0.75], dtype=torch.float64)
                try:
                    p_cpu_t = curve(torch.tensor(0.35, dtype=torch.float64))
                    v_cpu_t = torch.vmap(curve)(ts_cpu)
                except RuntimeError as exc:
                    self.fail(f"0-D CPU t on meta endpoints raised: {exc}")
                p_meta_t = curve(torch.tensor(0.35, dtype=torch.float64, device="meta"))
                v_meta_t = torch.vmap(curve)(ts_cpu.to("meta"))
                for got, ref in ((p_cpu_t, p_meta_t), (v_cpu_t, v_meta_t)):
                    self.assertEqual(
                        (got.device.type, got.shape, got.dtype),
                        ("meta", ref.shape, ref.dtype),
                    )
                with self.assertRaises(RuntimeError):
                    curve(ts_cpu)

    def test_plain_euclidean_scalar_cpu_time_needs_no_device_copy(self) -> None:
        # The Euclidean closed form takes a plain 0-D CPU t as a CPU scalar: the call
        # dispatches the same ops as with a meta t (no device copy), and fake-tensor
        # tracing over meta endpoints keeps working on PyTorch 2.1-2.2, which cannot
        # move a fake tensor to meta.
        euc = Euclidean()
        x0_m = torch.zeros(2, 3, device="meta")
        x1_m = torch.ones(2, 3, device="meta")
        curve = geodesic(euc, x0_m, x1_m)
        ops = []
        for t in (torch.tensor(0.25), torch.tensor(0.25, device="meta")):
            rec = _OpNames()
            with rec:
                curve(t)
            ops.append(sorted(rec.names))
        self.assertEqual(ops[0], ops[1])
        try:
            gm = make_fx(lambda a, b, s: geodesic(euc, a, b)(s), tracing_mode="fake")(
                x0_m, x1_m, torch.tensor(0.25)
            )
        except RuntimeError as exc:
            self.fail(f"fake tracing with meta endpoints and a 0-D CPU t raised: {exc}")
        out = gm(x0_m, x1_m, torch.tensor(0.25))
        self.assertEqual(
            (out.device.type, tuple(out.shape), out.dtype),
            ("meta", (2, 3), torch.float32),
        )
        try:
            torch._dynamo.reset()
            compiled = torch.compile(
                lambda a, b, s: geodesic(euc, a, b)(s),
                backend="aot_eager",
                fullgraph=True,
            )
            try:
                out_c = compiled(x0_m, x1_m, torch.tensor(0.25))
            except RuntimeError as exc:
                self.fail(f"compiled call with meta endpoints and a 0-D CPU t: {exc}")
            self.assertEqual(
                (out_c.device.type, tuple(out_c.shape), out_c.dtype),
                ("meta", (2, 3), torch.float32),
            )
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
