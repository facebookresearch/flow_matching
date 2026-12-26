# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.utils.manifolds import FlatTorus, ProductManifold


class TestFlatTorusWave4Numerics(unittest.TestCase):
    """Wave-4 regression suite for FlatTorus seam promotion, fast _dist_components, and subclasses."""

    def test_flat_torus_r4_half_precision_seam_dist_components_and_subclass(
        self,
    ) -> None:
        """Verify FlatTorus half-precision seam promotion, fast _dist_components, and subclass dispatch."""
        torus = FlatTorus()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Half-precision logmap & geodesic_and_velocity promote before subtracting
                #    across both downward (0.05 -> 6.25) and upward (6.25 -> 0.05) 0 / 2*pi seams,
                #    preserve float64 coefficients (1e50), and keep alpha_t grad when d_alpha_t is const.
                for dt, tol in ((torch.bfloat16, 1e-3), (torch.float16, 2e-4)):
                    x = torch.tensor([[0.05, 6.25]], dtype=dt, device=dev)
                    y = torch.tensor([[6.25, 0.05]], dtype=dt, device=dev)
                    u_ref = torus.logmap(x.double(), y.double())
                    u_got = torus.logmap(x, y)
                    self.assertEqual(u_got.dtype, dt)
                    torch.testing.assert_close(
                        u_got.double(), u_ref, rtol=0.0, atol=tol
                    )
                    a = torch.tensor([[0.5]], dtype=dt, device=dev, requires_grad=True)
                    da = torch.tensor([[1.0]], dtype=dt, device=dev)
                    xt_got, dxt_got = torus.geodesic_and_velocity(x, y, a, da)
                    xt_ref, dxt_ref = torus.geodesic_and_velocity(
                        x.double(), y.double(), a.detach().double(), da.double()
                    )
                    self.assertEqual(xt_got.dtype, dt)
                    self.assertEqual(dxt_got.dtype, dt)
                    torch.testing.assert_close(
                        dxt_got.double(), dxt_ref, rtol=0.0, atol=tol
                    )
                    torch.testing.assert_close(
                        torus.logmap(xt_got.detach().double(), xt_ref),
                        torch.zeros_like(xt_ref),
                        rtol=0.0,
                        atol=2e-3 if dt == torch.bfloat16 else 5e-4,
                    )
                    (ga_dx,) = torch.autograd.grad(dxt_got.sum(), (a,))
                    torch.testing.assert_close(ga_dx, torch.zeros_like(a))

                    # Float64 coefficients must stay float64 (no float32 overflow at 1e50).
                    a64_big = torch.tensor([[0.5]], dtype=torch.float64, device=dev)
                    da64_big = torch.tensor([[1e50]], dtype=torch.float64, device=dev)
                    _, dxt_big = torus.geodesic_and_velocity(x, y, a64_big, da64_big)
                    self.assertEqual(dxt_big.dtype, torch.float64)
                    self.assertTrue(torch.isfinite(dxt_big).all())

                    # Compiled fullgraph parity (including CUDA Inductor on sm>=80 for bf16).
                    use_inductor = dev == "cuda" and (
                        dt == torch.float16
                        or torch.cuda.get_device_capability()[0] >= 8
                    )
                    bk = "inductor" if use_inductor else "aot_eager"
                    try:
                        c_gv = torch.compile(
                            torus.geodesic_and_velocity, backend=bk, fullgraph=True
                        )
                        xt_c, dxt_c = c_gv(x, y, a.detach(), da)
                        torch.testing.assert_close(
                            xt_c, xt_got.detach(), rtol=0.0, atol=1e-4
                        )
                        torch.testing.assert_close(
                            dxt_c, dxt_got.detach(), rtol=0.0, atol=1e-4
                        )
                    finally:
                        torch._dynamo.reset()

                # 2. Fast no-grad _dist_components matches grad-path & propagates NaN/inf.
                x32 = torch.tensor(
                    [[0.1, 6.2], [1.0, float("nan")], [0.0, float("inf")]],
                    dtype=torch.float32,
                    device=dev,
                )
                y32 = torch.tensor(
                    [[6.25, 0.05], [2.0, 3.0], [1.0, 1.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                with torch.no_grad():
                    d_ng = torus.dist(x32, y32)
                x32_g = x32.detach().clone().requires_grad_(True)
                d_rg = torus.dist(x32_g, y32)
                torch.testing.assert_close(
                    d_ng[:1], d_rg[:1].detach(), rtol=1e-6, atol=1e-6
                )
                self.assertTrue(torch.isnan(d_ng[1:]).all())

                # 3. Trivial subclass uses closed-form geodesic_and_velocity; custom/instance overrides
                #    fall back and deleting instance overrides restores ProductManifold batching.
                class _TrivialTorus(FlatTorus):
                    pass

                class _CustomLogTorus(FlatTorus):
                    log_calls = 0

                    def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        _CustomLogTorus.log_calls += 1
                        return super().logmap(x, y)

                self.assertTrue(FlatTorus._class_uses_default_exp_log(_TrivialTorus))
                self.assertFalse(FlatTorus._class_uses_default_exp_log(_CustomLogTorus))
                a64 = torch.tensor([[0.3]], dtype=torch.float64, device=dev)
                da64 = torch.tensor([[1.0]], dtype=torch.float64, device=dev)
                x64 = x32[:1].double()
                y64 = y32[:1].double()
                xt_t, dxt_t = _TrivialTorus().geodesic_and_velocity(x64, y64, a64, da64)
                xt_b, dxt_b = torus.geodesic_and_velocity(x64, y64, a64, da64)
                torch.testing.assert_close(xt_t, xt_b, rtol=0.0, atol=1e-13)
                torch.testing.assert_close(dxt_t, dxt_b, rtol=0.0, atol=1e-13)
                _CustomLogTorus.log_calls = 0
                _CustomLogTorus().geodesic_and_velocity(x64, y64, a64, da64)
                self.assertGreater(_CustomLogTorus.log_calls, 0)

                inst_t = FlatTorus()
                setattr(inst_t, "expmap", lambda p, v: FlatTorus.expmap(inst_t, p, v))
                setattr(inst_t, "logmap", lambda p, q: FlatTorus.logmap(inst_t, p, q))
                self.assertFalse(ProductManifold._is_batchable_builtin(inst_t))
                delattr(inst_t, "expmap")
                delattr(inst_t, "logmap")
                self.assertTrue(ProductManifold._is_batchable_builtin(inst_t))


if __name__ == "__main__":
    unittest.main()
