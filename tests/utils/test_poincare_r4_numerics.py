# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.utils.manifolds import PoincareBall
from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR


class TestPoincareBallWave4Numerics(unittest.TestCase):
    """Wave-4 regression suite for PoincareBall float32 HBM, clamping, and boundary AD."""

    def test_poincare_r4_moderate_c_float32_clamping_boundary_ad_and_subclasses(
        self,
    ) -> None:
        """Verify subnormal clamping, boundary expmap/geodesic AD, dynamic compile, and subclass dispatch."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Multi-dimensional subnormal open-ball clamping across float16, bfloat16,
                #    and float32 — including sharp D=284/288/291 c=2**48/D*(1+5e-8) boundary!
                for c_cl, dt_cl, shape_cl in (
                    (1e12, torch.float16, (1, 2)),
                    (1e12, torch.float16, (1, 128)),
                    (4e12, torch.float16, (1, 128)),
                    (1e8, torch.float16, (1, 128)),
                    (1.1e14, torch.float16, (1, 3)),
                    ((2.0**48 / 284.0) * (1.0 + 5e-8), torch.float16, (1, 284)),
                    ((2.0**48 / 288.0) * (1.0 + 5e-8), torch.float16, (1, 288)),
                    ((2.0**48 / 291.0) * (1.0 + 5e-8), torch.float16, (1, 291)),
                    (1e78, torch.bfloat16, (1, 128)),
                    (1e85, torch.float32, (1, 16)),
                ):
                    pb_cl = PoincareBall(c=c_cl)
                    x_cl = torch.ones(shape_cl, dtype=dt_cl, device=dev)
                    p_cl = pb_cl.projx(x_cl)
                    self.assertEqual(p_cl.dtype, dt_cl)
                    self.assertLess(
                        c_cl * float(p_cl.double().square().sum().item()), 1.0
                    )
                    e_cl = pb_cl.expmap(torch.zeros_like(x_cl), x_cl)
                    self.assertLess(
                        c_cl * float(e_cl.double().square().sum().item()), 1.0
                    )

                # 2. Exact inward radial expmap at FP32 projection boundary (c=2.0, r=0.99999).
                pb2 = PoincareBall(c=2.0)
                x_rad = torch.tensor(
                    [[0.42425981163978577, 0.5656797885894775]],
                    dtype=torch.float32,
                    device=dev,
                )
                u_rad = -x_rad * (2.0**-13)
                r_rad = math.sqrt(2.0) * x_rad.double().norm(dim=-1, keepdim=True)
                exp_oracle = (
                    x_rad.double()
                    / r_rad
                    * torch.tanh(
                        torch.atanh(r_rad) - r_rad * (2.0**-13) / (1.0 - r_rad * r_rad)
                    )
                )
                y_rad = pb2.expmap(x_rad, u_rad)
                torch.testing.assert_close(
                    y_rad.double(), exp_oracle, rtol=1e-6, atol=1e-7
                )

                # 3. Near-boundary antipodal expmap(x, logmap(x,-x)) grad == -1 and
                #    geodesic_and_velocity(x, -x, a=0) Hessian == 0 at c=2.0, r=0.99998.
                x_b = torch.tensor(
                    [[0.99998 / math.sqrt(2.0)]],
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                y_rt = pb2.expmap(x_b, pb2.logmap(x_b, -x_b))
                (g_rt,) = torch.autograd.grad(y_rt.sum(), (x_b,))
                torch.testing.assert_close(
                    g_rt,
                    torch.tensor([[-1.0]], dtype=torch.float32, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )
                a0 = torch.tensor([[0.0]], dtype=torch.float32, device=dev)
                da0 = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
                xt0_b, _ = pb2.geodesic_and_velocity(x_b, -x_b, a0, da0)
                (g1_b,) = torch.autograd.grad(xt0_b.sum(), (x_b,), create_graph=True)
                (h2_b,) = torch.autograd.grad(g1_b.sum(), (x_b,))
                torch.testing.assert_close(
                    h2_b, torch.zeros_like(h2_b), rtol=0.0, atol=1e-4
                )

                # 4. Moderate c=2.0 float32 vs float64 oracle parity (rtol=1e-5, atol=1e-5).
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(171)
                    x32 = pb2.projx(torch.randn(16, 8) * 0.25).to(dev)
                    y32 = pb2.projx(torch.randn(16, 8) * 0.25).to(dev)
                    u32 = (torch.randn(16, 8) * 0.1).to(dev)
                x64, y64, u64 = x32.double(), y32.double(), u32.double()
                torch.testing.assert_close(
                    pb2.logmap(x32, y32).double(),
                    pb2.logmap(x64, y64),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    pb2.expmap(x32, u32).double(),
                    pb2.expmap(x64, u64),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    pb2.dist(x32, y32).double(),
                    pb2.dist(x64, y64),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # 5. Near-boundary radial geodesic velocity at r_unit = 0.99999 for c = 2.0 & 10.0.
                for c_nb in (2.0, 10.0):
                    pb_nb = PoincareBall(c=c_nb)
                    x_nb32 = torch.tensor(
                        [[0.99999 / math.sqrt(c_nb), 0.0]],
                        dtype=torch.float32,
                        device=dev,
                    )
                    y_nb32 = -x_nb32
                    a_nb = torch.tensor([[0.5]], dtype=torch.float32, device=dev)
                    da_nb = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
                    _, v_nb32 = pb_nb.geodesic_and_velocity(x_nb32, y_nb32, a_nb, da_nb)
                    _, v_nb64 = pb_nb.geodesic_and_velocity(
                        x_nb32.double(), y_nb32.double(), a_nb.double(), da_nb.double()
                    )
                    torch.testing.assert_close(
                        v_nb32.double(), v_nb64, rtol=1e-4, atol=1e-4
                    )

                # 6. torch.compile(dynamic=True, fullgraph=True) succeeds across projx/expmap/geodesic.
                x_dyn = torch.full((2, 3), 0.05, dtype=torch.float32, device=dev)
                u_dyn = torch.full((2, 3), 0.01, dtype=torch.float32, device=dev)
                a_dyn = torch.full((2, 1), 0.5, dtype=torch.float32, device=dev)
                da_dyn = torch.ones((2, 1), dtype=torch.float32, device=dev)
                try:
                    c_p = torch.compile(
                        pb2.projx, backend="aot_eager", fullgraph=True, dynamic=True
                    )
                    c_e = torch.compile(
                        pb2.expmap, backend="aot_eager", fullgraph=True, dynamic=True
                    )
                    c_g = torch.compile(
                        pb2.geodesic_and_velocity,
                        backend="aot_eager",
                        fullgraph=True,
                        dynamic=True,
                    )
                    torch.testing.assert_close(c_p(x_dyn), pb2.projx(x_dyn))
                    torch.testing.assert_close(
                        c_e(x_dyn, u_dyn), pb2.expmap(x_dyn, u_dyn)
                    )
                    gx_c, gv_c = c_g(x_dyn, -x_dyn, a_dyn, da_dyn)
                    gx_e, gv_e = pb2.geodesic_and_velocity(x_dyn, -x_dyn, a_dyn, da_dyn)
                    torch.testing.assert_close(gx_c, gx_e)
                    torch.testing.assert_close(gv_c, gv_e)
                    # Interior FP16 point at c=1024 must remain bitwise equal under dynamic=True.
                    pb1024 = PoincareBall(c=1024.0)
                    x_int16 = torch.full(
                        (2, 3), 0.015625, dtype=torch.float16, device=dev
                    )
                    c_p1024 = torch.compile(
                        pb1024.projx, backend="aot_eager", fullgraph=True, dynamic=True
                    )
                    self.assertTrue(
                        torch.equal(c_p1024(x_int16), pb1024.projx(x_int16))
                    )
                finally:
                    torch._dynamo.reset()

                # 7. Trivial subclass, custom subclass, MRO mixin, and instance override + del.
                class _TrivialPB(PoincareBall):
                    pass

                class _CustomExpPB(PoincareBall):
                    exp_calls = 0

                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        _CustomExpPB.exp_calls += 1
                        return super().expmap(x, u)

                class _ExpMixinPB:
                    mixin_calls = 0

                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        _ExpMixinPB.mixin_calls += 1
                        return PoincareBall.expmap(self, x, u)  # type: ignore[arg-type]

                class _MixinSubPB(_ExpMixinPB, PoincareBall):
                    pass

                self.assertTrue(PoincareBall._class_uses_default_exp_log(_TrivialPB))
                self.assertFalse(PoincareBall._class_uses_default_exp_log(_CustomExpPB))
                self.assertFalse(PoincareBall._class_uses_default_exp_log(_MixinSubPB))

                a_t = torch.full((16, 1), 0.4, dtype=torch.float64, device=dev)
                da_t = torch.ones((16, 1), dtype=torch.float64, device=dev)
                xt_tr, dxt_tr = _TrivialPB(c=2.0).geodesic_and_velocity(
                    x64, y64, a_t, da_t
                )
                xt_ba, dxt_ba = pb2.geodesic_and_velocity(x64, y64, a_t, da_t)
                torch.testing.assert_close(xt_tr, xt_ba, rtol=0.0, atol=1e-13)
                torch.testing.assert_close(dxt_tr, dxt_ba, rtol=0.0, atol=1e-13)

                _CustomExpPB.exp_calls = 0
                _CustomExpPB(c=2.0).geodesic_and_velocity(x64, y64, a_t, da_t)
                self.assertGreater(_CustomExpPB.exp_calls, 0)
                _ExpMixinPB.mixin_calls = 0
                _MixinSubPB(c=2.0).geodesic_and_velocity(x64, y64, a_t, da_t)
                self.assertGreater(_ExpMixinPB.mixin_calls, 0)

                pb_inst = PoincareBall(c=2.0)
                setattr(
                    pb_inst,
                    "expmap",
                    lambda x_in, u_in: PoincareBall.expmap(pb_inst, x_in, u_in * 0.5),
                )
                e_xt, e_dxt = pb_inst.geodesic_and_velocity(
                    x64[:2], y64[:2], a_t[:2], da_t[:2]
                )
                if _TORCH_MAJOR_MINOR >= (2, 4):
                    try:
                        c_gv = torch.compile(
                            pb_inst.geodesic_and_velocity,
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        c_xt, c_dxt = c_gv(x64[:2], y64[:2], a_t[:2], da_t[:2])
                        torch.testing.assert_close(c_xt, e_xt, rtol=1e-12, atol=1e-12)
                        torch.testing.assert_close(c_dxt, e_dxt, rtol=1e-12, atol=1e-12)
                    finally:
                        torch._dynamo.reset()
                delattr(pb_inst, "expmap")
                self.assertNotIn("_has_instance_expmap", pb_inst.__dict__)
                self.assertFalse(pb_inst._has_instance_expmap)


if __name__ == "__main__":
    unittest.main()
