# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
)
from torch import Tensor


class TestMixtureFP16Softmax(unittest.TestCase):
    def test_mixture_fp16_builtin_softmax_preserves_small_tails_and_vjps(self) -> None:
        """Built-in CondOT/Poly float16 posterior_to_velocity promotes softmax to float32 before rate scaling."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for sched_name, sched in (
                ("condot", CondOTScheduler()),
                ("poly2", PolynomialConvexScheduler(2.0)),
                ("poly05", PolynomialConvexScheduler(0.5)),
            ):
                path = MixtureDiscreteProbPath(sched)
                for vocab in (256, 32768):
                    with self.subTest(device=dev, sched=sched_name, vocab=vocab):
                        logits = torch.full(
                            (1, 1, vocab), -18.0, device=dev, dtype=torch.float16
                        )
                        logits[0, 0, 0] = 0.0
                        logits.requires_grad_(True)
                        x_t = torch.zeros((1, 1), device=dev, dtype=torch.long)
                        t = torch.tensor(
                            [1.0 - 2.0**-11],
                            device=dev,
                            dtype=torch.float16,
                            requires_grad=True,
                        )
                        vel = path.posterior_to_velocity(logits, x_t, t)
                        self.assertEqual(vel.dtype, torch.float16)

                        # Closed-form float64 reference: q = exp(-18),
                        # p = 1 / (1 + (V - 1) q), r = n t^(n - 1) / (1 - t^n).
                        n = (
                            sched.n
                            if isinstance(sched, PolynomialConvexScheduler)
                            else 1.0
                        )
                        tt = float(t.detach())
                        q = math.exp(-18.0)
                        p = 1.0 / (1.0 + (vocab - 1) * q)
                        one_m_p = (vocab - 1) * q * p
                        r = n * tt ** (n - 1.0) / -math.expm1(n * math.log(tt))
                        dr = r * ((n - 1.0) / tt + r)
                        ref = torch.full((vocab,), r * p * q, dtype=torch.float64)
                        ref[0] = -r * one_m_p
                        torch.testing.assert_close(
                            vel[0, 0].double().cpu(), ref, rtol=2e-3, atol=2.0**-24
                        )

                        # Diagonal VJPs: d/dlogit_0 = r p (1 - p), d/dt = -r' (1 - p).
                        g_l, g_t = torch.autograd.grad(vel[0, 0, 0], (logits, t))
                        torch.testing.assert_close(
                            g_l[0, 0, 0].double().cpu(),
                            torch.tensor(r * p * one_m_p, dtype=torch.float64),
                            rtol=2e-3,
                            atol=0.0,
                        )
                        torch.testing.assert_close(
                            g_t[0].double().cpu(),
                            torch.tensor(-dr * one_m_p, dtype=torch.float64),
                            rtol=4e-3,
                            atol=0.0,
                        )

                # Under CUDA autocast the unpromoted softmax runs in float32, so the
                # output stays float32 (as on main) except for Poly(n < 1).
                if dev == "cuda":
                    for ac_dtype in (torch.float16, torch.bfloat16):
                        if (
                            ac_dtype == torch.bfloat16
                            and not torch.cuda.is_bf16_supported()
                        ):
                            continue
                        with self.subTest(
                            device=dev,
                            sched=sched_name,
                            mode="autocast",
                            ac_dtype=ac_dtype,
                        ):
                            lg_ac = torch.tensor(
                                [[0.0, -12.0]],
                                device=dev,
                                dtype=torch.float16,
                                requires_grad=True,
                            )
                            x_ac = torch.zeros(1, device=dev, dtype=torch.long)
                            t_ac = torch.tensor([0.5], device=dev, dtype=torch.float16)
                            with torch.autocast("cuda", dtype=ac_dtype):
                                u_ac = path.posterior_to_velocity(lg_ac, x_ac, t_ac)
                            want = (
                                torch.float16
                                if sched_name == "poly05"
                                else torch.float32
                            )
                            self.assertEqual(u_ac.dtype, want)
                            if want == torch.float32:
                                (g_ac,) = torch.autograd.grad(
                                    u_ac[0, 1].float() * 65536.0, (lg_ac,)
                                )
                                self.assertTrue(bool(torch.isfinite(g_ac).all()))

                # vmap & fullgraph torch.compile parity for float16 CondOT/Poly
                with self.subTest(device=dev, sched=sched_name, mode="vmap_compile"):
                    logits_b = torch.full(
                        (2, 1, 256), -18.0, device=dev, dtype=torch.float16
                    )
                    logits_b[:, 0, 0] = 0.0
                    x_b = torch.zeros((2, 1), device=dev, dtype=torch.long)
                    t_b = torch.full(
                        (2, 1), 1.0 - 2.0**-11, device=dev, dtype=torch.float16
                    )
                    v_eager = path.posterior_to_velocity(logits_b, x_b, t_b[:, 0])
                    v_vmap = torch.vmap(path.posterior_to_velocity)(logits_b, x_b, t_b)
                    torch.testing.assert_close(v_vmap, v_eager, rtol=1e-3, atol=1e-5)

                    c_fn = torch.compile(
                        path.posterior_to_velocity,
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    try:
                        v_comp = c_fn(logits_b, x_b, t_b[:, 0])
                        torch.testing.assert_close(
                            v_comp, v_eager, rtol=1e-3, atol=1e-5
                        )
                    finally:
                        torch._dynamo.reset()

        # Custom ConvexScheduler keeps float16 softmax promotion for float32/float64 t
        # (including PyTorch 2.1.2 CPU) and preserves native output dtype.
        class _CustomLinear(ConvexScheduler):
            def __call__(self, t: Tensor) -> SchedulerOutput:
                return SchedulerOutput(
                    alpha_t=t,
                    sigma_t=1.0 - t,
                    d_alpha_t=torch.ones_like(t),
                    d_sigma_t=-torch.ones_like(t),
                )

            def kappa_inverse(self, kappa: Tensor) -> Tensor:
                return kappa

        cust_path = MixtureDiscreteProbPath(_CustomLinear())
        # Custom schedulers keep the native float16 softmax for float16 t
        # (PyTorch 2.1 CPU has no float16 softmax kernel).
        for dev in devices:
            lg_h = torch.tensor([[0.0, -18.0]], device=dev, dtype=torch.float16)
            try:
                p_h = torch.softmax(lg_h, dim=-1)
            except RuntimeError as exc:
                if "not implemented for 'Half'" not in str(exc):
                    raise
                continue
            u_h = cust_path.posterior_to_velocity(
                lg_h,
                torch.zeros(1, device=dev, dtype=torch.long),
                torch.tensor([0.5], device=dev, dtype=torch.float16),
            )
            self.assertEqual(u_h.dtype, torch.float16)
            self.assertEqual(p_h[0, 1].item(), 0.0)
            self.assertEqual(u_h[0, 1].item(), 0.0)
        for t_dt in (torch.float32, torch.float64):
            lg_c = torch.zeros((1, 2), dtype=torch.float16, requires_grad=True)
            t_c = torch.tensor([1.0 - 2.0**-16], dtype=t_dt)
            u_c = cust_path.posterior_to_velocity(
                lg_c, torch.zeros(1, dtype=torch.long), t_c
            )
            self.assertEqual(u_c.dtype, t_dt)
            (g_c,) = torch.autograd.grad(u_c[0, 1], (lg_c,))
            torch.testing.assert_close(
                g_c,
                torch.tensor([[-16384.0, 16384.0]], dtype=torch.float16),
                rtol=0.0,
                atol=0.0,
            )

        # Built-in CondOT/Poly with float16 logits preserve complex64, bfloat16->float32,
        # and integer t default-dtype promotion (narrowing int64 to float16 only under float16 default).
        for sched_dt in (CondOTScheduler(), PolynomialConvexScheduler(2.0)):
            p_dt = MixtureDiscreteProbPath(sched_dt)
            lg_16 = torch.tensor([[0.0, -2.0]], dtype=torch.float16)
            xt_1 = torch.zeros(1, dtype=torch.long)

            u_cplx = p_dt.posterior_to_velocity(
                lg_16, xt_1, torch.tensor([0.5 + 0.25j], dtype=torch.complex64)
            )
            self.assertEqual(u_cplx.dtype, torch.complex64)
            self.assertGreater(u_cplx.imag.abs().max().item(), 0.0)

            u_bf16 = p_dt.posterior_to_velocity(
                lg_16, xt_1, torch.tensor([0.5], dtype=torch.bfloat16)
            )
            self.assertEqual(u_bf16.dtype, torch.float32)

            # bfloat16 logits keep the native bfloat16 path.
            u_bb = p_dt.posterior_to_velocity(
                lg_16.bfloat16(), xt_1, torch.tensor([0.5], dtype=torch.bfloat16)
            )
            self.assertEqual(u_bb.dtype, torch.bfloat16)

            u_int = p_dt.posterior_to_velocity(
                lg_16, xt_1, torch.tensor([0], dtype=torch.int64)
            )
            self.assertEqual(u_int.dtype, torch.get_default_dtype())

            orig_def = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float16)
                u_int16 = p_dt.posterior_to_velocity(
                    lg_16, xt_1, torch.tensor([0], dtype=torch.int64)
                )
                self.assertEqual(u_int16.dtype, torch.float16)
                u_c16 = p_dt.posterior_to_velocity(
                    lg_16, xt_1, torch.tensor([0.5 + 0.25j], dtype=torch.complex64)
                )
                self.assertEqual(u_c16.dtype, torch.complex64)
            finally:
                torch.set_default_dtype(orig_def)


if __name__ == "__main__":
    unittest.main()
