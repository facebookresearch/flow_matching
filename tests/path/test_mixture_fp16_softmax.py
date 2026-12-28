# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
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

                        # Independent float64 oracle
                        logits_ref = logits.detach().double().requires_grad_(True)
                        t_ref = t.detach().double().requires_grad_(True)
                        vel_ref = path.posterior_to_velocity(logits_ref, x_t, t_ref)
                        torch.testing.assert_close(
                            vel.double(), vel_ref, rtol=1e-2, atol=1e-5
                        )
                        self.assertLess(vel[0, 0, 0].item(), -1e-3)
                        self.assertGreater(vel[0, 0, 1].item(), 0.0)

                        # Both logits VJP and t VJP match oracle (nonzero diagonal gradient!)
                        g_l, g_t = torch.autograd.grad(vel[0, 0, 0], (logits, t))
                        g_l_ref, g_t_ref = torch.autograd.grad(
                            vel_ref[0, 0, 0], (logits_ref, t_ref)
                        )
                        torch.testing.assert_close(
                            g_l[0, 0, 0].double(),
                            g_l_ref[0, 0, 0],
                            rtol=2e-2,
                            atol=1e-3,
                        )
                        torch.testing.assert_close(
                            g_t.double(), g_t_ref, rtol=2e-2, atol=1e-2
                        )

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
            finally:
                torch.set_default_dtype(orig_def)

        # Non-ConvexScheduler error names MixtureDiscreteProbPath (not stale ConvexProbPath).
        with self.assertRaisesRegex(AssertionError, "MixtureDiscreteProbPath"):
            MixtureDiscreteProbPath(CosineScheduler())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
