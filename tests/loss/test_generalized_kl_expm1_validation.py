# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler


class TestGeneralizedKLExpm1AndValidation(unittest.TestCase):
    def test_aligned_tokens_near_one_and_near_zero_preserve_values_and_gradients(
        self,
    ) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Near p = 1 in bf16/fp16 (4-class vocab exercises the general V > 2 branch).
            for dt, gap in ((torch.bfloat16, 8.0), (torch.float16, 10.0)):
                with self.subTest(device=dev, dtype=dt, gap=gap, regime="near_one_v4"):
                    logits = torch.tensor(
                        [[[gap, 0.0, 0.0, 0.0]]],
                        device=dev,
                        dtype=dt,
                        requires_grad=True,
                    )
                    x = torch.tensor([[0]], device=dev, dtype=torch.long)
                    t = torch.tensor([0.5], device=dev, dtype=dt)

                    actual = loss_fn(logits, x, x, t)
                    self.assertEqual(actual.dtype, torch.float32)

                    lg64 = logits.detach().double().requires_grad_(True)
                    p64 = torch.softmax(lg64, dim=-1)[0, 0, 0]
                    ref = 2.0 * (1.0 - p64)
                    (ref_g,) = torch.autograd.grad(ref, (lg64,))
                    (act_g,) = torch.autograd.grad(actual.sum(), (logits,))

                    self.assertGreater(actual.item(), 0.0)
                    rel_err = abs(actual.item() - ref.item()) / ref.item()
                    self.assertLess(rel_err, 0.02)
                    self.assertTrue(torch.isfinite(act_g).all())
                    torch.testing.assert_close(
                        act_g.double(), ref_g, rtol=0.05, atol=1e-4
                    )

            # 2. Both signs of binary logit gap [+-17, 0] at t = nextafter(1, 0) in fp32
            #    and [+-8, 0] bf16 / [+-10, 0] fp16 (near p = 1 dominant & near p = 0 small p).
            t_near_fp32 = torch.nextafter(
                torch.tensor([1.0], device=dev, dtype=torch.float32),
                torch.tensor([0.0], device=dev, dtype=torch.float32),
            )
            a17 = math.exp(-17.0)
            jc_fp32 = 1.0 / (1.0 - t_near_fp32.double().item())
            # Exact analytic gradient for aligned binary [+-17, 0]: [-p*(1-p)/(1-t), +p*(1-p)/(1-t)]
            exact_bin_g17 = jc_fp32 * (a17 / ((1.0 + a17) ** 2))
            for gap, xt_v, exp_loss, exp_g0 in (
                (17.0, 0, jc_fp32 * (a17 / (1.0 + a17)), -exact_bin_g17),
                (
                    17.0,
                    1,
                    jc_fp32 * (math.log1p(a17) - a17 / (1.0 + a17)),
                    -jc_fp32 * (a17 * a17 / ((1.0 + a17) ** 2)),
                ),
                (-17.0, 0, jc_fp32 * (1.0 / (1.0 + a17)), -exact_bin_g17),
            ):
                with self.subTest(
                    device=dev, gap=gap, xt=xt_v, regime="binary_fp32_extremes"
                ):
                    lg = torch.tensor(
                        [[[gap, 0.0]]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    x1 = torch.tensor([[0]], device=dev, dtype=torch.long)
                    xt = torch.tensor([[xt_v]], device=dev, dtype=torch.long)
                    out = loss_fn(lg, x1, xt, t_near_fp32)
                    (g,) = torch.autograd.grad(out.sum(), (lg,))
                    jv = torch.func.jvp(
                        lambda z: loss_fn(z, x1, xt, t_near_fp32),
                        (lg.detach(),),
                        (
                            torch.tensor(
                                [[[1.0, 0.0]]], device=dev, dtype=torch.float32
                            ),
                        ),
                    )
                    torch.testing.assert_close(
                        out.double().item(), exp_loss, rtol=5e-4, atol=1e-12
                    )
                    torch.testing.assert_close(
                        g[0, 0, 0].double().item(), exp_g0, rtol=5e-4, atol=1e-12
                    )
                    torch.testing.assert_close(
                        g[0, 0, 1].double().item(), -exp_g0, rtol=5e-4, atol=1e-12
                    )
                    torch.testing.assert_close(
                        jv[1].double().item(), exp_g0, rtol=5e-4, atol=1e-12
                    )

            # 3. Near p = 0 on V > 2 (general log_softmax + log_p > -0.5 split) preserves gradient.
            with self.subTest(device=dev, regime="near_zero_v3_fp32"):
                lg3 = torch.tensor(
                    [[[-17.0, 0.0, -100.0]]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                x0 = torch.tensor([[0]], device=dev, dtype=torch.long)
                out3 = loss_fn(lg3, x0, x0, t_near_fp32)
                (g3,) = torch.autograd.grad(out3.sum(), (lg3,))
                torch.testing.assert_close(
                    g3[0, 0, 0].double().item(), -exact_bin_g17, rtol=5e-4, atol=1e-12
                )
                torch.testing.assert_close(
                    g3[0, 0, 1].double().item(), exact_bin_g17, rtol=5e-4, atol=1e-12
                )

            # 4. Near p = 0 on bf16 [-8, 0] and fp16 [-10, 0] (aligned binary and V=3).
            for dt, neg_gap in ((torch.bfloat16, -8.0), (torch.float16, -10.0)):
                with self.subTest(device=dev, dtype=dt, neg_gap=neg_gap):
                    for vals in ([neg_gap, 0.0], [neg_gap, 0.0, -50.0]):
                        lg_l = torch.tensor(
                            [[vals]], device=dev, dtype=dt, requires_grad=True
                        )
                        x0 = torch.tensor([[0]], device=dev, dtype=torch.long)
                        t_h = torch.tensor([0.5], device=dev, dtype=dt)
                        out_l = loss_fn(lg_l, x0, x0, t_h)
                        (g_l,) = torch.autograd.grad(out_l.sum(), (lg_l,))
                        a_l = math.exp(neg_gap)
                        exp_g_l = -2.0 * a_l / ((1.0 + a_l) ** 2)
                        self.assertNotEqual(g_l[0, 0, 0].item(), 0.0)
                        torch.testing.assert_close(
                            g_l[0, 0, 0].double().item(), exp_g_l, rtol=0.05, atol=1e-5
                        )

    def test_polynomial_interior_near_one_and_t_one_aligned_point_mass(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        poly_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(0.25))
        poly_loss = MixturePathGeneralizedKL(path=poly_path, reduction="none")
        cond_loss = MixturePathGeneralizedKL(
            path=MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
        )
        for dev in devices:
            # 1. Poly(0.25) at t = nextafter(1, 0) in bf16 and fp32 stays finite and exact.
            for dt in (torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(device=dev, dtype=dt, case="poly_025_near_one"):
                    t_near = torch.nextafter(
                        torch.tensor([1.0], device=dev, dtype=dt),
                        torch.tensor([0.0], device=dev, dtype=dt),
                    )
                    lg = torch.zeros(
                        (1, 1, 2), device=dev, dtype=dt, requires_grad=True
                    )
                    x0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                    out = poly_loss(lg, x0, x0, t_near)
                    (g,) = torch.autograd.grad(out.sum(), (lg,))
                    tf = t_near.double().item()
                    # Exact: 0.5 * (0.25 * t^(-0.75)) / (-expm1(0.25 * log(t)))
                    exp_val = (
                        0.5 * (0.25 * (tf**-0.75)) / (-math.expm1(0.25 * math.log(tf)))
                    )
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertTrue(torch.isfinite(g).all())
                    torch.testing.assert_close(
                        out.double().item(),
                        exp_val,
                        rtol={torch.bfloat16: 1e-2, torch.float32: 1e-5}.get(dt, 1e-12),
                        atol=0.0,
                    )

            # 2. Exact t = 1.0 with aligned point-mass [0, -inf] gives 0.0 loss AND 0.0 t-grad.
            with self.subTest(device=dev, case="t_one_aligned_point_mass"):
                for vals in ([0.0, float("-inf")], [100.0, -100.0, -100.0]):
                    t1 = torch.tensor(
                        [1.0], device=dev, dtype=torch.float32, requires_grad=True
                    )
                    lg = torch.tensor(
                        [[vals]], device=dev, dtype=torch.float32, requires_grad=True
                    )
                    x0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                    out = cond_loss(lg, x0, x0, t1)
                    self.assertEqual(out.item(), 0.0)
                    glg, gt1 = torch.autograd.grad(out.sum(), (lg, t1))
                    self.assertTrue(torch.isfinite(glg).all())
                    self.assertEqual(gt1.item(), 0.0)

            # 3. Appending a masked -inf class to [17, 0] leaves loss & grads bitwise unchanged,
            #    and fp16 logits + fp32 t stays finite without inf/NaN grads.
            with self.subTest(
                device=dev, case="masked_class_invariance_and_fp16_fp32t"
            ):
                t_near = torch.nextafter(
                    torch.tensor([1.0], device=dev, dtype=torch.float32),
                    torch.tensor([0.0], device=dev, dtype=torch.float32),
                )
                for xt_v in (0, 1):
                    lg2 = torch.tensor(
                        [[[12.0, 0.0]]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    lg3 = torch.tensor(
                        [[[12.0, 0.0, float("-inf")]]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    x1 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                    xt = torch.full((1, 1), xt_v, device=dev, dtype=torch.long)
                    o2 = cond_loss(lg2, x1, xt, t_near)
                    o3 = cond_loss(lg3, x1, xt, t_near)
                    (g2,) = torch.autograd.grad(o2.sum(), (lg2,))
                    (g3,) = torch.autograd.grad(o3.sum(), (lg3,))
                    self.assertTrue(torch.equal(o2, o3))
                    self.assertTrue(torch.equal(g2, g3[..., :2]))
                    self.assertEqual(g3[0, 0, 2].item(), 0.0)

                    lg16 = torch.tensor(
                        [[[10.0, 0.0]]],
                        device=dev,
                        dtype=torch.float16,
                        requires_grad=True,
                    )
                    o16 = cond_loss(
                        lg16,
                        x1,
                        xt,
                        torch.tensor([0.99], device=dev, dtype=torch.float32),
                    )
                    (g16,) = torch.autograd.grad(o16.sum(), (lg16,))
                    self.assertEqual(o16.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(o16).all())
                    self.assertTrue(torch.isfinite(g16).all())

            # 4. Out-of-bounds indices on V=2 and integer logits must raise errors loudly.
            with self.subTest(device=dev, case="binary_oob_and_int_logits"):
                t_half = torch.tensor([0.5], device=dev, dtype=torch.float32)
                if dev == "cpu":
                    lg_b = torch.tensor([[[2.0, 0.0]]], device="cpu")
                    for x1_v, xt_v in ((2, 0), (0, -1)):
                        with self.assertRaises((IndexError, RuntimeError)):
                            cond_loss(
                                lg_b,
                                torch.tensor([[x1_v]], dtype=torch.long),
                                torch.tensor([[xt_v]], dtype=torch.long),
                                t_half.cpu(),
                            )
                with self.assertRaises(TypeError):
                    cond_loss(
                        torch.tensor([[[2, 0]]], device=dev, dtype=torch.int64),
                        torch.ones((1, 1), device=dev, dtype=torch.long),
                        torch.ones((1, 1), device=dev, dtype=torch.long),
                        t_half,
                    )

            # 5. Constant logit offsets (1e8 fp32, 1024 bf16, 8192 fp16) stay exact
            #    with zero-sum logit gradients (both eager and torch.compile).
            for dt, off in (
                (torch.float32, 1e8),
                (torch.bfloat16, 1024.0),
                (torch.float16, 8192.0),
            ):
                with self.subTest(device=dev, dtype=dt, offset=off):
                    lg_off = torch.full(
                        (2, 4), off, device=dev, dtype=dt, requires_grad=True
                    )
                    x1_o = torch.tensor([0, 0], device=dev, dtype=torch.long)
                    xt_o = torch.tensor([0, 1], device=dev, dtype=torch.long)
                    t_zero = torch.zeros((2,), device=dev, dtype=dt)
                    out_o = cond_loss(lg_off, x1_o, xt_o, t_zero)
                    (g_o,) = torch.autograd.grad(out_o.sum(), (lg_off,))
                    exp_o = torch.tensor(
                        [0.75, math.log(4.0) - 0.25],
                        device=dev,
                        dtype=(
                            torch.float32
                            if dt in (torch.float16, torch.bfloat16)
                            else dt
                        ),
                    )
                    torch.testing.assert_close(out_o, exp_o, rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(
                        g_o.float().sum(dim=-1),
                        torch.zeros((2,), device=dev),
                        rtol=0.0,
                        atol=1e-2,
                    )
                    if dt == torch.float32 and dev == "cpu":
                        try:
                            fn_c = torch.compile(
                                lambda z: cond_loss(z, x1_o, xt_o, t_zero),
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            torch.testing.assert_close(
                                fn_c(lg_off.detach()), exp_o, rtol=1e-5, atol=1e-5
                            )
                        finally:
                            torch._dynamo.reset()

    def test_zero_jump_rate_with_neg_inf_target_stays_zero(self) -> None:
        path = MixtureDiscreteProbPath(PolynomialConvexScheduler(2.0))
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                logits = torch.tensor(
                    [[[float("-inf"), 1.0, 2.0]]], device=dev, requires_grad=True
                )
                x_1 = torch.tensor([[0]], device=dev, dtype=torch.long)
                x_t = torch.tensor([[1]], device=dev, dtype=torch.long)
                t = torch.tensor([0.0], device=dev)
                out = loss_fn(logits, x_1, x_t, t)
                self.assertEqual(out.item(), 0.0)
                (g,) = torch.autograd.grad(out.sum(), (logits,))
                self.assertTrue(torch.isfinite(g).all())
                self.assertTrue(torch.equal(g, torch.zeros_like(logits)))

                # Finite logits at t = 0.0 must preserve exact non-zero d(loss)/dt and JVP.
                lg_fin = torch.zeros((2, 1, 2), dtype=torch.float64, device=dev)
                x1_fin = torch.tensor([[0], [1]], dtype=torch.long, device=dev)
                xt_fin = torch.tensor([[0], [0]], dtype=torch.long, device=dev)
                t_fin = torch.zeros(
                    (2,), dtype=torch.float64, device=dev, requires_grad=True
                )
                loss_fin = loss_fn(lg_fin, x1_fin, xt_fin, t_fin)
                (gt_fin,) = torch.autograd.grad(loss_fin.sum(), (t_fin,))
                jvp_fin = torch.func.jvp(
                    lambda tt: loss_fn(lg_fin, x1_fin, xt_fin, tt),
                    (t_fin.detach(),),
                    (torch.ones_like(t_fin),),
                )
                expected_gt = torch.tensor(
                    [1.0, 2.0 * math.log(2.0) - 1.0],
                    dtype=torch.float64,
                    device=dev,
                )
                torch.testing.assert_close(gt_fin, expected_gt, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(
                    jvp_fin[1].squeeze(-1), expected_gt, rtol=0.0, atol=1e-12
                )

                # NaN logits at t = 0.0 must still propagate NaN (not be hidden as 0.0).
                lg_nan = torch.tensor(
                    [[[float("nan"), 1.0, 2.0]]], dtype=torch.float64, device=dev
                )
                t_nan = torch.tensor(
                    [0.0], dtype=torch.float64, device=dev, requires_grad=True
                )
                loss_nan = loss_fn(lg_nan, x_1, x_t, t_nan)
                (gt_nan,) = torch.autograd.grad(loss_nan.sum(), (t_nan,))
                self.assertTrue(torch.isnan(loss_nan).all())
                self.assertTrue(torch.isnan(gt_nan).all())

    def test_narrow_and_unsigned_integer_tokens_and_invalid_dtypes(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        int_dtypes = [
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ]
        for extra in ("uint16", "uint32", "uint64"):
            if hasattr(torch, extra):
                int_dtypes.append(getattr(torch, extra))

        for dev in devices:
            logits = torch.tensor(
                [[[1.2, -0.3, 0.5, -1.0], [-0.4, 0.8, 0.1, 0.2]]],
                device=dev,
                dtype=torch.float64,
            )
            x1_ref = torch.tensor([[0, 2]], device=dev, dtype=torch.long)
            xt_ref = torch.tensor([[0, 1]], device=dev, dtype=torch.long)
            t = torch.tensor([0.4], device=dev, dtype=torch.float64)
            expected = loss_fn(logits, x1_ref, xt_ref, t)

            for dt in int_dtypes:
                with self.subTest(device=dev, dtype=dt):
                    out = loss_fn(logits, x1_ref.to(dt), xt_ref.to(dt), t)
                    torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-12)
                    # Also cover mixed integer pairs (e.g. uint16/uint32/uint64 x_1 with int64 x_t).
                    out_mix1 = loss_fn(logits, x1_ref.to(dt), xt_ref, t)
                    out_mix2 = loss_fn(logits, x1_ref, xt_ref.to(dt), t)
                    torch.testing.assert_close(out_mix1, expected, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(out_mix2, expected, rtol=0.0, atol=1e-12)

            for bad_dt in (torch.bool, torch.float32, torch.complex64):
                with self.subTest(device=dev, bad_dtype=bad_dt):
                    with self.assertRaises(TypeError):
                        loss_fn(logits, x1_ref.to(bad_dt), xt_ref, t)
                    with self.assertRaises(TypeError):
                        loss_fn(logits, x1_ref, xt_ref.to(bad_dt), t)

    def test_mismatched_logits_and_xt_shapes_raise_value_error(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x = torch.zeros((2, 4), device=dev, dtype=torch.long)
                t = torch.tensor([0.3, 0.7], device=dev)
                with self.assertRaises(ValueError):
                    loss_fn(torch.zeros((4, 8, 10), device=dev), x, x, t)
                with self.assertRaises(ValueError):
                    loss_fn(torch.zeros((2, 10), device=dev), x, x, t)
                with self.assertRaises(ValueError):
                    loss_fn(
                        torch.zeros((2, 4, 10), device=dev),
                        x,
                        torch.zeros((2, 3), device=dev, dtype=torch.long),
                        t,
                    )
                # Empty vocabulary dimension must raise even on an empty batch.
                with self.assertRaises(ValueError):
                    loss_fn(
                        torch.empty((0, 4, 0), device=dev),
                        torch.empty((0, 4), device=dev, dtype=torch.long),
                        torch.empty((0, 4), device=dev, dtype=torch.long),
                        torch.empty((0,), device=dev),
                    )
                bad_loss = MixturePathGeneralizedKL(path=path, reduction="bogus")
                with self.assertRaises(ValueError):
                    bad_loss(torch.zeros((4, 8, 10), device=dev), x, x, t)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_forward_and_backward_perform_zero_host_syncs(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="mean")
        logits = torch.tensor(
            [[[17.0, 0.0, float("-inf")], [0.2, -0.5, 1.1]]],
            device="cuda",
            dtype=torch.float32,
            requires_grad=True,
        )
        x_1 = torch.tensor([[0, 2]], device="cuda", dtype=torch.long)
        x_t = torch.tensor([[1, 2]], device="cuda", dtype=torch.long)
        t = torch.tensor([0.5], device="cuda", dtype=torch.float32)
        torch.cuda.set_sync_debug_mode("error")
        try:
            loss = loss_fn(logits, x_1, x_t, t)
            (g,) = torch.autograd.grad(loss, (logits,))
        finally:
            torch.cuda.set_sync_debug_mode("default")
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(torch.isfinite(g).all())

    def test_second_order_hessian_and_gradgradcheck_match_analytic(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="sum")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        expected_h = torch.tensor(
            [[0.09375, -0.09375], [-0.09375, 0.09375]], dtype=torch.float64
        )
        for dev in devices:
            for xt_val in (0, 1):
                with self.subTest(device=dev, xt=xt_val):
                    z = torch.tensor(
                        [[math.log(3.0), 0.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x1 = torch.tensor([0], device=dev, dtype=torch.long)
                    xt = torch.tensor([xt_val], device=dev, dtype=torch.long)
                    t = torch.tensor(
                        [0.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    loss = loss_fn(z, x1, xt, t)
                    (gz,) = torch.autograd.grad(loss, (z,), create_graph=True)
                    rows = [
                        torch.autograd.grad(gz[0, j], (z,), retain_graph=True)[0][0]
                        for j in range(2)
                    ]
                    hess = torch.stack(rows, dim=0)
                    torch.testing.assert_close(
                        hess, expected_h.to(device=dev), rtol=1e-12, atol=1e-12
                    )
                    (mixed_t,) = torch.autograd.grad(gz[0, 0], (t,))
                    torch.testing.assert_close(
                        mixed_t, gz[0, 0:1].detach(), rtol=1e-12, atol=1e-12
                    )
                    t_int = torch.tensor(
                        [0.3], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    self.assertTrue(
                        torch.autograd.gradgradcheck(
                            lambda zz, tt: loss_fn(zz, x1, xt, tt),
                            (z.detach().clone().requires_grad_(True), t_int),
                            grad_outputs=(
                                torch.tensor(1.0, device=dev, dtype=torch.float64),
                            ),
                            eps=1e-6,
                            atol=1e-5,
                            rtol=1e-4,
                        )
                    )
                    # Verify all 4 functorch Hessian compositions (jacrev/jacfwd).
                    z_det = z.detach()
                    t_det = t.detach()
                    for outer in (torch.func.jacrev, torch.func.jacfwd):
                        for inner in (torch.func.jacrev, torch.func.jacfwd):
                            h_ft = outer(inner(lambda zz: loss_fn(zz, x1, xt, t_det)))(
                                z_det
                            ).reshape(2, 2)
                            torch.testing.assert_close(
                                h_ft,
                                expected_h.to(device=dev),
                                rtol=1e-12,
                                atol=1e-12,
                            )

                    # Verify torch.autograd.forward_ad dual tensors work cleanly.
                    with torch.autograd.forward_ad.dual_level():
                        dz = torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float64)
                        dual_z = torch.autograd.forward_ad.make_dual(z_det, dz)
                        dual_out = loss_fn(dual_z, x1, xt, t_det)
                        unpacked = torch.autograd.forward_ad.unpack_dual(dual_out)
                        self.assertIsNotNone(unpacked.tangent)
                        torch.testing.assert_close(
                            unpacked.tangent,
                            gz[0, 0].detach(),
                            rtol=1e-12,
                            atol=1e-12,
                        )

            # Verify fp16 [40000, -40000] does not overflow under jvp.
            with self.subTest(device=dev, case="fp16_wide_range_jvp"):
                lg_wide = torch.tensor(
                    [[40000.0, -40000.0]], device=dev, dtype=torch.float16
                )
                x1_w = torch.tensor([1], device=dev, dtype=torch.long)
                xt_w = torch.tensor([0], device=dev, dtype=torch.long)
                t_w = torch.tensor([0.0], device=dev, dtype=torch.float32)
                jvp_res = torch.func.jvp(
                    lambda zz: loss_fn(zz, x1_w, xt_w, t_w),
                    (lg_wide,),
                    (torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float16),),
                )
                primal, tang = jvp_res[0], jvp_res[1]
                self.assertTrue(torch.isfinite(primal).all())
                self.assertTrue(torch.isfinite(tang).all())
                torch.testing.assert_close(primal.item(), 79999.0, rtol=1e-4, atol=1e-2)

    def test_mixed_float32_logits_float64_t_and_float64_tail_parity(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. float32 logits + float64 t (and fp16 logits + bf16 t) fwd & bwd.
            for lg_dt, t_dt, exp_dt in (
                (torch.float32, torch.float64, torch.float64),
                (torch.float16, torch.bfloat16, torch.float32),
            ):
                with self.subTest(device=dev, lg_dt=lg_dt, t_dt=t_dt):
                    lg = torch.tensor(
                        [[[1.5, -0.5, 0.2], [-0.3, 0.9, 0.1]]],
                        device=dev,
                        dtype=lg_dt,
                        requires_grad=True,
                    )
                    x1 = torch.tensor([[0, 2]], device=dev, dtype=torch.long)
                    xt = torch.tensor([[0, 1]], device=dev, dtype=torch.long)
                    t = torch.tensor([0.4], device=dev, dtype=t_dt, requires_grad=True)
                    out = loss_fn(lg, x1, xt, t)
                    self.assertEqual(out.dtype, exp_dt)
                    glg, gt = torch.autograd.grad(out.sum(), (lg, t))
                    self.assertEqual(glg.dtype, lg_dt)
                    self.assertEqual(gt.dtype, t_dt)
                    self.assertTrue(torch.isfinite(glg).all())
                    self.assertTrue(torch.isfinite(gt).all())

            # 2. float64 unaligned dominant tail parity between eager and torch.compile
            #    around gap = 4.01 and 4.61 (full float64 precision).
            for gap in (4.01, 4.61):
                with self.subTest(device=dev, gap=gap, case="fp64_tail_parity"):
                    lg64 = torch.tensor(
                        [[gap, 0.0]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    x1 = torch.tensor([0], device=dev, dtype=torch.long)
                    xt = torch.tensor([1], device=dev, dtype=torch.long)
                    t64 = torch.tensor([0.9999], device=dev, dtype=torch.float64)
                    out_e = loss_fn(lg64, x1, xt, t64)
                    (ge,) = torch.autograd.grad(out_e.sum(), (lg64,))
                    # Independent float64 analytic reference via log1p / exp.
                    a = math.exp(-gap)
                    p1 = a / (1.0 + a)
                    ref = (math.log1p(a) - p1) / (1.0 - 0.9999)
                    torch.testing.assert_close(
                        out_e.item(), ref, rtol=1e-12, atol=1e-15
                    )
                    if dev == "cpu":
                        try:
                            fn_c = torch.compile(
                                lambda z: loss_fn(z, x1, xt, t64),
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            lg_c = lg64.detach().clone().requires_grad_(True)
                            out_c = fn_c(lg_c)
                            (gc,) = torch.autograd.grad(out_c.sum(), (lg_c,))
                            torch.testing.assert_close(
                                out_c, out_e.detach(), rtol=1e-12, atol=1e-14
                            )
                            torch.testing.assert_close(gc, ge, rtol=1e-13, atol=1e-15)
                        finally:
                            torch._dynamo.reset()

    def test_compiled_inf_logits_backward_produces_nan_grads(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        for dev, backend in [("cpu", "aot_eager")] + (
            [("cuda", "inductor")] if torch.cuda.is_available() else []
        ):
            for vals in ([0.0, float("inf")], [float("-inf"), float("-inf")]):
                for x1_v, xt_v in ((0, 1), (1, 1)):
                    with self.subTest(
                        device=dev, backend=backend, vals=vals, x1=x1_v, xt=xt_v
                    ):
                        lg = torch.tensor(
                            [[vals]],
                            device=dev,
                            dtype=torch.float32,
                            requires_grad=True,
                        )
                        x1 = torch.tensor([[x1_v]], device=dev, dtype=torch.long)
                        xt = torch.tensor([[xt_v]], device=dev, dtype=torch.long)
                        t = torch.tensor([0.5], device=dev, dtype=torch.float32)
                        try:
                            fn_c = torch.compile(
                                lambda z: loss_fn(z, x1, xt, t),
                                backend=backend,
                                fullgraph=True,
                            )
                            out_c = fn_c(lg)
                            (g_c,) = torch.autograd.grad(out_c.sum(), (lg,))
                        finally:
                            torch._dynamo.reset()
                        self.assertTrue(torch.isnan(out_c).all())
                        self.assertTrue(torch.isnan(g_c).all())

    def test_batched_vjp_and_poly_near_zero_time_derivative(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev, case="batched_vjp"):
                loss_fn = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                )
                z = torch.zeros(2, 1, 2, dtype=torch.float64, device=dev)
                x = torch.zeros(2, 1, dtype=torch.long, device=dev)
                t_b = torch.tensor([0.25, 0.5], dtype=torch.float64, device=dev)
                j_vec = torch.autograd.functional.jacobian(
                    lambda zz: loss_fn(zz, x, x, t_b), z, vectorize=True
                )
                j_ref = torch.autograd.functional.jacobian(
                    lambda zz: loss_fn(zz, x, x, t_b), z, vectorize=False
                )
                torch.testing.assert_close(j_vec, j_ref, rtol=0.0, atol=1e-12)

                z_req = z.clone().requires_grad_(True)
                out_b = loss_fn(z_req, x, x, t_b)
                eye = torch.eye(2, dtype=torch.float64, device=dev).view(2, 2, 1)
                (g_batched,) = torch.autograd.grad(
                    out_b, (z_req,), grad_outputs=eye, is_grads_batched=True
                )
                torch.testing.assert_close(
                    g_batched, j_ref.squeeze(1), rtol=0.0, atol=1e-12
                )

            for dt in (torch.float32, torch.float64):
                with self.subTest(device=dev, dtype=dt, case="poly1_near_zero_dt"):
                    loss_p1 = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(PolynomialConvexScheduler(1.0)),
                        reduction="none",
                    )
                    z3 = torch.zeros(3, 1, 2, dtype=dt, device=dev)
                    x3 = torch.zeros(3, 1, dtype=torch.long, device=dev)
                    t3 = torch.tensor(
                        [0.0, 2.0**-56, 0.5],
                        dtype=dt,
                        device=dev,
                        requires_grad=True,
                    )
                    out3 = loss_p1(z3, x3, x3, t3)
                    (gt3,) = torch.autograd.grad(out3.sum(), (t3,))
                    expected_gt = torch.tensor([0.5, 0.5, 2.0], dtype=dt, device=dev)
                    torch.testing.assert_close(gt3, expected_gt, rtol=1e-6, atol=1e-6)

                    jt3 = torch.func.jvp(
                        lambda tt: loss_p1(z3, x3, x3, tt).squeeze(-1),
                        (t3.detach(),),
                        (torch.ones_like(t3),),
                    )[1]
                    torch.testing.assert_close(jt3, expected_gt, rtol=1e-6, atol=1e-6)

            # 3. Tiny exponent n=1e-8 at t=[0.25, 0.5] in FP32 must use -expm1
            #    (since t^n ~ 1 even though t < 0.5), matching the FP64 oracle.
            with self.subTest(device=dev, case="poly_tiny_n_at_quarter"):
                n_tiny = 1e-8
                loss_tiny = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(PolynomialConvexScheduler(n_tiny)),
                    reduction="none",
                )
                z2 = torch.zeros(2, 1, 2, dtype=torch.float32, device=dev)
                x2 = torch.zeros(2, 1, dtype=torch.long, device=dev)
                t2 = torch.tensor([0.25, 0.5], dtype=torch.float32, device=dev)
                out_tiny = loss_tiny(z2, x2, x2, t2).squeeze(-1)
                t2_64 = t2.to(torch.float64)
                oracle = (
                    0.5
                    * n_tiny
                    * (t2_64 ** (n_tiny - 1.0))
                    / (-torch.expm1(n_tiny * torch.log(t2_64)))
                ).to(torch.float32)
                torch.testing.assert_close(out_tiny, oracle, rtol=1e-6, atol=1e-6)

    def test_early_reduction_integer_t_dtype_and_bf16_peak_memory(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        # Early reduction check fails before touching tensors or calling scheduler.
        loss_bad = MixturePathGeneralizedKL(path, reduction="mean")
        loss_bad.reduction = "invalid"
        with self.assertRaises(ValueError):
            loss_bad(
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1,), dtype=torch.float32),
                torch.zeros((1,), dtype=torch.float32),
                torch.zeros((2, 2)),
            )

        # Integer t promotes with fp16/bf16 logits to default dtype (matching main).
        for logit_dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            loss_fn = MixturePathGeneralizedKL(path, reduction="none")
            logits = torch.zeros((2, 3, 4), dtype=logit_dt)
            x_1 = torch.zeros((2, 3), dtype=torch.long)
            x_t = torch.ones((2, 3), dtype=torch.long)
            t_int = torch.tensor([0, 0], dtype=torch.int64)
            out = loss_fn(logits, x_1, x_t, t_int)
            expected_dt = (
                torch.float64
                if logit_dt == torch.float64
                else torch.get_default_dtype()
            )
            self.assertEqual(out.dtype, expected_dt)

        # Eager BF16 & FP32 CUDA peak memory stays <= 1.25x logits bytes for BOTH
        # no_grad forward and full fwd+backward (zero full-vocab saved/scratch copies).
        if torch.cuda.is_available():
            loss_fn = MixturePathGeneralizedKL(path, reduction="mean")
            x_1 = torch.zeros((8, 512), device="cuda", dtype=torch.long)
            x_t = torch.ones((8, 512), device="cuda", dtype=torch.long)
            for dt_mem in (torch.bfloat16, torch.float32):
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(0)
                    logits = torch.randn((8, 512, 16384), device="cuda", dtype=dt_mem)
                t = torch.full((8,), 0.5, device="cuda", dtype=dt_mem)
                logits_bytes = logits.numel() * logits.element_size()
                # Warm up + measure eager no_grad forward
                with torch.no_grad():
                    _ = loss_fn(logits, x_1, x_t, t)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                with torch.no_grad():
                    _ = loss_fn(logits, x_1, x_t, t)
                torch.cuda.synchronize()
                self.assertLessEqual(
                    (torch.cuda.max_memory_allocated() - base) / logits_bytes, 1.25
                )
                # Warm up + measure eager fwd+autograd.grad (catches extra backward buffers)
                lg_req = logits.detach().clone().requires_grad_(True)
                (g0,) = torch.autograd.grad(loss_fn(lg_req, x_1, x_t, t), (lg_req,))
                del g0
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_bwd = torch.cuda.memory_allocated()
                (g1,) = torch.autograd.grad(loss_fn(lg_req, x_1, x_t, t), (lg_req,))
                del g1
                torch.cuda.synchronize()
                self.assertLessEqual(
                    (torch.cuda.max_memory_allocated() - base_bwd) / logits_bytes, 1.25
                )
            # Compiled no_grad forward stays <= 1.25x for BOTH float32 and bfloat16
            # on all GPUs (Ampere+ fuses via Inductor; Turing skips bf16 compilation
            # and falls back to the 1.00x eager _OnePassSoftmaxKLBracketFn).
            for dt_c in (torch.float32, torch.bfloat16):
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(0)
                    logits_c = torch.randn((8, 512, 16384), device="cuda", dtype=dt_c)
                t_c = torch.full((8,), 0.5, device="cuda", dtype=dt_c)
                logits_c_bytes = logits_c.numel() * logits_c.element_size()
                fn_c = torch.compile(loss_fn, fullgraph=True)
                try:
                    with torch.no_grad():
                        _ = fn_c(logits_c, x_1, x_t, t_c)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base_c = torch.cuda.memory_allocated()
                    with torch.no_grad():
                        _ = fn_c(logits_c, x_1, x_t, t_c)
                    torch.cuda.synchronize()
                    comp_ratio = (
                        torch.cuda.max_memory_allocated() - base_c
                    ) / logits_c_bytes
                    self.assertLessEqual(comp_ratio, 1.25)
                finally:
                    torch._dynamo.reset()

    def test_dominant_tail_nonnegativity_and_fp16_near_one_grad(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. FP16 [10, 0], aligned, FP32 t = 1 - 2^-20 -> finite +-47.60 grads (no NaN/inf).
            with self.subTest(device=dev, case="fp16_near_one_grad"):
                lg = torch.tensor(
                    [[[10.0, 0.0]]], device=dev, dtype=torch.float16, requires_grad=True
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                t = torch.tensor([1.0 - 2.0**-20], device=dev, dtype=torch.float32)
                out = loss_fn(lg, x0, x0, t)
                (g,) = torch.autograd.grad(out.sum(), (lg,))
                self.assertTrue(torch.isfinite(g).all())
                torch.testing.assert_close(
                    g[0, 0, 0].item(), -47.6, rtol=1e-2, atol=0.1
                )
                torch.testing.assert_close(g[0, 0, 1].item(), 47.6, rtol=1e-2, atol=0.1)

            # 2. BF16 [6, 0] and FP16 [7, 0] unaligned x1=0, xt=1 stay strictly positive with exact sign.
            for dt, gap, ref_loss in (
                (
                    torch.bfloat16,
                    6.0,
                    2.0
                    * (
                        math.log1p(math.exp(-6.0))
                        - math.exp(-6.0) / (1.0 + math.exp(-6.0))
                    ),
                ),
                (
                    torch.float16,
                    7.0,
                    2.0
                    * (
                        math.log1p(math.exp(-7.0))
                        - math.exp(-7.0) / (1.0 + math.exp(-7.0))
                    ),
                ),
            ):
                with self.subTest(device=dev, dtype=dt, gap=gap):
                    lg = torch.tensor(
                        [[[gap, 0.0]]], device=dev, dtype=dt, requires_grad=True
                    )
                    x1 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                    xt = torch.ones((1, 1), device=dev, dtype=torch.long)
                    t = torch.tensor([0.5], device=dev, dtype=dt)
                    out = loss_fn(lg, x1, xt, t)
                    (g,) = torch.autograd.grad(out.sum(), (lg,))
                    self.assertGreater(out.item(), 0.0)
                    torch.testing.assert_close(
                        out.double().item(), ref_loss, rtol=5e-2, atol=0.0
                    )
                    self.assertLess(g[0, 0, 0].item(), 0.0)
                    self.assertGreater(g[0, 0, 1].item(), 0.0)

            # 3. FP32 [10, -10] (t = 1 - 2^-24) and FP64 [20, -20] (t = 1 - 2^-53) stay exact & non-negative.
            for dt, gap, t_val in (
                (torch.float32, 10.0, 1.0 - 2.0**-24),
                (torch.float64, 20.0, 1.0 - 2.0**-53),
            ):
                with self.subTest(device=dev, dtype=dt, gap=gap):
                    lg = torch.tensor(
                        [[[gap, -gap]]], device=dev, dtype=dt, requires_grad=True
                    )
                    x1 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                    xt = torch.ones((1, 1), device=dev, dtype=torch.long)
                    t = torch.tensor([t_val], device=dev, dtype=dt)
                    out = loss_fn(lg, x1, xt, t)
                    (g,) = torch.autograd.grad(out.sum(), (lg,))
                    a = math.exp(-2.0 * gap)
                    ref = (0.5 * a * a - (2.0 / 3.0) * a * a * a) / (1.0 - t_val)
                    self.assertGreater(out.item(), 0.0)
                    torch.testing.assert_close(
                        out.double().item(), ref, rtol=1e-3, atol=0.0
                    )
                    self.assertLess(g[0, 0, 0].item(), 0.0)
                    self.assertGreater(g[0, 0, 1].item(), 0.0)

            # 4. FP16 gap=20 (exp(-20) < fp16 subnormal floor 6e-8): both V=2 and V=50257
            #    keep exact fp32 tail sums and gradients (never underflow to 0).
            with self.subTest(device=dev, case="fp16_subnormal_tail_v2"):
                lg16 = torch.tensor(
                    [[[10.0, -10.0]]],
                    device=dev,
                    dtype=torch.float16,
                    requires_grad=True,
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                t24 = torch.tensor([1.0 - 2.0**-24], device=dev, dtype=torch.float32)
                out16 = loss_fn(lg16, x0, x0, t24)
                (g16,) = torch.autograd.grad(out16.sum(), (lg16,))
                a20 = math.exp(-20.0)
                ref_l = (a20 / (1.0 + a20)) / (2.0**-24)
                torch.testing.assert_close(out16.item(), ref_l, rtol=1e-3, atol=0.0)
                torch.testing.assert_close(
                    g16[0, 0, 0].float().item(),
                    -ref_l / (1.0 + a20),
                    rtol=5e-3,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    g16[0, 0, 1].float().item(),
                    ref_l / (1.0 + a20),
                    rtol=5e-3,
                    atol=0.0,
                )

            with self.subTest(device=dev, case="fp16_subnormal_tail_v50257"):
                vocab_big = 50257
                lg_big = torch.full(
                    (1, 1, vocab_big), -10.0, device=dev, dtype=torch.float16
                )
                lg_big[0, 0, 0] = 10.0
                lg_big.requires_grad_(True)
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                t14 = torch.tensor([1.0 - 2.0**-14], device=dev, dtype=torch.float32)
                out_big = loss_fn(lg_big, x0, x0, t14)
                (g_big,) = torch.autograd.grad(out_big.sum(), (lg_big,))
                a_big = (vocab_big - 1) * math.exp(-20.0)
                ref_big = (a_big / (1.0 + a_big)) / (2.0**-14)
                torch.testing.assert_close(out_big.item(), ref_big, rtol=1e-3, atol=0.0)
                torch.testing.assert_close(
                    g_big[0, 0, 0].float().item(),
                    -ref_big / (1.0 + a_big),
                    rtol=5e-3,
                    atol=0.0,
                )

            # 5. Forward-mode JVP and native dual_level with requires_grad=False
            #    propagate NaN to invalid rows without contaminating valid/masked rows.
            with self.subTest(device=dev, case="jvp_nonfinite_requires_grad_false"):
                z_nf = torch.tensor(
                    [
                        [0.0, float("inf")],
                        [float("-inf"), float("-inf")],
                        [0.0, float("nan")],
                        [0.0, 0.0],
                        [0.0, float("-inf")],
                    ],
                    device=dev,
                    dtype=torch.float32,
                )
                dz_nf = torch.tensor([[0.0, 1.0]] * 5, device=dev, dtype=torch.float32)
                x_nf = torch.zeros(5, device=dev, dtype=torch.long)
                t_nf = torch.full((5,), 0.5, device=dev, dtype=torch.float32)
                jv_nf = torch.func.jvp(
                    lambda zz: loss_fn(zz, x_nf, x_nf, t_nf), (z_nf,), (dz_nf,)
                )
                self.assertTrue(torch.isnan(jv_nf[1][:3]).all())
                torch.testing.assert_close(
                    jv_nf[1][3].item(), 0.5, rtol=1e-6, atol=1e-6
                )
                self.assertEqual(jv_nf[1][4].item(), 0.0)
                with torch.autograd.forward_ad.dual_level():
                    dual_out = loss_fn(
                        torch.autograd.forward_ad.make_dual(z_nf, dz_nf),
                        x_nf,
                        x_nf,
                        t_nf,
                    )
                    tang = torch.autograd.forward_ad.unpack_dual(dual_out).tangent
                    self.assertIsNotNone(tang)
                    assert tang is not None
                    self.assertTrue(torch.isnan(tang[:3]).all())
                    torch.testing.assert_close(
                        tang[3].item(), 0.5, rtol=1e-6, atol=1e-6
                    )
                    self.assertEqual(tang[4].item(), 0.0)

            # 6. Non-dominant BF16 uniform V=50257 does not dump BF16 sum rounding onto argmax.
            with self.subTest(device=dev, case="bf16_uniform_v50257_argmax_grad"):
                v_u = 50257
                lg_u = torch.zeros(
                    (1, 1, v_u), device=dev, dtype=torch.bfloat16, requires_grad=True
                )
                x1_u = torch.ones((1, 1), device=dev, dtype=torch.long)
                xt_u = torch.full((1, 1), 2, device=dev, dtype=torch.long)
                t_u = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
                out_u = loss_fn(lg_u, x1_u, xt_u, t_u)
                (g_u,) = torch.autograd.grad(out_u.sum(), (lg_u,))
                expected_g0 = 2.0 * (1.0 + 1.0 / v_u) / v_u
                self.assertGreater(g_u[0, 0, 0].float().item(), 0.0)
                torch.testing.assert_close(
                    g_u[0, 0, 0].float().item(), expected_g0, rtol=5e-2, atol=0.0
                )
                # Also when xt == 0 == argmax (unaligned): exact +2 / V^2 = +7.918e-10.
                lg_u2 = torch.zeros(
                    (1, 1, v_u), device=dev, dtype=torch.bfloat16, requires_grad=True
                )
                xt_u0 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                out_u2 = loss_fn(lg_u2, x1_u, xt_u0, t_u)
                (g_u2,) = torch.autograd.grad(out_u2.sum(), (lg_u2,))
                self.assertGreater(g_u2[0, 0, 0].float().item(), 0.0)
                torch.testing.assert_close(
                    g_u2[0, 0, 0].float().item(), 2.0 / (v_u * v_u), rtol=5e-2, atol=0.0
                )

            # 7. Unaligned FP16 [0, 0], x1=1, xt=0, FP32 t = 1 - 2^-17 stays finite across
            #    create_graph=True, torch.func.grad, and torch.compile(aot_eager).
            with self.subTest(device=dev, case="fp16_unaligned_near_one_pure_paths"):
                lg_p = torch.zeros(
                    (1, 1, 2), device=dev, dtype=torch.float16, requires_grad=True
                )
                x1_p = torch.ones((1, 1), device=dev, dtype=torch.long)
                xt_p = torch.zeros((1, 1), device=dev, dtype=torch.long)
                t_p = torch.tensor([1.0 - 2.0**-17], device=dev, dtype=torch.float32)
                # create_graph=True
                out_cg = loss_fn(lg_p, x1_p, xt_p, t_p)
                (g_cg,) = torch.autograd.grad(out_cg.sum(), (lg_p,), create_graph=True)
                self.assertTrue(torch.isfinite(g_cg).all())
                torch.testing.assert_close(
                    g_cg.reshape(-1).float(),
                    torch.tensor([32768.0, -32768.0], device=dev),
                    rtol=1e-2,
                    atol=1.0,
                )
                # torch.func.grad
                g_fg = torch.func.grad(lambda z: loss_fn(z, x1_p, xt_p, t_p).sum())(
                    lg_p.detach()
                )
                self.assertTrue(torch.isfinite(g_fg).all())
                torch.testing.assert_close(
                    g_fg.reshape(-1).float(),
                    torch.tensor([32768.0, -32768.0], device=dev),
                    rtol=1e-2,
                    atol=1.0,
                )
                # torch.compile(aot_eager)
                try:
                    fn_ae = torch.compile(
                        lambda z: loss_fn(z, x1_p, xt_p, t_p).sum(),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    lg_ae = lg_p.detach().clone().requires_grad_(True)
                    (g_ae,) = torch.autograd.grad(fn_ae(lg_ae), (lg_ae,))
                    self.assertTrue(torch.isfinite(g_ae).all())
                    torch.testing.assert_close(
                        g_ae.reshape(-1).float(),
                        torch.tensor([32768.0, -32768.0], device=dev),
                        rtol=1e-2,
                        atol=1.0,
                    )
                finally:
                    torch._dynamo.reset()

            # 8. Large-V uniform FP32 pure-path gradients (create_graph, func.grad,
            #    aot_eager) avoid V-term max-shift cancellation on argmax.
            with self.subTest(
                device=dev, case="fp32_large_v_pure_path_no_max_shift_residual"
            ):
                for v_lv in (32000, 50257):
                    z_lv = torch.zeros(
                        (1, v_lv), device=dev, dtype=torch.float32, requires_grad=True
                    )
                    x1_lv = torch.ones(1, device=dev, dtype=torch.long)
                    xt_lv = torch.zeros(1, device=dev, dtype=torch.long)
                    t_lv = torch.tensor(
                        [1.0 - 2.0**-24], device=dev, dtype=torch.float32
                    )
                    exact_g0 = (2.0**24) / (v_lv * v_lv)
                    (g_lv_cg,) = torch.autograd.grad(
                        loss_fn(z_lv, x1_lv, xt_lv, t_lv).sum(),
                        (z_lv,),
                        create_graph=True,
                    )
                    g_lv_fg = torch.func.grad(
                        lambda zz: loss_fn(zz, x1_lv, xt_lv, t_lv).sum()
                    )(z_lv.detach())
                    torch.testing.assert_close(
                        g_lv_cg[0, 0].item(), exact_g0, rtol=1e-2, atol=0.0
                    )
                    torch.testing.assert_close(
                        g_lv_fg[0, 0].item(), exact_g0, rtol=1e-2, atol=0.0
                    )
                    if dev == "cuda" and v_lv == 50257:
                        for sr_shape in ((1, 50257), (1, 1, 50257)):
                            z_sr = torch.zeros(
                                sr_shape,
                                device=dev,
                                dtype=torch.float32,
                                requires_grad=True,
                            )
                            x_sr = torch.zeros(
                                sr_shape[:-1], device=dev, dtype=torch.long
                            )
                            t_sr = torch.full(
                                (1,), 0.5, device=dev, dtype=torch.float32
                            )
                            fn_sr = torch.compile(loss_fn, fullgraph=True)
                            try:
                                out_sr = fn_sr(z_sr, x_sr + 1, x_sr, t_sr)
                                (g_sr,) = torch.autograd.grad(out_sr.sum(), (z_sr,))
                                self.assertTrue(torch.isfinite(out_sr).all())
                                self.assertTrue(torch.isfinite(g_sr).all())
                            finally:
                                torch._dynamo.reset()
            if hasattr(torch._dynamo.config, "capture_dynamic_output_shape_ops"):
                torch_mm = tuple(
                    int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
                )
                with self.subTest(device=dev, case="unbacked_symint_masked_fullgraph"):
                    z_u = torch.arange(16, device=dev).float().view(4, 4)
                    xs_u = torch.zeros(4, device=dev, dtype=torch.long)
                    t_u_s = torch.tensor(0.5, device=dev)
                    try:
                        if (2, 3) <= torch_mm < (2, 5):
                            # PyTorch 2.3 and 2.4 raise a data-dependent UserError
                            # on unbacked masked batch sizes (also on main); keep
                            # dynamic=True fullgraph coverage with pre-masked inputs.
                            fn_dyn_u = torch.compile(
                                loss_fn,
                                backend="aot_eager",
                                fullgraph=True,
                                dynamic=True,
                            )
                            for cnt in (4, 1, 0, 2):
                                mask = torch.arange(4, device=dev) < cnt
                                out_u = fn_dyn_u(
                                    z_u[mask], xs_u[mask] + 1, xs_u[mask], t_u_s
                                )
                                if cnt > 0:
                                    ref_u = loss_fn(
                                        z_u[mask], xs_u[mask] + 1, xs_u[mask], t_u_s
                                    )
                                    torch.testing.assert_close(
                                        out_u, ref_u, rtol=1e-5, atol=1e-5
                                    )
                        else:
                            with torch._dynamo.config.patch(
                                capture_dynamic_output_shape_ops=True
                            ):
                                fn_u = torch.compile(
                                    lambda zz, m: loss_fn(
                                        zz[m], xs_u[m] + 1, xs_u[m], t_u_s
                                    ),
                                    backend="aot_eager",
                                    fullgraph=True,
                                )
                                for cnt in (4, 1, 0, 2):
                                    mask = torch.arange(4, device=dev) < cnt
                                    out_u = fn_u(z_u, mask)
                                    if cnt > 0:
                                        ref_u = loss_fn(
                                            z_u[mask],
                                            xs_u[mask] + 1,
                                            xs_u[mask],
                                            t_u_s,
                                        )
                                        torch.testing.assert_close(
                                            out_u, ref_u, rtol=1e-5, atol=1e-5
                                        )
                    finally:
                        torch._dynamo.reset()

    def test_dominant_target_tail_and_compiled_dominant_aligned_bracket(self) -> None:
        """Cover intermediate dominant-target BF16 tails, pure-path [17, 0], and SkipFrame fallback."""
        import sys

        from torch._dynamo.exc import SkipFrame

        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # BF16 eager: x_1 is argmax, x_t is not; 1 - p_max in (1e-2, 0.5).
            for gap in (2.0, 3.0, 4.0):
                with self.subTest(
                    device=dev, case="bf16_dominant_target_tail", gap=gap
                ):
                    logits = torch.tensor(
                        [[gap, 0.0]], device=dev, dtype=torch.bfloat16
                    )
                    out = loss_fn(
                        logits,
                        torch.tensor([0], device=dev),
                        torch.tensor([1], device=dev),
                        torch.tensor([0.5], device=dev),
                    )
                    a = math.exp(-gap)
                    exact = 2.0 * (math.log1p(a) - a / (1.0 + a))
                    self.assertLess(abs(out.item() - exact) / exact, 2e-2)
            # FP32 aligned dominant class through pure (compile / functorch) path.
            with self.subTest(device=dev, case="pure_path_dominant_aligned"):
                t = torch.nextafter(
                    torch.tensor([1.0], device=dev), torch.tensor([0.0], device=dev)
                )
                x = torch.zeros((1, 1), device=dev, dtype=torch.long)
                logits = torch.tensor([[[17.0, 0.0]]], device=dev)
                compiled = torch.compile(loss_fn, backend="aot_eager", fullgraph=True)
                try:
                    for out in (
                        compiled(logits, x, x, t),
                        torch.func.vmap(lambda z: loss_fn(z[None], x, x, t))(logits),
                    ):
                        torch.testing.assert_close(
                            out.double().item(), 0.6945662, rtol=1e-5, atol=0.0
                        )
                finally:
                    torch._dynamo.reset()

        # When a compile backend skips a BF16 frame (as Inductor does on Turing T4),
        # the eager fallback must execute _OnePassSoftmaxKLBracketFn, not _kl_bracket_pure.
        # PyTorch 2.1 wraps backend-raised SkipFrame in BackendCompilerFailed; explicit
        # SkipFrame passthrough begins in PyTorch 2.2.
        torch_mm = tuple(
            int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
        )
        if torch_mm >= (2, 2):

            def _skip_bf16_backend(gm: object, example_inputs: list[object]) -> object:
                if any(
                    isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16
                    for x in example_inputs
                ):
                    raise SkipFrame("BF16 is not supported")
                return getattr(gm, "forward")

            compiled_skip = torch.compile(
                loss_fn, backend=_skip_bf16_backend, fullgraph=True
            )
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0)
                skip_logits = torch.randn(2, 3, 8, dtype=torch.bfloat16)
            args = (
                skip_logits,
                torch.zeros(2, 3, dtype=torch.long),
                torch.ones(2, 3, dtype=torch.long),
                torch.full((2,), 0.5, dtype=torch.bfloat16),
            )
            try:
                with torch.no_grad():
                    _ = compiled_skip(*args)
                called: set[str] = set()
                sys.setprofile(
                    lambda frame, event, arg: (
                        called.add(frame.f_code.co_name) if event == "call" else None
                    )
                )
                try:
                    with torch.no_grad():
                        _ = compiled_skip(*args)
                finally:
                    sys.setprofile(None)
                self.assertNotIn("_kl_bracket_pure", called)
            finally:
                torch._dynamo.reset()

    def test_mixed_dtype_compile_and_jit_trace_roundtrip(self) -> None:
        """All 16 float dtype pairs compile fullgraph and torch.jit.trace round-trips."""
        import io

        path = MixtureDiscreteProbPath(CondOTScheduler())
        loss_fn = MixturePathGeneralizedKL(path=path, reduction="none")
        dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        x_1 = torch.tensor([[0, 1]], dtype=torch.long)
        x_t = torch.tensor([[1, 1]], dtype=torch.long)
        for dt_l in dtypes:
            for dt_t in dtypes:
                with self.subTest(logits_dtype=dt_l, t_dtype=dt_t):
                    lg = torch.tensor(
                        [[[0.5, -0.5], [1.0, 0.0]]], dtype=dt_l, requires_grad=True
                    )
                    t = torch.tensor([0.5], dtype=dt_t)
                    eager_out = loss_fn(lg, x_1, x_t, t)
                    fn_c = torch.compile(loss_fn, backend="aot_eager", fullgraph=True)
                    try:
                        comp_out = fn_c(lg, x_1, x_t, t)
                        self.assertEqual(comp_out.dtype, eager_out.dtype)
                        torch.testing.assert_close(
                            comp_out.float(), eager_out.float(), rtol=1e-2, atol=1e-2
                        )
                    finally:
                        torch._dynamo.reset()

        # Verify torch.jit.trace + torch.jit.save/load round-trip when supported.
        jit_trace = getattr(torch.jit, "trace", None)
        jit_save = getattr(torch.jit, "save", None)
        jit_load = getattr(torch.jit, "load", None)
        if jit_trace is not None and jit_save is not None and jit_load is not None:
            jit_devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for jdev in jit_devs:
                with self.subTest(jit_device=jdev):
                    lg_j = torch.tensor(
                        [[[0.5, -0.5], [1.0, 0.0]]], device=jdev, dtype=torch.float32
                    )
                    x1_j = x_1.to(device=jdev)
                    xt_j = x_t.to(device=jdev)
                    t_j = torch.tensor([0.5], device=jdev, dtype=torch.float32)
                    traced = jit_trace(loss_fn, (lg_j, x1_j, xt_j, t_j))
                    buf = io.BytesIO()
                    jit_save(traced, buf)
                    buf.seek(0)
                    loaded = jit_load(buf)
                    torch.testing.assert_close(
                        loaded(lg_j, x1_j, xt_j, t_j),
                        loss_fn(lg_j, x1_j, xt_j, t_j),
                        rtol=1e-6,
                        atol=1e-6,
                    )

    def test_three_class_tiny_xt_pure_grad(self) -> None:
        """Three-class tiny-p_xt pure-path gradients avoid first-order cancellation."""
        poly_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(0.25))
        poly_loss = MixturePathGeneralizedKL(path=poly_path, reduction="none")
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            t_tiny = torch.tensor([2.0**-64], device=dev, dtype=torch.float32)
            for x1_val in (1, 0):
                with self.subTest(device=dev, x1=x1_val):
                    z3 = torch.tensor(
                        [[0.0, -1.0, -17.0]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    x1_3 = torch.tensor([x1_val], device=dev, dtype=torch.long)
                    xt_3 = torch.tensor([2], device=dev, dtype=torch.long)
                    p_z = math.exp(-17.0) / (1.0 + math.exp(-1.0) + math.exp(-17.0))
                    rate_tiny = (0.25 * (2.0**-64) ** -0.75) / (
                        1.0 - (2.0**-64) ** 0.25
                    )
                    expected_g2 = rate_tiny * (p_z * p_z)
                    (g3_e,) = torch.autograd.grad(
                        poly_loss(z3, x1_3, xt_3, t_tiny).sum(), (z3,)
                    )
                    (g3_cg,) = torch.autograd.grad(
                        poly_loss(z3, x1_3, xt_3, t_tiny).sum(),
                        (z3,),
                        create_graph=True,
                    )
                    dz3 = torch.tensor(
                        [[0.0, 0.0, 1.0]], device=dev, dtype=torch.float32
                    )
                    jv3 = torch.func.jvp(
                        lambda zz: poly_loss(zz, x1_3, xt_3, t_tiny).sum(),
                        (z3.detach(),),
                        (dz3,),
                    )[1]
                    try:
                        fn3 = torch.compile(
                            lambda zz: poly_loss(zz, x1_3, xt_3, t_tiny).sum(),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        z3_c = z3.detach().clone().requires_grad_(True)
                        (g3_ae,) = torch.autograd.grad(fn3(z3_c), (z3_c,))
                    finally:
                        torch._dynamo.reset()
                    for got in (
                        g3_e[0, 2].item(),
                        g3_cg[0, 2].item(),
                        jv3.item(),
                        g3_ae[0, 2].item(),
                    ):
                        torch.testing.assert_close(
                            got, expected_g2, rtol=1e-4, atol=0.0
                        )
                    if dev == "cuda":
                        try:
                            fn3_in = torch.compile(
                                lambda zz: poly_loss(zz, x1_3, xt_3, t_tiny).sum(),
                                fullgraph=True,
                            )
                            z3_in = z3.detach().clone().requires_grad_(True)
                            (g3_in,) = torch.autograd.grad(fn3_in(z3_in), (z3_in,))
                            torch.testing.assert_close(
                                g3_in[0, 2].item(), expected_g2, rtol=1e-4, atol=0.0
                            )
                        finally:
                            torch._dynamo.reset()
            # Masked -inf at x_t stays finite with zero gradient at masked class.
            with self.subTest(device=dev, case="masked_neg_inf_xt"):
                z_m = torch.tensor(
                    [[0.0, -1.0, float("-inf")]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                (g_m,) = torch.autograd.grad(
                    poly_loss(
                        z_m,
                        torch.tensor([1], device=dev),
                        torch.tensor([2], device=dev),
                        t_tiny,
                    ).sum(),
                    (z_m,),
                    create_graph=True,
                )
                self.assertTrue(torch.isfinite(g_m).all())
                self.assertEqual(g_m[0, 2].item(), 0.0)

    def test_polynomial_t_eq_one_imperfect_logits_positive_inf(self) -> None:
        """At t = 1.0 with imperfect logits, Poly(n != 1) returns +inf (not -inf from -0.0)."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for n in (0.25, 0.5, 2.0, 3.0):
                path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n))
                loss_none = MixturePathGeneralizedKL(path=path, reduction="none")
                loss_mean = MixturePathGeneralizedKL(path=path, reduction="mean")
                for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    with self.subTest(device=dev, n=n, dtype=dt):
                        lg = torch.tensor(
                            [[0.0, 1.0], [0.0, 1.0]], device=dev, dtype=dt
                        )
                        x_1 = torch.tensor([0, 0], device=dev, dtype=torch.long)
                        x_t = torch.tensor([0, 1], device=dev, dtype=torch.long)
                        t_one = torch.ones(2, device=dev, dtype=dt)
                        out = loss_none(lg, x_1, x_t, t_one)
                        self.assertTrue(torch.isposinf(out).all())
                with self.subTest(device=dev, n=n, case="mixed_batch_plus_inf"):
                    lg_m = torch.tensor(
                        [[0.0, 1.0], [float("-inf"), 0.0]],
                        device=dev,
                        dtype=torch.float32,
                    )
                    x1_m = torch.tensor([0, 0], device=dev, dtype=torch.long)
                    xt_m = torch.tensor([1, 1], device=dev, dtype=torch.long)
                    t_m = torch.tensor([1.0, 0.5], device=dev, dtype=torch.float32)
                    self.assertTrue(torch.isposinf(loss_mean(lg_m, x1_m, xt_m, t_m)))
                if dev == "cuda":
                    with self.subTest(device=dev, n=n, case="cuda_inductor_t_one"):
                        fn = torch.compile(loss_none, fullgraph=True)
                        try:
                            lg_c = torch.tensor(
                                [[0.0, 1.0], [0.0, 1.0]],
                                device=dev,
                                dtype=torch.float32,
                            )
                            out_c = fn(
                                lg_c,
                                torch.tensor([0, 0], device=dev),
                                torch.tensor([0, 1], device=dev),
                                torch.ones(2, device=dev),
                            )
                            self.assertTrue(torch.isposinf(out_c).all())
                        finally:
                            torch._dynamo.reset()

    def test_unselected_singular_endpoint_rows_do_not_poison_shared_grads(
        self,
    ) -> None:
        """Unselected t=1 or Poly(n<1) t=0 rows must not poison shared logit/weight/t grads."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Shared logit scalar w with CondOT t=[1.0, 0.5] and Poly(0.5) t=[0.0, 0.5]
            for name, sched, t_vals, expected_dw in (
                ("condot_t1", CondOTScheduler(), [1.0, 0.5], -0.5),
                (
                    "poly05_t0",
                    PolynomialConvexScheduler(0.5),
                    [0.0, 0.5],
                    -(0.5 * (0.5**-0.5) / (1.0 - math.sqrt(0.5))) * 0.25,
                ),
            ):
                kl = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(sched), reduction="none"
                )
                torch_mm = tuple(int(p) for p in torch.__version__.split(".")[:2])
                for compiled in ((False, True) if torch_mm >= (2, 2) else (False,)):
                    with self.subTest(device=dev, case=name, compiled=compiled):
                        w = torch.tensor(0.0, device=dev, requires_grad=True)
                        z = torch.stack([w, torch.tensor(0.0, device=dev)]).expand(2, 2)
                        x = torch.zeros(2, device=dev, dtype=torch.long)
                        t = torch.tensor(t_vals, device=dev, requires_grad=True)
                        fn = (
                            torch.compile(kl, backend="aot_eager", fullgraph=True)
                            if compiled
                            else kl
                        )
                        try:
                            losses = fn(z, x, x, t)
                            self.assertTrue(torch.isposinf(losses[0]))
                            gw, gt = torch.autograd.grad(losses[1], (w, t))
                            torch.testing.assert_close(
                                gw.item(), expected_dw, rtol=1e-5, atol=1e-6
                            )
                            self.assertEqual(gt[0].item(), 0.0)
                            self.assertTrue(torch.isfinite(gt[1]))
                        finally:
                            if compiled:
                                torch._dynamo.reset()

            # 2. Shared Linear weights with CondOT t=[0.5, 1.0] & Poly(0.5) t=[0.0, 0.5]
            with self.subTest(device=dev, case="shared_linear_weights"):
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    inp = torch.randn(2, 4, device=dev)
                    lin = torch.nn.Linear(4, 5, bias=False, device=dev)
                for sched, t_vals, sel in (
                    (CondOTScheduler(), [0.5, 1.0], 0),
                    (PolynomialConvexScheduler(0.5), [0.0, 0.5], 1),
                ):
                    kl = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(sched), reduction="none"
                    )
                    lin.zero_grad(set_to_none=True)
                    t = torch.tensor(t_vals, device=dev, requires_grad=True)
                    losses = kl(
                        lin(inp),
                        torch.tensor([0, 0], device=dev),
                        torch.tensor([1, 1], device=dev),
                        t,
                    )
                    losses[sel].backward()
                    self.assertIsNotNone(lin.weight.grad)
                    assert lin.weight.grad is not None
                    self.assertTrue(torch.isfinite(lin.weight.grad).all())
                    self.assertIsNotNone(t.grad)
                    assert t.grad is not None
                    self.assertTrue(torch.isfinite(t.grad).all())
                    self.assertEqual(t.grad[1 - sel].item(), 0.0)

            # 3. Poly(0.5) at t = 0.0 aligned point mass returns 0.0 (not NaN) with finite grads
            with self.subTest(device=dev, case="poly05_t0_aligned_point_mass"):
                kl05 = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(PolynomialConvexScheduler(0.5)),
                    reduction="none",
                )
                lg = torch.tensor(
                    [[0.0, float("-inf")]], device=dev, requires_grad=True
                )
                t0 = torch.tensor([0.0], device=dev, requires_grad=True)
                out = kl05(
                    lg,
                    torch.tensor([0], device=dev),
                    torch.tensor([0], device=dev),
                    t0,
                )
                self.assertEqual(out.item(), 0.0)
                glg, gt0 = torch.autograd.grad(out.sum(), (lg, t0))
                self.assertTrue(torch.isfinite(glg).all())
                self.assertTrue(torch.isfinite(gt0).all())

            # 4. Unselected additively-masked all-(-inf) row under reduction="none"
            #    does not poison shared logit weights or time gradients across eager,
            #    create_graph=True, and torch.compile(fullgraph=True).
            torch_mm_m = tuple(int(p) for p in torch.__version__.split(".")[:2])
            for mode in (
                ("eager", "create_graph", "compiled")
                if torch_mm_m >= (2, 2)
                else ("eager", "create_graph")
            ):
                with self.subTest(
                    device=dev, case="unselected_additive_all_neg_inf_row", mode=mode
                ):
                    kl_p = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                    )
                    fn_p = (
                        torch.compile(kl_p, backend="aot_eager", fullgraph=True)
                        if mode == "compiled"
                        else kl_p
                    )
                    try:
                        w_p = torch.arange(
                            3.0, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        add_mask = torch.tensor(
                            [[0.0], [float("-inf")]], device=dev, dtype=torch.float64
                        )
                        logits_p = w_p.expand(2, 3) + add_mask
                        t_p = torch.tensor(
                            [0.5, 0.5],
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        losses_p = fn_p(
                            logits_p,
                            torch.tensor([0, 0], device=dev),
                            torch.tensor([1, 1], device=dev),
                            t_p,
                        )
                        self.assertTrue(torch.isnan(losses_p[1]))
                        gw_p, gt_p = torch.autograd.grad(
                            losses_p[0],
                            (w_p, t_p),
                            retain_graph=True,
                            create_graph=(mode == "create_graph"),
                        )
                        self.assertTrue(torch.isfinite(gw_p).all())
                        self.assertTrue(torch.isfinite(gt_p).all())
                        self.assertEqual(gt_p[1].item(), 0.0)
                        (gw_bad,) = torch.autograd.grad(losses_p[1], (w_p,))
                        self.assertTrue(torch.isnan(gw_bad).all())
                    finally:
                        if mode == "compiled":
                            torch._dynamo.reset()

            # 6. Selected invalid/NaN rows at singular endpoints STILL propagate NaN/inf
            with self.subTest(device=dev, case="selected_singular_propagates_nan"):
                for sc_s, t_val, lg_val in (
                    (CondOTScheduler(), [1.0], [[float("nan"), 0.0]]),
                    (PolynomialConvexScheduler(0.5), [0.0], [[float("nan"), 0.0]]),
                    (PolynomialConvexScheduler(2.0), [float("nan")], [[0.0, 0.0]]),
                ):
                    kl_s = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(sc_s), reduction="none"
                    )
                    z_s = torch.tensor(
                        lg_val, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    t_s = torch.tensor(
                        t_val, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_s = kl_s(
                        z_s,
                        torch.zeros(1, device=dev, dtype=torch.long),
                        torch.ones(1, device=dev, dtype=torch.long),
                        t_s,
                    )
                    self.assertTrue(torch.isnan(out_s).all())
                    gz_s, gt_s = torch.autograd.grad(out_s.sum(), (z_s, t_s))
                    self.assertTrue(torch.isnan(gz_s).all())
                    self.assertTrue(torch.isnan(gt_s).all())

            # 5. Higher-order derivative at stationary point (grad_out == 0) on finite inputs
            with self.subTest(
                device=dev, case="second_order_stationary_point_finite_operands"
            ):
                kl_h = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                )
                lg_h = torch.zeros((1, 2), device=dev, dtype=torch.float64)
                x_h = torch.zeros(1, device=dev, dtype=torch.long)
                t_h = torch.tensor(
                    [0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                L_h = kl_h(lg_h, x_h, x_h, t_h)
                F_h = (L_h - 1.0).square().sum()
                (g1_h,) = torch.autograd.grad(F_h, (t_h,), create_graph=True)
                (g2_h,) = torch.autograd.grad(g1_h.sum(), (t_h,))
                torch.testing.assert_close(g2_h.item(), 8.0, rtol=1e-12, atol=1e-12)

            # 7. Higher-order derivative with additively-masked all-(-inf) sibling gives exact 8.0 (not NaN)
            with self.subTest(device=dev, case="second_order_additive_neg_inf_sibling"):
                kl_h2 = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                )
                w_h2 = torch.zeros(
                    2, device=dev, dtype=torch.float64, requires_grad=True
                )
                lg_h2 = w_h2[None, :] + torch.tensor(
                    [[0.0], [float("-inf")]], device=dev, dtype=torch.float64
                )
                s_h2 = torch.tensor(
                    0.5, device=dev, dtype=torch.float64, requires_grad=True
                )
                t_h2 = s_h2 + torch.tensor([0.0, 0.1], device=dev, dtype=torch.float64)
                x_h2 = torch.zeros(2, device=dev, dtype=torch.long)
                y_h2 = kl_h2(lg_h2, x_h2, x_h2, t_h2)
                (g1_s,) = torch.autograd.grad(y_h2[0], (s_h2,), create_graph=True)
                (g2_s,) = torch.autograd.grad(g1_s, (s_h2,))
                torch.testing.assert_close(g2_s.item(), 8.0, rtol=1e-12, atol=1e-12)

            # 8. Custom ConvexScheduler uses scheduler_output.sigma_t directly near t = 1
            #    and torch.compile(torch.func.vmap(kl), fullgraph=True) runs without graph breaks
            with self.subTest(
                device=dev, case="custom_convex_sigma_t_and_compiled_vmap"
            ):
                from flow_matching.path.scheduler import (
                    ConvexScheduler,
                    SchedulerOutput,
                )

                class _CubicSigmaSched(ConvexScheduler):
                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        s = (1.0 - t) ** 3
                        return SchedulerOutput(
                            alpha_t=1.0 - s,
                            sigma_t=s,
                            d_alpha_t=3.0 * (1.0 - t) ** 2,
                            d_sigma_t=-3.0 * (1.0 - t) ** 2,
                        )

                    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                        return 1.0 - (1.0 - kappa) ** (1.0 / 3.0)

                kl_cs = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(_CubicSigmaSched()), reduction="none"
                )
                t_c = torch.tensor([1.0 - 1e-6], device=dev, dtype=torch.float64)
                z_c = torch.tensor([[[0.0, 0.0]]], device=dev, dtype=torch.float64)
                x1_c = torch.tensor([[1]], device=dev)
                xt_c = torch.tensor([[0]], device=dev)
                loss_c = kl_cs(z_c, x1_c, xt_c, t_c)
                expected_c = -(3.0 / 1e-6) * (0.5 + math.log(0.5))
                self.assertTrue(torch.isfinite(loss_c).all())
                torch.testing.assert_close(
                    loss_c.item(), expected_c, rtol=1e-6, atol=1e-4
                )

                if tuple(int(p) for p in torch.__version__.split(".")[:2]) >= (2, 4):
                    kl_vm = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                    )
                    try:
                        c_vm = torch.compile(
                            lambda z, a, b, tm: torch.func.vmap(
                                lambda zz, aa, bb, tt: kl_vm(zz, aa, bb, tt)
                            )(z, a, b, tm),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        z_v = (
                            torch.arange(24, device=dev, dtype=torch.float64)
                            .reshape(3, 2, 1, 4)
                            .mul(0.05)
                            .requires_grad_(True)
                        )
                        x1_v = torch.zeros((3, 2, 1), device=dev, dtype=torch.long)
                        xt_v = torch.ones((3, 2, 1), device=dev, dtype=torch.long)
                        t_v = torch.full((3, 2), 0.5, device=dev, dtype=torch.float64)
                        out_v = c_vm(z_v, x1_v, xt_v, t_v)
                        (gz_v,) = torch.autograd.grad(out_v.sum(), (z_v,))
                        self.assertTrue(torch.isfinite(out_v).all())
                        self.assertTrue(torch.isfinite(gz_v).all())
                    finally:
                        torch._dynamo.reset()

            # 9. FP32 Poly(1e-22) at t=0.5 does not overflow inv_den^2 in backward (~1.277348),
            #    and compiled fullgraph with t.requires_grad=True & logits.requires_grad=False works
            with self.subTest(
                device=dev, case="poly_tiny_n_fp32_dt_and_t_only_compiled_grad"
            ):
                kl_tiny = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(PolynomialConvexScheduler(1e-22)),
                    reduction="none",
                )
                t_tn = torch.tensor(
                    [0.5], device=dev, dtype=torch.float32, requires_grad=True
                )
                z_tn = torch.zeros((1, 1, 2), device=dev, dtype=torch.float32)
                x_tn = torch.zeros((1, 1), device=dev, dtype=torch.long)
                l_tn = kl_tiny(z_tn, x_tn, x_tn, t_tn)
                (gt_tn,) = torch.autograd.grad(l_tn.sum(), (t_tn,))
                self.assertTrue(torch.isfinite(gt_tn).all())
                torch.testing.assert_close(gt_tn.item(), 1.277348, rtol=1e-3, atol=1e-3)

                try:
                    c_to = torch.compile(
                        lambda z, a, b, tm: kl_tiny(z, a, b, tm),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    t_c2 = torch.tensor(
                        [0.5], device=dev, dtype=torch.float32, requires_grad=True
                    )
                    # Also check detached logits & t under ambient grad enabled (PyTorch 2.4-2.5)
                    l_det = c_to(z_tn, x_tn, x_tn, t_c2.detach())
                    self.assertTrue(torch.isfinite(l_det).all())
                    l_c2 = c_to(z_tn, x_tn, x_tn, t_c2)
                    (gt_c2,) = torch.autograd.grad(l_c2.sum(), (t_c2,))
                    self.assertTrue(torch.isfinite(gt_c2).all())
                    torch.testing.assert_close(
                        gt_c2.item(), 1.277348, rtol=1e-3, atol=1e-3
                    )
                finally:
                    torch._dynamo.reset()

            # 10. Wave-4 regressions:
            # (a) FP16 mean reduction returns float32 without overflowing (39955.5, not inf);
            # (b) torch.func.grad/jvp/jacfwd on reduction="none" isolate unselected singular t=1 rows;
            # (c) Custom float32-buffer schedulers keep float32 inputs while FP64 sigma=(1-t)^12 keeps dt=6291456 finite.
            with self.subTest(device=dev, case="r4_fp16_mean_func_grad_and_pow12_dt"):
                # (a) FP16 mean reduction returns exact float32 average (39955.5, not inf).
                kl_mean = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(CondOTScheduler()), reduction="mean"
                )
                z_m = torch.tensor(
                    [[[40.0, 0.0]], [[40.0, 0.0]]], device=dev, dtype=torch.float16
                )
                x1_m = torch.tensor([[1], [1]], device=dev, dtype=torch.long)
                xt_m = torch.tensor([[0], [0]], device=dev, dtype=torch.long)
                t_m = torch.tensor(
                    [1.0 - 2.0**-11, 0.0], device=dev, dtype=torch.float16
                )
                loss_m = kl_mean(z_m, x1_m, xt_m, t_m)
                self.assertEqual(loss_m.dtype, torch.float32)
                self.assertTrue(torch.isfinite(loss_m))
                torch.testing.assert_close(loss_m.item(), 39955.5, rtol=1e-4, atol=1.0)

                # (b) torch.func.grad on reduction="none" with shared w & singular t=1 row.
                kl_none = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(CondOTScheduler()), reduction="none"
                )
                w_fg = torch.zeros(2, device=dev, dtype=torch.float32)
                t_fg = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float32)
                tok_fg = torch.zeros((2, 1), device=dev, dtype=torch.long)
                gw_fg, gt_fg = torch.func.grad(
                    lambda w_in, t_in: kl_none(
                        w_in.expand(2, 1, 2), tok_fg, tok_fg, t_in
                    )[0, 0],
                    argnums=(0, 1),
                )(w_fg, t_fg)
                torch.testing.assert_close(
                    gw_fg,
                    torch.tensor([-0.5, 0.5], device=dev, dtype=torch.float32),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    gt_fg,
                    torch.tensor([2.0, 0.0], device=dev, dtype=torch.float32),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # (c) Custom float32-buffer ConvexScheduler keeps float32 input dtype,
                #     while high-power float64 schedule sigma=(1-t)^12 keeps dt=6291456 finite.
                from flow_matching.path.scheduler import (
                    ConvexScheduler,
                    SchedulerOutput,
                )

                class _F32BufferSched(ConvexScheduler):
                    def __init__(self, device: str) -> None:
                        self.buf_a = torch.zeros((), device=device, dtype=torch.float32)
                        self.buf_b = torch.ones((), device=device, dtype=torch.float32)

                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        a = torch.lerp(self.buf_a, self.buf_b, t)
                        one = torch.ones_like(t)
                        return SchedulerOutput(
                            alpha_t=a, sigma_t=1.0 - a, d_alpha_t=one, d_sigma_t=-one
                        )

                    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                        return kappa

                kl_f32b = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(_F32BufferSched(dev)), reduction="none"
                )
                l_f32b = kl_f32b(
                    torch.zeros((1, 1, 2), device=dev, dtype=torch.float32),
                    torch.zeros((1, 1), device=dev, dtype=torch.long),
                    torch.zeros((1, 1), device=dev, dtype=torch.long),
                    torch.tensor([0.5], device=dev, dtype=torch.float32),
                )
                torch.testing.assert_close(l_f32b.item(), 1.0, rtol=1e-6, atol=1e-6)

                class _Pow12SigmaSched(ConvexScheduler):
                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        om = 1.0 - t
                        s = om**12
                        da = 12.0 * (om**11)
                        return SchedulerOutput(
                            alpha_t=1.0 - s, sigma_t=s, d_alpha_t=da, d_sigma_t=-da
                        )

                    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                        return 1.0 - (1.0 - kappa) ** (1.0 / 12.0)

                kl_p12 = MixturePathGeneralizedKL(
                    MixtureDiscreteProbPath(_Pow12SigmaSched()), reduction="none"
                )
                t_p12 = torch.tensor(
                    [1.0 - 2.0**-10],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                z_p12 = torch.zeros((1, 1, 2), device=dev, dtype=torch.float64)
                tok_p12 = torch.zeros((1, 1), device=dev, dtype=torch.long)
                l_p12 = kl_p12(z_p12, tok_p12, tok_p12, t_p12)
                torch.testing.assert_close(l_p12.item(), 6144.0, rtol=1e-6, atol=1e-3)
                (gt_p12,) = torch.autograd.grad(l_p12.sum(), (t_p12,))
                self.assertTrue(torch.isfinite(gt_p12).all())
                torch.testing.assert_close(
                    gt_p12.item(), 6291456.0, rtol=1e-6, atol=1.0
                )

                # (d) forward_ad.dual_level() with requires_grad=True (non-view clone
                #     and zero-tangent 0*inf masking on singular/masked-target rows).
                with torch.autograd.forward_ad.dual_level():
                    z_fd = torch.tensor(
                        [[[0.3, -0.4]]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    dz_fd = torch.tensor(
                        [[[1.0, -0.5]]], device=dev, dtype=torch.float64
                    )
                    t_fd = torch.tensor([0.4], device=dev, dtype=torch.float64)
                    out_fd = kl_none(
                        torch.autograd.forward_ad.make_dual(z_fd, dz_fd),
                        torch.tensor([[0]], device=dev, dtype=torch.long),
                        torch.tensor([[1]], device=dev, dtype=torch.long),
                        t_fd,
                    )
                    _, tan_fd = torch.autograd.forward_ad.unpack_dual(out_fd)
                    self.assertIsNotNone(tan_fd)
                    assert tan_fd is not None
                    self.assertTrue(torch.isfinite(tan_fd).all())

                    # Singular z=[-inf, 0] with dual z only and t.requires_grad=True -> exact finite 2.0.
                    z_ni = torch.tensor(
                        [[[float("-inf"), 0.0]]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    dz_ni = torch.tensor(
                        [[[0.0, 1.0]]], device=dev, dtype=torch.float64
                    )
                    t_ni = torch.tensor(
                        [0.5], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_ni = kl_none(
                        torch.autograd.forward_ad.make_dual(z_ni, dz_ni),
                        torch.tensor([[0]], device=dev, dtype=torch.long),
                        torch.tensor([[1]], device=dev, dtype=torch.long),
                        t_ni,
                    )
                    _, tan_ni = torch.autograd.forward_ad.unpack_dual(out_ni)
                    assert tan_ni is not None
                    torch.testing.assert_close(
                        tan_ni.item(), 2.0, rtol=1e-12, atol=1e-12
                    )

                    # Singular t=1.0 with dual t only and z.requires_grad=False -> +inf (not NaN).
                    t_s1 = torch.tensor(
                        [1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    dt_s1 = torch.tensor([1.0], device=dev, dtype=torch.float64)
                    out_s1 = kl_none(
                        torch.zeros((1, 1, 2), device=dev, dtype=torch.float64),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.autograd.forward_ad.make_dual(t_s1, dt_s1),
                    )
                    _, tan_s1 = torch.autograd.forward_ad.unpack_dual(out_s1)
                    assert tan_s1 is not None
                    self.assertTrue(torch.isposinf(tan_s1).all())

                    # Concave Poly(0.5) at interior t=0.5 with z=[-inf, 0] and dual t -> +inf (not NaN).
                    kl_p05 = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(PolynomialConvexScheduler(0.5)),
                        reduction="none",
                    )
                    t_c05 = torch.tensor(
                        [0.5], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    out_c05 = kl_p05(
                        torch.tensor(
                            [[[float("-inf"), 0.0]]], device=dev, dtype=torch.float64
                        ),
                        torch.tensor([[0]], device=dev, dtype=torch.long),
                        torch.tensor([[1]], device=dev, dtype=torch.long),
                        torch.autograd.forward_ad.make_dual(t_c05, dt_s1),
                    )
                    _, tan_c05 = torch.autograd.forward_ad.unpack_dual(out_c05)
                    assert tan_c05 is not None
                    self.assertTrue(torch.isposinf(tan_c05).all())

                # Direct gradgradcheck with explicit grad_outputs (zero RNG draws) and
                # check_fwd_over_rev=True passes cleanly.
                z_gg = torch.tensor(
                    [[[0.2, -0.3]]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                t_gg = torch.tensor(
                    [0.4], device=dev, dtype=torch.float64, requires_grad=True
                )
                rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                with torch.random.fork_rng(devices=rng_devs):
                    self.assertTrue(
                        torch.autograd.gradgradcheck(
                            lambda zz, tt: kl_none(
                                zz,
                                torch.tensor([[0]], device=dev, dtype=torch.long),
                                torch.tensor([[1]], device=dev, dtype=torch.long),
                                tt,
                            ),
                            (z_gg, t_gg),
                            grad_outputs=torch.ones(
                                (1, 1), device=dev, dtype=torch.float64
                            ),
                            check_fwd_over_rev=True,
                            check_rev_over_rev=True,
                        )
                    )

                # (e) torch.func.jvp & jacfwd with requires_grad=False isolate unselected
                #     singular t=1 row (dt=0 -> tangent 0, not NaN); differentiating unpacked
                #     tangent w.r.t. input tangent d keeps exact [-0.5, 0.5]; and Poly(2)/Poly(3)
                #     with z=[-inf, 0] keep dL/dt = +inf (not NaN from product-rule cancellation).
                z_jvp = torch.tensor(
                    [[[0.5, 0.0]], [[0.5, 0.0]]], device=dev, dtype=torch.float64
                )
                tok_jvp = torch.zeros((2, 1), device=dev, dtype=torch.long)
                t_jvp = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float64)
                dt_jvp = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64)
                jvp_res = torch.func.jvp(
                    lambda a: kl_none(z_jvp, tok_jvp, tok_jvp, a), (t_jvp,), (dt_jvp,)
                )
                tan_jvp = jvp_res[1]
                self.assertEqual(tan_jvp[1, 0].item(), 0.0)
                self.assertTrue(torch.isfinite(tan_jvp).all())
                jf = torch.func.jacfwd(lambda a: kl_none(z_jvp, tok_jvp, tok_jvp, a))(
                    t_jvp
                )
                self.assertEqual(jf[1, 0, 0].item(), 0.0)

                z_dt = torch.zeros(
                    (1, 1, 2), device=dev, dtype=torch.float64, requires_grad=True
                )
                d_dt = torch.tensor(
                    [[[1.0, 0.0]]], device=dev, dtype=torch.float64, requires_grad=True
                )
                with torch.autograd.forward_ad.dual_level():
                    out_dt = kl_none(
                        torch.autograd.forward_ad.make_dual(z_dt, d_dt),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.tensor([0.5], device=dev, dtype=torch.float64),
                    )
                    _, tan_dt = torch.autograd.forward_ad.unpack_dual(out_dt)
                assert tan_dt is not None
                (gd_dt,) = torch.autograd.grad(tan_dt.sum(), (d_dt,))
                torch.testing.assert_close(
                    gd_dt.reshape(-1),
                    torch.tensor([-0.5, 0.5], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )

                for n_poly, tv_poly in ((2.0, 0.5), (3.0, 0.75)):
                    kl_pn = MixturePathGeneralizedKL(
                        MixtureDiscreteProbPath(PolynomialConvexScheduler(n_poly)),
                        reduction="none",
                    )
                    t_pn = torch.tensor(
                        [tv_poly], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    l_pn = kl_pn(
                        torch.tensor(
                            [[[float("-inf"), 0.0]]], device=dev, dtype=torch.float64
                        ),
                        torch.tensor([[0]], device=dev, dtype=torch.long),
                        torch.tensor([[1]], device=dev, dtype=torch.long),
                        t_pn,
                    )
                    (gt_pn,) = torch.autograd.grad(l_pn.sum(), (t_pn,))
                    self.assertTrue(torch.isposinf(gt_pn).all())

                # Compiled backward + logits-only jvp cover the non-JvpFn compiled
                # helpers and zero-tangent d_dk/d_den/d_br branches cleanly.
                tan_z_only = torch.func.jvp(
                    lambda zz: kl_none(
                        zz,
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.tensor([0.5], device=dev, dtype=torch.float64),
                    ),
                    (z_dt.detach(),),
                    (d_dt.detach(),),
                )[1]
                self.assertTrue(torch.isfinite(tan_z_only).all())
                z_cb = z_dt.detach().clone().requires_grad_(True)
                t_cb = torch.tensor(
                    [0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                try:
                    c_kl = torch.compile(kl_none, backend="aot_eager", fullgraph=True)
                    l_cb = c_kl(
                        z_cb,
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        torch.zeros((1, 1), device=dev, dtype=torch.long),
                        t_cb,
                    )
                    gz_cb, gt_cb = torch.autograd.grad(l_cb.sum(), (z_cb, t_cb))
                    self.assertTrue(
                        torch.isfinite(gz_cb).all() and torch.isfinite(gt_cb).all()
                    )
                finally:
                    torch._dynamo.reset()
