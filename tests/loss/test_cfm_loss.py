# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import List

import torch

from flow_matching.loss import ConditionalFlowMatchingLoss
from flow_matching.path import (
    AffineProbPath,
    CondOTProbPath,
    GeodesicProbPath,
    PathSample,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    PolynomialConvexScheduler,
    VPScheduler,
)
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    Manifold,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)
from torch import nn, Tensor
from torch.nn import functional as F


class _DummyEmbeddedManifold(Manifold):
    def expmap(self, x: Tensor, u: Tensor) -> Tensor:
        return x + u

    def logmap(self, x: Tensor, y: Tensor) -> Tensor:
        return y - x

    def projx(self, x: Tensor) -> Tensor:
        return x

    def proju(self, x: Tensor, u: Tensor) -> Tensor:
        return u


class TestConditionalFlowMatchingLoss(unittest.TestCase):
    @staticmethod
    def _devices() -> List[str]:
        return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

    def test_parameterizations_velocity_equivalence_and_min_snr_oracles(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                g = torch.Generator(device=dev).manual_seed(101)
                bsz = 12
                x_0 = torch.randn(
                    bsz, 3, 4, device=dev, dtype=torch.float64, generator=g
                )
                x_1 = torch.randn(
                    bsz, 3, 4, device=dev, dtype=torch.float64, generator=g
                )
                t = torch.linspace(0.08, 0.92, bsz, device=dev, dtype=torch.float64)

                # 1. Uniform velocity loss matches torch.nn.functional.mse_loss identically!
                cond_ot = CondOTProbPath()
                sample_ot = cond_ot.sample(x_0=x_0, x_1=x_1, t=t)
                pred_u = torch.randn(
                    bsz, 3, 4, device=dev, dtype=torch.float64, generator=g
                )
                loss_vel_mean = ConditionalFlowMatchingLoss(reduction="mean")
                loss_vel_sum = ConditionalFlowMatchingLoss(reduction="sum")
                loss_vel_none = ConditionalFlowMatchingLoss(reduction="none")
                torch.testing.assert_close(
                    loss_vel_mean(pred_u, sample_ot),
                    F.mse_loss(pred_u, sample_ot.dx_t),
                    rtol=1e-12,
                    atol=1e-12,
                )
                per_sample_ref = (pred_u - sample_ot.dx_t).square().mean(dim=(1, 2))
                torch.testing.assert_close(
                    loss_vel_none(pred_u, sample_ot),
                    per_sample_ref,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    loss_vel_sum(pred_u, sample_ot),
                    per_sample_ref.sum(),
                    rtol=1e-12,
                    atol=1e-12,
                )
                # 1-D (B,) prediction matches scalar MSE cleanly.
                s1d = cond_ot.sample(x_0=x_0[:, 0, 0], x_1=x_1[:, 0, 0], t=t)
                p1d = pred_u[:, 0, 0]
                torch.testing.assert_close(
                    loss_vel_mean(p1d, s1d),
                    F.mse_loss(p1d, s1d.dx_t),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # 2. Exact Guide §4.5 equivalence:
                #    CFMLoss("x_1", path, "velocity_equivalent")(x1_hat, sample)
                #      == CFMLoss("velocity")(path.target_to_velocity(x1_hat, x_t, t), sample)
                #    CFMLoss("x_0", path, "velocity_equivalent")(x0_hat, sample)
                #      == CFMLoss("velocity")(path.epsilon_to_velocity(x0_hat, x_t, t), sample)
                #    across CondOT, PolynomialConvex(2.0), Cosine, and VP schedulers!
                for sched in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(n=2.0),
                    CosineScheduler(),
                    VPScheduler(beta_min=0.1, beta_max=10.0),
                ):
                    path = AffineProbPath(scheduler=sched)
                    smp = path.sample(x_0=x_0, x_1=x_1, t=t)
                    x1_hat = torch.randn(
                        bsz, 3, 4, device=dev, dtype=torch.float64, generator=g
                    )
                    x0_hat = torch.randn(
                        bsz, 3, 4, device=dev, dtype=torch.float64, generator=g
                    )
                    u_from_x1 = path.target_to_velocity(x1_hat, smp.x_t, t)
                    u_from_x0 = path.epsilon_to_velocity(x0_hat, smp.x_t, t)

                    l_x1 = ConditionalFlowMatchingLoss(
                        prediction_type="x_1",
                        path=path,
                        loss_weight="velocity_equivalent",
                        reduction="none",
                    )(x1_hat, smp)
                    l_u1 = loss_vel_none(u_from_x1, smp)
                    torch.testing.assert_close(l_x1, l_u1, rtol=1e-10, atol=1e-10)

                    l_x0 = ConditionalFlowMatchingLoss(
                        prediction_type="x_0",
                        path=path,
                        loss_weight="velocity_equivalent",
                        reduction="none",
                    )(x0_hat, smp)
                    l_u0 = loss_vel_none(u_from_x0, smp)
                    torch.testing.assert_close(l_x0, l_u0, rtol=1e-10, atol=1e-10)

                # Velocity prediction with velocity_equivalent is uniform weight 1.
                l_vel_eq = ConditionalFlowMatchingLoss(
                    prediction_type="velocity",
                    loss_weight="velocity_equivalent",
                    reduction="none",
                )(pred_u, sample_ot)
                torch.testing.assert_close(
                    l_vel_eq, per_sample_ref, rtol=1e-12, atol=1e-12
                )

                # 3. Exact Min-SNR-gamma analytical oracles across all 3 parameterizations,
                #    including exact boundary times t = 0.0 and t = 1.0 (zero NaN/inf)!
                gamma = 5.0
                t_edge = torch.tensor(
                    [0.0, 0.1, 0.5, 0.9, 1.0], device=dev, dtype=torch.float64
                )
                x0_e = torch.zeros(5, 2, device=dev, dtype=torch.float64)
                x1_e = torch.ones(5, 2, device=dev, dtype=torch.float64)
                smp_e = cond_ot.sample(x_0=x0_e, x_1=x1_e, t=t_edge)
                # Constant unit error pred = target + 1 -> per-sample unweighted MSE == 1.0!
                snr_ref = (t_edge / (1.0 - t_edge).clamp_min(1e-5)).square()
                # x_1: min(SNR, gamma) -> at t=0: 0, at t=0.5: 1, at t=1: gamma=5
                w_x1 = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=gamma,
                    reduction="none",
                )(smp_e.x_1 + 1.0, smp_e)
                torch.testing.assert_close(
                    w_x1,
                    torch.minimum(snr_ref, torch.full_like(snr_ref, gamma)),
                    rtol=1e-12,
                    atol=1e-12,
                )
                # x_0: min(1, gamma / SNR) -> at t=0: 1, at t=0.5: 1, at t=0.9: 5/81, at t=1: 0
                expected_x0 = torch.tensor(
                    [1.0, 1.0, 1.0, 5.0 / 81.0, 0.0],
                    device=dev,
                    dtype=torch.float64,
                )
                w_x0 = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=gamma,
                    reduction="none",
                )(smp_e.x_0 + 1.0, smp_e)
                torch.testing.assert_close(w_x0, expected_x0, rtol=1e-10, atol=1e-10)
                # velocity: min(SNR, gamma) / (SNR + 1) -> at t=0: 0, t=0.5: 0.5, t=1: 0!
                expected_v = torch.tensor(
                    [0.0, (1.0 / 81.0) / (1.0 + 1.0 / 81.0), 0.5, 5.0 / 82.0, 0.0],
                    device=dev,
                    dtype=torch.float64,
                )
                w_v = ConditionalFlowMatchingLoss(
                    prediction_type="velocity",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=gamma,
                    reduction="none",
                )(smp_e.dx_t + 1.0, smp_e)
                torch.testing.assert_close(w_v, expected_v, rtol=1e-10, atol=1e-10)

                # 4. Custom callable loss_weight (both scalar and (B,) outputs) + extra_repr!
                l_custom = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: 1.0 + 2.0 * tt, reduction="none"
                )
                torch.testing.assert_close(
                    l_custom(pred_u, sample_ot),
                    per_sample_ref * (1.0 + 2.0 * t),
                    rtol=1e-12,
                    atol=1e-12,
                )
                l_scalar_w = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: torch.tensor(3.0, device=tt.device),
                    reduction="none",
                )
                torch.testing.assert_close(
                    l_scalar_w(pred_u, sample_ot),
                    per_sample_ref * 3.0,
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertIn("prediction_type='velocity'", repr(l_custom))

    def test_riemannian_metric_geodesic_speed_oracles_across_all_manifolds(
        self,
    ) -> None:
        # Exact Riemannian oracle (Guide §5):
        # For CondOTScheduler (alpha_t = t, d_alpha_t = 1), along ANY geodesic x_t,
        # ||dx_t||_{g_{x_t}}^2 == dist_M(x_0, x_1)^2 identically for all t in (0, 1)!
        sched = CondOTScheduler()
        for dev in self._devices():
            with self.subTest(device=dev):
                g = torch.Generator(device=dev).manual_seed(202)
                bsz = 6
                t = torch.linspace(0.1, 0.9, bsz, device=dev, dtype=torch.float64)

                # Build valid point pairs on every built-in manifold + SE(3) + 5-factor product!
                so3 = SO3()
                pb1 = PoincareBall(c=1.0)
                pb4 = PoincareBall(c=4.0)
                pb_small = PoincareBall(c=1e-12)
                sp = Sphere()
                tor = FlatTorus()
                euc = Euclidean()
                emb = _DummyEmbeddedManifold()

                def _rand_on(m: Manifold, dim: int) -> Tensor:
                    raw = torch.randn(
                        bsz, dim, device=dev, dtype=torch.float64, generator=g
                    )
                    if isinstance(m, PoincareBall):
                        raw = raw * (0.3 / math.sqrt(float(m.c)))
                    return m.projx(raw)

                se3 = ProductManifold((so3, 9), (euc, 3))
                mixed5 = ProductManifold(
                    (so3, 9), (pb4, 3), (sp, 4), (tor, 2), (euc, 3)
                )

                cases = [
                    (euc, _rand_on(euc, 5), _rand_on(euc, 5)),
                    (sp, _rand_on(sp, 4), _rand_on(sp, 4)),
                    (tor, _rand_on(tor, 3), _rand_on(tor, 3)),
                    (so3, _rand_on(so3, 9), _rand_on(so3, 9)),
                    (pb1, _rand_on(pb1, 3), _rand_on(pb1, 3)),
                    (pb4, _rand_on(pb4, 3), _rand_on(pb4, 3)),
                    (pb_small, _rand_on(pb_small, 3), _rand_on(pb_small, 3)),
                    (se3, _rand_on(se3, 12), _rand_on(se3, 12)),
                    (mixed5, _rand_on(mixed5, 21), _rand_on(mixed5, 21)),
                    (emb, _rand_on(emb, 3), _rand_on(emb, 3)),
                ]
                for man, x0, x1 in cases:
                    gpath = GeodesicProbPath(sched, man)
                    smp = gpath.sample(x_0=x0, x_1=x1, t=t)
                    loss_fn = ConditionalFlowMatchingLoss(
                        manifold=man, reduction="none"
                    )
                    # Zero velocity prediction -> loss == ||dx_t||_{g_{x_t}}^2 == dist(x0, x1)^2!
                    zeros = torch.zeros_like(smp.dx_t)
                    loss_vals = loss_fn(zeros, smp)
                    expected_dist_sq = man.dist(x0, x1).square()
                    torch.testing.assert_close(
                        loss_vals, expected_dist_sq, rtol=1e-7, atol=1e-7
                    )
                    # Exact velocity prediction -> loss == 0!
                    torch.testing.assert_close(
                        loss_fn(smp.dx_t, smp),
                        torch.zeros(bsz, device=dev, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )

                # Multi-point (B, L, D) Riemannian tensor with spatial mask (B, L) & NaN isolation!
                x0_seq = _rand_on(pb1, 3).unsqueeze(1).expand(bsz, 2, 3).clone()
                x1_seq = _rand_on(pb1, 3).unsqueeze(1).expand(bsz, 2, 3).clone()
                smp_seq = GeodesicProbPath(sched, pb1).sample(x0_seq, x1_seq, t)
                pred_seq = torch.zeros_like(smp_seq.dx_t, requires_grad=True)
                pred_poison = pred_seq.clone()
                pred_poison_detached = pred_poison.detach().clone()
                pred_poison_detached[:, 1, :] = float("nan")
                pred_poison_leaf = pred_poison_detached.requires_grad_(True)
                rmask = torch.tensor(
                    [[True, False]] * bsz, device=dev, dtype=torch.bool
                )
                rloss = ConditionalFlowMatchingLoss(manifold=pb1, reduction="mean")(
                    pred_poison_leaf, smp_seq, mask=rmask
                )
                self.assertTrue(torch.isfinite(rloss).item())
                rgrad = torch.autograd.grad(rloss, pred_poison_leaf)[0]
                self.assertTrue(torch.isfinite(rgrad).all().item())
                self.assertEqual(float(rgrad[:, 1, :].abs().max().item()), 0.0)
                self.assertIn(
                    "manifold=PoincareBall",
                    repr(ConditionalFlowMatchingLoss(manifold=pb1)),
                )
                rep_snr = repr(
                    ConditionalFlowMatchingLoss(
                        prediction_type="x_1",
                        path=CondOTProbPath(),
                        loss_weight="min_snr",
                        min_snr_gamma=3.0,
                        eps=1e-4,
                    )
                )
                self.assertIn("min_snr_gamma=3.0", rep_snr)
                # eps does not enter the Min-SNR weight, so repr() must not list it.
                self.assertNotIn("eps=", rep_snr)
                rep_ve = repr(
                    ConditionalFlowMatchingLoss(
                        prediction_type="x_1",
                        path=CondOTProbPath(),
                        loss_weight="velocity_equivalent",
                        eps=1e-4,
                    )
                )
                self.assertIn("eps=0.0001", rep_ve)
                self.assertNotIn("min_snr_gamma", rep_ve)
                for loss_no_extra in (
                    ConditionalFlowMatchingLoss(
                        prediction_type="x_1",
                        path=CondOTProbPath(),
                        loss_weight="velocity_equivalent",
                    ),
                    ConditionalFlowMatchingLoss(
                        loss_weight="velocity_equivalent", eps=1e-4
                    ),
                    ConditionalFlowMatchingLoss(
                        loss_weight="uniform", min_snr_gamma=3.0, eps=1e-4
                    ),
                ):
                    rep_plain = repr(loss_no_extra)
                    self.assertNotIn("eps=", rep_plain)
                    self.assertNotIn("min_snr_gamma", rep_plain)

                # Callable loss_weight with tensor-returning __eq__ must not break
                # the constructor or repr().
                class _TensorEqWeight:
                    def __call__(self, tt: Tensor) -> Tensor:
                        return torch.ones_like(tt)

                    def __eq__(self, other: object) -> Tensor:  # type: ignore[override]
                        return torch.tensor([True, False])

                try:
                    rep_teq = repr(
                        ConditionalFlowMatchingLoss(
                            path=CondOTProbPath(), loss_weight=_TensorEqWeight()
                        )
                    )
                except RuntimeError as exc:
                    self.fail(f"callable loss_weight broke __init__ or repr(): {exc}")
                self.assertIn("loss_weight=_TensorEqWeight", rep_teq)

                # 2. Near-boundary FP32 PoincareBall(c=1.0) exact FP64 conformal norm:
                #    x=[0.6, 0.7999999523162842], residual=[1e-7, 0] -> ~17.59219 (NOT 2.81475!).
                x_nb = torch.tensor(
                    [[0.6, 0.7999999523162842]], dtype=torch.float32, device=dev
                )
                smp_nb = PathSample(
                    x_t=x_nb,
                    dx_t=torch.zeros_like(x_nb),
                    x_0=x_nb,
                    x_1=x_nb,
                    t=torch.tensor([0.5], device=dev),
                )
                pred_nb = torch.tensor([[1e-7, 0.0]], dtype=torch.float32, device=dev)
                l_nb = ConditionalFlowMatchingLoss(manifold=pb1)(pred_nb, smp_nb)
                x_nb64 = x_nb.double()
                expected_nb = (2.0 / (1.0 - (x_nb64 * x_nb64).sum())) ** 2 * (1e-7) ** 2
                torch.testing.assert_close(
                    l_nb,
                    expected_nb.to(dtype=torch.float32),
                    rtol=1e-4,
                    atol=1e-4,
                )

                # 3. Masked padded x_t = NaN on PoincareBall / ProductManifold:
                #    loss == 4.0 and x_t.grad on padded slot == 0.0 (no NaN leak!).
                xt_pad = torch.tensor(
                    [[[0.0], [float("nan")]]], device=dev, requires_grad=True
                )
                pred_pad = torch.tensor(
                    [[[1.0], [float("nan")]]], device=dev, requires_grad=True
                )
                smp_pad = PathSample(
                    x_t=xt_pad,
                    dx_t=torch.zeros(1, 2, 1, device=dev),
                    x_0=torch.zeros(1, 2, 1, device=dev),
                    x_1=torch.zeros(1, 2, 1, device=dev),
                    t=torch.tensor([0.5], device=dev),
                )
                l_pad = ConditionalFlowMatchingLoss(manifold=pb1)(
                    pred_pad,
                    smp_pad,
                    mask=torch.tensor([[1.0, 0.0]], device=dev),
                )
                torch.testing.assert_close(
                    l_pad, torch.tensor(4.0, device=dev), rtol=1e-6, atol=1e-6
                )
                g_pred_pad, g_xt_pad = torch.autograd.grad(l_pad, (pred_pad, xt_pad))
                self.assertTrue(torch.isfinite(g_pred_pad).all().item())
                self.assertTrue(torch.isfinite(g_xt_pad).all().item())
                self.assertEqual(float(g_xt_pad[0, 1, 0].item()), 0.0)

    def test_masking_autograd_autocast_compile_empty_and_zero_cuda_syncs(self) -> None:
        cond_ot = CondOTProbPath()
        for dev in self._devices():
            with self.subTest(device=dev):
                g = torch.Generator(device=dev).manual_seed(303)
                x0 = torch.randn(4, 3, device=dev, generator=g)
                x1 = torch.randn(4, 3, device=dev, generator=g)
                t = torch.tensor([0.2, 0.4, 0.6, 0.8], device=dev)
                smp = cond_ot.sample(x_0=x0, x_1=x1, t=t)

                # 1. Sample-level 1-D (B,) bool mask with NaN on masked sample -> exact 0 grad!
                pred_bad = torch.randn(4, 3, device=dev, generator=g)
                pred_bad[2] = float("nan")
                pred_bad.requires_grad_(True)
                smask = torch.tensor([True, True, False, True], device=dev)
                loss_fn = ConditionalFlowMatchingLoss(reduction="mean")
                l_masked = loss_fn(pred_bad, smp, mask=smask)
                ref_active = (
                    (pred_bad[[0, 1, 3]].detach() - smp.dx_t[[0, 1, 3]]).square().mean()
                )
                torch.testing.assert_close(l_masked, ref_active, rtol=1e-6, atol=1e-6)
                grad_bad = torch.autograd.grad(l_masked, pred_bad)[0]
                self.assertTrue(torch.isfinite(grad_bad).all().item())
                self.assertEqual(float(grad_bad[2].abs().max().item()), 0.0)

                # 2. All-masked batch returns finite 0.0 with zero grad (no 0/0 NaN!).
                zero_mask = torch.zeros(4, device=dev, dtype=torch.bool)
                l_zero = loss_fn(pred_bad, smp, mask=zero_mask)
                self.assertEqual(float(l_zero.item()), 0.0)
                g_zero = torch.autograd.grad(l_zero, pred_bad)[0]
                self.assertEqual(float(g_zero.abs().max().item()), 0.0)

                # 3. Spatial float mask & empty B=0 / empty event (4, 0) autograd safety!
                fmask = torch.tensor(
                    [
                        [1.0, 2.0, 0.0],
                        [1.0, 1.0, 1.0],
                        [0.0, 0.0, 0.0],
                        [3.0, 0.0, 1.0],
                    ],
                    device=dev,
                )
                pred_f = torch.randn(4, 3, device=dev, generator=g, requires_grad=True)
                l_f = loss_fn(pred_f, smp, mask=fmask)
                self.assertTrue(torch.isfinite(l_f).item())
                self.assertTrue(
                    torch.isfinite(torch.autograd.grad(l_f, pred_f)[0]).all()
                )

                p_empty = torch.empty(0, 3, device=dev, requires_grad=True)
                s_empty = PathSample(
                    x_t=torch.empty(0, 3, device=dev),
                    dx_t=torch.empty(0, 3, device=dev),
                    x_0=torch.empty(0, 3, device=dev),
                    x_1=torch.empty(0, 3, device=dev),
                    t=torch.empty(0, device=dev),
                )
                for red in ("mean", "sum", "none"):
                    le = ConditionalFlowMatchingLoss(
                        path=cond_ot, loss_weight="min_snr", reduction=red
                    )(
                        p_empty,
                        s_empty,
                        mask=torch.empty(0, 3, device=dev, dtype=torch.bool),
                    )
                    self.assertEqual(le.shape, (0,) if red == "none" else ())
                    ge = torch.autograd.grad(le.sum(), p_empty)[0]
                    self.assertEqual(ge.shape, (0, 3))

                p_zero_d = torch.empty(4, 0, device=dev, requires_grad=True)
                s_zero_d = PathSample(
                    x_t=torch.empty(4, 0, device=dev),
                    dx_t=torch.empty(4, 0, device=dev),
                    x_0=torch.empty(4, 0, device=dev),
                    x_1=torch.empty(4, 0, device=dev),
                    t=t,
                )
                l_zd = loss_fn(p_zero_d, s_zero_d)
                self.assertEqual(float(l_zd.item()), 0.0)
                self.assertEqual(torch.autograd.grad(l_zd, p_zero_d)[0].shape, (4, 0))
                l_zd_pb = ConditionalFlowMatchingLoss(manifold=PoincareBall())(
                    p_zero_d, s_zero_d
                )
                self.assertEqual(float(l_zd_pb.item()), 0.0)

                # 4. FP64 gradcheck on both Euclidean velocity_equivalent and PoincareBall!
                gx = torch.randn(
                    3,
                    2,
                    device=dev,
                    dtype=torch.float64,
                    generator=g,
                    requires_grad=True,
                )
                gt = torch.tensor([0.2, 0.5, 0.8], device=dev, dtype=torch.float64)
                gsmp = cond_ot.sample(
                    x_0=torch.zeros(3, 2, device=dev, dtype=torch.float64),
                    x_1=torch.ones(3, 2, device=dev, dtype=torch.float64),
                    t=gt,
                )
                l_ve_gc = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="velocity_equivalent",
                )
                self.assertTrue(
                    torch.autograd.gradcheck(lambda p: l_ve_gc(p, gsmp), (gx,))
                )
                pb_gc = PoincareBall(c=2.0)
                gsmp_pb = GeodesicProbPath(CondOTScheduler(), pb_gc).sample(
                    torch.full((3, 2), 0.1, device=dev, dtype=torch.float64),
                    torch.full((3, 2), -0.2, device=dev, dtype=torch.float64),
                    gt,
                )
                l_pb_gc = ConditionalFlowMatchingLoss(manifold=pb_gc)
                self.assertTrue(
                    torch.autograd.gradcheck(lambda p: l_pb_gc(p, gsmp_pb), (gx,))
                )

                # 4b. High-precision float64 t with float32 x on LinearVP (must NOT narrow t->1.0!),
                #     masked infinite endpoint weight (t=[0.5, 1.0], mask=[1, 0]) -> finite mean,
                #     min_snr t=1 NaN prediction -> 0 loss & 0 grad, AND differentiable w(t)=t-0.25
                #     on finite residuals -> exact dL/dt=[1, 4]!
                from flow_matching.path.scheduler import LinearVPScheduler

                lin_vp = AffineProbPath(scheduler=LinearVPScheduler())
                t_lvp = torch.tensor([1.0 - 2.0**-26], dtype=torch.float64, device=dev)
                x_lvp = torch.ones(1, 1, dtype=torch.float32, device=dev)
                smp_lvp = lin_vp.sample(x_0=x_lvp, x_1=x_lvp, t=t_lvp)
                pred_lvp = torch.tensor(
                    [[1.25]], dtype=torch.float32, device=dev, requires_grad=True
                )
                l_lvp = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=lin_vp,
                    loss_weight="velocity_equivalent",
                )(pred_lvp, smp_lvp)
                expected_lvp = (0.25 / (1.0 - t_lvp[0] ** 2)) ** 2
                torch.testing.assert_close(
                    l_lvp, expected_lvp.float(), rtol=1e-4, atol=1e9
                )
                self.assertTrue(
                    torch.isfinite(torch.autograd.grad(l_lvp, pred_lvp)[0]).all().item()
                )

                # Masked infinite weight on LinearVP & VP at t=1 does not poison mean OR t.grad!
                for p_inf, exp_ga in (
                    (lin_vp, 4.74074074),
                    (AffineProbPath(scheduler=VPScheduler(0.1, 20.0)), 18.3968315),
                ):
                    a_t = torch.tensor(0.5, device=dev, requires_grad=True)
                    r_t = torch.stack((a_t, 2.0 * a_t))
                    z_inf = torch.zeros(2, 1, device=dev)
                    smp_inf = p_inf.sample(z_inf, z_inf, r_t)
                    p_ones = torch.ones(2, 1, device=dev, requires_grad=True)
                    l_inf_m = ConditionalFlowMatchingLoss(
                        prediction_type="x_1",
                        path=p_inf,
                        loss_weight="velocity_equivalent",
                    )(p_ones, smp_inf, mask=torch.tensor([True, False], device=dev))
                    self.assertTrue(torch.isfinite(l_inf_m).item())
                    ga_inf, gp_inf = torch.autograd.grad(l_inf_m, (a_t, p_ones))
                    torch.testing.assert_close(
                        ga_inf, torch.tensor(exp_ga, device=dev), rtol=1e-4, atol=1e-4
                    )
                    self.assertEqual(float(gp_inf[1, 0].item()), 0.0)

                # VPScheduler(0.1, 2000) x_0 velocity_equivalent at t=0.2 (alpha_t ~ 1e-139 << eps)
                # matches exact epsilon_to_velocity MSE oracle (~640016.0) in both FP64 and FP32!
                vp_hi = AffineProbPath(scheduler=VPScheduler(0.1, 2000.0))
                expected_vp_x0 = (0.5 * (0.1 + 0.8 * 1999.9)) ** 2
                for dt_vp in (torch.float64, torch.float32):
                    t_vp = torch.tensor([0.2], dtype=dt_vp, device=dev)
                    smp_vp = vp_hi.sample(
                        torch.zeros(1, 2, dtype=dt_vp, device=dev),
                        torch.ones(1, 2, dtype=dt_vp, device=dev),
                        t_vp,
                    )
                    x0_h = smp_vp.x_0 + 1.0
                    l_vp_x0 = ConditionalFlowMatchingLoss(
                        prediction_type="x_0",
                        path=vp_hi,
                        loss_weight="velocity_equivalent",
                    )(x0_h, smp_vp)
                    torch.testing.assert_close(
                        l_vp_x0,
                        torch.tensor(expected_vp_x0, dtype=dt_vp, device=dev),
                        rtol=1e-4,
                        atol=1.0,
                    )
                    if dt_vp == torch.float64:
                        u_ref = vp_hi.epsilon_to_velocity(x0_h, smp_vp.x_t, t_vp)
                        torch.testing.assert_close(
                            l_vp_x0,
                            F.mse_loss(u_ref, smp_vp.dx_t),
                            rtol=1e-8,
                            atol=1e-6,
                        )

                # VP(0, 20) x_0 velocity_equivalent at t=[1-2^-25, 1] -> [10, 10] AND
                # declining VP(1e10, 1.) at t=[0, 1e-10] -> [0.25, 1.0] (no cancellation!).
                vp_z20 = AffineProbPath(scheduler=VPScheduler(0.0, 20.0))
                t_z20 = torch.tensor(
                    [1.0 - 2.0**-25, 1.0], dtype=torch.float64, device=dev
                )
                smp_z20 = vp_z20.sample(
                    torch.zeros(2, 1, dtype=torch.float64, device=dev),
                    torch.ones(2, 1, dtype=torch.float64, device=dev),
                    t_z20,
                )
                l_z20 = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=vp_z20,
                    loss_weight="velocity_equivalent",
                    reduction="none",
                )(torch.ones(2, 1, dtype=torch.float64, device=dev), smp_z20)
                torch.testing.assert_close(
                    l_z20,
                    torch.tensor([10.0, 10.0], dtype=torch.float64, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                vp_dec = AffineProbPath(scheduler=VPScheduler(1e10, 1.0))
                z_dec = torch.zeros(2, 1, dtype=torch.float32, device=dev)
                smp_dec = vp_dec.sample(
                    z_dec, z_dec, torch.tensor([0.0, 1e-10], device=dev)
                )
                l_dec = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=vp_dec,
                    loss_weight="velocity_equivalent",
                    reduction="none",
                )(torch.ones_like(z_dec), smp_dec)
                torch.testing.assert_close(
                    l_dec,
                    torch.tensor([0.25, 1.0], device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # Out-of-FP32-range min_snr_gamma=1e40 works cleanly in BOTH forward & backward!
                for pt_g, exp_g in (("velocity", 0.5), ("x_0", 1.0), ("x_1", 1.0)):
                    smp_g = cond_ot.sample(
                        torch.zeros(1, 2, device=dev),
                        torch.ones(1, 2, device=dev),
                        torch.tensor([0.5], device=dev),
                    )
                    tgt_g = (
                        smp_g.dx_t
                        if pt_g == "velocity"
                        else (smp_g.x_1 if pt_g == "x_1" else smp_g.x_0)
                    )
                    l_g40 = ConditionalFlowMatchingLoss(
                        prediction_type=pt_g,
                        path=cond_ot,
                        loss_weight="min_snr",
                        min_snr_gamma=1e40,
                    )(tgt_g + 1.0, smp_g)
                    torch.testing.assert_close(
                        l_g40, torch.tensor(exp_g, device=dev), rtol=1e-6, atol=1e-6
                    )
                p_g40 = torch.tensor([[1.0], [0.0]], device=dev, requires_grad=True)
                smp_g40_2 = cond_ot.sample(
                    torch.zeros(2, 1, device=dev),
                    torch.zeros(2, 1, device=dev),
                    torch.tensor([0.5, 1.0], device=dev),
                )
                l_g40_sum = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=1e40,
                    reduction="sum",
                )(p_g40, smp_g40_2)
                g_p40 = torch.autograd.grad(l_g40_sum, p_g40)[0]
                torch.testing.assert_close(
                    g_p40,
                    torch.tensor([[2.0], [0.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # torch.func.vmap with valid float mask works on CPU & CUDA (no .item() crash!).
                vm_out = torch.func.vmap(lambda pi, mi: loss_fn(pi, smp, mask=mi))(
                    torch.stack((pred_f.detach(), pred_f.detach() * 2.0)),
                    torch.stack((fmask, fmask)),
                )
                self.assertEqual(vm_out.shape, (2,))
                self.assertTrue(torch.isfinite(vm_out).all().item())

                # NaN mask entries propagate NaN (never silently return 0.0!); negative CPU mask raises!
                # NaN and negative mask entries propagate NaN consistently across CPU, CUDA, and compile!
                smp_m2 = cond_ot.sample(
                    torch.zeros(2, 2, device=dev),
                    torch.ones(2, 2, device=dev),
                    torch.tensor([0.3, 0.7], device=dev),
                )
                l_nan_m = loss_fn(
                    smp_m2.dx_t + 2.0,
                    smp_m2,
                    mask=torch.tensor([[float("nan"), 0.0], [1.0, 1.0]], device=dev),
                )
                self.assertTrue(torch.isnan(l_nan_m).item())
                l_neg_m = loss_fn(
                    smp_m2.dx_t + 2.0,
                    smp_m2,
                    mask=torch.tensor([[-0.9, 1.0], [0.0, 1.0]], device=dev),
                )
                self.assertTrue(torch.isnan(l_neg_m).item())

                # min_snr at t=1 with NaN prediction gives exact 0 loss AND exact 0 grad!
                p_nan_end = torch.tensor(
                    [[float("nan")]], device=dev, requires_grad=True
                )
                smp_end = cond_ot.sample(
                    torch.zeros(1, 1, device=dev),
                    torch.ones(1, 1, device=dev),
                    torch.tensor([1.0], device=dev),
                )
                l_end_nan = ConditionalFlowMatchingLoss(
                    prediction_type="velocity", path=cond_ot, loss_weight="min_snr"
                )(p_nan_end, smp_end)
                self.assertEqual(float(l_end_nan.item()), 0.0)
                self.assertEqual(
                    float(torch.autograd.grad(l_end_nan, p_nan_end)[0].item()), 0.0
                )
                # Exact eps-free min_snr endpoints for extreme gamma (1e12 at t=1, 1e-12 at t=0)
                # AND LinearVP t=[0.5, 1.0] singular dx_t at zero weight -> exact 0 grad!
                l_g_big = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=1e12,
                )(
                    torch.full((1, 1), 2.0, dtype=torch.float64, device=dev),
                    cond_ot.sample(
                        torch.zeros(1, 1, dtype=torch.float64, device=dev),
                        torch.ones(1, 1, dtype=torch.float64, device=dev),
                        torch.tensor([1.0], dtype=torch.float64, device=dev),
                    ),
                )
                torch.testing.assert_close(
                    l_g_big,
                    torch.tensor(1e12, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=0.0,
                )
                l_g_small = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=cond_ot,
                    loss_weight="min_snr",
                    min_snr_gamma=1e-12,
                )(
                    torch.ones(1, 1, dtype=torch.float64, device=dev),
                    cond_ot.sample(
                        torch.zeros(1, 1, dtype=torch.float64, device=dev),
                        torch.ones(1, 1, dtype=torch.float64, device=dev),
                        torch.tensor([0.0], dtype=torch.float64, device=dev),
                    ),
                )
                torch.testing.assert_close(
                    l_g_small,
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=0.0,
                )
                p_lvp_v = torch.zeros(2, 1, device=dev, requires_grad=True)
                smp_lvp_v = lin_vp.sample(
                    torch.ones(2, 1, device=dev),
                    torch.zeros(2, 1, device=dev),
                    torch.tensor([0.5, 1.0], device=dev),
                )
                l_lvp_v = ConditionalFlowMatchingLoss(
                    prediction_type="velocity",
                    path=lin_vp,
                    loss_weight="min_snr",
                    reduction="none",
                )(p_lvp_v, smp_lvp_v)
                torch.testing.assert_close(
                    l_lvp_v,
                    torch.tensor([1.0 / 12.0, 0.0], device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                g_lvp_v = torch.autograd.grad(l_lvp_v.sum(), p_lvp_v)[0]
                self.assertTrue(torch.isfinite(g_lvp_v).all().item())
                self.assertEqual(float(g_lvp_v[1, 0].item()), 0.0)

                # Differentiable custom w(t) = t - 0.25 preserves exact dL/dt = [1, 4] at t = 0.25!
                t_diff = torch.tensor(
                    [0.25, 0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                smp_diff = PathSample(
                    x_t=torch.zeros(2, 1, device=dev, dtype=torch.float64),
                    dx_t=torch.zeros(2, 1, device=dev, dtype=torch.float64),
                    x_0=torch.zeros(2, 1, device=dev, dtype=torch.float64),
                    x_1=torch.zeros(2, 1, device=dev, dtype=torch.float64),
                    t=t_diff,
                )
                l_dw = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: tt - 0.25, reduction="sum"
                )(
                    torch.tensor([[1.0], [2.0]], device=dev, dtype=torch.float64),
                    smp_diff,
                )
                g_td = torch.autograd.grad(l_dw, t_diff)[0]
                torch.testing.assert_close(
                    g_td,
                    torch.tensor([1.0, 4.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # Mutant-killing checks:
                # (a) eps clamp active when sigma_t < eps at t = 1 -> (1 + 1/eps)^2,
                # (b) callable infinite weight on a masked row -> finite 2.0 (not NaN),
                # (c) unmasked multi-point (B, L, D) Riemannian mean averages over L!
                s_eps = cond_ot.sample(
                    x_0=torch.zeros(1, 2, dtype=torch.float64, device=dev),
                    x_1=torch.ones(1, 2, dtype=torch.float64, device=dev),
                    t=torch.ones(1, dtype=torch.float64, device=dev),
                )
                l_eps = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="velocity_equivalent",
                )(s_eps.x_1 + 1.0, s_eps)
                torch.testing.assert_close(
                    l_eps,
                    torch.tensor((1.0 + 1e5) ** 2, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=0.0,
                )
                s_cm = cond_ot.sample(
                    x_0=torch.zeros(2, 2, device=dev),
                    x_1=torch.ones(2, 2, device=dev),
                    t=torch.tensor([0.5, 1.0], device=dev),
                )
                l_cm = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: 1.0 / (1.0 - tt)
                )(s_cm.dx_t + 1.0, s_cm, mask=torch.tensor([True, False], device=dev))
                torch.testing.assert_close(
                    l_cm, torch.tensor(2.0, device=dev), rtol=0.0, atol=1e-6
                )
                x_sp_m = Sphere().projx(
                    torch.randn(3, 4, 3, dtype=torch.float64, device=dev, generator=g)
                )
                e_sp_m = Sphere().proju(
                    x_sp_m,
                    torch.randn(3, 4, 3, dtype=torch.float64, device=dev, generator=g),
                )
                s_sp_m = PathSample(
                    x_t=x_sp_m,
                    dx_t=torch.zeros_like(x_sp_m),
                    x_0=x_sp_m,
                    x_1=x_sp_m,
                    t=torch.full((3,), 0.5, dtype=torch.float64, device=dev),
                )
                l_sp_m = ConditionalFlowMatchingLoss(
                    manifold=Sphere(), reduction="none"
                )(e_sp_m, s_sp_m)
                torch.testing.assert_close(
                    l_sp_m, (e_sp_m * e_sp_m).sum(-1).mean(-1), rtol=0.0, atol=1e-12
                )

                # 5. Half-precision & autocast stability: float16 inputs accumulate AND return
                #    float32 so losses > 65504 (residual=300 -> 90000, velocity_equivalent at
                #    t=0.999 -> 262144) stay exact and finite instead of overflowing to inf!
                x_fp16 = torch.zeros(4, 3, device=dev, dtype=torch.float16)
                s_fp16 = cond_ot.sample(
                    x_0=x_fp16,
                    x_1=x_fp16 + 1.0,
                    t=torch.full((4,), 0.5, device=dev, dtype=torch.float16),
                )
                l_fp16_big = ConditionalFlowMatchingLoss()(s_fp16.dx_t + 300.0, s_fp16)
                self.assertEqual(l_fp16_big.dtype, torch.float32)
                torch.testing.assert_close(
                    l_fp16_big,
                    torch.tensor(90000.0, device=dev, dtype=torch.float32),
                    rtol=1e-3,
                    atol=64.0,
                )
                s_fp16_ve = cond_ot.sample(
                    x_0=x_fp16[:2],
                    x_1=x_fp16[:2] + 1.0,
                    t=torch.tensor([0.5, 0.999], device=dev, dtype=torch.float16),
                )
                l_fp16_ve = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="velocity_equivalent",
                    reduction="none",
                )(s_fp16_ve.x_1 + 0.5, s_fp16_ve)
                self.assertEqual(l_fp16_ve.dtype, torch.float32)
                self.assertTrue(torch.isfinite(l_fp16_ve).all().item())
                self.assertGreater(float(l_fp16_ve[1].item()), 65504.0)

                ac_dtype = torch.float16 if dev == "cuda" else torch.bfloat16
                p_half = torch.full((4, 3), 300.0, device=dev, dtype=ac_dtype)
                s_half = cond_ot.sample(
                    x_0=torch.zeros(4, 3, device=dev, dtype=ac_dtype),
                    x_1=torch.ones(4, 3, device=dev, dtype=ac_dtype),
                    t=t.to(dtype=ac_dtype),
                )
                with torch.autocast(device_type=dev, dtype=ac_dtype):
                    l_ac = ConditionalFlowMatchingLoss(
                        path=cond_ot, loss_weight="min_snr"
                    )(p_half, s_half)
                self.assertEqual(l_ac.dtype, torch.float32)
                self.assertTrue(torch.isfinite(l_ac).item())

                # 6. torch.compile(..., fullgraph=True) + dynamic=True + zero CUDA syncs!
                l_comp_euc = ConditionalFlowMatchingLoss(
                    prediction_type="x_1",
                    path=cond_ot,
                    loss_weight="velocity_equivalent",
                )
                l_comp_riem = ConditionalFlowMatchingLoss(
                    manifold=ProductManifold((SO3(), 9), (PoincareBall(c=2.0), 3))
                )
                pred_ok = torch.randn(4, 3, device=dev, generator=g)
                r0 = l_comp_riem.manifold.projx(  # type: ignore[union-attr]
                    torch.randn(4, 12, device=dev, generator=g) * 0.2
                )
                r1 = l_comp_riem.manifold.projx(  # type: ignore[union-attr]
                    torch.randn(4, 12, device=dev, generator=g) * 0.2
                )
                smp_r = GeodesicProbPath(CondOTScheduler(), l_comp_riem.manifold).sample(  # type: ignore[arg-type]
                    r0, r1, t
                )
                try:
                    c_euc = torch.compile(
                        lambda p, a, b, tt: l_comp_euc(
                            p, cond_ot.sample(x_0=a, x_1=b, t=tt)
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                        dynamic=True,
                    )
                    torch.testing.assert_close(
                        c_euc(pred_ok, x0, x1, t),
                        l_comp_euc(pred_ok, smp),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    c_riem = torch.compile(
                        lambda p, x_t, dx_t, tt: l_comp_riem(
                            p, PathSample(x_t=x_t, dx_t=dx_t, x_0=r0, x_1=r1, t=tt)
                        ),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    torch.testing.assert_close(
                        c_riem(smp_r.dx_t * 0.5, smp_r.x_t, smp_r.dx_t, smp_r.t),
                        l_comp_riem(smp_r.dx_t * 0.5, smp_r),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                finally:
                    torch._dynamo.reset()

                if dev == "cuda":
                    _ = l_comp_euc(pred_ok, smp)
                    _ = l_comp_riem(smp_r.dx_t * 0.5, smp_r)
                    torch.cuda.synchronize()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        _ = l_comp_euc(pred_ok, smp)
                        _ = l_comp_riem(smp_r.dx_t * 0.5, smp_r)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")

    def test_validation_errors(self) -> None:
        cond_ot = CondOTProbPath()
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(reduction=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(reduction="median")
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(prediction_type=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(prediction_type="score")
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(path="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(manifold="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(prediction_type="x_1", manifold=Sphere())
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(loss_weight="unknown")
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(loss_weight=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(
                prediction_type="x_1", loss_weight="velocity_equivalent"
            )
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(loss_weight="min_snr")
        for bad_f in (True, "1.0"):
            with self.assertRaises(TypeError):
                ConditionalFlowMatchingLoss(min_snr_gamma=bad_f)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                ConditionalFlowMatchingLoss(eps=bad_f)  # type: ignore[arg-type]
        for bad_v in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ConditionalFlowMatchingLoss(min_snr_gamma=bad_v)
            with self.assertRaises(ValueError):
                ConditionalFlowMatchingLoss(eps=bad_v)

        loss_fn = ConditionalFlowMatchingLoss()
        smp = cond_ot.sample(
            torch.zeros(2, 3), torch.ones(2, 3), torch.tensor([0.2, 0.8])
        )
        with self.assertRaises(TypeError):
            loss_fn("bad", smp)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            loss_fn(torch.zeros(2, 3), "bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            loss_fn(torch.zeros(2, 3, dtype=torch.int64), smp)
        with self.assertRaises(TypeError):
            loss_fn(torch.zeros(2, 3, dtype=torch.complex64), smp)
        with self.assertRaises(ValueError):
            loss_fn(torch.tensor(0.0), smp)
        with self.assertRaises(ValueError):
            loss_fn(torch.zeros(2, 4), smp)
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(manifold=SO3())(torch.zeros(2, 3), smp)
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(manifold=ProductManifold((Euclidean(), 4)))(
                torch.zeros(2, 3), smp
            )
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(manifold=Euclidean())(
                torch.zeros(2),
                PathSample(
                    x_t=torch.zeros(2),
                    dx_t=torch.zeros(2),
                    x_0=torch.zeros(2),
                    x_1=torch.zeros(2),
                    t=torch.tensor([0.2, 0.8]),
                ),
            )
        with self.assertRaises(TypeError):
            loss_fn(torch.zeros(2, 3), smp, mask="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            loss_fn(torch.zeros(2, 3), smp, mask=torch.ones(2, 4))
        with self.assertRaises(ValueError):
            loss_fn(torch.zeros(2, 3), smp, mask=torch.ones(2, 2, 3))
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(manifold=Sphere())(
                torch.zeros(2, 3), smp, mask=torch.ones(2, 3)
            )
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(loss_weight=lambda tt: torch.ones(2, 2))(
                torch.zeros(2, 3), smp
            )
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(loss_weight=lambda tt: 1.0)(  # type: ignore[arg-type,return-value]
                torch.zeros(2, 3), smp
            )
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(loss_weight=lambda tt: tt)(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 3),
                    dx_t=torch.zeros(2, 3),
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t=torch.zeros(2, 2),
                ),
            )
        # Huge int overflow, non-Tensor/complex target/t/mask/weight, bad x_t, and device mismatches!
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(min_snr_gamma=10**400)
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(loss_weight=lambda tt: tt)(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 3),
                    dx_t=torch.zeros(2, 3),
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t="bad",  # type: ignore[arg-type]
                ),
            )
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(loss_weight=lambda tt: tt)(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 3),
                    dx_t=torch.zeros(2, 3),
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t=torch.zeros(2, dtype=torch.complex64),
                ),
            )
        with self.assertRaises(TypeError):
            ConditionalFlowMatchingLoss(
                loss_weight=lambda tt: tt.to(dtype=torch.complex64)
            )(torch.zeros(2, 3), smp)
        with self.assertRaises(TypeError):
            loss_fn(
                torch.zeros(2, 3),
                smp,
                mask=torch.ones(2, 3, dtype=torch.complex64),
            )
        with self.assertRaises(TypeError):
            loss_fn(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 3),
                    dx_t="bad",  # type: ignore[arg-type]
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t=torch.zeros(2),
                ),
            )
        with self.assertRaises(TypeError):
            loss_fn(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 3),
                    dx_t=torch.zeros(2, 3, dtype=torch.complex64),
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t=torch.zeros(2),
                ),
            )
        with self.assertRaises(ValueError):
            ConditionalFlowMatchingLoss(manifold=Sphere())(
                torch.zeros(2, 3),
                PathSample(
                    x_t=torch.zeros(2, 4),
                    dx_t=torch.zeros(2, 3),
                    x_0=torch.zeros(2, 3),
                    x_1=torch.zeros(2, 3),
                    t=torch.zeros(2),
                ),
            )
        if torch.cuda.is_available():
            smp_cu = cond_ot.sample(
                torch.zeros(2, 3, device="cuda"),
                torch.ones(2, 3, device="cuda"),
                torch.tensor([0.2, 0.8], device="cuda"),
            )
            with self.assertRaises(ValueError):
                loss_fn(torch.zeros(2, 3), smp_cu)
            with self.assertRaises(ValueError):
                loss_fn(
                    torch.zeros(2, 3),
                    smp,
                    mask=torch.ones(2, 3, device="cuda"),
                )
            with self.assertRaises(ValueError):
                ConditionalFlowMatchingLoss(loss_weight=lambda tt: tt)(
                    torch.zeros(2, 3),
                    PathSample(
                        x_t=torch.zeros(2, 3),
                        dx_t=torch.zeros(2, 3),
                        x_0=torch.zeros(2, 3),
                        x_1=torch.zeros(2, 3),
                        t=torch.tensor([0.2, 0.8], device="cuda"),
                    ),
                )
            with self.assertRaises(ValueError):
                ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: tt.to(device="cuda")
                )(torch.zeros(2, 3), smp)
            with self.assertRaises(ValueError):
                ConditionalFlowMatchingLoss(manifold=Sphere())(
                    torch.zeros(2, 3),
                    PathSample(
                        x_t=torch.zeros(2, 3, device="cuda"),
                        dx_t=torch.zeros(2, 3),
                        x_0=torch.zeros(2, 3),
                        x_1=torch.zeros(2, 3),
                        t=torch.zeros(2),
                    ),
                )

    def test_public_edge_shapes_reductions_and_weighted_mean_parity(self) -> None:
        cond_ot = CondOTProbPath()
        for dev in self._devices():
            with self.subTest(device=dev):
                t = torch.tensor([0.2, 0.5, 0.8], device=dev)
                # 1. Weighted unmasked reduction="mean" equals reduction="none".mean() for B > 1
                #    (catches .mean() -> .sum() mutant on the general weighted path!).
                smp3 = cond_ot.sample(
                    torch.zeros(3, 2, device=dev),
                    torch.ones(3, 2, device=dev),
                    t,
                )
                pred3 = smp3.dx_t + torch.tensor(
                    [[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]], device=dev
                )
                l_w_none = ConditionalFlowMatchingLoss(
                    path=cond_ot, loss_weight="min_snr", reduction="none"
                )(pred3, smp3)
                l_w_mean = ConditionalFlowMatchingLoss(
                    path=cond_ot, loss_weight="min_snr", reduction="mean"
                )(pred3, smp3)
                l_w_sum = ConditionalFlowMatchingLoss(
                    path=cond_ot, loss_weight="min_snr", reduction="sum"
                )(pred3, smp3)
                torch.testing.assert_close(
                    l_w_mean, l_w_none.mean(), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    l_w_sum, l_w_none.sum(), rtol=1e-6, atol=1e-6
                )

                # 2. 1-D (B,) uniform/weighted/masked Euclidean & (B, 0) empty-event reductions!
                s1d = cond_ot.sample(
                    torch.zeros(3, device=dev), torch.ones(3, device=dev), t
                )
                p1d = torch.tensor([2.0, 3.0, 4.0], device=dev)
                torch.testing.assert_close(
                    ConditionalFlowMatchingLoss(reduction="sum")(p1d, s1d),
                    (p1d - s1d.dx_t).square().sum(),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    ConditionalFlowMatchingLoss(reduction="none")(p1d, s1d),
                    (p1d - s1d.dx_t).square(),
                    rtol=1e-6,
                    atol=1e-6,
                )
                l_1d_w = ConditionalFlowMatchingLoss(
                    path=cond_ot, loss_weight="min_snr", reduction="none"
                )(p1d, s1d)
                self.assertEqual(l_1d_w.shape, (3,))
                l_1d_m = ConditionalFlowMatchingLoss(reduction="mean")(
                    p1d, s1d, mask=torch.tensor([1.0, 0.0, 1.0], device=dev)
                )
                torch.testing.assert_close(
                    l_1d_m,
                    ((p1d[[0, 2]] - s1d.dx_t[[0, 2]]).square()).mean(),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Empty-event (3, 0) across uniform none/sum AND weighted!
                s_e0 = PathSample(
                    x_t=torch.empty(3, 0, device=dev),
                    dx_t=torch.empty(3, 0, device=dev),
                    x_0=torch.empty(3, 0, device=dev),
                    x_1=torch.empty(3, 0, device=dev),
                    t=t.unsqueeze(
                        -1
                    ),  # also exercises (B, 1) time shape with weighting!
                )
                p_e0 = torch.empty(3, 0, device=dev)
                self.assertEqual(
                    ConditionalFlowMatchingLoss(reduction="none")(p_e0, s_e0).shape,
                    (3,),
                )
                self.assertEqual(
                    float(
                        ConditionalFlowMatchingLoss(reduction="sum")(p_e0, s_e0).item()
                    ),
                    0.0,
                )
                self.assertEqual(
                    float(
                        ConditionalFlowMatchingLoss(
                            path=cond_ot, loss_weight="min_snr", reduction="mean"
                        )(p_e0, s_e0).item()
                    ),
                    0.0,
                )

                # 3. Riemannian (B, 0, 3) empty spatial axis & (B, 3) with 1-D (B,) mask!
                sp = Sphere()
                s_r0 = PathSample(
                    x_t=torch.empty(3, 0, 3, device=dev),
                    dx_t=torch.empty(3, 0, 3, device=dev),
                    x_0=torch.empty(3, 0, 3, device=dev),
                    x_1=torch.empty(3, 0, 3, device=dev),
                    t=t.unsqueeze(-1),
                )
                self.assertEqual(
                    float(
                        ConditionalFlowMatchingLoss(manifold=sp)(
                            torch.empty(3, 0, 3, device=dev), s_r0
                        ).item()
                    ),
                    0.0,
                )
                x_sp = sp.projx(
                    torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=dev)
                )
                s_sp2 = PathSample(
                    x_t=x_sp,
                    dx_t=torch.zeros_like(x_sp),
                    x_0=x_sp,
                    x_1=x_sp,
                    t=torch.tensor([[0.3], [0.7]], device=dev),
                )
                l_rm1d = ConditionalFlowMatchingLoss(
                    manifold=sp, loss_weight=lambda tt: 2.0 * tt, reduction="mean"
                )(
                    torch.tensor([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0]], device=dev),
                    s_sp2,
                    mask=torch.tensor([1.0, 0.0], device=dev),
                )
                torch.testing.assert_close(
                    l_rm1d, torch.tensor(4.0 * 0.6, device=dev), rtol=1e-6, atol=1e-6
                )
                # Empty B=0 Riemannian with mask exercises manifold empty-batch mask branch!
                s_re = PathSample(
                    x_t=torch.empty(0, 3, device=dev),
                    dx_t=torch.empty(0, 3, device=dev),
                    x_0=torch.empty(0, 3, device=dev),
                    x_1=torch.empty(0, 3, device=dev),
                    t=torch.empty(0, device=dev),
                )
                self.assertEqual(
                    float(
                        ConditionalFlowMatchingLoss(manifold=sp)(
                            torch.empty(0, 3, device=dev),
                            s_re,
                            mask=torch.empty(0, device=dev),
                        ).item()
                    ),
                    0.0,
                )

                # 4. Extreme-scale float masks (1e38, 1e-40, float64 +/-1e-100) stay
                #    strictly scale-invariant across Euclidean (1-D/2-D), Riemannian,
                #    and differentiable masks, and complex x_t raises TypeError!
                z4 = torch.zeros(1, 4, device=dev)
                smp4 = PathSample(
                    x_t=z4,
                    dx_t=z4,
                    x_0=z4,
                    x_1=z4,
                    t=torch.tensor([0.5], device=dev),
                )
                p4_base = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=dev)
                cfm_none = ConditionalFlowMatchingLoss(reduction="none")
                for mval, mdt in (
                    (1e38, torch.float32),
                    (1e-40, torch.float32),
                    (1e-100, torch.float64),
                ):
                    p4 = p4_base.clone().requires_grad_(True)
                    l4 = cfm_none(
                        p4, smp4, mask=torch.full((1, 4), mval, dtype=mdt, device=dev)
                    )
                    g4 = torch.autograd.grad(l4.sum(), p4)[0]
                    torch.testing.assert_close(
                        l4, torch.tensor([7.5], device=dev), rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        g4,
                        torch.tensor([[0.5, 1.0, 1.5, 2.0]], device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                # 1-D (B,) tiny float64 positive & negative masks validated in source precision!
                l_1d_pos = cfm_none(
                    p4_base,
                    smp4,
                    mask=torch.tensor([1e-100], dtype=torch.float64, device=dev),
                )
                torch.testing.assert_close(
                    l_1d_pos, torch.tensor([7.5], device=dev), rtol=1e-5, atol=1e-5
                )
                for neg_shape in ((1,), (1, 4)):
                    l_neg_tiny = cfm_none(
                        p4_base,
                        smp4,
                        mask=torch.full(
                            neg_shape, -1e-100, dtype=torch.float64, device=dev
                        ),
                    )
                    self.assertTrue(torch.isnan(l_neg_tiny).all().item())
                # Riemannian extreme-scale float mask invariance (PoincareBall)!
                pb_m = PoincareBall()
                x_pbm = pb_m.projx(
                    torch.tensor([[[0.1, 0.2], [0.2, -0.1]]], device=dev)
                )
                s_pbm = PathSample(
                    x_t=x_pbm,
                    dx_t=torch.zeros_like(x_pbm),
                    x_0=x_pbm,
                    x_1=x_pbm,
                    t=torch.tensor([0.5], device=dev),
                )
                p_pbm = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]], device=dev)
                cfm_pbm = ConditionalFlowMatchingLoss(manifold=pb_m, reduction="none")
                ref_pbm = cfm_pbm(p_pbm, s_pbm, mask=torch.ones(1, 2, device=dev))
                for mval, mdt in (
                    (1e38, torch.float32),
                    (1e-40, torch.float32),
                    (1e-100, torch.float64),
                ):
                    p_var = p_pbm.clone().requires_grad_(True)
                    l_pbm = cfm_pbm(
                        p_var,
                        s_pbm,
                        mask=torch.full((1, 2), mval, dtype=mdt, device=dev),
                    )
                    g_pbm = torch.autograd.grad(l_pbm.sum(), p_var)[0]
                    torch.testing.assert_close(l_pbm, ref_pbm, rtol=1e-5, atol=1e-5)
                    self.assertTrue(torch.isfinite(g_pbm).all().item())
                # Differentiable float mask gradcheck (pred, mask) & (B, 0) float mask!
                p_gm = torch.tensor(
                    [[1.0, 2.0, 3.0]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                m_gm = torch.tensor(
                    [[0.5, 2.0, 1.5]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                s_gm = PathSample(
                    x_t=torch.zeros_like(p_gm),
                    dx_t=torch.zeros_like(p_gm),
                    x_0=torch.zeros_like(p_gm),
                    x_1=torch.zeros_like(p_gm),
                    t=torch.tensor([0.5], dtype=torch.float64, device=dev),
                )
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda pp, mm: ConditionalFlowMatchingLoss()(pp, s_gm, mask=mm),
                        (p_gm, m_gm),
                    )
                )
                # Narrow mask normalized in promote(source, acc_dtype): FP32 [2^-80, 2^80]
                # with FP64 pred [2^80, 0] preserves loss=1.0 & exact grads; FP16 [2^-24, 65504]
                # with FP32 pred [2^20, 0] preserves ~1.00048852!
                x_n64 = torch.zeros(1, 2, dtype=torch.float64, device=dev)
                s_n64 = cond_ot.sample(
                    x_n64, x_n64, torch.tensor([0.5], dtype=torch.float64, device=dev)
                )
                a_n64 = torch.tensor(
                    [[2.0**80, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                m_n32 = torch.tensor(
                    [[2.0**-80, 2.0**80]],
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                l_n64 = ConditionalFlowMatchingLoss()(a_n64, s_n64, mask=m_n32)
                ga_n, gm_n = torch.autograd.grad(l_n64, (a_n64, m_n32))
                torch.testing.assert_close(
                    l_n64,
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                torch.testing.assert_close(
                    ga_n[0, 0],
                    torch.tensor(2.0**-79, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    gm_n[0, 0],
                    torch.tensor(2.0**80, dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=0.0,
                )
                x_n32 = torch.zeros(1, 2, dtype=torch.float32, device=dev)
                s_n32 = cond_ot.sample(
                    x_n32, x_n32, torch.tensor([0.5], dtype=torch.float32, device=dev)
                )
                l_n16 = ConditionalFlowMatchingLoss()(
                    torch.tensor([[2.0**20, 0.0]], dtype=torch.float32, device=dev),
                    s_n32,
                    mask=torch.tensor(
                        [[2.0**-24, 65504.0]], dtype=torch.float16, device=dev
                    ),
                )
                torch.testing.assert_close(
                    l_n16,
                    torch.tensor(1.00048852, dtype=torch.float32, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )
                # 1-D (B,) scalar event differentiable mask retains autograd connection (grad=[0, 0])!
                x_1d_g = torch.zeros(2, device=dev)
                s_1d_g = cond_ot.sample(
                    x_1d_g, x_1d_g, torch.tensor([0.5, 0.25], device=dev)
                )
                a_1d_g = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
                m_1d_g = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                l_1d_g = ConditionalFlowMatchingLoss()(a_1d_g, s_1d_g, mask=m_1d_g)
                ga_1d, gm_1d = torch.autograd.grad(l_1d_g, (a_1d_g, m_1d_g))
                torch.testing.assert_close(
                    l_1d_g, torch.tensor(6.5, device=dev), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    ga_1d, torch.tensor([2.0, 3.0], device=dev), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    gm_1d, torch.tensor([0.0, 0.0], device=dev), rtol=0.0, atol=0.0
                )
                # Unequal FP16 masks: [[2^-10, 32768]] loss=2.0 & [[1, 32768]] finite dm!
                p_u16 = torch.tensor([[8192.0, 0.0]], device=dev, requires_grad=True)
                m_u16 = torch.tensor(
                    [[2.0**-10, 32768.0]],
                    dtype=torch.float16,
                    device=dev,
                    requires_grad=True,
                )
                l_u16 = ConditionalFlowMatchingLoss()(p_u16, s_n32, mask=m_u16)
                gp_u16, gm_u16 = torch.autograd.grad(l_u16, (p_u16, m_u16))
                torch.testing.assert_close(
                    l_u16, torch.tensor(2.0, device=dev), rtol=1e-4, atol=1e-4
                )
                torch.testing.assert_close(
                    gp_u16[0, 0],
                    torch.tensor(0.00048828125, device=dev),
                    rtol=1e-4,
                    atol=0.0,
                )
                self.assertTrue(torch.isfinite(gm_u16).all().item())
                p_g16 = torch.tensor([[512.0, 0.0]], device=dev, requires_grad=True)
                m_g16 = torch.tensor(
                    [[1.0, 32768.0]],
                    dtype=torch.float16,
                    device=dev,
                    requires_grad=True,
                )
                l_g16 = ConditionalFlowMatchingLoss()(p_g16, s_n32, mask=m_g16)
                gm_g16 = torch.autograd.grad(l_g16, m_g16)[0]
                torch.testing.assert_close(
                    gm_g16[0, 0],
                    torch.tensor(8.0, dtype=torch.float16, device=dev),
                    rtol=1e-2,
                    atol=1e-2,
                )
                # Same-dtype wide dynamic-range masks stay unscaled: FP32 p=[[2^60, 0]],
                # m=[[2^-80, 2^80]] -> loss=2^-40, dm0=2^40; FP64 p=[[2^500, 0]],
                # m=[[2^-550, 2^550]] -> loss=2^-100, dm0=2^450!
                for dt_dr, p_exp, m_lo_exp, m_hi_exp in (
                    (torch.float32, 60, -80, 80),
                    (torch.float64, 500, -550, 550),
                ):
                    z_dr = torch.zeros(1, 2, dtype=dt_dr, device=dev)
                    s_dr = cond_ot.sample(
                        z_dr, z_dr, torch.tensor([0.5], dtype=dt_dr, device=dev)
                    )
                    p_dr = torch.tensor(
                        [[2.0**p_exp, 0.0]],
                        dtype=dt_dr,
                        device=dev,
                        requires_grad=True,
                    )
                    m_dr = torch.tensor(
                        [[2.0**m_lo_exp, 2.0**m_hi_exp]],
                        dtype=dt_dr,
                        device=dev,
                        requires_grad=True,
                    )
                    l_dr = ConditionalFlowMatchingLoss()(p_dr, s_dr, mask=m_dr)
                    gp_dr, gm_dr = torch.autograd.grad(l_dr, (p_dr, m_dr))
                    torch.testing.assert_close(
                        l_dr,
                        torch.tensor(
                            2.0 ** (2 * p_exp + m_lo_exp - m_hi_exp),
                            dtype=dt_dr,
                            device=dev,
                        ),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    torch.testing.assert_close(
                        gm_dr[0, 0],
                        torch.tensor(
                            2.0 ** (2 * p_exp - m_hi_exp), dtype=dt_dr, device=dev
                        ),
                        rtol=1e-5,
                        atol=0.0,
                    )
                    self.assertTrue(torch.isfinite(gp_dr).all().item())
                # Unsigned integer masks (uint16/uint32/uint64 where supported) convert cleanly!
                for u_name in ("uint16", "uint32", "uint64"):
                    u_dt = getattr(torch, u_name, None)
                    if u_dt is not None:
                        l_u = ConditionalFlowMatchingLoss()(
                            torch.tensor([[2.0, 3.0]], device=dev),
                            s_n32,
                            mask=torch.tensor([[1, 2]], dtype=u_dt, device=dev),
                        )
                        torch.testing.assert_close(
                            l_u,
                            torch.tensor(22.0 / 3.0, device=dev),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                # Custom callable loss_weight receives t verbatim (preserving both
                # callables with interior poles like 1/(t - 0.5) and batch-level
                # scalar callables like a * t.sum()), AND extreme FP32 masks
                # ([1e38, 1.0] * residual^2 and [[2^-26, 2^127]] with 2^61 or NaN)
                # stay exact in float64 accumulation!
                u_cw = torch.tensor([0.25, 0.75], device=dev, requires_grad=True)
                s_cw = torch.tensor(1.0, device=dev, requires_grad=True)
                z_cw = torch.zeros(2, 1, device=dev)
                smp_cw = PathSample(x_t=z_cw, dx_t=z_cw, x_0=z_cw, x_1=z_cw, t=u_cw)
                p_cw = torch.tensor([[2.0], [1.0]], device=dev, requires_grad=True)
                l_pole = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: s_cw / (tt - 0.5), reduction="sum"
                )(p_cw, smp_cw, mask=torch.tensor([0.0, 1.0], device=dev))
                gs_pole = torch.autograd.grad(l_pole, s_cw)[0]
                torch.testing.assert_close(
                    l_pole, torch.tensor(4.0, device=dev), rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    gs_pole, torch.tensor(4.0, device=dev), rtol=1e-5, atol=1e-5
                )
                l_sc = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: s_cw * tt.sum(), reduction="sum"
                )(p_cw, smp_cw, mask=torch.tensor([0.0, 1.0], device=dev))
                gp_sc = torch.autograd.grad(l_sc, p_cw)[0]
                torch.testing.assert_close(
                    l_sc, torch.tensor(1.0, device=dev), rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    gp_sc,
                    torch.tensor([[0.0], [2.0]], device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # [1e38, 1.0] * residual^2=4 (would overflow FP32 4e38) stays exact 2.5!
                l_prod_ovf = ConditionalFlowMatchingLoss()(
                    torch.tensor([[2.0], [1.0]], device=dev),
                    smp_cw,
                    mask=torch.tensor([1e38, 1.0], device=dev),
                )
                torch.testing.assert_close(
                    l_prod_ovf, torch.tensor(2.5, device=dev), rtol=1e-5, atol=1e-5
                )
                # [[2^-26, 2^127]] with p=[[2^61, 0]] -> loss=2^-31, dm0=0.03125; with NaN -> NaN!
                p_ext = torch.tensor([[2.0**61, 0.0]], device=dev, requires_grad=True)
                m_ext = torch.tensor(
                    [[2.0**-26, 2.0**127]], device=dev, requires_grad=True
                )
                l_ext = ConditionalFlowMatchingLoss()(p_ext, s_n32, mask=m_ext)
                gm_ext = torch.autograd.grad(l_ext, m_ext)[0]
                torch.testing.assert_close(
                    l_ext, torch.tensor(2.0**-31, device=dev), rtol=1e-5, atol=0.0
                )
                torch.testing.assert_close(
                    gm_ext[0, 0], torch.tensor(0.03125, device=dev), rtol=1e-5, atol=0.0
                )
                l_ext_nan = ConditionalFlowMatchingLoss()(
                    torch.tensor([[float("nan"), 0.0]], device=dev),
                    s_n32,
                    mask=torch.tensor([[2.0**-26, 2.0**127]], device=dev),
                )
                self.assertTrue(torch.isnan(l_ext_nan).item())
                # FP64 extreme overflow row m=[[2^-80, 2^1023]] scales minimally (~2x),
                # preserving p=[[2^505, 0]] loss=2^-93 & dm0=2^-13 AND NaN propagation!
                p_f64_ov = torch.tensor(
                    [[2.0**505, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                m_f64_ov = torch.tensor(
                    [[2.0**-80, 2.0**1023]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                l_f64_ov = ConditionalFlowMatchingLoss()(p_f64_ov, s_n64, mask=m_f64_ov)
                gm_f64_ov = torch.autograd.grad(l_f64_ov, m_f64_ov)[0]
                torch.testing.assert_close(
                    l_f64_ov,
                    torch.tensor(2.0**-93, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    gm_f64_ov[0, 0],
                    torch.tensor(2.0**-13, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                l_f64_nan = ConditionalFlowMatchingLoss()(
                    torch.tensor(
                        [[float("nan"), 0.0]], dtype=torch.float64, device=dev
                    ),
                    s_n64,
                    mask=torch.tensor(
                        [[2.0**-55, 2.0**1023]], dtype=torch.float64, device=dev
                    ),
                )
                self.assertTrue(torch.isnan(l_f64_nan).item())
                # 1-D tiny scalar mask yields exact 0.0 gradient (not rounding noise)!
                m_tiny1d = torch.full(
                    (5,), 10.0 ** (-60.0 / 3.1), device=dev, requires_grad=True
                )
                p_tiny1d = torch.tensor([1.1, 0.7, 1.3, 2.2, 1.14], device=dev)
                z_tiny1d = torch.zeros_like(p_tiny1d)
                s_tiny1d = PathSample(
                    x_t=z_tiny1d,
                    dx_t=z_tiny1d,
                    x_0=z_tiny1d,
                    x_1=z_tiny1d,
                    t=torch.full((5,), 0.5, device=dev),
                )
                l_tiny1d = ConditionalFlowMatchingLoss()(
                    p_tiny1d, s_tiny1d, mask=m_tiny1d
                )
                gm_tiny1d = torch.autograd.grad(l_tiny1d, m_tiny1d)[0]
                self.assertEqual(float(gm_tiny1d.abs().max().item()), 0.0)

                # nn.Module scheduler inside path is registered & loss_weight can be
                # reassigned from nn.Module back to plain str/callable without TypeError!
                class _ModSched(CondOTScheduler, nn.Module):
                    def __init__(self) -> None:
                        nn.Module.__init__(self)
                        self.scale = nn.Parameter(torch.tensor(1.0))

                class _ModWeight(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.w = nn.Parameter(torch.tensor(2.0))

                    def forward(self, t: Tensor) -> Tensor:
                        return self.w * torch.ones_like(t)

                ms = _ModSched()
                mw = _ModWeight()
                loss_mod = ConditionalFlowMatchingLoss(
                    path=AffineProbPath(scheduler=ms), loss_weight=mw
                ).to(dev)
                self.assertEqual(ms.scale.device.type, dev)
                self.assertIn(ms.scale, list(loss_mod.parameters()))
                # Replacing loss.path.scheduler after construction syncs parameters & state_dict!
                ms2 = _ModSched()
                with torch.no_grad():
                    ms2.scale.fill_(3.5)
                assert loss_mod.path is not None
                loss_mod.path.scheduler = ms2
                self.assertIn(ms2.scale, list(loss_mod.parameters()))
                self.assertNotIn(ms.scale, list(loss_mod.parameters()))
                self.assertEqual(
                    float(loss_mod.state_dict()["_scheduler_module.scale"].item()), 3.5
                )
                # Direct & parent (nn.Sequential) load_state_dict immediately after
                # mutating loss.path.scheduler loads into the NEW scheduler (never stale)!
                ms_old = _ModSched()
                ms_new = _ModSched()
                ms_src = _ModSched()
                with torch.no_grad():
                    ms_old.scale.fill_(1.0)
                    ms_new.scale.fill_(2.0)
                    ms_src.scale.fill_(4.0)
                dst_direct = ConditionalFlowMatchingLoss(
                    path=AffineProbPath(scheduler=ms_old)
                ).to(dev)
                sd_src = (
                    ConditionalFlowMatchingLoss(path=AffineProbPath(scheduler=ms_src))
                    .to(dev)
                    .state_dict()
                )
                assert dst_direct.path is not None
                dst_direct.path.scheduler = ms_new.to(dev)
                dst_direct.load_state_dict(sd_src, strict=True)
                self.assertEqual(float(ms_old.scale.item()), 1.0)
                self.assertEqual(float(ms_new.scale.item()), 4.0)

                ms_old2 = _ModSched()
                ms_new2 = _ModSched()
                with torch.no_grad():
                    ms_old2.scale.fill_(1.0)
                    ms_new2.scale.fill_(2.0)
                dst_child = ConditionalFlowMatchingLoss(
                    path=AffineProbPath(scheduler=ms_old2)
                ).to(dev)
                parent_dst = nn.Sequential(dst_child)
                parent_src = nn.Sequential(
                    ConditionalFlowMatchingLoss(
                        path=AffineProbPath(scheduler=ms_src)
                    ).to(dev)
                )
                assert dst_child.path is not None
                dst_child.path.scheduler = ms_new2.to(dev)
                parent_dst.load_state_dict(parent_src.state_dict(), strict=True)
                self.assertEqual(float(ms_old2.scale.item()), 1.0)
                self.assertEqual(float(ms_new2.scale.item()), 4.0)

                # Already-infinite sq (p=2^80 in FP32) with wide mask keeps +inf (never NaN)!
                l_inf_sq = ConditionalFlowMatchingLoss()(
                    torch.tensor([[2.0**80, 0.0]], device=dev),
                    s_n32,
                    mask=torch.tensor([[2.0**-80, 2.0**80]], device=dev),
                )
                self.assertTrue(torch.isposinf(l_inf_sq).item())
                loss_mod.loss_weight = "uniform"
                self.assertEqual(loss_mod.loss_weight, "uniform")
                loss_mod.path = None
                self.assertIsNone(loss_mod._scheduler_module)

                # Float and integer 0/1 masks stay bitwise equal to bool masks (loss & grad)!
                g_par = torch.Generator(device=dev).manual_seed(7)
                p_par = torch.randn(4, 6, device=dev, generator=g_par)
                tg_par = torch.randn(4, 6, device=dev, generator=g_par)
                s_par = PathSample(
                    x_t=tg_par,
                    dx_t=tg_par,
                    x_0=tg_par,
                    x_1=tg_par,
                    t=torch.full((4,), 0.5, device=dev),
                )
                m_par = torch.rand(4, 6, device=dev, generator=g_par) > 0.4
                m_par[1] = False
                outs_par = []
                for m_dt in (torch.bool, torch.float32, torch.float16, torch.int64):
                    pv_par = p_par.clone().requires_grad_(True)
                    l_par = ConditionalFlowMatchingLoss()(
                        pv_par, s_par, mask=m_par.to(m_dt)
                    )
                    outs_par.append(
                        (l_par.detach(), torch.autograd.grad(l_par, pv_par)[0])
                    )
                for l_o, g_o in outs_par[1:]:
                    self.assertTrue(torch.equal(l_o, outs_par[0][0]))
                    self.assertTrue(torch.equal(g_o, outs_par[0][1]))
                # Differentiable masks: all-zero row & zero 1-D entry get exact zero grad!
                z_zr = torch.zeros(2, 2, device=dev)
                m_zr = torch.tensor(
                    [[0.5, 2.0], [0.0, 0.0]], device=dev, requires_grad=True
                )
                l_zr = ConditionalFlowMatchingLoss()(
                    torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev),
                    PathSample(
                        x_t=z_zr,
                        dx_t=z_zr,
                        x_0=z_zr,
                        x_1=z_zr,
                        t=torch.tensor([0.5, 0.5], device=dev),
                    ),
                    mask=m_zr,
                )
                gm_zr = torch.autograd.grad(l_zr, m_zr)[0]
                torch.testing.assert_close(
                    gm_zr[1], torch.zeros(2, device=dev), rtol=0.0, atol=0.0
                )
                z_z1 = torch.zeros(2, device=dev)
                m_z1 = torch.tensor([1.0, 0.0], device=dev, requires_grad=True)
                l_z1 = ConditionalFlowMatchingLoss()(
                    torch.tensor([2.0, 3.0], device=dev),
                    PathSample(
                        x_t=z_z1,
                        dx_t=z_z1,
                        x_0=z_z1,
                        x_1=z_z1,
                        t=torch.tensor([0.5, 0.5], device=dev),
                    ),
                    mask=m_z1,
                )
                gm_z1 = torch.autograd.grad(l_z1, m_z1)[0]
                torch.testing.assert_close(
                    gm_z1, torch.zeros(2, device=dev), rtol=0.0, atol=0.0
                )
                # FP64 overflowing product [[1e307, 1e307]] * [100, 1] stays exact 50.5!
                l_ov307 = ConditionalFlowMatchingLoss()(
                    torch.tensor([[10.0, 1.0]], dtype=torch.float64, device=dev),
                    s_n64,
                    mask=torch.tensor(
                        [[1e307, 1e307]], dtype=torch.float64, device=dev
                    ),
                )
                torch.testing.assert_close(
                    l_ov307,
                    torch.tensor(50.5, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Unmodified VPScheduler subclass uses exact analytic x_0 weight!
                class _MyVP(VPScheduler):
                    pass

                p_vp_sub = AffineProbPath(
                    scheduler=_MyVP(beta_min=0.1, beta_max=2000.0)
                )
                p_vp_base = AffineProbPath(
                    scheduler=VPScheduler(beta_min=0.1, beta_max=2000.0)
                )
                t_vps = torch.tensor([0.05], dtype=torch.float64, device=dev)
                z_vps = torch.zeros(1, 2, dtype=torch.float64, device=dev)
                o_vps = torch.ones(1, 2, dtype=torch.float64, device=dev)
                s_vps = p_vp_sub.sample(z_vps, o_vps, t_vps)
                l_vps_sub = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=p_vp_sub,
                    loss_weight="velocity_equivalent",
                )(o_vps, s_vps)
                l_vps_base = ConditionalFlowMatchingLoss(
                    prediction_type="x_0",
                    path=p_vp_base,
                    loss_weight="velocity_equivalent",
                )(o_vps, s_vps)
                torch.testing.assert_close(l_vps_sub, l_vps_base, rtol=1e-12, atol=0.0)
                # torch.inference_mode() path_sample / mask (frozen-encoder latent CFM)
                # must backpropagate cleanly on default F.mse_loss, masked, weighted, and Riemannian!
                with torch.inference_mode():
                    x0_inf = torch.zeros(3, 4, device=dev)
                    x1_inf = torch.ones(3, 4, device=dev)
                    t_inf = torch.tensor([0.2, 0.5, 0.8], device=dev)
                    s_inf = cond_ot.sample(x0_inf, x1_inf, t_inf)
                    m_inf = torch.tensor([True, True, False], device=dev)
                    x_pb_inf = PoincareBall().projx(torch.full((3, 4), 0.1, device=dev))
                    s_pb_inf = PathSample(
                        x_t=x_pb_inf,
                        dx_t=x1_inf,
                        x_0=x0_inf,
                        x_1=x1_inf,
                        t=t_inf,
                    )
                for cfg_inf, smp_inf, mk_inf in (
                    (ConditionalFlowMatchingLoss(), s_inf, None),
                    (ConditionalFlowMatchingLoss(reduction="sum"), s_inf, None),
                    (ConditionalFlowMatchingLoss(), s_inf, m_inf),
                    (
                        ConditionalFlowMatchingLoss(
                            path=cond_ot, loss_weight="min_snr"
                        ),
                        s_inf,
                        m_inf,
                    ),
                    (
                        ConditionalFlowMatchingLoss(manifold=PoincareBall()),
                        s_pb_inf,
                        None,
                    ),
                    (
                        ConditionalFlowMatchingLoss(manifold=PoincareBall()),
                        s_pb_inf,
                        m_inf,
                    ),
                ):
                    p_inf = torch.full((3, 4), 2.0, device=dev, requires_grad=True)
                    loss_inf = cfg_inf(p_inf, smp_inf, mask=mk_inf)
                    (g_inf,) = torch.autograd.grad(loss_inf, (p_inf,))
                    self.assertTrue(torch.isfinite(g_inf).all().item())
                # Empty batch (B=0) with inference_mode t and trainable callable loss_weight!
                with torch.inference_mode():
                    s_empty_inf = cond_ot.sample(
                        torch.empty(0, 4, device=dev),
                        torch.empty(0, 4, device=dev),
                        torch.empty(0, device=dev),
                    )
                a_empty = nn.Parameter(torch.tensor(2.0, device=dev))
                p_empty_inf = torch.empty(0, 4, device=dev, requires_grad=True)
                l_empty_inf = ConditionalFlowMatchingLoss(
                    loss_weight=lambda tt: a_empty * tt
                )(p_empty_inf, s_empty_inf)
                self.assertEqual(float(l_empty_inf.item()), 0.0)
                (gp_empty_inf,) = torch.autograd.grad(l_empty_inf, (p_empty_inf,))
                self.assertEqual(tuple(gp_empty_inf.shape), (0, 4))
                # PoincareBall CFM origin Hessian is exact 16*I (both HVP and torch.func.hessian)!
                x_orig = torch.zeros(1, 2, device=dev, requires_grad=True)
                res_orig = torch.tensor([[1.0, 0.0]], device=dev)
                z_orig = torch.zeros_like(res_orig)
                t_orig = torch.tensor([0.5], device=dev)
                cfm_pb0 = ConditionalFlowMatchingLoss(
                    manifold=PoincareBall(), reduction="sum"
                )
                l_orig = cfm_pb0(
                    res_orig,
                    PathSample(
                        x_t=x_orig, dx_t=z_orig, x_0=z_orig, x_1=z_orig, t=t_orig
                    ),
                )
                g_orig = torch.autograd.grad(l_orig, x_orig, create_graph=True)[0]
                hvp_0 = torch.autograd.grad(g_orig[0, 0], x_orig, retain_graph=True)[0]
                hvp_1 = torch.autograd.grad(g_orig[0, 1], x_orig)[0]
                torch.testing.assert_close(
                    torch.stack([hvp_0[0], hvp_1[0]]),
                    16.0 * torch.eye(2, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                hess = torch.func.hessian(
                    lambda xx: cfm_pb0(
                        res_orig,
                        PathSample(
                            x_t=xx.unsqueeze(0),
                            dx_t=z_orig,
                            x_0=z_orig,
                            x_1=z_orig,
                            t=t_orig,
                        ),
                    )
                )(torch.zeros(2, device=dev))
                torch.testing.assert_close(
                    hess, 16.0 * torch.eye(2, device=dev), rtol=1e-5, atol=1e-5
                )
                self.assertEqual(
                    float(
                        ConditionalFlowMatchingLoss()(
                            torch.empty(2, 0, device=dev),
                            PathSample(
                                x_t=torch.empty(2, 0, device=dev),
                                dx_t=torch.empty(2, 0, device=dev),
                                x_0=torch.empty(2, 0, device=dev),
                                x_1=torch.empty(2, 0, device=dev),
                                t=torch.tensor([0.5, 0.5], device=dev),
                            ),
                            mask=torch.ones(2, 0, device=dev),
                        ).item()
                    ),
                    0.0,
                )
                # Complex x_t rejected with TypeError on Riemannian loss (no silent cast)!
                for man_c, d_c in (
                    (Euclidean(), 3),
                    (Sphere(), 3),
                    (PoincareBall(), 3),
                ):
                    with self.assertRaises(TypeError):
                        ConditionalFlowMatchingLoss(manifold=man_c)(
                            torch.zeros(2, d_c, device=dev),
                            PathSample(
                                x_t=torch.zeros(
                                    2, d_c, dtype=torch.complex64, device=dev
                                ),
                                dx_t=torch.zeros(2, d_c, device=dev),
                                x_0=torch.zeros(2, d_c, device=dev),
                                x_1=torch.zeros(2, d_c, device=dev),
                                t=torch.tensor([0.5, 0.5], device=dev),
                            ),
                        )
                    # Non-Tensor x_t (e.g. None) raises TypeError per forward() docstring.
                    for bad_x_t in (None, [[0.0] * d_c, [0.0] * d_c], 0.5):
                        with self.assertRaisesRegex(
                            TypeError, r"path_sample\.x_t must be a Tensor"
                        ):
                            ConditionalFlowMatchingLoss(manifold=man_c)(
                                torch.zeros(2, d_c, device=dev),
                                PathSample(
                                    x_t=bad_x_t,  # type: ignore[arg-type]
                                    dx_t=torch.zeros(2, d_c, device=dev),
                                    x_0=torch.zeros(2, d_c, device=dev),
                                    x_1=torch.zeros(2, d_c, device=dev),
                                    t=torch.tensor([0.5, 0.5], device=dev),
                                ),
                            )


if __name__ == "__main__":
    unittest.main()
