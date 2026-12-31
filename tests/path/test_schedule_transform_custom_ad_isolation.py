# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any, List, Tuple

import torch

from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    SchedulerOutput,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.path.scheduler.schedule_transform import _safe_div
from flow_matching.utils import ModelWrapper
from torch import Tensor
from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode


class _TimeParamField(ModelWrapper):
    """Velocity model depending on x, t, and trainable parameter w."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        tt = t.reshape(t.shape + (1,) * (x.ndim - t.ndim)) if t.ndim else t
        return self.w.to(dtype=x.dtype, device=x.device) * (
            0.7 * x - 0.3 * tt + 0.05 * x * x
        )


class _OneField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        return self.w.to(dtype=x.dtype, device=x.device) * torch.ones_like(x)


class _AffineField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        tt = t.reshape(t.shape + (1,) * (x.ndim - t.ndim)) if t.ndim else t
        return 0.7 * x - 0.3 * tt + 0.05 * x * x


class _ParamConvex(ConvexScheduler):
    """AD-safe trainable-parameter convex scheduler with zero slope at t = 0 (or t = 1)."""

    def __init__(
        self,
        w_val: float = 0.25,
        mirror: bool = False,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        self.w = torch.nn.Parameter(torch.tensor(w_val, dtype=dtype, device=device))
        self.mirror = mirror
        self.calls = 0
        self.inv_calls = 0

    def _eval_0(self, t: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        b = 1.0 - self.w
        d = torch.sqrt(b * b + 4.0 * self.w * t)
        a = 2.0 * t / (b + d)
        alpha = a * a
        d_alpha = 2.0 * a / d
        return alpha, 1.0 - alpha, d_alpha, -d_alpha

    def __call__(self, t: Tensor) -> SchedulerOutput:
        self.calls += 1
        if self.mirror:
            a, _, da, ds = self._eval_0(1.0 - t)
            return SchedulerOutput(1.0 - a, a, -ds, -da)
        a, s, da, ds = self._eval_0(t)
        return SchedulerOutput(a, s, da, ds)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        self.inv_calls += 1
        k = (1.0 - kappa) if self.mirror else kappa
        z = k == 0
        sq = torch.where(
            z, torch.zeros_like(k), torch.sqrt(torch.where(z, torch.ones_like(k), k))
        )
        t = (1.0 - self.w) * sq + self.w * k
        return (1.0 - t) if self.mirror else t


class _FlatHalfConvex(ConvexScheduler):
    """Trainable custom convex scheduler flat at kappa = 0.5 (the LinearVP r = -1 placeholder)."""

    def __init__(self, dtype: torch.dtype = torch.float64, device: str = "cpu") -> None:
        self.w = torch.nn.Parameter(torch.tensor(0.0, dtype=dtype, device=device))

    def __call__(self, t: Tensor) -> SchedulerOutput:
        u = t + self.w * t * (1.0 - t)
        alpha = 0.5 + 4.0 * (u - 0.5) ** 3
        d_alpha = 12.0 * (u - 0.5) ** 2 * (1.0 + self.w * (1.0 - 2.0 * t))
        return SchedulerOutput(alpha, 1.0 - alpha, d_alpha, -d_alpha)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        a = 2.0 * kappa - 1.0
        z = a == 0
        v = 0.5 + 0.5 * torch.sign(a) * torch.where(
            z,
            torch.zeros_like(a),
            torch.pow(torch.where(z, torch.ones_like(a), a.abs()), 1.0 / 3.0),
        )
        b = 1.0 + self.w
        return 2.0 * v / (b + torch.sqrt(b * b - 4.0 * self.w * v))


class _SafeQuad(ConvexScheduler):
    """alpha = t^2 with zero-safe sqrt inverse so only transform divisions are singular at t = 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = t * t
        return SchedulerOutput(a, 1.0 - a, 2.0 * t, -2.0 * t)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        z = kappa == 0
        return torch.where(
            z,
            torch.zeros_like(kappa),
            torch.sqrt(torch.where(z, torch.ones_like(kappa), kappa)),
        )


class _CheckedSqrt(ConvexScheduler):
    """Custom domain [2, 3]; raises ValueError if evaluated outside [2, 3]."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        if bool(((t < 2.0) | (t > 3.0)).any()):
            raise ValueError("t outside [2, 3]")
        a = torch.sqrt(t - 2.0)
        return SchedulerOutput(a, 1.0 - a, 0.5 / a, -0.5 / a)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa * kappa + 2.0


class _GradQuad(ConvexScheduler):
    """Computes d_alpha_t via torch.autograd.grad on its live input time."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        (d,) = torch.autograd.grad(t.square().sum(), t, create_graph=True)
        a = t * t
        return SchedulerOutput(a, 1.0 - a, d, -d)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return torch.sqrt(kappa)


class _StackTrailing(ConvexScheduler):
    """Shape-expanding custom scheduler stacking Poly(2) and Poly(0.5) on dim=-1."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = PolynomialConvexScheduler(2.0)(t)
        b = PolynomialConvexScheduler(0.5)(t)
        return SchedulerOutput(
            alpha_t=torch.stack([a.alpha_t, b.alpha_t], dim=-1),
            sigma_t=torch.stack([a.sigma_t, b.sigma_t], dim=-1),
            d_alpha_t=torch.stack([a.d_alpha_t, b.d_alpha_t], dim=-1),
            d_sigma_t=torch.stack([a.d_sigma_t, b.d_sigma_t], dim=-1),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        raise NotImplementedError


class _StackAmbigA(ConvexScheduler):
    """Ambiguous square-layout stack([A, Poly(2)], dim=0) where A has inf slope at t = 0 and t = 1."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = 0.5 * (1.0 + torch.sqrt(t) - torch.sqrt(1.0 - t))
        d = 0.25 / torch.sqrt(t) + 0.25 / torch.sqrt(1.0 - t)
        b = PolynomialConvexScheduler(2.0)(t)
        return SchedulerOutput(
            alpha_t=torch.stack([a, b.alpha_t], dim=0),
            sigma_t=torch.stack([1.0 - a, b.sigma_t], dim=0),
            d_alpha_t=torch.stack([d, b.d_alpha_t], dim=0),
            d_sigma_t=torch.stack([-d, b.d_sigma_t], dim=0),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        raise NotImplementedError


class _StackAmbigB(ConvexScheduler):
    """Ambiguous square-layout stack([Poly(0.5), Poly(2)], dim=0)."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = PolynomialConvexScheduler(0.5)(t)
        b = PolynomialConvexScheduler(2.0)(t)
        return SchedulerOutput(
            alpha_t=torch.stack([a.alpha_t, b.alpha_t], dim=0),
            sigma_t=torch.stack([a.sigma_t, b.sigma_t], dim=0),
            d_alpha_t=torch.stack([a.d_alpha_t, b.d_alpha_t], dim=0),
            d_sigma_t=torch.stack([a.d_sigma_t, b.d_sigma_t], dim=0),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        raise NotImplementedError


class _ZeroSumNew(ConvexScheduler):
    """alpha = t - 1, sigma = 1 - 2*t so alpha + sigma = -t vanishes at t = 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            t - 1.0, 1.0 - 2.0 * t, torch.ones_like(t), torch.full_like(t, -2.0)
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _ZeroBothNew(ConvexScheduler):
    """alpha = t, sigma = t so both alpha and sigma vanish at t = 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(t, t, torch.ones_like(t), torch.ones_like(t))

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _NegSigAtZero(ConvexScheduler):
    """alpha = t, sigma = 2*t - 1 so alpha == 0 and sigma == -1 < 0 at t = 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            t, 2.0 * t - 1.0, torch.ones_like(t), torch.full_like(t, 2.0)
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _InfAlphaNew(ConvexScheduler):
    """alpha = +inf at t = 0 with finite derivative 0."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        z = t == 0
        a = torch.where(z, torch.full_like(t, float("inf")), t)
        return SchedulerOutput(a, 1.0 - t, torch.ones_like(t), -torch.ones_like(t))

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _InfSigmaNew(ConvexScheduler):
    """sigma = +inf at t = 0 with finite alpha = 0.5 + 0.1*t."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        z = t == 0
        s = torch.where(z, torch.full_like(t, float("inf")), 1.0 - t)
        return SchedulerOutput(
            0.5 + 0.1 * t, s, torch.full_like(t, 0.1), torch.full_like(t, -0.1)
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _NanAlphaNew(ConvexScheduler):
    """alpha = NaN at t = 0 with finite live sigma = 1 - t."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        z = t == 0
        a = torch.where(z, torch.full_like(t, float("nan")), t)
        return SchedulerOutput(a, 1.0 - t, torch.ones_like(t), -torch.ones_like(t))

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _NegZeroBothNew(ConvexScheduler):
    """Returns (-0.0, -0.0) at t = 0 so atan2(-0.0, -0.0) == -pi (t_acc == -2.0)."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        z = t == 0
        neg0 = torch.full_like(t, -0.0)
        return SchedulerOutput(
            torch.where(z, neg0, t),
            torch.where(z, neg0, 1.0 - t),
            torch.ones_like(t),
            -torch.ones_like(t),
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _LiveZeroInfSlope(ConvexScheduler):
    """alpha = t, sigma = 1 - t with infinite slope at t = 0 (live alpha=0 * d_sigma=-inf)."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        z = t == 0
        da = torch.where(z, torch.full_like(t, float("inf")), torch.ones_like(t))
        return SchedulerOutput(t, 1.0 - t, da, -da)

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _SmoothCustomNonConvex(Scheduler):
    """Non-convex custom scheduler using snr_inverse(alpha_r / sigma_r)."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(t, 1.0 - t, torch.ones_like(t), -torch.ones_like(t))

    def snr_inverse(self, snr: Tensor) -> Tensor:
        is_inf = torch.isinf(snr)
        s = torch.where(is_inf, torch.ones_like(snr), snr)
        return torch.where(is_inf, torch.ones_like(snr), s / (1.0 + s))


class _TanhConvex(ConvexScheduler):
    """Custom ConvexScheduler whose kappa_inverse maps +-inf to finite +-1."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = 0.5 * t + 0.25
        return SchedulerOutput(
            a, 1.0 - a, torch.full_like(t, 0.5), torch.full_like(t, -0.5)
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return torch.tanh(kappa)


class _ZeroSumPosAlpha(ConvexScheduler):
    """alpha = 1 - t, sigma = 2*t - 1 so alpha + sigma = t vanishes at t = 0 while alpha = 1."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            1.0 - t, 2.0 * t - 1.0, -torch.ones_like(t), torch.full_like(t, 2.0)
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return kappa


class _OpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        self.ops: List[str] = []

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


class TestScheduleTransformCustomADIsolation(unittest.TestCase):
    """Division-only cross-row AD isolation for custom schedulers with zero extra calls."""

    def test_trainable_custom_convex_shared_time_and_param_grad_isolation(self) -> None:
        """Transform-owned 0/0 and 1/0 isolate shared time z and trainable scheduler w with 1 call."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases: List[
            Tuple[str, bool, Scheduler, Tuple[float, float], Tuple[float, float, float]]
        ] = [
            (
                "condot_at_0",
                False,
                CondOTScheduler(),
                (0.0, 1.0 / 16.0),
                (1.75, -12.0, -1.0),
            ),
            (
                "poly2_at_0",
                False,
                PolynomialConvexScheduler(2.0),
                (0.0, 1.0 / 16.0),
                (0.78125, 0.5, -0.875),
            ),
            (
                "mirror_condot_at_1",
                True,
                CondOTScheduler(),
                (1.0, 15.0 / 16.0),
                (1.75, 12.0, -1.0),
            ),
        ]
        for dev in devices:
            for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
                for label, mirror, new_s, r_pair, exp in cases:
                    for flip in (False, True):
                        with self.subTest(device=dev, dtype=dt, case=label, flip=flip):
                            rvals = (
                                [r_pair[1], r_pair[0]]
                                if flip
                                else [r_pair[0], r_pair[1]]
                            )
                            good_idx = 0 if flip else 1
                            bad_idx = 1 if flip else 0
                            pc = _ParamConvex(0.25, mirror=mirror, dtype=dt, device=dev)
                            stm = ScheduleTransformedModel(_OneField(), pc, new_s)
                            x = torch.zeros((2, 1), device=dev, dtype=dt)
                            z = torch.tensor(
                                0.0, device=dev, dtype=dt, requires_grad=True
                            )
                            y = stm(x, z + torch.tensor(rvals, device=dev, dtype=dt))
                            self.assertEqual(pc.calls, 1)
                            self.assertEqual(pc.inv_calls, 1)
                            if isinstance(new_s, PolynomialConvexScheduler):
                                self.assertTrue(torch.isnan(y[bad_idx]).all())
                            gz, gw = torch.autograd.grad(y[good_idx].sum(), (z, pc.w))
                            torch.testing.assert_close(
                                y[good_idx].item(), exp[0], rtol=0.0, atol=tol
                            )
                            torch.testing.assert_close(
                                gz.item(), exp[1], rtol=0.0, atol=tol
                            )
                            torch.testing.assert_close(
                                gw.item(), exp[2], rtol=0.0, atol=tol
                            )

                # Trainable custom scheduler flat at kappa = 0.5 (LinearVP r = -1 placeholder).
                for flip in (False, True):
                    with self.subTest(
                        device=dev, dtype=dt, case="flat_half_linear_vp", flip=flip
                    ):
                        fc = _FlatHalfConvex(dtype=dt, device=dev)
                        stm_f = ScheduleTransformedModel(
                            _OneField(), fc, LinearVPScheduler()
                        )
                        rvals = [0.25, -1.0] if flip else [-1.0, 0.25]
                        gi = 0 if flip else 1
                        x = torch.zeros((2, 1), device=dev, dtype=dt)
                        z = torch.tensor(0.0, device=dev, dtype=dt, requires_grad=True)
                        y = stm_f(x, z + torch.tensor(rvals, device=dev, dtype=dt))
                        gz, gw = torch.autograd.grad(y[gi].sum(), (z, fc.w))
                        torch.testing.assert_close(
                            y[gi].item(), 0.401913613749479, rtol=0.0, atol=tol
                        )
                        torch.testing.assert_close(
                            gw.item(), -0.3370120613385444, rtol=0.0, atol=tol
                        )
                        self.assertTrue(torch.isfinite(gz).all())

    def test_builtin_originals_with_singular_custom_new_schedulers_vjp_jvp_and_second_order(
        self,
    ) -> None:
        """All 5 built-in originals isolate singular/tiny-denom custom new schedulers (VJP, JVP, 2nd-order)."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        model = _TimeParamField()
        originals: List[Tuple[str, Scheduler]] = [
            ("CondOT", CondOTScheduler()),
            ("Cosine", CosineScheduler()),
            ("Poly2", PolynomialConvexScheduler(2.0)),
            ("Poly2_3", PolynomialConvexScheduler(2.0 / 3.0)),
            ("Poly0.5", PolynomialConvexScheduler(0.5)),
            ("LinearVP", LinearVPScheduler()),
            ("VP", VPScheduler(0.1, 20.0)),
            ("VP0", VPScheduler(0.0, 20.0)),
            ("VPeq", VPScheduler(5.0, 5.0)),
        ]
        custom_news: List[Tuple[str, Scheduler]] = [
            ("ZeroSum", _ZeroSumNew()),
            ("ZeroBoth", _ZeroBothNew()),
            ("LiveZeroInfSlope", _LiveZeroInfSlope()),
            ("InfAlpha", _InfAlphaNew()),
            ("InfSigma", _InfSigmaNew()),
            ("NanAlpha", _NanAlphaNew()),
        ]
        for dev in devices:
            for orig_name, orig_s in originals:
                for new_name, new_s in custom_news:
                    with self.subTest(device=dev, orig=orig_name, new=new_name):
                        stm = ScheduleTransformedModel(model, orig_s, new_s)
                        x = torch.ones(
                            (2, 1),
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        z = torch.tensor(
                            0.0,
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        r_batch = z + torch.tensor(
                            [0.0, 0.5], device=dev, dtype=torch.float64
                        )
                        y = stm(x, r_batch)
                        need_2nd = new_name in (
                            "ZeroBoth",
                            "InfAlpha",
                            "InfSigma",
                            "NanAlpha",
                        ) and orig_name in (
                            "Cosine",
                            "VP",
                            "VP0",
                            "VPeq",
                            "LinearVP",
                            "CondOT",
                        )
                        gx, gz, gw = torch.autograd.grad(
                            y[1].sum(), (x, z, model.w), create_graph=need_2nd
                        )
                        self.assertTrue(torch.isfinite(gx).all())
                        self.assertEqual(gx[0].item(), 0.0)
                        self.assertTrue(torch.isfinite(gz).all())
                        self.assertTrue(torch.isfinite(gw).all())
                        if need_2nd:
                            (g2,) = torch.autograd.grad(gz, (z,))
                            self.assertTrue(torch.isfinite(g2).all())

                        # Compare against standalone valid row r = [0.5].
                        x1 = torch.ones(
                            (1, 1),
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        r1 = torch.tensor(
                            [0.5],
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        y1 = stm(x1, r1)
                        _, gr1, gw1 = torch.autograd.grad(y1.sum(), (x1, r1, model.w))
                        if torch.isfinite(y1).all():
                            torch.testing.assert_close(y[1:2], y1, rtol=0.0, atol=0.0)
                            torch.testing.assert_close(
                                gz, gr1[0], rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(gw, gw1, rtol=1e-12, atol=1e-12)
                            # Forward-mode JVP check on valid row.
                            jv = torch.func.jvp(
                                lambda rr: stm(x.detach(), rr),
                                (
                                    torch.tensor(
                                        [0.0, 0.5], device=dev, dtype=torch.float64
                                    ),
                                ),
                                (torch.ones(2, device=dev, dtype=torch.float64),),
                            )[1]
                            torch.testing.assert_close(
                                jv[1, 0], gr1[0], rtol=1e-12, atol=1e-12
                            )

            # Tiny/subnormal denominators (float32 1e-25 & 1e-40, float64 1e-200 & 1e-310)
            # with x/t-dependent model must isolate both 1st- and 2nd-order backward.
            for dt, r0 in (
                (torch.float32, 1e-25),
                (torch.float32, 1e-40),
                (torch.float64, 1e-200),
                (torch.float64, 1e-310),
            ):
                for orig_name, orig_s in (
                    ("CondOT", CondOTScheduler()),
                    ("Cosine", CosineScheduler()),
                    ("Poly2", PolynomialConvexScheduler(2.0)),
                    ("Poly0.5", PolynomialConvexScheduler(0.5)),
                    ("LinearVP", LinearVPScheduler()),
                    ("VP", VPScheduler(0.1, 20.0)),
                    ("VP0", VPScheduler(0.0, 20.0)),
                ):
                    with self.subTest(device=dev, tiny_dt=dt, r0=r0, orig=orig_name):
                        stm_t = ScheduleTransformedModel(model, orig_s, _ZeroBothNew())
                        x_t = torch.ones(
                            (2, 1), device=dev, dtype=dt, requires_grad=True
                        )
                        z_t = torch.tensor(
                            0.0, device=dev, dtype=dt, requires_grad=True
                        )
                        y_t = stm_t(
                            x_t, z_t + torch.tensor([r0, 0.5], device=dev, dtype=dt)
                        )
                        check_2nd = not (
                            dt == torch.float32
                            and r0 == 1e-25
                            and orig_name in ("Poly2", "Poly0.5", "VP", "VP0")
                        )
                        (gz_t,) = torch.autograd.grad(
                            y_t[1].sum(), (z_t,), create_graph=check_2nd
                        )
                        self.assertTrue(torch.isfinite(gz_t).all())
                        if check_2nd:
                            (g2_t,) = torch.autograd.grad(gz_t, (z_t,))
                            self.assertTrue(torch.isfinite(g2_t).all())

            # Direct _safe_div: tiny and subnormal denominators isolate 1st & 2nd order
            # while preserving exact selected-row finite derivative 1 / denom on normal scales.
            for dt, d0, exp_gn in (
                (torch.float64, 1e-200, 1e200),
                (torch.float64, 1e-310, None),
                (torch.float32, 1e-25, 1e25),
                (torch.float32, 1e-40, None),
            ):
                z_d = torch.tensor(0.0, device=dev, dtype=dt, requires_grad=True)
                out_d = _safe_div(
                    torch.tensor(
                        [1.0 if exp_gn is not None else d0, 2.0],
                        device=dev,
                        dtype=dt,
                    )
                    + z_d,
                    torch.tensor([d0, 4.0], device=dev, dtype=dt) + z_d,
                )
                (g1_d,) = torch.autograd.grad(out_d[1], (z_d,), create_graph=True)
                (g2_d,) = torch.autograd.grad(g1_d, (z_d,))
                torch.testing.assert_close(g1_d.item(), 0.125, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(g2_d.item(), -0.0625, rtol=1e-5, atol=0.0)
                if exp_gn is not None:
                    z_sel = torch.tensor(0.0, device=dev, dtype=dt, requires_grad=True)
                    out_sel = _safe_div(
                        torch.tensor([1.0], device=dev, dtype=dt) + z_sel,
                        torch.tensor([d0], device=dev, dtype=dt),
                    )
                    (g_sel,) = torch.autograd.grad(out_sel[0], (z_sel,))
                    torch.testing.assert_close(
                        g_sel.item(), exp_gn, rtol=1e-5, atol=0.0
                    )

            # VP originals with alpha_r == 0 and sigma_r < 0, plus tiny positive alpha_r
            # with negative sigma_r (1e-160, 1e-200) where |sigma_r| >> alpha_r.
            for vp in (
                VPScheduler(0.1, 20.0),
                VPScheduler(0.0, 20.0),
                VPScheduler(5.0, 5.0),
            ):
                for new_s, rvals, expect_row0_nan in (
                    (_ZeroSumNew(), [1.0, 1.5], True),
                    (_NegSigAtZero(), [0.0, 0.75], True),
                    (_NegSigAtZero(), [1e-160, 0.75], False),
                    (_NegSigAtZero(), [1e-200, 0.75], False),
                ):
                    with self.subTest(
                        device=dev,
                        vp=(vp.beta_min, vp.beta_max),
                        new=type(new_s).__name__,
                        r0=rvals[0],
                    ):
                        stm_vp = ScheduleTransformedModel(model, vp, new_s)
                        x_v = torch.ones((2, 1), device=dev, dtype=torch.float64)
                        z_v = torch.tensor(
                            0.0, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        y_v = stm_vp(
                            x_v,
                            z_v + torch.tensor(rvals, device=dev, dtype=torch.float64),
                        )
                        if expect_row0_nan:
                            self.assertTrue(torch.isnan(y_v[0]).all())
                        self.assertTrue(torch.isfinite(y_v[1]).all())
                        (gz_v,) = torch.autograd.grad(y_v[1].sum(), (z_v,))
                        self.assertTrue(torch.isfinite(gz_v).all())

            # Signed-zero atan2(-0.0, -0.0) preserves raw -2.0 time (no signbit loss).
            seen_t: List[Tensor] = []

            class _CaptureT(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(torch.nn.Identity())

                def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
                    seen_t.append(t.detach().clone())
                    return torch.ones_like(x)

            stm_nz = ScheduleTransformedModel(
                _CaptureT(), CosineScheduler(), _NegZeroBothNew()
            )
            r_nz = torch.tensor(
                [0.0, 0.5], device=dev, dtype=torch.float64, requires_grad=True
            )
            y_nz = stm_nz(torch.ones((2, 1), device=dev, dtype=torch.float64), r_nz)
            self.assertTrue(torch.isnan(y_nz[0]).all())
            torch.testing.assert_close(seen_t[-1][0].item(), -2.0, rtol=0.0, atol=1e-12)
            (g_nz,) = torch.autograd.grad(y_nz[1].sum(), (r_nz,))
            self.assertEqual(g_nz[0].item(), 0.0)
            self.assertTrue(torch.isfinite(g_nz[1]).all())

    def test_custom_domain_autograd_grad_ambiguous_stack_and_honest_endpoint_nans(
        self,
    ) -> None:
        """CheckedSqrt, GradQuad, trailing/ambiguous stacks, and honest NaN finite rows stay exact."""
        field = _AffineField()
        one = _OneField()

        # 1. Domain-checked scheduler [2, 3]: never evaluated at 0.5.
        y_chk = ScheduleTransformedModel(field, CondOTScheduler(), _CheckedSqrt())(
            torch.ones(1, 1, dtype=torch.float64),
            torch.tensor([2.0], dtype=torch.float64, requires_grad=True),
        )
        self.assertTrue(torch.isnan(y_chk).all())

        # 2. Custom scheduler calling torch.autograd.grad on live input t.
        for orig_s in (
            CondOTScheduler(),
            PolynomialConvexScheduler(2.0),
            _GradQuad(),
        ):
            with self.subTest(grad_quad_orig=type(orig_s).__name__):
                tg = torch.tensor([0.25, 0.75], dtype=torch.float64, requires_grad=True)
                yg = ScheduleTransformedModel(field, orig_s, _GradQuad())(
                    torch.ones(2, 1, dtype=torch.float64), tg
                )
                self.assertTrue(torch.isfinite(yg).all())
                (gg,) = torch.autograd.grad(yg.sum(), (tg,))
                self.assertTrue(torch.isfinite(gg).all())

        # 3. Trailing shape-expanding scheduler: component 0 (Poly(2)) keeps derivative 2.0.
        st_tr = ScheduleTransformedModel(one, CondOTScheduler(), _StackTrailing())
        t0 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        (g_tr,) = torch.autograd.grad(
            st_tr(torch.ones(2, dtype=torch.float64), t0)[..., 0].sum(), (t0,)
        )
        torch.testing.assert_close(g_tr.item(), 2.0, rtol=0.0, atol=1e-12)
        with dual_level():
            td = make_dual(
                torch.tensor(0.0, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            )
            tan_tr = unpack_dual(st_tr(torch.ones(2, dtype=torch.float64), td)).tangent
            if tan_tr is None:
                self.fail("Expected non-None tangent for _StackTrailing")
            torch.testing.assert_close(tan_tr[..., 0].item(), 2.0, rtol=0.0, atol=1e-12)

        # 4. Ambiguous square-layout stack([..., Poly(2)], dim=0) cases (A & B).
        st_a = ScheduleTransformedModel(one, CondOTScheduler(), _StackAmbigA())
        for tv, exp_row1 in (([0.0, 1.0], [0.0, 2.0]), ([1.0, 0.0], [2.0, 0.0])):
            for rg in (False, True):
                with self.subTest(ambig_a_tv=tv, rg=rg):
                    ta = torch.tensor(tv, dtype=torch.float64, requires_grad=rg)
                    ya = st_a(torch.ones(2, 2, dtype=torch.float64), ta)
                    torch.testing.assert_close(
                        ya[1].detach(),
                        torch.tensor(exp_row1, dtype=torch.float64),
                        rtol=0.0,
                        atol=1e-12,
                    )

        st_b = ScheduleTransformedModel(one, CondOTScheduler(), _StackAmbigB())
        tb = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        (gb,) = torch.autograd.grad(
            st_b(torch.ones(2, 2, dtype=torch.float64), tb)[1].sum(), (tb,)
        )
        torch.testing.assert_close(
            gb, torch.tensor([2.0, 2.0], dtype=torch.float64), rtol=0.0, atol=1e-12
        )
        with dual_level():
            tbd = make_dual(
                torch.zeros(2, dtype=torch.float64),
                torch.ones(2, dtype=torch.float64),
            )
            tan_b = unpack_dual(
                st_b(torch.ones(2, 2, dtype=torch.float64), tbd)
            ).tangent
            if tan_b is None:
                self.fail("Expected non-None tangent for _StackAmbigB")
            torch.testing.assert_close(
                tan_b[1],
                torch.tensor([2.0, 2.0], dtype=torch.float64),
                rtol=0.0,
                atol=1e-12,
            )

        # 5. Finite-output custom rows whose inverse sees +-inf must keep honest NaN
        # derivatives rather than returning silently wrong finite derivatives.
        r_nc = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        y_nc = ScheduleTransformedModel(
            field, _SmoothCustomNonConvex(), CondOTScheduler()
        )(torch.tensor([[1.5]], dtype=torch.float64), r_nc)
        self.assertTrue(torch.isfinite(y_nc).all())
        (g_nc,) = torch.autograd.grad(y_nc.sum(), (r_nc,))
        self.assertTrue(torch.isnan(g_nc).all())

        r_tc = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        y_tc = ScheduleTransformedModel(field, _TanhConvex(), _ZeroSumPosAlpha())(
            torch.tensor([[1.5]], dtype=torch.float64), r_tc
        )
        self.assertTrue(torch.isfinite(y_tc).all())
        (g_tc,) = torch.autograd.grad(y_tc.sum(), (r_tc,))
        self.assertTrue(torch.isnan(g_tc).all())

    def test_fullgraph_compile_fx_vmap_and_zero_extra_ops_on_builtins(self) -> None:
        """Custom pairs trace cleanly under dynamic fullgraph compile, make_fx, and vmap; built-ins pay 0 extra ops."""
        field = _AffineField()
        for orig_s, new_s in (
            (CondOTScheduler(), _SafeQuad()),
            (PolynomialConvexScheduler(2.0), _SafeQuad()),
            (_SafeQuad(), CondOTScheduler()),
            (_SafeQuad(), _SafeQuad()),
        ):
            with self.subTest(pair=f"{type(orig_s).__name__}->{type(new_s).__name__}"):
                st = ScheduleTransformedModel(field, orig_s, new_s)
                compiled = torch.compile(
                    lambda xx, tt: st(x=xx, t=tt),
                    backend="aot_eager",
                    fullgraph=True,
                    dynamic=True,
                )
                try:
                    for sz in (2, 4, 7):
                        xx = torch.ones((sz, 1), dtype=torch.float64)
                        tt = torch.linspace(0.0, 0.8, sz, dtype=torch.float64)
                        ref = st(xx, tt)
                        got = compiled(xx, tt)
                        self.assertTrue(torch.equal(ref.isnan(), got.isnan()))
                        fin = torch.isfinite(ref)
                        torch.testing.assert_close(
                            got[fin], ref[fin], rtol=0.0, atol=1e-12
                        )
                finally:
                    torch._dynamo.reset()

                xx2 = torch.ones((2, 1), dtype=torch.float64)
                tt2 = torch.tensor([0.0, 0.5], dtype=torch.float64)
                ref2 = st(xx2, tt2)
                out_v = torch.func.vmap(lambda xx, rr: st(xx, rr))(xx2, tt2)
                self.assertTrue(torch.equal(ref2.isnan(), out_v.isnan()))
                fin2 = torch.isfinite(ref2)
                torch.testing.assert_close(
                    out_v[fin2], ref2[fin2], rtol=0.0, atol=1e-12
                )

                for mode in ("real", "fake", "symbolic"):
                    for pre in (False, True):
                        gm = make_fx(
                            lambda xx, rr: st(xx, rr),
                            tracing_mode=mode,
                            pre_dispatch=pre,
                        )(xx2, tt2)
                        out_fx = gm(xx2, tt2)
                        self.assertTrue(torch.equal(ref2.isnan(), out_fx.isnan()))
                        torch.testing.assert_close(
                            out_fx[fin2], ref2[fin2], rtol=0.0, atol=1e-12
                        )

        # Built-in CondOT -> Cosine executes without _safe_div/_safe_mul overhead.
        st_bi = ScheduleTransformedModel(field, CondOTScheduler(), CosineScheduler())
        x_bi = torch.ones((2, 1), dtype=torch.float64)
        r_bi = torch.tensor([0.25, 0.75], dtype=torch.float64)
        with _OpRecorder() as rec:
            _ = st_bi(x_bi, r_bi)
        isfin_count = sum("isfinite" in op for op in rec.ops)
        self.assertLessEqual(isfin_count, 4)


if __name__ == "__main__":
    unittest.main()
