# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
import warnings
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    localcontext,
    Overflow,
    ROUND_HALF_EVEN,
)
from typing import cast, List, Optional, Tuple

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
from flow_matching.utils import ModelWrapper
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx


class _AffineField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(1.3, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        w = self.w.to(dtype=x.dtype, device=x.device)
        t_b = t.reshape((-1,) + (1,) * (x.ndim - 1)) if t.ndim > 0 else t
        return w * x + 0.7 * t_b + 0.5


class _StatelessField(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        t_b = t.reshape((-1,) + (1,) * (x.ndim - 1)) if t.ndim > 0 else t
        return 1.3 * x + 0.7 * t_b + 0.5


class _SqrtTField(ModelWrapper):
    """Per-row velocity model defined on t >= 0 (returns NaN for negative t)."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(1.3, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        w = self.w.to(dtype=x.dtype, device=x.device)
        t_b = t.reshape((-1,) + (1,) * (x.ndim - 1)) if t.ndim > 0 else t
        return w * x * torch.sqrt(t_b) + 0.5


class _EpsVelocityField(ModelWrapper):
    """Epsilon-parameterized velocity (x - eps) / t, singular at t = 0."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        w = self.w.to(dtype=x.dtype, device=x.device)
        t_b = t.reshape((-1,) + (1,) * (x.ndim - 1)) if t.ndim > 0 else t
        return (x - w * x * (1.0 - t_b)) / t_b


class _X1VelocityField(ModelWrapper):
    """Data-parameterized velocity (x1 - x) / (1 - t), singular at t = 1."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())
        self.w = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        w = self.w.to(dtype=x.dtype, device=x.device)
        t_b = t.reshape((-1,) + (1,) * (x.ndim - 1)) if t.ndim > 0 else t
        return (w * x * t_b - x) / (1.0 - t_b)


class _QuadConvex(ConvexScheduler):
    def __call__(self, t: Tensor) -> SchedulerOutput:
        a = t * t
        return SchedulerOutput(
            alpha_t=a, sigma_t=1.0 - a, d_alpha_t=2.0 * t, d_sigma_t=-2.0 * t
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return torch.sqrt(kappa)


class _SubLinearVP(LinearVPScheduler):
    pass


class _RevQuadConvex(ConvexScheduler):
    """kappa_t = 1 - (1 - t)^2: kappa_inverse has an infinite derivative at kappa = 1."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        omt = 1.0 - t
        a = 1.0 - omt * omt
        return SchedulerOutput(
            alpha_t=a, sigma_t=1.0 - a, d_alpha_t=2.0 * omt, d_sigma_t=-2.0 * omt
        )

    def kappa_inverse(self, kappa: Tensor) -> Tensor:
        return 1.0 - torch.sqrt(1.0 - kappa)


class _LinearVPLike(Scheduler):
    """alpha_t = t, sigma_t = sqrt(1 - t^2) with a plain snr_inverse (a custom scheduler)."""

    def __call__(self, t: Tensor) -> SchedulerOutput:
        sig = torch.sqrt(1.0 - t * t)
        return SchedulerOutput(
            alpha_t=t, sigma_t=sig, d_alpha_t=torch.ones_like(t), d_sigma_t=-t / sig
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        return snr / torch.sqrt(1.0 + snr * snr)


def _decimal_context(prec: int) -> Context:
    """Fixed context so the oracle does not depend on the caller's rounding, limits or traps."""
    return Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )


_DECIMAL_PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944")


def _decimal_atan(z: Decimal) -> Decimal:
    """50-digit arctan(z) for any real Decimal z via range reduction."""
    with localcontext(_decimal_context(60)):
        neg = z < 0
        if neg:
            z = -z
        pi_half = _DECIMAL_PI / Decimal(2)
        if z > 1:
            res = pi_half - _decimal_atan(Decimal(1) / z)
        else:
            # Halve argument with atan(u) = 2*atan(u / (1 + sqrt(1 + u^2)))
            # so |u| <= tan(pi/32) < 0.1 and 60 Taylor terms exceed 60 digits.
            scale = 1
            u = z
            for _ in range(3):
                u = u / (Decimal(1) + (Decimal(1) + u * u).sqrt())
                scale *= 2
            u2 = u * u
            term = u
            total = term
            for k in range(1, 61):
                term = -term * u2
                add = term / (2 * k + 1)
                if total + add == total:
                    break
                total += add
            res = Decimal(scale) * total
        return -res if neg else res


def _oracle_linear_vp_neg_r(
    kind: str, n_val: Optional[float], r_float: float, x_float: float
) -> float:
    """Independent 50-digit Decimal oracle for ScheduleTransformedModel(_AffineField, orig, LinearVP)."""
    with localcontext(_decimal_context(55)):
        r = Decimal(r_float)
        x = Decimal(x_float)
        a_r = r
        sig_r = (Decimal(1) - r * r).sqrt()
        da_r = Decimal(1)
        dsig_r = -r / sig_r

        if kind == "condot":
            s_r = a_r + sig_r
            t_r = a_r / s_r
            dt_r = (sig_r * da_r - a_r * dsig_r) / (s_r * s_r)
            dlog = (da_r + dsig_r) / s_r
        elif kind == "cosine":
            t_r = (Decimal(2) / _DECIMAL_PI) * _decimal_atan(a_r / sig_r)
            s_r = Decimal(1)
            dt_r = (Decimal(2) / _DECIMAL_PI) / sig_r
            dlog = Decimal(0)
        elif kind == "poly":
            if n_val is None:
                raise ValueError("n_val is required for kind='poly'")
            inv_n = Decimal(1) / Decimal(str(n_val))
            s_r = a_r + sig_r
            kappa = a_r / s_r
            d_kappa = (sig_r * da_r - a_r * dsig_r) / (s_r * s_r)
            dlog = (da_r + dsig_r) / s_r
            t_r = (kappa.ln() * inv_n).exp()
            dt_r = inv_n * (kappa.ln() * (inv_n - Decimal(1))).exp() * d_kappa
        else:
            raise ValueError(kind)

        u_t = Decimal("1.3") * (x / s_r) + Decimal("0.7") * t_r + Decimal("0.5")
        return float(dlog * x + s_r * dt_r * u_t)


def _bitwise_equal(a: Tensor, b: Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.dtype == torch.float64:
        return torch.equal(a.view(torch.int64), b.view(torch.int64))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype in (torch.float16, torch.bfloat16):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    return torch.equal(a, b)


class TestScheduleTransformLinearVPNegativeR(unittest.TestCase):
    """Accuracy on r in (-1, 0), exact NaN at r = -1, and AD isolation for LinearVPScheduler."""

    def test_negative_r_accuracy_against_high_precision_oracle(self) -> None:
        """CondOT, Cosine, and Poly(n) -> LinearVP match 50-digit Decimal oracle on r in (-1, 0)."""
        model = _AffineField()
        lvp = LinearVPScheduler()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

        pts_general = [
            -1.0 + 1e-12,
            -1.0 + 1e-9,
            -1.0 + 1e-6,
            -0.9999,
            -0.99,
            -0.9,
            -0.8,
            -0.75,
            -0.65,
            -0.5,
            -0.1,
            -1e-4,
        ]
        pts_poly = [-1.0 + 1e-9, -0.9999, -0.99, -0.9, -0.8, -0.75]

        for dev in devices:
            for dt, condot_lim, cosine_lim in (
                (torch.float64, 1e-11, 1e-13),
                (torch.float32, 1e-4, 5e-6),
            ):
                rs_vals = [
                    p
                    for p in pts_general
                    if -1.0 < torch.tensor(p, dtype=dt).item() < 0.0
                ]
                rs = torch.tensor(rs_vals, device=dev, dtype=dt)
                xs = torch.full((len(rs), 1), 1.5, device=dev, dtype=dt)
                for label, kind, orig, lim in (
                    ("CondOT", "condot", CondOTScheduler(), condot_lim),
                    ("Cosine", "cosine", CosineScheduler(), cosine_lim),
                ):
                    with self.subTest(device=dev, dtype=dt, orig=label):
                        got = ScheduleTransformedModel(model, orig, lvp)(
                            xs, rs
                        ).squeeze(-1)
                        for i in range(len(rs)):
                            ref = _oracle_linear_vp_neg_r(kind, None, rs[i].item(), 1.5)
                            rel = abs(got[i].item() - ref) / max(abs(ref), 1e-30)
                            self.assertLess(rel, lim)

            # Poly(n) for several n on r in (-1, -1/sqrt(2)) where kappa > 1.
            rs_p = torch.tensor(pts_poly, device=dev, dtype=torch.float64)
            xs_p = torch.full((len(rs_p), 1), 1.5, device=dev, dtype=torch.float64)
            for n_val in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                with self.subTest(device=dev, orig=f"Poly({n_val})"):
                    got_p = ScheduleTransformedModel(
                        model, PolynomialConvexScheduler(n_val), lvp
                    )(xs_p, rs_p).squeeze(-1)
                    for i in range(len(rs_p)):
                        ref_p = _oracle_linear_vp_neg_r(
                            "poly", n_val, rs_p[i].item(), 1.5
                        )
                        rel_p = abs(got_p[i].item() - ref_p) / max(abs(ref_p), 1e-30)
                        self.assertLess(rel_p, 1e-11)

            # CondOT -> Cosine at r = -1.0 avoids dividing by sigma_r ~ 1.2e-16.
            with self.subTest(device=dev, pair="CondOT->Cosine_r_neg1"):
                x_c = torch.tensor([[1.5]], device=dev, dtype=torch.float64)
                r_c = torch.tensor([-1.0], device=dev, dtype=torch.float64)
                got_c = ScheduleTransformedModel(
                    model, CondOTScheduler(), CosineScheduler()
                )(x_c, r_c).item()
                # Exact analytic limit as r -> -1 for CondOT -> Cosine:
                # alpha_r = -1, sigma_r = 0, d_alpha_r = 0, d_sigma_r = pi/2,
                # t_r = 1, s_r = -1, dt_r = pi/2, d_log_s_r = -pi/2,
                # u_1(-x) = 1.3 * (-1.5) + 0.7 * 1 + 0.5 = -0.75,
                # u_r = (-pi/2) * 1.5 + (-1) * (pi/2) * (-0.75) = -0.375 * pi.
                expected_c = -0.375 * math.pi
                torch.testing.assert_close(got_c, expected_c, rtol=1e-12, atol=1e-12)

    def test_exact_nan_at_r_neg_one_across_schedulers_dtypes_and_subclasses(
        self,
    ) -> None:
        """All non-identity orig -> LinearVP return exact NaN at r = -1; identity stays finite."""
        model = _AffineField()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        xs8 = torch.tensor(
            [[-3.0], [-1.0], [-0.5], [-0.25], [0.25], [0.5], [1.0], [3.0]],
            dtype=torch.float64,
        )
        non_identity_origs: List[Tuple[str, Scheduler]] = [
            ("CondOT", CondOTScheduler()),
            ("Poly0.25", PolynomialConvexScheduler(0.25)),
            ("Poly0.5", PolynomialConvexScheduler(0.5)),
            ("Poly1.0", PolynomialConvexScheduler(1.0)),
            ("Poly1.5", PolynomialConvexScheduler(1.5)),
            ("Poly2.0", PolynomialConvexScheduler(2.0)),
            ("Poly3.0", PolynomialConvexScheduler(3.0)),
            ("Poly8.0", PolynomialConvexScheduler(8.0)),
            ("Cosine", CosineScheduler()),
            ("VP", VPScheduler(0.1, 20.0)),
            ("VP0", VPScheduler(0.0, 20.0)),
            ("VPdec", VPScheduler(20.0, 0.1)),
            ("QuadConvex", _QuadConvex()),
        ]

        for dev in devices:
            for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
                x_d = xs8.to(device=dev, dtype=dt)
                r_m1 = torch.full((8,), -1.0, device=dev, dtype=dt)
                for new_name, new_s in (
                    ("LinearVP", LinearVPScheduler()),
                    ("SubLinearVP", _SubLinearVP()),
                ):
                    for orig_name, orig_s in non_identity_origs:
                        with self.subTest(
                            device=dev, dtype=dt, orig=orig_name, new=new_name
                        ):
                            stm = ScheduleTransformedModel(model, orig_s, new_s)
                            out = stm(x_d, r_m1)
                            self.assertTrue(torch.isnan(out).all())
                            # Also check 0-D scalar r = -1.0
                            out_0d = stm(
                                x_d[:1], torch.tensor(-1.0, device=dev, dtype=dt)
                            )
                            self.assertTrue(torch.isnan(out_0d).all())

            # Half-precision r = -0.9999999 rounds to -1.0 and gives exact NaN.
            for dt_half in (torch.float16, torch.bfloat16):
                r_round = torch.tensor([-0.9999999], device=dev, dtype=dt_half)
                self.assertEqual(r_round.item(), -1.0)
                x_h = torch.tensor([[1.0]], device=dev, dtype=dt_half)
                for orig_s in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(2.0),
                    CosineScheduler(),
                    VPScheduler(0.1, 20.0),
                ):
                    out_h = ScheduleTransformedModel(
                        model, orig_s, LinearVPScheduler()
                    )(x_h, r_round)
                    self.assertTrue(torch.isnan(out_h).all())

            # Identity LinearVP -> LinearVP remains exact finite pass-through at r = -1.0.
            x_id = xs8.to(device=dev, dtype=torch.float64)
            r_id = torch.full((8,), -1.0, device=dev, dtype=torch.float64)
            out_id = ScheduleTransformedModel(
                model, LinearVPScheduler(), LinearVPScheduler()
            )(x_id, r_id)
            torch.testing.assert_close(out_id, model(x_id, r_id), rtol=0.0, atol=0.0)

            # VP(0, 20) -> LinearVP: r = -1.0 is NaN while r = +1.0 stays +inf,
            # and complex r does not crash on real-only comparisons.
            x_vp0 = torch.tensor([[1.5], [1.5]], device=dev, dtype=torch.float64)
            r_vp0 = torch.tensor([-1.0, 1.0], device=dev, dtype=torch.float64)
            out_vp0 = ScheduleTransformedModel(
                model, VPScheduler(0.0, 20.0), LinearVPScheduler()
            )(x_vp0, r_vp0)
            self.assertTrue(torch.isnan(out_vp0[0]).all())
            self.assertTrue(torch.isposinf(out_vp0[1]).all())
            for cdt in (torch.complex64, torch.complex128):
                with self.subTest(device=dev, complex_dtype=cdt):
                    r_cplx = torch.tensor([0.5 + 0.0j], device=dev, dtype=cdt)
                    x_cplx = torch.tensor([[1.5]], device=dev, dtype=torch.float32)
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            category=UserWarning,
                            message="Casting complex values to real",
                        )
                        out_cplx = ScheduleTransformedModel(
                            model, VPScheduler(0.0, 20.0), LinearVPScheduler()
                        )(x_cplx, r_cplx)
                    self.assertTrue(torch.isfinite(out_cplx).all())

    def test_cross_row_ad_isolation_and_compile_fx_vmap_parity(self) -> None:
        """r = -1 and VP r < 0 rows isolate reverse AD, JVP, forward_ad, compile, make_fx, and vmap."""
        model = _AffineField()
        stateless = _StatelessField()
        lvp = LinearVPScheduler()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        origs: List[Tuple[str, Scheduler]] = [
            ("CondOT", CondOTScheduler()),
            ("Poly0.5", PolynomialConvexScheduler(0.5)),
            ("Poly1.0", PolynomialConvexScheduler(1.0)),
            ("Poly2.0", PolynomialConvexScheduler(2.0)),
            ("Cosine", CosineScheduler()),
            ("VP", VPScheduler(0.1, 20.0)),
            ("VP0", VPScheduler(0.0, 20.0)),
            ("VPdec", VPScheduler(20.0, 0.1)),
            ("QuadConvex", _QuadConvex()),
        ]

        for dev in devices:
            for name, orig_s in origs:
                with self.subTest(device=dev, orig=name):
                    stm = ScheduleTransformedModel(model, orig_s, lvp)
                    x = torch.tensor(
                        [[1.5], [1.5]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    r = torch.tensor(
                        [-1.0, 0.5],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y = stm(x, r)
                    self.assertTrue(torch.isnan(y[0]).all())
                    self.assertTrue(torch.isfinite(y[1]).all())
                    gx, gr, gw = torch.autograd.grad(y[1].sum(), (x, r, model.w))
                    self.assertEqual(gx[0].item(), 0.0)
                    self.assertEqual(gr[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(gw).all())

                    x1 = x[1:2].detach().clone().requires_grad_(True)
                    r1 = r[1:2].detach().clone().requires_grad_(True)
                    y1 = stm(x1, r1)
                    gx1, gr1, gw1 = torch.autograd.grad(y1.sum(), (x1, r1, model.w))
                    torch.testing.assert_close(y[1:2], y1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gx[1:2], gx1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gr[1:2], gr1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gw, gw1, rtol=0.0, atol=0.0)

                    jv = torch.func.jvp(
                        lambda rr: stm(x.detach(), rr),
                        (r.detach(),),
                        (torch.ones_like(r),),
                    )[1]
                    self.assertEqual(jv[0, 0].item(), 0.0)
                    torch.testing.assert_close(jv[1, 0], gr1[0], rtol=1e-12, atol=1e-12)

                    with torch.autograd.forward_ad.dual_level():
                        r_dual = torch.autograd.forward_ad.make_dual(
                            r.detach(), torch.ones_like(r)
                        )
                        y_dual = stm(x.detach(), r_dual)
                        _, yt = torch.autograd.forward_ad.unpack_dual(y_dual)
                        if yt is None:
                            self.fail("Expected non-None forward_ad tangent")
                        self.assertEqual(yt[0, 0].item(), 0.0)
                        torch.testing.assert_close(
                            yt[1, 0], gr1[0], rtol=1e-12, atol=1e-12
                        )

                    if name.startswith("VP"):
                        for neg_r0 in (-0.5, -1e-200):
                            r_neg = torch.tensor(
                                [neg_r0, 0.5],
                                device=dev,
                                dtype=torch.float64,
                                requires_grad=True,
                            )
                            yn = stm(x, r_neg)
                            self.assertTrue(torch.isnan(yn[0]).all())
                            gxn, grn, gwn = torch.autograd.grad(
                                yn[1].sum(), (x, r_neg, model.w)
                            )
                            self.assertEqual(gxn[0].item(), 0.0)
                            self.assertEqual(grn[0].item(), 0.0)
                            torch.testing.assert_close(
                                grn[1:2], gr1, rtol=0.0, atol=0.0
                            )
                            torch.testing.assert_close(gwn, gw1, rtol=0.0, atol=0.0)

                        # Shared upstream r tensor must not be poisoned by a small negative row.
                        r_shared = torch.tensor(
                            0.0, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        offsets = torch.tensor(
                            [-1e-200, 0.5], device=dev, dtype=torch.float64
                        )
                        y_sh = stm(x, r_shared + offsets)
                        (g_sh,) = torch.autograd.grad(y_sh[1].sum(), (r_shared,))
                        torch.testing.assert_close(g_sh, gr1[0], rtol=0.0, atol=0.0)

            # Tiny beta_min VP(1e-200, 20.0) -> LinearVP: sqrt_disc_unscaled == b
            # squares to 0.0 on r <= 0 unless masked on nonpos_a0.
            with self.subTest(device=dev, orig="VP_tiny_beta_min"):
                stm_tiny = ScheduleTransformedModel(
                    model, VPScheduler(1e-200, 20.0), lvp
                )
                x_t2 = torch.tensor(
                    [[1.5], [1.5]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                for neg_val in (-1.0, -0.5, 0.0):
                    r_t2 = torch.tensor(
                        [neg_val, 0.5],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y_t2 = stm_tiny(x_t2, r_t2)
                    self.assertTrue(torch.isnan(y_t2[0]).all())
                    self.assertTrue(torch.isfinite(y_t2[1]).all())
                    gx_t2, gr_t2, gw_t2 = torch.autograd.grad(
                        y_t2[1].sum(), (x_t2, r_t2, model.w)
                    )
                    self.assertEqual(gx_t2[0].item(), 0.0)
                    self.assertEqual(gr_t2[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(gr_t2[1]).all())
                    self.assertTrue(torch.isfinite(gw_t2).all())

            # t >= 0 model (sqrt(t)): r = -1.0 must be masked before self.model so
            # Cosine -> LinearVP (whose raw t_acc is -1.0) never leaks NaN into
            # x.grad[0], r.grad[0], or shared model parameter w.grad.
            sqrt_model = _SqrtTField()
            for sqrt_name, sqrt_orig in (
                ("Cosine", CosineScheduler()),
                ("CondOT", CondOTScheduler()),
                ("Poly2.0", PolynomialConvexScheduler(2.0)),
                ("VP", VPScheduler(0.1, 20.0)),
            ):
                with self.subTest(device=dev, sqrt_t_orig=sqrt_name):
                    stm_sq = ScheduleTransformedModel(sqrt_model, sqrt_orig, lvp)
                    x_sq = torch.tensor(
                        [[1.5], [2.5]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    r_sq = torch.tensor(
                        [-1.0, 0.5],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y_sq = stm_sq(x_sq, r_sq)
                    self.assertTrue(torch.isnan(y_sq[0]).all())
                    self.assertTrue(torch.isfinite(y_sq[1]).all())
                    gx_sq, gr_sq, gw_sq = torch.autograd.grad(
                        y_sq[1].sum(), (x_sq, r_sq, sqrt_model.w)
                    )
                    self.assertEqual(gx_sq[0].item(), 0.0)
                    self.assertEqual(gr_sq[0].item(), 0.0)
                    self.assertTrue(torch.isfinite(gw_sq).all())

                    x_sq1 = x_sq[1:2].detach().clone().requires_grad_(True)
                    r_sq1 = r_sq[1:2].detach().clone().requires_grad_(True)
                    y_sq1 = stm_sq(x_sq1, r_sq1)
                    gx_sq1, gr_sq1, gw_sq1 = torch.autograd.grad(
                        y_sq1.sum(), (x_sq1, r_sq1, sqrt_model.w)
                    )
                    torch.testing.assert_close(y_sq[1:2], y_sq1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gx_sq[1:2], gx_sq1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gr_sq[1:2], gr_sq1, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(gw_sq, gw_sq1, rtol=0.0, atol=0.0)

        # Fullgraph torch.compile, all 6 make_fx modes, and torch.func.vmap parity.
        x_t = torch.tensor([[1.5], [1.5], [1.5]], dtype=torch.float64)
        r_t = torch.tensor([-1.0, -0.8, 0.5], dtype=torch.float64)
        for name, orig_s in (
            ("CondOT", CondOTScheduler()),
            ("Poly2.0", PolynomialConvexScheduler(2.0)),
            ("Cosine", CosineScheduler()),
            ("VP", VPScheduler(0.1, 20.0)),
            ("VP0", VPScheduler(0.0, 20.0)),
        ):
            with self.subTest(trace_orig=name):
                stm_s = ScheduleTransformedModel(stateless, orig_s, lvp)
                ref = stm_s(x_t, r_t)
                compiled = torch.compile(stm_s, backend="aot_eager", fullgraph=True)
                try:
                    out_c = compiled(x_t, r_t)
                finally:
                    torch._dynamo.reset()
                self.assertTrue(_bitwise_equal(ref, out_c))

                for mode in ("real", "fake", "symbolic"):
                    for pre in (False, True):
                        gm = make_fx(
                            lambda xx, rr: stm_s(xx, rr),
                            tracing_mode=mode,
                            pre_dispatch=pre,
                        )(x_t, r_t)
                        self.assertTrue(_bitwise_equal(ref, gm(x_t, r_t)))

                out_v = torch.func.vmap(lambda xx, rr: stm_s(xx, rr))(x_t, r_t)
                self.assertTrue(_bitwise_equal(ref, out_v))

    def _assert_nan_rows_isolated(
        self, stm: ScheduleTransformedModel, model: ModelWrapper, offsets: Tensor
    ) -> None:
        """All rows but the last return NaN; the last row's gradients equal the row alone."""
        dev, dt = offsets.device, offsets.dtype
        x0 = torch.full((1, 2), 1.5, device=dev, dtype=dt, requires_grad=True)
        z = torch.zeros((), device=dev, dtype=dt, requires_grad=True)
        y = stm(x0.expand(offsets.numel(), 2), z + offsets)
        self.assertTrue(torch.isnan(y[:-1]).all())
        w = cast(Tensor, model.w)
        gz, gx, gw = torch.autograd.grad(y[-1].sum(), (z, x0, w))
        x1 = x0.detach().clone().requires_grad_(True)
        z1 = torch.zeros((), device=dev, dtype=dt, requires_grad=True)
        y1 = stm(x1, z1 + offsets[-1:])
        gz1, gx1, gw1 = torch.autograd.grad(y1.sum(), (z1, x1, w))
        self.assertTrue(torch.isfinite(gz1).all())
        torch.testing.assert_close(y[-1:], y1, rtol=0.0, atol=0.0)
        torch.testing.assert_close(gz, gz1, rtol=0.0, atol=0.0)
        torch.testing.assert_close(gx, gx1, rtol=0.0, atol=0.0)
        torch.testing.assert_close(gw, gw1, rtol=0.0, atol=0.0)

    def test_nan_rows_isolated_for_custom_inverses_eps_models_and_negative_kappa(
        self,
    ) -> None:
        """r = -1 rows and Poly rows without a real t_r return NaN in isolation."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        origs: List[Tuple[str, Scheduler]] = [
            ("RevQuadConvex", _RevQuadConvex()),
            ("LinearVPLike", _LinearVPLike()),
            ("Poly2.0", PolynomialConvexScheduler(2.0)),
            ("CondOT", CondOTScheduler()),
            ("Cosine", CosineScheduler()),
            ("VP", VPScheduler(0.1, 20.0)),
        ]
        for dev in devices:
            # r = +1 keeps the signed limit -inf * (x - u(x, 1)); only r = -1 rows
            # change (u(x, 0.5) would flip the sign for x = -3.5).
            with self.subTest(device=dev, r_one_signed_limit=True):
                stm1 = ScheduleTransformedModel(
                    _AffineField(), CondOTScheduler(), LinearVPScheduler()
                )
                out1 = stm1(
                    torch.tensor([[-3.5]], device=dev, dtype=torch.float64),
                    torch.tensor([1.0], device=dev, dtype=torch.float64),
                )
                self.assertTrue(torch.isposinf(out1).all())
            for dt in (torch.float64, torch.float32):
                r_neg1 = torch.tensor([-1.0, 0.5], device=dev, dtype=dt)
                for name, orig_s in origs:
                    for model in (
                        _AffineField(),
                        _EpsVelocityField(),
                        _X1VelocityField(),
                    ):
                        with self.subTest(
                            device=dev, dtype=dt, orig=name, model=type(model).__name__
                        ):
                            stm = ScheduleTransformedModel(
                                model, orig_s, LinearVPScheduler()
                            )
                            self._assert_nan_rows_isolated(stm, model, r_neg1)
                # kappa = r / (r + sqrt(1 - r^2)) < 0 on (-1/sqrt(2), 0): t^n has no
                # real t_r for n != 1 (1/n = 2 and 4 gave finite values before).
                r_kneg = torch.tensor([-0.5, -0.1, 0.5], device=dev, dtype=dt)
                for n_val in (0.25, 0.5, 0.75, 1.5, 2.0, 3.0):
                    with self.subTest(device=dev, dtype=dt, poly_negative_kappa=n_val):
                        model = _AffineField()
                        stm = ScheduleTransformedModel(
                            model, PolynomialConvexScheduler(n_val), LinearVPScheduler()
                        )
                        self._assert_nan_rows_isolated(stm, model, r_kneg)


if __name__ == "__main__":
    unittest.main()
