# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch

from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper, unsqueeze_to_match


class _ExactGaussianVelocity(ModelWrapper):
    """Exact velocity field for a deterministic coupling X_t = alpha_t * target + sigma_t * (target - 1)."""

    def __init__(self, scheduler, target: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.scheduler = scheduler
        self.target = target

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        out = self.scheduler(t)
        d_alpha_t = unsqueeze_to_match(out.d_alpha_t, x)
        d_sigma_t = unsqueeze_to_match(out.d_sigma_t, x)
        x_0 = self.target - 1.0
        return d_alpha_t * self.target + d_sigma_t * x_0


class TestScheduleTransformEndpoints(unittest.TestCase):
    """Regression tests for ScheduleTransformedModel stability at r = 1.0 and under RK4."""

    def test_endpoint_r_one_matches_closed_form_without_nan(self) -> None:
        for dtype, atol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            for new_sched in (
                CondOTScheduler(),
                PolynomialConvexScheduler(n=2.0),
                PolynomialConvexScheduler(n=3.0),
            ):
                with self.subTest(dtype=dtype, new_scheduler=type(new_sched).__name__):
                    orig_sched = CosineScheduler()
                    target = torch.tensor([[2.0, -1.5, 0.5]], dtype=dtype)
                    x_0 = target - 1.0
                    base_model = _ExactGaussianVelocity(orig_sched, target)
                    st_model = ScheduleTransformedModel(
                        velocity_model=base_model,
                        original_scheduler=orig_sched,
                        new_scheduler=new_sched,
                    )
                    r = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=dtype)
                    r_out = new_sched(r)
                    # X_r along the transformed path for each time in r.
                    x_r = r_out.alpha_t[:, None] * target + r_out.sigma_t[:, None] * x_0
                    expected_u_r = (
                        r_out.d_alpha_t[:, None] * target
                        + r_out.d_sigma_t[:, None] * x_0
                    )
                    actual_u_r = st_model(x=x_r, t=r)
                    self.assertTrue(torch.isfinite(actual_u_r).all())
                    torch.testing.assert_close(
                        actual_u_r, expected_u_r, rtol=0.0, atol=atol
                    )

    def test_rk4_ode_integration_to_r_one_and_backward_likelihood_stay_finite(
        self,
    ) -> None:
        orig_sched = CosineScheduler()
        new_sched = CondOTScheduler()
        target = torch.tensor([[1.5, -0.5]], dtype=torch.float64)
        x_0 = target - 1.0
        base_model = _ExactGaussianVelocity(orig_sched, target)
        st_model = ScheduleTransformedModel(
            velocity_model=base_model,
            original_scheduler=orig_sched,
            new_scheduler=new_sched,
        )
        solver = ODESolver(velocity_model=st_model)

        # Forward RK4 evaluates r = 1.0 on the final step; must match target without NaN.
        x_1_hat = solver.sample(
            x_init=x_0,
            step_size=0.1,
            method="rk4",
            time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
        assert isinstance(x_1_hat, torch.Tensor)
        self.assertTrue(torch.isfinite(x_1_hat).all())
        torch.testing.assert_close(x_1_hat, target, rtol=0.0, atol=1e-6)

        # Backward compute_likelihood starts at r = 1.0; must stay finite.
        x_0_rec, log_p = solver.compute_likelihood(
            x_1=target,
            log_p0=lambda x: -0.5 * x.square().sum(dim=-1),
            step_size=0.1,
            method="rk4",
            time_grid=torch.tensor([1.0, 0.0], dtype=torch.float64),
            exact_divergence=True,
        )
        assert isinstance(x_0_rec, torch.Tensor)
        self.assertTrue(torch.isfinite(x_0_rec).all())
        self.assertTrue(torch.isfinite(log_p).all())
        torch.testing.assert_close(x_0_rec, x_0, rtol=0.0, atol=1e-5)

    def test_alpha_sigma_handoff_matches_closed_form_and_vp_jvp_at_r_one(self) -> None:
        # 1. Exact closed-form u and grad_x across the r = 0.5 handoff (alpha_r == sigma_r).
        orig_sched = CosineScheduler()
        new_sched = CondOTScheduler()
        target = torch.tensor([[2.0, -1.5]], dtype=torch.float64)
        x_0 = target - 1.0
        base_model = _ExactGaussianVelocity(orig_sched, target)
        st_model = ScheduleTransformedModel(
            velocity_model=base_model,
            original_scheduler=orig_sched,
            new_scheduler=new_sched,
        )
        r_mid = torch.tensor([0.49, 0.5, 0.51], dtype=torch.float64, requires_grad=True)
        r_out = new_sched(r_mid.detach())
        x_mid = (
            r_out.alpha_t[:, None] * target + r_out.sigma_t[:, None] * x_0
        ).requires_grad_(True)
        u_mid = st_model(x=x_mid, t=r_mid)
        expected_u = r_out.d_alpha_t[:, None] * target + r_out.d_sigma_t[:, None] * x_0
        torch.testing.assert_close(u_mid, expected_u, rtol=0.0, atol=1e-12)
        (gx_mid,) = torch.autograd.grad(u_mid.sum(), (x_mid,), retain_graph=True)
        # d_log_s_r(r) = d/dr log(hypot(r, 1 - r)) = (2r - 1) / (r^2 + (1 - r)^2)
        # (since Cosine has unit norm so s_r = hypot(alpha_r, sigma_r)).
        r_vals = r_mid.detach()
        expected_gx = ((2.0 * r_vals - 1.0) / (r_vals**2 + (1.0 - r_vals) ** 2))[
            :, None
        ].expand_as(x_mid)
        torch.testing.assert_close(gx_mid, expected_gx, rtol=0.0, atol=1e-12)

        # 2. Backward and forward-mode JVP at r = 1 for LinearVP, VP(0.1, 20), VP(0, 20) -> CondOT
        # and built-in identity transforms VP -> VP and LinearVP -> LinearVP.
        class XPlusT(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        eps = 1e-6
        vp_cases = (
            ("LinearVP->CondOT", LinearVPScheduler(), CondOTScheduler()),
            ("VP(0.1,20)->CondOT", VPScheduler(0.1, 20.0), CondOTScheduler()),
            ("VP(0,20)->CondOT", VPScheduler(0.0, 20.0), CondOTScheduler()),
            ("VP->VP", VPScheduler(0.1, 20.0), VPScheduler(0.1, 20.0)),
            ("LinearVP->LinearVP", LinearVPScheduler(), LinearVPScheduler()),
        )
        for dev in devices:
            x_pt = torch.full((1, 1), 0.3, device=dev, dtype=torch.float64)
            r1 = torch.ones(1, device=dev, dtype=torch.float64)
            for name, orig_s, new_s in vp_cases:
                with self.subTest(case=name, device=dev):
                    st_vp = ScheduleTransformedModel(XPlusT(), orig_s, new_s)

                    def eval_fn(rr: torch.Tensor) -> torch.Tensor:
                        return st_vp(x=x_pt, t=rr).squeeze()

                    r_req = r1.clone().requires_grad_(True)
                    val = eval_fn(r_req)
                    (g_bwd,) = torch.autograd.grad(val, (r_req,))
                    jvp_val = torch.func.jvp(eval_fn, (r1,), (torch.ones_like(r1),))[1]
                    fd = (eval_fn(r1) - eval_fn(r1 - eps)) / eps

                    self.assertTrue(torch.isfinite(val).all())
                    self.assertTrue(torch.isfinite(g_bwd).all())
                    self.assertTrue(torch.isfinite(jvp_val).all())
                    torch.testing.assert_close(
                        g_bwd.squeeze(), jvp_val.squeeze(), rtol=0.0, atol=1e-10
                    )
                    torch.testing.assert_close(
                        jvp_val.squeeze(), fd.squeeze(), rtol=0.0, atol=1e-3
                    )

    def test_backward_dr_at_endpoint_r_one_for_condot_and_cosine_pairs(self) -> None:
        class LinearXTModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for orig_cls, new_cls in (
                (CondOTScheduler, CondOTScheduler),
                (CosineScheduler, CosineScheduler),
                (CondOTScheduler, CosineScheduler),
                (CosineScheduler, CondOTScheduler),
            ):
                with self.subTest(
                    device=dev, orig=orig_cls.__name__, new=new_cls.__name__
                ):
                    st_model = ScheduleTransformedModel(
                        velocity_model=LinearXTModel(),
                        original_scheduler=orig_cls(),
                        new_scheduler=new_cls(),
                    )
                    x = torch.ones((2, 1), device=dev, dtype=torch.float64)
                    r = torch.tensor(
                        [0.75, 1.0],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    y = st_model(x=x, t=r)
                    (grad_r,) = torch.autograd.grad(y.sum(), (r,))
                    self.assertTrue(torch.isfinite(y).all())
                    self.assertTrue(torch.isfinite(grad_r).all())
                    if orig_cls is new_cls:
                        torch.testing.assert_close(
                            y,
                            torch.tensor(
                                [[1.75], [2.0]], device=dev, dtype=torch.float64
                            ),
                            rtol=0.0,
                            atol=1e-12,
                        )
                        torch.testing.assert_close(
                            grad_r,
                            torch.tensor([1.0, 1.0], device=dev, dtype=torch.float64),
                            rtol=0.0,
                            atol=1e-12,
                        )

    def test_linear_vp_to_cosine_near_endpoint_and_custom_subclass_identity(
        self,
    ) -> None:
        class LinearXTModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        class CosineSquaredScheduler(CosineScheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                base = super().__call__(t * t)
                return SchedulerOutput(
                    alpha_t=base.alpha_t,
                    sigma_t=base.sigma_t,
                    d_alpha_t=base.d_alpha_t * (2.0 * t),
                    d_sigma_t=base.d_sigma_t * (2.0 * t),
                )

            def snr_inverse(self, snr: torch.Tensor) -> torch.Tensor:
                return torch.sqrt(super().snr_inverse(snr))

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        r_val = 0.9998
        angle = 0.5 * math.pi * r_val
        expected_v = (0.5 * math.pi) * math.cos(angle) * (1.0 + math.sin(angle))
        expected_dv = ((0.5 * math.pi) ** 2) * (
            math.cos(angle) ** 2 - math.sin(angle) * (1.0 + math.sin(angle))
        )

        for dev in devices:
            for dtype, v_atol, g_atol in (
                (torch.float32, 1e-6, 1e-4),
                (torch.float64, 1e-12, 1e-12),
            ):
                with self.subTest(case="linear_vp_to_cosine", device=dev, dtype=dtype):
                    st_lvp = ScheduleTransformedModel(
                        velocity_model=LinearXTModel(),
                        original_scheduler=LinearVPScheduler(),
                        new_scheduler=CosineScheduler(),
                    )
                    x = torch.ones((1, 1), device=dev, dtype=dtype)
                    r = torch.tensor(
                        [r_val], device=dev, dtype=dtype, requires_grad=True
                    )
                    v = st_lvp(x=x, t=r)
                    (dv,) = torch.autograd.grad(v.sum(), (r,))
                    self.assertTrue(torch.isfinite(v).all())
                    self.assertTrue(torch.isfinite(dv).all())
                    torch.testing.assert_close(
                        v,
                        torch.tensor([[expected_v]], device=dev, dtype=dtype),
                        rtol=0.0,
                        atol=v_atol,
                    )
                    torch.testing.assert_close(
                        dv,
                        torch.tensor([expected_dv], device=dev, dtype=dtype),
                        rtol=0.0,
                        atol=g_atol,
                    )

            with self.subTest(case="cosine_subclass_identity", device=dev):
                sub_sched = CosineSquaredScheduler()
                st_sub = ScheduleTransformedModel(
                    velocity_model=LinearXTModel(),
                    original_scheduler=sub_sched,
                    new_scheduler=sub_sched,
                )
                x = torch.ones((1, 1), device=dev, dtype=torch.float64)
                r = torch.tensor(
                    [0.5], device=dev, dtype=torch.float64, requires_grad=True
                )
                v = st_sub(x=x, t=r)
                (dv,) = torch.autograd.grad(v.sum(), (r,))
                torch.testing.assert_close(
                    v,
                    torch.tensor([[1.5]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    dv,
                    torch.tensor([1.0], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

    def test_fp16_full_image_reduction_backward_does_not_overflow(self) -> None:
        class LinearXTImageModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + t[:, None, None, None]

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cases = (
            (
                "condot_identity_0125",
                CondOTScheduler(),
                (1, 4, 64, 64),
                0.125,
                1.125,
                16384.0,
            ),
            (
                "condot_identity_05",
                CondOTScheduler(),
                (1, 4, 64, 64),
                0.5,
                1.5,
                16384.0,
            ),
            (
                "condot_to_poly2",
                PolynomialConvexScheduler(n=2.0),
                (1, 3, 64, 64),
                0.5,
                1.25,
                43008.0,
            ),
        )
        for dev in devices:
            for name, new_sched, shape, r_val, exp_val, exp_grad in cases:
                with self.subTest(device=dev, case=name):
                    st = ScheduleTransformedModel(
                        velocity_model=LinearXTImageModel(),
                        original_scheduler=CondOTScheduler(),
                        new_scheduler=new_sched,
                    )
                    x = torch.ones(shape, device=dev, dtype=torch.float16)
                    r = torch.tensor(
                        [r_val], device=dev, dtype=torch.float16, requires_grad=True
                    )
                    out = st(x=x, t=r)
                    self.assertEqual(out.dtype, torch.float16)
                    torch.testing.assert_close(
                        out,
                        torch.full(shape, exp_val, device=dev, dtype=torch.float16),
                        rtol=0.0,
                        atol=1e-3,
                    )
                    (grad_r,) = torch.autograd.grad(out.sum(), (r,))
                    self.assertTrue(torch.isfinite(grad_r).all())
                    torch.testing.assert_close(
                        grad_r,
                        torch.tensor([exp_grad], device=dev, dtype=torch.float16),
                        rtol=0.0,
                        atol=0.0,
                    )

    def test_higher_precision_model_output_is_not_narrowed(self) -> None:
        class DoubleLargeModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x.double() * 1e50

        st = ScheduleTransformedModel(
            velocity_model=DoubleLargeModel(),
            original_scheduler=CondOTScheduler(),
            new_scheduler=CondOTScheduler(),
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                x = torch.ones((2, 1), device=dev, dtype=torch.float32)
                t = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float32)
                out = st(x=x, t=t)
                self.assertEqual(out.dtype, torch.float64)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(
                    out,
                    torch.tensor([[1e50], [1e50]], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=0.0,
                )

    def test_fp16_model_weights_compat_and_fp32_time_large_image_broadcast(
        self,
    ) -> None:
        class HalfStrictTimeModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())
                self.seen_t_dtype: torch.dtype | None = None

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                self.seen_t_dtype = t.dtype
                if t.dtype != torch.float16:
                    raise RuntimeError(f"Expected float16 t, got {t.dtype}")
                return x + t[:, None]

        class TimeOnlyBroadcast(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return t[:, None, None, None].expand_as(x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(case="fp16_linear_model_compat", device=dev):
                st_half = ScheduleTransformedModel(
                    velocity_model=HalfStrictTimeModel(),
                    original_scheduler=CondOTScheduler(),
                    new_scheduler=CosineScheduler(),
                )
                x_h = torch.ones((2, 1), device=dev, dtype=torch.float16)
                r_h = torch.tensor([0.25, 1.0], device=dev, dtype=torch.float16)
                out_h = st_half(x=x_h, t=r_h)
                self.assertEqual(out_h.dtype, torch.float16)
                self.assertTrue(torch.isfinite(out_h).all())

            with self.subTest(case="fp32_time_large_image_grad", device=dev):
                st_big = ScheduleTransformedModel(
                    velocity_model=TimeOnlyBroadcast(),
                    original_scheduler=CondOTScheduler(),
                    new_scheduler=PolynomialConvexScheduler(n=2.0),
                )
                x_big = torch.zeros((1, 4, 256, 256), device=dev, dtype=torch.float16)
                r_f32 = torch.tensor(
                    [0.1875], device=dev, dtype=torch.float32, requires_grad=True
                )
                out_big = st_big(x=x_big, t=r_f32)
                (g_big,) = torch.autograd.grad(out_big.sum(), (r_f32,))
                self.assertTrue(torch.isfinite(g_big).all())
                torch.testing.assert_close(
                    g_big,
                    torch.tensor([55296.0], device=dev, dtype=torch.float32),
                    rtol=0.0,
                    atol=1e-1,
                )

    def test_integer_inputs_promote_to_float_and_compile_avoids_promote_types(
        self,
    ) -> None:
        class XPlusTModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        class XOnlyModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x * 2

        st = ScheduleTransformedModel(
            velocity_model=XOnlyModel(),
            original_scheduler=CondOTScheduler(),
            new_scheduler=CosineScheduler(),
        )
        # Integer (x, t) must promote to float32 without truncating values.
        out_int = st(
            x=torch.tensor([[1, 2], [1, 2]], dtype=torch.int64),
            t=torch.tensor([0, 1], dtype=torch.int64),
        )
        self.assertEqual(out_int.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out_int).all())
        torch.testing.assert_close(
            out_int[0],
            torch.tensor([1.5 * math.pi, 3.0 * math.pi], dtype=torch.float32),
            rtol=0.0,
            atol=1e-5,
        )

        # Integer t honors torch.set_default_dtype(torch.float64).
        prev_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            st64 = ScheduleTransformedModel(
                XPlusTModel(), CondOTScheduler(), CosineScheduler()
            )
            for x_in in (
                torch.tensor([[1], [2]], dtype=torch.int64),
                torch.tensor([[1.0], [2.0]], dtype=torch.float64),
            ):
                out64 = st64(x=x_in, t=torch.tensor([0, 1], dtype=torch.int64))
                self.assertEqual(out64.dtype, torch.float64)
                torch.testing.assert_close(
                    out64.squeeze(-1),
                    torch.tensor([math.pi, 0.5 * math.pi], dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
        finally:
            torch.set_default_dtype(prev_default)

        # Full-graph compile must not invoke torch.promote_types (PyTorch 2.1 safety).
        orig_promote = torch.promote_types

        def _forbid(*args, **kwargs):
            raise AssertionError("torch.promote_types should not be called")

        torch.promote_types = _forbid  # type: ignore[assignment]
        try:
            torch._dynamo.reset()
            compiled = torch.compile(st, backend="aot_eager", fullgraph=True)
            for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                out_c = compiled(
                    torch.ones((1, 2), dtype=dt), torch.tensor([0.25], dtype=dt)
                )
                self.assertEqual(out_c.dtype, dt)
                self.assertTrue(torch.isfinite(out_c).all())
        finally:
            torch.promote_types = orig_promote
            torch._dynamo.reset()

    def test_builtin_identity_shortcut_preserves_r_grad_for_time_independent_model(
        self,
    ) -> None:
        class TimeIndepModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for sched in (
                CondOTScheduler(),
                CosineScheduler(),
                LinearVPScheduler(),
                VPScheduler(),
            ):
                with self.subTest(device=dev, scheduler=type(sched).__name__):
                    st = ScheduleTransformedModel(TimeIndepModel(), sched, sched)
                    x = torch.tensor(
                        [[0.3], [0.3]],
                        device=dev,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    r = torch.tensor(
                        [0.35, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    u = st(x=x, t=r)
                    (gr,) = torch.autograd.grad(u.sum(), (r,))
                    torch.testing.assert_close(
                        gr, torch.zeros_like(r), rtol=0.0, atol=1e-12
                    )

    def test_decreasing_vp_discriminant_and_vp_to_vp_integrated_rate_matching(
        self,
    ) -> None:
        class ConstOneModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x)

        class XPlusTModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return x + unsqueeze_to_match(t, x)

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1) Decreasing VP(20, 0.005) -> CondOT at FP32 r = 0.006684697
            with self.subTest(case="decreasing_vp_fp32_discriminant", device=dev):
                st_dec = ScheduleTransformedModel(
                    ConstOneModel(),
                    VPScheduler(beta_min=20.0, beta_max=0.005),
                    CondOTScheduler(),
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
                r32 = torch.tensor(
                    [0.006684697],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                r_exact = float(r32.item())
                # Independent scalar float64 closed form:
                # u(r) = 2 * (1 - r) / (r * hypot(r, 1 - r) * sqrt(400 - 39.99 * T))
                s_ref = math.hypot(r_exact, 1.0 - r_exact)
                T_ref = math.log1p(((1.0 - r_exact) / r_exact) ** 2)
                disc_ref = 400.0 - 39.99 * T_ref
                u_ref = 2.0 * (1.0 - r_exact) / (r_exact * s_ref * math.sqrt(disc_ref))
                # Independent float64 central finite difference for du/dr at r_exact
                h = 1e-11

                def _u_scalar(rv: float) -> float:
                    sv = math.hypot(rv, 1.0 - rv)
                    Tv = math.log1p(((1.0 - rv) / rv) ** 2)
                    dv = 400.0 - 39.99 * Tv
                    return 2.0 * (1.0 - rv) / (rv * sv * math.sqrt(dv))

                du_ref = (_u_scalar(r_exact + h) - _u_scalar(r_exact - h)) / (2.0 * h)

                y = st_dec(x=x0, t=r32)
                (g_rev,) = torch.autograd.grad(y.sum(), (r32,))
                jvp_out = torch.func.jvp(
                    lambda z: st_dec(x=x0, t=z),
                    (r32.detach(),),
                    (torch.ones_like(r32),),
                )
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(torch.isfinite(g_rev).all())
                self.assertTrue(torch.isfinite(jvp_out[1]).all())
                torch.testing.assert_close(y.item(), u_ref, rtol=1e-5, atol=0.0)
                torch.testing.assert_close(g_rev.item(), du_ref, rtol=1e-4, atol=0.0)
                torch.testing.assert_close(
                    jvp_out[1].item(), du_ref, rtol=1e-4, atol=0.0
                )

            # 2) Constant-rate VP(2, 2) -> VP(1, 1) at FP32 r = 1 - 2^-24 and r = 1.0:
            #    exact t = (1 + r) / 2, u = 0.5, reverse and JVP derivatives == 0.0.
            with self.subTest(case="constant_rate_vp_to_vp_near_one", device=dev):
                st_vp = ScheduleTransformedModel(
                    ConstOneModel(),
                    VPScheduler(beta_min=2.0, beta_max=2.0),
                    VPScheduler(beta_min=1.0, beta_max=1.0),
                )
                x0 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
                for r_val in (1.0 - 2.0**-24, 1.0):
                    r_t = torch.tensor(
                        [r_val], device=dev, dtype=torch.float32, requires_grad=True
                    )
                    y_vp = st_vp(x=x0, t=r_t)
                    (g_vp,) = torch.autograd.grad(y_vp.sum(), (r_t,))
                    jvp_vp = torch.func.jvp(
                        lambda z: st_vp(x=x0, t=z),
                        (r_t.detach(),),
                        (torch.ones_like(r_t),),
                    )
                    torch.testing.assert_close(
                        y_vp,
                        torch.tensor([[0.5]], device=dev, dtype=torch.float32),
                        rtol=0.0,
                        atol=1e-7,
                    )
                    torch.testing.assert_close(
                        g_vp, torch.zeros_like(r_t), rtol=0.0, atol=1e-7
                    )
                    torch.testing.assert_close(
                        jvp_vp[1],
                        torch.zeros_like(y_vp),
                        rtol=0.0,
                        atol=1e-7,
                    )

            # 3) Unequal VP(0.1, 20) -> VP(0.2, 10) and VP(0, 20) -> VP(0, 10) at r = 1.0
            with self.subTest(case="unequal_vp_to_vp_at_r_one", device=dev):
                st_uneq = ScheduleTransformedModel(
                    XPlusTModel(),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    VPScheduler(beta_min=0.2, beta_max=10.0),
                )
                x = torch.tensor([[0.3]], device=dev, dtype=torch.float64)
                r1 = torch.tensor(
                    [1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                y1 = st_uneq(x=x, t=r1)
                (g1,) = torch.autograd.grad(y1.sum(), (r1,))
                torch.testing.assert_close(
                    y1,
                    torch.tensor([[2.6]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                self.assertTrue(torch.isfinite(g1).all())

                st_zero = ScheduleTransformedModel(
                    ConstOneModel(),
                    VPScheduler(beta_min=0.0, beta_max=20.0),
                    VPScheduler(beta_min=0.0, beta_max=10.0),
                )
                y0 = st_zero(x=x, t=r1)
                (g0,) = torch.autograd.grad(y0.sum(), (r1,))
                torch.testing.assert_close(
                    y0,
                    torch.tensor([[math.sqrt(0.5)]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    g0, torch.zeros_like(r1), rtol=0.0, atol=1e-12
                )

                # VP(0, 20) -> VP(0.1, 20) exercises the b_o == 0, b_n > 0 VP-to-VP branch.
                st_zero_pos = ScheduleTransformedModel(
                    XPlusTModel(),
                    VPScheduler(beta_min=0.0, beta_max=20.0),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                )
                r_zp = torch.tensor([0.5, 0.9], device=dev, dtype=torch.float64)
                y_zp = st_zero_pos(
                    x=torch.full((2, 1), 0.3, device=dev, dtype=torch.float64),
                    t=r_zp,
                ).squeeze(-1)
                expected_zp = []
                for rv in (0.5, 0.9):
                    T_v = 0.1 * (1.0 - rv) + 9.95 * (1.0 - rv) ** 2
                    q_v = math.sqrt(T_v / 10.0)
                    dt_v = (0.1 + 19.9 * (1.0 - rv)) / (20.0 * q_v)
                    expected_zp.append(dt_v * (0.3 + 1.0 - q_v))
                torch.testing.assert_close(
                    y_zp,
                    torch.tensor(expected_zp, device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

                # Unit-norm LinearVP <-> VP(2, 2) backward & JVP at 1 - 1 ulp and 1 - 16 ulp.
                unit_cases = (
                    (
                        "lvp_to_vp",
                        LinearVPScheduler(),
                        VPScheduler(2.0, 2.0),
                        lambda rv: 0.3 * math.exp(rv - 1.0)
                        + 2.0 * math.exp(2.0 * (rv - 1.0)),
                    ),
                    (
                        "vp_to_lvp",
                        VPScheduler(2.0, 2.0),
                        LinearVPScheduler(),
                        lambda rv: -(0.3 + math.log(rv)) / (rv * rv),
                    ),
                )
                for cname, orig_u, new_u, exact_fn in unit_cases:
                    st_u = ScheduleTransformedModel(XPlusTModel(), orig_u, new_u)
                    for dt_u, ulp in (
                        (torch.float32, 2.0**-24),
                        (torch.float64, 2.0**-53),
                    ):
                        tol_u = 1e-4 if dt_u == torch.float32 else 1e-10
                        for k_u in (1, 16):
                            r_u = torch.tensor(
                                [1.0 - k_u * ulp],
                                device=dev,
                                dtype=dt_u,
                                requires_grad=True,
                            )
                            x_u = torch.full((1, 1), 0.3, device=dev, dtype=dt_u)
                            (g_u,) = torch.autograd.grad(
                                st_u(x=x_u, t=r_u).sum(), (r_u,)
                            )
                            jvp_u = torch.func.jvp(
                                lambda z: st_u(x=x_u, t=z),
                                (r_u.detach(),),
                                (torch.ones_like(r_u),),
                            )
                            exact_val = exact_fn(float(r_u.item()))
                            torch.testing.assert_close(
                                g_u.item(), exact_val, rtol=0.0, atol=tol_u
                            )
                            torch.testing.assert_close(
                                jvp_u[1].item(), exact_val, rtol=0.0, atol=tol_u
                            )

            # 4) Non-identity parameter checks: Poly(2) -> Poly(3) and VP(0.1, 20) -> VP(0.2, 10) at r = 0.5
            with self.subTest(case="nonidentity_parameter_guards", device=dev):
                x03 = torch.full((1, 1), 0.3, device=dev, dtype=torch.float64)
                r05 = torch.tensor([0.5], device=dev, dtype=torch.float64)
                y_poly = ScheduleTransformedModel(
                    XPlusTModel(),
                    PolynomialConvexScheduler(n=2.0),
                    PolynomialConvexScheduler(n=3.0),
                )(x=x03, t=r05)
                expected_poly = 1.5 * math.sqrt(0.5) * (0.3 + 0.5**1.5)
                torch.testing.assert_close(
                    y_poly,
                    torch.tensor([[expected_poly]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )
                y_vp_mid = ScheduleTransformedModel(
                    XPlusTModel(),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    VPScheduler(beta_min=0.2, beta_max=10.0),
                )(x=x03, t=r05)
                disc_mid = 0.1**2 + 4.0 * 9.95 * 1.325
                q_mid = (2.0 * 1.325) / (0.1 + math.sqrt(disc_mid))
                t_mid = 1.0 - q_mid
                dt_mid = (0.2 + 9.8 * 0.5) / math.sqrt(disc_mid)
                expected_vp_mid = dt_mid * (0.3 + t_mid)
                torch.testing.assert_close(
                    y_vp_mid,
                    torch.tensor([[expected_vp_mid]], device=dev, dtype=torch.float64),
                    rtol=0.0,
                    atol=1e-12,
                )

            # 5) Custom FP32 new_scheduler subclass with VPScheduler original must not receive float64 t.
            with self.subTest(
                case="custom_fp32_new_scheduler_with_vp_orig", device=dev
            ):

                class WeightedCondOT(CondOTScheduler):
                    def __init__(self, device_str: str) -> None:
                        super().__init__()
                        self.w = torch.eye(2, device=device_str, dtype=torch.float32)

                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        return super().__call__((t[None, :] @ self.w).reshape(-1))

                st_custom = ScheduleTransformedModel(
                    ConstOneModel(),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    WeightedCondOT(dev),
                )
                r_c = torch.tensor([0.3, 0.6], device=dev, dtype=torch.float32)
                y_c = st_custom(
                    x=torch.zeros((2, 1), device=dev, dtype=torch.float32), t=r_c
                )
                y_ref = ScheduleTransformedModel(
                    ConstOneModel(),
                    VPScheduler(beta_min=0.1, beta_max=20.0),
                    CondOTScheduler(),
                )(x=torch.zeros((2, 1), device=dev, dtype=torch.float32), t=r_c)
                torch.testing.assert_close(y_c, y_ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
