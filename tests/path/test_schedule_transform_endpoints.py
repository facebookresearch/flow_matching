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


if __name__ == "__main__":
    unittest.main()
