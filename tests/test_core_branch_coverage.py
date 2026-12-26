# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
from typing import Callable

import torch
from flow_matching.loss import ConditionalFlowMatchingLoss, MixturePathGeneralizedKL
from flow_matching.path import (
    CondOTProbPath,
    MixtureDiscreteProbPath,
    PathSample,
    sample_ot_coupling,
    sinkhorn_plan,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    edm_time_grid,
    PolynomialConvexScheduler,
    Scheduler,
    SchedulerOutput,
)
from flow_matching.solver import ODESolver
from flow_matching.utils import CFGModelWrapper, ModelWrapper
from flow_matching.utils.manifolds import Sphere
from torch import Tensor


class _LinearTagModel(ModelWrapper):
    def __init__(self) -> None:
        super().__init__(torch.nn.Identity())

    def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
        tag = extras.get("tag", 0.0)
        offset = float(tag) if isinstance(tag, (int, float)) else 0.0
        return x + offset


class _BadShapeScheduler(Scheduler):
    def __call__(self, t: Tensor) -> SchedulerOutput:
        return SchedulerOutput(
            alpha_t=t,
            sigma_t=1.0 - t,
            d_alpha_t=torch.ones_like(t),
            d_sigma_t=-torch.ones_like(t),
        )

    def snr_inverse(self, snr: Tensor) -> Tensor:
        return torch.linspace(0.1, 0.9, snr.numel() + 1, dtype=snr.dtype)


def _reference_sinkhorn(cost: Tensor, reg: float, iters: int = 2000) -> Tensor:
    """Independent float64 log-domain Sinkhorn with uniform marginals."""
    c = cost.double()
    n, m = c.shape
    log_a = torch.full((n,), -math.log(n), dtype=torch.float64)
    log_b = torch.full((m,), -math.log(m), dtype=torch.float64)
    f = torch.zeros(n, dtype=torch.float64)
    g = torch.zeros(m, dtype=torch.float64)
    for _ in range(iters):
        f = reg * (log_a - torch.logsumexp((g[None, :] - c) / reg, dim=1))
        g = reg * (log_b - torch.logsumexp((f[:, None] - c) / reg, dim=0))
    return torch.exp((f[:, None] + g[None, :] - c) / reg)


def _central_diff(
    fn: Callable[[Tensor], Tensor], x: Tensor, eps: float = 1e-6
) -> Tensor:
    """Gradient of fn(x).sum() by float64 central differences."""
    grad = torch.zeros_like(x)
    flat = grad.view(-1)
    for idx in range(x.numel()):
        e = torch.zeros(x.numel(), dtype=x.dtype)
        e[idx] = eps
        e = e.view_as(x)
        flat[idx] = (fn(x + e).sum() - fn(x - e).sum()) / (2.0 * eps)
    return grad


class TestCoreBranchCoverage(unittest.TestCase):
    def test_ot_coupling_validation_unnormalized_costs_and_differentiable_plan(
        self,
    ) -> None:
        x0 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        x1 = torch.tensor([[0.1, 0.0], [0.9, 0.1], [0.0, 0.9]], dtype=torch.float32)

        with self.assertRaises(TypeError):
            sinkhorn_plan(torch.zeros(3, 2, dtype=torch.long), x1)
        with self.assertRaises(TypeError):
            sinkhorn_plan(x0, torch.zeros(3, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            sinkhorn_plan(x0, x1[:2])
        with self.assertRaises(ValueError):
            sinkhorn_plan(x0, torch.empty((3, 2), device="meta"))
        with self.assertRaises(TypeError):
            sinkhorn_plan(x0, x1, cost="manifold", manifold=None)

        # Unnormalized euclidean, sq_euclidean, and manifold costs match independent
        # float64 Sinkhorn plans (not just row sums).
        for cost_name in ("sq_euclidean", "euclidean"):
            plan = sinkhorn_plan(
                x0, x1, reg=0.2, num_iters=200, cost=cost_name, normalize_cost=False
            )
            self.assertEqual(plan.shape, (3, 3))
            torch.testing.assert_close(
                plan.sum(dim=1), torch.full((3,), 1.0 / 3.0), rtol=1e-4, atol=1e-4
            )
            dist = torch.cdist(x0.double(), x1.double())
            ref = _reference_sinkhorn(
                dist.square() if cost_name == "sq_euclidean" else dist, 0.2
            )
            torch.testing.assert_close(plan.double(), ref, rtol=0.0, atol=1e-4)

        sphere = Sphere()
        s0 = sphere.projx(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        s1 = sphere.projx(torch.tensor([[0.8, 0.6, 0.0], [0.0, 0.8, 0.6]]))
        for cost_name in ("manifold_sq", "manifold"):
            plan_m = sinkhorn_plan(
                s0,
                s1,
                reg=0.2,
                num_iters=200,
                cost=cost_name,
                manifold=sphere,
                normalize_cost=False,
            )
            self.assertEqual(plan_m.shape, (2, 2))
            torch.testing.assert_close(
                plan_m.sum(dim=1), torch.full((2,), 0.5), rtol=1e-4, atol=1e-4
            )
            angle = torch.arccos((s0.double() @ s1.double().T).clamp(-1.0, 1.0))
            ref_m = _reference_sinkhorn(
                angle.square() if cost_name == "manifold_sq" else angle, 0.2
            )
            torch.testing.assert_close(plan_m.double(), ref_m, rtol=0.0, atol=1e-4)

        # Differentiable sinkhorn_plan path (requires_grad=True) propagates finite gradients.
        x0_g = x0.clone().requires_grad_(True)
        plan_g = sinkhorn_plan(x0_g, x1, reg=0.2, num_iters=10)
        (gx0,) = torch.autograd.grad((plan_g * plan_g).sum(), (x0_g,))
        self.assertTrue(bool(torch.isfinite(gx0).all()))

        with self.assertRaises(TypeError):
            sample_ot_coupling(torch.zeros(3, 2, dtype=torch.long), x1)
        with self.assertRaises(TypeError):
            sample_ot_coupling(x0, torch.zeros(3, 2, dtype=torch.long))

    def test_cfg_wrapper_nested_tensor_validation_properties_and_edge_branches(
        self,
    ) -> None:
        model = _LinearTagModel()

        # Nested list/tuple containing a Tensor in uncond_kwargs triggers nested-tensor
        # detection during forward (sequential fallback with unbatched container).
        cfg_nested = CFGModelWrapper(
            model, uncond_kwargs={"nested": [torch.zeros(1)]}, guidance_scale=1.5
        )
        out_nested = cfg_nested(
            torch.ones(2, 3), torch.tensor([0.5, 0.5]), nested=[torch.ones(1)]
        )
        self.assertEqual(out_nested.shape, (2, 3))

        # Tensor uncond_kwargs registers a buffer and is exposed via .uncond_kwargs property.
        null_vec = torch.zeros(2, 3)
        cfg_buf = CFGModelWrapper(
            model, uncond_kwargs={"null_vec": null_vec}, guidance_scale=0.0
        )
        props = cfg_buf.uncond_kwargs
        self.assertIn("null_vec", props)
        torch.testing.assert_close(props["null_vec"], null_vec, rtol=0.0, atol=0.0)

        # guidance_scale=0.0 over full interval returns unconditional output directly,
        # and extra-key mismatch falls back cleanly to sequential forward.
        cfg_zero = CFGModelWrapper(
            model, uncond_kwargs={"tag": 2.0}, guidance_scale=0.0
        )
        x = torch.ones(2, 3)
        t = torch.tensor([0.5, 0.5])
        out = cfg_zero(x, t, tag=1.0)
        torch.testing.assert_close(out, x + 2.0, rtol=0.0, atol=1e-6)

        # Non-full guidance_interval with incompatible t broadcast shape raises ValueError.
        cfg_interval = CFGModelWrapper(
            model,
            uncond_kwargs={"tag": 2.0},
            guidance_scale=1.5,
            guidance_interval=(0.2, 0.8),
        )
        with self.assertRaises(ValueError):
            cfg_interval(
                x, torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5], [0.5] * 5]), tag=1.0
            )

    def test_cfm_loss_device_mismatches_empty_mask_and_dtype_promotion(self) -> None:
        path = CondOTProbPath()
        loss_fn = ConditionalFlowMatchingLoss(path=path, loss_weight="uniform")
        x0 = torch.zeros(2, 3)
        x1 = torch.ones(2, 3)
        t = torch.tensor([0.25, 0.75])
        sample = path.sample(x_0=x0, x_1=x1, t=t)

        # Device mismatch errors across t, target, mask, callable loss_weight, and Riemannian x_t.
        bad_t_sample = PathSample(
            x_0=sample.x_0,
            x_1=sample.x_1,
            x_t=sample.x_t,
            dx_t=sample.dx_t,
            t=torch.empty((2,), device="meta"),
        )
        loss_snr = ConditionalFlowMatchingLoss(path=path, loss_weight="min_snr")
        with self.assertRaises(ValueError):
            loss_snr(torch.zeros_like(sample.dx_t), bad_t_sample)

        bad_tgt_sample = PathSample(
            x_0=sample.x_0,
            x_1=sample.x_1,
            x_t=sample.x_t,
            dx_t=torch.empty((2, 3), device="meta"),
            t=sample.t,
        )
        with self.assertRaises(ValueError):
            loss_fn(torch.zeros_like(sample.dx_t), bad_tgt_sample)

        with self.assertRaises(ValueError):
            loss_fn(
                torch.zeros_like(sample.dx_t),
                sample,
                mask=torch.empty((2, 3), device="meta"),
            )

        loss_bad_w = ConditionalFlowMatchingLoss(
            path=path, loss_weight=lambda _t: torch.empty((2,), device="meta")
        )
        with self.assertRaises(ValueError):
            loss_bad_w(torch.zeros_like(sample.dx_t), sample)

        riem_loss = ConditionalFlowMatchingLoss(manifold=Sphere())
        bad_xt_sample = PathSample(
            x_0=sample.x_0,
            x_1=sample.x_1,
            x_t=torch.empty((2, 3), device="meta"),
            dx_t=sample.dx_t,
            t=sample.t,
        )
        with self.assertRaises(ValueError):
            riem_loss(torch.zeros_like(sample.dx_t), bad_xt_sample)

        # Empty batch with mask and uniform time weight returns finite zero.
        empty_sample = PathSample(
            x_0=torch.zeros(0, 3),
            x_1=torch.zeros(0, 3),
            x_t=torch.zeros(0, 3),
            dx_t=torch.zeros(0, 3),
            t=torch.zeros(0),
        )
        empty_out = loss_fn(
            torch.zeros(0, 3), empty_sample, mask=torch.ones(0, 3, dtype=torch.bool)
        )
        torch.testing.assert_close(empty_out, torch.tensor(0.0), rtol=0.0, atol=0.0)

        # Float64 sample.t with float32 prediction and mask promotes mask/denom internally.
        sample_f64_t = PathSample(
            x_0=sample.x_0,
            x_1=sample.x_1,
            x_t=sample.x_t,
            dx_t=sample.dx_t,
            t=torch.tensor([0.25, 0.75], dtype=torch.float64),
        )
        loss_f64_w = ConditionalFlowMatchingLoss(
            path=path,
            loss_weight=lambda tt: torch.full(tt.shape, 2.0, dtype=torch.float64),
        )
        val_f64 = loss_f64_w(
            torch.zeros_like(sample.dx_t), sample_f64_t, mask=torch.ones(2, 3)
        )
        torch.testing.assert_close(
            val_f64, torch.tensor(2.0, dtype=val_f64.dtype), rtol=0.0, atol=1e-6
        )

    def test_time_samplers_custom_scheduler_errors_and_compiled_grid(self) -> None:
        bad_sched = _BadShapeScheduler()
        with self.assertRaises(ValueError):
            edm_time_grid(4, scheduler=bad_sched)

        # Overflowing sigma^(1/rho) in tensor path for custom scheduler raises ValueError.
        with self.assertRaises(ValueError):
            edm_time_grid(
                4, scheduler=bad_sched, sigma_min=1e-3, sigma_max=1e100, rho=0.2
            )

        # Compiled edm_time_grid skips host sync validation cleanly under aot_eager.
        try:
            compiled_grid = torch.compile(
                lambda: edm_time_grid(4, scheduler=CondOTScheduler()),
                backend="aot_eager",
                fullgraph=True,
            )
            g_c = compiled_grid()
            g_e = edm_time_grid(4, scheduler=CondOTScheduler())
            torch.testing.assert_close(g_c, g_e, rtol=0.0, atol=1e-6)
        finally:
            torch._dynamo.reset()

    def test_compiled_mixture_fp16_grad_and_generalized_kl_compiled_and_jvp(
        self,
    ) -> None:
        dpath = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        kl = MixturePathGeneralizedKL(path=dpath, reduction="none")
        x_1 = torch.tensor([[0, 1], [2, 0]], dtype=torch.long)
        x_t = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)

        # Compiled posterior_to_velocity with mixed float16 logits + float32 t (widening
        # to float32 so PyTorch 2.1.2 CPU avoids unsupported Half softmax), bfloat16
        # (exercising low-precision tail_diag), and float32 with grad.
        try:
            c_p2v = torch.compile(
                dpath.posterior_to_velocity, backend="aot_eager", fullgraph=True
            )
            logits_fp16 = torch.tensor(
                [
                    [[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                    [[-1.0, 0.5, 0.5], [0.2, 0.1, -0.3]],
                ],
                dtype=torch.float16,
            )
            t_mixed = torch.tensor([0.25, 0.75], dtype=torch.float32)
            vel_mixed = c_p2v(logits_fp16, x_t, t_mixed)
            self.assertEqual(vel_mixed.dtype, torch.float32)
            one_hot = torch.nn.functional.one_hot(x_t, 3).double()

            def _ref_vel(lgt: Tensor, tt: Tensor, n: float = 1.0) -> Tensor:
                td = tt.double()
                scale = n * td ** (n - 1.0) / (1.0 - td**n)
                return scale[:, None, None] * (
                    torch.softmax(lgt.double(), dim=-1) - one_hot
                )

            torch.testing.assert_close(
                vel_mixed.double(), _ref_vel(logits_fp16, t_mixed), rtol=1e-4, atol=1e-5
            )

            logits_bf16 = logits_fp16.to(dtype=torch.bfloat16)
            t_bf16 = torch.tensor([0.25, 0.75], dtype=torch.bfloat16)
            vel_bf16 = c_p2v(logits_bf16, x_t, t_bf16)
            self.assertEqual(vel_bf16.dtype, torch.bfloat16)
            torch.testing.assert_close(
                vel_bf16.double(), _ref_vel(logits_bf16, t_bf16), rtol=2e-2, atol=2e-2
            )

            # Check non-empty fp16 PolynomialConvexScheduler(n=2.0) widened_fp16 branch
            # whenever CPU float16 softmax is available (PyTorch 2.1.2 CPU raises
            # "softmax_lastdim_kernel_impl" not implemented for 'Half').
            try:
                torch.softmax(torch.zeros(1, 2, dtype=torch.float16), dim=-1)
                has_cpu_half_softmax = True
            except RuntimeError as exc:
                if "softmax_lastdim_kernel_impl" not in str(
                    exc
                ) and "not implemented for 'Half'" not in str(exc):
                    raise
                has_cpu_half_softmax = False
            if has_cpu_half_softmax:
                poly_path = MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(n=2.0)
                )
                c_poly = torch.compile(
                    poly_path.posterior_to_velocity,
                    backend="aot_eager",
                    fullgraph=True,
                )
                t_fp16 = torch.tensor([0.25, 0.75], dtype=torch.float16)
                vel_fp16 = c_poly(logits_fp16, x_t, t_fp16)
                self.assertEqual(vel_fp16.dtype, torch.float16)
                torch.testing.assert_close(
                    vel_fp16.double(),
                    _ref_vel(logits_fp16, t_fp16, n=2.0),
                    rtol=1e-2,
                    atol=1e-2,
                )

            logits_f32 = logits_fp16.float().requires_grad_(True)
            t_f32 = torch.tensor([0.25, 0.75], dtype=torch.float32, requires_grad=True)
            vel_f32 = c_p2v(logits_f32, x_t, t_f32)
            torch.testing.assert_close(
                vel_f32.double(),
                _ref_vel(logits_f32.detach(), t_f32.detach()),
                rtol=1e-5,
                atol=1e-6,
            )
            g_l, g_t = torch.autograd.grad(vel_f32.sum(), (logits_f32, t_f32))
            self.assertTrue(bool(torch.isfinite(g_l).all()))
            self.assertTrue(bool(torch.isfinite(g_t).all()))
        finally:
            torch._dynamo.reset()

        # Compiled MixturePathGeneralizedKL with grad exercises _ZeroSafe*Fn (non-JVP) paths
        # and matches independent float64 central differences.
        try:
            c_kl = torch.compile(
                lambda lg, tt: kl(logits=lg, x_1=x_1, x_t=x_t, t=tt),
                backend="aot_eager",
                fullgraph=True,
            )
            lg = torch.tensor(
                [
                    [[0.4, -0.3, 0.2], [-0.2, 0.5, -0.1]],
                    [[-0.3, 0.1, 0.4], [0.2, -0.4, 0.3]],
                ],
                dtype=torch.float32,
                requires_grad=True,
            )
            tt = torch.tensor([0.25, 0.75], dtype=torch.float32, requires_grad=True)
            out_c = c_kl(lg, tt)
            out_e = kl(logits=lg.detach(), x_1=x_1, x_t=x_t, t=tt.detach())
            torch.testing.assert_close(out_c, out_e, rtol=1e-5, atol=1e-6)
            gl_c, gt_c = torch.autograd.grad(out_c.sum(), (lg, tt))
            lg64, tt64 = lg.detach().double(), tt.detach().double()
            torch.testing.assert_close(
                gl_c.double(),
                _central_diff(lambda z: kl(logits=z, x_1=x_1, x_t=x_t, t=tt64), lg64),
                rtol=1e-3,
                atol=1e-4,
            )
            torch.testing.assert_close(
                gt_c.double(),
                _central_diff(lambda z: kl(logits=lg64, x_1=x_1, x_t=x_t, t=z), tt64),
                rtol=1e-3,
                atol=1e-4,
            )
        finally:
            torch._dynamo.reset()

        # Forward-AD jvp on MixturePathGeneralizedKL with non-constant logits tangent
        # (a constant shift has zero derivative by softmax invariance) and t tangent,
        # verified against independent central differences along the same directions.
        lg_p = torch.tensor(
            [
                [[0.4, -0.3, 0.2], [-0.2, 0.5, -0.1]],
                [[-0.3, 0.1, 0.4], [0.2, -0.4, 0.3]],
            ],
            dtype=torch.float64,
        )
        d_lg = torch.tensor(
            [
                [[1.0, -0.5, 0.25], [-0.25, 0.75, -0.5]],
                [[0.5, -1.0, 0.5], [-0.5, 0.25, 0.75]],
            ],
            dtype=torch.float64,
        )
        t_p = torch.tensor([0.25, 0.75], dtype=torch.float64)
        d_t = torch.tensor([0.75, -1.25], dtype=torch.float64)
        jvp_lg_res = torch.func.jvp(
            lambda z: kl(logits=z, x_1=x_1, x_t=x_t, t=t_p),
            (lg_p,),
            (d_lg,),
        )
        jvp_t_res = torch.func.jvp(
            lambda z: kl(logits=lg_p, x_1=x_1, x_t=x_t, t=z),
            (t_p,),
            (d_t,),
        )
        eps = 1e-6
        fd_lg = (
            kl(logits=lg_p + eps * d_lg, x_1=x_1, x_t=x_t, t=t_p)
            - kl(logits=lg_p - eps * d_lg, x_1=x_1, x_t=x_t, t=t_p)
        ) / (2.0 * eps)
        fd_t = (
            kl(logits=lg_p, x_1=x_1, x_t=x_t, t=t_p + eps * d_t)
            - kl(logits=lg_p, x_1=x_1, x_t=x_t, t=t_p - eps * d_t)
        ) / (2.0 * eps)
        self.assertGreater(float(jvp_lg_res[1].abs().max()), 0.1)
        self.assertGreater(float(jvp_t_res[1].abs().max()), 0.1)
        torch.testing.assert_close(jvp_lg_res[1], fd_lg, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(jvp_t_res[1], fd_t, rtol=1e-6, atol=1e-7)

    def test_polynomial_scheduler_fp16_scaled_second_derivative_avoids_overflow(
        self,
    ) -> None:
        # For PolynomialConvexScheduler(n=4): d_alpha_t = 4 t^3, d^2_alpha_t/dt^2 = 12 t^2.
        # At t=0.25 with grad_output=32768.0 in float16, the unscaled backward product
        # 32768 * 4 overflows float16 to inf before multiplying by t^2, while the scaled
        # backward computes exact +-24576.0.
        sched = PolynomialConvexScheduler(n=4.0)
        t = torch.tensor([0.25], dtype=torch.float16, requires_grad=True)
        out = sched(t)
        grad_out = torch.full_like(t, 32768.0)
        (g_alpha,) = torch.autograd.grad(out.d_alpha_t, t, grad_out, retain_graph=True)
        (g_sigma,) = torch.autograd.grad(out.d_sigma_t, t, grad_out)
        torch.testing.assert_close(
            g_alpha, torch.full_like(t, 24576.0), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            g_sigma, torch.full_like(t, -24576.0), rtol=0.0, atol=0.0
        )

        # For n=1.5: d_alpha_t = 1.5 t^0.5, d^2_alpha_t/dt^2 = 0.75 / sqrt(t) = 1.0 at t=0.5625.
        sched_frac = PolynomialConvexScheduler(n=1.5)
        t_frac = torch.tensor([0.5625], dtype=torch.float16, requires_grad=True)
        out_frac = sched_frac(t_frac)
        cot = torch.full_like(t_frac, 49152.0)
        (gf_a,) = torch.autograd.grad(
            out_frac.d_alpha_t, t_frac, cot, retain_graph=True
        )
        (gf_s,) = torch.autograd.grad(out_frac.d_sigma_t, t_frac, cot)
        torch.testing.assert_close(
            gf_a, torch.full_like(t_frac, 49152.0), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            gf_s, torch.full_like(t_frac, -49152.0), rtol=0.0, atol=0.0
        )

    def test_empty_mixture_posterior_fp16_fp32_and_empty_event_ode_solver(
        self,
    ) -> None:
        # Empty-sequence posterior_to_velocity with requires_grad=True in fp16 and fp32
        # preserves shape/dtype and exact zero time gradients, while still rejecting
        # out-of-bounds token indices on CPU.
        poly_path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        x_valid = torch.tensor([[0], [1]], dtype=torch.long)
        for dtype in (torch.float16, torch.float32):
            z = torch.zeros((2, 0, 3), dtype=dtype, requires_grad=True)
            t = torch.tensor([0.5, 1.0], dtype=dtype, requires_grad=True)
            vel = poly_path.posterior_to_velocity(z, x_valid, t)
            self.assertEqual(vel.shape, (2, 0, 3))
            self.assertEqual(vel.dtype, dtype)
            gz, gt = torch.autograd.grad(vel.sum(), (z, t))
            self.assertEqual(gz.shape, (2, 0, 3))
            torch.testing.assert_close(gt, torch.zeros_like(t), rtol=0.0, atol=0.0)

        x_bad = torch.tensor([[0], [3]], dtype=torch.long)
        with self.assertRaises(RuntimeError):
            poly_path.posterior_to_velocity(
                torch.zeros((2, 0, 3), dtype=torch.float32),
                x_bad,
                torch.tensor([0.5, 1.0], dtype=torch.float32),
            )

        # Zero-event-dimension ODESolver fast path must not invoke velocity_model,
        # returning exact intermediates, log_p0, empty state grad, and zero grid grad.
        class _NeverCallModel(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(self, x: Tensor, t: Tensor, **extras: object) -> Tensor:
                raise AssertionError(
                    "velocity_model must not be called for zero-event x"
                )

        ode = ODESolver(velocity_model=_NeverCallModel())
        log_p0 = lambda zz: zz.square().sum(dim=1) - 1.25  # noqa: E731

        x_empty = torch.empty((2, 0), dtype=torch.float16, requires_grad=True)
        grid_bwd = torch.tensor(
            [1.0, 0.25, 0.0], dtype=torch.float32, requires_grad=True
        )
        y_bwd, ll_bwd = ode.compute_likelihood(
            x_1=x_empty,
            log_p0=log_p0,
            step_size=None,
            method="dopri5",
            time_grid=grid_bwd,
            return_intermediates=True,
            enable_grad=True,
        )
        self.assertEqual(tuple(y_bwd.shape), (3, 2, 0))
        torch.testing.assert_close(
            ll_bwd, torch.full((2,), -1.25, dtype=ll_bwd.dtype), rtol=0.0, atol=1e-6
        )
        gx_b, gg_b = torch.autograd.grad(
            y_bwd.sum() + ll_bwd.sum(), (x_empty, grid_bwd)
        )
        self.assertEqual(tuple(gx_b.shape), (2, 0))
        torch.testing.assert_close(gg_b, torch.zeros_like(grid_bwd), rtol=0.0, atol=0.0)

        x_empty_f = torch.empty((2, 0), dtype=torch.float16, requires_grad=True)
        grid_fwd = torch.tensor(
            [0.0, 0.25, 1.0], dtype=torch.float32, requires_grad=True
        )
        y_fwd, ll_fwd = ode.sample(
            x_init=x_empty_f,
            step_size=None,
            method="dopri5",
            time_grid=grid_fwd,
            return_intermediates=True,
            enable_grad=True,
            log_p0=log_p0,
        )
        self.assertEqual(tuple(y_fwd.shape), (3, 2, 0))
        torch.testing.assert_close(
            ll_fwd, torch.full((2,), -1.25, dtype=ll_fwd.dtype), rtol=0.0, atol=1e-6
        )
        gx_f, gg_f = torch.autograd.grad(
            y_fwd.sum() + ll_fwd.sum(), (x_empty_f, grid_fwd)
        )
        self.assertEqual(tuple(gx_f.shape), (2, 0))
        torch.testing.assert_close(gg_f, torch.zeros_like(grid_fwd), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
