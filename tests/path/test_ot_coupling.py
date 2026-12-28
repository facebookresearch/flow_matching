# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import math
import unittest

import torch
from flow_matching.path import (
    CondOTProbPath,
    GeodesicProbPath,
    sample_ot_coupling,
    sinkhorn_plan,
)
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.utils.manifolds import (
    Euclidean,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)


def _exact_min_assignment_perm(cost_mat: torch.Tensor) -> tuple[int, ...]:
    """Independent brute-force exact optimal assignment oracle for small B."""
    b = cost_mat.shape[0]
    best_cost = float("inf")
    best_perm: tuple[int, ...] = tuple(range(b))
    c_list = cost_mat.detach().cpu().tolist()
    for perm in itertools.permutations(range(b)):
        total = sum(c_list[i][perm[i]] for i in range(b))
        if total < best_cost:
            best_cost = total
            best_perm = perm
    return best_perm


class TestMinibatchOTCoupling(unittest.TestCase):
    def _devices(self) -> list[str]:
        return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]

    def test_exact_assignment_oracle_marginals_invariance_and_transport_reduction(
        self,
    ) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                gen = torch.Generator(device=dev).manual_seed(42)
                # 1. Exact assignment oracle on B=6 for both sq_euclidean and euclidean costs!
                x0 = torch.randn((6, 3), dtype=torch.float64, device=dev, generator=gen)
                perm_true = torch.tensor([3, 5, 0, 4, 1, 2], device=dev)
                x1 = x0[perm_true] + 0.05 * torch.randn(
                    (6, 3), dtype=torch.float64, device=dev, generator=gen
                )
                for cost_name in ("sq_euclidean", "euclidean"):
                    plan = sinkhorn_plan(
                        x0, x1, reg=2e-3, num_iters=200, cost=cost_name
                    )
                    self.assertEqual(plan.shape, (6, 6))
                    self.assertEqual(plan.dtype, torch.float64)
                    # Doubly-stochastic marginals == 1/B!
                    target_marg = torch.full(
                        (6,), 1.0 / 6.0, dtype=torch.float64, device=dev
                    )
                    torch.testing.assert_close(
                        plan.sum(dim=1), target_marg, rtol=1e-6, atol=1e-6
                    )
                    torch.testing.assert_close(
                        plan.sum(dim=0), target_marg, rtol=1e-6, atol=1e-6
                    )
                    self.assertAlmostEqual(float(plan.sum().item()), 1.0, delta=1e-7)
                    # Compare argmax pairing against independent brute-force exact assignment oracle!
                    diff = x0.unsqueeze(1) - x1.unsqueeze(0)
                    c_oracle = (diff * diff).sum(dim=-1)
                    if cost_name == "euclidean":
                        c_oracle = c_oracle.sqrt()
                    expected_perm = _exact_min_assignment_perm(c_oracle)
                    got_perm = tuple(int(v) for v in plan.argmax(dim=1).cpu().tolist())
                    self.assertEqual(got_perm, expected_perm)

                # 2. Scale invariance (normalize_cost=True) & unnormalized entropy limit (reg -> inf -> 1/B^2)!
                p_orig = sinkhorn_plan(
                    x0, x1, reg=0.05, num_iters=80, normalize_cost=True
                )
                p_scaled = sinkhorn_plan(
                    100.0 * x0, 100.0 * x1, reg=0.05, num_iters=80, normalize_cost=True
                )
                torch.testing.assert_close(p_orig, p_scaled, rtol=1e-10, atol=1e-10)
                # Extreme FP32 scale invariance (1e-25 and 1e20) on both sq_euclidean and manifold_sq,
                # near-finfo.max centering ([2e38, 2.2e38]), and tiny reg=1e-9 mass == 1.0!
                base_2 = torch.tensor([[0.0], [1.0]], dtype=torch.float32, device=dev)
                p_base2 = sinkhorn_plan(base_2, base_2, reg=0.05, num_iters=80)
                euc_m = Euclidean()
                for scale_ext in (1e-25, 1e20):
                    p_ext = sinkhorn_plan(
                        base_2 * scale_ext, base_2 * scale_ext, reg=0.05, num_iters=80
                    )
                    self.assertTrue(torch.isfinite(p_ext).all())
                    torch.testing.assert_close(p_ext, p_base2, rtol=1e-5, atol=1e-5)
                    p_ext_m = sinkhorn_plan(
                        base_2 * scale_ext,
                        base_2 * scale_ext,
                        reg=0.05,
                        num_iters=80,
                        cost="manifold_sq",
                        manifold=euc_m,
                    )
                    self.assertTrue(torch.isfinite(p_ext_m).all())
                    torch.testing.assert_close(p_ext_m, p_base2, rtol=1e-5, atol=1e-5)
                x_hi_c = torch.tensor([2e38, 2.2e38], dtype=torch.float32, device=dev)
                p_hi_c = sinkhorn_plan(x_hi_c, x_hi_c, reg=0.05, num_iters=80)
                self.assertTrue(torch.isfinite(p_hi_c).all())
                torch.testing.assert_close(p_hi_c, p_base2, rtol=1e-5, atol=1e-5)
                # Shifted FP32 [1e7, 1e7+1, 1e7+2] preserves exact normalized translation invariance!
                x_tr0 = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32, device=dev)
                x_tr1 = torch.tensor(
                    [1e7, 1e7 + 1.0, 1e7 + 2.0], dtype=torch.float32, device=dev
                )
                torch.testing.assert_close(
                    sinkhorn_plan(x_tr1, x_tr1, reg=0.4),
                    sinkhorn_plan(x_tr0, x_tr0, reg=0.4),
                    rtol=1e-5,
                    atol=1e-5,
                )
                # torch.func.jvp works cleanly both eagerly and under torch.compile(fullgraph=True)
                # above the 4M-element chunk cutoff (B=354, D=32 -> 4,010,112 elements)!
                x33_j = torch.randn(
                    (3, 33), dtype=torch.float32, device=dev, generator=gen
                )
                t33_j = torch.ones_like(x33_j)
                jvp_res = torch.func.jvp(
                    lambda z: sinkhorn_plan(z, z, reg=0.2, num_iters=20),
                    (x33_j,),
                    (t33_j,),
                )
                p_jvp, dp_jvp = jvp_res[0], jvp_res[1]
                self.assertTrue(
                    torch.isfinite(p_jvp).all() and torch.isfinite(dp_jvp).all()
                )
                from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

                if dev == "cpu" and _TORCH_MAJOR_MINOR >= (2, 5):
                    x_jbig = torch.randn((354, 32), dtype=torch.float32, generator=gen)
                    y_jbig = torch.randn((354, 32), dtype=torch.float32, generator=gen)
                    v_jbig = torch.randn((354, 32), dtype=torch.float32, generator=gen)
                    try:
                        c_jvp = torch.compile(
                            lambda a, v: torch.func.jvp(
                                lambda z: sinkhorn_plan(
                                    z, y_jbig, reg=0.5, num_iters=3
                                ),
                                (a,),
                                (v,),
                            )[1],
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        dp_big = c_jvp(x_jbig, v_jbig)
                        self.assertEqual(dp_big.shape, (354, 354))
                        self.assertTrue(torch.isfinite(dp_big).all())
                    finally:
                        torch._dynamo.reset()
                # High-D requires_grad=True vs False parity (B=64, D=3072 -> >4M elements,
                # chunked exact differences avoid dot-product cancellation match reversal!).
                x_hi_d = (
                    torch.arange(64, dtype=torch.float32, device=dev)
                    .unsqueeze(1)
                    .repeat(1, 3072)
                )
                x_hi_d[1] = 0.01
                p_nograd = sinkhorn_plan(x_hi_d, x_hi_d, normalize_cost=False)
                x_hi_dg = x_hi_d.clone().requires_grad_(True)
                p_grad = sinkhorn_plan(x_hi_dg, x_hi_dg, normalize_cost=False)
                torch.testing.assert_close(p_grad, p_nograd, rtol=1e-5, atol=1e-6)
                self.assertAlmostEqual(
                    float(p_grad[0, 0].item()),
                    1.0 / (64.0 * (1.0 + math.exp(-3072.0 * 1e-4 / 0.05))),
                    delta=1e-5,
                )

                # Image-shaped FP32 under CPU autocast (bfloat16 on all PyTorch versions;
                # float16 on PyTorch >= 2.4 where CPU FP16 autocast is supported) stays finite and exact!
                if dev == "cpu":
                    from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

                    img_big = torch.stack(
                        (torch.zeros((3, 64, 64)), torch.ones((3, 64, 64)))
                    )
                    cpu_amp_dtypes = (
                        (torch.bfloat16, torch.float16)
                        if _TORCH_MAJOR_MINOR >= (2, 4)
                        else (torch.bfloat16,)
                    )
                    for amp_dt in cpu_amp_dtypes:
                        with torch.autocast("cpu", dtype=amp_dt):
                            p_cpu_amp = sinkhorn_plan(img_big, img_big, reg=0.05)
                        self.assertTrue(torch.isfinite(p_cpu_amp).all())
                        torch.testing.assert_close(
                            p_cpu_amp,
                            torch.diag(torch.full((2,), 0.5)),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                p_tiny_reg = sinkhorn_plan(
                    base_2, base_2 + 10.0, reg=1e-9, num_iters=100
                )
                self.assertAlmostEqual(float(p_tiny_reg.sum().item()), 1.0, delta=1e-6)
                # Separate source/target mean centering preserves exact unnormalized sq_euclidean
                # under large target-only shift x1 = x0 + 1e6, and reg = finfo.tiny stays finite!
                p_unnorm_base = sinkhorn_plan(
                    base_2, base_2, reg=0.05, normalize_cost=False
                )
                p_unnorm_shift = sinkhorn_plan(
                    base_2, base_2 + 1e6, reg=0.05, normalize_cost=False
                )
                torch.testing.assert_close(
                    p_unnorm_shift, p_unnorm_base, rtol=1e-5, atol=1e-6
                )
                for dt_t in (torch.float32, torch.float64):
                    z4 = torch.zeros((4, 1), dtype=dt_t, device=dev)
                    z4_1 = z4.clone()
                    z4_1[-1] = 1.0
                    p_min_r = sinkhorn_plan(z4, z4_1, reg=float(torch.finfo(dt_t).tiny))
                    self.assertTrue(torch.isfinite(p_min_r).all())
                    torch.testing.assert_close(
                        p_min_r,
                        torch.full((4, 4), 1.0 / 16.0, dtype=dt_t, device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                # Imbalanced duplicates [0,0,1] -> [0,1,1] & near-tied [0,0.01,1] -> [0,0.99,1]:
                # exact doubly-stochastic 1/3 marginals!
                for xa_vals, xb_vals, r_val in (
                    ([[0.0], [0.0], [1.0]], [[0.0], [1.0], [1.0]], 0.01),
                    ([[0.0], [0.01], [1.0]], [[0.0], [0.99], [1.0]], 1e-3),
                ):
                    xa_t = torch.tensor(xa_vals, dtype=torch.float64, device=dev)
                    xb_t = torch.tensor(xb_vals, dtype=torch.float64, device=dev)
                    p_t = sinkhorn_plan(xa_t, xb_t, reg=r_val, num_iters=100)
                    marg3 = torch.full((3,), 1.0 / 3.0, dtype=torch.float64, device=dev)
                    torch.testing.assert_close(
                        p_t.sum(dim=1), marg3, rtol=1e-12, atol=1e-12
                    )
                    torch.testing.assert_close(
                        p_t.sum(dim=0), marg3, rtol=1e-12, atol=1e-12
                    )
                    row_norm_col_mean = (p_t / p_t.sum(dim=1, keepdim=True)).mean(dim=0)
                    torch.testing.assert_close(
                        row_norm_col_mean, marg3, rtol=1e-12, atol=1e-12
                    )
                # D=32 vs D=33 zero-padded feature parity (zero dot-product cancellation) + CUDA FP16 autocast!
                x32 = torch.zeros((3, 32), dtype=torch.float32, device=dev)
                x32[1, 0], x32[2, 0] = 1.0, 1e4
                x33 = torch.zeros((3, 33), dtype=torch.float32, device=dev)
                x33[1, 0], x33[2, 0] = 1.0, 1e4
                p32 = sinkhorn_plan(x32, x32, reg=1.0, normalize_cost=False)
                p33 = sinkhorn_plan(x33, x33, reg=1.0, normalize_cost=False)
                torch.testing.assert_close(p32, p33, rtol=1e-5, atol=1e-6)
                if dev == "cuda":
                    a64 = torch.stack(
                        (
                            torch.zeros(64, device="cuda"),
                            torch.full((64,), 100.0, device="cuda"),
                        )
                    )
                    with torch.autocast("cuda", dtype=torch.float16):
                        p_amp = sinkhorn_plan(a64, a64, reg=0.05)
                    self.assertTrue(torch.isfinite(p_amp).all())
                    torch.testing.assert_close(
                        p_amp,
                        torch.diag(torch.full((2,), 0.5, device="cuda")),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                p_unif = sinkhorn_plan(
                    x0, x1, reg=1e6, num_iters=20, normalize_cost=False
                )
                torch.testing.assert_close(
                    p_unif,
                    torch.full((6, 6), 1.0 / 36.0, dtype=torch.float64, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )

                # 3. High-D (D > 32, e.g. images (B, 3, 8, 8)) & translation invariance (x + 1e4)!
                img0 = torch.randn(
                    (16, 3, 8, 8), dtype=torch.float32, device=dev, generator=gen
                )
                img1 = torch.randn(
                    (16, 3, 8, 8), dtype=torch.float32, device=dev, generator=gen
                )
                p_img = sinkhorn_plan(img0, img1, reg=0.05, num_iters=60)
                p_img_shift = sinkhorn_plan(
                    img0 + 1e4, img1 + 1e4, reg=0.05, num_iters=60
                )
                torch.testing.assert_close(p_img, p_img_shift, rtol=1e-4, atol=1e-4)

                # 4. Measured transport-cost reduction vs independent pairing + CondOTProbPath integration!
                n_b = 128
                src = torch.randn(
                    (n_b, 2), dtype=torch.float32, device=dev, generator=gen
                )
                tgt = (
                    torch.randn(
                        (n_b, 2), dtype=torch.float32, device=dev, generator=gen
                    )
                    + 2.0
                )
                indep_cost = (tgt - src).square().sum(dim=-1).mean().item()
                src_ot, tgt_ot = sample_ot_coupling(
                    src, tgt, reg=0.02, num_iters=100, generator=gen
                )
                ot_cost = (tgt_ot - src_ot).square().sum(dim=-1).mean().item()
                # OT coupling dramatically lowers squared transport cost (> 30% reduction)!
                self.assertLess(ot_cost, 0.7 * indep_cost)
                self.assertTrue(torch.equal(src_ot, src))
                t_batch = torch.rand((n_b,), device=dev, generator=gen)
                path_sample = CondOTProbPath().sample(src_ot, tgt_ot, t_batch)
                self.assertEqual(path_sample.x_t.shape, (n_b, 2))
                self.assertTrue(torch.isfinite(path_sample.dx_t).all())

                # 5. Determinism with explicit generator, replace=False side orientation (catches
                #    i_idx/j_idx swap), fp16 sampling precision, and CUDA NaN context safety!
                for rep in (True, False):
                    g1 = torch.Generator(device=dev).manual_seed(77)
                    g2 = torch.Generator(device=dev).manual_seed(77)
                    a1, b1 = sample_ot_coupling(
                        src[:16], tgt[:16], reg=0.05, replace=rep, generator=g1
                    )
                    a2, b2 = sample_ot_coupling(
                        src[:16], tgt[:16], reg=0.05, replace=rep, generator=g2
                    )
                    self.assertTrue(torch.equal(a1, a2))
                    self.assertTrue(torch.equal(b1, b2))
                    self.assertEqual(a1.shape, (16, 2))
                    self.assertEqual(b1.shape, (16, 2))
                # Asymmetric permuted 3-point test catching any i_idx/j_idx swap under replace=False!
                xa_3 = torch.tensor([[0.0], [10.0], [20.0]], device=dev)
                xb_3 = torch.tensor([[10.0], [20.0], [0.0]], device=dev)
                sa_3, sb_3 = sample_ot_coupling(
                    xa_3,
                    xb_3,
                    reg=1e-3,
                    normalize_cost=False,
                    replace=False,
                    generator=torch.Generator(device=dev).manual_seed(0),
                )
                torch.testing.assert_close(sa_3, sb_3, rtol=0.0, atol=1e-5)
                # FP16 inputs sample cleanly from float32 plan and return fp16 tensors!
                a_fp16, b_fp16 = sample_ot_coupling(
                    src[:8].half(),
                    tgt[:8].half(),
                    reg=0.05,
                    generator=torch.Generator(device=dev).manual_seed(1),
                )
                self.assertEqual(a_fp16.dtype, torch.float16)
                self.assertEqual(b_fp16.dtype, torch.float16)
                self.assertTrue(
                    torch.isfinite(a_fp16).all() and torch.isfinite(b_fp16).all()
                )
                # CUDA non-finite input propagates NaN without crashing the CUDA context!
                if dev == "cuda":
                    bad_cu = torch.zeros((4, 2), device="cuda")
                    bad_cu[0, 0] = float("nan")
                    o0_cu, o1_cu = sample_ot_coupling(
                        bad_cu,
                        torch.zeros((4, 2), device="cuda"),
                        generator=torch.Generator(device="cuda").manual_seed(0),
                    )
                    self.assertTrue(
                        torch.isnan(o0_cu).all() and torch.isnan(o1_cu).all()
                    )
                    # Verify CUDA context is still healthy on subsequent calls!
                    ok_cu = sinkhorn_plan(
                        torch.zeros((2, 2), device="cuda"),
                        torch.ones((2, 2), device="cuda"),
                    )
                    self.assertTrue(torch.isfinite(ok_cu).all())

    def test_riemannian_ot_manifolds_autograd_compile_and_zero_cuda_syncs(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                gen = torch.Generator(device=dev).manual_seed(123)
                # 1. Riemannian OT on Sphere, SO3, PoincareBall, and ProductManifold!
                sphere = Sphere()
                so3 = SO3()
                pb = PoincareBall(c=1.0)
                se3 = ProductManifold((Euclidean(), 3), (so3, 9))

                s0 = sphere.projx(
                    torch.randn((6, 3), dtype=torch.float64, device=dev, generator=gen)
                )
                perm = torch.tensor([2, 0, 5, 1, 4, 3], device=dev)
                s1 = sphere.projx(
                    s0[perm]
                    + 0.05
                    * torch.randn(
                        (6, 3), dtype=torch.float64, device=dev, generator=gen
                    )
                )
                for c_mode in ("manifold_sq", "manifold"):
                    p_sph = sinkhorn_plan(
                        s0, s1, reg=2e-3, num_iters=200, cost=c_mode, manifold=sphere
                    )
                    d_mat = sphere.dist(s0.unsqueeze(1), s1.unsqueeze(0))
                    c_mat = d_mat.square() if c_mode == "manifold_sq" else d_mat
                    self.assertEqual(
                        tuple(int(v) for v in p_sph.argmax(dim=1).cpu().tolist()),
                        _exact_min_assignment_perm(c_mat),
                    )
                # Integrate Riemannian OT pairs directly into GeodesicProbPath on SO3, PoincareBall, SE3!
                r0 = so3.projx(torch.randn((8, 9), device=dev, generator=gen))
                r1 = so3.projx(torch.randn((8, 9), device=dev, generator=gen))
                r0_ot, r1_ot = sample_ot_coupling(
                    r0, r1, reg=0.05, cost="manifold_sq", manifold=so3, generator=gen
                )
                g_samp = GeodesicProbPath(CondOTScheduler(), so3).sample(
                    r0_ot, r1_ot, torch.full((8,), 0.5, device=dev)
                )
                self.assertEqual(g_samp.x_t.shape, (8, 9))
                self.assertTrue(torch.isfinite(g_samp.dx_t).all())

                p0 = pb.projx(0.4 * torch.randn((8, 3), device=dev, generator=gen))
                p1 = pb.projx(0.4 * torch.randn((8, 3), device=dev, generator=gen))
                p_pb = sinkhorn_plan(
                    p0, p1, reg=0.1, num_iters=200, cost="manifold_sq", manifold=pb
                )
                torch.testing.assert_close(
                    p_pb.sum(dim=0),
                    torch.full((8,), 0.125, device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    p_pb.sum(dim=1),
                    torch.full((8,), 0.125, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )

                se0 = torch.cat(
                    (torch.randn((6, 3), device=dev, generator=gen), r0[:6]), dim=-1
                )
                se1 = torch.cat(
                    (torch.randn((6, 3), device=dev, generator=gen), r1[:6]), dim=-1
                )
                p_se3 = sinkhorn_plan(
                    se0, se1, reg=0.05, cost="manifold_sq", manifold=se3
                )
                self.assertTrue(torch.isfinite(p_se3).all())

                # 2. Differentiable sinkhorn_plan passes torch.autograd.gradcheck in float64 +
                #    sample_ot_coupling preserves autograd through indexed tensors!
                gx0 = torch.randn(
                    (4, 2), dtype=torch.float64, device=dev, generator=gen
                ).requires_grad_(True)
                gx1 = torch.randn(
                    (4, 2), dtype=torch.float64, device=dev, generator=gen
                ).requires_grad_(True)
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda a, b: sinkhorn_plan(
                            a, b, reg=0.2, num_iters=25, normalize_cost=True
                        ),
                        (gx0, gx1),
                        eps=1e-6,
                        atol=1e-4,
                    )
                )
                # Deterministic 3-iteration finite-iteration AD check (fails on CPU/CUDA if
                # row/col amin shifts or separate unnormalized means are detached!).
                g3_x = torch.tensor(
                    [[0.0], [1.0], [2.0]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                g3_y = torch.tensor(
                    [[0.2], [0.7], [1.1]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                for norm_flag in (True, False):
                    self.assertTrue(
                        torch.autograd.gradcheck(
                            lambda a, b, _nf=norm_flag: sinkhorn_plan(
                                a, b, reg=0.05, num_iters=3, normalize_cost=_nf
                            ),
                            (g3_x, g3_y),
                            eps=1e-6,
                            atol=1e-4,
                        )
                    )
                sx0, sx1 = sample_ot_coupling(gx0, gx1, reg=0.1, generator=gen)
                dg0, dg1 = torch.autograd.grad((sx0 + sx1).sum(), (gx0, gx1))
                self.assertTrue(torch.isfinite(dg0).all() and torch.isfinite(dg1).all())
                # B=1 preserves autograd on both eager and compiled CPU/CUDA for replace=True & False,
                # and respects ambient torch.no_grad()!
                for rep_1 in (True, False):
                    b1_x = torch.ones((1, 3), device=dev, requires_grad=True)
                    b1_y = torch.full((1, 3), 2.0, device=dev, requires_grad=True)
                    a1_e, b1_e = sample_ot_coupling(
                        b1_x, b1_y, num_iters=3, replace=rep_1
                    )
                    g1_x, g1_y = torch.autograd.grad(
                        (a1_e + 3.0 * b1_e).sum(), (b1_x, b1_y)
                    )
                    self.assertAlmostEqual(float(g1_x.sum().item()), 3.0, delta=1e-6)
                    self.assertAlmostEqual(float(g1_y.sum().item()), 9.0, delta=1e-6)
                    with torch.no_grad():
                        a1_ng, b1_ng = sample_ot_coupling(
                            b1_x, b1_y, num_iters=3, replace=rep_1
                        )
                        self.assertIsNone(a1_ng.grad_fn)
                        self.assertIsNone(b1_ng.grad_fn)
                    try:
                        f_b1 = torch.compile(
                            lambda xx, yy, _r=rep_1: sample_ot_coupling(
                                xx, yy, num_iters=3, replace=_r
                            ),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        a1_c, b1_c = f_b1(b1_x, b1_y)
                        gc_x, gc_y = torch.autograd.grad(
                            (a1_c + 3.0 * b1_c).sum(), (b1_x, b1_y)
                        )
                        self.assertAlmostEqual(
                            float(gc_x.sum().item()), 3.0, delta=1e-6
                        )
                        self.assertAlmostEqual(
                            float(gc_y.sum().item()), 9.0, delta=1e-6
                        )
                    finally:
                        torch._dynamo.reset()

                # 3. Edge shapes (B=0, B=1, empty feature D=0, identical zero-cost batches)!
                e0 = torch.empty((0, 3), device=dev)
                self.assertEqual(sinkhorn_plan(e0, e0).shape, (0, 0))
                self.assertEqual(sample_ot_coupling(e0, e0)[0].shape, (0, 3))
                one = torch.ones((1, 3), device=dev)
                torch.testing.assert_close(
                    sinkhorn_plan(one, one), torch.ones((1, 1), device=dev)
                )
                self.assertTrue(torch.equal(sample_ot_coupling(one, one)[1], one))
                z_feat = torch.empty((4, 0), device=dev)
                torch.testing.assert_close(
                    sinkhorn_plan(z_feat, z_feat),
                    torch.full((4, 4), 1.0 / 16.0, device=dev),
                )
                same = torch.ones((4, 3), device=dev)
                torch.testing.assert_close(
                    sinkhorn_plan(same, same),
                    torch.full((4, 4), 1.0 / 16.0, device=dev),
                )

                # 4. torch.compile(fullgraph=True) + zero CUDA host syncs!
                try:
                    c_plan = torch.compile(
                        lambda a, b: sinkhorn_plan(a, b, reg=0.05, num_iters=20),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    a_c = torch.randn((4, 4), device=dev, generator=gen)
                    b_c = torch.randn((4, 4), device=dev, generator=gen)
                    torch.testing.assert_close(
                        c_plan(a_c, b_c),
                        sinkhorn_plan(a_c, b_c, reg=0.05, num_iters=20),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    # Dynamic batch replay 4 -> 8 succeeds without SymInt math.log failure!
                    a_c8 = torch.randn((8, 4), device=dev, generator=gen)
                    b_c8 = torch.randn((8, 4), device=dev, generator=gen)
                    torch.testing.assert_close(
                        c_plan(a_c8, b_c8),
                        sinkhorn_plan(a_c8, b_c8, reg=0.05, num_iters=20),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    if dev == "cuda":
                        _ = sinkhorn_plan(a_c, b_c, reg=0.05, num_iters=20)
                        _ = sample_ot_coupling(
                            a_c, b_c, reg=0.05, num_iters=20, generator=gen
                        )
                        torch.cuda.synchronize()
                        torch.cuda.set_sync_debug_mode("error")
                        try:
                            _ = sinkhorn_plan(a_c, b_c, reg=0.05, num_iters=20)
                            _ = sample_ot_coupling(
                                a_c, b_c, reg=0.05, num_iters=20, generator=gen
                            )
                        finally:
                            torch.cuda.set_sync_debug_mode(0)
                finally:
                    torch._dynamo.reset()

    def test_validation_errors_and_nonfinite_handling(self) -> None:
        x = torch.zeros((4, 2))
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sinkhorn_plan(
                torch.ones((2, 2, 3)),
                torch.ones((2, 2, 3)),
                cost="manifold",
                manifold=Euclidean(),
            )
        with self.assertRaises(TypeError):
            sinkhorn_plan(torch.zeros((4, 2), dtype=torch.int64), x)
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, torch.zeros((4, 2), dtype=torch.int64))
        with self.assertRaises(ValueError):
            sinkhorn_plan(torch.tensor(1.0), torch.tensor(1.0))
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, torch.zeros((5, 2)))
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, x, reg=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, reg=0.0)
        with self.assertRaisesRegex(ValueError, "smallest positive normal"):
            sinkhorn_plan(x, x, reg=1e-40)
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, reg=float("inf"))
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, reg=10**400)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, x, num_iters=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, num_iters=0)
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, x, cost=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, cost="manhattan")
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, x, normalize_cost=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sinkhorn_plan(x, x, cost="manifold_sq", manifold=None)
        with self.assertRaises(ValueError):
            sinkhorn_plan(x, x, cost="sq_euclidean", manifold=Euclidean())
        with self.assertRaises(TypeError):
            sample_ot_coupling(x, x, replace=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sample_ot_coupling(x, x, generator="bad")  # type: ignore[arg-type]
        if torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "same device"):
                sinkhorn_plan(x, x.cuda())

        # Non-finite inputs produce NaN plan in sinkhorn_plan and raise ValueError in sample_ot_coupling on CPU!
        bad_1 = torch.tensor([[float("nan"), 0.0]])
        self.assertTrue(torch.isnan(sinkhorn_plan(bad_1, bad_1)).all())
        with self.assertRaisesRegex(ValueError, "non-finite"):
            sample_ot_coupling(bad_1, bad_1)
        bad_4 = torch.zeros((4, 2))
        bad_4[0, 0] = float("nan")
        self.assertTrue(torch.isnan(sinkhorn_plan(bad_4, x)).all())
        with self.assertRaisesRegex(ValueError, "non-finite"):
            sample_ot_coupling(bad_4, x)

    def test_r4_unnormalized_cross_cost_autograd_generator_device_and_manifold_shape(
        self,
    ) -> None:
        """Verify Wave-4 OT numerical, autograd, and validation fixes."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1a. Unnormalized sq_euclidean with huge orthogonal self-norm (||x||^2 = 1e8 >> 2*x.y = 2)
                #     must match exact OT plan 0.5 * sigmoid(4) = 0.491006895 without cancellation.
                x_hi = torch.tensor(
                    [[-1e4, -1.0], [1e4, 1.0]], device=dev, dtype=torch.float32
                )
                y_hi = torch.tensor(
                    [[0.0, -1.0], [0.0, 1.0]], device=dev, dtype=torch.float32
                )
                p_hi = sinkhorn_plan(
                    x_hi, y_hi, reg=1.0, num_iters=100, normalize_cost=False
                )
                exp_diag_hi = 0.5 / (1.0 + math.exp(-4.0))
                torch.testing.assert_close(
                    p_hi,
                    torch.tensor(
                        [
                            [exp_diag_hi, 0.5 - exp_diag_hi],
                            [0.5 - exp_diag_hi, exp_diag_hi],
                        ],
                        device=dev,
                        dtype=torch.float32,
                    ),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # 1b. Unnormalized sq_euclidean with extreme target scale k = 2^32, reg = k
                #     must give exact 0.5 * sigmoid(1) = 0.3655293 (not uniform 0.25).
                k_sc = float(2**32)
                x_sc = torch.tensor([[0.0], [1.0]], device=dev, dtype=torch.float32)
                y_sc = x_sc * k_sc
                p_sc = sinkhorn_plan(
                    x_sc, y_sc, reg=k_sc, num_iters=100, normalize_cost=False
                )
                exp_diag_sc = 0.5 / (1.0 + math.exp(-1.0))
                torch.testing.assert_close(
                    p_sc,
                    torch.tensor(
                        [
                            [exp_diag_sc, 0.5 - exp_diag_sc],
                            [0.5 - exp_diag_sc, exp_diag_sc],
                        ],
                        device=dev,
                        dtype=torch.float32,
                    ),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # 1c. Unnormalized sq_euclidean extreme-scale & tiny-reg stress cases:
                #     reg = finfo.tiny, x = [0, 4e19], y = [-1e38, 0, 1e38], float64 1e-200 vs 1e200,
                #     and x = [0, 1, 2, 3], y = 20 * x, reg = 4.5e-30 (no positive-clamp tie!).
                x_tiny = torch.tensor([[0.0], [10.0]], device=dev, dtype=torch.float32)
                p_tiny = sinkhorn_plan(
                    x_tiny,
                    x_tiny,
                    reg=float(torch.finfo(torch.float32).tiny),
                    normalize_cost=False,
                )
                torch.testing.assert_close(
                    p_tiny,
                    torch.diag(torch.full((2,), 0.5, device=dev, dtype=torch.float32)),
                    rtol=1e-5,
                    atol=1e-5,
                )
                x_4e19 = torch.tensor([[0.0], [4e19]], device=dev, dtype=torch.float32)
                p_4e19 = sinkhorn_plan(x_4e19, x_4e19, reg=1.0, normalize_cost=False)
                torch.testing.assert_close(
                    p_4e19,
                    torch.diag(torch.full((2,), 0.5, device=dev, dtype=torch.float32)),
                    rtol=1e-5,
                    atol=1e-5,
                )
                x_38 = torch.tensor(
                    [[-1.0], [0.0], [1.0]], device=dev, dtype=torch.float32
                )
                y_38 = x_38 * 1e38
                p_38 = sinkhorn_plan(x_38, y_38, reg=0.05, normalize_cost=False)
                torch.testing.assert_close(
                    p_38,
                    torch.diag(
                        torch.full((3,), 1.0 / 3.0, device=dev, dtype=torch.float32)
                    ),
                    rtol=1e-5,
                    atol=1e-5,
                )
                x_200 = torch.tensor(
                    [[-1e-200], [0.0], [1e-200]], device=dev, dtype=torch.float64
                )
                y_200 = torch.tensor(
                    [[-1e200], [0.0], [1e200]], device=dev, dtype=torch.float64
                )
                p_200 = sinkhorn_plan(x_200, y_200, reg=1e-200, normalize_cost=False)
                torch.testing.assert_close(
                    p_200,
                    torch.diag(
                        torch.full((3,), 1.0 / 3.0, device=dev, dtype=torch.float64)
                    ),
                    rtol=1e-6,
                    atol=1e-6,
                )
                x_4p = torch.tensor(
                    [[0.0], [1.0], [2.0], [3.0]], device=dev, dtype=torch.float32
                )
                p_4p = sinkhorn_plan(
                    x_4p,
                    20.0 * x_4p,
                    reg=4.5e-30,
                    num_iters=100,
                    normalize_cost=False,
                )
                torch.testing.assert_close(
                    p_4p,
                    torch.diag(torch.full((4,), 0.25, device=dev, dtype=torch.float32)),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # 1d. Smooth C^inf gradcheck at scale ratio 16x, num_iters>=10 (reg=1.0 & reg=0.2),
                #     tiny scale x=[0, 1e-15] (no lower-clamp grad inflation), and high-offset
                #     [0, 1e7, 1e7+1] / [0, 1e15, 1e15+1] / [-1e14, -1] plans.
                x_t15 = torch.tensor(
                    [[0.0], [1e-15]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                p_t15 = sinkhorn_plan(x_t15, x_t15, reg=1.0, normalize_cost=False)
                (g_t15,) = torch.autograd.grad(p_t15[0, 0], (x_t15,))
                self.assertLess(float(g_t15.abs().max().item()), 1e-10)

                x_1e14 = torch.tensor(
                    [[-1e14, -1.0], [1e14, 1.0]], device=dev, dtype=torch.float32
                )
                y_1e14 = torch.tensor(
                    [[0.0, -1.0], [0.0, 1.0]], device=dev, dtype=torch.float32
                )
                p_1e14 = sinkhorn_plan(x_1e14, y_1e14, reg=1.0, normalize_cost=False)
                torch.testing.assert_close(
                    p_1e14[0, 0],
                    torch.tensor(0.491007, device=dev, dtype=torch.float32),
                    rtol=1e-3,
                    atol=1e-3,
                )
                for big_off in (1e13, 1e14, 1e15):
                    x_big_off = torch.tensor(
                        [[0.0], [big_off], [big_off + 1.0]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    p_big_off = sinkhorn_plan(
                        x_big_off, x_big_off, reg=1.0, normalize_cost=False
                    )
                    torch.testing.assert_close(
                        p_big_off[1, 1],
                        torch.tensor(0.243686, device=dev, dtype=torch.float64),
                        rtol=2e-2,
                        atol=1e-2,
                    )

                # Equal-scale huge orthogonal components (sa == sb == 1e8 / 1e9):
                # both no_grad and requires_grad must agree and match exact 0.491006895 & grad 0.017662706!
                for orth_s in (1e8, 1e9):
                    xo = torch.tensor(
                        [[-orth_s, -1.0, 0.0], [orth_s, 1.0, 0.0]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    yo = torch.tensor(
                        [[0.0, -1.0, -orth_s], [0.0, 1.0, orth_s]],
                        device=dev,
                        dtype=torch.float64,
                    )
                    with torch.no_grad():
                        po_ng = sinkhorn_plan(xo, yo, reg=1.0, normalize_cost=False)
                    xo_g = xo.clone().requires_grad_(True)
                    po_rg = sinkhorn_plan(xo_g, yo, reg=1.0, normalize_cost=False)
                    (go_x,) = torch.autograd.grad(po_rg[0, 0], (xo_g,))
                    torch.testing.assert_close(
                        po_ng[0, 0],
                        torch.tensor(0.491006895, device=dev, dtype=torch.float64),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                    torch.testing.assert_close(
                        po_rg[0, 0].detach(), po_ng[0, 0], rtol=1e-12, atol=1e-12
                    )
                    torch.testing.assert_close(
                        go_x[1, 1],
                        torch.tensor(0.017662706, device=dev, dtype=torch.float64),
                        rtol=1e-4,
                        atol=1e-5,
                    )

                # Two isolated 2x2 orthogonal blocks sharing one batch (global cross large)
                # AND float32 [0, 2^80, 2^80+10] (no premature float32 underflow before scaling)!
                m_blk = 1e8
                a_blk = torch.tensor(
                    [[-m_blk, -1.0, 0.0], [m_blk, 1.0, 0.0]],
                    device=dev,
                    dtype=torch.float64,
                )
                q_blk = a_blk.new_tensor([[m_blk], [m_blk], [-m_blk], [-m_blk]])
                x_blk = torch.cat([a_blk.repeat(2, 1), q_blk], dim=1)
                y_blk = torch.cat([a_blk.flip(1).repeat(2, 1), q_blk], dim=1)
                with torch.no_grad():
                    pb_ng = sinkhorn_plan(x_blk, y_blk, reg=1.0, normalize_cost=False)
                pb_rg = sinkhorn_plan(
                    x_blk.clone().requires_grad_(True),
                    y_blk,
                    reg=1.0,
                    normalize_cost=False,
                )
                torch.testing.assert_close(
                    pb_ng[0, 0],
                    torch.tensor(0.24550344751, device=dev, dtype=torch.float64),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    pb_rg[0, 0].detach(), pb_ng[0, 0], rtol=1e-12, atol=1e-12
                )
                x_2p80 = torch.tensor(
                    [[0.0, 0.0], [2.0**80, 0.0], [2.0**80, 10.0]],
                    device=dev,
                    dtype=torch.float32,
                )
                p_2p80 = sinkhorn_plan(
                    x_2p80, x_2p80.clone(), reg=1.0, normalize_cost=False
                )
                torch.testing.assert_close(
                    p_2p80,
                    torch.diag(
                        torch.full((3,), 1.0 / 3.0, device=dev, dtype=torch.float32)
                    ),
                    rtol=1e-4,
                    atol=1e-4,
                )

                x_s16 = torch.tensor(
                    [[0.0], [1.0], [2.0]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                y_s16 = torch.tensor(
                    [[0.0], [16.0], [32.0]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                self.assertTrue(
                    torch.autograd.gradcheck(
                        lambda a, b: sinkhorn_plan(
                            a, b, reg=1.0, num_iters=5, normalize_cost=False
                        ),
                        (x_s16, y_s16),
                        eps=1e-6,
                        atol=1e-4,
                    )
                )
                x_gc10 = torch.tensor(
                    [[0.0], [0.4], [2.0]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                y_gc10 = torch.tensor(
                    [[0.2], [0.7], [3.5]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                for reg_gc, it_gc in ((1.0, 10), (0.2, 20)):
                    self.assertTrue(
                        torch.autograd.gradcheck(
                            lambda a, b, _r=reg_gc, _i=it_gc: sinkhorn_plan(
                                a, b, reg=_r, num_iters=_i, normalize_cost=False
                            ),
                            (x_gc10, y_gc10),
                            eps=1e-6,
                            atol=1e-4,
                        )
                    )

                # 1e. Unnormalized sq_euclidean with non-finite input and zero partner stays NaN.
                x_inf = torch.tensor([[float("inf")], [0.0]], device=dev)
                y_zero = torch.zeros((2, 1), device=dev)
                self.assertTrue(
                    torch.isnan(
                        sinkhorn_plan(x_inf, y_zero, reg=1.0, normalize_cost=False)
                    ).all()
                )

                # 2. B == 1 and empty-feature (4, 0) preserve autograd graph (including inside vmap),
                #    and 2nd-order vmap+autograd works on CPU & CUDA without _cdist_backward error.
                x1_g = torch.tensor(
                    [[1.0, 2.0, 3.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                y1_g = torch.tensor(
                    [[4.0, 5.0, 6.0]],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                p1_g = sinkhorn_plan(x1_g, y1_g)
                self.assertIsNotNone(p1_g.grad_fn)
                gx1, gy1 = torch.autograd.grad(p1_g.sum(), (x1_g, y1_g))
                torch.testing.assert_close(gx1, torch.zeros_like(x1_g))
                torch.testing.assert_close(gy1, torch.zeros_like(y1_g))

                # Singleton large-value fp16/fp32/fp64 requires_grad must not overflow sum()*0 -> NaN,
                # and normalized sq_euclidean ULP tie must match exact requires_grad/main (no cdist().square() drift).
                for dt_s1, val_s1 in (
                    (torch.float16, 40000.0),
                    (torch.float32, 2e38),
                    (torch.float64, 1e308),
                ):
                    xs1 = torch.tensor(
                        [[val_s1]], device=dev, dtype=dt_s1, requires_grad=True
                    )
                    ps1 = sinkhorn_plan(xs1, xs1)
                    torch.testing.assert_close(
                        ps1, torch.ones((1, 1), device=dev, dtype=dt_s1)
                    )
                    (gs1,) = torch.autograd.grad(ps1.sum(), (xs1,))
                    torch.testing.assert_close(gs1, torch.zeros_like(xs1))
                x_ulp = torch.tensor(
                    [[-1.0, 0.0], [1.0, 0.0]], device=dev, dtype=torch.float32
                )
                y_ulp = torch.tensor(
                    [[-(2.0**-23), -1.0], [2.0**-23, 1.0]],
                    device=dev,
                    dtype=torch.float32,
                )
                with torch.no_grad():
                    p_ulp_ng = sinkhorn_plan(
                        x_ulp, y_ulp, reg=2.0**-22, num_iters=5, normalize_cost=True
                    )
                p_ulp_rg = sinkhorn_plan(
                    x_ulp.clone().requires_grad_(True),
                    y_ulp,
                    reg=2.0**-22,
                    num_iters=5,
                    normalize_cost=True,
                )
                torch.testing.assert_close(
                    p_ulp_ng[0, 0],
                    torch.tensor(0.36552930, device=dev, dtype=torch.float32),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    p_ulp_ng, p_ulp_rg.detach(), rtol=0.0, atol=1e-7
                )
                # Unified chunked reduction also keeps cost="euclidean" bitwise identical between no_grad and grad!
                h_eu = 2.0**-24
                x_eu = torch.zeros((2, 12), device=dev, dtype=torch.float32)
                x_eu[0, 0], x_eu[1, 0] = -1.0, 1.0
                y_eu = torch.full_like(x_eu, 2.0**-12)
                y_eu[1, 0], y_eu[1, 1] = h_eu, 1.0
                y_eu[0] = -y_eu[1]
                with torch.no_grad():
                    pe_ng = sinkhorn_plan(
                        x_eu, y_eu, reg=h_eu, num_iters=3, cost="euclidean"
                    )
                pe_rg = sinkhorn_plan(
                    x_eu.clone().requires_grad_(True),
                    y_eu,
                    reg=h_eu,
                    num_iters=3,
                    cost="euclidean",
                )
                torch.testing.assert_close(pe_ng, pe_rg.detach(), rtol=0.0, atol=0.0)
                if dev == "cpu":
                    torch.testing.assert_close(
                        pe_ng[0, 0],
                        torch.tensor(0.36552930, device=dev, dtype=torch.float32),
                        rtol=1e-5,
                        atol=1e-5,
                    )

                x1_vm = x1_g.detach().unsqueeze(0).clone().requires_grad_(True)
                y1_vm = y1_g.detach().unsqueeze(0).clone().requires_grad_(True)
                p1_vm = torch.vmap(sinkhorn_plan)(x1_vm, y1_vm)
                self.assertIsNotNone(p1_vm.grad_fn)

                x0f = torch.empty((4, 0), device=dev, requires_grad=True)
                y0f = torch.empty((4, 0), device=dev, requires_grad=True)
                p0f = sinkhorn_plan(x0f, y0f)
                self.assertIsNotNone(p0f.grad_fn)
                gx0f, gy0f = torch.autograd.grad(p0f.sum(), (x0f, y0f))
                self.assertEqual(gx0f.shape, (4, 0))
                self.assertEqual(gy0f.shape, (4, 0))

                xv2 = torch.tensor(
                    [[[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                yv2 = torch.tensor(
                    [[[0.1, 0.2], [1.2, 0.3], [1.8, 0.9]]],
                    device=dev,
                    dtype=torch.float64,
                    requires_grad=True,
                )
                for cost_v in ("sq_euclidean", "euclidean"):
                    pv2 = torch.vmap(
                        lambda a, b, _c=cost_v: sinkhorn_plan(
                            a, b, reg=0.5, num_iters=5, cost=_c
                        )
                    )(xv2, yv2)
                    (gv1,) = torch.autograd.grad(
                        pv2.square().sum(), (xv2,), create_graph=True
                    )
                    (gv2,) = torch.autograd.grad(gv1.square().sum(), (xv2,))
                    self.assertTrue(torch.isfinite(gv2).all())

                # vmap(sample_ot_coupling) works cleanly on CPU & CUDA without .item() error.
                rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                with torch.random.fork_rng(devices=rng_devs):
                    s_vm0, s_vm1 = torch.vmap(
                        lambda a, b: sample_ot_coupling(a, b, reg=0.1, num_iters=10),
                        randomness="different",
                    )(xv2.detach().float(), yv2.detach().float())
                self.assertEqual(s_vm0.shape, (1, 3, 2))
                self.assertEqual(s_vm1.shape, (1, 3, 2))

        # 3. sample_ot_coupling validates generator.device even when B <= 1.
        if torch.cuda.is_available():
            g_cpu = torch.Generator(device="cpu").manual_seed(0)
            g_cuda = torch.Generator(device="cuda").manual_seed(0)
            for b_sz in (0, 1):
                with self.assertRaisesRegex(ValueError, "generator device"):
                    sample_ot_coupling(
                        torch.zeros((b_sz, 2), device="cuda"),
                        torch.zeros((b_sz, 2), device="cuda"),
                        generator=g_cpu,
                    )
                with self.assertRaisesRegex(ValueError, "generator device"):
                    sample_ot_coupling(
                        torch.zeros((b_sz, 2), device="cpu"),
                        torch.zeros((b_sz, 2), device="cpu"),
                        generator=g_cuda,
                    )

        # 4. Custom Manifold.dist returning wrong shape raises ValueError (not IndexError).
        class _BadShapeManifold(Euclidean):
            def dist(
                self, x: torch.Tensor, y: torch.Tensor, *, keepdim: bool = False
            ) -> torch.Tensor:
                return torch.zeros((x.shape[0],), device=x.device, dtype=x.dtype)

        with self.assertRaisesRegex(ValueError, "manifold.dist must return shape"):
            sinkhorn_plan(
                torch.zeros((4, 2)),
                torch.zeros((4, 2)),
                cost="manifold",
                manifold=_BadShapeManifold(),
            )

        # 5. Extreme float64 scale separation (1e-200 vs 1e200) and log_f_cap overflow
        #    guard (sa * sb / reg > exp(700) in float64).
        p_cc = sinkhorn_plan(
            torch.tensor([[1e-200], [0.0]], dtype=torch.float64),
            torch.tensor([[1e200], [0.0]], dtype=torch.float64),
            reg=0.1,
            num_iters=30,
            normalize_cost=False,
        )
        torch.testing.assert_close(
            p_cc,
            torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float64),
            rtol=1e-4,
            atol=1e-4,
        )
        p_cap = sinkhorn_plan(
            torch.tensor([[0.0], [1e100]], dtype=torch.float64),
            torch.tensor([[0.0], [1e100]], dtype=torch.float64),
            reg=1e-200,
            num_iters=10,
            normalize_cost=False,
        )
        torch.testing.assert_close(
            p_cap,
            torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float64),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_unnormalized_fallback_and_large_chunk_boundary_dispatch(self) -> None:
        """Verify whole-matrix c_cross / log_orth fallback (>8 chunks) and >4M element dispatch."""
        # B=100, D=1601 needs 9 feature chunks (>8), exercising the whole-matrix path:
        # (a) scale mismatch needs c_cross; (b) equal-scale orthogonal offsets need log_orth.
        batch, dim = 100, 1601
        sign = torch.tensor([-1.0, 1.0], dtype=torch.float64).repeat(batch // 2)
        x_a = torch.zeros(batch, dim, dtype=torch.float64)
        y_a = torch.zeros(batch, dim, dtype=torch.float64)
        x_a[:, 0], x_a[:, 1], y_a[:, 1] = 1e14 * sign, sign, sign
        x_b = torch.zeros(batch, dim, dtype=torch.float64)
        y_b = torch.zeros(batch, dim, dtype=torch.float64)
        x_b[:, 0], x_b[:, 1], y_b[:, 1], y_b[:, 2] = (
            1e9 * sign,
            sign,
            sign,
            1e9 * sign,
        )
        same = (sign[:, None] == sign[None, :]).to(torch.float64)
        for x_0, x_1 in ((x_a, y_a), (x_b, y_b)):
            plan = sinkhorn_plan(x_0, x_1, reg=0.1, num_iters=50, normalize_cost=False)
            torch.testing.assert_close(
                plan, same * (2.0 / batch**2), rtol=1e-6, atol=1e-9
            )
        # Also exercise the differentiable whole-matrix row-chunk branch (>8 chunks, requires_grad)
        # and the >4M-element default dispatch (cdist for no_grad, 4M row chunks for requires_grad).
        p_fb_g = sinkhorn_plan(
            x_a.clone().requires_grad_(True),
            y_a,
            reg=0.1,
            num_iters=5,
            normalize_cost=False,
        )
        self.assertTrue(torch.isfinite(p_fb_g).all())

        # Constant inputs on the >8-chunk float32 whole-matrix path (B=128, D=977) must
        # return exact uniform 1 / B^2 with zero grad (eps_e floor must not underflow float32!).
        for dt_c in (torch.float32, torch.float16, torch.bfloat16):
            for val0, val1 in ((0.0, 0.0), (1.0, 1.0), (1.0, 2.0)):
                xc = torch.full((128, 977), val0, dtype=dt_c, requires_grad=True)
                yc = torch.full((128, 977), val1, dtype=dt_c)
                pc = sinkhorn_plan(xc, yc, reg=1.0, num_iters=2, normalize_cost=False)
                torch.testing.assert_close(
                    pc,
                    torch.full((128, 128), 1.0 / (128 * 128), dtype=dt_c),
                    rtol=1e-2,
                    atol=1e-5,
                )
                (gxc,) = torch.autograd.grad(pc[0, 0], (xc,))
                torch.testing.assert_close(
                    gxc, torch.zeros_like(xc), rtol=0.0, atol=0.0
                )
                with torch.no_grad():
                    pc_ng = sinkhorn_plan(
                        xc.detach(), yc, reg=1.0, num_iters=2, normalize_cost=False
                    )
                torch.testing.assert_close(pc_ng, pc.detach(), rtol=0.0, atol=0.0)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(77)
            xl = torch.randn(65, 960, dtype=torch.float32)  # 65*65*960 = 4,056,000 > 4M
            yl = torch.randn(65, 960, dtype=torch.float32)
        for cost_name in ("sq_euclidean", "euclidean"):
            with torch.no_grad():
                p_cd = sinkhorn_plan(xl, yl, reg=0.5, num_iters=3, cost=cost_name)
            p_ch = sinkhorn_plan(
                xl.clone().requires_grad_(True),
                yl,
                reg=0.5,
                num_iters=3,
                cost=cost_name,
            )
            torch.testing.assert_close(p_cd, p_ch.detach(), rtol=1e-4, atol=1e-5)

    def test_replace_false_above_2_pow_24_is_random_distinct_and_seeded(self) -> None:
        """Verify Gumbel-top-k without-replacement sampling for B > 4096 (B^2 > 2^24)."""
        batch = 4097
        x_0 = torch.linspace(0.0, 1.0, batch, dtype=torch.float32)[:, None]
        x_1 = x_0.flip(0) + 0.5

        def pairs(seed: int) -> torch.Tensor:
            gen = torch.Generator().manual_seed(seed)
            p_0, p_1 = sample_ot_coupling(
                x_0, x_1, reg=5.0, num_iters=1, replace=False, generator=gen
            )
            i = torch.round(p_0[:, 0] * (batch - 1)).long()
            j = (batch - 1) - torch.round((p_1[:, 0] - 0.5) * (batch - 1)).long()
            return i * batch + j

        a, a_again, b = pairs(0), pairs(0), pairs(1)
        self.assertEqual(torch.unique(a).numel(), batch)
        torch.testing.assert_close(
            torch.sort(a).values, torch.sort(a_again).values, rtol=0, atol=0
        )
        self.assertFalse(torch.equal(torch.sort(a).values, torch.sort(b).values))

    def test_dynamic_compile_make_fx_annealing_cap_extreme_scales_and_grad_consistency(
        self,
    ) -> None:
        """Verify dynamic compile, make_fx, annealing cap, extreme costs, D-invariance, and blend AD."""
        from flow_matching.utils.manifolds import Euclidean
        from torch.fx.experimental.proxy_tensor import make_fx

        # 1. torch.compile(fullgraph=True, dynamic=True) on default reg (SymFloat)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(11)
            a_c = torch.randn(4, 3)
            b_c = torch.randn(4, 3)
        try:
            cf_p = torch.compile(
                sinkhorn_plan, fullgraph=True, dynamic=True, backend="aot_eager"
            )
            torch.testing.assert_close(cf_p(a_c, b_c), sinkhorn_plan(a_c, b_c))
            cf_s = torch.compile(
                sample_ot_coupling, fullgraph=True, dynamic=True, backend="aot_eager"
            )
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(5)
                o1_0, o1_1 = cf_s(a_c, b_c)
                torch.default_generator.manual_seed(5)
                o2_0, o2_1 = sample_ot_coupling(a_c, b_c)
            self.assertEqual(o1_0.shape, o2_0.shape)
            self.assertEqual(o1_1.shape, o2_1.shape)
        finally:
            torch._dynamo.reset()

        # 1b. Static fullgraph compile of every cost with normalize_cost=False
        # (PyTorch 2.1-2.14 cannot trace `del` of closure cells: DELETE_DEREF).
        for cost_s in ("sq_euclidean", "euclidean"):
            try:
                cf_u = torch.compile(
                    lambda x, y, c=cost_s: sinkhorn_plan(
                        x, y, cost=c, normalize_cost=False
                    ),
                    fullgraph=True,
                    backend="aot_eager",
                )
                torch.testing.assert_close(
                    cf_u(a_c, b_c),
                    sinkhorn_plan(a_c, b_c, cost=cost_s, normalize_cost=False),
                )
            finally:
                torch._dynamo.reset()

        # 2. make_fx(fake & symbolic) on sample_ot_coupling + symbolic B replay on sinkhorn_plan
        for mode in ("fake", "symbolic"):
            gm_s = make_fx(
                lambda x, y: sample_ot_coupling(x, y, reg=0.5, num_iters=3),
                tracing_mode=mode,
            )(a_c, b_c)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(17)
                r0, r1 = gm_s(a_c, b_c)
            self.assertEqual(r0.shape, a_c.shape)
            self.assertEqual(r1.shape, b_c.shape)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(23)
            x100 = torch.randn(100, 64)
            y100 = torch.randn(100, 64)
            x110 = torch.randn(110, 64)
            y110 = torch.randn(110, 64)
        for norm_flag in (True, False):

            def _make_sinkhorn_fn(nf: bool):
                return lambda x, y: sinkhorn_plan(
                    x, y, reg=0.5, num_iters=3, normalize_cost=nf
                )

            fn_m = _make_sinkhorn_fn(norm_flag)
            gm_m = make_fx(fn_m, tracing_mode="symbolic")(x100, y100)
            torch.testing.assert_close(
                gm_m(x110, y110), fn_m(x110, y110), rtol=1e-4, atol=1e-5
            )

        # 2b. make_fx real/fake traces have static shapes, so they must take the
        # eager branch: B=300, D=200 is not small_work, and the traced plan and
        # gradient must equal eager.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(41)
            x300 = torch.randn(300, 200)
            y300 = torch.randn(300, 200)
            w300 = torch.randn(300, 300)

        def _plan_unnorm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return sinkhorn_plan(x, y, reg=0.5, num_iters=3, normalize_cost=False)

        def _grad_unnorm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x = x.detach().requires_grad_(True)
            with torch.enable_grad():
                return torch.autograd.grad((_plan_unnorm(x, y) * w300).sum(), (x,))[0]

        gm_real = make_fx(_plan_unnorm, tracing_mode="real")(x300, y300)
        gm_fake = make_fx(_plan_unnorm, tracing_mode="fake")(x300, y300)
        for gm_u in (gm_real, gm_fake):
            torch.testing.assert_close(
                gm_u(x300, y300), _plan_unnorm(x300, y300), rtol=0.0, atol=0.0
            )
        gm_g = make_fx(_grad_unnorm, tracing_mode="real")(x300, y300)
        torch.testing.assert_close(
            gm_g(x300, y300), _grad_unnorm(x300, y300), rtol=0.0, atol=0.0
        )

        # 3. Annealing cap at tiny reg (f64 uniform collapse + f32 NaN grad)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            x64 = torch.randn((6, 2), dtype=torch.float64)
            y64 = torch.randn((6, 2), dtype=torch.float64)
        c64 = (x64[:, None] - y64[None, :]).square().sum(-1)
        p100 = sinkhorn_plan(x64, y64, reg=1e-250, num_iters=100)
        self.assertLess((p100 * c64).sum().item(), c64.mean().item() * 0.65)
        self.assertGreater(p100.max().item(), 0.16)
        x32 = x64.float().requires_grad_(True)
        y32 = y64.float().requires_grad_(True)
        p32 = sinkhorn_plan(x32, y32, reg=1e-35, num_iters=20)
        gx, gy = torch.autograd.grad(p32.square().sum(), (x32, y32))
        self.assertTrue(torch.isfinite(gx).all() and torch.isfinite(gy).all())

        # 3b. The same tiny-reg annealing cap on the deferred-scale (normalize_cost=False) branch
        for cost_t in ("sq_euclidean", "euclidean"):
            c_t = c64 if cost_t == "sq_euclidean" else c64.sqrt()
            p_t = sinkhorn_plan(
                x64, y64, reg=1e-250, num_iters=100, cost=cost_t, normalize_cost=False
            )
            self.assertLess((p_t * c_t).sum().item(), c_t.mean().item() * 0.75)
            self.assertGreater(p_t.max().item(), 0.16)
            x32_t = x64.float().requires_grad_(True)
            p32_t = sinkhorn_plan(
                x32_t,
                y64.float(),
                reg=1e-35,
                num_iters=20,
                cost=cost_t,
                normalize_cost=False,
            )
            (gx_t,) = torch.autograd.grad(p32_t.square().sum(), (x32_t,))
            self.assertTrue(torch.isfinite(gx_t).all())

        # 4. Unnormalized large coordinates: sq_euclidean f64, euclidean f32, manifold_sq f32
        x_sq64 = torch.tensor([[-1.5e308], [-1.5e308], [1.5e308]], dtype=torch.float64)
        p_sq64 = sinkhorn_plan(x_sq64, x_sq64, reg=1.0, normalize_cost=False)
        torch.testing.assert_close(
            p_sq64.diag(),
            torch.tensor([1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-6,
        )
        x_euc = torch.tensor([[-(2.0**127)], [2.0**127]], dtype=torch.float32)
        p_euc = sinkhorn_plan(
            x_euc, x_euc, reg=1.0, cost="euclidean", normalize_cost=False
        )
        torch.testing.assert_close(
            p_euc.diag(),
            torch.tensor([0.5, 0.5], dtype=torch.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        x_msq = torch.tensor([[0.0], [2e19]], dtype=torch.float32)
        p_msq = sinkhorn_plan(
            x_msq,
            x_msq,
            reg=1e38,
            cost="manifold_sq",
            manifold=Euclidean(),
            normalize_cost=False,
        )
        self.assertTrue(torch.isfinite(p_msq).all())
        torch.testing.assert_close(
            p_msq[0, 0],
            torch.tensor(0.5 / (1.0 + math.exp(-4.0)), dtype=torch.float32),
            rtol=1e-4,
            atol=1e-4,
        )

        # 5. Unnormalized euclidean mixed-scale [0, 1, 1e9] avoids mean-rounding collision
        x_mix = torch.tensor([[0.0], [1.0], [1e9]], dtype=torch.float32)
        p_mix = sinkhorn_plan(
            x_mix, x_mix, reg=0.05, cost="euclidean", normalize_cost=False
        )
        torch.testing.assert_close(
            p_mix.diag(),
            torch.full((3,), 1.0 / 3.0, dtype=torch.float32),
            rtol=1e-4,
            atol=1e-4,
        )

        # 6. Orthogonal asymmetric cancellation + D=976 vs D=977 invariance
        xo = torch.tensor(
            [[-1e4, -1e-10], [0.0, 0.0], [1e4, 1e-10]], dtype=torch.float64
        )
        yo = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        po = sinkhorn_plan(xo, yo, reg=1e-10, num_iters=100, normalize_cost=False)
        self.assertGreater(po[0, 0].item(), 0.24)
        self.assertLess(po[0, 2].item(), 0.01)

        for feat_d in (976, 977):
            xd = torch.zeros(128, feat_d, dtype=torch.float32)
            xd[:, 0] = 1024.0 * torch.tensor([1.0, -1.0, 0.0, 0.0]).repeat(32)
            xd[:, 2] = torch.tensor([0.125, -0.125]).repeat(64)
            yd = xd.clone()
            yd[:, :3] = xd[:, [1, 0, 2]]
            pd = sinkhorn_plan(xd, yd, normalize_cost=False)
            self.assertAlmostEqual(
                128.0 * pd[2, ::2].sum().item(),
                1.0 / (1.0 + math.exp(-(0.25**2) / 0.05)),
                places=4,
            )

        # 7. Blend-zone AD matches finite differences (4 < |delta| < 6) and B=0 preserves grad_fn
        a_b = torch.tensor(
            [[60.0, 20.0], [70.0, 50.0], [-60.0, 50.0], [50.0, 60.0]],
            dtype=torch.float64,
        )
        b_b = torch.tensor(
            [[0.1, -0.8], [0.6, 0.2], [-0.5, -0.7], [-0.7, 0.9]], dtype=torch.float64
        )
        z_b = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        out_b = sinkhorn_plan(a_b * z_b, b_b, normalize_cost=False)[0, 0]
        out_b.backward()
        h = 1e-5
        fd_b = (
            sinkhorn_plan(a_b * (1.0 + h), b_b, normalize_cost=False)[0, 0]
            - sinkhorn_plan(a_b * (1.0 - h), b_b, normalize_cost=False)[0, 0]
        ) / (2.0 * h)
        self.assertIsNotNone(z_b.grad)
        if z_b.grad is not None:
            torch.testing.assert_close(z_b.grad, fd_b, rtol=1e-4, atol=1e-5)

        g_gc = torch.Generator().manual_seed(12345)
        gx0 = torch.randn((4, 3), dtype=torch.float64, generator=g_gc).requires_grad_(
            True
        )
        gx1 = (
            torch.randn((4, 3), dtype=torch.float64, generator=g_gc) * 100.0
        ).requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda p, q: sinkhorn_plan(
                    p, q, reg=2.0, num_iters=3, normalize_cost=False
                ),
                (gx0, gx1),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )

        x0_e = torch.empty((0, 3), requires_grad=True)
        x1_e = torch.empty((0, 3), requires_grad=True)
        p_e = sinkhorn_plan(x0_e, x1_e)
        self.assertTrue(p_e.requires_grad)
        g0_e, g1_e = torch.autograd.grad(p_e.sum(), (x0_e, x1_e))
        self.assertEqual(g0_e.shape, x0_e.shape)
        self.assertEqual(g1_e.shape, x1_e.shape)

        # 8. Forward-AD / 2nd-order AD near metric_d = 6.0 - 1e-6, tiny-shifted & skewed centering, and rotated orthogonal subspaces
        sc_6 = math.exp(6.0 - 1e-6)
        x_6 = torch.tensor(
            [[0.0], [1.0], [2.0]], dtype=torch.float64, requires_grad=True
        )
        y_6 = torch.tensor(
            [[0.0], [sc_6], [2.0 * sc_6]], dtype=torch.float64, requires_grad=True
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda a, b: sinkhorn_plan(
                    a, b, reg=50.0, num_iters=4, normalize_cost=False
                ),
                (x_6, y_6),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
                check_forward_ad=True,
            )
        )
        base_s = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float32)
        c0_s, st_s = 3.0 * (2.0**-80), 2.0**-102
        sh_s = torch.tensor(
            [[c0_s], [c0_s + st_s], [c0_s + 2.0 * st_s]], dtype=torch.float32
        )
        torch.testing.assert_close(
            sinkhorn_plan(
                sh_s, sh_s, reg=0.4, cost="sq_euclidean", normalize_cost=True
            ),
            sinkhorn_plan(
                base_s, base_s, reg=0.4, cost="sq_euclidean", normalize_cost=True
            ),
            rtol=1e-5,
            atol=1e-5,
        )
        x_sk = torch.full((256, 1), 1e9, dtype=torch.float32)
        x_sk[0, 0], x_sk[1, 0] = 1e7, 1e7 + 1.0
        p_sk = sinkhorn_plan(
            x_sk, x_sk, reg=0.05, cost="euclidean", normalize_cost=False
        )
        self.assertGreater(p_sk[0, 0].item(), p_sk[0, 1].item() * 1.5)
        c_rot = 1e9 / math.sqrt(2.0)
        x_rot = torch.tensor(
            [[-c_rot, -c_rot, -1.0], [c_rot, c_rot, 1.0]], dtype=torch.float64
        )
        y_rot = torch.tensor(
            [[-c_rot, c_rot, -1.0], [c_rot, -c_rot, 1.0]], dtype=torch.float64
        )
        p_rot = sinkhorn_plan(x_rot, y_rot, reg=1.0, normalize_cost=False)
        torch.testing.assert_close(
            p_rot[0, 0],
            torch.tensor(0.5 / (1.0 + math.exp(-4.0)), dtype=torch.float64),
            rtol=1e-5,
            atol=1e-5,
        )
        # High-D (D=128000 & D=128001) moderate & extreme scale-invariant accuracy + grad
        exp_sig = 0.5 / (1.0 + math.exp(-1.0))
        for vals, reg_v, exp_g in (
            (([512.0, 0.125, 512.0], [512.0, 0.125, -512.0]), 0.0625, 0.39322391),
            (([2.0**62, 1.0, 0.0], [0.0, 1.0, 2.0**62]), 4.0, 0.049152985),
            (([2.0**80, 1.0, 0.0], [0.0, 1.0, 2.0**80]), 4.0, 0.049152985),
        ):
            for d_hi in (128000, 128001):
                p_hi = torch.zeros(d_hi, dtype=torch.float32)
                q_hi = torch.zeros(d_hi, dtype=torch.float32)
                p_hi[:3] = torch.tensor(vals[0])
                q_hi[:3] = torch.tensor(vals[1])
                a_hi = torch.stack([p_hi, -p_hi]).requires_grad_(True)
                b_hi = torch.stack([q_hi, -q_hi])
                P_hi = sinkhorn_plan(
                    a_hi, b_hi, reg=reg_v, normalize_cost=False, num_iters=100
                )
                (ga_hi,) = torch.autograd.grad(P_hi[0, 0], (a_hi,))
                torch.testing.assert_close(
                    P_hi[0, 0].item(), exp_sig, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    ga_hi[0, 1].item(), exp_g, rtol=1e-4, atol=1e-4
                )
        # _SqEuclideanCdistFn: exact gradients (and double backward) on its own, and on the
        # eager sinkhorn path that uses it (B=128, D=1000 is not small_work) against the
        # functorch path, which bypasses the Function and differentiates direct differences.
        from flow_matching.path.ot_coupling import _SqEuclideanCdistFn

        g_fn = torch.Generator().manual_seed(29)
        a_fn = torch.randn(5, 3, dtype=torch.float64, generator=g_fn).requires_grad_(
            True
        )
        b_fn = torch.randn(4, 3, dtype=torch.float64, generator=g_fn).requires_grad_(
            True
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            self.assertTrue(
                torch.autograd.gradcheck(_SqEuclideanCdistFn.apply, (a_fn, b_fn))
            )
            self.assertTrue(
                torch.autograd.gradgradcheck(_SqEuclideanCdistFn.apply, (a_fn, b_fn))
            )
        x_fn = torch.randn(128, 1000, dtype=torch.float64, generator=g_fn)
        y_fn = torch.randn(128, 1000, dtype=torch.float64, generator=g_fn)
        w_fn = torch.randn(128, 128, dtype=torch.float64, generator=g_fn)

        def _fn_loss(xx: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
            return (
                sinkhorn_plan(xx, yy, reg=0.5, num_iters=5, normalize_cost=False) * w_fn
            ).sum()

        x_req = x_fn.clone().requires_grad_(True)
        y_req = y_fn.clone().requires_grad_(True)
        g_eager = torch.autograd.grad(_fn_loss(x_req, y_req), (x_req, y_req))
        g_func = torch.func.grad(_fn_loss, argnums=(0, 1))(x_fn, y_fn)
        for ge, gf in zip(g_eager, g_func):
            torch.testing.assert_close(ge, gf, rtol=1e-9, atol=1e-12)

        # Scale-invariant log_orth_l AD == central FD parity, per-coord shift (D=64000/64001 & D=2 1e9),
        # and high-range float32 manifold_sq Euclidean accuracy
        a_sc = torch.tensor(
            [[40.0] * 3, [-40.0] * 3, [60.0] * 3, [0.0] * 3], dtype=torch.float64
        )
        b_sc = torch.tensor(
            [
                [30.0, 30.0, -59.4],
                [-40.0, -40.0, 79.2],
                [-50.0, -50.0, 100.8],
                [-40.0, -40.0, 79.0],
            ],
            dtype=torch.float64,
        )
        z_sc = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        y_sc = sinkhorn_plan(
            a_sc * z_sc, b_sc, reg=0.05, num_iters=100, normalize_cost=False
        )[0, 1]
        (ad_sc,) = torch.autograd.grad(y_sc, (z_sc,))
        h_sc = 1e-6
        fd_sc = (
            sinkhorn_plan(
                a_sc * (1.0 + h_sc),
                b_sc,
                reg=0.05,
                num_iters=100,
                normalize_cost=False,
            )[0, 1]
            - sinkhorn_plan(
                a_sc * (1.0 - h_sc),
                b_sc,
                reg=0.05,
                num_iters=100,
                normalize_cost=False,
            )[0, 1]
        ) / (2.0 * h_sc)
        torch.testing.assert_close(ad_sc, fd_sc, rtol=1e-4, atol=1e-7)

        for dt_b, d_b, mag_b in (
            (torch.float32, 64000, 4096.0),
            (torch.float32, 64001, 4096.0),
            (torch.float64, 2, 1e9),
        ):
            a_b = torch.zeros(4, d_b, dtype=dt_b)
            a_b[:, 0] = torch.tensor([mag_b, mag_b, -mag_b, -mag_b], dtype=dt_b)
            a_b[:, 1] = torch.tensor([0.125, -0.125, 0.125, -0.125], dtype=dt_b)
            b_b = a_b.clone()
            b_b[:, 0] *= 2.0
            p_b = sinkhorn_plan(a_b, b_b, reg=0.05, num_iters=100, normalize_cost=False)
            torch.testing.assert_close(
                4.0 * p_b[0, 0].item(), 0.77729988, rtol=1e-5, atol=1e-5
            )

        a_m19 = torch.tensor([[0.0], [1.0], [1e19]], dtype=torch.float32)
        p_m19 = sinkhorn_plan(
            a_m19,
            a_m19,
            reg=0.05,
            num_iters=100,
            normalize_cost=False,
            cost="manifold_sq",
            manifold=Euclidean(),
        )
        torch.testing.assert_close(p_m19[0, 0].item(), 1.0 / 3.0, rtol=1e-5, atol=1e-5)

    def test_normalized_tiny_reg_near_tie_precision_and_gradients(self) -> None:
        """Verify normalized Euclidean/sq_euclidean tiny-reg near-ties match closed-form oracle and grads."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for cost in ("euclidean", "sq_euclidean"):
                for bits in (12, 24):
                    h = 2.0**-bits
                    for n, z in ((0, 0), (10, 4), (128, 1)):
                        with self.subTest(dev=dev, cost=cost, bits=bits, n=n, z=z):
                            a = torch.zeros(
                                (2, 2 + n + z), device=dev, dtype=torch.float32
                            )
                            a[0, 0], a[1, 0] = -1.0, 1.0

                            def _f(p: torch.Tensor) -> torch.Tensor:
                                b = torch.cat(
                                    (
                                        p.view(1),
                                        p.new_ones(1),
                                        p.new_full((n,), 2.0**-12),
                                        p.new_zeros(z),
                                    )
                                )
                                return sinkhorn_plan(
                                    a,
                                    torch.stack((-b, b)),
                                    reg=h,
                                    num_iters=3,
                                    cost=cost,
                                    normalize_cost=True,
                                )[0, 0]

                            def _ref(p_val: float) -> float:
                                q = 2.0 + p_val * p_val + n * (2.0**-24)
                                if cost == "euclidean":
                                    d_sum = math.sqrt(q + 2.0 * p_val) + math.sqrt(
                                        q - 2.0 * p_val
                                    )
                                    logit = (8.0 * p_val / h) / (d_sum * d_sum)
                                else:
                                    logit = (4.0 * p_val / h) / q
                                return 0.5 / (1.0 + math.exp(-logit))

                            t_p = torch.tensor(
                                h, device=dev, dtype=torch.float32, requires_grad=True
                            )
                            v = _f(t_p)
                            (g,) = torch.autograd.grad(v, (t_p,))
                            delta = h * (2.0**-15)
                            dg = (_ref(h + delta) - _ref(h - delta)) / (2.0 * delta)
                            self.assertLess(abs(v.item() - _ref(h)), 1e-5)
                            self.assertLess(abs((g.item() - dg) / dg), 1e-4)

        # Zero-feature padding invariance at larger batch/feature shapes (B=128, D=976 vs 977)
        h24 = 2.0**-24
        for d_pad in (976, 977):
            a_p = torch.zeros((128, d_pad), dtype=torch.float32)
            a_p[:64, 0], a_p[64:, 0] = -1.0, 1.0
            b_p = torch.zeros((128, d_pad), dtype=torch.float32)
            b_p[:64, 0], b_p[:64, 1] = -h24, -1.0
            b_p[64:, 0], b_p[64:, 1] = h24, 1.0
            p_p = sinkhorn_plan(
                a_p, b_p, reg=h24, num_iters=3, cost="euclidean", normalize_cost=True
            )
            self.assertAlmostEqual(p_p[:64, :64].sum().item(), 0.36552929, delta=1e-5)

        # Entropic-OT optimality (log cross-ratio, not only marginals) & gradient at tiny reg:
        # for x = [0, h, 1], y = [0, 1, 1] with reg = h = 2^-20 / 2^-24 / 2^-28, normalized
        # squared mean m = (5 - 4h + 3h^2)/9, optimal positive plan satisfies
        # log(P00 * P11 / (P10 * P01)) == 2 / m and P00 == (1/3) / (1 + exp(-1/m)).
        for bits_opt in (20, 24, 28):
            h_opt = 2.0**-bits_opt
            m_opt = (5.0 - 4.0 * h_opt + 3.0 * h_opt * h_opt) / 9.0
            x_opt = torch.tensor(
                [[0.0], [h_opt], [1.0]], dtype=torch.float64, requires_grad=True
            )
            y_opt = torch.tensor([[0.0], [1.0], [1.0]], dtype=torch.float64)
            p_opt = sinkhorn_plan(
                x_opt,
                y_opt,
                reg=h_opt,
                num_iters=400,
                cost="sq_euclidean",
                normalize_cost=True,
            )
            log_cr = torch.log(
                (p_opt[0, 0] * p_opt[1, 1]) / (p_opt[1, 0] * p_opt[0, 1])
            )
            self.assertAlmostEqual(log_cr.item(), 2.0 / m_opt, delta=1e-3)
            self.assertAlmostEqual(
                p_opt[0, 0].item(),
                (1.0 / 3.0) / (1.0 + math.exp(-1.0 / m_opt)),
                delta=1e-4,
            )
            (gx_opt,) = torch.autograd.grad(p_opt[0, 0], (x_opt,))
            a_opt = (1.0 / 3.0) / (1.0 + math.exp(-1.0 / m_opt))
            dp_opt = (
                a_opt
                * (1.0 - 3.0 * a_opt)
                * (1.0 / m_opt - h_opt * (6.0 * h_opt - 4.0) / (9.0 * m_opt * m_opt))
            )
            self.assertAlmostEqual(gx_opt[1, 0].item() * h_opt, dp_opt, delta=1e-4)

        # float32 log-kernels cannot resolve reg = 2^-24 (entries near 3e7 round to
        # multiples of 2): the plan may stall, but its gradient must stay bounded.
        h32 = 2.0**-24
        for cost32 in ("sq_euclidean", "euclidean", "manifold_sq"):
            for iters32 in (400, 800):
                with self.subTest(cost=cost32, num_iters=iters32):
                    x32 = torch.tensor(
                        [[0.0], [h32], [1.0]], dtype=torch.float32, requires_grad=True
                    )
                    y32 = torch.tensor([[0.0], [1.0], [1.0]], dtype=torch.float32)
                    p32 = sinkhorn_plan(
                        x32,
                        y32,
                        reg=h32,
                        num_iters=iters32,
                        cost=cost32,
                        manifold=Euclidean() if cost32 == "manifold_sq" else None,
                        normalize_cost=True,
                    )
                    (g32,) = torch.autograd.grad(p32[0, 0], (x32,))
                    self.assertLessEqual(g32.abs().max().item() * h32, 1.0)

        # Dynamic fullgraph compile on tiny-reg normalized cost succeeds cleanly
        try:
            comp = torch.compile(
                lambda x, y: sinkhorn_plan(
                    x, y, reg=2.0**-12, num_iters=3, cost="euclidean"
                ),
                fullgraph=True,
                dynamic=True,
                backend="aot_eager",
            )
            a2 = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
            b2 = torch.tensor(
                [[-(2.0**-12), -1.0], [2.0**-12, 1.0]], dtype=torch.float32
            )
            torch.testing.assert_close(
                comp(a2, b2),
                sinkhorn_plan(a2, b2, reg=2.0**-12, num_iters=3, cost="euclidean"),
                rtol=0.0,
                atol=0.0,
            )
        finally:
            torch._dynamo.reset()

    def test_tiny_reg_annealing_schedule_and_float64_work(self) -> None:
        """Verify tiny-reg annealing step counts and early float32 cast work budget."""
        from torch.utils._python_dispatch import TorchDispatchMode

        class _SquareOps(TorchDispatchMode):
            # (B, B) clamp_min ops: one per annealing step plus the final kernel.
            def __init__(self, b: int) -> None:
                super().__init__()
                self.b = b
                self.clamps = 0
                self.f64 = 0

            def __torch_dispatch__(
                self,
                func: object,
                types: object,
                args: tuple = (),
                kwargs: object = None,
            ) -> object:
                kw = kwargs if isinstance(kwargs, dict) else {}
                out = func(*args, **kw)  # type: ignore[operator]
                if isinstance(out, torch.Tensor) and tuple(out.shape) == (
                    self.b,
                    self.b,
                ):
                    self.clamps += str(func).startswith("aten.clamp_min")
                    self.f64 += out.dtype == torch.float64
                return out

        b = 16
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(3)
            x_s = torch.randn(b, 4, dtype=torch.float64)
            y_s = torch.randn(b, 4, dtype=torch.float64)
        # 40 annealing steps for reg >= 0.5 / 2^10 and for float32 inputs; float64
        # inputs below use 4 steps per halving of reg, capped at num_iters // 2.
        cases = (
            (torch.float64, 9e-4, 100, 40),
            (torch.float64, 2.0**-20, 100, 50),
            (torch.float64, 2.0**-20, 400, 76),
            (torch.float32, 2.0**-20, 400, 40),
        )
        for dt, reg, iters, steps in cases:
            with self.subTest(dtype=dt, reg=reg, num_iters=iters):
                rec = _SquareOps(b)
                with torch.no_grad(), rec:
                    sinkhorn_plan(x_s.to(dt), y_s.to(dt), reg=reg, num_iters=iters)
                self.assertEqual(rec.clamps, steps + 1)
                if dt == torch.float32:
                    # Only the cost, its normalization and centering run in float64.
                    self.assertLessEqual(rec.f64, 6)


if __name__ == "__main__":
    unittest.main()
