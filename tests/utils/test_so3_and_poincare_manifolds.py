# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.path import GeodesicProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from flow_matching.solver import RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import (
    Euclidean,
    geodesic,
    Manifold,
    PoincareBall,
    ProductManifold,
    SO3,
)
from torch import nn, Tensor


def _axis_angle_to_rot(axis: Tensor, angle: Tensor) -> Tensor:
    """Independent Rodrigues oracle from unit axis (..., 3) and angle (...)."""
    ax = axis / axis.norm(dim=-1, keepdim=True)
    x, y, z = ax[..., 0], ax[..., 1], ax[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype).expand_as(K)
    s = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    c = (1.0 - torch.cos(angle)).unsqueeze(-1).unsqueeze(-1)
    return eye + s * K + c * torch.matmul(K, K)


class TestSO3AndPoincareManifolds(unittest.TestCase):
    def _devices(self) -> tuple[str, ...]:
        return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

    def test_so3_group_properties_polar_gradients_and_near_pi(self) -> None:
        so3 = SO3()
        for dev in self._devices():
            with self.subTest(device=dev):
                gen = torch.Generator(device=dev).manual_seed(2026)
                raw = torch.randn(
                    (16, 9), generator=gen, device=dev, dtype=torch.float64
                )
                r0 = so3.projx(raw)
                r1 = so3.projx(
                    torch.randn((16, 9), generator=gen, device=dev, dtype=torch.float64)
                )
                r0_m = SO3.to_matrix(r0)
                eye = torch.eye(3, device=dev, dtype=torch.float64).expand_as(r0_m)
                torch.testing.assert_close(
                    torch.matmul(r0_m.transpose(-2, -1), r0_m),
                    eye,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    torch.linalg.det(r0_m),
                    torch.ones(16, device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                # Reflected (det = -1) restores det = +1; int64 promotes to float!
                ref_m = r0_m.clone()
                ref_m[..., :, 2] *= -1.0
                proj_ref = SO3.to_matrix(so3.projx(SO3.from_matrix(ref_m)))
                torch.testing.assert_close(
                    torch.linalg.det(proj_ref),
                    torch.ones(16, device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )
                int_mat = torch.tensor(
                    [[1, 1, 0], [-1, 1, 0], [0, 0, 1]], dtype=torch.int64, device=dev
                )
                proj_int = so3.projx(SO3.from_matrix(int_mat))
                self.assertTrue(proj_int.is_floating_point())
                torch.testing.assert_close(
                    torch.linalg.det(SO3.to_matrix(proj_int)),
                    torch.tensor(1.0, device=dev, dtype=proj_int.dtype),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # Zero & rank-1 matrices produce finite proper rotations & finite 0 grad!
                z_mat = torch.zeros(
                    (2, 9), dtype=torch.float64, device=dev, requires_grad=True
                )
                z_proj = so3.projx(z_mat)
                self.assertTrue(torch.isfinite(z_proj).all())
                (gz,) = torch.autograd.grad(z_proj.square().sum(), (z_mat,))
                self.assertTrue(torch.isfinite(gz).all())

                # Exact polar derivative at BOTH w = 0.0 (identity) AND w = 0.5 (repeated singular values)!
                # polar(I + w * K) = R_z(atan(w)) => d(R[1, 0])/dw = (1 + w^2)^(-3/2)!
                K = torch.tensor(
                    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                )
                I3 = torch.eye(3, dtype=torch.float64, device=dev)
                for w_val in (0.0, 0.5):
                    for scale_val in (1.0, 1e-5):
                        w = torch.tensor(
                            w_val, dtype=torch.float64, device=dev, requires_grad=True
                        )
                        expected_dw = (1.0 + w_val * w_val) ** (-1.5)
                        r_p = so3.projx(SO3.from_matrix(scale_val * (I3 + w * K)))
                        (dw,) = torch.autograd.grad(SO3.to_matrix(r_p)[1, 0], (w,))
                        torch.testing.assert_close(
                            dw,
                            torch.tensor(expected_dw, dtype=torch.float64, device=dev),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        # Also exact under forward-mode torch.func.jvp!
                        jvp_res = torch.func.jvp(
                            lambda ww, sc=scale_val: SO3.to_matrix(
                                so3.projx(SO3.from_matrix(sc * (I3 + ww * K)))
                            )[1, 0],
                            (torch.tensor(w_val, dtype=torch.float64, device=dev),),
                            (torch.tensor(1.0, dtype=torch.float64, device=dev),),
                        )
                        jvp_out = jvp_res[1]
                        torch.testing.assert_close(
                            jvp_out,
                            torch.tensor(expected_dw, dtype=torch.float64, device=dev),
                            rtol=1e-12,
                            atol=1e-12,
                        )

                # Real RiemannianODESolver(enable_grad=True, return_intermediates=True) on SO(3)!
                w_param = nn.Parameter(
                    torch.tensor(0.0, dtype=torch.float64, device=dev)
                )
                r_init = SO3.from_matrix(I3.unsqueeze(0))

                class _SpinModel(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(nn.Identity())

                    def forward(self, x: Tensor, t: Tensor, **kw: object) -> Tensor:
                        xm = SO3.to_matrix(x)
                        return SO3.from_matrix(w_param * torch.matmul(xm, K))

                r_solver = RiemannianODESolver(
                    velocity_model=_SpinModel(), manifold=so3
                )
                traj = r_solver.sample(
                    x_init=r_init,
                    step_size=None,
                    method="euler",
                    time_grid=torch.tensor([0.0, 1.0], dtype=torch.float64, device=dev),
                    return_intermediates=True,
                    enable_grad=True,
                )
                (gw_sol,) = torch.autograd.grad(
                    SO3.to_matrix(traj[-1])[0, 1, 0], (w_param,)
                )
                torch.testing.assert_close(
                    gw_sol,
                    torch.tensor(1.0, dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # Tangent space, exp/log round-trip, distance, near-pi & exact pi rotations!
                u = so3.logmap(r0, r1)
                body = torch.matmul(r0_m.transpose(-2, -1), SO3.to_matrix(u))
                torch.testing.assert_close(
                    body + body.transpose(-2, -1),
                    torch.zeros_like(body),
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(so3.proju(r0, u), u, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(
                    so3.expmap(r0, u), r1, rtol=1e-11, atol=1e-11
                )
                d = so3.dist(r0, r1)
                self.assertEqual(so3.dist(r0, r1, keepdim=True).shape, (16, 1))
                torch.testing.assert_close(
                    d, so3._dist_components(r0, r1).norm(dim=-1), rtol=1e-12, atol=1e-12
                )

                axes = torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [1.0, 2.0, -3.0],
                        [-2.0, 1.0, 0.5],
                        [0.3, -0.7, 1.1],
                    ],
                    dtype=torch.float64,
                    device=dev,
                )
                angles = torch.tensor(
                    [0.0, 1e-6, 0.7, 2.5, math.pi - 1e-5, math.pi],
                    dtype=torch.float64,
                    device=dev,
                )
                r_oracle = SO3.from_matrix(_axis_angle_to_rot(axes, angles))
                r_id = SO3.from_matrix(
                    torch.eye(3, device=dev, dtype=torch.float64).expand(6, 3, 3)
                )
                torch.testing.assert_close(
                    so3.dist(r_id, r_oracle), angles, rtol=1e-11, atol=1e-11
                )
                torch.testing.assert_close(
                    so3.expmap(r_id, so3.logmap(r_id, r_oracle)),
                    r_oracle,
                    rtol=1e-10,
                    atol=1e-10,
                )

                # 1st & 2nd-order finite autograd at coincidence (r0 == r0) and unbatched (9,)!
                r_req = r0[:4].clone().requires_grad_(True)
                u_zero = torch.zeros_like(r_req, requires_grad=True)
                g_u = torch.autograd.grad(
                    so3.expmap(r_req, u_zero).square().sum(), u_zero, create_graph=True
                )[0]
                g2_u = torch.autograd.grad(g_u.square().sum(), u_zero)[0]
                self.assertTrue(
                    torch.isfinite(g_u).all() and torch.isfinite(g2_u).all()
                )
                self.assertEqual(so3.dist(r0[0], r1[0]).shape, ())

    def test_so3_geodesic_velocity_se3_product_and_riemannian_ode_solver(self) -> None:
        so3 = SO3()
        se3 = ProductManifold((Euclidean(), 3), (SO3(), 9))
        for dev in self._devices():
            with self.subTest(device=dev):
                gen = torch.Generator(device=dev).manual_seed(99)
                r0 = so3.projx(
                    torch.randn((8, 9), generator=gen, device=dev, dtype=torch.float64)
                )
                r1 = so3.projx(
                    torch.randn((8, 9), generator=gen, device=dev, dtype=torch.float64)
                )
                t = torch.linspace(0.1, 0.9, 8, device=dev, dtype=torch.float64)

                for sched in (CondOTScheduler(), PolynomialConvexScheduler(n=2.0)):
                    path = GeodesicProbPath(scheduler=sched, manifold=so3)
                    s = path.sample(x_0=r0, x_1=r1, t=t)
                    eps = 1e-6
                    log_r = so3.logmap(r0, r1)
                    x_p = so3.expmap(r0, sched(t + eps).alpha_t.unsqueeze(-1) * log_r)
                    x_m = so3.expmap(r0, sched(t - eps).alpha_t.unsqueeze(-1) * log_r)
                    torch.testing.assert_close(
                        s.dx_t, (x_p - x_m) / (2.0 * eps), rtol=1e-6, atol=1e-6
                    )
                    g_curve = geodesic(so3, r0, r1)(
                        torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64)
                    )
                    torch.testing.assert_close(
                        g_curve[:, 0, :], r0, rtol=1e-11, atol=1e-11
                    )
                    torch.testing.assert_close(
                        g_curve[:, 1, :], r1, rtol=1e-11, atol=1e-11
                    )

                # Subclass fallback guard in geodesic_and_velocity!
                class _SO3Sub(SO3):
                    pass

                sub_so3 = _SO3Sub()
                a = torch.full((4, 1), 0.4, dtype=torch.float64, device=dev)
                da = torch.ones((4, 1), dtype=torch.float64, device=dev)
                xt_s, dxt_s = sub_so3.geodesic_and_velocity(r0[:4], r1[:4], a, da)
                xt_b, dxt_b = so3.geodesic_and_velocity(r0[:4], r1[:4], a, da)
                torch.testing.assert_close(xt_s, xt_b, rtol=1e-11, atol=1e-11)
                torch.testing.assert_close(dxt_s, dxt_b, rtol=1e-11, atol=1e-11)

                # SE(3) = R^3 x SO(3) via ProductManifold: exact distance & solver integration!
                t0 = torch.randn((8, 3), generator=gen, device=dev, dtype=torch.float64)
                t1 = torch.randn((8, 3), generator=gen, device=dev, dtype=torch.float64)
                se3_0 = torch.cat((t0, r0), dim=-1)
                se3_1 = torch.cat((t1, r1), dim=-1)
                torch.testing.assert_close(
                    se3.dist(se3_0, se3_1),
                    torch.sqrt(
                        (t1 - t0).square().sum(dim=-1) + so3.dist(r0, r1).square()
                    ),
                    rtol=1e-12,
                    atol=1e-12,
                )

                r0_m = SO3.to_matrix(r0)
                omega_body = torch.matmul(
                    r0_m.transpose(-2, -1), SO3.to_matrix(so3.logmap(r0, r1))
                )

                class _SE3GeodesicVel(ModelWrapper):
                    def __init__(self) -> None:
                        super().__init__(nn.Identity())

                    def forward(self, x: Tensor, t: Tensor, **kw: object) -> Tensor:
                        rot = SO3.to_matrix(x[..., 3:])
                        v_rot = SO3.from_matrix(torch.matmul(rot, omega_body))
                        return torch.cat((t1 - t0, v_rot), dim=-1)

                solver = RiemannianODESolver(
                    velocity_model=_SE3GeodesicVel(), manifold=se3
                )
                se3_traj = solver.sample(
                    x_init=se3_0,
                    step_size=0.02,
                    method="midpoint",
                    time_grid=torch.tensor(
                        [0.0, 0.5, 1.0], device=dev, dtype=torch.float64
                    ),
                    return_intermediates=True,
                )
                self.assertEqual(se3_traj.shape, (3, 8, 12))
                torch.testing.assert_close(se3_traj[-1], se3_1, rtol=1e-3, atol=1e-3)

    def test_poincare_ball_hyperbolic_oracles_near_boundary_and_solver(self) -> None:
        for dev in self._devices():
            for c in (0.5, 1.0, 2.5, 1e-4, 1e4):
                with self.subTest(device=dev, c=c):
                    ball = PoincareBall(c=c)
                    gen = torch.Generator(device=dev).manual_seed(77)
                    scale = 0.65 / math.sqrt(c)
                    x0 = ball.projx(
                        torch.randn(
                            (8, 4), generator=gen, device=dev, dtype=torch.float64
                        )
                        * (scale / 3.0)
                    )
                    x1 = ball.projx(
                        torch.randn(
                            (8, 4), generator=gen, device=dev, dtype=torch.float64
                        )
                        * (scale / 3.0)
                    )
                    x2 = ball.projx(
                        torch.randn(
                            (8, 4), generator=gen, device=dev, dtype=torch.float64
                        )
                        * (scale / 3.0)
                    )

                    # 1. projx clamps outside, huge (1e20), and int64/bool inputs strictly inside open ball!
                    huge = torch.tensor(
                        [[1e20, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev
                    )
                    p_huge = ball.projx(huge)
                    self.assertGreater(p_huge[0, 0].item(), 0.0)
                    self.assertLess(math.sqrt(c) * p_huge.norm(dim=-1).item(), 1.0)
                    p_int = ball.projx(
                        torch.tensor([2, 0], dtype=torch.int64, device=dev)
                    )
                    self.assertTrue(p_int.is_floating_point())
                    self.assertLess(math.sqrt(c) * p_int.norm().item(), 1.0)
                    p_bool = ball.projx(
                        torch.tensor([True, False], dtype=torch.bool, device=dev)
                    )
                    self.assertTrue(p_bool.is_floating_point())
                    self.assertLess(math.sqrt(c) * p_bool.norm().item(), 1.0)

                    # 2. Independent acosh hyperbolic distance oracle, symmetry, triangle inequality!
                    d_xy = ball.dist(x0, x1)
                    num = 2.0 * c * (x0 - x1).square().sum(dim=-1)
                    den = (1.0 - c * x0.square().sum(dim=-1)) * (
                        1.0 - c * x1.square().sum(dim=-1)
                    )
                    d_acosh = torch.acosh((1.0 + num / den).clamp_min(1.0)) / math.sqrt(
                        c
                    )
                    torch.testing.assert_close(d_xy, d_acosh, rtol=1e-11, atol=1e-11)
                    self.assertEqual(ball.dist(x0, x1, keepdim=True).shape, (8, 1))
                    torch.testing.assert_close(
                        d_xy, ball.dist(x1, x0), rtol=1e-12, atol=1e-12
                    )
                    self.assertTrue(
                        (ball.dist(x0, x2) <= d_xy + ball.dist(x1, x2) + 1e-11).all()
                    )
                    torch.testing.assert_close(
                        ball.dist(x0, x0), torch.zeros_like(d_xy), rtol=0.0, atol=1e-14
                    )

                    # 3. proju, expmap/logmap round-trip, constant speed geodesic!
                    u = ball.logmap(x0, x1)
                    torch.testing.assert_close(
                        ball.proju(x0, u), u, rtol=1e-12, atol=1e-12
                    )
                    torch.testing.assert_close(
                        ball.expmap(x0, u), x1, rtol=1e-10, atol=1e-10
                    )
                    torch.testing.assert_close(
                        ball.logmap(x0, ball.expmap(x0, u)), u, rtol=1e-10, atol=1e-10
                    )
                    lam_x0 = 2.0 / (1.0 - c * x0.square().sum(dim=-1))
                    torch.testing.assert_close(
                        lam_x0 * u.norm(dim=-1), d_xy, rtol=1e-11, atol=1e-11
                    )

                    t = torch.linspace(0.1, 0.9, 8, device=dev, dtype=torch.float64)
                    sched = PolynomialConvexScheduler(n=2.0)
                    sample = GeodesicProbPath(scheduler=sched, manifold=ball).sample(
                        x_0=x0, x_1=x1, t=t
                    )
                    self.assertTrue((c * sample.x_t.square().sum(dim=-1) < 1.0).all())
                    lam_xt = 2.0 / (1.0 - c * sample.x_t.square().sum(dim=-1))
                    torch.testing.assert_close(
                        lam_xt * sample.dx_t.norm(dim=-1),
                        sched(t).d_alpha_t.abs() * d_xy,
                        rtol=1e-10,
                        atol=1e-10,
                    )

            # 4. Near-boundary antipodal killer tests across FP64, FP32, FP16, BF16!
            # Oracle for x0 = [r, 0], x1 = [-r, 0] on B_1^2:
            # dist = 4 * atanh(r), x(0.5) = [0, 0], dx(0.5) = [-2 * atanh(r), 0], x(1) = [-r, 0]!
            ball1 = PoincareBall(c=1.0)
            for dt, r_val, tol_d, tol_x in (
                (torch.float64, 0.999999, 1e-10, 1e-10),
                (torch.float32, 0.9999, 1e-3, 1e-4),
                (torch.float32, 0.999, 1e-4, 1e-4),
                (torch.float16, 0.99, 3e-2, 2e-2),
                (torch.bfloat16, 0.95, 5e-2, 3e-2),
            ):
                with self.subTest(device=dev, dtype=dt, r=r_val):
                    xa = torch.tensor([[r_val, 0.0]], dtype=dt, device=dev)
                    xb = -xa
                    r_actual = float(xa[0, 0].item())
                    expected_d = 4.0 * math.atanh(r_actual)
                    d_ab = float(ball1.dist(xa, xb).item())
                    self.assertAlmostEqual(d_ab, expected_d, delta=tol_d * expected_d)
                    path1 = GeodesicProbPath(
                        scheduler=CondOTScheduler(), manifold=ball1
                    )
                    s_ant = path1.sample(
                        x_0=xa.expand(3, 2),
                        x_1=xb.expand(3, 2),
                        t=torch.tensor([0.0, 0.5, 1.0], dtype=dt, device=dev),
                    )
                    # Must NEVER leave the open ball!
                    self.assertTrue((s_ant.x_t.float().norm(dim=-1) < 1.0).all())
                    self.assertAlmostEqual(
                        float(s_ant.x_t[0, 0].item()), r_actual, delta=tol_x
                    )
                    self.assertAlmostEqual(
                        float(s_ant.x_t[1, 0].item()), 0.0, delta=tol_x
                    )
                    self.assertAlmostEqual(
                        float(s_ant.x_t[2, 0].item()), -r_actual, delta=tol_x
                    )
                    expected_v_mid = -2.0 * math.atanh(r_actual)
                    self.assertAlmostEqual(
                        float(s_ant.dx_t[1, 0].item()),
                        expected_v_mid,
                        delta=tol_d * abs(expected_v_mid),
                    )

            # Large |alpha_t| = 50.0 stays strictly inside open ball!
            xt_50, _ = ball1.geodesic_and_velocity(
                torch.tensor([[0.2, 0.1]], dtype=torch.float64, device=dev),
                torch.tensor([[-0.3, 0.2]], dtype=torch.float64, device=dev),
                torch.tensor([[50.0]], dtype=torch.float64, device=dev),
                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
            )
            self.assertLess(xt_50.norm(dim=-1).item(), 1.0)

            # Extreme c=1e4 near-boundary large tangent u=[1000,0,0] AND huge u=[1e20,0,0] in FP32!
            ball_hi = PoincareBall(c=1e4)
            y_hi = ball_hi.expmap(
                torch.tensor(
                    [[-0.9999 / 100.0, 0.0, 0.0]], dtype=torch.float32, device=dev
                ),
                torch.tensor([[1000.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
            )
            self.assertGreater(y_hi[0, 0].item(), 0.0099)
            self.assertLess(100.0 * y_hi.norm(dim=-1).item(), 1.0)
            y_huge_u = ball1.expmap(
                torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float32, device=dev),
                torch.tensor([[1e20, 0.0, 0.0]], dtype=torch.float32, device=dev),
            )
            self.assertGreater(y_huge_u[0, 0].item(), 0.999)
            self.assertLess(y_huge_u.norm(dim=-1).item(), 1.0)

            # 1st & 2nd-order gradients at u=0, x==x, subclass fallback, & RiemannianODESolver on PoincareBall x SO3!
            x_req = torch.tensor(
                [[0.2, -0.1, 0.3], [-0.25, 0.15, -0.1]],
                dtype=torch.float64,
                device=dev,
                requires_grad=True,
            )
            u_z = torch.zeros_like(x_req, requires_grad=True)
            gu = torch.autograd.grad(
                ball1.expmap(x_req, u_z).square().sum(), u_z, create_graph=True
            )[0]
            g2u = torch.autograd.grad(gu.square().sum(), u_z)[0]
            self.assertTrue(torch.isfinite(gu).all() and torch.isfinite(g2u).all())
            gx = torch.autograd.grad(
                ball1.logmap(x_req, x_req).square().sum(), x_req, create_graph=True
            )[0]
            self.assertTrue(torch.isfinite(gx).all())

            class _BallSub(PoincareBall):
                pass

            xt_sub, dxt_sub = _BallSub(1.0).geodesic_and_velocity(
                x_req.detach()[:1],
                x_req.detach()[1:],
                torch.tensor([[0.5]], dtype=torch.float64, device=dev),
                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
            )
            xt_ref, dxt_ref = ball1.geodesic_and_velocity(
                x_req.detach()[:1],
                x_req.detach()[1:],
                torch.tensor([[0.5]], dtype=torch.float64, device=dev),
                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
            )
            torch.testing.assert_close(xt_sub, xt_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(dxt_sub, dxt_ref, rtol=1e-11, atol=1e-11)

            # ProductManifold((PoincareBall(1.0), 3), (SO3(), 9)) + RiemannianODESolver!
            prod = ProductManifold((PoincareBall(1.0), 3), (SO3(), 9))
            gen = torch.Generator(device=dev).manual_seed(5)
            p0 = ball1.projx(
                torch.randn((4, 3), generator=gen, device=dev, dtype=torch.float64)
                * 0.2
            )
            r0 = SO3().projx(
                torch.randn((4, 9), generator=gen, device=dev, dtype=torch.float64)
            )
            z0 = torch.cat((p0, r0), dim=-1)

            class _ZeroVel(ModelWrapper):
                def __init__(self) -> None:
                    super().__init__(nn.Identity())

                def forward(self, x: Tensor, t: Tensor, **kw: object) -> Tensor:
                    return torch.zeros_like(x)

            z_solver = RiemannianODESolver(velocity_model=_ZeroVel(), manifold=prod)
            z_end = z_solver.sample(
                x_init=z0,
                step_size=None,
                time_grid=torch.tensor(
                    [0.0, 0.5, 1.0], dtype=torch.float64, device=dev
                ),
            )
            torch.testing.assert_close(z_end, z0, rtol=1e-12, atol=1e-12)

    def test_compile_fullgraph_nonfinite_backward_isolation_empty_and_validation(
        self,
    ) -> None:
        so3 = SO3()
        ball = PoincareBall(c=1.0)
        try:
            for dev in self._devices():
                with self.subTest(device=dev):
                    gen = torch.Generator(device=dev).manual_seed(17)
                    r0 = so3.projx(torch.randn((4, 9), generator=gen, device=dev))
                    r1 = so3.projx(torch.randn((4, 9), generator=gen, device=dev))
                    p0 = ball.projx(
                        torch.randn((4, 4), generator=gen, device=dev) * 0.2
                    )
                    p1 = ball.projx(
                        torch.randn((4, 4), generator=gen, device=dev) * 0.2
                    )
                    a = torch.full((4, 1), 0.4, device=dev)
                    da = torch.ones((4, 1), device=dev)

                    # Fullgraph torch.compile on aot_eager (CPU+CUDA) and inductor (CUDA)!
                    backends = (
                        ("aot_eager", "inductor") if dev == "cuda" else ("aot_eager",)
                    )
                    for backend in backends:
                        c_so3 = torch.compile(
                            lambda x, y, aa, daa: (
                                so3.projx(x),
                                so3.expmap(x, so3.logmap(x, y)),
                                so3.dist(x, y),
                                so3.geodesic_and_velocity(x, y, aa, daa)[0],
                            ),
                            backend=backend,
                            fullgraph=True,
                        )
                        out_so3 = c_so3(r0, r1, a, da)
                        torch.testing.assert_close(out_so3[1], r1, rtol=1e-4, atol=1e-4)

                        c_ball = torch.compile(
                            lambda x, y, aa, daa: (
                                ball.projx(x),
                                ball.expmap(x, ball.logmap(x, y)),
                                ball.dist(x, y),
                                ball.geodesic_and_velocity(x, y, aa, daa)[0],
                            ),
                            backend=backend,
                            fullgraph=True,
                        )
                        out_ball = c_ball(p0, p1, a, da)
                        torch.testing.assert_close(
                            out_ball[1], p1, rtol=1e-4, atol=1e-4
                        )

                    # Empty batch B = 0 on all methods!
                    r_emp = torch.empty((0, 9), device=dev)
                    self.assertEqual(so3.projx(r_emp).shape, (0, 9))
                    self.assertEqual(so3.dist(r_emp, r_emp).shape, (0,))
                    p_emp = torch.empty((0, 4), device=dev)
                    self.assertEqual(ball.projx(p_emp).shape, (0, 4))
                    self.assertEqual(ball.dist(p_emp, p_emp).shape, (0,))

                    # Non-finite row backward isolation with shared/broadcast inputs!
                    # Loss strictly on finite row 1 must yield FINITE gradients on shared input!
                    for bad_val in (float("nan"), float("inf")):
                        r_shared = r1[:1].clone().double().requires_grad_(True)
                        r_pair = r0[:2].clone().double()
                        r_pair[0, 0] = bad_val
                        # projx (no CPU LinAlgError, row0 NaN, row1 finite!)
                        rp = so3.projx(r_pair)
                        self.assertTrue(
                            torch.isnan(rp[0]).all() and torch.isfinite(rp[1]).all()
                        )
                        # proju, expmap, logmap, dist, geodesic_and_velocity backward isolation
                        for out_t in (
                            so3.proju(r_pair, r_shared),
                            so3.expmap(r_pair, r_shared),
                            so3.logmap(r_pair, r_shared),
                            so3.dist(r_pair, r_shared),
                            so3.geodesic_and_velocity(
                                r_pair,
                                r_shared,
                                torch.tensor([[0.5]], dtype=torch.float64, device=dev),
                                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
                            )[0],
                        ):
                            (gs,) = torch.autograd.grad(
                                out_t[1].square().sum(), (r_shared,)
                            )
                            self.assertTrue(torch.isfinite(gs).all())

                        # Shared alpha_t with row 0 NaN in r0!
                        a_sh = torch.tensor(
                            [[0.5]], dtype=torch.float64, device=dev, requires_grad=True
                        )
                        da_sh = torch.tensor(
                            [[1.0]], dtype=torch.float64, device=dev, requires_grad=True
                        )
                        xt_r, dxt_r = so3.geodesic_and_velocity(
                            r_pair, r1[:2].double(), a_sh, da_sh
                        )
                        ga, gda = torch.autograd.grad(
                            (xt_r[1].square() + dxt_r[1].square()).sum(), (a_sh, da_sh)
                        )
                        self.assertTrue(
                            torch.isfinite(ga).all() and torch.isfinite(gda).all()
                        )

                        # PoincareBall non-finite row backward isolation!
                        p_shared = p1[:1].clone().double().requires_grad_(True)
                        p_pair = p0[:2].clone().double()
                        p_pair[0, 0] = bad_val
                        p_offset = torch.zeros((2, 4), dtype=torch.float64, device=dev)
                        p_offset[0, 0] = bad_val
                        pp = ball.projx(p_shared + p_offset)
                        self.assertTrue(
                            torch.isnan(pp[0]).all() and torch.isfinite(pp[1]).all()
                        )
                        (gp_proj,) = torch.autograd.grad(
                            pp[1].square().sum(), (p_shared,)
                        )
                        self.assertTrue(torch.isfinite(gp_proj).all())

                        for out_p in (
                            ball.expmap(p_pair, p_shared),
                            ball.logmap(p_pair, p_shared),
                            ball.dist(p_pair, p_shared),
                            ball.geodesic_and_velocity(
                                p_pair,
                                p_shared,
                                torch.tensor([[0.5]], dtype=torch.float64, device=dev),
                                torch.tensor([[1.0]], dtype=torch.float64, device=dev),
                            )[0],
                        ):
                            (gp,) = torch.autograd.grad(
                                out_p[1].square().sum(), (p_shared,)
                            )
                            self.assertTrue(torch.isfinite(gp).all())

                        a_bad = torch.tensor(
                            [[bad_val], [0.5]], dtype=torch.float64, device=dev
                        )
                        xt_p, dxt_p = ball.geodesic_and_velocity(
                            p_shared,
                            p1[:2].double(),
                            a_bad,
                            torch.ones((2, 1), dtype=torch.float64, device=dev),
                        )
                        (gp_a,) = torch.autograd.grad(
                            (xt_p[1].square() + dxt_p[1].square()).sum(), (p_shared,)
                        )
                        self.assertTrue(torch.isfinite(gp_a).all())
        finally:
            torch._dynamo.reset()

        # Validation checks.
        with self.assertRaises(TypeError):
            PoincareBall(c=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PoincareBall(c="1.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PoincareBall(c=0.0)
        with self.assertRaises(ValueError):
            PoincareBall(c=-1.0)
        with self.assertRaises(ValueError):
            PoincareBall(c=float("inf"))
        with self.assertRaises(ValueError):
            PoincareBall(c=10**400)
        with self.assertRaises(TypeError):
            ball.projx(torch.zeros(3, dtype=torch.complex64))
        for fn in (
            lambda: ball.projx(torch.tensor(0.5)),
            lambda: ball.proju(torch.tensor(0.5), torch.tensor(0.1)),
            lambda: ball.expmap(torch.tensor(0.5), torch.tensor(0.1)),
            lambda: ball.logmap(torch.tensor(0.5), torch.tensor(0.1)),
            lambda: ball.dist(torch.tensor(0.5), torch.tensor(0.1)),
            lambda: ball.geodesic_and_velocity(
                torch.tensor(0.5),
                torch.tensor(0.1),
                torch.tensor(0.5),
                torch.tensor(1.0),
            ),
        ):
            with self.assertRaises(ValueError):
                fn()
        with self.assertRaises(TypeError):
            so3.projx(torch.zeros(9, dtype=torch.complex64))
        with self.assertRaises(ValueError):
            so3.projx(torch.zeros(3, 3))
        with self.assertRaises(ValueError):
            SO3.from_matrix(torch.zeros(9))
        with self.assertRaises(ValueError):
            SO3.to_matrix(torch.zeros(3, 3))

    def test_autocast_hessians_tiny_angle_and_singular_rate_position(self) -> None:
        so3 = SO3()
        ball = PoincareBall(c=1.0)
        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. Outer bfloat16 autocast preserves full FP32 accuracy across ALL SO3 ops
                # (projx, logmap, dist, ProductManifold.dist, and GeodesicProbPath on Rz(0.3) -> Rz(0.3001))!
                x_ac = torch.eye(3, device=dev, dtype=torch.float32).flatten()
                rz_axis = torch.tensor(
                    [[0.0, 0.0, 1.0]], dtype=torch.float64, device=dev
                )
                rz_a = SO3.from_matrix(
                    _axis_angle_to_rot(
                        rz_axis, torch.tensor([0.3], dtype=torch.float64, device=dev)
                    )
                ).float()
                rz_b = SO3.from_matrix(
                    _axis_angle_to_rot(
                        rz_axis, torch.tensor([0.3001], dtype=torch.float64, device=dev)
                    )
                ).float()
                prod_so3 = ProductManifold((so3, 9))
                ref_log = so3.logmap(rz_a, rz_b)
                ref_dist = so3.dist(rz_a, rz_b)
                ref_xt, ref_dxt = so3.geodesic_and_velocity(
                    rz_a,
                    rz_b,
                    torch.ones((1, 1), dtype=torch.float32, device=dev),
                    torch.ones((1, 1), dtype=torch.float32, device=dev),
                )
                with torch.autocast(device_type=dev, dtype=torch.bfloat16):
                    y_ac = so3.projx(x_ac)
                    ac_log = so3.logmap(rz_a, rz_b)
                    ac_dist = so3.dist(rz_a, rz_b)
                    ac_pdist = prod_so3.dist(rz_a, rz_b)
                    ac_xt, ac_dxt = so3.geodesic_and_velocity(
                        rz_a,
                        rz_b,
                        torch.ones((1, 1), dtype=torch.float32, device=dev),
                        torch.ones((1, 1), dtype=torch.float32, device=dev),
                    )
                torch.testing.assert_close(y_ac, x_ac, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(ac_log, ref_log, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(ac_dist, ref_dist, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(ac_pdist, ref_dist, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(ac_xt, ref_xt, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(ac_dxt, ref_dxt, rtol=1e-5, atol=1e-6)

                # 2. Exact 2nd-order Hessian of SO3.projx at w=0.5 via 2-step Sylvester-Newton!
                I3 = torch.eye(3, dtype=torch.float64, device=dev)
                K = torch.tensor(
                    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                )
                w05 = torch.tensor(0.5, dtype=torch.float64, device=dev)
                h_so3 = torch.autograd.functional.hessian(
                    lambda ww: so3.projx((I3 + ww * K).flatten())[3], w05
                )
                expected_h = -3.0 * 0.5 / ((1.0 + 0.25) ** 2.5)
                self.assertAlmostEqual(float(h_so3.item()), expected_h, delta=1e-11)

                # 3. Tiny FP32 angle 1e-25 standalone SO3.dist matches ProductManifold((SO3(), 9))!
                w_tiny = torch.tensor(
                    1e-25, dtype=torch.float32, device=dev, requires_grad=True
                )
                r_tiny = (
                    torch.eye(3, dtype=torch.float32, device=dev) + w_tiny * K.float()
                ).flatten()
                r_id = torch.eye(3, dtype=torch.float32, device=dev).flatten()
                d_s = so3.dist(r_id, r_tiny)
                (gd_s,) = torch.autograd.grad(d_s, (w_tiny,))
                d_p = ProductManifold((SO3(), 9)).dist(r_id, r_tiny)
                self.assertAlmostEqual(float(d_s.item()), 1e-25, delta=1e-30)
                self.assertAlmostEqual(float(gd_s.item()), 1.0, delta=1e-5)
                self.assertAlmostEqual(
                    float(d_s.item()), float(d_p.item()), delta=1e-30
                )

                # 4. Separate pos/vel validity masks on Poly(0.5) at t=0 (d_alpha_t=+inf): finite x_t!
                r90 = SO3.from_matrix(
                    torch.tensor(
                        [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
                        dtype=torch.float64,
                        device=dev,
                    )
                )
                s_so3 = GeodesicProbPath(PolynomialConvexScheduler(n=0.5), so3).sample(
                    r_id.double().unsqueeze(0),
                    r90,
                    torch.tensor([0.0], dtype=torch.float64, device=dev),
                )
                torch.testing.assert_close(
                    s_so3.x_t, r_id.double().unsqueeze(0), rtol=1e-12, atol=1e-12
                )
                s_ball = GeodesicProbPath(
                    PolynomialConvexScheduler(n=0.5), ball
                ).sample(
                    torch.tensor([[0.0]], dtype=torch.float64, device=dev),
                    torch.tensor([[0.5]], dtype=torch.float64, device=dev),
                    torch.tensor([0.0], dtype=torch.float64, device=dev),
                )
                torch.testing.assert_close(
                    s_ball.x_t,
                    torch.tensor([[0.0]], dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # 5. PoincareBall endpoint time derivative d(x_t)/dt == dx_t at t=[0, 0.5, 1] + alpha=5000!
                t_ep = torch.tensor(
                    [0.0, 0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True
                )
                samp_ep = GeodesicProbPath(CondOTScheduler(), ball).sample(
                    torch.zeros((3, 1), dtype=torch.float64, device=dev),
                    torch.full((3, 1), 0.5, dtype=torch.float64, device=dev),
                    t_ep,
                )
                (dxt_ad,) = torch.autograd.grad(samp_ep.x_t.sum(), (t_ep,))
                torch.testing.assert_close(
                    dxt_ad, samp_ep.dx_t.squeeze(-1), rtol=1e-11, atol=1e-11
                )
                xt_big, dxt_big = ball.geodesic_and_velocity(
                    torch.tensor([[0.0]], dtype=torch.float64, device=dev),
                    torch.tensor([[0.001]], dtype=torch.float64, device=dev),
                    torch.tensor([[5000.0]], dtype=torch.float64, device=dev),
                    torch.tensor([[1.0]], dtype=torch.float64, device=dev),
                )
                self.assertAlmostEqual(
                    float(xt_big.item()),
                    math.tanh(5000.0 * math.atanh(0.001)),
                    delta=1e-10,
                )
                self.assertGreater(float(dxt_big.item()), 0.0)

                # 6. Exact 2nd-order PoincareBall.logmap & geodesic_and_velocity Hessians + 3-D gradgradcheck!
                x_half = torch.tensor([0.5], dtype=torch.float64, device=dev)
                h1 = torch.autograd.functional.hessian(
                    lambda y: ball.logmap(x_half, y).sum(), x_half
                )
                self.assertAlmostEqual(float(h1.item()), 4.0 / 3.0, delta=1e-11)
                x_zero = torch.tensor([0.0], dtype=torch.float64, device=dev)
                y_04 = torch.tensor([0.4], dtype=torch.float64, device=dev)
                h2 = torch.autograd.functional.hessian(
                    lambda x: ball.logmap(x, y_04).sum(), x_zero
                )
                self.assertAlmostEqual(
                    float(h2.item()), -2.0 * math.atanh(0.4), delta=1e-11
                )
                # Coincident geodesic_and_velocity Hessians at x_0 == x_1 == 0.5:
                # alpha=0.3 -> d^2(x_t)/dx1^2 = 0.28, d^2(dx_t)/dx1^2 = 4/3 - 0.8 = 8/15;
                # alpha=0.5 -> d^2(x_t)/dx1^2 = 1/3!
                a03 = torch.tensor([0.3], dtype=torch.float64, device=dev)
                a05 = torch.tensor([0.5], dtype=torch.float64, device=dev)
                da1 = torch.tensor([1.0], dtype=torch.float64, device=dev)
                h_xt = torch.autograd.functional.hessian(
                    lambda x1: ball.geodesic_and_velocity(x_half, x1, a03, da1)[
                        0
                    ].sum(),
                    x_half.clone(),
                )
                h_dxt = torch.autograd.functional.hessian(
                    lambda x1: ball.geodesic_and_velocity(x_half, x1, a03, da1)[
                        1
                    ].sum(),
                    x_half.clone(),
                )
                h_xt_mid = torch.autograd.functional.hessian(
                    lambda x1: ball.geodesic_and_velocity(x_half, x1, a05, da1)[
                        0
                    ].sum(),
                    x_half.clone(),
                )
                self.assertAlmostEqual(float(h_xt.item()), 0.28, delta=1e-11)
                self.assertAlmostEqual(
                    float(h_dxt.item()), 4.0 / 3.0 - 0.8, delta=1e-11
                )
                self.assertAlmostEqual(float(h_xt_mid.item()), 1.0 / 3.0, delta=1e-11)
                # Full 3-D gradgradcheck at coincident x_0 == x_1 (clone x_0 so gradgradcheck does not alias it)!
                p3_fixed = torch.tensor(
                    [0.2, -0.3, 0.15], dtype=torch.float64, device=dev
                )
                p3 = p3_fixed.clone().requires_grad_(True)
                all_cuda = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                with torch.random.fork_rng(devices=all_cuda):
                    torch.manual_seed(17)
                    self.assertTrue(
                        torch.autograd.gradgradcheck(
                            lambda y: ball.geodesic_and_velocity(p3_fixed, y, a03, da1),
                            (p3,),
                            eps=1e-6,
                            atol=1e-5,
                            rtol=1e-4,
                        )
                    )

                # 7. Curvature setter updates _sqrt_c atomically (projx radius & expmap(logmap) == y)!
                ball_mut = PoincareBall(c=1.0)
                ball_mut.c = 2.0
                xm = torch.tensor([0.2, -0.15], dtype=torch.float64, device=dev)
                ym = torch.tensor([-0.2, 0.1], dtype=torch.float64, device=dev)
                torch.testing.assert_close(
                    ball_mut.expmap(xm, ball_mut.logmap(xm, ym)),
                    ym,
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertLess(
                    float(
                        ball_mut.projx(
                            torch.tensor([10.0, 0.0], dtype=torch.float64, device=dev)
                        )
                        .norm()
                        .item()
                    ),
                    1.0 / math.sqrt(2.0),
                )

                # 8. ProductManifold.dist honors subclass dist overrides on SO3 and PoincareBall!
                class _FrobeniusSO3(SO3):
                    def dist(
                        self, x: Tensor, y: Tensor, *, keepdim: bool = False
                    ) -> Tensor:
                        return (x - y).norm(dim=-1, keepdim=keepdim)

                class _DoubleBall(PoincareBall):
                    def dist(
                        self, x: Tensor, y: Tensor, *, keepdim: bool = False
                    ) -> Tensor:
                        return 2.0 * super().dist(x, y, keepdim=keepdim)

                class _ScaledManifoldBall(PoincareBall):
                    def dist(
                        self, x: Tensor, y: Tensor, *, keepdim: bool = False
                    ) -> Tensor:
                        return 2.0 * Manifold.dist(self, x, y, keepdim=keepdim)

                class _ScaledCompSO3(SO3):
                    def dist(
                        self, x: Tensor, y: Tensor, *, keepdim: bool = False
                    ) -> Tensor:
                        return 2.0 * self._dist_components(x, y).norm(
                            dim=-1, keepdim=keepdim
                        )

                f_so3 = _FrobeniusSO3()
                torch.testing.assert_close(
                    ProductManifold((f_so3, 9)).dist(rz_a, rz_b),
                    f_so3.dist(rz_a, rz_b),
                    rtol=1e-6,
                    atol=1e-6,
                )
                d_ball = _DoubleBall(c=1.0)
                torch.testing.assert_close(
                    ProductManifold((d_ball, 2)).dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    d_ball.dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    rtol=1e-12,
                    atol=1e-12,
                )
                # Subclasses delegating to Manifold.dist or _dist_components must NOT recurse!
                sc_ball = _ScaledManifoldBall(c=1.0)
                expected_sb = 2.0 * ball.dist(xm.unsqueeze(0), ym.unsqueeze(0))
                torch.testing.assert_close(
                    sc_ball.dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    expected_sb,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    ProductManifold((sc_ball, 2)).dist(
                        xm.unsqueeze(0), ym.unsqueeze(0)
                    ),
                    expected_sb,
                    rtol=1e-12,
                    atol=1e-12,
                )
                sc_so3 = _ScaledCompSO3()
                expected_ss = 2.0 * so3.dist(rz_a, rz_b)
                torch.testing.assert_close(
                    sc_so3.dist(rz_a, rz_b), expected_ss, rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    ProductManifold((sc_so3, 9)).dist(rz_a, rz_b),
                    expected_ss,
                    rtol=1e-5,
                    atol=1e-6,
                )
                # Compiled ProductManifold.dist honors subclass dist overrides across PyTorch 2.1-2.16!
                pm_sub_b = ProductManifold(
                    (Euclidean(), 1), (_ScaledManifoldBall(c=1.0), 2)
                )
                pm_sub_s = ProductManifold((Euclidean(), 1), (_ScaledCompSO3(), 9))
                xb_p = torch.cat(
                    (
                        torch.zeros((1, 1), dtype=torch.float64, device=dev),
                        xm.unsqueeze(0),
                    ),
                    dim=-1,
                )
                yb_p = torch.cat(
                    (
                        torch.ones((1, 1), dtype=torch.float64, device=dev),
                        ym.unsqueeze(0),
                    ),
                    dim=-1,
                )
                xs_p = torch.cat(
                    (
                        torch.zeros((1, 1), dtype=torch.float64, device=dev),
                        rz_a.double(),
                    ),
                    dim=-1,
                )
                ys_p = torch.cat(
                    (
                        torch.ones((1, 1), dtype=torch.float64, device=dev),
                        rz_b.double(),
                    ),
                    dim=-1,
                )
                try:
                    torch.testing.assert_close(
                        torch.compile(
                            pm_sub_b.dist, backend="aot_eager", fullgraph=True
                        )(xb_p, yb_p),
                        pm_sub_b.dist(xb_p, yb_p),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        torch.compile(
                            pm_sub_s.dist, backend="aot_eager", fullgraph=True
                        )(xs_p, ys_p),
                        pm_sub_s.dist(xs_p, ys_p),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    # On PyTorch >= 2.5, dynamic post-warmup CLASS attribute mutation F.dist = ...
                    # is also guarded (not frozen by _dynamo_marked_constant)!
                    from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

                    if _TORCH_MAJOR_MINOR >= (2, 5):

                        class _DynBall(PoincareBall):
                            pass

                        m_db = _DynBall(c=1.0)
                        pm_db = ProductManifold((Euclidean(), 1), (m_db, 2))
                        f_db = torch.compile(
                            pm_db.dist, backend="aot_eager", fullgraph=True
                        )
                        d_before = f_db(xb_p, yb_p)
                        saved_db = PoincareBall.dist
                        _DynBall.dist = (  # type: ignore[method-assign]
                            lambda self, x, y, *, keepdim=False: 2.0
                            * saved_db(self, x, y, keepdim=keepdim)
                        )
                        try:
                            torch.testing.assert_close(
                                f_db(xb_p, yb_p),
                                pm_db.dist(xb_p, yb_p),
                                rtol=1e-12,
                                atol=1e-12,
                            )
                            self.assertGreater(
                                float((f_db(xb_p, yb_p) - d_before).abs().item()), 0.1
                            )
                        finally:
                            del _DynBall.dist
                        torch.testing.assert_close(
                            f_db(xb_p, yb_p), d_before, rtol=1e-12, atol=1e-12
                        )
                finally:
                    torch._dynamo.reset()
                # Instance overrides delegating to Manifold.dist or to subclass dist must NOT recurse!
                mb_inst = PoincareBall(c=1.0)
                mb_inst.dist = (  # type: ignore[method-assign]
                    lambda x, y, *, keepdim=False: 3.0
                    * Manifold.dist(mb_inst, x, y, keepdim=keepdim)
                )
                exp_3b = 3.0 * ball.dist(xm.unsqueeze(0), ym.unsqueeze(0))
                torch.testing.assert_close(
                    mb_inst.dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    exp_3b,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    ProductManifold((mb_inst, 2)).dist(
                        xm.unsqueeze(0), ym.unsqueeze(0)
                    ),
                    exp_3b,
                    rtol=1e-12,
                    atol=1e-12,
                )
                ms_inst = SO3()
                ms_inst.dist = (  # type: ignore[method-assign]
                    lambda x, y, *, keepdim=False: 3.0
                    * Manifold.dist(ms_inst, x, y, keepdim=keepdim)
                )
                exp_3s = 3.0 * so3.dist(rz_a, rz_b)
                torch.testing.assert_close(
                    ms_inst.dist(rz_a, rz_b), exp_3s, rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    ProductManifold((ms_inst, 9)).dist(rz_a, rz_b),
                    exp_3s,
                    rtol=1e-5,
                    atol=1e-6,
                )
                # Instance override layered on top of subclass override + deletion!
                base_sc_b = sc_ball.dist
                sc_ball.dist = (  # type: ignore[method-assign]
                    lambda x, y, *, keepdim=False: 3.0
                    * base_sc_b(x, y, keepdim=keepdim)
                )
                torch.testing.assert_close(
                    sc_ball.dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    3.0 * expected_sb,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(
                    ProductManifold((sc_ball, 2)).dist(
                        xm.unsqueeze(0), ym.unsqueeze(0)
                    ),
                    3.0 * expected_sb,
                    rtol=1e-12,
                    atol=1e-12,
                )
                del sc_ball.dist
                torch.testing.assert_close(
                    ProductManifold((sc_ball, 2)).dist(
                        xm.unsqueeze(0), ym.unsqueeze(0)
                    ),
                    expected_sb,
                    rtol=1e-12,
                    atol=1e-12,
                )
                # Instance-level dist overrides are also honored by ProductManifold!
                inst_ball = PoincareBall(c=1.0)
                base_b_dist = inst_ball.dist
                inst_ball.dist = (  # type: ignore[method-assign]
                    lambda x, y, *, keepdim=False: 2.0
                    * base_b_dist(x, y, keepdim=keepdim)
                )
                torch.testing.assert_close(
                    ProductManifold((inst_ball, 2)).dist(
                        xm.unsqueeze(0), ym.unsqueeze(0)
                    ),
                    inst_ball.dist(xm.unsqueeze(0), ym.unsqueeze(0)),
                    rtol=1e-12,
                    atol=1e-12,
                )
                inst_so3 = SO3()
                base_s_dist = inst_so3.dist
                inst_so3.dist = (  # type: ignore[method-assign]
                    lambda x, y, *, keepdim=False: 2.0
                    * base_s_dist(x, y, keepdim=keepdim)
                )
                torch.testing.assert_close(
                    ProductManifold((inst_so3, 9)).dist(rz_a, rz_b),
                    inst_so3.dist(rz_a, rz_b),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # Warmed torch.compile(ProductManifold.dist) also guards & tracks instance override & removal!
                r_c, b_c = SO3(), PoincareBall(c=1.0)
                pm_c = ProductManifold((r_c, 9), (b_c, 2))
                x_pm = torch.cat(
                    (
                        SO3.from_matrix(
                            _axis_angle_to_rot(
                                rz_axis,
                                torch.tensor([0.2], dtype=torch.float64, device=dev),
                            )
                        ),
                        torch.tensor([[0.0, 0.0]], dtype=torch.float64, device=dev),
                    ),
                    dim=-1,
                )
                y_pm = torch.cat(
                    (
                        SO3.from_matrix(
                            _axis_angle_to_rot(
                                rz_axis,
                                torch.tensor([0.5], dtype=torch.float64, device=dev),
                            )
                        ),
                        torch.tensor([[0.25, 0.0]], dtype=torch.float64, device=dev),
                    ),
                    dim=-1,
                )
                try:
                    pm_compiled = torch.compile(
                        pm_c.dist, backend="aot_eager", fullgraph=True
                    )
                    d_base = pm_compiled(x_pm, y_pm)
                    torch.testing.assert_close(
                        d_base, pm_c.dist(x_pm, y_pm), rtol=1e-12, atol=1e-12
                    )
                    r_base, b_base = r_c.dist, b_c.dist
                    r_c.dist = (  # type: ignore[method-assign]
                        lambda x, y, *, keepdim=False: 2.0
                        * r_base(x, y, keepdim=keepdim)
                    )
                    b_c.dist = (  # type: ignore[method-assign]
                        lambda x, y, *, keepdim=False: 3.0
                        * b_base(x, y, keepdim=keepdim)
                    )
                    # Eager and fresh-compiled calls reflect instance overrides on all PyTorch >= 2.1.
                    eager_over = pm_c.dist(x_pm, y_pm)
                    self.assertAlmostEqual(
                        float(eager_over.item()),
                        math.hypot(0.6, 6.0 * math.atanh(0.25)),
                        delta=1e-12,
                    )
                    from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

                    if _TORCH_MAJOR_MINOR >= (2, 4):
                        # PyTorch >= 2.4 enables nn.Module attribute guards by default; verify
                        # the SAME warmed compiled callable tracks override -> re-override -> del!
                        d_over = pm_compiled(x_pm, y_pm)
                        torch.testing.assert_close(
                            d_over, eager_over, rtol=1e-12, atol=1e-12
                        )
                        r_c.dist = (  # type: ignore[method-assign]
                            lambda x, y, *, keepdim=False: 3.0
                            * r_base(x, y, keepdim=keepdim)
                        )
                        b_c.dist = (  # type: ignore[method-assign]
                            lambda x, y, *, keepdim=False: 2.0
                            * b_base(x, y, keepdim=keepdim)
                        )
                        d_over2 = pm_compiled(x_pm, y_pm)
                        torch.testing.assert_close(
                            d_over2, pm_c.dist(x_pm, y_pm), rtol=1e-12, atol=1e-12
                        )
                        del r_c.dist
                        del b_c.dist
                        d_restored = pm_compiled(x_pm, y_pm)
                        torch.testing.assert_close(
                            d_restored, d_base, rtol=1e-12, atol=1e-12
                        )
                    else:
                        # PyTorch 2.1-2.3 sets guard_nn_modules=False by default; reset before recompiling.
                        torch._dynamo.reset()
                        pm_recompiled = torch.compile(
                            pm_c.dist, backend="aot_eager", fullgraph=True
                        )
                        torch.testing.assert_close(
                            pm_recompiled(x_pm, y_pm),
                            eager_over,
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        del r_c.dist
                        del b_c.dist
                        torch.testing.assert_close(
                            pm_c.dist(x_pm, y_pm), d_base, rtol=1e-12, atol=1e-12
                        )
                finally:
                    torch._dynamo.reset()

                # 9. Small-step PoincareBall expmap Möbius oracle (kills Möbius sign/denom/conformal mutants)
                #    + small-angle SO3 Rodrigues & near-pi axis accuracy + small-theta geodesic branch!
                x_mob = torch.tensor([[0.4, -0.3]], dtype=torch.float64, device=dev)
                u_mob = torch.tensor([[1e-5, 2e-5]], dtype=torch.float64, device=dev)
                # Exact Möbius addition oracle: x ⊕_1 (tanh(||u|| / (1 - ||x||^2)) * u / ||u||)
                x2 = (x_mob * x_mob).sum(dim=-1, keepdim=True)
                u_norm = u_mob.norm(dim=-1, keepdim=True)
                y_mob = torch.tanh(u_norm / (1.0 - x2)) * (u_mob / u_norm)
                xy = (x_mob * y_mob).sum(dim=-1, keepdim=True)
                y2 = (y_mob * y_mob).sum(dim=-1, keepdim=True)
                oracle_exp = ((1.0 + 2.0 * xy + y2) * x_mob + (1.0 - x2) * y_mob) / (
                    1.0 + 2.0 * xy + x2 * y2
                )
                torch.testing.assert_close(
                    ball.expmap(x_mob, u_mob), oracle_exp, rtol=1e-12, atol=1e-14
                )
                # Near-pi SO3.logmap recovers exact rotation vector at theta = pi - 1e-4!
                ax_npi = torch.tensor(
                    [[1.0, -2.0, 2.0]], dtype=torch.float64, device=dev
                )
                ax_npi = ax_npi / ax_npi.norm(dim=-1, keepdim=True)
                th_npi = torch.tensor([math.pi - 1e-4], dtype=torch.float64, device=dev)
                r_npi = SO3.from_matrix(_axis_angle_to_rot(ax_npi, th_npi))
                log_npi = SO3.to_matrix(so3.logmap(r_id.double().unsqueeze(0), r_npi))
                w_npi = torch.stack(
                    (log_npi[..., 2, 1], log_npi[..., 0, 2], log_npi[..., 1, 0]), dim=-1
                )
                torch.testing.assert_close(
                    w_npi, ax_npi * th_npi.unsqueeze(-1), rtol=1e-10, atol=1e-10
                )
                # Small-theta PoincareBall geodesic (||x1 - x0|| = 1e-4) matches Ganea expmap(x0, a * logmap)!
                x_sm1 = x_mob + torch.tensor(
                    [[3e-4, -4e-4]], dtype=torch.float64, device=dev
                )
                xt_sm, dxt_sm = ball.geodesic_and_velocity(
                    x_mob, x_sm1, a03.unsqueeze(0), da1.unsqueeze(0)
                )
                oracle_sm = ball.expmap(x_mob, 0.3 * ball.logmap(x_mob, x_sm1))
                torch.testing.assert_close(xt_sm, oracle_sm, rtol=1e-12, atol=1e-14)
                torch.testing.assert_close(
                    dxt_sm,
                    (
                        ball.expmap(x_mob, 0.300001 * ball.logmap(x_mob, x_sm1))
                        - ball.expmap(x_mob, 0.299999 * ball.logmap(x_mob, x_sm1))
                    )
                    / 2e-6,
                    rtol=1e-7,
                    atol=1e-10,
                )

        # 10. Meta-device SO3 ops succeed without autocast RuntimeError!
        x_meta = torch.empty((4, 9), device="meta", dtype=torch.float32)
        self.assertEqual(so3.projx(x_meta).shape, (4, 9))
        self.assertEqual(so3.proju(x_meta, x_meta).shape, (4, 9))
        self.assertEqual(so3.expmap(x_meta, x_meta).shape, (4, 9))
        self.assertEqual(so3.logmap(x_meta, x_meta).shape, (4, 9))
        self.assertEqual(so3.dist(x_meta, x_meta).shape, (4,))
        xt_m, dxt_m = so3.geodesic_and_velocity(
            x_meta,
            x_meta,
            torch.empty((4, 1), device="meta"),
            torch.empty((4, 1), device="meta"),
        )
        self.assertEqual(xt_m.shape, (4, 9))
        self.assertEqual(dxt_m.shape, (4, 9))

    def test_zero_sync_projx_compile_subclasses_numerics_and_mutants(self) -> None:
        so3 = SO3()
        self.assertEqual(repr(PoincareBall(2.0)), "PoincareBall(c=2.0)")
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )

        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. Zero CUDA syncs on SO3.projx and 20 Euler steps of SO3 (expmap + proju + projx)
                if dev == "cuda":
                    with torch.random.fork_rng(devices=all_cuda):
                        torch.manual_seed(0)
                        x_sync = so3.projx(torch.randn(16, 9, device="cuda"))
                    _ = so3.projx(x_sync + 0.1)
                    torch.cuda.synchronize()
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        cur = x_sync
                        for _ in range(20):
                            v_s = so3.proju(cur, torch.ones_like(cur))
                            cur = so3.projx(so3.expmap(cur, 0.05 * v_s))
                    finally:
                        torch.cuda.set_sync_debug_mode(0)

                # 2. SO3.projx stress: degenerate cases, 2e38*R finite grad, diag(1e8, 1, 1) exact grad 1.0!
                m_deg = torch.stack(
                    (
                        torch.zeros((3, 3), dtype=torch.float64, device=dev),
                        -torch.eye(3, dtype=torch.float64, device=dev),
                        torch.diag(
                            torch.tensor(
                                [1.0, 1.0, -1.0], dtype=torch.float64, device=dev
                            )
                        ),
                        torch.diag(
                            torch.tensor(
                                [2.0, 1.0, -1.0], dtype=torch.float64, device=dev
                            )
                        ),
                    ),
                    dim=0,
                )
                r_deg = SO3.to_matrix(so3.projx(SO3.from_matrix(m_deg)))
                eye64 = torch.eye(3, dtype=torch.float64, device=dev)
                torch.testing.assert_close(
                    torch.matmul(r_deg.transpose(-2, -1), r_deg),
                    eye64.expand_as(r_deg),
                    rtol=1e-11,
                    atol=1e-11,
                )
                torch.testing.assert_close(
                    torch.linalg.det(r_deg),
                    torch.ones(4, dtype=torch.float64, device=dev),
                    rtol=1e-11,
                    atol=1e-11,
                )
                # Objective tr(R^T M) matches exact global maxima [0, 1, 1, 2]!
                torch.testing.assert_close(
                    (r_deg * m_deg).sum(dim=(-2, -1)),
                    torch.tensor([0.0, 1.0, 1.0, 2.0], dtype=torch.float64, device=dev),
                    rtol=1e-11,
                    atol=1e-11,
                )
                # 2e38 * I FP32 has finite gradient!
                x_huge = (
                    2e38 * torch.eye(3, dtype=torch.float32, device=dev).flatten()
                ).requires_grad_(True)
                (gx_huge,) = torch.autograd.grad(so3.projx(x_huge).sum(), (x_huge,))
                self.assertTrue(torch.isfinite(gx_huge).all())
                # diag(1e8, 1, 1) + w * K_x FP32 has exact derivative dR_{2,1}/dw = 1.0 (not 0.0)!
                w_kx = torch.tensor(
                    0.0, dtype=torch.float32, device=dev, requires_grad=True
                )
                kx = torch.tensor(
                    [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                d_1e8 = torch.diag(
                    torch.tensor([1e8, 1.0, 1.0], dtype=torch.float32, device=dev)
                )
                r_1e8 = SO3.to_matrix(so3.projx(SO3.from_matrix(d_1e8 + w_kx * kx)))
                (gw_kx,) = torch.autograd.grad(r_1e8[2, 1], (w_kx,))
                self.assertAlmostEqual(float(gw_kx.item()), 1.0, delta=1e-5)

                # 3. Unbatched (9,) FP32 jacfwd on SO3.logmap, SO3.dist, SO3.geodesic_and_velocity, SE3.dist!
                r_id32 = torch.eye(3, dtype=torch.float32, device=dev).flatten()
                ax_z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=dev)
                r_z32 = SO3.from_matrix(
                    _axis_angle_to_rot(
                        ax_z, torch.tensor(0.4, dtype=torch.float32, device=dev)
                    )
                )
                j_log = torch.func.jacfwd(lambda y: so3.logmap(r_id32, y))(r_z32)
                j_dist = torch.func.jacfwd(lambda y: so3.dist(r_id32, y))(r_z32)
                self.assertEqual(j_log.dtype, torch.float32)
                self.assertEqual(j_dist.dtype, torch.float32)
                self.assertTrue(
                    torch.isfinite(j_log).all() and torch.isfinite(j_dist).all()
                )
                se3 = ProductManifold((Euclidean(), 3), (so3, 9))
                p0_se3 = torch.cat(
                    (torch.zeros(3, dtype=torch.float32, device=dev), r_id32)
                )
                p1_se3 = torch.cat(
                    (torch.ones(3, dtype=torch.float32, device=dev), r_z32)
                )
                j_se3 = torch.func.jacfwd(lambda y: se3.dist(p0_se3, y))(p1_se3)
                self.assertEqual(j_se3.dtype, torch.float32)
                self.assertTrue(torch.isfinite(j_se3).all())

                # 4. Inactive Taylor overflow in SO3.expmap: angles [a, a + 1e10] FP32 -> shared a grad == cos(0.5)!
                a_sh = torch.tensor(
                    0.5, dtype=torch.float32, device=dev, requires_grad=True
                )
                ang_2 = torch.stack((a_sh, a_sh + 1e10))
                kz32 = torch.tensor(
                    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                u_2 = SO3.from_matrix(ang_2.view(2, 1, 1) * kz32)
                r_2 = SO3.to_matrix(so3.expmap(r_id32.unsqueeze(0).expand(2, 9), u_2))
                (ga_sh,) = torch.autograd.grad(r_2[0, 1, 0], (a_sh,))
                self.assertAlmostEqual(float(ga_sh.item()), math.cos(0.5), delta=1e-5)

                # 5. Kill all 4 SO3 mutants: near-pi coordinate axes [1,0,0]/[0,1,0]/[0,0,1] + theta=1e-3 FP64 series!
                r_id64 = eye64.flatten().unsqueeze(0)
                for axis_vec in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
                    ax64 = torch.tensor([axis_vec], dtype=torch.float64, device=dev)
                    th_pi = torch.tensor(
                        [math.pi - 1e-4], dtype=torch.float64, device=dev
                    )
                    r_pi = SO3.from_matrix(_axis_angle_to_rot(ax64, th_pi))
                    lm_pi = SO3.to_matrix(so3.logmap(r_id64, r_pi))
                    w_pi = torch.stack(
                        (lm_pi[..., 2, 1], lm_pi[..., 0, 2], lm_pi[..., 1, 0]), dim=-1
                    )
                    torch.testing.assert_close(
                        w_pi, ax64 * th_pi.unsqueeze(-1), rtol=1e-10, atol=1e-10
                    )
                ax_sm = torch.tensor(
                    [[0.3, -0.4, 0.5]], dtype=torch.float64, device=dev
                )
                ax_sm = ax_sm / ax_sm.norm(dim=-1, keepdim=True)
                th_sm = torch.tensor([1e-3], dtype=torch.float64, device=dev)
                r_sm_oracle = _axis_angle_to_rot(ax_sm, th_sm)
                w_sm = ax_sm * th_sm.unsqueeze(-1)
                skew_sm = torch.zeros((1, 3, 3), dtype=torch.float64, device=dev)
                skew_sm[0, 0, 1], skew_sm[0, 1, 0] = -w_sm[0, 2], w_sm[0, 2]
                skew_sm[0, 0, 2], skew_sm[0, 2, 0] = w_sm[0, 1], -w_sm[0, 1]
                skew_sm[0, 1, 2], skew_sm[0, 2, 1] = -w_sm[0, 0], w_sm[0, 0]
                torch.testing.assert_close(
                    SO3.to_matrix(so3.expmap(r_id64, SO3.from_matrix(skew_sm))),
                    r_sm_oracle,
                    rtol=1e-13,
                    atol=1e-13,
                )
                lm_sm = SO3.to_matrix(so3.logmap(r_id64, SO3.from_matrix(r_sm_oracle)))
                torch.testing.assert_close(lm_sm, skew_sm, rtol=1e-13, atol=1e-13)

                # 2b. Adversarial SO3.projx global optimality checks:
                #     - tiny singular pair (1, 0.005, 0.004999) (r5016587547)
                #     - rotated nearly-tied reflection Q @ diag(1, 0.75, -0.7497) (r5016588229)
                #     - near-reflection I - 1.999 * (ones / 3)
                x_adv1 = torch.tensor(
                    [
                        0.7315468569512186,
                        0.09752777704375178,
                        0.5159766683983871,
                        0.259939842914724,
                        0.029999443560103853,
                        0.17972852623916047,
                        0.23943195140379406,
                        0.028839155833376935,
                        0.17382522401665532,
                    ],
                    dtype=torch.float64,
                    device=dev,
                )
                r_adv1 = SO3.to_matrix(so3.projx(x_adv1))
                torch.testing.assert_close(
                    torch.matmul(r_adv1.transpose(-2, -1), r_adv1),
                    eye64,
                    rtol=1e-12,
                    atol=1e-12,
                )
                self.assertAlmostEqual(
                    float(torch.linalg.det(r_adv1).item()), 1.0, delta=1e-12
                )
                th30 = math.radians(30.0)
                q_y30 = torch.tensor(
                    [
                        [math.cos(th30), 0.0, math.sin(th30)],
                        [0.0, 1.0, 0.0],
                        [-math.sin(th30), 0.0, math.cos(th30)],
                    ],
                    dtype=torch.float64,
                    device=dev,
                )
                m_refl = torch.matmul(
                    q_y30,
                    torch.diag(
                        torch.tensor(
                            [1.0, 0.75, -0.7497], dtype=torch.float64, device=dev
                        )
                    ),
                )
                r_refl = SO3.to_matrix(so3.projx(SO3.from_matrix(m_refl)))
                torch.testing.assert_close(r_refl, q_y30, rtol=1e-10, atol=1e-10)
                self.assertAlmostEqual(
                    float((r_refl * m_refl).sum().item()), 1.0003, delta=1e-10
                )
                m_one = eye64 - 1.999 * (
                    torch.ones((3, 3), dtype=torch.float64, device=dev) / 3.0
                )
                r_one = SO3.to_matrix(so3.projx(SO3.from_matrix(m_one)))
                torch.testing.assert_close(r_one, eye64, rtol=1e-10, atol=1e-10)
                self.assertAlmostEqual(
                    float((r_one * m_one).sum().item()), 1.001, delta=1e-10
                )

                # 6. GeodesicProbPath.sample on SO3 & SE3 subclasses (eager on all PyTorch versions;
                #    compiled fullgraph gated to PyTorch >= 2.4 for SO3 vmap(jvp) and >= 2.6 for SE3).
                class _SubSO3(SO3):
                    pass

                class _SubSE3(ProductManifold):
                    pass

                from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

                try:
                    sub_so3 = _SubSO3()
                    sub_se3 = _SubSE3((Euclidean(), 3), (SO3(), 9))
                    t_sub = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
                    r0_b = r_id32.unsqueeze(0).expand(2, 9)
                    r1_b = r_z32.unsqueeze(0).expand(2, 9)
                    p_so3 = GeodesicProbPath(CondOTScheduler(), sub_so3)
                    s_e = p_so3.sample(r0_b, r1_b, t_sub)
                    self.assertTrue(
                        torch.isfinite(s_e.x_t).all() and torch.isfinite(s_e.dx_t).all()
                    )
                    if _TORCH_MAJOR_MINOR >= (2, 4):
                        c_so3 = torch.compile(
                            p_so3.sample, backend="aot_eager", fullgraph=True
                        )
                        s_c = c_so3(r0_b, r1_b, t_sub)
                        torch.testing.assert_close(
                            s_c.x_t, s_e.x_t, rtol=1e-5, atol=1e-5
                        )
                        torch.testing.assert_close(
                            s_c.dx_t, s_e.dx_t, rtol=1e-5, atol=1e-5
                        )

                    p_se3 = GeodesicProbPath(CondOTScheduler(), sub_se3)
                    se0 = p0_se3.unsqueeze(0).expand(2, 12)
                    se1 = p1_se3.unsqueeze(0).expand(2, 12)
                    se_e = p_se3.sample(se0, se1, t_sub)
                    self.assertTrue(
                        torch.isfinite(se_e.x_t).all()
                        and torch.isfinite(se_e.dx_t).all()
                    )
                    if _TORCH_MAJOR_MINOR >= (2, 6):
                        c_se3 = torch.compile(
                            p_se3.sample, backend="aot_eager", fullgraph=True
                        )
                        se_c = c_se3(se0, se1, t_sub)
                        torch.testing.assert_close(
                            se_c.x_t, se_e.x_t, rtol=1e-5, atol=1e-5
                        )
                        torch.testing.assert_close(
                            se_c.dx_t, se_e.dx_t, rtol=1e-5, atol=1e-5
                        )

                    # 7. PoincareBall(2.0) constructed inside torch.compile uses c=2.0 (PyTorch >= 2.5)!
                    if _TORCH_MAJOR_MINOR >= (2, 5):
                        a_pb = torch.tensor([[0.1, -0.2]], device=dev)
                        u_pb = torch.tensor([[0.05, 0.1]], device=dev)
                        f_pb = torch.compile(
                            lambda aa, bb: PoincareBall(2.0).expmap(aa, bb),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        torch.testing.assert_close(
                            f_pb(a_pb, u_pb),
                            PoincareBall(2.0).expmap(a_pb, u_pb),
                            rtol=1e-6,
                            atol=1e-6,
                        )
                finally:
                    torch._dynamo.reset()

                # 8. PoincareBall neighboring FP32 radial endpoints + near-boundary velocity accuracy!
                for c_val, x_scalar in ((1.0, 0.62), (1e-8, 7960.0)):
                    pb = PoincareBall(c=c_val)
                    x_n = torch.tensor(
                        [[[x_scalar, 0.0]]], dtype=torch.float32, device=dev
                    )
                    y_scalar = float(
                        torch.nextafter(
                            torch.tensor(x_scalar, dtype=torch.float32),
                            torch.tensor(float("inf"), dtype=torch.float32),
                        ).item()
                    )
                    y_n = torch.tensor(
                        [[[y_scalar, 0.0]]], dtype=torch.float32, device=dev
                    )
                    samp_n = GeodesicProbPath(CondOTScheduler(), pb).sample(
                        x_n, y_n, torch.tensor([0.5], dtype=torch.float32, device=dev)
                    )
                    sc = math.sqrt(c_val)
                    a0_r = math.atanh(sc * float(x_n[0, 0, 0].item()))
                    a1_r = math.atanh(sc * y_scalar)
                    ref_v = (a1_r - a0_r) / (sc * math.cosh(0.5 * (a0_r + a1_r)) ** 2)
                    self.assertGreater(float(samp_n.dx_t[0, 0, 0].item()), 0.0)
                    self.assertAlmostEqual(
                        float(samp_n.dx_t[0, 0, 0].item()),
                        ref_v,
                        delta=1e-4 * abs(ref_v),
                    )
                # Near-boundary FP32 radial geodesic at r=0.99999!
                pb1 = PoincareBall(c=1.0)
                x_nb = torch.tensor([[0.0, 0.0]], dtype=torch.float32, device=dev)
                y_nb = torch.tensor([[0.99999, 0.0]], dtype=torch.float32, device=dev)
                _, dx_nb = pb1.geodesic_and_velocity(
                    x_nb,
                    y_nb,
                    torch.tensor([[0.5]], dtype=torch.float32, device=dev),
                    torch.tensor([[1.0]], dtype=torch.float32, device=dev),
                )
                a1_nb = math.atanh(float(y_nb[0, 0].item()))
                ref_nb = a1_nb / (math.cosh(0.5 * a1_nb) ** 2)
                self.assertAlmostEqual(
                    float(dx_nb[0, 0].item()), ref_nb, delta=1e-4 * ref_nb
                )

                # 9. PoincareBall.expmap 3rd time derivative at t=0 + huge ||u||=1e35 finite grad!
                t3 = torch.tensor(
                    0.0, dtype=torch.float64, device=dev, requires_grad=True
                )
                x0_p = torch.zeros(1, dtype=torch.float64, device=dev)
                u0_p = pb1.logmap(
                    x0_p, torch.full((1,), 0.5, dtype=torch.float64, device=dev)
                )
                f1 = pb1.expmap(x0_p, t3 * u0_p).sum()
                (df1,) = torch.autograd.grad(f1, (t3,), create_graph=True)
                (df2,) = torch.autograd.grad(df1, (t3,), create_graph=True)
                (df3,) = torch.autograd.grad(df2, (t3,))
                self.assertAlmostEqual(
                    float(df3.item()), -2.0 * (math.atanh(0.5) ** 3), delta=1e-10
                )
                u_huge = torch.tensor(
                    [[1e35, 0.0]], dtype=torch.float32, device=dev, requires_grad=True
                )
                (gu_huge,) = torch.autograd.grad(
                    pb1.expmap(torch.zeros_like(u_huge), u_huge).sum(), (u_huge,)
                )
                self.assertTrue(torch.isfinite(gu_huge).all())

                # 10. Extreme curvatures & scales: c=4 x=[2e38, 0] projx/expmap, c=1e-40 x=[1e-27, 0]
                #     unchanged, expmap(0, [0.8*fmax, 0.8*fmax]) near [1, 1]/sqrt(2), c=1e40 origin,
                #     c=1e10 fp16 projx, and near-boundary FP32 antipode 2nd-order grad!
                pb4 = PoincareBall(c=4.0)
                x_2e38 = torch.tensor([[2e38, 0.0]], dtype=torch.float32, device=dev)
                p4_big = pb4.projx(x_2e38)
                e4_big = pb4.expmap(torch.zeros_like(x_2e38), x_2e38)
                torch.testing.assert_close(
                    p4_big,
                    torch.tensor(
                        [[0.5 * (1.0 - 1e-5), 0.0]], dtype=torch.float32, device=dev
                    ),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    e4_big,
                    torch.tensor(
                        [[0.5 * (1.0 - 1e-5), 0.0]], dtype=torch.float32, device=dev
                    ),
                    rtol=1e-5,
                    atol=1e-5,
                )
                for dt_ex in (torch.float32, torch.bfloat16, torch.float64):
                    fm = 0.8 * torch.finfo(dt_ex).max
                    u_diag = torch.tensor([[fm, fm]], dtype=dt_ex, device=dev)
                    out_diag = pb1.expmap(torch.zeros_like(u_diag), u_diag)
                    self.assertTrue(torch.isfinite(out_diag).all())
                    inv_s2 = 1.0 / math.sqrt(2.0)
                    self.assertAlmostEqual(
                        float(out_diag[0, 0].item()), inv_s2, delta=0.05
                    )
                    self.assertAlmostEqual(
                        float(out_diag[0, 1].item()), inv_s2, delta=0.05
                    )
                pb_hi = PoincareBall(c=1e40)
                z_hi = torch.zeros((1, 2), dtype=torch.float32, device=dev)
                self.assertTrue(torch.isfinite(pb_hi.projx(z_hi)).all())
                self.assertTrue(torch.isfinite(pb_hi.dist(z_hi, z_hi)).all())
                pb_lo = PoincareBall(c=1e-40)
                tiny_lo = torch.tensor([[1e-27, 0.0]], dtype=torch.float32, device=dev)
                z_lo = torch.zeros_like(tiny_lo)
                self.assertTrue(torch.equal(pb_lo.projx(tiny_lo), tiny_lo))
                torch.testing.assert_close(
                    pb_lo.expmap(tiny_lo, z_lo), tiny_lo, rtol=1e-6, atol=0.0
                )
                torch.testing.assert_close(
                    pb_lo.expmap(z_lo, tiny_lo), tiny_lo, rtol=1e-6, atol=0.0
                )
                torch.testing.assert_close(
                    pb_lo.logmap(z_lo, tiny_lo), tiny_lo, rtol=1e-6, atol=0.0
                )
                pb_96 = PoincareBall(c=1e-96)
                x_96 = torch.tensor([[0.125, 0.0]], dtype=torch.float32, device=dev)
                z_96 = torch.zeros_like(x_96)
                torch.testing.assert_close(
                    pb_96.expmap(x_96, z_96), x_96, rtol=1e-6, atol=0.0
                )
                torch.testing.assert_close(
                    pb_96.expmap(z_96, x_96), x_96, rtol=1e-6, atol=0.0
                )
                torch.testing.assert_close(
                    pb_96.logmap(z_96, x_96), x_96, rtol=1e-6, atol=0.0
                )
                self.assertAlmostEqual(
                    float(pb_96.dist(z_96, x_96).item()), 0.25, delta=1e-6
                )
                # Tiny FP32 u = 1e-20 preserves exact finite 2nd derivatives in projx & expmap!
                u_20 = torch.tensor(
                    [[1e-20, 0.0]], dtype=torch.float32, device=dev, requires_grad=True
                )
                (g1_p20,) = torch.autograd.grad(
                    pb1.projx(u_20)[0, 0], (u_20,), create_graph=True
                )
                (g2_p20,) = torch.autograd.grad(g1_p20[0, 0], (u_20,))
                torch.testing.assert_close(
                    g2_p20, torch.zeros_like(u_20), rtol=0.0, atol=1e-20
                )
                (g1_e20,) = torch.autograd.grad(
                    pb1.expmap(torch.zeros_like(u_20), u_20)[0, 0],
                    (u_20,),
                    create_graph=True,
                )
                (g2_e20,) = torch.autograd.grad(g1_e20[0, 0], (u_20,))
                torch.testing.assert_close(
                    g2_e20,
                    torch.tensor([[-2e-20, 0.0]], dtype=torch.float32, device=dev),
                    rtol=1e-5,
                    atol=1e-26,
                )
                # Empty last dimension (3, 0) works cleanly across projx/expmap/logmap/dist
                # AND keeps u connected in autograd when broadcast with (3, 1)!
                e30 = torch.empty((3, 0), dtype=torch.float32, device=dev)
                u31 = torch.zeros(
                    (3, 1), dtype=torch.float32, device=dev, requires_grad=True
                )
                self.assertEqual(pb1.projx(e30).shape, (3, 0))
                out_e30 = pb1.expmap(e30, u31)
                self.assertEqual(out_e30.shape, (3, 0))
                out_e30.sum().backward()
                self.assertIsNotNone(u31.grad)
                torch.testing.assert_close(u31.grad, torch.zeros_like(u31))
                self.assertEqual(pb1.logmap(e30, e30).shape, (3, 0))
                self.assertEqual(pb1.dist(e30, e30).shape, (3,))
                # Non-unit moderate curvature c=1e-32 with tiny x=1e-30 stays exact!
                pb_32 = PoincareBall(c=1e-32)
                x_30 = torch.tensor([[1e-30, 0.0]], dtype=torch.float32, device=dev)
                z_30 = torch.zeros_like(x_30)
                torch.testing.assert_close(
                    pb_32.expmap(x_30, z_30), x_30, rtol=1e-6, atol=0.0
                )
                torch.testing.assert_close(
                    pb_32.logmap(z_30, x_30), x_30, rtol=1e-6, atol=0.0
                )
                self.assertAlmostEqual(
                    float(pb_32.dist(z_30, x_30).item()), 2e-30, delta=1e-35
                )
                mid_lo = torch.tensor([[0.5e20, 0.0]], dtype=torch.float32, device=dev)
                self.assertTrue(torch.isfinite(pb_lo.projx(mid_lo)).all())
                self.assertTrue(torch.isfinite(pb_lo.logmap(z_hi, mid_lo)).all())
                pb_1e10 = PoincareBall(c=1e10)
                p_fp16 = pb_1e10.projx(
                    torch.tensor([[1.0, 0.0]], dtype=torch.float16, device=dev)
                )
                self.assertLess(float(p_fp16.double().norm().item()) * 1e5, 1.0)
                x_ap = torch.tensor(
                    [[0.99999976, 0.0]],
                    dtype=torch.float32,
                    device=dev,
                    requires_grad=True,
                )
                d_ap = pb1.dist(x_ap, -x_ap.detach()).sum()
                (g1_ap,) = torch.autograd.grad(d_ap, (x_ap,), create_graph=True)
                (g2_ap,) = torch.autograd.grad(g1_ap.sum(), (x_ap,))
                self.assertTrue(
                    torch.isfinite(g1_ap).all() and torch.isfinite(g2_ap).all()
                )

    def test_so3_r4_block_jacobi_det_cutoff_cpu_matmul_and_trivial_subclass(
        self,
    ) -> None:
        """Verify Wave-4 SO3 5-sweep block-Jacobi, rotated-singular gate, jvp/vmap/compile, and subclass dispatch."""
        so3 = SO3()
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Float64 near-reflection diag(1, 1, -1 + 1e-7) preserves exact Sylvester
                #    gradient via (c_sum > tol) & (|det| > tol * c_sum).
                m = (
                    torch.diag(
                        torch.tensor(
                            [1.0, 1.0, -0.9999999], dtype=torch.float64, device=dev
                        )
                    )
                    .reshape(1, 9)
                    .requires_grad_(True)
                )
                p = so3.projx(m)
                (gm_xy,) = torch.autograd.grad(p[0, 1], (m,), retain_graph=True)
                (gm_xz,) = torch.autograd.grad(p[0, 2], (m,))
                torch.testing.assert_close(
                    gm_xy[0, 1],
                    torch.tensor(0.5, dtype=torch.float64, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                self.assertGreater(float(gm_xz[0, 2].item()), 5e6)

                # 2. Rotated exact singular matrices (reflections, -Q, rank-1) yield exact
                #    zero gradients and zero no_grad-vs-requires_grad drift in float64.
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(404)
                    mats = torch.randn((32, 3, 3), dtype=torch.float64).to(dev)
                    u_r1 = torch.randn((4, 3, 1), dtype=torch.float64).to(dev)
                    v_r1 = torch.randn((4, 1, 3), dtype=torch.float64).to(dev)
                u_s, _, vh_s = torch.linalg.svd(mats)
                d_s = torch.ones((32, 3), dtype=torch.float64, device=dev)
                d_s[:, 2] = torch.where(torch.linalg.det(u_s @ vh_s) < 0, -1.0, 1.0)
                r_oracle = (u_s * d_s.unsqueeze(-2)) @ vh_s
                q1, q2 = r_oracle[:4], r_oracle[4:8]
                d_ref = torch.diag(
                    torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64, device=dev)
                )
                d_ref2 = torch.diag(
                    torch.tensor([2.0, 1.0, -1.0], dtype=torch.float64, device=dev)
                )
                for s_mat in (
                    q1 @ d_ref @ q1.transpose(-2, -1),
                    q1 @ d_ref2 @ q2.transpose(-2, -1),
                    q1 @ d_ref2,
                    d_ref2 @ q2.transpose(-2, -1),
                    -q1,
                    u_r1 @ v_r1,
                ):
                    s_flat = s_mat.reshape(-1, 9)
                    with torch.no_grad():
                        p_ng = so3.projx(s_flat)
                    s_req = s_flat.detach().clone().requires_grad_(True)
                    p_rg = so3.projx(s_req)
                    (g_sing,) = torch.autograd.grad(p_rg.sum(), (s_req,))
                    torch.testing.assert_close(p_rg, p_ng, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(
                        g_sing, torch.zeros_like(g_sing), rtol=0.0, atol=1e-12
                    )

                # 3. Non-grad 5-sweep block-Jacobi matches SVD polar oracle to < 1e-12 in fp64,
                #    and rotated near-reflections (eps=1e-9 fp64, 2^-18 & rank-1 fp32) match exact oracles.
                a_h = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device=dev)
                v_h = 2.0 * torch.outer(a_h, a_h) / a_h.dot(a_h) - torch.eye(
                    3, dtype=torch.float64, device=dev
                )
                x_rot_nr = (
                    (torch.diag(a_h.new_tensor([1.0, 1.0, -1.0 + 1e-9])) @ v_h.T)
                    .flatten()
                    .clone()
                    .requires_grad_(True)
                )
                d_rot = torch.zeros_like(v_h)
                d_rot[0] = v_h[:, 2]
                d_flat = d_rot.flatten()
                y_rot_nr = so3.projx(x_rot_nr)
                sens = torch.autograd.grad(y_rot_nr.dot(d_flat), x_rot_nr)[0].dot(
                    d_flat
                )
                torch.testing.assert_close(
                    sens,
                    torch.tensor(1e9, dtype=torch.float64, device=dev),
                    rtol=1e-4,
                    atol=1e-4,
                )
                # FP32 diag(1, 1, -1 + 2^-18) preserves 262144 derivative; exact FP32 rank-1 gives 0.
                x_f32_nr = (
                    torch.diag(
                        torch.tensor(
                            [1.0, 1.0, -1.0 + 2.0**-18], dtype=torch.float32, device=dev
                        )
                    )
                    .flatten()
                    .requires_grad_(True)
                )
                y_f32_nr = so3.projx(x_f32_nr)
                g_f32_nr = torch.autograd.grad(y_f32_nr[2], x_f32_nr)[0][2]
                torch.testing.assert_close(
                    g_f32_nr,
                    torch.tensor(262144.0, dtype=torch.float32, device=dev),
                    rtol=1e-4,
                    atol=1.0,
                )
                x_f32_r1 = torch.tensor(
                    [1.0, 1.0, 3.0, 2.0, 2.0, 6.0, 1.0, 1.0, 3.0],
                    dtype=torch.float32,
                    device=dev,
                )
                with torch.no_grad():
                    p_r1_ng = so3.projx(x_f32_r1)
                x_f32_r1_g = x_f32_r1.clone().requires_grad_(True)
                p_r1_rg = so3.projx(x_f32_r1_g)
                (g_r1,) = torch.autograd.grad(p_r1_rg.sum(), (x_f32_r1_g,))
                torch.testing.assert_close(p_r1_rg, p_r1_ng, rtol=0.0, atol=1e-6)
                torch.testing.assert_close(
                    g_r1, torch.zeros_like(g_r1), rtol=0.0, atol=1e-6
                )
                with torch.no_grad():
                    r_proj = so3.projx(mats.reshape(32, 9)).reshape(32, 3, 3)
                torch.testing.assert_close(r_proj, r_oracle, rtol=1e-12, atol=1e-12)
                eye3 = torch.eye(3, dtype=torch.float64, device=dev).expand(32, 3, 3)
                torch.testing.assert_close(
                    r_proj.transpose(-2, -1) @ r_proj, eye3, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    torch.linalg.det(r_proj),
                    torch.ones((32,), dtype=torch.float64, device=dev),
                    rtol=1e-12,
                    atol=1e-12,
                )

                # 4. jvp(vmap(so3.projx)) and compiled fullgraph jvp (PyTorch >= 2.4)
                #    keep non-zero exact tangents; CPU _matmul3x3 matches broadcast oracle.
                from flow_matching.utils.manifolds.so3 import (
                    _matmul3x3,
                    _TORCH_MAJOR_MINOR,
                )

                if dev == "cpu":
                    a_mm = r_proj[:4]
                    b_mm = r_proj[4:8]
                    torch.testing.assert_close(
                        _matmul3x3(a_mm, b_mm),
                        (a_mm.unsqueeze(-1) * b_mm.unsqueeze(-3)).sum(dim=-2),
                        rtol=1e-13,
                        atol=1e-13,
                    )
                r_jv = r_proj[:4].reshape(4, 9).contiguous()
                t_jv = torch.zeros_like(r_jv)
                t_jv[:, 1] = 1.0
                jv_res = torch.func.jvp(torch.func.vmap(so3.projx), (r_jv,), (t_jv,))
                self.assertTrue(torch.isfinite(jv_res[1]).all())
                self.assertGreater(float(jv_res[1].abs().max().item()), 0.1)
                if _TORCH_MAJOR_MINOR >= (2, 4):
                    try:
                        c_jvp = torch.compile(
                            lambda x_in, dx_in: torch.func.jvp(
                                so3.projx, (x_in + 0.0,), (dx_in,)
                            )[1],
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        tan_c = c_jvp(r_jv, t_jv)
                        torch.testing.assert_close(
                            tan_c, jv_res[1], rtol=1e-11, atol=1e-11
                        )
                    finally:
                        torch._dynamo.reset()

                # 5. Subclass & MRO mixin & post-definition class override dispatch.
                class _TrivialSO3(SO3):
                    pass

                class _CustomExpSO3(SO3):
                    exp_calls = 0

                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        _CustomExpSO3.exp_calls += 1
                        return super().expmap(x, u)

                class _ExpMixin:
                    mixin_calls = 0

                    def expmap(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
                        _ExpMixin.mixin_calls += 1
                        return SO3.expmap(self, x, u)  # type: ignore[arg-type]

                class _MixinSO3(_ExpMixin, SO3):
                    pass

                class _DynSO3(SO3):
                    pass

                r0 = r_proj[:4].reshape(4, 9)
                r1 = r_proj[4:8].reshape(4, 9)
                a_t = torch.full((4, 1), 0.4, dtype=torch.float64, device=dev)
                da_t = torch.ones((4, 1), dtype=torch.float64, device=dev)
                self.assertTrue(SO3._class_uses_default_exp_log(_TrivialSO3))
                self.assertFalse(SO3._class_uses_default_exp_log(_CustomExpSO3))
                self.assertFalse(SO3._class_uses_default_exp_log(_MixinSO3))
                xt_triv, dxt_triv = _TrivialSO3().geodesic_and_velocity(
                    r0, r1, a_t, da_t
                )
                xt_base, dxt_base = so3.geodesic_and_velocity(r0, r1, a_t, da_t)
                torch.testing.assert_close(xt_triv, xt_base, rtol=0.0, atol=1e-13)
                torch.testing.assert_close(dxt_triv, dxt_base, rtol=0.0, atol=1e-13)
                _CustomExpSO3.exp_calls = 0
                _CustomExpSO3().geodesic_and_velocity(r0, r1, a_t, da_t)
                self.assertGreater(_CustomExpSO3.exp_calls, 0)
                _ExpMixin.mixin_calls = 0
                _MixinSO3().geodesic_and_velocity(r0, r1, a_t, da_t)
                self.assertGreater(_ExpMixin.mixin_calls, 0)

                dyn_calls = 0

                def _dyn_exp(
                    self_m: SO3, x_in: torch.Tensor, u_in: torch.Tensor
                ) -> torch.Tensor:
                    nonlocal dyn_calls
                    dyn_calls += 1
                    return SO3.expmap(self_m, x_in, u_in)

                setattr(_DynSO3, "expmap", _dyn_exp)
                self.assertFalse(SO3._class_uses_default_exp_log(_DynSO3))
                _DynSO3().geodesic_and_velocity(r0, r1, a_t, da_t)
                self.assertGreater(dyn_calls, 0)

    def test_so3_geodesic_honors_logmap_and_instance_overrides(self) -> None:
        """Ensure logmap-only subclass overrides, instance overrides, and delattr cleanup are respected."""
        so3 = SO3()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(405)
            q = torch.linalg.qr(torch.randn(8, 3, 3, dtype=torch.float64)).Q
        r = (q * torch.linalg.det(q).sign()[:, None, None]).reshape(8, 9)
        x0, x1 = r[:4], r[4:]
        a_t = torch.full((4, 1), 0.3, dtype=torch.float64)
        da_t = torch.ones_like(a_t)
        xt_ref, dxt_ref = so3.geodesic_and_velocity(x0, x1, a_t, da_t)

        # 1. A subclass that overrides only logmap must leave the closed form.
        log_calls = 0

        class _CustomLogSO3(SO3):
            def logmap(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                nonlocal log_calls
                log_calls += 1
                return super().logmap(x, y)

        xt_log, dxt_log = _CustomLogSO3().geodesic_and_velocity(x0, x1, a_t, da_t)
        self.assertGreater(log_calls, 0)
        torch.testing.assert_close(xt_log, xt_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(dxt_log, dxt_ref, rtol=1e-8, atol=1e-8)

        # 2. Instance overrides of expmap / logmap must leave the closed form too,
        #    and deleting them must remove the tracking flag so ProductManifold batching resumes.
        for attr in ("expmap", "logmap"):
            with self.subTest(attr=attr):
                inst = SO3()
                inst_calls = [0]
                orig = getattr(inst, attr)

                def _counting(
                    a: torch.Tensor, b: torch.Tensor, _orig=orig, _calls=inst_calls
                ) -> torch.Tensor:
                    _calls[0] += 1
                    return _orig(a, b)

                setattr(inst, attr, _counting)
                xt, dxt = inst.geodesic_and_velocity(x0, x1, a_t, da_t)
                self.assertGreater(inst_calls[0], 0)
                torch.testing.assert_close(xt, xt_ref, rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(dxt, dxt_ref, rtol=1e-8, atol=1e-8)
                delattr(inst, attr)
                self.assertNotIn(f"_has_instance_{attr}", inst.__dict__)

    def test_so3_projx_no_grad_float64_matches_svd_oracle(self) -> None:
        """Verify 5-sweep float64 no-grad block-Jacobi matches SVD nearest rotation across 20,000 matrices."""
        so3 = SO3()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(406)
            mats = torch.randn(20000, 3, 3, dtype=torch.float64)
        u, s, vh = torch.linalg.svd(mats)
        d = torch.ones(20000, 3, dtype=torch.float64)
        d[:, 2] = torch.sign(torch.linalg.det(u @ vh))
        r_oracle = (u * d.unsqueeze(-2)) @ vh
        well = (s[:, 1] + d[:, 2] * s[:, 2]) / s[:, 0] > 0.1
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                with torch.no_grad():
                    r = so3.projx(mats.reshape(-1, 9).to(dev)).reshape(-1, 3, 3).cpu()
                torch.testing.assert_close(
                    r[well], r_oracle[well], rtol=0.0, atol=1e-12
                )


if __name__ == "__main__":
    unittest.main()
