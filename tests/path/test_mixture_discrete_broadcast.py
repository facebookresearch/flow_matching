# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler


class TestMixtureDiscreteBroadcastAlignment(unittest.TestCase):
    def test_sample_mixed_rank_preserves_batch_independence(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for squeeze_source in (False, True):
                with self.subTest(device=dev, squeeze_source=squeeze_source):
                    ctx = (
                        torch.random.fork_rng(devices=[])
                        if dev == "cpu"
                        else torch.random.fork_rng(
                            devices=[torch.cuda.current_device()]
                        )
                    )
                    with ctx:
                        if dev == "cpu":
                            torch.default_generator.manual_seed(1233)
                        else:
                            torch.cuda.manual_seed(1233)
                        t = torch.tensor([0.0, 0.5, 1.0], device=dev)
                        narrow = torch.tensor(
                            [[10, 11], [20, 21], [30, 31]],
                            dtype=torch.long,
                            device=dev,
                        )
                        wide = torch.zeros((3, 3, 2), dtype=torch.long, device=dev)
                        x_0, x_1 = (narrow, wide) if squeeze_source else (wide, narrow)
                        sample = path.sample(x_0=x_0, x_1=x_1, t=t)
                        self.assertIs(sample.x_0, x_0)
                        self.assertIs(sample.x_1, x_1)
                        self.assertEqual(tuple(sample.x_t.shape), (3, 3, 2))
                        expected_0 = (
                            x_0[0].unsqueeze(0).expand(3, 2)
                            if squeeze_source
                            else x_0[0]
                        )
                        expected_2 = (
                            x_1[2]
                            if squeeze_source
                            else x_1[2].unsqueeze(0).expand(3, 2)
                        )
                        self.assertTrue(torch.equal(sample.x_t[0], expected_0))
                        self.assertTrue(torch.equal(sample.x_t[2], expected_2))

    def test_sample_broadcast_event_draws_independent_coordinates(self) -> None:
        path = MixtureDiscreteProbPath(CondOTScheduler())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                ctx = (
                    torch.random.fork_rng(devices=[])
                    if dev == "cpu"
                    else torch.random.fork_rng(devices=[torch.cuda.current_device()])
                )
                with ctx:
                    if dev == "cpu":
                        torch.default_generator.manual_seed(1234)
                    else:
                        torch.cuda.manual_seed(1234)
                    n, width = 1024, 8
                    x_0 = torch.zeros((n, width), dtype=torch.long, device=dev)
                    x_1 = torch.ones((n, 1), dtype=torch.long, device=dev)
                    t = torch.full((n,), 0.5, device=dev)
                    sample = path.sample(x_0=x_0, x_1=x_1, t=t)
                    self.assertEqual(tuple(sample.x_t.shape), (n, width))
                    all_equal = (
                        (sample.x_t == sample.x_t[:, :1])
                        .all(dim=1)
                        .float()
                        .mean()
                        .item()
                    )
                    self.assertLess(all_equal, 0.05)

    def test_posterior_to_velocity_broadcast_aligns_t_and_batches(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for scheduler in (CondOTScheduler(), PolynomialConvexScheduler(2.0)):
            path = MixtureDiscreteProbPath(scheduler)
            for dev in devices:
                with self.subTest(scheduler=type(scheduler).__name__, device=dev):
                    logits = (
                        torch.arange(
                            2 * 2 * 3, dtype=torch.float64, device=dev
                        ).reshape(2, 2, 3)
                        * 0.1
                    )
                    x_t = torch.tensor([0, 1], dtype=torch.long, device=dev)
                    t = torch.tensor([0.2, 0.7], dtype=torch.float64, device=dev)
                    u = path.posterior_to_velocity(logits, x_t, t)
                    self.assertEqual(tuple(u.shape), (2, 2, 3))
                    for i in range(2):
                        so = scheduler(t[i])
                        scale = so.d_alpha_t / (1.0 - so.alpha_t)
                        p = torch.softmax(logits[i], dim=-1)
                        oh = torch.nn.functional.one_hot(
                            x_t[i].expand(2), num_classes=3
                        ).to(dtype=torch.float64)
                        torch.testing.assert_close(
                            u[i], scale * (p - oh), rtol=0.0, atol=1e-12
                        )

                    logits_b = (
                        torch.arange(
                            2 * 3 * 4, dtype=torch.float64, device=dev
                        ).reshape(2, 3, 4)
                        * 0.1
                    )
                    x_t_shared = torch.tensor([0, 1, 2], dtype=torch.long, device=dev)
                    u_b = path.posterior_to_velocity(logits_b, x_t_shared, t)
                    self.assertEqual(tuple(u_b.shape), (2, 3, 4))
                    for i in range(2):
                        so = scheduler(t[i])
                        scale = so.d_alpha_t / (1.0 - so.alpha_t)
                        p = torch.softmax(logits_b[i], dim=-1)
                        oh = torch.nn.functional.one_hot(x_t_shared, num_classes=4).to(
                            dtype=torch.float64
                        )
                        torch.testing.assert_close(
                            u_b[i], scale * (p - oh), rtol=0.0, atol=1e-12
                        )

                    logits_c = (
                        torch.arange(2 * 4, dtype=torch.float64, device=dev).reshape(
                            2, 4
                        )
                        * 0.2
                    )
                    x_t_c = torch.tensor(
                        [[0, 1, 2], [3, 2, 1]], dtype=torch.long, device=dev
                    )
                    u_c = path.posterior_to_velocity(logits_c, x_t_c, t)
                    self.assertEqual(tuple(u_c.shape), (2, 3, 4))
                    for i in range(2):
                        so = scheduler(t[i])
                        scale = so.d_alpha_t / (1.0 - so.alpha_t)
                        p = torch.softmax(logits_c[i], dim=-1).unsqueeze(0).expand(3, 4)
                        oh = torch.nn.functional.one_hot(x_t_c[i], num_classes=4).to(
                            dtype=torch.float64
                        )
                        torch.testing.assert_close(
                            u_c[i], scale * (p - oh), rtol=0.0, atol=1e-12
                        )

                    logits_s1 = (
                        torch.arange(
                            1 * 2 * 5, dtype=torch.float64, device=dev
                        ).reshape(1, 2, 5)
                        * 0.1
                    )
                    u_s1 = path.posterior_to_velocity(logits_s1, x_t, t)
                    self.assertEqual(tuple(u_s1.shape), (2, 2, 5))
                    for i in range(2):
                        so = scheduler(t[i])
                        scale = so.d_alpha_t / (1.0 - so.alpha_t)
                        p = torch.softmax(logits_s1[0], dim=-1)
                        oh = torch.nn.functional.one_hot(
                            x_t[i].expand(2), num_classes=5
                        ).to(dtype=torch.float64)
                        torch.testing.assert_close(
                            u_s1[i], scale * (p - oh), rtol=0.0, atol=1e-12
                        )
                    u_s2 = path.posterior_to_velocity(
                        torch.zeros((1, 3, 5), dtype=torch.float64, device=dev), x_t, t
                    )
                    self.assertEqual(tuple(u_s2.shape), (2, 3, 5))
                    logits_s3 = (
                        torch.arange(2 * 5, dtype=torch.float64, device=dev).reshape(
                            2, 5
                        )
                        * 0.1
                    )
                    x_s3 = torch.tensor([[0, 1, 2]], dtype=torch.long, device=dev)
                    u_s3 = path.posterior_to_velocity(logits_s3, x_s3, t)
                    self.assertEqual(tuple(u_s3.shape), (2, 3, 5))
                    for i in range(2):
                        so = scheduler(t[i])
                        scale = so.d_alpha_t / (1.0 - so.alpha_t)
                        p = (
                            torch.softmax(logits_s3[i], dim=-1)
                            .unsqueeze(0)
                            .expand(3, 5)
                        )
                        oh = torch.nn.functional.one_hot(x_s3[0], num_classes=5).to(
                            dtype=torch.float64
                        )
                        torch.testing.assert_close(
                            u_s3[i], scale * (p - oh), rtol=0.0, atol=1e-12
                        )

                    logits_v = (
                        torch.arange(
                            5 * 3 * 3 * 4, dtype=torch.float64, device=dev
                        ).reshape(5, 3, 3, 4)
                        * 0.05
                    )
                    x_v = torch.tensor([[0, 1, 2]] * 5, dtype=torch.long, device=dev)
                    t_v = torch.linspace(0.2, 0.7, 5, dtype=torch.float64, device=dev)
                    direct_v = path.posterior_to_velocity(logits_v, x_v, t_v)
                    vmapped_v = torch.vmap(path.posterior_to_velocity)(
                        logits_v, x_v, t_v
                    )
                    torch.testing.assert_close(
                        direct_v, vmapped_v, rtol=0.0, atol=1e-12
                    )

                    lu = torch.zeros((3, 3, 4), dtype=torch.float64, device=dev)
                    xu = torch.tensor([0, 1, 2], dtype=torch.long, device=dev)
                    tu = torch.tensor(0.5, dtype=torch.float64, device=dev)
                    so_u = scheduler(tu)
                    exp_u = (so_u.d_alpha_t / (1.0 - so_u.alpha_t)) * (
                        torch.softmax(lu, dim=-1)
                        - torch.nn.functional.one_hot(xu, num_classes=4).to(
                            dtype=torch.float64
                        )
                    )
                    torch.testing.assert_close(
                        path.posterior_to_velocity(lu, xu, tu),
                        exp_u,
                        rtol=0.0,
                        atol=1e-12,
                    )

                    try:
                        compiled = torch.compile(
                            path.posterior_to_velocity,
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        torch.testing.assert_close(
                            compiled(logits, x_t, t), u, rtol=0.0, atol=1e-12
                        )
                        torch.testing.assert_close(
                            compiled(logits_b, x_t_shared, t), u_b, rtol=0.0, atol=1e-12
                        )
                    finally:
                        torch._dynamo.reset()

                    # Shared t=(1,) with singleton posterior (1, 3, 4) and batched x_t (3,).
                    p_sing = torch.zeros((1, 3, 4), dtype=torch.float64, device=dev)
                    xt_b3 = torch.tensor([0, 1, 2], dtype=torch.long, device=dev)
                    u_t1 = path.posterior_to_velocity(
                        p_sing,
                        xt_b3,
                        torch.tensor([0.5], dtype=torch.float64, device=dev),
                    )
                    u_tb = path.posterior_to_velocity(
                        p_sing,
                        xt_b3,
                        torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64, device=dev),
                    )
                    self.assertEqual(u_t1.shape, (3, 3, 4))
                    # Reverse orientation: shared logits (3, 4) + singleton x_t (1, 3) + t=(4,) -> (4, 3, 4)
                    # AND singleton logits (1, 3, 4) + shared tokens (3,) + t=(2,) -> (2, 3, 4).
                    lg_sh = torch.arange(12.0, dtype=torch.float64, device=dev).reshape(
                        3, 4
                    )
                    xt_s1 = torch.tensor([[0, 1, 2]], dtype=torch.long, device=dev)
                    t_4 = torch.tensor(
                        [0.1, 0.2, 0.3, 0.4], dtype=torch.float64, device=dev
                    )
                    u_rev1 = path.posterior_to_velocity(lg_sh, xt_s1, t_4)
                    exp_rev1 = torch.cat(
                        [path.posterior_to_velocity(lg_sh, xt_s1, r) for r in t_4],
                        dim=0,
                    )
                    self.assertEqual(u_rev1.shape, (4, 3, 4))
                    torch.testing.assert_close(u_rev1, exp_rev1, rtol=0.0, atol=1e-12)

                    t_2 = torch.full((2,), 0.5, dtype=torch.float64, device=dev)
                    u_rev2 = path.posterior_to_velocity(p_sing, xt_b3, t_2)
                    exp_rev2 = torch.cat(
                        [path.posterior_to_velocity(p_sing, xt_b3, r) for r in t_2],
                        dim=0,
                    )
                    self.assertEqual(u_rev2.shape, (2, 3, 4))
                    torch.testing.assert_close(u_rev2, exp_rev2, rtol=0.0, atol=1e-12)
                    torch.testing.assert_close(u_t1, u_tb, rtol=0.0, atol=1e-12)

                    # Dynamic backed-SymInt compile (PyTorch 2.1+ compatible, no helper needed).
                    if dev == "cpu":
                        try:
                            fn_backed = torch.compile(
                                path.posterior_to_velocity,
                                backend="aot_eager",
                                dynamic=True,
                                fullgraph=True,
                            )
                            z_b = torch.zeros(
                                (4, 3, 4), dtype=torch.float32, device=dev
                            )
                            xt_l = torch.tensor([0, 1, 2], dtype=torch.long, device=dev)
                            t_b = torch.full((4,), 0.5, dtype=torch.float32, device=dev)
                            torch.testing.assert_close(
                                fn_backed(z_b, xt_l, t_b),
                                path.posterior_to_velocity(z_b, xt_l, t_b),
                                rtol=0.0,
                                atol=1e-6,
                            )
                        finally:
                            torch._dynamo.reset()

                    # Unbacked u0 compile across k=(4, 3, 2, 1, 0): unambiguous shapes
                    # compile fullgraph=True and match eager on every k (including k==3!).
                    if dev == "cpu" and hasattr(
                        torch._dynamo.config, "capture_dynamic_output_shape_ops"
                    ):
                        z3 = torch.zeros((8, 3, 4), dtype=torch.float32, device=dev)
                        z_sing3 = torch.zeros(
                            (1, 3, 4), dtype=torch.float32, device=dev
                        )
                        xt_all = torch.arange(8, dtype=torch.long, device=dev) % 4
                        xt_sing_ev = torch.tensor(
                            [[0, 1, 2]], dtype=torch.long, device=dev
                        )
                        t_all = torch.full((8,), 0.5, dtype=torch.float32, device=dev)
                        t_one = torch.tensor([0.5], dtype=torch.float32, device=dev)
                        supports_unbacked_softmax = True
                        try:
                            with torch._dynamo.config.patch(
                                capture_dynamic_output_shape_ops=True
                            ):
                                sm_fn = torch.compile(
                                    lambda z_in, m_in: torch.softmax(
                                        z_in[m_in], dim=-1
                                    ),
                                    backend="aot_eager",
                                    dynamic=True,
                                    fullgraph=True,
                                )
                                sm_fn(z3, torch.arange(8, device=dev) < 4)
                        except (
                            torch._dynamo.exc.UserError,
                            torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
                        ):
                            supports_unbacked_softmax = False
                        finally:
                            torch._dynamo.reset()

                        if supports_unbacked_softmax:
                            for fn_eager in (
                                lambda m: path.posterior_to_velocity(
                                    z3[m], xt_sing_ev, t_all[m]
                                ),
                                lambda m: path.posterior_to_velocity(
                                    z3[m], xt_all[m], t_all[m]
                                ),
                                lambda m: path.posterior_to_velocity(
                                    z_sing3, xt_all[m], t_one
                                ),
                            ):
                                try:
                                    with torch._dynamo.config.patch(
                                        capture_dynamic_output_shape_ops=True
                                    ):
                                        fn_u0 = torch.compile(
                                            fn_eager,
                                            backend="aot_eager",
                                            dynamic=True,
                                            fullgraph=True,
                                        )
                                        for k in (4, 3, 2, 1, 0):
                                            mk = torch.arange(8, device=dev) < k
                                            torch.testing.assert_close(
                                                fn_u0(mk),
                                                fn_eager(mk),
                                                rtol=0.0,
                                                atol=1e-6,
                                            )
                                finally:
                                    torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
