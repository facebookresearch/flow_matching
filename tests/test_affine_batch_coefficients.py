# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

"""An example's scalar schedule acts on all its features, not other examples' columns."""

import math

import unittest
from itertools import product

import torch

from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    ScheduleTransformedModel,
    VPScheduler,
)


def coefficients(kind, time):
    if kind == "linear":
        return time, 1 - time, torch.ones_like(time), -torch.ones_like(time)
    if kind == "cosine":
        angle = math.pi / 2 * time
        return (
            angle.sin(),
            angle.cos(),
            math.pi / 2 * angle.cos(),
            -math.pi / 2 * angle.sin(),
        )
    deficit = 1 - time
    integral = 0.5 * deficit.square() * 19.9 + deficit * 0.1
    derivative = -deficit * 19.9 - 0.1
    alpha = (-0.5 * integral).exp()
    sigma = (-torch.expm1(-integral)).sqrt()
    return (
        alpha,
        sigma,
        -0.5 * derivative * alpha,
        0.5 * derivative * (-integral).exp() / sigma,
    )


SCHEDULERS = {"linear": CondOTScheduler, "cosine": CosineScheduler, "vp": VPScheduler}
CONVERSIONS = {
    "target_to_velocity": ("target", "velocity"),
    "epsilon_to_velocity": ("epsilon", "velocity"),
    "velocity_to_target": ("velocity", "target"),
    "epsilon_to_target": ("epsilon", "target"),
    "velocity_to_epsilon": ("velocity", "epsilon"),
    "target_to_epsilon": ("target", "epsilon"),
}


def analytic_representations(kind, x0, x1, time):
    alpha, sigma, da, ds = coefficients(kind, time)
    suffix = (None,) * (x0.ndim - time.ndim)
    alpha, sigma, da, ds = [value[(...,) + suffix] for value in (alpha, sigma, da, ds)]
    return {
        "epsilon": x0,
        "target": x1,
        "velocity": ds * x0 + da * x1,
        "state": sigma * x0 + alpha * x1,
    }


def _case_test_per_example_time_conversions_preserve_values_and_gradients(
    kind, shape, method
):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(479)
        x0 = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        x1 = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    time = torch.linspace(0.2, 0.7, shape[0], dtype=torch.float64).requires_grad_()
    representations = analytic_representations(kind, x0, x1, time)
    source, destination = CONVERSIONS[method]
    actual = getattr(AffineProbPath(SCHEDULERS[kind]()), method)(
        representations[source], representations["state"], time
    )
    expected = representations[destination]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    weights = torch.linspace(-0.7, 0.9, actual.numel(), dtype=torch.float64).reshape_as(
        actual
    )
    targets = (x0, x1, time)
    actual_gradients = torch.autograd.grad(
        (actual * weights).sum(), targets, retain_graph=True, allow_unused=True
    )
    expected_gradients = torch.autograd.grad(
        (expected * weights).sum(), targets, allow_unused=True
    )
    for target, observed, reference in zip(
        targets, actual_gradients, expected_gradients
    ):
        observed = torch.zeros_like(target) if observed is None else observed
        reference = torch.zeros_like(target) if reference is None else reference
        torch.testing.assert_close(observed, reference, rtol=1e-9, atol=1e-9)


def _case_test_scalar_and_elementwise_time_controls(time_shape, method):
    x0 = torch.linspace(-0.5, 0.3, 6, dtype=torch.float64).reshape(2, 3)
    x1 = x0 + 0.7
    time = torch.full(time_shape, 0.4, dtype=torch.float64)
    values = analytic_representations("cosine", x0, x1, time)
    source, destination = CONVERSIONS[method]
    actual = getattr(AffineProbPath(CosineScheduler()), method)(
        values[source], values["state"], time
    )
    torch.testing.assert_close(actual, values[destination], rtol=1e-11, atol=1e-11)


class ConditionalLinearVelocity(torch.nn.Module):
    def forward(self, x, t, endpoint, **extras):
        # Conditional velocity for X_t = (1-t) X_0 + t X_1.
        return (endpoint - x) / (1 - t).reshape(t.shape[0], *([1] * (x.ndim - 1)))


def _case_test_schedule_transformation_matches_new_conditional_velocity(shape, kind):
    x0 = (
        torch.linspace(-0.8, 0.6, math.prod(shape), dtype=torch.float64)
        .reshape(shape)
        .requires_grad_()
    )
    x1 = (x0.detach() * -0.3 + 0.4).requires_grad_()
    time = torch.linspace(0.25, 0.7, shape[0], dtype=torch.float64).requires_grad_()
    values = analytic_representations(kind, x0, x1, time)
    transformed = ScheduleTransformedModel(
        ConditionalLinearVelocity(), CondOTScheduler(), SCHEDULERS[kind]()
    )
    actual = transformed(x=values["state"], t=time, endpoint=x1)
    expected = values["velocity"]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual_gradients = torch.autograd.grad(
        actual.square().sum(), (x0, x1, time), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(expected.square().sum(), (x0, x1, time))
    for observed, reference in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(observed, reference, rtol=1e-9, atol=1e-9)


class TestAffineBatchCoefficients(unittest.TestCase):
    """Analytic parameter cases collected by the repository unittest workflow."""

    def test_mixed_rank_samples_preserve_batch_independence(self) -> None:
        path = AffineProbPath(CondOTScheduler())
        time = torch.tensor([0.25, 0.5], dtype=torch.float64)
        for squeeze_source in (False, True):
            with self.subTest(squeeze_source=squeeze_source):
                narrow = torch.tensor(
                    [[10.0], [100.0]], dtype=time.dtype, requires_grad=True
                )
                wide = torch.arange(4, dtype=time.dtype).reshape(2, 2, 1)
                x0, x1 = (narrow, wide) if squeeze_source else (wide, narrow)
                sample = path.sample(x0, x1, time)
                self.assertIs(sample.x_0, x0)
                self.assertIs(sample.x_1, x1)
                for i in range(2):
                    expected = (1 - time[i]) * x0[i] + time[i] * x1[i]
                    torch.testing.assert_close(sample.x_t[i], expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        sample.dx_t[i], x1[i] - x0[i], rtol=0, atol=0
                    )
                grad = torch.autograd.grad(sample.x_t[0].sum(), narrow)[0]
                self.assertEqual(grad[1].item(), 0.0)

    def test_mixed_rank_conversions_keep_coefficients_per_example(self) -> None:
        path = AffineProbPath(CondOTScheduler())
        t = torch.tensor([0.25, 0.5], dtype=torch.float64)
        narrow = torch.tensor([[2.0], [8.0]], dtype=t.dtype)
        wide = torch.arange(4, dtype=t.dtype).reshape(2, 2, 1)
        for method, reverse in product(CONVERSIONS, (False, True)):
            with self.subTest(method=method, reverse=reverse):
                value, state = (wide, narrow) if reverse else (narrow, wide)
                source, dest = CONVERSIONS[method]
                expected = []
                for i in range(len(t)):
                    if source == "velocity":
                        v = value[i]
                    elif source == "target":
                        v = (value[i] - state[i]) / (1 - t[i])
                    else:
                        v = (state[i] - value[i]) / t[i]
                    expected.append(
                        {
                            "velocity": v,
                            "target": state[i] + (1 - t[i]) * v,
                            "epsilon": state[i] - t[i] * v,
                        }[dest]
                    )
                actual = getattr(path, method)(value, state, t)
                torch.testing.assert_close(
                    actual, torch.stack(expected), rtol=0, atol=1e-12
                )

    def test_vmap_scalar_t_singleton_batch_and_dynamic_compile_conversions(
        self,
    ) -> None:
        path = AffineProbPath(CondOTScheduler())
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. vmap parity and scalar-t unbatched broadcasting when L == D.
                x_t = torch.arange(5 * 3 * 3, dtype=torch.float64, device=dev).reshape(
                    5, 3, 3
                )
                x_1 = (
                    torch.arange(5 * 3, dtype=torch.float64, device=dev).reshape(5, 3)
                    * 10.0
                )
                t = torch.linspace(0.2, 0.7, 5, dtype=torch.float64, device=dev)
                direct = path.target_to_velocity(x_1, x_t, t)
                vmapped = torch.vmap(path.target_to_velocity)(x_1, x_t, t)
                torch.testing.assert_close(direct, vmapped, rtol=0.0, atol=1e-12)

                x_tu = torch.arange(9, dtype=torch.float64, device=dev).reshape(3, 3)
                x_1u = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64, device=dev)
                t_u = torch.tensor(0.5, dtype=torch.float64, device=dev)
                torch.testing.assert_close(
                    path.target_to_velocity(x_1u, x_tu, t_u),
                    (x_1u - x_tu) / (1.0 - t_u),
                    rtol=0.0,
                    atol=1e-12,
                )

                # 2. Lower-rank x_t aligns a_t/b_t to max(x.ndim, y.ndim).
                t2 = torch.tensor([0.2, 0.7], dtype=torch.float64, device=dev)
                y_wide = (
                    torch.arange(16, dtype=torch.float64, device=dev).reshape(2, 2, 4)
                    + 10.0
                )
                x_narrow = (
                    torch.arange(4, dtype=torch.float64, device=dev).reshape(1, 4) + 1.0
                )
                out_low_xt = path.target_to_velocity(y_wide, x_narrow, t2)
                for i in range(2):
                    torch.testing.assert_close(
                        out_low_xt[i],
                        (y_wide[i] - x_narrow[0]) / (1.0 - t2[i]),
                        rtol=0.0,
                        atol=1e-12,
                    )
                out_shared_ev = path.target_to_velocity(
                    torch.ones((2, 3, 4), dtype=torch.float64, device=dev),
                    torch.ones((3, 4), dtype=torch.float64, device=dev),
                    t2,
                )
                self.assertEqual(tuple(out_shared_ev.shape), (2, 3, 4))

                # 3. Explicit singleton batch (1, L, D) with batched (B, D) and t=(B,).
                y_b = (
                    torch.arange(8, dtype=torch.float64, device=dev).reshape(2, 4)
                    + 10.0
                )
                x_sing = (
                    torch.arange(8, dtype=torch.float64, device=dev).reshape(1, 2, 4)
                    + 1.0
                )
                out_sing = path.target_to_velocity(y_b, x_sing, t2)
                self.assertEqual(tuple(out_sing.shape), (2, 2, 4))
                for i in range(2):
                    torch.testing.assert_close(
                        out_sing[i],
                        (y_b[i] - x_sing[0]) / (1.0 - t2[i]),
                        rtol=0.0,
                        atol=1e-12,
                    )
                out_sing_3 = path.target_to_velocity(
                    torch.ones((2, 4), dtype=torch.float64, device=dev),
                    torch.ones((1, 3, 4), dtype=torch.float64, device=dev),
                    t2,
                )
                self.assertEqual(tuple(out_sing_3.shape), (2, 3, 4))

                # 3b. Scalar 0-D t disambiguation AND shared t=(1,) with singleton wide (1, 3, 1) + (3, 1).
                v_m = torch.tensor([[2.0], [8.0]], dtype=torch.float64, device=dev)
                x_m = torch.zeros((2, 2, 1), dtype=torch.float64, device=dev)
                t_s = torch.tensor(0.25, dtype=torch.float64, device=dev)
                torch.testing.assert_close(
                    path.velocity_to_target(v_m, x_m, t_s.reshape(1)),
                    path.velocity_to_target(v_m[:, None, :], x_m, t_s),
                    rtol=0.0,
                    atol=1e-12,
                )
                x1_sing = torch.tensor(
                    [[[1.0], [2.0], [3.0]]], dtype=torch.float64, device=dev
                )
                xt_b3 = torch.zeros((3, 1), dtype=torch.float64, device=dev)
                out_t1 = path.target_to_velocity(
                    x1_sing, xt_b3, torch.tensor([0.5], dtype=torch.float64, device=dev)
                )
                out_tb = path.target_to_velocity(
                    x1_sing,
                    xt_b3,
                    torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64, device=dev),
                )
                self.assertEqual(out_t1.shape, (3, 3, 1))
                # Reverse orientation: shared event (3, 2) + singleton (1, 3, 2) + t=(4,) -> (4, 3, 2).
                a_ev = torch.arange(6.0, dtype=torch.float64, device=dev).reshape(3, 2)
                b_s1 = torch.zeros((1, 3, 2), dtype=torch.float64, device=dev)
                t_4 = torch.tensor(
                    [0.1, 0.2, 0.3, 0.4], dtype=torch.float64, device=dev
                )
                out_rev = path.target_to_velocity(a_ev, b_s1, t_4)
                expected_rev = torch.cat(
                    [path.target_to_velocity(a_ev, b_s1, r) for r in t_4], dim=0
                )
                self.assertEqual(out_rev.shape, (4, 3, 2))
                torch.testing.assert_close(out_rev, expected_rev, rtol=0.0, atol=1e-12)
                torch.testing.assert_close(out_t1, out_tb, rtol=0.0, atol=1e-12)

                # 4. Dynamic backed-SymInt fullgraph compile (PyTorch 2.1+ compatible, no helper needed).
                if dev == "cpu":
                    try:
                        fn_backed = torch.compile(
                            path.target_to_velocity,
                            backend="aot_eager",
                            dynamic=True,
                            fullgraph=True,
                        )
                        a_b = torch.ones((3, 2), dtype=torch.float32, device=dev)
                        b_b = torch.zeros((4, 3, 2), dtype=torch.float32, device=dev)
                        t_b = torch.full((4,), 0.5, dtype=torch.float32, device=dev)
                        torch.testing.assert_close(
                            fn_backed(a_b, b_b, t_b),
                            path.target_to_velocity(a_b, b_b, t_b),
                            rtol=0.0,
                            atol=1e-6,
                        )
                    finally:
                        torch._dynamo.reset()

                # 5. Dynamic unbacked SymInt (u0) across k=(4, 3, 2, 1, 0): unambiguous
                #    shapes compile fullgraph=True and match eager on every k (including k==3!).
                if dev == "cpu" and hasattr(
                    torch._dynamo.config, "capture_dynamic_output_shape_ops"
                ):
                    z_wide = torch.arange(
                        8 * 3 * 2, dtype=torch.float32, device=dev
                    ).reshape(8, 3, 2)
                    z_narrow = torch.arange(
                        8 * 2, dtype=torch.float32, device=dev
                    ).reshape(8, 2)
                    z_sing = torch.tensor(
                        [[[2.0, 2.0], [4.0, 4.0], [8.0, 8.0]]],
                        dtype=torch.float32,
                        device=dev,
                    )
                    t_all = torch.full((8,), 0.5, dtype=torch.float32, device=dev)
                    t_one = torch.tensor([0.5], dtype=torch.float32, device=dev)
                    for fn_eager in (
                        lambda m: path.target_to_velocity(z_sing, z_wide[m], t_all[m]),
                        lambda m: path.target_to_velocity(
                            z_narrow[m], z_wide[m], t_all[m]
                        ),
                        lambda m: path.target_to_velocity(
                            z_narrow[m], z_sing, t_all[m]
                        ),
                        lambda m: path.target_to_velocity(z_narrow[m], z_sing, t_one),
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


def _install_parameter_cases(case_class, function, names, parameter_values):
    for index, values in enumerate(product(*parameter_values)):
        arguments = dict(zip(names, values))

        def run(self, function=function, arguments=arguments):
            function(**arguments)

        setattr(case_class, f"test_{function.__name__}_{index:03d}", run)


_install_parameter_cases(
    TestAffineBatchCoefficients,
    _case_test_per_example_time_conversions_preserve_values_and_gradients,
    ["kind", "shape", "method"],
    [["linear", "cosine", "vp"], [(3, 3), (2, 5), (2, 2, 2, 3)], list(CONVERSIONS)],
)
_install_parameter_cases(
    TestAffineBatchCoefficients,
    _case_test_scalar_and_elementwise_time_controls,
    ["time_shape", "method"],
    [[(), (2, 3)], list(CONVERSIONS)],
)
_install_parameter_cases(
    TestAffineBatchCoefficients,
    _case_test_schedule_transformation_matches_new_conditional_velocity,
    ["shape", "kind"],
    [[(3, 3), (2, 5), (2, 2, 2, 3)], ["cosine", "vp"]],
)
