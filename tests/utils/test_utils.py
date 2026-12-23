# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import math
import unittest

import torch
from flow_matching.utils import (
    categorical,
    expand_tensor_like,
    gradient,
    ModelWrapper,
    unsqueeze_to_match,
)


class TestUtils(unittest.TestCase):
    def test_unsqueeze_to_match_suffix(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1)
            source = torch.randn(3)
            target = torch.randn(3, 4, 5)
        result = unsqueeze_to_match(source, target)
        self.assertEqual(result.shape, (3, 1, 1))
        torch.testing.assert_close(result.squeeze(), source)

    def test_unsqueeze_to_match_prefix(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(2)
            source = torch.randn(3)
            target = torch.randn(4, 5, 3)
        result = unsqueeze_to_match(source, target, how="prefix")
        self.assertEqual(result.shape, (1, 1, 3))
        torch.testing.assert_close(result.squeeze(), source)

    def test_unsqueeze_to_match_equal_dims_scalar_and_invalid_how(self) -> None:
        src = torch.zeros(2, 3)
        self.assertEqual(unsqueeze_to_match(src, torch.zeros(2, 3)).shape, (2, 3))

        scalar = torch.tensor(0.5)
        res = unsqueeze_to_match(scalar, torch.zeros(2, 3, 4))
        self.assertEqual(res.shape, (1, 1, 1))

        with self.assertRaises(AssertionError):
            unsqueeze_to_match(src, torch.zeros(2, 3, 4), how="middle")

    def test_expand_tensor_like(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(3)
            input_tensor = torch.randn(3)
            expand_to = torch.randn(3, 4, 5)
        result = expand_tensor_like(input_tensor, expand_to)
        self.assertEqual(result.shape, (3, 4, 5))
        for b in range(3):
            torch.testing.assert_close(
                result[b], torch.full((4, 5), input_tensor[b].item())
            )
        # Under no_grad / inference_mode, must return a zero-copy broadcast view
        # sharing storage with input_tensor (including non-contiguous 1-D slices
        # and 1-D dim_diff == 0 targets).
        with torch.no_grad():
            result_ng = expand_tensor_like(input_tensor, expand_to)
            self.assertEqual(result_ng.data_ptr(), input_tensor.data_ptr())
            strided = torch.arange(6, dtype=torch.float32)[::2]
            self.assertFalse(strided.is_contiguous())
            result_strided = expand_tensor_like(strided, expand_to)
            self.assertEqual(result_strided.shape, (3, 4, 5))
            self.assertEqual(result_strided.data_ptr(), strided.data_ptr())
            for b in range(3):
                torch.testing.assert_close(
                    result_strided[b], torch.full((4, 5), strided[b].item())
                )
            out_1d = expand_tensor_like(input_tensor, torch.empty(3))
            self.assertEqual(out_1d.shape, (3,))
            self.assertEqual(out_1d.data_ptr(), input_tensor.data_ptr())
        # Autograd gradients through expand_tensor_like match independent sum,
        # and mutating t in-place after CondOTProbPath.sample does not break backward.
        t_grad = torch.tensor([0.2, 0.5, 0.8], requires_grad=True)
        (g_t,) = torch.autograd.grad(
            (expand_tensor_like(t_grad, expand_to) * expand_to).sum(), (t_grad,)
        )
        torch.testing.assert_close(g_t, expand_to.sum(dim=(1, 2)), rtol=1e-6, atol=1e-6)
        # Zero-copy unsqueeze_to_match on transposed, zero-stride expanded, and sparse COO tensors.
        transposed = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
        self.assertFalse(transposed.is_contiguous())
        unsqueezed = unsqueeze_to_match(transposed, torch.empty(4, 3, 2, 5))
        self.assertEqual(unsqueezed.shape, (4, 3, 1, 1))
        self.assertEqual(unsqueezed.data_ptr(), transposed.data_ptr())
        expanded = torch.zeros(1, 4).expand(3, 4)
        for how, exp_shape in (("suffix", (3, 4, 1)), ("prefix", (1, 3, 4))):
            u_exp = unsqueeze_to_match(expanded, torch.empty(3, 4, 2), how=how)
            self.assertEqual(u_exp.shape, exp_shape)
            self.assertEqual(u_exp.data_ptr(), expanded.data_ptr())
        sparse_eye = torch.eye(3).to_sparse()
        self.assertEqual(
            unsqueeze_to_match(sparse_eye, torch.empty(3, 3, 2), how="prefix").shape,
            (1, 3, 3),
        )
        self.assertEqual(
            unsqueeze_to_match(sparse_eye, torch.empty(3, 3, 2), how="suffix").shape,
            (3, 3, 1),
        )
        # Inference-mode time tensor reused in differentiable CondOTProbPath.sample
        # (and in-place caller mutation t.add_(0.1) before backward) stay valid.
        from flow_matching.path import CondOTProbPath

        cond_ot = CondOTProbPath()
        t_mut = torch.tensor([0.25, 0.75])
        x_mut = torch.ones(2, 3, requires_grad=True)
        y_mut = cond_ot.sample(x_mut * 0.0, x_mut, t_mut).x_t
        t_mut.add_(0.1)
        (g_mut,) = torch.autograd.grad(y_mut.sum(), (x_mut,))
        torch.testing.assert_close(
            g_mut,
            torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]),
            rtol=1e-6,
            atol=1e-6,
        )

        with torch.inference_mode():
            t_inf = torch.tensor([0.2, 0.5])
            out_in_inf = expand_tensor_like(t_inf, torch.empty(2, 3))
            self.assertEqual(out_in_inf.data_ptr(), t_inf.data_ptr())
        x_req = torch.ones(2, 3, requires_grad=True)
        y_inf = cond_ot.sample(torch.zeros_like(x_req), x_req, t_inf).x_t
        (g_x_inf,) = torch.autograd.grad(y_inf.sum(), (x_req,))
        torch.testing.assert_close(
            g_x_inf,
            torch.tensor([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5]]),
            rtol=1e-6,
            atol=1e-6,
        )
        # Warm torch.compile(backend="eager", fullgraph=True) and torch.jit.trace
        # replayed with an inference-mode t outside inference_mode must also save
        # alpha_t cleanly for backward.
        expected_inf_g = torch.tensor([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5]])

        def _sample_xt(x_in: torch.Tensor, time_in: torch.Tensor) -> torch.Tensor:
            return cond_ot.sample(torch.zeros_like(x_in), x_in, time_in).x_t

        try:
            comp_eager = torch.compile(_sample_xt, backend="eager", fullgraph=True)
            _ = comp_eager(x_req, t_inf.clone())
            y_ce = comp_eager(x_req, t_inf)
            (g_ce,) = torch.autograd.grad(y_ce.sum(), (x_req,))
            torch.testing.assert_close(g_ce, expected_inf_g, rtol=1e-6, atol=1e-6)
        finally:
            torch._dynamo.reset()

        jit_trace = getattr(torch.jit, "trace", None)
        if jit_trace is not None:
            traced_xt = jit_trace(_sample_xt, (x_req, t_inf.clone()))
            y_tr = traced_xt(x_req, t_inf)
            (g_tr,) = torch.autograd.grad(y_tr.sum(), (x_req,))
            torch.testing.assert_close(g_tr, expected_inf_g, rtol=1e-6, atol=1e-6)
        # torch.vmap (incl. empty batch V == 0) and torch.compile(dynamic=True, fullgraph=True).
        vm_out = torch.vmap(expand_tensor_like)(
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
            torch.empty(2, 3, 4, 5),
        )
        self.assertEqual(vm_out.shape, (2, 3, 4, 5))
        vm_empty = torch.vmap(expand_tensor_like)(
            torch.empty(0, 3), torch.empty(0, 3, 4, 5)
        )
        self.assertEqual(vm_empty.shape, (0, 3, 4, 5))
        try:
            comp_exp = torch.compile(
                expand_tensor_like,
                backend="aot_eager",
                dynamic=True,
                fullgraph=True,
            )
            self.assertEqual(
                comp_exp(
                    torch.arange(5, dtype=torch.float32), torch.empty(5, 4, 3)
                ).shape,
                (5, 4, 3),
            )
            comp_unsq = torch.compile(
                unsqueeze_to_match,
                backend="aot_eager",
                dynamic=True,
                fullgraph=True,
            )
            self.assertEqual(
                comp_unsq(
                    torch.arange(5, dtype=torch.float32), torch.empty(5, 4, 3)
                ).shape,
                (5, 1, 1),
            )
        finally:
            torch._dynamo.reset()
        if torch.cuda.is_available():
            t_cu = torch.linspace(0.0, 1.0, 65536, device="cuda")
            tgt_cu = torch.empty(65536, 4, 4, device="cuda")
            with torch.no_grad():
                _ = expand_tensor_like(t_cu, tgt_cu)
                torch.cuda.synchronize()
                base_mem = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                out_cu = expand_tensor_like(t_cu, tgt_cu)
                torch.cuda.synchronize()
                self.assertEqual(torch.cuda.max_memory_allocated() - base_mem, 0)
                self.assertEqual(out_cu.data_ptr(), t_cu.data_ptr())

    def test_expand_tensor_like_validation_errors(self) -> None:
        with self.assertRaises(AssertionError):
            expand_tensor_like(torch.zeros(3, 1), torch.zeros(3, 4))
        with self.assertRaises(AssertionError):
            expand_tensor_like(torch.tensor(0.5), torch.zeros(3, 4))
        with self.assertRaises(AssertionError):
            expand_tensor_like(torch.zeros(2), torch.zeros(3, 4))

    def test_gradient(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(4)
            x = torch.randn(3, requires_grad=True)
        output = x**2
        grad_outputs = torch.ones_like(output)
        result = gradient(output, x, grad_outputs=grad_outputs)
        self.assertTrue(torch.allclose(result, 2 * x))

    def test_gradient_default_grad_outputs_and_second_derivative(self) -> None:
        x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
        output = x**3
        first = gradient(output, x, create_graph=True)
        torch.testing.assert_close(first, 3.0 * x**2)
        second = gradient(first, x)
        torch.testing.assert_close(second, 6.0 * x)

        weights = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        weighted = gradient(output, x, grad_outputs=weights)
        torch.testing.assert_close(weighted, weights * 3.0 * x**2)

    def test_categorical_deterministic_and_empirical(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1234)
            for shape in [(4, 5), (2, 3, 5), (2, 2, 3, 5)]:
                with self.subTest(shape=shape):
                    target_idx = (
                        torch.arange(math.prod(shape[:-1])).reshape(shape[:-1]) % 5
                    )
                    probs = torch.nn.functional.one_hot(
                        target_idx, num_classes=5
                    ).float()
                    sampled = categorical(probs)
                    self.assertEqual(sampled.shape, shape[:-1])
                    self.assertTrue(torch.equal(sampled, target_idx))

            weights = torch.tensor([0.1, 0.3, 0.6], dtype=torch.float64)
            n = 50000
            probs = weights.unsqueeze(0).expand(n, -1)
            samples = categorical(probs)

        counts = torch.bincount(samples, minlength=3).double() / n
        for k in range(3):
            p = weights[k].item()
            sigma = math.sqrt(p * (1.0 - p) / n)
            self.assertLessEqual(abs(counts[k].item() - p), 5.0 * sigma)

    def test_model_wrapper_delegates_forward_and_extras(self) -> None:
        class InnerModel(torch.nn.Module):
            def forward(
                self, x: torch.Tensor, t: torch.Tensor, scale: float = 1.0
            ) -> torch.Tensor:
                return scale * (x + t.unsqueeze(-1))

        wrapper = ModelWrapper(model=InnerModel())
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        t = torch.tensor([0.5, 1.0])
        out = wrapper(x=x, t=t, scale=2.0)
        expected = 2.0 * (x + t.unsqueeze(-1))
        torch.testing.assert_close(out, expected)

    def test_expand_tensor_like_rejects_scalar_target(self) -> None:
        from flow_matching.path import (
            AffineProbPath,
            GeodesicProbPath,
            MixtureDiscreteProbPath,
        )
        from flow_matching.path.scheduler import CondOTScheduler
        from flow_matching.utils.manifolds import Euclidean

        with self.assertRaises(AssertionError):
            expand_tensor_like(torch.tensor([1.0]), torch.tensor(0.0))

        t = torch.tensor([0.5])
        with self.assertRaises(AssertionError):
            AffineProbPath(CondOTScheduler()).sample(
                x_0=torch.tensor(0.0), x_1=torch.tensor(1.0), t=t
            )
        with self.assertRaises(AssertionError):
            MixtureDiscreteProbPath(CondOTScheduler()).sample(
                x_0=torch.tensor(0), x_1=torch.tensor(1), t=t
            )
        with self.assertRaises(AssertionError):
            GeodesicProbPath(CondOTScheduler(), Euclidean()).sample(
                x_0=torch.tensor(0.0), x_1=torch.tensor(1.0), t=t
            )
        # Verify one-sided 0-D endpoints are also rejected (guards `or`, not `and`).
        for x0_bad, x1_bad in (
            (torch.tensor(0.0), torch.tensor([1.0])),
            (torch.tensor([0.0]), torch.tensor(1.0)),
        ):
            with self.assertRaises(AssertionError):
                AffineProbPath(CondOTScheduler()).sample(x_0=x0_bad, x_1=x1_bad, t=t)
            with self.assertRaises(AssertionError):
                GeodesicProbPath(CondOTScheduler(), Euclidean()).sample(
                    x_0=x0_bad, x_1=x1_bad, t=t
                )
        for x0_i, x1_i in (
            (torch.tensor(0), torch.tensor([1])),
            (torch.tensor([0]), torch.tensor(1)),
        ):
            with self.assertRaises(AssertionError):
                MixtureDiscreteProbPath(CondOTScheduler()).sample(
                    x_0=x0_i, x_1=x1_i, t=t
                )


if __name__ == "__main__":
    unittest.main()
