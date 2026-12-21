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
