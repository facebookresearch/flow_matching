# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import pathlib
import subprocess
import sys
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestNoRuntimeAsserts(unittest.TestCase):
    def test_core_library_uses_explicit_raises_not_bare_asserts(self) -> None:
        """Runtime validation in flow_matching/ must survive python -O."""
        offenders = []
        for path in sorted((_REPO_ROOT / "flow_matching").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}")
        self.assertEqual(
            offenders,
            [],
            f"Bare assert statements are stripped under python -O: {offenders}",
        )

    def test_core_validation_checks_still_fire_under_python_O(self) -> None:
        """Verify validation guards raise even in optimized mode (python -O)."""
        script = "\n".join(
            [
                "import torch",
                "from flow_matching.loss import ConditionalFlowMatchingLoss",
                "from flow_matching.path import AffineProbPath, MixtureDiscreteProbPath, sinkhorn_plan",
                "from flow_matching.path.scheduler import CondOTScheduler, CosineScheduler, PolynomialConvexScheduler, edm_time_grid",
                "from flow_matching.solver import MixtureDiscreteEulerSolver, RiemannianODESolver, SDESolver",
                "from flow_matching.utils import CFGModelWrapper, ModelWrapper, expand_tensor_like, unsqueeze_to_match",
                "from flow_matching.utils.manifolds import PoincareBall, ProductManifold, Sphere",
                "assert not __debug__  # stripped under -O",
                "def must_raise(fn, exc_type=AssertionError):",
                "    try:",
                "        fn()",
                "    except exc_type:",
                "        return",
                "    raise RuntimeError(f'Expected {exc_type.__name__} from {fn}')",
                "must_raise(lambda: PolynomialConvexScheduler(n=0))",
                "must_raise(lambda: MixtureDiscreteProbPath(CosineScheduler()))",
                "must_raise(lambda: AffineProbPath(CondOTScheduler()).assert_sample_shape(torch.zeros(2, 2), torch.zeros(2, 2), torch.zeros(2, 1)))",
                "must_raise(lambda: unsqueeze_to_match(torch.zeros(2), torch.zeros(2, 2), how='middle'))",
                "must_raise(lambda: expand_tensor_like(torch.zeros(2, 1), torch.zeros(2, 3)))",
                "class M(ModelWrapper):",
                "    def forward(self, x, t, **e): return torch.zeros_like(x)",
                "must_raise(lambda: RiemannianODESolver(Sphere(), M(torch.nn.Identity())).sample(torch.tensor([[1.,0.,0.]]), step_size=0.1, method='bad'))",
                "must_raise(lambda: MixtureDiscreteEulerSolver(M(torch.nn.Identity()), MixtureDiscreteProbPath(CondOTScheduler()), vocabulary_size=3, source_distribution_p=torch.ones(2)))",
                "must_raise(lambda: ConditionalFlowMatchingLoss(prediction_type='bad'), ValueError)",
                # Each sinkhorn_plan reg below is rejected by exactly one guard
                # (reg=0.0 is rejected by both, so it pins neither under -O).
                "must_raise(lambda: sinkhorn_plan(torch.zeros(2, 3), torch.ones(2, 3), reg=float('inf')), ValueError)",
                "must_raise(lambda: sinkhorn_plan(torch.zeros(2, 3), torch.ones(2, 3), reg=1e-39), ValueError)",
                "must_raise(lambda: CFGModelWrapper(M(torch.nn.Identity()), uncond_kwargs={'x': None}), ValueError)",
                "must_raise(lambda: SDESolver(M(torch.nn.Identity()), CondOTScheduler()).sample(torch.zeros(2, 3), step_size=0.5, diffusion_coeff=-1.0), ValueError)",
                "must_raise(lambda: edm_time_grid(0), ValueError)",
                "must_raise(lambda: PoincareBall(c=0.0), ValueError)",
                "must_raise(lambda: ProductManifold(), ValueError)",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-O", "-c", script],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"python -O validation probe failed:\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
