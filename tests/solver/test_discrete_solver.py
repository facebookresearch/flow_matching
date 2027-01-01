# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import flow_matching.solver.discrete_solver as discrete_solver_mod
import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver


class DummyModel(torch.nn.Module):
    def forward(self, x, t, **extras):
        return torch.stack(
            [torch.zeros_like(x), torch.zeros_like(x), torch.ones_like(x)], dim=-1
        )


class TestMixtureDiscreteEulerSolver(unittest.TestCase):
    def setUp(self):
        rng_ctx = torch.random.fork_rng(devices=[])
        rng_ctx.__enter__()
        self.addCleanup(rng_ctx.__exit__, None, None, None)
        torch.default_generator.manual_seed(1004)
        self.model = DummyModel()
        self.path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=1.0))
        self.vocabulary_size = 3
        self.source_distribution_p = torch.tensor([0.5, 0.5, 0.0])

    def test_init(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        self.assertEqual(solver.model, self.model)
        self.assertEqual(solver.path, self.path)
        self.assertEqual(solver.vocabulary_size, self.vocabulary_size)
        self.assertTrue(
            torch.allclose(solver.source_distribution_p, self.source_distribution_p)
        )

    def test_sample(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        x_init = torch.tensor([[0]])
        step_size = 0.1
        time_grid = torch.tensor([0.0, 1.0])
        result = solver.sample(x_init, step_size, time_grid=time_grid)
        self.assertEqual(result, torch.ones_like(result) * 2)

    def test_sample_with_sym_term(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        x_init = torch.tensor([[0]])
        step_size = 0.1
        time_grid = torch.tensor([0.0, 1.0])
        div_free = 1.0
        result = solver.sample(
            x_init, step_size, time_grid=time_grid, div_free=div_free
        )
        self.assertIsInstance(result, torch.Tensor)
        result = solver.sample(
            x_init, step_size, time_grid=time_grid, div_free=lambda t: 1.0
        )
        self.assertIsInstance(result, torch.Tensor)

    @unittest.skipUnless(
        discrete_solver_mod.TQDM_AVAILABLE, "Requires optional tqdm dependency"
    )
    def test_sample_with_sym_term_verbose(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        x_init = torch.tensor([[0]])
        step_size = 0.1
        time_grid = torch.tensor([0.0, 1.0])
        result = solver.sample(
            x_init, step_size, time_grid=time_grid, div_free=1.0, verbose=True
        )
        self.assertIsInstance(result, torch.Tensor)
        result = solver.sample(
            x_init, step_size, time_grid=time_grid, div_free=lambda t: 1.0, verbose=True
        )
        self.assertIsInstance(result, torch.Tensor)

    def test_init_p_none(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
        )
        self.assertIsNone(solver.source_distribution_p)

    def test_sample_time_grid(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        x_init = torch.tensor([0])
        time_grid = torch.linspace(0.0, 1.0, steps=11)
        result = solver.sample(
            x_init, step_size=None, time_grid=time_grid, return_intermediates=True
        )
        self.assertEqual(result[-1], torch.ones_like(result[-1]) * 2)
        self.assertEqual(result.shape, (11, 1))

    def test_sample_return_intermediate(self):
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=self.path,
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=self.source_distribution_p,
        )
        x_init = torch.tensor([0])
        time_grid = torch.linspace(0.0, 1.0, steps=3)
        result = solver.sample(
            x_init, step_size=0.1, time_grid=time_grid, return_intermediates=True
        )
        self.assertEqual(result[-1], torch.ones_like(result[-1]) * 2)
        self.assertEqual(result.shape, (3, 1))

    def test_entrance_law(self) -> None:
        dense_p = torch.tensor([0.2, 0.3, 0.5])
        mask_p = torch.tensor([1.0, 0.0, 0.0])
        target = torch.tensor([0.0, 0.0, 1.0])
        N = 20000
        time_grid = torch.tensor([0.0, 0.3, 1.0])
        configs = [
            ("dense_linear_scalar", dense_p, 1.0, 1.0),
            ("mask_poly_scalar", mask_p, 2.0, 1.0),
            ("dense_cubic_smooth", dense_p, 3.0, None),
        ]
        for name, p, n, c in configs:
            with self.subTest(name=name):
                div_free = (lambda t: 1.0 + t) if c is None else c
                solver = MixtureDiscreteEulerSolver(
                    model=self.model,
                    path=MixtureDiscreteProbPath(
                        scheduler=PolynomialConvexScheduler(n=n)
                    ),
                    vocabulary_size=self.vocabulary_size,
                    source_distribution_p=p,
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(2024)
                    x_init = (
                        torch.multinomial(p, N * 2, replacement=True)
                        .reshape(N, 2)
                        .long()
                    )
                    result = solver.sample(
                        x_init,
                        step_size=None,
                        time_grid=time_grid,
                        return_intermediates=True,
                        div_free=div_free,
                        dtype_categorical=torch.float32,
                    )
                first = result[1]
                k_next = 0.3**n
                expected = (1.0 - k_next) * p + k_next * target
                flat = first.reshape(-1)
                counts = torch.bincount(flat, minlength=self.vocabulary_size).float()
                probs = counts / flat.numel()
                for i in range(self.vocabulary_size):
                    pp = expected[i].item()
                    sigma = (pp * (1.0 - pp) / flat.numel()) ** 0.5
                    self.assertLessEqual(abs(probs[i].item() - pp), 5.0 * sigma + 1e-12)
                joint = ((first[:, 0] == 2) & (first[:, 1] == 2)).float().mean().item()
                joint_expected = expected[2].item() ** 2
                sigma_j = (joint_expected * (1.0 - joint_expected) / N) ** 0.5
                self.assertLessEqual(abs(joint - joint_expected), 5.0 * sigma_j + 1e-12)

    def test_entrance_law_duplicate_zero_grid_empty_batch_and_cuda_source_p(
        self,
    ) -> None:
        source_p = torch.tensor([0.2, 0.3, 0.5])
        solver = MixtureDiscreteEulerSolver(
            model=self.model,
            path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=1.0)),
            vocabulary_size=self.vocabulary_size,
            source_distribution_p=source_p,
        )
        # Duplicate t=0.0 step (h == 0) must keep x_t unchanged without dividing by k_t=0.
        x_init = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(2025)
            traj = solver.sample(
                x_init,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.0, 0.3, 1.0]),
                return_intermediates=True,
                div_free=1.0,
            )
        self.assertEqual(traj.shape, (4, 2, 2))
        torch.testing.assert_close(traj[0], x_init, rtol=0, atol=0)
        torch.testing.assert_close(traj[1], x_init, rtol=0, atol=0)

        # Empty batch (0, 2) must not crash torch.multinomial.
        empty = torch.empty(0, 2, dtype=torch.long)
        out_empty = solver.sample(
            empty,
            step_size=None,
            time_grid=torch.tensor([0.0, 0.3, 1.0]),
            return_intermediates=True,
            div_free=1.0,
        )
        self.assertEqual(out_empty.shape, (3, 0, 2))

        # CPU source_distribution_p must work across step 0 AND step 1+ on CUDA.
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(2026)
                x_cuda = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device="cuda")
                out_cuda = solver.sample(
                    x_cuda,
                    step_size=0.25,
                    time_grid=torch.tensor([0.0, 0.5, 1.0]),
                    return_intermediates=True,
                    div_free=1.0,
                )
            self.assertEqual(out_cuda.device.type, "cuda")
            self.assertEqual(out_cuda.shape, (3, 2, 2))

    def test_solver_tests_pass_without_optional_tqdm_installed(self):
        # Verify in an isolated subprocess with tqdm hidden that non-verbose solver
        # tests pass and all three verbose tqdm tests skip cleanly rather than failing.
        repo_root = str(pathlib.Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as tmpdir:
            (pathlib.Path(tmpdir) / "sitecustomize.py").write_text(
                'import sys\nsys.modules["tqdm"] = None\n',
                encoding="utf-8",
            )
            env = dict(os.environ)
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{tmpdir}{os.pathsep}{repo_root}" + (
                f"{os.pathsep}{prev_pp}" if prev_pp else ""
            )
            targets = [
                "tests.solver.test_discrete_solver.TestMixtureDiscreteEulerSolver.test_sample_with_sym_term",
                "tests.solver.test_discrete_solver.TestMixtureDiscreteEulerSolver.test_sample_with_sym_term_verbose",
                "tests.solver.test_riemannian_ode_solver.TestRiemannianODESolver.test_sample_euler_verbose",
                "tests.solver.test_riemannian_duplicate_grid.TestRiemannianDuplicateTimeGrid.test_nontrainable_repeated_terminal_time_avoids_singular_endpoint_call",
                "tests.solver.test_riemannian_duplicate_grid.TestRiemannianDuplicateTimeGrid.test_verbose_tqdm_bar_reaches_total_with_return_intermediates",
            ]
            probe = "\n".join(
                [
                    "import unittest",
                    f"s = unittest.defaultTestLoader.loadTestsFromNames({targets!r})",
                    "r = unittest.TextTestRunner(verbosity=2).run(s)",
                    "if not r.wasSuccessful():",
                    "    raise SystemExit(f'Failed: {r.failures} {r.errors}')",
                    "if len(r.skipped) != 3:",
                    "    raise SystemExit(f'Expected 3 skips, got {r.skipped}')",
                    "if r.testsRun != 5:",
                    "    raise SystemExit(f'Expected 5 tests, got {r.testsRun}')",
                ]
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"No-tqdm subprocess check failed:\n{proc.stdout}\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
