# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import json
import unittest
from pathlib import Path

import torch

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _code_cells(nb_name: str) -> list[str]:
    nb = json.loads((_EXAMPLES_DIR / nb_name).read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]


class TestExampleNotebooksMath(unittest.TestCase):
    def test_all_top_level_notebooks_have_valid_python_syntax(self) -> None:
        nbs = sorted(_EXAMPLES_DIR.glob("*.ipynb"))
        self.assertGreaterEqual(len(nbs), 5)
        for nb_path in nbs:
            for idx, src in enumerate(_code_cells(nb_path.name)):
                ast.parse(src, filename=f"{nb_path.name}#cell{idx}")

    def test_2d_flow_matching_meshgrid_xy_orientation(self) -> None:
        cells = _code_cells("2d_flow_matching.ipynb")
        grid_cells = [c for c in cells if "torch.meshgrid" in c]
        self.assertEqual(len(grid_cells), 1)
        self.assertIn("indexing='xy'", grid_cells[0])

        # Verify indexing='xy' aligns imshow(origin='lower') with (x, y) coordinates:
        # row index varies y (col 1), column index varies x (col 0).
        grid_size = 5
        gx, gy = torch.meshgrid(
            torch.linspace(-5, 5, grid_size),
            torch.linspace(-5, 5, grid_size),
            indexing="xy",
        )
        pts = torch.stack([gx.flatten(), gy.flatten()], dim=1)
        # An asymmetric test function f(x, y) = x must vary across columns (axis 1), not rows!
        img = pts[:, 0].reshape(grid_size, grid_size)
        self.assertTrue(torch.allclose(img[0], torch.linspace(-5, 5, grid_size)))
        self.assertTrue(torch.allclose(img[:, 0], torch.full((grid_size,), -5.0)))

    def test_2d_discrete_elbo_stratified_grid_and_mask_exclusion(self) -> None:
        cells = _code_cells("2d_discrete_flow_matching.ipynb")
        train_cell = next(c for c in cells if "data_vocab_size = vocab_size" in c)
        self.assertIn("vocab_size += added_token", train_cell)

        elbo_cell = next(c for c in cells if "base_discretization" in c)
        self.assertIn("torch.arange(0, data_vocab_size", elbo_cell)
        self.assertIn('indexing="xy"', elbo_cell)
        self.assertIn("/ n_discretization", elbo_cell)
        self.assertIn("(1 - epsilon) / (n_discretization * n_samples)", elbo_cell)
        self.assertIn('logits[..., mask_token] = float("-inf")', elbo_cell)
        # Verify base_discretization is never overwritten in-place across n_samples iterations.
        self.assertNotIn(
            "base_discretization =", elbo_cell.split("with torch.no_grad():")[1]
        )

        wrap_cell = next(c for c in cells if "class WrappedModel" in c)
        self.assertIn('logits[..., mask_token] = float("-inf")', wrap_cell)

        plot_cell = next(c for c in cells if "estimated_probability.reshape(" in c)
        self.assertIn("reshape(data_vocab_size, data_vocab_size)", plot_cell)

        # Verify stratified sampling stays strictly uniform on [0, 1 - eps) over repeated iterations!
        n_disc = 64
        eps = 1e-3
        base = torch.linspace(0, 1, n_disc + 1)[:-1].view(-1, 1)
        gen = torch.Generator().manual_seed(0)
        means = []
        for _ in range(20):
            u = torch.rand((1, 256), generator=gen) / n_disc
            t_grid = (base + u) * (1.0 - eps)
            self.assertTrue((t_grid >= 0.0).all() and (t_grid < 1.0 - eps).all())
            means.append(t_grid.mean().item())
        # Unbiased mean of Uniform[0, 1 - eps) is (1 - eps) / 2 = 0.4995;
        # the old mutating loop drifted down toward 0.495+ on repeated multiplications by (1 - eps).
        self.assertAlmostEqual(sum(means) / len(means), 0.5 * (1.0 - eps), delta=1e-3)

    def test_sampling_cells_use_no_grad_and_nonneg_categorical_probs(self) -> None:
        sf_sample_cells = [
            c
            for c in _code_cells("standalone_flow_matching.ipynb")
            if "flow.step(" in c
        ]
        self.assertEqual(len(sf_sample_cells), 2)
        for cell in sf_sample_cells:
            self.assertIn("with torch.no_grad():", cell)

        sd_sample_cells = [
            c
            for c in _code_cells("standalone_discrete_flow_matching.ipynb")
            if "Categorical(" in c
        ]
        self.assertEqual(len(sd_sample_cells), 1)
        self.assertIn("with torch.no_grad():", sd_sample_cells[0])
        self.assertIn(".clamp_min(0.0)", sd_sample_cells[0])

        cnf_sample_cells = [
            c
            for c in _code_cells("2d_cnf_maximum_likelihood.ipynb")
            if "solver.sample(" in c
        ]
        self.assertEqual(len(cnf_sample_cells), 2)
        for cell in cnf_sample_cells:
            self.assertIn("with torch.no_grad():", cell)


if __name__ == "__main__":
    unittest.main()
