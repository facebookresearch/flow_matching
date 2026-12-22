# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import json
import unittest
from pathlib import Path
from typing import Any, List

import numpy as np
import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from torch import nn, Tensor

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _code_cells(nb_name: str) -> List[str]:
    nb = json.loads((_EXAMPLES_DIR / nb_name).read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]


class _StubAxis:
    def __init__(self) -> None:
        self.hist_calls: List[Any] = []
        self.scatter_calls: List[Any] = []

    def hist2d(
        self, x: Any, y: Any, bins: int = 10, range: Any = None, norm: Any = None
    ) -> Any:
        if len(x) == 0:
            H = np.zeros((bins, bins), dtype=np.float64)
        else:
            H, _, _ = np.histogram2d(x, y, bins=bins, range=range)
        self.hist_calls.append({"H": H, "norm": norm})
        return (H, None, None, None)

    def scatter(self, *args: Any, **kwargs: Any) -> None:
        self.scatter_calls.append((args, kwargs))

    def set_aspect(self, *args: Any, **kwargs: Any) -> None:
        pass

    def axis(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_title(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_xlim(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_ylim(self, *args: Any, **kwargs: Any) -> None:
        pass

    def legend(self, *args: Any, **kwargs: Any) -> None:
        pass


class _StubPlt:
    def __init__(self) -> None:
        self.axes_created: List[_StubAxis] = []

    def subplots(self, nrows: int, ncols: int, **kwargs: Any) -> Any:
        axes = [_StubAxis() for _ in range(ncols)]
        self.axes_created.extend(axes)
        return (object(), axes)

    def scatter(self, *args: Any, **kwargs: Any) -> None:
        pass

    def legend(self, *args: Any, **kwargs: Any) -> None:
        pass

    def tight_layout(self) -> None:
        pass

    def show(self) -> None:
        pass


class _StubNorm:
    def __init__(self, vmin: float = 0.0, vmax: float = 1.0) -> None:
        self.vmin = vmin
        self.vmax = vmax


class _StubColors:
    Normalize = _StubNorm


class _StubCM:
    colors = _StubColors


class TestExampleNotebooksMath(unittest.TestCase):
    def test_all_top_level_notebooks_have_valid_python_syntax(self) -> None:
        nbs = sorted(_EXAMPLES_DIR.glob("*.ipynb"))
        self.assertGreaterEqual(len(nbs), 5)
        for nb_path in nbs:
            for idx, src in enumerate(_code_cells(nb_path.name)):
                ast.parse(src, filename=f"{nb_path.name}#cell{idx}")

    def test_2d_flow_matching_cell_executes_with_xy_orientation(self) -> None:
        cells = _code_cells("2d_flow_matching.ipynb")
        grid_cell = next(c for c in cells if "torch.meshgrid" in c)
        ns: dict[str, Any] = {"torch": torch, "device": "cpu"}
        exec(compile(grid_cell, "2d_flow_matching#grid", "exec"), ns)
        x_1 = ns["x_1"]
        grid_size = ns["grid_size"]
        # Asymmetric function f(x, y) = x must vary across columns (axis 1), not rows,
        # matching imshow(..., origin='lower') without 90-degree transpose!
        img = x_1[:, 0].reshape(grid_size, grid_size)
        torch.testing.assert_close(img[0], torch.linspace(-5.0, 5.0, grid_size))
        torch.testing.assert_close(img[:, 0], torch.full((grid_size,), -5.0))

    def test_2d_discrete_cells_execute_stratified_elbo_mask_exclusion_and_sparse_plot(
        self,
    ) -> None:
        cells = _code_cells("2d_discrete_flow_matching.ipynb")
        wrap_cell = next(c for c in cells if "class WrappedModel" in c)
        elbo_cell = next(c for c in cells if "n_discretization =" in c)
        plot_cell = next(c for c in cells if "sol_step = sol[idx" in c)

        # Execute the REAL Cell 17 code in mask mode on a small 4x4 grid with a recording spy!
        recorded_t: List[Tensor] = []
        recorded_x1_max: List[int] = []
        recorded_kl: List[Tensor] = []
        recorded_mask_neginf: List[bool] = []
        data_vocab = 4
        mask_tok = 4
        vocab = 5
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))

        class _SpyDenoiser(nn.Module):
            def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
                recorded_t.append(t.detach().clone())
                # Put large positive logit on mask_token so failing to mask it changes KL & softmax!
                logits = torch.zeros((*x_t.shape, vocab), dtype=torch.float32)
                logits[..., mask_tok] = 20.0
                return logits

        class _RecordingKL(MixturePathGeneralizedKL):
            def forward(
                self, logits: Tensor, x_1: Tensor, x_t: Tensor, t: Tensor
            ) -> Tensor:
                recorded_x1_max.append(int(x_1.max().item()))
                recorded_mask_neginf.append(
                    bool(torch.isneginf(logits[..., mask_tok]).all().item())
                )
                kl = super().forward(logits=logits, x_1=x_1, x_t=x_t, t=t)
                recorded_kl.append(kl.detach().sum(dim=1))
                return kl

        # 0. Execute REAL WrappedModel cell (Cell 13) in mask mode and assert exact 0 mask prob!
        from flow_matching.solver import MixtureDiscreteEulerSolver
        from flow_matching.utils import ModelWrapper

        wrap_ns: dict[str, Any] = {
            "torch": torch,
            "ModelWrapper": ModelWrapper,
            "MixtureDiscreteEulerSolver": MixtureDiscreteEulerSolver,
            "probability_denoiser": _SpyDenoiser(),
            "source_distribution": "mask",
            "mask_token": mask_tok,
            "path": path,
            "vocab_size": vocab,
        }
        exec(compile(wrap_cell, "2d_discrete#wrap", "exec"), wrap_ns)
        wrapped_probs = wrap_ns["wrapped_probability_denoiser"](
            torch.zeros((4, 2), dtype=torch.long), torch.full((4,), 0.5)
        )
        self.assertEqual(wrapped_probs[..., mask_tok].max().item(), 0.0)
        recorded_t.clear()

        # Override n_discretization/n_samples cleanly after the cell header assignments via exec wrapper.
        src_small = elbo_cell.replace(
            "n_discretization = 1024", "n_discretization = 8"
        ).replace("n_samples = 10", "n_samples = 6")

        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with torch.random.fork_rng(devices=all_cuda):
            torch.manual_seed(0)
            ns: dict[str, Any] = {
                "torch": torch,
                "path": path,
                "MixturePathGeneralizedKL": _RecordingKL,
                "probability_denoiser": _SpyDenoiser(),
                "source_distribution": "mask",
                "data_vocab_size": data_vocab,
                "vocab_size": vocab,
                "mask_token": mask_tok,
                "epsilon": 0.1,
                "device": "cpu",
            }
            exec(compile(src_small, "2d_discrete#elbo", "exec"), ns)

        # 1. Both x_1 axes exclude mask_token (max == data_vocab - 1 == 3), mask logits are -inf,
        #    and grid matches xy orientation (checked with unittest assertions so python -O enforces them)!
        self.assertEqual(max(recorded_x1_max), data_vocab - 1)
        self.assertTrue(len(recorded_mask_neginf) > 0 and all(recorded_mask_neginf))
        x1_grid = ns["x_1"]
        self.assertEqual(x1_grid.shape, (data_vocab * data_vocab, 2))
        self.assertTrue(
            torch.equal(
                x1_grid[:, 0].reshape(data_vocab, data_vocab)[0],
                torch.arange(data_vocab),
            )
        )
        # 2. Every draw across all (n_samples=6, n_discretization=8, grid=16) lands in its exact stratum!
        t_strata = torch.stack(recorded_t, dim=0).reshape(6, 8, 16)
        stratum_idx = torch.floor(t_strata / (0.9 / 8.0)).long()
        expected_strata = torch.arange(8).view(1, 8, 1).expand_as(stratum_idx)
        self.assertTrue(torch.equal(stratum_idx, expected_strata))
        # 3. estimated_elbo equals exact -mean(recorded_kl) * (1 - epsilon) and is non-zero!
        expected_elbo = -torch.stack(recorded_kl, dim=0).mean(dim=0) * 0.9
        self.assertGreater(expected_elbo.abs().max().item(), 0.1)
        torch.testing.assert_close(
            ns["estimated_elbo"], expected_elbo, rtol=1e-5, atol=1e-5
        )
        self.assertTrue(torch.isfinite(ns["estimated_probability"]).all())

        # 3. Execute REAL Cell 15 plotting code on a sparse 180-point mask checkpoint:
        # cmax must be >= 1.0 (NOT 0.0 blank panel)!
        sol_sparse = np.full((1, 1000, 2), mask_tok, dtype=np.int64)
        for k in range(180):
            sol_sparse[0, k, 0] = k % 128
            sol_sparse[0, k, 1] = k // 128
        plt_stub = _StubPlt()
        plot_ns: dict[str, Any] = {
            "torch": torch,
            "plt": plt_stub,
            "cm": _StubCM,
            "sol": torch.from_numpy(sol_sparse),
            "n_plots": 1,
            "source_distribution": "mask",
            "mask_token": mask_tok,
            "linspace_to_plot": torch.tensor([0.25]),
            "nfe": 64,
            "step_size": 1.0 / 64.0,
            "data_vocab_size": 128,
        }
        exec(compile(plot_cell, "2d_discrete#plot", "exec"), plot_ns)
        self.assertEqual(len(plt_stub.axes_created), 1)
        norm_used = plt_stub.axes_created[0].hist_calls[-1]["norm"]
        self.assertGreaterEqual(norm_used.vmax, 1.0)

    def test_sampling_cells_execute_under_no_grad(self) -> None:
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        # 1. Execute standalone_flow_matching Cell 5 with a spy asserting grad is disabled!
        sf_cells = _code_cells("standalone_flow_matching.ipynb")
        sf_uncond_cell = [c for c in sf_cells if "flow.step(" in c][0]
        sf_grad_flags: List[bool] = []

        class _SpyFlow:
            def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor) -> Tensor:
                sf_grad_flags.append(torch.is_grad_enabled())
                return x_t

        with torch.random.fork_rng(devices=all_cuda):
            torch.manual_seed(0)
            exec(
                compile(sf_uncond_cell, "standalone_fm#sample", "exec"),
                {
                    "torch": torch,
                    "flow": _SpyFlow(),
                    "plt": _StubPlt(),
                    "device": "cpu",
                },
            )
        self.assertGreater(len(sf_grad_flags), 0)
        self.assertTrue(all(not flag for flag in sf_grad_flags))

        # 2. Execute standalone_discrete_flow_matching Cell 5 with a spy asserting grad is disabled
        #    and negative rounding probs are clamped cleanly before Categorical(probs=...)!
        sd_cells = _code_cells("standalone_discrete_flow_matching.ipynb")
        sd_sample_cell = [c for c in sd_cells if "Categorical(" in c][0]
        sd_grad_flags: List[bool] = []

        class _SpyDiscreteModel:
            def __call__(self, x_t: Tensor, t: Tensor) -> Tensor:
                sd_grad_flags.append(torch.is_grad_enabled())
                # Put all mass away from x_t so h / (1 - t) > 1 on the final step makes
                # the unclamped diagonal 1 - sum(off_diag) negative unless clamped to >= 0!
                logits = torch.full((*x_t.shape, 8), 20.0, dtype=torch.float32)
                logits.scatter_(-1, x_t.unsqueeze(-1), -20.0)
                return logits

        self.assertEqual(sd_sample_cell.count("h = min(0.1, 1.0 - t)"), 1)
        sd_stress_cell = sd_sample_cell.replace("h = min(0.1, 1.0 - t)", "h = 0.6", 1)
        with torch.random.fork_rng(devices=all_cuda):
            torch.manual_seed(0)
            exec(
                compile(
                    sd_stress_cell,
                    "standalone_dfm#sample",
                    "exec",
                ),
                {
                    "torch": torch,
                    "nn": nn,
                    "model": _SpyDiscreteModel(),
                    "vocab_size": 8,
                    "plt": _StubPlt(),
                    "device": "cpu",
                },
            )
        self.assertGreater(len(sd_grad_flags), 0)
        self.assertTrue(all(not flag for flag in sd_grad_flags))

        # 3. Execute 2d_cnf_maximum_likelihood sampling Cells 14 & 16 with a spy asserting grad is disabled!
        cnf_cells = [
            c
            for c in _code_cells("2d_cnf_maximum_likelihood.ipynb")
            if "solver.sample(" in c
        ]
        self.assertEqual(len(cnf_cells), 2)
        cnf_grad_flags: List[bool] = []

        class _SpySolver:
            def sample(
                self,
                x_init: Tensor,
                return_intermediates: bool = False,
                time_grid: Any = None,
                **kwargs: Any,
            ) -> Tensor:
                cnf_grad_flags.append(torch.is_grad_enabled())
                if return_intermediates:
                    return x_init.unsqueeze(0).expand(len(time_grid), *x_init.shape)
                return x_init

        class _SpyDist:
            def sample(self, shape: Any) -> Tensor:
                return torch.zeros((*shape, 2))

        for cell in cnf_cells:
            exec(
                compile(cell, "2d_cnf#sample", "exec"),
                {
                    "torch": torch,
                    "solver": _SpySolver(),
                    "p_init": _SpyDist(),
                    "get_data_batch": lambda n, device="cpu": torch.zeros(
                        (n, 2), device=device
                    ),
                    "plt": _StubPlt(),
                    "device": "cpu",
                },
            )
        self.assertEqual(len(cnf_grad_flags), 2)
        self.assertTrue(all(not flag for flag in cnf_grad_flags))


if __name__ == "__main__":
    unittest.main()
