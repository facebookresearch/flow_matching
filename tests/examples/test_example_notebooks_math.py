# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import json
import math
import numbers
import re
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from flow_matching.loss import ConditionalFlowMatchingLoss, MixturePathGeneralizedKL
from flow_matching.path import (
    AffineProbPath,
    MixtureDiscreteProbPath,
    sample_ot_coupling,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    PolynomialConvexScheduler,
    sample_u_shaped,
    SchedulerOutput,
    ScheduleTransformedModel,
)
from flow_matching.solver import ODESolver
from flow_matching.solver.utils import get_nearest_times
from flow_matching.utils import categorical, ModelWrapper
from torch import nn, Tensor

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _code_cells(nb_name: str) -> List[str]:
    nb = json.loads((_EXAMPLES_DIR / nb_name).read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]


class _StubLine:
    def get_color(self) -> str:
        return "tab:blue"


class _StubAxis:
    def __init__(self) -> None:
        self.hist_calls: List[Any] = []
        self.scatter_calls: List[Any] = []
        self.titles: List[str] = []
        self.ylabels: List[str] = []

    def hist2d(
        self, x: Any, y: Any, bins: int = 10, range: Any = None, norm: Any = None
    ) -> Any:
        if len(x) == 0:
            H = np.zeros((bins, bins), dtype=np.float64)
        else:
            H, _, _ = np.histogram2d(x, y, bins=bins, range=range)
        self.hist_calls.append({"H": H, "norm": norm})
        return (H, None, None, None)

    def plot(self, *args: Any, **kwargs: Any) -> List[_StubLine]:
        return [_StubLine()]

    def scatter(self, *args: Any, **kwargs: Any) -> None:
        self.scatter_calls.append((args, kwargs))

    def set_aspect(self, *args: Any, **kwargs: Any) -> None:
        pass

    def axis(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_title(self, title: str, *args: Any, **kwargs: Any) -> None:
        self.titles.append(title)

    def set_ylabel(self, label: str, *args: Any, **kwargs: Any) -> None:
        self.ylabels.append(label)

    def set_xlim(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_ylim(self, *args: Any, **kwargs: Any) -> None:
        pass

    def legend(self, *args: Any, **kwargs: Any) -> None:
        pass


class _StubPlt:
    def __init__(self) -> None:
        self.axes_created: List[_StubAxis] = []
        self.axes_grids: List[Any] = []

    def subplots(self, nrows: int, ncols: int, **kwargs: Any) -> Any:
        if nrows == 1:
            axes = [_StubAxis() for _ in range(ncols)]
            self.axes_created.extend(axes)
            return (object(), axes)
        grid = np.empty((nrows, ncols), dtype=object)
        for r in range(nrows):
            for c in range(ncols):
                ax = _StubAxis()
                grid[r, c] = ax
                self.axes_created.append(ax)
        self.axes_grids.append(grid)
        return (object(), grid)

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

    def test_2d_rectified_flows_helpers_and_metrics(self) -> None:
        cells = _code_cells("2d_rectified_flows.ipynb")
        data_cell = next(c for c in cells if "def sample_checkerboard(" in c)
        model_cell = next(c for c in cells if "class WrappedModel(" in c)
        fm_cell = next(c for c in cells if "def independent_pairs(" in c)
        solve_cell = next(c for c in cells if "def solve(" in c)
        reflow_cell = next(c for c in cells if "def coupled_pairs(" in c)
        eval_cell = next(c for c in cells if "def support_accuracy(" in c)
        chord_cell = next(c for c in cells if "chord =" in c)

        def _exec_defs(
            src: str, ns: Dict[str, Any], names: Sequence[str], tag: str
        ) -> None:
            tree = ast.parse(src, filename=tag)
            wanted = set(names)
            kept: List[ast.stmt] = [
                node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in wanted
            ]
            self.assertEqual(
                {
                    n.name
                    for n in kept
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                },
                wanted,
            )
            mod = ast.Module(body=kept, type_ignores=[])
            exec(compile(mod, tag, "exec"), ns)

        ns: Dict[str, Any] = {
            "torch": torch,
            "nn": nn,
            "Tensor": Tensor,
            "ModelWrapper": ModelWrapper,
            "ODESolver": ODESolver,
            "AffineProbPath": AffineProbPath,
            "CondOTScheduler": CondOTScheduler,
            "ConditionalFlowMatchingLoss": ConditionalFlowMatchingLoss,
            "sample_u_shaped": sample_u_shaped,
            "device": "cpu",
        }
        _exec_defs(data_cell, ns, ("sample_checkerboard",), "2d_rf#data")
        model_cell_small = (
            model_cell.replace("batch_size = 2048", "batch_size = 64")
            .replace("iterations = 6000", "iterations = 40")
            .replace("hidden_dim = 512", "hidden_dim = 32")
        )
        self.assertIn("batch_size = 64", model_cell_small)
        self.assertIn("iterations = 40", model_cell_small)
        self.assertIn("hidden_dim = 32", model_cell_small)
        exec(compile(model_cell_small, "2d_rf#model", "exec"), ns)
        _exec_defs(solve_cell, ns, ("solve",), "2d_rf#solve_def")
        _exec_defs(eval_cell, ns, ("support_accuracy", "cell_tv"), "2d_rf#eval_defs")

        sample_checkerboard = ns["sample_checkerboard"]
        MLP = ns["MLP"]
        WrappedModel = ns["WrappedModel"]
        train = ns["train"]
        solve = ns["solve"]
        support_accuracy = ns["support_accuracy"]
        cell_tv = ns["cell_tv"]

        # 1. sample_checkerboard: shapes, finiteness, strict half-open [-2, 2)^2 parity, support == 1.0.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            pts_scaled = sample_checkerboard(2048, "cpu")
        self.assertEqual(tuple(pts_scaled.shape), (2048, 2))
        self.assertTrue(bool(torch.isfinite(pts_scaled).all()))
        raw = pts_scaled * 0.45
        self.assertTrue(bool(((raw >= -2.0) & (raw < 2.0)).all()))
        self.assertTrue(
            bool(
                (
                    (
                        (torch.floor(raw[:, 0]).long() + torch.floor(raw[:, 1]).long())
                        % 2
                    )
                    == 0
                ).all()
            )
        )
        self.assertEqual(support_accuracy(pts_scaled), 1.0)

        # 2. support_accuracy strict half-open upper boundary (< 2 on both axes).
        upper_edge = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]) / 0.45
        lower_edge = torch.tensor([[-2.0, -2.0], [-2.0, 0.0], [0.0, -2.0]]) / 0.45
        off_parity = torch.tensor([[-1.5, -0.5], [0.5, 1.5]]) / 0.45
        far_out = torch.tensor([[-2.5, 0.0], [0.0, 2.5]]) / 0.45
        self.assertEqual(support_accuracy(upper_edge), 0.0)
        self.assertEqual(support_accuracy(lower_edge), 1.0)
        self.assertEqual(support_accuracy(off_parity), 0.0)
        self.assertEqual(support_accuracy(far_out), 0.0)

        # 3. cell_tv independent 17-bin histogram oracle.
        cell_00 = torch.tensor([[-1.5, -1.5], [-1.2, -1.8]]) / 0.45
        cell_02 = torch.tensor([[-1.5, 0.5], [-1.2, 0.8]]) / 0.45
        self.assertAlmostEqual(cell_tv(cell_00, cell_00), 0.0, places=7)
        self.assertAlmostEqual(cell_tv(cell_00, cell_02), 1.0, places=7)
        self.assertAlmostEqual(cell_tv(upper_edge, cell_00), 1.0, places=7)
        self.assertAlmostEqual(cell_tv(upper_edge, far_out), 0.0, places=7)
        half_mix = torch.cat([cell_00[:1], upper_edge[:1]], dim=0)
        self.assertAlmostEqual(cell_tv(half_mix, cell_00), 0.5, places=7)

        # 4. solve: no_grad, midpoint vs euler distinction, exact NFE call counts.
        class _CountingVel(nn.Module):
            def __init__(self, quad: bool) -> None:
                super().__init__()
                self.quad = quad
                self.calls = 0
                self.grad_flags: List[bool] = []

            def reset(self) -> None:
                self.calls = 0
                self.grad_flags.clear()

            def forward(self, x: Tensor, t: Tensor) -> Tensor:
                self.calls += 1
                self.grad_flags.append(torch.is_grad_enabled())
                if self.quad:
                    v_x = torch.ones_like(x[:, :1])
                    v_y = (2.0 * t).reshape(-1, 1).expand_as(x[:, 1:])
                    return torch.cat([v_x, v_y], dim=-1)
                return torch.tensor(
                    [1.0, -2.0], dtype=x.dtype, device=x.device
                ).expand_as(x)

        const_vel = _CountingVel(quad=False)
        quad_vel = _CountingVel(quad=True)
        solver_lin = ODESolver(velocity_model=WrappedModel(const_vel))
        solver_quad = ODESolver(velocity_model=WrappedModel(quad_vel))
        x0 = torch.tensor([[0.5, -1.0], [-0.25, 0.75]], dtype=torch.float32)

        traj_mid = solve(solver_quad, x0, 8, "midpoint", return_intermediates=True)
        self.assertEqual(tuple(traj_mid.shape), (9, 2, 2))
        self.assertEqual(quad_vel.calls, 16)
        self.assertTrue(all(not f for f in quad_vel.grad_flags))
        torch.testing.assert_close(
            traj_mid[-1], x0 + torch.tensor([[1.0, 1.0]]), rtol=0.0, atol=1e-6
        )

        quad_vel.reset()
        end_euler = solve(solver_quad, x0, 8, "euler", return_intermediates=False)
        self.assertEqual(quad_vel.calls, 8)
        self.assertTrue(all(not f for f in quad_vel.grad_flags))
        torch.testing.assert_close(
            end_euler, x0 + torch.tensor([[1.0, 1.0 - 1.0 / 8.0]]), rtol=0.0, atol=1e-6
        )

        # 5. REAL Cell 5 train() + MLP: distinct per-example displacements kill rolled/averaged dx_t.
        seen_pairs: List[Tuple[Tensor, Tensor]] = []
        seen_inputs: List[Tuple[Tensor, Tensor]] = []

        def _nonconst_disp_pairs(n: int) -> Tuple[Tensor, Tensor]:
            # Two opposite clusters: z0 near +4 -> disp = (+3, -2); z0 near -4 -> disp = (-3, +2).
            # Mean displacement across batch is 0, so averaging or rolling dx_t fails cleanly!
            signs = torch.where(
                (torch.arange(n) % 2 == 0).unsqueeze(1),
                torch.ones(n, 1),
                -torch.ones(n, 1),
            )
            z0 = signs * torch.tensor([[4.0, -4.0]]) + 0.1 * torch.randn(n, 2)
            disp = signs * torch.tensor([[3.0, -2.0]])
            z1 = z0 + disp
            seen_pairs.append((z0.clone(), z1.clone()))
            return z0, z1

        class _SpyMLP(nn.Module):
            def __init__(self, hidden_dim: int) -> None:
                super().__init__()
                self._inner: nn.Module = MLP(hidden_dim=hidden_dim)

            def forward(self, x: Tensor, t: Tensor) -> Tensor:
                seen_inputs.append((x.detach().clone(), t.detach().clone()))
                return self._inner(x, t)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            probe_model = _SpyMLP(hidden_dim=32)
            trained_model = train(probe_model, _nonconst_disp_pairs, "Probe")
        self.assertFalse(trained_model.training)
        self.assertEqual(len(seen_pairs), 40)
        self.assertEqual(len(seen_inputs), 40)
        z0_0, z1_0 = seen_pairs[0]
        xt_0, t_0 = seen_inputs[0]
        torch.testing.assert_close(
            xt_0,
            (1.0 - t_0[:, None]) * z0_0 + t_0[:, None] * z1_0,
            rtol=0.0,
            atol=1e-5,
        )
        with torch.no_grad():
            pred_pos = trained_model(
                torch.tensor([[5.5, -5.0]]).expand(8, 2), torch.full((8,), 0.5)
            ).mean(dim=0)
            pred_neg = trained_model(
                torch.tensor([[-5.5, 5.0]]).expand(8, 2), torch.full((8,), 0.5)
            ).mean(dim=0)
        torch.testing.assert_close(
            pred_pos, torch.tensor([3.0, -2.0]), rtol=0.0, atol=0.6
        )
        torch.testing.assert_close(
            pred_neg, torch.tensor([-3.0, 2.0]), rtol=0.0, atol=0.6
        )

        # 6. REAL Cell 7 independent_pairs & FM wiring (actually runs 2 steps via train's __globals__).
        ns["iterations"] = 2
        fm_train_calls: List[Tuple[nn.Module, Any, str]] = []
        fm_pair_steps: List[int] = []

        def _spy_fm_train(
            model: nn.Module, pair_fn: Any, label: str, **kwargs: Any
        ) -> nn.Module:
            def _wrapped_pairs(n: int) -> Tuple[Tensor, Tensor]:
                fm_pair_steps.append(n)
                return pair_fn(n)

            out = train(model, _wrapped_pairs, label, **kwargs)
            fm_train_calls.append((out, pair_fn, label))
            return out

        fm_ns: Dict[str, Any] = dict(ns)
        fm_ns["train"] = _spy_fm_train
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            exec(compile(fm_cell, "2d_rf#fm", "exec"), fm_ns)
            ind_x0, ind_x1 = fm_ns["independent_pairs"](256)
        self.assertEqual(len(fm_train_calls), 1)
        self.assertEqual(len(fm_pair_steps), 2)
        self.assertIs(fm_ns["solver_fm"].velocity_model.model, fm_ns["model_fm"])
        self.assertIs(fm_train_calls[0][0], fm_ns["model_fm"])
        self.assertEqual(tuple(ind_x0.shape), (256, 2))
        self.assertEqual(tuple(ind_x1.shape), (256, 2))
        self.assertEqual(support_accuracy(ind_x1), 1.0)
        self.assertLess(support_accuracy(ind_x0), 0.75)
        self.assertFalse(fm_ns["model_fm"].training)

        # 7. REAL Cell 9 teacher pair generation (kills fresh-x_0 & Euler teacher mutants).
        quad_vel.reset()
        pair_cell_small = (
            solve_cell.replace("n_pairs = 16384", "n_pairs = 32")
            .replace("teacher_steps = 128", "teacher_steps = 4")
            .replace("noise_pairs.split(2048)", "noise_pairs.split(16)")
        )
        self.assertIn("n_pairs = 32", pair_cell_small)
        self.assertIn("teacher_steps = 4", pair_cell_small)
        self.assertIn("noise_pairs.split(16)", pair_cell_small)
        pair_ns: Dict[str, Any] = {
            "torch": torch,
            "device": "cpu",
            "solver_fm": solver_quad,
        }
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(23)
            exec(compile(pair_cell_small, "2d_rf#pairs", "exec"), pair_ns)
        noise_pairs = pair_ns["noise_pairs"]
        data_pairs = pair_ns["data_pairs"]
        self.assertEqual(tuple(noise_pairs.shape), (32, 2))
        self.assertEqual(tuple(data_pairs.shape), (32, 2))
        self.assertEqual(quad_vel.calls, 16)
        self.assertTrue(all(not f for f in quad_vel.grad_flags))
        torch.testing.assert_close(
            data_pairs,
            noise_pairs + torch.tensor([[1.0, 1.0]]),
            rtol=0.0,
            atol=1e-6,
        )

        # 8. REAL Cell 11 coupled_pairs & Reflow wiring:
        #    Spy on train() and actual training pairs with per-example non-constant coupling
        #    data_pairs = 2 * noise_pairs + [1, -0.5] -> kills skipping Reflow training,
        #    drawing independent endpoints, rolling indices, or wiring a fresh untrained MLP!
        nonconst_data_pairs = 2.0 * noise_pairs + torch.tensor([[1.0, -0.5]])
        rf_train_calls: List[Tuple[nn.Module, Any, str]] = []
        rf_seen_batches: List[Tuple[Tensor, Tensor]] = []

        rf_seen_time_fns: List[Any] = []
        rf_drawn_times: List[Tensor] = []
        rf_path_times: List[Tensor] = []

        orig_path_sample = ns["path"].sample

        def _spy_path_sample(*args: Any, **kwargs: Any) -> Any:
            t_arg = kwargs["t"] if "t" in kwargs else args[2]
            rf_path_times.append(t_arg.detach().clone())
            return orig_path_sample(*args, **kwargs)

        def _spy_rf_train(
            model: nn.Module, pair_fn: Any, label: str, **kwargs: Any
        ) -> nn.Module:
            raw_time_fn = kwargs.get("sample_time")
            rf_seen_time_fns.append(raw_time_fn)

            def _wrapped_rf_pairs(n: int) -> Tuple[Tensor, Tensor]:
                bx0, bx1 = pair_fn(n)
                rf_seen_batches.append((bx0.clone(), bx1.clone()))
                return bx0, bx1

            if callable(raw_time_fn):

                def _wrapped_time_fn(n: int) -> Tensor:
                    t_out = raw_time_fn(n)
                    rf_drawn_times.append(t_out.detach().clone())
                    return t_out

                kwargs = {**kwargs, "sample_time": _wrapped_time_fn}

            prev_sample = ns["path"].sample
            ns["path"].sample = _spy_path_sample
            try:
                out = train(model, _wrapped_rf_pairs, label, **kwargs)
            finally:
                ns["path"].sample = prev_sample
            rf_train_calls.append((out, pair_fn, label))
            return out

        reflow_ns: Dict[str, Any] = dict(ns)
        reflow_ns.update(
            {
                "train": _spy_rf_train,
                "n_pairs": 32,
                "noise_pairs": noise_pairs,
                "data_pairs": nonconst_data_pairs,
            }
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            exec(compile(reflow_cell, "2d_rf#reflow", "exec"), reflow_ns)
            cp_x0, cp_x1 = reflow_ns["coupled_pairs"](64)
        self.assertEqual(len(rf_train_calls), 1)
        self.assertEqual(len(rf_seen_batches), 2)
        self.assertTrue(callable(rf_seen_time_fns[0]))
        self.assertEqual([t.shape[0] for t in rf_drawn_times], [64, 64])
        self.assertEqual(len(rf_path_times), 2)
        for t_drawn, t_used in zip(rf_drawn_times, rf_path_times):
            self.assertTrue(torch.equal(t_drawn, t_used))
        # Arcsine Beta(1/2, 1/2) oracle: P(t < 0.1) + P(t > 0.9) = (4 / pi) asin(sqrt(0.1))
        # = 0.4097 (uniform: 0.2), and second central moment = 1/8 = 0.125 (uniform: 1/12).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            t_u = rf_seen_time_fns[0](20000)
        self.assertEqual(tuple(t_u.shape), (20000,))
        self.assertTrue(bool((t_u > 0.0).all() and (t_u < 1.0).all()))
        tail_mass = ((t_u < 0.1) | (t_u > 0.9)).double().mean().item()
        self.assertAlmostEqual(
            tail_mass, 4.0 / math.pi * math.asin(math.sqrt(0.1)), delta=0.02
        )
        second_moment = float(((t_u - 0.5) ** 2).mean().item())
        self.assertGreater(second_moment, 0.11)
        self.assertLess(second_moment, 0.14)
        self.assertIs(rf_train_calls[0][0], reflow_ns["model_reflow"])
        self.assertIs(
            reflow_ns["solver_reflow"].velocity_model.model, reflow_ns["model_reflow"]
        )
        for bx0, bx1 in rf_seen_batches:
            torch.testing.assert_close(
                bx1, 2.0 * bx0 + torch.tensor([[1.0, -0.5]]), rtol=0.0, atol=1e-6
            )
        self.assertEqual(tuple(cp_x0.shape), (64, 2))
        self.assertEqual(tuple(cp_x1.shape), (64, 2))
        torch.testing.assert_close(
            cp_x1, 2.0 * cp_x0 + torch.tensor([[1.0, -0.5]]), rtol=0.0, atol=1e-6
        )
        self.assertGreater(cp_x0.unique(dim=0).shape[0], 1)
        self.assertFalse(reflow_ns["model_reflow"].training)

        # 9. REAL Cell 13 evaluation loop (kills wrong NFE labels & midpoint-at-low-NFE).
        quad_vel.reset()
        const_vel.reset()
        eval_printed: List[str] = []
        eval_plt = _StubPlt()
        eval_teacher_steps = 8
        eval_cell_small = eval_cell.replace("50000", "128").replace(
            "eval_noise.split(2048)", "eval_noise.split(64)"
        )
        self.assertEqual(eval_cell_small.count("128"), 2)
        self.assertIn("eval_noise.split(64)", eval_cell_small)
        eval_ns: Dict[str, Any] = {
            "torch": torch,
            "Tensor": Tensor,
            "plt": eval_plt,
            "device": "cpu",
            "sample_checkerboard": sample_checkerboard,
            "solve": solve,
            "solver_fm": solver_quad,
            "solver_reflow": solver_lin,
            "teacher_steps": eval_teacher_steps,
            "print": lambda *a, **kw: eval_printed.append(" ".join(str(x) for x in a)),
        }
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            exec(compile(eval_cell_small, "2d_rf#eval_loop", "exec"), eval_ns)

        self.assertEqual(quad_vel.calls, 2 * (1 + 2 + 4 + 8 + 2 * eval_teacher_steps))
        self.assertEqual(const_vel.calls, 2 * (1 + 2 + 4 + 8 + 2 * eval_teacher_steps))
        self.assertTrue(all(not f for f in quad_vel.grad_flags))
        self.assertTrue(all(not f for f in const_vel.grad_flags))
        self.assertEqual(eval_printed[0], "Target | support accuracy: 1.000")
        grid_axes = eval_plt.axes_grids[0]
        expected_titles = [
            "NFE 1",
            "NFE 2",
            "NFE 4",
            "NFE 8",
            f"NFE {2 * eval_teacher_steps} (midpoint)",
            "Target",
        ]
        eval_noise_used = eval_ns["eval_noise"]
        for row_idx, label in enumerate(("Flow Matching", "Reflow")):
            self.assertEqual(
                [grid_axes[row_idx, c].titles[0] for c in range(6)],
                expected_titles,
            )
            self.assertEqual(grid_axes[row_idx, 0].ylabels, [label])
            row_lines = [ln for ln in eval_printed if ln.startswith(f"{label} |")]
            self.assertEqual(len(row_lines), 5)
            for col_idx, nfe in enumerate((1, 2, 4, 8)):
                self.assertIn(f"{label} | NFE {nfe} |", row_lines[col_idx])
            self.assertIn(
                f"{label} | NFE {2 * eval_teacher_steps} (midpoint) |",
                row_lines[4],
            )
        for col_idx, nfe in enumerate((1, 2, 4, 8)):
            plotted = torch.stack(grid_axes[0, col_idx].scatter_calls[0][0], dim=1)
            expected_euler = eval_noise_used + torch.tensor([[1.0, 1.0 - 1.0 / nfe]])
            torch.testing.assert_close(plotted, expected_euler, rtol=0.0, atol=1e-5)
        # Verify printed TV matches cell_tv(expected_euler_1, target) (kills TV(target, target)!).
        expected_tv_nfe1 = cell_tv(
            eval_noise_used + torch.tensor([[1.0, 0.0]]), eval_ns["target"]
        )
        self.assertGreater(expected_tv_nfe1, 0.05)
        fm_nfe1_line = next(
            ln for ln in eval_printed if ln.startswith("Flow Matching | NFE 1 |")
        )
        self.assertIn(f"cell TV: {expected_tv_nfe1:.3f}", fm_nfe1_line)
        plotted_mid = torch.stack(grid_axes[0, 4].scatter_calls[0][0], dim=1)
        torch.testing.assert_close(
            plotted_mid,
            eval_noise_used + torch.tensor([[1.0, 1.0]]),
            rtol=0.0,
            atol=1e-5,
        )

        # 10. REAL Cell 15 chord-deviation computation against closed-form oracles.
        printed_lines: List[str] = []
        plt_stub = _StubPlt()
        steps_q = 16
        chord_ns: Dict[str, Any] = {
            "torch": torch,
            "plt": plt_stub,
            "time": time,
            "device": "cpu",
            "solve": solve,
            "solver_fm": solver_quad,
            "solver_reflow": solver_lin,
            "eval_noise": torch.zeros((2, 2), dtype=torch.float32),
            "teacher_steps": steps_q,
            "start_time": time.perf_counter(),
            "print": lambda *a, **kw: printed_lines.append(" ".join(str(x) for x in a)),
        }
        exec(compile(chord_cell, "2d_rf#chord", "exec"), chord_ns)
        t_q = torch.linspace(0.0, 1.0, steps_q + 1)
        expected_quad_dev = (t_q.square() - t_q).square().mean().item()
        fm_line = next(
            line for line in printed_lines if line.startswith("Flow Matching |")
        )
        rf_line = next(line for line in printed_lines if line.startswith("Reflow |"))
        self.assertIn(f"{expected_quad_dev:.5f}", fm_line)
        self.assertIn("0.00000", rf_line)
        self.assertIn(f"{expected_quad_dev:.2e}", plt_stub.axes_created[0].titles[0])
        self.assertIn("0.00e+00", plt_stub.axes_created[1].titles[0])

    def test_2d_multimodal_helpers_model_and_sampler_edge_cases(self) -> None:
        cells = _code_cells("2d_multimodal_flow_matching.ipynb")
        imports_cell = cells[0]
        data_cell = next(c for c in cells if "def inf_train_gen_multimodal(" in c)
        model_cell = next(c for c in cells if "class TransformerModel(" in c)
        sample_cell = next(c for c in cells if "def sample_multimodal(" in c)
        metrics_cell = next(c for c in cells if "cell_size = vocab_size // 4" in c)

        # Imports cell must not suppress warnings.
        self.assertNotIn("filterwarnings", imports_cell)

        ns: Dict[str, Any] = {
            "nullcontext": nullcontext,
            "math": math,
            "numbers": numbers,
            "Any": Any,
            "Dict": Dict,
            "List": List,
            "Optional": Optional,
            "Sequence": Sequence,
            "Tuple": Tuple,
            "torch": torch,
            "nn": nn,
            "Tensor": Tensor,
            "MixtureDiscreteProbPath": MixtureDiscreteProbPath,
            "get_nearest_times": get_nearest_times,
            "categorical": categorical,
            "tqdm": lambda *a, **kw: nullcontext(),
        }
        exec(compile(data_cell, "2d_mm#data", "exec"), ns)
        exec(compile(model_cell, "2d_mm#model", "exec"), ns)
        exec(compile(sample_cell, "2d_mm#sample", "exec"), ns)

        inf_train_gen_multimodal = ns["inf_train_gen_multimodal"]
        SharedTransformer = ns["SharedTransformer"]
        TransformerModel = ns["TransformerModel"]
        sample_multimodal = ns["sample_multimodal"]

        # 1. inf_train_gen_multimodal: validation, dtypes, shapes, and 100% cross-modal cell coupling.
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            inf_train_gen_multimodal(n_grid_points=10, batch_size=4)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            x_disc, x_cont = inf_train_gen_multimodal(
                n_grid_points=64, batch_size=512, device="cpu"
            )
        self.assertEqual(tuple(x_disc.shape), (512, 2))
        self.assertEqual(x_disc.dtype, torch.long)
        self.assertEqual(tuple(x_cont.shape), (512, 2))
        self.assertEqual(x_cont.dtype, torch.float32)
        self.assertTrue(bool(((x_disc >= 0) & (x_disc < 64)).all()))
        disc_cells = x_disc // 16
        cont_cells = torch.floor(x_cont * 0.45 + 2.0).long()
        self.assertTrue(torch.equal(disc_cells, cont_cells))
        self.assertTrue(bool((((disc_cells[:, 0] + disc_cells[:, 1]) % 2) == 0).all()))

        # 2. TransformerModel: config validation, shapes, finiteness, and autograd flow.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(11)
            trunk = SharedTransformer(
                hidden_dim=16, nhead=2, num_layers=1, dim_feedforward=32
            )
            with self.assertRaisesRegex(ValueError, "Unknown modality type"):
                TransformerModel(
                    trunk, [{"type": "audio", "length": 1}], time_dim=1, hidden_dim=16
                )
            cfg = [
                {"type": "discrete", "vocab_size": 16, "length": 2},
                {"type": "continuous", "input_dim": 2, "length": 1},
            ]
            mm_model = TransformerModel(trunk, cfg, time_dim=1, hidden_dim=16)
            xd_in = torch.randint(0, 16, (4, 2))
            xc_in = torch.randn(4, 2, requires_grad=True)
            t_in = torch.full((4,), 0.5)
            logits_d, vel_c = mm_model([xd_in, xc_in], [t_in, t_in])
        self.assertEqual(tuple(logits_d.shape), (4, 2, 16))
        self.assertEqual(tuple(vel_c.shape), (4, 2))
        self.assertTrue(bool(torch.isfinite(logits_d).all()))
        self.assertTrue(bool(torch.isfinite(vel_c).all()))
        (logits_d.sum() + vel_c.sum()).backward()
        grad_c = xc_in.grad
        self.assertIsNotNone(grad_c)
        if grad_c is not None:
            self.assertTrue(bool(torch.isfinite(grad_c).all()))

        # 3. sample_multimodal: deterministic velocity + peaked discrete posterior spy.
        call_count = 0

        class _PeakedModel(nn.Module):
            def __init__(self, target_tok: int = 3, vocab: int = 8) -> None:
                super().__init__()
                self.target_tok = target_tok
                self.vocab = vocab

            def forward(
                self, xs: Sequence[Tensor], ts: Sequence[Tensor]
            ) -> List[Tensor]:
                nonlocal call_count
                call_count += 1
                xd, xc = xs
                logits = torch.full(
                    (*xd.shape, self.vocab),
                    -50.0,
                    dtype=torch.float32,
                    device=xd.device,
                )
                logits[..., self.target_tok] = 50.0
                vel = torch.tensor(
                    [1.0, -0.5], dtype=xc.dtype, device=xc.device
                ).expand_as(xc)
                return [logits, vel]

        spy_model = _PeakedModel(target_tok=3, vocab=8)
        quad_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
        xd_zero = torch.zeros((4, 2), dtype=torch.long)
        xc_zero = torch.zeros((4, 2), dtype=torch.float32)

        # 3a. Validation guards (incl. decreasing time_grid for BOTH step_size=None and != None).
        with self.assertRaisesRegex(ValueError, "same batch size"):
            sample_multimodal(spy_model, xd_zero, xc_zero[:2], quad_path, step_size=0.5)
        for ss in (None, 0.1):
            with self.assertRaisesRegex(ValueError, "nondecreasing"):
                sample_multimodal(
                    spy_model,
                    xd_zero,
                    xc_zero,
                    quad_path,
                    step_size=ss,
                    time_grid=torch.tensor([0.0, 0.4, 0.2, 1.0]),
                )
        with self.assertRaises(TypeError):
            sample_multimodal(spy_model, xd_zero, xc_zero, quad_path, step_size=True)
        for bad_ss in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sample_multimodal(
                    spy_model, xd_zero, xc_zero, quad_path, step_size=bad_ss
                )
        with self.assertRaisesRegex(ValueError, "at least step_size"):
            sample_multimodal(
                spy_model,
                xd_zero,
                xc_zero,
                quad_path,
                step_size=0.5,
                time_grid=torch.tensor([0.0, 0.2]),
            )

        # 3b. step_size=None with repeated terminal endpoint + return_intermediates=True.
        call_count = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(19)
            d_traj, c_traj = sample_multimodal(
                spy_model,
                xd_zero,
                xc_zero,
                quad_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.25, 0.5, 1.0, 1.0]),
                return_intermediates=True,
            )
        self.assertEqual(call_count, 3)
        self.assertEqual(tuple(d_traj.shape), (5, 4, 2))
        self.assertEqual(tuple(c_traj.shape), (5, 4, 2))
        self.assertTrue(torch.equal(d_traj[-1], d_traj[-2]))
        self.assertTrue(torch.equal(c_traj[-1], c_traj[-2]))
        self.assertTrue(bool((d_traj[-1] == 3).all()))
        torch.testing.assert_close(
            c_traj[-1],
            torch.tensor([[1.0, -0.5]]).expand(4, 2),
            rtol=0.0,
            atol=1e-6,
        )

        # 3c. step_size=1.0 single step over [0.0, 1.0]: exactly 1 NFE, terminal snap.
        call_count = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(23)
            d_one, c_one = sample_multimodal(
                spy_model, xd_zero, xc_zero, quad_path, step_size=1.0
            )
        self.assertEqual(call_count, 1)
        self.assertTrue(bool((d_one == 3).all()))
        torch.testing.assert_close(
            c_one, torch.tensor([[1.0, -0.5]]).expand(4, 2), rtol=0.0, atol=1e-6
        )

        # 3d. Partial interval [0.0, 0.3] with step_size=0.1 must NOT snap to 100% jumps;
        # matches exact CTMC survival product exp(-sum_i h * d_k(t_i) / sigma(t_i)).
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            n_mc = 8192
            d_part, c_part = sample_multimodal(
                spy_model,
                torch.zeros((n_mc, 2), dtype=torch.long),
                torch.zeros((n_mc, 2), dtype=torch.float32),
                quad_path,
                step_size=0.1,
                time_grid=torch.tensor([0.0, 0.3]),
            )
        expected_jump = 1.0 - math.exp(-0.1 * (0.0 / 1.0 + 0.2 / 0.99 + 0.4 / 0.96))
        emp_jump = (d_part == 3).float().mean().item()
        self.assertAlmostEqual(emp_jump, expected_jump, delta=0.015)
        torch.testing.assert_close(
            c_part[0], torch.tensor([0.3, -0.15]), rtol=0.0, atol=1e-6
        )

        # 3e. Near-1 non-terminal t_next = nextafter(1.0, 0.0) from t=0 under Poly(n=2)
        # has d_k(0)=0 and t_next < 1 -> must NOT prematurely snap to x_1.
        t_near_1 = torch.nextafter(torch.tensor(1.0), torch.tensor(0.0))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(31)
            d_near, _ = sample_multimodal(
                spy_model,
                torch.zeros((64, 2), dtype=torch.long),
                torch.zeros((64, 2), dtype=torch.float32),
                quad_path,
                step_size=None,
                time_grid=torch.stack([torch.tensor(0.0), t_near_1]),
            )
        self.assertTrue(bool((d_near == 0).all()))

        # 3f. Singular start Poly(n=0.5) at t=0 -> t=0.25 uses exact integrated jump
        # probability (sqrt(0.25) - 0) / (1 - 0) = 0.5 (not 1.0 from exp(-inf)).
        sing_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=0.5))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(37)
            d_sing, _ = sample_multimodal(
                spy_model,
                torch.zeros((8192, 2), dtype=torch.long),
                torch.zeros((8192, 2), dtype=torch.float32),
                sing_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.25]),
            )
        emp_sing = (d_sing == 3).float().mean().item()
        self.assertAlmostEqual(emp_sing, 0.5, delta=0.025)

        # 3g. Mixed-precision promotion:
        #   (i) FP32 state + FP16 unit velocity keeps FP32 promotion (no 0-D scalar demotion).
        class _FP16UnitVel(nn.Module):
            def forward(
                self, xs: Sequence[Tensor], ts: Sequence[Tensor]
            ) -> List[Tensor]:
                xd, xc = xs
                logits = torch.zeros(
                    (*xd.shape, 8), dtype=torch.float32, device=xd.device
                )
                logits[..., 3] = 50.0
                return [logits, torch.ones_like(xc, dtype=torch.float16)]

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(39)
            _, c_fp16v = sample_multimodal(
                _FP16UnitVel(),
                xd_zero,
                xc_zero,
                quad_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.7, 1.0]),
            )
            _, c_tiny = sample_multimodal(
                _FP16UnitVel(),
                xd_zero,
                xc_zero,
                quad_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 2.0**-26]),
            )
        torch.testing.assert_close(
            c_fp16v, torch.ones_like(xc_zero), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            c_tiny, torch.full_like(xc_zero, 2.0**-26), rtol=0.0, atol=0.0
        )

        #   (ii) FP16 initial state widened to FP32 by velocity receives FP32 t on step 2 (not rounded FP16 1.0).
        class _WideningVel(nn.Module):
            def forward(
                self, xs: Sequence[Tensor], ts: Sequence[Tensor]
            ) -> List[Tensor]:
                xd, xc = xs
                t = ts[1]
                logits = torch.zeros(
                    (*xd.shape, 8), dtype=torch.float32, device=xd.device
                )
                logits[..., 3] = 50.0
                vel = torch.ones_like(xc, dtype=torch.float32) / (
                    1.0 - t[:, None].float()
                )
                return [logits, vel]

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(40)
            _, c_wide = sample_multimodal(
                _WideningVel(),
                xd_zero,
                torch.zeros((4, 2), dtype=torch.float16),
                quad_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 1.0 - 2.0**-12, 1.0]),
            )
        self.assertEqual(c_wide.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(c_wide).all()))
        torch.testing.assert_close(c_wide, torch.full((4, 2), 2.0), rtol=0.0, atol=1e-6)

        # 3h. Custom ConvexScheduler reaching sigma_t == 0 early at t = 0.5 snaps all tokens cleanly.
        class _EarlyStopScheduler(ConvexScheduler):
            def __call__(self, t: Tensor) -> SchedulerOutput:
                u = (2.0 * t).clamp(0.0, 1.0)
                k = u.square() * (3.0 - 2.0 * u)
                dk = torch.where(t < 0.5, 12.0 * u * (1.0 - u), torch.zeros_like(t))
                return SchedulerOutput(
                    alpha_t=k, sigma_t=1.0 - k, d_alpha_t=dk, d_sigma_t=-dk
                )

            def kappa_inverse(self, kappa: Tensor) -> Tensor:
                return (
                    0.5
                    - torch.sin(torch.asin((1.0 - 2.0 * kappa).clamp(-1.0, 1.0)) / 3.0)
                ) / 2.0

        early_path = MixtureDiscreteProbPath(_EarlyStopScheduler())
        early_model = _PeakedModel(target_tok=1, vocab=8)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(41)
            d_e1, _ = sample_multimodal(
                early_model,
                torch.zeros((512, 2), dtype=torch.long),
                torch.zeros((512, 2), dtype=torch.float32),
                early_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.5]),
            )
            d_e2, _ = sample_multimodal(
                early_model,
                torch.zeros((512, 2), dtype=torch.long),
                torch.zeros((512, 2), dtype=torch.float32),
                early_path,
                step_size=None,
                time_grid=torch.tensor([0.0, 0.5, 1.0]),
                return_intermediates=True,
            )
        self.assertTrue(bool((d_e1 == 1).all()))
        self.assertTrue(bool((d_e2[1] == 1).all()))

        # 4. Cell 18 alignment metrics distinguish off-support collapse & shuffled-marginal collapse.
        # Extract non-plotting prefix of Cell 18 up to `cell_to_idx =`.
        metric_prefix = metrics_cell.split("cell_to_idx =")[0]
        # Off-support pairs in cell (0, 1) -> all_pair=1.0, in_support=0.0!
        disc_off = np.tile(np.array([[16, 48]], dtype=np.int64), (1, 16, 1))
        cont_off = np.tile(
            np.array([[-1.5 / 0.45, -0.5 / 0.45]], dtype=np.float32), (1, 16, 1)
        )
        m_ns: Dict[str, Any] = {
            "np": np,
            "vocab_size": 128,
            "disc_np": disc_off,
            "cont_np": cont_off,
            "print": lambda *a, **kw: None,
        }
        exec(compile(metric_prefix, "2d_mm#metrics_off", "exec"), m_ns)
        self.assertAlmostEqual(float(m_ns["all_pair_match"].mean()), 1.0, places=7)
        self.assertAlmostEqual(float(m_ns["in_support_match"].mean()), 0.0, places=7)
        self.assertAlmostEqual(float(m_ns["shuffled_baseline"]), 0.0, places=7)

        # Collapse to 1 valid cell (0, 0) -> shuffled_baseline == 1.0 (exposing mode collapse)!
        disc_one = np.tile(np.array([[16, 16]], dtype=np.int64), (1, 16, 1))
        cont_one = np.tile(
            np.array([[-1.5 / 0.45, -1.5 / 0.45]], dtype=np.float32), (1, 16, 1)
        )
        m_ns2: Dict[str, Any] = {
            "np": np,
            "vocab_size": 128,
            "disc_np": disc_one,
            "cont_np": cont_one,
            "print": lambda *a, **kw: None,
        }
        exec(compile(metric_prefix, "2d_mm#metrics_one", "exec"), m_ns2)
        self.assertAlmostEqual(float(m_ns2["in_support_match"].mean()), 1.0, places=7)
        self.assertAlmostEqual(float(m_ns2["shuffled_baseline"]), 1.0, places=7)

        # Two equally populated perfectly paired valid cells (0,0) & (2,2) -> match=1.0, shuffled=0.5!
        disc_two = np.concatenate(
            [
                np.tile(np.array([[16, 16]], dtype=np.int64), (1, 8, 1)),
                np.tile(np.array([[80, 80]], dtype=np.int64), (1, 8, 1)),
            ],
            axis=1,
        )
        cont_two = np.concatenate(
            [
                np.tile(
                    np.array([[-1.5 / 0.45, -1.5 / 0.45]], dtype=np.float32),
                    (1, 8, 1),
                ),
                np.tile(
                    np.array([[0.5 / 0.45, 0.5 / 0.45]], dtype=np.float32),
                    (1, 8, 1),
                ),
            ],
            axis=1,
        )
        m_ns3: Dict[str, Any] = {
            "np": np,
            "vocab_size": 128,
            "disc_np": disc_two,
            "cont_np": cont_two,
            "print": lambda *a, **kw: None,
        }
        exec(compile(metric_prefix, "2d_mm#metrics_two", "exec"), m_ns3)
        self.assertAlmostEqual(float(m_ns3["in_support_match"].mean()), 1.0, places=7)
        self.assertAlmostEqual(float(m_ns3["shuffled_baseline"]), 0.5, places=7)

    def test_notebooks_boundary_no_grad_seeding_tqdm_and_checkpoint_loading(
        self,
    ) -> None:
        # 1. 2d_mean_flows: no broad UserWarning filter on torch, and strict < 2.0 upper edge.
        mf_cells = _code_cells("2d_mean_flows.ipynb")
        self.assertNotIn(
            'warnings.filterwarnings("ignore", category=UserWarning, module="torch")',
            mf_cells[0],
        )
        mf_data_cell = next(
            c for c in mf_cells if "def checkerboard_support_accuracy(" in c
        )
        mf_ns: Dict[str, Any] = {"torch": torch, "Tensor": Tensor}
        exec(compile(mf_data_cell, "2d_mean_flows#data", "exec"), mf_ns)
        acc = mf_ns["checkerboard_support_accuracy"]
        upper_edge = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]) / 0.45
        lower_edge = torch.tensor([[-2.0, -2.0], [-2.0, 0.0], [0.0, -2.0]]) / 0.45
        self.assertEqual(acc(upper_edge), 0.0)
        self.assertEqual(acc(lower_edge), 1.0)

        # 2. 2d_riemannian_flow_matching_flat_torus Cell 13 executes under no_grad and no empty tail cell.
        ft_nb = json.loads(
            (_EXAMPLES_DIR / "2d_riemannian_flow_matching_flat_torus.ipynb").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue("".join(ft_nb["cells"][-1]["source"]).strip())
        ft_sample_cell = next(
            c
            for c in _code_cells("2d_riemannian_flow_matching_flat_torus.ipynb")
            if "RiemannianODESolver(" in c
        )
        ft_grad_flags: List[bool] = []

        class _SpyRiemSolver:
            def __init__(self, **_kw: Any) -> None:
                pass

            def sample(self, x_init: Tensor, time_grid: Tensor, **_kw: Any) -> Tensor:
                ft_grad_flags.append(torch.is_grad_enabled())
                return x_init.unsqueeze(0).expand(len(time_grid), *x_init.shape)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            exec(
                compile(
                    ft_sample_cell.replace("batch_size = 50000", "batch_size = 8"),
                    "2d_ft#sample",
                    "exec",
                ),
                {
                    "torch": torch,
                    "device": "cpu",
                    "wrap": lambda _m, x: x,
                    "manifold": object(),
                    "wrapped_vf": object(),
                    "RiemannianODESolver": _SpyRiemSolver,
                },
            )
        self.assertEqual(ft_grad_flags, [False])

        # 3. 2d_flow_matching Cell 20 executes compute_likelihood under no_grad.
        fm_ll_cell = next(
            c
            for c in _code_cells("2d_flow_matching.ipynb")
            if "exact_log_p" in c and "compute_likelihood" in c
        )
        fm_ll_flags: List[bool] = []

        class _SpyLLSolver:
            def compute_likelihood(
                self, x_1: Tensor, **_kw: Any
            ) -> Tuple[Tensor, Tensor]:
                fm_ll_flags.append(torch.is_grad_enabled())
                return x_1, torch.zeros(x_1.shape[0])

        exec(
            compile(fm_ll_cell, "2d_fm#ll", "exec"),
            {
                "torch": torch,
                "device": "cpu",
                "Independent": torch.distributions.Independent,
                "Normal": torch.distributions.Normal,
                "solver": _SpyLLSolver(),
                "x_1": torch.zeros((4, 2)),
                "T": torch.tensor([1.0, 0.0]),
                "step_size": 0.5,
            },
        )
        self.assertEqual(len(fm_ll_flags), 11)
        self.assertTrue(all(not f for f in fm_ll_flags))

        # 4. make_moons notebooks seed random_state explicitly on every make_moons call.
        for moons_nb in (
            "2d_cnf_maximum_likelihood.ipynb",
            "standalone_flow_matching.ipynb",
            "standalone_discrete_flow_matching.ipynb",
        ):
            found_calls = 0
            for idx, src in enumerate(_code_cells(moons_nb)):
                tree = ast.parse(src, filename=f"{moons_nb}#cell{idx}")
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "make_moons"
                    ):
                        found_calls += 1
                        rs_kw = next(
                            (kw for kw in node.keywords if kw.arg == "random_state"),
                            None,
                        )
                        self.assertIsNotNone(
                            rs_kw,
                            f"{moons_nb}#cell{idx} make_moons missing random_state",
                        )
                        assert rs_kw is not None
                        self.assertFalse(
                            isinstance(rs_kw.value, ast.Constant)
                            and rs_kw.value.value is None,
                            f"{moons_nb}#cell{idx} make_moons random_state must not be None",
                        )
            self.assertGreater(found_calls, 0, moons_nb)

        # 5. 2d_discrete_flow_matching Cell 14 saved outputs are coalesced (no 131-chunk tqdm bloat).
        dfm_nb = json.loads(
            (_EXAMPLES_DIR / "2d_discrete_flow_matching.ipynb").read_text(
                encoding="utf-8"
            )
        )
        self.assertLessEqual(len(dfm_nb["cells"][14].get("outputs", [])), 2)

        # 6. image/load_model_checkpoint.ipynb: sample_resolution precedence, no_grad, and adaptive step_size=None.
        ckpt_nb = json.loads(
            (_EXAMPLES_DIR / "image" / "load_model_checkpoint.ipynb").read_text(
                encoding="utf-8"
            )
        )
        ckpt_c3 = "".join(ckpt_nb["cells"][3]["source"])
        ckpt_c5 = "".join(ckpt_nb["cells"][5]["source"])
        res_snippet = ckpt_c3[
            ckpt_c3.index("data_parts =") : ckpt_c3.index("batch_size =")
        ]
        for data_path, expected_res in (
            ("/data/imagenet32_64", 32),
            ("/data/imagenet_64", 64),
            ("/data/imagenet64", 64),
            ("/data/imagenet32", 32),
        ):
            r_ns: Dict[str, Any] = {
                "Path": Path,
                "args_dict": {"dataset": "imagenet", "data_path": data_path},
            }
            exec(compile(res_snippet, "load_ckpt#res", "exec"), r_ns)
            self.assertEqual(r_ns["sample_resolution"], expected_res, data_path)

        seen_ckpt_calls: List[Tuple[bool, Any]] = []

        class _SpyCkptODE:
            def __init__(self, **_kw: Any) -> None:
                pass

            def sample(self, *, x_init: Tensor, step_size: Any, **_kw: Any) -> Tensor:
                seen_ckpt_calls.append((torch.is_grad_enabled(), step_size))
                return x_init

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            exec(
                compile(ckpt_c5, "load_ckpt#sample", "exec"),
                {
                    "torch": torch,
                    "device": torch.device("cpu"),
                    "batch_size": 2,
                    "sample_resolution": 4,
                    "is_discrete": False,
                    "model": nn.Identity(),
                    "CFGScaledModel": lambda model: model,
                    "ODESolver": _SpyCkptODE,
                    "args_dict": {
                        "dataset": "cifar10",
                        "edm_schedule": False,
                        "ode_method": "dopri5",
                        "ode_options": {"step_size": 0.01},
                        "cfg_scale": 0.0,
                    },
                },
            )
        self.assertEqual(seen_ckpt_calls, [(False, None)])

    def test_notebooks_v2_showcases_and_nbsphinx_heading_hygiene(self) -> None:
        # 1) Static nbsphinx / heading / saved-output hygiene across ALL 12 notebooks.
        top_nbs = sorted(_EXAMPLES_DIR.glob("*.ipynb"))
        all_nbs = top_nbs + [_EXAMPLES_DIR / "image" / "load_model_checkpoint.ipynb"]
        top_h1s: List[str] = []
        bold_span_re = re.compile(r"\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*")
        inline_math_re = re.compile(r"\$[^$\n]+\$")
        repr_re = re.compile(
            r"<(?:torch\._C\.Generator|matplotlib\.[^>]+) at 0x[0-9a-f]+>"
        )

        for nb_path in all_nbs:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            py_ver = nb.get("metadata", {}).get("language_info", {}).get("version", "")
            self.assertRegex(
                py_ver,
                r"^\d+\.\d+(?:\.\d+)?$",
                f"{nb_path.name} has non-standard language_info.version: {py_ver!r}",
            )
            h1s: List[str] = []
            png_count = 0
            prev_level = 0
            for idx, cell in enumerate(nb["cells"]):
                src = "".join(cell.get("source", []))
                if cell.get("cell_type") == "markdown":
                    for ln in src.splitlines():
                        level_match = re.match(r"^(#{1,6}) ", ln)
                        if level_match:
                            level = len(level_match.group(1))
                            self.assertLessEqual(
                                level,
                                prev_level + 1,
                                f"{nb_path.name} cell {idx} skips a heading level: {ln!r}",
                            )
                            prev_level = level
                        if ln.startswith("# "):
                            h1s.append(ln[2:].strip())
                            self.assertNotIn(
                                "$",
                                ln,
                                f"{nb_path.name} cell {idx} has raw LaTeX in H1: {ln!r}",
                            )
                            self.assertNotIn(
                                "\\",
                                ln,
                                f"{nb_path.name} cell {idx} has backslash in H1: {ln!r}",
                            )
                        self.assertFalse(
                            ln.startswith("#### "),
                            f"{nb_path.name} cell {idx} skips heading level to H4: {ln!r}",
                        )
                    for m in bold_span_re.finditer(src):
                        self.assertIsNone(
                            inline_math_re.search(m.group(1)),
                            f"{nb_path.name} cell {idx} wraps inline math in bold (breaks nbsphinx RST): {m.group(0)!r}",
                        )
                elif cell.get("cell_type") == "code":
                    for out in cell.get("outputs", []):
                        if out.get("output_type") == "execute_result":
                            txt = "".join(out.get("data", {}).get("text/plain", []))
                            self.assertIsNone(
                                repr_re.search(txt),
                                f"{nb_path.name} cell {idx} leaks object repr in saved output: {txt!r}",
                            )
                        elif out.get(
                            "output_type"
                        ) == "display_data" and "image/png" in out.get("data", {}):
                            png_count += 1
            self.assertEqual(
                len(h1s),
                1,
                f"{nb_path.name} must have exactly one H1 title, got {h1s!r}",
            )
            if nb_path in top_nbs:
                self.assertGreaterEqual(
                    png_count,
                    1,
                    f"{nb_path.name} must retain saved image/png figure outputs",
                )
                top_h1s.append(h1s[0])

        self.assertEqual(
            len(set(top_h1s)),
            len(top_h1s),
            f"Duplicate H1 titles across top-level notebooks: {top_h1s!r}",
        )

        # 2) Execute the new ScheduleTransformedModel showcase cell in 2d_flow_matching.ipynb
        #    against an exact closed-form Gaussian CondOT -> Cosine trajectory oracle (kills swapped schedulers).
        fm_cells = _code_cells("2d_flow_matching.ipynb")
        sched_cell = next(c for c in fm_cells if "ScheduleTransformedModel(" in c)

        mu = torch.tensor([1.0, -0.5])
        s1 = 0.5

        def _scale(t: Tensor) -> Tensor:
            return torch.sqrt((1.0 - t) ** 2 + (s1 * t) ** 2)

        class _GaussianCondOTVel(ModelWrapper):
            def forward(self, x: Tensor, t: Tensor, **extras: Any) -> Tensor:
                d_log_scale = (s1**2 * t - (1.0 - t)) / _scale(t) ** 2
                return mu + d_log_scale * (x - t * mu)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            x0_fm = torch.randn(8, 2)
            sol_fm = torch.stack(
                [t * mu + _scale(t) * x0_fm for t in torch.linspace(0.0, 1.0, 10)]
            )
            sched_ns: Dict[str, Any] = {
                "torch": torch,
                "device": "cpu",
                "wrapped_vf": _GaussianCondOTVel(nn.Identity()),
                "ScheduleTransformedModel": ScheduleTransformedModel,
                "CondOTScheduler": CondOTScheduler,
                "CosineScheduler": CosineScheduler,
                "ODESolver": ODESolver,
                "x_init": x0_fm,
                "step_size": 0.05,
                "sol": sol_fm,
                "print": lambda *_a, **_k: None,
            }
            exec(compile(sched_cell, "2d_fm#sched_transform", "exec"), sched_ns)
        self.assertEqual(tuple(sched_ns["sol_cosine"].shape), (10, 8, 2))
        r_cos = sched_ns["T_cosine"]
        sin_r = torch.sin(0.5 * math.pi * r_cos)
        cos_r = torch.cos(0.5 * math.pi * r_cos)
        tau = sin_r / (sin_r + cos_r)
        expected_cos = torch.stack(
            [
                (sin_r[k] + cos_r[k]) * (tau[k] * mu + _scale(tau[k]) * x0_fm)
                for k in range(len(r_cos))
            ]
        )
        torch.testing.assert_close(
            sched_ns["sol_cosine"], expected_cos, rtol=0.0, atol=5e-3
        )
        self.assertGreater(sched_ns["mid_diff"], 0.1)
        self.assertLess(sched_ns["end_diff"], 5e-3)

        # 3) Execute the new sample_ot_coupling cell in 2d_rectified_flows.ipynb on small CPU params:
        #    verify notebook import, OT cost reduction vs independent pairing (kills no-coupling / reg=1e3),
        #    matched training rows, closed-form chord deviation, and exact midpoint/Euler NFE counts.
        rf_cells = _code_cells("2d_rectified_flows.ipynb")
        import_tree = ast.parse(rf_cells[0])
        imported_from_path = {
            alias.name
            for node in ast.walk(import_tree)
            if isinstance(node, ast.ImportFrom) and node.module == "flow_matching.path"
            for alias in node.names
        }
        self.assertIn("sample_ot_coupling", imported_from_path)
        data_cell = next(c for c in rf_cells if "def sample_checkerboard(" in c)
        model_cell = next(c for c in rf_cells if "class WrappedModel(" in c)
        solve_cell = next(c for c in rf_cells if "def solve(" in c)
        eval_cell = next(c for c in rf_cells if "def support_accuracy(" in c)
        ot_cell = next(c for c in rf_cells if "sample_ot_coupling(" in c)

        plt_stub = _StubPlt()
        ot_ns: Dict[str, Any] = {
            "torch": torch,
            "nn": nn,
            "Tensor": Tensor,
            "ModelWrapper": ModelWrapper,
            "ODESolver": ODESolver,
            "AffineProbPath": AffineProbPath,
            "CondOTScheduler": CondOTScheduler,
            "ConditionalFlowMatchingLoss": ConditionalFlowMatchingLoss,
            "sample_ot_coupling": sample_ot_coupling,
            "device": "cpu",
            "plt": plt_stub,
            "time": time,
            "start_time": time.perf_counter(),
            "print": lambda *_a, **_k: None,
        }
        exec(compile(data_cell, "2d_rf#data_ot", "exec"), ot_ns)
        model_tiny = (
            model_cell.replace("batch_size = 2048", "batch_size = 8")
            .replace("iterations = 6000", "iterations = 2")
            .replace("hidden_dim = 512", "hidden_dim = 16")
        )
        self.assertIn("batch_size = 8", model_tiny)
        self.assertIn("iterations = 2", model_tiny)
        self.assertIn("hidden_dim = 16", model_tiny)
        exec(compile(model_tiny, "2d_rf#model_ot", "exec"), ot_ns)

        class _QuadVel(nn.Module):
            # v(x, t) = (1, 2 t): x_t = x_0 + (t, t^2), chord deviation mean_t (t^2 - t)^2.
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def forward(self, x: Tensor, t: Tensor) -> Tensor:
                self.calls += 1
                v_y = (2.0 * t).reshape(-1, 1).expand_as(x[:, 1:])
                return torch.cat([torch.ones_like(x[:, :1]), v_y], dim=-1)

        quad_ot = _QuadVel()
        real_train = ot_ns["train"]
        ot_train_batches: List[Tuple[Tensor, Tensor]] = []

        def _spy_ot_train(
            model: nn.Module, pair_fn: Any, label: str, **kwargs: Any
        ) -> nn.Module:
            def _recording_pairs(n: int) -> Tuple[Tensor, Tensor]:
                bx0, bx1 = pair_fn(n)
                ot_train_batches.append((bx0.clone(), bx1.clone()))
                return bx0, bx1

            real_train(model, _recording_pairs, label, **kwargs)
            return quad_ot

        ot_ns["train"] = _spy_ot_train
        exec(
            compile(
                ast.Module(
                    body=[
                        n
                        for n in ast.parse(solve_cell).body
                        if isinstance(n, ast.FunctionDef) and n.name == "solve"
                    ],
                    type_ignores=[],
                ),
                "2d_rf#solve_ot",
                "exec",
            ),
            ot_ns,
        )
        exec(
            compile(
                ast.Module(
                    body=[
                        n
                        for n in ast.parse(eval_cell).body
                        if isinstance(n, ast.FunctionDef)
                        and n.name in ("support_accuracy", "cell_tv", "sample_eval")
                    ],
                    type_ignores=[],
                ),
                "2d_rf#eval_ot",
                "exec",
            ),
            ot_ns,
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            ot_ns.update(
                {
                    "n_pairs": 128,
                    "teacher_steps": 2,
                    "nfe_values": (1, 2),
                    "eval_noise": torch.randn(8, 2),
                    "target": ot_ns["sample_checkerboard"](8, "cpu"),
                }
            )
            ot_small = ot_cell.replace("ot_batch_size = 512", "ot_batch_size = 64")
            self.assertIn("ot_batch_size = 64", ot_small)
            exec(compile(ot_small, "2d_rf#ot_cell", "exec"), ot_ns)
        ot_x0, ot_x1 = ot_ns["ot_noise_pairs"], ot_ns["ot_data_pairs"]
        self.assertEqual(tuple(ot_x0.shape), (128, 2))
        self.assertEqual(tuple(ot_x1.shape), (128, 2))
        pair_cost = (ot_x0 - ot_x1).square().sum(dim=-1).mean()
        indep_cost = torch.stack(
            [
                torch.cdist(ot_x0[k : k + 64], ot_x1[k : k + 64]).square().mean()
                for k in (0, 64)
            ]
        ).mean()
        self.assertLess((pair_cost / indep_cost).item(), 0.7)
        coupled_rows = {
            tuple(a.tolist()) + tuple(b.tolist()) for a, b in zip(ot_x0, ot_x1)
        }
        self.assertEqual(len(ot_train_batches), 2)
        for bx0, bx1 in ot_train_batches:
            for a, b in zip(bx0, bx1):
                self.assertIn(tuple(a.tolist()) + tuple(b.tolist()), coupled_rows)
        t_grid_q = torch.linspace(0.0, 1.0, 3)
        self.assertAlmostEqual(
            ot_ns["ot_dev"],
            (t_grid_q.square() - t_grid_q).square().mean().item(),
            places=6,
        )
        self.assertEqual(quad_ot.calls, 4 + 3 + 4)
        self.assertEqual(len(plt_stub.axes_created), 6)


if __name__ == "__main__":
    unittest.main()
