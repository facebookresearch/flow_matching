# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib.resources
import importlib.util
import inspect
import pathlib
import subprocess
import sys
import tempfile
import unittest

from flow_matching.path import (
    AffineProbPath,
    GeodesicProbPath,
    MixtureDiscreteProbPath,
    ProbPath,
)
from flow_matching.solver import (
    MixtureDiscreteEulerSolver,
    ODESolver,
    RiemannianODESolver,
    SDESolver,
    Solver,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestTypingAndPackaging(unittest.TestCase):
    def test_pep561_py_typed_marker_is_present(self) -> None:
        marker = importlib.resources.files("flow_matching").joinpath("py.typed")
        self.assertTrue(
            marker.is_file(),
            "PEP 561 py.typed marker must be packaged under flow_matching/",
        )

    def test_solver_and_prob_path_abc_signatures_match_subclasses(self) -> None:
        base_params = list(inspect.signature(Solver.sample).parameters)
        self.assertEqual(base_params[:3], ["self", "x_init", "step_size"])
        for solver_cls in (
            ODESolver,
            RiemannianODESolver,
            MixtureDiscreteEulerSolver,
            SDESolver,
        ):
            self.assertTrue(issubclass(solver_cls, Solver))
            sub_params = list(inspect.signature(solver_cls.sample).parameters)
            self.assertEqual(sub_params[:3], ["self", "x_init", "step_size"])

        for path_cls in (AffineProbPath, GeodesicProbPath, MixtureDiscreteProbPath):
            self.assertTrue(issubclass(path_cls, ProbPath))
            sub_params = list(inspect.signature(path_cls.sample).parameters)
            self.assertEqual(sub_params[:4], ["self", "x_0", "x_1", "t"])

    def test_downstream_mypy_consumer_valid_and_invalid_calls(self) -> None:
        if importlib.util.find_spec("mypy") is None:
            self.skipTest("mypy is not installed in this environment")

        valid_snippet = """
import torch
from torch import Tensor
from flow_matching.path import (
    AffineProbPath,
    CondOTProbPath,
    MixtureDiscreteProbPath,
    PathSample,
    ProbPath,
)
from flow_matching.solver import MixtureDiscreteEulerSolver, ODESolver, Solver

def make_condot_path() -> CondOTProbPath:
    return CondOTProbPath()

def trajectory_on_cpu(s: Solver, x: Tensor) -> Tensor:
    out = s.sample(x, 0.1, return_intermediates=True)
    if isinstance(out, tuple):
        out = out[0]
    return out.cpu()

def _image_sym_func(t: Tensor) -> Tensor:
    return t.square()

def _tensor_to_float(t: Tensor) -> float:
    return float(t.item())

def velocity_target_bare(path: ProbPath, x_0: Tensor, x_1: Tensor, t: Tensor) -> Tensor:
    return path.sample(x_0=x_0, x_1=x_1, t=t).dx_t

def velocity_target_typed(
    path: ProbPath[PathSample], x_0: Tensor, x_1: Tensor, t: Tensor
) -> Tensor:
    return path.sample(x_0=x_0, x_1=x_1, t=t).dx_t

def check_valid(
    s: Solver,
    ode: ODESolver,
    disc: MixtureDiscreteEulerSolver,
    affine: AffineProbPath,
    disc_path: MixtureDiscreteProbPath,
    x: Tensor,
    x_tok: Tensor,
    t: Tensor,
    keep: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    def log_p0(z: Tensor) -> Tensor:
        return -0.5 * z.square().sum(dim=-1)

    grid = torch.linspace(0, 1, 5)
    _ = s.sample(x_init=x, step_size=0.1)
    _ = s.sample(x, None, time_grid=grid)
    y: Tensor = ode.sample(x_init=x, step_size=0.1)
    sol: Tensor = ode.sample(
        x_init=x,
        step_size=0.05,
        time_grid=grid,
        return_intermediates=True,
    )
    _ = sol.cpu().numpy()
    _ = sol[2, :, 0]
    dyn_out: Tensor = ode.sample(x, 0.25, return_intermediates=keep)
    dyn_pair: tuple[Tensor, Tensor] = ode.sample(
        x, 0.25, return_intermediates=keep, log_p0=log_p0
    )
    mixed_pair: tuple[Tensor, Tensor] = ode.sample(
        x, 0.25, "euler", 1e-5, 1e-5, grid, True, log_p0=log_p0
    )
    pos_batched: tuple[Tensor, Tensor] = ode.sample(
        x, None, "euler", 1e-5, 1e-5, grid, False, False, log_p0, True, False, True
    )
    pos_ll_batched: tuple[Tensor, Tensor] = ode.compute_likelihood(
        x, log_p0, None, "euler", 1e-5, 1e-5, grid, False, True, False, False, True
    )
    _ = dyn_out, dyn_pair, mixed_pair, pos_batched, pos_ll_batched
    x0, ll_rev = ode.compute_likelihood(x_1=y, log_p0=log_p0, step_size=0.1)
    traj_rev, _ = ode.compute_likelihood(
        x_1=y, log_p0=log_p0, step_size=0.1, return_intermediates=True
    )
    _ = traj_rev.cpu()
    x1, ll_fwd = ode.sample(x_init=x, step_size=None, method="dopri5", log_p0=log_p0)
    tok1: Tensor = disc.sample(x_init=x_tok, step_size=0.1, div_free=_image_sym_func)
    _ = disc.sample(x_init=x_tok, step_size=0.1, div_free=_tensor_to_float)
    _ = disc.sample(x_init=x_tok, step_size=0.1, div_free=0.25)
    vt = velocity_target_typed(affine, x, x, t)
    _ = disc_path.sample(x_0=x_tok, x_1=x_tok, t=t).x_t
    return x0, ll_rev, x1 + ll_fwd.unsqueeze(-1), tok1, vt
"""
        invalid_cases = {
            "missing_step_size": """
from torch import Tensor
from flow_matching.solver import Solver

def bad(s: Solver, x: Tensor) -> None:
    s.sample(x_init=x)
""",
            "wrong_step_size_type": """
from torch import Tensor
from flow_matching.solver import Solver

def bad(s: Solver, x: Tensor) -> None:
    s.sample(x_init=x, step_size="bad")
""",
            "wrong_return_type": """
from torch import Tensor
from flow_matching.solver import ODESolver

def bad(ode: ODESolver, x: Tensor) -> str:
    return ode.sample(x_init=x, step_size=0.1)
""",
            "wrong_likelihood_return_type": """
from typing import Callable
from torch import Tensor
from flow_matching.solver import ODESolver

def bad(ode: ODESolver, x: Tensor, log_p0: Callable[[Tensor], Tensor]) -> Tensor:
    return ode.sample(x_init=x, step_size=0.1, log_p0=log_p0)
""",
            "wrong_div_free_float_callback": """
from torch import Tensor
from flow_matching.solver import MixtureDiscreteEulerSolver

def float_schedule(t: float) -> float:
    return round(t, 2)

def bad(disc: MixtureDiscreteEulerSolver, x: Tensor) -> Tensor:
    return disc.sample(x_init=x, step_size=0.1, div_free=float_schedule)
""",
            "wrong_discrete_path_dx_t": """
from torch import Tensor
from flow_matching.path import MixtureDiscreteProbPath

def bad(path: MixtureDiscreteProbPath, x: Tensor, t: Tensor) -> Tensor:
    return path.sample(x_0=x, x_1=x, t=t).dx_t
""",
            "wrong_discrete_path_as_continuous": """
from flow_matching.path import MixtureDiscreteProbPath, PathSample, ProbPath

def takes_continuous(path: ProbPath[PathSample]) -> None:
    pass

def bad(path: MixtureDiscreteProbPath) -> None:
    takes_continuous(path)
""",
            "wrong_sample_batched_divergence_str": """
from torch import Tensor
from flow_matching.solver import ODESolver

def lp(z: Tensor) -> Tensor:
    return -0.5 * z.square().sum(dim=-1)

def bad(ode: ODESolver, x: Tensor) -> tuple[Tensor, Tensor]:
    return ode.sample(x, None, log_p0=lp, batched_divergence="bad")
""",
            "wrong_compute_likelihood_batched_divergence_str": """
from torch import Tensor
from flow_matching.solver import ODESolver

def lp(z: Tensor) -> Tensor:
    return -0.5 * z.square().sum(dim=-1)

def bad(ode: ODESolver, x: Tensor) -> tuple[Tensor, Tensor]:
    return ode.compute_likelihood(x, lp, None, batched_divergence="bad")
""",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir) / ".mypy_cache"
            cache_args = ["--cache-dir", str(cache_dir)]

            valid_path = pathlib.Path(tmpdir) / "valid_consumer.py"
            valid_path.write_text(valid_snippet, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mypy",
                    *cache_args,
                    str(valid_path),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Expected valid consumer snippet to pass plain mypy:\n{proc.stdout}\n{proc.stderr}",
            )

            strict_path = pathlib.Path(tmpdir) / "strict_consumer.py"
            strict_path.write_text(
                """import torch
from torch import nn, Tensor
import flow_matching
from flow_matching.loss import (
    ConditionalFlowMatchingLoss,
    MixturePathGeneralizedKL,
)
from flow_matching.path import (
    AffineProbPath,
    CondOTProbPath,
    DiscretePathSample,
    GeodesicProbPath,
    MixtureDiscreteProbPath,
    PathSample,
    ProbPath,
    sample_ot_coupling,
    sinkhorn_plan,
)
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    CosineScheduler,
    edm_time_grid,
    LinearVPScheduler,
    logsnr_time_grid,
    PolynomialConvexScheduler,
    sample_logit_normal,
    sample_u_shaped,
    Scheduler,
    SchedulerOutput,
    ScheduleTransformedModel,
    VPScheduler,
)
from flow_matching.solver import (
    MixtureDiscreteEulerSolver,
    ODESolver,
    RiemannianODESolver,
    score_to_velocity,
    SDESolver,
    Solver,
    velocity_to_score,
)
from flow_matching.utils import (
    categorical,
    CFGModelWrapper,
    expand_tensor_like,
    gradient,
    ModelWrapper,
    unsqueeze_to_match,
)
from flow_matching.utils.manifolds import (
    Euclidean,
    FlatTorus,
    geodesic,
    Manifold,
    PoincareBall,
    ProductManifold,
    SO3,
    Sphere,
)


def exercise_all_exports(
    model: nn.Module, x: Tensor, t: Tensor, probs: Tensor
) -> tuple[str, Tensor, Tensor, Tensor]:
    all_symbols: tuple[object, ...] = (
        ConditionalFlowMatchingLoss,
        MixturePathGeneralizedKL,
        AffineProbPath,
        CondOTProbPath,
        DiscretePathSample,
        GeodesicProbPath,
        MixtureDiscreteProbPath,
        PathSample,
        ProbPath,
        sample_ot_coupling,
        sinkhorn_plan,
        CondOTScheduler,
        ConvexScheduler,
        CosineScheduler,
        edm_time_grid,
        LinearVPScheduler,
        logsnr_time_grid,
        PolynomialConvexScheduler,
        sample_logit_normal,
        sample_u_shaped,
        Scheduler,
        SchedulerOutput,
        ScheduleTransformedModel,
        VPScheduler,
        MixtureDiscreteEulerSolver,
        ODESolver,
        RiemannianODESolver,
        score_to_velocity,
        SDESolver,
        Solver,
        velocity_to_score,
        categorical,
        CFGModelWrapper,
        expand_tensor_like,
        gradient,
        ModelWrapper,
        unsqueeze_to_match,
        Euclidean,
        FlatTorus,
        geodesic,
        Manifold,
        PoincareBall,
        ProductManifold,
        SO3,
        Sphere,
    )
    assert len(all_symbols) == 45
    path = CondOTProbPath()
    loss_fn = ConditionalFlowMatchingLoss(
        prediction_type="x_1", path=path, loss_weight="min_snr"
    )
    cfg = CFGModelWrapper(model, uncond_kwargs={"y": None}, guidance_scale=1.5)
    t_draw = sample_logit_normal((4,), dtype=torch.float32)
    t_grid = edm_time_grid(4, scheduler=CondOTScheduler())
    sample = path.sample(x_0=x, x_1=x, t=t)
    loss_val = loss_fn(cfg(x, t, y=x), sample)
    geo_pt = geodesic(Euclidean(), x, x)(t_grid[0])
    tok = categorical(probs, rescale=True)
    return flow_matching.__version__, loss_val + t_draw.sum(), geo_pt, tok
""",
                encoding="utf-8",
            )
            strict_cache_dir = pathlib.Path(tmpdir) / ".mypy_cache_strict"
            strict_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mypy",
                    "--strict",
                    "--follow-imports=silent",
                    "--no-incremental",
                    "--cache-dir",
                    str(strict_cache_dir),
                    str(strict_path),
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                strict_proc.returncode,
                0,
                f"Expected strict consumer snippet to pass mypy --strict:\n{strict_proc.stdout}\n{strict_proc.stderr}",
            )

            bad_paths = []
            for name, snippet in invalid_cases.items():
                bad_path = pathlib.Path(tmpdir) / f"{name}.py"
                bad_path.write_text(snippet, encoding="utf-8")
                bad_paths.append((name, bad_path))

            bad_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mypy",
                    *cache_args,
                    *[str(p) for _, p in bad_paths],
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            for name, _ in bad_paths:
                with self.subTest(invalid_case=name):
                    self.assertIn(
                        f"{name}.py:",
                        bad_proc.stdout,
                        f"Expected mypy error for invalid case '{name}':\n{bad_proc.stdout}",
                    )


if __name__ == "__main__":
    unittest.main()
