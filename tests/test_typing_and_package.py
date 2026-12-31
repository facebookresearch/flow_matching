# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import ast
import importlib
import importlib.resources
import importlib.util
import inspect
import os
import pathlib
import pkgutil
import re
import subprocess
import sys
import tempfile
import unittest

import flow_matching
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
_MYPY_ERROR_RE = re.compile(r"^(?P<path>.+?\.py):\d+: error: .*\[(?P<code>[a-z-]+)\]$")


def _raise_import_error(name: str) -> None:
    raise ImportError(f"Could not import {name} while collecting public exports.")


def _public_exports() -> dict[str, list[str]]:
    """Map each flow_matching subpackage that defines ``__all__`` to its sorted names."""
    exports: dict[str, list[str]] = {}
    for info in pkgutil.walk_packages(
        flow_matching.__path__, "flow_matching.", onerror=_raise_import_error
    ):
        if info.ispkg:
            names = getattr(importlib.import_module(info.name), "__all__", None)
            if names is not None:
                exports[info.name] = sorted(names)
    return exports


def _imported_flow_matching_names(source: str) -> dict[str, list[str]]:
    """Map each ``from flow_matching.<pkg> import ...`` module in ``source`` to its names."""
    imported: dict[str, list[str]] = {}
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith("flow_matching.")
        ):
            imported.setdefault(node.module, []).extend(a.name for a in node.names)
    return {module: sorted(names) for module, names in imported.items()}


def _mypy_error_codes(stdout: str) -> dict[str, list[str]]:
    """Group the error codes in mypy output by the stem of the reported file."""
    codes: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        match = _MYPY_ERROR_RE.match(line)
        if match is not None:
            codes.setdefault(pathlib.Path(match["path"]).stem, []).append(match["code"])
    return codes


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

        strict_invalid_cases = {
            "strict_bad_cfm_loss_weight": """
from flow_matching.loss import ConditionalFlowMatchingLoss

def bad() -> ConditionalFlowMatchingLoss:
    return ConditionalFlowMatchingLoss(loss_weight=1.0)
""",
            "strict_bad_cfm_forward_path_sample": """
from torch import Tensor
from flow_matching.loss import ConditionalFlowMatchingLoss

def bad(loss_fn: ConditionalFlowMatchingLoss, x: Tensor) -> Tensor:
    return loss_fn.forward(x, "sample")
""",
            "strict_bad_cfg_guidance_scale": """
from torch import nn
from flow_matching.utils import CFGModelWrapper

def bad(model: nn.Module) -> CFGModelWrapper:
    return CFGModelWrapper(model, uncond_kwargs={"y": None}, guidance_scale="1.5")
""",
            "strict_bad_cfg_forward_t": """
from torch import Tensor
from flow_matching.utils import CFGModelWrapper

def bad(cfg: CFGModelWrapper, x: Tensor) -> Tensor:
    return cfg.forward(x, 0.5)
""",
            "strict_bad_logit_normal_dtype": """
from torch import Tensor
from flow_matching.path.scheduler import sample_logit_normal

def bad() -> Tensor:
    return sample_logit_normal((4,), dtype="float32")
""",
            "strict_bad_edm_scheduler": """
from torch import Tensor
from flow_matching.path.scheduler import edm_time_grid

def bad() -> Tensor:
    return edm_time_grid(4, scheduler="cosine")
""",
            "strict_bad_geodesic_end_point": """
from typing import Callable
from torch import Tensor
from flow_matching.utils.manifolds import Euclidean, geodesic

def bad(x: Tensor) -> Callable[[Tensor], Tensor]:
    return geodesic(Euclidean(), x, "x")
""",
            "strict_bad_categorical_rescale": """
from torch import Tensor
from flow_matching.utils import categorical

def bad(probs: Tensor) -> Tensor:
    return categorical(probs, rescale="yes")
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
            strict_snippet = """from typing import Callable

import torch
from torch import nn, Tensor
from typing_extensions import assert_type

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


def exercise_typed_exports(
    model: nn.Module, x: Tensor, t: Tensor, probs: Tensor
) -> tuple[str, Tensor, Tensor, Tensor]:
    # nn.Module.__call__ returns Any, so call forward() to have mypy check the
    # signatures and return types of the loss and the CFG wrapper.
    path = CondOTProbPath()
    loss_fn = ConditionalFlowMatchingLoss(
        prediction_type="x_1", path=path, loss_weight="min_snr"
    )
    cfg = CFGModelWrapper(model, uncond_kwargs={"y": None}, guidance_scale=1.5)
    sample = path.sample(x_0=x, x_1=x, t=t)
    pred = assert_type(cfg.forward(x, t, y=x), Tensor)
    loss_val = assert_type(loss_fn.forward(pred, sample), Tensor)
    t_draw = assert_type(sample_logit_normal((4,), dtype=torch.float32), Tensor)
    t_grid = assert_type(edm_time_grid(4, scheduler=CondOTScheduler()), Tensor)
    geo = assert_type(geodesic(Euclidean(), x, x), Callable[[Tensor], Tensor])
    tok = assert_type(categorical(probs, rescale=True), Tensor)
    version = assert_type(flow_matching.__version__, str)
    return version, loss_val + t_draw.sum(), geo(t_grid[0]), tok
"""
            self.assertEqual(
                _imported_flow_matching_names(strict_snippet),
                _public_exports(),
                "strict_consumer.py must import every name in the __all__ of every "
                "flow_matching subpackage; update it when the public API changes.",
            )
            strict_path.write_text(strict_snippet, encoding="utf-8")
            strict_paths = [strict_path]
            for name, snippet in strict_invalid_cases.items():
                case_path = pathlib.Path(tmpdir) / f"{name}.py"
                case_path.write_text(snippet, encoding="utf-8")
                strict_paths.append(case_path)
            # Resolve flow_matching like a downstream project: from outside the
            # checkout and through the import path, so mypy treats it as an
            # installed package (py.typed required, library errors silenced).
            package_parent = str(
                pathlib.Path(flow_matching.__path__[0]).resolve().parent
            )
            strict_env = dict(os.environ)
            strict_env["PYTHONPATH"] = os.pathsep.join(
                p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p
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
                    *[str(p) for p in strict_paths],
                ],
                cwd=tmpdir,
                env=strict_env,
                capture_output=True,
                text=True,
                check=False,
            )
            strict_output = f"{strict_proc.stdout}\n{strict_proc.stderr}"
            # Exit status 1 means "type errors found"; 2 would mean mypy itself failed.
            self.assertEqual(strict_proc.returncode, 1, strict_output)
            strict_codes = _mypy_error_codes(strict_proc.stdout)
            self.assertEqual(
                strict_codes.pop("strict_consumer", []),
                [],
                f"Expected strict consumer snippet to pass mypy --strict:\n{strict_output}",
            )
            for name in strict_invalid_cases:
                with self.subTest(strict_invalid_case=name):
                    self.assertEqual(
                        strict_codes.pop(name, []),
                        ["arg-type"],
                        f"Expected one [arg-type] error for '{name}':\n{strict_output}",
                    )
            self.assertEqual(strict_codes, {}, strict_output)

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
