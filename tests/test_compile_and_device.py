# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import AffineProbPath, GeodesicProbPath, MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    VPScheduler,
)
from flow_matching.solver import (
    MixtureDiscreteEulerSolver,
    ODESolver,
    RiemannianODESolver,
)
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Euclidean, FlatTorus, ProductManifold, Sphere


def _torch_major_minor() -> tuple[int, int]:
    parts = torch.__version__.split("+")[0].split(".")
    return int(parts[0]), int(parts[1])


def _dynamo_supported() -> bool:
    if not hasattr(torch, "compile") or not hasattr(torch, "_dynamo"):
        return False
    is_supported = getattr(torch._dynamo, "is_dynamo_supported", None)
    return bool(is_supported()) if callable(is_supported) else True


class _LinearModel(ModelWrapper):
    matrix: torch.Tensor

    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__(torch.nn.Identity())
        self.register_buffer("matrix", matrix)

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return x @ self.matrix.T


class _DiscreteTargetModel(ModelWrapper):
    def __init__(self, vocab: int) -> None:
        super().__init__(torch.nn.Identity())
        self.vocab = vocab

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        return torch.nn.functional.one_hot(
            torch.full_like(x, self.vocab - 1), num_classes=self.vocab
        ).float()


class TestCudaParity(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_paths_and_loss_cpu_cuda_parity(self) -> None:
        device = torch.device("cuda")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            x_0 = torch.randn(8, 3, 4, 4)
            x_1 = torch.randn(8, 3, 4, 4)
            t = torch.linspace(0.1, 0.9, 8)
            logits = torch.randn(4, 16, 32)
            dx1 = torch.randint(0, 32, (4, 16))
            dxt = torch.randint(0, 32, (4, 16))
            dt = torch.linspace(0.1, 0.8, 4)
            sphere = Sphere()
            sx0 = sphere.projx(torch.randn(8, 3))
            sx1 = sphere.projx(torch.randn(8, 3))
            st = torch.linspace(0.15, 0.85, 8)

        for scheduler in (CondOTScheduler(), CosineScheduler(), VPScheduler()):
            path = AffineProbPath(scheduler)
            cpu_s = path.sample(x_0, x_1, t)
            gpu_s = path.sample(x_0.to(device), x_1.to(device), t.to(device))
            self.assertEqual(gpu_s.x_t.device.type, "cuda")
            torch.testing.assert_close(gpu_s.x_t.cpu(), cpu_s.x_t, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                gpu_s.dx_t.cpu(), cpu_s.dx_t, rtol=1e-5, atol=1e-5
            )

        disc_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
        loss_fn = MixturePathGeneralizedKL(disc_path, reduction="none")
        l_cpu = loss_fn(logits, dx1, dxt, dt)
        l_gpu = loss_fn(
            logits.to(device), dx1.to(device), dxt.to(device), dt.to(device)
        )
        self.assertEqual(l_gpu.device.type, "cuda")
        torch.testing.assert_close(l_gpu.cpu(), l_cpu, rtol=1e-5, atol=1e-5)

        geo_path = GeodesicProbPath(CondOTScheduler(), sphere)
        gs_cpu = geo_path.sample(sx0, sx1, st)
        gs_gpu = geo_path.sample(sx0.to(device), sx1.to(device), st.to(device))
        self.assertEqual(gs_gpu.x_t.device.type, "cuda")
        torch.testing.assert_close(gs_gpu.x_t.cpu(), gs_cpu.x_t, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gs_gpu.dx_t.cpu(), gs_cpu.dx_t, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_solvers_run_on_cuda(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        mat = torch.tensor([[0.2, -0.3], [0.1, 0.4]], dtype=torch.float32)
        model = _LinearModel(mat).to(device)
        solver = ODESolver(model)
        x_init = torch.tensor([[1.0, -0.5], [0.3, 0.8]], device=device)

        x_1 = solver.sample(x_init=x_init, step_size=0.05, method="rk4")
        assert isinstance(x_1, torch.Tensor)
        self.assertEqual(x_1.device.type, "cuda")
        expected = x_init @ torch.matrix_exp(mat.to(device)).T
        torch.testing.assert_close(x_1, expected, rtol=1e-4, atol=1e-4)

        def log_p0(x: torch.Tensor) -> torch.Tensor:
            return -0.5 * (x.square().sum(-1) + x.shape[-1] * math.log(2.0 * math.pi))

        x_0, lp = solver.compute_likelihood(
            x_1=x_1,
            log_p0=log_p0,
            step_size=0.05,
            method="rk4",
            time_grid=torch.tensor([1.0, 0.0], device=device),
            exact_divergence=True,
        )
        assert isinstance(x_0, torch.Tensor)
        self.assertEqual(x_0.device.type, "cuda")
        self.assertEqual(lp.device.type, "cuda")
        torch.testing.assert_close(x_0, x_init, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            lp, log_p0(x_init) - torch.trace(mat.to(device)), rtol=1e-4, atol=1e-4
        )

        dsolver = MixtureDiscreteEulerSolver(
            model=_DiscreteTargetModel(vocab=5),
            path=MixtureDiscreteProbPath(CondOTScheduler()),
            vocabulary_size=5,
        )
        with torch.random.fork_rng(devices=[dev_idx]):
            torch.cuda.manual_seed(204)
            d_out = dsolver.sample(
                x_init=torch.zeros((4, 8), dtype=torch.long, device=device),
                step_size=0.1,
            )
        self.assertEqual(d_out.device.type, "cuda")
        self.assertTrue((d_out == 4).all())

        class ConstTorus(ModelWrapper):
            def __init__(self) -> None:
                super().__init__(torch.nn.Identity())

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, **extras
            ) -> torch.Tensor:
                return torch.ones_like(x) * 0.5

        rsolver = RiemannianODESolver(FlatTorus(), ConstTorus())
        r_init = torch.tensor([[1.0, 2.0]], device=device)
        r_out = rsolver.sample(x_init=r_init, step_size=0.1, method="midpoint")
        self.assertEqual(r_out.device.type, "cuda")
        torch.testing.assert_close(r_out, r_init + 0.5, rtol=1e-4, atol=1e-4)


class TestTorchCompileCompatibility(unittest.TestCase):
    def _run_fullgraph_checks(self, device: torch.device, backend: str) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(301)
            x0 = torch.randn(8, 4).to(device)
            x1 = torch.randn(8, 4).to(device)
            t = torch.rand(8).to(device)
            logits = torch.randn(4, 8, 16).to(device)
            dx1 = torch.randint(0, 16, (4, 8)).to(device)
            dxt = torch.randint(0, 16, (4, 8)).to(device)
            dt = (torch.rand(4) * 0.9).to(device)

        try:
            affine = AffineProbPath(CondOTScheduler())
            c_affine = torch.compile(
                lambda a, b, c: affine.sample(a, b, c).x_t,
                fullgraph=True,
                backend=backend,
            )
            torch.testing.assert_close(
                c_affine(x0, x1, t), affine.sample(x0, x1, t).x_t
            )

            vp = VPScheduler()
            c_vp = torch.compile(
                lambda tt: vp(tt).sigma_t, fullgraph=True, backend=backend
            )
            torch.testing.assert_close(c_vp(t), vp(t).sigma_t)

            disc_path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.0))
            kl = MixturePathGeneralizedKL(disc_path)
            c_kl = torch.compile(kl, fullgraph=True, backend=backend)
            torch.testing.assert_close(
                c_kl(logits, dx1, dxt, dt), kl(logits, dx1, dxt, dt)
            )

            cos_sched = CosineScheduler()
            c_cos = torch.compile(
                lambda tt: cos_sched(tt).alpha_t, fullgraph=True, backend=backend
            )
            torch.testing.assert_close(c_cos(t), cos_sched(t).alpha_t)

            lvp_sched = LinearVPScheduler()
            c_lvp = torch.compile(
                lambda tt: lvp_sched(tt).sigma_t, fullgraph=True, backend=backend
            )
            torch.testing.assert_close(c_lvp(t), lvp_sched(t).sigma_t)

            # TorchDynamo on PyTorch < 2.5 cannot trace torch.promote_types or
            # class-dict dtype lookups inside Sphere.logmap / Sphere.expmap.
            if _torch_major_minor() >= (2, 5):
                pm = ProductManifold((Sphere(), 3), (FlatTorus(), 1), (Euclidean(), 2))
                px0 = pm.projx(
                    torch.tensor(
                        [
                            [1.0, 0.0, 0.0, 0.2, 1.0, -1.0],
                            [0.0, 1.0, 0.0, 6.1, -0.5, 2.0],
                        ],
                        device=device,
                    )
                )
                px1 = pm.projx(
                    torch.tensor(
                        [
                            [0.0, 0.0, 1.0, 6.2, 0.5, 1.5],
                            [1.0, 0.0, 0.0, 0.3, 1.0, -0.5],
                        ],
                        device=device,
                    )
                )
                c_pm_exp_log = torch.compile(
                    lambda a, b: pm.expmap(a, pm.logmap(a, b)),
                    fullgraph=True,
                    backend=backend,
                )
                torch.testing.assert_close(
                    c_pm_exp_log(px0, px1),
                    pm.expmap(px0, pm.logmap(px0, px1)),
                    rtol=1e-5,
                    atol=1e-5,
                )
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(_dynamo_supported(), "torch.compile / TorchDynamo unavailable")
    def test_core_paths_schedulers_and_loss_compile_fullgraph_aot_eager(self) -> None:
        """Portable zero-graph-break check using aot_eager (no C++ compiler dependency on CPU CI)."""
        self._run_fullgraph_checks(device=torch.device("cpu"), backend="aot_eager")

    @unittest.skipUnless(
        torch.cuda.is_available() and _dynamo_supported(),
        "CUDA or TorchDynamo unavailable",
    )
    def test_core_paths_schedulers_and_loss_compile_fullgraph_cuda_inductor(
        self,
    ) -> None:
        self._run_fullgraph_checks(device=torch.device("cuda"), backend="inductor")


if __name__ == "__main__":
    unittest.main()
