# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
import pickle
import unittest
from typing import Any, Optional

import torch

from flow_matching.solver import ODESolver
from flow_matching.utils import CFGModelWrapper, ModelWrapper
from torch import nn, Tensor


class _NestedBasisModel(nn.Module):
    """Module taking nested tensor kwargs for legacy unpickle + .double() tests."""

    def forward(self, x: Tensor, t: Tensor, cond: dict[str, list[Tensor]]) -> Tensor:
        return x @ cond["basis"][0]


class _CountingConditionalModel(nn.Module):
    """Real linear-plus-condition velocity field that records call count & shapes."""

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, dim))
        self.calls: int = 0
        self.last_batch_size: int = 0

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        y: Optional[Tensor] = None,
        aux: Optional[Tensor] = None,
        scale_flag: float = 1.0,
    ) -> Tensor:
        self.calls += 1
        self.last_batch_size = x.shape[0]
        if t.ndim == 0:
            t_b = t.to(device=x.device, dtype=x.dtype)
        elif t.ndim == 1 and t.shape[0] == 1:
            t_b = t.to(device=x.device, dtype=x.dtype).view(1, *([1] * (x.ndim - 1)))
        else:
            t_b = t.to(device=x.device, dtype=x.dtype).view(
                x.shape[0], *([1] * (x.ndim - 1))
            )
        cond_term = torch.zeros_like(x) if y is None else y.to(dtype=x.dtype)
        aux_term = torch.zeros_like(x) if aux is None else aux.to(dtype=x.dtype)
        return scale_flag * (self.weight * x + (1.0 + t_b) * cond_term + 0.5 * aux_term)


class _NestedExtraModel(nn.Module):
    """Linear model reading its condition from a dict, list, or tuple ``extra``."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)

    def forward(self, x: Tensor, t: Tensor, extra: Any) -> Tensor:
        emb = extra["emb"] if isinstance(extra, dict) else extra[0]
        return self.lin(x) + emb


class _NullEmbModel(nn.Module):
    """Model owning a learned null embedding passed through nested ``extra``."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.null = nn.Parameter(torch.full((3, 2), 0.25))

    def forward(self, x: Tensor, t: Tensor, extra: Any) -> Tensor:
        return self.lin(x) + extra["emb"]


class TestCFGModelWrapper(unittest.TestCase):
    def _devices(self) -> tuple[str, ...]:
        return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

    def test_cfg_formula_batching_fast_paths_and_gradients(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                model = _CountingConditionalModel(dim=4).to(dev)
                x = torch.tensor(
                    [[1.0, -2.0, 0.5, 3.0], [-1.0, 0.25, 2.0, -0.5]],
                    device=dev,
                    requires_grad=True,
                )
                y_cond = torch.tensor(
                    [[0.5, 1.0, -0.5, 2.0], [2.0, -1.0, 0.5, -0.25]],
                    device=dev,
                )
                y_null = torch.zeros_like(y_cond)
                aux = torch.ones_like(x) * 0.25
                t_vec = torch.tensor([0.2, 0.8], device=dev)

                # Reference analytic outputs.
                u_c = model(x=x, t=t_vec, y=y_cond, aux=aux, scale_flag=1.5)
                u_u = model(x=x, t=t_vec, y=y_null, aux=aux, scale_flag=1.5)

                # 1. Batched guidance_scale=2.5 performs ONE forward pass of size 2*B when aux is explicitly declared batch-aligned.
                cfg_batched = CFGModelWrapper(
                    model=model,
                    guidance_scale=2.5,
                    uncond_kwargs={"y": y_null},
                    batched=True,
                    batched_extras=("aux",),
                )
                self.assertIsInstance(cfg_batched, ModelWrapper)
                model.calls = 0
                out_batched = cfg_batched(x, t_vec, y=y_cond, aux=aux, scale_flag=1.5)
                self.assertEqual(model.calls, 1)
                self.assertEqual(model.last_batch_size, 4)
                expected = u_u + 2.5 * (u_c - u_u)
                torch.testing.assert_close(out_batched, expected, rtol=1e-6, atol=1e-6)

                # 2. Unbatched mode matches batched mode and performs TWO calls of size B.
                cfg_seq = CFGModelWrapper(
                    model=model,
                    guidance_scale=2.5,
                    uncond_kwargs={"y": y_null},
                    batched=False,
                )
                model.calls = 0
                out_seq = cfg_seq(x, t_vec, y=y_cond, aux=aux, scale_flag=1.5)
                self.assertEqual(model.calls, 2)
                self.assertEqual(model.last_batch_size, 2)
                torch.testing.assert_close(out_seq, out_batched, rtol=1e-6, atol=1e-6)

                # 3. Fast paths: guidance_scale=1.0 (cond only) & 0.0 (uncond only).
                model.calls = 0
                out_w1 = cfg_batched(
                    x, t_vec, guidance_scale=1.0, y=y_cond, aux=aux, scale_flag=1.5
                )
                self.assertEqual(model.calls, 1)
                self.assertEqual(model.last_batch_size, 2)
                self.assertTrue(torch.equal(out_w1, u_c))

                model.calls = 0
                out_w0 = cfg_batched(
                    x, t_vec, guidance_scale=0.0, y=y_cond, aux=aux, scale_flag=1.5
                )
                self.assertEqual(model.calls, 1)
                self.assertEqual(model.last_batch_size, 2)
                self.assertTrue(torch.equal(out_w0, u_u))

                # 4. Non-concatenable uncond_kwargs (y=None) cleanly falls back to 2 passes.
                cfg_none = CFGModelWrapper(
                    model=model,
                    guidance_scale=3.0,
                    uncond_kwargs={"y": None},
                    batched=True,
                )
                model.calls = 0
                out_none = cfg_none(x, t_vec, y=y_cond, aux=aux, scale_flag=1.5)
                self.assertEqual(model.calls, 2)
                torch.testing.assert_close(
                    out_none, u_u + 3.0 * (u_c - u_u), rtol=1e-6, atol=1e-6
                )

                # 5. Batch size 1 with 1-element t=(1,) concatenates t to (2,) when batching.
                model.calls = 0
                cfg_b1 = CFGModelWrapper(
                    model=model,
                    guidance_scale=2.0,
                    uncond_kwargs={"y": y_null[:1]},
                    batched=True,
                )
                out_b1 = cfg_b1(x[:1], torch.tensor([0.5], device=dev), y=y_cond[:1])
                self.assertEqual(model.calls, 1)
                self.assertEqual(model.last_batch_size, 2)
                self.assertEqual(out_b1.shape, (1, 4))

                # 5b. Empty batch B=0 works cleanly in batched CFG mode without split(0) crash.
                cfg_b0 = CFGModelWrapper(
                    model=model,
                    guidance_scale=2.0,
                    uncond_kwargs={"y": torch.empty(0, 4, device=dev)},
                    batched=True,
                )
                out_b0 = cfg_b0(
                    torch.empty(0, 4, device=dev),
                    torch.empty(0, device=dev),
                    y=torch.empty(0, 4, device=dev),
                )
                self.assertEqual(out_b0.shape, (0, 4))

                # 5c. Tensor uncond_kwargs registered as buffers move with .to(device)!
                if dev == "cuda":
                    cfg_move = CFGModelWrapper(
                        model=_CountingConditionalModel(dim=4),
                        guidance_scale=2.0,
                        uncond_kwargs={"y": torch.zeros(2, 4)},
                        batched=True,
                    ).to("cuda")
                    self.assertEqual(cfg_move.uncond_kwargs["y"].device.type, "cuda")
                    out_moved = cfg_move(x.detach(), t_vec, y=y_cond)
                    self.assertEqual(out_moved.device.type, "cuda")
                    self.assertEqual(out_moved.shape, (2, 4))

                # 6. Gradients w.r.t. x and model parameters match analytic formula.
                gx_b, gw_b = torch.autograd.grad(
                    out_batched.square().sum(), (x, model.weight), retain_graph=True
                )
                gx_e, gw_e = torch.autograd.grad(
                    expected.square().sum(), (x, model.weight)
                )
                torch.testing.assert_close(gx_b, gx_e, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(gw_b, gw_e, rtol=1e-5, atol=1e-5)

    def test_guidance_interval_and_ode_solver_integration(self) -> None:
        for dev in self._devices():
            with self.subTest(device=dev):
                model = _CountingConditionalModel(dim=3).to(dev)
                x = torch.tensor(
                    [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0], [0.0, -2.0, 1.0]],
                    device=dev,
                )
                y_cond = torch.tensor(
                    [[1.0, 0.0, -1.0], [0.5, 0.5, 0.5], [-0.5, 1.0, 0.0]],
                    device=dev,
                )
                y_null = torch.zeros_like(y_cond)
                t_vec = torch.tensor([0.1, 0.5, 0.9], device=dev)

                # Guidance active only on [0.25, 0.75]: rows 0 and 2 get exact u_cond!
                cfg_int = CFGModelWrapper(
                    model=model,
                    guidance_scale=3.0,
                    uncond_kwargs={"y": y_null},
                    guidance_interval=(0.25, 0.75),
                    batched=True,
                )
                u_c = model(x=x, t=t_vec, y=y_cond)
                u_u = model(x=x, t=t_vec, y=y_null)
                out_int = cfg_int(x, t_vec, y=y_cond)
                self.assertTrue(torch.equal(out_int[0], u_c[0]))
                self.assertTrue(torch.equal(out_int[2], u_c[2]))
                torch.testing.assert_close(
                    out_int[1], u_u[1] + 3.0 * (u_c[1] - u_u[1]), rtol=1e-6, atol=1e-6
                )

                # guidance_scale=0.0 with narrow interval STILL preserves u_cond outside!
                out_w0_int = cfg_int(x, t_vec, guidance_scale=0.0, y=y_cond)
                self.assertTrue(torch.equal(out_w0_int[0], u_c[0]))
                self.assertTrue(torch.equal(out_w0_int[2], u_c[2]))
                torch.testing.assert_close(out_w0_int[1], u_u[1], rtol=1e-6, atol=1e-6)

                # Scalar 0-D time (as passed by ODESolver / torchdiffeq) works inside & outside.
                out_t_out = cfg_int(x, torch.tensor(0.1, device=dev), y=y_cond)
                self.assertTrue(
                    torch.equal(
                        out_t_out, model(x=x, t=torch.tensor(0.1, device=dev), y=y_cond)
                    )
                )
                out_t_in = cfg_int(x, torch.tensor(0.5, device=dev), y=y_cond)
                u_c_in = model(x=x, t=torch.tensor(0.5, device=dev), y=y_cond)
                u_u_in = model(x=x, t=torch.tensor(0.5, device=dev), y=y_null)
                torch.testing.assert_close(
                    out_t_in, u_u_in + 3.0 * (u_c_in - u_u_in), rtol=1e-6, atol=1e-6
                )

                # FP16/BF16 large-opposite blend must not overflow (scale=0.5) or yield NaN (scale=0.0).
                class _SumModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return x + y

                for dt in (torch.float16, torch.bfloat16):
                    x_f = torch.zeros(2, device=dev, dtype=dt)
                    y_f = torch.tensor([40000.0, 20000.0], device=dev, dtype=dt)
                    t_f = torch.tensor([0.5, 0.1], device=dev, dtype=dt)
                    cfg_f = CFGModelWrapper(
                        model=_SumModel(),
                        guidance_scale=0.5,
                        uncond_kwargs={"y": -y_f},
                        guidance_interval=(0.25, 0.75),
                    )
                    out_half = cfg_f(x_f, t_f, y=y_f)
                    self.assertEqual(out_half.dtype, dt)
                    torch.testing.assert_close(
                        out_half,
                        torch.tensor([0.0, 20000.0], device=dev, dtype=dt),
                        rtol=1e-2,
                        atol=1e-2,
                    )
                    out_zero = cfg_f(x_f, t_f, guidance_scale=0.0, y=y_f)
                    self.assertEqual(out_zero.dtype, dt)
                    torch.testing.assert_close(
                        out_zero,
                        torch.tensor([-40000.0, 20000.0], device=dev, dtype=dt),
                        rtol=1e-2,
                        atol=1e-2,
                    )

                # t shaped (2, 1) with 1-D output (2,) must NOT expand output to (2, 2).
                t_col = torch.tensor([[0.5], [0.1]], device=dev)
                cfg_1d = CFGModelWrapper(
                    model=_SumModel(),
                    guidance_scale=2.0,
                    uncond_kwargs={"y": torch.zeros(2, device=dev)},
                    guidance_interval=(0.25, 0.75),
                )
                out_1d = cfg_1d(
                    torch.zeros(2, device=dev),
                    t_col,
                    y=torch.tensor([3.0, 5.0], device=dev),
                )
                self.assertEqual(out_1d.shape, (2,))
                torch.testing.assert_close(out_1d, torch.tensor([6.0, 5.0], device=dev))
                with self.assertRaises(ValueError):
                    cfg_1d(
                        torch.zeros(2, device=dev),
                        torch.tensor([[0.5, 0.5], [0.1, 0.1]], device=dev),
                        y=torch.tensor([3.0, 5.0], device=dev),
                    )

                # End-to-end ODESolver integration (passing guidance_scale override via extras).
                solver = ODESolver(velocity_model=cfg_int)
                sol_w1 = solver.sample(
                    x_init=x,
                    step_size=0.25,
                    method="midpoint",
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                    guidance_scale=1.0,
                    y=y_cond,
                )
                sol_w3 = solver.sample(
                    x_init=x,
                    step_size=0.25,
                    method="midpoint",
                    time_grid=torch.tensor([0.0, 1.0], device=dev),
                    guidance_scale=3.0,
                    y=y_cond,
                )
                self.assertEqual(sol_w1.shape, x.shape)
                self.assertEqual(sol_w3.shape, x.shape)
                self.assertGreater((sol_w3 - sol_w1).abs().max().item(), 0.1)

                # Non-tensor replaced kwargs (True vs 1 and list of tensors) fall back to sequential cleanly
                # without unsafe Python equality comparisons!
                class _MetaModel(nn.Module):
                    def forward(
                        self, x: Tensor, t: Tensor, meta: object = None
                    ) -> Tensor:
                        return x + (1.0 if meta is True else 3.0)

                x_m = torch.zeros(2, 2, device=dev)
                t_m = torch.tensor(0.5, device=dev)
                for meta_c, meta_u in (
                    (True, 1),
                    ([torch.ones(2, device=dev)], [torch.zeros(2, device=dev)]),
                ):
                    w_b = CFGModelWrapper(
                        _MetaModel(),
                        guidance_scale=2.0,
                        uncond_kwargs={"meta": meta_u},
                        batched=True,
                    )
                    w_s = CFGModelWrapper(
                        _MetaModel(),
                        guidance_scale=2.0,
                        uncond_kwargs={"meta": meta_u},
                        batched=False,
                    )
                    self.assertTrue(
                        torch.equal(
                            w_b(x_m, t_m, meta=meta_c), w_s(x_m, t_m, meta=meta_c)
                        )
                    )

                # Batch-coupled BatchNorm1d(track_running_stats=False) matches direct conditional
                # output outside guidance_interval when batched=False!
                class _BatchCoupledModel(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.bn = nn.BatchNorm1d(
                            1, affine=False, track_running_stats=False
                        )

                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return self.bn(x + y)

                bn_model = _BatchCoupledModel().to(dev).eval()
                x_bn = torch.tensor([[-1.0], [1.0]], device=dev)
                y_bn = torch.full_like(x_bn, 2.0)
                t_bn = torch.tensor([0.0, 1.0], device=dev)
                cfg_bn = CFGModelWrapper(
                    bn_model,
                    guidance_scale=2.0,
                    uncond_kwargs={"y": torch.zeros_like(x_bn)},
                    guidance_interval=(0.1, 0.9),
                    batched=False,
                )
                torch.testing.assert_close(
                    cfg_bn(x_bn, t_bn, y=y_bn), bn_model(x_bn, t_bn, y=y_bn)
                )

                # Closed guidance_interval endpoints (t == t_min=0.25 and t == t_max=0.75) MUST apply guidance!
                t_closed = torch.tensor([0.25, 0.5, 0.75], device=dev)
                out_closed = cfg_int(x, t_closed, y=y_cond)
                u_c2 = model(x, t_closed, y=y_cond)
                u_u2 = model(x, t_closed, y=y_null)
                torch.testing.assert_close(
                    out_closed,
                    u_u2 + cfg_int.guidance_scale * (u_c2 - u_u2),
                    rtol=1e-5,
                    atol=1e-5,
                )

                # mode="log_prob": valid guided probabilities on simplex inside MixtureDiscreteEulerSolver!
                from flow_matching.path import MixtureDiscreteProbPath
                from flow_matching.path.scheduler import PolynomialConvexScheduler
                from flow_matching.solver import MixtureDiscreteEulerSolver

                class _DiscretePosterior(nn.Module):
                    def forward(
                        self, x: Tensor, t: Tensor, y: Optional[Tensor] = None
                    ) -> Tensor:
                        logits = torch.zeros((*x.shape, 4), device=x.device)
                        logits[..., 0 if y is not None else 1] += 2.0
                        return logits.softmax(dim=-1)

                post = _DiscretePosterior().to(dev)
                cfg_lp = CFGModelWrapper(
                    post,
                    uncond_kwargs={"y": None},
                    guidance_scale=3.0,
                    mode="log_prob",
                )
                x_disc = torch.full((4, 3), 3, dtype=torch.long, device=dev)
                y_disc = torch.ones(4, device=dev)
                t_half = torch.full((4,), 0.5, device=dev)
                p_guided = cfg_lp(x_disc, t_half, y=y_disc)
                # Independent oracle: softmax(3 * log p_c - 2 * log p_u)
                p_c = post(x_disc, t_half, y=y_disc)
                p_u = post(x_disc, t_half, y=None)
                p_oracle = torch.softmax(3.0 * p_c.log() - 2.0 * p_u.log(), dim=-1)
                self.assertTrue((p_guided >= 0.0).all())
                torch.testing.assert_close(
                    p_guided.sum(dim=-1),
                    torch.ones((4, 3), device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(p_guided, p_oracle, rtol=1e-5, atol=1e-5)
                d_path = MixtureDiscreteProbPath(
                    scheduler=PolynomialConvexScheduler(n=1.0)
                )
                d_solver = MixtureDiscreteEulerSolver(
                    model=cfg_lp, path=d_path, vocabulary_size=4
                )
                all_cuda = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                with torch.random.fork_rng(devices=all_cuda):
                    torch.manual_seed(11)
                    d_samples = d_solver.sample(x_init=x_disc, step_size=0.25, y=y_disc)
                self.assertEqual(d_samples.shape, (4, 3))
                self.assertTrue(((d_samples >= 0) & (d_samples < 4)).all())

                # Common -inf masked logits in mode="linear" stay -inf (never (-inf)-(-inf) -> NaN),
                # while genuine NaNs still propagate; mutually-zero probs in mode="log_prob" stay exact 0.0!
                class _MaskedLogitsModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return torch.cat(
                            (x + y, x - y, torch.full_like(x, float("-inf"))), dim=-1
                        )

                x_ml = torch.ones((2, 1), device=dev)
                t_ml = torch.tensor([0.25, 0.75], device=dev)
                y_ml = torch.full_like(x_ml, 0.25)
                for batched_flag in (True, False):
                    cfg_ml = CFGModelWrapper(
                        _MaskedLogitsModel(),
                        uncond_kwargs={"y": torch.zeros_like(y_ml)},
                        guidance_scale=2.0,
                        guidance_interval=(0.5, 1.0),
                        batched=batched_flag,
                    )
                    out_ml = cfg_ml(x_ml, t_ml, y=y_ml)
                    probs_ml = torch.softmax(out_ml, dim=-1)
                    self.assertTrue(torch.isneginf(out_ml[:, 2]).all())
                    torch.testing.assert_close(
                        out_ml[:, :2],
                        torch.tensor([[1.25, 0.75], [1.5, 0.5]], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        probs_ml[1],
                        torch.tensor(
                            [
                                1.0 / (1.0 + math.exp(-1.0)),
                                1.0 / (1.0 + math.exp(1.0)),
                                0.0,
                            ],
                            device=dev,
                        ),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    # Compiled fullgraph preserves shared -inf mask identically!
                    try:
                        comp_ml = torch.compile(
                            cfg_ml, backend="aot_eager", fullgraph=True
                        )
                        out_ml_c = comp_ml(x_ml, t_ml, y=y_ml)
                        self.assertTrue(torch.isneginf(out_ml_c[:, 2]).all())
                        torch.testing.assert_close(
                            out_ml_c[:, :2], out_ml[:, :2], rtol=1e-6, atol=1e-6
                        )
                    finally:
                        torch._dynamo.reset()

                # Genuine NaN in conditional branch is NOT masked by -inf preservation!
                class _NanLogitModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        third = torch.where(
                            y > 0.0,
                            torch.full_like(x, float("nan")),
                            torch.full_like(x, float("-inf")),
                        )
                        return torch.cat((x, x, third), dim=-1)

                cfg_nan = CFGModelWrapper(
                    _NanLogitModel(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                )
                self.assertTrue(torch.isnan(cfg_nan(x_ml, t_ml, y=y_ml)[:, 2]).all())

                # mode="log_prob" keeps mutually-zero probability tokens at exact 0.0!
                class _ZeroMaskPosterior(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        p = torch.softmax(torch.cat((x + y, x - y), dim=-1), dim=-1)
                        return torch.cat((p, torch.zeros_like(x)), dim=-1)

                cfg_zp = CFGModelWrapper(
                    _ZeroMaskPosterior(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                    mode="log_prob",
                )
                out_zp = cfg_zp(x_ml, t_ml, y=y_ml)
                self.assertEqual(out_zp[:, 2].abs().max().item(), 0.0)
                torch.testing.assert_close(
                    out_zp.sum(dim=-1), torch.ones(2, device=dev), rtol=1e-6, atol=1e-6
                )

                # Nested dict AND bare unreplaced shared tensor whose length happens to equal B
                # both fall back cleanly to sequential (no silent duplication of shared extras)!
                class _SharedVecModel(nn.Module):
                    def forward(
                        self, x: Tensor, t: Tensor, y: Tensor, shared: Tensor
                    ) -> Tensor:
                        return x + y + shared.sum()

                cfg_sh = CFGModelWrapper(
                    _SharedVecModel(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                    guidance_interval=(0.4, 0.7),
                    batched=True,
                )
                shared_vec = torch.tensor([3.0, 7.0], device=dev)
                out_sh = cfg_sh(
                    torch.zeros((2, 1), device=dev),
                    torch.tensor([0.1, 0.5], device=dev),
                    y=torch.ones((2, 1), device=dev),
                    shared=shared_vec,
                )
                torch.testing.assert_close(
                    out_sh,
                    torch.tensor([[11.0], [12.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # All-zero padded row in mode="log_prob" stays uniform (not NaN)!
                class _AllZeroRowModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return torch.zeros(
                            (x.shape[0], 3), device=x.device, dtype=x.dtype
                        )

                out_az = CFGModelWrapper(
                    _AllZeroRowModel(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                    mode="log_prob",
                )(x_ml, t_ml, y=y_ml)
                torch.testing.assert_close(
                    out_az,
                    torch.full((2, 3), 1.0 / 3.0, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )

                # Singular uncond outside guidance_interval does NOT leak NaN gradients!
                x_gi = torch.ones((2, 1), device=dev, requires_grad=True)

                class _SingUncondModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        bad = torch.where(
                            (y == 0.0) & (t.view(-1, 1) < 0.4),
                            torch.full_like(x, float("nan")),
                            x + y,
                        )
                        return bad

                out_gi = CFGModelWrapper(
                    _SingUncondModel(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                    guidance_interval=(0.4, 0.7),
                    batched=False,
                )(x_gi, torch.tensor([0.1, 0.5], device=dev), y=torch.ones_like(y_ml))
                (gx_gi,) = torch.autograd.grad(out_gi.sum(), (x_gi,))
                self.assertTrue(torch.isfinite(gx_gi).all())

                class _DictExtraModel(nn.Module):
                    def forward(
                        self, x: Tensor, t: Tensor, y: Tensor, ctx: dict[str, Tensor]
                    ) -> Tensor:
                        return x + y + ctx["bias"]

                # Reserved keys in uncond_kwargs raise ValueError!
                with self.assertRaisesRegex(ValueError, "reserved"):
                    CFGModelWrapper(_DictExtraModel(), uncond_kwargs={"x": None})

                cfg_dict = CFGModelWrapper(
                    _DictExtraModel(),
                    uncond_kwargs={"y": torch.zeros_like(y_ml)},
                    guidance_scale=2.0,
                    batched=True,
                )
                ctx_b = {"bias": torch.tensor([[10.0], [20.0]], device=dev)}
                torch.testing.assert_close(
                    cfg_dict(x_ml, t_ml, y=y_ml, ctx=ctx_b),
                    x_ml + 2.0 * y_ml + ctx_b["bias"],
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_compile_fullgraph_and_zero_cuda_syncs(self) -> None:
        all_cuda = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        try:
            for dev in self._devices():
                for dt in (torch.float16, torch.bfloat16, torch.float32):
                    with self.subTest(device=dev, dtype=dt), torch.random.fork_rng(
                        devices=all_cuda
                    ):
                        torch.manual_seed(7)
                        model = _CountingConditionalModel(dim=4).to(
                            device=dev, dtype=dt
                        )
                        x = torch.randn(4, 4, device=dev, dtype=dt)
                        y_cond = torch.randn(4, 4, device=dev, dtype=dt)
                        y_null = torch.zeros_like(y_cond)
                        t_vec = torch.linspace(0.0, 1.0, 4, device=dev, dtype=dt)

                        cfg = CFGModelWrapper(
                            model=model,
                            guidance_scale=2.0,
                            uncond_kwargs={"y": y_null},
                            guidance_interval=(0.2, 0.8),
                            batched=True,
                        )
                        compiled = torch.compile(
                            cfg, backend="aot_eager", fullgraph=True
                        )
                        out_eager = cfg(x, t_vec, y=y_cond)
                        out_comp = compiled(x, t_vec, y=y_cond)
                        torch.testing.assert_close(
                            out_comp, out_eager, rtol=1e-3, atol=1e-3
                        )

                        if dev == "cuda" and dt == torch.float32:
                            _ = cfg(x, t_vec, y=y_cond)
                            torch.cuda.synchronize()
                            torch.cuda.set_sync_debug_mode("error")
                            try:
                                _ = cfg(x, t_vec, y=y_cond)
                            finally:
                                torch.cuda.set_sync_debug_mode(0)
        finally:
            torch._dynamo.reset()

    def test_state_dict_buffer_names_order_independent_and_edge_branches(self) -> None:
        class _TwoCondModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, a: Tensor, b: Tensor) -> Tensor:
                return x + a + 10.0 * b

        src = CFGModelWrapper(
            model=_TwoCondModel(),
            guidance_scale=0.0,
            uncond_kwargs={"a": torch.ones(2), "b": torch.full((2,), 2.0)},
        )
        dst_reordered = CFGModelWrapper(
            model=_TwoCondModel(),
            guidance_scale=0.0,
            uncond_kwargs={"b": torch.zeros(2), "a": torch.zeros(2)},
        )
        dst_reordered.load_state_dict(src.state_dict(), strict=True)
        out = dst_reordered(
            torch.zeros(2), torch.tensor(0.5), a=torch.zeros(2), b=torch.zeros(2)
        )
        torch.testing.assert_close(out, torch.tensor([21.0, 21.0]))

        dst_renamed = CFGModelWrapper(
            model=_TwoCondModel(),
            guidance_scale=0.0,
            uncond_kwargs={"a": torch.zeros(2), "c": torch.zeros(2)},
        )
        with self.assertRaises(RuntimeError):
            dst_renamed.load_state_dict(src.state_dict(), strict=True)

        # Cover t=(1,) with B>1, 0-D shared extra, non-matching extra, and 0-D x fallback.
        model = _CountingConditionalModel(dim=2)
        cfg = CFGModelWrapper(
            model=model,
            guidance_scale=2.0,
            uncond_kwargs={"y": torch.zeros(2, 2)},
            batched=True,
        )
        out_t1 = cfg(
            torch.ones(2, 2),
            torch.tensor([0.5]),
            y=torch.ones(2, 2),
            aux=torch.tensor(0.5),
        )
        self.assertEqual(out_t1.shape, (2, 2))
        out_bad_t = cfg(
            torch.ones(2, 2),
            torch.tensor([0.5]),
            y=torch.ones(2, 2),
            aux=torch.ones(1, 2),
        )
        self.assertEqual(out_bad_t.shape, (2, 2))
        with self.assertRaises(ValueError):
            CFGModelWrapper(
                model=model, uncond_kwargs={"y": None}, guidance_scale=10**400
            )

    def test_validation_and_defensive_copy(self) -> None:
        model = _CountingConditionalModel(dim=2)
        src_uncond: dict[str, Any] = {"y": None}
        cfg = CFGModelWrapper(model=model, guidance_scale=2.0, uncond_kwargs=src_uncond)
        src_uncond["y"] = torch.ones(2, 2)
        self.assertIsNone(cfg.uncond_kwargs["y"])

        # Missing conditional kwarg in forward() raises ValueError (no silent unconditional no-op)!
        with self.assertRaisesRegex(ValueError, "Missing required conditional"):
            cfg(torch.zeros(2, 2), torch.tensor(0.5))

        # Missing or empty uncond_kwargs must fail loud so guidance never silently no-ops!
        with self.assertRaises(TypeError):
            CFGModelWrapper(model=model, guidance_scale=3.0)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            CFGModelWrapper(model=model, uncond_kwargs={}, guidance_scale=3.0)
        with self.assertRaises(TypeError):
            CFGModelWrapper(model=model, uncond_kwargs=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CFGModelWrapper(model="not_a_module", uncond_kwargs={"y": None})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CFGModelWrapper(model=model, uncond_kwargs={"y": None}, mode=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CFGModelWrapper(model=model, uncond_kwargs={"y": None}, mode="invalid")
        for bad_scale in (True, False, "2.0", object()):
            with self.assertRaises(TypeError):
                CFGModelWrapper(
                    model=model, uncond_kwargs={"y": None}, guidance_scale=bad_scale  # type: ignore[arg-type]
                )
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                CFGModelWrapper(
                    model=model, uncond_kwargs={"y": None}, guidance_scale=bad_val
                )
        with self.assertRaises(TypeError):
            CFGModelWrapper(model=model, uncond_kwargs={1: None})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            CFGModelWrapper(model=model, uncond_kwargs={"y": None}, batched=1)  # type: ignore[arg-type]
        for bad_int_type in ("01", (0.0,), (True, 1.0), (0.0, "1.0")):
            with self.assertRaises(TypeError):
                CFGModelWrapper(
                    model=model,
                    uncond_kwargs={"y": None},
                    guidance_interval=bad_int_type,  # type: ignore[arg-type]
                )
        for bad_int_val in ((-0.1, 1.0), (0.0, 1.1), (0.7, 0.3), (float("nan"), 1.0)):
            with self.assertRaises(ValueError):
                CFGModelWrapper(
                    model=model,
                    uncond_kwargs={"y": None},
                    guidance_interval=bad_int_val,
                )

    def test_unilateral_masks_log_prob_support_and_compiled_vmap(self) -> None:
        from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

        class _AddModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return x + y

        class _RowMeanModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return x + y - y.mean(dim=-1, keepdim=True)

        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. Unilateral -inf in uncond branch (mode="linear"): w=0.5 gives [-inf, 1.5, 1.5]
                #    and softmax [0, 0.5, 0.5] (never NaN!), in both eager & compiled fullgraph!
                x_u = torch.zeros((1, 3), device=dev)
                t_u = torch.tensor(0.5, device=dev)
                y_u = torch.tensor([[float("-inf"), 1.0, 2.0]], device=dev)
                y_c = torch.tensor([[0.0, 2.0, 1.0]], device=dev)
                for batched_flag in (True, False):
                    cfg_uni = CFGModelWrapper(
                        _AddModel(),
                        uncond_kwargs={"y": y_u},
                        guidance_scale=0.5,
                        batched=batched_flag,
                    )
                    out_uni = cfg_uni(x_u, t_u, y=y_c)
                    self.assertTrue(torch.isneginf(out_uni[0, 0]).item())
                    torch.testing.assert_close(
                        out_uni[0, 1:],
                        torch.tensor([1.5, 1.5], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    torch.testing.assert_close(
                        torch.softmax(out_uni, dim=-1),
                        torch.tensor([[0.0, 0.5, 0.5]], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    # Unilateral -inf at w=2.0 -> +inf (not NaN); cond-only -inf at w=0.5 -> -inf!
                    out_w2 = cfg_uni(x_u, t_u, guidance_scale=2.0, y=y_c)
                    self.assertTrue(torch.isposinf(out_w2[0, 0]).item())
                    cfg_ci = CFGModelWrapper(
                        _AddModel(),
                        uncond_kwargs={
                            "y": torch.tensor([[0.0, 2.0, 1.0]], device=dev)
                        },
                        guidance_scale=0.5,
                        batched=batched_flag,
                    )
                    out_ci = cfg_ci(x_u, t_u, y=y_u)
                    self.assertTrue(torch.isneginf(out_ci[0, 0]).item())
                    # Tiny w=1e-50 in FP32 must not underflow 0.0 * (-inf) = NaN!
                    out_tiny_w = cfg_ci(x_u, t_u, guidance_scale=1e-50, y=y_u)
                    self.assertTrue(torch.isneginf(out_tiny_w[0, 0]).item())
                    self.assertTrue(torch.isfinite(out_tiny_w[0, 1:]).all().item())
                    # Finite large opposite-sign +/-3e38 at w=0.5 cancels cleanly to 0.0 (not +inf)!
                    cfg_big = CFGModelWrapper(
                        _AddModel(),
                        uncond_kwargs={
                            "y": torch.tensor([[-3e38, 3e38, 0.0]], device=dev)
                        },
                        guidance_scale=0.5,
                        batched=batched_flag,
                    )
                    out_big = cfg_big(
                        x_u, t_u, y=torch.tensor([[3e38, 3e38, 0.0]], device=dev)
                    )
                    torch.testing.assert_close(
                        out_big,
                        torch.tensor([[0.0, 3e38, 0.0]], device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    try:
                        comp_uni = torch.compile(
                            cfg_uni, backend="aot_eager", fullgraph=True
                        )
                        out_uni_c = comp_uni(x_u, t_u, y=y_c)
                        self.assertTrue(torch.isneginf(out_uni_c[0, 0]).item())
                        torch.testing.assert_close(
                            out_uni_c[0, 1:], out_uni[0, 1:], rtol=1e-6, atol=1e-6
                        )
                    finally:
                        torch._dynamo.reset()

                # 2. mode="log_prob" unilateral zero with non-empty support intersection keeps
                #    exact 0 probability (cond=[0, 1], uncond=[0.5, 0.5], w=0.01 -> [0, 1]),
                #    while disjoint support stays finite on the simplex!
                x_lp = torch.zeros((1, 2), device=dev)
                cfg_lp = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.tensor([[0.5, 0.5]], device=dev)},
                    guidance_scale=0.01,
                    mode="log_prob",
                )
                out_lp = cfg_lp(x_lp, t_u, y=torch.tensor([[0.0, 1.0]], device=dev))
                torch.testing.assert_close(
                    out_lp,
                    torch.tensor([[0.0, 1.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                # Disjoint 3-token support & padded-cond rows preserve exact 0.0 on mutually-zero
                # forbidden token 2 (never leaking mass onto token 2!), and NaN entries propagate!
                x_lp3 = torch.zeros((1, 3), device=dev)
                cfg_dj3 = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.tensor([[1.0, 0.0, 0.0]], device=dev)},
                    guidance_scale=0.5,
                    mode="log_prob",
                )
                out_dj3 = cfg_dj3(
                    x_lp3, t_u, y=torch.tensor([[0.0, 1.0, 0.0]], device=dev)
                )
                torch.testing.assert_close(
                    out_dj3,
                    torch.tensor([[0.5, 0.5, 0.0]], device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                cfg_pad3 = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.tensor([[0.5, 0.5, 0.0]], device=dev)},
                    guidance_scale=2.0,
                    mode="log_prob",
                )
                out_pad3 = cfg_pad3(
                    x_lp3, t_u, y=torch.tensor([[0.0, 0.0, 0.0]], device=dev)
                )
                torch.testing.assert_close(
                    out_pad3,
                    torch.tensor([[0.5, 0.5, 0.0]], device=dev),
                    rtol=1e-6,
                    atol=0.0,
                )
                cfg_nan3 = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.tensor([[0.0, 1.0, 0.0]], device=dev)},
                    guidance_scale=0.5,
                    mode="log_prob",
                )
                out_nan3 = cfg_nan3(
                    x_lp3, t_u, y=torch.tensor([[float("nan"), 1.0, 0.0]], device=dev)
                )
                self.assertTrue(torch.isnan(out_nan3).all().item())
                # w > 1 keeps cond-zero at exact 0; w < 0 keeps uncond-zero at exact 0!
                out_lp_gt1 = cfg_lp(
                    x_lp,
                    t_u,
                    guidance_scale=2.0,
                    y=torch.tensor([[0.0, 1.0]], device=dev),
                )
                torch.testing.assert_close(
                    out_lp_gt1,
                    torch.tensor([[0.0, 1.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                cfg_dj = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.tensor([[0.0, 1.0]], device=dev)},
                    guidance_scale=-1.0,
                    mode="log_prob",
                )
                out_lp_neg = cfg_dj(
                    x_lp,
                    t_u,
                    y=torch.tensor([[0.5, 0.5]], device=dev),
                )
                self.assertEqual(float(out_lp_neg[0, 0].item()), 0.0)

                # 3. Eager & compiled torch.func.vmap(CFGModelWrapper) on PyTorch >= 2.8!
                cfg_vm = CFGModelWrapper(
                    _RowMeanModel(),
                    uncond_kwargs={"y": torch.zeros(3, device=dev)},
                    guidance_scale=2.0,
                    batched=True,
                )
                x_vm = torch.ones((2, 3), device=dev)
                t_vm = torch.tensor([0.5, 0.5], device=dev)
                y_vm = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]], device=dev)
                e_vm = torch.func.vmap(lambda xi, ti, yi: cfg_vm(xi, ti, y=yi))(
                    x_vm, t_vm, y_vm
                )
                torch.testing.assert_close(
                    e_vm,
                    torch.tensor([[-1.0, 1.0, 3.0], [1.0, 1.0, 1.0]], device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                if _TORCH_MAJOR_MINOR >= (2, 4):
                    try:
                        c_vm = torch.compile(
                            lambda xx, tt, yy: torch.func.vmap(
                                lambda xi, ti, yi: cfg_vm(xi, ti, y=yi)
                            )(xx, tt, yy),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        torch.testing.assert_close(
                            c_vm(x_vm, t_vm, y_vm), e_vm, rtol=1e-6, atol=1e-6
                        )
                    finally:
                        torch._dynamo.reset()

                # 4. dynamic=True per-call guidance_scale, mixed-dtype promotions,
                #    batched_extras validation, and sequential-fallback branches!
                cfg_dyn = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": torch.zeros(1, 3, device=dev)},
                    guidance_scale=1.5,
                )
                try:
                    c_dyn = torch.compile(
                        lambda xx, tt, yy, sc: cfg_dyn(xx, tt, guidance_scale=sc, y=yy),
                        backend="aot_eager",
                        fullgraph=True,
                        dynamic=True,
                    )
                    out_d = c_dyn(
                        torch.ones(2, 3, device=dev),
                        torch.tensor([0.5, 0.5], device=dev),
                        torch.full((2, 3), 2.0, device=dev),
                        2.5,
                    )
                    torch.testing.assert_close(
                        out_d,
                        torch.full((2, 3), 6.0, device=dev),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                finally:
                    torch._dynamo.reset()

        # Mixed-dtype promotions (fp32+fp64, fp16+bf16, complex64/complex128),
        # batched_extras TypeError, 0-D x / nested tuple / mismatched-t fallbacks!
        class _MixedDtypeModel(nn.Module):
            def __init__(self, c_dt: torch.dtype, u_dt: torch.dtype) -> None:
                super().__init__()
                self.c_dt = c_dt
                self.u_dt = u_dt

            def forward(self, x: Tensor, t: Tensor, y: Tensor, **kw: object) -> Tensor:
                dt = self.u_dt if float(y.real.sum().item()) == 0.0 else self.c_dt
                return (x + y).to(dtype=dt)

        for c_dt, u_dt, exp_dt in (
            (torch.float64, torch.float32, torch.float64),
            (torch.float16, torch.bfloat16, torch.float32),
        ):
            cm = CFGModelWrapper(
                _MixedDtypeModel(c_dt, u_dt),
                uncond_kwargs={"y": torch.zeros(2, 2)},
                guidance_scale=2.0,
                batched=False,
            )
            out_m = cm(torch.ones(2, 2), torch.tensor([0.5, 0.5]), y=torch.ones(2, 2))
            self.assertEqual(out_m.dtype, exp_dt)
        from flow_matching.utils.cfg_wrapper import _promote_cfg_dtype

        self.assertEqual(
            _promote_cfg_dtype(torch.complex64, torch.float32), torch.complex64
        )
        self.assertEqual(
            _promote_cfg_dtype(torch.complex128, torch.complex64), torch.complex128
        )

        with self.assertRaises(TypeError):
            CFGModelWrapper(
                _AddModel(), uncond_kwargs={"y": torch.zeros(1)}, batched_extras="y"
            )

        class _FlexModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor, **kw: object) -> Tensor:
                return x + y

        cfg_fl = CFGModelWrapper(
            _FlexModel(),
            uncond_kwargs={"y": torch.zeros(1)},
            guidance_scale=2.0,
            batched=True,
        )
        # 0-D x, mismatched t shape (3,), nested tuple extra, and missing-key ValueError
        self.assertEqual(
            cfg_fl(torch.tensor(1.0), torch.tensor(0.5), y=torch.tensor(2.0)).shape,
            (1,),
        )
        self.assertEqual(
            cfg_fl(
                torch.ones(2, 2),
                torch.tensor([0.5, 0.5, 0.5]),
                y=torch.ones(2, 2),
            ).shape,
            (2, 2),
        )
        self.assertEqual(
            cfg_fl(
                torch.ones(2, 2),
                torch.tensor(0.5),
                y=torch.ones(2, 2),
                nested=(torch.zeros(2),),
            ).shape,
            (2, 2),
        )
        with self.assertRaises(ValueError):
            cfg_fl(torch.ones(2, 2), torch.tensor(0.5))
        # Direct _blend_cfg scale=0.0 in log_prob mode & guidance_interval out-of-range dtype cast
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        out_lp0 = _blend_cfg(
            torch.tensor([[0.2, 0.8]]),
            torch.tensor([[0.5, 0.5]]),
            0.0,
            "log_prob",
        )
        torch.testing.assert_close(out_lp0, torch.tensor([[0.5, 0.5]]))
        cfg_gi = CFGModelWrapper(
            _MixedDtypeModel(torch.float32, torch.float64),
            uncond_kwargs={"y": torch.zeros(2, 2)},
            guidance_scale=0.0,
            guidance_interval=(0.2, 0.8),
            batched=False,
        )
        out_gi = cfg_gi(torch.ones(2, 2), torch.tensor([0.9, 0.9]), y=torch.ones(2, 2))
        self.assertEqual(out_gi.dtype, torch.float64)

        # 5. Subnormal positive probabilities in mode="log_prob" (must NOT clamp 3.78e-44
        #    up to finfo.tiny!), dtype-independent w>1 / w<0 zero-denominator limit, and
        #    exact u_cond == u_uncond bitwise parity for 0 < w < 1 in mode="linear"!
        class _SoftmaxModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return y.softmax(dim=-1)

        for dev in self._devices():
            with self.subTest(device=dev):
                c_sub = torch.tensor([[-46.0, 0.0]], device=dev).repeat(2, 1)
                u_sub = torch.tensor([[-100.0, 0.0]], device=dev).repeat(2, 1)
                for batched_flag in (True, False):
                    cfg_sub = CFGModelWrapper(
                        _SoftmaxModel(),
                        uncond_kwargs={"y": u_sub},
                        guidance_scale=2.0,
                        mode="log_prob",
                        guidance_interval=(0.25, 0.75),
                        batched=batched_flag,
                    )
                    out_sub = cfg_sub(
                        torch.zeros(2, 1, device=dev),
                        torch.tensor([0.5, 0.125], device=dev),
                        y=c_sub,
                    )
                    self.assertAlmostEqual(
                        float(out_sub[0, 0].item()), 0.999658934, delta=1e-4
                    )
                    torch.testing.assert_close(
                        out_sub[1], c_sub[1].softmax(dim=-1), rtol=1e-6, atol=1e-6
                    )
                # Subnormal log_prob backward stays finite (detached < finfo.tiny)!
                logits_sub = nn.Parameter(
                    torch.tensor([[-100.0, 0.0], [-46.0, 0.0]], device=dev)
                )

                class _TableSoftmax(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return logits_sub[y].softmax(dim=-1)

                cfg_sub_g = CFGModelWrapper(
                    _TableSoftmax(),
                    uncond_kwargs={"y": torch.tensor([0], device=dev)},
                    guidance_scale=2.0,
                    mode="log_prob",
                )
                out_sub_g = cfg_sub_g(
                    torch.zeros(1, 1, device=dev),
                    torch.tensor([0.5], device=dev),
                    y=torch.tensor([1], device=dev),
                )
                self.assertTrue(out_sub_g.requires_grad)
                (g_sub,) = torch.autograd.grad(out_sub_g[0, 1], (logits_sub,))
                # Uncond row: its only non-negligible path is the subnormal entry, which
                # has no gradient (float64 gives +/-3.35e-4). Cond row: normal entries.
                torch.testing.assert_close(
                    g_sub,
                    torch.tensor([[0.0, 0.0], [-6.819e-4, 6.819e-4]], device=dev),
                    rtol=1e-3,
                    atol=1e-9,
                )
                g_eq = torch.Generator(device=dev).manual_seed(77)
                y_eq = torch.randn(1024, 4, device=dev, generator=g_eq)
                cfg_eq = CFGModelWrapper(
                    _AddModel(),
                    uncond_kwargs={"y": y_eq},
                    guidance_scale=0.3,
                    mode="linear",
                    batched=False,
                )
                out_eq = cfg_eq(
                    torch.zeros_like(y_eq), torch.tensor(0.5, device=dev), y=y_eq
                )
                self.assertTrue(torch.equal(out_eq, y_eq))
                # Equal endpoints keep independent gradients (1 - w, w) even at
                # w = 1 - 2^-27 (near 1.0), while unequal near-1 endpoints stay
                # strictly inside the convex hull!
                u_eq_g = torch.tensor([[3.0, -5.0]], device=dev, requires_grad=True)
                c_eq_g = torch.tensor([[3.0, -5.0]], device=dev, requires_grad=True)
                b_eq_g = _blend_cfg(c_eq_g, u_eq_g, 0.3, "linear")
                self.assertTrue(torch.equal(b_eq_g, c_eq_g))
                gc_eq, gu_eq = torch.autograd.grad(b_eq_g.sum(), (c_eq_g, u_eq_g))
                torch.testing.assert_close(
                    gc_eq, torch.full_like(c_eq_g, 0.3), rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    gu_eq, torch.full_like(u_eq_g, 0.7), rtol=1e-6, atol=1e-6
                )
                u_near1 = torch.tensor([[0.5]], device=dev, requires_grad=True)
                c_near1 = torch.tensor([[0.5]], device=dev, requires_grad=True)
                b_near1 = _blend_cfg(c_near1, u_near1, 1.0 - 2.0**-27, "linear")
                self.assertTrue(torch.equal(b_near1, c_near1))
                gu_near1 = torch.autograd.grad(b_near1.sum() * (2.0**27), u_near1)[0]
                torch.testing.assert_close(
                    gu_near1, torch.ones_like(u_near1), rtol=1e-6, atol=1e-6
                )
                for uu_v, uc_v, w_v, exp_v in (
                    ([[1e8, 1e8]], [[1.0, 0.0]], 1.0 - 1e-8, [[2.0, 1.0]]),
                    ([[2.0**27]], [[1.0]], 1.0 - 2.0**-27, [[2.0]]),
                    ([[2.0**27]], [[1.0]], 1.0 - 2.0**-24, [[9.0]]),
                ):
                    cfg_hull = CFGModelWrapper(
                        _AddModel(),
                        uncond_kwargs={"y": torch.tensor(uu_v, device=dev)},
                        guidance_scale=w_v,
                        mode="linear",
                        batched=False,
                    )
                    out_hull = cfg_hull(
                        torch.zeros_like(torch.tensor(uc_v, device=dev)),
                        torch.tensor(0.5, device=dev),
                        y=torch.tensor(uc_v, device=dev),
                    )
                    torch.testing.assert_close(
                        out_hull,
                        torch.tensor(exp_v, device=dev),
                        rtol=1e-5,
                        atol=1e-5,
                    )
                # Complex tensors in mode="linear" promote complex64+float64 -> complex128
                # cleanly without real-only isneginf crashes, while mode="log_prob" raises TypeError!
                c_cx = torch.tensor(
                    [[1.0 + 2.0j, 3.0 - 1.0j]], dtype=torch.complex64, device=dev
                )
                u_f64 = torch.tensor([[0.5, -0.5]], dtype=torch.float64, device=dev)
                out_cx = _blend_cfg(c_cx, u_f64, 0.5, "linear")
                self.assertEqual(out_cx.dtype, torch.complex128)
                torch.testing.assert_close(
                    out_cx,
                    0.5 * u_f64.to(torch.complex128) + 0.5 * c_cx.to(torch.complex128),
                    rtol=1e-6,
                    atol=1e-6,
                )
                out_cx_ext = _blend_cfg(c_cx, u_f64, 2.0, "linear")
                self.assertEqual(out_cx_ext.dtype, torch.complex128)
                with self.assertRaises(TypeError):
                    _blend_cfg(c_cx, u_f64, 2.0, "log_prob")

                # Nested dict/list/tuple tensors in uncond_kwargs register as persistent
                # buffers so .to(device) moves them cleanly (e.g. UNetModel extra={"label": ...})!
                class _ExtraDictModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, extra: dict) -> Tensor:
                        return x + extra["label"].to(dtype=x.dtype) + extra["pair"][0]

                cfg_nested = CFGModelWrapper(
                    _ExtraDictModel(),
                    uncond_kwargs={
                        "extra": {
                            "label": torch.zeros(1, 2),
                            "pair": (torch.zeros(1, 2), "tag"),
                        }
                    },
                    guidance_scale=2.0,
                ).to(dev)
                out_nested = cfg_nested(
                    torch.ones(1, 2, device=dev),
                    torch.tensor(0.5, device=dev),
                    extra={
                        "label": torch.ones(1, 2, device=dev),
                        "pair": (torch.ones(1, 2, device=dev), "tag"),
                    },
                )
                torch.testing.assert_close(
                    out_nested,
                    torch.full((1, 2), 5.0, device=dev),
                    rtol=1e-6,
                    atol=1e-6,
                )
                self.assertEqual(
                    cfg_nested.uncond_kwargs["extra"]["label"].device.type, dev
                )
                # Missing nested key raises ValueError; dict insertion order & namedtuple stay intact!
                with self.assertRaises(ValueError):
                    cfg_nested(
                        torch.ones(1, 2, device=dev), torch.tensor(0.5, device=dev)
                    )
                from collections import namedtuple

                _Pair = namedtuple("_Pair", ["first", "second"])

                class _OrderedModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, extra: dict) -> Tensor:
                        first_val = next(iter(extra.values()))
                        return x + first_val.first

                cfg_ord = CFGModelWrapper(
                    _OrderedModel(),
                    uncond_kwargs={
                        "extra": {
                            "z_first": _Pair(torch.zeros(1, 2), "a"),
                            "a_second": _Pair(torch.ones(1, 2), "b"),
                        }
                    },
                    guidance_scale=2.0,
                ).to(dev)
                self.assertEqual(
                    list(cfg_ord.uncond_kwargs["extra"].keys()),
                    ["z_first", "a_second"],
                )
                self.assertIsInstance(cfg_ord.uncond_kwargs["extra"]["z_first"], _Pair)
                out_ord = cfg_ord(
                    torch.ones(1, 2, device=dev),
                    torch.tensor(0.5, device=dev),
                    extra={
                        "z_first": _Pair(torch.full((1, 2), 0.5, device=dev), "a"),
                        "a_second": _Pair(torch.ones(1, 2, device=dev), "b"),
                    },
                )
                torch.testing.assert_close(
                    out_ord, torch.full((1, 2), 2.0, device=dev), rtol=1e-6, atol=1e-6
                )

    def test_log_prob_underflowed_zeros_match_float64_logit_oracle(self) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        # float32 softmax rounds tokens ~104 nats below the row max to exact 0;
        # such zeros must NOT hijack guided mass. Oracle: float64 CFG from logits.
        g = torch.Generator().manual_seed(2610)
        lu = torch.randn(128, 4096, generator=g, dtype=torch.float64) * 20.0
        lc = lu + torch.randn(128, 4096, generator=g, dtype=torch.float64)
        for dev in self._devices():
            for w in (1.5, 3.0, -0.5):
                with self.subTest(device=dev, w=w):
                    pu = torch.softmax(lu, -1).float().to(dev)
                    pc = torch.softmax(lc, -1).float().to(dev)
                    zeros = (pu == 0) & (pc > 0) if w > 1.0 else (pc == 0) & (pu > 0)
                    self.assertTrue(bool(zeros.any()))
                    ideal = torch.softmax(
                        (1.0 - w) * torch.log_softmax(lu, -1)
                        + w * torch.log_softmax(lc, -1),
                        -1,
                    )
                    out = _blend_cfg(pc, pu, w, "log_prob").double().cpu()
                    tv = 0.5 * (out - ideal).abs().sum(-1)
                    self.assertLess(float(tv.max()), 1e-4)

    def test_nested_uncond_buffers_keep_state_dict_keys_and_batching(self) -> None:
        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(2, 2)

            def forward(self, x: Tensor, t: Tensor, extra: dict) -> Tensor:
                emb = extra["emb"]
                return self.lin(x) + (0.0 if emb is None else emb)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            model = _Model()
        null = torch.full((3, 2), 5.0)
        cfg = CFGModelWrapper(
            model, uncond_kwargs={"extra": {"emb": null}}, guidance_scale=2.0
        )
        self.assertEqual(len(list(cfg.buffers())), 1)
        self.assertEqual(
            sorted(cfg.state_dict().keys()), ["model.lin.bias", "model.lin.weight"]
        )
        cfg.load_state_dict(
            {f"model.{k}": v for k, v in model.state_dict().items()}, strict=True
        )
        x = torch.randn(3, 2, generator=torch.Generator().manual_seed(1))
        t = torch.full((3,), 0.5)
        with torch.no_grad():
            out = cfg(x, t, extra={"emb": None})
            u_c = model(x, t, extra={"emb": None})
            u_u = model(x, t, extra={"emb": null})
        torch.testing.assert_close(out, u_u + 2.0 * (u_c - u_u), rtol=0.0, atol=1e-6)
        try:
            cfg(x, t)
            raised: Optional[Exception] = None
        except Exception as exc:
            raised = exc
        self.assertIsInstance(raised, ValueError)

    def test_complex_linear_blend_special_values_and_log_prob_type_error(self) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        c = torch.tensor([[1.0 + 2.0j, 3.0 - 1.0j]], dtype=torch.complex64)
        u = torch.tensor([[0.5, -0.5]], dtype=torch.float64)
        out = _blend_cfg(c, u, 2.0, "linear")
        expected = u.to(torch.complex128) + 2.0 * (c.to(torch.complex128) - u)
        torch.testing.assert_close(out, expected, rtol=0.0, atol=1e-6)
        # Complex special values match real path component-wise (inf+0j, not NaN)!
        c_inf = torch.tensor([[complex(float("inf"), 0.0)]], dtype=torch.complex64)
        u_one = torch.tensor([[1.0 + 0.0j]], dtype=torch.complex64)
        out_inf = _blend_cfg(c_inf, u_one, 0.5, "linear")
        self.assertTrue(torch.isposinf(out_inf.real).all().item())
        self.assertEqual(float(out_inf.imag.item()), 0.0)
        try:
            _blend_cfg(c, u, 2.0, "log_prob")
            raised: Optional[Exception] = None
        except Exception as exc:
            raised = exc
        self.assertIsInstance(raised, TypeError)

    def test_unpickles_wrappers_saved_without_nested_uncond_templates(self) -> None:
        # Wrappers pickled before nested ``uncond_kwargs`` templates existed (#261)
        # have no ``_uncond_nested_templates`` table; they must stay usable.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            model = _CountingConditionalModel(dim=3)
            x = torch.randn(4, 3)
            y = torch.randn(4, 3)
        t = torch.tensor(0.4)
        for uncond in ({"y": None}, {"y": torch.zeros(4, 3)}):
            with self.subTest(uncond=sorted(uncond)):
                cfg = CFGModelWrapper(model, uncond_kwargs=uncond, guidance_scale=1.5)
                with torch.no_grad():
                    expected = cfg(x, t, y=y)
                del cfg.__dict__["_uncond_nested_templates"]  # old pickle layout
                restored = pickle.loads(pickle.dumps(cfg))
                try:
                    with torch.no_grad():
                        out = restored(x, t, y=y)
                except AttributeError as exc:
                    self.fail(f"unpickled CFGModelWrapper is not usable: {exc}")
                torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
                self.assertEqual(restored._uncond_nested_templates, {})

        # Legacy pickle with nested tensors in _uncond_non_tensor_kwargs also
        # migrates leaves to non-persistent buffers so .double()/.to() moves them!
        basis_u = torch.eye(3, dtype=torch.float32)
        cfg_nested = CFGModelWrapper(
            _NestedBasisModel(),
            uncond_kwargs={"cond": {"basis": [basis_u]}},
            guidance_scale=1.5,
        )
        # Replicate exact pre-#261 pickle layout (nested value stored as plain kwarg,
        # no _uncond_nested_templates and no nested leaf buffers).
        del cfg_nested.__dict__["_uncond_nested_templates"]
        for bname in [
            n for n in list(cfg_nested._buffers) if n.startswith("_cfg_uncond_buf_")
        ]:
            del cfg_nested._buffers[bname]
        cfg_nested._uncond_non_tensor_kwargs["cond"] = {"basis": [basis_u.clone()]}
        restored_nested = pickle.loads(pickle.dumps(cfg_nested))
        restored_nested.double()
        self.assertEqual(
            restored_nested.uncond_kwargs["cond"]["basis"][0].dtype, torch.float64
        )
        with torch.no_grad():
            out_64 = restored_nested(
                x.double(),
                t.double(),
                cond={"basis": [torch.eye(3, dtype=torch.float64) * 2.0]},
            )
        self.assertEqual(out_64.dtype, torch.float64)
        torch.testing.assert_close(out_64, x.double() * 2.5, rtol=1e-12, atol=1e-12)

    def test_pickle_and_deepcopy_keep_nested_uncond_templates(self) -> None:
        # __setstate__ must only fill a missing table: round trips of current
        # wrappers keep their nested templates and nested leaf buffers.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            model = _NestedExtraModel()
            x = torch.randn(3, 2)
            cond = torch.randn(3, 2)
        t = torch.full((3,), 0.5)
        cases: Any = (
            ({"emb": torch.full((3, 2), 5.0)}, {"emb": cond}),
            ([torch.full((3, 2), -2.0)], [cond]),
            ((torch.full((3, 2), 3.0),), (cond,)),
        )
        for uncond_extra, cond_extra in cases:
            with self.subTest(kind=type(uncond_extra).__name__):
                cfg = CFGModelWrapper(
                    model, uncond_kwargs={"extra": uncond_extra}, guidance_scale=2.0
                )
                with torch.no_grad():
                    expected = cfg(x, t, extra=cond_extra)
                for restored in (pickle.loads(pickle.dumps(cfg)), copy.deepcopy(cfg)):
                    self.assertEqual(list(restored._uncond_nested_templates), ["extra"])
                    with torch.no_grad():
                        out = restored(x, t, extra=cond_extra)
                    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)

    def test_unpickle_keeps_legacy_nested_parameters_live(self) -> None:
        # Pre-#261 wrappers stored nested values by reference: a nested leaf that is
        # a model parameter keeps tracking it (values and gradients) after loading.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            model = _NullEmbModel()
            x = torch.randn(3, 2)
            cond = torch.randn(3, 2)
        t = torch.full((3,), 0.5)
        cfg = CFGModelWrapper(
            model,
            uncond_kwargs={"extra": {"emb": torch.zeros(3, 2)}},
            guidance_scale=2.0,
        )
        del cfg.__dict__["_uncond_nested_templates"]  # pre-#261 pickle layout
        for bname in [
            n for n in list(cfg._buffers) if n.startswith("_cfg_uncond_buf_")
        ]:
            del cfg._buffers[bname]
            cfg._non_persistent_buffers_set.discard(bname)
        cfg._uncond_non_tensor_kwargs["extra"] = {"emb": model.null}
        restored = pickle.loads(pickle.dumps(cfg))
        self.assertIs(restored.uncond_kwargs["extra"]["emb"], restored.model.null)
        with torch.no_grad():
            before = restored(x, t, extra={"emb": cond})
            restored.model.null.add_(1.0)
            after = restored(x, t, extra={"emb": cond})
        # guidance 2.0 gives 2 * u_cond - u_uncond: +1 on the null embedding is -1.
        torch.testing.assert_close(after, before - 1.0, rtol=0.0, atol=1e-6)
        restored(x, t, extra={"emb": cond}).sum().backward()
        grad = restored.model.null.grad
        self.assertIsNotNone(grad)
        torch.testing.assert_close(grad, torch.full((3, 2), -1.0), rtol=0.0, atol=0.0)

    def test_log_prob_float16_underflowed_zeros_match_float64_logit_oracle(
        self,
    ) -> None:
        # float16 softmax rounds tokens below 2**-25 to 0; clamping at float16's
        # smallest positive value prevents underflowed zeros from hijacking mass.
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        g = torch.Generator().manual_seed(2611)
        lu = torch.randn(256, 1024, generator=g, dtype=torch.float64) * 4.0
        lc = lu + torch.randn(256, 1024, generator=g, dtype=torch.float64)
        for dev in self._devices():
            for w in (1.5, 3.0, -0.5):
                with self.subTest(device=dev, w=w):
                    pu = torch.softmax(lu, -1).half().to(dev)
                    pc = torch.softmax(lc, -1).half().to(dev)
                    zeros = (pu == 0) & (pc > 0) if w > 1.0 else (pc == 0) & (pu > 0)
                    self.assertTrue(bool(zeros.any()))
                    ideal = torch.softmax(
                        (1.0 - w) * torch.log_softmax(lu, -1)
                        + w * torch.log_softmax(lc, -1),
                        -1,
                    )
                    out = _blend_cfg(pc, pu, w, "log_prob").double().cpu()
                    tv = 0.5 * (out - ideal).abs().sum(-1)
                    self.assertLess(float(tv.max()), 1e-2)

    def test_log_prob_no_grad_skips_detach_ops_and_extra_repr_shows_config(
        self,
    ) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg
        from torch.utils._python_dispatch import TorchDispatchMode

        class _OpCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.names: list[str] = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                self.names.append(func.overloadpacket.__name__)
                return func(*args, **(kwargs or {}))

        p = torch.tensor([[0.25, 0.75], [0.0, 1.0]])
        with torch.no_grad(), _OpCounter() as rec:
            _blend_cfg(p, p, 2.0, "log_prob")
        self.assertNotIn("detach", rec.names)
        self.assertLessEqual(len(rec.names), 26)

        cfg_r = CFGModelWrapper(
            _CountingConditionalModel(dim=2),
            uncond_kwargs={"y": None},
            guidance_scale=2.5,
            guidance_interval=(0.1, 0.9),
            batched=False,
            mode="log_prob",
            batched_extras=("aux",),
        )
        rep = repr(cfg_r)
        for frag in (
            "guidance_scale=2.5",
            "mode='log_prob'",
            "guidance_interval=(0.1, 0.9)",
            "batched=False",
            "uncond_keys=('y',)",
            "batched_extras=('aux',)",
        ):
            self.assertIn(frag, rep)
        rep_default = repr(
            CFGModelWrapper(_CountingConditionalModel(dim=2), uncond_kwargs={"y": None})
        )
        self.assertNotIn("guidance_interval", rep_default)
        self.assertNotIn("batched", rep_default)

    def test_log_prob_forward_ad_ddp_buffer_order_and_flush_denormal_safety(
        self,
    ) -> None:
        import subprocess
        import sys

        from flow_matching.utils.cfg_wrapper import _blend_cfg
        from torch.autograd import forward_ad

        # 1. Canonical sorted-key buffer registration keeps DDP broadcast slots
        #    identical across ranks regardless of nested dict insertion order!
        m_ddp = _CountingConditionalModel(dim=2)
        cfg_ab = CFGModelWrapper(
            m_ddp,
            uncond_kwargs={
                "cond": {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
            },
        )
        cfg_ba = CFGModelWrapper(
            m_ddp,
            uncond_kwargs={
                "cond": {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
            },
        )
        slots_ab = [(n, float(b.item())) for n, b in cfg_ab.named_buffers()]
        slots_ba = [(n, float(b.item())) for n, b in cfg_ba.named_buffers()]
        self.assertEqual(slots_ab, slots_ba)
        self.assertEqual(list(cfg_ba.uncond_kwargs["cond"].keys()), ["b", "a"])

        # 2. Forward-mode AD (torch.func.jvp AND native forward_ad.make_dual) with
        #    requires_grad=False stays finite on subnormal probabilities!
        for dev in self._devices():
            with self.subTest(device=dev):
                u_f = torch.tensor([[1e-40, 1.0]], device=dev)
                c_f = torch.tensor([[1e-20, 1.0]], device=dev)
                with forward_ad.dual_level():
                    du = forward_ad.make_dual(u_f, torch.ones_like(u_f))
                    out_d = _blend_cfg(c_f, du, 2.0, "log_prob")
                    tang_d = forward_ad.unpack_dual(out_d).tangent
                self.assertIsNotNone(tang_d)
                torch.testing.assert_close(
                    tang_d,
                    torch.tensor([[0.25, -0.25]], device=dev),
                    rtol=1e-4,
                    atol=1e-5,
                )
                jvp_res = torch.func.jvp(
                    lambda uu: _blend_cfg(c_f, uu, 2.0, "log_prob"),
                    (u_f,),
                    (torch.ones_like(u_f),),
                )
                tang_j = jvp_res[1]
                torch.testing.assert_close(
                    tang_j,
                    torch.tensor([[0.25, -0.25]], device=dev),
                    rtol=1e-4,
                    atol=1e-5,
                )
                # jvp(vmap(...)) must not call aten::_unpack_dual on BatchedTensor!
                c_jv = torch.tensor([[0.2, 0.8], [0.3, 0.7]], device=dev)
                u_jv = torch.tensor([[0.4, 0.6], [0.8, 0.2]], device=dev)
                d_jv = torch.tensor([[1.0, -1.0], [1.0, -1.0]], device=dev)
                jv_out = torch.func.jvp(
                    torch.vmap(lambda cc, uu: _blend_cfg(cc, uu, 2.0, "log_prob")),
                    (c_jv, u_jv),
                    (d_jv, d_jv),
                )
                self.assertTrue(torch.isfinite(jv_out[1]).all().item())
        # Compiled outer no_grad + jvp keeps finite subnormal tangents (PyTorch >= 2.4;
        # Dynamo 2.1-2.3 cannot trace torch.func.jvp inside torch.compile).
        from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR

        if _TORCH_MAJOR_MINOR >= (2, 4):
            try:
                torch._dynamo.reset()
                comp_jvp = torch.compile(
                    lambda cc, uu, dd: torch.func.jvp(
                        lambda vv: _blend_cfg(cc, vv, 2.0, "log_prob"), (uu,), (dd,)
                    )[1],
                    backend="aot_eager",
                    fullgraph=True,
                )
                with torch.no_grad():
                    t_comp = comp_jvp(
                        torch.tensor([[1e-20, 1.0]]),
                        torch.tensor([[1e-40, 1.0]]),
                        torch.tensor([[1.0, -1.0]]),
                    )
                torch.testing.assert_close(
                    t_comp, torch.tensor([[-0.25, 0.25]]), rtol=1e-4, atol=1e-5
                )
            finally:
                torch._dynamo.reset()

        # 3. CPU torch.set_flush_denormal(True) in an isolated subprocess must
        #    never produce NaN from log(0) on exact-zero probabilities!
        ftz_script = (
            "import torch\n"
            "from flow_matching.utils.cfg_wrapper import _blend_cfg\n"
            "torch.set_flush_denormal(True)\n"
            "for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):\n"
            "    pc = torch.tensor([[0.1, 0.9]], dtype=dt)\n"
            "    pu = torch.tensor([[0.0, 1.0]], dtype=dt)\n"
            "    out = _blend_cfg(pc, pu, 2.0, 'log_prob')\n"
            "    assert torch.isfinite(out).all(), (dt, out)\n"
            "    d0 = torch.tensor([[1.0, 0.0]], dtype=dt)\n"
            "    d1 = torch.tensor([[0.0, 1.0]], dtype=dt)\n"
            "    mid = _blend_cfg(d0, d1, 0.5, 'log_prob')\n"
            "    assert torch.allclose(mid.float(), torch.tensor([[0.5, 0.5]]), atol=1e-2), (dt, mid)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", ftz_script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_log_prob_zero_placeholder_ftz_compile_trace_and_uncond_only_grad(
        self,
    ) -> None:
        import platform
        import subprocess
        import sys

        from flow_matching.utils.cfg_wrapper import _blend_cfg
        from torch.autograd import forward_ad

        # Oracle: an exact float32 zero takes the placeholder log(2**-149), so with
        # u = [0, 1], c = [c0, 1] and w = 1.5 token 0 gets
        # sigmoid(-0.5 * log(2**-149) + 1.5 * log(c0)) (about 0.46 for c0 = 1e-15).
        pc = torch.tensor([[1e-15, 1.0]])
        pu = torch.tensor([[0.0, 1.0]])
        g0 = -0.5 * math.log(2.0**-149) + 1.5 * math.log(float(pc[0, 0]))
        p0 = 1.0 / (1.0 + math.exp(-g0))
        expected = torch.tensor([[p0, 1.0 - p0]])
        torch.testing.assert_close(
            _blend_cfg(pc, pu, 1.5, "log_prob"), expected, rtol=1e-5, atol=0.0
        )

        # Compiled CPU graphs take the flush-to-zero-safe branch: same values, and
        # finite gradients at the exact zero.
        try:
            torch._dynamo.reset()
            comp = torch.compile(
                lambda cc, uu: _blend_cfg(cc, uu, 1.5, "log_prob"),
                backend="aot_eager",
                fullgraph=True,
            )
            torch.testing.assert_close(comp(pc, pu), expected, rtol=1e-5, atol=0.0)
            # Exact zeros on both sides (row 1 has a masked cond zero).
            pc2 = torch.tensor([[1e-15, 1.0], [0.0, 1.0]])
            pu2 = torch.tensor([[0.0, 1.0], [0.5, 0.5]])
            sel = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            a_c, b_c = pc2.clone().requires_grad_(), pu2.clone().requires_grad_()
            a_e, b_e = pc2.clone().requires_grad_(), pu2.clone().requires_grad_()
            grads_c = torch.autograd.grad((comp(a_c, b_c) * sel).sum(), (a_c, b_c))
            grads_e = torch.autograd.grad(
                (_blend_cfg(a_e, b_e, 1.5, "log_prob") * sel).sum(), (a_e, b_e)
            )
            for g_c, g_e in zip(grads_c, grads_e):
                self.assertTrue(torch.isfinite(g_c).all().item())
                torch.testing.assert_close(g_c, g_e, rtol=1e-5, atol=1e-12)
        finally:
            torch._dynamo.reset()

        # Only the uncond probabilities require grad: the subnormal entry still gets
        # no gradient (hand-computed: [0, -0.25]).
        c_s = torch.tensor([[1e-20, 1.0]])
        u_s = torch.tensor([[1e-40, 1.0]], requires_grad=True)
        (g_u,) = torch.autograd.grad(_blend_cfg(c_s, u_s, 2.0, "log_prob")[0, 1], u_s)
        torch.testing.assert_close(
            g_u, torch.tensor([[0.0, -0.25]]), rtol=1e-5, atol=0.0
        )

        # A torch.jit.trace recorded under no_grad keeps the zero-gradient rule.
        jit_trace = getattr(torch.jit, "trace", None)
        if callable(jit_trace):

            class _Blend(nn.Module):
                def forward(self, cc: Tensor, uu: Tensor) -> Tensor:
                    return _blend_cfg(cc, uu, 2.0, "log_prob")

            with torch.no_grad():
                traced = jit_trace(_Blend(), (c_s, u_s.detach()), check_trace=False)
            u_t = u_s.detach().clone().requires_grad_()
            (g_t,) = torch.autograd.grad(traced(c_s, u_t)[0, 1], u_t)
            torch.testing.assert_close(
                g_t, torch.tensor([[0.0, -0.25]]), rtol=1e-5, atol=0.0
            )

        # torch.compile falls back to eager for forward-AD dual inputs on PyTorch
        # versions that refuse them; no separately compiled helper may drop the
        # tangent of a dual uncond input that follows a plain cond input.
        calls = []

        def _primal_only(gm: Any, example_inputs: Any) -> Any:
            calls.append(1)

            def run(*args: Any) -> Any:
                return gm(
                    *(
                        forward_ad.unpack_dual(a).primal if isinstance(a, Tensor) else a
                        for a in args
                    )
                )

            return run

        try:
            torch._dynamo.reset()
            with forward_ad.dual_level():
                probe = torch.compile(lambda v: v * 2.0, backend=_primal_only)
                probe(forward_ad.make_dual(torch.ones(2), torch.ones(2)))
                refuses_duals = not calls
                if refuses_duals:
                    torch._dynamo.reset()
                    comp_d = torch.compile(
                        lambda cc, uu: _blend_cfg(cc, uu, 2.0, "log_prob"),
                        backend=_primal_only,
                    )
                    d_u = torch.tensor([[1.0, -1.0]])
                    u_o = torch.tensor([[0.3, 0.7]])
                    c_o = torch.tensor([[0.2, 0.8]])
                    out_d = comp_d(c_o, forward_ad.make_dual(u_o, d_u))
                    tan_c = forward_ad.unpack_dual(out_d).tangent
                    out_e = _blend_cfg(
                        c_o, forward_ad.make_dual(u_o, d_u), 2.0, "log_prob"
                    )
                    tan_e = forward_ad.unpack_dual(out_e).tangent
                    self.assertIsNotNone(tan_c)
                    torch.testing.assert_close(tan_c, tan_e, rtol=1e-6, atol=1e-7)
        finally:
            torch._dynamo.reset()

        # Flush-to-zero (isolated subprocess): eager, a compiled graph warmed up without
        # it, and a jit.trace recorded without it all keep the placeholder value.
        ftz_script = (
            "import math, torch\n"
            "from flow_matching.utils.cfg_wrapper import _blend_cfg\n"
            "pc = torch.tensor([[1e-15, 1.0]]); pu = torch.tensor([[0.0, 1.0]])\n"
            "g0 = -0.5 * math.log(2.0**-149) + 1.5 * math.log(float(pc[0, 0]))\n"
            "p0 = 1.0 / (1.0 + math.exp(-g0))\n"
            "exp = torch.tensor([[p0, 1.0 - p0]])\n"
            "f = lambda c, u: _blend_cfg(c, u, 1.5, 'log_prob')\n"
            "comp = torch.compile(f, backend='aot_eager', fullgraph=True)\n"
            "comp(pc, pu)\n"
            "traced = None\n"
            "if hasattr(torch.jit, 'trace'):\n"
            "    class B(torch.nn.Module):\n"
            "        def forward(self, c, u):\n"
            "            return f(c, u)\n"
            "    traced = torch.jit.trace(B(), (pc, pu), check_trace=False)\n"
            "ok = torch.set_flush_denormal(True)\n"
            "print('ftz', ok)\n"
            "if ok:\n"
            "    outs = [f(pc, pu), comp(pc, pu)] + ([traced(pc, pu)] if traced else [])\n"
            "    for out in outs:\n"
            "        torch.testing.assert_close(out, exp, rtol=1e-5, atol=0.0)\n"
            "    pc2 = torch.tensor([[1e-15, 1.0], [0.0, 1.0]])\n"
            "    pu2 = torch.tensor([[0.0, 1.0], [0.5, 0.5]])\n"
            "    a = pc2.clone().requires_grad_(); b = pu2.clone().requires_grad_()\n"
            "    grads = torch.autograd.grad(f(a, b)[:, 0].sum(), (a, b))\n"
            "    assert all(torch.isfinite(g).all() for g in grads), grads\n"
            "    torch.set_flush_denormal(False)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", ftz_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        if platform.machine().lower() in ("x86_64", "amd64"):
            self.assertIn("ftz True", res.stdout)

    def test_log_prob_make_fx_trace_keeps_zero_gradient_rule_and_ftz_placeholder(
        self,
    ) -> None:
        import platform
        import subprocess
        import sys

        from torch.autograd import forward_ad
        from torch.fx.experimental.proxy_tensor import make_fx

        class _Passthrough(nn.Module):
            def forward(
                self, x: Tensor, t: Tensor, y: Optional[Tensor] = None
            ) -> Tensor:
                return x if y is None else y

        cfg = CFGModelWrapper(
            _Passthrough(),
            {"y": None},
            guidance_scale=2.0,
            mode="log_prob",
            batched=False,
        )

        def f(c: Tensor, u: Tensor) -> Tensor:
            out: Tensor = cfg(u, u.new_zeros(()), y=c)
            return out

        # The graph is traced under no_grad at ordinary probabilities and replayed
        # with u[0] = 2**-144 (subnormal float32). Both guided logits are 0, so
        # out = [0.5, 0.5]; the zero-gradient rule gives d out[0, 1] / d u = [0, -0.25]
        # and the JVP along du = [1, -1] is [-0.25, 0.25] (hand-computed).
        c0 = torch.tensor([[0.25, 0.75]])
        u0 = torch.tensor([[0.375, 0.625]])
        c2 = torch.tensor([[2.0**-72, 1.0]])
        u2 = torch.tensor([[2.0**-144, 1.0]])
        du = torch.tensor([[1.0, -1.0]])
        for mode in ("real", "fake", "symbolic"):
            with self.subTest(tracing_mode=mode):
                # pre_dispatch keeps aten.detach in the graph (PyTorch 2.16 turns it
                # into aten.alias otherwise, also on main).
                with torch.no_grad():
                    gm = make_fx(f, tracing_mode=mode, pre_dispatch=True)(c0, u0)
                u_g = u2.clone().requires_grad_()
                (g,) = torch.autograd.grad(gm(c2, u_g)[0, 1], u_g)
                torch.testing.assert_close(
                    g, torch.tensor([[0.0, -0.25]]), rtol=1e-6, atol=0.0
                )
                with forward_ad.dual_level():
                    out_d = gm(c2, forward_ad.make_dual(u2, du))
                    tan = forward_ad.unpack_dual(out_d).tangent
                self.assertIsNotNone(tan)
                torch.testing.assert_close(
                    tan, torch.tensor([[-0.25, 0.25]]), rtol=1e-6, atol=0.0
                )

        # Flush-to-zero replay (isolated subprocess) of graphs traced with it off, with
        # and without pre_dispatch. An exact zero takes the placeholder log(2**-149), so
        # c = [2**-75, 1], u = [0, 1] give logits [-log 2, 0] and out = [1/3, 2/3].
        ftz_script = (
            "import torch\n"
            "from torch.fx.experimental.proxy_tensor import make_fx\n"
            "from flow_matching.utils import CFGModelWrapper\n"
            "class P(torch.nn.Module):\n"
            "    def forward(self, x, t, y=None):\n"
            "        return x if y is None else y\n"
            "cfg = CFGModelWrapper(P(), {'y': None}, guidance_scale=2.0,\n"
            "                      mode='log_prob', batched=False)\n"
            "f = lambda c, u: cfg(u, u.new_zeros(()), y=c)\n"
            "c0 = torch.tensor([[0.25, 0.75]]); u0 = torch.tensor([[0.375, 0.625]])\n"
            "graphs = []\n"
            "for pre in (False, True):\n"
            "    for mode in ('real', 'fake', 'symbolic'):\n"
            "        with torch.no_grad():\n"
            "            graphs.append(make_fx(f, tracing_mode=mode, pre_dispatch=pre)(c0, u0))\n"
            "ok = torch.set_flush_denormal(True)\n"
            "print('ftz', ok)\n"
            "if ok:\n"
            "    c1 = torch.tensor([[2.0**-75, 1.0]]); u1 = torch.tensor([[0.0, 1.0]])\n"
            "    exp = torch.tensor([[1.0 / 3.0, 2.0 / 3.0]])\n"
            "    for out in [f(c1, u1)] + [gm(c1, u1) for gm in graphs]:\n"
            "        torch.testing.assert_close(out, exp, rtol=1e-6, atol=0.0)\n"
            "    torch.set_flush_denormal(False)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", ftz_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
        if platform.machine().lower() in ("x86_64", "amd64"):
            self.assertIn("ftz True", res.stdout)

    def test_log_prob_extreme_guidance_scale_and_interval_grad_isolation(
        self,
    ) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        class _SoftmaxAddModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return (x + y).softmax(dim=-1)

        class _NearOneProbModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                p = x * y + (1.0 - y) * 0.5
                return torch.cat((p, 1.0 - p), dim=1)

        for dev in self._devices():
            with self.subTest(device=dev):
                # 0. Near w = 1 (w = 1 +- 2^-27) in float32 mode="log_prob" preserves
                #    exact (1 - w) VJP and JVP (approx -+0.25, NOT 0.0)!
                for sign in (1.0, -1.0):
                    w_n1 = 1.0 + sign * (2.0**-27)
                    for batched_n1 in (False, True):
                        cfg_n1 = CFGModelWrapper(
                            _NearOneProbModel(),
                            uncond_kwargs={"y": torch.ones(1, 1, device=dev)},
                            guidance_scale=w_n1,
                            mode="log_prob",
                            batched=batched_n1,
                        )
                        x_n1 = torch.full(
                            (1, 1), 2.0**-27, device=dev, requires_grad=True
                        )
                        y_c0 = torch.zeros(1, 1, device=dev)
                        t_n1 = torch.tensor(0.5, device=dev)
                        out_n1 = cfg_n1(x_n1, t_n1, y=y_c0)
                        (gx_n1,) = torch.autograd.grad(out_n1[0, 0], (x_n1,))
                        expected_g = -0.25 * sign
                        self.assertAlmostEqual(
                            float(gx_n1.item()), expected_g, delta=1e-4
                        )
                        jvp_n1 = torch.func.jvp(
                            lambda xx: cfg_n1(xx, t_n1, y=y_c0)[0, 0],
                            (x_n1.detach(),),
                            (torch.ones_like(x_n1),),
                        )
                        self.assertAlmostEqual(
                            float(jvp_n1[1].item()), expected_g, delta=1e-4
                        )

                # 0b. Finite softmax(x) with guidance_interval=(0.25, 0.75) and huge
                #     w = 2^122 must not leak NaN from an artificial inactive log gap!
                cfg_h122 = CFGModelWrapper(
                    _SoftmaxAddModel(),
                    uncond_kwargs={"y": torch.zeros(2, 2, device=dev)},
                    guidance_scale=float(2**122),
                    guidance_interval=(0.25, 0.75),
                    mode="log_prob",
                    batched=False,
                )
                x_h122 = torch.tensor(
                    [[0.0, 0.0], [1.0, 2.0]], device=dev, requires_grad=True
                )
                out_h122 = cfg_h122(
                    x_h122,
                    torch.tensor([0.5, 0.875], device=dev),
                    y=torch.zeros(2, 2, device=dev),
                )
                (gx_h122,) = torch.autograd.grad(out_h122[1, 0], (x_h122,))
                torch.testing.assert_close(
                    gx_h122[1],
                    torch.tensor([0.19661193, -0.19661193], device=dev),
                    rtol=1e-5,
                    atol=1e-6,
                )
                # 1. Extreme |guidance_scale| in mode="log_prob" centers diff before
                #    multiplying so softmax never sees (+inf) - (+inf) = NaN!
                for dt, w_big in (
                    (torch.float32, 1e37),
                    (torch.float64, 1e307),
                ):
                    u_pos = torch.tensor([[1e-30, 1.0]], dtype=dt, device=dev)
                    c_pos = torch.tensor(
                        [[0.75, 0.25]], dtype=dt, device=dev, requires_grad=True
                    )
                    out_p = _blend_cfg(c_pos, u_pos, w_big, "log_prob")
                    torch.testing.assert_close(
                        out_p,
                        torch.tensor([[1.0, 0.0]], dtype=dt, device=dev),
                        rtol=0.0,
                        atol=1e-6,
                    )
                    (gc_p,) = torch.autograd.grad(out_p[0, 0], (c_pos,))
                    self.assertTrue(torch.isfinite(gc_p).all().item())

                    # Negative extreme scale: c has tiny mass on token 0, u has larger
                    # mass -> -w * (log_c - log_u) pushes token 0 to 1.0 cleanly.
                    out_n = _blend_cfg(u_pos, c_pos.detach(), -w_big, "log_prob")
                    torch.testing.assert_close(
                        out_n,
                        torch.tensor([[1.0, 0.0]], dtype=dt, device=dev),
                        rtol=0.0,
                        atol=1e-6,
                    )

                    # Genuine NaN still propagates at extreme scale!
                    c_nan = torch.tensor([[float("nan"), 0.5]], dtype=dt, device=dev)
                    self.assertTrue(
                        torch.isnan(_blend_cfg(c_nan, u_pos, w_big, "log_prob"))
                        .all()
                        .item()
                    )

                # Scale > float32 finfo.max (1e40) on equal [0.5, 0.5] stays [0.5, 0.5]
                # (no inf * 0 = NaN), and empty last axis (2, 0) stays empty!
                eq_p = torch.tensor([[0.5, 0.5]], device=dev)
                torch.testing.assert_close(
                    _blend_cfg(eq_p, eq_p, 1e40, "log_prob"),
                    eq_p,
                    rtol=0.0,
                    atol=1e-6,
                )
                emp_p = torch.empty(2, 0, device=dev)
                for w_emp in (1e37, -1e37):
                    try:
                        out_emp = _blend_cfg(emp_p, emp_p, w_emp, "log_prob")
                    except IndexError as exc:
                        self.fail(f"empty last axis raised {exc!r}")
                    self.assertEqual(tuple(out_emp.shape), (2, 0))

                # 2. guidance_interval preserves exact cross-sample (batched=False)
                #    and cross-feature gradients while isolating downstream blend
                #    overflows (finite model Jacobian with matched inactive masks)!
                class _BatchMeanModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return x.mean(dim=0, keepdim=True).expand_as(x) + y

                class _FlipModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return x.flip(-1) + y

                x_bm = torch.tensor(
                    [[1.0, -1.0], [3.0, 1.0], [0.0, 2.0]],
                    dtype=torch.float64,
                    device=dev,
                    requires_grad=True,
                )
                for w_bm in (0.0, 2.0):
                    cfg_bm = CFGModelWrapper(
                        _BatchMeanModel(),
                        uncond_kwargs={"y": torch.ones_like(x_bm)},
                        guidance_scale=w_bm,
                        guidance_interval=(0.2, 0.8),
                        mode="linear",
                        batched=False,
                    )
                    out_bm = cfg_bm(
                        x_bm,
                        torch.tensor([0.5, 0.9, 0.9], dtype=torch.float64, device=dev),
                        y=torch.zeros_like(x_bm),
                    )
                    (g_bm,) = torch.autograd.grad(out_bm[0, 0], (x_bm,))
                    self.assertAlmostEqual(
                        float(g_bm[1, 0].item()), 1.0 / 3.0, places=12
                    )

                for batched_fl in (False, True):
                    x_fl = torch.tensor(
                        [[1.0, 2.0], [3.0, 4.0]],
                        dtype=torch.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    cfg_fl = CFGModelWrapper(
                        _FlipModel(),
                        uncond_kwargs={"y": torch.ones_like(x_fl)},
                        guidance_scale=2.0,
                        guidance_interval=(0.2, 0.8),
                        mode="linear",
                        batched=batched_fl,
                    )
                    out_fl = cfg_fl(
                        x_fl,
                        torch.tensor(
                            [[0.5, 0.9], [0.5, 0.9]], dtype=torch.float64, device=dev
                        ),
                        y=torch.zeros_like(x_fl),
                    )
                    (g_fl,) = torch.autograd.grad(out_fl[0, 0], (x_fl,))
                    self.assertAlmostEqual(float(g_fl[0, 1].item()), 1.0, places=12)

                # Constant NaN on an inactive unconditional row stays isolated by the
                # matched safe_cond/safe_uncond downstream mask (both modes & batching).
                class _AddYModel(nn.Module):
                    def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                        return x + y

                yc = torch.tensor([[0.2, 0.8], [0.3, 0.7]], device=dev)
                yu = torch.tensor(
                    [[0.4, 0.6], [float("nan"), float("nan")]], device=dev
                )
                t_mix = torch.tensor([0.5, 0.9], device=dev)
                for mode in ("linear", "log_prob"):
                    for batched in (False, True):
                        cfg = CFGModelWrapper(
                            _AddYModel(),
                            uncond_kwargs={"y": yu},
                            guidance_scale=2.0,
                            guidance_interval=(0.2, 0.8),
                            mode=mode,
                            batched=batched,
                        )
                        x_in = torch.zeros(2, 2, device=dev, requires_grad=True)
                        out = cfg(x_in, t_mix, y=yc)
                        torch.testing.assert_close(out[1], yc[1], rtol=1e-6, atol=1e-6)
                        (gx,) = torch.autograd.grad(out[1, 0], (x_in,))
                        torch.testing.assert_close(
                            gx[1],
                            torch.tensor([1.0, 0.0], device=dev),
                            rtol=1e-5,
                            atol=1e-6,
                        )
                        dx = torch.tensor([[0.0, 0.0], [1.0, -1.0]], device=dev)
                        jvp_out = torch.func.jvp(
                            lambda xx: cfg(xx, t_mix, y=yc),
                            (torch.zeros(2, 2, device=dev),),
                            (dx,),
                        )
                        torch.testing.assert_close(
                            jvp_out[1][1], dx[1], rtol=1e-5, atol=1e-6
                        )

        # Compiled fullgraph=True with guidance_interval and huge w = 2^122 keeps
        # exact finite inactive-row gradients!
        try:
            torch._dynamo.reset()
            cfg_c = CFGModelWrapper(
                _SoftmaxAddModel(),
                uncond_kwargs={"y": torch.zeros(2, 2)},
                guidance_scale=float(2**122),
                guidance_interval=(0.25, 0.75),
                mode="log_prob",
                batched=True,
            )
            comp_cfg = torch.compile(
                lambda xx, tt, yy: cfg_c(xx, tt, y=yy),
                backend="aot_eager",
                fullgraph=True,
            )
            x_c = torch.tensor([[0.0, 0.0], [1.0, 2.0]], requires_grad=True)
            out_c = comp_cfg(x_c, torch.tensor([0.5, 0.875]), torch.zeros(2, 2))
            (gx_c,) = torch.autograd.grad(out_c[1, 0], (x_c,))
            torch.testing.assert_close(
                gx_c[1], torch.tensor([0.19661193, -0.19661193]), rtol=1e-5, atol=1e-6
            )
        finally:
            torch._dynamo.reset()

    def test_log_prob_zero_dim_outputs_and_class_varying_interval_masks(
        self,
    ) -> None:
        class _OneClassModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Optional[Tensor]) -> Tensor:
                return torch.ones((), device=x.device)

        class _LabelProbModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return x + y

        class _SoftmaxPlusLabelModel(nn.Module):
            def forward(self, x: Tensor, t: Tensor, y: Tensor) -> Tensor:
                return x.softmax(dim=-1) + y

        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. A 0-D log_prob output is a one-class distribution: exactly 1.0
                #    at every scale, inside and outside guidance_interval.
                for w0 in (0.75, 2.0, -2.0, 1e37):
                    for interval in ((0.0, 1.0), (0.2, 0.8)):
                        cfg0 = CFGModelWrapper(
                            _OneClassModel(),
                            uncond_kwargs={"y": None},
                            guidance_scale=w0,
                            guidance_interval=interval,
                            mode="log_prob",
                            batched=False,
                        )
                        try:
                            out0 = cfg0(
                                torch.zeros(3, device=dev),
                                torch.tensor(0.5, device=dev),
                                y=torch.zeros(3, device=dev),
                            )
                        except IndexError as exc:
                            self.fail(f"0-D log_prob output raised {exc!r}")
                        self.assertEqual(tuple(out0.shape), ())
                        self.assertEqual(float(out0.item()), 1.0)

                # 2. Class-varying times at the scales below (the softmax blend runs;
                #    w = 0 skips it and does not renormalize): with no conditional mass
                #    on inactive classes, the output is exact over the active classes:
                #    p ~ u^(1 - w) * c^w (hand-computed oracle).
                yc = torch.tensor(
                    [[0.6, 0.4, 0.0], [0.0, 1.0, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                )
                yu = torch.tensor(
                    [[0.3, 0.5, 0.2], [0.0, 1.0, 0.0]],
                    dtype=torch.float64,
                    device=dev,
                )
                t_cls = torch.tensor(
                    [[0.5, 0.5, 0.9], [0.9, 0.5, 0.9]],
                    dtype=torch.float64,
                    device=dev,
                )
                for w_cls in (0.75, 2.0, -2.0):
                    e0 = 0.3 ** (1.0 - w_cls) * 0.6**w_cls
                    e1 = 0.5 ** (1.0 - w_cls) * 0.4**w_cls
                    expected = torch.tensor(
                        [[e0 / (e0 + e1), e1 / (e0 + e1), 0.0], [0.0, 1.0, 0.0]],
                        dtype=torch.float64,
                        device=dev,
                    )
                    for batched_cls in (False, True):
                        cfg_cls = CFGModelWrapper(
                            _LabelProbModel(),
                            uncond_kwargs={"y": yu},
                            guidance_scale=w_cls,
                            guidance_interval=(0.2, 0.8),
                            mode="log_prob",
                            batched=batched_cls,
                        )
                        out_cls = cfg_cls(
                            torch.zeros(2, 3, dtype=torch.float64, device=dev),
                            t_cls,
                            y=yc,
                        )
                        torch.testing.assert_close(
                            out_cls, expected, rtol=1e-12, atol=1e-12
                        )

                # 3. A row with no active class blends matched constants, so a NaN
                #    conditional entry there cannot reach the other entries' gradients
                #    (d out[1, 0] / d x[1] is the softmax Jacobian [0.25, -0.25]).
                nan_c = torch.tensor([[0.0, 0.0], [0.0, float("nan")]], device=dev)
                for batched_nan in (False, True):
                    cfg_nan = CFGModelWrapper(
                        _SoftmaxPlusLabelModel(),
                        uncond_kwargs={"y": torch.zeros(2, 2, device=dev)},
                        guidance_scale=2.0,
                        guidance_interval=(0.2, 0.8),
                        mode="log_prob",
                        batched=batched_nan,
                    )
                    x_nan = torch.zeros(2, 2, device=dev, requires_grad=True)
                    out_nan = cfg_nan(
                        x_nan, torch.tensor([0.5, 0.9], device=dev), y=nan_c
                    )
                    self.assertEqual(float(out_nan[1, 0].item()), 0.5)
                    (g_nan,) = torch.autograd.grad(out_nan[1, 0], (x_nan,))
                    torch.testing.assert_close(
                        g_nan[1],
                        torch.tensor([0.25, -0.25], device=dev),
                        rtol=0.0,
                        atol=1e-7,
                    )

    def test_log_prob_extreme_scale_derivatives_and_centering_edges(self) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        for dev in self._devices():
            with self.subTest(device=dev):
                # 1. |w| above float32 finfo.max keeps the full scale in derivatives:
                #    d q0 / d c0 = w * q0 * q1 / c0 = w / 2 for c = u = [0.5, 0.5]
                #    (a 2^-64 cotangent keeps the exact value representable).
                c_eq = torch.tensor([[0.5, 0.5]], device=dev)
                u_eq = torch.tensor([[0.5, 0.5]], device=dev)
                cot = torch.tensor(2.0**-64, device=dev)
                for w_x in (1e39, 1e40, -1e40):
                    c_g = c_eq.clone().requires_grad_(True)
                    q_x = _blend_cfg(c_g, u_eq, w_x, "log_prob")
                    torch.testing.assert_close(q_x, c_eq, rtol=0.0, atol=0.0)
                    (g_x,) = torch.autograd.grad(q_x[0, 0], (c_g,), grad_outputs=cot)
                    exp_g = 0.5 * w_x * 2.0**-64
                    torch.testing.assert_close(
                        g_x,
                        torch.tensor([[exp_g, -exp_g]], device=dev),
                        rtol=1e-6,
                        atol=0.0,
                    )
                    jvp_x = torch.func.jvp(
                        lambda cc: _blend_cfg(cc, u_eq, w_x, "log_prob")[0, 0],
                        (c_eq,),
                        (torch.tensor([[2.0**-64, 0.0]], device=dev),),
                    )
                    self.assertAlmostEqual(
                        float(jvp_x[1].item()) / exp_g, 1.0, delta=1e-6
                    )
                # Winning coordinates at |w| = 1e39 in every float32-accumulated dtype.
                for dt_w in (torch.float32, torch.float16, torch.bfloat16):
                    c_w = torch.tensor([[0.75, 0.25]], dtype=dt_w, device=dev)
                    u_w = torch.tensor([[0.5, 0.5]], dtype=dt_w, device=dev)
                    for w_w, exp_w in ((1e39, [1.0, 0.0]), (-1e39, [0.0, 1.0])):
                        torch.testing.assert_close(
                            _blend_cfg(c_w, u_w, w_w, "log_prob"),
                            torch.tensor([exp_w], dtype=dt_w, device=dev),
                            rtol=0.0,
                            atol=0.0,
                        )

                # 2. Masked classes never set the shift: a float16 zero clamps at
                #    2^-24 while the float32 uncond zero clamps at 2^-149, so the
                #    masked class has the largest log gap (86.6) but must stay out.
                c_mix = torch.tensor(
                    [[0.75, 0.25, 0.0]], dtype=torch.float16, device=dev
                )
                u_mix = torch.tensor([[1e-30, 1.0, 0.0]], device=dev)
                torch.testing.assert_close(
                    _blend_cfg(c_mix, u_mix, 1e38, "log_prob"),
                    torch.tensor([[1.0, 0.0, 0.0]], device=dev),
                    rtol=0.0,
                    atol=0.0,
                )

                # 3. Just below finfo(float32).max * 1e-2 the uncentered product
                #    3.35e36 * log(1 / 2^-148) = 3.44e38 overflows: centering is on.
                c_th = torch.tensor([[1.0 - 2.0**-24, 2.0**-24]], device=dev)
                u_th = torch.tensor([[2.0**-148, 1.0]], device=dev)
                torch.testing.assert_close(
                    _blend_cfg(c_th, u_th, 3.35e36, "log_prob"),
                    torch.tensor([[1.0, 0.0]], device=dev),
                    rtol=0.0,
                    atol=0.0,
                )

    def test_log_prob_near_one_anchor_band(self) -> None:
        from flow_matching.utils.cfg_wrapper import _blend_cfg

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(309)
            logits = torch.randn(2, 64, 16, dtype=torch.float64)
        for dev in self._devices():
            with self.subTest(device=dev):
                pc = logits[0].softmax(dim=-1).float().to(dev)
                pu = logits[1].softmax(dim=-1).float().to(dev)
                lc, lu = pc.log(), pu.log()
                # Ordinary scales away from w = 1 keep the original evaluation order
                # bit for bit (fixed-seed sampling with these posteriors reproduces).
                for w_o in (0.75, 0.9, 1.1, 1.25, 1.4):
                    torch.testing.assert_close(
                        _blend_cfg(pc, pu, w_o, "log_prob"),
                        torch.softmax(lu + w_o * (lc - lu), dim=-1),
                        rtol=0.0,
                        atol=0.0,
                    )
                # Close to w = 1 the (1 - w) term stays exact in float32 VJPs. With
                # p_u = (x, 1 - x) and p_c = (0.5, 0.5): q0 = sigmoid(L),
                # L = (1 - w) * log(x / (1 - x)), d q0 / d x = q0 q1 (1 - w) / (x (1 - x)).
                x32 = float(torch.tensor(0.3, dtype=torch.float32).item())
                for w_n in (1.0 - 2.0**-10, 1.0 + 2.0**-10):
                    x_n = torch.full((1, 1), x32, device=dev, requires_grad=True)
                    q_n = _blend_cfg(
                        torch.full((1, 2), 0.5, device=dev),
                        torch.cat((x_n, 1.0 - x_n), dim=1),
                        w_n,
                        "log_prob",
                    )
                    (g_n,) = torch.autograd.grad(q_n[0, 0], (x_n,))
                    l_n = (1.0 - w_n) * math.log(x32 / (1.0 - x32))
                    q0_n = 1.0 / (1.0 + math.exp(-l_n))
                    exp_n = q0_n * (1.0 - q0_n) * (1.0 - w_n) / (x32 * (1.0 - x32))
                    self.assertAlmostEqual(float(g_n.item()) / exp_n, 1.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
