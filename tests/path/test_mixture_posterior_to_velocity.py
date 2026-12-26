# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
import shutil
import unittest
from typing import Any

import torch
import torch.nn.functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    ConvexScheduler,
    PolynomialConvexScheduler,
    SchedulerOutput,
)
from torch.overrides import TorchFunctionMode


class _OneHotObserver(TorchFunctionMode):
    def __init__(self) -> None:
        super().__init__()
        self.one_hot_calls = 0

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        if kwargs is None:
            kwargs = {}
        if func is F.one_hot:
            self.one_hot_calls += 1
        return func(*args, **kwargs)


class TestMixturePosteriorToVelocityFastPath(unittest.TestCase):
    def test_skips_one_hot_and_matches_reference_values_and_grads(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        vocab = 32
        for shape in ((), (4,), (4, 8), (2, 3, 5)):
            for dtype in (torch.float32, torch.float64, torch.bfloat16):
                for req_grad in (False, True):
                    with (
                        self.subTest(shape=shape, dtype=dtype, req_grad=req_grad),
                        torch.random.fork_rng(devices=[]),
                    ):
                        torch.default_generator.manual_seed(741)
                        logits_opt = torch.randn(
                            *shape, vocab, dtype=dtype, requires_grad=req_grad
                        )
                        logits_ref = (
                            logits_opt.detach().clone().requires_grad_(req_grad)
                        )
                        x_t = torch.randint(0, vocab, shape, dtype=torch.long)
                        t_opt = (
                            torch.linspace(0.15, 0.85, shape[0], dtype=dtype)
                            if len(shape) > 0
                            else torch.tensor(0.5, dtype=dtype)
                        ).requires_grad_(req_grad)
                        t_ref = t_opt.detach().clone().requires_grad_(req_grad)

                        with _OneHotObserver() as obs:
                            actual = path.posterior_to_velocity(logits_opt, x_t, t_opt)
                        self.assertEqual(obs.one_hot_calls, 0)

                        # Independent reference using F.one_hot.
                        p_ref = torch.softmax(logits_ref, dim=-1)
                        oh = F.one_hot(x_t, num_classes=vocab)
                        tb = t_ref.reshape(
                            *t_ref.shape, *([1] * (oh.ndim - t_ref.ndim))
                        )
                        so = path.scheduler(tb)
                        expected = (so.d_alpha_t / so.sigma_t) * (p_ref - oh)

                        self.assertTrue(torch.equal(actual, expected))
                        self.assertEqual(actual.dtype, expected.dtype)

                        if req_grad:
                            w = actual.detach()
                            g_l_opt, g_t_opt = torch.autograd.grad(
                                (actual * w).sum(), (logits_opt, t_opt)
                            )
                            g_l_ref, g_t_ref = torch.autograd.grad(
                                (expected * w).sum(), (logits_ref, t_ref)
                            )
                            self.assertTrue(torch.equal(g_l_opt, g_l_ref))
                            self.assertTrue(torch.equal(g_t_opt, g_t_ref))

    def test_vmap_non_integer_validation_broadcast_dtypes_empty_and_bounds(
        self,
    ) -> None:
        path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(743)
            # 1. torch.vmap over x_t and over t must both work without F.one_hot.
            logits_v = torch.tensor([[[1.0, 0.0, -1.0]]])
            x_v = torch.tensor([[1]], dtype=torch.long)
            t_v = torch.tensor([0.5])
            with _OneHotObserver() as obs_vmap:
                out_vx = torch.vmap(
                    lambda z: path.posterior_to_velocity(logits_v, z, t_v)
                )(torch.stack([x_v, x_v + 1]))
                out_vt = torch.vmap(
                    lambda z: path.posterior_to_velocity(logits_v, x_v, z)
                )(torch.stack([t_v, t_v / 2.0]))
            self.assertEqual(obs_vmap.one_hot_calls, 0)
            self.assertEqual(out_vx.shape, (2, 1, 1, 3))
            self.assertEqual(out_vt.shape, (2, 1, 1, 3))
            torch.testing.assert_close(
                out_vx.sum(dim=-1), torch.zeros(2, 1, 1), rtol=0.0, atol=1e-6
            )
            torch.testing.assert_close(
                out_vt.sum(dim=-1), torch.zeros(2, 1, 1), rtol=0.0, atol=1e-6
            )

            # 2. Non-integer x_t (float, bool, complex) must raise TypeError.
            logits_b = torch.randn(2, 4, 8)
            t_b = torch.tensor([0.2, 0.7])
            for bad_x in (
                torch.full((2, 4), 1.75),
                torch.full((2, 4), -0.9),
                torch.zeros((2, 4), dtype=torch.bool),
                torch.full((2, 4), 1 + 2j, dtype=torch.complex64),
            ):
                with self.subTest(bad_dtype=bad_x.dtype), self.assertRaises(TypeError):
                    path.posterior_to_velocity(logits_b, bad_x, t_b)

            # 3. Mixed dtype promotion (float32 logits + int32 x_t + float64 t).
            x_int32 = torch.randint(0, 8, (2, 4), dtype=torch.int32)
            t64 = torch.tensor([0.2, 0.7], dtype=torch.float64)
            out = path.posterior_to_velocity(logits_b, x_int32, t64)
            self.assertEqual(out.dtype, torch.float64)
            torch.testing.assert_close(
                out.sum(dim=-1),
                torch.zeros(2, 4, dtype=torch.float64),
                rtol=0.0,
                atol=1e-6,
            )

            # 4. Broadcast both ways; supply x_t of shape (1, L) for per-batch t.
            out_b1 = path.posterior_to_velocity(
                torch.randn(1, 4, 8),
                torch.randint(0, 8, (3, 4)),
                torch.tensor([0.2, 0.5, 0.8]),
            )
            out_b2 = path.posterior_to_velocity(
                torch.randn(3, 4, 8),
                torch.randint(0, 8, (1, 4)),
                torch.tensor([0.2, 0.5, 0.8]),
            )
            self.assertEqual(out_b1.shape, (3, 4, 8))
            self.assertEqual(out_b2.shape, (3, 4, 8))

            # Lower-rank x_t aligns t to the broadcast output rank (len(batch_shape) + 1)
            # and keeps batch axes independent when x_t.shape[0] == posterior.shape[0].
            t_batch = torch.tensor([0.1, 0.3, 0.6, 0.9])
            out_shared = path.posterior_to_velocity(
                torch.zeros(4, 8, 5), torch.zeros(8, dtype=torch.long), t_batch
            )
            expected_batch = -0.8 / (1.0 - t_batch)
            torch.testing.assert_close(
                out_shared[:, 0, 0], expected_batch, rtol=1e-6, atol=1e-6
            )
            with self.assertRaises(ValueError):
                path.posterior_to_velocity(
                    torch.zeros(4, 4, 5), torch.zeros(4, dtype=torch.long), t_batch
                )
            out_batched = path.posterior_to_velocity(
                torch.zeros(4, 3, 5), torch.zeros(4, dtype=torch.long), t_batch
            )
            torch.testing.assert_close(
                out_batched[:, 0, 0], expected_batch, rtol=1e-6, atol=1e-6
            )
            torch.testing.assert_close(
                out_batched[0, :, 0],
                expected_batch[0].expand(3),
                rtol=1e-6,
                atol=1e-6,
            )

            # 5. Genuinely empty x_t vs empty broadcast over nonempty x_t.
            out_e = path.posterior_to_velocity(
                torch.empty(0, 4, 8),
                torch.empty(0, 4, dtype=torch.long),
                torch.empty(0),
            )
            self.assertEqual(out_e.shape, (0, 4, 8))

            out_empty_gen = path.posterior_to_velocity(
                torch.empty(0, 3),
                torch.empty(0, dtype=torch.long),
                torch.tensor([0.5]),
            )
            self.assertEqual(out_empty_gen.shape, (0, 3))

            out_empty_valid_bcast = path.posterior_to_velocity(
                torch.empty(0, 3),
                torch.tensor([2], dtype=torch.long),
                torch.tensor([0.5]),
            )
            self.assertEqual(out_empty_valid_bcast.shape, (0, 3))

            for bad_empty_tok in (-1, 3):
                with self.subTest(bad_empty_tok=bad_empty_tok), self.assertRaises(
                    RuntimeError
                ):
                    path.posterior_to_velocity(
                        torch.empty(0, 3),
                        torch.tensor([bad_empty_tok], dtype=torch.long),
                        torch.tensor([0.5]),
                    )

            # Narrow integer tokens with vocabulary_size exceeding narrow dtype max must not
            # overflow scalar comparison on empty broadcast, while invalid narrow tokens raise.
            for narrow_dtype, vocab_n, tok_val in (
                (torch.int8, 128, 1),
                (torch.uint8, 256, 1),
                (torch.uint8, 257, 255),
                (torch.int16, 32768, 1),
            ):
                with self.subTest(
                    narrow_dtype=narrow_dtype, vocab_n=vocab_n, tok_val=tok_val
                ):
                    out_n = path.posterior_to_velocity(
                        torch.empty(0, vocab_n),
                        torch.tensor([tok_val], dtype=narrow_dtype),
                        torch.tensor([0.5]),
                    )
                    self.assertEqual(out_n.shape, (0, vocab_n))

            for narrow_dtype, bad_tok in (
                (torch.int8, -1),
                (torch.int8, 3),
                (torch.uint8, 3),
            ):
                with self.subTest(
                    bad_narrow_dtype=narrow_dtype, bad_tok=bad_tok
                ), self.assertRaises(RuntimeError):
                    path.posterior_to_velocity(
                        torch.empty(0, 3),
                        torch.tensor([bad_tok], dtype=narrow_dtype),
                        torch.tensor([0.5]),
                    )

            # Empty vocabulary (V=0) with nonempty x_t also raises RuntimeError.
            with self.assertRaises(RuntimeError):
                path.posterior_to_velocity(
                    torch.empty(0, 0),
                    torch.tensor([0], dtype=torch.long),
                    torch.tensor([0.5]),
                )

            # Valid empty broadcast works under both torch.vmap and torch.compile(fullgraph=True).
            p_empty = torch.empty(0, 3)
            x_valid = torch.tensor([1], dtype=torch.long)
            t_one = torch.tensor([0.5])
            out_vmap_empty = torch.vmap(
                path.posterior_to_velocity, in_dims=(None, 0, None)
            )(p_empty, x_valid[None], t_one)
            self.assertEqual(out_vmap_empty.shape, (1, 0, 3))
            out_vmap_zero = torch.vmap(
                path.posterior_to_velocity, in_dims=(None, 0, None)
            )(p_empty, torch.empty(0, 1, dtype=torch.long), t_one)
            self.assertEqual(out_vmap_zero.shape, (0, 0, 3))
            for bad_vmap_tok in (-1, 3):
                with self.subTest(bad_vmap_tok=bad_vmap_tok), self.assertRaises(
                    RuntimeError
                ):
                    torch.vmap(path.posterior_to_velocity, in_dims=(None, 0, None))(
                        p_empty, torch.tensor([[bad_vmap_tok]], dtype=torch.long), t_one
                    )

            def _one_hot_raises_under_compile(bad_tok: int, backend: str) -> bool:
                ref_fn = torch.compile(
                    lambda z: p_empty - F.one_hot(z, num_classes=3),
                    backend=backend,
                    fullgraph=True,
                )
                try:
                    ref_fn(torch.tensor([bad_tok], dtype=torch.long))
                except RuntimeError:
                    return True
                return False

            try:
                compiled_empty = torch.compile(
                    path.posterior_to_velocity, backend="aot_eager", fullgraph=True
                )
                out_comp_empty = compiled_empty(p_empty, x_valid, t_one)
                self.assertEqual(out_comp_empty.shape, (0, 3))
                for bad_tok in (3, -1):
                    bad_x = torch.tensor([bad_tok], dtype=torch.long)
                    if _one_hot_raises_under_compile(bad_tok, "aot_eager"):
                        with self.assertRaises(RuntimeError):
                            compiled_empty(p_empty, bad_x, t_one)
                    else:
                        self.assertEqual(
                            compiled_empty(p_empty, bad_x, t_one).shape, (0, 3)
                        )
                # Also verify default Inductor backend matches F.one_hot bounds when a C++ compiler exists.
                cxx = os.environ.get("CXX")
                has_cxx = bool(
                    shutil.which(cxx)
                    if cxx
                    else shutil.which("g++") or shutil.which("c++")
                )
                if has_cxx:
                    compiled_default = torch.compile(
                        path.posterior_to_velocity, fullgraph=True
                    )
                    self.assertEqual(
                        compiled_default(p_empty, x_valid, t_one).shape, (0, 3)
                    )
                    for bad_tok in (3, -1):
                        bad_x = torch.tensor([bad_tok], dtype=torch.long)
                        if _one_hot_raises_under_compile(bad_tok, "inductor"):
                            with self.assertRaises(RuntimeError):
                                compiled_default(p_empty, bad_x, t_one)
                        else:
                            self.assertEqual(
                                compiled_default(p_empty, bad_x, t_one).shape, (0, 3)
                            )
            finally:
                torch._dynamo.reset()

            # 6. Out-of-bounds x_t raises RuntimeError (both negative and >= vocab).
            for bad_idx in (-1, 8):
                with self.subTest(bad_idx=bad_idx), self.assertRaises(RuntimeError):
                    path.posterior_to_velocity(
                        torch.randn(2, 3, 8),
                        torch.tensor([[0, bad_idx, 1], [0, 1, 2]]),
                        torch.tensor([0.2, 0.5]),
                    )

    def test_torch_compile_fullgraph_aot_eager(self) -> None:
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        try:
            for req_grad in (False, True):
                with (
                    self.subTest(req_grad=req_grad),
                    torch.random.fork_rng(devices=[]),
                ):
                    torch.default_generator.manual_seed(744)
                    compiled = torch.compile(
                        path.posterior_to_velocity, fullgraph=True, backend="aot_eager"
                    )
                    logits = torch.randn(4, 8, 16, requires_grad=req_grad)
                    x_t = torch.randint(0, 16, (4, 8))
                    t = torch.linspace(0.1, 0.9, 4)
                    out_c = compiled(logits, x_t, t)
                    # Independent F.one_hot oracle (never testing the function against itself)
                    # plus eager fast-path check proving 0 F.one_hot calls.
                    p_ref = torch.softmax(logits.detach(), dim=-1)
                    oh_ref = F.one_hot(x_t, num_classes=16)
                    so = path.scheduler(t.reshape(4, 1, 1))
                    expected = (so.d_alpha_t / (1.0 - so.alpha_t)) * (p_ref - oh_ref)
                    torch.testing.assert_close(
                        out_c.detach(), expected, rtol=1e-6, atol=1e-6
                    )
                    with _OneHotObserver() as obs:
                        _ = path.posterior_to_velocity(logits.detach(), x_t, t)
                    self.assertEqual(obs.one_hot_calls, 0)

            # Extended unsigned integer token dtypes (uint16/uint32/uint64 when available).
            cond_path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
            ext_uints = [
                getattr(torch, name)
                for name in ("uint16", "uint32", "uint64")
                if hasattr(torch, name)
            ]
            if ext_uints:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(745)
                    logits_u = torch.randn(2, 4, 8)
                    x_ref = torch.randint(0, 8, (2, 4), dtype=torch.int64)
                    t_u = torch.tensor([0.2, 0.7])
                    expected_u = (1.0 / (1.0 - t_u[:, None, None])) * (
                        torch.softmax(logits_u, dim=-1)
                        - F.one_hot(x_ref, num_classes=8)
                    )
                    for u_dtype in ext_uints:
                        with self.subTest(ext_uint_dtype=u_dtype):
                            x_u = x_ref.to(dtype=u_dtype)
                            self.assertTrue(
                                torch.equal(
                                    cond_path.posterior_to_velocity(logits_u, x_u, t_u),
                                    expected_u,
                                )
                            )
                            comp_u = torch.compile(
                                cond_path.posterior_to_velocity,
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            torch.testing.assert_close(
                                comp_u(logits_u, x_u, t_u),
                                expected_u,
                                rtol=1e-6,
                                atol=1e-6,
                            )
                            torch._dynamo.reset()
        finally:
            torch._dynamo.reset()

    def _run_torch_compile_dynamic_unbacked_broadcast(self, dev: str) -> None:
        # Dynamic unbacked batch sizes (k = 5, 1, 0) in one compiled function with
        # broadcast token x_t=(1,) must trace fullgraph without Eq(u0, 1) guards,
        # while eager execution of the same shape skips F.one_hot.
        cond_path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        dyn_errors = (
            torch._dynamo.exc.UserError,
            torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
        )
        try:
            z = torch.zeros(8, 4, device=dev)
            x_tok = torch.tensor([1], device=dev, dtype=torch.long)
            t_val = torch.tensor([0.5], device=dev)
            with _OneHotObserver() as obs:
                eager_5 = cond_path.posterior_to_velocity(
                    z[torch.arange(8, device=dev) < 5], x_tok, t_val
                )
            self.assertEqual(obs.one_hot_calls, 0)
            torch.testing.assert_close(
                eager_5,
                torch.tensor([0.5, -1.5, 0.5, 0.5], device=dev).expand(5, 4),
                rtol=0.0,
                atol=1e-6,
            )

            # Probe whether PyTorch's own torch.softmax supports unbacked u0
            # on this device (PyTorch 2.6 _softmax decomp fails; 2.7+ passes).
            try:
                with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
                    _probe = torch.compile(
                        lambda z_in, m_in: torch.softmax(z_in[m_in], dim=-1),
                        backend="aot_eager",
                        dynamic=True,
                        fullgraph=True,
                    )
                    _probe(z, torch.arange(8, device=dev) < 5)
            except dyn_errors:
                torch._dynamo.reset()
                self.skipTest(
                    f"{dev}: torch.softmax does not support unbacked u0 in PyTorch {torch.__version__}"
                )
            torch._dynamo.reset()

            with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
                compiled_dyn = torch.compile(
                    lambda z_in, m_in: cond_path.posterior_to_velocity(
                        z_in[m_in], x_tok, t_val
                    ),
                    backend="aot_eager",
                    dynamic=True,
                    fullgraph=True,
                )
                for k in (5, 1, 0):
                    out_k = compiled_dyn(z, torch.arange(8, device=dev) < k)
                    expected_k = torch.tensor([0.5, -1.5, 0.5, 0.5], device=dev).expand(
                        k, 4
                    )
                    torch.testing.assert_close(out_k, expected_k, rtol=0.0, atol=1e-6)
        finally:
            torch._dynamo.reset()

    def test_torch_compile_dynamic_unbacked_broadcast(self) -> None:
        self._run_torch_compile_dynamic_unbacked_broadcast("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_torch_compile_dynamic_unbacked_broadcast_cuda(self) -> None:
        self._run_torch_compile_dynamic_unbacked_broadcast("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU memory test")
    def test_cuda_peak_memory_avoids_int64_one_hot_buffer(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
        bsz, seq_len, vocab = 4, 256, 32768
        single_buf_bytes = bsz * seq_len * vocab * 4  # 128 MiB

        with torch.random.fork_rng(devices=[dev_idx]):
            torch.cuda.manual_seed(742)
            logits = torch.randn(bsz, seq_len, vocab, device=device)
            x_t = torch.randint(0, vocab, (bsz, seq_len), device=device)
            t = torch.linspace(0.1, 0.9, bsz, device=device)
            _ = path.posterior_to_velocity(logits, x_t, t)
            torch.cuda.synchronize()
            base_mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = path.posterior_to_velocity(logits, x_t, t)
            torch.cuda.synchronize()
            delta_peak = torch.cuda.max_memory_allocated() - base_mem
        self.assertEqual(out.shape, (bsz, seq_len, vocab))
        # Baseline allocated ~5x single_buf_bytes (2x int64 one_hot + softmax + diff + scaled);
        # out-of-place scatter_add eliminates the 2x int64 one_hot buffer (<= 3.2x).
        self.assertLess(delta_peak, int(3.5 * single_buf_bytes))
        for dt_m, elem_m, rg_m in (
            (torch.bfloat16, 2, False),
            (torch.bfloat16, 2, True),
            (torch.float32, 4, True),
        ):
            buf_m = bsz * seq_len * vocab * elem_m
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(743)
                lg_m = torch.randn(
                    bsz, seq_len, vocab, device=device, dtype=dt_m, requires_grad=rg_m
                )
                xt_m = torch.randint(0, vocab, (bsz, seq_len), device=device)
                t_m = torch.linspace(0.1, 0.9, bsz, device=device, dtype=dt_m)
                _ = path.posterior_to_velocity(lg_m, xt_m, t_m)
                torch.cuda.synchronize()
                base_m = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                out_m = path.posterior_to_velocity(lg_m, xt_m, t_m)
                torch.cuda.synchronize()
                peak_m = torch.cuda.max_memory_allocated() - base_m
                del out_m
            self.assertLess(peak_m, int(3.5 * buf_m))

    def test_r3_rate_conservation_poly_jump_rate_t_rank_and_sampling(self) -> None:
        """Verify CTMC rate conservation near p[x_t]->1, stable Poly jump rate near t=1, t rank check, and sample precision."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Exact CTMC rate conservation sum_j u_t = 0 and nonzero diagonal grad near p[x_t] -> 1
            torch_mm = tuple(
                int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
            )
            for dt, hi in (
                (torch.float32, 20.0),
                (torch.bfloat16, 10.0),
                (torch.float16, 10.0),
                (torch.float64, 40.0),
            ):
                if dev == "cpu" and dt == torch.float16 and torch_mm < (2, 2):
                    continue
                for compiled in (False, True):
                    with self.subTest(
                        device=dev,
                        case="rate_conservation",
                        dtype=dt,
                        compiled=compiled,
                    ):
                        path = MixtureDiscreteProbPath(CondOTScheduler())
                        logits = torch.tensor(
                            [[hi, 0.0, 0.0]],
                            device=dev,
                            dtype=dt,
                            requires_grad=True,
                        )
                        x_t = torch.zeros(1, device=dev, dtype=torch.long)
                        t = torch.tensor([0.5], device=dev, dtype=dt)
                        fn = (
                            torch.compile(
                                path.posterior_to_velocity,
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            if compiled
                            else path.posterior_to_velocity
                        )
                        try:
                            u = fn(logits, x_t, t)
                            self.assertLess(u[0, 0].item(), 0.0)
                            torch.testing.assert_close(
                                u.float().sum(dim=-1),
                                torch.zeros(1, device=dev),
                                rtol=0.0,
                                atol=(
                                    1e-6
                                    if dt in (torch.float32, torch.float64)
                                    else 1e-4
                                ),
                            )
                            (gl,) = torch.autograd.grad(u[0, 0], (logits,))
                            self.assertGreater(gl[0, 0].float().abs().item(), 0.0)
                        finally:
                            if compiled:
                                torch._dynamo.reset()

            # 2. Poly(0.25) at t = [0.5, 1 - 2^-24] has finite accurate values AND finite grads,
            #    and tiny-n Poly(1e-10) at t = 0.4 stays finite instead of +-inf.
            with self.subTest(device=dev, case="poly_near_one_and_tiny_n_jump_rate"):
                path_p = MixtureDiscreteProbPath(PolynomialConvexScheduler(0.25))
                t32 = torch.tensor(
                    [0.5, 1.0 - 2.0**-24],
                    device=dev,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                logits = torch.zeros((2, 2), device=dev, dtype=torch.float32)
                x_t = torch.zeros(2, device=dev, dtype=torch.long)
                u = path_p.posterior_to_velocity(logits, x_t, t32)
                self.assertTrue(torch.isfinite(u).all())
                expected_rate = (
                    0.25
                    * ((1.0 - 2.0**-24) ** -0.75)
                    / (-math.expm1(0.25 * math.log1p(-(2.0**-24))))
                )
                torch.testing.assert_close(
                    u[1, 1].item(), 0.5 * expected_rate, rtol=1e-4, atol=0.0
                )
                (gt0,) = torch.autograd.grad(u[0, 1], (t32,), retain_graph=True)
                self.assertTrue(torch.isfinite(gt0).all())
                self.assertEqual(gt0[1].item(), 0.0)
                (gt1,) = torch.autograd.grad(u[1, 1], (t32,))
                self.assertTrue(torch.isfinite(gt1).all())
                self.assertEqual(gt1[0].item(), 0.0)

                for n_tiny in (1e-10, 4e-8, 1e-7):
                    path_tiny = MixtureDiscreteProbPath(
                        PolynomialConvexScheduler(n_tiny)
                    )
                    u_tiny = path_tiny.posterior_to_velocity(
                        torch.zeros((1, 2), device=dev, dtype=torch.float32),
                        torch.zeros(1, device=dev, dtype=torch.long),
                        torch.tensor([0.4], device=dev, dtype=torch.float32),
                    )
                    self.assertTrue(torch.isfinite(u_tiny).all())
                    expected_tiny = 0.5 * (
                        n_tiny
                        * (0.4 ** (n_tiny - 1.0))
                        / (-math.expm1(n_tiny * math.log(0.4)))
                    )
                    torch.testing.assert_close(
                        u_tiny[0, 1].item(), expected_tiny, rtol=1e-4, atol=0.0
                    )

            # 3. 1-D logits + 0-D x_t + 1-D t must raise ValueError instead of scaling vocab axis
            with self.subTest(device=dev, case="t_rank_exceeds_batch_rank"):
                path = MixtureDiscreteProbPath(CondOTScheduler())
                with self.assertRaises(ValueError):
                    path.posterior_to_velocity(
                        torch.zeros(2, device=dev),
                        torch.tensor(0, device=dev),
                        torch.tensor([0.25, 0.75], device=dev),
                    )

            # 4. sample() supports mixed int32/int64 endpoints and bf16 small-t flips
            with self.subTest(device=dev, case="sample_mixed_int_and_bf16_small_t"):
                path = MixtureDiscreteProbPath(CondOTScheduler())
                with torch.random.fork_rng(
                    devices=[] if dev == "cpu" else [torch.cuda.current_device()]
                ):
                    if dev == "cpu":
                        torch.default_generator.manual_seed(0)
                    else:
                        torch.cuda.manual_seed(0)
                    x0_i32 = torch.zeros((2, 4), device=dev, dtype=torch.int32)
                    x1_i64 = torch.ones((2, 4), device=dev, dtype=torch.int64)
                    s_mix = path.sample(
                        x0_i32, x1_i64, torch.tensor([0.0, 1.0], device=dev)
                    )
                    self.assertEqual(s_mix.x_t.dtype, torch.int64)
                    c_sample = torch.compile(
                        path.sample, backend="aot_eager", fullgraph=True
                    )
                    try:
                        s_mix_c = c_sample(
                            x0_i32,
                            x1_i64,
                            torch.tensor([0.0, 1.0], device=dev, dtype=torch.bfloat16),
                        )
                        self.assertEqual(s_mix_c.x_t.dtype, torch.int64)
                        self.assertTrue((s_mix_c.x_t[0] == 0).all())
                        self.assertTrue((s_mix_c.x_t[1] == 1).all())
                    finally:
                        torch._dynamo.reset()
                    self.assertTrue((s_mix.x_t[0] == 0).all())
                    self.assertTrue((s_mix.x_t[1] == 1).all())

                    n_el = 200000
                    x0_b = torch.zeros((1, n_el), device=dev, dtype=torch.long)
                    x1_b = torch.ones((1, n_el), device=dev, dtype=torch.long)
                    t_bf = torch.tensor([2.0**-9], device=dev, dtype=torch.bfloat16)
                    s_bf = path.sample(x0_b, x1_b, t_bf)
                    flips = int((s_bf.x_t == 1).sum().item())
                    # Expected ~390 flips (SE ~20); old 1 - alpha_t == 1.0 gave 0 flips.
                    self.assertGreater(flips, 250)

    def test_r3_fp16_small_t_poly_rate_and_jit_trace_broadcast_replay(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for n_val in (0.25, 0.3, 0.5):
                with self.subTest(device=dev, n=n_val, case="fp16_small_t_poly_rate"):
                    path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n_val))
                    t = torch.tensor(
                        [2.0**-24, 0.5],
                        device=dev,
                        dtype=torch.float16,
                        requires_grad=True,
                    )
                    logits = torch.zeros((2, 2), device=dev, dtype=torch.float32)
                    x_t = torch.zeros((2,), device=dev, dtype=torch.long)
                    u = path.posterior_to_velocity(logits, x_t, t)
                    t0 = 2.0**-24
                    exp_u0 = 0.5 * (n_val * (t0 ** (n_val - 1.0))) / (1.0 - (t0**n_val))
                    torch.testing.assert_close(
                        u[0, 1].item(), exp_u0, rtol=1e-4, atol=1e-3
                    )
                    torch.testing.assert_close(
                        u[0, 0].item(), -exp_u0, rtol=1e-4, atol=1e-3
                    )
                    (gt,) = torch.autograd.grad(u[1, 1], (t,))
                    self.assertEqual(gt[0].item(), 0.0)

                    try:
                        c_fn = torch.compile(
                            lambda lg, xt, tm: path.posterior_to_velocity(lg, xt, tm),
                            backend="aot_eager",
                            fullgraph=True,
                        )
                        t_c = torch.tensor(
                            [2.0**-24, 0.5],
                            device=dev,
                            dtype=torch.float16,
                            requires_grad=True,
                        )
                        u_c = c_fn(logits, x_t, t_c)
                        torch.testing.assert_close(
                            u_c[0, 1].item(), exp_u0, rtol=1e-4, atol=1e-3
                        )
                        (gt_c,) = torch.autograd.grad(u_c[1, 1], (t_c,))
                        self.assertEqual(gt_c[0].item(), 0.0)
                    finally:
                        torch._dynamo.reset()

                    if dev == "cuda" or tuple(
                        int(p) for p in torch.__version__.split(".")[:2]
                    ) >= (2, 2):
                        logits_h = torch.zeros(
                            (2, 2), device=dev, dtype=torch.float16, requires_grad=True
                        )
                        u_h = path.posterior_to_velocity(logits_h, x_t, t.detach())
                        self.assertEqual(u_h.dtype, torch.float16)
                        if exp_u0 < 65504.0:
                            torch.testing.assert_close(
                                u_h[0, 1].float().item(), exp_u0, rtol=2e-2, atol=1.0
                            )
                            (gl_h,) = torch.autograd.grad(u_h[0, 1], (logits_h,))
                            self.assertTrue(torch.isfinite(gl_h).all())
                            torch.testing.assert_close(
                                gl_h[0, 1].float().item(),
                                0.5 * exp_u0,
                                rtol=2e-2,
                                atol=1.0,
                            )
                            torch.testing.assert_close(
                                gl_h[0, 0].float().item(),
                                -0.5 * exp_u0,
                                rtol=2e-2,
                                atol=1.0,
                            )
                            # Compiled fullgraph preserves FP16 output dtype & finite grads
                            try:
                                c_h = torch.compile(
                                    lambda lg, xt, tm: path.posterior_to_velocity(
                                        lg, xt, tm
                                    ),
                                    backend="aot_eager",
                                    fullgraph=True,
                                )
                                lg_ch = torch.zeros(
                                    (2, 2),
                                    device=dev,
                                    dtype=torch.float16,
                                    requires_grad=True,
                                )
                                u_ch = c_h(lg_ch, x_t, t.detach())
                                self.assertEqual(u_ch.dtype, torch.float16)
                                (gl_ch,) = torch.autograd.grad(u_ch[0, 1], (lg_ch,))
                                self.assertTrue(torch.isfinite(gl_ch).all())
                            finally:
                                torch._dynamo.reset()
                            # Under torch.no_grad(), leaf requires_grad=True still returns FP16 eager & compiled
                            with torch.no_grad():
                                u_ng = path.posterior_to_velocity(
                                    logits_h, x_t, t.detach()
                                )
                                self.assertEqual(u_ng.dtype, torch.float16)
                            # FP32 t + FP16 logits also avoids overflow in softmax backward
                            lg_f = torch.zeros(
                                (2, 2),
                                device=dev,
                                dtype=torch.float16,
                                requires_grad=True,
                            )
                            t_f32 = torch.tensor(
                                [2.0**-24, 0.5], device=dev, dtype=torch.float32
                            )
                            u_hf = path.posterior_to_velocity(lg_f, x_t, t_f32)
                            self.assertEqual(u_hf.dtype, torch.float32)
                            (gl_hf,) = torch.autograd.grad(u_hf[0, 1], (lg_f,))
                            self.assertTrue(torch.isfinite(gl_hf).all())
                            torch.testing.assert_close(
                                gl_hf[0, 1].float().item(),
                                0.5 * exp_u0,
                                rtol=2e-2,
                                atol=1.0,
                            )

            # Custom subclass returning float64 from float16 t preserves float64 output (r5019554156)
            if dev == "cuda" or tuple(
                int(p) for p in torch.__version__.split(".")[:2]
            ) >= (2, 2):
                with self.subTest(device=dev, case="custom_wide_poly_preserves_fp64"):

                    class _WidePoly(PolynomialConvexScheduler):
                        def __call__(self, t: torch.Tensor):
                            return super().__call__(t.double())

                    p_w = MixtureDiscreteProbPath(_WidePoly(0.1))
                    u_w = p_w.posterior_to_velocity(
                        torch.zeros((1, 2), device=dev, dtype=torch.float16),
                        torch.zeros((1,), device=dev, dtype=torch.long),
                        torch.tensor([2.0**-24], device=dev, dtype=torch.float16),
                    )
                    self.assertEqual(u_w.dtype, torch.float64)
                    self.assertTrue(torch.isfinite(u_w).all())
                    t0 = 2.0**-24
                    exp_w = 0.5 * (0.1 * (t0**-0.9)) / (1.0 - (t0**0.1))
                    torch.testing.assert_close(
                        u_w[0, 1].item(), exp_w, rtol=1e-6, atol=1e-3
                    )

            # Trailing singleton axes on t (e.g. t[:, None] or single-example t[:1]) remain valid
            with self.subTest(device=dev, case="trailing_singleton_t_axes_allowed"):
                lg_b = (
                    torch.arange(15, device=dev, dtype=torch.float32).reshape(3, 5)
                    * 0.1
                )
                xt_b = torch.tensor([0, 1, 2], device=dev, dtype=torch.long)
                t_b = torch.tensor([0.2, 0.5, 0.8], device=dev)
                path_sing = MixtureDiscreteProbPath(CondOTScheduler())
                u_ref = path_sing.posterior_to_velocity(lg_b, xt_b, t_b)
                u_col = path_sing.posterior_to_velocity(lg_b, xt_b, t_b[:, None])
                self.assertTrue(torch.equal(u_col, u_ref))
                u_single = path_sing.posterior_to_velocity(lg_b[0], xt_b[0], t_b[:1])
                self.assertTrue(torch.equal(u_single, u_ref[0]))

            if hasattr(torch.jit, "trace"):
                with self.subTest(
                    device=dev, case="jit_trace_singleton_broadcast_replay"
                ):
                    path_ot = MixtureDiscreteProbPath(CondOTScheduler())
                    lg = torch.zeros((2, 3), device=dev)
                    x = torch.zeros((2,), device=dev, dtype=torch.long)
                    tm = torch.tensor([0.25, 0.5], device=dev)
                    try:
                        traced = torch.jit.trace(
                            path_ot.posterior_to_velocity, (lg, x, tm)
                        )
                    except (RuntimeError, AttributeError):
                        continue
                    rep = traced(lg[:1], x[:1], tm)
                    exp_rep = path_ot.posterior_to_velocity(lg[:1], x[:1], tm)
                    self.assertEqual(tuple(rep.shape), (2, 3))
                    torch.testing.assert_close(rep, exp_rep, rtol=1e-6, atol=1e-6)

    def test_r4_sigma_t_subclass_grad_isolation_point_mass_fp16_and_sample_bias(
        self,
    ) -> None:
        """Verify sigma_t jump rates, Poly subclass matching, singular-row isolation, point-mass 0*inf=0, FP16+FP32 grad, and small-kappa sampling."""

        class _Pow12Convex(ConvexScheduler):
            def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                s = (1.0 - t) ** 12
                return SchedulerOutput(
                    alpha_t=1.0 - s,
                    sigma_t=s,
                    d_alpha_t=12.0 * (1.0 - t) ** 11,
                    d_sigma_t=-12.0 * (1.0 - t) ** 11,
                )

            def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                return 1.0 - (1.0 - kappa) ** (1.0 / 12.0)

        class _MyPoly(PolynomialConvexScheduler):
            pass

        parts = torch.__version__.split("+", 1)[0].split(".")
        torch_mm = (
            (int(parts[0]), int(parts[1]))
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit()
            else (0, 0)
        )

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            # 1. Custom convex schedule sigma = (1 - t)^12 uses sigma_t (not 1 - alpha_t)
            with self.subTest(device=dev, case="custom_sigma_t_and_poly_subclass"):
                p12 = MixtureDiscreteProbPath(_Pow12Convex())
                t12 = torch.tensor([1.0 - 2.0**-10], device=dev, dtype=torch.float32)
                u12 = p12.posterior_to_velocity(
                    torch.zeros((1, 2), device=dev),
                    torch.zeros(1, device=dev, dtype=torch.long),
                    t12,
                )
                torch.testing.assert_close(
                    u12,
                    torch.tensor([[-6144.0, 6144.0]], device=dev),
                    rtol=1e-5,
                    atol=1e-3,
                )
                # Unmodified PolynomialConvexScheduler subclass uses accurate wide Poly rate
                t_hi = torch.tensor([0.99], device=dev, dtype=torch.float32)
                u_sub = MixtureDiscreteProbPath(_MyPoly(0.5)).posterior_to_velocity(
                    torch.zeros((1, 2), device=dev),
                    torch.zeros(1, device=dev, dtype=torch.long),
                    t_hi,
                )
                u_ref = MixtureDiscreteProbPath(
                    PolynomialConvexScheduler(0.5)
                ).posterior_to_velocity(
                    torch.zeros((1, 2), device=dev),
                    torch.zeros(1, device=dev, dtype=torch.long),
                    t_hi,
                )
                self.assertTrue(torch.equal(u_sub, u_ref))

            # 2. Unselected singular-row sibling-gradient isolation (eager, compile, 2nd-order)
            #    and exact point-mass 0 * inf = 0 at t = 1.0 (preserving NaN logits -> NaN).
            with self.subTest(
                device=dev, case="singular_row_grad_isolation_and_point_mass"
            ):
                for sched in (
                    CondOTScheduler(),
                    PolynomialConvexScheduler(0.5),
                    PolynomialConvexScheduler(2.0),
                ):
                    mp = MixtureDiscreteProbPath(sched)
                    for bad_t in (0.0, 1.0):
                        w = torch.zeros(
                            2, device=dev, dtype=torch.float64, requires_grad=True
                        )
                        z = w.expand(2, 2)
                        t = torch.tensor(
                            [0.5, bad_t],
                            device=dev,
                            dtype=torch.float64,
                            requires_grad=True,
                        )
                        u = mp.posterior_to_velocity(
                            z, torch.zeros(2, device=dev, dtype=torch.long), t
                        )
                        gw, gt = torch.autograd.grad(u[0, 1], (w, t), create_graph=True)
                        self.assertTrue(torch.isfinite(gw).all())
                        self.assertTrue(torch.isfinite(gt).all())
                        self.assertEqual(gt[1].item(), 0.0)
                        g2_w, g2_t = torch.autograd.grad(gw.sum() + gt.sum(), (w, t))
                        self.assertTrue(torch.isfinite(g2_w).all())
                        self.assertTrue(torch.isfinite(g2_t).all())
                        self.assertEqual(g2_t[1].item(), 0.0)

                    # Exact point-mass at t = 1.0 gives 0.0 in both no_grad and grad
                    z_pm = torch.tensor(
                        [[0.0, float("-inf")]], device=dev, dtype=torch.float32
                    )
                    xt_pm = torch.zeros(1, device=dev, dtype=torch.long)
                    t_pm = torch.tensor([1.0], device=dev, dtype=torch.float32)
                    u_ng = mp.posterior_to_velocity(z_pm, xt_pm, t_pm)
                    self.assertTrue(torch.equal(u_ng, torch.zeros_like(u_ng)))
                    z_pm_g = z_pm.clone().requires_grad_(True)
                    u_g = mp.posterior_to_velocity(
                        z_pm_g, xt_pm, t_pm.clone().requires_grad_(True)
                    )
                    self.assertTrue(torch.equal(u_g, torch.zeros_like(u_g)))
                    # NaN logits at t = 1.0 still return NaN (not masked to 0)
                    z_nan = torch.tensor(
                        [[float("nan"), 0.0]], device=dev, dtype=torch.float32
                    )
                    self.assertTrue(
                        torch.isnan(mp.posterior_to_velocity(z_nan, xt_pm, t_pm)).all()
                    )

                # Compiled fullgraph unselected singular-row isolation
                mp_c = MixtureDiscreteProbPath(CondOTScheduler())
                try:
                    c_p2v = torch.compile(
                        lambda lg, xt, tm: mp_c.posterior_to_velocity(lg, xt, tm),
                        backend="aot_eager",
                        fullgraph=True,
                    )
                    w_c = torch.zeros(
                        2, device=dev, dtype=torch.float64, requires_grad=True
                    )
                    t_c = torch.tensor(
                        [0.5, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                    )
                    u_c = c_p2v(
                        w_c.expand(2, 2),
                        torch.zeros(2, device=dev, dtype=torch.long),
                        t_c,
                    )
                    gw_c, gt_c = torch.autograd.grad(u_c[0, 1], (w_c, t_c))
                    torch.testing.assert_close(
                        gw_c,
                        torch.tensor([-0.5, 0.5], device=dev, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    torch.testing.assert_close(
                        gt_c,
                        torch.tensor([2.0, 0.0], device=dev, dtype=torch.float64),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                finally:
                    torch._dynamo.reset()

            # 3. CondOT FP16 logits + FP32 t = 1 - 2^-16 keeps finite logit grad [-16384, 16384]
            if dev == "cuda" or torch_mm >= (2, 2):
                with self.subTest(device=dev, case="fp16_logits_fp32_t_near_one_grad"):
                    lg_h = torch.zeros(
                        (1, 2), device=dev, dtype=torch.float16, requires_grad=True
                    )
                    u_h = MixtureDiscreteProbPath(
                        CondOTScheduler()
                    ).posterior_to_velocity(
                        lg_h,
                        torch.zeros(1, device=dev, dtype=torch.long),
                        torch.tensor([1.0 - 2.0**-16], device=dev, dtype=torch.float32),
                    )
                    (glg,) = torch.autograd.grad(u_h[0, 1], (lg_h,))
                    torch.testing.assert_close(
                        glg,
                        torch.tensor(
                            [[-16384.0, 16384.0]], device=dev, dtype=torch.float16
                        ),
                        rtol=1e-3,
                        atol=1.0,
                    )
                    # Same FP16 logits + FP32 t must match between grad and no_grad
                    lg_tail = torch.tensor(
                        [[20.0, 0.0]], device=dev, dtype=torch.float16
                    )
                    t_tail = torch.tensor(
                        [1.0 - 2.0**-15], device=dev, dtype=torch.float32
                    )
                    xt0 = torch.zeros(1, device=dev, dtype=torch.long)
                    with torch.no_grad():
                        u_tail_ng = MixtureDiscreteProbPath(
                            CondOTScheduler()
                        ).posterior_to_velocity(lg_tail, xt0, t_tail)
                    lg_tail_g = lg_tail.clone().requires_grad_(True)
                    u_tail_g = MixtureDiscreteProbPath(
                        CondOTScheduler()
                    ).posterior_to_velocity(lg_tail_g, xt0, t_tail)
                    self.assertTrue(torch.equal(u_tail_ng, u_tail_g))
                    self.assertGreater(u_tail_ng[0, 1].item(), 1e-5)

                    # Forward-AD dual tensor tangent works without NotImplementedError
                    z_d = torch.tensor(
                        [[20.0, 0.0]],
                        device=dev,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    tz_d = torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float32)
                    with torch.autograd.forward_ad.dual_level():
                        dual_z = torch.autograd.forward_ad.make_dual(z_d, tz_d)
                        out_dual = MixtureDiscreteProbPath(
                            CondOTScheduler()
                        ).posterior_to_velocity(dual_z, xt0, t_tail)
                        tan_out = torch.autograd.forward_ad.unpack_dual(
                            out_dual
                        ).tangent
                    self.assertIsNotNone(tan_out)
                    assert tan_out is not None
                    p1 = 1.0 / (1.0 + math.exp(20.0))
                    exp_tan = (1.0 / (2.0**-15)) * p1 * (1.0 - p1)
                    torch.testing.assert_close(
                        tan_out[0, 1].item(), exp_tan, rtol=1e-4, atol=1e-7
                    )

                    # Broadcast t (2,) over singleton-batch logits (1, 2) with requires_grad=True
                    lg_bc = torch.tensor([[0.5, 0.0]], device=dev, requires_grad=True)
                    u_bc = MixtureDiscreteProbPath(
                        CondOTScheduler()
                    ).posterior_to_velocity(
                        lg_bc,
                        torch.tensor([0], device=dev, dtype=torch.long),
                        torch.tensor([0.25, 0.5], device=dev),
                    )
                    self.assertEqual(tuple(u_bc.shape), (2, 2))
                    (g_bc,) = torch.autograd.grad(u_bc.sum(), (lg_bc,))
                    self.assertTrue(torch.isfinite(g_bc).all())

            # 4. Parameterized custom ConvexScheduler isolates unselected t = 1.0 when t.requires_grad=False
            with self.subTest(
                device=dev, case="parameterized_custom_scheduler_isolation"
            ):

                class _SmoothParamConvex(ConvexScheduler):
                    def __init__(self, param: torch.Tensor) -> None:
                        self.param = param

                    def __call__(self, t: torch.Tensor) -> SchedulerOutput:
                        s = (1.0 - t) * (1.0 + self.param * t)
                        ds = -(1.0 + self.param * t) + (1.0 - t) * self.param
                        return SchedulerOutput(
                            alpha_t=1.0 - s, sigma_t=s, d_alpha_t=-ds, d_sigma_t=ds
                        )

                    def kappa_inverse(self, kappa: torch.Tensor) -> torch.Tensor:
                        return kappa

                param = torch.tensor(
                    0.25, device=dev, dtype=torch.float64, requires_grad=True
                )
                u_p = MixtureDiscreteProbPath(
                    _SmoothParamConvex(param)
                ).posterior_to_velocity(
                    torch.zeros((2, 2), device=dev, dtype=torch.float64),
                    torch.zeros(2, device=dev, dtype=torch.long),
                    torch.tensor([0.25, 1.0], device=dev, dtype=torch.float64),
                )
                (gp,) = torch.autograd.grad(u_p[0, 1], (param,))
                self.assertTrue(torch.isfinite(gp).all())

            # 5. sample() with FP32 small kappa_t draws float64 uniforms on CPU/CUDA (avoids 2^-24 zero bias)
            with self.subTest(device=dev, case="sample_small_kappa_unbiased"):
                mp_s = MixtureDiscreteProbPath(CondOTScheduler())
                n_draw = 200_000
                x0_s = torch.zeros(n_draw, device=dev, dtype=torch.long)
                x1_s = torch.ones(n_draw, device=dev, dtype=torch.long)
                rand_dtypes: list[torch.dtype] = []

                class _CaptureRandDtype(TorchFunctionMode):
                    def __torch_function__(self, func, types, args=(), kwargs=None):
                        kw = kwargs or {}
                        if func is torch.rand and "dtype" in kw:
                            rand_dtypes.append(kw["dtype"])
                        return func(*args, **kw)

                if dev == "cpu":
                    with torch.random.fork_rng(devices=[]), _CaptureRandDtype():
                        torch.default_generator.manual_seed(1234)
                        ps_s = mp_s.sample(
                            x0_s, x1_s, torch.full((n_draw,), 1e-10, device=dev)
                        )
                else:
                    with (
                        torch.random.fork_rng(devices=[torch.cuda.current_device()]),
                        _CaptureRandDtype(),
                    ):
                        torch.cuda.manual_seed(1234)
                        ps_s = mp_s.sample(
                            x0_s, x1_s, torch.full((n_draw,), 1e-10, device=dev)
                        )
                self.assertEqual(rand_dtypes, [torch.float64])
                self.assertEqual(int((ps_s.x_t == 1).sum().item()), 0)

            # 6. torch.func.jvp(vmap(...)) works without aten::_unpack_dual error,
            #    and forward_ad works both with and without requires_grad=True.
            with self.subTest(device=dev, case="jvp_vmap_and_forward_ad_no_rg"):
                mp_j = MixtureDiscreteProbPath(CondOTScheduler())
                z_j = torch.zeros((3, 2), device=dev, dtype=torch.float64)
                x_j = torch.zeros(3, device=dev, dtype=torch.long)
                t_j = torch.tensor(
                    [[0.01, 0.5, 0.99], [0.01, 0.5, 0.99]],
                    device=dev,
                    dtype=torch.float64,
                )
                jv_res = torch.func.jvp(
                    torch.func.vmap(lambda s: mp_j.posterior_to_velocity(z_j, x_j, s)),
                    (t_j,),
                    (torch.ones_like(t_j),),
                )
                out_jv, tan_jv = jv_res[0], jv_res[1]
                self.assertTrue(torch.isfinite(out_jv).all())
                self.assertTrue(torch.isfinite(tan_jv).all())
                t_fa = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float64)
                tt_fa = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64)
                with torch.autograd.forward_ad.dual_level():
                    u_fa = mp_j.posterior_to_velocity(
                        torch.zeros((2, 2), device=dev, dtype=torch.float64),
                        torch.zeros(2, device=dev, dtype=torch.long),
                        torch.autograd.forward_ad.make_dual(t_fa, tt_fa),
                    )
                    tan_fa = torch.autograd.forward_ad.unpack_dual(u_fa).tangent
                self.assertIsNotNone(tan_fa)
                assert tan_fa is not None
                torch.testing.assert_close(
                    tan_fa[:, 1],
                    torch.tensor([2.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=1e-12,
                    atol=1e-12,
                )

            # 7. > 4 MiB chunked point-mass zeroing on both CPU and CUDA (no_grad + grad + broadcast)
            with self.subTest(device=dev, case="large_chunked_point_mass_zeroing"):
                mp_lg = MixtureDiscreteProbPath(CondOTScheduler())
                z_lg = torch.full((2, 262_145, 2), float("-inf"), device=dev)
                z_lg[:, :, 0] = 0.0
                x_lg = torch.zeros((2, 262_145), device=dev, dtype=torch.long)
                t_lg = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float32)
                with torch.no_grad():
                    u_lg_ng = mp_lg.posterior_to_velocity(z_lg, x_lg, t_lg)
                self.assertTrue(torch.equal(u_lg_ng, torch.zeros_like(u_lg_ng)))
                z_lg_b = torch.full((1, 530_000), float("-inf"), device=dev)
                z_lg_b[0, 0] = 0.0
                z_lg_b.requires_grad_(True)
                u_lg_g = mp_lg.posterior_to_velocity(
                    z_lg_b,
                    torch.zeros(1, device=dev, dtype=torch.long),
                    torch.tensor([0.25, 1.0], device=dev, dtype=torch.float64),
                )
                self.assertEqual(tuple(u_lg_g.shape), (2, 530_000))
                self.assertTrue(torch.equal(u_lg_g, torch.zeros_like(u_lg_g)))
                (g_lg_b,) = torch.autograd.grad(u_lg_g[0, 1], (z_lg_b,))
                self.assertTrue(torch.isfinite(g_lg_b).all())
                # Two-finite-logit broadcast control: ordinary row exact +-2/3, singular non-point-mass row keeps NaN on zero entries
                z_2l = torch.full((1, 530_000), float("-inf"), device=dev)
                z_2l[0, :2] = 0.0
                z_2l.requires_grad_(True)
                t_2l = torch.tensor(
                    [0.25, 1.0], device=dev, dtype=torch.float64, requires_grad=True
                )
                u_2l = mp_lg.posterior_to_velocity(
                    z_2l, torch.zeros(1, device=dev, dtype=torch.long), t_2l
                )
                torch.testing.assert_close(
                    u_2l[0, :2],
                    torch.tensor(
                        [-2.0 / 3.0, 2.0 / 3.0], device=dev, dtype=torch.float64
                    ),
                    rtol=1e-6,
                    atol=1e-6,
                )
                self.assertTrue(torch.isnan(u_2l[1, 2:]).all())
                gz_2l, gt_2l = torch.autograd.grad(u_2l[0, 1], (z_2l, t_2l))
                torch.testing.assert_close(
                    gz_2l[0, :2],
                    torch.tensor([-1.0 / 3.0, 1.0 / 3.0], device=dev),
                    rtol=1e-5,
                    atol=1e-5,
                )
                torch.testing.assert_close(
                    gt_2l,
                    torch.tensor([8.0 / 9.0, 0.0], device=dev, dtype=torch.float64),
                    rtol=1e-6,
                    atol=1e-6,
                )

            # 8. Widened FP16 Poly(2.0) point-mass & broadcast coverage (eager + grad + no_grad + vmap)
            if dev == "cuda" or torch_mm >= (2, 2):
                with self.subTest(device=dev, case="widened_fp16_poly_point_mass"):
                    mp_p2 = MixtureDiscreteProbPath(PolynomialConvexScheduler(2.0))
                    z_p2 = torch.tensor(
                        [[0.0, float("-inf")]], device=dev, dtype=torch.float16
                    )
                    x_p2 = torch.zeros(1, device=dev, dtype=torch.long)
                    t_p2_b = torch.tensor([0.5, 1.0], device=dev, dtype=torch.float16)
                    with torch.no_grad():
                        u_p2_ng = mp_p2.posterior_to_velocity(z_p2, x_p2, t_p2_b)
                    self.assertTrue(torch.equal(u_p2_ng, torch.zeros_like(u_p2_ng)))
                    z_p2_g = z_p2.clone().requires_grad_(True)
                    t_p2_g = t_p2_b.clone().requires_grad_(True)
                    u_p2_g = mp_p2.posterior_to_velocity(z_p2_g, x_p2, t_p2_g)
                    self.assertTrue(torch.equal(u_p2_g, torch.zeros_like(u_p2_g)))
                    gz_p2, gt_p2 = torch.autograd.grad(u_p2_g[0, 1], (z_p2_g, t_p2_g))
                    self.assertTrue(
                        torch.isfinite(gz_p2).all() and torch.isfinite(gt_p2).all()
                    )
                    # Exercise functorch fallback on widened_fp16 too
                    u_p2_vm = torch.func.vmap(
                        lambda s: mp_p2.posterior_to_velocity(z_p2, x_p2, s)
                    )(t_p2_b.unsqueeze(-1))
                    self.assertTrue(torch.equal(u_p2_vm, torch.zeros_like(u_p2_vm)))


if __name__ == "__main__":
    unittest.main()
