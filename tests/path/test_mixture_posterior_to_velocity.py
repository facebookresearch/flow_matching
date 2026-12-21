# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import os
import shutil
import unittest
from typing import Any

import torch
import torch.nn.functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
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
                        expected = (so.d_alpha_t / (1 - so.alpha_t)) * (p_ref - oh)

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

    def test_torch_compile_dynamic_unbacked_broadcast(self) -> None:
        # Dynamic unbacked batch sizes (k = 5, 1, 0) in one compiled function with
        # broadcast token x_t=(1,) must trace fullgraph without Eq(u0, 1) guards,
        # while eager execution of the same shape skips F.one_hot.
        cond_path = MixtureDiscreteProbPath(scheduler=CondOTScheduler())
        dyn_errors = (
            torch._dynamo.exc.UserError,
            torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode,
        )
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        ran_any = False
        skipped_reasons = []
        try:
            for dev in devices:
                with self.subTest(dynamic_unbacked_device=dev):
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
                        with torch._dynamo.config.patch(
                            capture_dynamic_output_shape_ops=True
                        ):
                            _probe = torch.compile(
                                lambda z_in, m_in: torch.softmax(z_in[m_in], dim=-1),
                                backend="aot_eager",
                                dynamic=True,
                                fullgraph=True,
                            )
                            _probe(z, torch.arange(8, device=dev) < 5)
                    except dyn_errors:
                        torch._dynamo.reset()
                        skipped_reasons.append(
                            f"{dev}: torch.softmax does not support unbacked u0 in PyTorch {torch.__version__}"
                        )
                        continue
                    torch._dynamo.reset()

                    ran_any = True
                    with torch._dynamo.config.patch(
                        capture_dynamic_output_shape_ops=True
                    ):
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
                            expected_k = torch.tensor(
                                [0.5, -1.5, 0.5, 0.5], device=dev
                            ).expand(k, 4)
                            torch.testing.assert_close(
                                out_k, expected_k, rtol=0.0, atol=1e-6
                            )
                    torch._dynamo.reset()
        finally:
            torch._dynamo.reset()
        if skipped_reasons and not ran_any:
            self.skipTest("; ".join(skipped_reasons))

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


if __name__ == "__main__":
    unittest.main()
