# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import math
import os
import sys
import unittest
from contextlib import contextmanager
from typing import Iterable, Iterator

import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_IMAGE_DIR = os.path.join(_REPO_ROOT, "examples", "image")


def _path_is_under(path: str, directory: str) -> bool:
    try:
        return os.path.commonpath([os.path.abspath(path), directory]) == directory
    except ValueError:
        return False


def _module_under_directory(mod: object, directory: str) -> bool:
    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str) and _path_is_under(mod_file, directory):
        return True
    mod_path = getattr(mod, "__path__", None)
    if isinstance(mod_path, Iterable):
        return any(
            isinstance(entry, str) and _path_is_under(entry, directory)
            for entry in mod_path
        )
    return False


@contextmanager
def _scoped_image_path() -> Iterator[None]:
    prev_modules = set(sys.modules.keys())
    sys.path.insert(0, _IMAGE_DIR)
    try:
        yield
    finally:
        if _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)
        for name in list(sys.modules.keys()):
            if name not in prev_modules and _module_under_directory(
                sys.modules[name], _IMAGE_DIR
            ):
                sys.modules.pop(name, None)


def _reference_qkv_attention(
    qkv: torch.Tensor, n_heads: int, legacy: bool
) -> torch.Tensor:
    bs, width, length = qkv.shape
    ch = width // (3 * n_heads)
    if legacy:
        q, k, v = qkv.reshape(bs * n_heads, ch * 3, length).split(ch, dim=1)
    else:
        q, k, v = (x.reshape(bs * n_heads, ch, length) for x in qkv.chunk(3, dim=1))
    scale = 1.0 / math.sqrt(ch)
    scores = torch.einsum("bct,bcs->bts", q.double(), k.double()) * scale
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("bts,bcs->bct", weights, v.double())
    return out.reshape(bs, n_heads * ch, length)


class TestImageUNetSDPA(unittest.TestCase):
    def test_qkv_attention_variants_match_float64_oracle_values_and_gradients(
        self,
    ) -> None:
        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            QKVAttention = unet_mod.QKVAttention
            QKVAttentionLegacy = unet_mod.QKVAttentionLegacy

            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                for legacy, cls in (
                    (True, QKVAttentionLegacy),
                    (False, QKVAttention),
                ):
                    attn = cls(n_heads=4)
                    for dtype, atol in (
                        (torch.float64, 1e-12),
                        (torch.float32, 1e-5),
                        (torch.bfloat16, 2e-2),
                        (torch.float16, 5e-3),
                    ):
                        with self.subTest(device=dev, legacy=legacy, dtype=dtype):
                            rng_devs = (
                                [torch.cuda.current_device()] if dev == "cuda" else []
                            )
                            with torch.random.fork_rng(devices=rng_devs):
                                if dev == "cuda":
                                    torch.cuda.manual_seed(801)
                                else:
                                    torch.default_generator.manual_seed(801)
                                qkv_base = torch.randn(
                                    2, 4 * 3 * 16, 32, device=dev, dtype=torch.float64
                                )
                                grad_out = torch.randn(
                                    2, 4 * 16, 32, device=dev, dtype=torch.float64
                                )

                            qkv_ref = (
                                qkv_base.to(dtype=dtype).double().requires_grad_(True)
                            )
                            out_ref = _reference_qkv_attention(
                                qkv_ref, n_heads=4, legacy=legacy
                            )
                            (g_ref,) = torch.autograd.grad(
                                (out_ref * grad_out).sum(), (qkv_ref,)
                            )

                            qkv_in = qkv_base.to(dtype=dtype).requires_grad_(True)
                            out_act = attn(qkv_in)
                            self.assertEqual(out_act.dtype, dtype)
                            self.assertEqual(out_act.shape, (2, 4 * 16, 32))
                            (g_act,) = torch.autograd.grad(
                                (out_act * grad_out.to(dtype=dtype)).sum(), (qkv_in,)
                            )

                            torch.testing.assert_close(
                                out_act.double(), out_ref, rtol=atol, atol=atol
                            )
                            torch.testing.assert_close(
                                g_act.double(), g_ref, rtol=atol, atol=atol
                            )

                    # Invalid width not divisible by 3 * n_heads must raise ValueError.
                    with self.assertRaises(ValueError):
                        attn(torch.zeros(1, 13, 8, device=dev))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_sdpa_avoids_quadratic_attention_matrix_memory(self) -> None:
        device = torch.device("cuda")
        dev_idx = torch.cuda.current_device()
        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            for legacy, cls in (
                (True, unet_mod.QKVAttentionLegacy),
                (False, unet_mod.QKVAttention),
            ):
                with self.subTest(legacy=legacy):
                    attn = cls(n_heads=4).to(device)
                    with torch.random.fork_rng(devices=[dev_idx]):
                        torch.cuda.manual_seed(802)
                        qkv = torch.randn(
                            16,
                            4 * 3 * 64,
                            1024,
                            device=device,
                            dtype=torch.float16,
                            requires_grad=True,
                        )
                    # Warm up SDPA backend before measuring peak delta.
                    out_w = attn(qkv)
                    out_w.sum().backward()
                    qkv.grad = None

                    torch.cuda.synchronize()
                    b0 = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    out = attn(qkv)
                    out.sum().backward()
                    torch.cuda.synchronize()
                    peak_mb = (torch.cuda.max_memory_allocated(device) - b0) / (1024**2)

                    self.assertEqual(out.shape, (16, 4 * 64, 1024))
                    self.assertTrue(torch.isfinite(out).all())
                    # Baseline einsum + float32 softmax allocates ~1,288 MiB for
                    # the (64, 1024, 1024) score matrix; FlashAttention SDPA uses ~64 MiB.
                    self.assertLess(peak_mb, 200.0)

    def test_double_backward_ode_likelihood_compile_and_count_flops(self) -> None:
        from flow_matching.solver import ODESolver
        from flow_matching.utils import ModelWrapper

        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

            # 1. Direct double backward (create_graph=True) matches float64 oracle
            # across CPU and CUDA for both QKVAttentionLegacy and QKVAttention.
            for dev in devices:
                for legacy, cls in (
                    (True, unet_mod.QKVAttentionLegacy),
                    (False, unet_mod.QKVAttention),
                ):
                    with self.subTest(double_bwd_dev=dev, legacy=legacy):
                        attn = cls(n_heads=4).to(dev)
                        rng_devs = (
                            [torch.cuda.current_device()] if dev == "cuda" else []
                        )
                        with torch.random.fork_rng(devices=rng_devs):
                            if dev == "cuda":
                                torch.cuda.manual_seed(803)
                            else:
                                torch.default_generator.manual_seed(803)
                            qkv_init = torch.randn(
                                2, 4 * 3 * 8, 16, device=dev, dtype=torch.float64
                            )
                        qkv = qkv_init.clone().requires_grad_(True)
                        (g1,) = torch.autograd.grad(
                            attn(qkv).sum(), (qkv,), create_graph=True
                        )
                        (g2,) = torch.autograd.grad((g1**2).sum(), (qkv,))

                        qkv_ref = qkv_init.clone().requires_grad_(True)
                        out_ref = _reference_qkv_attention(
                            qkv_ref, n_heads=4, legacy=legacy
                        )
                        (r1,) = torch.autograd.grad(
                            out_ref.sum(), (qkv_ref,), create_graph=True
                        )
                        (r2,) = torch.autograd.grad((r1**2).sum(), (qkv_ref,))
                        torch.testing.assert_close(g2, r2, rtol=1e-10, atol=1e-10)

            # 2. ODESolver(UNetModel).compute_likelihood(..., enable_grad=True) + backward
            # succeeds cleanly on CPU and CUDA (double backward through attention).
            class _UNetWrapper(ModelWrapper):
                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, **extras: object
                ) -> torch.Tensor:
                    return self.model(x, t.expand(x.shape[0]))

            for dev in devices:
                with self.subTest(ode_lik_dev=dev):
                    rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                    with torch.random.fork_rng(devices=rng_devs):
                        torch.default_generator.manual_seed(804)
                        if dev == "cuda":
                            torch.cuda.manual_seed(804)
                        unet = unet_mod.UNetModel(
                            in_channels=3,
                            model_channels=32,
                            out_channels=3,
                            num_res_blocks=1,
                            attention_resolutions=(2,),
                            channel_mult=(1, 2),
                            num_heads=2,
                            use_new_attention_order=True,
                        ).to(dev)
                        x1 = torch.randn(2, 3, 8, 8, device=dev)
                    solver = ODESolver(velocity_model=_UNetWrapper(unet))
                    with torch.random.fork_rng(devices=rng_devs):
                        if dev == "cuda":
                            torch.cuda.manual_seed(805)
                        else:
                            torch.default_generator.manual_seed(805)
                        _, ll = solver.compute_likelihood(
                            x_1=x1,
                            method="euler",
                            step_size=0.5,
                            log_p0=lambda x: -0.5 * x.square().flatten(1).sum(-1),
                            exact_divergence=False,
                            enable_grad=True,
                        )
                    ll.sum().backward()
                    self.assertTrue(torch.isfinite(ll).all())

            # 3. torch.compile(fullgraph=True) on CPU aot_eager + count_flops check.
            try:
                torch._dynamo.reset()
                attn_c = unet_mod.QKVAttention(n_heads=4)
                compiled_attn = torch.compile(
                    attn_c, fullgraph=True, backend="aot_eager"
                )
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(806)
                    qkv_c = torch.randn(2, 4 * 3 * 8, 16)
                torch.testing.assert_close(
                    compiled_attn(qkv_c), attn_c(qkv_c), rtol=1e-5, atol=1e-5
                )
            finally:
                torch._dynamo.reset()

            dummy_model = type("M", (), {"total_ops": torch.DoubleTensor([0.0])})()
            unet_mod.QKVAttention.count_flops(
                dummy_model, None, [torch.zeros(2, 32, 16)]
            )
            self.assertEqual(dummy_model.total_ops.item(), float(2 * 2 * 16 * 16 * 32))

            # 4. torch.func.jvp and native forward_ad dual tensors (under both grad
            # and no_grad) must match the reference attention JVP across CPU/CUDA
            # and both layouts.
            for dev in devices:
                for legacy, cls in (
                    (True, unet_mod.QKVAttentionLegacy),
                    (False, unet_mod.QKVAttention),
                ):
                    for dt, tol in (
                        (torch.float32, 1e-4),
                        (torch.float16, 2e-2),
                    ):
                        with self.subTest(jvp_dev=dev, legacy=legacy, dtype=dt):
                            attn_j = cls(n_heads=2).to(dev)
                            x_base = (
                                torch.linspace(
                                    -0.5, 0.5, 2 * 192 * 32, device=dev, dtype=dt
                                )
                                .reshape(2, 192, 32)
                                .requires_grad_(True)
                            )
                            tangent = torch.ones_like(x_base)
                            ref_jvp = torch.func.jvp(
                                lambda z: _reference_qkv_attention(
                                    z, n_heads=2, legacy=legacy
                                ),
                                (x_base.detach().double(),),
                                (tangent.double(),),
                            )
                            y_ref, dy_ref = ref_jvp[0], ref_jvp[1]

                            # torch.func.jvp
                            act_jvp = torch.func.jvp(attn_j, (x_base,), (tangent,))
                            y_j, dy_j = act_jvp[0], act_jvp[1]
                            torch.testing.assert_close(
                                y_j.double(), y_ref, rtol=tol, atol=tol
                            )
                            torch.testing.assert_close(
                                dy_j.double(), dy_ref, rtol=tol, atol=tol
                            )

                            # Native forward_ad dual tensors (including under no_grad)
                            for grad_on in (True, False):
                                with torch.set_grad_enabled(
                                    grad_on
                                ), torch.autograd.forward_ad.dual_level():
                                    dual_x = torch.autograd.forward_ad.make_dual(
                                        x_base.detach(), tangent
                                    )
                                    dual_y = attn_j(dual_x)
                                    primal_y, tangent_y = (
                                        torch.autograd.forward_ad.unpack_dual(dual_y)
                                    )
                                    self.assertIsNotNone(tangent_y)
                                    assert tangent_y is not None
                                    torch.testing.assert_close(
                                        primal_y.double(), y_ref, rtol=tol, atol=tol
                                    )
                                    torch.testing.assert_close(
                                        tangent_y.double(), dy_ref, rtol=tol, atol=tol
                                    )

            # 5. Composed torch.compile(..., fullgraph=True) + torch.func.jvp works
            # cleanly on CPU and CUDA for both attention layouts.
            for dev in devices:
                for cls in (unet_mod.QKVAttentionLegacy, unet_mod.QKVAttention):
                    with self.subTest(compile_jvp_dev=dev, cls=cls.__name__):
                        try:
                            torch._dynamo.reset()
                            attn_cj = cls(n_heads=2).to(dev)
                            compiled_jvp = torch.compile(
                                lambda a, da, _m=attn_cj: torch.func.jvp(
                                    _m, (a,), (da,)
                                ),
                                backend="aot_eager",
                                fullgraph=True,
                            )
                            x_cj = (
                                torch.linspace(-0.5, 0.5, 2 * 96 * 32, device=dev)
                                .reshape(2, 96, 32)
                                .requires_grad_(True)
                            )
                            dx_cj = torch.ones_like(x_cj)
                            eager_res = torch.func.jvp(attn_cj, (x_cj,), (dx_cj,))
                            comp_res = compiled_jvp(x_cj, dx_cj)
                            torch.testing.assert_close(
                                comp_res[0], eager_res[0], rtol=1e-5, atol=1e-5
                            )
                            torch.testing.assert_close(
                                comp_res[1], eager_res[1], rtol=1e-5, atol=1e-5
                            )

                            # Large-magnitude fp16 compiled JVP (unscaled Q@K^T = 80,000 > fp16 max)
                            # must accumulate in fp32 without NaN, even under enclosing autocast.
                            x_f16 = torch.full(
                                (2, 192, 32), 50.0, device=dev, dtype=torch.float16
                            )
                            v_f16 = torch.ones_like(x_f16)
                            with torch.amp.autocast(
                                device_type=dev, dtype=torch.float16
                            ):
                                f16_res = compiled_jvp(x_f16, v_f16)
                            torch.testing.assert_close(
                                f16_res[0],
                                torch.full(
                                    (2, 64, 32), 50.0, device=dev, dtype=torch.float16
                                ),
                                rtol=1e-2,
                                atol=1e-2,
                            )
                            torch.testing.assert_close(
                                f16_res[1],
                                torch.ones(
                                    (2, 64, 32), device=dev, dtype=torch.float16
                                ),
                                rtol=1e-2,
                                atol=1e-2,
                            )

                            # FP32 input under BF16 autocast in compiled JVP must return
                            # BF16 primal and tangent matching eager MATH SDPA JVP.
                            rng_devs = (
                                [torch.cuda.current_device()] if dev == "cuda" else []
                            )
                            with torch.random.fork_rng(devices=rng_devs):
                                torch.default_generator.manual_seed(173)
                                if dev == "cuda":
                                    torch.cuda.manual_seed(173)
                                x_ac = 4.0 * torch.randn(
                                    2, 96, 32, device=dev, dtype=torch.float32
                                )
                                dx_ac = torch.randn(
                                    2, 96, 32, device=dev, dtype=torch.float32
                                )
                            with torch.amp.autocast(
                                device_type=dev, dtype=torch.bfloat16
                            ):
                                eager_ac = torch.func.jvp(attn_cj, (x_ac,), (dx_ac,))
                                comp_ac = compiled_jvp(x_ac, dx_ac)
                            self.assertEqual(comp_ac[0].dtype, torch.bfloat16)
                            self.assertEqual(comp_ac[1].dtype, torch.bfloat16)
                            torch.testing.assert_close(
                                comp_ac[0], eager_ac[0], rtol=0.0, atol=0.0
                            )
                            torch.testing.assert_close(
                                comp_ac[1], eager_ac[1], rtol=0.0, atol=0.0
                            )

                            # Cross-precision autocast eligibility: FP16 inputs under
                            # BF16 autocast (and BF16 inputs under FP16 autocast)
                            # must match ordinary forward dtype in eager & compiled JVP.
                            for in_dt, ac_dt in (
                                (torch.float16, torch.bfloat16),
                                (torch.bfloat16, torch.float16),
                            ):
                                x_cross = x_ac.to(in_dt)
                                dx_cross = dx_ac.to(in_dt)
                                with torch.amp.autocast(device_type=dev, dtype=ac_dt):
                                    ord_out = attn_cj(x_cross)
                                    ej_out = torch.func.jvp(
                                        attn_cj, (x_cross,), (dx_cross,)
                                    )
                                    cj_out = compiled_jvp(x_cross, dx_cross)
                                self.assertEqual(ej_out[0].dtype, ord_out.dtype)
                                self.assertEqual(cj_out[0].dtype, ord_out.dtype)
                                torch.testing.assert_close(
                                    cj_out[0], ej_out[0], rtol=0.0, atol=0.0
                                )
                                torch.testing.assert_close(
                                    cj_out[1], ej_out[1], rtol=0.0, atol=0.0
                                )
                        finally:
                            torch._dynamo.reset()

    def test_first_order_backward_preserves_forward_autocast_and_pinned_backend(
        self,
    ) -> None:
        import torch.nn.functional as F

        def _native_sdpa(x: torch.Tensor, legacy: bool) -> torch.Tensor:
            bs, width, length = x.shape
            ch = width // 6
            if legacy:
                q, k, v = (
                    x.reshape(bs, 2, 3, ch, length)
                    .permute(2, 0, 1, 4, 3)
                    .contiguous()
                    .unbind(0)
                )
            else:
                q, k, v = (
                    x.reshape(bs, 3, 2, ch, length)
                    .permute(1, 0, 2, 4, 3)
                    .contiguous()
                    .unbind(0)
                )
            out = F.scaled_dot_product_attention(q, k, v)
            return out.transpose(-2, -1).reshape(bs, 2 * ch, length)

        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                rng_devs = [torch.cuda.current_device()] if dev == "cuda" else []
                with torch.random.fork_rng(devices=rng_devs):
                    torch.default_generator.manual_seed(807)
                    if dev == "cuda":
                        torch.cuda.manual_seed(807)
                    qkv = torch.randn(
                        2, 3 * 2 * 32, 64, device=dev, dtype=torch.float32
                    )
                    grad_out = torch.randn(
                        2, 2 * 32, 64, device=dev, dtype=torch.float32
                    )

                # 1. Forward-only torch.autocast (bfloat16) with backward outside
                # autocast must match native SDPA autograd bitwise.
                for legacy, cls in (
                    (True, unet_mod.QKVAttentionLegacy),
                    (False, unet_mod.QKVAttention),
                ):
                    with self.subTest(autocast_dev=dev, legacy=legacy):
                        x_ref = qkv.clone().requires_grad_(True)
                        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                            y_ref = _native_sdpa(x_ref, legacy=legacy)
                        (g_ref,) = torch.autograd.grad(
                            y_ref, (x_ref,), grad_out.bfloat16()
                        )

                        x_act = qkv.clone().requires_grad_(True)
                        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                            y_act = cls(n_heads=2)(x_act)
                        (g_act,) = torch.autograd.grad(
                            y_act, (x_act,), grad_out.bfloat16()
                        )
                        torch.testing.assert_close(y_act, y_ref, rtol=0.0, atol=0.0)
                        torch.testing.assert_close(g_act, g_ref, rtol=0.0, atol=0.0)

                    # 2. Forward-only pinned MATH backend + BF16 autocast with TWO
                    # backward passes (retain_graph=True) outside both contexts must
                    # stay bitwise identical on both the 1st and 2nd VJP.
                    for legacy, cls in (
                        (True, unet_mod.QKVAttentionLegacy),
                        (False, unet_mod.QKVAttention),
                    ):
                        with self.subTest(pinned_math_retain_dev=dev, legacy=legacy):
                            x_ref = qkv.clone().requires_grad_(True)
                            with (
                                unet_mod._math_sdp_context(),
                                torch.amp.autocast(
                                    device_type=dev, dtype=torch.bfloat16
                                ),
                            ):
                                y_ref = _native_sdpa(x_ref, legacy=legacy)
                            (g_ref_1,) = torch.autograd.grad(
                                y_ref, (x_ref,), grad_out.bfloat16(), retain_graph=True
                            )
                            (g_ref_2,) = torch.autograd.grad(
                                y_ref, (x_ref,), grad_out.bfloat16()
                            )

                            x_act = qkv.clone().requires_grad_(True)
                            with (
                                unet_mod._math_sdp_context(),
                                torch.amp.autocast(
                                    device_type=dev, dtype=torch.bfloat16
                                ),
                            ):
                                y_act = cls(n_heads=2)(x_act)
                            (g_act_1,) = torch.autograd.grad(
                                y_act, (x_act,), grad_out.bfloat16(), retain_graph=True
                            )
                            (g_act_2,) = torch.autograd.grad(
                                y_act, (x_act,), grad_out.bfloat16()
                            )
                            torch.testing.assert_close(
                                g_act_1, g_ref_1, rtol=0.0, atol=0.0
                            )
                            torch.testing.assert_close(
                                g_act_2, g_ref_2, rtol=0.0, atol=0.0
                            )
                            torch.testing.assert_close(
                                g_act_2, g_act_1, rtol=0.0, atol=0.0
                            )

    def test_create_graph_backward_matches_native_sdpa_under_forward_only_autocast(
        self,
    ) -> None:
        import torch.nn.functional as F

        def _native(x: torch.Tensor) -> torch.Tensor:
            q, k, v = (
                x.reshape(2, 3, 2, 16, 32).permute(1, 0, 2, 4, 3).contiguous().unbind(0)
            )
            out = F.scaled_dot_product_attention(q, k, v)
            return out.transpose(-2, -1).reshape(2, 32, 32)

        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for dev in devices:
                with self.subTest(device=dev):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(808)
                        qkv = 4.0 * torch.randn(2, 96, 32)
                    grads = []
                    for fn in (_native, unet_mod.QKVAttention(n_heads=2)):
                        x = qkv.to(dev).requires_grad_(True)
                        with (
                            unet_mod._math_sdp_context(),
                            torch.amp.autocast(device_type=dev, dtype=torch.bfloat16),
                        ):
                            y = fn(x)
                        (g,) = torch.autograd.grad(
                            y.float().square().sum(), (x,), create_graph=True
                        )
                        grads.append(g)
                    torch.testing.assert_close(grads[1], grads[0], rtol=0.0, atol=0.0)

                    # Forward and 1st-order backward must emit zero DeprecationWarnings.
                    import warnings

                    x_w = qkv.to(dev).requires_grad_(True)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", DeprecationWarning)
                        y_w = unet_mod.QKVAttention(n_heads=2)(x_w)
                        y_w.sum().backward()
                    dep_warns = [
                        w for w in caught if issubclass(w.category, DeprecationWarning)
                    ]
                    self.assertEqual(dep_warns, [])

    def test_checkpoint_sdpa_avoids_forward_graph_hbm_leak_and_prehook_legacy_strict_load(
        self,
    ) -> None:
        import torch.nn.functional as F

        with _scoped_image_path():
            unet_mod = importlib.import_module("models.unet")
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

            # 1. Normal eager forward+1st-order backward runs SDPA ONCE (uses ctx.forward_graph),
            #    while checkpoint(..., use_reentrant=False) and save_on_cpu() skip forward_graph
            #    and preserve exact 1st/2nd-order gradients (including aliased q is k) and
            #    disable_saved_tensors_hooks error messages.
            for dev in devices:
                with self.subTest(device=dev, check="checkpoint_and_save_on_cpu"):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(909)
                        qkv = torch.randn(2, 96, 32)
                    attn = unet_mod.QKVAttention(n_heads=2).to(dev)
                    orig_sdpa = F.scaled_dot_product_attention
                    sdpa_calls = 0

                    def _counting_sdpa(*args, **kwargs):
                        nonlocal sdpa_calls
                        sdpa_calls += 1
                        return orig_sdpa(*args, **kwargs)

                    # Normal eager: 1st-order forward + backward calls SDPA ONCE.
                    x_n = qkv.detach().clone().to(dev).requires_grad_(True)
                    F.scaled_dot_product_attention = _counting_sdpa  # type: ignore[assignment]
                    try:
                        y_n = attn(x_n)
                        y_n.square().sum().backward()
                    finally:
                        F.scaled_dot_product_attention = orig_sdpa  # type: ignore[assignment]
                    self.assertEqual(sdpa_calls, 1)

                    # save_on_cpu(): skips forward_graph (forward + backward recompute = 2 calls).
                    sdpa_calls = 0
                    x_sc = qkv.detach().clone().to(dev).requires_grad_(True)
                    F.scaled_dot_product_attention = _counting_sdpa  # type: ignore[assignment]
                    try:
                        with torch.autograd.graph.save_on_cpu():
                            y_sc = attn(x_sc)
                        y_sc.square().sum().backward()
                    finally:
                        F.scaled_dot_product_attention = orig_sdpa  # type: ignore[assignment]
                    self.assertEqual(sdpa_calls, 2)
                    assert x_n.grad is not None and x_sc.grad is not None
                    self.assertIsNot(x_sc, x_n)
                    torch.testing.assert_close(
                        x_sc.grad, x_n.grad, rtol=1e-5, atol=1e-5
                    )

                    # disable_saved_tensors_hooks preserves its custom error message.
                    with torch.autograd.graph.disable_saved_tensors_hooks(
                        "custom-disable-msg"
                    ):
                        self.assertFalse(unet_mod._has_active_saved_tensors_hooks())
                        x_dis = qkv.detach().clone().to(dev).requires_grad_(True)
                        y_dis = attn(x_dis)
                        y_dis.square().sum().backward()
                        with self.assertRaisesRegex(RuntimeError, "custom-disable-msg"):
                            with torch.autograd.graph.save_on_cpu():
                                pass

                    x_ref = qkv.detach().clone().to(dev).requires_grad_(True)
                    y_ref = attn(x_ref)
                    (g1_ref,) = torch.autograd.grad(
                        y_ref.square().sum(), (x_ref,), create_graph=True
                    )
                    (g2_ref,) = torch.autograd.grad(g1_ref.square().sum(), (x_ref,))

                    x_ck = qkv.detach().clone().to(dev).requires_grad_(True)
                    y_ck = torch.utils.checkpoint.checkpoint(
                        attn, x_ck, use_reentrant=False
                    )
                    (g1_ck,) = torch.autograd.grad(
                        y_ck.square().sum(), (x_ck,), create_graph=True
                    )
                    (g2_ck,) = torch.autograd.grad(g1_ck.square().sum(), (x_ck,))
                    torch.testing.assert_close(y_ck, y_ref, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(g1_ck, g1_ref, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(g2_ck, g2_ref, rtol=1e-5, atol=1e-5)

                    # Aliased q is k double backward under checkpoint & save_on_cpu() in float64.
                    q_al = (
                        qkv[:, :32, :]
                        .reshape(2, 2, 16, 32)
                        .transpose(-2, -1)
                        .to(device=dev, dtype=torch.float64)
                    )
                    v_al = (
                        qkv[:, 64:, :]
                        .reshape(2, 2, 16, 32)
                        .transpose(-2, -1)
                        .to(device=dev, dtype=torch.float64)
                    )
                    q_r = q_al.clone().requires_grad_(True)
                    v_r = v_al.clone().requires_grad_(True)
                    with unet_mod._math_sdp_context():
                        y_al_r = F.scaled_dot_product_attention(q_r, q_r, v_r)
                    (gq1_r,) = torch.autograd.grad(
                        y_al_r.square().sum(), (q_r,), create_graph=True
                    )
                    (gq2_r,) = torch.autograd.grad(gq1_r.square().sum(), (q_r,))
                    for mode_al in ("checkpoint", "save_on_cpu"):
                        q_t = q_al.clone().requires_grad_(True)
                        v_t = v_al.clone().requires_grad_(True)
                        if mode_al == "checkpoint":
                            y_al_t = torch.utils.checkpoint.checkpoint(
                                lambda qa, va: unet_mod._sdpa(qa, qa, va),
                                q_t,
                                v_t,
                                use_reentrant=False,
                            )
                        else:
                            with torch.autograd.graph.save_on_cpu():
                                y_al_t = unet_mod._sdpa(q_t, q_t, v_t)
                        (gq1_t,) = torch.autograd.grad(
                            y_al_t.square().sum(), (q_t,), create_graph=True
                        )
                        (gq2_t,) = torch.autograd.grad(gq1_t.square().sum(), (q_t,))
                        torch.testing.assert_close(gq1_t, gq1_r, rtol=1e-10, atol=1e-10)
                        torch.testing.assert_close(gq2_t, gq2_r, rtol=1e-10, atol=1e-10)

            # 2. CUDA peak HBM under checkpoint(use_reentrant=False) on 8x AttentionBlock
            #    drops from ~448 MiB (leaked ctx.forward_graph) to ~152 MiB (< 250 MiB).
            if torch.cuda.is_available():
                dev_idx = torch.cuda.current_device()
                with torch.random.fork_rng(devices=[dev_idx]):
                    torch.cuda.manual_seed(910)
                    attns = torch.nn.ModuleList(
                        [
                            unet_mod.AttentionBlock(
                                256, num_heads=4, use_checkpoint=False
                            )
                            for _ in range(8)
                        ]
                    ).cuda()
                    xa = torch.randn(8, 256, 32, 32, device="cuda", requires_grad=True)

                def _run_ckpt() -> torch.Tensor:
                    h = xa
                    for blk in attns:
                        h = torch.utils.checkpoint.checkpoint(
                            blk, h, use_reentrant=False
                        )
                    return h

                # Warm up once, then measure peak HBM cleanly.
                y_w = _run_ckpt()
                y_w.sum().backward()
                attns.zero_grad(set_to_none=True)
                xa.grad = None
                del y_w
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                base_mem = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                y_m = _run_ckpt()
                y_m.sum().backward()
                torch.cuda.synchronize()
                peak_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
                del y_m
                self.assertLess(
                    peak_mib,
                    250.0,
                    msg=f"Checkpointed 8x AttentionBlock peak HBM {peak_mib:.1f} MiB exceeded 250 MiB",
                )

            # 3. Legacy checkpoint without _time_factor whose time_embed.0.bias is restored
            #    by a user load_state_dict pre-hook must still fail strict load into time_factor=1000.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(911)
                m_legacy = unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    time_factor=1.0,
                )
                m_scaled = unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    time_factor=1000.0,
                )
            sd = m_legacy.state_dict()
            sd.pop("_time_factor", None)
            sd["time_mlp.bias"] = sd.pop("time_embed.0.bias")

            def _migrate_pre_hook(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ) -> None:
                old_k = prefix + "time_mlp.bias"
                if old_k in state_dict:
                    state_dict[prefix + "time_embed.0.bias"] = state_dict.pop(old_k)

            m_scaled._register_load_state_dict_pre_hook(_migrate_pre_hook)
            with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                m_scaled.load_state_dict(sd, strict=True)

            # Descendant pre-hook on time_embed[0] (both direct and wrapped in nn.Sequential)
            # must also fail strict load into time_factor=1000 when _time_factor is absent.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(912)
                m_child = unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    time_factor=1000.0,
                )
            sd_child = m_legacy.state_dict()
            sd_child.pop("_time_factor", None)
            sd_child["time_embed.0.old_bias"] = sd_child.pop("time_embed.0.bias")

            def _child_migrate(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            ) -> None:
                old_k = prefix + "old_bias"
                if old_k in state_dict:
                    state_dict[prefix + "bias"] = state_dict.pop(old_k)

            m_child.time_embed[0]._register_load_state_dict_pre_hook(_child_migrate)
            with self.assertRaisesRegex(RuntimeError, "_time_factor"):
                m_child.load_state_dict(dict(sd_child), strict=True)

            seq_child = torch.nn.Sequential(m_child)
            sd_seq = {f"0.{k}": v for k, v in sd_child.items()}
            with self.assertRaisesRegex(RuntimeError, r"0\._time_factor"):
                seq_child.load_state_dict(sd_seq, strict=True)


if __name__ == "__main__":
    unittest.main()
