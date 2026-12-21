# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import torch
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_MISSING = object()


def _make_stub_module(
    name: str, attrs: Optional[Dict[str, Any]] = None
) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.util.spec_from_loader(name, None)
    if attrs:
        for k, v in attrs.items():
            setattr(mod, k, v)
    return mod


def _make_optional_image_stubs() -> Dict[str, types.ModuleType]:
    """Minimal stubs for optional PIL/torchvision/torchmetrics so tests run in minimal CI."""

    class _FakeMeanMetric:
        def __init__(self) -> None:
            self._vals: List[float] = []

        def to(self, *_a: Any, **_kw: Any) -> "_FakeMeanMetric":
            return self

        def reset(self) -> None:
            self._vals.clear()

        def update(self, val: torch.Tensor) -> None:
            self._vals.append(float(val.detach().cpu().item()))

        def compute(self) -> torch.Tensor:
            if not self._vals:
                return torch.tensor(0.0)
            return torch.tensor(sum(self._vals) / len(self._vals))

    class _FakePILImage:
        @staticmethod
        def fromarray(_arr: Any, _mode: str = "RGB") -> Any:
            class _Img:
                def save(self, path: Any) -> None:
                    pathlib.Path(path).write_bytes(b"png")

            return _Img()

    tm_mod = _make_stub_module("torchmetrics")
    tm_agg = _make_stub_module(
        "torchmetrics.aggregation", {"MeanMetric": _FakeMeanMetric}
    )
    tm_mod.aggregation = tm_agg  # type: ignore[attr-defined]

    tv_mod = _make_stub_module("torchvision")
    tv_utils = _make_stub_module(
        "torchvision.utils",
        {
            "save_image": lambda _t, fp, **_kw: pathlib.Path(fp).write_bytes(b"snap"),
        },
    )
    tv_datasets = _make_stub_module(
        "torchvision.datasets", {"CIFAR10": object, "ImageFolder": object}
    )
    tv_transforms = _make_stub_module("torchvision.transforms")
    tv_transforms_v2 = _make_stub_module(
        "torchvision.transforms.v2",
        {
            "Compose": lambda x: x,
            "RandomHorizontalFlip": object,
            "ToDtype": object,
            "ToImage": object,
        },
    )
    tv_transforms.v2 = tv_transforms_v2  # type: ignore[attr-defined]
    tv_mod.utils = tv_utils  # type: ignore[attr-defined]
    tv_mod.datasets = tv_datasets  # type: ignore[attr-defined]
    tv_mod.transforms = tv_transforms  # type: ignore[attr-defined]

    pil_mod = _make_stub_module("PIL")
    pil_img = _make_stub_module("PIL.Image", {"fromarray": _FakePILImage.fromarray})
    pil_mod.Image = pil_img  # type: ignore[attr-defined]

    return {
        "torchmetrics": tm_mod,
        "torchmetrics.aggregation": tm_agg,
        "torchvision": tv_mod,
        "torchvision.utils": tv_utils,
        "torchvision.datasets": tv_datasets,
        "torchvision.transforms": tv_transforms,
        "torchvision.transforms.v2": tv_transforms_v2,
        "PIL": pil_mod,
        "PIL.Image": pil_img,
    }


@contextmanager
def _scoped_image_modules(
    extra_stubs: Optional[Dict[str, types.ModuleType]] = None,
) -> Iterator[None]:
    added = _IMAGE_DIR not in sys.path
    if added:
        sys.path.insert(0, _IMAGE_DIR)
    top_names = ("models", "training", "train", "submitit_train", "train_arg_parser")
    prefixes = tuple(f"{name}." for name in top_names)
    saved_local = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
    stubs: Dict[str, types.ModuleType] = {}
    if extra_stubs:
        stubs.update(extra_stubs)
    saved_stubs: Dict[str, Any] = {k: sys.modules.get(k, _MISSING) for k in stubs}
    try:
        for k in list(saved_local):
            sys.modules.pop(k, None)
        sys.modules.update(stubs)
        yield
    finally:
        for k in [
            k for k in list(sys.modules) if k in top_names or k.startswith(prefixes)
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_local)
        for k, old in saved_stubs.items():
            if old is _MISSING:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        if added and _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)


class TestImageModelsAndTrainingFixes(unittest.TestCase):
    def test_unet_checkpointing_groupnorm32_fourier_constant_emb_and_ema_cleanup(
        self,
    ) -> None:
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with _scoped_image_modules(), torch.random.fork_rng(devices=cuda_devs):
            torch.default_generator.manual_seed(101)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(101)
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")
            ema_mod = importlib.import_module("models.ema")

            # 1. ConstantEmbedding initializes in [-1/sqrt(in_channels), +1/sqrt(in_channels)].
            ce = unet_mod.ConstantEmbedding(384, 768)
            bound = 384.0**-0.5
            self.assertLessEqual(
                float(ce.embedding_table.abs().max().item()), bound + 1e-6
            )

            # 2. Gradient checkpointing works (import + non-reentrant -> non-None backbone grads
            #    even when input_projection=False, ignore_time=True, inputs.requires_grad=False).
            u_ckpt = unet_mod.UNetModel(
                in_channels=32,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(2,),
                channel_mult=(1, 2),
                use_checkpoint=True,
                input_projection=False,
                ignore_time=True,
                num_classes=None,
            )
            with torch.no_grad():
                for p in u_ckpt.parameters():
                    if p.abs().max() == 0:
                        p.normal_(0, 0.1)
            x_in = torch.randn(2, 32, 8, 8)
            t_in = torch.tensor([0.2, 0.8])
            u_ckpt(x_in, t_in).square().mean().backward()
            in_block_grads = [
                p.grad
                for n, p in u_ckpt.named_parameters()
                if n.startswith("input_blocks.1.0.")
            ]
            self.assertTrue(len(in_block_grads) > 0)
            self.assertTrue(all(g is not None for g in in_block_grads))

            # 3. GroupNorm32 works in .half() and .bfloat16() on CPU (and CUDA if available).
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(gn_dtype=str(dtype)):
                    u_dt = unet_mod.UNetModel(
                        in_channels=3,
                        model_channels=32,
                        out_channels=3,
                        num_res_blocks=1,
                        attention_resolutions=(),
                        channel_mult=(1,),
                    ).to(dtype=dtype)
                    y_dt = u_dt(
                        torch.randn(2, 3, 8, 8, dtype=dtype),
                        torch.tensor([0.1, 0.9], dtype=dtype),
                    )
                    self.assertEqual(y_dt.dtype, dtype)

            if torch.cuda.is_available():
                u_cu = unet_mod.UNetModel(
                    in_channels=3,
                    model_channels=32,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    use_checkpoint=True,
                ).cuda()
                u_cu(
                    torch.randn(2, 3, 8, 8, device="cuda"),
                    torch.tensor([0.3, 0.7], device="cuda"),
                ).square().mean().backward()
                for dtype in (torch.float16, torch.bfloat16):
                    u_cu_dt = unet_mod.UNetModel(
                        in_channels=3,
                        model_channels=32,
                        out_channels=3,
                        num_res_blocks=1,
                        attention_resolutions=(),
                        channel_mult=(1,),
                    ).to(device="cuda", dtype=dtype)
                    y_cu_dt = u_cu_dt(
                        torch.randn(2, 3, 8, 8, device="cuda", dtype=dtype),
                        torch.tensor([0.2, 0.8], device="cuda", dtype=dtype),
                    )
                    self.assertEqual(y_cu_dt.dtype, dtype)

            # 4. with_fourier_features=True supports arbitrary in_channels and dims (1D/2D/3D),
            #    and fails loud when input_projection=False (including DiscreteUNetModel).
            for in_ch, dims, spatial in (
                (1, 2, (8, 8)),
                (4, 2, (8, 8)),
                (3, 1, (8,)),
                (3, 3, (4, 4, 4)),
            ):
                with self.subTest(in_ch=in_ch, dims=dims):
                    u_ff = unet_mod.UNetModel(
                        in_channels=in_ch,
                        model_channels=32,
                        out_channels=in_ch,
                        num_res_blocks=1,
                        attention_resolutions=(),
                        channel_mult=(1,),
                        dims=dims,
                        with_fourier_features=True,
                    )
                    x_ff = torch.randn(2, in_ch, *spatial)
                    out_ff = u_ff(x_ff, torch.tensor([0.2, 0.8]))
                    self.assertEqual(tuple(out_ff.shape), (2, in_ch, *spatial))

            with self.assertRaises(ValueError):
                disc_mod.DiscreteUNetModel(
                    vocab_size=16,
                    in_channels=3,
                    model_channels=96,
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                    with_fourier_features=True,
                )

            # 5. DiscreteUNetModel supports out_channels != in_channels.
            du = disc_mod.DiscreteUNetModel(
                vocab_size=16,
                in_channels=3,
                model_channels=96,
                out_channels=1,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
            )
            du_out = du(
                torch.randint(0, 16, (2, 3, 8, 8)),
                torch.tensor([0.2, 0.8]),
                extra={},
            )
            self.assertEqual(tuple(du_out.shape), (2, 1, 8, 8, 16))

            # 6. Atomic _time_factor rejection on UNetModel and leak-free EMA.eval().load_state_dict.
            u_src = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                time_factor=1000.0,
            )
            u_dst = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                time_factor=1.0,
            )
            ema_src = ema_mod.EMA(u_src)
            ema_src.update_ema()
            ema_dst = ema_mod.EMA(u_dst)
            with torch.no_grad():
                u_src.input_blocks[0][0].weight.fill_(77.0)
                u_dst.input_blocks[0][0].weight.fill_(2.0)
            good_sd = {k: v.clone() for k, v in ema_dst.state_dict().items()}
            ema_dst.eval()
            src_sd = ema_src.state_dict()
            orig_first_tensor = src_sd["model.input_blocks.0.0.weight"]
            with torch.inference_mode():
                with self.assertRaises(ValueError):
                    ema_dst.load_state_dict(src_sd, assign=True)
            self.assertFalse(hasattr(ema_dst, "_pending_load_info"))
            self.assertIs(src_sd["model.input_blocks.0.0.weight"], orig_first_tensor)
            self.assertEqual(int(ema_dst.num_updates.item()), 0)
            self.assertFalse(ema_dst.num_updates.is_inference())
            # Subsequent assign=False load outside inference_mode must succeed cleanly.
            ema_dst.load_state_dict(good_sd, assign=False)
            # Parent nn.Sequential wrapping EMA must also reject cleanly without leaking _pending_load_info.
            parent_seq = nn.Sequential(ema_dst)
            bad_parent_sd = {f"0.{k}": v.clone() for k, v in src_sd.items()}
            with self.assertRaises(ValueError):
                parent_seq.load_state_dict(bad_parent_sd, assign=True)
            self.assertFalse(hasattr(ema_dst, "_pending_load_info"))
            self.assertEqual(int(ema_dst.num_updates.item()), 0)
            ema_dst.train()
            self.assertTrue(
                bool(
                    torch.equal(
                        u_dst.input_blocks[0][0].weight,
                        torch.full_like(u_dst.input_blocks[0][0].weight, 2.0),
                    )
                )
            )

    def test_grad_scaler_nan_empty_and_train_loop_amp_skip_tail_accum(self) -> None:
        stubs = _make_optional_image_stubs()
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with (
            _scoped_image_modules(extra_stubs=stubs),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(103)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(103)
            gs_mod = importlib.import_module("training.grad_scaler")
            tl_mod = importlib.import_module("training.train_loop")
            ema_mod = importlib.import_module("models.ema")

            # 1. get_grad_norm_ propagates NaN for norm_type=inf and handles empty grads.
            p1 = nn.Parameter(torch.tensor([1.0, 2.0]))
            p2 = nn.Parameter(torch.tensor([0.5, 0.5]))
            p_empty = nn.Parameter(torch.empty(0))
            p1.grad = torch.tensor([1.0, 2.0])
            p2.grad = torch.tensor([float("nan"), 0.5])
            p_empty.grad = torch.empty(0)
            self.assertTrue(
                bool(torch.isnan(gs_mod.get_grad_norm_([p1, p2], norm_type=torch.inf)))
            )
            self.assertEqual(
                float(gs_mod.get_grad_norm_([p_empty], norm_type=torch.inf).item()), 0.0
            )
            self.assertEqual(
                float(gs_mod.get_grad_norm_([p1, p_empty], norm_type=torch.inf).item()),
                2.0,
            )

            # Tiny model for train_one_epoch checks.
            class _TinyImgModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.conv = nn.Conv2d(3, 3, 1)

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any = None
                ) -> torch.Tensor:
                    return self.conv(x)

            # 2. accum_iter <= 0 or bool raises ValueError.
            base_args = argparse.Namespace(
                accum_iter=0,
                discrete_flow_matching=False,
                class_drop_prob=0.0,
                skewed_timesteps=False,
                test_run=False,
            )
            m = _TinyImgModel()
            opt = torch.optim.SGD(m.parameters(), lr=0.1)
            sched = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=1.0, end_factor=0.5, total_iters=2
            )
            scaler = gs_mod.NativeScalerWithGradNormCount(device="cpu", enabled=False)
            batches = [
                (torch.rand(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))
                for _ in range(3)
            ]
            for bad_acc in (0, -1, False):
                base_args.accum_iter = bad_acc
                with self.subTest(bad_acc=bad_acc), self.assertRaises(ValueError):
                    tl_mod.train_one_epoch(
                        m,
                        batches,
                        opt,
                        sched,
                        torch.device("cpu"),
                        0,
                        scaler,
                        base_args,
                    )

            # 3. Tail accumulated batches (3 batches, accum_iter=4) must flush update + EMA + lr_schedule.
            ema_m = ema_mod.EMA(_TinyImgModel(), decay=0.9)
            opt2 = torch.optim.SGD(
                [p for p in ema_m.parameters() if p.requires_grad], lr=0.1
            )
            sched2 = torch.optim.lr_scheduler.LinearLR(
                opt2, start_factor=1.0, end_factor=0.5, total_iters=2
            )
            w_before = ema_m.model.conv.weight.detach().clone()
            base_args.accum_iter = 4
            tl_mod.train_one_epoch(
                ema_m, batches, opt2, sched2, torch.device("cpu"), 0, scaler, base_args
            )
            self.assertFalse(bool(torch.equal(w_before, ema_m.model.conv.weight)))
            self.assertEqual(int(ema_m.num_updates.item()), 1)
            self.assertLess(opt2.param_groups[0]["lr"], 0.1)

            # 4. Skipped AMP step must NOT advance EMA or lr_schedule.
            ema_skip = ema_mod.EMA(_TinyImgModel(), decay=0.9)
            opt_skip = torch.optim.SGD(
                [p for p in ema_skip.parameters() if p.requires_grad], lr=0.1
            )
            sched_skip = torch.optim.lr_scheduler.LinearLR(
                opt_skip, start_factor=1.0, end_factor=0.5, total_iters=2
            )

            class _SkippedScaler:
                last_step_skipped = True

                def __call__(self, loss: torch.Tensor, *_a: Any, **_kw: Any) -> None:
                    loss.backward()
                    self.last_step_skipped = True

            base_args.accum_iter = 1
            tl_mod.train_one_epoch(
                ema_skip,
                batches[:1],
                opt_skip,
                sched_skip,
                torch.device("cpu"),
                0,
                _SkippedScaler(),
                base_args,
            )
            self.assertEqual(int(ema_skip.num_updates.item()), 0)
            self.assertEqual(opt_skip.param_groups[0]["lr"], 0.1)

            # 5. Unsized DataLoader(IterableDataset) and plain generators (including
            #    trailing partial accumulation window 3 < accum_iter=4) must flush cleanly.
            class _IterDS(torch.utils.data.IterableDataset):
                def __iter__(self) -> Iterator[Any]:
                    for _ in range(3):
                        yield (torch.rand(3, 4, 4), torch.tensor(0, dtype=torch.long))

            ema_iter = ema_mod.EMA(_TinyImgModel(), decay=0.9)
            opt_iter = torch.optim.SGD(
                [p for p in ema_iter.parameters() if p.requires_grad], lr=0.1
            )
            sched_iter = torch.optim.lr_scheduler.LinearLR(
                opt_iter, start_factor=1.0, end_factor=0.5, total_iters=2
            )
            w_iter_before = ema_iter.model.conv.weight.detach().clone()
            iter_dl = torch.utils.data.DataLoader(_IterDS(), batch_size=1)
            base_args.accum_iter = 4
            tl_mod.train_one_epoch(
                ema_iter,
                iter_dl,
                opt_iter,
                sched_iter,
                torch.device("cpu"),
                0,
                scaler,
                base_args,
            )
            self.assertFalse(
                bool(torch.equal(w_iter_before, ema_iter.model.conv.weight))
            )
            self.assertEqual(int(ema_iter.num_updates.item()), 1)

            gen_dl = (b for b in batches[:2])
            base_args.accum_iter = 2
            tl_mod.train_one_epoch(
                m, gen_dl, opt, sched, torch.device("cpu"), 0, scaler, base_args
            )

            # 6. Loader whose __len__ underestimates yielded batches (like a multi-worker
            #    sized IterableDataset with len(dl)=3 yielding 4 batches) must never
            #    divide by zero or produce non-finite weights, and must match materialized list.
            class _UnderestimatedLenLoader:
                def __init__(self, items: List[Any], reported_len: int) -> None:
                    self._items = items
                    self._reported_len = reported_len

                def __len__(self) -> int:
                    return self._reported_len

                def __iter__(self) -> Iterator[Any]:
                    return iter(self._items)

            four_batches = [
                (torch.full((2, 3, 4, 4), 0.1 * i), torch.zeros(2, dtype=torch.long))
                for i in range(2)
            ] + [
                (torch.full((1, 3, 4, 4), 0.1 * i), torch.zeros(1, dtype=torch.long))
                for i in range(2, 4)
            ]
            for acc_val, expected_updates in ((3, 2), (4, 1)):
                with self.subTest(underestimated_accum=acc_val):
                    base_args.accum_iter = acc_val
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(301)
                        ema_ref = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                        opt_ref = torch.optim.SGD(
                            [p for p in ema_ref.parameters() if p.requires_grad], lr=0.1
                        )
                        sched_ref = torch.optim.lr_scheduler.StepLR(
                            opt_ref, step_size=1, gamma=0.5
                        )
                        tl_mod.train_one_epoch(
                            ema_ref,
                            four_batches,
                            opt_ref,
                            sched_ref,
                            torch.device("cpu"),
                            0,
                            scaler,
                            base_args,
                        )
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(301)
                        ema_est = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                        opt_est = torch.optim.SGD(
                            [p for p in ema_est.parameters() if p.requires_grad], lr=0.1
                        )
                        sched_est = torch.optim.lr_scheduler.StepLR(
                            opt_est, step_size=1, gamma=0.5
                        )
                        tl_mod.train_one_epoch(
                            ema_est,
                            _UnderestimatedLenLoader(four_batches, reported_len=3),
                            opt_est,
                            sched_est,
                            torch.device("cpu"),
                            0,
                            scaler,
                            base_args,
                        )
                    self.assertEqual(int(ema_est.num_updates.item()), expected_updates)
                    self.assertEqual(
                        int(ema_est.num_updates.item()), int(ema_ref.num_updates.item())
                    )
                    self.assertTrue(
                        all(bool(torch.isfinite(p).all()) for p in ema_est.parameters())
                    )
                    torch.testing.assert_close(
                        ema_est.model.conv.weight,
                        ema_ref.model.conv.weight,
                        rtol=1e-6,
                        atol=1e-6,
                    )

            # Real CUDA GradScaler inf-grad skip test across BOTH fused=False and fused=True!
            if torch.cuda.is_available():
                for fused in (False, True):
                    with self.subTest(fused=fused):
                        ema_cu = ema_mod.EMA(_TinyImgModel(), decay=0.9).cuda()
                        opt_cu = torch.optim.AdamW(
                            [p for p in ema_cu.parameters() if p.requires_grad],
                            lr=0.1,
                            fused=fused,
                        )
                        sched_cu = torch.optim.lr_scheduler.LinearLR(
                            opt_cu, start_factor=1.0, end_factor=0.5, total_iters=2
                        )
                        scaler_cu = gs_mod.NativeScalerWithGradNormCount(
                            device="cuda", enabled=True
                        )
                        h = ema_cu.model.conv.weight.register_hook(
                            lambda g: torch.full_like(g, float("inf"))
                        )
                        try:
                            base_args.accum_iter = 1
                            tl_mod.train_one_epoch(
                                ema_cu,
                                batches[:1],
                                opt_cu,
                                sched_cu,
                                torch.device("cuda:0"),
                                0,
                                scaler_cu,
                                base_args,
                            )
                        finally:
                            h.remove()
                        self.assertTrue(scaler_cu.last_step_skipped)
                        self.assertEqual(int(ema_cu.num_updates.item()), 0)
                        self.assertEqual(opt_cu.param_groups[0]["lr"], 0.1)

    def test_eval_loop_cfg_discrete_mask_edm_save_fid_and_batch_size_one(self) -> None:
        stubs = _make_optional_image_stubs()
        fid_compute_counts: List[int] = []

        class _StrictFakeFID:
            def __init__(self, normalize: bool = True) -> None:
                self.real_n = 0
                self.fake_n = 0

            def to(self, *_a: Any, **_kw: Any) -> "_StrictFakeFID":
                return self

            def update(self, imgs: torch.Tensor, real: bool) -> None:
                if real:
                    self.real_n += imgs.shape[0]
                else:
                    self.fake_n += imgs.shape[0]

            def compute(self) -> torch.Tensor:
                if self.real_n < 2 or self.fake_n < 2:
                    raise RuntimeError(
                        "More than one sample is required to compute FID"
                    )
                fid_compute_counts.append(self.fake_n)
                return torch.tensor(1.23)

        stubs["torchmetrics.image"] = _make_stub_module("torchmetrics.image")
        stubs["torchmetrics.image.fid"] = _make_stub_module(
            "torchmetrics.image.fid", {"FrechetInceptionDistance": _StrictFakeFID}
        )

        with (
            _scoped_image_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
            torch.random.fork_rng(devices=[]),
        ):
            torch.default_generator.manual_seed(107)
            el_mod = importlib.import_module("training.eval_loop")
            edm_mod = importlib.import_module("training.edm_time_discretization")
            disc_mod = importlib.import_module("models.discrete_unet")

            # 1. get_time_discretization rejects nfes < 2 or non-int.
            for bad_nfes in (-1, 0, 1, True):
                with self.subTest(bad_nfes=bad_nfes), self.assertRaises(ValueError):
                    edm_mod.get_time_discretization(bad_nfes)

            # 2. Discrete CFGScaledModel rejects cfg_scale != 0 with ValueError (even under -O)
            #    and masks MASK_TOKEN (256) to probability 0.
            _DiscBase: Any = disc_mod.DiscreteUNetModel

            class _FakeDiscreteModel(_DiscBase):
                def __init__(self) -> None:
                    nn.Module.__init__(self)
                    self.num_classes = None

                def forward(
                    self, x_t: torch.Tensor, t: torch.Tensor, extra: Any
                ) -> torch.Tensor:
                    logits = torch.zeros((*x_t.shape, 257), dtype=torch.float32)
                    logits[..., 256] = (
                        10.0  # Would dominate unless MASK_TOKEN is masked.
                    )
                    return logits

            disc_wrapped = el_mod.CFGScaledModel(_FakeDiscreteModel())
            x_disc = torch.full((2, 3, 4, 4), 256, dtype=torch.long)
            t_disc = torch.tensor([0.5, 0.5])
            lbl = torch.zeros(2, dtype=torch.long)
            with self.assertRaises(ValueError):
                disc_wrapped(x_disc, t_disc, cfg_scale=0.2, label=lbl)
            probs = disc_wrapped(x_disc, t_disc, cfg_scale=0.0, label=lbl)
            self.assertEqual(float(probs[..., 256].max().item()), 0.0)

            # 3. Unconditional continuous UNet skips redundant 2nd forward even with cfg_scale=0.2.
            call_count = 0

            class _CountingUncondModel(nn.Module):
                num_classes = None

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any
                ) -> torch.Tensor:
                    nonlocal call_count
                    call_count += 1
                    return torch.zeros_like(x)

            uncond_model = _CountingUncondModel()
            base_eval_args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=True,
                ode_method="midpoint",
                ode_options={"step_size": 0.01},  # missing "nfe"
                cfg_scale=0.2,
                compute_fid=False,
                save_fid_samples=False,
                output_dir="",
                test_run=False,
            )
            dl_1 = [(torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))]
            with self.assertRaises(ValueError):
                el_mod.eval_model(
                    uncond_model, dl_1, torch.device("cpu"), 0, 2, base_eval_args
                )

            # EDM schedule with BOTH nfe=5 and step_size=0.01 forces step_size=None (10 NFEs, not 198)
            # and unconditional model is called only once per ODE evaluation!
            call_count = 0
            base_eval_args.ode_options = {"nfe": 5, "step_size": 0.01}
            el_mod.eval_model(
                uncond_model, dl_1, torch.device("cpu"), 0, 2, base_eval_args
            )
            self.assertEqual(call_count, 10)

            # 4. --save_fid_samples without --compute_fid saves ALL fid_samples across batches.
            save_args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=False,
                ode_method="euler",
                ode_options={"step_size": 0.5},
                cfg_scale=0.0,
                compute_fid=False,
                save_fid_samples=True,
                output_dir=tmpdir,
                test_run=False,
            )
            dl_3x2 = [
                (torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))
                for _ in range(3)
            ]
            el_mod.eval_model(
                uncond_model, dl_3x2, torch.device("cpu"), 0, 6, save_args
            )
            saved_pngs = list((pathlib.Path(tmpdir) / "fid_samples").glob("*.png"))
            self.assertEqual(len(saved_pngs), 6)

            # 5. --compute_fid with batch_size=1 succeeds without step-0 covariance crash.
            fid_args = argparse.Namespace(**vars(save_args))
            fid_args.compute_fid = True
            fid_args.save_fid_samples = False
            dl_4x1 = [
                (torch.zeros(1, 3, 4, 4), torch.zeros(1, dtype=torch.long))
                for _ in range(4)
            ]
            fid_res = el_mod.eval_model(
                uncond_model, dl_4x1, torch.device("cpu"), 0, 4, fid_args
            )
            self.assertAlmostEqual(fid_res["fid"], 1.23, places=5)
            self.assertEqual(fid_compute_counts, [4])

    def test_distributed_slurm_localid_submitit_and_train_run_fixes(self) -> None:
        stubs = _make_optional_image_stubs()
        submitted_trainers: List[Any] = []

        class _FakeExecutor:
            def __init__(self, folder: str, **_kw: Any) -> None:
                self.folder = folder

            def update_parameters(self, **_kw: Any) -> None:
                pass

            def submit(self, trainer: Any) -> Any:
                submitted_trainers.append(trainer)
                return types.SimpleNamespace(job_id="42")

        stubs["submitit"] = _make_stub_module(
            "submitit",
            {
                "AutoExecutor": _FakeExecutor,
                "helpers": types.SimpleNamespace(DelayedSubmission=lambda t: t),
            },
        )
        stubs["submitit.helpers"] = _make_stub_module(
            "submitit.helpers", {"DelayedSubmission": lambda t: t}
        )

        with (
            _scoped_image_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            dm_mod = importlib.import_module("training.distributed_mode")
            sub_mod = importlib.import_module("submitit_train")
            train_mod = importlib.import_module("train")
            ema_mod = importlib.import_module("models.ema")

            # 1. SLURM_LOCALID takes precedence on multi-GPU hosts, bounds out-of-range
            #    values (e.g. --gpus-per-task=1), ignores non-ASCII digits, and uses 0 on CPU.
            for localid, cuda_avail, dev_count, expected_gpu in (
                ("0", True, 8, 0),
                ("3", True, 8, 3),
                ("1", True, 1, 0),  # --gpus-per-task=1 per-task GPU isolation
                ("\u00b2", True, 8, 4),  # non-ASCII digit falls back to rank % num_gpus
                ("2", False, 0, 0),  # CPU-only host
            ):
                slurm_args = argparse.Namespace(
                    device="cuda" if cuda_avail else "cpu",
                    world_size=1,
                    dist_url="env://",
                )
                with (
                    self.subTest(
                        localid=localid, cuda_avail=cuda_avail, dev_count=dev_count
                    ),
                    patch.dict(
                        os.environ,
                        {
                            "SLURM_PROCID": "4",
                            "SLURM_NTASKS": "8",
                            "SLURM_LOCALID": localid,
                            "SLURM_JOB_NAME": "train",
                        },
                        clear=False,
                    ),
                    patch.object(dm_mod.dist, "init_process_group"),
                    patch.object(dm_mod.dist, "barrier"),
                    patch.object(
                        dm_mod.torch.cuda, "is_available", return_value=cuda_avail
                    ),
                    patch.object(
                        dm_mod.torch.cuda, "device_count", return_value=dev_count
                    ),
                    patch.object(dm_mod.torch.cuda, "set_device"),
                ):
                    os.environ.pop("RANK", None)
                    os.environ.pop("WORLD_SIZE", None)
                    dm_mod.init_distributed_mode(slurm_args)
                self.assertEqual(slurm_args.gpu, expected_gpu)
                self.assertEqual(slurm_args.rank, 4)

            # 2. submitit_train resolves relative --shared_dir and preserves explicit --output_dir.
            rel_shared = pathlib.Path(tmpdir) / "rel_ckpt"
            rel_shared.mkdir()
            custom_out = str(pathlib.Path(tmpdir) / "my_custom_out")
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch.object(
                    sys,
                    "argv",
                    [
                        "submitit_train.py",
                        "--shared_dir",
                        "./rel_ckpt",
                        "--output_dir",
                        custom_out,
                    ],
                ):
                    sub_mod.main()
                self.assertEqual(len(submitted_trainers), 1)
                trainer = submitted_trainers[0]
                self.assertEqual(trainer.args.output_dir, custom_out)
                self.assertTrue(pathlib.Path(trainer.args.shared_dir).is_absolute())
                # Worker chdirs elsewhere; checkpoint() must still resolve shared_dir cleanly.
                os.chdir("/tmp")
                requeued = trainer.checkpoint()
                self.assertEqual(requeued.args.output_dir, custom_out)
            finally:
                os.chdir(old_cwd)

            # 3. train._run startup guards, trainable-only AdamW, eval_only args.json
            #    preservation, final-epoch save/eval, and drop_last=False eval loader.
            base_train_args = argparse.Namespace(
                dataset="cifar10",
                data_path=tmpdir,
                output_dir=tmpdir,
                device="cpu",
                seed=0,
                batch_size=4,
                num_workers=0,
                pin_mem=False,
                distributed=False,
                discrete_flow_matching=True,
                cfg_scale=0.2,
                use_ema=True,
                time_factor=1.0,
                lr=1e-3,
                optimizer_betas=[0.9, 0.95],
                decay_lr=False,
                epochs=3,
                start_epoch=0,
                accum_iter=1,
                fid_samples=5,
                eval_only=False,
                eval_frequency=2,
                test_run=False,
                resume="",
                compute_fid=False,
                save_fid_samples=False,
                class_drop_prob=0.0,
                skewed_timesteps=False,
                edm_schedule=False,
                ode_method="euler",
                ode_options={"step_size": 0.5},
                discrete_fm_steps=2,
                sym=0.0,
                sym_func=False,
                sampling_dtype="float32",
            )
            # Fail loud on discrete_flow_matching + cfg_scale != 0.0 and accum_iter < 1.
            with self.assertRaises(ValueError):
                train_mod._run(base_train_args)
            base_train_args.discrete_flow_matching = False
            base_train_args.accum_iter = 0
            with self.assertRaises(ValueError):
                train_mod._run(base_train_args)
            base_train_args.accum_iter = 1

            # Trainable-only AdamW when wrapped in EMA.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(109)
                ema_lin = ema_mod.EMA(nn.Linear(4, 2))
                opt_built, _ = train_mod._build_optimizer_and_scheduler(
                    ema_lin, base_train_args
                )
            opt_params = opt_built.param_groups[0]["params"]
            self.assertEqual(len(opt_params), 2)
            self.assertTrue(all(p.requires_grad for p in opt_params))

            # Full _run check: 5 samples with batch_size=4, epochs=3, eval_frequency=2
            # must save epochs 1 and 2 (final epoch not dropped) and pass drop_last=False
            # loader (seeing all 5 samples!) to eval_model.
            tiny_ds = [(torch.zeros(3, 4, 4), 0) for _ in range(5)]
            saved_epochs: List[int] = []
            eval_total_samples: List[int] = []

            def _fake_save(**kw: Any) -> None:
                saved_epochs.append(kw["epoch"])

            def _fake_eval(**kw: Any) -> Dict[str, float]:
                eval_total_samples.append(sum(b[0].shape[0] for b in kw["data_loader"]))
                return {"fid": 0.0}

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            import numpy as np

            np_state = np.random.get_state()
            try:
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(train_mod, "_build_dataset", return_value=tiny_ds),
                    patch.object(
                        train_mod,
                        "instantiate_model",
                        side_effect=lambda **_kw: ema_mod.EMA(nn.Linear(4, 2)),
                    ),
                    patch.object(train_mod, "load_model"),
                    patch.object(train_mod, "save_model", side_effect=_fake_save),
                    patch.object(
                        train_mod, "train_one_epoch", return_value={"loss": 0.1}
                    ),
                    patch.object(train_mod, "eval_model", side_effect=_fake_eval),
                ):
                    train_mod._run(base_train_args)
                self.assertEqual(saved_epochs, [1, 2])
                self.assertEqual(eval_total_samples, [5, 5])

                # --eval_only must NOT overwrite existing training args.json.
                args_json_path = pathlib.Path(tmpdir) / "args.json"
                args_json_path.write_text('{"sentinel": "keep_me"}', encoding="utf-8")
                base_train_args.eval_only = True
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(train_mod, "_build_dataset", return_value=tiny_ds),
                    patch.object(
                        train_mod,
                        "instantiate_model",
                        side_effect=lambda **_kw: ema_mod.EMA(nn.Linear(4, 2)),
                    ),
                    patch.object(train_mod, "load_model"),
                    patch.object(train_mod, "eval_model", side_effect=_fake_eval),
                ):
                    train_mod._run(base_train_args)
                self.assertEqual(
                    json.loads(args_json_path.read_text(encoding="utf-8")),
                    {"sentinel": "keep_me"},
                )
            finally:
                np.random.set_state(np_state)

    def test_load_model_checkpoint_notebook_valid_json_and_resolution_logic(
        self,
    ) -> None:
        nb_path = _REPO_ROOT / "examples" / "image" / "load_model_checkpoint.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [
            "".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"
        ]
        self.assertGreaterEqual(len(code_cells), 3)
        cell_load, cell_sample = code_cells[1], code_cells[2]
        self.assertIn("data_parts", cell_load)
        self.assertIn("sampling_dtype", cell_sample)
        self.assertIn("step_size = None", cell_sample)

        # Verify the notebook's resolution detection logic on tricky paths.
        def _detect_res(dataset: str, data_path: str) -> int:
            data_parts = [p.lower() for p in pathlib.Path(data_path).parts]
            if dataset == "imagenet" and any(
                p.endswith("_64") or p.endswith("64") and "32" not in p
                for p in data_parts[-2:]
            ):
                return 64
            return 32

        self.assertEqual(
            _detect_res("imagenet", "/home/user64/train_blurred_32/box/"), 32
        )
        self.assertEqual(
            _detect_res("imagenet", "/home/user/train_blurred_64/box/"), 64
        )
        self.assertEqual(_detect_res("cifar10", "/home/user64/cifar64/"), 32)


if __name__ == "__main__":
    unittest.main()
