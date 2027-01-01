# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import importlib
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

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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


class _TinyImgModel(nn.Module):
    num_classes = None

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, extra: Any = None
    ) -> torch.Tensor:
        return self.conv(x)


def _two_rank_eval_fid_worker(rank: int, world_size: int, tmpdir: str) -> None:
    """Two-rank CPU Gloo test crossing PRINT_FREQUENCY=50 with unequal quotas (2 vs 1)."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmpdir}/fid_gloo_store",
        rank=rank,
        world_size=world_size,
    )
    try:
        stubs = _make_optional_image_stubs()
        compute_calls: List[tuple] = []

        class _DistributedFakeFID:
            def __init__(self, normalize: bool = True) -> None:
                self.real_sum = 0.0
                self.real_n = 0
                self.fake_n = 0

            def to(self, *_a: Any, **_kw: Any) -> "_DistributedFakeFID":
                return self

            def update(self, imgs: torch.Tensor, real: bool) -> None:
                if real:
                    self.real_n += imgs.shape[0]
                    self.real_sum += float(imgs[:, 0, 0, 0].sum().item())
                else:
                    self.fake_n += imgs.shape[0]

            def compute(self) -> torch.Tensor:
                # Collective all_reduce simulates TorchMetrics distributed FID sync:
                # any rank mismatch in compute() calls will hang or mis-pair!
                stats = torch.tensor(
                    [float(self.real_n), float(self.fake_n), self.real_sum],
                    dtype=torch.float64,
                )
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                compute_calls.append(
                    (int(stats[0].item()), int(stats[1].item()), float(stats[2].item()))
                )
                if stats[0].item() < 2 or stats[1].item() < 2:
                    raise RuntimeError("More than one sample required")
                return stats[2] / stats[0]

        stubs["torchmetrics.image"] = _make_stub_module("torchmetrics.image")
        stubs["torchmetrics.image.fid"] = _make_stub_module(
            "torchmetrics.image.fid", {"FrechetInceptionDistance": _DistributedFakeFID}
        )

        with _scoped_image_modules(extra_stubs=stubs):
            el_mod = importlib.import_module("training.eval_loop")
            train_mod = importlib.import_module("train")

            # 105 unique images split across 2 ranks without padding (53 on rank 0, 52 on rank 1)
            # with batch_size=2 -> 27 & 26 batches; also test 52 batches per rank (104 images)
            # crossing PRINT_FREQUENCY=50 with fid_samples=3 (quotas: rank 0 -> 2, rank 1 -> 1)!
            n_total = 105
            all_ds: Any = [
                (torch.full((3, 4, 4), float(i)), i % 10) for i in range(n_total)
            ]
            local_indices = list(range(rank, n_total, world_size))
            local_ds: Any = torch.utils.data.Subset(all_ds, local_indices)
            local_dl = torch.utils.data.DataLoader(
                local_ds, batch_size=1, shuffle=False, drop_last=False
            )
            local_quota = train_mod._local_fid_sample_count(3, world_size)
            expected_quota = 2 if rank == 0 else 1
            if local_quota != expected_quota:
                raise AssertionError(
                    f"rank {rank} quota={local_quota} != {expected_quota}"
                )

            class _ZeroM(nn.Module):
                num_classes = None

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any = None
                ) -> torch.Tensor:
                    return torch.zeros_like(x)

            args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=False,
                ode_method="euler",
                ode_options={"step_size": 1.0},
                cfg_scale=0.0,
                compute_fid=True,
                save_fid_samples=False,
                output_dir="",
                test_run=False,
            )
            res = el_mod.eval_model(
                _ZeroM(), local_dl, torch.device("cpu"), 0, local_quota, args
            )
            # Must compute collectively exactly once (no mid-loop collective mismatch!),
            # seeing all 105 unique real images (sum 0..104 = 5460, mean = 52.0) and 3 synthetic!
            if len(compute_calls) != 1:
                raise AssertionError(
                    f"rank {rank} compute_calls={compute_calls}, expected 1 collective call"
                )
            tot_real, tot_fake, tot_sum = compute_calls[0]
            if tot_real != 105 or tot_fake != 3 or abs(tot_sum - 5460.0) > 1e-6:
                raise AssertionError(
                    f"rank {rank} global FID stats mismatch: {(tot_real, tot_fake, tot_sum)}"
                )
            if abs(res["fid"] - 52.0) > 1e-5:
                raise AssertionError(f"rank {rank} fid={res['fid']} != 52.0")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestImageModelsAndTrainingFixes(unittest.TestCase):
    def test_unet_gradient_checkpointing_non_reentrant_cpu(self) -> None:
        with _scoped_image_modules(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            unet_mod = importlib.import_module("models.unet")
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
            u_ckpt(
                torch.randn(2, 32, 8, 8), torch.tensor([0.2, 0.8])
            ).square().mean().backward()
            in_grads = [
                p.grad
                for n, p in u_ckpt.named_parameters()
                if n.startswith("input_blocks.1.0.")
            ]
            self.assertTrue(len(in_grads) > 0)
            self.assertTrue(all(g is not None for g in in_grads))

    def test_groupnorm32_half_and_bfloat16_cpu(self) -> None:
        with _scoped_image_modules(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(102)
            unet_mod = importlib.import_module("models.unet")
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

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_unet_checkpointing_and_groupnorm32_cuda(self) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with _scoped_image_modules(), torch.random.fork_rng(devices=cuda_devs):
            torch.default_generator.manual_seed(103)
            torch.cuda.manual_seed_all(103)
            unet_mod = importlib.import_module("models.unet")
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
                with self.subTest(cuda_dtype=str(dtype)):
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

    def test_fourier_features_and_discrete_unet_shapes_and_guards(self) -> None:
        with _scoped_image_modules(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(104)
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")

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
                    out_ff = u_ff(
                        torch.randn(2, in_ch, *spatial), torch.tensor([0.2, 0.8])
                    )
                    self.assertEqual(tuple(out_ff.shape), (2, in_ch, *spatial))

            # DiscreteUNetModel rejects with_fourier_features=True (input_projection=False).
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

            # DiscreteUNetModel raises ValueError (even under python -O) when channels not divisible.
            with self.assertRaises(ValueError):
                disc_mod.DiscreteUNetModel(
                    vocab_size=16,
                    in_channels=3,
                    model_channels=32,  # 32 % 3 != 0
                    out_channels=3,
                    num_res_blocks=1,
                    attention_resolutions=(),
                    channel_mult=(1,),
                )

            # DiscreteUNetModel supports out_channels != in_channels.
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
                torch.randint(0, 16, (2, 3, 8, 8)), torch.tensor([0.2, 0.8]), extra={}
            )
            self.assertEqual(tuple(du_out.shape), (2, 1, 8, 8, 16))

    def test_unet_and_ema_atomic_time_factor_preflight_and_backup_guard(self) -> None:
        with _scoped_image_modules(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(105)
            unet_mod = importlib.import_module("models.unet")
            ema_mod = importlib.import_module("models.ema")

            kw = {
                "in_channels": 3,
                "model_channels": 32,
                "out_channels": 3,
                "num_res_blocks": 1,
                "attention_resolutions": (),
                "channel_mult": (1,),
                "time_factor": 1000.0,
            }
            u_src = unet_mod.UNetModel(**kw)
            u_dst = unet_mod.UNetModel(**kw)
            ema_src = ema_mod.EMA(u_src)
            ema_src.update_ema()
            ema_dst = ema_mod.EMA(u_dst)
            with torch.no_grad():
                for p in u_src.parameters():
                    p.fill_(7.0)
                for p in u_dst.parameters():
                    p.fill_(2.0)

            # Snapshot ALL destination live weights BEFORE switching to eval(),
            # then verify EMA.backup() raises RuntimeError in eval mode (even under -O)
            # and ZERO weights mutate on every rejected _time_factor load.
            dst_param_snap = {
                k: v.detach().clone() for k, v in u_dst.named_parameters()
            }
            ema_dst.eval()
            with self.assertRaises(RuntimeError):
                ema_dst.backup()

            base_sd = ema_src.state_dict()
            tf_key = "model._time_factor"

            bad_cases: List[tuple] = [
                (
                    "mismatch_value",
                    {**base_sd, tf_key: torch.tensor(1.0, dtype=torch.float64)},
                    ValueError,
                    True,
                ),
                (
                    "bool_tensor",
                    {**base_sd, tf_key: torch.tensor(True)},
                    RuntimeError,
                    True,
                ),
                (
                    "multi_elem",
                    {**base_sd, tf_key: torch.tensor([1000.0, 1000.0])},
                    RuntimeError,
                    True,
                ),
                ("non_tensor", {**base_sd, tf_key: 1000.0}, RuntimeError, True),
                (
                    "meta_with_real",
                    {**base_sd, tf_key: torch.empty((), device="meta")},
                    RuntimeError,
                    True,
                ),
                (
                    "strict_missing_legacy",
                    {k: v for k, v in base_sd.items() if k != tf_key},
                    RuntimeError,
                    True,
                ),
            ]
            for label, bad_sd, exc_type, strict_flag in bad_cases:
                with (
                    self.subTest(bad_tf_case=label),
                    torch.inference_mode(),
                    self.assertRaises(exc_type),
                ):
                    ema_dst.load_state_dict(bad_sd, strict=strict_flag, assign=True)
                self.assertFalse(hasattr(ema_dst, "_pending_load_info"))
                self.assertEqual(int(ema_dst.num_updates.item()), 0)
                self.assertFalse(ema_dst.num_updates.is_inference())
                ema_dst.train()
                for pname, pval in u_dst.named_parameters():
                    self.assertTrue(
                        bool(torch.equal(pval, dst_param_snap[pname])),
                        f"{pname} mutated on rejected {label} load",
                    )
                ema_dst.eval()

            # Parent nn.Sequential wrapping EMA also rejects cleanly with zero leak/mutation.
            parent_seq = nn.Sequential(ema_dst)
            bad_parent_sd = {
                f"0.{k}": (torch.tensor(True) if k == tf_key else v.clone())
                for k, v in base_sd.items()
            }
            with self.assertRaises(RuntimeError):
                parent_seq.load_state_dict(bad_parent_sd, assign=True)
            self.assertFalse(hasattr(ema_dst, "_pending_load_info"))
            self.assertEqual(int(ema_dst.num_updates.item()), 0)

            # Strict unexpected key error on EMA preserves consistent checkpoint state (no half rollback).
            ema_dst.train()
            unexp_sd = {**base_sd, "unexpected.key": torch.zeros(1)}
            with self.assertRaises(RuntimeError):
                ema_dst.load_state_dict(unexp_sd, strict=True)
            self.assertEqual(int(ema_dst.num_updates.item()), 1)

            # Direct bare UNetModel strict missing legacy _time_factor ALSO fails atomically!
            u_bare_dst = unet_mod.UNetModel(**kw)
            with torch.no_grad():
                for p in u_bare_dst.parameters():
                    p.fill_(3.0)
            bare_snap = {
                k: v.detach().clone() for k, v in u_bare_dst.named_parameters()
            }
            bare_legacy_sd = {
                k: v for k, v in u_src.state_dict().items() if k != "_time_factor"
            }
            with self.assertRaises(RuntimeError):
                u_bare_dst.load_state_dict(bare_legacy_sd, strict=True)
            for pname, pval in u_bare_dst.named_parameters():
                self.assertTrue(bool(torch.equal(pval, bare_snap[pname])))

            # Legacy parameter-only strict=False load still succeeds cleanly.
            legacy_sd = {k: v for k, v in base_sd.items() if k != tf_key}
            ema_dst.load_state_dict(legacy_sd, strict=False)

    def test_train_loop_accum_validation_exact_tail_rescale_and_skip_checks(
        self,
    ) -> None:
        stubs = _make_optional_image_stubs()
        with (
            _scoped_image_modules(extra_stubs=stubs),
            torch.random.fork_rng(devices=[]),
        ):
            torch.default_generator.manual_seed(106)
            gs_mod = importlib.import_module("training.grad_scaler")
            tl_mod = importlib.import_module("training.train_loop")
            ema_mod = importlib.import_module("models.ema")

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
                (
                    torch.full((2, 3, 4, 4), 0.25 * (i + 1)),
                    torch.zeros(2, dtype=torch.long),
                )
                for i in range(3)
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

            # Exact mathematical oracle for tail rescale (3 batches with accum_iter=4 must equal
            # accum_iter=3 mean gradient, NOT 3/4 of it as grad_scale_factor=1.0 would give!).
            def _run_with_acc(acc: int, loader: Any) -> torch.Tensor:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(202)
                    em = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                    op = torch.optim.SGD(em.parameters(), lr=0.1)
                    sc = torch.optim.lr_scheduler.StepLR(op, step_size=1, gamma=0.5)
                    a = argparse.Namespace(**{**vars(base_args), "accum_iter": acc})
                    tl_mod.train_one_epoch(
                        em, loader, op, sc, torch.device("cpu"), 0, scaler, a
                    )
                    self.assertEqual(int(em.num_updates.item()), 1)
                    self.assertAlmostEqual(op.param_groups[0]["lr"], 0.05, places=8)
                    return em.model.conv.weight.detach().clone()

            w_exact_mean = _run_with_acc(3, batches)
            w_tail_sized = _run_with_acc(4, batches)
            w_tail_gen = _run_with_acc(4, (b for b in batches))
            torch.testing.assert_close(w_tail_sized, w_exact_mean, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(w_tail_gen, w_exact_mean, rtol=1e-6, atol=1e-6)

            # Underestimated __len__ loader (len=3 yielding 4 batches) matches materialized list.
            class _UnderestimatedLenLoader:
                def __init__(self, items: List[Any], reported_len: int) -> None:
                    self._items = items
                    self._reported_len = reported_len

                def __len__(self) -> int:
                    return self._reported_len

                def __iter__(self) -> Iterator[Any]:
                    return iter(self._items)

            four_batches = batches + [
                (torch.full((1, 3, 4, 4), 0.5), torch.zeros(1, dtype=torch.long))
            ]
            for acc_val in (3, 4):
                with self.subTest(underestimated_accum=acc_val):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(301)
                        em_ref = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                        op_ref = torch.optim.SGD(em_ref.parameters(), lr=0.1)
                        sc_ref = torch.optim.lr_scheduler.StepLR(
                            op_ref, step_size=1, gamma=0.5
                        )
                        a = argparse.Namespace(
                            **{**vars(base_args), "accum_iter": acc_val}
                        )
                        tl_mod.train_one_epoch(
                            em_ref,
                            four_batches,
                            op_ref,
                            sc_ref,
                            torch.device("cpu"),
                            0,
                            scaler,
                            a,
                        )
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(301)
                        em_est = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                        op_est = torch.optim.SGD(em_est.parameters(), lr=0.1)
                        sc_est = torch.optim.lr_scheduler.StepLR(
                            op_est, step_size=1, gamma=0.5
                        )
                        tl_mod.train_one_epoch(
                            em_est,
                            _UnderestimatedLenLoader(four_batches, reported_len=3),
                            op_est,
                            sc_est,
                            torch.device("cpu"),
                            0,
                            scaler,
                            a,
                        )
                    self.assertEqual(
                        int(em_est.num_updates.item()), int(em_ref.num_updates.item())
                    )
                    self.assertTrue(
                        all(bool(torch.isfinite(p).all()) for p in em_est.parameters())
                    )
                    torch.testing.assert_close(
                        em_est.model.conv.weight,
                        em_ref.model.conv.weight,
                        rtol=1e-6,
                        atol=1e-6,
                    )

            # Skipped AMP step on BOTH full window (accum=1) and trailing window (3 < accum=4)
            # must NOT advance EMA or lr_schedule.
            class _SkippedScaler:
                def __init__(self) -> None:
                    self.last_step_skipped = False

                def __call__(
                    self,
                    loss: torch.Tensor,
                    *_a: Any,
                    update_grad: bool = True,
                    **_kw: Any,
                ) -> None:
                    loss.backward()
                    self.last_step_skipped = update_grad

                def finalize_step(self, *_a: Any, **_kw: Any) -> None:
                    self.last_step_skipped = True

            for acc_skip, batch_slice in ((1, batches[:1]), (4, batches)):
                with self.subTest(skip_accum=acc_skip):
                    ema_skip = ema_mod.EMA(_TinyImgModel(), decay=0.9)
                    opt_skip = torch.optim.SGD(ema_skip.parameters(), lr=0.1)
                    sched_skip = torch.optim.lr_scheduler.StepLR(
                        opt_skip, step_size=1, gamma=0.5
                    )
                    a = argparse.Namespace(
                        **{**vars(base_args), "accum_iter": acc_skip}
                    )
                    tl_mod.train_one_epoch(
                        ema_skip,
                        batch_slice,
                        opt_skip,
                        sched_skip,
                        torch.device("cpu"),
                        0,
                        _SkippedScaler(),
                        a,
                    )
                    self.assertEqual(int(ema_skip.num_updates.item()), 0)
                    self.assertEqual(opt_skip.param_groups[0]["lr"], 0.1)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_grad_scaler_cuda_inf_skip_fused_and_unfused(self) -> None:
        stubs = _make_optional_image_stubs()
        cuda_devs = list(range(torch.cuda.device_count()))
        with (
            _scoped_image_modules(extra_stubs=stubs),
            torch.random.fork_rng(devices=cuda_devs),
        ):
            torch.default_generator.manual_seed(108)
            torch.cuda.manual_seed_all(108)
            gs_mod = importlib.import_module("training.grad_scaler")
            tl_mod = importlib.import_module("training.train_loop")
            ema_mod = importlib.import_module("models.ema")
            batches = [(torch.rand(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))]
            args = argparse.Namespace(
                accum_iter=1,
                discrete_flow_matching=False,
                class_drop_prob=0.0,
                skewed_timesteps=False,
                test_run=False,
            )
            for fused in (False, True):
                with self.subTest(fused=fused):
                    ema_cu = ema_mod.EMA(_TinyImgModel(), decay=0.9).cuda()
                    opt_cu = torch.optim.AdamW(ema_cu.parameters(), lr=0.1, fused=fused)
                    sched_cu = torch.optim.lr_scheduler.StepLR(
                        opt_cu, step_size=1, gamma=0.5
                    )
                    scaler_cu = gs_mod.NativeScalerWithGradNormCount(
                        device="cuda", enabled=True
                    )
                    h = ema_cu.model.conv.weight.register_hook(
                        lambda g: torch.full_like(g, float("inf"))
                    )
                    try:
                        tl_mod.train_one_epoch(
                            ema_cu,
                            batches,
                            opt_cu,
                            sched_cu,
                            torch.device("cuda:0"),
                            0,
                            scaler_cu,
                            args,
                        )
                    finally:
                        h.remove()
                    self.assertTrue(scaler_cu.last_step_skipped)
                    self.assertEqual(int(ema_cu.num_updates.item()), 0)
                    self.assertEqual(opt_cu.param_groups[0]["lr"], 0.1)

    def test_eval_loop_edm_validation_uncond_cfg_save_fid_and_overflow_samples(
        self,
    ) -> None:
        stubs = _make_optional_image_stubs()
        fid_compute_counts: List[tuple] = []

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
                    raise RuntimeError("More than one sample required")
                fid_compute_counts.append((self.real_n, self.fake_n))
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
            torch.default_generator.manual_seed(110)
            el_mod = importlib.import_module("training.eval_loop")
            edm_mod = importlib.import_module("training.edm_time_discretization")
            disc_mod = importlib.import_module("models.discrete_unet")

            # 1. get_time_discretization accepts integral float 4.0 and rejects 4.5/1/0/True.
            self.assertEqual(edm_mod.get_time_discretization(4.0).shape, (5,))
            for bad_nfes in (-1, 0, 1, 4.5, True, float("nan")):
                with self.subTest(bad_nfes=bad_nfes), self.assertRaises(ValueError):
                    edm_mod.get_time_discretization(bad_nfes)

            # 2. Discrete CFGScaledModel rejects cfg_scale != 0.0 (even under -O)
            #    and discrete_fm_steps <= 0 raises ValueError.
            _DiscBase: Any = disc_mod.DiscreteUNetModel

            class _FakeDiscrete(_DiscBase):
                def __init__(self) -> None:
                    nn.Module.__init__(self)
                    self.num_classes = None

                def forward(
                    self, x_t: torch.Tensor, t: torch.Tensor, extra: Any
                ) -> torch.Tensor:
                    return torch.zeros((*x_t.shape, 257), dtype=torch.float32)

            disc_wrapped = el_mod.CFGScaledModel(_FakeDiscrete())
            with self.assertRaises(ValueError):
                disc_wrapped(
                    torch.zeros((2, 3, 4, 4), dtype=torch.long),
                    torch.tensor([0.5, 0.5]),
                    cfg_scale=0.2,
                    label=torch.zeros(2, dtype=torch.long),
                )
            bad_disc_args = argparse.Namespace(
                discrete_flow_matching=True,
                discrete_fm_steps=0,
                sym_func=False,
                sym=0.0,
                sampling_dtype="float32",
                cfg_scale=0.0,
                compute_fid=False,
                save_fid_samples=False,
                output_dir="",
                test_run=False,
            )
            dl_1 = [(torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))]
            with self.assertRaises(ValueError):
                el_mod.eval_model(
                    _FakeDiscrete(), dl_1, torch.device("cpu"), 0, 2, bad_disc_args
                )

            # 3. EDM validation rejects missing nfe AND rejects step_size together with edm_schedule;
            #    valid {"nfe": 5.0} runs 10 NFEs on unconditional model (single forward per step!).
            call_count = 0

            class _CountingUncond(nn.Module):
                num_classes = None

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any
                ) -> torch.Tensor:
                    nonlocal call_count
                    call_count += 1
                    return torch.zeros_like(x)

            uncond = _CountingUncond()
            edm_args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=True,
                ode_method="midpoint",
                ode_options={"step_size": 0.01},
                cfg_scale=0.2,
                compute_fid=False,
                save_fid_samples=False,
                output_dir="",
                test_run=False,
            )
            with self.assertRaises(ValueError):
                el_mod.eval_model(uncond, dl_1, torch.device("cpu"), 0, 2, edm_args)
            edm_args.ode_options = {"nfe": 5, "step_size": 0.01}
            with self.assertRaises(ValueError):
                el_mod.eval_model(uncond, dl_1, torch.device("cpu"), 0, 2, edm_args)

            call_count = 0
            edm_args.ode_options = {"nfe": 5.0}
            el_mod.eval_model(uncond, dl_1, torch.device("cpu"), 0, 2, edm_args)
            self.assertEqual(call_count, 10)

            # 4. --save_fid_samples without --compute_fid saves ALL 6 PNGs (not just 2),
            #    and fid_samples > len(data_loader) continues generating until target reached!
            save_args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=False,
                ode_method="euler",
                ode_options={"step_size": 1.0},
                cfg_scale=0.0,
                compute_fid=False,
                save_fid_samples=True,
                output_dir=tmpdir,
                test_run=False,
            )
            dl_2x2 = [
                (torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))
                for _ in range(2)
            ]
            el_mod.eval_model(uncond, dl_2x2, torch.device("cpu"), 0, 6, save_args)
            self.assertEqual(
                len(list((pathlib.Path(tmpdir) / "fid_samples").glob("*.png"))), 6
            )

            # 4b. Overflow after a size-1 tail batch re-iterates data_loader with full
            #     batch sizes and full label diversity (not stuck repeating tail label 999).
            overflow_batches: List[int] = []
            overflow_labels: List[int] = []

            def _spy_sample(
                solver: Any, sample_shape: Any, labels: Any, device: Any, args: Any
            ) -> torch.Tensor:
                overflow_batches.append(sample_shape[0])
                overflow_labels.extend(labels.tolist())
                return torch.zeros(sample_shape, device=device)

            dl_tail1 = [
                (torch.zeros(4, 3, 4, 4), torch.tensor([0, 1, 2, 3])),
                (torch.zeros(1, 3, 4, 4), torch.tensor([999])),
            ]
            ov_args = argparse.Namespace(**vars(save_args))
            with (
                patch.object(el_mod, "_sample_batch", side_effect=_spy_sample),
                patch.object(el_mod, "_save_fid_images"),
            ):
                el_mod.eval_model(uncond, dl_tail1, torch.device("cpu"), 0, 12, ov_args)
            self.assertEqual(overflow_batches, [4, 1, 4, 1, 2])
            self.assertEqual(overflow_labels, [0, 1, 2, 3, 999, 0, 1, 2, 3, 999, 0, 1])

            # 5. --compute_fid with batch_size=1 (4 batches) computes FID cleanly without step-0 crash;
            #    unsized single-pass iter(list) with compute_fid=True also reaches fallback (4 real, 6 fake);
            #    global count < 2 raises ValueError loudly.
            fid_args = argparse.Namespace(**vars(save_args))
            fid_args.compute_fid = True
            fid_args.save_fid_samples = False
            dl_4x1 = [
                (torch.zeros(1, 3, 4, 4), torch.zeros(1, dtype=torch.long))
                for _ in range(4)
            ]
            fid_res = el_mod.eval_model(
                uncond, dl_4x1, torch.device("cpu"), 0, 4, fid_args
            )
            self.assertAlmostEqual(fid_res["fid"], 1.23, places=5)
            self.assertEqual(fid_compute_counts, [(4, 4)])

            fid_compute_counts.clear()
            for label_dl, loader_obj in (
                ("sized_list", dl_2x2),
                ("single_pass_iter", iter(dl_2x2)),
            ):
                with self.subTest(fid_overflow_loader=label_dl):
                    fid_res_ov = el_mod.eval_model(
                        uncond, loader_obj, torch.device("cpu"), 0, 6, fid_args
                    )
                    self.assertAlmostEqual(fid_res_ov["fid"], 1.23, places=5)
            self.assertEqual(fid_compute_counts, [(4, 6), (4, 6)])

            with self.assertRaises(ValueError):
                el_mod.eval_model(
                    uncond, dl_4x1[:1], torch.device("cpu"), 0, 1, fid_args
                )

    def test_two_rank_gloo_eval_fid_collective_safety_and_unpadded_real_counts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(
                _two_rank_eval_fid_worker,
                args=(2, tmpdir),
                nprocs=2,
                join=True,
            )

    def test_distributed_slurm_localid_and_local_rank_non_ascii(self) -> None:
        with _scoped_image_modules():
            dm_mod = importlib.import_module("training.distributed_mode")

            for localid, cuda_avail, dev_count, expected_gpu in (
                ("0", True, 8, 0),
                ("3", True, 8, 3),
                ("1", True, 1, 0),
                ("\u00b2", True, 8, 4),
                ("2", False, 0, 0),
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

            # Non-ASCII LOCAL_RANK on caller-initialized PG falls back to current_device() without crashing.
            caller_args = argparse.Namespace(
                device="cuda", world_size=1, dist_url="env://"
            )
            with (
                patch.object(
                    dm_mod, "is_dist_avail_and_initialized", return_value=True
                ),
                patch.object(dm_mod.dist, "get_rank", return_value=0),
                patch.object(dm_mod.dist, "get_world_size", return_value=1),
                patch.object(dm_mod.torch.cuda, "is_available", return_value=True),
                patch.object(dm_mod.torch.cuda, "device_count", return_value=2),
                patch.object(dm_mod.torch.cuda, "current_device", return_value=1),
                patch.object(dm_mod.torch.cuda, "set_device"),
                patch.dict(os.environ, {"LOCAL_RANK": "\u00b2"}, clear=False),
            ):
                dm_mod.init_distributed_mode(caller_args)
            self.assertEqual(caller_args.gpu, 1)

    def test_submitit_relative_shared_dir_and_explicit_output_dir(self) -> None:
        stubs = _make_optional_image_stubs()
        submitted: List[Any] = []

        class _FakeExecutor:
            def __init__(self, folder: str, **_kw: Any) -> None:
                self.folder = folder

            def update_parameters(self, **_kw: Any) -> None:
                pass

            def submit(self, trainer: Any) -> Any:
                submitted.append(trainer)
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
            sub_mod = importlib.import_module("submitit_train")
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
                trainer = submitted[0]
                self.assertEqual(trainer.args.output_dir, custom_out)
                self.assertTrue(pathlib.Path(trainer.args.shared_dir).is_absolute())
                os.chdir("/tmp")
                requeued = trainer.checkpoint()
                self.assertEqual(requeued.args.output_dir, custom_out)
            finally:
                os.chdir(old_cwd)

    def test_train_run_startup_guards_ema_legacy_resume_final_epoch_and_eval_args(
        self,
    ) -> None:
        stubs = _make_optional_image_stubs()
        with (
            _scoped_image_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
        ):
            train_mod = importlib.import_module("train")
            ls_mod = importlib.import_module("training.load_and_save")
            ema_mod = importlib.import_module("models.ema")

            tiny_ds = [(torch.full((3, 4, 4), float(i)), i % 2) for i in range(5)]

            def _make_args(**over: Any) -> argparse.Namespace:
                d = {
                    "dataset": "cifar10",
                    "data_path": tmpdir,
                    "output_dir": tmpdir,
                    "device": "cpu",
                    "seed": 0,
                    "batch_size": 4,
                    "num_workers": 0,
                    "pin_mem": False,
                    "distributed": False,
                    "discrete_flow_matching": False,
                    "cfg_scale": 0.2,
                    "use_ema": True,
                    "time_factor": 1.0,
                    "lr": 1e-3,
                    "optimizer_betas": [0.9, 0.95],
                    "decay_lr": False,
                    "epochs": 3,
                    "start_epoch": 0,
                    "accum_iter": 1,
                    "fid_samples": 5,
                    "eval_only": False,
                    "eval_frequency": 2,
                    "test_run": False,
                    "resume": "",
                    "compute_fid": False,
                    "save_fid_samples": False,
                    "class_drop_prob": 0.0,
                    "skewed_timesteps": False,
                    "edm_schedule": False,
                    "ode_method": "euler",
                    "ode_options": {"step_size": 0.5},
                    "discrete_fm_steps": 2,
                    "sym": 0.0,
                    "sym_func": False,
                    "sampling_dtype": "float32",
                }
                d.update(over)
                return argparse.Namespace(**d)

            # 1. Startup guards fail loud BEFORE _build_dataset is called!
            with patch.object(
                train_mod,
                "_build_dataset",
                side_effect=AssertionError("_build_dataset should not be called"),
            ):
                for bad_kw in (
                    {"discrete_flow_matching": True, "cfg_scale": 0.2},
                    {
                        "discrete_flow_matching": True,
                        "cfg_scale": 0.0,
                        "discrete_fm_steps": 0,
                    },
                    {"edm_schedule": True, "ode_options": {"step_size": 0.01}},
                    {
                        "edm_schedule": True,
                        "ode_options": {"nfe": 5, "step_size": 0.01},
                    },
                    {"accum_iter": 0},
                ):
                    with (
                        self.subTest(bad_startup=bad_kw),
                        self.assertRaises(ValueError),
                    ):
                        train_mod._run(_make_args(**bad_kw))

            # 2. Legacy --use_ema checkpoint saved with main's AdamW(model.parameters())
            #    (all live + frozen shadow params, built independently of the function under test!)
            #    resumes cleanly into _build_optimizer_and_scheduler and steps identically.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(111)
                ema_old = ema_mod.EMA(_TinyImgModel())
                opt_old = torch.optim.AdamW(
                    ema_old.parameters(), lr=1e-3, betas=(0.9, 0.95)
                )
                sched_old = torch.optim.lr_scheduler.ConstantLR(
                    opt_old, factor=1.0, total_iters=1
                )
                # Simulate 1 training step on main-format checkpoint.
                ema_old(
                    torch.ones(2, 3, 4, 4), torch.zeros(2)
                ).square().mean().backward()
                opt_old.step()
                ema_old.update_ema()
                ckpt_path = pathlib.Path(tmpdir) / "legacy_ema.pth"
                torch.save(
                    {
                        "model": ema_old.state_dict(),
                        "optimizer": opt_old.state_dict(),
                        "lr_schedule": sched_old.state_dict(),
                        "epoch": 3,
                        "args": vars(_make_args()),
                    },
                    ckpt_path,
                )
                ema_new = ema_mod.EMA(_TinyImgModel())
                opt_new, sched_new = train_mod._build_optimizer_and_scheduler(
                    ema_new, _make_args()
                )
                resume_args = _make_args(resume=str(ckpt_path), start_epoch=0)
                ls_mod.load_model(
                    resume_args, ema_new, optimizer=opt_new, lr_schedule=sched_new
                )
                self.assertEqual(resume_args.start_epoch, 4)
                opt_new.zero_grad()
                ema_new(
                    torch.ones(2, 3, 4, 4), torch.zeros(2)
                ).square().mean().backward()
                opt_new.step()
                ema_new.update_ema()
                self.assertEqual(int(ema_new.num_updates.item()), 2)

            # 3. _local_fid_sample_count distributes remainder 1 per rank ([3, 3, 2] for 8 across 3).
            quotas = []
            for r in range(3):
                with patch.object(
                    train_mod.distributed_mode, "get_rank", return_value=r
                ):
                    quotas.append(train_mod._local_fid_sample_count(8, 3))
            self.assertEqual(quotas, [3, 3, 2])

            # 4. Final epoch saved/evaluated, drop_last=False eval loader sees all 5 unique items,
            #    and --eval_only preserves existing args.json.
            saved_epochs: List[int] = []
            eval_unique_ids: List[List[int]] = []

            def _fake_save(**kw: Any) -> None:
                saved_epochs.append(kw["epoch"])

            def _fake_eval(**kw: Any) -> Dict[str, float]:
                ids: List[int] = []
                for b_imgs, _ in kw["data_loader"]:
                    ids.extend(int(v) for v in b_imgs[:, 0, 0, 0].tolist())
                eval_unique_ids.append(ids)
                return {"fid": 0.0}

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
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
                    patch.object(train_mod, "load_model", return_value=None),
                    patch.object(train_mod, "save_model", side_effect=_fake_save),
                    patch.object(
                        train_mod, "train_one_epoch", return_value={"loss": 0.1}
                    ),
                    patch.object(train_mod, "eval_model", side_effect=_fake_eval),
                ):
                    train_mod._run(_make_args())
                self.assertEqual(saved_epochs, [1, 2])
                self.assertEqual(
                    [sorted(ids) for ids in eval_unique_ids],
                    [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]],
                )

                # Class-sorted dataset (like ImageFolder with 10 classes x 10 images):
                # deterministic permutation ensures early eval batches cover many classes.
                sorted_ds = [
                    (torch.zeros(3, 4, 4), cls_id)
                    for cls_id in range(10)
                    for _ in range(10)
                ]
                seen_first_20_classes: List[int] = []
                seen_eval_epochs: List[int] = []

                def _capture_first_20(**kw: Any) -> Dict[str, float]:
                    seen_eval_epochs.append(kw["epoch"])
                    for _, lbls in kw["data_loader"]:
                        seen_first_20_classes.extend(lbls.tolist())
                        if len(seen_first_20_classes) >= 20:
                            break
                    return {}

                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(train_mod, "_build_dataset", return_value=sorted_ds),
                    patch.object(
                        train_mod,
                        "instantiate_model",
                        side_effect=lambda **_kw: ema_mod.EMA(nn.Linear(4, 2)),
                    ),
                    patch.object(train_mod, "load_model", return_value=5),
                    patch.object(
                        train_mod, "eval_model", side_effect=_capture_first_20
                    ),
                ):
                    train_mod._run(
                        _make_args(eval_only=True, batch_size=4, fid_samples=20)
                    )
                self.assertGreaterEqual(len(set(seen_first_20_classes[:20])), 5)
                # Eval-only runs report the evaluated checkpoint's epoch, not start_epoch.
                self.assertEqual(seen_eval_epochs, [5])

                # Real (unmocked) load_model + _run(eval_only=True): evaluating two
                # checkpoints into the same output_dir logs their distinct checkpoint
                # epochs (2 and 5) and passes distinct snapshot epochs instead of 0;
                # invalid/missing checkpoint epochs fall back to args.start_epoch.
                eval_out = pathlib.Path(tmpdir) / "eval_epochs_real"
                eval_out.mkdir(parents=True, exist_ok=True)
                with torch.random.fork_rng(devices=cuda_devs):
                    ref_model = ema_mod.EMA(nn.Linear(4, 2))
                    ckpt_2 = eval_out / "ckpt_2.pth"
                    ckpt_5 = eval_out / "ckpt_5.pth"
                    ckpt_bad = eval_out / "ckpt_bad.pth"
                    torch.save({"model": ref_model.state_dict(), "epoch": 2}, ckpt_2)
                    torch.save({"model": ref_model.state_dict(), "epoch": 5}, ckpt_5)
                    torch.save(
                        {"model": ref_model.state_dict(), "epoch": True}, ckpt_bad
                    )
                    ls_mod = importlib.import_module("training.load_and_save")
                    self.assertIsNone(
                        ls_mod.load_model(
                            _make_args(eval_only=True, resume=""),
                            ema_mod.EMA(nn.Linear(4, 2)),
                        )
                    )
                    self.assertEqual(
                        ls_mod.load_model(
                            _make_args(eval_only=True, resume=str(ckpt_2)),
                            ema_mod.EMA(nn.Linear(4, 2)),
                        ),
                        2,
                    )
                    self.assertIsNone(
                        ls_mod.load_model(
                            _make_args(eval_only=True, resume=str(ckpt_bad)),
                            ema_mod.EMA(nn.Linear(4, 2)),
                        )
                    )
                real_eval_epochs: List[int] = []

                def _record_real_eval(**kw: Any) -> Dict[str, float]:
                    real_eval_epochs.append(kw["epoch"])
                    return {"fid": 1.0}

                for ckpt_p, st_ep in ((ckpt_2, 0), (ckpt_5, 0), (ckpt_bad, 7)):
                    with (
                        torch.random.fork_rng(devices=cuda_devs),
                        patch.object(train_mod, "_build_dataset", return_value=tiny_ds),
                        patch.object(
                            train_mod,
                            "instantiate_model",
                            side_effect=lambda **_kw: ema_mod.EMA(nn.Linear(4, 2)),
                        ),
                        patch.object(
                            train_mod, "eval_model", side_effect=_record_real_eval
                        ),
                    ):
                        train_mod._run(
                            _make_args(
                                output_dir=str(eval_out),
                                eval_only=True,
                                resume=str(ckpt_p),
                                start_epoch=st_ep,
                            )
                        )
                self.assertEqual(real_eval_epochs, [2, 5, 7])
                log_rows = [
                    json.loads(line)
                    for line in (eval_out / "log.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
                self.assertEqual([r["epoch"] for r in log_rows], [2, 5, 7])

                args_json_path = pathlib.Path(tmpdir) / "args.json"
                args_json_path.write_text('{"sentinel": "keep_me"}', encoding="utf-8")
                logged_messages: List[str] = []
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(train_mod, "_build_dataset", return_value=tiny_ds),
                    patch.object(
                        train_mod,
                        "instantiate_model",
                        side_effect=lambda **_kw: ema_mod.EMA(nn.Linear(4, 2)),
                    ),
                    patch.object(train_mod, "load_model", return_value=None),
                    patch.object(train_mod, "eval_model", side_effect=_fake_eval),
                    patch.object(
                        train_mod,
                        "_serialized_args",
                        side_effect=lambda a: {
                            **vars(a),
                            "resume": "<redacted-url>",
                        },
                    ),
                    patch.object(
                        train_mod.logger,
                        "info",
                        side_effect=lambda fmt, *a: logged_messages.append(
                            fmt % a if a else fmt
                        ),
                    ),
                ):
                    train_mod._run(
                        _make_args(
                            eval_only=True,
                            resume="https://host/ckpt.pth?X-Amz-Signature=SECRET",
                        )
                    )
                self.assertTrue(any("<redacted-url>" in m for m in logged_messages))
                self.assertFalse(any("SECRET" in m for m in logged_messages))
                self.assertEqual(
                    json.loads(args_json_path.read_text(encoding="utf-8")),
                    {"sentinel": "keep_me"},
                )
            finally:
                np.random.set_state(np_state)

    def test_load_model_checkpoint_notebook_executes_real_cells(self) -> None:
        nb_path = _REPO_ROOT / "examples" / "image" / "load_model_checkpoint.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [
            "".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"
        ]
        self.assertGreaterEqual(len(code_cells), 3)
        cell_imports, cell_load, cell_sample = (
            code_cells[0],
            code_cells[1],
            code_cells[2],
        )

        stubs = _make_optional_image_stubs()
        mpl_mod = _make_stub_module("matplotlib")
        mpl_plt = _make_stub_module("matplotlib.pyplot")
        mpl_mod.pyplot = mpl_plt  # type: ignore[attr-defined]
        stubs["matplotlib"] = mpl_mod
        stubs["matplotlib.pyplot"] = mpl_plt

        with (
            _scoped_image_modules(extra_stubs=stubs),
            tempfile.TemporaryDirectory() as tmpdir,
            torch.random.fork_rng(devices=[]),
        ):
            torch.default_generator.manual_seed(115)
            mc_mod = importlib.import_module("models.model_configs")
            unet_mod = importlib.import_module("models.unet")
            disc_mod = importlib.import_module("models.discrete_unet")

            # Use small real UNetModel & DiscreteUNetModel so notebook cells execute fast on CPU!
            tiny_cont = unet_mod.UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                num_classes=1000,
            )
            tiny_disc = disc_mod.DiscreteUNetModel(
                vocab_size=257,
                in_channels=3,
                model_channels=96,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
            )

            # Case 1: ImageNet-32 under a parent folder containing "64" + EDM schedule:
            #         must choose sample_resolution=32, modulo labels % 1000 (tested with batch_size=1005),
            #         reject invalid EDM options (step_size with edm_schedule), and run cleanly!
            ckpt1 = pathlib.Path(tmpdir) / "ckpt1.pth"
            torch.save({"model": tiny_cont.state_dict()}, ckpt1)
            base_in32_args: Dict[str, Any] = {
                "dataset": "imagenet",
                "discrete_flow_matching": False,
                "use_ema": False,
                "time_factor": 1.0,
                "data_path": "/home/user64/train_blurred_32/box/",
                "batch_size": 2,
                "edm_schedule": True,
                "ode_method": "midpoint",
                "ode_options": {"nfe": 3},
                "cfg_scale": 0.0,
            }
            (pathlib.Path(tmpdir) / "args.json").write_text(
                json.dumps(base_in32_args), encoding="utf-8"
            )
            ns1: Dict[str, Any] = {}
            with (
                patch.object(mc_mod, "instantiate_model", return_value=tiny_cont),
                patch.object(torch.cuda, "is_available", return_value=False),
            ):
                exec(compile(cell_imports, "<nb-imports>", "exec"), ns1)
                exec(
                    compile(
                        cell_load.replace(
                            'Path("/path/to/checkpoint.pth")', f"Path({str(ckpt1)!r})"
                        ),
                        "<nb-load>",
                        "exec",
                    ),
                    ns1,
                )
                self.assertEqual(ns1["sample_resolution"], 32)
                exec(compile(cell_sample, "<nb-sample>", "exec"), ns1)
            self.assertEqual(tuple(ns1["synthetic_samples"].shape), (2, 3, 32, 32))

            # Verify labels % 1000 for batch_size=1005 and validate_edm_options rejects step_size!
            captured_in_labels: List[torch.Tensor] = []

            def _spy_ode_sample(*_a: Any, **kw: Any) -> torch.Tensor:
                captured_in_labels.append(kw["label"])
                return torch.zeros(kw["x_init"].shape)

            ns1_big = dict(ns1)
            ns1_big["batch_size"] = 1005
            with patch.object(
                ns1_big["ODESolver"], "sample", side_effect=_spy_ode_sample
            ):
                exec(compile(cell_sample, "<nb-sample-1005>", "exec"), ns1_big)
            self.assertEqual(len(captured_in_labels), 1)
            self.assertEqual(int(captured_in_labels[0].max().item()), 999)
            self.assertEqual(int(captured_in_labels[0][-1].item()), 4)

            ns1_bad_edm = dict(ns1)
            ns1_bad_edm["args_dict"] = {
                **base_in32_args,
                "ode_options": {"nfe": 3, "step_size": 0.01},
            }
            with self.assertRaises(ValueError):
                exec(compile(cell_sample, "<nb-sample-bad-edm>", "exec"), ns1_bad_edm)

            # Case 2: Discrete checkpoint with sampling_dtype="float64" uses torch.float64!
            ckpt2 = pathlib.Path(tmpdir) / "ckpt2.pth"
            torch.save({"model": tiny_disc.state_dict()}, ckpt2)
            (pathlib.Path(tmpdir) / "args.json").write_text(
                json.dumps(
                    {
                        "dataset": "cifar10",
                        "discrete_flow_matching": True,
                        "use_ema": False,
                        "time_factor": 1.0,
                        "data_path": "/data/cifar10",
                        "batch_size": 1,
                        "discrete_fm_steps": 2,
                        "sym_func": False,
                        "sym": 0.0,
                        "sampling_dtype": "float64",
                        "cfg_scale": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            ns2: Dict[str, Any] = {}
            with (
                patch.object(mc_mod, "instantiate_model", return_value=tiny_disc),
                patch.object(torch.cuda, "is_available", return_value=False),
            ):
                exec(compile(cell_imports, "<nb-imports>", "exec"), ns2)
                exec(
                    compile(
                        cell_load.replace(
                            'Path("/path/to/checkpoint.pth")', f"Path({str(ckpt2)!r})"
                        ),
                        "<nb-load>",
                        "exec",
                    ),
                    ns2,
                )
                exec(compile(cell_sample, "<nb-sample>", "exec"), ns2)
            self.assertEqual(ns2["dtype_categorical"], torch.float64)
            self.assertEqual(tuple(ns2["synthetic_samples"].shape), (1, 3, 32, 32))


if __name__ == "__main__":
    unittest.main()
