# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import gc
import importlib
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import contextmanager
from typing import Any, Iterator, List
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
_HAS_PIL = importlib.util.find_spec("PIL") is not None


@contextmanager
def _scoped_image_env() -> Iterator[None]:
    added = _IMAGE_DIR not in sys.path
    if added:
        sys.path.insert(0, _IMAGE_DIR)
    top_names = ("models", "training", "train", "train_arg_parser", "submitit_train")
    prefixes = tuple(f"{n}." for n in top_names)
    saved = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in top_names or k.startswith(prefixes)
    }
    try:
        for k in list(saved):
            sys.modules.pop(k, None)
        yield
    finally:
        for k in [
            k for k in list(sys.modules) if k in top_names or k.startswith(prefixes)
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        if added and _IMAGE_DIR in sys.path:
            sys.path.remove(_IMAGE_DIR)


def _three_rank_empty_shard_worker(
    rank: int,
    init_file: str,
    out_file: str,
    world_size: int = 3,
    total_budget: int = 6,
    batch_size: int = 2,
) -> None:
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        sys.path.insert(0, _IMAGE_DIR)
        FrechetInceptionDistance = importlib.import_module(
            "torchmetrics.image.fid"
        ).FrechetInceptionDistance

        train_mod = importlib.import_module("train")
        el = importlib.import_module("training.eval_loop")

        class _TinyFeat(nn.Module):
            num_features = 8

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.float().mean(dim=(2, 3)).repeat(1, 3)[:, :8]

        class _TinyModel(nn.Module):
            num_classes = 10

            def forward(
                self, x: torch.Tensor, t: torch.Tensor, extra=None
            ) -> torch.Tensor:
                return torch.zeros_like(x)

        gen = torch.Generator().manual_seed(101)
        all_ds: Any = [(torch.rand(3, 8, 8, generator=gen), i) for i in range(2)]
        shard: torch.utils.data.Subset[Any] = torch.utils.data.Subset(
            all_ds, list(range(rank, 2, world_size))
        )
        dl = torch.utils.data.DataLoader(shard, batch_size=batch_size)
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
        local_gen_count = 0
        local_max_batch = 0
        local_gen_labels: List[int] = []
        orig_sample = el._sample_batch

        def _counting_sample(*a, **kw):
            nonlocal local_gen_count, local_max_batch
            lbls = kw.get("labels")
            if lbls is not None:
                local_gen_labels.extend(int(v) for v in lbls.detach().cpu().tolist())
            out = orig_sample(*a, **kw)
            local_gen_count += int(out.shape[0])
            local_max_batch = max(local_max_batch, int(out.shape[0]))
            return out

        torch.manual_seed(55 + rank)
        with (
            patch(
                "torchmetrics.image.fid.FrechetInceptionDistance",
                side_effect=lambda normalize=True: FrechetInceptionDistance(
                    feature=_TinyFeat(), normalize=normalize
                ),
            ),
            patch.object(el, "_sample_batch", side_effect=_counting_sample),
        ):
            res = el.eval_model(
                _TinyModel(),
                dl,
                torch.device("cpu"),
                0,
                train_mod._local_fid_sample_count(total_budget, world_size),
                args,
            )
        counts = torch.tensor([local_gen_count], dtype=torch.long)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        max_bs_t = torch.tensor([local_max_batch], dtype=torch.long)
        dist.all_reduce(max_bs_t, op=dist.ReduceOp.MAX)
        gathered_labels: List[Any] = [None] * world_size
        dist.all_gather_object(gathered_labels, local_gen_labels)
        if rank == 0:
            flat_labels = [lbl for sub in gathered_labels for lbl in sub]
            pathlib.Path(out_file).write_text(
                json.dumps(
                    {
                        "fid": res["fid"],
                        "total_gen": int(counts.item()),
                        "max_batch": int(max_bs_t.item()),
                        "labels": flat_labels,
                    }
                ),
                encoding="utf-8",
            )
        gc.collect()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _non_fid_collective_worker(
    rank: int,
    init_file: str,
    out_dir: str,
    world_size: int,
    n_imgs: int,
    batch_size: int,
    local_fid: int,
    save_fid: bool,
) -> None:
    import datetime

    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=15),
    )
    try:
        sys.path.insert(0, _IMAGE_DIR)
        el = importlib.import_module("training.eval_loop")

        class _M(nn.Module):
            num_classes = 10

            def forward(self, x, t, extra=None):
                return torch.zeros_like(x)

        all_ds: Any = [(torch.zeros(3, 4, 4), i) for i in range(n_imgs)]
        shard: torch.utils.data.Subset[Any] = torch.utils.data.Subset(
            all_ds, list(range(rank, n_imgs, world_size))
        )
        dl = torch.utils.data.DataLoader(shard, batch_size=batch_size)
        args = argparse.Namespace(
            discrete_flow_matching=False,
            edm_schedule=False,
            ode_method="euler",
            ode_options={"step_size": 1.0},
            cfg_scale=0.0,
            compute_fid=False,
            save_fid_samples=save_fid,
            output_dir=out_dir if save_fid else "",
            test_run=False,
        )
        torch.manual_seed(77 + rank)
        el.eval_model(_M(), dl, torch.device("cpu"), 0, local_fid, args)
        gc.collect()
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestImageR3Fixes(unittest.TestCase):
    def test_grad_scaler_sparse_l0_and_factor_validation(self) -> None:
        devices: List[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        with _scoped_image_env(), torch.random.fork_rng(devices=cuda_devs):
            gs_mod = importlib.import_module("training.grad_scaler")
            for dev in devices:
                with self.subTest(dev=dev):
                    p = nn.Parameter(torch.eye(4, device=dev).to_sparse())
                    p.grad = (3.0 * torch.eye(4, device=dev)).to_sparse()
                    l0 = gs_mod.get_grad_norm_([p], norm_type=0.0)
                    self.assertEqual(float(l0.item()), 4.0)

            p_cpu = nn.Parameter(torch.tensor([10.0]))
            p_cpu.grad = torch.tensor([1.0])
            opt = torch.optim.SGD([p_cpu], lr=1.0)
            scaler = gs_mod.NativeScalerWithGradNormCount("cpu", enabled=False)
            with self.assertRaisesRegex(ValueError, "parameters"):
                scaler.finalize_step(opt, parameters=None, grad_scale_factor=2.0)
            for bad_factor in (0.0, -1.0, float("nan"), float("inf"), True):
                with self.assertRaisesRegex(ValueError, "grad_scale_factor"):
                    scaler.finalize_step(
                        opt, parameters=[p_cpu], grad_scale_factor=bad_factor
                    )

            # CPU AMP GradScaler + fused AdamW must keep found_inf as a {0, 1} flag (never 2):
            # test (a) already-inf grad, (b) two overflowing 2e38 grads, (c) two inf grads,
            # verifying params stay 1.0, optimizer step stays 0, and a follow-up finite step succeeds.
            for case_name, vals in (
                ("one_inf", [float("inf")]),
                ("two_overflow", [2e38, 2e38]),
                ("two_inf", [float("inf"), float("inf")]),
            ):
                with self.subTest(cpu_fused_case=case_name):
                    params = [
                        nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
                        for _ in vals
                    ]
                    opt_f = torch.optim.AdamW(params, lr=0.1, fused=True)
                    sc_cpu = gs_mod.NativeScalerWithGradNormCount(
                        device="cpu", enabled=True
                    )
                    sc_cpu._scaler.load_state_dict(
                        {
                            "scale": 1.0,
                            "growth_factor": 2.0,
                            "backoff_factor": 0.5,
                            "growth_interval": 2000,
                            "_growth_tracker": 0,
                        }
                    )
                    loss_bad = sum((p * v).sum() for p, v in zip(params, vals))
                    sc_cpu(loss_bad, opt_f, parameters=params, update_grad=False)
                    sc_cpu.finalize_step(
                        opt_f, parameters=params, grad_scale_factor=2.0
                    )
                    self.assertTrue(sc_cpu.last_step_skipped)
                    for p in params:
                        self.assertEqual(float(p.item()), 1.0)
                        st = opt_f.state.get(p, {})
                        if "step" in st:
                            self.assertEqual(float(st["step"].item()), 0.0)
                    # Follow-up finite step advances cleanly with finite params & moments.
                    opt_f.zero_grad()
                    loss_ok = sum((p * 1.0).sum() for p in params)
                    sc_cpu(loss_ok, opt_f, parameters=params, update_grad=True)
                    self.assertFalse(sc_cpu.last_step_skipped)
                    for p in params:
                        self.assertTrue(bool(torch.isfinite(p).all()))
                        self.assertLess(float(p.item()), 1.0)
                        st = opt_f.state[p]
                        self.assertEqual(float(st["step"].item()), 1.0)
                        self.assertTrue(bool(torch.isfinite(st["exp_avg"]).all()))
                        self.assertTrue(bool(torch.isfinite(st["exp_avg_sq"]).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_grad_scaler_cuda_tail_rescale_overflow_and_large_finite_norm(
        self,
    ) -> None:
        cuda_devs = list(range(torch.cuda.device_count()))
        with _scoped_image_env(), torch.random.fork_rng(devices=cuda_devs):
            gs_mod = importlib.import_module("training.grad_scaler")

            # 1) Rescaling finite grad 2e38 by 4.0 overflows to inf -> MUST skip step & back off scale!
            for fused in (False, True):
                with self.subTest(case="tail_overflow", fused=fused):
                    p = nn.Parameter(
                        torch.tensor([1.0], device="cuda", dtype=torch.float32)
                    )
                    opt = torch.optim.AdamW([p], lr=0.1, fused=fused)
                    scaler = gs_mod.NativeScalerWithGradNormCount(
                        device="cuda", enabled=True
                    )
                    scaler._scaler.load_state_dict(
                        {
                            "scale": 1.0,
                            "growth_factor": 2.0,
                            "backoff_factor": 0.5,
                            "growth_interval": 2000,
                            "_growth_tracker": 0,
                        }
                    )
                    scaler((p * 2e38).sum(), opt, parameters=[p], update_grad=False)
                    _ = scaler.finalize_step(opt, parameters=[p], grad_scale_factor=4.0)
                    self.assertTrue(scaler.last_step_skipped)
                    self.assertEqual(float(scaler._scaler.get_scale()), 0.5)
                    self.assertEqual(float(p.item()), 1.0)

            # 2) Finite rescaled elements whose L2 norm overflows to inf MUST still step!
            for fused in (False, True):
                with self.subTest(case="finite_large_norm", fused=fused):
                    p = nn.Parameter(torch.ones(4, device="cuda", dtype=torch.float32))
                    opt2: torch.optim.Optimizer = torch.optim.SGD(
                        [p], lr=1e-39, fused=fused
                    )
                    scaler = gs_mod.NativeScalerWithGradNormCount(
                        device="cuda", enabled=True
                    )
                    scaler._scaler.load_state_dict(
                        {
                            "scale": 1.0,
                            "growth_factor": 2.0,
                            "backoff_factor": 0.5,
                            "growth_interval": 2000,
                            "_growth_tracker": 0,
                        }
                    )
                    # 1e38 * 2.0 = 2e38 (finite elementwise), but sum((2e38)^2) = inf L2 norm!
                    scaler((p * 1e38).sum(), opt2, parameters=[p], update_grad=False)
                    norm = scaler.finalize_step(
                        opt2, parameters=[p], grad_scale_factor=2.0
                    )
                    self.assertTrue(bool(torch.isinf(norm)))
                    self.assertFalse(scaler.last_step_skipped)
                    self.assertTrue(bool(torch.isfinite(p).all()))
                    self.assertFalse(bool(torch.equal(p.detach(), torch.ones_like(p))))

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_TORCHMETRICS and _HAS_PIL,
        "Requires torchvision, torchmetrics, and PIL",
    )
    def test_empty_train_loader_eval_transform_redacted_args_and_resume_rng_parity(
        self,
    ) -> None:
        cuda_devs = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        np_state0 = np.random.get_state()
        try:
            with (
                _scoped_image_env(),
                torch.random.fork_rng(devices=cuda_devs),
                tempfile.TemporaryDirectory() as td,
            ):
                torch.default_generator.manual_seed(11)
                if cuda_devs:
                    torch.cuda.manual_seed_all(11)

                dt_mod = importlib.import_module("training.data_transform")
                tl_mod = importlib.import_module("training.train_loop")
                gs_mod = importlib.import_module("training.grad_scaler")
                train_mod = importlib.import_module("train")
                parser_mod = importlib.import_module("train_arg_parser")

                # 1) train_one_epoch raises ValueError on empty DataLoader (never NaN loss).
                Image = importlib.import_module("PIL.Image")

                asym = np.zeros((4, 4, 3), dtype=np.uint8)
                asym[:, 0, :] = 255
                pil_img = Image.fromarray(asym, "RGB")

                m = nn.Conv2d(3, 3, 1)
                opt = torch.optim.SGD(m.parameters(), lr=0.1)
                sched = torch.optim.lr_scheduler.ConstantLR(
                    opt, factor=1.0, total_iters=1
                )
                tl_args = argparse.Namespace(
                    accum_iter=1,
                    discrete_flow_matching=False,
                    class_drop_prob=0.0,
                    skewed_timesteps=False,
                    test_run=False,
                )
                with self.assertRaisesRegex(ValueError, "0 batches"):
                    tl_mod.train_one_epoch(
                        m,
                        [],
                        opt,
                        sched,
                        torch.device("cpu"),
                        0,
                        gs_mod.NativeScalerWithGradNormCount("cpu", False),
                        tl_args,
                    )

                # 3) train._run fails early on empty train loader (drop_last=True, N < batch_size).
                class _SmallDS(torch.utils.data.Dataset):
                    def __init__(self, n: int) -> None:
                        self.transform = dt_mod.get_train_transform()
                        self.imgs = [pil_img] * n

                    def __len__(self) -> int:
                        return len(self.imgs)

                    def __getitem__(self, idx: int):
                        return self.transform(self.imgs[idx]), idx % 2

                parser = parser_mod.get_args_parser()
                empty_dir = os.path.join(td, "empty_run")
                ns_empty = parser.parse_args(
                    [
                        "--dataset",
                        "cifar10",
                        "--device",
                        "cpu",
                        "--batch_size",
                        "8",
                        "--epochs",
                        "1",
                        "--num_workers",
                        "0",
                        "--output_dir",
                        empty_dir,
                    ]
                )
                ns_empty.distributed = False
                with (
                    patch.object(train_mod, "_build_dataset", return_value=_SmallDS(4)),
                    self.assertRaisesRegex(ValueError, "0 batches"),
                ):
                    train_mod._run(ns_empty)
                self.assertFalse(os.path.exists(os.path.join(empty_dir, "log.txt")))

                # 4) Uninterrupted 2-epoch run vs resume at epoch 1 produces BITWISE EQUAL weights
                # AND args.json redacts secrets in --resume URL.
                class _TinyUNet(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.conv = nn.Conv2d(3, 3, 1)

                    def forward(self, x, t, extra=None):
                        return self.conv(x) + t.view(-1, 1, 1, 1) * 0.1

                full_dir = os.path.join(td, "full")
                res_dir = os.path.join(td, "resumed")
                ds4 = _SmallDS(4)

                def _make_args(out_dir: str, epochs: int, resume: str = ""):
                    ns = parser.parse_args(
                        [
                            "--dataset",
                            "cifar10",
                            "--device",
                            "cpu",
                            "--batch_size",
                            "2",
                            "--epochs",
                            str(epochs),
                            "--eval_frequency",
                            "1",
                            "--seed",
                            "4294967296",
                            "--num_workers",
                            "0",
                            "--output_dir",
                            out_dir,
                            "--resume",
                            resume,
                        ]
                    )
                    ns.distributed = False
                    return ns

                def _instantiate_seeded(**_kw):
                    g = torch.Generator().manual_seed(777)
                    mod = _TinyUNet()
                    with torch.no_grad():
                        mod.conv.weight.copy_(
                            torch.randn(mod.conv.weight.shape, generator=g) * 0.1
                        )
                        mod.conv.bias.zero_()
                    return mod

                with (
                    patch.object(train_mod, "_build_dataset", return_value=ds4),
                    patch.object(
                        train_mod, "instantiate_model", side_effect=_instantiate_seeded
                    ),
                    patch.object(train_mod, "eval_model", return_value={}),
                ):
                    train_mod._run(_make_args(full_dir, epochs=2))
                    train_mod._run(_make_args(res_dir, epochs=1))
                    ckpt0 = os.path.join(res_dir, "checkpoint-0.pth")
                    train_mod._run(_make_args(res_dir, epochs=2, resume=ckpt0))

                w_full = torch.load(
                    os.path.join(full_dir, "checkpoint-1.pth"), weights_only=True
                )["model"]["conv.weight"]
                w_res = torch.load(
                    os.path.join(res_dir, "checkpoint-1.pth"), weights_only=True
                )["model"]["conv.weight"]
                self.assertTrue(
                    torch.equal(w_full, w_res),
                    f"Resumed epoch 1 weights diverged from uninterrupted run: max delta={(w_full - w_res).abs().max().item()}",
                )

                # Verify args.json uses _serialized_args redaction.
                redact_dir = os.path.join(td, "redacted")
                ns_red = _make_args(
                    redact_dir,
                    epochs=0,
                    resume="https://user:TOPSECRET@example.org/ckpt.pth?sig=LEAKME",
                )
                with (
                    patch.object(train_mod, "_build_dataset", return_value=ds4),
                    patch.object(
                        train_mod, "instantiate_model", side_effect=_instantiate_seeded
                    ),
                    patch.object(train_mod, "load_model", return_value=None),
                ):
                    train_mod._run(ns_red)
                saved_args = json.loads(
                    pathlib.Path(redact_dir, "args.json").read_text(encoding="utf-8")
                )
                self.assertNotIn("TOPSECRET", saved_args["resume"])
                self.assertNotIn("LEAKME", saved_args["resume"])

                # 5) get_eval_transform & data_loader_eval are deterministic (no flips) and RNG-free.
                eval_tf = dt_mod.get_eval_transform()
                rng_before = torch.get_rng_state().clone()
                t1 = eval_tf(pil_img)
                t2 = eval_tf(pil_img)
                self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
                self.assertTrue(torch.equal(t1, t2))
                self.assertEqual(float(t1[0, 0, 0].item()), 1.0)
                self.assertEqual(float(t1[0, 0, 3].item()), 0.0)
                eval_base = train_mod._build_eval_base_dataset(ds4)
                for _ in range(16):
                    img_ev, _ = eval_base[0]
                    self.assertEqual(float(img_ev[0, 0, 0].item()), 1.0)
                    self.assertEqual(float(img_ev[0, 0, 3].item()), 0.0)
        finally:
            np.random.set_state(np_state0)

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_TORCHMETRICS and _HAS_PIL,
        "Requires torchvision, torchmetrics, and PIL",
    )
    def test_three_rank_gloo_eval_fid_empty_real_shard_succeeds_with_full_fakes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            for ws, budget, bs in (
                (3, 2, 1),
                (3, 6, 1),
                (3, 4, 1),
                (4, 4, 1),
                (4, 6, 1),
                (4, 12, 1),
            ):
                with self.subTest(world_size=ws, budget=budget, batch_size=bs):
                    init_f = os.path.join(td, f"gloo_{ws}_{budget}")
                    out_f = os.path.join(td, f"out_{ws}_{budget}.json")
                    mp.spawn(
                        _three_rank_empty_shard_worker,
                        args=(init_f, out_f, ws, budget, bs),
                        nprocs=ws,
                        join=True,
                    )
                    data = json.loads(pathlib.Path(out_f).read_text(encoding="utf-8"))
                    self.assertEqual(data["total_gen"], budget)
                    self.assertLessEqual(data["max_batch"], bs)
                    self.assertTrue(np.isfinite(data["fid"]))
                    self.assertEqual(data["labels"].count(0), budget // 2)
                    self.assertEqual(data["labels"].count(1), budget // 2)

            # Collective safety when compute_fid=False:
            # Case A: save_fid_samples=True with uneven real shards (rank 0 finishes early).
            mp.spawn(
                _non_fid_collective_worker,
                args=(os.path.join(td, "init_a"), td, 2, 5, 4, 3, True),
                nprocs=2,
                join=True,
            )
            # Case B: save_fid_samples=False with an empty real shard on rank 2.
            mp.spawn(
                _non_fid_collective_worker,
                args=(os.path.join(td, "init_b"), "", 3, 2, 2, 2, False),
                nprocs=3,
                join=True,
            )

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_TORCHMETRICS and _HAS_PIL,
        "Requires torchvision, torchmetrics, and PIL",
    )
    def test_eval_loop_save_fid_no_output_dir_and_ode_options_validation(self) -> None:
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(33)
            el = importlib.import_module("training.eval_loop")

            class _M(nn.Module):
                num_classes = None

                def forward(self, x, t, extra=None):
                    return torch.zeros_like(x)

            # 1) save_fid_samples=True + compute_fid=False + output_dir="" skips wasted generation.
            calls = 0
            orig_sample = el._sample_batch

            def _spy(*a, **kw):
                nonlocal calls
                calls += 1
                return orig_sample(*a, **kw)

            args = argparse.Namespace(
                discrete_flow_matching=False,
                edm_schedule=False,
                ode_method="euler",
                ode_options={"step_size": 1.0},
                cfg_scale=0.0,
                compute_fid=False,
                save_fid_samples=True,
                output_dir="",
                test_run=False,
            )
            dl = [
                (torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))
                for _ in range(3)
            ]
            with patch.object(el, "_sample_batch", side_effect=_spy):
                el.eval_model(_M(), dl, torch.device("cpu"), 0, 10, args)
            self.assertEqual(calls, 1)  # Only 1 batch for snapshot check, never all 5!

            # 2) 'nfe' without edm_schedule and unknown ode_options keys raise ValueError.
            for bad_opts in ({"nfe": 50}, {"unknown_flag": 1}):
                bad_args = argparse.Namespace(**{**vars(args), "ode_options": bad_opts})
                with self.assertRaises(ValueError):
                    el.eval_model(_M(), dl, torch.device("cpu"), 0, 2, bad_args)

    def test_distributed_mode_edm_rho_and_cli_bounds(self) -> None:
        with _scoped_image_env():
            dm = importlib.import_module("training.distributed_mode")
            edm = importlib.import_module("training.edm_time_discretization")
            parser_mod = importlib.import_module("train_arg_parser")

            # 1) Empty / non-ASCII LOCAL_RANK in RANK/WORLD_SIZE branch falls back
            # to args.rank % num_gpus (avoiding multi-GPU rank->GPU 0 collisions).
            with (
                patch.dict(
                    os.environ,
                    {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": ""},
                    clear=False,
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=4),
                patch.object(torch.cuda, "set_device"),
                patch.object(dist, "init_process_group"),
                patch.object(dist, "barrier"),
            ):
                ns = argparse.Namespace(device="cuda", dist_url="env://", world_size=1)
                created = dm.init_distributed_mode(ns)
                self.assertTrue(created)
                self.assertEqual(ns.gpu, 1)

            # 2) Interactive SLURM bash job enables DDP only with explicit rendezvous;
            # a standalone bash allocation with SLURM_NTASKS=4 and no MASTER_ADDR stays local.
            with (
                patch.dict(
                    os.environ,
                    {
                        "SLURM_PROCID": "0",
                        "SLURM_JOB_NAME": "bash",
                        "SLURM_NTASKS": "4",
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": "29500",
                    },
                    clear=True,
                ),
                patch.object(dist, "init_process_group"),
                patch.object(dist, "barrier"),
            ):
                ns_s = argparse.Namespace(device="cpu", dist_url="env://", world_size=1)
                self.assertTrue(dm.init_distributed_mode(ns_s))
                self.assertEqual(ns_s.world_size, 4)

            with patch.dict(
                os.environ,
                {
                    "SLURM_PROCID": "0",
                    "SLURM_JOB_NAME": "bash",
                    "SLURM_NTASKS": "4",
                },
                clear=True,
            ):
                ns_s1 = argparse.Namespace(
                    device="cpu", dist_url="env://", world_size=1
                )
                self.assertFalse(dm.init_distributed_mode(ns_s1))
                self.assertFalse(ns_s1.distributed)

            # 3) get_time_discretization rejects invalid or degenerate/overflowing rho
            #    while cancellation-free convex blending keeps finite small rho (e.g. 0.05) monotonic.
            for bad_rho in (
                0,
                -2.0,
                float("nan"),
                float("inf"),
                True,
                0.005,
                0.006,
                1e18,
            ):
                with self.assertRaisesRegex(ValueError, "rho"):
                    edm.get_time_discretization(10, rho=bad_rho)
            for good_rho in (0.05, 7):
                ts = edm.get_time_discretization(10, rho=good_rho)
                self.assertTrue(bool((ts[1:] > ts[:-1]).all()))

            # 4) CLI parser rejects negative --seed, --start_epoch, --num_workers.
            parser = parser_mod.get_args_parser()
            for flag in ("--seed", "--start_epoch", "--num_workers"):
                with self.assertRaises(SystemExit):
                    parser.parse_args([flag, "-1"])


if __name__ == "__main__":
    unittest.main()
