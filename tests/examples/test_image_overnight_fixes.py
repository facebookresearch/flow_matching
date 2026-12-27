# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import gc
import importlib
import importlib.util
import io
import json
import math
import os
import pathlib
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
_HAS_PIL = importlib.util.find_spec("PIL") is not None
_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
_HAS_SUBMITIT = importlib.util.find_spec("submitit") is not None

_IMAGE_ROOT_NAMES = (
    "models",
    "training",
    "train",
    "submitit_train",
    "train_arg_parser",
)


@contextmanager
def _scoped_image_env() -> Iterator[None]:
    saved_path = list(sys.path)
    saved_mods = {
        k: v
        for k, v in sys.modules.items()
        if k in _IMAGE_ROOT_NAMES
        or any(k.startswith(f"{r}.") for r in _IMAGE_ROOT_NAMES)
    }
    for k in list(saved_mods.keys()):
        sys.modules.pop(k, None)
    sys.path.insert(0, _IMAGE_DIR)
    try:
        yield
    finally:
        for k in list(sys.modules.keys()):
            if k in _IMAGE_ROOT_NAMES or any(
                k.startswith(f"{r}.") for r in _IMAGE_ROOT_NAMES
            ):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def _ddp_nonfinite_worker(rank: int, store_path: str, out_dir: str) -> None:
    torch.set_num_threads(1)
    exc_type = "none"
    exc_msg = ""
    elapsed = 0.0
    pg_initialized = False
    try:
        with _scoped_image_env():
            tl_mod = importlib.import_module("training.train_loop")
            gs_mod = importlib.import_module("training.grad_scaler")
            ap_mod = importlib.import_module("train_arg_parser")
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{store_path}",
                rank=rank,
                world_size=2,
                timeout=timedelta(seconds=30),
            )
            pg_initialized = True

            class _Tiny(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.conv = nn.Conv2d(3, 3, 1)

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any = None
                ) -> torch.Tensor:
                    return self.conv(x)

            args = ap_mod.get_args_parser().parse_args(
                [
                    "--dataset",
                    "cifar10",
                    "--device",
                    "cpu",
                    "--batch_size",
                    "2",
                    "--num_workers",
                    "0",
                ]
            )
            model = nn.parallel.DistributedDataParallel(_Tiny())
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=1)
            scaler = gs_mod.NativeScalerWithGradNormCount(device="cpu")
            x = (
                torch.full((2, 3, 4, 4), float("nan"))
                if rank == 0
                else torch.zeros((2, 3, 4, 4))
            )
            lbl = torch.zeros(2, dtype=torch.long)
            t0 = time.monotonic()
            try:
                tl_mod.train_one_epoch(
                    model,
                    [(x, lbl)],
                    opt,
                    sched,
                    torch.device("cpu"),
                    0,
                    scaler,
                    args,
                )
            except Exception as exc:
                exc_type = type(exc).__name__
                exc_msg = str(exc)
        elapsed = time.monotonic() - t0
        (pathlib.Path(out_dir) / f"rank_{rank}.txt").write_text(
            f"{exc_type}|{elapsed:.3f}|{exc_msg}", encoding="utf-8"
        )
        gc.collect()
    finally:
        if pg_initialized:
            dist.destroy_process_group()


class TestImageOvernightFixes(unittest.TestCase):
    def test_distributed_mode_rejects_invalid_rank_and_world_size(self) -> None:
        with _scoped_image_env():
            dm = importlib.import_module("training.distributed_mode")
            env_keys = (
                "RANK",
                "WORLD_SIZE",
                "LOCAL_RANK",
                "SUBMITIT_LOCAL_GLOBALID",
                "SUBMITIT_LOCAL_NTASKS",
                "SUBMITIT_LOCAL_LOCALID",
                "SLURM_PROCID",
                "SLURM_NTASKS",
                "SLURM_LOCALID",
                "SLURM_JOB_NAME",
                "MASTER_ADDR",
                "MASTER_PORT",
            )
            base_clean = {k: "" for k in env_keys}
            bad_envs = [
                {"RANK": "0", "WORLD_SIZE": "0"},
                {"RANK": "2", "WORLD_SIZE": "2"},
                {"RANK": "-1", "WORLD_SIZE": "2"},
                {"SUBMITIT_LOCAL_GLOBALID": "2", "SUBMITIT_LOCAL_NTASKS": "2"},
                {"SUBMITIT_LOCAL_GLOBALID": "0", "SUBMITIT_LOCAL_NTASKS": "0"},
                {
                    "SLURM_PROCID": "0",
                    "SLURM_NTASKS": "0",
                    "SLURM_JOB_NAME": "train",
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": "29500",
                },
                {
                    "SLURM_PROCID": "3",
                    "SLURM_NTASKS": "2",
                    "SLURM_JOB_NAME": "train",
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": "29500",
                },
            ]
            for extra_env in bad_envs:
                with self.subTest(env=extra_env):
                    env_patch = {
                        k: v for k, v in os.environ.items() if k not in base_clean
                    }
                    env_patch.update(extra_env)
                    args = argparse.Namespace(
                        device="cpu",
                        world_size=1,
                        dist_url="env://",
                    )
                    with (
                        patch.dict(os.environ, env_patch, clear=True),
                        patch.object(
                            dm, "is_dist_avail_and_initialized", return_value=False
                        ),
                        patch.object(dm.dist, "init_process_group") as mock_init,
                    ):
                        with self.assertRaises(ValueError):
                            dm.init_distributed_mode(args)
                        mock_init.assert_not_called()

    def test_edm_time_discretization_small_rho_and_exact_endpoints(self) -> None:
        with _scoped_image_env():
            edm = importlib.import_module("training.edm_time_discretization")
            for rho in (0.25, 0.3, 7.0):
                with self.subTest(rho=rho):
                    grid = edm.get_time_discretization(50, rho=rho)
                    self.assertEqual(grid.shape, (51,))
                    self.assertTrue(bool(torch.isfinite(grid).all()))
                    self.assertTrue(bool((grid[1:] > grid[:-1]).all()))
                    # Exact sigma_max=80 -> t_0 = 1 - 80/81; sigma_min=0.002 -> t_{-2} = 1 - 0.002/1.002; t_{-1} = 1.0
                    self.assertAlmostEqual(
                        float(grid[0].item()), 1.0 - 80.0 / 81.0, places=12
                    )
                    self.assertAlmostEqual(
                        float(grid[-2].item()), 1.0 - 0.002 / 1.002, places=12
                    )
                    self.assertEqual(float(grid[-1].item()), 1.0)

    def test_ema_overflow_safe_update_overlap_isolation_and_frozen_param_check(
        self,
    ) -> None:
        with _scoped_image_env():
            ema_mod = importlib.import_module("models.ema")
            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                # 1) Overflow-safe update_ema on ±0.75 * fmax (bfloat16, float32 & float64) + bitwise fixed point!
                for dt in (torch.bfloat16, torch.float32, torch.float64):
                    fmax = torch.finfo(dt).max
                    m = nn.Linear(4, 4, bias=False, dtype=dt)
                    with torch.no_grad():
                        m.weight.fill_(0.75 * fmax)
                    ema = ema_mod.EMA(m, decay=0.999)
                    with torch.no_grad():
                        ema.shadow_params[0].fill_(-0.75 * fmax)
                    # At update 1, decay = (1+1)/(10+1) = 2/11, weight = 9/11 -> expected = (7/11) * 0.75 * fmax
                    ema.update_ema()
                    out = ema.shadow_params[0]
                    self.assertTrue(bool(torch.isfinite(out).all()))
                    expected = (7.0 / 11.0) * 0.75 * fmax
                    rel_tol = 2e-2 if dt == torch.bfloat16 else 1e-5
                    self.assertLess(
                        abs(float(out[0, 0].item()) - expected) / abs(expected),
                        rel_tol,
                    )

                    # Bitwise fixed-point preservation when shadow == param
                    m_fp = nn.Linear(4, 4, bias=False, dtype=dt)
                    with torch.no_grad():
                        m_fp.weight.copy_(
                            torch.linspace(-1.3, 2.7, 16, dtype=dt).view(4, 4)
                        )
                    ema_fp = ema_mod.EMA(m_fp, decay=0.999)
                    before_fp = ema_fp.shadow_params[0].detach().clone()
                    ema_fp.update_ema()
                    self.assertTrue(torch.equal(ema_fp.shadow_params[0], before_fp))

                    # decay == 0.0 copies live weight exactly without finite-precision
                    # cancellation even when initial shadow is 0.75 * fmax and live weight is 1.0!
                    m_z = nn.Linear(1, 1, bias=False, dtype=dt)
                    with torch.no_grad():
                        m_z.weight.fill_(0.75 * fmax)
                    ema_z = ema_mod.EMA(m_z, decay=0.0)
                    with torch.no_grad():
                        m_z.weight.fill_(1.0)
                    ema_z.update_ema()
                    self.assertEqual(float(ema_z.shadow_params[0].item()), 1.0)

                    # Small positive decay (1e-8) avoids finite cancellation on 0.75*fmax -> 1.0!
                    m_sm = nn.Linear(1, 1, bias=False, dtype=dt)
                    with torch.no_grad():
                        m_sm.weight.fill_(0.75 * fmax)
                    ema_sm = ema_mod.EMA(m_sm, decay=1e-8)
                    with torch.no_grad():
                        m_sm.weight.fill_(1.0)
                    ema_sm.update_ema()
                    exp_sm = 0.75 * fmax * 1e-8
                    self.assertTrue(bool(torch.isfinite(ema_sm.shadow_params[0]).all()))
                    self.assertLess(
                        abs(float(ema_sm.shadow_params[0].item()) - exp_sm) / exp_sm,
                        2e-2 if dt == torch.bfloat16 else 1e-5,
                    )

                # Sub-ULP positive decay (where 1 - decay rounds to 1) stays finite at +-fmax!
                for dt_u, power_u, dec_u in (
                    (torch.float32, 127, 2.0**-26),
                    (torch.float64, 1023, 2.0**-56),
                ):
                    m_u = nn.ParameterList(
                        [nn.Parameter(torch.tensor([2.0**power_u], dtype=dt_u))]
                    )
                    ema_u = ema_mod.EMA(m_u, decay=dec_u)
                    m_u[0].detach().fill_(-torch.finfo(dt_u).max)
                    ema_u.update_ema()
                    self.assertTrue(bool(torch.isfinite(ema_u.shadow_params[0]).all()))

                # 2) assign=True loading overlapping views (live=buf[1:], shadow=buf[:-1])
                #    or overlapping model buffers isolates shadow so update_ema()
                #    mutates 0 live parameter OR buffer entries!
                class _Vec(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.w = nn.Parameter(torch.zeros(16))
                        self.register_buffer("running", torch.zeros(4))

                ema_ov = ema_mod.EMA(_Vec(), decay=0.5)
                buf = torch.arange(17, dtype=torch.float32)
                sd_ov = {
                    "model.w": buf[1:],
                    "model.running": torch.zeros(4),
                    "shadow_params.0": buf[:-1],
                    "num_updates": torch.tensor(10),
                }
                ema_ov.load_state_dict(sd_ov, strict=True, assign=True)
                live_before = ema_ov.model.w.detach().clone()
                ema_ov.update_ema()
                self.assertTrue(torch.equal(ema_ov.model.w.detach(), live_before))

                # Buffer/shadow overlap across weights_only=True save/load
                class _BufModel(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.w = nn.Parameter(torch.arange(4.0))
                        self.register_buffer("running", torch.zeros(4))

                ema_buf = ema_mod.EMA(_BufModel(), decay=0.5)
                shared_v = torch.arange(5.0) + 10.0
                sd_buf_raw = {
                    "model.w": torch.arange(4.0),
                    "model.running": shared_v[1:],
                    "shadow_params.0": shared_v[:4],
                    "num_updates": torch.tensor(10),
                }
                bb = io.BytesIO()
                torch.save(sd_buf_raw, bb)
                bb.seek(0)
                sd_buf_loaded = torch.load(bb, map_location="cpu", weights_only=True)
                ema_buf.load_state_dict(sd_buf_loaded, strict=True, assign=True)
                run_before = ema_buf.model.running.detach().clone()
                ema_buf.update_ema()
                self.assertTrue(torch.equal(ema_buf.model.running.detach(), run_before))

                # 2c) 0-element CPU parameter does not crash _foreach_norm(..., inf)
                empty_m = nn.ParameterList(
                    [
                        nn.Parameter(torch.empty(0, dtype=torch.float32)),
                        nn.Parameter(torch.ones(4, dtype=torch.float32)),
                    ]
                )
                ema_empty = ema_mod.EMA(empty_m, decay=0.999)
                ema_empty.update_ema()

                # 2b) Default-path foreach update_ema keeps O(1) dispatched ops on
                #     BOTH CPU and CUDA (not O(num_params))!
                from torch.utils._python_dispatch import TorchDispatchMode

                class _OpCounter(TorchDispatchMode):
                    def __init__(self) -> None:
                        self.count = 0

                    def __torch_dispatch__(
                        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
                    ) -> Any:
                        self.count += 1
                        return func(*args, **(kwargs or {}))

                op_devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
                for op_dev in op_devs:
                    deep_lin = nn.Sequential(
                        *[nn.Linear(32, 32) for _ in range(16)]
                    ).to(op_dev)
                    ema_deep = ema_mod.EMA(deep_lin, decay=0.999)
                    with _OpCounter() as cnt:
                        ema_deep.update_ema()
                    self.assertLessEqual(
                        cnt.count,
                        24,
                        f"EMA update_ema dispatched {cnt.count} ops on {op_dev}",
                    )

                # 2d) Mid-update exception (e.g. OOM in _foreach_sub) must never
                #     leave in-place halved shadow_params at 0.5x scale!
                m_oom = nn.Linear(4, 4, bias=False, dtype=torch.float32)
                with torch.no_grad():
                    m_oom.weight.fill_(3.0)
                ema_oom = ema_mod.EMA(m_oom, decay=0.999)
                sh_before = ema_oom.shadow_params[0].detach().clone()
                with patch.object(
                    torch, "_foreach_sub", side_effect=RuntimeError("simulated OOM")
                ):
                    with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
                        ema_oom.update_ema()
                self.assertTrue(
                    torch.equal(ema_oom.shadow_params[0].detach(), sh_before)
                )

                # 2e) Internal-overlap shadow (e.g. expand(2, 2) via assign=True or
                #     direct mutation) must never half-mutate sibling shadows in place!
                class _Two2x2(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.a = nn.Parameter(torch.full((2, 2), 8.0))
                        self.b = nn.Parameter(torch.full((2, 2), 6.0))

                ema_exp = ema_mod.EMA(_Two2x2(), decay=0.999)
                sd_exp = ema_exp.state_dict()
                sd_exp["shadow_params.1"] = torch.tensor(6.0).expand(2, 2)
                ema_exp.load_state_dict(sd_exp, strict=True, assign=True)
                ema_exp.update_ema()
                self.assertTrue(
                    torch.equal(
                        ema_exp.shadow_params[0].detach(), torch.full((2, 2), 8.0)
                    )
                )
                self.assertTrue(
                    torch.equal(
                        ema_exp.shadow_params[1].detach(), torch.full((2, 2), 6.0)
                    )
                )
                # Direct post-load internal-overlap assignment also keeps shadow[0] intact
                ema_exp2 = ema_mod.EMA(_Two2x2(), decay=0.999)
                with torch.no_grad():
                    ema_exp2.shadow_params[1].data = torch.tensor(6.0).expand(2, 2)
                with self.assertRaises(RuntimeError):
                    ema_exp2.update_ema()
                self.assertTrue(
                    torch.equal(
                        ema_exp2.shadow_params[0].detach(), torch.full((2, 2), 8.0)
                    )
                )

                # 2f) Broadcastable shape mismatch (4, 4) vs (4,) fails loud before
                #     mutating shadow_params or num_updates!
                m_shape = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    m_shape.weight.fill_(2.0)
                ema_shape = ema_mod.EMA(m_shape, decay=0.5)
                m_shape.weight = nn.Parameter(torch.full((4,), 4.0))
                with self.assertRaisesRegex(ValueError, "EMA shadow shape"):
                    ema_shape.update_ema()
                self.assertEqual(int(ema_shape.num_updates.item()), 0)
                self.assertTrue(
                    torch.equal(
                        ema_shape.shadow_params[0].detach(), torch.full((4, 4), 2.0)
                    )
                )

                # 3) Frozen-parameter mismatch rejected via state_dict _metadata across weights_only=True!
                class _TwoParams(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.a = nn.Parameter(torch.ones(4))
                        self.b = nn.Parameter(torch.full((4,), 2.0))

                m_train = _TwoParams()
                m_train.a.requires_grad_(False)
                ema_train = ema_mod.EMA(m_train, decay=0.5)
                with torch.no_grad():
                    ema_train.shadow_params[0].fill_(9.0)
                raw_buf = io.BytesIO()
                torch.save(ema_train.state_dict(), raw_buf)
                raw_buf.seek(0)
                loaded_sd = torch.load(raw_buf, map_location="cpu", weights_only=True)

                # Mismatched frozen set (b frozen instead of a) must fail loud with ValueError!
                m_bad = _TwoParams()
                m_bad.b.requires_grad_(False)
                ema_bad = ema_mod.EMA(m_bad, decay=0.5)
                with self.assertRaisesRegex(
                    ValueError, "EMA checkpoint tracked parameters"
                ):
                    ema_bad.load_state_dict(loaded_sd, strict=True)

                # Matching frozen set loads cleanly!
                m_ok = _TwoParams()
                m_ok.a.requires_grad_(False)
                ema_ok = ema_mod.EMA(m_ok, decay=0.5)
                ema_ok.load_state_dict(loaded_sd, strict=True)
                self.assertTrue(
                    torch.equal(ema_ok.shadow_params[0].detach(), torch.full((4,), 9.0))
                )

                # Nested wrapper (prefix="0.") preserves _metadata["ema_param_names"] too!
                nested_train = nn.Sequential(ema_train)
                nested_buf = io.BytesIO()
                torch.save(nested_train.state_dict(), nested_buf)
                nested_buf.seek(0)
                nested_sd = torch.load(
                    nested_buf, map_location="cpu", weights_only=True
                )
                m_nested_bad = _TwoParams()
                m_nested_bad.b.requires_grad_(False)
                nested_bad = nn.Sequential(ema_mod.EMA(m_nested_bad, decay=0.5))
                with self.assertRaisesRegex(
                    ValueError, "EMA checkpoint tracked parameters"
                ):
                    nested_bad.load_state_dict(nested_sd, strict=True)

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, Pillow, and torchmetrics",
    )
    def test_train_loop_half_discrete_ce_and_ddp_nonfinite_sync(self) -> None:
        with _scoped_image_env(), tempfile.TemporaryDirectory() as td:
            tl_mod = importlib.import_module("training.train_loop")
            from flow_matching.path import MixtureDiscreteProbPath
            from flow_matching.path.scheduler import PolynomialConvexScheduler

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                # 1) Explicit FP16/BF16 discrete logits upcast cleanly to finite log(257)
                for dt in (torch.float16, torch.bfloat16):

                    class _ZeroDisc(nn.Module):
                        def __init__(self, dtype: torch.dtype) -> None:
                            super().__init__()
                            self.p = nn.Parameter(torch.zeros(1, dtype=dtype))

                        def forward(
                            self, x: torch.Tensor, t: torch.Tensor, extra: Any
                        ) -> torch.Tensor:
                            return (
                                torch.zeros(
                                    (*x.shape, tl_mod.VOCAB_SIZE),
                                    dtype=self.p.dtype,
                                    device=x.device,
                                )
                                + self.p
                            )

                    path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=3.0))
                    samples = torch.zeros(4, 3, 8, 8)
                    loss = tl_mod._compute_discrete_loss(
                        _ZeroDisc(dt), path, samples, {}, torch.device("cpu")
                    )
                    self.assertTrue(bool(torch.isfinite(loss)))
                    self.assertAlmostEqual(
                        float(loss.item()), math.log(tl_mod.VOCAB_SIZE), places=4
                    )

            # 2) 2-rank Gloo DDP non-finite loss on rank 0 fails fast on BOTH ranks with ValueError
            store = str(pathlib.Path(td) / "gloo_nan_store")
            mp.spawn(_ddp_nonfinite_worker, args=(store, td), nprocs=2, join=True)
            for r in (0, 1):
                rec = (pathlib.Path(td) / f"rank_{r}.txt").read_text(encoding="utf-8")
                exc_type, elapsed_s, exc_msg = rec.split("|", 2)
                self.assertEqual(exc_type, "ValueError", f"rank {r}: {rec}")
                # A peer stalled in DDP allreduce would only fail at the 30 s
                # Gloo timeout; both ranks must raise well before it.
                self.assertLess(float(elapsed_s), 20.0, f"rank {r} stalled: {rec}")
                self.assertIn("non-finite", exc_msg)

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, Pillow, and torchmetrics",
    )
    def test_eval_loop_uncond_labels_edm_adaptive_reject_and_stale_fid_cleanup(
        self,
    ) -> None:
        with _scoped_image_env(), tempfile.TemporaryDirectory() as td:
            el_mod = importlib.import_module("training.eval_loop")
            ap_mod = importlib.import_module("train_arg_parser")

            # 1) CLI & eval_loop reject --edm_schedule with adaptive ODE solvers
            parser = ap_mod.get_args_parser()
            with self.assertRaises(SystemExit):
                parser.parse_args(
                    [
                        "--edm_schedule",
                        "--ode_method",
                        "dopri5",
                        "--ode_options",
                        '{"nfe": 10}',
                    ]
                )

            class _ClassCondSpy(nn.Module):
                num_classes = 10

                def __init__(self) -> None:
                    super().__init__()
                    self.seen_extras: List[Dict[str, Any]] = []

                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Dict[str, Any]
                ) -> torch.Tensor:
                    self.seen_extras.append(dict(extra))
                    return torch.zeros_like(x)

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            with torch.random.fork_rng(devices=cuda_devs):
                # eval_loop rejects edm_schedule + dopri5
                spy_edm = _ClassCondSpy()
                bad_edm_args = argparse.Namespace(
                    discrete_flow_matching=False,
                    edm_schedule=True,
                    ode_method="dopri5",
                    ode_options={"nfe": 4},
                    cfg_scale=0.0,
                    class_drop_prob=0.0,
                    compute_fid=False,
                    save_fid_samples=False,
                    output_dir="",
                    test_run=False,
                )
                dl_small = [(torch.zeros(2, 3, 4, 4), torch.tensor([0, 1]))]
                with self.assertRaisesRegex(ValueError, "adaptive ODE solver"):
                    el_mod.eval_model(
                        spy_edm, dl_small, torch.device("cpu"), 0, 2, bad_edm_args
                    )

                # 2) class_drop_prob=1.0 & cfg_scale=0.0 passes extra={} (no labels!)
                spy_uncond = _ClassCondSpy()
                uncond_args = argparse.Namespace(
                    discrete_flow_matching=False,
                    edm_schedule=False,
                    ode_method="euler",
                    ode_options={"step_size": 0.5},
                    cfg_scale=0.0,
                    class_drop_prob=1.0,
                    compute_fid=False,
                    save_fid_samples=False,
                    output_dir="",
                    test_run=False,
                )
                el_mod.eval_model(
                    spy_uncond, dl_small, torch.device("cpu"), 0, 2, uncond_args
                )
                self.assertGreater(len(spy_uncond.seen_extras), 0)
                for ex in spy_uncond.seen_extras:
                    self.assertEqual(ex, {})

                # 2b) --dataset imagenet --class_drop_prob 1.0 defaults --cfg_scale to 0.0
                #     and rejects explicit non-zero --cfg_scale in CLI & eval_model;
                #     load_model_checkpoint.ipynb mirrors both guards.
                parser_u = ap_mod.get_args_parser()
                parsed_u = parser_u.parse_args(
                    ["--dataset", "imagenet", "--class_drop_prob", "1.0"]
                )
                self.assertEqual(parsed_u.cfg_scale, 0.0)
                with self.assertRaises(SystemExit):
                    parser_u.parse_args(
                        [
                            "--dataset",
                            "imagenet",
                            "--class_drop_prob",
                            "1.0",
                            "--cfg_scale",
                            "0.2",
                        ]
                    )
                bad_uncond_args = argparse.Namespace(
                    **{**vars(uncond_args), "cfg_scale": 0.2}
                )
                with self.assertRaisesRegex(ValueError, "cfg_scale must be 0.0"):
                    el_mod.eval_model(
                        _ClassCondSpy(),
                        dl_small,
                        torch.device("cpu"),
                        0,
                        2,
                        bad_uncond_args,
                    )
                nb_src = "\n".join(
                    "".join(c.get("source", []))
                    for c in json.loads(
                        (
                            _REPO_ROOT
                            / "examples"
                            / "image"
                            / "load_model_checkpoint.ipynb"
                        ).read_text(encoding="utf-8")
                    )["cells"]
                )
                self.assertIn("adaptive_methods", nb_src)
                self.assertIn("class_drop_prob", nb_src)

                # 3) --save_fid_samples cleans stale PNGs when re-evaluating with a different batch size!
                fid_out = pathlib.Path(td) / "fid_run"
                save_args = argparse.Namespace(
                    discrete_flow_matching=False,
                    edm_schedule=False,
                    ode_method="euler",
                    ode_options={"step_size": 1.0},
                    cfg_scale=0.0,
                    class_drop_prob=1.0,
                    compute_fid=False,
                    save_fid_samples=True,
                    output_dir=str(fid_out),
                    test_run=False,
                )
                dl_b4 = [
                    (torch.zeros(4, 3, 4, 4), torch.zeros(4, dtype=torch.long)),
                    (torch.zeros(4, 3, 4, 4), torch.zeros(4, dtype=torch.long)),
                ]
                el_mod.eval_model(
                    _ClassCondSpy(), dl_b4, torch.device("cpu"), 0, 8, save_args
                )
                fid_dir = fid_out / "fid_samples"
                ref_png = fid_dir / "reference.png"
                ref_png.write_bytes(b"user-png")
                leading_zero_png = fid_dir / "00_00_07.png"
                leading_zero_png.write_bytes(b"leading-zero")
                self.assertEqual(
                    len(
                        [
                            p
                            for p in fid_dir.glob("*.png")
                            if p.name not in ("reference.png", "00_00_07.png")
                        ]
                    ),
                    8,
                )

                # Empty loader must preserve BOTH reference.png AND prior 0_0_0.png!
                el_mod.eval_model(
                    _ClassCondSpy(), [], torch.device("cpu"), 0, 1, save_args
                )
                self.assertTrue(ref_png.is_file())
                self.assertTrue(leading_zero_png.is_file())
                self.assertTrue((fid_dir / "0_0_0.png").is_file())

                dl_b2 = [
                    (torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long))
                    for _ in range(4)
                ]
                el_mod.eval_model(
                    _ClassCondSpy(), dl_b2, torch.device("cpu"), 1, 8, save_args
                )
                self.assertTrue(ref_png.is_file())
                self.assertTrue(leading_zero_png.is_file())
                pngs_after = sorted(
                    p.name
                    for p in fid_dir.glob("*.png")
                    if p.name not in ("reference.png", "00_00_07.png")
                )
                self.assertEqual(
                    len(pngs_after), 8, f"Stale FID PNGs left: {pngs_after}"
                )

                # Symlinked fid_samples target directory must NEVER be pruned!
                sym_target = pathlib.Path(td) / "shared_pool"
                sym_target.mkdir()
                pool_png = sym_target / "0_0_5.png"
                pool_png.write_bytes(b"pool-png")
                sym_out = pathlib.Path(td) / "sym_run"
                sym_out.mkdir()
                (sym_out / "fid_samples").symlink_to(
                    sym_target, target_is_directory=True
                )
                el_mod._prune_stale_fid_images(str(sym_out), {"0_0_0.png"})
                self.assertTrue(pool_png.is_file())

                # Unlistable (0o300) fid_samples directory must NOT raise before barrier!
                if os.name != "nt" and os.geteuid() != 0:
                    ro_out = pathlib.Path(td) / "writeonly_run"
                    ro_fid = ro_out / "fid_samples"
                    ro_fid.mkdir(parents=True)
                    (ro_fid / "0_0_5.png").write_bytes(b"x")
                    ro_fid.chmod(0o300)
                    try:
                        el_mod._prune_stale_fid_images(str(ro_out), {"0_0_0.png"})
                    finally:
                        ro_fid.chmod(0o700)

    @unittest.skipUnless(
        _HAS_SUBMITIT and _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires submitit, torchvision, Pillow, and torchmetrics",
    )
    def test_submitit_init_url_spaces_and_pythonpath_injection(self) -> None:
        with (
            _scoped_image_env(),
            tempfile.TemporaryDirectory(prefix="fm shared dir ") as td,
        ):
            sub_mod = importlib.import_module("submitit_train")
            url = sub_mod.get_init_url(td)
            self.assertTrue(url.startswith("file://"))
            self.assertNotIn("%20", url)
            # Live PyTorch FileStore rendezvous succeeds immediately on directory with spaces!
            dist.init_process_group(
                backend="gloo",
                init_method=url,
                rank=0,
                world_size=1,
                timeout=timedelta(seconds=5),
            )
            dist.destroy_process_group()

            # Explicitly reject '?' and '#' in --shared_dir on POSIX
            if os.name != "nt":
                for bad_ch in ("?", "#"):
                    bad_dir = pathlib.Path(td) / f"dir{bad_ch}x"
                    bad_dir.mkdir(parents=True, exist_ok=True)
                    with self.assertRaisesRegex(ValueError, "file:// rendezvous"):
                        sub_mod.get_init_url(str(bad_dir))

            # main() prepends examples/image/ to PYTHONPATH before executor.submit(trainer)
            captured_pp: List[str] = []

            class _FakeExec:
                def __init__(self, **_kw: Any) -> None:
                    pass

                def update_parameters(self, **_kw: Any) -> None:
                    pass

                def submit(self, _trainer: Any) -> Any:
                    captured_pp.append(os.environ.get("PYTHONPATH", ""))
                    return SimpleNamespace(job_id="123")

            fake_args = argparse.Namespace(
                shared_dir=td,
                job_dir="",
                partition="",
                constraint="",
                comment="",
                qos="",
                account="",
                exclude="",
                ngpus=1,
                nodes=1,
                timeout=10,
                output_dir="./output_dir",
            )
            orig_pp = os.environ.get("PYTHONPATH")
            try:
                with (
                    patch.object(sub_mod, "parse_args", return_value=fake_args),
                    patch.object(sub_mod.submitit, "AutoExecutor", _FakeExec),
                    patch.dict(os.environ, {"PYTHONPATH": ""}, clear=False),
                ):
                    sub_mod.main()
            finally:
                if orig_pp is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = orig_pp
            self.assertEqual(len(captured_pp), 1)
            self.assertIn(
                str(pathlib.Path(_IMAGE_DIR).resolve()),
                captured_pp[0].split(os.pathsep),
            )

    def test_discrete_unet_empty_batch(self) -> None:
        """PixelEmbedding and DiscreteUNetModel.forward handle empty B=0 batches cleanly."""
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(2)
            disc_mod = importlib.import_module("models.discrete_unet")
            pe = disc_mod.PixelEmbedding(n_tokens=16, hidden_size=32)
            for spatial in ((8,), (8, 8), (4, 4, 4)):
                pe_out = pe(torch.zeros((0, 3, *spatial), dtype=torch.long))
                self.assertEqual(tuple(pe_out.shape), (0, 96, *spatial))
                pe_out.sum().backward()
            # B > 0 stays bitwise identical to reshape(B, -1, *spatial)
            x_nonempty = torch.randint(0, 16, (2, 3, 8, 8))
            emb = pe.embedding_table(x_nonempty)
            ref = emb.movedim(-1, 2).reshape(2, -1, 8, 8)
            self.assertTrue(torch.equal(pe(x_nonempty), ref))
            # Verify real DiscreteUNetModel (including AttentionBlock in unet.py)
            # and shipped cifar10_discrete config handle B = 0 forward & backward.
            m_disc = disc_mod.DiscreteUNetModel(
                vocab_size=16,
                in_channels=1,
                out_channels=1,
                model_channels=32,
                num_res_blocks=1,
                attention_resolutions=(2,),
                channel_mult=(1, 2),
            )
            out0 = m_disc(
                torch.zeros((0, 1, 8, 8), dtype=torch.long), torch.zeros(0), {}
            )
            self.assertEqual(tuple(out0.shape), (0, 1, 8, 8, 16))
            out0.sum().backward()

            mc_mod = importlib.import_module("models.model_configs")
            c10_disc = mc_mod.instantiate_model(
                architecture="cifar10", is_discrete=True, use_ema=False
            )
            out_c10 = c10_disc(
                torch.zeros((0, 3, 32, 32), dtype=torch.long), torch.zeros(0), {}
            )
            self.assertEqual(tuple(out_c10.shape), (0, 3, 32, 32, 257))
            out_c10.sum().backward()

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, Pillow, and torchmetrics",
    )
    def test_edm_schedule_accepts_adams_solvers_across_cli_eval_and_notebook(
        self,
    ) -> None:
        with _scoped_image_env():
            ap_mod = importlib.import_module("train_arg_parser")
            el_mod = importlib.import_module("training.eval_loop")
            parser = ap_mod.get_args_parser()

            nb = json.loads(
                (
                    _REPO_ROOT / "examples" / "image" / "load_model_checkpoint.ipynb"
                ).read_text(encoding="utf-8")
            )
            sample_cell = "".join(
                [c for c in nb["cells"] if c["cell_type"] == "code"][2]["source"]
            )

            class _LinearVel(nn.Module):
                def forward(
                    self, x: torch.Tensor, t: torch.Tensor, extra: Any = None
                ) -> torch.Tensor:
                    return -0.5 * x

            solver = el_mod._build_solver(
                el_mod.CFGScaledModel(_LinearVel()),
                torch.device("cpu"),
                argparse.Namespace(discrete_flow_matching=False),
            )
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0)
                for method in ("explicit_adams", "implicit_adams", "fixed_adams"):
                    with self.subTest(method=method):
                        try:
                            parsed = parser.parse_args(
                                [
                                    "--class_drop_prob",
                                    "1.0",
                                    "--edm_schedule",
                                    "--ode_method",
                                    method,
                                    "--ode_options",
                                    '{"nfe": 10}',
                                ]
                            )
                        except SystemExit:
                            self.fail(f"--edm_schedule rejected for {method}")
                        self.assertTrue(parsed.edm_schedule)
                        out = el_mod._sample_batch(
                            solver=solver,
                            sample_shape=torch.Size((2, 3, 4, 4)),
                            labels=torch.zeros(2, dtype=torch.long),
                            device=torch.device("cpu"),
                            args=argparse.Namespace(
                                discrete_flow_matching=False,
                                edm_schedule=True,
                                ode_method=method,
                                ode_options={"nfe": 10},
                                cfg_scale=0.0,
                                class_drop_prob=1.0,
                            ),
                        )
                        self.assertEqual(tuple(out.shape), (2, 3, 4, 4))
                        self.assertTrue(bool(torch.isfinite(out).all()))
                        nb_ns: Dict[str, Any] = {
                            "torch": torch,
                            "is_discrete": False,
                            "batch_size": 2,
                            "sample_resolution": 4,
                            "device": torch.device("cpu"),
                            "model": _LinearVel(),
                            "CFGScaledModel": el_mod.CFGScaledModel,
                            "ODESolver": importlib.import_module(
                                "flow_matching.solver.ode_solver"
                            ).ODESolver,
                            "validate_edm_options": importlib.import_module(
                                "training.edm_time_discretization"
                            ).validate_edm_options,
                            "get_time_discretization": importlib.import_module(
                                "training.edm_time_discretization"
                            ).get_time_discretization,
                            "args_dict": {
                                "dataset": "cifar10",
                                "class_drop_prob": 1.0,
                                "cfg_scale": 0.0,
                                "edm_schedule": True,
                                "ode_method": method,
                                "ode_options": {"nfe": 10},
                            },
                        }
                        exec(sample_cell, nb_ns)
                        nb_out = nb_ns["synthetic_samples"]
                        self.assertEqual(tuple(nb_out.shape), (2, 3, 4, 4))
                        self.assertTrue(bool(torch.isfinite(nb_out).all()))


if __name__ == "__main__":
    unittest.main()
