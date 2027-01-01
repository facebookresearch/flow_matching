# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import atexit
import faulthandler
import importlib
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import time
import unittest
import warnings
from collections import OrderedDict
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

if __package__:
    from ._example_test_utils import (
        IMAGE_DIR as _IMAGE_DIR,
        scoped_image_env as _scoped_image_env,
    )
else:
    from _example_test_utils import (  # type: ignore[import-not-found,no-redef]
        IMAGE_DIR as _IMAGE_DIR,
        scoped_image_env as _scoped_image_env,
    )

_HAS_TORCHVISION = importlib.util.find_spec("torchvision") is not None
_HAS_PIL = importlib.util.find_spec("PIL") is not None
_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _mark_gloo_worker_teardown(work_dir: str, rank: int) -> None:
    # Runs only when the worker reaches interpreter teardown, which os._exit(0) skips.
    (pathlib.Path(work_dir) / f"teardown_{rank}").write_text("1", encoding="utf-8")


def _init_gloo_loopback_worker(rank: int, world_size: int, work_dir: str) -> None:
    # Print Python stacks of all threads on stderr if a native signal (e.g. SIGABRT) fires.
    faulthandler.enable(all_threads=True)
    atexit.register(_mark_gloo_worker_teardown, work_dir, rank)
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    ready = pathlib.Path(work_dir) / f"ready_{rank}"
    ready.write_text("1", encoding="utf-8")
    deadline = time.monotonic() + 60.0
    while not all(
        (pathlib.Path(work_dir) / f"ready_{r}").exists() for r in range(world_size)
    ):
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Gloo worker startup")
        time.sleep(0.02)
    # A FileStore in the per-spawn work dir needs no port, so no other process
    # can take the rendezvous address between choosing it and binding it.
    dist.init_process_group(
        "gloo",
        init_method=f"file://{pathlib.Path(work_dir) / 'gloo_store'}",
        rank=rank,
        world_size=world_size,
    )


def _exit_gloo_worker_cleanly() -> None:
    """Exit a Gloo worker right after destroy_process_group() so that interpreter
    teardown, where CI aborts (SIGABRT) were seen, cannot fail a worker that has
    already reported its result.

    Only called on the normal completion path (never after an exception) so worker
    failures still propagate through torch.multiprocessing.spawn normally.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _gloo_probe_worker(rank: int, work_dir: str, should_raise: bool) -> None:
    _init_gloo_loopback_worker(rank, 1, work_dir)
    try:
        if should_raise:
            raise ValueError("expected-worker-failure-probe")
        (pathlib.Path(work_dir) / f"rank_{rank}.json").write_text(
            json.dumps("ok"), encoding="utf-8"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    _exit_gloo_worker_cleanly()


def _run_gloo_workers(
    worker_fn: Any, nprocs: int, work_dir: str, extra_args: tuple = ()
) -> Dict[str, Any]:
    ctx = mp.start_processes(
        worker_fn,
        args=(work_dir, *extra_args),
        nprocs=nprocs,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 180.0
    try:
        while not ctx.join(timeout=1.0):
            if time.monotonic() > deadline:
                for p in ctx.processes:
                    p.terminate()
                for p in ctx.processes:
                    p.join(timeout=5.0)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=5.0)
                raise TimeoutError(f"Gloo worker {worker_fn.__name__} timed out")
    finally:
        for err_path in getattr(ctx, "error_files", ()):
            try:
                os.unlink(err_path)
            except FileNotFoundError:
                pass
    teardown = sorted(p.name for p in pathlib.Path(work_dir).glob("teardown_*"))
    if teardown:
        raise AssertionError(
            f"Gloo worker {worker_fn.__name__} reached interpreter teardown "
            f"instead of os._exit(0): {teardown}"
        )
    return {
        str(rk): json.loads(
            (pathlib.Path(work_dir) / f"rank_{rk}.json").read_text(encoding="utf-8")
        )
        for rk in range(nprocs)
    }


def _cifar_ddp_download_worker(rank: int, work_dir: str) -> None:
    _init_gloo_loopback_worker(rank, 2, work_dir)
    try:
        sys.path.insert(0, _IMAGE_DIR)
        train_mod = importlib.import_module("train")
        seen_downloads: List[bool] = []

        def _fake_cifar(root, train=True, download=False, transform=None):
            seen_downloads.append(bool(download))
            return [torch.zeros(3, 4, 4)]

        args = argparse.Namespace(dataset="cifar10", data_path="/tmp/fake_cifar_r4")
        with patch.object(train_mod.datasets, "CIFAR10", side_effect=_fake_cifar):
            train_mod._build_dataset(args)
        (pathlib.Path(work_dir) / f"rank_{rank}.json").write_text(
            json.dumps(seen_downloads), encoding="utf-8"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    _exit_gloo_worker_cleanly()


def _cifar_ddp_error_worker(rank: int, work_dir: str) -> None:
    _init_gloo_loopback_worker(rank, 2, work_dir)
    try:
        sys.path.insert(0, _IMAGE_DIR)
        train_mod = importlib.import_module("train")

        def _failing_cifar(root, train=True, download=False, transform=None):
            if download:
                raise OSError("disk full")
            return [torch.zeros(3, 4, 4)]

        args = argparse.Namespace(dataset="cifar10", data_path="/tmp/fake_cifar_err")
        err_str = ""
        try:
            with patch.object(
                train_mod.datasets, "CIFAR10", side_effect=_failing_cifar
            ):
                train_mod._build_dataset(args)
        except RuntimeError as exc:
            err_str = str(exc)
        (pathlib.Path(work_dir) / f"rank_{rank}.json").write_text(
            json.dumps(err_str), encoding="utf-8"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    _exit_gloo_worker_cleanly()


def _cifar_ddp_multinode_cold_worker(rank: int, work_dir: str) -> None:
    _init_gloo_loopback_worker(rank, 3, work_dir)
    try:
        sys.path.insert(0, _IMAGE_DIR)
        train_mod = importlib.import_module("train")
        host_name = "hostA" if rank == 0 else "hostB"
        marker = pathlib.Path(work_dir) / "hostB_ready"
        seen_downloads: List[bool] = []

        def _local_cifar(root, train=True, download=False, transform=None):
            seen_downloads.append(bool(download))
            if host_name == "hostB" and not download and not marker.exists():
                raise RuntimeError("Dataset not found.")
            if host_name == "hostB" and download:
                marker.write_text("ok", encoding="utf-8")
            return [torch.zeros(3, 4, 4)]

        args = argparse.Namespace(dataset="cifar10", data_path="/tmp/fake_cifar_mn")
        with (
            patch.object(train_mod, "_get_host_id", return_value=host_name),
            patch.object(train_mod.datasets, "CIFAR10", side_effect=_local_cifar),
        ):
            train_mod._build_dataset(args)
        (pathlib.Path(work_dir) / f"rank_{rank}.json").write_text(
            json.dumps(seen_downloads), encoding="utf-8"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    _exit_gloo_worker_cleanly()


def _cifar_ddp_probe_and_reopen_err_worker(rank: int, work_dir: str, mode: str) -> None:
    _init_gloo_loopback_worker(rank, 3, work_dir)
    try:
        sys.path.insert(0, _IMAGE_DIR)
        train_mod = importlib.import_module("train")
        host_name = "hostA" if rank == 0 else "hostB"
        calls = [0]

        def _fake_cifar(root, train=True, download=False, transform=None):
            calls[0] += 1
            if mode == "probe_perm" and rank == 1 and not download:
                raise PermissionError("unreadable local cache")
            if mode == "reopen_err" and host_name == "hostB":
                if not download and calls[0] == 1:
                    raise RuntimeError("Dataset not found.")
                if not download and rank == 2:
                    raise OSError("reopen failed on rank 2")
            return [torch.zeros(3, 4, 4)]

        args = argparse.Namespace(dataset="cifar10", data_path="/tmp/fake_cifar_pr")
        err_str = ""
        try:
            with (
                patch.object(train_mod, "_get_host_id", return_value=host_name),
                patch.object(train_mod.datasets, "CIFAR10", side_effect=_fake_cifar),
            ):
                train_mod._build_dataset(args)
        except RuntimeError as exc:
            err_str = str(exc)
        (pathlib.Path(work_dir) / f"rank_{rank}.json").write_text(
            json.dumps(err_str), encoding="utf-8"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    _exit_gloo_worker_cleanly()


class TestImageReliabilityAndModels(unittest.TestCase):
    def test_ema_py21_assign_inference_swap_child_hook_and_meta_rollback(self) -> None:
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            ema_mod = importlib.import_module("models.ema")
            unet_mod = importlib.import_module("models.unet")

            # 1) PyTorch 2.1/2.2 compatibility: torch.__future__ lacking
            # get_swap_module_params_on_conversion must not raise AttributeError in ema.py.
            ema_py21 = ema_mod.EMA(nn.Linear(2, 2))
            sd_py21 = {k: v.clone() for k, v in ema_py21.state_dict().items()}
            with (
                patch.object(torch, "__future__", type("_Torch21Future", (), {})()),
                patch.object(nn.Module, "load_state_dict", return_value=([], [])),
            ):
                ema_py21.load_state_dict(sd_py21, assign=True)

            # 2) assign=True inside torch.inference_mode() with swap=True preserves
            # attached optimizer parameter identity so subsequent opt.step() updates weights.
            if hasattr(torch, "__future__") and hasattr(
                torch.__future__, "get_swap_module_params_on_conversion"
            ):
                prev_swap = torch.__future__.get_swap_module_params_on_conversion()
                torch.__future__.set_swap_module_params_on_conversion(True)
                try:
                    ema_opt = ema_mod.EMA(nn.Linear(2, 1, bias=False))
                    opt = torch.optim.SGD(ema_opt.model.parameters(), lr=1.0)
                    orig_param = opt.param_groups[0]["params"][0]
                    sd_opt = {
                        "num_updates": torch.tensor(0),
                        "model.weight": torch.tensor([[10.0, 10.0]]),
                        "shadow_params.0": torch.tensor([[2.0, 2.0]]),
                    }
                    with torch.inference_mode():
                        ema_opt.load_state_dict(
                            {k: v.clone() for k, v in sd_opt.items()}, assign=True
                        )
                    self.assertIs(ema_opt.model.weight, orig_param)
                    self.assertFalse(ema_opt.model.weight.is_inference())
                    ema_opt.train()
                    opt.zero_grad()
                    ema_opt(torch.ones(1, 2)).sum().backward()
                    opt.step()
                    torch.testing.assert_close(
                        ema_opt.model.weight.detach(),
                        torch.tensor([[9.0, 9.0]]),
                        rtol=0.0,
                        atol=1e-6,
                    )
                finally:
                    torch.__future__.set_swap_module_params_on_conversion(prev_swap)

            # 3) EMA.eval() with child pre-hook renaming a live parameter key must
            # preserve live weights in backup_params/state_dict/train() AND leave
            # caller's incoming tensor untouched under both assign=False and assign=True.
            for assign_flag in (False, True):
                with self.subTest(eval_child_hook_assign=assign_flag):
                    lin_c = nn.Linear(4, 4, bias=True)
                    child = nn.Sequential(lin_c)
                    with torch.no_grad():
                        lin_c.bias.zero_()

                    def _rename_bias(
                        _mod,
                        state_dict,
                        prefix,
                        _local_meta,
                        _strict,
                        _missing,
                        _unexpected,
                        _errors,
                    ):
                        old_k = f"{prefix}old_bias"
                        if old_k in state_dict:
                            state_dict[f"{prefix}0.bias"] = state_dict.pop(old_k)

                    child.register_load_state_dict_pre_hook(_rename_bias)
                    ema_ev = ema_mod.EMA(child).eval()
                    sd_ev = {k: v.clone() for k, v in ema_ev.state_dict().items()}
                    live_bias_in = torch.full_like(lin_c.bias, 0.375)
                    sd_ev.pop("model.0.bias")
                    sd_ev["model.old_bias"] = live_bias_in
                    sd_ev["shadow_params.1"] = torch.full_like(lin_c.bias, 0.125)

                    ema_ev.load_state_dict(sd_ev, strict=True, assign=assign_flag)
                    # Eval mode serves shadow (0.125); state_dict and train() restore live (0.375).
                    self.assertTrue(
                        torch.equal(lin_c.bias.detach(), torch.full((4,), 0.125))
                    )
                    self.assertTrue(
                        torch.equal(
                            ema_ev.state_dict()["model.0.bias"],
                            torch.full((4,), 0.375),
                        )
                    )
                    self.assertTrue(torch.equal(live_bias_in, torch.full((4,), 0.375)))
                    ema_ev.train()
                    self.assertTrue(
                        torch.equal(lin_c.bias.detach(), torch.full((4,), 0.375))
                    )

            # 3b) Partial strict=False load with child pre-hook and missing live weight preserves backup_params[0].
            lin_p = nn.Linear(4, 4, bias=True)
            with torch.no_grad():
                lin_p.weight.fill_(7.0)
                lin_p.bias.zero_()
            child_p = nn.Sequential(lin_p)
            child_p.register_load_state_dict_pre_hook(
                lambda _m, sd, pfx, *_r: (
                    sd.__setitem__(f"{pfx}0.bias", sd.pop(f"{pfx}old_bias"))
                    if f"{pfx}old_bias" in sd
                    else None
                )
            )
            ema_part = ema_mod.EMA(child_p).eval()
            sd_part = {k: v.clone() for k, v in ema_part.state_dict().items()}
            sd_part.pop("model.0.weight")
            sd_part.pop("model.0.bias")
            sd_part["model.old_bias"] = torch.full((4,), 0.625)
            ema_part.load_state_dict(sd_part, strict=False, assign=False)
            ema_part.train()
            self.assertTrue(torch.equal(lin_p.weight.detach(), torch.full((4, 4), 7.0)))
            self.assertTrue(torch.equal(lin_p.bias.detach(), torch.full((4,), 0.625)))

            # 3c) EMA-level self pre-hook renaming live key & shadow key in eval() mode
            # leaves caller tensor intact under assign=True and activates migrated shadow.
            lin_s = nn.Linear(4, 4, bias=True)
            with torch.no_grad():
                lin_s.bias.fill_(0.25)
            ema_self = ema_mod.EMA(nn.Sequential(lin_s)).eval()

            def _ema_self_hook(_m, sd, pfx, *_r):
                if f"{pfx}legacy_bias" in sd:
                    sd[f"{pfx}model.0.bias"] = sd.pop(f"{pfx}legacy_bias")
                if f"{pfx}legacy_shadow_1" in sd:
                    sd[f"{pfx}shadow_params.1"] = sd.pop(f"{pfx}legacy_shadow_1")

            ema_self.register_load_state_dict_pre_hook(_ema_self_hook)
            sd_self = {k: v.clone() for k, v in ema_self.state_dict().items()}
            caller_live = torch.full((4,), 9.0)
            sd_self.pop("model.0.bias")
            sd_self.pop("shadow_params.1")
            sd_self["legacy_bias"] = caller_live
            sd_self["legacy_shadow_1"] = torch.full((4,), 0.125)
            ema_self.load_state_dict(sd_self, strict=True, assign=True)
            self.assertTrue(torch.equal(caller_live, torch.full((4,), 9.0)))
            self.assertTrue(torch.equal(lin_s.bias.detach(), torch.full((4,), 0.125)))
            ema_self.train()
            self.assertTrue(torch.equal(lin_s.bias.detach(), torch.full((4,), 9.0)))

            # 3d) EMA.eval() with omitted bias + model pre-hook + child post-hook waiving missing bias
            # preserves live backup bias (0.375) instead of silently replacing it with eval shadow (0.125).
            for assign_w in (False, True):
                with self.subTest(eval_posthook_waiver_assign=assign_w):
                    lin_w = nn.Linear(4, 4, bias=True)
                    with torch.no_grad():
                        lin_w.bias.fill_(0.375)
                    seq_w = nn.Sequential(lin_w)
                    seq_w.register_load_state_dict_pre_hook(
                        lambda _m, sd, pfx, *_r: (
                            sd.__setitem__(f"{pfx}0.weight", sd.pop(f"{pfx}old_weight"))
                            if f"{pfx}old_weight" in sd
                            else None
                        )
                    )
                    lin_w.register_load_state_dict_post_hook(
                        lambda _m, incompat: (
                            incompat.missing_keys.remove("model.0.bias")
                            if "model.0.bias" in incompat.missing_keys
                            else None
                        )
                    )
                    ema_w = ema_mod.EMA(seq_w)
                    with torch.no_grad():
                        ema_w.shadow_params[1].fill_(0.125)
                    ema_w.eval()
                    sd_w = {k: v.clone() for k, v in ema_w.state_dict().items()}
                    sd_w.pop("model.0.bias")
                    sd_w["model.old_weight"] = sd_w.pop("model.0.weight")
                    ema_w.load_state_dict(sd_w, strict=True, assign=assign_w)
                    self.assertTrue(
                        torch.equal(
                            ema_w.state_dict()["model.0.bias"],
                            torch.full((4,), 0.375),
                        )
                    )
                    ema_w.train()
                    self.assertTrue(
                        torch.equal(lin_w.bias.detach(), torch.full((4,), 0.375))
                    )

            # 3e) Side-effecting pre-hook (add_(1) + local_metadata['version']) runs EXACTLY ONCE
            # (never replayed) in both train() and eval(), and pre-hook pop(key, None) preserves
            # live backup 0.375 in EMA.eval().
            for mode_eval in (False, True):
                lin_once = nn.Linear(3, 4)
                seen_versions: List[Any] = []

                def _inc_hook(_m, sd, pfx, local_meta, *_r):
                    seen_versions.append(local_meta["version"])
                    sd[f"{pfx}bias"].add_(1.0)

                lin_once.register_load_state_dict_pre_hook(_inc_hook)
                ema_once = ema_mod.EMA(lin_once)
                if mode_eval:
                    ema_once.eval()
                sd_once = OrderedDict(
                    (k, v.clone()) for k, v in ema_once.state_dict().items()
                )
                sd_once["model.bias"].zero_()
                sd_once._metadata = {"": {"version": 1}, "model": {"version": 1}}  # type: ignore[attr-defined]
                ema_once.load_state_dict(sd_once, strict=True)
                self.assertEqual(seen_versions, [1])
                if mode_eval:
                    ema_once.train()
                self.assertTrue(torch.equal(lin_once.bias.detach(), torch.ones(4)))

            lin_drop = nn.Linear(4, 4, bias=True)
            with torch.no_grad():
                lin_drop.bias.fill_(0.375)
            lin_drop.register_load_state_dict_pre_hook(
                lambda _m, sd, pfx, *_r: sd.pop(f"{pfx}bias", None)
            )
            ema_drop = ema_mod.EMA(lin_drop)
            with torch.no_grad():
                ema_drop.shadow_params[1].fill_(0.125)
            ema_drop.eval()
            sd_drop = {k: v.clone() for k, v in ema_drop.state_dict().items()}
            sd_drop["model.bias"] = torch.full((4,), 0.9)
            ema_drop.load_state_dict(sd_drop, strict=False)
            ema_drop.train()
            self.assertTrue(
                torch.equal(lin_drop.bias.detach(), torch.full((4,), 0.375))
            )

            # 3f) EMA constructed INSIDE torch.inference_mode() with child pre-hook in eval()
            # updates backup_params on in-place assign=False load (restores 2.0, not stale 0.375).
            with torch.inference_mode():
                ema_inf_c = ema_mod.EMA(nn.Linear(3, 4))
                ema_inf_c.model.bias.fill_(0.375)
                ema_inf_c.shadow_params[1].fill_(-0.125)
                ema_inf_c.eval()
                sd_ic = {k: v.clone() for k, v in ema_inf_c.state_dict().items()}
                sd_ic["model.bias"].fill_(2.0)
                sd_ic["shadow_params.1"].fill_(-0.5)
                ema_inf_c.model.register_load_state_dict_pre_hook(lambda *_a: None)
                ema_inf_c.load_state_dict(sd_ic, strict=True, assign=False)
                self.assertTrue(
                    torch.equal(ema_inf_c.model.bias.detach(), torch.full((4,), -0.5))
                )
                ema_inf_c.train()
                self.assertTrue(
                    torch.equal(ema_inf_c.model.bias.detach(), torch.full((4,), 2.0))
                )
            self.assertEqual(len(ema_inf_c.model._load_state_dict_pre_hooks), 1)

            # 3g) Disjoint weight & bias backed by slices of one flat storage (shared _version):
            # migrating weight while omitting bias (strict=False) in eval() keeps live bias 0.375!
            flat_buf = torch.zeros(16)
            lin_flat = nn.Linear(3, 4, bias=True)
            with torch.no_grad():
                flat_buf[12:16].fill_(0.375)
            lin_flat.weight = nn.Parameter(flat_buf[:12].view(4, 3))
            lin_flat.bias = nn.Parameter(flat_buf[12:16])
            lin_flat.register_load_state_dict_pre_hook(
                lambda _m, sd, pfx, *_r: (
                    sd.__setitem__(f"{pfx}weight", sd.pop(f"{pfx}old_weight"))
                    if f"{pfx}old_weight" in sd
                    else None
                )
            )
            ema_flat = ema_mod.EMA(lin_flat)
            with torch.no_grad():
                ema_flat.shadow_params[1].fill_(0.125)
            ema_flat.eval()
            sd_flat = {k: v.clone() for k, v in ema_flat.state_dict().items()}
            sd_flat.pop("model.bias")
            sd_flat["model.old_weight"] = torch.ones_like(sd_flat.pop("model.weight"))
            ema_flat.load_state_dict(sd_flat, strict=False, assign=False)
            ema_flat.train()
            self.assertTrue(
                torch.equal(lin_flat.bias.detach(), torch.full((4,), 0.375))
            )

            # 3h) Parent-mediated nn.Sequential(EMA(...)) load whose child pre-hook raises
            # RuntimeError cleans up ALL temporary observers and stays 100% pickleable!
            import pickle

            ema_w_raise = ema_mod.EMA(nn.Linear(3, 4))
            w_ema = nn.Sequential(ema_w_raise)

            def _ema_child_boom(*_a: Any) -> None:
                raise RuntimeError("ema child boom")

            h_eb = ema_w_raise.model.register_load_state_dict_pre_hook(_ema_child_boom)
            with self.assertRaisesRegex(RuntimeError, "ema child boom"):
                w_ema.load_state_dict(
                    {k: v.clone() for k, v in w_ema.state_dict().items()}
                )
            h_eb.remove()
            self.assertEqual(len(ema_w_raise.model._load_state_dict_pre_hooks), 0)
            self.assertEqual(
                len(ema_w_raise.shadow_params._load_state_dict_pre_hooks), 0
            )
            self.assertFalse(hasattr(ema_w_raise, "_temp_obs_handles"))
            self.assertGreater(len(pickle.dumps(w_ema)), 0)

            # 3i) Scalar parameter accepting legacy 1-element vector tensor([0.75]) via
            # child pre-hook in EMA.eval() restores 0.75 (not stale 0.375), AND replacing
            # a tracked child submodule inside a pre-hook fails closed explicitly!
            class _ScalarMod(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.scale = nn.Parameter(torch.tensor(0.375))

            sc_mod = _ScalarMod()
            sc_mod.register_load_state_dict_pre_hook(
                lambda _m, sd, pfx, *_r: (
                    sd.__setitem__(f"{pfx}scale", sd.pop(f"{pfx}old_scale"))
                    if f"{pfx}old_scale" in sd
                    else None
                )
            )
            ema_sc = ema_mod.EMA(sc_mod)
            with torch.no_grad():
                ema_sc.shadow_params[0].fill_(0.25)
            ema_sc.eval()
            sd_sc = {k: v.clone() for k, v in ema_sc.state_dict().items()}
            sd_sc.pop("model.scale")
            sd_sc["model.old_scale"] = torch.tensor([0.75])
            ema_sc.load_state_dict(sd_sc, strict=True)
            self.assertAlmostEqual(
                float(ema_sc.state_dict()["model.scale"].item()), 0.75, places=6
            )
            ema_sc.train()
            self.assertAlmostEqual(float(sc_mod.scale.item()), 0.75, places=6)

            seq_repl = nn.Sequential(nn.Linear(3, 4))

            def _replace_child(mod, sd, pfx, *_r):
                mod[0] = nn.Linear(3, 4)

            seq_repl.register_load_state_dict_pre_hook(_replace_child)
            ema_repl = ema_mod.EMA(seq_repl).eval()
            with self.assertRaisesRegex(RuntimeError, "replacing child submodule"):
                ema_repl.load_state_dict(
                    {k: v.clone() for k, v in ema_repl.state_dict().items()},
                    strict=True,
                )

            # 3j) Root EMA pre-hook calling list(module.named_children()) does not
            # prematurely disarm observers (eval bias=-0.5, train() restores 2.0)!
            ema_nc = ema_mod.EMA(nn.Linear(3, 4))
            with torch.no_grad():
                ema_nc.model.bias.fill_(0.375)
                ema_nc.shadow_params[1].fill_(-0.125)
            ema_nc.eval()
            sd_nc = {k: v.clone() for k, v in ema_nc.state_dict().items()}
            sd_nc["model.bias"].fill_(2.0)
            sd_nc["shadow_params.1"].fill_(-0.5)
            ema_nc.register_load_state_dict_pre_hook(
                lambda mod, *_r: list(mod.named_children())
            )
            ema_nc.load_state_dict(sd_nc, strict=True)
            self.assertTrue(
                torch.equal(ema_nc.model.bias.detach(), torch.full((4,), -0.5))
            )
            ema_nc.train()
            self.assertTrue(
                torch.equal(ema_nc.model.bias.detach(), torch.full((4,), 2.0))
            )

            # 4) Rejected swap+assign rollback on meta-device EMA restores meta device.
            if hasattr(torch, "__future__") and hasattr(
                torch.__future__, "get_swap_module_params_on_conversion"
            ):
                prev_swap2 = torch.__future__.get_swap_module_params_on_conversion()
                torch.__future__.set_swap_module_params_on_conversion(True)
                try:
                    kw = {
                        "in_channels": 3,
                        "model_channels": 32,
                        "out_channels": 3,
                        "num_res_blocks": 1,
                        "attention_resolutions": (),
                        "channel_mult": (1,),
                        "time_factor": 1000.0,
                    }
                    cpu_seq = nn.Sequential(
                        nn.Linear(4, 4, bias=False), unet_mod.UNetModel(**kw)
                    )
                    sd_real = {
                        k: v.clone()
                        for k, v in ema_mod.EMA(cpu_seq).state_dict().items()
                    }
                    sd_real.pop("model.1._time_factor")
                    sd_real["model.1.legacy_scale"] = torch.tensor(
                        1.0, dtype=torch.float64
                    )

                    def _migrate(_mod, state_dict, prefix, *_rest):
                        lk = f"{prefix}1.legacy_scale"
                        if lk in state_dict:
                            state_dict[f"{prefix}1._time_factor"] = state_dict.pop(lk)

                    with torch.device("meta"):
                        meta_conv = nn.Conv2d(3, 3, 3, bias=False).to(
                            memory_format=torch.channels_last
                        )
                        meta_seq = nn.Sequential(meta_conv, unet_mod.UNetModel(**kw))
                    orig_meta_stride = meta_conv.weight.stride()
                    cpu_seq = nn.Sequential(
                        nn.Conv2d(3, 3, 3, bias=False), unet_mod.UNetModel(**kw)
                    )
                    sd_real = {
                        k: v.clone()
                        for k, v in ema_mod.EMA(cpu_seq).state_dict().items()
                    }
                    sd_real.pop("model.1._time_factor")
                    sd_real["model.1.legacy_scale"] = torch.tensor(
                        1.0, dtype=torch.float64
                    )

                    meta_seq.register_load_state_dict_pre_hook(_migrate)
                    ema_meta = ema_mod.EMA(meta_seq)
                    with torch.inference_mode():
                        with self.assertRaisesRegex(ValueError, "time_factor"):
                            ema_meta.load_state_dict(sd_real, strict=True, assign=True)
                    self.assertEqual(meta_conv.weight.device.type, "meta")
                    self.assertEqual(meta_conv.weight.stride(), orig_meta_stride)
                    self.assertFalse(meta_conv.weight.is_inference())
                finally:
                    torch.__future__.set_swap_module_params_on_conversion(prev_swap2)

    def test_discrete_unet_defaults_dims_nn_update_ema_and_cfg_precision_mask(
        self,
    ) -> None:
        with _scoped_image_env(), torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            disc_mod = importlib.import_module("models.discrete_unet")
            nn_mod = importlib.import_module("models.nn")

            # 1) DiscreteUNetModel default args (model_channels=96) construct cleanly,
            # and dims=1 works without 4-D unpacking ValueError.
            m_default = disc_mod.DiscreteUNetModel(
                vocab_size=257,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
            )
            self.assertEqual(m_default.model_channels, 96)
            m_gray = disc_mod.DiscreteUNetModel(
                vocab_size=257,
                in_channels=1,
                out_channels=1,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
            )
            self.assertEqual(m_gray.model_channels, 128)
            self.assertEqual(
                tuple(m_gray.pixel_embedding.embedding_table.weight.shape), (257, 128)
            )
            m1d = disc_mod.DiscreteUNetModel(
                vocab_size=16,
                in_channels=3,
                model_channels=96,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                dims=1,
            )
            out1d = m1d(
                torch.randint(0, 16, (2, 3, 8)),
                torch.tensor([0.2, 0.8]),
                extra={},
            )
            self.assertEqual(tuple(out1d.shape), (2, 3, 8, 16))

            # 2) models/nn.py:update_ema runs entirely with autograd disabled (fails on parent 6a91fa8).
            from torch.utils._python_dispatch import TorchDispatchMode

            seen_grad_enabled: List[bool] = []

            class _GradSpyMode(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    seen_grad_enabled.append(torch.is_grad_enabled())
                    return func(*args, **(kwargs or {}))

            p_targ = nn.Parameter(torch.ones(4))
            p_src = nn.Parameter(torch.full((4,), 3.0))
            with _GradSpyMode():
                nn_mod.update_ema([p_targ], [p_src], rate=0.5)
            self.assertGreater(len(seen_grad_enabled), 0)
            self.assertTrue(all(not g for g in seen_grad_enabled))
            torch.testing.assert_close(
                p_targ.detach(), torch.full((4,), 2.0), rtol=0.0, atol=1e-6
            )

            # 3) CFGScaledModel excludes source-only MASK_TOKEN=256 from discrete posterior.
            if _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS:
                el_mod = importlib.import_module("training.eval_loop")
                _DiscBase: Any = disc_mod.DiscreteUNetModel

                class _MaskPeakedDiscrete(_DiscBase):
                    def __init__(self) -> None:
                        nn.Module.__init__(self)
                        self.vocab_size = 257
                        self.num_classes = None

                    def forward(self, x_t, t, extra):
                        logits = torch.zeros((*x_t.shape, 257), device=x_t.device)
                        logits[..., 256] = 50.0
                        logits[..., 42] = 12.0
                        return logits

                cfg_disc = el_mod.CFGScaledModel(_MaskPeakedDiscrete())
                probs = cfg_disc(
                    torch.full((2, 3, 4, 4), 256, dtype=torch.long),
                    torch.tensor([0.5, 0.5]),
                    cfg_scale=0.0,
                    label=torch.zeros(2, dtype=torch.long),
                )
                self.assertEqual(float(probs[..., 256].max().item()), 0.0)
                self.assertGreater(float(probs[..., 42].min().item()), 0.99)

                # 4) CFGScaledModel combines conditional & unconditional in float32 (no FP16 NaN).
                class _LargeFP16Vel(nn.Module):
                    num_classes = 10

                    def forward(self, x, t, extra=None):
                        # 20000.0 and 19984.0 are both exact in float16; (1+5)*20000
                        # overflows FP16 (max 65504) unless combined in float32.
                        val = 20000.0 if (extra and "label" in extra) else 19984.0
                        return torch.full_like(x, val, dtype=torch.float16)

                cfg_fp16 = el_mod.CFGScaledModel(_LargeFP16Vel())
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                res = cfg_fp16(
                    torch.zeros(2, 3, 4, 4, device=dev),
                    torch.tensor(0.5, device=dev),
                    cfg_scale=5.0,
                    label=torch.zeros(2, dtype=torch.long, device=dev),
                )
                self.assertTrue(bool(torch.isfinite(res).all()))
                torch.testing.assert_close(
                    res,
                    torch.full((2, 3, 4, 4), 20080.0, device=dev),
                    rtol=0.0,
                    atol=1e-3,
                )

    def test_distributed_submitit_local_slurm_single_task_and_ode_grad_guards(
        self,
    ) -> None:
        with _scoped_image_env():
            dm = importlib.import_module("training.distributed_mode")
            edm = importlib.import_module("training.edm_time_discretization")
            gs_mod = importlib.import_module("training.grad_scaler")

            # 1) submitit.LocalExecutor env vars initialize DDP cleanly.
            with (
                patch.dict(
                    os.environ,
                    {
                        "SUBMITIT_LOCAL_GLOBALID": "1",
                        "SUBMITIT_LOCAL_LOCALID": "1",
                        "SUBMITIT_LOCAL_NTASKS": "2",
                    },
                    clear=True,
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=2),
                patch.object(torch.cuda, "set_device"),
                patch.object(dist, "init_process_group"),
                patch.object(dist, "barrier"),
            ):
                ns_loc = argparse.Namespace(
                    device="cuda", dist_url="file:///tmp/init", world_size=1
                )
                self.assertTrue(dm.init_distributed_mode(ns_loc))
                self.assertTrue(ns_loc.distributed)
                self.assertEqual(
                    (ns_loc.rank, ns_loc.world_size, ns_loc.gpu), (1, 2, 1)
                )

            # 2) Single-task non-bash SLURM batch job without MASTER_ADDR stays local.
            with patch.dict(
                os.environ,
                {
                    "SLURM_PROCID": "0",
                    "SLURM_NTASKS": "1",
                    "SLURM_LOCALID": "0",
                    "SLURM_JOB_NAME": "my_train",
                },
                clear=True,
            ):
                ns_s1 = argparse.Namespace(
                    device="cpu", dist_url="env://", world_size=1
                )
                self.assertFalse(dm.init_distributed_mode(ns_s1))
                self.assertFalse(ns_s1.distributed)

            # 3) EDM & non-EDM ode_options and discrete_fm_steps validation + adaptive no-warning.
            with self.assertRaisesRegex(ValueError, "Unsupported key"):
                edm.validate_edm_options({"nfe": 5, "typo": 999})
            for bad_edm in (
                {"nfe": 5, "atol": None},
                {"nfe": 5, "rtol": None},
                {"nfe": 5, "atol": -1e-5},
                {"nfe": 5, "rtol": "bad"},
            ):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    edm.validate_edm_options(bad_edm)
            if _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS:
                el_mod = importlib.import_module("training.eval_loop")
                for bad_steps in (0, 1, -2, True):
                    with self.assertRaisesRegex(ValueError, "discrete_fm_steps"):
                        el_mod.validate_discrete_fm_steps(bad_steps)
                with self.assertRaisesRegex(ValueError, "mapping"):
                    el_mod.validate_ode_options(None)  # type: ignore[arg-type]
                for bad_opts in (
                    {"step_size": 0},
                    {"step_size": -0.1},
                    {"step_size": "abc"},
                    {"step_size": True},
                    {"atol": None},
                    {"rtol": None},
                    {"atol": -1e-5},
                    {"rtol": "bad"},
                ):
                    with self.assertRaisesRegex(ValueError, "positive finite"):
                        el_mod.validate_ode_options(bad_opts)

                class _ZeroVel(nn.Module):
                    num_classes = None

                    def forward(self, x, t, extra=None):
                        return torch.zeros_like(x)

                for adapt_method in ("dopri5", "scipy_solver"):
                    args_adapt = argparse.Namespace(
                        discrete_flow_matching=False,
                        edm_schedule=False,
                        ode_method=adapt_method,
                        ode_options={"step_size": 0.01},
                        cfg_scale=0.0,
                    )
                    solver_adapt = el_mod._build_solver(
                        el_mod.CFGScaledModel(_ZeroVel()),
                        torch.device("cpu"),
                        args_adapt,
                    )
                    with (
                        torch.random.fork_rng(devices=[]),
                        warnings.catch_warnings(record=True) as caught,
                    ):
                        torch.default_generator.manual_seed(0)
                        warnings.simplefilter("always", UserWarning)
                        el_mod._sample_batch(
                            solver_adapt,
                            torch.Size((2, 3, 4, 4)),
                            torch.zeros(2, dtype=torch.long),
                            torch.device("cpu"),
                            args_adapt,
                        )
                    self.assertEqual([str(w.message) for w in caught], [], adapt_method)

            # 4) Empty sparse COO gradient with norm_type=inf returns 0.0 (CPU & CUDA),
            # and CUDA bfloat16 finite & overflowing grads route cleanly in _check_rescaled_grads_finite.
            sp_devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for sp_dev in sp_devices:
                p_sp = nn.Parameter(torch.zeros(4, 4, device=sp_dev))
                p_sp.grad = torch.sparse_coo_tensor(
                    torch.empty((2, 0), dtype=torch.long, device=sp_dev),
                    torch.empty(0, dtype=torch.float32, device=sp_dev),
                    size=(4, 4),
                    device=sp_dev,
                )
                self.assertEqual(
                    float(gs_mod.get_grad_norm_([p_sp], norm_type=float("inf")).item()),
                    0.0,
                )
            # Empty complex64 sparse COO + dense float32 grad global inf norm returns exact 3.0.
            p_cplx = nn.Parameter(torch.zeros(4, 4, dtype=torch.complex64))
            p_cplx.grad = torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.long),
                torch.empty(0, dtype=torch.complex64),
                size=(4, 4),
            )
            p_dense = nn.Parameter(torch.zeros(2, dtype=torch.float32))
            p_dense.grad = torch.tensor([3.0, -1.0], dtype=torch.float32)
            self.assertEqual(
                float(
                    gs_mod.get_grad_norm_(
                        [p_cplx, p_dense], norm_type=float("inf")
                    ).item()
                ),
                3.0,
            )
            if torch.cuda.is_available():
                p_fp32 = nn.Parameter(torch.ones(4, device="cuda", dtype=torch.float32))
                p_bf = nn.Parameter(torch.ones(4, device="cuda", dtype=torch.bfloat16))
                opt_bf = torch.optim.SGD([p_fp32], lr=0.1)
                sc_bf = gs_mod.NativeScalerWithGradNormCount(
                    device="cuda", enabled=True
                )
                loss_bf = (p_fp32 * 2.0).sum()
                sc_bf(loss_bf, opt_bf, parameters=[p_fp32], update_grad=False)
                p_bf.grad = torch.ones_like(p_bf)
                sc_bf.finalize_step(
                    opt_bf, parameters=[p_fp32, p_bf], grad_scale_factor=2.0
                )
                self.assertFalse(sc_bf.last_step_skipped)

                # Overflowing bfloat16 grad skips the step cleanly.
                opt_bf.zero_grad()
                sc_bf2 = gs_mod.NativeScalerWithGradNormCount(
                    device="cuda", enabled=True
                )
                loss_bf2 = (p_fp32 * 2.0).sum()
                sc_bf2(loss_bf2, opt_bf, parameters=[p_fp32], update_grad=False)
                p_bf.grad = torch.full_like(p_bf, float("inf"))
                sc_bf2.finalize_step(
                    opt_bf, parameters=[p_fp32, p_bf], grad_scale_factor=2.0
                )
                self.assertTrue(sc_bf2.last_step_skipped)

            # 5) _build_eval_base_dataset handles stub datasets module without .vision.
            if _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS:
                train_mod = importlib.import_module("train")

                class _FakeDS:
                    transform = lambda self, x: x
                    transforms = object()
                    target_transform = None

                with patch.object(train_mod, "datasets", object()):
                    ev_ds = train_mod._build_eval_base_dataset(_FakeDS())
                    self.assertIsNotNone(ev_ds)

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, PIL, and torchmetrics",
    )
    def test_ddp_cifar10_rank0_download_and_train_run_wires_eval_transform(
        self,
    ) -> None:
        Image = importlib.import_module("PIL.Image")
        with tempfile.TemporaryDirectory() as td:
            # 1) 2-rank Gloo CIFAR-10 download coordinates via broadcast (only rank 0 downloads).
            dl_dir = pathlib.Path(td) / "dl"
            dl_dir.mkdir()
            seen = _run_gloo_workers(_cifar_ddp_download_worker, 2, str(dl_dir))
            self.assertEqual(seen["0"], [True])
            self.assertEqual(seen["1"], [False])

            # 1b) Rank-0 download failure propagates collectively to peers with zero barrier hang.
            err_dir = pathlib.Path(td) / "err"
            err_dir.mkdir()
            errs = _run_gloo_workers(_cifar_ddp_error_worker, 2, str(err_dir))
            self.assertIn("disk full", errs["0"])
            self.assertIn("disk full", errs["1"])

            # 1c) Multi-node cold cache: rank 0 (hostA), ranks 1 & 2 (hostB) -> only rank 1 downloads on hostB.
            mn_dir = pathlib.Path(td) / "mn"
            mn_dir.mkdir()
            mn_seen = _run_gloo_workers(
                _cifar_ddp_multinode_cold_worker, 3, str(mn_dir)
            )
            self.assertEqual(mn_seen["0"], [True])
            self.assertEqual(mn_seen["1"], [False, True])
            self.assertEqual(mn_seen["2"], [False, False])

            # 1d) Non-leader PermissionError probe & post-download reopen OSError propagate to ALL ranks.
            for mode, needle in (
                ("probe_perm", "unreadable local cache"),
                ("reopen_err", "reopen failed on rank 2"),
            ):
                with self.subTest(ddp_error_mode=mode):
                    p_dir = pathlib.Path(td) / f"mode_{mode}"
                    p_dir.mkdir()
                    p_errs = _run_gloo_workers(
                        _cifar_ddp_probe_and_reopen_err_worker,
                        3,
                        str(p_dir),
                        extra_args=(mode,),
                    )
                    for rk in ("0", "1", "2"):
                        self.assertIn(needle, p_errs[rk])

            # 2) train._run wires _build_eval_base_dataset into data_loader_eval passed to eval_model
            # (proving real ImageFolder images arriving at eval_model are never horizontally flipped).
            cls_dir = pathlib.Path(td) / "img_root" / "c0"
            cls_dir.mkdir(parents=True)
            asym = np.zeros((4, 4, 3), dtype=np.uint8)
            asym[:, 0, :] = 255
            for i in range(16):
                Image.fromarray(asym, "RGB").save(cls_dir / f"im_{i}.png")

            observed_left_col: List[float] = []
            np_state0 = np.random.get_state()
            all_cuda = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            try:
                with _scoped_image_env(), torch.random.fork_rng(devices=all_cuda):
                    torch.default_generator.manual_seed(0)
                    train_mod = importlib.import_module("train")
                    parser_mod = importlib.import_module("train_arg_parser")
                    args = parser_mod.get_args_parser().parse_args(
                        [
                            "--dataset",
                            "imagenet",
                            "--data_path",
                            str(pathlib.Path(td) / "img_root"),
                            "--output_dir",
                            "",
                            "--device",
                            "cpu",
                            "--batch_size",
                            "4",
                            "--num_workers",
                            "0",
                            "--eval_only",
                        ]
                    )
                    args.distributed = False

                    def _spy_eval(model, data_loader, device, epoch, fid_samples, args):
                        for imgs, _ in data_loader:
                            for im in imgs:
                                observed_left_col.append(float(im[0, 0, 0].item()))
                        return {"fid": 0.0}

                    with (
                        patch.object(
                            train_mod,
                            "instantiate_model",
                            return_value=nn.Conv2d(3, 3, 1),
                        ),
                        patch.object(train_mod, "eval_model", side_effect=_spy_eval),
                    ):
                        train_mod._run(args)
            finally:
                np.random.set_state(np_state0)

            self.assertEqual(len(observed_left_col), 16)
            self.assertTrue(all(v == 1.0 for v in observed_left_col))

    def test_gloo_worker_clean_exit_still_propagates_worker_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # torch.multiprocessing creates the per-worker error files in
            # tempfile.gettempdir(); point it at an empty directory to see leftovers.
            err_files = pathlib.Path(td) / "error_files"
            err_files.mkdir()
            ok_dir = pathlib.Path(td) / "ok"
            ok_dir.mkdir()
            with patch.object(tempfile, "tempdir", str(err_files)):
                # Fails by assertion if the worker reaches interpreter teardown.
                out = _run_gloo_workers(
                    _gloo_probe_worker, 1, str(ok_dir), extra_args=(False,)
                )
            self.assertEqual(out, {"0": "ok"})

            err_dir = pathlib.Path(td) / "err"
            err_dir.mkdir()
            with patch.object(tempfile, "tempdir", str(err_files)):
                try:
                    _run_gloo_workers(
                        _gloo_probe_worker, 1, str(err_dir), extra_args=(True,)
                    )
                except mp.ProcessRaisedException as exc:
                    raised = str(exc)
                except Exception as exc:
                    self.fail(f"worker exception did not propagate: {exc!r}")
                else:
                    self.fail("worker exception was swallowed")
            self.assertIn("expected-worker-failure-probe", raised)
            # A failing worker leaves through spawn's error path, not os._exit(0).
            self.assertTrue((err_dir / "teardown_0").exists())
            self.assertEqual(sorted(os.listdir(err_files)), [])


if __name__ == "__main__":
    unittest.main()
