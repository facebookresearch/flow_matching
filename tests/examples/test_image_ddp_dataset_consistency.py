# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import datetime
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
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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


def _write_class_pngs(root: pathlib.Path, count: int) -> None:
    Image = importlib.import_module("PIL.Image")
    cls_dir = root / "c0"
    cls_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    for i in range(count):
        Image.fromarray(img, "RGB").save(cls_dir / f"im_{i}.png")


def _imagenet_ddp_consistency_worker(
    rank: int,
    world_size: int,
    init_file: str,
    work_dir: str,
    scenarios: List[str],
) -> None:
    faulthandler.enable(all_threads=True)
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    out_file = pathlib.Path(work_dir) / f"rank_{rank}.json"
    results: Dict[str, Dict[str, Any]] = {}
    initialized = False
    try:
        sys.path.insert(0, _IMAGE_DIR)
        train_mod = importlib.import_module("train")
        parser = importlib.import_module("train_arg_parser").get_args_parser()

        (pathlib.Path(work_dir) / f"ready_{rank}").write_text("1", encoding="utf-8")
        deadline = time.monotonic() + 60.0
        while not all(
            (pathlib.Path(work_dir) / f"ready_{r}").exists() for r in range(world_size)
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for ImageNet DDP worker startup")
            time.sleep(0.02)

        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=10),
        )
        initialized = True

        class _ReachedModel(RuntimeError):
            pass

        orig_gather = dist.all_gather_object

        for scenario in scenarios:
            scen_root = pathlib.Path(work_dir) / scenario / f"rank_{rank}"
            scen_root.mkdir(parents=True, exist_ok=True)
            if scenario == "equal_valid":
                _write_class_pngs(scen_root, 4)
            elif scenario == "empty_class_on_rank1":
                if rank == 0:
                    _write_class_pngs(scen_root, 4)
                else:
                    (scen_root / "c0").mkdir(parents=True, exist_ok=True)
            elif scenario == "unequal_lengths_4_vs_1":
                _write_class_pngs(scen_root, 4 if rank == 0 else 1)
            elif scenario == "unequal_lengths_4_vs_9":
                _write_class_pngs(scen_root, 4 if rank == 0 else 9)

            args = parser.parse_args(
                [
                    "--dataset",
                    "imagenet",
                    "--data_path",
                    str(scen_root),
                    "--output_dir",
                    "",
                    "--device",
                    "cpu",
                    "--batch_size",
                    "2",
                    "--num_workers",
                    "0",
                ]
            )
            args.distributed = True
            args.world_size = world_size
            args.rank = rank
            args.gpu = rank

            rec: Dict[str, Any] = {
                "rank": rank,
                "reached_model": False,
                "error": None,
                "after_sum": None,
                "gathers": 0,
            }

            def _counting_gather(*a: Any, **kw: Any) -> Any:
                rec["gathers"] += 1
                return orig_gather(*a, **kw)

            def _stop_at_model(*_a: Any, **_kw: Any) -> Any:
                rec["reached_model"] = True
                raise _ReachedModel("model-sentinel")

            with (
                patch.object(dist, "all_gather_object", side_effect=_counting_gather),
                patch.object(
                    train_mod, "instantiate_model", side_effect=_stop_at_model
                ),
            ):
                try:
                    train_mod.main(args)
                except _ReachedModel:
                    pass
                except BaseException as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"

            t_sum = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
            rec["after_sum"] = int(t_sum.item())
            results[scenario] = rec
        dist.barrier()
    finally:
        out_file.write_text(json.dumps(results), encoding="utf-8")
        if initialized:
            dist.destroy_process_group()


class TestImageNetDDPDatasetConsistency(unittest.TestCase):
    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, PIL, and torchmetrics",
    )
    def test_imagenet_ddp_build_dataset_gathers_errors_and_rejects_mismatched_lengths(
        self,
    ) -> None:
        scenarios = [
            "equal_valid",
            "empty_class_on_rank1",
            "unequal_lengths_4_vs_1",
            "unequal_lengths_4_vs_9",
        ]
        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "gloo_init")
            ctx = mp.start_processes(
                _imagenet_ddp_consistency_worker,
                args=(2, init_file, td, scenarios),
                nprocs=2,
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
                        self.fail("2-rank ImageNet dataset consistency worker hung")
            finally:
                for err_path in getattr(ctx, "error_files", ()):
                    try:
                        os.unlink(err_path)
                    except FileNotFoundError:
                        pass

            per_rank = [
                json.loads((pathlib.Path(td) / f"rank_{rk}.json").read_text("utf-8"))
                for rk in (0, 1)
            ]
            for scenario in scenarios:
                with self.subTest(scenario=scenario):
                    recs = [per_rank[0][scenario], per_rank[1][scenario]]
                    # 1 gather in _raise_startup_error_on_all_ranks + 1 gather in _build_dataset.
                    self.assertEqual([r["gathers"] for r in recs], [2, 2], msg=recs)
                    self.assertEqual([r["after_sum"] for r in recs], [3, 3], msg=recs)
                    if scenario == "equal_valid":
                        self.assertEqual(
                            [r["reached_model"] for r in recs], [True, True], msg=recs
                        )
                        self.assertIsNone(recs[0]["error"], msg=recs)
                        self.assertIsNone(recs[1]["error"], msg=recs)
                    elif scenario == "empty_class_on_rank1":
                        self.assertEqual(
                            [r["reached_model"] for r in recs], [False, False], msg=recs
                        )
                        self.assertIn(
                            "Rank 1 failed to load ImageNet dataset",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError", str(recs[1]["error"]), msg=recs
                        )
                    elif scenario == "unequal_lengths_4_vs_1":
                        self.assertEqual(
                            [r["reached_model"] for r in recs], [False, False], msg=recs
                        )
                        for rk in (0, 1):
                            self.assertIn(
                                "different ImageNet dataset sizes: [4, 1]",
                                str(recs[rk]["error"]),
                                msg=recs,
                            )
                    else:
                        self.assertEqual(
                            [r["reached_model"] for r in recs], [False, False], msg=recs
                        )
                        for rk in (0, 1):
                            self.assertIn(
                                "different ImageNet dataset sizes: [4, 9]",
                                str(recs[rk]["error"]),
                                msg=recs,
                            )

    @unittest.skipUnless(
        _HAS_TORCHVISION and _HAS_PIL and _HAS_TORCHMETRICS,
        "Requires torchvision, PIL, and torchmetrics",
    )
    def test_imagenet_single_process_build_dataset_uses_no_collectives(self) -> None:
        with tempfile.TemporaryDirectory() as td, _scoped_image_env():
            root = pathlib.Path(td) / "img_root"
            _write_class_pngs(root, 4)
            train_mod = importlib.import_module("train")
            parser = importlib.import_module("train_arg_parser").get_args_parser()
            args = parser.parse_args(
                ["--dataset", "imagenet", "--data_path", str(root), "--device", "cpu"]
            )
            with patch.object(
                dist,
                "all_gather_object",
                side_effect=AssertionError("unexpected collective in single process"),
            ):
                ds = train_mod._build_dataset(args)
            self.assertEqual(len(ds), 4)


if __name__ == "__main__":
    unittest.main()
