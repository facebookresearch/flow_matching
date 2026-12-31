# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import gc
import importlib
import importlib.util
import io
import logging
import os
import pathlib
import sys
import tempfile
import types
import unittest
import warnings
from contextlib import contextmanager, redirect_stderr
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_IMAGE_DIR = str(_REPO_ROOT / "examples" / "image")
_TEXT_DIR = str(_REPO_ROOT / "examples" / "text")
_HAS_OMEGACONF = importlib.util.find_spec("omegaconf") is not None


@contextmanager
def _scoped_sys_path(directory: str, top_names):
    added = directory not in sys.path
    if added:
        sys.path.insert(0, directory)
    prefixes = tuple(f"{name}." for name in top_names)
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
        if added and directory in sys.path:
            sys.path.remove(directory)


class TestExamplesCLIAndLogging(unittest.TestCase):
    def test_image_arg_parser_validates_ode_options_and_numeric_bounds(self) -> None:
        with _scoped_sys_path(_IMAGE_DIR, ("models", "training", "train_arg_parser")):
            parser_mod = importlib.import_module("train_arg_parser")
            parser = parser_mod.get_args_parser()

            parsed = parser.parse_args(
                [
                    "--ode_options",
                    '{"step_size": 0.05, "atol": 1e-4}',
                    "--batch_size",
                    "16",
                    "--lr",
                    "3e-4",
                    "--optimizer_betas",
                    "0.9",
                    "0.99",
                    "--class_drop_prob",
                    "0.0",
                    "--time_factor",
                    "1000.0",
                ]
            )
            self.assertEqual(parsed.ode_options, {"step_size": 0.05, "atol": 1e-4})
            self.assertEqual(parsed.batch_size, 16)
            self.assertEqual(parsed.time_factor, 1000.0)
            self.assertEqual(parsed.cfg_scale, 0.2)

            # Discrete mode defaults cfg_scale to 0.0 and accepts >= 2 steps.
            parsed_disc = parser.parse_args(
                [
                    "--discrete_flow_matching",
                    "--discrete_fm_steps",
                    "2",
                    "--epochs",
                    "0",
                ]
            )
            self.assertEqual(parsed_disc.cfg_scale, 0.0)
            self.assertEqual(parsed_disc.discrete_fm_steps, 2)
            self.assertEqual(parsed_disc.epochs, 0)

            for bad_args in (
                ["--ode_options", "123"],
                ["--ode_options", '["a", "b"]'],
                ["--ode_options", '"text"'],
                ["--ode_options", "null"],
                ["--ode_options", "{not-json"],
                ["--ode_options", '{"step_size": NaN}'],
                ["--ode_options", '{"step_size": Infinity}'],
                ["--ode_options", '{"step_size": -Infinity}'],
                ["--batch_size", "0"],
                ["--batch_size", "-4"],
                ["--epochs", "-1"],
                ["--accum_iter", "0"],
                ["--discrete_fm_steps", "0"],
                ["--discrete_fm_steps", "1"],
                ["--discrete_flow_matching", "--cfg_scale", "0.2"],
                ["--fid_samples", "-1"],
                ["--world_size", "0"],
                ["--lr", "0"],
                ["--lr", "-1e-4"],
                ["--lr", "inf"],
                ["--lr", "nan"],
                ["--time_factor", "0"],
                ["--time_factor", "nan"],
                ["--optimizer_betas", "1.0", "0.95"],
                ["--optimizer_betas", "-0.1", "0.95"],
                ["--optimizer_betas", "nan", "0.95"],
                ["--class_drop_prob", "-0.1"],
                ["--class_drop_prob", "1.1"],
                ["--cfg_scale", "nan"],
                ["--sym", "-1.0"],
                ["--sym", "inf"],
            ):
                with (
                    self.subTest(bad_args=bad_args),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parser.parse_args(bad_args)

    def test_submitit_parse_args_shares_cfg_scale_defaults_and_cross_flag_validation(
        self,
    ) -> None:
        submitit_stub = types.ModuleType("submitit")
        prev_submitit = sys.modules.get("submitit")
        prev_argv = list(sys.argv)
        sys.modules["submitit"] = submitit_stub
        try:
            with _scoped_sys_path(
                _IMAGE_DIR,
                ("models", "training", "train_arg_parser", "train", "submitit_train"),
            ):
                parser_mod = importlib.import_module("train_arg_parser")
                train_stub = types.ModuleType("train")
                train_stub.get_args_parser = parser_mod.get_args_parser  # type: ignore[attr-defined]
                sys.modules["train"] = train_stub
                submitit_mod = importlib.import_module("submitit_train")

                sys.argv = ["submitit_train.py", "--dataset", "cifar10"]
                cont_args = submitit_mod.parse_args()
                self.assertEqual(cont_args.cfg_scale, 0.2)

                sys.argv = [
                    "submitit_train.py",
                    "--dataset",
                    "cifar10",
                    "--discrete_flow_matching",
                ]
                disc_args = submitit_mod.parse_args()
                self.assertEqual(disc_args.cfg_scale, 0.0)

                sys.argv = [
                    "submitit_train.py",
                    "--discrete_flow_matching",
                    "--cfg_scale",
                    "1.0",
                ]
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    submitit_mod.parse_args()
        finally:
            sys.argv[:] = prev_argv
            if prev_submitit is None:
                sys.modules.pop("submitit", None)
            else:
                sys.modules["submitit"] = prev_submitit

    def test_text_get_logger_closes_previous_file_handlers_without_fd_leak(
        self,
    ) -> None:
        wandb_stub = types.ModuleType("wandb")
        wandb_stub.util = SimpleNamespace(generate_id=lambda: "run1")  # type: ignore[attr-defined]
        wandb_stub.init = lambda **kwargs: None  # type: ignore[attr-defined]
        wandb_stub.finish = lambda exit_code=None: None  # type: ignore[attr-defined]

        prev_wandb = sys.modules.get("wandb")
        prev_oc = sys.modules.get("omegaconf")
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        sys.modules["wandb"] = wandb_stub
        if not _HAS_OMEGACONF:
            oc_stub = types.ModuleType("omegaconf")
            oc_stub.OmegaConf = SimpleNamespace(is_config=lambda obj: False)  # type: ignore[attr-defined]
            sys.modules["omegaconf"] = oc_stub

        try:
            with (
                _scoped_sys_path(_TEXT_DIR, ("utils",)),
                tempfile.TemporaryDirectory() as tmpdir,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always", ResourceWarning)
                log_mod = importlib.import_module("utils.logging")

                log1 = pathlib.Path(tmpdir) / "first.log"
                log2 = pathlib.Path(tmpdir) / "second.log"
                caller_log = pathlib.Path(tmpdir) / "caller.log"

                # Caller-owned root handlers (such as pytest --log-file mode='w') must
                # stay open, attached, and writable across get_logger and TrainLogger.finish.
                caller_fh = logging.FileHandler(caller_log, mode="w")
                caller_stream = io.StringIO()
                caller_sh = logging.StreamHandler(caller_stream)
                root_logger.addHandler(caller_fh)
                root_logger.addHandler(caller_sh)
                try:
                    logger1 = log_mod.get_logger(log_path=log1, rank=0)
                    first_fh = next(
                        h
                        for h in logger1.handlers
                        if isinstance(h, logging.FileHandler)
                        and pathlib.Path(h.baseFilename).resolve() == log1.resolve()
                    )
                    self.assertIsNotNone(first_fh.stream)
                    self.assertIn(caller_fh, root_logger.handlers)
                    self.assertIn(caller_sh, root_logger.handlers)

                    log_mod.get_logger(log_path=log2, rank=0)
                    log_mod.get_logger(log_path=log2, rank=0)
                    self.assertIsNone(first_fh.stream)
                    self.assertNotIn(first_fh, root_logger.handlers)
                    self.assertIn(caller_fh, root_logger.handlers)
                    self.assertIn(caller_sh, root_logger.handlers)
                    self.assertIsNotNone(caller_fh.stream)
                    # Repeated get_logger calls must replace both owned handlers (file + console),
                    # never accumulating extra StreamHandlers on the root logger.
                    own_handlers = [
                        h
                        for h in root_logger.handlers
                        if h not in prev_handlers and h not in (caller_fh, caller_sh)
                    ]
                    self.assertEqual(len(own_handlers), 2)

                    cfg_a = SimpleNamespace(
                        logging=SimpleNamespace(
                            log_file_name="a.log",
                            enable_wandb=False,
                            project="p",
                            group=None,
                            entity="e",
                        )
                    )
                    cfg_b = SimpleNamespace(
                        logging=SimpleNamespace(
                            log_file_name="b.log",
                            enable_wandb=False,
                            project="p",
                            group=None,
                            entity="e",
                        )
                    )
                    tl_a = log_mod.TrainLogger(log_dir=tmpdir, rank=0, cfg=cfg_a)
                    tl_a.finish()
                    tl_b = log_mod.TrainLogger(log_dir=tmpdir, rank=0, cfg=cfg_b)
                    tl_b.info("new run")
                    # Stale / repeated finish on tl_a must NOT touch tl_b's handlers.
                    tl_a.finish()
                    tl_b.info("last")
                    b_handlers = list(tl_b._owned_handlers)
                    self.assertEqual(len(b_handlers), 2)
                    tl_b.finish()
                    for bh in b_handlers:
                        self.assertNotIn(bh, root_logger.handlers)
                    b_fh = next(
                        bh for bh in b_handlers if isinstance(bh, logging.FileHandler)
                    )
                    self.assertIsNone(b_fh.stream)

                    b_text = (pathlib.Path(tmpdir) / "b.log").read_text(
                        encoding="utf-8"
                    )
                    self.assertIn("new run", b_text)
                    self.assertIn("last", b_text)

                    # Caller handlers must still be open and recording logs after finish().
                    self.assertIn(caller_fh, root_logger.handlers)
                    self.assertIn(caller_sh, root_logger.handlers)
                    self.assertIsNotNone(caller_fh.stream)
                    root_logger.warning("after-train-logger-finish")
                    caller_fh.flush()
                    self.assertIn(
                        "after-train-logger-finish",
                        caller_log.read_text(encoding="utf-8"),
                    )
                    self.assertIn("after-train-logger-finish", caller_stream.getvalue())
                finally:
                    root_logger.removeHandler(caller_fh)
                    root_logger.removeHandler(caller_sh)
                    caller_fh.close()
                    caller_sh.close()
                gc.collect()

                res_warnings = [
                    w for w in caught if issubclass(w.category, ResourceWarning)
                ]
                self.assertEqual(res_warnings, [])
        finally:
            for handler in list(root_logger.handlers):
                if handler not in prev_handlers:
                    handler.close()
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)
            if prev_wandb is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = prev_wandb
            if not _HAS_OMEGACONF:
                if prev_oc is None:
                    sys.modules.pop("omegaconf", None)
                else:
                    sys.modules["omegaconf"] = prev_oc

    def test_image_and_text_cli_help_defaults_fail_fast_and_ux_guards(self) -> None:
        import importlib.machinery
        import subprocess
        from unittest.mock import patch

        # 1) Image parser: clean description, defaults shown, parse-time EDM/ODE/discrete guards.
        with _scoped_sys_path(
            _IMAGE_DIR, ("train", "train_arg_parser", "models", "training")
        ):
            parser_mod = importlib.import_module("train_arg_parser")
            parser = parser_mod.get_args_parser()
            help_text = _normalized_help(parser)
            self.assertIn("Image Flow Matching training and evaluation.", help_text)
            self.assertIn("(default: 32)", help_text)
            self.assertIn("Total number of training epochs.", help_text)
            self.assertNotIn("--local_rank", help_text)
            for bad_argv in (
                ["--edm_schedule"],
                ["--edm_schedule", "--ode_options", '{"step_size": 0.01}'],
                ["--ode_options", '{"nfe": 20}'],
                ["--ode_options", '{"bogus": 1}'],
                ["--discrete_flow_matching", "--time_factor", "1000.0"],
            ):
                with self.subTest(bad_image_argv=bad_argv):
                    with (
                        redirect_stderr(io.StringIO()),
                        self.assertRaises(SystemExit) as cm,
                    ):
                        parser.parse_args(bad_argv)
                    self.assertNotEqual(cm.exception.code, 0)

            # Image train._run fails fast before downloading data on missing CUDA,
            # conflicting distributed device, missing local --resume, and missing ImageNet dir.
            if (
                importlib.util.find_spec("torchvision") is not None
                and importlib.util.find_spec("torchmetrics") is not None
                and importlib.util.find_spec("PIL") is not None
            ):
                train_mod = importlib.import_module("train")
                with patch.object(
                    train_mod.torch.cuda, "is_available", return_value=False
                ):
                    args_nocuda = parser.parse_args(
                        ["--dataset", "cifar10", "--device", "cuda"]
                    )
                    with self.assertRaisesRegex(RuntimeError, "--device cpu"):
                        train_mod._run(args_nocuda)

                args_missing_resume = parser.parse_args(
                    [
                        "--dataset",
                        "cifar10",
                        "--device",
                        "cpu",
                        "--resume",
                        "/nonexistent_flow_matching_ckpt_path.pth",
                    ]
                )
                with self.assertRaisesRegex(
                    FileNotFoundError, "Resume checkpoint not found"
                ):
                    train_mod._run(args_missing_resume)

                args_bad_imagenet = parser.parse_args(
                    [
                        "--dataset",
                        "imagenet",
                        "--device",
                        "cpu",
                        "--data_path",
                        "/nonexistent_flow_matching_imagenet_dir",
                    ]
                )
                with self.assertRaisesRegex(FileNotFoundError, "--dataset cifar10"):
                    train_mod._build_dataset(args_bad_imagenet)

        # 2) Text config.yaml has writable relative default paths (no /path/to/... PermissionError).
        cfg_text = (pathlib.Path(_TEXT_DIR) / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("cache_dir: ./data_cache", cfg_text)
        self.assertIn("hydra_dir: ./outputs", cfg_text)
        self.assertNotIn("/path/to/", cfg_text)

        # 3) Text scripts/run_eval.py CLI: rich --help with defaults, requires an eval flag,
        #    and eval.py does not create empty directories on mistyped --work_dir.
        def _stub_mod(name: str, is_pkg: bool = False) -> types.ModuleType:
            m = types.ModuleType(name)
            m.__spec__ = importlib.machinery.ModuleSpec(
                name, loader=None, is_package=is_pkg
            )
            if is_pkg:
                m.__path__ = []  # type: ignore[attr-defined]
            return m

        text_prefixes = ("scripts", "utils", "data", "logic", "model", "train")
        with _scoped_sys_path(_TEXT_DIR, text_prefixes):
            saved_opt: Dict[str, Any] = {}
            opt_stubs: Dict[str, types.ModuleType] = {}
            for pkg in (
                "datasets",
                "transformers",
                "omegaconf",
                "einops",
                "tqdm",
                "wandb",
            ):
                if importlib.util.find_spec(pkg) is None:
                    opt_stubs[pkg] = _stub_mod(
                        pkg, is_pkg=(pkg in ("transformers", "omegaconf"))
                    )
            if "datasets" in opt_stubs:
                opt_stubs["datasets"].load_dataset = lambda *a, **k: None  # type: ignore[attr-defined]
            if "transformers" in opt_stubs:
                opt_stubs["transformers"].GPT2TokenizerFast = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)  # type: ignore[attr-defined]
                tu = _stub_mod("transformers.tokenization_utils")
                tu.PreTrainedTokenizer = object  # type: ignore[attr-defined]
                opt_stubs["transformers.tokenization_utils"] = tu
            if "omegaconf" in opt_stubs:
                opt_stubs["omegaconf"].OmegaConf = types.SimpleNamespace(load=lambda p: (_ for _ in ()).throw(FileNotFoundError(p)), is_config=lambda _x: False)  # type: ignore[attr-defined]
                opt_stubs["omegaconf"].DictConfig = dict  # type: ignore[attr-defined]
                dc = _stub_mod("omegaconf.dictconfig")
                dc.DictConfig = dict  # type: ignore[attr-defined]
                opt_stubs["omegaconf.dictconfig"] = dc
            if "tqdm" in opt_stubs:
                opt_stubs["tqdm"].tqdm = lambda it, **k: it  # type: ignore[attr-defined]
            if "einops" in opt_stubs:
                opt_stubs["einops"].rearrange = lambda x, *a, **k: x  # type: ignore[attr-defined]
                opt_stubs["einops"].repeat = lambda x, *a, **k: x  # type: ignore[attr-defined]
            for k, v in opt_stubs.items():
                saved_opt[k] = sys.modules.get(k)
                sys.modules[k] = v
            try:
                re_mod = importlib.import_module("scripts.run_eval")
                eval_help = _normalized_help(re_mod.get_args_parser())
                self.assertIn("(default: wikitext103)", eval_help)
                self.assertIn("--n_discretization", eval_help)
                self.assertIn("--cache_dir", eval_help)
                self.assertIn("gpt2-large", eval_help)

                # Flow error messages list supported options.
                flow_mod = importlib.import_module("logic.flow")
                with self.assertRaisesRegex(ValueError, "polynomial"):
                    flow_mod.get_path("unknown")
                with self.assertRaisesRegex(ValueError, "mask.*uniform"):
                    flow_mod.get_source_distribution("gaussian", 10)
                with self.assertRaisesRegex(
                    ValueError, "cross_entropy.*generalized_kl"
                ):
                    flow_mod.get_loss_function("mse")

                # eval.setup rejects world_size > cuda device_count with actionable --ngpus hint.
                ev_mod = importlib.import_module("scripts.eval")
                with (
                    patch.object(ev_mod.torch.cuda, "is_available", return_value=True),
                    patch.object(ev_mod.torch.cuda, "device_count", return_value=1),
                ):
                    with self.assertRaisesRegex(RuntimeError, "--ngpus 1"):
                        ev_mod.setup(rank=0, world_size=8, port=12345)

                # Mistyped --work_dir fails loudly WITHOUT creating empty directories on disk!
                cuda_devs = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                with (
                    tempfile.TemporaryDirectory() as td,
                    torch.random.fork_rng(devices=cuda_devs),
                ):
                    typo_dir = pathlib.Path(td) / "nonexistent_run_typo"
                    with self.assertRaisesRegex(FileNotFoundError, "run_config.yaml"):
                        ev_mod.run_eval(
                            rank=0,
                            seed=0,
                            work_dir=str(typo_dir),
                            batch_size=2,
                            perplexity_n_samples=0,
                            sampling_steps=2,
                            eval_perplexity=False,
                            eval_elbo=True,
                            elbo_data="wikitext103",
                            world_size=1,
                        )
                    self.assertFalse(typo_dir.exists())

                # Text train.setup rejects world_size > cuda device_count with compute.ngpus hint.
                tr_mod = importlib.import_module("train")
                with (
                    patch.object(tr_mod.torch.cuda, "is_available", return_value=True),
                    patch.object(tr_mod.torch.cuda, "device_count", return_value=1),
                ):
                    with self.assertRaisesRegex(RuntimeError, "compute.ngpus=1"):
                        tr_mod.setup(rank=0, world_size=8, port=12345)
            finally:
                for k, orig in saved_opt.items():
                    if orig is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = orig

        # Subprocess check when optional text deps exist: omitting both eval flags fails cleanly at CLI.
        if (
            importlib.util.find_spec("datasets") is not None
            and importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("omegaconf") is not None
            and importlib.util.find_spec("einops") is not None
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(pathlib.Path(_TEXT_DIR) / "scripts" / "run_eval.py"),
                    "--work_dir",
                    "/tmp/unused",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("--eval_elbo", proc.stderr)


def _normalized_help(parser: Any) -> str:
    """Return parser help at a fixed wide width with whitespace collapsed.

    argparse wraps help text to the terminal width (COLUMNS), so checking raw
    help lines depends on the caller's terminal width.
    """
    from unittest.mock import patch

    with patch.dict(os.environ, {"COLUMNS": "200"}):
        return " ".join(parser.format_help().split())


def _raised(fn: Any) -> Optional[BaseException]:
    try:
        fn()
    except BaseException as exc:
        return exc
    return None


def _image_startup_ddp_worker(
    rank: int,
    world_size: int,
    init_file: str,
    scenarios: List[str],
    work_dir: str,
) -> None:
    import datetime
    import json
    import time
    from unittest.mock import patch

    import torch.distributed as dist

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
                raise TimeoutError("Timed out waiting for image DDP startup worker")
            time.sleep(0.02)

        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=5),
        )
        initialized = True

        class _ReachedDataset(RuntimeError):
            pass

        orig_gather = dist.all_gather_object

        for scenario in scenarios:
            rec: Dict[str, Any] = {
                "rank": rank,
                "reached_dataset": False,
                "error": None,
                "after_sum": None,
                "gathers": 0,
            }
            rank_dir = pathlib.Path(work_dir) / scenario / f"cwd_rank_{rank}"
            rank_dir.mkdir(parents=True, exist_ok=True)
            has_file = (
                scenario == "present_on_both"
                or (scenario == "missing_on_rank1" and rank == 0)
                or (scenario == "missing_on_rank0" and rank == 1)
            )
            if has_file:
                (rank_dir / "local.pth").write_bytes(b"placeholder")
            os.chdir(rank_dir)

            if scenario == "imagenet_dir_on_rank0_only":
                if rank == 0:
                    (rank_dir / "imagenet_root").mkdir(exist_ok=True)
                argv = [
                    "--dataset",
                    "imagenet",
                    "--data_path",
                    "imagenet_root",
                    "--device",
                    "cpu",
                ]
            elif scenario == "device_conflict":
                argv = ["--dataset", "cifar10", "--device", "cuda:0"]
            else:
                argv = [
                    "--dataset",
                    "cifar10",
                    "--device",
                    "cpu",
                    "--resume",
                    "local.pth",
                ]
            args = parser.parse_args(argv)
            args.distributed = True
            args.world_size = world_size
            args.rank = rank
            args.gpu = rank

            def _fake_build_dataset(_a: Any, _rec: Dict[str, Any] = rec) -> Any:
                _rec["reached_dataset"] = True
                buf = [None]
                dist.broadcast_object_list(buf, src=0)
                raise _ReachedDataset("dataset-sentinel")

            def _counting_gather(*a: Any, _rec: Dict[str, Any] = rec, **kw: Any) -> Any:
                _rec["gathers"] += 1
                return orig_gather(*a, **kw)

            if scenario == "device_conflict":
                # Emulates a launcher-started run, where init_distributed_mode sets
                # args.gpu from LOCAL_RANK (here: rank), so --device cuda:0 conflicts on
                # rank 1. It is patched out because with this caller-owned group it would
                # take args.gpu from the explicit --device cuda:0 on every rank (no
                # conflict), and it would call torch.cuda.set_device() on CPU hosts.
                with (
                    patch.object(
                        train_mod, "_build_dataset", side_effect=_fake_build_dataset
                    ),
                    patch.object(
                        dist, "all_gather_object", side_effect=_counting_gather
                    ),
                    patch.object(
                        train_mod.torch.cuda, "is_available", return_value=True
                    ),
                    patch.object(train_mod.torch.cuda, "device_count", return_value=2),
                    patch.object(
                        train_mod.distributed_mode,
                        "init_distributed_mode",
                        return_value=False,
                    ),
                ):
                    try:
                        train_mod.main(args)
                    except _ReachedDataset:
                        pass
                    except BaseException as exc:
                        rec["error"] = f"{type(exc).__name__}: {exc}"
            else:
                with (
                    patch.object(
                        train_mod, "_build_dataset", side_effect=_fake_build_dataset
                    ),
                    patch.object(
                        dist, "all_gather_object", side_effect=_counting_gather
                    ),
                ):
                    try:
                        train_mod.main(args)
                    except _ReachedDataset:
                        pass
                    except BaseException as exc:
                        rec["error"] = f"{type(exc).__name__}: {exc}"

            # Caller's subsequent collective on the same process group must still work cleanly.
            t_sum = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
            rec["after_sum"] = int(t_sum.item())
            results[scenario] = rec
        dist.barrier()
    finally:
        out_file.write_text(json.dumps(results), encoding="utf-8")
        if initialized:
            dist.destroy_process_group()


def _rank0_prep_ddp_worker(
    rank: int,
    world_size: int,
    init_file: str,
    scenarios: List[str],
    timeout_s: int,
    work_dir: str,
) -> None:
    import datetime
    import importlib.machinery
    import json
    import time
    from unittest.mock import patch

    import torch.distributed as dist

    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    out_file = pathlib.Path(work_dir) / f"rank_{rank}.json"
    results: Dict[str, Dict[str, Any]] = {}
    initialized = False
    try:
        for pkg in ("datasets", "transformers", "omegaconf"):
            if importlib.util.find_spec(pkg) is None:
                m = types.ModuleType(pkg)
                m.__spec__ = importlib.machinery.ModuleSpec(
                    pkg, loader=None, is_package=(pkg != "datasets")
                )
                if pkg == "datasets":
                    m.load_dataset = lambda *a, **k: None  # type: ignore[attr-defined]
                elif pkg == "transformers":
                    m.__path__ = []  # type: ignore[attr-defined]
                    m.GPT2TokenizerFast = SimpleNamespace(from_pretrained=lambda *a, **k: None)  # type: ignore[attr-defined]
                elif pkg == "omegaconf":
                    m.__path__ = []  # type: ignore[attr-defined]
                    m.OmegaConf = SimpleNamespace(is_config=lambda _x: False)  # type: ignore[attr-defined]
                sys.modules[pkg] = m
        sys.path.insert(0, _TEXT_DIR)
        data_mod = importlib.import_module("data.data")

        # Synchronize process startup via marker files before init_process_group so
        # the short training-group timeout covers collectives rather than spawn/import skew.
        (pathlib.Path(work_dir) / f"ready_{rank}").write_text("1", encoding="utf-8")
        deadline = time.monotonic() + 60.0
        while not all(
            (pathlib.Path(work_dir) / f"ready_{r}").exists() for r in range(world_size)
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for peer worker startup")
            time.sleep(0.02)

        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=timeout_s),
        )
        initialized = True

        orig_bcast = data_mod.dist.broadcast_object_list
        orig_gather = data_mod.dist.all_gather_object
        orig_new_group = data_mod.dist.new_group
        orig_destroy = data_mod.dist.destroy_process_group

        for scenario in scenarios:
            rec: Dict[str, Any] = {
                "rank": rank,
                "start": None,
                "end": None,
                "result": None,
                "error": None,
                "after_prep": None,
                "broadcasts": 0,
                "gathers": 0,
                "new_groups": 0,
                "destroys": 0,
            }

            def _counting_bcast(
                *args: Any, _rec: Dict[str, Any] = rec, **kwargs: Any
            ) -> Any:
                _rec["broadcasts"] += 1
                return orig_bcast(*args, **kwargs)

            def _counting_gather(
                *args: Any, _rec: Dict[str, Any] = rec, **kwargs: Any
            ) -> Any:
                _rec["gathers"] += 1
                return orig_gather(*args, **kwargs)

            def _counting_new_group(
                *args: Any, _rec: Dict[str, Any] = rec, **kwargs: Any
            ) -> Any:
                _rec["new_groups"] += 1
                return orig_new_group(*args, **kwargs)

            def _counting_destroy(
                *args: Any, _rec: Dict[str, Any] = rec, **kwargs: Any
            ) -> Any:
                _rec["destroys"] += 1
                return orig_destroy(*args, **kwargs)

            def _fake_prepare(
                _scen: str = scenario, _rec: Dict[str, Any] = rec, **_kwargs: Any
            ) -> Any:
                _rec["start"] = time.monotonic()
                if _scen == "slow_rank0":
                    if rank == 0:
                        time.sleep(4.5)
                elif _scen == "equal_cold":
                    time.sleep(4.5)
                elif _scen == "rank0_error":
                    if rank == 0:
                        time.sleep(0.2)
                        raise ValueError("Dataset 'x' has no split 'bogus'")
                elif _scen == "rank1_error":
                    if rank == 0:
                        time.sleep(0.2)
                    else:
                        raise OSError("rank 1 cache unreadable")
                elif _scen == "rank1_empty":
                    time.sleep(0.1)
                    _rec["end"] = time.monotonic()
                    return [] if rank == 1 else list(range(14))
                else:
                    if rank == 0:
                        time.sleep(0.2)
                _rec["end"] = time.monotonic()
                return [rank] * 14

            with (
                patch.object(data_mod, "_get_hf_dataset", side_effect=_fake_prepare),
                patch.object(
                    data_mod.dist, "broadcast_object_list", side_effect=_counting_bcast
                ),
                patch.object(
                    data_mod.dist, "all_gather_object", side_effect=_counting_gather
                ),
                patch.object(
                    data_mod.dist, "new_group", side_effect=_counting_new_group
                ),
                patch.object(
                    data_mod.dist,
                    "destroy_process_group",
                    side_effect=_counting_destroy,
                ),
            ):
                try:
                    ds_out = data_mod._get_hf_dataset_rank0_first(
                        name="x",
                        mode="train",
                        cache_dir=None,
                        block_size=16,
                        num_proc=0,
                    )
                    rec["result"] = len(ds_out)
                    t_sum = torch.tensor([1], dtype=torch.int64)
                    dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
                    rec["after_prep"] = f"ok {int(t_sum.item())}"
                except BaseException as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"
            results[scenario] = rec
            dist.barrier()
    finally:
        out_file.write_text(json.dumps(results), encoding="utf-8")
        if initialized:
            dist.destroy_process_group()


class TestExamplesUXPolishGuards(unittest.TestCase):
    """Focused behavioral tests for PR #300 image/text UX guards (no optional deps needed)."""

    def _make_text_stubs(self) -> Dict[str, types.ModuleType]:
        import importlib.machinery

        def _mk(name: str, is_pkg: bool = False) -> types.ModuleType:
            m = types.ModuleType(name)
            m.__spec__ = importlib.machinery.ModuleSpec(
                name, loader=None, is_package=is_pkg
            )
            if is_pkg:
                m.__path__ = []  # type: ignore[attr-defined]
            return m

        stubs: Dict[str, types.ModuleType] = {}
        for pkg in ("datasets", "transformers", "omegaconf", "einops", "tqdm", "wandb"):
            if importlib.util.find_spec(pkg) is None:
                stubs[pkg] = _mk(pkg, is_pkg=(pkg in ("transformers", "omegaconf")))
        if "datasets" in stubs:
            stubs["datasets"].load_dataset = lambda *a, **k: None  # type: ignore[attr-defined]
        if "transformers" in stubs:
            stubs["transformers"].GPT2TokenizerFast = SimpleNamespace(from_pretrained=lambda *a, **k: None)  # type: ignore[attr-defined]
            tu = _mk("transformers.tokenization_utils")
            tu.PreTrainedTokenizer = object  # type: ignore[attr-defined]
            stubs["transformers.tokenization_utils"] = tu
        if "omegaconf" in stubs:
            stubs["omegaconf"].OmegaConf = SimpleNamespace(load=lambda p: (_ for _ in ()).throw(FileNotFoundError(p)), is_config=lambda _x: False)  # type: ignore[attr-defined]
            stubs["omegaconf"].DictConfig = dict  # type: ignore[attr-defined]
            dc = _mk("omegaconf.dictconfig")
            dc.DictConfig = dict  # type: ignore[attr-defined]
            stubs["omegaconf.dictconfig"] = dc
        if "tqdm" in stubs:
            stubs["tqdm"].tqdm = lambda it, **k: it  # type: ignore[attr-defined]
        if "einops" in stubs:
            stubs["einops"].rearrange = lambda x, *a, **k: x  # type: ignore[attr-defined]
            stubs["einops"].repeat = lambda x, *a, **k: x  # type: ignore[attr-defined]
        return stubs

    def test_image_parse_time_ode_options_and_sparse_ord3_grad_norm(self) -> None:
        with _scoped_sys_path(
            _IMAGE_DIR, ("train", "train_arg_parser", "models", "training")
        ):
            parser_mod = importlib.import_module("train_arg_parser")
            parser = parser_mod.get_args_parser()
            for bad_opts in (
                '{"step_size": -0.1}',
                '{"atol": 0}',
                '{"rtol": true}',
                '{"step_size": "0.1"}',
            ):
                with self.subTest(bad_ode_options=bad_opts):
                    buf = io.StringIO()
                    with redirect_stderr(buf), self.assertRaises(SystemExit) as cm:
                        parser.parse_args(["--ode_options", bad_opts])
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("must be a positive finite number", buf.getvalue())

            buf_nfe = io.StringIO()
            with redirect_stderr(buf_nfe), self.assertRaises(SystemExit) as cm_nfe:
                parser.parse_args(["--ode_options", '{"nfe": 20}'])
            self.assertEqual(cm_nfe.exception.code, 2)
            self.assertIn("only used with --edm_schedule", buf_nfe.getvalue())

            parsed_ok = parser.parse_args(
                ["--ode_options", '{"step_size": null, "atol": 1e-5, "rtol": 1e-5}']
            )
            self.assertEqual(
                parsed_ok.ode_options, {"step_size": None, "atol": 1e-5, "rtol": 1e-5}
            )

            # --no_pin_mem option segment must not display "(default: True)" at any COLUMNS width.
            no_pin_help = (
                _normalized_help(parser).rsplit("--no_pin_mem", 1)[1].split(" --", 1)[0]
            )
            self.assertIn("Disable DataLoader CPU memory pinning", no_pin_help)
            self.assertNotIn("(default: True)", no_pin_help)
            self.assertTrue(parser.parse_args([]).pin_mem)
            self.assertFalse(parser.parse_args(["--no_pin_mem"]).pin_mem)

            # Uncoalesced duplicate-index sparse COO gradient with norm_type=3.0 (coalesced
            # values [1.0, 4.0, 3.0] -> (1 + 64 + 27)^(1/3) = 92^(1/3)) works across PyTorch 2.4–2.16.
            gs_mod = importlib.import_module("training.grad_scaler")
            idx_dup = torch.tensor([[0, 1, 1, 2], [0, 0, 0, 1]])
            val_dup = torch.tensor([1.0, 1.5, 2.5, 3.0])
            sp_param = torch.nn.Parameter(torch.zeros(3, 2))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                sp_param.grad = torch.sparse_coo_tensor(idx_dup, val_dup, (3, 2))
            try:
                g_norm = gs_mod.get_grad_norm_([sp_param], norm_type=3.0)
            except Exception as exc:
                self.fail(f"get_grad_norm_ raised for a sparse gradient: {exc!r}")
            self.assertAlmostEqual(float(g_norm.item()), 92.0 ** (1.0 / 3.0), places=5)

    def test_image_run_startup_device_and_resume_guards_before_dataset(self) -> None:
        if (
            importlib.util.find_spec("torchvision") is None
            or importlib.util.find_spec("torchmetrics") is None
            or importlib.util.find_spec("PIL") is None
        ):
            self.skipTest("Requires torchvision, torchmetrics, and PIL")

        from unittest.mock import patch

        import numpy as np

        class _ReachedDataset(RuntimeError):
            pass

        with (
            _scoped_sys_path(
                _IMAGE_DIR, ("train", "train_arg_parser", "models", "training")
            ),
            tempfile.TemporaryDirectory() as td,
        ):
            parser = importlib.import_module("train_arg_parser").get_args_parser()
            train_mod = importlib.import_module("train")
            existing_ckpt = pathlib.Path(td) / "ckpt.pth"
            existing_ckpt.write_bytes(b"placeholder")

            cuda_devs = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            np_state0 = np.random.get_state()
            prev_cudnn_bench = torch.backends.cudnn.benchmark
            try:
                with (
                    torch.random.fork_rng(devices=cuda_devs),
                    patch.object(
                        train_mod,
                        "_build_dataset",
                        side_effect=_ReachedDataset("sentinel"),
                    ),
                ):
                    # Missing local --resume and dangling symlink fail fast with FileNotFoundError;
                    # directory and FIFO fail fast with ValueError (never block in torch.load).
                    sym_dangling = pathlib.Path(td) / "dangling_link.pth"
                    sym_dangling.symlink_to(pathlib.Path(td) / "missing_target.pth")
                    for missing_path in (
                        str(pathlib.Path(td) / "missing.pth"),
                        str(sym_dangling),
                    ):
                        with self.subTest(missing_resume=missing_path):
                            args_miss = parser.parse_args(
                                [
                                    "--dataset",
                                    "cifar10",
                                    "--device",
                                    "cpu",
                                    "--resume",
                                    missing_path,
                                ]
                            )
                            args_miss.distributed = False
                            exc_miss = _raised(lambda: train_mod._run(args_miss))
                            self.assertIsInstance(exc_miss, FileNotFoundError)
                            self.assertIn("Resume checkpoint not found", str(exc_miss))

                    non_reg_paths = [td]
                    if hasattr(os, "mkfifo"):
                        fifo_ckpt = pathlib.Path(td) / "ckpt.fifo"
                        os.mkfifo(fifo_ckpt)
                        non_reg_paths.append(str(fifo_ckpt))
                    for non_reg in non_reg_paths:
                        with self.subTest(non_regular_resume=non_reg):
                            args_nr = parser.parse_args(
                                [
                                    "--dataset",
                                    "cifar10",
                                    "--device",
                                    "cpu",
                                    "--resume",
                                    non_reg,
                                ]
                            )
                            args_nr.distributed = False
                            exc_nr = _raised(lambda: train_mod._run(args_nr))
                            self.assertIsInstance(exc_nr, ValueError)
                            self.assertIn(
                                "Resume checkpoint must be a regular file", str(exc_nr)
                            )

                    # Missing ImageNet --data_path fails in _check_startup_args before _build_dataset.
                    args_img_miss = parser.parse_args(
                        [
                            "--dataset",
                            "imagenet",
                            "--data_path",
                            str(pathlib.Path(td) / "missing_imagenet_dir"),
                            "--device",
                            "cpu",
                        ]
                    )
                    args_img_miss.distributed = False
                    exc_img_miss = _raised(lambda: train_mod._run(args_img_miss))
                    self.assertIsInstance(exc_img_miss, FileNotFoundError)
                    self.assertIn(
                        "ImageNet dataset directory not found", str(exc_img_miss)
                    )

                    # Existing local file, symlink to regular file, and URL schemes reach dataset.
                    sym_valid = pathlib.Path(td) / "valid_link.pth"
                    sym_valid.symlink_to(existing_ckpt)
                    for ok_resume in (
                        str(existing_ckpt),
                        str(sym_valid),
                        "https://example.com/model.pth",
                        "HTTPS://example.com/model.pth",
                        "file:///tmp/model.pth",
                    ):
                        with self.subTest(ok_resume=ok_resume):
                            a_ok = parser.parse_args(
                                [
                                    "--dataset",
                                    "cifar10",
                                    "--device",
                                    "cpu",
                                    "--resume",
                                    ok_resume,
                                ]
                            )
                            a_ok.distributed = False
                            self.assertIsInstance(
                                _raised(lambda: train_mod._run(a_ok)), _ReachedDataset
                            )

                    # Invalid CUDA ordinal & multi-rank device conflict fail before dataset,
                    # while matching GPU and world_size=1 pinned to cuda:1 reach dataset.
                    with (
                        patch.object(
                            train_mod.torch.cuda, "is_available", return_value=True
                        ),
                        patch.object(
                            train_mod.torch.cuda, "device_count", return_value=2
                        ),
                    ):
                        a_ord = parser.parse_args(
                            ["--dataset", "cifar10", "--device", "cuda:2"]
                        )
                        a_ord.distributed = False
                        exc_ord = _raised(lambda: train_mod._run(a_ord))
                        self.assertIsInstance(exc_ord, RuntimeError)
                        self.assertIn("only 2 CUDA device", str(exc_ord))

                        a_conflict = parser.parse_args(
                            ["--dataset", "cifar10", "--device", "cuda:0"]
                        )
                        a_conflict.distributed = True
                        a_conflict.world_size = 2
                        a_conflict.gpu = 1
                        exc_conf = _raised(lambda: train_mod._run(a_conflict))
                        self.assertIsInstance(exc_conf, ValueError)
                        self.assertIn("Conflicting --device", str(exc_conf))

                        a_match = parser.parse_args(
                            ["--dataset", "cifar10", "--device", "cuda:1"]
                        )
                        a_match.distributed = True
                        a_match.world_size = 2
                        a_match.gpu = 1
                        self.assertIsInstance(
                            _raised(lambda: train_mod._run(a_match)), _ReachedDataset
                        )

                        a_ws1 = parser.parse_args(
                            ["--dataset", "cifar10", "--device", "cuda:1"]
                        )
                        a_ws1.distributed = True
                        a_ws1.world_size = 1
                        a_ws1.gpu = 0
                        self.assertIsInstance(
                            _raised(lambda: train_mod._run(a_ws1)), _ReachedDataset
                        )

                    # Non-main rank train.main() lowers root logger level during _run
                    # and restores the caller's level in finally (restore any basicConfig
                    # handler attached when root_logger started with zero handlers).
                    root_logger = logging.getLogger()
                    orig_level = root_logger.level
                    orig_handlers = list(root_logger.handlers)
                    seen_levels: list = []
                    root_logger.setLevel(logging.INFO)
                    try:
                        with (
                            patch.object(
                                train_mod.distributed_mode,
                                "init_distributed_mode",
                                return_value=False,
                            ),
                            patch.object(
                                train_mod.distributed_mode,
                                "is_main_process",
                                return_value=False,
                            ),
                            patch.object(
                                train_mod,
                                "_run",
                                side_effect=lambda _a: seen_levels.append(
                                    root_logger.level
                                ),
                            ),
                        ):
                            train_mod.main(parser.parse_args(["--device", "cpu"]))
                        self.assertEqual(seen_levels, [logging.WARNING])
                        self.assertEqual(root_logger.level, logging.INFO)

                        # Exception path inside _run must also restore root logger level.
                        def _raising_run(_a: Any) -> None:
                            seen_levels.append(root_logger.level)
                            raise RuntimeError("boom in _run")

                        with (
                            patch.object(
                                train_mod.distributed_mode,
                                "init_distributed_mode",
                                return_value=False,
                            ),
                            patch.object(
                                train_mod.distributed_mode,
                                "is_main_process",
                                return_value=False,
                            ),
                            patch.object(train_mod, "_run", side_effect=_raising_run),
                        ):
                            exc_run = _raised(
                                lambda: train_mod.main(
                                    parser.parse_args(["--device", "cpu"])
                                )
                            )
                        self.assertIsInstance(exc_run, RuntimeError)
                        self.assertIn("boom in _run", str(exc_run))
                        self.assertEqual(
                            seen_levels, [logging.WARNING, logging.WARNING]
                        )
                        self.assertEqual(root_logger.level, logging.INFO)
                    finally:
                        for h in list(root_logger.handlers):
                            if h not in orig_handlers:
                                h.close()
                        root_logger.handlers[:] = orig_handlers
                        root_logger.setLevel(orig_level)
            finally:
                torch.backends.cudnn.benchmark = prev_cudnn_bench
                np.random.set_state(np_state0)

    def test_text_run_eval_forwards_n_discretization_and_cache_dir(self) -> None:
        from unittest.mock import patch

        text_prefixes = ("scripts", "utils", "data", "logic", "model", "train")
        stubs = self._make_text_stubs()
        saved_opt: Dict[str, Any] = {}
        with _scoped_sys_path(_TEXT_DIR, text_prefixes):
            for k, v in stubs.items():
                saved_opt[k] = sys.modules.get(k)
                sys.modules[k] = v
            try:
                re_mod = importlib.import_module("scripts.run_eval")
                ev_mod = importlib.import_module("scripts.eval")

                # Required --work_dir option description must not show "(default: None)" in --help.
                re_help = _normalized_help(re_mod.get_args_parser())
                work_dir_seg = re_help.rsplit("--work_dir WORK_DIR", 1)[1].split(
                    "--seed SEED", 1
                )[0]
                self.assertIn("Training output directory", work_dir_seg)
                self.assertNotIn("(default: None)", work_dir_seg)

                # 1-GPU forwarding via run_mp_eval
                seen_1: list = []
                args_1 = re_mod.get_args_parser().parse_args(
                    [
                        "--work_dir",
                        "/tmp/w",
                        "--ngpus",
                        "1",
                        "--batch_size",
                        "4",
                        "--eval_elbo",
                        "--n_discretization",
                        "7",
                        "--cache_dir",
                        "/override",
                    ]
                )
                with patch.object(
                    re_mod, "run_mp_eval", side_effect=lambda **kw: seen_1.append(kw)
                ):
                    re_mod.main(args_1)
                self.assertEqual(len(seen_1), 1)
                self.assertEqual(seen_1[0]["n_discretization"], 7)
                self.assertEqual(seen_1[0]["cache_dir"], "/override")

                # 2-GPU forwarding via mp.spawn
                seen_2: list = []
                args_2 = re_mod.get_args_parser().parse_args(
                    [
                        "--work_dir",
                        "/tmp/w",
                        "--ngpus",
                        "2",
                        "--batch_size",
                        "4",
                        "--eval_elbo",
                        "--n_discretization",
                        "7",
                        "--cache_dir",
                        "/override",
                    ]
                )
                with patch.object(
                    re_mod.mp,
                    "spawn",
                    side_effect=lambda fn, args, nprocs, join: seen_2.append(args),
                ):
                    re_mod.main(args_2)
                self.assertEqual(len(seen_2), 1)
                self.assertEqual(seen_2[0][-2], 7)
                self.assertEqual(seen_2[0][-1], "/override")

                # run_eval passes cache_dir override or falls back to cfg.data.cache_dir
                fake_cfg = SimpleNamespace(
                    flow=SimpleNamespace(
                        scheduler_type="polynomial",
                        exponent=1.0,
                        loss_function="cross_entropy",
                        source_distribution="uniform",
                    ),
                    model=SimpleNamespace(length=4, compile=False),
                    data=SimpleNamespace(cache_dir="/from_cfg", num_workers=0),
                    eval=SimpleNamespace(perplexity_batch_size=2),
                )
                cuda_devs = (
                    list(range(torch.cuda.device_count()))
                    if torch.cuda.is_available()
                    else []
                )
                for override, expected in (
                    ("/override", "/override"),
                    (None, "/from_cfg"),
                ):
                    got_cache: list = []

                    def _fake_get_ds(**kw: Any) -> Any:
                        got_cache.append(kw["cache_dir"])
                        raise RuntimeError("stop-after-data")

                    with (
                        self.subTest(cache_override=override),
                        torch.random.fork_rng(devices=cuda_devs),
                        patch.object(
                            ev_mod.checkpointing,
                            "load_cfg_from_path",
                            return_value=fake_cfg,
                        ),
                        patch.object(
                            ev_mod.checkpointing,
                            "get_work_dirs",
                            return_value=SimpleNamespace(
                                root=pathlib.Path("/tmp"),
                                checkpoint=pathlib.Path("/tmp/c.pth"),
                                samples=pathlib.Path("/tmp/s"),
                            ),
                        ),
                        patch.object(
                            ev_mod,
                            "GPT2TokenizerFast",
                            SimpleNamespace(
                                from_pretrained=lambda *_a, **_k: SimpleNamespace(
                                    vocab_size=8
                                )
                            ),
                        ),
                        patch.object(
                            ev_mod.checkpointing,
                            "load_model_from_path",
                            return_value=torch.nn.Linear(2, 2),
                        ),
                        patch.object(
                            ev_mod.data,
                            "_get_dataset",
                            side_effect=_fake_get_ds,
                        ),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "stop-after-data"):
                            ev_mod.run_eval(
                                rank=0,
                                seed=0,
                                work_dir="/tmp/w",
                                batch_size=2,
                                perplexity_n_samples=0,
                                sampling_steps=2,
                                eval_perplexity=False,
                                eval_elbo=True,
                                elbo_data="wikitext103",
                                world_size=1,
                                n_discretization=7,
                                cache_dir=override,
                            )
                    self.assertEqual(got_cache, [expected])
            finally:
                for k, orig in saved_opt.items():
                    if orig is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = orig

    def test_text_hf_dataset_wikitext_id_split_and_column_validation(self) -> None:
        from unittest.mock import patch

        text_prefixes = ("data", "logic", "model", "scripts", "utils", "train")
        stubs = self._make_text_stubs()
        saved_opt: Dict[str, Any] = {}
        with _scoped_sys_path(_TEXT_DIR, text_prefixes):
            for k, v in stubs.items():
                saved_opt[k] = sys.modules.get(k)
                sys.modules[k] = v
            try:
                data_mod = importlib.import_module("data.data")
                seen_repo_ids: list = []

                def _fake_load(repo_id: str, **_kw: Any) -> Dict[str, Any]:
                    seen_repo_ids.append(repo_id)
                    return {"train": SimpleNamespace(column_names=["content"])}

                with patch.object(data_mod, "load_dataset", side_effect=_fake_load):
                    exc_split = _raised(
                        lambda: data_mod._get_hf_dataset(
                            name="wikitext103",
                            mode="validation",
                            cache_dir=None,
                            block_size=16,
                            num_proc=0,
                        )
                    )
                    self.assertIsInstance(exc_split, ValueError)
                    self.assertRegex(
                        str(exc_split),
                        r"has no split 'validation' \(available splits: \['train'\]\)",
                    )
                    self.assertEqual(seen_repo_ids[-1], "Salesforce/wikitext")

                    exc_col = _raised(
                        lambda: data_mod._get_hf_dataset(
                            name="custom_ds",
                            mode="train",
                            cache_dir=None,
                            block_size=16,
                            num_proc=0,
                        )
                    )
                    self.assertIsInstance(exc_col, ValueError)
                    self.assertRegex(
                        str(exc_col),
                        r"must contain a 'text' column \(found columns: \['content'\]\)",
                    )
            finally:
                for k, orig in saved_opt.items():
                    if orig is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = orig

    def test_text_hf_dataset_cache_key_inputs_match_main(self) -> None:
        from unittest.mock import patch

        text_prefixes = ("data", "logic", "model", "scripts", "utils", "train")
        stubs = self._make_text_stubs()
        saved_opt: Dict[str, Any] = {}
        with _scoped_sys_path(_TEXT_DIR, text_prefixes):
            for k, v in stubs.items():
                saved_opt[k] = sys.modules.get(k)
                sys.modules[k] = v
            try:
                data_mod = importlib.import_module("data.data")

                for ds_name, initial_cols, expected_removes in (
                    ("wikitext103", ["text"], ["text"]),
                    ("custom_ds", ["text", "id"], ["text", ["id"]]),
                    ("fineweb-edu", ["text", "id", "url"], ["text", "id", "url"]),
                ):
                    with self.subTest(dataset=ds_name):
                        seen_map_qualnames: list = []
                        seen_removes: list = []
                        tok_setattrs: list = []

                        class _FakeTok:
                            eos_token = "<|endoftext|>"

                            def encode(self, _s: str) -> list:
                                return [50256]

                            def __call__(
                                self, texts: list, return_attention_mask: bool = False
                            ) -> Dict[str, Any]:
                                return {"input_ids": [[1, 2, 3, 4] for _ in texts]}

                            def __setattr__(self, k: str, v: Any) -> None:
                                tok_setattrs.append((k, v))
                                super().__setattr__(k, v)

                        class _FakeSplit:
                            def __init__(self, cols: list) -> None:
                                self.column_names = list(cols)
                                self.features = {c: None for c in cols}

                            def map(self, fn: Any, **_kw: Any) -> "_FakeSplit":
                                seen_map_qualnames.append(fn.__qualname__)
                                if fn.__name__ == "preprocess_and_tokenize":
                                    fn({"text": ["hello world"]})
                                    return _FakeSplit(
                                        list(self.column_names) + ["input_ids"]
                                    )
                                fn({"input_ids": [[1, 2, 3, 4, 5, 6, 7, 8]]})
                                return _FakeSplit(["input_ids"])

                            def remove_columns(self, cols: Any) -> "_FakeSplit":
                                seen_removes.append(cols)
                                drop = [cols] if isinstance(cols, str) else list(cols)
                                return _FakeSplit(
                                    [c for c in self.column_names if c not in drop]
                                )

                            def with_format(self, _fmt: str) -> "_FakeSplit":
                                return self

                        with (
                            patch.object(
                                data_mod,
                                "load_dataset",
                                return_value={"train": _FakeSplit(initial_cols)},
                            ),
                            patch.object(
                                data_mod,
                                "GPT2TokenizerFast",
                                SimpleNamespace(
                                    from_pretrained=lambda *_a, **_k: _FakeTok()
                                ),
                            ),
                        ):
                            data_mod._get_hf_dataset(
                                name=ds_name,
                                mode="train",
                                cache_dir=None,
                                block_size=4,
                                num_proc=0,
                            )
                        self.assertEqual(
                            seen_map_qualnames,
                            [
                                "_get_hf_dataset.<locals>.preprocess_and_tokenize",
                                "_get_hf_dataset.<locals>.group_texts",
                            ],
                        )
                        self.assertEqual(seen_removes, expected_removes)
                        self.assertEqual(tok_setattrs, [])
            finally:
                for k, orig in saved_opt.items():
                    if orig is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = orig

    @unittest.skipUnless(_HAS_OMEGACONF, "Requires omegaconf")
    def test_text_train_checks_flow_after_resolver_validation_and_before_tokenizer(
        self,
    ) -> None:
        import os
        from unittest.mock import patch

        oc_mod = importlib.import_module("omegaconf")
        OmegaConf = oc_mod.OmegaConf
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        prev_secret = os.environ.get("FM_TEST_FLOW_SECRET")
        os.environ["FM_TEST_FLOW_SECRET"] = "sekrit-flow-4242"

        text_prefixes = ("data", "logic", "model", "scripts", "utils", "train")
        stubs = self._make_text_stubs()
        saved_opt: Dict[str, Any] = {}
        try:
            with (
                _scoped_sys_path(_TEXT_DIR, text_prefixes),
                tempfile.TemporaryDirectory() as td,
            ):
                for k, v in stubs.items():
                    saved_opt[k] = sys.modules.get(k)
                    sys.modules[k] = v
                try:
                    tr_mod = importlib.import_module("train")
                    tok_calls: list = []

                    def _fail_tok(*_a: Any, **_k: Any) -> Any:
                        tok_calls.append(True)
                        raise AssertionError("Tokenizer must not be loaded")

                    cuda_devs = (
                        list(range(torch.cuda.device_count()))
                        if torch.cuda.is_available()
                        else []
                    )

                    def _base_cfg() -> Any:
                        cfg = OmegaConf.load(
                            pathlib.Path(_TEXT_DIR) / "configs" / "config.yaml"
                        )
                        OmegaConf.set_struct(cfg, False)
                        cfg.pop("defaults", None)
                        cfg.pop("hydra", None)
                        cfg.work_dir = td
                        cfg.compute.ngpus = 1
                        cfg.eval.perplexity = False
                        return cfg

                    with (
                        torch.random.fork_rng(devices=cuda_devs),
                        patch.object(
                            tr_mod,
                            "GPT2TokenizerFast",
                            SimpleNamespace(from_pretrained=_fail_tok),
                        ),
                    ):
                        for fld in (
                            "scheduler_type",
                            "loss_function",
                            "source_distribution",
                        ):
                            with self.subTest(wandb_resolver_field=fld):
                                cfg = _base_cfg()
                                cfg.logging.enable_wandb = True
                                cfg.flow[fld] = "${oc.env:FM_TEST_FLOW_SECRET}"
                                exc = _raised(lambda: tr_mod.run_train(rank=0, cfg=cfg))
                                self.assertIsInstance(exc, ValueError)
                                self.assertIn(
                                    "Disallowed OmegaConf resolver interpolation",
                                    str(exc),
                                )
                                self.assertNotIn("sekrit-flow-4242", str(exc))

                        cfg_bad_src = _base_cfg()
                        cfg_bad_src.logging.enable_wandb = False
                        cfg_bad_src.flow.source_distribution = "gaussian"
                        exc_src = _raised(
                            lambda: tr_mod.run_train(rank=0, cfg=cfg_bad_src)
                        )
                        self.assertIsInstance(exc_src, ValueError)
                        self.assertIn(
                            "Unsupported source_distribution 'gaussian'", str(exc_src)
                        )
                    self.assertEqual(tok_calls, [])
                finally:
                    for k, orig in saved_opt.items():
                        if orig is None:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = orig
        finally:
            if prev_secret is None:
                os.environ.pop("FM_TEST_FLOW_SECRET", None)
            else:
                os.environ["FM_TEST_FLOW_SECRET"] = prev_secret
            for h in list(root_logger.handlers):
                if h not in prev_handlers:
                    h.close()
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)

    def test_text_rank0_first_dataset_prep_survives_slow_prep_and_propagates_errors(
        self,
    ) -> None:
        import json
        import time

        import torch.multiprocessing as mp

        groups = [
            ("fast", ["ok", "rank0_error", "rank1_error", "rank1_empty"], 30),
            ("slow", ["slow_rank0", "equal_cold"], 3),
        ]
        with tempfile.TemporaryDirectory() as td:
            all_recs: Dict[str, List[Dict[str, Any]]] = {}
            for grp_name, scen_list, timeout_s in groups:
                grp_dir = pathlib.Path(td) / grp_name
                grp_dir.mkdir()
                init_file = os.path.join(str(grp_dir), "gloo_init")
                ctx = mp.start_processes(
                    _rank0_prep_ddp_worker,
                    args=(2, init_file, scen_list, timeout_s, str(grp_dir)),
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
                            self.fail(f"2-rank prep worker hung for group {grp_name!r}")
                finally:
                    for err_path in getattr(ctx, "error_files", ()):
                        try:
                            os.unlink(err_path)
                        except FileNotFoundError:
                            pass
                per_rank = [
                    json.loads(
                        (grp_dir / f"rank_{rk}.json").read_text(encoding="utf-8")
                    )
                    for rk in (0, 1)
                ]
                for sc in scen_list:
                    all_recs[sc] = [per_rank[0][sc], per_rank[1][sc]]

            for scenario in (
                "ok",
                "slow_rank0",
                "equal_cold",
                "rank0_error",
                "rank1_error",
                "rank1_empty",
            ):
                with self.subTest(scenario=scenario):
                    recs = all_recs[scenario]
                    if scenario in ("ok", "slow_rank0", "equal_cold"):
                        self.assertIsNone(recs[0]["error"], msg=recs)
                        self.assertIsNone(recs[1]["error"], msg=recs)
                        self.assertEqual(recs[0]["result"], 14, msg=recs)
                        self.assertEqual(recs[1]["result"], 14, msg=recs)
                        self.assertEqual(recs[0]["after_prep"], "ok 2", msg=recs)
                        self.assertEqual(recs[1]["after_prep"], "ok 2", msg=recs)
                        self.assertGreaterEqual(
                            recs[1]["start"], recs[0]["end"], msg=recs
                        )
                        self.assertEqual([r["gathers"] for r in recs], [1, 1], msg=recs)
                    elif scenario == "rank0_error":
                        self.assertIn(
                            "ValueError: Dataset 'x' has no split 'bogus'",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "RuntimeError: Rank 0 failed",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "no split 'bogus'", str(recs[1]["error"]), msg=recs
                        )
                        self.assertIsNone(recs[1]["start"], msg=recs)
                        self.assertEqual([r["gathers"] for r in recs], [0, 0], msg=recs)
                    elif scenario == "rank1_error":
                        self.assertIn(
                            "RuntimeError: Rank 1 failed",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "rank 1 cache unreadable", str(recs[0]["error"]), msg=recs
                        )
                        self.assertIn(
                            "OSError: rank 1 cache unreadable",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                        self.assertEqual([r["gathers"] for r in recs], [1, 1], msg=recs)
                    else:
                        self.assertIn(
                            "different 'train' split lengths",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "different 'train' split lengths",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                        self.assertEqual([r["gathers"] for r in recs], [1, 1], msg=recs)
                    self.assertEqual([r["broadcasts"] for r in recs], [1, 1], msg=recs)
                    self.assertEqual([r["new_groups"] for r in recs], [1, 1], msg=recs)
                    self.assertEqual([r["destroys"] for r in recs], [1, 1], msg=recs)

    def test_image_startup_checks_fail_on_all_ranks_together(self) -> None:
        if (
            importlib.util.find_spec("torchvision") is None
            or importlib.util.find_spec("torchmetrics") is None
            or importlib.util.find_spec("PIL") is None
        ):
            self.skipTest("Requires torchvision, torchmetrics, and PIL")

        import json
        import time

        import torch.multiprocessing as mp

        scenarios = [
            "missing_on_rank1",
            "missing_on_rank0",
            "missing_on_both",
            "present_on_both",
            "device_conflict",
            "imagenet_dir_on_rank0_only",
        ]
        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "gloo_init")
            ctx = mp.start_processes(
                _image_startup_ddp_worker,
                args=(2, init_file, scenarios, td),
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
                        self.fail("2-rank image startup worker hung")
            finally:
                for err_path in getattr(ctx, "error_files", ()):
                    try:
                        os.unlink(err_path)
                    except FileNotFoundError:
                        pass
            per_rank = [
                json.loads(
                    (pathlib.Path(td) / f"rank_{rk}.json").read_text(encoding="utf-8")
                )
                for rk in (0, 1)
            ]
            for scenario in scenarios:
                with self.subTest(scenario=scenario):
                    recs = [per_rank[0][scenario], per_rank[1][scenario]]
                    self.assertEqual([r["gathers"] for r in recs], [1, 1], msg=recs)
                    self.assertEqual([r["after_sum"] for r in recs], [3, 3], msg=recs)
                    if scenario == "present_on_both":
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs], [True, True], msg=recs
                        )
                        self.assertIsNone(recs[0]["error"], msg=recs)
                        self.assertIsNone(recs[1]["error"], msg=recs)
                    elif scenario == "missing_on_rank1":
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs],
                            [False, False],
                            msg=recs,
                        )
                        self.assertIn(
                            "Rank 1 failed startup checks",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError: Resume checkpoint not found",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                    elif scenario == "missing_on_rank0":
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs],
                            [False, False],
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError: Resume checkpoint not found",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "Rank 0 failed startup checks",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                    elif scenario == "missing_on_both":
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs],
                            [False, False],
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError: Resume checkpoint not found",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError: Resume checkpoint not found",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                    elif scenario == "imagenet_dir_on_rank0_only":
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs],
                            [False, False],
                            msg=recs,
                        )
                        self.assertIn(
                            "Rank 1 failed startup checks",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "FileNotFoundError: ImageNet dataset directory not found",
                            str(recs[1]["error"]),
                            msg=recs,
                        )
                    else:
                        self.assertEqual(
                            [r["reached_dataset"] for r in recs],
                            [False, False],
                            msg=recs,
                        )
                        self.assertIn(
                            "Rank 1 failed startup checks",
                            str(recs[0]["error"]),
                            msg=recs,
                        )
                        self.assertIn(
                            "ValueError: Conflicting --device",
                            str(recs[1]["error"]),
                            msg=recs,
                        )


if __name__ == "__main__":
    unittest.main()
