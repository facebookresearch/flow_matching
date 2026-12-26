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
import pathlib
import sys
import tempfile
import types
import unittest
import warnings
from contextlib import contextmanager, redirect_stderr
from types import SimpleNamespace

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
        with _scoped_sys_path(_IMAGE_DIR, ("models", "train_arg_parser")):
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


if __name__ == "__main__":
    unittest.main()
