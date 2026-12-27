# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import json
import math
from typing import Any, Dict

from models.model_configs import SUPPORTED_DATASETS
from torchdiffeq._impl.odeint import SOLVERS


def _reject_json_constant(token: str) -> Any:
    raise argparse.ArgumentTypeError(
        f"Non-finite JSON constant {token!r} is not allowed."
    )


def _parse_json_dict(raw: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(
            f"Expected a JSON object (dict), got {type(parsed).__name__}."
        )
    return parsed


def _min_int(minimum: int):
    def _validator(raw: str) -> int:
        try:
            val = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Expected an integer, got {raw!r}."
            ) from exc
        if val < minimum:
            raise argparse.ArgumentTypeError(
                f"Expected an integer >= {minimum}, got {val}."
            )
        return val

    return _validator


_positive_int = _min_int(1)
_non_negative_int = _min_int(0)


def _finite_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a float, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"Expected a finite float, got {raw!r}.")
    return val


def _non_negative_finite_float(raw: str) -> float:
    val = _finite_float(raw)
    if val < 0.0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative float, got {val}.")
    return val


def _positive_finite_float(raw: str) -> float:
    val = _finite_float(raw)
    if val <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected a positive float, got {val}.")
    return val


def _beta_float(raw: str) -> float:
    val = _finite_float(raw)
    if not (0.0 <= val < 1.0):
        raise argparse.ArgumentTypeError(
            f"Expected a beta coefficient in [0.0, 1.0), got {val}."
        )
    return val


def _unit_interval_float(raw: str) -> float:
    val = _finite_float(raw)
    if not (0.0 <= val <= 1.0):
        raise argparse.ArgumentTypeError(
            f"Expected a probability in [0.0, 1.0], got {val}."
        )
    return val


_ADAPTIVE_ODE_METHODS = frozenset(
    {"dopri8", "dopri5", "bosh3", "fehlberg2", "adaptive_heun", "scipy_solver"}
)
_UNIFORM_STEP_ODE_METHODS = frozenset(
    {"explicit_adams", "implicit_adams", "fixed_adams"}
)


class _ValidatedArgumentParser(argparse.ArgumentParser):
    """ArgumentParser enforcing cross-flag constraints for discrete vs continuous runs."""

    def parse_known_args(self, args=None, namespace=None):
        parsed, extras = super().parse_known_args(args=args, namespace=namespace)
        if getattr(parsed, "cfg_scale", None) is None:
            parsed.cfg_scale = (
                0.0
                if (
                    getattr(parsed, "discrete_flow_matching", False)
                    or getattr(parsed, "class_drop_prob", 0.0) >= 1.0
                )
                else 0.2
            )
        elif (
            getattr(parsed, "discrete_flow_matching", False) and parsed.cfg_scale != 0.0
        ):
            self.error(
                "--cfg_scale must be 0.0 when --discrete_flow_matching is enabled "
                f"(got {parsed.cfg_scale})."
            )
        elif getattr(parsed, "class_drop_prob", 0.0) >= 1.0 and parsed.cfg_scale != 0.0:
            self.error(
                "--cfg_scale must be 0.0 when --class_drop_prob == 1.0 "
                f"(unconditional training has no trained class embeddings; got {parsed.cfg_scale})."
            )
        if (
            getattr(parsed, "edm_schedule", False)
            and not getattr(parsed, "discrete_flow_matching", False)
            and getattr(parsed, "ode_method", None) in _ADAPTIVE_ODE_METHODS
        ):
            self.error(
                "--edm_schedule specifies fixed step times and cannot be used with "
                f"adaptive ODE solver {parsed.ode_method!r}; use a fixed-step solver "
                "such as 'heun2', 'midpoint', or 'euler'."
            )
        if (
            getattr(parsed, "edm_schedule", False)
            and not getattr(parsed, "discrete_flow_matching", False)
            and getattr(parsed, "ode_method", None) in _UNIFORM_STEP_ODE_METHODS
        ):
            self.error(
                "--edm_schedule uses a non-uniform time grid and cannot be used with "
                f"uniform-step multi-step ODE solver {parsed.ode_method!r}; use a "
                "single-step solver such as 'heun2', 'midpoint', 'rk4', or 'euler'."
            )
        return parsed, extras


def get_args_parser(add_help: bool = True) -> argparse.ArgumentParser:
    parser = _ValidatedArgumentParser("Image Flow Matching training", add_help=add_help)
    parser.add_argument(
        "--batch_size",
        default=32,
        type=_positive_int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * world_size).",
    )
    parser.add_argument("--epochs", default=921, type=_non_negative_int)
    parser.add_argument(
        "--accum_iter",
        default=1,
        type=_positive_int,
        help="Gradient accumulation steps between optimizer updates.",
    )

    # Optimizer parameters
    parser.add_argument(
        "--lr", type=_positive_finite_float, default=1e-4, help="Learning rate."
    )
    parser.add_argument(
        "--optimizer_betas",
        nargs=2,
        type=_beta_float,
        default=[0.9, 0.95],
        help="AdamW beta1 and beta2 coefficients.",
    )
    parser.add_argument(
        "--decay_lr",
        action="store_true",
        help="Apply linear learning-rate decay over training epochs.",
    )
    parser.add_argument(
        "--class_drop_prob",
        type=_unit_interval_float,
        default=0.2,
        help="Probability of dropping class conditioning for classifier-free guidance.",
    )
    parser.add_argument(
        "--skewed_timesteps",
        action="store_true",
        help="Use skewed timestep sampling from EDM (https://arxiv.org/abs/2206.00364).",
    )
    parser.add_argument(
        "--edm_schedule",
        action="store_true",
        help="Use EDM sampling time discretization (https://arxiv.org/abs/2206.00364).",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Maintain and evaluate with Exponential Moving Average weights.",
    )

    # Dataset and output parameters
    parser.add_argument(
        "--dataset",
        default=SUPPORTED_DATASETS[0],
        type=str,
        choices=list(SUPPORTED_DATASETS),
        help="Dataset to train on.",
    )
    parser.add_argument(
        "--data_path",
        default="./data/image_generation",
        type=str,
        help="Path to dataset root folder.",
    )
    parser.add_argument(
        "--output_dir",
        default="./output_dir",
        help="Directory for checkpoints, logs, and snapshots (empty to disable saving).",
    )

    # Sampling and solver parameters
    parser.add_argument(
        "--ode_method",
        default="midpoint",
        choices=list(SOLVERS.keys()),
        help="ODE solver used for continuous flow sampling.",
    )
    parser.add_argument(
        "--ode_options",
        default='{"step_size": 0.01}',
        type=_parse_json_dict,
        help="JSON dict of ODE solver options (e.g. step_size, atol, rtol, nfe).",
    )
    parser.add_argument(
        "--sym",
        default=0.0,
        type=_non_negative_finite_float,
        help="Divergence-free coefficient for discrete flow sampling.",
    )
    parser.add_argument(
        "--sym_func",
        action="store_true",
        help="Use the default time-dependent divergence-free schedule for discrete sampling.",
    )
    parser.add_argument(
        "--sampling_dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Categorical sampling dtype for discrete flow sampling.",
    )
    parser.add_argument(
        "--cfg_scale",
        default=None,
        type=_finite_float,
        help="Classifier-free guidance scale for sampling (defaults to 0.2 for continuous models and 0.0 for discrete models).",
    )
    parser.add_argument(
        "--fid_samples",
        default=50000,
        type=_positive_int,
        help="Total number of synthetic samples for FID evaluation.",
    )
    parser.add_argument(
        "--discrete_flow_matching",
        action="store_true",
        help="Train a discrete flow matching model instead of continuous.",
    )
    parser.add_argument(
        "--discrete_fm_steps",
        default=1024,
        type=_min_int(2),
        help="Number of sampling steps for discrete flow matching (must be >= 2).",
    )
    parser.add_argument(
        "--time_factor",
        default=1.0,
        type=_positive_finite_float,
        help="Multiplier applied to continuous [0, 1] timesteps before sinusoidal embedding (defaults to 1.0 for compatibility with released checkpoints).",
    )

    # Runtime, checkpoint, and evaluation parameters
    parser.add_argument(
        "--device", default="cuda", help="Device for training and evaluation."
    )
    parser.add_argument("--seed", default=0, type=_non_negative_int)
    parser.add_argument(
        "--resume", default="", help="Checkpoint path or URL to resume."
    )
    parser.add_argument(
        "--start_epoch",
        default=0,
        type=_non_negative_int,
        metavar="N",
        help="Start epoch (updated automatically when resuming training).",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training and run evaluation once.",
    )
    parser.add_argument(
        "--eval_frequency",
        default=50,
        type=int,
        help="Run evaluation and checkpointing every N epochs (-1 to disable).",
    )
    parser.add_argument(
        "--compute_fid",
        action="store_true",
        help="Compute FID during evaluation (otherwise only saves snapshots).",
    )
    parser.add_argument(
        "--save_fid_samples",
        action="store_true",
        help="Save all generated FID images as PNG files.",
    )
    parser.add_argument("--num_workers", default=10, type=_non_negative_int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # Distributed training parameters
    parser.add_argument(
        "--world_size",
        default=1,
        type=_positive_int,
        help="Number of distributed processes.",
    )
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument(
        "--dist_url", default="env://", help="URL used to set up distributed training."
    )
    parser.add_argument(
        "--test_run",
        action="store_true",
        help="Run a single training update and one evaluation batch.",
    )

    return parser
