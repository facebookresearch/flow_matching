# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# A script to run multinode training with submitit.
# --------------------------------------------------------

import argparse
import logging
import os
import sys
import uuid
from pathlib import Path

import submitit
import train
from training.load_and_save import _serialized_args

logger = logging.getLogger(__name__)


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected an integer, got {raw!r}.") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {val}.")
    return val


def parse_args() -> argparse.Namespace:
    trainer_parser = train.get_args_parser(add_help=False)
    parser = type(trainer_parser)(
        description="Submitit SLURM launcher for flow_matching image training.",
        parents=[trainer_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ngpus",
        default=8,
        type=_positive_int,
        help="Number of GPUs to request on each node.",
    )
    parser.add_argument(
        "--nodes", default=8, type=_positive_int, help="Number of nodes to request."
    )
    parser.add_argument(
        "--timeout",
        default=4320,
        type=_positive_int,
        help="Duration of the job in minutes.",
    )
    parser.add_argument(
        "--job_dir", default="", type=str, help="Job dir. Leave empty for automatic."
    )
    parser.add_argument(
        "--shared_dir",
        default="./checkpoints",
        type=str,
        help="Shared directory visible across cluster nodes for checkpoints and DDP init.",
    )
    parser.add_argument(
        "--partition", default="", type=str, help="SLURM partition where to submit."
    )
    parser.add_argument(
        "--constraint",
        default="",
        type=str,
        help="SLURM constraint (e.g. ampere80gb).",
    )
    parser.add_argument(
        "--comment", default="", type=str, help="Comment to pass to scheduler."
    )
    parser.add_argument("--qos", default="", type=str, help="SLURM QOS.")
    parser.add_argument("--account", default="", type=str, help="SLURM account.")
    parser.add_argument(
        "--exclude",
        default="",
        type=str,
        help="Exclude certain nodes from the SLURM job.",
    )
    return parser.parse_args()


def get_shared_folder(shared_dir: str) -> Path:
    user = os.getenv("USER") or "user"
    if (
        user in (".", "..")
        or os.sep in user
        or (os.altsep is not None and os.altsep in user)
        or "\x00" in user
        or Path(user).is_absolute()
    ):
        raise ValueError(
            f"Unsafe USER environment value for path construction: {user!r}"
        )
    base = Path(shared_dir).resolve()
    if base.is_dir():
        p = base / user / "experiments"
        p.mkdir(parents=True, exist_ok=True)
        return p
    raise RuntimeError(
        f"Shared folder does not exist: {shared_dir}. "
        f"Create it first (e.g. `mkdir -p {shared_dir}`) or pass an existing --shared_dir."
    )


def get_init_file(shared_dir: str) -> Path:
    # Init file must not exist, but its parent dir must exist.
    shared_folder = get_shared_folder(shared_dir)
    init_file = shared_folder / f"{uuid.uuid4().hex}_init"
    if init_file.exists():
        init_file.unlink()
    return init_file


def get_init_url(shared_dir: str) -> str:
    init_file = get_init_file(shared_dir)
    if os.name == "nt":
        return init_file.as_uri()
    path_str = os.fspath(init_file)
    if "?" in path_str or "#" in path_str:
        raise ValueError(
            "PyTorch file:// rendezvous does not support '?' or '#' in --shared_dir: "
            f"{shared_dir!r}"
        )
    return f"file://{path_str}"


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args

    def __call__(self) -> None:
        self._setup_gpu_args()
        train.main(self.args)

    def checkpoint(self):
        self.args.dist_url = get_init_url(self.args.shared_dir)
        if self.args.output_dir:
            checkpoint_file = os.path.join(self.args.output_dir, "checkpoint.pth")
            if os.path.exists(checkpoint_file) and not self.args.eval_only:
                self.args.resume = checkpoint_file
        logger.info(
            "Requeuing job with args: %s",
            argparse.Namespace(**_serialized_args(self.args)),
        )
        empty_trainer = type(self)(self.args)
        return submitit.helpers.DelayedSubmission(empty_trainer)

    def _setup_gpu_args(self) -> None:
        job_env = submitit.JobEnvironment()
        self.args.output_dir = str(self.args.output_dir).replace(
            "%j", str(job_env.job_id)
        )
        self.args.gpu = job_env.local_rank
        self.args.rank = job_env.global_rank
        self.args.world_size = job_env.num_tasks
        logger.info(
            "Process group: %d tasks, rank: %d",
            job_env.num_tasks,
            job_env.global_rank,
        )


def main() -> None:
    args = parse_args()
    args.shared_dir = str(Path(args.shared_dir).resolve())
    if args.job_dir == "":
        args.job_dir = str(get_shared_folder(args.shared_dir) / "%j")

    executor = submitit.AutoExecutor(folder=args.job_dir, slurm_max_num_timeout=30)

    kwargs = {}
    if args.partition:
        kwargs["slurm_partition"] = args.partition
    if args.constraint:
        kwargs["slurm_constraint"] = args.constraint
    if args.comment:
        kwargs["slurm_comment"] = args.comment
    if args.qos:
        kwargs["slurm_qos"] = args.qos
    if args.account:
        kwargs["slurm_account"] = args.account
    if args.exclude:
        kwargs["slurm_exclude"] = args.exclude

    executor.update_parameters(
        name="flow_matching",
        mem_gb=40 * args.ngpus,
        gpus_per_node=args.ngpus,
        tasks_per_node=args.ngpus,
        cpus_per_task=10,
        nodes=args.nodes,
        timeout_min=args.timeout,
        slurm_signal_delay_s=120,
        **kwargs,
    )

    args.dist_url = get_init_url(args.shared_dir)
    if args.output_dir == "./output_dir":
        args.output_dir = args.job_dir

    # Ensure submitit worker subprocesses launched from outside examples/image/
    # can resolve local modules ('train', 'models', 'training') during unpickling,
    # while restoring the caller's os.environ immediately after submission.
    script_dir = str(Path(__file__).resolve().parent)
    prev_pp = os.environ.get("PYTHONPATH")
    pp_entries = prev_pp.split(os.pathsep) if prev_pp else []
    changed_pp = script_dir not in pp_entries
    if changed_pp:
        os.environ["PYTHONPATH"] = os.pathsep.join([script_dir, *pp_entries])
    try:
        trainer = Trainer(args)
        job = executor.submit(trainer)
    finally:
        if changed_pp:
            if prev_pp is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prev_pp
    resolved_out = str(args.output_dir).replace("%j", str(job.job_id))
    logger.info("Submitted job %s (output_dir: %s)", job.job_id, resolved_out)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
