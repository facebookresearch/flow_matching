# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import math
import os
import pickle
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import omegaconf as _omegaconf
import torch
import torch.distributed as dist
from data import data
from flow_matching.loss import MixturePathGeneralizedKL

from logic import evaluate, flow, generate, training
from logic.state import CHECKPOINT_FORMAT_VERSION, TrainState
from model import Transformer
from omegaconf import OmegaConf
from torch import optim
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import GPT2TokenizerFast
from utils import checkpointing, logging
from utils.config_validation import validate_if_wandb_enabled

_MIN_FP32_EPS = float(torch.finfo(torch.float32).tiny)


def _is_valid_optim_eps(val: Any) -> bool:
    return (
        type(val) in (int, float) and math.isfinite(val) and float(val) >= _MIN_FP32_EPS
    )


def _open_cfg_dict(cfg: Any):
    open_dict_fn = getattr(_omegaconf, "open_dict", None)
    if (
        callable(open_dict_fn)
        and hasattr(OmegaConf, "is_config")
        and OmegaConf.is_config(cfg)
    ):
        return open_dict_fn(cfg)
    return nullcontext()


def _is_valid_schedule_value(key: str, val: Any) -> bool:
    if key == "fused":
        return type(val) is bool
    if key in ("warmup", "n_iters"):
        return type(val) is int and val >= (1 if key == "n_iters" else 0)
    if key in ("lr", "eta_min_ratio", "grad_clip"):
        if type(val) not in (int, float) or not math.isfinite(val):
            return False
        if key == "lr":
            return val >= 0.0
        if key == "eta_min_ratio":
            return 0.0 <= val <= 1.0
        return True
    return False


def _resolve_effective_optim_cfg(cfg: Any, ckpt_path: Any) -> None:
    """Resolve persisted schedule and optimizer fields before logging and AdamW init.

    Both TrainLogger metadata (including W&B config snapshots) and AdamW's AMP
    scaling flag (`_step_supports_amp_scaling`, fixed at construction from `fused`)
    must observe the effective resumed values rather than stale launch defaults.
    """
    path = Path(ckpt_path)
    if not path.is_file():
        return
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except (RuntimeError, EOFError, OSError, pickle.UnpicklingError, ValueError):
        return
    if not isinstance(loaded, dict):
        return
    version = loaded.get("checkpoint_version")
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        return
    saved_schedule = loaded.get("optim_schedule")
    explicit_optim_overrides = set(cfg.get("_resume_optim_overrides", ()))
    with _open_cfg_dict(cfg.optim):
        if isinstance(saved_schedule, dict):
            for key in (
                "lr",
                "warmup",
                "eta_min_ratio",
                "n_iters",
                "grad_clip",
                "fused",
            ):
                if key not in explicit_optim_overrides and key in saved_schedule:
                    val = saved_schedule[key]
                    if _is_valid_schedule_value(key, val):
                        cfg.optim[key] = val

        # Resolve persisted optimizer hyperparameters (weight_decay, eps, beta1, beta2)
        # and, for 3-field v2 checkpoints whose optim_schedule omitted `fused`, derive
        # effective `fused` from the saved optimizer param_groups[0].
        saved_opt = loaded.get("optimizer")
        if isinstance(saved_opt, dict):
            groups = saved_opt.get("param_groups")
            if isinstance(groups, list) and groups and isinstance(groups[0], dict):
                g0 = groups[0]
                if "fused" not in explicit_optim_overrides and (
                    not isinstance(saved_schedule, dict)
                    or "fused" not in saved_schedule
                ):
                    opt_fused = g0.get("fused")
                    if type(opt_fused) is bool:
                        cfg.optim["fused"] = opt_fused
                for field in ("weight_decay", "eps"):
                    if field not in explicit_optim_overrides and field in g0:
                        val = g0[field]
                        if field == "eps":
                            if _is_valid_optim_eps(val):
                                cfg.optim[field] = float(val)
                        elif (
                            type(val) in (int, float)
                            and math.isfinite(val)
                            and val >= 0.0
                        ):
                            cfg.optim[field] = float(val)
                betas = g0.get("betas")
                if isinstance(betas, (tuple, list)) and len(betas) == 2:
                    for idx, bname in enumerate(("beta1", "beta2")):
                        if bname not in explicit_optim_overrides:
                            bval = betas[idx]
                            if (
                                type(bval) in (int, float)
                                and math.isfinite(bval)
                                and 0.0 <= bval < 1.0
                            ):
                                cfg.optim[bname] = float(bval)


def _validate_and_normalize_optim_betas(cfg: Any) -> None:
    """Validate beta1/beta2 and eps types/ranges before setup, then normalize to float."""
    for bname in ("beta1", "beta2"):
        val = cfg.optim[bname]
        if (
            type(val) not in (int, float)
            or not math.isfinite(val)
            or not (0.0 <= val < 1.0)
        ):
            raise ValueError(
                f"optim.{bname} must be a finite number in [0.0, 1.0), got {val!r}."
            )
        cfg.optim[bname] = float(val)
    eps_val = cfg.optim["eps"]
    if not _is_valid_optim_eps(eps_val):
        raise ValueError(
            "optim.eps must be a finite number representable as a positive normal "
            f"float32 (>= {_MIN_FP32_EPS:g}), got {eps_val!r}."
        )
    cfg.optim["eps"] = float(eps_val)


def _build_optim_schedule_snapshot(cfg: Any) -> dict:
    return {
        "lr": float(cfg.optim.lr),
        "warmup": int(cfg.optim.warmup),
        "eta_min_ratio": float(cfg.optim.eta_min_ratio),
        "n_iters": int(cfg.optim.n_iters),
        "grad_clip": float(cfg.optim.grad_clip),
        "fused": bool(cfg.optim.fused),
    }


def _apply_resume_optim_state(
    cfg: Any,
    state: TrainState,
    optimizer: optim.Optimizer,
    orig_opt_hparams: list,
) -> None:
    """Restore persisted schedule/control fields unless overridden, then apply explicit optim overrides."""
    explicit_optim_overrides = set(cfg.get("_resume_optim_overrides", ()))
    if state.optim_schedule is not None:
        with _open_cfg_dict(cfg.optim):
            for sched_key in (
                "lr",
                "warmup",
                "eta_min_ratio",
                "n_iters",
                "grad_clip",
                "fused",
            ):
                if (
                    sched_key not in explicit_optim_overrides
                    and sched_key in state.optim_schedule
                    and _is_valid_schedule_value(
                        sched_key, state.optim_schedule[sched_key]
                    )
                ):
                    cfg.optim[sched_key] = state.optim_schedule[sched_key]
        state.optim_schedule = _build_optim_schedule_snapshot(cfg)
    if explicit_optim_overrides:
        for g, hparams in zip(optimizer.param_groups, orig_opt_hparams, strict=True):
            for field in ("lr", "eps", "weight_decay", "fused"):
                if field in explicit_optim_overrides and field in hparams:
                    g[field] = hparams[field]
            if (
                "beta1" in explicit_optim_overrides
                or "beta2" in explicit_optim_overrides
            ) and "betas" in g:
                cur_b1, cur_b2 = g["betas"]
                new_b1 = (
                    hparams["betas"][0]
                    if "beta1" in explicit_optim_overrides
                    else cur_b1
                )
                new_b2 = (
                    hparams["betas"][1]
                    if "beta2" in explicit_optim_overrides
                    else cur_b2
                )
                g["betas"] = (new_b1, new_b2)
    for g in optimizer.param_groups:
        if "eps" in g:
            g_eps = g["eps"]
            if not _is_valid_optim_eps(g_eps):
                raise ValueError(
                    "Restored optimizer param_group eps must be a positive normal "
                    f"float32 number (>= {_MIN_FP32_EPS:g}), got {g_eps!r}."
                )


def run_train(rank: int, cfg: OmegaConf) -> None:
    # Reading any cfg value below resolves interpolations and the checks echo bad
    # values: reject resolvers first whenever W&B may be enabled.
    validate_if_wandb_enabled(cfg, omegaconf_module=OmegaConf)
    raw_optimizer = (
        cfg.optim.get("optimizer", "AdamW")
        if hasattr(cfg.optim, "get")
        else getattr(cfg.optim, "optimizer", "AdamW")
    )
    if type(raw_optimizer) is not str or raw_optimizer != "AdamW":
        raise ValueError(
            f"Unsupported optim.optimizer {raw_optimizer!r}; only 'AdamW' is supported."
        )

    torch.manual_seed(cfg.training.seed + rank)

    # Logging and configuration
    work_dirs = checkpointing.get_work_dirs(work_dir=cfg.work_dir, rank=rank)
    # Resolve persisted schedule and optimizer settings before logger init and
    # AdamW construction so logged metadata matches the effective resumed run.
    _resolve_effective_optim_cfg(cfg, work_dirs.checkpoint)
    _validate_and_normalize_optim_betas(cfg)

    raw_eval_perplexity = (
        cfg.eval.get("perplexity", True)
        if hasattr(cfg.eval, "get")
        else getattr(cfg.eval, "perplexity", True)
    )
    if type(raw_eval_perplexity) is not bool:
        raise ValueError(
            f"eval.perplexity must be a bool, got {raw_eval_perplexity!r}."
        )
    eval_perplexity = raw_eval_perplexity
    raw_enable_wandb = (
        cfg.logging.get("enable_wandb", False)
        if hasattr(cfg.logging, "get")
        else getattr(cfg.logging, "enable_wandb", False)
    )
    if type(raw_enable_wandb) is not bool:
        raise ValueError(
            f"logging.enable_wandb must be a bool, got {raw_enable_wandb!r}."
        )
    for freq_name, freq_val in (
        ("logging.log_freq", cfg.logging.log_freq),
        ("training.eval_freq", cfg.training.eval_freq),
        ("training.snapshot", cfg.training.snapshot),
        ("optim.log_lr_every", cfg.optim.log_lr_every),
    ):
        if type(freq_val) is not int or freq_val <= 0:
            raise ValueError(
                f"{freq_name} must be a positive integer, got {freq_val!r}."
            )
    if eval_perplexity and (
        type(cfg.training.perplexity_freq) is not int
        or cfg.training.perplexity_freq <= 0
    ):
        raise ValueError(
            "training.perplexity_freq must be a positive integer when "
            f"eval.perplexity is enabled, got {cfg.training.perplexity_freq!r}."
        )

    logger = logging.TrainLogger(log_dir=work_dirs.root, rank=rank, cfg=cfg)
    train_iter: Any = None
    eval_iter: Any = None
    failed = False
    try:
        # Validate flow path, loss, and source distribution after TrainLogger's
        # W&B resolver check and before tokenizer/model/dataset downloads.
        path = flow.get_path(
            scheduler_type=cfg.flow.scheduler_type, exponent=cfg.flow.exponent
        )
        loss_fn = flow.get_loss_function(
            loss_function=cfg.flow.loss_function, path=path
        )
        # Elbo may have singularity at 1
        time_epsilon = 1e-3 if isinstance(loss_fn, MixturePathGeneralizedKL) else 0.0
        flow.get_source_distribution(
            source_distribution=cfg.flow.source_distribution, vocab_size=1
        )

        logger.info(work_dirs)
        logger.info(cfg)

        device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
        logger.log_devices(device=device, logger=logger)

        # Data
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        vocab_size = tokenizer.vocab_size

        source_distribution = flow.get_source_distribution(
            source_distribution=cfg.flow.source_distribution, vocab_size=vocab_size
        )

        # Model initialization
        model = Transformer(
            config=cfg.model, vocab_size=vocab_size, masked=source_distribution.masked
        ).to(device)

        num_parameters = sum(p.numel() for p in model.parameters())
        logger.info(f"Number of parameters in the model: {num_parameters}")

        ddp_device_ids = [rank] if device.type == "cuda" else None
        model = DDP(model, static_graph=True, device_ids=ddp_device_ids)
        logger.info(model)

        # Optimizer initialization
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.optim.lr,
            betas=(cfg.optim.beta1, cfg.optim.beta2),
            eps=cfg.optim.eps,
            weight_decay=cfg.optim.weight_decay,
            fused=cfg.optim.fused,
        )
        logger.info(f"Optimizer: {optimizer}")
        # Transformer uses CUDA bfloat16 autocast (same dynamic range as float32),
        # so GradScaler must stay disabled to avoid silently skipped optimizer
        # steps when scaled gradients overflow at high scale (up to 2**127).
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        logger.info(f"Scaler: {scaler}")

        data_state = data.get_data_state(config=cfg)

        # Train state
        orig_opt_hparams = [
            {k: g[k] for k in ("lr", "betas", "eps", "weight_decay", "fused") if k in g}
            for g in optimizer.param_groups
        ]
        state = TrainState(
            model=model,
            optimizer=optimizer,
            step=1,
            data_state=data_state,
            scaler=scaler,
            optim_schedule=_build_optim_schedule_snapshot(cfg),
        )
        state.restore_checkpoint(
            ckpt_dir=work_dirs.checkpoint,
            device=device,
            rank=rank,
            require_exists=bool(
                cfg.get("require_resume_checkpoint", False)
                or cfg.get("load_dir", False)
            ),
        )
        _apply_resume_optim_state(cfg, state, optimizer, orig_opt_hparams)
        if optimizer.param_groups:
            g0 = optimizer.param_groups[0]
            logger.info(
                "Effective optimizer param_group[0]: "
                f"lr={g0.get('lr')}, weight_decay={g0.get('weight_decay')}, "
                f"betas={g0.get('betas')}, eps={g0.get('eps')}, fused={g0.get('fused')}"
            )

        train_iter, eval_iter = data.get_data_loaders(config=cfg, data_state=data_state)

        if cfg.model.compile:
            state.compile_model()
            torch.set_float32_matmul_precision("high")

        num_train_steps = cfg.optim.n_iters
        if state.step > num_train_steps:
            getattr(logger, "warning", logger.info)(
                f"Resumed step ({state.step}) > optim.n_iters ({num_train_steps}); "
                "nothing to train. Pass a larger optim.n_iters to continue training."
            )
        logger.info(f"Starting training loop at step {state.step}.")

        train_loss_values = []

        last_saved_step = state.step - 1

        while state.step <= num_train_steps:
            loss = training.step(
                loss_fn=loss_fn,
                path=path,
                state=state,
                scaler=scaler,
                iterator=train_iter,
                optim_params=cfg.optim,
                device=device,
                source_distribution=source_distribution,
                logger=logger,
                training=True,
                time_epsilon=time_epsilon,
            )

            train_loss_values.append(loss)

            # Train logging
            if state.step % cfg.logging.log_freq == 0:
                agg_train_loss_values = _all_reduce_mean(
                    torch.tensor(train_loss_values, device=device).mean()
                )
                logger.log_metric(
                    value=agg_train_loss_values.item(),
                    name="Loss",
                    stage="Train",
                    step=state.step,
                )

                train_loss_values = []

            # Evaluation loss
            if state.step % cfg.training.eval_freq == 0:
                logger.info("Evaluating loss...", step=state.step)

                eval_loss = training.step(
                    state=state,
                    loss_fn=loss_fn,
                    path=path,
                    scaler=scaler,
                    iterator=eval_iter,
                    device=device,
                    source_distribution=source_distribution,
                    logger=logger,
                    training=False,
                    time_epsilon=time_epsilon,
                )

                eval_loss = _all_reduce_mean(eval_loss)
                logger.log_metric(
                    value=eval_loss.item(),
                    name="Loss",
                    stage="Evaluation",
                    step=state.step,
                )

            # Generation & perplexity
            if eval_perplexity and state.step % cfg.training.perplexity_freq == 0:
                state.eval()

                logger.info("Generating text...", step=state.step)

                samples = generate.generate_samples(
                    model=state.model,
                    step=state.step,
                    sample_dir=work_dirs.samples,
                    vocab_size=vocab_size,
                    tokenizer=tokenizer,
                    rank=rank,
                    device=device,
                    path=path,
                    source_distribution=source_distribution,
                    sample_batch_size=cfg.eval.sample_batch_size,
                    sequence_length=cfg.model.length,
                    sampling_steps=cfg.flow.sampling_steps,
                    time_epsilon=time_epsilon,
                    verbose=(rank == 0),
                )

                perplexity = _all_reduce_mean(
                    evaluate.compute_perplexity(
                        samples=samples,
                        perplexity_batch_size=cfg.eval.perplexity_batch_size,
                    )
                )
                logger.log_metric(
                    value=perplexity.item(),
                    name="Perplexity",
                    stage="Evaluation",
                    step=state.step,
                )

                entropy = _all_reduce_mean(evaluate.compute_entropy(samples=samples))

                logger.log_metric(
                    value=entropy.item(),
                    name="Entropy",
                    stage="Evaluation",
                    step=state.step,
                )

                dist.barrier()

            completed_step = state.step
            state.step = completed_step + 1

            # Save after evaluation with state.step pointing to the next step to execute.
            if completed_step % cfg.training.snapshot == 0:
                logger.info("Saving checkpoint...", step=completed_step)

                _save_checkpoint_with_rng(
                    state=state,
                    ckpt_dir=work_dirs.checkpoint,
                    rank=rank,
                    device=device,
                )
                last_saved_step = completed_step

        if last_saved_step < num_train_steps:
            # Every rank exits the training loop with the same last_saved_step, so
            # gather per-rank RNG states for the final non-periodic checkpoint too.
            state.step = num_train_steps + 1
            if rank == 0:
                logger.info("Saving final checkpoint...", step=num_train_steps)

            _save_checkpoint_with_rng(
                state=state,
                ckpt_dir=work_dirs.checkpoint,
                rank=rank,
                device=device,
            )
    except BaseException:
        failed = True
        logger.finish(exit_code=1)
        raise
    finally:
        close_err: Any = None
        for loader_iter in (train_iter, eval_iter):
            close_fn = getattr(loader_iter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except BaseException as exc:
                    if close_err is None:
                        close_err = exc
        if close_err is not None and not failed:
            logger.finish(exit_code=1)
            raise close_err
    logger.finish()


def _save_checkpoint_with_rng(
    state: TrainState, ckpt_dir: Path, rank: int, device: torch.device
) -> None:
    save_kwargs: Dict[str, Any] = {}
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        local_cuda_rng = None
        if torch.cuda.is_available():
            local_cuda_rng = (
                torch.cuda.get_rng_state(device=device)
                if device.type == "cuda"
                else torch.cuda.get_rng_state()
            )
        local_rng = {
            "cpu": torch.get_rng_state(),
            "cuda": local_cuda_rng,
        }
        rank_rng_states: List[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(rank_rng_states, local_rng)
        save_kwargs["rank_rng_states"] = rank_rng_states
    state.save_checkpoint(ckpt_dir=ckpt_dir, rank=rank, **save_kwargs)


def _all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(tensor, dist.ReduceOp.SUM)
    return tensor / dist.get_world_size()


def setup(rank: int, world_size: int, port: int) -> None:
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        n_cuda = torch.cuda.device_count()
        if world_size > n_cuda or not (0 <= rank < n_cuda):
            raise RuntimeError(
                f"Requested world_size={world_size} (rank={rank}), but only "
                f"{n_cuda} CUDA device(s) are available; pass compute.ngpus={n_cuda} "
                "(or fewer) for this host."
            )
        torch.cuda.set_device(rank)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    timeout = datetime.timedelta(minutes=30)
    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timeout)


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _restore_master_env(prev_addr: Any, prev_port: Any) -> None:
    if prev_addr is None:
        os.environ.pop("MASTER_ADDR", None)
    else:
        os.environ["MASTER_ADDR"] = prev_addr
    if prev_port is None:
        os.environ.pop("MASTER_PORT", None)
    else:
        os.environ["MASTER_PORT"] = prev_port


def run_mp_training(rank: int, world_size: int, cfg: OmegaConf, port: int) -> None:
    prev_addr = os.environ.get("MASTER_ADDR")
    prev_port = os.environ.get("MASTER_PORT")
    initialized_here = False
    try:
        setup(rank=rank, world_size=world_size, port=port)
        initialized_here = True
        run_train(rank=rank, cfg=cfg)
    finally:
        if initialized_here:
            cleanup()
        _restore_master_env(prev_addr, prev_port)
