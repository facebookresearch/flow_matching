# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import gc
import logging
import math
import re
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Union

import PIL.Image
import torch
import torch.distributed as dist
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import ModelWrapper
from models.discrete_unet import DiscreteUNetModel
from models.ema import EMA
from torch.nn.modules import Module
from torch.nn.parallel import DistributedDataParallel
from torchvision.utils import save_image
from training import distributed_mode
from training.edm_time_discretization import (
    get_time_discretization,
    validate_edm_options,
)
from training.train_loop import MASK_TOKEN, VOCAB_SIZE

logger = logging.getLogger(__name__)

PRINT_FREQUENCY = 50
_ADAPTIVE_ODE_METHODS = frozenset(
    {"dopri8", "dopri5", "bosh3", "fehlberg2", "adaptive_heun", "scipy_solver"}
)
_UNIFORM_STEP_ODE_METHODS = frozenset(
    {"explicit_adams", "implicit_adams", "fixed_adams"}
)


def _validate_positive_finite_float(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(
            f"'{name}' in --ode_options must be a positive finite number, got {value!r}."
        )
    return float(value)


def validate_ode_options(ode_options: Mapping[str, Any]) -> None:
    """Validate --ode_options when --edm_schedule is disabled."""
    if not isinstance(ode_options, Mapping):
        raise ValueError(
            f"--ode_options must be a mapping, got {type(ode_options).__name__}."
        )
    if "nfe" in ode_options:
        raise ValueError(
            "'nfe' in --ode_options is only used with --edm_schedule; "
            "pass --edm_schedule or specify 'step_size'."
        )
    unknown_keys = sorted(set(ode_options.keys()) - {"step_size", "atol", "rtol"})
    if unknown_keys:
        raise ValueError(
            f"Unsupported key(s) in --ode_options: {unknown_keys}. "
            "Supported keys without --edm_schedule are 'step_size', 'atol', and 'rtol'."
        )
    for key in ("step_size", "atol", "rtol"):
        if key in ode_options and (key != "step_size" or ode_options[key] is not None):
            _validate_positive_finite_float(key, ode_options[key])


def validate_discrete_fm_steps(steps: Any) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError(f"discrete_fm_steps must be an integer >= 2, got {steps!r}.")
    return steps


def _default_sym_func(t: torch.Tensor) -> torch.Tensor:
    return 12.0 * torch.pow(t, 2.0) * torch.pow(1.0 - t, 0.25)


class CFGScaledModel(ModelWrapper):
    def __init__(self, model: Module):
        super().__init__(model)
        self.nfe_counter = 0

    def _unwrap_inner_model(self) -> Module:
        module = (
            self.model.module
            if isinstance(self.model, DistributedDataParallel)
            else self.model
        )
        return module.model if isinstance(module, EMA) else module

    def _is_discrete(self) -> bool:
        return isinstance(self._unwrap_inner_model(), DiscreteUNetModel)

    def _is_class_conditional(self) -> bool:
        return getattr(self._unwrap_inner_model(), "num_classes", None) is not None

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cfg_scale: float,
        label: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_discrete = self._is_discrete()
        if cfg_scale != 0.0 and is_discrete:
            raise ValueError(
                "CFG scaling does not work for the logit outputs of discrete models. "
                f"Got cfg_scale={cfg_scale} and model {type(self.model)}."
            )
        if t.ndim == 0:
            t_batch = t.to(device=x.device).expand(x.shape[0])
        else:
            t_batch = t.to(device=x.device)

        use_autocast = x.device.type == "cuda"
        cond_extra: Dict[str, torch.Tensor] = {} if label is None else {"label": label}
        apply_cfg = (
            cfg_scale != 0.0 and label is not None and self._is_class_conditional()
        )
        with torch.amp.autocast(
            device_type=x.device.type, enabled=use_autocast
        ), torch.no_grad():
            conditional = self.model(x, t_batch, extra=cond_extra)
            unconditional = self.model(x, t_batch, extra={}) if apply_cfg else None

        self.nfe_counter += 1
        # Combine CFG in float32 so large FP16 velocities cannot overflow to inf - inf = NaN.
        conditional = conditional.to(dtype=torch.float32)
        if apply_cfg and unconditional is not None:
            unconditional = unconditional.to(dtype=torch.float32)
            result = (1.0 + cfg_scale) * conditional - cfg_scale * unconditional
        else:
            result = conditional
        if is_discrete:
            # Exclude source-only MASK_TOKEN from the target posterior p_{1|t} so sampling
            # never emits MASK_TOKEN (which would otherwise be clamped to pixel value 255).
            if result.shape[-1] == VOCAB_SIZE:
                result = result.clone()
                result[..., MASK_TOKEN] = float("-inf")
            return torch.softmax(result, dim=-1)
        return result

    def reset_nfe_counter(self) -> None:
        self.nfe_counter = 0

    def get_nfe(self) -> int:
        return self.nfe_counter


def _build_solver(
    cfg_scaled_model: CFGScaledModel, device: torch.device, args: Namespace
) -> Union[MixtureDiscreteEulerSolver, ODESolver]:
    if args.discrete_flow_matching:
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=3.0))
        source_p = torch.zeros(VOCAB_SIZE, dtype=torch.float32, device=device)
        source_p[MASK_TOKEN] = 1.0
        return MixtureDiscreteEulerSolver(
            model=cfg_scaled_model,
            path=path,
            vocabulary_size=VOCAB_SIZE,
            source_distribution_p=source_p,
        )
    return ODESolver(velocity_model=cfg_scaled_model)


def _sample_batch(
    solver: Union[MixtureDiscreteEulerSolver, ODESolver],
    sample_shape: torch.Size,
    labels: torch.Tensor,
    device: torch.device,
    args: Namespace,
) -> torch.Tensor:
    # When a model was trained unconditionally (--class_drop_prob 1.0), class
    # embeddings never receive gradients: reject non-zero CFG scale and pass
    # label=None so CFGScaledModel evaluates the trained unconditional branch.
    is_uncond = float(getattr(args, "class_drop_prob", 0.0)) >= 1.0
    if is_uncond and args.cfg_scale != 0.0:
        raise ValueError(
            "--cfg_scale must be 0.0 when class_drop_prob >= 1.0 "
            f"(got cfg_scale={args.cfg_scale})."
        )
    effective_labels: Optional[torch.Tensor] = None if is_uncond else labels
    if args.discrete_flow_matching:
        if not isinstance(solver, MixtureDiscreteEulerSolver):
            raise TypeError(
                f"Expected MixtureDiscreteEulerSolver, got {type(solver).__name__}."
            )
        steps = validate_discrete_fm_steps(args.discrete_fm_steps)
        x_0 = torch.full(sample_shape, MASK_TOKEN, dtype=torch.long, device=device)
        div_free = _default_sym_func if args.sym_func else args.sym
        dtype = torch.float64 if args.sampling_dtype == "float64" else torch.float32
        samples = solver.sample(
            x_init=x_0,
            step_size=1.0 / steps,
            verbose=False,
            div_free=div_free,
            dtype_categorical=dtype,
            label=effective_labels,
            cfg_scale=args.cfg_scale,
        )
        return samples.clamp(0, 255).to(torch.float32) / 255.0

    if not isinstance(solver, ODESolver):
        raise TypeError(f"Expected ODESolver, got {type(solver).__name__}.")
    ode_opts = args.ode_options
    x_0 = torch.randn(sample_shape, dtype=torch.float32, device=device)
    if args.edm_schedule:
        if args.ode_method in _ADAPTIVE_ODE_METHODS:
            raise ValueError(
                f"--edm_schedule specifies fixed step times and cannot be used with "
                f"adaptive ODE solver {args.ode_method!r}; use a fixed-step solver "
                "such as 'heun2', 'midpoint', or 'euler'."
            )
        if args.ode_method in _UNIFORM_STEP_ODE_METHODS:
            raise ValueError(
                f"--edm_schedule uses a non-uniform time grid and cannot be used with "
                f"uniform-step multi-step ODE solver {args.ode_method!r}; use a "
                "single-step solver such as 'heun2', 'midpoint', 'rk4', or 'euler'."
            )
        nfe = validate_edm_options(ode_opts)
        time_grid = get_time_discretization(nfes=nfe).to(device=device)
        step_size = None
    else:
        validate_ode_options(ode_opts)
        time_grid = torch.tensor([0.0, 1.0], device=device)
        # Adaptive torchdiffeq solvers ignore step_size and emit a UserWarning if passed.
        step_size = (
            None
            if args.ode_method in _ADAPTIVE_ODE_METHODS
            else ode_opts.get("step_size")
        )

    samples = solver.sample(
        time_grid=time_grid,
        x_init=x_0,
        method=args.ode_method,
        return_intermediates=False,
        atol=ode_opts.get("atol", 1e-5),
        rtol=ode_opts.get("rtol", 1e-5),
        step_size=step_size,
        label=effective_labels,
        cfg_scale=args.cfg_scale,
    )
    # Map [-1, 1] -> quantized [0, 1].
    samples = torch.clamp(samples * 0.5 + 0.5, min=0.0, max=1.0)
    return torch.floor(samples * 255.0) / 255.0


_FID_SAMPLE_NAME_RE = re.compile(
    r"(?:0|[1-9][0-9]*)_(?:0|[1-9][0-9]*)_(?:0|[1-9][0-9]*)\.png"
)


def _save_fid_images(
    synthetic_samples: torch.Tensor, output_dir: str, data_iter_step: int
) -> List[str]:
    image_dir = Path(output_dir) / "fid_samples"
    image_dir.mkdir(parents=True, exist_ok=True)
    images_np = (
        (synthetic_samples * 255.0)
        .clip(0, 255)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    rank = distributed_mode.get_rank()
    written: List[str] = []
    for batch_index, image_np in enumerate(images_np):
        name = f"{rank}_{data_iter_step}_{batch_index}.png"
        PIL.Image.fromarray(image_np, "RGB").save(image_dir / name)
        written.append(name)
    return written


def _prune_stale_fid_images(output_dir: str, local_written: Set[str]) -> None:
    """Remove only prior generated `<rank>_<step>_<idx>.png` files after new samples exist."""
    if distributed_mode.is_dist_avail_and_initialized():
        gathered: List[Optional[List[str]]] = [None] * distributed_mode.get_world_size()
        dist.all_gather_object(gathered, sorted(local_written))
        all_written: Set[str] = set()
        for names in gathered:
            if names:
                all_written.update(names)
    else:
        all_written = set(local_written)
    if not all_written:
        return
    if distributed_mode.is_main_process():
        fid_dir = Path(output_dir) / "fid_samples"
        # Never prune through a symlinked fid_samples directory: its target may
        # hold samples from other runs with the same <rank>_<step>_<idx> names.
        try:
            if fid_dir.is_dir() and not fid_dir.is_symlink():
                for entry in fid_dir.iterdir():
                    if (
                        _FID_SAMPLE_NAME_RE.fullmatch(entry.name)
                        and entry.name not in all_written
                    ):
                        try:
                            if entry.is_file():
                                entry.unlink()
                        except OSError:
                            pass
        except OSError:
            pass
    if distributed_mode.is_dist_avail_and_initialized():
        dist.barrier()


def eval_model(
    model: Module,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    fid_samples: int,
    args: Namespace,
) -> Dict[str, float]:
    gc.collect()
    # Unwrap DDP during eval so uneven per-rank sample counts do not deadlock DDP.
    eval_module = model.module if isinstance(model, DistributedDataParallel) else model
    cfg_scaled_model = CFGScaledModel(model=eval_module)
    cfg_scaled_model.train(False)

    solver = _build_solver(cfg_scaled_model, device, args)

    fid_metric = None
    if args.compute_fid:
        from torchmetrics.image.fid import FrechetInceptionDistance

        fid_metric = FrechetInceptionDistance(normalize=True).to(
            device=device, non_blocking=True
        )
        # Initialize orig_dtype so ranks whose unpadded real shard is empty
        # (2 <= len(dataset) < world_size) can still participate in compute().
        if not hasattr(fid_metric, "orig_dtype"):
            fid_metric.orig_dtype = torch.float32

    should_save_fid = bool(args.save_fid_samples and args.output_dir)
    need_full_generation = fid_metric is not None or should_save_fid
    num_real = 0
    num_synthetic = 0
    snapshots_saved = False
    last_sample_shape = None
    last_labels = None
    last_step = -1
    try:
        num_batches = len(data_loader)
    except TypeError:
        num_batches = None
    if args.output_dir and distributed_mode.is_main_process():
        (Path(args.output_dir) / "snapshots").mkdir(parents=True, exist_ok=True)
    written_fid_names: Set[str] = set()

    for data_iter_step, (samples, labels) in enumerate(data_loader):
        last_step = data_iter_step
        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        last_sample_shape = samples.shape
        last_labels = labels
        if fid_metric is not None:
            fid_metric.update(samples, real=True)
            num_real += samples.shape[0]

        if num_synthetic < fid_samples:
            cfg_scaled_model.reset_nfe_counter()
            cur_batch = min(samples.shape[0], fid_samples - num_synthetic)
            gen_shape = torch.Size((cur_batch, *samples.shape[1:]))
            synthetic_samples = _sample_batch(
                solver=solver,
                sample_shape=gen_shape,
                labels=labels[:cur_batch],
                device=device,
                args=args,
            )
            logger.info(
                "%d samples generated in %d evaluations.",
                cur_batch,
                cfg_scaled_model.get_nfe(),
            )
            if fid_metric is not None:
                fid_metric.update(synthetic_samples, real=False)
            num_synthetic += synthetic_samples.shape[0]

            if (
                not snapshots_saved
                and args.output_dir
                and distributed_mode.is_main_process()
            ):
                save_image(
                    synthetic_samples,
                    fp=Path(args.output_dir)
                    / "snapshots"
                    / f"{epoch}_{data_iter_step}.png",
                )
                snapshots_saved = True

            if should_save_fid:
                written_fid_names.update(
                    _save_fid_images(synthetic_samples, args.output_dir, data_iter_step)
                )

        if fid_metric is None:
            if not should_save_fid or num_synthetic >= fid_samples or args.test_run:
                break
            continue

        if data_iter_step % PRINT_FREQUENCY == 0:
            gc.collect()
            logger.info(
                "Evaluating [%d/%s] samples generated [%d/%d]",
                data_iter_step,
                num_batches if num_batches is not None else "?",
                num_synthetic,
                fid_samples,
            )

        if args.test_run:
            break

    # If any rank received an empty real shard under multi-rank unpadded sharding,
    # check via a single scalar all_reduce and gather only bounded last_labels
    # when an empty rank actually exists (zero per-batch D2H syncs on normal runs).
    global_fallback_labels = None
    fallback_label_offset = 0
    if (
        need_full_generation
        and not args.test_run
        and distributed_mode.is_dist_avail_and_initialized()
    ):
        empty_flag = torch.tensor(
            [1 if last_sample_shape is None else 0], dtype=torch.long, device=device
        )
        dist.all_reduce(empty_flag, op=dist.ReduceOp.SUM)
        if int(empty_flag.item()) > 0:
            local_meta = (
                (
                    tuple(int(d) for d in last_sample_shape),
                    last_labels.detach().cpu().tolist(),
                    int(fid_samples),
                )
                if last_sample_shape is not None and last_labels is not None
                else (None, None, int(fid_samples))
            )
            gathered_meta = [None] * distributed_mode.get_world_size()
            dist.all_gather_object(gathered_meta, local_meta)
            if last_sample_shape is None:
                my_rank = distributed_mode.get_rank()
                all_labels: List[int] = []
                emitted_counts: Dict[int, int] = {}
                max_batch = 0
                spatial_shape = None
                empty_ranks: List[tuple] = []
                for r_idx, item in enumerate(gathered_meta):
                    if item is None:
                        continue
                    shape_tuple, lbl_list, rank_quota = item
                    if shape_tuple is None:
                        empty_ranks.append((r_idx, int(rank_quota)))
                    else:
                        if spatial_shape is None:
                            spatial_shape = shape_tuple[1:]
                        max_batch = max(max_batch, shape_tuple[0])
                        all_labels.extend(lbl_list)
                        for lbl in lbl_list:
                            emitted_counts.setdefault(lbl, 0)
                        for i in range(int(rank_quota)):
                            lbl = lbl_list[i % len(lbl_list)]
                            emitted_counts[lbl] = emitted_counts.get(lbl, 0) + 1
                if spatial_shape is not None and all_labels:
                    # Deterministically assign each empty rank's quota by picking the
                    # global label with the lowest current emitted count across ranks.
                    unique_labels = list(dict.fromkeys(all_labels))
                    my_assigned: List[int] = []
                    for r_idx, rank_quota in empty_ranks:
                        assigned_for_rank: List[int] = []
                        for _ in range(rank_quota):
                            best = min(
                                unique_labels, key=lambda c: emitted_counts.get(c, 0)
                            )
                            emitted_counts[best] = emitted_counts.get(best, 0) + 1
                            assigned_for_rank.append(best)
                        if r_idx == my_rank:
                            my_assigned = assigned_for_rank
                    # Keep empty-rank batch size bounded to observed per-rank batch size.
                    last_sample_shape = torch.Size((max_batch, *spatial_shape))
                    global_fallback_labels = torch.tensor(
                        my_assigned if my_assigned else all_labels,
                        dtype=torch.long,
                        device=device,
                    )
                    fallback_label_offset = 0
                    last_labels = global_fallback_labels

    # If fid_samples exceeds the dataset pass length, re-iterate data_loader for
    # synthetic generation only (keeping full batch sizes and label diversity,
    # without adding duplicate real samples). Fall back to the last seen batch
    # only if data_loader is a single-pass exhausted iterator.
    extra_step = last_step + 1
    while (
        need_full_generation
        and not args.test_run
        and num_synthetic < fid_samples
        and last_sample_shape is not None
        and last_labels is not None
    ):
        yielded_any = False
        for extra_samples, extra_labels in data_loader:
            yielded_any = True
            if num_synthetic >= fid_samples:
                break
            cur_batch = min(extra_samples.shape[0], fid_samples - num_synthetic)
            gen_shape = torch.Size((cur_batch, *extra_samples.shape[1:]))
            cfg_scaled_model.reset_nfe_counter()
            synthetic_samples = _sample_batch(
                solver=solver,
                sample_shape=gen_shape,
                labels=extra_labels[:cur_batch].to(device, non_blocking=True),
                device=device,
                args=args,
            )
            if fid_metric is not None:
                fid_metric.update(synthetic_samples, real=False)
            num_synthetic += synthetic_samples.shape[0]
            if should_save_fid:
                written_fid_names.update(
                    _save_fid_images(synthetic_samples, args.output_dir, extra_step)
                )
            extra_step += 1
        if not yielded_any:
            cur_batch = min(last_sample_shape[0], fid_samples - num_synthetic)
            gen_shape = torch.Size((cur_batch, *last_sample_shape[1:]))
            if global_fallback_labels is not None:
                n_gl = int(global_fallback_labels.shape[0])
                idx = (
                    torch.arange(
                        fallback_label_offset,
                        fallback_label_offset + cur_batch,
                        device=device,
                    )
                    % n_gl
                )
                fallback_label_offset = (fallback_label_offset + cur_batch) % n_gl
                batch_labels = global_fallback_labels[idx]
            else:
                batch_labels = last_labels[:cur_batch]
            cfg_scaled_model.reset_nfe_counter()
            synthetic_samples = _sample_batch(
                solver=solver,
                sample_shape=gen_shape,
                labels=batch_labels,
                device=device,
                args=args,
            )
            if fid_metric is not None:
                fid_metric.update(synthetic_samples, real=False)
            num_synthetic += synthetic_samples.shape[0]
            if should_save_fid:
                written_fid_names.update(
                    _save_fid_images(synthetic_samples, args.output_dir, extra_step)
                )
            extra_step += 1

    if should_save_fid:
        _prune_stale_fid_images(args.output_dir, written_fid_names)

    if fid_metric is None:
        return {}

    counts = torch.tensor([num_real, num_synthetic], dtype=torch.long, device=device)
    if distributed_mode.is_dist_avail_and_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    total_real, total_synthetic = int(counts[0].item()), int(counts[1].item())
    if total_real < 2 or total_synthetic < 2:
        raise ValueError(
            "FID requires at least 2 real and 2 synthetic samples globally; "
            f"got real={total_real}, synthetic={total_synthetic}."
        )
    return {"fid": float(fid_metric.compute().detach().cpu())}
