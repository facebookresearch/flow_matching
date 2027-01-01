# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
from pathlib import Path
from typing import Optional

import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper
from torch import nn, Tensor
from transformers.tokenization_utils import PreTrainedTokenizer

from .flow import SourceDistribution


class WrappedModel(ModelWrapper):
    def __init__(self, model: nn.Module, mask_token: Optional[int] = None):
        super().__init__(model=model)
        self.mask_token = mask_token

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        # Upcast low-precision (float16/bfloat16) logits to float32 while
        # preserving float64 precision (matching logic/evaluate.py:WrappedModel).
        logits = self.model(x_t=x, time=t)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        if self.mask_token is not None:
            logits = logits.clone()
            logits[..., self.mask_token] = float("-inf")
        return torch.softmax(logits, -1)


@torch.no_grad()
def generate_samples(
    model: nn.Module,
    step: int,
    vocab_size: int,
    tokenizer: PreTrainedTokenizer,
    rank: int,
    device: torch.device,
    path: MixtureDiscreteProbPath,
    source_distribution: SourceDistribution,
    sample_batch_size: int,
    sequence_length: int,
    sampling_steps: int,
    time_epsilon: float = 0.0,
    sample_dir: Optional[Path] = None,
    dtype_categorical: torch.dtype = torch.float64,
    verbose: bool = True,
) -> Tensor:
    if (
        isinstance(sampling_steps, bool)
        or not isinstance(sampling_steps, int)
        or sampling_steps < 1
    ):
        raise ValueError(
            f"sampling_steps must be a positive integer, got {sampling_steps!r}."
        )
    if (
        isinstance(time_epsilon, bool)
        or not isinstance(time_epsilon, (int, float))
        or not math.isfinite(time_epsilon)
        or not (0.0 <= float(time_epsilon) < 1.0)
    ):
        raise ValueError(
            f"time_epsilon must be a finite number in [0.0, 1.0), got {time_epsilon!r}."
        )
    mask_token = source_distribution.mask_token if source_distribution.masked else None
    wrapped_probability_denoiser = WrappedModel(model=model, mask_token=mask_token)

    add_token = 1 if source_distribution.masked else 0
    solver = MixtureDiscreteEulerSolver(
        model=wrapped_probability_denoiser,
        path=path,
        vocabulary_size=vocab_size + add_token,
    )

    x_init = source_distribution.sample(
        tensor_size=(sample_batch_size, sequence_length), device=device
    )

    t_final = 1.0 - float(time_epsilon)
    time_grid = torch.tensor([0.0, t_final])
    # Compare against the actual float32 endpoint stored in time_grid so
    # values near 1/sampling_steps do not trip solver's strict interval check.
    t_final_grid = float(time_grid[-1].item())
    if t_final_grid <= 0.0:
        raise ValueError(
            f"time_epsilon ({time_epsilon}) leaves non-positive float32 interval {t_final_grid}."
        )
    step_size = (
        None
        if (sampling_steps == 1 or (1.0 / sampling_steps) >= t_final_grid)
        else (1.0 / sampling_steps)
    )
    sample = solver.sample(
        x_init=x_init,
        step_size=step_size,
        verbose=verbose,
        dtype_categorical=dtype_categorical,
        time_grid=time_grid,
    )

    if mask_token is not None and bool((sample == mask_token).any()):
        raise RuntimeError(
            f"Generated samples unexpectedly contain mask token {mask_token}."
        )

    sentences = tokenizer.batch_decode(sample)

    if sample_dir is not None:
        file_name = sample_dir / f"iter_{step}" / f"sample_{rank}.txt"
        file_name.parents[0].mkdir(exist_ok=True, parents=True)

        with open(file_name, "w", encoding="utf-8") as file:
            for sentence in sentences:
                file.write(f"{sentence}\n{'=' * 20} New sample {'=' * 20}\n")

    return sample
