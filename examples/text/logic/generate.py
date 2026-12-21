# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from typing import Optional

import torch
from flow_matching.path import ProbPath
from flow_matching.solver import (
    discrete_solver as _discrete_solver,
    MixtureDiscreteEulerSolver,
)
from flow_matching.utils import ModelWrapper
from flow_matching.utils.categorical_sampler import categorical
from torch import nn, Tensor
from transformers.tokenization_utils import PreTrainedTokenizer

from .flow import SourceDistribution


class WrappedModel(ModelWrapper):
    def __init__(self, model: nn.Module, mask_token: Optional[int] = None):
        super().__init__(model=model)
        self.mask_token = mask_token

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        # Note: logit's precision is important.
        logits = self.model(x_t=x, time=t).float()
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
    path: ProbPath,
    source_distribution: SourceDistribution,
    sample_batch_size: int,
    sequence_length: int,
    sampling_steps: int,
    time_epsilon: float = 0.0,
    sample_dir: Optional[Path] = None,
    dtype_categorical: torch.dtype = torch.float64,
) -> Tensor:
    mask_token = (
        getattr(source_distribution, "mask_token", vocab_size)
        if source_distribution.masked
        else None
    )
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

    t_final = 1.0 - time_epsilon
    sample = solver.sample(
        x_init=x_init,
        step_size=1 / sampling_steps,
        verbose=bool(getattr(_discrete_solver, "TQDM_AVAILABLE", False)),
        dtype_categorical=dtype_categorical,
        time_grid=torch.tensor([0.0, t_final]),
    )

    if mask_token is not None:
        still_masked = sample == mask_token
        if bool(still_masked.any()):
            t_tensor = torch.full((sample.shape[0],), t_final, device=sample.device)
            probs = wrapped_probability_denoiser(x=sample, t=t_tensor).to(
                dtype=dtype_categorical
            )
            replacement = categorical(probs)
            sample = torch.where(still_masked, replacement, sample)

    sentences = tokenizer.batch_decode(sample)

    if sample_dir is not None:
        file_name = sample_dir / f"iter_{step}" / f"sample_{rank}.txt"
        file_name.parents[0].mkdir(exist_ok=True, parents=True)

        with open(file_name, "w") as file:
            for sentence in sentences:
                file.write(f"{sentence}\n{'=' * 20} New sample {'=' * 20}\n")

    return sample
