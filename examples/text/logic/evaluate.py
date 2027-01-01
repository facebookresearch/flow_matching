# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

import math
from collections import Counter
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.utils import ModelWrapper
from torch import nn, Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from logic.flow import SourceDistribution


class WrappedModel(ModelWrapper):
    def __init__(self, model: nn.Module, mask_token: Optional[int] = None):
        super().__init__(model=model)
        self.mask_token = mask_token

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        logits = self.model(x_t=x, time=t)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        if self.mask_token is not None:
            logits = logits.clone()
            logits[..., self.mask_token] = float("-inf")
        return logits


@torch.no_grad()
def compute_perplexity(samples: Tensor, perplexity_batch_size: int) -> Tensor:
    if samples.ndim != 2 or samples.shape[0] == 0:
        raise ValueError("samples must be a non-empty 2-D tensor of token IDs.")
    if samples.shape[1] < 2:
        raise ValueError(
            f"samples must have sequence length >= 2 to compute next-token perplexity, got {samples.shape[1]}."
        )
    if (
        isinstance(perplexity_batch_size, bool)
        or not isinstance(perplexity_batch_size, int)
        or perplexity_batch_size <= 0
    ):
        raise ValueError(
            f"perplexity_batch_size must be positive, got {perplexity_batch_size}."
        )

    from transformers import GPT2LMHeadModel

    eval_model = GPT2LMHeadModel.from_pretrained("gpt2-large").to(samples.device).eval()
    total_samples = samples.shape[0]
    total_perplexity = torch.zeros((), device=samples.device, dtype=torch.float64)

    for start in range(0, total_samples, perplexity_batch_size):
        s = samples[start : start + perplexity_batch_size]
        _, logits = eval_model(s, labels=s)[:2]
        logits = logits.transpose(-1, -2).detach()

        perplexity = F.cross_entropy(logits[..., :-1], s[..., 1:], reduction="none")
        total_perplexity = (
            total_perplexity + perplexity.mean(dim=-1).double().exp().sum()
        )

    return (total_perplexity / total_samples).to(dtype=torch.float32)


def _sample_entropy(sample: List) -> float:
    histogram = Counter(sample)
    total = sum(histogram.values())
    entropy = 0.0

    for count in histogram.values():
        p = count / total
        entropy -= p * math.log2(p)

    return entropy


def compute_entropy(samples: Tensor) -> Tensor:
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError(
            f"samples must be a non-empty 2-D tensor of token IDs, got shape {tuple(samples.shape)}."
        )
    entropies = [_sample_entropy(sample.tolist()) for sample in samples]
    entropy = sum(entropies) / len(entropies)

    return torch.tensor(entropy, device=samples.device)


@torch.no_grad()
def estimate_likelihood(
    model: nn.Module,
    dataloader: DataLoader,
    source_distribution: SourceDistribution,
    path: MixtureDiscreteProbPath,
    n_discretization: int,
    device: torch.device,
    batch_size: int = 32,
    epsilon: float = 1e-3,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    if (
        isinstance(n_discretization, bool)
        or not isinstance(n_discretization, int)
        or n_discretization < 1
    ):
        raise ValueError(
            f"n_discretization must be a positive integer, got {n_discretization!r}."
        )
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or not (0.0 <= float(epsilon) < 1.0)
    ):
        raise ValueError(
            f"epsilon must be a finite number in [0.0, 1.0), got {epsilon!r}."
        )

    mask_token = source_distribution.mask_token if source_distribution.masked else None
    model = WrappedModel(model, mask_token=mask_token)

    # Generalized KL function (will use it to compute the elbo)
    linear_scheduler = PolynomialConvexScheduler(n=1.0)
    linear_path = MixtureDiscreteProbPath(scheduler=linear_scheduler)

    generalized_kl_fn = MixturePathGeneralizedKL(path=linear_path, reduction="none")

    # Base uniform time grid in [0, 1); broadcast across arbitrary batch sizes
    # without mutating it.
    base_discretization = torch.linspace(0, 1, n_discretization + 1, device=device)[
        :-1
    ].view(-1, 1)

    elbo = torch.zeros((1,), device=device, dtype=torch.float64)
    n_elements = torch.zeros((1,), device=device, dtype=torch.float64)

    for x_1 in tqdm(dataloader, total=len(dataloader), disable=not verbose):
        x_1 = x_1["input_ids"].to(device)
        cur_batch = x_1.shape[0]

        # Lower-variance stratified time discretization per batch.
        offset = torch.rand(size=(1, cur_batch), device=device)
        batch_discretization = ((base_discretization + offset) % 1.0) * (1.0 - epsilon)

        for k in batch_discretization:
            x_0 = source_distribution.sample_like(x_1)
            x_t = linear_path.sample(t=k, x_0=x_0, x_1=x_1).x_t

            t = path.scheduler.kappa_inverse(k)

            logits = model(x=x_t, t=t)

            generalized_kl = generalized_kl_fn(logits=logits, x_1=x_1, x_t=x_t, t=k)
            n_elements += generalized_kl.numel()

            elbo += generalized_kl.double().sum()

    return elbo, n_elements
