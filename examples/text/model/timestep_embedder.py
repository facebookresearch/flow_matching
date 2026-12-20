# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/facebookresearch/DiT
# which is released under NonCommercial-4.0 license
# Part of this implementation is adapted from https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
# which is released under MIT license

import math

import torch
from torch import nn, Tensor


def _validate_positive_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a positive number, got {type(value).__name__}."
        )
    max_fp32 = torch.finfo(torch.float32).max
    if not math.isfinite(value) or value <= 0 or value > max_fp32:
        raise ValueError(
            f"{name} must be positive and representable in float32, got {value}."
        )
    return float(value)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: float = 10000,
        time_factor: float = 1000.0,
    ):
        super().__init__()
        self.max_period = _validate_positive_number(max_period, "max_period")
        self.time_factor = _validate_positive_number(time_factor, "time_factor")
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(
        time: Tensor,
        dim: int,
        max_period: float = 10000,
        time_factor: float = 1000.0,
    ) -> Tensor:
        """
        Create sinusoidal timestep embeddings for continuous timesteps in ``[0, 1]``.

        :param time: a 1-D Tensor of N timesteps, one per batch element.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :param time_factor: multiplier applied to ``time`` before sinusoidal encoding
            so continuous ``[0, 1]`` timesteps span the full frequency spectrum.
        :return: an (N, D) Tensor of positional embeddings.
        """
        max_period = _validate_positive_number(max_period, "max_period")
        time_factor = _validate_positive_number(time_factor, "time_factor")
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=time.device)
        args = (time[:, None].float() * time_factor) * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, time: Tensor) -> Tensor:
        t_freq = self.timestep_embedding(
            time=time,
            dim=self.frequency_embedding_size,
            max_period=self.max_period,
            time_factor=self.time_factor,
        )
        t_emb = self.mlp(t_freq)
        return t_emb
