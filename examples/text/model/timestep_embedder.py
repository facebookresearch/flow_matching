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
import struct

import torch
from torch import nn, Tensor

_FP32_MAX = float(torch.finfo(torch.float32).max)
_SAFE_FP32_PHASE_MAX = _FP32_MAX * (1.0 - 1e-5)
_LOG_SAFE_FP32_PHASE_MAX = math.log(_SAFE_FP32_PHASE_MAX)


def _validate_positive_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a positive number, got {type(value).__name__}."
        )
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value}.")
    return float(value)


def _validate_embedding_params(
    dim: int, max_period: float, time_factor: float
) -> tuple[float, float]:
    max_period_f = _validate_positive_number(max_period, "max_period")
    time_factor_f = _validate_positive_number(time_factor, "time_factor")

    try:
        tf_fp32 = struct.unpack("!f", struct.pack("!f", time_factor_f))[0]
    except OverflowError as exc:
        raise ValueError(
            f"time_factor must be representable in float32, got {time_factor}."
        ) from exc
    if tf_fp32 == 0.0 or not math.isfinite(tf_fp32):
        raise ValueError(
            f"time_factor must be non-zero and finite in float32, got {time_factor}."
        )

    half = dim // 2
    if half > 0:
        max_log_freq = max(0.0, -math.log(max_period_f) * (half - 1) / half)
        if (
            max_log_freq > _LOG_SAFE_FP32_PHASE_MAX
            or (math.log(tf_fp32) + max_log_freq) > _LOG_SAFE_FP32_PHASE_MAX
        ):
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            )
        try:
            max_phase_fp32 = struct.unpack(
                "!f", struct.pack("!f", tf_fp32 * math.exp(max_log_freq))
            )[0]
        except OverflowError as exc:
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            ) from exc
        if not math.isfinite(max_phase_fp32) or max_phase_fp32 > _SAFE_FP32_PHASE_MAX:
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            )
    return max_period_f, time_factor_f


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
        self.max_period, self.time_factor = _validate_embedding_params(
            dim=frequency_embedding_size,
            max_period=max_period,
            time_factor=time_factor,
        )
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
        max_period_f, time_factor_f = _validate_embedding_params(
            dim=dim, max_period=max_period, time_factor=time_factor
        )
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period_f)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=time.device)
        args = (time[:, None].float() * time_factor_f) * freqs[None]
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
