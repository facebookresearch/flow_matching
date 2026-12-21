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

# Pure-Python IEEE-754 float32 bounds (no struct.pack so torch.compile fullgraph
# traces cleanly across PyTorch 2.x releases).
_FP32_MAX = float(torch.finfo(torch.float32).max)
_FP32_MIN_NORMAL = float(torch.finfo(torch.float32).tiny)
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
    if type(dim) is not int:
        raise TypeError(f"dim must be a positive int, got {type(dim).__name__}.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    max_period_f = _validate_positive_number(max_period, "max_period")
    time_factor_f = _validate_positive_number(time_factor, "time_factor")

    if time_factor_f < _FP32_MIN_NORMAL or time_factor_f > _FP32_MAX:
        raise ValueError(
            f"time_factor must be a normal finite float32 value, got {time_factor}."
        )

    half = dim // 2
    if half > 0:
        max_log_freq = max(0.0, -math.log(max_period_f) * (half - 1) / half)
        if (
            max_log_freq > _LOG_SAFE_FP32_PHASE_MAX
            or (math.log(time_factor_f) + max_log_freq) > _LOG_SAFE_FP32_PHASE_MAX
        ):
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            )
    return max_period_f, time_factor_f


def _timestep_embedding_unchecked(
    time: Tensor, dim: int, max_period: float, time_factor: float
) -> Tensor:
    if time.ndim != 1:
        raise ValueError(
            f"Expected 1-D time tensor of shape (N,), got shape {tuple(time.shape)}."
        )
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
            [
                embedding,
                torch.zeros(
                    (time.shape[0], 1), device=embedding.device, dtype=embedding.dtype
                ),
            ],
            dim=-1,
        )
    return embedding


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    _TIME_FACTOR_STATE_KEY = "_time_factor"
    _LEGACY_MLP_KEYS = (
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
    )

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: float = 10000,
        time_factor: float = 1.0,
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
        self._register_load_state_dict_pre_hook(self._validate_time_factor_pre_hook)

    def _check_time_factor_state_dict(
        self, state_dict, prefix: str, strict: bool
    ) -> None:
        key = prefix + self._TIME_FACTOR_STATE_KEY
        if key in state_dict:
            loaded_val = state_dict[key]
            if (
                not isinstance(loaded_val, Tensor)
                or loaded_val.numel() != 1
                or loaded_val.dtype == torch.bool
            ):
                raise RuntimeError(
                    f"Invalid {key} in state_dict: expected numeric scalar tensor."
                )
            if loaded_val.is_meta:
                has_real_weights = any(
                    isinstance(state_dict.get(prefix + k), Tensor)
                    and not state_dict[prefix + k].is_meta
                    for k in self._LEGACY_MLP_KEYS
                )
                if has_real_weights:
                    raise RuntimeError(
                        f"Invalid {key} in state_dict: meta metadata cannot accompany materialized weights."
                    )
                return
            loaded_tf = float(loaded_val.item())
            _, validated_tf = _validate_embedding_params(
                dim=self.frequency_embedding_size,
                max_period=self.max_period,
                time_factor=loaded_tf,
            )
            if validated_tf != self.time_factor:
                raise ValueError(
                    f"Checkpoint time_factor ({validated_tf}) does not match "
                    f"configured TimestepEmbedder time_factor ({self.time_factor})."
                )
            return

        if strict and self.time_factor != 1.0:
            has_full_legacy_mlp = all(
                (prefix + k) in state_dict for k in self._LEGACY_MLP_KEYS
            )
            if has_full_legacy_mlp:
                raise RuntimeError(
                    f"Missing key(s) in state_dict: {key!r} "
                    f"(legacy checkpoint cannot load strictly with time_factor={self.time_factor})."
                )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._check_time_factor_state_dict(state_dict, "", strict=strict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _validate_time_factor_pre_hook(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        self._check_time_factor_state_dict(state_dict, prefix, strict=False)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # Emit float64 scalar on CPU directly from authoritative Python float so
        # module dtype casts (.half(), .bfloat16()) never corrupt saved time_factor
        # and calling state_dict() inside `with torch.device("meta"):` never creates
        # a meta-only metadata entry for real weights.
        destination[prefix + self._TIME_FACTOR_STATE_KEY] = torch.tensor(
            self.time_factor, dtype=torch.float64, device="cpu"
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + self._TIME_FACTOR_STATE_KEY
        has_full_legacy_mlp = all(
            (prefix + k) in state_dict for k in self._LEGACY_MLP_KEYS
        )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if key in state_dict:
            if key in unexpected_keys:
                unexpected_keys.remove(key)
            loaded_val = state_dict[key]
            if (
                not isinstance(loaded_val, Tensor)
                or loaded_val.numel() != 1
                or loaded_val.dtype == torch.bool
            ):
                error_msgs.append(
                    f"Invalid {key} in state_dict: expected numeric scalar tensor."
                )
                return
            if loaded_val.is_meta:
                has_real_weights = any(
                    isinstance(state_dict.get(prefix + k), Tensor)
                    and not state_dict[prefix + k].is_meta
                    for k in self._LEGACY_MLP_KEYS
                )
                if has_real_weights:
                    error_msgs.append(
                        f"Invalid {key} in state_dict: meta metadata cannot accompany materialized weights."
                    )
                return
            loaded_tf = float(loaded_val.item())
            _, validated_tf = _validate_embedding_params(
                dim=self.frequency_embedding_size,
                max_period=self.max_period,
                time_factor=loaded_tf,
            )
            if validated_tf != self.time_factor:
                raise ValueError(
                    f"Checkpoint time_factor ({validated_tf}) does not match "
                    f"configured TimestepEmbedder time_factor ({self.time_factor})."
                )
            return

        # Legacy checkpoint without _time_factor: compatible with time_factor=1.0;
        # for configured time_factor != 1.0, record _time_factor as a missing key so
        # strict=True loads fail loud while strict=False parameter-only copies keep
        # the configured time_factor intact.
        if has_full_legacy_mlp and self.time_factor != 1.0:
            missing_keys.append(key)

    @staticmethod
    def timestep_embedding(
        time: Tensor,
        dim: int,
        max_period: float = 10000,
        time_factor: float = 1.0,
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
        return _timestep_embedding_unchecked(
            time=time, dim=dim, max_period=max_period_f, time_factor=time_factor_f
        )

    def forward(self, time: Tensor) -> Tensor:
        t_freq = _timestep_embedding_unchecked(
            time=time,
            dim=self.frequency_embedding_size,
            max_period=self.max_period,
            time_factor=self.time_factor,
        ).to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb
