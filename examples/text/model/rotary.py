# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/layers/rotary.py#L20
# which is released under BSD-3 license
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

from typing import Optional, Tuple

import torch
from einops import repeat
from torch import Tensor


def _rotary_state_dict_metadata_hook(
    module: "Rotary", destination, prefix: str, local_metadata
) -> None:
    if isinstance(local_metadata, dict):
        local_metadata["rotary_out_dtype"] = str(module._out_dtype).removeprefix(
            "torch."
        )


class Rotary(torch.nn.Module):
    """
    From: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
    """

    inv_freq: Tensor
    seq_len_cached: Optional[int]
    cos_cached: Optional[Tensor]
    sin_cached: Optional[Tensor]
    _inv_freq_cached: Optional[Tensor]
    _inv_freq_version_cached: Optional[int]

    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        if type(dim) is not int or dim <= 0 or dim % 2 != 0:
            raise ValueError(
                f"Rotary dim must be a positive even integer, got {dim!r}."
            )
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        # Keep one authoritative registered `inv_freq` buffer in >= float32 so
        # DDP buffer broadcasts, checkpoints, and low-precision casts never
        # diverge or quantize frequencies; track requested output dtype separately.
        self.register_buffer("inv_freq", inv_freq)
        self._out_dtype: torch.dtype = inv_freq.dtype
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self._inv_freq_cached = None
        self._inv_freq_version_cached = None
        self._register_state_dict_hook(_rotary_state_dict_metadata_hook)

    def _clear_cache(self) -> None:
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self._inv_freq_cached = None
        self._inv_freq_version_cached = None

    def _apply(self, fn, recurse: bool = True):
        self._clear_cache()
        keep_dtype = (
            self.inv_freq.dtype
            if self.inv_freq.dtype in (torch.float32, torch.float64)
            else torch.float32
        )
        out_probe = fn(
            torch.empty(0, device=self.inv_freq.device, dtype=self._out_dtype)
        )
        buf_probe = (
            out_probe
            if self._out_dtype == keep_dtype
            else fn(torch.empty(0, device=self.inv_freq.device, dtype=keep_dtype))
        )
        self._out_dtype = out_probe.dtype
        if buf_probe.dtype in (
            torch.float32,
            torch.float64,
        ) and self.inv_freq.dtype in (torch.float32, torch.float64):
            return super()._apply(fn, recurse=recurse)

        if recurse:
            for module in self.children():
                module._apply(fn)
        with torch.inference_mode(False), torch.no_grad():
            if self.inv_freq.is_meta or buf_probe.is_meta:
                self.inv_freq = torch.empty(
                    self.inv_freq.shape, device=buf_probe.device, dtype=keep_dtype
                )
            elif (
                self.inv_freq.device != buf_probe.device
                or self.inv_freq.dtype != keep_dtype
            ):
                self.inv_freq = self.inv_freq.to(
                    device=buf_probe.device, dtype=keep_dtype
                )
        return self

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        raw_inv_freq = state_dict.get(prefix + "inv_freq")
        prev_errors = len(error_msgs)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # On assign=True, adopt the source checkpoint's output dtype from
        # metadata (falling back to the incoming tensor dtype for legacy/plain
        # dicts); ordinary assign=False keeps the destination dtype.
        assign_to_params_buffers = bool(
            isinstance(local_metadata, dict)
            and local_metadata.get("assign_to_params_buffers", False)
        )
        if (
            assign_to_params_buffers
            and isinstance(raw_inv_freq, torch.Tensor)
            and len(error_msgs) == prev_errors
            and raw_inv_freq.shape == self.inv_freq.shape
        ):
            saved_dtype_name = local_metadata.get("rotary_out_dtype")
            saved_dtype = (
                getattr(torch, saved_dtype_name, None)
                if isinstance(saved_dtype_name, str)
                else None
            )
            if isinstance(saved_dtype, torch.dtype):
                self._out_dtype = saved_dtype
            else:
                self._out_dtype = raw_inv_freq.dtype
        if self.inv_freq.dtype not in (torch.float32, torch.float64):
            with torch.inference_mode(False), torch.no_grad():
                self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        self._clear_cache()

    def _build_cos_sin(
        self, seq_len: int, device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        inv_freq = self.inv_freq
        # Compute positions, phases, and trig in >= float32 with AMP autocast
        # disabled (and elementwise outer product instead of einsum/mm) so
        # bf16/fp16 autocast or low-precision casts never collapse positions >= 256.
        compute_dtype = (
            inv_freq.dtype if inv_freq.dtype == torch.float64 else torch.float32
        )
        out_dtype = self._out_dtype
        with torch.amp.autocast(
            device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
            enabled=False,
        ):
            inv_freq_dev = inv_freq.to(device=device, dtype=compute_dtype)
            t = torch.arange(seq_len, device=device, dtype=compute_dtype)
            freqs = t[:, None] * inv_freq_dev[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)

            # dims are: batch, seq_len, qkv, head, dim; channel 2 (v) is identity (cos=1, sin=0).
            cos_qk = (
                emb.cos()
                .to(dtype=out_dtype)[None, :, None, None, :]
                .expand(1, seq_len, 2, 1, -1)
            )
            sin_qk = (
                emb.sin()
                .to(dtype=out_dtype)[None, :, None, None, :]
                .expand(1, seq_len, 2, 1, -1)
            )
            cos_v = torch.ones_like(cos_qk[:, :, :1, :, :])
            sin_v = torch.zeros_like(sin_qk[:, :, :1, :, :])
            cos = torch.cat((cos_qk, cos_v), dim=2)
            sin = torch.cat((sin_qk, sin_v), dim=2)
        return cos, sin

    def forward(self, x: Tensor, seq_dim: int = 1) -> Tuple[Tensor, Tensor]:
        seq_len = x.shape[seq_dim]
        # Under torch.compile or multi-rank DDP, clear any pre-warmed eager
        # cache and build statelessly (never caching compiled/DDP tensors) so
        # fullgraph=True works across PyTorch versions and post-DDP eager calls
        # never observe a stale cache after DDP buffer broadcasts.
        if torch.compiler.is_compiling() or (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            self._clear_cache()
            return self._build_cos_sin(seq_len, x.device)

        inv_freq = self.inv_freq
        inv_freq_version = None if inv_freq.is_inference() else inv_freq._version
        if (
            self.cos_cached is None
            or self.sin_cached is None
            or seq_len != self.seq_len_cached
            or self.cos_cached.device != x.device
            or self.cos_cached.dtype != self._out_dtype
            or inv_freq_version is None
            or inv_freq is not self._inv_freq_cached
            or inv_freq_version != self._inv_freq_version_cached
            or self.cos_cached.is_inference()
            or self.sin_cached.is_inference()
        ):
            with torch.inference_mode(False), torch.no_grad():
                cos, sin = self._build_cos_sin(seq_len, x.device)
            if (
                inv_freq_version is not None
                and not cos.is_inference()
                and not sin.is_inference()
            ):
                self.seq_len_cached = seq_len
                self.cos_cached = cos
                self.sin_cached = sin
                self._inv_freq_cached = inv_freq
                self._inv_freq_version_cached = inv_freq_version
            return cos, sin

        return self.cos_cached, self.sin_cached


def rotate_half(x: Tensor, interleaved: bool = False) -> Tensor:
    if not interleaved:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """
    From: https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/layers/rotary.py#L20
    """
    cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]

    ro_dim = cos.shape[-1] * 2
    if ro_dim > x.shape[-1]:
        raise ValueError(
            f"Rotary dimension {ro_dim} exceeds input head dimension {x.shape[-1]}."
        )
    cos = repeat(
        cos, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)"
    )
    sin = repeat(
        sin, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)"
    )

    x_rot = x[..., :ro_dim]
    rotated = x_rot * cos + rotate_half(x_rot, interleaved=interleaved) * sin
    if ro_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., ro_dim:]), dim=-1)
