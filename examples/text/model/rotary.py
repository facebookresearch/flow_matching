# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/layers/rotary.py#L20
# which is released under BSD-3 license
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

from typing import Tuple

import torch
from einops import repeat
from torch import Tensor


def _rotary_state_dict_hook(
    module: "Rotary", destination, prefix: str, local_metadata
) -> None:
    key = f"{prefix}inv_freq"
    if (
        key in destination
        and module._inv_freq_fp32_valid
        and module.inv_freq.dtype not in (torch.float32, torch.float64)
    ):
        # Serialize the authoritative unquantized float32 frequencies under the
        # existing `inv_freq` key so reloading a bf16/fp16 checkpoint has zero drift.
        with torch.inference_mode(False), torch.no_grad():
            destination[key] = module._inv_freq_fp32.detach().clone()


class Rotary(torch.nn.Module):
    """
    From: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
    """

    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        # Keep an unquantized float32 copy so .bfloat16()/.half() casts build
        # rotary tables from accurate float32 frequencies before casting output.
        self._inv_freq_fp32 = inv_freq.detach().clone()
        self._inv_freq_fp32_valid = not self._inv_freq_fp32.is_meta
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None
        self._register_state_dict_hook(_rotary_state_dict_hook)

    def _clear_cache(self) -> None:
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def _apply(self, fn, recurse: bool = True):
        self._clear_cache()
        out = super()._apply(fn, recurse=recurse)
        target_dev = self.inv_freq.device
        if self._inv_freq_fp32.device != target_dev:
            with torch.inference_mode(False), torch.no_grad():
                if self._inv_freq_fp32.is_meta or target_dev.type == "meta":
                    self._inv_freq_fp32 = torch.empty(
                        self.inv_freq.shape, device=target_dev, dtype=torch.float32
                    )
                    self._inv_freq_fp32_valid = False
                else:
                    self._inv_freq_fp32 = self._inv_freq_fp32.to(
                        device=target_dev, dtype=torch.float32
                    )
        return out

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
        prev_dtype = self.inv_freq.dtype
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
        if (
            isinstance(raw_inv_freq, torch.Tensor)
            and len(error_msgs) == prev_errors
            and raw_inv_freq.shape == self.inv_freq.shape
        ):
            with torch.inference_mode(False), torch.no_grad():
                self._inv_freq_fp32 = (
                    raw_inv_freq.detach()
                    .to(device=self.inv_freq.device, dtype=torch.float32)
                    .clone()
                )
                self._inv_freq_fp32_valid = not self._inv_freq_fp32.is_meta
                # If assign=True loaded our serialized fp32 frequencies into a
                # bf16/fp16 module, preserve the module's low-precision output dtype.
                if (
                    prev_dtype not in (torch.float32, torch.float64)
                    and self.inv_freq.dtype != prev_dtype
                ):
                    self.inv_freq = self.inv_freq.to(dtype=prev_dtype)
        self._clear_cache()

    def _build_cos_sin(
        self, seq_len: int, device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        inv_freq = self.inv_freq
        # Compute positions, phases, and trig in at least float32 so
        # bfloat16/float16 do not collapse positions >= 256 or accumulate
        # quantized inv_freq phase drift.
        if inv_freq.dtype in (torch.float32, torch.float64):
            compute_dtype = inv_freq.dtype
            inv_freq_src = inv_freq
        elif self._inv_freq_fp32_valid:
            compute_dtype = torch.float32
            inv_freq_src = self._inv_freq_fp32
        else:
            compute_dtype = torch.float32
            inv_freq_src = inv_freq
        inv_freq_dev = inv_freq_src.to(device=device, dtype=compute_dtype)
        t = torch.arange(seq_len, device=device, dtype=compute_dtype)
        freqs = torch.einsum("i,j->ij", t, inv_freq_dev)
        emb = torch.cat((freqs, freqs), dim=-1)

        # dims are: batch, seq_len, qkv, head, dim; channel 2 (v) is identity (cos=1, sin=0).
        cos_qk = (
            emb.cos()
            .to(dtype=inv_freq.dtype)[None, :, None, None, :]
            .expand(1, seq_len, 2, 1, -1)
        )
        sin_qk = (
            emb.sin()
            .to(dtype=inv_freq.dtype)[None, :, None, None, :]
            .expand(1, seq_len, 2, 1, -1)
        )
        cos_v = torch.ones_like(cos_qk[:, :, :1, :, :])
        sin_v = torch.zeros_like(sin_qk[:, :, :1, :, :])
        cos = torch.cat((cos_qk, cos_v), dim=2)
        sin = torch.cat((sin_qk, sin_v), dim=2)
        return cos, sin

    def forward(self, x: Tensor, seq_dim: int = 1) -> Tuple[Tensor, Tensor]:
        seq_len = x.shape[seq_dim]
        # Under torch.compile, run a pure stateless tensor-only path with no
        # attribute mutations or is_inference() checks so fullgraph=True works
        # across PyTorch versions for both cold and warm caches.
        if torch.compiler.is_compiling():
            return self._build_cos_sin(seq_len, x.device)

        inv_freq = self.inv_freq
        if (
            self.cos_cached is None
            or self.sin_cached is None
            or seq_len != self.seq_len_cached
            or self.cos_cached.device != x.device
            or self.cos_cached.dtype != inv_freq.dtype
            or self.cos_cached.is_inference()
            or self.sin_cached.is_inference()
        ):
            with torch.inference_mode(False), torch.no_grad():
                cos, sin = self._build_cos_sin(seq_len, x.device)
            if not cos.is_inference() and not sin.is_inference():
                self.seq_len_cached = seq_len
                self.cos_cached = cos
                self.sin_cached = sin
            return cos, sin

        return self.cos_cached, self.sin_cached


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]

    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_torch(x, cos, sin, interleaved=False):
    """
    From: https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/layers/rotary.py#L20
    """
    cos = cos[0, :, 0, 0, : cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, : sin.shape[-1] // 2]

    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]
    cos = repeat(
        cos, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)"
    )
    sin = repeat(
        sin, "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)"
    )

    return x[..., :ro_dim] * cos + rotate_half(x[..., :ro_dim]) * sin
