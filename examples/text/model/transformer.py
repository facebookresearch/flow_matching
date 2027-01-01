# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/facebookresearch/DiT
# which is released under NonCommercial-4.0 license
# Part of this implementation is adapted from https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
# which is released under MIT license
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn.functional as F

from einops import rearrange
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig

from torch import nn, Tensor

from . import rotary
from .timestep_embedder import (
    _cleanup_temp_handles,
    _has_user_pre_hooks_in_subtree,
    _is_swap_module_params_enabled,
    _restore_module_after_failed_load,
    _snapshot_module_for_rollback,
    TimestepEmbedder,
)


def bias_dropout_add_scale(
    x: Tensor, scale: Tensor, residual: Optional[Tensor], prob: float, training: bool
) -> Tensor:
    out = scale * F.dropout(x, p=prob, training=training)
    return out if residual is None else residual + out


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        norm_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )
        autocast_dev = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            x_norm = F.layer_norm(x.to(dtype=norm_dtype), [self.dim])
            out = x_norm * self.weight.to(dtype=norm_dtype)

        return out.to(dtype=orig_dtype)


class DDiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        cond_dim: int,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads}).")

        self.n_heads = n_heads
        self.dim = dim
        self.dropout = dropout

        self.head_dim = self.dim // self.n_heads

        self.norm1 = LayerNorm(dim=dim)

        self.qw = nn.Linear(dim, dim, bias=False)
        self.kw = nn.Linear(dim, dim, bias=False)
        self.vw = nn.Linear(dim, dim, bias=False)

        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = LayerNorm(dim=dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim, bias=True),
        )

        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: Tensor, rotary_cos_sin: Tensor, c: Tensor) -> Tensor:
        batch_size, seq_len = x.shape[0], x.shape[1]

        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)

        x_skip = x
        x = modulate(x=self.norm1(x), shift=shift_msa, scale=scale_msa)

        q = self.qw(x)
        k = self.kw(x)
        v = self.vw(x)

        q, k, v = (
            item.view(batch_size, seq_len, self.n_heads, self.head_dim)
            for item in (q, k, v)
        )

        autocast_dev = q.device.type if q.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            cos, sin = rotary_cos_sin
            original_dtype = q.dtype
            compute_dtype = (
                torch.float64 if original_dtype == torch.float64 else torch.float32
            )

            q = rotary.apply_rotary_emb_torch(
                x=q.to(compute_dtype),
                cos=cos.to(compute_dtype),
                sin=sin.to(compute_dtype),
            ).to(original_dtype)
            k = rotary.apply_rotary_emb_torch(
                x=k.to(compute_dtype),
                cos=cos.to(compute_dtype),
                sin=sin.to(compute_dtype),
            ).to(original_dtype)

        q, k, v = (item.transpose(1, 2) for item in (q, k, v))

        x = F.scaled_dot_product_attention(query=q, key=k, value=v)
        x = rearrange(x, "b h s d -> b s (h d)", b=batch_size)
        x = bias_dropout_add_scale(
            x=self.attn_out(x),
            scale=gate_msa,
            residual=x_skip,
            prob=self.dropout,
            training=self.training,
        )
        x = bias_dropout_add_scale(
            x=self.mlp(modulate(x=self.norm2(x), shift=shift_mlp, scale=scale_mlp)),
            scale=gate_mlp,
            residual=x,
            prob=self.dropout,
            training=self.training,
        )

        return x


class DDitFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()

        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        x = modulate(x=self.norm_final(x), shift=shift, scale=scale)
        x = self.linear(x)

        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, masked: bool, config: DictConfig):
        super().__init__()

        if isinstance(config, dict):
            config = OmegaConf.create(config)

        self.config = config
        self.vocab_size = vocab_size

        add_token = 1 if masked else 0

        self.vocab_embed = nn.Embedding(self.vocab_size + add_token, config.hidden_size)

        # Default missing time_factor to 1.0 for backward compatibility with legacy
        # checkpoints whose saved config predates scaled [0, 1] timestep embeddings.
        time_factor = config.get("time_factor", 1.0)
        self.time_embedding = TimestepEmbedder(
            hidden_size=config.cond_dim, time_factor=time_factor
        )
        if type(config.n_heads) is not int or config.n_heads <= 0:
            raise ValueError(
                f"config.n_heads must be a positive integer, got {config.n_heads!r}."
            )
        if type(config.n_blocks) is not int or config.n_blocks < 0:
            raise ValueError(
                f"config.n_blocks must be a non-negative integer, got {config.n_blocks!r}."
            )
        if config.hidden_size % config.n_heads != 0:
            raise ValueError(
                f"config.hidden_size ({config.hidden_size}) must be divisible by "
                f"config.n_heads ({config.n_heads})."
            )
        self.rotary_emb = rotary.Rotary(dim=config.hidden_size // config.n_heads)

        self.blocks = nn.ModuleList(
            [
                DDiTBlock(
                    dim=config.hidden_size,
                    n_heads=config.n_heads,
                    cond_dim=config.cond_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.n_blocks)
            ]
        )

        self.output_layer = DDitFinalLayer(
            hidden_size=config.hidden_size,
            out_channels=vocab_size + add_token,
            cond_dim=config.cond_dim,
        )
        # Register unbound function with with_module=True so the hook dict never
        # captures a bound reference cycle to self (allowing immediate `del model` free).
        self._register_load_state_dict_pre_hook(
            type(self)._validate_time_factor_pre_hook, with_module=True
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        own_hooks = (
            type(self)._validate_time_factor_pre_hook,
            type(self.time_embedding)._validate_time_factor_pre_hook,
        )
        has_user_hooks = _has_user_pre_hooks_in_subtree(
            self, own_hooks, include_root=True
        )
        self.time_embedding._check_time_factor_state_dict(
            state_dict, "time_embedding.", strict=(strict and not has_user_hooks)
        )
        orig_rotary_out_dtype = self.rotary_emb._out_dtype
        if not has_user_hooks and not assign:
            try:
                return super().load_state_dict(state_dict, strict=strict, assign=assign)
            except BaseException:
                self.rotary_emb._out_dtype = orig_rotary_out_dtype
                self.rotary_emb._clear_cache()
                raise
        swap_active = bool(assign and _is_swap_module_params_enabled())
        snapshot = _snapshot_module_for_rollback(self, state_dict, swap_active)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except BaseException:
            try:
                _restore_module_after_failed_load(self, snapshot, swap_active)
            finally:
                self.rotary_emb._out_dtype = orig_rotary_out_dtype
                self.rotary_emb._clear_cache()
            raise
        finally:
            _cleanup_temp_handles(self.time_embedding)
            if hasattr(self.time_embedding, "_pending_tf_load"):
                delattr(self.time_embedding, "_pending_tf_load")

    @staticmethod
    def _validate_time_factor_pre_hook(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # PyTorch always passes strict=True into _load_from_state_dict hooks;
        # validate explicit metadata early without replaying user pre-hooks.
        module.time_embedding._check_time_factor_state_dict(
            state_dict, prefix + "time_embedding.", strict=False
        )

    def forward(self, x_t: Tensor, time: Tensor) -> Tensor:
        x = self.vocab_embed(x_t)
        c = F.silu(self.time_embedding(time=time))

        rotary_cos_sin = self.rotary_emb(x=x)

        # Apply default BF16 autocast only for FP32 CUDA runs when no outer CUDA
        # autocast is active; preserve explicit half/bfloat16/float64 dtypes and
        # any outer CPU or CUDA autocast context (e.g. FP16 on sm_75 GPUs).
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if x.device.type == "cuda"
            and x.dtype == torch.float32
            and not torch.is_autocast_enabled("cuda")
            else nullcontext()
        )
        with autocast_ctx:
            for i in range(len(self.blocks)):
                x = self.blocks[i](x=x, rotary_cos_sin=rotary_cos_sin, c=c)

            x = self.output_layer(x=x, c=c)

        return x
