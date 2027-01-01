# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""
Modified from https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/unet.py
"""

import contextlib
import math
import sys
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.nn import (
    avg_pool_nd,
    checkpoint,
    conv_nd,
    linear,
    normalization,
    timestep_embedding_unchecked,
    validate_timestep_embedding_params,
    zero_module,
)

_TORCH_IS_COMPILING: Optional[Callable[[], bool]] = getattr(
    getattr(torch, "compiler", None), "is_compiling", None
)
_AUTOGRAD_C = getattr(torch._C, "_autograd", None)
_SAVED_TENSORS_HOOKS_IS_ENABLED: Optional[Callable[[], bool]] = getattr(
    _AUTOGRAD_C, "_saved_tensors_hooks_is_enabled", None
)
_TOP_SAVED_TENSORS_HOOKS: Optional[Callable[[bool], Any]] = getattr(
    _AUTOGRAD_C, "_top_saved_tensors_default_hooks", None
)
_SAVED_TENSORS_HOOKS_DISABLE: Optional[Callable[[str], None]] = getattr(
    _AUTOGRAD_C, "_saved_tensors_hooks_disable", None
)
_SAVED_TENSORS_HOOKS_ENABLE: Optional[Callable[[], None]] = getattr(
    _AUTOGRAD_C, "_saved_tensors_hooks_enable", None
)


def _has_active_saved_tensors_hooks() -> bool:
    """Return True iff a saved-tensors default hook pair is active on the stack.

    Note that ``_saved_tensors_hooks_is_enabled()`` returns True whenever hooks
    are *permitted* (including normal eager mode); it returns False only inside
    ``torch.autograd.graph.disable_saved_tensors_hooks(...)``.
    """
    if _SAVED_TENSORS_HOOKS_IS_ENABLED is None or not _SAVED_TENSORS_HOOKS_IS_ENABLED():
        return False
    if _TOP_SAVED_TENSORS_HOOKS is not None:
        return _TOP_SAVED_TENSORS_HOOKS(False) is not None
    if (
        _SAVED_TENSORS_HOOKS_DISABLE is not None
        and _SAVED_TENSORS_HOOKS_ENABLE is not None
    ):
        try:
            _SAVED_TENSORS_HOOKS_DISABLE("")
        except RuntimeError:
            return True
        finally:
            _SAVED_TENSORS_HOOKS_ENABLE()
    return False


_TORCH_MAJOR_MINOR = tuple(
    int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
)


def _is_compiling() -> bool:
    if _TORCH_IS_COMPILING is not None:
        return bool(_TORCH_IS_COMPILING())
    return "torch._dynamo" in sys.modules and bool(torch._dynamo.is_compiling())


def _math_sdp_context():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    return torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_math=True, enable_mem_efficient=False
    )


_AUTOCAST_DEVICE_TYPES = frozenset({"cpu", "cuda", "xpu", "mps", "hpu", "mtia"})


# Dynamo cannot trace torch.amp.is_autocast_available on PyTorch 2.4-2.8. The
# answer depends only on the device type string, so compiled code evaluates it
# once at trace time and uses the result as a constant.
@torch.compiler.assume_constant_result
def _autocast_available(device_type: str) -> bool:
    # PyTorch 2.4+ knows every backend that supports autocast (including xla, ipu
    # and maia); older versions fall back to the static list.
    is_available = getattr(torch.amp, "is_autocast_available", None)
    if is_available is not None:
        return bool(is_available(device_type))
    return device_type in _AUTOCAST_DEVICE_TYPES


def _autocast_context(
    device_type: str,
    *,
    enabled: bool,
    dtype: Optional[torch.dtype] = None,
) -> Any:
    if not _autocast_available(device_type):
        return contextlib.nullcontext()
    if dtype is None:
        return torch.amp.autocast(device_type=device_type, enabled=enabled)
    return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def _capture_autocast_state(device_type: str) -> Tuple[str, bool, torch.dtype]:
    if not _autocast_available(device_type):
        return (device_type, False, torch.float32)
    # Prefer PyTorch 2.4+ device-qualified helpers (zero deprecation warnings)
    # and fall back to PyTorch 2.1-2.3 helpers when unavailable.
    get_dt = getattr(torch, "get_autocast_dtype", None)
    if get_dt is not None:
        try:
            return (
                device_type,
                bool(torch.is_autocast_enabled(device_type)),
                get_dt(device_type),
            )
        except (TypeError, RuntimeError):
            pass
    if device_type == "cpu":
        return (
            "cpu",
            bool(torch.is_autocast_cpu_enabled()),
            torch.get_autocast_cpu_dtype(),
        )
    if device_type == "cuda":
        return (
            "cuda",
            bool(torch.is_autocast_enabled()),
            torch.get_autocast_gpu_dtype(),
        )
    return (device_type, False, torch.float32)


def _capture_sdpa_backends():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "SDPBackend"):
        sb = torch.nn.attention.SDPBackend
        backends = []
        if torch.backends.cuda.flash_sdp_enabled():
            backends.append(sb.FLASH_ATTENTION)
        if torch.backends.cuda.mem_efficient_sdp_enabled():
            backends.append(sb.EFFICIENT_ATTENTION)
        if torch.backends.cuda.math_sdp_enabled():
            backends.append(sb.MATH)
        if (
            hasattr(sb, "CUDNN_ATTENTION")
            and hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
            and torch.backends.cuda.cudnn_sdp_enabled()
        ):
            backends.append(sb.CUDNN_ATTENTION)
        return ("new", backends)
    return (
        "old",
        (
            bool(torch.backends.cuda.flash_sdp_enabled()),
            bool(torch.backends.cuda.math_sdp_enabled()),
            bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        ),
    )


def _sdpa_backends_context(captured):
    kind, spec = captured
    if kind == "new":
        return torch.nn.attention.sdpa_kernel(spec)
    enable_flash, enable_math, enable_mem_efficient = spec
    return torch.backends.cuda.sdp_kernel(
        enable_flash=enable_flash,
        enable_math=enable_math,
        enable_mem_efficient=enable_mem_efficient,
    )


class _DoubleBackwardSafeSDPA(torch.autograd.Function):
    """Record fused SDPA once for 1st-order backward; route create_graph=True through MATH SDPA."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(q, k, v)
        ctx.autocast_state = _capture_autocast_state(q.device.type)
        ctx.sdpa_backends = _capture_sdpa_backends()
        # When saved-tensors hooks are active (e.g. torch.utils.checkpoint(...,
        # use_reentrant=False) or save_on_cpu()), do not pin a Python-referenced
        # forward_graph on ctx (which bypasses pack/unpack hooks and retains
        # full SDPA activations across all checkpointed layers). Backward falls
        # back to its recompute branch under the saved autocast/SDPA settings.
        if _has_active_saved_tensors_hooks():
            ctx.forward_graph = None
            return F.scaled_dot_product_attention(q, k, v)
        # Record the SDPA graph once under the caller's exact autocast and
        # sdpa_kernel backend settings so 1st-order backward executes a single
        # forward pass and matches native SDPA autograd bitwise.
        with torch.enable_grad():
            q_in = q.detach().requires_grad_(ctx.needs_input_grad[0])
            k_in = k.detach().requires_grad_(ctx.needs_input_grad[1])
            v_in = v.detach().requires_grad_(ctx.needs_input_grad[2])
            inputs = (q_in, k_in, v_in)
            out = F.scaled_dot_product_attention(q_in, k_in, v_in)
        ctx.forward_graph = (inputs, out)
        return out.detach()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v = ctx.saved_tensors
        dev_type, ac_enabled, ac_dtype = ctx.autocast_state
        if torch.is_grad_enabled():
            ctx.forward_graph = None
            # Double backward (e.g. ODESolver.compute_likelihood(enable_grad=True)
            # or GradScaler create_graph=True): keep q/k/v attached to the outer
            # autograd graph and scope autocast to the recomputed MATH forward
            # only so the backward runs outside autocast like native autograd.
            req = ctx.needs_input_grad
            if not any(req):
                return None, None, None
            with torch.enable_grad():
                # Fresh identity views give each positional slot an independent
                # graph-connected intermediate so shared/aliased dependencies
                # (e.g. _sdpa(q, q, v) or k = 2 * q) return exact partial
                # derivatives without double-counting in the outer autograd graph.
                inputs = tuple(
                    t.view_as(t) if need else t.detach()
                    for t, need in zip((q, k, v), req, strict=True)
                )
                with (
                    _autocast_context(dev_type, dtype=ac_dtype, enabled=ac_enabled),
                    _math_sdp_context(),
                ):
                    out = F.scaled_dot_product_attention(*inputs)
                req_inputs = [t for t, need in zip(inputs, req, strict=True) if need]
                req_grads = iter(
                    torch.autograd.grad(
                        out,
                        req_inputs,
                        grad_out,
                        create_graph=True,
                        allow_unused=True,
                    )
                )
            return tuple(next(req_grads) if need else None for need in req)
        req = ctx.needs_input_grad
        forward_graph, ctx.forward_graph = ctx.forward_graph, None
        if not any(req):
            return None, None, None
        if forward_graph is None:
            # Second backward through a retained graph: recompute the forward
            # under the saved autocast state and SDPA backend selection, then
            # run autograd.grad outside autocast.
            with torch.enable_grad():
                with (
                    _autocast_context(dev_type, dtype=ac_dtype, enabled=ac_enabled),
                    _sdpa_backends_context(ctx.sdpa_backends),
                ):
                    inputs = tuple(
                        t.detach().requires_grad_(need)
                        for t, need in zip((q, k, v), req, strict=True)
                    )
                    out = F.scaled_dot_product_attention(*inputs)
        else:
            inputs, out = forward_graph
        req_inputs = [t for t, need in zip(inputs, req, strict=True) if need]
        req_grads = iter(torch.autograd.grad(out, req_inputs, grad_out))
        return tuple(next(req_grads) if need else None for need in req)


def _has_forward_ad_or_functorch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    for tensor in (q, k, v):
        if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
            return True
        if torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


def _math_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pure differentiable attention avoiding contextlib/sdpa_kernel under compiled functorch."""
    dev_type, ac_enabled, ac_dtype = _capture_autocast_state(q.device.type)
    eff_dtype = (
        ac_dtype
        if (ac_enabled and q.dtype in (torch.float16, torch.bfloat16, torch.float32))
        else q.dtype
    )
    acc_dtype = torch.float64 if eff_dtype == torch.float64 else torch.float32
    s_half = 1.0 / math.sqrt(math.sqrt(q.shape[-1]))
    with _autocast_context(dev_type, enabled=False):
        q_eff = q.to(dtype=eff_dtype)
        k_eff = k.to(dtype=eff_dtype)
        v_eff = v.to(dtype=eff_dtype)
        scores = torch.matmul(
            q_eff.to(dtype=acc_dtype) * s_half,
            k_eff.to(dtype=acc_dtype).transpose(-2, -1) * s_half,
        )
        # Keep both softmax probabilities and the weighted value reduction in
        # acc_dtype before casting the output to eff_dtype so small fp16
        # attention weights do not flush to zero prior to scaling by v.
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, v_eff.to(dtype=acc_dtype)).to(dtype=eff_dtype)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if _is_compiling():
        if _TORCH_MAJOR_MINOR >= (2, 5):
            use_math = torch._C._are_functorch_transforms_active()
        else:
            # Dynamo can trace _are_functorch_transforms_active() only on
            # PyTorch 2.5+. PyTorch 2.4 can trace torch.func transforms and
            # _math_sdpa; 2.1-2.3 can trace neither, so they keep fused SDPA.
            use_math = _TORCH_MAJOR_MINOR >= (2, 4)
        if use_math:
            return _math_sdpa(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)
    if torch.jit.is_tracing():
        return F.scaled_dot_product_attention(q, k, v)
    if torch._C._are_functorch_transforms_active() or _has_forward_ad_or_functorch(
        q, k, v
    ):
        return _math_sdpa(q, k, v)
    if not torch.is_grad_enabled():
        return F.scaled_dot_product_attention(q, k, v)
    return _DoubleBackwardSafeSDPA.apply(q, k, v)


class ConstantEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.embedding_table = nn.Parameter(torch.empty((1, out_channels)))
        nn.init.uniform_(self.embedding_table, -(in_channels**0.5), in_channels**0.5)

    def forward(self, emb):
        return self.embedding_table.repeat(emb.shape[0], 1)


class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads_channels: int,
        output_dim: Optional[int] = None,
    ):
        super().__init__()
        if (
            isinstance(num_heads_channels, bool)
            or not isinstance(num_heads_channels, int)
            or num_heads_channels <= 0
            or embed_dim % num_heads_channels != 0
        ):
            raise ValueError(
                f"embed_dim {embed_dim} is not divisible by positive int "
                f"num_heads_channels {num_heads_channels}."
            )
        self.positional_embedding = nn.Parameter(
            torch.randn(embed_dim, spacial_dim**2 + 1) / embed_dim**0.5
        )
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        x = x.flatten(2)  # NC(HW)
        x = torch.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x: Any, emb: Any) -> Any:  # type: ignore[override]
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        if x.shape[1] != self.channels:
            raise ValueError(
                f"Expected input with {self.channels} channels, got {x.shape[1]}."
            )
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            if self.channels != self.out_channels:
                raise ValueError(
                    f"Downsample with use_conv=False requires channels == out_channels, "
                    f"got {self.channels} and {self.out_channels}."
                )
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        if x.shape[1] != self.channels:
            raise ValueError(
                f"Expected input with {self.channels} channels, got {x.shape[1]}."
            )
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        emb_off=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        self.h_upd: nn.Module
        self.x_upd: nn.Module
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers: nn.Module
        if emb_off:
            self.emb_layers = ConstantEmbedding(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            )
        else:
            self.emb_layers = nn.Sequential(
                nn.SiLU(),
                linear(
                    emb_channels,
                    (
                        2 * self.out_channels
                        if use_scale_shift_norm
                        else self.out_channels
                    ),
                ),
            )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.
        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward,
            (x, emb),
            self.parameters(),
            self.use_checkpoint and self.training,
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            if (
                isinstance(num_head_channels, bool)
                or not isinstance(num_head_channels, int)
                or num_head_channels <= 0
                or channels % num_head_channels != 0
            ):
                raise ValueError(
                    f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
                )
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        self.attention: nn.Module
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(
            self._forward,
            (x,),
            self.parameters(),
            self.use_checkpoint and self.training,
        )

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.flatten(2)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial**2) * c
    model.total_ops += torch.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        if isinstance(n_heads, bool) or not isinstance(n_heads, int) or n_heads <= 0:
            raise ValueError(f"n_heads must be a positive integer, got {n_heads!r}.")
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        if width % (3 * self.n_heads) != 0:
            raise ValueError(
                f"qkv channel dimension {width} must be divisible by 3 * n_heads ({3 * self.n_heads})."
            )
        ch = width // (3 * self.n_heads)
        q, k, v = (
            qkv.reshape(bs, self.n_heads, 3, ch, length)
            .permute(2, 0, 1, 4, 3)
            .contiguous()
            .unbind(0)
        )
        a = _sdpa(q, k, v)
        return a.transpose(-2, -1).reshape(bs, self.n_heads * ch, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        if isinstance(n_heads, bool) or not isinstance(n_heads, int) or n_heads <= 0:
            raise ValueError(f"n_heads must be a positive integer, got {n_heads!r}.")
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        if width % (3 * self.n_heads) != 0:
            raise ValueError(
                f"qkv channel dimension {width} must be divisible by 3 * n_heads ({3 * self.n_heads})."
            )
        ch = width // (3 * self.n_heads)
        q, k, v = (
            qkv.reshape(bs, 3, self.n_heads, ch, length)
            .permute(1, 0, 2, 4, 3)
            .contiguous()
            .unbind(0)
        )
        a = _sdpa(q, k, v)
        return a.transpose(-2, -1).reshape(bs, self.n_heads * ch, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class _ZeroTimeEmbed:
    """Picklable, non-``nn.Module`` zero time embedding for ``ignore_time=True``."""

    def __init__(self, time_embed_dim: int) -> None:
        self.time_embed_dim = time_embed_dim

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            x.shape[0], self.time_embed_dim, device=x.device, dtype=x.dtype
        )


@dataclass(eq=False)
class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    """

    in_channels: int
    model_channels: int = 128
    out_channels: int = 3
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int, ...] = (1, 2, 2, 2)
    dropout: float = 0.0
    channel_mult: Tuple[int, ...] = (1, 2, 4, 8)
    conv_resample: bool = True
    dims: int = 2
    num_classes: Optional[int] = None
    use_checkpoint: bool = False
    num_heads: int = 1
    num_head_channels: int = -1
    num_heads_upsample: int = -1
    use_scale_shift_norm: bool = False
    resblock_updown: bool = False
    use_new_attention_order: bool = False
    with_fourier_features: bool = False
    ignore_time: bool = False
    input_projection: bool = True

    image_size: int = -1  # not used...
    _target_: str = "lib.models.gd_unet.UNetModel"
    time_factor: float = 1.0

    _TIME_FACTOR_STATE_KEY = "_time_factor"
    _LEGACY_TIME_EMBED_KEYS = (
        "time_embed.0.weight",
        "time_embed.0.bias",
        "time_embed.2.weight",
        "time_embed.2.bias",
    )

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if not self.ignore_time:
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
        self._pending_legacy_tf_prefix = None
        key = prefix + self._TIME_FACTOR_STATE_KEY
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # Inspect legacy time_embed keys and validate effective _time_factor
        # AFTER super()._load_from_state_dict runs any user-registered migration
        # pre-hooks on self and BEFORE PyTorch recurses into child submodules
        # (UNetModel owns no direct parameters).
        has_full_legacy_time_embed = all(
            (prefix + k) in state_dict for k in self._LEGACY_TIME_EMBED_KEYS
        )
        self._check_time_factor_state_dict(state_dict, prefix, strict=False)
        if not self.ignore_time and key in state_dict:
            if key in unexpected_keys:
                unexpected_keys.remove(key)
            return

        if not self.ignore_time and self.time_factor != 1.0:
            if has_full_legacy_time_embed:
                missing_keys.append(key)
            else:
                # Defer check to post-hook in case a descendant pre-hook
                # (e.g. on time_embed[0]) migrates legacy time_embed keys.
                self._pending_legacy_tf_prefix = prefix

    def _check_time_factor_state_dict(
        self, state_dict, prefix: str, strict: bool
    ) -> None:
        if self.ignore_time:
            return
        key = prefix + self._TIME_FACTOR_STATE_KEY
        if key in state_dict:
            loaded_val = state_dict[key]
            if (
                not isinstance(loaded_val, torch.Tensor)
                or loaded_val.numel() != 1
                or loaded_val.dtype == torch.bool
                or loaded_val.dtype.is_complex
            ):
                raise RuntimeError(
                    f"Invalid {key} in state_dict: expected numeric scalar tensor."
                )
            if loaded_val.is_meta:
                has_real_weights = any(
                    isinstance(state_dict.get(prefix + k), torch.Tensor)
                    and not state_dict[prefix + k].is_meta
                    for k in self._LEGACY_TIME_EMBED_KEYS
                )
                if has_real_weights:
                    raise RuntimeError(
                        f"Invalid {key} in state_dict: meta metadata cannot accompany materialized weights."
                    )
                return
            _, validated_tf = validate_timestep_embedding_params(
                dim=self.model_channels,
                max_period=10000,
                time_factor=float(loaded_val.item()),
            )
            if validated_tf != self.time_factor:
                raise ValueError(
                    f"Checkpoint time_factor ({validated_tf}) does not match "
                    f"configured UNetModel time_factor ({self.time_factor})."
                )
            return

        if strict and self.time_factor != 1.0:
            has_full_legacy_time_embed = all(
                (prefix + k) in state_dict for k in self._LEGACY_TIME_EMBED_KEYS
            )
            if has_full_legacy_time_embed:
                raise RuntimeError(
                    f"Missing key(s) in state_dict: {key!r} "
                    f"(legacy checkpoint cannot load strictly with time_factor={self.time_factor})."
                )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._check_time_factor_state_dict(state_dict, "", strict=strict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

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
        module._check_time_factor_state_dict(state_dict, prefix, strict=False)

    @staticmethod
    def _finalize_time_factor_post_hook(module, incompatible_keys):
        prefix = getattr(module, "_pending_legacy_tf_prefix", None)
        module._pending_legacy_tf_prefix = None
        if prefix is None or module.ignore_time or module.time_factor == 1.0:
            return
        key = prefix + module._TIME_FACTOR_STATE_KEY
        missing = incompatible_keys.missing_keys
        if key not in missing and not any(
            (prefix + k) in missing for k in module._LEGACY_TIME_EMBED_KEYS
        ):
            missing.append(key)

    def __post_init__(self):
        super().__init__()

        _, self.time_factor = validate_timestep_embedding_params(
            dim=self.model_channels, max_period=10000, time_factor=self.time_factor
        )
        # Register unbound functions so hook dicts never capture a bound
        # reference cycle to self (allowing immediate `del model` free).
        self._register_load_state_dict_pre_hook(
            type(self)._validate_time_factor_pre_hook, with_module=True
        )
        self.register_load_state_dict_post_hook(
            type(self)._finalize_time_factor_post_hook
        )

        if self.with_fourier_features and not self.input_projection:
            raise ValueError(
                "with_fourier_features=True requires input_projection=True."
            )
        proj_in_channels = (
            self.in_channels * 5 if self.with_fourier_features else self.in_channels
        )

        if self.num_heads_upsample == -1:
            self.num_heads_upsample = self.num_heads

        self.time_embed_dim = self.model_channels * 4
        self.time_embed: Callable[[torch.Tensor], torch.Tensor]
        if self.ignore_time:
            # Plain module-level callable avoids both a closure reference cycle to
            # self and PicklingError under pickle.dumps / torch.save while keeping
            # state_dict() / named_modules() unchanged.
            self.time_embed = _ZeroTimeEmbed(self.time_embed_dim)
        else:
            self.time_embed = nn.Sequential(
                linear(self.model_channels, self.time_embed_dim),
                nn.SiLU(),
                linear(self.time_embed_dim, self.time_embed_dim),
            )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(
                self.num_classes + 1, self.time_embed_dim, padding_idx=self.num_classes
            )

        ch = input_ch = int(self.channel_mult[0] * self.model_channels)
        if self.input_projection:
            self.input_blocks = nn.ModuleList(
                [
                    TimestepEmbedSequential(
                        conv_nd(self.dims, proj_in_channels, ch, 3, padding=1)
                    )
                ]
            )
        else:
            self.input_blocks = nn.ModuleList(
                [TimestepEmbedSequential(torch.nn.Identity())]
            )
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        for level, mult in enumerate(self.channel_mult):
            for _ in range(self.num_res_blocks):
                layers: List[nn.Module] = [
                    ResBlock(
                        ch,
                        self.time_embed_dim,
                        self.dropout,
                        out_channels=int(mult * self.model_channels),
                        dims=self.dims,
                        use_checkpoint=self.use_checkpoint,
                        use_scale_shift_norm=self.use_scale_shift_norm,
                        emb_off=self.ignore_time and self.num_classes is None,
                    )
                ]
                ch = int(mult * self.model_channels)
                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=self.use_checkpoint,
                            num_heads=self.num_heads,
                            num_head_channels=self.num_head_channels,
                            use_new_attention_order=self.use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(self.channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            self.dropout,
                            out_channels=out_ch,
                            dims=self.dims,
                            use_checkpoint=self.use_checkpoint,
                            use_scale_shift_norm=self.use_scale_shift_norm,
                            down=True,
                            emb_off=self.ignore_time and self.num_classes is None,
                        )
                        if self.resblock_updown
                        else Downsample(
                            ch, self.conv_resample, dims=self.dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                self.time_embed_dim,
                self.dropout,
                dims=self.dims,
                use_checkpoint=self.use_checkpoint,
                use_scale_shift_norm=self.use_scale_shift_norm,
                emb_off=self.ignore_time and self.num_classes is None,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=self.use_checkpoint,
                num_heads=self.num_heads,
                num_head_channels=self.num_head_channels,
                use_new_attention_order=self.use_new_attention_order,
            ),
            ResBlock(
                ch,
                self.time_embed_dim,
                self.dropout,
                dims=self.dims,
                use_checkpoint=self.use_checkpoint,
                use_scale_shift_norm=self.use_scale_shift_norm,
                emb_off=self.ignore_time and self.num_classes is None,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(self.channel_mult))[::-1]:
            for i in range(self.num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        self.time_embed_dim,
                        self.dropout,
                        out_channels=int(self.model_channels * mult),
                        dims=self.dims,
                        use_checkpoint=self.use_checkpoint,
                        use_scale_shift_norm=self.use_scale_shift_norm,
                        emb_off=self.ignore_time and self.num_classes is None,
                    )
                ]
                ch = int(self.model_channels * mult)
                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=self.use_checkpoint,
                            num_heads=self.num_heads_upsample,
                            num_head_channels=self.num_head_channels,
                            use_new_attention_order=self.use_new_attention_order,
                        )
                    )
                if level and i == self.num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            self.dropout,
                            out_channels=out_ch,
                            dims=self.dims,
                            use_checkpoint=self.use_checkpoint,
                            use_scale_shift_norm=self.use_scale_shift_norm,
                            up=True,
                            emb_off=self.ignore_time and self.num_classes is None,
                        )
                        if self.resblock_updown
                        else Upsample(
                            ch, self.conv_resample, dims=self.dims, out_channels=out_ch
                        )
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(self.dims, input_ch, self.out_channels, 3, padding=1)),
        )

    def forward(self, x, timesteps, extra=None):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param extra: optional mapping of conditioning tensors (e.g. "label", "concat_conditioning").
        :return: an [N x C x ...] Tensor of outputs.
        """
        if extra is None:
            extra = {}

        if self.with_fourier_features:
            z_f = base2_fourier_features(x, start=6, stop=8, step=1)
            x = torch.cat([x, z_f], dim=1)

        hs = []
        emb = self.time_embed(
            timestep_embedding_unchecked(
                timesteps, self.model_channels, time_factor=self.time_factor
            ).to(x)
        )

        if self.ignore_time:
            emb = emb * 0.0

        if self.num_classes is not None:
            y = extra.get("label")
            if y is None:
                # Pad index self.num_classes represents dropped class conditioning.
                y = torch.full(
                    (x.size(0),), self.num_classes, dtype=torch.long, device=x.device
                )
            if y.shape != x.shape[:1]:
                raise ValueError(
                    f"Labels have shape {y.shape}, which does not match the batch dimension of the input {x.shape}"
                )
            emb = emb + self.label_emb(y)

        h = x
        if "concat_conditioning" in extra:
            h = torch.cat([x, extra["concat_conditioning"]], dim=1)

        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)
        h = self.middle_block(h, emb)
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        h = h.type(x.dtype)
        result = self.out(h)
        return result


# Based on https://github.com/google-research/vdm/blob/main/model_vdm.py
def base2_fourier_features(
    inputs: torch.Tensor, start: int = 0, stop: int = 8, step: int = 1
) -> torch.Tensor:
    # Compute frequencies and trig in >= float32 with AMP autocast disabled so
    # bf16/fp16 inputs do not suffer phase collapse or overflow on high octaves.
    compute_dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
    autocast_dev = (
        inputs.device.type if inputs.device.type in ("cuda", "cpu") else "cpu"
    )
    with torch.amp.autocast(device_type=autocast_dev, enabled=False):
        freqs = torch.arange(
            start, stop, step, device=inputs.device, dtype=compute_dtype
        )

        # Create Base 2 Fourier features
        w = 2.0**freqs * 2 * np.pi
        w = torch.tile(w[None, :], (1, inputs.size(1)))

        # Compute features
        h = torch.repeat_interleave(inputs.to(dtype=compute_dtype), len(freqs), dim=1)
        h = w.view(1, -1, *([1] * (inputs.ndim - 2))) * h
        h = torch.cat([torch.sin(h), torch.cos(h)], dim=1)
    return h.to(dtype=inputs.dtype) if inputs.is_floating_point() else h
