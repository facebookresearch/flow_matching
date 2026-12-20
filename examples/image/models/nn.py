# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
"""
Various utilities for neural networks.
Taken from https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/nn.py
"""

import math
import struct

import torch as th
import torch.nn as nn


# PyTorch 1.7 has SiLU, but we support PyTorch 1.5.
class SiLU(nn.Module):
    def forward(self, x):
        return x * th.sigmoid(x)


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def conv_nd(dims, *args, **kwargs):
    """
    Create a 1D, 2D, or 3D convolution module.
    """
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def linear(*args, **kwargs):
    """
    Create a linear module.
    """
    return nn.Linear(*args, **kwargs)


def avg_pool_nd(dims, *args, **kwargs):
    """
    Create a 1D, 2D, or 3D average pooling module.
    """
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")


def update_ema(target_params, source_params, rate=0.99):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.
    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src, alpha=1 - rate)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """
    Scale the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def normalization(channels):
    """
    Make a standard normalization layer.
    :param channels: number of input channels.
    :return: an nn.Module for normalization.
    """
    return GroupNorm32(32, channels)


def validate_timestep_embedding_params(dim, max_period=10000, time_factor=1.0):
    if isinstance(max_period, bool) or not isinstance(max_period, (int, float)):
        raise TypeError(
            f"max_period must be a positive number, got {type(max_period).__name__}."
        )
    if isinstance(time_factor, bool) or not isinstance(time_factor, (int, float)):
        raise TypeError(
            f"time_factor must be a positive number, got {type(time_factor).__name__}."
        )
    if not math.isfinite(max_period) or max_period <= 0:
        raise ValueError(f"max_period must be positive and finite, got {max_period}.")
    if not math.isfinite(time_factor) or time_factor <= 0:
        raise ValueError(f"time_factor must be positive and finite, got {time_factor}.")

    max_period_f = float(max_period)
    time_factor_f = float(time_factor)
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
        safe_fp32_phase_max = float(th.finfo(th.float32).max) * (1.0 - 1e-5)
        log_safe_fp32_max = math.log(safe_fp32_phase_max)
        max_log_freq = max(0.0, -math.log(max_period_f) * (half - 1) / half)
        if (
            max_log_freq > log_safe_fp32_max
            or (math.log(tf_fp32) + max_log_freq) > log_safe_fp32_max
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
        if not math.isfinite(max_phase_fp32) or max_phase_fp32 > safe_fp32_phase_max:
            raise ValueError(
                f"Combination of time_factor={time_factor}, max_period={max_period}, "
                f"and dim={dim} overflows float32 sinusoidal phase."
            )
    return max_period_f, time_factor_f


def timestep_embedding(timesteps, dim, max_period=10000, time_factor=1.0):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :param time_factor: optional multiplier applied to ``timesteps`` before
                        sinusoidal encoding. Defaults to 1.0 to preserve
                        compatibility with released image checkpoints.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    max_period_f, time_factor_f = validate_timestep_embedding_params(
        dim=dim, max_period=max_period, time_factor=time_factor
    )
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period_f) * th.arange(start=0, end=half, dtype=th.float32) / half
    ).to(device=timesteps.device)
    args = (timesteps[:, None].float() * time_factor_f) * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def checkpoint(func, inputs, params, flag):
    """
    Evaluate a function without caching intermediate activations, allowing for
    reduced memory at the expense of extra compute in the backward pass.
    :param func: the function to evaluate.
    :param inputs: the argument sequence to pass to `func`.
    :param params: a sequence of parameters `func` depends on but does not
                   explicitly take as arguments.
    :param flag: if False, disable gradient checkpointing.
    """
    if flag:
        # Use pytorch's activation checkpointing.  This has support for fp16 autocast
        return th.utils.checkpoint.checkpoint(func, *inputs)
        # args = tuple(inputs) + tuple(params)
        # return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)


class CheckpointFunction(th.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])
        with th.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
        with th.enable_grad():
            # Fixes a bug where the first op in run_function modifies the
            # Tensor storage in place, which is not allowed for detach()'d
            # Tensors.
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
            output_tensors = ctx.run_function(*shallow_copies)
        input_grads = th.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )
        del ctx.input_tensors
        del ctx.input_params
        del output_tensors
        return (None, None) + input_grads
