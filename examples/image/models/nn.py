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

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


# PyTorch 1.7 has SiLU, but we support PyTorch 1.5.
class SiLU(nn.Module):
    def forward(self, x):
        return x * th.sigmoid(x)


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        compute_dtype = th.float32 if x.dtype in (th.float16, th.bfloat16) else x.dtype
        return F.group_norm(
            x.to(dtype=compute_dtype),
            self.num_groups,
            None if self.weight is None else self.weight.to(dtype=compute_dtype),
            None if self.bias is None else self.bias.to(dtype=compute_dtype),
            self.eps,
        ).to(dtype=x.dtype)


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
    with th.no_grad():
        for targ, src in zip(target_params, source_params, strict=True):
            targ.detach().mul_(rate).add_(src.detach(), alpha=1 - rate)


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


_FP32_MAX = float(th.finfo(th.float32).max)
_FP32_MIN_NORMAL = float(th.finfo(th.float32).tiny)
_SAFE_FP32_PHASE_MAX = _FP32_MAX * (1.0 - 1e-5)
_LOG_SAFE_FP32_PHASE_MAX = math.log(_SAFE_FP32_PHASE_MAX)


def validate_timestep_embedding_params(dim, max_period=10000, time_factor=1.0):
    if type(dim) is not int:
        raise TypeError(f"dim must be a positive int, got {type(dim).__name__}.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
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


def timestep_embedding_unchecked(timesteps, dim, max_period=10000.0, time_factor=1.0):
    if timesteps.ndim != 1:
        raise ValueError(
            f"Expected 1-D timesteps tensor of shape (N,), got shape {tuple(timesteps.shape)}."
        )
    half = dim // 2
    compute_dtype = th.float64 if timesteps.dtype == th.float64 else th.float32
    freqs = th.exp(
        -math.log(max_period)
        * th.arange(start=0, end=half, dtype=compute_dtype, device=timesteps.device)
        / half
    )
    args = (timesteps[:, None].to(dtype=compute_dtype) * time_factor) * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat(
            [
                embedding,
                th.zeros(
                    (timesteps.shape[0], 1),
                    device=embedding.device,
                    dtype=embedding.dtype,
                ),
            ],
            dim=-1,
        )
    return embedding


def timestep_embedding(timesteps, dim, max_period=10000, time_factor=1.0):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :param time_factor: optional multiplier applied to ``timesteps`` before
                        sinusoidal encoding. Defaults to 1.0 to preserve
                        compatibility with existing/legacy image checkpoints.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    max_period_f, time_factor_f = validate_timestep_embedding_params(
        dim=dim, max_period=max_period, time_factor=time_factor
    )
    return timestep_embedding_unchecked(
        timesteps=timesteps,
        dim=dim,
        max_period=max_period_f,
        time_factor=time_factor_f,
    )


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
        # Use non-reentrant activation checkpointing so fp16 autocast, DDP,
        # and inputs with requires_grad=False all compute gradients reliably.
        return th.utils.checkpoint.checkpoint(func, *inputs, use_reentrant=False)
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
