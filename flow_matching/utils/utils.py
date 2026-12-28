# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Optional

import torch
from torch import Tensor

# Typed binding of torch.jit.is_tracing (untyped and not re-exported under
# mypy --strict); the default keeps working if a future PyTorch drops it.
_jit_is_tracing: Callable[[], bool] = getattr(torch.jit, "is_tracing", lambda: False)


def unsqueeze_to_match(source: Tensor, target: Tensor, how: str = "suffix") -> Tensor:
    """
    Unsqueeze the source tensor to match the dimensionality of the target tensor.

    Args:
        source (Tensor): The source tensor to be unsqueezed.
        target (Tensor): The target tensor to match the dimensionality of.
        how (str, optional): Whether to unsqueeze the source tensor at the beginning
            ("prefix") or end ("suffix"). Defaults to "suffix".

    Raises:
        AssertionError: If ``how`` is neither ``"prefix"`` nor ``"suffix"``.

    Returns:
        Tensor: The unsqueezed source tensor.
    """
    if how != "prefix" and how != "suffix":
        raise AssertionError(
            f"{how} is not supported, only 'prefix' and 'suffix' are supported."
        )

    dim_diff = target.dim() - source.dim()

    for _ in range(dim_diff):
        if how == "prefix":
            source = source.unsqueeze(0)
        elif how == "suffix":
            source = source.unsqueeze(-1)

    return source


def expand_tensor_like(input_tensor: Tensor, expand_to: Tensor) -> Tensor:
    """Expand a 1-D per-example tensor to match the shape of ``expand_to``.

    Reshapes ``input_tensor`` from ``(batch_size,)`` to ``(batch_size, 1, ..., 1)``
    and broadcasts it across all trailing dimensions of ``expand_to``.

    Args:
        input_tensor (Tensor): 1-D tensor of shape ``(batch_size,)``.
        expand_to (Tensor): Target tensor of shape ``(batch_size, ...)``.

    Raises:
        AssertionError: If ``input_tensor`` is not 1-D, if ``expand_to`` is 0-D, or
            if its leading dimension does not match ``expand_to.shape[0]``.

    Returns:
        Tensor: Broadcast tensor with shape matching ``expand_to`` (a zero-copy
            view when autograd is disabled, or a cloned-base broadcast view when
            autograd is enabled so downstream backward passes stay isolated from
            in-place caller mutations and inference-mode inputs).
    """
    if input_tensor.ndim != 1:
        raise AssertionError("Input tensor must be a 1d vector.")
    if expand_to.ndim < 1:
        raise AssertionError(
            f"Target tensor expand_to must have at least 1 dimension, got shape {tuple(expand_to.shape)}."
        )
    if input_tensor.shape[0] != expand_to.shape[0]:
        raise AssertionError(
            f"The first (batch_size) dimension must match. Got shape {input_tensor.shape} and {expand_to.shape}."
        )

    dim_diff = expand_to.ndim - input_tensor.ndim
    # Keep a compact O(B) snapshot when autograd is enabled or under
    # torch.jit.trace (whose check pass re-runs under no_grad) so downstream
    # differentiable callers (e.g. CondOTProbPath.sample) stay isolated from
    # subsequent in-place mutations to input_tensor and can save inference-mode
    # time grids for backward. Under no_grad / inference_mode, return a true
    # zero-copy broadcast view.
    if torch.is_grad_enabled() or _jit_is_tracing():
        input_tensor = input_tensor.clone()
    return input_tensor.reshape(input_tensor.shape[0], *([1] * dim_diff)).expand_as(
        expand_to
    )


def gradient(
    output: Tensor,
    x: Tensor,
    grad_outputs: Optional[Tensor] = None,
    create_graph: bool = False,
    retain_graph: Optional[bool] = None,
    allow_unused: bool = False,
) -> Tensor:
    """
    Compute the gradient of the inner product of output and grad_outputs w.r.t :math:`x`.

    Args:
        output (Tensor): [N, D] Output of the function.
        x (Tensor): [N, d_1, d_2, ... ] input
        grad_outputs (Optional[Tensor]): [N, D] Gradient of outputs, if `None`,
            then will use a tensor of ones
        create_graph (bool): If True, graph of the derivative will be constructed, allowing
            to compute higher order derivative products. Defaults to False.
        retain_graph (Optional[bool]): If False, the graph used to compute the grad will be
            freed. Defaults to the value of ``create_graph``.
        allow_unused (bool): If True, returns zeros with the shape of ``x`` when ``x`` was
            not used to compute ``output`` instead of raising ``RuntimeError``. Defaults to False.

    Raises:
        TypeError: If ``allow_unused`` is not a ``bool``.
        RuntimeError: If ``grad_outputs`` shape does not match ``output`` or if ``x`` is
            unused when ``allow_unused=False``.

    Returns:
        Tensor: [N, d_1, d_2, ... ]. the gradient w.r.t x.
    """
    if type(allow_unused) is not bool:
        raise TypeError(
            f"allow_unused must be a bool, got {type(allow_unused).__name__}."
        )
    if grad_outputs is None:
        grad_outputs = torch.ones_like(output).detach()
    elif grad_outputs.shape != output.shape:
        raise RuntimeError(
            f"Mismatch in shape: grad_outputs has shape {tuple(grad_outputs.shape)} "
            f"but output has shape {tuple(output.shape)}."
        )
    if allow_unused and not output.requires_grad:
        return torch.zeros_like(x)
    grad = torch.autograd.grad(
        output,
        x,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=allow_unused,
    )[0]
    if grad is None:
        return torch.zeros_like(x)
    return grad
