# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import sys
from typing import Callable, Optional

import torch
from torch import Tensor

# Typed binding of torch.jit.is_tracing (untyped and not re-exported under
# mypy --strict); the default keeps working if a future PyTorch drops it.
_jit_is_tracing: Callable[[], bool] = getattr(torch.jit, "is_tracing", lambda: False)

_COMPILER_IS_COMPILING: Optional[Callable[[], bool]] = getattr(
    getattr(torch, "compiler", None), "is_compiling", None
)


def _is_compiling() -> bool:
    """Return True when executing inside a ``torch.compile`` trace."""
    if _COMPILER_IS_COMPILING is not None:
        return bool(_COMPILER_IS_COMPILING())
    # PyTorch < 2.3: compilation implies torch._dynamo is already imported.
    return "torch._dynamo" in sys.modules and bool(torch._dynamo.is_compiling())


def _is_fake_tensor(tensor: Tensor) -> bool:
    """Return True when ``tensor`` is a PyTorch ``FakeTensor``."""
    sub = getattr(torch, "_subclasses", None)
    ft = getattr(sub, "fake_tensor", None) if sub is not None else None
    is_fake: Optional[Callable[[Tensor], bool]] = (
        getattr(ft, "is_fake", None) if ft is not None else None
    )
    return bool(is_fake(tensor)) if is_fake is not None else False


def _has_active_proxy_mode() -> bool:
    """Return True when an FX proxy tracing mode is actively recording ops.

    Handles regular and ``pre_dispatch=True`` ``make_fx`` tracing as well as
    ``disable_proxy_modes_tracing()`` across PyTorch 2.1.2 through 2.16+.
    """
    fx_mod = getattr(torch, "fx", None)
    exp_mod = getattr(fx_mod, "experimental", None) if fx_mod is not None else None
    pt_mod = getattr(exp_mod, "proxy_tensor", None) if exp_mod is not None else None
    if pt_mod is None:
        return False
    # On PyTorch >= 2.5, get_proxy_mode() covers both regular and pre-dispatch
    # PROXY infra modes and respects disable_proxy_modes_tracing().
    get_proxy_mode = getattr(pt_mod, "get_proxy_mode", None)
    if get_proxy_mode is not None:
        return bool(get_proxy_mode() is not None)
    proxy_cls = getattr(pt_mod, "ProxyTorchDispatchMode", None)
    pd = getattr(getattr(torch, "utils", None), "_python_dispatch", None)
    get_stack = getattr(pd, "_get_current_dispatch_mode_stack", None)
    if (
        proxy_cls is not None
        and get_stack is not None
        and any(
            isinstance(m, proxy_cls) and getattr(m, "enable_tracing", True)
            for m in get_stack()
        )
    ):
        return True
    # PyTorch 2.1-2.4 pre-dispatch tracing keeps its proxy mode off the regular
    # stack and pushes a PreDispatchTorchFunctionMode.
    pre_cls = getattr(pt_mod, "PreDispatchTorchFunctionMode", None)
    ov = getattr(torch, "overrides", None)
    len_tf = getattr(ov, "_len_torch_function_stack", None)
    get_tf = getattr(ov, "_get_current_function_mode_stack", None)
    if (
        pre_cls is None
        or get_tf is None
        or (len_tf is not None and len_tf() == 0)
        or not any(isinstance(m, pre_cls) for m in get_tf())
    ):
        return False
    # PyTorch 2.3-2.4 disable_proxy_modes_tracing() unsets the pre-dispatch PROXY
    # mode slot; PyTorch 2.1-2.2 has no such slot and keeps tracing inside it.
    get_pre = getattr(
        getattr(torch, "_ops", None), "_get_dispatch_mode_pre_dispatch", None
    )
    mode_keys = getattr(getattr(torch, "_C", None), "_TorchDispatchModeKey", None)
    proxy_key = getattr(mode_keys, "PROXY", None)
    if get_pre is not None and proxy_key is not None:
        return bool(get_pre(proxy_key) is not None)
    return True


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
    expanded: Tensor = input_tensor.reshape(
        input_tensor.shape[0], *([1] * dim_diff)
    ).expand_as(expand_to)
    return expanded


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
