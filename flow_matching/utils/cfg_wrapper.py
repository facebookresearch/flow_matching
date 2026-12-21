# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import nn, Tensor

from flow_matching.utils.model_wrapper import ModelWrapper
from flow_matching.utils.utils import unsqueeze_to_match


def _validate_real_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}.")
    return out


def _promote_cfg_dtype(d1: torch.dtype, d2: torch.dtype) -> torch.dtype:
    """Pure-Python floating dtype promotion (Dynamo-safe on PyTorch 2.1+)."""
    if d1 == d2:
        return d1
    if d1 == torch.float64 or d2 == torch.float64:
        return torch.float64
    return torch.float32


class CFGModelWrapper(ModelWrapper):
    r"""Classifier-Free Guidance (CFG) wrapper for conditional flow models.

    Combines conditional and unconditional model predictions using:

    .. math::

        u_t^{\text{cfg}}(x \mid y)
        = u_t(x \mid \varnothing) + w \, \bigl(u_t(x \mid y) - u_t(x \mid \varnothing)\bigr)
        = (1 - w) \, u_t(x \mid \varnothing) + w \, u_t(x \mid y),

    where :math:`w = \text{guidance\_scale}`. When :math:`w = 1.0`, the wrapper
    evaluates only the conditional branch; when :math:`w = 0.0` and the guidance
    interval covers :math:`[0, 1]`, it evaluates only the unconditional branch.

    When ``guidance_interval=(t_min, t_max)`` is narrower than ``(0.0, 1.0)``,
    guidance is applied only for times :math:`t \in [t_{\min}, t_{\max}]`, and
    the unguided conditional prediction is returned outside that interval.

    Tensor values in ``uncond_kwargs`` are registered as named module buffers
    keyed by their UTF-8 hex keyword name (independent of dictionary insertion
    order) so calling ``.to(device)`` or ``.cuda()`` moves them together with
    the wrapped model parameters.

    Args:
        model (nn.Module): Wrapped conditional velocity or denoiser model
            accepting ``(x, t, **extras)``.
        guidance_scale (float): Classifier-free guidance weight :math:`w`.
            ``1.0`` returns the conditional prediction; ``0.0`` returns the
            unconditional prediction; values ``> 1.0`` extrapolate away from
            the unconditional prediction. Defaults to ``1.0``.
        uncond_kwargs (Optional[Mapping[str, Any]]): Keyword arguments that
            replace conditional entries in ``**extras`` when evaluating the
            unconditional branch (for example ``{"y": null_labels}`` or
            ``{"y": None}``). Defaults to ``None`` (empty mapping).
        guidance_interval (Tuple[float, float]): Closed time interval
            ``(t_min, t_max)`` with ``0.0 <= t_min <= t_max <= 1.0`` over which
            CFG is active. Outside this interval, the conditional prediction is
            returned verbatim for ``batched=False`` or batch-independent models
            with ``batched=True``. Defaults to ``(0.0, 1.0)``.
        batched (bool): If ``True``, concatenate conditional and unconditional
            inputs along batch dimension ``0`` into a single model forward pass
            of size ``2 * B`` whenever all differing keyword values are
            batch-aligned tensors of matching shape, dtype, and device. Assumes
            the wrapped ``model`` evaluates batch elements independently along
            dimension ``0``; pass ``batched=False`` for models with cross-sample
            batch coupling (for example eval-mode ``BatchNorm`` with
            ``track_running_stats=False``). Any extra ``Tensor`` whose leading
            dimension equals ``x.shape[0]`` is treated as batch-aligned along
            dimension ``0``; set ``batched=False`` if passing shared non-batch
            tensors whose first dimension happens to equal the batch size. Falls
            back to two sequential forward passes when replacement values are
            not batch-concatenable (for example ``None``). Defaults to ``True``.

    Raises:
        TypeError: If ``model`` is not an ``nn.Module``, ``guidance_scale`` or
            ``guidance_interval`` entries are not real numbers, ``batched`` is
            not a ``bool``, or ``uncond_kwargs`` is not a string-keyed mapping.
        ValueError: If ``guidance_scale`` is non-finite or
            ``guidance_interval`` does not satisfy
            ``0.0 <= t_min <= t_max <= 1.0``.
    """

    def __init__(
        self,
        model: nn.Module,
        guidance_scale: float = 1.0,
        uncond_kwargs: Optional[Mapping[str, Any]] = None,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        batched: bool = True,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
        super().__init__(model)
        self.guidance_scale: float = _validate_real_float(
            guidance_scale, "guidance_scale"
        )
        self._uncond_buffer_map: Dict[str, str] = {}
        self._uncond_non_tensor_kwargs: Dict[str, Any] = {}
        if uncond_kwargs is not None:
            if not isinstance(uncond_kwargs, Mapping) or not all(
                isinstance(k, str) for k in uncond_kwargs
            ):
                raise TypeError(
                    "uncond_kwargs must be a Mapping with str keys or None."
                )
            for key in sorted(uncond_kwargs):
                val = uncond_kwargs[key]
                if isinstance(val, Tensor):
                    buf_name = f"_cfg_uncond_buf_{key.encode('utf-8').hex()}"
                    self.register_buffer(buf_name, val.detach().clone())
                    self._uncond_buffer_map[key] = buf_name
                else:
                    self._uncond_non_tensor_kwargs[key] = val

        if (
            isinstance(guidance_interval, (str, bytes))
            or not isinstance(guidance_interval, (tuple, list))
            or len(guidance_interval) != 2
        ):
            raise TypeError(
                "guidance_interval must be a 2-tuple of real numbers (t_min, t_max)."
            )
        t_min = _validate_real_float(guidance_interval[0], "guidance_interval[0]")
        t_max = _validate_real_float(guidance_interval[1], "guidance_interval[1]")
        if not (0.0 <= t_min <= t_max <= 1.0):
            raise ValueError(
                f"guidance_interval must satisfy 0.0 <= t_min <= t_max <= 1.0, got {(t_min, t_max)}."
            )
        self.guidance_interval: Tuple[float, float] = (t_min, t_max)

        if type(batched) is not bool:
            raise TypeError(f"batched must be a bool, got {type(batched).__name__}.")
        self.batched: bool = batched

    @property
    def uncond_kwargs(self) -> Dict[str, Any]:
        """Return a snapshot mapping of unconditional replacement keyword arguments."""
        out: Dict[str, Any] = dict(self._uncond_non_tensor_kwargs)
        for key, buf_name in self._uncond_buffer_map.items():
            out[key] = getattr(self, buf_name)
        return out

    def _try_batched_forward(
        self,
        x: Tensor,
        t: Tensor,
        extras: Dict[str, Any],
        uncond_extras: Dict[str, Any],
    ) -> Optional[Tuple[Tensor, Tensor]]:
        if x.ndim < 1 or extras.keys() != uncond_extras.keys():
            return None

        batch_size = x.shape[0]
        if t.ndim == 0:
            t_cat = t
        elif t.ndim >= 1 and t.shape[0] == batch_size:
            t_cat = torch.cat((t, t), dim=0)
        elif t.ndim == 1 and t.shape[0] == 1:
            t_cat = t
        else:
            return None

        cat_extras: Dict[str, Any] = {}
        for key, cond_val in extras.items():
            uncond_val = uncond_extras[key]
            is_replaced = (
                key in self._uncond_buffer_map or key in self._uncond_non_tensor_kwargs
            )
            if not is_replaced:
                if isinstance(cond_val, Tensor):
                    if cond_val.ndim >= 1 and cond_val.shape[0] == batch_size:
                        cat_extras[key] = torch.cat((cond_val, cond_val), dim=0)
                    elif cond_val.ndim == 0:
                        cat_extras[key] = cond_val
                    else:
                        return None
                else:
                    cat_extras[key] = cond_val
            elif (
                isinstance(cond_val, Tensor)
                and isinstance(uncond_val, Tensor)
                and cond_val.ndim >= 1
                and cond_val.shape[0] == batch_size
                and cond_val.shape == uncond_val.shape
                and cond_val.dtype == uncond_val.dtype
                and cond_val.device == uncond_val.device
            ):
                cat_extras[key] = torch.cat((cond_val, uncond_val), dim=0)
            elif (
                not isinstance(cond_val, Tensor)
                and not isinstance(uncond_val, Tensor)
                and cond_val == uncond_val
            ):
                cat_extras[key] = cond_val
            else:
                return None

        x_cat = torch.cat((x, x), dim=0)
        out_cat: Tensor = self.model(x=x_cat, t=t_cat, **cat_extras)
        return out_cat[:batch_size], out_cat[batch_size:]

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        guidance_scale: Optional[float] = None,
        **extras: Any,
    ) -> Tensor:
        r"""Evaluate the classifier-free guided model output.

        Args:
            x (Tensor): State tensor, shape ``(batch_size, ...)``.
            t (Tensor): Time tensor (scalar or shape ``(batch_size, ...)``).
            guidance_scale (Optional[float]): Optional per-call override for
                ``self.guidance_scale``. Defaults to ``None``.
            **extras (Any): Conditional keyword arguments forwarded to the
                wrapped model.

        Raises:
            ValueError: If ``guidance_interval`` is active and ``t`` cannot
                broadcast to the model output shape without expanding it.

        Returns:
            Tensor: Classifier-free guided output with the same shape as the
            wrapped model output.
        """
        scale = (
            self.guidance_scale
            if guidance_scale is None
            else _validate_real_float(guidance_scale, "guidance_scale")
        )
        full_interval = self.guidance_interval == (0.0, 1.0)

        if scale == 1.0:
            out_cond: Tensor = self.model(x=x, t=t, **extras)
            return out_cond

        uncond_extras = {**extras, **self.uncond_kwargs}
        if scale == 0.0 and full_interval:
            out_uncond: Tensor = self.model(x=x, t=t, **uncond_extras)
            return out_uncond

        batched_pair: Optional[Tuple[Tensor, Tensor]] = None
        if self.batched:
            batched_pair = self._try_batched_forward(x, t, extras, uncond_extras)

        if batched_pair is not None:
            u_cond, u_uncond = batched_pair
        else:
            u_cond = self.model(x=x, t=t, **extras)
            u_uncond = self.model(x=x, t=t, **uncond_extras)

        if scale == 0.0:
            guided = u_uncond
        elif u_cond.dtype in (torch.float16, torch.bfloat16) or u_uncond.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            out_dtype = _promote_cfg_dtype(u_cond.dtype, u_uncond.dtype)
            u_c_f32 = u_cond.to(dtype=torch.float32)
            u_u_f32 = u_uncond.to(dtype=torch.float32)
            guided = (u_u_f32 + scale * (u_c_f32 - u_u_f32)).to(dtype=out_dtype)
        else:
            guided = u_uncond + scale * (u_cond - u_uncond)
        if full_interval:
            return guided

        t_min, t_max = self.guidance_interval
        t_cmp = t.to(device=u_cond.device) if t.device != u_cond.device else t
        in_interval = (t_cmp >= t_min) & (t_cmp <= t_max)
        while in_interval.ndim > u_cond.ndim and in_interval.shape[-1] == 1:
            in_interval = in_interval.squeeze(-1)
        if in_interval.ndim > u_cond.ndim:
            raise ValueError(
                f"Time tensor shape {tuple(t.shape)} cannot broadcast to model output shape {tuple(u_cond.shape)}."
            )
        if 0 < in_interval.ndim < u_cond.ndim:
            in_interval = unsqueeze_to_match(in_interval, u_cond)
        if in_interval.ndim == u_cond.ndim and any(
            m != 1 and m != o for m, o in zip(in_interval.shape, u_cond.shape)
        ):
            raise ValueError(
                f"Time tensor shape {tuple(t.shape)} cannot broadcast to model output shape {tuple(u_cond.shape)}."
            )
        return torch.where(in_interval, guided, u_cond)
