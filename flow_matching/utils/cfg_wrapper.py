# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn, Tensor
from torch.fx.experimental import proxy_tensor as _proxy_tensor

from flow_matching.utils.manifolds.manifold import _is_compiling
from flow_matching.utils.manifolds.so3 import _TORCH_MAJOR_MINOR
from flow_matching.utils.model_wrapper import ModelWrapper

_VALID_CFG_MODES = ("linear", "log_prob")
_RESERVED_CFG_KEYS = frozenset(("x", "t", "guidance_scale"))
_IS_BATCHED_TENSOR = getattr(
    getattr(torch._C, "_functorch", None), "is_batchedtensor", None
)
_JIT_IS_TRACING: Optional[Callable[[], bool]] = getattr(torch.jit, "is_tracing", None)
_GET_PROXY_MODE: Optional[Callable[[], Any]] = getattr(
    _proxy_tensor, "get_proxy_mode", None
) or getattr(_proxy_tensor, "get_innermost_proxy_mode", None)


def _is_finite_real(val: float) -> bool:
    """IEEE finiteness check that traces cleanly under torch.compile(..., dynamic=True)."""
    return val == val and abs(val) < float("inf")


def _validate_real_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value}.") from exc
    if not _is_finite_real(out):
        raise ValueError(f"{name} must be finite, got {value}.")
    return out


def _promote_cfg_dtype(d1: torch.dtype, d2: torch.dtype) -> torch.dtype:
    """Pure-Python dtype promotion (avoids TorchDynamo graph breaks on PyTorch 2.1+)."""
    if d1 == d2:
        return d1
    if d1.is_complex or d2.is_complex:
        return (
            torch.complex128
            if (
                d1 in (torch.complex128, torch.float64)
                or d2 in (torch.complex128, torch.float64)
            )
            else torch.complex64
        )
    if d1 == torch.float64 or d2 == torch.float64:
        return torch.float64
    return torch.float32


def _cpu_flushes_denormals() -> bool:
    """Return True if the host CPU thread currently flushes subnormals to zero."""
    return (2.0**-1022) * 0.5 == 0.0


def _log_prob_floor(
    in_dtype: torch.dtype, acc_dtype: torch.dtype
) -> Tuple[float, float]:
    """Return the smallest positive value of ``in_dtype`` and its natural log.

    Non-floating ``in_dtype`` uses ``acc_dtype``. The log is computed in Python, so
    it stays finite when CPU flush-to-zero would turn the subnormal value into 0.
    """
    finfo = torch.finfo(in_dtype if in_dtype.is_floating_point else acc_dtype)
    floor = float(finfo.tiny) * float(finfo.eps)
    return floor, math.log(float(finfo.tiny)) + math.log(float(finfo.eps))


def _is_traced_for_replay() -> bool:
    """Return True when this call is recorded into a graph that is replayed later.

    ``torch.compile``, ``torch.jit.trace`` and ``make_fx`` (real, fake or symbolic,
    with or without ``pre_dispatch``) record the branch taken here, so the recorded
    graph must not depend on eager-only state: autograd flags, forward-AD tangents
    or the CPU flush-to-zero mode.
    """
    if _is_compiling() or (_JIT_IS_TRACING is not None and _JIT_IS_TRACING()):
        return True
    if _GET_PROXY_MODE is not None and _GET_PROXY_MODE() is not None:
        return True
    # Pre-dispatch make_fx tracing on PyTorch 2.1-2.4 keeps its proxy mode off the
    # regular mode stack; its dispatch key is in the thread-local include set.
    # The PyTorch 2.1 type stubs do not declare DispatchKey.PreDispatch.
    pre_dispatch_key = getattr(torch._C.DispatchKey, "PreDispatch", None)
    return pre_dispatch_key is not None and bool(
        torch._C._dispatch_tls_is_dispatch_key_included(pre_dispatch_key)
    )


def _needs_log_prob_subnormal_detach(uc: Tensor, uu: Tensor) -> bool:
    """Return True when reverse- or forward-mode AD may differentiate through ``log``."""
    if uc.requires_grad or uu.requires_grad:
        return True
    if _is_traced_for_replay():
        # Recorded graphs are replayed later, possibly under autograd or forward AD
        # (also inside torch.no_grad()): keep the detach (Inductor fuses it).
        return True
    # Check functorch wrappers BEFORE unpack_dual: jvp(vmap(...)) passes a
    # BatchedTensor for which aten::_unpack_dual has no batching rule.
    if torch._C._functorch.is_functorch_wrapped_tensor(
        uc
    ) or torch._C._functorch.is_functorch_wrapped_tensor(uu):
        return True
    return (
        torch.autograd.forward_ad.unpack_dual(uc).tangent  # type: ignore[no-untyped-call]
        is not None
        or torch.autograd.forward_ad.unpack_dual(uu).tangent  # type: ignore[no-untyped-call]
        is not None
    )


def _blend_cfg(
    u_cond: Tensor,
    u_uncond: Tensor,
    scale: float,
    mode: str,
) -> Tensor:
    """Blend conditional and unconditional outputs under ``linear`` or ``log_prob`` mode."""
    out_dtype = _promote_cfg_dtype(u_cond.dtype, u_uncond.dtype)
    # Accumulate low-precision fp16/bf16 blends in float32 to prevent subtraction overflow.
    acc_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )
    uc = u_cond.to(dtype=acc_dtype)
    uu = u_uncond.to(dtype=acc_dtype)
    if mode == "log_prob":
        if uc.dtype.is_complex:
            raise TypeError(
                f"mode='log_prob' requires real-valued probability tensors, got {out_dtype}."
            )
        # Exact power-product semantics p_guided(i) \propto p_u(i)^(1-w) * p_c(i)^w:
        # - For 0 < w < 1, any token with p_c == 0 OR p_u == 0 has exact 0 mass whenever
        #   the support intersection is non-empty; on disjoint-support rows, fall back to
        #   masking only mutually-zero tokens (keeping all-zero rows uniform).
        # - For w > 1, tokens with p_c == 0 stay exact 0 whenever cond has positive support.
        # - For w < 0, tokens with p_u == 0 stay exact 0 whenever uncond has positive support.
        # Genuine NaNs are never masked so invalid inputs always propagate NaN.
        both_zero = (uc == 0.0) & (uu == 0.0)
        union_has_pos = (~both_zero).any(dim=-1, keepdim=True)
        any_nan = torch.isnan(uc) | torch.isnan(uu)
        if 0.0 < scale < 1.0:
            zero_entry = (uc == 0.0) | (uu == 0.0)
        elif scale > 1.0:
            zero_entry = uc == 0.0
        elif scale < 0.0:
            zero_entry = uu == 0.0
        else:
            zero_entry = both_zero
        pref_zero = zero_entry & (~any_nan)
        pref_has_pos = (~pref_zero).any(dim=-1, keepdim=True)
        mask_zero = torch.where(pref_has_pos, pref_zero, both_zero & union_has_pos)
        tiny = float(torch.finfo(acc_dtype).tiny)
        # Clamp at the smallest positive value of each input dtype: every positive
        # (including subnormal) probability keeps its exact log, NaNs propagate,
        # and an exact zero (an underflowed value, e.g. float16 softmax < 2^-25)
        # never ranks above a positive entry or hijacks guided mass (FTZ-safe).
        # The tensor ops stay in this frame: torch.compile would compile a helper
        # on its own after a forward-AD graph break and reuse it for dual inputs.
        floor_c, log_floor_c = _log_prob_floor(u_cond.dtype, acc_dtype)
        floor_u, log_floor_u = _log_prob_floor(u_uncond.dtype, acc_dtype)
        # CPU flush-to-zero turns a subnormal floor into 0.0; recorded graphs may be
        # replayed in that mode, so they use the log-space placeholder.
        ftz_safe = uc.device.type == "cpu" and (
            _is_traced_for_replay() or _cpu_flushes_denormals()
        )
        if ftz_safe and floor_c < tiny:
            zc = uc <= 0.0
            log_c = torch.where(
                zc,
                uc.new_full((), log_floor_c),
                torch.log(torch.where(zc, uc.new_ones(()), uc)),
            )
        else:
            log_c = torch.log(uc.clamp_min(floor_c))
        if ftz_safe and floor_u < tiny:
            zu = uu <= 0.0
            log_u = torch.where(
                zu,
                uu.new_full((), log_floor_u),
                torch.log(torch.where(zu, uu.new_ones(()), uu)),
            )
        else:
            log_u = torch.log(uu.clamp_min(floor_u))
        if _needs_log_prob_subnormal_detach(uc, uu):
            # 1 / p overflows float32 backward/forward AD below finfo.tiny.
            log_c = torch.where(uc >= tiny, log_c, log_c.detach())
            log_u = torch.where(uu >= tiny, log_u, log_u.detach())
        fmax = float(torch.finfo(acc_dtype).max)
        if abs(scale) > fmax * 1e-4 and (uc.ndim == 0 or uc.shape[-1] > 0):
            # Shift diff by its unmasked row extremum before scaling so
            # scale * (diff - shift) <= 0 never overflows to +inf inside softmax.
            diff = log_c - log_u
            if scale > 0.0:
                shift_in = torch.where(
                    mask_zero, diff.new_full((), float("-inf")), diff
                )
                shift = shift_in.amax(dim=-1, keepdim=True)
            else:
                shift_in = torch.where(mask_zero, diff.new_full((), float("inf")), diff)
                shift = shift_in.amin(dim=-1, keepdim=True)
            shift = torch.where(
                torch.isfinite(shift), shift, shift.new_zeros(())
            ).detach()
            centered = diff - shift
            # A scale above finfo(acc_dtype).max (e.g. w = 1e40 in float32) would
            # round to inf (inf * 0 = NaN on tied entries): apply it as a product of
            # finite factors so the values keep the full scale (eight factors of
            # float32 max cover every finite Python float). Derivatives use the same
            # factors, but their intermediates can still overflow to inf or NaN.
            eff_scale = scale
            for _ in range(8):
                if abs(eff_scale) <= fmax:
                    break
                centered = centered * fmax
                eff_scale = eff_scale / fmax
            guided_logits = log_u + eff_scale * centered
        elif abs(scale - 1.0) < 0.0625:
            # Anchor at log_c near w = 1 so float32 preserves tiny (1 - w)
            # terms (e.g. w = 1 +- 2^-27) in both forward and backward/JVP;
            # scales further from 1 keep the original evaluation order.
            guided_logits = log_c + (1.0 - scale) * (log_u - log_c)
        else:
            guided_logits = log_u + scale * (log_c - log_u)
        guided_logits = torch.where(
            mask_zero, torch.full_like(guided_logits, float("-inf")), guided_logits
        )
        return torch.softmax(guided_logits, dim=-1).to(dtype=out_dtype)
    if uc.dtype.is_complex:
        # Scale is real: blend real and imaginary components with the real path
        # so complex inputs inherit exact +/-inf handling and equal-endpoint parity.
        return torch.complex(
            _blend_cfg(uc.real, uu.real, scale, mode),
            _blend_cfg(uc.imag, uu.imag, scale, mode),
        ).to(dtype=out_dtype)
    # Preserve shared (-inf, -inf) / (+inf, +inf) masks AND unilateral masked infs
    # using exact coefficient signs (avoiding both (-inf)+(+inf)=NaN and tiny-w
    # fp32 underflow 0.0 * inf = NaN, e.g. w=1e-50), while letting opposite-sign
    # infs and genuine NaNs propagate unchanged.
    both_neginf = torch.isneginf(uc) & torch.isneginf(uu)
    both_posinf = torch.isposinf(uc) & torch.isposinf(uu)
    uncond_only_inf = torch.isinf(uu) & torch.isfinite(uc)
    cond_only_inf = torch.isinf(uc) & torch.isfinite(uu)
    special_inf = both_neginf | both_posinf | uncond_only_inf | cond_only_inf
    safe_uc = torch.where(special_inf, torch.zeros_like(uc), uc)
    safe_uu = torch.where(special_inf, torch.zeros_like(uu), uu)
    # For convex weights 0 <= w <= 1, use (1 - w)*uu + w*uc on distinct endpoints
    # (preserving exact convex-hull bounds near w = 1, e.g. uu = 1e8, uc = 1,
    # w = 1 - 1e-8 -> 2.0, and preventing +/-3e38 subtraction overflow), while
    # anchoring equal endpoints at the nearer side (uu + w*(uc - uu) for w <= 0.5,
    # uc + (1 - w)*(uu - uc) for w > 0.5) so equal endpoints stay bitwise exact
    # AND preserve exact independent gradients (1 - w, w) even near w = 1.
    if 0.0 <= scale <= 1.0:
        eq = safe_uu == safe_uc
        if scale <= 0.5:
            eq_diff = torch.where(eq, safe_uc - safe_uu, torch.zeros_like(safe_uu))
            eq_val = safe_uu + scale * eq_diff
        else:
            eq_diff = torch.where(eq, safe_uu - safe_uc, torch.zeros_like(safe_uc))
            eq_val = safe_uc + (1.0 - scale) * eq_diff
        blended = torch.where(
            eq,
            eq_val,
            (1.0 - scale) * safe_uu + scale * safe_uc,
        )
    else:
        blended = safe_uu + scale * (safe_uc - safe_uu)
    uncond_inf_val = uc if scale == 1.0 else (uu if scale < 1.0 else -uu)
    cond_inf_val = uu if scale == 0.0 else (uc if scale > 0.0 else -uc)
    blended = torch.where(uncond_only_inf, uncond_inf_val, blended)
    blended = torch.where(cond_only_inf, cond_inf_val, blended)
    blended = torch.where(both_neginf, torch.full_like(blended, float("-inf")), blended)
    blended = torch.where(both_posinf, torch.full_like(blended, float("inf")), blended)
    return blended.to(dtype=out_dtype)


class _BufferRef:
    """Placeholder pointing to a registered nested tensor buffer name."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


def _contains_tensor(obj: Any) -> bool:
    if isinstance(obj, Tensor):
        return True
    if isinstance(obj, dict):
        return any(_contains_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_tensor(v) for v in obj)
    return False


def _contains_grad_tensor(obj: Any) -> bool:
    if isinstance(obj, Tensor):
        return obj.requires_grad
    if isinstance(obj, dict):
        return any(_contains_grad_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_grad_tensor(v) for v in obj)
    return False


def _materialize_nested(obj: Any, buffers: Mapping[str, Optional[Tensor]]) -> Any:
    if isinstance(obj, _BufferRef):
        return buffers[obj.name]
    if isinstance(obj, dict):
        return {k: _materialize_nested(v, buffers) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_materialize_nested(v, buffers) for v in obj]
    if isinstance(obj, tuple):
        items = [_materialize_nested(v, buffers) for v in obj]
        if hasattr(obj, "_fields"):
            return type(obj)(*items)
        return tuple(items)
    return obj


class CFGModelWrapper(ModelWrapper):
    r"""Classifier-Free Guidance (CFG) wrapper for conditional flow models.

    For ``mode="linear"`` (default, for unconstrained continuous velocities or
    unnormalized logits), combines conditional and unconditional predictions as:

    .. math::

        u_t^{\text{cfg}}(x \mid y)
        = u_t(x \mid \varnothing) + w \bigl(u_t(x \mid y) - u_t(x \mid \varnothing)\bigr),

    where :math:`w` is ``guidance_scale`` (:math:`w = 1` recovers the pure
    conditional model, :math:`w = 0` recovers the pure unconditional model, and
    :math:`w > 1` amplifies conditioning).

    For ``mode="log_prob"`` (for discrete probability-simplex posteriors
    :math:`p_{1|t}(x_1 \mid x_t)` such as models passed to
    :class:`~flow_matching.solver.MixtureDiscreteEulerSolver`), combines
    predictions in log-probability space so guided outputs remain valid
    non-negative probability distributions summing to 1 along the last axis:

    .. math::

        p_{1|t}^{\text{cfg}}(x_1 \mid x_t, y)
        = \operatorname{softmax}\!\Bigl(
            (1 - w) \log p_{1|t}(x_1 \mid x_t, \varnothing)
            + w \log p_{1|t}(x_1 \mid x_t, y)
          \Bigr).

    Args:
        model (nn.Module): Underlying conditional model accepting
            ``(x=..., t=..., **extras)``.
        uncond_kwargs (Mapping[str, Any]): Required non-empty mapping of
            keyword arguments that replace conditional entries in ``**extras``
            when evaluating the unconditional branch (for example
            ``{"y": null_labels}`` or ``{"y": None}``). Top-level tensor values
            are registered as persistent buffers so ``.to(device)`` and
            ``state_dict()`` transfer them cleanly; tensor leaves nested inside
            ``dict``/``list``/``tuple`` values are registered as non-persistent
            buffers so ``.to(device)`` moves them without altering checkpoint
            ``state_dict()`` keys.
        guidance_scale (float): Default CFG scale :math:`w`. Can be overridden
            per call via ``guidance_scale=...`` in ``forward``. Defaults to
            ``1.0``.
        guidance_interval (Tuple[float, float]): Closed time interval
            ``(t_min, t_max)`` with ``0.0 <= t_min <= t_max <= 1.0`` over which
            CFG is active (inclusive of both endpoints ``t_min`` and ``t_max``).
            Outside this interval, the conditional prediction is returned
            verbatim for ``batched=False`` (or up to floating-point GEMM
            reduction order for batch-independent models with ``batched=True``),
            and its derivatives flow only through the conditional branch; the
            unconditional input graph is kept intact for models that couple
            samples or features, so a non-finite unconditional Jacobian at
            inactive entries still reaches reverse-mode gradients (``0 * nan``).
            For ``mode="log_prob"``, a time that varies along the last (class)
            axis mixes guided and conditional entries within one distribution,
            so the output need not sum to 1; use one time per distribution
            (for example of shape ``(B,)``, ``(B, 1)`` or ``(B, L, 1)``).
            Defaults to ``(0.0, 1.0)``.
        batched (bool): If ``True``, concatenate conditional and unconditional
            inputs along batch dimension ``0`` into a single model forward pass
            of size ``2 * B`` whenever all differing keyword values are
            batch-aligned tensors of matching shape, dtype, and device. Assumes
            the wrapped ``model`` evaluates batch elements independently along
            dimension ``0``; pass ``batched=False`` for models with cross-sample
            batch coupling (such as eval-mode ``BatchNorm`` with
            ``track_running_stats=False``) or when strict bitwise equality with
            standalone conditional inference outside ``guidance_interval`` is
            required. Falls back to two sequential forward passes when
            replacement values are not batch-concatenable (for example ``None``).
            Defaults to ``True``.
        mode (str): Guidance combination mode: ``"linear"`` (for continuous
            velocities or logits) or ``"log_prob"`` (for discrete probability
            posteriors on the simplex). For ``"log_prob"``, pass probabilities
            in the dtype they were computed in so exact zeros clamp at that
            dtype's underflow floor; probabilities below
            ``torch.finfo(torch.float32).tiny`` (for example ``softmax(-100)``)
            contribute no gradient because ``1 / p`` overflows ``float32``—
            return ``float64`` probabilities from the model or apply
            ``"linear"`` guidance to logits when those gradients matter.
            Defaults to ``"linear"``.
        batched_extras (Optional[Sequence[str]]): Optional names of unreplaced
            non-scalar tensor extras whose leading dimension ``0`` is batch-aligned
            and safe to concatenate along dimension ``0`` when ``batched=True``.
            Unreplaced non-scalar tensors not listed here fall back conservatively
            to two sequential forward passes so batch-independent shared tensors
            whose length happens to equal ``B`` are never duplicated. Defaults to
            ``None``.

    Raises:
        TypeError: If ``model`` is not an ``nn.Module``, ``guidance_scale`` or
            ``guidance_interval`` entries are not real numbers, ``batched`` is
            not a ``bool``, ``mode`` is not a ``str``, ``uncond_kwargs`` is not
            a string-keyed mapping, or ``batched_extras`` is not a sequence of
            strings.
        ValueError: If ``uncond_kwargs`` is empty or contains reserved keys
            (``"x"``, ``"t"``, ``"guidance_scale"``), ``guidance_scale`` is
            non-finite, ``guidance_interval`` does not satisfy
            ``0.0 <= t_min <= t_max <= 1.0``, or ``mode`` is not ``"linear"``
            or ``"log_prob"``.
    """

    def __init__(
        self,
        model: nn.Module,
        uncond_kwargs: Mapping[str, Any],
        guidance_scale: float = 1.0,
        guidance_interval: Tuple[float, float] = (0.0, 1.0),
        batched: bool = True,
        mode: str = "linear",
        batched_extras: Optional[Sequence[str]] = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
        if not isinstance(uncond_kwargs, Mapping) or not all(
            isinstance(k, str) for k in uncond_kwargs
        ):
            raise TypeError("uncond_kwargs must be a non-empty Mapping with str keys.")
        if len(uncond_kwargs) == 0:
            raise ValueError(
                "uncond_kwargs must be non-empty so the unconditional branch differs "
                "from the conditional branch (for example {'y': None} or {'y': null_labels})."
            )
        reserved = sorted(_RESERVED_CFG_KEYS.intersection(uncond_kwargs.keys()))
        if reserved:
            raise ValueError(
                f"uncond_kwargs cannot contain reserved key(s) {reserved}."
            )
        if not isinstance(mode, str):
            raise TypeError(f"mode must be a str, got {type(mode).__name__}.")
        if mode not in _VALID_CFG_MODES:
            raise ValueError(f"mode must be one of {_VALID_CFG_MODES}, got {mode!r}.")
        if batched_extras is None:
            batched_extra_set: FrozenSet[str] = frozenset()
        elif (
            isinstance(batched_extras, (str, bytes))
            or not isinstance(batched_extras, Sequence)
            or not all(isinstance(k, str) for k in batched_extras)
        ):
            raise TypeError("batched_extras must be None or a sequence of str keys.")
        else:
            batched_extra_set = frozenset(batched_extras)
        super().__init__(model)
        self.guidance_scale: float = _validate_real_float(
            guidance_scale, "guidance_scale"
        )
        self.mode: str = mode
        self._batched_extras: FrozenSet[str] = batched_extra_set

        self._uncond_buffer_map: Dict[str, str] = {}
        self._uncond_nested_templates: Dict[str, Any] = {}
        self._uncond_non_tensor_kwargs: Dict[str, Any] = {}
        for key in sorted(uncond_kwargs):
            val = uncond_kwargs[key]
            key_hex = key.encode("utf-8").hex()
            if isinstance(val, Tensor):
                buf_name = f"_cfg_uncond_buf_{key_hex}"
                self.register_buffer(buf_name, val.detach().clone())
                self._uncond_buffer_map[key] = buf_name
            elif _contains_tensor(val):
                self._uncond_nested_templates[key] = self._register_nested_uncond(
                    key, val
                )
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

    def _register_nested_uncond(self, key: str, val: Any) -> Any:
        """Register nested tensor leaves as non-persistent buffers and return a template."""
        key_hex = key.encode("utf-8").hex()
        leaf_idx = [0]

        def _reg_leaf(node: Any) -> Any:
            if isinstance(node, Tensor):
                bname = f"_cfg_uncond_buf_{key_hex}_leaf_{leaf_idx[0]}"
                leaf_idx[0] += 1
                self.register_buffer(bname, node.detach().clone(), persistent=False)
                return _BufferRef(bname)
            if isinstance(node, dict):
                # Register leaf buffers in canonical sorted-key order so DDP
                # non-persistent buffer broadcast slots stay identical across
                # ranks regardless of dict insertion order, then rebuild the
                # template in caller order.
                refs: Dict[Any, Any] = {}
                for dk in sorted(node.keys(), key=lambda x: (type(x).__name__, str(x))):
                    refs[dk] = _reg_leaf(node[dk])
                return {dk: refs[dk] for dk in node}
            if isinstance(node, list):
                return [_reg_leaf(v) for v in node]
            if isinstance(node, tuple):
                items = [_reg_leaf(v) for v in node]
                if hasattr(node, "_fields"):
                    return type(node)(*items)
                return tuple(items)
            return node

        return _reg_leaf(val)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Objects pickled before nested ``uncond_kwargs`` templates existed (#261)
        # have no template table; migrate legacy nested tensors into non-persistent
        # buffers so subsequent ``.to()``/``.double()`` moves them. Values holding
        # tensors that require grad (e.g. a model's learned null embedding) stay
        # plain kwargs: they were stored by reference and must keep tracking it.
        had_templates = "_uncond_nested_templates" in state
        state.setdefault("_uncond_nested_templates", {})
        super().__setstate__(state)  # type: ignore[no-untyped-call]
        if not had_templates:
            for key, val in list(self._uncond_non_tensor_kwargs.items()):
                if _contains_tensor(val) and not _contains_grad_tensor(val):
                    del self._uncond_non_tensor_kwargs[key]
                    self._uncond_nested_templates[key] = self._register_nested_uncond(
                        key, val
                    )

    def extra_repr(self) -> str:
        """Return a concise summary of the CFG wrapper configuration."""
        parts = [
            f"guidance_scale={self.guidance_scale}",
            f"mode={self.mode!r}",
        ]
        if self.guidance_interval != (0.0, 1.0):
            parts.append(f"guidance_interval={self.guidance_interval}")
        if not self.batched:
            parts.append("batched=False")
        parts.append(f"uncond_keys={tuple(self.uncond_kwargs.keys())}")
        if self._batched_extras:
            parts.append(f"batched_extras={tuple(sorted(self._batched_extras))}")
        return ", ".join(parts)

    @property
    def uncond_kwargs(self) -> Dict[str, Any]:
        """Return a fresh shallow mapping of unconditional keyword replacements."""
        out: Dict[str, Any] = dict(self._uncond_non_tensor_kwargs)
        for key, buf_name in self._uncond_buffer_map.items():
            out[key] = self._buffers[buf_name]
        for key, tmpl in self._uncond_nested_templates.items():
            out[key] = _materialize_nested(tmpl, self._buffers)
        return out

    def _build_uncond_extras(self, extras: Dict[str, Any]) -> Dict[str, Any]:
        uncond_extras = dict(extras)
        for key, val in self._uncond_non_tensor_kwargs.items():
            uncond_extras[key] = val
        for key, buf_name in self._uncond_buffer_map.items():
            uncond_extras[key] = self._buffers[buf_name]
        for key, tmpl in self._uncond_nested_templates.items():
            uncond_extras[key] = _materialize_nested(tmpl, self._buffers)
        return uncond_extras

    def _try_batched_forward(
        self,
        x: Tensor,
        t: Tensor,
        extras: Dict[str, Any],
        uncond_extras: Dict[str, Any],
    ) -> Optional[Tuple[Tensor, Tensor]]:
        if x.ndim == 0:
            return None
        if _is_compiling() and _TORCH_MAJOR_MINOR < (2, 8):
            # PyTorch 2.1-2.7 cannot trace is_batchedtensor(x) under TorchDynamo,
            # which would silently concatenate along feature dim 0 under
            # torch.compile(vmap(cfg)); fall back to sequential forward instead.
            return None
        if _IS_BATCHED_TENSOR is not None and _IS_BATCHED_TENSOR(x):
            return None
        if set(extras.keys()) != set(uncond_extras.keys()):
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
                key in self._uncond_buffer_map
                or key in self._uncond_nested_templates
                or key in self._uncond_non_tensor_kwargs
            )
            if not is_replaced:
                if isinstance(cond_val, Tensor):
                    if cond_val.ndim == 0:
                        cat_extras[key] = cond_val
                    elif (
                        key in self._batched_extras
                        and cond_val.ndim >= 1
                        and cond_val.shape[0] == batch_size
                    ):
                        cat_extras[key] = torch.cat((cond_val, cond_val), dim=0)
                    else:
                        return None
                elif _contains_tensor(cond_val):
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
            else:
                return None

        x_cat = torch.cat((x, x), dim=0)
        out_cat: Tensor = self.model(x=x_cat, t=t_cat, **cat_extras)
        return out_cat[:batch_size], out_cat[batch_size:]

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        **extras: Any,
    ) -> Tensor:
        """Evaluate the CFG-guided prediction at ``(x, t)``.

        Args:
            x (Tensor): Current state tensor of shape ``(B, ...)``.
            t (Tensor): Time tensor (scalar or broadcastable to ``x``).
            **extras (Any): Conditional keyword arguments forwarded to the
                wrapped model. May include an optional ``guidance_scale``
                override for this call (consumed by ``CFGModelWrapper`` and not
                forwarded to ``self.model``).

        Raises:
            ValueError: If any conditional keyword argument corresponding to
                ``uncond_kwargs`` is missing from ``extras``, or if ``t`` has a
                shape that cannot broadcast cleanly to the model output without
                expanding output dimensions.

        Returns:
            Tensor: Guided output tensor with the same shape as ``self.model``'s
            output.
        """
        if "guidance_scale" in extras:
            call_extras = dict(extras)
            scale = _validate_real_float(
                call_extras.pop("guidance_scale"), "guidance_scale"
            )
        else:
            call_extras = extras
            scale = self.guidance_scale

        missing_keys = [
            k
            for k in (
                *self._uncond_buffer_map.keys(),
                *self._uncond_nested_templates.keys(),
                *self._uncond_non_tensor_kwargs.keys(),
            )
            if k not in call_extras
        ]
        if missing_keys:
            raise ValueError(
                f"Missing required conditional keyword argument(s) {missing_keys} "
                "corresponding to uncond_kwargs; pass them explicitly to forward()."
            )

        t_min, t_max = self.guidance_interval
        full_interval = t_min == 0.0 and t_max == 1.0

        # Exact single-pass fast paths when guidance collapses to one branch.
        if scale == 1.0:
            out_cond: Tensor = self.model(x=x, t=t, **call_extras)
            return out_cond
        if scale == 0.0 and full_interval:
            uncond_extras = self._build_uncond_extras(call_extras)
            out_uncond: Tensor = self.model(x=x, t=t, **uncond_extras)
            return out_uncond

        uncond_extras = self._build_uncond_extras(call_extras)
        batched_pair = (
            self._try_batched_forward(x, t, call_extras, uncond_extras)
            if self.batched
            else None
        )
        if batched_pair is not None:
            u_cond, u_uncond = batched_pair
        else:
            u_cond = self.model(x=x, t=t, **call_extras)
            u_uncond = self.model(x=x, t=t, **uncond_extras)

        if full_interval:
            if scale == 0.0:
                return u_uncond.to(
                    dtype=_promote_cfg_dtype(u_cond.dtype, u_uncond.dtype)
                )
            return _blend_cfg(u_cond, u_uncond, scale, self.mode)

        out_dtype = _promote_cfg_dtype(u_cond.dtype, u_uncond.dtype)
        t_dev = t.to(device=u_cond.device) if t.device != u_cond.device else t
        mask = (t_dev >= t_min) & (t_dev <= t_max)
        while mask.ndim > u_cond.ndim and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if mask.ndim > u_cond.ndim:
            raise ValueError(
                f"Time tensor shape {tuple(t.shape)} cannot broadcast to output shape {tuple(u_cond.shape)}."
            )
        while mask.ndim < u_cond.ndim:
            mask = mask.unsqueeze(-1)
        if any(
            m != 1 and m != g for m, g in zip(mask.shape, u_cond.shape, strict=True)
        ):
            raise ValueError(
                f"Time tensor shape {tuple(t.shape)} cannot broadcast to output shape {tuple(u_cond.shape)}."
            )
        # Mask inactive entries before blending so singular predictions outside
        # guidance_interval cannot leak NaN gradients through the blend.
        if self.mode == "log_prob":
            # log_prob blends whole distributions, so activity is decided per row of
            # the last axis: a row without active classes blends matched ones (log 0
            # on both sides, also across dtypes); a row with an active class keeps
            # the per-class rule (inactive unconditional entries are zeroed). Times
            # that vary along the class axis need not give a normalized output.
            row_active = mask.any(dim=-1, keepdim=True)
            safe_cond = torch.where(row_active, u_cond, u_cond.new_ones(()))
            safe_uncond = torch.where(
                mask, u_uncond, (~row_active).to(dtype=u_uncond.dtype)
            )
        else:
            safe_cond = torch.where(mask, u_cond, torch.zeros_like(u_cond))
            safe_uncond = torch.where(mask, u_uncond, torch.zeros_like(u_uncond))
        if scale == 0.0:
            guided = safe_uncond.to(dtype=out_dtype)
        else:
            guided = _blend_cfg(safe_cond, safe_uncond, scale, self.mode)
        return torch.where(mask, guided, u_cond.to(dtype=out_dtype))
