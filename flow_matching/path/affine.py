# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.


import math
from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from flow_matching.path.path import (
    _align_sample_axes,
    _guard_or_false,
    _is_compiling,
    _SCHEDULER_REPR_FIELDS,
    _static_attr,
    _static_repr,
    _static_type_name,
    ProbPath,
)
from flow_matching.path.path_sample import PathSample
from flow_matching.path.scheduler.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)

from flow_matching.utils import expand_tensor_like


def _torch_major_minor() -> tuple[int, int]:
    parts = torch.__version__.split("+", 1)[0].split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return (0, 0)


_CAN_QUERY_COMPILED_FUNCTORCH = _torch_major_minor() >= (2, 5)
# TorchDynamo compares tensor identity (``a is b``) from PyTorch 2.2 on.
_CAN_COMPARE_COMPILED_IDENTITY = _torch_major_minor() >= (2, 2)


def _builtin_kind(scheduler: Scheduler) -> str:
    """Return a string tag if ``scheduler`` uses an unmodified built-in ``__call__``."""
    sched_type = scheduler.__class__
    if sched_type is CondOTScheduler:
        return "condot"
    if sched_type is PolynomialConvexScheduler:
        return "poly"
    if sched_type is LinearVPScheduler:
        return "linear_vp"
    if sched_type is VPScheduler:
        return "vp"
    if sched_type is CosineScheduler:
        return "cosine"
    for tag, cls in (
        ("condot", CondOTScheduler),
        ("poly", PolynomialConvexScheduler),
        ("linear_vp", LinearVPScheduler),
        ("vp", VPScheduler),
        ("cosine", CosineScheduler),
    ):
        if isinstance(scheduler, cls) and sched_type.__call__ is cls.__call__:
            return tag
    return ""


def _float_and_work_time(t: Tensor) -> Tuple[Tensor, Tensor]:
    """Promote integer ``t`` to default float dtype and half-precision ``t`` to ``float32``."""
    t_f = (
        t
        if (t.dtype.is_floating_point or t.dtype.is_complex)
        else t.to(dtype=torch.get_default_dtype())
    )
    t_w = (
        t_f.to(dtype=torch.float32)
        if t_f.dtype in (torch.float16, torch.bfloat16)
        else t_f
    )
    return t_f, t_w


def _scalar_time_on_device(t: Tensor, ref: Tensor) -> Tensor:
    """Move a 0-D CPU ``t`` next to a non-CPU ``ref`` (PyTorch's CPU-scalar rule).

    Coefficients derived from ``t`` get explicit rank-alignment axes, which would
    turn a CPU scalar into a non-scalar CPU tensor that cannot mix with CUDA/MPS
    operands. The conversions also apply this to a 0-D CPU ``x_t``. The copy is
    non-blocking, so it adds no host sync (a CPU scalar never needed one).
    """
    if t.ndim == 0 and t.device.type == "cpu" and ref.device.type != "cpu":
        return t.to(device=ref.device, non_blocking=True)
    return t


def _should_narrow_half_output(t: Tensor, *coeffs: Tensor) -> bool:
    """Return True when promoted half ``t`` produced float32 coefficients to narrow back."""
    return t.dtype in (torch.float16, torch.bfloat16) and all(
        c.dtype == torch.float32 for c in coeffs
    )


def _align_conversion_axes(x: Tensor, y: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Align a lower-rank operand to batch axis 0 only when that is the one valid reading."""
    if t.ndim == 0 or x.ndim == y.ndim or x.ndim == 0 or y.ndim == 0:
        return x, y
    wide, narrow = (x, y) if x.ndim > y.ndim else (y, x)
    batched = _guard_or_false(wide.shape[0] == narrow.shape[0]) or (
        _guard_or_false(wide.shape[0] == 1)
        and _guard_or_false(narrow.shape[0] == t.shape[0])
    )
    if not batched or _guard_or_false(narrow.shape[0] == 1):
        # Standard right-aligned broadcasting (both readings agree for a size-1 axis).
        return x, y
    right_aligned = all(
        _guard_or_false(a == b) or _guard_or_false(a == 1) or _guard_or_false(b == 1)
        for a, b in zip(
            wide.shape[wide.ndim - narrow.ndim :], narrow.shape, strict=True
        )
    )
    if right_aligned:
        raise ValueError(
            f"Ambiguous operand shapes {tuple(x.shape)} and {tuple(y.shape)}: the "
            "lower-rank operand can be a batch or a shared tensor. Insert the missing "
            "axes explicitly (v[:, None] for a batch, v[None] for a shared tensor)."
        )
    while narrow.ndim < wide.ndim:
        narrow = narrow.unsqueeze(1)
    return (wide, narrow) if x.ndim > y.ndim else (narrow, wide)


try:
    from torch._subclasses.fake_tensor import FakeTensor as _FAKE_TENSOR_CLS
except ImportError:
    _FAKE_TENSOR_CLS = None  # type: ignore[assignment,misc]

try:
    import torch.fx.experimental.proxy_tensor as _proxy_tensor_mod

    _GET_PROXY_MODE = getattr(_proxy_tensor_mod, "get_proxy_mode", None)
    _PROXY_DISPATCH_MODE_CLS = getattr(
        _proxy_tensor_mod, "ProxyTorchDispatchMode", None
    )
    _PRE_DISPATCH_MODE_CLS = getattr(
        _proxy_tensor_mod, "PreDispatchTorchFunctionMode", None
    )
except ImportError:
    _GET_PROXY_MODE = None
    _PROXY_DISPATCH_MODE_CLS = None
    _PRE_DISPATCH_MODE_CLS = None

# PyTorch 2.3-2.4 keep the pre-dispatch PROXY mode in a separate infra-mode slot,
# which disable_proxy_modes_tracing() clears (get_proxy_mode() reads it on >= 2.5).
_GET_PRE_DISPATCH_MODE = getattr(torch._ops, "_get_dispatch_mode_pre_dispatch", None)
_PROXY_MODE_KEY = getattr(
    getattr(torch._C, "_TorchDispatchModeKey", None), "PROXY", None
)
_LEN_TF_STACK = getattr(torch.overrides, "_len_torch_function_stack", None)
_GET_TF_STACK = getattr(torch.overrides, "_get_current_function_mode_stack", None)
_GET_DM_STACK = getattr(
    getattr(getattr(torch, "utils", None), "_python_dispatch", None),
    "_get_current_dispatch_mode_stack",
    None,
)


def _has_forward_ad_tangent(*tensors: Tensor) -> bool:
    """Return True if any tensor carries a native forward-mode AD dual tangent."""
    for item in tensors:
        if torch.autograd.forward_ad.unpack_dual(item).tangent is not None:
            return True
    return False


def _is_proxy_or_fake(*tensors: Tensor) -> bool:
    """Return True under FakeTensor, meta tensors, or make_fx proxy tracing."""
    for item in tensors:
        if item.is_meta or (
            _FAKE_TENSOR_CLS is not None and isinstance(item, _FAKE_TENSOR_CLS)
        ):
            return True
    if _GET_PROXY_MODE is not None:
        return bool(_GET_PROXY_MODE() is not None)
    if _PROXY_DISPATCH_MODE_CLS is not None and _GET_DM_STACK is not None:
        if any(
            isinstance(m, _PROXY_DISPATCH_MODE_CLS)
            and getattr(m, "enable_tracing", True)
            for m in _GET_DM_STACK()
        ):
            return True
    if _GET_PRE_DISPATCH_MODE is not None and _PROXY_MODE_KEY is not None:
        return _GET_PRE_DISPATCH_MODE(_PROXY_MODE_KEY) is not None
    # PyTorch 2.1-2.2: the pre-dispatch proxy mode is not an infra mode and keeps
    # recording inside disable_proxy_modes_tracing(); detect its function mode.
    if (
        _PRE_DISPATCH_MODE_CLS is not None
        and _LEN_TF_STACK is not None
        and _GET_TF_STACK is not None
        and _LEN_TF_STACK() > 0
        and any(isinstance(m, _PRE_DISPATCH_MODE_CLS) for m in _GET_TF_STACK())
    ):
        return True
    return False


def _pair_shape(x: Tensor, y: Tensor) -> torch.Size:
    return x.shape if x.shape == y.shape else torch.broadcast_shapes(x.shape, y.shape)


def _broadcasts_into(target_shape: torch.Size, *tensors: Tensor) -> bool:
    t_ndim = len(target_shape)
    for item in tensors:
        s = item.shape
        if s == target_shape:
            continue
        if len(s) > t_ndim:
            return False
        offset = t_ndim - len(s)
        for idx, dim_sz in enumerate(s):
            if dim_sz != 1 and dim_sz != target_shape[offset + idx]:
                return False
    return True


def _align_coef_to_rank(source: Tensor, target_shape: torch.Size) -> Tensor:
    """Align schedule coefficient ``source`` to broadcast cleanly against ``target_shape``.

    When ``source.ndim < len(target_shape)``, appends trailing singleton axes so
    batch axis 0 stays aligned. When ``source.ndim > len(target_shape)``:
    - If all trailing axes past ``len(target_shape)`` have size 1 (e.g. column
      time ``(B, 1)`` paired with 1-D states ``(B,)``), squeezes those trailing
      singletons when axis 0 matches ``target_shape[0]`` (or has size 1) so
      ``(B, 1)`` + ``(B,)`` returns ``(B,)`` instead of cross-broadcasting to
      ``(B, B)``, while preserving shared-state broadcasting such as ``t=(3, 1)``
      with ``x=(4,)`` -> ``(3, 4)``.
    - Raises ``ValueError`` if ``source`` has a non-singleton trailing axis
      beyond ``len(target_shape)`` (matching ``MixtureDiscreteProbPath``).
    """
    target_ndim = len(target_shape)
    if target_ndim == 0:
        return source
    dim_diff = target_ndim - source.ndim
    if dim_diff > 0:
        return source.reshape(*source.shape, *([1] * dim_diff))
    if dim_diff == 0:
        return source
    trailing = source.shape[target_ndim:]
    if all(_guard_or_false(s == 1) for s in trailing):
        if target_ndim > 0 and (
            _guard_or_false(source.shape[0] == target_shape[0])
            or _guard_or_false(source.shape[0] == 1)
        ):
            return source.reshape(*source.shape[:target_ndim])
        return source
    raise ValueError(
        f"Time/coefficient shape {tuple(source.shape)} with {source.ndim} dimension(s) "
        f"has non-singleton trailing axes beyond operand rank {target_ndim} "
        f"(shape {tuple(target_shape)})."
    )


def _half_target_dtype(
    t1: Tensor, t2: Tensor, t3: Tensor, t4: Tensor
) -> Optional[torch.dtype]:
    """Return output dtype when computation should run in float32 for half inputs.

    Returns ``torch.float16`` or ``torch.bfloat16`` for uniform half inputs,
    ``torch.float32`` for mixed ``float16`` + ``bfloat16`` inputs (preventing
    intermediate half overflow before promotion), and ``None`` otherwise.
    """
    half_dt: Optional[torch.dtype] = None
    mixed_half = False
    for dt in (t1.dtype, t2.dtype, t3.dtype, t4.dtype):
        if dt == torch.float16 or dt == torch.bfloat16:
            if half_dt is not None and half_dt != dt:
                mixed_half = True
            else:
                half_dt = dt
        elif dt.is_floating_point or dt.is_complex:
            return None
    if mixed_half:
        return torch.float32
    return half_dt


def _poly_sub1_can_overflow_da(n_poly: float, work_dt: torch.dtype) -> bool:
    """Return True if ``t^(n - 1)`` or ``n * t^(n - 1)`` can overflow ``work_dt`` for positive ``t``."""
    if work_dt == torch.float32:
        # Guard the unscaled pow t^(n - 1) as well as n * t^(n - 1) because
        # scheduler evaluation forms t^(n - 1) before multiplying by n.
        return (1.0 - n_poly) * 149.0 >= 126.0
    if work_dt == torch.float64:
        return (1.0 - n_poly) * 1074.0 >= 1022.0
    return True


def _poly_safe_da_sub1(
    t_r: Tensor, da_raw: Optional[Tensor], n_poly: float
) -> tuple[Tensor, Tensor]:
    """Compute ``n * t^(n - 1)`` for ``0 < n < 1`` without pow/exp backward NaN on small positive ``t``."""
    t_det = t_r.detach()
    at_zero = t_det == 0.0
    need_grad_t = _needs_grad(t_r)
    if (
        da_raw is not None
        and not need_grad_t
        and not _poly_sub1_can_overflow_da(n_poly, t_r.dtype)
        and _is_plain_eager(t_r)
    ):
        # For moderate sub-linear n (e.g. n >= 0.16 in fp32, n >= 0.05 in fp64),
        # t^(n - 1) and n * t^(n - 1) stay finite for every positive representable t;
        # mask negative/NaN times (including t = -inf) to NaN to match the general path.
        is_neg_or_nan = ~(t_det >= 0.0)
        da_out = torch.where(is_neg_or_nan, da_raw.new_full((), float("nan")), da_raw)
        return da_out, at_zero
    is_pos = t_det > 0.0
    is_neg_or_nan = ~(at_zero | is_pos)
    safe_t_pos_det = torch.where(is_pos, t_det, torch.ones_like(t_det))
    if da_raw is None:
        da_pow_det = n_poly * torch.pow(safe_t_pos_det, n_poly - 1.0)
    else:
        da_pow_det = da_raw.detach()
    pos_da_ovf = is_pos & torch.isinf(da_pow_det)
    # PowBackward0 evaluates t^(n - 2) BEFORE multiplying by n, so even normal positive
    # t (e.g. n=0.25, t=2^-74 FP32) overflows PowBackward0 unless routed through log-space.
    pow_grad_ovf = (
        is_pos & (~torch.isfinite(torch.pow(safe_t_pos_det, n_poly - 2.0)))
        if need_grad_t
        else torch.zeros_like(at_zero)
    )
    use_log = pos_da_ovf | pow_grad_ovf
    safe_t_log = torch.where(use_log, t_r, torch.ones_like(t_r))
    log_da = math.log(n_poly) + (n_poly - 1.0) * torch.log(safe_t_log)
    exp_ok = torch.isfinite(torch.exp(log_da.detach()))
    log_ok = use_log & exp_ok
    safe_log_da = torch.where(log_ok, log_da, torch.zeros_like(log_da))
    da_log_raw = torch.exp(safe_log_da)
    # When da_pow_det is already finite (only PowBackward0 t^(n-2) overflowed),
    # preserve exact da_pow_det in forward while keeping LogBackward0 in backward.
    keep_pow_fwd = log_ok & (~pos_da_ovf) & torch.isfinite(da_pow_det)
    da_log = torch.where(
        keep_pow_fwd,
        da_log_raw
        + (
            torch.where(keep_pow_fwd, da_pow_det, torch.zeros_like(da_pow_det))
            - da_log_raw.detach()
        ),
        da_log_raw,
    )
    if da_raw is None or need_grad_t:
        safe_t_pow = torch.where((~is_pos) | use_log, torch.ones_like(t_r), t_r)
        da_pow = n_poly * torch.pow(safe_t_pow, n_poly - 1.0)
    else:
        da_pow = da_raw
    still_inf = is_pos & use_log & (~exp_ok)
    da_pos = torch.where(log_ok, da_log, da_pow)
    da_out = torch.where(
        is_neg_or_nan,
        torch.full_like(da_pow, float("nan")),
        torch.where(at_zero | still_inf, torch.full_like(da_pow, float("inf")), da_pos),
    )
    is_sing = at_zero | still_inf
    return da_out, is_sing


def _poly_scaled_subnormal_dx(
    t_r: Tensor,
    diff_x: Tensor,
    is_sing: Tensor,
    finite_dx: Tensor,
    n_poly: float,
    *,
    allow_cpu_skip: bool,
) -> tuple[Tensor, Tensor]:
    """Recover finite ``n * t^(n - 1) * (x1 - x0)`` when ``n * t^(n - 1)`` itself overflows at positive subnormal ``t``."""
    pos_still_inf = (t_r.detach() > 0.0) & is_sing
    if allow_cpu_skip and not bool(pos_still_inf.any()):
        return finite_dx, is_sing
    safe_t = torch.where(pos_still_inf, t_r, torch.ones_like(t_r))
    # Evaluate the (B, 1, ...) half-factor in float64 (off MPS) so each half is
    # correctly rounded; sqrt(n * t^(n - 1)) <= 2^75 fits float32 for any t > 0,
    # avoiding full-size log/exp temporaries on every CUDA and grad call.
    wide = safe_t.dtype != torch.float64 and safe_t.device.type != "mps"
    safe_t_w = safe_t.to(dtype=torch.float64) if wide else safe_t
    half_w = torch.exp(0.5 * (math.log(n_poly) + (n_poly - 1.0) * torch.log(safe_t_w)))
    half = half_w.to(dtype=safe_t.dtype) if wide else half_w
    use_row = pos_still_inf & torch.isfinite(half.detach())
    half = torch.where(use_row, half, torch.zeros_like(half))
    if _needs_grad(t_r):
        if _is_plain_eager(diff_x, half):
            scaled_dx = _SubnormalHalfSquareMulFn.apply(diff_x, half, use_row)
        else:
            mid_det = diff_x.detach() * half.detach()
            el_ok = (
                use_row
                & torch.isfinite(mid_det)
                & torch.isfinite(mid_det * half.detach())
            )
            safe_d = torch.where(el_ok, diff_x, torch.zeros_like(diff_x))
            safe_h = torch.where(el_ok, half, torch.zeros_like(half))
            scaled_dx = torch.where(
                el_ok,
                (safe_d * safe_h) * safe_h,
                (diff_x.detach() * half.detach()) * half.detach(),
            )
    else:
        scaled_dx = (diff_x * half) * half
    return torch.where(use_row, scaled_dx, finite_dx), is_sing & (~use_row)


class _ZeroSafeScaleMulSampleFn(torch.autograd.Function):
    """Multiply ``(B, 1, ...)`` scale by ``x`` with zero-extra-HBM singular-row masking."""

    @staticmethod
    def forward(ctx: Any, scale_r: Tensor, x: Tensor, skip_inf_mask: bool) -> Tensor:
        out = scale_r * x
        if not skip_inf_mask:
            mask = x == 0
            mask.bitwise_and_(torch.isinf(scale_r))
            out.masked_fill_(mask, 0.0)
        save_x = x if ctx.needs_input_grad[0] else None
        ctx.save_for_backward(scale_r, save_x)
        ctx.x_shape = x.shape
        ctx.scale_shape = scale_r.shape
        ctx.scale_dtype = scale_r.dtype
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor], None]:
        scale_r, saved_x = ctx.saved_tensors
        bad = ~torch.isfinite(scale_r)
        safe_go = torch.where(bad, grad_out.new_zeros(()), grad_out)
        grad_scale: Optional[Tensor] = None
        grad_x: Optional[Tensor] = None
        if ctx.needs_input_grad[0] and saved_x is not None:
            safe_x = torch.where(bad, saved_x.new_zeros(()), saved_x)
            prod = safe_go * safe_x
            reduce_dims = tuple(
                i
                for i in range(prod.ndim)
                if i >= len(ctx.scale_shape) or ctx.scale_shape[i] == 1
            )
            if reduce_dims:
                grad_scale = prod.sum(dim=reduce_dims, keepdim=True)
            else:
                grad_scale = prod
            if grad_scale.shape != ctx.scale_shape:
                grad_scale = grad_scale.reshape(ctx.scale_shape)
            if grad_scale.dtype != ctx.scale_dtype:
                grad_scale = grad_scale.to(dtype=ctx.scale_dtype)
        if ctx.needs_input_grad[1]:
            safe_s = torch.where(bad, torch.zeros_like(scale_r), scale_r)
            if (
                not torch.is_grad_enabled()
                and type(safe_go) is Tensor
                and safe_go.dtype == safe_s.dtype
                and safe_go.ndim >= safe_s.ndim
                and all(
                    a == b or b == 1
                    for a, b in zip(
                        safe_go.shape[safe_go.ndim - safe_s.ndim :],
                        safe_s.shape,
                        strict=True,
                    )
                )
            ):
                gx = safe_go.mul_(safe_s)
            else:
                gx = safe_go * safe_s
            if gx.shape != ctx.x_shape:
                red_x = tuple(
                    i
                    for i, sz in enumerate(ctx.x_shape)
                    if sz == 1 and gx.shape[i] != 1
                )
                if red_x:
                    gx = gx.sum(dim=red_x, keepdim=True)
            if gx.dtype != ctx.x_dtype:
                gx = gx.to(dtype=ctx.x_dtype)
            grad_x = gx
        return grad_scale, grad_x, None


class _F64GradRowMulFn(torch.autograd.Function):
    """Multiply a ``(B, 1, ...)`` coefficient by ``x``, carrying its gradient in float64.

    ``scale`` gives the forward value; ``scale64`` (same value, float64) receives the
    row reduction ``sum(grad_out * x)`` accumulated in float64, so the gradient of a
    ``(B,)`` time stays finite when that row sum overflows the input dtype but the
    final time gradient does not.
    """

    @staticmethod
    def forward(ctx: Any, scale: Tensor, scale64: Tensor, x: Tensor) -> Tensor:
        ctx.save_for_backward(scale, scale64, x)
        return scale * x

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[None, Optional[Tensor], Optional[Tensor]]:
        scale, scale64, x = ctx.saved_tensors
        grad64: Optional[Tensor] = None
        grad_x: Optional[Tensor] = None
        if ctx.needs_input_grad[1]:
            prod = grad_out * x
            dims = tuple(
                i
                for i in range(prod.ndim)
                if scale64.shape[i] == 1 and prod.shape[i] != 1
            )
            grad64 = (
                torch.sum(prod, dim=dims, keepdim=True, dtype=torch.float64)
                if dims
                else prod.to(dtype=torch.float64)
            )
        if ctx.needs_input_grad[2]:
            # Same value as ``scale``, differentiable w.r.t. ``scale64`` (create_graph).
            scale_eff = scale + (scale64 - scale64.detach()).to(dtype=scale.dtype)
            gx = grad_out * scale_eff
            if gx.shape != x.shape:
                red_x = tuple(
                    i for i, sz in enumerate(x.shape) if sz == 1 and gx.shape[i] != 1
                )
                if red_x:
                    gx = gx.sum(dim=red_x, keepdim=True)
            grad_x = gx
        return None, grad64, grad_x


class _SubnormalHalfSquareMulFn(torch.autograd.Function):
    """Compute ``(x * half) * half`` isolating overflowing elements from ``grad_half``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, half: Tensor, use_row: Tensor) -> Tensor:
        out = (x * half) * half
        ctx.save_for_backward(x, half, use_row)
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor], None]:
        x, half, use_row = ctx.saved_tensors
        grad_x: Optional[Tensor] = None
        grad_half: Optional[Tensor] = None
        if ctx.needs_input_grad[0]:
            gx = (grad_out * half) * half
            if gx.shape != x.shape:
                red_x = tuple(
                    i for i, sz in enumerate(x.shape) if sz == 1 and gx.shape[i] != 1
                )
                if red_x:
                    gx = gx.sum(dim=red_x, keepdim=True)
            grad_x = gx
        if ctx.needs_input_grad[1]:
            mid = x * half
            el_ok = torch.isfinite(mid)
            el_ok &= torch.isfinite(mid * half)
            el_ok &= use_row
            zero = mid.new_zeros(())
            term = torch.where(
                el_ok, (2.0 * grad_out) * torch.where(el_ok, mid, zero), zero
            )
            dims = tuple(
                i for i in range(term.ndim) if half.shape[i] == 1 and term.shape[i] != 1
            )
            acc_dt = (
                torch.float64
                if term.device.type != "mps" and term.dtype != torch.float64
                else term.dtype
            )
            if dims:
                gh = torch.sum(term, dim=dims, keepdim=True, dtype=acc_dt)
            else:
                gh = term.to(dtype=acc_dt)
            grad_half = gh.to(dtype=half.dtype) if gh.dtype != half.dtype else gh
        return grad_x, grad_half, None


def _safe_div_grad(num: Tensor, denom: Tensor) -> Tensor:
    """Compute ``num / denom`` without squaring ``denom`` in ``div_backward``.

    Rewrites ``num / denom`` as ``(num / d_det) / (denom / d_det)`` so
    denominator backward divides by ``(denom / d_det)^2 == 1`` first, avoiding
    ``0 / 0 = NaN`` when ``denom^2`` underflows (e.g. ``t = 1e-25`` or FP16
    ``Poly(8)`` ``d_alpha = 2^-81``) while preserving all finite ``num`` and
    scaled ``denom`` partials. Only rows where the quotient itself is non-finite
    are isolated from backward.
    """
    d_det = denom.detach()
    q_det = num.detach() / d_det
    bad_q = ~torch.isfinite(q_det)
    safe_num = torch.where(bad_q, torch.zeros_like(num), num)
    safe_d = torch.where(bad_q, torch.ones_like(denom), denom)
    safe_d_det = safe_d.detach()
    live = (safe_num / safe_d_det) / (safe_d / safe_d_det)
    return torch.where(bad_q, q_det, live)


def _is_plain_eager(*tensors: Tensor) -> bool:
    """Return True outside compile, functorch, JIT trace, proxy/fake, and forward AD."""
    return (
        not _is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and not torch.jit.is_tracing()
        and not _is_proxy_or_fake(*tensors)
        and not _has_forward_ad_tangent(*tensors)
    )


def _is_plain_tensor(*tensors: Tensor) -> bool:
    """Return True if every tensor is an exact ``Tensor`` or ``nn.Parameter``.

    In-place fast paths require this, because ``Tensor`` subclasses may reject
    in-place ops on the outputs derived from them.
    """
    return all(
        type(item) is Tensor or type(item) is torch.nn.Parameter for item in tensors
    )


def _needs_grad(*tensors: Tensor) -> bool:
    if not torch.is_grad_enabled():
        return False
    if (
        _CAN_QUERY_COMPILED_FUNCTORCH or not _is_compiling()
    ) and torch._C._are_functorch_transforms_active():
        return True
    for item in tensors:
        if item.requires_grad:
            return True
    return False


def _combine(
    a: Tensor,
    x: Tensor,
    b: Tensor,
    y: Tensor,
    t: Tensor,
    *,
    half_source: Optional[Tensor] = None,
    coefs_finite: bool = False,
) -> Tensor:
    x, y = _align_conversion_axes(x, y, t)
    target_shape = _pair_shape(x, y)
    a_r = _align_coef_to_rank(a, target_shape)
    b_r = _align_coef_to_rank(b, target_shape)
    if half_source is not None:
        out_dt = _half_target_dtype(half_source, half_source, x, y)
    else:
        out_dt = _half_target_dtype(a_r, x, b_r, y)
    if out_dt is not None:
        a_w = a_r.to(dtype=torch.float32)
        x_w = x.to(dtype=torch.float32)
        b_w = b_r.to(dtype=torch.float32)
        y_w = y.to(dtype=torch.float32)
    else:
        promo = _promote_dtype(a_r, x, b_r, y)
        a_w = a_r if a_r.dtype == promo else a_r.to(dtype=promo)
        x_w = x if x.dtype == promo else x.to(dtype=promo)
        b_w = b_r if b_r.dtype == promo else b_r.to(dtype=promo)
        y_w = y if y.dtype == promo else y.to(dtype=promo)
    # coefs_finite: closed forms whose a, b are finite for every finite t have no
    # singular row to isolate, keeping default CondOT grad speed at main's 5 kernels.
    if (
        not coefs_finite
        and _needs_grad(a_w, x_w, b_w, y_w)
        and not (a_r.dtype.is_complex or b_r.dtype.is_complex)
    ):
        bad = (~torch.isfinite(a_r)) | (~torch.isfinite(b_r))
        safe_a = torch.where(bad, torch.zeros_like(a_w), a_w)
        safe_b = torch.where(bad, torch.zeros_like(b_w), b_w)
        finite_res = safe_a * x_w + safe_b * y_w
        sing_res = a_w.detach() * x_w.detach() + b_w.detach() * y_w.detach()
        res = torch.where(bad, sing_res, finite_res)
    else:
        res = a_w * x_w + b_w * y_w
    return res.to(dtype=out_dt) if out_dt is not None else res


def _combine_div(
    num_coeff: Tensor,
    x: Tensor,
    y: Tensor,
    denom: Tensor,
    t: Tensor,
    *,
    half_source: Optional[Tensor] = None,
) -> Tensor:
    x, y = _align_conversion_axes(x, y, t)
    target_shape = _pair_shape(x, y)
    c_r = _align_coef_to_rank(num_coeff, target_shape)
    d_r = _align_coef_to_rank(denom, target_shape)
    if half_source is not None:
        out_dt = _half_target_dtype(half_source, half_source, x, y)
    else:
        out_dt = _half_target_dtype(c_r, x, y, d_r)
    if out_dt is not None:
        c_w = c_r.to(dtype=torch.float32)
        x_w = x.to(dtype=torch.float32)
        y_w = y.to(dtype=torch.float32)
        d_w = d_r.to(dtype=torch.float32)
    else:
        promo = _promote_dtype(c_r, x, y, d_r)
        c_w = c_r if c_r.dtype == promo else c_r.to(dtype=promo)
        x_w = x if x.dtype == promo else x.to(dtype=promo)
        y_w = y if y.dtype == promo else y.to(dtype=promo)
        d_w = d_r if d_r.dtype == promo else d_r.to(dtype=promo)
    if _needs_grad(c_w, x_w, y_w, d_w) and not (
        c_r.dtype.is_complex or d_r.dtype.is_complex
    ):
        bad = (~torch.isfinite(c_r)) | (~torch.isfinite(d_r)) | (d_r == 0)
        safe_c = torch.where(bad, torch.zeros_like(c_w), c_w)
        safe_d = torch.where(bad, torch.ones_like(d_w), d_w)
        finite_res = (x_w - safe_c * y_w) / safe_d
        sing_res = (x_w.detach() - c_w.detach() * y_w.detach()) / d_w.detach()
        res = torch.where(bad, sing_res, finite_res)
    else:
        res = (x_w - c_w * y_w) / d_w
    return res.to(dtype=out_dt) if out_dt is not None else res


def _promote_dtype(*tensors: Tensor) -> torch.dtype:
    """Return common promoted dtype without ``torch.promote_types`` (PyTorch 2.1.2 Dynamo-safe)."""
    first = tensors[0].dtype
    if all(item.dtype == first for item in tensors[1:]):
        return first
    acc = tensors[0].new_empty(())
    for item in tensors[1:]:
        acc = acc + item.new_empty(())
    return acc.dtype


def _condot_operands(
    x: Tensor, y: Tensor, coef: Tensor, t: Tensor, half_source: Tensor
) -> tuple[Tensor, Tensor, Tensor, Optional[torch.dtype]]:
    x, y = _align_conversion_axes(x, y, t)
    target_shape = _pair_shape(x, y)
    c_r = _align_coef_to_rank(coef, target_shape)
    out_dt = _half_target_dtype(half_source, half_source, x, y)
    if out_dt is not None:
        c_w = c_r.to(dtype=torch.float32) if c_r.dtype != torch.float32 else c_r
        x_w = x.to(dtype=torch.float32) if x.dtype != torch.float32 else x
        y_w = y.to(dtype=torch.float32) if y.dtype != torch.float32 else y
    else:
        promo = _promote_dtype(c_r, x, y)
        c_w = c_r if c_r.dtype == promo else c_r.to(dtype=promo)
        x_w = x if x.dtype == promo else x.to(dtype=promo)
        y_w = y if y.dtype == promo else y.to(dtype=promo)
    return x_w, y_w, c_w, out_dt


def _condot_diff_div(
    x: Tensor, y: Tensor, denom: Tensor, t: Tensor, *, half_source: Tensor
) -> Tensor:
    """Fast path for CondOT ``(x - y) / denom`` (2 full-size ops without grad)."""
    x_w, y_w, d_w, out_dt = _condot_operands(x, y, denom, t, half_source)
    if not (x_w.dtype.is_floating_point or x_w.dtype.is_complex):
        res = (x_w - y_w) / d_w
        return res.to(dtype=out_dt) if out_dt is not None else res
    diff = x_w - y_w
    if not _needs_grad(x_w, y_w, d_w):
        res = diff / d_w
    else:
        d_det = d_w.detach()
        diff_det = diff.detach()
        bad = ~torch.isfinite(d_det.reciprocal())
        one_d = torch.ones_like(d_w)
        d_live = torch.where(bad, one_d, d_w)
        if _needs_grad(d_w):
            bad = bad | (~torch.isfinite(diff_det))
            diff_live = torch.where(bad, torch.zeros_like(diff), diff)
            d_live_t = torch.where(bad, one_d, d_w)
            live = _safe_div_grad(diff_live, d_live_t)
        else:
            live = diff / d_live
        res = torch.where(bad, diff_det / d_det, live)
    return res.to(dtype=out_dt) if out_dt is not None else res


def _condot_convex_div(
    base: Tensor,
    x: Tensor,
    comp: Tensor,
    denom: Tensor,
    t: Tensor,
    *,
    half_source: Tensor,
) -> Tensor:
    """Fast path for CondOT ``(x - comp * base) / denom`` (2 full-size ops without grad)."""
    x_w, b_w, c_w, out_dt = _condot_operands(x, base, comp, t, half_source)
    d_w = _align_coef_to_rank(denom, _pair_shape(x_w, b_w)).to(dtype=c_w.dtype)
    num = torch.addcmul(x_w, b_w, c_w, value=-1.0)
    if not (x_w.dtype.is_floating_point or x_w.dtype.is_complex) or not _needs_grad(
        x_w, b_w, c_w, d_w
    ):
        res = num / d_w
    else:
        d_det = d_w.detach()
        num_det = num.detach()
        bad = ~torch.isfinite(d_det.reciprocal())
        sing = num_det / d_det
        one_d = torch.ones_like(d_w)
        d_live = torch.where(bad, one_d, d_w)
        if _needs_grad(c_w, d_w):
            bad = bad | (~torch.isfinite(num_det))
            num_live = torch.where(bad, torch.zeros_like(num), num)
            d_live_t = torch.where(bad, one_d, d_w)
            live = _safe_div_grad(num_live, d_live_t)
        else:
            live = num / d_live
        res = torch.where(bad, sing, live)
    return res.to(dtype=out_dt) if out_dt is not None else res


def _combine_diff_div(
    x: Tensor,
    y: Tensor,
    num_scale: Tensor,
    denom: Tensor,
    t: Tensor,
    *,
    half_source: Optional[Tensor] = None,
) -> Tensor:
    """Compute ``(num_scale * (x - y)) / denom`` with half promotion and singular-row isolation."""
    x, y = _align_conversion_axes(x, y, t)
    target_shape = _pair_shape(x, y)
    n_r = _align_coef_to_rank(num_scale, target_shape)
    d_r = _align_coef_to_rank(denom, target_shape)
    if half_source is not None:
        out_dt = _half_target_dtype(half_source, half_source, x, y)
    else:
        out_dt = _half_target_dtype(n_r, x, y, d_r)
    if out_dt is not None:
        n_w = n_r.to(dtype=torch.float32)
        d_w = d_r.to(dtype=torch.float32)
        x_w = x.to(dtype=torch.float32)
        y_w = y.to(dtype=torch.float32)
    else:
        promo = _promote_dtype(n_r, d_r, x, y)
        n_w = n_r if n_r.dtype == promo else n_r.to(dtype=promo)
        d_w = d_r if d_r.dtype == promo else d_r.to(dtype=promo)
        x_w = x if x.dtype == promo else x.to(dtype=promo)
        y_w = y if y.dtype == promo else y.to(dtype=promo)
    if _needs_grad(n_w, d_w, x_w, y_w) and not (
        n_w.dtype.is_complex or d_w.dtype.is_complex
    ):
        # Coefficient-only masking without unconditional 0.5 scaling preserves
        # subnormal operands and large grad_outputs. When |n/d| < 1 (only case
        # where x - y can overflow while (n/d)*(x - y) stays finite), compute
        # scale * x - scale * y; otherwise compute (x - y) * scale directly.
        bad0 = (~torch.isfinite(n_w)) | (~torch.isfinite(d_w)) | (d_w == 0)
        safe_n0 = torch.where(bad0, torch.zeros_like(n_w), n_w)
        safe_d0 = torch.where(bad0, torch.ones_like(d_w), d_w)
        s0_det = safe_n0.detach() / safe_d0.detach()
        bad = bad0 | (~torch.isfinite(s0_det))
        safe_n = torch.where(bad, torch.zeros_like(n_w), n_w)
        safe_d = torch.where(bad, torch.ones_like(d_w), d_w)
        if x_w.dtype.is_floating_point:
            scale_safe = _safe_div_grad(safe_n, safe_d)
            raw_diff = x_w - y_w
            diff_ovf = (
                (~torch.isfinite(raw_diff.detach()))
                & torch.isfinite(x_w.detach())
                & torch.isfinite(y_w.detach())
                & (~bad)
                & (scale_safe.detach().abs() < 1.0)
            )
            bad_diff = (~torch.isfinite(raw_diff.detach())) & (~diff_ovf)
            safe_diff = torch.where(
                diff_ovf | bad_diff, torch.zeros_like(raw_diff), raw_diff
            )
            x_ov = torch.where(diff_ovf, x_w, torch.zeros_like(x_w))
            y_ov = torch.where(diff_ovf, y_w, torch.zeros_like(y_w))
            finite_res = torch.where(
                diff_ovf,
                x_ov * scale_safe - y_ov * scale_safe,
                safe_diff * scale_safe,
            )
            sing_res = (n_w.detach() * raw_diff.detach()) / d_w.detach()
            res = torch.where(bad | bad_diff, sing_res, finite_res)
        else:
            diff = x_w - y_w
            finite_res = (safe_n * diff) / safe_d
            sing_res = (n_w.detach() * diff.detach()) / d_w.detach()
            res = torch.where(bad, sing_res, finite_res)
    elif x_w.dtype.is_floating_point and not (
        n_w.dtype.is_complex or d_w.dtype.is_complex
    ):
        scale_raw = n_w / d_w
        use_ratio = torch.isfinite(scale_raw)
        one = torch.ones_like(scale_raw)
        mult = torch.where(use_ratio, scale_raw, n_w)
        d2 = torch.where(use_ratio, one, d_w)
        raw_diff = x_w - y_w
        split = use_ratio & (scale_raw.abs() < 1.0)
        can_inplace = _is_plain_eager(
            raw_diff, scale_raw, mult, d2, x_w, y_w
        ) and _is_plain_tensor(raw_diff, scale_raw, mult, d2, x_w, y_w)
        if (
            can_inplace
            and raw_diff.device.type == "cpu"
            and not (bool(split.any()) and bool(raw_diff.isinf().any()))
        ):
            # On eager CPU, checking small (B, 1) split and raw_diff.isinf() skips
            # allocating x_w * scale_raw - y_w * scale_raw on normal finite inputs.
            if _broadcasts_into(raw_diff.shape, mult, d2):
                if bool(use_ratio.all()):
                    raw_diff.mul_(scale_raw)
                else:
                    raw_diff.mul_(mult)
                    raw_diff.div_(d2)
                res = raw_diff
            else:
                res = (raw_diff * mult) / d2
        elif can_inplace and _broadcasts_into(
            raw_diff.shape, mult, d2, x_w, y_w, scale_raw
        ):
            # Zero-sync in-place path (CUDA/MPS and CPU overflow rows): mutate owned
            # raw_diff in place, fuse overflow fallback via addcmul_, and write
            # torch.where back into raw_diff (cuts peak HBM nearly in half, 0 syncs).
            ov = raw_diff.isinf() & split
            raw_diff.mul_(mult)
            raw_diff.div_(d2)
            tmp = x_w * scale_raw
            if tmp.shape == raw_diff.shape:
                tmp.addcmul_(y_w, scale_raw, value=-1.0)
            else:
                tmp = tmp - y_w * scale_raw
            if tmp.shape == raw_diff.shape and tmp.dtype == raw_diff.dtype:
                torch.where(ov, tmp, raw_diff, out=raw_diff)
                res = raw_diff
            else:
                res = torch.where(ov, tmp, raw_diff)
        else:
            res = (raw_diff * mult) / d2
            res = torch.where(
                raw_diff.isinf() & split, x_w * scale_raw - y_w * scale_raw, res
            )
    else:
        res = (n_w * (x_w - y_w)) / d_w
    return res.to(dtype=out_dt) if out_dt is not None else res


def _combine_convex_div(
    base: Tensor,
    x: Tensor,
    comp: Tensor,
    denom: Tensor,
    t: Tensor,
    *,
    half_source: Optional[Tensor] = None,
) -> Tensor:
    """Compute ``(x - comp * base) / denom`` for convex ``comp + denom == 1``.

    Uses classical ``(x - comp * base) / denom`` when ``denom >= 0.05`` (exact ``x``
    at ``denom == 1``, avoiding cancellation/overflow on large ``base``) and
    residual ``base + (x - base) / denom`` when ``denom < 0.05`` (preserving exact
    ``base`` and ``dt == 0`` when ``x == base`` and ``comp`` rounds to ``1``).
    """
    x, base = _align_conversion_axes(x, base, t)
    target_shape = _pair_shape(x, base)
    c_r = _align_coef_to_rank(comp, target_shape)
    d_r = _align_coef_to_rank(denom, target_shape)
    if half_source is not None:
        out_dt = _half_target_dtype(half_source, half_source, x, base)
    else:
        out_dt = _half_target_dtype(c_r, x, base, d_r)
    if out_dt is not None:
        c_w = c_r.to(dtype=torch.float32)
        d_w = d_r.to(dtype=torch.float32)
        x_w = x.to(dtype=torch.float32)
        b_w = base.to(dtype=torch.float32)
    else:
        promo = _promote_dtype(c_r, d_r, x, base)
        c_w = c_r if c_r.dtype == promo else c_r.to(dtype=promo)
        d_w = d_r if d_r.dtype == promo else d_r.to(dtype=promo)
        x_w = x if x.dtype == promo else x.to(dtype=promo)
        b_w = base if base.dtype == promo else base.to(dtype=promo)
    if d_w.dtype.is_complex:
        res = (x_w - c_w * b_w) / d_w
        return res.to(dtype=out_dt) if out_dt is not None else res
    if not _needs_grad(c_w, d_w, x_w, b_w):
        # Classical (x - c * b) / d for d >= 0.05. For d < 0.05, use split
        # residual q = (x - b) / (2 * d), res = (q + b) + q: since 2 * d < 0.1
        # never overflows, this preserves subnormals (no pre-division halving),
        # avoids intermediate (x - b) / d overflow (e.g. b=2^125 or 3*2^126 at
        # d=1/32), and avoids multiplying grad_outputs by 2 in backward.
        use_res_c = d_w < 0.05
        m_c = torch.where(use_res_c, torch.ones_like(c_w), c_w)
        d_eff = torch.where(use_res_c, 2.0 * d_w, d_w)
        q = (x_w - m_c * b_w) / d_eff
        res = torch.where(use_res_c, (q + b_w) + q, q)
    else:
        bad0 = (~torch.isfinite(d_w)) | (~torch.isfinite(c_w)) | (d_w == 0)
        one = torch.ones_like(d_w)
        safe_d0 = torch.where(bad0, one, d_w)
        use_res0 = safe_d0 < 0.05
        d_eff0 = torch.where(use_res0, 2.0 * safe_d0, safe_d0)
        bad = bad0 | (~torch.isfinite(one / d_eff0.detach()))
        safe_d = torch.where(bad, one, d_w)
        safe_c = torch.where(bad, torch.zeros_like(c_w), c_w)
        use_res_c = safe_d < 0.05
        m_c = torch.where(use_res_c, one, safe_c)
        d_eff = torch.where(use_res_c, 2.0 * safe_d, safe_d)
        num_g = x_w - m_c * b_w
        bad_num = ~torch.isfinite(num_g.detach())
        safe_num = torch.where(bad_num, torch.zeros_like(num_g), num_g)
        if _needs_grad(safe_c, safe_d):
            q = _safe_div_grad(safe_num, d_eff)
        else:
            q = safe_num / d_eff
        finite_res = torch.where(use_res_c, (q + b_w) + q, q)
        # Preserve split residual form on tiny nonzero d where 1/(2*d) overflows
        # (e.g. Poly(65) t = 0.25 -> d = 2^-130) so forward matches no_grad.
        use_res_raw = d_w.detach() < 0.05
        m_raw = torch.where(use_res_raw, one, c_w.detach())
        d_eff_raw = torch.where(use_res_raw, 2.0 * d_w.detach(), d_w.detach())
        q_sing = (x_w.detach() - m_raw * b_w.detach()) / d_eff_raw
        sing_res = torch.where(use_res_raw, (q_sing + b_w.detach()) + q_sing, q_sing)
        res = torch.where(bad | bad_num, sing_res, finite_res)
    return res.to(dtype=out_dt) if out_dt is not None else res


def _static_affine_scheduler(path: object) -> Any:
    """Return the stored scheduler of an affine path without calling path or scheduler code."""
    uses_default = _static_attr(path, "_uses_default_scheduler_property")
    return _static_attr(path, "_scheduler" if uses_default else "scheduler")


class AffineProbPath(ProbPath[PathSample]):
    r"""The ``AffineProbPath`` class represents a specific type of probability path where the transformation between distributions is affine.
    An affine transformation can be represented as:

    .. math::

        X_t = \alpha_t X_1 + \sigma_t X_0,

    where :math:`X_t` is the transformed data point at time `t`. :math:`X_0` and :math:`X_1` are the source and target data points, respectively. :math:`\alpha_t` and :math:`\sigma_t` are the parameters of the affine transformation at time `t`.

    The scheduler is responsible for providing the time-dependent parameters :math:`\alpha_t` and :math:`\sigma_t`, as well as their derivatives, which define the affine transformation at any given time `t`.

    In ``sample``, mixed-rank batched endpoints ``x_0`` and ``x_1`` always have
    missing event axes inserted after batch axis 0 (even when ``B == L``). In
    conversions with batched ``t`` (``t.ndim >= 1``), a lower-rank operand is
    aligned to batch axis 0 only when batched alignment is the unique valid
    reading (equal leading sizes, or a higher-rank singleton batch axis ``1``
    paired with ``narrow.shape[0] == t.shape[0]``); when both batched and
    right-aligned shared readings are valid (for example ``B == L``),
    ``ValueError`` is raised asking for explicit axes (``v[:, None]`` for a
    batch, ``v[None]`` for a shared tensor). With a 0-D scalar ``t`` (such as
    unbatched calls or inside ``torch.vmap``), conversions keep standard
    right-aligned broadcasting. For higher-rank time tensors, a column time
    tensor ``(B, 1)`` (or ``(B, 1, ..., 1)``) is read as ``(B,)`` when its
    leading size equals the operands' leading size (or is ``1``); otherwise it
    broadcasts against a shared state (e.g. ``t`` of shape ``(3, 1)`` with
    ``x`` of shape ``(4,)`` gives ``(3, 4)``), and non-singleton trailing axes
    beyond the operand rank raise ``ValueError``.

    Using ``AffineProbPath`` in the flow matching framework:

    .. code-block:: python

        # Instantiates a probability path
        my_path = AffineProbPath(scheduler=CondOTScheduler())
        mse_loss = torch.nn.MSELoss()

        for x_1 in dataset:
            # Sets x_0 to random noise matching x_1
            x_0 = torch.randn_like(x_1)

            # Sets t to random per-sample times in [0, 1]
            t = torch.rand(x_1.shape[0], device=x_1.device, dtype=x_1.dtype)

            # Samples the conditional path X_t ~ p_t(X_t|X_0,X_1)
            path_sample = my_path.sample(x_0=x_0, x_1=x_1, t=t)

            # Computes the MSE loss w.r.t. the velocity
            loss = mse_loss(path_sample.dx_t, my_model(path_sample.x_t, path_sample.t))
            loss.backward()

    Note:
        At an endpoint where a conversion is singular (for example
        ``target_to_velocity`` at :math:`t = 1` or ``epsilon_to_velocity`` at
        :math:`t = 0`), the forward output remains ``inf`` or ``NaN`` while its
        reverse-mode gradient is isolated to ``0``, so a masked-out singular
        row does not inject ``NaN`` into gradients of other rows.

    Args:
        scheduler (Scheduler): An instance of a scheduler that provides the parameters :math:`\alpha_t`, :math:`\sigma_t`, and their derivatives over time.

    """

    _uses_default_scheduler_property: bool = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._uses_default_scheduler_property = cls.scheduler is AffineProbPath.scheduler

    def __init__(self, scheduler: Scheduler):
        if self._uses_default_scheduler_property:
            self._scheduler = scheduler
            self._builtin_scheduler_kind = _builtin_kind(scheduler)
        else:
            self.scheduler = scheduler

    def _active_scheduler(self) -> tuple[Scheduler, str]:
        if self._uses_default_scheduler_property:
            return self._scheduler, self._builtin_scheduler_kind
        sched = self.scheduler
        return sched, _builtin_kind(sched)

    @property
    def scheduler(self) -> Scheduler:
        """Scheduler defining the affine path coefficients ``(alpha_t, sigma_t)``."""
        return self._scheduler

    @scheduler.setter
    def scheduler(self, value: Scheduler) -> None:
        self._scheduler = value
        self._builtin_scheduler_kind = _builtin_kind(value)

    def __repr__(self) -> str:
        """Return ``Name(scheduler=...)`` from attributes read statically.

        Built-in schedulers print with their settings, other schedulers as their
        type name, and an overridden ``scheduler`` property as ``<property>``
        (it is not called).
        """
        sched = _static_repr(_static_affine_scheduler(self), _SCHEDULER_REPR_FIELDS)
        return f"{_static_type_name(self)}(scheduler={sched})"

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        if self._uses_default_scheduler_property:
            if "scheduler" in state and "_scheduler" not in state:
                state["_scheduler"] = state.pop("scheduler")
            self.__dict__.update(state)
            self._builtin_scheduler_kind = _builtin_kind(self._scheduler)
        else:
            # Subclasses overriding ``scheduler`` (property or plain attribute) may
            # store it in ``__dict__["scheduler"]`` or elsewhere; keep state intact.
            self.__dict__.update(state)

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> PathSample:
        r"""Sample from the affine probability path:

        | given :math:`(X_0,X_1) \sim \pi(X_0,X_1)` and a scheduler :math:`(\alpha_t,\sigma_t)`.
        | return :math:`X_0, X_1, X_t = \alpha_t X_1 + \sigma_t X_0`, and the conditional velocity at :math:`X_t, \dot{X}_t = \dot{\alpha}_t X_1 + \dot{\sigma}_t X_0`.

        Args:
            x_0 (Tensor): source data point, shape (batch_size, ...).
            x_1 (Tensor): target data point, shape (batch_size, ...).
            t (Tensor): times in [0,1], shape (batch_size).

        Returns:
            PathSample: a conditional sample at :math:`X_t \sim p_t`.
        """
        self.assert_sample_shape(x_0=x_0, x_1=x_1, t=t)

        x0, x1 = _align_sample_axes(x_0, x_1)
        sched, kind = self._active_scheduler()
        is_unit_slope = kind == "condot" or (
            kind == "poly"
            and isinstance(sched, PolynomialConvexScheduler)
            and float(sched.n) == 1.0
        )
        if kind == "condot":
            alpha_raw = t
            sigma_raw = 1 - t
            d_alpha_raw = t
            d_sigma_raw = t
        else:
            scheduler_output = sched(t)
            alpha_raw = scheduler_output.alpha_t
            sigma_raw = scheduler_output.sigma_t
            d_alpha_raw = scheduler_output.d_alpha_t
            d_sigma_raw = scheduler_output.d_sigma_t

        trailing_ones = (1,) * (x1.ndim - 1)
        # Keep main's stride-0 expand_tensor_like views in all modes (a (B, 1, ...)
        # reshape gives other NaN payloads in CPU broadcast kernels); custom schedulers
        # also validate the shapes of d_alpha_t and d_sigma_t here.
        alpha_t = expand_tensor_like(alpha_raw, x1)
        sigma_t = expand_tensor_like(sigma_raw, x1)
        if kind == "":
            _ = expand_tensor_like(d_alpha_raw, x1)
            _ = expand_tensor_like(d_sigma_raw, x1)

        def _can_inplace_sample() -> bool:
            # Evaluated only on masked branches so compile/grad paths pay zero
            # extra guard cost.
            return (
                not _needs_grad(sigma_t, alpha_t, d_sigma_raw, d_alpha_raw, x0, x1)
                and _is_plain_eager(sigma_t, alpha_t, d_sigma_raw, d_alpha_raw, x0, x1)
                and _is_plain_tensor(sigma_t, alpha_t, d_sigma_raw, d_alpha_raw, x0, x1)
            )

        def _can_sync_skip_subnormal() -> bool:
            # Eager CPU only: a host check that no row needs the subnormal recovery is
            # free and skips it (values and gradients are identical when no row does).
            return _is_plain_eager(x0, x1, t)

        if (
            not _needs_grad(sigma_t, alpha_t, x0, x1)
            and _is_plain_eager(sigma_t, alpha_t, x0, x1)
            and _is_plain_tensor(sigma_t, alpha_t, x0, x1)
            and x0.dtype.is_floating_point
            and sigma_t.dtype == alpha_t.dtype == x0.dtype == x1.dtype
            and x0.shape == x1.shape
        ):
            x_t = sigma_t * x0
            x_t.add_(alpha_t * x1)
        else:
            x_t = sigma_t * x0 + alpha_t * x1

        if is_unit_slope:
            # For Poly(1), d_alpha_t = 1 * t^0 tracks t in autograd and forward AD, so
            # restrict the x1 - x0 shortcut to calls without time differentiation. Traced
            # graphs keep main's expression: they may be replayed with other dtypes.
            poly1_t_diff = kind == "poly" and _needs_grad(t)
            if (
                not poly1_t_diff
                and _is_plain_eager(t, x0, x1)
                and alpha_raw.dtype.is_floating_point
                and x0.dtype.is_floating_point
                and x0.dtype == x1.dtype
                and _promote_dtype(alpha_raw, x0, x1) == x0.dtype
            ):
                # For real floating-point CondOT and Poly(1), d_alpha_t == +1 and
                # d_sigma_t == -1: (-1) * x0 + 1 * x1 is bit-identical to x1 - x0.
                dx_t = x1 - x0
            else:
                if kind == "condot":
                    d_alpha_raw = torch.ones_like(t)
                    d_sigma_raw = -torch.ones_like(t)
                d_alpha_t = expand_tensor_like(d_alpha_raw, x1)
                d_sigma_t = expand_tensor_like(d_sigma_raw, x1)
                dx_t = d_sigma_t * x0 + d_alpha_t * x1
        elif (
            kind == "cosine"
            or (
                kind == "poly"
                and isinstance(sched, PolynomialConvexScheduler)
                and float(sched.n) >= 1.0
            )
            or (
                kind == "vp"
                and isinstance(sched, VPScheduler)
                and sched.beta_min == 0.0
                and t.dtype.is_floating_point
                and math.sqrt(0.5 * sched.beta_max) < torch.finfo(t.dtype).max
            )
        ):
            d_alpha_t = expand_tensor_like(d_alpha_raw, x1)
            d_sigma_t = expand_tensor_like(d_sigma_raw, x1)
            if (
                not _needs_grad(d_sigma_t, d_alpha_t, x0, x1)
                and _is_plain_eager(d_sigma_t, d_alpha_t, x0, x1)
                and _is_plain_tensor(d_sigma_t, d_alpha_t, x0, x1)
                and x0.dtype.is_floating_point
                and d_sigma_t.dtype == d_alpha_t.dtype == x0.dtype == x1.dtype
                and x0.shape == x1.shape
            ):
                dx_t = d_sigma_t * x0
                dx_t.add_(d_alpha_t * x1)
            else:
                dx_t = d_sigma_t * x0 + d_alpha_t * x1
        elif (
            kind == "poly"
            and isinstance(sched, PolynomialConvexScheduler)
            and float(sched.n) < 1.0
            and not (
                x0.dtype.is_complex
                or x1.dtype.is_complex
                or x0.dtype == torch.bool
                or x1.dtype == torch.bool
            )
        ):
            n_poly = float(sched.n)
            # Eager t-gradients keep the coefficient at (B, 1, ...) and reduce its
            # gradient in float64 (_F64GradRowMulFn) instead of expanding t to full size.
            use_f64_tgrad = (
                _needs_grad(t)
                and t.dtype.is_floating_point
                and t.device.type != "mps"
                and _is_plain_eager(x0, x1, t)
            )
            direct_dx_done = False
            if (
                t.dtype in (torch.float16, torch.bfloat16)
                or x0.dtype in (torch.float16, torch.bfloat16)
                or x1.dtype in (torch.float16, torch.bfloat16)
            ):
                # Evaluate negative-exponent power and difference in float32 so
                # positive small fp16 times (e.g. t=2^-24, n=0.25/0.3/0.5) do not
                # overflow d_alpha_t or poison unselected backward grads.
                out_dx_dt = (
                    d_alpha_raw.new_empty(()) + x0.new_empty(()) + x1.new_empty(())
                ).dtype
                work_dt = (
                    torch.float64
                    if torch.float64 in (t.dtype, x0.dtype, x1.dtype)
                    else torch.float32
                )
                t_w = (
                    expand_tensor_like(t, x1).to(dtype=work_dt)
                    if _needs_grad(t) and not use_f64_tgrad
                    else t.to(dtype=work_dt).reshape(-1, *trailing_ones)
                )
                if use_f64_tgrad:
                    with torch.no_grad():
                        da_w, is_sing = _poly_safe_da_sub1(t_w.detach(), None, n_poly)
                    da64_w, _ = _poly_safe_da_sub1(
                        t_w.to(dtype=torch.float64), None, n_poly
                    )
                    safe_da64_w = torch.where(is_sing, torch.zeros_like(da64_w), da64_w)
                else:
                    da_w, is_sing = _poly_safe_da_sub1(t_w, None, n_poly)
                safe_da_w = torch.where(is_sing, torch.zeros_like(da_w), da_w)
                x0_w = x0.to(dtype=work_dt)
                x1_w = x1.to(dtype=work_dt)
                diff_w = x1_w - x0_w
                ov_w = (
                    diff_w.detach().isinf()
                    & torch.isfinite(x0_w.detach())
                    & torch.isfinite(x1_w.detach())
                )
                if _needs_grad(t_w, x0, x1):
                    safe_diff_w = torch.where(ov_w, torch.zeros_like(diff_w), diff_w)
                    x0_ov_w = torch.where(ov_w, x0_w, torch.zeros_like(x0_w))
                    x1_ov_w = torch.where(ov_w, x1_w, torch.zeros_like(x1_w))
                    if use_f64_tgrad:
                        finite_dx_w = torch.where(
                            ov_w,
                            _F64GradRowMulFn.apply(safe_da_w, safe_da64_w, x1_ov_w)
                            - _F64GradRowMulFn.apply(safe_da_w, safe_da64_w, x0_ov_w),
                            _F64GradRowMulFn.apply(safe_da_w, safe_da64_w, safe_diff_w),
                        )
                    else:
                        finite_dx_w = torch.where(
                            ov_w,
                            safe_da_w * x1_ov_w - safe_da_w * x0_ov_w,
                            safe_da_w * safe_diff_w,
                        )
                else:
                    finite_dx_w = safe_da_w * diff_w
                    ov_w_ng = ov_w & (safe_da_w < 1.0)
                    if (
                        diff_w.device.type != "cpu"
                        or not _can_inplace_sample()
                        or bool(ov_w_ng.any())
                    ):
                        finite_dx_w = torch.where(
                            ov_w_ng,
                            safe_da_w * x1_w - safe_da_w * x0_w,
                            finite_dx_w,
                        )
                if _poly_sub1_can_overflow_da(n_poly, work_dt) or not _is_plain_eager(
                    x0, x1, t
                ):
                    finite_dx_w, is_sing = _poly_scaled_subnormal_dx(
                        t_w,
                        diff_w,
                        is_sing,
                        finite_dx_w,
                        n_poly,
                        allow_cpu_skip=(
                            diff_w.device.type == "cpu" and _can_sync_skip_subnormal()
                        ),
                    )
                finite_dx = finite_dx_w.to(dtype=out_dx_dt)
            else:
                if _needs_grad(t) and not use_f64_tgrad:
                    t_r_p = expand_tensor_like(t, x1)
                    da_raw_r = expand_tensor_like(d_alpha_raw, x1)
                else:
                    t_r_p = t.reshape(-1, *trailing_ones)
                    da_raw_r = d_alpha_raw.reshape(-1, *trailing_ones)
                if use_f64_tgrad:
                    with torch.no_grad():
                        da_r_p, is_sing = _poly_safe_da_sub1(
                            t_r_p.detach(), da_raw_r.detach(), n_poly
                        )
                    da64_r, _ = _poly_safe_da_sub1(
                        t_r_p.to(dtype=torch.float64), None, n_poly
                    )
                    safe_da64 = torch.where(is_sing, torch.zeros_like(da64_r), da64_r)
                elif t.dtype.is_floating_point:
                    da_r_p, is_sing = _poly_safe_da_sub1(t_r_p, da_raw_r, n_poly)
                elif t.dtype.is_complex:
                    # Complex t with real endpoints: evaluate n * t**(n - 1) at a safe
                    # input so t = 0 rows add no NaN to shared t-gradients.
                    t_zero = t_r_p == 0
                    da_r_p = n_poly * torch.where(
                        t_zero, torch.ones_like(t_r_p), t_r_p
                    ).pow(n_poly - 1.0)
                    is_sing = t_zero | torch.isinf(da_r_p)
                else:
                    da_r_p = da_raw_r
                    is_sing = (t_r_p == 0.0) | torch.isinf(da_r_p)
                dx_promo = _promote_dtype(da_r_p, x0, x1)
                x0_f = x0 if x0.dtype == dx_promo else x0.to(dtype=dx_promo)
                x1_f = x1 if x1.dtype == dx_promo else x1.to(dtype=dx_promo)
                diff_x = x1_f - x0_f
                # Complex t takes the split form in both grad modes: the no-grad
                # ``safe_da < 1.0`` test below is undefined for a complex slope.
                if t.dtype.is_complex or _needs_grad(da_r_p, d_sigma_raw, x0, x1):
                    ds_r_p = -da_r_p
                    safe_da = torch.where(is_sing, torch.zeros_like(da_r_p), da_r_p)
                    ov_diff_grad = (
                        diff_x.detach().isinf()
                        & torch.isfinite(x0_f.detach())
                        & torch.isfinite(x1_f.detach())
                    )
                    safe_ds = torch.where(is_sing, torch.zeros_like(ds_r_p), ds_r_p)
                    safe_diff = torch.where(
                        ov_diff_grad, torch.zeros_like(diff_x), diff_x
                    )
                    x0_ov = torch.where(ov_diff_grad, x0_f, torch.zeros_like(x0_f))
                    x1_ov = torch.where(ov_diff_grad, x1_f, torch.zeros_like(x1_f))
                    if use_f64_tgrad:
                        finite_dx = torch.where(
                            ov_diff_grad,
                            _F64GradRowMulFn.apply(safe_ds, -safe_da64, x0_ov)
                            + _F64GradRowMulFn.apply(safe_da, safe_da64, x1_ov),
                            _F64GradRowMulFn.apply(safe_da, safe_da64, safe_diff),
                        )
                    else:
                        finite_dx = torch.where(
                            ov_diff_grad,
                            safe_ds * x0_ov + safe_da * x1_ov,
                            safe_da * safe_diff,
                        )
                    if t.dtype.is_floating_point and (
                        _poly_sub1_can_overflow_da(n_poly, t_r_p.dtype)
                        or not _is_plain_eager(x0, x1, t)
                    ):
                        finite_dx, is_sing = _poly_scaled_subnormal_dx(
                            t_r_p,
                            diff_x,
                            is_sing,
                            finite_dx,
                            n_poly,
                            allow_cpu_skip=(
                                diff_x.device.type == "cpu"
                                and _can_sync_skip_subnormal()
                            ),
                        )
                elif (
                    t.dtype.is_floating_point
                    and x0.dtype == x1.dtype == dx_promo
                    and dx_promo.is_floating_point
                    and _can_inplace_sample()
                ):
                    # Direct no-grad eager path: evaluate da * diff_x for all rows; singular
                    # rows then take main's inf_dx (from x1/x0 comparisons, not diff_x, so
                    # flush-to-zero of a subnormal diff_x cannot change them).
                    dx_direct = da_r_p * diff_x
                    ov_diff = diff_x.isinf()
                    ov_diff.bitwise_and_(da_r_p < 1.0)
                    need_subnorm = _poly_sub1_can_overflow_da(n_poly, t_r_p.dtype)
                    is_cpu = diff_x.device.type == "cpu"
                    if not is_cpu and not need_subnorm:
                        del diff_x
                    if (not is_cpu) or bool(ov_diff.any()):
                        safe_da = torch.where(is_sing, 0.0, da_r_p)
                        if x0_f.shape == x1_f.shape:
                            split_dx = safe_da * x1_f
                            split_dx.sub_(safe_da * x0_f)
                        else:
                            split_dx = safe_da * x1_f - safe_da * x0_f
                        torch.where(ov_diff, split_dx, dx_direct, out=dx_direct)
                        del split_dx
                    del ov_diff
                    if need_subnorm:
                        dx_direct, is_sing = _poly_scaled_subnormal_dx(
                            t_r_p,
                            diff_x,
                            is_sing,
                            dx_direct,
                            n_poly,
                            allow_cpu_skip=is_cpu,
                        )
                    finite_dx = dx_direct
                    if is_cpu and not bool(is_sing.any()):
                        # No singular row: where(is_sing, inf_dx, finite_dx) is finite_dx.
                        dx_t = dx_direct
                        direct_dx_done = True
                else:
                    safe_da = torch.where(is_sing, torch.zeros_like(da_r_p), da_r_p)
                    safe_ds = -safe_da
                    ov_diff = diff_x.detach().isinf() & (safe_da.detach() < 1.0)
                    finite_dx = safe_da * diff_x
                    finite_dx = torch.where(
                        ov_diff, safe_ds * x0_f + safe_da * x1_f, finite_dx
                    )
                    if t.dtype.is_floating_point and (
                        _poly_sub1_can_overflow_da(n_poly, t_r_p.dtype)
                        or not _is_plain_eager(x0, x1, t)
                    ):
                        finite_dx, is_sing = _poly_scaled_subnormal_dx(
                            t_r_p,
                            diff_x,
                            is_sing,
                            finite_dx,
                            n_poly,
                            allow_cpu_skip=(
                                diff_x.device.type == "cpu"
                                and _can_sync_skip_subnormal()
                            ),
                        )
            if not direct_dx_done:
                inf_pos = finite_dx.new_full((), float("inf"))
                inf_neg = -inf_pos
                nan_val = finite_dx.new_full((), float("nan"))
                zero_val = finite_dx.new_zeros(())
                eq_fin = (x1 == x0) & torch.isfinite(x0)
                inf_dx = torch.where(
                    eq_fin,
                    zero_val,
                    torch.where(
                        x1 > x0,
                        inf_pos,
                        torch.where(x1 < x0, inf_neg, nan_val),
                    ),
                )
                dx_t = torch.where(is_sing, inf_dx, finite_dx)
        else:
            is_lvp = kind == "linear_vp"
            # For non-declining VPScheduler (B > b >= 0), T(t) >= -b^2/(2*(B-b))
            # for every real t, so d_alpha_t can never overflow to +-inf whenever
            # 0.5 * B * exp(b^2/(4*(B-b))) fits in t.dtype (e.g. standard VP(0.1, 20)).
            da_never_inf = is_lvp or (
                kind == "vp"
                and isinstance(sched, VPScheduler)
                and t.dtype.is_floating_point
                and sched.beta_max > sched.beta_min
                and (sched.beta_min * sched.beta_min)
                / (4.0 * (sched.beta_max - sched.beta_min))
                < 20.0
                and 0.5
                * sched.beta_max
                * math.exp(
                    (sched.beta_min * sched.beta_min)
                    / (4.0 * (sched.beta_max - sched.beta_min))
                )
                < 0.5 * torch.finfo(t.dtype).max
            )
            # Operate on the (B,) scheduler outputs reshaped to (B, 1, ...) rather
            # than the stride-0 expanded (B, ...) views so isinf/isfinite checks
            # touch only B scalars instead of B * event_numel elements.
            if torch.is_grad_enabled() or torch.jit.is_tracing():
                ds_small = d_sigma_raw.clone()
                da_small = d_alpha_raw.clone()
            else:
                ds_small = d_sigma_raw
                da_small = d_alpha_raw
            ds_r = ds_small.reshape(-1, *trailing_ones)
            da_r = da_small.reshape(-1, *trailing_ones)
            can_eager_cpu = x0.device.type == "cpu" and _is_plain_eager(
                x0, x1, ds_small, da_small
            )
            if _needs_grad(ds_r, x0, da_r, x1) and not (
                ds_r.dtype.is_complex or da_r.dtype.is_complex
            ):
                if (
                    can_eager_cpu
                    and bool(torch.isfinite(ds_small).all())
                    and bool(torch.isfinite(da_small).all())
                ):
                    dx_t = ds_r * x0 + da_r * x1
                else:
                    can_custom_fn = (
                        _is_plain_eager(x0, x1, ds_small, da_small)
                        and _is_plain_tensor(x0, x1, ds_small, da_small)
                        and not x0.dtype.is_complex
                        and not x1.dtype.is_complex
                    )
                    ds_needs_g = _needs_grad(ds_r, x0)
                    da_needs_g = _needs_grad(da_r, x1)
                    if can_custom_fn:
                        if ds_needs_g:
                            ds_term = _ZeroSafeScaleMulSampleFn.apply(ds_r, x0, False)
                        else:
                            ds_term = ds_r * x0
                            m_ds = x0 == 0
                            m_ds.bitwise_and_(torch.isinf(ds_r))
                            ds_term.masked_fill_(m_ds, 0.0)
                        if is_lvp and not da_r.requires_grad and da_r.dtype == x1.dtype:
                            da_term = x1
                        elif da_needs_g:
                            if is_lvp:
                                da_term = da_r * x1
                            else:
                                da_term = _ZeroSafeScaleMulSampleFn.apply(
                                    da_r, x1, da_never_inf
                                )
                        else:
                            da_term = da_r * x1
                            if not da_never_inf:
                                m_da = x1 == 0
                                m_da.bitwise_and_(torch.isinf(da_r))
                                da_term.masked_fill_(m_da, 0.0)
                        dx_t = ds_term + da_term
                    else:
                        bad_ds = ~torch.isfinite(ds_r)
                        bad_da = ~torch.isfinite(da_r)
                        safe_ds = torch.where(bad_ds, torch.zeros_like(ds_r), ds_r)
                        safe_da = torch.where(bad_da, torch.zeros_like(da_r), da_r)
                        ds_live = safe_ds * x0
                        da_live = safe_da * x1
                        ds_sing = torch.where(
                            torch.isinf(ds_r) & (x0 == 0),
                            ds_live.new_zeros(()),
                            ds_r.detach() * x0.detach(),
                        )
                        da_sing = torch.where(
                            torch.isinf(da_r) & (x1 == 0),
                            da_live.new_zeros(()),
                            da_r.detach() * x1.detach(),
                        )
                        dx_t = torch.where(bad_ds, ds_sing, ds_live) + torch.where(
                            bad_da, da_sing, da_live
                        )
            else:
                can_inplace_sample = _can_inplace_sample()
                same_flat_dt = (
                    can_inplace_sample
                    and not x0.dtype.is_complex
                    and ds_r.dtype == x0.dtype == da_r.dtype == x1.dtype
                    and x0.shape == x1.shape
                )
                if can_inplace_sample:
                    if (
                        x0.device.type == "cpu"
                        and not bool(torch.isinf(ds_small).any())
                        and (da_never_inf or not bool(torch.isinf(da_small).any()))
                    ):
                        if same_flat_dt and is_lvp:
                            dx_t = ds_r * x0
                            dx_t.add_(x1)
                        else:
                            dx_t = ds_r * x0 + da_r * x1
                    else:
                        ds_term = ds_r * x0
                        m_ds = x0 == 0
                        m_ds.bitwise_and_(torch.isinf(ds_r))
                        ds_term.masked_fill_(m_ds, 0.0)
                        del m_ds
                        if same_flat_dt:
                            if is_lvp:
                                ds_term.add_(x1)
                            elif da_never_inf:
                                ds_term.add_(da_r * x1)
                            else:
                                da_term = da_r * x1
                                m_da = x1 == 0
                                m_da.bitwise_and_(torch.isinf(da_r))
                                da_term.masked_fill_(m_da, 0.0)
                                del m_da
                                ds_term.add_(da_term)
                            dx_t = ds_term
                        else:
                            da_term = (
                                x1 if (is_lvp and da_r.dtype == x1.dtype) else da_r * x1
                            )
                            if not da_never_inf:
                                m_da = x1 == 0
                                m_da.bitwise_and_(torch.isinf(da_r))
                                da_term.masked_fill_(m_da, 0.0)
                                del m_da
                            dx_t = ds_term + da_term
                else:
                    ds_raw = ds_r * x0
                    ds_term = torch.where(
                        torch.isinf(ds_r) & (x0 == 0),
                        ds_raw.new_zeros(()),
                        ds_raw,
                    )
                    if da_never_inf:
                        dx_t = ds_term + da_r * x1
                    else:
                        da_raw = da_r * x1
                        da_term = torch.where(
                            torch.isinf(da_r) & (x1 == 0),
                            da_raw.new_zeros(()),
                            da_raw,
                        )
                        dx_t = ds_term + da_term

        return PathSample(x_t=x_t, dx_t=dx_t, x_1=x_1, x_0=x_0, t=t)

    def target_to_velocity(self, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from x_1 representation to velocity.

        | given :math:`X_1`.
        | return :math:`\dot{X}_t`.

        Args:
            x_1 (Tensor): target data point.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: velocity.
        """
        x_t = _scalar_time_on_device(x_t, x_1)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, d_sigma_t = -d_alpha_t:
            # velocity = (d_alpha_t / sigma_t) * (x_1 - x_t). Factoring (x_1 - x_t)
            # avoids catastrophic cancellation and mixed-half overflow (e.g. BF16
            # x_1 + FP16 x_t near t = 1).
            t_f, t_w = _float_and_work_time(t)
            if kind == "condot":
                return _condot_diff_div(x_1, x_t, 1.0 - t_w, t, half_source=t_f)
            sched_out = sched(t_w)
            return _combine_diff_div(
                x_1, x_t, sched_out.d_alpha_t, sched_out.sigma_t, t, half_source=t_f
            )

        half_t = t.dtype in (torch.float16, torch.bfloat16)
        scheduler_output = sched(t.to(dtype=torch.float32) if half_t else t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if _needs_grad(alpha_t, d_alpha_t, sigma_t, d_sigma_t) and not (
            sigma_t.dtype.is_complex or d_sigma_t.dtype.is_complex
        ):
            bad_t = (
                (sigma_t == 0)
                | (~torch.isfinite(sigma_t))
                | (~torch.isfinite(d_sigma_t))
                | (~torch.isfinite(d_alpha_t))
            )
            safe_s = torch.where(bad_t, torch.ones_like(sigma_t), sigma_t)
            safe_ds = torch.where(bad_t, torch.zeros_like(d_sigma_t), d_sigma_t)
            safe_da = torch.where(bad_t, torch.zeros_like(d_alpha_t), d_alpha_t)
            a_t = torch.where(
                bad_t, d_sigma_t.detach() / sigma_t.detach(), safe_ds / safe_s
            )
            b_t = torch.where(
                bad_t,
                (
                    d_alpha_t.detach() * sigma_t.detach()
                    - d_sigma_t.detach() * alpha_t.detach()
                )
                / sigma_t.detach(),
                (safe_da * safe_s - safe_ds * alpha_t) / safe_s,
            )
        else:
            a_t = d_sigma_t / sigma_t
            b_t = (d_alpha_t * sigma_t - d_sigma_t * alpha_t) / sigma_t

        return _combine(
            a_t,
            x_t,
            b_t,
            x_1,
            t,
            half_source=t if _should_narrow_half_output(t, a_t, b_t) else None,
        )

    def epsilon_to_velocity(self, epsilon: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from epsilon representation to velocity.

        | given :math:`\epsilon`.
        | return :math:`\dot{X}_t`.

        Args:
            epsilon (Tensor): noise in the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: velocity.
        """
        x_t = _scalar_time_on_device(x_t, epsilon)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, d_alpha_t = -d_sigma_t = n*t^(n-1):
            # velocity = (n / t) * (x_t - epsilon) for all t > 0, canceling t^(n-1)/t^n
            # so small-t alpha_t = t^n underflow (e.g. Poly(4) FP16 t=2^-7, Poly(128)
            # FP64 t=2^-10) and CondOT FP16 1/t overflow never produce 0/0 or inf-inf NaN,
            # while preserving exact t == 0 singular semantics.
            t_f, t_w = _float_and_work_time(t)
            if kind == "condot":
                return _condot_diff_div(x_t, epsilon, t_w, t, half_source=t_f)
            n = float(sched.n)  # type: ignore[attr-defined]
            return _combine_diff_div(
                x_t,
                epsilon,
                torch.full_like(t_w, n),
                t_w,
                t,
                half_source=t_f,
            )

        if kind == "vp":
            # For VPScheduler, alpha_t cancels identically:
            #   a_t = d_alpha_t / alpha_t = 0.5 * beta(t)
            #   b_t = (d_sigma_t * alpha_t - d_alpha_t * sigma_t) / alpha_t = -0.5 * beta(t) / sigma_t.
            # This stays finite even when alpha_t = exp(-T/2) underflows to 0.
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            half_t_vp = t_f.dtype in (torch.float16, torch.bfloat16)
            t_w = t_f.to(dtype=torch.float32) if half_t_vp else t_f
            beta_min = float(sched.beta_min)  # type: ignore[attr-defined]
            beta_max = float(sched.beta_max)  # type: ignore[attr-defined]
            max_beta = max(abs(beta_min), abs(beta_max))
            widen_vp_f64 = (
                t_w.dtype == torch.float32
                and t_w.device.type != "mps"
                and (max_beta > 1e30 or (0.0 < max_beta < 1e-30))
            )
            if widen_vp_f64:
                t_w = t_w.to(dtype=torch.float64)
            one_minus_t = 1.0 - t_w
            if beta_min == 0.0 and not t_w.dtype.is_complex:
                # For beta_min == 0, avoid 0.0 * t_w (NaN for t = +-inf) and mask
                # one_minus_t == 0 before multiplying by huge beta_max (e.g. 1e40 in
                # float32) so t = 1 yields the exact finite limit -sqrt(beta_max / 2).
                at_one = one_minus_t == 0.0
                nonfin_t = ~torch.isfinite(t_w)
                mask_om = (
                    (at_one | nonfin_t)
                    if beta_max > torch.finfo(t_w.dtype).max
                    else nonfin_t
                )
                safe_om = torch.where(
                    mask_om, torch.zeros_like(one_minus_t), one_minus_t
                )
                sqrt_half_B = math.sqrt(0.5 * beta_max)
                half_sqrt_B_om = sqrt_half_B * safe_om
                T_t = torch.where(
                    nonfin_t,
                    torch.full_like(t_w, float("nan")),
                    torch.where(
                        mask_om,
                        torch.zeros_like(t_w),
                        half_sqrt_B_om * half_sqrt_B_om,
                    ),
                )
                om_for_beta = (
                    safe_om.detach()
                    if beta_max > torch.finfo(t_w.dtype).max
                    else safe_om
                )
                beta_t = torch.where(
                    nonfin_t,
                    torch.full_like(t_w, float("nan")),
                    torch.where(mask_om, torch.zeros_like(t_w), beta_max * om_for_beta),
                )
                half_beta = 0.5 * beta_t
                small = (~nonfin_t) & (at_one | (T_t.abs() < 1e-2))
                T_s = torch.where(small, T_t, torch.zeros_like(T_t))
                # (1 - exp(-T)) / T to T^6: the truncation error T^7 / 8! stays
                # below float64 eps / 2 for T < 1e-2 (T^5 / 6! does not).
                ratio_s = 1.0 + T_s * (
                    -0.5
                    + T_s
                    * (
                        1.0 / 6.0
                        + T_s
                        * (
                            -1.0 / 24.0
                            + T_s * (1.0 / 120.0 + T_s * (-1.0 / 720.0 + T_s / 5040.0))
                        )
                    )
                )
                b_small = sqrt_half_B / torch.sqrt(ratio_s)
                b_small = torch.where(t_w > 1.0, b_small, -b_small)
                posinf_T = torch.isposinf(T_t)
                bad_large = (
                    small | nonfin_t | posinf_T | (T_t <= 0) | (~torch.isfinite(T_t))
                )
                safe_T_l = torch.where(bad_large, torch.ones_like(T_t), T_t)
                sigma_l = torch.where(
                    posinf_T,
                    torch.ones_like(T_t),
                    torch.sqrt(-torch.expm1(-safe_T_l)),
                )
                safe_hb_l = torch.where(
                    small | nonfin_t | (T_t <= 0) | (~torch.isfinite(half_beta)),
                    torch.zeros_like(half_beta),
                    half_beta,
                )
                b_large = torch.where(
                    torch.isfinite(half_beta),
                    -safe_hb_l / sigma_l,
                    -half_beta.detach() / sigma_l.detach(),
                )
                b_vp = torch.where(
                    nonfin_t,
                    torch.full_like(t_w, float("nan")),
                    torch.where(small, b_small, b_large),
                )
            elif not t_w.dtype.is_complex:
                # Cancellation-free forms for both rising and declining VP schedules:
                beta_t = beta_min * t_w + beta_max * one_minus_t
                T_t = 0.5 * one_minus_t * (beta_min + beta_t)
                half_beta = 0.5 * beta_t
                posinf_T = torch.isposinf(T_t)
                zero_T = T_t == 0
                bad_T = (T_t <= 0) | (~torch.isfinite(T_t))
                if _needs_grad(T_t):
                    safe_T = torch.where(bad_T, torch.ones_like(T_t), T_t)
                    sigma_w = torch.where(
                        zero_T,
                        torch.zeros_like(T_t),
                        torch.where(
                            posinf_T,
                            torch.ones_like(T_t),
                            torch.where(
                                bad_T,
                                torch.full_like(T_t, float("nan")),
                                torch.sqrt(-torch.expm1(-safe_T)),
                            ),
                        ),
                    )
                else:
                    sigma_w = torch.sqrt(-torch.expm1(-T_t))
                if _needs_grad(half_beta, sigma_w):
                    bad_vp = (
                        (T_t <= 0)
                        | ((~torch.isfinite(T_t)) & (~posinf_T))
                        | (sigma_w == 0)
                        | (~torch.isfinite(sigma_w))
                        | (~torch.isfinite(half_beta))
                    )
                    safe_sw = torch.where(bad_vp, torch.ones_like(sigma_w), sigma_w)
                    safe_hb = torch.where(
                        bad_vp, torch.zeros_like(half_beta), half_beta
                    )
                    b_vp = torch.where(
                        bad_vp,
                        -half_beta.detach() / sigma_w.detach(),
                        -safe_hb / safe_sw,
                    )
                else:
                    b_vp = -half_beta / sigma_w
            else:
                beta_t = beta_min * t_w + beta_max * one_minus_t
                T_t = 0.5 * one_minus_t * (beta_min + beta_t)
                half_beta = 0.5 * beta_t
                sigma_w = torch.sqrt(-torch.expm1(-T_t))
                b_vp = -half_beta / sigma_w
            if widen_vp_f64 or (
                not t_w.dtype.is_complex
                and t_w.dtype == torch.float64
                and max_beta > 1e30
            ):
                # Combine in float64 so coefficients beyond the float32 range still
                # give a representable result, and factor half_beta * (x - eps) where
                # T_t >= 750 (sigma_w == 1.0 identically in float64) so Triton/Inductor
                # FMA fusion cannot leak product-rounding error when x_t == epsilon.
                out_dt = (
                    (
                        t_f.new_empty(()) + x_t.new_empty(()) + epsilon.new_empty(())
                    ).dtype
                    if widen_vp_f64
                    else None
                )
                x64_dt = torch.complex128 if x_t.dtype.is_complex else torch.float64
                e64_dt = torch.complex128 if epsilon.dtype.is_complex else torch.float64
                x_w = x_t if x_t.dtype == x64_dt else x_t.to(dtype=x64_dt)
                e_w = (
                    x_w
                    if (_CAN_COMPARE_COMPILED_IDENTITY or not _is_compiling())
                    and epsilon is x_t
                    else (
                        epsilon if epsilon.dtype == e64_dt else epsilon.to(dtype=e64_dt)
                    )
                )
                res_64 = _combine(half_beta, x_w, b_vp, e_w, t)
                if not t_w.dtype.is_complex and max_beta > 1e30:
                    x_al, e_al = _align_conversion_axes(x_w, e_w, t)
                    sigma_one = (
                        torch.isfinite(t_w) & (T_t >= 750.0) & torch.isfinite(half_beta)
                    )
                    hb_al = _align_coef_to_rank(half_beta, res_64.shape)
                    s1_al = _align_coef_to_rank(sigma_one, res_64.shape)
                    diff_xe = x_al - e_al
                    use_fact = s1_al & torch.isfinite(diff_xe.detach())
                    safe_hb = torch.where(use_fact, hb_al, torch.zeros_like(hb_al))
                    safe_diff = torch.where(
                        use_fact, diff_xe, torch.zeros_like(diff_xe)
                    )
                    res_64 = torch.where(use_fact, safe_hb * safe_diff, res_64)
                return res_64.to(dtype=out_dt) if out_dt is not None else res_64
            return _combine(
                half_beta,
                x_t,
                b_vp,
                epsilon,
                t,
                half_source=t_f if half_t_vp else None,
            )

        half_t = t.dtype in (torch.float16, torch.bfloat16)
        scheduler_output = sched(t.to(dtype=torch.float32) if half_t else t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if _needs_grad(alpha_t, d_alpha_t, sigma_t, d_sigma_t) and not (
            alpha_t.dtype.is_complex or d_alpha_t.dtype.is_complex
        ):
            bad_t = (
                (alpha_t == 0)
                | (~torch.isfinite(alpha_t))
                | (~torch.isfinite(d_alpha_t))
                | (~torch.isfinite(d_sigma_t))
            )
            safe_a = torch.where(bad_t, torch.ones_like(alpha_t), alpha_t)
            safe_da = torch.where(bad_t, torch.zeros_like(d_alpha_t), d_alpha_t)
            safe_ds = torch.where(bad_t, torch.zeros_like(d_sigma_t), d_sigma_t)
            a_t = torch.where(
                bad_t, d_alpha_t.detach() / alpha_t.detach(), safe_da / safe_a
            )
            b_t = torch.where(
                bad_t,
                (
                    d_sigma_t.detach() * alpha_t.detach()
                    - d_alpha_t.detach() * sigma_t.detach()
                )
                / alpha_t.detach(),
                (safe_ds * safe_a - safe_da * sigma_t) / safe_a,
            )
        else:
            a_t = d_alpha_t / alpha_t
            b_t = (d_sigma_t * alpha_t - d_alpha_t * sigma_t) / alpha_t

        return _combine(
            a_t,
            x_t,
            b_t,
            epsilon,
            t,
            half_source=t if _should_narrow_half_output(t, a_t, b_t) else None,
        )

    def velocity_to_target(self, velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from velocity to x_1 representation.

        | given :math:`\dot{X}_t`.
        | return :math:`X_1`.

        Args:
            velocity (Tensor): velocity at the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Note:
            For custom :class:`~flow_matching.path.scheduler.Scheduler`
            subclasses overriding ``__call__``, removable endpoint limits where
            ``sigma_t == 0`` and ``|d_sigma_t| == inf`` return the finite limit
            value ``x_t / alpha_t`` (time gradients at that endpoint may remain
            non-finite).

        Returns:
            Tensor: target data point.
        """
        x_t = _scalar_time_on_device(x_t, velocity)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind == "linear_vp":
            # alpha_t = t, d_alpha_t = 1, sigma_t^2 = 1 - t^2 -> exact smooth
            # a_t = t, b_t = 1 - t^2 (exact slope db/dt = -2 at t = 1).
            # Promote half-precision t to float32 through _combine so small-t
            # derivatives and scaled fp16 gradients do not underflow/overflow.
            t_f, t_w = _float_and_work_time(t)
            a_t = t_w
            b_t = (1.0 - t_w) * (1.0 + t_w)
            return _combine(
                a_t, x_t, b_t, velocity, t, half_source=t_f, coefs_finite=True
            )

        if kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, d_alpha_t = -d_sigma_t = n * t^(n - 1),
            # the factor n * t^(n - 1) cancels analytically:
            #   a_t = 1, b_t = (1 - t^n) * t^(1 - n) / n = (t^(1 - n) - t) / n.
            # For 0 < n < 1, b_t = t * expm1(-n * log(t)) / n is continuous at t = 0
            # (exact removable limit 0 -> x_t) and avoids catastrophic cancellation near
            # t = 1 and for small n (e.g. n = 4e-8 at t = 0.4).
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            n = (
                1.0
                if kind == "condot"
                else float(sched.n)  # type: ignore[attr-defined]
            )
            a_t = torch.ones_like(t_f)
            if n == 1.0:
                b_t = 1.0 - t_f
            elif n < 1.0 and not t_f.dtype.is_complex:
                out_dt = t_f.dtype
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t_f.to(dtype=work_dt)
                t_pos = t_w > 0
                safe_t = torch.where(t_pos, t_w, torch.ones_like(t_w))
                near_1 = t_w > 0.5
                dm1 = torch.where(near_1, t_w - 1.0, torch.zeros_like(t_w))
                log_t = torch.where(near_1, torch.log1p(dm1), torch.log(safe_t))
                arg = -n * log_t
                # For small arg (near t = 1 or tiny n), t * expm1(arg) / n avoids
                # subtracting t^(1-n) - t; for large arg (tiny t), t^(1-n) / n stays
                # bounded without overflowing expm1(-n * log(t)).
                use_expm1 = t_pos & (arg < 1.0)
                safe_arg = torch.where(use_expm1, arg, torch.zeros_like(arg))
                expm1_b = t_w * torch.expm1(safe_arg) / n
                pow_b = (torch.pow(safe_t, 1.0 - n) - t_w) / n
                b_w = torch.where(
                    t_w == 0,
                    torch.zeros_like(t_w),
                    torch.where(use_expm1, expm1_b, pow_b),
                )
                b_t = b_w.to(dtype=out_dt)
            else:
                if t_f.dtype in (torch.float16, torch.bfloat16):
                    t_w = t_f.to(dtype=torch.float32)
                    sched_out_w = sched(t_w)
                    da_w = sched_out_w.d_alpha_t
                    sg_w = sched_out_w.sigma_t
                    if _needs_grad(da_w, sg_w):
                        bad_da0 = (da_w == 0) | (~torch.isfinite(da_w))
                        da0_safe = torch.where(bad_da0, torch.ones_like(da_w), da_w)
                        b_w = torch.where(
                            bad_da0,
                            sg_w.detach() / da_w.detach(),
                            _safe_div_grad(sg_w, da0_safe),
                        )
                    else:
                        b_w = sg_w / da_w
                    return _combine(
                        torch.ones_like(t_w),
                        x_t,
                        b_w,
                        velocity,
                        t,
                        half_source=t_f,
                    )
                scheduler_output = sched(t)
                da_o = scheduler_output.d_alpha_t
                sg_o = scheduler_output.sigma_t
                if _needs_grad(da_o, sg_o) and not da_o.dtype.is_complex:
                    bad_da0 = (da_o == 0) | (~torch.isfinite(da_o))
                    da0_safe = torch.where(bad_da0, torch.ones_like(da_o), da_o)
                    b_t = torch.where(
                        bad_da0,
                        sg_o.detach() / da_o.detach(),
                        _safe_div_grad(sg_o, da0_safe),
                    )
                else:
                    b_t = sg_o / da_o
            return _combine(a_t, x_t, b_t, velocity, t, coefs_finite=(n <= 1.0))

        t_v2t = (
            t
            if (t.dtype.is_floating_point or t.dtype.is_complex)
            else t.to(dtype=torch.get_default_dtype())
        )
        half_t_v2t = t_v2t.dtype in (torch.float16, torch.bfloat16)
        scheduler_output = sched(t_v2t.to(dtype=torch.float32) if half_t_v2t else t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if kind == "vp" and isinstance(sched, VPScheduler):
            # alpha_t^2 + sigma_t^2 = 1 cancels 1 / sigma_t:
            # a_t = alpha_t, b_t = sigma_t^2 / d_alpha_t.
            a_t = alpha_t
            if sched.beta_min == 0.0 and not t.dtype.is_complex:
                # For beta_min == 0, T = 0.5 * B * (1 - t)^2 so
                # sigma_t^2 / d_alpha_t = (1 - t) * sinh(T / 2) / (T / 2)
                # (exact limit 0 and exact slope -1 at t = 1).
                out_dt = (
                    t.dtype
                    if (t.dtype.is_floating_point or t.dtype.is_complex)
                    else torch.get_default_dtype()
                )
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t.to(dtype=work_dt)
                B = sched.beta_max
                one_minus_t = 1.0 - t_w
                u = 0.25 * B * one_minus_t * one_minus_t
                small = u.abs() < 1e-2
                u_s = torch.where(small, u, torch.zeros_like(u))
                u_l = torch.where(small, torch.ones_like(u), u)
                abs_1mt_l = torch.where(
                    small, torch.ones_like(one_minus_t), one_minus_t.abs()
                )
                large_mag = (-torch.expm1(-2.0 * u_l)) * torch.exp(
                    u_l - torch.log(0.5 * B * abs_1mt_l)
                )
                b_t = torch.where(
                    small,
                    one_minus_t
                    * (1.0 + (u_s * u_s) * (1.0 / 6.0 + (u_s * u_s) / 120.0)),
                    torch.copysign(large_mag, one_minus_t),
                )
            else:
                # For beta_min > 0, compute sigma_t^2 = -expm1(-T) directly (without
                # sqrt's zero-subgradient mask at t = 1) so b_t = -expm1(-T) / d_alpha_t
                # preserves exact value 0 and exact slope -2 at t = 1.
                out_dt = (
                    t.dtype
                    if (t.dtype.is_floating_point or t.dtype.is_complex)
                    else torch.get_default_dtype()
                )
                work_dt = (
                    torch.float32
                    if out_dt in (torch.float16, torch.bfloat16)
                    else out_dt
                )
                t_w = t.to(dtype=work_dt)
                b = sched.beta_min
                B = sched.beta_max
                one_minus_t = 1.0 - t_w
                # Cancellation-free forms for both rising and declining VP schedules:
                # beta(t) = b*t + B*(1 - t), T(t) = 0.5*(1 - t)*(b + beta(t)).
                beta_w = b * t_w + B * one_minus_t
                T_w = 0.5 * one_minus_t * (b + beta_w)
                d_alpha_w = 0.5 * beta_w * torch.exp(-0.5 * T_w)
                num_v2t = -torch.expm1(-T_w)
                if _needs_grad(num_v2t, d_alpha_w) and not d_alpha_w.dtype.is_complex:
                    bad_da = (d_alpha_w == 0) | (~torch.isfinite(d_alpha_w))
                    safe_da = torch.where(bad_da, torch.ones_like(d_alpha_w), d_alpha_w)
                    b_t = torch.where(
                        bad_da,
                        num_v2t.detach() / d_alpha_w.detach(),
                        num_v2t / safe_da,
                    )
                else:
                    b_t = num_v2t / d_alpha_w
                return _combine(
                    a_t.to(dtype=work_dt),
                    x_t,
                    b_t,
                    velocity,
                    t,
                    half_source=t_v2t if half_t_v2t else None,
                )
            return _combine(
                a_t,
                x_t,
                b_t,
                velocity,
                t,
                half_source=t_v2t if half_t_v2t else None,
            )

        rem_sing = (sigma_t == 0) & torch.isinf(d_sigma_t)
        safe_ds = torch.where(rem_sing, -torch.ones_like(d_sigma_t), d_sigma_t)
        safe_alpha = torch.where(rem_sing, alpha_t, torch.ones_like(alpha_t))
        denom = d_alpha_t * sigma_t - safe_ds * alpha_t
        if _needs_grad(denom, safe_ds, sigma_t) and not denom.dtype.is_complex:
            bad_den = (denom == 0) | (~torch.isfinite(denom))
            den_safe = torch.where(bad_den, torch.ones_like(denom), denom)
            a_gen = torch.where(
                bad_den, -safe_ds.detach() / denom.detach(), -safe_ds / den_safe
            )
            b_gen = torch.where(
                bad_den, sigma_t.detach() / denom.detach(), sigma_t / den_safe
            )
        else:
            a_gen = -safe_ds / denom
            b_gen = sigma_t / denom
        a_t = torch.where(rem_sing, 1.0 / safe_alpha, a_gen)
        b_t = torch.where(rem_sing, torch.zeros_like(sigma_t), b_gen)

        return _combine(
            a_t,
            x_t,
            b_t,
            velocity,
            t,
            half_source=(
                t_v2t
                if (half_t_v2t and _should_narrow_half_output(t_v2t, a_t, b_t))
                else None
            ),
        )

    def epsilon_to_target(self, epsilon: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from epsilon representation to x_1 representation.

        | given :math:`\epsilon`.
        | return :math:`X_1`.

        Args:
            epsilon (Tensor): noise in the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: target data point.
        """
        x_t = _scalar_time_on_device(x_t, epsilon)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind in ("condot", "poly"):
            # CondOT uses the short classical fast path (with float32 promotion for half
            # inputs); Poly uses _combine_convex_div (split residual for denom < 0.05,
            # e.g. Poly(2) FP16 t=2^-7).
            t_f, t_w = _float_and_work_time(t)
            if kind == "condot":
                return _condot_convex_div(
                    epsilon, x_t, 1.0 - t_w, t_w, t, half_source=t_f
                )
            out_w = sched(t_w)
            return _combine_convex_div(
                epsilon, x_t, out_w.sigma_t, out_w.alpha_t, t, half_source=t_f
            )

        half_t = t.dtype in (torch.float16, torch.bfloat16)
        scheduler_output = sched(t.to(dtype=torch.float32) if half_t else t)

        alpha_t = scheduler_output.alpha_t
        sigma_t = scheduler_output.sigma_t

        return _combine_div(
            sigma_t,
            x_t,
            epsilon,
            alpha_t,
            t,
            half_source=t if _should_narrow_half_output(t, alpha_t, sigma_t) else None,
        )

    def velocity_to_epsilon(self, velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from velocity to noise representation.

        | given :math:`\dot{X}_t`.
        | return :math:`\epsilon`.

        Args:
            velocity (Tensor): velocity at the path sample.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Note:
            For custom :class:`~flow_matching.path.scheduler.Scheduler`
            subclasses overriding ``__call__``, removable endpoint limits where
            ``alpha_t == 0`` and ``|d_alpha_t| == inf`` return the finite limit
            value ``x_t / sigma_t`` (time gradients at that endpoint may remain
            non-finite).

        Returns:
            Tensor: noise in the path sample.
        """
        x_t = _scalar_time_on_device(x_t, velocity)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind in ("condot", "poly"):
            # For alpha_t = t^n, sigma_t = 1 - t^n, the factor -n * t^(n - 1)
            # cancels analytically: a_t = 1, b_t = -t / n (exact and smooth at t = 0).
            t_f = (
                t
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else t.to(dtype=torch.get_default_dtype())
            )
            n = (
                1.0
                if kind == "condot"
                else float(sched.n)  # type: ignore[attr-defined]
            )
            t_w = (
                t_f.to(dtype=torch.float32)
                if t_f.dtype in (torch.float16, torch.bfloat16)
                else t_f
            )
            a_t = torch.ones_like(t_w)
            b_t = -t_w / n
            return _combine(
                a_t, x_t, b_t, velocity, t, half_source=t_f, coefs_finite=True
            )

        half_t_v2e = t.dtype in (torch.float16, torch.bfloat16) and kind not in (
            "linear_vp",
            "vp",
        )
        scheduler_output = sched(t.to(dtype=torch.float32) if half_t_v2e else t)

        alpha_t = scheduler_output.alpha_t
        d_alpha_t = scheduler_output.d_alpha_t
        sigma_t = scheduler_output.sigma_t
        d_sigma_t = scheduler_output.d_sigma_t

        if kind == "linear_vp":
            # alpha_t = t, d_alpha_t = 1, alpha_t^2 + sigma_t^2 = 1 ->
            # d_sigma_t * alpha_t - d_alpha_t * sigma_t = -1 / sigma_t, so
            # a_t = sigma_t, b_t = -t * sigma_t (avoids d_sigma_t = -inf at t = 1).
            a_t = sigma_t
            b_t = -alpha_t * sigma_t
            return _combine(a_t, x_t, b_t, velocity, t)

        sched_v2e = sched
        if (
            kind == "vp"
            and isinstance(sched_v2e, VPScheduler)
            and not t.dtype.is_complex
        ):
            # Unit-norm VP: d_alpha_t = 0.5 * beta(t) * alpha_t, so alpha_t cancels
            # analytically: a_t = sigma_t, b_t = -2 * sigma_t / beta(t).
            # Compute sigma_w directly in >= float32 (never bouncing through fp16
            # scheduler_output.sigma_t, which overflows spatial-sum backward) and
            # handle beta_min == 0 analytically via -sqrt(2/B)*sqrt(-expm1(-T)/T)
            # (smooth at t = 1 and free of alpha_t underflow at large B, e.g. VP(0, 500)).
            out_dt = (
                t.dtype
                if (t.dtype.is_floating_point or t.dtype.is_complex)
                else torch.get_default_dtype()
            )
            b = sched_v2e.beta_min
            B = sched_v2e.beta_max
            max_beta = max(abs(b), abs(B))
            widen_vp0_f64 = (
                (max_beta > 1e30 or 0.0 < max_beta < 1e-30)
                and out_dt in (torch.float16, torch.bfloat16, torch.float32)
                and t.device.type != "mps"
            )
            if widen_vp0_f64:
                work_dt = torch.float64
            elif out_dt in (torch.float16, torch.bfloat16):
                work_dt = torch.float32
            else:
                work_dt = out_dt
            t_w = t.to(dtype=work_dt)
            one_minus_t = 1.0 - t_w
            if b > 0.0:
                beta_w = b * t_w + B * one_minus_t
                if sigma_t.dtype == work_dt:
                    sigma_w = sigma_t
                else:
                    T_w = 0.5 * one_minus_t * (b + beta_w)
                    var_w = -torch.expm1(-T_w)
                    t_zero = var_w == 0
                    safe_var = torch.where(t_zero, torch.ones_like(var_w), var_w)
                    sigma_w = torch.where(
                        t_zero, torch.zeros_like(safe_var), torch.sqrt(safe_var)
                    )
                a_t = sigma_w
                if _needs_grad(sigma_w, beta_w):
                    bad_beta = (beta_w == 0) | (~torch.isfinite(beta_w))
                    safe_beta = torch.where(bad_beta, torch.ones_like(beta_w), beta_w)
                    b_t = torch.where(
                        bad_beta,
                        (-2.0 * sigma_w.detach()) / beta_w.detach(),
                        (-2.0 * sigma_w) / safe_beta,
                    )
                else:
                    b_t = (-2.0 * sigma_w) / beta_w
            else:
                # For b == 0, mask one_minus_t == 0 before multiplying by B so
                # huge B (e.g. VP(0, 1e40) in FP32) does not form inf * 0 = NaN,
                # and write sqrt(2) / sqrt(B) so tiny B (e.g. 1e-310) avoids 2 / B = inf.
                at_one = one_minus_t == 0.0
                safe_om = torch.where(
                    at_one, torch.zeros_like(one_minus_t), one_minus_t
                )
                sqrt_B = math.sqrt(B)
                half_sqrt_B_om = (math.sqrt(0.5) * sqrt_B) * safe_om
                T_w = torch.where(
                    at_one,
                    torch.zeros_like(one_minus_t),
                    half_sqrt_B_om * half_sqrt_B_om,
                )
                beta_w = torch.where(at_one, torch.zeros_like(one_minus_t), B * safe_om)
                var_w = -torch.expm1(-T_w)
                t_zero = var_w == 0
                safe_var = torch.where(t_zero, torch.ones_like(var_w), var_w)
                sigma_w = torch.where(
                    t_zero, torch.zeros_like(safe_var), torch.sqrt(safe_var)
                )
                small = at_one | (T_w.abs() < 1e-2)
                T_s = torch.where(small, T_w, torch.zeros_like(T_w))
                ratio_s = 1.0 + T_s * (
                    -0.5 + T_s * (1.0 / 6.0 + T_s * (-1.0 / 24.0 + T_s / 120.0))
                )
                sqrt_ratio_s = torch.sqrt(ratio_s)
                # For b == 0, sigma(t) = (1 - t) * sqrt(B / 2) * sqrt(ratio_s) for t <= 1
                # (smooth removable derivative -sqrt(B / 2) at t = 1.0).
                sigma_small = (math.sqrt(0.5) * sqrt_B) * one_minus_t * sqrt_ratio_s
                sigma_small = torch.where(t_w > 1.0, -sigma_small, sigma_small)
                a_t = torch.where(small, sigma_small, sigma_w)
                b_small = (-math.sqrt(2.0) / sqrt_B) * sqrt_ratio_s
                b_small = torch.where(t_w > 1.0, -b_small, b_small)
                safe_beta = torch.where(small, torch.ones_like(beta_w), beta_w)
                b_large = (-2.0 * sigma_w) / safe_beta
                b_t = torch.where(small, b_small, b_large)
            if widen_vp0_f64:
                target_dt = (
                    sigma_t.new_empty(()) + x_t.new_empty(()) + velocity.new_empty(())
                ).dtype
                x_w64_dt = torch.complex128 if x_t.dtype.is_complex else torch.float64
                v_w64_dt = (
                    torch.complex128 if velocity.dtype.is_complex else torch.float64
                )
                res_64 = _combine(
                    a_t,
                    x_t.to(dtype=x_w64_dt),
                    b_t,
                    velocity.to(dtype=v_w64_dt),
                    t,
                )
                return res_64.to(dtype=target_dt)
            return _combine(a_t, x_t, b_t, velocity, t, half_source=sigma_t)

        rem_sing = (alpha_t == 0) & torch.isinf(d_alpha_t)
        safe_da = torch.where(rem_sing, torch.ones_like(d_alpha_t), d_alpha_t)
        safe_sigma = torch.where(rem_sing, sigma_t, torch.ones_like(sigma_t))
        denom = d_sigma_t * alpha_t - safe_da * sigma_t
        if _needs_grad(denom, safe_da, alpha_t) and not denom.dtype.is_complex:
            bad_den = (denom == 0) | (~torch.isfinite(denom))
            den_safe = torch.where(bad_den, torch.ones_like(denom), denom)
            a_gen = torch.where(
                bad_den, -safe_da.detach() / denom.detach(), -safe_da / den_safe
            )
            b_gen = torch.where(
                bad_den, alpha_t.detach() / denom.detach(), alpha_t / den_safe
            )
        else:
            a_gen = -safe_da / denom
            b_gen = alpha_t / denom
        a_t = torch.where(rem_sing, 1.0 / safe_sigma, a_gen)
        b_t = torch.where(rem_sing, torch.zeros_like(alpha_t), b_gen)

        return _combine(
            a_t,
            x_t,
            b_t,
            velocity,
            t,
            half_source=(
                t if (half_t_v2e and _should_narrow_half_output(t, a_t, b_t)) else None
            ),
        )

    def target_to_epsilon(self, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Convert from x_1 representation to epsilon.

        | given :math:`X_1`.
        | return :math:`\epsilon`.

        Args:
            x_1 (Tensor): target data point.
            x_t (Tensor): path sample at time t.
            t (Tensor): time in [0,1].

        Returns:
            Tensor: noise in the path sample.
        """
        x_t = _scalar_time_on_device(x_t, x_1)
        t = _scalar_time_on_device(t, x_t)
        sched, kind = self._active_scheduler()
        if kind in ("condot", "poly"):
            # CondOT uses the short classical fast path (with float32 promotion for half
            # inputs); Poly uses _combine_convex_div (split residual for denom < 0.05,
            # e.g. Poly(0.25) t=1-2^-24).
            t_f, t_w = _float_and_work_time(t)
            if kind == "condot":
                return _condot_convex_div(x_1, x_t, t_w, 1.0 - t_w, t, half_source=t_f)
            out_w = sched(t_w)
            return _combine_convex_div(
                x_1, x_t, out_w.alpha_t, out_w.sigma_t, t, half_source=t_f
            )

        half_t = t.dtype in (torch.float16, torch.bfloat16)
        scheduler_output = sched(t.to(dtype=torch.float32) if half_t else t)

        alpha_t = scheduler_output.alpha_t
        sigma_t = scheduler_output.sigma_t

        return _combine_div(
            alpha_t,
            x_t,
            x_1,
            sigma_t,
            t,
            half_source=t if _should_narrow_half_output(t, alpha_t, sigma_t) else None,
        )


class CondOTProbPath(AffineProbPath):
    r"""The ``CondOTProbPath`` class represents a conditional optimal transport probability path.

    This class is a specialized version of the ``AffineProbPath`` that uses a conditional optimal transport scheduler to determine the parameters of the affine transformation.

    The parameters :math:`\alpha_t` and :math:`\sigma_t` for the conditional optimal transport path are defined as:

    .. math::

        \alpha_t = t \quad \text{and} \quad \sigma_t = 1 - t.
    """

    def __init__(self) -> None:
        super().__init__(CondOTScheduler())

    def __repr__(self) -> str:
        """Return ``CondOTProbPath()`` unless another scheduler was assigned."""
        sched = _static_affine_scheduler(self)
        if sched is None or type(sched) is CondOTScheduler:
            return f"{_static_type_name(self)}()"
        return super().__repr__()
