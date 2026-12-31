# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import inspect
import sys
from typing import Any, cast, Optional

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler
from flow_matching.utils import unsqueeze_to_match

_VALID_REDUCTIONS = ("mean", "sum", "none")

_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_TORCH_MM = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
try:
    from torch.fx.experimental import (
        proxy_tensor as _PROXY_TENSOR_MOD,
        symbolic_shapes as _SYMBOLIC_SHAPES_MOD,
    )

    _GET_PROXY_MODE = getattr(
        _PROXY_TENSOR_MOD,
        "get_proxy_mode",
        getattr(_PROXY_TENSOR_MOD, "get_innermost_proxy_mode", None),
    )
    _GUARD_OR_FALSE = getattr(_SYMBOLIC_SHAPES_MOD, "guard_or_false", None)
except ImportError:  # pragma: no cover
    _GET_PROXY_MODE = None
    _GUARD_OR_FALSE = None
_PRE_DISPATCH_KEY = getattr(getattr(torch._C, "DispatchKey", None), "PreDispatch", None)
# PyTorch >= 2.3: the pre-dispatch PROXY mode slot, which disable_proxy_modes_tracing()
# clears while the PreDispatch TLS key stays set (PyTorch 2.1-2.2 have no slot and keep
# recording inside that context).
_GET_PRE_DISPATCH_MODE = getattr(
    getattr(torch, "_ops", None), "_get_dispatch_mode_pre_dispatch", None
)
_PROXY_MODE_KEY = getattr(
    getattr(torch._C, "_TorchDispatchModeKey", None), "PROXY", None
)
if _TORCH_MM == (2, 3):
    # Work around an upstream PyTorch 2.3 bug where lazy-importing Dynamo inside
    # a custom autograd.Function jvp transform on a cold process raises
    # `clone is not supported by NestedIntSymNode` from nested_tensor.py.
    importlib.import_module("torch.nested._internal.nested_tensor")


def _promoted_float_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    """Promote two floating dtypes without set/dict ops (PyTorch 2.1 Dynamo safe)."""
    if a == b:
        return a
    a_std = (
        a == torch.float16
        or a == torch.bfloat16
        or a == torch.float32
        or a == torch.float64
    )
    b_std = (
        b == torch.float16
        or b == torch.bfloat16
        or b == torch.float32
        or b == torch.float64
    )
    if a_std and b_std:
        if a == torch.float64 or b == torch.float64:
            return torch.float64
        return torch.float32
    return torch.promote_types(a, b)


def _count_grad_tracking_layers(t: Tensor, is_gt: Any, is_bt: Any, get_uw: Any) -> int:
    cur, layers = t, 0
    for _ in range(8):
        if is_gt(cur):
            layers, cur = layers + 1, get_uw(cur)
        elif is_bt is not None and is_bt(cur):
            cur = get_uw(cur)
        else:
            break
    return layers


def _has_single_level_fwd_ad(*tensors: Tensor) -> bool:
    """Return True when active forward-mode AD has a single forward level.

    PyTorch's ``ctx.save_for_forward`` drops outer tangents under nested
    ``jvp(jvp(...))`` / ``jacfwd(jacfwd(...))``, so nested forward-AD uses
    native ops while 1st-order ``jvp``, ``jacfwd``, and ``dual_level()`` use
    the zero-safe custom ``jvp`` functions even when ``requires_grad=False``.
    """
    # Guard inside the helper itself so if Dynamo traces it as a standalone
    # child frame after a SkipFrame fallback (PyTorch 2.2-2.4), it never traces
    # torch._C._are_functorch_transforms_active().
    compiling = (
        _TORCH_IS_COMPILING()
        if _TORCH_IS_COMPILING is not None
        else "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()
    )
    if compiling:
        return False
    if torch._C._are_functorch_transforms_active():
        get_stack = getattr(torch._C._functorch, "get_interpreter_stack", None)
        t_type = getattr(torch._C._functorch, "TransformType", None)
        jvp_key = getattr(t_type, "Jvp", None) if t_type is not None else None
        if get_stack is not None and jvp_key is not None:
            return sum(1 for it in get_stack() if it.key() == jvp_key) == 1
        # PyTorch 2.1-2.2 fallback (get_interpreter_stack was added in 2.3).
        is_gt = getattr(torch._C._functorch, "is_gradtrackingtensor", None)
        is_bt = getattr(torch._C._functorch, "is_batchedtensor", None)
        get_uw = getattr(torch._C._functorch, "get_unwrapped", None)
        if is_gt is not None and get_uw is not None:
            return (
                max(
                    (
                        _count_grad_tracking_layers(t, is_gt, is_bt, get_uw)
                        for t in tensors
                    ),
                    default=0,
                )
                == 1
            )
        return False
    return any(
        torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in tensors
    )


def _kl_bracket_pure(
    logits: Tensor,
    x_1: Tensor,
    x_t: Tensor,
    acc_dtype: torch.dtype,
    compiling: bool = False,
    in_make_fx: bool = False,
) -> Tensor:
    """Pure-PyTorch exact generalized-KL bracket for compile, export, trace, make_fx, functorch, and AD.

    Promotes ``logits`` once before ``max``/``gather``/``sum``, detaches only the
    shift constant ``c = z_max.detach()`` while keeping ``e_max = exp(z[argmax] - c)``
    live (preventing V-term rounding residuals from accumulating on ``argmax`` in
    backward), and uses ``torch.arange`` masks so Inductor fuses the reductions.
    """
    vocab_size = logits.shape[-1]
    # Single shared promotion before max/gather/sum keeps backward in acc_dtype
    # (prevents fp16 inf - inf = NaN when |coeff| > 65504 near t = 1).
    logits_acc = logits.to(dtype=acc_dtype)
    z_max_acc, argmax = logits_acc.max(dim=-1, keepdim=True)
    all_neg_inf = torch.isneginf(z_max_acc)
    has_pos_inf = torch.isposinf(z_max_acc)
    has_nan = torch.isnan(z_max_acc)
    an = all_neg_inf | has_pos_inf | has_nan
    # Detach shift constant c so backward never dumps a V-term sum residual onto
    # argmax, while keeping e_max = exp(z[argmax] - c) live in the graph.
    c_shift = torch.where(an, 0.0, z_max_acc.detach())
    c_s = c_shift.squeeze(-1)
    an_s = an.squeeze(-1)

    x1_idx = x_1.unsqueeze(-1)
    xt_idx = x_t.unsqueeze(-1)
    dz_max = torch.where(
        an_s, 0.0, torch.gather(logits_acc, dim=-1, index=argmax).squeeze(-1) - c_s
    )
    dz_x1 = torch.where(
        an_s, 0.0, torch.gather(logits_acc, dim=-1, index=x1_idx).squeeze(-1) - c_s
    )
    dz_xt = torch.where(
        an_s, 0.0, torch.gather(logits_acc, dim=-1, index=xt_idx).squeeze(-1) - c_s
    )
    e_max = torch.exp(dz_max)

    # Keep at most one full-vocabulary temporary alive besides logits_acc and exp_s
    # so unfused execution (functorch, forward AD, aot_eager) stays memory-bounded.
    exp_s = torch.exp(torch.where(an, 0.0, logits_acc - c_shift))
    if (
        _TORCH_MM >= (2, 15)
        and compiling
        and logits.is_cuda
        and _GUARD_OR_FALSE is not None
        and _GUARD_OR_FALSE(logits.numel() == vocab_size)
    ):
        # Single-row out-of-place scatter avoids a PyTorch 2.16 Inductor reduction
        # scheduler assertion on xnumel == 1 with large V (e.g. (1, 50257)) without
        # adding scatter copies on multi-row training batches.
        others = exp_s.scatter(-1, argmax, 0.0)
        s_other = others.sum(dim=-1)
        s_rest = others.scatter(-1, xt_idx, 0.0).sum(dim=-1)
        del exp_s, others
    else:
        vocab_idx = torch.arange(vocab_size, device=logits.device)
        is_max = vocab_idx == argmax
        s_other = torch.where(is_max, 0.0, exp_s).sum(dim=-1)
        s_rest = torch.where(is_max | (vocab_idx == xt_idx), 0.0, exp_s).sum(dim=-1)
        del exp_s, is_max

    z_tot = e_max + s_other
    inv_z = 1.0 / z_tot
    u = s_other / e_max
    log1p_u = torch.log1p(u)
    # Dominant (s_other < 0.5): dz_max + log1p(u) avoids log(1 + tiny) cancellation.
    # Non-dominant (s_other >= 0.5): log(e_max + s_other) avoids -1 + 1 cancellation
    # in d/dz[argmax] on large-V uniform rows.
    log_z = torch.where(s_other < 0.5, dz_max + log1p_u, torch.log(z_tot))

    aligned = x_1 == x_t
    am_s = argmax.squeeze(-1)
    xt_is_max = x_t == am_s
    x1_is_max = x_1 == am_s

    e_xt = torch.where(xt_is_max, e_max, torch.exp(dz_xt))
    p_xt = e_xt * inv_z
    al_val = torch.where(xt_is_max, -s_other * inv_z, p_xt - 1.0)

    # For any unaligned pair with x_t != argmax, write Z = R + e_xt where
    # R = e_max + s_rest >= 1 excludes x_t and r = e_xt / R:
    #   p_xt + log(p_x1) = (dz_x1 - log(R)) + [r / (1 + r) - log1p(r)].
    # Expanding r / (1 + r) - log1p(r) for small r preserves d/dz[x_t] = -p_xt^2
    # without first-order cancellation even for 3+ classes where neither token is max.
    r_denom = e_max + s_rest
    r_ratio = e_xt / r_denom
    tail_thresh = 1e-3 if acc_dtype == torch.float64 else 1e-2
    small_r = r_ratio < tail_thresh
    r_t = torch.where(small_r, r_ratio, 0.0)
    r_term = torch.where(
        small_r,
        -(r_t * r_t) * (0.5 - r_t * (2.0 / 3.0 - r_t * (0.75 - 0.8 * r_t))),
        r_ratio / (1.0 + r_ratio) - torch.log1p(r_ratio),
    )
    log1p_v = torch.log1p(s_rest / e_max)
    dom_rest = s_rest < 0.5
    log_r = torch.where(dom_rest, dz_max + log1p_v, torch.log(r_denom))
    lead_x1_max = torch.where(dom_rest, -log1p_v, dz_max - torch.log(r_denom))
    lead_xt_nonmax = torch.where(x1_is_max, lead_x1_max, dz_x1 - log_r)
    un_xt_nonmax = lead_xt_nonmax + r_term
    un_xt_max = p_xt + (dz_x1 - log_z)
    un_val = torch.where(xt_is_max, un_xt_max, un_xt_nonmax)
    bracket = torch.where(aligned, al_val, un_val)

    out = torch.where(an_s, float("nan"), bracket)
    has_fwd_ad = not compiling and _has_single_level_fwd_ad(logits)
    if (
        ((torch.is_grad_enabled() and logits.requires_grad) or has_fwd_ad)
        and not torch.jit.is_tracing()
        and not (compiling and _TORCH_MM < (2, 2))
    ):
        fn_nan = (
            _ZeroSafeNanPropagateLegacyFn
            if (compiling and _TORCH_MM < (2, 4))
            else (
                _ZeroSafeNanPropagateFn
                if compiling
                else (
                    _ZeroSafeNanPropagateTraceFn
                    if in_make_fx
                    else _ZeroSafeNanPropagateJvpFn
                )
            )
        )
        return cast(Tensor, fn_nan.apply(out, logits_acc, an_s))
    nan_scale = torch.where(
        an_s, torch.full_like(bracket, float("nan")), torch.zeros_like(bracket)
    )
    # Gate the reduced scalar (not the full vocabulary) so JVP, native forward_ad
    # dual tensors, and torch.func.grad with requires_grad=False all propagate NaN
    # to every logit on invalid rows without allocating a full-vocab buffer.
    nan_term = nan_scale * torch.where(an_s, logits_acc.sum(dim=-1), 0.0)
    return out + nan_term


class _OnePassSoftmaxKLBracketFn(torch.autograd.Function):
    """Memory-bounded exact generalized-KL bracket using a single softmax pass.

    Runs softmax in ``logits.dtype`` for ``bfloat16``/``float32``/``float64``
    when ``acc_dtype`` matches (or in ``acc_dtype`` for ``float16`` logits or
    ``float64`` accumulation, avoiding ``float16`` subnormal underflow at
    ``6e-8`` and overflow at ``65504`` while keeping mixed ``float64``-time
    forward/backward consistent), saving zero full-vocabulary buffers
    from forward to backward while computing exact ``1 - p_max`` and
    ``p_xt + log(p_x1)`` tails via ``s_other`` and ``s_rest`` in ``acc_dtype``.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: Tensor,
        x_1: Tensor,
        x_t: Tensor,
        acc_dtype: torch.dtype,
    ) -> Tensor:
        p_dtype = (
            acc_dtype
            if (logits.dtype == torch.float16 or acc_dtype == torch.float64)
            else logits.dtype
        )
        p = F.softmax(logits, dim=-1, dtype=p_dtype)
        z_max, argmax = logits.max(dim=-1, keepdim=True)
        z_max_s = (
            z_max.squeeze(-1)
            if logits.dtype == acc_dtype
            else z_max.to(dtype=acc_dtype).squeeze(-1)
        )
        an_s = (z_max_s - z_max_s) != 0.0

        x1_idx = x_1.unsqueeze(-1)
        xt_idx = x_t.unsqueeze(-1)
        p_max_raw = p.gather(-1, argmax).squeeze(-1)
        p_xt_raw = p.gather(-1, xt_idx).squeeze(-1)
        p_x1_raw = p.gather(-1, x1_idx).squeeze(-1)
        if p_dtype == acc_dtype:
            p_max, p_xt, p_x1 = p_max_raw, p_xt_raw, p_x1_raw
        else:
            p_max = p_max_raw.to(dtype=acc_dtype)
            p_xt = p_xt_raw.to(dtype=acc_dtype)
            p_x1 = p_x1_raw.to(dtype=acc_dtype)
        z_x1 = logits.gather(-1, x1_idx).squeeze(-1)
        dz_x1 = (
            z_x1 if logits.dtype == acc_dtype else z_x1.to(dtype=acc_dtype)
        ) - z_max_s

        # Single full-vocabulary sum pass: scatter both argmax and xt_idx to 0.0
        # on the private softmax buffer, sum once for s_rest, and recover s_other
        # via non-negative addition in acc_dtype (0 extra HBM, 0 cancellation).
        p.scatter_(-1, argmax, 0.0)
        p.scatter_(-1, xt_idx, 0.0)
        s_rest = p.sum(dim=-1, dtype=acc_dtype)
        del p

        aligned = x_1 == x_t
        am_s = argmax.squeeze(-1)
        xt_is_max = x_t == am_s
        x1_is_max = x_1 == am_s
        s_other = torch.where(xt_is_max, s_rest, s_rest + p_xt)

        # log(p_max) without cancellation near p_max -> 1 or p_max -> 0.
        dom = s_other < 0.5
        safe_s = torch.where(dom, s_other, 0.0)
        safe_pm = torch.where(dom, 1.0, p_max)
        log_p_max = torch.where(dom, torch.log1p(-safe_s), torch.log(safe_pm))

        # Aligned: p_xt - 1 = -s_other when x_t == argmax, else p_xt - 1.
        al_val = torch.where(xt_is_max, -s_other, p_xt - 1.0)

        # Unaligned x_1 == argmax & x_t != argmax:
        # p_xt + log(1 - s_other) = -s_rest + (log1p(-s_other) + s_other) <= 0 always.
        tail_thresh = 1e-3 if acc_dtype == torch.float64 else 1e-2
        small_s = s_other < tail_thresh
        s_t = torch.where(small_s, s_other, 0.0)
        tail_log = torch.where(
            small_s,
            -(s_t * s_t) * (0.5 + s_t * (1.0 / 3.0 + s_t * (0.25 + 0.2 * s_t))),
            log_p_max + s_other,
        )
        un_x1_max = -s_rest + tail_log
        un_other = p_xt + (dz_x1 + log_p_max)
        un_val = torch.where(x1_is_max & (~xt_is_max), un_x1_max, un_other)

        bracket = torch.where(aligned, al_val, un_val)
        bracket = torch.where(an_s, float("nan"), bracket)

        ctx.save_for_backward(
            logits,
            x_1,
            x_t,
            aligned,
            xt_is_max,
            x1_is_max,
            p_xt,
            p_x1,
            s_other,
            s_rest,
            an_s,
        )
        ctx.acc_dtype = acc_dtype
        return bracket

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, None, None, None]:
        grad_out = grad_outputs[0]
        (
            logits,
            x_1,
            x_t,
            aligned,
            xt_is_max,
            x1_is_max,
            p_xt,
            p_x1,
            s_other,
            s_rest,
            an_s,
        ) = ctx.saved_tensors
        acc_dtype: torch.dtype = ctx.acc_dtype

        # Higher-order AD (create_graph=True) or batched VJP (legacy _vmap_internals /
        # functorch): recompute live pure bracket so gradgradcheck & vectorized jacobian work.
        need_live = (
            torch.is_grad_enabled()
            or torch._C._are_functorch_transforms_active()
            or torch._C._dispatch_keys(grad_out).has("Batched")
        )
        if need_live:
            with torch.enable_grad():
                logits_in = (
                    logits
                    if logits.requires_grad
                    else logits.detach().requires_grad_(True)
                )
                live_b = _kl_bracket_pure(logits_in, x_1, x_t, acc_dtype)
                (grad_logits,) = torch.autograd.grad(
                    live_b,
                    (logits_in,),
                    grad_outputs=(grad_out.to(dtype=acc_dtype),),
                    create_graph=torch.is_grad_enabled(),
                )
            return grad_logits.to(dtype=logits.dtype), None, None, None

        x1_idx = x_1.unsqueeze(-1)
        xt_idx = x_t.unsqueeze(-1)
        g = grad_out if grad_out.dtype == acc_dtype else grad_out.to(dtype=acc_dtype)
        # Recompute single fused softmax (promote to acc_dtype for float16 or
        # float64 accumulation so exp(-20) tails do not underflow fp16's 6e-8 floor
        # or lose precision against float64 rates; native dtype for bf16/fp32/fp64
        # with matching accumulation to preserve 1x HBM and peak throughput).
        p_dtype = (
            acc_dtype
            if (logits.dtype == torch.float16 or acc_dtype == torch.float64)
            else logits.dtype
        )
        p = F.softmax(logits, dim=-1, dtype=p_dtype)
        unaligned_f = (~aligned).to(dtype=acc_dtype)
        scale = -(p_xt + unaligned_f) * g
        p.mul_(
            (scale if p_dtype == acc_dtype else scale.to(dtype=p_dtype)).unsqueeze(-1)
        )

        # Exact cancellation-free closed forms at k = x_t and k = x_1 without any
        # full-vocab sum pass (also avoids dumping V-term bf16 rounding onto argmax):
        # - aligned at x_t: g * p_xt * s_other (when x_t == argmax) or g * p_xt * (1 - p_xt)
        # - unaligned at x_t: -g * p_xt^2 (exact even when x_t == argmax)
        # - unaligned at x_1: g * (s_rest + p_xt * s_other) when x_1 == argmax,
        #   else g * (1 - (1 + p_xt) * p_x1)
        al_xt = (g * p_xt) * torch.where(xt_is_max, s_other, 1.0 - p_xt)
        val_xt = torch.where(aligned, al_xt, -g * (p_xt * p_xt))
        p.scatter_(
            -1,
            xt_idx,
            (val_xt if p_dtype == acc_dtype else val_xt.to(dtype=p_dtype)).unsqueeze(
                -1
            ),
        )

        val_x1 = torch.where(
            x1_is_max,
            g * (s_rest + p_xt * s_other),
            g * (1.0 - (1.0 + p_xt) * p_x1),
        )
        cur_x1 = p.gather(-1, x1_idx).squeeze(-1)
        val_x1_p = val_x1 if p_dtype == acc_dtype else val_x1.to(dtype=p_dtype)
        p.scatter_(
            -1,
            x1_idx,
            torch.where(aligned, cur_x1, val_x1_p).unsqueeze(-1),
        )

        # Propagate NaN to every logit on non-finite rows (0 where the row's upstream
        # gradient is 0) in one in-place pass on private scratch p, instead of two
        # full-vocabulary masked_fill_ passes (no extra full-vocabulary buffer).
        # Build the row fill in p.dtype from a host-converted NaN scalar (as masked_fill_
        # does): a device-side float32 -> bfloat16 cast turns NaN into 0x7FFF, not 0x7FC0.
        row_fill = torch.full_like(g, float("nan"), dtype=p.dtype).masked_fill_(
            g == 0, 0.0
        )
        if torch.autograd.forward_ad.unpack_dual(grad_out).tangent is not None:
            # PyTorch forward-AD does not implement where_out when grad_out is a dual tensor.
            p = torch.where(an_s.unsqueeze(-1), row_fill.unsqueeze(-1), p)
        else:
            torch.where(an_s.unsqueeze(-1), row_fill.unsqueeze(-1), p, out=p)
        return p.to(dtype=logits.dtype), None, None, None


class _ZeroSafeNanPropagateFn(torch.autograd.Function):
    """Propagate NaN to logits on invalid rows only when upstream grad_out != 0."""

    generate_vmap_rule = True

    @staticmethod
    def forward(out: Tensor, logits_acc: Tensor, an_s: Tensor) -> Tensor:
        return out

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, logits_acc, an_s = inputs
        ctx.save_for_backward(an_s)
        ctx.vocab_size = logits_acc.shape[-1]
        ctx.logits_dtype = logits_acc.dtype

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
        return _zero_safe_nan_propagate_backward(ctx, grad_outputs[0])


class _ZeroSafeNanPropagateJvpFn(_ZeroSafeNanPropagateFn):
    """Eager/functorch variant supporting forward-mode AD (Dynamo rejects custom jvp)."""

    @staticmethod
    def forward(out: Tensor, logits_acc: Tensor, an_s: Tensor) -> Tensor:
        # Return a non-view tensor of shape (B, ...) (not vocab size) so forward-AD
        # dual_level() does not require jvp to return a view of grad_out.
        return out.clone()

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        _, logits_acc, an_s = inputs
        ctx.save_for_backward(an_s)
        ctx.save_for_forward(an_s)
        ctx.vocab_size = logits_acc.shape[-1]
        ctx.logits_dtype = logits_acc.dtype

    @staticmethod
    def jvp(  # type: ignore[override]
        ctx: Any,
        grad_out: Optional[Tensor],
        grad_logits: Optional[Tensor],
        _grad_an: Any,
    ) -> Tensor:
        (an_s,) = ctx.saved_tensors
        base = (
            grad_out
            if grad_out is not None
            else an_s.new_zeros(an_s.shape, dtype=ctx.logits_dtype)
        )
        # Never multiply grad_logits by NaN in the inactive branch of torch.where:
        # differentiating the unpacked tangent w.r.t. the input tangent d would
        # otherwise backpropagate 0.0 * NaN = NaN on valid rows.
        return torch.where(an_s, base.new_full((), float("nan")), base)


class _ZeroSafeNanPropagateTraceFn(_ZeroSafeNanPropagateJvpFn):
    """``make_fx`` variant keeping ``logits_acc`` live in forward and isolated in backward."""

    @staticmethod
    def forward(out: Tensor, logits_acc: Tensor, an_s: Tensor) -> Tensor:
        nan_scale = torch.where(
            an_s, torch.full_like(out, float("nan")), torch.zeros_like(out)
        )
        return out + nan_scale * torch.where(an_s, logits_acc.sum(dim=-1), 0.0)


def _zero_safe_nan_propagate_backward(
    ctx: Any, grad_out: Tensor
) -> tuple[Tensor, Tensor, None]:
    (an_s,) = ctx.saved_tensors
    bad_active = (an_s & (grad_out != 0)).unsqueeze(-1)
    base = (
        grad_out.unsqueeze(-1)
        .expand((*grad_out.shape, ctx.vocab_size))
        .to(dtype=ctx.logits_dtype)
    )
    grad_logits = torch.where(
        bad_active,
        torch.full_like(base, float("nan")),
        torch.zeros_like(base),
    )
    return grad_out, grad_logits, None


class _ZeroSafeNanPropagateLegacyFn(torch.autograd.Function):
    """Ctx-style variant of _ZeroSafeNanPropagateFn for PyTorch 2.2-2.3 torch.compile."""

    @staticmethod
    def forward(ctx: Any, out: Tensor, logits_acc: Tensor, an_s: Tensor) -> Tensor:
        ctx.save_for_backward(an_s)
        ctx.vocab_size = logits_acc.shape[-1]
        ctx.logits_dtype = logits_acc.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, Tensor, None]:
        return _zero_safe_nan_propagate_backward(ctx, grad_outputs[0])


class _ZeroSafeRateMulFn(torch.autograd.Function):
    """Evaluate (-d_kappa / denom) * bracket without 0 * NaN/inf leaks on unselected rows.

    Selected rows (``grad_out != 0``) propagate exact analytic derivatives
    (including ``NaN`` / ``+-inf`` on singular or invalid rows), and finite
    operands preserve exact higher-order derivatives at ``grad_out == 0``.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(d_kappa: Tensor, denom: Tensor, bracket: Tensor) -> Tensor:
        return (-d_kappa / denom) * bracket

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        d_kappa, denom, bracket = inputs
        ctx.save_for_backward(d_kappa, denom, bracket)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        return _zero_safe_rate_mul_backward(ctx, grad_outputs[0], ctx.needs_input_grad)


class _ZeroSafeRateMulJvpFn(_ZeroSafeRateMulFn):
    """Eager/functorch variant supporting forward-mode AD (Dynamo rejects custom jvp)."""

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        d_kappa, denom, bracket = inputs
        ctx.save_for_backward(d_kappa, denom, bracket)
        ctx.save_for_forward(d_kappa, denom, bracket)

    @staticmethod
    def jvp(  # type: ignore[override]
        ctx: Any,
        d_dk: Optional[Tensor],
        d_den: Optional[Tensor],
        d_br: Optional[Tensor],
    ) -> Tensor:
        d_kappa, denom, bracket = ctx.saved_tensors
        inv_den = 1.0 / denom
        rate = -d_kappa * inv_den
        zero_o = (rate * bracket).new_zeros(())
        # Compute d_rate before multiplying by bracket so concave schedules
        # (d_dk < 0) with bracket == -inf do not form (-inf) + (+inf) = NaN.
        d_rate = torch.zeros_like(rate)
        if d_dk is not None:
            d_rate = d_rate + torch.where(
                (d_dk == 0) & torch.isinf(inv_den), zero_o, -d_dk * inv_den
            )
        if d_den is not None:
            p_r_den = -rate * inv_den
            d_rate = d_rate + torch.where(
                (d_den == 0) & torch.isinf(p_r_den), zero_o, p_r_den * d_den
            )
        out = torch.where(
            (d_rate == 0) & torch.isinf(bracket), zero_o, d_rate * bracket
        )
        if d_br is not None:
            out = out + torch.where(
                (d_br == 0) & torch.isinf(rate), zero_o, rate * d_br
            )
        return out


def _zero_safe_rate_mul_backward(
    ctx: Any, grad_out: Tensor, needs_input_grad: tuple[bool, ...]
) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    d_kappa, denom, bracket = ctx.saved_tensors
    need_dk, need_den, need_br = needs_input_grad
    z_out = grad_out == 0
    den_s = torch.where(
        z_out & ((denom == 0) | (~torch.isfinite(denom))),
        1.0,
        denom,
    )
    inv_den = 1.0 / den_s
    dk_s = (
        torch.where(z_out & (~torch.isfinite(d_kappa)), 0.0, d_kappa)
        if (need_den or need_br)
        else None
    )
    br_s = (
        torch.where(z_out & (~torch.isfinite(bracket)), 0.0, bracket)
        if (need_dk or need_den)
        else None
    )
    grad_dk: Optional[Tensor] = None
    if need_dk and br_s is not None:
        term_dk = -br_s * inv_den
        grad_dk = grad_out * torch.where(
            z_out & (~torch.isfinite(term_dk)), 0.0, term_dk
        )
    grad_den: Optional[Tensor] = None
    if need_den and dk_s is not None and br_s is not None:
        term_den = (dk_s * inv_den) * (br_s * inv_den)
        grad_den = grad_out * torch.where(
            z_out & (~torch.isfinite(term_den)), 0.0, term_den
        )
    grad_br: Optional[Tensor] = None
    if need_br and dk_s is not None:
        term_br = -dk_s / den_s
        grad_br = grad_out * torch.where(
            z_out & (~torch.isfinite(term_br)), 0.0, term_br
        )
    return grad_dk, grad_den, grad_br


class _ZeroSafeRateMulLegacyFn(torch.autograd.Function):
    """Ctx-style variant of _ZeroSafeRateMulFn for PyTorch 2.2-2.3 torch.compile."""

    @staticmethod
    def forward(ctx: Any, d_kappa: Tensor, denom: Tensor, bracket: Tensor) -> Tensor:
        ctx.save_for_backward(d_kappa, denom, bracket)
        return (-d_kappa / denom) * bracket

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor
    ) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        # Dynamo 2.2-2.3 cannot unpack ``ctx.needs_input_grad`` in a compiled
        # backward, so this compile-only variant computes all three gradients.
        return _zero_safe_rate_mul_backward(ctx, grad_outputs[0], (True, True, True))


class _ZeroSafeScaleMulFn(torch.autograd.Function):
    """Fast 2-input ``rate * bracket`` isolating unselected singular rows when ``rate`` needs no grad."""

    generate_vmap_rule = True

    @staticmethod
    def forward(rate: Tensor, bracket: Tensor) -> Tensor:
        return rate * bracket

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        rate, _ = inputs
        ctx.save_for_backward(rate)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[None, Tensor]:
        (rate,) = ctx.saved_tensors
        grad_out = grad_outputs[0]
        z_out = grad_out == 0
        non_fin = (rate - rate) != 0.0
        safe_rate = torch.where(z_out & non_fin, 0.0, rate)
        return None, grad_out * safe_rate


def _jump_rate_parts(
    path: MixtureDiscreteProbPath,
    t: Tensor,
    acc_dtype: torch.dtype,
    rate_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Return ``(d_kappa_t, one_minus_kappa_t)`` in ``rate_dtype`` for non-unit-slope schedulers.

    Evaluates concrete ``PolynomialConvexScheduler(n != 1)`` directly in
    ``rate_dtype`` (``float64`` on CPU/CUDA, ``float32`` on MPS) using monotonic
    ``-expm1(n * log(t))`` near ``t = 1``. Custom ``ConvexScheduler`` subclasses
    receive ``t.to(dtype=acc_dtype)`` so ``float32`` layers and buffers keep
    their expected input dtype, and their outputs are promoted to ``rate_dtype``.
    """
    sched = path.scheduler
    if type(sched) is PolynomialConvexScheduler:
        n = float(sched.n)
        t_w = t.to(dtype=rate_dtype)
        # Evaluate on a sanitized copy of t (non-finite rows -> 0.5), then put NaN
        # (with a gradient path to t) back on those rows only, so unselected
        # non-finite rows send exact zero gradients to their siblings.
        t_det = t_w.detach()
        t_fin = (t_det - t_det) == 0.0
        zero_w = t_w.new_zeros(())
        one_w = t_w.new_ones(())
        t_c = torch.where(t_fin, t_w, t_w.new_full((), 0.5))
        t_pos = t_c > 0.0
        safe_t = torch.where(t_pos, t_c, one_w)
        log_k = n * torch.log(safe_t)
        near_one = t_pos & (log_k >= -0.7)
        safe_expm1_arg = torch.where(near_one, log_k, zero_w)
        t_zero = t_c == 0.0
        safe_pow_base = torch.where(near_one | t_zero, one_w, t_c)
        # Guard safe_expm1_arg == 0.0 so t == 1.0 yields IEEE +0.0 (not -0.0
        # from unary -expm1(+0.0)), keeping imperfect-logit loss at +inf under
        # both eager execution and Inductor, while keeping a strictly monotonic
        # single-sign derivative w.r.t. t (avoiding (+inf)+(-inf)=NaN in backward
        # when bracket == -inf).
        expm1_one_minus = torch.where(
            safe_expm1_arg == 0.0,
            zero_w,
            -torch.expm1(safe_expm1_arg),
        )
        pow_one_minus = torch.where(
            t_zero,
            1.0 + 0.0 * t_c,
            1.0 - torch.pow(safe_pow_base, n),
        )
        nan_t = t_w + float("nan")
        one_minus_k = torch.where(
            t_fin, torch.where(near_one, expm1_one_minus, pow_one_minus), nan_t
        )
        d_kappa = torch.where(t_fin, sched(t_c).d_alpha_t.to(dtype=rate_dtype), nan_t)
        return d_kappa, one_minus_k

    scheduler_output = sched(t.to(dtype=acc_dtype))
    d_kappa = scheduler_output.d_alpha_t.to(dtype=rate_dtype)
    one_minus_k = scheduler_output.sigma_t.to(dtype=rate_dtype)
    return d_kappa, one_minus_k


class MixturePathGeneralizedKL(_Loss):
    r"""A generalized KL loss for discrete flow matching.

    Given a :class:`~flow_matching.path.MixtureDiscreteProbPath`, evaluates

    .. math::
        \ell_i(x_1, x_t, t) = -\frac{\dot{\kappa}_t}{1 - \kappa_t}
        \left[
            p_{1|t}(x_t^i \mid x_t) - \delta_{x_1^i}(x_t^i)
            + (1 - \delta_{x_1^i}(x_t^i)) \log p_{1|t}(x_1^i \mid x_t)
        \right].

    In eager mode, evaluates the bracket via a single ``softmax`` pass (native
    dtype for ``bfloat16``/``float32``/``float64`` with matching accumulation,
    promoted to ``float32`` for ``float16`` to avoid subnormal underflow and to
    ``float64`` when ``t`` is ``float64``) with zero full-vocabulary buffers
    saved for backward and exact tail summation in ``float32``/``float64`` (avoiding catastrophic cancellation and
    negative KL values near :math:`p_{1|t} \to 1` and gradient underflow near
    :math:`p_{1|t} \to 0`). With ``float64`` ``t``, the softmax runs in
    ``float64`` (about 4x the logits bytes at peak for ``float32`` logits and
    8x for ``bfloat16`` logits); pass ``float32`` ``t`` to keep the
    native-dtype pass. Under ``torch.compile``, ``torch.export``,
    ``torch.jit.trace``, ``make_fx``, functorch transforms, or forward-mode AD,
    evaluates the equivalent ``arange``-masked pure tensor formulation.

    Note:
        Unselected singular-endpoint and all-``-inf`` rows are isolated from
        shared parameter and time gradients in eager mode, joint ``make_fx`` /
        ``aot_function`` capture, and under ``torch.compile(..., fullgraph=True)``
        on PyTorch ``>= 2.2``. Forward-only graph capture (``make_fx``,
        ``torch.jit.trace``, ``torch.export``) preserves removable masked
        hazards (``0 / 0``, ``0 * (-inf)``, ``inf * 0``), while unmasked
        singularities follow plain ATen backward rules (an unselected
        all-``-inf`` logit row then gives ``NaN`` shared gradients). ``make_fx``
        and ``aot_function`` graphs are not bitwise equal to eager calls, and
        run unfused with grad they need about 5x-6x (``float32``) or 10x-11x
        (``bfloat16``, ``float16``) the logits bytes.

    Args:
        path (MixtureDiscreteProbPath): Probability path (x-prediction training).
        reduction (str, optional): Reduction to apply to the output: ``'none'`` |
            ``'mean'`` | ``'sum'``. Defaults to ``'mean'``.
    """

    def __init__(self, path: MixtureDiscreteProbPath, reduction: str = "mean") -> None:
        super().__init__(None, None, reduction)
        self.path = path

    def extra_repr(self) -> str:
        """Return a concise parameter summary for ``repr(self)``.

        Prints type names (plus ``n`` for ``PolynomialConvexScheduler``) and reads
        the path's attributes statically, so it never runs user ``__repr__`` or
        ``__getattr__`` code and never raises.
        """
        reduction = getattr(self, "reduction", None)
        path = getattr(self, "path", None)
        red = (
            repr(reduction)
            if reduction is None or type(reduction) is str
            else type(reduction).__name__
        )
        if path is None:
            return f"reduction={red}, path=None"
        sched = inspect.getattr_static(path, "scheduler", None)
        sched_repr = "None" if sched is None else type(sched).__name__
        if type(sched) is PolynomialConvexScheduler:
            n = inspect.getattr_static(sched, "n", None)
            if type(n) is float or type(n) is int:
                sched_repr = f"{sched_repr}(n={n!r})"
        return f"reduction={red}, path={type(path).__name__}(scheduler={sched_repr})"

    def forward(self, logits: Tensor, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        r"""Evaluates the generalized KL loss.

        Args:
            logits (Tensor): Posterior prediction logits of shape ``(batch, ..., vocab_size)``.
            x_1 (Tensor): Target discrete data point of shape ``(batch, ...)``.
            x_t (Tensor): Noisy discrete data point at time ``t`` of shape ``(batch, ...)``.
            t (Tensor): Times in :math:`[0, 1]` of shape ``(batch,)``, ``(1,)``, or ``()``.

        Returns:
            Tensor: Generalized KL loss (scalar for ``'mean'`` / ``'sum'``, or
            per-coordinate tensor matching ``x_1.shape`` for ``'none'``),
            returned in at least ``float32`` (``float32`` for ``float16`` /
            ``bfloat16`` inputs, matching :class:`ConditionalFlowMatchingLoss`;
            ``float64`` when ``logits`` or ``t`` is ``float64``) to prevent
            overflow from a final cast back to ``float16`` / ``bfloat16``;
            gradients retain the input dtypes.

        Raises:
            TypeError: If ``logits`` is not a floating-point tensor, if ``x_1`` or
                ``x_t`` is boolean or non-integer, or if ``t`` is boolean or complex.
            ValueError: If ``reduction`` is invalid, ``logits`` has fewer than 2
                dimensions or an empty vocabulary, ``x_1`` / ``x_t`` shapes do not
                match ``logits.shape[:-1]``, or ``t`` does not have shape ``(batch,)``,
                ``(1,)``, or ``()``.
        """
        if self.reduction not in _VALID_REDUCTIONS:
            raise ValueError(
                f"Invalid reduction '{self.reduction}'; expected one of {_VALID_REDUCTIONS}."
            )
        if not logits.dtype.is_floating_point:
            raise TypeError(
                f"logits must be a floating-point tensor, got dtype {logits.dtype}."
            )
        if logits.ndim < 2:
            raise ValueError(
                f"logits must have at least 2 dimensions (batch, ..., vocab), got shape {tuple(logits.shape)}."
            )
        if logits.shape[-1] == 0:
            raise ValueError(
                f"logits vocabulary dimension must be non-empty, got shape {tuple(logits.shape)}."
            )
        for name, tok in (("x_1", x_1), ("x_t", x_t)):
            if (
                tok.dtype == torch.bool
                or tok.dtype.is_floating_point
                or tok.dtype.is_complex
            ):
                raise TypeError(
                    f"{name} must be a non-bool integer tensor, got dtype {tok.dtype}."
                )
        expected_shape = logits.shape[:-1]
        if x_1.shape != expected_shape or x_t.shape != expected_shape:
            raise ValueError(
                f"x_1 shape {tuple(x_1.shape)} and x_t shape {tuple(x_t.shape)} must match "
                f"logits.shape[:-1] {tuple(expected_shape)}."
            )
        if t.dtype == torch.bool or t.dtype.is_complex:
            raise TypeError(
                f"t must be a real floating-point or integer tensor, got dtype {t.dtype}."
            )
        if not (t.ndim == 0 or (t.ndim == 1 and t.shape[0] in (1, logits.shape[0]))):
            raise ValueError(
                f"t must have shape ({logits.shape[0]},), (1,), or (), got shape {tuple(t.shape)}."
            )

        t_dtype = t.dtype if t.dtype.is_floating_point else torch.get_default_dtype()
        out_dtype = _promoted_float_dtype(logits.dtype, t_dtype)
        acc_dtype = (
            torch.float32
            if (out_dtype == torch.float16 or out_dtype == torch.bfloat16)
            else out_dtype
        )

        x_1_long = x_1 if x_1.dtype == torch.long else x_1.to(dtype=torch.long)
        x_t_long = x_t if x_t.dtype == torch.long else x_t.to(dtype=torch.long)
        # Inline check: a separate helper frame can be compiled on its own by Dynamo
        # (for example after Inductor skips a bf16 frame on Turing GPUs) and then
        # erroneously return True during eager execution.
        compiling = (
            _TORCH_IS_COMPILING()
            if _TORCH_IS_COMPILING is not None
            else "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()
        )
        # Checking ``compiling`` first keeps proxy/TLS/functorch probes out of
        # Dynamo (and covers both strict and non-strict torch.export, which
        # report compiling).  Under make_fx capture, route to the out-of-place
        # pure bracket (avoiding inlined scatter_ version errors on logit-grad
        # replay) and the pre-division-masked general rate path.
        proxy_mode = (
            _GET_PROXY_MODE()
            if (not compiling and _GET_PROXY_MODE is not None)
            else None
        )
        in_make_fx = (not compiling) and (
            (proxy_mode is not None and getattr(proxy_mode, "enable_tracing", True))
            or (
                _PRE_DISPATCH_KEY is not None
                and bool(
                    torch._C._dispatch_tls_is_dispatch_key_included(_PRE_DISPATCH_KEY)
                )
                and (
                    _GET_PRE_DISPATCH_MODE is None
                    or _PROXY_MODE_KEY is None
                    or _GET_PRE_DISPATCH_MODE(_PROXY_MODE_KEY) is not None
                )
            )
        )
        in_capture_or_transform = (
            compiling
            or torch.jit.is_tracing()
            or in_make_fx
            or torch._C._are_functorch_transforms_active()
        )
        use_pure = (
            in_capture_or_transform
            or torch.autograd.forward_ad.unpack_dual(logits).tangent is not None
        )
        if use_pure:
            bracket = _kl_bracket_pure(
                logits,
                x_1_long,
                x_t_long,
                acc_dtype,
                compiling=compiling,
                in_make_fx=in_make_fx,
            )
        else:
            bracket = cast(
                Tensor,
                _OnePassSoftmaxKLBracketFn.apply(logits, x_1_long, x_t_long, acc_dtype),
            )

        rate_dtype = torch.float32 if t.device.type == "mps" else torch.float64
        bracket_rate = (
            bracket if bracket.dtype == rate_dtype else bracket.to(dtype=rate_dtype)
        )
        sched = self.path.scheduler
        is_unit_slope = type(sched) is CondOTScheduler or (
            type(sched) is PolynomialConvexScheduler and float(sched.n) == 1.0
        )
        if is_unit_slope:
            one_minus_k = 1.0 - t.to(dtype=rate_dtype)
            d_kappa: Optional[Tensor] = None
        else:
            d_kappa, one_minus_k = _jump_rate_parts(self.path, t, acc_dtype, rate_dtype)

        has_rate_fwd_ad = not compiling and (
            _has_single_level_fwd_ad(one_minus_k, bracket_rate)
            if d_kappa is None
            else _has_single_level_fwd_ad(d_kappa, one_minus_k, bracket_rate)
        )
        rate_needs_grad = (
            torch.is_grad_enabled()
            and (
                one_minus_k.requires_grad
                or (d_kappa is not None and d_kappa.requires_grad)
            )
        ) or has_rate_fwd_ad

        # Take the fast path only in plain eager calls: torch.compile,
        # torch.export, jit.trace, make_fx, and functorch use the general path,
        # which masks before the division so a graph traced with constant t
        # stays finite when replayed with differentiable t at t = 1.
        if not rate_needs_grad and not in_capture_or_transform:
            # Fast path (99%+ of training/eval): compute rate = -d_kappa / (1 - kappa)
            # once at shape (B,) instead of broadcasting (B, L) float64 d_kappa & denom,
            # and skip unused time-gradient kernels in backward.
            denom_exp = unsqueeze_to_match(one_minus_k, bracket_rate)
            br_is_zero = bracket_rate == 0
            zero_out = (denom_exp == 0) & br_is_zero
            if d_kappa is None:
                rate_1d = -1.0 / one_minus_k
            else:
                dk_is_inf = unsqueeze_to_match(torch.isinf(d_kappa), bracket_rate)
                dk_is_zero = unsqueeze_to_match(
                    (d_kappa == 0) & (one_minus_k != 0), bracket_rate
                )
                zero_out = (
                    zero_out
                    | (dk_is_inf & br_is_zero)
                    | (dk_is_zero & torch.isinf(bracket_rate))
                )
                rate_1d = -d_kappa / one_minus_k
            rate_exp = unsqueeze_to_match(rate_1d, bracket_rate)
            safe_rate = torch.where(zero_out, 0.0, rate_exp)
            safe_bracket = torch.where(zero_out, 0.0, bracket_rate)
            if not (torch.is_grad_enabled() and safe_bracket.requires_grad):
                loss_rate = safe_rate * safe_bracket
            else:
                loss_rate = cast(
                    Tensor, _ZeroSafeScaleMulFn.apply(safe_rate, safe_bracket)
                )
            loss_acc = (
                loss_rate if rate_dtype == acc_dtype else loss_rate.to(dtype=acc_dtype)
            )
        else:
            d_kappa_t = torch.ones_like(one_minus_k) if d_kappa is None else d_kappa
            d_kappa_exp = unsqueeze_to_match(d_kappa_t, bracket_rate)
            denom_exp = unsqueeze_to_match(one_minus_k, bracket_rate)
            # Mask exact 0 / 0 (t = 1 aligned point mass) and 0 * (-inf) (zero jump
            # rate with -inf target logit) before arithmetic so values and gradients
            # stay finite while preserving NaN propagation on NaN logits.
            zero_over_zero = (denom_exp == 0) & (bracket_rate == 0)
            inf_rate_zero = torch.isinf(d_kappa_exp) & (bracket_rate == 0)
            zero_rate_inf = (
                (d_kappa_exp == 0) & (denom_exp != 0) & torch.isinf(bracket_rate)
            )
            zero_out = zero_over_zero | inf_rate_zero | zero_rate_inf
            safe_denom = torch.where(zero_over_zero, 1.0, denom_exp)
            safe_d_kappa = torch.where(inf_rate_zero, 0.0, d_kappa_exp)
            safe_bracket = torch.where(zero_out, 0.0, bracket_rate)
            needs_rate_fn = (
                torch.is_grad_enabled()
                and (
                    safe_d_kappa.requires_grad
                    or safe_denom.requires_grad
                    or safe_bracket.requires_grad
                )
            ) or has_rate_fwd_ad
            if (
                not needs_rate_fn
                or torch.jit.is_tracing()
                or (compiling and _TORCH_MM < (2, 2))
            ):
                loss_rate = (-safe_d_kappa / safe_denom) * safe_bracket
            else:
                d_k_b, den_b, br_b = torch.broadcast_tensors(
                    safe_d_kappa, safe_denom, safe_bracket
                )
                fn_rate = (
                    _ZeroSafeRateMulLegacyFn
                    if (compiling and _TORCH_MM < (2, 4))
                    else (_ZeroSafeRateMulFn if compiling else _ZeroSafeRateMulJvpFn)
                )
                loss_rate = cast(Tensor, fn_rate.apply(d_k_b, den_b, br_b))
            loss_acc = (
                loss_rate if rate_dtype == acc_dtype else loss_rate.to(dtype=acc_dtype)
            )

        # Return in acc_dtype (>= float32, preserving float64, matching
        # ConditionalFlowMatchingLoss) to prevent overflow from a final cast back
        # to float16/bfloat16; autograd gradients still retain the input dtypes.
        if self.reduction == "mean":
            return torch.mean(loss_acc)
        if self.reduction == "sum":
            return torch.sum(loss_acc)
        return loss_acc
