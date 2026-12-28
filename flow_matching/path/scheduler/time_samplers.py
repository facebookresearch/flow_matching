# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
import types
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from flow_matching.path.scheduler.scheduler import (
    CondOTScheduler,
    CosineScheduler,
    LinearVPScheduler,
    PolynomialConvexScheduler,
    Scheduler,
    VPScheduler,
)
from flow_matching.utils.manifolds.manifold import _is_compiling

ShapeLike = Union[int, Sequence[int]]


def _is_finite_real(val: float) -> bool:
    """IEEE finiteness check that traces cleanly under torch.compile(..., dynamic=True)."""
    return val == val and abs(val) < float("inf")


def _normalize_shape(shape: ShapeLike) -> Tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        if shape < 0:
            raise ValueError(f"shape dimensions must be non-negative, got {shape}.")
        return (shape,)
    if isinstance(shape, Sequence) and not isinstance(
        shape, (str, bytes, bytearray, memoryview)
    ):
        dims = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TypeError(
                    f"shape dimensions must be ints, got {type(dim).__name__}."
                )
            if dim < 0:
                raise ValueError(f"shape dimensions must be non-negative, got {shape}.")
            dims.append(dim)
        return tuple(dims)
    raise TypeError(
        f"shape must be an int or a sequence of ints, got {type(shape).__name__}."
    )


def _validate_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {value}.") from exc
    if not _is_finite_real(out):
        raise ValueError(f"{name} must be finite, got {value}.")
    return out


def _validate_num_steps(num_steps: Any) -> int:
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError(f"num_steps must be an int, got {type(num_steps).__name__}.")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    return num_steps


def _resolve_float_dtype(dtype: Optional[torch.dtype]) -> torch.dtype:
    out_dtype = torch.get_default_dtype() if dtype is None else dtype
    if (
        out_dtype == torch.float32
        or out_dtype == torch.float64
        or out_dtype == torch.float16
        or out_dtype == torch.bfloat16
    ):
        return out_dtype
    if not isinstance(out_dtype, torch.dtype) or not out_dtype.is_floating_point:
        raise TypeError(
            f"dtype must be a floating-point torch.dtype, got {out_dtype!r}."
        )
    raise ValueError(
        f"Unsupported floating-point dtype {out_dtype}; supported dtypes are "
        "float16, bfloat16, float32, and float64."
    )


def _round_py_float_to_dtype(value: float, dtype: torch.dtype) -> float:
    """Pure-Python IEEE round-to-nearest-even matching PyTorch casts (Dynamo-safe on PyTorch 2.1+)."""
    if dtype == torch.float64 or value == 0.0 or not _is_finite_real(value):
        return float(value)
    if dtype == torch.float16:
        prec, emin = 11, -14
    elif dtype == torch.bfloat16:
        prec, emin = 8, -126
    elif dtype == torch.float32:
        prec, emin = 24, -126
    else:
        return float(value)
    abs_val = abs(value)
    _, exp = math.frexp(abs_val)
    shift = (prec - exp) if (exp - 1 >= emin) else (prec - 1 - emin)
    rounded = math.ldexp(float(round(math.ldexp(abs_val, shift))), -shift)
    return math.copysign(rounded, value)


def _round_up_to_dtype(value: float, dtype: torch.dtype) -> float:
    """Return the smallest representable ``dtype`` value ``>= value``."""
    v = _round_py_float_to_dtype(value, dtype)
    if v >= value or dtype == torch.float64 or not _is_finite_real(v):
        return v
    if dtype == torch.float16:
        prec, emin = 11, -14
    elif dtype == torch.bfloat16:
        prec, emin = 8, -126
    elif dtype == torch.float32:
        prec, emin = 24, -126
    else:
        return v
    _, exp = math.frexp(abs(v)) if v != 0.0 else (0.0, emin)
    ulp = math.ldexp(1.0, max(exp - prec, emin - prec + 1))
    return _round_py_float_to_dtype(v + ulp, dtype)


def _round_down_to_dtype(value: float, dtype: torch.dtype) -> float:
    """Return the largest representable ``dtype`` value ``<= value``."""
    v = _round_py_float_to_dtype(value, dtype)
    if v <= value or dtype == torch.float64 or not _is_finite_real(v):
        return v
    if dtype == torch.float16:
        prec, emin = 11, -14
    elif dtype == torch.bfloat16:
        prec, emin = 8, -126
    elif dtype == torch.float32:
        prec, emin = 24, -126
    else:
        return v
    _, exp = math.frexp(abs(v)) if v != 0.0 else (0.0, emin)
    ulp = math.ldexp(1.0, max(exp - prec - 1, emin - prec + 1))
    cand = _round_py_float_to_dtype(v - ulp, dtype)
    if cand == v:
        cand = _round_py_float_to_dtype(v - 2.0 * ulp, dtype)
    return cand


def _representable_open_unit_bounds(
    eps: float, out_dtype: torch.dtype
) -> Tuple[float, float]:
    """Return exact representable ``out_dtype`` clamp bounds strictly inside ``(0, 1)`` and within ``[eps, 1 - eps]``."""
    if out_dtype == torch.float16:
        min_pos, max_lt_one = 2.0**-24, 1.0 - 2.0**-11
    elif out_dtype == torch.bfloat16:
        min_pos, max_lt_one = 2.0**-133, 1.0 - 2.0**-8
    elif out_dtype == torch.float32:
        min_pos, max_lt_one = 2.0**-149, 1.0 - 2.0**-24
    elif out_dtype == torch.float64:
        min_pos, max_lt_one = 2.0**-1074, 1.0 - 2.0**-53
    else:
        min_pos = float(torch.finfo(out_dtype).tiny)
        max_lt_one = 1.0 - float(torch.finfo(out_dtype).eps)
    lo = max(_round_up_to_dtype(eps, out_dtype), min_pos)
    hi = min(_round_down_to_dtype(1.0 - eps, out_dtype), max_lt_one)
    return lo, hi


def _clamp_open_unit_interval(t: Tensor, eps: float, out_dtype: torch.dtype) -> Tensor:
    t_out = t.to(dtype=out_dtype) if t.dtype != out_dtype else t
    if eps > 0.0:
        lo, hi = _representable_open_unit_bounds(eps, out_dtype)
        t_out = t_out.clamp(min=lo, max=hi)
    return t_out


def _validate_strictly_increasing_py(
    values: Sequence[float],
    out_dtype: torch.dtype,
    name: str,
    *,
    require_positive_start: bool = False,
    ulp_margin: float = 16.0,
) -> None:
    prev_hi: Optional[float] = None
    eps64 = float(torch.finfo(torch.float64).eps)
    for idx, raw in enumerate(values):
        v = _round_py_float_to_dtype(raw, out_dtype)
        if not _is_finite_real(v):
            raise ValueError(f"{name} produced non-finite grid point in {out_dtype}.")
        tol = ulp_margin * eps64 * max(abs(raw), 2.0**-1074)
        v_lo = _round_py_float_to_dtype(raw - tol, out_dtype)
        v_hi = _round_py_float_to_dtype(raw + tol, out_dtype)
        # Older PyTorch backends (2.1-2.5) double-round float64 -> float32 -> bf16/fp16;
        # include the double-rounded enclosure so grids stay strictly increasing on all versions!
        if out_dtype in (torch.bfloat16, torch.float16):
            v_lo = min(
                v_lo,
                _round_py_float_to_dtype(
                    _round_py_float_to_dtype(raw - tol, torch.float32), out_dtype
                ),
            )
            v_hi = max(
                v_hi,
                _round_py_float_to_dtype(
                    _round_py_float_to_dtype(raw + tol, torch.float32), out_dtype
                ),
            )
        if require_positive_start and idx == 0 and not (v_lo > 0.0):
            raise ValueError(
                f"{name} first grid point underflowed to 0.0 in {out_dtype} "
                "(must stay strictly positive on (0, 1]). "
                "Use higher precision (e.g. float32/float64) or smaller sigma_max."
            )
        if prev_hi is not None and not (v_lo > prev_hi):
            raise ValueError(
                f"{name} is not strictly increasing in {out_dtype} "
                f"(duplicate or collapsed grid points at num_steps={len(values) - 1}). "
                "Use higher precision (e.g. float32/float64), wider bounds, or fewer steps."
            )
        prev_hi = v_hi


def _validate_grid_single_sync(
    grid: Tensor,
    out_dtype: torch.dtype,
    name: str,
    context: str,
    *,
    require_positive_start: bool = False,
    t_raw: Optional[Tensor] = None,
    expected_raw_shape: Optional[Tuple[int, ...]] = None,
) -> None:
    """Validate finiteness, range, positivity, and strict increase with ONE device sync."""
    if t_raw is not None and expected_raw_shape is not None:
        if tuple(t_raw.shape) != expected_raw_shape:
            raise ValueError(
                f"scheduler.snr_inverse must return shape {expected_raw_shape}, got {tuple(t_raw.shape)}."
            )
    if _is_compiling():
        return
    raw_ref = grid if t_raw is None else t_raw
    checks = torch.stack(
        (
            torch.isfinite(raw_ref).all(),
            ((raw_ref >= 0.0) & (raw_ref <= 1.0)).all(),
            (
                (grid[0] > 0.0)
                if require_positive_start
                else torch.ones((), dtype=torch.bool, device=grid.device)
            ),
            (grid[1:] > grid[:-1]).all(),
        )
    )
    finite_ok, range_ok, pos_ok, inc_ok = checks.cpu().tolist()
    if not finite_ok:
        raise ValueError(
            f"scheduler.snr_inverse produced non-finite times for {context}."
        )
    if not range_ok:
        raise ValueError(
            f"scheduler.snr_inverse produced times outside [0, 1] for {context}."
        )
    if not pos_ok:
        raise ValueError(
            f"{name} first grid point underflowed to 0.0 in {out_dtype} "
            "(must stay strictly positive on (0, 1]). "
            "Use higher precision (e.g. float32/float64) or smaller sigma_max."
        )
    if not inc_ok:
        raise ValueError(
            f"{name} is not strictly increasing in {out_dtype} "
            f"(duplicate or collapsed grid points at num_steps={grid.shape[0] - 1}). "
            "Use higher precision (e.g. float32/float64), wider bounds, or fewer steps."
        )


def _py_softplus(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _py_sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


_TORCH_MAJOR_MINOR = tuple(
    int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
)


def _is_bound_class_method(obj: object, attr: str, cls_fn: object) -> bool:
    """Check whether ``getattr(obj, attr)`` is the unmodified bound class method.

    Uses ``type(fn) is types.MethodType`` instead of ``__dict__`` or ``hasattr``
    so TorchDynamo traces cleanly on PyTorch 2.7+.
    """
    fn = getattr(obj, attr)
    return type(fn) is types.MethodType and fn.__func__ is cls_fn and fn.__self__ is obj


def _has_instance_inverse_override(sched: Scheduler) -> bool:
    """Return True if a built-in scheduler instance overrides ``snr_inverse`` or ``kappa_inverse``."""
    # PyTorch 2.1-2.6 TorchDynamo cannot reflect on bound methods; detect
    # instance overrides eagerly on all versions and under compile on 2.7+.
    if _is_compiling() and _TORCH_MAJOR_MINOR < (2, 7):
        return False
    cls = sched.__class__
    if not _is_bound_class_method(sched, "snr_inverse", cls.snr_inverse):
        return True
    cls_kappa = getattr(cls, "kappa_inverse", None)
    if cls_kappa is not None and not _is_bound_class_method(
        sched, "kappa_inverse", cls_kappa
    ):
        return True
    return False


# Below this max(beta_min, beta_max) (the smallest normal float64), VP log-SNR
# inverses form T / s in log space so subnormal T and CUDA Inductor 1/s never fail.
_VP_LOG_SPACE_MAX_BETA = 2.0**-1022


def _builtin_logsnr_inverse_py(sched: Scheduler, logsnr: float) -> Optional[float]:
    """Pure-Python overflow/underflow-free log-SNR inverse for built-in schedulers."""
    if _has_instance_inverse_override(sched):
        return None
    cls = sched.__class__
    if cls is CondOTScheduler:
        return _py_sigmoid(0.5 * logsnr)
    if (
        isinstance(sched, PolynomialConvexScheduler)
        and cls is PolynomialConvexScheduler
    ):
        return math.exp(-_py_softplus(-0.5 * logsnr) / sched.n)
    if cls is CosineScheduler:
        # Only clamp the upper side (+700) to avoid exp overflow; negative values
        # down to -744 remain representable in float64 (avoiding 148x error at -1410).
        half = min(700.0, 0.5 * logsnr)
        return (2.0 / math.pi) * math.atan(math.exp(half))
    if cls is LinearVPScheduler:
        return math.exp(-0.5 * _py_softplus(-logsnr))
    if isinstance(sched, VPScheduler) and cls is VPScheduler:
        b = sched.beta_min
        B = sched.beta_max
        # Scale by s = max(b, B) so b^2 never overflows (e.g. b = B = 1e155) or
        # underflows (e.g. b = B = 1e-200) in float64!
        s = max(b, B)
        if s == 0.0:
            return math.nan
        if s < _VP_LOG_SPACE_MAX_BETA:
            # T = softplus(-logsnr) <= s is subnormal or underflows here, so form
            # T / s = exp(-logsnr - log(s)) directly (softplus(-x) == exp(-x) to
            # < 1e-260 relative error for x >= 600, and t(0) needs logsnr > 708).
            if logsnr < 600.0:
                return math.nan
            T_s = math.exp(-logsnr - math.log(s))
        else:
            T_s = _py_softplus(-logsnr) / s
        if T_s == 0.0:
            return 1.0
        b_s = b / s
        d_s = (B - b) / s
        disc = b_s * b_s + 2.0 * d_s * T_s
        if disc < 0.0:
            return math.nan
        # Cancellation-free rationalized quadratic root (works identically as B -> b):
        # q = (-b + sqrt(b^2 + 2(B-b)T)) / (B-b) == 2(T/s) / (b/s + sqrt((b/s)^2 + 2((B-b)/s)(T/s))).
        denom = b_s + math.sqrt(disc)
        if denom == 0.0:
            return math.nan
        return 1.0 - (2.0 * T_s) / denom
    return None


def _eval_logsnr_tensor(sched: Scheduler, logsnrs: Tensor) -> Tensor:
    """Evaluate ``scheduler.snr_inverse(exp(0.5 * logsnrs))`` stably in log-SNR space."""
    if _has_instance_inverse_override(sched):
        return sched.snr_inverse(torch.exp(0.5 * logsnrs))
    cls = sched.__class__
    zeros = torch.zeros_like(logsnrs)
    if cls is CondOTScheduler:
        return torch.where(
            logsnrs > -700.0,
            torch.sigmoid(0.5 * logsnrs),
            torch.exp(-torch.logaddexp(zeros, -0.5 * logsnrs)),
        )
    if (
        isinstance(sched, PolynomialConvexScheduler)
        and cls is PolynomialConvexScheduler
    ):
        return torch.exp(-torch.logaddexp(zeros, -0.5 * logsnrs) / sched.n)
    if cls is CosineScheduler:
        half = (0.5 * logsnrs).clamp(max=700.0)
        return (2.0 / math.pi) * torch.atan(torch.exp(half))
    if cls is LinearVPScheduler:
        return torch.exp(-0.5 * torch.logaddexp(zeros, -logsnrs))
    if isinstance(sched, VPScheduler) and cls is VPScheduler:
        b = sched.beta_min
        B = sched.beta_max
        s = max(b, B)
        b_s = b / s
        d_s = (B - b) / s
        if s < _VP_LOG_SPACE_MAX_BETA:
            # Log-space T / s (see _builtin_logsnr_inverse_py): never divides by a
            # subnormal s, which CUDA eager and Inductor compute as T * (1 / s) = inf.
            T_s = torch.exp(-logsnrs - math.log(s))
        else:
            T = torch.logaddexp(zeros, -logsnrs)
            T_s = T / T.new_full((), s)
        denom = b_s + torch.sqrt(b_s * b_s + 2.0 * d_s * T_s)
        is_zero = T_s == 0.0
        safe_denom = torch.where(is_zero, torch.ones_like(denom), denom)
        return torch.where(
            is_zero, torch.ones_like(T_s), 1.0 - (2.0 * T_s) / safe_denom
        )
    return sched.snr_inverse(torch.exp(0.5 * logsnrs))


def _randn(
    shape: Tuple[int, ...],
    generator: Optional[torch.Generator],
    device: Optional[Union[torch.device, str]],
    dtype: torch.dtype,
) -> Tensor:
    # Omit generator kwarg when None so PyTorch dispatches to the SymInt-capable overload under dynamic=True.
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def _rand(
    shape: Tuple[int, ...],
    generator: Optional[torch.Generator],
    device: Optional[Union[torch.device, str]],
    dtype: torch.dtype,
) -> Tensor:
    if generator is None:
        return torch.rand(shape, device=device, dtype=dtype)
    return torch.rand(shape, generator=generator, device=device, dtype=dtype)


def sample_logit_normal(
    shape: ShapeLike,
    *,
    mean: float = 0.0,
    std: float = 1.0,
    device: Optional[Union[torch.device, str]] = None,
    dtype: Optional[torch.dtype] = None,
    eps: float = 1e-5,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    r"""Sample training times :math:`t \in (0, 1)` from a logit-normal distribution.

    Draws :math:`z \sim \mathcal{N}(\text{mean}, \text{std}^2)` and returns
    :math:`t = \operatorname{sigmoid}(z)`, optionally clamped to representable
    bounds inside ``(0, 1)`` determined by ``eps``. Under the repository
    convention (:math:`t = 0` noise, :math:`t = 1` data), positive ``mean``
    biases samples toward data (:math:`t \to 1`) and negative ``mean`` biases
    samples toward noise (:math:`t \to 0`).

    Args:
        shape (ShapeLike): Output tensor shape: an ``int`` or a
            ``Sequence[int]`` of non-negative integers, such as ``tuple``,
            ``list``, ``torch.Size``, or ``range`` (``range`` is not
            traceable under ``torch.compile(fullgraph=True)``). ``str``,
            ``bytes``, ``bytearray``, and ``memoryview`` raise ``TypeError``.
        mean (float): Mean of the underlying normal distribution. Defaults to
            ``0.0``.
        std (float): Standard deviation of the underlying normal distribution
            (must be ``> 0``). Defaults to ``1.0``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.
        eps (float): Boundary clamp margin in ``[0, 0.5)``. When ``eps > 0``,
            samples are clamped strictly inside ``(0, 1)`` at representable
            ``dtype`` bounds (at least ``eps`` inward where representable).
            Passing ``eps=0.0`` disables clamping and allows finite-precision
            tail draws to round to exact ``0.0`` or ``1.0``. Defaults to
            ``1e-5``.
        generator (Optional[torch.Generator]): Optional RNG for deterministic
            sampling. Defaults to ``None``.

    Raises:
        ValueError: If ``shape`` contains negative dimensions, ``std <= 0``,
            ``mean``/``std``/``eps`` is non-finite, or ``eps`` is outside
            ``[0, 0.5)``.

    Returns:
        Tensor: Sampled times with shape ``shape`` and dtype ``dtype``.
    """
    norm_shape = _normalize_shape(shape)
    mean_f = _validate_float(mean, "mean")
    std_f = _validate_float(std, "std")
    eps_f = _validate_float(eps, "eps")
    if std_f <= 0.0:
        raise ValueError(f"std must be > 0, got {std}.")
    if not (0.0 <= eps_f < 0.5):
        raise ValueError(f"eps must satisfy 0.0 <= eps < 0.5, got {eps}.")
    out_dtype = _resolve_float_dtype(dtype)
    work_dtype = (
        torch.float64
        if (out_dtype == torch.float64 or abs(mean_f) > 1e18 or std_f > 1e18)
        else torch.float32
    )

    z = _randn(norm_shape, generator, device, work_dtype)
    # torch.sigmoid(x) overflows exp(-x) for large negative x (x < -88.72 in
    # float32, x < -709.78 in float64), flushing representable subnormal
    # probabilities to exact 0.0. Below neg_thresh, exp(x) matches sigmoid(x) to
    # < 0.05 ULP while preserving every representable subnormal draw. A draw more
    # than 64 standard deviations below the mean never occurs, so the default path
    # skips this branch and runs no extra full-size ops or peak memory.
    flush_logit = -700.0 if work_dtype == torch.float64 else -80.0
    neg_thresh = -40.0 if work_dtype == torch.float64 else -20.0
    # With eps >= 2 * exp(neg_thresh), both paths clamp every draw below neg_thresh
    # to eps, so the subnormal branch cannot change an output and is skipped too.
    # A float16 output rounds every draw below neg_thresh (< 2.1e-9 < 2^-25) to
    # 0.0 on both paths, so float16 skips it for every eps.
    if (
        out_dtype != torch.float16
        and eps_f < 2.0 * math.exp(neg_thresh)
        and mean_f - 64.0 * std_f < flush_logit
    ):
        logits = z * std_f + mean_f
        t = torch.where(
            logits < neg_thresh,
            torch.exp(logits.clamp(max=neg_thresh)),
            torch.sigmoid(logits),
        )
    else:
        t = torch.sigmoid(z * std_f + mean_f)
    return _clamp_open_unit_interval(t, eps_f, out_dtype)


def _sample_standard_gamma_pair(
    conc: Tensor, generator: Optional[torch.Generator]
) -> Tuple[Tensor, Tensor]:
    if generator is None:
        return torch._standard_gamma(conc), torch._standard_gamma(conc)
    return (
        torch._standard_gamma(conc, generator),
        torch._standard_gamma(conc, generator),
    )


def sample_u_shaped(
    shape: ShapeLike,
    *,
    alpha: float = 0.5,
    device: Optional[Union[torch.device, str]] = None,
    dtype: Optional[torch.dtype] = None,
    eps: float = 1e-5,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    r"""Sample training times :math:`t \in (0, 1)` from a symmetric :math:`\operatorname{Beta}(\alpha, \alpha)` distribution.

    For :math:`0 < \alpha < 1`, the density is U-shaped and concentrates mass
    near the endpoints :math:`t = 0` and :math:`t = 1` (the default
    :math:`\alpha = 0.5` is the arcsine distribution
    :math:`t = \sin^2(\tfrac{\pi}{2} u)`). For :math:`\alpha = 1`, recovers the
    uniform distribution; for :math:`\alpha > 1`, concentrates mass around
    :math:`t = 0.5` (bell-shaped).

    Args:
        shape (ShapeLike): Output tensor shape: an ``int`` or a
            ``Sequence[int]`` of non-negative integers, such as ``tuple``,
            ``list``, ``torch.Size``, or ``range`` (``range`` is not
            traceable under ``torch.compile(fullgraph=True)``). ``str``,
            ``bytes``, ``bytearray``, and ``memoryview`` raise ``TypeError``.
        alpha (float): Symmetric Beta concentration parameter (must be ``> 0``).
            Defaults to ``0.5`` (U-shaped arcsine distribution).
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.
        eps (float): Boundary clamp margin in ``[0, 0.5)``. Passing ``eps=0.0``
            disables clamping and allows tail draws to round to exact ``0.0``
            or ``1.0`` (common for small ``alpha``). Defaults to ``1e-5``.
        generator (Optional[torch.Generator]): Optional RNG for deterministic
            sampling. Defaults to ``None``.

    Raises:
        ValueError: If ``shape`` contains negative dimensions, ``alpha <= 0``,
            ``alpha``/``eps`` is non-finite, or ``eps`` is outside ``[0, 0.5)``.

    Returns:
        Tensor: Sampled times with shape ``shape`` and dtype ``dtype``.
    """
    norm_shape = _normalize_shape(shape)
    alpha_f = _validate_float(alpha, "alpha")
    eps_f = _validate_float(eps, "eps")
    if alpha_f <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}.")
    if not (0.0 <= eps_f < 0.5):
        raise ValueError(f"eps must satisfy 0.0 <= eps < 0.5, got {eps}.")
    out_dtype = _resolve_float_dtype(dtype)
    work_dtype = (
        torch.float64
        if (out_dtype == torch.float64 or alpha_f < 1e-30 or alpha_f > 1e30)
        else torch.float32
    )

    if alpha_f == 1.0:
        t = _rand(norm_shape, generator, device, work_dtype)
    elif alpha_f == 0.5:
        u = _rand(norm_shape, generator, device, work_dtype)
        t = torch.sin(0.5 * math.pi * u).square()
    elif alpha_f < 1.0:
        # Exact log-space Gamma(alpha + 1) shape boost:
        # If G ~ Gamma(alpha + 1) and U ~ Uniform(0, 1), then X = G * U^(1/alpha) ~ Gamma(alpha).
        # X1 / (X1 + X2) = sigmoid((log G1 - log G2) + (log U1 - log U2) / alpha) avoids 0/0 underflow.
        conc = torch.full(norm_shape, alpha_f + 1.0, device=device, dtype=work_dtype)
        g1, g2 = _sample_standard_gamma_pair(conc, generator)
        tiny = float(torch.finfo(work_dtype).tiny)
        u1 = _rand(norm_shape, generator, device, work_dtype).clamp_min(tiny)
        u2 = _rand(norm_shape, generator, device, work_dtype).clamp_min(tiny)
        log_ratio = (torch.log(g1.clamp_min(tiny)) - torch.log(g2.clamp_min(tiny))) + (
            torch.log(u1) - torch.log(u2)
        ) / alpha_f
        t = torch.sigmoid(log_ratio)
    else:
        conc = torch.full(norm_shape, alpha_f, device=device, dtype=work_dtype)
        g1, g2 = _sample_standard_gamma_pair(conc, generator)
        # Scale by max(g1, g2) so g1 + g2 never overflows float64 even at alpha = 1e308.
        scale = torch.maximum(g1, g2).clamp_min(1.0)
        g1_s = g1 / scale
        g2_s = g2 / scale
        t = g1_s / (g1_s + g2_s)

    return _clamp_open_unit_interval(t, eps_f, out_dtype)


def _eval_builtin_logsnrs_py(
    sched: Scheduler, logsnrs: Sequence[float], context: str
) -> List[float]:
    out: List[float] = []
    for lam in logsnrs:
        tv = _builtin_logsnr_inverse_py(sched, lam)
        if tv is None or not (_is_finite_real(tv) and 0.0 <= tv <= 1.0):
            if isinstance(sched, VPScheduler) and sched.__class__ is VPScheduler:
                t0 = 0.5 * (float(sched.beta_min) + float(sched.beta_max))
                if t0 > 0.0:
                    min_logsnr = (
                        -(t0 + math.log(-math.expm1(-t0)))
                        if t0 > 1.0
                        else -math.log(math.expm1(t0))
                    )
                    if lam < min_logsnr:
                        raise ValueError(
                            f"VPScheduler(beta_min={sched.beta_min}, beta_max={sched.beta_max}) "
                            f"reaches minimum log-SNR {min_logsnr:.6g} at t=0; requested {context} "
                            f"is outside [0, 1] (produced t={tv}). Use logsnr_min > {min_logsnr:.6g}."
                        )
            raise ValueError(
                f"scheduler.snr_inverse produced invalid time {tv} for {context}."
            )
        out.append(tv)
    return out


def _edm_logsnrs_py(
    n_steps: int, s_min: float, s_max: float, rho_f: float
) -> List[float]:
    if n_steps == 1:
        return [-2.0 * math.log(s_max)]
    inv_rho = 1.0 / rho_f
    try:
        s_max_inv = s_max**inv_rho
        s_min_inv = s_min**inv_rho
    except OverflowError as exc:
        raise ValueError(
            f"edm_time_grid parameters overflowed float64 (sigma_min={s_min}, sigma_max={s_max}, rho={rho_f})."
        ) from exc
    if not (_is_finite_real(s_max_inv) and _is_finite_real(s_min_inv)):
        raise ValueError(
            f"edm_time_grid parameters overflowed float64 (sigma_min={s_min}, sigma_max={s_max}, rho={rho_f})."
        )
    denom = float(n_steps - 1)
    logsnrs: List[float] = []
    for i in range(n_steps):
        w_max = 1.0 if i == 0 else float(n_steps - 1 - i) / denom
        w_min = 1.0 if i == n_steps - 1 else float(i) / denom
        # Exact complementary weights w_max = (N - 1 - i) / (N - 1), w_min = i / (N - 1)
        # guarantee w_max == 0.0 at i = N - 1 and w_min == 0.0 at i = 0 without
        # cancelling s_min_inv against s_max_inv at low rho (e.g. rho = 0.15, 0.25).
        base = w_max * s_max_inv + w_min * s_min_inv
        if not (_is_finite_real(base) and base > 0.0):
            raise ValueError(
                f"edm_time_grid produced invalid noise scale at step {i} (sigma_min={s_min}, sigma_max={s_max}, rho={rho_f})."
            )
        logsnrs.append(-2.0 * rho_f * math.log(base))
    return logsnrs


def _edm_logsnrs_tensor(
    n_steps: int,
    s_min: float,
    s_max: float,
    rho_f: float,
    device: Optional[Union[torch.device, str]],
) -> Tensor:
    if n_steps == 1:
        return torch.full(
            (1,), -2.0 * math.log(s_max), device=device, dtype=torch.float64
        )
    inv_rho = 1.0 / rho_f
    try:
        s_max_inv = s_max**inv_rho
        s_min_inv = s_min**inv_rho
    except OverflowError as exc:
        raise ValueError(
            f"EDM schedule parameters (sigma_min={s_min}, sigma_max={s_max}, rho={rho_f}) "
            "overflow float64 during sigma^(1/rho); increase rho or narrow the sigma range."
        ) from exc
    if not (_is_finite_real(s_max_inv) and _is_finite_real(s_min_inv)):
        raise ValueError(
            f"EDM schedule parameters (sigma_min={s_min}, sigma_max={s_max}, rho={rho_f}) "
            "overflow float64 during sigma^(1/rho); increase rho or narrow the sigma range."
        )
    steps_i = torch.arange(n_steps, device=device, dtype=torch.float64)
    denom = float(n_steps - 1)
    one = torch.ones((), device=device, dtype=torch.float64)
    # Compute complementary weights directly from (N - 1 - i) / (N - 1) and
    # i / (N - 1) with exact endpoint 1.0 so CUDA float64 division (e.g. 49/49 =
    # 1 - 1.11e-16) never leaks huge s_max^(1/rho) into sigma_min at low rho!
    w_max = torch.where(steps_i == 0.0, one, (denom - steps_i) / denom)
    w_min = torch.where(steps_i == denom, one, steps_i / denom)
    base = w_max * s_max_inv + w_min * s_min_inv
    return -2.0 * rho_f * torch.log(base)


def edm_time_grid(
    num_steps: int,
    *,
    scheduler: Optional[Scheduler] = None,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    device: Optional[Union[torch.device, str]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    r"""Build a strictly increasing EDM/Karras time discretization grid on ``(0, 1]``.

    Computes the Karras et al. (2022, Eq. 5) noise-level schedule
    :math:`\sigma_i = \bigl(\sigma_{\max}^{1/\rho} + \frac{i}{N - 1}(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho})\bigr)^\rho`
    for :math:`i = 0, \dots, N - 1` (or :math:`\sigma_0 = \sigma_{\max}` when
    :math:`N = 1`), maps each noise level to the exact scheduler time
    :math:`t_i = \operatorname{snr\_inverse}(1 / \sigma_i)` so that
    :math:`\sigma_{t_i} / \alpha_{t_i} = \sigma_i`, and appends the terminal
    clean-data endpoint :math:`t_N = 1.0`.

    For built-in schedulers, runs with zero CUDA host-device synchronizations
    and is ``torch.compile(..., fullgraph=True)`` compatible (note: under
    ``fullgraph=True``, TorchDynamo wraps raised ``ValueError`` /
    ``NotImplementedError`` exceptions in ``torch._dynamo.exc.Unsupported`` on
    older PyTorch versions). Custom ``Scheduler`` subclasses are validated
    eagerly on the target device (1 device sync on CUDA) and rejected under
    ``torch.compile``. A built-in scheduler instance with an instance-level
    ``snr_inverse`` or ``kappa_inverse`` override is handled as a custom
    scheduler; on PyTorch < 2.7, ``torch.compile`` cannot detect the override
    and uses the built-in inverse.

    Args:
        num_steps (int): Number of solver intervals :math:`N` (must be
            ``>= 1``). Output has length ``num_steps + 1``. Under
            ``torch.compile(..., dynamic=True)``, symbolic ``num_steps``
            requires PyTorch ``>= 2.6`` (older builds require static
            ``num_steps``).
        scheduler (Optional[Scheduler]): Scheduler mapping SNR
            :math:`\alpha_t / \sigma_t = 1 / \sigma_i` to time ``t``. Defaults
            to ``CondOTScheduler()``.
        sigma_min (float): Minimum EDM noise level :math:`\sigma_{\min} > 0`.
            Defaults to ``0.002``.
        sigma_max (float): Maximum EDM noise level
            :math:`\sigma_{\max} > \sigma_{\min}`. Defaults to ``80.0``.
        rho (float): Karras curvature exponent :math:`\rho > 0`. Defaults to
            ``7.0``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.

    Raises:
        TypeError: If any argument has an invalid type.
        ValueError: If ``num_steps < 1``, ``sigma_min <= 0``,
            ``sigma_max <= sigma_min``, ``rho <= 0``, the scheduler produces
            invalid times, or the cast grid is not strictly increasing in
            ``dtype``.
        NotImplementedError: If a custom ``Scheduler`` subclass is passed under
            ``torch.compile``.

    Returns:
        Tensor: 1-D strictly increasing time grid of shape ``(num_steps + 1,)``
        ending at ``1.0``.
    """
    n_steps = _validate_num_steps(num_steps)
    sched = CondOTScheduler() if scheduler is None else scheduler
    if not isinstance(sched, Scheduler):
        raise TypeError(
            f"scheduler must be a Scheduler instance or None, got {type(sched).__name__}."
        )
    s_min = _validate_float(sigma_min, "sigma_min")
    s_max = _validate_float(sigma_max, "sigma_max")
    rho_f = _validate_float(rho, "rho")
    if s_min <= 0.0:
        raise ValueError(f"sigma_min must be > 0, got {sigma_min}.")
    if s_max <= s_min:
        raise ValueError(
            f"sigma_max must be > sigma_min, got sigma_max={sigma_max}, sigma_min={sigma_min}."
        )
    if rho_f <= 0.0:
        raise ValueError(f"rho must be > 0, got {rho}.")
    out_dtype = _resolve_float_dtype(dtype)
    context = f"EDM noise range ({s_min}, {s_max}) with rho={rho_f}"

    if _builtin_logsnr_inverse_py(sched, 0.0) is not None:
        ulp_m = (
            16.0 * max(1.0, 1.0 / float(sched.n))
            if isinstance(sched, PolynomialConvexScheduler)
            and sched.__class__ is PolynomialConvexScheduler
            else 16.0
        )
        py_logsnrs = _edm_logsnrs_py(n_steps, s_min, s_max, rho_f)
        py_t = [*_eval_builtin_logsnrs_py(sched, py_logsnrs, context), 1.0]
        _validate_strictly_increasing_py(
            py_t,
            out_dtype,
            "edm_time_grid",
            require_positive_start=True,
            ulp_margin=ulp_m,
        )
        logsnrs_t = _edm_logsnrs_tensor(n_steps, s_min, s_max, rho_f, device)
        t_prefix = _eval_logsnr_tensor(sched, logsnrs_t)
        return torch.cat(
            (t_prefix, torch.ones((1,), device=t_prefix.device, dtype=torch.float64))
        ).to(dtype=out_dtype)

    if _is_compiling():
        raise NotImplementedError(
            "edm_time_grid does not support custom Scheduler subclasses under torch.compile; "
            "precompute the grid eagerly or use a built-in Scheduler."
        )
    logsnrs_t = _edm_logsnrs_tensor(n_steps, s_min, s_max, rho_f, device)
    t_prefix = sched.snr_inverse(torch.exp(0.5 * logsnrs_t))
    if tuple(t_prefix.shape) != tuple(logsnrs_t.shape):
        raise ValueError(
            f"scheduler.snr_inverse must return shape {tuple(logsnrs_t.shape)}, got {tuple(t_prefix.shape)}."
        )
    grid = torch.cat(
        (
            t_prefix.to(dtype=torch.float64),
            torch.ones((1,), device=t_prefix.device, dtype=torch.float64),
        )
    ).to(dtype=out_dtype)
    _validate_grid_single_sync(
        grid,
        out_dtype,
        "edm_time_grid",
        context,
        require_positive_start=True,
        t_raw=t_prefix,
        expected_raw_shape=tuple(logsnrs_t.shape),
    )
    return grid


def _logsnr_grid_on_device(
    n_steps: int,
    sched: Scheduler,
    lo: float,
    hi: float,
    include_endpoints: bool,
    device: Optional[Union[torch.device, str]],
    out_dtype: torch.dtype,
    validate: bool,
) -> Tensor:
    context = f"logsnr range {(lo, hi)}"
    if include_endpoints:
        if n_steps == 1:
            return torch.cat(
                (
                    torch.zeros((1,), device=device, dtype=out_dtype),
                    torch.ones((1,), device=device, dtype=out_dtype),
                )
            )
        n_interior = n_steps - 1
        if n_interior == 1:
            logsnrs = torch.full(
                (1,), 0.5 * (lo + hi), device=device, dtype=torch.float64
            )
        else:
            logsnrs = torch.linspace(
                lo, hi, n_interior, device=device, dtype=torch.float64
            )
        t_interior = _eval_logsnr_tensor(sched, logsnrs)
        if validate and tuple(t_interior.shape) != tuple(logsnrs.shape):
            raise ValueError(
                f"scheduler.snr_inverse must return shape {tuple(logsnrs.shape)}, got {tuple(t_interior.shape)}."
            )
        t_grid = torch.cat(
            (
                torch.zeros((1,), device=t_interior.device, dtype=torch.float64),
                t_interior.to(dtype=torch.float64),
                torch.ones((1,), device=t_interior.device, dtype=torch.float64),
            )
        ).to(dtype=out_dtype)
        if validate:
            _validate_grid_single_sync(
                t_grid,
                out_dtype,
                "logsnr_time_grid",
                context,
                t_raw=t_interior,
                expected_raw_shape=tuple(logsnrs.shape),
            )
        return t_grid

    logsnrs = torch.linspace(lo, hi, n_steps + 1, device=device, dtype=torch.float64)
    t_grid = _eval_logsnr_tensor(sched, logsnrs)
    out = t_grid.to(dtype=out_dtype)
    if validate:
        _validate_grid_single_sync(
            out,
            out_dtype,
            "logsnr_time_grid",
            context,
            t_raw=t_grid,
            expected_raw_shape=tuple(logsnrs.shape),
        )
    return out


def logsnr_time_grid(
    num_steps: int,
    *,
    scheduler: Optional[Scheduler] = None,
    logsnr_min: float = -10.0,
    logsnr_max: float = 10.0,
    include_endpoints: bool = True,
    device: Optional[Union[torch.device, str]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    r"""Build a strictly increasing time grid spaced uniformly in log signal-to-noise ratio.

    Uses the variance log-SNR convention
    :math:`\lambda(t) = 2 \log\bigl(\alpha_t / \sigma_t\bigr)`, mapping
    uniformly spaced :math:`\lambda` values to times via
    ``scheduler.snr_inverse(torch.exp(0.5 * logsnr))``.

    For built-in schedulers, runs with zero CUDA host-device synchronizations
    and is ``torch.compile(..., fullgraph=True)`` compatible (note: under
    ``fullgraph=True``, TorchDynamo wraps raised ``ValueError`` /
    ``NotImplementedError`` exceptions in ``torch._dynamo.exc.Unsupported`` on
    older PyTorch versions). Custom ``Scheduler`` subclasses are validated
    eagerly on the target device (1 device sync on CUDA) and rejected under
    ``torch.compile``. A built-in scheduler instance with an instance-level
    ``snr_inverse`` or ``kappa_inverse`` override is handled as a custom
    scheduler; on PyTorch < 2.7, ``torch.compile`` cannot detect the override
    and uses the built-in inverse.

    Args:
        num_steps (int): Number of solver intervals (must be ``>= 1``). Output
            has length ``num_steps + 1``. Under
            ``torch.compile(..., dynamic=True)``, symbolic ``num_steps``
            requires PyTorch ``>= 2.6`` (older builds require static
            ``num_steps``).
        scheduler (Optional[Scheduler]): Scheduler providing ``snr_inverse``.
            Defaults to ``CondOTScheduler()``.
        logsnr_min (float): Minimum log-SNR :math:`\lambda_{\min}`. Defaults to
            ``-10.0``.
        logsnr_max (float): Maximum log-SNR :math:`\lambda_{\max}` (must be
            ``> logsnr_min``). Defaults to ``10.0``.
        include_endpoints (bool): If ``True``, pin the first and last entries to
            ``0.0`` and ``1.0`` and space the remaining ``num_steps - 1``
            interior points uniformly in ``[logsnr_min, logsnr_max]``. If
            ``False``, space all ``num_steps + 1`` points uniformly in
            ``[logsnr_min, logsnr_max]``. Defaults to ``True``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.

    Raises:
        TypeError: If any argument has an invalid type.
        ValueError: If ``num_steps < 1``, ``logsnr_min >= logsnr_max``, the
            scheduler produces non-finite or out-of-range times, or the cast
            grid is not strictly increasing in ``dtype``.
        NotImplementedError: If a custom ``Scheduler`` subclass is passed
            under ``torch.compile`` (where runtime grid validation cannot run
            without graph breaks).

    Returns:
        Tensor: 1-D strictly increasing time grid of shape ``(num_steps + 1,)``.
    """
    n_steps = _validate_num_steps(num_steps)
    sched = CondOTScheduler() if scheduler is None else scheduler
    if not isinstance(sched, Scheduler):
        raise TypeError(
            f"scheduler must be a Scheduler instance or None, got {type(sched).__name__}."
        )
    lo = _validate_float(logsnr_min, "logsnr_min")
    hi = _validate_float(logsnr_max, "logsnr_max")
    if lo >= hi:
        raise ValueError(
            f"logsnr_min must be < logsnr_max, got {(logsnr_min, logsnr_max)}."
        )
    if type(include_endpoints) is not bool:
        raise TypeError(
            f"include_endpoints must be a bool, got {type(include_endpoints).__name__}."
        )
    out_dtype = _resolve_float_dtype(dtype)
    context = f"logsnr range {(lo, hi)}"

    if _builtin_logsnr_inverse_py(sched, 0.0) is not None:
        ulp_m = (
            16.0 * max(1.0, 1.0 / float(sched.n))
            if isinstance(sched, PolynomialConvexScheduler)
            and sched.__class__ is PolynomialConvexScheduler
            else 16.0
        )
        if include_endpoints:
            if n_steps == 1:
                py_t = [0.0, 1.0]
            else:
                n_int = n_steps - 1
                py_l = (
                    [0.5 * (lo + hi)]
                    if n_int == 1
                    else [lo + (hi - lo) * i / float(n_int - 1) for i in range(n_int)]
                )
                py_t = [0.0, *_eval_builtin_logsnrs_py(sched, py_l, context), 1.0]
        else:
            py_l = [lo + (hi - lo) * i / float(n_steps) for i in range(n_steps + 1)]
            py_t = _eval_builtin_logsnrs_py(sched, py_l, context)
        _validate_strictly_increasing_py(
            py_t, out_dtype, "logsnr_time_grid", ulp_margin=ulp_m
        )
        return _logsnr_grid_on_device(
            n_steps,
            sched,
            lo,
            hi,
            include_endpoints,
            device,
            out_dtype,
            validate=False,
        )

    if _is_compiling():
        raise NotImplementedError(
            "logsnr_time_grid does not support custom Scheduler subclasses under torch.compile; "
            "precompute the grid eagerly or use a built-in Scheduler."
        )
    return _logsnr_grid_on_device(
        n_steps, sched, lo, hi, include_endpoints, device, out_dtype, validate=True
    )
