# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
import sys
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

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

ShapeLike = Union[int, Sequence[int]]


_COMPILER_IS_COMPILING: Optional[Callable[[], bool]] = getattr(
    getattr(torch, "compiler", None), "is_compiling", None
)


def _is_compiling() -> bool:
    if _COMPILER_IS_COMPILING is not None:
        return bool(_COMPILER_IS_COMPILING())
    if "torch._dynamo" not in sys.modules:
        return False
    return bool(torch._dynamo.is_compiling())


def _normalize_shape(shape: ShapeLike) -> Tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        if shape < 0:
            raise ValueError(f"shape dimensions must be non-negative, got {shape}.")
        return (shape,)
    if isinstance(shape, (tuple, list)):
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
    if not math.isfinite(out):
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
    return out_dtype


def _round_py_float_to_dtype(value: float, dtype: torch.dtype) -> float:
    """Pure-Python IEEE round-to-nearest-even matching PyTorch casts (Dynamo-safe on PyTorch 2.1+)."""
    if dtype == torch.float64 or value == 0.0 or not math.isfinite(value):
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


def _representable_open_unit_bounds(
    eps: float, out_dtype: torch.dtype
) -> Tuple[float, float]:
    """Return exact representable ``out_dtype`` clamp bounds strictly inside ``(0, 1)``."""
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
    return max(eps, min_pos), min(1.0 - eps, max_lt_one)


def _clamp_open_unit_interval(t: Tensor, eps: float, out_dtype: torch.dtype) -> Tensor:
    t_out = t.to(dtype=out_dtype) if t.dtype != out_dtype else t
    if eps > 0.0:
        lo, hi = _representable_open_unit_bounds(eps, out_dtype)
        t_out = t_out.clamp(min=lo, max=hi)
    return t_out


def _validate_strictly_increasing_py(
    values: Sequence[float], out_dtype: torch.dtype, name: str
) -> None:
    prev: Optional[float] = None
    for raw in values:
        v = _round_py_float_to_dtype(raw, out_dtype)
        if not math.isfinite(v):
            raise ValueError(f"{name} produced non-finite grid point in {out_dtype}.")
        if prev is not None and not (v > prev):
            raise ValueError(
                f"{name} is not strictly increasing in {out_dtype} "
                f"(duplicate or collapsed grid points at num_steps={len(values) - 1}). "
                "Use higher precision (e.g. float32/float64) or fewer steps."
            )
        prev = v


def _validate_strictly_increasing_tensor(
    grid: Tensor, out_dtype: torch.dtype, name: str
) -> None:
    if _is_compiling():
        return
    if not (grid[1:] > grid[:-1]).all():
        raise ValueError(
            f"{name} is not strictly increasing in {out_dtype} "
            f"(duplicate or collapsed grid points at num_steps={grid.shape[0] - 1}). "
            "Use higher precision (e.g. float32/float64) or fewer steps."
        )


def _validate_finite_unit_times(
    t_vals: Tensor, expected_shape: Tuple[int, ...], lo: float, hi: float
) -> None:
    if tuple(t_vals.shape) != expected_shape:
        raise ValueError(
            f"scheduler.snr_inverse must return shape {expected_shape}, got {tuple(t_vals.shape)}."
        )
    if _is_compiling():
        return
    if not torch.isfinite(t_vals).all():
        raise ValueError(
            f"scheduler.snr_inverse produced non-finite times for logsnr range {(lo, hi)}."
        )
    if (t_vals < 0.0).any() or (t_vals > 1.0).any():
        raise ValueError(
            f"scheduler.snr_inverse produced times outside [0, 1] for logsnr range {(lo, hi)}."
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


def _builtin_logsnr_inverse_py(sched: Scheduler, logsnr: float) -> Optional[float]:
    """Pure-Python overflow/underflow-free log-SNR inverse for built-in schedulers."""
    cls = sched.__class__
    if cls is CondOTScheduler:
        return _py_sigmoid(0.5 * logsnr)
    if (
        isinstance(sched, PolynomialConvexScheduler)
        and cls is PolynomialConvexScheduler
    ):
        return math.exp(-_py_softplus(-0.5 * logsnr) / sched.n)
    if cls is CosineScheduler:
        half = 0.5 * logsnr
        if half > 700.0:
            return 1.0
        if half < -700.0:
            return 0.0
        return (2.0 / math.pi) * math.atan(math.exp(half))
    if cls is LinearVPScheduler:
        return math.exp(-0.5 * _py_softplus(-logsnr))
    if isinstance(sched, VPScheduler) and cls is VPScheduler:
        b = sched.beta_min
        B = sched.beta_max
        T = _py_softplus(-logsnr)
        disc = b * b + 2.0 * (B - b) * T
        if disc < 0.0:
            return math.nan
        # Cancellation-free rationalized quadratic root (works identically as B -> b):
        # q = (-b + sqrt(b^2 + 2(B-b)T)) / (B-b) == 2T / (b + sqrt(b^2 + 2(B-b)T)).
        denom = b + math.sqrt(disc)
        if denom == 0.0:
            return math.nan
        return 1.0 - (2.0 * T) / denom
    return None


def _eval_logsnr_tensor(sched: Scheduler, logsnrs: Tensor) -> Tensor:
    """Evaluate ``scheduler.snr_inverse(exp(0.5 * logsnrs))`` stably in log-SNR space."""
    cls = sched.__class__
    zeros = torch.zeros_like(logsnrs)
    if cls is CondOTScheduler:
        return torch.exp(-torch.logaddexp(zeros, -0.5 * logsnrs))
    if (
        isinstance(sched, PolynomialConvexScheduler)
        and cls is PolynomialConvexScheduler
    ):
        return torch.exp(-torch.logaddexp(zeros, -0.5 * logsnrs) / sched.n)
    if cls is CosineScheduler:
        half = (0.5 * logsnrs).clamp(min=-700.0, max=700.0)
        return (2.0 / math.pi) * torch.atan(torch.exp(half))
    if cls is LinearVPScheduler:
        return torch.exp(-0.5 * torch.logaddexp(zeros, -logsnrs))
    if isinstance(sched, VPScheduler) and cls is VPScheduler:
        T = torch.logaddexp(zeros, -logsnrs)
        b = sched.beta_min
        B = sched.beta_max
        denom = b + torch.sqrt(b * b + 2.0 * (B - b) * T)
        return 1.0 - (2.0 * T) / denom
    return sched.snr_inverse(torch.exp(0.5 * logsnrs))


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
    bounds inside ``(0, 1)`` determined by ``eps``.

    Args:
        shape (ShapeLike): Output tensor shape (an ``int`` or sequence of
            non-negative integers).
        mean (float): Mean of the underlying normal distribution. Defaults to
            ``0.0``.
        std (float): Standard deviation of the underlying normal distribution
            (must be ``> 0``). Defaults to ``1.0``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.
        eps (float): Boundary clamping margin in ``[0.0, 0.5)``. Defaults to
            ``1e-5``.
        generator (Optional[torch.Generator]): Optional random number generator.
            Defaults to ``None``.

    Raises:
        ValueError: If ``std <= 0``, ``eps`` is outside ``[0.0, 0.5)``, or any
            numeric argument is non-finite.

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
    # Promote to float64 when mean/std approach float32 overflow so z*std + mean never produces inf - inf = NaN.
    work_dtype = (
        torch.float64
        if (out_dtype == torch.float64 or abs(mean_f) > 1e18 or std_f > 1e18)
        else torch.float32
    )

    z = torch.randn(norm_shape, generator=generator, device=device, dtype=work_dtype)
    t = torch.sigmoid(z * std_f + mean_f)
    return _clamp_open_unit_interval(t, eps_f, out_dtype)


def _sample_standard_gamma_pair(
    conc: Tensor, generator: Optional[torch.Generator]
) -> Tuple[Tensor, Tensor]:
    if generator is None:
        return torch._standard_gamma(conc), torch._standard_gamma(conc)
    gen_dev = generator.device
    if gen_dev.type != conc.device.type or (
        gen_dev.index is not None and gen_dev.index != conc.device.index
    ):
        raise RuntimeError(
            f"Expected a '{conc.device}' generator device but found '{gen_dev}'."
        )
    try:
        return (
            torch._standard_gamma(conc, generator=generator),
            torch._standard_gamma(conc, generator=generator),
        )
    except TypeError:
        seed = int(
            torch.randint(
                0, 2**62, (), generator=generator, device=generator.device
            ).item()
        )
        if conc.device.type == "cuda":
            dev_idx = 0 if conc.device.index is None else conc.device.index
            with torch.random.fork_rng(devices=[dev_idx]):
                torch.cuda.manual_seed(seed)
                return torch._standard_gamma(conc), torch._standard_gamma(conc)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            return torch._standard_gamma(conc), torch._standard_gamma(conc)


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

    For :math:`0 < \alpha < 1` (default ``alpha=0.5``, the arcsine
    distribution), probability mass concentrates near :math:`t \to 0` and
    :math:`t \to 1`. For ``alpha=1.0``, this reduces to the uniform distribution
    :math:`\mathcal{U}(0, 1)`; for :math:`\alpha > 1`, mass concentrates near
    :math:`t = 0.5`. For :math:`\alpha < 1` (other than ``0.5``), uses the
    exact log-space Gamma shape-boost identity
    :math:`\log X_1 - \log X_2 = (\log G_1 - \log G_2) + \frac{\log U_1 - \log U_2}{\alpha}`
    with :math:`G_1, G_2 \sim \operatorname{Gamma}(\alpha + 1, 1)` and
    :math:`t = \operatorname{sigmoid}(\log X_1 - \log X_2)`.

    Args:
        shape (ShapeLike): Output tensor shape (an ``int`` or sequence of
            non-negative integers).
        alpha (float): Symmetric Beta concentration parameter (must be ``> 0``).
            Defaults to ``0.5``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.
        eps (float): Boundary clamping margin in ``[0.0, 0.5)``. Defaults to
            ``1e-5``.
        generator (Optional[torch.Generator]): Optional random number generator.
            Defaults to ``None``.

    Raises:
        ValueError: If ``alpha <= 0``, ``eps`` is outside ``[0.0, 0.5)``, or any
            numeric argument is non-finite.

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
        t = torch.rand(norm_shape, generator=generator, device=device, dtype=work_dtype)
    elif alpha_f == 0.5:
        u = torch.rand(norm_shape, generator=generator, device=device, dtype=work_dtype)
        t = torch.sin((0.5 * math.pi) * u).square()
    elif alpha_f < 1.0:
        conc = torch.full(norm_shape, alpha_f + 1.0, device=device, dtype=work_dtype)
        g1, g2 = _sample_standard_gamma_pair(conc, generator)
        tiny = float(torch.finfo(work_dtype).tiny)
        u1 = torch.rand(
            norm_shape, generator=generator, device=device, dtype=work_dtype
        ).clamp_min(tiny)
        u2 = torch.rand(
            norm_shape, generator=generator, device=device, dtype=work_dtype
        ).clamp_min(tiny)
        log_ratio = (torch.log(g1.clamp_min(tiny)) - torch.log(g2.clamp_min(tiny))) + (
            torch.log(u1) - torch.log(u2)
        ) / alpha_f
        t = torch.sigmoid(log_ratio)
    else:
        conc = torch.full(norm_shape, alpha_f, device=device, dtype=work_dtype)
        g1, g2 = _sample_standard_gamma_pair(conc, generator)
        # Scale by max(g1, g2) so g1 + g2 never overflows float64 even at alpha = 1e308!
        scale = torch.maximum(g1, g2).clamp_min(1.0)
        g1_s = g1 / scale
        g2_s = g2 / scale
        t = g1_s / (g1_s + g2_s)

    return _clamp_open_unit_interval(t, eps_f, out_dtype)


def _edm_grid_py(
    n_steps: int,
    rho_f: float,
    s_min: float,
    s_max: float,
    t_lo: float,
    t_hi: float,
) -> Tuple[List[float], float, float]:
    if n_steps == 1:
        return [t_lo, t_hi], 0.0, 0.0
    inv_rho = 1.0 / rho_f
    try:
        s_max_r = s_max**inv_rho
        s_min_r = s_min**inv_rho
    except OverflowError as exc:
        raise ValueError(
            f"edm_time_grid parameters overflow float64: rho={rho_f}, sigma_min={s_min}, sigma_max={s_max}."
        ) from exc
    if not (math.isfinite(s_max_r) and math.isfinite(s_min_r)):
        raise ValueError(
            f"edm_time_grid parameters overflow float64: rho={rho_f}, sigma_min={s_min}, sigma_max={s_max}."
        )
    denom = float(n_steps - 1)
    raw_vals: List[float] = []
    for i in range(n_steps):
        base = s_max_r + (float(i) / denom) * (s_min_r - s_max_r)
        try:
            sigma = base**rho_f
        except OverflowError as exc:
            raise ValueError(
                f"edm_time_grid sigma overflowed float64 for rho={rho_f}."
            ) from exc
        raw_vals.append(1.0 / (1.0 + sigma))
    raw_vals.append(1.0)
    raw_lo = raw_vals[0]
    raw_hi = raw_vals[-1]
    span = raw_hi - raw_lo
    if not (math.isfinite(span) and span > 0.0):
        raise ValueError(
            "edm_time_grid collapsed to a single point for the given parameters."
        )
    scaled = [t_lo]
    for rv in raw_vals[1:-1]:
        scaled.append(t_lo + (rv - raw_lo) / span * (t_hi - t_lo))
    scaled.append(t_hi)
    return scaled, s_min_r, s_max_r


def _edm_grid_on_device(
    n_steps: int,
    rho_f: float,
    s_min_r: float,
    s_max_r: float,
    t_lo: float,
    t_hi: float,
    device: Optional[Union[torch.device, str]],
    out_dtype: torch.dtype,
) -> Tensor:
    if n_steps == 1:
        return torch.cat(
            (
                torch.full((1,), t_lo, device=device, dtype=out_dtype),
                torch.full((1,), t_hi, device=device, dtype=out_dtype),
            )
        )
    idx = torch.arange(n_steps, device=device, dtype=torch.float64)
    sigmas = (s_max_r + (idx / float(n_steps - 1)) * (s_min_r - s_max_r)) ** rho_f
    sigmas = torch.cat((sigmas, torch.zeros((1,), device=device, dtype=torch.float64)))
    raw_t = 1.0 / (1.0 + sigmas)
    raw_lo = raw_t[0]
    raw_hi = raw_t[-1]
    scaled = (t_lo + (raw_t - raw_lo) / (raw_hi - raw_lo) * (t_hi - t_lo)).to(
        dtype=out_dtype
    )
    return torch.cat(
        (
            torch.full((1,), t_lo, device=device, dtype=out_dtype),
            scaled[1:-1],
            torch.full((1,), t_hi, device=device, dtype=out_dtype),
        )
    )


def edm_time_grid(
    num_steps: int,
    *,
    rho: float = 7.0,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    t_min: float = 0.0,
    t_max: float = 1.0,
    device: Optional[Union[torch.device, str]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    r"""Build a strictly increasing EDM/Karras time grid on ``[t_min, t_max]``.

    Maps the Karras et al. (2022) noise-level discretization
    :math:`\sigma_i = (\sigma_{\max}^{1/\rho} + \frac{i}{N - 1}(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho}))^\rho`
    through :math:`\frac{1}{1 + \sigma_i}` and affinely aligns the endpoints to
    ``[t_min, t_max]``, producing ``num_steps + 1`` time points (``num_steps``
    solver intervals) compatible with ``ODESolver``, ``RiemannianODESolver``,
    and ``MixtureDiscreteEulerSolver``.

    Args:
        num_steps (int): Number of solver intervals (must be ``>= 1``). Output
            has length ``num_steps + 1``.
        rho (float): Karras curvature exponent (must be ``> 0``). Larger values
            concentrate more steps near :math:`t = t_{\max}`. Defaults to
            ``7.0``.
        sigma_min (float): Minimum positive EDM noise level. Defaults to
            ``0.002``.
        sigma_max (float): Maximum EDM noise level (must be ``> sigma_min``).
            Defaults to ``80.0``.
        t_min (float): Start time of the returned grid. Defaults to ``0.0``.
        t_max (float): End time of the returned grid (must be ``> t_min``).
            Defaults to ``1.0``.
        device (Optional[Union[torch.device, str]]): Target device. Defaults to
            ``None``.
        dtype (Optional[torch.dtype]): Target floating-point dtype. Defaults to
            ``torch.get_default_dtype()``.

    Raises:
        ValueError: If ``num_steps < 1``, ``rho <= 0``,
            ``not (0 < sigma_min < sigma_max)``, ``not (0 <= t_min < t_max <= 1)``,
            or the resulting grid overflows or is not strictly increasing in
            ``dtype``.

    Returns:
        Tensor: 1-D strictly increasing time grid of shape ``(num_steps + 1,)``.
    """
    n_steps = _validate_num_steps(num_steps)
    rho_f = _validate_float(rho, "rho")
    s_min = _validate_float(sigma_min, "sigma_min")
    s_max = _validate_float(sigma_max, "sigma_max")
    t_lo = _validate_float(t_min, "t_min")
    t_hi = _validate_float(t_max, "t_max")
    if rho_f <= 0.0:
        raise ValueError(f"rho must be > 0, got {rho}.")
    if not (0.0 < s_min < s_max):
        raise ValueError(
            f"sigma_min and sigma_max must satisfy 0 < sigma_min < sigma_max, got {(sigma_min, sigma_max)}."
        )
    if not (0.0 <= t_lo < t_hi <= 1.0):
        raise ValueError(
            f"t_min and t_max must satisfy 0.0 <= t_min < t_max <= 1.0, got {(t_min, t_max)}."
        )
    out_dtype = _resolve_float_dtype(dtype)

    # Pure-Python validation enforces strict monotonicity in both eager and torch.compile
    # with zero CUDA syncs and zero graph breaks.
    py_vals, s_min_r, s_max_r = _edm_grid_py(n_steps, rho_f, s_min, s_max, t_lo, t_hi)
    _validate_strictly_increasing_py(py_vals, out_dtype, "edm_time_grid")

    return _edm_grid_on_device(
        n_steps, rho_f, s_min_r, s_max_r, t_lo, t_hi, device, out_dtype
    )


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
        if validate:
            _validate_finite_unit_times(t_interior, tuple(logsnrs.shape), lo, hi)
        t_grid = torch.cat(
            (
                torch.zeros((1,), device=device, dtype=torch.float64),
                t_interior.to(dtype=torch.float64),
                torch.ones((1,), device=device, dtype=torch.float64),
            )
        ).to(dtype=out_dtype)
        if validate:
            _validate_strictly_increasing_tensor(t_grid, out_dtype, "logsnr_time_grid")
        return t_grid

    logsnrs = torch.linspace(lo, hi, n_steps + 1, device=device, dtype=torch.float64)
    t_grid = _eval_logsnr_tensor(sched, logsnrs)
    if validate:
        _validate_finite_unit_times(t_grid, tuple(logsnrs.shape), lo, hi)
    out = t_grid.to(dtype=out_dtype)
    if validate:
        _validate_strictly_increasing_tensor(out, out_dtype, "logsnr_time_grid")
    return out


def _eval_builtin_logsnrs_py(
    sched: Scheduler, logsnrs: Sequence[float], lo: float, hi: float
) -> List[float]:
    out: List[float] = []
    for lam in logsnrs:
        tv = _builtin_logsnr_inverse_py(sched, lam)
        if tv is None or not (math.isfinite(tv) and 0.0 <= tv <= 1.0):
            raise ValueError(
                f"scheduler.snr_inverse produced invalid time {tv} for logsnr range {(lo, hi)}."
            )
        out.append(tv)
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

    Args:
        num_steps (int): Number of solver intervals (must be ``>= 1``). Output
            has length ``num_steps + 1``.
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

    # Pure-Python validation for built-in schedulers works identically in eager and
    # torch.compile with zero CUDA syncs and zero graph breaks.
    if _builtin_logsnr_inverse_py(sched, 0.0) is not None:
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
                py_t = [0.0, *_eval_builtin_logsnrs_py(sched, py_l, lo, hi), 1.0]
        else:
            py_l = [lo + (hi - lo) * i / float(n_steps) for i in range(n_steps + 1)]
            py_t = _eval_builtin_logsnrs_py(sched, py_l, lo, hi)
        _validate_strictly_increasing_py(py_t, out_dtype, "logsnr_time_grid")
        return _logsnr_grid_on_device(
            n_steps, sched, lo, hi, include_endpoints, device, out_dtype, validate=False
        )

    # Custom Scheduler: validate the actual returned tensor on target device once.
    # Under torch.compile, fail loud rather than silently skipping validation and returning an invalid grid.
    if _is_compiling():
        raise NotImplementedError(
            "logsnr_time_grid does not support custom Scheduler subclasses under torch.compile; "
            "precompute the grid eagerly or use a built-in Scheduler."
        )
    return _logsnr_grid_on_device(
        n_steps, sched, lo, hi, include_endpoints, device, out_dtype, validate=True
    )
