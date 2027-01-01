# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Any, Callable, Optional, overload, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torchdiffeq import odeint  # type: ignore[import-untyped]

try:
    from torchdiffeq._impl.odeint import (  # type: ignore[import-untyped]
        SOLVERS as _ODEINT_SOLVERS,
    )
except ImportError:
    _ODEINT_SOLVERS = None

from flow_matching.solver.solver import Solver
from flow_matching.solver.utils import _is_compiling, _is_in_transform
from flow_matching.utils import gradient, ModelWrapper

_EXACT_DIVERGENCE_CHUNK_SIZE = 64
# The omitted time_grid keeps the default dtype seen at import time, as the
# former module-level default tensors did.
_DEFAULT_TIME_GRID_DTYPE = torch.get_default_dtype()
_ToleranceScalarOrTensor = Union[float, np.floating, np.integer, np.ndarray, Tensor]
_Tolerance = Union[_ToleranceScalarOrTensor, Tuple[_ToleranceScalarOrTensor, ...]]


def _validate_step_size(
    step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
    device: torch.device,
) -> Optional[Union[float, Tensor]]:
    if step_size is None:
        return None
    if isinstance(step_size, Tensor):
        if (
            step_size.numel() != 1
            or step_size.dtype == torch.bool
            or step_size.dtype.is_complex
        ):
            raise TypeError(
                f"step_size tensor must be a single-element real tensor, got shape {tuple(step_size.shape)} and dtype {step_size.dtype}."
            )
        if not _is_in_transform(step_size):
            val = float(step_size.detach().item())
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"step_size must be positive and finite, got {val}.")
        step_size = step_size.to(device=device)
        return step_size.reshape(()) if step_size.ndim > 0 else step_size
    if isinstance(step_size, np.ndarray):
        if step_size.size != 1 or step_size.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"step_size array must be a single-element real array, got shape {step_size.shape} and dtype {step_size.dtype}."
            )
        val = float(step_size.item())
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"step_size must be positive and finite, got {val}.")
        return val
    if isinstance(step_size, bool) or not isinstance(step_size, numbers.Real):
        raise TypeError(
            f"step_size must be a positive real number or None, got {type(step_size).__name__}."
        )
    try:
        val = float(step_size)
    except OverflowError as exc:
        raise ValueError(
            f"step_size must be positive and finite, got {step_size}."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"step_size must be positive and finite, got {step_size}.")
    return val


def _validate_one_tolerance(
    value: object, name: str, *, allow_tuple: bool = True
) -> Tuple[Any, bool]:
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be a non-negative finite real number, tensor, array, or tuple, got bool."
        )
    if isinstance(value, Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise TypeError(
                f"{name} tensor must have a real numeric dtype, got {value.dtype}."
            )
        if value.numel() == 0:
            raise ValueError(f"{name} tensor must be non-empty.")
        if not _is_in_transform(value):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must contain only finite values.")
            if not bool((value >= 0).all()):
                raise ValueError(f"{name} must be non-negative.")
            return value, bool((value == 0).all())
        return value, False
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("b", "c") or not np.issubdtype(value.dtype, np.number):
            raise TypeError(
                f"{name} array must have a real numeric dtype, got {value.dtype}."
            )
        if value.size == 0:
            raise ValueError(f"{name} array must be non-empty.")
        if not bool(np.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values.")
        if not bool((value >= 0).all()):
            raise ValueError(f"{name} must be non-negative.")
        is_zero = bool((value == 0).all())
        return (float(value.item()) if value.ndim == 0 else value), is_zero
    if allow_tuple and isinstance(value, tuple):
        if len(value) == 0:
            raise ValueError(f"{name} tuple must be non-empty.")
        items = []
        zeros = []
        for elem in value:
            v_i, z_i = _validate_one_tolerance(elem, name, allow_tuple=False)
            items.append(v_i)
            zeros.append(z_i)
        return tuple(items), all(zeros)
    if not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a non-negative finite real number, tensor, array, or tuple, got {type(value).__name__}."
        )
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be non-negative and finite, got {value}."
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value}.")
    return val, val == 0.0


def _tolerance_zero_mask(value: Any) -> Optional[Union[bool, Tensor]]:
    if isinstance(value, Tensor):
        if _is_in_transform(value):
            return None
        return value.detach().cpu() == 0
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value == 0, device="cpu")
    return float(value) == 0.0


def _check_tolerance_pair_nonzero(a_item: Any, r_item: Any) -> None:
    a_mask = _tolerance_zero_mask(a_item)
    r_mask = _tolerance_zero_mask(r_item)
    if a_mask is None or r_mask is None:
        return
    if isinstance(a_mask, bool) and isinstance(r_mask, bool):
        if a_mask and r_mask:
            raise ValueError("atol and rtol cannot both be zero.")
        return
    a_t = (
        torch.tensor(a_mask, dtype=torch.bool, device="cpu")
        if isinstance(a_mask, bool)
        else a_mask
    )
    r_t = (
        torch.tensor(r_mask, dtype=torch.bool, device="cpu")
        if isinstance(r_mask, bool)
        else r_mask
    )
    try:
        both_zero = a_t & r_t
    except RuntimeError as exc:
        raise ValueError(
            f"atol and rtol shapes are not broadcast-compatible: {tuple(a_t.shape)} vs {tuple(r_t.shape)}."
        ) from exc
    if bool(both_zero.any()):
        raise ValueError("atol and rtol cannot both be zero at the same coordinate.")


def _is_scalar_tol_elem(elem: Any) -> bool:
    if isinstance(elem, float):
        return True
    if isinstance(elem, Tensor):
        return elem.numel() == 1
    if isinstance(elem, np.ndarray):
        return elem.size == 1
    return False


def _normalize_single_state_tol(val: Any, name: str) -> Any:
    if not isinstance(val, tuple):
        return val
    if len(val) == 1:
        return val[0]
    if all(_is_scalar_tol_elem(elem) for elem in val):
        if all(isinstance(elem, np.ndarray) for elem in val) and (
            len({elem.shape for elem in val}) == 1
        ):
            # Same-shape ndarray tuples keep the 1.0.10 conversion (as
            # torch.tensor(tuple) in torchdiffeq): (1,)-shaped arrays give (N, 1),
            # one tolerance per batch row.
            return torch.as_tensor(
                np.asarray(val, dtype=np.float64), dtype=torch.float64, device="cpu"
            )
        items = [
            (
                elem.detach().to(device="cpu", dtype=torch.float64).reshape(())
                if isinstance(elem, Tensor)
                else torch.tensor(
                    float(elem.item()) if isinstance(elem, np.ndarray) else float(elem),
                    dtype=torch.float64,
                    device="cpu",
                )
            )
            for elem in val
        ]
        return torch.stack(items)
    raise ValueError(
        f"{name} tuple for single-tensor state must contain scalar values or have length 1."
    )


def _validate_tolerances(
    atol: Any, rtol: Any, *, expected_tuple_len: Optional[int]
) -> Tuple[Any, Any]:
    atol_v, _ = _validate_one_tolerance(atol, "atol")
    rtol_v, _ = _validate_one_tolerance(rtol, "rtol")
    if expected_tuple_len is None:
        atol_v = _normalize_single_state_tol(atol_v, "atol")
        rtol_v = _normalize_single_state_tol(rtol_v, "rtol")
        _check_tolerance_pair_nonzero(atol_v, rtol_v)
        return atol_v, rtol_v
    if isinstance(atol_v, tuple) and len(atol_v) != expected_tuple_len:
        raise ValueError(
            f"atol tuple must have length {expected_tuple_len}, got {len(atol_v)}."
        )
    if isinstance(rtol_v, tuple) and len(rtol_v) != expected_tuple_len:
        raise ValueError(
            f"rtol tuple must have length {expected_tuple_len}, got {len(rtol_v)}."
        )

    def _as_state_seq(tol_val: Any) -> Tuple[Any, ...]:
        if isinstance(tol_val, tuple):
            return tol_val
        if (
            isinstance(tol_val, (Tensor, np.ndarray))
            and tol_val.ndim >= 1
            and len(tol_val) == expected_tuple_len
        ):
            return tuple(tol_val[i] for i in range(expected_tuple_len))
        return (tol_val,) * expected_tuple_len

    for tol_name, tol_val in (("atol", atol_v), ("rtol", rtol_v)):
        if isinstance(tol_val, (Tensor, np.ndarray)) and tol_val.ndim >= 1:
            if tol_val.ndim != 1 or len(tol_val) != expected_tuple_len:
                raise ValueError(
                    f"{tol_name} iterable for augmented state must be 1-D with length "
                    f"{expected_tuple_len}, got shape {tuple(tol_val.shape)}."
                )
    if (
        isinstance(atol_v, tuple)
        or isinstance(rtol_v, tuple)
        or (isinstance(atol_v, (Tensor, np.ndarray)) and atol_v.ndim >= 1)
        or (isinstance(rtol_v, (Tensor, np.ndarray)) and rtol_v.ndim >= 1)
    ):
        for a_i, r_i in zip(_as_state_seq(atol_v), _as_state_seq(rtol_v), strict=True):
            _check_tolerance_pair_nonzero(a_i, r_i)
    else:
        _check_tolerance_pair_nonzero(atol_v, rtol_v)
    return atol_v, rtol_v


_ADAPTIVE_METHODS = frozenset(
    {"dopri5", "dopri8", "bosh3", "fehlberg2", "adaptive_heun", "scipy_solver"}
)
# Explicit fixed-grid solvers in torchdiffeq that completely ignore atol/rtol
# (unlike implicit_adams/fixed_adams, which use rtol/atol for Adams-Moulton iteration).
_TOLERANCE_FREE_METHODS = frozenset(
    {"euler", "midpoint", "rk4", "heun2", "heun3", "explicit_adams"}
)


_ADAPTIVE_RK_METHODS = frozenset(
    {"dopri8", "dopri5", "bosh3", "fehlberg2", "adaptive_heun"}
)


class _AdaptiveProgressGuard(torch.nn.Module):
    """Enforce ``torchdiffeq`` RK adaptive underflow/finiteness checks under ``python -O``.

    ``torchdiffeq``'s ``RKAdaptiveStepsizeODESolver`` checks ``t0 + dt > t0`` and
    ``torch.isfinite(y0).all()`` with ``assert`` immediately after invoking
    ``callback_step(t0, y0, dt)`` in internal ``float64`` step coordinates.
    Wrapping concrete eager adaptive RK calls under ``not __debug__`` raises
    ``FloatingPointError`` on step-size underflow or non-finite states without
    false positives on valid small-step float32-grid integrations or
    ``scipy_solver``, and with zero overhead or host syncs in normal Python.
    """

    def __init__(self, func: Callable[..., Any], *, descending: bool = False) -> None:
        super().__init__()
        self.func = func
        self.descending = descending

    def callback_step(self, t0: Tensor, y0: Any, dt: Tensor) -> None:
        if _is_in_transform(t0) or (
            t0.is_cuda and torch.cuda.is_current_stream_capturing()
        ):
            return
        # For descending grids, torchdiffeq._ReverseFunc negates internal t0 back to
        # user coordinates before callback_step while keeping dt positive; undo the
        # sign flip so the progress test matches torchdiffeq's internal float64 check
        # even at power-of-2 boundaries where ULP(t+) != ULP(t-).
        t_check = -t0 if self.descending else t0
        if not bool((t_check + dt > t_check).item()):
            raise FloatingPointError(
                f"Adaptive ODE solver step size underflowed at t={float(t0.detach())}, "
                f"dt={float(dt.detach())}; the velocity is likely non-finite (NaN/inf)."
            )
        if isinstance(y0, Tensor):
            if not bool(torch.isfinite(y0).all().item()):
                raise FloatingPointError(
                    f"Adaptive ODE solver encountered non-finite state at t={float(t0.detach())}."
                )
        elif isinstance(y0, (tuple, list)):
            for item in y0:
                if isinstance(item, Tensor) and not bool(
                    torch.isfinite(item).all().item()
                ):
                    raise FloatingPointError(
                        f"Adaptive ODE solver encountered non-finite state at t={float(t0.detach())}."
                    )

    def forward(self, t: Tensor, y: Any) -> Any:
        return self.func(t, y)


def _check_initial_adaptive_scale(
    atol_v: Any, rtol_v: Any, y_init: Tuple[Tensor, ...], method: str
) -> None:
    """Reject zero initial error scale ``atol + |y0| * rtol == 0`` on adaptive solvers."""
    effective_method = "dopri5" if method is None else method
    if effective_method not in _ADAPTIVE_METHODS:
        return

    def _unpack(tol_val: Any) -> Tuple[Any, ...]:
        if isinstance(tol_val, tuple):
            return tol_val
        if (
            len(y_init) > 1
            and isinstance(tol_val, (Tensor, np.ndarray))
            and tol_val.ndim >= 1
            and len(tol_val) == len(y_init)
        ):
            return tuple(tol_val[i] for i in range(len(y_init)))
        return (tol_val,) * len(y_init)

    a_seq = _unpack(atol_v)
    r_seq = _unpack(rtol_v)
    for idx, (a_i, _r_i, y_i) in enumerate(zip(a_seq, r_seq, y_init, strict=True)):
        if y_i.numel() == 0 or _is_in_transform(y_i):
            continue
        a_m = _tolerance_zero_mask(a_i)
        if a_m is None or a_m is False:
            continue
        if isinstance(a_m, Tensor) and not bool(a_m.any()):
            continue
        y_zero = y_i.detach() == 0
        if a_m is True:
            has_zero = bool(y_zero.any())
        else:
            a_dev = a_m.to(device=y_i.device)
            if len(y_init) > 1 and a_dev.ndim == 1 and a_dev.numel() == y_zero.numel():
                has_zero = bool((a_dev & y_zero.reshape(-1)).any())
            else:
                try:
                    has_zero = bool((a_dev & y_zero).any())
                except RuntimeError:
                    if a_dev.numel() == y_zero.numel():
                        has_zero = bool((a_dev.reshape(-1) & y_zero.reshape(-1)).any())
                    else:
                        continue
        if has_zero:
            part = "augmented log_det" if idx == 1 else "state"
            raise ValueError(
                f"Adaptive solver {method!r} requires positive initial error scale "
                f"(atol + |y0| * rtol > 0) for {part}; got atol == 0 where y0 == 0."
            )


# torchdiffeq's ``explicit_adams`` defaults to ``max_order=12``; Adams-Bashforth of
# that order is unstable for typical step sizes (errors grow with more steps), so
# use the stable fourth-order variant (``max_order=5`` keeps 4 history terms).
_EXPLICIT_ADAMS_MAX_ORDER = 5


def _ode_options(
    method: str, step_size: Optional[Union[float, Tensor]]
) -> dict[str, Any]:
    opts: dict[str, Any] = {"step_size": step_size} if step_size is not None else {}
    if method == "explicit_adams":
        opts["max_order"] = _EXPLICIT_ADAMS_MAX_ORDER
    return opts


def _promote_ode_time_grid(
    time_grid: Tensor,
    device: torch.device,
    state_dtype: Optional[torch.dtype] = None,
) -> Tensor:
    # Avoid torch.promote_types (unsupported by PyTorch 2.1 Dynamo), and build
    # fixed-step grids in float64 for float64 states (matching SDESolver).
    t_dtype = (
        torch.float64
        if time_grid.dtype == torch.float64 or state_dtype == torch.float64
        else torch.float32
    )
    return time_grid.to(device=device, dtype=t_dtype)


def _validate_method_for_empty(method: str) -> None:
    if _ODEINT_SOLVERS is not None and method not in _ODEINT_SOLVERS:
        raise ValueError(
            f"Invalid method {method!r}. Must be one of {sorted(_ODEINT_SOLVERS.keys())}."
        )


def _validate_time_grid_values(time_grid: Tensor) -> None:
    if not time_grid.is_floating_point():
        raise TypeError(
            f"time_grid must have a floating-point dtype, got {time_grid.dtype}."
        )
    if _is_in_transform(time_grid):
        return
    ok = torch.isfinite(time_grid).all()
    if time_grid.numel() > 1:
        diffs = time_grid[1:] - time_grid[:-1]
        ok = ok & ((diffs > 0).all() | (diffs < 0).all())
    if not bool(ok):
        if not bool(torch.isfinite(time_grid).all()):
            raise ValueError("time_grid must contain only finite values.")
        raise ValueError("time_grid must be strictly monotonic.")


class ODESolver(Solver):
    """A class to solve ordinary differential equations (ODEs) using a specified velocity model.

    This class utilizes a velocity field model to solve ODEs over a given time grid using numerical ode solvers.

    Args:
        velocity_model (Union[ModelWrapper, Callable]): a velocity field model receiving :math:`(x,t)` and returning :math:`u_t(x)`
    """

    def __init__(self, velocity_model: Union[ModelWrapper, Callable]):
        super().__init__()
        self.velocity_model = velocity_model

    def _integrate_with_divergence(
        self,
        x_start: Tensor,
        step_size: Optional[Union[float, Tensor]],
        method: str,
        atol: _Tolerance,
        rtol: _Tolerance,
        time_grid: Tensor,
        exact_divergence: bool,
        enable_grad: bool,
        allow_unused_x: bool,
        batched_divergence: bool,
        model_extras: dict,
        narrow_t_to_state: bool = False,
    ) -> Tuple[Tensor, Tensor, torch.dtype]:
        if type(allow_unused_x) is not bool:
            raise TypeError(
                f"allow_unused_x must be a bool, got {type(allow_unused_x).__name__}."
            )
        if x_start.ndim < 2:
            raise ValueError(
                f"Likelihood computation requires batched states with at least 2 dimensions (B, D, ...), got shape {tuple(x_start.shape)}."
            )
        if (
            not (_is_compiling() and x_start.numel() == 0)
            and torch.is_inference_mode_enabled()
        ):
            raise RuntimeError(
                "Likelihood computation requires autograd for divergence; "
                "use torch.no_grad() instead of torch.inference_mode()."
            )
        state_dtype = x_start.dtype
        compute_dtype = (
            torch.float32
            if state_dtype in (torch.float16, torch.bfloat16)
            else state_dtype
        )

        if x_start.numel() == 0:
            _validate_method_for_empty(method)
            with torch.set_grad_enabled(enable_grad):
                x_init_compute = (
                    x_start.to(dtype=compute_dtype)
                    if state_dtype != compute_dtype
                    else x_start
                )
                if enable_grad and (
                    x_init_compute.requires_grad or time_grid.requires_grad
                ):
                    t_zero = (
                        time_grid.to(device=x_start.device, dtype=compute_dtype).sum()
                        * 0.0
                        if time_grid.requires_grad
                        else 0.0
                    )
                    x_init_compute = x_init_compute + t_zero
                elif not enable_grad:
                    x_init_compute = x_init_compute.detach()
                sol = (
                    x_init_compute.unsqueeze(0)
                    .expand(time_grid.numel(), *x_start.shape)
                    .clone()
                )
                log_det = torch.zeros(
                    (time_grid.numel(), x_start.shape[0]),
                    device=x_start.device,
                    dtype=compute_dtype,
                )
            return sol, log_det, compute_dtype

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (
                torch.randn(x_start.shape, device=x_start.device, dtype=compute_dtype)
                < 0
            ).to(dtype=compute_dtype) * 2.0 - 1.0

        def ode_func(x: Tensor, t: Tensor) -> Tensor:
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(
            t: Tensor, states: Tuple[Tensor, Tensor]
        ) -> Tuple[Tensor, Tensor]:
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                if state_dtype != compute_dtype:
                    xt_model = xt.to(dtype=state_dtype)
                    t_model = t.to(dtype=state_dtype) if narrow_t_to_state else t
                else:
                    xt_model = xt
                    t_model = t
                ut = ode_func(xt_model, t_model)
                if ut.dtype != compute_dtype:
                    ut = ut.to(dtype=compute_dtype)

                if exact_divergence:
                    # Compute exact divergence over the flattened non-batch dimensions
                    ut_flat = ut.flatten(start_dim=1)
                    bsz, n_coords = ut_flat.shape
                    div = torch.zeros(bsz, device=xt.device, dtype=compute_dtype)
                    if allow_unused_x and not ut_flat.requires_grad:
                        pass
                    elif batched_divergence and n_coords > 1:
                        for start in range(0, n_coords, _EXACT_DIVERGENCE_CHUNK_SIZE):
                            end = min(start + _EXACT_DIVERGENCE_CHUNK_SIZE, n_coords)
                            k = end - start
                            basis = torch.zeros(
                                k,
                                n_coords,
                                device=ut_flat.device,
                                dtype=compute_dtype,
                            )
                            basis[:, start:end].fill_diagonal_(1.0)
                            grad_outputs = basis.unsqueeze(1).expand(k, bsz, n_coords)
                            grads = torch.autograd.grad(
                                ut_flat,
                                xt,
                                grad_outputs=grad_outputs,
                                retain_graph=enable_grad or (end < n_coords),
                                create_graph=enable_grad,
                                allow_unused=allow_unused_x,
                                is_grads_batched=True,
                            )[0]
                            if grads is None:
                                break
                            diag = grads.flatten(start_dim=2)[:, :, start:end].diagonal(
                                dim1=0, dim2=2
                            )
                            if not enable_grad:
                                diag = diag.detach()
                            div = div + diag.sum(dim=1)
                    else:
                        for i in range(n_coords):
                            need_retain = enable_grad or (i < n_coords - 1)
                            g = gradient(
                                ut_flat[:, i],
                                xt,
                                create_graph=enable_grad,
                                retain_graph=need_retain,
                                allow_unused=allow_unused_x,
                            )
                            g = g.flatten(start_dim=1)[:, i]
                            if not enable_grad:
                                g = g.detach()
                            div += g
                else:
                    # Compute Hutchinson divergence estimator E[z^T D_x(ut) z]
                    # via a direct VJP with grad_outputs=z (skipping forward/backward einsum).
                    # Flatten non-batch axes first so velocity models that return flattened
                    # (B, D) tensors for higher-rank states match z's shape.
                    grad_ut_dot_z = gradient(
                        ut.flatten(start_dim=1),
                        xt,
                        grad_outputs=z.flatten(start_dim=1),
                        create_graph=enable_grad,
                        allow_unused=allow_unused_x,
                    )
                    div = (grad_ut_dot_z * z).flatten(start_dim=1).sum(dim=1)

            if not enable_grad:
                ut = ut.detach()
                div = div.detach()
            return ut, div

        ode_opts = _ode_options(method, step_size)

        with torch.set_grad_enabled(enable_grad):
            x_init_compute = (
                x_start.to(dtype=compute_dtype)
                if state_dtype != compute_dtype
                else x_start
            )
            y_init = (
                x_init_compute,
                torch.zeros(
                    x_start.shape[0], device=x_start.device, dtype=compute_dtype
                ),
            )
            _check_initial_adaptive_scale(atol, rtol, y_init, method)
            use_progress_guard = (
                not __debug__
                and method in _ADAPTIVE_RK_METHODS
                and not _is_in_transform(x_start)
                and not _is_in_transform(time_grid)
            )
            sol, log_det = odeint(
                (
                    _AdaptiveProgressGuard(
                        dynamics_func,
                        descending=bool((time_grid[0] > time_grid[-1]).item()),
                    )
                    if use_progress_guard
                    else dynamics_func
                ),
                y_init,
                _promote_ode_time_grid(time_grid, x_start.device, compute_dtype),
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        return sol, log_det, compute_dtype

    @staticmethod
    def _validate_log_p0(source_log_p: Tensor, batch_size: int) -> Tensor:
        if source_log_p.shape == (batch_size,):
            return source_log_p
        if batch_size == 1 and source_log_p.ndim == 0:
            return source_log_p.reshape(1)
        raise ValueError(
            f"log_p0 must return shape {(batch_size,)}, got {tuple(source_log_p.shape)}."
        )

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: _Tolerance = 1e-5,
        rtol: _Tolerance = 1e-5,
        time_grid: Optional[Tensor] = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: None = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras: Any,
    ) -> Tensor: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: _Tolerance = 1e-5,
        rtol: _Tolerance = 1e-5,
        time_grid: Optional[Tensor] = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        *,
        log_p0: Callable[[Tensor], Tensor],
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras: Any,
    ) -> Tuple[Tensor, Tensor]: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str,
        atol: _Tolerance,
        rtol: _Tolerance,
        time_grid: Optional[Tensor],
        return_intermediates: bool,
        enable_grad: bool,
        log_p0: Callable[[Tensor], Tensor],
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras: Any,
    ) -> Tuple[Tensor, Tensor]: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: _Tolerance = 1e-5,
        rtol: _Tolerance = 1e-5,
        time_grid: Optional[Tensor] = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: Optional[Callable[[Tensor], Tensor]] = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras: Any,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]: ...

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: _Tolerance = 1e-5,
        rtol: _Tolerance = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: Optional[Callable[[Tensor], Tensor]] = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras: Any,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        r"""Solve the ODE with the velocity field.

        Example:

        .. code-block:: python

            import torch
            from flow_matching.utils import ModelWrapper
            from flow_matching.solver import ODESolver

            class DummyModel(ModelWrapper):
                def __init__(self):
                    super().__init__(torch.nn.Identity())

                def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                    return torch.ones_like(x) * 3.0 * t**2

            velocity_model = DummyModel()
            solver = ODESolver(velocity_model=velocity_model)
            x_init = torch.tensor([0.0, 0.0])
            step_size = 0.001
            time_grid = torch.tensor([0.0, 1.0])

            result = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid)

        Args:
            x_init (Tensor): initial conditions (e.g., source samples :math:`X_0 \sim p`). Shape: [batch_size, ...].
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]): The step size (a positive real scalar or single-element real Tensor/ndarray). Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". Fixed-step Adams methods (``"explicit_adams"``, ``"implicit_adams"``, ``"fixed_adams"``) assume uniform step spacing evenly dividing the integration interval; nonuniform explicit grids or shortened final steps may lose order of accuracy under ``torchdiffeq``'s equal-step coefficients. For a complete list, see torchdiffeq.
            atol (_Tolerance): Absolute tolerance (real scalar, tensor, array, or tuple), used for adaptive step solvers. When ``log_p0`` is None, a tuple of scalars becomes a 1-D tensor of shape ``(N,)`` that broadcasts against the last axis of ``x_init``, except that a tuple of same-shape 1-element arrays keeps the 1.0.10 conversion (shape ``(N, 1)`` for ``(1,)``-shaped arrays, one tolerance per batch row). When ``log_p0`` is provided, a tensor or array must be 0-D or 1-D with 2 entries (state and log-likelihood tolerances).
            rtol (_Tolerance): Relative tolerance (real scalar, tensor, array, or tuple), used for adaptive step solvers. Tuples follow the same rules as ``atol``. When ``log_p0`` is provided, a tensor or array must be 0-D or 1-D with 2 entries (state and log-likelihood tolerances).
            time_grid (Optional[Tensor]): The process is solved in the interval [min(time_grid), max(time_grid)] and if step_size is None with a fixed-step solver then time discretization is set by time_grid (adaptive solvers choose their own internal steps). May specify a descending time_grid to solve in the reverse direction (when ``log_p0`` is None). When ``log_p0`` is provided, must start at 0.0 and end at 1.0. Defaults to ``None``, which uses ``torch.tensor([0.0, 1.0])`` in the default dtype that was set when ``flow_matching.solver`` was imported (``float32`` unless ``torch.set_default_dtype`` was called before the import).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            log_p0 (Optional[Callable[[Tensor], Tensor]]): Optional log probability function of the source distribution at :math:`t=0`. When provided, returns ``(samples, log_likelihood)``. Defaults to None.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator when ``log_p0`` is provided. Exact divergence assumes independent batch elements (each output sample depends only on its own input sample, not cross-batch ops such as batch-mean subtraction or BatchNorm in training mode). Defaults to False.
            allow_unused_x (bool): If True, allows x-independent velocity fields (zero spatial Jacobian) when ``log_p0`` is provided instead of raising ``RuntimeError``. Defaults to False.
            batched_divergence (bool): If True and ``exact_divergence=True`` when ``log_p0`` is provided, computes coordinate VJPs in chunks using ``torch.autograd.grad(..., is_grads_batched=True)``. Faster on dense neural networks; requires ops compatible with batched VJPs (not sparse tensors or non-vmappable hooks). Defaults to False.
            preserve_time_dtype (Optional[bool]): Controls the dtype of scalar step times ``t`` passed to ``velocity_model`` for floating-point states (including ``float16``/``bfloat16`` states integrated in ``float32``). If ``None`` (default), matches ``x.dtype`` in non-half sampling (keeping promoted ``float64`` states paired with ``float64`` ``t``), uses ``x_init.dtype`` in likelihood paths and before widening in half-precision sampling, and uses ``float32`` once ``widen_model_input=True`` widens a half-precision ``x_model`` (even if a ``float64`` grid or velocity promotes ``x_model`` further); ``False`` always casts ``t`` to ``x_init.dtype``; ``True`` always keeps ``t`` in the ``float32``/``float64`` integration dtype. Note that half precision can round interior times near endpoints (e.g. ``bfloat16(0.999) == 1.0``), so pass ``preserve_time_dtype=True`` when high-precision stage times or gradients with respect to ``time_grid`` / ``step_size`` are required, and note that ``float16``/``bfloat16`` states accumulate in ``float32`` until cast back on return. Defaults to None.
            widen_model_input (bool): When integrating ``float16``/``bfloat16`` states in ``float32`` during plain sampling (``log_p0 is None``), controls whether ``x`` passed to ``velocity_model`` widens to ``float32`` after Step 0 if the model returns a wider dtype. Set ``False`` for half-precision models (such as ``nn.Linear.half()``) that require half-precision inputs even when returning ``float32``. Defaults to True.
            **model_extras (Any): Additional input for the model.

        Note:
            If ``velocity_model`` uses CUDA graphs (for example
            ``torch.compile(..., mode="reduce-overhead")``), return a fresh
            tensor from each call (such as ``out.clone()``) when using
            multi-stage methods that hold earlier stage outputs across calls
            (for example ``"rk4"`` and ``"dopri5"``). Under ``python -O``, adaptive RK methods raise ``FloatingPointError`` on concrete eager calls if the step size underflows or the state becomes non-finite (the guard is disabled under ``torch.compile`` and functorch transforms). When ``enable_grad=True`` or ``log_p0`` is provided, do not call ``sample`` inside ``torch.inference_mode()``, as inference mode disables autograd overrides.

        Raises:
            TypeError: If ``x_init`` is not a floating-point or complex ``Tensor`` (or is complex when ``log_p0`` is provided),
                ``return_intermediates``, ``enable_grad``, ``exact_divergence``,
                ``allow_unused_x``, ``batched_divergence``, or ``widen_model_input`` is not a ``bool``, ``preserve_time_dtype`` is neither ``bool`` nor ``None``,
                ``step_size`` is a ``bool``, non-real value, or empty/multi-element
                tensor or array, ``atol`` or ``rtol`` (for adaptive or implicit-Adams methods) is a ``bool`` or has a non-real type or dtype, or ``time_grid`` is neither ``None`` nor a floating-point ``Tensor``.
            ValueError: If ``step_size`` is non-positive or non-finite, ``atol``
                or ``rtol`` (for adaptive or implicit-Adams methods) is empty, negative, non-finite, or both are zero,
                ``time_grid`` is empty, non-1D, non-finite, or not strictly
                monotonic (when length > 1), ``log_p0`` is provided with
                ``x_init.ndim < 2``, or ``log_p0`` returns a shape that does not
                match the batch size.
            AssertionError: If ``log_p0`` is provided and ``time_grid`` does not start
                at 0.0 and end at 1.0.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The final sample (or trajectory when ``return_intermediates=True``), paired with ``log_likelihood`` when ``log_p0`` is provided.
        """
        if not isinstance(x_init, Tensor) or not (
            x_init.is_floating_point() or x_init.is_complex()
        ):
            dtype_desc = (
                x_init.dtype if isinstance(x_init, Tensor) else type(x_init).__name__
            )
            raise TypeError(
                f"x_init must be a floating-point or complex Tensor, got {dtype_desc}."
            )
        if log_p0 is not None and not x_init.is_floating_point():
            raise TypeError(
                f"x_init must be a floating-point Tensor when log_p0 is provided, got {x_init.dtype}."
            )
        if type(return_intermediates) is not bool:
            raise TypeError(
                f"return_intermediates must be a bool, got {type(return_intermediates).__name__}."
            )
        if type(enable_grad) is not bool:
            raise TypeError(
                f"enable_grad must be a bool, got {type(enable_grad).__name__}."
            )
        if type(exact_divergence) is not bool:
            raise TypeError(
                f"exact_divergence must be a bool, got {type(exact_divergence).__name__}."
            )
        if type(allow_unused_x) is not bool:
            raise TypeError(
                f"allow_unused_x must be a bool, got {type(allow_unused_x).__name__}."
            )
        if type(batched_divergence) is not bool:
            raise TypeError(
                f"batched_divergence must be a bool, got {type(batched_divergence).__name__}."
            )
        if preserve_time_dtype is not None and type(preserve_time_dtype) is not bool:
            raise TypeError(
                f"preserve_time_dtype must be a bool or None, got {type(preserve_time_dtype).__name__}."
            )
        if type(widen_model_input) is not bool:
            raise TypeError(
                f"widen_model_input must be a bool, got {type(widen_model_input).__name__}."
            )
        effective_method = "dopri5" if method is None else method
        if effective_method not in _TOLERANCE_FREE_METHODS:
            atol, rtol = _validate_tolerances(
                atol, rtol, expected_tuple_len=2 if log_p0 is not None else None
            )
        else:
            atol, rtol = 1e-5, 1e-5
        with torch.set_grad_enabled(enable_grad):
            step_size_val = _validate_step_size(step_size, x_init.device)
        if time_grid is None:
            # A factory op: no host-to-device copy, and autocast does not apply
            # (CPU autocast promotes torch.cat and rejects mixed half dtypes).
            time_grid = torch.linspace(
                0.0, 1.0, 2, dtype=_DEFAULT_TIME_GRID_DTYPE, device=x_init.device
            )
            default_time_grid = True
        else:
            if not isinstance(time_grid, Tensor):
                raise TypeError(
                    f"time_grid must be a Tensor or None, got {type(time_grid).__name__}."
                )
            if time_grid.ndim != 1 or time_grid.numel() == 0:
                raise ValueError(
                    f"time_grid must be a non-empty 1-D tensor, got shape {tuple(time_grid.shape)}."
                )
            _validate_time_grid_values(time_grid)
            default_time_grid = False
        if log_p0 is not None:
            # Skip the data-dependent endpoint check only for empty states under
            # transforms (no integration runs) or default [0.0, 1.0]; keep it under torch.compile otherwise.
            if (
                not default_time_grid
                and not (_is_in_transform(time_grid) and x_init.numel() == 0)
                and not (time_grid[0] == 0.0 and time_grid[-1] == 1.0)
            ):
                msg = (
                    "Time grid must start at 0.0 and end at 1.0 when computing likelihoods during sampling."
                    if _is_compiling()
                    else f"Time grid must start at 0.0 and end at 1.0 when computing likelihoods during sampling. Got {time_grid}"
                )
                raise AssertionError(msg)
            state_dtype = x_init.dtype
            narrow_t = preserve_time_dtype is not True
            sol, log_det, compute_dtype = self._integrate_with_divergence(
                x_start=x_init,
                step_size=step_size_val,
                method=effective_method,
                atol=atol,
                rtol=rtol,
                time_grid=time_grid,
                exact_divergence=exact_divergence,
                enable_grad=enable_grad,
                allow_unused_x=allow_unused_x,
                batched_divergence=batched_divergence,
                model_extras=model_extras,
                narrow_t_to_state=narrow_t,
            )
            with torch.set_grad_enabled(enable_grad):
                x_source = (
                    x_init.to(dtype=compute_dtype)
                    if state_dtype != compute_dtype
                    else x_init
                )
                source_log_p = self._validate_log_p0(log_p0(x_source), x_init.shape[0])
                log_likelihood = source_log_p - log_det[-1]
                returned = sol if return_intermediates else sol[-1]
                if state_dtype != compute_dtype:
                    returned = returned.to(dtype=state_dtype)
            return returned, log_likelihood

        state_dtype = x_init.dtype
        compute_dtype = (
            torch.float32
            if state_dtype in (torch.float16, torch.bfloat16)
            else state_dtype
        )

        if x_init.numel() == 0:
            _validate_method_for_empty(effective_method)
            with torch.set_grad_enabled(enable_grad):
                x_empty = x_init
                if enable_grad and (x_empty.requires_grad or time_grid.requires_grad):
                    t_zero = (
                        time_grid.to(device=x_init.device, dtype=x_init.dtype).sum()
                        * 0.0
                        if time_grid.requires_grad
                        else 0.0
                    )
                    x_empty = x_empty + t_zero
                elif not enable_grad:
                    x_empty = x_empty.detach()
                if return_intermediates:
                    return (
                        x_empty.unsqueeze(0)
                        .expand(time_grid.numel(), *x_init.shape)
                        .clone()
                    )
                return x_empty.clone()

        if state_dtype != compute_dtype:
            saw_wider_velocity = False

            def ode_func(t: Tensor, x: Tensor) -> Tensor:
                nonlocal saw_wider_velocity
                x_model = (
                    x
                    if (saw_wider_velocity and widen_model_input)
                    else x.to(dtype=state_dtype)
                )
                if preserve_time_dtype is True:
                    t_model = t
                elif preserve_time_dtype is False:
                    t_model = t if t.dtype == state_dtype else t.to(dtype=state_dtype)
                else:
                    t_dt = (
                        compute_dtype if x_model.dtype != state_dtype else state_dtype
                    )
                    t_model = t if t.dtype == t_dt else t.to(dtype=t_dt)
                ut = self.velocity_model(
                    x=x_model,
                    t=t_model,
                    **model_extras,
                )
                if isinstance(ut, Tensor):
                    if widen_model_input and ut.dtype != state_dtype:
                        saw_wider_velocity = True
                    if ut.dtype in (torch.float16, torch.bfloat16):
                        return ut.to(dtype=compute_dtype)
                return ut

        elif state_dtype.is_floating_point and preserve_time_dtype is False:

            def ode_func(t: Tensor, x: Tensor) -> Tensor:
                t_model = t if t.dtype == state_dtype else t.to(dtype=state_dtype)
                return self.velocity_model(x=x, t=t_model, **model_extras)

        elif state_dtype.is_floating_point and preserve_time_dtype is None:

            def ode_func(t: Tensor, x: Tensor) -> Tensor:
                t_model = t if t.dtype == x.dtype else t.to(dtype=x.dtype)
                return self.velocity_model(x=x, t=t_model, **model_extras)

        else:

            def ode_func(t: Tensor, x: Tensor) -> Tensor:
                return self.velocity_model(x=x, t=t, **model_extras)

        ode_opts = _ode_options(effective_method, step_size_val)

        with torch.set_grad_enabled(enable_grad):
            x_start = (
                x_init.to(dtype=compute_dtype)
                if state_dtype != compute_dtype
                else x_init
            )
            _check_initial_adaptive_scale(atol, rtol, (x_start,), effective_method)
            # Approximate ODE solution with numerical ODE solver
            use_progress_guard = (
                not __debug__
                and effective_method in _ADAPTIVE_RK_METHODS
                and not _is_in_transform(x_start)
                and not _is_in_transform(time_grid)
            )
            sol = odeint(
                (
                    _AdaptiveProgressGuard(
                        ode_func, descending=bool((time_grid[0] > time_grid[-1]).item())
                    )
                    if use_progress_guard
                    else ode_func
                ),
                x_start,
                _promote_ode_time_grid(time_grid, x_init.device, compute_dtype),
                method=effective_method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )
            # Select the final state while the requested grad mode is still active.
            returned = sol if return_intermediates else sol[-1]
            if state_dtype != compute_dtype:
                returned = returned.to(dtype=state_dtype)
            return returned

    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: _Tolerance = 1e-5,
        rtol: _Tolerance = 1e-5,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        **model_extras: Any,
    ) -> Tuple[Tensor, Tensor]:
        r"""Solve for log likelihood given a target sample at :math:`t=1`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x (unless ``allow_unused_x=True`` for x-independent translation fields).
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]): The step size (a positive real scalar or single-element real Tensor/ndarray). Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". Fixed-step Adams methods (``"explicit_adams"``, ``"implicit_adams"``, ``"fixed_adams"``) assume uniform step spacing evenly dividing the integration interval; nonuniform explicit grids or shortened final steps may lose order of accuracy under ``torchdiffeq``'s equal-step coefficients. For a complete list, see torchdiffeq.
            atol (_Tolerance): Absolute tolerance (real scalar, tensor, array, or tuple), used for adaptive step solvers. A tensor or array must be 0-D or 1-D with 2 entries (state and log-likelihood tolerances).
            rtol (_Tolerance): Relative tolerance (real scalar, tensor, array, or tuple), used for adaptive step solvers. A tensor or array must be 0-D or 1-D with 2 entries (state and log-likelihood tolerances).
            time_grid (Optional[Tensor]): If step_size is None with a fixed-step solver then time discretization is set by time_grid (adaptive solvers choose their own internal steps). Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to ``None``, which uses ``torch.tensor([1.0, 0.0])`` in the default dtype that was set when ``flow_matching.solver`` was imported (``float32`` unless ``torch.set_default_dtype`` was called before the import).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator. Exact divergence assumes independent batch elements (each output sample depends only on its own input sample, not cross-batch ops such as batch-mean subtraction or BatchNorm in training mode). Defaults to False.
            enable_grad (bool, optional): Whether to retain gradients through likelihood evaluation. Defaults to False.
            allow_unused_x (bool): If True, allows x-independent velocity fields (zero spatial Jacobian) instead of raising ``RuntimeError``. Defaults to False.
            batched_divergence (bool): If True and ``exact_divergence=True``, computes coordinate VJPs in chunks using ``torch.autograd.grad(..., is_grads_batched=True)``. Faster on dense neural networks; requires ops compatible with batched VJPs (not sparse tensors or non-vmappable hooks). Defaults to False.
            preserve_time_dtype (Optional[bool]): Controls the dtype of scalar step times ``t`` passed to ``velocity_model`` for floating-point states (including ``float16``/``bfloat16`` states integrated in ``float32``). If ``None`` (default), casts ``t`` to ``x_1.dtype`` so models receive matching dtypes out of the box; ``False`` always casts ``t`` to ``x_1.dtype``; ``True`` always keeps ``t`` in the ``float32``/``float64`` integration dtype. Note that half precision can round interior times near endpoints (e.g. ``bfloat16(0.999) == 1.0``) or overflow gradients with respect to ``time_grid`` / ``step_size``, so pass ``preserve_time_dtype=True`` when high-precision stage times or time gradients are required. Defaults to None.
            **model_extras (Any): Additional input for the model.

        Raises:
            TypeError: If ``x_1`` is not a floating-point ``Tensor``,
                ``return_intermediates``, ``enable_grad``, ``exact_divergence``,
                ``allow_unused_x``, or ``batched_divergence`` is not a ``bool``, ``preserve_time_dtype`` is neither ``bool`` nor ``None``,
                ``step_size`` is a ``bool``, non-real value, or empty/multi-element
                tensor or array, ``atol`` or ``rtol`` (for adaptive or implicit-Adams methods) is a ``bool`` or has a non-real type or dtype, or ``time_grid`` is neither ``None`` nor a floating-point ``Tensor``.
            ValueError: If ``step_size`` is non-positive or non-finite, ``atol``
                or ``rtol`` (for adaptive or implicit-Adams methods) is empty, negative, non-finite, or both are zero,
                ``time_grid`` is empty, non-1D, non-finite, or not strictly
                monotonic (when length > 1), ``x_1.ndim < 2``, or ``log_p0``
                returns a shape that does not match the batch size.
            AssertionError: If ``time_grid`` does not start at 1.0 and end at 0.0.

        Note:
            Under ``python -O``, adaptive RK methods raise ``FloatingPointError`` on concrete eager calls if the step size underflows or the state becomes non-finite (the guard is disabled under ``torch.compile`` and functorch transforms).

        Returns:
            Tuple[Tensor, Tensor]: Samples at time_grid (in ``x_1.dtype``) and log likelihood values of given x_1. When ``x_1`` is ``float16`` or ``bfloat16``, ``velocity_model`` receives half-precision ``x`` (and half-precision ``t`` unless ``preserve_time_dtype=True``), the samples keep ``x_1.dtype`` and the log likelihood is ``float32``; 1.0.10 evaluated the model on ``float32`` ``x`` and returned ``float32`` samples. Pass ``x_1.float()`` for that behavior, for example with a ``float32``-weight model.
        """
        if not isinstance(x_1, Tensor) or not x_1.is_floating_point():
            dtype_desc = x_1.dtype if isinstance(x_1, Tensor) else type(x_1).__name__
            raise TypeError(f"x_1 must be a floating-point Tensor, got {dtype_desc}.")
        if type(return_intermediates) is not bool:
            raise TypeError(
                f"return_intermediates must be a bool, got {type(return_intermediates).__name__}."
            )
        if type(enable_grad) is not bool:
            raise TypeError(
                f"enable_grad must be a bool, got {type(enable_grad).__name__}."
            )
        if type(exact_divergence) is not bool:
            raise TypeError(
                f"exact_divergence must be a bool, got {type(exact_divergence).__name__}."
            )
        if type(allow_unused_x) is not bool:
            raise TypeError(
                f"allow_unused_x must be a bool, got {type(allow_unused_x).__name__}."
            )
        if type(batched_divergence) is not bool:
            raise TypeError(
                f"batched_divergence must be a bool, got {type(batched_divergence).__name__}."
            )
        if preserve_time_dtype is not None and type(preserve_time_dtype) is not bool:
            raise TypeError(
                f"preserve_time_dtype must be a bool or None, got {type(preserve_time_dtype).__name__}."
            )
        effective_method = "dopri5" if method is None else method
        if effective_method not in _TOLERANCE_FREE_METHODS:
            atol, rtol = _validate_tolerances(atol, rtol, expected_tuple_len=2)
        else:
            atol, rtol = 1e-5, 1e-5
        with torch.set_grad_enabled(enable_grad):
            step_size_val = _validate_step_size(step_size, x_1.device)
        if time_grid is None:
            time_grid = torch.linspace(
                1.0, 0.0, 2, dtype=_DEFAULT_TIME_GRID_DTYPE, device=x_1.device
            )
            default_time_grid = True
        else:
            if not isinstance(time_grid, Tensor):
                raise TypeError(
                    f"time_grid must be a Tensor or None, got {type(time_grid).__name__}."
                )
            if time_grid.ndim != 1 or time_grid.numel() == 0:
                raise ValueError(
                    f"time_grid must be a non-empty 1-D tensor, got shape {tuple(time_grid.shape)}."
                )
            _validate_time_grid_values(time_grid)
            default_time_grid = False
        if (
            not default_time_grid
            and not (_is_in_transform(time_grid) and x_1.numel() == 0)
            and not (time_grid[0] == 1.0 and time_grid[-1] == 0.0)
        ):
            msg = (
                "Time grid must start at 1.0 and end at 0.0."
                if _is_compiling()
                else f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"
            )
            raise AssertionError(msg)

        state_dtype = x_1.dtype
        narrow_t = preserve_time_dtype is not True
        sol, log_det, compute_dtype = self._integrate_with_divergence(
            x_start=x_1,
            step_size=step_size_val,
            method=effective_method,
            atol=atol,
            rtol=rtol,
            time_grid=time_grid,
            exact_divergence=exact_divergence,
            enable_grad=enable_grad,
            allow_unused_x=allow_unused_x,
            batched_divergence=batched_divergence,
            model_extras=model_extras,
            narrow_t_to_state=narrow_t,
        )

        with torch.set_grad_enabled(enable_grad):
            x_source = sol[-1]
            source_log_p = self._validate_log_p0(log_p0(x_source), x_1.shape[0])
            log_likelihood = source_log_p + log_det[-1]
            returned = sol if return_intermediates else x_source
            if state_dtype != compute_dtype:
                returned = returned.to(dtype=state_dtype)
        return returned, log_likelihood
