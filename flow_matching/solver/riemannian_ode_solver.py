# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import math
import numbers
import sys
from typing import Callable, cast, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from flow_matching.solver.solver import Solver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import (
    geodesic,
    Manifold,
    PoincareBall,
    ProductManifold,
)


def _reproj_half_open_domain(manifold: Manifold, x: Tensor) -> Tensor:
    """Re-project narrowed fp16/bf16 points on open-domain manifolds (PoincareBall)."""
    if isinstance(manifold, PoincareBall):
        return manifold.projx(x)
    if isinstance(manifold, ProductManifold):
        parts = []
        offset = 0
        changed = False
        for m, dim in zip(manifold.manifolds, manifold.dims):
            chunk = x[..., offset : offset + dim]
            new_chunk = _reproj_half_open_domain(cast(Manifold, m), chunk)
            if new_chunk is not chunk:
                changed = True
            parts.append(new_chunk)
            offset += dim
        return torch.cat(parts, dim=-1) if changed else x
    return x


try:
    from tqdm import tqdm  # type: ignore[import-untyped]

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


def _torch_major_minor() -> Tuple[int, int]:
    parts = torch.__version__.split("+", 1)[0].split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    return (0, 0)


_CAN_QUERY_COMPILED_FUNCTORCH_DEPTH = _torch_major_minor() >= (2, 5)
_TORCH_IS_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", None)
# The omitted time_grid keeps the default dtype seen at import time, as the
# former module-level default tensor did.
_DEFAULT_TIME_GRID_DTYPE = torch.get_default_dtype()


def _is_abstract_or_proxy(tensor: Tensor) -> bool:
    if tensor.is_meta:
        return True
    sub = getattr(torch, "_subclasses", None)
    ft = getattr(sub, "fake_tensor", None) if sub is not None else None
    is_fake = getattr(ft, "is_fake", None) if ft is not None else None
    if is_fake is not None and is_fake(tensor):
        return True
    fx_mod = getattr(torch, "fx", None)
    exp = getattr(fx_mod, "experimental", None) if fx_mod is not None else None
    pt = getattr(exp, "proxy_tensor", None) if exp is not None else None
    get_mode = (
        getattr(pt, "get_proxy_mode", None)
        or getattr(pt, "get_innermost_proxy_mode", None)
        if pt is not None
        else None
    )
    if get_mode is not None:
        return get_mode() is not None
    pd = getattr(getattr(torch, "utils", None), "_python_dispatch", None)
    get_stack = (
        getattr(pd, "_get_current_dispatch_mode_stack", None)
        if pd is not None
        else None
    )
    modes = get_stack() if get_stack is not None else ()
    return any("ProxyTorchDispatchMode" in type(m).__name__ for m in modes)


class RiemannianODESolver(Solver):
    r"""Riemannian ODE solver on a manifold.

    Args:
        manifold (Manifold): the manifold to solve on.
        velocity_model (ModelWrapper): a velocity field model receiving :math:`(x,t)`
            and returning :math:`u_t(x)` which is assumed to lie on the tangent plane at ``x``.
    """

    def __init__(self, manifold: Manifold, velocity_model: ModelWrapper):
        super().__init__()
        self.manifold = manifold
        self.velocity_model = velocity_model

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        projx: bool = True,
        proju: bool = True,
        method: str = "euler",
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        verbose: bool = False,
        enable_grad: bool = False,
        preserve_time_dtype: Optional[bool] = None,
        widen_model_input: bool = True,
        **model_extras,
    ) -> Tensor:
        r"""Solve the ODE with ``velocity_model`` on the manifold.

        Args:
            x_init (Tensor): initial conditions (e.g., source samples :math:`X_0 \sim p`).
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]): The step size. If None, uses ``time_grid`` directly.
            projx (bool): Whether to project the point onto the manifold at each step. Defaults to True.
            proju (bool): Whether to project the vector field onto the tangent plane at each step. Defaults to True.
            method (str): One of ["euler", "midpoint", "rk4"]. Defaults to "euler".
            time_grid (Optional[Tensor], optional): The process is solved in the interval [min(time_grid), max(time_grid)] and if step_size is None then time discretization is set by the time grid. Defaults to ``None``, which uses ``torch.tensor([0.0, 1.0])`` in the default dtype that was set when ``flow_matching.solver`` was imported (``float32`` unless ``torch.set_default_dtype`` was called before the import).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            verbose (bool, optional): Whether to print progress bars. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            preserve_time_dtype (Optional[bool], optional): Controls the dtype of scalar step times ``t`` passed to ``velocity_model`` when integrating ``float16``/``bfloat16`` states in ``float32`` (for ``float64`` states, ``t`` is promoted to ``float64`` to match ``ODESolver`` and ``SDESolver``). If ``None`` (default), uses ``x_init.dtype`` while ``x_m`` is in ``x_init.dtype`` and ``float32`` once ``widen_model_input=True`` widens ``x_m`` (even if a ``float64`` grid or velocity promotes ``x_m`` further); ``False`` always casts ``t`` to ``x_init.dtype``; ``True`` preserves the ``float32``/``float64`` integration dtype (also promoting half-precision explicit ``time_grid`` to ``float32`` for any state dtype when ``step_size is None``). Note that half precision can round interior times near endpoints (e.g. ``bfloat16(0.999) == 1.0``), so pass ``preserve_time_dtype=True`` when high-precision stage times or gradients with respect to ``time_grid`` are required. Defaults to None.
            widen_model_input (bool, optional): When integrating ``float16``/``bfloat16`` states in ``float32``, controls whether ``x`` passed to ``velocity_model`` widens to ``float32`` after Step 0 if the model returns a wider dtype. Set ``False`` for half-precision models (such as ``nn.Linear.half()``) that require half-precision inputs even when returning ``float32``. Defaults to True.
            **model_extras: Additional input for the model.

        Note:
            If ``velocity_model`` uses CUDA graphs (for example
            ``torch.compile(..., mode="reduce-overhead")``), return a fresh
            tensor from each call (such as ``out.clone()``) when integrating
            with multi-stage methods that hold earlier stage outputs across
            model calls.

        Returns:
            Tensor: The sampled sequence. Defaults to returning samples at :math:`t=1`.

        Raises:
            AssertionError: If ``method`` is unknown or if ``step_size`` is not smaller
                than the integration interval.
            ImportError: To run in verbose mode, tqdm must be installed.
            TypeError: If ``x_init`` is not a real numeric ``Tensor``, any boolean
                flag is not a ``bool``, ``preserve_time_dtype`` is neither ``bool``
                nor ``None``, ``time_grid`` is neither ``None`` nor a real numeric ``Tensor``, or
                ``step_size`` is a boolean or not a real number.
            ValueError: If ``time_grid`` is 0-D, empty, has non-singleton trailing
                dimensions, or contains non-finite values where finite bounds are
                required, or if ``step_size`` is not finite and positive.
        """
        step_fns = {
            "euler": _euler_step,
            "midpoint": _midpoint_step,
            "rk4": _rk4_step,
        }
        if method not in step_fns:
            raise AssertionError(f"Unknown method {method}")
        step_fn = step_fns[method]
        if (
            not isinstance(x_init, Tensor)
            or x_init.dtype == torch.bool
            or x_init.dtype.is_complex
        ):
            dtype_desc = (
                x_init.dtype if isinstance(x_init, Tensor) else type(x_init).__name__
            )
            raise TypeError(f"x_init must be a real numeric Tensor, got {dtype_desc}.")
        for flag_name, flag_val in (
            ("projx", projx),
            ("proju", proju),
            ("return_intermediates", return_intermediates),
            ("verbose", verbose),
            ("enable_grad", enable_grad),
            ("widen_model_input", widen_model_input),
        ):
            if type(flag_val) is not bool:
                raise TypeError(
                    f"{flag_name} must be a bool, got {type(flag_val).__name__}."
                )
        if preserve_time_dtype is not None and type(preserve_time_dtype) is not bool:
            raise TypeError(
                f"preserve_time_dtype must be a bool or None, got {type(preserve_time_dtype).__name__}."
            )

        state_dtype = x_init.dtype
        promote_half = state_dtype in (torch.float16, torch.bfloat16)
        saw_wider_velocity = False

        if promote_half:

            def velocity_func(x, t):
                nonlocal saw_wider_velocity
                if saw_wider_velocity and widen_model_input:
                    x_m = x
                else:
                    x_m = x.to(dtype=state_dtype)
                    if projx:
                        x_m = _reproj_half_open_domain(self.manifold, x_m)
                if preserve_time_dtype is True:
                    t_m = t
                elif preserve_time_dtype is False:
                    t_m = t if t.dtype == state_dtype else t.to(dtype=state_dtype)
                else:
                    # Match x_m's accumulation dtype (state_dtype before widening,
                    # float32 once widen_model_input=True widens x_m) without promoting
                    # a float32 grid up to float64 or passing float64 t to float32 x_m.
                    t_dt = torch.float32 if x_m.dtype != state_dtype else state_dtype
                    t_m = t if t.dtype == t_dt else t.to(dtype=t_dt)
                vt = self.velocity_model(x=x_m, t=t_m, **model_extras)
                if isinstance(vt, Tensor):
                    if vt.dtype != state_dtype:
                        saw_wider_velocity = True
                    if vt.dtype in (torch.float16, torch.bfloat16):
                        return vt.to(dtype=torch.float32)
                return vt

        elif state_dtype.is_floating_point and preserve_time_dtype is not True:

            def velocity_func(x, t):
                # Match state_dtype (float64 states receive float64 t even on the
                # default float32 grid; float32 states receive float32 t even on a
                # float64 grid unless preserve_time_dtype=True).
                t_m = t if t.dtype == state_dtype else t.to(dtype=state_dtype)
                return self.velocity_model(x=x, t=t_m, **model_extras)

        else:

            def velocity_func(x, t):
                return self.velocity_model(x=x, t=t, **model_extras)

        # --- Factor this out.
        if time_grid is None:
            time_grid = torch.tensor(
                [0.0, 1.0], dtype=_DEFAULT_TIME_GRID_DTYPE, device="cpu"
            )
        elif not isinstance(time_grid, Tensor):
            raise TypeError(
                f"time_grid must be a Tensor or None, got {type(time_grid).__name__}."
            )
        if time_grid.dtype == torch.bool or time_grid.dtype.is_complex:
            raise TypeError(
                f"time_grid must have a real numeric dtype, got {time_grid.dtype}."
            )
        if time_grid.ndim == 0 or time_grid.numel() == 0:
            raise ValueError(
                f"time_grid must be non-empty with at least 1 dimension, got shape {tuple(time_grid.shape)}."
            )
        raw_time_grid = time_grid
        if time_grid.ndim > 1 and any(size != 1 for size in time_grid.shape[1:]):
            raise ValueError(
                f"time_grid must be 1-D or have singleton trailing dimensions, got shape {tuple(time_grid.shape)}."
            )
        time_grid_cpu_orig = (
            time_grid.detach().reshape(-1) if time_grid.device.type == "cpu" else None
        )
        with torch.set_grad_enabled(enable_grad):
            if time_grid.ndim > 1:
                time_grid = time_grid.reshape(-1)
            time_grid = torch.sort(
                time_grid.to(device=x_init.device), stable=True
            ).values

        if _TORCH_IS_COMPILING is not None:
            is_compiling = _TORCH_IS_COMPILING()
        else:
            # PyTorch < 2.3: compilation implies torch._dynamo is already imported.
            is_compiling = (
                "torch._dynamo" in sys.modules and torch._dynamo.is_compiling()
            )
        is_eager_concrete = not (
            is_compiling
            or torch.jit.is_tracing()
            or torch._C._functorch.is_functorch_wrapped_tensor(raw_time_grid)
            or torch._C._functorch.is_functorch_wrapped_tensor(time_grid)
            or torch._C._functorch.is_functorch_wrapped_tensor(x_init)
            or _is_abstract_or_proxy(raw_time_grid)
            or _is_abstract_or_proxy(x_init)
            or (time_grid.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        if is_eager_concrete:
            if time_grid_cpu_orig is None:
                time_grid_cpu_orig = raw_time_grid.detach().reshape(-1).to(device="cpu")
            if time_grid.dtype.is_floating_point and not bool(
                torch.isfinite(time_grid_cpu_orig).all()
            ):
                raise ValueError("time_grid must contain only finite values.")

        if step_size is None:
            # If step_size is None then set the t discretization to time_grid
            # (promoting half-precision grids to float32 when preserve_time_dtype=True
            # so midpoint/RK4 stage times t0 + c*dt do not round to endpoints).
            with torch.set_grad_enabled(enable_grad):
                if (
                    state_dtype == torch.float64
                    and time_grid.dtype.is_floating_point
                    and time_grid.dtype != torch.float64
                ):
                    t_discretization = time_grid.to(dtype=torch.float64)
                elif preserve_time_dtype is True and time_grid.dtype in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    t_discretization = time_grid.to(dtype=torch.float32)
                else:
                    t_discretization = time_grid
            n_steps = len(t_discretization) - 1
        else:
            # If step_size is float then t discretization is uniform with step size set by step_size.
            if isinstance(step_size, Tensor):
                if step_size.numel() != 1:
                    raise TypeError(
                        f"step_size must be a real scalar or 1-element tensor, got shape {tuple(step_size.shape)}."
                    )
                if step_size.dtype == torch.bool or step_size.is_complex():
                    raise TypeError(
                        f"step_size must be a real number or None, got tensor dtype {step_size.dtype}."
                    )
                step_size = float(step_size.detach().item())
            elif isinstance(step_size, np.ndarray):
                if step_size.size != 1:
                    raise TypeError(
                        f"step_size must be a real scalar or 1-element array, got shape {step_size.shape}."
                    )
                if step_size.dtype.kind in ("b", "c") or not np.issubdtype(
                    step_size.dtype, np.number
                ):
                    raise TypeError(
                        f"step_size must be a real number or None, got array dtype {step_size.dtype}."
                    )
                step_size = float(step_size.item())
            elif isinstance(step_size, (bool, np.bool_)) or not isinstance(
                step_size, numbers.Real
            ):
                raise TypeError(
                    f"step_size must be a real number or None, got {type(step_size).__name__}."
                )
            else:
                try:
                    step_size = float(step_size)
                except OverflowError as exc:
                    raise ValueError(
                        f"step_size must be finite and positive, got {step_size}."
                    ) from exc
            if not math.isfinite(step_size) or not step_size > 0:
                raise ValueError(
                    f"step_size must be finite and positive, got {step_size}."
                )
            if time_grid_cpu_orig is not None:
                tg_sorted_cpu = torch.sort(time_grid_cpu_orig, stable=True).values
                t_init = float(tg_sorted_cpu[0].item())
                t_final = float(tg_sorted_cpu[-1].item())
            else:
                t_init = float(time_grid[0].detach().item())
                t_final = float(time_grid[-1].detach().item())
            if not (math.isfinite(t_init) and math.isfinite(t_final)):
                raise ValueError(
                    f"time_grid must contain finite values when step_size is provided, got [{t_init}, {t_final}]."
                )
            if not (t_final - t_init) > step_size:
                raise AssertionError(
                    f"Time interval [min(time_grid), max(time_grid)] must be larger than step_size. Got a time interval [{t_init}, {t_final}] and step_size {step_size}."
                )

            n_steps = math.ceil((t_final - t_init) / step_size)
            t_dtype = (
                torch.float64
                if (time_grid.dtype == torch.float64 or state_dtype == torch.float64)
                else torch.float32
            )
            grid_pts = [t_init + step_size * i for i in range(n_steps)]
            while len(grid_pts) > 1 and grid_pts[-1] >= t_final:
                grid_pts.pop()
            t_cpu = torch.tensor(grid_pts + [t_final], dtype=t_dtype)
            while len(t_cpu) > 2 and t_cpu[-2].item() >= t_cpu[-1].item():
                t_cpu = torch.cat([t_cpu[:-2], t_cpu[-1:]])
            # Keep the trimmed float64-derived t_cpu values bitwise intact so
            # t_discretization[-2] < t_discretization[-1] always holds, while
            # attaching live derivatives w.r.t. time_grid[0] and time_grid[-1].
            with torch.set_grad_enabled(enable_grad):
                time_grid = time_grid.to(dtype=t_dtype)
                t_prefix = t_cpu[:-1].to(device=x_init.device) + (
                    time_grid[:1] - time_grid[:1].detach()
                )
                t_discretization = torch.cat([t_prefix, time_grid[-1:]], dim=0)
        # ---
        with torch.set_grad_enabled(enable_grad):
            t0s = t_discretization[:-1]

        if verbose and not TQDM_AVAILABLE:
            raise ImportError("tqdm is required for verbose mode. Please install it.")

        xts: List[Tensor] = []
        i_ret = 0

        # For return_intermediates=True with a fixed, non-differentiable explicit
        # grid:
        # - In eager mode, emit snapshots through the while loop and skip remaining steps once
        #   all requested timestamps are emitted (matching main and skipping
        #   trailing zero-width steps).
        # - Under fixed-shape execution (CUDA-graph capture, torch.compile, vmap,
        #   tracing), mask zero-width steps with the on-trajectory (x_init, t[0])
        #   pair before calling step_fn so trailing duplicates stay finite in
        #   forward, x-backward, and model-parameter backward without GPU-CPU syncs.
        # Differentiable time_grid inputs (requires_grad, forward_ad dual, or
        # functorch grad) keep all zero-width steps unmasked so one-sided
        # finite-difference partials match exactly.
        use_eager_while = return_intermediates and step_size is not None
        mask_zero_width = False
        skip_zero_steps_cpu: Optional[List[bool]] = None
        if step_size is None and len(t_discretization) > 1:
            if is_compiling:
                in_functorch = (
                    not _CAN_QUERY_COMPILED_FUNCTORCH_DEPTH
                    or torch._C._are_functorch_transforms_active()
                )
                time_diff_active = (
                    in_functorch
                    or (enable_grad and raw_time_grid.requires_grad)
                    or (
                        torch.autograd.forward_ad.unpack_dual(raw_time_grid).tangent
                        is not None
                    )
                )
            else:
                probe = raw_time_grid
                while torch._C._functorch.is_batchedtensor(probe):
                    probe = torch._C._functorch.get_unwrapped(probe)
                is_grad_tracking = torch._C._functorch.is_gradtrackingtensor(probe)
                has_dual_tangent = (
                    not is_grad_tracking
                    and torch.autograd.forward_ad.unpack_dual(probe).tangent is not None
                )
                time_diff_active = (
                    (enable_grad and probe.requires_grad)
                    or is_grad_tracking
                    or has_dual_tangent
                )
            if not time_diff_active:
                in_transform = (
                    is_compiling
                    or torch.jit.is_tracing()
                    or torch._C._functorch.is_functorch_wrapped_tensor(t_discretization)
                    or torch._C._functorch.is_functorch_wrapped_tensor(x_init)
                    or _is_abstract_or_proxy(raw_time_grid)
                    or _is_abstract_or_proxy(x_init)
                    or (
                        t_discretization.is_cuda
                        and torch.cuda.is_current_stream_capturing()
                    )
                )
                if return_intermediates:
                    use_eager_while = not in_transform
                    mask_zero_width = in_transform
                elif (
                    is_eager_concrete
                    and not in_transform
                    and time_grid_cpu_orig is not None
                ):
                    td_s_cpu = torch.sort(
                        time_grid_cpu_orig, stable=True
                    ).values.tolist()
                    skip_flags = [
                        td_s_cpu[k] == td_s_cpu[k + 1] for k in range(len(td_s_cpu) - 1)
                    ]
                    if any(skip_flags):
                        skip_zero_steps_cpu = skip_flags
                else:
                    mask_zero_width = True

        # Final-only calls need the zero-width carried-state correction only when
        # the grid can repeat an entry and dtypes differ. A concrete CPU grid is
        # checked once on the host (no device sync); device grids, compilation,
        # tracing, and functorch transforms keep the fixed-shape correction on.
        need_zero_width_check = (
            projx
            and step_size is None
            and (
                return_intermediates
                or x_init.dtype != t_discretization.dtype
                or not t_discretization.dtype.is_floating_point
            )
        )
        correct_zero_width = need_zero_width_check
        if (
            correct_zero_width
            and not return_intermediates
            and is_eager_concrete
            and time_grid_cpu_orig is not None
        ):
            sorted_grid = torch.sort(time_grid_cpu_orig).values
            correct_zero_width = bool((sorted_grid[1:] == sorted_grid[:-1]).any())

        # Precompute a 1-element true-division zero tensor once so direct
        # boundary snapshots match interp's dtype promotion without per-step
        # allocations or torch.promote_types (PyTorch 2.1.2 Dynamo-safe).
        frac_zero = (
            torch.zeros(
                (1,),
                device=x_init.device,
                dtype=(
                    t_discretization[:1] / torch.ones_like(t_discretization[:1])
                ).dtype,
            )
            if (return_intermediates and projx)
            or correct_zero_width
            or (mask_zero_width and projx)
            else None
        )

        # Pre-plan intermediate checkpoint intervals once on CPU in plain eager
        # mode so the ODE loop performs zero per-step GPU-CPU syncs and skips
        # redundant geodesic interpolation when a query time lands on a step
        # boundary. Under torch.compile, tracing, functorch transforms, CUDA
        # graph capture, or forward-AD dual time_grid, keep use_cpu_plan = False
        # so #125's transform/capture/dual paths run untouched.
        use_cpu_plan = False
        step_checkpoints: List[List[Tuple[int, int]]] = []
        plan_zero_width: List[bool] = []
        last_plan_step = -1
        if use_eager_while and is_eager_concrete and len(t_discretization) > 1:
            if step_size is None:
                use_cpu_plan = True
            else:
                has_time_dual = (
                    torch.autograd.forward_ad.unpack_dual(raw_time_grid).tangent
                    is not None
                )
                use_cpu_plan = not has_time_dual
        if use_cpu_plan:
            tg_cpu = time_grid.detach().to(device="cpu").tolist()
            td_cpu = t_discretization.detach().to(device="cpu").tolist()
            n_query = len(tg_cpu)
            allow_boundary_fast_path = projx and not (
                enable_grad and time_grid.requires_grad
            )
            i_plan = 0
            for plan_idx in range(len(td_cpu) - 1):
                a = td_cpu[plan_idx]
                b = td_cpu[plan_idx + 1]
                entries: List[Tuple[int, int]] = []
                while i_plan < n_query and a <= tg_cpu[i_plan] <= b:
                    q_t = tg_cpu[i_plan]
                    if (
                        allow_boundary_fast_path
                        and q_t == a
                        and (q_t != b or i_plan == 0)
                    ):
                        kind = 0
                    elif q_t == b and (
                        allow_boundary_fast_path
                        or (
                            projx
                            and plan_idx == len(td_cpu) - 2
                            and i_plan == n_query - 1
                        )
                    ):
                        kind = 1
                    elif q_t == b and projx:
                        kind = 3
                    elif q_t == a and projx and (q_t != b or i_plan == 0):
                        kind = 4
                    else:
                        kind = 2
                    entries.append((i_plan, kind))
                    i_plan += 1
                if entries:
                    last_plan_step = plan_idx
                step_checkpoints.append(entries)
                plan_zero_width.append(
                    step_size is None and not time_diff_active and (a == b)
                )

        all_skipped_cpu = (
            skip_zero_steps_cpu is not None and all(skip_zero_steps_cpu)
        ) or (bool(plan_zero_width) and all(plan_zero_width))
        with torch.set_grad_enabled(enable_grad):
            xt = x_init.to(dtype=torch.float32) if promote_half else x_init
            if not xt.is_floating_point():
                base_dt = (
                    t_discretization.dtype
                    if t_discretization.dtype.is_floating_point
                    else torch.get_default_dtype()
                )
                promo_dt = (
                    torch.float32
                    if base_dt in (torch.float16, torch.bfloat16)
                    else base_dt
                )
                xt = xt.to(dtype=promo_dt)
            if projx:
                xt = self.manifold.projx(xt)
            xt_init_safe = xt.detach()
            if len(t_discretization) == 1 or all_skipped_cpu:
                xt = xt.clone()
                if return_intermediates and len(t_discretization) == 1:
                    if promote_half:
                        snap_1pt = xt.to(dtype=state_dtype)
                        if projx:
                            snap_1pt = _reproj_half_open_domain(self.manifold, snap_1pt)
                    else:
                        snap_1pt = xt
                    xts = [snap_1pt.clone() for _ in range(len(time_grid))]

            def _run_steps(t0_iter: Iterable[Tensor]) -> None:
                nonlocal xt, i_ret
                for step_idx, (t0, t1) in enumerate(
                    zip(t0_iter, t_discretization[1:])  # type: ignore[arg-type]
                ):
                    if (
                        (use_cpu_plan and step_idx > last_plan_step)
                        or (
                            use_eager_while
                            and not use_cpu_plan
                            and i_ret >= len(time_grid)
                        )
                        or (
                            skip_zero_steps_cpu is not None
                            and skip_zero_steps_cpu[step_idx]
                        )
                    ):
                        # Every requested timestamp is emitted (or step is zero-width);
                        # skip without breaking so verbose tqdm finishes at 100%.
                        continue
                    dt = t1 - t0
                    if mask_zero_width:
                        is_zero = dt == 0
                        safe_xt = torch.where(is_zero, xt_init_safe, xt)
                        safe_t0 = torch.where(is_zero, t_discretization[0].detach(), t0)
                        safe_dt = torch.where(is_zero, torch.zeros_like(dt), dt)
                        xt_next = step_fn(
                            velocity_func,
                            safe_xt,
                            safe_t0,
                            safe_dt,
                            manifold=self.manifold,
                            projx=projx,
                            proju=proju,
                        )
                        if projx:
                            frac_zero_t = cast(Tensor, frac_zero)
                            snap_dtype = (
                                xt_next.new_empty(1) + frac_zero_t
                                if xt_next.dtype != frac_zero_t.dtype
                                else frac_zero_t
                            ).dtype
                            proj_xt_step = self.manifold.projx(
                                xt.to(dtype=snap_dtype)
                            ).to(dtype=xt_next.dtype)
                        else:
                            proj_xt_step = xt
                        xt_next = torch.where(is_zero, proj_xt_step, xt_next)
                    elif use_cpu_plan and plan_zero_width[step_idx]:
                        # Zero-width step on non-differentiable explicit grid:
                        # skip step_fn so singular endpoints (e.g. time_grid=ones(2))
                        # never compute 0 * inf = NaN, and project carried state if needed.
                        xt_next = xt
                        if correct_zero_width and projx:
                            frac_zero_t = cast(Tensor, frac_zero)
                            snap_dtype = (
                                xt.new_empty(1) + frac_zero_t
                                if xt.dtype != frac_zero_t.dtype
                                else frac_zero_t
                            ).dtype
                            if xt.dtype != snap_dtype:
                                xt_next = self.manifold.projx(
                                    xt.to(dtype=snap_dtype)
                                ).to(dtype=xt.dtype)
                    else:
                        xt_next = step_fn(
                            velocity_func,
                            xt,
                            t0,
                            dt,
                            manifold=self.manifold,
                            projx=projx,
                            proju=proju,
                        )
                        if correct_zero_width:
                            frac_zero_t = cast(Tensor, frac_zero)
                            snap_dtype = (
                                xt_next.new_empty(1) + frac_zero_t
                                if xt_next.dtype != frac_zero_t.dtype
                                else frac_zero_t
                            ).dtype
                            if xt_next.dtype != snap_dtype:
                                # Project zero-width steps in promoted snapshot precision
                                # (avoiding FP16 FlatTorus 2*pi rounding on carried state
                                # and snapshots) while preserving exact xt_next derivatives.
                                is_zero_proj = dt == 0
                                proj_step = self.manifold.projx(
                                    xt.to(dtype=snap_dtype)
                                ).to(dtype=xt_next.dtype).detach() + (
                                    xt_next - xt_next.detach()
                                )
                                xt_next = torch.where(is_zero_proj, proj_step, xt_next)
                    if return_intermediates:
                        if use_cpu_plan:
                            for q_idx, kind in step_checkpoints[step_idx]:
                                if kind == 0:
                                    frac_zero_t = cast(Tensor, frac_zero)
                                    snap_dtype = (
                                        xt_next.new_empty(1) + frac_zero_t
                                        if xt_next.dtype != frac_zero_t.dtype
                                        else frac_zero_t
                                    ).dtype
                                    base = (
                                        xt.to(dtype=snap_dtype)
                                        if xt.dtype != snap_dtype
                                        else xt
                                    )
                                    xts.append(
                                        self.manifold.projx(base)
                                        if step_idx == 0
                                        else base.clone()
                                    )
                                elif kind == 1:
                                    frac_zero_t = cast(Tensor, frac_zero)
                                    snap_dtype = (
                                        xt_next.new_empty(1) + frac_zero_t
                                        if xt_next.dtype != frac_zero_t.dtype
                                        else frac_zero_t
                                    ).dtype
                                    xts.append(
                                        xt_next.to(dtype=snap_dtype)
                                        if xt_next.dtype != snap_dtype
                                        else xt_next.clone()
                                    )
                                elif kind == 3:
                                    # Live snap + (interp(q) - interp(t1)) cancels primal
                                    # and pure state/param terms from interp at q == t1
                                    # while keeping integrated-state, parameter, query-time,
                                    # and mixed 2nd-order (d^2/dp dq) derivatives exact.
                                    interp_q = interp(
                                        self.manifold,
                                        xt,
                                        xt_next,
                                        t0,
                                        t1,
                                        time_grid[q_idx],
                                    )
                                    interp_b = interp(
                                        self.manifold, xt, xt_next, t0, t1, t1
                                    )
                                    snap = xt_next.to(dtype=interp_q.dtype)
                                    xts.append(snap + (interp_q - interp_b))
                                elif kind == 4:
                                    interp_q = interp(
                                        self.manifold,
                                        xt,
                                        xt_next,
                                        t0,
                                        t1,
                                        time_grid[q_idx],
                                    )
                                    interp_b = interp(
                                        self.manifold, xt, xt_next, t0, t1, t0
                                    )
                                    base = xt.to(dtype=interp_q.dtype)
                                    snap = (
                                        self.manifold.projx(base)
                                        if step_idx == 0
                                        else base
                                    )
                                    xts.append(snap + (interp_q - interp_b))
                                elif plan_zero_width[step_idx]:
                                    xts.append(
                                        interp(self.manifold, xt, xt, t0, t0, t0)
                                    )
                                else:
                                    xts.append(
                                        interp(
                                            self.manifold,
                                            xt,
                                            xt_next,
                                            t0,
                                            t1,
                                            time_grid[q_idx],
                                        )
                                    )
                        elif not use_eager_while:
                            if projx:
                                frac_zero_t = cast(Tensor, frac_zero)
                                snap_dtype = (
                                    xt_next.new_empty(1) + frac_zero_t
                                    if xt_next.dtype != frac_zero_t.dtype
                                    else frac_zero_t
                                ).dtype
                                if i_ret == 0:
                                    xts.append(
                                        self.manifold.projx(xt.to(dtype=snap_dtype))
                                    )
                                    i_ret = 1
                                xts.append(xt_next.to(dtype=snap_dtype))
                            else:
                                if i_ret == 0:
                                    xts.append(
                                        interp(self.manifold, xt, xt, t0, t0, t0)
                                    )
                                    i_ret = 1
                                snap_z = interp(self.manifold, xt, xt_next, t0, t1, t1)
                                if mask_zero_width or (
                                    step_size is None
                                    and is_compiling
                                    and not (
                                        enable_grad and raw_time_grid.requires_grad
                                    )
                                    and (
                                        not _CAN_QUERY_COMPILED_FUNCTORCH_DEPTH
                                        or not torch._C._are_functorch_transforms_active()
                                    )
                                    and (torch.autograd.forward_ad._current_level < 0)
                                ):
                                    snap_z = torch.where(t1 == t0, xts[-1], snap_z)
                                xts.append(snap_z)
                            i_ret += 1
                        else:
                            while (
                                i_ret < len(time_grid)
                                and t0 <= time_grid[i_ret]
                                and time_grid[i_ret] <= t1
                            ):
                                if projx and (
                                    step_size is None
                                    or (
                                        step_idx == len(t0s) - 1
                                        and i_ret == len(time_grid) - 1
                                    )
                                ):
                                    frac_zero_t = cast(Tensor, frac_zero)
                                    snap_dtype = (
                                        xt_next.new_empty(1) + frac_zero_t
                                        if xt_next.dtype != frac_zero_t.dtype
                                        else frac_zero_t
                                    ).dtype
                                    if i_ret == 0:
                                        xts.append(
                                            self.manifold.projx(xt.to(dtype=snap_dtype))
                                        )
                                    else:
                                        xts.append(xt_next.to(dtype=snap_dtype))
                                else:
                                    interp_val = interp(
                                        self.manifold,
                                        xt,
                                        xt_next,
                                        t0,
                                        t1,
                                        time_grid[i_ret],
                                    )
                                    if projx:
                                        interp_b_r = interp(
                                            self.manifold, xt, xt_next, t0, t1, t1
                                        )
                                        interp_b_l = interp(
                                            self.manifold, xt, xt_next, t0, t1, t0
                                        )
                                        snap_r = xt_next.to(dtype=interp_val.dtype)
                                        st_r = snap_r + (interp_val - interp_b_r)
                                        base_l = xt.to(dtype=interp_val.dtype)
                                        snap_l = (
                                            self.manifold.projx(base_l)
                                            if step_idx == 0
                                            else base_l
                                        )
                                        st_l = snap_l + (interp_val - interp_b_l)
                                        interp_val = torch.where(
                                            time_grid[i_ret] == t1,
                                            st_r,
                                            torch.where(
                                                time_grid[i_ret] == t0, st_l, interp_val
                                            ),
                                        )
                                    xts.append(interp_val)
                                i_ret += 1
                    xt = xt_next

            if verbose:
                with contextlib.closing(tqdm(t0s)) as t0_pbar:
                    _run_steps(t0_pbar)
            else:
                _run_steps(t0s)

            if return_intermediates:
                out = torch.stack(xts, dim=0)
                if (
                    promote_half
                    and not saw_wider_velocity
                    and t_discretization.dtype == state_dtype
                ):
                    out_h = out.to(dtype=state_dtype)
                    return (
                        _reproj_half_open_domain(self.manifold, out_h)
                        if projx
                        else out_h
                    )
                return out
            if promote_half and not saw_wider_velocity:
                xt_h = xt.to(dtype=state_dtype)
                return _reproj_half_open_domain(self.manifold, xt_h) if projx else xt_h
            return xt


def interp(
    manifold: Manifold,
    xt: Tensor,
    xt_next: Tensor,
    t: Tensor,
    t_next: Tensor,
    t_ret: Tensor,
) -> Tensor:
    """Interpolate geodesically along ``manifold`` between ``xt`` at ``t`` and ``xt_next`` at ``t_next``.

    Args:
        manifold (Manifold): Manifold defining the geodesic interpolation.
        xt (Tensor): State tensor at time ``t``.
        xt_next (Tensor): State tensor at time ``t_next``.
        t (Tensor): Start time of the step.
        t_next (Tensor): End time of the step.
        t_ret (Tensor): Target time in ``[t, t_next]`` at which to evaluate the geodesic.

    Returns:
        Tensor: Interpolated state on ``manifold`` with the same shape as ``xt``.
    """
    dt = (t_next - t).reshape(1)
    zero = dt == 0
    safe_dt = torch.where(zero, torch.ones_like(dt), dt)
    ratio = (t_ret - t).reshape(1) / safe_dt
    frac = torch.where(zero, torch.ones_like(ratio), ratio)
    return geodesic(manifold, xt, xt_next)(frac).reshape_as(xt)


def _euler_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform an Euler step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    vt = velocity_fn(xt, t0)

    xt = xt + dt * vt

    return projx_fn(xt)


def _midpoint_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform a midpoint step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    half_dt = 0.5 * dt
    vt = velocity_fn(xt, t0)
    x_mid = xt + half_dt * vt
    x_mid = projx_fn(x_mid)

    xt = xt + dt * velocity_fn(x_mid, t0 + half_dt)

    return projx_fn(xt)


def _rk4_step(
    velocity_model: Callable,
    xt: Tensor,
    t0: Tensor,
    dt: Tensor,
    manifold: Manifold,
    projx: bool = True,
    proju: bool = True,
) -> Tensor:
    r"""Perform an RK4 step on a manifold.

    Args:
        velocity_model (Callable): the velocity model
        xt (Tensor): tensor containing the state at time t0
        t0 (Tensor): the time at which this step is taken
        dt (Tensor): the step size
        manifold (Manifold): a manifold object
        projx (bool, optional): whether to project the state onto the manifold. Defaults to True.
        proju (bool, optional): whether to project the velocity onto the tangent plane. Defaults to True.

    Returns:
        Tensor: tensor containing the state after the step
    """
    velocity_fn = lambda x, t: (
        manifold.proju(x, velocity_model(x, t)) if proju else velocity_model(x, t)
    )
    projx_fn = lambda x: manifold.projx(x) if projx else x

    k1 = velocity_fn(xt, t0)
    k2 = velocity_fn(projx_fn(xt + dt * k1 / 3), t0 + dt / 3)
    k3 = velocity_fn(projx_fn(xt + dt * (k2 - k1 / 3)), t0 + dt * 2 / 3)
    k4 = velocity_fn(projx_fn(xt + dt * (k1 - k2 + k3)), t0 + dt)

    return projx_fn(xt + (k1 + 3 * (k2 + k3) + k4) * dt * 0.125)
