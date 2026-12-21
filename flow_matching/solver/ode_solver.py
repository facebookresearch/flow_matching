# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from typing import Callable, Optional, overload, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torchdiffeq import odeint  # type: ignore[import-untyped]

from flow_matching.solver.solver import Solver
from flow_matching.solver.utils import _is_in_transform
from flow_matching.utils import gradient, ModelWrapper

_EXACT_DIVERGENCE_CHUNK_SIZE = 64


def _validate_step_size(
    step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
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
        return step_size.reshape(()) if step_size.ndim > 1 else step_size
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
    val = float(step_size)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"step_size must be positive and finite, got {step_size}.")
    return val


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
        atol: float,
        rtol: float,
        time_grid: Tensor,
        exact_divergence: bool,
        enable_grad: bool,
        allow_unused_x: bool,
        batched_divergence: bool,
        model_extras: dict,
    ) -> Tuple[Tensor, Tensor, torch.dtype]:
        if type(allow_unused_x) is not bool:
            raise TypeError(
                f"allow_unused_x must be a bool, got {type(allow_unused_x).__name__}."
            )
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Likelihood computation requires autograd for divergence; "
                "use torch.no_grad() instead of torch.inference_mode()."
            )
        time_grid = time_grid.to(x_start.device)
        state_dtype = x_start.dtype
        compute_dtype = (
            torch.float32
            if state_dtype in (torch.float16, torch.bfloat16)
            else state_dtype
        )

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (
                torch.randn(x_start.shape, device=x_start.device, dtype=compute_dtype)
                < 0
            ).to(dtype=compute_dtype) * 2.0 - 1.0

        def ode_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(t, states):
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                xt_model = (
                    xt.to(dtype=state_dtype) if state_dtype != compute_dtype else xt
                )
                ut = ode_func(xt_model, t)
                if ut.dtype != compute_dtype:
                    ut = ut.to(dtype=compute_dtype)

                if exact_divergence:
                    # Compute exact divergence over the flattened non-batch dimensions
                    ut_flat = ut.flatten(start_dim=1)
                    bsz, n_coords = ut_flat.shape
                    div = torch.zeros(bsz, device=xt.device, dtype=compute_dtype)
                    if batched_divergence and n_coords > 1:
                        if allow_unused_x and not ut_flat.requires_grad:
                            pass
                        else:
                            for start in range(
                                0, n_coords, _EXACT_DIVERGENCE_CHUNK_SIZE
                            ):
                                end = min(
                                    start + _EXACT_DIVERGENCE_CHUNK_SIZE, n_coords
                                )
                                k = end - start
                                row_idx = torch.arange(k, device=ut_flat.device)
                                col_idx = torch.arange(
                                    start, end, device=ut_flat.device
                                )
                                basis = torch.zeros(
                                    k,
                                    n_coords,
                                    device=ut_flat.device,
                                    dtype=compute_dtype,
                                )
                                basis[row_idx, col_idx] = 1.0
                                grad_outputs = basis.unsqueeze(1).expand(
                                    k, bsz, n_coords
                                )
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
                                diag = grads.flatten(start_dim=2)[row_idx, :, col_idx]
                                if not enable_grad:
                                    diag = diag.detach()
                                div = div + diag.sum(dim=0)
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
                    ut_dot_z = torch.einsum(
                        "ij,ij->i", ut.flatten(start_dim=1), z.flatten(start_dim=1)
                    )
                    grad_ut_dot_z = gradient(
                        ut_dot_z,
                        xt,
                        create_graph=enable_grad,
                        allow_unused=allow_unused_x,
                    )
                    div = torch.einsum(
                        "ij,ij->i",
                        grad_ut_dot_z.flatten(start_dim=1),
                        z.flatten(start_dim=1),
                    )

            if not enable_grad:
                ut = ut.detach()
                div = div.detach()
            return ut, div

        ode_opts = {"step_size": step_size} if step_size is not None else {}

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
            sol, log_det = odeint(
                dynamics_func,
                y_init,
                time_grid,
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
            return source_log_p
        raise ValueError(
            f"log_p0 must return shape {(batch_size,)}, got {tuple(source_log_p.shape)}."
        )

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: None = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
    ) -> Tensor: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        *,
        log_p0: Callable[[Tensor], Tensor],
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
    ) -> Tuple[Tensor, Tensor]: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str,
        atol: float,
        rtol: float,
        time_grid: Tensor,
        return_intermediates: bool,
        enable_grad: bool,
        log_p0: Callable[[Tensor], Tensor],
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
    ) -> Tuple[Tensor, Tensor]: ...

    @overload
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = ...,
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: Optional[Callable[[Tensor], Tensor]] = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]: ...

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        enable_grad: bool = False,
        log_p0: Optional[Callable[[Tensor], Tensor]] = None,
        exact_divergence: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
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
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): The process is solved in the interval [min(time_grid, max(time_grid)] and if step_size is None then time discretization is set by the time grid. May specify a descending time_grid to solve in the reverse direction (when ``log_p0`` is None). When ``log_p0`` is provided, must start at 0.0 and end at 1.0. Defaults to torch.tensor([0.0, 1.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            log_p0 (Optional[Callable[[Tensor], Tensor]]): Optional log probability function of the source distribution at :math:`t=0`. When provided, returns ``(samples, log_likelihood)``. Defaults to None.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator when ``log_p0`` is provided. Exact divergence assumes independent batch elements (each output sample depends only on its own input sample, not cross-batch ops such as batch-mean subtraction or BatchNorm in training mode). Defaults to False.
            allow_unused_x (bool): If True, allows x-independent velocity fields (zero spatial Jacobian) when ``log_p0`` is provided instead of raising ``RuntimeError``. Defaults to False.
            batched_divergence (bool): If True and ``exact_divergence=True`` when ``log_p0`` is provided, computes coordinate VJPs in chunks using ``torch.autograd.grad(..., is_grads_batched=True)``. Faster on dense neural networks; requires ops compatible with batched VJPs (not sparse tensors or non-vmappable hooks). Defaults to False.
            **model_extras: Additional input for the model.

        Raises:
            TypeError: If ``return_intermediates``, ``enable_grad``,
                ``exact_divergence``, ``allow_unused_x``, or ``batched_divergence``
                is not a ``bool``, ``step_size`` is a ``bool``, non-real value, or
                empty/multi-element tensor or array, or ``time_grid`` does not have
                a floating-point dtype.
            ValueError: If ``step_size`` is non-positive or non-finite, or
                ``time_grid`` is empty, non-1D, non-finite, or not strictly
                monotonic (when length > 1).
            AssertionError: If ``log_p0`` is provided and ``time_grid`` does not start
                at 0.0 and end at 1.0.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The final sample (or trajectory when ``return_intermediates=True``), paired with ``log_likelihood`` when ``log_p0`` is provided.
        """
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
        step_size_val = _validate_step_size(step_size)
        if time_grid.ndim != 1 or time_grid.numel() == 0:
            raise ValueError(
                f"time_grid must be a non-empty 1-D tensor, got shape {tuple(time_grid.shape)}."
            )
        _validate_time_grid_values(time_grid)
        if log_p0 is not None:
            if not (time_grid[0] == 0.0 and time_grid[-1] == 1.0):
                raise AssertionError(
                    f"Time grid must start at 0.0 and end at 1.0 when computing likelihoods during sampling. Got {time_grid}"
                )
            state_dtype = x_init.dtype
            sol, log_det, compute_dtype = self._integrate_with_divergence(
                x_start=x_init,
                step_size=step_size_val,
                method=method,
                atol=atol,
                rtol=rtol,
                time_grid=time_grid,
                exact_divergence=exact_divergence,
                enable_grad=enable_grad,
                allow_unused_x=allow_unused_x,
                batched_divergence=batched_divergence,
                model_extras=model_extras,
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

        time_grid = time_grid.to(x_init.device)

        def ode_func(t, x):
            return self.velocity_model(x=x, t=t, **model_extras)

        ode_opts = {"step_size": step_size_val} if step_size_val is not None else {}

        with torch.set_grad_enabled(enable_grad):
            # Approximate ODE solution with numerical ODE solver
            sol = odeint(
                ode_func,
                x_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        if return_intermediates:
            return sol
        else:
            return sol[-1]

    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([1.0, 0.0]),
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        allow_unused_x: bool = False,
        batched_divergence: bool = False,
        **model_extras,
    ) -> Tuple[Tensor, Tensor]:
        r"""Solve for log likelihood given a target sample at :math:`t=1`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x (unless ``allow_unused_x=True`` for x-independent translation fields).
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]): The step size (a positive real scalar or single-element real Tensor/ndarray). Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): If step_size is None then time discretization is set by the time grid. Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator. Exact divergence assumes independent batch elements (each output sample depends only on its own input sample, not cross-batch ops such as batch-mean subtraction or BatchNorm in training mode).
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            allow_unused_x (bool): If True, allows x-independent velocity fields (zero spatial Jacobian) instead of raising ``RuntimeError``. Defaults to False.
            batched_divergence (bool): If True and ``exact_divergence=True``, computes coordinate VJPs in chunks using ``torch.autograd.grad(..., is_grads_batched=True)``. Faster on dense neural networks; requires ops compatible with batched VJPs (not sparse tensors or non-vmappable hooks). Defaults to False.
            **model_extras: Additional input for the model.

        Raises:
            TypeError: If ``return_intermediates``, ``enable_grad``,
                ``exact_divergence``, ``allow_unused_x``, or ``batched_divergence``
                is not a ``bool``, ``step_size`` is a ``bool``, non-real value, or
                empty/multi-element tensor or array, or ``time_grid`` does not have
                a floating-point dtype.
            ValueError: If ``step_size`` is non-positive or non-finite, or
                ``time_grid`` is empty, non-1D, non-finite, or not strictly
                monotonic (when length > 1).
            AssertionError: If ``time_grid`` does not start at 1.0 and end at 0.0.

        Returns:
            Tuple[Tensor, Tensor]: Samples at time_grid and log likelihood values of given x_1.
        """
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
        step_size_val = _validate_step_size(step_size)
        if time_grid.ndim != 1 or time_grid.numel() == 0:
            raise ValueError(
                f"time_grid must be a non-empty 1-D tensor, got shape {tuple(time_grid.shape)}."
            )
        _validate_time_grid_values(time_grid)
        if not (time_grid[0] == 1.0 and time_grid[-1] == 0.0):
            raise AssertionError(
                f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"
            )

        state_dtype = x_1.dtype
        sol, log_det, compute_dtype = self._integrate_with_divergence(
            x_start=x_1,
            step_size=step_size_val,
            method=method,
            atol=atol,
            rtol=rtol,
            time_grid=time_grid,
            exact_divergence=exact_divergence,
            enable_grad=enable_grad,
            allow_unused_x=allow_unused_x,
            batched_divergence=batched_divergence,
            model_extras=model_extras,
        )

        with torch.set_grad_enabled(enable_grad):
            x_source = sol[-1]
            source_log_p = self._validate_log_p0(log_p0(x_source), x_1.shape[0])
            log_likelihood = source_log_p + log_det[-1]
            returned = sol if return_intermediates else x_source
            if state_dtype != compute_dtype:
                returned = returned.to(dtype=state_dtype)
        return returned, log_likelihood
