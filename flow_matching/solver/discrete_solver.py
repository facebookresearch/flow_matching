# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext
from math import ceil
from typing import Any, Callable, List, Optional, Tuple, Union

import torch
from torch import Tensor

from torch.nn import functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler

from flow_matching.solver.solver import Solver
from flow_matching.utils import categorical, ModelWrapper
from .utils import get_nearest_times

try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


class MixtureDiscreteEulerSolver(Solver):
    r"""Solver that simulates the CTMC process :math:`(X_t)_{t_{\text{init}}\leq t\leq t_{\text{final}}}` defined by :math:`p_t` the marginal probability path of ``path``.
    Given :math:`X_t \sim p_t`, the algorithm of solver step from :math:`t` to :math:`t+h` for the i-th coordinate is:

    .. math::

        \begin{align*}
            & X_1^i \sim p_{1|t}^i(\cdot|X_t)\\
            & \lambda^i \gets \sum_{x^i\ne X_t^i} u_t^i(x^i, X_t^i|X_1^i)\\
            & Z^i_{\text{change}} \sim U[0,1]\\
            & X_{t+h}^i \sim \begin{cases}
                \frac{u_t^i(\cdot, X_t^i|X_1^i)}{\lambda^i}(1-\delta_{X_t^i}(\cdot)) \text{ if $Z^i_{\text{change}}\le 1-e^{-h\lambda^i}$}\\
                \delta_{X_t^i}(\cdot) \text{ else }
            \end{cases}
        \end{align*}

    Where :math:`p_{1|t}(\cdot|X_t)` is the output of ``model``, and the conditional probability velocity is of the mixture probability path is:

    .. math::

        u_t^i(x^i, y^i|x_1^i) = \hat{u}_t^i(x^i, y^i|x_1^i) + c_{\text{div\_free}}\left[\hat{u}_t^i(x^i, y^i|x_1^i) - \check{u}_t^i(x^i, y^i|x_1^i) \right],

    where

    .. math::
        \hat{u}_t^i(x^i, y^i|x_1^i) = \frac{\dot{\kappa}_t}{1-\kappa_t} \left[ \delta_{x_1^i}(x^i) - \delta_{y^i}(x^i) \right],

    and

    .. math::

        \check{u}_t^i(x^i, y^i|x_1^i) = \frac{\dot{\kappa}_t}{\kappa_t}\left[ \delta_{y^i}(x^i) - p(x^i) \right].

    The source distribution :math:`p(x^i)` is given by ``p``.

    Args:
        model (ModelWrapper): trained with x-prediction, outputting posterior probabilities (in the range :math:`[0,1]`), output must be [..., vocabulary_size].
        path (MixtureDiscreteProbPath): Probability path used for x-prediction training.
        vocabulary_size (int): size of the discrete vocabulary.
        source_distribution_p (Optional[Tensor], optional): Source distribution, must be of shape [vocabulary_size]. Required only when divergence-free term for the probability velocity is non-zero. Defaults to None.
    """

    def __init__(
        self,
        model: ModelWrapper,
        path: MixtureDiscreteProbPath,
        vocabulary_size: int,
        source_distribution_p: Optional[Tensor] = None,
    ):
        super().__init__()
        self.model = model
        self.path = path
        self.vocabulary_size = vocabulary_size

        if source_distribution_p is not None:
            assert source_distribution_p.shape == torch.Size(
                [vocabulary_size]
            ), f"Source distribution p dimension must match the vocabulary size {vocabulary_size}. Got {source_distribution_p.shape}."

        self.source_distribution_p = source_distribution_p

    def _scheduler_rate_components(self, t: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(k_t, d_k_t, base_rate)`` in ``k_t.dtype`` preserving small ``1 - k_t``."""
        scheduler = self.path.scheduler
        scheduler_output = scheduler(t=t)
        k_t = scheduler_output.alpha_t
        d_k_t = scheduler_output.d_alpha_t
        # For exact PolynomialConvexScheduler instances, compute the scalar ratio
        # d_k_t / (1 - k_t) in float64 using -expm1(n * log(t)) on (0, 1) so small
        # complements near t=1 (e.g. n=0.125 at u=1-2^-23) do not round to 0, then
        # return base_rate in k_t.dtype to avoid promoting dense buffers to float64.
        if type(scheduler) is PolynomialConvexScheduler:
            calc_device = torch.device("cpu") if t.device.type == "mps" else t.device
            t_f64 = t.to(device=calc_device, dtype=torch.float64)
            n = scheduler.n
            in_unit = (t_f64 > 0.0) & (t_f64 < 1.0)
            safe_t = torch.where(in_unit, t_f64, torch.ones_like(t_f64))
            one_minus_kt = torch.where(
                in_unit,
                -torch.expm1(n * torch.log(safe_t)),
                1.0 - k_t.to(device=calc_device, dtype=torch.float64),
            )
            d_k_t_f64 = torch.where(
                in_unit,
                n * torch.pow(safe_t, n - 1),
                d_k_t.to(device=calc_device, dtype=torch.float64),
            )
            base_rate = (d_k_t_f64 / one_minus_kt).to(
                device=k_t.device, dtype=k_t.dtype
            )
            return k_t, d_k_t, base_rate
        return k_t, d_k_t, d_k_t / (1 - k_t)

    @torch.no_grad()
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[float],
        div_free: Union[float, Callable[[float], float]] = 0.0,
        dtype_categorical: torch.dtype = torch.float32,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        verbose: bool = False,
        **model_extras,
    ) -> Tensor:
        """
        Sample a sequence of discrete values from the given model.

        .. code-block:: python

            import torch
            from flow_matching.utils import ModelWrapper
            from flow_matching.solver import MixtureDiscreteEulerSolver

            class DummyModel(ModelWrapper):
                def __init__(self):
                    super().__init__(None)
                def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                    return ...

            model = DummyModel()
            solver = MixtureDiscreteEulerSolver(model=model)

            x_init = torch.LongTensor([122, 725])
            step_size = 0.001
            time_grid = torch.tensor([0.0, 1.0])

            result = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid)

        Args:
            x_init (Tensor): The initial state.
            step_size (Optional[float]): If float then time discretization is uniform with the given step size. If None then time discretization is set to be time_grid.
            div_free (Union[float, Callable[[float], float]]): The coefficient of the divergence-free term in the probability velocity. Can be either a float or a time dependent function. Defaults to 0.0.
            dtype_categorical (torch.dtype): Precision to use for categorical sampler. Defaults to torch.float32.
            time_grid (Tensor): The CTMC process is solved in the interval [time_grid[0], time_grid[-1]] and if step_size is None then time discretization is set by the time grid. Defaults to torch.tensor([0.0,1.0]).
            return_intermediates (bool): If True then return intermediate time steps according to time_grid. Defaults to False.
            verbose (bool): Whether to print progress bars. Defaults to False.
            **model_extras: Additional input for the model.

        Notes:
            For a positive, continuous ``div_free`` at the source, the refresh
            rate is singular. With an i.i.d. source and independent coupling,
            sample the per-coordinate entrance marginal
            ``(1 - k_next) * p0 + k_next * p_{1|0}``. Independent coordinate
            draws need not reproduce the joint law for a correlated target.
            Repeated checkpoints do not cause additional model evaluations.

        Returns:
            Tensor: The sampled sequence of discrete values.

        Raises:
            ImportError: To run in verbose mode, tqdm must be installed.
            ValueError: Explicit integration times are not nondecreasing,
                ``x_init`` has invalid dtype or out-of-range token IDs, or
                model output shape does not match ``(*x_t.shape, vocabulary_size)``.
        """
        if x_init.dtype != torch.long:
            raise ValueError(f"x_init must have dtype torch.long, got {x_init.dtype}.")
        if x_init.numel() > 0 and bool(
            ((x_init < 0) | (x_init >= self.vocabulary_size)).any()
        ):
            raise ValueError(
                f"x_init token IDs must lie in [0, {self.vocabulary_size - 1}]."
            )

        if not div_free == 0.0:
            assert (
                self.source_distribution_p is not None
            ), "Source distribution p must be specified in order to add a divergence-free term to the probability velocity."

        div_free_fn: Optional[Callable[[Any], Any]] = (
            div_free if callable(div_free) else None
        )
        div_free_const = None if callable(div_free) else div_free
        div_free_const_positive = (
            False if div_free_const is None else bool(div_free_const > 0)
        )
        scheduler = self.path.scheduler
        need_singular_guard = not (
            type(scheduler) is CondOTScheduler
            or (type(scheduler) is PolynomialConvexScheduler and scheduler.n >= 1.0)
        )

        # Plan integration times and snapshots once, outside the sampling loop.
        t_dtype = torch.promote_types(time_grid.dtype, torch.float32)
        time_grid = time_grid.to(device="cpu", dtype=t_dtype)
        source_p = (
            self.source_distribution_p.to(device=x_init.device)
            if self.source_distribution_p is not None
            else None
        )
        t_final = time_grid[-1].item()
        if step_size is None:
            if (time_grid[1:] < time_grid[:-1]).any():
                raise ValueError("Explicit integration times must be nondecreasing.")
            t_discretization = time_grid
        else:
            t_init = time_grid[0].item()
            assert (
                t_final - t_init
            ) > step_size, f"Time interval [time_grid[0], time_grid[-1]] must be larger than step_size. Got a time interval [{t_init}, {t_final}] and step_size {step_size}."
            n_steps = ceil((t_final - t_init) / step_size)
            t_discretization = torch.tensor(
                [t_init + step_size * i for i in range(n_steps)] + [t_final],
                device="cpu",
                dtype=t_dtype,
            )

        # Rounding can also produce a repeated final time on a fixed-step grid.
        t_discretization = torch.unique_consecutive(t_discretization)
        n_steps = len(t_discretization) - 1
        x_t = x_init.clone()
        steps_counter = 0
        requested_steps: List[int] = []
        if return_intermediates:
            if step_size is not None:
                time_grid = get_nearest_times(time_grid, t_discretization)
            requested_steps = torch.searchsorted(t_discretization, time_grid).tolist()
        checkpoints = set(requested_steps)
        snapshots = {0: x_init}
        t_discretization = t_discretization.to(device=x_init.device)

        if verbose:
            if not TQDM_AVAILABLE:
                raise ImportError(
                    "tqdm is required for verbose mode. Please install it."
                )
            ctx = tqdm(total=t_final, desc=f"NFE: {steps_counter}")
        else:
            ctx = nullcontext()

        with ctx:
            for i in range(n_steps):
                t = t_discretization[i : i + 1]
                t_next = t_discretization[i + 1 : i + 2]
                h = t_next - t

                # Sample x_1 ~ p_1|t( \cdot |x_t)
                p_1t = self.model(x=x_t, t=t.repeat(x_t.shape[0]), **model_extras)
                expected_p1t_shape = (*x_t.shape, self.vocabulary_size)
                if tuple(p_1t.shape) != expected_p1t_shape:
                    raise ValueError(
                        f"model output shape must equal {expected_p1t_shape}, "
                        f"got {tuple(p_1t.shape)}."
                    )
                if x_t.numel() > 0:
                    x_1 = categorical(p_1t.to(dtype=dtype_categorical))
                else:
                    x_1 = x_t.clone()

                # Checks if final step
                if i == n_steps - 1:
                    x_t = x_1
                else:
                    k_t, d_k_t, base_rate = self._scheduler_rate_components(t)
                    if div_free_fn is not None:
                        div_free_t = div_free_fn(t)
                        div_free_positive = bool(div_free_t > 0)
                    else:
                        div_free_t = div_free_const
                        div_free_positive = div_free_const_positive

                    if not div_free_positive:
                        # O(1) fast path when div_free <= 0: the only non-zero
                        # off-diagonal transition rate is d_k_t / (1 - k_t) toward
                        # x_1 (tokens already equal to x_1 remain unchanged).
                        jump_prob = -torch.expm1(-h * base_rate)
                        if need_singular_guard:
                            # At singular initial points where d_k_t == +inf while
                            # k_t < 1 (e.g. PolynomialConvexScheduler(n=0.5) at t=0),
                            # use the exact integrated conditional jump probability
                            # (k_next - k_t) / (1 - k_t).
                            is_singular = torch.isinf(d_k_t) & (k_t < 1)
                            k_next = self.path.scheduler(t=t_next).alpha_t
                            integrated_prob = ((k_next - k_t) / (1 - k_t)).clamp(
                                0.0, 1.0
                            )
                            jump_prob = torch.where(
                                is_singular, integrated_prob, jump_prob
                            )
                        mask_jump = (
                            torch.rand(
                                size=x_t.shape, device=x_t.device, dtype=jump_prob.dtype
                            )
                            < jump_prob
                        )
                        x_t = torch.where(mask_jump, x_1, x_t)
                    elif bool(torch.all(k_t == 0)):
                        # At k_t == 0 the integrated refresh rate diverges. Draw the
                        # entrance marginal before evaluating the regular rates.
                        k_next = self.path.scheduler(t_next).alpha_t
                        if x_t.numel() > 0 and bool(torch.any(k_next > 0)):
                            assert source_p is not None
                            source_probs = source_p.to(dtype=dtype_categorical)
                            source_token = torch.multinomial(
                                source_probs, x_t.numel(), replacement=True
                            ).reshape_as(x_t)
                            gate = (
                                torch.rand(size=x_t.shape, device=x_t.device) < k_next
                            )
                            x_t = torch.where(gate, x_1, source_token)
                    else:
                        assert div_free_t is not None
                        delta_1 = F.one_hot(x_1, num_classes=self.vocabulary_size).to(
                            k_t.dtype
                        )
                        assert source_p is not None
                        p_0 = source_p[(None,) * x_t.dim()]
                        u = (1 + div_free_t) * base_rate * delta_1 + (
                            div_free_t * d_k_t / k_t
                        ) * p_0

                        # Set u_t(x_t|x_t,x_1) = 0
                        delta_t = F.one_hot(x_t, num_classes=self.vocabulary_size)
                        u = torch.where(
                            delta_t.to(dtype=torch.bool), torch.zeros_like(u), u
                        )

                        # Sample x_t ~ u_t( \cdot |x_t,x_1)
                        intensity = u.sum(dim=-1)  # Assuming u_t(xt|xt,x1) := 0
                        mask_jump = torch.rand(
                            size=x_t.shape, device=x_t.device
                        ) < 1 - torch.exp(-h * intensity)

                        if mask_jump.sum() > 0:
                            x_t[mask_jump] = categorical(
                                u[mask_jump].to(dtype=dtype_categorical)
                            )

                steps_counter += 1
                t = t_next

                if steps_counter in checkpoints:
                    snapshots[steps_counter] = x_t.clone()

                if verbose:
                    ctx.n = t.item()
                    ctx.refresh()
                    ctx.set_description(f"NFE: {steps_counter}")

        if return_intermediates:
            return torch.stack([snapshots[step] for step in requested_steps], dim=0)
        else:
            return x_t
