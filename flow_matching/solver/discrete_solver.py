# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import math
import numbers
from contextlib import nullcontext
from typing import Any, Callable, cast, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler

from flow_matching.solver.solver import Solver
from flow_matching.utils import categorical, ModelWrapper
from .utils import get_nearest_times

try:
    from tqdm import tqdm  # type: ignore[import-untyped]

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# The omitted time_grid keeps the default dtype seen at import time, as the
# former module-level default tensor did.
_DEFAULT_TIME_GRID_DTYPE = torch.get_default_dtype()


def _is_builtin_condot(scheduler: Any) -> bool:
    """Return True when ``scheduler`` uses unmodified ``CondOTScheduler.__call__``."""
    cls = scheduler.__class__
    if cls is CondOTScheduler:
        return True
    return (
        isinstance(scheduler, CondOTScheduler)
        and cls.__call__ is CondOTScheduler.__call__
    )


def _is_builtin_poly(scheduler: Any) -> bool:
    """Return True when ``scheduler`` uses unmodified ``PolynomialConvexScheduler.__call__``."""
    cls = scheduler.__class__
    if cls is PolynomialConvexScheduler:
        return True
    return (
        isinstance(scheduler, PolynomialConvexScheduler)
        and cls.__call__ is PolynomialConvexScheduler.__call__
    )


def _validate_div_free_value(val: Any) -> float:
    """Validate a scalar divergence-free coefficient and return a finite non-negative float."""
    if isinstance(val, Tensor):
        if val.numel() != 1:
            raise ValueError(
                f"div_free must be a scalar, got shape {tuple(val.shape)}."
            )
        if val.dtype == torch.bool or val.dtype.is_complex:
            raise TypeError(f"div_free must be a real number, got dtype {val.dtype}.")
        scalar: Any = val.item()
    elif isinstance(val, np.ndarray):
        if val.size != 1:
            raise ValueError(
                f"div_free must be a scalar, got shape {tuple(val.shape)}."
            )
        if val.dtype.kind in ("b", "c") or not np.issubdtype(val.dtype, np.number):
            raise TypeError(f"div_free must be a real number, got dtype {val.dtype}.")
        scalar = val.item()
    elif getattr(val, "ndim", None) == 0 and hasattr(val, "item"):
        scalar = val.item()
    else:
        scalar = val
    if isinstance(scalar, bool) or not isinstance(scalar, numbers.Real):
        raise TypeError(
            f"div_free must be a real number or callable, got {type(val).__name__}."
        )
    try:
        scalar_f = float(scalar)
    except OverflowError as exc:
        raise ValueError(
            f"div_free must be finite and non-negative, got {val!r}."
        ) from exc
    if not math.isfinite(scalar_f) or scalar_f < 0.0:
        raise ValueError(f"div_free must be finite and non-negative, got {val!r}.")
    return scalar_f


def _safe_hazard_coef(
    h_r: Tensor,
    factor: Union[float, Tensor],
    num: Tensor,
    den: Tensor,
    extra_factor: Optional[Tensor] = None,
) -> Tensor:
    """Compute non-negative dimensionless hazard ``h_r * factor * extra_factor * num / den`` safely.

    Falls back to log-space arithmetic (summing separate logs of every factor so
    products like ``2^-35 * 2^-1040`` do not underflow to ``0`` before taking
    logs) when all operands are positive and finite yet direct multiplication
    overflows, underflows, or produces ``0 * inf = NaN``.
    """
    direct = (h_r * factor) * (num / den)
    if extra_factor is not None:
        direct = direct * extra_factor
    if isinstance(factor, Tensor):
        pos_f: Optional[Tensor] = (factor > 0) & torch.isfinite(factor)
    else:
        if factor <= 0.0 or not math.isfinite(factor):
            return direct
        pos_f = None
    pos_all = (
        (h_r > 0)
        & (num > 0)
        & (den > 0)
        & torch.isfinite(h_r)
        & torch.isfinite(num)
        & torch.isfinite(den)
    )
    if pos_f is not None:
        pos_all = pos_all & pos_f
    if extra_factor is not None:
        pos_all = pos_all & (extra_factor > 0) & torch.isfinite(extra_factor)
    need_log = pos_all & ((~torch.isfinite(direct)) | (direct == 0))
    safe_h = torch.where(need_log, h_r, torch.ones_like(h_r))
    safe_n = torch.where(need_log, num, torch.ones_like(num))
    safe_d = torch.where(need_log, den, torch.ones_like(den))
    if isinstance(factor, Tensor):
        safe_f = torch.where(need_log, factor, torch.ones_like(factor))
        log_f: Union[float, Tensor] = torch.log(safe_f)
    else:
        log_f = math.log(factor)
    log_sum = torch.log(safe_h) + log_f + torch.log(safe_n) - torch.log(safe_d)
    if extra_factor is not None:
        safe_ex = torch.where(need_log, extra_factor, torch.ones_like(extra_factor))
        log_sum = log_sum + torch.log(safe_ex)
    return torch.where(need_log, torch.exp(log_sum), direct)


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

    Where :math:`p_{1|t}(\cdot|X_t)` is the output of ``model``, and the conditional probability velocity of the mixture probability path is:

    .. math::

        u_t^i(x^i, y^i|x_1^i) = \hat{u}_t^i(x^i, y^i|x_1^i) + c_{\text{div\_free}}\left[\hat{u}_t^i(x^i, y^i|x_1^i) - \check{u}_t^i(x^i, y^i|x_1^i) \right],

    where

    .. math::
        \hat{u}_t^i(x^i, y^i|x_1^i) = \frac{\dot{\kappa}_t}{1-\kappa_t} \left[ \delta_{x_1^i}(x^i) - \delta_{y^i}(x^i) \right],

    and

    .. math::

        \check{u}_t^i(x^i, y^i|x_1^i) = \frac{\dot{\kappa}_t}{\kappa_t}\left[ \delta_{y^i}(x^i) - p(x^i) \right].

    The source distribution :math:`p(x^i)` is ``source_distribution_p`` normalized to sum to 1.

    Args:
        model (ModelWrapper): trained with x-prediction, outputting posterior probabilities (in the range :math:`[0,1]`), output must be [..., vocabulary_size].
        path (MixtureDiscreteProbPath): Probability path used for x-prediction training.
        vocabulary_size (int): size of the discrete vocabulary.
        source_distribution_p (Optional[Tensor], optional): Source distribution weights of shape [vocabulary_size]: finite, non-negative, with a positive sum. Sampling divides them by their sum when it differs from 1 by more than 2^-10; the buffer keeps the weights as given. Required only when ``div_free > 0``. Defaults to None.

    Raises:
        AssertionError: If ``source_distribution_p`` shape does not match ``(vocabulary_size,)``.
        TypeError: If ``vocabulary_size`` is not an ``int`` (booleans are rejected), or if ``source_distribution_p`` is not a real numeric ``Tensor`` or ``None``.
        ValueError: If ``vocabulary_size`` is not positive.
    """

    _version = 2

    def __init__(
        self,
        model: ModelWrapper,
        path: MixtureDiscreteProbPath,
        vocabulary_size: int,
        source_distribution_p: Optional[Tensor] = None,
    ):
        super().__init__()
        if type(vocabulary_size) is not int:
            raise TypeError(
                f"vocabulary_size must be an int, got {type(vocabulary_size).__name__}."
            )
        if vocabulary_size <= 0:
            raise ValueError(
                f"vocabulary_size must be positive, got {vocabulary_size}."
            )
        self.model = model
        self.path = path
        self.vocabulary_size = vocabulary_size

        if isinstance(source_distribution_p, torch.nn.Parameter):
            # Store a Parameter's data as the buffer (main registered it as a
            # parameter; sampling never differentiates through it).
            source_distribution_p = source_distribution_p.detach()
        if source_distribution_p is not None:
            if (
                not isinstance(source_distribution_p, Tensor)
                or source_distribution_p.dtype == torch.bool
                or source_distribution_p.dtype.is_complex
            ):
                dtype_desc = (
                    source_distribution_p.dtype
                    if isinstance(source_distribution_p, Tensor)
                    else type(source_distribution_p).__name__
                )
                raise TypeError(
                    f"source_distribution_p must be a real numeric Tensor or None, got {dtype_desc}."
                )
            if source_distribution_p.shape != torch.Size([vocabulary_size]):
                raise AssertionError(
                    f"Source distribution p dimension must match the vocabulary size {vocabulary_size}. Got {source_distribution_p.shape}."
                )

        self.register_buffer("source_distribution_p", source_distribution_p)

    def extra_repr(self) -> str:
        """Return concise module attributes for ``repr(self)``."""
        size = self.__dict__.get("vocabulary_size")
        return (
            f"vocabulary_size={int.__repr__(size) if isinstance(size, int) else None}"
        )

    def _sync_path_scheduler(self) -> None:
        modules = self.__dict__.get("_modules")
        path_obj = self.__dict__.get("path")
        if modules is None or path_obj is None:
            return
        sched = getattr(path_obj, "scheduler", None)
        if isinstance(sched, torch.nn.Module):
            if modules.get("_path_scheduler") is not sched:
                modules["_path_scheduler"] = sched
        elif "_path_scheduler" in modules:
            del modules["_path_scheduler"]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "source_distribution_p":
            buffers = self.__dict__.get("_buffers")
            if buffers is not None and name in buffers:
                if isinstance(value, torch.nn.Parameter):
                    value = value.detach()
                if value is not None and (
                    not isinstance(value, Tensor)
                    or value.dtype == torch.bool
                    or value.dtype.is_complex
                ):
                    dtype_desc = (
                        value.dtype
                        if isinstance(value, Tensor)
                        else type(value).__name__
                    )
                    raise TypeError(
                        f"source_distribution_p must be a real numeric Tensor or None, got {dtype_desc}."
                    )
                if value is not None and value.shape != torch.Size(
                    [self.vocabulary_size]
                ):
                    raise AssertionError(
                        f"Source distribution p dimension must match the vocabulary size {self.vocabulary_size}. Got {value.shape}."
                    )
        super().__setattr__(name, value)
        if name == "path":
            self._sync_path_scheduler()

    def train(self, mode: bool = True) -> "MixtureDiscreteEulerSolver":
        self._sync_path_scheduler()
        return super().train(mode)

    def named_modules(
        self,
        memo: Optional[set[torch.nn.Module]] = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ) -> Iterator[Tuple[str, torch.nn.Module]]:
        self._sync_path_scheduler()
        return super().named_modules(
            memo=memo, prefix=prefix, remove_duplicate=remove_duplicate
        )

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        self._sync_path_scheduler()
        return super().state_dict(*args, **kwargs)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        self._sync_path_scheduler()
        p_key = f"{prefix}source_distribution_p"
        sched_prefix = f"{prefix}_path_scheduler."
        version = local_metadata.get("version", None)
        is_legacy = version is None or version < 2
        if (
            is_legacy
            and p_key not in state_dict
            and not any(k.startswith(sched_prefix) for k in state_dict)
        ):
            # Preserve backward compatibility for legacy checkpoints saved before
            # source_distribution_p / _path_scheduler registration (including when
            # wrapped inside parent containers such as nn.Sequential), while still
            # failing strict load on incomplete new checkpoints. Note that
            # nn.Module.load_state_dict passes a shallow copy of state_dict, so
            # populating child _path_scheduler keys here leaves the caller's dict
            # untouched while making them visible to child _load_from_state_dict.
            if self._buffers.get("source_distribution_p") is not None:
                state_dict[p_key] = self._buffers["source_distribution_p"]
            sched_mod = self._modules.get("_path_scheduler")
            if sched_mod is not None:
                for sub_k, sub_v in sched_mod.state_dict().items():
                    full_k = f"{sched_prefix}{sub_k}"
                    if full_k not in state_dict:
                        state_dict[full_k] = sub_v
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> "MixtureDiscreteEulerSolver":
        self._sync_path_scheduler()
        orig_p = self._buffers.get("source_distribution_p")
        orig_dtype = orig_p.dtype if orig_p is not None else None
        super()._apply(fn, recurse=recurse)
        new_p = self._buffers.get("source_distribution_p")
        if (
            orig_p is not None
            and new_p is not None
            and orig_dtype in (torch.float32, torch.float64)
            and new_p.dtype in (torch.float16, torch.bfloat16)
        ):
            # Keep source_distribution_p in >= float32 across .half()/.bfloat16()
            # so small source weights never underflow while following device moves.
            self._buffers["source_distribution_p"] = orig_p.to(
                device=new_p.device, dtype=orig_dtype
            )
        return self

    def _scheduler_rate_components(
        self, t: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return ``(k_t, d_k_t, fwd_num, fwd_den, rev_num, rev_den, odds)`` in working precision.

        ``fwd_num / fwd_den = d_k_t / sigma_t``, ``rev_num / rev_den = d_k_t / k_t``,
        and scale-free ``odds = sigma_t / k_t`` (evaluated via ``expm1(-n * log(t))``
        for exact ``PolynomialConvexScheduler`` instances) are returned in
        ``float64`` (``float32`` on MPS) without dividing by ``t`` or ``sigma_t``
        upfront, so downstream code can form overflow-safe dimensionless jump
        hazards ``h * factor * num / den`` even at subnormal ``t`` (e.g.
        ``t = 2^-1025`` or ``t = 2^-1040``).
        """
        scheduler = self.path.scheduler
        scheduler_output = scheduler(t=t)
        k_t = scheduler_output.alpha_t
        d_k_t = scheduler_output.d_alpha_t
        calc_device = torch.device("cpu") if t.device.type == "mps" else t.device
        rate_dtype = torch.float32 if t.device.type == "mps" else torch.float64
        # For exact PolynomialConvexScheduler instances:
        # - odds = (1 - t^n) / t^n = expm1(-n * log(t)) in float64;
        # - fwd_num / fwd_den = (n / odds) / t = n * t^(n - 1) / (1 - t^n)
        #   without overflowing t^(n - 1) at tiny t (e.g. n=0.01, t=2^-1040);
        # - rev_num / rev_den = n / t directly so high-degree polynomials at
        #   small t (e.g. n=16 at t=2^-10) never underflow k_t to 0.
        if _is_builtin_poly(scheduler):
            t_f64 = t.to(device=calc_device, dtype=torch.float64)
            n = float(cast(PolynomialConvexScheduler, scheduler).n)
            in_unit = (t_f64 > 0.0) & (t_f64 < 1.0)
            safe_t = torch.where(in_unit, t_f64, torch.ones_like(t_f64))
            one_minus_kt = torch.where(
                in_unit,
                -torch.expm1(n * torch.log(safe_t)),
                1.0 - k_t.to(device=calc_device, dtype=torch.float64),
            )
            odds_f64 = torch.where(
                in_unit,
                torch.expm1(-n * torch.log(safe_t)),
                one_minus_kt / k_t.to(device=calc_device, dtype=torch.float64),
            )
            # Use (n / odds) / t only when odds is finite and well below float64
            # overflow (so n / odds never flushes to 0, e.g. Poly(1) at t=2^-1025);
            # whenever odds >= 1e290 on t in (0, 1), n > 0.89 so n * t^(n - 1) is
            # guaranteed finite in float64 and matches CondOT directly.
            use_odds = in_unit & torch.isfinite(odds_f64) & (odds_f64 < 1e290)
            safe_odds = torch.where(use_odds, odds_f64, torch.ones_like(odds_f64))
            d_k_t_f64 = torch.where(
                in_unit,
                n * torch.pow(safe_t, n - 1.0),
                d_k_t.to(device=calc_device, dtype=torch.float64),
            )
            fwd_num = torch.where(use_odds, n / safe_odds, d_k_t_f64).to(
                device=k_t.device, dtype=rate_dtype
            )
            fwd_den = torch.where(use_odds, t_f64, one_minus_kt).to(
                device=k_t.device, dtype=rate_dtype
            )
            rev_num = torch.full_like(t_f64, n).to(device=k_t.device, dtype=rate_dtype)
            rev_den = t_f64.to(device=k_t.device, dtype=rate_dtype)
            odds = odds_f64.to(device=k_t.device, dtype=rate_dtype)
            return k_t, d_k_t, fwd_num, fwd_den, rev_num, rev_den, odds
        d_k_r = d_k_t.to(dtype=rate_dtype)
        sigma_r = scheduler_output.sigma_t.to(dtype=rate_dtype)
        k_r = k_t.to(dtype=rate_dtype)
        return k_t, d_k_t, d_k_r, sigma_r, d_k_r, k_r, sigma_r / k_r

    @torch.no_grad()
    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]],
        div_free: Union[
            float,
            np.floating,
            np.integer,
            np.ndarray,
            Tensor,
            Callable[
                [Tensor], Union[float, np.floating, np.integer, np.ndarray, Tensor]
            ],
        ] = 0.0,
        dtype_categorical: torch.dtype = torch.float32,
        time_grid: Optional[Tensor] = None,
        return_intermediates: bool = False,
        verbose: bool = False,
        *,
        denoise_final_step: bool = True,
        **model_extras: Any,
    ) -> Tensor:
        """
        Sample a sequence of discrete values from the given model.

        .. code-block:: python

            import torch
            from flow_matching.path import MixtureDiscreteProbPath
            from flow_matching.path.scheduler import PolynomialConvexScheduler
            from flow_matching.solver import MixtureDiscreteEulerSolver
            from flow_matching.utils import ModelWrapper

            vocab_size = 1024

            class DummyModel(ModelWrapper):
                def __init__(self):
                    super().__init__(torch.nn.Identity())
                def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                    return torch.full((*x.shape, vocab_size), 1.0 / vocab_size, device=x.device)

            model = DummyModel()
            path = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
            solver = MixtureDiscreteEulerSolver(
                model=model, path=path, vocabulary_size=vocab_size
            )

            x_init = torch.tensor([[122, 725]], dtype=torch.long)
            step_size = 0.1
            time_grid = torch.tensor([0.0, 1.0])

            result = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid)

        Args:
            x_init (Tensor): The initial state.
            step_size (Optional[Union[float, np.floating, np.integer, np.ndarray, Tensor]]): If float then time discretization is uniform with the given step size. If None then time discretization is set to be time_grid.
            div_free (Union[float, np.floating, np.integer, np.ndarray, Tensor, Callable[[Tensor], Union[float, np.floating, np.integer, np.ndarray, Tensor]]]): The coefficient of the divergence-free term in the probability velocity. Can be either a float or a time dependent function receiving a 1-element time tensor. Defaults to 0.0.
            dtype_categorical (torch.dtype): Precision to use for categorical sampler. Defaults to torch.float32.
            time_grid (Optional[Tensor]): The CTMC process is solved in the interval [time_grid[0], time_grid[-1]] and if step_size is None then time discretization is set by the time grid. Defaults to ``None``, which uses ``torch.tensor([0.0, 1.0])`` in the default dtype that was set when ``flow_matching.solver`` was imported (``float32`` unless ``torch.set_default_dtype`` was called before the import).
            return_intermediates (bool): If True then return intermediate time steps according to time_grid. Defaults to False.
            verbose (bool): Whether to print progress bars. Defaults to False.
            denoise_final_step (bool): Keyword-only. If True (default), the final
                integration step jumps directly to a sample drawn from the predicted
                posterior ``p_{1|t}`` (denoising to ``t = 1``). If False, the final
                step runs the same discretized CTMC Euler transition kernel used on
                earlier steps and returns the Euler state at ``time_grid[-1]`` (see
                Notes). Defaults to True.
            **model_extras (Any): Additional input for the model.

        Notes:
            For a positive, continuous ``div_free`` at the source, the refresh
            rate is singular. With an i.i.d. source and independent coupling,
            sample the per-coordinate entrance marginal
            ``(1 - k_next) * p0 + k_next * p_{1|0}``. Independent coordinate
            draws need not reproduce the joint law for a correlated target.
            When ``denoise_final_step=True`` (default), the final integration
            step (``i == n_steps - 1``) sets ``x_t = x_1`` drawn from
            ``model(x_t, t)`` (including when ``time_grid[-1] < 1.0`` such as
            ``[0, 1 - eps]``). When ``denoise_final_step=False``, the final
            step runs the same discretized CTMC Euler transition kernel as
            earlier steps. With the same seed, the result then equals the
            state at ``time_grid[-1]`` of a longer run whose discretization
            has the same points up to ``time_grid[-1]`` (the same explicit
            ``time_grid`` prefix, or a ``step_size`` grid on which
            ``time_grid[-1]`` is a grid point: a ``step_size`` that does not
            reach ``time_grid[-1]`` in whole steps ends with a shorter step)
            and whose ``div_free`` callable returns the same values and draws
            no random numbers. As the step size goes to 0, its law converges
            to the marginal of the CTMC defined by ``model`` (the path
            marginal ``p_t`` when ``model`` returns the exact posterior). At
            ``time_grid[-1] == 1`` the result is not denoised: a coordinate
            whose sampled ``x_1`` always differs from its token (for example
            a mask token) keeps that token with probability ``exp(-H_n)`` for
            ``CondOTScheduler``, ``div_free=0`` and ``n`` uniform steps from
            ``t = 0`` (``H_n`` is the harmonic number; 5.3% for ``n = 10``).
            The final step also draws its uniforms (one ``torch.rand`` of the
            state's shape when ``div_free`` is 0 at that step, up to four
            when it is positive), so the generator state after sampling
            differs from ``denoise_final_step=True``.
            Repeated checkpoints do not cause additional model evaluations.
            A callable ``div_free`` is evaluated and validated before sampling
            starts (before any model calls)—once for every non-final step (and
            once at ``t_0`` when ``n_steps == 1``) when
            ``denoise_final_step=True``, or once for every step (``n_steps``
            times) when ``denoise_final_step=False``—so stateful callbacks see
            zero prior model evaluations and random callbacks draw before the
            sampling loop.
            Custom :class:`~flow_matching.path.scheduler.ConvexScheduler` subclasses use their own
            ``scheduler_output.sigma_t`` directly in the jump rate
            ``d_alpha_t / sigma_t``, so fixed-seed samples can differ when
            ``sigma_t`` is not bitwise equal to ``1 - alpha_t``. Fixed-seed
            samples also differ from earlier versions when ``div_free > 0`` and
            the grid starts at ``t = 0`` (the entrance gate draw uses
            ``float64``), and for ``float64`` fixed-step grids whose last
            uniform point would pass ``time_grid[-1]``.

        Returns:
            Tensor: The sampled sequence of discrete values.

        Raises:
            AssertionError: If ``div_free`` is positive without ``source_distribution_p``
                or if ``step_size`` is not smaller than the integration interval.
            ImportError: To run in verbose mode, tqdm must be installed.
            TypeError: If ``x_init`` is not a ``Tensor``, ``return_intermediates``, ``verbose``, or ``denoise_final_step`` is not a ``bool``,
                ``time_grid`` is neither ``None`` nor a real numeric ``Tensor``, ``step_size`` is a
                boolean, non-real value, or empty/multi-element tensor or array, or
                ``dtype_categorical`` is not a floating-point ``torch.dtype``, or
                ``div_free`` (or a value returned by a ``div_free`` callable) is a
                boolean or non-real type.
            ValueError: ``time_grid`` is not a finite non-empty 1-D tensor in ``[0, 1]``,
                explicit integration times are not nondecreasing,
                ``step_size`` is not a finite positive real number,
                ``div_free`` (or a value returned by a ``div_free`` callable) is
                non-scalar, non-finite, or negative,
                ``x_init`` is 0-D, has invalid dtype, or has out-of-range token IDs,
                model output shape does not match ``(*x_t.shape, vocabulary_size)``,
                or ``source_distribution_p`` is invalid when ``div_free > 0``.
        """
        if not isinstance(x_init, Tensor):
            raise TypeError(f"x_init must be a Tensor, got {type(x_init).__name__}.")
        if type(denoise_final_step) is not bool:
            bad_type = type(denoise_final_step)
            type_name = (
                bad_type.__qualname__
                if bad_type.__module__ == "builtins"
                else f"{bad_type.__module__}.{bad_type.__qualname__}"
            )
            raise TypeError(f"denoise_final_step must be a bool, got {type_name}.")
        if type(return_intermediates) is not bool:
            raise TypeError(
                f"return_intermediates must be a bool, got {type(return_intermediates).__name__}."
            )
        if type(verbose) is not bool:
            raise TypeError(f"verbose must be a bool, got {type(verbose).__name__}.")
        if (
            not isinstance(dtype_categorical, torch.dtype)
            or not dtype_categorical.is_floating_point
        ):
            raise TypeError(
                f"dtype_categorical must be a floating-point torch.dtype, got {dtype_categorical!r}."
            )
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
        if time_grid.ndim != 1 or time_grid.numel() == 0:
            raise ValueError(
                f"time_grid must be a non-empty 1-D tensor, got shape {tuple(time_grid.shape)}."
            )
        if x_init.ndim < 1:
            raise ValueError(
                f"x_init must have at least 1 dimension, got shape {tuple(x_init.shape)}."
            )
        if x_init.dtype != torch.long:
            raise ValueError(f"x_init must have dtype torch.long, got {x_init.dtype}.")
        if x_init.numel() > 0 and bool(
            ((x_init < 0) | (x_init >= self.vocabulary_size)).any()
        ):
            raise ValueError(
                f"x_init token IDs must lie in [0, {self.vocabulary_size - 1}]."
            )

        if isinstance(div_free, bool):
            raise TypeError(
                f"div_free must be a real number or callable, got {type(div_free).__name__}."
            )
        div_free_fn: Optional[Callable[[Any], Any]] = (
            div_free if callable(div_free) else None
        )
        div_free_const: Optional[float] = (
            None if callable(div_free) else _validate_div_free_value(div_free)
        )
        div_free_const_positive = (
            False if div_free_const is None else div_free_const > 0.0
        )
        if div_free_const_positive and self.source_distribution_p is None:
            raise AssertionError(
                "Source distribution p must be specified in order to add a divergence-free term to the probability velocity."
            )
        scheduler = self.path.scheduler
        need_singular_guard = not (
            _is_builtin_condot(scheduler)
            or (
                _is_builtin_poly(scheduler)
                and cast(PolynomialConvexScheduler, scheduler).n >= 1.0
            )
        )

        # Plan integration times and snapshots once, outside the sampling loop.
        t_dtype = torch.promote_types(time_grid.dtype, torch.float32)
        time_grid = time_grid.to(device="cpu", dtype=t_dtype)
        if not bool(torch.isfinite(time_grid).all()):
            raise ValueError("time_grid must contain only finite values.")
        if bool(((time_grid < 0.0) | (time_grid > 1.0)).any()):
            raise ValueError("time_grid values must lie in [0, 1].")
        t_final = time_grid[-1].item()
        if step_size is None:
            if (time_grid[1:] < time_grid[:-1]).any():
                raise ValueError("Explicit integration times must be nondecreasing.")
            t_discretization = time_grid
        else:
            step_val: Any = step_size
            if isinstance(step_val, Tensor):
                if step_val.numel() != 1:
                    raise TypeError(
                        f"step_size must be a real scalar or 1-element tensor, got shape {tuple(step_val.shape)}."
                    )
                if step_val.dtype == torch.bool or step_val.is_complex():
                    raise TypeError(
                        f"step_size must be a real number, got tensor dtype {step_val.dtype}."
                    )
                step_val = step_val.detach().item()
            elif isinstance(step_val, np.ndarray):
                if step_val.size != 1:
                    raise TypeError(
                        f"step_size must be a real scalar or 1-element array, got shape {step_val.shape}."
                    )
                if step_val.dtype.kind in ("b", "c") or not np.issubdtype(
                    step_val.dtype, np.number
                ):
                    raise TypeError(
                        f"step_size must be a real number, got array dtype {step_val.dtype}."
                    )
                step_val = step_val.item()
            elif isinstance(step_val, np.generic) and hasattr(step_val, "item"):
                step_val = step_val.item()
            if isinstance(step_val, bool) or not isinstance(step_val, numbers.Real):
                raise TypeError(
                    f"step_size must be a real number, got {type(step_size).__name__}."
                )
            try:
                step_size_f = float(step_val)
            except OverflowError as exc:
                raise ValueError(
                    f"step_size must be finite, got {step_size!r}."
                ) from exc
            if not math.isfinite(step_size_f) or step_size_f <= 0.0:
                raise ValueError(f"step_size must be positive, got {step_size!r}.")
            t_init = time_grid[0].item()
            if not (t_final - t_init) > step_size_f:
                raise AssertionError(
                    f"Time interval [time_grid[0], time_grid[-1]] must be larger than step_size. Got a time interval [{t_init}, {t_final}] and step_size {step_size}."
                )
            n_steps = math.ceil((t_final - t_init) / step_size_f)
            grid_pts = [t_init + step_size_f * i for i in range(n_steps)]
            while len(grid_pts) > 1 and grid_pts[-1] >= t_final:
                grid_pts.pop()
            t_discretization = torch.tensor(
                grid_pts + [t_final],
                device="cpu",
                dtype=t_dtype,
            )
            keep = len(t_discretization) - 1
            t_last_val = t_discretization[-1].item()
            while keep > 1 and t_discretization[keep - 1].item() >= t_last_val:
                keep -= 1
            if keep < len(t_discretization) - 1:
                t_discretization = torch.cat(
                    [t_discretization[:keep], t_discretization[-1:]]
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

        # Evaluate and validate callable div_free upfront for every CTMC step before
        # any model calls so invalid return values or missing source_distribution_p
        # fail loud after 0 model evaluations AND tensor callbacks execute with
        # zero per-step CUDA host syncs inside the sampling loop.
        n_ctmc_steps = max(n_steps - 1, 0) if denoise_final_step else n_steps
        div_free_vals_cpu: Optional[List[float]] = None
        any_div_free_positive = div_free_const_positive
        if div_free_fn is not None:
            n_df_evals = max(n_ctmc_steps, 1) if n_steps >= 1 else 0
            div_free_vals_cpu = [
                _validate_div_free_value(
                    div_free_fn(t_discretization[i : i + 1].clone())
                )
                for i in range(n_df_evals)
            ]
            any_div_free_positive = any(v > 0.0 for v in div_free_vals_cpu)
            if any_div_free_positive and self.source_distribution_p is None:
                raise AssertionError(
                    "Source distribution p must be specified in order to add a divergence-free term to the probability velocity."
                )

        # Precompute independent left-inclusive and reversed right-inclusive
        # cumulative sums once on CPU in float64 (avoiding an unused GPU copy
        # and extra GPU->CPU finiteness syncs) so positive div_free steps
        # compute exact off-diagonal rates and sample p_0(. | x != x_t) in
        # O(B * L + V) memory without subtraction cancellation (1 - (1 - eps)),
        # (B, ..., V) one-hot rate tensors, or mask_jump.sum() host syncs.
        p0_prefix_inc: Optional[Tensor] = None
        p0_suffix_rev: Optional[Tensor] = None
        p0_left_excl: Optional[Tensor] = None
        p0_right_excl: Optional[Tensor] = None
        p0_prefix_sub: Optional[Tensor] = None
        p0_suffix_sub: Optional[Tensor] = None
        p0_total_subnormal = False
        subnormal_scale = float(2.0**60)
        subnormal_thresh = float(2.0**-969)
        if self.source_distribution_p is not None and any_div_free_positive:
            if (
                not isinstance(self.source_distribution_p, Tensor)
                or self.source_distribution_p.dtype == torch.bool
                or self.source_distribution_p.dtype.is_complex
            ):
                raise TypeError("source_distribution_p must be a real numeric Tensor.")
            if self.source_distribution_p.shape != torch.Size([self.vocabulary_size]):
                raise AssertionError(
                    f"Source distribution p dimension must match the vocabulary size {self.vocabulary_size}. Got {self.source_distribution_p.shape}."
                )
            p0_cpu = self.source_distribution_p.detach().to(
                device="cpu", dtype=torch.float64
            )
            if not bool(torch.isfinite(p0_cpu).all()) or bool((p0_cpu < 0).any()):
                raise ValueError(
                    "source_distribution_p must be finite, non-negative, and have positive sum."
                )
            p0_prefix_inc_cpu = torch.cumsum(p0_cpu, dim=0)
            p0_total_f64 = p0_prefix_inc_cpu[-1]
            if not bool(torch.isfinite(p0_total_f64)) or not bool(p0_total_f64 > 0):
                raise ValueError(
                    "source_distribution_p must be finite, non-negative, and have positive sum."
                )
            # The divergence-free term needs a probability vector (its rates must
            # sum to zero), so normalize the weights once, as the entrance step does.
            # Weights within 2^-10 of a unit sum (normalized probabilities rounded
            # to float32 or float16) are used as given, so their samples do not change.
            if not bool((p0_total_f64 - 1.0).abs() <= 2.0**-10):
                p0_cpu = p0_cpu / p0_total_f64
                p0_prefix_inc_cpu = torch.cumsum(p0_cpu, dim=0)
            p0_suffix_rev_cpu = torch.cumsum(p0_cpu.flip(0), dim=0)
            # Keep 1-D cumulative tables and within-side inverse-CDF sampling in
            # float64 (falling back to float32 only on MPS where float64 is
            # unavailable) so small positive weights (e.g. 2^-25 across K=65536
            # tokens) never collapse to zero-width intervals.
            cdf_dtype = torch.float32 if x_init.device.type == "mps" else torch.float64
            if not bool(
                torch.isfinite(p0_prefix_inc_cpu[-1].to(dtype=cdf_dtype))
            ) or not bool(torch.isfinite(p0_suffix_rev_cpu[-1].to(dtype=cdf_dtype))):
                raise ValueError(
                    f"source_distribution_p overflows {cdf_dtype}; rescale weights."
                )
            p0_prefix_inc = p0_prefix_inc_cpu.to(device=x_init.device, dtype=cdf_dtype)
            p0_suffix_rev = p0_suffix_rev_cpu.to(device=x_init.device, dtype=cdf_dtype)
            zero_dev = torch.zeros(1, device=x_init.device, dtype=cdf_dtype)
            p0_left_excl = torch.cat([zero_dev, p0_prefix_inc[:-1]])
            p0_right_excl = torch.cat([zero_dev, p0_suffix_rev[:-1]]).flip(0)
            if cdf_dtype == torch.float64 and bool(
                ((p0_cpu > 0.0) & (p0_cpu < subnormal_thresh)).any()
            ):
                # Scale subnormal float64 CDF entries by 2^60 into full-precision
                # normal numbers so u * mass does not suffer nearest-even rounding bias.
                p0_prefix_sub = (
                    p0_prefix_inc_cpu.clamp(max=float(2.0**-900)) * subnormal_scale
                ).to(device=x_init.device, dtype=torch.float64)
                p0_suffix_sub = (
                    p0_suffix_rev_cpu.clamp(max=float(2.0**-900)) * subnormal_scale
                ).to(device=x_init.device, dtype=torch.float64)
                p0_total_subnormal = bool(p0_prefix_inc_cpu[-1] < subnormal_thresh)

        # Precompute scheduler rate components once across the full time grid
        # for exact built-in convex schedulers so the sampling loop avoids
        # per-step scheduler launches, duplicate scheduler(t_next) calls, and
        # per-step bool(k_t == 0) CUDA host syncs without speculatively calling
        # unknown custom schedulers with multi-element t.
        k_all: Optional[Tensor] = None
        k_end: Optional[Tensor] = None
        d_k_all: Optional[Tensor] = None
        fwd_num_all: Optional[Tensor] = None
        fwd_den_all: Optional[Tensor] = None
        rev_num_all: Optional[Tensor] = None
        rev_den_all: Optional[Tensor] = None
        odds_all: Optional[Tensor] = None
        zero_df_jump_prob_all: Optional[Tensor] = None
        k_is_zero_cpu: Optional[List[bool]] = None
        k_is_pos_cpu: Optional[List[bool]] = None
        h1_coef_all: Optional[Tensor] = None
        h0_coef_all: Optional[Tensor] = None
        need_fallback_cpu: Optional[List[bool]] = None
        pre_rate_dtype: Optional[torch.dtype] = None
        if n_ctmc_steps >= 1 and (
            _is_builtin_condot(scheduler) or _is_builtin_poly(scheduler)
        ):
            t_sched = t_discretization[:-1]
            (
                k_all,
                d_k_all,
                fwd_num_all,
                fwd_den_all,
                rev_num_all,
                rev_den_all,
                odds_all,
            ) = self._scheduler_rate_components(t_sched)
            h_all = t_discretization[1:] - t_sched
            h_fwd_all = _safe_hazard_coef(
                h_all.to(dtype=fwd_num_all.dtype), 1.0, fwd_num_all, fwd_den_all
            )
            jp_dtype = torch.float32 if x_init.device.type == "mps" else torch.float64
            zero_df_jump_prob_all = (-torch.expm1(-h_fwd_all)).to(dtype=jp_dtype)
            if need_singular_guard:
                k_next_all = self.path.scheduler(t=t_discretization[1:]).alpha_t.to(
                    dtype=jp_dtype
                )
                k_all_jp = k_all.to(dtype=jp_dtype)
                integrated_all = ((k_next_all - k_all_jp) / (1.0 - k_all_jp)).clamp(
                    0.0, 1.0
                )
                zero_df_jump_prob_all = torch.where(
                    torch.isinf(h_fwd_all) & (k_all < 1),
                    integrated_all,
                    zero_df_jump_prob_all,
                )
            if any_div_free_positive:
                # For exact PolynomialConvexScheduler, kappa(t) == 0 iff t == 0
                # (avoiding float32 underflow of t**n to 0 for large n at small t).
                # Vectorized once-per-call precomputation of div_free > 0 jump
                # hazards across all n_ctmc_steps CTMC steps (eliminating per-step
                # log/exp/where hazard and fallback dispatch overhead) and one
                # combined host transfer for all step-control flags.
                if not denoise_final_step:
                    k_end = self.path.scheduler(t=t_discretization[-1:]).alpha_t
                if _is_builtin_poly(scheduler):
                    k_zero_t = t_sched == 0
                    k_pos_t = (
                        t_discretization > 0 if not denoise_final_step else t_sched > 0
                    )
                else:
                    k_zero_t = k_all == 0
                    k_pos_t = (
                        torch.cat([k_all, cast(Tensor, k_end)]) > 0
                        if not denoise_final_step
                        else k_all > 0
                    )
                p0_left_excl_pre = cast(Tensor, p0_left_excl)
                pre_rate_dtype = torch.promote_types(
                    fwd_num_all.dtype, p0_left_excl_pre.dtype
                )
                h_all_r = h_all[:n_ctmc_steps].to(dtype=pre_rate_dtype)
                if div_free_vals_cpu is not None:
                    df_t = torch.tensor(
                        div_free_vals_cpu[:n_ctmc_steps],
                        device=x_init.device,
                        dtype=pre_rate_dtype,
                    )
                    sc_t = torch.clamp(df_t, min=1.0)
                    f1_all: Union[float, Tensor] = (1.0 / sc_t) + (df_t / sc_t)
                    f0_all: Union[float, Tensor] = df_t / sc_t
                else:
                    df_s = cast(float, div_free_const)
                    sc_s = max(1.0, df_s)
                    f1_all = (1.0 / sc_s) + (df_s / sc_s)
                    f0_all = df_s / sc_s
                h1_coef_all = _safe_hazard_coef(
                    h_all_r,
                    f1_all,
                    fwd_num_all[:n_ctmc_steps].to(dtype=pre_rate_dtype),
                    fwd_den_all[:n_ctmc_steps].to(dtype=pre_rate_dtype),
                ).to(dtype=pre_rate_dtype)
                h0_coef_all = _safe_hazard_coef(
                    h_all_r,
                    f0_all,
                    rev_num_all[:n_ctmc_steps].to(dtype=pre_rate_dtype),
                    rev_den_all[:n_ctmc_steps].to(dtype=pre_rate_dtype),
                ).to(dtype=pre_rate_dtype)
                fb_t = torch.isinf(h1_coef_all) | torch.isinf(h0_coef_all)
                packed_flags = (
                    torch.cat([k_zero_t, k_pos_t, fb_t]).to(device="cpu").tolist()
                )
                n_k = len(t_sched)
                n_pos = len(k_pos_t)
                k_is_zero_cpu = packed_flags[:n_k]
                k_is_pos_cpu = packed_flags[n_k : n_k + n_pos]
                need_fallback_cpu = packed_flags[n_k + n_pos :]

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
                if denoise_final_step and i == n_steps - 1:
                    x_t = x_1
                else:
                    if (
                        k_all is not None
                        and d_k_all is not None
                        and fwd_num_all is not None
                        and fwd_den_all is not None
                        and rev_num_all is not None
                        and rev_den_all is not None
                        and odds_all is not None
                    ):
                        k_t = k_all[i : i + 1]
                        d_k_t = d_k_all[i : i + 1]
                        fwd_num = fwd_num_all[i : i + 1]
                        fwd_den = fwd_den_all[i : i + 1]
                        rev_num = rev_num_all[i : i + 1]
                        rev_den = rev_den_all[i : i + 1]
                        odds_t = odds_all[i : i + 1]
                    else:
                        k_t, d_k_t, fwd_num, fwd_den, rev_num, rev_den, odds_t = (
                            self._scheduler_rate_components(t)
                        )
                    if div_free_vals_cpu is not None:
                        div_free_t: float = div_free_vals_cpu[i]
                        div_free_positive = div_free_t > 0.0
                    else:
                        div_free_t = cast(float, div_free_const)
                        div_free_positive = div_free_const_positive

                    if not div_free_positive:
                        # O(1) fast path when div_free <= 0: the only non-zero
                        # off-diagonal transition rate is d_k_t / (1 - k_t) toward
                        # x_1 (tokens already equal to x_1 remain unchanged).
                        # Zero-div-free scalar jump probability in t's dtype
                        # (precomputed once for built-in schedulers; compute
                        # h * base_rate in base_rate's float64 precision before
                        # -expm1 so extreme polynomial powers never overflow or
                        # underflow float32).
                        if zero_df_jump_prob_all is not None:
                            jump_prob = zero_df_jump_prob_all[i : i + 1]
                        else:
                            h_r = h.to(dtype=fwd_num.dtype)
                            rate = fwd_num / fwd_den
                            h_fwd = torch.where(
                                torch.isinf(rate),
                                (h_r * fwd_num) / fwd_den,
                                h_r * rate,
                            )
                            jp_dt = (
                                torch.float32
                                if x_t.device.type == "mps"
                                else torch.float64
                            )
                            jump_prob = (-torch.expm1(-h_fwd)).to(dtype=jp_dt)
                            if need_singular_guard:
                                # At singular initial points where the forward hazard
                                # diverges while k_t < 1 (e.g. PolynomialConvexScheduler(n=0.5)
                                # at t=0), use the exact integrated conditional jump
                                # probability (k_next - k_t) / (1 - k_t).
                                is_singular = torch.isinf(h_fwd) & (k_t < 1)
                                k_next = self.path.scheduler(t=t_next).alpha_t.to(
                                    dtype=jp_dt
                                )
                                k_t_jp = k_t.to(dtype=jp_dt)
                                integrated_prob = (
                                    (k_next - k_t_jp) / (1.0 - k_t_jp)
                                ).clamp(0.0, 1.0)
                                jump_prob = torch.where(
                                    is_singular, integrated_prob, jump_prob
                                )
                        u_dt = (
                            torch.float32 if x_t.device.type == "mps" else torch.float64
                        )
                        mask_jump = torch.rand(
                            size=x_t.shape, device=x_t.device, dtype=u_dt
                        ) < jump_prob.to(dtype=u_dt)
                        x_t = torch.where(mask_jump, x_1, x_t)
                    else:
                        p0_prefix_inc_t = cast(Tensor, p0_prefix_inc)
                        p0_suffix_rev_t = cast(Tensor, p0_suffix_rev)
                        p0_left_excl_t = cast(Tensor, p0_left_excl)
                        p0_right_excl_t = cast(Tensor, p0_right_excl)
                        div_free_scalar: float = div_free_t
                        scale_c: float = max(1.0, div_free_scalar)
                        h1_direct_custom: Optional[Tensor] = None
                        h0_direct_custom: Optional[Tensor] = None
                        custom_direct_ok = False
                        custom_rate_dtype: Optional[torch.dtype] = None
                        if k_is_zero_cpu is not None:
                            k_is_zero_step = k_is_zero_cpu[i]
                        else:
                            # Combine the k_t == 0 check and the finite positive
                            # direct-hazard check into one 2-bool host transfer
                            # so custom schedulers skip log-space & fallback ops
                            # on regular steps without adding a per-step sync.
                            custom_rate_dtype = torch.promote_types(
                                fwd_num.dtype, p0_left_excl_t.dtype
                            )
                            h_r_c = h.to(dtype=custom_rate_dtype).reshape(())
                            f1_c = (1.0 / scale_c) + (div_free_scalar / scale_c)
                            f0_c = div_free_scalar / scale_c
                            h1_direct_custom = (h_r_c * f1_c) * (
                                fwd_num.to(dtype=custom_rate_dtype).reshape(())
                                / fwd_den.to(dtype=custom_rate_dtype).reshape(())
                            )
                            h0_direct_custom = (h_r_c * f0_c) * (
                                rev_num.to(dtype=custom_rate_dtype).reshape(())
                                / rev_den.to(dtype=custom_rate_dtype).reshape(())
                            )
                            flags_cpu = (
                                torch.stack(
                                    [
                                        torch.all(k_t == 0),
                                        torch.isfinite(h1_direct_custom)
                                        & (h1_direct_custom > 0)
                                        & torch.isfinite(h0_direct_custom)
                                        & (h0_direct_custom > 0),
                                    ]
                                )
                                .to(device="cpu")
                                .tolist()
                            )
                            k_is_zero_step = bool(flags_cpu[0])
                            custom_direct_ok = bool(flags_cpu[1])
                        if k_is_zero_step:
                            # At k_t == 0 the integrated refresh rate diverges. Draw the
                            # entrance marginal from the validated float64 source CDF so
                            # extreme weights never underflow/overflow dtype_categorical.
                            k_next = (
                                k_all[i + 1 : i + 2]
                                if k_all is not None and i + 1 < len(k_all)
                                else (
                                    k_end
                                    if k_end is not None
                                    else self.path.scheduler(t_next).alpha_t
                                )
                            )
                            k_next_positive = (
                                k_is_pos_cpu[i + 1]
                                if k_is_pos_cpu is not None
                                else bool(torch.any(k_next > 0))
                            )
                            if x_t.numel() > 0 and k_next_positive:
                                total = p0_prefix_inc_t[-1]
                                u_ent_raw = torch.rand(
                                    size=x_t.shape,
                                    device=x_t.device,
                                    dtype=p0_prefix_inc_t.dtype,
                                )
                                if p0_prefix_sub is not None and p0_total_subnormal:
                                    total_sc = total * subnormal_scale
                                    u_ent = torch.minimum(
                                        u_ent_raw * total_sc,
                                        torch.nextafter(
                                            total_sc, torch.zeros_like(total_sc)
                                        ),
                                    )
                                    source_token = torch.searchsorted(
                                        p0_prefix_sub, u_ent, right=True
                                    )
                                else:
                                    u_ent = torch.minimum(
                                        u_ent_raw * total,
                                        torch.nextafter(total, torch.zeros_like(total)),
                                    )
                                    source_token = torch.searchsorted(
                                        p0_prefix_inc_t, u_ent, right=True
                                    )
                                gate = torch.rand(
                                    size=x_t.shape,
                                    device=x_t.device,
                                    dtype=p0_prefix_inc_t.dtype,
                                ) < k_next.to(dtype=p0_prefix_inc_t.dtype)
                                x_t = torch.where(gate, x_1, source_token)
                        else:
                            # Exact O(B * L + V) transition for div_free > 0:
                            #   u_t(x | x_t, x_1) = a * delta_{x_1}(x) + b * p_0(x)  for x != x_t
                            # where a = (d_k_t / (1 - k_t)) * (1 + div_free_t) and
                            # b = div_free_t * d_k_t / k_t.
                            if (
                                h1_coef_all is not None
                                and h0_coef_all is not None
                                and pre_rate_dtype is not None
                                and need_fallback_cpu is not None
                            ):
                                rate_dtype = pre_rate_dtype
                                h1_coef = h1_coef_all[i]
                                h0_coef = h0_coef_all[i]
                                check_fallback = need_fallback_cpu[i]
                            elif (
                                custom_direct_ok
                                and custom_rate_dtype is not None
                                and h1_direct_custom is not None
                                and h0_direct_custom is not None
                            ):
                                rate_dtype = custom_rate_dtype
                                h1_coef = h1_direct_custom
                                h0_coef = h0_direct_custom
                                check_fallback = False
                            else:
                                rate_dtype = (
                                    custom_rate_dtype
                                    if custom_rate_dtype is not None
                                    else torch.promote_types(
                                        fwd_num.dtype, p0_left_excl_t.dtype
                                    )
                                )
                                h_r = h.to(dtype=rate_dtype).reshape(())
                                h1_coef = _safe_hazard_coef(
                                    h_r,
                                    (1.0 / scale_c) + (div_free_scalar / scale_c),
                                    fwd_num.to(dtype=rate_dtype).reshape(()),
                                    fwd_den.to(dtype=rate_dtype).reshape(()),
                                ).to(dtype=rate_dtype)
                                h0_coef = _safe_hazard_coef(
                                    h_r,
                                    div_free_scalar / scale_c,
                                    rev_num.to(dtype=rate_dtype).reshape(()),
                                    rev_den.to(dtype=rate_dtype).reshape(()),
                                ).to(dtype=rate_dtype)
                                check_fallback = True
                            left_mass = p0_left_excl_t[x_t]
                            right_mass = p0_right_excl_t[x_t]
                            other_mass = left_mass + right_mass
                            zero_rate = torch.zeros(
                                (), device=x_t.device, dtype=rate_dtype
                            )
                            h1_norm = torch.where(x_1 != x_t, h1_coef, zero_rate)
                            other_mass_r = other_mass.to(dtype=rate_dtype)
                            if check_fallback:
                                h0_norm = torch.where(
                                    other_mass > 0,
                                    _safe_hazard_coef(
                                        h.to(dtype=rate_dtype).reshape(()),
                                        div_free_scalar / scale_c,
                                        rev_num.to(dtype=rate_dtype).reshape(()),
                                        rev_den.to(dtype=rate_dtype).reshape(()),
                                        extra_factor=other_mass_r,
                                    ).to(dtype=rate_dtype),
                                    zero_rate,
                                )
                            else:
                                h0_norm = torch.where(
                                    other_mass > 0,
                                    h0_coef * other_mass_r,
                                    zero_rate,
                                )
                            total_hazard = (h1_norm + h0_norm) * scale_c
                            jump_prob = -torch.expm1(-total_hazard)
                            mask_jump = (
                                torch.rand(
                                    size=x_t.shape, device=x_t.device, dtype=rate_dtype
                                )
                                < jump_prob
                            )

                            # Conditional on jumping: pick x_1 with probability
                            # h1_norm / (h1_norm + h0_norm) = 1 / (1 + h0_norm / h1_norm).
                            # On finite steps (check_fallback=False), use std_ratio directly
                            # with zero extra fallback ops; when a hazard overflows, fall back
                            # to the cancelled scale-free ratio to avoid inf / inf = NaN.
                            std_ratio = 1.0 / (1.0 + h0_norm / h1_norm)
                            if check_fallback:
                                odds_r = odds_t.to(dtype=rate_dtype).reshape(())
                                any_inf = torch.isinf(h0_norm) | torch.isinf(h1_norm)
                                both_inf = torch.isinf(h0_norm) & torch.isinf(h1_norm)
                                use_fallback = both_inf | (
                                    any_inf & torch.isfinite(odds_r)
                                )
                                c_frac = (div_free_scalar / scale_c) / (
                                    (1.0 / scale_c) + (div_free_scalar / scale_c)
                                )
                                fallback_ratio = torch.where(
                                    x_1 != x_t,
                                    1.0
                                    / (
                                        1.0
                                        + torch.where(
                                            other_mass > 0,
                                            (c_frac * odds_r)
                                            * other_mass.to(dtype=rate_dtype),
                                            zero_rate,
                                        )
                                    ),
                                    zero_rate,
                                )
                                ratio_x1 = torch.where(
                                    use_fallback, fallback_ratio, std_ratio
                                )
                            else:
                                ratio_x1 = std_ratio
                            choose_x1 = (
                                torch.rand(
                                    size=x_t.shape, device=x_t.device, dtype=rate_dtype
                                )
                                < ratio_x1
                            )
                            safe_other = torch.where(
                                other_mass > 0, other_mass, torch.ones_like(other_mass)
                            )
                            pick_left = (right_mass == 0) | (
                                torch.rand(
                                    size=x_t.shape,
                                    device=x_t.device,
                                    dtype=p0_left_excl_t.dtype,
                                )
                                < left_mass / safe_other
                            )
                            u_side = torch.rand(
                                size=x_t.shape,
                                device=x_t.device,
                                dtype=p0_left_excl_t.dtype,
                            )
                            u_left = torch.minimum(
                                u_side * left_mass,
                                torch.nextafter(left_mass, torch.zeros_like(left_mass)),
                            )
                            left_sample = torch.searchsorted(
                                p0_prefix_inc_t, u_left, right=True
                            )
                            u_right = torch.minimum(
                                u_side * right_mass,
                                torch.nextafter(
                                    right_mass, torch.zeros_like(right_mass)
                                ),
                            )
                            right_sample = (
                                self.vocabulary_size - 1
                            ) - torch.searchsorted(p0_suffix_rev_t, u_right, right=True)
                            if p0_prefix_sub is not None and p0_suffix_sub is not None:
                                sub_l = (left_mass > 0.0) & (
                                    left_mass < subnormal_thresh
                                )
                                lm_sc = torch.where(
                                    sub_l,
                                    left_mass * subnormal_scale,
                                    torch.ones_like(left_mass),
                                )
                                ul_sc = torch.minimum(
                                    u_side * lm_sc,
                                    torch.nextafter(lm_sc, torch.zeros_like(lm_sc)),
                                )
                                left_sample = torch.where(
                                    sub_l,
                                    torch.searchsorted(
                                        p0_prefix_sub, ul_sc, right=True
                                    ),
                                    left_sample,
                                )
                                sub_r = (right_mass > 0.0) & (
                                    right_mass < subnormal_thresh
                                )
                                rm_sc = torch.where(
                                    sub_r,
                                    right_mass * subnormal_scale,
                                    torch.ones_like(right_mass),
                                )
                                ur_sc = torch.minimum(
                                    u_side * rm_sc,
                                    torch.nextafter(rm_sc, torch.zeros_like(rm_sc)),
                                )
                                right_sample = torch.where(
                                    sub_r,
                                    (self.vocabulary_size - 1)
                                    - torch.searchsorted(
                                        p0_suffix_sub, ur_sc, right=True
                                    ),
                                    right_sample,
                                )
                            p0_sample = torch.where(
                                pick_left, left_sample, right_sample
                            )
                            jump_target = torch.where(choose_x1, x_1, p0_sample)
                            x_t = torch.where(mask_jump, jump_target, x_t)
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
