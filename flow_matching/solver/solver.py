# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple, Union

from torch import nn, Tensor


class Solver(ABC, nn.Module):
    """Abstract base class for solvers."""

    def __setattr__(self, name: str, value: Any) -> None:
        modules = self.__dict__.get("_modules")
        if (
            modules is not None
            and name in modules
            and value is not None
            and not isinstance(value, nn.Module)
            and callable(value)
        ):
            del modules[name]
        super().__setattr__(name, value)

    @abstractmethod
    def sample(
        self, x_init: Tensor, step_size: Optional[float], *args: Any, **kwargs: Any
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Sample from the learned flow or stochastic process starting at ``x_init``.

        Args:
            x_init (Tensor): Initial state at the start of the time grid.
            step_size (Optional[float]): Discretization step size, or ``None``
                to step directly along ``time_grid`` or use an adaptive solver.
            *args (Any): Solver-specific positional arguments.
            **kwargs (Any): Solver-specific keyword arguments and model extras.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: Sampled states (or trajectory),
            optionally paired with log-likelihoods.
        """
        ...
