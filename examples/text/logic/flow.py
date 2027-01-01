# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from torch import Tensor
from torch.nn.modules.loss import _Loss


class SourceDistribution(ABC):
    @property
    @abstractmethod
    def masked(self) -> bool: ...

    @property
    def mask_token(self) -> Optional[int]:
        return None

    @abstractmethod
    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor: ...

    @abstractmethod
    def sample_like(self, tensor_like: Tensor) -> Tensor: ...


class MaskedSourceDistribution(SourceDistribution):
    def __init__(self, mask_token: int) -> None:
        self._mask_token = mask_token

    @property
    def mask_token(self) -> int:
        return self._mask_token

    @property
    def masked(self) -> bool:
        return True

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        return torch.full(tensor_size, self.mask_token, dtype=torch.long, device=device)

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        return torch.full_like(tensor_like, self.mask_token, dtype=torch.long)


class UniformSourceDistribution(SourceDistribution):
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    @property
    def masked(self) -> bool:
        return False

    def sample(self, tensor_size: Tuple[int, ...], device: torch.device) -> Tensor:
        return torch.randint(
            size=tensor_size, high=self.vocab_size, dtype=torch.long, device=device
        )

    def sample_like(self, tensor_like: Tensor) -> Tensor:
        return torch.randint_like(tensor_like, high=self.vocab_size, dtype=torch.long)


def get_path(
    scheduler_type: str, exponent: Optional[float] = None
) -> MixtureDiscreteProbPath:
    if scheduler_type == "polynomial":
        if exponent is None:
            raise ValueError("exponent must be provided for polynomial scheduler.")
        scheduler = PolynomialConvexScheduler(n=exponent)
    else:
        raise ValueError(
            f"Unsupported scheduler_type {scheduler_type!r} "
            "(supported: ['polynomial'])."
        )

    return MixtureDiscreteProbPath(scheduler=scheduler)


def get_source_distribution(
    source_distribution: str, vocab_size: int
) -> SourceDistribution:
    if source_distribution == "mask":
        return MaskedSourceDistribution(mask_token=vocab_size)
    elif source_distribution == "uniform":
        return UniformSourceDistribution(vocab_size=vocab_size)
    else:
        raise ValueError(
            f"Unsupported source_distribution {source_distribution!r} "
            "(supported: ['mask', 'uniform'])."
        )


def get_loss_function(
    loss_function: str, path: Optional[MixtureDiscreteProbPath] = None
) -> _Loss:
    if loss_function == "cross_entropy":
        return torch.nn.CrossEntropyLoss()
    elif loss_function == "generalized_kl":
        if path is None:
            raise ValueError("path must be provided for generalized_kl loss.")

        return MixturePathGeneralizedKL(path=path)
    else:
        raise ValueError(
            f"Unsupported loss_function {loss_function!r} "
            "(supported: ['cross_entropy', 'generalized_kl'])."
        )
