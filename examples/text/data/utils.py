# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# This implementation is adapted from https://github.com/pytorch/data/blob/main/torchdata/stateful_dataloader/sampler.py#L132
# which is released under BSD-3 license

import itertools
from collections.abc import Mapping
from typing import Any, cast, Dict, Optional, Sized

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler


def _batch_sample_count(batch: Any) -> int:
    if isinstance(batch, Mapping):
        if "input_ids" in batch:
            return len(batch["input_ids"])
        if batch:
            return len(next(iter(batch.values())))
        return 0
    if isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], Tensor):
        return int(batch[0].shape[0])
    return len(batch)


def cycle_loader(dataloader: DataLoader, sampler: Optional[Sampler] = None):
    tracked_sampler = (
        sampler if sampler is not None else getattr(dataloader, "sampler", None)
    )
    # Enable consumed-cursor tracking eagerly before the first next() call so
    # snapshots taken before stepping an iterator preserve restored cursors.
    if isinstance(tracked_sampler, StatefulDistributedSampler):
        tracked_sampler._tracking_consumed = True

    def _iter_batches():
        consecutive_empty_epochs = 0
        owner_token = object()
        try:
            setattr(dataloader, "_cycle_loader_owner", owner_token)
        except (AttributeError, TypeError):
            pass
        try:
            while True:
                started_mid_epoch = (
                    isinstance(tracked_sampler, StatefulDistributedSampler)
                    and tracked_sampler.consumed > 0
                )
                yielded_any = False
                for data in dataloader:
                    yielded_any = True
                    consecutive_empty_epochs = 0
                    if isinstance(tracked_sampler, StatefulDistributedSampler):
                        tracked_sampler.mark_consumed(_batch_sample_count(data))
                    yield data
                if not yielded_any:
                    consecutive_empty_epochs += 1
                    # Allow one wrap only when a resumed StatefulDistributedSampler
                    # started past the end of its previous epoch (consumed > 0).
                    if not started_mid_epoch or consecutive_empty_epochs > 1:
                        raise ValueError(
                            "DataLoader yielded zero batches; check dataset length and batch_size/drop_last."
                        )
                if isinstance(tracked_sampler, StatefulDistributedSampler):
                    if tracked_sampler._epoch_advanced_on_consume:
                        tracked_sampler._epoch_advanced_on_consume = False
                    else:
                        tracked_sampler.consumed = 0
                        tracked_sampler.set_epoch(tracked_sampler.epoch + 1)
                elif tracked_sampler is not None and hasattr(
                    tracked_sampler, "set_epoch"
                ):
                    next_epoch = getattr(tracked_sampler, "epoch", 0) + 1
                    tracked_sampler.set_epoch(next_epoch)
        finally:
            # Only shut down persistent DataLoader workers if no newer
            # cycle_loader(dataloader) iterator has taken ownership.
            if getattr(dataloader, "_cycle_loader_owner", None) is owner_token:
                dl_iter = getattr(dataloader, "_iterator", None)
                if dl_iter is not None:
                    shutdown = getattr(dl_iter, "_shutdown_workers", None)
                    if callable(shutdown):
                        shutdown()
                    try:
                        dataloader._iterator = None
                    except AttributeError:
                        pass
                try:
                    delattr(dataloader, "_cycle_loader_owner")
                except AttributeError:
                    pass

    return _iter_batches()


class StatefulDistributedSampler(torch.utils.data.distributed.DistributedSampler):
    """
    From: https://github.com/pytorch/data/blob/main/torchdata/stateful_dataloader/sampler.py#L132
    """

    _YIELDED = "yielded"
    _EPOCH = "epoch"
    _SEED = "seed"
    _DATASET_LEN = "dataset_len"

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        super().__init__(dataset, num_replicas, rank, shuffle, seed, drop_last)
        self.yielded = 0
        self.consumed = 0
        self._tracking_consumed = False
        self._epoch_advanced_on_consume = False
        self.next_yielded: Optional[int] = None

    def mark_consumed(self, num_samples: int) -> None:
        """Advance the consumed-sample cursor used by multi-worker DataLoaders."""
        self._tracking_consumed = True
        total = len(self)
        if total > 0:
            next_consumed = self.consumed + num_samples
            if next_consumed >= total:
                self.consumed = next_consumed % total
                self.set_epoch(self.epoch + 1)
                self._epoch_advanced_on_consume = True
            else:
                self.consumed = next_consumed
                self._epoch_advanced_on_consume = False
        else:
            self.consumed = 0
            self._epoch_advanced_on_consume = False

    def __iter__(self):
        self.yielded = 0
        if self.next_yielded is not None:
            self.yielded = self.next_yielded
            self.next_yielded = None
        it = super().__iter__()
        for idx in itertools.islice(it, self.yielded, None):
            self.yielded += 1
            yield idx

    def state_dict(self) -> Dict[str, Any]:
        cursor = self.consumed if self._tracking_consumed else self.yielded
        return {
            self._YIELDED: cursor,
            self._EPOCH: int(self.epoch),
            self._SEED: int(self.seed),
            self._DATASET_LEN: len(cast(Sized, self.dataset)),
        }

    def validate_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Non-mutating preflight validation of a sampler checkpoint state_dict."""
        if not isinstance(state_dict, Mapping) or self._YIELDED not in state_dict:
            raise ValueError("Invalid state_dict")
        if self._DATASET_LEN in state_dict:
            raw_ds_len = state_dict[self._DATASET_LEN]
            if type(raw_ds_len) is not int or raw_ds_len < 0:
                raise ValueError(
                    f"Sampler dataset_len must be a non-negative exact int, got {raw_ds_len!r}"
                )
            cur_ds_len = len(cast(Sized, self.dataset))
            if raw_ds_len != cur_ds_len:
                raise ValueError(
                    f"Sampler dataset_len mismatch: checkpoint had {raw_ds_len} "
                    f"items, but current dataset has {cur_ds_len} items."
                )
        raw = state_dict[self._YIELDED]
        if type(raw) is not int:
            raise ValueError(
                f"Sampler cursor must be an exact int, got {type(raw).__name__}: {raw!r}"
            )
        total = len(self)
        if raw < 0 or raw > total:
            raise ValueError(
                f"Sampler cursor {raw} is out of bounds for split length {total}"
            )
        if self._EPOCH in state_dict:
            raw_epoch = state_dict[self._EPOCH]
            if type(raw_epoch) is not int or raw_epoch < 0:
                raise ValueError(
                    f"Sampler epoch must be a non-negative exact int, got {raw_epoch!r}"
                )
        if self._SEED in state_dict:
            raw_seed = state_dict[self._SEED]
            if type(raw_seed) is not int:
                raise ValueError(
                    f"Sampler seed must be an exact int, got {type(raw_seed).__name__}: {raw_seed!r}"
                )

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.validate_state_dict(state_dict)
        raw = state_dict[self._YIELDED]
        if self._EPOCH in state_dict:
            self.set_epoch(state_dict[self._EPOCH])
        if self._SEED in state_dict:
            self.seed = state_dict[self._SEED]
        else:
            # Legacy checkpoints predating seed persistence shuffled with seed=0.
            self.seed = 0
        self.yielded = raw
        self.next_yielded = raw
        self.consumed = raw
        self._epoch_advanced_on_consume = False
