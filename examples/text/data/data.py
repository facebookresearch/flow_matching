# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
# Part of this implementation is adapted from https://github.com/louaaron/Score-Entropy-Discrete-Diffusion
# which is released under MIT license

from dataclasses import dataclass, field
from datetime import timedelta
from itertools import chain
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.distributed as dist
from datasets import load_dataset
from omegaconf import OmegaConf

from torch.utils.data import DataLoader
from transformers import GPT2TokenizerFast

from data.tokenizer import wt_detokenizer
from data.utils import cycle_loader, StatefulDistributedSampler


def _validate_hf_dataset_args(block_size: int, num_proc: int) -> None:
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}.")
    if type(num_proc) is not int or num_proc < 0:
        raise ValueError(
            f"num_proc (data.num_workers) must be a non-negative integer, got {num_proc!r}."
        )


def _get_hf_dataset(
    name: str,
    mode: str,
    cache_dir: Optional[str] = None,
    block_size: int = 1024,
    num_proc: int = 8,
) -> Any:
    _validate_hf_dataset_args(block_size=block_size, num_proc=num_proc)
    detokenizer = None

    if name == "wikitext103":
        loaded = load_dataset(
            "Salesforce/wikitext", name="wikitext-103-raw-v1", cache_dir=cache_dir
        )
        detokenizer = wt_detokenizer
    elif name == "fineweb-edu":
        loaded = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="CC-MAIN-2024-10", cache_dir=cache_dir
        )
    else:
        loaded = load_dataset(name, cache_dir=cache_dir)

    if mode not in loaded:
        available = list(loaded.keys()) if hasattr(loaded, "keys") else []
        raise ValueError(
            f"Dataset {name!r} has no split {mode!r} (available splits: {available})."
        )
    data = loaded[mode]
    col_names = getattr(data, "column_names", None)
    if col_names is not None and "text" not in col_names:
        raise ValueError(
            f"Dataset {name!r} split {mode!r} must contain a 'text' column "
            f"(found columns: {list(col_names)})."
        )

    def _apply_detokenizer(detokenizer):
        def detok(text):
            for i, t in enumerate(text, 0):
                text[i] = detokenizer(t)
            return text

        return detok

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    EOS = tokenizer.encode(tokenizer.eos_token)[0]

    def preprocess_and_tokenize(example: Dict):
        text = example["text"]

        if detokenizer is not None:
            text = _apply_detokenizer(detokenizer)(text)

        tokens = tokenizer(text, return_attention_mask=False)
        # add in EOS token following
        # https://github.com/jcpeterson/openwebtext/blob/master/tokenize_text.py#L67
        for token in tokens["input_ids"]:
            token.append(EOS)

        return tokens

    hf_num_proc = num_proc if num_proc and num_proc > 0 else None
    tokenized_dataset = data.map(
        preprocess_and_tokenize,
        batched=True,
        num_proc=hf_num_proc,
        load_from_cache_file=True,
    )

    if name == "fineweb-edu":
        features = tokenized_dataset.features.keys()
        for k in features:
            if k != "input_ids":
                tokenized_dataset = tokenized_dataset.remove_columns(k)
    else:
        tokenized_dataset = tokenized_dataset.remove_columns("text")
        extra_cols = [
            k for k in list(tokenized_dataset.features.keys()) if k != "input_ids"
        ]
        if extra_cols:
            tokenized_dataset = tokenized_dataset.remove_columns(extra_cols)

    def group_texts(examples: Dict):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, and if the total_length < block_size  we exclude this batch and return an empty dict.
        # We could add padding if the model supported it instead of this drop, you can customize this part to your needs.
        total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }

        return result

    chunked_dataset = tokenized_dataset.map(
        group_texts, batched=True, num_proc=hf_num_proc, load_from_cache_file=True
    )
    chunked_dataset = chunked_dataset.with_format("torch")

    return chunked_dataset


def _get_hf_dataset_rank0_first(
    name: str,
    mode: str,
    cache_dir: Optional[str] = None,
    block_size: int = 1024,
    num_proc: int = 8,
) -> Any:
    _validate_hf_dataset_args(block_size=block_size, num_proc=num_proc)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        # Prepare/cache on rank 0 first inside a dedicated long-timeout Gloo
        # group kept open until every rank has finished, then all-gather each
        # rank's (error, length) so slow cold downloads/tokenization on any rank
        # never hit the 30-minute training process-group timeout and failures or
        # mismatched split lengths propagate collectively to all ranks.
        rank = dist.get_rank()
        ds: Any = None
        local_exc: Optional[BaseException] = None
        rank0_err: list = [None]
        statuses: list = [None] * dist.get_world_size()
        prep_group = dist.new_group(backend="gloo", timeout=timedelta(days=2))
        try:
            if rank == 0:
                try:
                    ds = _get_hf_dataset(
                        name=name,
                        mode=mode,
                        cache_dir=cache_dir,
                        block_size=block_size,
                        num_proc=num_proc,
                    )
                except Exception as exc:
                    local_exc = exc
                    rank0_err[0] = f"{type(exc).__name__}: {exc}"
            if prep_group == dist.GroupMember.NON_GROUP_MEMBER:
                raise RuntimeError(
                    "Current rank is not a member of dataset prep group."
                )
            pg = prep_group
            dist.broadcast_object_list(rank0_err, src=0, group=pg)
            if rank0_err[0] is None:
                if rank != 0:
                    try:
                        ds = _get_hf_dataset(
                            name=name,
                            mode=mode,
                            cache_dir=cache_dir,
                            block_size=block_size,
                            num_proc=num_proc,
                        )
                    except Exception as exc:
                        local_exc = exc
                status = (
                    (f"{type(local_exc).__name__}: {local_exc}", None)
                    if local_exc is not None
                    else (None, len(ds))
                )
                dist.all_gather_object(statuses, status, group=pg)
        finally:
            dist.destroy_process_group(prep_group)
        if rank0_err[0] is not None:
            if local_exc is not None:
                raise local_exc
            raise RuntimeError(
                f"Rank 0 failed to prepare dataset {name!r} ({mode!r}): {rank0_err[0]}"
            )
        if local_exc is not None:
            raise local_exc
        for peer, (peer_err, _) in enumerate(statuses):
            if peer_err is not None:
                raise RuntimeError(
                    f"Rank {peer} failed to prepare dataset {name!r} ({mode!r}): {peer_err}"
                )
        lengths = [n for _, n in statuses]
        if len(set(lengths)) != 1:
            raise RuntimeError(
                f"Ranks prepared different {mode!r} split lengths for dataset "
                f"{name!r}: {lengths}."
            )
        return ds
    return _get_hf_dataset(
        name=name,
        mode=mode,
        cache_dir=cache_dir,
        block_size=block_size,
        num_proc=num_proc,
    )


@dataclass
class Dataset:
    dataset: Any = field(metadata={"help": "Huggingface dataset"})
    sampler: StatefulDistributedSampler = field(
        metadata={"help": "Stateful sampler for `dataset`"}
    )


@dataclass
class DataState:
    train: Dataset = field(metadata={"help": "Train dataset"})
    test: Dataset = field(metadata={"help": "Test dataset"})


def _get_dataset(
    name: str,
    mode: str,
    cache_dir: str,
    block_size: int,
    num_proc: int,
    batch_size: int,
    ngpus: int,
    seed: int = 0,
) -> Dataset:
    if (
        type(ngpus) is not int
        or type(batch_size) is not int
        or ngpus <= 0
        or batch_size <= 0
        or batch_size % ngpus != 0
    ):
        raise ValueError(
            f"{mode} batch size ({batch_size!r}) must be a positive integer divisible "
            f"by number of gpus ({ngpus!r})."
        )

    dataset = _get_hf_dataset_rank0_first(
        name=name,
        mode=mode,
        cache_dir=cache_dir,
        block_size=block_size,
        num_proc=num_proc,
    )
    if len(dataset) == 0:
        raise ValueError(
            f"Preprocessed {mode} split for dataset {name!r} is empty "
            f"(block_size={block_size})."
        )

    sampler = StatefulDistributedSampler(dataset=dataset, seed=seed)

    return Dataset(dataset=dataset, sampler=sampler)


def get_data_state(config: OmegaConf) -> DataState:
    seed = int(config.training.seed)
    train = _get_dataset(
        name=config.data.train,
        mode="train",
        cache_dir=config.data.cache_dir,
        block_size=config.model.length,
        num_proc=config.data.num_workers,
        batch_size=config.training.batch_size,
        ngpus=config.compute.ngpus,
        seed=seed,
    )
    test = _get_dataset(
        name=config.data.valid,
        mode="validation",
        cache_dir=config.data.cache_dir,
        block_size=config.model.length,
        num_proc=config.data.num_workers,
        batch_size=config.eval.batch_size,
        ngpus=config.compute.ngpus,
        seed=seed,
    )

    return DataState(train=train, test=test)


def get_data_loaders(
    config: OmegaConf,
    data_state: DataState,
) -> Tuple[Iterable, Iterable]:
    # Use dedicated local generators so creating DataLoader iterators after
    # restore_checkpoint does not consume the global CPU RNG stream. Keep the
    # platform default worker start method so killed runs never leak forkserver workers.
    seed = int(config.training.seed)
    train_gen = torch.Generator().manual_seed(seed)
    valid_gen = torch.Generator().manual_seed(seed + 1)

    pin_memory = torch.cuda.is_available()
    num_workers = config.data.num_workers
    train_loader = cycle_loader(
        DataLoader(
            data_state.train.dataset,
            batch_size=config.training.batch_size // config.compute.ngpus,
            sampler=data_state.train.sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=(data_state.train.sampler is None),
            persistent_workers=num_workers > 0,
            generator=train_gen,
        )
    )

    valid_loader = cycle_loader(
        DataLoader(
            data_state.test.dataset,
            batch_size=config.eval.batch_size // config.compute.ngpus,
            sampler=data_state.test.sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            shuffle=(data_state.test.sampler is None),
            generator=valid_gen,
        )
    )

    return iter(train_loader), iter(valid_loader)
