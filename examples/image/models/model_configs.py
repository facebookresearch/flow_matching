# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
from typing import Optional, Tuple, Union

from models.discrete_unet import DiscreteUNetModel
from models.ema import EMA
from models.unet import UNetModel

SUPPORTED_DATASETS: Tuple[str, ...] = ("imagenet", "cifar10")

MODEL_CONFIGS = {
    "imagenet": {
        "in_channels": 3,
        "model_channels": 192,
        "out_channels": 3,
        "num_res_blocks": 3,
        "attention_resolutions": [2, 4, 8],
        "dropout": 0.1,
        "channel_mult": [1, 2, 3, 4],
        "num_classes": 1000,
        "use_checkpoint": False,
        "num_heads": 4,
        "num_head_channels": 64,
        "use_scale_shift_norm": True,
        "resblock_updown": True,
        "use_new_attention_order": True,
        "with_fourier_features": False,
    },
    "imagenet_discrete": {
        "in_channels": 3,
        "model_channels": 192,
        "out_channels": 3,
        "num_res_blocks": 4,
        "attention_resolutions": [2, 4, 8],
        "dropout": 0.2,
        "channel_mult": [2, 3, 4, 4],
        "num_classes": 1000,
        "use_checkpoint": False,
        "num_heads": -1,
        "num_head_channels": 64,
        "use_scale_shift_norm": True,
        "resblock_updown": True,
        "use_new_attention_order": True,
        "with_fourier_features": False,
    },
    "cifar10": {
        "in_channels": 3,
        "model_channels": 128,
        "out_channels": 3,
        "num_res_blocks": 4,
        "attention_resolutions": [2],
        "dropout": 0.3,
        "channel_mult": [2, 2, 2],
        "conv_resample": False,
        "dims": 2,
        "num_classes": None,
        "use_checkpoint": False,
        "num_heads": 1,
        "num_head_channels": -1,
        "num_heads_upsample": -1,
        "use_scale_shift_norm": True,
        "resblock_updown": False,
        "use_new_attention_order": True,
        "with_fourier_features": False,
    },
    "cifar10_discrete": {
        "in_channels": 3,
        "model_channels": 96,
        "out_channels": 3,
        "num_res_blocks": 5,
        "attention_resolutions": [2],
        "dropout": 0.4,
        "channel_mult": [3, 4, 4],
        "conv_resample": False,
        "dims": 2,
        "num_classes": None,
        "use_checkpoint": False,
        "num_heads": -1,
        "num_head_channels": 64,
        "num_heads_upsample": -1,
        "use_scale_shift_norm": True,
        "resblock_updown": False,
        "use_new_attention_order": True,
        "with_fourier_features": False,
    },
}


def instantiate_model(
    architecture: Optional[str] = None,
    is_discrete: bool = False,
    use_ema: bool = False,
    *,
    architechture: Optional[str] = None,
    time_factor: float = 1.0,
) -> Union[UNetModel, DiscreteUNetModel, EMA]:
    if architecture is not None and architechture is not None:
        raise ValueError(
            "Pass only `architecture`, not both `architecture` and `architechture`."
        )
    name = architecture if architecture is not None else architechture
    if name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model architecture {name!r}. Supported: {sorted(MODEL_CONFIGS)}."
        )

    if is_discrete:
        if isinstance(time_factor, bool) or not isinstance(time_factor, (int, float)):
            raise TypeError(
                f"time_factor must be a positive number, got {type(time_factor).__name__}."
            )
        if float(time_factor) != 1.0:
            raise ValueError(
                "DiscreteUNetModel sets ignore_time=True and does not support custom time_factor."
            )
        config_key = f"{name}_discrete" if f"{name}_discrete" in MODEL_CONFIGS else name
        model: Union[UNetModel, DiscreteUNetModel] = DiscreteUNetModel(
            vocab_size=257,
            **MODEL_CONFIGS[config_key],
        )
    else:
        model = UNetModel(**MODEL_CONFIGS[name], time_factor=time_factor)

    return EMA(model=model) if use_ema else model
