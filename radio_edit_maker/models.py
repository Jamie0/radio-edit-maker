# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE_Meta file in the root directory of this source tree.

"""The released models and their weights."""

from pathlib import Path
from typing import TypeVar
from urllib.error import HTTPError

import torch
from torch import nn

from radio_edit_maker.encoder import EncoderConfig
from radio_edit_maker.separator import SeparatorConfig

WEIGHTS_URL = "https://huggingface.co/facebook/stem-fission/resolve/main"

Module = TypeVar("Module", bound=nn.Module)


ENCODER = EncoderConfig(dim=1280, depth=32)
ENCODER_WEIGHTS = "stem-fission-v1-Large-encoder-8045edcd.pt"
VOCALS = SeparatorConfig(
    stems=1, dim=512, heads=8, bands=256, spectral_dim=192,
    spectral_heads=8, feature_layers=33, refinement_passes=3,
)
VOCAL_WEIGHTS = "stem-fission-v1-Large-vocals-9b7b98a7.pt"


def load_pretrained(
    module: type[Module],
    config: EncoderConfig | SeparatorConfig,
    weights: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    weights_dir: str | Path | None = None,
) -> Module:
    """Builds ``module(config)`` with released weights, downloading them if they are not in ``weights_dir``."""
    try:
        state = torch.hub.load_state_dict_from_url(
            f"{WEIGHTS_URL}/{weights}",
            model_dir=None if weights_dir is None else str(weights_dir),
            map_location="cpu",
            check_hash=True,
            weights_only=True,
        )
    except HTTPError as error:
        if error.code in (401, 403):
            error.add_note(
                f"Access denied for {weights}. Automatic downloads are anonymous. "
                "If you have access, download the weights with the hf CLI and point "
                "--weights-dir (weights_dir in Python) to the directory containing them."
            )
        raise
    with torch.device("meta"):
        model = module(config)
    model.load_state_dict({name: tensor.to(device, dtype) for name, tensor in state.items()}, assign=True)
    return model.eval().requires_grad_(False)
