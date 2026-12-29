# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE_Meta file in the root directory of this source tree.

"""Separation of whole songs."""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor

from radio_edit_maker.encoder import AudioEncoder
from radio_edit_maker.models import ENCODER, ENCODER_WEIGHTS, VOCALS, VOCAL_WEIGHTS, load_pretrained
from radio_edit_maker.separator import CHANNELS, SAMPLE_RATE, Separator

CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks that cover each sample.
QUALITY = {"fast": (1, 10 / 9), "medium": (1, 2), "high": (3, 2), "highest": (3, 4)}


class VocalSeparator:
    """Load the two v1-Large networks once and reuse them across songs."""

    def __init__(self, backend="mlx", quality="fast", weights_dir: str | Path | None = None):
        self.passes, self.overlap = QUALITY[quality]
        if backend == "mlx":
            from radio_edit_maker.mlx_backend import MLXEncoder, MLXSeparator

            self.device = torch.device("cpu")  # waveform processing only
            dtype = torch.float16
        elif backend == "torch":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
            dtype = {"cpu": torch.float32, "mps": torch.float16, "cuda": torch.bfloat16}[self.device.type]
        else:
            raise ValueError(f"Unknown backend {backend}")

        load = partial(load_pretrained, device=self.device, dtype=dtype, weights_dir=weights_dir)
        self.encoder = load(AudioEncoder, ENCODER, ENCODER_WEIGHTS)
        if backend == "mlx":
            self.encoder = MLXEncoder(self.encoder)
        self.separator = load(Separator, VOCALS, VOCAL_WEIGHTS)
        if backend == "mlx":
            self.separator = MLXSeparator(self.separator)

    @torch.inference_mode()
    def separate(self, waveform: Tensor, sample_rate: int) -> Tensor:
        """Return stereo vocals aligned to the input sample rate and frame count."""
        if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or not waveform.shape[1]:
            raise ValueError("Expected non-empty mono or stereo audio")
        mixture = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
        vocals = self._separate_song(self._resample(mixture, sample_rate, SAMPLE_RATE))
        vocals = self._resample(vocals, SAMPLE_RATE, sample_rate)
        delta = mixture.shape[1] - vocals.shape[1]
        return F.pad(vocals, (0, delta)) if delta else vocals

    def _resample(self, waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
        if source_rate == target_rate:
            return waveform
        return torchaudio.functional.resample(
            waveform.to(self.device),
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        ).cpu()

    def _separate_song(self, mixture: Tensor) -> Tensor:
        """Separates ``mixture`` [channels, samples] at ``SAMPLE_RATE`` into vocals of the same shape."""
        samples = mixture.shape[-1]
        hop = round(CHUNK_LENGTH / self.overlap)
        margin = CHUNK_LENGTH - hop
        padding = margin if self.overlap >= 2 and samples > 2 * margin else 0
        if 1 < self.overlap < 2:
            # Spread any extra overlap evenly so the last two chunks aren't near duplicates.
            last = max(0, samples - CHUNK_LENGTH)
            intervals = (last + hop - 1) // hop
            starts = [i * last // intervals for i in range(intervals)] + [last]
        else:
            starts = [*range(0, padding + samples, hop)]  # chunks that start after the song hold only padding
        if padding:
            mixture = F.pad(mixture, (padding, padding), mode="reflect")

        total = torch.zeros_like(mixture)
        weight = torch.zeros(mixture.shape[-1])
        windows = {}
        for start in starts:
            end = min(start + CHUNK_LENGTH, mixture.shape[-1])
            key = (end - start, start == 0, end == mixture.shape[-1])
            if key not in windows:
                windows[key] = self._window(*key)
            window = windows[key]
            estimates = self._separate_chunk(mixture[:, start:end].to(self.device))
            total[..., start:end].addcmul_(estimates.cpu(), window)
            weight[start:end] += window
        return total.div_(weight)[..., padding : padding + samples]

    def _window(self, length: int, first: bool, last: bool) -> Tensor:
        """Weights of a chunk, which fades in and out except at the ends of the song."""
        fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
        window = torch.ones(length)
        if not first:
            window[:fade] = torch.linspace(0, 1, fade)[:length]
        if not last:
            window[length - fade :] = torch.linspace(1, 0, fade)
        return window

    def _separate_chunk(self, chunk: Tensor) -> Tensor:
        """Separates ``chunk`` [channels, samples] into [channels, samples]."""
        samples = chunk.shape[-1]
        chunk = chunk.unsqueeze(0)
        features = self.encoder(chunk)
        mode = "reflect" if samples > CHUNK_LENGTH // 2 else "constant"
        if samples < CHUNK_LENGTH:
            chunk = F.pad(chunk, (0, CHUNK_LENGTH - samples), mode=mode)
        return self.separator(chunk, features, self.passes)[0, 0, :, :samples]
