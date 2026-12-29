# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE_Meta file in the root directory of this source tree.

"""Command line interface."""

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from radio_edit_maker.audio import load_audio, save_wav
from radio_edit_maker.pipeline import QUALITY, VocalSeparator


def _file_id(path: Path) -> tuple[int, int]:
    """Identifies a file across hard links and symbolic links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _instrumental(mix: torch.Tensor, vocals: torch.Tensor, peak_db: float | None) -> torch.Tensor:
    """Subtract at source gain, then optionally apply one gain to both channels."""
    result = mix - vocals
    peak = result.abs().amax().item()
    if not math.isfinite(peak):
        raise ValueError("Instrumental contains non-finite samples")
    if peak_db is not None and peak:
        result.div_(peak).mul_(10 ** (peak_db / 20))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="radio-edit-maker", description="Extract an instrumental and optional vocals.")
    parser.add_argument("songs", nargs="+", type=Path)
    parser.add_argument("--backend", choices=["mlx", "torch"], default="mlx")
    parser.add_argument("--quality", choices=QUALITY, default="fast")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("edits"))
    parser.add_argument("--save-vocals", action="store_true", help="also save unnormalised vocals.wav")
    parser.add_argument("--peak-db", type=float, help="instrumental sample peak in dBFS, e.g. -4")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.peak_db is not None and (not math.isfinite(args.peak_db) or args.peak_db > 0):
        parser.error("--peak-db must be finite and at or below 0 dBFS")
    if len({song.stem for song in args.songs}) < len(args.songs):
        parser.error("songs must have distinct file names, ignoring extensions")
    for song in args.songs:
        if not song.is_file():
            parser.error(f"{song} is not a file")
        if song.stem in (".", ".."):
            parser.error(f"{song} needs a file name before the extension")

    inputs = {_file_id(song): song for song in args.songs}
    stems = ["instrumental", "vocals"] if args.save_vocals else ["instrumental"]
    for song in args.songs:
        for stem in stems:
            output = (args.output_dir / song.stem / f"{stem}.wav").resolve()
            if output.exists() and (source := inputs.get(_file_id(output))) is not None:
                parser.error(f"{source} would be overwritten by {output}")

    try:
        separator = VocalSeparator(args.backend, args.quality, args.weights_dir)
    except ImportError as error:
        parser.error(f"{error}. Install the selected backend or use --backend torch.")
    for song in args.songs:
        waveform, sample_rate = load_audio(song)
        directory = args.output_dir / song.stem
        directory.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        vocals = separator.separate(waveform, sample_rate)
        outputs = {"instrumental": _instrumental(waveform, vocals, args.peak_db)}
        if args.save_vocals:
            outputs["vocals"] = vocals
        if args.timing:
            elapsed = time.perf_counter() - start
            duration = waveform.shape[-1] / sample_rate
            print(
                f"{song.name} ({', '.join(outputs)}): {elapsed:.2f}s for {duration:.2f}s "
                f"of audio ({duration / elapsed:.2f}x real time)",
                file=sys.stderr,
            )
        for stem, separated in outputs.items():
            path = directory / f"{stem}.wav"
            save_wav(path, separated, sample_rate)
            print(path)


if __name__ == "__main__":
    main()
