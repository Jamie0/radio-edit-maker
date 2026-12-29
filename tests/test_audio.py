# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE_Meta file in the root directory of this source tree.

import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import torch
from radio_edit_maker.audio import load_audio, save_wav
from radio_edit_maker import cli


class AudioTest(unittest.TestCase):
    def test_wav_files_keep_samples_beyond_full_scale(self) -> None:
        waveform = 2 * torch.randn(2, 1000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, waveform, 48000)
            loaded, sample_rate = load_audio(path)
        self.assertEqual(sample_rate, 48000)
        torch.testing.assert_close(loaded, waveform, rtol=0, atol=0)

    def test_reads_integer_wav_files(self) -> None:
        samples = torch.tensor([[-(2**15), -1, 0, 1, 2**15 - 1], [5, 4, 3, 2, 1]])
        for width in (2, 3, 4):
            with self.subTest(bits=8 * width), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "song.wav"
                with wave.open(str(path), "wb") as file:
                    file.setparams((2, width, 44100, 0, "NONE", None))
                    for sample in samples.T.flatten().tolist():
                        file.writeframesraw(sample.to_bytes(2, "little", signed=True).rjust(width, b"\0"))
                loaded, sample_rate = load_audio(path)
                self.assertEqual(sample_rate, 44100)
                torch.testing.assert_close(loaded, samples / 2**15, rtol=0, atol=0)

    def test_leaves_unusual_wav_files_to_torchcodec(self) -> None:
        def chunk(name: bytes, content: bytes) -> bytes:
            return name + struct.pack("<I", len(content)) + content

        header = struct.pack("<HHIIHH", 1, 2, 44100, 176400, 4, 16)
        header_chunk, data_chunk = chunk(b"fmt ", header), chunk(b"data", bytes(8))
        files = {
            "not a WAV file": b"AVI " + header_chunk + data_chunk,
            "no header": b"WAVE" + data_chunk,
            "short header": b"WAVE" + chunk(b"fmt ", header[:10]) + data_chunk,
            "short extensible header": b"WAVE" + chunk(b"fmt ", b"\xfe\xff" + header[2:]) + data_chunk,
            "no channels": b"WAVE" + chunk(b"fmt ", header[:2] + b"\0\0" + header[4:]) + data_chunk,
            "no data": b"WAVE" + header_chunk,
            "no samples": b"WAVE" + header_chunk + chunk(b"data", b""),
        }
        for name, content in files.items():
            with (
                self.subTest(name),
                tempfile.TemporaryDirectory() as directory,
                patch("torchcodec.decoders.AudioDecoder") as decoder,
            ):
                path = Path(directory) / "song.wav"
                path.write_bytes(chunk(b"RIFF", content))
                load_audio(path)
                decoder.assert_called_once_with(path)

    def test_saves_an_empty_waveform(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stem.wav"
            save_wav(path, torch.zeros(2, 0), 44100)
            self.assertTrue(path.read_bytes().endswith(b"data" + bytes(4)))

    def test_instrumental_gain(self) -> None:
        mix = torch.tensor([[0.5, -0.5]])
        vocals = torch.tensor([[0.0, 0.5], [0.25, 1.5]])
        expected = mix - vocals
        torch.testing.assert_close(cli._instrumental(mix, vocals, None), expected)
        torch.testing.assert_close(cli._instrumental(mix, vocals, -4), expected * (10 ** -0.2 / 2))
