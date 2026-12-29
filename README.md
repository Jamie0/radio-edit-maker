# Radio Edit Maker

Prepare an instrumental and optional isolated vocals in a single pass. Lyrics, transcription and timed edits are future work.

## Run

From this directory with the StemTest environment active, run

```sh
python -m radio_edit_maker "../10890-Tribute-Tenacious D.wav" --save-vocals --timing
```

For a standalone installation use Python 3.11 or later and run
`python -m pip install -e .`. This also installs the `radio-edit-maker` command.
The default is MLX with FP16 and fast quality on Apple Silicon. Use
`--backend torch` for PyTorch (CUDA, MPS or CPU). Other presets are
`--quality medium`, `high` and `highest`. Common PCM and float WAVs are
read directly. Other formats require TorchCodec with compatible FFmpeg libraries.

Only the v1-Large encoder and vocals checkpoints are loaded. The loader reuses
the PyTorch hub cache or downloads missing weights from Facebook's Stem-Fission
repository on Hugging Face. Use `--weights-dir` for a different checkpoint directory.

## Output

Each song gets a folder under `edits/` or `--output-dir`. Repeated runs replace
matching outputs. Both WAVs are stereo float32 at the input rate and length.

- `instrumental.wav` is the original mix minus vocals. Keep the default gain for editing.
- `--save-vocals` also writes `vocals.wav` for transcription, with no gain adjustment.
- `--peak-db -4` sets the instrumental sample peak to −4 dBFS for standalone playback.
  This changes its gain relative to the mix and does not measure true peak or loudness.

Run tests with `python -m unittest discover -s tests`.

## Credits

Includes code adapted from [Meta Stem-Fission](https://github.com/facebookresearch/stem-fission)
at 68b464ecb92f6d6b60747e52a46279b77e401db5 with local MLX and inference optimisations.
See LICENSE, LICENSE_Meta and LICENSE_PupuM2D. Model weights are separate from this package.
