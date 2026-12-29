import unittest
from unittest.mock import patch

import torch

from radio_edit_maker.pipeline import VocalSeparator, SAMPLE_RATE


class PipelineTest(unittest.TestCase):
    @patch("radio_edit_maker.pipeline.load_pretrained")
    def test_aligned_vocals(self, load):
        load.side_effect = [lambda audio: None, lambda audio, features, passes: audio.unsqueeze(1)]
        model = VocalSeparator(backend="torch")
        model.device = torch.device("cpu")
        self.assertEqual(len(load.call_args_list), 2)
        self.assertIn("vocals", load.call_args_list[1].args[2])
        for frames in (1, 8 * SAMPLE_RATE, 17 * SAMPLE_RATE + 1):
            mix = torch.randn(1, frames)
            torch.testing.assert_close(model.separate(mix, SAMPLE_RATE), mix.expand(2, -1))
