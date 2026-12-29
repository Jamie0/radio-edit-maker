"""Small, deterministic CPU/MLX comparisons without downloading checkpoints."""

import importlib.util
import unittest

import torch

from radio_edit_maker.encoder import AudioEncoder, EncoderConfig
from radio_edit_maker.separator import Separator, SeparatorConfig


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires optional MLX backend")
class MLXTest(unittest.TestCase):
    def test_spectral_attention(self):
        import mlx.core as mx
        from radio_edit_maker.mlx_backend import _attention, _bounded_attention

        mx.random.seed(17)
        for queries, keys in ((256, 1025), (1025, 256)):
            q = mx.random.normal((1, 8, queries, 24)).astype(mx.float16)
            k = mx.random.normal((1, 8, keys, 24)).astype(mx.float16)
            v = mx.random.normal(k.shape).astype(mx.float16)
            mask = mx.random.normal((8, queries, keys)).astype(mx.float16)
            expected = _bounded_attention(q, k, v, mask).astype(mx.float32)
            actual = _attention(q, k, v, mask).astype(mx.float32)
            self.assertEqual(actual.shape, expected.shape)
            self.assertLess(mx.sqrt(mx.mean((actual - expected) ** 2)).item(), 0.001)

    @torch.inference_mode()
    def test_encoder(self):
        from radio_edit_maker.mlx_backend import MLXEncoder

        torch.manual_seed(123)
        source = AudioEncoder(EncoderConfig(dim=128, depth=2, heads=2)).eval()
        audio = torch.randn(1, 2, 12000) * 0.1
        torch.testing.assert_close(MLXEncoder(source)(audio), source(audio), atol=3e-4, rtol=3e-4)

    @torch.inference_mode()
    def test_separator(self):
        from radio_edit_maker.mlx_backend import MLXSeparator

        torch.manual_seed(456)
        config = SeparatorConfig(
            stems=1, dim=64, heads=1, bands=8, spectral_dim=32, spectral_heads=1,
            feature_layers=3, refinement_passes=2, strides=(1, 1),
        )
        source = Separator(config).eval()
        # Exercise nonuniform queries, attention biases and feature weighting.
        for name, param in source.named_parameters():
            if name.endswith(("queries", "attention.bias", "layer_weight", "pass_embedding")):
                param.normal_(std=0.1)
        mixture = torch.randn(1, 2, 8820) * 0.1
        features = torch.randn(1, 17, 3, 1024)
        expected = source(mixture, features, 2)
        actual = MLXSeparator(source)(mixture, features, 2)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-4)
