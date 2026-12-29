"""MLX neural inference for v1-Large. Keep waveform DSP in float32 PyTorch on CPU."""

import numpy as np
import torch
from torch import nn

import mlx.core as mx
import mlx.nn as mnn

from radio_edit_maker.encoder import PATCH_SIZE, PATCHES_PER_STEP, POOLED_DIM, AudioEncoder
from radio_edit_maker.separator import HEAD_DIM, Separator


def _array(tensor):
    return mx.array(tensor.detach().contiguous().numpy())


def _tensor(x):
    return torch.from_numpy(np.array(x))


class Weights:
    """Use the released state dict names, converting convolution kernels to channels-last."""

    def __init__(self, model):
        self.w = {}
        for name, tensor in model.state_dict().items():
            if name.endswith(".weight") and tensor.ndim >= 3:
                tensor = tensor.movedim(1, -1)
            self.w[name] = _array(tensor)
        mx.eval(*self.w.values())

    def linear(self, x, name):
        w = self.w[name + ".weight"]
        bias = self.w.get(name + ".bias")
        return x @ w.T if bias is None else mx.addmm(bias, x, w.T)

    def norm(self, x, name, eps=1e-24):
        w = self.w[name + ".weight"]
        if name + ".bias" in self.w:
            return mx.fast.layer_norm(x, w, self.w[name + ".bias"], 1e-5)
        return mx.fast.rms_norm(x, w, eps)

    def conv(self, x, name):
        w = self.w[name + ".weight"]
        if name == "patch_embedding":
            y = mx.conv2d(x, w, stride=PATCH_SIZE)
        elif w.ndim == 3:
            y = mx.conv1d(x, w, padding=1, groups=x.shape[-1])
        else:
            y = mx.conv2d(x, w, padding=1)
        return y + self.w[name + ".bias"]


def _rotate(x, grid):
    if grid is None:
        return mx.fast.rope(x, HEAD_DIM, traditional=True, base=10000.0, scale=1.0, offset=0)
    # The audio encoder uses a 2D step/patch grid rather than sequence positions.
    a, b = x[..., ::2].astype(mx.float32), x[..., 1::2].astype(mx.float32)
    c, s = grid
    return mx.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(x.shape).astype(x.dtype)


def _spectral64(q, k, v, mask):
    # The original 24 coordinates determine the softmax temperature. The
    # additional zeros only select a supported Metal head width.
    def pad(x):
        return mx.pad(x, [(0, 0)] * 3 + [(0, 40)])

    y = mx.fast.scaled_dot_product_attention(
        pad(q), pad(k), pad(v), scale=24**-0.5, mask=mask, force_fused=True
    )
    return y[..., :24]


def _bounded_attention(q, k, v, mask=None, *, fused=False):
    # Bound intermediate scores on shapes where Metal falls back to unfused attention.
    batch, heads, length, dim = q.shape
    step = max(1, 64_000_000 // (heads * length * k.shape[2]))
    parts = []
    for start in range(0, batch, step):
        idx = slice(start, start + step)
        if fused:
            y = _spectral64(q[idx], k[idx], v[idx], mask)
        else:
            y = mx.fast.scaled_dot_product_attention(q[idx], k[idx], v[idx], scale=dim**-0.5, mask=mask)
        parts.append(y)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def _attention(q, k, v, mask=None):
    if mask is not None and q.shape[-1] == 24 and q.dtype == mx.float16:
        try:
            return _bounded_attention(q, k, v, mask, fused=True)
        except (TypeError, ValueError, RuntimeError) as error:
            # Older MLX builds lack the keyword, and some devices lack the kernel.
            if "force_fused" not in str(error) and "no fused kernel" not in str(error):
                raise
    return _bounded_attention(q, k, v, mask)


def _self_attention(x, heads, grid=None):
    batch, length, _ = x.shape
    packed = x.reshape(batch, length, 3, heads, -1).transpose(2, 0, 3, 1, 4)
    y = _attention(_rotate(packed[0], grid), _rotate(packed[1], grid), packed[2])
    return y.swapaxes(1, 2)


class MLXEncoder(AudioEncoder):
    def __init__(self, model):
        nn.Module.__init__(self)
        self.config = model.config
        self.norm = model.norm  # inherited waveform frontend reads the parameter dtype/device
        self.net = Weights(model)

    def _encode(self, mel):
        net = self.net
        x = net.conv(_array(mel)[..., None], "patch_embedding")
        batch, steps, _, dim = x.shape
        rotation = self._rotary(steps, mel.device)
        grid = (_array(rotation.real), _array(rotation.imag))
        x = net.norm(x.reshape(batch, -1, dim), "patch_norm")

        def pool(tokens):
            pooled = tokens.reshape(batch, steps, PATCHES_PER_STEP, POOLED_DIM, -1).mean(axis=-1)
            return pooled.reshape(batch, steps, -1)

        layers = [pool(x)]
        for i in range(self.config.depth):
            p = f"blocks.{i}."
            qkv = net.linear(net.norm(x, p + "attention_norm"), p + "qkv")
            y = _self_attention(qkv, self.config.heads, grid)
            x = x + net.linear(y.reshape(x.shape), p + "attention_out")
            ff = net.linear(net.norm(x, p + "feed_forward_norm"), p + "feed_forward_in")
            gate, value = mx.split(ff, 2, axis=-1)
            x = x + net.linear(mnn.silu(gate) * value, p + "feed_forward_out")
            layers.append(pool(net.norm(x, "norm") if i == self.config.depth - 1 else x))
        return _tensor(mx.stack(layers, axis=2))


class MLXSeparator(Separator):
    def __init__(self, model):
        nn.Module.__init__(self)
        self.config = model.config
        self.outputs = model.outputs
        self.net = Weights(model)

    def forward(self, mixture, features, passes=1):
        net = self.net
        features = _array(features)
        residuals = []
        for i in range(len(self.config.strides) + 1):
            p = f"adapters.{i}."
            y = (features * net.w[p + "layer_weight"]).sum(axis=2) + net.w[p + "layer_bias"]
            y = net.linear(mnn.gelu(net.linear(y, p + "proj_in")), p + "proj_out")
            residuals.append(net.conv(y, p + "conv")[:, :, None, :])
        mx.eval(*residuals)
        mixture = mixture.unsqueeze(1)
        estimates = (mixture / self.outputs).expand(-1, self.outputs, -1, -1)
        for step in range(passes):
            embedding = net.w["pass_embedding"][min(step, self.config.refinement_passes - 1)]
            estimates = self._estimate(estimates, residuals, embedding)
            estimates = estimates + (mixture - estimates.sum(1, keepdim=True)) / self.outputs
        return estimates[:, : self.config.stems]

    def _spectral(self, x, p):
        net = self.net
        batch, frames, keys, dim = x.shape
        heads = self.config.spectral_heads
        kv = net.linear(net.norm(x, p + "norm", 1e-6), p + "key_value")
        kv = kv.reshape(batch * frames, keys, heads, 2, -1).transpose(3, 0, 2, 1, 4)
        queries = net.w[p + "queries"]
        q = mx.broadcast_to(queries, (batch * frames, *queries.shape))
        y = _attention(q, kv[0], kv[1], net.w[p + "bias"])
        x = net.linear(y.swapaxes(1, 2).reshape(batch, frames, -1, dim), p + "out")
        ff = net.linear(net.norm(x, p + "feed_forward_norm", 1e-6), p + "feed_forward_in")
        value, gate = mx.split(ff, 2, axis=-1)
        return x + net.linear(value * mnn.silu(gate), p + "feed_forward_out")

    def _block(self, x, p):
        net = self.net
        a = p + "attention."
        y = net.norm(x, a + "norm")
        heads = _self_attention(net.linear(y, a + "qkv"), self.config.heads)
        gated = heads * mx.sigmoid(net.linear(y, a + "gate"))[..., None]
        x = x + net.linear(gated.reshape(*x.shape[:2], -1), a + "out")
        f = p + "feed_forward."
        y = mnn.gelu(net.linear(net.norm(x, f + "0"), f + "1"))
        return net.norm(x + net.linear(y, f + "3"), p + "norm")

    def _transform(self, spectrum, residuals, embedding):
        net = self.net
        x = _array(spectrum.permute(0, 2, 3, 1)).astype(embedding.dtype)
        x = net.norm(net.conv(x, "encoder.conv_in"), "encoder.norm_in", 1e-6)
        x = self._spectral(x, "encoder.attention.")
        x = net.norm(net.conv(x, "encoder.conv_out"), "encoder.norm_out", 1e-6) + embedding
        batch, frames, bands, dim = x.shape

        def add(tokens, residual):
            return tokens + mx.pad(residual, [(0, 0), (0, frames - residual.shape[1]), (0, 0), (0, 0)])

        x = add(x, residuals[0])
        for i, residual in enumerate(residuals[1:]):
            x = self._block(x.swapaxes(1, 2).reshape(-1, frames, dim), f"layers.{i}.time.")
            x = x.reshape(batch, bands, frames, dim).swapaxes(1, 2)
            x = self._block(x.reshape(-1, bands, dim), f"layers.{i}.band.")
            x = add(x.reshape(batch, frames, bands, dim), residual)
        x = self._spectral(net.conv(x, "decoder.conv_in"), "decoder.attention.")
        return _tensor(net.conv(x, "decoder.conv_out")).permute(0, 3, 1, 2)
