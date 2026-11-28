"""Fig. 3, DSP box + band tokens - dual-stream tokenizer (Eq. 3).

    t_1 = c(f_1),  t_2 = c(f_2),  t_3 = (c(f_3) + v(f_3)) / 2,  t_4 = v(f_4)
    z_b = t_b + a_b          (a_b = learned band embedding)

c = CNN stream (cnn_stream.py), v = SwinECAT stream (swinecat_stream.py) or the compact
transformer of the earlier model. Each stream shares its weights across the bands it reads;
the bands are folded into the batch so each stream runs once per forward pass.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers

from .cnn_stream import CNNStream
from .compact_transformer import CompactTransformerStream
from .config import ASSIGNMENTS, Config
from .swinecat_stream import SwinECATStream


class DualStreamTokenizer(layers.Layer):
    """(b, B, H, W, C) band images -> (b, B, dim) band tokens z_1..z_B."""

    def __init__(self, cfg: Config, **kw):
        super().__init__(**kw)
        a = ASSIGNMENTS[cfg.assignment]
        self.cnn_idx, self.swin_idx = tuple(a["cnn"]), tuple(a["swin"])
        missing = set(range(cfg.n_bands)) - set(self.cnn_idx) - set(self.swin_idx)
        if missing:
            raise ValueError(f"bands {sorted(missing)} are read by neither stream")
        self.n_bands, self.dim = cfg.n_bands, cfg.dim
        self.cnn = CNNStream(cfg.dim, cfg.image_size, cfg.pretrained) if self.cnn_idx else None
        self.swin = None
        if self.swin_idx:
            if cfg.transformer == "swinecat":
                self.swin = SwinECATStream(cfg.dim, cfg.swin_size, cfg.pretrained)
            elif cfg.transformer == "compact":           # earlier model, trained from scratch
                self.swin = CompactTransformerStream(cfg.dim, cfg.compact_size)
            else:
                raise ValueError(f"transformer must be swinecat or compact, got {cfg.transformer}")

    def build(self, input_shape):
        self.band_embed = self.add_weight(shape=(1, self.n_bands, self.dim),
                                          initializer=keras.initializers.TruncatedNormal(stddev=0.02),
                                          name="band_embed")

    @staticmethod
    def _run(stream, bands, idx, training):
        b = tf.shape(bands)[0]
        x = tf.gather(bands, list(idx), axis=1)
        x = tf.reshape(x, tf.concat([[-1], tf.shape(x)[2:]], 0))   # (b * len(idx), H, W, C)
        out = tf.reshape(stream(x, training=training), [b, len(idx), -1])
        return {i: out[:, j] for j, i in enumerate(idx)}

    def call(self, bands, training=False):
        c = self._run(self.cnn, bands, self.cnn_idx, training) if self.cnn is not None else {}
        v = self._run(self.swin, bands, self.swin_idx, training) if self.swin is not None else {}
        tokens = []
        for b in range(self.n_bands):
            parts = [t[b] for t in (c, v) if b in t]
            tokens.append(parts[0] if len(parts) == 1 else tf.add_n(parts) / len(parts))
        return tf.stack(tokens, axis=1) + self.band_embed
