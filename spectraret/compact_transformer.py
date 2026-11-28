"""Sec. 5.6 (iv) - compact transformer stream of the earlier model (preceded SwinECAT).

Trained from scratch on the coarse bands resized to 96 x 96: 8 x 8 patches (144 tokens),
width 128, two pre-norm transformer blocks (Vaswani et al., 2017; four heads, MLP ratio
four), learned position embedding, mean pooling and a projection to the 256-d band token
(about 0.47 M parameters, the difference between the "+ fixed LSD" and "+ DSP" rows of
Table 19).
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers

from .layers import PreNormBlock, resize


class CompactTransformerStream(layers.Layer):
    """(n, H, W, 3) band images -> (n, dim) tokens v_b(f_b)."""

    def __init__(self, dim: int = 256, size: int = 96, patch: int = 8, width: int = 128,
                 depth: int = 2, heads: int = 4, mlp_ratio: float = 4.0, **kw):
        super().__init__(**kw)
        if size % patch:
            raise ValueError("size must be a multiple of patch")
        self.size, self.width, self.n = size, width, (size // patch) ** 2
        self.patch_embed = layers.Conv2D(width, patch, strides=patch)
        self.blocks = [PreNormBlock(width, heads, mlp_ratio) for _ in range(depth)]
        self.norm = layers.LayerNormalization(epsilon=1e-6)
        self.proj = layers.Dense(dim)

    def build(self, input_shape):
        self.pos = self.add_weight(shape=(1, self.n, self.width),
                                   initializer=keras.initializers.TruncatedNormal(stddev=0.02), name="pos")

    def call(self, x, training=False):
        t = self.patch_embed(resize(x, self.size))
        t = tf.reshape(t, [tf.shape(t)[0], self.n, self.width]) + self.pos
        for blk in self.blocks:
            t = blk(t, training=training)
        return self.proj(tf.reduce_mean(self.norm(t), axis=1))
