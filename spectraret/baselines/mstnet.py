"""MSTNet (Wei et al., 2025) for DR - multi-scale spatial-aware transformer with
multiple-instance learning, re-implemented in Keras from the paper's description.

    dual pathway   two transformer encoders on patches of two sizes (fine: 8 px, coarse: 16 px)
    SAM            spatial-aware module: depthwise 3 x 3 convolution on the token grid in every
                   block, to keep the local spatial structure of the patches
    MIL            gated-attention multiple-instance pooling (Ilse et al., 2018) of each
                   pathway's patch tokens, so that small lesion regions can dominate the bag
    cross fusion   each pathway's bag embedding attends to the other pathway's tokens; the two
                   fused vectors are concatenated and classified

Trained from scratch end to end at 96 x 96 for DR (Table 7). With the default widths the
model has about 17.9 M parameters (Table 19: 17.88 M). Widths and depths are our choice;
the published architecture details beyond the description above were not available.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers

from ..layers import MLP, Attention, resize


class SpatialAware(layers.Layer):
    """Depthwise 3 x 3 conv over the token grid, added residually."""

    def __init__(self, hw, **kw):
        super().__init__(**kw)
        self.hw = hw
        self.dw = layers.DepthwiseConv2D(3, padding="same")

    def call(self, t):
        b, c = tf.shape(t)[0], t.shape[-1]
        g = tf.reshape(t, [b, self.hw[0], self.hw[1], c])
        return t + tf.reshape(self.dw(g), [b, -1, c])


class MSTBlock(layers.Layer):
    def __init__(self, dim, heads, hw, mlp_ratio=4.0, **kw):
        super().__init__(**kw)
        self.sam = SpatialAware(hw)
        self.n1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = Attention(dim, heads)
        self.n2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def call(self, t, training=False):
        t = self.sam(t)
        t = t + self.attn(self.n1(t), training=training)
        return t + self.mlp(self.n2(t), training=training)


class GatedMIL(layers.Layer):
    """a_i = softmax_i( w^T (tanh(V h_i) * sigmoid(U h_i)) ),  bag = sum_i a_i h_i."""

    def __init__(self, hidden=128, **kw):
        super().__init__(**kw)
        self.v = layers.Dense(hidden, activation="tanh")
        self.u = layers.Dense(hidden, activation="sigmoid")
        self.w = layers.Dense(1)

    def call(self, t):
        a = tf.nn.softmax(self.w(self.v(t) * self.u(t)), axis=1)
        return tf.reduce_sum(a * t, 1), a[..., 0]


class Pathway(layers.Layer):
    def __init__(self, size, patch, dim, depth, heads, **kw):
        super().__init__(**kw)
        self.hw, self.dim = (size // patch, size // patch), dim
        self.embed = layers.Conv2D(dim, patch, strides=patch)
        self.blocks = [MSTBlock(dim, heads, self.hw) for _ in range(depth)]
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.mil = GatedMIL()

    def build(self, input_shape):
        self.pos = self.add_weight(shape=(1, self.hw[0] * self.hw[1], self.dim),
                                   initializer=keras.initializers.TruncatedNormal(stddev=0.02), name="pos")

    def call(self, x, training=False):
        t = self.embed(x)
        t = tf.reshape(t, [tf.shape(t)[0], -1, self.dim]) + self.pos
        for blk in self.blocks:
            t = blk(t, training=training)
        t = self.norm(t)
        bag, att = self.mil(t)
        return t, bag, att


class MSTNet(keras.Model):
    def __init__(self, n_classes: int = 4, size: int = 96, fine=(8, 192, 6, 4), coarse=(16, 512, 4, 8),
                 fuse_dim: int = 448, **kw):
        super().__init__(**kw)
        self.size = size
        self.fine = Pathway(size, *fine)
        self.coarse = Pathway(size, *coarse)
        self.p_fine, self.p_coarse = layers.Dense(fuse_dim), layers.Dense(fuse_dim)
        self.cross_f = Attention(fuse_dim, 8)            # fine bag -> coarse tokens
        self.cross_c = Attention(fuse_dim, 8)            # coarse bag -> fine tokens
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.head = layers.Dense(n_classes)

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        x = resize(x, self.size)
        tf_, bf, _ = self.fine(x, training=training)
        tc, bc, _ = self.coarse(x, training=training)
        tf_, bf, tc, bc = self.p_fine(tf_), self.p_fine(bf), self.p_coarse(tc), self.p_coarse(bc)
        zf = bf + self.cross_f(bf[:, None], tc, training=training)[:, 0]
        zc = bc + self.cross_c(bc[:, None], tf_, training=training)[:, 0]
        return self.head(self.norm(tf.concat([zf, zc], 1)))
