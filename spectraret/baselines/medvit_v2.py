"""MedViT V2 (Manzari et al., 2025) - hybrid CNN-transformer with KAN feed-forward layers and
dilated neighbourhood attention, re-implemented in Keras from the paper's description and
trained from scratch (no pretrained weights were available, Sec. 6.1).

    stem   four 3 x 3 convolutions, stride 4
    ECB    efficient convolution block (as in MedViT): multi-head convolutional attention
           (grouped 3 x 3 conv, one group per head) + locally-enhanced FFN (1 x 1, depthwise
           3 x 3, 1 x 1)
    LTB    local transformer block: dilated neighbourhood attention (DiNA, 7 x 7 window,
           dilation shrinking with resolution) + KAN feed-forward layer
    KAN    FastKAN-style layer: Gaussian radial basis expansion of each input on a fixed grid
           plus a SiLU base branch, followed by a linear map
    head   BatchNorm -> global average pooling -> Dense(k)

Each stage has ECB blocks followed by one LTB (stages 2-4). The defaults give about 29.5 M
parameters (Table 19: 29.57 M); depths and widths are our choice to match that size.
"""
from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf
from keras import layers


def conv_bn(filters, k=3, s=1, act=True):
    seq = [layers.Conv2D(filters, k, strides=s, padding="same", use_bias=False), layers.BatchNormalization()]
    return keras.Sequential(seq + [layers.ReLU()] if act else seq)


class GroupedConv2D(layers.Layer):
    """k x k convolution in `groups` channel groups (TensorFlow has no grouped convolution on CPU)."""

    def __init__(self, filters, kernel, groups, **kw):
        super().__init__(**kw)
        self.filters, self.kernel, self.groups = filters, kernel, groups

    def build(self, input_shape):
        cin = input_shape[-1]
        self.w = self.add_weight(shape=(self.kernel, self.kernel, cin // self.groups, self.filters),
                                 initializer="glorot_uniform", name="kernel")

    def call(self, x):
        xs = tf.split(x, self.groups, axis=-1)
        ws = tf.split(self.w, self.groups, axis=-1)
        return tf.concat([tf.nn.conv2d(a, w, 1, "SAME") for a, w in zip(xs, ws)], -1)


class ECB(layers.Layer):
    def __init__(self, c, head_dim=32, mlp_ratio=3.0, **kw):
        super().__init__(**kw)
        h = int(c * mlp_ratio)
        self.mhca = keras.Sequential([layers.BatchNormalization(), GroupedConv2D(c, 3, max(c // head_dim, 1)),
                                      layers.BatchNormalization(), layers.ReLU(), layers.Conv2D(c, 1)])
        self.ffn = keras.Sequential([layers.BatchNormalization(), layers.Conv2D(h, 1), layers.Activation("gelu"),
                                     layers.DepthwiseConv2D(3, padding="same"), layers.Activation("gelu"),
                                     layers.Conv2D(c, 1)])

    def call(self, x, training=False):
        x = x + self.mhca(x, training=training)
        return x + self.ffn(x, training=training)


class KANLinear(layers.Layer):
    """y = W_spline . RBF(LN(x)) + W_base . SiLU(x); RBF on a fixed grid in [-2, 2]."""

    def __init__(self, cout, grid: int = 4, **kw):
        super().__init__(**kw)
        self.grid = grid
        self.centres = tf.constant(np.linspace(-2, 2, grid), tf.float32)
        self.inv_h = (grid - 1) / 4.0
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.spline = layers.Dense(cout, use_bias=False)
        self.base = layers.Dense(cout)

    def call(self, x):
        r = tf.exp(-tf.square((self.norm(x)[..., None] - self.centres) * self.inv_h))
        r = tf.reshape(r, tf.concat([tf.shape(x)[:-1], [x.shape[-1] * self.grid]], 0))
        return self.spline(r) + self.base(tf.nn.silu(x))


class DiNA(layers.Layer):
    """Dilated neighbourhood attention (Hassani & Shi, 2022): each position attends to a
    k x k window sampled with the given dilation; out-of-image neighbours are masked."""

    def __init__(self, c, heads, kernel=7, dilation=1, **kw):
        super().__init__(**kw)
        self.c, self.h, self.k, self.d = c, heads, kernel, dilation
        self.qkv = layers.Conv2D(3 * c, 1)
        self.proj = layers.Conv2D(c, 1)
        self.scale = (c // heads) ** -0.5

    def call(self, x):
        hh, ww = x.shape[1], x.shape[2]
        d = min(self.d, max(1, (min(hh, ww) - 1) // (self.k - 1)))   # window must fit the map
        k2, hd = self.k * self.k, self.c // self.h
        q, k, v = tf.split(self.qkv(x), 3, axis=-1)
        patches = lambda t: tf.image.extract_patches(t, [1, self.k, self.k, 1], [1, 1, 1, 1], [1, d, d, 1], "SAME")
        b = tf.shape(x)[0]
        kk = tf.reshape(patches(k), [b, hh, ww, k2, self.h, hd])
        vv = tf.reshape(patches(v), [b, hh, ww, k2, self.h, hd])
        valid = tf.reshape(patches(tf.ones([1, hh, ww, 1], x.dtype)), [1, hh, ww, k2, 1]) > 0
        qq = tf.reshape(q, [b, hh, ww, 1, self.h, hd])
        logits = tf.reduce_sum(qq * kk, -1) * self.scale                # (b, H, W, k^2, heads)
        attn = tf.nn.softmax(tf.where(valid, logits, tf.fill(tf.shape(logits), -1e9)), axis=3)
        out = tf.reduce_sum(attn[..., None] * vv, axis=3)              # (b, H, W, heads, hd)
        return self.proj(tf.reshape(out, [b, hh, ww, self.c]))


class LTB(layers.Layer):
    def __init__(self, c, heads, dilation, kan_ratio=1.0, grid=4, **kw):
        super().__init__(**kw)
        self.n1 = layers.BatchNormalization()
        self.attn = DiNA(c, heads, 7, dilation)
        self.n2 = layers.LayerNormalization(epsilon=1e-5)
        self.kan1 = KANLinear(int(c * kan_ratio), grid)
        self.kan2 = KANLinear(c, grid)

    def call(self, x, training=False):
        x = x + self.attn(self.n1(x, training=training))
        return x + self.kan2(self.kan1(self.n2(x)))


class MedViTV2(keras.Model):
    def __init__(self, n_classes: int = 4, widths=(96, 192, 384, 768), ecb_depths=(3, 3, 6, 2),
                 heads=(2, 4, 8, 16), dilations=(8, 4, 2, 1), **kw):
        super().__init__(**kw)
        self.stem = keras.Sequential([conv_bn(32, 3, 2), conv_bn(32), conv_bn(64), conv_bn(widths[0], 3, 2)])
        self.stages = []
        for i, (c, n) in enumerate(zip(widths, ecb_depths)):
            blocks = [] if i == 0 else [conv_bn(c, 2, 2, act=False)]
            blocks += [ECB(c) for _ in range(n)]
            if i > 0:
                blocks.append(LTB(c, heads[i], dilations[i]))
            self.stages.append(blocks)
        self.norm = layers.BatchNormalization()
        self.head = layers.Dense(n_classes)

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        h = self.stem(x, training=training)
        for blocks in self.stages:
            for blk in blocks:
                h = blk(h, training=training)
        return self.head(tf.reduce_mean(self.norm(h, training=training), axis=[1, 2]))
