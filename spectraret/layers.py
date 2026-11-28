"""Shared Keras layers (TensorFlow backend).

Attention is written with plain matmuls instead of keras.layers.MultiHeadAttention (which
uses einsum), so that the TensorFlow profiler counts its FLOPs (Sec. 6.6).
"""
from __future__ import annotations

import math

import keras
import tensorflow as tf
from keras import layers


class Attention(layers.Layer):
    """Multi-head (self- or cross-) attention: softmax(q k^T / sqrt(d)) v with separate
    q / k / v projections and an output projection."""

    def __init__(self, dim: int, heads: int, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0,
                 **kw):
        super().__init__(**kw)
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.dim, self.heads = dim, heads
        self.q = layers.Dense(dim, use_bias=qkv_bias, name="q")
        self.k = layers.Dense(dim, use_bias=qkv_bias, name="k")
        self.v = layers.Dense(dim, use_bias=qkv_bias, name="v")
        self.proj = layers.Dense(dim, name="proj")
        self.attn_drop = layers.Dropout(attn_drop)
        self.proj_drop = layers.Dropout(proj_drop)

    def _split(self, t):
        b, n = tf.shape(t)[0], tf.shape(t)[1]
        t = tf.reshape(t, [b, n, self.heads, self.dim // self.heads])
        return tf.transpose(t, [0, 2, 1, 3])

    def call(self, query, key=None, value=None, training=False):
        key = query if key is None else key
        value = key if value is None else value
        q, k, v = self._split(self.q(query)), self._split(self.k(key)), self._split(self.v(value))
        a = tf.matmul(q, k, transpose_b=True) * (self.dim // self.heads) ** -0.5
        a = self.attn_drop(tf.nn.softmax(a, axis=-1), training=training)
        o = tf.transpose(tf.matmul(a, v), [0, 2, 1, 3])
        o = tf.reshape(o, [tf.shape(o)[0], tf.shape(o)[1], self.dim])
        return self.proj_drop(self.proj(o), training=training)


class MLP(layers.Layer):
    """Linear -> GELU (exact) -> Dropout -> Linear -> Dropout."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0, **kw):
        super().__init__(**kw)
        self.fc1 = layers.Dense(hidden, activation="gelu", name="fc1")
        self.fc2 = layers.Dense(dim, name="fc2")
        self.drop = layers.Dropout(drop)

    def call(self, x, training=False):
        return self.drop(self.fc2(self.drop(self.fc1(x), training=training)), training=training)


class DropPath(layers.Layer):
    """Stochastic depth, per sample ("row" mode), active only in training."""

    def __init__(self, rate: float = 0.0, **kw):
        super().__init__(**kw)
        self.rate = rate

    def call(self, x, training=False):
        if not training or self.rate == 0:
            return x
        keep = 1.0 - self.rate
        shape = tf.concat([tf.shape(x)[:1], tf.ones([tf.rank(x) - 1], tf.int32)], 0)
        return x / keep * tf.floor(keep + tf.random.uniform(shape, dtype=x.dtype))


class PreNormBlock(layers.Layer):
    """Pre-norm transformer block: x + Attn(LN(x)); x + MLP(LN(x))."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop: float = 0.0, eps: float = 1e-6, **kw):
        super().__init__(**kw)
        self.n1 = layers.LayerNormalization(epsilon=eps)
        self.attn = Attention(dim, heads, attn_drop=drop)
        self.n2 = layers.LayerNormalization(epsilon=eps)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def call(self, x, training=False):
        x = x + self.attn(self.n1(x), training=training)
        return x + self.mlp(self.n2(x), training=training)


class ECA(layers.Layer):
    """Efficient channel attention (Q. Wang et al., 2020) on channels-last maps."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1, **kw):
        super().__init__(**kw)
        k = int(abs((math.log2(channels) + b) / gamma))
        k = max(k if k % 2 else k + 1, 3)
        self.conv = layers.Conv1D(1, k, padding="same", use_bias=False)

    def call(self, x):                                   # (b, H, W, C)
        y = tf.reduce_mean(x, axis=[1, 2])[:, :, None]   # (b, C, 1)
        y = tf.sigmoid(self.conv(y))                     # (b, C, 1)
        return x * tf.transpose(y, [0, 2, 1])[:, None]   # broadcast (b, 1, 1, C)


class SpatialAttention(layers.Layer):
    """Y = X * sigmoid(conv7x7([mean_c(X), max_c(X)]))."""

    def __init__(self, kernel: int = 7, **kw):
        super().__init__(**kw)
        self.conv = layers.Conv2D(1, kernel, padding="same")

    def call(self, x):
        a = tf.concat([tf.reduce_mean(x, -1, keepdims=True), tf.reduce_max(x, -1, keepdims=True)], -1)
        return x * tf.sigmoid(self.conv(a))


class MCSpatialDropout(layers.SpatialDropout2D):
    """Spatial dropout that can be kept on at inference (MC dropout): set .always_on = True."""

    def __init__(self, rate: float, **kw):
        super().__init__(rate, **kw)
        self.always_on = False

    def call(self, x, training=False):
        return super().call(x, training=bool(training) or self.always_on)


def conv_bn_relu(filters: int, kernel: int = 1, dilation: int = 1, stride: int = 1, groups: int = 1,
                 act: bool = True, name=None):
    seq = [layers.Conv2D(filters, kernel, strides=stride, padding="same", dilation_rate=dilation, groups=groups,
                         use_bias=False), layers.BatchNormalization()]
    if act:
        seq.append(layers.ReLU())
    return keras.Sequential(seq, name=name)


def resize(x, size):
    """Bilinear resize of a channels-last batch to (size, size) when needed."""
    if x.shape[1] == size and x.shape[2] == size:
        return x
    return tf.image.resize(x, (size, size), method="bilinear")


def count_params(model) -> tuple[int, int]:
    """(total, trainable) - Keras convention: every weight, BatchNorm statistics included."""
    total = sum(int(tf.size(w)) for w in model.weights)
    trained = sum(int(tf.size(w)) for w in model.trainable_weights)
    return total, trained
