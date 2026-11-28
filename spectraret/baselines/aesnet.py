"""AES-Net (D. Das et al., 2024) for glaucoma - adapter and enhanced self-attention guided
network, re-implemented in Keras from the paper's description.

    backbone   ImageNet ResNet-50 (keras.applications) up to conv4 (stride 16, 1024 channels)
               and a reduced conv5 stage (stride 32, 1024 channels: two bottlenecks of width 256)
    adapter    spatial adapter: 1 x 1 reduction, 3 x 3 depthwise convolution, 1 x 1 expansion,
               added residually, after conv4 and after the reduced conv5
    ESAM       enhanced self-attention: multi-head self-attention over the stride-32 positions
               whose values are re-weighted by a squeeze-and-excitation channel gate, then a
               feed-forward layer
    head       global average pooling -> Dense(512) -> ReLU -> Dropout(0.3) -> Dense(k)

Trained end to end at 224 x 224 (Table 7) with the ResNet-50 preprocessing of Keras. The
defaults give about 20.9 M parameters (Table 19: 20.81 M); the reduced conv5 and the widths
are our choice to approximate the published size.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers

from ..layers import Attention


class SpatialAdapter(layers.Layer):
    def __init__(self, c: int, r: int = 4, **kw):
        super().__init__(**kw)
        h = c // r
        self.body = keras.Sequential([
            layers.Conv2D(h, 1, use_bias=False), layers.BatchNormalization(), layers.Activation("gelu"),
            layers.DepthwiseConv2D(3, padding="same", use_bias=False), layers.BatchNormalization(),
            layers.Activation("gelu"), layers.Conv2D(c, 1, use_bias=False),
            layers.BatchNormalization(gamma_initializer="zeros")])     # starts as the identity

    def call(self, x, training=False):
        return x + self.body(x, training=training)


class Bottleneck(layers.Layer):
    """1x1 -> 3x3 (stride) -> 1x1 (x4) with BatchNorm, projection shortcut when needed."""

    def __init__(self, width, stride=1, project=False, **kw):
        super().__init__(**kw)
        self.body = keras.Sequential([
            layers.Conv2D(width, 1, use_bias=False), layers.BatchNormalization(), layers.ReLU(),
            layers.Conv2D(width, 3, strides=stride, padding="same", use_bias=False), layers.BatchNormalization(),
            layers.ReLU(), layers.Conv2D(4 * width, 1, use_bias=False), layers.BatchNormalization()])
        self.short = keras.Sequential([layers.Conv2D(4 * width, 1, strides=stride, use_bias=False),
                                       layers.BatchNormalization()]) if project else None

    def call(self, x, training=False):
        s = self.short(x, training=training) if self.short is not None else x
        return tf.nn.relu(self.body(x, training=training) + s)


class ESAM(layers.Layer):
    """Self-attention over positions, values gated per channel (SE), then an FFN."""

    def __init__(self, c: int, heads: int = 8, se_r: int = 16, ffn_ratio: float = 1.5, **kw):
        super().__init__(**kw)
        self.n1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = Attention(c, heads)
        self.se = keras.Sequential([layers.Dense(c // se_r, activation="relu"), layers.Dense(c, activation="sigmoid")])
        self.n2 = layers.LayerNormalization(epsilon=1e-5)
        self.ffn = keras.Sequential([layers.Dense(int(c * ffn_ratio), activation="gelu"), layers.Dense(c)])

    def call(self, x, training=False):
        b, h, w, c = tf.shape(x)[0], x.shape[1], x.shape[2], x.shape[3]
        t = tf.reshape(x, [b, h * w, c])
        g = self.se(tf.reduce_mean(t, 1))[:, None]       # (b, 1, c) channel gate
        q = self.n1(t)
        t = t + self.attn(q, q, q * g, training=training)
        t = t + self.ffn(self.n2(t))
        return tf.reshape(t, [b, h, w, c])


class AESNet(keras.Model):
    def __init__(self, n_classes: int = 4, pretrained: bool = True, size: int = 224, l4_width: int = 256,
                 l4_blocks: int = 2, ffn_ratio: float = 1.5, **kw):
        super().__init__(**kw)
        base = keras.applications.ResNet50(include_top=False, weights="imagenet" if pretrained else None,
                                           input_shape=(size, size, 3))
        self.stem = keras.Model(base.input, base.get_layer("conv4_block6_out").output, name="resnet50_conv4")
        self.adapter3 = SpatialAdapter(1024)
        self.layer4 = [Bottleneck(l4_width, 2, project=True)] + [Bottleneck(l4_width) for _ in range(l4_blocks - 1)]
        self.adapter4 = SpatialAdapter(4 * l4_width)
        self.esam = ESAM(4 * l4_width, ffn_ratio=ffn_ratio)
        self.head = keras.Sequential([layers.Dense(512, activation="relu"), layers.Dropout(0.3), layers.Dense(n_classes)])

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        h = self.adapter3(self.stem(x, training=training), training=training)
        for blk in self.layer4:
            h = blk(h, training=training)
        h = self.esam(self.adapter4(h, training=training), training=training)
        return self.head(tf.reduce_mean(h, axis=[1, 2]), training=training)
