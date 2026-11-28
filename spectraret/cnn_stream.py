"""Fig. 3, DSP - CNN stream: frozen ImageNet MobileNetV2 on bands B1, B2, B3.

A 1x1 identity-initialised adapter feeds each band at 128 x 128 (Keras MobileNetV2 takes the
[-1, 1] input scaling of SpectraRet directly); the pooled stride-32 features (1280) are
projected to a 256-d token. The backbone stays frozen and in inference mode.
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers

from .backbones import mobilenet_v2
from .layers import resize


class ChannelAdapter(layers.Layer):
    """1x1 convolution initialised to the identity."""

    def __init__(self, channels: int = 3, **kw):
        super().__init__(**kw)
        self.conv = layers.Conv2D(channels, 1, kernel_initializer=keras.initializers.Constant(
            np.eye(channels, dtype=np.float32).reshape(1, 1, channels, channels)), bias_initializer="zeros")

    def call(self, x):
        return self.conv(x)


class CNNStream(layers.Layer):
    """(n, H, W, 3) band images -> (n, dim) tokens c_b(f_b)."""

    def __init__(self, dim: int = 256, size: int = 128, pretrained: bool = True, **kw):
        super().__init__(**kw)
        self.size = size
        self.adapter = ChannelAdapter(3)
        self.backbone = mobilenet_v2(size, pretrained)
        self.backbone.trainable = False
        self.proj = layers.Dense(dim)

    def call(self, x, training=False):
        h = self.backbone(resize(self.adapter(x), self.size), training=False)   # frozen: BN statistics fixed
        return self.proj(keras.ops.mean(h, axis=(1, 2)))
