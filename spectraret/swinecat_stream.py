"""Fig. 3, DSP - SwinECAT stream: Swin-V2-Tiny + ECA on bands B3 and B4.

ImageNet Swin-V2-Tiny (Keras port, torchvision weights), efficient channel attention before
pooling (as in the SwinECAT code), fully fine-tuned on bands resized to 256 x 256. The pooled
768-d output is projected to a 256-d token.
"""
from __future__ import annotations

import tensorflow as tf
from keras import layers

from .backbones import swin_v2_t
from .layers import ECA, resize


class SwinECATStream(layers.Layer):
    """(n, H, W, 3) band images -> (n, dim) tokens v_b(f_b)."""

    def __init__(self, dim: int = 256, size: int = 256, pretrained: bool = True, **kw):
        super().__init__(**kw)
        self.size = size
        self.swin = swin_v2_t(pretrained, size)
        self.eca = ECA(self.swin.num_features)
        self.proj = layers.Dense(dim)

    def backbone_variables(self):
        """Variables trained with AdamW (lr 3e-5, cosine) - everything except the projection."""
        if not self.eca.built:
            self.eca.build((None, None, None, self.swin.num_features))
        return list(self.swin.trainable_variables) + list(self.eca.trainable_variables)

    def call(self, x, training=False):
        h = self.swin(resize(x, self.size), training=training)   # (n, H/32, W/32, 768)
        return self.proj(tf.reduce_mean(self.eca(h), axis=[1, 2]))
