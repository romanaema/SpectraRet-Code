"""Fig. 3, box 2 - Stage 1 segmentation: modified DeepLabV3+ (Ema & Shill, 2026).

MobileNetV2 encoder (ImageNet, output stride 16 with dilated blocks 13-16), spatial attention
at three points (between the encoder and ASPP, after the first upsampling, before the second
upsampling), ASPP, and a two-step decoder. Its predicted mask is applied to the fundus image to
give the segmented image (box 3). Channels-last.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers

from .backbones import mobilenet_v2
from .config import SEG_CHANNELS
from .layers import MCSpatialDropout, SpatialAttention, conv_bn_relu


class ASPP(layers.Layer):
    """1x1 branch + three atrous branches + image-level pooling, fused by a 1x1 conv."""

    def __init__(self, cout: int = 256, rates=(6, 12, 18), **kw):
        super().__init__(**kw)
        self.branches = [conv_bn_relu(cout, 1)] + [conv_bn_relu(cout, 3, r) for r in rates]
        # no BatchNorm on the 1x1 pooled branch, so a batch of one still trains
        self.pool_conv = layers.Conv2D(cout, 1, activation="relu")
        self.project = conv_bn_relu(cout, 1)
        self.drop = layers.Dropout(0.1)

    def call(self, x, training=False):
        outs = [b(x, training=training) for b in self.branches]
        pooled = self.pool_conv(tf.reduce_mean(x, axis=[1, 2], keepdims=True))
        outs.append(tf.image.resize(pooled, tf.shape(x)[1:3], method="bilinear"))
        return self.drop(self.project(tf.concat(outs, -1), training=training), training=training)


class ModifiedDeepLabV3Plus(keras.Model):
    """Input (b, S, S, 3) in [-1, 1]; output (b, S, S, 11) logits, one sigmoid channel per
    structure in SEG_CHANNELS (6 DR lesions, 3 AMD lesions, optic disc, optic cup).

    Decoder: ASPP -> upsampling to stride 4 -> concat with the stride-4 features -> two 3x3
    refinement convs -> upsampling to the input size.
    """

    def __init__(self, size: int = 128, n_classes: int = len(SEG_CHANNELS), pretrained: bool = True,
                 mc_dropout: float = 0.0, **kw):
        super().__init__(**kw)
        base = mobilenet_v2(size, pretrained, dilated=True)
        self.encoder = keras.Model(base.input, [base.get_layer("block_2_add").output,       # stride 4, 24 ch
                                                base.get_layer("block_16_project_BN").output],  # stride 16, 320 ch
                                   name="encoder")
        self.att_enc = SpatialAttention()
        self.aspp = ASPP(256)
        self.att_up1 = SpatialAttention()
        self.low_proj = conv_bn_relu(48, 1)
        self.refine = keras.Sequential([conv_bn_relu(256, 3), conv_bn_relu(256, 3)])
        # decoder variant with MC dropout (Sec. 5.4 / 7.3); weight-free, so Stage 1 checkpoints
        # load with or without it. 0 = the fixed Stage 1 segmenter.
        self.dec_drop = MCSpatialDropout(mc_dropout) if mc_dropout > 0 else None
        self.att_up2 = SpatialAttention()
        self.classifier = layers.Conv2D(n_classes, 1, bias_initializer=keras.initializers.Constant(-4.0))

    def call(self, x, training=False):
        size = tf.shape(x)[1:3]
        low, high = self.encoder(x, training=training)
        h = self.aspp(self.att_enc(high), training=training)
        h = self.att_up1(tf.image.resize(h, tf.shape(low)[1:3], method="bilinear"))           # step 1
        h = self.refine(tf.concat([h, self.low_proj(low, training=training)], -1), training=training)
        if self.dec_drop is not None:
            h = self.dec_drop(h, training=training)
        h = self.att_up2(h)
        return tf.image.resize(self.classifier(h), size, method="bilinear")                    # step 2


def apply_stage1_mask(x, seg_logits, mode: str = "hard", threshold: float = 0.5):
    """Segmented image. x in [-1, 1]; pixels outside the predicted structures become black (-1).
    The union over all channels is used because the disease is not known at test time.
    If no pixel passes the threshold the image is passed on unmasked (implementation choice:
    the paper does not describe this case)."""
    p = tf.reduce_max(tf.sigmoid(seg_logits), axis=-1, keepdims=True)
    if mode == "hard":
        m = tf.cast(p >= threshold, x.dtype)
        empty = tf.reduce_max(m, axis=[1, 2, 3], keepdims=True) == 0
        m = tf.where(empty, tf.ones_like(m), m)
    elif mode == "soft":
        m = tf.cast(p, x.dtype)
    else:
        raise ValueError(f"mask_mode must be hard or soft, got {mode}")
    return (x + 1.0) * m - 1.0
