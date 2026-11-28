"""ViT-B/16 (Dosovitskiy et al., 2021) in Keras - the XV-AMD comparator.

A port of torchvision's vit_b_16 (patch 16, width 768, 12 blocks of 12 heads, MLP 3072,
pre-norm, LayerNorm eps 1e-6, class token) so that its ImageNet weights load exactly via
tools/convert_torchvision_weights.py and load_torchvision_npz(). Input: ImageNet-normalised.
"""
from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from .layers import MLP, Attention


class ViTBlock(layers.Layer):
    def __init__(self, dim, heads, mlp, **kw):
        super().__init__(**kw)
        self.ln_1 = layers.LayerNormalization(epsilon=1e-6, name="ln_1")
        self.attn = Attention(dim, heads, name="attn")
        self.ln_2 = layers.LayerNormalization(epsilon=1e-6, name="ln_2")
        self.mlp = MLP(dim, mlp, name="mlp")

    def call(self, x, training=False):
        x = x + self.attn(self.ln_1(x), training=training)
        return x + self.mlp(self.ln_2(x), training=training)


class ViT(keras.Model):
    def __init__(self, image=224, patch=16, dim=768, depth=12, heads=12, mlp=3072, n_classes=None, **kw):
        super().__init__(**kw)
        self.dim, self.n_tokens = dim, (image // patch) ** 2 + 1
        self.conv_proj = layers.Conv2D(dim, patch, strides=patch, name="conv_proj")
        self.blocks = [ViTBlock(dim, heads, mlp, name=f"block{i}") for i in range(depth)]
        self.ln = layers.LayerNormalization(epsilon=1e-6, name="ln")
        self.head = layers.Dense(n_classes, name="head") if n_classes else None

    def build(self, input_shape):
        self.class_token = self.add_weight(shape=(1, 1, self.dim), initializer="zeros", name="class_token")
        self.pos_embedding = self.add_weight(shape=(1, self.n_tokens, self.dim),
                                             initializer=keras.initializers.RandomNormal(stddev=0.02),
                                             name="pos_embedding")

    def call(self, x, training=False):
        t = self.conv_proj(x)
        t = tf.reshape(t, [tf.shape(t)[0], -1, self.dim])
        cls = tf.repeat(self.class_token, tf.shape(t)[0], axis=0)
        t = tf.concat([cls, t], 1) + self.pos_embedding
        for blk in self.blocks:
            t = blk(t, training=training)
        cls = self.ln(t)[:, 0]
        return self.head(cls) if self.head is not None else cls


def load_torchvision_npz(model: ViT, path):
    """Copy torchvision vit_b_16 weights (state_dict saved as .npz) into a built ViT."""
    sd = np.load(path)
    model.conv_proj.kernel.assign(sd["conv_proj.weight"].transpose(2, 3, 1, 0))
    model.conv_proj.bias.assign(sd["conv_proj.bias"])
    model.class_token.assign(sd["class_token"])
    model.pos_embedding.assign(sd["encoder.pos_embedding"])
    d = model.dim
    for i, blk in enumerate(model.blocks):
        p = f"encoder.layers.encoder_layer_{i}."
        w, b = sd[p + "self_attention.in_proj_weight"], sd[p + "self_attention.in_proj_bias"]
        for j, dense in enumerate((blk.attn.q, blk.attn.k, blk.attn.v)):
            dense.kernel.assign(w[j * d:(j + 1) * d].T)
            dense.bias.assign(b[j * d:(j + 1) * d])
        blk.attn.proj.kernel.assign(sd[p + "self_attention.out_proj.weight"].T)
        blk.attn.proj.bias.assign(sd[p + "self_attention.out_proj.bias"])
        for ln, key in ((blk.ln_1, "ln_1"), (blk.ln_2, "ln_2")):
            ln.gamma.assign(sd[p + key + ".weight"])
            ln.beta.assign(sd[p + key + ".bias"])
        blk.mlp.fc1.kernel.assign(sd[p + "mlp.0.weight"].T)
        blk.mlp.fc1.bias.assign(sd[p + "mlp.0.bias"])
        blk.mlp.fc2.kernel.assign(sd[p + "mlp.3.weight"].T)
        blk.mlp.fc2.bias.assign(sd[p + "mlp.3.bias"])
    model.ln.gamma.assign(sd["encoder.ln.weight"])
    model.ln.beta.assign(sd["encoder.ln.bias"])
    return model
