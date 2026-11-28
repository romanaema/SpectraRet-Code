"""Swin Transformer V2 (Z. Liu et al., 2022) in Keras - the backbone of the SwinECAT stream.

Keras has no ImageNet Swin-V2, so this is a layer-for-layer port of torchvision's swin_v2_t
(patch 4, embed 96, depths 2-2-6-2, heads 3-6-12-24, window 8, scaled cosine attention with
a log-spaced continuous position bias, post-norm residuals, PatchMergingV2, stochastic depth
0.2) so that torchvision's ImageNet weights load exactly. Convert them once with
tools/convert_torchvision_weights.py and load them with load_torchvision_npz().
"""
from __future__ import annotations

import math

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from .layers import MLP, DropPath


def _relative_coords_table(w: int):
    h = np.arange(-(w - 1), w, dtype=np.float32)
    t = np.stack(np.meshgrid(h, h, indexing="ij"), -1)[None]       # 1, 2w-1, 2w-1, 2
    t = t / (w - 1) * 8
    return (np.sign(t) * np.log2(np.abs(t) + 1.0) / 3.0).astype(np.float32)


def _relative_position_index(w: int):
    c = np.stack(np.meshgrid(np.arange(w), np.arange(w), indexing="ij")).reshape(2, -1)
    rel = (c[:, :, None] - c[:, None, :]).transpose(1, 2, 0)
    rel[:, :, 0] += w - 1
    rel[:, :, 1] += w - 1
    rel[:, :, 0] *= 2 * w - 1
    return rel.sum(-1).reshape(-1).astype(np.int32)


def _shift_mask(ph: int, pw: int, w: int, s: int):
    m = np.zeros((ph, pw), np.float32)
    count = 0
    for hs in ((0, -w), (-w, -s), (-s, None)):
        for ws in ((0, -w), (-w, -s), (-s, None)):
            m[hs[0]:hs[1], ws[0]:ws[1]] = count
            count += 1
    m = m.reshape(ph // w, w, pw // w, w).transpose(0, 2, 1, 3).reshape(-1, w * w)
    m = m[:, None, :] - m[:, :, None]
    return np.where(m != 0, -100.0, 0.0).astype(np.float32)        # (nW, N, N)


class WindowAttentionV2(layers.Layer):
    def __init__(self, dim: int, window: int, heads: int, shift: int, **kw):
        super().__init__(**kw)
        self.dim, self.window, self.heads, self.shift = dim, window, heads, shift
        self.qkv = layers.Dense(3 * dim, use_bias=False, name="qkv")
        self.proj = layers.Dense(dim, name="proj")
        self.cpb1 = layers.Dense(512, activation="relu", name="cpb1")
        self.cpb2 = layers.Dense(heads, use_bias=False, name="cpb2")
        self.coords_table = tf.constant(_relative_coords_table(window))
        self.rel_index = tf.constant(_relative_position_index(window))

    def build(self, input_shape):
        self.q_bias = self.add_weight(shape=(self.dim,), initializer="zeros", name="q_bias")
        self.v_bias = self.add_weight(shape=(self.dim,), initializer="zeros", name="v_bias")
        self.logit_scale = self.add_weight(shape=(self.heads, 1, 1),
                                           initializer=keras.initializers.Constant(math.log(10.0)), name="logit_scale")

    def position_bias(self):
        n = self.window * self.window
        table = tf.reshape(self.cpb2(self.cpb1(self.coords_table)), [-1, self.heads])
        bias = tf.reshape(tf.gather(table, self.rel_index), [n, n, self.heads])
        return 16.0 * tf.sigmoid(tf.transpose(bias, [2, 0, 1]))[None]  # (1, heads, N, N)

    def call(self, x, training=False):                                 # (B, H, W, C)
        h, w_, c = x.shape[1], x.shape[2], self.dim
        win = self.window
        pad_b, pad_r = (win - h % win) % win, (win - w_ % win) % win
        if pad_b or pad_r:
            x = tf.pad(x, [[0, 0], [0, pad_b], [0, pad_r], [0, 0]])
        ph, pw = h + pad_b, w_ + pad_r
        shift = self.shift if (win < ph and win < pw) else 0
        if shift:
            x = tf.roll(x, shift=[-shift, -shift], axis=[1, 2])
        b = tf.shape(x)[0]
        nw = (ph // win) * (pw // win)
        n = win * win
        xw = tf.reshape(x, [b, ph // win, win, pw // win, win, c])
        xw = tf.reshape(tf.transpose(xw, [0, 1, 3, 2, 4, 5]), [-1, n, c])
        qkv = self.qkv(xw) + tf.concat([self.q_bias, tf.zeros_like(self.q_bias), self.v_bias], 0)
        qkv = tf.transpose(tf.reshape(qkv, [-1, n, 3, self.heads, c // self.heads]), [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = tf.matmul(tf.math.l2_normalize(q, -1), tf.math.l2_normalize(k, -1), transpose_b=True)
        attn = attn * tf.exp(tf.minimum(self.logit_scale, math.log(100.0)))
        attn = attn + self.position_bias()
        if shift:
            mask = tf.constant(_shift_mask(ph, pw, win, shift))
            attn = tf.reshape(attn, [-1, nw, self.heads, n, n]) + mask[None, :, None]
            attn = tf.reshape(attn, [-1, self.heads, n, n])
        attn = tf.nn.softmax(attn, axis=-1)
        o = tf.reshape(tf.transpose(tf.matmul(attn, v), [0, 2, 1, 3]), [-1, n, c])
        o = self.proj(o)
        o = tf.reshape(o, [b, ph // win, pw // win, win, win, c])
        o = tf.reshape(tf.transpose(o, [0, 1, 3, 2, 4, 5]), [b, ph, pw, c])
        if shift:
            o = tf.roll(o, shift=[shift, shift], axis=[1, 2])
        return o[:, :h, :w_, :]


class SwinBlockV2(layers.Layer):
    """x + DropPath(LN(Attn(x)));  x + DropPath(LN(MLP(x)))  (residual post-norm)."""

    def __init__(self, dim, heads, window, shift, mlp_ratio=4.0, drop_path=0.0, **kw):
        super().__init__(**kw)
        self.attn = WindowAttentionV2(dim, window, heads, shift, name="attn")
        self.norm1 = layers.LayerNormalization(epsilon=1e-5, name="norm1")
        self.mlp = MLP(dim, int(dim * mlp_ratio), name="mlp")
        self.norm2 = layers.LayerNormalization(epsilon=1e-5, name="norm2")
        self.drop_path = DropPath(drop_path)

    def call(self, x, training=False):
        x = x + self.drop_path(self.norm1(self.attn(x, training=training)), training=training)
        return x + self.drop_path(self.norm2(self.mlp(x, training=training)), training=training)


class PatchMergingV2(layers.Layer):
    def __init__(self, dim, **kw):
        super().__init__(**kw)
        self.reduction = layers.Dense(2 * dim, use_bias=False, name="reduction")
        self.norm = layers.LayerNormalization(epsilon=1e-5, name="norm")

    def call(self, x):
        h, w = x.shape[1], x.shape[2]
        if h % 2 or w % 2:
            x = tf.pad(x, [[0, 0], [0, h % 2], [0, w % 2], [0, 0]])
        x = tf.concat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.norm(self.reduction(x))


class SwinV2(keras.Model):
    """(b, H, W, 3) -> (b, H/32, W/32, 8 * embed) features after the final LayerNorm."""

    def __init__(self, embed=96, depths=(2, 2, 6, 2), heads=(3, 6, 12, 24), window=8, drop_path=0.2, **kw):
        super().__init__(**kw)
        self.depths = tuple(depths)
        self.patch = layers.Conv2D(embed, 4, strides=4, name="patch")
        self.patch_norm = layers.LayerNormalization(epsilon=1e-5, name="patch_norm")
        total, bid = sum(depths), 0
        self.blocks, self.merges = [], []
        dim = embed
        for s, (dep, hd) in enumerate(zip(depths, heads)):
            for j in range(dep):
                rate = drop_path * bid / max(total - 1, 1)
                self.blocks.append(SwinBlockV2(dim, hd, window, 0 if j % 2 == 0 else window // 2, drop_path=rate,
                                               name=f"stage{s}_block{j}"))
                bid += 1
            if s < len(depths) - 1:
                self.merges.append(PatchMergingV2(dim, name=f"merge{s}"))
                dim *= 2
        self.num_features = dim
        self.norm = layers.LayerNormalization(epsilon=1e-5, name="norm")

    def call(self, x, training=False):
        x = self.patch_norm(self.patch(x))
        i = 0
        for s, dep in enumerate(self.depths):
            for _ in range(dep):
                x = self.blocks[i](x, training=training)
                i += 1
            if s < len(self.merges):
                x = self.merges[s](x)
        return self.norm(x)


def load_torchvision_npz(model: SwinV2, path):
    """Copy torchvision swin_v2_t weights (state_dict saved as .npz) into a built SwinV2."""
    sd = np.load(path)
    t = lambda k: sd[k]
    model.patch.kernel.assign(t("features.0.0.weight").transpose(2, 3, 1, 0))
    model.patch.bias.assign(t("features.0.0.bias"))
    model.patch_norm.gamma.assign(t("features.0.2.weight"))
    model.patch_norm.beta.assign(t("features.0.2.bias"))
    i = 0
    for s, dep in enumerate(model.depths):
        fi = 1 + 2 * s
        for j in range(dep):
            blk, p = model.blocks[i], f"features.{fi}.{j}."
            a = blk.attn
            a.qkv.kernel.assign(t(p + "attn.qkv.weight").T)
            qb = t(p + "attn.qkv.bias")
            a.q_bias.assign(qb[:a.dim])
            a.v_bias.assign(qb[2 * a.dim:])
            a.proj.kernel.assign(t(p + "attn.proj.weight").T)
            a.proj.bias.assign(t(p + "attn.proj.bias"))
            a.logit_scale.assign(t(p + "attn.logit_scale"))
            a.cpb1.kernel.assign(t(p + "attn.cpb_mlp.0.weight").T)
            a.cpb1.bias.assign(t(p + "attn.cpb_mlp.0.bias"))
            a.cpb2.kernel.assign(t(p + "attn.cpb_mlp.2.weight").T)
            for ln, key in ((blk.norm1, "norm1"), (blk.norm2, "norm2")):
                ln.gamma.assign(t(p + key + ".weight"))
                ln.beta.assign(t(p + key + ".bias"))
            blk.mlp.fc1.kernel.assign(t(p + "mlp.0.weight").T)
            blk.mlp.fc1.bias.assign(t(p + "mlp.0.bias"))
            blk.mlp.fc2.kernel.assign(t(p + "mlp.3.weight").T)
            blk.mlp.fc2.bias.assign(t(p + "mlp.3.bias"))
            i += 1
        if s < len(model.merges):
            m, p = model.merges[s], f"features.{fi + 1}."
            m.reduction.kernel.assign(t(p + "reduction.weight").T)
            m.norm.gamma.assign(t(p + "norm.weight"))
            m.norm.beta.assign(t(p + "norm.bias"))
    model.norm.gamma.assign(t("norm.weight"))
    model.norm.beta.assign(t("norm.bias"))
    return model
