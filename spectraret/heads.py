"""Fig. 3, softmax heads - DR head (4 levels), Glaucoma head (4), AMD head (3).

Each disease has a two-layer MLP softmax head on its evidence vector e_d:
Dense(128) -> ReLU -> Dropout(0.3) -> Dense(k_d). The same head structure is reused as the
MC-dropout uncertainty head (uncertainty.py).

CORALHead (Cao et al., 2020) is the ordinal head of Sec. 5.5 that collapsed to the class
prior on the hospital sources; it is kept for that ablation (preset "coral") only.
"""
from __future__ import annotations

import tensorflow as tf
from keras import layers


class GradingHead(layers.Layer):
    """(b, dim) -> (b, k) logits."""

    def __init__(self, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3, **kw):
        super().__init__(**kw)
        self.fc1 = layers.Dense(hidden, activation="relu")
        self.drop = layers.Dropout(drop)
        self.fc2 = layers.Dense(n_classes)

    def call(self, e, training=False):
        return self.fc2(self.drop(self.fc1(e), training=training))


class CORALHead(layers.Layer):
    """Rank-consistent ordinal head: one shared weight vector and K-1 ordered biases,
    P(y > k) = sigmoid(w . h + b_k). call() returns class log-probabilities, so every
    downstream use of the logits (softmax, argmax, SAM-X) works unchanged;
    cumulative_logits() is what the CORAL loss trains."""

    def __init__(self, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3, **kw):
        super().__init__(**kw)
        self.n_classes = n_classes
        self.fc1 = layers.Dense(hidden, activation="relu")
        self.drop = layers.Dropout(drop)
        self.w = layers.Dense(1, use_bias=False)

    def build(self, input_shape):
        self.b = self.add_weight(shape=(self.n_classes - 1,), initializer="zeros", name="ordinal_bias")

    def cumulative_logits(self, e, training=False):
        return self.w(self.drop(self.fc1(e), training=training)) + self.b    # (b, K-1)

    def call(self, e, training=False):
        p_gt = tf.sigmoid(self.cumulative_logits(e, training))          # P(y > k), k = 0..K-2
        cum = tf.concat([tf.ones_like(p_gt[:, :1]), p_gt, tf.zeros_like(p_gt[:, :1])], 1)
        return tf.math.log(tf.maximum(cum[:, :-1] - cum[:, 1:], 1e-8))


def coral_loss(cum_logits, y):
    """Sum of binary cross-entropies over the K-1 ordinal levels (y > k), per sample."""
    k = tf.range(tf.shape(cum_logits)[1])
    levels = tf.cast(tf.cast(y, tf.int32)[:, None] > k[None], cum_logits.dtype)
    return tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=levels, logits=cum_logits), 1)


def build_head(kind: str, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3, name=None):
    if kind == "softmax":
        return GradingHead(dim, n_classes, hidden, drop, name=name)
    if kind == "coral":
        return CORALHead(dim, n_classes, hidden, drop, name=name)
    raise ValueError(f"head must be softmax or coral, got {kind}")
