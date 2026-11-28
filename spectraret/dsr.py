"""Fig. 3, DSR box - disease-spectral router:  e_d = sum_b w_b^d z_b.

uniform (final model): w_b^d = 1/B, so e is the average of the band tokens.
learned (preset "full"): w^d = softmax_b(q_d . K z_b / T) with learned disease queries q_d,
temperature 1 and an entropy penalty (weight 0.05) that pushes each disease to few bands.
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers


class DiseaseSpectralRouter(layers.Layer):
    """(b, B, dim) band tokens -> e (b, D, dim) evidence vectors, w (b, D, B) routing weights."""

    def __init__(self, n_diseases: int, n_bands: int, dim: int, mode: str = "uniform",
                 temperature: float = 1.0, **kw):
        super().__init__(**kw)
        if mode not in ("uniform", "learned"):
            raise ValueError("dsr must be uniform or learned")
        self.mode, self.n_diseases, self.n_bands, self.dim, self.temperature = mode, n_diseases, n_bands, dim, temperature
        if mode == "learned":
            self.key = layers.Dense(dim)

    def build(self, input_shape):
        if self.mode == "learned":
            self.queries = self.add_weight(shape=(self.n_diseases, self.dim),
                                           initializer=keras.initializers.TruncatedNormal(stddev=0.02), name="queries")

    def call(self, z):
        if self.mode == "uniform":
            w = tf.fill(tf.stack([tf.shape(z)[0], self.n_diseases, self.n_bands]), 1.0 / self.n_bands)
            w = tf.cast(w, z.dtype)
        else:
            logits = tf.transpose(tf.matmul(self.key(z), self.queries, transpose_b=True), [0, 2, 1])   # (b, D, B)
            w = tf.nn.softmax(logits / self.temperature, axis=-1)
        return tf.matmul(w, z), w


def routing_entropy(w, eps: float = 1e-8):
    """Mean entropy of the per-disease band distributions (the sparsity penalty)."""
    return -tf.reduce_mean(tf.reduce_sum(w * tf.math.log(w + eps), -1))
