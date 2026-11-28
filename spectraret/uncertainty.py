"""Fig. 3, uncertainty heads on e_d (Eqs. 8-9).

All heads use the same frozen evidence vector, separating the method from the encoder:
  deterministic   the grading head with dropout off
  temperature     softmax(logits / T), T fitted on validation logits only
  MC dropout      GradingHead (128, dropout 0.3) trained on e, 30 stochastic passes
  SNGP-style      standardised e, 512 random Fourier features, Laplace precision,
                  mean-field softmax (no spectral normalisation of the encoder)
Inputs and outputs are numpy arrays.
"""
from __future__ import annotations

import math

import keras
import numpy as np
import tensorflow as tf
from keras import layers


class SNGPStyleHead(layers.Layer):
    """phi(e) = sqrt(2/M) cos(W e~ / l + beta); Sigma = (I + sum_i p_i(1-p_i) phi_i phi_i^T)^-1;
    sigma^2 = phi^T Sigma phi; p = softmax(mu / sqrt(1 + pi sigma^2 / 8)).
    l = median pairwise distance of the standardised training embeddings,
    p_i = maximum softmax probability. Only the output layer is trained (5.6 k weights for the
    three diseases); W, beta, the standardisation and Sigma are fixed (1.18 M)."""

    def __init__(self, dim: int, n_classes: int, n_rff: int = 512, seed: int = 0, **kw):
        super().__init__(**kw)
        self.dim, self.n_rff, self.seed = dim, n_rff, seed
        self.beta = layers.Dense(n_classes, use_bias=False)

    def build(self, input_shape):
        rng = np.random.default_rng(self.seed)
        const = lambda v: keras.initializers.Constant(v)
        fixed = lambda shape, init, name: self.add_weight(shape=shape, initializer=init, trainable=False, name=name)
        self.W = fixed((self.dim, self.n_rff), const(rng.normal(size=(self.dim, self.n_rff))), "W")
        self.b = fixed((self.n_rff,), const(rng.random(self.n_rff) * 2 * math.pi), "b")
        self.mu = fixed((self.dim,), "zeros", "mu")
        self.sd = fixed((self.dim,), "ones", "sd")
        self.ell = fixed((), "ones", "ell")
        self.cov = fixed((self.n_rff, self.n_rff), const(np.eye(self.n_rff)), "cov")
        self.beta.build((None, self.n_rff))

    def adapt(self, e, max_pairs: int = 2000, seed: int = 0):
        """Standardisation and median-heuristic length scale from the training embeddings."""
        e = np.asarray(e, np.float32)
        if not self.built:
            self.build(e.shape)
        self.mu.assign(e.mean(0))
        self.sd.assign(e.std(0, ddof=1) + 1e-6)
        z = (e - e.mean(0)) / (e.std(0, ddof=1) + 1e-6)
        i, j = np.random.default_rng(seed).integers(0, len(z), (2, max_pairs))
        keep = i != j
        if keep.any():
            self.ell.assign(float(np.median(np.linalg.norm(z[i[keep]] - z[j[keep]], axis=1))))

    def phi(self, e):
        z = (tf.convert_to_tensor(e, tf.float32) - self.mu) / (self.sd * self.ell)
        return math.sqrt(2.0 / self.n_rff) * tf.cos(tf.matmul(z, self.W) + self.b)

    def call(self, e, training=False):
        return self.beta(self.phi(e))

    def fit_laplace(self, e):
        phi = self.phi(e).numpy().astype(np.float64)
        logits = self.beta(phi.astype(np.float32)).numpy()
        p = np.exp(logits - logits.max(1, keepdims=True))
        p = (p / p.sum(1, keepdims=True)).max(1, keepdims=True)
        precision = np.eye(self.n_rff) + (phi * p * (1 - p)).T @ phi
        self.cov.assign(np.linalg.inv(precision).astype(np.float32))

    def predict(self, e):
        phi = self.phi(e)
        var = tf.reduce_sum(tf.matmul(phi, self.cov) * phi, 1, keepdims=True)
        return tf.nn.softmax(self.beta(phi) / tf.sqrt(1 + math.pi * var / 8), -1).numpy()


def fit_head(head, e, y, epochs: int = 40, lr: float = 1e-3, batch: int = 32, seed: int = 0):
    """Adam, lr 1e-3, batch 32, 40 epochs - the setting used for the uncertainty heads."""
    keras.utils.set_random_seed(seed)
    e, y = np.asarray(e, np.float32), np.asarray(y, np.int64)
    head(e[:1])
    tvars = head.trainable_variables
    opt = keras.optimizers.Adam(lr)
    opt.build(tvars)

    @tf.function(reduce_retracing=True)
    def step(eb, yb):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(yb, head(eb, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, tvars), tvars))
        return loss

    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(e))
        for s in range(0, len(e), batch):
            i = perm[s:s + batch]
            step(e[i], y[i])
    return head


def head_probs(head, e):
    """Deterministic softmax of a head (dropout off)."""
    return tf.nn.softmax(head(np.asarray(e, np.float32), training=False), -1).numpy()


def mc_dropout_samples(head, e, passes: int = 30):
    """(passes, n, k) softmax outputs with dropout kept on."""
    e = np.asarray(e, np.float32)
    return np.stack([tf.nn.softmax(head(e, training=True), -1).numpy() for _ in range(passes)])


def mc_dropout_predict(head, e, passes: int = 30):
    return mc_dropout_samples(head, e, passes).mean(0)


def predictive_variance(samples):
    """MC-dropout uncertainty score: variance over passes, summed over classes."""
    return np.asarray(samples).var(0).sum(1)


def fit_temperature(logits, y):
    """Temperature scaling fitted by NLL on validation logits only (L-BFGS on log T)."""
    from scipy.optimize import minimize
    z, y = np.asarray(logits, np.float64), np.asarray(y, np.int64)

    def nll(log_t):
        s = z / np.exp(log_t[0])
        s = s - s.max(1, keepdims=True)
        return float(-(s[np.arange(len(y)), y] - np.log(np.exp(s).sum(1))).mean())

    return float(np.exp(minimize(nll, [0.0], method="L-BFGS-B").x[0]))
