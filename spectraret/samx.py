"""Fig. 3, SAM-X box - spatial-spectral attribution, plus band-space Integrated Gradients
and band-deletion faithfulness (Eqs. 5-7).

SAM-X is computed after training; it is not part of the forward path. Every method acts on
the band tensor between LSD and the tokenizer (model.forward_from_bands). Channels-last band
tensors (b, B, H, W, C); results are numpy.
"""
from __future__ import annotations

import itertools

import numpy as np
import tensorflow as tf


def _bands(model, x):
    x_seg, _ = model.segment(tf.convert_to_tensor(x))
    return tf.stop_gradient(model.bands(x_seg))


def samx(model, x, form: str = "final"):
    """form="dev":   A^d = w_b^d sum_c |f_b| ds_d/df_b,  s_d = sum of sigmoids of the logits;
                     band profile from the positive part, normalised to sum 1.
    form="final":    A^d = sum_c f_b d log p_d(c_hat | x)/df_b, signed; c_hat = predicted class.
    Returns joint (b, D, B, H, W), band profile (b, D, B), spatial map (b, D, H, W), predictions."""
    if form not in ("final", "dev"):
        raise ValueError("form must be final or dev")
    bands = _bands(model, x)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(bands)
        logits, _, w = model.forward_from_bands(bands, training=False)
        scores, preds = [], []
        for lg in logits:
            c_hat = tf.argmax(lg, 1, output_type=tf.int32)
            preds.append(c_hat)
            if form == "final":
                scores.append(tf.reduce_sum(tf.gather(tf.nn.log_softmax(lg, -1), c_hat, batch_dims=1)))
            else:
                scores.append(tf.reduce_sum(tf.sigmoid(lg)))
    joint, profile = [], []
    for d, s in enumerate(scores):
        g = tape.gradient(s, bands)
        if form == "final":
            a = tf.reduce_sum(bands * g, -1)                            # (b, B, H, W)
            prof = tf.reduce_sum(a, [2, 3])
        else:
            a = w[:, d, :, None, None] * tf.reduce_sum(tf.abs(bands) * g, -1)
            prof = tf.reduce_sum(tf.maximum(a, 0.0), [2, 3])
            prof = prof / tf.maximum(tf.reduce_sum(prof, 1, keepdims=True), 1e-12)
        joint.append(a.numpy())
        profile.append(prof.numpy())
    del tape
    joint = np.stack(joint, 1)
    return {"joint": joint, "profile": np.stack(profile, 1), "spatial": joint.sum(2),
            "pred": np.stack([p.numpy() for p in preds], 1), "routing": w.numpy()}


def band_integrated_gradients(model, x, d: int, steps: int = 32):
    """IG on the band tensor from the black-image bands; target log p_d(c_hat)."""
    x = tf.convert_to_tensor(x)
    bands = _bands(model, x)
    x_seg, _ = model.segment(x)
    base = tf.stop_gradient(model.bands(tf.fill(tf.shape(x_seg), -1.0)))
    c_hat = tf.argmax(model.forward_from_bands(bands, training=False)[0][d], 1, output_type=tf.int32)
    total = tf.zeros_like(bands)
    for k in range(1, steps + 1):
        fk = base + k / steps * (bands - base)
        with tf.GradientTape() as tape:
            tape.watch(fk)
            q = tf.reduce_sum(tf.gather(tf.nn.log_softmax(model.forward_from_bands(fk, training=False)[0][d], -1),
                                        c_hat, batch_dims=1))
        total += tape.gradient(q, fk)
    a = tf.reduce_sum((bands - base) * total / steps, -1).numpy()       # (b, B, H, W)
    return {"joint": a, "profile": a.sum(axis=(-1, -2)), "pred": c_hat.numpy()}


def band_subset_scores(model, x, d: int, replacement=None):
    """p_d(c_hat | x) for every subset of deleted bands (all 2^B subsets).
    replacement (B, H, W, C): None = zeroing, or the training-mean bands."""
    bands = _bands(model, x).numpy()
    n_b = bands.shape[1]
    rep = np.zeros_like(bands[0]) if replacement is None else np.asarray(replacement, bands.dtype)
    fwd = tf.function(lambda f: tf.nn.softmax(model.forward_from_bands(f, training=False)[0][d], -1),
                      reduce_retracing=True)
    c_hat = fwd(bands).numpy().argmax(1)
    scores = {}
    for r in range(n_b + 1):
        for subset in itertools.combinations(range(n_b), r):
            fb = bands.copy()
            for b in subset:
                fb[:, b] = rep[b]
            p = fwd(fb).numpy()
            scores[frozenset(subset)] = p[np.arange(len(p)), c_hat]
    return scores


def deletion_ratios(scores: dict, ranking):
    """Per-image ratios s(x^(-k)) / s(x), k = 0..B, deleting bands in `ranking` order
    (b, B; most important first). Returns (b, B + 1)."""
    ranking = np.asarray(ranking)
    base = np.maximum(scores[frozenset()], 1e-12)
    n, n_b = ranking.shape
    cols = [np.ones(n)]
    for k in range(1, n_b + 1):
        cols.append(np.array([scores[frozenset(ranking[i, :k].tolist())][i] for i in range(n)]) / base)
    return np.stack(cols, 1)


def random_deletion_ratios(scores: dict, n: int, n_b: int):
    """Exact random reference: average of the ratios over all B! deletion orders."""
    perms = list(itertools.permutations(range(n_b)))
    return sum(deletion_ratios(scores, np.array([p] * n)) for p in perms) / len(perms)


def deletion_auc(ratios):
    """r_k = mean_i ratio_i(k), AUC = (1/B) sum_k (r_{k-1} + r_k) / 2. Lower = more faithful."""
    r = np.asarray(ratios).mean(0)
    return float(((r[:-1] + r[1:]) / 2).mean()), r.tolist()
