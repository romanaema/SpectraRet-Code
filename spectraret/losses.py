"""Losses: masked cross-entropy (Eq. 4) for Stage 2, masked BCE + Dice for Stage 1, and the
development terms (CORAL, routing entropy, faithfulness). Written with masks instead of
boolean indexing so that they trace into a tf.function with static shapes."""
from __future__ import annotations

import tensorflow as tf

from .config import Config
from .dsr import routing_entropy
from .heads import coral_loss


def _get(out, key):
    return out[key] if isinstance(out, dict) else getattr(out, key)


def masked_ce(logits_list, y, mask):
    """Cross-entropy averaged over the labelled (image, disease) pairs; mask (b, D) bool."""
    total, n = 0.0, 0.0
    for d, lg in enumerate(logits_list):
        m = tf.cast(mask[:, d], lg.dtype)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.cast(y[:, d], tf.int32), logits=lg)
        total += tf.reduce_sum(ce * m)
        n += tf.reduce_sum(m)
    return total / tf.maximum(n, 1.0)


def masked_coral(model, embedding, y, mask, training=True):
    """CORAL loss averaged over the labelled (image, disease) pairs."""
    total, n = 0.0, 0.0
    for d, head in enumerate(model.heads):
        m = tf.cast(mask[:, d], embedding.dtype)
        total += tf.reduce_sum(coral_loss(head.cumulative_logits(embedding[:, d], training), y[:, d]) * m)
        n += tf.reduce_sum(m)
    return total / tf.maximum(n, 1.0)


def faithfulness_loss(model, out, top_k: int = 2, training=True):
    """Implemented but never activated in the paper (Sec. 5.6), because it needs a
    non-uniform router. The prediction from the evidence re-formed with only the top-k
    routed bands of each disease should match the full prediction:
        L = mean_d KL( p_d(e_d) || p_d(e_d^top-k) ).
    (The paper does not give the formula; this is our implementation of its stated aim.)"""
    w, z = _get(out, "routing"), _get(out, "tokens")              # (b, D, B), (b, B, dim)
    thresh = tf.math.top_k(w, top_k).values[..., -1:]
    w_top = tf.where(w >= thresh, w, tf.zeros_like(w))
    w_top = w_top / tf.maximum(tf.reduce_sum(w_top, -1, keepdims=True), 1e-8)
    e_top = tf.matmul(w_top, z)
    loss = 0.0
    for d, head in enumerate(model.heads):
        p_full = tf.nn.log_softmax(_get(out, "logits")[d], -1)
        p_top = tf.nn.log_softmax(head(e_top[:, d], training=training), -1)
        loss += tf.reduce_mean(tf.reduce_sum(tf.exp(p_full) * (p_full - p_top), -1))
    return loss / len(model.heads)


def spectraret_loss(out, y, mask, cfg: Config, model=None, training=True):
    """Masked CE (or CORAL) + reconstruction check (zero up to rounding) + routing entropy
    (learned DSR) + faithfulness (learned DSR, weight 0 by default)."""
    if cfg.head == "coral":
        if model is None:
            raise ValueError("the CORAL loss needs the model (its cumulative logits)")
        loss = masked_coral(model, _get(out, "embedding"), y, mask, training)
    else:
        loss = masked_ce(_get(out, "logits"), y, mask)
    if not cfg.raw_control and cfg.lambda_recon > 0:
        recon = _get(out, "segmented") - tf.reduce_sum(_get(out, "bands"), axis=1)
        loss += cfg.lambda_recon * tf.reduce_mean(tf.square(recon))
    if cfg.dsr == "learned" and cfg.lambda_sparsity > 0:
        loss += cfg.lambda_sparsity * routing_entropy(_get(out, "routing"))
    if cfg.dsr == "learned" and cfg.lambda_faith > 0:
        if model is None:
            raise ValueError("the faithfulness loss needs the model (its heads)")
        loss += cfg.lambda_faith * faithfulness_loss(model, out, cfg.faith_top_k, training)
    return loss


def masked_seg_terms(logits, target, sup, smooth: float = 1.0):
    """(BCE, 1 - soft Dice) on the annotated (image, channel) pairs; channels-last logits and
    target (b, H, W, C), sup (b, C) = 1 where channel c of image i was annotated."""
    sup = tf.cast(sup, logits.dtype)
    m = sup[:, None, None, :]
    bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=logits), axis=[1, 2])
    bce = tf.reduce_sum(bce * sup) / tf.maximum(tf.reduce_sum(sup), 1e-6)
    p = tf.sigmoid(logits)
    inter = tf.reduce_sum(p * target * m, axis=[0, 1, 2])
    denom = tf.reduce_sum((p + target) * m, axis=[0, 1, 2])
    dice = (2 * inter + smooth) / (denom + smooth)
    valid = tf.cast(tf.reduce_sum(sup, 0) > 0, logits.dtype)
    return bce, tf.reduce_sum((1 - dice) * valid) / tf.maximum(tf.reduce_sum(valid), 1e-6)


def masked_seg_loss(logits, target, sup, smooth: float = 1.0):
    bce, dice_loss = masked_seg_terms(logits, target, sup, smooth)
    return bce + dice_loss
