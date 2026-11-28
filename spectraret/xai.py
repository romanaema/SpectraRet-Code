"""Sec. 5.7, 6.5, Tables 17-18 - post-hoc comparators of SAM-X, localisation and sanity checks.

Attribution targets (the two protocols of the paper)
    "final"  log p_d(c_hat | x) of the class predicted for the unperturbed image, signed maps
    "dev"    s_d = sum of the sigmoids of the head's logits (development runs)

Input-space methods (gradient through the mask application and LSD; the Stage 1 mask itself
is computed without gradient, as in the model):
    gradient x input (Shrikumar et al., 2017), Integrated Gradients (Sundararajan et al., 2017;
    32 steps, black-image baseline = -1 in the [-1, 1] input), occlusion (Zeiler & Fergus,
    2014; 24 x 24 patches replaced by black).
Development band ranking of spatial methods:  sum_{u,v} h(u, v) sum_c |f_b(u, v, c)|.
Localisation: IoU and pointing game (J. Zhang et al., 2018) against lesion or disc masks,
with an oracle-area threshold (keep 1.5 x the mask's area) or a fraction chosen on a
validation part of the mask set (final-model repeat: 30%).
Reference maps: central disc, random, the Stage 1 mask used as a heat map.
Sanity checks (Adebayo et al., 2018): model randomisation (re-initialised Stage 2 weights)
and label randomisation (a model trained with --shuffle-labels), compared by Spearman rho;
seed-to-seed map stability (Spearman rho) and band-ranking stability (Kendall tau).
All maps are numpy arrays (b, H, W).
"""
from __future__ import annotations

import time

import numpy as np
import tensorflow as tf

from .segmentation import apply_stage1_mask


# ---------------------------------------------------------------------------------------
# differentiable forward from the input image
# ---------------------------------------------------------------------------------------
def _seg(model, x):
    return None if model.seg is None else tf.stop_gradient(model.seg(x, training=False))


def forward_input(model, x, seg_logits=None):
    """Logits with gradient w.r.t. x (Stage 1 mask fixed, computed without gradient)."""
    if model.seg is not None:
        seg_logits = _seg(model, x) if seg_logits is None else seg_logits
        x = apply_stage1_mask(x, seg_logits, model.cfg.mask_mode, model.cfg.mask_threshold)
    return model.forward_from_bands(model.bands(x), training=False)[0]


def target_score(logits_d, target: str, c_hat=None):
    if target == "final":
        return tf.gather(tf.nn.log_softmax(logits_d, -1), c_hat, batch_dims=1)
    if target == "dev":
        return tf.reduce_sum(tf.sigmoid(logits_d), 1)
    raise ValueError("target must be final or dev")


def predicted_class(model, x, d):
    return tf.argmax(model(x, training=False)["logits"][d], 1, output_type=tf.int32)


def grad_x_input(model, x, d, target: str = "final"):
    """Spatial map (b, H, W): sum over colour channels of x * d score / d x."""
    x = tf.convert_to_tensor(x)
    c_hat, seg = predicted_class(model, x, d), _seg(model, x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        s = tf.reduce_sum(target_score(forward_input(model, x, seg)[d], target, c_hat))
    return tf.reduce_sum(x * tape.gradient(s, x), -1).numpy()


def integrated_gradients(model, x, d, steps: int = 32, target: str = "final", baseline=None):
    """Input-space IG from the black image (-1 in [-1, 1]) by default; (b, H, W)."""
    x = tf.convert_to_tensor(x)
    c_hat, seg = predicted_class(model, x, d), _seg(model, x)
    base = tf.fill(tf.shape(x), -1.0) if baseline is None else tf.convert_to_tensor(baseline)
    total = tf.zeros_like(x)
    for k in range(1, steps + 1):
        xk = base + k / steps * (x - base)
        with tf.GradientTape() as tape:
            tape.watch(xk)
            s = tf.reduce_sum(target_score(forward_input(model, xk, seg)[d], target, c_hat))
        total += tape.gradient(s, xk)
    return tf.reduce_sum((x - base) * total / steps, -1).numpy()


def occlusion(model, x, d, patch: int = 24, stride: int | None = None, target: str = "final", fill: float = -1.0):
    """Score drop when a patch is replaced by black; (b, H, W) averaged over the patches
    covering each pixel."""
    x = np.asarray(x, np.float32)
    stride = stride or patch
    xt = tf.constant(x)
    c_hat, seg = predicted_class(model, xt, d), _seg(model, xt)
    score = tf.function(lambda z: target_score(forward_input(model, z, seg)[d], target, c_hat), reduce_retracing=True)
    base = score(xt).numpy()
    b, h, w, _ = x.shape
    heat, count = np.zeros((b, h, w)), np.zeros((1, h, w))
    for top in range(0, h, stride):
        for left in range(0, w, stride):
            xo = x.copy()
            xo[:, top:top + patch, left:left + patch] = fill
            drop = base - score(tf.constant(xo)).numpy()
            heat[:, top:top + patch, left:left + patch] += drop[:, None, None]
            count[:, top:top + patch, left:left + patch] += 1
    return heat / np.maximum(count, 1)


def samx_spatial(model, x, d, form: str = "final"):
    from .samx import samx
    return samx(model, x, form)["spatial"][:, d]


def band_ranking_from_spatial(heat, bands):
    """Development rule for spatial methods: score_b = sum_{u,v} h(u, v) sum_c |f_b(u, v, c)|.
    heat (b, H, W), bands (b, B, H, W, C) -> scores (b, B) (favours high-energy bands)."""
    return (np.asarray(heat)[:, None] * np.abs(np.asarray(bands)).sum(-1)).sum(axis=(-1, -2))


# ---------------------------------------------------------------------------------------
# reference maps
# ---------------------------------------------------------------------------------------
def central_disc_map(h: int, w: int, radius: float = 0.25):
    """Disc of the given radius (fraction of the side) at the image centre, soft edge."""
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    r = np.sqrt(xx ** 2 + yy ** 2) / 2
    return 1 / (1 + np.exp(-(radius - r) * 40))


def random_map(b: int, h: int, w: int, seed: int = 0, smooth: int = 9):
    from scipy.ndimage import uniform_filter
    m = np.random.default_rng(seed).random((b, h, w))
    return uniform_filter(m, size=(1, smooth, smooth), mode="nearest")


def stage1_mask_map(model, x, channels=None):
    """Stage 1 probabilities (max over the given channels) used as a heat map."""
    p = tf.sigmoid(model.seg(tf.convert_to_tensor(x), training=False)).numpy()
    if channels is not None:
        p = p[..., list(channels)]
    return p.max(-1)


# ---------------------------------------------------------------------------------------
# localisation metrics
# ---------------------------------------------------------------------------------------
def resize_map(heat, size):
    heat = np.asarray(heat, np.float32)
    if heat.shape[-2:] == tuple(size):
        return heat
    return tf.image.resize(heat[..., None], size, method="bilinear").numpy()[..., 0]


def topk_mask(heat, k: int):
    flat = heat.ravel()
    k = int(min(max(k, 1), flat.size))
    thr = np.partition(flat, flat.size - k)[flat.size - k]
    return heat >= thr


def iou(pred, gt):
    union = (pred | gt).sum()
    return (pred & gt).sum() / union if union else float("nan")


def oracle_area_iou(heat, gt, factor: float = 1.5):
    """Keep the factor x area(gt) highest pixels of the map (development protocol)."""
    return iou(topk_mask(heat, int(round(factor * gt.sum()))), gt)


def fraction_iou(heat, gt, frac: float):
    return iou(topk_mask(heat, int(round(frac * heat.size))), gt)


def pointing_game(heat, gt, tolerance: int = 0):
    """Hit when the map's maximum lies on (or within `tolerance` pixels of) the mask."""
    if gt.sum() == 0:
        return float("nan")
    y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
    if tolerance <= 0:
        return float(gt[y, x])
    return float(gt[max(0, y - tolerance):y + tolerance + 1, max(0, x - tolerance):x + tolerance + 1].any())


def choose_fraction(maps, masks, grid=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)):
    """Pixel fraction maximising the mean IoU on the validation part of a mask set."""
    best, best_v = grid[0], -1.0
    for f in grid:
        v = np.nanmean([fraction_iou(h, g, f) for h, g in zip(maps, masks)])
        if v > best_v:
            best, best_v = f, v
    return best, best_v


def localisation_scores(heats, masks, mode: str = "oracle", frac: float | None = None, tolerance: int = 0,
                        sign: str = "pos"):
    """Per-image IoU and pointing-game hits. heats (n, h, w) any resolution; masks (n, H, W) bool.
    sign: pos (evidence for the predicted class) | abs."""
    ious, hits = [], []
    for h, g in zip(heats, masks):
        h = resize_map(h, g.shape)
        h = np.maximum(h, 0) if sign == "pos" else np.abs(h)
        ious.append(oracle_area_iou(h, g) if mode == "oracle" else fraction_iou(h, g, frac))
        hits.append(pointing_game(h, g, tolerance))
    return np.array(ious, float), np.array(hits, float)


# ---------------------------------------------------------------------------------------
# sanity and stability checks
# ---------------------------------------------------------------------------------------
def spearman_maps(a, b):
    """Mean Spearman rank correlation between paired maps (absolute values, Adebayo et al.)."""
    from scipy.stats import spearmanr
    return np.array([spearmanr(np.abs(np.asarray(x).ravel()), np.abs(np.asarray(y).ravel())).correlation
                     for x, y in zip(a, b)], float)


def kendall_rankings(a, b):
    """Kendall tau between paired band rankings / profiles."""
    from scipy.stats import kendalltau
    return np.array([kendalltau(np.asarray(x), np.asarray(y)).correlation for x, y in zip(a, b)], float)


def randomised_copy(model, seed: int = 0):
    """Model randomisation: a fresh model of the same configuration whose Stage 2 trainable
    weights keep their random initialisation, while the fixed Stage 1, the frozen ImageNet
    CNN and all non-trainable statistics are copied from the trained model. The seed is offset
    so the fresh initialisation cannot coincide with the trained model's own."""
    import keras

    from .model import SpectraRet
    keras.utils.set_random_seed(seed + 10007)
    fresh = SpectraRet(model.cfg).build_all()
    trained = {id(v) for v in model.trainable_weights}
    for v_new, v_old in zip(fresh.weights, model.weights):
        if id(v_old) not in trained:
            v_new.assign(v_old)
    return fresh


def time_method(fn, *args, repeats: int = 1):
    """CPU milliseconds per image of an attribution call on a batch."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(*args)
    return out, 1000 * (time.perf_counter() - t0) / (repeats * len(args[1]))
