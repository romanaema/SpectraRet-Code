"""Sec. 7.3 (last paragraph) - MC dropout in the Stage 1 decoder.

The Stage 1 checkpoint is loaded into the decoder variant with a spatial-dropout layer after
the refinement convolutions (segmentation.ModifiedDeepLabV3Plus(mc_dropout=p)); only that
layer is kept on for T = 30 passes (BatchNorm statistics stay fixed).

    pixel level   AUROC of the MC variance for separating wrong from correct pixels, against
                  the single-pass binary entropy (supervised channels, threshold 0.5)
    image level   Spearman rho between mean pixel variance and per-image Dice; mean Dice of the
                  rest after referring the 10% most uncertain images (bootstrap interval of the
                  gain); Dice of the MC mean map against the single pass
    cost          time of 30 decoder passes relative to one
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .data import SegDataset, loader, read_csv, split_rows
from .metrics import auroc
from .segmentation import ModifiedDeepLabV3Plus


def _dice(pred, gt):
    s = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / s) if s > 0 else float("nan")


def run_seg_uncertainty(args):
    """args: seg_ckpt, csv (seg CSV), split, p, passes, image_size, batch, out, seed,
    max_pixels, refer."""
    keras.utils.set_random_seed(args.seed)
    net = ModifiedDeepLabV3Plus(args.image_size, pretrained=False, mc_dropout=args.p)
    net(tf.zeros((1, args.image_size, args.image_size, 3)))
    net.load_weights(str(args.seg_ckpt))
    rows = split_rows(read_csv(args.csv), args.split)
    rng = np.random.default_rng(args.seed)
    per_img = max(args.max_pixels // max(len(rows), 1), 1)
    pix_var, pix_ent, pix_wrong = [], [], []
    img_unc, dice_single, dice_mc = [], [], []
    t_single = t_mc = 0.0
    for x, t, s in loader(SegDataset(rows, args.image_size), args.batch, False):
        net.dec_drop.always_on = False
        t0 = time.perf_counter()
        p1 = tf.sigmoid(net(x, training=False)).numpy()
        t_single += time.perf_counter() - t0
        net.dec_drop.always_on = True
        t0 = time.perf_counter()
        mc = np.stack([tf.sigmoid(net(x, training=False)).numpy() for _ in range(args.passes)])
        t_mc += time.perf_counter() - t0
        net.dec_drop.always_on = False
        mean, var = mc.mean(0), mc.var(0)
        for i in range(len(x)):
            c = s[i] > 0
            if not c.any():
                continue
            gt = t[i][..., c] > 0.5
            m_i, v_i, p_i = mean[i][..., c], var[i][..., c], p1[i][..., c]
            wrong = (m_i >= 0.5) != gt
            pc = np.clip(p_i, 1e-6, 1 - 1e-6)
            ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
            flat = np.arange(gt.size) if gt.size <= per_img else rng.choice(gt.size, per_img, replace=False)
            pix_var.append(v_i.ravel()[flat])
            pix_ent.append(ent.ravel()[flat])
            pix_wrong.append(wrong.ravel()[flat])
            img_unc.append(float(v_i.mean()))
            dice_single.append(_dice(p_i >= 0.5, gt))
            dice_mc.append(_dice(m_i >= 0.5, gt))
    pv, pe, pw = np.concatenate(pix_var), np.concatenate(pix_ent), np.concatenate(pix_wrong)
    unc, ds, dm = np.array(img_unc), np.array(dice_single), np.array(dice_mc)
    ok = np.isfinite(ds)
    from scipy.stats import spearmanr
    dice_ok, unc_ok = ds[ok], unc[ok]
    keep = np.argsort(unc_ok)[:int(round((1 - args.refer) * ok.sum()))]
    g, gains = np.random.default_rng(args.seed), []
    for _ in range(2000):                               # bootstrap of the referral gain over images
        idx = g.integers(0, ok.sum(), ok.sum())
        o = idx[np.argsort(unc_ok[idx])][:int(round((1 - args.refer) * len(idx)))]
        gains.append(dice_ok[o].mean() - dice_ok[idx].mean())
    report = {"n_images": int(ok.sum()), "passes": args.passes, "dropout": args.p,
              "pixel_error_auroc_mc_variance": auroc(pv, pw.astype(bool)),
              "pixel_error_auroc_single_pass_entropy": auroc(pe, pw.astype(bool)),
              "spearman_uncertainty_vs_dice": float(spearmanr(unc_ok, dice_ok).correlation),
              "mean_dice_single_pass": float(np.nanmean(ds)), "mean_dice_mc_mean_map": float(np.nanmean(dm)),
              f"dice_gain_referring_{int(args.refer * 100)}pct": {
                  "mean": float(dice_ok[keep].mean() - dice_ok.mean()),
                  "ci": [float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))]},
              "time_overhead_mc_vs_single": float(t_mc / max(t_single, 1e-9))}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "seg_uncertainty.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report
