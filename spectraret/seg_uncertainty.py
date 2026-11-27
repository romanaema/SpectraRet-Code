"""Sec. 7.3 (last paragraph) - MC dropout in the Stage 1 decoder.

The Stage 1 checkpoint is loaded into the decoder variant with a Dropout2d layer after the
refinement convolutions (segmentation.ModifiedDeepLabV3Plus(mc_dropout=p)); only the dropout
layers are switched to training mode for T = 30 passes (BatchNorm statistics stay fixed).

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

import numpy as np
import torch
import torch.nn as nn

from .data import SegDataset, loader, read_csv, split_rows
from .metrics import auroc
from .segmentation import ModifiedDeepLabV3Plus


def enable_mc_dropout(net):
    net.eval()
    for m in net.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
    return net


def _dice(pred, gt):
    s = pred.sum() + gt.sum()
    return float(2 * (pred & gt).sum() / s) if s > 0 else float("nan")


def run_seg_uncertainty(args):
    """args: seg_ckpt, csv (seg CSV), split, p, passes, image_size, batch, device, out, seed,
    max_pixels, refer."""
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    net = ModifiedDeepLabV3Plus(pretrained=False, mc_dropout=args.p)
    net.load_state_dict(torch.load(args.seg_ckpt, map_location="cpu", weights_only=True)["state"])
    net.to(device)
    rows = split_rows(read_csv(args.csv), args.split)
    dl = loader(SegDataset(rows, args.image_size), args.batch, False)
    rng = np.random.default_rng(args.seed)
    pix_var, pix_ent, pix_wrong = [], [], []
    img_unc, dice_single, dice_mc = [], [], []
    t_single = t_mc = 0.0
    with torch.no_grad():
        for x, t, s in dl:
            x = x.to(device)
            net.eval()
            t0 = time.perf_counter()
            p1 = torch.sigmoid(net(x)).cpu()
            t_single += time.perf_counter() - t0
            enable_mc_dropout(net)
            t0 = time.perf_counter()
            mc = torch.stack([torch.sigmoid(net(x)).cpu() for _ in range(args.passes)])
            t_mc += time.perf_counter() - t0
            mean, var = mc.mean(0), mc.var(0, unbiased=False)
            sup = s.bool()
            for i in range(len(x)):
                c = sup[i]
                if not c.any():
                    continue
                gt = t[i][c] > 0.5
                m_i, v_i, p_i = mean[i][c], var[i][c], p1[i][c]
                wrong = (m_i >= 0.5) != gt
                ent = -(p_i.clamp(1e-6, 1 - 1e-6) * p_i.clamp(1e-6, 1 - 1e-6).log()
                        + (1 - p_i).clamp(1e-6, 1) * (1 - p_i).clamp(1e-6, 1).log())
                flat = np.arange(gt.numel())
                if gt.numel() > args.max_pixels // max(len(rows), 1):
                    flat = rng.choice(gt.numel(), max(args.max_pixels // max(len(rows), 1), 1), replace=False)
                pix_var.append(v_i.flatten()[flat].numpy())
                pix_ent.append(ent.flatten()[flat].numpy())
                pix_wrong.append(wrong.flatten()[flat].numpy())
                img_unc.append(float(v_i.mean()))
                dice_single.append(_dice(p_i >= 0.5, gt))
                dice_mc.append(_dice(m_i >= 0.5, gt))
    pv, pe, pw = np.concatenate(pix_var), np.concatenate(pix_ent), np.concatenate(pix_wrong)
    unc, ds, dm = np.array(img_unc), np.array(dice_single), np.array(dice_mc)
    ok = np.isfinite(ds)
    from scipy.stats import spearmanr
    order = np.argsort(unc[ok])
    keep = order[:int(round((1 - args.refer) * ok.sum()))]
    dice_ok = ds[ok]
    gains = []
    g = np.random.default_rng(args.seed)
    for _ in range(2000):                               # bootstrap of the referral gain over images
        idx = g.integers(0, ok.sum(), ok.sum())
        o = idx[np.argsort(unc[ok][idx])][:int(round((1 - args.refer) * len(idx)))]
        gains.append(dice_ok[o].mean() - dice_ok[idx].mean())
    report = {"n_images": int(ok.sum()), "passes": args.passes, "dropout": args.p,
              "pixel_error_auroc_mc_variance": auroc(pv, pw.astype(bool)),
              "pixel_error_auroc_single_pass_entropy": auroc(pe, pw.astype(bool)),
              "spearman_uncertainty_vs_dice": float(spearmanr(unc[ok], ds[ok]).correlation),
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
