"""Sec. 3.2, Table 2 - linear probe on frozen MobileNetV2 features (dataset screening).

Before any model comparison the probe asked whether a grading folder carries a learnable
signal: ImageNet MobileNetV2 (frozen, global-average-pooled 1280-d features) followed by a
multinomial logistic regression, four folds grouped by file stem, QWK of the pooled
out-of-fold predictions. It is run per source and, for BMRD, per collection centre ("BMRD
ranges represent centre-specific results"). A low probe score does not prove poor images
or wrong labels; it may also reflect acquisition differences or the feature extractor.

Input CSV: the inventory format of cohort.py (image, source, task, label [, centre]); a
`grade` column (0-based) overrides the Table 4 encoding, e.g. for the four-folder layouts
of the obtained APTOS-2019 / FGADR / REFUGE grading folders.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .backbones import mobilenet_v2
from .cohort import encode_label, file_stem, read_inventory, stratified_group_kfold
from .data import load_rgb
from .metrics import qwk

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def mobilenet_features(paths, size: int = 224, batch: int = 32, device="cpu", pretrained: bool = True):
    net = mobilenet_v2(pretrained).features.to(device).eval()
    feats = []
    for s in range(0, len(paths), batch):
        x = torch.from_numpy(np.stack([load_rgb(p, size) for p in paths[s:s + batch]])).permute(0, 3, 1, 2) / 255.0
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
        feats.append(net(x).mean(dim=(2, 3)).cpu().numpy())
    return np.concatenate(feats) if feats else np.zeros((0, 1280), np.float32)


def grade_of(row):
    if row.get("grade", "") != "":
        return int(float(row["grade"]))
    try:
        return encode_label(row["source"], row["label"])
    except KeyError:
        return int(float(row["label"]))


def linear_probe(feats, y, groups, n_folds: int = 4, seed: int = 0, C: float = 1.0):
    """Out-of-fold predictions of a standardised multinomial logistic regression; folds are
    grouped by `groups` and stratified on y."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    by_group = defaultdict(Counter)
    for g, t in zip(groups, y):
        by_group[g][int(t)] += 1
    fold_of = stratified_group_kfold(by_group, n_folds, seed)
    folds = np.array([fold_of[g] for g in groups])
    pred = np.full(len(y), -1)
    for f in range(n_folds):
        te, tr = folds == f, folds != f
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        clf.fit(feats[tr], y[tr])
        pred[te] = clf.predict(feats[te])
    return pred, folds


def main(args):
    rows = read_inventory(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "mobilenet_features.npz"
    paths = [r["image"] for r in rows]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["paths"]) == paths:
            feats = z["feats"]
            print(f"cached features of {len(paths)} images")
        else:
            feats = None
    else:
        feats = None
    if feats is None:
        feats = mobilenet_features(paths, args.image_size, args.batch, args.device)
        np.savez_compressed(cache, feats=feats, paths=np.array(paths))
    subsets = defaultdict(list)
    for i, r in enumerate(rows):
        key = r["source"] + (f" / centre {r['centre']}" if r.get("centre") else "")
        subsets[key].append(i)
    report = {}
    for key, idx in sorted(subsets.items()):
        idx = np.array(idx)
        y = np.array([grade_of(rows[i]) for i in idx])
        k = int(max(y.max() + 1, 2))
        groups = [file_stem(rows[i]["image"]) for i in idx]
        pred, folds = linear_probe(feats[idx], y, groups, args.folds, args.seed)
        ok = pred >= 0
        per_fold = [qwk(y[(folds == f) & ok], pred[(folds == f) & ok], k)
                    for f in range(args.folds) if ((folds == f) & ok).any()]
        report[key] = {"n": int(len(idx)), "class_counts": np.bincount(y, minlength=k).tolist(),
                       "probe_qwk": qwk(y[ok], pred[ok], k), "fold_qwk_mean": float(np.mean(per_fold)),
                       "fold_qwk_sd": float(np.std(per_fold))}
        print(f"{key:40s} n={len(idx):5d}  probe QWK {report[key]['probe_qwk']:+.3f} "
              f"(folds {report[key]['fold_qwk_mean']:+.3f} +- {report[key]['fold_qwk_sd']:.3f})")
    (out_dir / "probe.json").write_text(json.dumps(report, indent=1))
    return report
