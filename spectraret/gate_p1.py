"""Gate P1 (Sec. 6.3, Table 11) - should the decomposition be learnable?

A small four-layer CNN trained from scratch at 160 x 160 pixels reads either the raw image
(3 channels) or the four LSD band images stacked along the channels (12 channels), with
fixed db4 filters or learnable predict / update filters trained jointly. The three
disease heads share the CNN and are trained with the masked loss of Eq. (4). The paper ran
three folds and one seed (three runs per arm).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import DISEASES, N_CLASSES
from .data import GradeDataset, loader, read_csv, split_rows
from .losses import masked_ce
from .lsd import LSD
from .train import grading_metrics, predict_logits, save_predictions, set_seed

MODES = ("raw", "fixed", "learnable")


class SmallCNN(nn.Module):
    """Four conv blocks (3 x 3 conv, BatchNorm, ReLU, 2 x 2 max-pool), global average pooling,
    one linear head per disease."""

    def __init__(self, mode: str = "fixed", widths=(32, 64, 128, 256), n_bands: int = 4):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.lsd = None if mode == "raw" else LSD(n_bands, 9, learnable=(mode == "learnable"))
        cin = 3 if mode == "raw" else 3 * n_bands
        layers = []
        for w in widths:
            layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            cin = w
        self.features = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(cin, k) for k in N_CLASSES])

    def forward(self, x):
        if self.lsd is not None:
            x = self.lsd(x).flatten(1, 2)               # (b, B * C, H, W)
        h = self.features(x).mean(dim=(2, 3))
        return [head(h) for head in self.heads]


def train_gate_p1(args):
    """args: csv, out, mode, seed, device, batch, workers, epochs, patience, min_gain, image_size."""
    set_seed(args.seed)
    device = torch.device(args.device)
    size = getattr(args, "image_size", None) or 160
    rows = read_csv(args.csv)
    tr = loader(GradeDataset(split_rows(rows, "train"), size, True), args.batch, True, args.workers)
    va = loader(GradeDataset(split_rows(rows, "val"), size), args.batch, False, args.workers)
    te_rows = split_rows(rows, "test")
    model = SmallCNN(args.mode).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1e9, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m in tr:
            loss = masked_ce(model(x.to(device)), y.to(device), m.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + float(loss) * len(x), n + len(x)
        val = grading_metrics(*predict_logits(model, va, device)[:3])
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_mean_qwk": val["mean_qwk"], "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if val["mean_qwk"] > best + args.min_gain:
            best, wait = val["mean_qwk"], 0
            torch.save({"mode": args.mode, "state": model.state_dict()}, out_dir / "best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["state"])
    report = {"arm": f"gate_p1_{args.mode}", "mode": args.mode, "image_size": size, "best_val_mean_qwk": best,
              "seed": args.seed}
    if te_rows:
        te = loader(GradeDataset(te_rows, size), args.batch, False, args.workers)
        logits, y, m = predict_logits(model, te, device)
        report["test"] = grading_metrics(logits, y, m)
        save_predictions(out_dir / "test_predictions.npz", logits, y, m, te_rows)
        print(json.dumps({d: report["test"][d]["qwk"] for d in DISEASES if d in report["test"]}))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report


def n_params(mode: str):
    m = SmallCNN(mode)
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":                              # quick shape check
    for mode in MODES:
        net = SmallCNN(mode)
        out = net(torch.rand(2, 3, 160, 160) * 2 - 1)
        print(mode, [tuple(o.shape) for o in out], n_params(mode), np.round(float(out[0].sum()), 4))
