"""Sec. 6.1 (ii)-(iii), Tables 7 and 9 - fine-tuned transformers and disease-specific methods.

One model per disease, trained end to end: AdamW lr 3e-5, weight decay 1e-4, cosine
schedule, random flips, early stopping on validation QWK (patience 8), 18-25 epochs, batch
size model dependent. Input size: SwinECAT 256, the others 224; for DR, MedViT V2 128 and
MSTNet 96.

    swinecat     standalone SwinECAT (Gu et al., 2025) on the raw image - the matched reference
                 run on the same folds and seeds as SpectraRet (5 folds x 2 seeds). It is the
                 SwinECAT stream of SpectraRet with a k-way projection, fed the same [-1, 1] input.
    medvit_v2    MedViT V2 (Manzari et al., 2025), from scratch
    mstnet       MSTNet (Wei et al., 2025), DR
    aesnet       AES-Net (D. Das et al., 2024), glaucoma
    xvamd        XV-AMD (El-Khalek et al., 2025), AMD: ImageNet ViT-B/16 fine-tuned (85.8 M)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DISEASES, N_CLASSES
from ..data import GradeDataset, loader, read_csv, row_grades, split_rows
from ..metrics import grading_report, qwk
from ..swinecat_stream import SwinECATStream
from .frozen_cnn import ImageNetNorm

DEFAULT_SIZE = {"swinecat": 256, "medvit_v2": 224, "mstnet": 96, "aesnet": 224, "xvamd": 224}
DR_SIZE = {"medvit_v2": 128, "mstnet": 96}
DEFAULT_BATCH = {"swinecat": 16, "medvit_v2": 16, "mstnet": 32, "aesnet": 16, "xvamd": 16}
PRIMARY_DISEASE = {"mstnet": "DR", "aesnet": "Glaucoma", "xvamd": "AMD"}


class Normalised(nn.Module):
    def __init__(self, net, imagenet: bool = True):
        super().__init__()
        self.norm = ImageNetNorm() if imagenet else nn.Identity()
        self.net = net

    def forward(self, x):
        return self.net(self.norm(x))


def build_finetune_model(name: str, n_classes: int, pretrained: bool = True, size: int | None = None):
    name = name.lower()
    if name == "swinecat":
        return SwinECATStream(dim=n_classes, size=size or 256, pretrained=pretrained)  # proj = classifier
    if name == "medvit_v2":
        from .medvit_v2 import MedViTV2
        return Normalised(MedViTV2(n_classes))
    if name == "mstnet":
        from .mstnet import MSTNet
        return Normalised(MSTNet(n_classes, size=size or 96))
    if name == "aesnet":
        from .aesnet import AESNet
        return Normalised(AESNet(n_classes, pretrained))
    if name == "xvamd":
        from torchvision.models import ViT_B_16_Weights, vit_b_16
        m = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.heads = nn.Linear(m.hidden_dim, n_classes)
        return Normalised(m)
    raise ValueError(f"unknown model {name}; choose from {sorted(DEFAULT_SIZE)}")


@torch.no_grad()
def _predict(model, dl, device, d):
    model.eval()
    probs, ys = [], []
    for x, y, _ in dl:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y[:, d])
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def train_finetune(args):
    """args: csv, out, model, seed, device, batch, workers, epochs, patience, diseases,
    image_size (optional), no_pretrained."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    rows = read_csv(args.csv)
    parts = {s: split_rows(rows, s) for s in ("train", "val", "test")}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    diseases = getattr(args, "diseases", None) or ([PRIMARY_DISEASE[args.model]] if args.model in PRIMARY_DISEASE
                                                  else list(DISEASES))
    report = {"arm": args.model, "seed": args.seed, "test": {}}
    n_te = len(parts["test"])
    pred_arrays = {}
    for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
        if name not in diseases:
            continue
        sel = {s: [r for r in parts[s] if row_grades(r)[d] is not None] for s in parts}
        if not sel["train"] or not sel["val"]:
            continue
        size = getattr(args, "image_size", None) or (DR_SIZE.get(args.model) if name == "DR" else None) \
            or DEFAULT_SIZE[args.model]
        batch = args.batch or DEFAULT_BATCH[args.model]
        model = build_finetune_model(args.model, k, not getattr(args, "no_pretrained", False), size).to(device)
        tr = loader(GradeDataset(sel["train"], size, True, aug="flips"), batch, True, args.workers)
        va = loader(GradeDataset(sel["val"], size), batch, False, args.workers)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs * len(tr), 1))
        best, wait, log = -1e9, 0, []
        ckpt = out_dir / f"best_{name}.pt"
        for ep in range(1, args.epochs + 1):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y, _ in tr:
                loss = F.cross_entropy(model(x.to(device)), y[:, d].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot, n = tot + float(loss) * len(x), n + len(x)
            p, yv = _predict(model, va, device, d)
            score = qwk(yv, p.argmax(1), k)
            log.append({"disease": name, "epoch": ep, "loss": tot / max(n, 1), "val_qwk": score,
                        "sec": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
            if score > best:
                best, wait = score, 0
                torch.save(model.state_dict(), ckpt)
            else:
                wait += 1
                if wait >= args.patience:
                    break
        (out_dir / f"train_log_{name}.json").write_text(json.dumps(log, indent=1))
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        report[f"best_val_qwk_{name}"] = best
        if sel["test"]:
            te = loader(GradeDataset(sel["test"], size), batch, False, args.workers)
            probs, yt = _predict(model, te, device, d)
            report["test"][name] = grading_report(yt, probs, k)
            idx = [i for i, r in enumerate(parts["test"]) if row_grades(r)[d] is not None]
            full = np.full((n_te, k), np.nan, np.float32)
            full[idx] = probs
            pred_arrays[f"probs_{name}"] = full
    if n_te:
        y = np.array([[g if g is not None else 0 for g in row_grades(r)] for r in parts["test"]])
        m = np.array([[g is not None for g in row_grades(r)] for r in parts["test"]])
        np.savez_compressed(out_dir / "test_predictions.npz", y=y, m=m,
                            image=np.array([r["image"] for r in parts["test"]]), **pred_arrays)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({n: v["qwk"] for n, v in report["test"].items()}))
    return report
