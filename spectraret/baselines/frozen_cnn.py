"""Sec. 6.1 (i), Table 9 - ten ImageNet CNNs as frozen feature extractors with a 2-layer head.

224 x 224 input, ImageNet weights frozen, global-average-pooled features, head
Linear(F, 256) -> ReLU -> Dropout(0.4) -> Linear(256, k); one model per disease; Adam
lr 1e-3, batch 32, up to 40 epochs, early stopping on validation QWK (patience 8); no
augmentation, because the head is trained on cached frozen features (Table 7).

The paper ran these in TensorFlow / Keras; here they are the torchvision ImageNet models
(timm for Xception and Inception-ResNet-v2, which torchvision lacks), with ImageNet
mean / std normalisation.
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

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ImageNetNorm(nn.Module):
    """[-1, 1] input -> ImageNet mean / std normalisation."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", MEAN.clone())
        self.register_buffer("std", STD.clone())

    def forward(self, x):
        return ((x + 1) / 2 - self.mean) / self.std


class Pooled(nn.Module):
    """Convolutional trunk + optional post-trunk module + global average pooling."""

    def __init__(self, trunk, post=None):
        super().__init__()
        self.trunk, self.post = trunk, post or nn.Identity()

    def forward(self, x):
        return self.post(self.trunk(x)).mean(dim=(2, 3))


def build_frozen_backbone(name: str, pretrained: bool = True):
    """-> (module mapping ImageNet-normalised (b, 3, 224, 224) to (b, F), F)."""
    name = name.lower()
    if name in ("xception", "inception_resnet_v2"):
        try:
            import timm
        except ImportError as exc:
            raise SystemExit(f"{name} needs timm (pip install timm)") from exc
        tname = "legacy_xception" if name == "xception" and "legacy_xception" in timm.list_models() else name
        m = timm.create_model(tname, pretrained=pretrained, num_classes=0)
        return m, m.num_features
    import torchvision.models as tvm
    w = tvm.get_model_weights(name).DEFAULT if pretrained else None
    if name == "vgg16":
        return Pooled(tvm.vgg16(weights=w).features), 512
    if name in ("resnet50", "resnet101"):
        m = getattr(tvm, name)(weights=w)
        m.fc = nn.Identity()
        return m, 2048
    if name == "inception_v3":
        m = tvm.inception_v3(weights=w, aux_logits=True, init_weights=not pretrained)
        m.aux_logits, m.AuxLogits, m.fc = False, None, nn.Identity()
        return m, 2048
    if name == "densenet121":
        return Pooled(tvm.densenet121(weights=w).features, nn.ReLU()), 1024
    if name == "mobilenet_v2":
        return Pooled(tvm.mobilenet_v2(weights=w).features), 1280
    if name == "efficientnet_b0":
        return Pooled(tvm.efficientnet_b0(weights=w).features), 1280
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=w)
        return nn.Sequential(m.features, m.avgpool, m.classifier[0], nn.Flatten(1)), 768
    raise ValueError(f"unknown backbone {name}")


FROZEN_CNNS = ("vgg16", "resnet50", "resnet101", "inception_v3", "inception_resnet_v2", "xception",
               "densenet121", "mobilenet_v2", "efficientnet_b0", "convnext_tiny")


def mlp_head(f: int, k: int, hidden: int = 256, drop: float = 0.4):
    return nn.Sequential(nn.Linear(f, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, k))


class FrozenCNN(nn.Module):
    """Frozen backbone + 2-layer head; input in [-1, 1] (used for cost measurement)."""

    def __init__(self, name: str, n_classes: int, pretrained: bool = True):
        super().__init__()
        self.norm = ImageNetNorm()
        self.backbone, f = build_frozen_backbone(name, pretrained)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = mlp_head(f, n_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            f = self.backbone(self.norm(x))
        return self.head(f)


@torch.no_grad()
def extract(backbone, rows, size, batch, device):
    norm = ImageNetNorm().to(device)
    feats = []
    for x, _, _ in loader(GradeDataset(rows, size), batch, False):
        feats.append(backbone(norm(x.to(device))).cpu())
    return torch.cat(feats) if feats else torch.zeros(0)


def train_head(f_tr, y_tr, f_va, y_va, k, epochs=40, patience=8, lr=1e-3, batch=32, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    head = mlp_head(f_tr.shape[1], k)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    best, best_state, wait = -1e9, None, 0
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(f_tr), generator=g)
        for s in range(0, len(f_tr), batch):
            i = perm[s:s + batch]
            loss = F.cross_entropy(head(f_tr[i]), y_tr[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            score = qwk(y_va.numpy(), head(f_va).argmax(1).numpy(), k)
        if score > best:
            best, best_state, wait = score, {n: t.clone() for n, t in head.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    head.load_state_dict(best_state)
    return head.eval(), best


def train_frozen_cnn(args):
    """args: csv, out, backbone, seed, device, batch, epochs (40), patience (8), image_size
    (224), diseases (optional subset), no_pretrained."""
    device = torch.device(args.device)
    rows = read_csv(args.csv)
    parts = {s: split_rows(rows, s) for s in ("train", "val", "test")}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = getattr(args, "image_size", None) or 224
    backbone, _ = build_frozen_backbone(args.backbone, not getattr(args, "no_pretrained", False))
    backbone = backbone.to(device).eval()
    cache = out_dir.parent / f"features_{args.backbone}_{size}_{Path(args.csv).stem}.pt"
    if cache.exists():
        feats = torch.load(cache, weights_only=True)
    else:
        t0 = time.time()
        feats = {s: extract(backbone, r, size, args.batch, device) for s, r in parts.items()}
        torch.save(feats, cache)
        print(f"features of {sum(len(r) for r in parts.values())} images in {time.time() - t0:.0f} s -> {cache}")
    diseases = getattr(args, "diseases", None) or DISEASES
    report = {"arm": f"frozen_{args.backbone}", "seed": args.seed, "test": {}}
    n_te = len(parts["test"])
    pred_arrays = {}
    for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
        if name not in diseases:
            continue
        sel = {s: [i for i, r in enumerate(parts[s]) if row_grades(r)[d] is not None] for s in parts}
        if not sel["train"] or not sel["val"]:
            continue
        ys = {s: torch.tensor([row_grades(parts[s][i])[d] for i in sel[s]], dtype=torch.long) for s in parts}
        head, best = train_head(feats["train"][sel["train"]], ys["train"], feats["val"][sel["val"]], ys["val"], k,
                                args.epochs, args.patience, 1e-3, 32, args.seed)
        if sel["test"]:
            with torch.no_grad():
                probs = torch.softmax(head(feats["test"][sel["test"]]), 1).numpy()
            report["test"][name] = grading_report(ys["test"].numpy(), probs, k)
            full = np.full((n_te, k), np.nan, np.float32)
            full[sel["test"]] = probs
            pred_arrays[f"probs_{name}"] = full
        report[f"best_val_qwk_{name}"] = best
        torch.save(head.state_dict(), out_dir / f"head_{name}.pt")
    if n_te:
        y = np.array([[g if g is not None else 0 for g in row_grades(r)] for r in parts["test"]])
        m = np.array([[g is not None for g in row_grades(r)] for r in parts["test"]])
        np.savez_compressed(out_dir / "test_predictions.npz", y=y, m=m,
                            image=np.array([r["image"] for r in parts["test"]]), **pred_arrays)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({n: v["qwk"] for n, v in report["test"].items()}))
    return report
