"""Sec. 7.7, Tables 20-21 - grading alone and jointly with lesion segmentation.

One shared ImageNet MobileNetV2 encoder at 256 x 256 (frozen; --unfreeze-from 13 unfreezes
blocks 13.. as in the run that collapsed to the majority class), and

    C1   grading only                      (three softmax heads on the pooled stride-32 features)
    C2   segmentation only                 (decoder, BCE + soft Dice on the annotated channels)
    C3   both, with a gated lesion-attention link: the decoder's lesion probability map a
         modulates the stride-32 features used for grading, f' = f * (1 + tanh(g) a), g = 0 at
         the start; |tanh g| is reported (it stayed below 0.07 in the paper)
    C3a  both, without the link

Decoders: "unet" (small U-Net-style, Ronneberger et al., 2015) and "rmha" (larger
RMHA-Net-style decoder, Zedan et al., 2025: residual multi-scale blocks with hybrid channel +
spatial attention at every level). --uncertainty-weighting weights the loss terms (grading CE,
segmentation BCE, segmentation Dice) by learned homoscedastic uncertainty (Cipolla et al.,
2018): sum_i exp(-s_i) L_i + s_i. --lesion-balanced draws batches with lesion groups balanced.
--mc-dropout p adds Dropout2d to the decoder (MC-dropout variant).

Images that appear in both the grading and the segmentation CSV are merged by path, so no
test image is counted twice (the original joint runs counted 23 twice).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones import mobilenet_v2
from .config import DISEASES, N_CLASSES, SEG_CHANNELS, SEG_GROUPS
from .data import augment, load_rgb, read_csv, row_grades, split_rows, to_tensor
from .heads import GradingHead
from .losses import masked_ce, masked_seg_terms
from .metrics import macro_f1, qwk

LESIONS = SEG_CHANNELS[:9]                             # MA HEM HE SE IRMA NV Drusen GA CNV (Table 21)
TAPS = {"s2": 1, "s4": 3, "s8": 6, "s16": 13, "s32": 18}   # MobileNetV2 feature indices (outputs of)
CH = {"s2": 16, "s4": 24, "s8": 32, "s16": 96, "s32": 1280}


class SharedEncoder(nn.Module):
    def __init__(self, pretrained: bool = True, unfreeze_from: int | None = None):
        super().__init__()
        self.features = mobilenet_v2(pretrained).features
        for i, blk in enumerate(self.features):
            train = unfreeze_from is not None and i >= unfreeze_from
            for p in blk.parameters():
                p.requires_grad = train
        self.unfreeze_from = unfreeze_from

    def train(self, mode: bool = True):
        super().train(mode)
        for i, blk in enumerate(self.features):
            if self.unfreeze_from is None or i < self.unfreeze_from:
                blk.eval()
        return self

    def forward(self, x):
        out, h = {}, x
        want = {v: k for k, v in TAPS.items()}
        for i, blk in enumerate(self.features):
            h = blk(h)
            if i in want:
                out[want[i]] = h
        return out


def cbr(cin, cout, k=3, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetDecoder(nn.Module):
    """Small U-Net-style decoder: up-sample, concatenate the skip, two 3 x 3 convs."""

    def __init__(self, n_out=len(SEG_CHANNELS), widths=(256, 128, 64, 32, 32), drop=0.0):
        super().__init__()
        levels = ("s16", "s8", "s4", "s2")
        self.top = cbr(CH["s32"], widths[0], 1)
        self.blocks = nn.ModuleList()
        cin = widths[0]
        for lvl, w in zip(levels, widths[1:]):
            self.blocks.append(nn.Sequential(cbr(cin + CH[lvl], w), cbr(w, w)))
            cin = w
        self.levels = levels
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.out = nn.Conv2d(cin, n_out, 1)
        nn.init.constant_(self.out.bias, -4.0)

    def forward(self, feats, size):
        h = self.top(feats["s32"])
        for lvl, blk in zip(self.levels, self.blocks):
            h = F.interpolate(h, size=feats[lvl].shape[-2:], mode="bilinear", align_corners=False)
            h = self.drop(blk(torch.cat([h, feats[lvl]], 1)))
        return F.interpolate(self.out(h), size=size, mode="bilinear", align_corners=False)


class HybridAttention(nn.Module):
    """Channel (squeeze-excitation) then spatial attention."""

    def __init__(self, c, r=8):
        super().__init__()
        self.ch = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(c // r, 4), 1), nn.ReLU(),
                                nn.Conv2d(max(c // r, 4), c, 1), nn.Sigmoid())
        self.sp = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())

    def forward(self, x):
        x = x * self.ch(x)
        return x * self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1))


class ResMultiScale(nn.Module):
    """Residual multi-scale block: parallel 3 x 3 convs at dilations 1, 2, 3, fused by 1 x 1."""

    def __init__(self, cin, cout):
        super().__init__()
        self.branches = nn.ModuleList([cbr(cin, cout, 3, d) for d in (1, 2, 3)])
        self.fuse = nn.Sequential(nn.Conv2d(3 * cout, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.att = HybridAttention(cout)

    def forward(self, x):
        h = self.fuse(torch.cat([b(x) for b in self.branches], 1))
        return F.relu(self.att(h) + self.skip(x))


class RMHADecoder(UNetDecoder):
    """Larger RMHA-Net-style decoder."""

    def __init__(self, n_out=len(SEG_CHANNELS), widths=(384, 192, 96, 64, 48), drop=0.0):
        super().__init__(n_out, widths, drop)
        cin = widths[0]
        self.blocks = nn.ModuleList()
        for lvl, w in zip(self.levels, widths[1:]):
            self.blocks.append(ResMultiScale(cin + CH[lvl], w))
            cin = w


class JointModel(nn.Module):
    def __init__(self, config: str = "C3", decoder: str = "unet", pretrained: bool = True,
                 unfreeze_from: int | None = None, mc_dropout: float = 0.0, uncertainty_weighting: bool = False):
        super().__init__()
        if config not in ("C1", "C2", "C3", "C3a"):
            raise ValueError("config must be C1, C2, C3 or C3a")
        self.config = config
        self.encoder = SharedEncoder(pretrained, unfreeze_from)
        self.grade = config != "C2"
        self.segment = config != "C1"
        self.link = config == "C3"
        if self.segment:
            self.decoder = (UNetDecoder if decoder == "unet" else RMHADecoder)(drop=mc_dropout)
        if self.grade:
            self.proj = nn.Linear(CH["s32"], 256)
            self.heads = nn.ModuleList([GradingHead(256, k) for k in N_CLASSES])
        if self.link:
            self.gate = nn.Parameter(torch.zeros(1))
        self.log_vars = nn.Parameter(torch.zeros(3)) if uncertainty_weighting else None

    def gate_value(self):
        return float(torch.tanh(self.gate).abs()) if self.link else float("nan")

    def forward(self, x):
        feats = self.encoder(x)
        seg = self.decoder(feats, x.shape[-2:]) if self.segment else None
        logits = None
        if self.grade:
            f = feats["s32"]
            if self.link:
                a = F.adaptive_max_pool2d(torch.sigmoid(seg[:, :len(LESIONS)]).amax(1, keepdim=True), f.shape[-2:])
                f = f * (1 + torch.tanh(self.gate) * a)
            e = self.proj(f.mean(dim=(2, 3)))
            logits = [h(e) for h in self.heads]
        return seg, logits

    def loss(self, seg, logits, y, m, target, sup):
        terms = []
        if self.grade:
            terms.append(masked_ce(logits, y, m) if m.any() else logits[0].sum() * 0)
        if self.segment:
            bce, dice = masked_seg_terms(seg, target, sup) if sup.any() else (seg.sum() * 0, seg.sum() * 0)
            terms += [bce, dice]
        if self.log_vars is None:
            return sum(terms)
        s = self.log_vars[:len(terms)] if self.grade else self.log_vars[1:1 + len(terms)]
        return sum(torch.exp(-si) * t + si for si, t in zip(s, terms))


class JointDataset(torch.utils.data.Dataset):
    """Grading rows and segmentation rows merged by image path."""

    def __init__(self, grade_rows, seg_rows, size=256, train=False):
        items = {}
        for r in grade_rows:
            items.setdefault(r["image"], {})["grades"] = row_grades(r)
        for r in seg_rows:
            it = items.setdefault(r["image"], {})
            it["mask"], it["group"] = r["mask"], r["group"]
        self.paths = sorted(items)
        self.items = [items[p] for p in self.paths]
        self.size, self.train = size, train

    def __len__(self):
        return len(self.paths)

    def group_of(self, i):
        return self.items[i].get("group", "none")

    def __getitem__(self, i):
        from PIL import Image
        it = self.items[i]
        img = load_rgb(self.paths[i], self.size)
        n_c = len(SEG_CHANNELS)
        chans = np.zeros((n_c, self.size, self.size), np.float32)
        sup = torch.zeros(n_c)
        if "mask" in it:
            bits = np.asarray(Image.open(it["mask"]).resize((self.size, self.size), Image.NEAREST)).astype(np.int64)
            chans = ((bits[None] >> np.arange(n_c)[:, None, None]) & 1).astype(np.float32)
            sup[list(SEG_GROUPS[it["group"]])] = 1.0
        if self.train:
            img, chans = augment(img, chans)
        g = it.get("grades", [None] * len(DISEASES))
        y = torch.tensor([0 if v is None else v for v in g])
        m = torch.tensor([v is not None for v in g])
        return to_tensor(img), y, m, torch.from_numpy(np.ascontiguousarray(chans)), sup


def lesion_balanced_sampler(ds, seed=0):
    groups = [ds.group_of(i) for i in range(len(ds))]
    freq = Counter(groups)
    w = torch.tensor([1.0 / freq[g] for g in groups], dtype=torch.double)
    return torch.utils.data.WeightedRandomSampler(w, len(ds), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    logits_all, ys, ms = [[] for _ in DISEASES], [], []
    inter = torch.zeros(len(SEG_CHANNELS))
    denom = torch.zeros(len(SEG_CHANNELS))
    seen = torch.zeros(len(SEG_CHANNELS))
    for x, y, m, t, s in dl:
        seg, logits = model(x.to(device))
        if logits is not None:
            for d in range(len(DISEASES)):
                logits_all[d].append(logits[d].cpu())
        ys.append(y)
        ms.append(m)
        if seg is not None:
            p = (torch.sigmoid(seg.cpu()) >= 0.5).float()
            mm = s[:, :, None, None]
            inter += (p * t * mm).sum(dim=(0, 2, 3))      # pixels pooled over images (Table 21)
            denom += ((p + t) * mm).sum(dim=(0, 2, 3))
            seen += s.sum(0)
    res = {}
    if logits_all[0]:
        y, m = torch.cat(ys), torch.cat(ms)
        q = []
        for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
            sel = m[:, d]
            if sel.any():
                pr = torch.cat(logits_all[d])[sel].argmax(1).numpy()
                yt = y[sel, d].numpy()
                res[name] = {"qwk": qwk(yt, pr, k), "accuracy": float((pr == yt).mean()), "macro_f1": macro_f1(yt, pr, k)}
                q.append(res[name]["qwk"])
        res["macro_qwk"] = float(np.mean(q)) if q else float("nan")
    if seen.sum() > 0:
        dice = torch.where(denom > 0, 2 * inter / denom.clamp_min(1e-9), torch.zeros_like(denom))
        per = {c: float(dice[i]) for i, c in enumerate(LESIONS) if seen[i] > 0}
        res["dice"] = per
        dr = [per[c] for c in LESIONS[:6] if c in per]
        amd = [per[c] for c in LESIONS[6:] if c in per]
        res["mean_dice_dr"] = float(np.mean(dr)) if dr else float("nan")
        res["mean_dice_amd"] = float(np.mean(amd)) if amd else float("nan")
        res["mean_dice_all"] = float(np.mean(list(per.values()))) if per else float("nan")
    res["gate_abs_tanh_g"] = model.gate_value()
    return res


def _select_score(res, model):
    parts = []
    if model.grade:
        parts.append(res.get("macro_qwk", float("nan")))
    if model.segment:
        parts.append(res.get("mean_dice_all", float("nan")))
    parts = [p for p in parts if np.isfinite(p)]
    return float(np.mean(parts)) if parts else -1e9


def train_joint(args):
    """args: grade_csv, seg_csv, config, decoder, out, seed, device, batch, workers, epochs,
    patience, min_gain, image_size (256), unfreeze_from, mc_dropout, uncertainty_weighting,
    lesion_balanced, no_pretrained."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    g_rows = read_csv(args.grade_csv) if args.grade_csv else []
    s_rows = read_csv(args.seg_csv) if args.seg_csv else []
    ds = {sp: JointDataset(split_rows(g_rows, sp) if args.config != "C2" else [],
                           split_rows(s_rows, sp) if args.config != "C1" else [], args.image_size, sp == "train")
          for sp in ("train", "val", "test")}
    sampler = lesion_balanced_sampler(ds["train"], args.seed) if args.lesion_balanced else None
    tr = torch.utils.data.DataLoader(ds["train"], args.batch, shuffle=sampler is None, sampler=sampler,
                                     num_workers=args.workers, drop_last=True)
    mk = lambda d: torch.utils.data.DataLoader(d, args.batch, shuffle=False, num_workers=args.workers)
    model = JointModel(args.config, args.decoder, not args.no_pretrained, args.unfreeze_from, args.mc_dropout,
                       args.uncertainty_weighting).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1e9, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m, t, s in tr:
            seg, logits = model(x.to(device))
            loss = model.loss(seg, logits, y.to(device), m.to(device), t.to(device), s.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + float(loss) * len(x), n + len(x)
        val = evaluate(model, mk(ds["val"]), device)
        score = _select_score(val, model)
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val": val, "val_score": score, "sec": time.time() - t0})
        print(json.dumps({k: v for k, v in log[-1].items() if k != "val"} |
                         {"gate": val["gate_abs_tanh_g"]}), flush=True)
        if score > best + args.min_gain:
            best, wait = score, 0
            torch.save({"args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
                        "state": model.state_dict()}, out / "best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True)["state"])
    report = {"config": args.config, "decoder": args.decoder, "best_val_score": best,
              "test": evaluate(model, mk(ds["test"]), device) if len(ds["test"]) else {}}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["test"], indent=1))
    return report
