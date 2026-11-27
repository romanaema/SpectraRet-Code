"""Training (Table 7 of the paper) and evaluation.

Stage 1: modified DeepLabV3+, Adam lr 1e-3, batch 16, up to 25 epochs, early stopping on
         validation mean Dice (patience 8, min gain 0.003).
Stage 2: Stage 1 fixed. SwinECAT backbone AdamW lr 3e-5, weight decay 1e-4, cosine schedule;
         all other trained layers Adam lr 1e-3, constant; batch 32; up to 25 epochs; early
         stopping on the 3-epoch moving average of validation macro-F1 over the three
         diseases (patience 8, min gain 0.003). The earlier runs selected checkpoints on
         validation macro-QWK (--select-on qwk). --shuffle-labels trains the
         label-randomisation control used by the SAM-X sanity check.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import DISEASES, N_CLASSES, SEG_CHANNELS, Config, count_params
from .data import GradeDataset, SegDataset, loader, read_csv, split_rows
from .losses import masked_seg_loss, spectraret_loss
from .metrics import grading_report
from .model import SpectraRet
from .segmentation import ModifiedDeepLabV3Plus


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(path, device="cpu"):
    """Rebuild a Stage 2 checkpoint (it includes the Stage 1 weights)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**{**ck["cfg"], "pretrained": False})
    model = SpectraRet(cfg)
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict(model, dl, device):
    """-> per-disease logits, grades (N, 3), label mask (N, 3), embeddings e (N, 3, dim)."""
    model.eval()
    logits = [[] for _ in DISEASES]
    ys, ms, es = [], [], []
    for x, y, m in dl:
        out = model(x.to(device))
        for d in range(len(DISEASES)):
            logits[d].append(out.logits[d].cpu())
        ys.append(y)
        ms.append(m)
        es.append(out.embedding.cpu())
    return [torch.cat(lg) for lg in logits], torch.cat(ys), torch.cat(ms), torch.cat(es)


@torch.no_grad()
def predict_logits(model, dl, device):
    """Any multi-head model whose forward returns a list of per-disease logits (or an
    Output) -> per-disease logits, grades, label mask."""
    model.eval()
    logits = [[] for _ in DISEASES]
    ys, ms = [], []
    for x, y, m in dl:
        out = model(x.to(device))
        out = out.logits if hasattr(out, "logits") else out
        for d in range(len(DISEASES)):
            logits[d].append(out[d].cpu())
        ys.append(y)
        ms.append(m)
    return [torch.cat(lg) for lg in logits], torch.cat(ys), torch.cat(ms)


def grading_metrics(logits, y, m):
    """Per-disease metrics of Tables 9-10 on the labelled images, plus the two selection
    scores: mean macro-F1 (final model) and mean QWK (earlier runs)."""
    res = {}
    for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
        sel = m[:, d]
        if not sel.any():
            continue
        res[name] = grading_report(y[sel, d].numpy(), torch.softmax(logits[d][sel], 1).numpy(), k)
    per = [v for v in res.values()]
    res["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in per])) if per else 0.0
    res["mean_qwk"] = float(np.mean([v["qwk"] for v in per])) if per else 0.0
    return res


def save_predictions(path, logits, y, m, rows=None):
    """Per-image predictions (probabilities per disease, grades, label mask, image paths)."""
    arrays = {f"probs_{name}": torch.softmax(logits[d], 1).numpy() for d, name in enumerate(DISEASES)}
    arrays.update(y=y.numpy(), m=m.numpy())
    if rows is not None:
        arrays["image"] = np.array([r["image"] for r in rows])
    np.savez_compressed(path, **arrays)


def shuffle_labels(rows, seed: int):
    """Label-randomisation control (Adebayo et al., 2018): permute each disease's grades
    among the training images labelled for it."""
    rng = random.Random(seed)
    rows = [dict(r) for r in rows]
    for name in DISEASES:
        idx = [i for i, r in enumerate(rows) if (r.get(name) or "").strip() not in ("", "-1", "nan", "na", "none")]
        vals = [rows[i][name] for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            rows[i][name] = v
    return rows


# ---------------------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------------------
@torch.no_grad()
def seg_dice(net, dl, device):
    net.eval()
    c = len(SEG_CHANNELS)
    inter, denom, seen = torch.zeros(c), torch.zeros(c), torch.zeros(c)
    for x, t, s in dl:
        p = (torch.sigmoid(net(x.to(device))) >= 0.5).float().cpu()
        mm = s[:, :, None, None]
        inter += (p * t * mm).sum(dim=(0, 2, 3))
        denom += ((p + t) * mm).sum(dim=(0, 2, 3))
        seen += s.sum(0)
    dice = (2 * inter + 1) / (denom + 1)
    return float(dice[seen > 0].mean()) if (seen > 0).any() else 0.0


def train_stage1(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    rows = read_csv(args.csv)
    tr = loader(SegDataset(split_rows(rows, "train"), args.image_size, True), args.batch, True, args.workers, True)
    va = loader(SegDataset(split_rows(rows, "val"), args.image_size), args.batch, False, args.workers)
    net = ModifiedDeepLabV3Plus(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, tot = time.time(), 0.0
        for x, t, s in tr:
            loss = masked_seg_loss(net(x.to(device)), t.to(device), s.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(x)
        dice = seg_dice(net, va, device)
        log.append({"epoch": ep, "loss": tot / max(len(tr.dataset), 1), "val_dice": dice, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if dice > best + args.min_gain:
            best, wait = dice, 0
            torch.save({"state": net.state_dict(), "epoch": ep, "val_dice": dice}, out_dir / "stage1_best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "stage1_log.json").write_text(json.dumps(log, indent=1))
    print(f"best validation Dice {best:.4f} -> {out_dir / 'stage1_best.pt'}")


# ---------------------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------------------
def train_stage2(args, cfg: Config):
    set_seed(args.seed)
    device = torch.device(args.device)
    rows = read_csv(args.csv)
    tr_rows = split_rows(rows, "train")
    if getattr(args, "shuffle_labels", False):
        tr_rows = shuffle_labels(tr_rows, args.seed)
        print("label randomisation: training grades shuffled within each disease", flush=True)
    tr = loader(GradeDataset(tr_rows, cfg.image_size, True), args.batch, True, args.workers)
    va = loader(GradeDataset(split_rows(rows, "val"), cfg.image_size), args.batch, False, args.workers)
    te_rows = split_rows(rows, "test")
    model = SpectraRet(cfg)
    if cfg.use_seg:
        if not args.seg_ckpt:
            raise SystemExit("Stage 2 needs the Stage 1 checkpoint (--seg-ckpt), or use --no-seg.")
        model.load_stage1(args.seg_ckpt)
    model.to(device)
    total, trained = count_params(model)
    print(f"parameters: {total / 1e6:.2f} M total, {trained / 1e6:.2f} M trained", flush=True)

    # SwinECAT: AdamW + cosine; the compact transformer (earlier model) is trained from
    # scratch with the other layers (Adam, constant)
    swin = (list(model.tok.swin.backbone_parameters())
            if model.tok.swin is not None and hasattr(model.tok.swin, "backbone_parameters") else [])
    swin_ids = {id(p) for p in swin}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in swin_ids]
    opts = [torch.optim.Adam(other, lr=1e-3)]
    scheds = []
    if swin:
        opt_swin = torch.optim.AdamW(swin, lr=3e-5, weight_decay=1e-4)
        opts.append(opt_swin)
        scheds.append(torch.optim.lr_scheduler.CosineAnnealingLR(opt_swin, T_max=max(args.epochs * len(tr), 1)))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, wait, hist, log = -1.0, 0, [], []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m in tr:
            out = model(x.to(device))
            loss = spectraret_loss(out, y.to(device), m.to(device), cfg, model)
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
            for s in scheds:
                s.step()
            tot, n = tot + float(loss) * len(x), n + len(x)
        val = grading_metrics(*predict(model, va, device)[:3])
        select_on = getattr(args, "select_on", "f1_ma3")
        hist.append(val["mean_macro_f1"] if select_on == "f1_ma3" else val["mean_qwk"])
        # final model: 3-epoch moving average of mean macro-F1; earlier runs: macro-QWK
        ma = float(np.mean(hist[-3:])) if select_on == "f1_ma3" else hist[-1]
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_macro_f1": val["mean_macro_f1"],
                    "val_mean_qwk": val["mean_qwk"], "val_selection": ma, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if ma > best + args.min_gain:
            best, wait = ma, 0
            torch.save({"cfg": asdict(cfg), "state": model.state_dict(), "epoch": ep, "val_selection": ma,
                        "select_on": select_on}, out_dir / "best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))

    model, _ = load_model(out_dir / "best.pt", device)
    report = {"config": asdict(cfg), "select_on": getattr(args, "select_on", "f1_ma3"), "best_val_selection": best,
              "seed": args.seed}
    if te_rows:
        te = loader(GradeDataset(te_rows, cfg.image_size), args.batch, False, args.workers)
        logits, y, m, _ = predict(model, te, device)
        report["test"] = grading_metrics(logits, y, m)
        save_predictions(out_dir / "test_predictions.npz", logits, y, m, te_rows)
        print(json.dumps(report["test"], indent=1))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
