"""Sec. 6.4, Table 16 - transfer and external evaluation without training or fine-tuning.

One checkpoint is applied to an unseen dataset and scored once.

    task grades            DR / glaucoma / AMD grades on the model's scale (zero-shot transfer,
                           e.g. Messidor -> all 911 BMRD_DR, DRISHTI-GS -> all 973
                           BMRD_Glaucoma): QWK, accuracy, macro-F1, MCC, and the QWK with the
                           predicted grades reversed (a check of the grade mapping, not proof of
                           inversion)
    task glaucoma_binary   ACRIMA, G1020, RIM-ONE DL: predicted grade 0 = non-glaucomatous,
                           higher = glaucomatous; AUC score 1 - P(grade 0)
    task amd_detection     ARMD (all AMD-positive), STARE: a predicted dry or wet class counts
                           as a detection; with no negatives only sensitivity is defined
    task dr_referable      Messidor-2 style: label = raw ICDR >= 2 (column `icdr`) or encoded
                           grade >= 1; AUC score 1 - P(grade 0)

CSV: image, label   (label = 0/1 for the binary tasks, the encoded grade for `grades`;
                     optional `icdr` column for dr_referable)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import DISEASES, N_CLASSES
from .data import GradeDataset, loader
from .metrics import auroc, macro_f1, mcc, qwk
from .train import load_model, predict

TASK_DISEASE = {"glaucoma_binary": "Glaucoma", "amd_detection": "AMD", "dr_referable": "DR"}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    root = Path(path).resolve().parent
    for r in rows:
        p = Path(r["image"])
        r["image"] = str(p if p.is_absolute() else root / p)
    return rows


def binary_metrics(y, pred, score):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    out = {"n": int(len(y)), "positives": int(y.sum()), "accuracy": float((y == pred).mean()),
           "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
           "specificity": tn / (tn + fp) if tn + fp else float("nan"),
           "predicted_positive": int(pred.sum())}
    out["auc"] = auroc(score, y) if 0 < y.sum() < len(y) else float("nan")
    out["mcc"] = mcc(y.astype(int), pred.astype(int), 2) if 0 < y.sum() < len(y) else float("nan")
    return out


def run_external(args):
    """args: ckpt, csv, task, disease (for task grades), device, batch, out."""
    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt, device)
    rows = read_rows(args.csv)
    disease = TASK_DISEASE.get(args.task, args.disease)
    if disease is None:
        raise SystemExit("--disease is needed for task grades")
    d = DISEASES.index(disease)
    k = N_CLASSES[d]
    # the grading CSV readers expect disease columns; labels are handled here instead
    items = [{"image": r["image"]} for r in rows]
    logits, _, _, _ = predict(model, loader(GradeDataset(items, cfg.image_size), args.batch, False), device)
    probs = torch.softmax(logits[d], 1).numpy()
    pred = probs.argmax(1)
    res = {"task": args.task, "disease": disease, "checkpoint": str(args.ckpt), "n": len(rows),
           "predicted_class_counts": np.bincount(pred, minlength=k).tolist()}
    if args.task == "grades":
        y = np.array([int(float(r["label"])) for r in rows])
        res.update({"qwk": qwk(y, pred, k), "accuracy": float((pred == y).mean()), "macro_f1": macro_f1(y, pred, k),
                    "mcc": mcc(y, pred, k), "qwk_reversed_predictions": qwk(y, k - 1 - pred, k)})
    elif args.task in ("glaucoma_binary", "amd_detection"):
        y = np.array([int(float(r["label"])) for r in rows])
        res.update(binary_metrics(y, pred > 0, 1 - probs[:, 0]))
    elif args.task == "dr_referable":
        if rows and rows[0].get("icdr", "") != "":
            y = np.array([int(float(r["icdr"])) >= 2 for r in rows])
            enc = np.array([(0, 1, 1, 2, 3)[int(float(r["icdr"]))] for r in rows])
            res["qwk_encoded"] = qwk(enc, pred, k)
            res["qwk_reversed_predictions"] = qwk(enc, k - 1 - pred, k)
        else:
            y = np.array([int(float(r["label"])) >= 1 for r in rows])
        res.update(binary_metrics(y, pred > 0, 1 - probs[:, 0]))
        res["referable_dr_auc"] = res.pop("auc")
    else:
        raise SystemExit(f"unknown task {args.task}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.csv).stem
    (out / f"external_{name}_{args.task}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"external_{name}_{args.task}_probs.npz", probs=probs,
                        image=np.array([r["image"] for r in rows]))
    print(json.dumps(res, indent=1))
    return res
