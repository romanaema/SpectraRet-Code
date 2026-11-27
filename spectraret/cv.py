"""Fold x seed runner (Sec. 6.1-6.3): every arm on the same grouped folds and seeds.

For each fold CSV (cohort.make_folds) and seed it trains one arm, keeps the run's report and
test predictions, appends one row per disease to <out>/runs.csv (the input of stats.py),
and pools the test predictions of the folds into out-of-fold files per seed
(<out>/<arm>/oof_seed<s>.npz) for the uncertainty and calibration analyses.

Arm kinds
    spectraret   train.train_stage2 with a preset (final, raw_control, earlier_*, ...)
    gate_p1      gate_p1.train_gate_p1 (raw | fixed | learnable)
    frozen       baselines.frozen_cnn (ten ImageNet CNNs)
    finetune     baselines.finetune (swinecat, medvit_v2, mstnet, aesnet, xvamd)

The paper: SpectraRet, its raw-image control and standalone SwinECAT 5 folds x 2 seeds;
frozen CNNs 5 x 3; other fine-tuned models folds 0-2 x 1 seed; gate P1 3 folds x 1 seed.
"""
from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

from .config import DISEASES

METRICS = ("n", "qwk", "macro_f1", "mcc", "accuracy", "balanced_accuracy", "macro_auc", "ece", "mce", "brier", "nll")
FIELDS = ("arm", "kind", "fold", "seed", "disease") + METRICS


def _train(kind, ns, cfg=None):
    if kind == "spectraret":
        from .train import train_stage2
        return train_stage2(ns, cfg)
    if kind == "gate_p1":
        from .gate_p1 import train_gate_p1
        return train_gate_p1(ns)
    if kind == "frozen":
        from .baselines.frozen_cnn import train_frozen_cnn
        return train_frozen_cnn(ns)
    if kind == "finetune":
        from .baselines.finetune import train_finetune
        return train_finetune(ns)
    raise ValueError(kind)


def _read_runs(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pool_oof(paths, out_path):
    """Concatenate per-fold test_predictions.npz files (images are tested once per seed)."""
    parts = [np.load(p, allow_pickle=False) for p in paths if Path(p).exists()]
    if not parts:
        return
    keys = set(parts[0].files)
    for p in parts[1:]:
        keys &= set(p.files)
    np.savez_compressed(out_path, **{k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)},
                        fold=np.concatenate([np.full(len(p["y"]), i) for i, p in enumerate(parts)]))


def run_cv(args, cfg=None):
    """args: folds (list of CSVs), seeds, arm, kind, out, overwrite, plus the trainer's options
    (device, batch, workers, epochs, patience, min_gain, seg_ckpt, select_on, mode, backbone,
    model, ...). `seg_ckpt` may contain {fold} for a per-fold Stage 1."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.csv"
    rows = [r for r in _read_runs(runs_path) if r["arm"] != args.arm]   # this arm is rewritten
    for k, fold_csv in enumerate(args.folds):
        for seed in args.seeds:
            run_dir = out / args.arm / f"fold_{k}" / f"seed_{seed}"
            rep_path = run_dir / "report.json"
            if rep_path.exists() and not args.overwrite:
                report = json.loads(rep_path.read_text())
                print(f"[{args.arm}] fold {k} seed {seed}: cached")
            else:
                ns = Namespace(**{**vars(args), "csv": fold_csv, "out": str(run_dir), "seed": seed})
                if getattr(args, "seg_ckpt", None):
                    ns.seg_ckpt = args.seg_ckpt.format(fold=k)
                print(f"[{args.arm}] fold {k} seed {seed}: training", flush=True)
                report = _train(args.kind, ns, cfg)
            for d in DISEASES:
                m = report.get("test", {}).get(d)
                if m:
                    rows.append({"arm": args.arm, "kind": args.kind, "fold": k, "seed": seed, "disease": d,
                                 **{x: m.get(x, "") for x in METRICS}})
    with open(runs_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for seed in args.seeds:
        pool_oof([out / args.arm / f"fold_{k}" / f"seed_{seed}" / "test_predictions.npz" for k in range(len(args.folds))],
                 out / args.arm / f"oof_seed{seed}.npz")
    mine = [r for r in rows if r["arm"] == args.arm]
    for d in DISEASES:
        v = [float(r["qwk"]) for r in mine if r["disease"] == d and r["qwk"] != ""]
        f = [float(r["macro_f1"]) for r in mine if r["disease"] == d and r["macro_f1"] != ""]
        if v:
            print(f"[{args.arm}] {d:8s} QWK {np.mean(v):.3f} +- {np.std(v):.3f}   macro-F1 {np.mean(f):.3f}  ({len(v)} runs)")
    print(f"runs -> {runs_path}")
    return rows
