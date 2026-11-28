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

import keras
import tensorflow as tf
from keras import layers

from .config import DISEASES, N_CLASSES
from .data import GradeDataset, loader, read_csv, split_rows
from .losses import masked_ce
from .lsd import LSD
from .train import grading_metrics, make_step, predict_logits, save_predictions, set_seed

MODES = ("raw", "fixed", "learnable")


class SmallCNN(keras.Model):
    """Four conv blocks (3 x 3 conv, BatchNorm, ReLU, 2 x 2 max-pool), global average pooling,
    one linear head per disease."""

    def __init__(self, mode: str = "fixed", widths=(32, 64, 128, 256), n_bands: int = 4, **kw):
        super().__init__(**kw)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.lsd = None if mode == "raw" else LSD(n_bands, 9, learnable=(mode == "learnable"))
        seq = []
        for w in widths:
            seq += [layers.Conv2D(w, 3, padding="same", use_bias=False), layers.BatchNormalization(), layers.ReLU(),
                    layers.MaxPool2D(2)]
        self.features = keras.Sequential(seq)
        self.heads = [layers.Dense(k) for k in N_CLASSES]

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        if self.lsd is not None:
            b = self.lsd(x)                                       # (n, B, H, W, C)
            x = tf.concat(tf.unstack(b, axis=1), axis=-1)          # (n, H, W, B * C)
        h = tf.reduce_mean(self.features(x, training=training), axis=[1, 2])
        return [head(h) for head in self.heads]


def train_gate_p1(args):
    """args: csv, out, mode, seed, batch, workers, epochs, patience, min_gain, image_size."""
    set_seed(args.seed)
    size = getattr(args, "image_size", None) or 160
    rows = read_csv(args.csv)
    tr = loader(GradeDataset(split_rows(rows, "train"), size, True), args.batch, True, args.workers)
    va = loader(GradeDataset(split_rows(rows, "val"), size), args.batch, False, args.workers)
    te_rows = split_rows(rows, "test")
    model = SmallCNN(args.mode)
    model(tf.zeros((1, size, size, 3)))
    step = make_step(model, lambda x, y, m: masked_ce(model(x, training=True), y, m),
                     [(keras.optimizers.Adam(1e-3), model.trainable_variables)])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1e9, 0, []
    for ep in range(1, args.epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m in tr:
            tot += float(step(x, y, m)) * len(x)
            n += len(x)
        val = grading_metrics(*predict_logits(model, va))
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_mean_qwk": val["mean_qwk"], "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if val["mean_qwk"] > best + args.min_gain:
            best, wait = val["mean_qwk"], 0
            model.save_weights(str(out_dir / "best.weights.h5"))
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    model.load_weights(str(out_dir / "best.weights.h5"))
    report = {"arm": f"gate_p1_{args.mode}", "mode": args.mode, "image_size": size, "best_val_mean_qwk": best,
              "seed": args.seed}
    if te_rows:
        te = loader(GradeDataset(te_rows, size), args.batch, False, args.workers)
        logits, y, m = predict_logits(model, te)
        report["test"] = grading_metrics(logits, y, m)
        save_predictions(out_dir / "test_predictions.npz", logits, y, m, te_rows)
        print(json.dumps({d: report["test"][d]["qwk"] for d in DISEASES if d in report["test"]}))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
