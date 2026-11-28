"""Training (Table 7 of the paper) and evaluation, TensorFlow / Keras.

Stage 1: modified DeepLabV3+, Adam lr 1e-3, batch 16, up to 25 epochs, early stopping on
         validation mean Dice (patience 8, min gain 0.003).
Stage 2: Stage 1 fixed. SwinECAT backbone AdamW lr 3e-5, weight decay 1e-4, cosine schedule;
         all other trained layers Adam lr 1e-3, constant; batch 32; up to 25 epochs; early
         stopping on the 3-epoch moving average of validation macro-F1 over the three
         diseases (patience 8, min gain 0.003). The earlier runs selected checkpoints on
         validation macro-QWK (--select-on qwk). --shuffle-labels trains the
         label-randomisation control used by the SAM-X sanity check.

Checkpoints: <out>/best.weights.h5 with its configuration in <out>/best.json (Stage 2), and
<out>/stage1_best.weights.h5 (Stage 1).
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .config import DISEASES, N_CLASSES, SEG_CHANNELS, Config, count_params
from .data import GradeDataset, SegDataset, loader, read_csv, split_rows
from .losses import masked_seg_loss, spectraret_loss
from .metrics import grading_report
from .model import SpectraRet
from .segmentation import ModifiedDeepLabV3Plus


def set_seed(seed: int):
    keras.utils.set_random_seed(seed)                  # Python, numpy and TensorFlow
    random.seed(seed)


def softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------------------------------
# checkpoints and prediction
# ---------------------------------------------------------------------------------------
def _ckpt_paths(path):
    p = Path(path)
    if p.is_dir():
        p = p / "best.weights.h5"
    if p.suffix == ".json":
        p = p.with_name(p.name.replace(".json", ".weights.h5"))
    return p, p.with_name(p.name.replace(".weights.h5", ".json"))


def save_checkpoint(model, cfg, path, **meta):
    w, j = _ckpt_paths(path)
    model.save_weights(str(w))
    j.write_text(json.dumps({"cfg": asdict(cfg), **meta}, indent=1))


def load_model(path, device=None):
    """Rebuild a Stage 2 checkpoint (it includes the Stage 1 weights)."""
    w, j = _ckpt_paths(path)
    meta = json.loads(j.read_text())
    cfg = Config(**{**meta["cfg"], "pretrained": False})
    model = SpectraRet(cfg).build_all()
    model.load_weights(str(w))
    return model, cfg


def make_infer(model):
    return tf.function(lambda x: model(x, training=False), reduce_retracing=True)


def predict(model, dl, device=None, infer=None):
    """-> per-disease logits (list of (N, k)), grades (N, 3), label mask (N, 3), embeddings
    e (N, 3, dim); all numpy."""
    infer = infer or make_infer(model)
    logits = [[] for _ in DISEASES]
    ys, ms, es = [], [], []
    for x, y, m in dl:
        out = infer(x)
        for d in range(len(DISEASES)):
            logits[d].append(out["logits"][d].numpy())
        ys.append(y)
        ms.append(m)
        es.append(out["embedding"].numpy())
    return [np.concatenate(lg) for lg in logits], np.concatenate(ys), np.concatenate(ms), np.concatenate(es)


def predict_logits(model, dl, device=None):
    """Any multi-head model whose call returns a list of per-disease logits (or a dict with
    'logits') -> per-disease logits, grades, label mask (numpy)."""
    infer = make_infer(model)
    logits = [[] for _ in DISEASES]
    ys, ms = [], []
    for x, y, m in dl:
        out = infer(x)
        out = out["logits"] if isinstance(out, dict) else out
        for d in range(len(DISEASES)):
            logits[d].append(out[d].numpy())
        ys.append(y)
        ms.append(m)
    return [np.concatenate(lg) for lg in logits], np.concatenate(ys), np.concatenate(ms)


def grading_metrics(logits, y, m):
    """Per-disease metrics of Tables 9-10 on the labelled images, plus the two selection
    scores: mean macro-F1 (final model) and mean QWK (earlier runs)."""
    res = {}
    for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
        sel = np.asarray(m)[:, d].astype(bool)
        if not sel.any():
            continue
        res[name] = grading_report(np.asarray(y)[sel, d], softmax(logits[d][sel]), k)
    per = list(res.values())
    res["mean_macro_f1"] = float(np.mean([v["macro_f1"] for v in per])) if per else 0.0
    res["mean_qwk"] = float(np.mean([v["qwk"] for v in per])) if per else 0.0
    return res


def save_predictions(path, logits, y, m, rows=None):
    """Per-image predictions (probabilities per disease, grades, label mask, image paths)."""
    arrays = {f"probs_{name}": softmax(logits[d]) for d, name in enumerate(DISEASES)}
    arrays.update(y=np.asarray(y), m=np.asarray(m))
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


def make_step(model, loss_fn, optimizers):
    """Compiled training step. optimizers: list of (optimizer, variables)."""
    all_vars = [v for _, vs in optimizers for v in vs]
    for opt, vs in optimizers:
        opt.build(vs)

    @tf.function(reduce_retracing=True)
    def step(*batch):
        with tf.GradientTape() as tape:
            loss = loss_fn(*batch)
        grads = tape.gradient(loss, all_vars)
        i = 0
        for opt, vs in optimizers:
            pairs = [(g, v) for g, v in zip(grads[i:i + len(vs)], vs) if g is not None]
            if pairs:
                opt.apply_gradients(pairs)
            i += len(vs)
        return loss
    return step


# ---------------------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------------------
def seg_dice(net, dl):
    infer = tf.function(lambda x: net(x, training=False), reduce_retracing=True)
    c = len(SEG_CHANNELS)
    inter, denom, seen = np.zeros(c), np.zeros(c), np.zeros(c)
    for x, t, s in dl:
        p = (tf.sigmoid(infer(x)).numpy() >= 0.5).astype(np.float64)
        mm = s[:, None, None, :]
        inter += (p * t * mm).sum(axis=(0, 1, 2))
        denom += ((p + t) * mm).sum(axis=(0, 1, 2))
        seen += s.sum(0)
    dice = (2 * inter + 1) / (denom + 1)
    return float(dice[seen > 0].mean()) if (seen > 0).any() else 0.0


def train_stage1(args):
    set_seed(args.seed)
    rows = read_csv(args.csv)
    tr = loader(SegDataset(split_rows(rows, "train"), args.image_size, True), args.batch, True, args.workers, True)
    va = loader(SegDataset(split_rows(rows, "val"), args.image_size), args.batch, False, args.workers)
    net = ModifiedDeepLabV3Plus(args.image_size, pretrained=not args.no_pretrained)
    net(tf.zeros((1, args.image_size, args.image_size, 3)))
    opt = keras.optimizers.Adam(1e-3)
    step = make_step(net, lambda x, t, s: masked_seg_loss(net(x, training=True), t, s),
                     [(opt, net.trainable_variables)])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        for x, t, s in tr:
            tot += float(step(x, t, s)) * len(x)
            n += len(x)
        dice = seg_dice(net, va)
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_dice": dice, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if dice > best + args.min_gain:
            best, wait = dice, 0
            net.save_weights(str(out_dir / "stage1_best.weights.h5"))
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "stage1_log.json").write_text(json.dumps(log, indent=1))
    print(f"best validation Dice {best:.4f} -> {out_dir / 'stage1_best.weights.h5'}")


# ---------------------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------------------
def stage2_optimizers(model, cfg, epochs, steps_per_epoch):
    """SwinECAT: AdamW + cosine; the compact transformer (earlier model) is trained from
    scratch with the other layers (Adam, constant)."""
    swin = model.tok.swin
    swin_vars = swin.backbone_variables() if swin is not None and hasattr(swin, "backbone_variables") else []
    ids = {id(v) for v in swin_vars}
    other = [v for v in model.trainable_variables if id(v) not in ids]
    opts = [(keras.optimizers.Adam(1e-3), other)]
    if swin_vars:
        sched = keras.optimizers.schedules.CosineDecay(3e-5, decay_steps=max(epochs * steps_per_epoch, 1))
        opts.append((keras.optimizers.AdamW(sched, weight_decay=1e-4), swin_vars))
    return opts


def train_stage2(args, cfg: Config):
    set_seed(args.seed)
    rows = read_csv(args.csv)
    tr_rows = split_rows(rows, "train")
    if getattr(args, "shuffle_labels", False):
        tr_rows = shuffle_labels(tr_rows, args.seed)
        print("label randomisation: training grades shuffled within each disease", flush=True)
    tr = loader(GradeDataset(tr_rows, cfg.image_size, True), args.batch, True, args.workers)
    va = loader(GradeDataset(split_rows(rows, "val"), cfg.image_size), args.batch, False, args.workers)
    te_rows = split_rows(rows, "test")
    model = SpectraRet(cfg).build_all()
    if cfg.use_seg:
        if not getattr(args, "seg_ckpt", None):
            raise SystemExit("Stage 2 needs the Stage 1 checkpoint (--seg-ckpt), or use --no-seg.")
        model.load_stage1(args.seg_ckpt)
    total, trained = count_params(model)
    print(f"parameters: {total / 1e6:.2f} M total, {trained / 1e6:.2f} M trained", flush=True)
    step = make_step(model, lambda x, y, m: spectraret_loss(model(x, training=True), y, m, cfg, model),
                     stage2_optimizers(model, cfg, args.epochs, len(tr)))
    infer = make_infer(model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    select_on = getattr(args, "select_on", "f1_ma3")
    best, wait, hist, log = -1.0, 0, [], []
    for ep in range(1, args.epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m in tr:
            tot += float(step(x, y, m)) * len(x)
            n += len(x)
        val = grading_metrics(*predict(model, va, infer=infer)[:3])
        hist.append(val["mean_macro_f1"] if select_on == "f1_ma3" else val["mean_qwk"])
        # final model: 3-epoch moving average of mean macro-F1; earlier runs: macro-QWK
        ma = float(np.mean(hist[-3:])) if select_on == "f1_ma3" else hist[-1]
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_macro_f1": val["mean_macro_f1"],
                    "val_mean_qwk": val["mean_qwk"], "val_selection": ma, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if ma > best + args.min_gain:
            best, wait = ma, 0
            save_checkpoint(model, cfg, out_dir / "best.weights.h5", epoch=ep, val_selection=ma, select_on=select_on)
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))

    model.load_weights(str(out_dir / "best.weights.h5"))
    report = {"config": asdict(cfg), "select_on": select_on, "best_val_selection": best, "seed": args.seed}
    if te_rows:
        te = loader(GradeDataset(te_rows, cfg.image_size), args.batch, False, args.workers)
        logits, y, m, _ = predict(model, te, infer=infer)
        report["test"] = grading_metrics(logits, y, m)
        save_predictions(out_dir / "test_predictions.npz", logits, y, m, te_rows)
        print(json.dumps(report["test"], indent=1))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
