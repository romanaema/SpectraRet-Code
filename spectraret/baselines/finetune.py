"""Sec. 6.1 (ii)-(iii), Tables 7 and 9 - fine-tuned transformers and disease-specific methods.

One model per disease, trained end to end: AdamW lr 3e-5, weight decay 1e-4, cosine
schedule, random flips, early stopping on validation QWK (patience 8), 18-25 epochs, batch
size model dependent. Input size: SwinECAT 256, the others 224; for DR, MedViT V2 128 and
MSTNet 96.

    swinecat     standalone SwinECAT (Gu et al., 2025) on the raw image - the matched reference
                 run on the same folds and seeds as SpectraRet (5 folds x 2 seeds). It is the
                 SwinECAT stream of SpectraRet with a k-way projection, fed the same [-1, 1] input.
    medvit_v2    MedViT V2 (Manzari et al., 2025), from scratch
    mstnet       MSTNet (Wei et al., 2025), DR, from scratch
    aesnet       AES-Net (D. Das et al., 2024), glaucoma, ImageNet ResNet-50 (Keras preprocessing)
    xvamd        XV-AMD (El-Khalek et al., 2025), AMD: ImageNet ViT-B/16 fine-tuned (85.8 M,
                 torchvision weights converted once, ImageNet mean / std normalisation)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from ..config import DISEASES, N_CLASSES
from ..data import GradeDataset, loader, read_csv, row_grades, split_rows
from ..metrics import grading_report, qwk

DEFAULT_SIZE = {"swinecat": 256, "medvit_v2": 224, "mstnet": 96, "aesnet": 224, "xvamd": 224}
DR_SIZE = {"medvit_v2": 128, "mstnet": 96}
DEFAULT_BATCH = {"swinecat": 16, "medvit_v2": 16, "mstnet": 32, "aesnet": 16, "xvamd": 16}
PRIMARY_DISEASE = {"mstnet": "DR", "aesnet": "Glaucoma", "xvamd": "AMD"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Classifier(keras.Model):
    """Input in [-1, 1] -> the network's own preprocessing -> logits."""

    def __init__(self, net, preprocess: str = "none", **kw):
        super().__init__(**kw)
        self.net, self.preprocess = net, preprocess

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        if self.preprocess == "imagenet":
            x = ((x + 1) / 2 - MEAN) / STD
        elif self.preprocess == "caffe":                 # Keras ResNet-50
            x = keras.applications.resnet.preprocess_input((x + 1) * 127.5)
        return self.net(x, training=training)


def build_finetune_model(name: str, n_classes: int, pretrained: bool = True, size: int | None = None):
    name = name.lower()
    size = size or DEFAULT_SIZE.get(name)
    if name == "swinecat":
        from ..swinecat_stream import SwinECATStream
        m = Classifier(SwinECATStream(dim=n_classes, size=size, pretrained=pretrained))  # proj = classifier
    elif name == "medvit_v2":
        from .medvit_v2 import MedViTV2
        m = Classifier(MedViTV2(n_classes), "imagenet")
    elif name == "mstnet":
        from .mstnet import MSTNet
        m = Classifier(MSTNet(n_classes, size=size), "imagenet")
    elif name == "aesnet":
        from .aesnet import AESNet
        m = Classifier(AESNet(n_classes, pretrained, size), "caffe")
    elif name == "xvamd":
        from ..backbones import vit_b_16
        m = Classifier(vit_b_16(pretrained, n_classes), "imagenet")
    else:
        raise ValueError(f"unknown model {name}; choose from {sorted(DEFAULT_SIZE)}")
    m(tf.zeros((1, size, size, 3)))
    return m


def _predict(model, dl, d):
    infer = tf.function(lambda x: tf.nn.softmax(model(x, training=False)), reduce_retracing=True)
    probs, ys = [], []
    for x, y, _ in dl:
        probs.append(infer(x).numpy())
        ys.append(y[:, d])
    return np.concatenate(probs), np.concatenate(ys)


def train_finetune(args):
    """args: csv, out, model, seed, batch, workers, epochs, patience, diseases,
    image_size (optional), no_pretrained."""
    keras.utils.set_random_seed(args.seed)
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
        model = build_finetune_model(args.model, k, not getattr(args, "no_pretrained", False), size)
        tr = loader(GradeDataset(sel["train"], size, True, aug="flips"), batch, True, args.workers)
        va = loader(GradeDataset(sel["val"], size), batch, False, args.workers)
        sched = keras.optimizers.schedules.CosineDecay(3e-5, decay_steps=max(args.epochs * len(tr), 1))
        opt = keras.optimizers.AdamW(sched, weight_decay=1e-4)
        tvars = model.trainable_variables
        opt.build(tvars)

        @tf.function(reduce_retracing=True)
        def step(x, y):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(y, model(x, training=True)))
            grads = tape.gradient(loss, tvars)
            opt.apply_gradients([(g, v) for g, v in zip(grads, tvars) if g is not None])
            return loss

        best, wait, log = -1e9, 0, []
        ckpt = out_dir / f"best_{name}.weights.h5"
        for ep in range(1, args.epochs + 1):
            t0, tot, n = time.time(), 0.0, 0
            for x, y, _ in tr:
                tot += float(step(x, y[:, d])) * len(x)
                n += len(x)
            p, yv = _predict(model, va, d)
            score = qwk(yv, p.argmax(1), k)
            log.append({"disease": name, "epoch": ep, "loss": tot / max(n, 1), "val_qwk": score,
                        "sec": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
            if score > best:
                best, wait = score, 0
                model.save_weights(str(ckpt))
            else:
                wait += 1
                if wait >= args.patience:
                    break
        (out_dir / f"train_log_{name}.json").write_text(json.dumps(log, indent=1))
        model.load_weights(str(ckpt))
        report[f"best_val_qwk_{name}"] = best
        if sel["test"]:
            te = loader(GradeDataset(sel["test"], size), batch, False, args.workers)
            probs, yt = _predict(model, te, d)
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
