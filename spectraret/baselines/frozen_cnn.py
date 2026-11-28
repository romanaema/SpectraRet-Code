"""Sec. 6.1 (i), Table 9 - ten ImageNet CNNs (keras.applications) as frozen feature extractors
with a 2-layer head.

224 x 224 input, ImageNet weights frozen, global-average-pooled features, head
Dense(256) -> ReLU -> Dropout(0.4) -> Dense(k); one model per disease; Adam lr 1e-3,
batch 32, up to 40 epochs, early stopping on validation QWK (patience 8); no augmentation,
because the head is trained on cached frozen features (Table 7). Each backbone gets its own
Keras preprocess_input.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from ..config import DISEASES, N_CLASSES
from ..data import GradeDataset, loader, read_csv, row_grades, split_rows
from ..metrics import grading_report, qwk

FROZEN_CNNS = ("vgg16", "resnet50", "resnet101", "inception_v3", "inception_resnet_v2", "xception",
               "densenet121", "mobilenet_v2", "efficientnet_b0", "convnext_tiny")


def _app(name):
    A = keras.applications
    return {"vgg16": (A.VGG16, A.vgg16.preprocess_input),
            "resnet50": (A.ResNet50, A.resnet.preprocess_input),
            "resnet101": (A.ResNet101, A.resnet.preprocess_input),
            "inception_v3": (A.InceptionV3, A.inception_v3.preprocess_input),
            "inception_resnet_v2": (A.InceptionResNetV2, A.inception_resnet_v2.preprocess_input),
            "xception": (A.Xception, A.xception.preprocess_input),
            "densenet121": (A.DenseNet121, A.densenet.preprocess_input),
            "mobilenet_v2": (A.MobileNetV2, A.mobilenet_v2.preprocess_input),
            "efficientnet_b0": (A.EfficientNetB0, A.efficientnet.preprocess_input),
            "convnext_tiny": (A.ConvNeXtTiny, A.convnext.preprocess_input)}[name]


def build_frozen_backbone(name: str, pretrained: bool = True, size: int = 224):
    """-> (backbone mapping preprocessed (b, size, size, 3) to (b, F), preprocess_input, F)."""
    if name not in FROZEN_CNNS:
        raise ValueError(f"unknown backbone {name}; choose from {FROZEN_CNNS}")
    app, prep = _app(name)
    net = app(include_top=False, weights="imagenet" if pretrained else None, input_shape=(size, size, 3),
              pooling="avg")
    net.trainable = False
    return net, prep, int(net.output.shape[-1])


def from_unit_range(x):
    """[-1, 1] -> 0..255, the input range of Keras preprocess_input."""
    return (x + 1.0) * 127.5


def mlp_head(k: int, hidden: int = 256, drop: float = 0.4):
    return keras.Sequential([layers.Dense(hidden, activation="relu"), layers.Dropout(drop), layers.Dense(k)])


class FrozenCNN(keras.Model):
    """Frozen backbone + 2-layer head; input in [-1, 1] (used for cost measurement)."""

    def __init__(self, name: str, n_classes: int, pretrained: bool = True, size: int = 224, **kw):
        super().__init__(**kw)
        self.backbone, self.prep, _ = build_frozen_backbone(name, pretrained, size)
        self.head = mlp_head(n_classes)

    def build(self, input_shape):
        self.built = True

    def call(self, x, training=False):
        return self.head(self.backbone(self.prep(from_unit_range(x)), training=False), training=training)


def extract(backbone, prep, rows, size, batch):
    infer = tf.function(lambda x: backbone(prep(from_unit_range(x)), training=False), reduce_retracing=True)
    feats = [infer(x).numpy() for x, _, _ in loader(GradeDataset(rows, size), batch, False)]
    return np.concatenate(feats) if feats else np.zeros((0, int(backbone.output.shape[-1])), np.float32)


def train_head(f_tr, y_tr, f_va, y_va, k, epochs=40, patience=8, lr=1e-3, batch=32, seed=0):
    keras.utils.set_random_seed(seed)
    head = mlp_head(k)
    head(tf.zeros((1, f_tr.shape[1])))
    opt = keras.optimizers.Adam(lr)
    opt.build(head.trainable_variables)

    @tf.function(reduce_retracing=True)
    def step(f, y):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(y, head(f, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, head.trainable_variables), head.trainable_variables))
        return loss

    rng = np.random.default_rng(seed)
    best, best_w, wait = -1e9, None, 0
    for _ in range(epochs):
        perm = rng.permutation(len(f_tr))
        for s in range(0, len(f_tr), batch):
            i = perm[s:s + batch]
            step(f_tr[i], y_tr[i])
        score = qwk(y_va, head(f_va, training=False).numpy().argmax(1), k)
        if score > best:
            best, best_w, wait = score, head.get_weights(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    head.set_weights(best_w)
    return head, best


def train_frozen_cnn(args):
    """args: csv, out, backbone, seed, batch, epochs (40), patience (8), image_size (224),
    diseases (optional subset), no_pretrained."""
    rows = read_csv(args.csv)
    parts = {s: split_rows(rows, s) for s in ("train", "val", "test")}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = getattr(args, "image_size", None) or 224
    cache = out_dir.parent / f"features_{args.backbone}_{size}_{Path(args.csv).stem}.npz"
    if cache.exists():
        z = np.load(cache)
        feats = {s: z[s] for s in parts}
    else:
        t0 = time.time()
        backbone, prep, _ = build_frozen_backbone(args.backbone, not getattr(args, "no_pretrained", False), size)
        feats = {s: extract(backbone, prep, r, size, args.batch) for s, r in parts.items()}
        np.savez_compressed(cache, **feats)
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
        ys = {s: np.array([row_grades(parts[s][i])[d] for i in sel[s]], np.int64) for s in parts}
        head, best = train_head(feats["train"][sel["train"]], ys["train"], feats["val"][sel["val"]], ys["val"], k,
                                args.epochs, args.patience, 1e-3, 32, args.seed)
        if sel["test"]:
            probs = tf.nn.softmax(head(feats["test"][sel["test"]], training=False)).numpy()
            report["test"][name] = grading_report(ys["test"], probs, k)
            full = np.full((n_te, k), np.nan, np.float32)
            full[sel["test"]] = probs
            pred_arrays[f"probs_{name}"] = full
        report[f"best_val_qwk_{name}"] = best
        head.save_weights(str(out_dir / f"head_{name}.weights.h5"))
    if n_te:
        y = np.array([[g if g is not None else 0 for g in row_grades(r)] for r in parts["test"]])
        m = np.array([[g is not None for g in row_grades(r)] for r in parts["test"]])
        np.savez_compressed(out_dir / "test_predictions.npz", y=y, m=m,
                            image=np.array([r["image"] for r in parts["test"]]), **pred_arrays)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({n: v["qwk"] for n, v in report["test"].items()}))
    return report
