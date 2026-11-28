"""Sec. 7.7, Tables 20-21 - grading alone and jointly with lesion segmentation.

One shared ImageNet MobileNetV2 encoder (Keras) at 256 x 256 (frozen; --unfreeze-from 13
unfreezes blocks 13.. as in the run that collapsed to the majority class), and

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
--mc-dropout p adds spatial dropout to the decoder (MC-dropout variant).

Images that appear in both the grading and the segmentation CSV are merged by path, so no
test image is counted twice (the original joint runs counted 23 twice).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from .config import DISEASES, N_CLASSES, SEG_CHANNELS, SEG_GROUPS
from .data import augment, decode_mask, load_rgb, loader, read_csv, row_grades, split_rows, to_input
from .heads import GradingHead
from .layers import MCSpatialDropout, conv_bn_relu
from .losses import masked_ce, masked_seg_terms
from .metrics import macro_f1, qwk
from .train import set_seed

LESIONS = SEG_CHANNELS[:9]                             # MA HEM HE SE IRMA NV Drusen GA CNV (Table 21)
TAPS = {"s2": "expanded_conv_project_BN", "s4": "block_2_add", "s8": "block_5_add", "s16": "block_12_add",
        "s32": "out_relu"}


def _block_index(name):
    """Keras MobileNetV2 layer -> torchvision-style block index (stem 0, blocks 1-17, head 18)."""
    if name.startswith("expanded_conv"):
        return 1
    m = re.match(r"block_(\d+)_", name)
    if m:
        return int(m.group(1)) + 1
    return 18 if name.startswith(("Conv_1", "out_relu")) else 0


class SharedEncoder(keras.Model):
    def __init__(self, size=256, pretrained: bool = True, unfreeze_from: int | None = None, **kw):
        super().__init__(**kw)
        base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                              weights="imagenet" if pretrained else None)
        self.net = keras.Model(base.input, {k: base.get_layer(v).output for k, v in TAPS.items()}, name="mnv2_taps")
        self.unfreeze_from = unfreeze_from
        for layer in self.net.layers:
            layer.trainable = unfreeze_from is not None and _block_index(layer.name) >= unfreeze_from

    def call(self, x, training=False):
        # frozen layers always run in inference mode; unfrozen blocks follow `training`
        return self.net(x, training=training and self.unfreeze_from is not None)


class UNetDecoder(layers.Layer):
    """Small U-Net-style decoder: up-sample, concatenate the skip, two 3x3 convs."""

    levels = ("s16", "s8", "s4", "s2")

    def __init__(self, n_out=len(SEG_CHANNELS), widths=(256, 128, 64, 32, 32), drop=0.0, **kw):
        super().__init__(**kw)
        self.top = conv_bn_relu(widths[0], 1)
        self.blocks = [self._block(w) for w in widths[1:]]
        self.drop = MCSpatialDropout(drop) if drop > 0 else None
        self.out = layers.Conv2D(n_out, 1, bias_initializer=keras.initializers.Constant(-4.0))

    def _block(self, w):
        return keras.Sequential([conv_bn_relu(w, 3), conv_bn_relu(w, 3)])

    def call(self, feats, size, training=False):
        h = self.top(feats["s32"], training=training)
        for lvl, blk in zip(self.levels, self.blocks):
            h = tf.image.resize(h, tf.shape(feats[lvl])[1:3], method="bilinear")
            h = blk(tf.concat([h, feats[lvl]], -1), training=training)
            if self.drop is not None:
                h = self.drop(h, training=training)
        return tf.image.resize(self.out(h), size, method="bilinear")


class HybridAttention(layers.Layer):
    """Channel (squeeze-excitation) then spatial attention."""

    def __init__(self, c, r=8, **kw):
        super().__init__(**kw)
        self.ch = keras.Sequential([layers.Dense(max(c // r, 4), activation="relu"), layers.Dense(c, activation="sigmoid")])
        self.sp = layers.Conv2D(1, 7, padding="same", activation="sigmoid")

    def call(self, x):
        x = x * self.ch(tf.reduce_mean(x, axis=[1, 2]))[:, None, None]
        return x * self.sp(tf.concat([tf.reduce_mean(x, -1, keepdims=True), tf.reduce_max(x, -1, keepdims=True)], -1))


class ResMultiScale(layers.Layer):
    """Residual multi-scale block: parallel 3 x 3 convs at dilations 1, 2, 3, fused by 1 x 1."""

    def __init__(self, cout, **kw):
        super().__init__(**kw)
        self.branches = [conv_bn_relu(cout, 3, d) for d in (1, 2, 3)]
        self.fuse = conv_bn_relu(cout, 1, act=False)
        self.skip = layers.Conv2D(cout, 1, use_bias=False)
        self.att = HybridAttention(cout)

    def call(self, x, training=False):
        h = self.fuse(tf.concat([b(x, training=training) for b in self.branches], -1), training=training)
        return tf.nn.relu(self.att(h) + self.skip(x))


class RMHADecoder(UNetDecoder):
    """Larger RMHA-Net-style decoder."""

    def __init__(self, n_out=len(SEG_CHANNELS), widths=(384, 192, 96, 64, 48), drop=0.0, **kw):
        super().__init__(n_out, widths, drop, **kw)

    def _block(self, w):
        return ResMultiScale(w)


class JointModel(keras.Model):
    def __init__(self, config: str = "C3", decoder: str = "unet", pretrained: bool = True, size: int = 256,
                 unfreeze_from: int | None = None, mc_dropout: float = 0.0, uncertainty_weighting: bool = False, **kw):
        super().__init__(**kw)
        if config not in ("C1", "C2", "C3", "C3a"):
            raise ValueError("config must be C1, C2, C3 or C3a")
        self.config = config
        self.encoder = SharedEncoder(size, pretrained, unfreeze_from)
        self.grade, self.segment, self.link = config != "C2", config != "C1", config == "C3"
        self.uncertainty_weighting = uncertainty_weighting
        if self.segment:
            self.decoder = (UNetDecoder if decoder == "unet" else RMHADecoder)(drop=mc_dropout)
        if self.grade:
            self.proj = layers.Dense(256)
            self.heads = [GradingHead(256, k) for k in N_CLASSES]

    def build(self, input_shape):
        if self.link:
            self.gate = self.add_weight(shape=(), initializer="zeros", name="gate")
        if self.uncertainty_weighting:
            self.log_vars = self.add_weight(shape=(3,), initializer="zeros", name="log_vars")
        self.built = True

    def gate_value(self):
        return float(abs(np.tanh(self.gate.numpy()))) if self.link else float("nan")

    def call(self, x, training=False):
        feats = self.encoder(x, training=training)
        seg = self.decoder(feats, tf.shape(x)[1:3], training=training) if self.segment else None
        logits = None
        if self.grade:
            f = feats["s32"]
            if self.link:
                a = tf.reduce_max(tf.sigmoid(seg[..., :len(LESIONS)]), -1, keepdims=True)
                a = tf.nn.max_pool2d(a, x.shape[1] // f.shape[1], x.shape[1] // f.shape[1], "VALID")
                f = f * (1 + tf.tanh(self.gate) * a)
            e = self.proj(tf.reduce_mean(f, axis=[1, 2]))
            logits = [h(e, training=training) for h in self.heads]
        return {"seg": seg, "logits": logits}

    def joint_loss(self, out, y, m, target, sup):
        terms = []
        if self.grade:
            terms.append(masked_ce(out["logits"], y, m))
        if self.segment:
            terms += list(masked_seg_terms(out["seg"], target, sup))
        if not self.uncertainty_weighting:
            return tf.add_n(terms)
        s = [self.log_vars[i] for i in (range(len(terms)) if self.grade else range(1, 1 + len(terms)))]
        return tf.add_n([tf.exp(-si) * t + si for si, t in zip(s, terms)])


class JointDataset:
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
        it = self.items[i]
        img = load_rgb(self.paths[i], self.size)
        n_c = len(SEG_CHANNELS)
        chans = np.zeros((self.size, self.size, n_c), np.float32)
        sup = np.zeros(n_c, np.float32)
        if "mask" in it:
            chans = decode_mask(it["mask"], self.size)
            sup[list(SEG_GROUPS[it["group"]])] = 1.0
        if self.train:
            img, chans = augment(img, chans)
        g = it.get("grades", [None] * len(DISEASES))
        y = np.array([0 if v is None else v for v in g], np.int64)
        m = np.array([v is not None for v in g])
        return to_input(img), y, m, np.ascontiguousarray(chans), sup


def lesion_balanced_weights(ds):
    groups = [ds.group_of(i) for i in range(len(ds))]
    freq = Counter(groups)
    return [1.0 / freq[g] for g in groups]


def evaluate(model, dl):
    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    logits_all, ys, ms = [[] for _ in DISEASES], [], []
    c = len(SEG_CHANNELS)
    inter, denom, seen = np.zeros(c), np.zeros(c), np.zeros(c)
    for x, y, m, t, s in dl:
        out = infer(x)
        if out["logits"] is not None:
            for d in range(len(DISEASES)):
                logits_all[d].append(out["logits"][d].numpy())
        ys.append(y)
        ms.append(m)
        if out["seg"] is not None:
            p = (tf.sigmoid(out["seg"]).numpy() >= 0.5).astype(np.float64)
            mm = s[:, None, None, :]
            inter += (p * t * mm).sum(axis=(0, 1, 2))     # pixels pooled over images (Table 21)
            denom += ((p + t) * mm).sum(axis=(0, 1, 2))
            seen += s.sum(0)
    res = {}
    if logits_all[0]:
        y, m = np.concatenate(ys), np.concatenate(ms)
        q = []
        for d, (name, k) in enumerate(zip(DISEASES, N_CLASSES)):
            sel = m[:, d].astype(bool)
            if sel.any():
                pr = np.concatenate(logits_all[d])[sel].argmax(1)
                yt = y[sel, d]
                res[name] = {"qwk": qwk(yt, pr, k), "accuracy": float((pr == yt).mean()), "macro_f1": macro_f1(yt, pr, k)}
                q.append(res[name]["qwk"])
        res["macro_qwk"] = float(np.mean(q)) if q else float("nan")
    if seen.sum() > 0:
        dice = np.where(denom > 0, 2 * inter / np.maximum(denom, 1e-9), 0.0)
        per = {ch: float(dice[i]) for i, ch in enumerate(LESIONS) if seen[i] > 0}
        res["dice"] = per
        dr = [per[ch] for ch in LESIONS[:6] if ch in per]
        amd = [per[ch] for ch in LESIONS[6:] if ch in per]
        res["mean_dice_dr"] = float(np.mean(dr)) if dr else float("nan")
        res["mean_dice_amd"] = float(np.mean(amd)) if amd else float("nan")
        res["mean_dice_all"] = float(np.mean(list(per.values()))) if per else float("nan")
    res["gate_abs_tanh_g"] = model.gate_value()
    return res


def _select_score(res, model):
    parts = ([res.get("macro_qwk", float("nan"))] if model.grade else []) + \
            ([res.get("mean_dice_all", float("nan"))] if model.segment else [])
    parts = [p for p in parts if np.isfinite(p)]
    return float(np.mean(parts)) if parts else -1e9


def train_joint(args):
    """args: grade_csv, seg_csv, config, decoder, out, seed, batch, workers, epochs, patience,
    min_gain, image_size (256), unfreeze_from, mc_dropout, uncertainty_weighting,
    lesion_balanced, no_pretrained."""
    set_seed(args.seed)
    g_rows = read_csv(args.grade_csv) if args.grade_csv else []
    s_rows = read_csv(args.seg_csv) if args.seg_csv else []
    ds = {sp: JointDataset(split_rows(g_rows, sp) if args.config != "C2" else [],
                           split_rows(s_rows, sp) if args.config != "C1" else [], args.image_size, sp == "train")
          for sp in ("train", "val", "test")}
    weights = lesion_balanced_weights(ds["train"]) if args.lesion_balanced else None
    tr = loader(ds["train"], args.batch, True, args.workers, drop_last=True, weights=weights)
    mk = lambda d: loader(d, args.batch, False, args.workers)
    model = JointModel(args.config, args.decoder, not args.no_pretrained, args.image_size, args.unfreeze_from,
                       args.mc_dropout, args.uncertainty_weighting)
    model(tf.zeros((1, args.image_size, args.image_size, 3)))
    tvars = model.trainable_variables
    opt = keras.optimizers.Adam(1e-3)
    opt.build(tvars)

    @tf.function(reduce_retracing=True)
    def step(x, y, m, t, s):
        with tf.GradientTape() as tape:
            loss = model.joint_loss(model(x, training=True), y, m, t, s)
        grads = tape.gradient(loss, tvars)
        opt.apply_gradients([(g, v) for g, v in zip(grads, tvars) if g is not None])
        return loss

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, wait, log = -1e9, 0, []
    for ep in range(1, args.epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        for x, y, m, t, s in tr:
            tot += float(step(x, y, m, t, s)) * len(x)
            n += len(x)
        val = evaluate(model, mk(ds["val"]))
        score = _select_score(val, model)
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val": val, "val_score": score, "sec": time.time() - t0})
        print(json.dumps({"epoch": ep, "loss": log[-1]["loss"], "val_score": score, "gate": val["gate_abs_tanh_g"]}),
              flush=True)
        if score > best + args.min_gain:
            best, wait = score, 0
            model.save_weights(str(out / "best.weights.h5"))
        else:
            wait += 1
            if wait >= args.patience:
                break
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    model.load_weights(str(out / "best.weights.h5"))
    report = {"config": args.config, "decoder": args.decoder, "best_val_score": best,
              "test": evaluate(model, mk(ds["test"])) if len(ds["test"]) else {}}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["test"], indent=1))
    return report
