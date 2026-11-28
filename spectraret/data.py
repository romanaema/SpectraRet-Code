"""CSV datasets for Stage 1 (segmentation) and Stage 2 (grading), the augmentation, and a
small batch loader. Framework-free (numpy + PIL); batches are channels-last numpy arrays that
the TensorFlow training loops consume.

Paths in the CSV are relative to the CSV file or absolute.

Grading CSV:        image, split, DR, Glaucoma, AMD
    split  = train | val | test
    grades = 0..3 for DR and Glaucoma, 0..2 for AMD; empty (or -1) = no label for that disease
Segmentation CSV:   image, split, mask, group
    mask  = 16-bit PNG, bit c set where channel c is present (config.SEG_CHANNELS)
    group = DR | AMD | Glaucoma - the channels the annotator marked; the other channels of
            that image are unknown, not absent, and are left out of the loss.

Augmentation (training only): H/V flips (joint with the mask), brightness +-12,
contrast [0.9, 1.1]; random flips only for the fine-tuned baselines. Images are resized
(128 x 128 for SpectraRet) and scaled to [-1, 1].
"""
from __future__ import annotations

import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import DISEASES, N_CLASSES, SEG_CHANNELS, SEG_GROUPS


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    root = Path(path).resolve().parent
    for r in rows:
        for key in ("image", "mask"):
            if r.get(key):
                p = Path(r[key])
                r[key] = str(p if p.is_absolute() else root / p)
    return rows


def split_rows(rows, split):
    return [r for r in rows if r.get("split", "").strip().lower() == split]


def parse_grade(value, k):
    v = (value or "").strip()
    if v.lower() in ("", "-1", "nan", "na", "none"):
        return None
    g = int(float(v))
    if not 0 <= g < k:
        raise ValueError(f"grade {g} outside 0..{k - 1}")
    return g


def row_grades(row):
    """[DR, Glaucoma, AMD] grades of one CSV row, None where unlabelled."""
    return [parse_grade(row.get(name, row.get(name.lower(), "")), k) for name, k in zip(DISEASES, N_CLASSES)]


def load_rgb(path, size):
    from PIL import Image
    img = Image.open(path).convert("RGB").resize((size, size), Image.BOX)
    return np.asarray(img, dtype=np.float32)


def augment(img, mask=None, mode: str = "full"):
    """img in 0..255, HWC; mask HWC. mode: full (SpectraRet: flips, brightness, contrast) |
    flips (transformer and disease-specific baselines, Table 7) | none."""
    if mode == "none":
        return img, mask
    if random.random() < 0.5:
        img = img[:, ::-1]
        mask = None if mask is None else mask[:, ::-1]
    if random.random() < 0.5:
        img = img[::-1]
        mask = None if mask is None else mask[::-1]
    if mode == "flips":
        return img, mask
    img = img + random.uniform(-12, 12)
    mean = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean) * random.uniform(0.9, 1.1) + mean
    return np.clip(img, 0, 255), mask


def to_input(img):
    """0..255 HWC -> [-1, 1] float32."""
    return (np.ascontiguousarray(img, dtype=np.float32) / 127.5 - 1.0).astype(np.float32)


def decode_mask(path, size):
    """16-bit bit mask -> (size, size, 11) float32 in {0, 1} (nearest-neighbour resize)."""
    from PIL import Image
    bits = np.asarray(Image.open(path).resize((size, size), Image.NEAREST)).astype(np.int64)
    return ((bits[..., None] >> np.arange(len(SEG_CHANNELS))) & 1).astype(np.float32)


class GradeDataset:
    """-> image (H, W, 3) in [-1, 1], grades y (3,) int64, label mask m (3,) bool."""

    def __init__(self, rows, size: int = 128, train: bool = False, aug: str = "full"):
        self.rows, self.size, self.train, self.aug = rows, size, train, aug

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = load_rgb(r["image"], self.size)
        if self.train:
            img, _ = augment(img, mode=self.aug)
        g = row_grades(r)
        y = np.array([0 if v is None else v for v in g], np.int64)
        m = np.array([v is not None for v in g])
        return to_input(img), y, m


class SegDataset:
    """-> image (H, W, 3) in [-1, 1], target (H, W, 11) in {0, 1}, supervised channels (11,)."""

    def __init__(self, rows, size: int = 128, train: bool = False):
        self.rows, self.size, self.train = rows, size, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = load_rgb(r["image"], self.size)
        chans = decode_mask(r["mask"], self.size)
        if self.train:
            img, chans = augment(img, chans)
        sup = np.zeros(len(SEG_CHANNELS), np.float32)
        sup[list(SEG_GROUPS[r["group"]])] = 1.0
        return to_input(img), np.ascontiguousarray(chans), sup


class Loader:
    """Iterates over a dataset in batches of stacked numpy arrays. shuffle uses Python's
    `random` (seeded by train.set_seed); `weights` draws a weighted sample with replacement
    (lesion-balanced batches); `workers` > 0 loads images in threads."""

    def __init__(self, ds, batch, shuffle=False, workers=0, drop_last=False, weights=None):
        self.ds, self.batch, self.shuffle, self.workers = ds, batch, shuffle, workers
        self.drop_last, self.weights = drop_last, weights
        self.dataset = ds

    def __len__(self):
        n = len(self.ds)
        return n // self.batch if self.drop_last else -(-n // self.batch)

    def _order(self):
        n = len(self.ds)
        if self.weights is not None:
            return random.choices(range(n), weights=self.weights, k=n)
        idx = list(range(n))
        if self.shuffle:
            random.shuffle(idx)
        return idx

    def __iter__(self):
        idx = self._order()
        stop = len(idx) - (len(idx) % self.batch if self.drop_last else 0)
        pool = ThreadPoolExecutor(self.workers) if self.workers > 0 else None
        try:
            for s in range(0, stop, self.batch):
                chunk = idx[s:s + self.batch]
                items = list(pool.map(self.ds.__getitem__, chunk)) if pool else [self.ds[i] for i in chunk]
                yield tuple(np.stack(col) for col in zip(*items))
        finally:
            if pool:
                pool.shutdown()


def loader(ds, batch, shuffle, workers=0, drop_last=False, weights=None):
    return Loader(ds, batch, shuffle, workers, drop_last, weights)
