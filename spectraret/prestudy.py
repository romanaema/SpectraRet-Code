"""Sec. 4, Table 5, Fig. 2 and gate P0 - spectral pre-study of wavelet band energy.

No deep-learning framework needed (numpy, OpenCV, PyWavelets, scipy).

Per image: resize to 512 x 512, CLAHE on the lightness channel (clip limit 2.0, 8 x 8 tiles),
z-score per channel, convert to luma, four-level db4 DWT (PyWavelets). Band energy is the
sum of squared coefficients of the approximation A and of the three detail sub-bands of each
level D1 (finest) .. D4 (coarsest). Two normalisations: fraction of the total energy, and
detail-relative energy (the four detail levels renormalised among themselves, because A
holds about 95% of the energy).

Tests: Kruskal-Wallis (Kruskal & Wallis, 1952) with effect size
    eta^2 = (H - k + 1) / (n - k)          (Tomczak & Tomczak, 2014)
  * between the task-specific collections, all images;
  * between collections within each BMRD centre that supplied more than one disease;
  * between acquisition sources within each disease (each public dataset and each BMRD
    collection centre is one source).
These are associations between collections, not disease effects (collections include their
normal images).

Input CSV:  image, collection (DR | Glaucoma | AMD), source [, centre] [, is_bmrd]
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BANDS = ("A", "D1", "D2", "D3", "D4")
REL = ("D1_rel", "D2_rel", "D3_rel", "D4_rel")
EFFECT_LIMITS = {"small": 0.01, "medium": 0.06, "large": 0.14}     # conventional eta^2 cut-offs


def preprocess(path, size: int = 512, clip: float = 2.0, tiles: int = 8):
    """-> luma image (size, size) float64 after CLAHE on L and per-channel z-scoring."""
    import cv2
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float64)
    rgb = (rgb - rgb.mean(axis=(0, 1))) / (rgb.std(axis=(0, 1)) + 1e-8)
    return rgb @ np.array([0.299, 0.587, 0.114])


def band_energies(luma, wavelet: str = "db4", level: int = 4):
    """Energy fractions of A, D1..D4 and the detail-relative D1..D4."""
    import pywt
    coeffs = pywt.wavedec2(luma, wavelet, level=level)  # [A_L, (H_L, V_L, D_L), ..., (H_1, V_1, D_1)]
    e_a = float((coeffs[0] ** 2).sum())
    e_d = [float(sum((c ** 2).sum() for c in coeffs[level - j + 1])) for j in range(1, level + 1)]  # D1..D4
    total = e_a + sum(e_d)
    out = {"A": e_a / total, **{f"D{j}": e_d[j - 1] / total for j in range(1, level + 1)}}
    out.update({f"D{j}_rel": e_d[j - 1] / sum(e_d) for j in range(1, level + 1)})
    return out


def _one(args):
    path, size = args
    try:
        return band_energies(preprocess(path, size))
    except Exception as exc:                            # unreadable file: reported, not fatal
        return {"error": f"{type(exc).__name__}: {exc}"}


def compute_energies(rows, size: int = 512, workers: int = 4):
    jobs = [(r["image"], size) for r in rows]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_one, jobs, chunksize=16))
    else:
        res = [_one(j) for j in jobs]
    out = []
    for r, e in zip(rows, res):
        out.append({**r, **e})
    return out


def kruskal_eta2(groups):
    """Kruskal-Wallis H, p and eta^2 = (H - k + 1) / (n - k) over a list of 1-D samples."""
    from scipy.stats import kruskal
    groups = [np.asarray(g, float) for g in groups if len(g) > 0]
    k, n = len(groups), sum(len(g) for g in groups)
    if k < 2 or n <= k:
        return {"H": float("nan"), "p": float("nan"), "eta2": float("nan"), "k": k, "n": n}
    h, p = kruskal(*groups)
    return {"H": float(h), "p": float(p), "eta2": float((h - k + 1) / (n - k)), "k": k, "n": n}


def _is_bmrd(r):
    v = str(r.get("is_bmrd", "")).strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return str(r["source"]).lower().startswith("bmrd")


def _source_key(r):
    """Each public dataset is one source; each BMRD collection centre is one source."""
    return f"{r['source']}:{r.get('centre', '')}" if _is_bmrd(r) else r["source"]


def compare(rows, key, bands, label):
    """Kruskal-Wallis across the groups given by key(row), for each band."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    res = {"comparison": label, "n": len(rows), "n_bmrd": sum(_is_bmrd(r) for r in rows),
           "groups": {g: len(v) for g, v in sorted(groups.items())}, "bands": {}}
    for b in bands:
        res["bands"][b] = kruskal_eta2([[r[b] for r in v] for v in groups.values()])
    finite = {b: v for b, v in res["bands"].items() if np.isfinite(v["eta2"])}
    if finite:
        best = max(finite, key=lambda b: finite[b]["eta2"])
        res["largest"] = {"band": best, **finite[best]}
    return res


def run_prestudy(rows, bands_all=BANDS + REL):
    rows = [r for r in rows if "error" not in r]
    out = {"n_images": len(rows), "comparisons": []}
    # between task-specific collections, all images (Table 5 reports the detail-relative bands)
    out["comparisons"].append(compare(rows, lambda r: r["collection"], REL + BANDS,
                                      "between collections, all images"))
    # between collections within each BMRD centre that supplied more than one disease
    bmrd = [r for r in rows if _is_bmrd(r)]
    for c in sorted({r.get("centre", "") for r in bmrd}):
        sub = [r for r in bmrd if r.get("centre", "") == c]
        cols = sorted({r["collection"] for r in sub})
        if len(cols) > 1:
            out["comparisons"].append(compare(sub, lambda r: r["collection"], bands_all,
                                              f"between collections, within centre {c} ({', '.join(cols)})"))
    # between acquisition sources within each disease
    for d in ("DR", "Glaucoma", "AMD"):
        sub = [r for r in rows if r["collection"] == d]
        if len({_source_key(r) for r in sub}) > 1:
            out["comparisons"].append(compare(sub, _source_key, bands_all, f"between sources, {d} images"))
    # Fig. 2a: median detail-relative energy per collection, % difference from the mean of
    # the collection medians
    med = {c: {b: float(np.median([r[b] for r in rows if r["collection"] == c])) for b in REL}
           for c in sorted({r["collection"] for r in rows})}
    fig2a = {}
    for b in REL:
        m = np.mean([med[c][b] for c in med])
        fig2a[b] = {c: 100 * (med[c][b] - m) / m for c in med}
    out["collection_medians"] = med
    out["fig2a_percent_difference"] = fig2a
    out["effect_limits"] = EFFECT_LIMITS
    return out


def read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    root = Path(csv_path).resolve().parent
    for r in rows:
        p = Path(r["image"])
        r["image"] = str(p if p.is_absolute() else root / p)
    return rows


def main(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "band_energies.csv"
    if cache.exists() and not args.recompute:
        rows = read_rows(cache)
        for r in rows:
            for b in BANDS + REL:
                if r.get(b, "") != "":
                    r[b] = float(r[b])
        print(f"read cached energies of {len(rows)} images from {cache}")
    else:
        rows = compute_energies(read_rows(args.csv), args.size, args.workers)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(cache, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        bad = sum("error" in r and r["error"] for r in rows)
        print(f"band energies of {len(rows)} images -> {cache} ({bad} unreadable)")
    rows = [r for r in rows if not r.get("error")]
    res = run_prestudy(rows)
    (out_dir / "prestudy.json").write_text(json.dumps(res, indent=1))
    for c in res["comparisons"]:
        lg = c.get("largest", {})
        print(f"{c['comparison']:60s} n={c['n']:6d}  largest eta2 {lg.get('eta2', float('nan')):.3f} "
              f"({lg.get('band', '-')}, H={lg.get('H', float('nan')):.1f}, p={lg.get('p', float('nan')):.2g})")
    return res
