"""Sec. 3.2-3.3 and Table 4 - source-specific label encoding, cohort assembly and splitting.

No deep-learning framework needed. Grades are stored 0-based ("clinical Levels 1-4 are coded 0-3"):

    BMRD_DR        Levels 1-4              -> 0..3
    Messidor       grades 0-3              -> 0..3        (0->1, 1->2, 2->3, 3->4 in Level terms)
    IDRiD / ICDR   grades 0-4              -> 0, 1, 1, 2, 3  (0->1, 1-2->2, 3->3, 4->4)
    BMRD_Glaucoma  Levels 1-4              -> 0..3
    DRISHTI-GS     mean CDR of 4 observers -> [0, .3) [.3, .5) [.5, .7) [.7, 1]; boundaries go up
    BMRD_AMD       no / dry / wet          -> 0, 1, 2   (categorical, not ordered)

Numerical encoding does not make the sources clinically equivalent (Table 4 note).

Inventory CSV (one row per photograph):
    image, source, task, label  [, centre]
    task  = DR | Glaucoma | AMD;  label = the source's original label (Level, grade, CDR, word)

make_folds(): stratified five-fold splitting grouped by source-image file stem, with 15% of
each training fold (again grouped and stratified) reserved for validation and early
stopping. Writes fold_k.csv files in the grading-CSV format of data.py (image, split, DR,
Glaucoma, AMD) plus source / centre / stem columns. check_splits() is the automated split
check: it verifies that no file-stem group crosses train / val / test, and that every stem
is tested exactly once over the folds. It cannot detect duplicate photographs with
different file names or different photographs of the same patient (Sec. 3.3).
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DISEASES = ("DR", "Glaucoma", "AMD")   # duplicated from config.py so this module stays framework-free
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# ---------------------------------------------------------------------------------------
# Table 4 encodings
# ---------------------------------------------------------------------------------------
def _num(v) -> float:
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    if m is None:
        raise ValueError(f"no number in label {v!r}")
    return float(m.group())


def encode_level_1_4(v) -> int:
    """BMRD_DR and BMRD_Glaucoma: recorded Levels 1-4 -> 0..3."""
    g = int(_num(v))
    if not 1 <= g <= 4:
        raise ValueError(f"level {g} outside 1..4")
    return g - 1


def encode_messidor(v) -> int:
    """Messidor native grades 0-3 -> categories 1-4 -> 0..3 (ordinal encoding only)."""
    g = int(_num(v))
    if not 0 <= g <= 3:
        raise ValueError(f"Messidor grade {g} outside 0..3")
    return g


def encode_icdr(v) -> int:
    """IDRiD (and Messidor-2) ICDR grades 0-4: 0->1, 1-2->2, 3->3, 4->4, i.e. 0, 1, 1, 2, 3."""
    g = int(_num(v))
    if not 0 <= g <= 4:
        raise ValueError(f"ICDR grade {g} outside 0..4")
    return (0, 1, 1, 2, 3)[g]


CDR_EDGES = (0.3, 0.5, 0.7)


def encode_cdr(v) -> int:
    """DRISHTI-GS mean CDR -> proxy category; values on a boundary go to the higher category."""
    c = _num(v)
    if not 0 <= c <= 1:
        raise ValueError(f"CDR {c} outside [0, 1]")
    return sum(c >= e for e in CDR_EDGES)


AMD_WORDS = {"no": 0, "normal": 0, "none": 0, "no_amd": 0, "noamd": 0, "healthy": 0,
             "dry": 1, "dry_amd": 1, "dryamd": 1, "wet": 2, "wet_amd": 2, "wetamd": 2}


def encode_amd(v) -> int:
    """BMRD_AMD: no / dry / wet -> 0 / 1 / 2 (also accepts 0, 1, 2)."""
    s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
    if s in AMD_WORDS:
        return AMD_WORDS[s]
    g = int(_num(s))
    if g not in (0, 1, 2):
        raise ValueError(f"AMD label {v!r}")
    return g


ENCODERS = {
    "bmrd_dr": encode_level_1_4, "bmrd_glaucoma": encode_level_1_4, "bmrd_amd": encode_amd,
    "messidor": encode_messidor, "idrid": encode_icdr, "messidor-2": encode_icdr, "messidor2": encode_icdr,
    "drishti-gs": encode_cdr, "drishti_gs": encode_cdr, "drishti": encode_cdr,
}


def encode_label(source: str, label) -> int:
    key = source.strip().lower()
    for name, fn in ENCODERS.items():
        if key == name or key.startswith(name + "_") or key.startswith(name + "/"):
            return fn(label)
    raise KeyError(f"no Table 4 encoding for source {source!r}; known: {sorted(ENCODERS)}")


# ---------------------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------------------
def scan_folders(root, source: str, task: str, centre: str = ""):
    """Grading folders laid out as <root>/<label>/<image>: one inventory row per image, the
    folder name being the original label."""
    rows = []
    for sub in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for img in sorted(sub.rglob("*")):
            if img.suffix.lower() in IMAGE_EXT:
                rows.append({"image": str(img.resolve()), "source": source, "task": task,
                             "label": sub.name, "centre": centre})
    return rows


def read_inventory(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    root = Path(path).resolve().parent
    for r in rows:
        p = Path(r["image"])
        r["image"] = str(p if p.is_absolute() else (root / p).resolve())
        if r["task"] not in DISEASES:
            raise ValueError(f"task must be one of {DISEASES}: {r['task']!r}")
    return rows


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def file_stem(path: str, strip: str | None = None) -> str:
    """Source-image file stem, the grouping unit. `strip` is an optional regex removed from
    the end of the stem (e.g. r"_(left|right|crop\\d*)$") to merge derived copies."""
    s = Path(path).stem.lower()
    return re.sub(strip, "", s) if strip else s


# ---------------------------------------------------------------------------------------
# grouped, stratified splitting
# ---------------------------------------------------------------------------------------
def stratified_group_kfold(groups: dict, n_splits: int, seed: int = 0):
    """groups: {group id: Counter of strata}. Greedy assignment of groups (largest first,
    ties shuffled by seed) to the fold where adding the group increases the squared deviation
    from the target per-fold stratum counts (and fold size) least - the idea of sklearn's
    StratifiedGroupKFold. Returns {group: fold}."""
    rng = random.Random(seed)
    ids = list(groups)
    rng.shuffle(ids)
    ids.sort(key=lambda g: -sum(groups[g].values()))
    total = Counter()
    for c in groups.values():
        total.update(c)
    want_size = sum(total.values()) / n_splits
    fold_counts = [Counter() for _ in range(n_splits)]
    fold_size = [0] * n_splits
    assign = {}
    for g in ids:
        n_g = sum(groups[g].values())
        best, best_cost = 0, None
        for f in range(n_splits):
            cost = 0.0
            for s, c in groups[g].items():              # only the strata the group changes
                want = total[s] / n_splits
                cost += ((fold_counts[f][s] + c - want) ** 2 - (fold_counts[f][s] - want) ** 2) / max(want, 1)
            cost += ((fold_size[f] + n_g - want_size) ** 2 - (fold_size[f] - want_size) ** 2) / max(want_size, 1)
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = f, cost
        assign[g] = best
        fold_counts[best].update(groups[g])
        fold_size[best] += sum(groups[g].values())
    return assign


def make_folds(inventory, out_dir, n_splits: int = 5, val_frac: float = 0.15, seed: int = 0,
               stem_strip: str | None = None):
    """Encode labels (Table 4), group by file stem, stratify on (task, grade), and write
    fold_0.csv .. fold_{n-1}.csv in the grading-CSV format."""
    rows = []
    for r in inventory:
        grade = encode_label(r["source"], r["label"])
        row = {"image": r["image"], "source": r["source"], "centre": r.get("centre", ""),
               "task": r["task"], "stem": file_stem(r["image"], stem_strip)}
        for d in DISEASES:
            row[d] = grade if d == r["task"] else ""
        rows.append(row)
    by_stem = defaultdict(list)
    for r in rows:
        by_stem[r["stem"]].append(r)
    groups = {g: Counter(f"{r['task']}:{r[r['task']]}" for r in rs) for g, rs in by_stem.items()}
    fold_of = stratified_group_kfold(groups, n_splits, seed)
    n_val = max(2, round(1 / val_frac))                 # 15% -> 7 parts, one of them validation
    out_dir = Path(out_dir)
    fields = ["image", "split", *DISEASES, "source", "centre", "task", "stem", "fold"]
    summary = {}
    for k in range(n_splits):
        train_groups = {g: c for g, c in groups.items() if fold_of[g] != k}
        val_part = stratified_group_kfold(train_groups, n_val, seed + 1000 + k)
        out = []
        for g, rs in by_stem.items():
            split = "test" if fold_of[g] == k else ("val" if val_part.get(g) == 0 else "train")
            out.extend({**r, "split": split, "fold": k} for r in rs)
        write_csv(out_dir / f"fold_{k}.csv", out, fields)
        summary[f"fold_{k}"] = {s: dict(Counter(f"{r['task']}:{r[r['task']]}" for r in out if r["split"] == s))
                                for s in ("train", "val", "test")}
    write_csv(out_dir / "cohort.csv", [{**r, "split": "", "fold": fold_of[r["stem"]]} for r in rows], fields)
    (out_dir / "folds_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary


def check_splits(fold_csvs, stem_strip: str | None = None):
    """Automated split check (Sec. 3.3). Returns a report dict; report['ok'] is False on any
    stem shared between partitions of one fold, or tested in != 1 fold."""
    problems, tested, all_stems = [], Counter(), set()
    for path in fold_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        where = defaultdict(set)
        for r in rows:
            where[r.get("stem") or file_stem(r["image"], stem_strip)].add(r["split"])
        for stem, splits in where.items():
            if len(splits) > 1:
                problems.append(f"{Path(path).name}: stem {stem!r} in {sorted(splits)}")
            if "test" in splits:
                tested[stem] += 1
        all_stems |= set(where)
    for stem in sorted(all_stems):
        if tested[stem] != 1:
            problems.append(f"stem {stem!r} tested in {tested[stem]} folds")
    return {"ok": not problems, "n_folds": len(fold_csvs), "n_stems": len(all_stems), "problems": problems[:50],
            "n_problems": len(problems),
            "note": "file-stem groups only; duplicates under other names and same-patient images are not detected"}
