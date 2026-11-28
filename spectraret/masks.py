"""Stage 1 targets: LabelMe polygons (Russell et al., 2008) and binary mask images -> the
16-bit channel masks read by data.SegDataset (bit c set where SEG_CHANNELS[c] is present).

No deep-learning framework needed.

    BMRD_DR lesion polygons (LabelMe JSON, five DR lesion types)   -> labelme_to_mask
    FGADR per-lesion binary PNGs, DRISHTI-GS disc / cup masks        -> binary_masks_to_mask
    a folder of LabelMe files -> masks + seg-CSV rows                -> convert_labelme_folder
                                                                        (image, split, mask, group)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

SEG_CHANNELS = ("MA", "HEM", "HE", "SE", "IRMA", "NV", "Drusen", "GA", "CNV", "OD", "OC")  # = config.py

# label spellings seen in LabelMe files and public mask folders -> channel
ALIASES = {
    "ma": "MA", "microaneurysm": "MA", "microaneurysms": "MA",
    "hem": "HEM", "he_m": "HEM", "hemorrhage": "HEM", "haemorrhage": "HEM", "hemorrhages": "HEM",
    "haemorrhages": "HEM", "hm": "HEM",
    "he": "HE", "ex": "HE", "hard_exudate": "HE", "hard_exudates": "HE", "exudate": "HE", "exudates": "HE",
    "se": "SE", "soft_exudate": "SE", "soft_exudates": "SE", "cotton_wool_spot": "SE", "cws": "SE",
    "irma": "IRMA", "nv": "NV", "neovascularization": "NV", "neovascularisation": "NV",
    "drusen": "Drusen", "druse": "Drusen",
    "ga": "GA", "geographic_atrophy": "GA", "atrophy": "GA",
    "cnv": "CNV", "choroidal_neovascularization": "CNV", "choroidal_neovascularisation": "CNV",
    "od": "OD", "disc": "OD", "optic_disc": "OD", "optic_disk": "OD",
    "oc": "OC", "cup": "OC", "optic_cup": "OC",
}


def channel_of(label: str) -> int | None:
    key = re.sub(r"[\s\-]+", "_", label.strip().lower())
    name = ALIASES.get(key) or next((c for c in SEG_CHANNELS if c.lower() == key), None)
    return SEG_CHANNELS.index(name) if name else None


def labelme_to_mask(json_path, out_png=None, unknown: str = "error"):
    """Rasterise every polygon / rectangle / circle of a LabelMe file into the bit mask.
    unknown = error | skip, for labels that map to no channel."""
    from PIL import Image, ImageDraw
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    h, w = int(meta["imageHeight"]), int(meta["imageWidth"])
    bits = np.zeros((h, w), np.uint16)
    for shape in meta.get("shapes", []):
        c = channel_of(shape["label"])
        if c is None:
            if unknown == "skip":
                continue
            raise KeyError(f"{json_path}: label {shape['label']!r} maps to no channel of {SEG_CHANNELS}")
        layer = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(layer)
        pts = [tuple(map(float, p)) for p in shape["points"]]
        kind = shape.get("shape_type", "polygon")
        if kind == "rectangle":
            draw.rectangle([pts[0], pts[1]], fill=1)
        elif kind == "circle":
            (cx, cy), (px, py) = pts[0], pts[1]
            r = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=1)
        elif kind in ("polygon", "linestrip") and len(pts) >= 3:
            draw.polygon(pts, fill=1)
        elif kind == "point" or len(pts) < 3:
            for x, y in pts:                            # tiny lesions marked as points: 3 x 3 px
                draw.rectangle([x - 1, y - 1, x + 1, y + 1], fill=1)
        bits |= (np.asarray(layer, np.uint16) << c)
    if out_png:
        save_mask(bits, out_png)
    return bits


def binary_masks_to_mask(channel_paths: dict, out_png=None, size=None):
    """{channel name: binary mask image path} -> bit mask; nonzero pixels count as present."""
    from PIL import Image
    bits = None
    for name, path in channel_paths.items():
        c = SEG_CHANNELS.index(name)
        img = Image.open(path).convert("L")
        if size:
            img = img.resize(size, Image.NEAREST)
        m = (np.asarray(img) > 0).astype(np.uint16)
        bits = (m << c) if bits is None else (bits | (m << c))
    if out_png:
        save_mask(bits, out_png)
    return bits


def save_mask(bits, path):
    from PIL import Image
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(bits.astype(np.uint16)).save(path)


def find_image(json_path, meta=None):
    """Image belonging to a LabelMe file: its imagePath, else a same-stem image beside it."""
    meta = meta or json.loads(Path(json_path).read_text(encoding="utf-8"))
    p = Path(json_path).parent / meta.get("imagePath", "")
    if meta.get("imagePath") and p.exists():
        return p.resolve()
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".bmp", ".JPG", ".PNG"):
        q = Path(json_path).with_suffix(ext)
        if q.exists():
            return q.resolve()
    raise FileNotFoundError(f"no image for {json_path}")


def convert_labelme_folder(folder, out_dir, group: str, unknown: str = "error"):
    """All LabelMe files of a folder -> masks in out_dir; returns seg-CSV rows (split empty)."""
    rows = []
    for jp in sorted(Path(folder).rglob("*.json")):
        meta = json.loads(jp.read_text(encoding="utf-8"))
        if "shapes" not in meta:
            continue
        out = Path(out_dir) / f"{jp.stem}_mask.png"
        labelme_to_mask(jp, out, unknown)
        rows.append({"image": str(find_image(jp, meta)), "mask": str(out.resolve()), "group": group, "split": ""})
    return rows
