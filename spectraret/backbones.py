"""ImageNet backbones (Keras), shared by Stage 1, the two DSP streams and the comparators.

    MobileNetV2    keras.applications (ImageNet weights for the given input size; inputs in
                   [-1, 1], the scaling of SpectraRet's inputs). dilated=True gives output
                   stride 16 (blocks 13-16 with dilation 2), as in the Stage 1 encoder.
    Swin-V2-Tiny   swin_v2.SwinV2 with torchvision's ImageNet weights converted once by
    ViT-B/16       vit.ViT          tools/convert_torchvision_weights.py

Converted weights are read from $SPECTRARET_WEIGHTS (default ~/.keras/spectraret).
"""
from __future__ import annotations

import os
from pathlib import Path

import keras
import tensorflow as tf

WEIGHTS_DIR = Path(os.environ.get("SPECTRARET_WEIGHTS", Path.home() / ".keras" / "spectraret"))
SWIN_FILE = "swin_v2_t_torchvision.npz"
VIT_FILE = "vit_b_16_torchvision.npz"


def mobilenet_v2(size: int, pretrained: bool = True, dilated: bool = False) -> keras.Model:
    base = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False,
                                          weights="imagenet" if pretrained else None)
    if not dilated:
        return base
    cfg = base.get_config()
    for layer in cfg["layers"]:
        c = layer["config"]
        if c["name"] == "block_13_pad":                 # stride 2 -> 1, keep the size with dilation 2
            c["padding"] = ((2, 2), (2, 2))
        elif c["name"] == "block_13_depthwise":
            c["strides"], c["dilation_rate"] = (1, 1), (2, 2)
        elif c["name"] in ("block_14_depthwise", "block_15_depthwise", "block_16_depthwise"):
            c["dilation_rate"] = (2, 2)
    new = keras.Model.from_config(cfg)
    new.set_weights(base.get_weights())
    return new


def _weights_file(name):
    p = WEIGHTS_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Convert torchvision's ImageNet weights once with\n"
            f"  python tools/convert_torchvision_weights.py --model {name.split('_torchvision')[0]} --out {WEIGHTS_DIR}\n"
            f"(needs torch + torchvision), set $SPECTRARET_WEIGHTS, or pass --no-pretrained.")
    return p


def swin_v2_t(pretrained: bool = True, size: int = 256):
    from .swin_v2 import SwinV2, load_torchvision_npz
    m = SwinV2(name="swin_v2_t")
    m(tf.zeros((1, size, size, 3)))
    if pretrained:
        load_torchvision_npz(m, _weights_file(SWIN_FILE))
    return m


def vit_b_16(pretrained: bool = True, n_classes=None):
    from .vit import ViT, load_torchvision_npz
    m = ViT(n_classes=n_classes, name="vit_b_16")
    m(tf.zeros((1, 224, 224, 3)))
    if pretrained:
        load_torchvision_npz(m, _weights_file(VIT_FILE))
    return m
