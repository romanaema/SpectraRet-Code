#!/usr/bin/env python3
"""One-time conversion of torchvision ImageNet weights for the two backbones Keras lacks.

    python tools/convert_torchvision_weights.py --model swin_v2_t --out ~/.keras/spectraret
    python tools/convert_torchvision_weights.py --model vit_b_16  --out ~/.keras/spectraret

This is the only file that needs PyTorch (torch + torchvision), and only to read the original
ImageNet checkpoints. It writes the state_dict as a plain .npz, which spectraret/swin_v2.py
and spectraret/vit.py load into their Keras ports. With --verify (needs TensorFlow in the same
environment) it also checks that the Keras model reproduces torchvision's output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FILES = {"swin_v2_t": "swin_v2_t_torchvision.npz", "vit_b_16": "vit_b_16_torchvision.npz"}


def torch_reference(name, sd_path, x_nhwc):
    import torch
    import torchvision
    m = torchvision.models.get_model(name, weights=None)
    sd = np.load(sd_path)
    m.load_state_dict({k: torch.from_numpy(sd[k]) for k in sd.files})
    m.eval()
    x = torch.from_numpy(x_nhwc.transpose(0, 3, 1, 2).copy())
    with torch.no_grad():
        if name == "swin_v2_t":
            return m.norm(m.features(x)).numpy()          # (b, H/32, W/32, 768)
        h = m._process_input(x)
        h = torch.cat([m.class_token.expand(h.shape[0], -1, -1), h], 1)
        return m.encoder(h)[:, 0].numpy()                 # (b, 768)


def keras_output(name, sd_path, x_nhwc):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import tensorflow as tf
    if name == "swin_v2_t":
        from spectraret.swin_v2 import SwinV2, load_torchvision_npz
        m = SwinV2()
    else:
        from spectraret.vit import ViT, load_torchvision_npz
        m = ViT()
    m(tf.zeros((1,) + x_nhwc.shape[1:]))
    load_torchvision_npz(m, sd_path)
    return m(tf.constant(x_nhwc), training=False).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(FILES), required=True)
    p.add_argument("--out", default=str(Path.home() / ".keras" / "spectraret"))
    p.add_argument("--random", action="store_true", help="random weights (to test the port without downloading)")
    p.add_argument("--verify", action="store_true", help="compare Keras and torchvision outputs")
    a = p.parse_args()
    import torchvision
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    path = out / (FILES[a.model] if not a.random else FILES[a.model].replace(".npz", "_random.npz"))
    m = torchvision.models.get_model(a.model, weights=None if a.random else "DEFAULT")
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in m.state_dict().items()})
    print(f"{a.model}: {len(m.state_dict())} tensors -> {path}")
    if a.verify:
        size = 256 if a.model == "swin_v2_t" else 224
        x = np.random.default_rng(0).normal(size=(2, size, size, 3)).astype(np.float32)
        ref, got = torch_reference(a.model, path, x), keras_output(a.model, path, x)
        err = float(np.abs(ref - got).max())
        print(f"max |keras - torchvision| = {err:.2e} (output scale {np.abs(ref).max():.2f})")
        if err > 1e-3 * max(1.0, float(np.abs(ref).max())):
            raise SystemExit("verification FAILED")
        print("verification passed")


if __name__ == "__main__":
    main()
