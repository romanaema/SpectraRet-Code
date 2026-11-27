"""Shared constants and the model configuration.

The presets are the paper's model and its control / ablation arms. Every module of Fig. 3
can be switched by a flag here, which is how the ablations were run.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn

DISEASES = ("DR", "Glaucoma", "AMD")
N_CLASSES = (4, 4, 3)                     # DR 4 levels, Glaucoma 4, AMD 3
SEG_CHANNELS = ("MA", "HEM", "HE", "SE", "IRMA", "NV", "Drusen", "GA", "CNV", "OD", "OC")
SEG_GROUPS = {"DR": (0, 1, 2, 3, 4, 5), "AMD": (6, 7, 8), "Glaucoma": (9, 10)}
BAND_NAMES = ("B1 finest", "B2 mid-high", "B3 mid-low", "B4 coarsest")

# which bands each stream reads (0-based: 0 = B1 finest ... 3 = B4 coarsest)
ASSIGNMENTS = {
    "default": {"cnn": (0, 1, 2), "swin": (2, 3)},
    "inverted": {"cnn": (2, 3), "swin": (0, 1, 2)},
    "all_cnn": {"cnn": (0, 1, 2, 3), "swin": ()},
}


@dataclass
class Config:
    image_size: int = 128          # Stage 1, LSD and CNN-stream resolution
    swin_size: int = 256           # bands are resized to this for SwinECAT
    n_bands: int = 4
    dim: int = 256                 # band-token width
    # Stage 1
    use_seg: bool = True
    mask_mode: str = "hard"        # hard: keep pixels with p >= threshold | soft: weight by p
    mask_threshold: float = 0.5
    # LSD
    lsd_kernel: int = 9
    lsd_learnable: bool = False    # final model: fixed filters with U_k = 0
    raw_control: bool = False      # raw image in place of every band
    # DSP
    assignment: str = "default"
    transformer: str = "swinecat"  # swinecat (final model) | compact (earlier model, Sec. 5.6 iv)
    compact_size: int = 96         # input size of the compact transformer stream
    # CSF and DSR
    use_csf: bool = False
    csf_depth: int = 2
    csf_heads: int = 4
    csf_mlp_ratio: float = 2.0
    dsr: str = "uniform"           # uniform (final model) | learned
    dsr_temperature: float = 1.0
    # heads and loss
    head: str = "softmax"          # softmax (every reported model) | coral (tested, collapsed; Sec. 5.5)
    head_hidden: int = 128
    head_dropout: float = 0.3
    lambda_recon: float = 1e-3     # numerical check only: the term is zero up to rounding
    lambda_sparsity: float = 0.05  # routing-entropy penalty, learned DSR only
    lambda_faith: float = 0.0      # faithfulness loss: implemented, never activated (needs learned DSR)
    faith_top_k: int = 2
    pretrained: bool = True        # ImageNet weights for MobileNetV2 and Swin-V2-T


_EARLY = {"use_seg": False, "transformer": "compact"}   # earlier model: no Stage 1, compact transformer

PRESETS = {
    # final model (Fig. 3) and its arms
    "final": {},                                        # reported model
    "full": {"use_csf": True, "dsr": "learned"},        # every box of Fig. 3
    "learnable_lsd": {"lsd_learnable": True},
    "inverted": {"assignment": "inverted"},
    "all_cnn": {"assignment": "all_cnn"},
    "raw_control": {"raw_control": True, "use_seg": False},
    "coral": {"head": "coral"},
    # earlier model (fixed LSD + DSP, frozen MobileNetV2 + compact transformer, 128 px, no Stage 1)
    # and the cumulative P2-P4 cascade of Table 12 (each arm adds its module to the one above)
    "earlier_no_spectral": {**_EARLY, "raw_control": True, "assignment": "all_cnn"},
    "earlier_fixed_lsd": {**_EARLY, "assignment": "all_cnn"},
    "earlier": dict(_EARLY),                            # + DSP: the earlier SpectraRet model
    "earlier_csf": {**_EARLY, "use_csf": True},
    "earlier_dsr": {**_EARLY, "use_csf": True, "dsr": "learned"},
    "earlier_inverted_dsr": {**_EARLY, "use_csf": True, "dsr": "learned", "assignment": "inverted"},
    "earlier_swap_clean": {**_EARLY, "assignment": "inverted"},
    "earlier_learnable_lsd": {**_EARLY, "lsd_learnable": True},
}


def build_config(preset: str = "final", **overrides) -> Config:
    """Preset first, then the individual switches (None = keep the preset's value)."""
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = Config(**PRESETS[preset])
    for key, val in overrides.items():
        if val is not None:
            if not hasattr(cfg, key):
                raise AttributeError(f"Config has no field {key}")
            setattr(cfg, key, val)
    return cfg


def count_params(module: nn.Module) -> tuple[int, int]:
    """(total, trained) parameter counts."""
    total = sum(p.numel() for p in module.parameters())
    trained = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trained
