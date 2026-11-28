"""SpectraRet - all Fig. 3 modules connected into one Keras model (channels-last).

    fundus image x (b, 128, 128, 3) in [-1, 1]
        |  segmentation.py   ModifiedDeepLabV3Plus + apply_stage1_mask   (Stage 1, fixed)
        v
    segmented image
        |  lsd.py            LSD                                         -> f_1..f_4
        v
    band images (b, 4, 128, 128, 3)
        |  dsp.py            DualStreamTokenizer
        |                      cnn_stream.py      CNNStream       on B1, B2, B3
        |                      swinecat_stream.py SwinECATStream  on B3, B4
        v
    band tokens z_1..z_4 (b, 4, 256)
        |  csf.py            CSF                  (off in the final model)
        |  dsr.py            DiseaseSpectralRouter  e_d = sum_b w_b^d z_b
        v
    evidence e (b, 3, 256)
        |  heads.py          GradingHead x 3  -> DR (4), Glaucoma (4), AMD (3) logits
        v
    after training:  samx.py (SAM-X)  and  uncertainty.py (uncertainty heads on e_d)

model(x) returns a dict; model.forward(x) wraps it as an Output with attribute access.
"""
from __future__ import annotations

import keras
import tensorflow as tf

from .config import DISEASES, N_CLASSES, Config
from .csf import CSF
from .dsp import DualStreamTokenizer
from .dsr import DiseaseSpectralRouter
from .heads import build_head
from .lsd import LSD
from .segmentation import ModifiedDeepLabV3Plus, apply_stage1_mask


class Output:
    """Attribute view of the model's output dict: logits (list of (b, k_d)), embedding e
    (b, D, dim), routing w (b, D, B), bands f (b, B, H, W, C), segmented (b, H, W, C),
    seg_logits (b, H, W, 11) or None, tokens z (b, B, dim)."""

    def __init__(self, d: dict):
        self.seg_logits = None
        self.__dict__.update(d)


class SpectraRet(keras.Model):
    def __init__(self, cfg: Config, **kw):
        super().__init__(**kw)
        self.cfg = cfg
        # Stage 1 (box 2): trained first with train.train_stage1, then fixed
        self.seg = ModifiedDeepLabV3Plus(cfg.image_size, pretrained=cfg.pretrained, name="stage1") if cfg.use_seg else None
        if self.seg is not None:
            self.seg.trainable = False
        # Stage 2
        self.lsd = LSD(cfg.n_bands, cfg.lsd_kernel, cfg.lsd_learnable, name="lsd")                  # box 4
        self.tok = DualStreamTokenizer(cfg, name="dsp")                                             # DSP + band tokens
        self.csf = CSF(cfg.dim, cfg.csf_depth, cfg.csf_heads, cfg.csf_mlp_ratio, name="csf") if cfg.use_csf else None
        self.dsr = DiseaseSpectralRouter(len(DISEASES), cfg.n_bands, cfg.dim, cfg.dsr, cfg.dsr_temperature, name="dsr")
        self.heads = [build_head(cfg.head, cfg.dim, k, cfg.head_hidden, cfg.head_dropout, name=f"head_{d}")
                      for d, k in zip(DISEASES, N_CLASSES)]

    def build(self, input_shape):                       # sub-layers build on the first call
        self.built = True

    def build_all(self):
        """Create every weight (Keras builds lazily) with one dummy forward pass."""
        self(tf.zeros((1, self.cfg.image_size, self.cfg.image_size, 3)), training=False)
        return self

    def load_stage1(self, path):
        self.seg(tf.zeros((1, self.cfg.image_size, self.cfg.image_size, 3)), training=False)
        self.seg.load_weights(str(path))

    # --- the pipeline, step by step ------------------------------------------------------
    def segment(self, x):
        """Fundus image -> segmented image (Stage 1, no gradient)."""
        if self.seg is None:
            return x, None
        logits = tf.stop_gradient(self.seg(x, training=False))
        return apply_stage1_mask(x, logits, self.cfg.mask_mode, self.cfg.mask_threshold), logits

    def bands(self, x_seg):
        """Segmented image -> band images (LSD), or copies of the raw image for the control."""
        if self.cfg.raw_control:
            return tf.repeat(x_seg[:, None], self.cfg.n_bands, axis=1)
        return self.lsd(x_seg)

    def tokens(self, bands, training=False):
        """Band images -> band tokens z (after CSF when it is switched on)."""
        z = self.tok(bands, training=training)
        return self.csf(z, training=training) if self.csf is not None else z

    def forward_from_bands(self, bands, training=False, return_tokens=False):
        """Band images -> tokens -> (CSF) -> DSR -> heads. SAM-X, band IG and band deletion enter here."""
        z = self.tokens(bands, training)
        e, w = self.dsr(z)
        logits = [head(e[:, d], training=training) for d, head in enumerate(self.heads)]
        return (logits, e, w, z) if return_tokens else (logits, e, w)

    def call(self, x, training=False):
        x_seg, seg_logits = self.segment(x)
        f = self.bands(x_seg)
        logits, e, w, z = self.forward_from_bands(f, training, return_tokens=True)
        out = {"logits": logits, "embedding": e, "routing": w, "bands": f, "segmented": x_seg, "tokens": z}
        if seg_logits is not None:
            out["seg_logits"] = seg_logits
        return out

    def forward(self, x, training=False) -> Output:
        return Output(self(x, training=training))
