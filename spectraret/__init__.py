"""SpectraRet (Fig. 3) in TensorFlow 2.17 / Keras 3, one file per module.

Model (Fig. 3)
    config.py               constants, Config, presets (final model, earlier model, control arms)
    layers.py               shared Keras layers (matmul attention, MLP, drop path, ECA, ...)
    backbones.py            ImageNet MobileNetV2 (keras.applications), Swin-V2-T and ViT-B/16
    swin_v2.py              Swin Transformer V2 in Keras (torchvision weights, converted once)
    vit.py                  ViT-B/16 in Keras (torchvision weights, converted once)
    segmentation.py         Stage 1: modified DeepLabV3+ and the mask applied to the image
    lsd.py                  LSD: undecimated lifting decomposition into bands B1..B4
    cnn_stream.py           DSP: frozen MobileNetV2 stream (B1, B2, B3)
    swinecat_stream.py      DSP: SwinECAT stream, Swin-V2-Tiny + ECA (B3, B4)
    compact_transformer.py  DSP of the earlier model: compact transformer stream (Sec. 5.6 iv)
    dsp.py                  DSP: dual-stream tokenizer -> band tokens z_1..z_4 + band embedding
    csf.py                  CSF: cross-spectral fusion (tested, dropped)
    dsr.py                  DSR: disease-spectral router, e_d = sum_b w_b^d z_b (learned: dropped)
    heads.py                DR / Glaucoma / AMD softmax heads; CORAL head (tested, dropped)
    model.py                SpectraRet: all of the above connected
    losses.py               masked CE, Stage 1 BCE + Dice, CORAL, routing entropy, faithfulness

Training and evaluation
    data.py                 CSV datasets and augmentation
    train.py                Stage 1 and Stage 2 training, evaluation, checkpoint loading
    cv.py                   fold x seed runner (5 folds x 2 seeds), per-run table, OOF predictions
    metrics.py              QWK, macro-F1, MCC, macro-AUC, ECE, MCE, Brier, NLL, AURC, ...
    stats.py                bootstrap CIs, Wilcoxon + Holm, Friedman / Nemenyi, gate rule

Data (Sec. 3-4)
    cohort.py               Table 4 label encodings, grouped stratified folds, split check
    masks.py                LabelMe polygons / binary masks -> Stage 1 bit masks
    prestudy.py             Sec. 4 spectral pre-study (db4 band energy, Kruskal-Wallis, eta^2)
    probe.py                linear probe on frozen MobileNetV2 features (dataset screening)

Experiments
    gate_p1.py              gate P1: small four-layer CNN on raw / fixed db4 / learnable bands
    baselines/              ten frozen CNNs, SwinECAT, MedViT V2, MSTNet, AES-Net, XV-AMD
    samx.py                 SAM-X, band Integrated Gradients, band deletion
    xai.py                  input-space attributions, localisation, sanity and stability checks
    studies.py              explanation and uncertainty studies on a trained model
    uncertainty.py          temperature scaling, MC dropout, SNGP-style head
    seg_uncertainty.py      MC dropout in the Stage 1 decoder
    joint.py                Sec. 7.7: joint grading and lesion segmentation (C1, C2, C3, C3a)
    external.py             transfer and external evaluation (Sec. 6.4)
    cost.py                 parameters, MACs and CPU throughput (Sec. 6.6, Table 19)
    figures.py              Figs. 2 and 4-8
    selftest.py             random-tensor self-test of every module

The framework-free modules (cohort, masks, prestudy, stats, metrics; figures 2 and 5-8) import
without TensorFlow. tools/convert_torchvision_weights.py is the only file that uses PyTorch,
once, to read torchvision's ImageNet checkpoints.
"""
from __future__ import annotations

__all__ = ["Config", "PRESETS", "DISEASES", "N_CLASSES", "SpectraRet", "Output"]


def __getattr__(name):                                  # lazy, so framework-free modules need no TensorFlow
    if name in ("Config", "PRESETS", "DISEASES", "N_CLASSES"):
        from . import config
        return getattr(config, name)
    if name in ("SpectraRet", "Output"):
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
