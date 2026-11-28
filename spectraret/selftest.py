"""Self-test on random tensors: every module of Fig. 3 and of the experiments, connected,
without any data files (TensorFlow / Keras)."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import tensorflow as tf

from .config import PRESETS, Config, build_config, count_params
from .heads import GradingHead
from .losses import spectraret_loss
from .lsd import LSD
from .metrics import uncertainty_metrics
from .model import SpectraRet
from .samx import (band_integrated_gradients, band_subset_scores, deletion_auc, deletion_ratios,
                   random_deletion_ratios, samx)
from .train import set_seed, softmax
from .uncertainty import SNGPStyleHead, fit_head, fit_temperature, head_probs, mc_dropout_predict

Y = np.array([[2, 0, 0], [0, 1, 2]])
M = np.array([[True, False, False], [False, True, True]])


def _rand(*shape, dtype=np.float32):
    return (np.random.default_rng(0).random(shape) * 2 - 1).astype(dtype)


def run_demo(cfg: Config, preset_name: str = "final", extra: bool = True):
    set_seed(0)
    print("1) LSD exactness, float64")
    x64 = tf.constant(_rand(2, 128, 128, 3, dtype=np.float64))
    lsd = LSD(4, 9, learnable=False, dtype="float64")
    print(f"   fixed (U = 0):      max |sum_b f_b - x| = {float(tf.reduce_max(tf.abs(tf.reduce_sum(lsd(x64), 1) - x64))):.2e}")
    lsd_l = LSD(4, 9, learnable=True, dtype="float64")
    lsd_l(x64)
    for u in lsd_l.update_w:
        u.assign(np.random.default_rng(1).normal(0, 0.05, u.shape))
    print(f"   learnable (U != 0): max |sum_b f_b - x| = {float(tf.reduce_max(tf.abs(tf.reduce_sum(lsd_l(x64), 1) - x64))):.2e}")

    print(f"2) SpectraRet, preset '{preset_name}' (ImageNet weights: {cfg.pretrained})")
    model = SpectraRet(cfg).build_all()
    if model.seg is not None:
        print(f"   Stage 1 segmentation network: {count_params(model.seg)[0] / 1e6:.2f} M weights (fixed in Stage 2)")
    total, trained = count_params(model)
    seg_n = count_params(model.seg)[0] if model.seg is not None else 0
    print(f"   Stage 2 (without Stage 1): {(total - seg_n) / 1e6:.2f} M weights, {trained / 1e6:.2f} M trained")
    x = tf.constant(_rand(2, cfg.image_size, cfg.image_size, 3))
    with tf.GradientTape() as tape:
        out = model.forward(x, training=True)
        loss = spectraret_loss(out, Y, M, cfg, model)
    grads = tape.gradient(loss, model.trainable_variables)
    print(f"   segmented image {tuple(out.segmented.shape)}, bands {tuple(out.bands.shape)}, "
          f"e {tuple(out.embedding.shape)}, w {tuple(out.routing.shape)}")
    print(f"   logits {[tuple(lg.shape) for lg in out.logits]}, loss {float(loss):.4f}")
    print(f"   trainable tensors with a gradient: {sum(g is not None for g in grads)} / {len(grads)}")

    print("3) SAM-X, band IG and band deletion (disease DR)")
    for form in ("dev", "final"):
        r = samx(model, x, form)
        print(f"   SAM-X {form:5s}: joint {r['joint'].shape}, band profile image 0 DR = "
              f"{np.round(r['profile'][0, 0], 4).tolist()}")
    ig = band_integrated_gradients(model, x, 0, steps=4)
    print(f"   band IG (4 steps): profile image 0 = {np.round(ig['profile'][0], 4).tolist()}")
    sc = band_subset_scores(model, x, 0)
    rank = np.argsort(-samx(model, x, "final")["profile"][:, 0], 1)
    print(f"   deletion AUC: SAM-X order {deletion_auc(deletion_ratios(sc, rank))[0]:.4f}, "
          f"random reference {deletion_auc(random_deletion_ratios(sc, 2, cfg.n_bands))[0]:.4f}")

    print("4) Preset 'full' (CSF + learned DSR)")
    full_cfg = Config(**{**asdict(cfg), **PRESETS["full"]})
    full_model = SpectraRet(full_cfg).build_all()
    o = full_model.forward(x, training=True)
    print(f"   routing weights w {tuple(o.routing.shape)}, rows sum to "
          f"{float(tf.reduce_mean(tf.reduce_sum(o.routing, -1))):.3f}, "
          f"loss {float(spectraret_loss(o, Y, M, full_cfg, full_model)):.4f}")

    print("5) Uncertainty heads on synthetic embeddings (4 classes)")
    g = np.random.default_rng(0)
    centres = g.normal(size=(4, cfg.dim))
    yy = g.integers(0, 4, 400)
    ee = (centres[yy] + 12.0 * g.normal(size=(400, cfg.dim))).astype(np.float32)
    tr, va, te = slice(0, 240), slice(240, 320), slice(320, 400)
    det = fit_head(GradingHead(cfg.dim, 4), ee[tr], yy[tr])
    lg_va, lg_te = det(ee[va], training=False).numpy(), det(ee[te], training=False).numpy()
    t = fit_temperature(lg_va, yy[va])
    sn = SNGPStyleHead(cfg.dim, 4, 512)
    sn.adapt(ee[tr])
    fit_head(sn, ee[tr], yy[tr])
    sn.fit_laplace(ee[tr])
    heads = {"deterministic": head_probs(det, ee[te]), "temperature": softmax(lg_te / t),
             "mc_dropout": mc_dropout_predict(det, ee[te], 30), "sngp": sn.predict(ee[te])}
    for name, p in heads.items():
        r = uncertainty_metrics(yy[te], p, 4)
        print(f"   {name:13s} acc {r['accuracy']:.3f}  ECE {r['ece']:.3f}  Brier {r['brier']:.3f}  "
              f"NLL {r['nll']:.3f}  AURC {r['aurc_1-maxp']:.3f}")
    if extra:
        run_extra(cfg, model)
    print("demo finished")


def run_extra(cfg: Config, model):
    """Every module added for the paper's other experiments, on random tensors."""
    set_seed(0)
    x = tf.constant(_rand(2, 128, 128, 3))

    print("6) Earlier model and the P2-P4 cascade (Table 12 / Table 19 parameter counts)")
    paper = {"earlier_fixed_lsd": (2.69, 0.43), "earlier": (3.16, 0.90), "earlier_csf": (4.21, 1.95),
             "earlier_dsr": (4.28, 2.02), "earlier_swap_clean": (3.16, 0.90)}
    for preset in ("earlier_no_spectral", "earlier_fixed_lsd", "earlier", "earlier_csf", "earlier_dsr",
                   "earlier_inverted_dsr", "earlier_swap_clean"):
        c = build_config(preset, pretrained=cfg.pretrained)
        net = SpectraRet(c).build_all()
        loss = spectraret_loss(net(x, training=True), Y, M, c, net)
        tot, tr = count_params(net)
        ref = paper.get(preset)
        ref_s = f"   (paper {ref[0]:.2f} M / {ref[1]:.2f} M)" if ref else ""
        print(f"   {preset:22s} {tot / 1e6:5.2f} M total, {tr / 1e6:5.2f} M trained, loss {float(loss):.3f}{ref_s}")
    c = build_config("earlier_dsr", pretrained=False, lambda_faith=0.1)
    net = SpectraRet(c).build_all()
    print(f"   faithfulness loss (learned DSR, weight 0.1): total loss "
          f"{float(spectraret_loss(net(x, training=True), Y, M, c, net)):.4f}")
    c = build_config("coral", pretrained=False, transformer="compact", use_seg=False)
    net = SpectraRet(c).build_all()
    out = net(x, training=True)
    print(f"   CORAL head: class probabilities sum to {float(tf.reduce_mean(tf.reduce_sum(tf.exp(out['logits'][0]), 1))):.4f}, "
          f"loss {float(spectraret_loss(out, Y, M, c, net)):.4f}")

    print("7) Gate P1 small CNN (160 px)")
    from .gate_p1 import SmallCNN
    x160 = tf.constant(_rand(2, 160, 160, 3))
    for mode in ("raw", "fixed", "learnable"):
        net = SmallCNN(mode)
        out = net(x160)
        print(f"   {mode:9s} logits {[tuple(o.shape) for o in out]}, {count_params(net)[1] / 1e3:.0f} k trained")

    print("8) Comparison models (random weights; Keras applications for the frozen CNNs)")
    from .baselines.finetune import build_finetune_model
    from .baselines.frozen_cnn import FrozenCNN
    for name, size, k in (("swinecat", 256, 4), ("medvit_v2", 128, 4), ("mstnet", 96, 4), ("aesnet", 224, 4)):
        net = build_finetune_model(name, k, pretrained=False, size=size)
        o = net(tf.constant(_rand(1, size, size, 3)), training=False)
        print(f"   {name:10s} {size:3d} px  {count_params(net)[0] / 1e6:6.2f} M  -> {tuple(o.shape)}")
    net = FrozenCNN("mobilenet_v2", 4, pretrained=False)
    o = net(tf.constant(_rand(1, 224, 224, 3)))
    print(f"   frozen mobilenet_v2 224 px  {count_params(net)[0] / 1e6:.2f} M, head {count_params(net)[1] / 1e6:.2f} M "
          f"trained -> {tuple(o.shape)}")

    print("9) Input-space attributions, localisation and sanity checks (final model)")
    from . import xai
    xn = x.numpy()
    g = xai.grad_x_input(model, xn, 0)
    ig = xai.integrated_gradients(model, xn, 0, steps=2)
    oc = xai.occlusion(model, xn, 0, patch=64)
    gt = np.zeros((2, 128, 128), bool)
    gt[:, 40:70, 50:90] = True
    for name, h in (("grad x input", g), ("IG", ig), ("occlusion", oc),
                    ("central disc", np.repeat(xai.central_disc_map(128, 128)[None], 2, 0))):
        iou, hit = xai.localisation_scores(h, gt)
        print(f"   {name:13s} map {h.shape}  IoU {np.nanmean(iou):.3f}  pointing {np.nanmean(hit):.2f}")
    rho = xai.spearman_maps(xai.samx_spatial(model, xn, 0), xai.samx_spatial(xai.randomised_copy(model), xn, 0))
    print(f"   model-randomisation Spearman rho of SAM-X maps: {np.mean(rho):.3f}")

    print("10) Joint grading + segmentation (Sec. 7.7), 64 px")
    from .joint import JointModel
    x64 = tf.constant(_rand(2, 64, 64, 3))
    t = (np.random.default_rng(2).random((2, 64, 64, 11)) > 0.95).astype(np.float32)
    s = np.zeros((2, 11), np.float32)
    s[0, :6] = 1
    for conf, dec in (("C1", "unet"), ("C2", "unet"), ("C3", "rmha"), ("C3a", "unet")):
        jm = JointModel(conf, dec, pretrained=False, size=64, uncertainty_weighting=(conf == "C3"))
        with tf.GradientTape() as tape:
            out = jm(x64, training=True)
            loss = jm.joint_loss(out, Y, M, t, s)
        grads = tape.gradient(loss, jm.trainable_variables)
        print(f"   {conf:4s} {dec:5s} seg {None if out['seg'] is None else tuple(out['seg'].shape)}  "
              f"heads {None if out['logits'] is None else len(out['logits'])}  loss {float(loss):.3f}  "
              f"grads {sum(gg is not None for gg in grads)}/{len(grads)}  |tanh g| {jm.gate_value():.3f}")

    print("11) Statistics (paper Fig. 5 values: chi2(5) = 12.52, F(5, 10) = 10.12, CD = 4.35)")
    from .stats import friedman_nemenyi, gate_verdict, paired_comparison
    fr = friedman_nemenyi([[0.380, 0.330, 0.323, 0.157, 0.160, 0.161], [0.294, 0.258, 0.231, 0.149, 0.151, 0.085],
                           [0.687, 0.638, 0.607, 0.618, 0.578, 0.367]], list("ABCDEF"))
    print(f"   chi2 {fr['friedman_chi2']:.2f} (p {fr['friedman_p']:.3f}), Iman-Davenport F {fr['iman_davenport_F']:.2f} "
          f"(p {fr['iman_davenport_p']:.3f}), CD {fr['nemenyi_cd']:.2f}")
    a = {(f, sd): 0.38 + 0.01 * f for f in range(5) for sd in range(2)}
    b = {key: v - 0.05 for key, v in a.items()}
    print(f"   10 / 10 paired wins: Wilcoxon p = {paired_comparison(a, b)['wilcoxon_p']:.4f} (paper: 0.002)")
    print("   gate:", gate_verdict({"DR": [0.23, 0.22, 0.25], "Glaucoma": [0.14, 0.15, 0.13], "AMD": [0.5, 0.48, 0.55]},
                                  {"DR": [0.155], "Glaucoma": [0.155], "AMD": [0.431]})["decision"])

    print("12) LSD operators (Fig. 4b) and cost counting (TensorFlow profiler)")
    from .compact_transformer import CompactTransformerStream
    from .cost import count_flops
    from .figures import band_frequency_responses
    _, _, split, recon = band_frequency_responses(64)
    print(f"   impulse reconstruction error {recon:.1e}; band 1 energy above 0.15 c/px "
          f"{split[0]['energy_above_0.15']:.2f}; band 4 energy below 0.06 c/px {split[3]['energy_below_0.06']:.2f}")
    import keras
    inp = keras.Input((96, 96, 3))
    ct = keras.Model(inp, CompactTransformerStream()(inp))
    print(f"   compact transformer stream: {count_flops(ct, 96) / 2e6:.1f} MMACs")
