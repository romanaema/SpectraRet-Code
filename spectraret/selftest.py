"""Self-test on random tensors: every module of Fig. 3, connected, without any data files."""
from __future__ import annotations

from dataclasses import asdict

import torch

from .config import PRESETS, Config, count_params
from .heads import GradingHead
from .losses import spectraret_loss
from .lsd import LSD
from .metrics import uncertainty_metrics
from .model import SpectraRet
from .samx import (band_integrated_gradients, band_subset_scores, deletion_auc, deletion_ratios,
                   random_deletion_ratios, samx)
from .train import set_seed
from .uncertainty import SNGPStyleHead, fit_head, fit_temperature, mc_dropout_predict


def run_demo(cfg: Config, preset_name: str = "final", extra: bool = True):
    set_seed(0)
    print("1) LSD exactness, float64")
    x64 = torch.rand(2, 3, 128, 128, dtype=torch.float64) * 2 - 1
    lsd = LSD(4, 9, learnable=False).double()
    print(f"   fixed (U = 0):      max |sum_b f_b - x| = {(lsd(x64).sum(1) - x64).abs().max():.2e}")
    lsd_l = LSD(4, 9, learnable=True).double()
    with torch.no_grad():
        for st in lsd_l.steps:
            st.update.weight.normal_(0, 0.05)
    print(f"   learnable (U != 0): max |sum_b f_b - x| = {(lsd_l(x64).sum(1) - x64).abs().max():.2e}")

    print(f"2) SpectraRet, preset '{preset_name}' (ImageNet weights: {cfg.pretrained})")
    model = SpectraRet(cfg)
    if model.seg is not None:
        s_total, _ = count_params(model.seg)
        print(f"   Stage 1 segmentation network: {s_total / 1e6:.2f} M parameters (fixed in Stage 2)")
    total, trained = count_params(model)
    seg_n = count_params(model.seg)[0] if model.seg is not None else 0
    print(f"   Stage 2 (without Stage 1): {(total - seg_n) / 1e6:.2f} M parameters, {trained / 1e6:.2f} M trained")
    b = 2
    x = torch.rand(b, 3, cfg.image_size, cfg.image_size) * 2 - 1
    y = torch.tensor([[2, 0, 0], [0, 1, 2]])
    m = torch.tensor([[True, False, False], [False, True, True]])
    model.train()
    out = model(x)
    loss = spectraret_loss(out, y, m, cfg)
    loss.backward()
    print(f"   segmented image {tuple(out.segmented.shape)}, bands {tuple(out.bands.shape)}, "
          f"e {tuple(out.embedding.shape)}, w {tuple(out.routing.shape)}")
    print(f"   logits {[tuple(lg.shape) for lg in out.logits]}, loss {float(loss):.4f}")
    grads = {n: p.grad is not None for n, p in model.named_parameters() if p.requires_grad}
    print(f"   trainable tensors with a gradient: {sum(grads.values())} / {len(grads)}")

    print("3) SAM-X, band IG and band deletion (disease DR)")
    for form in ("dev", "final"):
        r = samx(model, x, form)
        print(f"   SAM-X {form:5s}: joint {tuple(r['joint'].shape)}, band profile image 0 DR = "
              f"{[round(v, 4) for v in r['profile'][0, 0].tolist()]}")
    ig = band_integrated_gradients(model, x, 0, steps=4)
    print(f"   band IG (4 steps): profile image 0 = {[round(v, 4) for v in ig['profile'][0].tolist()]}")
    sc = band_subset_scores(model, x, 0)
    rank = samx(model, x, "final")["profile"][:, 0].argsort(1, descending=True)
    print(f"   deletion AUC: SAM-X order {deletion_auc(deletion_ratios(sc, rank))[0]:.4f}, "
          f"random reference {deletion_auc(random_deletion_ratios(sc, b, cfg.n_bands))[0]:.4f}")

    print("4) Preset 'full' (CSF + learned DSR)")
    full = SpectraRet(Config(**{**asdict(cfg), **PRESETS["full"]}))
    full.train()
    o = full(x)
    print(f"   routing weights w {tuple(o.routing.shape)}, rows sum to "
          f"{o.routing.sum(-1).mean():.3f}, loss {float(spectraret_loss(o, y, m, full.cfg)):.4f}")

    print("5) Uncertainty heads on synthetic embeddings (4 classes)")
    g = torch.Generator().manual_seed(0)
    centres = torch.randn(4, cfg.dim, generator=g)
    yy = torch.randint(0, 4, (400,), generator=g)
    ee = centres[yy] + 12.0 * torch.randn(400, cfg.dim, generator=g)
    tr, va, te = slice(0, 240), slice(240, 320), slice(320, 400)
    det = fit_head(GradingHead(cfg.dim, 4), ee[tr], yy[tr])
    with torch.no_grad():
        lg_va, lg_te = det(ee[va]), det(ee[te])
    t = fit_temperature(lg_va, yy[va])
    sn = SNGPStyleHead(cfg.dim, 4, 512)
    sn.adapt(ee[tr])
    fit_head(sn, ee[tr], yy[tr])
    sn.fit_laplace(ee[tr])
    heads = {"deterministic": torch.softmax(lg_te, 1), "temperature": torch.softmax(lg_te / t, 1),
             "mc_dropout": mc_dropout_predict(det, ee[te], 30), "sngp": sn.predict(ee[te])}
    for name, p in heads.items():
        r = uncertainty_metrics(yy[te].numpy(), p.numpy(), 4)
        print(f"   {name:13s} acc {r['accuracy']:.3f}  ECE {r['ece']:.3f}  Brier {r['brier']:.3f}  "
              f"NLL {r['nll']:.3f}  AURC {r['aurc_1-maxp']:.3f}")
    if extra:
        run_extra(cfg)
    print("demo finished")


def run_extra(cfg: Config):
    """Every module added for the paper's other experiments, on random tensors."""
    import numpy as np

    from .config import build_config
    torch.manual_seed(0)
    x = torch.rand(2, 3, 128, 128) * 2 - 1
    y = torch.tensor([[2, 0, 0], [0, 1, 2]])
    m = torch.tensor([[True, False, False], [False, True, True]])

    print("6) Earlier model and the P2-P4 cascade (Table 12 / Table 19 parameter counts)")
    paper = {"earlier_fixed_lsd": (2.69, 0.43), "earlier": (3.16, 0.90), "earlier_csf": (4.21, 1.95),
             "earlier_dsr": (4.28, 2.02), "earlier_swap_clean": (3.16, 0.90)}
    for preset in ("earlier_no_spectral", "earlier_fixed_lsd", "earlier", "earlier_csf", "earlier_dsr",
                   "earlier_inverted_dsr", "earlier_swap_clean"):
        c = build_config(preset, pretrained=False)
        net = SpectraRet(c)
        net.train()
        out = net(x)
        loss = spectraret_loss(out, y, m, c, net)
        tot, tr = count_params(net)
        ref = paper.get(preset)
        ref_s = f"   (paper {ref[0]:.2f} M / {ref[1]:.2f} M)" if ref else ""
        print(f"   {preset:22s} {tot / 1e6:5.2f} M total, {tr / 1e6:5.2f} M trained, loss {float(loss):.3f}{ref_s}")
    c = build_config("earlier_dsr", pretrained=False, lambda_faith=0.1)
    net = SpectraRet(c).train()
    out = net(x)
    print(f"   faithfulness loss (learned DSR, weight 0.1): total loss {float(spectraret_loss(out, y, m, c, net)):.4f}")
    c = build_config("coral", pretrained=False, transformer="compact", use_seg=False)
    net = SpectraRet(c).train()
    out = net(x)
    probs = torch.softmax(out.logits[0], 1)
    print(f"   CORAL head: class probabilities sum to {float(probs.sum(1).mean()):.4f}, "
          f"loss {float(spectraret_loss(out, y, m, c, net)):.4f}")

    print("7) Gate P1 small CNN (160 px)")
    from .gate_p1 import SmallCNN
    x160 = torch.rand(2, 3, 160, 160) * 2 - 1
    for mode in ("raw", "fixed", "learnable"):
        net = SmallCNN(mode)
        tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"   {mode:9s} logits {[tuple(o.shape) for o in net(x160)]}, {tr / 1e3:.0f} k trained")

    print("8) Comparison models (random weights)")
    from .baselines.finetune import build_finetune_model
    from .baselines.frozen_cnn import FrozenCNN
    for name, size, k in (("swinecat", 256, 4), ("medvit_v2", 128, 4), ("mstnet", 96, 4), ("aesnet", 224, 4)):
        net = build_finetune_model(name, k, pretrained=False, size=size).eval()
        with torch.no_grad():
            o = net(torch.rand(1, 3, size, size) * 2 - 1)
        print(f"   {name:10s} {size:3d} px  {sum(p.numel() for p in net.parameters()) / 1e6:6.2f} M  -> {tuple(o.shape)}")
    net = FrozenCNN("mobilenet_v2", 4, pretrained=False).eval()
    with torch.no_grad():
        o = net(torch.rand(1, 3, 224, 224) * 2 - 1)
    tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"   frozen mobilenet_v2 224 px  head {tr / 1e6:.2f} M trained -> {tuple(o.shape)}")

    print("9) Input-space attributions, localisation and sanity checks (final model)")
    from . import xai
    model = SpectraRet(cfg).eval()
    g = xai.grad_x_input(model, x, 0)
    ig = xai.integrated_gradients(model, x, 0, steps=2)
    oc = xai.occlusion(model, x, 0, patch=64)
    gt = torch.zeros(2, 128, 128, dtype=torch.bool)
    gt[:, 40:70, 50:90] = True
    for name, h in (("grad x input", g), ("IG", ig), ("occlusion", oc), ("central disc", xai.central_disc_map(128, 128)
                                                                           .expand(2, -1, -1))):
        iou, hit = xai.localisation_scores(h, gt)
        print(f"   {name:13s} map {tuple(h.shape)}  IoU {np.nanmean(iou):.3f}  pointing {np.nanmean(hit):.2f}")
    rho = xai.spearman_maps(xai.samx_spatial(model, x, 0), xai.samx_spatial(xai.randomised_copy(model), x, 0))
    print(f"   model-randomisation Spearman rho of SAM-X maps: {np.mean(rho):.3f}")

    print("10) Joint grading + segmentation (Sec. 7.7), 64 px")
    from .joint import JointModel
    x64 = torch.rand(2, 3, 64, 64) * 2 - 1
    t = (torch.rand(2, 11, 64, 64) > 0.95).float()
    s = torch.zeros(2, 11)
    s[0, :6] = 1
    for conf, dec in (("C1", "unet"), ("C2", "unet"), ("C3", "rmha"), ("C3a", "unet")):
        jm = JointModel(conf, dec, pretrained=False, uncertainty_weighting=(conf == "C3")).train()
        seg, lg = jm(x64)
        loss = jm.loss(seg, lg, y, m, t, s)
        loss.backward()
        print(f"   {conf:4s} {dec:5s} seg {None if seg is None else tuple(seg.shape)}  "
              f"heads {None if lg is None else len(lg)}  loss {float(loss):.3f}  |tanh g| {jm.gate_value():.3f}")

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

    print("12) LSD operators (Fig. 4b) and cost counting")
    from .cost import count_macs
    from .figures import band_frequency_responses
    _, _, split, recon = band_frequency_responses(64)
    print(f"   impulse reconstruction error {recon:.1e}; band 1 energy above 0.15 c/px "
          f"{split[0]['energy_above_0.15']:.2f}; band 4 energy below 0.06 c/px {split[3]['energy_below_0.06']:.2f}")
    from .compact_transformer import CompactTransformerStream
    print(f"   compact transformer stream: {count_macs(CompactTransformerStream(), torch.rand(1, 3, 96, 96)) / 1e6:.1f} MMACs")
