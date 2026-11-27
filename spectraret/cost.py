"""Sec. 6.6, Table 19 - parameters, MACs and CPU throughput.

    parameters   total and trainable (Stage 2 trainable for SpectraRet; Stage 1 is fixed)
    MACs         counted with torch.utils.flop_counter on the calls actually executed
                 (SpectraRet runs Stage 1 once, the CNN on three bands and the transformer
                 on two; the raw-image control runs the same passes on copies of the image);
                 fused attention is disabled so attention matmuls are counted; FLOPs = 2 x MACs
    throughput   CPU, four threads, float32, batch size 8, 20 timed passes after 5 warm-up
                 passes; reported as ms per image (batch throughput, not single-image latency)
    heads        the 30-pass MC-dropout and the single-pass SNGP-style heads are timed
                 separately on evidence vectors and added to the encoder time

The paper counted MACs with the TensorFlow profiler or fvcore; counts from different tools
and implementations differ somewhat.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .config import N_CLASSES, PRESETS, Config, count_params

SPECTRARET_ARMS = ("raw_control", "final", "earlier_fixed_lsd", "earlier_csf", "earlier_dsr", "earlier_swap_clean")
FROZEN = ("vgg16", "resnet50", "resnet101", "inception_v3", "inception_resnet_v2", "xception", "densenet121",
          "mobilenet_v2", "efficientnet_b0", "convnext_tiny")
FINETUNE = {"swinecat": 256, "medvit_v2": 224, "medvit_v2@128": 128, "mstnet": 96, "aesnet": 224, "xvamd": 224}


def _no_fused_attention():
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)


@torch.no_grad()
def count_macs(model, x):
    from torch.utils.flop_counter import FlopCounterMode
    _no_fused_attention()
    model.eval()
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2 / x.shape[0]           # MACs per image


@torch.no_grad()
def throughput_ms(model, x, warmup: int = 5, timed: int = 20):
    model.eval()
    for _ in range(warmup):
        model(x)
    t0 = time.perf_counter()
    for _ in range(timed):
        model(x)
    return 1000 * (time.perf_counter() - t0) / (timed * x.shape[0])


def measure(name, model, size, batch=8, trained=None, extra_ms=0.0, timed=20, warmup=5):
    total, tr = count_params(model)
    x = torch.rand(batch, 3, size, size) * 2 - 1
    macs = count_macs(model, x[:1])
    ms = throughput_ms(model, x, warmup, timed) + extra_ms
    row = {"model": name, "input": size, "params_M": total / 1e6, "trained_M": (trained if trained is not None else tr) / 1e6,
           "GMACs": macs / 1e9, "GFLOPs": 2 * macs / 1e9, "cpu_ms_per_image": ms}
    print(f"{name:34s} {size:4d}px  {row['params_M']:7.2f} M  {row['trained_M']:6.2f} M trained  "
          f"{row['GMACs']:7.2f} GMACs  {ms:8.1f} ms/image", flush=True)
    return row


@torch.no_grad()
def time_heads(dim=256, n=8, passes=30, timed=20):
    """ms per image of the uncertainty heads on evidence vectors (three diseases)."""
    from .heads import GradingHead
    from .uncertainty import SNGPStyleHead, mc_dropout_predict
    e = torch.randn(n, dim)
    mc = [GradingHead(dim, k) for k in N_CLASSES]
    sn = [SNGPStyleHead(dim, k, 512) for k in N_CLASSES]
    t0 = time.perf_counter()
    for _ in range(timed):
        for h in mc:
            mc_dropout_predict(h, e, passes)
    t_mc = 1000 * (time.perf_counter() - t0) / (timed * n)
    t0 = time.perf_counter()
    for _ in range(timed):
        for h in sn:
            h.predict(e)
    t_sn = 1000 * (time.perf_counter() - t0) / (timed * n)
    p_mc = sum(sum(p.numel() for p in h.parameters()) for h in mc)
    p_sn_tr = sum(sum(p.numel() for p in h.parameters()) for h in sn)
    p_sn_fixed = sum(sum(b.numel() for b in h.buffers()) for h in sn)
    return {"mc_dropout_ms": t_mc, "sngp_ms": t_sn, "mc_params": p_mc, "sngp_trained": p_sn_tr, "sngp_fixed": p_sn_fixed}


def run_cost(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rows = []
    groups = set(args.groups)
    if "spectraret" in groups:
        from .model import SpectraRet
        for arm in args.arms or SPECTRARET_ARMS:
            cfg = Config(**{**PRESETS[arm], "pretrained": False})
            rows.append(measure(f"SpectraRet {arm}", SpectraRet(cfg), cfg.image_size, args.batch,
                                timed=args.timed, warmup=args.warmup))
        heads = time_heads(timed=args.timed)
        base = next((r for r in rows if r["model"] == "SpectraRet final"), None)
        if base:
            rows.append({**base, "model": "SpectraRet final + MC-dropout heads (30 passes)",
                         "params_M": base["params_M"] + heads["mc_params"] / 1e6,
                         "cpu_ms_per_image": base["cpu_ms_per_image"] + heads["mc_dropout_ms"]})
            rows.append({**base, "model": "SpectraRet final + SNGP-style heads (1 pass)",
                         "params_M": base["params_M"] + (heads["sngp_trained"] + heads["sngp_fixed"]) / 1e6,
                         "cpu_ms_per_image": base["cpu_ms_per_image"] + heads["sngp_ms"]})
        rows.append({"model": "uncertainty heads alone", **heads})
    if "frozen" in groups:
        from .baselines.frozen_cnn import FrozenCNN
        for name in args.frozen or FROZEN:
            try:
                rows.append(measure(name, FrozenCNN(name, 4, pretrained=False), 224, args.batch,
                                    timed=args.timed, warmup=args.warmup))
            except SystemExit as exc:                    # timm missing
                print(f"{name}: skipped ({exc})")
    if "finetune" in groups:
        from .baselines.finetune import build_finetune_model
        for name, size in FINETUNE.items():
            base = name.split("@")[0]
            k = 3 if base == "xvamd" else 4
            rows.append(measure(name, build_finetune_model(base, k, pretrained=False, size=size), size, args.batch,
                                timed=args.timed, warmup=args.warmup))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost.json").write_text(json.dumps(rows, indent=1))
    return rows
