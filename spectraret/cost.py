"""Sec. 6.6, Table 19 - parameters, MACs and CPU throughput (TensorFlow).

    parameters   total and trainable weights, Keras convention (BatchNorm statistics count;
                 Stage 2 trainable for SpectraRet, Stage 1 is fixed)
    MACs         counted with the TensorFlow profiler on the frozen inference graph of the
                 calls actually executed (SpectraRet runs Stage 1 once, the CNN on three bands
                 and the transformer on two; the raw-image control runs the same passes on
                 copies of the image). Attention is written with matmuls (layers.Attention) so
                 that it is counted. The profiler reports FLOPs; MACs = FLOPs / 2.
    throughput   CPU, four threads, float32, batch size 8, 20 timed passes after 5 warm-up
                 passes; reported as ms per image (batch throughput, not single-image latency)
    heads        the 30-pass MC-dropout and the single-pass SNGP-style heads are timed
                 separately on evidence vectors and added to the encoder time
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import N_CLASSES, PRESETS, Config

SPECTRARET_ARMS = ("raw_control", "final", "earlier_fixed_lsd", "earlier_csf", "earlier_dsr", "earlier_swap_clean")
FROZEN = ("vgg16", "resnet50", "resnet101", "inception_v3", "inception_resnet_v2", "xception", "densenet121",
          "mobilenet_v2", "efficientnet_b0", "convnext_tiny")
FINETUNE = {"swinecat": 256, "medvit_v2": 224, "medvit_v2@128": 128, "mstnet": 96, "aesnet": 224, "xvamd": 224}


def set_threads(n: int):
    """Must run before TensorFlow executes its first op."""
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError as exc:
        print(f"warning: thread count not set ({exc})")


def count_flops(model, size: int) -> float:
    """FLOPs of one inference pass on a (1, size, size, 3) input (TensorFlow profiler)."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
    fn = tf.function(lambda x: model(x, training=False))
    concrete = fn.get_concrete_function(tf.TensorSpec([1, size, size, 3], tf.float32))
    _, graph_def = convert_variables_to_constants_v2_as_graph(concrete)
    with tf.Graph().as_default() as g:
        tf.graph_util.import_graph_def(graph_def, name="")
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts["output"] = "none"
        prof = tf.compat.v1.profiler.profile(graph=g, run_meta=tf.compat.v1.RunMetadata(), cmd="op", options=opts)
    return float(prof.total_float_ops)


def throughput_ms(model, size, batch=8, warmup: int = 5, timed: int = 20):
    import tensorflow as tf
    fn = tf.function(lambda x: model(x, training=False))
    x = tf.random.uniform((batch, size, size, 3), -1, 1)
    for _ in range(warmup):
        tf.nest.map_structure(lambda t: t.numpy() if hasattr(t, "numpy") else t, fn(x))
    t0 = time.perf_counter()
    for _ in range(timed):
        tf.nest.map_structure(lambda t: t.numpy() if hasattr(t, "numpy") else t, fn(x))
    return 1000 * (time.perf_counter() - t0) / (timed * batch)


def measure(name, model, size, batch=8, extra_ms=0.0, timed=20, warmup=5):
    from .layers import count_params
    total, tr = count_params(model)
    flops = count_flops(model, size)
    ms = throughput_ms(model, size, batch, warmup, timed) + extra_ms
    row = {"model": name, "input": size, "params_M": total / 1e6, "trained_M": tr / 1e6, "GMACs": flops / 2e9,
           "GFLOPs": flops / 1e9, "cpu_ms_per_image": ms}
    print(f"{name:34s} {size:4d}px  {row['params_M']:7.2f} M  {row['trained_M']:6.2f} M trained  "
          f"{row['GMACs']:7.2f} GMACs  {ms:8.1f} ms/image", flush=True)
    return row


def time_heads(dim=256, n=8, passes=30, timed=20):
    """ms per image of the uncertainty heads on evidence vectors (three diseases)."""
    from .heads import GradingHead
    from .layers import count_params
    from .uncertainty import SNGPStyleHead, mc_dropout_predict
    e = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
    mc = [GradingHead(dim, k) for k in N_CLASSES]
    sn = [SNGPStyleHead(dim, k, 512) for k in N_CLASSES]
    for h in mc + sn:
        h(e)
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
    sn_counts = [count_params(h) for h in sn]
    return {"mc_dropout_ms": t_mc, "sngp_ms": t_sn, "mc_params": sum(count_params(h)[0] for h in mc),
            "sngp_trained": sum(c[1] for c in sn_counts), "sngp_fixed": sum(c[0] - c[1] for c in sn_counts)}


def run_cost(args):
    set_threads(args.threads)
    import keras
    keras.utils.set_random_seed(0)
    rows = []
    groups = set(args.groups)
    if "spectraret" in groups:
        from .model import SpectraRet
        for arm in args.arms or SPECTRARET_ARMS:
            cfg = Config(**{**PRESETS[arm], "pretrained": False})
            rows.append(measure(f"SpectraRet {arm}", SpectraRet(cfg).build_all(), cfg.image_size, args.batch,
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
            rows.append(measure(name, FrozenCNN(name, 4, pretrained=False), 224, args.batch,
                                timed=args.timed, warmup=args.warmup))
    if "finetune" in groups:
        from .baselines.finetune import build_finetune_model
        for name, size in FINETUNE.items():
            base = name.split("@")[0]
            rows.append(measure(name, build_finetune_model(base, 3 if base == "xvamd" else 4, pretrained=False,
                                                           size=size), size, args.batch,
                                timed=args.timed, warmup=args.warmup))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost.json").write_text(json.dumps(rows, indent=1))
    return rows
