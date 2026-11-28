#!/usr/bin/env python3
"""SpectraRet (TensorFlow / Keras) - entry point for every experiment of the paper. Modules live in spectraret/.

Data and pre-study (Sec. 3-4)
    python main.py cohort      --inventory inventory.csv --out folds/              # Table 4 + grouped folds
    python main.py check-splits folds/fold_*.csv                                   # automated split check
    python main.py labelme     --folder bmrd_dr_json/ --group DR --out masks/       # LabelMe -> Stage 1 masks
    python main.py prestudy    --csv prestudy.csv --out runs/prestudy               # Table 5, gate P0
    python main.py probe       --csv inventory.csv --out runs/probe                 # linear probe screening

Model (Fig. 3) and its arms
    python main.py demo                                                             # self-test, no data needed
    python main.py train-seg   --csv seg.csv    --out runs/stage1
    python main.py train       --csv folds/fold_0.csv --seg-ckpt runs/stage1/stage1_best.weights.h5 --out runs/final
    python main.py cv          --folds folds/fold_*.csv --seeds 0 1 --arm final --preset final \\
                               --seg-ckpt runs/stage1/stage1_best.weights.h5 --out runs/cv      # 5 folds x 2 seeds
    python main.py cv          --folds ... --arm raw_control --preset raw_control --out runs/cv
    python main.py cv          --folds ... --kind finetune --model swinecat --arm swinecat --out runs/cv
    python main.py cv          --folds ... --kind frozen --backbone mobilenet_v2 --seeds 0 1 2 --arm mnv2 ...
    python main.py cv          --folds f0 f1 f2 --seeds 0 --kind gate_p1 --mode fixed --arm p1_fixed ...
    python main.py stats       --runs runs/cv/runs.csv --reference raw_control --out runs/cv/stats.json

Explanation, uncertainty, transfer, cost
    python main.py explain     --csv folds/fold_{0..4}.csv --ckpt runs/cv/final/fold_{0..4}/seed_0/best.weights.h5 --n 20
    python main.py localize    --ckpt best.weights.h5 --masks seg.csv --group DR --protocol val --out runs/xai
    python main.py uncertainty --csv folds/fold_*.csv --ckpt .../best.weights.h5 ... --disease DR --out runs/unc
    python main.py seg-uncertainty --seg-ckpt runs/stage1/stage1_best.weights.h5 --csv seg.csv --out runs/segunc
    python main.py joint       --grade-csv folds/fold_0.csv --seg-csv seg.csv --config C3 --out runs/joint
    python main.py external    --ckpt best.weights.h5 --csv acrima.csv --task glaucoma_binary --out runs/ext
    python main.py cost        --out runs/cost
    python main.py figure      --fig 4 --images a.jpg b.jpg c.jpg --labels DR AMD Glaucoma --out figs/fig4.png

Presets (spectraret/config.py): final (default) | full | learnable_lsd | inverted | all_cnn |
raw_control | coral | earlier_no_spectral | earlier_fixed_lsd | earlier | earlier_csf |
earlier_dsr | earlier_inverted_dsr | earlier_swap_clean | earlier_learnable_lsd
CSV formats: spectraret/data.py (grading, segmentation), spectraret/cohort.py (inventory).
Framework: TensorFlow 2.17 with Keras 3. Swin-V2-T (SwinECAT) and ViT-B/16 (XV-AMD) need their
ImageNet weights converted once: python tools/convert_torchvision_weights.py --model swin_v2_t
Requirements: requirements.txt. cohort / check-splits / labelme / prestudy / stats / figure 2, 5-8
run without TensorFlow.
"""
from __future__ import annotations

import argparse
import glob
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # quieter TensorFlow start-up

DISEASES = ("DR", "Glaucoma", "AMD")


def _device(arg):
    """cpu hides the GPUs from TensorFlow; gpu (or nothing) lets TensorFlow use them when present."""
    if arg == "cpu":
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
    return arg or "auto"


def make_config(args):
    """Preset first, then the individual switches."""
    from spectraret.config import build_config
    return build_config(
        args.preset,
        use_seg=False if getattr(args, "no_seg", False) else None,
        use_csf=True if getattr(args, "csf", False) else None,
        dsr=getattr(args, "dsr", None),
        lsd_learnable=True if getattr(args, "learnable_lsd", False) else None,
        assignment=getattr(args, "assignment", None),
        transformer=getattr(args, "transformer", None),
        mask_mode=getattr(args, "mask_mode", None),
        image_size=getattr(args, "image_size", None),
        head=getattr(args, "head", None),
        lambda_faith=getattr(args, "lambda_faith", None),
        pretrained=False if getattr(args, "no_pretrained", False) else None)


def _expand(paths):
    out = []
    for p in paths:
        hits = sorted(glob.glob(p))
        out.extend(hits or [p])
    return out


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default=None, choices=["cpu", "gpu"],
                        help="cpu hides the GPUs; default: TensorFlow uses a GPU when present")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--batch", type=int, default=32)
    common.add_argument("--workers", type=int, default=0)

    model_opts = argparse.ArgumentParser(add_help=False)
    model_opts.add_argument("--preset", default="final")
    model_opts.add_argument("--no-seg", action="store_true", help="skip Stage 1 (LSD reads the raw image)")
    model_opts.add_argument("--csf", action="store_true", help="switch on cross-spectral fusion")
    model_opts.add_argument("--dsr", choices=["uniform", "learned"])
    model_opts.add_argument("--learnable-lsd", action="store_true")
    model_opts.add_argument("--assignment", choices=["default", "inverted", "all_cnn"])
    model_opts.add_argument("--transformer", choices=["swinecat", "compact"])
    model_opts.add_argument("--head", choices=["softmax", "coral"])
    model_opts.add_argument("--lambda-faith", type=float, help="faithfulness loss weight (learned DSR only)")
    model_opts.add_argument("--mask-mode", choices=["hard", "soft"])
    model_opts.add_argument("--image-size", type=int)
    model_opts.add_argument("--no-pretrained", action="store_true")

    train_opts = argparse.ArgumentParser(add_help=False)
    train_opts.add_argument("--epochs", type=int, default=25)
    train_opts.add_argument("--patience", type=int, default=8)
    train_opts.add_argument("--min-gain", type=float, default=0.003)
    train_opts.add_argument("--select-on", choices=["f1_ma3", "qwk"], default="f1_ma3",
                            help="final model: 3-epoch MA of macro-F1; earlier runs: macro-QWK")
    train_opts.add_argument("--shuffle-labels", action="store_true", help="label-randomisation control")

    p = argparse.ArgumentParser(description="SpectraRet - every experiment of the paper.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- data -----------------------------------------------------------------------
    c = sub.add_parser("cohort", help="Table 4 encoding and grouped stratified folds")
    c.add_argument("--inventory", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--val-frac", type=float, default=0.15)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--stem-strip", help="regex removed from the end of file stems before grouping")

    cs = sub.add_parser("check-splits", help="automated split check")
    cs.add_argument("folds", nargs="+")

    lm = sub.add_parser("labelme", help="LabelMe polygons -> Stage 1 bit masks + seg CSV rows")
    lm.add_argument("--folder", required=True)
    lm.add_argument("--group", choices=DISEASES, required=True)
    lm.add_argument("--out", required=True)
    lm.add_argument("--skip-unknown", action="store_true")

    pr = sub.add_parser("prestudy", help="Sec. 4 spectral pre-study (Table 5)")
    pr.add_argument("--csv", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--size", type=int, default=512)
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--recompute", action="store_true")

    pb = sub.add_parser("probe", parents=[common], help="linear probe on frozen MobileNetV2 features")
    pb.add_argument("--csv", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--folds", type=int, default=4)
    pb.add_argument("--image-size", type=int, default=224)

    # ---- model ----------------------------------------------------------------------
    d = sub.add_parser("demo", parents=[model_opts], help="self-test on random tensors")
    d.add_argument("--pretrained", action="store_true", help="load ImageNet weights (default: random init)")
    d.add_argument("--quick", action="store_true", help="only the original model checks")

    s1 = sub.add_parser("train-seg", parents=[common, train_opts], help="Stage 1: segmentation")
    s1.add_argument("--csv", required=True)
    s1.add_argument("--out", required=True)
    s1.add_argument("--image-size", type=int, default=128)
    s1.add_argument("--no-pretrained", action="store_true")
    s1.set_defaults(batch=16)

    s2 = sub.add_parser("train", parents=[common, model_opts, train_opts], help="Stage 2: grading")
    s2.add_argument("--csv", required=True)
    s2.add_argument("--out", required=True)
    s2.add_argument("--seg-ckpt")

    p1 = sub.add_parser("gate-p1", parents=[common, train_opts], help="gate P1 small CNN (one run)")
    p1.add_argument("--csv", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--mode", choices=["raw", "fixed", "learnable"], required=True)
    p1.add_argument("--image-size", type=int, default=160)

    bf = sub.add_parser("baseline-frozen", parents=[common], help="frozen ImageNet CNN + 2-layer head (one run)")
    bf.add_argument("--csv", required=True)
    bf.add_argument("--out", required=True)
    bf.add_argument("--backbone", required=True)
    bf.add_argument("--epochs", type=int, default=40)
    bf.add_argument("--patience", type=int, default=8)
    bf.add_argument("--image-size", type=int, default=224)
    bf.add_argument("--diseases", nargs="+", choices=DISEASES)
    bf.add_argument("--no-pretrained", action="store_true")

    ft = sub.add_parser("baseline-finetune", parents=[common], help="fine-tuned transformer / disease-specific model")
    ft.add_argument("--csv", required=True)
    ft.add_argument("--out", required=True)
    ft.add_argument("--model", choices=["swinecat", "medvit_v2", "mstnet", "aesnet", "xvamd"], required=True)
    ft.add_argument("--epochs", type=int, default=25)
    ft.add_argument("--patience", type=int, default=8)
    ft.add_argument("--image-size", type=int)
    ft.add_argument("--diseases", nargs="+", choices=DISEASES)
    ft.add_argument("--no-pretrained", action="store_true")
    ft.set_defaults(batch=None)

    cv = sub.add_parser("cv", parents=[common, model_opts, train_opts], help="fold x seed runner")
    cv.add_argument("--folds", nargs="+", required=True, help="fold CSVs (globs allowed)")
    cv.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    cv.add_argument("--arm", required=True, help="name of the arm in runs.csv")
    cv.add_argument("--kind", choices=["spectraret", "gate_p1", "frozen", "finetune"], default="spectraret")
    cv.add_argument("--out", required=True)
    cv.add_argument("--seg-ckpt", help="Stage 1 checkpoint; may contain {fold}")
    cv.add_argument("--mode", choices=["raw", "fixed", "learnable"], help="gate_p1 arm")
    cv.add_argument("--backbone", help="frozen arm")
    cv.add_argument("--model", help="finetune arm")
    cv.add_argument("--diseases", nargs="+", choices=DISEASES)
    cv.add_argument("--overwrite", action="store_true")

    st = sub.add_parser("stats", help="CIs, paired Wilcoxon + Holm, gates, Friedman / Nemenyi")
    st.add_argument("--runs", required=True)
    st.add_argument("--reference", required=True, help="arm the others are compared with")
    st.add_argument("--rank-json", help='{"models": [...], "scores": [[per model] per disease]}')
    st.add_argument("--n-boot", type=int, default=5000)
    st.add_argument("--out", required=True)

    # ---- studies --------------------------------------------------------------------
    ex = sub.add_parser("explain", parents=[common], help="SAM-X, band IG and band deletion")
    ex.add_argument("--csv", nargs="+", required=True, help="one per checkpoint (fold order) or one")
    ex.add_argument("--ckpt", nargs="+", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--n", type=int, default=100, help="test images per disease and checkpoint")
    ex.add_argument("--ig-steps", type=int, default=32)
    ex.add_argument("--form", choices=["final", "dev"], default="final")
    ex.set_defaults(batch=8)

    lo = sub.add_parser("localize", parents=[common], help="localisation and sanity checks")
    lo.add_argument("--ckpt", required=True)
    lo.add_argument("--masks", required=True, help="seg CSV with image, mask, group")
    lo.add_argument("--group", choices=DISEASES, required=True)
    lo.add_argument("--methods", nargs="+", default=["samx", "ig", "grad_x_input", "occlusion", "stage1_mask",
                                                     "central_disc", "random"])
    lo.add_argument("--protocol", choices=["oracle", "val"], default="val",
                    help="oracle: 1.5 x mask area (development); val: fraction chosen on a validation part")
    lo.add_argument("--val-frac", type=float, default=0.3)
    lo.add_argument("--tolerance", type=int, default=0, help="pointing-game tolerance in pixels")
    lo.add_argument("--sign", choices=["pos", "abs"], default="pos")
    lo.add_argument("--n", type=int, default=100)
    lo.add_argument("--ig-steps", type=int, default=32)
    lo.add_argument("--patch", type=int, default=24)
    lo.add_argument("--disc-and-cup", action="store_true", help="glaucoma target = OD + OC (default OD)")
    lo.add_argument("--label-shuffled-ckpt", help="model trained with --shuffle-labels")
    lo.add_argument("--seed2-ckpt", help="same configuration, other seed")
    lo.add_argument("--out", required=True)
    lo.set_defaults(batch=8)

    un = sub.add_parser("uncertainty", parents=[common], help="deterministic / temperature / MC dropout / SNGP-style")
    un.add_argument("--csv", nargs="+", required=True)
    un.add_argument("--ckpt", nargs="+", required=True)
    un.add_argument("--out", required=True)
    un.add_argument("--disease", choices=DISEASES, required=True)
    un.add_argument("--passes", type=int, default=30)
    un.add_argument("--n-rff", type=int, default=512)
    un.add_argument("--n-boot", type=int, default=2000)
    un.add_argument("--shift-csv", help="shifted image set for shift-detection AUROC")

    su = sub.add_parser("seg-uncertainty", parents=[common], help="MC dropout in the Stage 1 decoder")
    su.add_argument("--seg-ckpt", required=True)
    su.add_argument("--csv", required=True)
    su.add_argument("--split", default="test")
    su.add_argument("--p", type=float, default=0.2, help="decoder dropout rate")
    su.add_argument("--passes", type=int, default=30)
    su.add_argument("--image-size", type=int, default=128)
    su.add_argument("--max-pixels", type=int, default=2_000_000)
    su.add_argument("--refer", type=float, default=0.10)
    su.add_argument("--out", required=True)
    su.set_defaults(batch=8)

    jt = sub.add_parser("joint", parents=[common], help="Sec. 7.7 joint grading + segmentation")
    jt.add_argument("--grade-csv")
    jt.add_argument("--seg-csv")
    jt.add_argument("--config", choices=["C1", "C2", "C3", "C3a"], required=True)
    jt.add_argument("--decoder", choices=["unet", "rmha"], default="rmha")
    jt.add_argument("--out", required=True)
    jt.add_argument("--epochs", type=int, default=25)
    jt.add_argument("--patience", type=int, default=8)
    jt.add_argument("--min-gain", type=float, default=0.003)
    jt.add_argument("--image-size", type=int, default=256)
    jt.add_argument("--unfreeze-from", type=int)
    jt.add_argument("--mc-dropout", type=float, default=0.0)
    jt.add_argument("--uncertainty-weighting", action="store_true")
    jt.add_argument("--lesion-balanced", action="store_true")
    jt.add_argument("--no-pretrained", action="store_true")
    jt.set_defaults(batch=16)

    et = sub.add_parser("external", parents=[common], help="transfer / external evaluation, no training")
    et.add_argument("--ckpt", required=True)
    et.add_argument("--csv", required=True)
    et.add_argument("--task", choices=["grades", "glaucoma_binary", "amd_detection", "dr_referable"], required=True)
    et.add_argument("--disease", choices=DISEASES, help="for --task grades")
    et.add_argument("--out", required=True)

    co = sub.add_parser("cost", help="parameters, MACs, CPU throughput (Table 19)")
    co.add_argument("--out", required=True)
    co.add_argument("--groups", nargs="+", default=["spectraret", "frozen", "finetune"])
    co.add_argument("--arms", nargs="+")
    co.add_argument("--frozen", nargs="+")
    co.add_argument("--threads", type=int, default=4)
    co.add_argument("--batch", type=int, default=8)
    co.add_argument("--timed", type=int, default=20)
    co.add_argument("--warmup", type=int, default=5)

    fg = sub.add_parser("figure", help="Figs. 2, 4-8")
    fg.add_argument("--fig", choices=["2", "4", "5", "6", "7", "8"], required=True)
    fg.add_argument("--input", help="results file the figure is drawn from")
    fg.add_argument("--out", required=True)
    fg.add_argument("--images", nargs="+")
    fg.add_argument("--labels", nargs="+")
    fg.add_argument("--arms", nargs="+")
    fg.add_argument("--title")
    return p


def main():
    args = build_parser().parse_args()
    if hasattr(args, "device"):
        args.device = _device(args.device)
    cmd = args.cmd
    if cmd == "cohort":
        import json
        from spectraret.cohort import make_folds, read_inventory
        summary = make_folds(read_inventory(args.inventory), args.out, args.folds, args.val_frac, args.seed,
                             args.stem_strip)
        print(json.dumps(summary, indent=1))
    elif cmd == "check-splits":
        import json
        from spectraret.cohort import check_splits
        rep = check_splits(_expand(args.folds))
        print(json.dumps(rep, indent=1))
        raise SystemExit(0 if rep["ok"] else 1)
    elif cmd == "labelme":
        from pathlib import Path
        from spectraret.cohort import write_csv
        from spectraret.masks import convert_labelme_folder
        rows = convert_labelme_folder(args.folder, args.out, args.group, "skip" if args.skip_unknown else "error")
        write_csv(Path(args.out) / "seg_rows.csv", rows, ["image", "split", "mask", "group"])
        print(f"{len(rows)} masks -> {args.out}; fill the split column of seg_rows.csv before training")
    elif cmd == "prestudy":
        from spectraret import prestudy
        prestudy.main(args)
    elif cmd == "probe":
        from spectraret import probe
        probe.main(args)
    elif cmd == "demo":
        from spectraret.selftest import run_demo
        cfg = make_config(args)
        cfg.pretrained = args.pretrained
        run_demo(cfg, args.preset, extra=not args.quick)
    elif cmd == "train-seg":
        from spectraret.train import train_stage1
        train_stage1(args)
    elif cmd == "train":
        from spectraret.train import train_stage2
        train_stage2(args, make_config(args))
    elif cmd == "gate-p1":
        from spectraret.gate_p1 import train_gate_p1
        train_gate_p1(args)
    elif cmd == "baseline-frozen":
        from spectraret.baselines.frozen_cnn import train_frozen_cnn
        train_frozen_cnn(args)
    elif cmd == "baseline-finetune":
        from spectraret.baselines.finetune import train_finetune
        train_finetune(args)
    elif cmd == "cv":
        from spectraret.cv import run_cv
        args.folds = _expand(args.folds)
        if args.kind == "gate_p1" and not args.image_size:
            args.image_size = 160
        if args.kind == "frozen" and args.epochs == 25:
            args.epochs = 40                              # Table 7: up to 40 epochs
        if args.kind == "finetune" and args.batch == 32:
            args.batch = None                             # model-dependent default
        run_cv(args, make_config(args) if args.kind == "spectraret" else None)
    elif cmd == "stats":
        from spectraret import stats
        stats.main(args)
    elif cmd == "explain":
        from spectraret.studies import run_explain
        args.csv, args.ckpt = _expand(args.csv), _expand(args.ckpt)
        run_explain(args)
    elif cmd == "localize":
        from spectraret.studies import run_localize
        run_localize(args)
    elif cmd == "uncertainty":
        from spectraret.studies import run_uncertainty
        args.csv, args.ckpt = _expand(args.csv), _expand(args.ckpt)
        run_uncertainty(args)
    elif cmd == "seg-uncertainty":
        from spectraret.seg_uncertainty import run_seg_uncertainty
        run_seg_uncertainty(args)
    elif cmd == "joint":
        from spectraret.joint import train_joint
        train_joint(args)
    elif cmd == "external":
        from spectraret.external import run_external
        run_external(args)
    elif cmd == "cost":
        from spectraret.cost import run_cost
        run_cost(args)
    elif cmd == "figure":
        from spectraret import figures
        figures.main(args)


if __name__ == "__main__":
    main()
