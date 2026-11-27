"""Post-training studies on Stage 2 checkpoints (Sec. 6.5, Tables 13, 14, 17, 18).

The final-model repeat explains / evaluates each fold's test images with that fold's own
checkpoint: pass one --ckpt and one --csv per fold (same order). A single pair also works.

run_explain:      SAM-X (final or development form) and band IG band profiles; band-deletion
                  AUC for both rankings with zeroing and training-mean replacement, against the
                  exact random reference over all 24 orders; image-bootstrap intervals of the
                  differences; fraction of runs in which SAM-X beat random; band-order
                  stability across runs (Kendall tau); CPU time per image.
run_localize:     lesion / disc localisation of SAM-X, input-space IG, gradient x input and
                  occlusion against masks (IoU, pointing game), with the central-disc,
                  random and Stage 1 mask references; oracle-area or validation-chosen
                  threshold; model- and label-randomisation and seed-to-seed sanity checks.
run_uncertainty:  deterministic, temperature-scaled, MC-dropout and SNGP-style heads on the
                  same frozen evidence vector e_d of one disease, out-of-fold predictions pooled
                  over the runs; each head's own score and the common scores; referral of
                  the 20% most uncertain cases; image-bootstrap deltas against the references;
                  optional shift-detection AUROC on a shifted image set.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import BAND_NAMES, DISEASES, N_CLASSES, SEG_GROUPS
from .data import GradeDataset, SegDataset, loader, read_csv, row_grades, split_rows
from .heads import GradingHead
from .metrics import (auroc, entropy, error_reduction_at_coverage, referred_fraction_of_errors,
                      uncertainty_metrics)
from .samx import (band_integrated_gradients, band_subset_scores, deletion_auc, deletion_ratios,
                   random_deletion_ratios, samx)
from .stats import bootstrap_ci
from .train import load_model, predict
from .uncertainty import (SNGPStyleHead, fit_head, fit_temperature, mc_dropout_samples,
                          predictive_variance)


def _pairs(args):
    ckpts = args.ckpt if isinstance(args.ckpt, (list, tuple)) else [args.ckpt]
    csvs = args.csv if isinstance(args.csv, (list, tuple)) else [args.csv]
    if len(csvs) == 1 and len(ckpts) > 1:
        csvs = csvs * len(ckpts)
    if len(ckpts) != len(csvs):
        raise SystemExit("give one --csv per --ckpt (fold order) or a single --csv")
    return list(zip(ckpts, csvs))


@torch.no_grad()
def mean_train_bands(model, rows, cfg, device, n_max: int = 200):
    """Training-mean band images (B, C, H, W), used as the deletion replacement control."""
    dl = loader(GradeDataset(rows[:n_max], cfg.image_size), 16, False)
    acc, n = None, 0
    for x, _, _ in dl:
        x_seg, _ = model.segment(x.to(device))
        f = model.bands(x_seg).sum(0)
        acc = f if acc is None else acc + f
        n += len(x)
    return acc / max(n, 1)


def per_image_auc(ratios):
    """Per-image deletion AUC; its mean equals deletion_auc of the mean curve."""
    return ((ratios[:, :-1] + ratios[:, 1:]) / 2).mean(1)


def _ci(diff, n_boot=5000):
    m, lo, hi = bootstrap_ci(np.asarray(diff, float), n_boot)
    return {"mean": m, "ci": [lo, hi]}


# ---------------------------------------------------------------------------------------
# band-space faithfulness (Tables 17-18)
# ---------------------------------------------------------------------------------------
def run_explain(args):
    device = torch.device(args.device)
    form = getattr(args, "form", "final")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = _pairs(args)
    acc = {name: {"prof": [], "ig": [], "spatial": [], "auc": {}, "ratios": {}, "run_auc": [], "run_prof": [],
                  "ms": {}} for name in DISEASES}
    for run, (ckpt, csv_path) in enumerate(pairs):
        model, cfg = load_model(ckpt, device)
        rows = read_csv(csv_path)
        test, train = split_rows(rows, "test"), split_rows(rows, "train")
        mean_bands = mean_train_bands(model, train, cfg, device) if train else None
        for d, name in enumerate(DISEASES):
            sel = [r for r in test if row_grades(r)[d] is not None][:args.n]
            if not sel:
                continue
            a = acc[name]
            run_auc, start = {}, len(a["prof"])
            for x, _, _ in loader(GradeDataset(sel, cfg.image_size), args.batch, False):
                x = x.to(device)
                t0 = time.perf_counter()
                sx = samx(model, x, form)
                a["ms"].setdefault("samx", []).append(1000 * (time.perf_counter() - t0) / len(x))
                t0 = time.perf_counter()
                ig = band_integrated_gradients(model, x, d, args.ig_steps)["profile"].cpu()
                a["ms"].setdefault("band_ig", []).append(1000 * (time.perf_counter() - t0) / len(x))
                sx_d = sx["profile"][:, d].cpu()
                a["prof"].append(sx_d)
                a["ig"].append(ig)
                a["spatial"].append(sx["spatial"][:, d].cpu())
                rank_sx, rank_ig = sx_d.argsort(1, descending=True), ig.argsort(1, descending=True)
                curves = {}
                sc = band_subset_scores(model, x, d)
                curves["samx_zero"] = deletion_ratios(sc, rank_sx)
                curves["ig_zero"] = deletion_ratios(sc, rank_ig)
                curves["random_zero"] = random_deletion_ratios(sc, len(x), cfg.n_bands)
                if mean_bands is not None:
                    scm = band_subset_scores(model, x, d, mean_bands)
                    curves["samx_mean"] = deletion_ratios(scm, rank_sx)
                    curves["ig_mean"] = deletion_ratios(scm, rank_ig)
                    curves["random_mean"] = random_deletion_ratios(scm, len(x), cfg.n_bands)
                for key, r in curves.items():
                    a["ratios"].setdefault(key, []).append(r)
                    a["auc"].setdefault(key, []).append(per_image_auc(r))
                    run_auc.setdefault(key, []).append(per_image_auc(r))
            a["run_auc"].append({k: float(torch.cat(v).mean()) for k, v in run_auc.items()})
            a["run_prof"].append(torch.cat(a["prof"][start:]).mean(0).numpy())
        print(f"run {run}: {ckpt} explained", flush=True)

    summary, arrays = {"form": form, "n_runs": len(pairs)}, {}
    for name in DISEASES:
        a = acc[name]
        if not a["prof"]:
            continue
        prof, ig = torch.cat(a["prof"]), torch.cat(a["ig"])
        auc = {k: torch.cat(v).numpy() for k, v in a["auc"].items()}
        res = {"n": len(prof),
               "samx_band_profile_mean": dict(zip(BAND_NAMES, prof.mean(0).tolist())),
               "samx_top_band_counts": dict(zip(BAND_NAMES, np.bincount(prof.argmax(1).numpy(),
                                                                         minlength=len(BAND_NAMES)).tolist())),
               "ig_band_profile_mean": dict(zip(BAND_NAMES, ig.mean(0).tolist())),
               "ms_per_image": {k: float(np.mean(v)) for k, v in a["ms"].items()}}
        for key, val in a["ratios"].items():
            res[f"deletion_auc_{key}"], res[f"deletion_curve_{key}"] = deletion_auc(torch.cat(val))
        for repl in ("zero", "mean"):
            if f"samx_{repl}" in auc:
                res[f"delta_auc_samx_minus_random_{repl}"] = _ci(auc[f"samx_{repl}"] - auc[f"random_{repl}"])
                res[f"delta_auc_samx_minus_ig_{repl}"] = _ci(auc[f"samx_{repl}"] - auc[f"ig_{repl}"])
        res["top1_ratio"] = {k: res[f"deletion_curve_{k}"][1] for k in ("samx_zero", "ig_zero", "random_zero")}
        runs = a["run_auc"]
        res["fraction_of_runs_samx_beats_random"] = float(np.mean([r["samx_zero"] < r["random_zero"] for r in runs]))
        # band-order stability across runs: Kendall tau between the runs' mean band profiles
        if len(a["run_prof"]) > 1:
            from scipy.stats import kendalltau
            taus = [kendalltau(p, q).correlation for p, q in itertools.combinations(a["run_prof"], 2)]
            res["band_order_kendall_tau_across_runs"] = _ci(taus)
        summary[name] = res
        arrays[f"{name}_samx_profile"] = prof.numpy()
        arrays[f"{name}_ig_profile"] = ig.numpy()
        arrays[f"{name}_samx_spatial"] = torch.cat(a["spatial"]).numpy()
        for k, v in auc.items():
            arrays[f"{name}_auc_{k}"] = v
        print(name, json.dumps({k: v for k, v in res.items() if not k.startswith("deletion_curve")}, indent=1))
    (out_dir / "xai_summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out_dir / "xai_maps.npz", **arrays)
    return summary


# ---------------------------------------------------------------------------------------
# localisation and sanity checks (Tables 17-18)
# ---------------------------------------------------------------------------------------
def _target_channels(group: str, disc_only: bool = True):
    if group == "Glaucoma":
        return (9,) if disc_only else (9, 10)
    return SEG_GROUPS[group]


def run_localize(args):
    """args: ckpt, masks (seg CSV: image, mask, group [, split]), group (DR | AMD | Glaucoma),
    methods, protocol (oracle | val), val_frac, tolerance, n, device, batch, ig_steps,
    patch, sign, label_shuffled_ckpt, seed2_ckpt, out."""
    from . import xai
    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt, device)
    d = DISEASES.index(args.group)
    chans = _target_channels(args.group, not getattr(args, "disc_and_cup", False))
    rows = [r for r in read_csv(args.masks) if r["group"] == args.group][:args.n]
    if not rows:
        raise SystemExit(f"no {args.group} rows in {args.masks}")
    ds = SegDataset(rows, cfg.image_size)
    xs, gts = [], []
    for x, t, _ in loader(ds, args.batch, False):
        xs.append(x)
        gts.append(t[:, list(chans)].amax(1) > 0.5)
    x_all, gt_all = torch.cat(xs), torch.cat(gts)
    keep = gt_all.flatten(1).any(1)                     # images with an empty target are skipped
    x_all, gt_all = x_all[keep], gt_all[keep]

    def maps_for(m, method):
        out, ms = [], []
        for s in range(0, len(x_all), args.batch):
            xb = x_all[s:s + args.batch].to(device)
            t0 = time.perf_counter()
            if method == "samx":
                h = xai.samx_spatial(m, xb, d, "final")
            elif method == "ig":
                h = xai.integrated_gradients(m, xb, d, args.ig_steps)
            elif method == "grad_x_input":
                h = xai.grad_x_input(m, xb, d)
            elif method == "occlusion":
                h = xai.occlusion(m, xb, d, args.patch)
            elif method == "stage1_mask":
                h = xai.stage1_mask_map(m, xb, chans)
            elif method == "central_disc":
                h = xai.central_disc_map(*xb.shape[-2:]).expand(len(xb), -1, -1)
            elif method == "random":
                h = xai.random_map(len(xb), *xb.shape[-2:], seed=s)
            else:
                raise ValueError(method)
            ms.append(1000 * (time.perf_counter() - t0) / len(xb))
            out.append(h.detach().cpu())
        return torch.cat(out), float(np.mean(ms))

    methods = list(args.methods)
    if model.seg is None and "stage1_mask" in methods:
        methods.remove("stage1_mask")
    rng = np.random.default_rng(args.seed)
    n = len(x_all)
    val_idx = rng.choice(n, int(round(args.val_frac * n)), replace=False) if args.protocol == "val" else []
    test_idx = np.setdiff1d(np.arange(n), val_idx)
    out = {"group": args.group, "channels": list(chans), "protocol": args.protocol, "n_images": int(n),
           "n_test": int(len(test_idx)), "methods": {}}
    maps = {}
    for method in methods:
        h, ms = maps_for(model, method)
        maps[method] = h
        frac = None
        if args.protocol == "val":
            frac, _ = xai.choose_fraction([xai._resize_map(h[i][None], gt_all[i].shape)[0].clamp_min(0)
                                           for i in val_idx], [gt_all[i] for i in val_idx])
        ious, hits = xai.localisation_scores(h[test_idx], gt_all[test_idx], "oracle" if frac is None else "fraction",
                                             frac, args.tolerance, args.sign)
        out["methods"][method] = {"iou": _ci(ious[np.isfinite(ious)]), "pointing_game": _ci(hits[np.isfinite(hits)]),
                                  "fraction": frac, "ms_per_image": ms}
        print(f"{method:14s} IoU {np.nanmean(ious):.3f}  pointing {np.nanmean(hits):.3f}  {ms:.0f} ms/image", flush=True)
    if "samx" in maps and "stage1_mask" in maps:
        ia = xai.localisation_scores(maps["samx"][test_idx], gt_all[test_idx], sign=args.sign)[0]
        ib = xai.localisation_scores(maps["stage1_mask"][test_idx], gt_all[test_idx], sign=args.sign)[0]
        ok = np.isfinite(ia) & np.isfinite(ib)
        out["samx_minus_stage1_mask_iou"] = _ci(ia[ok] - ib[ok])
    # sanity checks on the SAM-X maps (Adebayo et al., 2018), limit 0.30
    if "samx" in maps:
        rnd, _ = maps_for(xai.randomised_copy(model, args.seed), "samx")
        out["model_randomisation_rho"] = _ci(xai.spearman_maps(maps["samx"], rnd))
        if getattr(args, "label_shuffled_ckpt", None):
            m2, _ = load_model(args.label_shuffled_ckpt, device)
            out["label_randomisation_rho"] = _ci(xai.spearman_maps(maps["samx"], maps_for(m2, "samx")[0]))
        if getattr(args, "seed2_ckpt", None):
            m3, _ = load_model(args.seed2_ckpt, device)
            out["seed_to_seed_rho_samx"] = _ci(xai.spearman_maps(maps["samx"], maps_for(m3, "samx")[0]))
            if "ig" in maps:
                out["seed_to_seed_rho_ig"] = _ci(xai.spearman_maps(maps["ig"], maps_for(m3, "ig")[0]))
        out["sanity_limit_rho"] = 0.30
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"localize_{args.group}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(out_dir / f"localize_{args.group}_maps.npz", gt=gt_all.numpy(),
                        **{k: v.numpy() for k, v in maps.items()})
    return out


# ---------------------------------------------------------------------------------------
# uncertainty heads (Tables 13-14)
# ---------------------------------------------------------------------------------------
@torch.no_grad()
def disease_embeddings(model, rows, d, cfg, device, batch):
    """e_d, grading logits and grades of the rows labelled for disease d."""
    sel = [r for r in rows if row_grades(r)[d] is not None]
    if not sel:
        return torch.zeros(0, cfg.dim), torch.zeros(0, N_CLASSES[d]), torch.zeros(0, dtype=torch.long)
    logits, y, _, e = predict(model, loader(GradeDataset(sel, cfg.image_size), batch, False), device)
    return e[:, d], logits[d], y[:, d]


@torch.no_grad()
def all_embeddings(model, rows, d, cfg, device, batch):
    """e_d and logits of every row (labelled or not), for a shifted image set."""
    dl = loader(GradeDataset(rows, cfg.image_size), batch, False)
    logits, _, _, e = predict(model, dl, device)
    return e[:, d], logits[d]


def _heads_for_run(model, cfg, rows, d, k, device, args):
    e_tr, _, y_tr = disease_embeddings(model, split_rows(rows, "train"), d, cfg, device, args.batch)
    e_va, lg_va, y_va = disease_embeddings(model, split_rows(rows, "val"), d, cfg, device, args.batch)
    if len(e_tr) == 0:
        raise SystemExit(f"no training images labelled for {DISEASES[d]}")
    torch.manual_seed(args.seed)
    if len(e_va):
        t = fit_temperature(lg_va, y_va)
    else:
        print(f"warning: no validation images for {DISEASES[d]}; temperature set to 1", flush=True)
        t = 1.0
    mc_head = fit_head(GradingHead(cfg.dim, k, 128, 0.3), e_tr, y_tr, seed=args.seed)
    sngp = SNGPStyleHead(cfg.dim, k, args.n_rff, args.seed)
    sngp.adapt(e_tr, seed=args.seed)
    fit_head(sngp, e_tr, y_tr, seed=args.seed)
    sngp.fit_laplace(e_tr)
    return t, mc_head, sngp


def _apply_heads(e, lg, t, mc_head, sngp, passes):
    det = torch.softmax(lg, 1)
    mc = mc_dropout_samples(mc_head, e, passes)
    sn = sngp.predict(e)
    probs = {"deterministic": det, "temperature": torch.softmax(lg / t, 1), "mc_dropout": mc.mean(0), "sngp": sn}
    native = {"deterministic": 1 - det.max(1).values, "temperature": 1 - probs["temperature"].max(1).values,
              "mc_dropout": predictive_variance(mc), "sngp": torch.from_numpy(entropy(sn.numpy()))}
    return {n: p.numpy() for n, p in probs.items()}, {n: u.numpy() for n, u in native.items()}


def run_uncertainty(args):
    device = torch.device(args.device)
    d = DISEASES.index(args.disease)
    k = N_CLASSES[d]
    pairs = _pairs(args)
    probs = {}
    native = {}
    ys, temps = [], []
    shift = None
    for run, (ckpt, csv_path) in enumerate(pairs):
        model, cfg = load_model(ckpt, device)
        rows = read_csv(csv_path)
        t, mc_head, sngp = _heads_for_run(model, cfg, rows, d, k, device, args)
        temps.append(t)
        e_te, lg_te, y_te = disease_embeddings(model, split_rows(rows, "test"), d, cfg, device, args.batch)
        if len(e_te) == 0:
            print(f"run {run}: no test images for {args.disease}, skipped", flush=True)
            continue
        p, u = _apply_heads(e_te, lg_te, t, mc_head, sngp, args.passes)
        for n in p:
            probs.setdefault(n, []).append(p[n])
            native.setdefault(n, []).append(u[n])
        ys.append(y_te.numpy())
        if run == 0 and getattr(args, "shift_csv", None):
            srows = read_csv(args.shift_csv)
            e_s, lg_s = all_embeddings(model, srows, d, cfg, device, args.batch)
            ps, us = _apply_heads(e_s, lg_s, t, mc_head, sngp, args.passes)
            ys_s = [row_grades(r)[d] for r in srows]
            shift = {"probs": ps, "native": us, "y": np.array([-1 if v is None else v for v in ys_s]),
                     "id_probs": p, "id_native": u, "id_y": y_te.numpy()}
        print(f"run {run}: {len(y_te)} test images", flush=True)
    y = np.concatenate(ys)
    probs = {n: np.concatenate(v) for n, v in probs.items()}
    native = {n: np.concatenate(v) for n, v in native.items()}

    primary = "macro_f1" if args.disease == "AMD" else "qwk"
    heads = {n: uncertainty_metrics(y, probs[n], k, native[n]) for n in probs}
    u_max = {n: 1 - probs[n].max(1) for n in probs}
    for n in probs:
        heads[n]["referred_fraction_of_top_class_errors"] = referred_fraction_of_errors(y, probs[n], u_max[n], k - 1)
    # image-bootstrap deltas, head - reference (negative is better for Brier, NLL, AURC)
    from .metrics import aurc, brier, macro_f1, nll, qwk
    from .stats import image_bootstrap
    err = lambda p: p.argmax(1) != y
    deltas = {}
    for head in ("mc_dropout", "sngp"):
        for ref in ("deterministic", "temperature"):
            ph, pr = probs[head], probs[ref]
            idx = np.arange(len(y))
            prim = (lambda i: (macro_f1 if primary == "macro_f1" else qwk)(y[i], ph[i].argmax(1), k)
                    - (macro_f1 if primary == "macro_f1" else qwk)(y[i], pr[i].argmax(1), k))
            deltas[f"{head}_vs_{ref}"] = {
                f"delta_{primary}": image_bootstrap(prim, idx, n_boot=args.n_boot),
                "delta_brier": image_bootstrap(lambda i: brier(y[i], ph[i]) - brier(y[i], pr[i]), idx, n_boot=args.n_boot),
                "delta_nll": image_bootstrap(lambda i: nll(y[i], ph[i]) - nll(y[i], pr[i]), idx, n_boot=args.n_boot),
                "delta_err_auroc_same_score": image_bootstrap(
                    lambda i: auroc(u_max[head][i], err(ph)[i]) - auroc(u_max[ref][i], err(pr)[i]), idx, n_boot=args.n_boot),
                "delta_aurc_same_score": image_bootstrap(
                    lambda i: aurc(y[i], ph[i], u_max[head][i]) - aurc(y[i], pr[i], u_max[ref][i]), idx, n_boot=args.n_boot),
                "err_reduction_80": image_bootstrap(
                    lambda i: error_reduction_at_coverage(y[i], ph[i], u_max[head][i]), idx, n_boot=args.n_boot),
                "err_reduction_80_reference": error_reduction_at_coverage(y, pr, u_max[ref])}
    report = {"disease": args.disease, "n_runs": len(pairs), "n_test_pooled": int(len(y)),
              "temperatures": temps, "heads": heads, "deltas": deltas,
              "note": "image-bootstrap intervals of pooled out-of-fold predictions; they do not cover retraining"}
    if shift is not None:
        res = {}
        for n in shift["probs"]:
            u_id, u_sh = 1 - shift["id_probs"][n].max(1), 1 - shift["probs"][n].max(1)
            lab = np.r_[np.zeros(len(u_id)), np.ones(len(u_sh))].astype(bool)
            res[n] = {"shift_detection_auroc": auroc(np.r_[u_id, u_sh], lab)}
            ok = shift["y"] >= 0
            if ok.any():
                e = shift["probs"][n][ok].argmax(1) != shift["y"][ok]
                res[n]["error_auroc_under_shift"] = auroc(u_sh[ok], e)
        report["shift"] = res
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=float))
    keys = {"deterministic": "det", "temperature": "temp", "mc_dropout": "mc", "sngp": "sngp"}
    np.savez_compressed(out_dir / "samples.npz", y=y,
                        **{f"{keys[n]}_probs": p for n, p in probs.items()},
                        **{f"{keys[n]}_unc": 1 - p.max(1) for n, p in probs.items()},
                        **{f"{keys[n]}_native": u for n, u in native.items()})
    print(json.dumps({n: {m: round(v, 4) for m, v in h.items() if isinstance(v, float)} for n, h in heads.items()},
                     indent=1))
    return report
