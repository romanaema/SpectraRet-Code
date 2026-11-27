"""Figures of the paper from the saved results (matplotlib, static PNG / PDF).

    fig2   spectral pre-study (prestudy.json): per-band % difference from the mean of the
           collection medians, and the largest eta^2 per comparison (log scale)
    fig4   fixed LSD: band images of example fundus photographs and the radially averaged
           magnitude responses of the four band operators (needs torch)
    fig5   ranking of the models with a valid result on all three diseases, and the
           critical-difference diagram (stats.friedman_nemenyi)
    fig6   forest plot of the fold x seed arms (stats.py summary JSON)
    fig7   reliability diagrams (5 bins with >= 2 images) and risk-coverage curves of the
           uncertainty heads (studies.run_uncertainty samples.npz)
    fig8   bubble chart of accuracy against GFLOPs (log), bubble area ~ parameters

Colour: diseases take the first three categorical slots (blue, orange, aqua), the only
three of the reference palette that stay distinguishable for every pair under colour-vision
deficiency; text stays in neutral inks; grids are recessive.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
DISEASE_COLOUR = {"DR": SERIES[0], "Glaucoma": SERIES[1], "AMD": SERIES[2]}
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def _save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if str(out).endswith(".png"):
        fig.savefig(str(out)[:-4] + ".pdf")
    print(f"-> {out}")


# ---------------------------------------------------------------------------------------
def fig2(prestudy_json, out):
    plt = _plt()
    res = json.loads(Path(prestudy_json).read_text())
    diff = res["fig2a_percent_difference"]
    bands = list(diff)
    cols = [c for c in ("DR", "Glaucoma", "AMD") if c in diff[bands[0]]]
    eta = {c["comparison"]: c for c in res["comparisons"]}
    first = res["comparisons"][0]
    import textwrap
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1, 1.2]}, layout="constrained")
    w = 0.8 / len(cols)
    x = np.arange(len(bands))
    for i, c in enumerate(cols):
        a.bar(x + (i - (len(cols) - 1) / 2) * w, [diff[bd][c] for bd in bands], w * 0.9, color=DISEASE_COLOUR[c],
              label=c, linewidth=0)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(x, [f"{bd.split('_')[0]}\n$\\eta^2$={first['bands'][bd]['eta2']:.3f}" for bd in bands])
    a.set_ylabel("Difference from mean of\ncollection medians (%)")
    a.set_xlabel("Detail band (D1 = finest)")
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    a.set_title("(a)", loc="left", pad=22)
    names = list(eta)
    vals = [eta[n]["largest"]["eta2"] if "largest" in eta[n] else np.nan for n in names]
    lab = [f"{eta[n]['largest']['eta2']:.3f} ({eta[n]['largest']['band'].split('_')[0]})" if "largest" in eta[n] else ""
           for n in names]
    y = np.arange(len(names))[::-1]
    b.scatter(np.clip(vals, 1e-4, None), y, s=36, color=SERIES[0], zorder=3)
    for yi, v, t in zip(y, vals, lab):
        b.annotate(t, (max(v, 1e-4), yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    for lim in res["effect_limits"].values():
        b.axvline(lim, color=INK2, ls="--", lw=0.7)
    b.set_xscale("log")
    b.set_yticks(y, [textwrap.fill(n, 30) for n in names], fontsize=8)
    b.set_xlabel("Largest Kruskal-Wallis $\\eta^2$ across bands (log scale)")
    b.set_title("(b)", loc="left")
    _save(fig, out)


# ---------------------------------------------------------------------------------------
def band_frequency_responses(size: int = 128, n_fft: int = 256, n_bins: int = 64):
    """Impulse responses of the four fixed LSD band operators (one colour channel), their
    radially averaged |H(f)| and the energy split at 0.15 and 0.06 cycles / pixel."""
    import torch
    from .lsd import LSD
    lsd = LSD(4, 9, learnable=False, channels=1).double()
    x = torch.zeros(1, 1, size, size, dtype=torch.float64)
    x[0, 0, size // 2, size // 2] = 1.0
    with torch.no_grad():
        h = lsd(x)[0, :, 0].numpy()                     # (4, size, size)
        recon = float(np.abs(h.sum(0) - x[0, 0].numpy()).max())
    f = np.fft.fftshift(np.fft.fftfreq(n_fft))
    fy, fx = np.meshgrid(f, f, indexing="ij")
    rad = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, n_bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    resp, split = [], []
    for b in range(4):
        H = np.abs(np.fft.fftshift(np.fft.fft2(h[b], s=(n_fft, n_fft))))
        resp.append([H[(rad >= lo) & (rad < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
        e = H ** 2
        split.append({"energy_above_0.15": float(e[rad > 0.15].sum() / e.sum()),
                      "energy_below_0.06": float(e[rad < 0.06].sum() / e.sum())})
    return centres, np.array(resp), split, recon


def fig4(out, images=(), labels=(), size: int = 128):
    plt = _plt()
    import torch
    from .data import load_rgb
    from .lsd import LSD
    fr, resp, split, recon = band_frequency_responses(size)
    n = len(images)
    fig = plt.figure(figsize=(12, max(3.2, 2.0 * n)))
    gs = fig.add_gridspec(max(n, 1), 7, width_ratios=[1, 1, 1, 1, 1, 0.25, 2.6])
    lsd = LSD(4, 9, learnable=False)
    for i, path in enumerate(images):
        x = torch.from_numpy(load_rgb(path, size).transpose(2, 0, 1) / 127.5 - 1).float()[None]
        with torch.no_grad():
            bands = lsd(x)[0].mean(1).numpy()           # averaged over colour channels
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow((x[0].permute(1, 2, 0).numpy() + 1) / 2)
        ax.set_ylabel(labels[i] if i < len(labels) else "", fontsize=9)
        for b in range(4):
            axb = fig.add_subplot(gs[i, b + 1])
            v = np.abs(bands[b]).max() + 1e-9
            axb.imshow(bands[b], cmap="gray", vmin=-v if b < 3 else None, vmax=v if b < 3 else None)
            if i == 0:
                axb.set_title(("Band 1 (finest)", "Band 2", "Band 3", "Band 4 (coarsest)")[b], fontsize=8)
        if i == 0:
            ax.set_title(f"Input ({size} px)", fontsize=8)
        for a in fig.axes[-5:]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    ax = fig.add_subplot(gs[:, 6])
    names = ("Band 1 (finest)", "Band 2", "Band 3", "Band 4 (coarsest)")
    for b in range(4):
        ax.plot(fr, resp[b], lw=2, color=SERIES[b], label=names[b])
    ax.set_xlabel("Spatial frequency (cycles/pixel)")
    ax.set_ylabel("Radially averaged |H(f)|")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    ax.set_title("Band frequency responses", fontsize=9)
    _save(fig, out)
    return {"split": split, "max_reconstruction_error": recon}


# ---------------------------------------------------------------------------------------
def fig5(rank_json, out):
    """rank_json: {"models": [...], "diseases": [...], "metric_names": [...], "scores": [[per model] per
    disease], optional "intervals": [[[lo, hi] per model] per disease]}."""
    plt = _plt()
    from .stats import friedman_nemenyi
    spec = json.loads(Path(rank_json).read_text())
    models, diseases, scores = spec["models"], spec["diseases"], np.array(spec["scores"], float)
    fr = friedman_nemenyi(scores, models)
    avg = fr["average_rank"]
    order = sorted(models, key=lambda m: avg[m])
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(2, len(diseases), height_ratios=[2.2, 1], hspace=0.6)
    for j, dz in enumerate(diseases):
        ax = fig.add_subplot(gs[0, j])
        y = np.arange(len(order))[::-1]
        vals = [scores[j, models.index(m)] for m in order]
        ranks = np.array(fr["per_task_ranks"][j])
        ax.scatter(vals, y, s=40, color=DISEASE_COLOUR.get(dz, SERIES[0]), zorder=3)
        if "intervals" in spec:
            for yi, m in zip(y, order):
                lo, hi = spec["intervals"][j][models.index(m)]
                if lo is not None:
                    ax.plot([lo, hi], [yi, yi], color=INK2, lw=1.2, zorder=2)
        for yi, m, v in zip(y, order, vals):
            ax.annotate(f"{v:.3f} ({int(ranks[models.index(m)])})", (v, yi), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_yticks(y, order if j == 0 else [""] * len(order))
        ax.set_title(f"{dz} · {spec.get('metric_names', ['QWK'] * len(diseases))[j]}", fontsize=9)
    cd = fig.add_subplot(gs[1, :])
    cd.set_xlim(0.5, len(models) + 0.5)
    cd.set_ylim(0, 1)
    cd.grid(False)
    cd.set_yticks([])
    cd.spines["left"].set_visible(False)
    cd.set_xlabel("Average rank over the diseases (1 = best)")
    cd.plot([1, 1 + fr["nemenyi_cd"]], [0.9, 0.9], color=INK, lw=2)
    cd.text(1 + fr["nemenyi_cd"] / 2, 0.93, f"CD = {fr['nemenyi_cd']:.2f}", ha="center", fontsize=8)
    for i, m in enumerate(order):
        cd.plot([avg[m]], [0.6], "o", color=SERIES[0], ms=5)
        cd.annotate(f"{m} {avg[m]:.2f}", (avg[m], 0.6), xytext=(0, -14 - 9 * (i % 3)), textcoords="offset points",
                    ha="center", fontsize=7.5)
    groups = [(a, b) for a in order for b in order if avg[b] > avg[a] and avg[b] - avg[a] <= fr["nemenyi_cd"]]
    if groups:
        lo = min(avg[a] for a, _ in groups)
        hi = max(avg[b] for _, b in groups)
        cd.plot([lo, hi], [0.7, 0.7], color=INK, lw=4, alpha=0.6)
    cd.set_title(f"Friedman $\\chi^2$({fr['friedman_df']}) = {fr['friedman_chi2']:.2f}, p = {fr['friedman_p']:.3f}; "
                 f"Iman-Davenport F({fr['iman_davenport_df'][0]}, {fr['iman_davenport_df'][1]}) = "
                 f"{fr['iman_davenport_F']:.2f}, p = {fr['iman_davenport_p']:.3f}", fontsize=8)
    _save(fig, out)
    return fr


# ---------------------------------------------------------------------------------------
def fig6(summary_json, out, arms=None, metric="qwk"):
    plt = _plt()
    table = json.loads(Path(summary_json).read_text())["table"]
    arms = arms or list(table)
    diseases = [d for d in ("DR", "Glaucoma", "AMD") if any(d in table[a] for a in arms)]
    fig, axes = plt.subplots(1, len(diseases), figsize=(3.6 * len(diseases), 0.45 * len(arms) + 1.2), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(arms))[::-1]
    for ax, d in zip(axes, diseases):
        for yi, a in zip(y, arms):
            m = table[a].get(d, {}).get(metric)
            if not m:
                continue
            ax.plot(m["ci"], [yi, yi], color=INK2, lw=1.4)
            ax.plot([m["mean"]], [yi], "o", color=DISEASE_COLOUR[d], ms=6)
            ax.annotate(f"{m['mean']:.3f}", (m["mean"], yi), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.5)
        ax.set_title(d, fontsize=9)
        ax.set_xlabel(f"{metric.upper()} (mean, 95% CI)")
    axes[0].set_yticks(y, arms)
    _save(fig, out)


# ---------------------------------------------------------------------------------------
def fig7(samples_npz, out, title="", bins: int = 5):
    plt = _plt()
    from .metrics import aurc, reliability_bins, risk_coverage
    z = np.load(samples_npz)
    y = z["y"]
    heads = [("det", "Deterministic (1 pass)"), ("mc", "MC dropout (30 head passes)"), ("sngp", "SNGP-style (1 pass)"),
             ("temp", "Temperature-scaled")]
    heads = [(k, n) for k, n in heads if f"{k}_probs" in z.files]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    a.plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.8)
    for i, (k, name) in enumerate(heads):
        p = z[f"{k}_probs"]
        pts = reliability_bins(y, p, bins, 2)
        if pts:
            c, acc, n = zip(*pts)
            a.plot(c, acc, "-o", color=SERIES[i], lw=2, ms=5, label=name)
            for ci, ai, ni in zip(c, acc, n):
                a.annotate(str(ni), (ci, ai), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
        unc = z[f"{k}_native"] if f"{k}_native" in z.files else z[f"{k}_unc"]
        cov, risk = risk_coverage(y, p, unc)
        b.plot(cov, risk, color=SERIES[i], lw=2, label=f"{name.split(' (')[0]}: AURC {aurc(y, p, unc):.3f}")
    b.axvline(0.8, color=INK2, ls=":", lw=0.8)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy")
    b.set(xlim=(0, 1), xlabel="Coverage (fraction of cases kept)", ylabel="Error rate of kept cases")
    a.legend(fontsize=7.5, loc="upper left")
    b.legend(fontsize=7.5)
    a.set_title(f"(a) {title}", loc="left", fontsize=9)
    b.set_title("(b)", loc="left", fontsize=9)
    _save(fig, out)


# ---------------------------------------------------------------------------------------
def fig8(points_json, out):
    """points_json: [{"model", "disease", "accuracy", "gflops", "params_M", "label" (optional)}]."""
    plt = _plt()
    pts = json.loads(Path(points_json).read_text())
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for p in pts:
        hollow = "control" in p["model"].lower()
        ax.scatter(p["gflops"], p["accuracy"], s=8 * p["params_M"], alpha=0.75,
                   facecolor="none" if hollow else DISEASE_COLOUR[p["disease"]],
                   edgecolor=INK if "spectraret" in p["model"].lower() else DISEASE_COLOUR[p["disease"]], linewidth=1.4)
        if p.get("label", True):
            ax.annotate(p["model"], (p["gflops"], p["accuracy"]), xytext=(6, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs per image (log scale)")
    ax.set_ylabel("Accuracy, graded cohort")
    for d, c in DISEASE_COLOUR.items():
        ax.scatter([], [], s=40, color=c, label=d)
    for size in (5, 50):
        ax.scatter([], [], s=8 * size, facecolor="none", edgecolor=INK2, label=f"{size} M parameters")
    ax.scatter([], [], s=40, facecolor="none", edgecolor=SERIES[2], linewidth=1.4, label="raw-image control (open)")
    ax.scatter([], [], s=40, facecolor=GRID, edgecolor=INK, linewidth=1.4, label="SpectraRet (dark outline)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), labelspacing=1.2)
    _save(fig, out)


def main(args):
    if args.fig == "2":
        fig2(args.input, args.out)
    elif args.fig == "4":
        info = fig4(args.out, args.images or (), args.labels or ())
        print(json.dumps(info, indent=1))
    elif args.fig == "5":
        fig5(args.input, args.out)
    elif args.fig == "6":
        fig6(args.input, args.out, args.arms)
    elif args.fig == "7":
        fig7(args.input, args.out, args.title or "")
    elif args.fig == "8":
        fig8(args.input, args.out)
