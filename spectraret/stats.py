"""Sec. 6.2-6.3 - statistics of the fold x seed runs, the phase-gate rule and model ranking.

No torch needed (numpy, scipy).

    bootstrap_ci          95% percentile-bootstrap interval of the mean (5,000 resamples;
                          Efron & Tibshirani, 1993), over runs
    image_bootstrap       the same over images, for any metric of pooled predictions
    paired_comparison     paired differences over runs sharing (fold, seed), two-sided
                          Wilcoxon signed-rank test (Wilcoxon, 1945)
    holm                  Holm (1979) step-down adjustment
    friedman_nemenyi      Friedman test, Iman-Davenport F, average ranks and the Nemenyi
                          critical difference (Demsar, 2006)
    gate_verdict          KEEP / STOP / MARGINAL per disease and the component decision,
                          with the pragmatic tie-break of Sec. 6.3

Runs are not independent (folds share images), so intervals are optimistic and p-values
approximate and descriptive (Sec. 6.2).
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# Nemenyi two-tailed q_alpha at alpha = 0.05 for k = 2..10 models (Demsar, 2006, Table 5a)
Q_ALPHA_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def bootstrap_ci(values, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """(mean, low, high) - percentile bootstrap of the mean."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def image_bootstrap(fn, *arrays, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """(value, low, high) of fn(*arrays) with images resampled with replacement. Describes
    variation over cases, not over retraining (Sec. 6.5)."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    point = float(fn(*arrays))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if np.isfinite(v):
            boots.append(v)
    if not boots:
        return point, float("nan"), float("nan")
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def paired_comparison(a: dict, b: dict, n_boot: int = 5000, seed: int = 0):
    """a, b: {(fold, seed): value}. Paired differences a - b over the shared runs."""
    from scipy.stats import wilcoxon
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], float)
    mean, lo, hi = bootstrap_ci(d, n_boot, seed=seed)
    res = {"n_pairs": len(keys), "mean_diff": mean, "ci": [lo, hi], "n_a_ahead": int((d > 0).sum())}
    if len(keys) >= 1 and np.any(d != 0):
        res["wilcoxon_p"] = float(wilcoxon(d, alternative="two-sided").pvalue)
    else:
        res["wilcoxon_p"] = float("nan")
    return res


def friedman_nemenyi(scores, models, higher_better: bool = True, alpha: float = 0.05):
    """scores: (n_tasks, n_models). Friedman chi^2, Iman-Davenport F, average ranks and the
    Nemenyi critical difference. With six models and three tasks CD = 4.35 (Sec. 6.2)."""
    from scipy.stats import f as f_dist
    from scipy.stats import friedmanchisquare, rankdata
    s = np.asarray(scores, float)
    n, k = s.shape
    ranks = np.vstack([rankdata(-row if higher_better else row) for row in s])
    avg = ranks.mean(0)
    chi2 = 12 * n / (k * (k + 1)) * (np.sum(avg ** 2) - k * (k + 1) ** 2 / 4)
    p_chi2 = float(friedmanchisquare(*s.T).pvalue) if n > 1 else float("nan")
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) - chi2 > 0 else float("inf")
    df1, df2 = k - 1, (k - 1) * (n - 1)
    p_ff = float(f_dist.sf(ff, df1, df2)) if math.isfinite(ff) and df2 > 0 else float("nan")
    if alpha != 0.05 or k not in Q_ALPHA_05:
        raise ValueError("critical values are tabulated for alpha = 0.05 and 2..10 models")
    cd = Q_ALPHA_05[k] * math.sqrt(k * (k + 1) / (6 * n))
    order = np.argsort(avg)
    return {"models": list(models), "average_rank": dict(zip(models, avg.tolist())),
            "per_task_ranks": ranks.tolist(), "friedman_chi2": float(chi2), "friedman_df": k - 1,
            "friedman_p": p_chi2, "iman_davenport_F": float(ff), "iman_davenport_df": [df1, df2],
            "iman_davenport_p": p_ff, "nemenyi_cd": float(cd),
            "largest_rank_difference": float(avg[order[-1]] - avg[order[0]]),
            "separated_pairs": [(models[i], models[j]) for i in range(k) for j in range(i + 1, k)
                                if abs(avg[i] - avg[j]) > cd]}


def disease_verdict(arm_values, baseline_mean, n_boot: int = 5000, seed: int = 0):
    """KEEP when the lower end of the arm's 95% interval clears the baseline mean, STOP when
    the upper end falls below it, MARGINAL otherwise. Ignores the baseline's uncertainty."""
    mean, lo, hi = bootstrap_ci(arm_values, n_boot, seed=seed)
    verdict = "KEEP" if lo > baseline_mean else ("STOP" if hi < baseline_mean else "MARGINAL")
    return {"mean": mean, "ci": [lo, hi], "baseline_mean": float(baseline_mean), "verdict": verdict,
            "higher": mean > baseline_mean}


def gate_verdict(arm: dict, baseline: dict, n_boot: int = 5000, seed: int = 0):
    """arm, baseline: {disease: list of run values}. Rule: a component passes when it is KEEP
    on at least two diseases. Tie-break (added after the results were seen, Sec. 6.3): drop
    when KEEP on no disease and the mean is lower on at least two; keep pragmatically when the
    mean is higher on at least two."""
    per = {d: disease_verdict(arm[d], float(np.mean(baseline[d])), n_boot, seed) for d in arm if d in baseline}
    keep = sum(v["verdict"] == "KEEP" for v in per.values())
    higher = sum(v["higher"] for v in per.values())
    lower = sum(not v["higher"] for v in per.values())
    if keep >= 2:
        decision = "PASS (KEEP on >= 2 diseases)"
    elif keep == 0 and lower >= 2:
        decision = "DROP (tie-break: KEEP on none, mean lower on >= 2)"
    elif higher >= 2:
        decision = "KEEP PRAGMATICALLY (tie-break: mean higher on >= 2)"
    else:
        decision = "NOT PASSED (rule not met)"
    return {"per_disease": per, "n_keep": keep, "decision": decision}


# ---------------------------------------------------------------------------------------
# run tables
# ---------------------------------------------------------------------------------------
def read_runs(path):
    """runs.csv written by cv.py: arm, fold, seed, disease, metric columns."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_values(rows, arm, disease, metric):
    out = {}
    for r in rows:
        if r["arm"] == arm and r["disease"] == disease and r.get(metric, "") not in ("", "nan", None):
            out[(int(r["fold"]), int(r["seed"]))] = float(r[metric])
    return out


def primary_metric(disease: str) -> str:
    """QWK for DR and glaucoma; macro-F1 (with MCC) for the categorical AMD classes."""
    return "macro_f1" if disease == "AMD" else "qwk"


def summarise(rows, reference: str, metrics=("qwk", "macro_f1", "mcc", "accuracy", "macro_auc", "ece", "brier"),
              n_boot: int = 5000, seed: int = 0):
    """Mean [95% CI] per arm, disease and metric, and paired comparisons of every other arm
    with the reference on each disease's primary metric (Holm over all those comparisons)."""
    arms = sorted({r["arm"] for r in rows})
    diseases = [d for d in ("DR", "Glaucoma", "AMD") if any(r["disease"] == d for r in rows)]
    table = defaultdict(dict)
    for a in arms:
        for d in diseases:
            table[a][d] = {}
            for m in metrics:
                v = list(run_values(rows, a, d, m).values())
                if v:
                    mean, lo, hi = bootstrap_ci(v, n_boot, seed=seed)
                    table[a][d][m] = {"mean": mean, "ci": [lo, hi], "n_runs": len(v)}
    comps = []
    for a in arms:
        if a == reference:
            continue
        for d in diseases:
            m = primary_metric(d)
            ra, rb = run_values(rows, a, d, m), run_values(rows, reference, d, m)
            if ra and rb:
                comps.append({"arm": a, "reference": reference, "disease": d, "metric": m,
                              **paired_comparison(ra, rb, n_boot, seed)})
    adj = holm([c["wilcoxon_p"] if np.isfinite(c["wilcoxon_p"]) else 1.0 for c in comps])
    for c, p in zip(comps, adj):
        c["holm_p"] = p
    gates = {}
    for a in arms:
        if a == reference:
            continue
        arm_v = {d: list(run_values(rows, a, d, primary_metric(d)).values()) for d in diseases}
        ref_v = {d: list(run_values(rows, reference, d, primary_metric(d)).values()) for d in diseases}
        arm_v = {d: v for d, v in arm_v.items() if v and ref_v[d]}
        if arm_v:
            gates[a] = gate_verdict(arm_v, ref_v, n_boot, seed)
    return {"table": table, "paired": comps, "gates": gates,
            "note": "dependent runs: intervals optimistic, p-values approximate and descriptive"}


def main(args):
    rows = read_runs(args.runs)
    res = summarise(rows, args.reference, n_boot=args.n_boot)
    if args.rank_json:
        spec = json.loads(Path(args.rank_json).read_text())
        res["ranking"] = friedman_nemenyi(spec["scores"], spec["models"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    for c in res["paired"]:
        print(f"{c['arm']:>24s} - {c['reference']:<16s} {c['disease']:8s} {c['metric']:8s} "
              f"diff {c['mean_diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] "
              f"ahead {c['n_a_ahead']}/{c['n_pairs']}  p {c['wilcoxon_p']:.3g}  Holm {c['holm_p']:.3g}")
    for a, g in res["gates"].items():
        print(f"gate {a}: " + ", ".join(f"{d} {v['verdict']}" for d, v in g["per_disease"].items())
              + f" -> {g['decision']}")
    return res
