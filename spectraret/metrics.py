"""Grading and uncertainty metrics (numpy, Sec. 6.2): QWK, macro-F1, MCC, accuracy, balanced
accuracy, per-class sensitivity, one-vs-rest macro-AUC, ECE and MCE (15 bins), Brier, NLL,
AURC, risk-coverage curve, error reduction at a coverage, and the AUROC of uncertainty for
separating errors from correct predictions."""
from __future__ import annotations

import math

import numpy as np


def confusion(y, p, k):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def qwk(y, p, k):
    o = confusion(y, p, k).astype(float)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / max(o.sum(), 1)
    den = (w * e).sum()
    return float(1 - (w * o).sum() / den) if den > 0 else 0.0


def macro_f1(y, p, k):
    c = confusion(y, p, k)
    present = [i for i in range(k) if c[i].sum() + c[:, i].sum() > 0]
    f1 = [2 * c[i, i] / (c[i].sum() + c[:, i].sum()) for i in present]
    return float(np.mean(f1)) if f1 else 0.0


def mcc(y, p, k):
    c = confusion(y, p, k).astype(float)
    t, q, s = c.sum(1), c.sum(0), c.sum()
    num = np.trace(c) * s - t @ q
    den = math.sqrt(max(s * s - q @ q, 0)) * math.sqrt(max(s * s - t @ t, 0))
    return float(num / den) if den > 0 else 0.0


def balanced_accuracy(y, p, k):
    return float(np.mean(per_class_sensitivity(y, p, k)[np.bincount(np.asarray(y), minlength=k) > 0]))


def per_class_sensitivity(y, p, k):
    c = confusion(y, p, k).astype(float)
    return np.divide(np.diag(c), c.sum(1), out=np.full(k, np.nan), where=c.sum(1) > 0)


def _calibration_bins(y, probs, bins):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            yield s, (pred[s] == y[s]).mean(), conf[s].mean()


def ece(y, probs, bins: int = 15):
    """Expected calibration error over equal-width confidence bins (Guo et al., 2017)."""
    return float(sum(s.mean() * abs(acc - conf) for s, acc, conf in _calibration_bins(y, probs, bins)))


def mce(y, probs, bins: int = 15):
    """Maximum calibration error over the non-empty bins."""
    gaps = [abs(acc - conf) for _, acc, conf in _calibration_bins(y, probs, bins)]
    return float(max(gaps)) if gaps else 0.0


def reliability_bins(y, probs, bins: int = 5, min_count: int = 2):
    """(mean confidence, accuracy, count) per equal-width bin holding >= min_count images (Fig. 7a, b)."""
    return [(float(conf), float(acc), int(s.sum())) for s, acc, conf in _calibration_bins(y, probs, bins)
            if s.sum() >= min_count]


def macro_auc_ovr(y, probs):
    """One-versus-rest macro-AUC over the classes present in y (and absent from not all of y)."""
    y = np.asarray(y)
    aucs = [auroc(probs[:, c], y == c) for c in range(probs.shape[1])]
    aucs = [a for a in aucs if not math.isnan(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def brier(y, probs):
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(y, probs):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def aurc(y, probs, unc):
    order = np.argsort(unc, kind="stable")
    err = (probs.argmax(1) != y)[order].astype(float)
    return float((np.cumsum(err) / np.arange(1, len(y) + 1)).mean())


def risk_coverage(y, probs, unc):
    """Risk-coverage curve (Geifman et al., 2019): the most uncertain cases are referred first.
    Returns coverage (fraction kept) and the error rate of the kept cases (Fig. 7c, d)."""
    order = np.argsort(unc, kind="stable")
    err = (probs.argmax(1) != np.asarray(y))[order].astype(float)
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n


def error_reduction_at_coverage(y, probs, unc, coverage: float = 0.8):
    """Relative error reduction when the (1 - coverage) most uncertain cases are referred:
    1 - error(kept) / error(all) (Table 14, 80% coverage)."""
    y = np.asarray(y)
    err = probs.argmax(1) != y
    keep = np.argsort(unc, kind="stable")[:max(1, int(round(coverage * len(y))))]
    base = err.mean()
    return float(1 - err[keep].mean() / base) if base > 0 else 0.0


def referred_fraction_of_errors(y, probs, unc, cls: int, coverage: float = 0.8):
    """Fraction of the misclassified images of class `cls` that fall in the referred
    (1 - coverage) most uncertain cases; random referral gives 1 - coverage (Sec. 7.3)."""
    y = np.asarray(y)
    wrong = (probs.argmax(1) != y) & (y == cls)
    if not wrong.any():
        return float("nan")
    referred = np.zeros(len(y), bool)
    referred[np.argsort(unc, kind="stable")[max(1, int(round(coverage * len(y)))):]] = True
    return float(referred[wrong].mean())


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def entropy(probs):
    p = np.clip(np.asarray(probs, float), 1e-12, 1)
    return -(p * np.log(p)).sum(1)


def uncertainty_metrics(y, probs, k, native=None):
    """Table 6 criteria. `native` is the head's own uncertainty score (Table 13: 1 - max p for
    the deterministic head, predictive variance for MC dropout, entropy for SNGP-style);
    the common scores 1 - max p and entropy are always reported as well."""
    y, probs = np.asarray(y), np.asarray(probs, float)
    pred = probs.argmax(1)
    u_max = 1 - probs.max(1)
    u_ent = entropy(probs)
    err = pred != y
    res = {"accuracy": float((pred == y).mean()), "qwk": qwk(y, pred, k), "macro_f1": macro_f1(y, pred, k),
           "mcc": mcc(y, pred, k), "ece": ece(y, probs), "mce": mce(y, probs),
           "brier": brier(y, probs), "nll": nll(y, probs),
           "aurc_1-maxp": aurc(y, probs, u_max), "aurc_entropy": aurc(y, probs, u_ent),
           "err_auroc_1-maxp": auroc(u_max, err), "err_auroc_entropy": auroc(u_ent, err),
           "err_reduction_80_1-maxp": error_reduction_at_coverage(y, probs, u_max, 0.8)}
    if native is not None:
        res["aurc_native"] = aurc(y, probs, native)
        res["err_auroc_native"] = auroc(native, err)
        res["err_reduction_80_native"] = error_reduction_at_coverage(y, probs, native, 0.8)
    return res


def grading_report(y, probs, k):
    """Every grading metric of Tables 9 and 10 plus balanced accuracy and per-class
    sensitivity (Sec. 6.2) for one disease."""
    y, probs = np.asarray(y), np.asarray(probs, float)
    pred = probs.argmax(1)
    return {"n": int(len(y)), "qwk": qwk(y, pred, k), "macro_f1": macro_f1(y, pred, k), "mcc": mcc(y, pred, k),
            "accuracy": float((pred == y).mean()), "balanced_accuracy": balanced_accuracy(y, pred, k),
            "per_class_sensitivity": [None if math.isnan(v) else float(v) for v in per_class_sensitivity(y, pred, k)],
            "macro_auc": macro_auc_ovr(y, probs), "ece": ece(y, probs), "mce": mce(y, probs),
            "brier": brier(y, probs), "nll": nll(y, probs)}
