"""Evaluation metrics.  Label 1 = AI-generated (positive), 0 = real."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def sigmoid(z):
    return expit(np.asarray(z, dtype=np.float64))


def logit(p, eps: float = 1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def fast_auc(y, s) -> float:
    """ROC AUC via mid-ranks (equals sklearn.metrics.roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    if m == 0 or n == 0:
        return float("nan")
    r = rankdata(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - m * (m + 1) / 2.0) / (m * n))


def balanced_accuracy(y, yhat) -> float:
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(yhat).astype(bool)
    parts = []
    if y.any():
        parts.append(yhat[y].mean())
    if (~y).any():
        parts.append((~yhat[~y]).mean())
    return float(np.mean(parts)) if parts else float("nan")


def best_threshold(y, p) -> tuple[float, float]:
    """Threshold on p that maximises balanced accuracy (chosen on val-B)."""
    y = np.asarray(y).astype(np.float64)
    p = np.asarray(p, dtype=np.float64)
    P, N = y.sum(), len(y) - y.sum()
    if P == 0 or N == 0:
        return 0.5, float("nan")
    o = np.argsort(-p, kind="mergesort")
    ps, ys = p[o], y[o]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    ba = 0.5 * (tp / P + 1 - fp / N)
    last_of_tie = np.r_[ps[1:] != ps[:-1], True]
    ba = np.where(last_of_tie, ba, -np.inf)
    k = int(np.argmax(ba))
    best = float(ba[k])
    if best < 0.5:                       # predicting "real" for everything
        return float(ps[0] + 1e-12), 0.5
    thr = 0.5 * (ps[k] + ps[k + 1]) if k + 1 < len(ps) else ps[k] - 1e-12
    return float(thr), best


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error of the AI-class probability (equal-width bins)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def all_metrics(y, p, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    yhat = p > thr
    yb = y.astype(bool)
    tp = int((yhat & yb).sum())
    fp = int((yhat & ~yb).sum())
    fn = int((~yhat & yb).sum())
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "BA": balanced_accuracy(y, yhat),
        "BA05": balanced_accuracy(y, p > 0.5),
        "AUC": fast_auc(y, p),
        "TPR": float(yhat[yb].mean()) if yb.any() else float("nan"),
        "TNR": float((~yhat[~yb]).mean()) if (~yb).any() else float("nan"),
        "ACC": float((yhat == yb).mean()),
        "F1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "ECE": ece(y, p),
        "NLL": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
        "Brier": float(np.mean((p - y) ** 2)),
        "thr": float(thr),
        "n": int(len(y)), "n_pos": int(yb.sum()),
    }
