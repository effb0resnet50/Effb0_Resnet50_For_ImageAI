"""Statistical tests used to decide whether a fusion really helps.

* exact McNemar test (binomial on the discordant pairs) [McNemar 1947;
  Dietterich 1998]
* Holm step-down correction [Holm 1979]
* DeLong test for two correlated AUCs, fast mid-rank form [DeLong et al.
  1988; Sun & Xu 2014]
* stratified bootstrap CI of the BA / AUC difference, averaged over seeds
* diversity of a pair: Yule's Q, disagreement, oracle accuracy
  [Kuncheva & Whitaker 2003]
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, norm, rankdata

from .metrics import balanced_accuracy, fast_auc


def mcnemar_exact(correct_a, correct_b) -> dict:
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n10 = int((a & ~b).sum())   # only A right
    n01 = int((~a & b).sum())   # only B right
    n = n10 + n01
    p = 1.0 if n == 0 else float(binomtest(min(n10, n01), n, 0.5).pvalue)
    return {"b_only_a": n10, "c_only_b": n01, "p": p}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def delong(y, s1, s2) -> dict:
    """Paired DeLong test of AUC(s1) - AUC(s2)."""
    y = np.asarray(y).astype(bool)
    X = np.vstack([np.asarray(s1, np.float64), np.asarray(s2, np.float64)])
    pos, neg = X[:, y], X[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([rankdata(r) for r in pos])
    ty = np.vstack([rankdata(r) for r in neg])
    tz = np.vstack([rankdata(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    diff = float(aucs[0] - aucs[1])
    var = float(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    se = np.sqrt(var) if var > 0 else 0.0
    z = diff / se if se > 0 else 0.0
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": diff, "se": float(se),
            "z": float(z), "p": float(2 * norm.sf(abs(z))) if se > 0 else 1.0}


def _boot_summary(d_ba, d_auc, point_ba, point_auc, alpha, n_boot, margin=None) -> dict:
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out = {"dBA": float(point_ba), "dBA_lo": float(np.percentile(d_ba, q[0])),
           "dBA_hi": float(np.percentile(d_ba, q[1])),
           # two-sided bootstrap p value of dBA = 0 (share of resamples on the other side of 0)
           "dBA_p": float(min(1.0, 2 * min(np.mean(d_ba <= 0), np.mean(d_ba >= 0)))),
           "n_boot": n_boot}
    if d_auc is not None:
        out.update({"dAUC": float(point_auc), "dAUC_lo": float(np.percentile(d_auc, q[0])),
                    "dAUC_hi": float(np.percentile(d_auc, q[1]))})
    if margin is not None:
        # practical margin (e.g. 0.005 or 0.02 BA): is the whole interval above it?
        out.update({"margin": float(margin), "ci_lower_above_margin": bool(out["dBA_lo"] >= margin),
                    "share_above_margin": float(np.mean(d_ba >= margin))})
    return out


def bootstrap_delta_groups(y, preds_a, preds_b, scores_a=None, scores_b=None, n_boot: int = 2000,
                           seed: int = 0, alpha: float = 0.05, margin=None) -> dict:
    """Paired, class-stratified bootstrap of mean(metric over group A) minus
    mean(metric over group B); the groups may have different sizes (e.g. three
    E+R models against three seed pairs of R+R).  Every resample uses the same
    test images for both groups."""
    y = np.asarray(y).astype(bool)
    ip, ineg = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    pa = [np.asarray(p, bool) for p in preds_a]
    pb = [np.asarray(p, bool) for p in preds_b]
    use_auc = scores_a is not None and scores_b is not None
    sa = [np.asarray(s, np.float64) for s in scores_a] if use_auc else []
    sb = [np.asarray(s, np.float64) for s in scores_b] if use_auc else []
    d_ba, d_auc = np.empty(n_boot), np.empty(n_boot) if use_auc else None
    for k in range(n_boot):
        ii = np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]
        yy = y[ii]
        d_ba[k] = (np.mean([balanced_accuracy(yy, a[ii]) for a in pa])
                   - np.mean([balanced_accuracy(yy, b[ii]) for b in pb]))
        if use_auc:
            d_auc[k] = np.mean([fast_auc(yy, a[ii]) for a in sa]) - np.mean([fast_auc(yy, b[ii]) for b in sb])
    point_ba = np.mean([balanced_accuracy(y, a) for a in pa]) - np.mean([balanced_accuracy(y, b) for b in pb])
    point_auc = (np.mean([fast_auc(y, a) for a in sa]) - np.mean([fast_auc(y, b) for b in sb])) if use_auc else None
    return _boot_summary(d_ba, d_auc, point_ba, point_auc, alpha, n_boot, margin)


def bootstrap_delta(y, preds_a, preds_b, scores_a, scores_b, n_boot: int = 2000,
                    seed: int = 0, alpha: float = 0.05, margin=None) -> dict:
    """Paired, stratified (by class) bootstrap of mean_over_seeds[metric(A) - metric(B)].

    preds_*  : list (one per seed) of binary predictions on the same test set
    scores_* : list (one per seed) of continuous scores (for AUC)
    The same resampled images are used for both methods and every seed (a
    paired bootstrap), so the interval reflects the uncertainty of the test
    set, and the seed average reflects training noise.  dBA_p is the two-sided
    bootstrap p value of dBA = 0; with a margin, ci_lower_above_margin tells
    whether the whole interval lies above that practical margin.
    """
    y = np.asarray(y).astype(bool)
    ip, ineg = np.flatnonzero(y), np.flatnonzero(~y)
    rng = np.random.default_rng(seed)
    pa = [np.asarray(p, bool) for p in preds_a]
    pb = [np.asarray(p, bool) for p in preds_b]
    sa = [np.asarray(s, np.float64) for s in scores_a]
    sb = [np.asarray(s, np.float64) for s in scores_b]
    d_ba, d_auc = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        ii = np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]
        yy = y[ii]
        d_ba[k] = np.mean([balanced_accuracy(yy, a[ii]) - balanced_accuracy(yy, b[ii])
                           for a, b in zip(pa, pb)])
        d_auc[k] = np.mean([fast_auc(yy, a[ii]) - fast_auc(yy, b[ii]) for a, b in zip(sa, sb)])
    point_ba = np.mean([balanced_accuracy(y, a) - balanced_accuracy(y, b) for a, b in zip(pa, pb)])
    point_auc = np.mean([fast_auc(y, a) - fast_auc(y, b) for a, b in zip(sa, sb)])
    return _boot_summary(d_ba, d_auc, point_ba, point_auc, alpha, n_boot, margin)


def pair_diversity(correct_a, correct_b) -> dict:
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n11, n00 = int((a & b).sum()), int((~a & ~b).sum())
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    N = max(1, len(a))
    den = n11 * n00 + n01 * n10
    q = (n11 * n00 - n01 * n10) / den if den else float("nan")
    acc_best = max(a.mean(), b.mean()) if len(a) else float("nan")
    return {"N11": n11, "N00": n00, "N10": n10, "N01": n01, "Q": float(q),
            "disagreement": (n01 + n10) / N, "oracle": 1 - n00 / N,
            "oracle_gain": (1 - n00 / N) - acc_best}
