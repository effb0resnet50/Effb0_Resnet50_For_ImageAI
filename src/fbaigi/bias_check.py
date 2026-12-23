"""Shortcut test: how well can the label be guessed from file metadata alone?

Facebook caps the width at 720 px, so an AI image generated at 512 x 512
(SD 1.5) keeps its size after upload while every real image is resized; the
JPEG quality chosen by Facebook also depends on the input image.  If a
classifier that never sees a pixel separates the classes, any CNN score must be
read with that in mind (Grommelt et al., ECCVW 2024).  The CNNs here only see
224 x 224 crops.  The K6 gate reads only the quantization tables; how much
those alone reveal about the label is reported as ``phi_only_test_auc``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import SHORT
from .metrics import balanced_accuracy, best_threshold, fast_auc

FEATURES = ["width", "height", "aspect", "filesize", "bpp", "qf", "q_luma_mean",
            "q_chroma_mean", "progressive", "subsampling"]


def _X(df: pd.DataFrame) -> np.ndarray:
    d = df.copy()
    d["aspect"] = d["width"] / d["height"]
    return d[FEATURES].astype(np.float64).values


def metadata_shortcut(parts: dict, seed: int = 0,
                      phi_features=("qf", "q_luma_mean", "q_chroma_mean")) -> dict:
    tr, vb, te = parts["train"], parts["valB"], parts["test"]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         class_weight="balanced", random_state=seed)
    clf.fit(_X(tr), tr["label"].values)
    thr, _ = best_threshold(vb["label"].values, clf.predict_proba(_X(vb))[:, 1])
    p = clf.predict_proba(_X(te))[:, 1]
    y = te["label"].values
    out = {"test_auc": fast_auc(y, p), "test_ba": balanced_accuracy(y, p > thr)}
    w720 = (te["width"] == 720).values
    if w720.any() and len(np.unique(y[w720])) == 2:
        out["test_auc_width720"] = fast_auc(y[w720], p[w720])
        out["n_width720"] = int(w720.sum())
    # single-feature separability, max(AUC, 1 - AUC)
    X = _X(te)
    single = {}
    for i, f in enumerate(FEATURES):
        a = fast_auc(y, np.nan_to_num(X[:, i], nan=-1))
        single[f] = float(max(a, 1 - a)) if not np.isnan(a) else float("nan")
    out["single_feature_auc"] = single
    # the K6 gate's inputs on their own: an upper bound on what choosing a
    # network by compression level could borrow from the label
    cols = list(phi_features)
    clf_phi = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                             class_weight="balanced", random_state=seed)
    clf_phi.fit(tr[cols].astype(np.float64).values, tr["label"].values)
    p_phi = clf_phi.predict_proba(te[cols].astype(np.float64).values)[:, 1]
    out["phi_only_test_auc"] = fast_auc(y, p_phi)
    out["phi_features"] = cols
    return out


def size_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per source: share of images exactly 720 px wide, most common size,
    median QF.  Explains where a size shortcut could come from."""
    rows = []
    for g, d in df.groupby("generator"):
        sizes = (d["width"].astype(int).astype(str) + "x" + d["height"].astype(int).astype(str))
        rows.append({"source": SHORT.get(g, g), "label": int(d["label"].iloc[0]), "n": len(d),
                     "share_w720": float((d["width"] == 720).mean()),
                     "top_size": sizes.value_counts().index[0],
                     "top_size_share": float(sizes.value_counts(normalize=True).iloc[0]),
                     "qf_median": float(d["qf"].median()), "qf_min": float(d["qf"].min()),
                     "qf_max": float(d["qf"].max()), "bpp_median": float(d["bpp"].median())})
    return pd.DataFrame(rows).sort_values(["label", "source"]).reset_index(drop=True)
