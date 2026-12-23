"""Fusion rules K1-K6 for one (EfficientNet-B0, ResNet-50) pair.

Notation (paper Section 4): z_E, z_R raw logits; T_E, T_R temperatures fitted
on val-B; z~ = z / T; p = sigmoid(z~).

K1  p = (p_E + p_R) / 2
K2  p = w p_E + (1 - w) p_R,          w on a 0.05 grid, min NLL on val-B
K3  p = sigmoid(b0 + b1 z~_E + b2 z~_R) logistic stacking fitted on val-B
K4  MLP on [f_E ; f_R] (1280 + 2048 frozen features), trained on train
K5  end-to-end network with auxiliary heads (see models.FusionNetK5)
K6  z = a [alpha(q) z~_E + (1 - alpha(q)) z~_R] + b,
    alpha(q) = sigmoid(v^T phi(q) + c),  a > 0,  fitted on val-B
    phi(q) = standardised (JPEG quality, mean luma / chroma quantiser), all
    read from the quantization tables of the JPEG header.
    The bracket is a convex combination of the two calibrated logits and
    a z + b is one increasing map shared by every image, so the gate cannot add
    a compression score of its own; it only shifts trust between the networks.
    Choosing the network can still borrow a correlation between compression
    level and label, which bias_check measures (phi-only AUC).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .calibrate import fit_temperature, nll_logits
from .metrics import fast_auc, logit, sigmoid

METHODS = ["K1", "K2", "K3", "K4", "K5", "K6"]
# controls reported beside the methods, outside the Holm family and the K* choice:
# K6c = K6 with a constant gate (v = 0), same calibration, scale, bias and threshold rule
CONTROLS = ["K6c"]


# ------------------------------------------------------------------ K2
def fit_k2(pe, pr, y, step: float = 0.05) -> float:
    ws = np.round(np.arange(0, 1 + 1e-9, step), 4)
    y = np.asarray(y, np.float64)
    nll = [np.mean(-(y * np.log(np.clip(w * pe + (1 - w) * pr, 1e-7, 1))
                     + (1 - y) * np.log(np.clip(1 - (w * pe + (1 - w) * pr), 1e-7, 1))))
           for w in ws]
    return float(ws[int(np.argmin(nll))])


# ------------------------------------------------------------------ K3
def fit_k3(ze, zr, y):
    m = LogisticRegression(C=1.0, max_iter=1000)
    m.fit(np.c_[ze, zr], np.asarray(y).astype(int))
    return m


def k3_logit(m, ze, zr):
    return m.decision_function(np.c_[ze, zr])


# ------------------------------------------------------------------ K6
def _softplus(x):
    return np.logaddexp(0.0, x)


def _k6_unpack(theta, d):
    return theta[0], theta[1], theta[2:2 + d], theta[2 + d]


def k6_logit(theta, ze, zr, phi):
    d = phi.shape[1]
    a_raw, b, v, c = _k6_unpack(theta, d)
    alpha = sigmoid(phi @ v + c)
    return _softplus(a_raw) * (alpha * ze + (1 - alpha) * zr) + b, alpha


def _k6_loss_grad(theta, ze, zr, phi, y, l2, fix_v=False):
    d = phi.shape[1]
    a_raw, b, v, c = _k6_unpack(theta, d)
    if fix_v:
        v = np.zeros(d)
    u = phi @ v + c
    alpha = sigmoid(u)
    s = _softplus(a_raw)
    mix = zr + alpha * (ze - zr)
    z = s * mix + b
    N = len(y)
    loss = np.mean(np.logaddexp(0.0, z) - y * z) + l2 * float(v @ v)
    g = (sigmoid(z) - y) / N
    du = g * s * (ze - zr) * alpha * (1 - alpha)
    grad = np.empty_like(theta)
    grad[0] = np.sum(g * mix) * sigmoid(a_raw)
    grad[1] = np.sum(g)
    grad[2:2 + d] = 0.0 if fix_v else phi.T @ du + 2 * l2 * v
    grad[2 + d] = np.sum(du)
    return loss, grad


def fit_k6(ze, zr, phi, y, l2: float = 1e-3, fix_v: bool = False):
    """Returns (theta, nll).  Several starting points guard against the
    shallow local minima that a sigmoid gate can create."""
    y = np.asarray(y, np.float64)
    d = phi.shape[1]
    best = None
    for c0 in (-2.0, 0.0, 2.0):
        th0 = np.r_[np.log(np.e - 1.0), 0.0, np.zeros(d), c0]
        r = minimize(_k6_loss_grad, th0, args=(ze, zr, phi, y, l2, fix_v), jac=True,
                     method="L-BFGS-B", options={"maxiter": 500})
        if best is None or r.fun < best.fun:
            best = r
    th = best.x.copy()
    if fix_v:
        th[2:2 + d] = 0.0
    z, _ = k6_logit(th, ze, zr, phi)
    return th, nll_logits(z, y)


def k6_gate_lrt(ze, zr, phi, y, l2: float = 0.0) -> dict:
    """Likelihood-ratio test on val-B: does the compression gate (v != 0) fit
    better than a constant mixing weight?  chi2 with d = len(phi) dof."""
    _, nll_full = fit_k6(ze, zr, phi, y, l2=l2)
    _, nll_const = fit_k6(ze, zr, phi, y, l2=l2, fix_v=True)
    stat = max(0.0, 2 * len(y) * (nll_const - nll_full))
    return {"lrt_stat": float(stat), "df": int(phi.shape[1]),
            "p": float(chi2.sf(stat, phi.shape[1]))}


# ------------------------------------------------------------------ K4
def train_k4(F_tr, y_tr, F_va, y_va, F_eval: dict, cfg, seed: int = 0):
    """MLP on frozen concatenated features.  Trained on the train split,
    early-stopped on val-A AUC.  Returns {split: logits} for F_eval."""
    import torch
    import torch.nn as nn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    mu = F_tr.astype(np.float64).mean(0)
    sd = F_tr.astype(np.float64).std(0) + 1e-6

    def T(F):
        return torch.tensor(((F.astype(np.float64) - mu) / sd).astype(np.float32))

    Xtr, Xva = T(F_tr), T(F_va)
    ytr = torch.tensor(np.asarray(y_tr, np.float32))
    net = nn.Sequential(nn.Linear(F_tr.shape[1], cfg.k4_hidden), nn.ReLU(),
                        nn.Dropout(cfg.k4_dropout), nn.Linear(cfg.k4_hidden, 1)).to(dev)
    pos = float(ytr.sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ytr) - pos) / max(1.0, pos), device=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.k4_lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = -1.0, None, 0, []

    def run(X):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 4096].to(dev)).squeeze(1).cpu()
                              for i in range(0, len(X), 4096)]).numpy().astype(np.float64)

    for ep in range(cfg.k4_epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]
            loss = crit(net(Xtr[j].to(dev)).squeeze(1), ytr[j].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = fast_auc(y_va, run(Xva))
        hist.append(float(auc))
        if auc > best + 1e-6:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.k4_patience:
                break
    net.load_state_dict(best_state)
    return {k: run(T(F)) for k, F in F_eval.items()}, {"valA_auc": best, "history": hist}


# ------------------------------------------------------------------ all rules
def standardise_phi(phi_fit, *others, return_stats: bool = False):
    mu = np.nanmean(phi_fit, 0)
    sd = np.nanstd(phi_fit, 0) + 1e-9
    out = [np.nan_to_num((p - mu) / sd) for p in (phi_fit, *others)]
    return (out, mu, sd) if return_stats else out


def apply_fusion(params: dict, zE, zR, phi_raw, k4_logit=None, k5_logit=None) -> dict:
    """Apply rules fitted on val-B (P1) to new images (protocol P3)."""
    ze, zr = zE / params["T_E"], zR / params["T_R"]
    pE, pR = sigmoid(ze), sigmoid(zr)
    out = {"E": pE, "R": pR, "K1": 0.5 * (pE + pR),
           "K2": params["K2_w"] * pE + (1 - params["K2_w"]) * pR}
    b0, b1, b2 = params["K3_coef"]
    out["K3"] = sigmoid(b0 + b1 * ze + b2 * zr)
    if k4_logit is not None and "T_K4" in params:
        out["K4"] = sigmoid(k4_logit / params["T_K4"])
    if k5_logit is not None and "T_K5" in params:
        out["K5"] = sigmoid(k5_logit / params["T_K5"])
    phi = np.nan_to_num((phi_raw - np.asarray(params["phi_mu"])) / np.asarray(params["phi_sd"]))
    out["K6"] = sigmoid(k6_logit(np.asarray(params["K6_theta"]), ze, zr, phi)[0])
    if "K6c_theta" in params:
        out["K6c"] = sigmoid(k6_logit(np.asarray(params["K6c_theta"]), ze, zr, phi)[0])
    return out


def fuse_pair(S: dict, cfg, k4_logits: dict | None = None, k5_logits: dict | None = None,
              seed: int = 0) -> dict:
    """S[split] = {'y', 'zE', 'zR', 'phi'} for splits valA, valB, test.

    Returns probabilities {method: {split: p}}, fitted parameters and the
    val-B out-of-fold AUCs used to select the best fusion before testing."""
    vb = S["valB"]
    TE, TR = fit_temperature(vb["zE"], vb["y"]), fit_temperature(vb["zR"], vb["y"])
    (phi_b, phi_a, phi_t), phi_mu, phi_sd = standardise_phi(
        vb["phi"], S["valA"]["phi"], S["test"]["phi"], return_stats=True)
    phis = {"valB": phi_b, "valA": phi_a, "test": phi_t}
    zE = {s: S[s]["zE"] / TE for s in S}
    zR = {s: S[s]["zR"] / TR for s in S}
    pE = {s: sigmoid(zE[s]) for s in S}
    pR = {s: sigmoid(zR[s]) for s in S}
    y = vb["y"]

    out = {"E": pE, "R": pR}
    params = {"T_E": TE, "T_R": TR, "phi_mu": phi_mu.tolist(), "phi_sd": phi_sd.tolist()}
    out["K1"] = {s: 0.5 * (pE[s] + pR[s]) for s in S}
    w = fit_k2(pE["valB"], pR["valB"], y)
    params["K2_w"] = w
    out["K2"] = {s: w * pE[s] + (1 - w) * pR[s] for s in S}
    m3 = fit_k3(zE["valB"], zR["valB"], y)
    params["K3_coef"] = [float(m3.intercept_[0]), *map(float, m3.coef_[0])]
    out["K3"] = {s: sigmoid(k3_logit(m3, zE[s], zR[s])) for s in S}
    if k4_logits is not None:
        T4 = fit_temperature(k4_logits["valB"], y)
        params["T_K4"] = T4
        out["K4"] = {s: sigmoid(k4_logits[s] / T4) for s in S}
    if k5_logits is not None:
        T5 = fit_temperature(k5_logits["valB"], y)
        params["T_K5"] = T5
        out["K5"] = {s: sigmoid(k5_logits[s] / T5) for s in S}
    th, nll6 = fit_k6(zE["valB"], zR["valB"], phi_b, y, l2=cfg.k6_l2)
    params["K6_theta"] = th.tolist()
    params["K6_valB_nll"] = nll6
    params["K6_lrt"] = k6_gate_lrt(zE["valB"], zR["valB"], phi_b, y)
    out["K6"], alphas = {}, {}
    for s in S:
        z6, alphas[s] = k6_logit(th, zE[s], zR[s], phis[s])
        out["K6"][s] = sigmoid(z6)
    params["K6_alpha"] = {s: alphas[s] for s in S}
    # K6c: the same model with v = 0 (one mixing weight for every image), fitted on val-B
    thc, nllc = fit_k6(zE["valB"], zR["valB"], phi_b, y, l2=cfg.k6_l2, fix_v=True)
    params["K6c_theta"] = thc.tolist()
    params["K6c_valB_nll"] = nllc
    out["K6c"] = {s: sigmoid(k6_logit(thc, zE[s], zR[s], phis[s])[0]) for s in S}

    # -------- val-B AUC for model selection (out-of-fold where fitted on val-B)
    sel = {"E": fast_auc(y, pE["valB"]), "R": fast_auc(y, pR["valB"])}
    for k in ("K4", "K5"):
        if k in out:
            sel[k] = fast_auc(y, out[k]["valB"])
    oof = {k: np.zeros(len(y)) for k in ("K1", "K2", "K3", "K6")}
    n_min = int(min(y.sum(), len(y) - y.sum()))
    skf = StratifiedKFold(n_splits=max(2, min(cfg.oof_folds, n_min)), shuffle=True, random_state=seed)
    rawE, rawR = vb["zE"], vb["zR"]
    for tr, te in skf.split(rawE, y.astype(int)):
        te_, tr_ = fit_temperature(rawE[tr], y[tr]), fit_temperature(rawR[tr], y[tr])
        ze_tr, zr_tr, ze_te, zr_te = rawE[tr] / te_, rawR[tr] / tr_, rawE[te] / te_, rawR[te] / tr_
        oof["K1"][te] = 0.5 * (sigmoid(ze_te) + sigmoid(zr_te))
        ww = fit_k2(sigmoid(ze_tr), sigmoid(zr_tr), y[tr])
        oof["K2"][te] = ww * sigmoid(ze_te) + (1 - ww) * sigmoid(zr_te)
        mm = fit_k3(ze_tr, zr_tr, y[tr])
        oof["K3"][te] = k3_logit(mm, ze_te, zr_te)
        ph_tr, ph_te = standardise_phi(vb["phi"][tr], vb["phi"][te])
        tt, _ = fit_k6(ze_tr, zr_tr, ph_tr, y[tr], l2=cfg.k6_l2)
        oof["K6"][te] = k6_logit(tt, ze_te, zr_te, ph_te)[0]
    for k, v in oof.items():
        sel[k] = fast_auc(y, v)
    return {"prob": out, "params": params, "sel_auc": sel}
