"""Temperature scaling (Guo et al., ICML 2017): p = sigmoid(z / T), T fitted
on val-B by minimising the negative log-likelihood."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def nll_logits(z, y) -> float:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature(z, y, lo: float = 0.05, hi: float = 20.0) -> float:
    z = np.asarray(z, dtype=np.float64)
    r = minimize_scalar(lambda lt: nll_logits(z / np.exp(lt), y),
                        bounds=(np.log(lo), np.log(hi)), method="bounded",
                        options={"xatol": 1e-4})
    return float(np.exp(r.x))
