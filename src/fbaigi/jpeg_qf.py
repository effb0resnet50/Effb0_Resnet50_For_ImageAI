"""JPEG quality-factor (QF) estimation from the quantization tables in the file
header.  No pixel is decoded, so the estimate costs microseconds per image.

The IJG/libjpeg convention scales the Annex K tables of the JPEG standard
(Wallace, 1992) by
    S = floor(5000 / Q)     if Q < 50
    S = 200 - 2 Q           otherwise
    T_i = clip(floor((S * B_i + 50) / 100), 1, 255)   (integer arithmetic).
We return the Q in 1..100 whose scaled tables are closest (mean absolute
error) to the tables stored in the file.  Encoders that do not use IJG tables
(possibly Facebook's) get the nearest IJG-equivalent quality, and the residual
error is returned so such files can be flagged.
"""
from __future__ import annotations

import numpy as np

STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)

STD_CHROMA = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99], dtype=np.float64)

# zig-zag scan order (index in natural order of the k-th coefficient)
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])


def ijg_table(base: np.ndarray, q: int) -> np.ndarray:
    """libjpeg jpeg_quality_scaling + jpeg_add_quant_table (integer arithmetic,
    force_baseline): S = 5000 // Q or 200 - 2Q; T = (B * S + 50) // 100."""
    q = int(min(max(q, 1), 100))
    s = 5000 // q if q < 50 else 200 - 2 * q
    t = (base.astype(np.int64) * s + 50) // 100
    return np.clip(t, 1, 255).astype(np.float64)


_QS = np.arange(1, 101)
_LUMA = np.stack([ijg_table(STD_LUMA, q) for q in _QS])      # (100, 64)
_CHROMA = np.stack([ijg_table(STD_CHROMA, q) for q in _QS])  # (100, 64)


def _to_natural(t: np.ndarray) -> np.ndarray:
    out = np.empty(64)
    out[ZIGZAG] = t
    return out


def estimate_quality(qtables) -> tuple[float, float, float, float]:
    """Return (qf, residual_mae, mean_luma_table, mean_chroma_table).

    ``qtables`` is what Pillow exposes as ``Image.quantization``: a mapping
    {table_id: 64 values}.  Pillow returns natural (row-major) order; the
    zig-zag reading is tried as well and the better fit is kept, so the result
    does not depend on the Pillow version.
    """
    if not qtables:
        return (np.nan, np.nan, np.nan, np.nan)
    keys = sorted(qtables.keys())
    luma = np.asarray(qtables[keys[0]], dtype=np.float64)[:64]
    chroma = np.asarray(qtables[keys[1]], dtype=np.float64)[:64] if len(keys) > 1 else None
    best = (np.inf, np.nan)
    for conv in (lambda t: t, _to_natural):
        L = conv(luma)
        err = np.abs(_LUMA - L).mean(axis=1)
        if chroma is not None:
            C = conv(chroma)
            err = err + np.abs(_CHROMA - C).mean(axis=1)
        # ties (very high Q saturates at 1) -> take the highest quality
        i = int(np.flatnonzero(err == err.min()).max())
        if err[i] < best[0]:
            best = (float(err[i]), float(_QS[i]))
    lmean = float(luma.mean())
    cmean = float(chroma.mean()) if chroma is not None else np.nan
    return (best[1], best[0], lmean, cmean)
