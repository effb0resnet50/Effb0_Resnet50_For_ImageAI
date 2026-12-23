"""TrueFake (Facebook partition): indexing, official split, protocols, cache.

Folder layout used by TrueFake (detector/README.md of the official repo):
    <root>/Facebook/Real/<FFHQ|FORLAB>/<image>
    <root>/Facebook/Fake/<generator>/<sub-folder>/<image>
An image is identified by the key "<generator>/<sub-folder>/<stem>" (or
"<generator>/<stem>" for the real sources), exactly the strings stored in the
official split.json, so a Facebook copy always falls in the same split as its
pre-social original.
"""
from __future__ import annotations

import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, JpegImagePlugin

from .jpeg_qf import estimate_quality
from .utils import atomic_json, load_json, log

ImageFile.LOAD_TRUNCATED_IMAGES = True

REAL_SOURCES = ["FFHQ", "FORLAB"]
GAN_GENERATORS = ["StyleGAN", "StyleGAN2", "StyleGAN3"]
DM_GENERATORS = ["StableDiffusion1.5", "StableDiffusion2", "StableDiffusion3",
                 "StableDiffusionXL", "FLUX.1"]
ALL_SOURCES = REAL_SOURCES + GAN_GENERATORS + DM_GENERATORS
SHORT = {"FFHQ": "FFHQ", "FORLAB": "FORLAB", "StyleGAN": "SG", "StyleGAN2": "SG2",
         "StyleGAN3": "SG3", "StableDiffusion1.5": "SD1.5", "StableDiffusion2": "SD2.1",
         "StableDiffusion3": "SD3", "StableDiffusionXL": "SDXL", "FLUX.1": "FLUX.1"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
SMOKE_MARKER = "SMOKE_DATASET.txt"        # written by smoke.make_smoke_dataset
META_COLS = ["width", "height", "filesize", "bpp", "qf", "qf_err", "q_luma_mean",
             "q_chroma_mean", "progressive", "subsampling"]


def family(gen: str) -> str:
    if gen in REAL_SOURCES:
        return "real"
    if gen in GAN_GENERATORS or "gan" in gen.lower():
        return "gan"
    return "dm"


def stable_unit(s: str) -> float:
    """Deterministic number in [0, 1) from a string (same on every machine)."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32


# ---------------------------------------------------------------- locating
def find_platform_root(root: str, platform: str = "Facebook") -> str:
    def ok(p):
        return os.path.isdir(os.path.join(p, "Fake")) and os.path.isdir(os.path.join(p, "Real"))
    cand = os.path.join(root, platform)
    if ok(cand):
        return cand
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.basename(dirpath).lower() == platform.lower() and ok(dirpath):
            return dirpath
        if dirpath.count(os.sep) - root.count(os.sep) > 4:
            dirnames[:] = []
    if ok(root):
        return root
    raise FileNotFoundError(
        f"No '{platform}/Fake' and '{platform}/Real' folders under {root}. "
        "Check that the TrueFake Facebook archive was extracted there.")


# ---------------------------------------------------------------- metadata
def read_meta(path: str) -> dict:
    """File-level metadata only (header), no pixel decoding."""
    out = dict.fromkeys(META_COLS, np.nan)
    try:
        with Image.open(path) as im:
            w, h = im.size
            q = getattr(im, "quantization", None) if im.format == "JPEG" else None
            prog = int(bool(im.info.get("progressive") or im.info.get("progression")))
            try:
                sub = JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else -1
            except Exception:  # noqa: BLE001
                sub = -1
        size = os.path.getsize(path)
        qf, qerr, lmean, cmean = estimate_quality(q) if q else (np.nan,) * 4
        out.update(width=w, height=h, filesize=size, bpp=8.0 * size / (w * h), qf=qf,
                   qf_err=qerr, q_luma_mean=lmean, q_chroma_mean=cmean,
                   progressive=prog, subsampling=sub)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def _meta_worker(path):
    return read_meta(path)


# ---------------------------------------------------------------- indexing
def index_dataset(data_root: str, split_file: str, platform: str = "Facebook",
                  num_workers: int = 2, out_csv: str | None = None) -> pd.DataFrame:
    """One row per image of the platform partition, with label, generator,
    official split, val-A/val-B half and header metadata."""
    if out_csv and os.path.exists(out_csv):
        df = pd.read_csv(out_csv, keep_default_na=False, na_values=[""])
        df["sub"] = df["sub"].fillna("").astype(str)
        log(f"index: loaded {len(df)} rows from {out_csv}")
        return df
    proot = find_platform_root(data_root, platform)
    rows = []
    for label_dir, label in (("Real", 0), ("Fake", 1)):
        base = os.path.join(proot, label_dir)
        for dirpath, dirnames, filenames in os.walk(base):
            if dirnames:          # TrueFake convention: images live in leaf folders
                continue
            rel = os.path.relpath(dirpath, base).split(os.sep)
            gen = rel[0]
            sub = rel[1] if len(rel) > 1 else ""
            for fn in sorted(filenames):
                stem, ext = os.path.splitext(fn)
                if ext.lower() not in IMG_EXT:
                    continue
                key = "/".join(p for p in (gen, sub, stem) if p)
                rows.append(dict(path=os.path.join(dirpath, fn), label=label,
                                 generator=gen, sub=sub, key=key))
    if not rows:
        raise RuntimeError(f"no images found under {proot}")
    df = pd.DataFrame(rows)
    df["family"] = df["generator"].map(family)

    # official split
    with open(split_file, encoding="utf-8") as f:
        split = json.load(f)
    lookup = {}
    for s in ("train", "val", "test"):
        for k in split.get(s, []):
            lookup[k] = s
    df["split"] = df["key"].map(lookup).fillna("none")
    df["split_source"] = "smoke" if os.path.exists(os.path.join(data_root, SMOKE_MARKER)) else "official"
    counts = df["split"].value_counts().to_dict()
    if any(counts.get(s, 0) == 0 for s in ("train", "val", "test")):
        # Safety net: if the shared images happened to fall in one split only,
        # fall back to a deterministic 70/15/15 split on the same image keys.
        log(f"WARNING: official split leaves an empty part {counts}; "
            "using a deterministic 70/15/15 split by image key instead")
        u = df["key"].map(stable_unit)
        df["split"] = np.where(u < 0.70, "train", np.where(u < 0.85, "val", "test"))
        df["split_source"] = "hash"
    # val-A (early stopping) / val-B (fusion, temperature, threshold): 50/50 by key
    u = df["key"].map(lambda k: stable_unit("valAB:" + k))
    df["part"] = df["split"]
    is_val = df["split"] == "val"
    df.loc[is_val, "part"] = np.where(u[is_val] < 0.5, "valA", "valB")

    # header metadata (parallel)
    log(f"index: reading headers of {len(df)} images with {num_workers} workers")
    if num_workers and num_workers > 1:
        with Pool(num_workers) as pool:
            metas = pool.map(_meta_worker, df["path"].tolist(), chunksize=256)
    else:
        metas = [read_meta(p) for p in df["path"]]
    meta = pd.DataFrame(metas)
    df = pd.concat([df.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)
    if "error" in df.columns:
        bad = df["error"].notna().sum()
        if bad:
            log(f"WARNING: {bad} unreadable files are dropped")
            df = df[df["error"].isna()].drop(columns=["error"])
        else:
            df = df.drop(columns=["error"])
    df = df.reset_index(drop=True)
    df["cidx"] = np.arange(len(df))
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def dataset_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per source x part (paper Table 1)."""
    t = (df.assign(source=df["generator"].map(lambda g: SHORT.get(g, g)))
         .pivot_table(index=["family", "source"], columns="part", values="key",
                      aggfunc="count", fill_value=0))
    for c in ("train", "valA", "valB", "test", "none"):
        if c not in t.columns:
            t[c] = 0
    t = t[["train", "valA", "valB", "test", "none"]]
    t["total"] = t.sum(axis=1)
    order = {"real": 0, "gan": 1, "dm": 2}
    t = t.reset_index()
    t["_o"] = t["family"].map(order)
    t["_g"] = t["source"].map({SHORT[g]: i for i, g in enumerate(ALL_SOURCES)})
    t = t.sort_values(["_o", "_g"]).drop(columns=["_o", "_g"]).reset_index(drop=True)
    return t


# ---------------------------------------------------------------- protocols
def check_generators(fake_generators) -> list:
    """The AI generators named for a held-out-generator protocol must exist."""
    gens = list(fake_generators or [])
    bad = [g for g in gens if g not in GAN_GENERATORS + DM_GENERATORS]
    if not gens or bad:
        raise ValueError(f"unknown or missing training generators {bad or gens}; "
                         f"choose from {GAN_GENERATORS + DM_GENERATORS}")
    return gens


def protocol_parts(df: pd.DataFrame, protocol: str, fake_generators=None) -> dict:
    """P1: every generator.  P2, P2b: real images plus the AI generators in
    fake_generators for training and validation; the test set always keeps
    every generator (the others are the unseen generators)."""
    d = df[df["part"] != "none"]
    if protocol == "P1":
        m = np.ones(len(d), dtype=bool)
    else:
        allowed = set(REAL_SOURCES) | set(check_generators(fake_generators))
        m = d["generator"].isin(allowed).values
    parts = {
        "train": d[(d["part"] == "train").values & m],
        "valA": d[(d["part"] == "valA").values & m],
        "valB": d[(d["part"] == "valB").values & m],
        "test": d[d["part"] == "test"],          # always every generator
    }
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def seen_mask(test: pd.DataFrame, protocol: str, fake_generators=None) -> np.ndarray:
    """True for test rows whose generator was seen in training (real = seen)."""
    if protocol == "P1":
        return np.ones(len(test), dtype=bool)
    return (test["label"].values == 0) | test["generator"].isin(check_generators(fake_generators)).values


# ---------------------------------------------------------------- cache
def _load_center(args):
    path, size = args
    with Image.open(path) as im:
        im = im.convert("RGB")
        a = np.asarray(im, dtype=np.uint8)
    h, w = a.shape[:2]
    if h < size or w < size:      # pad (rare); reflect keeps pixel statistics
        ph, pw = max(0, size - h), max(0, size - w)
        a = np.pad(a, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="reflect")
        h, w = a.shape[:2]
    y0, x0 = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(a[y0:y0 + size, x0:x0 + size])


def build_cache(df: pd.DataFrame, cache_dir: str, size: int, num_workers: int = 2) -> dict:
    """Decode every image once and store its central size x size crop as raw
    uint8 (no resizing, no re-compression).  Returns a small dict that
    datasets use to open the memmap lazily inside DataLoader workers."""
    os.makedirs(cache_dir, exist_ok=True)
    n = len(df)
    path = os.path.join(cache_dir, f"crops_{size}.u8")
    meta_p = path + ".json"
    sig = hashlib.md5(("\n".join(df["path"].tolist()) + f"|{size}").encode()).hexdigest()
    info = {"path": path, "n": n, "size": size, "sig": sig}
    meta = load_json(meta_p, {})
    if meta.get("sig") == sig and meta.get("complete") and os.path.exists(path) \
            and os.path.getsize(path) == n * size * size * 3:
        log(f"cache: reusing {path} ({n} crops)")
        return info
    log(f"cache: decoding {n} images into {path} ({n * size * size * 3 / 1e9:.2f} GB)")
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, size, size, 3))
    args = [(p, size) for p in df["path"]]
    step = max(1, n // 10)
    if num_workers and num_workers > 1:
        with Pool(num_workers) as pool:
            for i, a in enumerate(pool.imap(_load_center, args, chunksize=64)):
                mm[i] = a
                if (i + 1) % step == 0:
                    log(f"cache: {i + 1}/{n}")
    else:
        for i, a in enumerate(map(_load_center, args)):
            mm[i] = a
    mm.flush()
    del mm
    atomic_json({**info, "complete": True}, meta_p)
    return info


def open_cache(info: dict) -> np.memmap:
    return np.memmap(info["path"], dtype=np.uint8, mode="r",
                     shape=(info["n"], info["size"], info["size"], 3))


try:
    import torch
    from torch.utils.data import Dataset

    class CropDataset(Dataset):
        """Crops from the uint8 cache.  Train: random crop + horizontal flip,
        drawn from a generator seeded by (seed, epoch, image) so a resumed run
        sees exactly the crops it would have seen without the interruption.
        Eval: centre crop.  Returns uint8 CHW; normalisation runs on the GPU."""

        def __init__(self, cache_info: dict, cidx, labels, crop: int, train: bool, seed: int = 0):
            self.info = cache_info
            self.cidx = np.asarray(cidx, dtype=np.int64)
            self.labels = np.asarray(labels, dtype=np.float32)
            self.crop, self.train, self.seed, self.epoch = crop, train, seed, 0
            self._mm = None

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __len__(self):
            return len(self.cidx)

        def __getitem__(self, i):
            if self._mm is None:
                self._mm = open_cache(self.info)
            j = int(self.cidx[i])
            img = self._mm[j]
            s, c = img.shape[0], self.crop
            if self.train:
                rng = np.random.default_rng([self.seed, self.epoch, j])
                y0, x0 = rng.integers(0, s - c + 1, size=2)
                patch = img[y0:y0 + c, x0:x0 + c]
                if rng.random() < 0.5:
                    patch = patch[:, ::-1]
            else:
                o = (s - c) // 2
                patch = img[o:o + c, o:o + c]
            x = torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1)
            return x, torch.tensor(self.labels[i]), i
except ImportError:  # pragma: no cover - torch is always present on Colab
    pass
