"""Synthetic TrueFake-like Facebook partition for the CPU smoke test.

Same folder layout, the same key format as split.json, JPEG files with a
random quality in 61-92 (the range TrueFake measured for Facebook), real
images resized to a fixed width and SD 1.5 left at its smaller native size,
so every code path (including the shortcut check) is exercised.  AI images
carry a faint periodic pattern so that the networks have something to learn.
None of these numbers may be reported: figures made from them are watermarked.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .data import SMOKE_MARKER, stable_unit

LAYOUT = {
    ("Real", "FFHQ"): [""], ("Real", "FORLAB"): [""],
    ("Fake", "StyleGAN"): ["images-psi-0.5"], ("Fake", "StyleGAN2"): ["conf-f-psi-0.5"],
    ("Fake", "StyleGAN3"): ["conf-t-psi-0.5"],
    ("Fake", "StableDiffusion1.5"): ["faces", "animals"], ("Fake", "StableDiffusion2"): ["faces", "landscapes"],
    ("Fake", "StableDiffusion3"): ["general", "animals"], ("Fake", "StableDiffusionXL"): ["faces", "general"],
    ("Fake", "FLUX.1"): ["landscapes", "faces"],
}
STRENGTH = {"StyleGAN": 7, "StyleGAN2": 6, "StyleGAN3": 4, "StableDiffusion1.5": 5,
            "StableDiffusion2": 5, "StableDiffusion3": 4, "StableDiffusionXL": 4, "FLUX.1": 3}


def _image(rng, w, h, strength):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32) + rng.uniform(60, 190, size=3)
    for _ in range(6):
        cx, cy, s = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(10, w / 2)
        img += rng.uniform(-60, 60, size=3) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))[..., None]
    img += rng.normal(0, 6, size=img.shape)
    if strength:
        pattern = ((np.floor(xx / 2) + np.floor(yy / 2)) % 2 * 2 - 1)[..., None]
        img += strength * pattern
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def make_smoke_dataset(root: str, n_real: int = 50, n_fake: int = 30, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    base = os.path.join(root, "Facebook")
    keys = []
    for (lab, gen), subs in LAYOUT.items():
        n = n_real if lab == "Real" else n_fake
        for i in range(n):
            sub = subs[i % len(subs)]
            d = os.path.join(base, lab, gen, sub) if sub else os.path.join(base, lab, gen)
            os.makedirs(d, exist_ok=True)
            stem = f"{i:05d}"
            if gen == "StableDiffusion1.5":
                w = h = 128                       # small native size survives the upload
            elif gen == "FORLAB":
                w, h = 160, int(rng.choice([120, 160, 213]))
            else:
                w = h = 160                       # "resized to the platform width"
            im = _image(rng, w, h, STRENGTH.get(gen, 0))
            im.save(os.path.join(d, stem + ".jpg"), "JPEG", quality=int(rng.integers(61, 93)))
            keys.append("/".join(p for p in (gen, sub, stem) if p))
    split = {"train": [], "val": [], "test": []}
    for k in keys:
        u = stable_unit("smoke:" + k)
        split["train" if u < 0.6 else "val" if u < 0.8 else "test"].append(k)
    sp = os.path.join(root, "split.json")
    with open(sp, "w") as f:
        json.dump(split, f)
    with open(os.path.join(root, SMOKE_MARKER), "w") as f:
        f.write("Synthetic images made by fbaigi.smoke for the smoke test. Not TrueFake.\n")
    return sp
