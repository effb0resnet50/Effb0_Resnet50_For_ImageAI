"""Experiment configuration.

Every hyper-parameter of the paper lives here, so the paper's Table of settings
can be generated from the same object that drives the code.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List


# K5 and its same-architecture controls: arch name -> (branch "e", branch "r")
K5_ARCHS = {"k5": ("effb0", "resnet50"), "k5ee": ("effb0", "effb0"), "k5rr": ("resnet50", "resnet50")}
K5_SAME = {"effb0": "k5ee", "resnet50": "k5rr"}


def is_k5(arch: str) -> bool:
    return arch in K5_ARCHS


@dataclass
class Config:
    # ------------------------------------------------------------------ paths
    work_dir: str = "/content/drive/MyDrive/fbaigi"   # persistent (Google Drive)
    data_root: str = "/content/data"                  # local disk, holds Facebook/
    cache_dir: str = "/content/cache"                 # local disk, uint8 crop cache
    split_file: str = "/content/data/split.json"      # TrueFake official split
    platform: str = "Facebook"
    smoke: bool = False                               # synthetic data, CPU test
    # a real run stops when the index holds fewer images than this (the Facebook
    # partition of TrueFake has about 60,000); lower it only for a deliberate subset
    min_images: int = 30000

    # ---------------------------------------------------------- design
    protocols: List[str] = field(default_factory=lambda: ["P1", "P2"])
    archs: List[str] = field(default_factory=lambda: ["effb0", "resnet50"])
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    lrs: List[float] = field(default_factory=lambda: [1e-4, 3e-4])
    # P2 = TrueFake training configuration: real + StyleGAN2 + SDXL
    p2_fake_generators: List[str] = field(
        default_factory=lambda: ["StyleGAN2", "StableDiffusionXL"])
    # P2b = a second held-out-generator split with the same training size as P2
    # (one GAN + one diffusion generator); used only when "P2b" is in protocols
    p2b_fake_generators: List[str] = field(
        default_factory=lambda: ["StyleGAN", "StableDiffusion2"])
    # K5 trained on two branches of the SAME architecture (control for K5):
    # any of "effb0", "resnet50", trained in the protocols listed below
    k5_same_arch: List[str] = field(default_factory=list)
    k5_same_protocols: List[str] = field(default_factory=lambda: ["P2"])
    run_k5: bool = True
    pretrained: bool = True
    effb0_weights: str = "IMAGENET1K_V1"
    resnet50_weights: str = "IMAGENET1K_V2"

    # ---------------------------------------------------------- training
    cache_size: int = 256          # central crop stored once per session
    crop_size: int = 224           # random crop (train) / centre crop (eval)
    batch_size: int = 64
    eval_batch_size: int = 256
    num_workers: int = 2           # Colab Free has 2 vCPUs
    max_epochs: int = 12
    warmup_epochs: float = 1.0
    patience: int = 3              # early stopping on val-A AUC
    weight_decay: float = 0.01
    dropout: float = 0.2
    amp: bool = True               # fp16 mixed precision on the T4
    k5_aux_weight: float = 0.5     # lambda of the auxiliary losses in K5

    # ---------------------------------------------------------- K4 head
    k4_hidden: int = 512
    k4_dropout: float = 0.3
    k4_lr: float = 1e-3
    k4_epochs: int = 30
    k4_patience: int = 5
    store_train_features: bool = True

    # ---------------------------------------------------------- K6 gate
    k6_l2: float = 1e-3
    # only what the DQT segment of the JPEG header says; no image size, no file
    # size / bits per pixel (both depend on image content, hence on the label)
    k6_features: List[str] = field(default_factory=lambda: [
        "qf", "q_luma_mean", "q_chroma_mean"])

    # ---------------------------------------------------------- evaluation
    n_boot: int = 2000
    alpha: float = 0.05
    qf_bins: List[int] = field(default_factory=lambda: [0, 70, 80, 90, 101])
    oof_folds: int = 5
    ceiling_ba: float = 0.99
    h1_min_gain: float = 0.5       # BA points, protocol P1
    h2_min_gain: float = 2.0       # BA points, protocol P2 (unseen generators)
    figure_langs: List[str] = field(default_factory=lambda: ["en"])
    figure_dpi: int = 300

    # ---------------------------------------------------------- helpers
    def fake_generators(self, protocol: str):
        """AI generators seen in training in a held-out-generator protocol;
        None for P1, where every generator is seen."""
        if protocol == "P1":
            return None
        if protocol == "P2":
            return list(self.p2_fake_generators)
        if protocol == "P2b":
            return list(self.p2b_fake_generators)
        raise ValueError(f"unknown protocol {protocol!r}")

    def path(self, *parts: str) -> str:
        p = os.path.join(self.work_dir, *parts)
        os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
        return p

    def save(self, path: str | None = None) -> str:
        path = path or os.path.join(self.work_dir, "config.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def smoke_config(cls, root: str) -> "Config":
        """Tiny, CPU-only configuration used by the smoke test."""
        return cls(
            work_dir=os.path.join(root, "work"),
            data_root=os.path.join(root, "data"),
            cache_dir=os.path.join(root, "cache"),
            split_file=os.path.join(root, "data", "split.json"),
            smoke=True, pretrained=False, amp=False, min_images=0,
            cache_size=80, crop_size=64, batch_size=8, eval_batch_size=64,
            num_workers=0, max_epochs=3, patience=2, n_boot=200,
            k4_epochs=8, k4_patience=3, figure_dpi=110,
        )
