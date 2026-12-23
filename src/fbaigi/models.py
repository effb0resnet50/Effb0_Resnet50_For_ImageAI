"""EfficientNet-B0, ResNet-50 (torchvision, ImageNet weights) with a single
"AI-generated" logit, and the end-to-end feature-fusion network K5."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

from .config import K5_ARCHS, K5_SAME, is_k5  # noqa: F401  (K5 and its same-architecture controls)

FEAT_DIM = {"effb0": 1280, "resnet50": 2048}
# GFLOPS at 224x224 as published on the torchvision model pages
GFLOPS = {"effb0": 0.39, "resnet50": 4.09}
IMAGENET_TOP1 = {"effb0": 77.692, "resnet50": 80.858}


def _weights(arch: str, cfg):
    if not cfg.pretrained:
        return None
    if arch == "effb0":
        return getattr(tvm.EfficientNet_B0_Weights, cfg.effb0_weights)
    return getattr(tvm.ResNet50_Weights, cfg.resnet50_weights)


def build_backbone(arch: str, cfg) -> tuple[nn.Module, int]:
    """Backbone that maps an image to its pooled penultimate feature."""
    w = _weights(arch, cfg)
    if arch == "effb0":
        m = tvm.efficientnet_b0(weights=w)
        body = nn.Sequential(m.features, m.avgpool, nn.Flatten(1))
    elif arch == "resnet50":
        m = tvm.resnet50(weights=w)
        m.fc = nn.Identity()
        body = m
    else:
        raise ValueError(arch)
    return body, FEAT_DIM[arch]


class SingleNet(nn.Module):
    """Backbone -> dropout -> Linear(d, 1).  EfficientNet-B0 keeps its native
    dropout rate (0.2); the same head is used for ResNet-50 for parity."""

    def __init__(self, arch: str, cfg):
        super().__init__()
        self.arch = arch
        self.body, d = build_backbone(arch, cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x, return_features: bool = False):
        f = self.body(x)
        z = self.head(self.drop(f)).squeeze(1)
        return (z, f) if return_features else z


class FusionNetK5(nn.Module):
    """K5: both backbones trained jointly; the concatenated features feed the
    fused head, and one auxiliary head per branch keeps the weaker branch
    learning (loss = BCE(fused) + lambda * (BCE(branch e) + BCE(branch r))).
    arch "k5" = EfficientNet-B0 + ResNet-50 (the paper's K5); "k5ee" and "k5rr"
    = two branches of the same architecture (controls).  Both branches start
    from the same ImageNet weights; they differ through their own randomly
    initialised heads and dropout masks.  The branch names stay body_e / body_r
    so that the K5 checkpoints of the first run still load."""

    def __init__(self, cfg, arch: str = "k5"):
        super().__init__()
        self.arch = arch
        a, b = K5_ARCHS[arch]
        self.body_e, de = build_backbone(a, cfg)
        self.body_r, dr = build_backbone(b, cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head_e = nn.Linear(de, 1)
        self.head_r = nn.Linear(dr, 1)
        self.head = nn.Linear(de + dr, 1)

    def forward(self, x, return_all: bool = False):
        fe, fr = self.body_e(x), self.body_r(x)
        z = self.head(self.drop(torch.cat([fe, fr], 1))).squeeze(1)
        if not return_all:
            return z
        return {"fused": z,
                "e": self.head_e(self.drop(fe)).squeeze(1),
                "r": self.head_r(self.drop(fr)).squeeze(1)}


def build_model(arch: str, cfg) -> nn.Module:
    return FusionNetK5(cfg, arch) if is_k5(arch) else SingleNet(arch, cfg)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def param_groups(model: nn.Module, lr, weight_decay: float, lr_by_branch: dict | None = None):
    """AdamW groups: no weight decay on biases and normalisation weights.
    For K5 each branch can keep the learning rate selected for it in P1."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        branch = "e" if name.startswith(("body_e", "head_e")) else (
            "r" if name.startswith(("body_r", "head_r")) else "shared")
        g_lr = lr
        if lr_by_branch:
            g_lr = lr_by_branch.get(branch, max(lr_by_branch.values()))
        decay = p.ndim >= 2
        key = (branch, decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": g_lr,
                           "weight_decay": weight_decay if decay else 0.0}
        groups[key]["params"].append(p)
    return list(groups.values())
