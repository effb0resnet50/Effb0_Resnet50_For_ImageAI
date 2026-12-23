"""Resumable training, identical for EfficientNet-B0, ResNet-50 and K5.

AdamW + linear warm-up (1 epoch) + cosine decay, fp16 mixed precision, class
weighted BCE, early stopping on val-A AUC (patience 3, at most 12 epochs).
A full checkpoint (model, optimiser, scheduler, scaler, RNG, history) is
written atomically to Google Drive after every epoch, so a Colab disconnect
costs at most one epoch; re-running the cell resumes from the last epoch.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import CropDataset
from .metrics import fast_auc
from .models import build_model, count_params, is_k5, param_groups
from .utils import SESSION_ID, atomic_json, atomic_torch_save, load_json, log, seed_everything

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Interrupted(RuntimeError):
    """Raised on purpose by the resume test (FBAIGI_INTERRUPT_AFTER_EPOCH)."""


def run_name(spec: dict) -> str:
    if is_k5(spec["arch"]):
        return f"{spec['arch']}_s{spec['seed']}"
    return f"{spec['arch']}_lr{spec['lr']:g}_s{spec['seed']}"


def run_dir(cfg, spec: dict) -> str:
    return os.path.join(cfg.work_dir, "runs", spec["protocol"], run_name(spec))


def to_input(x: torch.Tensor, device) -> torch.Tensor:
    x = x.to(device, non_blocking=True).float().div_(255.0)
    x = (x - MEAN.to(device)) / STD.to(device)
    return x.contiguous(memory_format=torch.channels_last)


def _autocast(device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=bool(enabled and device.type == "cuda"))


def _scaler(device, enabled: bool):
    on = bool(enabled and device.type == "cuda")
    try:
        return torch.amp.GradScaler("cuda", enabled=on)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=on)


def make_loader(cfg, cache_info, frame, train: bool, seed: int = 0, generator=None):
    ds = CropDataset(cache_info, frame["cidx"].values, frame["label"].values,
                     cfg.crop_size, train=train, seed=seed)
    return DataLoader(ds, batch_size=cfg.batch_size if train else cfg.eval_batch_size,
                      shuffle=train, generator=generator, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train and len(ds) > cfg.batch_size,
                      persistent_workers=False)


@torch.no_grad()
def predict(model, loader, device, amp: bool, features: bool = False) -> dict:
    """Logits (and pooled features) in loader order."""
    model.eval()
    out = {"logit": [], "feat": [], "logit_e": [], "logit_r": []}
    for x, _, _ in loader:
        x = to_input(x, device)
        with _autocast(device, amp):
            if is_k5(getattr(model, "arch", "")):
                o = model(x, return_all=True)
                out["logit"].append(o["fused"].float().cpu())
                out["logit_e"].append(o["e"].float().cpu())
                out["logit_r"].append(o["r"].float().cpu())
            elif features:
                z, f = model(x, return_features=True)
                out["logit"].append(z.float().cpu())
                out["feat"].append(f.half().cpu())
            else:
                out["logit"].append(model(x).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def _lr_lambda(warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return f


def train_run(cfg, spec: dict, parts: dict, cache_info: dict, device=None) -> dict:
    """Train one model to completion (or resume it).  Returns its done.json."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = run_dir(cfg, spec)
    done_p, last_p, best_p = (os.path.join(rdir, n) for n in ("done.json", "last.pt", "best.pt"))
    done = load_json(done_p)
    if done is not None and os.path.exists(best_p):
        return done
    if done is not None:     # done.json restored from paper_assets*.zip carries no checkpoint
        log(f"{spec['protocol']}/{run_name(spec)}: done.json without best.pt; this run is trained again")
        os.remove(done_p)
    os.makedirs(rdir, exist_ok=True)
    name = f"{spec['protocol']}/{run_name(spec)}"
    seed = int(spec["seed"])
    seed_everything(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    model = build_model(spec["arch"], cfg).to(device).to(memory_format=torch.channels_last)
    tr, va = parts["train"], parts["valA"]
    n_pos, n_neg = int(tr["label"].sum()), int((1 - tr["label"]).sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(1, n_pos), device=device))
    gen = torch.Generator()
    dl_tr = make_loader(cfg, cache_info, tr, train=True, seed=seed, generator=gen)
    dl_va = make_loader(cfg, cache_info, va, train=False)
    y_va = va["label"].values.astype(np.float64)

    opt = torch.optim.AdamW(param_groups(model, spec["lr"], cfg.weight_decay, spec.get("lr_by_branch")))
    steps = max(1, len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(int(cfg.warmup_epochs * steps), cfg.max_epochs * steps))
    scaler = _scaler(device, cfg.amp)

    start, history, best_auc, best_epoch, bad = 0, [], -1.0, -1, 0
    sessions = [SESSION_ID]
    if os.path.exists(last_p):
        try:
            ck = torch.load(last_p, map_location=device, weights_only=False)
        except TypeError:
            ck = torch.load(last_p, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng_cuda"]])
        start, history = ck["epoch"] + 1, ck["history"]
        best_auc, best_epoch, bad = ck["best_auc"], ck["best_epoch"], ck["bad"]
        sessions = ck.get("sessions", []) + ([SESSION_ID] if SESSION_ID not in ck.get("sessions", []) else [])
        log(f"{name}: resumed after epoch {start - 1} (best val-A AUC {best_auc:.4f})")
    else:
        log(f"{name}: start  n_train={len(tr)} (AI {n_pos} / real {n_neg})  n_valA={len(va)}  "
            f"params={count_params(model):,}  lr={spec['lr']:g}")

    epoch = start - 1
    for epoch in range(start, cfg.max_epochs):
        if bad >= cfg.patience:
            break
        t0 = time.time()
        dl_tr.dataset.set_epoch(epoch)
        gen.manual_seed(seed * 1000 + epoch)          # same data order after a resume
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in dl_tr:
            x, y = to_input(x, device), y.to(device, non_blocking=True)
            with _autocast(device, cfg.amp):
                if is_k5(spec["arch"]):
                    o = model(x, return_all=True)
                    loss = crit(o["fused"], y) + cfg.k5_aux_weight * (crit(o["e"], y) + crit(o["r"], y))
                else:
                    loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        t_train = time.time() - t0
        t1 = time.time()
        z = predict(model, dl_va, device, cfg.amp)["logit"].astype(np.float64)
        auc = fast_auc(y_va, z)
        pred = z > 0
        ba05 = 0.5 * (pred[y_va == 1].mean() + (~pred[y_va == 0]).mean())
        vloss = float(np.mean(np.logaddexp(0, z) - y_va * z))
        rec = {"epoch": epoch, "train_loss": tot / max(1, n), "val_auc": float(auc),
               "val_ba05": float(ba05), "val_loss": vloss, "lr": opt.param_groups[0]["lr"],
               "train_s": t_train, "val_s": time.time() - t1, "imgs_per_s": n / max(t_train, 1e-9),
               "session": SESSION_ID, "end_time": time.time()}
        history.append(rec)
        if auc > best_auc + 1e-6:
            best_auc, best_epoch, bad = float(auc), epoch, 0
            atomic_torch_save(model.state_dict(), best_p)
        else:
            bad += 1
        atomic_torch_save({
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
            "best_auc": best_auc, "best_epoch": best_epoch, "bad": bad, "sessions": sessions,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, last_p)
        log(f"{name} ep{epoch:02d} loss={rec['train_loss']:.4f} valA_AUC={auc:.4f} "
            f"BA@0.5={ba05:.4f} {rec['imgs_per_s']:.0f} img/s {t_train:.0f}s"
            + ("  *best*" if bad == 0 else f"  (no gain {bad}/{cfg.patience})"))
        if os.environ.get("FBAIGI_INTERRUPT_AFTER_EPOCH") == str(epoch):
            raise Interrupted(f"simulated disconnect after epoch {epoch}")

    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    done = {"name": name, "spec": spec, "best_val_auc": best_auc, "best_epoch": best_epoch,
            "epochs_run": len(history), "stopped_early": bad >= cfg.patience,
            "train_time_s": float(sum(h["train_s"] + h["val_s"] for h in history)),
            "mean_imgs_per_s": float(np.mean([h["imgs_per_s"] for h in history])) if history else None,
            "sessions": sessions, "n_sessions": len(set(h["session"] for h in history)),
            "n_params": count_params(model), "peak_gpu_mem_mb": peak, "history": history,
            "device": str(device)}
    atomic_json(done, done_p)
    if os.path.exists(last_p):          # keep Drive small: best.pt is all we need now
        os.remove(last_p)
    log(f"{name}: done, best val-A AUC {best_auc:.4f} at epoch {best_epoch}")
    return done


def load_best(cfg, spec: dict, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(spec["arch"], cfg)
    p = os.path.join(run_dir(cfg, spec), "best.pt")
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(p, map_location="cpu")
    model.load_state_dict(sd)
    return model.to(device).to(memory_format=torch.channels_last).eval()
