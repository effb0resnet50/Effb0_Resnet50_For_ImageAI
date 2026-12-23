"""Training in a separate process, so that two runs can share one GPU.

    python -m fbaigi.worker train --config C --protocol P1 --specs Q.json
    python -m fbaigi.worker bench --config C --arch effb0 --seconds 30 --barrier DIR --n 2 --out R.json

The notebook process (Pipeline.stage_train_scheduled, Pipeline.benchmark)
builds the index and the crop cache first; a worker only opens them.  A
worker keeps one CPU thread and, by default, one DataLoader process, because
Colab Free has two vCPUs.  It prints to stdout, which the parent stores in
logs/worker_*.out and appends to pipeline.log at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import time


def _setup(a):
    import torch
    torch.set_num_threads(1)
    from .config import Config
    from .pipeline import Pipeline
    from .utils import set_log_file
    cfg = Config.load(a.config)
    pl = Pipeline(cfg)                 # same work_dir; rebuilds nothing that exists
    set_log_file(None)                 # two processes must not append to one file
    cfg.num_workers = a.num_workers
    return cfg, pl


def cmd_train(a) -> None:
    from .train import train_run
    from .utils import log
    cfg, pl = _setup(a)
    parts = pl.parts(a.protocol)
    cache = pl.stage_cache()
    with open(a.specs, encoding="utf-8") as f:
        specs = json.load(f)
    for spec in specs:
        train_run(cfg, spec, parts, cache, pl.device)
    log(f"worker {os.getpid()}: {len(specs)} runs done")


def cmd_bench(a) -> None:
    """Training steps of one architecture for a fixed time, started together
    with the other benchmark processes (barrier), on the real crop cache."""
    import torch
    from torch import nn
    from .models import build_model
    from .train import _autocast, _scaler, make_loader, to_input
    cfg, pl = _setup(a)
    parts = pl.parts(a.protocol)
    cache = pl.stage_cache()
    dev = pl.device
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_model(a.arch, cfg).to(dev).to(memory_format=torch.channels_last)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = _scaler(dev, cfg.amp)
    crit = nn.BCEWithLogitsLoss()
    gen = torch.Generator()
    gen.manual_seed(0)
    dl = make_loader(cfg, cache, parts["train"], train=True, seed=0, generator=gen)
    it = iter(dl)

    def step() -> int:
        nonlocal it
        try:
            x, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            x, y, _ = next(it)
        x, y = to_input(x, dev), y.to(dev, non_blocking=True)
        with _autocast(dev, cfg.amp):
            if a.arch.startswith("k5"):
                o = model(x, return_all=True)
                loss = crit(o["fused"], y) + cfg.k5_aux_weight * (crit(o["e"], y) + crit(o["r"], y))
            else:
                loss = crit(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return len(y)

    for _ in range(a.warmup):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    os.makedirs(a.barrier, exist_ok=True)
    open(os.path.join(a.barrier, f"{a.arch}_{os.getpid()}"), "w").close()
    t_wait = time.time()
    while len(os.listdir(a.barrier)) < a.n and time.time() - t_wait < 900:
        time.sleep(0.2)
    t0, n = time.time(), 0
    while time.time() - t0 < a.seconds:
        n += step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    out = {"arch": a.arch, "img_per_s": n / dt, "images": n, "seconds": dt,
           "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None,
           "num_workers": cfg.num_workers, "batch_size": cfg.batch_size, "together_with": a.n - 1}
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(tmp, a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m fbaigi.worker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--protocol", required=True)
    t.add_argument("--specs", required=True)
    t.add_argument("--num-workers", type=int, default=1)
    b = sub.add_parser("bench")
    b.add_argument("--config", required=True)
    b.add_argument("--protocol", default="P1")
    b.add_argument("--arch", required=True)
    b.add_argument("--seconds", type=float, default=30)
    b.add_argument("--warmup", type=int, default=8)
    b.add_argument("--barrier", required=True)
    b.add_argument("--n", type=int, default=1)
    b.add_argument("--out", required=True)
    b.add_argument("--num-workers", type=int, default=1)
    a = ap.parse_args(argv)
    {"train": cmd_train, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
