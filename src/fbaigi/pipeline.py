"""The stages run by the Colab notebook, in order.  Every stage writes its
outputs to cfg.work_dir (Google Drive) and skips work that is already there,
so the notebook can simply be re-run after Colab disconnects.

    env -> index -> bias -> cache -> train -> infer -> evaluate -> cost
        -> (external, optional P3) -> figures -> report
"""
from __future__ import annotations

import glob
import itertools
import os
import time
import warnings

import numpy as np
import pandas as pd

from . import bias_check, data, fusion, metrics, stats
from .config import K5_SAME, is_k5
from .utils import atomic_json, env_info, load_json, log, set_log_file

SPLITS = ("valA", "valB", "test")
# Results written by this version carry this tag; results of an earlier version
# (e.g. restored from an old paper_assets*.zip) are evaluated again.
ANALYSIS_VERSION = "2"


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        os.makedirs(cfg.work_dir, exist_ok=True)
        cfg.save()
        set_log_file(os.path.join(cfg.work_dir, "logs", "pipeline.log"))
        self.df = None
        self.cache_info = None
        # Splitting the training over Colab sessions without Drive (stage_train_scheduled):
        self.deadline = None      # epoch seconds; no run is started that would end after it
        self.on_run_done = None   # callable(spec), e.g. download that run's progress file

    # ------------------------------------------------------------ helpers
    @property
    def device(self):
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def p(self, *parts):
        path = os.path.join(self.cfg.work_dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def parts(self, protocol):
        return data.protocol_parts(self.index(), protocol, self.cfg.fake_generators(protocol))

    # ------------------------------------------------------------ 0 env
    def stage_env(self) -> dict:
        info = env_info([self.cfg.work_dir, self.cfg.cache_dir, self.cfg.data_root])
        hist = load_json(self.p("env", "sessions.json"), [])
        hist.append(info)
        atomic_json(hist, self.p("env", "sessions.json"))
        for k in ("gpu", "gpu_mem_gb", "ram_gb", "cpu_count", "torch", "torchvision", "python", "cuda"):
            log(f"env {k}: {info.get(k)}")
        return info

    # ------------------------------------------------------------ 1 index
    def index(self) -> pd.DataFrame:
        if self.df is None:
            csv = self.p("index", "index.csv")
            if os.path.exists(csv):
                df = pd.read_csv(csv, keep_default_na=False, na_values=[""])
                df["sub"] = df["sub"].fillna("").astype(str)
                if not os.path.exists(df["path"].iloc[0]):
                    log("index: stored paths not found on this machine, re-indexing")
                    os.remove(csv)
                else:
                    self.df = df
            if self.df is None:
                self.df = data.index_dataset(self.cfg.data_root, self.cfg.split_file,
                                             self.cfg.platform, self.cfg.num_workers, out_csv=csv)
            self._check_data(self.df)
        return self.df

    def _check_data(self, df: pd.DataFrame) -> None:
        """A real run must not train on the smoke images or on a partial download."""
        if self.cfg.smoke:
            return
        synthetic = (df["split_source"] == "smoke").any() or \
            os.path.exists(os.path.join(self.cfg.data_root, data.SMOKE_MARKER))
        if synthetic or len(df) < self.cfg.min_images:
            self.df = None
            raise RuntimeError(
                f"The data in {self.cfg.data_root} has {len(df):,} images"
                + (", which is the synthetic SMOKE image set" if synthetic else "")
                + f"; the TrueFake Facebook partition has about 60,000 images (threshold {self.cfg.min_images:,}). "
                "No training on these data. Choose Runtime > Disconnect and delete runtime "
                "and run the notebook again with SMOKE = False; to use only part of the data on purpose, "
                "lower cfg.min_images.")

    def stage_index(self) -> pd.DataFrame:
        df = self.index()
        t = data.dataset_table(df)
        t.to_csv(self.p("tables", "table1_dataset.csv"), index=False)
        prof = bias_check.size_profile(df)
        prof.to_csv(self.p("tables", "size_profile.csv"), index=False)
        log(f"index: {len(df)} images, split source = {df['split_source'].iloc[0]}")
        log("\n" + t.to_string(index=False))
        return t

    # ------------------------------------------------------------ 2 bias
    def stage_bias(self) -> dict:
        out = {}
        for P in self.cfg.protocols:
            out[P] = bias_check.metadata_shortcut(self.parts(P), phi_features=self.cfg.k6_features)
            log(f"bias {P}: metadata-only AUC={out[P]['test_auc']:.4f} BA={out[P]['test_ba']:.4f} "
                f"| K6 inputs only AUC={out[P]['phi_only_test_auc']:.4f}")
        atomic_json(out, self.p("results", "bias_check.json"))
        return out

    # ------------------------------------------------------------ 3 cache
    def stage_cache(self) -> dict:
        df = self.index()
        if (df["part"] == "none").any():
            log(f"cache: {(df['part'] == 'none').sum()} images are not in split.json and are ignored")
        self.cache_info = data.build_cache(df, self.cfg.cache_dir, self.cfg.cache_size,
                                           self.cfg.num_workers)
        return self.cache_info

    # ------------------------------------------------------------ 4 train
    def selected_lr(self) -> dict:
        return load_json(self.p("results", "selected_lr.json"), {})

    def _select_lr(self, protocol, archs) -> dict:
        from .train import run_dir
        sel = self.selected_lr()
        sel.setdefault(protocol, {})
        for arch in archs:
            aucs = {}
            for lr in self.cfg.lrs:
                d = load_json(os.path.join(run_dir(self.cfg, dict(protocol=protocol, arch=arch, lr=lr,
                                                                     seed=self.cfg.seeds[0])), "done.json"))
                aucs[f"{lr:g}"] = d["best_val_auc"]
            best = max(aucs, key=aucs.get)
            sel[protocol][arch] = float(best)
            sel[protocol][f"{arch}_sweep_valA_auc"] = aucs
            log(f"lr selection {protocol}/{arch}: {aucs} -> {best}")
        atomic_json(sel, self.p("results", "selected_lr.json"))
        return sel

    def specs(self, protocol) -> list:
        """Final models of a protocol (selected learning rate, every seed)."""
        sel = self.selected_lr()
        src = protocol if protocol in sel else "P1"
        lr = sel[src]
        out = []
        for seed in self.cfg.seeds:
            for arch in self.cfg.archs:
                out.append(dict(protocol=protocol, arch=arch, lr=lr[arch], seed=seed))
            if self.cfg.run_k5:
                out.append(dict(protocol=protocol, arch="k5", lr=max(lr[a] for a in self.cfg.archs),
                                seed=seed, lr_by_branch={"e": lr["effb0"], "r": lr["resnet50"],
                                                         "shared": max(lr["effb0"], lr["resnet50"])}))
            if protocol in self.cfg.k5_same_protocols:
                for a in self.cfg.k5_same_arch:          # K5 with two branches of one architecture (control)
                    out.append(dict(protocol=protocol, arch=K5_SAME[a], lr=lr[a], seed=seed,
                                    lr_by_branch={"e": lr[a], "r": lr[a], "shared": lr[a]}))
        return out

    def stage_train(self, protocols=None, include_k5: bool | None = None) -> None:
        from .train import train_run
        if self.cache_info is None:
            self.stage_cache()
        include_k5 = self.cfg.run_k5 if include_k5 is None else include_k5
        for P in protocols or self.cfg.protocols:
            parts = self.parts(P)
            sel = self.selected_lr()
            need_sweep = "P1" not in sel and (P == "P1" or P not in sel)
            if need_sweep:
                for arch in self.cfg.archs:
                    for lr in self.cfg.lrs:
                        train_run(self.cfg, dict(protocol=P, arch=arch, lr=lr, seed=self.cfg.seeds[0]),
                                  parts, self.cache_info, self.device)
                self._select_lr(P, self.cfg.archs)
            for spec in self.specs(P):
                if is_k5(spec["arch"]) and not include_k5:
                    continue
                train_run(self.cfg, spec, parts, self.cache_info, self.device)

    # ------------------------------------------------------------ 4b two runs on one GPU
    # Peak memory at batch 64 with AMP, measured on a Colab T4 (2026-11-21);
    # replaced by the benchmark's own figures once it has run.
    PEAK_MB = {"effb0": 2900, "resnet50": 3200, "k5": 6000,
               "k5ee": 5200, "k5rr": 6800}       # same-architecture K5: estimates until measured
    CTX_MB = 600                          # CUDA context + allocator slack, per process
    PAIRS = (("effb0", "resnet50"), ("effb0", "k5"), ("resnet50", "k5"))   # what the queues can pair

    @staticmethod
    def gpu_memory_mb():
        """(total, used) MiB of GPU 0 from nvidia-smi, without opening CUDA here
        (a CUDA context in the notebook process would take memory from the workers)."""
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            total, used = (float(v) for v in out.stdout.strip().splitlines()[0].split(","))
            return total, used
        except Exception:
            return None

    def peaks_mb(self) -> dict:
        b = load_json(self.p("results", "gpu_benchmark.json"), {})
        peaks = dict(self.PEAK_MB)
        for a, r in b.get("alone", {}).items():
            if r.get("peak_mem_mb"):
                peaks[a] = float(r["peak_mem_mb"])
        return peaks

    def memory_plan(self) -> pd.DataFrame:
        """Which pairs of runs fit on this GPU together."""
        g = self.gpu_memory_mb()
        free = (g[0] - g[1]) if g else None
        pk = self.peaks_mb()
        rows = []
        for a, b in self.PAIRS + (("k5", "k5"),):
            need = pk[a] + pk[b] + 2 * self.CTX_MB
            rows.append({"pair": f"{a} + {b}", "need_mb": round(need), "free_mb": None if free is None else round(free),
                         "fits": None if free is None else bool(need <= 0.9 * free)})
        return pd.DataFrame(rows)

    def _fits_two(self) -> bool:
        g = self.gpu_memory_mb()
        if g is None:                    # no NVIDIA GPU (CPU smoke test): nothing to share
            return True
        pk = self.peaks_mb()
        k5s = ["k5"] + [K5_SAME[a] for a in self.cfg.k5_same_arch]
        need = max([pk[a] + pk[b] for a, b in self.PAIRS]
                   + [pk[a] + pk[k] for a in self.cfg.archs for k in k5s]) + 2 * self.CTX_MB
        return need <= 0.9 * (g[0] - g[1])

    def _worker_env(self) -> dict:
        from . import __file__ as pkg_init
        from .utils import SESSION_ID
        env = dict(os.environ)
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(pkg_init)))
        env.update(FBAIGI_SESSION_ID=SESSION_ID, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                   PYTHONPATH=pkg_parent + os.pathsep + env.get("PYTHONPATH", ""))
        return env

    def _launch(self, args: list, tag: str):
        import subprocess
        import sys
        out = self.p("logs", f"worker_{tag}.out")
        fh = open(out, "a", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-m", "fbaigi.worker", *args], env=self._worker_env(),
                                stdout=fh, stderr=subprocess.STDOUT)
        return proc, out, fh

    def _wait(self, procs, poll_s: float = 30, echo: bool = True, watch=()) -> list:
        """Wait for the worker processes, echoing their new lines and calling
        on_run_done for every run in `watch` that finishes; returns failures."""
        offs = {out: 0 for _, out, _ in procs}
        watch = list(watch)
        while True:
            running = [p for p, _, _ in procs if p.poll() is None]
            for s in [s for s in watch if self._is_done(s)]:
                watch.remove(s)
                self._report_done(s)
            if echo:
                for _, out, _ in procs:
                    with open(out, encoding="utf-8", errors="replace") as f:
                        f.seek(offs[out])
                        new = f.read()
                        offs[out] = f.tell()
                    for line in new.splitlines():
                        if line.strip():
                            print(f"  [{os.path.basename(out)[7:-4]}] {line}", flush=True)
            if not running:
                break
            time.sleep(poll_s)
        bad = []
        for p, out, fh in procs:
            fh.close()
            if p.returncode != 0:
                with open(out, encoding="utf-8", errors="replace") as f:
                    bad.append(f"{out} (exit code {p.returncode}):\n" + f.read()[-3000:])
        return bad

    def _merge_logs(self, procs) -> None:
        from .utils import SESSION_ID
        with open(self.p("logs", "pipeline.log"), "a", encoding="utf-8") as L:
            for _, out, _ in procs:
                with open(out, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        L.write(f"{SESSION_ID} [{os.path.basename(out)[7:-4]}] {line}")

    def _is_done(self, spec: dict) -> bool:
        """Finished and usable: done.json and its checkpoint (a done.json restored
        from paper_assets*.zip has no best.pt, so that run is trained again)."""
        from .train import run_dir
        rd = run_dir(self.cfg, spec)
        return os.path.exists(os.path.join(rd, "done.json")) and os.path.exists(os.path.join(rd, "best.pt"))

    def _pending(self, specs: list) -> list:
        return [s for s in specs if not self._is_done(s)]

    def _report_done(self, spec: dict) -> None:
        if self.on_run_done is not None:
            try:
                self.on_run_done(spec)
            except Exception as e:                  # a failed download must not stop training
                log(f"on_run_done failed for {spec}: {e!r}")

    def _finished_runs(self) -> list:
        out = []
        for f in glob.glob(os.path.join(self.cfg.work_dir, "runs", "*", "*", "done.json")):
            d = load_json(f, {})
            if d.get("spec") and d.get("train_time_s"):
                out.append(d)
        return out

    def estimate_run_s(self, spec: dict):
        """Expected seconds for a run: the median duration of finished runs of
        the same architecture (same protocol if there are any), otherwise the
        GPU benchmark with max_epochs epochs; None when nothing is known."""
        done = [d for d in self._finished_runs() if d["spec"]["arch"] == spec["arch"]]
        same = [d for d in done if d["spec"]["protocol"] == spec["protocol"]]
        if same or done:
            return float(np.median([d["train_time_s"] for d in (same or done)]))
        if spec["arch"] in ("k5ee", "k5rr"):       # none run yet: about two runs of that single network
            e = self.estimate_run_s(dict(spec, arch="effb0" if spec["arch"] == "k5ee" else "resnet50"))
            return None if e is None else 2.0 * e
        b = load_json(self.p("results", "gpu_benchmark.json"), {})
        r = b.get("alone", {}).get(spec["arch"], {}).get("img_per_s")
        if not r:
            return None
        parts = self.parts(spec["protocol"])
        return self.cfg.max_epochs * (len(parts["train"]) / r + len(parts["valA"]) / (3 * r))

    def _fits(self, spec: dict, slowdown: float = 1.0) -> bool:
        if self.deadline is None:
            return True
        est = self.estimate_run_s(spec)
        return est is None or time.time() + est * slowdown <= self.deadline

    def _budget_queue(self, queue: list, slowdown: float) -> list:
        """The runs of a queue that end before the deadline, in order."""
        if self.deadline is None:
            return queue
        out, t = [], time.time()
        for s in queue:
            est = self.estimate_run_s(s)
            t += 0.0 if est is None else est * slowdown
            if t > self.deadline:
                break
            out.append(s)
        return out

    def _train_one(self, spec: dict, parts: dict) -> bool:
        """Train one run unless it is done; False if it would not end before the deadline."""
        from .train import train_run
        if self._is_done(spec):
            return True
        if not self._fits(spec):
            return False
        train_run(self.cfg, spec, parts, self.cache_info, self.device)
        self._report_done(spec)
        return True

    def run_bundle(self, spec: dict) -> str:
        """Small zip with what a later Colab session needs from one finished run
        (done.json, best.pt, the learning-rate choice), for working without Drive."""
        import zipfile
        from .train import run_dir
        rd = run_dir(self.cfg, spec)
        rel = os.path.relpath(rd, self.cfg.work_dir)                     # runs/P1/effb0_lr0.0001_s0
        out = self.p("bundles", "fbaigi_progress_" + "_".join(rel.split(os.sep)[1:]) + ".zip")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for f in ("done.json", "best.pt"):
                if os.path.exists(os.path.join(rd, f)):
                    z.write(os.path.join(rd, f), os.path.join(rel, f))
            for name in ("selected_lr.json", "gpu_benchmark.json"):
                f = self.p("results", name)
                if os.path.exists(f):
                    z.write(f, os.path.join("results", name))
        return out

    @staticmethod
    def two_queues(specs: list) -> list:
        """Single models in one queue and the K5 runs in the other, so two K5
        (6 GB each) never share the GPU; without K5, EfficientNet-B0 runs next
        to ResNet-50 runs."""
        k5 = [s for s in specs if is_k5(s["arch"])]
        singles = [s for s in specs if not is_k5(s["arch"])]
        if k5:
            return [singles, k5]
        return [[s for s in singles if s["arch"] == "effb0"], [s for s in singles if s["arch"] != "effb0"]]

    def _run_parallel(self, protocol: str, queues: list, tag: str) -> None:
        cfg_path = self.cfg.save()
        b = load_json(self.p("results", "gpu_benchmark.json"), {})
        slowdown = 2.0 / max(b.get("mean_gain", 2.0), 1.0)     # each run is slower while sharing the GPU
        procs, watch = [], []
        for i, q in enumerate(queues):
            q = self._budget_queue(self._pending(q), slowdown)
            watch += q
            if not q:
                continue
            qp = self.p("logs", f"queue_{tag}_{i}.json")
            atomic_json(q, qp)
            log(f"process {i + 1}: " + ", ".join(f"{s['arch']} lr={s['lr']:g} seed={s['seed']}" for s in q))
            procs.append(self._launch(["train", "--config", cfg_path, "--protocol", protocol, "--specs", qp,
                                       "--num-workers", "1"], f"{tag}_{i}"))
        if not procs:
            return
        bad = self._wait(procs, watch=watch)
        self._merge_logs(procs)
        if bad:      # e.g. out of memory: the runs left over continue one at a time below
            log("a training process stopped; unfinished runs continue one at a time:\n" + "\n".join(bad))

    def decide_parallel(self, mode="auto") -> bool:
        mode = {"on": True, True: True, "off": False, False: False}.get(mode, "auto")
        if mode is False:
            return False
        if mode == "auto":
            b = load_json(self.p("results", "gpu_benchmark.json"), {})
            if not b.get("recommend_parallel"):
                log("training one run at a time" + ("" if b else " (no GPU benchmark yet)"))
                return False
        if not self._fits_two():
            log("not enough free GPU memory for two training processes; one at a time")
            return False
        log("training two runs at a time on the GPU")
        return True

    def stage_train_scheduled(self, protocol: str, mode="auto") -> bool:
        """Same runs as stage_train, in two phases (learning-rate sweep, then
        the selected learning rate for every seed); each phase can use two
        processes on the GPU.  Runs that a process leaves unfinished (it was
        stopped, or ran out of memory) are finished here one at a time, so the
        results never depend on the mode.  With a deadline, runs that would end
        after it are left for the next session.  Returns True when every run of
        the protocol is done."""
        if self.cache_info is None:
            self.stage_cache()
        parallel = self.decide_parallel(mode)
        parts = self.parts(protocol)
        sel = self.selected_lr()
        if "P1" not in sel and (protocol == "P1" or protocol not in sel):
            sweep = {a: [dict(protocol=protocol, arch=a, lr=lr, seed=self.cfg.seeds[0]) for lr in self.cfg.lrs]
                     for a in self.cfg.archs}
            if parallel:
                self._run_parallel(protocol, list(sweep.values()), f"{protocol}_A")
            ok = [self._train_one(s, parts) for s in itertools.chain(*sweep.values())]
            if not all(ok):
                self._log_left(protocol, list(itertools.chain(*sweep.values())))
                return False
            self._select_lr(protocol, self.cfg.archs)
        specs = [s for s in self.specs(protocol) if self.cfg.run_k5 or s["arch"] != "k5"]
        if parallel and len(self._pending(specs)) > 1:
            self._run_parallel(protocol, self.two_queues(specs), f"{protocol}_B")
        ok = [self._train_one(s, parts) for s in specs]
        if not all(ok):
            self._log_left(protocol, specs)
            return False
        return True

    def _log_left(self, protocol: str, specs: list) -> None:
        left = self._pending(specs)
        log(f"{protocol}: session time limit reached; {len(left)} runs left for the next session: "
            + ", ".join(f"{s['arch']} lr={s['lr']:g} seed={s['seed']}" for s in left))

    def benchmark(self, seconds: float = 30, protocol: str = "P1") -> dict:
        """Measure training speed on this GPU: each architecture alone, then
        pairs side by side.  gain = sum over the pair of (speed together /
        speed alone); above 1 the pair does more work per hour than one run at
        a time.  Two processes are recommended when every pair gains >= 15 %."""
        if self.cache_info is None:
            self.stage_cache()
        cfg_path = self.cfg.save()
        root = self.p("logs", "bench", "x")[:-2]
        archs = list(self.cfg.archs) + (["k5"] if self.cfg.run_k5 else [])

        def run(group: list, nw: int) -> list:
            tag = "+".join(group)
            barrier = os.path.join(root, f"barrier_{tag}_{time.time():.0f}")
            procs, outs = [], []
            for a in group:
                o = os.path.join(root, f"{tag}__{a}.json")
                if os.path.exists(o):
                    os.remove(o)
                procs.append(self._launch(["bench", "--config", cfg_path, "--protocol", protocol, "--arch", a,
                                           "--seconds", str(seconds), "--barrier", barrier, "--n", str(len(group)),
                                           "--out", o, "--num-workers", str(nw)], f"bench_{tag}_{a}"))
                outs.append(o)
            bad = self._wait(procs, poll_s=3, echo=False)
            if bad:
                raise RuntimeError("benchmark failed:\n" + "\n".join(bad))
            return [load_json(o) for o in outs]

        alone = {}
        for a in archs:
            alone[a] = run([a], self.cfg.num_workers)[0]
            log(f"benchmark {a} alone: {alone[a]['img_per_s']:.0f} img/s"
                + (f", peak {alone[a]['peak_mem_mb']:.0f} MB" if alone[a].get("peak_mem_mb") else ""))
        pairs = {}
        for a, b in [p for p in self.PAIRS if p[0] in archs and p[1] in archs and p != ("effb0", "k5")]:
            ra, rb = run([a, b], 1)
            gain = ra["img_per_s"] / alone[a]["img_per_s"] + rb["img_per_s"] / alone[b]["img_per_s"]
            pairs[f"{a}+{b}"] = {"img_per_s": {a: ra["img_per_s"], b: rb["img_per_s"]}, "gain": gain}
            log(f"benchmark {a} + {b} together: {ra['img_per_s']:.0f} + {rb['img_per_s']:.0f} img/s, gain {gain:.2f}")
        gains = [v["gain"] for v in pairs.values()]
        res = {"seconds": seconds, "alone": alone, "pairs": pairs,
               "recommend_parallel": bool(gains) and min(gains) >= 1.15,
               "mean_gain": float(np.mean(gains)) if gains else 1.0,
               "gpu_memory_mb": self.gpu_memory_mb(), "env": env_info()}
        atomic_json(res, self.p("results", "gpu_benchmark.json"))
        res["plan"] = self.time_plan(res)
        atomic_json(res, self.p("results", "gpu_benchmark.json"))
        return res

    def time_plan(self, bench: dict) -> list:
        """Hours of training per protocol from the measured speeds, for runs
        that stop early (6 epochs) and for runs that use all max_epochs."""
        r = {a: v["img_per_s"] for a, v in bench["alone"].items()}
        gain = bench["mean_gain"] if bench.get("recommend_parallel") else 1.0
        out = []
        for P in self.cfg.protocols:
            parts = self.parts(P)
            n_tr, n_va = len(parts["train"]), len(parts["valA"])
            runs = []
            if P == "P1" or "P1" not in self.cfg.protocols:         # learning-rate sweep at seed 0
                runs += [a for a in self.cfg.archs for _ in self.cfg.lrs]
                runs += [a for _ in self.cfg.seeds[1:] for a in self.cfg.archs]
            else:                                                     # P2 reuses the P1 learning rates
                runs += [a for _ in self.cfg.seeds for a in self.cfg.archs]
            if self.cfg.run_k5:
                runs += ["k5"] * len(self.cfg.seeds)
            n_runs = len(runs)
            if P in self.cfg.k5_same_protocols:          # same-architecture K5: about two runs of that network
                n_runs += len(self.cfg.k5_same_arch) * len(self.cfg.seeds)
                runs += [a for a in self.cfg.k5_same_arch for _ in range(2 * len(self.cfg.seeds))]
            epoch_h = sum((n_tr / r[a] + n_va / (3 * r[a])) / 3600 for a in runs if a in r)
            for ep in (6, self.cfg.max_epochs):
                out.append({"protocol": P, "runs": n_runs, "epochs": ep,
                            "hours_one_at_a_time": round(epoch_h * ep, 2),
                            "hours_planned": round(epoch_h * ep / gain, 2)})
        return out

    def training_summary(self) -> pd.DataFrame:
        rows = []
        for f in sorted(glob.glob(os.path.join(self.cfg.work_dir, "runs", "*", "*", "done.json"))):
            d = load_json(f)
            s = d["spec"]
            rows.append({"protocol": s["protocol"], "arch": s["arch"], "lr": s["lr"], "seed": s["seed"],
                         "best_valA_auc": d["best_val_auc"], "best_epoch": d["best_epoch"],
                         "epochs": d["epochs_run"], "early_stop": d["stopped_early"],
                         "minutes": d["train_time_s"] / 60, "img_per_s": d["mean_imgs_per_s"],
                         "sessions": d["n_sessions"], "params": d["n_params"],
                         "peak_gpu_mb": d["peak_gpu_mem_mb"]})
        t = pd.DataFrame(rows)
        if len(t):
            t.to_csv(self.p("tables", "training_runs.csv"), index=False)
        return t

    # ------------------------------------------------------------ 5 infer
    def preds_path(self, spec):
        from .train import run_name
        return self.p("preds", spec["protocol"], run_name(spec) + ".npz")

    def stage_infer(self, protocols=None) -> None:
        from .train import load_best, make_loader, predict, run_dir
        if self.cache_info is None:
            self.stage_cache()
        for P in protocols or self.cfg.protocols:
            parts = self.parts(P)
            for spec in self.specs(P):
                out_p = self.preds_path(spec)
                if os.path.exists(out_p):
                    continue
                if not os.path.exists(os.path.join(run_dir(self.cfg, spec), "done.json")):
                    log(f"infer: {P}/{spec['arch']} seed {spec['seed']} not trained yet, skipped")
                    continue
                model = load_best(self.cfg, spec, self.device)
                feats = not is_k5(spec["arch"])
                splits = (("train",) if feats and self.cfg.store_train_features else ()) + SPLITS
                res = {}
                for s in splits:
                    dl = make_loader(self.cfg, self.cache_info, parts[s], train=False)
                    o = predict(model, dl, self.device, self.cfg.amp, features=feats)
                    res[f"{s}_cidx"] = parts[s]["cidx"].values
                    for k, v in o.items():
                        res[f"{s}_{k}"] = v
                np.savez(out_p, **res)
                log(f"infer: wrote {out_p}")
                del model

    def load_preds(self, spec) -> dict | None:
        p = self.preds_path(spec)
        if not os.path.exists(p):
            return None
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    # ------------------------------------------------------------ 6 evaluate
    def stage_evaluate(self, protocols=None) -> dict:
        cfg = self.cfg
        allres = load_json(self.p("results", "results.json"), {})
        for P in protocols or cfg.protocols:
            r = self._evaluate_protocol(P)
            if r is not None:
                allres[P] = r
                atomic_json(allres, self.p("results", "results.json"))
        return allres

    def _evaluate_protocol(self, P: str) -> dict | None:
        cfg = self.cfg
        parts = self.parts(P)
        specs = self.specs(P)
        by = {(s["arch"], s["seed"]): s for s in specs}
        y = {s: parts[s]["label"].values.astype(np.float64) for s in SPLITS}
        phi = {s: parts[s][cfg.k6_features].values.astype(np.float64) for s in SPLITS}
        test = parts["test"]
        seen = data.seen_mask(test, P, cfg.fake_generators(P))
        subsets = {"all": np.ones(len(test), bool)}
        if P != "P1":
            subsets["unseen"] = ~seen | (test["label"].values == 0)
            subsets["seen"] = seen
        # every P2 (P2b) number in the paper is on real + unseen-generator images; the strata and
        # pair diversity below use the same images (P1: the whole test set)
        main = subsets["unseen"] if P != "P1" else subsets["all"]
        margin = (cfg.h1_min_gain if P == "P1" else cfg.h2_min_gain) / 100.0
        seeds_done, per_seed, probs_test, thr_all, params_all = [], {}, {}, {}, {}
        for seed in cfg.seeds:
            pe, pr = self.load_preds(by[("effb0", seed)]), self.load_preds(by[("resnet50", seed)])
            if pe is None or pr is None:
                log(f"evaluate {P}: seed {seed} missing predictions, skipped")
                continue
            for s in SPLITS:
                assert np.array_equal(pe[f"{s}_cidx"], parts[s]["cidx"].values), "index mismatch"
            S = {s: {"y": y[s], "zE": pe[f"{s}_logit"].astype(np.float64),
                     "zR": pr[f"{s}_logit"].astype(np.float64), "phi": phi[s]} for s in SPLITS}
            k4 = None
            if "train_feat" in pe and "train_feat" in pr:
                F = {s: np.hstack([pe[f"{s}_feat"], pr[f"{s}_feat"]]) for s in ("train",) + SPLITS}
                k4, k4info = fusion.train_k4(F["train"], parts["train"]["label"].values, F["valA"],
                                             y["valA"], {s: F[s] for s in SPLITS}, cfg, seed)
            k5 = None
            if cfg.run_k5 and ("k5", seed) in by:
                p5 = self.load_preds(by[("k5", seed)])
                if p5 is not None:
                    k5 = {s: p5[f"{s}_logit"].astype(np.float64) for s in SPLITS}
            fz = fusion.fuse_pair(S, cfg, k4, k5, seed)
            methods = list(fz["prob"].keys())
            thr = {m: metrics.best_threshold(y["valB"], fz["prob"][m]["valB"])[0] for m in methods}
            res = {"test": {}, "valA_BA": {}, "sel_auc": fz["sel_auc"],
                   "params": {k: v for k, v in fz["params"].items() if k != "K6_alpha"}}
            for m in methods:
                res["valA_BA"][m] = metrics.balanced_accuracy(y["valA"], fz["prob"][m]["valA"] > thr[m])
                res["test"][m] = {sub: metrics.all_metrics(y["test"][msk], fz["prob"][m]["test"][msk], thr[m])
                                  for sub, msk in subsets.items()}
            res["C1"] = "E" if fz["sel_auc"]["E"] >= fz["sel_auc"]["R"] else "R"
            per_seed[seed] = res
            probs_test[seed] = {m: fz["prob"][m]["test"] for m in methods}
            probs_test[seed]["K6_alpha"] = fz["params"]["K6_alpha"]["test"]
            thr_all[seed] = thr
            params_all[seed] = {**{k: v for k, v in fz["params"].items() if k != "K6_alpha"}, "thr": thr}
            seeds_done.append(seed)
            log(f"evaluate {P} seed {seed}: " + ", ".join(
                f"{m}={res['test'][m]['all']['BA']:.4f}" for m in methods))
        if not seeds_done:
            return None
        methods = [m for m in ["E", "R"] + fusion.METHODS + fusion.CONTROLS if m in probs_test[seeds_done[0]]]
        k_methods = [m for m in fusion.METHODS if m in methods]
        out = {"protocol": P, "analysis_version": ANALYSIS_VERSION, "train_generators": cfg.fake_generators(P),
               "seeds": seeds_done, "methods": methods, "per_seed": per_seed,
               "n_test": int(len(test)), "subsets": {k: int(v.sum()) for k, v in subsets.items()}}

        # ---- summary mean +- sd over seeds
        summ = {}
        for sub in subsets:
            summ[sub] = {}
            for m in methods:
                summ[sub][m] = {}
                for k in ("BA", "BA05", "AUC", "TPR", "TNR", "ACC", "F1", "ECE", "NLL"):
                    v = [per_seed[s]["test"][m][sub][k] for s in seeds_done]
                    summ[sub][m][k] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
        out["summary"] = summ

        # ---- selection of K* on val-B (mean OOF AUC over seeds), C1 per seed
        sel_mean = {m: float(np.mean([per_seed[s]["sel_auc"][m] for s in seeds_done]))
                    for m in k_methods}
        k_star = max(sel_mean, key=sel_mean.get)
        out["selection"] = {"valB_auc_mean": sel_mean, "k_star": k_star,
                            "C1_per_seed": {s: per_seed[s]["C1"] for s in seeds_done}}

        # ---- tests vs C1 (per seed, Holm over the K methods), bootstrap over seeds
        tests = {}
        for sub, msk in subsets.items():
            yy = y["test"][msk]
            tests[sub] = {"per_seed": {}, "bootstrap": {}}
            for s in seeds_done:
                c1 = per_seed[s]["C1"]
                p_c1 = probs_test[s][c1][msk]
                c_c1 = (p_c1 > thr_all[s][c1]) == yy.astype(bool)
                row = {}
                for m in k_methods:
                    pm = probs_test[s][m][msk]
                    c_m = (pm > thr_all[s][m]) == yy.astype(bool)
                    row[m] = {**stats.mcnemar_exact(c_m, c_c1),
                              "delong": stats.delong(yy, pm, p_c1)}
                adj = stats.holm([row[m]["p"] for m in k_methods])
                for m, a in zip(k_methods, adj):
                    row[m]["p_holm"] = float(a)
                # E vs R directly (requirement 1)
                c_e = (probs_test[s]["E"][msk] > thr_all[s]["E"]) == yy.astype(bool)
                c_r = (probs_test[s]["R"][msk] > thr_all[s]["R"]) == yy.astype(bool)
                row["E_vs_R"] = {**stats.mcnemar_exact(c_e, c_r),
                                 "delong": stats.delong(yy, probs_test[s]["E"][msk], probs_test[s]["R"][msk])}
                tests[sub]["per_seed"][s] = row
            for m in k_methods:
                pa = [probs_test[s][m][msk] > thr_all[s][m] for s in seeds_done]
                pb = [probs_test[s][per_seed[s]["C1"]][msk] > thr_all[s][per_seed[s]["C1"]] for s in seeds_done]
                sa = [probs_test[s][m][msk] for s in seeds_done]
                sb = [probs_test[s][per_seed[s]["C1"]][msk] for s in seeds_done]
                tests[sub]["bootstrap"][m] = stats.bootstrap_delta(
                    yy, pa, pb, sa, sb, n_boot=cfg.n_boot, seed=0, alpha=cfg.alpha, margin=margin)
            tests[sub]["n_seeds_sig"] = {
                m: int(sum(tests[sub]["per_seed"][s][m]["p_holm"] < cfg.alpha
                           and tests[sub]["bootstrap"][m]["dBA"] > 0 for s in seeds_done))
                for m in k_methods}
            tests[sub]["controls"] = self._control_tests(yy, msk, seeds_done, per_seed, probs_test,
                                                         thr_all, methods, margin)
        out["tests"] = tests

        # ---- same-architecture pairs (C2) vs cross-architecture pair, all with K1
        out["pairs"] = self._pairs(P, by, y, subsets, seeds_done, probs_test, thr_all, main, parts)

        # ---- strata: generator and JPEG quality
        out["per_generator"] = self._per_generator(test, y["test"], probs_test, thr_all, methods, seeds_done)
        out["per_qf"] = self._per_qf(test, y["test"], probs_test, thr_all, methods, seeds_done, main)
        out["diversity_by_qf"] = self._diversity_by(test, y["test"], probs_test, thr_all, seeds_done, "qf", main)
        out["diversity_by_generator"] = self._diversity_by(test, y["test"], probs_test, thr_all,
                                                           seeds_done, "generator", main)
        out["hypothesis"] = self._hypothesis(P, out, per_seed, seeds_done)

        # ---- arrays for the figures
        arr = {"y": y["test"], "qf": test["qf"].to_numpy(dtype=np.float64),
               "generator": np.array(test["generator"].astype(str).tolist(), dtype=str), "seen": seen}
        for s in seeds_done:
            for m, v in probs_test[s].items():
                arr[f"s{s}_{m}"] = v
            for m, t in thr_all[s].items():
                arr[f"s{s}_{m}_thr"] = np.array([t])
        np.savez(self.p("results", f"{P}_test_arrays.npz"), **arr)
        atomic_json({str(s): params_all[s] for s in seeds_done}, self.p("results", f"{P}_fusion_params.json"))
        return out

    def _control_tests(self, yy, msk, seeds, per_seed, probs_test, thr_all, methods, margin) -> dict:
        """Controls outside the Holm family of K1-K6: K6c (K6 with a constant
        gate, v = 0) against C1, and K6 against K6c (does the JPEG-dependent
        weight add anything to a constant weight?)."""
        cfg = self.cfg
        yb = yy.astype(bool)

        def dec(s, m):
            return probs_test[s][m][msk] > thr_all[s][m]

        out = {}
        for m in [c for c in fusion.CONTROLS if c in methods]:
            c1 = {s: per_seed[s]["C1"] for s in seeds}
            out[m] = {"vs_C1": stats.bootstrap_delta(
                          yy, [dec(s, m) for s in seeds], [dec(s, c1[s]) for s in seeds],
                          [probs_test[s][m][msk] for s in seeds], [probs_test[s][c1[s]][msk] for s in seeds],
                          n_boot=cfg.n_boot, seed=0, alpha=cfg.alpha, margin=margin),
                      "mcnemar_vs_C1": {s: stats.mcnemar_exact(dec(s, m) == yb, dec(s, c1[s]) == yb)
                                        for s in seeds}}
        if "K6" in methods and "K6c" in methods:
            out["K6_vs_K6c"] = {
                "bootstrap": stats.bootstrap_delta(
                    yy, [dec(s, "K6") for s in seeds], [dec(s, "K6c") for s in seeds],
                    [probs_test[s]["K6"][msk] for s in seeds], [probs_test[s]["K6c"][msk] for s in seeds],
                    n_boot=cfg.n_boot, seed=0, alpha=cfg.alpha),
                "mcnemar": {s: stats.mcnemar_exact(dec(s, "K6") == yb, dec(s, "K6c") == yb) for s in seeds},
                "delong": {s: stats.delong(yy, probs_test[s]["K6"][msk], probs_test[s]["K6c"][msk]) for s in seeds}}
        return out

    def _pairs(self, P, by, y, subsets, seeds_done, probs_test, thr_all, main=None, parts=None) -> dict:
        """The mixed-architecture pair (E+R) against the two same-architecture
        pairs (E+E, R+R) under the same fusion rules: K1 for every pair and, as
        controls for the learned methods, K3 (stacking fitted on val-B), K4
        (frozen-feature fusion trained on the training set) and K5 (end to end,
        runs k5ee / k5rr) where their inputs exist.  E+E and R+R combine two
        seeds of one network (seed pairs 0-1, 0-2, 1-2); a same-architecture K5
        is one jointly trained model per seed.  "deltas" holds the paired
        bootstrap of BA(E+R) minus BA(same-architecture pair) for each rule."""
        from .calibrate import fit_temperature
        cfg = self.cfg
        seeds = seeds_done
        mm = np.ones(len(y["test"]), bool) if main is None else np.asarray(main, bool)
        if len(seeds) < 2:
            return {}
        Z, feats = {}, {}
        for arch in cfg.archs:
            for s in seeds:
                pr = self.load_preds(by[(arch, s)])
                T = fit_temperature(pr["valB_logit"], y["valB"])
                Z[(arch, s)] = {sp: pr[f"{sp}_logit"].astype(np.float64) / T for sp in SPLITS}
                if all(f"{sp}_feat" in pr for sp in ("train",) + SPLITS):
                    feats[(arch, s)] = {sp: pr[f"{sp}_feat"] for sp in ("train",) + SPLITS}
        cal = {k: {sp: metrics.sigmoid(v) for sp, v in z.items()} for k, z in Z.items()}
        yy = y["test"].astype(bool)[mm]

        def row(seeds_, p_valB, p_test, thr=None, diversity=None):
            if thr is None:
                thr, _ = metrics.best_threshold(y["valB"], p_valB)
            r = {"seeds": [int(v) for v in seeds_], "thr": float(thr), "prob_test": p_test,
                 "metrics": {sub: metrics.all_metrics(y["test"][m], p_test[m], thr) for sub, m in subsets.items()}}
            if diversity is not None:
                r["diversity"] = diversity
            return r

        pairs = list(itertools.combinations(seeds, 2))   # 3 seeds -> 0-1, 0-2, 1-2
        res = {}
        for arch, tag in (("effb0", "EE"), ("resnet50", "RR")):
            rules = {"K1": [], "K3": [], "K4": [], "K5": []}
            for a, b in pairs:
                pa_, pb_ = cal[(arch, a)], cal[(arch, b)]
                ta, _ = metrics.best_threshold(y["valB"], pa_["valB"])
                tb, _ = metrics.best_threshold(y["valB"], pb_["valB"])
                div = stats.pair_diversity((pa_["test"][mm] > ta) == yy, (pb_["test"][mm] > tb) == yy)
                rules["K1"].append(row((a, b), 0.5 * (pa_["valB"] + pb_["valB"]),
                                       0.5 * (pa_["test"] + pb_["test"]), diversity=div))
                m3 = fusion.fit_k3(Z[(arch, a)]["valB"], Z[(arch, b)]["valB"], y["valB"])
                p3 = {sp: metrics.sigmoid(fusion.k3_logit(m3, Z[(arch, a)][sp], Z[(arch, b)][sp])) for sp in SPLITS}
                rules["K3"].append(row((a, b), p3["valB"], p3["test"]))
                if parts is not None and (arch, a) in feats and (arch, b) in feats:
                    F = {sp: np.hstack([feats[(arch, a)][sp], feats[(arch, b)][sp]]) for sp in ("train",) + SPLITS}
                    k4, _ = fusion.train_k4(F["train"], parts["train"]["label"].values, F["valA"], y["valA"],
                                            {sp: F[sp] for sp in SPLITS}, cfg, 10 * int(a) + int(b))
                    T4 = fit_temperature(k4["valB"], y["valB"])
                    rules["K4"].append(row((a, b), metrics.sigmoid(k4["valB"] / T4), metrics.sigmoid(k4["test"] / T4)))
            for s in seeds:                              # same-architecture K5, one model per seed
                if (K5_SAME[arch], s) in by:
                    p5 = self.load_preds(by[(K5_SAME[arch], s)])
                    if p5 is not None:
                        z5 = {sp: p5[f"{sp}_logit"].astype(np.float64) for sp in SPLITS}
                        T5 = fit_temperature(z5["valB"], y["valB"])
                        rules["K5"].append(row((s, s), metrics.sigmoid(z5["valB"] / T5), metrics.sigmoid(z5["test"] / T5)))
            res[tag] = {k: v for k, v in rules.items() if v}
        er = {"K1": [], "K3": [], "K4": [], "K5": []}
        for s in seeds:
            div = stats.pair_diversity((probs_test[s]["E"][mm] > thr_all[s]["E"]) == yy,
                                       (probs_test[s]["R"][mm] > thr_all[s]["R"]) == yy)
            for rule in er:
                if rule in probs_test[s]:
                    er[rule].append(row((s, s), None, probs_test[s][rule], thr=thr_all[s][rule],
                                        diversity=div if rule == "K1" else None))
        res["ER"] = {k: v for k, v in er.items() if v}

        summ = {}
        for tag, rules in res.items():
            summ[tag] = {}
            for rule, rows_ in rules.items():
                for sub in subsets:
                    v = [r["metrics"][sub]["BA"] for r in rows_]
                    key = f"BA_{sub}" if rule == "K1" else f"BA_{sub}_{rule}"
                    summ[tag][key] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
            div_rows = [r["diversity"] for r in rules.get("K1", []) if "diversity" in r]
            for k in ("Q", "disagreement", "oracle", "oracle_gain"):
                summ[tag][k] = float(np.mean([d[k] for d in div_rows])) if div_rows else float("nan")
        deltas = {}
        ym = y["test"][mm]
        for tag in ("EE", "RR"):
            for rule in ("K1", "K3", "K4", "K5"):
                A, B = res["ER"].get(rule, []), res.get(tag, {}).get(rule, [])
                if A and B:
                    deltas[f"ER-{tag}_{rule}"] = stats.bootstrap_delta_groups(
                        ym, [r["prob_test"][mm] > r["thr"] for r in A], [r["prob_test"][mm] > r["thr"] for r in B],
                        [r["prob_test"][mm] for r in A], [r["prob_test"][mm] for r in B],
                        n_boot=cfg.n_boot, seed=0, alpha=cfg.alpha)
        rows_out = {tag: {rule: [{k: v for k, v in r.items() if k != "prob_test"} for r in rows_]
                          for rule, rows_ in rules.items()} for tag, rules in res.items()}
        return {"rows": rows_out, "summary": summ, "deltas": deltas}

    def _per_generator(self, test, yt, probs, thr, methods, seeds) -> dict:
        out = {}
        for g in data.ALL_SOURCES:
            m = (test["generator"] == g).values
            if not m.any():
                continue
            out[g] = {"n": int(m.sum()), "label": int(yt[m][0])}
            for meth in methods:
                v = []
                for s in seeds:
                    pred = probs[s][meth][m] > thr[s][meth]
                    v.append(pred.mean() if yt[m][0] == 1 else (~pred).mean())
                out[g][meth] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
        return out

    def _qf_bin(self, qf):
        b = self.cfg.qf_bins
        return np.clip(np.digitize(qf, b[1:-1]), 0, len(b) - 2)

    def qf_labels(self):
        b = self.cfg.qf_bins
        return [f"<{b[1]}"] + [f"{b[i]}-{b[i + 1] - 1}" for i in range(1, len(b) - 2)] + [f">={b[-2]}"]

    def _per_qf(self, test, yt, probs, thr, methods, seeds, mask=None) -> dict:
        bins = self._qf_bin(test["qf"].values)
        sel = np.ones(len(yt), bool) if mask is None else np.asarray(mask, bool)
        out = {"labels": self.qf_labels(), "bins": []}
        for b in range(len(self.cfg.qf_bins) - 1):
            m = (bins == b) & sel
            row = {"bin": out["labels"][b], "n_real": int((m & (yt == 0)).sum()),
                   "n_ai": int((m & (yt == 1)).sum())}
            for meth in methods:
                v = [metrics.balanced_accuracy(yt[m], probs[s][meth][m] > thr[s][meth]) for s in seeds] \
                    if m.any() else [np.nan]
                row[meth] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
            if m.any():
                row["alpha_mean"] = float(np.mean([probs[s]["K6_alpha"][m].mean() for s in seeds]))
            out["bins"].append(row)
        return out

    def _diversity_by(self, test, yt, probs, thr, seeds, by: str, mask=None) -> dict:
        keys = self._qf_bin(test["qf"].values) if by == "qf" else test["generator"].values
        names = self.qf_labels() if by == "qf" else None
        sel = np.ones(len(yt), bool) if mask is None else np.asarray(mask, bool)
        out = {}
        for k in np.unique(keys[sel]):
            m = (keys == k) & sel
            yy = yt[m].astype(bool)
            rows = [stats.pair_diversity((probs[s]["E"][m] > thr[s]["E"]) == yy,
                                         (probs[s]["R"][m] > thr[s]["R"]) == yy) for s in seeds]
            name = names[int(k)] if names else str(k)
            with warnings.catch_warnings():            # Q is undefined when a stratum has no errors
                warnings.simplefilter("ignore", RuntimeWarning)
                out[name] = {q: float(np.nanmean([r[q] for r in rows]))
                             for q in ("Q", "disagreement", "oracle", "oracle_gain")}
            out[name]["n"] = int(m.sum())
        return out

    def _hypothesis(self, P, out, per_seed, seeds) -> dict:
        cfg = self.cfg
        sub = "unseen" if P != "P1" else "all"
        gain_needed = cfg.h1_min_gain if P == "P1" else cfg.h2_min_gain
        k = out["selection"]["k_star"]
        boot = out["tests"][sub]["bootstrap"][k]
        n_sig = sum(out["tests"][sub]["per_seed"][s][k]["p_holm"] < cfg.alpha for s in seeds)
        c1_counts = pd.Series([per_seed[s]["C1"] for s in seeds]).value_counts()
        better = c1_counts.index[0]
        same_tag = "EE" if better == "E" else "RR"
        pairs = out.get("pairs", {}).get("summary", {})
        cross = pairs.get("ER", {}).get(f"BA_{sub}", [np.nan])[0]
        same = pairs.get(same_tag, {}).get(f"BA_{sub}", [np.nan])[0]
        c1_valA = float(np.mean([per_seed[s]["valA_BA"][per_seed[s]["C1"]] for s in seeds]))
        crit = {"gain_pts": 100 * boot["dBA"], "gain_needed_pts": gain_needed,
                "a_holm_seeds": int(n_sig), "a_needed": int(np.ceil(2 * len(seeds) / 3)),
                "b_ci_pts": [100 * boot["dBA_lo"], 100 * boot["dBA_hi"]],
                "c_cross_pair_BA": cross, "c_same_pair_BA": same, "c_same_pair": same_tag,
                # reported beside the prespecified rule: bootstrap p of dBA = 0, and whether the
                # whole CI lies above the practical margin
                "p_boot": boot.get("dBA_p"),
                "ci_lower_above_margin": bool(100 * boot["dBA_lo"] >= gain_needed)}
        ok = (crit["gain_pts"] >= gain_needed and n_sig >= crit["a_needed"]
              and boot["dBA_lo"] > 0 and cross > same)
        verdict = "supported" if ok else "rejected"
        if P == "P1" and c1_valA >= cfg.ceiling_ba:
            verdict = "untestable_ceiling"
        return {"name": {"P1": "H1", "P2": "H2"}.get(P, f"H2 on {P} (exploratory)"),
                "prespecified": P in ("P1", "P2"), "subset": sub, "k_star": k,
                "C1_valA_BA": c1_valA, "criteria": crit, "verdict": verdict}

    # ------------------------------------------------------------ 7 cost
    def stage_cost(self) -> dict:
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        from .models import build_model, count_params
        cfg = self.cfg
        res = {}
        dev = self.device
        c = cfg.crop_size
        for arch in ("effb0", "resnet50", "k5"):
            m = build_model(arch, cfg).eval()
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                m(torch.randn(1, 3, c, c))
            r = {"params": count_params(m), "gmacs": fc.get_total_flops() / 2e9}
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            x1 = torch.randn(1, 3, c, c)
            with torch.no_grad():
                for _ in range(3):
                    m(x1)
                t = time.time()
                n_cpu = 5 if cfg.smoke else 20
                for _ in range(n_cpu):
                    m(x1)
            r["cpu_ms_per_img"] = 1000 * (time.time() - t) / n_cpu
            if dev.type == "cuda":
                mg = m.to(dev).to(memory_format=torch.channels_last)
                xb = torch.randn(cfg.eval_batch_size, 3, c, c, device=dev).contiguous(
                    memory_format=torch.channels_last)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp):
                    for _ in range(5):
                        mg(xb)
                    torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(20):
                        mg(xb)
                    torch.cuda.synchronize()
                    r["gpu_img_per_s"] = 20 * cfg.eval_batch_size / (time.time() - t)
                    xs = xb[:1]
                    for _ in range(10):
                        mg(xs)
                    torch.cuda.synchronize()
                    t = time.time()
                    for _ in range(100):
                        mg(xs)
                    torch.cuda.synchronize()
                    r["gpu_ms_per_img_b1"] = 1000 * (time.time() - t) / 100
                mg.cpu()
            res[arch] = r
            log(f"cost {arch}: {r}")
        res["pair"] = {k: res["effb0"][k] + res["resnet50"][k]
                       for k in res["effb0"] if k in res["resnet50"] and k != "gpu_img_per_s"}
        if "gpu_img_per_s" in res["effb0"]:
            res["pair"]["gpu_img_per_s"] = 1 / (1 / res["effb0"]["gpu_img_per_s"] + 1 / res["resnet50"]["gpu_img_per_s"])
        atomic_json(res, self.p("results", "cost.json"))
        return res

    # ------------------------------------------------------------ 8 external (P3)
    def stage_external(self, name: str, root: str) -> dict | None:
        """Protocol P3: P1 models on an external Facebook test set laid out as
        <root>/real/*  and  <root>/fake/*  (e.g. the Facebook part of ITW-SM or
        WildRF).  Fusion parameters are those fitted on the P1 val-B."""
        from .train import load_best, make_loader, predict
        cfg = self.cfg
        rows = []
        for lab_dir, lab in (("real", 0), ("fake", 1)):
            for f in sorted(glob.glob(os.path.join(root, lab_dir, "**", "*"), recursive=True)):
                if os.path.splitext(f)[1].lower() in data.IMG_EXT:
                    rows.append({"path": f, "label": lab, "generator": "external",
                                 "key": f"{name}/{os.path.relpath(f, root)}"})
        if not rows:
            log(f"external {name}: no images under {root}/real and {root}/fake")
            return None
        df = pd.DataFrame(rows)
        meta = pd.DataFrame([data.read_meta(p) for p in df["path"]])
        df = pd.concat([df, meta], axis=1)
        df["cidx"] = np.arange(len(df))
        info = data.build_cache(df, os.path.join(cfg.cache_dir, f"ext_{name}"), cfg.cache_size, cfg.num_workers)
        params = load_json(self.p("results", "P1_fusion_params.json"), {})
        phi = df[cfg.k6_features].values.astype(np.float64)
        y = df["label"].values.astype(np.float64)
        out = {"name": name, "n": len(df), "n_ai": int(y.sum()), "per_seed": {}}
        by = {(s["arch"], s["seed"]): s for s in self.specs("P1")}
        for seed in cfg.seeds:
            if str(seed) not in params:
                continue
            z = {}
            for arch in ("effb0", "resnet50", "k5"):
                if (arch, seed) not in by:
                    continue
                try:
                    model = load_best(cfg, by[(arch, seed)], self.device)
                except FileNotFoundError:
                    continue
                dl = make_loader(cfg, info, df, train=False)
                z[arch] = predict(model, dl, self.device, cfg.amp)["logit"].astype(np.float64)
            prm = params[str(seed)]
            pr = fusion.apply_fusion(prm, z["effb0"], z["resnet50"], phi, None, z.get("k5"))
            # thresholds chosen on the P1 val-B, never on the external set
            out["per_seed"][seed] = {m: metrics.all_metrics(y, p, prm["thr"][m]) for m, p in pr.items()}
        allr = load_json(self.p("results", "external.json"), {})
        allr[name] = out
        atomic_json(allr, self.p("results", "external.json"))
        return out
