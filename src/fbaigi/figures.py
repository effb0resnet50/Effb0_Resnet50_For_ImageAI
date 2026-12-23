"""Every figure of the paper, drawn from the files the pipeline wrote.

English labels (cfg.figure_langs), PNG at cfg.figure_dpi.
Colours are fixed per method so a method looks the same in every figure.
In smoke mode every figure carries a red "SMOKE TEST" watermark: those
numbers come from synthetic images and must never reach the paper.
"""
from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import ALL_SOURCES, SHORT  # noqa: E402
from .metrics import fast_auc  # noqa: E402
from .utils import load_json  # noqa: E402

COL = {"E": "#3B6EA8", "R": "#D9822B", "K1": "#8A8A8A", "K2": "#6F6F6F", "K3": "#565656",
       "K4": "#9C8AB4", "K5": "#7A5C99", "K6": "#2A9D8F", "EE": "#9DB8D9", "RR": "#F0C08E",
       "ER": "#4D4D4D"}
TXT = {
    "en": {
        "E": "EfficientNet-B0", "R": "ResNet-50", "K1": "K1 · mean prob.", "K2": "K2 · weighted mean",
        "K3": "K3 · stacking", "K4": "K4 · feature concat (frozen)", "K5": "K5 · feature concat (end-to-end)",
        "K6": "K6 · compression gate (ours)", "EE": "C2 · 2×EfficientNet-B0", "RR": "C2 · 2×ResNet-50",
        "ER": "EfficientNet-B0 + ResNet-50",
        "ba": "Balanced accuracy on test (%)", "ba_short": "BA (%)", "epoch": "Epoch",
        "loss": "Training loss", "valauc": "val-A AUC", "fpr": "False-positive rate on real images (log scale)",
        "tpr": "Detection rate of AI images (TPR)", "qf": "Estimated JPEG quality (QF)", "count": "Images",
        "real": "Real", "ai": "AI-generated", "width": "Share of images exactly 720 px wide", "P1": "P1 · in-distribution",
        "P2": "P2 · unseen generators", "P2u": "P2 · unseen generators only", "P2b": "P2b · unseen generators (second split)", "P2bu": "P2b · unseen generators only", "alpha": "α(q): weight of EfficientNet-B0",
        "c1": "C1 (better single model)", "hours": "Hours on Colab (idle gaps between sessions removed)", "session": "Colab session",
        "gmacs": "Inference cost (GMACs per image, log scale)", "both_right": "Both right", "only_a": "Only model 1 right",
        "only_b": "Only model 2 right", "both_wrong": "Both wrong", "share": "Share of test images (%)",
        "train": "train", "valA": "val-A", "valB": "val-B", "test": "test",
        "t_dataset": "TrueFake Facebook partition: images per source and split",
        "t_qf": "JPEG compression and image size after Facebook processing",
        "t_curves": "Training curves (seed 0 bold, other seeds light)",
        "t_timeline": "Experiment timeline on free Google Colab",
        "t_main": "Single models versus fusion rules",
        "t_roc": "ROC curves on the test set", "t_gen": "Correct-decision rate per image source (%)",
        "t_qfba": "Performance by Facebook JPEG quality", "t_div": "Do the two models fail on the same images?",
        "t_cost": "Inference cost: single networks, fused pair and K5", "unseen_mark": "* generator not seen in training",
        "smoke": "SMOKE TEST · SYNTHETIC DATA · NOT FOR THE PAPER",
    },
}
ORDER = ["E", "R", "K1", "K2", "K3", "K4", "K5", "K6"]


def _white_text(rgba) -> bool:
    """True when white text contrasts better than near-black with this cell colour (WCAG luminance)."""
    c = np.asarray(rgba[:3], dtype=float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "figure.dpi": 100})


class Figures:
    def __init__(self, cfg):
        self.cfg = cfg
        self.wd = cfg.work_dir
        self.res = load_json(os.path.join(self.wd, "results", "results.json"), {})
        _style()

    # ------------------------------------------------------------ io
    def _save(self, fig, name, lang):
        if self.cfg.smoke:
            fig.text(0.5, 0.5, TXT[lang]["smoke"], ha="center", va="center", rotation=22,
                     fontsize=15, color="#C0392B", alpha=0.35, weight="bold")
        d = os.path.join(self.wd, "figures", lang)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}.png")
        fig.savefig(p, dpi=self.cfg.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        return p

    def _arrays(self, P):
        p = os.path.join(self.wd, "results", f"{P}_test_arrays.npz")
        if not os.path.exists(p):
            return None
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def all(self) -> list:
        out = []
        for lang in self.cfg.figure_langs:
            for f in (self.dataset, self.qf_size, self.curves, self.timeline, self.main,
                      self.roc, self.per_generator, self.qf_strata, self.diversity, self.cost):
                try:
                    r = f(lang)
                    out += r if isinstance(r, list) else ([r] if r else [])
                except Exception as e:  # noqa: BLE001  - one figure failing must not stop the rest
                    print(f"figure {f.__name__} ({lang}) skipped: {e!r}")
        return out

    # ------------------------------------------------------------ 1 dataset
    def dataset(self, lang):
        t = pd.read_csv(os.path.join(self.wd, "tables", "table1_dataset.csv"))
        T = TXT[lang]
        fig, ax = plt.subplots(figsize=(6.6, 2.9))
        x = np.arange(len(t))
        bottom = np.zeros(len(t))
        shades = {"train": "#3B6EA8", "valA": "#7FA3CC", "valB": "#B5CAE3", "test": "#D9822B"}
        for part in ("train", "valA", "valB", "test"):
            ax.bar(x, t[part], bottom=bottom, color=shades[part], label=T[part], width=0.7)
            bottom += t[part].values
        for i, v in enumerate(bottom):
            ax.text(i, v, f"{int(v):,}", ha="center",
                    va="bottom", fontsize=7)
        ax.set_xticks(x, t["source"], rotation=0)
        fam = t["family"].values
        for i in range(1, len(t)):
            if fam[i] != fam[i - 1]:
                ax.axvline(i - 0.5, color="#BBBBBB", lw=0.8, ls="--")
        ax.set_ylabel(T["count"])
        ax.set_title(T["t_dataset"], loc="left")
        ax.legend(ncol=4, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.02))
        ax.set_ylim(0, bottom.max() * 1.18)
        return self._save(fig, "fig_dataset", lang)

    # ------------------------------------------------------------ 2 QF / size
    def qf_size(self, lang):
        df = pd.read_csv(os.path.join(self.wd, "index", "index.csv"))
        T = TXT[lang]
        fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
        bins = np.arange(np.nanmin(df["qf"]) - 0.5, np.nanmax(df["qf"]) + 1.5, 1)
        for lab, c, name in ((0, COL["E"], T["real"]), (1, COL["R"], T["ai"])):
            v = df.loc[df["label"] == lab, "qf"].dropna()
            axs[0].hist(v, bins=bins, color=c, alpha=0.6, label=f"{name} (n={len(v):,})".replace(",", "."))
        for b in self.cfg.qf_bins[1:-1]:
            axs[0].axvline(b - 0.5, color="#555555", lw=0.7, ls=":")
        axs[0].set_xlabel(T["qf"])
        axs[0].set_ylabel(T["count"])
        axs[0].legend(frameon=False)
        prof = pd.read_csv(os.path.join(self.wd, "tables", "size_profile.csv"))
        prof["o"] = prof["source"].map({SHORT[g]: i for i, g in enumerate(ALL_SOURCES)})
        prof = prof.sort_values("o")
        axs[1].barh(prof["source"], 100 * prof["share_w720"],
                    color=[COL["E"] if l == 0 else COL["R"] for l in prof["label"]])
        for i, (v, s) in enumerate(zip(prof["share_w720"], prof["top_size"])):
            axs[1].text(100 * v + 1, i, s, va="center", fontsize=7)
        axs[1].invert_yaxis()
        axs[1].set_xlim(0, 135)
        axs[1].set_xlabel(T["width"] + " (%)")
        fig.suptitle(T["t_qf"], x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return self._save(fig, "fig_qf_size", lang)

    # ------------------------------------------------------------ 3 curves
    def _runs(self):
        out = []
        for f in glob.glob(os.path.join(self.wd, "runs", "*", "*", "done.json")):
            out.append(load_json(f))
        return out

    def curves(self, lang):
        T = TXT[lang]
        runs = self._runs()
        sel = load_json(os.path.join(self.wd, "results", "selected_lr.json"), {})
        if not runs or not sel:
            return None
        prots = [p for p in self.cfg.protocols if any(r["spec"]["protocol"] == p for r in runs)]
        fig, axs = plt.subplots(len(prots), 2, figsize=(6.8, 2.3 * len(prots)), squeeze=False)
        key = {"effb0": "E", "resnet50": "R", "k5": "K5", "k5ee": "EE", "k5rr": "RR"}
        for i, P in enumerate(prots):
            lr = sel.get(P, sel.get("P1", {}))
            for r in runs:
                s = r["spec"]
                if s["protocol"] != P or (not s["arch"].startswith("k5") and lr and abs(s["lr"] - lr.get(s["arch"], s["lr"])) > 1e-12):
                    continue
                h = pd.DataFrame(r["history"])
                k = key[s["arch"]]
                bold = s["seed"] == self.cfg.seeds[0]
                kw = dict(color=COL[k], lw=1.6 if bold else 0.7, alpha=1 if bold else 0.45,
                          label=T[k] if bold else None)
                axs[i, 0].plot(h["epoch"] + 1, h["train_loss"], **kw)
                axs[i, 1].plot(h["epoch"] + 1, h["val_auc"], marker="o" if bold else None, ms=2.5, **kw)
                if bold:
                    be = r["best_epoch"]
                    axs[i, 1].plot(be + 1, h.loc[h["epoch"] == be, "val_auc"], marker="*", ms=8,
                                   color=COL[k], mec="white")
            axs[i, 0].set_ylabel(T["loss"])
            axs[i, 1].set_ylabel(T["valauc"])
            axs[i, 0].set_title(T[P], loc="left")
            from matplotlib.ticker import MaxNLocator
            for a in axs[i]:
                a.set_xlabel(T["epoch"])
                a.xaxis.set_major_locator(MaxNLocator(integer=True))
        h, l = axs[0, 1].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=8)
        fig.suptitle(T["t_curves"], x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return self._save(fig, "fig_training_curves", lang)

    # ------------------------------------------------------------ 4 timeline
    def timeline(self, lang):
        T = TXT[lang]
        runs = self._runs()
        if not runs:
            return None
        rows = []
        for r in runs:
            for h in r["history"]:
                rows.append({"run": r["name"], "arch": r["spec"]["arch"], "proto": r["spec"]["protocol"],
                             "end": h["end_time"], "dur": h["train_s"] + h["val_s"], "session": h["session"]})
        d = pd.DataFrame(rows)
        d["start"] = d["end"] - d["dur"]
        # sessions can be hours or days apart: remove the idle gaps between them
        rng = d.groupby("session").agg(a=("start", "min"), b=("end", "max")).sort_values("a")
        shift, acc, prev_end = {}, 0.0, None
        for sid, r in rng.iterrows():
            if prev_end is not None and r["a"] > prev_end:
                acc += r["a"] - prev_end
            shift[sid] = acc
            prev_end = r["b"] if prev_end is None else max(prev_end, r["b"])
        d["start"] -= d["session"].map(shift)
        d["end"] -= d["session"].map(shift)
        t0 = d["start"].min()
        d["s_h"], d["e_h"] = (d["start"] - t0) / 3600, (d["end"] - t0) / 3600
        order = (d.groupby("run")["start"].min().sort_values().index.tolist())
        fig, ax = plt.subplots(figsize=(6.8, 0.22 * len(order) + 1.3))
        key = {"effb0": "E", "resnet50": "R", "k5": "K5", "k5ee": "EE", "k5rr": "RR"}
        for i, run in enumerate(order):
            g = d[d["run"] == run]
            for _, e in g.iterrows():
                ax.barh(i, e["e_h"] - e["s_h"], left=e["s_h"], height=0.62, color=COL[key[e["arch"]]],
                        edgecolor="white", linewidth=0.3)
        sess = d.groupby("session")["s_h"].min().sort_values()
        for k, (sid, x0) in enumerate(sess.items()):
            if k:
                ax.axvline(x0, color="#C0392B", lw=0.7, ls="--")
        ax.set_yticks(range(len(order)), [o.replace("_lr", " lr").replace("_s", " s") for o in order], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(T["hours"])
        # wall-clock hours: the union of the epoch intervals (two runs may share the GPU)
        wall, cur_a, cur_b = 0.0, None, None
        for a, b in sorted(zip(d["s_h"], d["e_h"])):
            if cur_b is None or a > cur_b:
                wall += 0.0 if cur_b is None else cur_b - cur_a
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        wall += 0.0 if cur_b is None else cur_b - cur_a
        ttl = (f"{T['t_timeline']}\n{len(order)} runs · {len(d)} epochs · {wall:.1f} h of running · "
               f"{len(sess)} {T['session']}{'s' if len(sess) != 1 else ''}")
        ax.set_title(ttl, loc="left")
        hs = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("E", "R", "K5")]
        # below the axes: inside, the session lines would run through it
        fig.legend(hs + [plt.Line2D([], [], color="#C0392B", ls="--", lw=0.8)],
                   [T["E"], T["R"], T["K5"], T["session"]], frameon=False, fontsize=7, ncol=4,
                   loc="upper center", bbox_to_anchor=(0.5, 0.0))
        ax.grid(axis="y", visible=False)
        return self._save(fig, "fig_timeline", lang)

    # ------------------------------------------------------------ 5 main comparison
    def main(self, lang):
        T = TXT[lang]
        prots = [(P, "unseen" if P != "P1" else "all") for P in self.cfg.protocols if P in self.res]
        if not prots:
            return None
        # 6.8 in wide in all: the method names and the Δ labels stay inside the canvas
        fig, axs = plt.subplots(1, len(prots), figsize=(6.8 if len(prots) > 1 else 4.2, 3.4), squeeze=False,
                                sharey=True)
        for j, (P, sub) in enumerate(prots):
            R = self.res[P]
            ax = axs[0, j]
            names = []
            vals = []
            for m in ORDER:
                if m in R["summary"][sub]:
                    names.append(m)
                    vals.append(R["summary"][sub][m]["BA"])
            pairs = R.get("pairs", {}).get("summary", {})
            for tag in ("EE", "RR"):
                if tag in pairs:
                    names.insert(2 if tag == "EE" else 3, tag)
                    vals.insert(2 if tag == "EE" else 3, pairs[tag][f"BA_{sub}"])
            y = np.arange(len(names))[::-1]
            c1 = [R["per_seed"][str(s)]["C1"] if str(s) in R["per_seed"] else R["per_seed"][s]["C1"]
                  for s in R["seeds"]]
            c1_ba = np.mean([R["per_seed"][str(s) if str(s) in R["per_seed"] else s]["test"][d]
                             [sub]["BA"] for s, d in zip(R["seeds"], c1)])
            for yi, n, (mu, sd) in zip(y, names, vals):
                ax.errorbar(100 * mu, yi, xerr=100 * sd, fmt="o", color=COL[n], ms=5, capsize=2, lw=1)
                tag = ""
                tests = R["tests"][sub]
                if n in tests.get("bootstrap", {}):
                    b = tests["bootstrap"][n]
                    sig = tests["n_seeds_sig"][n] >= int(np.ceil(2 * len(R["seeds"]) / 3)) and b["dBA_lo"] > 0
                    tag = f"{100 * b['dBA']:+.2f}" + (" *" if sig else "")
                ax.text(1.0, yi, tag, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)
            ax.axvline(100 * c1_ba, color="#999999", ls="--", lw=0.8)
            ax.set_yticks(y, [T[n] for n in names])
            ax.set_xlabel(T["ba_short"])
            ax.set_title(T[P + "u"] if P != "P1" else T[P], loc="left")
        fig.subplots_adjust(left=0.34, right=0.91, wspace=0.55, top=0.80)
        fig.suptitle(T["t_main"] + "\nΔ vs C1; * = Holm p < 0.05 in ≥ 2/3 seeds and CI > 0",
                     x=0.01, ha="left", fontsize=9)
        return self._save(fig, "fig_main_comparison", lang)

    # ------------------------------------------------------------ 6 ROC
    def roc(self, lang):
        T = TXT[lang]
        panels = []
        for P in self.cfg.protocols:
            A = self._arrays(P)
            if A is not None:
                panels.append((P, A))
        if not panels:
            return None
        fig, axs = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.1), squeeze=False)
        for j, (P, A) in enumerate(panels):
            ax = axs[0, j]
            y = A["y"].astype(bool)
            mask = np.ones(len(y), bool) if P == "P1" else (~A["seen"].astype(bool) | ~y)
            k_star = self.res.get(P, {}).get("selection", {}).get("k_star", "K1")
            show = ["E", "R", k_star] + (["K6"] if k_star != "K6" else [])
            seeds = sorted({int(k.split("_")[0][1:]) for k in A if k.startswith("s") and k.endswith("_E")})
            yy = y[mask]
            for m in show:
                keys = [f"s{s}_{m}" for s in seeds if f"s{s}_{m}" in A]
                if not keys:
                    continue
                aucs = [fast_auc(yy, A[k][mask]) for k in keys]
                lab = f"{T[m]} (AUC {np.mean(aucs):.3f})"
                for n, k in enumerate(keys):
                    pp = A[k][mask]
                    o = np.argsort(-pp)
                    tp = np.cumsum(yy[o]) / max(1, yy.sum())
                    fp = np.cumsum(~yy[o]) / max(1, (~yy).sum())
                    ax.plot(np.r_[1e-4, np.maximum(fp, 1e-4)], np.r_[0, tp], color=COL[m],
                            lw=1.5 if n == 0 else 0.6, alpha=1 if n == 0 else 0.4,
                            label=lab if n == 0 else None)
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 1)
            ax.set_ylim(0, 1.01)
            ax.set_xlabel(T["fpr"])
            ax.set_ylabel(T["tpr"])
            ax.set_title(T[P + "u"] if P != "P1" else T[P], loc="left")
            ax.legend(frameon=False, loc="lower right", fontsize=7)
        fig.suptitle(T["t_roc"], x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return self._save(fig, "fig_roc", lang)

    # ------------------------------------------------------------ 7 per generator
    def per_generator(self, lang):
        T = TXT[lang]
        prots = [P for P in self.cfg.protocols if P in self.res]
        if not prots:
            return None
        fig, axs = plt.subplots(1, len(prots), figsize=(3.4 * len(prots), 3.5), squeeze=False)
        for j, P in enumerate(prots):
            G = self.res[P]["per_generator"]
            methods = [m for m in ORDER if m in self.res[P]["methods"]]
            srcs = [g for g in ALL_SOURCES if g in G]
            M = np.array([[100 * G[g][m][0] for m in methods] for g in srcs])
            ax = axs[0, j]
            cmap = plt.get_cmap("Blues")
            norm = matplotlib.colors.Normalize(vmin=max(0, np.nanmin(M) - 5), vmax=100)
            ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    v = M[a, b]
                    s = f"{v:.0f}" if v < 99.5 else f"{v:.1f}"
                    ax.text(b, a, s, ha="center", va="center", fontsize=7,
                            color="white" if _white_text(cmap(norm(v))) else "#222222")
            labels = []
            for g in srcs:
                lab = SHORT[g] + (" (TNR)" if G[g]["label"] == 0 else "")
                if P != "P1" and G[g]["label"] == 1 and g not in (self.cfg.fake_generators(P) or []):
                    lab += " *"
                labels.append(lab)
            ax.set_yticks(range(len(srcs)), labels)
            ax.set_xticks(range(len(methods)), methods)
            ax.grid(False)
            ax.set_title(T[P], loc="left")
            if P != "P1":
                ax.text(0, -0.13, T["unseen_mark"], transform=ax.transAxes, fontsize=7)
        fig.suptitle(T["t_gen"], x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return self._save(fig, "fig_per_generator", lang)

    # ------------------------------------------------------------ 8 QF strata + gate
    def qf_strata(self, lang):
        T = TXT[lang]
        out = []
        for P in self.cfg.protocols:
            if P not in self.res:
                continue
            Q = self.res[P]["per_qf"]
            A = self._arrays(P)
            k_star = self.res[P]["selection"]["k_star"]
            fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
            # a band with a handful of images gives a meaningless BA (one AI image -> 100 %)
            kept = [b for b in Q["bins"] if b["n_real"] + b["n_ai"] >= 30]
            labels = [b["bin"].replace(">=", "≥ ").replace("<", "< ").replace("-", "–") for b in kept]
            x = np.arange(len(labels))
            ax2 = axs[0].twinx()
            ax2.bar(x - 0.18, [b["n_real"] for b in kept], 0.34, color="#E3E3E3", label=T["real"])
            ax2.bar(x + 0.18, [b["n_ai"] for b in kept], 0.34, color="#F3E3D3", label=T["ai"])
            ax2.set_ylabel(T["count"], color="#999999")
            ax2.grid(False)
            axs[0].set_zorder(ax2.get_zorder() + 1)
            axs[0].patch.set_visible(False)
            for m in dict.fromkeys(["E", "R", "K6", k_star]):
                mu = [100 * b[m][0] for b in kept]
                sd = [100 * b[m][1] for b in kept]
                axs[0].errorbar(x, mu, yerr=sd, color=COL[m], marker="o", ms=4, lw=1.3, capsize=2, label=T[m])
            axs[0].set_xticks(x, labels)
            axs[0].set_xlim(-0.6, len(labels) - 0.4)
            axs[0].set_xlabel(T["qf"])
            axs[0].set_ylabel(T["ba_short"])
            h1, l1 = axs[0].get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            # below the panels, where it covers no data
            fig.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, ncol=3, loc="upper center",
                       bbox_to_anchor=(0.5, 0.0))
            if A is not None:
                s0 = self.cfg.seeds[0]
                key = f"s{s0}_K6_alpha"
                if key in A:
                    q, a = A["qf"], A[key]
                    ok = ~np.isnan(q)
                    if P != "P1":   # same images as every other P2 / P2b number: real + unseen generators
                        ok &= (~A["seen"].astype(bool)) | (A["y"] == 0)
                    axs[1].scatter(q[ok], a[ok], s=3, alpha=0.15, color=COL["K6"], lw=0)
                    uq = np.unique(q[ok])
                    axs[1].plot(uq, [np.median(a[ok][q[ok] == u]) for u in uq], color="#1B5E57", lw=1.4)
                    axs[1].axhline(0.5, color="#999999", ls=":", lw=0.8)
                    axs[1].set_ylim(-0.02, 1.02)
                    axs[1].set_xlabel(T["qf"])
                    axs[1].set_ylabel(T["alpha"], fontsize=8)
                    lrt = self.res[P]["per_seed"][str(s0) if str(s0) in self.res[P]["per_seed"] else s0][
                        "params"]["K6_lrt"]
                    axs[1].set_title(f"LRT p = {lrt['p']:.2g}", loc="left", fontsize=8)
            fig.suptitle(f"{T['t_qfba']} · {T[P + 'u'] if P != 'P1' else T[P]}", x=0.01, ha="left", fontsize=10)
            fig.tight_layout()
            fig.subplots_adjust(wspace=0.55)
            out.append(self._save(fig, f"fig_qf_strata_{P}", lang))
        return out

    # ------------------------------------------------------------ 9 diversity
    def diversity(self, lang):
        T = TXT[lang]
        prots = [P for P in self.cfg.protocols if P in self.res and self.res[P].get("pairs")]
        if not prots:
            return None
        fig, axs = plt.subplots(len(prots), 1, figsize=(6.8, 1.35 * len(prots) + 0.9), squeeze=False)
        for i, P in enumerate(prots):
            ax = axs[i, 0]
            rows = {t: v["K1"] for t, v in self.res[P]["pairs"]["rows"].items() if "K1" in v}
            tags = [t for t in ("ER", "EE", "RR") if t in rows]
            for k, tag in enumerate(tags):
                n = np.array([[r["diversity"][c] for c in ("N11", "N10", "N01", "N00")] for r in rows[tag]]).mean(0)
                frac = 100 * n / n.sum()
                left = 0
                for v, c, lab in zip(frac, ("#D9D9D9", COL["E"] if tag != "RR" else COL["R"],
                                            COL["R"] if tag != "EE" else COL["E"], "#C0392B"),
                                     ("both_right", "only_a", "only_b", "both_wrong")):
                    ax.barh(k, v, left=left, color=c, height=0.6, label=T[lab] if k == 0 else None)
                    left += v
                summ = self.res[P]["pairs"]["summary"][tag]
                txt = f"Q={summ['Q']:.2f} · oracle +{100 * summ['oracle_gain']:.2f}"
                ax.text(101, k, txt, va="center", fontsize=7)
            ax.set_yticks(range(len(tags)), [T[t] for t in tags])
            ax.invert_yaxis()
            lo = min(80.0, float(np.floor(min(
                100 * np.mean([r["diversity"]["N11"] / max(1, sum(r["diversity"][c] for c in ("N11", "N10", "N01", "N00")))
                               for r in rows[t]]) for t in tags)) - 2))
            ax.set_xlim(lo, 100)
            ax.set_title(T[P], loc="left")
            ax.set_xlabel(T["share"])
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(h, l, ncol=4, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.01, 0.95))
        fig.suptitle(T["t_div"], x=0.01, ha="left", fontsize=10, y=1.0)
        return self._save(fig, "fig_diversity", lang)

    # ------------------------------------------------------------ 10 cost
    def cost(self, lang):
        """Price of fusion: parameters, GMACs, CPU latency and T4 throughput of
        each single network, of the decision-level pair and of K5."""
        T = TXT[lang]
        c = load_json(os.path.join(self.wd, "results", "cost.json"))
        if not c:
            return None
        rows = [("E", c.get("effb0", {})), ("R", c.get("resnet50", {})),
                ("ER", c.get("pair", {})), ("K5", c.get("k5", {}))]
        metrics_ = [("params", 1e-6, "Parameters (M)"), ("gmacs", 1.0, "GMACs / image"),
                    ("cpu_ms_per_img", 1.0, "CPU, ms / image")]
        if all("gpu_img_per_s" in r for _, r in rows if r):
            metrics_.append(("gpu_img_per_s", 1.0, "T4, images / s"))
        fig, axs = plt.subplots(1, len(metrics_), figsize=(1.75 * len(metrics_) + 0.6, 2.2), squeeze=False)
        labels = [T[k] if k != "ER" else "E-B0 + R-50" for k, _ in rows]
        labels = [lb.replace("EfficientNet-B0", "E-B0").replace("ResNet-50", "R-50").split(" · ")[0] for lb in labels]
        for j, (key, scale, title) in enumerate(metrics_):
            ax = axs[0, j]
            vals = [r.get(key, np.nan) * scale for _, r in rows]
            ax.barh(range(len(rows)), vals, color=[COL[k] for k, _ in rows], height=0.6)
            for i, v in enumerate(vals):
                if not np.isnan(v):
                    s = f"{v:.2f}" if v < 10 else f"{v:,.0f}"
                    ax.text(v, i, " " + s,
                            va="center", fontsize=7)
            ax.set_yticks(range(len(rows)), labels if j == 0 else [""] * len(rows))
            ax.invert_yaxis()
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_xlim(0, np.nanmax(vals) * 1.45)
            ax.grid(axis="y", visible=False)
        fig.suptitle(T["t_cost"], x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        return self._save(fig, "fig_cost", lang)
