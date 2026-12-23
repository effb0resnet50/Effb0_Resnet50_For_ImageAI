"""Tables (CSV + Markdown) and an automatically written, neutral results text
built only from the numbers the pipeline produced. The text is a starting
point for the results section of the paper, not a substitute for reading the
results."""
from __future__ import annotations

import glob
import os
import zipfile

import numpy as np
import pandas as pd

from .data import SHORT
from .models import GFLOPS, IMAGENET_TOP1
from .utils import load_json

VERDICT = {"supported": "supported", "rejected": "rejected",
           "untestable_ceiling": "untestable (performance ceiling)"}
NAME = {"E": "EfficientNet-B0", "R": "ResNet-50", "K1": "K1", "K2": "K2", "K3": "K3", "K4": "K4",
        "K5": "K5", "K6": "K6", "K6c": "K6c (constant gate, v = 0)"}
ORDER = ("E", "R", "K1", "K2", "K3", "K4", "K5", "K6", "K6c")
PAIR_NAME = {"ER": "EfficientNet-B0 + ResNet-50", "EE": "2 x EfficientNet-B0", "RR": "2 x ResNet-50"}


def _key(d, s):
    """Seed keys are strings after a JSON round trip and integers before it."""
    return d[str(s)] if str(s) in d else d[s]


class Report:
    def __init__(self, cfg):
        self.cfg = cfg
        self.wd = cfg.work_dir
        self.res = load_json(os.path.join(self.wd, "results", "results.json"), {})

    @staticmethod
    def f(x, nd=2, pct=True):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "–"
        v = 100 * x if pct else x
        return f"{v:,.{nd}f}"

    def ms(self, pair, nd=2, pct=True):
        return f"{self.f(pair[0], nd, pct)} ± {self.f(pair[1], nd, pct)}"

    @staticmethod
    def p(v):
        return "<0.001" if v < 1e-3 else f"{v:.3f}"

    def ci(self, b):
        return f"{self.f(b['dBA'])} [{self.f(b['dBA_lo'])}, {self.f(b['dBA_hi'])}]"

    # ------------------------------------------------------------ tables
    def table_models(self) -> pd.DataFrame:
        cost = load_json(os.path.join(self.wd, "results", "cost.json"), {})
        rows = []
        for arch, w in (("effb0", self.cfg.effb0_weights), ("resnet50", self.cfg.resnet50_weights)):
            c = cost.get(arch, {})
            rows.append({"model": NAME["E" if arch == "effb0" else "R"], "weights": w,
                         "imagenet_top1": IMAGENET_TOP1[arch], "feature_dim": 1280 if arch == "effb0" else 2048,
                         "params_1logit": c.get("params"), "gflops_torchvision": GFLOPS[arch],
                         "gmacs_measured": c.get("gmacs"), "cpu_ms_per_img": c.get("cpu_ms_per_img"),
                         "gpu_img_per_s": c.get("gpu_img_per_s"), "gpu_ms_per_img_b1": c.get("gpu_ms_per_img_b1")})
        if "pair" in cost:
            c = cost["pair"]
            rows.append({"model": "EfficientNet-B0 + ResNet-50 (K1-K4, K6)", "params_1logit": c.get("params"),
                         "gflops_torchvision": GFLOPS["effb0"] + GFLOPS["resnet50"], "gmacs_measured": c.get("gmacs"),
                         "cpu_ms_per_img": c.get("cpu_ms_per_img"), "gpu_img_per_s": c.get("gpu_img_per_s"),
                         "gpu_ms_per_img_b1": c.get("gpu_ms_per_img_b1")})
        if "k5" in cost:
            c = cost["k5"]
            rows.append({"model": "K5 (end-to-end)", "params_1logit": c.get("params"),
                         "gmacs_measured": c.get("gmacs"), "cpu_ms_per_img": c.get("cpu_ms_per_img"),
                         "gpu_img_per_s": c.get("gpu_img_per_s"), "gpu_ms_per_img_b1": c.get("gpu_ms_per_img_b1")})
        return pd.DataFrame(rows)

    def table_env(self) -> pd.DataFrame:
        sess = load_json(os.path.join(self.wd, "env", "sessions.json"), [])
        runs = [load_json(f) for f in glob.glob(os.path.join(self.wd, "runs", "*", "*", "done.json"))]
        gpus = pd.Series([s.get("gpu") for s in sess if s.get("gpu")]).value_counts()
        last = sess[-1] if sess else {}
        hours = sum(r["train_time_s"] for r in runs) / 3600 if runs else None
        epoch_sessions = {h["session"] for r in runs for h in r["history"]}
        cfg = self.cfg
        rows = [
            ("GPU", ", ".join(f"{k} ({v} sessions)" for k, v in gpus.items()) or "–"),
            ("GPU memory (GB)", last.get("gpu_mem_gb")), ("RAM (GB)", last.get("ram_gb")),
            ("vCPU", last.get("cpu_count")), ("Python", last.get("python")),
            ("PyTorch", last.get("torch")), ("torchvision", last.get("torchvision")),
            ("CUDA", last.get("cuda")), ("Colab sessions used for training", len(epoch_sessions)),
            ("Total training + validation time (h)", round(hours, 2) if hours else None),
            ("Training runs", len(runs)),
            ("Batch size", cfg.batch_size), ("Optimizer", f"AdamW (weight decay {cfg.weight_decay})"),
            ("Learning rates searched", ", ".join(f"{x:g}" for x in cfg.lrs)),
            ("Schedule", f"linear warm-up {cfg.warmup_epochs:g} epoch + cosine"),
            ("Max epochs / patience", f"{cfg.max_epochs} / {cfg.patience} (val-A AUC)"),
            ("Input", f"{cfg.crop_size}x{cfg.crop_size} crop of the central {cfg.cache_size}x{cfg.cache_size}, no resizing"),
            ("Mixed precision", "fp16" if cfg.amp else "off"), ("Seeds", ", ".join(map(str, cfg.seeds))),
            ("Bootstrap resamples", cfg.n_boot),
        ]
        return pd.DataFrame(rows, columns=["item", "value"])

    def table_main(self, P) -> pd.DataFrame:
        R = self.res[P]
        sub = "unseen" if P != "P1" else "all"
        S, T = R["summary"][sub], R["tests"][sub]
        rows = []
        order = [m for m in ORDER if m in S]
        C = T.get("controls", {})
        pairs = R.get("pairs", {}).get("summary", {})
        for m in order:
            row = {"method": NAME[m], "BA": self.ms(S[m]["BA"]), "AUC": self.ms(S[m]["AUC"], 3, False),
                   "TPR": self.ms(S[m]["TPR"]), "TNR": self.ms(S[m]["TNR"]),
                   "F1": self.ms(S[m]["F1"]), "ECE": self.ms(S[m]["ECE"], 3, False)}
            if m in C and "vs_C1" in C[m]:          # control: not in the Holm family
                b = C[m]["vs_C1"]
                row["dBA_vs_C1"] = self.ci(b)
                row["dBA_boot_p"] = self.p(b["dBA_p"])
                row["McNemar_p_per_seed_unadjusted"] = " / ".join(
                    self.p(_key(C[m]["mcnemar_vs_C1"], s)["p"]) for s in R["seeds"])
            if m in T["bootstrap"]:
                b = T["bootstrap"][m]
                row["dBA_vs_C1"] = self.ci(b)
                if "dBA_p" in b:
                    row["dBA_boot_p"] = self.p(b["dBA_p"])
                if "ci_lower_above_margin" in b:
                    row["CI_above_margin"] = "yes" if b["ci_lower_above_margin"] else "no"
                row["McNemar_Holm_p_per_seed"] = " / ".join(self.p(_key(T["per_seed"], s)[m]["p_holm"])
                                                            for s in R["seeds"])
                row["DeLong_p_per_seed"] = " / ".join(self.p(_key(T["per_seed"], s)[m]["delong"]["p"])
                                                      for s in R["seeds"])
                row["seeds_significant"] = f"{T['n_seeds_sig'][m]}/{len(R['seeds'])}"
            rows.append(row)
            if m == "R":
                for tag in ("EE", "RR"):
                    for rule in ("K1", "K3", "K4", "K5"):
                        key = f"BA_{sub}" if rule == "K1" else f"BA_{sub}_{rule}"
                        if key in pairs.get(tag, {}):
                            rows.append({"method": f"C2: {PAIR_NAME[tag]} ({rule})",
                                         "BA": self.ms(pairs[tag][key])})
        return pd.DataFrame(rows)

    def table_pairs(self, P) -> pd.DataFrame:
        S = self.res[P].get("pairs", {}).get("summary", {})
        sub = "unseen" if P != "P1" else "all"
        rows = []
        for tag, name in PAIR_NAME.items():
            if tag in S:
                s = S[tag]
                r = {"pair": name, "BA_K1": self.ms(s[f"BA_{sub}"])}
                for rule in ("K3", "K4", "K5"):
                    if f"BA_{sub}_{rule}" in s:
                        r[f"BA_{rule}"] = self.ms(s[f"BA_{sub}_{rule}"])
                r.update({"Yule_Q": self.f(s["Q"], 3, False),
                          "disagreement_%": self.f(s["disagreement"]), "oracle_acc_%": self.f(s["oracle"]),
                          "oracle_gain_pts": self.f(s["oracle_gain"])})
                rows.append(r)
        return pd.DataFrame(rows)

    def table_pair_deltas(self, P) -> pd.DataFrame:
        """BA of the mixed-architecture pair minus BA of each same-architecture
        pair, per fusion rule (paired bootstrap over test images)."""
        D = self.res[P].get("pairs", {}).get("deltas", {})
        rows = []
        for key, b in D.items():
            comp, rule = key.split("_")
            same = comp.split("-")[1]
            rows.append({"rule": rule, "comparison": f"{PAIR_NAME['ER']} minus {PAIR_NAME[same]}",
                         "dBA_pts": self.f(b["dBA"]),
                         "CI95": f"[{self.f(b['dBA_lo'])}, {self.f(b['dBA_hi'])}]",
                         "boot_p": self.p(b["dBA_p"])})
        return pd.DataFrame(rows)

    def table_k6_gate(self, P) -> pd.DataFrame:
        """K6 against its constant-gate control K6c (v = 0)."""
        R = self.res[P]
        sub = "unseen" if P != "P1" else "all"
        C = R["tests"][sub].get("controls", {})
        S = R["summary"][sub]
        if "K6_vs_K6c" not in C:
            return pd.DataFrame()
        b = C["K6_vs_K6c"]["bootstrap"]
        lrt = " / ".join(self.p(_key(R["per_seed"], s)["params"]["K6_lrt"]["p"]) for s in R["seeds"])
        return pd.DataFrame([{
            "BA_K6": self.ms(S["K6"]["BA"]), "BA_K6c": self.ms(S["K6c"]["BA"]),
            "AUC_K6": self.ms(S["K6"]["AUC"], 3, False), "AUC_K6c": self.ms(S["K6c"]["AUC"], 3, False),
            "dBA_K6_minus_K6c": self.ci(b),
            "boot_p": self.p(b["dBA_p"]),
            "McNemar_p_per_seed": " / ".join(self.p(_key(C["K6_vs_K6c"]["mcnemar"], s)["p"]) for s in R["seeds"]),
            "LRT_p_per_seed": lrt}])

    def table_per_generator(self, P) -> pd.DataFrame:
        G = self.res[P]["per_generator"]
        methods = [m for m in ORDER if m in self.res[P]["methods"]]
        rows = []
        for g, d in G.items():
            r = {"source": SHORT.get(g, g), "metric": "TNR" if d["label"] == 0 else "TPR", "n": d["n"]}
            for m in methods:
                r[m] = self.f(d[m][0], 1)
            rows.append(r)
        return pd.DataFrame(rows)

    def table_qf(self, P) -> pd.DataFrame:
        Q = self.res[P]["per_qf"]
        methods = [m for m in ORDER if m in self.res[P]["methods"]]
        rows = []
        for b in Q["bins"]:
            r = {"QF": b["bin"], "n_real": b["n_real"], "n_ai": b["n_ai"]}
            for m in methods:
                r[m] = self.f(b[m][0], 1)
            r["alpha_K6"] = self.f(b.get("alpha_mean", np.nan), 2, False)
            div = self.res[P]["diversity_by_qf"].get(b["bin"], {})
            r["Q_ER"] = self.f(div.get("Q", np.nan), 2, False)
            rows.append(r)
        return pd.DataFrame(rows)

    def table_bias(self) -> pd.DataFrame:
        b = load_json(os.path.join(self.wd, "results", "bias_check.json"), {})
        rows = []
        for P, d in b.items():
            top = sorted(d["single_feature_auc"].items(), key=lambda kv: -np.nan_to_num(kv[1]))[:3]
            rows.append({"protocol": P, "metadata_AUC": self.f(d["test_auc"], 3, False),
                         "metadata_BA_%": self.f(d["test_ba"]),
                         "AUC_width720_subset": self.f(d.get("test_auc_width720", np.nan), 3, False),
                         "AUC_K6_inputs_only": self.f(d.get("phi_only_test_auc", np.nan), 3, False),
                         "top_single_features": ", ".join(f"{k} ({self.f(v, 3, False)})" for k, v in top)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ text
    def text(self) -> str:
        L = []
        if self.cfg.smoke:
            L.append("> **SMOKE TEST — numbers below come from synthetic images; NOT for the paper.**\n")
        t1 = pd.read_csv(os.path.join(self.wd, "tables", "table1_dataset.csv"))
        n = int(t1["total"].sum())
        n_real = int(t1.loc[t1["family"] == "real", "total"].sum())
        parts = {c: int(t1[c].sum()) for c in ("train", "valA", "valB", "test")}
        L.append(f"**Data.** The Facebook partition holds {n:,} images ({n_real:,} real, {n - n_real:,} AI); "
                 f"official split: train {parts['train']:,}, val-A {parts['valA']:,}, val-B {parts['valB']:,}, "
                 f"test {parts['test']:,}.")
        b = load_json(os.path.join(self.wd, "results", "bias_check.json"), {})
        if "P1" in b:
            d = b["P1"]
            top = max(d["single_feature_auc"].items(), key=lambda kv: np.nan_to_num(kv[1]))
            L.append(f"**Shortcut check.** A metadata-only classifier reaches AUC "
                     f"{self.f(d['test_auc'], 3, False)} on the P1 test set; the most separating single "
                     f"feature is `{top[0]}` (AUC {self.f(top[1], 3, False)}); the three K6 gate inputs "
                     f"(quantization tables) alone reach AUC "
                     f"{self.f(d.get('phi_only_test_auc', np.nan), 3, False)}.")
        for P in self.cfg.protocols:
            if P not in self.res:
                continue
            R = self.res[P]
            sub = "unseen" if P != "P1" else "all"
            S = R["summary"][sub]
            T = R["tests"][sub]
            H = R["hypothesis"]
            k = R["selection"]["k_star"]
            bt = T["bootstrap"][k]
            er = [_key(T["per_seed"], s)["E_vs_R"] for s in R["seeds"]]
            pairs = R.get("pairs", {}).get("summary", {})
            scope = "unseen generators" if P != "P1" else "the test set"
            L.append(f"**{P} – Requirement 1.** On {scope}, EfficientNet-B0 reaches BA {self.ms(S['E']['BA'])}% "
                     f"(AUC {self.ms(S['E']['AUC'], 3, False)}) and ResNet-50 BA {self.ms(S['R']['BA'])}% "
                     f"(AUC {self.ms(S['R']['AUC'], 3, False)}), mean ± s.d. over {len(R['seeds'])} seeds. "
                     f"McNemar between the two: p = {' / '.join(self.p(e['p']) for e in er)}; DeLong: p = "
                     f"{' / '.join(self.p(e['delong']['p']) for e in er)} (per seed).")
            L.append(f"**{P} – Requirement 2.** The fusion selected on val-B is {k}, with BA {self.ms(S[k]['BA'])}%. "
                     f"Against the better single model (C1), ΔBA = {self.f(bt['dBA'])} points, 95% CI "
                     f"[{self.f(bt['dBA_lo'])}, {self.f(bt['dBA_hi'])}]"
                     + (f", paired bootstrap p = {self.p(bt['dBA_p'])}" if "dBA_p" in bt else "")
                     + f"; McNemar after Holm is significant in {T['n_seeds_sig'][k]}/{len(R['seeds'])} seeds. "
                     + (f"The EfficientNet-B0 + ResNet-50 pair (K1) reaches BA {self.ms(pairs['ER'][f'BA_{sub}'])}% "
                        f"versus {self.ms(pairs['EE'][f'BA_{sub}'])}% (2 × EfficientNet-B0) and "
                        f"{self.ms(pairs['RR'][f'BA_{sub}'])}% (2 × ResNet-50). " if pairs else "")
                     + f"Hypothesis {H['name']} is {VERDICT[H['verdict']]}.")
            if pairs:
                L.append(f"**{P} – Complementarity.** Yule's Q: E+R = {self.f(pairs['ER']['Q'], 3, False)}, "
                         f"E+E = {self.f(pairs['EE']['Q'], 3, False)}, R+R = {self.f(pairs['RR']['Q'], 3, False)}; "
                         f"the oracle ceiling of E+R is {self.f(pairs['ER']['oracle_gain'])} accuracy points.")
            L.extend(self._control_text(P))
        return "\n\n".join(L)

    def _control_text(self, P) -> list:
        R = self.res[P]
        sub = "unseen" if P != "P1" else "all"
        out = []
        C = R["tests"][sub].get("controls", {})
        if "K6_vs_K6c" in C:
            b = C["K6_vs_K6c"]["bootstrap"]
            S = R["summary"][sub]
            out.append(f"**{P} – Constant-gate control.** K6 reaches BA {self.ms(S['K6']['BA'])}% and K6c "
                       f"(v = 0) {self.ms(S['K6c']['BA'])}%; BA(K6) minus BA(K6c) = {self.f(b['dBA'])} points, "
                       f"95% CI [{self.f(b['dBA_lo'])}, {self.f(b['dBA_hi'])}], bootstrap p = {self.p(b['dBA_p'])}.")
        D = R.get("pairs", {}).get("deltas", {})
        if D:
            parts = []
            for key, b in D.items():
                comp, rule = key.split("_")
                same = "E+E" if comp.endswith("EE") else "R+R"
                parts.append(f"{rule}: E+R − {same} = {self.f(b['dBA'])} [{self.f(b['dBA_lo'])}, {self.f(b['dBA_hi'])}]")
            out.append(f"**{P} – Same-architecture pairs (BA difference, points, 95% CI).** " + "; ".join(parts) + ".")
        return out

    # ------------------------------------------------------------ write all
    def write(self) -> list:
        tdir = os.path.join(self.wd, "tables")
        os.makedirs(tdir, exist_ok=True)
        md = []
        tm = self.table_models()
        tm.to_csv(os.path.join(tdir, "table2_models.csv"), index=False)
        te = self.table_env()
        te.to_csv(os.path.join(tdir, "table3_env.csv"), index=False)
        tb = self.table_bias()
        tb.to_csv(os.path.join(tdir, "table6_bias.csv"), index=False)
        md.append(self.text())
        md.append("\n### Table 1. Data\n")
        md.append(pd.read_csv(os.path.join(tdir, "table1_dataset.csv")).to_markdown(index=False))
        md.append("\n### Models and cost\n")
        md.append(tm.to_markdown(index=False))
        md.append("\n### Colab environment and settings\n")
        md.append(te.to_markdown(index=False))
        md.append("\n### Shortcut check\n")
        md.append(tb.to_markdown(index=False))
        for P in self.cfg.protocols:
            if P not in self.res:
                continue
            for title, fn, name in (
                    ("Main results", self.table_main, "table4_main"),
                    ("Complementarity", self.table_pairs, "table5_pairs"),
                    ("Mixed minus same-architecture pairs", self.table_pair_deltas, "table5b_pair_deltas"),
                    ("K6 and the constant gate K6c", self.table_k6_gate, "table9_k6_gate"),
                    ("Per image source (%)", self.table_per_generator, "table7_per_generator"),
                    ("By JPEG quality", self.table_qf, "table8_qf")):
                t = fn(P)
                t.to_csv(os.path.join(tdir, f"{name}_{P}.csv"), index=False)
                md.append(f"\n### {title} – {P}\n")
                md.append(t.to_markdown(index=False))
        p = os.path.join(self.wd, "results", "results_en.md")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n\n".join(md) + "\n")
        return [p]

    def bundle(self) -> str:
        """paper_assets.zip: figures, tables, results (text, JSON, test arrays),
        training histories and logs: everything the figures and the report need,
        so a later Colab session can continue from this file without Drive."""
        z = os.path.join(self.wd, "paper_assets.zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for pat in ("figures/*/*.png", "tables/*.csv", "results/*.md", "results/*.json", "results/*.npz",
                        "runs/*/*/done.json", "env/*.json", "logs/pipeline.log", "logs/worker_*.out"):
                for f in glob.glob(os.path.join(self.wd, pat)):
                    zf.write(f, os.path.relpath(f, self.wd))
        return z
