#!/usr/bin/env python3
"""Hyper-parameter and per-seed files of the code package, and the two compact
supplementary tables made from the same sources.

    python tools/make_package_tables.py OUT [--tables-dir DIR] [--sd-json FILE] [--sources FILE]
        [--fcc-classical CSV] [--fcc-deep CSV] [--dow-classical CSV] [--dow-deep CSV]
        [--dow-deep-retuned CSV] [--dow-retuned-hparams JSON] [--tree-per-seed CSV]
        [--tree-search-dir DIR] [--manifest JSON] [--selected-fcc CSV] [--selected-dow CSV]

The inputs default to the files of this repository (--root, default the parent of tools/).  With OUT = .
(run from the repository root) the files below replace the shipped ones.

Writes, under OUT:
  results/per_seed/dow_per_seed.csv           every base on Dow, per seed
  results/per_seed/fcc_per_seed.csv           every base on FCC, per retention level and seed
  results/per_seed/dow_retune_per_seed.csv    Dow re-tuning check, 8 networks and 4 trees, per seed
  configs/hparams/search_spaces.csv           every base on both processes: what is tuned, how, budget,
                                              validation segment, configuration used
  configs/hparams/selected_per_fit.csv        values chosen inside every reported fit
  configs/hparams/dow_retune_search.csv       Dow re-tuning searches: spaces, budgets, best configurations
and, under --tables-dir (default $CEP_PAPER_DIR/tables/supp, i.e. paper/tables/supp in the repository):
  supp_hparams_budget.tex                     compact table: selection, budget and validation by model group
  supp_dow_retune.tex                         Dow re-tuning check, seed means
With --sd-json FILE: the largest across-seed SD of the corrected R2 (results/per_seed/README.md);
with --sources FILE: the input files and their SHA-256.

"Corrected" is the base plus the training-calibrated EMA, i.e. mode "ema_adaptive" in the
result files.  Only R2, the selected gain and the inner-CV R2 are written: no assay values,
no times, no file paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

MODE = "ema_adaptive"
CLASSICAL = ["Ridge", "Lasso", "ElasticNet", "Huber", "PLS", "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
HYBRID = ["KSF-Net"]
NETS = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer"]
RNNS = ["LSTM", "BiLSTM", "GRU"]
NETWORKS = NETS + RNNS
TREES = ["RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
ORDER = CLASSICAL + HYBRID + NETWORKS
RET = [50, 30, 20, 10, 5, 3, 2, 1]
SEEDS = [42, 52, 62]
LABEL = {"RandomForest": "Random forest"}        # display name of Table 1 in the main text


def family(b):
    return "classical" if b in CLASSICAL else "hybrid" if b in HYBRID else "network"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- search spaces
# Network spaces are read from the suggest_* calls in the code (code_spaces); the classical grids
# are short and written out here (they are the grids in run_sparse_lab_sweep.py,
# run_sparse_lab_dow.py and run_base_model_swap.py).
NET_FUNCS = {"DLinear": "build_dlinear", "PatchTST": "build_patchtst", "TSMixer": "build_tsmixer",
             "Transformer": "build_transformer", "iTransformer": "build_itransformer"}
# trial 1 of the Dow network searches for the three recurrent networks (a default written in
# the Dow tuning script; the reported results do not use it)
RNN_DOW_TRIAL1 = {"hidden": 128, "num_layers": 2, "dropout": 0.1, "lr": 0.001, "batch_size": 256}
# training of the reported network runs (both processes)
NET_TRAINING = ("AdamW (weight decay 0), cosine learning-rate schedule, gradient-norm clip 1, MSE loss, "
                "at most 200 epochs, early-stopping patience 30")


def fmt(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
        return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
    return f"{v:g}"


def _suggests(fn, model):
    """suggest_* calls inside function node fn, following if-branches on the model name."""
    import ast
    out = []

    def visit(nodes):
        for n in nodes:
            if isinstance(n, ast.If):
                names = {x.id for x in ast.walk(n.test) if isinstance(x, ast.Name)}
                if names & {"m", "model", "model_name"} and model is not None:
                    env = {k: model for k in ("m", "model", "model_name")}
                    hit = eval(compile(ast.Expression(n.test), "<test>", "eval"), {}, env)
                    visit(n.body if hit else n.orelse)
                    continue
            for c in ast.walk(n):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                        and c.func.attr.startswith("suggest_")):
                    args = [ast.literal_eval(x) for x in c.args]
                    kw = {k.arg: ast.literal_eval(k.value) for k in c.keywords}
                    out.append((args[0], c.func.attr[8:], args[1:], kw))
    visit(fn.body)
    return out


def _func(path, name):
    import ast
    tree = ast.parse(Path(path).read_text())
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(hits) != 1:
        raise SystemExit(f"{path}: {len(hits)} functions named {name}")
    return hits[0]


def _render(calls):
    parts, names = [], []
    for name, kind, args, kw in calls:
        if kind == "categorical":
            parts.append(f"{name} {{" + ", ".join(fmt(v) for v in args[0]) + "}")
        elif kind in ("int", "float"):
            parts.append(f"{name} {fmt(args[0])} to {fmt(args[1])}" + (" (log)" if kw.get("log") else ""))
        else:
            raise SystemExit(f"unknown suggest_{kind}")
        names.append(name)
    if len(set(names)) != len(names):
        raise SystemExit(f"repeated hyper-parameter in {names}")
    return "; ".join(parts), names


def json_dim(d):
    """One dimension of a search space stored as JSON by the tree re-tuning scripts."""
    if d["kind"] == "cat":
        ch = d["choices"]
        ints = [c for c in ch if c is not None]
        if ints == list(range(min(ints), max(ints) + 1)) and len(ints) > 3:
            return f"{d['name']} {ints[0]} to {ints[-1]}" + (" or unlimited" if None in ch else "")
        return f"{d['name']} {{" + ", ".join("unlimited" if c is None else fmt(c) for c in ch) + "}"
    return f"{d['name']} {fmt(d['low'])} to {fmt(d['high'])}" + (" (log)" if d.get("log") else "")


def code_spaces(src):
    """Search spaces of the FCC searches and the Dow network re-tuning check, read from the code."""
    src = Path(src)
    fcc, dow = {}, {}
    for m, f in (("RandomForest", "build_randomforest"), ("XGBoost", "build_xgboost")):
        calls = [("learning_rate" if n == "lr" else n, k, a, kw)
                 for n, k, a, kw in _suggests(_func(src / "_bench_sklearn.py", f), m)]
        fcc[m] = _render(calls)
    common = _suggests(_func(src / "_bench_pytorch.py", "objective"), None)
    for m, f in NET_FUNCS.items():
        text, names = _render(_suggests(_func(src / "_bench_pytorch.py", f), m) + common)
        if m == "TSMixer" and "hidden" in names:
            text = text.replace("hidden {", "hidden (both hidden_time and hidden_feat) {")
        fcc[m] = (text, names)
    for m in RNNS:
        fcc[m] = _render(_suggests(_func(src / "tune_deep_fcc.py", "suggest"), m))
    for m in NETWORKS:
        dow[m] = _render(_suggests(_func(src / "tune_deep_dow.py", "suggest"), m))
    return fcc, dow


CLASSICAL_CV = {
    "Ridge": dict(hp="alpha", space="alpha in {1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4}", n="7",
                  sel="5-fold rolling-origin CV (TimeSeriesSplit), R2; standardised inputs"),
    "Lasso": dict(hp="alpha", space="alpha: 100-point log path from 1e-3*alpha_max to alpha_max", n="100",
                  sel="5-fold rolling-origin CV (TimeSeriesSplit), MSE; standardised inputs; 5000 iterations"),
    "ElasticNet": dict(hp="alpha, l1_ratio",
                       space="l1_ratio in {0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1} x 100-point alpha path", n="700",
                       sel="5-fold rolling-origin CV (TimeSeriesSplit), MSE; standardised inputs; 5000 iterations"),
    "Huber": dict(hp="epsilon, alpha", space="epsilon in {1.35, 2} x alpha in {1e-2, 1, 1e2, 1e4}", n="8",
                  sel="3-fold rolling-origin CV (TimeSeriesSplit), R2; standardised inputs; 500 iterations"),
    "PLS": dict(hp="n_components", space="n_components in {2, 3, 4, 5, 6, 8, 10}", n="7",
                sel="5-fold rolling-origin CV (TimeSeriesSplit), R2; standardised inputs"),
}


def cfg(d):
    """Configuration as compact JSON (keys sorted, floats to 4 significant digits where long)."""
    def r(v):
        if isinstance(v, float) and not float(v).is_integer():
            return float(f"{v:.4g}")
        return v
    return json.dumps({k: r(v) for k, v in sorted(d.items())}, separators=(", ", ": "))


# ---------------------------------------------------------------- loaders
def load_runs(path, process):
    d = pd.read_csv(path)
    d = d[d["mode"] == MODE].copy()
    d["process"] = process
    return d


def per_seed(fcc_c, fcc_d, dow_c, dow_d):
    dow = pd.concat([load_runs(dow_c, "Dow"), load_runs(dow_d, "Dow")])
    fcc = pd.concat([load_runs(fcc_c, "FCC"), load_runs(fcc_d, "FCC")])
    rows_dow, rows_fcc = [], []
    for b in ORDER:
        g = dow[dow.base_model == b]
        if len(g) != 3 or sorted(g.seed) != SEEDS:
            raise SystemExit(f"Dow {b}: expected seeds {SEEDS}, got {sorted(g.seed)}")
        for _, r in g.sort_values("seed").iterrows():
            rows_dow.append(dict(base=b, family=family(b), seed=int(r.seed), static_r2=r.base_test_r2,
                                 corrected_r2=r.arrc_r2, ema_alpha=r.ema_alpha, persistence_r2=r.persistence_r2))
        g = fcc[fcc.base_model == b]
        if len(g) != 24:
            raise SystemExit(f"FCC {b}: expected 24 rows (8 levels x 3 seeds), got {len(g)}")
        for p in RET:
            for _, r in g[g.param == p].sort_values("seed").iterrows():
                rows_fcc.append(dict(base=b, family=family(b), retention_pct=p, seed=int(r.seed),
                                     static_r2=r.base_test_r2, corrected_r2=r.arrc_r2, ema_alpha=r.ema_alpha,
                                     persistence_r2=r.persistence_r2))
    return pd.DataFrame(rows_dow), pd.DataFrame(rows_fcc)


def retune(dow_d, dow_tuned, tuned_hp, tree_csv, tree_dir, dow_spaces, deploy):
    used = load_runs(dow_d, "Dow")
    ret = load_runs(dow_tuned, "Dow")
    hp = json.loads(Path(tuned_hp).read_text())
    rows, search = [], []
    for m in NETWORKS:
        for conf, src, cv in (("used", used, None), ("re-tuned", ret, hp[m]["best_inner_val_r2"])):
            g = src[src.base_model == m].sort_values("seed")
            if sorted(g.seed) != SEEDS:
                raise SystemExit(f"re-tune {m} {conf}: seeds {sorted(g.seed)}")
            for _, r in g.iterrows():
                rows.append(dict(model=m, family="network", configuration=conf, seed=int(r.seed),
                                 static_r2=r.base_test_r2, corrected_r2=r.arrc_r2, ema_alpha=r.ema_alpha,
                                 persistence_r2=r.persistence_r2, inner_cv_r2=cv))
    t = pd.read_csv(tree_csv)
    t = t[t["mode"] == MODE]
    js = {m: json.loads((Path(tree_dir) / f"{m}_search.json").read_text()) for m in TREES}
    for m in TREES:
        for conf, key, label in (("used", "handset", "hand-set"), ("re-tuned", "best", "re-tuned")):
            g = t[(t.model == m) & (t.configuration == label)].sort_values("seed")
            if sorted(g.seed) != SEEDS:
                raise SystemExit(f"tree re-tune {m} {label}: seeds {sorted(g.seed)}")
            for _, r in g.iterrows():
                rows.append(dict(model=m, family="tree", configuration=conf, seed=int(r.seed),
                                 static_r2=r.static_r2, corrected_r2=r.corrected_r2, ema_alpha=r.ema_alpha,
                                 persistence_r2=r.persistence_r2, inner_cv_r2=js[m][key]["cv_median"]))
    # searches
    for m in NETWORKS:
        trial1 = RNN_DOW_TRIAL1 if m in RNNS else None
        search.append(dict(
            model=m, family="network", n_trials=hp[m]["n_trials"],
            sampler="Optuna TPE, seed 42 (first 10 trials random)",
            objective="median R2 over 5 contiguous, unshuffled blocks of the 1585 training assays; "
                      "the last 10% of each training part for early stopping; validation assays never used",
            search_space=dow_spaces[m][0],
            trial1="hand-set default of the tuning script: " + cfg(trial1) + " (not used for any reported result)"
            if trial1 else "the configuration used in the paper (selected on FCC)",
            configuration_used=cfg(deploy[m]),
            used_inner_cv_r2=None,
            best_trial=None, best_configuration=cfg(hp[m]["params"]),
            best_inner_cv_r2=hp[m]["best_inner_val_r2"]))
    for m in TREES:
        j = js[m]
        space = "; ".join(json_dim(d) for d in j["space"])
        search.append(dict(
            model=m, family="tree", n_trials=j["n_trials"],
            sampler="Optuna TPE, seed 42 (first 10 trials random)",
            objective="median R2 over the same 5 blocks of the training assays (no early stopping; "
                      "each fold fitted on the other four blocks); model seed 42; validation assays never used",
            search_space=space,
            trial1="the hand-set configuration used in the paper",
            configuration_used=cfg(j["handset"]["params"]),
            used_inner_cv_r2=j["handset"]["cv_median"],
            best_trial=int(j["best"]["trial"]) + 1, best_configuration=cfg(j["best"]["params"]),
            best_inner_cv_r2=j["best"]["cv_median"]))
    return pd.DataFrame(rows), pd.DataFrame(search)


def selected(sel_fcc, sel_dow):
    d = pd.concat([pd.read_csv(sel_fcc), pd.read_csv(sel_dow)])
    d = d.rename(columns={"retention": "retention_pct", "n_train": "n_train_labels"})
    d["retention_pct"] = d["retention_pct"].astype(int)
    d.loc[d.process == "Dow", "retention_pct"] = 100
    return d[["process", "base", "retention_pct", "seed", "n_train_labels", "selected"]]


def search_spaces(man, fcc_spaces):
    deep = man["deep"]
    rows = []
    for proc in ("FCC", "Dow"):
        for b in CLASSICAL[:5]:
            c = CLASSICAL_CV[b]
            rows.append(dict(base=b, family="classical", process=proc, tuned="in every fit",
                             hyperparameters=c["hp"], search_space=c["space"], selection=c["sel"],
                             budget=f"full grid ({c['n']} candidates)",
                             validation_segment="rolling-origin folds of the surviving training labels",
                             configuration_used="selected in every fit: selected_per_fit.csv"))
        for e in man["classical"][5:]:
            b = e["base"]
            if b == "KSF-Net":
                rows.append(dict(
                    base=b, family="hybrid", process=proc, tuned="no (fusion weight fitted in every fit)",
                    hyperparameters="fusion weight of the Ridge branch",
                    search_space="",
                    selection="fusion weight fitted on 3-fold rolling-origin out-of-fold predictions inside the "
                              "training labels",
                    budget="",
                    validation_segment="rolling-origin folds of the surviving training labels; the HistGBDT branch "
                                       "keeps scikit-learn's early stopping (random 10% of its labels when more "
                                       "than 10000)",
                    configuration_used=("key inputs (FCC: 7 variables at the 3 most recent window positions, "
                                        "21 inputs; Dow: 11 variables at all lags, 66 inputs) always kept, plus at "
                                        "most 15 inputs ranked by stability over 30 bootstrap ElasticNet fits "
                                        "(alpha 0.01, l1_ratio 0.5, 70% subsamples, stability >= 0.5); "
                                        + ("slow-feature analysis with 10+10 components; " if proc == "FCC" else "")
                                        + "Ridge (alpha 1) and HistGBDT branches; fits on the first 80% of the "
                                          "surviving labels; values per fit: selected_per_fit.csv")))
                continue
            conf = e["fcc" if proc == "FCC" else "dow"]
            conf = dict(conf)
            if b == "XGBoost":
                conf["min_child_weight"] = 1
            if b in ("RandomForest", "XGBoost") and proc == "FCC":
                rows.append(dict(
                    base=b, family="classical", process=proc, tuned="once, on the dense FCC training split",
                    hyperparameters=", ".join(fcc_spaces[b][1]),
                    search_space=fcc_spaces[b][0],
                    selection="Optuna, 5 trials (random start-up), 3-fold rolling-origin CV, R2"
                              + ("; the selected min_child_weight (2) was not carried over (default 1)"
                                 if b == "XGBoost" else ""),
                    budget="5 trials", validation_segment="rolling-origin folds of the dense FCC training split",
                    configuration_used=cfg(conf)))
            else:
                origin = ("not tuned; the FCC random-forest configuration" if b == "ExtraTrees"
                          else "not tuned (hand-set)")
                rows.append(dict(
                    base=b, family="classical", process=proc, tuned=origin, hyperparameters="", search_space="",
                    selection="", budget="",
                    validation_segment=("scikit-learn early stopping on a random 10% of the training labels when "
                                        "more than 10000 (FCC 50, 30 and 20%); never stopped before 300 iterations"
                                        if b == "HistGBDT" and proc == "FCC" else ""),
                    configuration_used=cfg(conf)))
        for m in NETWORKS:
            rows.append(dict(
                base=m, family="network", process=proc, tuned="once, on the dense FCC benchmark",
                hyperparameters=", ".join(fcc_spaces[m][1]),
                search_space=fcc_spaces[m][0],
                selection=("Optuna TPE (seed 42), one training seed (42) per trial; "
                           + ("maximum validation R2, up to 200 epochs" if m in RNNS
                              else "minimum validation MSE, up to 300 epochs") + "; early stopping patience 30"),
                budget=f"{deep['fcc_budget'][m]} trials" + (" (all random start-up)" if deep['fcc_budget'][m] <= 10 else ""),
                validation_segment=("search: FCC validation block (10399 windows), all labels; reported runs: "
                                    + ("early stopping on the validation labels that survive an independent mask "
                                       "of the same retention (seed s+2000)" if proc == "FCC"
                                       else "early stopping on the last 15% of the training assays")),
                configuration_used=cfg(deep["deploy_config"][m]),
                training=NET_TRAINING))
    order = {b: i for i, b in enumerate(ORDER)}
    df = pd.DataFrame(rows)
    df["_o"] = df.base.map(order)
    df["_p"] = df.process.map({"FCC": 0, "Dow": 1})
    return df.sort_values(["_o", "_p"]).drop(columns=["_o", "_p"])


# ---------------------------------------------------------------- SD summary
def sd_summary(dow, fcc, rt):
    out = {"definition": "sample standard deviation (ddof 1) over the 3 seeds of the corrected (deployed) R2; "
                         "on FCC each seed also sets the label masks"}

    def top(d, keys):
        s = d.groupby(keys).corrected_r2.std(ddof=1)
        i = s.idxmax()
        return {"sd": round(float(s.max()), 5), "at": i if isinstance(i, str) else list(map(str, i))}
    out["dow_classical_and_hybrid"] = top(dow[dow.family != "network"], "base")
    out["dow_classical_only"] = top(dow[dow.family == "classical"], "base")
    out["dow_networks"] = top(dow[dow.family == "network"], "base")
    out["fcc_by_level"] = {}
    for p in RET:
        f = fcc[fcc.retention_pct == p]
        out["fcc_by_level"][str(p)] = {"classical_and_hybrid": top(f[f.family != "network"], "base"),
                                       "classical_only": top(f[f.family == "classical"], "base"),
                                       "networks": top(f[f.family == "network"], "base")}
    out["fcc_classical_and_hybrid_all_levels"] = top(fcc[fcc.family != "network"], ["base", "retention_pct"])
    out["fcc_networks_all_levels"] = top(fcc[fcc.family == "network"], ["base", "retention_pct"])
    out["dow_retune_used_networks"] = top(rt[(rt.family == "network") & (rt.configuration == "used")], "model")
    out["dow_retune_retuned_networks"] = top(rt[(rt.family == "network") & (rt.configuration == "re-tuned")], "model")
    return out


# ---------------------------------------------------------------- tables
def tsep(n):
    return f"{n:,}".replace(",", "{,}")


def f3(v):
    s = f"{v:.3f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def tex_budget(man):
    p = man["protocol"]
    alphas = ", ".join(f"{a:g}" for a in p["alpha_grid"])
    rows = [
        (r"Ridge, Lasso, ElasticNet, Huber, PLS",
         r"penalty $\alpha$ (not PLS); $\ell_1$ ratio (ElasticNet); $\epsilon$ (Huber); components (PLS)",
         r"rolling-origin CV inside every fit, re-run in every cell and out-of-fold refit (5 folds; Huber 3); "
         r"full grid of 7, 100, $7\times100$, 8 and 7 candidates",
         r"CV folds of the surviving training labels"),
        (r"Random forest, XGBoost",
         r"trees, depth, min.\ leaf size, max.\ features (random forest); trees, depth, learning rate, "
         r"min.\ child weight, row and column fractions (XGBoost)",
         r"FCC: selected once, 5 Optuna trials (all random start-up), 3-fold rolling-origin CV on the dense "
         r"training split; Dow: hand-set",
         r"folds of the dense FCC training split"),
        (r"ExtraTrees, HistGBDT, KSF-Net",
         r"none; KSF-Net fits the weight of its Ridge branch in every fit",
         r"ExtraTrees: the FCC random-forest configuration; HistGBDT: hand-set; KSF-Net: weight from 3-fold "
         r"rolling-origin out-of-fold predictions",
         r"HistGBDT (alone and in KSF-Net): scikit-learn early stopping on a random 10\% of the labels when "
         r"there are more than 10{,}000"),
        (r"DLinear, PatchTST, TSMixer, Transformer, iTransformer",
         r"architecture, dropout, learning rate, batch size",
         r"selected once on the dense FCC benchmark, used on both processes: Optuna (TPE, seed 42), 5 trials "
         r"(all random start-up), minimum validation MSE",
         r"search: FCC validation block; runs: early stopping on the surviving validation labels (FCC) or the "
         r"last 15\% of the training assays (Dow)"),
        (r"LSTM, BiLSTM, GRU",
         r"hidden units, layers, dropout, learning rate, batch size",
         r"as above, 15 trials, maximum validation $R^2$",
         r"as above"),
        (r"Correction gain (every base)",
         r"$\hat\alpha$",
         rf"{len(p['alpha_grid'])} candidates ({alphas}), 70/30 forward split of the out-of-fold base residuals",
         r"out-of-fold residuals inside the training labels: 5-fold expanding window (classical), one 70/30 "
         r"split (FCC networks), the 15\% early-stopping tail (Dow networks)"),
    ]
    body = "\n\\addlinespace[2pt]\n".join(" & ".join(r) + r" \\" for r in rows)
    s = man["protocol"]["seeds"]
    return rf"""% Generated by make_package_tables.py -- do not edit by hand.
\begin{{table}}[t]
\centering
\caption{{Hyper-parameter selection by model group. No hyper-parameter or correction parameter is chosen on a scored segment (FCC test block; Dow validation assays). FCC: {tsep(p['fcc_rows'])} rows in time order, giving 83{{,}}192 training, 10{{,}}399 validation and 10{{,}}400 test windows; only the training labels that survive the retention mask are used. Dow: the {tsep(p['dow_train_assays'])} training assays; the {p['dow_val_assays']} validation assays are scored. Seeds {s[0]}, {s[1]} and {s[2]} for every base at every retention level; on FCC, seed $s$ sets the training-label mask, $s+1000$ the feedback mask, $s+2000$ the mask on the networks' validation labels, and $s$ all model randomness; on Dow, where every assay is kept and fed back, the seed sets model randomness only. Search spaces and the values selected in every fit are in \texttt{{configs/hparams/}} of the code package.}}
\label{{tab:supp_hparams_budget}}
\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\raggedright\arraybackslash}}p{{0.15\textwidth}}>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X>{{\raggedright\arraybackslash}}X@{{}}}}
\toprule
Bases & Tuned hyper-parameters & Selection and budget & Validation segment \\
\midrule
{body}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""


def tex_retune(rt):
    m = rt.groupby(["model", "configuration"])[["static_r2", "corrected_r2"]].mean()
    pers = sorted(rt.persistence_r2.round(5).unique())
    if len(pers) != 1:
        raise SystemExit(f"persistence differs between runs: {pers}")
    lines = []
    for grp, models in (("network", NETWORKS), ("tree", TREES)):
        for x in models:
            u, r = m.loc[(x, "used")], m.loc[(x, "re-tuned")]
            lines.append(f"{LABEL.get(x, x)} & {f3(u.static_r2)} & {f3(r.static_r2)} & "
                         f"{f3(u.corrected_r2)} & {f3(r.corrected_r2)} \\\\")
        if grp == "network":
            lines.append(r"\midrule")
    body = "\n".join(lines)
    return rf"""% Generated by make_package_tables.py -- do not edit by hand.
\begin{{table}}[t]
\centering
\caption{{Dow re-tuning check (robustness only; not used for the reported results). $R^2$ on the 628 validation assays, mean over the seeds 42, 52 and 62, of each base alone (static) and with the training-calibrated EMA (corrected, gain re-selected for each configuration), for the configuration used in the paper and for the best of 25 Dow trials (Optuna, TPE, seed 42). Search objective: the median $R^2$ over five contiguous, unshuffled blocks of the 1{{,}}585 training assays (networks stop early on the last 10\% of each training part); the validation assays are never used. Used: for the networks, the configuration selected on FCC (Table~\ref{{tab:supp_hparams_budget}}); for the tree ensembles, the hand-set configuration, recomputed in the re-tuning run. Trial 1 of each search is the configuration used, except for the three recurrent networks, whose trial 1 is a default of the tuning script. Persistence: {pers[0]:.3f}. Per-seed values, search spaces and configurations: \texttt{{results/per\_seed/dow\_retune\_per\_seed.csv}} and \texttt{{configs/hparams/dow\_retune\_search.csv}} in the code package.}}
\label{{tab:supp_dow_retune}}
\footnotesize
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Static}} & \multicolumn{{2}}{{c}}{{Corrected}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
Model & Used & Re-tuned & Used & Re-tuned \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


# ---------------------------------------------------------------- main
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=here.parent, help="repository root (default: parent of tools/)")
    ap.add_argument("--fcc-classical"); ap.add_argument("--fcc-deep")
    ap.add_argument("--dow-classical"); ap.add_argument("--dow-deep")
    ap.add_argument("--dow-deep-retuned"); ap.add_argument("--dow-retuned-hparams")
    ap.add_argument("--tree-per-seed"); ap.add_argument("--tree-search-dir")
    ap.add_argument("--manifest"); ap.add_argument("--selected-fcc"); ap.add_argument("--selected-dow")
    ap.add_argument("--src", help="src/ of the repository, to check the transcribed search spaces")
    ap.add_argument("--tables-dir", type=Path, help="where the two LaTeX tables go (default "
                    "$CEP_PAPER_DIR/tables/supp, i.e. paper/tables/supp in the repository)")
    ap.add_argument("--sd-json", type=Path, help="also write the across-seed SD summary to this file")
    ap.add_argument("--sources", type=Path, help="also write the input files and their SHA-256 to this file")
    a = ap.parse_args()
    R = a.root
    sl = R / "results" / "sparse_lab"
    inp = dict(
        fcc_classical=a.fcc_classical or sl / "fcc_sparse_lab_classical.csv",
        fcc_deep=a.fcc_deep or sl / "fcc_sparse_lab_deep.csv",
        dow_classical=a.dow_classical or sl / "dow_real_cadence_classical.csv",
        dow_deep=a.dow_deep or sl / "dow_real_cadence_deep.csv",
        dow_deep_retuned=a.dow_deep_retuned or sl / "dow_real_cadence_deep_tuned.csv",
        dow_retuned_hparams=a.dow_retuned_hparams or sl / "_rebaseline_2026-07-10" / "tuned_dow_deep_hparams.json",
        tree_per_seed=a.tree_per_seed or R / "results" / "dow_tree_retune" / "dow_tree_retune_per_seed.csv",
        tree_search_dir=a.tree_search_dir or R / "results" / "dow_tree_retune" / "search",
        manifest=a.manifest or R / "configs" / "hparams" / "hparam_manifest.json",
        selected_fcc=a.selected_fcc or R / "results" / "hparams" / "selected_hparams_fcc.csv",
        selected_dow=a.selected_dow or R / "results" / "hparams" / "selected_hparams_dow.csv",
    )
    fcc_spaces, dow_spaces = code_spaces(a.src or (R / "src"))
    man = json.loads(Path(inp["manifest"]).read_text())
    dow, fcc = per_seed(inp["fcc_classical"], inp["fcc_deep"], inp["dow_classical"], inp["dow_deep"])
    rt, rs = retune(inp["dow_deep"], inp["dow_deep_retuned"], inp["dow_retuned_hparams"],
                    inp["tree_per_seed"], inp["tree_search_dir"], dow_spaces, man["deep"]["deploy_config"])
    sel = selected(inp["selected_fcc"], inp["selected_dow"])
    ss = search_spaces(man, fcc_spaces)

    out = a.out
    tables = a.tables_dir or Path(os.environ.get("CEP_PAPER_DIR", R / "paper")) / "tables" / "supp"
    (out / "results" / "per_seed").mkdir(parents=True, exist_ok=True)
    (out / "configs" / "hparams").mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    fl = "%.10g"
    dow.to_csv(out / "results" / "per_seed" / "dow_per_seed.csv", index=False, float_format=fl)
    fcc.to_csv(out / "results" / "per_seed" / "fcc_per_seed.csv", index=False, float_format=fl)
    rt.to_csv(out / "results" / "per_seed" / "dow_retune_per_seed.csv", index=False, float_format=fl)
    ss.to_csv(out / "configs" / "hparams" / "search_spaces.csv", index=False)
    sel.to_csv(out / "configs" / "hparams" / "selected_per_fit.csv", index=False)
    rs.to_csv(out / "configs" / "hparams" / "dow_retune_search.csv", index=False, float_format=fl)
    (tables / "supp_hparams_budget.tex").write_text(tex_budget(man))
    (tables / "supp_dow_retune.tex").write_text(tex_retune(rt))
    if a.sd_json:
        a.sd_json.write_text(json.dumps(sd_summary(dow, fcc, rt), indent=1) + "\n")
    if a.sources:
        a.sources.write_text("".join(f"{k}: {Path(v).name}  sha256 {sha(v) if Path(v).is_file() else '(dir)'}\n"
                                     for k, v in inp.items()))
    print(f"wrote {out}: Dow {len(dow)} rows, FCC {len(fcc)}, re-tune {len(rt)}, spaces {len(ss)}, "
          f"selected {len(sel)}, searches {len(rs)}")


if __name__ == "__main__":
    main()
