"""Numbers for the figures, read from the result files (no value is typed in).

Sources (defaults relative to the package root):

    results/sparse_lab/fcc_sparse_lab_classical.csv   FCC, 10 classical and hybrid bases, masks 42/52/62
    results/sparse_lab/fcc_sparse_lab_deep.csv        FCC, 8 networks
    results/sparse_lab/dow_real_cadence_classical.csv Dow, 10 classical and hybrid bases
    results/sparse_lab/dow_real_cadence_deep.csv      Dow, 8 networks
    results/sparse_lab/fcc_mask_repeats.csv           FCC, 9 classical bases, masks 72..132 (Figure 5b)
    dow_thinning_18models.csv                          Dow, every k-th assay returning (Figure 5b)
    dow_18models_rules_persistence.csv                 Dow, constant-gain rules per base (Figure 6b)
    Dow assay times through the package's loader       run_base_model_swap.load_dow, as run_sparse_lab_dow

The aggregation copies src/build_paper_numbers.py, so a figure and the text macro it illustrates are the
same number: corrector mode "ema_adaptive" (the training-calibrated EMA), cells with fewer than 200
training labels dropped, seed (and FCC retention) means per base; a base is valid on a process when its
mean static R2, rounded to 3 decimals, is >= 0 (__per_method__ / f_valid).  Within-process Spearman
correlations are computed on the 3-decimal means (build_paper_numbers._sparse_per_method rounds before
agg_static_deployed_spearman); the cross-process correlation on the unrounded means (agg_xproc_spearman).
Each function below names the macro or the table whose definition it copies.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MODE = "ema_adaptive"
MIN_LABELS = 200
FAMILY = {"HistGBDT": "Tree", "ExtraTrees": "Tree", "XGBoost": "Tree", "RandomForest": "Tree",
          "PLS": "Linear", "Huber": "Linear", "Lasso": "Linear", "ElasticNet": "Linear", "Ridge": "Linear",
          "KSF-Net": "Hybrid", "Transformer": "Deep TS", "DLinear": "Deep TS", "PatchTST": "Deep TS",
          "TSMixer": "Deep TS", "iTransformer": "Deep TS", "LSTM": "Recurrent", "BiLSTM": "Recurrent",
          "GRU": "Recurrent"}
LABEL = {"RandomForest": "Random forest"}
CLASSICAL_HYBRID = ("Linear", "Tree", "Hybrid")
# build_revision_numbers.BASE_SETS: classical base set of the FCC ten-mask density analysis
BASE_SETS = {"nine": ["HistGBDT", "ExtraTrees", "XGBoost", "RandomForest", "PLS", "Huber", "Lasso", "ElasticNet",
                      "Ridge"],
             "five": ["HistGBDT", "PLS", "Lasso", "ElasticNet", "Ridge"]}
SRC_KEYS = ("fcc_classical", "fcc_deep", "dow_classical", "dow_deep")
EXTRA_KEYS = ("fcc_repeats", "dow_thinning", "dow_rules")
PKG = Path(__file__).resolve().parents[2]                  # package root
DEFAULT_THINNING = PKG / "analysis/correctors/inputs/dow_thinning_18models.csv"
DEFAULT_DOW_RULES = PKG / "analysis/correctors/inputs/dow_18models_rules_persistence.csv"
DEFAULT_REVNUM = PKG / "analysis/revision_numbers/expected/revision_numbers.json"


def add_source_args(ap: argparse.ArgumentParser):
    ap.add_argument("--bundle", default=str(PKG), help="package root (the folder with src/ and results/)")
    for k in SRC_KEYS + EXTRA_KEYS:
        ap.add_argument(f"--{k.replace('_', '-')}", default=None, help=f"override the {k} CSV")
    ap.add_argument("--tag", default="results of this package", help="written into the figure's provenance file")


def sources(a) -> dict:
    sl = Path(a.bundle) / "results/sparse_lab"
    default = dict(fcc_classical=sl / "fcc_sparse_lab_classical.csv", fcc_deep=sl / "fcc_sparse_lab_deep.csv",
                   dow_classical=sl / "dow_real_cadence_classical.csv", dow_deep=sl / "dow_real_cadence_deep.csv",
                   fcc_repeats=sl / "fcc_mask_repeats.csv", dow_thinning=DEFAULT_THINNING,
                   dow_rules=DEFAULT_DOW_RULES)
    return {k: Path(getattr(a, k, None) or default[k]) for k in SRC_KEYS + EXTRA_KEYS}


def _col(d: pd.DataFrame, name: str) -> np.ndarray:
    return d[name].astype(float).values if name in d.columns else np.full(len(d), np.nan)


def cells(src: dict, modes=(MODE,)) -> pd.DataFrame:
    """One row per (process, base, seed, retention[, mode]) of the canonical cells: static and corrected R2,
    alpha-hat, persistence, and the realised mean gap between returned labels (FCC L_eff_hours,
    Dow assay_gap_mean_h; the Dow network CSV does not record it).  Default: the headline rule only."""
    out = []
    for k in SRC_KEYS:
        path = src[k]
        d = pd.read_csv(path)
        d = d[d["mode"].isin(modes)].copy()
        proc = "FCC" if k.startswith("fcc") else "Dow"
        if proc == "FCC":
            extra = d[(d["schedule"] != "random_uniform") | (d["D_steps"] != 0)]
            d = d[(d["schedule"] == "random_uniform") & (d["D_steps"] == 0)]
            gap = _col(d, "L_eff_hours")
        else:
            extra = d[(d["schedule"] != "regular") | (d["D_steps"] != 1)]
            d = d[(d["schedule"] == "regular") & (d["D_steps"] == 1)]
            gap = _col(d, "assay_gap_mean_h")
        if len(extra):
            print(f"[figdata] note: {path.name} has {len(extra)} {MODE} rows outside the canonical cells; "
                  f"build_paper_numbers would average them in, the figures do not")
        out.append(pd.DataFrame(dict(process=proc, src=k, mode=d["mode"].values, base_model=d["base_model"].values,
                                     seed=d["seed"].values,
                                     param=d["param"].astype(float).values,
                                     n_train_labels=d["n_train_labels"].astype(float).values,
                                     static=d["base_test_r2"].astype(float).values,
                                     corrected=d["arrc_r2"].astype(float).values,
                                     alpha=d["ema_alpha"].astype(float).values,
                                     persistence=d["persistence_r2"].astype(float).values,
                                     gap_h=gap)))
    c = pd.concat(out, ignore_index=True)
    return c[c.n_train_labels >= MIN_LABELS].reset_index(drop=True)


def per_base(c: pd.DataFrame) -> pd.DataFrame:
    """Table 1: per process and base, mean static and corrected R2 (unrounded), validity, family."""
    g = c.groupby(["process", "base_model"]).agg(static=("static", "mean"), corrected=("corrected", "mean"),
                                                 alpha=("alpha", "mean"), n_cells=("static", "size")).reset_index()
    g["valid"] = g["static"].round(3) >= 0
    g["family"] = g.base_model.map(FAMILY)
    g["label"] = g.base_model.map(lambda b: LABEL.get(b, b))
    return g


def band(pb: pd.DataFrame, process: str, families=None) -> float:
    """BandWidth<ds> / BandWidth<ds>Classical: max - min over the valid bases of the 3-decimal per-base
    deployed means (__per_method__ rounds before col_range)."""
    v = pb[(pb.process == process) & pb.valid]
    if families is not None:
        v = v[v.family.isin(families)]
    r = v.corrected.round(3)
    return float(r.max() - r.min())


def mean_valid(pb: pd.DataFrame, process: str, col: str) -> float:
    """DeployedMean<ds> (col="corrected"): mean over the valid bases of the 3-decimal per-base means."""
    v = pb[(pb.process == process) & pb.valid]
    return float(v[col].round(3).mean())


def _valid_unrounded(c: pd.DataFrame) -> pd.Series:
    """Validity as _sparse_per_sparsity, agg_fcc_alpha_at_ret and agg_alpha_mean_valid test it: the
    unrounded mean static R2 of the base on that process is >= 0."""
    return c.groupby(["process", "base_model"])["static"].transform("mean") >= 0


def per_retention(c: pd.DataFrame) -> pd.DataFrame:
    """Table 4 (FCC sparsity map), index = retention %, 50 first.
    static, corrected, gain: _sparse_per_sparsity (cells of the valid bases, mean over bases x masks,
        rounded to 3 decimals) -> FccSparsityBaseRet / FccSparsityArrcRet / FccSparsityGainRet.
    gap_h: FccSparsityHoursRet (mean L_eff_hours of the classical CSV's rows at that retention).
    alpha: agg_fcc_alpha_at_ret (mean selected alpha over the valid bases' cells, unrounded)."""
    f = c[(c.process == "FCC") & _valid_unrounded(c)].copy()
    f["gain"] = f.corrected - f.static
    g = f.groupby("param").agg(static=("static", "mean"), corrected=("corrected", "mean"), gain=("gain", "mean"),
                               n_cells=("static", "size"), n_bases=("base_model", "nunique")).round(3)
    g["alpha"] = f.groupby("param").alpha.mean()
    cl = c[(c.process == "FCC") & (c.src == "fcc_classical")]
    g["gap_h"] = cl.groupby("param").gap_h.mean()
    return g.sort_index(ascending=False)


def per_base_retention(c: pd.DataFrame, pb: pd.DataFrame) -> pd.DataFrame:
    """FCC per base and retention: seed means of static and corrected R2, with the base's validity from
    per_base.  FccBandRet<r> (agg_fcc_band_at_ret) is the range of 'corrected' over the valid bases."""
    f = c[c.process == "FCC"]
    g = f.groupby(["param", "base_model"]).agg(static=("static", "mean"), corrected=("corrected", "mean")).reset_index()
    ok = pb[pb.process == "FCC"].set_index("base_model").valid
    g["valid"] = g.base_model.map(ok)
    return g


def persistence(c: pd.DataFrame, process: str, srcs=None, tol: float = 1e-9) -> pd.Series:
    """Persistence R2 is model-free: one value per (mask, retention), identical across bases (checked).
    Returns the mean over the masks per retention (fcc_pers_<r>_m3 on the canonical masks)."""
    d = c[c.process == process]
    if srcs is not None:
        d = d[d.src.isin(srcs)]
    spread = d.groupby(["seed", "param"]).persistence.agg(lambda s: s.max() - s.min()).max()
    if spread > tol:
        raise SystemExit(f"[figdata] {process} persistence differs across bases by {spread:.2e}")
    per_mask = d.groupby(["seed", "param"]).persistence.first()
    return per_mask.groupby("param").mean().sort_index(ascending=False)


def ten_masks(src: dict, bases: str = "nine") -> pd.DataFrame:
    """FCC density analysis over ten masks (build_revision_numbers.py):
    the classical bases of the set on masks 42/52/62 (classical CSV) and 72..132 (mask repeats), D = 0,
    mode ema_adaptive, at least 200 training labels.  skill = 100 x mean over cells of
    1 - (rmse_corrected / rmse_persistence)^2; persistence and gap: means over the ten masks."""
    names = BASE_SETS[bases]
    fc = pd.read_csv(src["fcc_classical"])
    fr = pd.read_csv(src["fcc_repeats"])
    d = pd.concat([fc[fc.base_model.isin(names)], fr[fr.base_model.isin(names)]], ignore_index=True)
    d = d[(d["mode"] == MODE) & (d.D_steps == 0) & (d.n_train_labels >= MIN_LABELS)]
    cov = d.groupby(["base_model", "param"]).seed.nunique()
    if cov.min() != cov.max():
        raise SystemExit(f"[figdata] ten-mask frame is unbalanced: masks per base x retention {cov.min()}..{cov.max()}")
    d = d.assign(skill=1.0 - (d.arrc_rmse / d.persistence_rmse) ** 2)
    pm = d.groupby(["seed", "param"]).persistence_r2
    if (pm.max() - pm.min()).max() > 1e-9:
        raise SystemExit("[figdata] FCC persistence differs across bases within a mask")
    g = d.groupby("param").agg(skill=("skill", "mean"), corrected=("arrc_r2", "mean"), alpha=("ema_alpha", "mean"),
                               n_cells=("skill", "size"), n_masks=("seed", "nunique"))
    g["skill"] *= 100
    g["persistence"] = pm.first().groupby("param").mean()
    g["gap_h"] = d.groupby(["seed", "param"]).L_eff_hours.first().groupby("param").mean()
    return g.sort_index(ascending=False)


def dow_assay_times(bundle) -> np.ndarray:
    """Sampling times (h) of the Dow validation assays the corrector reads: the loader call of
    run_sparse_lab_dow (certified assay identification, spikes removed).  Needs the Dow raw data."""
    import sys
    src = str(Path(bundle) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from run_base_model_swap import load_dow   # noqa: E402
    d = load_dow(identification="certified", remove_y_spikes=True)
    return np.asarray(d["t_val"], dtype=float)


def fcc_test_masks(bundle, pcts, seed: int = 42) -> dict:
    """FCC deployment (test) label masks of the canonical runner, run_sparse_lab_sweep.run(): its loader and
    build_masks('random_uniform', pct, n_tr, n_te, seed) -- Bernoulli(pct/100) per 10-min step, test mask seeded
    seed + 1000.  Returns {pct: boolean mask}.  (The result CSVs' L_eff_hours is the mean gap of the TRAINING mask.)"""
    import sys
    src = str(Path(bundle) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import run_sparse_lab_sweep as S   # noqa: E402
    d = S.load_fcc()
    n_tr, n_te = len(d["y_train"]), len(d["y_test"])
    return {p: S.build_masks("random_uniform", p, n_tr, n_te, seed)[1] for p in pcts}


def returned_gaps(t: np.ndarray, k: int = 1) -> np.ndarray:
    """Gaps (h) between returned assays when every k-th assay returns (k = 1: all), the ~458 h campaign
    break excluded as in run_sparse_lab_dow (gap < 400 h)."""
    g = np.diff(t[::k])
    return g[g < 400.0]


def dow_thinning(src: dict, base: str = "HistGBDT") -> pd.DataFrame:
    """Dow thinning run (dow_thinning_18models.csv): every k-th validation assay returns, alpha held at
    its training value, scored on the assays that did not return.  Seed means per k."""
    th = pd.read_csv(src["dow_thinning"])
    h = th[th.base_model == base]
    return h.groupby("k").agg(skill=("adaptive_held_skill", "mean"), persistence=("persistence_r2", "mean"),
                              corrected=("adaptive_held_r2", "mean"), n_eval=("n_eval", "first"),
                              n_seeds=("seed", "nunique")).assign(skill=lambda x: 100 * x.skill)


def alpha_grid(bundle) -> list:
    """Candidate grid of the training-calibrated EMA, read from the bundle's arrc.py."""
    txt = (Path(bundle) / "src/arrc.py").read_text()
    m = re.search(r"candidates\s*=\s*\[([0-9.,\s]+)\]", txt)
    if not m:
        raise SystemExit("[figdata] alpha grid not found in arrc.py")
    return [float(x) for x in m.group(1).split(",") if x.strip()]


def rule_bands(c: pd.DataFrame) -> pd.DataFrame:
    """Table 5 (__per_method_by_mode__ and the RuleLo / RuleHi / RuleBand / RuleMean macros): per process,
    base and corrector mode the mean static and deployed R2 over the cells, rounded to 3 decimals; valid
    bases (rounded static >= 0); per process and mode the min, max, range and mean over the valid bases.
    c must come from cells(src, modes=<all modes>)."""
    g = c.groupby(["process", "base_model", "mode"]).agg(static=("static", "mean"),
                                                          corrected=("corrected", "mean")).round(3).reset_index()
    v = g[g.static >= 0]
    out = v.groupby(["process", "mode"]).corrected.agg(lo="min", hi="max", mean="mean", n_bases="size")
    out["band"] = out.hi - out.lo
    return out


def dow_rules_csv(src: dict, base: str = "HistGBDT") -> pd.Series:
    """Dow rules per base (dow_18models_rules_persistence.csv; 628 scored assays, seed means): one base's row,
    including the constant-gain OBL rules K0.83 / K0.74 that the canonical runner does not emit."""
    d = pd.read_csv(src["dow_rules"]).set_index("base_model")
    return d.loc[base]


def revision_macro(path, key: str):
    """A macro of build_revision_numbers.py (revision_numbers.json); None if it has no value."""
    import json
    v = json.loads(Path(path).read_text())["macros"].get(key)
    if v is None or "TBD" in str(v):
        return None
    return float(str(v).replace("$", "").replace("+", ""))


FS_ORDER = ["all", "lasso", "prune_lasso", "stability", "kiv_stability", "corr_topk", "mutual_info",
            "tree_importance", "collinearity_prune"]
FS_LABEL = {"all": "All features", "lasso": "LASSO", "prune_lasso": "Prune+LASSO", "stability": "Stability",
            "kiv_stability": "KIV+stability", "corr_topk": "Corr. top-k", "mutual_info": "Mutual info.",
            "tree_importance": "Tree importance", "collinearity_prune": "Collin. prune"}
NEMENYI_Q05 = {9: 3.102}   # studentized range / sqrt(2), alpha = 0.05 (Demsar 2006, Table 5), as agg_fs_nemenyi_cd


def fs_sweep(bundle) -> pd.DataFrame:
    """Variable-selection sweep (build_paper_numbers._fs_sweep): 9 conditions x 5 classical bases x 3 seeds x 9
    feedback environments (Dow + FCC at 8 retentions); KSF-Net ran only 'all' and is dropped."""
    df = pd.read_csv(Path(bundle) / "results/sparse_lab/feature_selection/fs_sweep.csv")
    df = df[df["base_model"] != "KSF-Net"].copy()
    df["env"] = df["dataset"].astype(str) + "/" + df["param"].astype(str)
    return df


def fs_table(fs: pd.DataFrame) -> pd.DataFrame:
    """One row per selection condition (Table S4 and the main-text table):
    dow_static  agg_fs_dow_static           mean static R2 over the Dow cells
    dow_delta   build_supplement.dow_dep_delta  mean over bases of (method - all) Dow deployed R2
    pooled_delta agg_fs_deployed_delta      mean over the 9 environments of (method - all) deployed R2
    rank        agg_fs_rank                 Demsar mean deployed rank over the 9 environments (unrounded)
    feat_pct    agg_fs_feat_frac            100 x selected / candidate features, pooled over all cells
                (as the main-text macros and Table S4)"""
    piv = fs.pivot_table(index="env", columns="fs_method", values="deployed_r2", aggfunc="mean")
    rank = piv.rank(axis=1, ascending=False).mean()
    dow = fs[fs.dataset == "Dow"]
    dall = dow[dow.fs_method == "all"].groupby("base_model").deployed_r2.mean()
    rows = []
    for m in FS_ORDER:
        s = fs[fs.fs_method == m]
        dm = dow[dow.fs_method == m]
        rows.append(dict(method=m, label=FS_LABEL[m], dow_static=dm.static_r2.mean(),
                         dow_delta=(dm.groupby("base_model").deployed_r2.mean() - dall).mean(),
                         pooled_delta=(piv[m] - piv["all"]).mean(), rank=rank[m],
                         feat_pct=100.0 * s.n_selected.sum() / s.n_features_total.sum(),
                         feat_pct_cellmean=100.0 * (s.n_selected / s.n_features_total).mean()))
    return pd.DataFrame(rows).set_index("method")


def fs_nemenyi_cd(fs: pd.DataFrame) -> float:
    """agg_fs_nemenyi_cd: critical difference of the mean ranks, k conditions over n environments."""
    piv = fs.pivot_table(index="env", columns="fs_method", values="deployed_r2", aggfunc="mean")
    k, n = piv.shape[1], piv.shape[0]
    return float(NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n)))


def fs_dow_rescue(fs: pd.DataFrame, base: str) -> dict:
    """agg_fs_dow_base_deployed: Dow deployed R2 of one base with all features and with its best selector."""
    per = fs[(fs.dataset == "Dow") & (fs.base_model == base)].groupby("fs_method").deployed_r2.mean()
    best = per.drop("all")
    return dict(all=float(per["all"]), best=float(best.max()), selector=str(best.idxmax()),
                gain=float(best.max() - per["all"]))


T3_FS = PKG / "analysis/statistics/tables"


def t3_fs_effects(level: str = "base", root=T3_FS) -> pd.DataFrame:
    """Per-process selector effects: change of deployed (d_dep) and static (d_static) R2 versus all
    features, with 95% intervals from time blocks ('blk') and time blocks + masks/seeds ('two', the default).
    level 'base' = per base (fs_effects_<proc>.csv; also r2_all_dep, r2_sel_dep), 'mean5' = five-base mean
    (fs_effects_mean5_<proc>.csv, columns renamed to the per-base names).  process in {'dow', 'fcc'}; ret = FCC
    retention in % (1-10; Dow 1.0).  Returns None when the tables are absent."""
    stem = {"base": "fs_effects_", "mean5": "fs_effects_mean5_"}[level]
    files = [Path(root) / f"{stem}{p}.csv" for p in ("dow", "fcc")]
    if not all(f.exists() for f in files):
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.columns = [c.replace("_mean5", "") for c in df.columns]
    need = {"process", "ret", "selector", "d_dep", "d_dep_lo_blk", "d_dep_hi_blk", "d_dep_lo_two", "d_dep_hi_two"}
    if need - set(df.columns):
        raise SystemExit(f"effect table ({level}) lacks {sorted(need - set(df.columns))}")
    return df


def spearman_within(pb: pd.DataFrame, process: str) -> float:
    v = pb[(pb.process == process) & pb.valid]
    return float(spearmanr(v.static.round(3), v.corrected.round(3)).correlation)


def spearman_cross(pb: pd.DataFrame, col: str = "corrected") -> float:
    d = pb[pb.process == "Dow"].set_index("base_model")
    f = pb[pb.process == "FCC"].set_index("base_model")
    both = sorted(m for m in d.index if m in f.index and d.loc[m, "valid"] and f.loc[m, "valid"])
    return float(spearmanr(d.loc[both, col], f.loc[both, col]).correlation)


def provenance(src: dict, tag: str, keys=SRC_KEYS) -> str:
    import hashlib
    lines = [f"tag: {tag}"]
    for k in keys:
        p = src[k]
        lines.append(f"{k}: {p}  sha256={hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]}")
    return "\n".join(lines) + "\n"
