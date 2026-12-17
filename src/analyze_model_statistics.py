#!/usr/bin/env python3
"""Statistics for the "model does not matter" claim (2026-06-25).

Two questions, two answers, kept separate (this distinction is the
whole point):

  Q1 WITHIN a process: are the 18 base models' deployed (base+OBL) R^2
     actually different, or is the residual band just seed noise?
     -> per-model seed SD/CI + within-process Friedman/RM-ANOVA.
     Expected: classical seed SD ~ 0 (deterministic) => the band is
     REAL, models DO differ. So we must NOT write "no difference".

  Q2 ACROSS the two processes: is any model SYSTEMATICALLY best?
     -> cross-process rank correlation (Spearman/Kendall) + a
     Demsar-2006 Friedman across the 2 processes (underpowered at N=2,
     reported with that caveat) + argmax flip.
     Expected: ranking flips => "no model systematically best,
     no advantage for depth/complexity".

Everything is recomputed FROM RAW, mirroring build_paper_numbers.py
(ema_adaptive only, drop n_train_labels<200, valid base = static>=0).
A built-in PROBE reproduces the published harness anchors before any
new statistic is trusted (cite-or-read / probe-backed verification).

Net-new: reads only results/sparse_lab/*.csv, writes only
results/sparse_lab/model_statistics.{json,md}. Touches no canonical
CSV, no paper .tex, no harness.
"""
import json
import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

SPARSE = "results/sparse_lab"
# 2026-07-11 re-baseline: read the 18-model canonical (10 Dow-classical incl the
# KSF-Net hybrid + 8 Dow-deep/recurrent; the same on FCC), replacing the retired
# 11-model 6base/random files. These stats are diagnostic only; the paper-facing
# significance numbers now live in build_paper_numbers.py (Friedman/Kendall W/
# FccFriedman* macros) guarded by check_paper_invariants.py.
FILES = [
    ("Dow", f"{SPARSE}/dow_real_cadence_classical.csv"),
    ("Dow", f"{SPARSE}/dow_real_cadence_deep.csv"),
    ("FCC", f"{SPARSE}/fcc_sparse_lab_classical.csv"),
    ("FCC", f"{SPARSE}/fcc_sparse_lab_deep.csv"),
]
CANON_MODE = "ema_adaptive"
MIN_LABELS = 200
CLASSICAL = ["Ridge", "ElasticNet", "Lasso", "Huber", "PLS",
             "RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
DEEP = ["DLinear", "PatchTST", "TSMixer", "Transformer", "iTransformer"]  # KSF-Net is a hybrid, not deep
RECURRENT = ["LSTM", "BiLSTM", "GRU"]
NEURAL = ["KSF-Net"] + DEEP + RECURRENT
ALL_BASES = CLASSICAL + NEURAL  # 18
RETENTIONS = [50, 30, 20, 10, 5, 3, 2, 1]  # FCC random-mask retention %

# Published harness anchors (results/paper_numbers/paper_numbers.json,
# 2026-07-11 re-baseline; FCC values updated 2026-12-12 to the released
# 18-model file) -- the probe target (paper_numbers.json, 18-model).
ANCHORS = {
    "SpreadStaticDowMin": 0.045, "SpreadStaticDowMax": 0.686,
    "BandDeployedDowMin": 0.404, "BandDeployedDowMax": 0.791, "BandWidthDow": 0.387,
    "DeployedMeanDow": 0.707,
    "SpreadStaticFCCMin": 0.240, "SpreadStaticFCCMax": 0.565,
    "BandDeployedFCCMin": 0.884, "BandDeployedFCCMax": 0.946, "BandWidthFCC": 0.062,
    "DeployedMeanFCC": 0.927,
}


def load_combined():
    frames = []
    for label, rel in FILES:
        df = pd.read_csv(rel)
        df = df[df["mode"] == CANON_MODE].copy()
        out = pd.DataFrame({
            "dataset": label,
            "base_model": df["base_model"].values,
            "seed": df["seed"].astype(int).values,
            "param": df["param"].astype(float).values,
            "n_train_labels": df["n_train_labels"].astype(float).values,
            "base": df["base_test_r2"].astype(float).values,
            "arrc": df["arrc_r2"].astype(float).values,
        })
        out["starved"] = out["n_train_labels"] < MIN_LABELS
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def per_method(df):
    """Seed(+param)-mean per (dataset, base_model). Mirrors harness."""
    ok = df[~df["starved"]]
    g = ok.groupby(["dataset", "base_model"]).agg(
        base=("base", "mean"), arrc=("arrc", "mean"),
        n_cells=("arrc", "size")).reset_index()
    return g


# ---------------------------------------------------------------- probe
def run_probe(g):
    out = {}
    for ds in ("Dow", "FCC"):
        v = g[(g["dataset"] == ds) & (g["base"] >= 0)]
        out[f"SpreadStatic{ds if ds=='Dow' else 'FCC'}Min"] = round(v["base"].min(), 3)
        out[f"SpreadStatic{ds if ds=='Dow' else 'FCC'}Max"] = round(v["base"].max(), 3)
        out[f"BandDeployed{ds if ds=='Dow' else 'FCC'}Min"] = round(v["arrc"].min(), 3)
        out[f"BandDeployed{ds if ds=='Dow' else 'FCC'}Max"] = round(v["arrc"].max(), 3)
        out[f"BandWidth{ds if ds=='Dow' else 'FCC'}"] = round(v["arrc"].max() - v["arrc"].min(), 3)
        out[f"DeployedMean{ds if ds=='Dow' else 'FCC'}"] = round(v["arrc"].mean(), 3)
    ok = True
    report = []
    for k, expect in ANCHORS.items():
        got = out.get(k)
        match = (got is not None) and abs(got - expect) <= 0.0015
        ok = ok and match
        report.append((k, expect, got, match))
    return ok, report


# ----------------------------------------------------- Q1 seed SD / CI
def per_model_variability(df):
    """Deployed (arrc) seed variability per model, per dataset."""
    rows = []
    for ds in ("Dow", "FCC"):
        sub = df[(df["dataset"] == ds) & (~df["starved"])]
        for base in ALL_BASES:
            b = sub[sub["base_model"] == base]
            if len(b) == 0:
                continue
            arrc_mean = b["arrc"].mean()
            base_mean = b["base"].mean()
            valid = base_mean >= 0
            if ds == "Dow":
                # single param -> seeds are the only replicates
                seeds = b["arrc"].values
                sd = seeds.std(ddof=1) if len(seeds) > 1 else 0.0
                n = len(seeds)
                tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else 0.0
                sem = sd / math.sqrt(n) if n else 0.0
                ci = tcrit * sem
                seed_sd_pure = sd
            else:
                # FCC: pure seed SD = within (param) over seeds, pooled
                per_p = b.groupby("param")["arrc"].std(ddof=1)
                seed_sd_pure = float(np.sqrt(np.nanmean(per_p.values ** 2)))
                # model-level mean over 24 cells, its dispersion
                vals = b["arrc"].values
                sd = vals.std(ddof=1)
                n = len(vals)
                sem = sd / math.sqrt(n)
                ci = stats.t.ppf(0.975, n - 1) * sem
            rows.append(dict(dataset=ds, base=base,
                             family=("classical" if base in CLASSICAL else
                                     "hybrid" if base == "KSF-Net" else "deep"),
                             valid=bool(valid),
                             static_r2=round(base_mean, 4),
                             deployed_r2=round(arrc_mean, 4),
                             seed_sd_pure=round(seed_sd_pure, 5),
                             total_sd=round(sd, 5),
                             ci95_halfwidth=round(ci, 5),
                             n_cells=int(len(b))))
    return pd.DataFrame(rows)


# ------------------------------------------- Q1 within-process tests
def within_process_tests(df):
    """Are valid models different within each process?
    Friedman: blocks x treatments(=models). Dow blocks=seeds(3);
    FCC blocks=(seed,param)(24)."""
    res = {}
    for ds in ("Dow", "FCC"):
        sub = df[(df["dataset"] == ds) & (~df["starved"])]
        # valid models = seed(+param)-mean static >= 0
        gm = sub.groupby("base_model").agg(base=("base", "mean")).reset_index()
        valid_models = sorted(gm[gm["base"] >= 0]["base_model"].tolist())
        if ds == "Dow":
            block_keys = ["seed"]
        else:
            block_keys = ["seed", "param"]
        wide = sub.pivot_table(index=block_keys, columns="base_model",
                               values="arrc", aggfunc="mean")
        wide = wide[valid_models].dropna()
        cols = [wide[m].values for m in valid_models]
        chi2, p = stats.friedmanchisquare(*cols)
        res[ds] = dict(n_blocks=int(wide.shape[0]), k_models=len(valid_models),
                       friedman_chi2=round(float(chi2), 3),
                       friedman_p=float(p),
                       valid_models=valid_models,
                       band_width=round(float(wide.mean().max() - wide.mean().min()), 4))
    return res


# -------------------------------------- Q2 cross-process consistency
def cross_process(g):
    """Rank consistency of the 11 (and common-valid 9) models across
    the two processes, by deployed and by static."""
    piv = g.pivot_table(index="base_model", columns="dataset",
                        values=["arrc", "base"])
    # valid-on-both
    valid_both = []
    for m in g["base_model"].unique():
        dv = g[(g["base_model"] == m) & (g["dataset"] == "Dow")]["base"]
        fv = g[(g["base_model"] == m) & (g["dataset"] == "FCC")]["base"]
        if len(dv) and len(fv) and dv.values[0] >= 0 and fv.values[0] >= 0:
            valid_both.append(m)
    out = {"valid_both": sorted(valid_both)}

    def corr_block(metric, models):
        d = g[(g["dataset"] == "Dow") & (g["base_model"].isin(models))].set_index("base_model")[metric]
        f = g[(g["dataset"] == "FCC") & (g["base_model"].isin(models))].set_index("base_model")[metric]
        common = sorted(set(d.index) & set(f.index))
        d = d.loc[common]; f = f.loc[common]
        rho, prho = stats.spearmanr(d.values, f.values)
        tau, ptau = stats.kendalltau(d.values, f.values)
        return dict(n=len(common),
                    spearman_rho=round(float(rho), 3), spearman_p=round(float(prho), 3),
                    kendall_tau=round(float(tau), 3), kendall_p=round(float(ptau), 3),
                    dow_best=d.idxmax(), fcc_best=f.idxmax(),
                    dow_rank={m: int(r) for m, r in d.rank(ascending=False).items()},
                    fcc_rank={m: int(r) for m, r in f.rank(ascending=False).items()})

    out["deployed_all18"] = corr_block("arrc", ALL_BASES)
    out["deployed_valid_both"] = corr_block("arrc", valid_both)
    out["static_valid_both"] = corr_block("base", valid_both)

    # Demsar Friedman across the 2 processes (k models, N=2 datasets)
    for tag, models in [("all18", ALL_BASES), ("valid_both", valid_both)]:
        d = g[(g["dataset"] == "Dow") & (g["base_model"].isin(models))].set_index("base_model")["arrc"]
        f = g[(g["dataset"] == "FCC") & (g["base_model"].isin(models))].set_index("base_model")["arrc"]
        common = sorted(set(d.index) & set(f.index))
        mat = np.vstack([d.loc[common].values, f.loc[common].values])  # N=2 x k
        try:
            chi2, p = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
        except Exception as e:
            chi2, p = float("nan"), float("nan")
        k = len(common); N = 2
        # Nemenyi critical difference, alpha=0.05
        q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}.get(k, 3.3)
        cd = q05 * math.sqrt(k * (k + 1) / (6.0 * N))
        out[f"friedman_xproc_{tag}"] = dict(
            k=k, N=N, chi2=round(float(chi2), 3) if not math.isnan(chi2) else None,
            p=round(float(p), 3) if not math.isnan(p) else None,
            nemenyi_cd=round(cd, 3),
            note="N=2 datasets -> severely underpowered; CD exceeds the rank scale; "
                 "report only as 'no evidence of a consistent ordering'.")
    return out


def robustness(df, g):
    """Extra robustness checks
    (2026-06-25): Dow permutation Friedman, FCC per-retention Friedman +
    Kendall W concordance, classical-vs-deep Mann-Whitney family test,
    jackknife of the static cross-process Spearman."""
    rng = np.random.RandomState(42)
    out = {}

    # --- Dow permutation Friedman (n=3 -> chi-square unreliable) ------
    sub = df[(df["dataset"] == "Dow") & (~df["starved"])]
    gm = sub.groupby("base_model")["base"].mean()
    valid = sorted(gm[gm >= 0].index.tolist())
    wide = sub.pivot_table(index="seed", columns="base_model", values="arrc")[valid].dropna()
    k = wide.shape[1]; n = wide.shape[0]

    def friedman_stat(mat):
        ranks = np.apply_along_axis(stats.rankdata, 1, mat)
        Rj = ranks.sum(axis=0)
        return 12.0 / (n * k * (k + 1)) * np.sum(Rj ** 2) - 3 * n * (k + 1)
    obs = friedman_stat(wide.values)
    chi2_max = n * (k - 1)
    NPERM = 200000
    ge = 0
    for _ in range(NPERM):
        perm = np.array([rng.permutation(row) for row in wide.values])
        if friedman_stat(perm) >= obs - 1e-9:
            ge += 1
    out["dow_perm_friedman"] = dict(obs_stat=round(float(obs), 3), chi2_max=int(chi2_max),
        frac_of_max=round(float(obs / chi2_max), 3), n_perm=NPERM,
        perm_p=round((ge + 1) / (NPERM + 1), 8))

    # --- FCC per-retention Friedman + Kendall W concordance ----------
    fsub = df[(df["dataset"] == "FCC") & (~df["starved"])]
    fgm = fsub.groupby("base_model")["base"].mean()
    fvalid = sorted(fgm[fgm >= 0].index.tolist())
    per_ret = {}
    rank_table = []  # retention x model mean-deployed rank
    for ret in RETENTIONS:
        rr = fsub[fsub["param"] == float(ret)]
        w = rr.pivot_table(index="seed", columns="base_model", values="arrc")[fvalid].dropna()
        chi2, p = stats.friedmanchisquare(*[w[m].values for m in fvalid])
        per_ret[ret] = round(float(p), 4)
        means = rr.groupby("base_model")["arrc"].mean()[fvalid]
        rank_table.append(stats.rankdata(-means.values))  # 1=best
    rank_table = np.array(rank_table)  # 8 retentions x k models
    m_ret, kk = rank_table.shape
    Rj = rank_table.sum(axis=0)
    S = np.sum((Rj - Rj.mean()) ** 2)
    W = 12 * S / (m_ret ** 2 * (kk ** 3 - kk))
    chi2_W = m_ret * (kk - 1) * W
    p_W = stats.chi2.sf(chi2_W, kk - 1)
    out["fcc_per_retention_friedman_p"] = per_ret
    out["fcc_rank_concordance"] = dict(kendall_W=round(float(W), 3),
        chi2=round(float(chi2_W), 2), df=kk - 1, p=float(p_W),
        note="concordance of the model ranking across the 8 retention levels")

    # --- classical vs deep family test (Mann-Whitney on per-model means) ---
    for ds in ("Dow", "FCC"):
        sub2 = g[(g["dataset"] == ds) & (g["base"] >= 0)]
        cl = sub2[sub2["base_model"].isin(CLASSICAL)]["arrc"].values
        de = sub2[sub2["base_model"].isin(DEEP)]["arrc"].values  # KSF-Net (hybrid) excluded
        u, p = stats.mannwhitneyu(cl, de, alternative="two-sided")
        out[f"family_mwu_{ds}"] = dict(classical_mean=round(float(cl.mean()), 4),
            deep_mean=round(float(de.mean()), 4),
            classical_minus_deep=round(float(cl.mean() - de.mean()), 4),
            n_classical=len(cl), n_deep=len(de),
            mwu_p=round(float(p), 4))

    # --- jackknife of static cross-process Spearman -----------------
    valid_both = []
    for m in g["base_model"].unique():
        dv = g[(g["base_model"] == m) & (g["dataset"] == "Dow")]["base"]
        fv = g[(g["base_model"] == m) & (g["dataset"] == "FCC")]["base"]
        if len(dv) and len(fv) and dv.values[0] >= 0 and fv.values[0] >= 0:
            valid_both.append(m)
    d = g[(g["dataset"] == "Dow") & (g["base_model"].isin(valid_both))].set_index("base_model")["base"]
    f = g[(g["dataset"] == "FCC") & (g["base_model"].isin(valid_both))].set_index("base_model")["base"]
    common = sorted(set(d.index) & set(f.index))
    rhos, ps = [], []
    for drop in common:
        keep = [m for m in common if m != drop]
        r, pv = stats.spearmanr(d.loc[keep].values, f.loc[keep].values)
        rhos.append(r); ps.append(pv)
    out["static_spearman_jackknife"] = dict(n=len(common),
        rho_full=round(float(stats.spearmanr(d.loc[common].values, f.loc[common].values)[0]), 3),
        rho_min=round(float(min(rhos)), 3), rho_max=round(float(max(rhos)), 3),
        p_min=round(float(min(ps)), 4), p_max=round(float(max(ps)), 4))
    return out


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(str(type(o)))


def main():
    df = load_combined()
    g = per_method(df)

    ok, probe = run_probe(g)
    print("=" * 64)
    print("PROBE: reproduce published harness anchors (must match)")
    print("=" * 64)
    for k, e, gt, m in probe:
        print(f"  [{'OK' if m else 'FAIL'}] {k:24s} expect {e:>7.3f}  got {gt}")
    print(f"\nPROBE {'PASS' if ok else 'FAIL'}\n")
    if not ok:
        raise SystemExit("Probe failed -- data pipeline diverges from harness; halt.")

    var = per_model_variability(df)
    print("=" * 64)
    print("Q1a  per-model seed variability of DEPLOYED (base+OBL) R^2")
    print("=" * 64)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for ds in ("Dow", "FCC"):
            print(f"\n--- {ds} ---")
            print(var[var["dataset"] == ds][
                ["base", "family", "valid", "static_r2", "deployed_r2",
                 "seed_sd_pure", "total_sd", "ci95_halfwidth", "n_cells"]
            ].to_string(index=False))

    wp = within_process_tests(df)
    print("\n" + "=" * 64)
    print("Q1b  WITHIN-process: are valid models different? (Friedman)")
    print("=" * 64)
    for ds, r in wp.items():
        print(f"  {ds}: chi2={r['friedman_chi2']}, p={r['friedman_p']:.3e}, "
              f"n_blocks={r['n_blocks']}, k={r['k_models']}, band={r['band_width']}")

    xp = cross_process(g)
    print("\n" + "=" * 64)
    print("Q2  CROSS-process ranking consistency")
    print("=" * 64)
    print(f"  valid-on-both ({len(xp['valid_both'])}): {xp['valid_both']}")
    for tag in ("deployed_all18", "deployed_valid_both", "static_valid_both"):
        b = xp[tag]
        print(f"\n  [{tag}] n={b['n']}  Spearman rho={b['spearman_rho']} (p={b['spearman_p']}), "
              f"Kendall tau={b['kendall_tau']} (p={b['kendall_p']})")
        print(f"     Dow best={b['dow_best']}   FCC best={b['fcc_best']}")
    for tag in ("all18", "valid_both"):
        fr = xp[f"friedman_xproc_{tag}"]
        print(f"\n  Friedman across 2 processes [{tag}]: k={fr['k']}, N={fr['N']}, "
              f"chi2={fr['chi2']}, p={fr['p']}, Nemenyi CD={fr['nemenyi_cd']}")

    rb = robustness(df, g)
    print("\n" + "=" * 64)
    print("Q3  ROBUSTNESS")
    print("=" * 64)
    pf = rb["dow_perm_friedman"]
    print(f"  Dow permutation Friedman: obs={pf['obs_stat']} ({pf['frac_of_max']*100:.1f}% of max "
          f"{pf['chi2_max']}), perm_p={pf['perm_p']} (n_perm={pf['n_perm']})")
    print(f"  FCC per-retention Friedman p: {rb['fcc_per_retention_friedman_p']}")
    cc = rb["fcc_rank_concordance"]
    print(f"  FCC rank concordance across retentions: Kendall W={cc['kendall_W']} "
          f"(chi2={cc['chi2']}, p={cc['p']:.2e})")
    for ds in ("Dow", "FCC"):
        fm = rb[f"family_mwu_{ds}"]
        print(f"  {ds} classical vs deep: {fm['classical_mean']} vs {fm['deep_mean']} "
              f"(diff {fm['classical_minus_deep']:+}), MWU p={fm['mwu_p']}")
    jk = rb["static_spearman_jackknife"]
    print(f"  static Spearman jackknife: rho_full={jk['rho_full']}, "
          f"rho in [{jk['rho_min']},{jk['rho_max']}], p in [{jk['p_min']},{jk['p_max']}]")

    # save
    payload = dict(
        probe_pass=ok,
        per_model_variability=var.to_dict(orient="records"),
        within_process=wp,
        cross_process=xp,
        robustness=rb,
    )
    with open(f"{SPARSE}/model_statistics.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=jdefault)
    print(f"\nwrote {SPARSE}/model_statistics.json")


if __name__ == "__main__":
    main()
