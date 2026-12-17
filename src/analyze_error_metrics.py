#!/usr/bin/env python3
"""Derive RMSE / nRMSE for the spread-collapse (2026-06-25).

Checks whether the R^2 spread-collapse is partly an artifact of
R^2 = 1 - MSE/var(y) dividing by a small (regulated) var(y). On the same
eval set, nRMSE = RMSE/sigma_y = sqrt(1 - R^2) exactly (sklearn R^2 with
population sigma_y, as in sparse_lab._metrics). So nRMSE needs no rerun:
it is an exact transform of the reported R^2. Physical-unit RMSE =
nRMSE * sigma_y, and sigma_y is recovered from the stored deployed RMSE:
sigma_y = arrc_rmse / sqrt(1 - arrc_r2).

PROBE: sigma_y recovered this way must be consistent across bases within a
dataset (it is the std of the shared eval target) -> confirms the identity
and the stored numbers. Net-new; reads only canonical CSVs.
"""
import json
import numpy as np
import pandas as pd

SPARSE = "results/sparse_lab"
# 2026-08-13: repointed from the retired pre-2026-07-11 filenames
# (dow_real_cadence_6base.csv / fcc_sparse_lab_random.csv) to the promoted
# canonical layout, matching analyze_model_statistics.py.
DOW6 = f"{SPARSE}/dow_real_cadence_classical.csv"
DOWD = f"{SPARSE}/dow_real_cadence_deep.csv"
FCCR = f"{SPARSE}/fcc_sparse_lab_classical.csv"
FCCD = f"{SPARSE}/fcc_sparse_lab_deep.csv"
SUMMARY = f"{SPARSE}/recursion_gain_summary.csv"
MODE = "ema_adaptive"


def nrmse_from_r2(r2):
    return float(np.sqrt(max(0.0, 1.0 - r2)))


def main():
    out = {}

    # --- sigma_y recovery + probe (Dow real cadence: single eval set) -----
    d6 = pd.read_csv(DOW6); d6 = d6[d6["mode"] == MODE]
    sig = (d6["arrc_rmse"] / np.sqrt(1.0 - d6["arrc_r2"])).values
    sigma_dow = float(np.median(sig))
    dow_probe_ok = bool(np.nanstd(sig) < 0.02 * sigma_dow)
    print(f"[probe] Dow sigma_y recovered = {sigma_dow:.4f} "
          f"(spread across bases {np.nanstd(sig):.5f}) -> {'OK' if dow_probe_ok else 'INCONSISTENT'}")

    # --- spread-collapse in nRMSE (from seed-mean R^2 in the summary) ------
    s = pd.read_csv(SUMMARY); s = s[s["view"] == "by_method"]
    res = {}
    for ds in ("Dow", "FCC"):
        v = s[(s["dataset"] == ds) & (s["base"] >= 0)]
        st_n = [nrmse_from_r2(r) for r in v["base"]]
        dp_n = [nrmse_from_r2(r) for r in v["arrc"]]
        res[ds] = dict(
            static_r2=(round(float(v["base"].min()), 3), round(float(v["base"].max()), 3)),
            deployed_r2=(round(float(v["arrc"].min()), 3), round(float(v["arrc"].max()), 3)),
            static_nrmse=(round(min(st_n), 3), round(max(st_n), 3)),
            deployed_nrmse=(round(min(dp_n), 3), round(max(dp_n), 3)),
            static_nrmse_spread=round(max(st_n) - min(st_n), 3),
            deployed_nrmse_band=round(max(dp_n) - min(dp_n), 3),
        )
    out["spread_collapse_nrmse"] = res

    # --- Dow physical RMSE (impurity units) for the deployed band + Qin ---
    dd = pd.read_csv(DOWD); dd = dd[dd["mode"] == MODE]
    dow_all = pd.concat([d6, dd], ignore_index=True)
    gm = dow_all.groupby("base_model").agg(base=("base_test_r2", "mean"),
                                           arrc=("arrc_r2", "mean")).reset_index()
    gm = gm[gm["base"] >= 0]
    gm["static_rmse"] = np.sqrt(1 - gm["base"]) * sigma_dow
    gm["deployed_rmse"] = np.sqrt(1 - gm["arrc"]) * sigma_dow
    out["dow_sigma_y"] = round(sigma_dow, 3)
    out["dow_physical_rmse"] = dict(
        static_min=round(float(gm["static_rmse"].min()), 3),
        static_max=round(float(gm["static_rmse"].max()), 3),
        deployed_min=round(float(gm["deployed_rmse"].min()), 3),
        deployed_max=round(float(gm["deployed_rmse"].max()), 3),
    )
    hist = gm[gm["base_model"] == "HistGBDT"].iloc[0]
    out["dow_histgbdt_rmse"] = dict(static=round(float(hist["static_rmse"]), 3),
                                    deployed=round(float(hist["deployed_rmse"]), 3))

    # --- FCC: z-scored target, so sigma_y ~ 1 (report nRMSE, note units) --
    fr = pd.read_csv(FCCR); fr = fr[fr["mode"] == MODE]
    sigf = (fr["arrc_rmse"] / np.sqrt(1.0 - fr["arrc_r2"])).replace([np.inf, -np.inf], np.nan)
    out["fcc_sigma_y_median"] = round(float(np.nanmedian(sigf)), 3)

    print("\n=== spread-collapse in nRMSE (= sqrt(1-R^2)) ===")
    for ds, r in res.items():
        print(f"  {ds}: static nRMSE {r['static_nrmse']} (spread {r['static_nrmse_spread']}) "
              f"-> deployed nRMSE {r['deployed_nrmse']} (band {r['deployed_nrmse_band']})")
    print(f"\n=== Dow physical RMSE (impurity units, sigma_y={sigma_dow:.3f}) ===")
    print(f"  static {out['dow_physical_rmse']['static_min']}-{out['dow_physical_rmse']['static_max']} "
          f"-> deployed {out['dow_physical_rmse']['deployed_min']}-{out['dow_physical_rmse']['deployed_max']}")
    print(f"  HistGBDT static {out['dow_histgbdt_rmse']['static']} -> deployed {out['dow_histgbdt_rmse']['deployed']}")
    print(f"  FCC target is z-scored: sigma_y~{out['fcc_sigma_y_median']} (nRMSE ~ RMSE in normalized units)")

    out["dow_probe_ok"] = dow_probe_ok
    with open(f"{SPARSE}/error_metrics.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\nwrote {SPARSE}/error_metrics.json")


if __name__ == "__main__":
    main()
