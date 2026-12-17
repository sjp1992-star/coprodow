#!/usr/bin/env python3
r"""Paper-invariant checker with a self-test probe.

Assay-recovery re-baseline (2026-07-11, 18 models). The 2026-06-24 invariant
set encoded claims that the interpolation-detection bug manufactured
("worst deployed beats best static", "band <= 0.15 on all valid bases",
"deployed reaches Qin's 0.88 regime"); those are retired. The invariants
below encode what the CLEAN data actually supports:

  * spread collapse         - correction narrows the model spread on both
                              processes; the classical band stays narrow;
  * correction never hurts  - the per-base correction gain is positive for
                              every one of the 36 (base, process) cells;
  * feedback-density law    - the FCC deployed band widens as laboratory
                              feedback thins; the gain declines but stays
                              positive at every retention (no crossover);
  * gain schedule           - Qin's literal K=1/(n+1) (no-forgetting RLS)
                              trails the constant/adaptive-gain rules by a
                              wide margin; the non-recursive mean-bias rule
                              trails further and breaks the collapse;
  * adaptive alpha interior - the selected Dow gain sits strictly inside
                              the grid (the bug pinned it at the top);
  * FS reversal             - selection lifts the weak linear bases'
                              DEPLOYED accuracy on Dow; the strong bases
                              sit at the ceiling;
  * no systematic deep edge - deep/recurrent nets do not beat the best
                              classical base on either process;
  * assay recovery anchors  - the recovered event counts and the legacy
                              detector's one-hour-gap fingerprint.

A PROBE plants deliberate lies and confirms the checker FAILS them; a
checker that never bites proves nothing.

stdlib-only (no pandas). Reads the already-emitted JSON.

Run from `soft-sensor/`:
    python3 src/check_paper_invariants.py
Exit 0 iff (real data satisfies every invariant) AND (every planted lie
is caught). Exit 1 otherwise.
"""
from __future__ import annotations
import copy
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

JSON_PATH = Path(__file__).resolve().parents[1] / "results/paper_numbers/paper_numbers.json"
EPS = 1e-9
RETENTIONS = [50, 30, 20, 10, 5, 3, 2, 1]


def load_numbers(path: Path = JSON_PATH) -> Dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, float] = {}
    for key, rec in raw.items():
        if rec.get("error") is None and isinstance(rec.get("value"), (int, float)):
            out[key] = float(rec["value"])
    return out


def check_invariants(d: Dict[str, float]) -> List[Tuple[str, bool, str]]:
    """Return [(invariant_name, passed, detail)]. Missing keys are skipped."""
    checks: List[Tuple[str, bool, str]] = []

    def have(*keys):
        return all(k in d for k in keys)

    def add(name, cond, detail):
        checks.append((name, bool(cond), detail))

    for ds in ("Dow", "FCC"):
        smin, smax = f"SpreadStatic{ds}Min", f"SpreadStatic{ds}Max"
        bmin, bmax = f"BandDeployed{ds}Min", f"BandDeployed{ds}Max"

        # (1) Spread collapse: the deployed spread is narrower than the static
        #     spread over the same valid bases.
        if have(smin, smax, bmin, bmax):
            static_range = d[smax] - d[smin]
            band_range = d[bmax] - d[bmin]
            add(f"spread-collapse {ds}", band_range <= static_range + EPS,
                f"band {band_range:.3f} <= static spread {static_range:.3f}")

        # (2) The classical+hybrid band is narrow in absolute terms. (The
        #     all-valid band includes deep nets that train unstably on 1585
        #     assays and is reported as the wide bound, not claimed narrow.)
        bwc = f"BandWidth{ds}Classical"
        if have(bwc):
            add(f"narrow classical band {ds}", d[bwc] <= 0.15 + EPS,
                f"classical band width {d[bwc]:.3f} <= 0.15")

        # (3) Correction never hurts: per-base gain positive for every base.
        pat = re.compile(rf"PerBase{ds}(\w+)Static$")
        worst_name, worst_gain = None, float("inf")
        n_pairs = 0
        for k in list(d):
            m = pat.match(k)
            if not m:
                continue
            ak = f"PerBase{ds}{m.group(1)}Arrc"
            if ak not in d:
                continue
            n_pairs += 1
            gain = d[ak] - d[k]
            if gain < worst_gain:
                worst_name, worst_gain = m.group(1), gain
        if n_pairs:
            add(f"correction never hurts {ds}", worst_gain > 0.0,
                f"min per-base gain {worst_gain:+.3f} ({worst_name}) > 0 over {n_pairs} bases")

    # (4) FCC only: the deployed band sits above the static spread (the
    #     dense-feedback strong form; on Dow it no longer holds and the
    #     paper does not claim it).
    if have("BandDeployedFCCMin", "SpreadStaticFCCMax"):
        add("band above static FCC",
            d["BandDeployedFCCMin"] >= d["SpreadStaticFCCMax"] - EPS,
            f"min deployed {d['BandDeployedFCCMin']:.3f} >= max static {d['SpreadStaticFCCMax']:.3f}")

    # (5) FCC correction gain stays POSITIVE at every retention (no crossover).
    for r in RETENTIONS:
        k = f"FccSparsityGainRet{r}"
        if have(k):
            add(f"FCC gain positive @ {r}%", d[k] > 0.0, f"gain {d[k]:.3f} > 0")

    # (6) FCC correction gain declines with sparsity (1% < 50%).
    if have("FccSparsityGainRet1", "FccSparsityGainRet50"):
        add("FCC gain declines with sparsity",
            d["FccSparsityGainRet1"] <= d["FccSparsityGainRet50"] + EPS,
            f"1% {d['FccSparsityGainRet1']:.3f} <= 50% {d['FccSparsityGainRet50']:.3f}")

    # (7) Feedback-density law: the FCC deployed band widens as feedback thins.
    if have("FccBandRet50", "FccBandRet5", "FccBandRet1"):
        add("FCC band widens with sparsity",
            d["FccBandRet50"] < d["FccBandRet5"] < d["FccBandRet1"] + EPS,
            f"band 50% {d['FccBandRet50']:.3f} < 5% {d['FccBandRet5']:.3f} < 1% {d['FccBandRet1']:.3f}")

    # (7b) Per-density significance is NOT universal under the 18-model roster:
    #      the model effect is significant at exactly 7 of the 8 strata, and the
    #      sparsest 1% stratum does NOT reach significance. Guards the §4.1 prose
    #      against a regression to the retired "significant at every density".
    if have("FccFriedmanNSigStrata", "FccFriedmanPRetOne"):
        add("FCC 1% stratum not significant",
            d["FccFriedmanNSigStrata"] <= 7 + EPS and d["FccFriedmanPRetOne"] >= 0.05,
            f"{int(d['FccFriedmanNSigStrata'])} of 8 strata significant, "
            f"1% p={d['FccFriedmanPRetOne']:.3f} >= 0.05")

    # (7c) Robustness sweeps (2026-07-12).
    # Decoupling: deployed accuracy tracks the FEEDBACK channel, not the
    # training-label count (cell X ~= canonical; cell Y flat under 50x cut).
    if have("DecoupleTrainfixMaxDev", "DecoupleFeedfixDeployedDrop"):
        add("feedback channel governs deployment (FCC)",
            d["DecoupleTrainfixMaxDev"] <= 0.02 + EPS
            and d["DecoupleFeedfixDeployedDrop"] <= 0.02 + EPS,
            f"cellX max dev {d['DecoupleTrainfixMaxDev']:.3f} <= 0.02, "
            f"cellY 50x-cut drop {d['DecoupleFeedfixDeployedDrop']:.3f} <= 0.02")
    # Delay: staler returns monotonically lower the deployed mean.
    if have("DelayDeployedMeanDTwo", "DelayDeployedMeanDThree", "DeployedMeanDow"):
        add("return delay degrades deployment monotonically",
            d["DelayDeployedMeanDThree"] < d["DelayDeployedMeanDTwo"] < d["DeployedMeanDow"] + EPS,
            f"D3 {d['DelayDeployedMeanDThree']:.3f} < D2 "
            f"{d['DelayDeployedMeanDTwo']:.3f} < D1 {d['DeployedMeanDow']:.3f}")

    # (7d) The pre-committed validity rule (mean static R^2 < 0 excluded) is
    #      conservative, not band-narrowing: both degenerate bases' DEPLOYED
    #      accuracies lie inside the reported deployed bands, so including
    #      them would change no band.
    if have("PerBaseDowiTransformerArrc", "BandDeployedDowMin", "BandDeployedDowMax"):
        add("degenerate base inside band (Dow)",
            d["BandDeployedDowMin"] - EPS <= d["PerBaseDowiTransformerArrc"]
            <= d["BandDeployedDowMax"] + EPS,
            f"iTransformer deployed {d['PerBaseDowiTransformerArrc']:.3f} in "
            f"[{d['BandDeployedDowMin']:.3f}, {d['BandDeployedDowMax']:.3f}]")
    if have("PerBaseFCCKSFNetArrc", "BandDeployedFCCMin", "BandDeployedFCCMax"):
        add("degenerate base inside band (FCC)",
            d["BandDeployedFCCMin"] - EPS <= d["PerBaseFCCKSFNetArrc"]
            <= d["BandDeployedFCCMax"] + EPS,
            f"KSF-Net deployed {d['PerBaseFCCKSFNetArrc']:.3f} in "
            f"[{d['BandDeployedFCCMin']:.3f}, {d['BandDeployedFCCMax']:.3f}]")

    # (8) FE-insensitivity for the stable bases: BOTH the static and the
    #     corrected swing across lag depths are small. (The bug-era claim
    #     was that correction collapses a large static swing; on clean data
    #     the tuned stable bases barely swing on either side.) The static
    #     bound is the one the paper prints (at most 0.06 R^2, Section 4.2,
    #     after the lag ablation was rerun on one assay set for all depths).
    for k, lab, bound in (("FeStaticSwingMax", "static", 0.06), ("FeCorrectedSwingMax", "corrected", 0.05)):
        if have(k):
            add(f"FE swing small ({lab})", d[k] <= bound + EPS, f"{d[k]:.3f} <= {bound:.2f}")

    # (9) Static anchor: Dow HistGBDT static sits at the challenge-PLS level
    #     (0.6979) -- the like-for-like static comparison that replaced the
    #     retired "reproduce Qin 0.88" claim. Deployed must beat static.
    if have("QinDowHistGBDTStatic"):
        v = d["QinDowHistGBDTStatic"]
        add("static at challenge-PLS level", 0.63 <= v <= 0.73, f"{v:.3f} in [0.63,0.73]")
    if have("QinDowHistGBDTStatic", "QinDowHistGBDTDeployed"):
        add("correction lifts the anchor base",
            d["QinDowHistGBDTDeployed"] > d["QinDowHistGBDTStatic"] + EPS,
            f"deployed {d['QinDowHistGBDTDeployed']:.3f} > static {d['QinDowHistGBDTStatic']:.3f}")

    # (10) No SYSTEMATIC deep edge: best deep/recurrent does not beat the best
    #      classical by more than a hair on Dow; classical leads on FCC.
    if have("DeployedDowBestDeep", "DeployedDowBestClassical"):
        gap = d["DeployedDowBestDeep"] - d["DeployedDowBestClassical"]
        add("no systematic deep edge (Dow)", gap <= 0.02 + EPS,
            f"deep-classical gap {gap:+.3f} <= 0.02")
    if have("DeployedFccBestClassical", "DeployedFccBestDeep"):
        add("classical leads deep (FCC)",
            d["DeployedFccBestClassical"] >= d["DeployedFccBestDeep"] - EPS,
            f"classical {d['DeployedFccBestClassical']:.3f} >= deep {d['DeployedFccBestDeep']:.3f}")

    # (11) Broken bases are disclosed as negative (sanity).
    for k in ("BrokenDowiTransformerStatic", "BrokenFccKSFNetStatic"):
        if have(k):
            add(f"broken base negative: {k}", d[k] < 0.0, f"{d[k]:.3f} < 0")

    # (12) Rule robustness: each CONSTANT/ADAPTIVE-GAIN recursive alternative
    #      yields a deployed band within +/- one ema_adaptive band width of the
    #      headline band. qin_obl is deliberately NOT in this family: what
    #      preserves the collapse is the constant-gain property, not recursion
    #      per se (see 13b).
    # (13) Mean-bias counterexample: the non-recursive rule at least doubles
    #      the band on both processes (2.3x Dow / 4.2x FCC).
    # (13b) Decreasing-gain counterexample: Qin's literal K=1/(n+1) breaks the
    #      collapse on FCC (band 0.187 vs 0.056, ratio 3.3x) -- it freezes at a
    #      base- and retention-dependent point. On Dow its band happens to stay
    #      close (0.442 vs 0.387) while its LEVEL trails badly (invariant 14).
    for proc in ("Dow", "Fcc"):
        ref = f"RuleBandEmaAdaptive{proc}"
        if not have(ref):
            continue
        for rule in ("Naive", "AROne", "AROneHuber", "EmaFixed"):
            k = f"RuleBand{rule}{proc}"
            if have(k):
                add(f"rule band robustness {rule} {proc}",
                    abs(d[k] - d[ref]) < d[ref] - EPS,
                    f"|{d[k]:.3f} - {d[ref]:.3f}| < {d[ref]:.3f}")
        mb = f"MeanBiasBandRatio{proc}"
        if have(mb):
            add(f"mean-bias breaks collapse {proc}",
                d[mb] >= 2.0 - EPS, f"mean_bias/ema_adaptive band ratio {d[mb]:.1f} >= 2.0")
    if have("RuleBandQinOblFcc", "RuleBandEmaAdaptiveFcc"):
        add("decreasing gain breaks collapse (FCC)",
            d["RuleBandQinOblFcc"] >= 2.0 * d["RuleBandEmaAdaptiveFcc"] - EPS,
            f"qin_obl FCC band {d['RuleBandQinOblFcc']:.3f} >= 2 x {d['RuleBandEmaAdaptiveFcc']:.3f}")

    # (14) Gain schedule (H2): the literal 1/(n+1) gain trails the adaptive
    #      constant gain by a wide margin; the offline mean trails further.
    for proc in ("Dow", "Fcc"):
        qa, ea, mba = (f"RuleMeanQinObl{proc}", f"RuleMeanEmaAdaptive{proc}",
                       f"RuleMeanMeanBias{proc}")
        if have(qa, ea):
            add(f"decreasing gain trails ({proc})",
                d[qa] <= d[ea] - 0.15,
                f"qin_obl {d[qa]:.3f} <= ema_adaptive {d[ea]:.3f} - 0.15")
        if have(qa, mba):
            add(f"offline mean trails 1/(n+1) ({proc})",
                d[mba] <= d[qa] + EPS,
                f"mean_bias {d[mba]:.3f} <= qin_obl {d[qa]:.3f}")

    # (15) Adaptive alpha is an interior point on Dow (the bug pinned 94% of
    #      cells at the 0.95 grid top; clean data selects ~0.5).
    if have("AlphaDow"):
        add("Dow alpha interior", 0.05 + EPS < d["AlphaDow"] < 0.95 - EPS,
            f"alpha {d['AlphaDow']:.2f} strictly inside (0.05, 0.95)")

    # (16) Assay-recovery anchors: exact recovered counts, and the legacy
    #      detector's fingerprint (it kept a series that is mostly one-hour
    #      gaps; the true assay series is not).
    if have("DowTrainAssays"):
        add("train assay count", abs(d["DowTrainAssays"] - 1710) < 0.5,
            f"{d['DowTrainAssays']:.0f} == 1710")
    if have("DowValAssays"):
        add("val assay count", abs(d["DowValAssays"] - 756) < 0.5,
            f"{d['DowValAssays']:.0f} == 756")
    if have("DowTrueOneHourPctVal", "DowLegacyOneHourPctVal"):
        add("legacy detector fingerprint",
            d["DowTrueOneHourPctVal"] < 5.0 < 50.0 < d["DowLegacyOneHourPctVal"],
            f"true 1h-gap {d['DowTrueOneHourPctVal']:.1f}% < 5 << legacy {d['DowLegacyOneHourPctVal']:.0f}%")

    # (17) FS reversal: selection lifts the weakest linear base's DEPLOYED
    #      accuracy by a material margin; the strongest base is at the ceiling.
    if have("FsRidgeDowDeployedGain"):
        add("FS rescues weak base (Ridge)", d["FsRidgeDowDeployedGain"] >= 0.05,
            f"Ridge best-selector deployed gain {d['FsRidgeDowDeployedGain']:+.3f} >= 0.05")
    if have("FsHistGBDTDowDeployedGain"):
        add("FS flat at the ceiling (HistGBDT)", d["FsHistGBDTDowDeployedGain"] <= 0.05,
            f"HistGBDT gain {d['FsHistGBDTDowDeployedGain']:+.3f} <= 0.05")

    # (18) The classical pipelines are seed-deterministic on Dow, which is why
    #      the classical band is the headline.
    if have("DowClassicalSeedSDMax"):
        add("classical seed-determinism (Dow)", d["DowClassicalSeedSDMax"] <= 0.02,
            f"max classical deployed seed-SD {d['DowClassicalSeedSDMax']:.3f} <= 0.02")

    return checks


def run(d: Dict[str, float], label: str) -> List[Tuple[str, bool, str]]:
    checks = check_invariants(d)
    fails = [c for c in checks if not c[1]]
    mark = "OK" if not fails else "FAIL"
    print(f"  [{mark}] {label}: {len(checks) - len(fails)}/{len(checks)} invariants passed")
    for name, _, detail in fails:
        print(f"        x {name}  ({detail})")
    return fails


def main() -> int:
    if not JSON_PATH.exists():
        print(f"ERROR: {JSON_PATH} not found. Run build_paper_numbers.py first.")
        return 2
    real = load_numbers()
    print(f"Loaded {len(real)} numbers from {JSON_PATH.name}\n")

    print("[1] REAL DATA  -- every invariant must hold:")
    real_fails = run(real, "real")

    print("\n[2] PROBE  -- plant deliberate lies; the checker MUST catch them:")
    probe = copy.deepcopy(real)
    planted = {}
    if "BandWidthDowClassical" in probe:
        probe["BandWidthDowClassical"] = 0.99      # lie: classical band blew open
        planted["narrow classical band Dow"] = "set classical band 0.141 -> 0.99"
    if "PerBaseDowRidgeArrc" in probe and "PerBaseDowRidgeStatic" in probe:
        probe["PerBaseDowRidgeArrc"] = probe["PerBaseDowRidgeStatic"] - 0.05
        planted["correction never hurts Dow"] = "set Ridge deployed below its static"
    if "FccSparsityGainRet1" in probe:
        probe["FccSparsityGainRet1"] = -0.5        # lie: a crossover appears at 1%
        planted["FCC gain positive @ 1%"] = "set 1% gain 0.37 -> -0.5"
    if "FccBandRet1" in probe:
        probe["FccBandRet1"] = 0.001               # lie: band no longer widens
        planted["FCC band widens with sparsity"] = "set 1% band 0.130 -> 0.001"
    if "RuleMeanQinOblDow" in probe:
        probe["RuleMeanQinOblDow"] = probe.get("RuleMeanEmaAdaptiveDow", 0.7) + 0.01
        planted["decreasing gain trails (Dow)"] = "set qin_obl mean above ema_adaptive"
    if "AlphaDow" in probe:
        probe["AlphaDow"] = 0.95                   # lie: alpha saturates again
        planted["Dow alpha interior"] = "set alpha 0.50 -> 0.95"
    if "FsRidgeDowDeployedGain" in probe:
        probe["FsRidgeDowDeployedGain"] = -0.01    # lie: FS reversal disappears
        planted["FS rescues weak base (Ridge)"] = "set Ridge FS gain +0.115 -> -0.01"
    if "DowLegacyOneHourPctVal" in probe:
        probe["DowLegacyOneHourPctVal"] = 2.0      # lie: the bug fingerprint vanishes
        planted["legacy detector fingerprint"] = "set legacy 1h-gap 72% -> 2%"
    if "MeanBiasBandRatioFcc" in probe:
        probe["MeanBiasBandRatioFcc"] = 1.0        # lie: mean_bias keeps the collapse
        planted["mean-bias breaks collapse Fcc"] = "set FCC mean_bias ratio 4.2 -> 1.0"
    if "RuleBandQinOblFcc" in probe:
        probe["RuleBandQinOblFcc"] = 0.05          # lie: decreasing gain keeps the collapse
        planted["decreasing gain breaks collapse (FCC)"] = "set qin_obl FCC band 0.187 -> 0.05"
    if "FccFriedmanPRetOne" in probe:
        probe["FccFriedmanPRetOne"] = 0.001        # lie: the 1% stratum is significant again
        planted["FCC 1% stratum not significant"] = "set 1% Friedman p 0.065 -> 0.001"
    if "DecoupleTrainfixMaxDev" in probe:
        probe["DecoupleTrainfixMaxDev"] = 0.20     # lie: training density suddenly matters
        planted["feedback channel governs deployment (FCC)"] = "set cellX dev 0.005 -> 0.20"
    if "DelayDeployedMeanDTwo" in probe:
        probe["DelayDeployedMeanDTwo"] = 0.50      # lie: delay ordering breaks
        planted["return delay degrades deployment monotonically"] = "set D2 mean 0.657 -> 0.50"
    if "PerBaseDowiTransformerArrc" in probe:
        probe["PerBaseDowiTransformerArrc"] = 0.30  # lie: exclusion hides an outlier
        planted["degenerate base inside band (Dow)"] = "set iTransformer deployed 0.699 -> 0.30"
    probe_fails = {c[0] for c in check_invariants(probe) if not c[1]}
    for name, how in planted.items():
        caught = name in probe_fails
        print(f"        {'caught' if caught else 'MISSED'}: {name}  ({how})")
    probe_ok = set(planted) <= probe_fails

    print("\n=== VERDICT ===")
    print(f"  real data clean   : {'PASS' if not real_fails else 'FAIL'}")
    print(f"  probe caught lies : {'PASS' if probe_ok else 'FAIL  <-- checker did NOT catch a planted lie!'}")
    ok = (not real_fails) and probe_ok
    print(f"  OVERALL           : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
