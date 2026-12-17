#!/usr/bin/env python3
"""Evaluate the hand-set and re-tuned tree configurations with the paper's Dow runner.

Runs src/run_sparse_lab_dow.run() itself, with the arguments of the paper's Dow sweep (reproduce/
s1_sweeps_classical.sh: --L-obs 1 --D-obs 1 --schedules regular, seeds 42 52 62, all seven correction rules).
The only change is make_base(): a base named "<model>@tuned" is built from the selected configuration
(tree_configs.build); every other name goes to the runner's own make_base(), so the hand-set rows are the paper's
configuration, recomputed in the same run.  A model whose best trial is the hand-set one (trial 0) gets no
re-tuned row.

    python tools/dow_tree_retune/eval_trees.py --src src --best <workdir>/search/best_configs.json \
        --out <workdir>/eval/runner_output.csv

Writes the runner's CSV (--out; it holds RMSEs in impurity units and assay gaps: keep it local), and next
to it dow_tree_retune_per_seed.csv (R^2, MSE reduction against persistence and alpha-hat only: the file that is
shipped) and applied_configs.json (the estimator parameters each re-tuned base was actually built with).
Re-running resumes: the runner skips the rows already in --out.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")   # as run_sparse_lab_dow.py and reproduce/_common.sh
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tree_configs as tc  # noqa: E402

MODES = ["naive", "mean_bias", "ema", "ema_adaptive", "ar1", "ar1_huber", "qin_obl"]
PER_SEED_COLUMNS = ["model", "configuration", "seed", "mode", "n_train_labels", "n_eval", "ema_alpha",
                    "static_r2", "persistence_r2", "persistence_r2_full", "corrected_r2",
                    "mse_reduction_vs_persistence"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def persistence_full(rmod, ns):
    """Persistence R^2 at full precision, per seed, for the cell the runner scored (regular schedule, L = D = 1).

    The runner writes it with 5 decimals; the reduction uses this run's full-precision value.  The
    lines below are those of run_sparse_lab_dow.run() for that cell, calling the runner's own
    functions; main() checks that each value rounds to the runner's 5-decimal value in every row."""
    data = rmod.load_dow(identification=ns.identification, remove_y_spikes=not ns.keep_spikes)
    ytr, yte = data["y_train"], data["y_val"]
    n_tr, n_te = len(ytr), len(yte)
    out = {}
    for seed in ns.seeds:
        for (schedule, L) in [(s, L) for s in ns.schedules for L in ns.L_obs]:
            for D in ns.D_obs:
                mtr, mte = rmod.build_masks(schedule, L, n_tr, n_te, seed)
                tr_idx = np.flatnonzero(mtr)
                prior = float(ytr[tr_idx][-1])
                eval_mask = rmod.sl.honest_eval_mask(mte, D, n_te)
                pers = rmod.sl.sparse_persistence(yte, mte, D, prior_lab_value=prior)
                out[int(seed)] = float(rmod._metrics(yte[eval_mask], pers[eval_mask])["r2"])
    return out


def reduce_runner_csv(raw: pd.DataFrame, pers_full=None) -> pd.DataFrame:
    """The shipped per-seed table: no assay values, no RMSEs, no assay times."""
    d = pd.DataFrame({
        "model": raw["base_model"].str.replace(tc.TUNED_SUFFIX, "", regex=False),
        "configuration": np.where(raw["base_model"].str.endswith(tc.TUNED_SUFFIX), "re-tuned", "hand-set"),
        "seed": raw["seed"].astype(int),
        "mode": raw["mode"],
        "n_train_labels": raw["n_train_labels"].astype(int),
        "n_eval": raw["n_eval"].astype(int),
        "ema_alpha": raw["ema_alpha"],
        "static_r2": raw["base_test_r2"],
        "persistence_r2": raw["persistence_r2"],
        "persistence_r2_full": (raw["seed"].astype(int).map(pers_full) if pers_full is not None
                                else raw["persistence_r2"]),
        "corrected_r2": raw["arrc_r2"],
    })
    d["mse_reduction_vs_persistence"] = 1.0 - (1.0 - d["corrected_r2"]) / (1.0 - d["persistence_r2_full"])
    d = d.sort_values(["model", "configuration", "seed", "mode"], kind="mergesort").reset_index(drop=True)
    return d[PER_SEED_COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="src/ of this repository")
    ap.add_argument("--best", help="best_configs.json from search_trees.py (not needed with --check-only)")
    ap.add_argument("--out", required=True, help="the runner's CSV (holds Dow RMSEs and assay gaps: keep it local)")
    ap.add_argument("--models", nargs="+", default=tc.MODELS, choices=tc.MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--allow-env-mismatch", action="store_true",
                    help="cloud dry run only: other package versions than the paper's environment")
    ap.add_argument("--check-only", action="store_true", help="versions, pins and builder only (before the search)")
    a = ap.parse_args()

    src = Path(a.src).resolve()
    out = Path(a.out).resolve()
    tc.refuse_inside_bundle(out, src)
    out.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(src))
    import run_sparse_lab_dow as rmod   # noqa: E402  (the paper's Dow runner, unchanged)

    env = tc.environment()
    print(f"[{now()}] eval: src={src} out={out}", flush=True)
    print(f"[env] {json.dumps(env)}", flush=True)
    problems = tc.check_versions(env, need_optuna=False)
    if problems:
        print("[env] differs from the paper environment: " + "; ".join(problems), flush=True)
        if not a.allow_env_mismatch:
            raise SystemExit(2)
    bad, pin_info = tc.check_pins(src)
    if bad:
        for b in bad:
            print(f"[pin] {b}", flush=True)
        raise SystemExit("[pin] the modules or the Dow input files differ from pins.json: stop")
    print(f"[pin] {len(pin_info['modules'])} modules and 2 Dow input files match pins.json", flush=True)

    orig_make_base = rmod.make_base
    rep = tc.check_builder(rmod, None, make_base=orig_make_base)
    print(f"[builder] hand-set configurations equal make_base() for seeds 42/52/62", flush=True)
    if a.check_only:
        print("[check-only] all checks passed", flush=True)
        return

    best = json.loads(Path(a.best).read_text())
    for m in a.models:
        if m not in best:
            raise SystemExit(f"{m} missing from {a.best}")
        probs = tc.in_space(m, best[m]["params"])
        if probs:
            raise SystemExit(f"selected configuration outside the search space: {probs}")
        if best[m].get("n_failed"):
            raise SystemExit(f"{m}: {best[m]['n_failed']} failed trials in the search; stop")

    applied = {}

    def make_base(name, seed, kiv_indices):
        if name.endswith(tc.TUNED_SUFFIX):
            m = name[: -len(tc.TUNED_SUFFIX)]
            est = tc.build(m, best[m]["params"], seed, rmod)
            got = tc.estimator_params(est)
            prev = applied.setdefault(name, {}).setdefault(str(seed), got)
            if prev != got:
                raise SystemExit(f"{name} seed {seed}: built with different parameters in one cell")
            return est
        return orig_make_base(name, seed, kiv_indices)

    rmod.make_base = make_base     # the runner (and its out-of-fold fits) look the name up at call time

    tuned = [m for m in a.models if best[m]["trial"] != 0]
    bases = list(a.models) + [m + tc.TUNED_SUFFIX for m in tuned]
    argv = ["--bases", *bases, "--seeds", *map(str, a.seeds), "--L-obs", "1", "--D-obs", "1",
            "--schedules", "regular", "--out", str(out)]
    print(f"[run] run_sparse_lab_dow.py {' '.join(argv)}", flush=True)
    saved = sys.argv
    sys.argv = [rmod.__file__, *argv]
    try:
        ns = rmod.parse_args()
    finally:
        sys.argv = saved
    rmod.run(ns)

    raw = pd.read_csv(out)
    want = len(bases) * len(a.seeds) * len(MODES)
    if len(raw) != want or raw.duplicated(["base_model", "seed", "mode"]).any():
        raise SystemExit(f"{out}: {len(raw)} rows, expected {want} distinct (base, seed, mode)")
    for name in [m + tc.TUNED_SUFFIX for m in tuned]:
        m = name[: -len(tc.TUNED_SUFFIX)]
        for s in a.seeds:
            got = applied.get(name, {}).get(str(s))
            if got is None:
                # the cell came from an earlier, resumed run: rebuild to record what that run used
                got = tc.estimator_params(tc.build(m, best[m]["params"], s, rmod))
                applied.setdefault(name, {})[str(s)] = got
            for k, v in best[m]["params"].items():
                if got[k] != v:
                    raise SystemExit(f"{name} seed {s}: {k}={got[k]!r}, selected {v!r}")
            if got.get("random_state") != s:
                raise SystemExit(f"{name}: random_state {got.get('random_state')} != seed {s}")

    pers_full = persistence_full(rmod, ns)
    for _, r in raw.iterrows():
        if abs(round(pers_full[int(r["seed"])], 5) - float(r["persistence_r2"])) > 1e-9:
            raise SystemExit(f"full-precision persistence {pers_full[int(r['seed'])]!r} does not round to the "
                             f"runner's {r['persistence_r2']!r} (seed {r['seed']})")
    print(f"[persistence] full precision {pers_full} (rounds to the runner's value in every row)", flush=True)
    per_seed = reduce_runner_csv(raw, pers_full)
    ps_path = out.parent / "dow_tree_retune_per_seed.csv"
    per_seed.to_csv(ps_path, index=False)
    tc.write_json(out.parent / "applied_configs.json", {
        "selected": {m: best[m] for m in a.models}, "applied": applied, "bases": bases, "argv": argv,
        "environment": env, "pins": {"ok": True, **pin_info}, "builder_check": rep,
        "script_sha256": tc.sha256(Path(__file__)), "tree_configs_sha256": tc.sha256(HERE / "tree_configs.py"),
        "finished": now()})
    print(f"[{now()}] {len(raw)} rows -> {ps_path.name}, applied_configs.json", flush=True)


if __name__ == "__main__":
    main()
