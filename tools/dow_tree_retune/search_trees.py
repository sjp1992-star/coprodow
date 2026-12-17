#!/usr/bin/env python3
"""25-trial Optuna search for the four Dow tree ensembles (robustness check of the Dow tuning).

Protocol of src/tune_deep_dow.py, so the tree and network checks are comparable:
  - data: the 1,585 training assays of the paper's Dow loader (load_dow(identification="certified",
    remove_y_spikes=True), the call run_sparse_lab_dow.run() makes); the 628 validation assays are never loaded
    into the objective;
  - objective: median static R^2 over a blocked 5-fold split (contiguous blocks, bounds int(i*n/5), no shuffle).
    Trees have no early stopping, so a fold is fitted on all four other blocks;
  - TPESampler(seed=42), defaults otherwise (10 random start-up trials); trial 0 is the hand-set configuration
    (enqueued, as PRE_TUNING_DEFAULTS), so the selected configuration is at least as good on the objective;
    ties go to the earlier trial;
  - model seed 42 during the search; losses are not searched (HistGBDT absolute error, XGBoost squared error).

Before searching it checks the package versions against the paper's environment, the modules it loads from src/
and the Dow input files against pins.json, and the builder against the runner's own make_base().

    python tools/dow_tree_retune/search_trees.py --src src --out <workdir>/search [--models ...] [--trials 25]

<workdir> lies outside the repository (the script refuses to write inside it).

Writes per model <out>/<model>_search.json and <model>_trials.csv (a finished model is skipped on a re-run; an
interrupted one is redone from trial 0, which gives the same trials), then <out>/best_configs.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")   # as run_sparse_lab_dow.py and reproduce/_common.sh
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tree_configs as tc  # noqa: E402

N_TRAIN, N_FEATURES = 1585, 264   # the paper's Dow training set (lag features complete)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_runner(src):
    sys.path.insert(0, str(src))
    import run_sparse_lab_dow as rmod   # noqa: E402  (the paper's Dow runner, unchanged)
    return rmod


def search_one(name, X, y, rmod, n_trials, optuna, log):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(dict(tc.HANDSET[name]))
    failures = []

    def objective(trial):
        t0 = time.time()
        params = tc.suggest(trial, name)
        try:
            score, folds = tc.cv_median(name, params, X, y, rmod)
            if not np.isfinite(score):
                score = -1e9
        except Exception as e:  # noqa: BLE001  (as tune_deep_dow.py: one failed trial never stops the study)
            failures.append({"trial": trial.number, "error": f"{type(e).__name__}: {e}"})
            log(f"    [trial-fail {name} #{trial.number}] {type(e).__name__}: {e}")
            return -1e9
        trial.set_user_attr("folds", folds)
        trial.set_user_attr("seconds", round(time.time() - t0, 2))
        log(f"    [{name} #{trial.number}] CV-median R2={score:.4f} folds={[round(f, 3) for f in folds]} "
            f"({time.time() - t0:.1f}s) {params}")
        return score

    t_start = time.time()
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
    trials = study.trials
    if trials[0].params != tc.HANDSET[name]:
        raise SystemExit(f"{name}: trial 0 {trials[0].params} is not the hand-set configuration {tc.HANDSET[name]}")
    values = [t.value for t in trials]
    best_i = int(np.argmax(values))          # first maximum: a tie goes to the earlier trial (trial 0 first)
    if study.best_trial.number != trials[best_i].number:
        raise SystemExit(f"{name}: optuna's best trial {study.best_trial.number} != first maximum {best_i}")
    best = trials[best_i]
    out = {
        "model": name,
        "label": tc.LABEL[name],
        "n_trials": len(trials),
        "n_failed": len(failures),
        "failures": failures,
        "sampler": "optuna.samplers.TPESampler(seed=42), defaults (n_startup_trials=10)",
        "objective": "median static R^2 over a blocked 5-fold split of the 1,585 training assays "
                     "(contiguous blocks, bounds int(i*n/5), no shuffle, no early stopping); model seed 42",
        "space": tc.SPACE[name],
        "handset": {"trial": 0, "params": trials[0].params, "cv_median": trials[0].value,
                    "folds": trials[0].user_attrs.get("folds")},
        "best": {"trial": best.number, "params": best.params, "cv_median": best.value,
                 "folds": best.user_attrs.get("folds"), "is_handset": best.number == 0},
        "trials": [{"trial": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                    "folds": t.user_attrs.get("folds"), "seconds": t.user_attrs.get("seconds")} for t in trials],
        "seconds": round(time.time() - t_start, 1),
    }
    return out


def write_trials_csv(path, res):
    keys = [d["name"] for d in res["space"]]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "state", "cv_median", "fold1", "fold2", "fold3", "fold4", "fold5", "seconds", *keys])
        for t in res["trials"]:
            folds = t["folds"] or [None] * 5
            w.writerow([t["trial"], t["state"], t["value"], *folds, t["seconds"],
                        *["None" if t["params"].get(k) is None else t["params"].get(k) for k in keys]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="src/ of this repository")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=tc.MODELS, choices=tc.MODELS)
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--check-only", action="store_true", help="run the checks, load the data, do not search")
    ap.add_argument("--allow-env-mismatch", action="store_true",
                    help="cloud dry run only: other package versions than the paper's environment")
    a = ap.parse_args()

    src = Path(a.src).resolve()
    out = Path(a.out).resolve()
    tc.refuse_inside_bundle(out, src)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "search.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    rmod = load_runner(src)
    import optuna   # noqa: E402
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    env = tc.environment()
    log(f"[{now()}] search: src={src} out={out} models={a.models} trials={a.trials}")
    log(f"[env] {json.dumps(env)}")
    problems = tc.check_versions(env, need_optuna=True)
    if problems:
        log("[env] differs from the paper environment: " + "; ".join(problems))
        if not a.allow_env_mismatch:
            raise SystemExit(2)
    bad, pin_info = tc.check_pins(src)
    if bad:
        for b in bad:
            log(f"[pin] {b}")
        raise SystemExit("[pin] the modules or the Dow input files differ from pins.json: stop")
    log(f"[pin] {len(pin_info['modules'])} modules and 2 Dow input files match pins.json")

    data = rmod.load_dow(identification="certified", remove_y_spikes=True)   # as run_sparse_lab_dow.run()
    X, y = data["X_train"], data["y_train"]
    if X.shape != (N_TRAIN, N_FEATURES) or len(y) != N_TRAIN:
        raise SystemExit(f"training set {X.shape}, expected ({N_TRAIN}, {N_FEATURES})")
    bounds = [int(i * len(y) / tc.N_FOLDS) for i in range(tc.N_FOLDS + 1)]
    log(f"[data] {X.shape[0]} training assays x {X.shape[1]} inputs; fold bounds {bounds}; "
        f"validation assays not used ({len(data['y_val'])} loaded by the loader, untouched)")
    del data["X_val"], data["y_val"]

    rep = tc.check_builder(rmod, data["kiv_indices"])
    log(f"[builder] hand-set configurations equal make_base() for seeds 42/52/62: {json.dumps(rep)}")
    for name in a.models:
        probs = tc.in_space(name, tc.HANDSET[name])
        if probs:
            raise SystemExit(f"[space] hand-set outside the search space: {probs}")
    if a.check_only:
        log("[check-only] all checks passed")
        return

    script_sha = tc.sha256(Path(__file__))
    for name in a.models:
        jpath = out / f"{name}_search.json"
        if jpath.exists():
            prev = json.loads(jpath.read_text())
            if prev.get("n_trials") == a.trials:
                log(f"[skip] {name}: {a.trials} trials already in {jpath.name}")
                continue
        log(f"[study] {name}: {a.trials} trials")
        res = search_one(name, X, y, rmod, a.trials, optuna, log)
        res.update({"finished": now(), "environment": env, "pins": {"ok": True, **pin_info},
                    "builder_check": rep, "script_sha256": script_sha,
                    "tree_configs_sha256": tc.sha256(HERE / "tree_configs.py"), "argv": sys.argv})
        tc.write_json(jpath, res)
        write_trials_csv(out / f"{name}_trials.csv", res)
        b = res["best"]
        log(f"[done] {name}: hand-set CV {res['handset']['cv_median']:.4f}; best trial {b['trial']} "
            f"CV {b['cv_median']:.4f} {b['params']} ({res['seconds']:.0f}s, failed {res['n_failed']})")

    best = {}
    for name in tc.MODELS:
        jpath = out / f"{name}_search.json"
        if not jpath.exists():
            continue
        r = json.loads(jpath.read_text())
        best[name] = {"trial": r["best"]["trial"], "params": r["best"]["params"], "cv_median": r["best"]["cv_median"],
                      "handset_cv_median": r["handset"]["cv_median"], "n_trials": r["n_trials"],
                      "n_failed": r["n_failed"]}
    tc.write_json(out / "best_configs.json", best)
    log(f"[{now()}] best configurations -> {out / 'best_configs.json'}")


if __name__ == "__main__":
    main()
