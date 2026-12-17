"""Hand-set configurations, search spaces, builder and checks for the Dow tree re-tuning check.

HANDSET holds the values that make_base() in src/run_sparse_lab_dow.py gives the four tree
ensembles; every reported Dow result uses them.  build(name, params, seed, rmod) makes the same wrapper that
make_base() makes, with the searched values replaced, so a re-tuned row differs from the hand-set row only in those
values.  check_builder() verifies this against make_base() itself (parameters and predictions) before any search or
evaluation, and check_pins() verifies that every module the run imports from src/, and the two Dow input files, are
byte-identical to the files listed in pins.json.

Importable without optuna: the evaluation runs in the paper's own environment, which has none.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PINS = HERE / "pins.json"          # SHA-256 of src/*.py of this repository and of the two Dow input files

MODELS = ["RandomForest", "ExtraTrees", "XGBoost", "HistGBDT"]
LABEL = {"RandomForest": "Random forest", "ExtraTrees": "ExtraTrees", "XGBoost": "XGBoost",
         "HistGBDT": "HistGBDT"}
TUNED_SUFFIX = "@tuned"          # base_model name of a re-tuned row in the runner's CSV
SEARCH_SEED = 42                  # model seed during the search (as src/tune_deep_dow.py)
N_FOLDS = 5

HANDSET = {
    "RandomForest": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 5, "max_features": 1.0},
    "ExtraTrees": {"n_estimators": 250, "max_depth": 15, "min_samples_leaf": 15, "max_features": 0.719},
    "XGBoost": {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05, "min_child_weight": 1,
                "subsample": 0.8, "colsample_bytree": 0.8},
    "HistGBDT": {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 20,
                 "l2_regularization": 1.0},
}
# XGBoost: make_base() leaves min_child_weight unset, i.e. at the library default, which check_builder() confirms is 1.
XGB_UNSET_IN_RUNNER = {"min_child_weight": 1}


def _int(name, low, high):
    return {"name": name, "kind": "int", "low": low, "high": high, "log": False}


def _float(name, low, high, log=False):
    return {"name": name, "kind": "float", "low": low, "high": high, "log": log}


_FOREST = [
    _int("n_estimators", 100, 500),
    {"name": "max_depth", "kind": "cat", "choices": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, None]},  # None: unlimited
    _int("min_samples_leaf", 2, 20),
    _float("max_features", 0.3, 1.0),
]
# One list per model, in the order the values are drawn.  Random forest and ExtraTrees share theirs (the brief);
# the ranges follow the FCC 5-trial search in src/_bench_sklearn.py, widened where a hand-set value lies outside it
# (random forest: unlimited depth).  Every hand-set value lies inside (in_space(), tested).
SPACE = {
    "RandomForest": _FOREST,
    "ExtraTrees": _FOREST,
    "XGBoost": [
        _int("n_estimators", 100, 500),
        _int("max_depth", 3, 8),
        _float("learning_rate", 0.01, 0.2, log=True),
        _int("min_child_weight", 1, 10),
        _float("subsample", 0.6, 1.0),
        _float("colsample_bytree", 0.6, 1.0),
    ],
    "HistGBDT": [
        _int("max_depth", 3, 8),
        _float("learning_rate", 0.01, 0.2, log=True),
        _int("max_iter", 100, 500),
        _int("min_samples_leaf", 5, 50),
        _float("l2_regularization", 1e-4, 10.0, log=True),
    ],
}


def suggest(trial, name):
    """Draw one configuration from SPACE[name] (optuna trial; the order of the calls is fixed)."""
    p = {}
    for d in SPACE[name]:
        if d["kind"] == "int":
            p[d["name"]] = trial.suggest_int(d["name"], d["low"], d["high"], log=d["log"])
        elif d["kind"] == "float":
            p[d["name"]] = trial.suggest_float(d["name"], d["low"], d["high"], log=d["log"])
        else:
            p[d["name"]] = trial.suggest_categorical(d["name"], d["choices"])
    return p


def in_space(name, params):
    """List of problems (empty when every value lies in SPACE[name] and the keys match)."""
    probs = []
    keys = [d["name"] for d in SPACE[name]]
    if sorted(params) != sorted(keys):
        probs.append(f"{name}: keys {sorted(params)} != {sorted(keys)}")
        return probs
    for d in SPACE[name]:
        v = params[d["name"]]
        if d["kind"] == "cat":
            if v not in d["choices"]:
                probs.append(f"{name}.{d['name']}={v!r} not in {d['choices']}")
        elif d["kind"] == "int":
            if not (isinstance(v, (int, np.integer)) and not isinstance(v, bool) and d["low"] <= v <= d["high"]):
                probs.append(f"{name}.{d['name']}={v!r} not an int in [{d['low']}, {d['high']}]")
        else:
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and d["low"] <= float(v) <= d["high"]):
                probs.append(f"{name}.{d['name']}={v!r} not in [{d['low']}, {d['high']}]")
    return probs


def build(name, params, seed, rmod):
    """The runner's wrapper for `name` with `params` (rmod = the imported src/run_sparse_lab_dow module)."""
    p = dict(params)
    if sorted(p) != sorted(HANDSET[name]):
        raise ValueError(f"{name}: parameters {sorted(p)} != {sorted(HANDSET[name])}")
    if name == "HistGBDT":
        return rmod.HistGBDTWrapper(loss="absolute_error", random_state=seed, **p)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return rmod._SkWrap("RandomForest", RandomForestRegressor(**p, n_jobs=-1, random_state=seed))
    if name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return rmod._SkWrap("ExtraTrees", ExtraTreesRegressor(**p, n_jobs=-1, random_state=seed))
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return rmod._SkWrap("XGBoost", XGBRegressor(**p, n_jobs=-1, random_state=seed, verbosity=0))
    raise ValueError(name)


def estimator_params(wrapper):
    """get_params() of the estimator inside a runner wrapper (JSON-friendly)."""
    out = {}
    for k, v in sorted(wrapper.model_.get_params().items()):
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        elif not isinstance(v, (int, float, str, bool, type(None))):
            v = repr(v)
        if isinstance(v, float) and v != v:
            v = "nan"          # XGBoost's `missing`; NaN != NaN would fail the comparison
        out[k] = v
    return out


def _xgb_min_child_weight_default():
    from xgboost import XGBRegressor
    rng = np.random.default_rng(0)
    m = XGBRegressor(n_estimators=2, verbosity=0).fit(rng.normal(size=(50, 3)), rng.normal(size=50))
    cfg = json.loads(m.get_booster().save_config())
    return float(cfg["learner"]["gradient_booster"]["tree_train_param"]["min_child_weight"])


def check_builder(rmod, kiv, make_base=None, seeds=(42, 52, 62), n=400, p=30):
    """build(name, HANDSET[name], seed) must equal make_base(name, seed, kiv): same wrapper class and settings, same
    estimator parameters (XGBoost: the one key make_base leaves unset is at its library default), and the same
    predictions on a synthetic data set.  Raises AssertionError otherwise; returns a report."""
    make_base = make_base or rmod.make_base
    rng = np.random.default_rng(20261130)
    X = rng.normal(size=(n, p))
    y = X[:, 0] - 0.5 * X[:, 1] ** 2 + 0.3 * rng.normal(size=n)
    Xq = rng.normal(size=(100, p))
    report = {}
    xgb_default = _xgb_min_child_weight_default()
    assert xgb_default == float(XGB_UNSET_IN_RUNNER["min_child_weight"]), xgb_default
    for name in MODELS:
        for seed in seeds:
            a = make_base(name, seed, kiv)
            b = build(name, HANDSET[name], seed, rmod)
            assert type(a) is type(b), (name, type(a), type(b))
            assert type(a.model_) is type(b.model_), (name, type(a.model_), type(b.model_))
            if hasattr(a, "_scale"):
                assert (a._scale, a.name) == (b._scale, b.name), name
            pa, pb = estimator_params(a), estimator_params(b)
            if name == "XGBoost":
                for k, dflt in XGB_UNSET_IN_RUNNER.items():
                    assert pa[k] is None and pb[k] == dflt, (k, pa[k], pb[k])
                    pa[k] = dflt
            assert pa == pb, (name, seed, {k: (pa.get(k), pb.get(k)) for k in set(pa) | set(pb)
                                           if pa.get(k) != pb.get(k)})
            if seed == seeds[0]:
                ya = np.asarray(a.fit(X, y).predict(Xq), dtype=float)
                yb = np.asarray(b.fit(X, y).predict(Xq), dtype=float)
                diff = float(np.max(np.abs(ya - yb)))
                # forests add their trees' predictions in parallel threads, so the last bit may differ
                assert diff <= 1e-12 * max(1.0, float(np.max(np.abs(ya)))), (name, diff)
                report[name] = {"params_equal_seeds": list(seeds), "max_abs_prediction_diff": diff}
    report["xgboost_min_child_weight_default"] = xgb_default
    return report


# ---------------------------------------------------------------- objective (as src/tune_deep_dow.py, without ES)
def r2(y_true, y_pred):
    """Copied from src/tune_deep_dow.py."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if not np.isfinite(ss_res) or ss_tot <= 0:
        return -1e9
    return 1.0 - ss_res / ss_tot


def blocked_folds(n, k=N_FOLDS):
    """The blocked K-fold of src/tune_deep_dow.py: contiguous validation blocks with bounds int(i*n/k), no shuffle.
    Trees have no early stopping, so a fold trains on all the other blocks (the network check keeps the last 10%
    of them for early stopping)."""
    bounds = [int(i * n / k) for i in range(k + 1)]
    for i in range(k):
        va = np.arange(bounds[i], bounds[i + 1])
        tr = np.concatenate([np.arange(0, bounds[i]), np.arange(bounds[i + 1], n)])
        yield tr, va


def cv_median(name, params, X, y, rmod, seed=SEARCH_SEED):
    scores = []
    for tr, va in blocked_folds(len(y)):
        m = build(name, params, seed, rmod)
        with np.errstate(all="ignore"):
            m.fit(X[tr], y[tr])
            scores.append(r2(y[va], m.predict(X[va])))
    return float(np.median(scores)), [float(s) for s in scores]


# ---------------------------------------------------------------- environment and pins
PAPER_ENV = {"python": "3.12.7", "numpy": "1.26.4", "scipy": "1.13.1", "scikit-learn": "1.5.1",
             "xgboost": "3.2.0", "pandas": "2.2.2"}
OPTUNA_VERSION = "4.5.0"


def environment():
    from importlib import metadata
    env = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "executable": sys.executable,
           "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    for pkg in ("numpy", "scipy", "scikit-learn", "xgboost", "pandas", "joblib", "threadpoolctl", "optuna", "torch"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    try:
        env["cpu"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        env["cpu"] = None
    return env


def check_versions(env, need_optuna):
    want = dict(PAPER_ENV)
    if need_optuna:
        want["optuna"] = OPTUNA_VERSION
    return [f"{k} {env.get(k)} (paper environment: {v})" for k, v in want.items() if env.get(k) != v]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pins(src, pins_path=PINS):
    """Every module loaded from `src` and the two Dow input files must match pins.json."""
    pins = json.loads(Path(pins_path).read_text())
    src = Path(src).resolve()
    bad, used = [], {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        f = Path(f).resolve()
        try:
            rel = f.relative_to(src).as_posix()
        except ValueError:
            continue
        if not rel.endswith(".py"):
            continue
        h = sha256(f)
        used[rel] = h
        if pins["src"].get(rel) != h:
            bad.append(f"src/{rel}: {h[:12]} (pinned: {str(pins['src'].get(rel))[:12]})")
    dl = sys.modules.get("data_loaders")
    data_dir = Path(dl.DOW_DIR) if dl is not None else None
    data = {}
    for fn, want in pins["dow_data"].items():
        h = sha256(data_dir / fn) if data_dir is not None and (data_dir / fn).exists() else None
        data[fn] = h
        if h != want:
            bad.append(f"data/dow_data/{fn}: {str(h)[:12]} (paper input: {want[:12]})")
    for need in ("run_sparse_lab_dow.py", "run_base_model_swap.py", "data_loaders.py", "arrc.py"):
        if need not in used:
            bad.append(f"src/{need} was not loaded from {src}")
    return bad, {"modules": used, "dow_data": data, "dow_dir": str(data_dir)}


def refuse_inside_bundle(path, src):
    """Outputs never go into the repository (its results/ hold the reported files)."""
    bundle = Path(src).resolve().parent
    p = Path(path).resolve()
    if p == bundle or bundle in p.parents:
        raise SystemExit(f"refusing to write {p}: it is inside the repository {bundle}")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")
    os.replace(tmp, path)
