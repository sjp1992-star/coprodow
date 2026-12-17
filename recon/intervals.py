"""Feasible vertex-time and vertex-value interval for every recovered Dow assay event
(local two-piece model, exact formatting tolerance; where no time is feasible at the exact
bounds, the interval at doubled bounds is added in *_2u columns).  Writes intervals_raw.csv, which
holds Dow assay values (keep it local); build_manifest.py turns it into the reconstruction manifest.

usage: intervals.py [<outdir>]      (default: results/recon/intervals)"""
import sys, os, time, numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)             # release: the scripts sit together in recon/
import t4lib as L

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results", "recon", "intervals")
os.makedirs(OUT, exist_ok=True)
raw = L.load_raw()
G = {}

def work(args):
    name, i, a1, b2, th = args
    r = G[name]
    q = L.event_interval(r["t"], r["y"], r["u"], a1, b2, th, coarse_min=5.0, fine_s=5.0, half_width_h=3.0)
    if q["n_components"] and ((q["edge_lo"] and th - 3.0 > r["t"][a1]) or (q["edge_hi"] and th + 3.0 < r["t"][b2])):
        q = L.event_interval(r["t"], r["y"], r["u"], a1, b2, th, coarse_min=5.0, fine_s=5.0, half_width_h=None)
    if not q["feasible_at_hat"] and q["n_components"] == 0:
        # tiny feasible set near the estimate missed by the coarse grid: fine local scan
        q = L.event_interval(r["t"], r["y"], r["u"], a1, b2, th, coarse_min=10/60, fine_s=2.0, half_width_h=0.25)
    if q["n_components"] == 0:
        # no feasible time at the exact rounding bounds: report the interval at doubled bounds (2u) in
        # separate *_2u columns, so lo/hi (used by make_alternatives.py) stay as they were
        q2 = L.event_interval(r["t"], r["y"], 2.0 * r["u"], a1, b2, th, coarse_min=5.0, fine_s=5.0, half_width_h=3.0)
        if q2["n_components"] and ((q2["edge_lo"] and th - 3.0 > r["t"][a1]) or (q2["edge_hi"] and th + 3.0 < r["t"][b2])):
            q2 = L.event_interval(r["t"], r["y"], 2.0 * r["u"], a1, b2, th, coarse_min=5.0, fine_s=5.0, half_width_h=None)
        if q2["n_components"] == 0:
            q2 = L.event_interval(r["t"], r["y"], 2.0 * r["u"], a1, b2, th, coarse_min=10/60, fine_s=2.0, half_width_h=0.25)
        q.update({f"{k}_2u": q2[k] for k in ("lo", "hi", "n_components", "feasible_at_hat", "vmin", "vmax")})
    q.update(name=name, i=i)
    return q

def init(raw_):
    for name in ("train", "val"):
        r = raw_[name]
        G[name] = dict(t=r["t"], y=r["y"], u=L.point_tolerance(r["y"], r["float32"]))

if __name__ == "__main__":
    tabs = {}
    jobs = []
    for name in ("train", "val"):
        r = raw[name]
        et = L.recover_with_pieces(r["t"], r["y"], r["float32"])
        df = et.df.copy(); df["split"] = name; df["event_id"] = np.arange(len(df))
        tabs[name] = df
        for e in df[df.kind_b == "vertex"].itertuples():
            jobs.append((name, int(e.event_id), int(e.a1), int(e.b2), float(e.t)))
    t0 = time.time()
    with Pool(4, initializer=init, initargs=(raw,)) as p:
        res = p.map(work, jobs, chunksize=8)
    print("intervals: %d events in %.0fs" % (len(res), time.time() - t0), flush=True)
    R = pd.DataFrame(res)
    allrows = []
    for name in ("train", "val"):
        r = raw[name]; df = tabs[name]
        rr = R[R.name == name].set_index("i")
        c2 = ["lo_2u", "hi_2u", "n_components_2u", "feasible_at_hat_2u", "vmin_2u", "vmax_2u"]
        df = df.join(rr[["lo", "hi", "n_components", "feasible_at_hat", "vmin", "vmax"] + c2], on="event_id")
        df["width_min"] = (df.hi - df.lo) * 60
        df["width_min_2u"] = (df.hi_2u - df.lo_2u) * 60
        t0d = r["t0"]
        df["timestamp"] = [(t0d + pd.to_timedelta(x, unit="h")).round("s") if np.isfinite(x) else pd.NaT for x in df.t]
        df["t_lo_ts"] = [(t0d + pd.to_timedelta(x, unit="h")).round("s") if np.isfinite(x) else pd.NaT for x in df.lo]
        df["t_hi_ts"] = [(t0d + pd.to_timedelta(x, unit="h")).round("s") if np.isfinite(x) else pd.NaT for x in df.hi]
        df["t_lo_2u_ts"] = [(t0d + pd.to_timedelta(x, unit="h")).round("s") if np.isfinite(x) else pd.NaT for x in df.lo_2u]
        df["t_hi_2u_ts"] = [(t0d + pd.to_timedelta(x, unit="h")).round("s") if np.isfinite(x) else pd.NaT for x in df.hi_2u]
        tg = r["t"]
        def row_of(x):
            return int(np.clip(np.searchsorted(tg, x + 1e-6, side="right") - 1, 0, len(tg) - 1))
        df["row_lo"] = [row_of(x) if np.isfinite(x) else -1 for x in df.lo]
        df["row_hi"] = [row_of(x) if np.isfinite(x) else -1 for x in df.hi]
        lo_any, hi_any = df.lo.fillna(df.lo_2u), df.hi.fillna(df.hi_2u)
        df["row_lo_any"] = [row_of(x) if np.isfinite(x) else -1 for x in lo_any]
        df["row_hi_any"] = [row_of(x) if np.isfinite(x) else -1 for x in hi_any]
        df["x_row_ambiguous"] = (df.row_lo != df.row_hi) & (df.kind_b == "vertex")
        df["x_row_ambiguous_any"] = (df.row_lo_any != df.row_hi_any) & (df.kind_b == "vertex")
        df["row_timestamp"] = r["df"]["timestamp"].to_numpy()[df.row.to_numpy()]
        v = df.value.to_numpy()
        df["on_lab_grid_0p01"] = np.abs(v - np.round(v, 2)) < 1e-3
        df["on_lab_grid_0p1"] = np.abs(v - np.round(v, 1)) < 1e-3
        mins = df.t.to_numpy() * 60
        df["near_whole_minute"] = np.abs(mins - np.round(mins)) < 0.1
        allrows.append(df)
    A = pd.concat(allrows, ignore_index=True)
    A.to_csv(os.path.join(OUT, "intervals_raw.csv"), index=False)
    V = A[A.kind_b == "vertex"]
    for name, g in V.groupby("split"):
        w = g.width_min
        print(name, "n", len(g), "hat feasible %.3f" % g.feasible_at_hat.mean(), "components>1:", int((g.n_components > 1).sum()),
              "no-feasible:", int((g.n_components == 0).sum()))
        print("   width (min): median %.2f  p75 %.2f p90 %.2f p95 %.2f p99 %.2f max %.1f;  >1min %.3f >10min %.3f >30min %.3f"
              % (w.median(), w.quantile(.75), w.quantile(.9), w.quantile(.95), w.quantile(.99), w.max(), (w > 1).mean(), (w > 10).mean(), (w > 30).mean()))
        for k, gg in g.groupby("kind"):
            print("   ", k, len(gg), "median %.2f p90 %.2f max %.1f  x-row ambiguous %d" % (gg.width_min.median(), gg.width_min.quantile(.9), gg.width_min.max(), gg.x_row_ambiguous.sum()))
        print("   value range width: median %.2g p90 %.2g max %.3g" % ((g.vmax - g.vmin).median(), (g.vmax - g.vmin).quantile(.9), (g.vmax - g.vmin).max()))
