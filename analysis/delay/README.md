# Laboratory turnaround and missingness

The scripts behind the supplementary tables on laboratory turnaround (`tab:supp_turnaround_dow`, `tab:supp_turnaround_fcc`), variable-delay bias correction (`tab:supp_delay_correctors`) and clustered and process-dependent missingness (`tab:supp_missing`), and the numbers the text quotes from these runs.

| Path | Content |
|---|---|
| `delay_sim/` | Event-based simulation of the feedback loop, built on the study code in `src/`: `cache_cells.py` fits each cell of the study once and caches what the simulation needs; `sweep.py` runs the timing conditions of `conditions.py` (`events.py`, `evaluate.py`); `missing.py` replaces the random FCC masks by the masks of `masks.py`. |
| `reduce_sweep.py` | Per-base means of the per-cell runs: the files in `inputs/`. |
| `make_delay_tables.py` | The four tables (a CSV with one row per printed cell and the LaTeX tabular), `text_values.csv` (every number the text quotes from these runs, with its definition) and `dow_assay_gaps.csv`. Reads `inputs/` and `results/recon/manifest_release.csv`. |
| `inputs/` | Per-base means of the runs used for the paper: R², shares and hours only. |
| `expected/` | The outputs of `make_delay_tables.py`. The Supplementary Material prints these four tables (Tables S8–S11) with fewer rows or columns. |
| `verify.sh` | Rebuilds `expected/` from `inputs/` into a temporary folder and compares the files byte for byte. |

## Tables from the per-base means (seconds)

```
python analysis/delay/make_delay_tables.py --out <folder>
PY=python bash analysis/delay/verify.sh
```

## The simulation (hours; needs the data)

From the package root, with the Dow and FCC data in place (`data/README.md`). The Kalman variants import `analysis/correctors/timestamped_correctors.py` (another folder can be given in `TIMESTAMPED_CORRECTORS_DIR`). `CACHE` is any local folder; it holds the target series, so keep it private.

```
export PYTHONPATH=analysis/delay
python -m delay_sim.cache_cells dow --cache CACHE
python -m delay_sim.cache_cells fcc --cache CACHE --retention 1 2 3 5 10 20 30 50
V="arrival sampled newest closedloop_k1 gs17_minmax gs17_q05_95 kalman_ou decay_arrival"
python -m delay_sim.sweep dow --cache CACHE --out dow_timing_v2.csv --reps 5 --variants $V
python -m delay_sim.sweep dow --cache CACHE --out dow_timing_decaynewest.csv --reps 5 --variants arrival newest decay_newest
python -m delay_sim.sweep fcc --cache CACHE --out fcc_timing_v2.csv --reps 3 --variants $V
python -m delay_sim.sweep fcc --cache CACHE --out fcc_timing_decaynewest.csv --reps 3 --variants arrival newest decay_newest
python -m delay_sim.missing armA --cache CACHE --out fcc_missing_armA.csv
python -m delay_sim.missing cacheB --cache CACHE
python -m delay_sim.missing armB --cache CACHE --out fcc_missing_armB.csv
python analysis/delay/reduce_sweep.py --dow dow_timing_v2.csv dow_timing_decaynewest.csv \
    --fcc fcc_timing_v2.csv fcc_timing_decaynewest.csv \
    --missing-a fcc_missing_armA.csv --missing-b fcc_missing_armB.csv --out <folder>
```

`cache_cells` fits the ten Dow bases (nine classical and KSF-Net) and the nine classical FCC bases at the eight retention levels, three seeds or masks each, exactly as the study's runners do. `cacheB` refits five bases on training labels drawn by the non-random mechanisms (2% and 10% retention). The runs skip cells that are already done; `cache_cells` and `missing` stop after `--max-minutes` (default 110), and running the same command again continues where it stopped. On an Apple M1 with three processes, the Dow sweeps took about 2 minutes, the FCC sweeps about 80 minutes, arm A about 65 minutes, the arm-B refits about 70 minutes and arm B about 7 minutes. The per-cell files hold RMSE in the units of the data; `reduce_sweep.py` keeps only R², shares and hours.

The runs are deterministic. Other platforms and library builds can differ slightly (see the top-level README).
