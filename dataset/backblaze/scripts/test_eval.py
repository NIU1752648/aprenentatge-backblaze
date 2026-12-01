"""Final evaluation on the time-separated test period (fit on development, score on test).

What it does
------------
1. Reads the configurations chosen by the cross-validation (<cv dir>/best_configs.json, the
   "one_sd" choice of every model and target): formulation (a) y_7, y_30, y_60 and (b1) bands
   b_0_7, b_7_30, b_30_60, for gradient boosting (gb), logistic regression (lr) and, when the CV
   has it, random forest (rf, bands / formulation b1 only: cv_models.MODEL_FORMULATIONS; so there
   is no rf_a scorer, no test_pred_rf_a.parquet and no rf_b1 - rf_a or gb_a - rf_a difference). The
   negative drive fraction and date step of the CV are reused (15 %, 1).
2. Loads the 40 development landmarks and the 17 test landmarks (split == "test",
   2026-01-07 .. 2026-04-29) into one table with shared category codes. Files are selected by file
   name; every row read is asserted to have the expected split. The 8 gap dates are never read.
3. Time separation (checked with asserts and written to run_info.json):
     - last training landmark 2025-11-05 + 60 days (longest horizon) <= first test landmark
       2026-01-07 (63 days apart): a training landmark's label window never reaches a test date;
     - training labels are strict with CUTOFF = 2025-11-16 (as in cv_models.py), so they use no
       information after 2025-11-16 < 2026-01-07: no failure counted in a training label can lie in
       a test label window (L, L+60];
     - the gap between the label cutoff and the first test date is 52 days (< 60). The segment
       "from_2026-01-21" (test without its first two dates, also the holiday sensitivity check)
       has cutoff -> first test date = 66 days, so it meets even the stricter reading
       "cutoff + 60 <= first test date".
4. Labels. Training: strict_interval_labels with the development cutoff (identical to the CV).
   Test: the same function with cutoff = last data day (2026-06-30), i.e. failure in (L+a, L+b],
   known alive if the drive has a row on some day >= L+b. Compared with the stored y_t (logged).
5. Fit, per model and target: all development dates, all positives + the negative drives of the
   deterministic drive sample (sample_training_rows, all their dates), frequent-model levels from
   the development rows, GB early stopping on the inner-validation drives; probabilities corrected
   with pi (correct_probability). b_0_7 reuses the y_7 fit when labels and config are identical.
   Every test row is scored (also rows with unknown labels, for the cumulative curves).
6. Baselines (scripts/baselines.py), on the same test rows: R1 number of error counters > 0
   (Backblaze rule), R2 number of 7-day increases, R3 sum of log1p(counters), and the failure rate
   per (model, age year) fitted on the development rows with the target's strict labels
   (smoothing m = 10 towards the global rate; unseen cells -> global rate). The "best baseline" of
   each target and metric is chosen on the DEVELOPMENT rows (model-age rate out-of-fold with the
   CV drive folds), never on test.
7. Metrics (evaluate_scores of cv_models.py): recall / precision with an alert budget per date
   (0.01 .. 10 %), PR-AUC, ROC-AUC, log loss, mean predicted vs observed. Formulation (b1) is also
   scored as a cumulative probability 1 - prod(1 - h_k) at 7 / 30 / 60 on the y_t labels
   ("gb_b1", "lr_b1", "rf_b1"). Segments: all test rows; "new_drives" (drives never present in a
   development landmark, i.e. never in the training population); "from_2026-01-21". Point metrics
   also per test date.
8. Drive bootstrap (paired: the same drive resample for every scorer of a segment and target):
   B resamples of the drives with a known y_t label, rows weighted by the drive's multiplicity.
   PR-AUC is exact on each resample (sparse segment sums, equal to average_precision_score with
   the multiplicities as sample weights). recall@1 % keeps the alert set chosen on the original test
   rows (top 1 % of each date by score, fractional credit for ties) and resamples drives: it
   measures the variability due to which drives / failures are in the test set, not the
   variability of the per-date 1 % threshold (second order with ~3,400 alerts per date).
   95 % percentile intervals for every scorer and for the differences gb - lr, gb - rf,
   <model> - best baseline (formulations a and b1) and <model>_b1 - <model>_a.
9. E4 on test: share of rows / drives whose cumulative curve decreases (7 > 30 or 30 > 60) for
   (a) and (b1).

Resume: each fit's test predictions go to tmp/pred_*.parquet and each bootstrap's replicates to
tmp/boot_*.parquet as soon as they are computed; a restart skips them. A restart with other
settings in the same out dir is refused, except that models can be ADDED: the models of the earlier
run are always kept (also with --models rf alone), their configs must be unchanged, their fits are
read from tmp/pred_*.parquet (or, if tmp/ is gone, recovered from test_pred_<model>_*.parquet and
the pi of fits.csv by inverting the pi correction; float32, logged) and never refitted. Cached
bootstrap replicates get the new scorers' columns computed with the same seed, hence the same drive
resamples (the pairing with the earlier scorers is kept). fits.csv has a fixed column set
(FITS_COLS; an older file with other columns is rewritten with them).

Outputs in <out dir> (meant to be committed: CSV / JSON / log; git-ignored: the parquet files)
  test_metrics.csv, test_metrics_by_date.csv, test_bootstrap_ci.csv, baselines_dev_selection.csv,
  e4_test.csv, fits.csv, run_info.json, test_log.txt
  test_pred_<model>_a.parquet, test_pred_<model>_b1.parquet, test_baselines.parquet, tmp/*.parquet

Usage (from dataset/backblaze/):
  uv run python -I scripts/test_eval.py <landmarks dir> <data dir> <cv dir> <out dir>
        [--jobs N] [--models gb,lr,rf] [--n-boot 1000] [--max-mem-gb 12] [--quick]
Homelab command:
  uv run python -I scripts/test_eval.py out/landmarks data out/cv out/test --jobs 4
Adding the random forest to an existing out/test (after cv_models.py --models rf on out/cv):
  uv run python -I scripts/test_eval.py out/landmarks data out/cv out/test --jobs 4 --models gb,lr,rf
Smoke test (3 development dates, 2 test dates, 50 resamples; use another out dir):
  uv run python -I scripts/test_eval.py out/landmarks data out/cv out/test_quick --quick
Expected on the homelab (4 threads, 15 GB): loading ~3-5 min; 10 fits on ~1.9 M training rows
(~20-60 s each) plus scoring 5.8 M test rows (GB ~50 s, LR ~10 s) ~15 min; baselines ~3 min;
bootstrap B = 1000, 3 segments x 3 horizons x 8 scorers ~15-25 min. Total ~40-60 min.
Memory: features of dev + test (18.7 M rows x 44 float32) ~3.3 GB + labels ~0.6 GB + one fit
(logistic ~1.3 kB per training row ~2.5 GB) ~ peak 7-9 GB. --max-mem-gb stops before a fit whose
estimate exceeds the limit (only where the current RSS can be read: Linux /proc).
Random forest added to an existing run (gb / lr cached): 3 rf band fits on ~1.9 M rows (~1.7x a CV
fold: ~15 min each with leaf 100, ~9 min with leaf 1000, extrapolated from the local benchmark in
cv_models.py) + scoring 5.8 M test rows (~1-2 min each) + loading (~4 min) + the bootstrap of the
rf_b1 scorer (~3 min): ~0.5-1 h. Memory: features ~3.3 GB + one rf fit (~0.6 GB) ~ peak 5-6 GB.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse


def load_module(path, name="cv_models"):
    """Import a module from an explicit file path (sys.path does not hold the script dir under -I)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


cv = load_module(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_models.py"))

# --- Fixed design -----------------------------------------------------------------------------
TEST_FIRST, TEST_LAST = date(2026, 1, 7), date(2026, 4, 29)
N_TEST_DATES = 17
DATA_LAST = cv.DAY0 + timedelta(cv.N_DAYS - 1)     # 2026-06-30, cutoff of the test labels
MIN_GAP_DAYS = max(cv.HORIZONS)                   # last training landmark -> first test landmark
SENSITIVITY_FROM = date(2026, 1, 21)              # test without its first two dates
QUICK_DEV_DATES = cv.QUICK_DATES
QUICK_TEST_DATES = (date(2026, 1, 21), date(2026, 3, 4))
QUICK_N_BOOT = 50
DEFAULT_N_BOOT = 1000
BOOT_CHUNK = 100                                  # resamples per sparse product
BOOT_BUDGET = 1.0                                 # recall@1 % in the bootstrap
CI_LEVEL = 0.95
MIN_SEGMENT_POS_DRIVES = 20                       # below this a segment is flagged / not bootstrapped
MODEL_AGE_SMOOTHING = 10.0
RF_MEM_PER_ROW = 500.0    # rf: training design + trees, measured ~+0.2-0.3 GB on 1.1 M rows (with margin)
# Extra memory per training row during a fit (learning_curve.py, measured on the full dev data)
MEM_PER_ROW = {"gb": 700.0, "lr": 1300.0, "rf": RF_MEM_PER_ROW}
BANDS = ("b_0_7", "b_7_30", "b_30_60")
BASELINES = ("R1_regla_backblaze", "R2_pujada_7d", "R3_suma_log1p", "Taxa_model_edat")
MODELS = cv.MODEL_ORDER                           # gb, lr, rf
PROBABILISTIC = {f"{m}_{f}" for m in MODELS for f in ("a", "b1")} | {"Taxa_model_edat"}
# fits.csv always has these columns (tree_* only for rf, NaN otherwise)
FITS_COLS = ["model", "target", "config_id", "params", "reused_from", "n_iter", "converged", "warnings",
             "n_train", "n_train_pos", "n_val", "pi", "fit_s", "predict_s", "train_mean_q", "train_pos_rate",
             "rss_gb_after", "est_mem_gb", "tree_depth_mean", "tree_leaves_mean", "tree_nodes_total"]


def current_rss_gb():
    """Current resident memory (Linux /proc), NaN elsewhere (memory guard disabled)."""
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError, AttributeError):
        return float("nan")


def test_landmark_files(landmarks_dir, dates=None):
    """[(L, path)] of the test landmarks, selected by FILE NAME (gap files never opened)."""
    found = {}
    for name in os.listdir(landmarks_dir):
        if name.startswith("L=") and name.endswith(".parquet"):
            L = date.fromisoformat(name[2:12])
            if TEST_FIRST <= L <= TEST_LAST:
                found[L] = os.path.join(landmarks_dir, name)
    assert len(found) == N_TEST_DATES and all(L.weekday() == 2 for L in found), sorted(found)
    use = sorted(found) if dates is None else sorted(dates)
    assert set(use) <= set(found), use
    return [(L, found[L]) for L in use]


def gap_check(train_dates, test_dates, cutoff):
    """Time separation between training and test; asserts the rules, returns the numbers."""
    last_train, first_test = max(train_dates), min(test_dates)
    out = {"last_train_landmark": str(last_train), "first_test_landmark": str(first_test),
           "train_label_cutoff": str(cutoff),
           "days_last_train_to_first_test": (first_test - last_train).days,
           "days_cutoff_to_first_test": (first_test - cutoff).days,
           "min_gap_days_required": MIN_GAP_DAYS,
           "days_cutoff_to_first_test_without_first_two": (SENSITIVITY_FROM - cutoff).days}
    assert last_train + timedelta(MIN_GAP_DAYS) <= first_test, out
    assert cutoff < first_test, out
    # earliest day any test feature looks at (d30 lag window [L-37, L-30]) is after the label cutoff
    out["earliest_test_feature_day"] = str(first_test - timedelta(37))
    return out


# --- Baselines --------------------------------------------------------------------------------
def rule_scores(data, rows):
    """R1, R2, R3 of baselines.py from the stored design (SMART already sign*log1p, NaN -> 0)."""
    jc = [data.numeric_features.index(f"smart_{i}_raw") for i in cv.ERR]
    jd = [data.numeric_features.index(f"d7_{i}") for i in cv.ERR]
    c = np.nan_to_num(data.X[np.ix_(rows, jc)].astype(np.float64))   # only the needed columns
    d = np.nan_to_num(data.X[np.ix_(rows, jd)].astype(np.float64))
    return {"R1_regla_backblaze": (c > 0).sum(axis=1).astype(np.float64),
            "R2_pujada_7d": (d > 0).sum(axis=1).astype(np.float64),
            "R3_suma_log1p": np.clip(c, 0, None).sum(axis=1)}   # log1p(clip(x, 0)) = clip(log1p x, 0)


def model_age_key(data, rows):
    j = data.numeric_features.index("age_years")
    age = np.floor(np.nan_to_num(data.X[rows, j].astype(np.float64))).astype(np.int64)
    return data.model[rows].astype(np.int64) * 1000 + np.clip(age, 0, 999)


def model_age_rate(data, fit_rows, y_fit, score_rows):
    """Smoothed failure rate per (raw model, age year) fitted on fit_rows (known labels)."""
    k = model_age_key(data, fit_rows)
    g = float(y_fit.mean())
    st = pd.DataFrame({"k": k, "y": y_fit}).groupby("k")["y"].agg(["count", "sum"])
    rate = (st["sum"] + MODEL_AGE_SMOOTHING * g) / (st["count"] + MODEL_AGE_SMOOTHING)
    return pd.Series(model_age_key(data, score_rows)).map(rate).fillna(g).to_numpy(np.float64)


# --- Bootstrap helpers ------------------------------------------------------------------------
def alert_credit(score, group, k):
    """Per-row alert weight in [0, 1] for a budget of k % of each group (top rows by score, ties
    share the remaining alerts): the per-row version of cv_models.budget_metrics."""
    score = np.asarray(score, np.float64)
    group = np.asarray(group)
    order = np.lexsort((-score, group))
    g, s = group[order], score[order]
    bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
    credit = np.zeros(len(score))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ss = s[lo:hi]
        n = hi - lo
        m = max(1, int(np.floor(k / 100.0 * n + 0.5)))
        thr = ss[m - 1]
        neg_s = -ss
        above = int(np.searchsorted(neg_s, -thr, side="left"))
        tied_end = int(np.searchsorted(neg_s, -thr, side="right"))
        c = np.zeros(n)
        c[:above] = 1.0
        c[above:tied_end] = (m - above) / (tied_end - above)
        credit[order[lo:hi]] = c
    return credit


def ap_matrices(score, y, u, nd):
    """Sparse (positive group x drive) counts of positives and of the negatives ranked at or above
    each positive tie group (and below the previous one). With drive weights W:
    TP_j = cumsum(A_pos @ W), FP_j = cumsum(A_neg @ W), AP = sum_j tp_j * TP_j / (TP_j + FP_j) / TP."""
    order = np.argsort(-score, kind="stable")
    s, yy, uu = score[order], y[order], u[order]
    grp = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    pg = np.unique(grp[yy == 1])
    seg = np.searchsorted(pg, grp, side="left")
    keep = seg < len(pg)
    out = []
    for mask in (keep & (yy == 1), keep & (yy == 0)):
        out.append(sparse.csr_matrix((np.ones(int(mask.sum()), np.float32), (seg[mask], uu[mask])),
                                     shape=(len(pg), nd)))
    return out


def ap_weighted(a_pos, a_neg, W):
    """Average precision for every column of drive weights W (nd x B)."""
    tp = np.asarray(a_pos @ W, np.float64)
    tpc = np.cumsum(tp, axis=0)
    fpc = np.cumsum(np.asarray(a_neg @ W, np.float64), axis=0)
    tot = tpc[-1]
    prec = tpc / np.maximum(tpc + fpc, 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (tp * prec).sum(axis=0) / tot, np.nan)


# --- Main -------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("landmarks_dir")
    ap.add_argument("data_dir")
    ap.add_argument("cv_dir", help="directory with best_configs.json of cv_models.py")
    ap.add_argument("out_dir")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--models", default="gb,lr", help="comma list of gb, lr, rf; models of an earlier run in "
                    "the same out dir are kept (their cached predictions are reused, not refitted)")
    ap.add_argument("--n-boot", type=int, default=None, help=f"drive resamples (default {DEFAULT_N_BOOT}, "
                                                             f"{QUICK_N_BOOT} with --quick)")
    ap.add_argument("--max-mem-gb", type=float, default=12.0,
                    help="stop before a fit whose estimated memory exceeds this (Linux only)")
    ap.add_argument("--quick", action="store_true", help="3 development dates, 2 test dates, 50 resamples")
    args = ap.parse_args(argv)
    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    assert set(requested) <= set(MODELS) and requested, requested
    n_boot = args.n_boot or (QUICK_N_BOOT if args.quick else DEFAULT_N_BOOT)

    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=args.jobs)

    out = args.out_dir
    os.makedirs(os.path.join(out, "tmp"), exist_ok=True)
    log = cv.Logger(os.path.join(out, "test_log.txt"))

    with open(os.path.join(args.cv_dir, "best_configs.json"), encoding="utf-8") as fh:
        best = json.load(fh)
    neg_frac, date_step = float(best["neg_drive_frac"]), int(best["date_step"])

    info_path = os.path.join(out, "run_info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
    old = info.get("settings")
    # models of an earlier run in this out dir are kept (evaluated again from their cached fits)
    models = [m for m in MODELS if m in requested or m in (old or {}).get("models", [])]
    missing = [m for m in models if m not in best["choices"]]
    if missing:
        sys.exit(f"{args.cv_dir}/best_configs.json has no choice for {missing}; run cv_models.py --models "
                 f"{','.join(missing)} on that cv dir first")
    # each model only has its own targets (cv.MODEL_FORMULATIONS: rf -> bands only)
    choice = {m: {t: best["choices"][m][t]["one_sd"] for t in cv.model_targets(m)} for m in models}
    settings = {"quick": args.quick, "models": models, "n_boot": n_boot, "neg_drive_frac": neg_frac,
                "date_step": date_step, "train_label_cutoff": str(cv.CUTOFF), "test_label_cutoff": str(DATA_LAST),
                "seed": cv.SEED, "configs": {m: {t: c["config_id"] for t, c in choice[m].items()} for m in models}}
    added = []
    if old is not None and old != settings:
        # allowed: only models added; everything else and the configs of the earlier models identical
        def strip(d):
            return {k: v for k, v in d.items() if k not in ("models", "configs")}
        same_old = all(old.get("configs", {}).get(m) == settings["configs"][m] for m in old.get("models", []))
        if strip(old) != strip(settings) or not same_old:
            sys.exit(f"{out} holds a run with other settings {old}; use another out dir")
        added = [m for m in models if m not in old.get("models", [])]
    info.setdefault("runs", []).append({"start": datetime.now().isoformat(timespec="seconds"),
                                        "argv": sys.argv, "args": vars(args)})
    info.update({"settings": settings, "git": cv._git_info(), "versions": cv._versions(),
                 "machine": {"cpu_count": os.cpu_count(), "ram_gb": cv._ram_gb()},
                 "configs": choice, "cv_selection": best.get("selection"),
                 "sample_rule": cv.SAMPLE_RULE, "inner_validation_rule": cv.INNER_RULE,
                 "bootstrap": {"n_boot": n_boot, "unit": "drive", "paired": True, "ci": "percentile",
                               "level": CI_LEVEL, "seed": f"default_rng([{cv.SEED}, segment, horizon])",
                               "recall": "alert set fixed on the original test rows (top 1 % per date)"}})
    cv._write_json(info_path, info)
    if added:
        log(f"models added to an existing run: {added} (kept, from cached predictions: {old.get('models')})")
    log(f"start: models {models} (requested {requested}), jobs {args.jobs}, quick {args.quick}, n_boot {n_boot}, neg_drive_frac "
        f"{neg_frac}, date_step {date_step}")
    for m in models:
        log(f"configs {m}: " + ", ".join(f"{t} {c['config_id']}" for t, c in choice[m].items()))

    # --- data
    status_dev = cv.load_drive_status(args.data_dir, cv.CUTOFF)
    status_test = cv.load_drive_status(args.data_dir, DATA_LAST)
    assert (status_dev.serial == status_test.serial).all()
    dev_files = cv.dev_landmark_files(args.landmarks_dir, QUICK_DEV_DATES if args.quick else None)
    dev_pos = {L: i for i, (L, _) in enumerate(cv.dev_landmark_files(args.landmarks_dir))}
    test_files = test_landmark_files(args.landmarks_dir, QUICK_TEST_DATES if args.quick else None)
    gap = gap_check([L for L, _ in cv.dev_landmark_files(args.landmarks_dir)],
                    [L for L, _ in test_landmark_files(args.landmarks_dir)], cv.CUTOFF)
    log("time separation: " + json.dumps(gap))
    info["time_separation"] = gap
    entries = ([(L, p, "dev", dev_pos[L]) for L, p in dev_files]
               + [(L, p, "test", cv.N_DEV_DATES + i) for i, (L, p) in enumerate(test_files)])
    data = cv.load_landmark_files(entries, status_dev.index, log)
    is_test = data.day >= cv.day_index(TEST_FIRST)
    dev_rows, test_rows = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    assert data.day[dev_rows].max() <= cv.day_index(cv.DEV_LAST)
    log(f"rows dev {len(dev_rows)}, test {len(test_rows)}, X {data.X.shape} {data.X.nbytes / 2 ** 30:.2f} GB, "
        f"models {len(data.model_names)}, RSS {current_rss_gb():.2f} GB")

    # labels: development strict at CUTOFF (length n, NaN on test), test at DATA_LAST (test rows)
    y_dev, y_test = {}, {}
    for name, (_, a, b) in cv.TARGETS.items():
        y = np.full(len(data.day), np.nan, np.float32)
        y[dev_rows] = cv.strict_interval_labels(data.day[dev_rows], data.drive[dev_rows], a, b, status_dev)
        y_dev[name] = y
        y_test[name] = cv.strict_interval_labels(data.day[test_rows], data.drive[test_rows], a, b, status_test)
    tview = SimpleNamespace(day=data.day[test_rows], stored_labels={t: data.stored_labels[t][test_rows]
                                                                   for t in cv.HORIZONS})
    diffs = cv.label_differences(tview, {f"y_{t}": y_test[f"y_{t}"] for t in cv.HORIZONS}, status_test)
    for t, d in diffs.items():
        log(f"test labels {t}: differ from stored {d['differ']} {d['stored_vs_strict']}")
    counts = {}
    for name in cv.TARGETS:
        counts[name] = {"dev_known": int((~np.isnan(y_dev[name])).sum()), "dev_pos": int(np.nansum(y_dev[name])),
                        "test_known": int((~np.isnan(y_test[name])).sum()), "test_pos": int(np.nansum(y_test[name]))}
        log(f"target {name}: {counts[name]}")
    info.update({"test_label_differences": diffs, "target_counts": counts,
                 "dev_dates": [str(L) for L, _ in dev_files], "test_dates": [str(L) for L, _ in test_files]})
    cv._write_json(info_path, info)
    data.stored_labels = {}   # free memory

    hashes = cv.drive_hashes(status_dev.serial)
    features = cv.feature_columns()
    model_map, levels = cv.frequent_model_map(data, dev_rows)
    log(f"frequent models (development) {len(levels) - 1} + other; test rows on 'other' "
        f"{float((model_map[data.model[test_rows]] == len(levels) - 1).mean()):.4f}")

    # --- fits
    fits_path = os.path.join(out, "fits.csv")
    q_test, pi_of = {}, {}

    def pred_path(m, t, cid):
        return os.path.join(out, "tmp", f"pred_{m}_{t}_{cid}.parquet")

    def recover_from_outputs(m, t, cid):
        """Uncorrected q of an earlier run whose tmp/ prediction is gone: inverts the pi correction
        of the stored corrected probability (test_pred_<m>_<a|b1>.parquet, float32) with the pi of
        fits.csv. The row order is checked against the current test rows. None if not possible."""
        form = cv.TARGETS[t][0]
        fp = os.path.join(out, f"test_pred_{m}_{form}.parquet")
        col = f"p_{t[2:]}" if form == "a" else f"h_{t[2:]}"
        if not (os.path.exists(fp) and os.path.exists(fits_path)):
            return None
        F = pd.read_csv(fits_path)
        F = F[(F.model == m) & (F.target == t) & (F.config_id == cid)]
        if F.empty:
            return None
        tp = pd.read_parquet(fp, columns=["date", "serial_number", col])
        same = (len(tp) == len(test_rows)
                and (tp.serial_number.astype(str).to_numpy() == status_dev.serial[data.drive[test_rows]]).all()
                and ((tp.date - pd.Timestamp(cv.DAY0)).dt.days.to_numpy() == data.day[test_rows]).all())
        if not same:
            return None
        pi = float(F.pi.iloc[-1])
        pc = tp[col].to_numpy(np.float64)
        return pc / (pi + pc - pc * pi), pi

    def append_fit_row(row):
        """Append to fits.csv with the fixed FITS_COLS (an older file with other columns is rewritten)."""
        new = pd.DataFrame([{c: row.get(c, np.nan) for c in FITS_COLS}])
        if os.path.exists(fits_path):
            if list(pd.read_csv(fits_path, nrows=0).columns) != FITS_COLS:
                pd.read_csv(fits_path).reindex(columns=FITS_COLS).to_csv(fits_path, index=False)
            new.to_csv(fits_path, mode="a", header=False, index=False)
        else:
            new.to_csv(fits_path, index=False)

    for m in models:
        y7_fit = None
        for t in cv.model_targets(m):
            cid = choice[m][t]["config_id"]
            path = pred_path(m, t, cid)
            if os.path.exists(path):
                tp = pd.read_parquet(path)
                assert len(tp) == len(test_rows)
                q_test[(m, t)], pi_of[(m, t)] = tp.q.to_numpy(np.float64), float(tp.pi.iloc[0])
                log(f"fit {m} {t} {cid}: cached")
                continue
            rec = recover_from_outputs(m, t, cid)
            if rec is not None:
                q_test[(m, t)], pi_of[(m, t)] = rec
                pd.DataFrame({"q": rec[0], "pi": np.float64(rec[1])}).to_parquet(path)
                log(f"fit {m} {t} {cid}: tmp prediction missing, recovered from test_pred_{m}_* (float32) "
                    "and fits.csv; not refitted")
                continue
            reuse = (t == "b_0_7" and y7_fit is not None and y7_fit[0] == cid
                     and np.array_equal(y_dev["y_7"], y_dev["b_0_7"], equal_nan=True))
            if reuse:
                q, pi, finfo = y7_fit[1], y7_fit[2], {**y7_fit[3], "reused_from": "y_7"}
            else:
                rows, pi = cv.sample_training_rows(y_dev[t], ~is_test, data.drive, data.date_pos, hashes,
                                                   neg_frac, date_step)
                est = current_rss_gb() + MEM_PER_ROW[m] * len(rows) / 2 ** 30
                if np.isfinite(est) and est > args.max_mem_gb:
                    sys.exit(f"fit {m} {t}: estimated {est:.1f} GB > --max-mem-gb {args.max_mem_gb}; raise the "
                             "limit if the machine has the memory")
                Xtr = cv.design_matrix(data, rows, model_map, features)
                ytr = y_dev[t][rows].astype(np.int8)
                val = hashes.inner[data.drive[rows]]
                t0 = time.time()
                model, finfo = cv.fit_model(m, choice[m][t]["params"], Xtr, ytr, val, features,
                                            n_jobs=args.jobs)
                fit_s = time.time() - t0
                del Xtr
                t1 = time.time()
                q = cv.predict_proba_rows(model, data, test_rows, model_map, features)
                pred_s = time.time() - t1
                train_q = float(cv.predict_proba_rows(model, data, rows, model_map, features).mean())
                finfo.update({"n_train": len(rows), "n_train_pos": int(ytr.sum()), "n_val": int(val.sum()),
                              "pi": pi, "fit_s": round(fit_s, 1), "predict_s": round(pred_s, 1),
                              "train_mean_q": train_q, "train_pos_rate": float(ytr.mean()),
                              "rss_gb_after": round(current_rss_gb(), 2), "est_mem_gb": round(est, 2)})
                del model
            pd.DataFrame({"q": q.astype(np.float64), "pi": np.float64(pi)}).to_parquet(path)
            if t == "y_7":
                y7_fit = (cid, q, pi, finfo)
            q_test[(m, t)], pi_of[(m, t)] = q, pi
            # fixed column set (FITS_COLS), so rows appended to fits.csv always match its header
            append_fit_row({"model": m, "target": t, "config_id": cid,
                            "params": json.dumps(choice[m][t]["params"]), "reused_from": "", **finfo})
            yk = y_test[t]
            ok = ~np.isnan(yk)
            p = cv.correct_probability(q, pi)
            ratio = p[ok].mean() / yk[ok].mean() if yk[ok].sum() else np.nan
            log(f"fit {m} {t} {cid}: n_train {finfo['n_train']} (pos {finfo['n_train_pos']}, pi {pi:.4f}) "
                f"fit {finfo['fit_s']}s pred {finfo['predict_s']}s n_iter {finfo['n_iter']}"
                f"{'' if finfo['converged'] else ' NOT CONVERGED'} | train calib "
                f"{finfo['train_mean_q'] / finfo['train_pos_rate']:.2f}, test mean p / observed {ratio:.2f}"
                f"{' (reused y_7 fit)' if reuse else ''} | RSS {current_rss_gb():.2f} GB")

    # --- scores on test (corrected probabilities) and baselines
    scores = {}     # (scorer, target) -> score on every test row
    for m in models:
        p = {t: cv.correct_probability(q_test[(m, t)], pi_of[(m, t)]) for t in cv.model_targets(m)}
        cum = {7: p["b_0_7"]}
        cum[30] = 1 - (1 - p["b_0_7"]) * (1 - p["b_7_30"])
        cum[60] = 1 - (1 - cum[30]) * (1 - p["b_30_60"])
        for h in cv.HORIZONS:
            if "a" in cv.MODEL_FORMULATIONS[m]:
                scores[(f"{m}_a", f"y_{h}")] = p[f"y_{h}"]
            scores[(f"{m}_b1", f"y_{h}")] = cum[h]
        for b in BANDS:
            scores[(f"{m}_b1", b)] = p[b]

    rules_test = rule_scores(data, test_rows)
    rules_dev = rule_scores(data, dev_rows)
    dev_fold = hashes.fold[data.drive[dev_rows]]
    sel_rows = []
    best_base = {}
    for h in cv.HORIZONS:
        t = f"y_{h}"
        yd = y_dev[t][dev_rows]
        okd = ~np.isnan(yd)
        # development scores of the baselines (model-age rate out-of-fold by CV drive fold)
        ma_dev = np.full(len(dev_rows), np.nan)
        for f in range(cv.K_FOLDS):
            fit = okd & (dev_fold != f)
            sc = np.flatnonzero(dev_fold == f)
            ma_dev[sc] = model_age_rate(data, dev_rows[fit], yd[fit].astype(np.float64), dev_rows[sc])
        dev_scores = {**rules_dev, "Taxa_model_edat": ma_dev}
        for name, s in dev_scores.items():
            met = cv.evaluate_scores(yd[okd], s[okd], data.day[dev_rows][okd], budgets=(BOOT_BUDGET,))
            sel_rows.append({"baseline": name, "target": t, "recall@1%": met["recall@1%"],
                             "pr_auc": met["pr_auc"], "roc_auc": met["roc_auc"], "n": int(okd.sum()),
                             "n_pos": int(yd[okd].sum())})
        sdf = pd.DataFrame([r for r in sel_rows if r["target"] == t])
        best_base[t] = {"recall@1%": sdf.loc[sdf["recall@1%"].idxmax(), "baseline"],
                        "pr_auc": sdf.loc[sdf["pr_auc"].idxmax(), "baseline"]}
        log(f"best baseline on development {t}: {best_base[t]}")
        for name, s in rules_test.items():
            scores[(name, t)] = s
        fit = dev_rows[okd]
        scores[("Taxa_model_edat", t)] = model_age_rate(data, fit, y_dev[t][fit].astype(np.float64), test_rows)
    pd.DataFrame(sel_rows).to_csv(os.path.join(out, "baselines_dev_selection.csv"), index=False)
    info["best_baseline_dev"] = best_base
    cv._write_json(info_path, info)

    # --- segments
    tday = data.day[test_rows]
    tdrive = data.drive[test_rows]
    in_dev = np.zeros(len(status_dev.serial), bool)
    in_dev[data.drive[dev_rows]] = True
    segments = {"all": np.ones(len(test_rows), bool), "new_drives": ~in_dev[tdrive],
                f"from_{SENSITIVITY_FROM}": tday >= cv.day_index(SENSITIVITY_FROM)}
    seg_info = {}
    for sname, smask in segments.items():
        seg_info[sname] = {"rows": int(smask.sum()), "drives": int(len(np.unique(tdrive[smask])))}
        for h in cv.HORIZONS:
            y = y_test[f"y_{h}"]
            k = smask & ~np.isnan(y)
            seg_info[sname][f"y_{h}"] = {"known": int(k.sum()), "pos": int(np.nansum(y[k])),
                                         "pos_drives": int(len(np.unique(tdrive[k & (y == 1)])))}
        log(f"segment {sname}: {seg_info[sname]}")
    info["segments"] = seg_info
    cv._write_json(info_path, info)

    # --- point metrics (all segments) and per date
    met_rows, date_rows = [], []
    for (scorer, t), s in scores.items():
        y = y_test[t]
        for sname, smask in segments.items():
            k = smask & ~np.isnan(y)
            n_pos = int(y[k].sum())
            if n_pos == 0:
                continue
            met = cv.evaluate_scores(y[k], s[k], tday[k])
            if scorer not in PROBABILISTIC:
                for c in ("log_loss", "mean_pred", "calib_ratio"):
                    met[c] = np.nan
            met_rows.append({"segment": sname, "scorer": scorer, "formulation": scorer.split("_")[-1]
                             if scorer[:2] in MODELS else "baseline", "target": t,
                             "n_eval": int(k.sum()), "n_pos": n_pos, "n_drives": int(len(np.unique(tdrive[k]))),
                             "n_pos_drives": int(len(np.unique(tdrive[k & (y == 1)]))),
                             "n_dates": int(len(np.unique(tday[k]))),
                             "flag_few_positives": int(len(np.unique(tdrive[k & (y == 1)]))) < MIN_SEGMENT_POS_DRIVES,
                             **met})
        k = ~np.isnan(y)
        for d in np.unique(tday[k]):
            kd = k & (tday == d)
            if y[kd].sum() == 0:
                continue
            met = cv.evaluate_scores(y[kd], s[kd], tday[kd], budgets=(0.1, 1.0))
            date_rows.append({"date": str(cv.DAY0 + timedelta(int(d))), "scorer": scorer, "target": t,
                              "n_eval": int(kd.sum()), "n_pos": int(y[kd].sum()), "recall@0.1%": met["recall@0.1%"],
                              "recall@1%": met["recall@1%"], "pr_auc": met["pr_auc"], "roc_auc": met["roc_auc"],
                              "calib_ratio": met["calib_ratio"] if scorer in PROBABILISTIC else np.nan})
    M = pd.DataFrame(met_rows)
    M.to_csv(os.path.join(out, "test_metrics.csv"), index=False)
    pd.DataFrame(date_rows).to_csv(os.path.join(out, "test_metrics_by_date.csv"), index=False)
    for t in [f"y_{h}" for h in cv.HORIZONS]:
        part = M[(M.segment == "all") & (M.target == t)].sort_values("recall@1%", ascending=False)
        log(f"test {t} (all):\n" + part[["scorer", "recall@0.1%", "recall@1%", "pr_auc", "roc_auc",
                                         "calib_ratio"]].to_string(index=False))

    # --- E4 on test
    e4 = []
    for m in models:
        for form in cv.MODEL_FORMULATIONS[m]:
            c7, c30, c60 = (scores[(f"{m}_{form}", f"y_{h}")] for h in cv.HORIZONS)
            dec = (c7 > c30) | (c30 > c60)
            by_drive = pd.Series(dec).groupby(tdrive).any()
            e4.append({"model": m, "formulation": form, "rows": len(dec), "share_rows_decreasing": float(dec.mean()),
                       "drives": int(len(by_drive)), "share_drives_decreasing": float(by_drive.mean())})
            log(f"E4 test {m} {form}: rows decreasing {dec.mean():.4f}, drives {by_drive.mean():.4f}")
    pd.DataFrame(e4).to_csv(os.path.join(out, "e4_test.csv"), index=False)

    # --- predictions (not committed)
    base = {"date": pd.to_datetime(cv.DAY0) + pd.to_timedelta(tday.astype(np.int64), unit="D"),
            "serial_number": status_dev.serial[tdrive], "new_drive": segments["new_drives"]}
    ylab = {f"y_{h}": y_test[f"y_{h}"] for h in cv.HORIZONS}
    for m in models:
        if "a" in cv.MODEL_FORMULATIONS[m]:
            pd.DataFrame({**base, **ylab, **{f"p_{h}": scores[(f"{m}_a", f"y_{h}")].astype(np.float32)
                                             for h in cv.HORIZONS}}).to_parquet(
                os.path.join(out, f"test_pred_{m}_a.parquet"), compression="zstd", index=False)
        pd.DataFrame({**base, **ylab, **{b: y_test[b] for b in BANDS},
                      **{f"h_{b[2:]}": scores[(f"{m}_b1", b)].astype(np.float32) for b in BANDS},
                      **{f"cum_{h}": scores[(f"{m}_b1", f"y_{h}")].astype(np.float32) for h in cv.HORIZONS}}
                     ).to_parquet(os.path.join(out, f"test_pred_{m}_b1.parquet"), compression="zstd", index=False)
    pd.DataFrame({**base, **ylab, **{f"{n}": s.astype(np.float32) for n, s in rules_test.items()},
                  **{f"Taxa_model_edat_{h}": scores[("Taxa_model_edat", f"y_{h}")].astype(np.float32)
                     for h in cv.HORIZONS}}).to_parquet(os.path.join(out, "test_baselines.parquet"),
                                                        compression="zstd", index=False)
    log("wrote test_pred_*.parquet and test_baselines.parquet")

    # --- drive bootstrap
    scorers = [f"{m}_{f}" for m in models for f in cv.MODEL_FORMULATIONS[m]] + list(BASELINES)
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    ci_rows = []
    for si, (sname, smask) in enumerate(segments.items()):
        for hi, h in enumerate(cv.HORIZONS):
            t = f"y_{h}"
            y = y_test[t]
            k = np.flatnonzero(smask & ~np.isnan(y))
            yk = y[k].astype(np.float64)
            drives_k, u = np.unique(tdrive[k], return_inverse=True)
            nd = len(drives_k)
            n_pos_drives = int(len(np.unique(u[yk == 1])))
            if n_pos_drives < MIN_SEGMENT_POS_DRIVES:
                log(f"bootstrap {sname} {t}: only {n_pos_drives} positive drives, skipped")
                continue
            path = os.path.join(out, "tmp", f"boot_{sname}_{t}.parquet")
            cached = pd.read_parquet(path) if os.path.exists(path) else None
            todo = [sc for sc in scorers if cached is None or f"{sc}|pr_auc" not in cached.columns]
            if not todo:
                reps = cached
                log(f"bootstrap {sname} {t}: cached")
            else:
                # The drive weights W depend only on the seed, n_boot and the drives of the segment, so
                # scorers added later (e.g. rf) get exactly the same resamples: the pairing is kept.
                t0 = time.time()
                mats, rec_num = {}, {}
                npos_d = np.bincount(u, weights=yk, minlength=nd)
                for sc in todo:
                    s = scores[(sc, t)][k]
                    assert np.isfinite(s).all(), sc
                    mats[sc] = ap_matrices(s, yk, u, nd)
                    cr = alert_credit(s, tday[k], BOOT_BUDGET)
                    rec_num[sc] = np.bincount(u, weights=yk * cr, minlength=nd)
                    # exactness checks against the point metrics on the original rows
                    ones = np.ones((nd, 1), np.float32)
                    ap1 = float(ap_weighted(*mats[sc], ones)[0])
                    pt = M[(M.segment == sname) & (M.scorer == sc) & (M.target == t)].iloc[0]
                    assert np.isclose(ap1, pt.pr_auc, rtol=1e-6, atol=1e-9), (sc, ap1, pt.pr_auc)
                    assert np.isclose(rec_num[sc].sum() / npos_d.sum(), pt["recall@1%"], rtol=1e-9), sc
                rng = np.random.default_rng([cv.SEED, si, hi])
                res = {f"{sc}|{mt}": [] for sc in todo for mt in ("pr_auc", "recall@1%")}
                for b0 in range(0, n_boot, BOOT_CHUNK):
                    nb = min(BOOT_CHUNK, n_boot - b0)
                    W = np.empty((nd, nb), np.float32)
                    for j in range(nb):
                        W[:, j] = np.bincount(rng.integers(0, nd, nd), minlength=nd)
                    den = npos_d @ W
                    for sc in todo:
                        res[f"{sc}|pr_auc"].append(ap_weighted(*mats[sc], W))
                        res[f"{sc}|recall@1%"].append((rec_num[sc] @ W) / den)
                reps = pd.DataFrame({c: np.concatenate(v) for c, v in res.items()})
                if cached is not None:
                    assert len(cached) == len(reps), (len(cached), len(reps))
                    reps = pd.concat([cached, reps], axis=1)
                reps.to_parquet(path)
                del mats
                log(f"bootstrap {sname} {t}: {n_boot} resamples of {nd} drives ({n_pos_drives} positive) "
                    f"for {todo}{' (added to the cached replicates)' if cached is not None else ''} "
                    f"in {time.time() - t0:.0f}s, RSS {current_rss_gb():.2f} GB")
            pt = M[(M.segment == sname) & (M.target == t)].set_index("scorer")
            comps = {sc: (sc, None) for sc in scorers}
            # only comparisons whose two scorers exist (rf has no formulation a)
            for m in models:
                for f in cv.MODEL_FORMULATIONS[m]:
                    if m == "gb":
                        for other in ("lr", "rf"):
                            if f"{other}_{f}" in scorers:
                                comps[f"gb_{f}-{other}_{f}"] = ("gb_" + f, f"{other}_{f}")
                    comps[f"{m}_{f}-best_baseline"] = (f"{m}_{f}", "BEST")
                if f"{m}_a" in scorers:
                    comps[f"{m}_b1-{m}_a"] = (f"{m}_b1", f"{m}_a")
            for mt in ("pr_auc", "recall@1%"):
                bb = best_base[t][mt]
                for name, (s1, s2) in comps.items():
                    s2 = bb if s2 == "BEST" else s2
                    r = reps[f"{s1}|{mt}"].to_numpy() - (reps[f"{s2}|{mt}"].to_numpy() if s2 else 0.0)
                    est = pt.loc[s1, mt] - (pt.loc[s2, mt] if s2 else 0.0)
                    ci_rows.append({"segment": sname, "target": t, "metric": mt,
                                    "kind": "diff" if s2 else "scorer", "name": name,
                                    "vs": s2 or "", "estimate": est,
                                    "ci_low": float(np.nanquantile(r, lo_q)), "ci_high": float(np.nanquantile(r, hi_q)),
                                    "boot_mean": float(np.nanmean(r)), "boot_sd": float(np.nanstd(r, ddof=1)),
                                    "share_le_0": float(np.mean(r <= 0)) if s2 else np.nan,
                                    "n_boot": int(np.isfinite(r).sum()), "n_drives": nd,
                                    "n_pos_drives": n_pos_drives})
            C = pd.DataFrame([r for r in ci_rows if r["segment"] == sname and r["target"] == t
                              and r["kind"] == "diff"])
            log(f"bootstrap {sname} {t} differences:\n" + C[["metric", "name", "vs", "estimate", "ci_low",
                                                             "ci_high"]].to_string(index=False))
    pd.DataFrame(ci_rows).to_csv(os.path.join(out, "test_bootstrap_ci.csv"), index=False)

    info["runs"][-1]["end"] = datetime.now().isoformat(timespec="seconds")
    info["runs"][-1]["peak_rss_gb"] = cv._peak_rss_gb()
    info["e4_test"] = e4
    cv._write_json(info_path, info)
    log(f"done, peak RSS {cv._peak_rss_gb()} GB")


if __name__ == "__main__":
    main()
