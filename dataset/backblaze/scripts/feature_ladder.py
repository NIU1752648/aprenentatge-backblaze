"""Feature ladder (E1) and clean drives (E2) on the development period, out of fold.

Question (blocs/05_experiment_central.md): how much of what the model does is Backblaze's own
failure rule (error counters SMART 5/187/188/197/198) and how much is genuine anticipation?
The same models are refitted with cumulative feature groups and compared step by step.

What it does
------------
1. Steps (cumulative groups of FEATURE_GROUPS in cv_models.py; the chain is the first five):
     G0                  manufacturer, model, capacity_tb, age_years
     G0_G1               + other SMART (1, 7, 10, 12, 183, 184, 189, 190, 192, 193, 194, 199, 240,
                           241, 242) and d30_241, d30_242 (30-day change of LBAs written / read)
     G0_G1_GO            + operational signal (absent_30, days_since_return, days_since_first,
                           seen_at_start, days_since_seen) = "everything except G2 + G3"
     G0_G1_GO_G2         + level of the five error counters (the Backblaze rule)
     G0_G1_GO_G2_G3      + 1 / 7 / 30-day changes of the counters (= all features, as in the CV)
     G2_G3               (extra, not in the chain) only the counters: the rule learnt by the model
   SMART 9 (power-on hours) is not a feature: it enters only through age_years (G0).
2. Models: gradient boosting (gb) and L2 logistic regression (lr) with the one-SD configurations
   of <cv dir>/best_configs.json for the bands, the same for every step. LIMITATION: the
   hyperparameters were chosen with all features and are not searched again per step (smaller
   feature sets might prefer other settings; the CV grid moved recall@1 % by only 1-1.8 points).
3. Formulation b1: bands b_0_7, b_7_30, b_30_60 (discrete-time hazard), cumulative probability
   cum_7 = h_0_7, cum_30 = 1 - (1 - h_0_7)(1 - h_7_30), cum_60 = 1 - (1 - cum_30)(1 - h_30_60).
   Evaluated on y_7, y_30, y_60 (cum_t) and on every band (h on the band labels).
4. Validation identical to the final stage of cv_models.py: only the 40 development landmarks
   (test is never read), strict labels with CUTOFF 2025-11-16 (unknown -> NaN, excluded), K = 3
   drive folds by hash, frequent-model levels per training fold, training sample = all positives +
   the 15 % negative drive sample with all their dates, probabilities corrected with pi, GB early
   stopping on the inner-validation drives. All held-out rows are scored (out-of-fold, OOF).
   With all features (G0_G1_GO_G2_G3) the per-fold metrics are compared with out/cv/cv_folds.csv
   (stage "final") and the differences are logged / saved in run_info.json.
5. Metrics (evaluate_scores of cv_models.py): recall@0.1 %, recall@1 %, precision@1 %, PR-AUC,
   ROC-AUC, calib_ratio (mean corrected p / observed rate) per step, model, target and fold, on
   the held-out fold; mean +- sd over folds; gain of each step over the previous one (mean +- sd
   of the paired per-fold differences). Reference scorers on the same rows: failure rate per
   (model, age year) fitted out of fold (Taxa_model_edat, as in test_eval.py), R1 (number of
   counters > 0, Backblaze rule) and R2 (number of counters that rose in 7 days).
6. Paired drive bootstrap (test_eval.py helpers) on the pooled OOF predictions: B resamples of the
   drives with a known label, the same resample for every scorer of a (segment, target);
   95 % percentile CI of the contrasts: each chain step - previous step, G0 - Taxa_model_edat,
   all - G0_G1_GO (what G2 + G3 add), all - G2_G3 (what the rest adds to the counters),
   G2_G3 - R2. recall@1 % keeps the alert set chosen on the original rows (top 1 % of each date,
   ties share credit). Pooled OOF ranks rows of the three fold models together on each date.
7. E2 (same OOF predictions):
     - segment "clean_L": rows with no error counter > 0 at the landmark (missing counts as 0, as
       R1; ~2/3 of the rows miss at least one counter, e.g. 187/188 are not reported by some
       manufacturers, so the models can still use missingness here); metrics
       with the alert budget taken within these rows (1 % of the clean rows of each date),
       per fold and pooled, bootstrapped like "all". The rule can say nothing here; beating
       Taxa_model_edat means anticipation.
     - clean failures (ladder_e2.csv): with the operational budget (1 % of ALL rows of each
       date), the share of positives detected among (i) positives clean at L and (ii) positives
       whose drive has all counters at 0 on the failure day (err_at_fail == 0 in
       failure_history.parquet, only with --failure-history).

Resume: every fit's held-out predictions go to tmp/q_*.parquet, every (segment, target) metric
block and bootstrap to tmp/ as soon as computed; a restart skips them. --models gb then --models lr
on the same out dir works (summaries cover what is done). A restart with other settings is refused.

Outputs in <out dir> (meant to be committed: CSV / JSON / log; git-ignored: the parquet files)
  ladder_folds.csv      per segment, scorer, target, fold: metrics (+ n_eval, n_pos)
  ladder_summary.csv    mean / sd over folds and gain over the previous chain step
  ladder_pooled.csv     pooled OOF point metrics (the bootstrap's point estimates)
  ladder_contrasts.csv  contrasts: per-fold mean / sd of the difference and pooled bootstrap CI
  ladder_e2.csv         recall of clean failures with the global budget
  fits.csv, run_info.json, ladder_log.txt
  oof_base.parquet      date, serial_number, fold, clean_L, labels of every development row
  oof_<model>.parquet   corrected band probabilities h_<band>__<step> (cum_t follows from them)
  tmp/*                 resume cache (can be deleted after the run)

Usage (from dataset/backblaze/):
  uv run python -I scripts/feature_ladder.py <landmarks dir> <data dir> <cv dir> <out dir>
        [--failure-history out/failure_history.parquet] [--jobs N] [--models gb,lr]
        [--steps all] [--n-boot 1000] [--boot-segments all,clean_L] [--max-mem-gb 12] [--quick]
Homelab command:
  uv run python -I scripts/feature_ladder.py out/landmarks data out/cv out/ladder \
        --failure-history out/failure_history.parquet --jobs 4
Smoke test (3 development dates, 50 resamples; use another out dir):
  uv run python -I scripts/feature_ladder.py out/landmarks data out/cv out/ladder_quick \
        --failure-history out/failure_history.parquet --quick
Expected on the homelab (4 threads, 15 GB), from out/cv/cv_log.txt (final stage, all features,
~1.1-1.3 M training rows: GB ~60-90 s per fit including scoring 4.3 M held-out rows, LR ~30 s):
loading ~3-5 min; 108 fits (2 models x 6 steps x 3 folds x 3 bands): GB ~54 x 70 s ~ 1 h, LR
~54 x 30 s ~ 30 min (smaller steps are faster); per-fold metrics ~15 min; pooled metrics and
bootstrap B = 1000 (2 segments x 5 targets x 15 scorers, ~12 M rows each, threads over scorers)
~5-10 min per block ~ 1-1.5 h. Total ~3-3.5 h (--boot-segments all or --n-boot 500 halve the
bootstrap). Quick run on a laptop (3 dates, ~1 M rows): 8 min of fits + 3 min of metrics.
Memory: features 2.3 GB + one fit (logistic ~1.3 kB per training row ~ 1.7 GB) ~ peak 5-6 GB
while fitting (as the CV); afterwards the features are freed; OOF band probabilities (36 x 12.8 M
float32 ~ 1.8 GB) + bootstrap matrices (15 scorers x ~12 M non-zeros ~ 1.5 GB) + per-thread
temporaries (~0.5 GB each) ~ peak 6-7 GB. --max-mem-gb stops before a fit whose estimate exceeds
the limit (Linux only, as test_eval.py); --jobs also sets the metric threads.
"""
import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd


def load_module(path, name):
    """Import a module from an explicit file path (sys.path does not hold the script dir under -I)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


# test_eval.py loads cv_models.py itself; reuse that instance (one copy of every helper)
te = load_module(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_eval.py"), "test_eval")
cv = te.cv

# --- Fixed design -----------------------------------------------------------------------------
STEPS = {
    "G0": ("G0",),
    "G0_G1": ("G0", "G1"),
    "G0_G1_GO": ("G0", "G1", "GO"),
    "G0_G1_GO_G2": ("G0", "G1", "GO", "G2"),
    "G0_G1_GO_G2_G3": ("G0", "G1", "GO", "G2", "G3"),
    "G2_G3": ("G2", "G3"),
}
CHAIN = ["G0", "G0_G1", "G0_G1_GO", "G0_G1_GO_G2", "G0_G1_GO_G2_G3"]
ALL_STEP = CHAIN[-1]
assert STEPS[ALL_STEP] == cv.GROUP_ORDER
BANDS = te.BANDS
HORIZON_TARGETS = [f"y_{h}" for h in cv.HORIZONS]
EVAL_TARGETS = HORIZON_TARGETS + list(BANDS)
BOOT_TARGETS = ["y_7", "y_30", "y_60", "b_7_30", "b_30_60"]   # b_0_7 has the labels of y_7
SEGMENTS = ("all", "clean_L")
REFERENCES = ("Taxa_model_edat", "R1_regla_backblaze", "R2_pujada_7d")
PROBABILISTIC_REFS = {"Taxa_model_edat"}
POINT_BUDGETS = (0.1, 1.0)
METRICS = ["recall@0.1%", "recall@1%", "precision@1%", "pr_auc", "roc_auc", "calib_ratio",
           "mean_pred", "obs_rate"]
BOOT_METRICS = ("recall@1%", "pr_auc")
QUICK_N_BOOT = 50
DEFAULT_N_BOOT = 1000
# Seconds per fit incl. scoring the held-out fold, final stage of out/cv/cv_log.txt (homelab, 4 threads)
EST_SECONDS = {"gb": 70.0, "lr": 30.0}


def contrasts(models):
    """[(name, scorer_a, scorer_b)]: estimate = metric(a) - metric(b)."""
    out = []
    for m in models:
        for prev, cur in zip(CHAIN[:-1], CHAIN[1:]):
            out.append((f"{m}:{cur}-{prev}", f"{m}:{cur}", f"{m}:{prev}"))
        out += [(f"{m}:G0-Taxa_model_edat", f"{m}:G0", "Taxa_model_edat"),
                (f"{m}:{ALL_STEP}-G0_G1_GO", f"{m}:{ALL_STEP}", f"{m}:G0_G1_GO"),
                (f"{m}:{ALL_STEP}-G2_G3", f"{m}:{ALL_STEP}", f"{m}:G2_G3"),
                (f"{m}:G2_G3-R2_pujada_7d", f"{m}:G2_G3", "R2_pujada_7d")]
    return out


def previous_step(step):
    return CHAIN[CHAIN.index(step) - 1] if step in CHAIN and step != CHAIN[0] else None


def cumulative(h, target):
    """Score of a target from the band probabilities h = {band: array}."""
    if target in BANDS:
        return h[target]
    c = h["b_0_7"].astype(np.float64)
    if target == "y_7":
        return c
    c = 1 - (1 - c) * (1 - h["b_7_30"])
    if target == "y_30":
        return c
    return 1 - (1 - c) * (1 - h["b_30_60"])


def point_metrics(y, s, day, probabilistic):
    """METRICS of scores s for labels y (0/1) with alert budgets per date (day).

    Recall / precision come from cv.budget_metrics. PR-AUC and ROC-AUC are computed from ONE
    descending sort with tie groups, which gives exactly sklearn's average_precision_score
    (sum over thresholds of (R_n - R_n-1) * P_n) and roc_auc_score (trapezoid over thresholds) at
    ~1/4 of the cost of cv.evaluate_scores (checked against it once per run: check_point_metrics).
    """
    y = np.asarray(y, np.float64)
    s = np.asarray(s, np.float64)
    bm = cv.budget_metrics(y, s, day, POINT_BUDGETS)
    out = {"recall@0.1%": bm[0.1]["recall"], "recall@1%": bm[1.0]["recall"], "precision@1%": bm[1.0]["precision"]}
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    last = np.r_[ss[1:] != ss[:-1], True]       # last row of every tie group
    tp = np.cumsum(yy)[last]
    fp = np.cumsum(1.0 - yy)[last]
    P, N = tp[-1], fp[-1]
    if P > 0 and N > 0:
        out["pr_auc"] = float(np.sum(np.diff(np.r_[0.0, tp]) * (tp / (tp + fp))) / P)
        tpr, fpr = np.r_[0.0, tp / P], np.r_[0.0, fp / N]
        out["roc_auc"] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    else:
        out["pr_auc"] = out["roc_auc"] = np.nan
    out["obs_rate"] = float(y.mean())
    out["mean_pred"] = float(s.mean()) if probabilistic else np.nan
    out["calib_ratio"] = out["mean_pred"] / out["obs_rate"] if probabilistic and out["obs_rate"] > 0 else np.nan
    return {c: out[c] for c in METRICS}


def check_point_metrics(y, s, day):
    """Assert point_metrics == cv.evaluate_scores on one real block."""
    a = point_metrics(y, s, day, True)
    b = cv.evaluate_scores(y, s, day, budgets=POINT_BUDGETS)
    for c in METRICS:
        assert np.isclose(a[c], b[c], rtol=1e-6, atol=1e-12, equal_nan=True), (c, a[c], b[c])
    return {c: (a[c], b[c]) for c in ("pr_auc", "roc_auc", "recall@1%")}


def read_cached(path, scorers):
    """Cached CSV / parquet if it was computed for exactly these scorers, else None."""
    meta = path + ".scorers.json"
    if not (os.path.exists(path) and os.path.exists(meta)):
        return None
    with open(meta, encoding="utf-8") as fh:
        if json.load(fh) != list(scorers):
            return None
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


def write_cached(path, df, scorers):
    (df.to_csv(path, index=False) if path.endswith(".csv") else df.to_parquet(path))
    cv._write_json(path + ".scorers.json", list(scorers))


# --- Main -------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("landmarks_dir")
    ap.add_argument("data_dir")
    ap.add_argument("cv_dir", help="directory with best_configs.json (and cv_folds.csv) of cv_models.py")
    ap.add_argument("out_dir")
    ap.add_argument("--failure-history", default=None,
                    help="failure_history.parquet of daily_stats.py (clean failures: err_at_fail == 0)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--models", default="gb,lr")
    ap.add_argument("--steps", default="all", help=f"comma list of {list(STEPS)} or 'all'")
    ap.add_argument("--n-boot", type=int, default=None,
                    help=f"drive resamples (default {DEFAULT_N_BOOT}, {QUICK_N_BOOT} with --quick; 0 = none)")
    ap.add_argument("--boot-segments", default="all,clean_L", help="segments to bootstrap")
    ap.add_argument("--max-mem-gb", type=float, default=12.0,
                    help="stop before a fit whose estimated memory exceeds this (Linux only)")
    ap.add_argument("--quick", action="store_true", help="3 development dates, 50 resamples (smoke test)")
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    assert models and set(models) <= {"gb", "lr"}, models
    steps = list(STEPS) if args.steps == "all" else [s.strip() for s in args.steps.split(",") if s.strip()]
    assert steps and set(steps) <= set(STEPS), steps
    steps = [s for s in STEPS if s in steps]
    n_boot = args.n_boot if args.n_boot is not None else (QUICK_N_BOOT if args.quick else DEFAULT_N_BOOT)
    boot_segments = [s.strip() for s in args.boot_segments.split(",") if s.strip()]
    assert set(boot_segments) <= set(SEGMENTS), boot_segments

    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=args.jobs)

    out = args.out_dir
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    log = cv.Logger(os.path.join(out, "ladder_log.txt"))

    with open(os.path.join(args.cv_dir, "best_configs.json"), encoding="utf-8") as fh:
        best = json.load(fh)
    choice = {m: {b: best["choices"][m][b]["one_sd"] for b in BANDS} for m in best["choices"]}
    neg_frac, date_step = float(best["neg_drive_frac"]), int(best["date_step"])

    info_path = os.path.join(out, "run_info.json")
    # models / steps are not settings: --models gb then --models lr can share an out dir
    settings = {"quick": args.quick, "n_boot": n_boot, "neg_drive_frac": neg_frac, "date_step": date_step,
                "cutoff": str(cv.CUTOFF), "k_folds": cv.K_FOLDS, "fold_rule": cv.FOLD_RULE, "seed": cv.SEED,
                "steps": {s: list(g) for s, g in STEPS.items()},
                "configs": {m: {b: c["config_id"] for b, c in ch.items()} for m, ch in choice.items()},
                "failure_history": bool(args.failure_history)}
    info = {}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
        if info.get("settings") != settings:
            sys.exit(f"{out} holds a run with other settings {info.get('settings')}; use another out dir")
    info.setdefault("runs", []).append({"start": datetime.now().isoformat(timespec="seconds"),
                                        "argv": sys.argv, "args": vars(args)})
    info.update({
        "settings": settings, "git": cv._git_info(), "versions": cv._versions(),
        "machine": {"cpu_count": os.cpu_count(), "ram_gb": cv._ram_gb()},
        "feature_groups": cv.FEATURE_GROUPS,
        "step_features": {s: cv.feature_columns(g) for s, g in STEPS.items()},
        "configs": {m: choice[m] for m in models}, "cv_selection": best.get("selection"),
        "hyperparameters_note": "one-SD configs of the CV (all features), not re-tuned per step",
        "sample_rule": cv.SAMPLE_RULE, "inner_validation_rule": cv.INNER_RULE,
        "contrasts": [c[0] for c in contrasts(models)],
        "bootstrap": {"n_boot": n_boot, "unit": "drive", "paired": True, "ci": "percentile",
                      "level": te.CI_LEVEL, "seed": f"default_rng([{cv.SEED}, segment index, target index])",
                      "segments": boot_segments, "targets": BOOT_TARGETS,
                      "recall": "alert set fixed on the original OOF rows (top 1 % per date)"},
    })
    cv._write_json(info_path, info)
    log(f"start: models {models}, steps {steps}, jobs {args.jobs}, quick {args.quick}, n_boot {n_boot}, "
        f"neg_drive_frac {neg_frac}, date_step {date_step}, cutoff {cv.CUTOFF}")
    for m in models:
        log(f"configs {m}: " + ", ".join(f"{b} {c['config_id']}" for b, c in choice[m].items()))
    for s in steps:
        log(f"step {s}: {len(cv.feature_columns(STEPS[s]))} features {cv.feature_columns(STEPS[s])}")

    # --- data (development only)
    status = cv.load_drive_status(args.data_dir, cv.CUTOFF)
    data = cv.load_dev_landmarks(args.landmarks_dir, status.index, cv.QUICK_DATES if args.quick else None, log)
    assert data.day.max() <= cv.day_index(cv.DEV_LAST) and data.day.min() >= cv.day_index(cv.DEV_FIRST)
    n = len(data.day)
    log(f"dev rows {n}, dates {len(data.dates)} ({data.dates[0]} .. {data.dates[-1]}), "
        f"X {data.X.shape} {data.X.nbytes / 2 ** 30:.2f} GB, RSS {te.current_rss_gb():.2f} GB")
    labels = cv.strict_labels(data, status)
    same_as_y7 = bool(np.array_equal(labels["y_7"], labels["b_0_7"], equal_nan=True))
    log(f"b_0_7 labels identical to y_7: {same_as_y7}")
    counts = {t: {"known": int((~np.isnan(y)).sum()), "pos": int(np.nansum(y))} for t, y in labels.items()}
    for t, c in counts.items():
        log(f"target {t}: {c}")
    hashes = cv.drive_hashes(status.serial)
    fold = hashes.fold[data.drive]
    data.stored_labels = {}

    # --- reference scorers and E2 masks (need the features: before they are freed)
    rules = te.rule_scores(data, np.arange(n))
    ref = {(r, t): rules[r] for r in ("R1_regla_backblaze", "R2_pujada_7d") for t in EVAL_TARGETS}
    for t in EVAL_TARGETS:
        y = labels[t]
        ma = np.full(n, np.nan)
        for f in range(cv.K_FOLDS):
            fit = np.flatnonzero((fold != f) & ~np.isnan(y))
            sc = np.flatnonzero(fold == f)
            ma[sc] = te.model_age_rate(data, fit, y[fit].astype(np.float64), sc)
        ref[("Taxa_model_edat", t)] = ma
    jc = [data.numeric_features.index(f"smart_{i}_raw") for i in cv.ERR]
    any_nan = np.isnan(data.X[:, jc]).any(axis=1)
    clean_L = rules["R1_regla_backblaze"] == 0
    log(f"clean at L (no counter > 0; missing counted as 0): {clean_L.mean():.4f} of rows; rows with a "
        f"missing counter {any_nan.mean():.4f}")
    clean_fail = None
    if args.failure_history:
        fh = pd.read_parquet(args.failure_history, columns=["serial_number", "err_at_fail"])
        idx = status.index.get_indexer(fh.serial_number.astype(str))
        assert (idx >= 0).all()
        clean_fail_drive = np.zeros(len(status.serial), bool)
        clean_fail_drive[idx] = (fh.err_at_fail == 0).to_numpy()
        clean_fail = clean_fail_drive[data.drive]
        log(f"failure_history: {len(fh)} failing drives, clean on the failure day {int(clean_fail_drive.sum())}, "
            f"err_at_fail missing {int(fh.err_at_fail.isna().sum())} (treated as not clean)")
    seg_mask = {"all": np.ones(n, bool), "clean_L": clean_L}
    e2_counts = {}
    for t in EVAL_TARGETS:
        y = labels[t]
        pos = y == 1
        e2_counts[t] = {"pos": int(pos.sum()), "pos_clean_L": int((pos & clean_L).sum()),
                        "pos_clean_fail": int((pos & clean_fail).sum()) if clean_fail is not None else None,
                        "rows_clean_L_known": int((clean_L & ~np.isnan(y)).sum())}
        log(f"E2 {t}: {e2_counts[t]}")
    info.update({"rows": n, "dates": [str(L) for L in data.dates], "target_counts": counts,
                 "clean_L_share": float(clean_L.mean()), "e2_counts": e2_counts,
                 "fold_sizes": {int(k): int((fold == k).sum()) for k in range(cv.K_FOLDS)}})
    cv._write_json(info_path, info)

    # --- fits
    fits_path = os.path.join(out, "fits.csv")
    fit_cols = ["model", "step", "band", "fold", "config_id", "params", "n_features", "n_train", "n_train_pos",
                "n_val", "pi", "fit_s", "predict_s", "n_iter", "converged", "warnings", "train_mean_q",
                "train_pos_rate", "heldout_recall@1%", "heldout_pr_auc", "heldout_calib", "est_mem_gb",
                "rss_gb_after"]

    def q_path(m, s, b, f):
        return os.path.join(tmp, f"q_{m}_{s}_{b}_f{f}.parquet")

    todo = [(m, s, f, b) for m in models for s in steps for f in range(cv.K_FOLDS) for b in BANDS
            if not os.path.exists(q_path(m, s, b, f))]
    est = sum(EST_SECONDS[m] for m, *_ in todo) * 4 / max(1, min(args.jobs, 4))
    log(f"fits: {len(models) * len(steps) * cv.K_FOLDS * len(BANDS)} total, {len(todo)} to do; estimate "
        f"{est / 3600:.2f} h at full size (quick runs are much faster)")
    times = []
    fold_cache = {}
    for i, (m, s, f, b) in enumerate(todo):
        if f not in fold_cache:
            fold_cache.clear()
            train = fold != f
            model_map, levels = cv.frequent_model_map(data, np.flatnonzero(train))
            fold_cache[f] = {"train": train, "held": np.flatnonzero(~train), "model_map": model_map, "rows": {}}
            log(f"fold {f}: train rows {int(train.sum())}, held-out {int((~train).sum())}, frequent models "
                f"{len(levels) - 1} + other")
        fc = fold_cache[f]
        if b not in fc["rows"]:
            fc["rows"][b] = cv.sample_training_rows(labels[b], fc["train"], data.drive, data.date_pos, hashes,
                                                    neg_frac, date_step)
        rows, pi = fc["rows"][b]
        features = cv.feature_columns(STEPS[s])
        est_gb = te.current_rss_gb() + te.MEM_PER_ROW[m] * len(rows) / 2 ** 30
        if np.isfinite(est_gb) and est_gb > args.max_mem_gb:
            sys.exit(f"fit {m} {s} {b} f{f}: estimated {est_gb:.1f} GB > --max-mem-gb {args.max_mem_gb}")
        params = choice[m][b]["params"]
        Xtr = cv.design_matrix(data, rows, fc["model_map"], features)
        ytr = labels[b][rows].astype(np.int8)
        val = hashes.inner[data.drive[rows]]
        t0 = time.time()
        model, finfo = cv.fit_model(m, params, Xtr, ytr, val, features)
        fit_s = time.time() - t0
        del Xtr
        t1 = time.time()
        q = cv.predict_proba_rows(model, data, fc["held"], fc["model_map"], features)
        pred_s = time.time() - t1
        train_q = float(cv.predict_proba_rows(model, data, rows, fc["model_map"], features).mean())
        del model
        pd.DataFrame({"q": q.astype(np.float32), "pi": np.float64(pi)}).to_parquet(q_path(m, s, b, f))
        y = labels[b][fc["held"]]
        ok = ~np.isnan(y)
        met = cv.evaluate_scores(y[ok], cv.correct_probability(q[ok], pi), data.day[fc["held"]][ok], budgets=(1.0,))
        row = {"model": m, "step": s, "band": b, "fold": f, "config_id": choice[m][b]["config_id"],
               "params": json.dumps(params, sort_keys=True), "n_features": len(features), "n_train": len(rows),
               "n_train_pos": int(ytr.sum()), "n_val": int(val.sum()), "pi": pi, "fit_s": round(fit_s, 1),
               "predict_s": round(pred_s, 1), **finfo, "train_mean_q": train_q, "train_pos_rate": float(ytr.mean()),
               "heldout_recall@1%": met["recall@1%"], "heldout_pr_auc": met["pr_auc"],
               "heldout_calib": met["calib_ratio"], "est_mem_gb": round(est_gb, 2),
               "rss_gb_after": round(te.current_rss_gb(), 2)}
        pd.DataFrame([{c: row.get(c, np.nan) for c in fit_cols}]).to_csv(
            fits_path, mode="a", header=not os.path.exists(fits_path), index=False)
        times.append((m, fit_s + pred_s))
        r_train = train_q / float(ytr.mean())
        if not (0.5 <= met["calib_ratio"] <= 2.0 and 0.5 <= r_train <= 2.0):
            log(f"WARNING calibration {m} {s} {b} f{f}: train {r_train:.2f}, held-out {met['calib_ratio']:.2f}")
        left = todo[i + 1:]
        mean_t = {mm: np.mean([x for k, x in times if k == mm]) if any(k == mm for k, _ in times)
                  else EST_SECONDS[mm] for mm in models}
        eta = sum(mean_t[mm] for mm, *_ in left)
        log(f"fit {m} {s:15s} {b:8s} f{f} n_train {len(rows)} (pos {int(ytr.sum())}) fit {fit_s:.0f}s pred "
            f"{pred_s:.0f}s n_iter {finfo['n_iter']}{'' if finfo['converged'] else ' NOT CONVERGED'} | rec@1% "
            f"{met['recall@1%']:.3f} PR {met['pr_auc']:.4f} calib {met['calib_ratio']:.2f} train {r_train:.2f} "
            f"| RSS {te.current_rss_gb():.2f} GB | {i + 1}/{len(todo)}, ETA fits {eta / 60:.0f} min")
    fold_cache.clear()
    log(f"fits done, peak RSS {cv._peak_rss_gb()} GB")

    # --- assemble OOF band probabilities (corrected) of every finished (model, step)
    data.X = None   # features no longer needed
    gc.collect()
    H = {}
    for m in models:
        for s in steps:
            if not all(os.path.exists(q_path(m, s, b, f)) for b in BANDS for f in range(cv.K_FOLDS)):
                log(f"{m} {s}: fits incomplete, left out of the summaries")
                continue
            for b in BANDS:
                arr = np.full(n, np.nan, np.float32)
                for f in range(cv.K_FOLDS):
                    held = np.flatnonzero(fold == f)
                    tp = pd.read_parquet(q_path(m, s, b, f))
                    assert len(tp) == len(held)
                    arr[held] = cv.correct_probability(tp.q.to_numpy(np.float64), float(tp.pi.iloc[0]))
                assert not np.isnan(arr).any()
                H[(m, s, b)] = arr
    done = [(m, s) for m in models for s in steps if (m, s, BANDS[0]) in H]
    model_scorers = [f"{m}:{s}" for m, s in done]
    scorers = model_scorers + list(REFERENCES)
    log(f"scorers: {scorers}")

    base = pd.DataFrame({"date": pd.to_datetime(cv.DAY0) + pd.to_timedelta(data.day.astype(np.int64), unit="D"),
                         "serial_number": status.serial[data.drive], "fold": fold, "clean_L": clean_L,
                         **({"clean_failure_drive": clean_fail} if clean_fail is not None else {}),
                         **{t: labels[t] for t in EVAL_TARGETS}})
    base.to_parquet(os.path.join(out, "oof_base.parquet"), compression="zstd", index=False)
    del base
    for m in models:
        cols = {f"h_{b[2:]}__{s}": H[(m, s, b)] for mm, s in done if mm == m for b in BANDS}
        if cols:
            pd.DataFrame(cols).to_parquet(os.path.join(out, f"oof_{m}.parquet"), compression="zstd", index=False)
    log("wrote oof_base.parquet and oof_<model>.parquet")

    def score(sc, t):
        if sc in REFERENCES:
            return ref[(sc, t)]
        m, s = sc.split(":")
        return cumulative({b: H[(m, s, b)] for b in BANDS}, t)

    # b_0_7 has the labels and the scores (h_0_7 = cum_7) of y_7: its metrics are copied
    alias = {"b_0_7": "y_7"} if same_as_y7 else {}
    pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))   # numpy sorts release the GIL
    check_path = os.path.join(tmp, "check_point_metrics.json")
    if not os.path.exists(check_path):   # fast metrics == cv.evaluate_scores, once per out dir
        y = labels["y_30"]
        k = np.flatnonzero((fold == 0) & ~np.isnan(y))
        chk = check_point_metrics(y[k], score(model_scorers[-1] if model_scorers else "Taxa_model_edat", "y_30")[k],
                                  data.day[k])
        cv._write_json(check_path, chk)
        log(f"point_metrics checked against cv.evaluate_scores: {chk}")

    # --- per-fold metrics
    fold_rows = []
    for seg in SEGMENTS:
        for t in EVAL_TARGETS:
            path = os.path.join(tmp, f"folds_{seg}_{t}.csv")
            cached = read_cached(path, scorers)
            if cached is not None:
                fold_rows.append(cached)
                continue
            t0 = time.time()
            if t in alias:
                df = read_cached(os.path.join(tmp, f"folds_{seg}_{alias[t]}.csv"), scorers).assign(target=t)
            else:
                y = labels[t]
                ks = {f: np.flatnonzero((fold == f) & ~np.isnan(y) & seg_mask[seg]) for f in range(cv.K_FOLDS)}
                ks = {f: k for f, k in ks.items() if y[k].sum() > 0}

                def one(sc, f, y=y, ks=ks, t=t, seg=seg):
                    k = ks[f]
                    met = point_metrics(y[k], score(sc, t)[k], data.day[k],
                                        sc not in REFERENCES or sc in PROBABILISTIC_REFS)
                    return {"segment": seg, "scorer": sc, "target": t, "fold": f, "n_eval": len(k),
                            "n_pos": int(y[k].sum()), **met}
                df = pd.DataFrame(list(pool.map(lambda a: one(*a), [(sc, f) for sc in scorers for f in ks])))
            write_cached(path, df, scorers)
            fold_rows.append(df)
            log(f"fold metrics {seg} {t}: {time.time() - t0:.0f}s")
    F = pd.concat(fold_rows, ignore_index=True)
    F["model"] = [s.split(":")[0] if ":" in s else "reference" for s in F.scorer]
    F["step"] = [s.split(":")[1] if ":" in s else s for s in F.scorer]
    F.to_csv(os.path.join(out, "ladder_folds.csv"), index=False)

    # check against the CV (all features = the CV final stage), full runs only
    cv_check = {}
    cv_folds_path = os.path.join(args.cv_dir, "cv_folds.csv")
    if not args.quick and os.path.exists(cv_folds_path):
        C = pd.read_csv(cv_folds_path)
        C = C[C.stage == "final"]
        for m in models:
            if f"{m}:{ALL_STEP}" not in scorers:
                continue
            diffs = []
            for t in EVAL_TARGETS:
                form = "b1" if t in BANDS else "b1_cum"
                for f in range(cv.K_FOLDS):
                    c = C[(C.model == m) & (C.formulation == form) & (C.target == t) & (C.fold == f)]
                    mine = F[(F.segment == "all") & (F.scorer == f"{m}:{ALL_STEP}") & (F.target == t) & (F.fold == f)]
                    if len(c) and len(mine):
                        diffs.append({mt: float(mine[mt].iloc[0] - c[mt].iloc[0]) for mt in ("recall@1%", "pr_auc")})
            if diffs:
                cv_check[m] = {mt: float(np.max(np.abs([d[mt] for d in diffs]))) for mt in ("recall@1%", "pr_auc")}
                log(f"check vs out/cv final b1 ({m}, all features): max |diff| {cv_check[m]} over {len(diffs)} folds")
    info["cv_check_max_abs_diff"] = cv_check

    # --- summary: mean / sd over folds, gain over the previous chain step (paired by fold)
    g = F.groupby(["segment", "model", "step", "scorer", "target"], sort=False)
    S = pd.concat([g.size().rename("n_folds"), g[METRICS].mean(), g[METRICS].std(ddof=1).add_suffix("_sd")],
                  axis=1).reset_index()
    gain_metrics = ["recall@0.1%", "recall@1%", "pr_auc", "roc_auc"]
    Fi = F.set_index(["segment", "scorer", "target", "fold"]).sort_index()

    def fold_diff(seg, a, b, t, mt):
        """Per-fold paired difference metric(a) - metric(b) (empty if either is missing)."""
        try:
            return (Fi.loc[(seg, a, t)][mt] - Fi.loc[(seg, b, t)][mt]).dropna()
        except KeyError:
            return pd.Series(dtype=float)
    for mt in gain_metrics:
        S[f"gain_{mt}"] = np.nan
        S[f"gain_{mt}_sd"] = np.nan
    for i, r in S.iterrows():
        prev = previous_step(r.step) if r.model != "reference" else None
        if prev is None or f"{r.model}:{prev}" not in scorers:
            continue
        for mt in gain_metrics:
            d = fold_diff(r.segment, r.scorer, f"{r.model}:{prev}", r.target, mt)
            S.loc[i, f"gain_{mt}"] = d.mean()
            S.loc[i, f"gain_{mt}_sd"] = d.std(ddof=1)
    S["previous_step"] = [previous_step(s) if m != "reference" else None for m, s in zip(S.model, S.step)]
    S.to_csv(os.path.join(out, "ladder_summary.csv"), index=False)
    for seg in SEGMENTS:
        for t in EVAL_TARGETS:
            part = S[(S.segment == seg) & (S.target == t)]
            txt = part.assign(**{"rec@1%": [f"{a:.3f}+-{b:.3f}" for a, b in zip(part["recall@1%"], part["recall@1%_sd"])],
                                 "gain rec@1%": [f"{a:+.3f}+-{b:.3f}" if np.isfinite(a) else "" for a, b in
                                                 zip(part["gain_recall@1%"], part["gain_recall@1%_sd"])],
                                 "PR": part.pr_auc.round(4), "gain PR": part["gain_pr_auc"].round(4),
                                 "rec@0.1%": part["recall@0.1%"].round(3), "calib": part.calib_ratio.round(2)})
            log(f"E1 {seg} {t} (mean over folds):\n" + txt[["scorer", "rec@0.1%", "rec@1%", "gain rec@1%", "PR",
                                                            "gain PR", "calib"]].to_string(index=False))

    # contrasts per fold (mean / sd of the paired differences)
    con = [c for c in contrasts(models) if c[1] in scorers and c[2] in scorers]
    con_rows = {}
    for seg in SEGMENTS:
        for t in EVAL_TARGETS:
            for name, a, b in con:
                for mt in BOOT_METRICS + ("recall@0.1%", "roc_auc"):
                    d = fold_diff(seg, a, b, t, mt)
                    con_rows[(seg, t, name, mt)] = {"segment": seg, "target": t, "contrast": name, "a": a, "b": b,
                                                    "metric": mt, "fold_mean_diff": d.mean(),
                                                    "fold_sd_diff": d.std(ddof=1), "n_folds": len(d)}

    # --- pooled OOF: point metrics, E2 clean failures, drive bootstrap
    lo_q, hi_q = (1 - te.CI_LEVEL) / 2, 1 - (1 - te.CI_LEVEL) / 2
    pooled_rows, e2_rows = [], []
    for si, seg in enumerate(SEGMENTS):
        for t in EVAL_TARGETS:
            ti = EVAL_TARGETS.index(t)
            y = labels[t]
            k = np.flatnonzero(~np.isnan(y) & seg_mask[seg])
            yk = y[k].astype(np.float64)
            dk = data.day[k]
            p_path = os.path.join(tmp, f"pooled_{seg}_{t}.csv")
            e_path = os.path.join(tmp, f"e2_{t}.csv")
            b_path = os.path.join(tmp, f"boot_{seg}_{t}.parquet")
            P = read_cached(p_path, scorers)
            E = read_cached(e_path, scorers) if seg == "all" else None
            do_boot = n_boot > 0 and seg in boot_segments and t in BOOT_TARGETS
            R = read_cached(b_path, scorers) if do_boot else None
            if t in alias and P is None:
                P = read_cached(os.path.join(tmp, f"pooled_{seg}_{alias[t]}.csv"), scorers).assign(target=t)
                write_cached(p_path, P, scorers)
                if seg == "all":
                    E = read_cached(os.path.join(tmp, f"e2_{alias[t]}.csv"), scorers).assign(target=t)
                    write_cached(e_path, E, scorers)
            if P is not None and (seg != "all" or E is not None) and (not do_boot or R is not None):
                pooled_rows.append(P)
                if E is not None:
                    e2_rows.append(E)
            else:
                t0 = time.time()
                drives_k, u = np.unique(data.drive[k], return_inverse=True)
                nd = len(drives_k)
                npos_d = np.bincount(u, weights=yk, minlength=nd)
                def one(sc, k=k, yk=yk, dk=dk, u=u, nd=nd, npos_d=npos_d, seg=seg, t=t, do_boot=do_boot):
                    s = np.asarray(score(sc, t)[k], np.float64)
                    assert np.isfinite(s).all(), sc
                    met = point_metrics(yk, s, dk, sc not in REFERENCES or sc in PROBABILISTIC_REFS)
                    prow = {"segment": seg, "scorer": sc, "target": t, "n_eval": len(k), "n_pos": int(yk.sum()),
                            "n_drives": nd, "n_pos_drives": int((npos_d > 0).sum()), **met}
                    cr = te.alert_credit(s, dk, te.BOOT_BUDGET)
                    rn = np.bincount(u, weights=yk * cr, minlength=nd)
                    assert np.isclose(rn.sum() / npos_d.sum(), met["recall@1%"], rtol=1e-9), sc
                    erow = None
                    if seg == "all":
                        pos = yk == 1
                        erow = {"scorer": sc, "target": t, "recall@1%_all": met["recall@1%"]}
                        subsets = {"clean_L": clean_L[k]}
                        if clean_fail is not None:
                            subsets["clean_failure"] = clean_fail[k]
                        for name, msk in subsets.items():
                            pm = pos & msk
                            erow[f"n_pos_{name}"] = int(pm.sum())
                            erow[f"recall@1%_{name}"] = float(cr[pm].sum() / pm.sum()) if pm.sum() else np.nan
                    mat = None
                    if do_boot:
                        mat = te.ap_matrices(s, yk, u, nd)
                        ap1 = float(te.ap_weighted(*mat, np.ones((nd, 1), np.float32))[0])
                        assert np.isclose(ap1, met["pr_auc"], rtol=1e-6, atol=1e-9), (sc, ap1, met["pr_auc"])
                    return prow, erow, mat, rn
                results = list(pool.map(one, scorers))
                prow = [r[0] for r in results]
                erow = [r[1] for r in results]
                mats = {sc: r[2] for sc, r in zip(scorers, results)}
                rec_num = {sc: r[3] for sc, r in zip(scorers, results)}
                del results
                P = pd.DataFrame(prow)
                write_cached(p_path, P, scorers)
                pooled_rows.append(P)
                if seg == "all":
                    E = pd.DataFrame(erow)
                    write_cached(e_path, E, scorers)
                    e2_rows.append(E)
                if do_boot:
                    rng = np.random.default_rng([cv.SEED, si, ti])
                    res = {f"{sc}|{mt}": [] for sc in scorers for mt in BOOT_METRICS}
                    for b0 in range(0, n_boot, te.BOOT_CHUNK):
                        nb = min(te.BOOT_CHUNK, n_boot - b0)
                        W = np.empty((nd, nb), np.float32)
                        for j in range(nb):
                            W[:, j] = np.bincount(rng.integers(0, nd, nd), minlength=nd)
                        den = npos_d @ W
                        aps = list(pool.map(lambda sc, W=W: te.ap_weighted(*mats[sc], W), scorers))
                        for sc, a in zip(scorers, aps):
                            res[f"{sc}|pr_auc"].append(a)
                            res[f"{sc}|recall@1%"].append((rec_num[sc] @ W) / den)
                    R = pd.DataFrame({c: np.concatenate(v) for c, v in res.items()})
                    write_cached(b_path, R, scorers)
                del mats, rec_num
                gc.collect()
                log(f"pooled {seg} {t}: {len(k)} rows, {nd} drives, {len(scorers)} scorers"
                    f"{f', bootstrap {n_boot}' if do_boot else ''} in {time.time() - t0:.0f}s, "
                    f"RSS {te.current_rss_gb():.2f} GB")
            if R is not None:
                pt = P.set_index("scorer")
                for name, a, b in con:
                    for mt in BOOT_METRICS:
                        r = R[f"{a}|{mt}"].to_numpy() - R[f"{b}|{mt}"].to_numpy()
                        con_rows[(seg, t, name, mt)].update({
                            "pooled_estimate": pt.loc[a, mt] - pt.loc[b, mt],
                            "ci_low": float(np.nanquantile(r, lo_q)), "ci_high": float(np.nanquantile(r, hi_q)),
                            "boot_sd": float(np.nanstd(r, ddof=1)), "share_le_0": float(np.mean(r <= 0)),
                            "n_boot": int(np.isfinite(r).sum())})
            elif P is not None:
                pt = P.set_index("scorer")
                for name, a, b in con:
                    for mt in BOOT_METRICS:
                        con_rows[(seg, t, name, mt)]["pooled_estimate"] = pt.loc[a, mt] - pt.loc[b, mt]
    pd.concat(pooled_rows, ignore_index=True).to_csv(os.path.join(out, "ladder_pooled.csv"), index=False)
    E2 = pd.concat(e2_rows, ignore_index=True)
    E2.to_csv(os.path.join(out, "ladder_e2.csv"), index=False)
    CON = pd.DataFrame(list(con_rows.values()))
    CON.to_csv(os.path.join(out, "ladder_contrasts.csv"), index=False)
    for seg in SEGMENTS:
        for t in ("y_30",):
            part = CON[(CON.segment == seg) & (CON.target == t) & CON.metric.isin(BOOT_METRICS)]
            cols = [c for c in ("contrast", "metric", "fold_mean_diff", "fold_sd_diff", "pooled_estimate",
                                "ci_low", "ci_high") if c in part]
            log(f"contrasts {seg} {t}:\n" + part[cols].round(4).to_string(index=False))
    log("E2 clean failures (recall with the global 1 % budget):\n" + E2.round(3).to_string(index=False))

    pool.shutdown()
    info["runs"][-1]["end"] = datetime.now().isoformat(timespec="seconds")
    info["runs"][-1]["peak_rss_gb"] = cv._peak_rss_gb()
    cv._write_json(info_path, info)
    log(f"done, peak RSS {cv._peak_rss_gb()} GB")


if __name__ == "__main__":
    main()
