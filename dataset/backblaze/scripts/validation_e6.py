"""E6: how the reported score depends on the validation scheme (random forest, y_30).

The same random forest (cv_models RF_GRID one-SD config: max_features sqrt, min_samples_leaf 100;
RF_FIXED with fewer trees) on the same training sample is evaluated four ways:

  1. "kfold_fila"   KFold(3, shuffle) over ROWS: weekly rows of the same drive fall in training
                    and validation (leak: the model recognises the drive).
  2. "oob"          out-of-bag predictions of the forest fitted on the whole development sample:
                    a row is out of bag for a tree, but the other dates of its drive usually are not.
  3. "groupkfold"   the project's validation: 3 folds by drive (cv_models FOLD_RULE).
  4. "test"         the forest fitted on the whole development sample, scored on the time-separated
                    test (17 dates of 2026, labels to 30-6-2026).

Data and labels as in test_eval.py: development labels strict at the 16-11-2025 cutoff, test
labels strict at 30-6-2026. Training sample: all positives + the negatives of the cv_models drive
sample (--neg-drive-frac, all their dates), thinned to 1 of every --date-step dates per drive for
BOTH classes (cv_models.sample_training_rows; per-drive phase, no date leak). The test is sampled the
same way, so every scheme is scored on a sample; negatives get weight 1 / pi so that recall@k (k % of
each date's weighted rows) and PR-AUC refer to the full fleet. ROC-AUC does not depend on the
negative sampling.

Usage (from dataset/backblaze/):
    uv run python -I scripts/validation_e6.py out/landmarks data out/e6 --jobs 8 [--trees 100]
        [--date-step 2] [--neg-drive-frac 0.15]
Outputs in OUT: e6_metrics.csv (scheme, fold, metrics), e6_summary.csv (mean +- sd over folds),
run_info.json, e6_log.txt. About 10 minutes and 6-8 GB with 8 threads.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(path, name):
    """Import a module from an explicit file path (sys.path does not hold the script dir under -I)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cv = load_module(os.path.join(HERE, "cv_models.py"), "cv_models")
te = load_module(os.path.join(HERE, "test_eval.py"), "test_eval")

TARGET = ("y_30", 0, 30)
BUDGETS = (0.1, 0.5, 1.0, 2.0, 5.0)
RF_PARAMS = {"max_features": "sqrt", "min_samples_leaf": 100}
K = cv.K_FOLDS


def weighted_recall_at(y, score, w, group, budgets=BUDGETS):
    """Recall at a budget of k % of each group's total weight (top rows by score). Rows are a
    sample: w = 1 for positives and 1/pi for sampled negatives, so k % of the weight is k % of the
    full fleet. The row that crosses the budget counts with the fraction that fits."""
    y = np.asarray(y, np.float64)
    out = {k: 0.0 for k in budgets}
    for g in np.unique(group):
        m = group == g
        o = np.argsort(-score[m], kind="stable")
        yy, ww = y[m][o], w[m][o]
        cw = np.cumsum(ww)
        cp = np.cumsum(yy)
        for k in budgets:
            cap = k / 100.0 * cw[-1]
            i = int(np.searchsorted(cw, cap, side="left"))
            if i >= len(cw):
                out[k] += cp[-1]
                continue
            prev_w = cw[i - 1] if i > 0 else 0.0
            prev_p = cp[i - 1] if i > 0 else 0.0
            out[k] += prev_p + yy[i] * (cap - prev_w) / ww[i]
    n_pos = y.sum()
    return {k: v / n_pos for k, v in out.items()}


def metrics(y, p, w, group, pi):
    """Weighted metrics of uncorrected forest scores p on a sample (see weighted_recall_at)."""
    r = weighted_recall_at(y, p, w, group)
    q = cv.correct_probability(p, pi)
    out = {f"recall@{k:g}%": v for k, v in r.items()}
    out["pr_auc"] = average_precision_score(y, p, sample_weight=w)
    out["roc_auc"] = roc_auc_score(y, p)
    out["calib_ratio"] = float(np.average(q, weights=w) / np.average(y, weights=w))
    out["n_rows"] = int(len(y))
    out["n_pos"] = int(y.sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("landmarks_dir")
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--date-step", type=int, default=2)
    ap.add_argument("--neg-drive-frac", type=float, default=cv.DEFAULT_NEG_DRIVE_FRAC)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "e6_log.txt")
    t0 = time.perf_counter()

    def log(msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [{(time.perf_counter() - t0) / 60:6.1f} min] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"start: {vars(args)}")
    status_dev = cv.load_drive_status(args.data_dir, cv.CUTOFF)
    status_test = cv.load_drive_status(args.data_dir, te.DATA_LAST)
    dev_files = cv.dev_landmark_files(args.landmarks_dir)
    test_files = te.test_landmark_files(args.landmarks_dir)
    entries = ([(L, p, "dev", i) for i, (L, p) in enumerate(dev_files)]
               + [(L, p, "test", cv.N_DEV_DATES + i) for i, (L, p) in enumerate(test_files)])
    data = cv.load_landmark_files(entries, status_dev.index, lambda m: None)
    is_test = data.day >= cv.day_index(te.TEST_FIRST)
    dev_rows, test_rows = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    _, a, b = TARGET
    y = np.full(len(data.day), np.nan, np.float32)
    y[dev_rows] = cv.strict_interval_labels(data.day[dev_rows], data.drive[dev_rows], a, b, status_dev)
    y[test_rows] = cv.strict_interval_labels(data.day[test_rows], data.drive[test_rows], a, b, status_test)
    log(f"rows dev {len(dev_rows)}, test {len(test_rows)}; known y dev {np.isfinite(y[dev_rows]).sum()}, "
        f"pos dev {np.nansum(y[dev_rows]):.0f}, test {np.nansum(y[test_rows]):.0f}")

    hashes = cv.drive_hashes(status_dev.serial)
    tr, pi_tr = cv.sample_training_rows(y, ~is_test, data.drive, data.date_pos, hashes,
                                        args.neg_drive_frac, args.date_step)
    ts, pi_ts = cv.sample_training_rows(y, is_test, data.drive, data.date_pos, hashes,
                                        args.neg_drive_frac, args.date_step)
    log(f"sample dev {len(tr)} rows (pos {int(y[tr].sum())}, pi {pi_tr:.4f}), test {len(ts)} rows "
        f"(pos {int(y[ts].sum())}, pi {pi_ts:.4f})")
    model_map, _ = cv.frequent_model_map(data, tr)
    X = cv.design_matrix(data, tr, model_map)
    Xt = cv.design_matrix(data, ts, model_map)
    ytr, yts = y[tr].astype(np.float64), y[ts].astype(np.float64)
    wtr = np.where(ytr == 1, 1.0, 1.0 / pi_tr)
    wts = np.where(yts == 1, 1.0, 1.0 / pi_ts)
    gtr, gts = data.day[tr], data.day[ts]

    fixed = dict(cv.RF_FIXED, n_estimators=args.trees)

    def forest(oob=False):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(max_features=RF_PARAMS["max_features"],
                                      min_samples_leaf=RF_PARAMS["min_samples_leaf"],
                                      n_jobs=args.jobs, random_state=cv.SEED, oob_score=oob, **fixed)

    rows = []

    def cv_scheme(name, splits):
        for f, (fit_idx, val_idx) in enumerate(splits):
            s = time.perf_counter()
            m = forest().fit(X[fit_idx], ytr[fit_idx])
            p = m.predict_proba(X[val_idx])[:, 1]
            rows.append({"scheme": name, "fold": f, **metrics(ytr[val_idx], p, wtr[val_idx], gtr[val_idx], pi_tr),
                         "fit_s": round(time.perf_counter() - s, 1)})
            log(f"{name} fold {f}: recall@1% {rows[-1]['recall@1%']:.3f}, pr_auc {rows[-1]['pr_auc']:.3f} "
                f"({rows[-1]['fit_s']} s)")

    fold = hashes.fold[data.drive[tr]]
    cv_scheme("groupkfold", [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(K)])
    cv_scheme("kfold_fila", list(KFold(K, shuffle=True, random_state=cv.SEED).split(X)))

    s = time.perf_counter()
    full = forest(oob=True).fit(X, ytr)
    oob = full.oob_decision_function_[:, 1]
    ok = np.isfinite(oob)
    rows.append({"scheme": "oob", "fold": 0, **metrics(ytr[ok], oob[ok], wtr[ok], gtr[ok], pi_tr),
                 "fit_s": round(time.perf_counter() - s, 1)})
    log(f"oob: recall@1% {rows[-1]['recall@1%']:.3f}, pr_auc {rows[-1]['pr_auc']:.3f} (rows without oob {int((~ok).sum())})")
    pt = full.predict_proba(Xt)[:, 1]
    rows.append({"scheme": "test", "fold": 0, **metrics(yts, pt, wts, gts, pi_tr), "fit_s": np.nan})
    log(f"test: recall@1% {rows[-1]['recall@1%']:.3f}, pr_auc {rows[-1]['pr_auc']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "e6_metrics.csv"), index=False)
    num = [c for c in df.columns if c not in ("scheme", "fold", "fit_s")]
    summ = df.groupby("scheme", sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" if s == "std" else c for c, s in summ.columns]
    summ.reset_index().to_csv(os.path.join(args.out_dir, "e6_summary.csv"), index=False)
    info = {"args": vars(args), "target": TARGET[0], "rf_params": RF_PARAMS, "rf_fixed": fixed,
            "pi_train": pi_tr, "pi_test": pi_ts, "n_train": int(len(tr)), "n_test": int(len(ts)),
            "minutes": round((time.perf_counter() - t0) / 60, 1)}
    with open(os.path.join(args.out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    log("done\n" + summ.round(3).to_string())


if __name__ == "__main__":
    main()
