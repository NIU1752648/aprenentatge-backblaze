import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import gc
    import importlib.util
    import json
    import pickle
    import sys
    import time
    from datetime import timedelta
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import shap
    from sklearn.metrics import average_precision_score
    from threadpoolctl import threadpool_limits

    return (
        Path,
        average_precision_score,
        gc,
        importlib,
        json,
        mo,
        np,
        pd,
        pickle,
        plt,
        shap,
        sys,
        threadpool_limits,
        time,
        timedelta,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 08 · Interpretabilitat del GB b1: permutació i SHAP

    El model que es presenta és el **gradient boosting per franges** (b1: `b_0_7`, `b_7_30`,
    `b_30_60`) amb les configuracions *one-SD* de la validació creuada, entrenat amb les 40 dates
    de desenvolupament (etiquetes estrictes al 16-11-2025, 15 % dels discs negatius, correcció amb
    π). La pregunta del bloc 5 és **quina part del que fa el model és la regla de Backblaze**
    (els cinc comptadors d'error SMART 5, 187, 188, 197 i 198, G2, i els seus canvis, G3) i quina
    part ve d'altres senyals (G0 model i edat, G1 altres SMART, GO senyal operatiu).

    El notebook:

    1. **Torna a entrenar** els tres models exactament com `scripts/test_eval.py` (n'importa les
       funcions, i les de `cv_models.py`) i comprova que les probabilitats al test coincideixen
       amb `out/test/test_pred_gb_b1.parquet`. Els models i una mostra del test es desen a
       `out/models/` (no es versiona), i les execucions següents ja no reentrenen.
    2. **Importància per permutació** per franja sobre una mostra ponderada del test, per grups de
       variables i per variables soles, mesurant la caiguda de recall@1 % i de PR-AUC.
    3. **SHAP** (TreeSHAP exacte) per grups i franja, per a les alertes (1 % superior de cada
       data), un gràfic de les variables principals i l'explicació de quatre alertes reals.
    4. **Conclusions**, enllaçades amb E1 i amb la reserva sobre els comptadors d'error.

    Execució: la primera vegada uns 10–15 minuts i 6–7 GB de memòria (càrrega de les 57 dates,
    tres ajustos de ~1,6–1,9 M files i puntuació de 5,8 M files). Amb els models desats, uns
    10 minuts i menys de 2 GB (la part lenta és la permutació). Opcions: `-- --jobs 4`,
    `-- --refit 1` (torna a entrenar encara que hi hagi models desats).
    """)
    return


@app.cell
def _(Path, mo):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    LANDMARKS_DIR = BASE / "out" / "landmarks"
    DATA_DIR = BASE / "data"
    CV_DIR = BASE / "out" / "cv"
    TEST_DIR = BASE / "out" / "test"
    MODEL_DIR = BASE / "out" / "models"          # git-ignored
    FIG_DIR = BASE / "out" / "figures"
    RESULT_DIR = BASE / "out" / "interpretabilitat"
    N_JOBS = int(mo.cli_args().get("jobs") or 4)  # test_eval.py ran with --jobs 4
    REFIT = str(mo.cli_args().get("refit", "0")) not in ("0", "", "false", "False")

    BAND_NAMES = ["b_0_7", "b_7_30", "b_30_60"]
    BAND_LABEL = {"b_0_7": "(0, 7] dies", "b_7_30": "(7, 30] dies", "b_30_60": "(30, 60] dies"}
    H_COL = {"b_0_7": "h_0_7", "b_7_30": "h_7_30", "b_30_60": "h_30_60"}
    GROUPS = ["G0", "G1", "GO", "G2", "G3"]
    GROUP_LABEL = {"G0": "G0 model i edat", "G1": "G1 altres SMART", "GO": "GO operatiu",
                   "G2": "G2 comptadors d'error", "G3": "G3 canvis dels comptadors"}
    BUDGET = 1.0                 # % of the rows of each date that get an alert
    NEG_SAMPLE_FRAC = 0.10       # share of test drives whose negative rows enter the sample
    NEG_SAMPLE_SALT = "interpretability-sample"
    PERM_NEG_FRAC = 0.05         # permutation: negatives of half of the sampled drives (speed)
    N_REPEATS_GROUP = 5
    N_REPEATS_FEATURE = 3
    N_TOP_FEATURES = 15
    SHAP_NEG_PER_BAND = 20_000   # negatives in the SHAP population sample of each band
    SEED = 0
    return (
        BAND_LABEL,
        BAND_NAMES,
        BASE,
        BUDGET,
        CV_DIR,
        DATA_DIR,
        FIG_DIR,
        GROUPS,
        GROUP_LABEL,
        H_COL,
        LANDMARKS_DIR,
        MODEL_DIR,
        NEG_SAMPLE_FRAC,
        NEG_SAMPLE_SALT,
        N_JOBS,
        PERM_NEG_FRAC,
        N_REPEATS_FEATURE,
        N_REPEATS_GROUP,
        N_TOP_FEATURES,
        REFIT,
        RESULT_DIR,
        SEED,
        SHAP_NEG_PER_BAND,
        TEST_DIR,
    )


@app.cell
def _(plt):
    # Same palette and rcParams as notebooks 05-07; one colour per feature group.
    GROUP_COLOR = {"G0": "#8a8984", "G1": "#1baf7a", "GO": "#9b6bd6", "G2": "#eb6834", "G3": "#2a78d6"}
    INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
    SURFACE = "#fcfcfb"
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
        "font.size": 9.5, "figure.dpi": 110,
    })
    return GROUP_COLOR, INK2


@app.cell
def _(BASE, importlib, sys):
    def load_module(path, name):
        """Import a script by file path (as test_eval.py does with cv_models.py)."""
        _spec = importlib.util.spec_from_file_location(name, path)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[name] = _mod   # dataclasses need the module registered
        _spec.loader.exec_module(_mod)
        return _mod

    # test_eval.py loads cv_models.py itself; neither runs anything on import
    te = load_module(BASE / "scripts" / "test_eval.py", "test_eval")
    cvm = te.cv
    FEATURES = cvm.feature_columns()           # design order: numeric first, categorical last
    GROUP_OF = {c: g for g, cols in cvm.FEATURE_GROUPS.items() for c in cols}
    return FEATURES, GROUP_OF, cvm, te


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Reproducció dels models del test

    Els ajustos del test no es van desar, així que es tornen a fer amb les mateixes funcions i en
    el mateix ordre que `test_eval.py`: es carreguen les 40 dates de desenvolupament i les 17 de
    test en una sola taula (els codis de model i fabricant depenen de l'ordre de càrrega), es
    calculen les etiquetes estrictes (16-11-2025 per a l'entrenament, 30-6-2026 per al test), la
    llista de models freqüents surt del desenvolupament, es mostregen el 15 % dels discs negatius
    (`sample_training_rows`), s'ajusta el GB amb aturada primerenca sobre els discs de validació
    interna i es corregeix amb π. Com a `test_eval.py`, amb 4 fils.

    **Mostra del test per a la permutació i SHAP.** Per no puntuar 5,8 M de files a cada
    permutació, es fa servir una mostra estratificada: **totes les files positives** d'alguna
    franja, **totes les alertes** (1 % superior de cada data per a alguna franja) i les files de
    **10 % dels discs** del test (hash fix del número de sèrie, sal
    `interpretability-sample`, independent del de l'entrenament). Per a la franja b, el conjunt
    d'avaluació són les files amb etiqueta coneguda que són positives o d'un disc mostrejat; els
    positius pesen 1 i els negatius $n_\text{neg}(L)/n_\text{neg mostrejats}(L)$ per data $L$,
    de manera que les mètriques ponderades reprodueixen les de tot el test.
    """)
    return


@app.cell
def _(
    BAND_NAMES,
    BUDGET,
    CV_DIR,
    DATA_DIR,
    FEATURES,
    H_COL,
    LANDMARKS_DIR,
    MODEL_DIR,
    NEG_SAMPLE_FRAC,
    NEG_SAMPLE_SALT,
    N_JOBS,
    REFIT,
    TEST_DIR,
    cvm,
    gc,
    json,
    np,
    pd,
    pickle,
    te,
    threadpool_limits,
    time,
):
    def build_bundle():
        """Refit the three GB b1 band models exactly as test_eval.py, check the test predictions
        against out/test/test_pred_gb_b1.parquet and keep a weighted test sample (features,
        labels, reproduced probabilities). Everything heavy stays local to this function."""
        t0 = time.time()
        with open(CV_DIR / "best_configs.json", encoding="utf-8") as fh:
            best = json.load(fh)
        neg_frac, date_step = float(best["neg_drive_frac"]), int(best["date_step"])
        configs = {b: best["choices"]["gb"][b]["one_sd"] for b in BAND_NAMES}

        status_dev = cvm.load_drive_status(str(DATA_DIR), cvm.CUTOFF)
        status_test = cvm.load_drive_status(str(DATA_DIR), te.DATA_LAST)
        dev_files = cvm.dev_landmark_files(str(LANDMARKS_DIR))
        test_files = te.test_landmark_files(str(LANDMARKS_DIR))
        entries = ([(L, p, "dev", i) for i, (L, p) in enumerate(dev_files)]
                   + [(L, p, "test", cvm.N_DEV_DATES + i) for i, (L, p) in enumerate(test_files)])
        data = cvm.load_landmark_files(entries, status_dev.index, log=lambda *_: None)
        data.stored_labels = {}
        is_test = data.day >= cvm.day_index(te.TEST_FIRST)
        dev_rows, test_rows = np.flatnonzero(~is_test), np.flatnonzero(is_test)
        tday, tdrive = data.day[test_rows], data.drive[test_rows]
        hashes = cvm.drive_hashes(status_dev.serial)
        model_map, levels = cvm.frequent_model_map(data, dev_rows)
        t_load = time.time() - t0

        models, pis, info, h_test, y_test = {}, {}, {}, {}, {}
        with threadpool_limits(limits=N_JOBS):
            for b in BAND_NAMES:
                _, a, bb = cvm.TARGETS[b]
                y_dev = np.full(len(data.day), np.nan, np.float32)
                y_dev[dev_rows] = cvm.strict_interval_labels(data.day[dev_rows], data.drive[dev_rows], a, bb,
                                                             status_dev)
                y_test[b] = cvm.strict_interval_labels(tday, tdrive, a, bb, status_test)
                rows, pi = cvm.sample_training_rows(y_dev, ~is_test, data.drive, data.date_pos, hashes,
                                                    neg_frac, date_step)
                Xtr = cvm.design_matrix(data, rows, model_map, FEATURES)
                ytr = y_dev[rows].astype(np.int8)
                val = hashes.inner[data.drive[rows]]
                t1 = time.time()
                model, finfo = cvm.fit_model("gb", configs[b]["params"], Xtr, ytr, val, FEATURES)
                fit_s = time.time() - t1
                del Xtr, y_dev
                q = cvm.predict_proba_rows(model, data, test_rows, model_map, FEATURES)
                h_test[b] = cvm.correct_probability(q, pi)
                models[b], pis[b] = model, pi
                info[b] = {"config_id": configs[b]["config_id"], "n_iter": finfo["n_iter"],
                           "n_train": int(len(rows)), "n_train_pos": int(ytr.sum()), "pi": pi,
                           "fit_s": round(fit_s, 1)}
                gc.collect()

        # check against the stored test predictions of test_eval.py (same rows, same order)
        stored = pd.read_parquet(TEST_DIR / "test_pred_gb_b1.parquet",
                                 columns=["date", "serial_number"] + list(H_COL.values()) + BAND_NAMES)
        assert len(stored) == len(test_rows)
        assert (stored.serial_number.astype(str).to_numpy() == status_dev.serial[tdrive]).all()
        assert ((stored.date - pd.Timestamp(cvm.DAY0)).dt.days.to_numpy() == tday).all()
        check = []
        for b in BAND_NAMES:
            ref = stored[H_COL[b]].to_numpy(np.float64)
            diff = np.abs(h_test[b] - ref)
            same_y = np.array_equal(stored[b].to_numpy(np.float32), y_test[b], equal_nan=True)
            k = ~np.isnan(y_test[b])
            met = cvm.evaluate_scores(y_test[b][k], h_test[b][k], tday[k], budgets=(BUDGET,))
            check.append({"band": b, "rows": len(ref), "max_abs_diff": float(diff.max()),
                          "max_rel_diff": float((diff / np.maximum(ref, 1e-12)).max()),
                          "labels_equal": same_y, "recall@1%_full": met[f"recall@{BUDGET:g}%"],
                          "pr_auc_full": met["pr_auc"], **info[b]})
        del stored

        # alerts: top 1 % of ALL test rows of each date (what an operator would get)
        alert = {b: te.alert_credit(h_test[b], tday, BUDGET) > 0 for b in BAND_NAMES}
        u = cvm.stable_hash(status_dev.serial, NEG_SAMPLE_SALT) / 2.0 ** 32
        neg_sampled = u[tdrive] < NEG_SAMPLE_FRAC
        any_pos = np.zeros(len(test_rows), bool)
        for b in BAND_NAMES:
            any_pos |= y_test[b] == 1
        keep = neg_sampled | any_pos | np.logical_or.reduce([alert[b] for b in BAND_NAMES])
        srows = test_rows[keep]
        sample = pd.DataFrame(cvm.design_matrix(data, srows, model_map, FEATURES), columns=FEATURES)
        sample.insert(0, "day", tday[keep].astype(np.int16))
        sample.insert(1, "serial_number", status_dev.serial[tdrive[keep]])
        sample["neg_sampled"] = neg_sampled[keep]
        for b in BAND_NAMES:
            sample[b] = y_test[b][keep]
            sample[H_COL[b]] = h_test[b][keep]
            sample[f"alert_{b}"] = alert[b][keep]

        # per band and date: known negatives in the whole test and in the sampled drives (weights)
        counts = []
        for b in BAND_NAMES:
            y = y_test[b]
            frame = pd.DataFrame({"day": tday, "neg": y == 0, "neg_s": (y == 0) & neg_sampled, "pos": y == 1,
                                  "rows": True})
            g = frame.groupby("day")[["rows", "neg", "neg_s", "pos"]].sum().reset_index()
            g.insert(0, "band", b)
            counts.append(g)
        bundle = {"models": models, "pi": pis, "configs": configs, "check": pd.DataFrame(check),
                  "counts": pd.concat(counts, ignore_index=True), "model_levels": levels,
                  "manufacturer_names": data.manufacturer_names, "features": FEATURES,
                  "neg_sample_frac": NEG_SAMPLE_FRAC, "t_load_s": round(t_load, 1),
                  "t_total_s": round(time.time() - t0, 1)}
        del data
        gc.collect()
        return bundle, sample

    def load_or_build():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        _bpath, _spath = MODEL_DIR / "gb_b1_bundle.pkl", MODEL_DIR / "gb_b1_test_sample.parquet"
        if _bpath.exists() and _spath.exists() and not REFIT:
            with open(_bpath, "rb") as fh:
                _bundle = pickle.load(fh)
            assert _bundle["features"] == FEATURES and _bundle["neg_sample_frac"] == NEG_SAMPLE_FRAC
            return _bundle, pd.read_parquet(_spath), True
        _bundle, _sample = build_bundle()
        with open(_bpath, "wb") as fh:
            pickle.dump(_bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        _sample.to_parquet(_spath, compression="zstd", index=False)
        return _bundle, _sample, False

    bundle, sample, from_cache = load_or_build()
    return bundle, from_cache, sample


@app.cell
def _(bundle, from_cache, mo):
    _c = bundle["check"].copy()
    _c["max_abs_diff"] = _c["max_abs_diff"].map(lambda v: f"{v:.2e}")
    _c["max_rel_diff"] = _c["max_rel_diff"].map(lambda v: f"{v:.2e}")
    mo.vstack([
        mo.md(f"Models {'llegits de `out/models/`' if from_cache else 'entrenats ara'} "
              f"(càrrega {bundle['t_load_s']} s, total {bundle['t_total_s']} s en l'execució que els va "
              "entrenar). Comparació amb `test_pred_gb_b1.parquet` a **totes** les files del test:"),
        _c[["band", "config_id", "n_iter", "n_train", "n_train_pos", "pi", "fit_s", "rows", "max_abs_diff",
            "max_rel_diff", "labels_equal", "recall@1%_full", "pr_auc_full"]],
    ])
    return


@app.cell(hide_code=True)
def _(bundle, mo):
    _c = bundle["check"]
    _ok = bool((_c.max_abs_diff < 1e-6).all() and _c.labels_equal.all())
    mo.md(f"""
    {"**Les prediccions coincideixen.**" if _ok else "**Atenció: les prediccions NO coincideixen.**"}
    Diferència màxima absoluta {_c.max_abs_diff.max():.1e} (relativa {_c.max_rel_diff.max():.1e}),
    del mateix ordre que l'arrodoniment a float32 del fitxer desat; nombre d'arbres
    {", ".join(str(int(v)) for v in _c.n_iter)} (a `out/test/fits.csv`: 406, 347 i 254) i les
    etiquetes de test són idèntiques. Els models d'aquest notebook són, doncs, els del test.
    """)
    return


@app.cell
def _(BAND_NAMES, NEG_SAMPLE_FRAC, NEG_SAMPLE_SALT, PERM_NEG_FRAC, bundle, cvm, np, pd, sample):
    # drive hash of every sample row (the same one that chose the 10 % of drives)
    _u = cvm.stable_hash(sample.serial_number.to_numpy(), NEG_SAMPLE_SALT) / 2.0 ** 32
    assert (sample.neg_sampled.to_numpy() == (_u < NEG_SAMPLE_FRAC)).all()

    def eval_set(b, frac=NEG_SAMPLE_FRAC):
        """Rows of the sample used to evaluate band b and their weights (see section 1): all
        known positives + the known negatives of the drives with hash < frac (frac <= 10 %, every
        row of those drives is in the sample). Negative weight = negatives of the date in the whole
        test / negatives of the date kept."""
        y = sample[b].to_numpy()
        known = ~np.isnan(y)
        neg_keep = known & (y == 0) & (_u < frac)
        rows = np.flatnonzero(known & (y == 1) | neg_keep)
        c = bundle["counts"]
        c = c[c.band == b].set_index("day")
        kept = pd.Series(neg_keep).groupby(sample.day.to_numpy()).sum()
        ratio = (c["neg"] / kept).reindex(sample.day.to_numpy()[rows]).to_numpy()
        w = np.where(y[rows] == 1, 1.0, ratio)
        return rows, y[rows].astype(np.int8), w

    EVAL = {b: eval_set(b) for b in BAND_NAMES}
    EVAL_PERM = {b: eval_set(b, PERM_NEG_FRAC) for b in BAND_NAMES}
    return EVAL, EVAL_PERM


@app.cell
def _(average_precision_score, np):
    def weighted_recall_at(score, y, w, group, k=1.0):
        """recall@k % with weighted rows: on each date the alerts are the top-scored rows until
        their weight reaches k % of the date's total weight (the boundary row counts partly).
        With w = 1 this is budget_metrics of cv_models.py up to the tie handling."""
        order = np.lexsort((-score, group))
        g, yy, ww = group[order], y[order].astype(np.float64), w[order]
        bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        tp = 0.0
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            cw = np.cumsum(ww[lo:hi])
            budget = k / 100.0 * cw[-1]
            j = int(np.searchsorted(cw, budget, side="right"))   # rows fully alerted
            tp += float((ww[lo:lo + j] * yy[lo:lo + j]).sum())
            if j < hi - lo:
                prev = cw[j - 1] if j else 0.0
                tp += (budget - prev) * yy[lo + j]
        return tp / float((w * y).sum())

    def weighted_metrics(score, y, w, group, k=1.0):
        return {"recall@1%": weighted_recall_at(score, y, w, group, k),
                "pr_auc": float(average_precision_score(y, score, sample_weight=w))}

    return (weighted_metrics,)


@app.cell
def _(BAND_NAMES, EVAL, H_COL, bundle, mo, np, pd, sample, weighted_metrics):
    _rows = []
    for _b in BAND_NAMES:
        _r, _y, _w = EVAL[_b]
        _m = weighted_metrics(sample[H_COL[_b]].to_numpy()[_r], _y, _w, sample.day.to_numpy()[_r])
        _full = bundle["check"].set_index("band").loc[_b]
        _rows.append({"franja": _b, "files mostra": len(_r), "positius": int(_y.sum()),
                      "pes negatius (mitjà)": round(float(_w[_y == 0].mean()), 2),
                      "recall@1% mostra": round(_m["recall@1%"], 4),
                      "recall@1% tot el test": round(_full["recall@1%_full"], 4),
                      "PR-AUC mostra": round(_m["pr_auc"], 4), "PR-AUC tot el test": round(_full["pr_auc_full"], 4)})
    SAMPLE_CHECK = pd.DataFrame(_rows)
    mo.vstack([mo.md("**Mostra ponderada contra tot el test** (mètriques de cada franja amb la seva "
                     "etiqueta; les alertes són l'1 % de cada data entre les files amb etiqueta coneguda):"),
               SAMPLE_CHECK])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Importància per permutació

    Per a cada franja i cada grup de variables (G0, G1, GO, G2, G3) es **substitueixen
    conjuntament** totes les columnes del grup per les d'una altra fila (així es manté la relació
    entre les variables del grup i es trenca la relació amb la resta i amb l'etiqueta), i es
    mesura la caiguda del recall@1 % i de la PR-AUC respecte del model intacte. Com que la mostra
    sobrerepresenta els positius, la fila donant es tria **amb probabilitat proporcional al pes**
    (és a dir, de la distribució marginal de tot el test), no amb una permutació simple de la
    mostra. 5 repeticions per grup, 3 per variable, llavors fixes `default_rng([0, franja, ...])`.

    Per velocitat, la permutació fa servir els negatius de la meitat dels discs mostrejats
    (**5 % dels discs del test**, uns 290.000 negatius per franja, més tots els positius), amb els
    pesos recalculats. Les variables soles que es permuten són **les 15 amb més |SHAP| de cada
    franja** (secció 3): una primera execució amb les 44 variables va donar el mateix rànquing
    a dalt de tot i la resta amb caigudes < 0,3 punts, però tardava més d'una hora.
    """)
    return


@app.cell
def _(BAND_NAMES, EVAL_PERM, FEATURES, GROUPS, GROUP_OF, N_JOBS, N_REPEATS_FEATURE, N_REPEATS_GROUP, N_TOP_FEATURES, SEED, SHAP, bundle, np, pd, sample, threadpool_limits, time, weighted_metrics):
    def top_shap_features(b):
        s = SHAP[b]
        phi = np.abs(s["phi"][FEATURES].to_numpy()[s["pop"]])
        imp = (phi * s["w_pop"][:, None]).sum(axis=0)
        return [FEATURES[j] for j in np.argsort(-imp)[:N_TOP_FEATURES]]

    def permutation_importance_band(bi, b):
        rows, y, w = EVAL_PERM[b]
        X = sample[FEATURES].to_numpy(np.float32)[rows]
        day = sample.day.to_numpy()[rows]
        model = bundle["models"][b]
        base = weighted_metrics(model.predict_proba(X)[:, 1], y, w, day)
        p = w / w.sum()
        units = [("grup", g, [FEATURES.index(c) for c in FEATURES if GROUP_OF[c] == g], N_REPEATS_GROUP)
                 for g in GROUPS]
        units += [("variable", c, [FEATURES.index(c)], N_REPEATS_FEATURE) for c in top_shap_features(b)]
        out = []
        for kind, name, cols, reps in units:
            # seed per (band, unit): groups 0-4, features 5 + design column index
            ui = GROUPS.index(name) if kind == "grup" else len(GROUPS) + cols[0]
            rng = np.random.default_rng([SEED, bi, ui])
            for r in range(reps):
                donor = rng.choice(len(rows), size=len(rows), p=p)
                Xp = X.copy()
                Xp[:, cols] = X[donor][:, cols]
                m = weighted_metrics(model.predict_proba(Xp)[:, 1], y, w, day)
                out.append({"band": b, "kind": kind, "name": name, "repeat": r,
                            "group": name if kind == "grup" else GROUP_OF[name],
                            "base_recall": base["recall@1%"], "base_pr_auc": base["pr_auc"],
                            "drop_recall": base["recall@1%"] - m["recall@1%"],
                            "drop_pr_auc": base["pr_auc"] - m["pr_auc"]})
            del Xp
        return out

    _t0 = time.time()
    with threadpool_limits(limits=N_JOBS):
        PERM_RAW = pd.DataFrame([r for _bi, _b in enumerate(BAND_NAMES)
                                 for r in permutation_importance_band(_bi, _b)])
    PERM = (PERM_RAW.groupby(["band", "kind", "name", "group"], sort=False)
            .agg(base_recall=("base_recall", "first"), base_pr_auc=("base_pr_auc", "first"),
                 drop_recall=("drop_recall", "mean"), drop_recall_sd=("drop_recall", "std"),
                 drop_pr_auc=("drop_pr_auc", "mean"), drop_pr_auc_sd=("drop_pr_auc", "std"))
            .reset_index())
    PERM_SECONDS = round(time.time() - _t0)
    return PERM, PERM_SECONDS


@app.cell
def _(BAND_LABEL, BAND_NAMES, FIG_DIR, GROUPS, GROUP_COLOR, GROUP_LABEL, PERM, PERM_SECONDS, RESULT_DIR, mo, np, plt):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PERM.to_csv(RESULT_DIR / "permutacio.csv", index=False)

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.6))
    _x = np.arange(len(BAND_NAMES))
    _wd = 0.16
    for _ax, (_met, _lab) in zip(_axes, [("drop_recall", "Caiguda del recall@1 %"),
                                         ("drop_pr_auc", "Caiguda de la PR-AUC")]):
        for _gi, _g in enumerate(GROUPS):
            _v = [PERM[(PERM.band == _b) & (PERM.kind == "grup") & (PERM.name == _g)][_met].iloc[0]
                  for _b in BAND_NAMES]
            _e = [PERM[(PERM.band == _b) & (PERM.kind == "grup") & (PERM.name == _g)][_met + "_sd"].iloc[0]
                  for _b in BAND_NAMES]
            _ax.bar(_x + (_gi - 2) * _wd, _v, _wd, yerr=_e, color=GROUP_COLOR[_g], label=GROUP_LABEL[_g],
                    error_kw={"elinewidth": 1, "capsize": 0})
        _ax.set_xticks(_x, [BAND_LABEL[_b] for _b in BAND_NAMES])
        _ax.set_title(_lab)
        _ax.axhline(0, color="#52514e", lw=0.8)
    _axes[0].legend(loc="upper right", fontsize=8)
    _fig.suptitle("Permutació per grups de variables (GB b1, mostra ponderada del test)", x=0.01, ha="left",
                  fontsize=11, fontweight="bold")
    _fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _fig.savefig(FIG_DIR / "interp_permutacio_grups.png", dpi=150, bbox_inches="tight")

    _tab = (PERM[PERM.kind == "grup"].pivot(index="name", columns="band", values=["drop_recall", "drop_pr_auc"])
            .reindex(GROUPS).round(3))
    _tab.columns = [f"{_m.replace('drop_', 'Δ ')} {_b}" for _m, _b in _tab.columns]
    _base = PERM[PERM.kind == "grup"].groupby("band", sort=False)[["base_recall", "base_pr_auc"]].first().round(3)
    mo.vstack([_fig, mo.md(f"Model intacte a la mostra: " + "; ".join(
        f"{_b} recall@1 % {_base.loc[_b, 'base_recall']}, PR-AUC {_base.loc[_b, 'base_pr_auc']}"
        for _b in BAND_NAMES) + f". Temps de la permutació: {PERM_SECONDS} s."), _tab])
    return


@app.cell
def _(BAND_LABEL, BAND_NAMES, FIG_DIR, GROUP_COLOR, N_TOP_FEATURES, PERM, mo, plt):
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for _ax, _b in zip(_axes, BAND_NAMES):
        _d = (PERM[(PERM.band == _b) & (PERM.kind == "variable")]
              .sort_values("drop_recall", ascending=False).head(N_TOP_FEATURES).iloc[::-1])
        _ax.barh(_d.name, _d.drop_recall, xerr=_d.drop_recall_sd, color=[GROUP_COLOR[g] for g in _d.group],
                 error_kw={"elinewidth": 1})
        _ax.set_title(BAND_LABEL[_b])
        _ax.set_xlabel("Caiguda del recall@1 %")
        _ax.tick_params(axis="y", labelsize=8)
        _ax.axvline(0, color="#52514e", lw=0.8)
    _fig.suptitle(f"Permutació de les {N_TOP_FEATURES} variables amb més |SHAP| de cada franja (color = grup)",
                  x=0.01, ha="left", fontsize=11, fontweight="bold")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "interp_permutacio_variables.png", dpi=150, bbox_inches="tight")
    _top = {_b: PERM[(PERM.band == _b) & (PERM.kind == "variable")].sort_values("drop_recall", ascending=False)
            .head(N_TOP_FEATURES)[["name", "group", "drop_recall", "drop_pr_auc"]].round(4).reset_index(drop=True)
            for _b in BAND_NAMES}
    mo.vstack([_fig, mo.ui.tabs({_b: _top[_b] for _b in BAND_NAMES})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. SHAP

    **Per què no `shap.TreeExplainer(model)` directament.** `shap` 0.54 llegeix els arbres de
    `HistGradientBoostingClassifier` però **ignora les particions categòriques** (model i
    fabricant) i **no té en compte que scikit-learn reordena les columnes** (les categòriques
    primer) abans de construir els arbres. Amb aquest model, les aportacions no sumen la predicció
    (comprovat amb un model de joguina: errors de fins a 6 unitats de logit). Per això el notebook
    converteix cada arbre al format genèric de `shap` (diccionari de nodes): les particions
    numèriques es copien tal qual i cada partició categòrica es converteix en una variable
    auxiliar 0/1 («la categoria és al costat esquerre»), les aportacions de les quals se sumen
    després a la variable original. Es fa servir **TreeSHAP exacte amb dependència del camí**
    (`tree_path_dependent`, la distribució de fons és la de les files d'entrenament de cada
    node), en escala de **logit**. Es comprova que, per a cada fila, el valor base més la suma de
    les aportacions és igual a la sortida del model. La correcció amb π només desplaça el logit
    ($\log \pi$), així que no canvia les aportacions.

    **Mostres.** (a) i (c): per franja, tots els positius del conjunt d'avaluació i 20.000
    negatius a l'atzar, ponderats per representar el test. (b) i (d): **totes les alertes** de la
    franja (1 % superior de cada data entre totes les files del test, unes 3.400 per data).
    """)
    return


@app.cell
def _(np, shap):
    def hgb_shap_trees(model):
        """shap 'dict' trees for a fitted HistGradientBoostingClassifier (binary). Works in the
        column order of model._preprocess_X (categorical first). Each categorical split becomes an
        auxiliary 0/1 feature (0 = category in the left bitset), appended after the real columns."""
        ncols = model.n_features_in_
        synth, trees = {}, []
        for it in model._predictors:
            pr = it[0]
            nd = pr.nodes
            leaf = nd["is_leaf"] == 1
            feat = nd["feature_idx"].astype(np.int64).copy()
            thr = nd["num_threshold"].astype(np.float64).copy()
            for i in np.flatnonzero((nd["is_categorical"] == 1) & ~leaf):
                bits = pr.raw_left_cat_bitsets[nd["bitset_idx"][i]]
                feat[i] = synth.setdefault((int(feat[i]), bits.tobytes()), ncols + len(synth))
                thr[i] = 0.5
            left, right = nd["left"].astype(np.int64), nd["right"].astype(np.int64)
            trees.append({"children_left": np.where(leaf, -1, left), "children_right": np.where(leaf, -1, right),
                          "children_default": np.where(leaf, -1, np.where(nd["missing_go_to_left"] == 1, left, right)),
                          "features": np.where(leaf, -2, feat), "thresholds": np.where(leaf, 0.0, thr),
                          "values": nd["value"].astype(np.float64)[:, None],
                          "node_sample_weight": nd["count"].astype(np.float64)})
        return trees, synth

    def transformed_order(model):
        """Original column index of each column of model._preprocess_X(X)."""
        if model._preprocessor is None:
            return np.arange(model.n_features_in_)
        order = []
        for name, _tr, cols in model._preprocessor.transformers_:
            if name == "remainder":
                continue
            order.extend(np.flatnonzero(cols) if np.asarray(cols).dtype == bool else cols)
        assert sorted(order) == list(range(model.n_features_in_))
        return np.asarray(order)

    def expand_synth(Xt, synth):
        cols = [Xt]
        for (f, bits_b), _j in sorted(synth.items(), key=lambda kv: kv[1]):
            bits = np.frombuffer(bits_b, np.uint32)
            v = Xt[:, f]
            ok = ~np.isnan(v)
            vi = np.where(ok, v, 0).astype(np.int64)
            member = (bits[vi // 32] >> (vi % 32).astype(np.uint32)) & 1
            cols.append(np.where(ok, np.where(member == 1, 0.0, 1.0), np.nan)[:, None])
        return np.hstack(cols)

    def hgb_shap(model, X, chunk=10_000):
        """Exact path-dependent TreeSHAP (logit) of a HistGradientBoostingClassifier.
        Returns (phi n x p in the original column order, base value). Checks local accuracy."""
        trees, synth = hgb_shap_trees(model)
        base0 = float(np.ravel(model._baseline_prediction)[0])
        explainer = shap.TreeExplainer({"trees": trees, "base_offset": base0, "tree_output": "raw_value",
                                        "objective": "binary_crossentropy", "input_dtype": np.float64,
                                        "internal_dtype": np.float64},
                                       feature_perturbation="tree_path_dependent", model_output="raw")
        order = transformed_order(model)
        ncols = model.n_features_in_
        owner = np.r_[np.arange(ncols), [f for (f, _b), _j in sorted(synth.items(), key=lambda kv: kv[1])]]
        phi = np.empty((len(X), ncols))
        for s in range(0, len(X), chunk):
            Xt = model._preprocess_X(X[s:s + chunk], reset=False).astype(np.float64)
            sv = explainer.shap_values(expand_synth(Xt, synth))
            pt = np.zeros((len(Xt), ncols))
            np.add.at(pt.T, owner, sv.T)                 # auxiliary columns -> their categorical
            phi[s:s + len(Xt), order] = pt
        base = float(np.ravel(explainer.expected_value)[0])
        raw = model._raw_predict(X).ravel()
        err = float(np.abs(phi.sum(axis=1) + base - raw).max())
        assert err < 1e-6, err
        return phi, base, err, len(synth)

    return (hgb_shap,)


@app.cell
def _(BAND_NAMES, EVAL, FEATURES, H_COL, N_JOBS, SEED, SHAP_NEG_PER_BAND, bundle, hgb_shap, np, pd, sample, threadpool_limits, time):
    def shap_band(bi, b):
        rows, y, w = EVAL[b]
        rng = np.random.default_rng([SEED, 100 + bi])
        neg = np.flatnonzero(y == 0)
        pick = np.sort(rng.choice(neg, size=min(SHAP_NEG_PER_BAND, len(neg)), replace=False))
        pop = np.r_[np.flatnonzero(y == 1), pick]
        w_pop = np.r_[np.ones(int((y == 1).sum())), np.full(len(pick), w[neg].sum() / len(pick))]
        pop_rows = rows[pop]
        alert_rows = np.flatnonzero(sample[f"alert_{b}"].to_numpy())
        all_rows = np.union1d(pop_rows, alert_rows)
        X = sample[FEATURES].to_numpy(np.float32)[all_rows]
        phi, base, err, n_aux = hgb_shap(bundle["models"][b], X)
        frame = pd.DataFrame(phi, columns=FEATURES)
        frame.insert(0, "row", all_rows)
        pos_of = pd.Series(np.arange(len(all_rows)), index=all_rows)
        return {"phi": frame, "base": base, "err": err, "n_aux": n_aux,
                "pop": pos_of[pop_rows].to_numpy(), "w_pop": w_pop, "y_pop": y[pop],
                "alert": pos_of[alert_rows].to_numpy(), "h_col": H_COL[b]}

    _t0 = time.time()
    with threadpool_limits(limits=N_JOBS):
        SHAP = {_b: shap_band(_bi, _b) for _bi, _b in enumerate(BAND_NAMES)}
    SHAP_SECONDS = round(time.time() - _t0)
    return SHAP, SHAP_SECONDS


@app.cell
def _(BAND_NAMES, FEATURES, GROUPS, GROUP_OF, SHAP, SHAP_SECONDS, mo, np, pd):
    def group_sums(phi_frame):
        return pd.DataFrame({g: phi_frame[[c for c in FEATURES if GROUP_OF[c] == g]].sum(axis=1)
                             for g in GROUPS})

    GSUM = {_b: group_sums(SHAP[_b]["phi"]) for _b in BAND_NAMES}
    mo.md(f"SHAP calculat en {SHAP_SECONDS} s: " + "; ".join(
        f"{_b} {len(SHAP[_b]['phi'])} files, {SHAP[_b]['n_aux']} variables auxiliars categòriques, "
        f"error màxim de suma {SHAP[_b]['err']:.1e}" for _b in BAND_NAMES)
        + ". Aportació d'un grup = suma de les aportacions de les seves variables.")
    return (GSUM,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3a. Aportació mitjana |SHAP| per grup i franja

    Per a cada fila, l'aportació d'un grup és la suma de les aportacions de les seves variables
    (en logit); es fa la mitjana del valor absolut, ponderada per representar el test. Es mostra
    també només sobre les files que fallen a la franja.
    """)
    return


@app.cell
def _(BAND_LABEL, BAND_NAMES, FIG_DIR, GROUPS, GROUP_COLOR, GROUP_LABEL, GSUM, RESULT_DIR, SHAP, mo, np, pd, plt):
    _rows = []
    for _b in BAND_NAMES:
        _s = SHAP[_b]
        _g = GSUM[_b].to_numpy()[_s["pop"]]
        for _who, _mask in (("test (ponderat)", np.ones(len(_g), bool)), ("positius", _s["y_pop"] == 1)):
            _w = _s["w_pop"][_mask]
            _m = (np.abs(_g[_mask]) * _w[:, None]).sum(axis=0) / _w.sum()
            for _gi, _gr in enumerate(GROUPS):
                _rows.append({"band": _b, "population": _who, "group": _gr, "mean_abs_shap": _m[_gi],
                              "share": _m[_gi] / _m.sum(),
                              "mean_shap": float((_g[_mask][:, _gi] * _w).sum() / _w.sum())})
    SHAP_GROUPS = pd.DataFrame(_rows)
    SHAP_GROUPS.to_csv(RESULT_DIR / "shap_grups.csv", index=False)

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    _x = np.arange(len(BAND_NAMES))
    for _ax, _who in zip(_axes, ["test (ponderat)", "positius"]):
        _bottom = np.zeros(len(BAND_NAMES))
        for _gr in GROUPS:
            _v = np.array([SHAP_GROUPS[(SHAP_GROUPS.band == _b) & (SHAP_GROUPS.population == _who)
                                       & (SHAP_GROUPS.group == _gr)].share.iloc[0] for _b in BAND_NAMES])
            _ax.bar(_x, _v, 0.6, bottom=_bottom, color=GROUP_COLOR[_gr], label=GROUP_LABEL[_gr])
            for _xi, (_bt, _vv) in enumerate(zip(_bottom, _v)):
                if _vv > 0.06:
                    _ax.text(_xi, _bt + _vv / 2, f"{_vv * 100:.0f} %", ha="center", va="center", fontsize=8,
                             color="white")
            _bottom += _v
        _ax.set_xticks(_x, [BAND_LABEL[_b] for _b in BAND_NAMES])
        _ax.set_ylim(0, 1)
        _ax.set_title(f"Part de la mitjana |SHAP| · {_who}")
    _axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "interp_shap_grups_franja.png", dpi=150, bbox_inches="tight")

    _tab = SHAP_GROUPS.pivot_table(index=["population", "group"], columns="band", values="mean_abs_shap",
                                   sort=False)[BAND_NAMES].round(3)
    mo.vstack([_fig, mo.md("Mitjana |SHAP| del grup (logit):"), _tab])
    return (SHAP_GROUPS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3b. D'on surt el risc de les alertes

    Per a cada alerta (1 % superior de la seva data), el logit del model és el valor base més la
    suma de les aportacions. Es compara l'aportació de **G2 + G3** (comptadors d'error i els seus
    canvis) amb la de **la resta** (G0 + G1 + GO). «Alerta neta» = cap dels cinc comptadors
    d'error > 0 el dia L.
    """)
    return


@app.cell
def _(BAND_NAMES, FEATURES, GSUM, RESULT_DIR, SHAP, cvm, mo, np, pd, sample):
    _err_cols = [f"smart_{i}_raw" for i in cvm.ERR]
    _rows = []
    for _b in BAND_NAMES:
        _s = SHAP[_b]
        _g = GSUM[_b].iloc[_s["alert"]]
        _srow = _s["phi"]["row"].to_numpy()[_s["alert"]]
        _clean = (np.nan_to_num(sample[_err_cols].to_numpy()[_srow]) <= 0).all(axis=1)
        _y = sample[_b].to_numpy()[_srow]
        _rule = (_g["G2"] + _g["G3"]).to_numpy()
        _rest = (_g["G0"] + _g["G1"] + _g["GO"]).to_numpy()
        for _who, _m in (("totes", np.ones(len(_g), bool)), ("amb errors", ~_clean), ("netes", _clean),
                         ("encerts (y=1)", _y == 1), ("encerts nets", (_y == 1) & _clean),
                         ("falsos positius (y=0)", _y == 0)):
            if not _m.any():
                continue
            _tot = _rule[_m] + _rest[_m]
            _rows.append({"band": _b, "alerts": _who, "n": int(_m.sum()), "share_of_alerts": _m.mean(),
                          "logit_base": _s["base"], "mean_G2G3": _rule[_m].mean(), "mean_rest": _rest[_m].mean(),
                          "share_G2G3_of_increase": _rule[_m].sum() / _tot.sum(),
                          "pct_G2G3_gt_rest": float((_rule[_m] > _rest[_m]).mean()),
                          "pct_rest_gt_half": float((_rest[_m] > 0.5 * _tot).mean()),
                          **{f"mean_{g}": _g[g].to_numpy()[_m].mean() for g in ["G0", "G1", "GO", "G2", "G3"]}})
    ALERT_SHAP = pd.DataFrame(_rows)
    ALERT_SHAP.to_csv(RESULT_DIR / "shap_alertes.csv", index=False)
    _show = ALERT_SHAP.copy()
    for _c in ["share_of_alerts", "share_G2G3_of_increase", "pct_G2G3_gt_rest", "pct_rest_gt_half"]:
        _show[_c] = (_show[_c] * 100).round(1)
    mo.vstack([mo.md("Aportacions mitjanes en logit; percentatges en %. `share_G2G3_of_increase` = "
                     "part de la pujada total del logit sobre el valor base que ve de G2 + G3; "
                     "`pct_G2G3_gt_rest` = % d'alertes on G2 + G3 aporta més que la resta."),
               _show.round(3)])
    return (ALERT_SHAP,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3c. Variables principals

    Barres: mitjana |SHAP| ponderada de les 15 variables principals a cada franja (color = grup).
    Beeswarm: franja (7, 30] dies, sobre la mateixa mostra (positius i negatius sense ponderar,
    per veure també la cua de risc); el color és el valor de la variable (escala log1p per als
    SMART; model i fabricant són codis sense ordre).
    """)
    return


@app.cell
def _(BAND_LABEL, BAND_NAMES, FEATURES, FIG_DIR, GROUP_COLOR, GROUP_OF, N_TOP_FEATURES, SHAP, np, pd, plt):
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 4.6))
    _imp = {}
    for _ax, _b in zip(_axes, BAND_NAMES):
        _s = SHAP[_b]
        _phi = _s["phi"][FEATURES].to_numpy()[_s["pop"]]
        _m = pd.Series((np.abs(_phi) * _s["w_pop"][:, None]).sum(axis=0) / _s["w_pop"].sum(), index=FEATURES)
        _imp[_b] = _m
        _d = _m.sort_values(ascending=False).head(N_TOP_FEATURES).iloc[::-1]
        _ax.barh(_d.index, _d.values, color=[GROUP_COLOR[GROUP_OF[c]] for c in _d.index])
        _ax.set_title(BAND_LABEL[_b])
        _ax.set_xlabel("Mitjana |SHAP| (logit)")
        _ax.tick_params(axis="y", labelsize=8)
    _fig.suptitle("Variables principals segons SHAP (test ponderat; color = grup)", x=0.01, ha="left",
                  fontsize=11, fontweight="bold")
    _fig.tight_layout()
    _fig.savefig(FIG_DIR / "interp_shap_variables.png", dpi=150, bbox_inches="tight")
    _fig
    return


@app.cell
def _(FEATURES, FIG_DIR, SHAP, plt, sample, shap):
    _s = SHAP["b_7_30"]
    _rows = _s["phi"]["row"].to_numpy()[_s["pop"]]
    _expl = shap.Explanation(values=_s["phi"][FEATURES].to_numpy()[_s["pop"]], base_values=_s["base"],
                             data=sample[FEATURES].to_numpy()[_rows], feature_names=FEATURES)
    plt.figure()
    shap.plots.beeswarm(_expl, max_display=16, show=False)
    _fig = plt.gcf()
    _fig.set_size_inches(8, 6)
    _fig.axes[0].set_title("Beeswarm SHAP · franja (7, 30] dies", loc="left")
    _fig.savefig(FIG_DIR / "interp_shap_beeswarm_b_7_30.png", dpi=150, bbox_inches="tight")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3d. Quatre alertes reals explicades (franja (7, 30] dies)

    Alertes del test a la franja (7, 30]: (1) una fallada amb comptadors d'error (la d'h
    mediana), (2) la fallada neta (cap comptador d'error > 0 el dia L) detectada amb més risc,
    (3) el fals positiu amb més risc i (4) el fals positiu net amb més risc. Escala: logit
    corregit amb π (el valor base inclou $\log\pi$); els valors de les variables es mostren en
    unitats originals.
    """)
    return


@app.cell
def _(BAND_NAMES, FEATURES, SHAP, bundle, cvm, np, sample):
    def display_values(rows):
        """Feature values in original units for the waterfall labels."""
        X = sample[FEATURES].to_numpy(np.float64)[rows].copy()
        for j, c in enumerate(FEATURES):
            if c in cvm.LOG_FEATURES:
                X[:, j] = np.sign(X[:, j]) * np.expm1(np.abs(X[:, j]))
        out = X.astype(object)
        jm, jf = FEATURES.index("model"), FEATURES.index("manufacturer")
        for i in range(len(rows)):
            out[i, jm] = bundle["model_levels"][int(X[i, jm])]
            out[i, jf] = bundle["manufacturer_names"][int(X[i, jf])]
        return out

    def pick_cases(b="b_7_30"):
        s = SHAP[b]
        srow = s["phi"]["row"].to_numpy()[s["alert"]]
        err = [f"smart_{i}_raw" for i in cvm.ERR]
        clean = (np.nan_to_num(sample[err].to_numpy()[srow]) <= 0).all(axis=1)
        y = sample[b].to_numpy()[srow]
        h = sample[s["h_col"]].to_numpy()[srow]
        cases = []
        tp_err = np.flatnonzero((y == 1) & ~clean)
        if len(tp_err):
            cases.append(("Fallada amb errors (h mediana)", tp_err[np.argsort(h[tp_err])[len(tp_err) // 2]]))
        for name, m in (("Fallada neta detectada", (y == 1) & clean), ("Fals positiu", y == 0),
                        ("Fals positiu net", (y == 0) & clean)):
            idx = np.flatnonzero(m)
            if len(idx):
                cases.append((name, idx[np.argmax(h[idx])]))
        return [(name, s["alert"][i], srow[i]) for name, i in cases]

    CASES = pick_cases()
    assert "b_7_30" in BAND_NAMES
    return CASES, display_values


@app.cell
def _(CASES, FEATURES, FIG_DIR, SHAP, bundle, cvm, display_values, mo, np, plt, sample, shap, timedelta):
    _s = SHAP["b_7_30"]
    _log_pi = float(np.log(bundle["pi"]["b_7_30"]))
    _figs = []
    for _ci, (_name, _pos, _row) in enumerate(CASES):
        _phi = _s["phi"][FEATURES].to_numpy()[_pos]
        _h = float(sample[_s["h_col"]].iloc[_row])
        _y = sample["b_7_30"].iloc[_row]
        _expl = shap.Explanation(values=_phi, base_values=_s["base"] + _log_pi,
                                 data=display_values(np.array([_row]))[0], feature_names=FEATURES)
        plt.figure()
        shap.plots.waterfall(_expl, max_display=12, show=False)
        _fig = plt.gcf()
        _fig.set_size_inches(8, 4.8)
        _date = cvm.DAY0 + timedelta(int(sample.day.iloc[_row]))
        _fig.axes[0].set_title(f"{_ci + 1}. {_name} · {sample.serial_number.iloc[_row]} · L = {_date} · "
                               f"h = {_h:.3f} · y = {int(_y)}", loc="left", fontsize=9.5)
        _fig.savefig(FIG_DIR / f"interp_shap_alerta_{_ci + 1}.png", dpi=150, bbox_inches="tight")
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(ALERT_SHAP, PERM, SHAP_GROUPS, mo):
    def _f(v, nd=2):
        return f"{v:.{nd}f}".replace(".", ",")

    def _perm(b, g, met="drop_recall"):
        return PERM[(PERM.band == b) & (PERM.kind == "grup") & (PERM.name == g)][met].iloc[0]

    def _share(b, g, who="test (ponderat)"):
        return SHAP_GROUPS[(SHAP_GROUPS.band == b) & (SHAP_GROUPS.population == who)
                           & (SHAP_GROUPS.group == g)].share.iloc[0]

    def _alert(b, who, col):
        return ALERT_SHAP[(ALERT_SHAP.band == b) & (ALERT_SHAP.alerts == who)][col].iloc[0]

    _bands = ["b_0_7", "b_7_30", "b_30_60"]
    _lines = []
    for _b in _bands:
        _lines.append(
            f"| {_b} | {_f(_perm(_b, 'G2') * 100, 1)} / {_f(_perm(_b, 'G3') * 100, 1)} | "
            f"{_f(_perm(_b, 'G0') * 100, 1)} / {_f(_perm(_b, 'G1') * 100, 1)} / {_f(_perm(_b, 'GO') * 100, 1)} | "
            f"{_f((_share(_b, 'G2') + _share(_b, 'G3')) * 100, 0)} % | "
            f"{_f((_share(_b, 'G2', 'positius') + _share(_b, 'G3', 'positius')) * 100, 0)} % | "
            f"{_f(_alert(_b, 'totes', 'share_G2G3_of_increase') * 100, 0)} % | "
            f"{_f(_alert(_b, 'netes', 'share_of_alerts') * 100, 0) if (ALERT_SHAP.band.eq(_b) & ALERT_SHAP.alerts.eq('netes')).any() else '0'} % |")
    mo.md(
        "### Resum numèric\n\n"
        "| Franja | Permutació: caiguda recall@1 % (punts) G2 / G3 | G0 / G1 / GO | "
        "Part |SHAP| G2+G3 (test) | (positius) | Part del logit de les alertes de G2+G3 | Alertes netes |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n" + "\n".join(_lines)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Conclusions

    Les xifres d'aquest text són de la primera execució completa (1-12-2026, permutació amb el
    10 % dels discs i les 44 variables); la taula de sobre es recalcula a cada execució i pot
    moure's unes dècimes de punt.

    1. **El model que es presenta és sobretot la regla de Backblaze, ampliada.** Permutar els
       comptadors d'error fa caure el recall@1 % molt més que qualsevol altre grup: G2 22 / 20 /
       25 punts i G3 20 / 16 / 17 punts (franges 0–7, 7–30 i 30–60 dies; recall de partida
       64 / 59 / 49 %), contra 1–10 punts per a G0, G1 i GO. A la PR-AUC, el grup que més pesa és
       G3 (els canvis recents). Les variables soles més importants són `smart_197_raw` (sectors
       pendents), els canvis a 30 dies de 197 i 187 i `smart_5_raw`.
    2. **SHAP diu el mateix des de l'altre costat.** Entre els discs que fallen, G2 + G3 fan el
       73 / 69 / 74 % de la mitjana |SHAP|. A les **alertes** (1 % superior de cada data), el
       75 / 82 / 88 % de la pujada del logit sobre el valor base ve de G2 + G3, i a més del
       83 / 91 / 96 % de les alertes G2 + G3 hi aporten més que tota la resta junta.
    3. **Els comptadors no pesen menys a 60 dies; canvia quins.** A les franges llunyanes el pes
       passa dels canvis recents (G3: 45 → 37 % de la |SHAP| dels positius) al nivell acumulat
       (G2: 28 → 37 %), i el senyal operatiu (GO: dies absent, dies des que torna) s'esvaeix
       (13 → 5 %): les absències avisen d'una fallada imminent, no d'una de d'aquí a dos mesos.
       Sobre tot el test (sobretot discs sans), el grup amb més |SHAP| és G0 (29–37 %): el model
       i l'edat fixen el nivell de risc de base de cada disc, però gairebé no decideixen alertes.
    4. **El que no és la regla.** El model de disc (G0) és la segona font: permutar-lo costa
       5–10 punts de recall, i `model` és la variable sola més important a 7–30 dies. Les
       alertes **netes** (cap comptador d'error > 0) són el 18 / 4 / 1 % de les alertes, i en
       elles el 80 % del logit ve de G0, G1 i GO; gairebé totes són falsos positius, i les
       fallades netes detectades són molt poques (vegeu la taula d'alertes i el cas 2). És
       coherent amb el notebook 06: el GB detecta el 76–84 % dels positius amb errors i només
       el 2–11 % dels nets.
    5. **Enllaç amb E1.** A la prova ràpida d'E1 (escala de variables, en curs al homelab), el
       model amb només G2 + G3 feia gairebé el mateix que amb totes les variables. La permutació
       ho confirma: la gran majoria del rendiment es perd quan es trenquen G2 o G3. Que permutar
       G0 també costi uns punts no ho contradiu: la permutació mesura de què **depèn aquest
       model** (que fa servir el model de disc per interpretar els comptadors), mentre que E1
       mesura quina **informació nova** aporta cada grup; un model sense G0 pot recuperar gran
       part d'aquest senyal amb els comptadors mateixos.
    6. **Reserva.** Backblaze declara fallat un disc en part mirant SMART 5, 187, 188, 197 i 198.
       Que el model visqui d'aquests comptadors vol dir que, en bona part, **anticipa la decisió
       de retirada de Backblaze**, no necessàriament la fallada física. Per a l'aplicació
       (manteniment amb pressupost d'alertes) continua sent útil, perquè ordena millor que la
       regla sola (+16–17 punts sobre R2 al test), però el mèrit s'ha de llegir així.

    **Límits.** (i) Les variables correlacionades es reparteixen el mèrit (el nivell d'un
    comptador i quant ha pujat porten la mateixa informació; permutar-ne una sola subestima la
    importància, i SHAP la reparteix de manera arbitrària entre elles): per això les conclusions
    es donen per **grups**. (ii) SHAP i la permutació expliquen **el model**, no per què fallen
    els discs. (iii) TreeSHAP amb dependència del camí fa servir la distribució de les files
    d'entrenament de cada node (amb el 15 % dels negatius i tots els positius), i les
    particions categòriques es tracten com a variables auxiliars que se sumen a model o
    fabricant. (iv) Les mètriques de la permutació surten d'una mostra ponderada: el recall@1 %
    de partida és ~1 punt més baix que a tot el test (taula de la secció 1); les caigudes
    comparen el model amb ell mateix sobre la mateixa mostra. (v) Les alertes de la secció 3 són
    per franja (`h_k`), no per a la probabilitat acumulada.
    """)
    return


if __name__ == "__main__":
    app.run()
