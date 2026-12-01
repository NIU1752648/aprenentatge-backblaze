import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import importlib.util
    import json
    import sys
    from datetime import date
    from pathlib import Path

    import marimo as mo
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    return (
        FixedLocator,
        FuncFormatter,
        NullLocator,
        Path,
        date,
        ds,
        importlib,
        json,
        mdates,
        mo,
        np,
        pa,
        pc,
        pd,
        plt,
        pq,
        sys,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 06 · Resultats finals al test separat en el temps

    Resultats de `scripts/test_eval.py`, executat l'1-12-2026 (23 min, pic de 7,8 GB). Els models són
    les configuracions 1-DE de la validació creuada (notebook 05), reentrenades amb **totes** les
    dates de desenvolupament (etiquetes estrictes al 16-11-2025, tots els positius i el 15 % dels
    discs negatius) i avaluades **un sol cop** a les 17 dates de test (7-1-2026 … 29-4-2026).

    - **Models:** gradient boosting (GB) i logística L2 (LR), cadascun amb dues formulacions:
      **a** (un model per horitzó acumulat) i **b1** (un model per franja 0–7, 7–30 i 30–60 dies i
      probabilitat acumulada $1 - \prod_k (1 - h_k)$). A 7 dies, a i b1 són el mateix model.
    - **Regles sense aprenentatge:** R1 (nombre de comptadors d'error > 0, la regla de Backblaze),
      R2 (nombre de comptadors que han pujat en 7 dies), R3 (suma de `log1p` dels comptadors) i la
      taxa per model i edat. La millor regla de cada horitzó es tria amb el desenvolupament (sempre R2).
    - **Mètriques:** recall i precisió amb un pressupost d'alertes per dimecres (l'1 % dels discs de
      més risc de cada data), PR-AUC i ROC-AUC. Intervals de confiança del 95 % amb **bootstrap per
      disc aparellat** (1.000 rèpliques), només per a recall@1 % i PR-AUC.

    El notebook llegeix `out/test/` (CSV, JSON, log i els parquet de prediccions), `out/cv/` i, per a
    la secció 5, només unes quantes columnes de `out/landmarks/` amb `pyarrow.dataset`. Es pot passar
    un altre directori base amb `-- --data <dir>` (el que conté `out/` i `data/`).

    **Les xifres dels comentaris escrits a mà corresponen a l'execució de l'1-12-2026.** Les taules i
    figures es recalculen, però si es torna a executar `test_eval.py` cal revisar el text.

    **Random forest (bloc 3):** s'afegeix amb `test_eval.py ... --models gb,lr,rf` sobre el mateix
    `out/test/` (GB i logística no es tornen a ajustar). **Només formulació b1** (franges i
    acumulat), per limitar el temps: no hi ha «RF · a». Quan hi és, surt a les taules i figures; els
    comentaris escrits a mà només parlen de GB i logística.
    """)
    return


@app.cell
def _(HAS_RF, mo):
    mo.callout(mo.md("Hi ha resultats del **random forest** al test: surt a les taules i figures."),
               kind="success") if HAS_RF else mo.callout(mo.md(
        "**Encara no hi ha resultats del random forest** a `out/test/` (cal executar "
        "`cv_models.py --models rf` i després `test_eval.py --models gb,lr,rf` al homelab). "
        "El notebook mostra només GB, logística i les regles."), kind="warn")
    return


@app.cell
def _(Path, json, mo, pd):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    TEST = BASE / "out" / "test"
    CV = BASE / "out" / "cv"
    metrics = pd.read_csv(TEST / "test_metrics.csv")
    by_date = pd.read_csv(TEST / "test_metrics_by_date.csv", parse_dates=["date"])
    boot = pd.read_csv(TEST / "test_bootstrap_ci.csv")
    base_sel = pd.read_csv(TEST / "baselines_dev_selection.csv")
    e4_test = pd.read_csv(TEST / "e4_test.csv")
    fits = pd.read_csv(TEST / "fits.csv")
    run_info = json.loads((TEST / "run_info.json").read_text(encoding="utf-8"))
    cv_summary = pd.read_csv(CV / "cv_summary.csv")
    cv_budget = pd.read_csv(CV / "budget_curve.csv")
    cv_run_info = json.loads((CV / "run_info.json").read_text(encoding="utf-8"))

    H = [7, 30, 60]
    HORIZONS = [f"y_{h}" for h in H]
    SEGMENTS = ["all", "new_drives", "from_2026-01-21"]
    SEGMENT_LABEL = {"all": "Tot el test", "new_drives": "Discs nous",
                     "from_2026-01-21": "Des del 21-1-2026"}
    TARGET_LABEL = {"y_7": "Falla en ≤ 7 dies", "y_30": "Falla en ≤ 30 dies",
                    "y_60": "Falla en ≤ 60 dies"}
    SCORER_LABEL = {"gb_a": "GB · a", "gb_b1": "GB · b1", "lr_a": "Logística · a",
                    "lr_b1": "Logística · b1", "rf_b1": "RF · b1",
                    "R1_regla_backblaze": "R1 · comptadors > 0",
                    "R2_pujada_7d": "R2 · pujada en 7 dies", "R3_suma_log1p": "R3 · suma log1p",
                    "Taxa_model_edat": "Taxa per model i edat"}
    MODEL_NAME = {"gb": "GB", "lr": "Logística", "rf": "Random forest"}
    # rf is added later (test_eval.py --models gb,lr,rf on the same out dir): optional everywhere
    # rf only has formulation b1 (bands): rf_b1, never rf_a
    HAS_RF = bool((metrics.scorer == "rf_b1").any())
    MODELS = ["gb", "lr"] + (["rf"] if HAS_RF else [])
    SCORERS = [_s for _s in SCORER_LABEL if (metrics.scorer == _s).any()]
    # Segments with fewer positive drives than this are flagged as "few positives" in the tables
    # (the script only skips the bootstrap below 20 positive drives).
    FEW_POS_DRIVES = 100
    return (
        BASE,
        CV,
        FEW_POS_DRIVES,
        H,
        HAS_RF,
        HORIZONS,
        MODELS,
        MODEL_NAME,
        SCORERS,
        SCORER_LABEL,
        SEGMENTS,
        SEGMENT_LABEL,
        TARGET_LABEL,
        TEST,
        base_sel,
        boot,
        by_date,
        cv_budget,
        cv_run_info,
        cv_summary,
        e4_test,
        fits,
        metrics,
        run_info,
    )


@app.cell
def _(plt):
    # Same palette and rcParams as notebook 05: GB blue, logistic aqua, rules in neutral inks.
    COLOR = {"gb": "#2a78d6", "lr": "#1baf7a", "rf": "#8a5cd6", "accent": "#eb6834",
             "R1_regla_backblaze": "#8a8984", "R2_pujada_7d": "#0b0b0b"}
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
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 9,
        "font.size": 9.5, "figure.dpi": 110,
    })
    return COLOR, INK, INK2, MUTED, SURFACE


@app.cell
def _(pd):
    def num(v, nd=3):
        """Number with a decimal comma; dash for NaN."""
        return "—" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")

    def with_ci(est, lo, hi, nd=3, scale=1.0):
        """'estimate [low; high]' with decimal commas."""
        if pd.isna(lo):
            return num(est * scale, nd)
        return f"{num(est * scale, nd)} [{num(lo * scale, nd)}; {num(hi * scale, nd)}]"

    return num, with_ci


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
    return cvm, te


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Disseny del test

    Dates de referència setmanals (dimecres). L'entrenament fa servir les 40 dates de
    desenvolupament amb les etiquetes tallades al 16-11-2025; les 8 dates intermèdies (gap) no es
    llegeixen mai. Les etiquetes de test es calculen amb tota la informació fins al 30-6-2026, de
    manera que fins i tot l'última data (29-4-2026) té els 60 dies complets.
    """)
    return


@app.cell
def _(mo, run_info):
    _g = run_info["time_separation"]
    _r = run_info["runs"][-1]
    mo.md(f"""
    | | |
    | --- | --- |
    | Última data d'entrenament | {_g['last_train_landmark']} |
    | Tall de les etiquetes d'entrenament | {_g['train_label_cutoff']} |
    | Primera data de test | {_g['first_test_landmark']} ({len(run_info['test_dates'])} dates, fins al {run_info['test_dates'][-1]}) |
    | Tall de les etiquetes de test | {run_info['settings']['test_label_cutoff']} |
    | Dies de l'última data d'entrenament a la primera de test | **{_g['days_last_train_to_first_test']}** (mínim exigit: {_g['min_gap_days_required']}, l'horitzó més llarg) |
    | Dies del tall d'etiquetes a la primera data de test | **{_g['days_cutoff_to_first_test']}** |
    | Ídem, segment des del 21-1-2026 | **{_g['days_cutoff_to_first_test_without_first_two']}** |
    | Primer dia que miren les variables de test (finestra de `d30`) | {_g['earliest_test_feature_day']} |
    | Execució | {_r['start']} → {_r['end']}, commit `{run_info['git']['commit'][:7]}`, {run_info['bootstrap']['n_boot']} rèpliques bootstrap |
    """.replace("\n    ", "\n"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **63 dies** entre l'última data d'entrenament i la primera de test: cap finestra d'etiqueta
      d'entrenament (L, L+60] arriba a una data de test.
    - **52 dies** entre el tall de les etiquetes (16-11-2025) i la primera data de test. És menys de
      60, però el tall vol dir que l'entrenament no fa servir cap informació posterior al 16-11-2025,
      i cap fallada comptada a l'entrenament pot caure en una finestra d'etiqueta de test (que
      comença el 7-1-2026). El segment **des del 21-1-2026** (sense les dues primeres dates) té 66 dies
      i compleix fins i tot la lectura estricta «tall + 60 ≤ primera data de test». També serveix
      de prova de sensibilitat de les festes (les etiquetes de gener miren cap a un gener–febrer amb
      un 20 % menys de fallades registrades, notebook 01).
    - **Discs nous:** discs que no apareixen a cap data de desenvolupament, és a dir, que el model
      no ha vist mai. És l'avaluació més estricta, però amb pocs positius.
    """)
    return


@app.cell
def _(INK2, MUTED, COLOR, mdates, pd, plt, run_info):
    _dev = pd.to_datetime(run_info["dev_dates"])
    _test = pd.to_datetime(run_info["test_dates"])
    _g = run_info["time_separation"]
    _cut = pd.Timestamp(_g["train_label_cutoff"])
    _end = pd.Timestamp(run_info["settings"]["test_label_cutoff"])
    _fig, _ax = plt.subplots(figsize=(13, 2.4))
    _ax.vlines(_dev, 0.55, 1.45, color=COLOR["gb"], lw=1.4)
    _ax.vlines(_test, 0.55, 1.45, color=COLOR["accent"], lw=1.4)
    _ax.axvspan(_dev[-1], _test[0], color=MUTED, alpha=0.12, lw=0)
    _ax.axvline(_cut, color=INK2, ls="--", lw=1.2)
    _ax.axvline(_end, color=INK2, ls=":", lw=1.2)
    _ax.annotate("", xy=(_test[0], 1.55), xytext=(_dev[-1], 1.55),
                 arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    _ax.text(_dev[-1] + (_test[0] - _dev[-1]) / 2, 1.6, f"{_g['days_last_train_to_first_test']} dies",
             ha="center", fontsize=8.5, color=INK2)
    _ax.text(_dev[len(_dev) // 2], 0.2, "40 dates de desenvolupament (entrenament)", ha="center",
             color=COLOR["gb"], fontsize=9)
    _ax.text(_test[len(_test) // 2], 0.2, "17 dates de test", ha="center", color=COLOR["accent"], fontsize=9)
    _ax.text(_cut, 2.25, " tall d'etiquetes\n 16-11-2025", fontsize=8, color=INK2, va="top")
    _ax.text(_end, 2.25, " fi de les dades\n 30-6-2026", fontsize=8, color=INK2, va="top")
    _ax.set_ylim(0, 2.3)
    _ax.set_yticks([])
    _ax.grid(False)
    _ax.spines["left"].set_visible(False)
    _ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
    _ax.set_xlim(pd.Timestamp("2025-01-20"), pd.Timestamp("2026-07-15"))
    _ax.set_title("Dates de referència: entrenament i test separats més de 60 dies; les 8 dates del mig no es fan servir")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(FEW_POS_DRIVES, H, SEGMENTS, SEGMENT_LABEL, mo, pd, run_info):
    _rows = []
    for _s in SEGMENTS:
        _si = run_info["segments"][_s]
        for _h in H:
            _c = _si[f"y_{_h}"]
            _rows.append({"segment": SEGMENT_LABEL[_s], "horitzó": f"y_{_h}", "files": _si["rows"],
                          "discs": _si["drives"], "files amb etiqueta": _c["known"],
                          "positius (files)": _c["pos"], "discs positius": _c["pos_drives"],
                          "taxa (%)": round(100 * _c["pos"] / _c["known"], 3),
                          "pocs positius": "sí" if _c["pos_drives"] < FEW_POS_DRIVES else ""})
    for _h in H:
        _tc = run_info["target_counts"][f"y_{_h}"]
        _rows.append({"segment": "Desenvolupament (entrenament)", "horitzó": f"y_{_h}", "files": None,
                      "discs": None, "files amb etiqueta": _tc["dev_known"], "positius (files)": _tc["dev_pos"],
                      "discs positius": None, "taxa (%)": round(100 * _tc["dev_pos"] / _tc["dev_known"], 3),
                      "pocs positius": ""})
    segment_counts = pd.DataFrame(_rows)
    mo.vstack([
        mo.md(f"**Files i positius per segment i horitzó.** Un disc que falla és positiu a diverses "
              f"dates (fins a 1, 4 i 8 dates a 7, 30 i 60 dies), per això hi ha més files positives que "
              f"discs positius. Es marquen els segments amb menys de {FEW_POS_DRIVES} discs positius."),
        mo.ui.table(segment_counts, selection=None, page_size=12),
    ])
    return


@app.cell
def _(fits, mo, pd):
    _f = fits.copy()
    _f["train calib. (q / taxa)"] = (_f.train_mean_q / _f.train_pos_rate).round(3)
    _f["reutilitzat"] = _f.reused_from.fillna("")
    _show = _f[["model", "target", "config_id", "n_iter", "n_train", "n_train_pos", "pi", "fit_s",
                "train calib. (q / taxa)", "reutilitzat"]].copy()
    _show["pi"] = _show.pi.round(4)
    mo.vstack([
        mo.md("**Ajustos finals** (`fits.csv`): configuració 1-DE, arbres o iteracions, files d'entrenament "
              "(tots els positius + el 15 % dels discs negatius) i π. `b_0_7` reutilitza l'ajust de `y_7`."),
        mo.ui.table(pd.DataFrame(_show), selection=None, page_size=12),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La taxa de positius del test (0,028 % / 0,125 % / 0,250 %) és molt semblant a la del
    desenvolupament (0,027 % / 0,119 % / 0,235 %), així que els PR-AUC són comparables. Els
    **discs nous** són només un 3 % de les files i tenen 45, 57 i 74 discs positius: els seus
    intervals són amples i s'han de llegir com a indicatius.

    ## 2. Resultats principals amb intervals de confiança

    Per a cada segment, totes les mètriques puntuals i, entre claudàtors, l'IC 95 % del bootstrap per
    disc (només recall@1 % i PR-AUC; la resta no es van remostrejar). La precisió@1 % és la fracció
    d'alertes que acaben en fallada dins de l'horitzó. `*` = millor regla triada amb el
    desenvolupament.
    """)
    return


@app.cell
def _(
    FEW_POS_DRIVES,
    HORIZONS,
    SCORERS,
    SCORER_LABEL,
    SEGMENTS,
    SEGMENT_LABEL,
    boot,
    metrics,
    mo,
    num,
    pd,
    run_info,
    with_ci,
):
    def _main_table(seg):
        _ci = boot[(boot.segment == seg) & (boot.kind == "scorer")].set_index(["target", "name", "metric"])
        _rows = []
        for _t in HORIZONS:
            _best = run_info["best_baseline_dev"][_t]["recall@1%"]
            for _sc in SCORERS:
                _m = metrics[(metrics.segment == seg) & (metrics.target == _t) & (metrics.scorer == _sc)]
                if _m.empty:
                    continue
                _m = _m.iloc[0]

                def _c(metric, _m=_m, _sc=_sc, _t=_t):
                    _k = (_t, _sc, metric)
                    if _k in _ci.index:
                        _r = _ci.loc[_k]
                        return with_ci(_m[metric], _r.ci_low, _r.ci_high)
                    return num(_m[metric])

                _rows.append({"horitzó": _t, "mètode": SCORER_LABEL[_sc] + (" *" if _sc == _best else ""),
                              "recall@0,1 %": num(_m["recall@0.1%"]), "recall@1 % [IC 95 %]": _c("recall@1%"),
                              "precisió@1 %": num(_m["precision@1%"]), "PR-AUC [IC 95 %]": _c("pr_auc"),
                              "ROC-AUC": num(_m["roc_auc"]), "discs positius": int(_m.n_pos_drives)})
        return pd.DataFrame(_rows)

    _tabs = {}
    for _s in SEGMENTS:
        _t = _main_table(_s)
        _few = _t["discs positius"].min() < FEW_POS_DRIVES
        _label = SEGMENT_LABEL[_s] + (" (pocs positius)" if _few else "")
        _note = (mo.callout(mo.md(f"Segment amb pocs positius (menys de {FEW_POS_DRIVES} discs positius a "
                                  "algun horitzó): intervals amples, només indicatiu."), kind="warn")
                 if _few else mo.md(""))
        _tabs[_label] = mo.vstack([_note, mo.ui.table(_t, selection=None, page_size=30)])
    mo.ui.tabs(_tabs)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Diferències aparellades** (en punts percentuals de recall@1 % o de PR-AUC, IC 95 % del
    bootstrap per disc). «Millor regla» és R2 a tots els horitzons. A 7 dies, b1 i a són el mateix
    model i la diferència és exactament 0.
    """)
    return


@app.cell
def _(FEW_POS_DRIVES, HORIZONS, SEGMENTS, SEGMENT_LABEL, boot, mo, pd, with_ci):
    _names = {"gb_a-lr_a": "GB − logística (a)", "gb_b1-lr_b1": "GB − logística (b1)",
              "gb_a-best_baseline": "GB a − millor regla", "gb_b1-best_baseline": "GB b1 − millor regla",
              "lr_b1-best_baseline": "Logística b1 − millor regla",
              "gb_b1-gb_a": "GB b1 − GB a", "lr_b1-lr_a": "Logística b1 − logística a",
              # random forest (only when test_eval.py was run with rf; bands / b1 only)
              "gb_b1-rf_b1": "GB − RF (b1)", "rf_b1-best_baseline": "RF b1 − millor regla"}
    _tabs = {}
    diff_tables = {}
    for _s in SEGMENTS:
        _d = boot[(boot.segment == _s) & (boot.kind == "diff") & boot.name.isin(_names)]
        _rows = []
        for _t in HORIZONS:
            for _n, _lab in _names.items():
                _row = {"horitzó": _t, "comparació": _lab}
                for _mt, _ml in (("recall@1%", "recall@1 %"), ("pr_auc", "PR-AUC")):
                    _r = _d[(_d.target == _t) & (_d.name == _n) & (_d.metric == _mt)]
                    if _r.empty:
                        continue
                    _r = _r.iloc[0]
                    _row[f"Δ {_ml} (punts) [IC 95 %]"] = with_ci(_r.estimate, _r.ci_low, _r.ci_high, 1, 100)
                    _row[f"IC exclou 0 ({_ml})"] = ("sí" if (_r.ci_low > 0 or _r.ci_high < 0) else "no")
                    _row["discs positius"] = int(_r.n_pos_drives)
                if len(_row) > 2:   # comparisons absent from this run (e.g. no rf) are left out
                    _rows.append(_row)
        _t = pd.DataFrame(_rows)
        diff_tables[_s] = _t
        _few = _t["discs positius"].min() < FEW_POS_DRIVES
        _tabs[SEGMENT_LABEL[_s] + (" (pocs positius)" if _few else "")] = mo.ui.table(
            _t, selection=None, page_size=30)
    mo.ui.tabs(_tabs)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Lectura (xifres de l'execució de l'1-12-2026):**

    - **El GB és el millor model també al test.** Amb l'1 % d'alertes per dimecres detecta el
      65 %, el 62 % i el 56 % de les fallades a 7, 30 i 60 dies (GB a; b1 pràcticament igual). La
      precisió a l'1 % és de l'1,8 %, el 7,8 % i el 14,0 %.
    - **GB − logística:** +2,7, +4,9 i +5,4 punts de recall@1 % a 7, 30 i 60 dies, amb IC que
      no inclouen el 0 (tot el test). A 7 dies la diferència és la més petita i la més incerta. En
      PR-AUC la diferència és petita (+0,9 / +1,3 / +2,7 punts) i a 30 dies l'IC toca el 0.
    - **GB − millor regla (R2):** +15,6, +17,2 i +16,2 punts. És la diferència més clara del
      treball: tots els IC són lluny del 0, també al segment des del 21-1-2026.
    - **b1 − a:** dins del soroll a tots els segments (−0,3 punts de recall a tot el test, IC que
      inclouen el 0). b1 no perd rendiment i dona corbes acumulades coherents (secció 6).
    - **Discs nous:** el GB detecta menys (0,51 / 0,47 / 0,39 a 7 / 30 / 60 dies, amb IC de
      ±12–15 punts). Les diferències amb la logística deixen de ser clares a tots els horitzons
      (IC que inclouen o toquen el 0), però el GB continua clarament per sobre de R2. En aquest
      segment R2 és dolenta (0,29 a 30 dies) i R1 i R3 queden a prop del GB (≈ 0,43–0,45 a 30 dies).
      Amb 45–74 discs positius no es pot dir si el model generalitza pitjor als discs no vistos o
      si és soroll.
    - **Des del 21-1-2026:** gairebé idèntic a tot el test; les dues primeres dates (festes) no
      canvien les conclusions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Recall segons el pressupost d'alertes

    Calculada aquí a partir dels parquet de prediccions, igual que `test_eval.py`: per a cada data,
    el k % de discs amb més risc (empats amb crèdit fraccionari) i les fallades detectades
    agregades sobre les 17 dates. Línies contínues: GB b1 i logística b1 al test. Símbols grisos: R1
    i R2 al test. Línia blava fina discontínua: GB b1 a la validació creuada (mitjana dels 3 folds), per
    comparar. La diagonal puntejada són alertes a l'atzar.
    """)
    return


@app.cell
def _(H, HAS_RF, TEST, np, pq):
    def _read(name, cols):
        return pq.read_table(TEST / name, columns=cols)

    _gb_b1 = _read("test_pred_gb_b1.parquet", ["date"] + [f"y_{h}" for h in H] + [f"cum_{h}" for h in H])
    _lr_b1 = _read("test_pred_lr_b1.parquet", ["date"] + [f"cum_{h}" for h in H])
    _gb_a = _read("test_pred_gb_a.parquet", ["date"] + [f"p_{h}" for h in H])
    _base = _read("test_baselines.parquet", ["date", "R1_regla_backblaze", "R2_pujada_7d"])
    _rf_b1 = (_read("test_pred_rf_b1.parquet", ["date"] + [f"cum_{h}" for h in H])
              if HAS_RF and (TEST / "test_pred_rf_b1.parquet").exists() else None)
    # every file is written by test_eval.py from the same test-row order; check it on the dates
    _d0 = _gb_b1["date"]
    for _t in (_lr_b1, _gb_a, _base) + ((_rf_b1,) if _rf_b1 is not None else ()):
        assert _t["date"].equals(_d0)
    _day = (_d0.to_numpy().astype("datetime64[D]") - np.datetime64("2025-01-01")).astype(np.int16)
    test_pred = {"day": _day}
    for _h in H:
        test_pred[f"y_{_h}"] = _gb_b1[f"y_{_h}"].to_numpy(zero_copy_only=False)
        test_pred[("gb_b1", _h)] = _gb_b1[f"cum_{_h}"].to_numpy(zero_copy_only=False)
        test_pred[("lr_b1", _h)] = _lr_b1[f"cum_{_h}"].to_numpy(zero_copy_only=False)
        test_pred[("gb_a", _h)] = _gb_a[f"p_{_h}"].to_numpy(zero_copy_only=False)
        if _rf_b1 is not None:
            test_pred[("rf_b1", _h)] = _rf_b1[f"cum_{_h}"].to_numpy(zero_copy_only=False)
    for _r in ("R1_regla_backblaze", "R2_pujada_7d"):
        test_pred[_r] = _base[_r].to_numpy(zero_copy_only=False)
    budget_scorers = ["gb_b1", "lr_b1"] + (["rf_b1"] if _rf_b1 is not None else []) + [
        "gb_a", "R1_regla_backblaze", "R2_pujada_7d"]
    del _gb_b1, _lr_b1, _gb_a, _base, _rf_b1
    return budget_scorers, test_pred


@app.cell
def _(H, budget_scorers, cvm, metrics, np, pd, test_pred):
    BUDGETS = list(cvm.BUDGETS)
    _rows = []
    for _h in H:
        _y = test_pred[f"y_{_h}"]
        _k = ~np.isnan(_y)
        for _sc in budget_scorers:
            _s = test_pred[(_sc, _h)] if _sc[:2] in ("gb", "lr", "rf") else test_pred[_sc]
            _bm = cvm.budget_metrics(_y[_k], _s[_k], test_pred["day"][_k], BUDGETS)
            for _b, _v in _bm.items():
                _rows.append({"scorer": _sc, "target": f"y_{_h}", "budget_pct": _b,
                              "recall": _v["recall"], "precision": _v["precision"], "alerts": _v["alerts"]})
    budget_test = pd.DataFrame(_rows)
    # consistency with test_eval.py (same function, same rows): recall@1 % must match test_metrics.csv
    _chk = budget_test[budget_test.budget_pct == 1.0].merge(
        metrics[metrics.segment == "all"][["scorer", "target", "recall@1%"]], on=["scorer", "target"])
    # (the parquet holds float32 probabilities: rounding can merge a few near-ties, hence rtol 1e-4)
    assert len(_chk) == len(H) * len(budget_scorers) and np.allclose(
        _chk.recall, _chk["recall@1%"], rtol=1e-4), _chk
    return BUDGETS, budget_test


@app.cell
def _(BUDGETS, FixedLocator, FuncFormatter, MUTED, NullLocator):
    def budget_axis(ax):
        """Log x axis over the alert budgets, labelled in %, with the random-alert diagonal."""
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(BUDGETS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.set_xlim(BUDGETS[0] / 1.3, BUDGETS[-1] * 1.3)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.plot(BUDGETS, [b / 100 for b in BUDGETS], ":", color=MUTED, lw=1.2, zorder=1)

    return (budget_axis,)


@app.cell
def _(
    COLOR,
    HORIZONS,
    SCORER_LABEL,
    SURFACE,
    TARGET_LABEL,
    budget_axis,
    budget_test,
    cv_budget,
    plt,
):
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    _cvb = (cv_budget[(cv_budget.model == "gb") & (cv_budget.formulation == "b1_cum")]
            .groupby(["target", "budget_pct"]).recall.mean().reset_index())
    _mk = {"R1_regla_backblaze": "s", "R2_pujada_7d": "D"}
    for _ax, _t in zip(_axes, HORIZONS):
        budget_axis(_ax)
        _c = _cvb[_cvb.target == _t]
        _ax.plot(_c.budget_pct, _c.recall, "--", color=COLOR["gb"], lw=1.1, alpha=0.8, label="GB b1 · validació creuada")
        for _sc in [s for s in ("gb_b1", "lr_b1", "rf_b1") if (budget_test.scorer == s).any()]:
            _d = budget_test[(budget_test.scorer == _sc) & (budget_test.target == _t)]
            _ax.plot(_d.budget_pct, _d.recall, "-o", color=COLOR[_sc[:2]], ms=4.5, mec=SURFACE, mew=1,
                     label=SCORER_LABEL[_sc] + " · test")
        for _sc, _m in _mk.items():
            _d = budget_test[(budget_test.scorer == _sc) & (budget_test.target == _t)]
            _ax.plot(_d.budget_pct, _d.recall, "-", color=COLOR[_sc], lw=0.9, alpha=0.6)
            _ax.scatter(_d.budget_pct, _d.recall, marker=_m, s=30, color=COLOR[_sc], edgecolor=SURFACE,
                        lw=1, zorder=4, label=SCORER_LABEL[_sc] + " · test")
        _ax.set_title(TARGET_LABEL[_t])
        _ax.set_xlabel("% de discs amb alerta per dimecres")
    _axes[0].set_ylabel("recall (fracció de fallades detectades)")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05))
    _fig.suptitle("Al test, el GB domina a tots els pressupostos i queda per sobre de la seva pròpia validació creuada",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.06, 1, 1))
    _fig
    return


@app.cell
def _(HORIZONS, budget_test, mo, num, pd):
    _d = budget_test[budget_test.target.isin(HORIZONS) & budget_test.scorer.isin(["gb_b1", "R2_pujada_7d"])]
    _p = _d.pivot_table(index=["target", "budget_pct"], columns="scorer", values=["recall", "precision"])
    _rows = []
    for (_t, _b), _r in _p.iterrows():
        _rows.append({"objectiu": _t, "pressupost %": num(_b, 2),
                      "alertes per data (aprox.)": round(_b / 100 * 342_000),
                      "recall GB b1": num(_r[("recall", "gb_b1")]),
                      "precisió GB b1": num(_r[("precision", "gb_b1")], 4),
                      "recall R2": num(_r[("recall", "R2_pujada_7d")]),
                      "precisió R2": num(_r[("precision", "R2_pujada_7d")], 4)})
    mo.vstack([
        mo.md("**Recall i precisió del GB b1 i de R2 al test segons el pressupost.** Unes 342.000 files per "
              "data: l'1 % són unes 3.400 alertes cada dimecres."),
        mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=21),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Les corbes del GB i de la logística no es creuen; el GB és millor a tots els pressupostos.
    - R2 (pujada d'un comptador en 7 dies) satura ràpidament: més enllà de l'1 % gairebé no guanya
      res, perquè la majoria de discs tenen R2 = 0 i queden empatats. El model continua trobant
      fallades fins al 10 %.
    - Amb un pressupost molt petit (0,1 %, unes 340 alertes per dimecres) el GB ja detecta un 31 %
      de les fallades a 7 dies, amb una precisió del 8,7 %.
    - La corba de test del GB queda per sobre de la de la validació creuada a 30 i 60 dies (secció 5).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Estabilitat al llarg del 2026

    Mètriques puntuals per data de test (`test_metrics_by_date.csv`). A 7 dies hi ha només 55–186
    positius per data, així que la recall d'una sola data té un error binomial de ±7–13 punts (franja
    blava: ±1,96 · √(r(1 − r)/n) per al GB). La línia vertical marca el 21-1-2026 (inici del segment
    sense les dues primeres dates).
    """)
    return


@app.cell
def _(
    COLOR,
    HAS_RF,
    HORIZONS,
    INK2,
    MUTED,
    SCORER_LABEL,
    SURFACE,
    TARGET_LABEL,
    by_date,
    mdates,
    np,
    pd,
    plt,
):
    _fig, _axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    _start = pd.Timestamp("2026-01-21")
    _rf = (("rf_b1", "-o"),) if HAS_RF else ()
    for _j, _t in enumerate(HORIZONS):
        _ax = _axes[0, _j]
        for _sc, _st in (("gb_b1", "-o"), ("lr_b1", "-o")) + _rf + (("R2_pujada_7d", "--D"),
                                                                    ("R1_regla_backblaze", ":s")):
            _d = by_date[(by_date.scorer == _sc) & (by_date.target == _t)].sort_values("date")
            _col = COLOR[_sc[:2]] if _sc[:2] in ("gb", "lr", "rf") else COLOR[_sc]
            _ax.plot(_d.date, _d["recall@1%"], _st, color=_col, ms=4, mec=SURFACE, mew=0.8,
                     lw=2 if _sc == "gb_b1" else 1.3, label=SCORER_LABEL[_sc])
            if _sc == "gb_b1":
                _r = _d["recall@1%"].to_numpy()
                _se = 1.96 * np.sqrt(_r * (1 - _r) / _d.n_pos.to_numpy())
                _ax.fill_between(_d.date, _r - _se, _r + _se, color=COLOR["gb"], alpha=0.12, lw=0)
        _ax.axvline(_start, color=MUTED, lw=1)
        _ax.set_ylim(0, 1)
        _ax.set_title(TARGET_LABEL[_t])
        _ax2 = _axes[1, _j]
        _ax2.axhline(1, color=MUTED, lw=1)
        for _sc, _st in (("gb_a", "--"), ("gb_b1", "-o"), ("lr_b1", "-o")) + _rf + (("Taxa_model_edat", ":"),):
            _d = by_date[(by_date.scorer == _sc) & (by_date.target == _t)].sort_values("date")
            _col = COLOR[_sc[:2]] if _sc[:2] in ("gb", "lr", "rf") else INK2
            _ax2.plot(_d.date, _d.calib_ratio, _st, color=_col, ms=4, mec=SURFACE, mew=0.8,
                      lw=2 if _sc == "gb_b1" else 1.2, label=SCORER_LABEL[_sc])
        _ax2.axvline(_start, color=MUTED, lw=1)
        _ax2.set_yscale("log")
        _ax2.set_yticks([0.7, 1, 1.5, 2, 3], ["0,7", "1", "1,5", "2", "3"])
        _ax2.minorticks_off()
        _ax2.xaxis.set_major_locator(mdates.MonthLocator())
        _ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m"))
    _axes[0, 0].set_ylabel("recall@1 % de la data")
    _axes[1, 0].set_ylabel("probabilitat mitjana / taxa observada")
    _axes[0, 0].legend(loc="lower left", fontsize=8)
    _axes[1, 0].legend(loc="upper right", fontsize=8)
    _fig.suptitle("Ordre dels mètodes estable data a data; el GB sobreestima sobretot del gener al març",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0, 1, 0.97))
    _fig
    return


@app.cell
def _(HAS_RF, HORIZONS, SCORER_LABEL, by_date, mo, num, pd):
    _rows = []
    for _t in HORIZONS:
        for _sc in ("gb_b1", "lr_b1") + (("rf_b1",) if HAS_RF else ()) + ("R2_pujada_7d",):
            _d = by_date[(by_date.scorer == _sc) & (by_date.target == _t)].sort_values("date")
            _r = _d["recall@1%"]
            _first = _d.date < pd.Timestamp("2026-01-21")
            _row = {"objectiu": _t, "mètode": SCORER_LABEL[_sc], "dates": len(_d),
                    "positius per data": f"{_d.n_pos.min()}–{_d.n_pos.max()}",
                    "recall@1 % mitjana": num(_r.mean()), "mín.": num(_r.min()), "màx.": num(_r.max()),
                    "sd entre dates": num(_r.std()),
                    "2 primeres dates": num(_r[_first].mean()), "resta": num(_r[~_first].mean())}
            if _sc != "R2_pujada_7d":
                _row["calib. mitjà 2 primeres"] = num(_d.calib_ratio[_first].mean(), 2)
                _row["calib. mitjà resta"] = num(_d.calib_ratio[~_first].mean(), 2)
            _rows.append(_row)
    mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=12)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Recall:** l'ordre dels mètodes (GB > logística > R2 > R1) es manté a gairebé totes les
      dates. Hi ha una **pujada suau** al llarg del període, sobretot a 7 i 30 dies (GB a 7 dies:
      ≈ 0,5 al gener, 0,7–0,8 a l'abril), que va en paral·lel amb la proporció de positius amb
      comptadors d'error (secció 5). La dispersió del GB a 7 dies és de l'ordre de l'error
      binomial; a 30 i 60 dies (més positius per data) és més petita. Les dues primeres dates
      (festes) queden una mica per sota, i el segment des del 21-1-2026 dona pràcticament els
      mateixos resultats globals.
    - **Calibratge:** el GB preveu més fallades de les que es registren a totes les dates (excepte
      alguna data d'abril a 7 dies). Els quocients són més alts del gener al març i baixen cap a
      1,1–1,4 a l'abril, quan tornen a pujar les fallades registrades (models antics, notebook 01).
      La taxa per model i edat, que no mira l'estat del disc, fa el mateix dibuix un graó per
      sota: bona part de la variació ve de la taxa observada de cada data, no del model. Vegeu
      la secció 7.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Validació creuada contra test: per què al test es detecta més?

    Mateixa configuració 1-DE. CV = mitjana dels 3 folds de `out/cv/cv_summary.csv` (etapa final); les
    regles al desenvolupament són de `baselines_dev_selection.csv` (totes les files de desenvolupament,
    sense folds perquè no s'ajusten).
    """)
    return


@app.cell
def _(HORIZONS, MODELS, MODEL_NAME, base_sel, cv_summary, metrics, mo, num, pd):
    _fin = cv_summary[(cv_summary.stage == "final") & cv_summary.target.isin(HORIZONS)]
    _form = {"a": "a", "b1_cum": "b1"}
    _rows = []
    for _t in HORIZONS:
        for _m in MODELS:
            for _f, _fl in _form.items():
                _cvr = _fin[(_fin.model == _m) & (_fin.formulation == _f) & (_fin.target == _t)]
                _te = metrics[(metrics.segment == "all") & (metrics.scorer == f"{_m}_{_fl}")
                              & (metrics.target == _t)]
                if _cvr.empty or _te.empty:   # rf: no formulation a
                    continue
                _cvr, _te = _cvr.iloc[0], _te.iloc[0]
                _rows.append({"objectiu": _t, "mètode": f"{MODEL_NAME[_m]} · {_fl}",
                              "recall@1 % CV": _cvr["recall@1%"], "recall@1 % test": _te["recall@1%"],
                              "PR-AUC CV": _cvr.pr_auc, "PR-AUC test": _te.pr_auc,
                              "calib. CV": _cvr.calib_ratio, "calib. test": _te.calib_ratio})
        for _b in ("R1_regla_backblaze", "R2_pujada_7d"):
            _dv = base_sel[(base_sel.baseline == _b) & (base_sel.target == _t)].iloc[0]
            _te = metrics[(metrics.segment == "all") & (metrics.scorer == _b) & (metrics.target == _t)].iloc[0]
            _rows.append({"objectiu": _t, "mètode": _b.split("_")[0], "recall@1 % CV": _dv["recall@1%"],
                          "recall@1 % test": _te["recall@1%"], "PR-AUC CV": _dv.pr_auc, "PR-AUC test": _te.pr_auc,
                          "calib. CV": None, "calib. test": None})
    cv_vs_test = pd.DataFrame(_rows)
    cv_vs_test["Δ recall (punts)"] = 100 * (cv_vs_test["recall@1 % test"] - cv_vs_test["recall@1 % CV"])
    _show = cv_vs_test.copy()
    for _c in _show.columns[2:]:
        _show[_c] = _show[_c].map(lambda v, _c=_c: num(v, 1 if _c.startswith("Δ") else (2 if "calib" in _c else 3)))
    mo.ui.table(_show, selection=None, page_size=20)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A 30 i 60 dies, **tots** els mètodes detecten més al test que al desenvolupament: el GB +8 punts
    (0,54 → 0,62 a 30 dies; 0,48 → 0,56 a 60), la logística +7 i també **R1 i R2** (+4,4 i +4,3 a
    30 dies), que no s'entrenen. A 7 dies els canvis són petits (GB +0,7, R1 +2,3, R2 −0,5). Que
    millorin també les regles fixes indica que el canvi és a les **dades de test**, no al model
    (sobreajust a la CV o fuita d'informació, que farien l'efecte contrari o només afectarien el
    model).

    **Hipòtesi:** els positius del test són més «evidents», és a dir, una proporció més gran ja té
    algun comptador d'error (SMART 5, 187, 188, 197 o 198 `_raw` > 0) a la data de referència.

    **Com es comprova.** Es llegeixen només `serial_number`, els 5 comptadors crus i els seus `d7_`
    de les 57 dates (40 de desenvolupament i 17 de test) de `out/landmarks/`, data a data amb un filtre
    de `pyarrow.dataset`. Etiquetes:

    - **Desenvolupament:** les etiquetes estrictes de `cv_models.py` (`strict_interval_labels` amb el
      tall del 16-11-2025, importada del mòdul pel camí, igual que `test_eval.py`). Si hi ha
      `out/cv/oof_gb_a.parquet`, es comprova que coincideixen exactament amb les de les prediccions
      fora de fold i es fan servir aquestes prediccions per descompondre la recall del GB. Les alertes
      del GB es trien per fold i data (com a la CV); les de les regles, per data.
    - **Test:** les etiquetes de `test_pred_gb_a.parquet` (mateix ordre de files que els landmarks
      de test, comprovat amb el `serial_number` de cada fila).
    """)
    return


@app.cell
def _(BASE, H, TEST, cvm, date, ds, np, pa, pc, pd, pq, te):
    _lm_dir = BASE / "out" / "landmarks"
    _oof_path = BASE / "out" / "cv" / "oof_gb_a.parquet"
    oof_available = _oof_path.exists()
    _cols = ["serial_number", "split"] + [f"smart_{i}_raw" for i in cvm.ERR] + [f"d7_{i}" for i in cvm.ERR]
    _lm = ds.dataset(str(_lm_dir), format="parquet")
    _status = cvm.load_drive_status(str(BASE / "data"), cvm.CUTOFF)

    class _SerialStream:
        """Consecutive serial_number chunks of a prediction parquet (same row order as the landmarks)."""

        def __init__(self, path):
            self.it = pq.ParquetFile(path).iter_batches(columns=["serial_number"], batch_size=1 << 20)
            self.buf, self.n = [], 0

        def take(self, n):
            while self.n < n:
                _b = next(self.it).column(0)
                self.buf.append(_b)
                self.n += len(_b)
            _arr = pa.concat_arrays(self.buf)
            _rest = _arr.slice(n)
            self.buf, self.n = ([_rest] if len(_rest) else []), len(_rest)
            return _arr.slice(0, n)

    def _read_block(files, stream, split, need_drive):
        _parts = []
        for _L, _ in files:
            _t = _lm.to_table(columns=_cols, filter=ds.field("date") == pa.scalar(_L, pa.date32()))
            assert pc.unique(_t["split"]).to_pylist() == [split], _L
            _ser = pc.cast(_t["serial_number"], pa.large_string())
            if stream is not None:
                assert pc.all(pc.equal(_ser, stream.take(len(_ser)))).as_py(), f"row order differs at {_L}"
            _c = np.column_stack([np.nan_to_num(_t[f"smart_{i}_raw"].to_numpy(zero_copy_only=False)
                                                .astype(np.float64)) for i in cvm.ERR])
            _d = np.column_stack([np.nan_to_num(_t[f"d7_{i}"].to_numpy(zero_copy_only=False)
                                                .astype(np.float64)) for i in cvm.ERR])
            _p = {"day": np.full(len(_t), cvm.day_index(_L), np.int16),
                  "n_err": (_c > 0).sum(axis=1).astype(np.int8),     # = R1
                  "n_inc": (_d > 0).sum(axis=1).astype(np.int8)}     # = R2
            if need_drive:
                _p["drive"] = _status.index.get_indexer(_ser.to_numpy(zero_copy_only=False)).astype(np.int32)
                assert (_p["drive"] >= 0).all()
            _parts.append(_p)
        return {_k: np.concatenate([_p[_k] for _p in _parts]) for _k in _parts[0]}

    # development: strict labels of cv_models.py (cutoff 2025-11-16)
    evid_dev = _read_block(cvm.dev_landmark_files(str(_lm_dir)),
                           _SerialStream(_oof_path) if oof_available else None, "dev", True)
    for _h in H:
        evid_dev[f"y_{_h}"] = cvm.strict_interval_labels(evid_dev["day"], evid_dev["drive"], 0, _h, _status)
    evid_dev["rule_group"] = evid_dev["day"].astype(np.int64)
    if oof_available:
        _oof = pq.read_table(_oof_path, columns=["fold"] + [f"y_{h}" for h in H] + [f"p_{h}" for h in H])
        for _h in H:
            assert np.array_equal(_oof[f"y_{_h}"].to_numpy(zero_copy_only=False), evid_dev[f"y_{_h}"],
                                  equal_nan=True), f"OOF labels differ from strict labels y_{_h}"
            evid_dev[f"p_{_h}"] = _oof[f"p_{_h}"].to_numpy(zero_copy_only=False)
        # CV alert budget: top 1 % of each (fold, date) of the held-out rows
        evid_dev["gb_group"] = _oof["fold"].to_numpy().astype(np.int64) * 1000 + evid_dev["day"]
        del _oof
    del evid_dev["drive"]

    # test: labels and GB (a) scores of test_pred_gb_a.parquet, same row order as the landmarks
    _tp_path = TEST / "test_pred_gb_a.parquet"
    evid_test = _read_block(te.test_landmark_files(str(_lm_dir)), _SerialStream(_tp_path), "test", False)
    _tp = pq.read_table(_tp_path, columns=[f"y_{h}" for h in H] + [f"p_{h}" for h in H])
    for _c in _tp.column_names:
        evid_test[_c] = _tp[_c].to_numpy(zero_copy_only=False)
    evid_test["rule_group"] = evid_test["day"].astype(np.int64)
    evid_test["gb_group"] = evid_test["day"].astype(np.int64)
    del _tp, _status
    assert date(2025, 1, 1) == cvm.DAY0
    return evid_dev, evid_test, oof_available


@app.cell
def _(H, evid_dev, evid_test, np, oof_available, pd, te):
    def _evidence(name, blk, h):
        _y = blk[f"y_{h}"]
        _k = ~np.isnan(_y)
        _pos = _y[_k] == 1
        _err = blk["n_err"][_k] > 0
        _inc = blk["n_inc"][_k] > 0
        _r = {"bloc": name, "objectiu": f"y_{h}", "files": int(_k.sum()), "positius": int(_pos.sum()),
              "pos. amb error": _err[_pos].mean(), "pos. amb pujada 7 d": _inc[_pos].mean(),
              "neg. amb error": _err[~_pos].mean(), "neg. amb pujada 7 d": _inc[~_pos].mean()}
        _scorers = {"R1": (blk["n_err"][_k].astype(np.float64), blk["rule_group"][_k]),
                    "R2": (blk["n_inc"][_k].astype(np.float64), blk["rule_group"][_k])}
        if f"p_{h}" in blk:
            _scorers["GB"] = (blk[f"p_{h}"][_k].astype(np.float64), blk["gb_group"][_k])
        for _sc, (_s, _g) in _scorers.items():
            _cr = te.alert_credit(_s, _g, 1.0)     # per-row alert weight, top 1 % of each group
            _r[f"recall {_sc}"] = _cr[_pos].sum() / _pos.sum()
            _r[f"recall {_sc} | amb error"] = _cr[_pos & _err].sum() / (_pos & _err).sum()
            _r[f"recall {_sc} | sense error"] = _cr[_pos & ~_err].sum() / (_pos & ~_err).sum()
        return _r

    evidence = pd.DataFrame([_evidence(_n, _b, _h) for _h in H
                             for _n, _b in (("desenvolupament", evid_dev), ("test", evid_test))])
    if not oof_available:
        evidence["nota"] = "sense out/cv/oof_gb_a.parquet: no hi ha descomposició del GB al desenvolupament"
    return (evidence,)


@app.cell
def _(evidence, mo, num):
    _show = evidence[["bloc", "objectiu", "files", "positius", "pos. amb error", "pos. amb pujada 7 d",
                      "neg. amb error", "neg. amb pujada 7 d"]].copy()
    for _c in _show.columns[4:]:
        _show[_c] = _show[_c].map(lambda v: num(100 * v, 1) + " %")
    mo.vstack([
        mo.md("**Proporció de files amb algun comptador d'error > 0 (`error`) i amb alguna pujada en 7 "
              "dies (`pujada 7 d`) a la data de referència**, entre els positius i entre els negatius."),
        mo.ui.table(_show, selection=None),
    ])
    return


@app.cell
def _(H, evidence, mo, num, pd):
    _rows = []
    for _h in H:
        _d = evidence[evidence.objectiu == f"y_{_h}"].set_index("bloc")
        if "recall GB" not in _d.columns or _d["recall GB"].isna().any():
            continue
        _dv, _ts = _d.loc["desenvolupament"], _d.loc["test"]
        _s_dev, _s_test = _dv["pos. amb error"], _ts["pos. amb error"]
        for _sc in ("GB", "R1", "R2"):
            _re, _rc = _ts[f"recall {_sc} | amb error"], _ts[f"recall {_sc} | sense error"]
            # test recall if the test positives had the development share of positives with errors
            _cf = _s_dev * _re + (1 - _s_dev) * _rc
            _gap = _ts[f"recall {_sc}"] - _dv[f"recall {_sc}"]
            _rows.append({
                "objectiu": f"y_{_h}", "mètode": _sc,
                "recall dev": num(_dv[f"recall {_sc}"]), "recall test": num(_ts[f"recall {_sc}"]),
                "dev | amb error": num(_dv[f"recall {_sc} | amb error"]),
                "test | amb error": num(_re),
                "dev | sense error": num(_dv[f"recall {_sc} | sense error"]),
                "test | sense error": num(_rc),
                "test amb la composició dev": num(_cf),
                "part de la diferència per composició": (num(100 * (_ts[f"recall {_sc}"] - _cf) / _gap, 0) + " %"
                                                         if abs(_gap) > 0.01 else "— (diferència < 1 punt)")})
    composition = pd.DataFrame(_rows)
    mo.vstack([
        mo.md("**Descomposició de la recall@1 %.** recall = s · r(amb error) + (1 − s) · r(sense error), amb "
              "s = proporció de positius amb algun comptador > 0. «Test amb la composició dev» manté les "
              "recalls condicionades del test però amb la s del desenvolupament; la diferència amb la recall "
              "real del test és la part atribuïble a la composició."),
        mo.ui.table(composition, selection=None),
    ])
    return


@app.cell
def _(COLOR, H, INK2, MUTED, evid_dev, evid_test, mdates, np, pd, plt):
    _rows = []
    for _blk in (evid_dev, evid_test):
        for _h in H:
            _y = _blk[f"y_{_h}"]
            _pos = _y == 1
            _df = pd.DataFrame({"day": _blk["day"][_pos], "err": _blk["n_err"][_pos] > 0})
            _g = _df.groupby("day").err.agg(["mean", "size"]).reset_index()
            _g["h"] = _h
            _rows.append(_g)
    _s = pd.concat(_rows)
    _s["date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(_s.day.astype(np.int64), unit="D")
    _fig, _ax = plt.subplots(figsize=(13, 3.6))
    _cols = {7: COLOR["accent"], 30: COLOR["gb"], 60: INK2}
    for _h in H:
        _d = _s[_s.h == _h].sort_values("date")
        _dev = _d[_d.date < pd.Timestamp("2026-01-01")]
        _tst = _d[_d.date >= pd.Timestamp("2026-01-01")]
        for _part in (_dev, _tst):
            _ax.plot(_part.date, 100 * _part["mean"], "-o", color=_cols[_h], ms=3, lw=1.4,
                     label=f"y_{_h}" if _part is _dev else None)
    _ax.axvspan(pd.Timestamp("2025-11-06"), pd.Timestamp("2026-01-06"), color=MUTED, alpha=0.12, lw=0)
    _ax.set_ylabel("% positius amb algun\ncomptador d'error > 0")
    _ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
    _ax.legend(loc="lower left", ncol=3)
    _ax.set_title("Proporció de positius «evidents» per data de referència (esquerra: desenvolupament; dreta: test)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Resultat (xifres de l'execució de l'1-12-2026): la hipòtesi es confirma en bona part.**

    - Al test, una proporció més gran dels positius ja tenen algun comptador d'error a la data de
      referència: **78 % contra 73 % a 7 dies, 76 % contra 69 % a 30 dies i 74 % contra 65 % a
      60 dies**. També hi ha més positius amb una pujada recent a 30 i 60 dies (45 % contra 40 %,
      40 % contra 35 %), però no a 7 dies (49 % en tots dos).
    - Els models i les regles gairebé només troben aquests positius: el GB detecta el 76–84 % dels
      positius amb errors i només el 2–11 % dels que no en tenen; R1 i R2, ~0 dels nets.
      Per tant, la recall global depèn molt de la proporció de positius amb errors.
    - **Descomposició:** si el test tingués la composició del desenvolupament, la recall@1 % del GB
      seria 0,56 a 30 dies i 0,50 a 60 (en lloc de 0,62 i 0,56). La composició explica
      aproximadament **el 70 % de la millora a 30 dies i el 78 % a 60 dies**. La resta ve d'una
      recall una mica més alta entre els positius amb errors (0,80 contra 0,76 a 30 dies). Per a R1
      i R2, la composició explica pràcticament tota la diferència.
    - Els negatius també tenen una mica més d'errors al test (8,2 % contra 7,4 %): el parc envelleix
      i acumula comptadors. Tot i això, això fa la tasca una mica més difícil (més competència per a
      les alertes), no més fàcil.
    - **No és una propietat exclusiva del test, sinó una variació en el temps** (figura): al
      desenvolupament la proporció baixa del ~80 % (febrer de 2025, 30 dies) al ~60 % (agost) i torna
      a pujar cap al 68 % a l'octubre; al test puja del ~64 % al gener al ~82 % a l'abril. Les primeres
      dates del 2025 eren tan «evidents» com el test. La CV barreja tot el 2025 i queda per sota.
    - **Per què pot passar:** el notebook 01 ja mostrava que les fallades registrades al voltant de
      les festes són més evidents (Backblaze retira primer els discs amb errors clars) i que la
      pujada de fallades de l'abril–maig de 2026 és de models antics, que acumulen comptadors. Els
      positius «nets» (fallades sense cap senyal SMART prèvia) són pràcticament indetectables i són
      una part més petita del test.
    - **Conseqüència:** la xifra del test (0,62 a 30 dies) no s'ha de presentar com una millora del
      model respecte de la CV, sinó com a dependent de la barreja de fallades del període. La
      comparació relativa entre models (GB > logística > R2) sí que és estable entre CV i test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Formulació a contra b1 al test

    E4: proporció de files i de discs (en alguna data) amb una corba acumulada que baixa
    ($p_7 > p_{30}$ o $p_{30} > p_{60}$).
    """)
    return


@app.cell
def _(MODEL_NAME, cv_run_info, e4_test, mo, num, pd):
    _cv = cv_run_info["e4_monotonicity"]
    _rows = []
    for _, _r in e4_test.iterrows():
        _c = _cv.get(f"{_r.model}_{_r.formulation}", {})
        _rows.append({"model": MODEL_NAME[_r.model], "formulació": _r.formulation,
                      "% files que baixen (test)": num(100 * _r.share_rows_decreasing, 2),
                      "% discs amb alguna corba que baixa (test)": num(100 * _r.share_drives_decreasing, 2),
                      "% files (CV)": num(100 * _c.get("share_rows_decreasing", float("nan")), 2),
                      "% discs (CV)": num(100 * _c.get("share_drives_decreasing", float("nan")), 2)})
    mo.ui.table(pd.DataFrame(_rows), selection=None)
    return


@app.cell
def _(COLOR, H, INK2, TEST, np, pq, test_pred, plt):
    _pa = np.column_stack([test_pred[("gb_a", _h)] for _h in H])
    _pb = np.column_stack([test_pred[("gb_b1", _h)] for _h in H])
    _dec = (_pa[:, 0] > _pa[:, 1]) | (_pa[:, 1] > _pa[:, 2])
    _rng = np.random.default_rng(0)
    _i_dec = _rng.choice(np.flatnonzero(_dec), 3, replace=False)
    _i_pos = _rng.choice(np.flatnonzero((test_pred["y_60"] == 1) & ~_dec), 3, replace=False)
    _idx = np.r_[_i_dec, _i_pos]
    _meta = pq.read_table(TEST / "test_pred_gb_a.parquet", columns=["serial_number", "date"]).take(_idx).to_pandas()
    _fig, _axes = plt.subplots(1, 6, figsize=(15, 3))
    for _ax, _i, (_, _m) in zip(_axes, _idx, _meta.iterrows()):
        _ax.plot([0, 7, 30, 60], np.r_[0, _pa[_i]], "-o", color=COLOR["gb"], ms=4, label="a · model per horitzó")
        _ax.plot([0, 7, 30, 60], np.r_[0, _pb[_i]], "--s", color=INK2, ms=4, lw=1.4, label="b1 · acumulat de franges")
        _y = test_pred["y_60"][_i]
        _ev = "falla ≤ 60 d" if _y == 1 else ("no falla" if _y == 0 else "desconegut")
        _ax.set_title(f"{str(_m.serial_number)[:10]} · {str(_m.date)[:10]}", fontsize=9)
        _ax.text(0.02, 0.95, _ev, transform=_ax.transAxes, fontsize=8, color=INK2, va="top")
        _ax.set_xticks([0, 7, 30, 60])
        _ax.set_xlabel("dies")
    _axes[0].set_ylabel("GB · P(falla ≤ t)")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    _fig.suptitle("Corbes acumulades del GB al test: 3 files on la formulació a baixa i 3 positius a 60 dies",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.06, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Amb la formulació a, el **6,4 % dels discs** del test (1,8 % de les files) tenen alguna corba
      acumulada del GB que baixa (4,5 % amb la logística). Amb b1, **cap**. A la CV eren el 14,5 % i
      el 3,8 %: el test té 17 dates per disc en lloc de 40, i per tant menys oportunitats per disc.
    - A les corbes on a baixa, b1 dona una corba creixent amb valors propers als de a als
      horitzons on a és coherent.
    - Com que b1 no perd rendiment al test (secció 2, diferències dins del soroll), és la formulació
      recomanada per a la corba de risc acumulada (i per a les corbes Kaplan-Meier amb les
      prediccions del GB b1).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Calibratge al test (només descriptiu)

    `calib_ratio` = probabilitat mitjana predita (corregida pel mostreig π) / taxa observada. Aquí
    **no es corregeix**: el recalibratge es fa a `notebooks/07_calibratge.py`.
    """)
    return


@app.cell
def _(HAS_RF, HORIZONS, SCORER_LABEL, cv_summary, metrics, mo, num, pd):
    _fin = cv_summary[(cv_summary.stage == "final")].set_index(["model", "formulation", "target"])
    _rows = []
    for _t in HORIZONS:
        for _sc in ("gb_a", "gb_b1", "lr_a", "lr_b1") + (("rf_b1",) if HAS_RF else ()) + ("Taxa_model_edat",):
            _m = metrics[(metrics.segment == "all") & (metrics.scorer == _sc) & (metrics.target == _t)].iloc[0]
            _cv = None
            if _sc[:2] in ("gb", "lr", "rf"):
                _f = "a" if _sc.endswith("_a") else "b1_cum"
                _cv = _fin.loc[(_sc[:2], _f, _t), "calib_ratio"]
            _rows.append({"objectiu": _t, "mètode": SCORER_LABEL[_sc],
                          "prob. mitjana (%)": num(100 * _m.mean_pred, 3), "taxa observada (%)": num(100 * _m.obs_rate, 3),
                          "calib. test": num(_m.calib_ratio, 2), "calib. CV": num(_cv, 2),
                          "fallades previstes / observades": f"{_m.mean_pred * _m.n_eval:,.0f} / {_m.n_pos:,}".replace(",", ".")})
    mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=21)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - El GB (formulació a) preveu **1,78, 1,37 i 1,25 vegades** les fallades observades a 7, 30 i
      60 dies; b1 una mica més (1,49 i 1,34 a 30 i 60, perquè suma la sobreestimació de cada franja).
      La logística encara més (2,09 / 1,63 / 1,48). A la CV tots dos estaven a 1,04–1,16.
    - La taxa per model i edat, que només reprodueix les taxes del desenvolupament, surt a 1,10–1,16:
      una part de la sobreestimació és que al test hi ha menys fallades **per disc de les mateixes
      característiques** que al desenvolupament (en part, les festes al principi del període; vegeu la
      secció 4). La resta és propi dels models i és més gran a 7 dies.
    - El rànquing (recall, PR-AUC) no depèn del calibratge, així que les conclusions de les seccions
      2–6 no canvien. Per donar probabilitats absolutes (o un nombre esperat de fallades) cal
      recalibrar; vegeu `notebooks/07_calibratge.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    *Xifres escrites a mà a partir de l'execució de `test_eval.py` de l'1-12-2026; si es torna a
    executar, cal revisar-les contra les taules.*

    1. **El GB és el millor model al test separat en el temps.** Amb l'1 % d'alertes per dimecres
       (unes 3.400 revisions) detecta el 65 %, el 62 % i el 56 % de les fallades a 7, 30 i 60 dies,
       amb una precisió de l'1,8 %, el 7,8 % i el 14,0 %. Supera la millor regla (R2) en 16–17 punts i
       la logística en 3–5 punts, amb IC 95 % del bootstrap per disc que no inclouen el 0.
    2. **Les conclusions són robustes** al segment sense les dues primeres dates (festes) i
       estables data a data. Amb els discs nous (45–74 discs positius) la recall és més baixa i
       incerta (IC de ±10–15 punts); el GB continua per sobre de R2.
    3. **Al test es detecta més que a la CV (0,62 contra 0,54 a 30 dies), però no és mèrit del
       model.** També milloren R1 i R2, que no s'entrenen. Els positius del test tenen més sovint
       algun comptador d'error a la data de referència (76 % contra 69 % a 30 dies, 74 % contra 65 % a
       60) i els models gairebé només detecten aquests positius. La composició explica un 70–78 % de
       la millora del GB a 30 i 60 dies. La recall absoluta depèn de la barreja de fallades del
       període; les diferències entre models són el resultat més fiable.
    4. **b1 (franges) és la formulació recomanada:** cap corba acumulada que baixi (contra el 6,4 %
       dels discs amb GB a) i el mateix rendiment (diferències dins del soroll).
    5. **Calibratge:** al test el GB sobreestima les fallades (1,78 / 1,37 / 1,25 vegades), molt
       més que a la CV. No afecta el rànquing, però cal recalibrar abans de donar probabilitats o
       nombres esperats de fallades (notebook 07).
    6. **Reserva important:** Backblaze decideix que un disc ha fallat en part pels comptadors SMART
       5, 187, 188, 197 i 198, que són variables del model i de les regles
       (`estudi_backblaze.md`, secció 7). La secció 5 ho fa visible: gairebé tot el que es detecta són
       fallades amb algun d'aquests comptadors > 0, i les fallades sense senyal SMART prèvia (un
       22–35 % dels positius) es detecten molt poc. Les recalls absolutes estan inflades per aquesta
       circularitat; les comparacions entre models, menys.
    """)
    return


if __name__ == "__main__":
    app.run()
