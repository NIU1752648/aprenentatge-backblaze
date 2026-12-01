import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    return FixedLocator, FuncFormatter, NullLocator, Path, json, mo, np, pd, plt, pq


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 05 · Validació creuada: gradient boosting i logística per horitzó i per franja

    Resultats de `scripts/cv_models.py` (E3), executat al homelab el 25-11-2026 (4 h 20 min).

    **Disseny** (vegeu `context_processament.md` i la capçalera del script):

    - 40 dates de referència de desenvolupament (5-2-2025 … 5-11-2025), etiquetes estrictes amb
      el tall del 16-11-2025.
    - 3 folds separats per disc (hash del `serial_number`). S'entrena amb tots els positius i el
      15 % dels discs negatius (decisió 9, notebook 02); les probabilitats es corregeixen amb la
      proporció de mostreig π ≈ 0,15. S'avalua amb **totes** les files del fold de validació.
    - Dues formulacions:
      - **a**: un model per horitzó acumulat (`y_7`, `y_30`, `y_60`);
      - **b1**: un model per franja (`b_0_7`, `b_7_30`, `b_30_60`) i probabilitat acumulada
        $1 - \prod_k (1 - h_k)$ (`b1_cum`). `b_0_7` és idèntic a `y_7`.
    - Graella: GB (`learning_rate` × `max_depth` × `min_samples_leaf`, 12 combinacions, arbres per
      early stopping) i logística (L2 amb 5 valors de C, L1 amb 2). Es tria per **recall amb l'1 %
      d'alertes per data** i es refà la configuració de la regla d'una desviació estàndard (1-DE):
      la més simple amb mitjana ≥ millor mitjana − desviació de la millor entre folds.

    El notebook només llegeix `out/cv/` i `out/baselines_dev.csv`. Es pot passar un altre directori
    amb `-- --data <dir>`. Les prediccions fora de fold (`oof_*.parquet`) són opcionals.

    **Random forest (bloc 3):** s'afegeix després amb `cv_models.py --models rf` al mateix directori
    (`max_features` = sqrt, `min_samples_leaf` ∈ {100, 1000}; 300 arbres, cada arbre amb un 30 % de
    les files). **Només formulació b1** (franges 0–7, 7–30 i 30–60 dies i acumulat de franges), per
    limitar el temps d'execució: el RF no té model per horitzó (a). Les taules i figures l'inclouen
    quan hi és; els comentaris escrits a mà són de l'execució de GB i logística.
    """)
    return


@app.cell
def _(HAS_RF, mo):
    mo.callout(mo.md("Hi ha resultats del **random forest** en aquest directori: surt a les taules i figures."),
               kind="success") if HAS_RF else mo.callout(mo.md(
        "**Encara no hi ha resultats del random forest** a `out/cv/` (cal executar "
        "`cv_models.py ... --models rf` al homelab). El notebook mostra només GB i logística."), kind="warn")
    return


@app.cell
def _(Path, json, mo, pd):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    CV = BASE / "out" / "cv"
    summary = pd.read_csv(CV / "cv_summary.csv")
    folds = pd.read_csv(CV / "cv_folds.csv")
    budget = pd.read_csv(CV / "budget_curve.csv")
    best_configs = json.loads((CV / "best_configs.json").read_text(encoding="utf-8"))
    run_info = json.loads((CV / "run_info.json").read_text(encoding="utf-8"))
    baselines = pd.read_csv(BASE / "out" / "baselines_dev.csv")

    HORIZONS = ["y_7", "y_30", "y_60"]
    BANDS = ["b_0_7", "b_7_30", "b_30_60"]
    # b_0_7 has the same labels (and fits) as y_7, so it is left out of the grid plots
    GRID_TARGETS = ["y_7", "y_30", "y_60", "b_7_30", "b_30_60"]
    TARGET_LABEL = {"y_7": "Falla en ≤ 7 dies", "y_30": "Falla en ≤ 30 dies",
                    "y_60": "Falla en ≤ 60 dies", "b_0_7": "Franja 0–7 dies",
                    "b_7_30": "Franja 7–30 dies", "b_30_60": "Franja 30–60 dies"}
    MODEL_LABEL = {"gb": "Gradient boosting", "lr": "Logística", "rf": "Random forest"}
    # models with results in this cv dir (rf is added later with cv_models.py --models rf)
    MODELS = [_m for _m in ("gb", "lr", "rf") if _m in best_configs["choices"]]
    HAS_RF = "rf" in MODELS
    BASELINE_LABEL = {"R1_regla_backblaze": "R1 · comptadors > 0",
                      "R2_pujada_7d": "R2 · pujada en 7 dies",
                      "R3_suma_log1p": "R3 · suma log1p",
                      "Taxa_model_edat": "Taxa per model i edat"}
    BUDGETS = sorted(budget.budget_pct.unique())
    return (
        BANDS,
        BASELINE_LABEL,
        BUDGETS,
        CV,
        GRID_TARGETS,
        HAS_RF,
        HORIZONS,
        MODELS,
        MODEL_LABEL,
        TARGET_LABEL,
        baselines,
        best_configs,
        budget,
        folds,
        run_info,
        summary,
    )


@app.cell
def _(plt):
    # Same palette and rcParams as notebook 02 (dataviz reference palette): GB blue, logistic
    # aqua, random forest violet; rule-based references in neutral inks with their own markers.
    COLOR = {"gb": "#2a78d6", "lr": "#1baf7a", "rf": "#8a5cd6", "accent": "#eb6834"}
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
def _(mo, run_info):
    _r = run_info["runs"][-1]
    _s = run_info["settings"]
    _tc = run_info["target_counts"]
    _rows = "\n".join(
        f"| `{t}` | {c['dates']} | {c['known']:,} | {c['pos']:,} |".replace(",", ".")
        for t, c in _tc.items())
    mo.md(f"""
    **Execució:** {_r['start']} → {_r['end']}, commit `{run_info['git']['commit'][:7]}`
    (net: {not run_info['git']['dirty']}), {_s['k_folds']} folds, mostra de negatius
    {_s['neg_drive_frac']:.0%}, tall {_s['cutoff']}, {run_info['rows']:,} files de desenvolupament.

    | Objectiu | Dates | Files amb etiqueta | Positius |
    | --- | --- | --- | --- |
    {_rows}
    """.replace("\n    ", "\n"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Configuracions triades i comparació amb les regles simples

    Per a cada model i objectiu, la configuració amb la millor recall@1 % mitjana i la de la regla
    1-DE (la que es refà a l'etapa final). Mitjana dels 3 folds; `_sd` és la desviació estàndard
    entre folds.
    """)
    return


@app.cell
def _(MODEL_LABEL, TARGET_LABEL, best_configs, mo, pd, summary):
    _g = summary[summary.stage == "grid"].set_index(["model", "target", "config_id"])
    _rows = []
    for _m, _ct in best_configs["choices"].items():
        for _t, _c in _ct.items():
            _b, _o = _c["best"]["config_id"], _c["one_sd"]["config_id"]
            for _kind, _cid in (("millor", _b), ("1-DE", _o)):
                if _kind == "1-DE" and _cid == _b:
                    _rows[-1]["selecció"] = "millor = 1-DE"
                    continue
                _r = _g.loc[(_m, _t, _cid)]
                _rows.append({
                    "model": MODEL_LABEL[_m], "objectiu": TARGET_LABEL[_t], "selecció": _kind,
                    "configuració": _cid,
                    "recall@0,1 %": round(_r["recall@0.1%"], 3),
                    "sd@0,1 %": round(_r["recall@0.1%_sd"], 3),
                    "recall@1 %": round(_r["recall@1%"], 3),
                    "sd@1 %": round(_r["recall@1%_sd"], 3),
                    "PR-AUC": round(_r["pr_auc"], 3), "sd PR": round(_r["pr_auc_sd"], 3),
                    "ROC-AUC": round(_r["roc_auc"], 3), "sd ROC": round(_r["roc_auc_sd"], 3),
                    "arbres / iter.": round(_r["n_iter"]),
                    "candidats 1-DE": _c["n_candidates"],
                })
    choices_table = pd.DataFrame(_rows)
    mo.ui.table(choices_table, selection=None, page_size=24)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Models contra regles.** Per als tres horitzons acumulats, la configuració 1-DE refeta a
    l'etapa final (formulació a i acumulat de franges `b1_cum`) al costat de les regles sense
    aprenentatge de `scripts/baselines.py`. Les regles s'avaluen amb les mateixes etiquetes
    estrictes i el mateix pressupost per data, però sobre totes les files de desenvolupament d'un
    cop (sense folds ni desviació). La taxa per model i edat s'estima sempre amb `y_30`.
    `guany` = punts de recall@1 % per sobre de la millor regla de l'horitzó.
    """)
    return


@app.cell
def _(BASELINE_LABEL, HORIZONS, MODEL_LABEL, TARGET_LABEL, baselines, mo, pd, summary):
    _fin = summary[(summary.stage == "final") & summary.target.isin(HORIZONS)]
    _form = {"a": "a (acumulat directe)", "b1_cum": "b1 (acumulat de franges)"}
    _rows = []
    for _, _r in _fin.iterrows():
        _rows.append({"objectiu": _r.target, "mètode": f"{MODEL_LABEL[_r.model]} · {_form[_r.formulation]}",
                      "recall@0,1 %": _r["recall@0.1%"], "recall@1 %": _r["recall@1%"],
                      "sd@1 %": _r["recall@1%_sd"], "PR-AUC": _r.pr_auc, "ROC-AUC": _r.roc_auc})
    for _, _r in baselines.iterrows():
        _rows.append({"objectiu": _r.objectiu, "mètode": BASELINE_LABEL.get(_r.referencia, _r.referencia),
                      "recall@0,1 %": _r["recall_0.1pct"], "recall@1 %": _r["recall_1pct"],
                      "sd@1 %": float("nan"), "PR-AUC": _r.pr_auc, "ROC-AUC": _r.roc_auc})
    model_vs_rules = pd.DataFrame(_rows)
    _best_rule = baselines.groupby("objectiu")["recall_1pct"].max()
    model_vs_rules["guany (punts)"] = 100 * (model_vs_rules["recall@1 %"]
                                             - model_vs_rules.objectiu.map(_best_rule))
    model_vs_rules["objectiu"] = pd.Categorical(model_vs_rules.objectiu, HORIZONS, ordered=True)
    model_vs_rules = model_vs_rules.sort_values(["objectiu", "recall@1 %"], ascending=[True, False])
    _show = model_vs_rules.assign(objectiu=model_vs_rules.objectiu.map(TARGET_LABEL)).round(3)
    _show["guany (punts)"] = _show["guany (punts)"].round(1)
    mo.ui.table(_show, selection=None, page_size=30)
    return (model_vs_rules,)


@app.cell
def _(HAS_RF, HORIZONS, mo, model_vs_rules):
    def _get(h, prefix):
        _d = model_vs_rules[(model_vs_rules.objectiu == h) & model_vs_rules.mètode.str.startswith(prefix)]
        return _d.iloc[0]

    def _c(v, nd=3):
        return f"{v:.{nd}f}".replace(".", ",")

    _lines = []
    for _h in HORIZONS:
        _gb = _get(_h, "Gradient boosting · a")
        _lr = _get(_h, "Logística · a")
        _r2 = _get(_h, "R2")
        _lines.append(
            f"- **{_h}**, recall@1 %: GB {_c(_gb['recall@1 %'])}, logística {_c(_lr['recall@1 %'])}, "
            f"R2 {_c(_r2['recall@1 %'])} → el GB guanya {_c(_gb['guany (punts)'], 1)} punts a la "
            f"millor regla i {_c(100 * (_gb['recall@1 %'] - _lr['recall@1 %']), 1)} a la logística. "
            f"Amb el 0,1 %: GB {_c(_gb['recall@0,1 %'])} contra R2 {_c(_r2['recall@0,1 %'])}.")
        if HAS_RF:
            _rf = _get(_h, "Random forest · b1")
            _lines.append(
                f"  - Random forest (b1, acumulat de franges): recall@1 % {_c(_rf['recall@1 %'])}, "
                f"{_c(_rf['guany (punts)'], 1)} punts sobre la millor regla; GB (a) − RF (b1) = "
                f"{_c(100 * (_gb['recall@1 %'] - _rf['recall@1 %']), 1)} punts.")
    mo.md("\n".join(_lines))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - La millor regla és sempre **R2** (algun comptador d'error ha pujat en 7 dies): ja detecta la
      meitat de les fallades a 7 dies amb l'1 % d'alertes. El GB hi afegeix 13–14,5 punts a tots
      els horitzons i la logística 8–9.
    - El GB guanya la logística en tots els objectius per 4,5–6 punts, igual que a la corba
      d'aprenentatge (notebook 02). La diferència entre folds (sd ≈ 0,5–1 punt) és molt més petita.
    - El ROC-AUC de les regles és baix (0,67–0,85) perquè la majoria de discs tenen tots els
      comptadors a 0 i queden empatats; el que compta per a l'aplicació és el principi de la llista.
    - **Observació:** R3 (suma de `log1p` dels comptadors) detecta menys que R1 amb l'1 %
      (0,17 contra 0,39 a 7 dies), tot i ser una ordenació més fina. Probablement els valors crus
      molt grans d'algun comptador (p. ex. SMART 188) passen al davant sense ser senyal de fallada.
      No afecta els models, però caldria revisar-ho abans de presentar R3.
    - Recordatori: Backblaze decideix la fallada en part amb SMART 5, 187, 188, 197 i 198, que són
      variables del model i de les regles (`estudi_backblaze.md`, secció 7). Els valors absoluts de
      recall estan inflats per aquesta circularitat; les comparacions entre models, menys.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Recall segons el pressupost d'alertes

    Pressupost = percentatge de discs que es revisen **cada dimecres** (els de més risc). La línia
    és la mitjana dels 3 folds i l'ombra, ± una desviació estàndard. Línia contínua: formulació a;
    discontínua: acumulat de franges (b1). Els símbols grisos són les regles (només hi ha 0,1 % i
    1 %) i la diagonal puntejada, alertes a l'atzar (recall = pressupost).
    """)
    return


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
def _(budget):
    budget_stats = (budget.groupby(["model", "formulation", "target", "budget_pct"])
                    .agg(recall=("recall", "mean"), recall_sd=("recall", "std"),
                         precision=("precision", "mean"), precision_sd=("precision", "std"))
                    .reset_index())
    return (budget_stats,)


@app.cell
def _(
    BANDS,
    BASELINE_LABEL,
    COLOR,
    HORIZONS,
    INK2,
    MODELS,
    MODEL_LABEL,
    TARGET_LABEL,
    baselines,
    budget_axis,
    budget_stats,
    plt,
):
    _fig, _axes = plt.subplots(2, 3, figsize=(14, 7.4), sharey=True)
    _markers = {"R1_regla_backblaze": "s", "R2_pujada_7d": "D", "R3_suma_log1p": "^"}
    _greys = {"R1_regla_backblaze": "#52514e", "R2_pujada_7d": "#0b0b0b", "R3_suma_log1p": "#8a8984"}
    for _row, (_targets, _forms) in enumerate(((HORIZONS, ("a", "b1_cum")), (BANDS, ("b1",)))):
        for _ax, _t in zip(_axes[_row], _targets):
            budget_axis(_ax)
            for _m in MODELS:
                for _f in _forms:
                    _d = budget_stats[(budget_stats.model == _m) & (budget_stats.formulation == _f)
                                      & (budget_stats.target == _t)].sort_values("budget_pct")
                    if _d.empty:   # e.g. rf has no formulation a
                        continue
                    _ls = "--" if _f == "b1_cum" else "-"
                    if _f != "b1_cum":
                        _ax.fill_between(_d.budget_pct, _d.recall - _d.recall_sd,
                                         _d.recall + _d.recall_sd, color=COLOR[_m], alpha=0.15, lw=0)
                    _lab = MODEL_LABEL[_m] + (" · acumulat de franges" if _f == "b1_cum" else "")
                    _ax.plot(_d.budget_pct, _d.recall, _ls, color=COLOR[_m],
                             lw=1.4 if _f == "b1_cum" else 2, marker="o" if _f != "b1_cum" else None,
                             ms=4.5, mec="#fcfcfb", mew=1, label=_lab)
            if _row == 0:
                for _ref, _mk in _markers.items():
                    _b = baselines[(baselines.referencia == _ref) & (baselines.objectiu == _t)]
                    _ax.scatter([0.1, 1.0], [_b["recall_0.1pct"].iloc[0], _b["recall_1pct"].iloc[0]],
                                marker=_mk, s=36, color=_greys[_ref], edgecolor="#fcfcfb", lw=1,
                                zorder=4, label=BASELINE_LABEL[_ref])
            _ax.set_title(TARGET_LABEL[_t])
            _ax.set_xlabel("% de discs amb alerta per dimecres")
    _axes[0, 0].set_ylabel("recall (fracció de fallades detectades)")
    _axes[1, 0].set_ylabel("recall dins de la franja")
    _h, _l = _axes[0, 0].get_legend_handles_labels()
    _fig.legend(_h, _l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    _fig.suptitle("El GB domina a tots els pressupostos; amb l'1 % d'alertes detecta el 48–64 % de les fallades",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La taula dona la recall i la **precisió** (fracció d'alertes que acaben en fallada dins de
    l'horitzó) del GB amb la formulació a. La precisió és la xifra que veuria l'equip de
    manteniment: amb l'1 % d'alertes, quantes de les revisions són encerts.
    """)
    return


@app.cell
def _(HORIZONS, budget_stats, mo, pd):
    _d = budget_stats[(budget_stats.model == "gb") & (budget_stats.formulation == "a")
                      & budget_stats.target.isin(HORIZONS)]
    _rows = []
    for _, _r in _d.iterrows():
        _rows.append({"objectiu": _r.target, "pressupost %": _r.budget_pct,
                      "recall": round(_r.recall, 3), "sd recall": round(_r.recall_sd, 3),
                      "precisió": round(_r.precision, 4), "sd precisió": round(_r.precision_sd, 4)})
    mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=21)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Les corbes del GB i la logística no es creuen enlloc: el GB és millor a tots els pressupostos.
      La diferència és més gran en relatiu als pressupostos petits (0,1 %), que és on vol treballar
      una aplicació amb poc personal.
    - Les regles queden per sota de tots dos models als dos pressupostos on es poden comparar.
    - Al 10 % el GB detecta el 85 % de les fallades a 7 dies, però la recall a 60 dies satura més
      avall: moltes fallades llunyanes no donen cap senyal amb dos mesos d'antelació.
    - L'acumulat de franges (discontinu) cau sobre la formulació a, una mica per sobre a 30 i
      60 dies (secció 5).
    - La precisió amb l'1 % és baixa (1,7 % a 7 dies, 6,4 % a 30 i 11,3 % a 60): la majoria d'alertes no
      fallen dins de l'horitzó, cosa esperable amb una taxa base del 0,03–0,24 %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Sensibilitat als hiperparàmetres

    **Gradient boosting.** Recall@1 % de les 12 combinacions de la graella (± sd entre folds). Color:
    profunditat; traç: taxa d'aprenentatge. La línia grisa discontínua és el llindar 1-DE (millor
    mitjana − sd de la millor): totes les configuracions per sobre són equivalents segons la regla.
    L'anell negre marca la configuració triada (1-DE) i l'estrella, la millor.
    """)
    return


@app.cell
def _(folds, json, summary):
    grid = summary[summary.stage == "grid"].copy()
    _p = grid.params.map(json.loads)
    grid["learning_rate"] = _p.map(lambda d: d.get("learning_rate"))
    grid["max_depth"] = _p.map(lambda d: d.get("max_depth"))
    grid["min_samples_leaf"] = _p.map(lambda d: d.get("min_samples_leaf"))
    grid["C"] = _p.map(lambda d: d.get("C"))
    grid["penalty"] = _p.map(lambda d: d.get("penalty"))
    grid["max_features"] = _p.map(lambda d: d.get("max_features"))
    grid_folds = folds[folds.stage == "grid"].copy()
    return grid, grid_folds


@app.cell
def _(COLOR, GRID_TARGETS, INK, MUTED, TARGET_LABEL, best_configs, grid, np, plt):
    _fig, _axes = plt.subplots(1, len(GRID_TARGETS), figsize=(15, 3.8))
    _leaves = [500, 2000, 5000]
    _dcol = {3: COLOR["gb"], 5: COLOR["accent"]}
    for _ax, _t in zip(_axes, GRID_TARGETS):
        _c = best_configs["choices"]["gb"][_t]
        _g = grid[(grid.model == "gb") & (grid.target == _t)]
        _ax.axhline(_c["threshold"], color=MUTED, ls="--", lw=1)
        for _i, (_lr, _dp) in enumerate([(0.05, 3), (0.05, 5), (0.1, 3), (0.1, 5)]):
            _d = _g[(_g.learning_rate == _lr) & (_g.max_depth == _dp)].sort_values("min_samples_leaf")
            _x = np.arange(3) + (_i - 1.5) * 0.06
            _ax.errorbar(_x, _d["recall@1%"], yerr=_d["recall@1%_sd"], color=_dcol[_dp],
                         ls="-" if _lr == 0.05 else "--", lw=1.6, marker="o", ms=5,
                         mec="#fcfcfb", mew=1, capsize=0, elinewidth=1,
                         label=f"profunditat {_dp}, lr {_lr:g}".replace(".", ","))
            for _xi, (_, _r) in zip(_x, _d.iterrows()):
                if _r.config_id == _c["one_sd"]["config_id"]:
                    _ax.scatter(_xi, _r["recall@1%"], s=120, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
                if _r.config_id == _c["best"]["config_id"]:
                    _ax.scatter(_xi, _r["recall@1%"] + 0.012, marker="*", s=70, color=INK, zorder=5)
        _ax.set_xticks(range(3), [str(v) for v in _leaves])
        _ax.set_xlabel("min_samples_leaf")
        _ax.set_title(TARGET_LABEL[_t])
        _ax.grid(axis="x", visible=False)
        _ax.margins(y=0.25)
    _axes[0].set_ylabel("recall@1 %")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
                bbox_to_anchor=(0.5, -0.07))
    _fig.suptitle("Gradient boosting: tota la graella cap en 1–2 punts, del mateix ordre que la sd entre folds",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Logística.** Recall@1 % segons C (escala logarítmica). Línia: L2; símbols buits: L1.
    """)
    return


@app.cell
def _(COLOR, GRID_TARGETS, INK, MUTED, TARGET_LABEL, best_configs, grid, plt):
    _fig, _axes = plt.subplots(1, len(GRID_TARGETS), figsize=(15, 3.6), sharex=True)
    for _ax, _t in zip(_axes, GRID_TARGETS):
        _c = best_configs["choices"]["lr"][_t]
        _g = grid[(grid.model == "lr") & (grid.target == _t)]
        _ax.axhline(_c["threshold"], color=MUTED, ls="--", lw=1)
        _l2 = _g[_g.penalty == "l2"].sort_values("C")
        _l1 = _g[_g.penalty == "l1"].sort_values("C")
        _ax.errorbar(_l2.C, _l2["recall@1%"], yerr=_l2["recall@1%_sd"], color=COLOR["lr"], lw=1.8,
                     marker="o", ms=5, mec="#fcfcfb", mew=1, capsize=0, elinewidth=1, label="L2")
        _ax.errorbar(_l1.C, _l1["recall@1%"], yerr=_l1["recall@1%_sd"], color=COLOR["lr"], ls="none",
                     marker="o", ms=6, mfc="#fcfcfb", mew=1.5, capsize=0, elinewidth=1, label="L1")
        _sel = _g[_g.config_id == _c["one_sd"]["config_id"]]
        _ax.scatter(_sel.C, _sel["recall@1%"], s=120, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
        _ax.set_xscale("log")
        _ax.set_xlabel("C (menys regularització →)")
        _ax.set_title(TARGET_LABEL[_t])
        _ax.margins(y=0.25)
    _axes[0].set_ylabel("recall@1 %")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
                bbox_to_anchor=(0.5, -0.07))
    _fig.suptitle("Logística: a partir de C = 0,01 la recall és plana; L1 sempre queda per sota",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Random forest.** Recall@1 % segons `min_samples_leaf` (100 o 1000 files per fulla), amb
    `max_features` = sqrt (≈ 6 de 46 variables per partició). 300 arbres fixos, cada un amb un 30 %
    de les files d'entrenament. Només franges (formulació b1).
    """)
    return


@app.cell
def _(COLOR, GRID_TARGETS, HAS_RF, INK, MUTED, TARGET_LABEL, best_configs, grid, mo, plt):
    mo.stop(not HAS_RF, mo.md("_Encara no hi ha resultats del random forest._"))
    _targets = [t for t in GRID_TARGETS if t in best_configs["choices"]["rf"]]
    _fig, _axes = plt.subplots(1, len(_targets), figsize=(3 * len(_targets) + 1, 3.6), squeeze=False)
    _axes = _axes[0]
    _leaves = [100, 1000]
    _mfs = [v for v in ("sqrt", 0.3) if (grid[grid.model == "rf"].max_features.astype(str) == str(v)).any()]
    for _ax, _t in zip(_axes, _targets):
        _c = best_configs["choices"]["rf"][_t]
        _g = grid[(grid.model == "rf") & (grid.target == _t)]
        _ax.axhline(_c["threshold"], color=MUTED, ls="--", lw=1)
        for _i, (_mf, _ls) in enumerate(zip(_mfs, ("-", "--"))):
            _d = _g[_g.max_features.astype(str) == str(_mf)].sort_values("min_samples_leaf")
            _x = [_leaves.index(v) + (_i - 0.5) * 0.06 for v in _d.min_samples_leaf]
            _ax.errorbar(_x, _d["recall@1%"], yerr=_d["recall@1%_sd"], color=COLOR["rf"], ls=_ls, lw=1.6,
                         marker="o", ms=5, mec="#fcfcfb", mew=1, capsize=0, elinewidth=1,
                         label=f"max_features {_mf}".replace(".", ","))
            for _xi, (_, _r) in zip(_x, _d.iterrows()):
                if _r.config_id == _c["one_sd"]["config_id"]:
                    _ax.scatter(_xi, _r["recall@1%"], s=120, facecolor="none", edgecolor=INK, lw=1.4, zorder=5)
                if _r.config_id == _c["best"]["config_id"]:
                    _ax.scatter(_xi, _r["recall@1%"] + 0.012, marker="*", s=70, color=INK, zorder=5)
        _ax.set_xticks(range(2), [str(v) for v in _leaves])
        _ax.set_xlim(-0.5, 1.5)
        _ax.set_xlabel("min_samples_leaf")
        _ax.set_title(TARGET_LABEL[_t])
        _ax.grid(axis="x", visible=False)
        _ax.margins(y=0.25)
    _axes[0].set_ylabel("recall@1 %")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
                bbox_to_anchor=(0.5, -0.07))
    _fig.suptitle("Random forest (franges): recall@1 % de la graella (anell: 1-DE, estrella: millor)",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Quant importa la graella.** Per a cada model i objectiu: rang de recall@1 % entre totes les
    configuracions (en punts) comparat amb la sd entre folds de la millor, i quantes configuracions
    passen el llindar 1-DE. A la logística s'exclou L1 al rang «sense L1».
    """)
    return


@app.cell
def _(GRID_TARGETS, MODELS, MODEL_LABEL, TARGET_LABEL, best_configs, grid, mo, pd):
    _rows = []
    for _m in MODELS:
        for _t in GRID_TARGETS:
            if _t not in best_configs["choices"][_m]:   # rf: bands only
                continue
            _g = grid[(grid.model == _m) & (grid.target == _t)]
            _c = best_configs["choices"][_m][_t]
            _r = {"model": MODEL_LABEL[_m], "objectiu": TARGET_LABEL[_t],
                  "configuracions": len(_g),
                  "mín. recall@1 %": round(_g["recall@1%"].min(), 3),
                  "màx. recall@1 %": round(_g["recall@1%"].max(), 3),
                  "rang (punts)": round(100 * (_g["recall@1%"].max() - _g["recall@1%"].min()), 1),
                  "sd millor (punts)": round(100 * _c["best"]["recall@1%_sd"], 1),
                  "dins 1-DE": _c["n_candidates"]}
            if _m == "lr":
                _l2 = _g[_g.penalty == "l2"]["recall@1%"]
                _r["rang sense L1 / C ≥ 0,01 (punts)"] = round(
                    100 * (_l2[_g.C >= 0.01].max() - _l2[_g.C >= 0.01].min()), 1)
            _rows.append(_r)
    mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=12)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **GB:** el rang de tota la graella és d'1,0–1,8 punts, del mateix ordre que 1–2 sd entre
      folds. Cap hiperparàmetre té un efecte clar i sistemàtic. La profunditat 5 amb
      `learning_rate` = 0,05 (taronja continu) queda a dalt o a prop de dalt a gairebé tots els
      objectius, i `lr` 0,1 amb profunditat 5 i fulla 500 sol ser de les pitjors. La millor
      configuració surt de vegades a la vora de la graella (fulla 500 o 5000), però com que tot és
      pla no cal ampliar-la per guanyar recall; potser sí per calibrar (secció 4).
    - **Logística:** C = 0,001 perd 0,5–3 punts (massa regularitzada) i de C = 0,01 a 10 tot és
      igual. L1 sempre queda per sota de L2 (1,5–5 punts) i és molt més lenta (`saga`).
    - Per tant, la tria d'hiperparàmetres no és on es guanya o es perd: la diferència
      **GB − logística** (4,5–6 punts) és més gran que qualsevol canvi dins de la graella.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Calibratge per fold

    `calib_ratio` = probabilitat mitjana corregida per π / taxa observada al fold de validació.
    Hauria de ser 1; la franja grisa és l'interval (0,67; 1,5) del notebook 02 i el script avisa
    fora de [0,5; 2]. Cada punt és una configuració de la graella en un fold. **El fold 1 en
    taronja**, els folds 0 i 2 en gris. La logística L1 va en un panell a part, amb una altra escala.
    """)
    return


@app.cell
def _(COLOR, GRID_TARGETS, HAS_RF, INK2, MUTED, SURFACE, grid_folds, np, plt):
    _fam = {"GB": grid_folds.model == "gb",
            "Logística L2": grid_folds.config_id.str.startswith("lr_l2"),
            "Logística L1": grid_folds.config_id.str.startswith("lr_l1")}
    if HAS_RF:
        _fam["Random forest"] = grid_folds.model == "rf"
    _fig, _axes = plt.subplots(1, len(_fam), figsize=(14 * len(_fam) / 3, 3.8))
    _rng = np.random.default_rng(0)
    for _ax, (_name, _mask) in zip(_axes, _fam.items()):
        _d = grid_folds[_mask & grid_folds.target.isin(GRID_TARGETS)]
        _ax.axhspan(0.67, 1.5, color=MUTED, alpha=0.10, lw=0, zorder=0)
        _ax.axhline(1, color=MUTED, lw=1)
        for _fo in (0, 2, 1):
            _e = _d[_d.fold == _fo]
            _x = _e.target.map({t: i for i, t in enumerate(GRID_TARGETS)}).to_numpy(float)
            _x = _x + (_fo - 1) * 0.18 + _rng.uniform(-0.05, 0.05, len(_e))
            _ax.scatter(_x, _e.calib_ratio, s=22, lw=0.8, edgecolor=SURFACE, zorder=3,
                        color=COLOR["accent"] if _fo == 1 else ("#8a8984" if _fo == 0 else "#52514e"),
                        label=f"fold {_fo}")
        _ax.set_yscale("log")
        if _name in ("Logística L1", "Random forest"):
            _ax.set_yticks([0.5, 0.67, 1, 1.5, 2, 5, 10, 20],
                           ["0,5", "0,67", "1", "1,5", "2", "5", "10", "20"])
        else:
            _ax.set_ylim(0.8, 1.6)
            _ax.set_yticks([0.8, 0.9, 1, 1.2, 1.4], ["0,8", "0,9", "1", "1,2", "1,4"])
        _ax.minorticks_off()
        _ax.set_xticks(range(len(GRID_TARGETS)), GRID_TARGETS, rotation=0)
        _ax.grid(axis="x", visible=False)
        _ax.set_title(_name)
    _axes[0].set_ylabel("p corregida / taxa observada")
    _h, _l = _axes[0].get_legend_handles_labels()
    _order = [_l.index(f"fold {i}") for i in range(3)]
    _fig.legend([_h[i] for i in _order], [_l[i] for i in _order], loc="lower center", ncol=3,
                bbox_to_anchor=(0.5, -0.06))
    _axes[2].annotate("calibratge perfecte", (-0.3, 1), xytext=(0, 4), textcoords="offset points",
                      ha="left", fontsize=8, color=INK2)
    _fig.suptitle("El fold 1 surt sempre 1,2–1,4; la logística L1 surt entre 4 i 19 vegades massa alta (excepte a y_60)",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell
def _(grid_folds, mo, pd):
    _d = grid_folds.assign(
        familia=grid_folds.model.map({"gb": "GB", "rf": "Random forest"}).fillna(
            grid_folds.config_id.str.slice(0, 5).map({"lr_l2": "Logística L2", "lr_l1": "Logística L1"})),
        train_ratio=grid_folds.train_mean_q / grid_folds.train_pos_rate)
    _t = (_d.groupby(["familia", "fold"])
          .agg(calib_mediana=("calib_ratio", "median"), calib_mín=("calib_ratio", "min"),
               calib_màx=("calib_ratio", "max"),
               ràtio_entrenament_mediana=("train_ratio", "median"))
          .round(2).reset_index())
    _rate = (grid_folds[grid_folds.config_id == "lr_l2_C0.01"]
             .pivot_table(index="target", columns="fold", values="obs_rate"))
    _rate = (_rate.div(_rate.mean(axis=1), axis=0).round(3)
             .rename(columns=lambda f: f"fold {f}").reset_index())
    mo.vstack([
        mo.md("**Resum per família i fold.** `ràtio_entrenament` = q mitjana sense corregir sobre la "
              "mostra d'entrenament / taxa de positius d'aquesta mostra (hauria de ser 1 per a una "
              "logística ben ajustada amb intercept)."),
        mo.ui.table(_t, selection=None, page_size=12),
        mo.md("**Taxa observada de cada fold de validació, relativa a la mitjana dels tres folds.**"),
        mo.ui.table(_rate, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Observacions (no corregides en aquest notebook):**

    - **Fold 1, quocient 1,2–1,4 en tots els models i objectius.** No depèn de la configuració: és
      una propietat de la partició. El fold 1 té una taxa observada un 7 % per sota de la mitjana
      i els seus discs d'entrenament (folds 0 i 2) la tenen per sobre, cosa que explica una part
      (fins a ~1,2) però no tot. Possibles causes per mirar: composició de models de disc diferent
      al fold 1 (algun model gran amb poques fallades que cau sencer en un fold), o els models freqüents
      calculats amb els folds d'entrenament. Amb només 3 folds no es pot distingir de l'atzar de la
      partició per hash; caldrà veure si es repeteix al test temporal.
    - **Logística L1 (`saga`), quocient ~7× (de 4× a 19× segons fold i objectiu), però 1,1–1,5 a
      `y_60`.**
      La pista és la columna `ràtio_entrenament`: la probabilitat **sense corregir** sobre la seva
      pròpia mostra d'entrenament ja és ~7 vegades la taxa de la mostra, quan una logística amb
      intercept convergida la reprodueix exactament. Per tant, el biaix ja és a l'ajust de la branca
      L1, abans de la correcció per π. La hipòtesi de partida era un error de la correcció del
      mostreig en aquesta branca; les dades apunten més aviat que `saga` s'atura (20–60 iteracions,
      `tol` = 1e-4, marcat com a convergit) abans que l'intercept arribi al seu valor, sobretot als
      objectius amb menys positius. Queda com a observació: L1 no s'ha triat mai i no afecta cap
      resultat, però si es vol fer servir cal revisar-ho (p. ex. `tol` més petit o comprovar
      l'intercept).
    - **GB i L2 sense el fold 1:** quocients de 0,9–1,2, coherents amb el notebook 02. El GB amb
      fulles petites i profunditat 5 sobreestima una mica més (fins a 1,2). Recalibrar (Platt o
      isotònica) segueix pendent.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Formulació a (acumulats separats) contra b1 (franges)

    Amb la formulació a, cada horitzó té el seu model i res garanteix que
    $p_7 \le p_{30} \le p_{60}$. Amb b1, la probabilitat acumulada
    $1 - \prod_k (1 - h_k)$ és creixent per construcció. El script compta quantes files i quants
    discs (alguna data) tenen una corba acumulada que baixa (E4).
    """)
    return


@app.cell
def _(mo, pd, run_info):
    _e4 = run_info["e4_monotonicity"]
    _t = pd.DataFrame([{"model": k.split("_")[0], "formulació": k.split("_")[1],
                        "% files que baixen": round(100 * v["share_rows_decreasing"], 3),
                        "% discs amb alguna corba que baixa": round(100 * v["share_drives_decreasing"], 3),
                        "files": v["rows"]} for k, v in _e4.items()])
    mo.ui.table(_t, selection=None)
    return


@app.cell
def _(HORIZONS, MODEL_LABEL, folds, mo, pd):
    _f = folds[(folds.stage == "final") & folds.target.isin(HORIZONS)
               & folds.formulation.isin(["a", "b1_cum"])]
    _rows = []
    for (_m, _t), _d in _f.groupby(["model", "target"]):
        if set(_d.formulation) != {"a", "b1_cum"}:   # rf: no formulation a
            continue
        _p = _d.pivot_table(index="fold", columns="formulation",
                            values=["recall@0.1%", "recall@1%", "pr_auc", "calib_ratio"])
        _row = {"model": MODEL_LABEL[_m], "objectiu": _t}
        for _k, _lab in (("recall@0.1%", "Δ recall@0,1 %"), ("recall@1%", "Δ recall@1 %"),
                         ("pr_auc", "Δ PR-AUC")):
            _diff = 100 * (_p[(_k, "b1_cum")] - _p[(_k, "a")])
            _row[f"{_lab} (punts)"] = round(_diff.mean(), 2)
            _row[f"sd {_lab}"] = round(_diff.std(), 2)
            _row[f"folds b1 > a ({_lab})"] = int((_diff > 0).sum())
        _row["calib a"] = round(_p[("calib_ratio", "a")].mean(), 2)
        _row["calib b1"] = round(_p[("calib_ratio", "b1_cum")].mean(), 2)
        _rows.append(_row)
    _t = pd.DataFrame(_rows)
    _t["objectiu"] = pd.Categorical(_t.objectiu, HORIZONS, ordered=True)
    mo.vstack([
        mo.md("**Diferència aparellada per fold, b1 acumulat − a** (en punts; a 7 dies són el mateix model)."),
        mo.ui.table(_t.sort_values(["model", "objectiu"]), selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Monotonia:** amb la formulació a, el 14,5 % dels discs (3,4 % de les files) tenen almenys
      una corba acumulada que baixa amb el GB, i el 3,8 % amb la logística. Amb b1, 0 % (la
      logística té 1 cas en 100.000 files, arrodoniment de float32 a l'hora de restar).
    - **Rendiment:** l'acumulat de franges no perd res. Amb el GB, a 30 i 60 dies, b1 guanya
      +0,5 i +0,4 punts de recall@1 % de mitjana (2 de 3 folds; el fold 0 perd 0,3–0,9) i el PR-AUC
      puja 0,3–2,2 punts a tots els folds. Amb la logística és pràcticament igual (−0,4 punts de
      recall a 30 dies, +0,2 a 60). A 7 dies és el mateix model.
    - **Calibratge:** l'acumulat del GB surt una mica més alt (≈ 1,15 contra 1,06) perquè suma la
      sobreestimació de cada franja; amb la logística, igual o millor.
    - **Conclusió:** b1 dona una probabilitat acumulada coherent (no baixa mai) sense cost de
      rendiment. És la formulació natural per a la corba de risc que demana el professor.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prediccions fora de fold

    Si hi ha `out/cv/oof_<model>_a.parquet` i `oof_<model>_b1.parquet` (són al homelab, no a la
    còpia local perquè no es versionen), es mostren corbes acumulades d'exemple i un diagrama de
    calibratge amb totes les files de desenvolupament.
    """)
    return


@app.cell
def _(CV, MODELS, mo):
    # out-of-fold examples compare a and b1, so only models with both formulations (not rf)
    oof_paths = {(_m, _f): CV / f"oof_{_m}_{_f}.parquet" for _m in MODELS if _m != "rf" for _f in ("a", "b1")}
    oof_models = [_m for _m in MODELS if _m != "rf"
                  if oof_paths[(_m, "a")].exists() and oof_paths[(_m, "b1")].exists()]
    _missing = [p.name for p in oof_paths.values() if not p.exists()]
    if oof_models:
        _msg = mo.callout(mo.md(f"Prediccions fora de fold trobades per a: {', '.join(oof_models)}."
                                + (f" Falten: {', '.join(_missing)}." if _missing else "")), kind="success")
    else:
        _msg = mo.callout(mo.md(
            f"**No hi ha prediccions fora de fold a `{CV}`** ({', '.join(_missing)}). "
            "Són al homelab (no es versionen). Copia-les a `out/cv/` per veure les corbes "
            "d'exemple i el calibratge; la resta del notebook no les necessita."), kind="warn")
    _msg
    return (oof_models, oof_paths)


@app.cell
def _(np, oof_models, oof_paths, pd, pq):
    def _load(m):
        _a = pq.read_table(oof_paths[(m, "a")],
                           columns=["date", "serial_number", "fold", "y_7", "y_30", "y_60",
                                    "p_7", "p_30", "p_60"]).to_pandas()
        _b = pq.read_table(oof_paths[(m, "b1")],
                           columns=["serial_number", "h_0_7", "h_7_30", "h_30_60",
                                    "cum_7", "cum_30", "cum_60"]).to_pandas()
        # both files are written from the same row order by cv_models.py
        assert len(_a) == len(_b) and (_a.serial_number.to_numpy() == _b.serial_number.to_numpy()).all()
        return pd.concat([_a, _b.drop(columns="serial_number")], axis=1)

    oof = {_m: _load(_m) for _m in oof_models}
    for _m, _d in oof.items():
        _d["decreasing_a"] = (_d.p_7 > _d.p_30) | (_d.p_30 > _d.p_60)
        _d["sample_key"] = np.random.default_rng(0).random(len(_d))
    return (oof,)


@app.cell
def _(COLOR, INK2, MODEL_LABEL, mo, oof, plt):
    mo.stop(not oof, mo.md("_Sense prediccions fora de fold: no es mostren corbes d'exemple._"))

    def _examples(d):
        # 3 rows whose (a) curve decreases and 3 positives at 60 days, picked reproducibly
        _dec = d[d.decreasing_a].nsmallest(3, "sample_key")
        _pos = d[(d.y_60 == 1) & ~d.decreasing_a].nsmallest(3, "sample_key")
        return list(_dec.itertuples()) + list(_pos.itertuples())

    _fig, _axes = plt.subplots(len(oof), 6, figsize=(15, 2.9 * len(oof)), squeeze=False)
    for _i, (_m, _d) in enumerate(oof.items()):
        for _ax, _r in zip(_axes[_i], _examples(_d)):
            _ax.plot([0, 7, 30, 60], [0, _r.p_7, _r.p_30, _r.p_60], "-o", color=COLOR[_m], ms=4,
                     label="a · model per horitzó")
            _ax.plot([0, 7, 30, 60], [0, _r.cum_7, _r.cum_30, _r.cum_60], "--s", color=INK2, ms=4,
                     lw=1.4, label="b1 · acumulat de franges")
            _ev = "falla ≤ 60 d" if _r.y_60 == 1 else ("no falla" if _r.y_60 == 0 else "desconegut")
            _ax.set_title(f"{str(_r.serial_number)[:10]} · {str(_r.date)[:10]}", fontsize=9)
            _ax.text(0.02, 0.95, _ev, transform=_ax.transAxes, fontsize=8, color=INK2, va="top")
            _ax.set_xticks([0, 7, 30, 60])
            _ax.set_xlabel("dies")
        _axes[_i, 0].set_ylabel(f"{MODEL_LABEL[_m]}\nP(falla ≤ t)")
    _fig.legend(*_axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2,
                bbox_to_anchor=(0.5, -0.04))
    _fig.suptitle("Corbes acumulades d'exemple: 3 files on la formulació a baixa i 3 positius a 60 dies",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.05, 1, 1))
    _fig
    return


@app.cell
def _(COLOR, HORIZONS, INK2, MODEL_LABEL, MUTED, TARGET_LABEL, mo, np, oof, plt):
    mo.stop(not oof, mo.md("_Sense prediccions fora de fold: no es mostra el diagrama de calibratge._"))

    def _reliability(p, y, n_bins=15):
        # equal-count bins on the predicted probability
        _ok = ~np.isnan(y)
        p, y = p[_ok].astype(np.float64), y[_ok]
        _order = np.argsort(p)
        _bins = np.array_split(_order, n_bins)
        return (np.array([p[b].mean() for b in _bins]), np.array([y[b].mean() for b in _bins]))

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for _ax, _t in zip(_axes, HORIZONS):
        _h = _t.split("_")[1]
        for _m, _d in oof.items():
            _y = _d[_t].to_numpy(np.float64)
            for _col, _ls, _lab in ((f"p_{_h}", "-", "a"), (f"cum_{_h}", "--", "b1")):
                _px, _py = _reliability(_d[_col].to_numpy(), _y)
                _ax.plot(_px, _py, _ls, color=COLOR[_m], marker="o" if _ls == "-" else None, ms=4,
                         lw=2 if _ls == "-" else 1.4, label=f"{MODEL_LABEL[_m]} · {_lab}")
        _ax.set_xscale("log")
        _ax.set_yscale("log")
        _lim = _ax.get_xlim()
        _ax.plot(_lim, _lim, ":", color=MUTED, lw=1.2)
        _ax.set_title(TARGET_LABEL[_t])
        _ax.set_xlabel("probabilitat predita (mitjana del grup)")
    _axes[0].set_ylabel("taxa observada")
    _axes[0].annotate("calibratge perfecte", (0.5, 0.5), xycoords="axes fraction", rotation=35,
                      fontsize=8, color=INK2)
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
                bbox_to_anchor=(0.5, -0.05))
    _fig.suptitle("Calibratge fora de fold (15 grups de la mateixa mida, tots els folds)",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.06, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    1. **El GB és el millor model a tots els horitzons i pressupostos.** Amb l'1 % d'alertes per
       dimecres detecta el 64 % de les fallades a 7 dies, el 54 % a 30 i el 48 % a 60. Són 13–14,5
       punts més que la millor regla (R2, pujada d'un comptador en 7 dies) i 4,5–6 més que la
       logística. La dispersió entre folds és de 0,4–1 punt.
    2. **Els hiperparàmetres gairebé no importen.** Tota la graella del GB cap en 1–2 punts i la
       logística és plana a partir de C = 0,01. La regla 1-DE tria models més simples sense perdre
       res apreciable. No cal ampliar la graella per guanyar recall.
    3. **Formulació b1 (franges):** la probabilitat acumulada mai no baixa (contra un 14,5 % dels
       discs amb el GB per horitzons separats) i iguala o millora la formulació a. És la candidata
       per a la corba de risc final.
    4. **Calibratge:** GB i logística L2 donen quocients de 0,9–1,2, excepte el fold 1, que surt
       sistemàticament 1,2–1,4 (propietat de la partició, per investigar). La logística L1 està
       descalibrada ~7× ja sobre la seva mostra d'entrenament, cosa que apunta a l'ajust amb `saga`
       més que a la correcció del mostreig; no s'ha triat mai. Cal recalibrar abans de donar
       probabilitats absolutes.
    5. **Pendent:** avaluació al test temporal (gener–abril 2026) amb bootstrap per disc,
       recalibratge, i revisar R3. Totes les xifres absolutes s'han de llegir amb la reserva de la
       circularitat de les etiquetes (SMART 5, 187, 188, 197, 198).
    """)
    return


if __name__ == "__main__":
    app.run()
