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
    # 04 · Fine-tuning i selecció de models

    En aquest notebook fem una cerca d'hiperparàmetres per als diferents models que comparem:
    gradient boosting, regressió logística i random forest. Cada configuració s'avalua amb la
    validació creuada per disc del notebook 03, i triem la més simple que queda a menys d'una
    desviació estàndard de la millor.

    Comparem els models amb regles de referència (baseline), cosa que ens serveix per determinar el
    guany dels models respecte d'una regla simple i quantificar quanta informació recullen els
    models més enllà d'aquesta regla. Determinem també com de sensibles són els diferents models a
    les variacions dels hiperparàmetres en el nostre cas particular. Finalment, comparem dues
    maneres de predir: un model per a cada horitzó (7, 30 i 60 dies) o un model per a cada franja
    (0–7, 7–30 i 30–60 dies) combinats en una probabilitat acumulada.

    Els resultats surten de l'script `cv_models.py` (extern al notebook).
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La taula següent mostra la configuració triada per a cada model. El model final prediu cada
    franja per separat, així que hi ha una configuració per franja, i la recall és la de la
    probabilitat acumulada a 7, 30 i 60 dies (mitjana dels 3 folds).
    """)
    return


@app.cell
def _(BANDS, MODEL_LABEL, best_configs, json, mo, pd, summary):
    def _describe(params):
        _p = json.loads(params)
        if "learning_rate" in _p:
            return f"lr {_p['learning_rate']} · prof. {_p['max_depth']} · fulla {_p['min_samples_leaf']}"
        if "C" in _p:
            return f"{_p['penalty'].upper()} · C = {_p['C']}"
        return f"{_p['max_features']} · fulla {_p['min_samples_leaf']}"

    _grid = summary[summary.stage == "grid"].set_index(["model", "target", "config_id"])
    _cum = summary[(summary.stage == "final") & (summary.formulation == "b1_cum")].set_index(["model", "target"])
    _rows = []
    for _m, _ct in best_configs["choices"].items():
        _row = {"model": MODEL_LABEL[_m]}
        for _b, _lab in zip(BANDS, ["0–7 dies", "7–30 dies", "30–60 dies"]):
            _row[f"configuració {_lab}"] = _describe(_grid.loc[(_m, _b, _ct[_b]["one_sd"]["config_id"]), "params"])
        for _t, _lab in (("y_7", "7"), ("y_30", "30"), ("y_60", "60")):
            _row[f"recall@1 % a {_lab} dies"] = f"{100 * _cum.loc[(_m, _t), 'recall@1%']:.1f}".replace(".", ",")
        _rows.append(_row)
    mo.ui.table(pd.DataFrame(_rows), selection=None, show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Provem els models i els comparem amb tres regles fixes, sense aprenentatge. **R1** compta
    quants dels cinc comptadors d'error (SMART 5, 187, 188, 197 i 198) són més grans que 0: segons
    els articles de Backblaze, són els comptadors que fan servir per vigilar els discs durs. **R2**
    i **R3** són regles nostres, més arbitràries: R2 compta quants d'aquests comptadors han pujat
    els últims 7 dies, i R3 suma el logaritme dels cinc comptadors. Hi afegim també la taxa de
    fallada per model i edat del disc, que no mira cap SMART.
    """)
    return


@app.cell
def _(BASELINE_LABEL, HORIZONS, MODEL_LABEL, baselines, mo, pd, summary):
    _fin = summary[(summary.stage == "final") & (summary.formulation == "b1_cum")]
    _cols = {"y_7": "7 dies", "y_30": "30 dies", "y_60": "60 dies"}
    _models = _fin.pivot(index="model", columns="target", values="recall@1%")
    _models.index = _models.index.map(MODEL_LABEL)
    _rules = baselines.pivot(index="referencia", columns="objectiu", values="recall_1pct")
    _rules.index = _rules.index.map(lambda r: BASELINE_LABEL.get(r, r))
    model_vs_rules = (pd.concat([_models, _rules])[HORIZONS] * 100).sort_values("y_7", ascending=False)
    model_vs_rules.columns = [f"recall@1 % a {_cols[c]}" for c in model_vs_rules.columns]
    mo.ui.table(model_vs_rules.round(1).reset_index(names="mètode"), selection=None,
                show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La millor regla és R2; R1 i R3 detecten menys fallades i no aporten res significatiu respecte
    de R2. Tot i així, els models milloren R2 entre 8 i 15 punts. La regla R2 és bona en part
    perquè Backblaze decideix que un disc ha fallat mirant, en part, aquests mateixos comptadors,
    que també són variables dels models.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Gradient boosting.** Provem 12 configuracions diferents: taxa d'aprenentatge (0,05 o 0,1),
    profunditat i mida mínima de la fulla (500, 2000 o 5000 files). A la figura, el color és la
    profunditat i el traç, la taxa d'aprenentatge; la línia grisa és el llindar de la regla d'una
    desviació estàndard, l'anell marca la configuració triada i l'estrella, la millor. Concloem
    que el gradient boosting no és gaire sensible a la variació dels hiperparàmetres: de la millor
    a la pitjor configuració hi ha només 1–2 punts, el mateix ordre que la variació entre folds.
    Per tant, triem la configuració més simple: profunditat 3, amb una taxa d'aprenentatge de 0,05
    o 0,1 i una fulla de 500 o 2000 files segons la franja.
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
    **Regressió logística.** Variem la regularització C (en escala logarítmica) amb penalització
    L2 (línia) i L1 (símbols buits). Amb C = 0,001 el model està massa regularitzat i perd fins a 3
    punts; de C = 0,01 a 10 el resultat és el mateix. Triem L2 amb C = 0,01: és el valor més
    regularitzat que no perd recall, i L2 compensa més que L1 perquè detecta més fallades i
    s'entrena molt més ràpid.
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
    **Random forest.** Variem la mida mínima de la fulla: 100 o 1000 files. És el model al qual
    més afecta la variació dels hiperparàmetres: amb fulles de 100 files detecta entre 4 i 6 punts
    més que amb fulles de 1000. Amb fulles de 1000 els arbres són massa grollers i el model no
    aprofita tota la informació (subajust). Per tant, triem fulles de 100 files.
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
    Resumint, la taula mostra per a cada model i objectiu el rang de recall entre totes les
    configuracions, comparat amb la desviació entre folds de la millor, i quantes configuracions
    passen el llindar de la regla d'una desviació estàndard.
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
    La tria d'hiperparàmetres no és on es guanya o es perd: la diferència entre tipus de model
    (el gradient boosting treu entre 4,5 i 6 punts a la logística) és més gran que qualsevol canvi
    dins de la graella, excepte la mida de la fulla del random forest.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ara entrenem models formulant l'objectiu d'una altra manera. Fins ara hem entrenat un model
    per separat per a la probabilitat de fallar en menys de $t$ dies ($y_7$, $y_{30}$ i $y_{60}$,
    formulació a). Ara entrenem un model per a cada franja, de 0 a 7, de 7 a 30 i de 30 a 60 dies,
    que diu si el disc falla dins de la franja sabent que ha arribat viu al seu inici, i combinem
    les tres franges en la probabilitat acumulada $1 - \prod_k (1 - h_k)$ (formulació b1).

    Ho fem perquè, si entrenem models per separat per a cada horitzó, no podem garantir que les
    probabilitats siguin creixents amb el nombre de dies: un disc podria tenir més probabilitat de
    fallar en 7 dies que en 30. Amb la formulació per franges ens traiem aquest problema de sobre,
    cosa que facilita la interpretació del resultat.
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
    Observem que amb la formulació a el 14,5 % dels discs tenen alguna probabilitat acumulada que
    baixa en allargar l'horitzó amb el gradient boosting, i el 3,8 % amb la logística; amb les
    franges, cap. A més, no perdem res: el gradient boosting guanya mig punt a 30 i 60 dies, una
    diferència petita, dins de la variació entre folds.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    El gradient boosting i el random forest són els millors models, amb resultats pràcticament
    iguals, i milloren la regla R2 entre 13 i 15 punts. Triem el gradient boosting perquè té un
    PR-AUC una mica més alt i s'entrena més ràpid. La tria d'hiperparàmetres gairebé no afecta
    aquesta decisió, excepte la mida de la fulla del random forest. La formulació alternativa per
    franges és millor per interpretar els resultats, perquè la probabilitat acumulada no baixa mai,
    i dona resultats iguals o lleugerament millors.
    """)
    return


if __name__ == "__main__":
    app.run()
