import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    return Path, mdates, mo, np, pd, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 03 · Validació creuada

    En aquest notebook mostrem com separem les dades per avaluar els models i justifiquem la
    partició que fem servir per a la validació creuada.

    Separem l'entrenament del test amb almenys 63 dies, més que l'horitzó més llarg (60 dies),
    perquè les etiquetes $y_t$ de l'entrenament no vegin fallades del futur (i, de passada, ens
    traiem de sobre l'efecte de les festes). Dins de l'entrenament, agrupem les files d'un mateix
    dispositiu en un mateix grup per evitar una altra fuita entre entrenament i validació: si el
    model veu files d'un disc durant l'entrenament, en pot retenir informació que no ens interessa
    i, a la validació, els resultats sortirien inflats perquè ja hauria observat aquell dispositiu
    i el seu estat.

    També provem altres maneres de fer la partició amb un random forest i, finalment, fem la
    validació creuada i avaluem amb el test els models finals. Les execucions principals dels
    models són scripts externs, i el notebook només llegeix les sortides d'aquests scripts,
    executats prèviament.
    """)
    return


@app.cell
def _(Path, mo):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    OUT = BASE / "out"
    FIG_DIR = OUT / "figures"
    WRITE_OUTPUT = str(mo.cli_args().get("write", "0")) not in ("0", "", "false", "False")
    LABEL_CUTOFF = "2025-11-16"
    DATA_END = "2026-06-30"
    TARGETS = ["y_7", "y_30", "y_60", "b_0_7", "b_7_30", "b_30_60"]
    TARGET_LABEL = {"y_7": "falla en 7 dies", "y_30": "falla en 30 dies", "y_60": "falla en 60 dies",
                    "b_0_7": "franja 0–7", "b_7_30": "franja 7–30", "b_30_60": "franja 30–60"}
    # Categorical slots of the reference palette
    COLOR = {"dev": "#257de0", "test": "#f47230", "gap": "#9aa0a6"}
    return BASE, COLOR, DATA_END, FIG_DIR, LABEL_CUTOFF, OUT, TARGETS, TARGET_LABEL, WRITE_OUTPUT


@app.cell
def _(OUT, TARGETS, pd):
    _cols = ["date", "serial_number"] + TARGETS
    labels = pd.concat([
        pd.read_parquet(OUT / "cv" / "oof_gb_b1.parquet", columns=_cols + ["fold"]).assign(split="desenvolupament"),
        pd.read_parquet(OUT / "test" / "test_pred_gb_b1.parquet", columns=_cols).assign(split="test", fold=-1),
    ], ignore_index=True)
    labels["date"] = pd.to_datetime(labels["date"])
    return (labels,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Visualitzem breument la partició de les dades en una línia temporal.
    """)
    return


@app.cell
def _(COLOR, DATA_END, FIG_DIR, LABEL_CUTOFF, WRITE_OUTPUT, labels, mdates, pd, plt):
    _dev = sorted(labels.loc[labels.split == "desenvolupament", "date"].unique())
    _test = sorted(labels.loc[labels.split == "test", "date"].unique())
    _fig, _ax = plt.subplots(figsize=(11, 2.6))
    _ax.scatter(_dev, [1] * len(_dev), color=COLOR["dev"], s=36, label=f"Desenvolupament ({len(_dev)} dates)", zorder=3)
    _ax.scatter(_test, [1] * len(_test), color=COLOR["test"], s=36, label=f"Test ({len(_test)} dates)", zorder=3)
    _ax.axvspan(_dev[-1], _test[0], color=COLOR["gap"], alpha=0.18, label=f"Separació ({(_test[0] - _dev[-1]).days} dies)")
    _ax.axvline(pd.Timestamp(LABEL_CUTOFF), color=COLOR["dev"], linestyle="--", linewidth=1.2)
    _ax.annotate("tall de les etiquetes\nde desenvolupament", (pd.Timestamp(LABEL_CUTOFF), 1.25), fontsize=8.5,
                 ha="center", color="black")
    _ax.axvline(pd.Timestamp(DATA_END), color=COLOR["test"], linestyle="--", linewidth=1.2)
    _ax.annotate("fi de les dades\n(etiquetes de test)", (pd.Timestamp(DATA_END), 1.25), fontsize=8.5, ha="center")
    _ax.set_ylim(0.6, 1.6)
    _ax.set_yticks([])
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
    _ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=9)
    for _s in ("left", "right", "top"):
        _ax.spines[_s].set_visible(False)
    _ax.set_title("Dates de referència: desenvolupament, separació i test")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "validacio_particio.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Definim la variable objectiu $y_t$ com una variable binària, on $L$ és la data de referència de
    la fila:

    - $y_t = 1$ si el disc falla dins de l'interval $(L, L+t]$;
    - $y_t = 0$ si el disc arriba viu a $L+t$;
    - $y_t$ és desconeguda (nul·la) si el disc desapareix del dataset abans de $L+t$ sense fallar
      o, a l'entrenament, si $L+t$ passa del 16-11-2025.

    Les franges $(a, b]$ funcionen igual, però només tenen etiqueta si el disc ha arribat viu a
    $L+a$. Per exemple, la franja de 7 a 30 dies només té etiqueta si el disc segueix viu a $L+7$.
    """)
    return


@app.cell
def _(TARGETS, TARGET_LABEL, labels, mo, pd):
    _rows = []
    for _split, _g in labels.groupby("split", sort=False):
        for _t in TARGETS:
            _y = _g[_t]
            _rows.append({"partició": _split, "objectiu": f"{_t} ({TARGET_LABEL[_t]})",
                          "files": len(_y), "discs": _g.serial_number.nunique(),
                          "positius": int((_y == 1).sum()),
                          "discs positius": _g.loc[_y == 1, "serial_number"].nunique(),
                          "desconegudes (%)": round(100 * _y.isna().mean(), 2),
                          "taxa (%)": round(100 * float(_y.mean()), 3)})
    counts = pd.DataFrame(_rows)
    _folds = (labels[labels.split == "desenvolupament"].groupby("fold")
              .agg(files=("y_30", "size"), discs=("serial_number", "nunique"), positius_y30=("y_30", lambda s: int((s == 1).sum()))))
    mo.vstack([mo.ui.table(counts, selection=None), mo.md("**Grups de `GroupKFold` (per disc) al desenvolupament:**"), _folds])
    return (counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Provem altres mètodes de validació per comprovar si hi ha fuites de dades a l'entrenament.
    Entrenem el mateix random forest, amb les mateixes dades i el mateix objectiu (fallar en 30
    dies), i el validem de quatre maneres:

    - **K-fold per fila:** les files d'un mateix disc poden caure a entrenament i a validació.
    - **OOB** (out-of-bag): la validació interna del random forest, que té el mateix problema.
    - **GroupKFold per disc:** la nostra.
    - **Test temporal:** entrenat amb el 2025 i avaluat amb el 2026.
    """)
    return


@app.cell
def _(OUT, mo, pd):
    _p = OUT / "e6" / "e6_summary.csv"
    e6 = pd.read_csv(_p) if _p.exists() else None
    e6_folds = pd.read_csv(OUT / "e6" / "e6_metrics.csv") if _p.exists() else None
    mo.stop(e6 is None, mo.md("Falta `out/e6/`: executa `scripts/validation_e6.py`."))
    return e6, e6_folds


@app.cell
def _(COLOR, FIG_DIR, WRITE_OUTPUT, e6, np, plt):
    _order = ["kfold_fila", "oob", "groupkfold", "test"]
    _label = {"kfold_fila": "K-fold\nper fila", "oob": "OOB", "groupkfold": "GroupKFold\nper disc", "test": "Test\ntemporal"}
    _col = {"kfold_fila": COLOR["gap"], "oob": COLOR["gap"], "groupkfold": COLOR["dev"], "test": COLOR["test"]}
    _e = e6.set_index("scheme").reindex(_order)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    for _ax, (_m, _t) in zip(_axes, (("recall@1%", "Fallades detectades amb l'1 % (%)"), ("pr_auc", "PR-AUC"))):
        _v = _e[_m].to_numpy() * (100 if _m.startswith("recall") else 1)
        _sd = _e.get(f"{_m}_std")
        _sd = (_sd.fillna(0).to_numpy() * (100 if _m.startswith("recall") else 1)) if _sd is not None else None
        _x = np.arange(len(_order))
        _ax.bar(_x, _v, yerr=_sd, capsize=3, color=[_col[s] for s in _order], width=0.6)
        for _xi, _vi in zip(_x, _v):
            _txt = f"{_vi:.3f}" if _m == "pr_auc" else f"{_vi:.1f}"
            _ax.text(_xi, _vi / 2, _txt.replace(".", ","), ha="center", va="center", fontsize=10, color="white")
        _ax.set_xticks(_x)
        _ax.set_xticklabels([_label[s] for s in _order])
        _ax.set_title(_t)
        _ax.grid(True, axis="y", alpha=0.25)
    _fig.suptitle("Random forest, fallar en 30 dies: la mateixa mostra amb quatre validacions")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "validacio_e6.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ara contrastem els models resultants de la validació creuada amb el conjunt de test. Observem
    els resultats (fallades detectades amb l'1 % d'alertes) a la taula següent.
    """)
    return


@app.cell
def _(OUT, mo, pd):
    _cv = pd.read_csv(OUT / "cv" / "cv_summary.csv")
    _cv = _cv[(_cv.stage == "final") & (_cv.formulation == "b1_cum")][["model", "target", "recall@1%", "recall@1%_sd"]]
    _te = pd.read_csv(OUT / "test" / "test_metrics.csv")
    _te = _te[(_te.segment == "all") & _te.scorer.isin(["gb_b1", "lr_b1", "rf_b1"]) & _te.target.isin(["y_7", "y_30", "y_60"])]
    _te = _te.assign(model=_te.scorer.str[:2])[["model", "target", "recall@1%"]]
    _m = _cv.merge(_te, on=["model", "target"], suffixes=(" CV", " test"))
    _m["model"] = _m.model.map({"gb": "Gradient boosting", "lr": "Logística", "rf": "Random forest"})
    _m["CV"] = _m.apply(lambda r: f"{r['recall@1% CV']:.3f} ± {r['recall@1%_sd']:.3f}", axis=1)
    _m["test"] = _m["recall@1% test"].round(3)
    _m["test − CV (punts)"] = (100 * (_m["recall@1% test"] - _m["recall@1% CV"])).round(1)
    cv_vs_test = _m[["model", "target", "CV", "test", "test − CV (punts)"]]
    mo.ui.table(cv_vs_test, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Les altres maneres de validar donen resultats molt semblants: barrejar files d'un mateix disc
    infla la xifra només 1 punt, però validem per disc perquè és l'única partició que imita discs
    que el model no ha vist mai.

    A la validació creuada i al test, els models queden ordenats igual. Amb aquests resultats no
    podem dir que el gradient boosting sigui millor que el random forest, però sí que tots dos són
    millors que la regressió logística. Al test detectem més fallades perquè hi ha més fallades
    «brutes», de discs que ja tenien algun comptador d'error pujat a la data de referència (a 30
    dies, el 76 % de les fallades del test contra el 69 % de l'entrenament), i aquestes són més
    fàcils de detectar. Per tant, és un resultat esperat.
    """)
    return


if __name__ == "__main__":
    app.run()
