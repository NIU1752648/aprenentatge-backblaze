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
    # 02 · Validació: partició, recomptes i E6

    Com s'han separat les dades per triar models i per avaluar-los, i per què:

    1. **Partició temporal:** 40 dates de desenvolupament (dimecres del 5-2 al 5-11-2025), una
       separació de 63 dies i 17 dates de test (del 7-1 al 29-4-2026). Les etiquetes de
       desenvolupament es tallen el 16-11-2025 (abans de les festes); les de test arriben al
       30-6-2026. Dins del desenvolupament, `GroupKFold` per disc (3 grups).
    2. **Recomptes per horitzó i franja:** files, discs, positius i etiquetes desconegudes.
    3. **E6:** la mateixa xifra amb quatre validacions (K-fold per fila, OOB, `GroupKFold` per
       disc i test temporal), amb el random forest (`scripts/validation_e6.py`, `out/e6/`).
    4. **Validació creuada contra test** dels models finals.

    Llegeix `out/cv/oof_gb_b1.parquet` i `out/test/test_pred_gb_b1.parquet` (etiquetes),
    `out/cv/cv_summary.csv`, `out/test/test_metrics.csv` i `out/e6/`. Uns 15 s. Amb
    `-- --write 1` desa les figures a `out/figures/validacio_*.png`.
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
    ## 1 · Partició temporal

    Cada punt és una data de referència L. La finestra d'etiqueta més llarga (60 dies) de
    l'última data de desenvolupament acaba abans de la primera de test, i el tall de les etiquetes
    de desenvolupament (16-11-2025) fa que cap fallada comptada a l'entrenament caigui dins d'una
    finestra d'etiqueta de test.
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
    ## 2 · Recomptes per horitzó i franja

    $y_t$ = el disc falla dins de $(L, L+t]$; desconeguda si surt de les dades abans sense fallar
    (o, al desenvolupament, si $L+t$ passa del 16-11-2025). La franja $(a, b]$ només té etiqueta
    si el disc ha arribat viu a $L+a$.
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


@app.cell
def _(COLOR, FIG_DIR, WRITE_OUTPUT, labels, plt):
    _r = labels.groupby(["split", "date"]).y_30.agg(lambda s: 100 * s.mean()).reset_index()
    _fig, _ax = plt.subplots(figsize=(11, 3.4))
    for _split, _key in (("desenvolupament", "dev"), ("test", "test")):
        _s = _r[_r.split == _split]
        _ax.plot(_s.date, _s.y_30, marker="o", markersize=4, linewidth=1.6, color=COLOR[_key], label=_split.capitalize())
    _ax.set_ylabel("Taxa de fallada a 30 dies (%)")
    _ax.set_ylim(0, None)
    _ax.grid(True, alpha=0.25)
    _ax.legend(frameon=False)
    _ax.set_title("Taxa de fallada a 30 dies per data de referència")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "validacio_taxa_per_data.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · E6: la xifra depèn de com es valida

    El mateix random forest (fulla mínima 100, `max_features` sqrt, 100 arbres), la mateixa
    mostra d'entrenament (totes les fallades i el 15 % dels discs sense fallada, 1 de cada 2
    dates per disc) i el mateix objectiu ($y_{30}$). Quatre maneres d'estimar com funcionarà:

    - **K-fold per fila:** les files setmanals d'un mateix disc cauen a entrenament i a
      validació. El model reconeix el disc.
    - **OOB** (out-of-bag): cada arbre es valida amb les files que no ha vist, però sí que ha vist
      altres setmanes del mateix disc.
    - **`GroupKFold` per disc:** la validació del projecte.
    - **Test temporal:** entrenat amb tot el desenvolupament, avaluat el 2026.

    Les mètriques es calculen amb pesos (1 / π per als negatius de la mostra), de manera que el
    pressupost de l'1 % és l'1 % del parc sencer.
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
    _fig.suptitle("E6: random forest, y_30, la mateixa mostra amb quatre validacions")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "validacio_e6.png", dpi=150)
    _fig
    return


@app.cell
def _(e6, mo):
    _cols = ["scheme", "recall@0.1%", "recall@1%", "recall@5%", "pr_auc", "roc_auc", "calib_ratio", "n_rows", "n_pos"]
    _t = e6[[c for c in _cols if c in e6.columns]].copy()
    for _c in _t.columns[1:-2]:
        _t[_c] = _t[_c].round(3)
    mo.vstack([mo.md("**E6, mitjana dels grups** (el test i l'OOB són una sola avaluació):"), mo.ui.table(_t, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Validació creuada contra test (models finals)

    Detecció amb l'1 % d'alertes de la probabilitat acumulada dels models per franges (b1), amb
    la configuració triada per la regla d'una desviació estàndard. CV: mitjana dels 3 grups per
    disc al desenvolupament; test: les 17 dates de 2026.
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
    mo.vstack([mo.ui.table(cv_vs_test, selection=None),
               mo.md("El test surt igual o millor que la CV, i l'ordre entre models es manté. La millora a 30 i "
                     "60 dies s'explica sobretot per la composició del test: hi ha més fallades de discs que "
                     "ja tenien algun comptador d'error a L (vegeu `06_test.py`).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Conclusions

    - **E6: amb aquest random forest, barrejar files del mateix disc només infla una mica la
      xifra.** Detecció amb l'1 %: K-fold per fila 0,546 i OOB 0,551 contra 0,537 del
      `GroupKFold` per disc (+0,9 i +1,4 punts, dins de la desviació entre grups, 2,3 punts). La
      ROC-AUC sí que puja més (0,928 i 0,934 contra 0,912). La fuita és petita perquè la fulla
      mínima és de 100 files i cada disc en té com a molt 20 a la mostra: el bosc no pot
      memoritzar discs concrets. Amb un model més flexible (fulles petites) la fuita seria més
      gran, però això no s'ha provat. Validar per disc continua sent el que toca: és l'únic
      esquema que reprodueix la situació real (discs que el model no ha vist mai).
    - **El test temporal surt més alt que tots els esquemes de desenvolupament** (0,609). No és
      una fuita: és el canvi de composició del test (més fallades de discs ja marcats). La
      calibració sí que empitjora al test (ràtio 1,25 contra 0,97): les probabilitats depenen de
      la taxa de base, que canvia, mentre que l'ordenació aguanta.
    - **Els models finals (secció 4)** es comporten igual: el test supera la CV a 30 i 60 dies i
      l'ordre entre models es manté.
    """)
    return


if __name__ == "__main__":
    app.run()
