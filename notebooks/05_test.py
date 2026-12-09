import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    return Path, mo, np, pd, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 05 · Resultats al test

    En aquest notebook avaluem els models finals al conjunt de test, que és posterior en el temps a
    l'entrenament (17 dimecres, del 7-1 al 29-4-2026). Els models s'entrenen un sol cop amb totes
    les dates d'entrenament i la configuració triada al notebook 04, i s'avaluen un sol cop al test.

    Seguim una escala de complexitat: la regla R2 (sense aprenentatge), la regressió logística, el
    random forest i el gradient boosting. Mesurem el percentatge de fallades detectades amb l'1 %
    d'alertes cada dimecres i calculem intervals de confiança del 95 % amb bootstrap per disc: es
    remostregen discs sencers, amb totes les seves files, perquè les files d'un mateix disc estan
    correlacionades. Els models fan servir la formulació per franges.

    Els resultats surten de l'script `test_eval.py` (extern al notebook).
    """)
    return


@app.cell
def _(Path, mo, pd):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    TEST = BASE / "out" / "test"
    metrics = pd.read_csv(TEST / "test_metrics.csv")
    boot = pd.read_csv(TEST / "test_bootstrap_ci.csv")

    HORIZONS = ["y_7", "y_30", "y_60"]
    H_LABEL = {"y_7": "7 dies", "y_30": "30 dies", "y_60": "60 dies"}
    # complexity ladder: rule without learning -> logistic -> random forest -> gradient boosting
    LADDER = ["R2_pujada_7d", "lr_b1", "rf_b1", "gb_b1"]
    NAME = {"R2_pujada_7d": "Regla R2", "lr_b1": "Regressió logística",
            "rf_b1": "Random forest", "gb_b1": "Gradient boosting"}
    COMPARISONS = {"gb_b1-best_baseline": "GB − regla R2", "gb_b1-lr_b1": "GB − logística",
                   "gb_b1-rf_b1": "GB − random forest"}
    SEGMENT_LABEL = {"all": "Tot el test", "from_2026-01-21": "Des del 21-1-2026",
                     "new_drives": "Només discs nous"}
    return (
        COMPARISONS,
        HORIZONS,
        H_LABEL,
        LADDER,
        NAME,
        SEGMENT_LABEL,
        boot,
        metrics,
    )


@app.cell
def _(plt):
    COLOR = {"R2_pujada_7d": "#8a8984", "lr_b1": "#1baf7a", "rf_b1": "#8a5cd6", "gb_b1": "#2a78d6"}
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    SURFACE = "#fcfcfb"
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "font.size": 9.5, "figure.dpi": 110, "legend.frameon": False,
    })
    return COLOR, INK2


@app.cell
def _():
    def pct(v, nd=1):
        """Percentage with a decimal comma."""
        return f"{100 * v:.{nd}f}".replace(".", ",")

    return (pct,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El gràfic mostra la recall amb l'1 % d'alertes de cada mètode, ordenats de més simple a més
    complex, amb l'interval de confiança del 95 %.
    """)
    return


@app.cell
def _(COLOR, HORIZONS, H_LABEL, INK2, LADDER, NAME, boot, np, pct, plt):
    _s = boot[(boot.segment == "all") & (boot.kind == "scorer") & (boot.metric == "recall@1%")]
    _s = _s.set_index(["target", "name"])
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for _ax, _t in zip(_axes, HORIZONS):
        for _i, _m in enumerate(LADDER):
            _r = _s.loc[(_t, _m)]
            _ax.errorbar(_i, _r.estimate, yerr=[[_r.estimate - _r.ci_low], [_r.ci_high - _r.estimate]],
                         fmt="o", ms=8, color=COLOR[_m], capsize=4, lw=2)
            _ax.annotate(pct(_r.estimate), (_i, _r.ci_high), xytext=(0, 5), textcoords="offset points",
                         ha="center", fontsize=9, color=INK2)
        _ax.plot(np.arange(len(LADDER)), [_s.loc[(_t, _m)].estimate for _m in LADDER],
                 color=INK2, lw=0.8, ls=":", zorder=0)
        _ax.set_xticks(range(len(LADDER)), [NAME[_m].replace(" ", "\n", 1) for _m in LADDER])
        _ax.set_title(f"Falla en ≤ {H_LABEL[_t]}")
        _ax.grid(axis="x", visible=False)
        _ax.set_xlim(-0.5, len(LADDER) - 0.5)
    _axes[0].set_ylabel("fallades detectades amb l'1 % d'alertes")
    _axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _axes[0].set_ylim(0.3, 0.75)
    _fig.suptitle("Escala de complexitat al test: de la regla R2 al gradient boosting",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(HORIZONS, H_LABEL, LADDER, NAME, boot, metrics, mo, pct, pd):
    _s = boot[(boot.segment == "all") & (boot.kind == "scorer") & (boot.metric == "recall@1%")]
    _s = _s.set_index(["target", "name"])
    _m = metrics[metrics.segment == "all"].set_index(["target", "scorer"])
    _rows = []
    for _sc in LADDER:
        _row = {"mètode": NAME[_sc]}
        for _t in HORIZONS:
            _r = _s.loc[(_t, _sc)]
            _row[f"recall@1 % a {H_LABEL[_t]} [IC 95 %]"] = (
                f"{pct(_r.estimate)} [{pct(_r.ci_low)}; {pct(_r.ci_high)}]")
        for _t in HORIZONS:
            _row[f"precisió@1 % a {H_LABEL[_t]}"] = pct(_m.loc[(_t, _sc), "precision@1%"])
        _rows.append(_row)
    mo.ui.table(pd.DataFrame(_rows), selection=None, show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La precisió és el percentatge d'alertes que acaben en una fallada dins de l'horitzó. És baixa
    perquè fallen molt pocs discs (del 0,03 % al 0,25 % segons l'horitzó).

    Per comparar dos models no n'hi ha prou de mirar si els seus intervals se solapen. Calculem
    l'interval de la **diferència** entre els dos models amb les mateixes mostres de bootstrap
    (bootstrap aparellat). Si l'interval no toca el 0, la diferència és real.
    """)
    return


@app.cell
def _(COMPARISONS, HORIZONS, H_LABEL, INK2, boot, pct, plt):
    _d = boot[(boot.segment == "all") & (boot.kind == "diff") & (boot.metric == "recall@1%")]
    _d = _d.set_index(["target", "name"])
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 2.8), sharex=True, sharey=True)
    _names = list(COMPARISONS)
    for _ax, _t in zip(_axes, HORIZONS):
        _ax.axvline(0, color=INK2, lw=1)
        for _i, _n in enumerate(_names):
            _r = _d.loc[(_t, _n)]
            _color = "#2a78d6" if _r.ci_low > 0 else ("#eb6834" if _r.ci_high < 0 else "#8a8984")
            _ax.errorbar(100 * _r.estimate, _i, xerr=[[100 * (_r.estimate - _r.ci_low)],
                                                     [100 * (_r.ci_high - _r.estimate)]],
                         fmt="o", ms=7, color=_color, capsize=4, lw=2)
            _ax.annotate(f"{pct(_r.estimate)} [{pct(_r.ci_low)}; {pct(_r.ci_high)}]",
                         (100 * _r.ci_high, _i), xytext=(6, 0), textcoords="offset points",
                         va="center", fontsize=8.5, color=INK2)
        _ax.set_yticks(range(len(_names)), [COMPARISONS[_n] for _n in _names])
        _ax.invert_yaxis()
        _ax.set_title(f"Falla en ≤ {H_LABEL[_t]}")
        _ax.set_xlabel("diferència de recall@1 % (punts)")
        _ax.set_xlim(-6, 27)
    _fig.suptitle("Diferències aparellades amb IC del 95 % (blau: el GB és millor; gris: empat; taronja: el GB és pitjor)",
                  x=0.01, ha="left", fontsize=11, fontweight="bold")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El gradient boosting supera la regla R2 entre 16 i 17 punts i la regressió logística entre 3 i 5
    punts, amb intervals lluny del 0. Amb el random forest empata a 30 i 60 dies; a 7 dies el random
    forest detecta 1,5 punts més, amb un interval que gairebé toca el 0. En canvi, el gradient
    boosting té un PR-AUC més alt que el random forest als tres horitzons (de 1,6 a 3,6 punts),
    és a dir, ordena millor la llista sencera i no només l'1 % de dalt.

    Per comprovar que el resultat és robust, repetim l'avaluació sense les dues primeres dates de
    test (que miren cap a les setmanes després de festes) i només amb els discs que el model no ha
    vist mai a l'entrenament. La taula mostra la recall amb l'1 % d'alertes a 30 dies.
    """)
    return


@app.cell
def _(LADDER, NAME, SEGMENT_LABEL, boot, mo, pct, pd):
    _s = boot[(boot.kind == "scorer") & (boot.metric == "recall@1%") & (boot.target == "y_30")]
    _s = _s.set_index(["segment", "name"])
    _rows = []
    for _sc in LADDER:
        _row = {"mètode": NAME[_sc]}
        for _seg, _lab in SEGMENT_LABEL.items():
            _r = _s.loc[(_seg, _sc)]
            _row[_lab] = f"{pct(_r.estimate)} [{pct(_r.ci_low)}; {pct(_r.ci_high)}]"
        _rows.append(_row)
    _n = int(_s.loc[("new_drives", "gb_b1"), "n_pos_drives"])
    mo.vstack([
        mo.ui.table(pd.DataFrame(_rows), selection=None, show_column_summaries=False),
        mo.md(f"Als discs nous només hi ha {_n} discs que fallen en 30 dies, per això els intervals són tan amples."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Al test, cada pas de l'escala de complexitat millora la detecció fins als arbres: la regressió
    logística supera la regla R2 i els arbres superen la logística, però el random forest i el
    gradient boosting queden pràcticament empatats. Amb l'1 % d'alertes cada dimecres (unes 3.400
    revisions), el gradient boosting detecta el 65 %, el 62 % i el 56 % de les fallades a 7, 30 i
    60 dies, 16–17 punts més que la regla R2. Els resultats es mantenen sense les dates de després
    de festes; amb els discs nous la detecció és més baixa i incerta, però el gradient boosting
    continua per sobre de la regla. Aquestes xifres s'han de llegir amb la reserva que Backblaze
    decideix les fallades mirant en part els mateixos comptadors SMART que fan servir els models.
    """)
    return


if __name__ == "__main__":
    app.run()
