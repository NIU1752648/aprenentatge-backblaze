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
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    return (
        FixedLocator,
        FuncFormatter,
        NullLocator,
        Path,
        mo,
        np,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 02 · Corba d'aprenentatge

    El conjunt d'entrenament té gairebé 13 milions de files i només un 0,1 % de fallades. Per
    reduir el cost computacional d'entrenar amb totes aquestes dades, fem una corba d'aprenentatge
    per veure si els models retenen la mateixa informació amb menys dades. Deixem tots els discs
    que fallen i totes les dates, però canviem la proporció de discs negatius (sense fallada) amb
    què entrenem els models: 1, 2, 5, 15, 30, 50 i 100 %.

    Per fer aquesta anàlisi fixem els hiperparàmetres del gradient boosting i de la regressió
    logística. Després els avaluem amb validació creuada per grups amb 3 folds: cada grup inclou un
    mateix dispositiu amb totes les seves entrades, és a dir, un mateix dispositiu no estarà mai en
    dos grups diferents. Avaluem mesurant el percentatge de fallades detectades entre l'1 % de
    discs amb més risc de fallada. Per tant, el que demanem als models és que ordenin bé els discs
    segons el risc.

    Els resultats de la corba d'aprenentatge es calculen fora del notebook, amb l'script
    `learning_curve.py`.
    """)
    return


@app.cell
def _(Path, mo, pd):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    LC = BASE / "out" / "lc"
    summary = pd.read_csv(LC / "lc_summary.csv")
    folds = pd.read_csv(LC / "lc_folds.csv")

    MODELS = ["hgb_scaled", "logreg"]
    TARGETS = ["b_0_7", "b_7_30", "b_30_60", "y_30"]
    TARGET_LABEL = {"b_0_7": "Falla en 0–7 dies", "b_7_30": "Falla en 7–30 dies",
                    "b_30_60": "Falla en 30–60 dies", "y_30": "Falla en ≤ 30 dies"}
    MODEL_LABEL = {"hgb_scaled": "Gradient boosting", "logreg": "Regressió logística"}
    FRACS = [0.01, 0.02, 0.05, 0.15, 0.30, 0.50, 1.00]
    CHOSEN = 0.15
    return (
        CHOSEN,
        FRACS,
        MODELS,
        MODEL_LABEL,
        TARGETS,
        TARGET_LABEL,
        folds,
        summary,
    )


@app.cell
def _(plt):
    # Reference palette (dataviz skill): first three categorical slots, validated all-pairs
    # for colour-vision deficiency. Aqua is below 3:1 on the surface, so every line is
    # direct-labelled.
    COLOR = {"hgb_scaled": "#eb6834", "hgb": "#2a78d6", "logreg": "#1baf7a"}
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
    return COLOR, INK, INK2, MUTED


@app.cell
def _(CHOSEN, FRACS, FixedLocator, FuncFormatter, MUTED, NullLocator):
    def pct_axis(ax, mark_chosen=True):
        """Log x axis over the negative-drive fractions, labelled in %, chosen size marked."""
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(FRACS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}"))
        ax.set_xlim(FRACS[0] / 1.25, FRACS[-1] * 1.25)
        ax.grid(axis="x", visible=False)
        if mark_chosen:
            ax.axvspan(CHOSEN / 1.12, CHOSEN * 1.12, color=MUTED, alpha=0.12, lw=0, zorder=0)

    return (pct_axis,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mostrem els resultats de l'script de la corba d'aprenentatge. Al gràfic, el recall que obtenim
    amb l'1 % d'alertes contra el percentatge de discs sans amb què entrenem els models, en escala
    logarítmica per visualitzar-ho millor. L'ombra mostra la desviació estàndard entre els 3 folds
    de cada percentatge. El model prediu la probabilitat de fallar en cada interval de dies (de 0 a
    7, de 7 a 30 i de 30 a 60), i després en podem obtenir la probabilitat acumulada; per això hi ha
    un panell per interval, i un quart amb la fallada en 30 dies com a comprovació.
    """)
    return


@app.cell
def _(
    COLOR,
    INK2,
    MODELS,
    MODEL_LABEL,
    TARGETS,
    TARGET_LABEL,
    pct_axis,
    plt,
    summary,
):
    def curve_grid(metric, ylabel, title):
        _fig, _axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True)
        _s = summary[summary["step"] == 1]
        for _ax, _t in zip(_axes, TARGETS):
            for _m in MODELS:
                _d = _s[(_s.model == _m) & (_s.target == _t)].sort_values("frac").dropna(
                    subset=[f"{metric}_mean"])
                _y, _sd = _d[f"{metric}_mean"].to_numpy(), _d[f"{metric}_sd"].to_numpy()
                _ax.fill_between(_d.frac, _y - _sd, _y + _sd, color=COLOR[_m], alpha=0.12, lw=0)
                _ax.plot(_d.frac, _y, "-", color=COLOR[_m], lw=2,
                         marker="o", ms=5, mec="#fcfcfb", mew=1.2, label=MODEL_LABEL[_m])
            _ax.set_title(TARGET_LABEL[_t])
            pct_axis(_ax)
            _ax.set_xlabel("% de discs negatius a l'entrenament")
        _axes[0].set_ylabel(ylabel)
        # direct labels on the right-most panel, at each line's end
        _last = _axes[-1]
        for _m in MODELS:
            _d = _s[(_s.model == _m) & (_s.target == TARGETS[-1])].dropna(subset=[f"{metric}_mean"])
            _end = _d.sort_values("frac").iloc[-1]
            _last.annotate(MODEL_LABEL[_m], (_end.frac, _end[f"{metric}_mean"]),
                           xytext=(8, 0), textcoords="offset points", va="center",
                           fontsize=9, color=INK2)
        _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
                    bbox_to_anchor=(0.5, -0.06))
        _fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        _fig.tight_layout(rect=(0, 0.03, 0.97, 1))
        return _fig

    return (curve_grid,)


@app.cell
def _(curve_grid):
    curve_grid("recall_1", "recall amb l'1 % d'alertes",
               "El GB guanya a la logística a totes les franges, i a partir del 15 % gairebé no millora")
    return


@app.cell
def _(MODEL_LABEL, TARGETS, TARGET_LABEL, mo, summary):
    # Recall@1 % at 1, 15 and 100 % of the negative drives, in %
    _s = summary[(summary.step == 1) & summary.frac.isin([0.01, 0.15, 1.0])]
    _t = (_s.pivot_table(index=["model", "target"], columns="frac", values="recall_1_mean") * 100).round(1)
    _t = _t.reindex([(m, t) for m in MODEL_LABEL for t in TARGETS])
    _t.columns = [f"{c * 100:.0f} % de negatius" for c in _t.columns]
    _t.index = [f"{MODEL_LABEL[m]} · {TARGET_LABEL[t]}" for m, t in _t.index]
    mo.ui.table(_t.reset_index(names="model · objectiu"), selection=None, show_column_summaries=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Observant la taula, veiem que el gradient boosting aprofita millor la informació: el guany és
    molt més gran de l'1 al 15 % (entre 3 i 4 punts) que del 15 al 100 % (menys d'un punt a les
    tres franges, dins de la desviació entre folds). La regressió logística gairebé no guanya res, i
    en alguns casos fins i tot perd. Per tant, triem entrenar amb el 15 %, ja que els models
    retenen prou bé la informació sense comprometre el temps d'entrenament. La regressió logística
    amb el 100 % no cabia a la memòria en tres dels quatre objectius, per això hi ha caselles buides.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Observem el temps que triguem a entrenar els models segons el percentatge de negatius.
    """)
    return


@app.cell
def _(COLOR, INK2, MODELS, MODEL_LABEL, TARGETS, TARGET_LABEL, plt, summary):
    _fig, _axes = plt.subplots(1, 4, figsize=(14, 3.4), sharex=True)
    _s = summary[summary.step == 1]
    for _ax, _t in zip(_axes, TARGETS):
        for _m in MODELS:
            _d = _s[(_s.model == _m) & (_s.target == _t)].dropna(subset=["recall_1_mean"]).sort_values("frac")
            _ax.plot(_d.fit_s_mean, _d.recall_1_mean, "-o", color=COLOR[_m], ms=5,
                     mec="#fcfcfb", mew=1.2, label=MODEL_LABEL[_m])
            for _, _r in _d.iterrows():
                if _r.frac in (0.01, 0.15, 1.0) or (_m == "logreg" and _r.frac == 0.5):
                    _ax.annotate(f"{_r.frac * 100:.0f} %", (_r.fit_s_mean, _r.recall_1_mean),
                                 xytext=(0, 7), textcoords="offset points", ha="center",
                                 fontsize=8, color=INK2,
                                 fontweight="bold" if _r.frac == 0.15 else "normal")
        _ax.set_xscale("log")
        _ax.set_title(TARGET_LABEL[_t])
        _ax.set_xlabel("segons d'entrenament per fold")
        _ax.margins(y=0.15)
    _axes[0].set_ylabel("recall amb l'1 % d'alertes")
    _fig.legend(*_axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
                bbox_to_anchor=(0.5, -0.06))
    _fig.suptitle("Del 15 % al 100 %: entre 6 i 9 vegades més temps per al mateix recall",
                  x=0.01, ha="left", fontsize=12, fontweight="bold")
    _fig.tight_layout(rect=(0, 0.03, 1, 1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Concloem que el 15 % de discs negatius és una xifra raonable: no comprometem gaire informació
    del model i l'entrenament és entre 6 i 9 vegades més ràpid. Com que el model veu menys negatius
    dels que hi ha en realitat, corregim les probabilitats amb la proporció de mostreig.
    """)
    return


if __name__ == "__main__":
    app.run()
