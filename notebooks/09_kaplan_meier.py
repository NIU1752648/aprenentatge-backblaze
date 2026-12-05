import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd

    return Path, mo, pd, plt, sys


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 09 · Supervivència per grup de risc (Kaplan-Meier, E7)

    A la primera data de test (7-1-2026) es puntuen tots els discs amb el **GB b1 calibrat**
    (`gb_cum_*` de `out/test/test_pred_calibrated.parquet`) i es reparteixen en quatre grups de
    risc: el 0,1 % amb més risc, del 0,1 % a l'1 %, de l'1 % al 10 % i la resta. Per a cada grup
    es calcula la **supervivència observada** amb Kaplan-Meier fins al 30-6-2026 (174 dies): un
    disc que surt de les dades sense fallar queda censurat a l'últim dia que s'ha vist, i una
    fallada el mateix 7-1 no compta (com a les etiquetes $y_t$, la finestra és $(L, L+t]$).

    És la resposta a la definició d'«esperança» (decisió 15): què li passa a cada grup d'alerta.
    També es compara la fallada **prevista** (mitjana de `gb_cum_t` del grup) amb l'**observada**
    ($1 - S(t)$) a 7, 30 i 60 dies.

    Les funcions són a `dataset/backblaze/scripts/kaplan_meier.py`, que també desa els CSV i les
    figures (`out/kaplan_meier_*_gb_b1_cal.csv`, `out/figures/kaplan_meier_*gb_b1_cal*.png`). El
    notebook no escriu res. Llegeix només una data de les prediccions i tres columnes de
    `data/drives.parquet` (uns segons).
    """)
    return


@app.cell
def _(Path, mo, sys):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    START_DATE = str(mo.cli_args().get("date") or "2026-01-07")
    END_DATE = "2026-06-30"
    HORIZONS = [7, 30, 60]
    SUMMARY_DAYS = (60, 120, 174)

    _scripts = str(BASE / "scripts")
    if _scripts not in sys.path:
        sys.path.insert(0, _scripts)
    import kaplan_meier as km

    return BASE, END_DATE, HORIZONS, START_DATE, SUMMARY_DAYS, km


@app.cell
def _(mo):
    score_picker = mo.ui.dropdown(
        options=["gb_cum_60", "gb_cum_30", "gb_cum_7"],
        value="gb_cum_60",
        label="Puntuació per fer els grups de risc",
    )
    score_picker
    return (score_picker,)


@app.cell
def _(BASE, HORIZONS, START_DATE, km):
    drives_df = km.load_drives(BASE / "data" / "drives.parquet")
    preds_df = km.load_calibrated_predictions(
        BASE / "out" / "test" / "test_pred_calibrated.parquet",
        ref_date=START_DATE,
        score_col=[f"gb_cum_{h}" for h in HORIZONS],
    )
    return drives_df, preds_df


@app.cell
def _(END_DATE, START_DATE, SUMMARY_DAYS, drives_df, km, mo, pd, preds_df, score_picker):
    max_days = (pd.Timestamp(END_DATE) - pd.Timestamp(START_DATE)).days
    surv_df = km.prepare_survival_df(
        drives_df=drives_df,
        scores_df=preds_df,
        score_col=score_picker.value,
        start_date=START_DATE,
        end_date=END_DATE,
        max_days=max_days,
    )
    km_curves = km.compute_km_by_group(surv_df, max_days=max_days)
    summary_df = km.summarize_horizons(km_curves, horizons=SUMMARY_DAYS)

    mo.vstack([
        mo.md(
            f"**{len(surv_df):,} discs** a {START_DATE}, {int(surv_df['event'].sum()):,} fallades "
            f"fins a {END_DATE}. Grups fets amb `{score_picker.value}`. Percentatge de discs que "
            "segueixen vius:"
        ),
        mo.ui.table(summary_df, selection=None),
    ])
    return km_curves, surv_df


@app.cell
def _(START_DATE, km, km_curves, plt, score_picker):
    _fig, _ax = plt.subplots(figsize=(9.5, 5.2))
    for _grp, _cdf in km_curves.items():
        _ax.step(
            _cdf["day"],
            _cdf["survival_pct"],
            where="post",
            linewidth=1.9,
            label=f"{km.GROUP_LABELS.get(_grp, _grp)} (n={_cdf['at_risk'].iloc[0]:,})",
        )
    for _h in (60, 120, 174):
        _ax.axvline(_h, linestyle="--", linewidth=0.8, alpha=0.5, color="grey")
    _ax.set_xlabel(f"Dies des del {START_DATE}")
    _ax.set_ylabel("Discs que segueixen vius (%)")
    _ax.set_title(f"Supervivència observada per grup de risc (GB b1 calibrat, {score_picker.value})")
    _ax.set_ylim(0, 102)
    _ax.grid(True, alpha=0.25)
    _ax.legend(title="Grup de risc")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prevista contra observada

    Per a cada grup i horitzó, fallada prevista = mitjana de `gb_cum_t` dels discs del grup, i
    fallada observada = $1 - S(t)$ de Kaplan-Meier. La ràtio prevista / observada hauria de ser
    propera a 1; al test queda un excés de deriva de la taxa de base (1,52 / 1,29 / 1,20 a tot
    el test, més alt al gener; vegeu `07_calibratge.py`), així que a la primera data s'espera
    una ràtio per sobre d'1.
    """)
    return


@app.cell
def _(HORIZONS, km, km_curves, mo, pd, surv_df):
    _rows = []
    for _grp, _cdf in km_curves.items():
        _sub = surv_df[surv_df["risk_group"] == _grp]
        for _h in HORIZONS:
            _pred = 100 * float(_sub[f"gb_cum_{_h}"].mean())
            _obs = 100 - float(_cdf.loc[_cdf["day"] == _h, "survival_pct"].iloc[0])
            _rows.append({
                "grup": km.GROUP_LABELS.get(_grp, _grp),
                "horitzó (dies)": _h,
                "discs": len(_sub),
                "prevista (%)": round(_pred, 2),
                "observada (%)": round(_obs, 2),
                "ràtio": round(_pred / _obs, 2) if _obs > 0 else None,
            })
    pred_vs_obs = pd.DataFrame(_rows)
    mo.ui.table(pred_vs_obs, selection=None)
    return


if __name__ == "__main__":
    app.run()
