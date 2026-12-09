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
    # 01 · Dades i anàlisi preliminar

    En aquest notebook visualitzem les dades i en fem una anàlisi estadística qualitativa per
    observar el comportament del dataset i extreure'n conclusions preliminars. Fem servir les dades
    ja processades pels scripts `consolidate.py` i `daily_stats.py` (externs al notebook).
    """)
    return


@app.cell
def _(Path, mo, pd):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    # End of the development labels; earlier versions cut every figure here
    DEV_END = pd.Timestamp("2026-01-04")
    # Split agreed with the professor (blocs/preguntes_professor.md, question 2)
    TRAIN_CUT = pd.Timestamp("2025-11-16")  # training features and labels stop here
    TEST_SPAN = (pd.Timestamp("2026-01-07"), pd.Timestamp("2026-06-28"))  # first test landmark .. last label day
    # Christmas windows (both pass through the New Year)
    XMAS = [(pd.Timestamp("2024-12-20"), pd.Timestamp("2025-01-05")),
            (pd.Timestamp("2025-12-20"), pd.Timestamp("2026-01-04"))]
    # Holiday season seen in the data: weekly failures start to fall the week of
    # Thanksgiving (N1). Labels of development landmarks that reach into it are affected (N4).
    SEASON = (pd.Timestamp("2025-11-17"), pd.Timestamp("2026-01-04"))
    # Reporting outage: 29 % of the drives are missing on this single day
    OUTAGE = pd.Timestamp("2025-05-12")
    # US federal holidays in the period (Backblaze data centres are mostly in the US)
    US_HOLIDAYS = pd.to_datetime([
        "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-07-04", "2025-09-01",
        "2025-11-27", "2025-11-28", "2025-12-25", "2026-01-01",
    ])
    # Development landmarks of the plan (section 1.5)
    DEV_LANDMARKS = pd.date_range("2025-02-05", "2025-11-05", freq="7D")
    HORIZONS = [7, 30, 60]
    return (
        BASE,
        DEV_LANDMARKS,
        HORIZONS,
        OUTAGE,
        SEASON,
        TEST_SPAN,
        TRAIN_CUT,
        US_HOLIDAYS,
        XMAS,
    )


@app.cell
def _(BASE, pd):
    drives = pd.read_parquet(BASE / "data" / "drives.parquet")
    daily = pd.read_parquet(BASE / "out" / "daily_stats.parquet")
    DATA_END = daily.date.max()
    marks = pd.read_parquet(BASE / "out" / "landmark_stats.parquet")
    fails = pd.read_parquet(BASE / "out" / "failure_history.parquet")
    onsets = pd.read_parquet(BASE / "out" / "drive_onsets.parquet")
    return DATA_END, daily, drives, fails, marks, onsets


@app.cell(hide_code=True)
def _(daily, drives, mo):
    _n_fail = int(drives.failed.sum())
    _cens = drives.censoring.value_counts()
    mo.md(f"""
    ## Les dades

    Definim els conceptes següents. Una **fila** correspon al report SMART d'un disc en un dia
    determinat, amb informació sobre el dispositiu. Un **disc censurat** és un disc que apareix al
    dataset però no té cap report en què consti que falla. Es poden donar dos casos: que el
    dispositiu es mantingui fins a l'última data registrada del dataset o que desaparegui abans
    sense cap report en què falli. Ho diferenciem del cas que anomenem **absència**, quan un disc
    concret té dies específics sense report però després hi torna a aparèixer; una absència no fa
    que el disc sigui censurat.

    | | |
    | --- | --- |
    | Dies al panel | {len(daily)} ({daily.date.min():%d-%m-%Y} → {daily.date.max():%d-%m-%Y}) |
    | Discs diferents | {len(drives):,} |
    | Discs actius per dia | {daily.n_active.min():,} – {daily.n_active.max():,} |
    | Fallen | {_n_fail:,} |
    | Censurats: surten sense fallar | {_cens.get("left_data", 0):,} |
    | Censurats: actius al final | {_cens.get("alive_at_end", 0):,} |

    Totes les figures cobreixen el període sencer. A les sèries temporals, la franja blava és el
    període de test (primera data de referència el 7-1-2026, últim dia d'etiqueta el 28-6-2026) i la
    línia discontínua és el tall de l'entrenament (16-11-2025).
    """)
    return


@app.cell
def _(mdates, plt):
    # Reference palette (dataviz skill), light mode
    C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "violet": "#6250d6",
         "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e0",
         "shade": "#ecebe6"}
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
        "ytick.color": C["ink2"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 11,
        "axes.titlecolor": C["ink"], "font.size": 9, "lines.linewidth": 2, "legend.frameon": False,
    })

    def shade_holidays(ax, xmas, holidays, label=True):
        for i, (a, b) in enumerate(xmas):
            ax.axvspan(a, b, color=C["shade"], zorder=0, lw=0,
                       label="Nadal" if (label and i == 0) else None)
        for h in holidays:
            ax.axvline(h, color=C["muted"], lw=0.6, ls=":", zorder=0)

    def mark_split(ax, train_cut, test_span, label=True):
        ax.axvspan(*test_span, color=C["blue"], alpha=0.06, zorder=0, lw=0,
                   label="període de test" if label else None)
        ax.axvline(train_cut, color=C["ink2"], lw=1, ls=(0, (4, 3)), zorder=1,
                   label="tall de l'entrenament (16-11-2025)" if label else None)

    def month_axis(ax):
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%y"))

    return C, mark_split, month_axis, shade_holidays


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Representem gràficament, per setmana, les fallades, les pujades d'algun comptador d'error i els
    discs que surten del dataset sense fallar (censurats).
    """)
    return


@app.cell
def _(daily):
    weekly = (daily.set_index("date")
              .resample("W-SUN")
              .agg({"n_active": "sum", "n_fail": "sum", "n_err_inc": "sum", "n_err_onset": "sum",
                    "n_gone": "sum", "n_return": "sum", "n_new": "sum"}))
    weekly["n_days"] = daily.set_index("date").resample("W-SUN").size()
    for _c in ["n_fail", "n_err_inc", "n_err_onset", "n_gone"]:
        weekly[f"rate_{_c[2:]}"] = weekly[_c] / weekly.n_active * 1e5
    weekly = weekly.reset_index().rename(columns={"date": "week_end"})
    # the first day has no previous observation: no increases, every drive is "new"
    weekly = weekly.iloc[1:].reset_index(drop=True) if weekly.n_days.iloc[0] < 7 else weekly
    return (weekly,)


@app.cell
def _(
    C,
    OUTAGE,
    SEASON,
    TEST_SPAN,
    TRAIN_CUT,
    US_HOLIDAYS,
    XMAS,
    mark_split,
    month_axis,
    pd,
    plt,
    shade_holidays,
    weekly,
):
    _w = weekly.copy()
    _x = _w.week_end - pd.Timedelta(days=3)  # centre of the week
    fig_weekly, _axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True)
    _series = [
        ("rate_fail", "Fallades per 100.000 discs-dia", C["blue"]),
        ("rate_err_inc", "Discs amb pujada d'un comptador d'error, per 100.000 discs-dia", C["orange"]),
        ("rate_gone", "Discs que surten sense fallar, per 100.000 discs-dia", C["aqua"]),
    ]
    for _ax, (_col, _title, _color) in zip(_axes, _series):
        shade_holidays(_ax, XMAS, US_HOLIDAYS, label=_col == "rate_fail")
        mark_split(_ax, TRAIN_CUT, TEST_SPAN, label=_col == "rate_fail")
        _ax.plot(_x, _w[_col], color=_color, marker="o", ms=3.5)
        _part = _w.n_days < 7
        _ax.plot(_x[_part], _w[_col][_part], ls="none", marker="o", ms=6, mfc="white", mec=_color)
        _ax.set_title(_title)
        _ax.set_ylim(bottom=0)
    # pre-season level (29-9 - 16-11-2025): a catch-up would put January above this line
    _pre = _w[(_x >= pd.Timestamp("2025-09-29")) & (_x < SEASON[0])]
    _axes[0].axhline(_pre.n_fail.sum() / _pre.n_active.sum() * 1e5, color=C["blue"], lw=1, ls=":",
                     label="nivell abans de festes (29-9 – 16-11)")
    _axes[0].legend(loc="lower left", ncols=2, fontsize=8)
    _top = 4 * _w.rate_gone.median()
    _axes[2].set_ylim(0, _top)
    _axes[2].annotate(f"{OUTAGE:%d-%m}: caiguda de reporting\n(fora d'escala: {_w.rate_gone.max():,.0f})",
                      (OUTAGE, _top * 0.97), xytext=(8, -4), textcoords="offset points", va="top",
                      fontsize=8, color=C["ink2"])
    _jan = _w[(_x > SEASON[1]) & (_x < pd.Timestamp("2026-02-01"))].sort_values("rate_gone").iloc[-1]
    if _jan.rate_gone > _top:
        _axes[2].annotate(f"setmana del {_jan.week_end:%d-%m-%Y}: {_jan.rate_gone:,.0f} (fora d'escala)",
                          (_jan.week_end - pd.Timedelta(days=3), _top * 0.97), xytext=(8, -4),
                          textcoords="offset points", va="top", fontsize=8, color=C["ink2"])
    _axes[-1].set_xlim(_x.min() - pd.Timedelta(days=5), _x.max() + pd.Timedelta(days=5))
    month_axis(_axes[-1])
    _axes[-1].annotate("cercles buits: setmanes incompletes · línies puntejades: festius federals dels EUA",
                       (0, -0.32), xycoords="axes fraction", color=C["ink2"], fontsize=8)
    fig_weekly.tight_layout()
    fig_weekly
    return (fig_weekly,)


@app.cell
def _(SEASON, XMAS, pd, weekly):
    def period(d):
        if XMAS[0][0] <= d <= XMAS[0][1]:
            return "Nadal 2024 (final)"
        if SEASON[0] <= d <= SEASON[1]:
            return "festes 2025 (17-11 – 4-1)"
        if pd.Timestamp("2025-09-29") <= d < SEASON[0]:
            return "29-9 – 16-11-2025"
        if XMAS[0][1] < d <= pd.Timestamp("2025-03-31"):
            return "gen–mar 2025 (després de Nadal)"
        if SEASON[1] < d <= pd.Timestamp("2026-02-01"):
            return "gen 2026 (4 setmanes després de festes)"
        if pd.Timestamp("2026-02-01") < d:
            return "feb–jun 2026"
        return "resta de 2025"

    _w = weekly.assign(period=weekly.week_end.map(lambda e: period(e - pd.Timedelta(days=3))))
    n1_table = (_w.groupby("period")
                .agg(setmanes=("week_end", "size"), discs_dia=("n_active", "sum"), fallades=("n_fail", "sum"),
                     pujades=("n_err_inc", "sum"), sortides=("n_gone", "sum")))
    for _c, _n in [("fallades", "fallades_100k"), ("pujades", "pujades_100k"), ("sortides", "sortides_100k")]:
        n1_table[_n] = (n1_table[_c] / n1_table.discs_dia * 1e5).round(2)
    _ref = n1_table.loc["resta de 2025"]
    for _n in ["fallades_100k", "pujades_100k", "sortides_100k"]:
        n1_table[_n.replace("_100k", "_vs_resta")] = (n1_table[_n] / _ref[_n]).round(2)
    n1_table = n1_table.drop(columns=["discs_dia"])
    n1_table
    return (period,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dia de la setmana

    Visualitzem també les tres quantitats anteriors per dia de la setmana.
    """)
    return


@app.cell
def _(C, XMAS, daily, np, plt):
    _d = daily.iloc[1:].copy()
    _xm = np.zeros(len(_d), bool)
    for _a, _b in XMAS:
        _xm |= (_d.date >= _a).to_numpy() & (_d.date <= _b).to_numpy()
    _d = _d[~_xm]
    _d["dow"] = _d.date.dt.day_of_week
    dow = _d.groupby("dow")[["n_active", "n_fail", "n_err_inc", "n_gone"]].sum()
    for _c in ["n_fail", "n_err_inc", "n_gone"]:
        _r = dow[_c] / dow.n_active
        dow[_c + "_rel"] = _r / _r.mean()
    fig_dow, _ax = plt.subplots(figsize=(7.5, 3.2))
    _lab = ["dl", "dt", "dc", "dj", "dv", "ds", "dg"]
    _wd = 0.26
    for _k, (_c, _name, _color) in enumerate([("n_fail", "Fallades", C["blue"]),
                                              ("n_err_inc", "Pujades de comptador", C["orange"]),
                                              ("n_gone", "Sortides sense fallar", C["aqua"])]):
        _ax.bar(np.arange(7) + (_k - 1) * (_wd + 0.02), dow[_c + "_rel"], width=_wd, color=_color, label=_name)
    _ax.axhline(1, color=C["ink2"], lw=1)
    _ax.set_xticks(range(7), _lab)
    _ax.set_title("Taxa per dia de la setmana, relativa a la mitjana (fora de Nadal)")
    _ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig_dow.tight_layout()
    fig_dow
    return (fig_dow,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Com hem observat als gràfics anteriors, hi ha un període en què el nombre de fallades
    disminueix. Coincideix amb les festivitats anglosaxones, entre el Dia d'Acció de Gràcies i
    Nadal. Després, el nombre de fallades torna a un nivell similar al d'abans d'aquest fenomen.
    Suposem que aquestes festivitats influeixen en el nombre de treballadors presents, ja que els
    discs continuen pujant els seus comptadors d'error, com veiem al segon gràfic.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dies d'absència

    Comptem les absències dels discs als 30 dies anteriors i comparem els discs que fallen, mirant
    els 30 dies abans de la seva fallada, amb tot el parc de discs, mirant només els dimecres. No
    incloem la caiguda general de reporting del 12-5-2025, quan va faltar el 22 % del parc.
    """)
    return


@app.cell
def _(OUTAGE, fails, marks, pd):
    # Share of drives with at least one absent day in the previous 30 days: failing drives at
    # their failure date against the whole fleet on each Wednesday. Windows that contain the
    # general reporting outage are left out, since a quarter of the fleet is missing that day.
    _end = OUTAGE + pd.Timedelta(days=30)
    _f = fails[~fails.fail_date.between(OUTAGE, _end)]
    _m = marks[~marks.date.between(OUTAGE, _end)]
    absence = pd.DataFrame({
        "grup": ["Discs que fallen\n(30 dies abans de fallar)", "Parc sencer\n(un dimecres qualsevol)"],
        "share": [(_f.absent_30 > 0).mean(), _m.share_absent_30.mean()],
    })
    return (absence,)


@app.cell
def _(C, absence, plt):
    fig_abs, _ax = plt.subplots(figsize=(7.5, 2.4))
    _ax.barh(absence.grup, absence.share, color=[C["aqua"], C["muted"]], height=0.55)
    for _y, _v in enumerate(absence.share):
        _ax.annotate(f"{_v:.1%}".replace(".", ","), (_v, _y), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=10, color=C["ink"])
    _ax.invert_yaxis()
    _ax.set_xlim(0, max(absence.share) * 1.2)
    _ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _ax.grid(axis="y", visible=False)
    _ax.set_title("Discs amb algun dia d'absència als 30 dies anteriors")
    fig_abs.tight_layout()
    fig_abs
    return (fig_abs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Observem la taxa de fallades a 7, 30 i 60 dies, només els dimecres del període d'entrenament
    (del 5-2 al 5-11-2025). També comptem quantes fallades tenim de menys respecte de les esperades
    quan la finestra arriba a les festes.
    """)
    return


@app.cell
def _(DEV_LANDMARKS, HORIZONS, SEASON, drives, np, pd):
    _fs = drives.first_seen.to_numpy()
    _ls = drives.last_seen.to_numpy()
    _fd = drives.fail_date.to_numpy()
    _rows = []
    for _L in DEV_LANDMARKS:
        _L64 = np.datetime64(_L)
        _act = (_fs <= _L64) & (_ls >= _L64) & ~(_fd <= _L64)
        _r = {"landmark": _L, "n": int(_act.sum())}
        for _t in HORIZONS:
            _end = np.datetime64(_L + pd.Timedelta(days=_t))
            _r[f"fail_{_t}"] = int((_act & (_fd > _L64) & (_fd <= _end)).sum())
            # days of the window (L, L+t] inside the holiday season
            _r[f"xmas_days_{_t}"] = max(0, (min(_L + pd.Timedelta(days=_t), SEASON[1])
                                            - max(_L, SEASON[0] - pd.Timedelta(days=1))).days)
        _rows.append(_r)
    n4 = pd.DataFrame(_rows)
    for _t in HORIZONS:
        n4[f"rate_{_t}"] = n4[f"fail_{_t}"] / n4.n * 1e3
        _clean = n4[f"xmas_days_{_t}"] == 0
        _base = n4.loc[_clean, f"fail_{_t}"].sum() / n4.loc[_clean, "n"].sum()
        n4[f"missing_{_t}"] = (_base * n4.n - n4[f"fail_{_t}"]).where(~_clean, 0).round(1)
    n4_summary = pd.DataFrame({
        "horitzó": HORIZONS,
        "dates_afectades": [int((n4[f"xmas_days_{t}"] > 0).sum()) for t in HORIZONS],
        "fallades_etiqueta": [int(n4[f"fail_{t}"].sum()) for t in HORIZONS],
        "fallades_que_falten": [round(n4[f"missing_{t}"].sum(), 1) for t in HORIZONS],
    })
    n4_summary["%_que_falten"] = (100 * n4_summary.fallades_que_falten
                                  / (n4_summary.fallades_etiqueta + n4_summary.fallades_que_falten)).round(1)
    n4_summary
    return (n4,)


@app.cell
def _(C, HORIZONS, mdates, n4, plt):
    fig_n4, _axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    for _ax, _t, _color in zip(_axes, HORIZONS, [C["blue"], C["orange"], C["aqua"]]):
        _clean = n4[f"xmas_days_{_t}"] == 0
        _base = n4.loc[_clean, f"fail_{_t}"].sum() / n4.loc[_clean, "n"].sum() * 1e3
        _ax.axhline(_base, color=C["ink2"], lw=1, ls="--")
        _ax.plot(n4.landmark, n4[f"rate_{_t}"], color=_color, marker="o", ms=3)
        _ax.plot(n4.landmark[~_clean], n4[f"rate_{_t}"][~_clean], ls="none", marker="o", ms=6,
                 mfc="white", mec=_color)
        _ax.set_title(f"t = {_t} dies")
        _ax.set_ylim(bottom=0)
        _ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 5, 8, 11]))
        _ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    _axes[0].set_ylabel("fallades per 1.000 discs")
    fig_n4.suptitle("Taxa de l'etiqueta per data de desenvolupament · cercles buits: finestra que toca les festes (17-11 – 4-1)",
                    x=0.01, ha="left", fontsize=10)
    fig_n4.tight_layout()
    fig_n4
    return (fig_n4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Hem observat que durant el període de festes es registren un 57 % menys de fallades, tot i que
    les pujades dels comptadors d'error no baixen, i que després de les festes el ritme torna a la
    normalitat. També observem menys fallades els diumenges i els dilluns. Dels discs que fallen, el
    29,7 % han tingut alguna absència als 30 dies anteriors, contra l'1,1 % dels discs del parc en
    un dimecres qualsevol. A les etiquetes que generem per comptabilitzar les fallades, a 60 dies en
    falten unes 1.000 a les últimes dates d'entrenament. Amb tot això, decidim tallar les etiquetes
    del conjunt d'entrenament el 16-11-2025 i incloem les absències com a variable addicional: el
    nombre de dies sense report dels 30 anteriors, que val 0 si el disc no n'ha tingut cap.
    """)
    return


@app.cell
def _(BASE, fig_abs, fig_dow, fig_n4, fig_weekly):
    # PNG copies of the figures for the slides
    _dir = BASE / "out" / "figures"
    _dir.mkdir(parents=True, exist_ok=True)
    for _name, _fig in [("nadal_setmanal", fig_weekly), ("dia_setmana", fig_dow), ("absencies", fig_abs),
                        ("nadal_etiquetes", fig_n4)]:
        _fig.savefig(_dir / f"{_name}.png", dpi=150, bbox_inches="tight")
    return


if __name__ == "__main__":
    app.run()
