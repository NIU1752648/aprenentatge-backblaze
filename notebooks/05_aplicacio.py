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
    # 05 · Aplicació: quins discs s'han de substituir i quan (E5)

    Simulació del manteniment predictiu al **test separat en el temps** (17 dimecres del 7-1 al
    29-4-2026, etiquetes fins al 30-6-2026). Cada dimecres l'operador rep la llista dels **k %
    de discs amb més risc** i hi actua. El model és el **GB b1** (franges 0–7, 7–30 i 30–60
    dies, probabilitat acumulada `cum_t`); les referències són les regles R2 (algun comptador
    d'error ha pujat la setmana anterior) i R3 (suma de `log1p` dels cinc comptadors), i el
    random forest i la logística b1.

    1. **Corba de pressupost:** fallades detectades segons k, de 0,01 % a 10 %.
    2. **Cost:** estalvi relatiu segons k per a ρ = 5, 20 i 100 (ρ = cost d'una fallada no
       avisada / cost d'actuar sobre un disc). El pressupost es tria **al desenvolupament**
       (prediccions fora de fold) i s'aplica al test; també la regla de llindar p > 1/ρ amb les
       probabilitats calibrades. IC 95 % per bootstrap per disc.
    3. **Simulació per disc:** fallades detectades amb marge d (1, 7 i 14 dies), antelació del
       primer avís, falses alarmes i càrrega real (alertes noves per setmana).
    4. **Classes d'urgència** (el «quan»): urgent, programar i vigilar, fetes **per percentil**
       de `cum_7`, `cum_30` i `cum_60`, no per llindar de probabilitat, perquè les
       probabilitats altes estan sobreestimades (vegeu `09_kaplan_meier.py`).

    Llegeix `out/test/test_pred_*_b1.parquet`, `test_baselines.parquet`,
    `test_pred_calibrated.parquet`, `out/cv/oof_gb_b1.parquet` i tres columnes de
    `data/drives.parquet`. Uns 30–60 s i 2 GB de memòria. Amb `-- --write 1` desa els CSV a
    `out/aplicacio/` i les figures a `out/figures/aplicacio_*.png` (amb els valors per defecte
    dels controls).
    """)
    return


@app.cell
def _(Path, mo, np):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    TEST_DIR = BASE / "out" / "test"
    OUT_DIR = BASE / "out" / "aplicacio"
    FIG_DIR = BASE / "out" / "figures"
    WRITE_OUTPUT = str(mo.cli_args().get("write", "0")) not in ("0", "", "false", "False")
    HORIZONS = [7, 30, 60]
    RHOS = [5, 20, 100]
    MARGINS = [1, 7, 14]
    N_BOOT = 1000
    SEED = 0
    BUDGET_GRID = [float(f"{_k:.4g}") for _k in np.geomspace(0.01, 10, 61)]
    SCORERS = {
        "gb": "GB b1",
        "rf": "Random forest b1",
        "lr": "Logística b1",
        "R2": "R2 (pujada en 7 dies)",
        "R3": "R3 (suma log1p)",
    }
    # Categorical slots 1-5 of the reference palette, fixed per scorer
    SCORER_COLOR = {"gb": "#257de0", "rf": "#f47230", "lr": "#00b894", "R2": "#f2a600", "R3": "#ee7fac"}
    RHO_COLOR = {5: "#257de0", 20: "#f47230", 100: "#00b894"}
    return (
        BASE,
        BUDGET_GRID,
        FIG_DIR,
        HORIZONS,
        MARGINS,
        N_BOOT,
        OUT_DIR,
        RHOS,
        RHO_COLOR,
        SCORERS,
        SCORER_COLOR,
        SEED,
        TEST_DIR,
        WRITE_OUTPUT,
    )


@app.cell
def _(np, pd):
    def date_blocks(date):
        """Row order sorted by date and the block boundaries of each date."""
        _codes, _ = pd.factorize(np.asarray(date), sort=True)
        _order = np.argsort(_codes, kind="stable")
        _bounds = np.flatnonzero(np.r_[True, np.diff(_codes[_order]) != 0, True])
        return _order, _bounds

    def budget_counts(score, y, date, ks):
        """Expected TP and labelled alerts for a budget of k % of every date: the top
        round(k % * n) rows by score, ties share the remaining alerts. Alerts are chosen among
        all rows (the label is unknown when deciding); TP counts y == 1 and the labelled count
        excludes rows whose label is unknown. Summed over dates, one value per k."""
        score = np.asarray(score, np.float64)
        y = np.asarray(y, np.float64)
        ks = np.asarray(ks, np.float64)
        order, bounds = date_blocks(date)
        tp = np.zeros(len(ks))
        nl = np.zeros(len(ks))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            idx = order[lo:hi]
            o = np.argsort(-score[idx], kind="stable")
            s = score[idx][o]
            yy = y[idx][o]
            cpos = np.r_[0.0, np.cumsum(yy == 1)]
            clab = np.r_[0.0, np.cumsum(~np.isnan(yy))]
            m = np.maximum(1, np.floor(ks / 100.0 * (hi - lo) + 0.5).astype(int))
            thr = s[m - 1]
            above = np.searchsorted(-s, -thr, side="left")
            end = np.searchsorted(-s, -thr, side="right")
            frac = (m - above) / (end - above)
            tp += cpos[above] + (cpos[end] - cpos[above]) * frac
            nl += clab[above] + (clab[end] - clab[above]) * frac
        return tp, nl

    def alert_credit(score, date, k):
        """Per-row alert weight in [0, 1] for a budget of k % of every date (ties share)."""
        score = np.asarray(score, np.float64)
        order, bounds = date_blocks(date)
        credit = np.zeros(len(score))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            idx = order[lo:hi]
            o = np.argsort(-score[idx], kind="stable")
            s = score[idx][o]
            m = max(1, int(np.floor(k / 100.0 * (hi - lo) + 0.5)))
            thr = s[m - 1]
            above = int(np.searchsorted(-s, -thr, side="left"))
            end = int(np.searchsorted(-s, -thr, side="right"))
            c = np.zeros(hi - lo)
            c[:above] = 1.0
            c[above:end] = (m - above) / (end - above)
            credit[idx[o]] = c
        return credit

    def relative_savings(tp, fp, f, rho):
        """((rho - 1) TP - FP) / ((rho - 1) F): share of the maximum possible saving."""
        return ((rho - 1.0) * tp - fp) / ((rho - 1.0) * f)

    return alert_credit, budget_counts, relative_savings


@app.cell
def _(BASE, SEED, TEST_DIR, np, pd):
    _cols = ["date", "serial_number", "new_drive", "y_7", "y_30", "y_60", "cum_7", "cum_30", "cum_60"]
    test = pd.read_parquet(TEST_DIR / "test_pred_gb_b1.parquet", columns=_cols)
    for _m in ("rf", "lr"):
        _p = pd.read_parquet(TEST_DIR / f"test_pred_{_m}_b1.parquet", columns=["cum_7", "cum_30", "cum_60"])
        for _h in (7, 30, 60):
            test[f"{_m}_cum_{_h}"] = _p[f"cum_{_h}"].to_numpy()
    _bl = pd.read_parquet(TEST_DIR / "test_baselines.parquet", columns=["R2_pujada_7d", "R3_suma_log1p"])
    # Rules are integers or have many ties: a tiny fixed random jitter breaks them for the
    # drive-level simulation (budget curves use fractional credit for ties instead)
    _rng = np.random.default_rng(SEED)
    test["R2"] = _bl["R2_pujada_7d"].to_numpy(np.float64)
    test["R3"] = _bl["R3_suma_log1p"].to_numpy(np.float64)
    test["R2_jit"] = test["R2"] + _rng.random(len(test)) * 1e-3
    test["R3_jit"] = test["R3"] + _rng.random(len(test)) * 1e-6
    _cal = pd.read_parquet(TEST_DIR / "test_pred_calibrated.parquet", columns=["gb_cum_7", "gb_cum_30", "gb_cum_60"])
    for _h in (7, 30, 60):
        test[f"gb_cal_{_h}"] = _cal[f"gb_cum_{_h}"].to_numpy()

    drives = pd.read_parquet(
        BASE / "data" / "drives.parquet", columns=["serial_number", "fail_date", "last_seen"]
    ).set_index("serial_number")
    dev = pd.read_parquet(BASE / "out" / "cv" / "oof_gb_b1.parquet", columns=["date", "cum_30", "y_30"])
    return dev, drives, test


@app.cell
def _(SCORERS, test):
    def score_col(scorer, h):
        """Column holding a scorer's risk at horizon h (rules do not depend on h)."""
        if scorer == "gb":
            return f"cum_{h}"
        if scorer in ("rf", "lr"):
            return f"{scorer}_cum_{h}"
        return scorer

    assert all(score_col(_s, 30) in test.columns for _s in SCORERS)
    return (score_col,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Corba de pressupost

    Percentatge de fallades detectades (files amb $y_t = 1$ que cauen dins dels k % amb més
    risc de la seva data) segons k. Les alertes es trien entre tots els discs de la data, també
    els d'etiqueta desconeguda, perquè l'operador no la sap; per això els valors a l'1 % poden
    diferir en la tercera xifra dels de `06_test.py`, que trien entre les files etiquetades.
    """)
    return


@app.cell
def _(mo):
    horizon_picker = mo.ui.dropdown(options={"7 dies": 7, "30 dies": 30, "60 dies": 60}, value="30 dies", label="Horitzó")
    horizon_picker
    return (horizon_picker,)


@app.cell
def _(BUDGET_GRID, HORIZONS, SCORERS, budget_counts, np, pd, score_col, test):
    _ks = sorted(set(BUDGET_GRID) | {0.1, 1.0})
    _rows = []
    for _h in HORIZONS:
        _y = test[f"y_{_h}"].to_numpy()
        _pos = np.nansum(_y == 1)
        for _s in SCORERS:
            _tp, _nl = budget_counts(test[score_col(_s, _h)], _y, test["date"], _ks)
            _rows.append(pd.DataFrame({"h": _h, "scorer": _s, "k": _ks, "tp": _tp, "n_lab": _nl,
                                       "recall": _tp / _pos, "precision": _tp / _nl}))
    budget_curves = pd.concat(_rows, ignore_index=True)
    return (budget_curves,)


@app.cell
def _(FIG_DIR, SCORERS, SCORER_COLOR, WRITE_OUTPUT, budget_curves, horizon_picker, plt):
    _h = horizon_picker.value
    _fig, _ax = plt.subplots(figsize=(8.5, 4.8))
    for _s, _lab in SCORERS.items():
        _c = budget_curves[(budget_curves.h == _h) & (budget_curves.scorer == _s)]
        _ax.plot(_c.k, 100 * _c.recall, color=SCORER_COLOR[_s], linewidth=2.6 if _s == "gb" else 1.6, label=_lab)
    for _k in (0.1, 1.0):
        _ax.axvline(_k, color="grey", linestyle="--", linewidth=0.8)
        _v = budget_curves[(budget_curves.h == _h) & (budget_curves.scorer == "gb") & (budget_curves.k == _k)].recall.iloc[0]
        _ax.annotate(f"GB {100 * _v:.0f} %", xy=(_k, 100 * _v), xytext=(5, -14), textcoords="offset points", fontsize=9)
    _ax.set_xscale("log")
    _ax.set_xticks([0.01, 0.1, 1, 10])
    _ax.set_xticklabels(["0,01 %", "0,1 %", "1 %", "10 %"])
    _ax.set_xlabel("Pressupost: discs avisats cada setmana (% del parc)")
    _ax.set_ylabel(f"Fallades a {_h} dies detectades (%)")
    _ax.set_ylim(0, 100)
    _ax.grid(True, alpha=0.25)
    _ax.legend(loc="upper left", frameon=False)
    _ax.set_title(f"Corba de pressupost al test (fallades a {_h} dies)")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / f"aplicacio_pressupost_y{_h}.png", dpi=150)
    _fig
    return


@app.cell
def _(SCORERS, budget_curves, mo, pd):
    _t = budget_curves[budget_curves.k.isin([0.1, 1.0])].copy()
    _t["detecció"] = (100 * _t.recall).round(1)
    _t["precisió"] = (100 * _t.precision).round(1)
    _t["model"] = _t.scorer.map(SCORERS)
    _t["pressupost"] = _t.k.map({0.1: "0,1 %", 1.0: "1 %"})
    budget_table = _t.pivot_table(index=["model"], columns=["h", "pressupost"], values=["detecció", "precisió"], sort=False)
    budget_table = budget_table.reindex(pd.Index(list(SCORERS.values()), name="model"))
    mo.vstack([mo.md("**Detecció i precisió (%) al 0,1 % i a l'1 %**, per horitzó:"), budget_table])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Cost i pressupost òptim

    Unitats: actuar sobre un disc avisat val 1; una fallada no avisada val ρ. Encert = disc
    avisat a la data L que falla en els 30 dies següents ($y_{30}$). Sumant totes les dates:

    $$\text{estalvi relatiu} = \frac{(\rho - 1)\,TP - FP}{(\rho - 1)\,F}$$

    (0 si no s'avisa ningú, 1 si s'avisen totes les fallades i cap disc sa, negatiu si les
    falses alarmes costen més del que s'estalvia). Tres maneres de triar el pressupost:

    - **k triat al desenvolupament:** el k que maximitza l'estalvi a les prediccions fora de
      fold del GB b1 (40 dates de 2025), aplicat tal qual al test. És l'avaluació honesta.
    - **Llindar p > 1/ρ** amb `gb_cum_30` calibrat: no fixa k, avisa els discs on actuar surt a
      compte segons la probabilitat. Només funciona si la probabilitat està ben calibrada al
      voltant de 1/ρ.
    - **Òptim al test** (només descriptiu: tria k mirant el test).
    """)
    return


@app.cell
def _(BUDGET_GRID, RHOS, budget_counts, curve_at, dev, np, pd, relative_savings, test):
    _ks = np.asarray(BUDGET_GRID)
    _pd = float((dev.y_30 == 1).sum())
    _tpd, _nld = budget_counts(dev.cum_30, dev.y_30, dev.date, _ks)
    _pt = float((test.y_30 == 1).sum())
    _tpt, _nlt = budget_counts(test.cum_30, test.y_30, test.date, _ks)
    _tpr, _nlr = budget_counts(test.R2, test.y_30, test.date, _ks)
    _rows = []
    for _rho in RHOS:
        for _k, _a, _b, _c, _d, _e, _f in zip(_ks, _tpd, _nld, _tpt, _nlt, _tpr, _nlr):
            _rows.append({
                "rho": _rho, "k": _k,
                "dev": relative_savings(_a, _b - _a, _pd, _rho),
                "test": relative_savings(_c, _d - _c, _pt, _rho),
                "test_R2": relative_savings(_e, _f - _e, _pt, _rho),
            })
    savings_curves = pd.DataFrame(_rows)

    _choice = []
    _lab = test.y_30.notna()
    for _rho in RHOS:
        _c = savings_curves[savings_curves.rho == _rho]
        _i = _c.dev.idxmax()
        _j = _c.test.idxmax()
        _m = (test.gb_cal_30 > 1.0 / _rho).to_numpy()
        _tp = float(((test.y_30 == 1) & _m).sum())
        _fp = float(((test.y_30 == 0) & _m).sum())
        _choice.append({
            "rho": _rho,
            "k_dev": _c.k[_i], "estalvi_dev": _c.dev[_i], "estalvi_test_k_dev": _c.test[_i],
            "estalvi_R2_k_dev": _c.test_R2[_i],
            "k_llindar": 100 * _m.mean(), "estalvi_llindar": relative_savings(_tp, _fp, _pt, _rho),
            "k_opt_test": _c.k[_j], "estalvi_opt_test": _c.test[_j],
            "estalvi_1pct": relative_savings(*curve_at(_tpt, _nlt, _ks, 1.0), _pt, _rho),
        })
    budget_choice = pd.DataFrame(_choice)
    return budget_choice, savings_curves


@app.cell
def _(np):
    def curve_at(tp, nl, ks, k):
        """(TP, FP) of a budget curve at the grid point closest to k."""
        i = int(np.argmin(np.abs(np.log(ks) - np.log(k))))
        return tp[i], nl[i] - tp[i]

    return (curve_at,)


@app.cell
def _(FIG_DIR, RHOS, RHO_COLOR, WRITE_OUTPUT, budget_choice, plt, savings_curves):
    _fig, _ax = plt.subplots(figsize=(8.5, 4.8))
    for _rho in RHOS:
        _c = savings_curves[savings_curves.rho == _rho]
        _ax.plot(_c.k, 100 * _c.test, color=RHO_COLOR[_rho], linewidth=2.2, label=f"ρ = {_rho}")
        _b = budget_choice[budget_choice.rho == _rho].iloc[0]
        _ax.scatter([_b.k_dev], [100 * _b.estalvi_test_k_dev], color=RHO_COLOR[_rho], s=60, zorder=4,
                    edgecolor="white", linewidth=1.5)
        _ax.annotate(f"k = {_b.k_dev:.2g} %".replace(".", ","), xy=(_b.k_dev, 100 * _b.estalvi_test_k_dev), xytext=(6, 6),
                     textcoords="offset points", fontsize=9)
    _ax.axhline(0, color="black", linewidth=0.8)
    for _k in (0.1, 1.0):
        _ax.axvline(_k, color="grey", linestyle="--", linewidth=0.8)
    _ax.set_xscale("log")
    _ax.set_xticks([0.01, 0.1, 1, 10])
    _ax.set_xticklabels(["0,01 %", "0,1 %", "1 %", "10 %"])
    _ax.set_ylim(-60, 70)
    _ax.set_xlabel("Pressupost: discs avisats cada setmana (% del parc)")
    _ax.set_ylabel("Estalvi relatiu (% del màxim)")
    _ax.set_title("Estalvi del GB b1 al test segons el pressupost (punt: k triat al desenvolupament)")
    _ax.grid(True, alpha=0.25)
    _ax.legend(loc="lower left", frameon=False)
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "aplicacio_estalvi.png", dpi=150)
    _fig
    return


@app.cell
def _(N_BOOT, RHOS, SEED, alert_credit, budget_choice, np, pd, relative_savings, test):
    # Paired drive bootstrap: alerts stay fixed (the decision taken on the real fleet), drives are
    # resampled with Poisson(1) weights; per-drive TP / FP / F sums make every replicate a dot product
    _codes, _ = pd.factorize(test.serial_number)
    _nd = _codes.max() + 1
    _y = test.y_30.to_numpy()
    _pos = (_y == 1).astype(float)
    _neg = (_y == 0).astype(float)
    _F = np.bincount(_codes, _pos, _nd)

    def _per_drive(credit):
        return np.bincount(_codes, credit * _pos, _nd), np.bincount(_codes, credit * _neg, _nd)

    _sets = {}
    for _rho in RHOS:
        _b = budget_choice[budget_choice.rho == _rho].iloc[0]
        _sets[(_rho, "GB, k del desenvolupament")] = _per_drive(alert_credit(test.cum_30, test.date, _b.k_dev))
        _sets[(_rho, "R2, mateix k")] = _per_drive(alert_credit(test.R2, test.date, _b.k_dev))
        _sets[(_rho, "GB, llindar p > 1/ρ")] = _per_drive((test.gb_cal_30 > 1.0 / _rho).to_numpy(float))

    _rng = np.random.default_rng(SEED)
    _boot = {_key: [] for _key in _sets}
    _diff = {_rho: [] for _rho in RHOS}
    for _ in range(N_BOOT):
        _w = _rng.poisson(1.0, _nd).astype(float)
        _f = _w @ _F
        _vals = {_key: relative_savings(_w @ _tp, _w @ _fp, _f, _key[0]) for _key, (_tp, _fp) in _sets.items()}
        for _key, _v in _vals.items():
            _boot[_key].append(_v)
        for _rho in RHOS:
            _diff[_rho].append(_vals[(_rho, "GB, k del desenvolupament")] - _vals[(_rho, "R2, mateix k")])

    _rows = []
    for _key, (_tp, _fp) in _sets.items():
        _est = relative_savings(_tp.sum(), _fp.sum(), _F.sum(), _key[0])
        _lo, _hi = np.percentile(_boot[_key], [2.5, 97.5])
        _rows.append({"ρ": _key[0], "regla": _key[1], "alertes per setmana": round((_tp.sum() + _fp.sum()) / test.date.nunique()),
                      "estalvi relatiu (%)": round(100 * _est, 1), "IC 95 %": f"{100 * _lo:.1f} – {100 * _hi:.1f}"})
    _point = {r["ρ"]: {} for r in _rows}
    for _r in _rows:
        _point[_r["ρ"]][_r["regla"]] = _r["estalvi relatiu (%)"]
    for _rho in RHOS:
        _d = np.asarray(_diff[_rho])
        _rows.append({"ρ": _rho, "regla": "GB − R2 (mateix k)", "alertes per setmana": None,
                      "estalvi relatiu (%)": round(_point[_rho]["GB, k del desenvolupament"] - _point[_rho]["R2, mateix k"], 1),
                      "IC 95 %": f"{100 * np.percentile(_d, 2.5):.1f} – {100 * np.percentile(_d, 97.5):.1f}"})
    savings_ci = pd.DataFrame(_rows).sort_values(["ρ", "regla"], kind="stable").reset_index(drop=True)
    return (savings_ci,)


@app.cell
def _(budget_choice, mo, savings_ci):
    _t = budget_choice.copy()
    for _c in [c for c in _t.columns if c.startswith("estalvi")]:
        _t[_c] = (100 * _t[_c]).round(1)
    for _c in ("k_dev", "k_llindar", "k_opt_test"):
        _t[_c] = _t[_c].round(3)
    mo.vstack([
        mo.md("**Pressupost triat i estalvi relatiu (%)**. `k_*` en % del parc; `estalvi_1pct` = amb l'1 % fix."),
        mo.ui.table(_t, selection=None),
        mo.md("**IC 95 % per bootstrap per disc** (1.000 rèpliques, alertes fixes; «alertes per setmana» "
              "compta només les files d'etiqueta coneguda):"),
        mo.ui.table(savings_ci, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Simulació per disc: marge, antelació i falses alarmes

    Cada dimecres s'avisen els k % amb més risc a 30 dies (`cum_30`). Es miren els discs, no
    les files:

    - **Fallades:** els discs que fallen dins dels 30 dies següents a alguna data de test
      (algun $y_{30} = 1$).
    - **Detectada amb marge d:** el disc ha rebut un avís almenys d dies abans de fallar (i com
      a molt 60 dies abans). **Detectable** = alguna data de test cau dins d'aquesta finestra:
      com que les dates són setmanals, no totes les fallades es poden avisar amb 7 o 14 dies.
    - **Antelació:** dies entre el primer avís (dins dels 60 dies anteriors) i la fallada. A
      l'histograma, l'última barra només cobreix 4 dies (57–60).
    - **Disc avisat:** «fallada» si falla entre el primer avís i 60 dies després de l'últim;
      «falsa alarma» si se'l segueix veient 60 dies després de l'últim avís sense fallar;
      «desconegut» si surt de les dades abans.
    - **Alertes noves per setmana:** discs avisats que no ho estaven el dimecres anterior. És la
      càrrega real, molt més baixa que k, perquè un disc avisat continua a la llista.
    """)
    return


@app.cell
def _(mo):
    sim_budget = mo.ui.dropdown(options={"0,1 %": 0.1, "0,5 %": 0.5, "1 %": 1.0}, value="0,1 %",
                                label="Pressupost de la simulació")
    sim_budget
    return (sim_budget,)


@app.cell
def _(MARGINS, alert_credit, drives, np, pd, test):
    _failing = set(test.loc[test.y_30 == 1, "serial_number"])
    _fail_date = drives["fail_date"]
    _last_seen = drives["last_seen"]
    _dates = np.sort(test.date.unique())
    _fr = test.loc[test.serial_number.isin(_failing), ["serial_number", "date"]].copy()
    _fr["fail_date"] = _fr.serial_number.map(_fail_date)
    _fr["days_before"] = (_fr.fail_date - _fr.date).dt.days
    _fr_mask = ((_fr.days_before >= 1) & (_fr.days_before <= 60)).to_numpy()

    def simulate(score, k, window=60):
        """Drive-level summary of weekly top-k % alerts (see the markdown above)."""
        alert = alert_credit(score, test.date, k) > 0.5
        fr = _fr.assign(alert=alert[_fr.index])[_fr_mask]
        g = fr.groupby("serial_number")
        fails = pd.DataFrame({"max_possible_lead": g.days_before.max()})
        fails["lead_days"] = fr[fr.alert].groupby("serial_number").days_before.max()
        for d in MARGINS:
            fails[f"detected_{d}d"] = fails.lead_days.fillna(-1) >= d
            fails[f"detectable_{d}d"] = fails.max_possible_lead >= d

        al = test.loc[alert, ["serial_number", "date"]].groupby("serial_number").date.agg(["min", "max"])
        al.columns = ["first_alert", "last_alert"]
        fd = pd.Series(al.index.map(_fail_date), index=al.index)
        ls = pd.Series(al.index.map(_last_seen), index=al.index)
        end = al.last_alert + pd.Timedelta(days=window)
        hit = fd.notna() & (fd > al.first_alert) & (fd <= end)
        al["outcome"] = np.where(hit, "fallada", np.where(ls >= end, "falsa alarma", "desconegut"))

        weekly = test.loc[alert, ["serial_number", "date"]]
        new = []
        prev = set()
        for i, d in enumerate(_dates):
            cur = set(weekly.serial_number[weekly.date == d])
            if i > 0:
                new.append(len(cur - prev))
            prev = cur
        return fails, al, len(weekly) / len(_dates), float(np.mean(new))

    return (simulate,)


@app.cell
def _(MARGINS, SCORERS, mo, pd, score_col, sim_budget, simulate, test):
    _rows = []
    sim_leads = {}
    sim_alerted = {}
    for _s in SCORERS:
        _col = score_col(_s, 30)
        _col = f"{_col}_jit" if _s in ("R2", "R3") else _col
        _fails, _al, _per_week, _new = simulate(test[_col], sim_budget.value)
        sim_leads[_s] = _fails.lead_days.dropna()
        sim_alerted[_s] = _al
        _row = {"model": SCORERS[_s], "discs que fallen": len(_fails)}
        for _d in MARGINS:
            _row[f"detectades ≥ {_d} d (%)"] = round(100 * _fails[f"detected_{_d}d"].mean(), 1)
        _row["antelació mediana (dies)"] = float(_fails.lead_days.median())
        _row["alertes per setmana"] = round(_per_week)
        _row["alertes noves per setmana"] = round(_new)
        _oc = _al.outcome.value_counts()
        _known = _oc.get("fallada", 0) + _oc.get("falsa alarma", 0)
        _row["discs avisats"] = len(_al)
        _row["dels avisats, fallen (%)"] = round(100 * _oc.get("fallada", 0) / _known, 1)
        _rows.append(_row)
    sim_summary = pd.DataFrame(_rows)
    _fails_gb = simulate(test["cum_30"], sim_budget.value)[0]
    _detectable = ", ".join(f"{100 * _fails_gb[f'detectable_{_d}d'].mean():.0f} % amb {_d} d" for _d in MARGINS)
    mo.vstack([
        mo.md(f"**Simulació amb un pressupost del {sim_budget.selected_key}.** Màxim possible amb dates "
              f"setmanals (fallades amb alguna data de test dins de la finestra): {_detectable}."),
        mo.ui.table(sim_summary, selection=None),
    ])
    return sim_leads, sim_summary


@app.cell
def _(FIG_DIR, SCORERS, SCORER_COLOR, WRITE_OUTPUT, np, plt, sim_budget, sim_leads):
    _fig, _ax = plt.subplots(figsize=(8.5, 4.2))
    _bins = np.r_[np.arange(0.5, 57, 7), 60.5]  # weekly bins; the window ends at 60 days
    for _s in ("gb", "R2"):
        _ax.hist(sim_leads[_s], bins=_bins, histtype="step", linewidth=2.2, color=SCORER_COLOR[_s],
                 label=f"{SCORERS[_s]} ({len(sim_leads[_s]):,} fallades avisades)")
    _ax.set_xlabel("Antelació: dies entre el primer avís i la fallada")
    _ax.set_ylabel("Discs")
    _ax.set_xticks(list(range(0, 57, 7)) + [60])
    _ax.set_xlim(0, 61)
    _ax.set_title(f"Antelació de l'avís (pressupost del {sim_budget.selected_key})")
    _ax.grid(True, alpha=0.25)
    _ax.legend(frameon=False)
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / f"aplicacio_antelacio_k{sim_budget.value:g}.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Classes d'urgència

    Cada dimecres, i per a cada disc:

    | Classe | Condició (percentil de la data) | Acció |
    | --- | --- | --- |
    | Urgent | entre el k_u % amb més `cum_7` | Copiar dades o substituir aquesta setmana |
    | Programar | entre el k_p % amb més `cum_30`, i no urgent | Demanar el recanvi i substituir a la propera finestra |
    | Vigilar | entre el k_v % amb més `cum_60`, i cap de les anteriors | Revisar cada setmana |
    | Cap acció | la resta | — |

    Es fan per percentil i no per llindar de probabilitat perquè les probabilitats altes estan
    sobreestimades (×2–3 al 0,1 % de més risc). Dues taules: quants discs de cada classe fallen
    a 7, 30 i 60 dies, i en quina classe estaven les fallades segons quan van passar.
    """)
    return


@app.cell
def _(mo):
    k_urgent = mo.ui.number(start=0.01, stop=5, step=0.01, value=0.1, label="k urgent (%)")
    k_program = mo.ui.number(start=0.01, stop=5, step=0.01, value=0.5, label="k programar (%)")
    k_watch = mo.ui.number(start=0.01, stop=10, step=0.01, value=1.0, label="k vigilar (%)")
    mo.hstack([k_urgent, k_program, k_watch], justify="start")
    return k_program, k_urgent, k_watch


@app.cell
def _(alert_credit, k_program, k_urgent, k_watch, mo, np, pd, test):
    _u = alert_credit(test.cum_7, test.date, k_urgent.value) > 0.5
    _p = (alert_credit(test.cum_30, test.date, k_program.value) > 0.5) & ~_u
    _v = (alert_credit(test.cum_60, test.date, k_watch.value) > 0.5) & ~_u & ~_p
    _classes = ["Urgent", "Programar", "Vigilar", "Cap acció"]
    urgency = pd.Categorical(np.select([_u, _p, _v], _classes[:3], "Cap acció"), categories=_classes, ordered=True)

    _n_dates = test.date.nunique()
    _rows = []
    for _c in _classes:
        _m = urgency == _c
        _r = {"classe": _c, "discs per setmana": round(_m.sum() / _n_dates)}
        for _h in (7, 30, 60):
            _y = test.loc[_m, f"y_{_h}"]
            _r[f"fallen en {_h} d (%)"] = round(100 * float(_y.mean()), 2)
        _rows.append(_r)
    urgency_rates = pd.DataFrame(_rows)

    _band = np.select(
        [test.y_7 == 1, (test.y_30 == 1) & (test.y_7 == 0), (test.y_60 == 1) & (test.y_30 == 0)],
        ["0–7 dies", "7–30 dies", "30–60 dies"], "cap",
    )
    _known = _band != "cap"
    urgency_by_band = (
        pd.crosstab(pd.Series(_band[_known], name="la fallada arriba en"),
                    pd.Series(urgency[_known], name="classe a la data L"), normalize="index")
        .reindex(["0–7 dies", "7–30 dies", "30–60 dies"]).mul(100).round(1)
    )
    mo.vstack([
        mo.md("**Taxa de fallada de cada classe** (files d'etiqueta coneguda):"),
        mo.ui.table(urgency_rates, selection=None),
        mo.md("**On queden les fallades** (% de cada fila; files amb fallada en aquella franja):"),
        urgency_by_band,
    ])
    return urgency_by_band, urgency_rates


@app.cell
def _(OUT_DIR, WRITE_OUTPUT, budget_choice, budget_curves, mo, savings_ci, savings_curves, sim_budget,
      sim_summary, urgency_by_band, urgency_rates):
    if WRITE_OUTPUT:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        budget_curves.to_csv(OUT_DIR / "corbes_pressupost.csv", index=False)
        savings_curves.to_csv(OUT_DIR / "corbes_estalvi.csv", index=False)
        budget_choice.to_csv(OUT_DIR / "pressupost_triat.csv", index=False)
        savings_ci.to_csv(OUT_DIR / "estalvi_ic.csv", index=False)
        sim_summary.to_csv(OUT_DIR / f"simulacio_k{sim_budget.value:g}.csv", index=False)
        urgency_rates.to_csv(OUT_DIR / "urgencia_taxes.csv", index=False)
        urgency_by_band.to_csv(OUT_DIR / "urgencia_per_franja.csv")
    mo.md(f"Sortides desades a `{OUT_DIR}`." if WRITE_OUTPUT else "Sense `-- --write 1`: no es desa res.")
    return


if __name__ == "__main__":
    app.run()
