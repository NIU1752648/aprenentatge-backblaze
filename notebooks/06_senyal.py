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
    # 06 · D'on ve el senyal

    Backblaze decideix que un disc ha fallat en part mirant cinc comptadors d'error SMART (5, 187,
    188, 197 i 198), que també són variables dels nostres models. En aquest notebook mirem quina
    part del que fa el model és aquesta mateixa regla i quina part és anticipació real.

    Ho fem de tres maneres. Primer, afegim les variables al model per grups i mirem quant millora
    amb cada grup. Després, separem els discs «nets» (tots els comptadors a 0) dels «bruts» o
    marcats (algun comptador més gran que 0) i mirem si el model troba fallades entre els nets.
    Finalment, mostrem un arbre de decisió poc profund per veure de manera llegible què fa el
    model amb els comptadors i sense.

    Els resultats de l'escala de variables surten de l'script `feature_ladder.py` i l'arbre, de
    `small_tree.py` (externs al notebook); la separació entre discs nets i bruts es calcula aquí a
    partir de les prediccions del test.
    """)
    return


@app.cell
def _(Path, mo):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    OUT = BASE / "out"
    FIG_DIR = OUT / "figures"
    OUT_DIR = OUT / "senyal"
    WRITE_OUTPUT = str(mo.cli_args().get("write", "0")) not in ("0", "", "false", "False")
    ERR = ["5", "187", "188", "197", "198"]
    HORIZONS = [7, 30, 60]
    BANDS = ["b_0_7", "b_7_30", "b_30_60"]
    BAND_LABEL = {"b_0_7": "0–7 dies", "b_7_30": "7–30 dies", "b_30_60": "30–60 dies"}
    STEPS = ["G0", "G0_G1", "G0_G1_GO", "G0_G1_GO_G2", "G0_G1_GO_G2_G3"]
    STEP_LABEL = ["model\ni edat", "+ altres\nSMART", "+ absèn-\ncies", "+ compt.\n(valor)", "+ compt.\n(canvis)"]
    N_BOOT = 1000
    SEED = 0
    # Categorical slots of the reference palette, fixed per entity
    COLOR = {"gb": "#257de0", "lr": "#00b894", "rf": "#f47230", "taxa": "#ee7fac", "R2": "#f2a600"}
    return (
        BANDS,
        BAND_LABEL,
        COLOR,
        ERR,
        FIG_DIR,
        HORIZONS,
        N_BOOT,
        OUT,
        OUT_DIR,
        SEED,
        STEPS,
        STEP_LABEL,
        WRITE_OUTPUT,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Escala de variables.** Entrenem el gradient boosting i la regressió logística afegint les
    variables per grups: primer el model, la capacitat i l'edat del disc; després els altres SMART
    que no són d'error; després les absències; després el valor dels cinc comptadors d'error, i
    finalment els seus canvis en 1, 7 i 30 dies. Ho avaluem amb la validació creuada per disc de
    l'entrenament. Les línies discontínues són dues referències sense aprenentatge: la taxa de
    fallada per model i edat i la regla R2.
    """)
    return


@app.cell
def _(OUT, pd):
    ladder = pd.read_csv(OUT / "ladder" / "ladder_summary.csv")
    return (ladder,)


@app.cell
def _(BANDS, BAND_LABEL, COLOR, FIG_DIR, STEPS, STEP_LABEL, WRITE_OUTPUT, ladder, np, plt):
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    _x = np.arange(len(STEPS))
    for _ax, _band in zip(_axes, BANDS):
        _s = ladder[(ladder.segment == "all") & (ladder.target == _band)]
        for _m, _lab in (("gb", "Gradient boosting"), ("lr", "Logística")):
            _r = _s[_s.scorer.isin([f"{_m}:{st}" for st in STEPS])].set_index("step").reindex(STEPS)
            _ax.errorbar(_x, 100 * _r["recall@1%"], yerr=100 * _r["recall@1%_sd"], marker="o", markersize=7,
                         linewidth=2, capsize=3, color=COLOR[_m], label=_lab)
        for _ref, _key, _lab in (("Taxa_model_edat", "taxa", "Taxa per model i edat"), ("R2_pujada_7d", "R2", "R2 (pujada en 7 dies)")):
            _v = _s.loc[_s.scorer == _ref, "recall@1%"]
            if len(_v):
                _ax.axhline(100 * _v.iloc[0], color=COLOR[_key], linestyle="--", linewidth=1.4, label=_lab)
        _ax.set_title(f"Franja {BAND_LABEL[_band]}")
        _ax.set_xticks(_x)
        _ax.set_xticklabels(STEP_LABEL, fontsize=8.5)
        _ax.grid(True, axis="y", alpha=0.25)
        _ax.set_ylim(0, 80)
    _axes[0].set_ylabel("Fallades detectades amb l'1 % d'alertes (%)")
    _axes[0].legend(loc="upper left", frameon=False, fontsize=8.5)
    _fig.suptitle("Què aporta cada grup de variables (validació creuada a l'entrenament)")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "senyal_e1_escala.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Afegir els comptadors d'error fa pujar la detecció amb l'1 % entre 28 i 34 punts; tota la resta
    de variables, a sobre dels comptadors, només n'afegeix entre 1 i 3. A més, el model amb només
    els comptadors ja supera la regla R2 en 11–13 punts: llegeix millor la mateixa informació.

    **Discs nets i bruts.** A cada data de test, separem els discs en tres grups segons els cinc
    comptadors: **bruts** (algun comptador més gran que 0), **nets amb absents** (cap més gran que
    0, però el fabricant no reporta algun comptador) i **nets estrictes** (els cinc reportats i a
    0). Als nets estrictes la regla de Backblaze no pot dir res: si el model hi troba fallades
    millor que l'atzar, és anticipació real. La taula mostra quina part del parc i de les fallades
    hi ha a cada grup.
    """)
    return


@app.cell
def _(ERR, OUT, np, pd):
    _cols = ["date", "serial_number", "y_7", "y_30", "y_60", "cum_7", "cum_30", "cum_60"]
    e2 = pd.read_parquet(OUT / "test" / "test_pred_gb_b1.parquet", columns=_cols)
    for _m in ("rf", "lr"):
        _p = pd.read_parquet(OUT / "test" / f"test_pred_{_m}_b1.parquet", columns=["cum_7", "cum_30", "cum_60"])
        for _h in (7, 30, 60):
            e2[f"{_m}_cum_{_h}"] = _p[f"cum_{_h}"].to_numpy()
    _bl = pd.read_parquet(OUT / "test" / "test_baselines.parquet")
    for _c in ("R2_pujada_7d", "Taxa_model_edat_7", "Taxa_model_edat_30", "Taxa_model_edat_60"):
        e2[_c] = _bl[_c].to_numpy(np.float64)

    _dates = sorted(pd.to_datetime(e2.date).dt.strftime("%Y-%m-%d").unique())
    _lm = pd.concat([
        pd.read_parquet(OUT / "landmarks" / f"L={_d}.parquet", columns=["date", "serial_number"] + [f"smart_{i}_raw" for i in ERR])
        for _d in _dates
    ])
    _lm["date"] = pd.to_datetime(_lm["date"])
    e2["date"] = pd.to_datetime(e2["date"])
    _n = len(e2)
    e2 = e2.merge(_lm, on=["date", "serial_number"], how="left", validate="one_to_one")
    assert len(e2) == _n
    _C = e2[[f"smart_{i}_raw" for i in ERR]].to_numpy(np.float64)
    _marked = (np.nan_to_num(_C, nan=0.0) > 0).any(axis=1)
    _present = ~np.isnan(_C).any(axis=1)
    e2["segment"] = np.select([_marked, _present], ["marcat", "net estricte"], "net amb absents")
    _fh = pd.read_parquet(OUT / "failure_history.parquet", columns=["serial_number", "err_at_fail"]).set_index("serial_number")
    e2["clean_failure"] = e2.serial_number.map(_fh.err_at_fail).eq(0).to_numpy()
    e2 = e2.drop(columns=[f"smart_{i}_raw" for i in ERR])
    return (e2,)


@app.cell
def _(np, pd):
    def alert_credit(score, date, k):
        """Per-row alert weight in [0, 1] for a budget of k % of every date: the top
        round(k % * n) rows by score, ties share the remaining alerts (as in test_eval.py)."""
        score = np.asarray(score, np.float64)
        codes, _ = pd.factorize(np.asarray(date), sort=True)
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.r_[True, np.diff(codes[order]) != 0, True])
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

    SCORER_COLS = {
        "gb": ("Gradient boosting", "cum_{h}"),
        "rf": ("Random forest", "rf_cum_{h}"),
        "lr": ("Regressió logística", "lr_cum_{h}"),
        "taxa": ("Taxa per model i edat", "Taxa_model_edat_{h}"),
        "R2": ("R2 (pujada en 7 dies)", "R2_pujada_7d"),
    }
    return SCORER_COLS, alert_credit


@app.cell
def _(HORIZONS, e2, mo, pd):
    _rows = []
    for _seg in ("marcat", "net amb absents", "net estricte"):
        _m = e2.segment == _seg
        _r = {"grup": {"marcat": "bruts", "net amb absents": "nets amb absents", "net estricte": "nets estrictes"}[_seg], "% del parc": round(100 * _m.mean(), 1)}
        for _h in HORIZONS:
            _pos = e2[f"y_{_h}"] == 1
            _r[f"% de les fallades a {_h} dies"] = round(100 * (_pos & _m).sum() / _pos.sum(), 1)
            _r[f"taxa de fallada a {_h} dies (%)"] = round(100 * float(e2.loc[_m, f"y_{_h}"].mean()), 3)
        _rows.append(_r)
    e2_composition = pd.DataFrame(_rows)
    mo.ui.table(e2_composition, selection=None, show_column_summaries=False)
    return (e2_composition,)


@app.cell
def _(HORIZONS, N_BOOT, SCORER_COLS, SEED, alert_credit, e2, np, pd):
    # Own budget within each segment; paired drive bootstrap (Poisson weights, alerts fixed) of
    # model - taxa per model i edat
    _rng = np.random.default_rng(SEED)
    _rows = []
    _ci_rows = []
    for _seg in ("marcat", "net amb absents", "net estricte"):
        _s = e2[e2.segment == _seg]
        _codes, _ = pd.factorize(_s.serial_number)
        _nd = _codes.max() + 1
        for _h in HORIZONS:
            _pos = (_s[f"y_{_h}"] == 1).to_numpy(float)
            _P = np.bincount(_codes, _pos, _nd)
            _tp = {}
            for _k, (_lab, _col) in SCORER_COLS.items():
                _c = alert_credit(_s[_col.format(h=_h)], _s.date, 1.0)
                _tp[_k] = np.bincount(_codes, _c * _pos, _nd)
                _rows.append({"segment": _seg, "h": _h, "scorer": _k, "model": _lab,
                              "recall": _tp[_k].sum() / _P.sum(), "n_pos": int(_P.sum())})
            _boot = {k: [] for k in ("gb", "rf", "lr")}
            for _ in range(N_BOOT):
                _w = _rng.poisson(1.0, _nd).astype(float)
                _den = _w @ _P
                _base = (_w @ _tp["taxa"]) / _den
                for _k in _boot:
                    _boot[_k].append((_w @ _tp[_k]) / _den - _base)
            for _k, _v in _boot.items():
                _est = (_tp[_k].sum() - _tp["taxa"].sum()) / _P.sum()
                _lo, _hi = np.percentile(_v, [2.5, 97.5])
                _ci_rows.append({"segment": _seg, "h": _h, "contrast": f"{_k} − taxa",
                                 "estimate": _est, "ci_low": _lo, "ci_high": _hi})
    e2_own = pd.DataFrame(_rows)
    e2_ci = pd.DataFrame(_ci_rows)
    return e2_ci, e2_own


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El gràfic mostra quantes fallades es detecten si l'operador revisa l'1 % dels discs de cada
    grup amb més risc, com si tingués un pressupost separat per a cada grup. Una ordenació a
    l'atzar en detectaria l'1 %.
    """)
    return


@app.cell
def _(COLOR, FIG_DIR, HORIZONS, SCORER_COLS, WRITE_OUTPUT, e2_own, np, plt):
    SEG_LABEL = {"marcat": "Bruts", "net amb absents": "Nets amb absents", "net estricte": "Nets estrictes"}
    _segs = ["marcat", "net amb absents", "net estricte"]
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    _w = 0.16
    for _ax, _seg in zip(_axes, _segs):
        _x = np.arange(len(HORIZONS))
        for _i, _k in enumerate(SCORER_COLS):
            _v = [100 * e2_own[(e2_own.segment == _seg) & (e2_own.h == _h) & (e2_own.scorer == _k)].recall.iloc[0] for _h in HORIZONS]
            _ax.bar(_x + (_i - 2) * _w, _v, width=_w * 0.9, color=COLOR[_k], label=SCORER_COLS[_k][0])
        _ax.axhline(1.0, color="black", linestyle=":", linewidth=1)
        _ax.set_xticks(_x)
        _ax.set_xticklabels([f"{h} dies" for h in HORIZONS])
        _n = e2_own[(e2_own.segment == _seg) & (e2_own.scorer == "gb")].n_pos.tolist()
        _ax.set_title(f"{SEG_LABEL[_seg]}\n(fallades: {' / '.join(f'{n:,}'.replace(',', '.') for n in _n)})", fontsize=10)
        _ax.grid(True, axis="y", alpha=0.25)
    _axes[0].set_ylabel("Fallades detectades amb l'1 % del segment (%)")
    _axes[2].legend(loc="upper right", frameon=False, fontsize=8.5)
    _fig.suptitle("Fallades detectades amb l'1 % de cada grup al test (línia de punts: atzar, 1 %)")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "senyal_e2_segments.png", dpi=150)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Entre els discs nets estrictes, el gradient boosting detecta el 7–8 % de les fallades i el
    random forest el 8–12 %, contra l'1,1–1,4 % de la taxa per model i edat, que aquí és com
    l'atzar. Hi ha anticipació real, però petita. Amb el pressupost global de l'1 % de tot el parc,
    però, el model no avisa mai cap disc net estricte: tota la llista d'alertes l'ocupen discs bruts.

    **Arbre de decisió.** Un arbre poc profund entrenat amb totes les variables i un altre sense els
    cinc comptadors d'error. Amb els comptadors, les primeres particions són comptadors; sense,
    l'arbre ha de fer servir altres senyals, molt més febles.
    """)
    return


@app.cell
def _(OUT, mo):
    _imgs = [(OUT / "figures" / n, t) for n, t in (("arbre_poc_profund.png", "Amb totes les variables"),
                                                    ("arbre_sense_comptadors.png", "Sense els cinc comptadors"))]
    mo.vstack([mo.vstack([mo.md(f"**{t}**"), mo.image(src=str(p), width=900)]) for p, t in _imgs if p.exists()])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Els models aprenen sobretot la regla de Backblaze: els cinc comptadors d'error aporten gairebé
    tot el senyal, i aquest senyal es manté a 30 i 60 dies, així que els comptadors avisen amb
    setmanes de marge. Tot i així, els models aporten més que una regla simple, perquè llegeixen
    millor els mateixos comptadors (valors, canvis i combinacions). Els comptadors no ho expliquen
    tot: hi ha fallades de discs nets que el model gairebé no troba, i on hi troba alguna cosa
    l'anticipació és petita i només es podria aprofitar amb un pressupost separat per a aquests
    discs.
    """)
    return


@app.cell
def _(OUT_DIR, WRITE_OUTPUT, e2_ci, e2_composition, e2_own):
    if WRITE_OUTPUT:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        e2_composition.to_csv(OUT_DIR / "e2_composicio.csv", index=False)
        e2_own.to_csv(OUT_DIR / "e2_pressupost_propi.csv", index=False)
        e2_ci.to_csv(OUT_DIR / "e2_ic.csv", index=False)
    return


if __name__ == "__main__":
    app.run()
