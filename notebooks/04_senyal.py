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
    # 04 · De què ens podem refiar: d'on ve el senyal (Q0: E1, E2, SHAP i l'arbre)

    Backblaze decideix que un disc ha fallat en part pels comptadors SMART 5, 187, 188, 197 i
    198, que també són variables del model. Aquest notebook mesura quina part del senyal és
    aquesta regla i quina és anticipació real:

    1. **E1, escala de variables** (desenvolupament, fora de fold; `scripts/feature_ladder.py`,
       `out/ladder/`): el GB i la logística per franja amb G0 (context: model, capacitat, edat),
       +G1 (SMART que no són d'error), +GO (senyal operatiu: absències, dies observats), +G2
       (nivells dels cinc comptadors) i +G3 (canvis dels comptadors en 1, 7 i 30 dies).
    2. **Permutació i SHAP del GB b1 al test** (`notebooks/08_interpretabilitat.py`,
       `out/interpretabilitat/`).
    3. **E2, discs nets i marcats al test**, amb la definició **estricta** de disc net (els cinc
       comptadors presents i a 0 a la data L), separada dels discs nets amb algun comptador
       absent (molts fabricants no reporten el 187 o el 188). I fallades netes: discs sense cap
       comptador > 0 el dia de la fallada.
    4. **L'arbre poc profund** del Sergi (`scripts/small_tree.py`), amb i sense comptadors.

    Llegeix CSV ja calculats, les prediccions del test (`out/test/`), els cinc comptadors de les
    17 dates de test (`out/landmarks/`) i `out/failure_history.parquet`. Uns 60 s. Amb
    `-- --write 1` desa els CSV d'E2 a `out/senyal/` i les figures a `out/figures/senyal_*.png`.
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
    STEP_LABEL = ["G0\ncontext", "+G1\nSMART no error", "+GO\noperatiu", "+G2\nnivells", "+G3\ncanvis"]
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
    ## 1 · E1: escala de variables per franja (desenvolupament)

    Detecció amb l'1 % d'alertes de cada data, mitjana dels 3 folds de `GroupKFold` per disc
    (barres: desviació entre folds). Les línies horitzontals són les referències sense
    aprenentatge: la taxa de fallada per model i edat i R2 (algun comptador ha pujat en 7 dies).
    """)
    return


@app.cell
def _(OUT, pd):
    ladder = pd.read_csv(OUT / "ladder" / "ladder_summary.csv")
    contrasts = pd.read_csv(OUT / "ladder" / "ladder_contrasts.csv")
    return contrasts, ladder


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
    _fig.suptitle("E1: què aporta cada grup de variables (desenvolupament, fora de fold)")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "senyal_e1_escala.png", dpi=150)
    _fig
    return


@app.cell
def _(BANDS, BAND_LABEL, contrasts, mo, pd):
    _keep = {
        "gb:G0-Taxa_model_edat": "Context (G0) − taxa per model i edat",
        "gb:G0_G1_GO_G2_G3-G0_G1_GO": "Què afegeixen els comptadors (G2+G3)",
        "gb:G0_G1_GO_G2_G3-G2_G3": "Què afegeix la resta a sobre dels comptadors",
        "gb:G2_G3-R2_pujada_7d": "Només comptadors (GB) − R2",
    }
    # The 0-7 band has the same label as y_7 (identical estimates); the bootstrap was run on y_7
    _target = {"y_7": "b_0_7", "b_7_30": "b_7_30", "b_30_60": "b_30_60"}
    _c = contrasts[(contrasts.segment == "all") & (contrasts.metric == "recall@1%")
                   & contrasts.contrast.isin(_keep) & contrasts.target.isin(_target)].copy()
    _c["contrast"] = _c.contrast.map(_keep)
    _c["franja"] = _c.target.map(_target).map(BAND_LABEL)
    _c["punts"] = _c.apply(lambda r: f"{100 * r.pooled_estimate:+.1f} ({100 * r.ci_low:+.1f} a {100 * r.ci_high:+.1f})", axis=1)
    e1_table = _c.pivot(index="contrast", columns="franja", values="punts").reindex(
        index=list(_keep.values()), columns=[BAND_LABEL[b] for b in BANDS])
    mo.vstack([mo.md("**Contrastos del GB, punts de detecció amb l'1 %** (estimació conjunta fora de fold i "
                     "IC 95 % per bootstrap per disc):"), e1_table])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Permutació i SHAP del GB b1 (test)

    **Permutació per grups:** caiguda de la detecció amb l'1 % quan es barregen les variables
    d'un grup. **SHAP a les alertes** (l'1 % amb més risc de cada data): quina part de la
    pujada del logit respecte de la base ve dels comptadors (G2+G3). «Netes» són les alertes
    sense cap comptador > 0.
    """)
    return


@app.cell
def _(BANDS, BAND_LABEL, OUT, mo, pd):
    _perm = pd.read_csv(OUT / "interpretabilitat" / "permutacio.csv")
    _p = _perm[_perm.kind == "grup"].copy()
    _p["franja"] = _p.band.map(BAND_LABEL)
    perm_table = (100 * _p.pivot(index="group", columns="franja", values="drop_recall")).round(1).reindex(
        index=["G2", "G3", "G0", "GO", "G1"], columns=[BAND_LABEL[b] for b in BANDS])

    _sh = pd.read_csv(OUT / "interpretabilitat" / "shap_alertes.csv")
    _sh["franja"] = _sh.band.map(BAND_LABEL)
    _sh["text"] = _sh.apply(lambda r: f"{100 * r.share_G2G3_of_increase:.0f} % (n = {r.n:,})", axis=1)
    shap_table = _sh.pivot(index="alerts", columns="franja", values="text").reindex(
        index=["totes", "amb errors", "netes", "encerts (y=1)"], columns=[BAND_LABEL[b] for b in BANDS])
    _imgs = [OUT / "figures" / n for n in ("interp_permutacio_grups.png", "interp_shap_grups_franja.png")]
    mo.vstack([
        mo.md("**Caiguda de la detecció amb l'1 % en permutar cada grup (punts):**"), perm_table,
        mo.md("**Part de la pujada del logit que ve de G2+G3, a les alertes:**"), shap_table,
        mo.hstack([mo.image(src=str(p), width=480) for p in _imgs if p.exists()]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · E2: discs nets i marcats al test

    A cada data de test, cada disc cau en un segment segons els cinc comptadors a L:

    - **Marcat:** algun comptador > 0. Aquí la regla de Backblaze ja «sap» alguna cosa.
    - **Net amb absents:** cap > 0, però algun absent (el fabricant no el reporta). El model
      pot fer servir l'absència, que identifica el fabricant.
    - **Net estricte:** els cinc presents i a 0. La regla no pot dir res: si el model hi
      detecta fallades millor que la taxa per model i edat, és anticipació.

    Dues mesures:

    - **Pressupost propi:** l'1 % dels discs *del segment* amb més risc a cada data, com si
      l'operador revisés només aquest grup. Una ordenació a l'atzar detecta l'1 %.
    - **Fallades netes amb el pressupost global** (l'1 % de tot el parc): de les fallades
      d'aquest tipus, quantes avisa el model en condicions reals.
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
        "gb": ("GB b1", "cum_{h}"),
        "rf": ("Random forest b1", "rf_cum_{h}"),
        "lr": ("Logística b1", "lr_cum_{h}"),
        "taxa": ("Taxa per model i edat", "Taxa_model_edat_{h}"),
        "R2": ("R2 (pujada en 7 dies)", "R2_pujada_7d"),
    }
    return SCORER_COLS, alert_credit


@app.cell
def _(HORIZONS, e2, mo, pd):
    _rows = []
    for _seg in ("marcat", "net amb absents", "net estricte"):
        _m = e2.segment == _seg
        _r = {"segment": _seg, "files (%)": round(100 * _m.mean(), 1)}
        for _h in HORIZONS:
            _pos = e2[f"y_{_h}"] == 1
            _r[f"fallades a {_h} d (%)"] = round(100 * (_pos & _m).sum() / _pos.sum(), 1)
            _r[f"taxa a {_h} d (%)"] = round(100 * float(e2.loc[_m, f"y_{_h}"].mean()), 3)
        _rows.append(_r)
    e2_composition = pd.DataFrame(_rows)
    mo.vstack([mo.md("**Composició del test** (files = disc × data; fallades = files amb $y_t = 1$):"),
               mo.ui.table(e2_composition, selection=None)])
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


@app.cell
def _(COLOR, FIG_DIR, HORIZONS, SCORER_COLS, WRITE_OUTPUT, e2_own, np, plt):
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
        _ax.set_title(f"{_seg.capitalize()}\n(fallades: {' / '.join(f'{n:,}'.replace(',', '.') for n in _n)})", fontsize=10)
        _ax.grid(True, axis="y", alpha=0.25)
    _axes[0].set_ylabel("Fallades detectades amb l'1 % del segment (%)")
    _axes[2].legend(loc="upper right", frameon=False, fontsize=8.5)
    _fig.suptitle("E2: detecció dins de cada segment al test (línia de punts: atzar, 1 %)")
    _fig.tight_layout()
    if WRITE_OUTPUT:
        _fig.savefig(FIG_DIR / "senyal_e2_segments.png", dpi=150)
    _fig
    return


@app.cell
def _(HORIZONS, e2_ci, mo):
    _t = e2_ci.copy()
    _t["punts"] = _t.apply(lambda r: f"{100 * r.estimate:+.1f} ({100 * r.ci_low:+.1f} a {100 * r.ci_high:+.1f})", axis=1)
    e2_ci_table = _t.pivot_table(index=["segment", "contrast"], columns="h", values="punts", aggfunc="first")[HORIZONS].rename(columns=lambda c: f"{c} dies")
    mo.vstack([mo.md("**Model − taxa per model i edat, pressupost propi** (punts, IC 95 % per bootstrap per disc):"),
               e2_ci_table])
    return


@app.cell
def _(HORIZONS, SCORER_COLS, alert_credit, e2, mo, pd):
    _rows = []
    for _h in HORIZONS:
        _pos = (e2[f"y_{_h}"] == 1).to_numpy()
        _groups = {
            "totes": _pos,
            "disc marcat a L": _pos & (e2.segment == "marcat").to_numpy(),
            "net estricte a L": _pos & (e2.segment == "net estricte").to_numpy(),
            "fallada neta (cap comptador > 0 el dia de la fallada)": _pos & e2.clean_failure.to_numpy(),
        }
        for _k, (_lab, _col) in SCORER_COLS.items():
            _c = alert_credit(e2[_col.format(h=_h)], e2.date, 1.0)
            for _g, _m in _groups.items():
                _rows.append({"h": _h, "model": _lab, "fallades": _g, "n": int(_m.sum()),
                              "detectades (%)": round(100 * _c[_m].mean(), 1)})
    e2_global = pd.DataFrame(_rows)
    _t = e2_global.pivot_table(index=["fallades", "model"], columns="h", values="detectades (%)", sort=False).rename(columns=lambda c: f"{c} dies")
    _n = e2_global[e2_global.model == "GB b1"].pivot_table(index="fallades", columns="h", values="n", sort=False).rename(columns=lambda c: f"{c} dies")
    mo.vstack([mo.md("**Fallades detectades amb el pressupost global de l'1 %**, segons el tipus de fallada (%):"), _t,
               mo.md("Nombre de files positives de cada tipus:"), _n])
    return (e2_global,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · L'arbre poc profund (Sergi)

    Arbre de decisió de profunditat petita entrenat al desenvolupament (`scripts/small_tree.py`),
    amb totes les variables i sense els comptadors d'error. Serveix per veure, de manera
    llegible, què fa el model quan té els comptadors (les primeres particions són comptadors) i
    què li queda quan no els té.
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
    ## 5 · Conclusions (Q0)

    - **Gairebé tot el senyal són els cinc comptadors.** A E1, afegir els nivells i els canvis
      dels comptadors (G2+G3) puja la detecció amb l'1 % +34 / +32 / +28 punts a les franges
      0–7 / 7–30 / 30–60; tota la resta, a sobre dels comptadors, només +2,7 / +1,2 / +1,1. El GB
      amb només els comptadors ja supera R2 en 11–13 punts: el model llegeix millor la mateixa
      informació que la regla (nivells, canvis, combinacions). La permutació i el SHAP al test
      diuen el mateix: G2+G3 són el 75–88 % de la pujada del logit a les alertes.
    - **El guany dels comptadors es manté a 30–60 dies** (+28 punts). Els comptadors no avisen
      només de la fallada imminent: hi ha setmanes de marge. La regla de Backblaze és tardana,
      no errònia.
    - **Als discs nets estrictes hi ha anticipació real, però petita.** Són el 28 % del parc i el
      8–10 % de les fallades. Amb un pressupost propi de l'1 % d'aquest grup, el GB en detecta el
      7–8 % i el random forest el 8–12 %, contra l'1,1–1,4 % de la taxa per model i edat (que aquí
      és com l'atzar). GB − taxa: +5,9 / +6,6 / +6,1 punts, cap IC inclou 0.
    - **Als discs nets amb comptadors absents** (64 % del parc) el GB detecta més (11–21 %), però
      en part per l'absència mateixa, que identifica el fabricant.
    - **Amb el pressupost global de l'1 %, el model no avisa mai un disc net estricte** (0 %).
      De les fallades netes (cap comptador > 0 el dia de la fallada), el GB n'avisa el 4,5–10 %.
    - **Lectura:** el model és sobretot la regla de Backblaze amb una ordenació molt millor, i
      serveix per prioritzar entre discs ja marcats. L'anticipació en discs nets existeix, però
      només es podria aprofitar amb un pressupost separat per a aquest grup, i amb poc rendiment.
    """)
    return


@app.cell
def _(OUT_DIR, WRITE_OUTPUT, e2_ci, e2_composition, e2_global, e2_own, mo):
    if WRITE_OUTPUT:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        e2_composition.to_csv(OUT_DIR / "e2_composicio.csv", index=False)
        e2_own.to_csv(OUT_DIR / "e2_pressupost_propi.csv", index=False)
        e2_ci.to_csv(OUT_DIR / "e2_ic.csv", index=False)
        e2_global.to_csv(OUT_DIR / "e2_pressupost_global.csv", index=False)
    mo.md(f"Sortides desades a `{OUT_DIR}`." if WRITE_OUTPUT else "Sense `-- --write 1`: no es desa res.")
    return


if __name__ == "__main__":
    app.run()
