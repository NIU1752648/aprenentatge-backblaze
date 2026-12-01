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
    import pyarrow.parquet as pq
    from scipy.special import expit
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score

    return (
        IsotonicRegression,
        Path,
        average_precision_score,
        expit,
        mo,
        np,
        pd,
        plt,
        pq,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 07 · Calibratge de les probabilitats al test

    Al test separat en el temps (`scripts/test_eval.py`: 17 dimecres del 7-1-2026 al 29-4-2026,
    etiquetes fins al 30-6-2026) el rànquing és bo, però les probabilitats són massa altes: el
    gradient boosting (GB) preveu 1,78 / 1,37 / 1,25 vegades les fallades observades a 7 / 30 /
    60 dies, i la logística encara més. A la validació creuada (desenvolupament, etiquetes fins al
    16-11-2025) el calibratge era ≈ 1. El nivell importa per a la **probabilitat acumulada** i per
    a les **corbes de Kaplan-Meier** (supervivència prevista contra observada).

    El notebook:

    1. **Diagnostica** el descalibratge: diagrames de fiabilitat dev (fora de fold) contra test,
       ràtio per data i per segments, i un Platt de diagnòstic (pendent i intercept sobre el logit)
       per veure si és un desplaçament uniforme o depèn del nivell de risc.
    2. **Compara calibradors**, sense avaluar mai a les dates amb què s'ajusten:
       - ajustats a les prediccions fora de fold del desenvolupament (Platt, isotònica);
       - **recalibratge temporal**: ajustats a gener–febrer de 2026 (8 dates) i avaluats de març a
         abril (9 dates), com si el model s'actualitzés amb dades recents (només intercept, Platt,
         isotònica);
       - per a b1, es calibra cada franja `h_k` i es refà l'acumulada $1 - \prod_k (1 - h_k)$.
    3. Mesura ràtio, log loss, Brier, ECE en escala log i el rànquing (recall@1 %, PR-AUC), amb
       IC 95 % per **bootstrap per disc** de la millora respecte de no calibrar.
    4. Dona una **recomanació** i, opcionalment (`-- --write 1`), desa les probabilitats calibrades
       a `out/test/test_pred_calibrated.parquet` (no es versiona).

    Només llegeix `out/cv/oof_*.parquet`, `out/test/test_pred_*.parquet` i `data/drives.parquet`
    (model de disc). Execució: uns 20 minuts i 3–4 GB de memòria.
    """)
    return


@app.cell
def _(Path, mo, np):
    BASE = Path(mo.cli_args().get("data") or mo.notebook_dir().parent / "dataset" / "backblaze")
    CV_DIR = BASE / "out" / "cv"
    TEST_DIR = BASE / "out" / "test"
    WRITE_OUTPUT = str(mo.cli_args().get("write", "0")) not in ("0", "", "false", "False")

    MODELS = ["gb", "lr"]
    HORIZONS = [7, 30, 60]
    BANDS = [(0, 7), (7, 30), (30, 60)]
    MODEL_LABEL = {"gb": "Gradient boosting", "lr": "Logística"}
    SCORERS = [("gb", "a"), ("lr", "a"), ("gb", "b1"), ("lr", "b1")]

    # Temporal recalibration: fit on Jan-Feb 2026, evaluate on Mar-Apr 2026
    FIT_END = np.datetime64("2026-02-25")
    EVAL_START = np.datetime64("2026-03-04")
    # Reverse direction (fit Mar 11 - Apr 29, evaluate Jan-Feb). Mar 11 > Jan 7 + 60 days, so the
    # label windows of the Kaplan-Meier date never share a failure with the fit rows.
    REV_FIT_START = np.datetime64("2026-03-11")
    KM_DATE = np.datetime64("2026-01-07")
    N_BOOT = int(mo.cli_args().get("n-boot") or 1000)
    BUDGET = 0.01
    EPS = 1e-7
    return (
        BANDS,
        BASE,
        BUDGET,
        CV_DIR,
        EPS,
        EVAL_START,
        FIT_END,
        HORIZONS,
        KM_DATE,
        MODELS,
        MODEL_LABEL,
        N_BOOT,
        REV_FIT_START,
        SCORERS,
        TEST_DIR,
        WRITE_OUTPUT,
    )


@app.cell
def _(plt):
    # Same palette and rcParams as notebooks 02 and 05: GB blue, logistic aqua, development in
    # neutral grey, accent orange for the calibrated curves.
    COLOR = {"gb": "#2a78d6", "lr": "#1baf7a", "accent": "#eb6834"}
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
    return COLOR, INK2, MUTED


@app.cell
def _(BANDS, BASE, HORIZONS, MODELS, np, pd, pq):
    def _col(table, name):
        return table.column(name).to_numpy().astype(np.float32)

    def load_predictions(prefix, extra=()):
        """Labels, row keys and probabilities of the four prediction files of one period.
        All files of a period have the same rows in the same order (checked on the dates; the
        serial order was checked once by hand). Formulation b1 keeps only the band probabilities:
        the cumulative curve is recomputed from them, as for the calibrated bands."""
        _ycols = [f"y_{t}" for t in HORIZONS]
        _bcols = [f"b_{a}_{b}" for a, b in BANDS]
        _hcols = [f"h_{a}_{b}" for a, b in BANDS]
        _pcols = [f"p_{t}" for t in HORIZONS]
        _base = pq.read_table(f"{prefix}_gb_a.parquet",
                              columns=["date", "serial_number", *extra, *_ycols])
        _ser = _base.column("serial_number").combine_chunks().dictionary_encode()
        _date = _base.column("date").to_numpy().astype("datetime64[D]")
        ds = {"date": _date, "drive": _ser.indices.to_numpy().astype(np.int32),
              "serials": np.asarray(_ser.dictionary.to_pylist(), dtype=object),
              "y": {t: _col(_base, f"y_{t}") for t in HORIZONS}, "p": {}}
        for _e in extra:
            ds[_e] = _base.column(_e).to_numpy()
        del _base, _ser
        _b1 = pq.read_table(f"{prefix}_gb_b1.parquet", columns=["date", *_bcols])
        assert (_b1.column("date").to_numpy().astype("datetime64[D]") == _date).all()
        ds["band"] = {k: _col(_b1, c) for k, c in enumerate(_bcols)}
        for _m in MODELS:
            _ta = pq.read_table(f"{prefix}_{_m}_a.parquet", columns=["date", *_pcols])
            _tb = pq.read_table(f"{prefix}_{_m}_b1.parquet", columns=["date", *_hcols])
            assert (_ta.column("date").to_numpy().astype("datetime64[D]") == _date).all()
            assert (_tb.column("date").to_numpy().astype("datetime64[D]") == _date).all()
            ds["p"][(_m, "a")] = {t: _col(_ta, f"p_{t}") for t in HORIZONS}
            ds["p"][(_m, "b1")] = {k: _col(_tb, c) for k, c in enumerate(_hcols)}
        ds["dates"] = np.unique(_date)
        ds["date_idx"] = np.searchsorted(ds["dates"], _date).astype(np.int16)
        return ds

    test = load_predictions(str(BASE / "out" / "test" / "test_pred"), extra=("new_drive",))
    dev = load_predictions(str(BASE / "out" / "cv" / "oof"))

    # Drive model of every serial (segments), from drives.parquet
    _drives = pq.read_table(BASE / "data" / "drives.parquet", columns=["serial_number", "model"])
    _model_of = pd.Series(_drives.column("model").to_pandas().astype(str).to_numpy(),
                          index=_drives.column("serial_number").to_pandas())
    for _ds in (test, dev):
        _ds["drive_model"] = _model_of.reindex(_ds["serials"]).fillna("?").to_numpy()
    del _drives, _model_of
    return dev, test


@app.cell
def _(BUDGET, EPS, IsotonicRegression, average_precision_score, expit, np):
    def logit(p):
        p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
        return np.log(p) - np.log1p(-p)

    def fit_shift(z, y):
        """Intercept-only recalibration: a with sum expit(z + a) = sum y (Newton)."""
        a = 0.0
        for _ in range(50):
            s = expit(z + a)
            step = (s.sum() - y.sum()) / max((s * (1 - s)).sum(), 1e-12)
            a -= step
            if abs(step) < 1e-10:
                break
        return np.array([a, 1.0])

    def fit_platt(z, y):
        """Platt scaling on the logit: expit(a + b z), maximum likelihood by Newton."""
        w = np.array([0.0, 1.0])
        for _ in range(100):
            s = expit(w[0] + w[1] * z)
            g = np.array([(s - y).sum(), ((s - y) * z).sum()])
            v = s * (1 - s)
            h = np.array([[v.sum(), (v * z).sum()], [(v * z).sum(), (v * z * z).sum()]])
            step = np.linalg.solve(h, g)
            w = w - step
            if np.abs(step).max() < 1e-10:
                break
        return w

    def fit_isotonic(z, y):
        """Isotonic regression of y on the logit. Rows are pooled on a 0.001 logit grid first
        (millions of rows -> a few thousand weighted points; same fit up to the grid)."""
        key, inv = np.unique(np.round(z, 3), return_inverse=True)
        n = np.bincount(inv)
        k = np.bincount(inv, weights=y)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(key, k / n, sample_weight=n)
        return iso

    def fit_calibrator(kind, p, y):
        """Returns a function p -> calibrated p for kind in shift / platt / iso."""
        z = logit(p)
        y = np.asarray(y, np.float64)
        if kind == "iso":
            iso = fit_isotonic(z, y)
            # The lowest block can be 0: floor at EPS so the log loss stays finite
            return (lambda q: np.clip(iso.predict(logit(q)), EPS, 1 - EPS)), None
        w = fit_shift(z, y) if kind == "shift" else fit_platt(z, y)
        return (lambda q: expit(w[0] + w[1] * logit(q))), w

    def cum_from_bands(hs):
        """Cumulative probability 1 - prod(1 - h_k) of a list of band probabilities."""
        surv = np.ones_like(np.asarray(hs[0], np.float64))
        for h in hs:
            surv = surv * (1 - np.asarray(h, np.float64))
        return 1 - surv

    def recall_at_budget(y, score, group, k=BUDGET):
        """recall with the top round(k * n) rows of each date (same rule and tie credit as
        cv_models.budget_metrics: exact expected value under random tie-breaking)."""
        y = np.asarray(y, np.float64)
        score = np.asarray(score, np.float64)
        order = np.lexsort((-score, group))
        g, s, yy = np.asarray(group)[order], score[order], y[order]
        bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        tp = 0.0
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            ss = -s[lo:hi]
            cum = np.r_[0.0, np.cumsum(yy[lo:hi])]
            m = max(1, int(np.floor(k * (hi - lo) + 0.5)))
            thr = ss[m - 1]
            above = int(np.searchsorted(ss, thr, side="left"))
            tied_end = int(np.searchsorted(ss, thr, side="right"))
            tp += cum[above] + (cum[tied_end] - cum[above]) * (m - above) / (tied_end - above)
        return tp / y.sum()

    def mass_bins(p, y, n_bins):
        """Bins of consecutive rows (sorted by p) with the same predicted number of failures.
        Returns predicted and observed failures, rows and mean p per bin."""
        p = np.asarray(p, np.float64)
        y = np.asarray(y, np.float64)
        order = np.argsort(p, kind="stable")
        cp = np.cumsum(p[order])
        cuts = np.searchsorted(cp, cp[-1] * np.arange(1, n_bins) / n_bins)
        b = np.zeros(len(p), np.int32)
        b[order] = np.searchsorted(cuts, np.arange(len(p)), side="right")
        pred = np.bincount(b, weights=p, minlength=n_bins)
        obs = np.bincount(b, weights=y, minlength=n_bins)
        n = np.bincount(b, minlength=n_bins)
        return {"pred": pred, "obs": obs, "n": n, "mean_p": pred / np.maximum(n, 1)}

    def ece_log(p, y, n_bins=10):
        """ECE on a log scale: mean over 10 equal-predicted-mass bins of |log2(predicted /
        observed failures)| (0.5 added to both counts). 2**ECE = typical multiplicative error."""
        mb = mass_bins(p, y, n_bins)
        return float(np.mean(np.abs(np.log2((mb["pred"] + 0.5) / (mb["obs"] + 0.5)))))

    def row_losses(p, y):
        p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
        y = np.asarray(y, np.float64)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p)), (p - y) ** 2

    def calib_metrics(p, y, group, ranking=True):
        """Calibration metrics; with ranking=True also recall@1 %, PR-AUC and distinct values."""
        ll, br = row_losses(p, y)
        out = {"ràtio": float(np.sum(p) / np.sum(y)), "log loss ×10³": 1e3 * ll.mean(),
               "Brier ×10⁴": 1e4 * br.mean(), "ECE log₂": ece_log(p, y)}
        if ranking:
            out.update({"recall@1 %": recall_at_budget(y, p, group),
                        "PR-AUC": average_precision_score(y, p),
                        "valors diferents": int(len(np.unique(np.asarray(p, np.float32))))})
        return out

    return (
        calib_metrics,
        cum_from_bands,
        fit_calibrator,
        fit_platt,
        logit,
        mass_bins,
        row_losses,
    )


@app.cell
def _(BANDS, HORIZONS, cum_from_bands):
    def scores(ds, model, form, t):
        """Probability of failure within t days: p_t (a) or the band cumulative curve (b1)."""
        if form == "a":
            return ds["p"][(model, "a")][t]
        return cum_from_bands([ds["p"][(model, "b1")][k]
                               for k, (_a, b) in enumerate(BANDS) if b <= t])

    assert [b for _a, b in BANDS] == HORIZONS
    return (scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Diagnòstic

    **Resum.** Ràtio = probabilitat mitjana prevista / taxa observada. Dev = prediccions fora de
    fold de la CV (cada fold amb el seu model, 2/3 dels discs); test = el model refet amb tot el
    desenvolupament. Per a b1, `cum_t` es refà a partir de les franges. El **Platt de diagnòstic**
    ajusta $\text{logit}\,P(y=1) = a + b\cdot\text{logit}(p)$ a totes les files del període
    (només per descriure, no s'avalua): $b \approx 1$ vol dir desplaçament uniforme del logit (un
    canvi de taxa de base) i $b < 1$, que les probabilitats altes estan més exagerades que les
    baixes. Amb $b = 1$, la ràtio equival a $a \approx -\log(\text{ràtio})$.
    """)
    return


@app.cell
def _(
    EVAL_START,
    FIT_END,
    HORIZONS,
    MODEL_LABEL,
    SCORERS,
    dev,
    fit_platt,
    logit,
    mo,
    np,
    pd,
    scores,
    test,
):
    _rows = []
    for _m, _f in SCORERS:
        for _t in HORIZONS:
            _r = {"model": MODEL_LABEL[_m], "formulació": _f, "horitzó": _t}
            for _name, _ds in (("dev", dev), ("test", test)):
                _y = _ds["y"][_t]
                _ok = ~np.isnan(_y)
                _p = scores(_ds, _m, _f, _t)[_ok]
                _yy = _y[_ok].astype(np.float64)
                _r[f"ràtio {_name}"] = _p.sum() / _yy.sum()
                _w = fit_platt(logit(_p), _yy)
                _r[f"a {_name}"], _r[f"b {_name}"] = _w
                if _name == "test":
                    _d = _ds["date"][_ok]
                    _r["ràtio test gen–feb"] = _p[_d <= FIT_END].sum() / _yy[_d <= FIT_END].sum()
                    _r["ràtio test mar–abr"] = (_p[_d >= EVAL_START].sum()
                                                / _yy[_d >= EVAL_START].sum())
            _rows.append(_r)
    diag_summary = pd.DataFrame(_rows)
    mo.ui.table(diag_summary.round(3), selection=None, page_size=12)
    return (diag_summary,)


@app.cell(hide_code=True)
def _(diag_summary, mo):
    _g = diag_summary[(diag_summary.model == "Gradient boosting")]
    _ga = _g[_g["formulació"] == "a"].set_index("horitzó")
    mo.md(f"""
    Lectura: el GB (a) passa d'una ràtio dev de
    {_ga.loc[7, 'ràtio dev']:.2f} / {_ga.loc[30, 'ràtio dev']:.2f} / {_ga.loc[60, 'ràtio dev']:.2f}
    a {_ga.loc[7, 'ràtio test']:.2f} / {_ga.loc[30, 'ràtio test']:.2f} /
    {_ga.loc[60, 'ràtio test']:.2f} al test (7 / 30 / 60 dies). El pendent de diagnòstic al test
    és {_ga.loc[7, 'b test']:.2f} / {_ga.loc[30, 'b test']:.2f} / {_ga.loc[60, 'b test']:.2f}
    (dev: {_ga.loc[7, 'b dev']:.2f} / {_ga.loc[30, 'b dev']:.2f} / {_ga.loc[60, 'b dev']:.2f}).
    L'excés **no és constant dins del test**: {_ga.loc[7, 'ràtio test gen–feb']:.2f} /
    {_ga.loc[30, 'ràtio test gen–feb']:.2f} / {_ga.loc[60, 'ràtio test gen–feb']:.2f} a
    gener–febrer i {_ga.loc[7, 'ràtio test mar–abr']:.2f} / {_ga.loc[30, 'ràtio test mar–abr']:.2f}
    / {_ga.loc[60, 'ràtio test mar–abr']:.2f} a març–abril. Al desenvolupament el model ja
    preveia un 5–15 % de més, amb un pendent lleugerament inferior a 1 (≈ 0,95).
    """)
    return


@app.cell
def _(COLOR, HORIZONS, MODEL_LABEL, MUTED, SCORERS, dev, mass_bins, np, plt, scores, test):
    def _reliability_panel(ax, p, y, color, label, marker):
        _mb = mass_bins(p, y, 12)
        _obs = _mb["obs"] / _mb["n"]
        _err = 1.96 * np.sqrt(np.maximum(_mb["obs"], 1)) / _mb["n"]
        ax.errorbar(_mb["mean_p"], _obs, yerr=_err, color=color, marker=marker, ms=5,
                    lw=1.6, elinewidth=1, capsize=0, label=label)

    fig_reliability, _axes = plt.subplots(len(SCORERS), 3, figsize=(11, 3.1 * len(SCORERS)))
    for _i, (_m, _f) in enumerate(SCORERS):
        for _j, _t in enumerate(HORIZONS):
            _ax = _axes[_i, _j]
            for _ds, _c, _lab, _mk in ((dev, MUTED, "dev (fora de fold)", "o"),
                                       (test, COLOR[_m], "test", "s")):
                _ok = ~np.isnan(_ds["y"][_t])
                _reliability_panel(_ax, scores(_ds, _m, _f, _t)[_ok], _ds["y"][_t][_ok],
                                   _c, _lab, _mk)
            _ax.set_xscale("log")
            _ax.set_yscale("log")
            _lo, _hi = 1e-5, 0.5
            _ax.plot([_lo, _hi], [_lo, _hi], color="#b5b4af", lw=1, ls="--", zorder=0)
            _ax.set_xlim(_lo, _hi)
            _ax.set_ylim(_lo, _hi)
            _ax.set_title(f"{MODEL_LABEL[_m]} · {_f} · {_t} dies", fontsize=10)
            if _i == len(SCORERS) - 1:
                _ax.set_xlabel("probabilitat prevista (mitjana del grup)")
            if _j == 0:
                _ax.set_ylabel("taxa observada")
            if _i == 0 and _j == 0:
                _ax.legend(loc="upper left")
    fig_reliability.suptitle("Diagrames de fiabilitat: 12 grups amb el mateix nombre de "
                             "fallades previstes (IC 95 % de Poisson)", x=0.01, ha="left",
                             fontsize=11, fontweight="bold")
    fig_reliability.tight_layout()
    fig_reliability
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Als diagrames de fiabilitat, els punts de dev queden gairebé sobre la diagonal i els del test,
    per sota a tots els nivells de risc. A 30 i 60 dies el desplaçament del GB és gairebé
    paral·lel (pendent de diagnòstic 0,91 i 0,95: sobretot un canvi de taxa de base); a 7 dies el
    pendent baixa a 0,81, és a dir, els riscos alts estan més exagerats que els baixos. La
    logística té el pendent més baix (0,66 a 7 dies).

    **Ràtio i taxes per data.** Si fos un problema d'unes dates concretes, la ràtio oscil·laria al
    voltant d'1; si és deriva, la ràtio ja tendiria a créixer al final del desenvolupament.
    """)
    return


@app.cell
def _(COLOR, HORIZONS, MODELS, MODEL_LABEL, dev, np, pd, plt, scores, test):
    _rows = []
    for _name, _ds in (("dev", dev), ("test", test)):
        for _m in MODELS:
            for _f in ("a", "b1"):
                for _t in HORIZONS:
                    _y = _ds["y"][_t]
                    _ok = ~np.isnan(_y)
                    _di = _ds["date_idx"][_ok]
                    _pp = np.bincount(_di, weights=scores(_ds, _m, _f, _t)[_ok],
                                      minlength=len(_ds["dates"]))
                    _yy = np.bincount(_di, weights=_y[_ok], minlength=len(_ds["dates"]))
                    _nn = np.bincount(_di, minlength=len(_ds["dates"]))
                    for _k, _d in enumerate(_ds["dates"]):
                        if _yy[_k] > 0:
                            _rows.append({"període": _name, "model": _m, "formulació": _f,
                                          "horitzó": _t, "date": _d, "files": _nn[_k],
                                          "previstes": _pp[_k], "observades": _yy[_k],
                                          "ràtio": _pp[_k] / _yy[_k]})
    ratio_by_date = pd.DataFrame(_rows)

    fig_by_date, _axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for _ax, _t in zip(_axes, HORIZONS):
        for _m in MODELS:
            for _per, _mk, _fill in (("dev", "o", "none"), ("test", "o", None)):
                _s = ratio_by_date[(ratio_by_date["període"] == _per) & (ratio_by_date.model == _m)
                                   & (ratio_by_date["formulació"] == "a")
                                   & (ratio_by_date["horitzó"] == _t)]
                _ax.plot(_s.date, _s["ràtio"], color=COLOR[_m], marker=_mk, ms=4, lw=1.4,
                         mfc=_fill if _fill else COLOR[_m],
                         label=f"{MODEL_LABEL[_m]} · {_per}")
        _ax.axhline(1, color="#b5b4af", lw=1, ls="--", zorder=0)
        _ax.set_yscale("log")
        _ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3])
        _ax.set_yticklabels(["0,5", "0,7", "1", "1,5", "2", "3"])
        _ax.set_title(f"{_t} dies (formulació a)", fontsize=10)
        _ax.tick_params(axis="x", rotation=45)
    _axes[0].set_ylabel("previstes / observades")
    _axes[0].legend(loc="upper left", fontsize=8)
    fig_by_date.suptitle("Ràtio de calibratge per data de referència (buit = dev fora de fold)",
                         x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig_by_date.tight_layout()
    fig_by_date
    return (ratio_by_date,)


@app.cell
def _(COLOR, HORIZONS, MUTED, plt, ratio_by_date):
    # Observed vs predicted failure rate per date (GB, a): which side moves?
    fig_rates, _axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for _ax, _t in zip(_axes, HORIZONS):
        _s = ratio_by_date[(ratio_by_date.model == "gb") & (ratio_by_date["formulació"] == "a")
                           & (ratio_by_date["horitzó"] == _t)]
        for _per in ("dev", "test"):
            _g = _s[_s["període"] == _per]
            _ax.plot(_g.date, 1e4 * _g.observades / _g.files, color=MUTED, marker="o", ms=3.5,
                     lw=1.2, label="observada" if _per == "dev" else None)
            _ax.plot(_g.date, 1e4 * _g.previstes / _g.files, color=COLOR["gb"], marker="s",
                     ms=3.5, lw=1.2, label="prevista (GB)" if _per == "dev" else None)
        _ax.set_title(f"{_t} dies", fontsize=10)
        _ax.set_ylim(bottom=0)
        _ax.tick_params(axis="x", rotation=45)
    _axes[0].set_ylabel("fallades per 10.000 discs")
    _axes[0].legend(loc="upper left", fontsize=8)
    fig_rates.suptitle("Taxa observada i prevista per data (GB, a); el forat és el període de "
                       "separació", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig_rates.tight_layout()
    fig_rates
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Les dues taxes es mouen. La **prevista** puja de manera contínua (a 7 dies, d'unes 3,3 per
    10.000 al desenvolupament a 3,8 al gener i 5,5–6 a l'abril: la població envelleix i hi ha
    més discs amb comptadors d'error). La **observada** cau a gener–març de 2026 (≈ 1,6–3 per
    10.000 a 7 dies, per sota del desenvolupament) i a l'abril puja fins a 4–5, on el model torna
    a quedar gairebé calibrat (ràtio 1,05–1,3 a 7 dies i ≈ 1,05 a 30 dies). Al desenvolupament la
    ràtio no tenia tendència (≈ +1 % per mes, taula següent): la deriva comença després del tall.
    És un canvi de nivell que **varia dins del mateix test**, no un desplaçament fix. Amb unes
    100 fallades per data a 7 dies, la ràtio d'una sola data té un soroll de ±20 %.
    """)
    return


@app.cell
def _(mo, np, pd, ratio_by_date):
    # Linear trend of log(ratio) over the development dates (GB, a): drift already before test?
    _rows = []
    for (_m, _f, _t), _g in ratio_by_date[ratio_by_date["període"] == "dev"].groupby(
            ["model", "formulació", "horitzó"]):
        _x = (_g.date - _g.date.min()).dt.days.to_numpy() / 30.4
        _b = np.polyfit(_x, np.log(_g["ràtio"].to_numpy()), 1, w=np.sqrt(_g.observades))[0]
        _last = _g.tail(8)
        _tg = ratio_by_date[(ratio_by_date["període"] == "test") & (ratio_by_date.model == _m)
                            & (ratio_by_date["formulació"] == _f)
                            & (ratio_by_date["horitzó"] == _t)]
        _rows.append({"model": _m, "formulació": _f, "horitzó": _t,
                      "tendència dev (% per mes)": 100 * (np.exp(_b) - 1),
                      "ràtio 8 últimes dates dev": _last.previstes.sum() / _last.observades.sum(),
                      "ràtio test (mín.–màx. per data)":
                          f"{_tg['ràtio'].min():.2f}–{_tg['ràtio'].max():.2f}"})
    trend_table = pd.DataFrame(_rows)
    mo.ui.table(trend_table.round(3), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Segments.** Ràtio dev i test per als discs nous (no presents al desenvolupament; només al
    test), els discs ja vistos, i els 8 models de disc amb més discs al test. Si tots els segments
    es desplacen igual, una correcció global n'hi ha prou; si un segment concentra l'excés, cal
    una variable o una correcció per segment.
    """)
    return


@app.cell
def _(HORIZONS, mo, np, pd, scores, test, dev):
    _top = pd.Series(test["drive_model"][np.unique(test["drive"])]).value_counts().index[:8]

    def _segments(ds, is_test):
        dm = ds["drive_model"][ds["drive"]]
        seg = {"tots": np.ones(len(dm), bool)}
        if is_test:
            seg["discs nous"] = ds["new_drive"].astype(bool)
            seg["discs vistos al dev"] = ~ds["new_drive"].astype(bool)
        for _mm in _top:
            seg[_mm] = dm == _mm
        seg["altres models"] = ~np.isin(dm, _top)
        return seg

    _rows = []
    _seg_test, _seg_dev = _segments(test, True), _segments(dev, False)
    for _sname in _seg_test:
        for _f in ("a", "b1"):
            for _t in HORIZONS:
                _r = {"segment": _sname, "formulació": _f, "horitzó": _t}
                for _per, _ds, _seg in (("dev", dev, _seg_dev), ("test", test, _seg_test)):
                    if _sname not in _seg:
                        _r[f"ràtio {_per}"] = np.nan
                        continue
                    _ok = _seg[_sname] & ~np.isnan(_ds["y"][_t])
                    _yy = _ds["y"][_t][_ok].sum()
                    _r[f"ràtio {_per}"] = scores(_ds, "gb", _f, _t)[_ok].sum() / _yy if _yy else np.nan
                    _r[f"fallades {_per}"] = int(_yy)
                _r["test / dev"] = _r["ràtio test"] / _r["ràtio dev"]
                _rows.append(_r)
    segment_table = pd.DataFrame(_rows)
    mo.vstack([mo.md("Gradient boosting, formulació a i b1:"),
               mo.ui.table(segment_table.round(3), selection=None, page_size=12)])
    return (segment_table,)


@app.cell
def _(COLOR, HORIZONS, INK2, MUTED, plt, segment_table):
    _s = segment_table[segment_table["formulació"] == "a"]
    _names = list(dict.fromkeys(_s.segment))
    fig_segments, _axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for _ax, _t in zip(_axes, HORIZONS):
        _g = _s[_s["horitzó"] == _t].set_index("segment").reindex(_names)
        _yy = range(len(_names))
        _ax.hlines(_yy, _g["ràtio dev"], _g["ràtio test"], color="#d0cfca", lw=2)
        _ax.plot(_g["ràtio dev"], _yy, "o", color=MUTED, mfc="none", label="dev")
        _ax.plot(_g["ràtio test"], _yy, "o", color=COLOR["gb"], label="test")
        _ax.axvline(1, color="#b5b4af", lw=1, ls="--", zorder=0)
        _ax.set_xscale("log")
        _ax.set_xticks([0.5, 1, 2, 4])
        _ax.set_xticklabels(["0,5", "1", "2", "4"])
        _ax.set_title(f"{_t} dies", fontsize=10)
        _ax.set_xlabel("previstes / observades")
    _axes[0].set_yticks(range(len(_names)))
    _axes[0].set_yticklabels(_names, color=INK2)
    _axes[0].invert_yaxis()
    _axes[0].legend(loc="lower right")
    fig_segments.suptitle("Ràtio per segment, gradient boosting (a)", x=0.01, ha="left",
                          fontsize=11, fontweight="bold")
    fig_segments.tight_layout()
    fig_segments
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    L'excés és de tots els models de disc freqüents (test / dev entre 1,0 i 1,7 a 7 dies i entre
    1,06 i 1,7 a 30 dies) i dels discs nous i vistos per igual (nous: 1,39 / 1,28 / 1,49; vistos:
    1,79 / 1,37 / 1,25). Els models amb menys excés (HGST HUH721212ALE604, ST12000NM0008) són
    dels més vells i estables. Cap segment ho explica: la correcció, si n'hi ha, ha de ser
    global.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Comparació de calibradors

    Tots els mètodes s'avaluen a les **9 dates de març–abril de 2026** (files amb etiqueta
    coneguda), que no s'han fet servir per ajustar cap calibrador:

    | Mètode | Ajust | Paràmetres |
    | --- | --- | --- |
    | `cap` | — | probabilitats de `test_eval.py` |
    | `dev_platt` | fora de fold del desenvolupament (40 dates) | $a + b\,\text{logit}(p)$ |
    | `dev_iso` | fora de fold del desenvolupament | isotònica sobre el logit |
    | `tmp_int` | test gener–febrer (8 dates) | només $a$ (correcció de taxa de base) |
    | `tmp_platt` | test gener–febrer | $a + b\,\text{logit}(p)$ |
    | `tmp_iso` | test gener–febrer | isotònica |
    | `tmp_int_estricte` | dates de gener–febrer amb l'etiqueta ja tancada el 4-3-2026 ($L + t \le$ 4-3) | només $a$ |

    `tmp_*` simula que el 4-3-2026 s'actualitza el calibratge amb les dades recents. Atenció:
    per a 30 i 60 dies, les etiquetes de les dates de febrer acaben dins de març–abril, així que
    en un desplegament real no estarien disponibles el 4 de març. `tmp_int_estricte` és la versió
    que sí es podria fer aquell dia: a 7 dies usa les 8 dates, a 30 dies només les 4 de gener (amb
    les festes) i a 60 dies no és possible (cap data de test té l'etiqueta tancada).

    Per a b1 cada franja es calibra amb la seva etiqueta (`b_k`, files en risc a l'inici de la
    franja) i l'acumulada es refà amb $1 - \prod_k (1 - h_k^{cal})$; es comprova que no baixa.
    Les columnes de rànquing (recall@1 %, PR-AUC) haurien de ser iguals que `cap` per als mètodes
    monòtons; la isotònica crea empats (columna `valors diferents`) i a b1 qualsevol calibratge
    per franja pot canviar l'ordre de l'acumulada.
    """)
    return


@app.cell
def _(
    BANDS,
    EVAL_START,
    FIT_END,
    HORIZONS,
    MODELS,
    calib_metrics,
    cum_from_bands,
    dev,
    fit_calibrator,
    np,
    pd,
    row_losses,
    test,
):
    METHODS = [("cap", None, None), ("dev_platt", "dev", "platt"), ("dev_iso", "dev", "iso"),
               ("tmp_int", "tmp", "shift"), ("tmp_platt", "tmp", "platt"),
               ("tmp_iso", "tmp", "iso"), ("tmp_int_estricte", "strict", "shift")]

    def fit_rows(src, label, end_day, fit_lo=None, fit_hi=FIT_END, deploy=EVAL_START):
        """Rows used to fit a calibrator for a target whose label window ends at L + end_day."""
        if src == "dev":
            return np.flatnonzero(~np.isnan(dev[label[0]][label[1]]))
        y = test[label[0]][label[1]]
        d = test["date"]
        ok = ~np.isnan(y) & (d <= fit_hi)
        if fit_lo is not None:
            ok &= d >= fit_lo
        if src == "strict":
            ok &= d + np.timedelta64(end_day, "D") <= deploy
        return np.flatnonzero(ok)

    calibrator_cache = {}

    def get_calibrators(model, form, src, kind, **kw):
        """One calibrator per horizon (a) or per band (b1). None if a fit set is empty.
        Cached: the same fit is reused by the later cells."""
        key = (model, form, src, kind, tuple(sorted(kw.items())))
        if key not in calibrator_cache:
            calibrator_cache[key] = fit_calibrator_set(model, form, src, kind, **kw)
        return calibrator_cache[key]

    def fit_calibrator_set(model, form, src, kind, **kw):
        cals = {}
        units = HORIZONS if form == "a" else range(len(BANDS))
        for u in units:
            label = ("y", u) if form == "a" else ("band", u)
            end_day = u if form == "a" else BANDS[u][1]
            rows = fit_rows(src, label, end_day, **kw)
            if len(rows) == 0:
                cals[u] = None
                continue
            ds = dev if src == "dev" else test
            cals[u] = fit_calibrator(kind, ds["p"][(model, form)][u][rows],
                                     ds[label[0]][label[1]][rows])
        return cals

    def calibrated_scores(model, form, t, rows, cals):
        """Calibrated P(fail within t) on test rows; None if a needed calibrator is missing."""
        if form == "a":
            p = test["p"][(model, "a")][t][rows]
            if cals is None:
                return p.astype(np.float64)
            return None if cals[t] is None else cals[t][0](p)
        hs = []
        for k, (_a, b) in enumerate(BANDS):
            if b > t:
                continue
            h = test["p"][(model, "b1")][k][rows]
            if cals is not None:
                if cals[k] is None:
                    return None
                h = cals[k][0](h)
            hs.append(h)
        return cum_from_bands(hs)

    _eval_block = test["date"] >= EVAL_START
    _ev_drives, _ev_pos = np.unique(test["drive"][_eval_block], return_inverse=True)
    _drive_pos = np.full(len(test["serials"]), -1, np.int64)
    _drive_pos[_ev_drives] = np.arange(len(_ev_drives))
    n_eval_drives = len(_ev_drives)

    _rows, _params = [], []
    drive_sums = {}   # per-drive sums on the evaluation rows, for the drive bootstrap
    for _t in HORIZONS:
        _er = np.flatnonzero(_eval_block & ~np.isnan(test["y"][_t]))
        _dp = _drive_pos[test["drive"][_er]]
        drive_sums[("n", _t)] = np.bincount(_dp, minlength=n_eval_drives).astype(np.float32)
        drive_sums[("y", _t)] = np.bincount(_dp, weights=test["y"][_t][_er],
                                            minlength=n_eval_drives).astype(np.float32)
    monotone_check = []
    for _m in MODELS:
        for _f in ("a", "b1"):
            _cals = {_name: (None if _src is None else get_calibrators(_m, _f, _src, _kind))
                     for _name, _src, _kind in METHODS}
            for _name, _c in _cals.items():
                if _c is None:
                    continue
                for _u, _cv in _c.items():
                    if _cv is not None and _cv[1] is not None:
                        _params.append({"model": _m, "formulació": _f, "mètode": _name,
                                        "unitat": _u if _f == "a" else "h_%d_%d" % BANDS[_u],
                                        "a": _cv[1][0], "b": _cv[1][1]})
            for _t in HORIZONS:
                _er = np.flatnonzero(_eval_block & ~np.isnan(test["y"][_t]))
                _y = test["y"][_t][_er].astype(np.float64)
                _grp = test["date_idx"][_er]
                _dp = _drive_pos[test["drive"][_er]]
                for _name, _src, _kind in METHODS:
                    _q = calibrated_scores(_m, _f, _t, _er, _cals[_name])
                    if _q is None:
                        continue
                    _met = calib_metrics(_q, _y, _grp)
                    _rows.append({"model": _m, "formulació": _f, "horitzó": _t, "mètode": _name,
                                  **_met})
                    _ll, _br = row_losses(_q, _y)
                    drive_sums[(_m, _f, _t, _name, "ll")] = np.bincount(
                        _dp, weights=_ll, minlength=n_eval_drives).astype(np.float32)
                    drive_sums[(_m, _f, _t, _name, "br")] = np.bincount(
                        _dp, weights=_br, minlength=n_eval_drives).astype(np.float32)
                    drive_sums[(_m, _f, _t, _name, "p")] = np.bincount(
                        _dp, weights=_q, minlength=n_eval_drives).astype(np.float32)
            # E4 after calibration: share of evaluation rows whose cumulative curve decreases
            _er = np.flatnonzero(_eval_block)
            for _name, _src, _kind in METHODS:
                _qs = [calibrated_scores(_m, _f, _t, _er, _cals[_name]) for _t in HORIZONS]
                if any(_q is None for _q in _qs):
                    continue
                _dec = (_qs[0] > _qs[1] + 1e-12) | (_qs[1] > _qs[2] + 1e-12)
                monotone_check.append({"model": _m, "formulació": _f, "mètode": _name,
                                       "% files amb acumulada que baixa": 100 * _dec.mean()})
    method_results = pd.DataFrame(_rows)
    calibrator_params = pd.DataFrame(_params)
    monotone_check = pd.DataFrame(monotone_check)
    return (
        METHODS,
        calibrated_scores,
        calibrator_params,
        drive_sums,
        get_calibrators,
        method_results,
        monotone_check,
        n_eval_drives,
    )


@app.cell
def _(method_results, mo):
    mo.vstack([
        mo.md("**Mètriques a març–abril de 2026** (avaluació). `ràtio` = previstes / observades; "
              "`ECE log₂` = mitjana de |log₂(previstes / observades)| en 10 grups amb la mateixa "
              "massa prevista ($2^{ECE}$ és l'error multiplicatiu típic)."),
        mo.ui.table(method_results.round(4), selection=None, page_size=21),
    ])
    return


@app.cell
def _(calibrator_params, mo, monotone_check):
    mo.vstack([
        mo.md("**Paràmetres dels calibradors paramètrics** ($a + b\\,\\text{logit}(p)$; per a "
              "`tmp_int`, $b = 1$). Per a la formulació a, `unitat` és l'horitzó; per a b1, la franja."),
        mo.ui.table(calibrator_params.round(3), selection=None, page_size=12),
        mo.md("**Acumulada que baixa** (7 > 30 o 30 > 60) a les files de març–abril: a b1 ha de ser "
              "0 amb qualsevol calibratge per franja; a la formulació a, calibrar cada horitzó per "
              "separat pot afegir o treure creuaments."),
        mo.ui.table(monotone_check.round(3), selection=None, page_size=14),
    ])
    return


@app.cell(hide_code=True)
def _(N_BOOT, mo):
    mo.md(f"""
    **Bootstrap per disc.** {N_BOOT} rèpliques: es remostregen amb reemplaçament els discs que
    tenen alguna fila a març–abril (les files de cada disc pesen tantes vegades com surt el disc),
    i a cada rèplica es calcula la diferència de log loss mitjana i de Brier mitjà entre el mètode
    i `cap`, i la ràtio del mètode. Mateixa rèplica per a tots els mètodes (aparellat). IC 95 % de
    percentils. Una diferència negativa és una millora.
    """)
    return


@app.cell
def _(HORIZONS, METHODS, MODELS, N_BOOT, drive_sums, mo, n_eval_drives, np, pd):
    _keys = list(drive_sums)
    _S = np.stack([drive_sums[_k] for _k in _keys], axis=1)  # drives x columns, float32
    _col = {_k: _i for _i, _k in enumerate(_keys)}
    _rng = np.random.default_rng(0)
    _chunk = 100
    _reps = []
    for _start in range(0, N_BOOT, _chunk):
        _b = min(_chunk, N_BOOT - _start)
        _W = np.stack([np.bincount(_rng.integers(0, n_eval_drives, n_eval_drives),
                                   minlength=n_eval_drives) for _ in range(_b)]).astype(np.float32)
        _reps.append((_W @ _S).astype(np.float64))
    _R = np.concatenate(_reps)   # replicates x columns (weighted sums)
    _full = _S.sum(axis=0, dtype=np.float64)

    def _ci(v):
        return np.percentile(v, [2.5, 97.5])

    _rows = []
    for _m in MODELS:
        for _f in ("a", "b1"):
            for _t in HORIZONS:
                _n, _y = _col[("n", _t)], _col[("y", _t)]
                _l0, _b0 = _col[(_m, _f, _t, "cap", "ll")], _col[(_m, _f, _t, "cap", "br")]
                for _name, _src, _kind in METHODS:
                    if (_m, _f, _t, _name, "ll") not in _col:
                        continue
                    _l, _br, _p = (_col[(_m, _f, _t, _name, _x)] for _x in ("ll", "br", "p"))
                    _dll = (_R[:, _l] - _R[:, _l0]) / _R[:, _n]
                    _dbr = (_R[:, _br] - _R[:, _b0]) / _R[:, _n]
                    _rat = _R[:, _p] / _R[:, _y]
                    _ll0 = _full[_l0] / _full[_n]
                    _rows.append({
                        "model": _m, "formulació": _f, "horitzó": _t, "mètode": _name,
                        "ràtio": _full[_p] / _full[_y],
                        "ràtio IC": "%.2f – %.2f" % tuple(_ci(_rat)),
                        "Δ log loss %": 100 * (_full[_l] - _full[_l0]) / _full[_n] / _ll0,
                        "Δ log loss % IC": "%.1f – %.1f" % tuple(100 * _ci(_dll) / _ll0),
                        "Δ Brier ×10⁶": 1e6 * (_full[_br] - _full[_b0]) / _full[_n],
                        "Δ Brier ×10⁶ IC": "%.2f – %.2f" % tuple(1e6 * _ci(_dbr)),
                        "_dll_lo": 100 * _ci(_dll)[0] / _ll0, "_dll_hi": 100 * _ci(_dll)[1] / _ll0,
                    })
    boot_table = pd.DataFrame(_rows)
    mo.ui.table(boot_table.drop(columns=["_dll_lo", "_dll_hi"]).round(3), selection=None,
                page_size=21)
    return (boot_table,)


@app.cell
def _(COLOR, HORIZONS, INK2, METHODS, MODELS, MODEL_LABEL, boot_table, np, plt):
    _names = [_n for _n, _s, _k in METHODS if _n != "cap"]
    fig_boot, _axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for _i, _f in enumerate(("a", "b1")):
        for _j, _t in enumerate(HORIZONS):
            _ax = _axes[_i, _j]
            for _k, _m in enumerate(MODELS):
                _g = boot_table[(boot_table.model == _m) & (boot_table["formulació"] == _f)
                                & (boot_table["horitzó"] == _t)].set_index("mètode")
                _yy = np.arange(len(_names)) + (_k - 0.5) * 0.3
                _g = _g.reindex(_names)
                _ax.hlines(_yy, _g["_dll_lo"], _g["_dll_hi"], color=COLOR[_m], lw=2)
                _ax.plot(_g["Δ log loss %"], _yy, "o", color=COLOR[_m], ms=5,
                         label=MODEL_LABEL[_m])
            _ax.axvline(0, color="#b5b4af", lw=1, ls="--", zorder=0)
            _ax.set_title(f"{_f} · {_t} dies", fontsize=10)
            if _i == 1:
                _ax.set_xlabel("Δ log loss respecte de no calibrar (%)")
    _axes[0, 0].set_yticks(range(len(_names)))
    _axes[0, 0].set_yticklabels(_names, color=INK2)
    _axes[0, 0].invert_yaxis()
    _axes[0, 0].legend(loc="lower left", fontsize=8)
    fig_boot.suptitle("Millora de log loss a març–abril (IC 95 % bootstrap per disc; < 0 = millor)",
                      x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig_boot.tight_layout()
    fig_boot
    return


@app.cell
def _(
    COLOR,
    EVAL_START,
    HORIZONS,
    MUTED,
    calibrated_scores,
    get_calibrators,
    mass_bins,
    np,
    plt,
    test,
):
    # Reliability on the evaluation block for GB b1: none vs development Platt vs temporal fits
    _show = [("cap", None, None, MUTED, "o"), ("dev_platt", "dev", "platt", "#8c6bd1", "^"),
             ("tmp_int", "tmp", "shift", COLOR["accent"], "s"),
             ("tmp_platt", "tmp", "platt", COLOR["gb"], "D")]
    fig_reliability_cal, _axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for _name, _src, _kind, _c, _mk in _show:
        _cals = None if _src is None else get_calibrators("gb", "b1", _src, _kind)
        for _ax, _t in zip(_axes, HORIZONS):
            _er = np.flatnonzero((test["date"] >= EVAL_START) & ~np.isnan(test["y"][_t]))
            _q = calibrated_scores("gb", "b1", _t, _er, _cals)
            _mb = mass_bins(_q, test["y"][_t][_er], 10)
            _ax.plot(_mb["mean_p"], _mb["obs"] / _mb["n"], marker=_mk, color=_c, ms=5, lw=1.4,
                     label=_name)
    for _ax, _t in zip(_axes, HORIZONS):
        _ax.plot([1e-5, 0.5], [1e-5, 0.5], color="#b5b4af", lw=1, ls="--", zorder=0)
        _ax.set_xscale("log")
        _ax.set_yscale("log")
        _ax.set_xlim(1e-5, 0.5)
        _ax.set_ylim(1e-5, 0.5)
        _ax.set_title(f"GB b1 · {_t} dies", fontsize=10)
        _ax.set_xlabel("probabilitat prevista")
    _axes[0].set_ylabel("taxa observada")
    _axes[0].legend(loc="upper left", fontsize=8)
    fig_reliability_cal.suptitle("Fiabilitat a març–abril després de calibrar (10 grups de massa "
                                 "prevista igual)", x=0.01, ha="left", fontsize=11,
                                 fontweight="bold")
    fig_reliability_cal.tight_layout()
    fig_reliability_cal
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Direcció inversa i data de Kaplan-Meier

    Amb només 8 + 9 dates, una sola partició és poca evidència. Es repeteix el recalibratge
    temporal al revés: s'ajusta amb les dates de l'**11-3 al 29-4** (8 dates) i s'avalua a
    **gener–febrer** (`inv_*`). Per al 7-1-2026 (la data de les corbes de Kaplan-Meier) aquest
    calibrador no fa servir cap fallada de les seves finestres d'etiqueta (7-1 + 60 dies = 8-3 <
    11-3). És una correcció retrospectiva: fa servir dades posteriors a la data calibrada.
    """)
    return


@app.cell
def _(
    FIT_END,
    HORIZONS,
    MODELS,
    REV_FIT_START,
    calib_metrics,
    calibrated_scores,
    get_calibrators,
    mo,
    np,
    pd,
    test,
):
    _variants = [("cap", None, None), ("dev_platt", "dev", "platt"),
                 ("inv_int", "tmp", "shift"), ("inv_platt", "tmp", "platt"),
                 ("inv_iso", "tmp", "iso")]
    _rev_kw = {"fit_lo": REV_FIT_START, "fit_hi": np.datetime64("2026-12-31")}
    _rows = []
    for _m in MODELS:
        for _f in ("a", "b1"):
            for _name, _src, _kind in _variants:
                _cals = None if _src is None else get_calibrators(
                    _m, _f, _src, _kind, **(_rev_kw if _src == "tmp" else {}))
                for _t in HORIZONS:
                    for _blk, _mask in (("gen–feb", test["date"] <= FIT_END),
                                        ("des del 21-1", (test["date"] <= FIT_END)
                                         & (test["date"] >= np.datetime64("2026-01-21")))):
                        _er = np.flatnonzero(_mask & ~np.isnan(test["y"][_t]))
                        _q = calibrated_scores(_m, _f, _t, _er, _cals)
                        _met = calib_metrics(_q, test["y"][_t][_er].astype(np.float64),
                                             test["date_idx"][_er], ranking=False)
                        _rows.append({"model": _m, "formulació": _f, "horitzó": _t,
                                      "avaluació": _blk, "mètode": _name,
                                      **{_k: _met[_k] for _k in (
                                          "ràtio", "log loss ×10³", "ECE log₂")}})
    reverse_results = pd.DataFrame(_rows)
    mo.ui.table(reverse_results.round(4), selection=None, page_size=20)
    return (reverse_results,)


@app.cell
def _(
    HORIZONS,
    KM_DATE,
    REV_FIT_START,
    calibrated_scores,
    get_calibrators,
    mo,
    np,
    pd,
    test,
):
    # Kaplan-Meier date: risk groups by the uncalibrated GB b1 cumulative 60-day probability
    _rows_km = np.flatnonzero(test["date"] == KM_DATE)
    _risk = calibrated_scores("gb", "b1", 60, _rows_km, None)
    _rank = (-_risk).argsort().argsort() / len(_risk)
    _groups = np.select([_rank < 0.01, _rank < 0.05, _rank < 0.20],
                        ["top 1 %", "1–5 %", "5–20 %"], "resta 80 %")
    _variants = [("cap", None, None, {}), ("dev_platt", "dev", "platt", {}),
                 ("inv_int", "tmp", "shift",
                  {"fit_lo": REV_FIT_START, "fit_hi": np.datetime64("2026-12-31")}),
                 ("inv_platt", "tmp", "platt",
                  {"fit_lo": REV_FIT_START, "fit_hi": np.datetime64("2026-12-31")})]
    _out = []
    for _name, _src, _kind, _kw in _variants:
        _cals = None if _src is None else get_calibrators("gb", "b1", _src, _kind, **_kw)
        for _t in HORIZONS:
            _q = calibrated_scores("gb", "b1", _t, _rows_km, _cals)
            _y = test["y"][_t][_rows_km]
            _ok = ~np.isnan(_y)
            for _g in ["top 1 %", "1–5 %", "5–20 %", "resta 80 %", "tots"]:
                _sel = _ok & ((_groups == _g) if _g != "tots" else True)
                _out.append({"mètode": _name, "horitzó": _t, "grup de risc": _g,
                             "discs": int(_sel.sum()), "observades": int(_y[_sel].sum()),
                             "previstes": float(_q[_sel].sum())})
    km_check = pd.DataFrame(_out)
    km_check["ràtio"] = km_check.previstes / km_check.observades.where(km_check.observades > 0)
    _wide = km_check.pivot_table(index=["horitzó", "grup de risc", "discs", "observades"],
                                 columns="mètode", values="previstes", sort=False).reset_index()
    mo.vstack([mo.md("**7-1-2026, GB b1:** fallades previstes per grup de risc (grups fets amb "
                     "l'acumulada a 60 dies sense calibrar) contra observades."),
               mo.ui.table(_wide.round(1), selection=None, page_size=15)])
    return (km_check,)


@app.cell(hide_code=True)
def _(km_check, mo):
    def _r(meth, t, g="tots"):
        _x = km_check[(km_check["mètode"] == meth) & (km_check["horitzó"] == t)
                      & (km_check["grup de risc"] == g)]
        return _x.iloc[0]["ràtio"]

    def _line(meth):
        return " / ".join(f"{_r(meth, t):.2f}" for t in (7, 30, 60))

    mo.md(f"""
    Al 7-1-2026 el GB b1 preveu {_line('cap')} vegades les fallades observades (7 / 30 / 60
    dies); amb el Platt del desenvolupament, {_line('dev_platt')}; amb el Platt invers
    (retrospectiu), {_line('inv_platt')}; amb només intercept invers, {_line('inv_int')}. Cap
    correcció arriba a 1: el gener és el període amb menys fallades registrades de tot el test.
    L'excés és més gran al grup de risc més alt a 7 dies (top 1 %: {_r('cap', 7, 'top 1 %'):.2f}
    sense calibrar), coherent amb el pendent < 1 a 7 dies.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Probabilitats calibrades per a altres notebooks (opcional)

    Amb `-- --write 1`, s'escriu `out/test/test_pred_calibrated.parquet` (no es versiona) amb
    totes les files del test (també les d'etiqueta desconeguda), en el mateix ordre que
    `test_pred_*.parquet`:

    - `date`, `serial_number`;
    - **mètode recomanat, Platt del desenvolupament**, per a `gb` i `lr`: `{m}_p_7/30/60`
      (formulació a), `{m}_h_0_7/7_30/30_60` i `{m}_cum_7/30/60` (b1: cada franja calibrada i
      acumulada refeta, que no baixa mai). No fa servir cap dada del test.
    - **sensibilitat retrospectiva** per al GB b1: `gb_tmp_h_*` i `gb_tmp_cum_*`, Platt temporal
      amb ajust creuat (les files de gener–febrer amb el Platt ajustat a l'11-3…29-4 i les de
      març–abril amb el de gener–febrer); `tmp_fit` diu quin bloc de dates s'ha fet servir. Cap
      fila es calibra amb les etiquetes de la seva data, però sí amb dades del mateix test.
    """)
    return


@app.cell
def _(
    BANDS,
    FIT_END,
    HORIZONS,
    MODELS,
    REV_FIT_START,
    TEST_DIR,
    WRITE_OUTPUT,
    cum_from_bands,
    get_calibrators,
    mo,
    np,
    pd,
    test,
):
    OUTPUT_FILE = TEST_DIR / "test_pred_calibrated.parquet"

    def _calibrate_all(model, form, cals, early_cals=None, early=None):
        """Calibrated horizon (a) or band (b1) probabilities on every test row. With early_cals,
        rows where `early` is True use early_cals instead (temporal cross-fit)."""
        units = HORIZONS if form == "a" else range(len(BANDS))
        out = {}
        for u in units:
            p = test["p"][(model, form)][u]
            q = cals[u][0](p)
            if early_cals is not None:
                q = np.where(early, early_cals[u][0](p), q)
            out[u] = q
        return out

    def _band_columns(df, prefix, hs):
        for k, (a, b) in enumerate(BANDS):
            df[f"{prefix}_h_{a}_{b}"] = hs[k].astype(np.float32)
        for t in HORIZONS:
            df[f"{prefix}_cum_{t}"] = cum_from_bands(
                [hs[k] for k, (a, b) in enumerate(BANDS) if b <= t]).astype(np.float32)
        assert (df[f"{prefix}_cum_7"] <= df[f"{prefix}_cum_30"] + 1e-7).all()
        assert (df[f"{prefix}_cum_30"] <= df[f"{prefix}_cum_60"] + 1e-7).all()

    if WRITE_OUTPUT:
        _early = test["date"] <= FIT_END
        _out = pd.DataFrame({"date": test["date"].astype("datetime64[us]"),
                             "serial_number": test["serials"][test["drive"]]})
        for _m in MODELS:
            _pa = _calibrate_all(_m, "a", get_calibrators(_m, "a", "dev", "platt"))
            for _t in HORIZONS:
                _out[f"{_m}_p_{_t}"] = _pa[_t].astype(np.float32)
            _band_columns(_out, _m, _calibrate_all(_m, "b1",
                                                   get_calibrators(_m, "b1", "dev", "platt")))
        _band_columns(_out, "gb_tmp", _calibrate_all(
            "gb", "b1", get_calibrators("gb", "b1", "tmp", "platt"),
            early_cals=get_calibrators("gb", "b1", "tmp", "platt", fit_lo=REV_FIT_START,
                                       fit_hi=np.datetime64("2026-12-31")),
            early=_early))
        _out["tmp_fit"] = np.where(_early, "2026-03-11..2026-04-29", "2026-01-07..2026-02-25")
        _out.to_parquet(OUTPUT_FILE, index=False, compression="zstd")
        _msg = f"Escrit `{OUTPUT_FILE.name}`: {len(_out):,} files, {_out.shape[1]} columnes."
    else:
        _msg = "No s'ha escrit cap fitxer (executa amb `-- --write 1` per desar-lo)."
    mo.md(_msg)
    return


@app.cell(hide_code=True)
def _(boot_table, mo, reverse_results):
    def _b(m, f, t, meth, col):
        _r = boot_table[(boot_table.model == m) & (boot_table["formulació"] == f)
                        & (boot_table["horitzó"] == t) & (boot_table["mètode"] == meth)]
        return _r.iloc[0][col] if len(_r) else float("nan")

    def _rv(m, f, t, meth):
        _r = reverse_results[(reverse_results.model == m) & (reverse_results["formulació"] == f)
                             & (reverse_results["horitzó"] == t)
                             & (reverse_results["mètode"] == meth)
                             & (reverse_results["avaluació"] == "gen–feb")]
        return _r.iloc[0]["ràtio"]

    _H = (7, 30, 60)

    def _rat(meth):
        return " / ".join(f"{_b('gb', 'b1', t, meth, 'ràtio'):.2f}" for t in _H)

    def _dll(meth):
        return " / ".join(f"{_b('gb', 'b1', t, meth, 'Δ log loss %'):+.1f} % "
                          f"[{_b('gb', 'b1', t, meth, 'Δ log loss % IC')}]" for t in _H)

    def _inv(meth):
        return " / ".join(f"{_rv('gb', 'b1', t, meth):.2f}" for t in _H)

    mo.md(f"""
    ## 5. Recomanació

    **Números clau, GB b1, avaluació a març–abril (7 / 30 / 60 dies; Δ log loss respecte de no
    calibrar amb IC 95 % per disc):**

    | Mètode | Ràtio | Δ log loss |
    | --- | --- | --- |
    | cap | {_rat('cap')} | — |
    | dev_platt | {_rat('dev_platt')} | {_dll('dev_platt')} |
    | dev_iso | {_rat('dev_iso')} | {_dll('dev_iso')} |
    | tmp_int | {_rat('tmp_int')} | {_dll('tmp_int')} |
    | tmp_platt | {_rat('tmp_platt')} | {_dll('tmp_platt')} |
    | tmp_iso | {_rat('tmp_iso')} | {_dll('tmp_iso')} |

    Avaluació a gener–febrer (ràtio): cap {_inv('cap')}, dev_platt {_inv('dev_platt')}, Platt
    invers {_inv('inv_platt')}, intercept invers {_inv('inv_int')}.

    1. **Diagnòstic: deriva, i no estable.** Al desenvolupament el model estava quasi calibrat
       (ràtio 1,05–1,15, pendent ≈ 0,95, sense tendència). Al test la taxa prevista puja i la
       observada baixa a gener–març i es recupera a l'abril; l'excés és de tots els models de
       disc i també dels discs nous, de manera que no és cap segment concret. El nivell canvia
       **dins del test** (GB a 7 dies: 2,1 a gener–febrer, 1,6 a març–abril, ≈ 1,1–1,3 a
       l'abril). A 30 i 60 dies és sobretot un desplaçament de la taxa de base; a 7 dies, a més,
       els riscos alts estan més exagerats (pendent 0,81).
    2. **Calibrador ajustat al desenvolupament (`dev_platt`)**: arregla la part que ja hi era al
       dev (excés del 5–15 % i pendent < 1) i millora la log loss als dos blocs de test sense
       tocar cap dada del test, però no pot arreglar la deriva: queda un excés de ≈ 1,1–1,4 a
       març–abril i 1,35–1,85 a gener–febrer.
    3. **Recalibratge temporal (gener–febrer → març–abril)**: és el que més millora la log loss
       a 7 dies, però **sobrecorregeix** (ràtio 0,7–0,8, prediu un 20–30 % de menys), perquè el
       nivell de gener–febrer no és el de març–abril. A la formulació a, a 30 i 60 dies empitjora
       lleugerament la log loss (IC que inclou 0). En la direcció inversa passa el contrari: es
       queda curt. Amb dues finestres de dos mesos, l'error de nivell d'un període a l'altre
       (±30–40 %) és més gran que la correcció que se n'obté. A més, en un desplegament real la
       correcció a 30 i 60 dies arriba amb 1–2 mesos de retard (`tmp_int_estricte`: a 60 dies no
       es pot fer).
    4. **Isotònica**: millora la log loss (sobretot a la logística, que té el pendent més
       dolent), però crea empats (de ~260.000 valors diferents a 1.300–5.300) i baixa una mica la
       PR-AUC (GB a 7 dies: 0,087 → 0,084 amb dev_iso, 0,079 amb tmp_iso) i el recall@1 %
       (0,703 → 0,698 / 0,697). Platt i intercept no canvien el rànquing de cap horitzó; a b1 el
       recall@1 % es mou com a molt 0,001–0,002.
    5. **Recomanació per a les probabilitats que es presenten:** **GB b1 amb Platt del
       desenvolupament per franja i acumulada refeta** (columnes `gb_h_*`, `gb_cum_*` de
       `test_pred_calibrated.parquet`). És l'únic mètode que no fa servir el test, que millora als
       dos blocs i que no sobrecorregeix; l'acumulada continua sense baixar (comprovat: 0 % de
       files, contra ≈ 1,4–1,8 % a la formulació a). Al costat cal dir explícitament que, amb la
       deriva del 2026, les probabilitats absolutes poden estar un **10–80 % per sobre** de la
       freqüència observada segons el mes, i que el recalibratge amb dades recents no ho resol
       de manera fiable amb tan poques dates.
    6. **Per a les corbes de Kaplan-Meier del Sergi (7-1-2026):** fer servir com a supervivència
       prevista `gb_cum_*` (dev Platt) i mostrar també la corba sense calibrar. La diferència
       que quedi entre la supervivència prevista i l'observada (previstes ≈ 1,5–1,8 vegades les
       observades) és un **resultat** (deriva i un gener amb poques fallades registrades), no un
       error del model. Com a sensibilitat, `gb_tmp_cum_*` (calibrat amb març–abril,
       retrospectiu) redueix l'excés a ≈ 1,3–1,5, i val la pena repetir el KM amb una data
       posterior (p. ex. 1-4-2026, on la ràtio sense calibrar a 30–60 dies és ≈ 1,05–1,1).
    7. **Per a l'aplicació** (pressupost d'alertes) res d'això canvia les alertes, que surten del
       rànquing. El nivell importa per a l'estimació del nombre de fallades esperades i per a la
       probabilitat acumulada mostrada. En producció es recomana **vigilar la ràtio a 7 dies cada
       setmana** (l'etiqueta es tanca en 7 dies) com a alarma de deriva, i reentrenar o
       recalibrar quan es mantingui lluny d'1 diverses setmanes, en lloc d'aplicar una correcció
       fixa. Reserva de sempre: Backblaze decideix les fallades en part amb els mateixos SMART que
       usa el model, i un canvi en el criteri o en el ritme de registre canvia la taxa de base
       sense canviar la física dels discs.
    """)
    return


if __name__ == "__main__":
    app.run()
