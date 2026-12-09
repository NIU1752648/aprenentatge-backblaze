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
    # 10 · Calibratge

    Fins ara hem mirat si el model ordena bé els discs. En aquest notebook mirem si les
    probabilitats també són correctes: si el model diu que un grup de discs té un 5 % de risc,
    n'haurien de fallar aproximadament el 5 %. Ho resumim amb la ràtio entre les fallades previstes
    (la suma de les probabilitats) i les observades: si és 1, el model està ben calibrat; si és més
    gran que 1, sobreestima el risc.

    Primer comparem el calibratge a la validació creuada i al test. Després provem de corregir les
    probabilitats amb dos tipus de calibradors, sense avaluar mai a les dates amb què s'ajusten.
    L'execució completa tarda uns 20 minuts.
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
    La taula mostra la ràtio a la validació creuada (dev) i al test, i al test separada en
    gener–febrer i març–abril.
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
    mo.ui.table(diag_summary[["model", "formulació", "horitzó", "ràtio dev", "ràtio test",
                              "ràtio test gen–feb", "ràtio test mar–abr"]].round(2),
                selection=None, page_size=12, show_column_summaries=False)
    return (diag_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A la validació creuada el model està gairebé calibrat (ràtio entre 1,05 i 1,15), però al test
    preveu massa fallades: el gradient boosting en preveu 1,8, 1,4 i 1,25 vegades les observades a
    7, 30 i 60 dies, i la regressió logística encara més. L'excés és més gran al gener–febrer que
    al març–abril.

    El diagrama de fiabilitat agrupa els discs per probabilitat prevista i compara, per a cada
    grup, la probabilitat mitjana amb la taxa observada. Si el model està ben calibrat, els punts
    queden sobre la diagonal.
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
    Els punts de la validació creuada queden gairebé sobre la diagonal i els del test, per sota a
    tots els nivells de risc: el model sobreestima el risc tant dels discs de poc risc com dels de
    molt risc. A 7 dies, a més, els riscos alts estan més exagerats que els baixos.

    Per veure si és un problema d'unes dates concretes o una tendència, mirem la ràtio a cada data
    i, a sota, la taxa prevista i l'observada per separat.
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
    Es mouen les dues taxes. La prevista puja de manera contínua, perquè els discs envelleixen i
    n'hi ha més amb comptadors d'error. L'observada baixa de gener a març de 2026 i torna a pujar a
    l'abril, quan el model torna a estar gairebé calibrat. És a dir, la taxa de fallades canvia amb
    el temps (deriva), i fins i tot canvia dins del mateix test. L'excés afecta tots els models de
    disc i també els discs nous, així que no l'explica cap grup concret.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Calibradors.** Provem dues maneres de corregir les probabilitats i les avaluem a les 9
    dates de març–abril de 2026, que no fem servir per ajustar res:

    - **Calibrador de l'entrenament** (`dev_*`): s'ajusta amb les prediccions de la validació
      creuada de 2025. No fa servir cap dada del test.
    - **Recalibratge temporal** (`tmp_*`): s'ajusta amb les dates de gener–febrer de 2026, com si
      actualitzéssim el model amb dades recents.

    Per a cada tipus provem una correcció només del nivell (`int`), una regressió logística sobre
    el logit de la probabilitat (Platt, `platt`) i una regressió isotònica (`iso`). Per a la
    formulació per franges calibrem cada franja i refem la probabilitat acumulada. El gràfic mostra
    quant millora la log loss respecte de no calibrar, amb l'interval del bootstrap per disc.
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Amb el gradient boosting per franges (b1), tots els calibradors milloren la log loss. Amb la
    formulació a, en canvi, el recalibratge temporal no millora a 30 i 60 dies. Al gràfic de
    fiabilitat després de calibrar es veu
    la diferència: el calibrador de l'entrenament acosta els punts a la diagonal però no del tot,
    mentre que el recalibratge temporal se'n passa i queda per sobre, perquè el nivell de
    gener–febrer no és el de març–abril.
    """)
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
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conclusions

    Sí que es pot predir una probabilitat, però al test el model sobreestima el risc perquè la taxa
    de fallades del 2026 és diferent de la del 2025 i canvia d'un mes a l'altre. Triem el
    calibrador de Platt ajustat a l'entrenament: no fa servir cap dada del test, millora la log
    loss a tots els horitzons i no sobrecorregeix, tot i que deixa un excés d'entre un 10 % i un
    40 % a març–abril. El recalibratge amb dades recents no funciona bé amb tan poques dates.
    Aquestes probabilitats calibrades són les que fem servir a l'aplicació i a Kaplan-Meier. Per a
    l'aplicació, però, el que importa és l'ordre dels discs, i el calibratge no el canvia. En
    producció caldria vigilar la ràtio cada setmana i reentrenar el model quan s'allunyi d'1.
    """)
    return


if __name__ == "__main__":
    app.run()
