"""Kaplan-Meier survival by risk group (E7) from the calibrated GB b1 test predictions.

Usage (from dataset/backblaze/):
    uv run python -I scripts/kaplan_meier.py data/drives.parquet \
        out/test/test_pred_calibrated.parquet out [--score gb_cum_60] [--date 2026-01-07]

Reads only the scores of one test landmark date and the drive table (fail_date, last_seen);
writes kaplan_meier_{resum,corbes}_gb_b1_cal.csv to OUT and the figures to OUT/figures.
"""
import argparse
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

GROUP_ORDER = [
    "top_0_1pct",
    "0_1_to_1pct",
    "1_to_10pct",
    "rest_90pct",
]

GROUP_LABELS = {
    "top_0_1pct": "el 0,1 % amb més risc",
    "0_1_to_1pct": "del 0,1 % a l'1 %",
    "1_to_10pct": "de l'1 % al 10 %",
    "rest_90pct": "la resta",
}


def assign_risk_groups(scores: np.ndarray | pd.Series) -> pd.Categorical:
    """
    Divideix els discs en 4 grups de risc segons el percentil de puntuació:
      - 'top_0_1pct': el 0,1 % amb més risc (percentil >= 99.9)
      - '0_1_to_1pct': del 0,1 % a l'1 % (percentil [99.0, 99.9))
      - '1_to_10pct': de l'1 % al 10 % (percentil [90.0, 99.0))
      - 'rest_90pct': la resta (percentil < 90.0)
    """
    s = pd.Series(scores).astype(np.float64).fillna(-np.inf)
    risk_pct = s.rank(pct=True, method="average").to_numpy() * 100.0

    groups = np.empty(len(s), dtype=object)
    groups[risk_pct >= 99.9] = "top_0_1pct"
    groups[(risk_pct >= 99.0) & (risk_pct < 99.9)] = "0_1_to_1pct"
    groups[(risk_pct >= 90.0) & (risk_pct < 99.0)] = "1_to_10pct"
    groups[risk_pct < 90.0] = "rest_90pct"

    return pd.Categorical(groups, categories=GROUP_ORDER, ordered=True)


def load_calibrated_predictions(
    preds_path: Path,
    ref_date: str = "2026-01-07",
    score_col: str | list[str] = "gb_cum_60",
) -> pd.DataFrame:
    """
    Carrega test_pred_calibrated.parquet només per a la data de referència indicada i les
    columnes demanades (filtre de pyarrow: no es llegeixen els 5,8 M de files).
    """
    if not preds_path.exists():
        raise FileNotFoundError(f"No s'ha trobat el fitxer de prediccions calibrades: {preds_path}")

    score_cols = [score_col] if isinstance(score_col, str) else list(score_col)
    available = set(pq.read_schema(preds_path).names)
    missing = {"date", "serial_number", *score_cols} - available
    if missing:
        raise KeyError(
            f"Falten columnes a {preds_path.name}: {sorted(missing)}. "
            f"Columnes disponibles: {sorted(available)}"
        )

    filtered = pd.read_parquet(
        preds_path,
        columns=["date", "serial_number", *score_cols],
        filters=[("date", "==", pd.Timestamp(ref_date))],
    )
    if filtered.empty:
        available_dates = sorted(
            pd.read_parquet(preds_path, columns=["date"])["date"].dt.strftime("%Y-%m-%d").unique()
        )
        raise ValueError(
            f"No hi ha files per a la data '{ref_date}' a {preds_path.name}. "
            f"Dates disponibles: {available_dates}"
        )

    return filtered


def load_drives(drives_path: Path) -> pd.DataFrame:
    """Només les columnes de drives.parquet que fa servir la taula de supervivència."""
    return pd.read_parquet(drives_path, columns=["serial_number", "fail_date", "last_seen"])


def prepare_survival_df(
    drives_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    score_col: str,
    start_date: str = "2026-01-07",
    end_date: str = "2026-06-30",
    max_days: int = 174,
) -> pd.DataFrame:
    """
    Prepara la taula de supervivència creuant les prediccions calibrades amb drives.parquet.
      - temps: dies des de start_date fins a fail_date (si falla) o fins a last_seen (si no).
      - event: 1 si falla dins la finestra (start_date, end_date], 0 altrament (censurat o viu al final).
    Com a les etiquetes y_t, una fallada el mateix dia L no compta: el disc ja ha fallat a L.
    Les columnes de scores_df a part de date (p. ex. gb_cum_7/30/60) es conserven a la sortida.
    """
    t0 = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date)

    keep_cols = [c for c in scores_df.columns if c != "date"]
    sc = (
        scores_df[keep_cols]
        .drop_duplicates(subset=["serial_number"])
        .copy()
    )
    df = sc.merge(drives_df, on="serial_number", how="inner")

    fail_dt = pd.to_datetime(df["fail_date"], errors="coerce")
    last_seen_dt = pd.to_datetime(df["last_seen"], errors="coerce")

    valid_mask = last_seen_dt >= t0
    valid_mask &= fail_dt.isna() | (fail_dt > t0)
    df = df.loc[valid_mask].copy()
    fail_dt = fail_dt.loc[valid_mask]
    last_seen_dt = last_seen_dt.loc[valid_mask]

    failed_in_window = fail_dt.notna() & (fail_dt <= t_end)
    event = failed_in_window.astype(int).to_numpy()

    effective_end = np.where(
        failed_in_window,
        fail_dt,
        np.minimum(last_seen_dt, t_end),
    )
    effective_end_dt = pd.to_datetime(effective_end)

    duration_days = (effective_end_dt - t0).days.to_numpy()
    duration_days = np.clip(duration_days, 0, max_days)

    out = pd.DataFrame({
        "serial_number": df["serial_number"].to_numpy(),
        "score": df[score_col].to_numpy(dtype=np.float64),
        "time": duration_days.astype(int),
        "event": event,
    })
    for c in keep_cols:
        if c != "serial_number":
            out[c] = df[c].to_numpy()
    out["risk_group"] = assign_risk_groups(out["score"])
    return out


def kaplan_meier_curve(
    time: np.ndarray,
    event: np.ndarray,
    max_days: int = 174,
) -> pd.DataFrame:
    """
    Calcula la corba de Kaplan-Meier dia a dia de t=0 fins a max_days:
      S(t) = S(t_prev) * (1 - d_t / n_t)
    """
    df_t = pd.DataFrame({"time": time, "event": event})

    censored_by_t = df_t[df_t["event"] == 0].groupby("time").size()
    events_by_t = df_t[df_t["event"] == 1].groupby("time").size()

    n_total = len(df_t)
    survival = 1.0
    at_risk = n_total

    rows = []
    for t in range(0, max_days + 1):
        if t > 0:
            prev_events = int(events_by_t.get(t - 1, 0))
            prev_censored = int(censored_by_t.get(t - 1, 0))
            at_risk = max(0, at_risk - prev_events - prev_censored)

        d_t = int(events_by_t.get(t, 0))
        if at_risk > 0 and d_t > 0:
            survival = survival * (1.0 - d_t / at_risk)

        rows.append({
            "day": t,
            "at_risk": at_risk,
            "events": d_t,
            "survival_prob": survival,
            "survival_pct": survival * 100.0,
        })

    return pd.DataFrame(rows)


def compute_km_by_group(
    surv_df: pd.DataFrame,
    max_days: int = 174,
) -> dict[str, pd.DataFrame]:
    """Retorna un diccionari {nom_grup: dataframe_corba_km} per als 4 grups."""
    curves = {}
    for grp in surv_df["risk_group"].cat.categories:
        sub = surv_df[surv_df["risk_group"] == grp]
        if len(sub) > 0:
            curves[str(grp)] = kaplan_meier_curve(
                sub["time"].to_numpy(),
                sub["event"].to_numpy(),
                max_days=max_days,
            )
    return curves


def summarize_horizons(
    curves: dict[str, pd.DataFrame],
    horizons: tuple[int, ...] = (60, 120, 174),
) -> pd.DataFrame:
    """Extreu el % de discs vius als horitzons indicats (per defecte 60, 120 i 174 dies)."""
    records = []
    for grp, cdf in curves.items():
        row = {
            "risk_group": grp,
            "franja_risc": GROUP_LABELS.get(grp, grp),
            "initial_n": int(cdf.loc[cdf["day"] == 0, "at_risk"].iloc[0]),
        }
        for h in horizons:
            val = float(cdf.loc[cdf["day"] == h, "survival_pct"].iloc[0])
            row[f"alive_{h}d_pct"] = round(val, 2)
        records.append(row)
    return pd.DataFrame(records)


def plot_km_curves(
    curves: dict[str, pd.DataFrame],
    out_path: Path,
    start_date: str = "2026-01-07",
    title: str = "Supervivència observada per grup de risc (GB b1 calibrat, Kaplan-Meier)",
) -> None:
    """Dibuixa i desa les corbes conjuntes sense mostrar finestra interactiva."""
    plt.figure(figsize=(9.5, 5.2))
    for grp, cdf in curves.items():
        label_txt = GROUP_LABELS.get(grp, grp)
        plt.step(
            cdf["day"],
            cdf["survival_pct"],
            where="post",
            linewidth=1.9,
            label=f"{label_txt} (n={cdf['at_risk'].iloc[0]:,})",
        )

    for h in (60, 120, 174):
        plt.axvline(h, linestyle="--", linewidth=0.8, alpha=0.5)

    plt.xlabel(f"Dies des del {start_date}")
    plt.ylabel("Discs que segueixen vius (%)")
    plt.title(title)
    plt.ylim(0, 102)
    plt.grid(True, alpha=0.25)
    plt.legend(title="Grup de risc")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_individual_km_plots(
    curves: dict[str, pd.DataFrame],
    figures_dir: Path,
    start_date: str = "2026-01-07",
    prefix: str = "kaplan_meier_gb_b1_cal",
) -> list[Path]:
    """Desa un gràfic individual per a cada grup de risc dins figures_dir."""
    saved_paths: list[Path] = []
    for grp, cdf in curves.items():
        n0 = int(cdf["at_risk"].iloc[0])
        total_events = int(cdf["events"].sum())
        label_txt = GROUP_LABELS.get(grp, grp)
        out_path = figures_dir / f"{prefix}_{grp}.png"

        plt.figure(figsize=(8.8, 5.0))
        plt.step(
            cdf["day"],
            cdf["survival_pct"],
            where="post",
            linewidth=2.0,
            label=f"{label_txt} (n={n0:,}, fallades={total_events:,})",
        )

        for h in (60, 120, 174):
            val = float(cdf.loc[cdf["day"] == h, "survival_pct"].iloc[0])
            plt.axvline(h, linestyle="--", linewidth=0.8, alpha=0.5)
            plt.scatter([h], [val], zorder=4)
            plt.annotate(
                f"{val:.1f}%",
                xy=(h, val),
                xytext=(4, 6),
                textcoords="offset points",
                fontsize=8.5,
            )

        plt.xlabel(f"Dies des del {start_date}")
        plt.ylabel("Discs que segueixen vius (%)")
        plt.title(f"Supervivència de Kaplan-Meier (GB b1 calibrat) — {label_txt}")
        plt.ylim(0, 104)
        plt.xlim(0, int(cdf["day"].max()))
        plt.grid(True, alpha=0.25)
        plt.legend(loc="lower left", title="Grup de risc")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        saved_paths.append(out_path)

    return saved_paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drives", type=Path, help="data/drives.parquet")
    ap.add_argument("preds", type=Path, help="out/test/test_pred_calibrated.parquet")
    ap.add_argument("out", type=Path, help="output directory (figures go to OUT/figures)")
    ap.add_argument("--score", default="gb_cum_60", help="score column (default gb_cum_60)")
    ap.add_argument("--date", default="2026-01-07", help="test landmark date (default 2026-01-07)")
    ap.add_argument("--end", default="2026-06-30", help="last day of follow-up (default 2026-06-30)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[km] Iniciant càlcul de corbes de Kaplan-Meier amb GB b1 calibrat...", flush=True)

    start_date = args.date
    end_date = args.end
    max_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
    score_col = args.score

    drives_path = args.drives
    preds_path = args.preds
    out_dir = args.out
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[km] Carregant inventari de discs des de {drives_path}...", flush=True)
    drives = load_drives(drives_path)
    print(f"[km] Inventari carregat: {len(drives):,} discs ({time.perf_counter() - t0:.1f} s)", flush=True)

    print(f"[km] Carregant prediccions calibrades ({score_col}) per a {start_date} des de {preds_path}...", flush=True)
    preds_df = load_calibrated_predictions(
        preds_path=preds_path,
        ref_date=start_date,
        score_col=score_col,
    )
    print(f"[km] Prediccions carregades: {len(preds_df):,} files ({time.perf_counter() - t0:.1f} s)", flush=True)

    print("[km] Preparant taula de supervivència i assignant grups de risc...", flush=True)
    surv_df = prepare_survival_df(
        drives_df=drives,
        scores_df=preds_df,
        score_col=score_col,
        start_date=start_date,
        end_date=end_date,
        max_days=max_days,
    )
    n_events = int(surv_df["event"].sum())
    n_non_events = len(surv_df) - n_events
    print(
        f"[km] Taula preparada: {len(surv_df):,} discs ({n_events:,} fallades, {n_non_events:,} censurats/vius) "
        f"({time.perf_counter() - t0:.1f} s)",
        flush=True,
    )

    print("[km] Calculant corbes de Kaplan-Meier per grup...", flush=True)
    km_curves = compute_km_by_group(surv_df, max_days=max_days)
    summary = summarize_horizons(km_curves, horizons=(60, 120, 174))
    curves_df = pd.concat(
        [
            cdf.assign(
                risk_group=grp,
                franja_risc=GROUP_LABELS.get(grp, grp),
            )
            for grp, cdf in km_curves.items()
        ],
        ignore_index=True,
    )

    out_summary_csv = out_dir / "kaplan_meier_resum_gb_b1_cal.csv"
    out_curves_csv = out_dir / "kaplan_meier_corbes_gb_b1_cal.csv"
    print(f"[km] Desant CSV de resum a {out_summary_csv} i corbes a {out_curves_csv}...", flush=True)
    summary.to_csv(out_summary_csv, index=False)
    curves_df.to_csv(out_curves_csv, index=False)

    print("\n[km] Resum als 60, 120 i 174 dies:", flush=True)
    print(summary.to_string(index=False), flush=True)

    out_fig = figures_dir / "kaplan_meier_grups_risc_gb_b1_cal.png"
    print(f"[km] Desant gràfic conjunt a {out_fig}...", flush=True)
    plot_km_curves(
        km_curves,
        out_path=out_fig,
        start_date=start_date,
        title=f"Supervivència observada per grup de risc (GB b1 calibrat, {start_date} – {end_date})",
    )

    print("[km] Desant gràfics individuals per grup...", flush=True)
    indiv_paths = save_individual_km_plots(
        km_curves,
        figures_dir=figures_dir,
        start_date=start_date,
        prefix="kaplan_meier_gb_b1_cal",
    )
    for p in indiv_paths:
        print(f"[km]   -> {p.name}", flush=True)

    print(f"[km] Fet! ({time.perf_counter() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()