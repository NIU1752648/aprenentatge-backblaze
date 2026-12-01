from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ERR_IDS = ["5", "187", "188", "197", "198"]
COUNTERS = [f"smart_{i}_raw" for i in ERR_IDS]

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
    Divideix els discs en 4 grups de risc segons el percentil de puntuació
    (assumint que la puntuació ja és contínua o ja té desempat aplicat):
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


def prepare_survival_df(
    drives_df: pd.DataFrame,
    landmark_df: pd.DataFrame,
    score_col: str,
    start_date: str = "2026-01-07",
    end_date: str = "2026-06-30",
    max_days: int = 174,
) -> pd.DataFrame:
    """
    Prepara la taula de supervivència a partir de drives.parquet i del fitxer landmark.
      - temps: dies des de start_date fins a fail_date (si falla) o fins a last_seen (si no).
      - event: 1 si falla dins la finestra [0, max_days], 0 altrament (censurat o viu al final).
    """
    t0 = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date)

    lm = (
        landmark_df[["serial_number", score_col]]
        .drop_duplicates(subset=["serial_number"])
        .copy()
    )
    df = lm.merge(drives_df, on="serial_number", how="inner")

    fail_dt = pd.to_datetime(df["fail_date"], errors="coerce")
    last_seen_dt = pd.to_datetime(df["last_seen"], errors="coerce")

    valid_mask = last_seen_dt >= t0
    valid_mask &= fail_dt.isna() | (fail_dt >= t0)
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
    title: str = "Supervivència observada per grup de risc (Kaplan-Meier, 7-1-2026 – 30-6-2026)",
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

    plt.xlabel("Dies des del 7-1-2026")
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
    prefix: str = "kaplan_meier",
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

        plt.xlabel("Dies des del 7-1-2026")
        plt.ylabel("Discs que segueixen vius (%)")
        plt.title(f"Supervivència de Kaplan-Meier — {label_txt}")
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
    t0 = time.perf_counter()
    print("[km] Iniciant càlcul de corbes de Kaplan-Meier...", flush=True)

    base_dir = Path(__file__).resolve().parent.parent
    landmarks_dir = base_dir / "out/landmarks"
    drives_path = base_dir / "data"
    out_dir = base_dir / "out"
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[km] Carregant inventari de discs des de {drives_path / 'drives.parquet'}...", flush=True)
    drives = pd.read_parquet(drives_path / "drives.parquet")
    print(f"[km] Inventari carregat: {len(drives):,} discs ({time.perf_counter() - t0:.1f} s)", flush=True)

    target_landmark = landmarks_dir / "L=2026-01-07.parquet"
    landmark_file = target_landmark if target_landmark.exists() else sorted(landmarks_dir.glob("*.parquet"))[0]
    print(f"[km] Carregant fitxer landmark: {landmark_file.name}...", flush=True)
    landmark = pd.read_parquet(landmark_file)
    print(f"[km] Landmark carregat: {len(landmark):,} files ({time.perf_counter() - t0:.1f} s)", flush=True)

    # Mentre no hi hagi prediccions del model, fem servir R3 (suma de log1p dels comptadors)
    if "r3_score" not in landmark.columns:
        print("[km] Calculant puntuació R3 (suma de log1p dels comptadors)...", flush=True)
        landmark["r3_score"] = np.log1p(
            landmark[COUNTERS].fillna(0).clip(lower=0)
        ).sum(axis=1)

    print("[km] Preparant taula de supervivència i assignant grups de risc...", flush=True)
    surv_df = prepare_survival_df(
        drives_df=drives,
        landmark_df=landmark,
        score_col="r3_score",
        start_date="2026-01-07",
        end_date="2026-06-30",
        max_days=174,
    )
    n_events = int(surv_df["event"].sum())
    n_non_events = len(surv_df) - n_events
    print(
        f"[km] Taula preparada: {len(surv_df):,} discs ({n_events:,} fallades, {n_non_events:,} censurats/vius) "
        f"({time.perf_counter() - t0:.1f} s)",
        flush=True,
    )

    print("[km] Calculant corbes de Kaplan-Meier per grup...", flush=True)
    km_curves = compute_km_by_group(surv_df, max_days=174)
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

    out_summary_csv = out_dir / "kaplan_meier_resum.csv"
    out_curves_csv = out_dir / "kaplan_meier_corbes.csv"
    print(f"[km] Desant CSV de resum a {out_summary_csv} i corbes a {out_curves_csv}...", flush=True)
    summary.to_csv(out_summary_csv, index=False)
    curves_df.to_csv(out_curves_csv, index=False)

    print("\n[km] Resum als 60, 120 i 174 dies:", flush=True)
    print(summary.to_string(index=False), flush=True)

    out_fig = figures_dir / "kaplan_meier_grups_risc.png"
    print(f"[km] Desant gràfic conjunt a {out_fig}...", flush=True)
    plot_km_curves(
        km_curves,
        out_path=out_fig,
        title="Supervivència observada per grup de risc (Kaplan-Meier, 7-1-2026 – 30-6-2026)",
    )

    print("[km] Desant gràfics individuals per grup...", flush=True)
    indiv_paths = save_individual_km_plots(km_curves, figures_dir=figures_dir)
    for p in indiv_paths:
        print(f"[km]   -> {p.name}", flush=True)

    print(f"[km] Fet! ({time.perf_counter() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()