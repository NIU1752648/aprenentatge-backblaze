import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    from pathlib import Path
    import sys
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "dataset" / "backblaze" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from kaplan_meier import (
        GROUP_LABELS_CA,
        compute_km_by_group,
        prepare_survival_df,
        resolve_landmark_file,
        summarize_horizons,
    )

    return (
        GROUP_LABELS_CA,
        compute_km_by_group,
        mo,
        np,
        pd,
        plt,
        prepare_survival_df,
        repo_root,
        resolve_landmark_file,
        summarize_horizons,
    )


@app.cell
def _(
    compute_km_by_group,
    mo,
    np,
    pd,
    prepare_survival_df,
    repo_root,
    resolve_landmark_file,
    summarize_horizons,
):
    start_date = "2026-01-07"
    end_date = "2026-06-30"
    max_days = 174
    score_col = "r3_score"

    landmarks_dir = repo_root / "dataset" / "backblaze" / "out" / "landmarks"
    drives_path = repo_root / "dataset" / "backblaze" / "data" / "drives.parquet"

    landmark_file = resolve_landmark_file(landmarks_dir, start_date)
    drives_df = pd.read_parquet(drives_path)
    landmark_df = pd.read_parquet(landmark_file).copy()

    error_ids = ["5", "187", "188", "197", "198"]
    counters = [f"smart_{err_id}_raw" for err_id in error_ids]
    landmark_df[score_col] = np.log1p(
        landmark_df[counters].clip(lower=0)
    ).sum(axis=1)

    surv_df = prepare_survival_df(
        drives_df=drives_df,
        landmark_df=landmark_df,
        score_col=score_col,
        start_date=start_date,
        end_date=end_date,
        max_days=max_days,
    )
    km_curves = compute_km_by_group(surv_df, max_days=max_days)
    summary_df = summarize_horizons(km_curves, horizons=(60, 120, 174))

    mo.ui.table(summary_df)
    return km_curves, summary_df, surv_df


@app.cell
def _(GROUP_LABELS_CA, km_curves, plt):
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for grp, cdf in km_curves.items():
        label_ca = GROUP_LABELS_CA.get(grp, grp)
        ax.step(
            cdf["day"],
            cdf["survival_pct"],
            where="post",
            linewidth=1.9,
            label=f"{label_ca} (n={cdf['at_risk'].iloc[0]:,})",
        )

    for horizon in (60, 120, 174):
        ax.axvline(horizon, linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Dies des del 2026-01-07")
    ax.set_ylabel("Discs que segueixen vius (%)")
    ax.set_title("Supervivència observada per grup de risc (Kaplan-Meier)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Grup de risc")
    fig.tight_layout()
    fig
    return ax, fig


if __name__ == "__main__":
    app.run()