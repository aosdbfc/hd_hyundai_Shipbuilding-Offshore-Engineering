"""Export aggregate EDA tables and a four-panel overview."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import SAMPLE_ID, TARGET, WEATHER, Dataset
from .features import port_key


def run_eda(data: Dataset, output: Path) -> None:
    fit = data.fit
    target = fit[TARGET]
    quality = pd.DataFrame({"dtype": fit.dtypes.astype(str), "fit_distinct": fit.nunique()})
    for name in ("fit", "tune", "holdout", "test"):
        quality[f"{name}_missing_pct"] = getattr(data, name).isna().mean() * 100
    quality.to_csv(output / "column_profile.csv", index_label="column", float_format="%.6f")

    quantiles = target.quantile([0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1])
    quantiles.rename("wait_h").to_csv(
        output / "target_quantiles.csv", index_label="quantile", float_format="%.6f",
    )
    pd.DataFrame([{
        "fit_rows": len(fit), "mean_wait_h": target.mean(), "zero_wait_pct": target.eq(0).mean() * 100,
        "wait_ge_72h_pct": target.ge(72).mean() * 100, "ports": port_key(fit).nunique(),
        "ship_ids": fit["ID"].nunique(), "duplicate_rows_excluding_sample_id": int(
            fit.drop(columns=SAMPLE_ID).duplicated().sum(),
        ),
        "port_size_km2_median": fit["PORT_SIZE"].median(),
        "depth_zero_rows": int(fit["DEPTH"].eq(0).sum()),
        "draught_zero_rows": int(fit["DRAUGHT"].eq(0).sum()),
    }]).to_csv(output / "fit_profile.csv", index=False, float_format="%.9f")

    segments = {
        "ship_type": fit["SHIP_TYPE_CATEGORY"],
        "zero_distance": fit["DIST"].eq(0),
        "missing_weather": fit[list(WEATHER)].isna().any(axis=1),
        "arrival_local_hour": fit["ATA_LT"],
    }
    summaries = []
    for name, categories in segments.items():
        grouped = target.groupby(categories).agg(
            rows="size", median_h="median", mean_h="mean",
            p90_h=lambda waits: waits.quantile(0.9),
            zero_wait_pct=lambda waits: waits.eq(0).mean() * 100,
        )
        grouped.index = grouped.index.rename("level")
        summaries.append(grouped.reset_index().assign(segment=name))
    summary = pd.concat(summaries, ignore_index=True)
    summary[["segment", "level", "rows", "median_h", "mean_h", "p90_h", "zero_wait_pct"]].to_csv(
        output / "target_by_segment.csv", index=False, float_format="%.6f",
    )

    mix = pd.concat({
        name: getattr(data, name)["SHIP_TYPE_CATEGORY"].value_counts()
        for name in ("fit", "tune", "holdout", "test")
    }, axis=1).fillna(0).astype(int)
    mix.to_csv(output / "ship_type_mix.csv", index_label="ship_type")
    coverage = []
    for field in ("ID", "SHIPMANAGER", "SHIP_TYPE_CATEGORY"):
        levels = set(fit[field].dropna())
        coverage.append({
            "field": field, "fit_levels": len(levels),
            "holdout_unseen_pct": (~data.holdout[field].isin(levels)).mean() * 100,
            "test_unseen_pct": (~data.test[field].isin(levels)).mean() * 100,
        })
    pd.DataFrame(coverage).to_csv(output / "category_coverage.csv", index=False, float_format="%.6f")

    monthly = pd.concat({
        "labelled": data.train.groupby(pd.Grouper(key="ATA", freq="MS")).size(),
        "unlabelled": data.test.groupby(pd.Grouper(key="ATA", freq="MS")).size(),
    }, axis=1).fillna(0).astype(int)
    monthly.to_csv(output / "monthly_arrivals.csv", index_label="month_utc")
    plot_overview(target, quality, summary, monthly, data, output)


def plot_overview(
    target: pd.Series, quality: pd.DataFrame, summary: pd.DataFrame,
    monthly: pd.DataFrame, data: Dataset, output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    fig.suptitle("HD Hyundai AI Challenge | Arrival and wait profiles", fontsize=16, weight="bold")
    wait_ax, time_ax, missing_ax, segment_ax = axes.ravel()
    teal, blue, gold = "#16847f", "#355c7d", "#b37123"

    wait_ax.hist(np.log1p(target), bins=50, color=teal, edgecolor="white", linewidth=0.2)
    waits = [0, 1, 6, 24, 72, 240, 1000, 2200]
    wait_ax.set_xticks(np.log1p(waits), [str(hours) for hours in waits])
    wait_ax.set(title=f"Fit wait distribution | {target.eq(0).mean():.1%} at zero",
                xlabel="Wait (hours, log1p scale)", ylabel="Arrivals")
    wait_ax.set_yscale("log")

    time_ax.plot(monthly.index, monthly["labelled"], color=blue, label="Labelled")
    time_ax.plot(monthly.index, monthly["unlabelled"], color=teal, label="Unlabelled")
    time_ax.axvline(data.tune["ATA"].min(), color=gold, linestyle="--", label="Tuning starts")
    time_ax.axvline(data.holdout["ATA"].min(), color=blue, linestyle=":", label="Holdout starts")
    time_ax.set(title="Arrivals by month (UTC)", ylabel="Rows")
    time_ax.legend(frameon=False, fontsize=8, ncol=2)

    missing = quality.loc[
        quality["holdout_missing_pct"].gt(0) | quality["fit_missing_pct"].gt(0),
        ["fit_missing_pct", "holdout_missing_pct"],
    ].nlargest(7, "fit_missing_pct").iloc[::-1]
    missing.columns = ["Fit", "Holdout"]
    missing.plot.barh(ax=missing_ax, color=[teal, blue], width=0.66)
    missing_ax.set(title="Missing values by split", xlabel="Missing (%)", ylabel="")
    missing_ax.legend(frameon=False, fontsize=8)

    ships = summary.loc[summary["segment"].eq("ship_type")].set_index("level")
    wait_groups = ships[["median_h", "p90_h"]].sort_values("p90_h")
    wait_groups.columns = ["Median", "90th percentile"]
    wait_groups.plot.barh(ax=segment_ax, color=[teal, gold], width=0.7)
    segment_ax.set(title="Fit waiting time by ship type", xlabel="Wait (hours)", ylabel="")
    segment_ax.legend(frameon=False, fontsize=8)

    for axis in axes.ravel():
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        axis.set_axisbelow(True)
    fig.savefig(output / "eda_overview.png", dpi=165)
    plt.close(fig)
