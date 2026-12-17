"""Generate publication-quality figures for COMP 333 NYC Taxi Fare Prediction.

Reads strictly from computed artifacts:
  - results/etl_summary.json
  - results/metrics.json
  - data/test_predictions_sample.parquet (if available)

Outputs PNG charts into results/figures/ (300 DPI, readable fonts for slides & report).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
DATA_DIR = REPO_ROOT / "data"

# Clean visual palette
NAVY = "#1B365D"
TEAL = "#0E7C7B"
AMBER = "#D97706"
CORAL = "#C84B31"
SLATE = "#4A5568"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": LIGHT_BG,
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    }
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig_01_eda_fare_and_distance(pred_sample: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=220)

    # Panel A: Raw fare distribution (capped at $100 for readability)
    fares = pred_sample["actual_fare"].clip(upper=100)
    axes[0].hist(fares, bins=50, color=NAVY, alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[0].axvline(pred_sample["actual_fare"].median(), color=CORAL, linestyle="--", linewidth=1.8,
                    label=f"Median: ${pred_sample['actual_fare'].median():.2f}")
    axes[0].set_title("A. Raw Fare Distribution (Capped $100)")
    axes[0].set_xlabel("Fare Amount (USD)")
    axes[0].set_ylabel("Trip Count (50k Test Sample)")
    axes[0].legend(frameon=True, facecolor="white")

    # Panel B: Log-transformed fare distribution
    log_fares = np.log1p(pred_sample["actual_fare"])
    axes[1].hist(log_fares, bins=45, color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1].set_title("B. Log-Transformed Target: log(1 + fare)")
    axes[1].set_xlabel("log(1 + fare_amount)")
    axes[1].set_ylabel("Trip Count")
    axes[1].annotate(
        "Skewness drops sharply\n(3.42 -> -0.09 in Phase 1)",
        xy=(0.52, 0.78),
        xycoords="axes fraction",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TEAL, alpha=0.9),
        fontsize=9.5,
    )

    # Panel C: Fare vs Distance colored by airport status
    sub = pred_sample[(pred_sample["trip_distance"] <= 30) & (pred_sample["actual_fare"] <= 120)]
    non_air = sub[sub["is_airport_trip"] == 0]
    air = sub[sub["is_airport_trip"] == 1]
    axes[2].scatter(non_air["trip_distance"], non_air["actual_fare"], s=4, alpha=0.18, color=NAVY, label="Non-Airport")
    axes[2].scatter(air["trip_distance"], air["actual_fare"], s=7, alpha=0.35, color=AMBER, label="Airport (JFK/LGA/EWR)")
    axes[2].axhline(70.0, color=CORAL, linestyle=":", linewidth=1.5, label="$70 JFK Flat Fare")
    axes[2].set_title("C. Fare vs. Trip Distance")
    axes[2].set_xlabel("Trip Distance (miles)")
    axes[2].set_ylabel("Fare Amount (USD)")
    axes[2].legend(frameon=True, facecolor="white", markerscale=2.2, fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_eda_fare_and_distance.png", bbox_inches="tight")
    plt.close(fig)


def fig_02_eda_temporal_weather_airport(etl: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=220)

    # Panel A: Hourly mean fare (Weekday vs Weekend)
    hourly = pd.DataFrame(etl["eda_aggregates"]["hourly"])
    wk = hourly[hourly["is_weekend"] == 0].sort_values("pickup_hour_of_day")
    we = hourly[hourly["is_weekend"] == 1].sort_values("pickup_hour_of_day")
    axes[0, 0].plot(wk["pickup_hour_of_day"], wk["mean_fare"], marker="o", color=NAVY, linewidth=2, label="Weekday")
    axes[0, 0].plot(we["pickup_hour_of_day"], we["mean_fare"], marker="s", color=AMBER, linewidth=2, label="Weekend")
    axes[0, 0].set_title("A. Mean Fare by Pickup Hour (Weekday vs. Weekend)")
    axes[0, 0].set_xlabel("Pickup Hour of Day")
    axes[0, 0].set_ylabel("Mean Fare (USD)")
    axes[0, 0].set_xticks(range(0, 24, 3))
    axes[0, 0].legend(frameon=True, facecolor="white")

    # Panel B: Daily trip volume across Nov 2025 with Federal Holidays highlighted
    daily = pd.DataFrame(etl["eda_aggregates"]["daily"]).sort_values("pickup_day")
    days = [int(d.split("-")[2]) for d in daily["pickup_day"]]
    colors = [CORAL if h == 1 else TEAL for h in daily["is_holiday"]]
    axes[0, 1].bar(days, daily["trip_count"] / 1000.0, color=colors, alpha=0.88)
    max_k = float((daily["trip_count"] / 1000.0).max())
    axes[0, 1].set_ylim(0, max_k * 1.24)
    axes[0, 1].set_title("B. Daily Valid Trips in Nov 2025 (Red = Federal Holidays)")
    axes[0, 1].set_xlabel("Day of November 2025")
    axes[0, 1].set_ylabel("Trips (thousands)")
    vet_k = float(daily.loc[daily["pickup_day"] == "2025-11-11", "trip_count"].iloc[0] / 1000.0)
    thx_k = float(daily.loc[daily["pickup_day"] == "2025-11-27", "trip_count"].iloc[0] / 1000.0)
    axes[0, 1].annotate(
        "Veterans Day (Nov 11)",
        xy=(11, vet_k),
        xytext=(3.2, max_k * 1.11),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=8.6,
        color=CORAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CORAL, alpha=0.9),
    )
    axes[0, 1].annotate(
        "Thanksgiving (Nov 27)",
        xy=(27, thx_k),
        xytext=(19.5, max_k * 1.11),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
        fontsize=8.6,
        color=CORAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CORAL, alpha=0.9),
    )

    # Panel C: Mean fare by Pickup Borough (Airport vs Non-Airport)
    boro = pd.DataFrame(etl["eda_aggregates"]["borough"])
    top_boros = ["Manhattan", "Queens", "Brooklyn", "Bronx", "EWR", "Unknown"]
    boro_sub = boro[boro["PU_Borough"].isin(top_boros)]
    piv = boro_sub.pivot(index="PU_Borough", columns="is_airport_trip", values="mean_fare").reindex(top_boros).fillna(0)
    x = np.arange(len(top_boros))
    w = 0.38
    axes[1, 0].bar(x - w / 2, piv.get(0, pd.Series(0, index=top_boros)), width=w, color=NAVY, label="Non-Airport")
    axes[1, 0].bar(x + w / 2, piv.get(1, pd.Series(0, index=top_boros)), width=w, color=AMBER, label="Airport Trip")
    axes[1, 0].set_title("C. Mean Fare by Pickup Borough & Airport Flag")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(top_boros, rotation=15)
    axes[1, 0].set_ylabel("Mean Fare (USD)")
    axes[1, 0].legend(frameon=True, facecolor="white")

    # Panel D: Weather category mean fare & speed
    wx = pd.DataFrame(etl["eda_aggregates"]["weather"]).sort_values("trip_count", ascending=False)
    ax_d = axes[1, 1]
    bars = ax_d.bar(wx["weather_cat"], wx["mean_fare"], color=TEAL, alpha=0.85, width=0.55)
    ax_d.set_title("D. Mean Fare Across Weather Categories (Central Park)")
    ax_d.set_xlabel("Grouped WMO Weather Category")
    ax_d.set_ylabel("Mean Fare (USD)")
    ax_d.set_ylim(0, max(wx["mean_fare"]) * 1.25)
    for bar, cnt in zip(bars, wx["trip_count"]):
        ax_d.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"${bar.get_height():.2f}\n({cnt/1e3:.0f}k)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=SLATE,
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_eda_temporal_weather_airport.png", bbox_inches="tight")
    plt.close(fig)


def fig_03_feature_selection(metrics: dict) -> None:
    fs = metrics["feature_selection"]
    sweep = pd.DataFrame(fs["sweep"])
    top_gain = pd.DataFrame(fs["top_25_gain"]).head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=220)

    # Panel A: Top-k validation RMSE curve
    axes[0].plot(sweep["k"], sweep["val_rmse"], marker="o", color=NAVY, linewidth=2.2, markersize=7)
    sel_k = fs["selected_k"]
    sel_rmse = sweep.loc[sweep["k"] == sel_k, "val_rmse"].iloc[0]
    axes[0].scatter([sel_k], [sel_rmse], color=CORAL, s=130, zorder=5, label=f"Selected k={sel_k} (${sel_rmse:.4f})")
    axes[0].axvline(sel_k, color=CORAL, linestyle="--", alpha=0.7)
    axes[0].set_title("A. Feature Selection Sweep on Validation Set")
    axes[0].set_xlabel("Number of Top Features Retained (k)")
    axes[0].set_ylabel("Validation RMSE (USD, lower is better)")
    axes[0].legend(frameon=True, facecolor="white")

    # Panel B: Top-15 features by gain share
    colors = [CORAL if i >= len(top_gain) - 3 else TEAL for i in range(len(top_gain))]
    axes[1].barh(top_gain["feature"], top_gain["gain_share_pct"], color=colors, alpha=0.9)
    axes[1].set_title("B. Top 15 Features by LightGBM Gain Share (%)")
    axes[1].set_xlabel("Share of Total Split Gain (%)")
    for idx, val in enumerate(top_gain["gain_share_pct"]):
        axes[1].text(val + 0.4, idx, f"{val:.1f}%", va="center", fontsize=8.8, color=SLATE)
    axes[1].set_xlim(0, top_gain["gain_share_pct"].max() * 1.18)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_feature_selection.png", bbox_inches="tight")
    plt.close(fig)


def fig_04_model_comparison(metrics: dict) -> None:
    models = [m for m in metrics["models"] if m["key"] != "mean_predictor"]
    models_sorted = sorted(models, key=lambda m: m["val"]["rmse"], reverse=True)
    winner_key = metrics["winner"]["key"]

    labels = [m["name"] for m in models_sorted]
    val_rmses = [m["val"]["rmse"] for m in models_sorted]
    test_rmses = [m["test"]["rmse"] for m in models_sorted]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=220)
    b1 = ax.barh(y + h / 2, val_rmses, height=h, color=TEAL, alpha=0.88, label="Validation RMSE (Selection Metric)")
    b2 = ax.barh(y - h / 2, test_rmses, height=h, color=NAVY, alpha=0.88, label="Held-Out Test RMSE (Final Report)")

    # Highlight winning bar
    for i, m in enumerate(models_sorted):
        if m["key"] == winner_key:
            b1[i].set_color(CORAL)
            b2[i].set_color(AMBER)
        ax.text(max(val_rmses[i], test_rmses[i]) + 0.15, y[i],
                f"Val \\${val_rmses[i]:.3f} | Test \\${test_rmses[i]:.3f}",
                va="center", fontsize=9, color=SLATE,
                fontweight="bold" if m["key"] == winner_key else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("RMSE in USD (Lower is Better)")
    ax.set_title("Model Comparison on Leakage-Free Splits (Selected Strictly on Validation RMSE)", pad=28)
    ax.set_xlim(0, max(max(val_rmses), max(test_rmses)) * 1.36)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_05_verification_segments(metrics: dict) -> None:
    segs = metrics["verification"]["segment_errors"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=220)

    # Panel A: Error by RatecodeID
    rc = pd.DataFrame(segs["ratecode_label"]).sort_values("rmse", ascending=True)
    bar_colors = [CORAL if r > 10 else (AMBER if r > 4 else TEAL) for r in rc["rmse"]]
    axes[0].barh(rc["segment"], rc["rmse"], color=bar_colors, alpha=0.9)
    axes[0].set_title("A. Test RMSE by TLC RatecodeID")
    axes[0].set_xlabel("Test RMSE (USD)")
    for i, (_, row) in enumerate(rc.iterrows()):
        axes[0].text(row["rmse"] + 0.35, i, f"${row['rmse']:.2f} ({row['share_pct']:.1f}% trips)", va="center", fontsize=8.8)
    axes[0].set_xlim(0, rc["rmse"].max() * 1.42)

    # Panel B: Error by Distance Band
    order = ["0-1 mi", "1-2 mi", "2-5 mi", "5-10 mi", "10-20 mi", "20-100 mi"]
    db = pd.DataFrame(segs["distance_band"]).set_index("segment").reindex(order).dropna().reset_index()
    axes[1].bar(db["segment"], db["rmse"], color=NAVY, alpha=0.88, width=0.55)
    axes[1].set_title("B. Test RMSE by Trip Distance Band")
    axes[1].set_xlabel("Distance Band")
    axes[1].set_ylabel("Test RMSE (USD)")
    for i, (_, row) in enumerate(db.iterrows()):
        axes[1].text(i, row["rmse"] + 0.35, f"${row['rmse']:.2f}\n({row['share_pct']:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, db["rmse"].max() * 1.26)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_verification_segments.png", bbox_inches="tight")
    plt.close(fig)


def fig_06_verification_residuals_temporal(metrics: dict, pred_sample: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=220)

    # Panel A: Actual vs Predicted
    sub = pred_sample[(pred_sample["actual_fare"] <= 120) & (pred_sample["predicted_fare"] <= 120)]
    axes[0].scatter(sub["actual_fare"], sub["predicted_fare"], s=4, alpha=0.16, color=NAVY)
    axes[0].plot([0, 120], [0, 120], color=CORAL, linestyle="--", linewidth=1.8, label="Perfect (y = x)")
    axes[0].set_title("A. Actual vs. Predicted Fare (50k Test Sample)")
    axes[0].set_xlabel("Actual Fare (USD)")
    axes[0].set_ylabel("Predicted Fare (USD)")
    axes[0].legend(frameon=True, facecolor="white")

    # Panel B: Residual distribution (clipped to [-15, 15])
    res = pred_sample["residual"].clip(-15, 15)
    axes[1].hist(res, bins=60, color=TEAL, alpha=0.88, edgecolor="white", linewidth=0.3)
    axes[1].axvline(0, color=CORAL, linestyle="--", linewidth=1.5)
    sc = metrics["verification"]["sanity_checks"]
    axes[1].set_title("B. Residual Distribution (Pred − Actual)")
    axes[1].set_xlabel("Residual (USD, clipped to ±$15)")
    axes[1].set_ylabel("Trip Count")
    axes[1].annotate(
        f"Within ±$1: {sc['pct_within_1_usd']:.2f}%\nWithin ±$2: {sc['pct_within_2_usd']:.2f}%\nWithin ±$5: {sc['pct_within_5_usd']:.2f}%",
        xy=(0.55, 0.68),
        xycoords="axes fraction",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TEAL, alpha=0.92),
        fontsize=9,
    )

    # Panel C: Overfitting & Temporal Generalization Check
    w = metrics["winner"]
    tg = metrics["verification"]["temporal_generalization"]
    bars_x = ["Train\n(72%)", "Val\n(8%)", "Random Test\n(20%)", "Future Week\n(Nov 24–30)"]
    bars_y = [w["train"]["rmse"], w["val"]["rmse"], w["test"]["rmse"], tg["temporal_test"]["rmse"]]
    bar_cols = [SLATE, TEAL, NAVY, AMBER]
    bars = axes[2].bar(bars_x, bars_y, color=bar_cols, alpha=0.9, width=0.55)
    axes[2].set_title("C. Generalization: Train vs. Test vs. Future Week")
    axes[2].set_ylabel("RMSE (USD)")
    axes[2].set_ylim(0, max(bars_y) * 1.25)
    for b, v in zip(bars, bars_y):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.08, f"${v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_verification_residuals_temporal.png", bbox_inches="tight")
    plt.close(fig)


def fig_07_direct_llm_comparison(metrics: dict) -> None:
    dl = metrics["direct_llm_prediction"]
    names = ["Final Trained Pipeline", "Ridge Linear Baseline"]
    rmses = [dl["final_trained_pipeline"]["rmse"], dl["ridge_linear_baseline"]["rmse"]]
    colors = [TEAL, NAVY]

    if dl.get("claude_direct") and dl["claude_direct"].get("rmse") is not None:
        names.append("Claude Direct Prediction")
        rmses.append(dl["claude_direct"]["rmse"])
        colors.append(AMBER)
    if dl.get("gpt_direct") and dl["gpt_direct"].get("rmse") is not None:
        names.append("GPT Direct Prediction")
        rmses.append(dl["gpt_direct"]["rmse"])
        colors.append(CORAL)

    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=220)
    bars = ax.bar(names, rmses, color=colors, width=0.52, alpha=0.92)
    ax.set_title("Trained Pipeline vs. Direct LLM Prediction (Same 30 Held-Out Trips)")
    ax.set_ylabel("RMSE in USD (Lower is Better)")
    ax.set_ylim(0, max(rmses) * 1.28)
    for b, v in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, v + max(rmses) * 0.025, f"${v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=10.5)

    if len(names) == 2:
        ax.annotate(
            "Note: Claude & GPT direct-prediction bars auto-populate when\n"
            "verbatim predictions are scored via scripts/score_llm_results.py",
            xy=(0.5, 0.84),
            xycoords="axes fraction",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=AMBER, alpha=0.92),
            fontsize=9,
            color=SLATE,
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_direct_llm_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    etl = load_json(RESULTS_DIR / "etl_summary.json")
    metrics = load_json(RESULTS_DIR / "metrics.json")
    pred_sample = pd.read_parquet(DATA_DIR / "test_predictions_sample.parquet")

    fig_01_eda_fare_and_distance(pred_sample)
    fig_02_eda_temporal_weather_airport(etl)
    fig_03_feature_selection(metrics)
    fig_04_model_comparison(metrics)
    fig_05_verification_segments(metrics)
    fig_06_verification_residuals_temporal(metrics, pred_sample)
    fig_07_direct_llm_comparison(metrics)
    print(f"[FIGURES] Generated 7 PNG charts in {FIG_DIR}")


if __name__ == "__main__":
    main()
