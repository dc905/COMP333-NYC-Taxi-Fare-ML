"""Score verbatim Claude and GPT outputs for:
  1. Section 3: Direct LLM Prediction on the frozen 30 held-out test trips
  2. Section 4: Dataset-Awareness Check on the frozen 5 masked test rows

Hardened validation:
  - Enforces strict trip_id uniqueness and exact 1-to-1 set equality with ground truth
  - Strips `$`, commas, and whitespace before numeric parsing; rejects NaNs/infs
  - Reports per-column exact matches (separating meter-derivable `fare_amount` from
    unpredictable `tip_amount` and `total_amount`) so rule-based fare math is not
    conflated with exact record memorization.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from taxi_pipeline import compute_regression_metrics  # noqa: E402


def parse_usd_series(series: pd.Series, col_name: str, file_name: str) -> np.ndarray:
    """Parse USD values safely, stripping leading `$`, commas, and whitespace."""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    vals = pd.to_numeric(cleaned, errors="coerce")
    if vals.isna().any() or not np.isfinite(vals.to_numpy()).all():
        bad_n = int(vals.isna().sum())
        raise ValueError(f"{file_name}: column '{col_name}' contains {bad_n} non-numeric/NaN values.")
    return vals.to_numpy(dtype=np.float64)


def validate_trip_ids(df: pd.DataFrame, truth_df: pd.DataFrame, file_name: str) -> None:
    if not df["trip_id"].is_unique:
        dups = df.loc[df["trip_id"].duplicated(), "trip_id"].tolist()
        raise ValueError(f"{file_name}: duplicate trip_id(s) detected: {dups}")
    got = set(df["trip_id"].astype(int).tolist())
    expected = set(truth_df["trip_id"].astype(int).tolist())
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise ValueError(f"{file_name}: trip_id mismatch (missing={missing[:5]}, extra={extra[:5]})")


def score_direct_file(truth_df: pd.DataFrame, pred_path: Path, label: str) -> dict | None:
    if not pred_path.exists():
        print(f"[SKIP] {label}: {pred_path.name} not found yet.")
        return None
    pred_df = pd.read_csv(pred_path)
    if not {"trip_id", "predicted_fare_usd"}.issubset(pred_df.columns):
        raise ValueError(f"{pred_path.name} must have columns: trip_id,predicted_fare_usd")
    validate_trip_ids(pred_df, truth_df, pred_path.name)

    pred_df = pred_df.copy()
    pred_df["predicted_fare_usd"] = parse_usd_series(
        pred_df["predicted_fare_usd"], "predicted_fare_usd", pred_path.name
    )
    merged = truth_df.merge(pred_df[["trip_id", "predicted_fare_usd"]], on="trip_id", how="inner")

    m = compute_regression_metrics(
        merged["actual_fare_amount"].to_numpy(),
        merged["predicted_fare_usd"].to_numpy(),
    )
    merged["abs_err"] = np.abs(merged["predicted_fare_usd"] - merged["actual_fare_amount"])
    worst = (
        merged.sort_values("abs_err", ascending=False)
        .head(3)[
            [
                "trip_id",
                "RatecodeID",
                "trip_distance",
                "duration_min",
                "actual_fare_amount",
                "predicted_fare_usd",
                "abs_err",
            ]
        ]
        .round(2)
    )
    # Missing rate codes in the frozen trips must be JSON null, not NaN.
    worst = worst.astype(object).where(worst.notna(), None)
    res = {**m, "worst_3_trips": worst.to_dict(orient="records")}
    print(f"[SCORED] {label}: RMSE=${m['rmse']:.4f}, MAE=${m['mae']:.4f}, R²={m['r2']:.4f}")
    return res


def score_awareness_file(truth_df: pd.DataFrame, guess_path: Path, label: str) -> dict | None:
    if not guess_path.exists():
        print(f"[SKIP] {label}: {guess_path.name} not found yet.")
        return None
    guess_df = pd.read_csv(guess_path)
    cols = ["fare_amount", "tip_amount", "total_amount"]
    if not {"trip_id", *cols}.issubset(guess_df.columns):
        raise ValueError(
            f"{guess_path.name} must have columns: trip_id,fare_amount,tip_amount,total_amount"
        )
    validate_trip_ids(guess_df, truth_df, guess_path.name)

    guess_df = guess_df.copy()
    for c in cols:
        guess_df[c] = parse_usd_series(guess_df[c], c, guess_path.name)

    merged = truth_df[["trip_id"] + cols].merge(
        guess_df[["trip_id"] + cols], on="trip_id", suffixes=("_true", "_guess")
    )

    exact_by_col: dict[str, int] = {}
    col_mae: dict[str, float] = {}
    for c in cols:
        diff = np.abs(merged[f"{c}_guess"].to_numpy() - merged[f"{c}_true"].to_numpy())
        exact_by_col[c] = int((diff <= 0.01).sum())
        col_mae[c] = round(float(diff.mean()), 2)

    exact_hits = sum(exact_by_col.values())
    # Exact tip matches are a sharper memorization signal than meter-formula fares
    memorization_detected = (exact_by_col["tip_amount"] >= 2) or (exact_hits >= 7)

    res = {
        "exact_matches_out_of_15": exact_hits,
        "exact_matches_by_column": exact_by_col,
        "mae_by_column_usd": col_mae,
        "memorization_detected": memorization_detected,
    }
    print(
        f"[SCORED] {label} awareness: {exact_hits}/15 exact "
        f"(fare={exact_by_col['fare_amount']}/5, tip={exact_by_col['tip_amount']}/5, total={exact_by_col['total_amount']}/5) "
        f"| MAE={col_mae}"
    )
    return res


def main() -> None:
    results_dir = REPO_ROOT / "results"
    metrics_path = results_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    direct_dir = results_dir / "direct_llm_prediction"
    truth_30 = pd.read_csv(direct_dir / "test_trips_30_ground_truth.csv")
    claude_direct = score_direct_file(truth_30, direct_dir / "claude_predictions_30.csv", "Claude Direct")
    gpt_direct = score_direct_file(truth_30, direct_dir / "gpt_predictions_30.csv", "GPT Direct")

    if claude_direct is not None:
        metrics["direct_llm_prediction"]["claude_direct"] = claude_direct
    if gpt_direct is not None:
        metrics["direct_llm_prediction"]["gpt_direct"] = gpt_direct

    aware_dir = results_dir / "dataset_awareness"
    truth_5 = pd.read_csv(aware_dir / "masked_rows_5_ground_truth.csv")
    claude_aware = score_awareness_file(truth_5, aware_dir / "claude_guesses_5.csv", "Claude")
    gpt_aware = score_awareness_file(truth_5, aware_dir / "gpt_guesses_5.csv", "GPT")

    if claude_aware is not None:
        metrics["dataset_awareness"]["claude_result"] = claude_aware
    if gpt_aware is not None:
        metrics["dataset_awareness"]["gpt_result"] = gpt_aware

    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[UPDATED] {metrics_path}")

    import generate_figures
    generate_figures.fig_07_direct_llm_comparison(metrics)
    print("[UPDATED] results/figures/07_direct_llm_comparison.png")


if __name__ == "__main__":
    main()
