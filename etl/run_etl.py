"""Standalone runnable ETL pipeline for NYC Yellow Taxi Fare Prediction (Nov 2025).

Extracts the four heterogeneous data sources:
  1. NYC TLC Yellow Taxi Trip Records (Parquet, ~4.18M rows)
  2. NYC TLC Taxi Zone Lookup Table (CSV, 265 zones)
  3. Open-Meteo Hourly Central Park Weather (CSV, 720 hours)
  4. U.S. OPM Federal Holidays 2025 (CSV, 11 dates)

Transforms:
  - Filters out-of-month records, adds surrogate key `trip_id`
  - Executes 4 many-to-one left joins with row-count verification
  - Applies deterministic validity rules and creates analytical dimensions

Loads:
  - Cleaned & enriched dataset to Parquet (`data/etl_trips_clean.parquet`, gitignored)
  - Analytical star/summary tables to SQLite (`data/nyc_taxi_etl.db`, gitignored):
      * `dim_zones`, `dim_weather`, `dim_holidays`
      * `agg_hourly_metrics`, `agg_borough_metrics`, `agg_ratecode_metrics`,
        `agg_weather_metrics`, `agg_daily_metrics`
      * `fact_trips_sample` (100,000-row stratified/random analytical sample for fast BI / SQL / Dashboard queries)
  - JSON summary (`results/etl_summary.json`) for documentation and slides.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

from taxi_pipeline import (  # noqa: E402
    filter_valid_trips,
    load_and_integrate,
    map_wmo_weather_code,
)


def run_etl(data_dir: Path, results_dir: Path, sample_rows: int = 100_000) -> dict:
    t0 = time.perf_counter()
    print("[ETL] Stage 1: Extract & Integrate 4 data sources...")
    integrated_df, int_stats = load_and_integrate(data_dir)
    print(
        f"      Integrated {int_stats['integrated_rows']:,} trips "
        f"(dropped {int_stats['out_of_month_removed']} non-November rows)."
    )

    print("[ETL] Stage 2: Transform (deterministic validity rules + analytical dimensions)...")
    clean_df, clean_stats = filter_valid_trips(integrated_df)
    print(
        f"      Retained {clean_stats['rows_out']:,} valid trips "
        f"(removed {clean_stats['rows_removed']:,} = {clean_stats['pct_removed']:.2f}%)."
    )

    # Enrich with readable analytical columns (no fitted scalers — safe for EDA/BI)
    clean_df["passenger_count_missing"] = clean_df["passenger_count"].isna().astype(np.int8)
    clean_df["RatecodeID"] = clean_df["RatecodeID"].fillna(99).astype(np.int16)
    clean_df["pickup_hour_of_day"] = clean_df["tpep_pickup_datetime"].dt.hour.astype(np.int8)
    clean_df["pickup_day"] = clean_df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%d")
    clean_df["weekday"] = clean_df["tpep_pickup_datetime"].dt.dayofweek.astype(np.int8)
    clean_df["is_weekend"] = (clean_df["weekday"] >= 5).astype(np.int8)
    clean_df["is_rain"] = (clean_df["precipitation"].fillna(0) > 0).astype(np.int8)
    for side in ("PU", "DO"):
        for col in (f"{side}_Borough", f"{side}_Zone", f"{side}_service_zone"):
            clean_df[col] = clean_df[col].fillna("Unknown").replace({"N/A": "Unknown"})
    clean_df["is_airport_trip"] = (
        clean_df["PU_service_zone"].isin(["Airports", "EWR"])
        | clean_df["DO_service_zone"].isin(["Airports", "EWR"])
    ).astype(np.int8)
    code_map = {c: map_wmo_weather_code(c) for c in clean_df["weather_code"].dropna().unique()}
    clean_df["weather_cat"] = clean_df["weather_code"].map(code_map).fillna("other")

    # Distance bands for BI aggregations
    clean_df["distance_band"] = pd.cut(
        clean_df["trip_distance"],
        bins=[0, 1, 2, 5, 10, 20, 100],
        labels=["0-1 mi", "1-2 mi", "2-5 mi", "5-10 mi", "10-20 mi", "20-100 mi"],
    ).astype(str)

    # Load 1: Parquet sink
    parquet_out = data_dir / "etl_trips_clean.parquet"
    print(f"[ETL] Stage 3a: Load cleaned dataset to Parquet -> {parquet_out.name}")
    clean_df.to_parquet(parquet_out, index=False)

    # Load 2: SQLite analytical warehouse
    db_path = data_dir / "nyc_taxi_etl.db"
    if db_path.exists():
        db_path.unlink()
    print(f"[ETL] Stage 3b: Load star-schema dimensions & aggregates to SQLite -> {db_path.name}")
    conn = sqlite3.connect(db_path)

    # Dimension tables
    pd.read_csv(data_dir / "taxi_zone_lookup.csv").to_sql("dim_zones", conn, index=False)
    pd.read_csv(data_dir / "weather_hourly.csv").to_sql("dim_weather", conn, index=False)
    pd.read_csv(data_dir / "federal_holidays.csv").to_sql("dim_holidays", conn, index=False)

    # Pre-aggregated fact tables (full 3.64M rows)
    agg_hourly = (
        clean_df.groupby(["pickup_hour_of_day", "is_weekend"], as_index=False)
        .agg(
            trip_count=("trip_id", "count"),
            mean_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            mean_distance=("trip_distance", "mean"),
            mean_duration=("duration_min", "mean"),
        )
    )
    agg_hourly.to_sql("agg_hourly_metrics", conn, index=False)

    agg_borough = (
        clean_df.groupby(["PU_Borough", "is_airport_trip"], as_index=False)
        .agg(
            trip_count=("trip_id", "count"),
            mean_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            mean_distance=("trip_distance", "mean"),
            mean_duration=("duration_min", "mean"),
        )
    )
    agg_borough.to_sql("agg_borough_metrics", conn, index=False)

    agg_ratecode = (
        clean_df.groupby("RatecodeID", as_index=False)
        .agg(
            trip_count=("trip_id", "count"),
            mean_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            std_fare=("fare_amount", "std"),
            mean_distance=("trip_distance", "mean"),
            mean_duration=("duration_min", "mean"),
        )
    )
    agg_ratecode.to_sql("agg_ratecode_metrics", conn, index=False)

    agg_weather = (
        clean_df.groupby("weather_cat", as_index=False)
        .agg(
            trip_count=("trip_id", "count"),
            mean_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            mean_distance=("trip_distance", "mean"),
            mean_duration=("duration_min", "mean"),
            mean_speed=("speed_mph", "mean"),
        )
    )
    agg_weather.to_sql("agg_weather_metrics", conn, index=False)

    # Compute true daily total precipitation from the 720-hour weather dimension
    weather_dim = pd.read_csv(data_dir / "weather_hourly.csv")
    weather_dim["pickup_day"] = pd.to_datetime(weather_dim["time"]).dt.strftime("%Y-%m-%d")
    daily_wx_sum = weather_dim.groupby("pickup_day", as_index=False).agg(
        daily_total_precip_in=("precipitation", "sum")
    )

    agg_daily = (
        clean_df.groupby(["pickup_day", "is_holiday"], as_index=False)
        .agg(
            trip_count=("trip_id", "count"),
            mean_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            mean_distance=("trip_distance", "mean"),
            mean_temp_f=("temperature_2m", "mean"),
            mean_hourly_precip=("precipitation", "mean"),
        )
        .merge(daily_wx_sum, on="pickup_day", how="left")
    )
    agg_daily.to_sql("agg_daily_metrics", conn, index=False)

    # Analytical sample fact table (100k rows) for interactive SQL & Streamlit exploration
    sample_cols = [
        "trip_id",
        "pickup_day",
        "pickup_hour_of_day",
        "weekday",
        "is_weekend",
        "is_holiday",
        "PULocationID",
        "DOLocationID",
        "PU_Borough",
        "DO_Borough",
        "is_airport_trip",
        "RatecodeID",
        "passenger_count",
        "passenger_count_missing",
        "trip_distance",
        "distance_band",
        "duration_min",
        "speed_mph",
        "temperature_2m",
        "precipitation",
        "weather_cat",
        "fare_amount",
    ]
    fact_sample = clean_df[sample_cols].sample(
        n=min(sample_rows, len(clean_df)), random_state=42
    )
    fact_sample.to_sql("fact_trips_sample", conn, index=False)

    # Verify SQLite row counts via SQL
    cur = conn.cursor()
    tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    ]
    table_counts = {
        t: int(cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables
    }
    conn.close()

    def records_strict_json(frame: pd.DataFrame) -> list[dict]:
        """Convert DataFrame to list of dicts replacing NaN/Inf with JSON-valid None."""
        cleaned = frame.round(4).replace([np.inf, -np.inf], np.nan)
        return [
            {k: (None if pd.isna(v) else v) for k, v in row.items()}
            for row in cleaned.to_dict(orient="records")
        ]

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "integration": int_stats,
        "cleaning": clean_stats,
        "outputs": {
            "parquet_file": parquet_out.relative_to(REPO_ROOT).as_posix(),
            "parquet_size_mb": round(parquet_out.stat().st_size / (1024 * 1024), 2),
            "sqlite_file": db_path.relative_to(REPO_ROOT).as_posix(),
            "sqlite_size_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
            "sqlite_tables": table_counts,
        },
        "eda_aggregates": {
            "hourly": records_strict_json(agg_hourly),
            "borough": records_strict_json(agg_borough),
            "ratecode": records_strict_json(agg_ratecode),
            "weather": records_strict_json(agg_weather),
            "daily": records_strict_json(agg_daily),
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "etl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[ETL] Completed in {elapsed}s. Summary saved -> {summary_path}")
    return summary


if __name__ == "__main__":
    run_etl(REPO_ROOT / "data", REPO_ROOT / "results")
