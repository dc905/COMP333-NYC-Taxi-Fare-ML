"""Interactive Streamlit Dashboard & Live NYC Yellow Taxi Fare Predictor Demo.

COMP 333 Final Project — Team 10 (Concordia University, Fall 2026)

Combines:
  1. Live Fare Predictor Demo (loads the real trained model bundle from models/)
  2. EDA & ETL Warehouse Explorer (queries SQLite star schema + etl_summary.json)
  3. Model Comparison & Feature Selection Leaderboard (from results/metrics.json)
  4. Verification & Direct LLM Prediction Benchmark Audit
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

st.set_page_config(
    page_title="NYC Taxi Fare ML — COMP 333 Team 10",
    page_icon="🚕",
    layout="wide",
)


@st.cache_resource
def load_model_bundle():
    for fname in ("best_model_bundle.joblib", "compact_lgbm_bundle.joblib"):
        p = REPO_ROOT / "models" / fname
        if p.exists():
            return joblib.load(p)
    return None


@st.cache_data
def load_zones() -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / "data" / "taxi_zone_lookup.csv")
    df["Borough"] = df["Borough"].fillna("Unknown").replace({"N/A": "Unknown"})
    df["Zone"] = df["Zone"].fillna("Unknown").replace({"N/A": "Unknown"})
    df["service_zone"] = df["service_zone"].fillna("Unknown").replace({"N/A": "Unknown"})
    df["label"] = df.apply(lambda r: f"{int(r['LocationID'])} — {r['Borough']}: {r['Zone']}", axis=1)
    return df


@st.cache_data
def load_json_artifact(rel_path: str) -> dict | None:
    p = REPO_ROOT / rel_path
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def predict_single_trip(bundle: dict, trip_row: dict) -> float:
    df = pd.DataFrame([trip_row])
    X = bundle["preprocessor"].transform(df)[bundle["selected_features"]]
    raw = float(bundle["model"].predict(X)[0])
    if bundle["target_space"] == "log1p_usd":
        return float(np.expm1(np.clip(raw, 0.0, 8.0)))
    return max(0.0, raw)


def main() -> None:
    st.title("🚕 NYC Yellow Taxi Fare Prediction — Dashboard & Live Demo")
    st.caption(
        "COMP 333 (Data Analytics) · Concordia University · Team 10 "
        "(Yassin Khanji, Adam Sleiman, Diego Chidiac, Mamadou Camara, Bangxian Zhang, Brandon Dean Hakong)"
    )

    metrics = load_json_artifact("results/metrics.json")
    etl = load_json_artifact("results/etl_summary.json")
    bundle = load_model_bundle()
    zones_df = load_zones()

    # Top KPI banner
    if metrics:
        w = metrics["winner"]
        tg = metrics["verification"]["temporal_generalization"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Winning Model (Val)", w["name"].split("(")[0].strip())
        c2.metric("Held-Out Test RMSE", f"${w['test']['rmse']:.3f}")
        c3.metric("Held-Out Test MAE", f"${w['test']['mae']:.3f}")
        c4.metric("Test R²", f"{w['test']['r2']:.4f}")
        c5.metric("Future Week RMSE", f"${tg['temporal_test']['rmse']:.3f}", f"{tg['delta_pct']:+.1f}% vs random")

    tab_demo, tab_eda, tab_models, tab_verify = st.tabs(
        [
            "🎯 Live Fare Predictor Demo",
            "📊 EDA & ETL Warehouse",
            "🤖 Models & Feature Selection",
            "🛡️ Verification & LLM Benchmark",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE FARE PREDICTOR DEMO
    # ------------------------------------------------------------------
    with tab_demo:
        st.subheader("Predict a November 2025 NYC Yellow Taxi Fare")
        if bundle is None:
            st.warning(
                "No trained model bundle found in `models/`. Run "
                "`python scripts/run_modeling_and_verification.py` first to train and save the model."
            )
        else:
            val_rmse = bundle.get("metrics_val", {}).get("rmse")
            test_rmse = bundle.get("metrics_test", {}).get("rmse")
            val_txt = f"Validation RMSE: **${val_rmse:.3f}**, " if val_rmse is not None else ""
            test_txt = f"Held-out Test RMSE: **${test_rmse:.3f}**" if test_rmse is not None else ""
            st.info(f"Loaded model: **{bundle['winner_name']}** ({val_txt}{test_txt})")

            col_a, col_b, col_c = st.columns(3)
            zone_labels = zones_df["label"].tolist()
            default_pu = next((i for i, s in enumerate(zone_labels) if s.startswith("161 —")), 0)  # Midtown Center
            default_do = next((i for i, s in enumerate(zone_labels) if s.startswith("132 —")), 1)  # JFK Airport

            with col_a:
                pu_label = st.selectbox("Pickup Zone", zone_labels, index=default_pu)
                do_label = st.selectbox("Dropoff Zone", zone_labels, index=default_do)
                rate_map = {
                    "1 — Standard metered rate": 1,
                    "2 — JFK flat fare ($70)": 2,
                    "3 — Newark Airport": 3,
                    "4 — Nassau or Westchester": 4,
                    "5 — Negotiated fare": 5,
                    "99 — Unknown / incomplete record": 99,
                }
                rate_label = st.selectbox("TLC Rate Code", list(rate_map.keys()), index=0)
                rate_code = rate_map[rate_label]
                is_incomplete_record = st.checkbox(
                    "Incomplete TLC record (passenger_count missing)",
                    value=(rate_code == 99),
                    help="Matches the 24.27% payment_type=0 TLC block where passenger_count & RatecodeID are null.",
                )

            with col_b:
                trip_distance = st.slider("Trip Distance (miles)", 0.2, 40.0, 3.5, 0.1)
                duration_min = st.slider("Trip Duration (minutes)", 1.0, 120.0, 16.0, 0.5)
                passenger_count = st.slider("Passengers", 1, 6, 1)
                vendor_id = st.radio("Vendor ID", [2, 1], horizontal=True)

            with col_c:
                day_of_nov = st.slider("Day of November 2025", 1, 30, 14)
                pickup_hour = st.slider("Pickup Hour (0–23)", 0, 23, 17)
                temp_f = st.slider("Temperature (°F, Central Park)", 25.0, 75.0, 52.0, 0.5)
                weather_choice = st.selectbox(
                    "Weather Condition",
                    ["Clear (code 0)", "Cloudy (code 2)", "Drizzle (code 51)", "Rain (code 61)", "Snow (code 71)"],
                )

            pu_row = zones_df.loc[zones_df["label"] == pu_label].iloc[0]
            do_row = zones_df.loc[zones_df["label"] == do_label].iloc[0]
            wx_code_map = {
                "Clear (code 0)": (0, 0.0, 0.0, 0.0),
                "Cloudy (code 2)": (2, 0.0, 0.0, 0.0),
                "Drizzle (code 51)": (51, 0.02, 0.02, 0.0),
                "Rain (code 61)": (61, 0.15, 0.15, 0.0),
                "Snow (code 71)": (71, 0.10, 0.0, 0.5),
            }
            w_code, precip, rain_v, snow_v = wx_code_map[weather_choice]
            pickup_ts = pd.Timestamp(year=2025, month=11, day=day_of_nov, hour=pickup_hour, minute=15)
            dropoff_ts = pickup_ts + pd.Timedelta(minutes=duration_min)
            is_holiday = 1 if day_of_nov in (11, 27) else 0

            trip_row = {
                "VendorID": vendor_id,
                "tpep_pickup_datetime": pickup_ts,
                "tpep_dropoff_datetime": dropoff_ts,
                "passenger_count": np.nan if is_incomplete_record else float(passenger_count),
                "trip_distance": float(trip_distance),
                "RatecodeID": np.nan if is_incomplete_record else float(rate_code),
                "store_and_fwd_flag": "N",
                "PULocationID": int(pu_row["LocationID"]),
                "DOLocationID": int(do_row["LocationID"]),
                "PU_Borough": pu_row["Borough"],
                "PU_Zone": pu_row["Zone"],
                "PU_service_zone": pu_row["service_zone"],
                "DO_Borough": do_row["Borough"],
                "DO_Zone": do_row["Zone"],
                "DO_service_zone": do_row["service_zone"],
                "temperature_2m": float(temp_f),
                "relative_humidity_2m": 58.0,
                "precipitation": float(precip),
                "rain": float(rain_v),
                "snowfall": float(snow_v),
                "weather_code": float(w_code),
                "wind_speed_10m": 8.5,
                "is_holiday": is_holiday,
            }

            pred_usd = predict_single_trip(bundle, trip_row)
            avg_speed = trip_distance / (duration_min / 60.0)
            # Standard NYC meter reference ($3.00 base + $3.50/mi + ~$0.35/min slow-traffic allowance)
            meter_rule_ref = 70.0 if rate_code == 2 else (3.00 + 3.50 * trip_distance + 0.35 * duration_min)

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Metered Fare", f"${pred_usd:.2f}")
            r2.metric("Average Trip Speed", f"{avg_speed:.1f} mph")
            r3.metric("Simple Meter Heuristic Ref", f"${meter_rule_ref:.2f}", f"Diff: ${pred_usd - meter_rule_ref:+.2f}")
            st.caption(
                "Note: Predicts `fare_amount` only (excludes tips, tolls, MTA tax, and surcharges, which are blocked as post-trip leakage)."
            )

    # ------------------------------------------------------------------
    # TAB 2: EDA & ETL WAREHOUSE
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("ETL Pipeline & Exploratory Data Analysis")
        if etl:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Raw TLC Trips", f"{etl['integration']['raw_rows']:,}")
            e2.metric("Integrated Nov Trips", f"{etl['integration']['integrated_rows']:,}")
            e3.metric("Valid Cleaned Trips", f"{etl['cleaning']['rows_out']:,}")
            e4.metric("Removed Impossible Trips", f"{etl['cleaning']['pct_removed']:.2f}%")

            fig1 = REPO_ROOT / "results" / "figures" / "01_eda_fare_and_distance.png"
            fig2 = REPO_ROOT / "results" / "figures" / "02_eda_temporal_weather_airport.png"
            if fig1.exists():
                st.image(str(fig1), caption="Fare distribution, log transform, and distance relationship", use_container_width=True)
            if fig2.exists():
                st.image(str(fig2), caption="Temporal, holiday, borough/airport, and weather patterns", use_container_width=True)

            db_path = REPO_ROOT / "data" / "nyc_taxi_etl.db"
            if db_path.exists():
                st.markdown("#### Live SQL Query on ETL SQLite Warehouse (`data/nyc_taxi_etl.db`)")
                default_sql = (
                    "SELECT PU_Borough, is_airport_trip, trip_count, "
                    "ROUND(mean_fare, 2) AS mean_fare, ROUND(mean_distance, 2) AS mean_miles "
                    "FROM agg_borough_metrics ORDER BY trip_count DESC LIMIT 10;"
                )
                query = st.text_area("SQL Query (read-only)", value=default_sql, height=90)
                if st.button("Run SQL Query"):
                    conn = None
                    try:
                        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
                        res_df = pd.read_sql_query(query, conn)
                        st.dataframe(res_df, use_container_width=True)
                    except Exception as exc:
                        st.error(f"SQL Error: {exc}")
                    finally:
                        if conn is not None:
                            conn.close()

    # ------------------------------------------------------------------
    # TAB 3: MODELS & FEATURE SELECTION
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("Model Comparison & Feature Selection")
        if metrics:
            rows = []
            for m in metrics["models"]:
                rows.append(
                    {
                        "Model": m["name"],
                        "Target Space": m["target_space"],
                        "Val RMSE ($)": m["val"]["rmse"],
                        "Test RMSE ($)": m["test"]["rmse"],
                        "Test MAE ($)": m["test"]["mae"],
                        "Test R²": m["test"]["r2"],
                        "Train RMSE ($)": m["train"]["rmse"],
                        "Fit Time (s)": m["fit_seconds"],
                    }
                )
            st.dataframe(
                pd.DataFrame(rows).sort_values("Val RMSE ($)"),
                use_container_width=True,
                hide_index=True,
            )

            c_left, c_right = st.columns(2)
            f3 = REPO_ROOT / "results" / "figures" / "03_feature_selection.png"
            f4 = REPO_ROOT / "results" / "figures" / "04_model_comparison.png"
            if f4.exists():
                c_left.image(str(f4), use_container_width=True)
            if f3.exists():
                c_right.image(str(f3), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: VERIFICATION & DIRECT LLM BENCHMARK
    # ------------------------------------------------------------------
    with tab_verify:
        st.subheader("Verification Suite & Direct LLM Prediction Benchmark")
        if metrics:
            la = metrics["leakage_audit"]
            st.markdown("#### Programmatic Leakage Audit")
            st.success(
                f"Split before fit: **{la['split_before_fit']}** · "
                f"Disjoint `trip_id` across splits: **{la['train_val_test_trip_id_disjoint']}** · "
                f"Bill/target columns in `X`: **{la['leakage_columns_in_X']}** · "
                f"Scaler fitted on `train_sub` only: **{la['scaler_fitted_on_train_only_verified']}**"
            )

            f5 = REPO_ROOT / "results" / "figures" / "05_verification_segments.png"
            f6 = REPO_ROOT / "results" / "figures" / "06_verification_residuals_temporal.png"
            f7 = REPO_ROOT / "results" / "figures" / "07_direct_llm_comparison.png"
            if f5.exists():
                st.image(str(f5), use_container_width=True)
            if f6.exists():
                st.image(str(f6), use_container_width=True)

            st.markdown("#### Error Breakdown by TLC RatecodeID")
            st.dataframe(
                pd.DataFrame(metrics["verification"]["segment_errors"]["ratecode_label"]),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Trained Pipeline vs. Direct LLM Prediction (30 Held-Out Trips)")
            if f7.exists():
                st.image(str(f7), use_container_width=True)


if __name__ == "__main__":
    main()
