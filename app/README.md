# NYC Taxi Fare Dashboard & Live Prediction Demo (`app/`)

This Streamlit application provides both the **EDA / ETL Analytics Dashboard** and the **Live Fare Prediction Demo** for our 10-minute COMP 333 presentation.

## Prerequisites

1. Download `yellow_tripdata_2025-11.parquet` into `data/` (see root [README.md](../README.md)).
2. Run the ETL pipeline and model training once so `data/nyc_taxi_etl.db`, `results/metrics.json`, `results/figures/`, and `models/best_model_bundle.joblib` exist:
   ```bash
   python etl/run_etl.py
   python scripts/run_modeling_and_verification.py
   python scripts/generate_figures.py
   ```

## Run Locally

From the repository root:

```bash
streamlit run app/app.py
```

Then open the local URL printed by Streamlit (default: `http://localhost:8501`).

## Demo Walkthrough (2 minutes during presentation)

1. **Live Fare Predictor Demo tab:** Pick a standard Manhattan trip (e.g., Midtown Center → SoHo, 2.5 mi, 14 min, Ratecode 1) vs. a JFK airport trip (Midtown → JFK, 17 mi, 45 min, Ratecode 2) to show how the trained model reproduces both metered fares and the $70 flat airport rate without using post-trip bill columns.
2. **EDA & ETL Warehouse tab:** Run a live SQL query against `data/nyc_taxi_etl.db` (`agg_borough_metrics` or `fact_trips_sample`).
3. **Models & Verification tabs:** Show the validation-selected model leaderboard, segment errors (Ratecode 1 vs. negotiated Ratecode 5), and leakage audit.
