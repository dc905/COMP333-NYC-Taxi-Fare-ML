"""Build the final notebook. Run all cells after rebuilding to save fresh results."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "notebooks" / "COMP_333_-_NYC_Taxi_Modeling.ipynb"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # Title & Overview
    md(
        """
# COMP 333 Final Project — NYC Yellow Taxi Fare Prediction (Final Pipeline)

**Team 10 (Concordia University, Fall 2026):**
Yassin Khanji (`40280971`), Adam Sleiman (`40303726`), Diego Chidiac (`40315295`), Mamadou Camara (`40315009`), Bangxian Zhang (`40241678`), Brandon Dean Hakong (`40283664`).

- **Task:** Regression — predict NYC yellow taxi metered fares (`fare_amount`, USD) from recorded November 2025 trip attributes (post-trip meter-reconstruction scope per Phase 1 Section A).
- **Primary Evaluation Metric:** RMSE in USD (lower is better; MAE and $R^2$ reported alongside).
- **LLMs Compared:** Claude (`Sonnet-5.5 / Opus-5.5`) and GPT (`GPT-6 chat / 6.2-sol`).
We compare each preparation stage with the same raw Ridge model. We then train the final Random Forest and compare its predictions with both LLMs on 30 held-out trips.
"""
    )

    # Section 0: Setup (Colab + Local compatible, zero local path leaks)
    md("## 0. Setup & Environment (Colab & Local Compatible)")
    code(
        """
import gc
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path


warnings.filterwarnings("ignore", category=FutureWarning)
print("Importing libraries...", flush=True)
import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

# Auto-detect repository root (works locally and in Google Colab)
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Use an isolated checkout so a previous Colab session cannot supply stale CSVs.
    import tempfile
    REPO_ROOT = Path(tempfile.mkdtemp(prefix="taxi-")) / "COMP333-NYC-Taxi-Fare-ML"
    subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", "--branch", "main",
         "https://github.com/dc905/COMP333-NYC-Taxi-Fare-ML.git", str(REPO_ROOT)],
        check=True, timeout=120, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
else:
    cwd = Path.cwd()
    REPO_ROOT = cwd.parent if cwd.name == "notebooks" else cwd

DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

# Download November 2025 TLC Yellow Taxi Parquet (71.13 MB / 67.84 MiB, gitignored)
TRIP_PARQUET = DATA_DIR / "yellow_tripdata_2025-11.parquet"
if not TRIP_PARQUET.exists() or TRIP_PARQUET.stat().st_size < 50_000_000:
    url = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet"
    tmp_path = TRIP_PARQUET.with_suffix(".parquet.part")
    print(f"Downloading {url} (~71.1 MB)...", flush=True)
    t0 = time.perf_counter()
    with requests.get(url, stream=True, timeout=(15, 60)) as r:
        r.raise_for_status()
        total_mb = int(r.headers.get("Content-Length", 0)) / 1e6
        downloaded = 0
        next_report = 15_000_000
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        print(f"  {downloaded / 1e6:.1f} / {total_mb:.1f} MB...", flush=True)
                        next_report += 15_000_000
    tmp_path.replace(TRIP_PARQUET)
    print(f"Download finished in {time.perf_counter() - t0:.1f}s.", flush=True)

from taxi_pipeline import (
    LEAKAGE_COLUMNS,
    TaxiPreprocessor,
    assert_no_leakage,
    compute_regression_metrics,
    filter_valid_trips,
    load_and_integrate,
    split_trips,
)

sz_bytes = TRIP_PARQUET.stat().st_size
print(f"Runtime: {'Google Colab' if IN_COLAB else 'Local Jupyter'}", flush=True)
print(f"Trip parquet size: {sz_bytes / 1e6:.2f} MB ({sz_bytes / (1024*1024):.2f} MiB)", flush=True)
"""
    )

    # Section 1: Data Integration
    md(
        """
## 1. Stage 1 — Data Integration

Combines all four heterogeneous sources via verified many-to-one left joins:
1. `yellow_tripdata_2025-11.parquet` (NYC TLC)
2. `taxi_zone_lookup.csv` (NYC TLC — joined twice on `PULocationID` and `DOLocationID`)
3. `weather_hourly.csv` (Open-Meteo Central Park — joined on `pickup_hour`)
4. `federal_holidays.csv` (U.S. OPM 2025 — joined on `pickup_date`)

Assigns surrogate key `trip_id` and asserts exact row-count preservation (`4,181,420` rows after dropping 24 out-of-month records).
"""
    )
    code(
        """
integrated_df, int_stats = load_and_integrate(DATA_DIR)
for k, v in int_stats.items():
    print(f"  {k:<24s}: {v:,}")
integrated_df[["trip_id", "tpep_pickup_datetime", "trip_distance", "fare_amount", "PU_Borough", "DO_Borough", "temperature_2m", "is_holiday"]].head(5)
"""
    )

    # Section 2: Leakage-Free Data Preparation
    md(
        """
## 2a. Split and clean the trips

**What we changed.** In our Phase 1 prototype (`COMP_333_-_NYC_Taxi_Analysis.ipynb`), `MinMaxScaler` and `StandardScaler` were fitted on the entire dataset before splitting, and `service_zone == "EWR"` (Newark Airport) was accidentally omitted from `is_airport_trip`.

Here we fix both:
1. **Split FIRST** into `72% train_sub / 8% val / 20% test` (`seed_test=42`, `seed_val=43`) and assert pairwise disjoint `trip_id` sets.
2. Apply deterministic physical validity rules (`fare > 0`, `0 < dist <= 100`, `0 < dur <= 180`, `speed <= 80 mph`), retaining valid IQR airport outliers.
3. Fit `TaxiPreprocessor` (imputation stats, `MinMaxScaler`, `StandardScaler`, one-hot categories) **strictly on `train_sub`**.
4. Block all 13 post-trip bill/payment & target-derived column names via `assert_no_leakage()`.

### Raw baseline and cleaning
We keep the same valid test trips for all four Ridge fits (alpha = 10). The raw training set includes invalid trips. Ridge needs numeric inputs, so we replace missing raw values with zero. After cleaning, we use training medians. The positive-fare rule limits our evaluation to completed trips with positive fares.
"""
    )
    code(
        """
tr_raw, va_raw, te_raw = split_trips(integrated_df, test_size=0.20, val_frac_of_train=0.10, seed_test=42, seed_val=43)
del integrated_df
gc.collect()

# Freeze the test rows before fitting any model.
te_clean, te_stats = filter_valid_trips(te_raw)
del te_raw
te_trip_ids = te_clean["trip_id"].to_numpy(dtype=np.int64)
test_fares = te_clean["fare_amount"].to_numpy(dtype=np.float64)
raw_cols = ["trip_distance", "PULocationID", "DOLocationID", "RatecodeID", "VendorID",
            "passenger_count", "temperature_2m", "relative_humidity_2m", "is_holiday"]
assert_no_leakage(raw_cols)
prep_scores = {}

def score_stage(stage, x_train, y_train, x_test, model=None):
    if model is None:
        model = Ridge(alpha=10.0)
    predictions = model.fit(x_train, y_train).predict(x_test)
    assert len(predictions) == len(te_trip_ids) and np.isfinite(predictions).all()
    rmse = compute_regression_metrics(test_fares, predictions)["rmse"]
    prep_scores[stage] = rmse
    print(f"{stage} test RMSE = ${rmse:.4f} on {len(predictions):,} trips")
    return predictions

raw_te = score_stage("Baseline", tr_raw[raw_cols].fillna(0), tr_raw["fare_amount"],
                     te_clean[raw_cols].fillna(0))
tr_clean, tr_stats = filter_valid_trips(tr_raw)
del tr_raw
medians = tr_clean[raw_cols].median()
clean_te = score_stage("Cleaning", tr_clean[raw_cols].fillna(medians),
                       tr_clean["fare_amount"], te_clean[raw_cols].fillna(medians))
del clean_te
va_clean, va_stats = filter_valid_trips(va_raw)
del va_raw
gc.collect()
"""
    )
    md("## 2b. Transformation")
    code(
        """
prep = TaxiPreprocessor().fit(tr_clean)
train_temp_mean = float(tr_clean["temperature_2m"].mean())

X_tr = prep.transform(tr_clean)
train_fares = tr_clean["fare_amount"].to_numpy(dtype=np.float64)
y_tr = train_fares.astype(np.float32)
del tr_clean

X_va = prep.transform(va_clean)
y_va = va_clean["fare_amount"].to_numpy(dtype=np.float32)
del va_clean

assert np.array_equal(te_trip_ids, te_clean["trip_id"])
te_ratecode = te_clean["RatecodeID"].fillna(99).astype(np.int16).to_numpy()
X_te = prep.transform(te_clean)
y_te = te_clean["fare_amount"].to_numpy(dtype=np.float32)
del te_clean
gc.collect()

y_tr_log = np.log1p(y_tr)
y_va_log = np.log1p(y_va)

assert_no_leakage(list(X_tr.columns))
transform_te = score_stage("Transformation", X_tr, train_fares, X_te)
del transform_te
print(f"Valid rows -> train_sub: {len(X_tr):,} | val: {len(X_va):,} | test: {len(X_te):,}", flush=True)
print(f"Engineered leakage-free features: {X_tr.shape[1]}", flush=True)
print(f"Leakage check passed (0 of {len(LEAKAGE_COLUMNS)} blocked column names present in X).", flush=True)
print(f"Scaler fit audit -> train_sub temp mean = {train_temp_mean:.6f} vs fitted = {prep.std_scaler_.mean_[0]:.6f}", flush=True)
"""
    )

    # Section 2c: Feature Selection
    md(
        """
## 2c. Stage 2c — Feature Selection (Validation-Driven)

The team ranked all 60 features by LightGBM split gain and checked validation permutation importance (validating Claude's Stage 2c recommendation). We load that recorded sweep and retain the smallest `top-k` feature subset whose validation RMSE remains within `+0.20%` of using all 60 features.
"""
    )
    code(
        """
metrics_file = RESULTS_DIR / "metrics.json"
full_metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else None

if full_metrics and "feature_selection" in full_metrics:
    fs = full_metrics["feature_selection"]
    selected_features = fs["selected_features"]
    sweep_df = pd.DataFrame(fs["sweep"])
    top_gain_df = pd.DataFrame(fs["top_25_gain"]).head(15)
    top_perm_df = pd.DataFrame(fs["top_20_permutation_val_50k"]).head(10)
    print(f"Loaded verified feature-selection sweep: {fs['total_engineered_features']} -> {fs['selected_k']} features")
    display(sweep_df)
    print("\\nTop 10 features by LightGBM Gain Share (%):")
    display(top_gain_df[["feature", "gain_share_pct"]].head(10))
    print("\\nTop 10 features by Validation Permutation Importance (50k rows):")
    display(top_perm_df[["feature", "perm_importance_log_rmse"]])
else:
    fs_m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1, verbose=-1)
    fs_m.fit(X_tr, y_tr_log)
    gains = pd.Series(fs_m.booster_.feature_importance(importance_type="gain"), index=X_tr.columns).sort_values(ascending=False)
    selected_features = gains.index[:30].tolist()
    print(f"Computed top-{len(selected_features)} features by LightGBM gain.")

X_tr_sel = X_tr[selected_features].copy()
X_va_sel = X_va[selected_features].copy()
X_te_sel = X_te[selected_features].copy()
del X_tr, X_va, X_te
ridge = Ridge(alpha=10.0, random_state=42)
ridge_start = time.perf_counter()
ridge_te = score_stage("Feature selection", X_tr_sel, train_fares, X_te_sel, model=ridge)
ridge_seconds = round(time.perf_counter() - ridge_start, 1)
table = pd.DataFrame({"Test RMSE (USD)": prep_scores})
scores = table["Test RMSE (USD)"]
table["Change from previous (USD)"] = scores.diff().map(lambda x: "—" if pd.isna(x) else f"{x:+.4f}")
table["Change from baseline (USD)"] = scores - scores.iloc[0]
display(table.round(4))
print("Negative changes mean lower RMSE. The last step trades a small increase in Ridge error for fewer features.")
gc.collect()
print(f"Freed unused columns; active matrices: train={X_tr_sel.shape}, val={X_va_sel.shape}, test={X_te_sel.shape}", flush=True)
"""
    )

    # Section 3: Modeling (trains the ACTUAL winning Random Forest live + controlled LGBM ablation)
    md(
        """
## 3. Modeling and model selection

We used validation RMSE to select the model. This notebook runs six models on the same training, validation and test splits — Mean floor, Ridge with 30 features, a **controlled** LightGBM Raw-USD vs. Log1p ablation (identical 400-tree hyperparameters), XGBoost Hist, and our **winning RAM-bounded Random Forest (`60 trees, depth 22, max_samples=0.50`)** — and displays the complete 9-model benchmark (including HistGradientBoosting and 5-minute FLAML AutoML) recorded in `results/metrics.json`.
"""
    )
    code(
        """
def inv_log(pred_log):
    return np.expm1(np.clip(pred_log, 0.0, 8.0))

live_rows = []

# 1. Mean predictor (reference floor)
t0 = time.perf_counter()
mean_fare = float(np.mean(y_tr))
m_mean_va = compute_regression_metrics(y_va, np.full(len(y_va), mean_fare))
m_mean_te = compute_regression_metrics(y_te, np.full(len(y_te), mean_fare))
live_rows.append({"Model": "Mean Predictor (Floor)", "Val RMSE ($)": m_mean_va["rmse"], "Test RMSE ($)": m_mean_te["rmse"], "Test MAE ($)": m_mean_te["mae"], "Test R²": m_mean_te["r2"], "Fit (s)": round(time.perf_counter() - t0, 1)})
print(f"[1/6] Mean Predictor done: Val=${m_mean_va['rmse']:.3f} | Test=${m_mean_te['rmse']:.3f}", flush=True)

# 2. Ridge with 30 features
ridge_va = ridge.predict(X_va_sel)
m_r_va = compute_regression_metrics(y_va, ridge_va)
m_r_te = compute_regression_metrics(y_te, ridge_te)
fit_s = ridge_seconds
live_rows.append({"Model": "Ridge (30 features)", "Val RMSE ($)": m_r_va["rmse"], "Test RMSE ($)": m_r_te["rmse"], "Test MAE ($)": m_r_te["mae"], "Test R²": m_r_te["r2"], "Fit (s)": fit_s})
print(f"[2/6] Ridge done ({fit_s}s): Val=${m_r_va['rmse']:.3f} | Test=${m_r_te['rmse']:.3f}", flush=True)

# 3. Controlled Target Ablation A: LightGBM Fixed (Raw USD target, 400 trees)
t0 = time.perf_counter()
lgb_raw = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample_for_bin=200_000, random_state=42, n_jobs=-1, verbose=-1)
lgb_raw.fit(X_tr_sel, y_tr)
m_lr_va = compute_regression_metrics(y_va, lgb_raw.predict(X_va_sel))
m_lr_te = compute_regression_metrics(y_te, lgb_raw.predict(X_te_sel))
fit_s = round(time.perf_counter() - t0, 1)
live_rows.append({"Model": "LightGBM (Fixed, Raw USD)", "Val RMSE ($)": m_lr_va["rmse"], "Test RMSE ($)": m_lr_te["rmse"], "Test MAE ($)": m_lr_te["mae"], "Test R²": m_lr_te["r2"], "Fit (s)": fit_s})
print(f"[3/6] LightGBM Fixed Raw USD done ({fit_s}s): Val=${m_lr_va['rmse']:.3f} | Test=${m_lr_te['rmse']:.3f}", flush=True)

# 4. Controlled Target Ablation B: LightGBM Fixed (Log1p target, identical 400-tree hyperparams)
t0 = time.perf_counter()
lgb_log = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample_for_bin=200_000, random_state=42, n_jobs=-1, verbose=-1)
lgb_log.fit(X_tr_sel, y_tr_log)
m_ll_va = compute_regression_metrics(y_va, inv_log(lgb_log.predict(X_va_sel)))
m_ll_te = compute_regression_metrics(y_te, inv_log(lgb_log.predict(X_te_sel)))
fit_s = round(time.perf_counter() - t0, 1)
live_rows.append({"Model": "LightGBM (Fixed, Log1p)", "Val RMSE ($)": m_ll_va["rmse"], "Test RMSE ($)": m_ll_te["rmse"], "Test MAE ($)": m_ll_te["mae"], "Test R²": m_ll_te["r2"], "Fit (s)": fit_s})
print(f"[4/6] LightGBM Fixed Log1p done ({fit_s}s): Val=${m_ll_va['rmse']:.3f} | Test=${m_ll_te['rmse']:.3f}", flush=True)

# 5. XGBoost Hist (Early Stopping, Log1p target; same CPU settings as the original benchmark)
t0 = time.perf_counter()
xgb_m = xgb.XGBRegressor(
    n_estimators=1200, learning_rate=0.05, max_depth=8, min_child_weight=30,
    subsample=0.8, colsample_bytree=0.8, tree_method="hist",
    early_stopping_rounds=40, eval_metric="rmse", random_state=42, n_jobs=-1,
)
xgb_m.fit(X_tr_sel, y_tr_log, eval_set=[(X_va_sel, y_va_log)], verbose=False)
m_x_va = compute_regression_metrics(y_va, inv_log(xgb_m.predict(X_va_sel)))
m_x_te = compute_regression_metrics(y_te, inv_log(xgb_m.predict(X_te_sel)))
fit_s = round(time.perf_counter() - t0, 1)
live_rows.append({"Model": f"XGBoost Hist ({xgb_m.best_iteration + 1} trees)", "Val RMSE ($)": m_x_va["rmse"], "Test RMSE ($)": m_x_te["rmse"], "Test MAE ($)": m_x_te["mae"], "Test R²": m_x_te["r2"], "Fit (s)": fit_s})
print(f"[5/6] XGBoost Hist done ({fit_s}s): Val=${m_x_va['rmse']:.3f} | Test=${m_x_te['rmse']:.3f}", flush=True)

# 6. Final Winning Model: RAM-Bounded Random Forest (60 trees, depth 22, max_samples=0.50)
t0 = time.perf_counter()
rf_best = RandomForestRegressor(
    n_estimators=60, max_depth=22, min_samples_leaf=5,
    max_samples=0.50, max_features=0.75, random_state=42, n_jobs=-1,
)
rf_best.fit(X_tr_sel, y_tr_log)
p_tr_best = inv_log(rf_best.predict(X_tr_sel))
p_va_best = inv_log(rf_best.predict(X_va_sel))
p_te_best = inv_log(rf_best.predict(X_te_sel))
m_best_tr = compute_regression_metrics(y_tr, p_tr_best)
m_best_va = compute_regression_metrics(y_va, p_va_best)
m_best_te = compute_regression_metrics(y_te, p_te_best)
fit_s = round(time.perf_counter() - t0, 1)
live_rows.append({"Model": "Random Forest (60 trees, depth 22) [Winner]", "Val RMSE ($)": m_best_va["rmse"], "Test RMSE ($)": m_best_te["rmse"], "Test MAE ($)": m_best_te["mae"], "Test R²": m_best_te["r2"], "Fit (s)": fit_s})
print(f"[6/6] Random Forest Winner done ({fit_s}s): Val=${m_best_va['rmse']:.3f} | Test=${m_best_te['rmse']:.3f}", flush=True)

print("\\n=== Live Executed Models ===")
display(pd.DataFrame(live_rows).sort_values("Val RMSE ($)"))

if full_metrics:
    print("\\n=== Full 9-Model Benchmark (saved results/metrics.json) ===")
    full_tbl = pd.DataFrame([
        {
            "Model": m["name"],
            "Target": m["target_space"],
            "Val RMSE ($)": m["val"]["rmse"],
            "Test RMSE ($)": m["test"]["rmse"],
            "Test MAE ($)": m["test"]["mae"],
            "Test R²": m["test"]["r2"],
            "Fit (s)": m["fit_seconds"],
        }
        for m in full_metrics["models"]
    ]).sort_values("Val RMSE ($)")
    display(full_tbl)
"""
    )

    # Section 4: Testing & Verification (directly on live-trained winning Random Forest!)
    md(
        """
## 4. Testing the selected Random Forest

Beyond overall Test RMSE, we verify our live-trained winning Random Forest on:
1. **Overfitting gap** (Train vs. Val vs. Test RMSE)
2. **Sanity checks** (0 NaNs, 0 infs, 0 negative fare predictions, share within ±$1 / ±$2 / ±$5)
3. **Segment-level error diagnostics** by `RatecodeID` (note: JFK flat-fare `R²` is degenerate because nearly all fares are exact `$70.00`, so `MAE` is the meaningful metric there)
4. **Saved temporal comparison from the original benchmark** (chronological split: train Nov 1–20, val Nov 21–23, test Nov 24–30 Thanksgiving week)
"""
    )
    code(
        """
# Overfitting & Sanity Check on Live Winning Random Forest
residuals = p_te_best - y_te
print(f"Winning Random Forest -> Train RMSE: ${m_best_tr['rmse']:.4f} | Val RMSE: ${m_best_va['rmse']:.4f} | Test RMSE: ${m_best_te['rmse']:.4f} | Gap: ${m_best_te['rmse'] - m_best_tr['rmse']:+.4f}")
print(f"Negative preds: {int((p_te_best < 0).sum())} | NaNs: {int(np.isnan(p_te_best).sum())}")
print(f"Within ±$1: {np.mean(np.abs(residuals) <= 1)*100:.2f}% | Within ±$2: {np.mean(np.abs(residuals) <= 2)*100:.2f}% | Within ±$5: {np.mean(np.abs(residuals) <= 5)*100:.2f}%")

# Segment Error Breakdown by RatecodeID
rc_df = pd.DataFrame({
    "RatecodeID": te_ratecode,
    "y_true": y_te,
    "y_pred": p_te_best,
})
seg_rows = []
for rc, g in rc_df.groupby("RatecodeID"):
    m = compute_regression_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
    seg_rows.append({"RatecodeID": rc, "Trips": m["n_rows"], "Share %": round(100*m["n_rows"]/len(rc_df), 2), "RMSE ($)": m["rmse"], "MAE ($)": m["mae"], "R²": m["r2"]})
display(pd.DataFrame(seg_rows).sort_values("Trips", ascending=False))

if full_metrics:
    tg = full_metrics["verification"]["temporal_generalization"]
    print(f"\\nSaved temporal test from metrics.json ({tg['test_period']}):")
    print(f"  Temporal Test RMSE = ${tg['temporal_test']['rmse']:.4f} vs Random Test RMSE = ${tg['random_split_test_rmse']:.4f} ({tg['delta_pct']:+.2f}%)")
"""
    )

    # Section 5: Direct LLM Prediction & Dataset Awareness (scored directly from LIVE predictions!)
    md(
        """
## 5. Direct prediction on the same 30 trips

Each LLM received 50 labeled examples. The trained models had millions of training trips. We use the 30 fixed test IDs for every method. The raw Ridge baseline uses nine original columns. The second Ridge model uses the same 30 selected features as the forest.
"""
    )
    code(
        """
direct_dir = RESULTS_DIR / "direct_llm_prediction"
truth = pd.read_csv(direct_dir / "test_trips_30_ground_truth.csv").set_index("trip_id")
ids = truth.index
assert len(ids) == 30 and ids.is_unique
features_30 = pd.read_csv(direct_dir / "test_trips_30_features.csv")
assert len(features_30) == 30 and set(features_30["trip_id"]) == set(ids)
assert "fare_amount" not in features_30.columns
live = pd.DataFrame({
    "Actual": test_fares, "Raw Ridge": raw_te, "Ridge (30 features)": ridge_te,
    "Random Forest": p_te_best,
}, index=te_trip_ids).loc[ids]
np.testing.assert_allclose(live.pop("Actual"), truth["actual_fare_amount"], atol=0.005)
for label in ["Claude", "GPT"]:
    pred = pd.read_csv(direct_dir / f"{label.lower()}_predictions_30.csv").set_index("trip_id")
    assert pred.index.is_unique and set(pred.index) == set(ids), f"{label} test IDs differ"
    live[label] = pred.loc[ids, "predicted_fare_usd"]

assert np.isfinite(live.to_numpy()).all()
comparison = pd.DataFrame([
    {"Method": name, **compute_regression_metrics(truth["actual_fare_amount"], live[name])}
    for name in live
])
display(comparison[["Method", "n_rows", "rmse", "mae", "r2"]])
worst = (live["Claude"] - truth["actual_fare_amount"]).abs().idxmax()
print("Largest absolute error for Claude, in dollars:")
display(pd.concat([truth["actual_fare_amount"], live], axis=1).loc[[worst]].round(2))
"""
    )
    md(
        """
For the trip above, both LLMs underestimated the fare by more than USD 17. The forest missed by less than USD 4. Large errors on individual trips matter more with only 30 observations. The forest can learn interactions between rate, distance and duration from many more examples. The test subset contains no negotiated fares, so it does not represent every source of error in the full test set.

## 6. Dataset awareness

We asked Claude and GPT to estimate 15 hidden amounts on five trips. A match allows one cent of error. All five trips had standard rates, and this small sample cannot establish memorization.
"""
    )
    code(
        """
aware = RESULTS_DIR / "dataset_awareness"
columns = ["fare_amount", "tip_amount", "total_amount"]
actual = pd.read_csv(aware / "masked_rows_5_ground_truth.csv").set_index("trip_id")[columns]
assert len(actual) == 5 and actual.index.is_unique
rows = []
for label in ["Claude", "GPT"]:
    guesses = pd.read_csv(aware / f"{label.lower()}_guesses_5.csv").set_index("trip_id")
    assert guesses.index.is_unique and set(guesses.index) == set(actual.index)
    errors = (guesses.loc[actual.index, columns] - actual).abs()
    assert np.isfinite(errors.to_numpy()).all()
    rows.append({"Model": label, "Matches out of 15": int((errors.round(8) <= 0.01).to_numpy().sum()),
                 "Fare RMSE": np.sqrt((errors.fare_amount**2).mean()),
                 "Fare MAE": errors.fare_amount.mean(), "Tip MAE": errors.tip_amount.mean(),
                 "Total MAE": errors.total_amount.mean()})
display(pd.DataFrame(rows).round(2))
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for i, cell in enumerate(cells):
        cell.id = f"taxi-{i:02d}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    nbf.write(nb, NB_PATH)
    print(f"[NOTEBOOK] Wrote {NB_PATH.name} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
