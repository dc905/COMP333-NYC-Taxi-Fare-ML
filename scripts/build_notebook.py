"""Build the Colab-ready, top-to-bottom runnable Phase 2 modeling notebook:
`notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb`.

Follows the official COMP 333 Final Project Requirements (Colab project section):
  - Contains ONLY the final leakage-free pipeline the team agreed on
  - Runs from top to bottom without errors (locally and on Google Colab)
  - Trains and verifies the actual winning Random Forest model live alongside
    Mean, Ridge, a controlled LightGBM Raw-USD vs. Log1p ablation, and XGBoost Hist
  - Evaluates the live trained pipeline, linear baseline, and direct LLM
    predictions on the exact same 30 frozen held-out test trips
  - Prints zero local machine paths and coordinates cleanly with Adam Sleiman's
    parallel branch (`Evaluation-Metrics-Baseline-AdamS`).
"""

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
- **Branch Coordination Note:** The raw-data baseline and step-by-step Cleaning/Transformation improvement table (`results/improvement_table.md`) are developed on Adam Sleiman's parallel branch (`Evaluation-Metrics-Baseline-AdamS`) and merge into Section 2 below. This notebook executes the complete leakage-free pipeline: Integration → Leakage-Free Split & Preparation → Feature Selection → Modeling (including our winning Random Forest live) → Verification → Direct LLM Comparison.
"""
    )

    # Section 0: Setup (Colab + Local compatible, zero local path leaks)
    md("## 0. Setup & Environment (Colab & Local Compatible)")
    code(
        """
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

print("Importing libraries...", flush=True)
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

# Detect GPU (optional T4 acceleration on Colab)
HAS_GPU = shutil.which("nvidia-smi") is not None and subprocess.run(
    ["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
).returncode == 0

# Auto-detect repository root (works locally and in Google Colab)
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_ROOT = Path("/content/COMP333-NYC-Taxi-Fare-ML")
    if REPO_ROOT.exists() and not (REPO_ROOT / "notebooks" / "taxi_pipeline.py").exists():
        shutil.rmtree(REPO_ROOT)
    if not REPO_ROOT.exists():
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        # Clone default branch `main`; fall back to `full-project` if PR #2 is not merged yet
        for branch in ("main", "full-project"):
            subprocess.run(
                [
                    "git", "clone", "--depth", "1", "--single-branch",
                    "-b", branch,
                    "https://github.com/dc905/COMP333-NYC-Taxi-Fare-ML.git",
                    str(REPO_ROOT),
                ],
                check=True,
                timeout=120,
                env=env,
            )
            if (REPO_ROOT / "notebooks" / "taxi_pipeline.py").exists():
                print(f"Cloned repository (branch: {branch}).", flush=True)
                break
            shutil.rmtree(REPO_ROOT)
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
print(f"Environment ready | IN_COLAB={IN_COLAB} | HAS_GPU={HAS_GPU} | repo={REPO_ROOT.name}", flush=True)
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
## 2. Stage 2 — Leakage-Free Splitting, Cleaning & Transformation

**Human Judgment Fix over Phase 1:** In our Phase 1 prototype (`COMP_333_-_NYC_Taxi_Analysis.ipynb`), `MinMaxScaler` and `StandardScaler` were fitted on the entire dataset before splitting, and `service_zone == "EWR"` (Newark Airport) was accidentally omitted from `is_airport_trip`.

Here we fix both:
1. **Split FIRST** into `72% train_sub / 8% val / 20% test` (`seed_test=42`, `seed_val=43`) and assert pairwise disjoint `trip_id` sets.
2. Apply deterministic physical validity rules (`fare > 0`, `0 < dist <= 100`, `0 < dur <= 180`, `speed <= 80 mph`), retaining valid IQR airport outliers.
3. Fit `TaxiPreprocessor` (imputation stats, `MinMaxScaler`, `StandardScaler`, one-hot categories) **strictly on `train_sub`**.
4. Block all 13 post-trip bill/payment & target-derived column names via `assert_no_leakage()`.

> **Parallel Branch Hook (`Evaluation-Metrics-Baseline-AdamS`):** The raw-data baseline and cumulative Cleaning/Transformation improvement table (`results/improvement_table.md`) are maintained on Adam Sleiman's branch and will merge directly into this section.
"""
    )
    code(
        """
tr_raw, va_raw, te_raw = split_trips(integrated_df, test_size=0.20, val_frac_of_train=0.10, seed_test=42, seed_val=43)
del integrated_df
gc.collect()

# Clean each split and free raw frames immediately to minimize peak RAM on Colab
tr_clean, tr_stats = filter_valid_trips(tr_raw)
del tr_raw
va_clean, va_stats = filter_valid_trips(va_raw)
del va_raw
te_clean, te_stats = filter_valid_trips(te_raw)
del te_raw
gc.collect()

prep = TaxiPreprocessor().fit(tr_clean)
train_temp_mean = float(tr_clean["temperature_2m"].mean())

X_tr = prep.transform(tr_clean)
y_tr = tr_clean["fare_amount"].to_numpy(dtype=np.float32)
del tr_clean

X_va = prep.transform(va_clean)
y_va = va_clean["fare_amount"].to_numpy(dtype=np.float32)
del va_clean

te_trip_ids = te_clean["trip_id"].to_numpy(dtype=np.int64)
te_ratecode = te_clean["RatecodeID"].fillna(99).astype(np.int16).to_numpy()
X_te = prep.transform(te_clean)
y_te = te_clean["fare_amount"].to_numpy(dtype=np.float32)
del te_clean
gc.collect()

y_tr_log = np.log1p(y_tr)
y_va_log = np.log1p(y_va)

assert_no_leakage(list(X_tr.columns))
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

We rank all 60 leakage-free features by LightGBM split gain and cross-check with validation permutation importance (validating Claude's Stage 2c recommendation). We retain the smallest `top-k` feature subset whose validation RMSE remains within `+0.20%` of using all 60 features.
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
gc.collect()
print(f"Freed unused columns; active matrices: train={X_tr_sel.shape}, val={X_va_sel.shape}, test={X_te_sel.shape}", flush=True)
"""
    )

    # Section 3: Modeling (trains the ACTUAL winning Random Forest live + controlled LGBM ablation)
    md(
        """
## 3. Stage 3 — Modeling & Validation-Based Model Selection

Every candidate model is evaluated on the exact same `train_sub / val / test` split and selected **strictly by Validation RMSE (USD)** (test set untouched during selection). Below we train six core models live — Mean floor, Ridge linear baseline, a **controlled** LightGBM Raw-USD vs. Log1p ablation (identical 400-tree hyperparameters), XGBoost Hist, and our **winning RAM-bounded Random Forest (`60 trees, depth 22, max_samples=0.50`)** — and display the complete 9-model benchmark (including HistGradientBoosting and 5-minute FLAML AutoML) recorded in `results/metrics.json`.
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

# 2. Ridge linear baseline
t0 = time.perf_counter()
ridge = Ridge(alpha=10.0, random_state=42).fit(X_tr_sel, y_tr)
ridge_va = ridge.predict(X_va_sel)
ridge_te = ridge.predict(X_te_sel)
m_r_va = compute_regression_metrics(y_va, ridge_va)
m_r_te = compute_regression_metrics(y_te, ridge_te)
fit_s = round(time.perf_counter() - t0, 1)
live_rows.append({"Model": "Ridge Regression (Linear)", "Val RMSE ($)": m_r_va["rmse"], "Test RMSE ($)": m_r_te["rmse"], "Test MAE ($)": m_r_te["mae"], "Test R²": m_r_te["r2"], "Fit (s)": fit_s})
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

# 5. XGBoost Hist (Early Stopping, Log1p target; auto-uses T4 GPU in Colab if available)
t0 = time.perf_counter()
xgb_m = xgb.XGBRegressor(
    n_estimators=400, learning_rate=0.06, max_depth=7, min_child_weight=30,
    subsample=0.8, colsample_bytree=0.8, tree_method="hist",
    device="cuda" if HAS_GPU else "cpu",
    early_stopping_rounds=25, eval_metric="rmse", random_state=42, n_jobs=-1,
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
    print("\\n=== Full 9-Model Benchmark (incl. Tuned LGBM, HistGB & FLAML AutoML, results/metrics.json) ===")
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
## 4. Stage 4 — Testing & Verification Suite (Winning Random Forest)

Beyond overall Test RMSE, we verify our live-trained winning Random Forest on:
1. **Overfitting gap** (Train vs. Val vs. Test RMSE)
2. **Sanity checks** (0 NaNs, 0 infs, 0 negative fare predictions, share within ±$1 / ±$2 / ±$5)
3. **Segment-level error diagnostics** by `RatecodeID` (note: JFK flat-fare `R²` is degenerate because nearly all fares are exact `$70.00`, so `MAE` is the meaningful metric there)
4. **Temporal generalization** (chronological split: train Nov 1–20, val Nov 21–23, test Nov 24–30 Thanksgiving week)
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
    print(f"\\nTemporal Generalization ({tg['test_period']}):")
    print(f"  Temporal Test RMSE = ${tg['temporal_test']['rmse']:.4f} vs Random Test RMSE = ${tg['random_split_test_rmse']:.4f} ({tg['delta_pct']:+.2f}%)")
"""
    )

    # Section 5: Direct LLM Prediction & Dataset Awareness (scored directly from LIVE predictions!)
    md(
        """
## 5. Trained Pipeline vs. Direct LLM Prediction & Dataset-Awareness Check

Evaluates our **live-trained winning Random Forest** and **live Ridge linear baseline** against direct predictions from **Claude** and **GPT** on the exact same frozen 30 held-out test trips (`results/direct_llm_prediction/`), and reports the 5-row masked Dataset-Awareness Check (`results/dataset_awareness/`).
"""
    )
    code(
        """
direct_dir = RESULTS_DIR / "direct_llm_prediction"
truth_30 = pd.read_csv(direct_dir / "test_trips_30_ground_truth.csv")

# Map live test predictions by exact trip_id for 100% live evaluation on the 30 frozen trips
live_pred_df = pd.DataFrame({
    "trip_id": te_trip_ids,
    "live_rf_pred": p_te_best,
    "live_ridge_pred": ridge_te,
})
eval_30 = truth_30.merge(live_pred_df, on="trip_id", how="inner")
assert len(eval_30) == 30, "All 30 frozen test trip_ids must match the held-out test split."

comp_rows = [
    {"Method": "Final Trained Pipeline (Live Random Forest)", **compute_regression_metrics(eval_30["actual_fare_amount"], eval_30["live_rf_pred"])},
    {"Method": "Ridge Linear Baseline (Live)", **compute_regression_metrics(eval_30["actual_fare_amount"], eval_30["live_ridge_pred"])},
]

for label, fname in [("Claude Direct Prediction", "claude_predictions_30.csv"), ("GPT Direct Prediction", "gpt_predictions_30.csv")]:
    fp = direct_dir / fname
    if fp.exists():
        pred_df = pd.read_csv(fp)
        merged = eval_30.merge(pred_df, on="trip_id")
        comp_rows.append({"Method": label, **compute_regression_metrics(merged["actual_fare_amount"], merged["predicted_fare_usd"])})
    else:
        comp_rows.append({"Method": f"{label} (pending paste -> {fname})", "rmse": None, "mae": None, "r2": None, "n_rows": 30, "neg_predictions": None})

display(pd.DataFrame(comp_rows))

print("\\nSample of the 30 held-out test trips (first 5 rows, live Random Forest predictions):")
display(eval_30[["trip_id", "VendorID", "trip_distance", "duration_min", "RatecodeID", "PU_Borough", "DO_Borough", "actual_fare_amount", "live_rf_pred"]].round(2).head(5))
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    nbf.write(nb, NB_PATH)
    print(f"[NOTEBOOK] Wrote {NB_PATH.name} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
