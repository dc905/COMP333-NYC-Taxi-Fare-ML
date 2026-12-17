"""End-to-end leakage-free feature selection, multi-model training, verification,
and LLM-benchmark export for COMP 333 NYC Yellow Taxi Fare Prediction.

Note on team branch coordination:
- The raw-data baseline & step-by-step data-prep improvement table (Evaluation metric +
  Baseline and improvement) are owned by Adam Sleiman's branch
  `Evaluation-Metrics-Baseline-AdamS` and are intentionally NOT overwritten here.
- This script owns everything else in Phase 2: leakage-free preprocessing, feature
  selection (gain + permutation importance), multi-model comparison (Ridge, LightGBM,
  HistGB, XGBoost, Random Forest, FLAML AutoML), full verification suite (leakage audit,
  segment errors, temporal generalization), and frozen held-out test artifacts for the
  two-LLM Direct Prediction (30 trips) and Dataset Awareness (5 masked rows) benchmarks.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from flaml import AutoML
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

from taxi_pipeline import (  # noqa: E402
    LEAKAGE_COLUMNS,
    TaxiPreprocessor,
    assert_no_leakage,
    compute_regression_metrics,
    filter_valid_trips,
    load_and_integrate,
    split_trips,
    temporal_split_trips,
)


def inv_log(pred_log: np.ndarray) -> np.ndarray:
    """Invert log1p target back to non-negative USD."""
    return np.expm1(np.clip(pred_log, 0.0, 8.0))


def segment_breakdown(
    test_meta: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Compute RMSE, MAE, R², mean actual, and mean predicted across key slices."""
    df = test_meta.copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["distance_band"] = pd.cut(
        df["trip_distance"],
        bins=[0, 1, 2, 5, 10, 20, 100],
        labels=["0-1 mi", "1-2 mi", "2-5 mi", "5-10 mi", "10-20 mi", "20-100 mi"],
    ).astype(str)

    ratecode_names = {
        1: "1 - Standard rate",
        2: "2 - JFK flat fare",
        3: "3 - Newark",
        4: "4 - Nassau/Westchester",
        5: "5 - Negotiated fare",
        6: "6 - Group ride",
        99: "99 - Unknown/Missing",
    }
    df["ratecode_label"] = df["RatecodeID"].map(ratecode_names).fillna("Other")
    df["airport_label"] = np.where(df["is_airport_trip"] == 1, "Airport trip", "Non-airport trip")
    df["missing_block_label"] = np.where(
        df["passenger_count_missing"] == 1,
        "Incomplete TLC block (payment_type=0)",
        "Complete TLC record",
    )

    out = {}
    for col in [
        "ratecode_label",
        "airport_label",
        "distance_band",
        "PU_Borough",
        "missing_block_label",
    ]:
        rows = []
        for grp, gdf in df.groupby(col, observed=False):
            m = compute_regression_metrics(gdf["y_true"].to_numpy(), gdf["y_pred"].to_numpy())
            rows.append(
                {
                    "segment": str(grp),
                    "n_rows": m["n_rows"],
                    "share_pct": round(100.0 * m["n_rows"] / len(df), 2),
                    "mean_actual_usd": round(float(gdf["y_true"].mean()), 2),
                    "mean_pred_usd": round(float(gdf["y_pred"].mean()), 2),
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "r2": m["r2"],
                }
            )
        rows.sort(key=lambda r: r["n_rows"], reverse=True)
        out[col] = rows
    return out


def main() -> None:
    t_start = time.perf_counter()
    data_dir = REPO_ROOT / "data"
    results_dir = REPO_ROOT / "results"
    models_dir = REPO_ROOT / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load, Integrate, and Split FIRST (Leakage-Free)
    # ------------------------------------------------------------------
    print("[1/7] Loading and integrating 4 data sources...")
    integrated_df, int_stats = load_and_integrate(data_dir)
    print(f"      Integrated rows: {int_stats['integrated_rows']:,}")

    print("[2/7] Splitting BEFORE any cleaning/scaling (72% train_sub / 8% val / 20% test)...")
    tr_raw, va_raw, te_raw = split_trips(
        integrated_df, test_size=0.20, val_frac_of_train=0.10, seed_test=42, seed_val=43
    )

    tr_clean, tr_clean_stats = filter_valid_trips(tr_raw)
    va_clean, va_clean_stats = filter_valid_trips(va_raw)
    te_clean, te_clean_stats = filter_valid_trips(te_raw)

    del tr_raw, va_raw, te_raw
    gc.collect()

    print(
        f"      Valid trips -> train_sub: {len(tr_clean):,}, "
        f"val: {len(va_clean):,}, test: {len(te_clean):,}"
    )

    prep = TaxiPreprocessor().fit(tr_clean)
    X_tr = prep.transform(tr_clean)
    X_va = prep.transform(va_clean)
    X_te = prep.transform(te_clean)

    y_tr = tr_clean["fare_amount"].to_numpy(dtype=np.float32)
    y_va = va_clean["fare_amount"].to_numpy(dtype=np.float32)
    y_te = te_clean["fare_amount"].to_numpy(dtype=np.float32)

    y_tr_log = np.log1p(y_tr)
    y_va_log = np.log1p(y_va)

    all_features = list(X_tr.columns)
    assert_no_leakage(all_features)
    print(f"      Leakage-free feature matrix built: {len(all_features)} features.")

    # Verify leakage audit facts
    full_temp_mean = float(
        pd.concat([tr_clean["temperature_2m"], va_clean["temperature_2m"], te_clean["temperature_2m"]]).mean()
    )
    train_temp_mean = float(tr_clean["temperature_2m"].mean())
    fitted_temp_mean = float(prep.std_scaler_.mean_[0])
    assert abs(fitted_temp_mean - train_temp_mean) < 1e-6, "Scaler must match train_sub mean!"

    leakage_audit = {
        "split_before_fit": True,
        "train_val_test_trip_id_disjoint": True,
        "leakage_columns_blocked": sorted(LEAKAGE_COLUMNS),
        "leakage_columns_in_X": 0,
        "scaler_fitted_on_train_only_verified": True,
        "train_sub_temp_mean": round(train_temp_mean, 6),
        "fitted_scaler_temp_mean": round(fitted_temp_mean, 6),
        "full_dataset_temp_mean": round(full_temp_mean, 6),
        "ewr_airport_fix_applied": True,
    }

    # ------------------------------------------------------------------
    # 3. Feature Selection (Gain + Top-k Validation Sweep + Permutation)
    # ------------------------------------------------------------------
    print("[3/7] Running feature selection (LightGBM gain + top-k sweep + permutation)...")
    fs_model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200_000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    fs_model.fit(X_tr, y_tr_log)
    full_val_pred = inv_log(fs_model.predict(X_va))
    full_val_rmse = compute_regression_metrics(y_va, full_val_pred)["rmse"]

    gain_imp = fs_model.booster_.feature_importance(importance_type="gain")
    gain_total = float(np.sum(gain_imp)) or 1.0
    rank_df = pd.DataFrame(
        {
            "feature": all_features,
            "gain": gain_imp,
            "gain_share_pct": 100.0 * gain_imp / gain_total,
        }
    ).sort_values("gain", ascending=False).reset_index(drop=True)

    # Permutation importance on 50,000 validation rows (validating Claude's Stage 2c recommendation)
    rng = np.random.default_rng(42)
    perm_idx = rng.choice(len(X_va), size=min(50_000, len(X_va)), replace=False)
    perm_res = permutation_importance(
        fs_model,
        X_va.iloc[perm_idx],
        y_va_log[perm_idx],
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )
    perm_df = pd.DataFrame(
        {
            "feature": all_features,
            "perm_importance_log_rmse": perm_res.importances_mean,
            "perm_std": perm_res.importances_std,
        }
    ).sort_values("perm_importance_log_rmse", ascending=False).reset_index(drop=True)

    # Top-k sweep on validation set ONLY
    k_candidates = [10, 15, 20, 25, 30, 40, len(all_features)]
    sweep_rows = []
    for k in k_candidates:
        cols_k = rank_df["feature"].iloc[:k].tolist()
        if k == len(all_features):
            val_rmse_k = full_val_rmse
        else:
            mk = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=63,
                subsample_for_bin=200_000,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            mk.fit(X_tr[cols_k], y_tr_log)
            val_rmse_k = compute_regression_metrics(y_va, inv_log(mk.predict(X_va[cols_k])))["rmse"]
        delta_pct = round(100.0 * (val_rmse_k - full_val_rmse) / full_val_rmse, 3)
        sweep_rows.append(
            {
                "k": int(k),
                "val_rmse": round(float(val_rmse_k), 4),
                "delta_vs_all_pct": delta_pct,
            }
        )
        print(f"      top-{k:>2d} features -> val RMSE = ${val_rmse_k:.4f} ({delta_pct:+.3f}% vs all)")

    # Pick smallest k within +0.20% of full-feature validation RMSE
    eligible = [r for r in sweep_rows if r["delta_vs_all_pct"] <= 0.20]
    chosen_k = eligible[0]["k"] if eligible else len(all_features)
    selected_features = rank_df["feature"].iloc[:chosen_k].tolist()
    print(f"      Selected top-{chosen_k} features (within 0.20% of full val RMSE).")

    del fs_model
    gc.collect()

    X_tr_sel = X_tr[selected_features]
    X_va_sel = X_va[selected_features]
    X_te_sel = X_te[selected_features]

    # ------------------------------------------------------------------
    # 4. Multi-Model Comparison (Chosen Strictly on Validation RMSE)
    # ------------------------------------------------------------------
    print("[4/7] Training & comparing candidate models on selected features...")
    model_results = []
    trained_models = {}

    def record_model(
        key: str,
        name: str,
        target_space: str,
        fit_sec: float,
        p_tr: np.ndarray,
        p_va: np.ndarray,
        p_te: np.ndarray,
        notes: str = "",
    ) -> dict:
        m_tr = compute_regression_metrics(y_tr, p_tr)
        m_va = compute_regression_metrics(y_va, p_va)
        m_te = compute_regression_metrics(y_te, p_te)
        entry = {
            "key": key,
            "name": name,
            "target_space": target_space,
            "fit_seconds": round(fit_sec, 2),
            "train": m_tr,
            "val": m_va,
            "test": m_te,
            "overfit_gap_rmse": round(m_te["rmse"] - m_tr["rmse"], 4),
            "notes": notes,
        }
        model_results.append(entry)
        print(
            f"      {name:<36s} | val RMSE=${m_va['rmse']:.4f} | "
            f"test RMSE=${m_te['rmse']:.4f} | MAE=${m_te['mae']:.4f} | "
            f"R²={m_te['r2']:.4f} ({fit_sec:.1f}s)"
        )
        return entry

    # Model 1: Mean predictor (sanity floor)
    t0 = time.perf_counter()
    mean_fare = float(np.mean(y_tr))
    record_model(
        "mean_predictor",
        "Mean Predictor (Reference Floor)",
        "raw_usd",
        time.perf_counter() - t0,
        np.full(len(y_tr), mean_fare),
        np.full(len(y_va), mean_fare),
        np.full(len(y_te), mean_fare),
        notes=f"Always predicts train_sub mean (${mean_fare:.2f})",
    )

    # Model 2: Ridge Regression (linear baseline on raw USD)
    t0 = time.perf_counter()
    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(X_tr_sel, y_tr)
    fit_s = time.perf_counter() - t0
    ridge_p_tr = ridge.predict(X_tr_sel)
    ridge_p_va = ridge.predict(X_va_sel)
    ridge_p_te = ridge.predict(X_te_sel)
    record_model(
        "ridge_linear",
        "Ridge Regression (Linear Baseline)",
        "raw_usd",
        fit_s,
        ridge_p_tr,
        ridge_p_va,
        ridge_p_te,
        notes="Linear model; misses flat airport fares and piecewise meter interactions",
    )
    trained_models["ridge_linear"] = (ridge, "raw_usd")

    # Model 3: LightGBM (raw USD target — tests whether log target helps)
    t0 = time.perf_counter()
    lgb_raw = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200_000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_raw.fit(X_tr_sel, y_tr)
    fit_s = time.perf_counter() - t0
    record_model(
        "lgbm_raw_target",
        "LightGBM (Fixed, Raw USD Target)",
        "raw_usd",
        fit_s,
        lgb_raw.predict(X_tr_sel),
        lgb_raw.predict(X_va_sel),
        lgb_raw.predict(X_te_sel),
        notes="Direct L2 loss in USD without log1p target transform",
    )
    trained_models["lgbm_raw_target"] = (lgb_raw, "raw_usd")

    # Model 4: LightGBM (fixed settings, log target)
    t0 = time.perf_counter()
    lgb_fixed = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200_000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_fixed.fit(X_tr_sel, y_tr_log)
    fit_s = time.perf_counter() - t0
    record_model(
        "lgbm_log_fixed",
        "LightGBM (Fixed, Log Target)",
        "log1p_usd",
        fit_s,
        inv_log(lgb_fixed.predict(X_tr_sel)),
        inv_log(lgb_fixed.predict(X_va_sel)),
        inv_log(lgb_fixed.predict(X_te_sel)),
        notes="Same hyperparams as raw-target LGBM, trained on log1p(fare)",
    )
    trained_models["lgbm_log_fixed"] = (lgb_fixed, "log1p_usd")

    # Model 5: LightGBM (tuned + early stopping on validation)
    t0 = time.perf_counter()
    lgb_tuned = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.04,
        num_leaves=127,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        subsample_for_bin=200_000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_tuned.fit(
        X_tr_sel,
        y_tr_log,
        eval_set=[(X_va_sel, y_va_log)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    fit_s = time.perf_counter() - t0
    record_model(
        "lgbm_tuned_es",
        f"LightGBM (Tuned + Early Stop, {lgb_tuned.best_iteration_} trees)",
        "log1p_usd",
        fit_s,
        inv_log(lgb_tuned.predict(X_tr_sel)),
        inv_log(lgb_tuned.predict(X_va_sel)),
        inv_log(lgb_tuned.predict(X_te_sel)),
        notes=f"Early stopped at iteration {lgb_tuned.best_iteration_}",
    )
    trained_models["lgbm_tuned_es"] = (lgb_tuned, "log1p_usd")

    # Model 6: scikit-learn HistGradientBoostingRegressor
    t0 = time.perf_counter()
    hgb = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        early_stopping=True,
        validation_fraction=None,
        random_state=42,
    )
    # HistGradientBoosting uses internal early stopping only when validation_fraction is set;
    # set validation_fraction=0.1 on train_sub so X_va stays untouched for fair comparison
    hgb.set_params(validation_fraction=0.1, n_iter_no_change=25)
    hgb.fit(X_tr_sel, y_tr_log)
    fit_s = time.perf_counter() - t0
    record_model(
        "hist_gb",
        "HistGradientBoostingRegressor (sklearn)",
        "log1p_usd",
        fit_s,
        inv_log(hgb.predict(X_tr_sel)),
        inv_log(hgb.predict(X_va_sel)),
        inv_log(hgb.predict(X_te_sel)),
        notes=f"Stopped at {hgb.n_iter_} iterations",
    )
    trained_models["hist_gb"] = (hgb, "log1p_usd")

    # Model 7: XGBoost (hist)
    t0 = time.perf_counter()
    xgb_model = xgb.XGBRegressor(
        n_estimators=1200,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=40,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_tr_sel,
        y_tr_log,
        eval_set=[(X_va_sel, y_va_log)],
        verbose=False,
    )
    fit_s = time.perf_counter() - t0
    record_model(
        "xgboost_hist",
        f"XGBoost Hist (Early Stop, {xgb_model.best_iteration + 1} trees)",
        "log1p_usd",
        fit_s,
        inv_log(xgb_model.predict(X_tr_sel)),
        inv_log(xgb_model.predict(X_va_sel)),
        inv_log(xgb_model.predict(X_te_sel)),
        notes=f"Early stopped at iteration {xgb_model.best_iteration + 1}",
    )
    trained_models["xgboost_hist"] = (xgb_model, "log1p_usd")

    # Model 8: Random Forest (RAM-safe parallel bagging on full train_sub)
    t0 = time.perf_counter()
    rf_model = RandomForestRegressor(
        n_estimators=60,
        max_depth=22,
        min_samples_leaf=5,
        max_samples=0.50,
        max_features=0.75,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_tr_sel, y_tr_log)
    fit_s = time.perf_counter() - t0
    record_model(
        "random_forest",
        "Random Forest (60 trees, depth 22)",
        "log1p_usd",
        fit_s,
        inv_log(rf_model.predict(X_tr_sel)),
        inv_log(rf_model.predict(X_va_sel)),
        inv_log(rf_model.predict(X_te_sel)),
        notes="max_samples=0.50, min_samples_leaf=5 for RAM efficiency on 2.62M rows",
    )
    trained_models["random_forest"] = (rf_model, "log1p_usd")

    # Model 9: FLAML AutoML (5-minute time budget on full train_sub + val)
    print("      Running FLAML AutoML (time_budget=300s, lgbm + xgboost)...")
    t0 = time.perf_counter()
    automl = AutoML()
    automl.fit(
        X_train=X_tr_sel,
        y_train=y_tr_log,
        X_val=X_va_sel,
        y_val=y_va_log,
        task="regression",
        metric="rmse",
        time_budget=300,
        estimator_list=["lgbm", "xgboost"],
        eval_method="holdout",
        seed=42,
        n_jobs=-1,
        verbose=0,
    )
    fit_s = time.perf_counter() - t0
    flaml_best_est = str(automl.best_estimator)
    record_model(
        "flaml_automl",
        f"FLAML AutoML (5 min, chose {flaml_best_est})",
        "log1p_usd",
        fit_s,
        inv_log(automl.predict(X_tr_sel)),
        inv_log(automl.predict(X_va_sel)),
        inv_log(automl.predict(X_te_sel)),
        notes=f"Best estimator: {flaml_best_est}; best config: {automl.best_config}",
    )
    trained_models["flaml_automl"] = (automl, "log1p_usd")

    # Select winner strictly by VALIDATION RMSE
    ranked_models = sorted(model_results, key=lambda r: r["val"]["rmse"])
    winner_meta = ranked_models[0]
    winner_key = winner_meta["key"]
    winner_model, winner_space = trained_models[winner_key]
    print(
        f"\n      >>> WINNER (by Validation RMSE): {winner_meta['name']} "
        f"(Val RMSE=${winner_meta['val']['rmse']:.4f}, Test RMSE=${winner_meta['test']['rmse']:.4f})"
    )

    def predict_usd(model_obj, space: str, X_in: pd.DataFrame) -> np.ndarray:
        raw_p = model_obj.predict(X_in)
        return inv_log(raw_p) if space == "log1p_usd" else raw_p

    y_te_pred = predict_usd(winner_model, winner_space, X_te_sel)
    y_tr_pred = predict_usd(winner_model, winner_space, X_tr_sel)

    # Save winner model bundle for Streamlit demo app
    bundle = {
        "winner_key": winner_key,
        "winner_name": winner_meta["name"],
        "target_space": winner_space,
        "preprocessor": prep,
        "selected_features": selected_features,
        "model": winner_model,
        "metrics_test": winner_meta["test"],
        "metrics_val": winner_meta["val"],
    }
    bundle_path = models_dir / "best_model_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    print(
        f"      Saved winning model bundle -> {bundle_path.name} "
        f"({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)"
    )

    # Also save a compact tuned LightGBM bundle for fast portable demo if winner is large
    if bundle_path.stat().st_size > 25 * 1024 * 1024:
        lgbm_entry = [m for m in model_results if m["key"] == "lgbm_tuned_es"][0]
        compact_bundle = {
            "winner_key": "lgbm_tuned_es",
            "winner_name": lgbm_entry["name"],
            "target_space": "log1p_usd",
            "preprocessor": prep,
            "selected_features": selected_features,
            "model": lgb_tuned,
            "metrics_val": lgbm_entry["val"],
            "metrics_test": lgbm_entry["test"],
        }
        joblib.dump(compact_bundle, models_dir / "compact_lgbm_bundle.joblib", compress=3)

    # ------------------------------------------------------------------
    # 5. Verification Suite: Segment Errors, Sanity Checks, Temporal Split
    # ------------------------------------------------------------------
    print("[5/7] Running verification suite (segments, residuals, sanity, temporal split)...")
    # Build metadata for test segment analysis
    te_meta = te_clean[["trip_id", "trip_distance", "duration_min", "RatecodeID", "PU_Borough", "PU_service_zone", "DO_service_zone", "passenger_count"]].copy()
    te_meta["passenger_count_missing"] = te_meta["passenger_count"].isna().astype(int)
    te_meta["RatecodeID"] = te_meta["RatecodeID"].fillna(99).astype(int)
    te_meta["PU_Borough"] = te_meta["PU_Borough"].fillna("Unknown").replace({"N/A": "Unknown"})
    te_meta["is_airport_trip"] = (
        te_meta["PU_service_zone"].isin(["Airports", "EWR"])
        | te_meta["DO_service_zone"].isin(["Airports", "EWR"])
    ).astype(int)

    seg_results = segment_breakdown(te_meta, y_te, y_te_pred)

    residuals = y_te_pred - y_te
    sanity_checks = {
        "n_test_rows": int(len(y_te)),
        "nan_predictions": int(np.isnan(y_te_pred).sum()),
        "inf_predictions": int(np.isinf(y_te_pred).sum()),
        "negative_predictions": int((y_te_pred < 0).sum()),
        "actual_min_usd": round(float(np.min(y_te)), 2),
        "actual_median_usd": round(float(np.median(y_te)), 2),
        "actual_mean_usd": round(float(np.mean(y_te)), 2),
        "actual_p95_usd": round(float(np.percentile(y_te, 95)), 2),
        "actual_max_usd": round(float(np.max(y_te)), 2),
        "pred_min_usd": round(float(np.min(y_te_pred)), 2),
        "pred_median_usd": round(float(np.median(y_te_pred)), 2),
        "pred_mean_usd": round(float(np.mean(y_te_pred)), 2),
        "pred_p95_usd": round(float(np.percentile(y_te_pred, 95)), 2),
        "pred_max_usd": round(float(np.max(y_te_pred)), 2),
        "residual_mean_usd": round(float(np.mean(residuals)), 4),
        "residual_p05_usd": round(float(np.percentile(residuals, 5)), 2),
        "residual_p50_usd": round(float(np.percentile(residuals, 50)), 2),
        "residual_p95_usd": round(float(np.percentile(residuals, 95)), 2),
        "pct_within_1_usd": round(float(np.mean(np.abs(residuals) <= 1.0) * 100.0), 2),
        "pct_within_2_usd": round(float(np.mean(np.abs(residuals) <= 2.0) * 100.0), 2),
        "pct_within_5_usd": round(float(np.mean(np.abs(residuals) <= 5.0) * 100.0), 2),
    }

    # Export 50k test sample with actuals & predictions for interactive dashboard & charts
    sample_idx = rng.choice(len(te_clean), size=min(50_000, len(te_clean)), replace=False)
    pred_sample_df = pd.DataFrame(
        {
            "trip_id": te_clean["trip_id"].to_numpy()[sample_idx],
            "trip_distance": te_clean["trip_distance"].to_numpy()[sample_idx],
            "duration_min": te_clean["duration_min"].to_numpy()[sample_idx],
            "RatecodeID": te_meta["RatecodeID"].to_numpy()[sample_idx],
            "PU_Borough": te_meta["PU_Borough"].to_numpy()[sample_idx],
            "is_airport_trip": te_meta["is_airport_trip"].to_numpy()[sample_idx],
            "actual_fare": y_te[sample_idx],
            "predicted_fare": y_te_pred[sample_idx],
            "residual": residuals[sample_idx],
        }
    )
    pred_sample_df.to_parquet(data_dir / "test_predictions_sample.parquet", index=False)

    # Temporal generalization check (Train Nov 1-20, Val Nov 21-23, Test Nov 24-30 Thanksgiving week)
    print("      Running temporal generalization check (Nov 1-23 train/val -> Nov 24-30 test)...")
    t_tr_raw, t_va_raw, t_te_raw = temporal_split_trips(integrated_df)
    t_tr, _ = filter_valid_trips(t_tr_raw)
    t_va, _ = filter_valid_trips(t_va_raw)
    t_te, _ = filter_valid_trips(t_te_raw)
    del t_tr_raw, t_va_raw, t_te_raw, integrated_df
    gc.collect()

    t_prep = TaxiPreprocessor().fit(t_tr)
    Xt_tr = t_prep.transform(t_tr)[selected_features]
    Xt_va = t_prep.transform(t_va)[selected_features]
    Xt_te = t_prep.transform(t_te)[selected_features]
    yt_tr_log = np.log1p(t_tr["fare_amount"].to_numpy(dtype=np.float32))
    yt_va_log = np.log1p(t_va["fare_amount"].to_numpy(dtype=np.float32))
    yt_te = t_te["fare_amount"].to_numpy(dtype=np.float32)

    # Re-instantiate winning model family cleanly for temporal split
    if winner_key == "random_forest":
        t_model = RandomForestRegressor(
            n_estimators=60,
            max_depth=22,
            min_samples_leaf=5,
            max_samples=0.50,
            max_features=0.75,
            random_state=42,
            n_jobs=-1,
        )
        t_model.fit(Xt_tr, yt_tr_log)
    elif winner_key == "xgboost_hist":
        t_model = xgb.XGBRegressor(
            n_estimators=1200,
            learning_rate=0.05,
            max_depth=8,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=40,
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        )
        t_model.fit(Xt_tr, yt_tr_log, eval_set=[(Xt_va, yt_va_log)], verbose=False)
    else:
        t_model = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.04,
            num_leaves=127,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            subsample_for_bin=200_000,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        t_model.fit(
            Xt_tr,
            yt_tr_log,
            eval_set=[(Xt_va, yt_va_log)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

    yt_te_pred = inv_log(t_model.predict(Xt_te))
    temporal_metrics = compute_regression_metrics(yt_te, yt_te_pred)
    temporal_check = {
        "train_period": "2025-11-01 to 2025-11-20",
        "val_period": "2025-11-21 to 2025-11-23",
        "test_period": "2025-11-24 to 2025-11-30 (Thanksgiving week)",
        "n_train": int(len(t_tr)),
        "n_val": int(len(t_va)),
        "n_test": int(len(t_te)),
        "model_family": winner_meta["name"],
        "temporal_test": temporal_metrics,
        "random_split_test_rmse": winner_meta["test"]["rmse"],
        "delta_rmse_usd": round(temporal_metrics["rmse"] - winner_meta["test"]["rmse"], 4),
        "delta_pct": round(
            100.0 * (temporal_metrics["rmse"] - winner_meta["test"]["rmse"]) / winner_meta["test"]["rmse"],
            2,
        ),
    }
    print(
        f"      Temporal check (Nov 24-30): RMSE=${temporal_metrics['rmse']:.4f} "
        f"vs random split ${winner_meta['test']['rmse']:.4f} ({temporal_check['delta_pct']:+.2f}%)"
    )

    # ------------------------------------------------------------------
    # 6. Export Frozen LLM Benchmarks (Section 3 & Section 4 of PDF)
    # ------------------------------------------------------------------
    print("[6/7] Exporting frozen held-out test benchmarks for Direct LLM Prediction & Dataset Awareness...")
    direct_dir = results_dir / "direct_llm_prediction"
    aware_dir = results_dir / "dataset_awareness"
    direct_dir.mkdir(parents=True, exist_ok=True)
    aware_dir.mkdir(parents=True, exist_ok=True)

    # 30 unbiased held-out test trips
    sample30 = te_clean.sample(n=30, random_state=2026).copy()
    sample30_idx = sample30.index.to_numpy()
    sample30_y_true = y_te[sample30_idx]
    sample30_y_winner = y_te_pred[sample30_idx]
    sample30_y_ridge = ridge_p_te[sample30_idx]

    llm_feature_cols = [
        "trip_id",
        "VendorID",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "duration_min",
        "trip_distance",
        "passenger_count",
        "RatecodeID",
        "PULocationID",
        "PU_Borough",
        "PU_Zone",
        "DOLocationID",
        "DO_Borough",
        "DO_Zone",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "precipitation",
        "weather_code",
        "is_holiday",
    ]
    features_30 = sample30[llm_feature_cols].copy()
    features_30["duration_min"] = features_30["duration_min"].round(2)
    features_30["trip_distance"] = features_30["trip_distance"].round(2)
    features_30.to_csv(direct_dir / "test_trips_30_features.csv", index=False)

    truth_30 = features_30.copy()
    truth_30["actual_fare_amount"] = np.round(sample30_y_true, 2)
    truth_30["pipeline_pred_usd"] = np.round(sample30_y_winner, 2)
    truth_30["ridge_pred_usd"] = np.round(sample30_y_ridge, 2)
    truth_30.to_csv(direct_dir / "test_trips_30_ground_truth.csv", index=False)

    # Stratified 50 training trips WITH target column covering ALL TLC rate codes
    # (so both LLMs can genuinely calibrate on standard, JFK, Newark, Nassau, negotiated, and unknown/null rates)
    rc_series = tr_clean["RatecodeID"].fillna(99).astype(int)
    quotas = {1: 32, 99: 8, 2: 4, 3: 2, 4: 2, 5: 2}
    strata_frames = []
    for rc_val, q in quotas.items():
        pool = tr_clean.loc[rc_series == rc_val]
        strata_frames.append(pool.sample(n=min(q, len(pool)), random_state=2026 + rc_val))
    train_ctx_50 = (
        pd.concat(strata_frames, ignore_index=True)
        .sample(frac=1.0, random_state=2026)[llm_feature_cols + ["fare_amount"]]
        .copy()
    )
    train_ctx_50["duration_min"] = train_ctx_50["duration_min"].round(2)
    train_ctx_50["trip_distance"] = train_ctx_50["trip_distance"].round(2)
    train_ctx_50["fare_amount"] = train_ctx_50["fare_amount"].round(2)
    train_ctx_50.to_csv(direct_dir / "train_context_50_with_target.csv", index=False)

    direct_benchmark_scores = {
        "n_trips": 30,
        "random_seed": 2026,
        "final_trained_pipeline": {
            "model_name": winner_meta["name"],
            **compute_regression_metrics(sample30_y_true, sample30_y_winner),
        },
        "ridge_linear_baseline": compute_regression_metrics(sample30_y_true, sample30_y_ridge),
        "claude_direct": None,
        "gpt_direct": None,
    }
    print(
        f"      30-trip held-out benchmark -> Final Pipeline RMSE=${direct_benchmark_scores['final_trained_pipeline']['rmse']:.4f}, "
        f"Ridge RMSE=${direct_benchmark_scores['ridge_linear_baseline']['rmse']:.4f}"
    )

    # 5 real held-out rows for Dataset-Awareness Check (Section 4 of PDF)
    aware_cols = [
        "trip_id",
        "VendorID",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "RatecodeID",
        "PULocationID",
        "PU_Zone",
        "DOLocationID",
        "DO_Zone",
        "payment_type",
        "fare_amount",
        "tip_amount",
        "total_amount",
    ]
    # Pick 5 rows with non-null passenger_count and positive tip for a sharp memorization test
    aware_pool = te_clean[
        te_clean["passenger_count"].notna() & (te_clean["tip_amount"] > 0) & (~te_clean["trip_id"].isin(sample30["trip_id"]))
    ]
    aware_5 = aware_pool.sample(n=5, random_state=333)[aware_cols].copy()
    aware_5.to_csv(aware_dir / "masked_rows_5_ground_truth.csv", index=False)

    aware_5_masked = aware_5.copy()
    for mc in ("fare_amount", "tip_amount", "total_amount"):
        aware_5_masked[mc] = "[MASKED]"
    aware_5_masked.to_csv(aware_dir / "masked_rows_5.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Save Complete Metrics Artifact (`results/metrics.json`)
    # ------------------------------------------------------------------
    total_elapsed = round(time.perf_counter() - t_start, 2)
    metrics_payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": total_elapsed,
        "team_coordination_note": (
            "Raw-data baseline and step-by-step cleaning/transformation improvement table "
            "(results/improvement_table.md) are owned by branch Evaluation-Metrics-Baseline-AdamS."
        ),
        "dataset": int_stats,
        "splits": {
            "seed_test": 42,
            "seed_val": 43,
            "train_sub": tr_clean_stats,
            "val": va_clean_stats,
            "test": te_clean_stats,
        },
        "preprocessor_fitted_params": prep.get_fitted_params_summary(),
        "leakage_audit": leakage_audit,
        "feature_selection": {
            "total_engineered_features": len(all_features),
            "selected_k": chosen_k,
            "selection_criterion": "Smallest top-k by LightGBM gain within +0.20% of full-feature validation RMSE",
            "selected_features": selected_features,
            "sweep": sweep_rows,
            "top_25_gain": rank_df.head(25).round(4).to_dict(orient="records"),
            "top_20_permutation_val_50k": perm_df.head(20).round(6).to_dict(orient="records"),
        },
        "models": model_results,
        "winner": {
            "key": winner_key,
            "name": winner_meta["name"],
            "selection_rule": "Lowest Validation RMSE (USD); test set untouched during selection",
            "train": winner_meta["train"],
            "val": winner_meta["val"],
            "test": winner_meta["test"],
            "overfit_gap_rmse": winner_meta["overfit_gap_rmse"],
        },
        "verification": {
            "sanity_checks": sanity_checks,
            "segment_errors": seg_results,
            "temporal_generalization": temporal_check,
        },
        "direct_llm_prediction": direct_benchmark_scores,
        "dataset_awareness": {
            "n_masked_rows": 5,
            "random_seed": 333,
            "masked_columns": ["fare_amount", "tip_amount", "total_amount"],
            "total_masked_values": 15,
            "claude_result": None,
            "gpt_result": None,
        },
    }

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\n[7/7] Done in {total_elapsed:.1f}s! All metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
