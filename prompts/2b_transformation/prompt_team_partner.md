# Stage 2b — Data Transformation (Partner-Style Prompt)

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/2b_transformation/claude_01.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/2b_transformation/gpt_01.md`

---

## Prompt to Copy & Paste

```text
We are now reviewing Stage 2b (Data Transformation) for our COMP 333 NYC Yellow Taxi fare regression project (3.64M valid rows, target = `fare_amount` in USD, primary metric = RMSE).

What we discovered by auditing our own Phase 1 notebook:
- Leakage bug caught: In Phase 1, `MinMaxScaler` and `StandardScaler` were fitted on the entire dataset before splitting, and `log_fare` was saved inside the same table as features. We fixed this in Phase 2 (`TaxiPreprocessor` in `notebooks/taxi_pipeline.py`) by splitting 72/8/20 FIRST, fitting scalers/one-hot categories strictly on `train_sub`, and adding a programmatic `assert_no_leakage()` guard blocking all 13 billing/target column names (`total_amount`, `tip_amount`, `tolls_amount`, `extra`, `mta_tax`, `improvement_surcharge`, `congestion_surcharge`, `Airport_fee`/`airport_fee`, `cbd_congestion_fee`, `payment_type`, `fare_amount`, `log_fare`).
- Airport bug caught: Phase 1 code checked `service_zone == "Airports"` (JFK, LGA) and accidentally omitted `service_zone == "EWR"` (LocationID 1, Newark Airport), even though our Phase 1 report specified both. We fixed that.
- Planned transformations:
  - Target: `log1p(fare_amount)` during training (skewness drops from 3.42 to -0.09), inverted back to USD via `expm1` before computing RMSE.
  - Features: `duration_min`, `log_distance`, `log_duration`, `trip_distance_minmax` (MinMax), standardized weather & duration (`StandardScaler`), cyclical hour (`sin`/`cos` of `pickup_hour_of_day`), `weekday`, `is_weekend`, `is_rush_hour`, `is_overnight`, `is_rain`, `is_airport_trip`, `same_borough`, grouped `weather_cat`, and aligned one-hot encoding for `weather_cat`, `PU_Borough`, `DO_Borough`, `RatecodeID`.

Our questions for you:
1. Target transform trade-off: By Jensen's inequality, `E[exp(Y)] != exp(E[Y])`. Training on `log1p(fare_amount)` minimizes squared log error (relative error) rather than raw dollar squared error (RMSE). Should we expect `log1p` training to outperform raw-USD training on held-out dollar RMSE, or could it under-predict expensive trips and hurt RMSE? How should we test this?
2. Feature scaling vs. tree models: We include both MinMax (`trip_distance_minmax`) and StandardScaler (`*_std`) plus `log_distance`. For tree ensembles (LightGBM/XGBoost/RF), monotonic scaling does not change splits, whereas Ridge needs scaled inputs. Is there any downside (e.g., splitting feature importance across redundant copies) to keeping raw + scaled + log copies in the same matrix before feature selection?
3. Are there any domain-specific fare interactions (e.g., JFK flat rate $70, Newark surcharges, Manhattan rush-hour congestion) that linear models will still miss after these transformations, and that trees can capture better if we engineer a specific feature?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Ran a direct head-to-head experiment in `scripts/run_modeling_and_verification.py` comparing `LightGBM (Fixed, Raw USD Target)` vs. `LightGBM (Fixed, Log Target)` on the exact same split and selected features, and verified `fitted_scaler_temp_mean == train_sub_temp_mean` (not full-dataset mean) in `results/metrics.json:leakage_audit`.
- **What we changed based on our own judgment:** Fixed the EWR airport omission, enforced `assert_no_leakage()`, and let empirical validation RMSE settle whether log-target or raw-USD target performed better!
