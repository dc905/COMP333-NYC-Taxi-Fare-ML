# Verification & Reproducibility Report

Generated automatically by `scripts/verify_pipeline.py` — **17/17 automated checks PASSED** (0 skipped).

## 1. Automated Audit Summary

| Category | Verification Check | Status | Verified Evidence |
| --- | --- | :---: | --- |
| Reproducibility | Strict RFC 8259 JSON validity (no NaN/Infinity) | **PASS** | metrics.json and etl_summary.json parse cleanly under strict JSON |
| Reproducibility | Exact row-count agreement (ETL vs. Modeling) | **PASS** | raw=4,181,444, integrated=4,181,420, valid_sum=3,641,056 |
| Reproducibility | Deterministic random seeds logged in metrics.json | **PASS** | seed_test=42, seed_val=43, direct_llm_seed=2026, awareness_seed=333 |
| Leakage Audit | Split-before-fit & disjoint trip_id splits | **PASS** | 72/8/20 split performed before any imputer/scaler/encoder fitting |
| Leakage Audit | Zero post-trip bill or target columns in X | **PASS** | 0 of 13 blocked column names present across 30 selected features |
| Leakage Audit | Train-only StandardScaler numerical proof | **PASS** | fitted=46.526433°F == train_sub=46.526433°F != full=46.527644°F |
| Leakage Audit | Phase 1 EWR airport omission fixed | **PASS** | is_airport_trip checks both 'Airports' (JFK/LGA) and 'EWR' (Newark) |
| Evaluation Consistency | Winner chosen strictly by lowest Validation RMSE | **PASS** | Random Forest (60 trees, depth 22) (val=$3.8099, test=$3.8918) |
| Evaluation Consistency | Zero NaNs, infs, and negative fare predictions | **PASS** | n_test=728,475; within ±$1=77.63%, ±$2=87.05%, ±$5=95.05% |
| Frozen Benchmarks | Direct LLM files isolated, stratified (all 6 ratecodes) & VendorID included | **PASS** | 50 train rows covering ratecodes [1, 2, 3, 4, 5, 99]; 30 test rows without fare_amount; 100% trip_id match |
| Frozen Benchmarks | Dataset-Awareness 5-row masked files verified | **PASS** | All 15 target cells (5 rows × fare/tip/total) verified '[MASKED]' |
| ETL Warehouse | SQLite star-schema tables & row counts | **PASS** | All 9 SQLite tables match etl_summary.json |
| Model Inference | Live demo predictions pass NYC tariff sanity bounds | **PASS** | Midtown→SoHo=$15.32, Midtown→JFK=$70.00, Midtown→EWR=$85.80 |
| Notebook | Colab modeling notebook executed with zero errors | **PASS** | 7/7 code cells have outputs; 0 error outputs |
| Repo Hygiene | slides.pptx contains zero personal speaker notes | **PASS** | 9 slides, 0 speaker-note chars, slides.pdf present |
| Repo Hygiene | Zero leaked local machine paths or personal emails in tracked files | **PASS** | 0 local paths, 0 personal emails across all tracked code/docs/notebooks |
| Repo Hygiene | Adam's parallel branch scope untouched | **PASS** | 0 diffs vs main on COMP_333_-_NYC_Taxi_Analysis.ipynb and results/improvement_table.md |

## 2. Generalization & Overfitting Summary

- **Winning Model (Validation-Selected):** `Random Forest (60 trees, depth 22)`
- **Train RMSE:** `$3.3838` | **Validation RMSE:** `$3.8099` | **Held-Out Test RMSE:** `$3.8918` (gap `$+0.5080`)
- **Held-Out Test MAE:** `$1.2149` | **Test R²:** `0.9513`
- **Error Tolerance Bands (728,475 test trips):** `77.63%` within ±$1 · `87.05%` within ±$2 · `95.05%` within ±$5
- **Chronological Future-Week Holdout (2025-11-24 to 2025-11-30 (Thanksgiving week)):** RMSE `$4.1894` (`+7.65%` vs. random split `$3.8918`, R² `0.9464`)

## 3. Test Error Breakdown by TLC `RatecodeID`

| Ratecode Segment | Trips | Share (%) | Mean Actual ($) | Mean Pred ($) | RMSE ($) | MAE ($) | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 - Standard rate | 554,147 | 76.07% | 16.82 | 16.81 | **0.85** | 0.43 | 0.9951 |
| 99 - Unknown/Missing | 145,923 | 20.03% | 19.15 | 17.94 | **6.53** | 3.79 | 0.8044 |
| 2 - JFK flat fare | 19,151 | 2.63% | 70.00 | 69.86 | **1.75** | 0.16 | -659.0667 |
| 5 - Negotiated fare | 4,950 | 0.68% | 75.46 | 71.65 | **26.35** | 12.56 | 0.4952 |
| 3 - Newark | 2,416 | 0.33% | 77.29 | 76.82 | **4.11** | 2.03 | 0.9771 |
| 4 - Nassau/Westchester | 1,888 | 0.26% | 113.85 | 110.69 | **21.57** | 12.52 | 0.9136 |

> **Note on JFK Flat Fare (`R² = -659.07`):** Virtually all Ratecode 2 trips share an exact `$70.00` flat fare (`SS_tot ≈ 0`), making `R²` numerically degenerate even when average absolute error is tiny (**MAE = `$0.16`**, mean predicted `$69.86` vs. actual `$70.00`).

## 4. Test Error Breakdown by Incomplete TLC Block (`payment_type = 0`)

| Record Completeness | Trips | Share (%) | Mean Actual ($) | RMSE ($) | MAE ($) | R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete TLC record | 603,945 | 82.91% | 20.20 | **2.98** | 0.66 | 0.9737 |
| Incomplete TLC block (payment_type=0) | 124,530 | 17.09% | 16.29 | **6.75** | 3.92 | 0.7370 |

## 5. Methodological Diagnostics & Limitations (Full Transparency)

1. **Post-trip recorded-trip scope:** Per Phase 1 Section A, `trip_distance`, `duration_min`, and `RatecodeID` are recorded trip attributes (meter reconstruction); pre-trip deployment would require routing-API estimates for distance and duration.
2. **Hourly weather fingerprinting on random splits:** Because `weather_hourly.csv` has 720 unique hourly rows, continuous weather triples (`temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`) act as soft timestamp identifiers on a random split — explaining why humidity ranks high in validation permutation importance (`0.0602`) and why chronological Thanksgiving-week RMSE rises by `+7.65%` (`$3.8918 → $4.1894`) on unseen hours.
3. **Target-space & model-comparison nuances:** On identical 400-tree LightGBM hyperparameters, raw-USD training (`$4.1173` test) outperformed `log1p` training (`$4.3826` test) because Jensen's inequality introduces downward retransformation bias (`residual_mean_usd = -$0.2921`). Additionally, `PULocationID`/`DOLocationID` were kept as integer columns (deep Random Forest trees can partition high-cardinality integers more finely than depth-capped GBDTs, while FLAML's 5-min budget on 2.62M rows constrained it to `log_max_bin=6` / `num_leaves=14`).
4. **Collinear scaled copies:** Retaining both raw and standardized copies (`duration_min` + `duration_min_std`, weather raw + `_std`) splits split-gain and permutation importance across duplicates and pushes `RatecodeID` / `rate_2` past `k=10` in the top-k sweep.
5. **30-trip benchmark small-N variance:** The unbiased `seed=2026` draw of 30 held-out trips happened to draw 0 Negotiated (`RatecodeID=5`, `0.68%` prevalence → `P(0 in 30) = 81.5%`) outliers, explaining why Random Forest achieves `$0.9950` RMSE on those 30 trips vs. `$3.8918` across all 728,475 test trips.

## 6. Pending LLM Verification Items (Tracked Separately)

- Dataset-Awareness 5-row masked test (Claude & GPT fresh chats) → run `prompts/dataset_awareness/prompt_dataset_awareness.md` and score via `python scripts/score_llm_results.py`.
- Two-LLM Cross-Critique (`prompts/cross_critique_protocol.md`) → save verbatim outputs to `prompts/3_modeling/critique_claude_on_gpt.md` and `critique_gpt_on_claude.md`.
