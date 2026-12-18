# Verification & Reproducibility Report

**21/21 checks passed** (0 skipped). This audit checks saved notebook outputs. It does not check Colab permissions.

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
| LLM results | CLAUDE scores match metrics.json | **PASS** | 30-trip RMSE $4.4327, 3/15 masked values |
| LLM results | GPT scores match metrics.json | **PASS** | 30-trip RMSE $5.7177, 0/15 masked values |
| LLM results | Cross-critique files and experiment report present | **PASS** | 3/3 nonempty files |
| ETL Warehouse | SQLite star-schema tables & row counts | **PASS** | All 9 SQLite tables match etl_summary.json |
| Model Inference | Live demo predictions pass NYC tariff sanity bounds | **PASS** | Midtown→SoHo=$15.32, Midtown→JFK=$70.00, Midtown→EWR=$85.80 |
| Notebook | Saved notebook ran in order with zero errors | **PASS** | 9/9 code cells have outputs, 0 errors, sequential execution: True |
| Repo Hygiene | slides.pptx contains zero personal speaker notes | **PASS** | 9 slides, 0 speaker-note chars, slides.pdf present |
| Repo Hygiene | Zero leaked local machine paths or personal emails in tracked files | **PASS** | 0 local paths, 0 personal emails across all tracked code/docs/notebooks |
| Ridge | Test RMSE and changes from raw baseline | **PASS** | Notebook agrees with the improvement table: True. Slide 5 agrees: True. |
| Notebook | Five methods on the same 30 trips | **PASS** | Raw and selected Ridge, forest and both LLMs |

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
2. **Time split.** Weather measurements may identify hours in the random split. The trip mix and training size also changed in the temporal split, so this comparison cannot isolate a holiday effect.
3. **Target transformation.** The two 400-tree LightGBM models scored $4.1173 (raw dollars) and $4.3826 (log fares) on test trips. The separate [feature study](comparisons.md) used 300 trees.
4. **Correlated inputs.** Some raw and standardized features contain the same information. Their individual importance can be hard to interpret.
5. **Sample size.** None of the 30 trips had negotiated fares. This small sample represents only a subset of the full test set.

## 6. LLM checks

The audit compares the 30-trip predictions and five masked trips with the saved scores above. Five similar trips cannot establish whether either model memorized the dataset.

The [Claude review](../prompts/3_modeling/critique_claude_on_gpt.md) and [GPT review](../prompts/3_modeling/critique_gpt_on_claude.md) led to [four validation runs](modeling_checks.md). They did not change the official test ranking.
