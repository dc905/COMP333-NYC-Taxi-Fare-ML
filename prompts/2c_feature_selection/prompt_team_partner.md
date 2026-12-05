# Stage 2c — Feature Selection (Partner-Style Prompt)

> Note: Existing teammate record from Phase 2 start is preserved in `prompts/2c_feature_selection/Claude Sonnet 5.5`.
> Use this follow-up partner prompt for **both** Claude and GPT to compare their concrete feature-selection methodology and validate against our empirical sweep.

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/2c_feature_selection/claude_02.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/2c_feature_selection/gpt_01.md`

---

## Prompt to Copy & Paste

```text
We are at Stage 2c (Feature Selection) of our COMP 333 NYC Yellow Taxi fare regression project (2.62M train_sub rows, 291k validation rows, 728k held-out test rows; metric = RMSE in USD).

After leakage-free preprocessing (blocking all 13 billing/target column names — 10 post-trip bill/payment columns plus `fare_amount`, `log_fare`, and the lowercase `airport_fee` alias), we have 60 engineered numeric and one-hot features covering:
- Trip core: `trip_distance`, `log_distance`, `trip_distance_minmax`, `duration_min`, `log_duration`, `duration_min_std`, `passenger_count`, `passenger_count_missing`, `VendorID`, `store_and_fwd_Y`
- Tariff & geography: `RatecodeID` + rate one-hots, `PULocationID`, `DOLocationID`, `PU_Borough` & `DO_Borough` one-hots, `is_airport_trip`, `same_borough`
- Temporal & calendar: `pickup_hour_of_day`, `pickup_hour_sin/cos`, `weekday`, `is_weekend`, `is_rush_hour`, `is_overnight`, `is_holiday`
- Weather (Central Park hourly): `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m` (raw & standardized), `precipitation`, `rain`, `snowfall`, `weather_code`, `weather_cat` one-hots

Earlier, Claude flagged the pre-trip vs. post-trip caveat on `duration_min` (our Phase 1 proposal explicitly defined the task as predicting from recorded trip attributes including distance and duration) and suggested ranking features with permutation importance rather than correlation alone.

Our questions for you as a technical partner:
1. If we rank all 60 features by LightGBM total split gain AND cross-check with permutation importance on a 50,000-row validation slice, why might the two rankings disagree on collinear features like `trip_distance` vs. `log_distance` vs. `trip_distance_minmax`, or `PULocationID` vs. `PU_Borough` one-hots?
2. We plan to run a top-k validation sweep (k = 10, 15, 20, 25, 30, 40, 60) and keep the smallest k whose validation RMSE stays within +0.20% of using all 60 features. Is +0.20% a sensible parsimony threshold, and what would you expect to happen if we drop all weather and holiday features?
3. Tree models can ignore weak features, so why bother with feature selection at all? What concrete benefits (runtime, memory, overfitting, demo input simplicity) should we verify?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Executed both LightGBM gain importance AND 3-repeat validation permutation importance (50k rows) + top-k sweep (`k = 10..60`) on `val` ONLY (`scripts/run_modeling_and_verification.py`, recorded in `results/metrics.json:feature_selection`).
- **What we changed based on our own judgment:** Kept `duration_min` to stay faithful to our submitted Phase 1 task definition (explicitly stating the post-trip meter-reconstruction scope in report/slides), and chose the smallest `k` within +0.20% of full-feature validation RMSE.
