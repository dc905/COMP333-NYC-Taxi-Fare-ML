# Comparisons — Two LLMs, Trained Pipeline vs. Direct LLM Prediction, & Dataset Awareness

> **Academic Honesty Policy:** Every number below comes from code we executed (`results/metrics.json`). Existing teammate LLM logs in `prompts/` are recorded verbatim; stages where the new partner-style prompts have not yet been pasted back from Claude (`Sonnet-5.5 / Opus-5.5`) or GPT (`GPT-6 chat / 6.2-sol`) are explicitly marked **Pending verbatim paste** and auto-populate when scored via `python scripts/score_llm_results.py`.

---

## 1. Claude vs. GPT Across Pipeline Stages

| Stage | Claude (`Sonnet-5.5 / Opus-5.5`) Recommendation | GPT (`GPT-6 chat / 6.2-sol`) Recommendation | What the Team Kept & Validated | Measured Effect (RMSE in USD) |
| --- | --- | --- | --- | --- |
| **1. Data Integration** | [Claude Sonnet 5.5](../prompts/1_data_integration/claude_01.md): Open-Meteo labels the whole series with one UTC offset, so the 720-row weather file (a true New York November has 721 hours) may be shifted by an hour for part of the month; re-download in GMT and convert; a row-count check is too weak, add match-rate and content checks with `validate="many_to_one"`; flag the repeated 1 AM hour; read the zone file with `keep_default_na=False`; check the 43,623 repeated keys for charge and reversal pairs; build `trip_id` from the raw row position | [GPT-6 Chat](../prompts/1_data_integration/gpt_01.md): same 720 vs 721 concern; normalize timestamps to UTC; row count is necessary but insufficient (check right-side key uniqueness, match rates and `trip_id` preservation after each join); keep zones 264/265 as an Unknown category; use a source-based `trip_id`; test whether weather helps with a with/without ablation | Central Park hourly weather join; 4 many-to-one left joins with uniqueness asserts and an exact row-count check; 0 unmatched zone IDs; sequential `trip_id` assigned after the November filter; `airport_fee` -> `Airport_fee` rename kept as a safeguard; EWR counted with the airport zones; 7 functional dependencies verified. Not adopted: UTC re-download, `validate=` and match indicators, a source-row `trip_id`. We used the weather file as downloaded, so the possible one-hour shift before the Nov 2 clock change is an untested limitation | 4,181,420 rows preserved with 0 duplication (35.2 s ETL); no RMSE effect measured for the timestamp question |
| **2a. Cleaning** | [Claude Sonnet 5.5](../prompts/2a_cleaning/claude_01.md): `payment_type = 0` is documented as Flex Fare, a different pricing process, not just missing data; the flag is redundant with `payment_type == 0` but harmless for trees; do not silently fill `congestion_surcharge` and `Airport_fee` with 0; report RMSE for Flex and metered trips separately; audit high fares (no upper bound); set speed to NaN instead of `inf`; do not merge zones 264 and 265; `fare > 0` filters on the target, so call the metric RMSE on valid completed trips | [GPT-6 Chat](../prompts/2a_cleaning/gpt_01.md): keep the 1.01M trips with the missingness flag; keep `payment_type = 0` as its own category and add interactions; add indicators for the other four columns; use `"Unknown"` instead of `"N"` for store-and-forward; refine the 80 mph rule for trips under 2-3 minutes; do not filter test rows on the target; fit imputation on training only; keep the IQR outliers | Split 72/8/20 first; train-only `passenger_median` and `store_and_fwd_mode`; kept all `payment_type = 0` trips with the `passenger_count_missing` flag; `RatecodeID` nulls set to 99; kept the IQR outliers (73.4% airport trips); removed 540,364 impossible rows (12.92%); `congestion_surcharge` and `Airport_fee` are blocked as billing columns, so never imputed or used; zones 264/265 stay separate IDs. Not adopted: interaction terms (Random Forest learns them), `payment_type` as a feature (blocked as a post-trip billing field), extra indicators, the speed refinement (only 1,171 trips are removed by the 80 mph rule alone), a $3 minimum fare, and not filtering the test set on `fare_amount` | Test RMSE $6.75 for the `payment_type = 0` block vs $2.98 for complete records; `passenger_count_missing` ranked #1 in validation permutation importance (`0.2464`); DC ablation maintained on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2b. Transformation** | [Claude Sonnet 5.5](../prompts/2b_transformation/claude_01.md): keep the raw-dollar target (log training is biased low and optimizes the wrong loss), with smearing as the fix if logs are used; no scaling or log copies for trees; zone IDs as categories; state whether the task is pre-trip or post-trip. | [GPT-6 Chat](../prompts/2b_transformation/gpt_01.md): same target advice and smearing fix; scaling only for Ridge; target or frequency encoding for zone IDs; add average speed and route-pair features; flagged distance, duration and dropoff as post-trip information. | Tested each point with one fixed LightGBM on the team's split ([notebook](../notebooks/2b_2c_transformation_feature_selection_experiments.ipynb)). Kept the raw target. Rejected smearing, which did not help. Accepted dropping the 7 copies and treating IDs as categories. Did not add average speed (Claude: noisy, mainly a cleaning check) or route pairs (tens of thousands of levels). | Log target **+$0.287 val (+7.3%)**; smearing +$0.292; dropping copies $0.000 and about 20% faster fits; categorical IDs **−$0.028 val / −$0.013 test**. [Details](#stages-2b-and-2c-testing-the-llm-recommendations) |
| **2c. Feature Selection** | [Claude Sonnet 5.5](../prompts/2c_feature_selection/claude_01.md) (earlier reply: [Claude Sonnet 5.5](../prompts/2c_feature_selection/Claude%20Sonnet%205.5)): drop scaled and log duplicates; called weather, passenger count, its missing flag and VendorID "probably useless"; select with permutation importance, a random-noise probe and group removal; duration is post-trip only. | [GPT-6 Chat](../prompts/2c_feature_selection/gpt_01.md): drop scaled duplicates; keep weather and test it as a group; use grouped ablation on validation RMSE; split the task into a pre-trip model (no distance, duration or destination) and a post-trip model. | Ran both LLMs' group removals, Claude's noise probe and GPT's pre-trip scenario. Rejected Claude on weather and on the passenger and vendor columns. Found the missing flag is mostly redundant with `RatecodeID = 99`. Kept duration and stated the post-trip scenario. | Drop weather **+$0.675 (+17%)**; drop passenger and vendor **+$0.724 (+18%)**; drop missing flag only +$0.028; no duration **+$0.986 (+25%)**, with metered-trip RMSE rising from $0.97 to $3.01; pre-trip **$10.71**; noise probe 60 → 44 features at −$0.001; team's top-30 +$0.045 (+1.1%). [Details](#stages-2b-and-2c-testing-the-llm-recommendations) |
| **3. Modeling** | **Recorded (`Claude Sonnet 5.5`):** Picked **LightGBM** first (`XGBoost`, `HistGB` close); warned `HistGB` caps categories at 255 & Random Forest may strain Colab RAM; stressed fixed-model ablations & validation-only selection | **Recorded (`GPT-6 Luna`):** Suggested **LightGBM**, XGBoost, and CatBoost for tabular speed & scalability, emphasizing LightGBM as the clear favorite | Benchmarked **9 models** on identical splits (Mean, Ridge, LGBM Raw, LGBM Log, LGBM Tuned ES, HistGB, XGBoost Hist, RAM-bounded Random Forest, 5-min FLAML AutoML); chose strictly by Validation RMSE | **Random Forest (60 trees, depth 22) won** at **`$3.8099` val / `$3.8918` test RMSE** (`MAE $1.2149`, `R² 0.9513`), beating both LLMs' LightGBM pick (`$3.9832`–`$3.9909` val) |
| **4. Testing & Verification** | Partner prompt ready ([prompt_team_partner.md](../prompts/4_testing/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Programmatic leakage audit (0/13 bill cols, scaler mean verified), sanity checks (0 neg/NaN), segment RMSE by RatecodeID/distance/borough, and Thanksgiving-week temporal holdout (Nov 24–30) | Standard metered trips (76.1%): **`$0.85` RMSE (`R² 0.9951`)**; Negotiated Rate 5 (0.68%): `$26.35`; Future week Nov 24–30: **`$4.1894` (`+7.65%`)** |

### Did Working with Two LLMs Help? (Plus Methodological Nuances)
- **Convergent priors still require empirical testing:** Both Claude (`Sonnet 5.5`) and GPT (`GPT-6 Luna`) independently picked LightGBM as the clear favorite. Benchmarking a RAM-bounded Random Forest (`max_samples=0.50`, `min_samples_leaf=5`) alongside boosting overturned both LLMs' prior by **-$0.173 val RMSE (`$3.8099` vs `$3.9832`)**.
- **Why Random Forest won in our benchmark (full transparency):** (1) Bagging averages variance on noisy negotiated (`RatecodeID=5`) and incomplete (`RatecodeID=99`) fares; (2) `PULocationID`/`DOLocationID` were kept as integer columns where deep depth-22 RF trees can partition high-cardinality IDs more finely than depth-capped GBDTs; (3) `log1p` training introduces downward Jensen bias (`residual_mean_usd = -$0.2921`) — confirmed by Raw-USD LightGBM (`$4.1173`) beating Log1p LightGBM (`$4.3826`) on identical hyperparameters; (4) FLAML's 5-min budget on 2.62M rows constrained it to `log_max_bin=6` (64 bins) and `num_leaves=14`; and (5) on a random split, hourly weather triples can act as soft timestamp identifiers (explaining the `+7.65%` Thanksgiving-week chronological shift).
- **Collinearity & feature-selection note:** Retaining raw and standardized copies (`duration_min` + `duration_min_std`, weather raw + `_std`) splits split-gain and permutation importance across affine duplicates and pushes `RatecodeID`/`rate_2` past `k=10` in the sweep.
- **Complementary guardrails & Cross-Critique:** Claude surfaced concrete implementation warnings (`HistGB` 255-category limit, pre- vs. post-trip duration scope, permutation importance), while GPT broadened the candidate family list (XGBoost/CatBoost/LightGBM). Cross-critique prompts are ready in [prompts/cross_critique_protocol.md](../prompts/cross_critique_protocol.md) (pending verbatim runs).

---

## 2. Full 9-Model Benchmark (Leakage-Free Splits, USD)

| Rank (Val) | Model | Target Space | Val RMSE ($) | Test RMSE ($) | Test MAE ($) | Test R² | Train RMSE ($) | Fit Time (s) |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Winner)** | **Random Forest (60 trees, depth 22)** | `log1p_usd` | **3.8099** | **3.8918** | **1.2149** | **0.9513** | 3.3838 | 158.8 |
| 2 | LightGBM (Fixed, Raw USD Target) | `raw_usd` | 3.9832 | 4.1173 | 1.3814 | 0.9455 | 3.7350 | 22.3 |
| 3 | LightGBM (Tuned + Early Stop, 2000 trees) | `log1p_usd` | 3.9909 | 4.1578 | 1.2774 | 0.9444 | 3.7586 | 116.9 |
| 4 | XGBoost Hist (Early Stop, 1199 trees) | `log1p_usd` | 4.0850 | 4.2755 | 1.2962 | 0.9412 | 3.8180 | 171.9 |
| 5 | LightGBM (Fixed, Log Target) | `log1p_usd` | 4.2116 | 4.3826 | 1.3917 | 0.9382 | 4.2087 | 23.5 |
| 6 | HistGradientBoostingRegressor (sklearn) | `log1p_usd` | 4.2376 | 4.4223 | 1.3842 | 0.9371 | 4.2438 | 59.7 |
| 7 | FLAML AutoML (5 min, chose `lgbm`) | `log1p_usd` | 4.4894 | 4.6978 | 1.4729 | 0.9290 | 4.4707 | 300.0 |
| 8 | Ridge Regression (Linear Baseline) | `raw_usd` | 6.7502 | 6.8632 | 3.5688 | 0.8485 | 6.7786 | 1.0 |
| 9 | Mean Predictor (Reference Floor) | `raw_usd` | 17.6605 | 17.6338 | 11.7166 | 0.0000 | 17.5441 | 0.01 |

---

## Stages 2b and 2c: Testing the LLM Recommendations

We asked Claude Sonnet 5.5 and GPT-6 Chat open questions about transformation and feature selection
([2b replies](../prompts/2b_transformation/), [2c replies](../prompts/2c_feature_selection/)).
We then tested each recommendation in
[the experiment notebook](../notebooks/2b_2c_transformation_feature_selection_experiments.ipynb).

**Setup.** We used the team's pipeline unchanged: the same 72/8/20 split (seeds 42/43), the same validity rules,
preprocessing fitted on the training split only, and the same 60 features. Every experiment trains the same
LightGBM (300 trees, raw-dollar target) and changes one thing. The splits have 2,621,551 training,
291,030 validation and 728,475 test trips. We made decisions on validation RMSE and report test RMSE alongside.
With the team's 30 features, this model reproduces the team's benchmark exactly ($4.0003 validation, $4.1320 test).

### Results

Deltas are compared with the 60-feature reference (E0). A negative delta is an improvement.

| # | Experiment | Source of the idea | Features | Val RMSE | Δ val | Test RMSE | Δ test |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | All 60 features (reference) | — | 60 | $3.9557 | — | $4.1043 | — |
| E1 | log1p target, `expm1` back to dollars | Both LLMs warned against it | 60 | $4.2424 | +$0.287 (+7.3%) | $4.4250 | +$0.321 |
| E2 | log1p target with Duan smearing | Both LLMs suggested this fix | 60 | $4.2478 | +$0.292 (+7.4%) | $4.4266 | +$0.322 |
| E3 | Drop scaled and log copies | Both: useless for trees | 53 | $3.9558 | +$0.000 | $4.1012 | −$0.003 |
| E4 | Zone and rate IDs as categorical | Both: IDs are labels | 60 | $3.9282 | −$0.028 (−0.7%) | $4.0913 | −$0.013 |
| E5 | Drop the weather group | Claude: drop it. GPT: keep and test | 44 | $4.6308 | +$0.675 (+17.1%) | $4.7249 | +$0.621 |
| E6 | Drop passenger count, missing flag, VendorID, store-and-forward | Claude: "probably useless" | 56 | $4.6798 | +$0.724 (+18.3%) | $4.8211 | +$0.717 |
| E7 | Drop `passenger_count_missing` only | Claude: "probably useless" | 59 | $3.9835 | +$0.028 (+0.7%) | $4.1253 | +$0.021 |
| E8 | No duration (post-trip, without time) | Both: only known after the trip | 57 | $4.9413 | +$0.986 (+24.9%) | $5.0427 | +$0.938 |
| E9 | Pre-trip quote (no distance, duration or destination) | GPT's "Model A" | 44 | $10.7146 | +$6.759 (+171%) | $10.8079 | +$6.704 |
| E10 | Team's selected 30 features | Team | 30 | $4.0003 | +$0.045 (+1.1%) | $4.1320 | +$0.028 |
| E11 | Drop the 16 features that rank below a random-noise column | Claude's noise probe | 44 | $3.9545 | −$0.001 | $4.1024 | −$0.002 |

Data: [results.csv](transformation_feature_selection/results.csv), [rmse_by_rate.csv](transformation_feature_selection/rmse_by_rate.csv), [noise_probe.csv](transformation_feature_selection/noise_probe.csv).

### What we learned

**Where both LLMs were right**
- **Log target (E1).** Training on log(fare) raised validation RMSE by 7.3%. This matches both LLMs' warning
  that log-space training optimizes relative error, while dollar RMSE is driven by expensive trips.
- **Duplicate copies (E3).** Removing the 7 scaled and log copies changed nothing. Each experiment also
  fit about 20% faster.
- **Zone IDs as categories (E4).** This gave the only clear improvement: −$0.028 on validation and −$0.013 on test.

**Where the LLMs' advice failed in our data**
- **Smearing (E2).** Both LLMs suggested Duan's smearing correction for the log target. It did not help,
  and RMSE was slightly worse. The bias from converting back was not the main problem; the loss mismatch
  that Claude also mentioned was. We kept the raw target.
- **Weather (E5).** Claude expected weather to be "nearly useless." GPT said to keep it and test it as a group.
  Removing the group raised RMSE by 17%, so GPT's approach was correct. One caution: with a random split
  inside one month, hourly weather values also identify the hour of the month. Part of this effect may be
  time-specific patterns rather than weather. A time-based split, like the team's Thanksgiving-week test,
  would separate the two.
- **"Probably useless" features (E6).** Claude listed passenger count, its missing flag, VendorID and
  store-and-forward as useless. Removing them raised RMSE by 18%. VendorID ranks 8th of 61 in
  permutation importance.

**Where our own check corrected the team's earlier reading**
- **Missing flag (E7).** The team's earlier permutation test ranked `passenger_count_missing` #1.
  Retraining without it cost only 0.7%. Every flagged trip also has `RatecodeID = 99`, so most of its
  information is already in the rate code. A high permutation importance does not mean a feature is
  irreplaceable. Claude's 2c reply recommended permuting correlated groups together for this reason.
- **Feature selection (E10 vs. E11).** The team's 30 features cost 1.1% on validation with this model.
  Claude's noise probe dropped 16 features with no loss, leaving 44. The features the team's selection
  dropped but that still carry signal include `rate_4`, `same_borough` and `DO_EWR`.

**Leakage and the prediction scenario (E8, E9)**

Both LLMs said duration is known only after the trip. Removing it raised RMSE by 25%. On standard metered
trips, RMSE tripled from $0.97 to $3.01, because the meter charges for time in slow traffic. JFK flat fares
barely changed ($0.89 to $1.01). A true pre-trip quote raised RMSE to $10.71. We kept duration and distance
and state the scenario explicitly: **the model estimates the fare after the trip from its recorded
attributes. It is not a pre-trip quote.**

| Rate code | Test trips | RMSE, all 60 | RMSE, no duration |
| --- | ---: | ---: | ---: |
| 1 standard | 554,147 | $0.974 | $3.008 |
| 2 JFK flat | 19,151 | $0.892 | $1.012 |
| 3 Newark | 2,416 | $4.663 | $7.140 |
| 4 Nassau/Westchester | 1,888 | $34.397 | $41.976 |
| 5 negotiated | 4,950 | $25.466 | $25.603 |
| 99 unknown (mostly Flex Fare) | 145,923 | $6.536 | $6.824 |

### Decisions

| Decision | Kept or rejected | Evidence |
| --- | --- | --- |
| Raw-dollar target | Kept (both LLMs agreed) | E1, E2 |
| Drop scaled and log copies for tree models | Accepted | E3: no loss, faster |
| Zone and rate IDs as categorical | Accepted | E4: −0.7% validation RMSE |
| Drop weather | Rejected (Claude) | E5: +17% |
| Drop passenger, vendor and store columns | Rejected (Claude) | E6: +18% |
| Keep duration, with a post-trip scenario stated | Accepted, scenario made explicit (both LLMs) | E8, E9 |
| Noise-probe selection (44 features) over top-30 | Recommended | E11 vs. E10 |

---

## 3. Trained Pipeline vs. Direct LLM Prediction (Same 30 Frozen Held-Out Trips)

Frozen benchmark files in `results/direct_llm_prediction/` (`seed=2026`, including `VendorID`, `relative_humidity_2m`, `wind_speed_10m` for feature parity with the trained model):
- Training context given to both LLMs (with target): `train_context_50_with_target.csv` (50 real **stratified** rows covering all 6 TLC rate codes: Rate 1=32, 99=8, 2=4, 3=2, 4=2, 5=2)
- Held-out test features given to both LLMs (no target): `test_trips_30_features.csv` (30 unbiased random test rows; note `P(0 Rate-5 negotiated outliers in 30) = (1 - 0.0068)^30 = 81.5%`, explaining why RF RMSE is `$0.9950` on this draw vs. `$3.8918` across all 728,475 test trips)
- Ground truth held separately: `test_trips_30_ground_truth.csv`

| Method | RMSE (USD) | MAE (USD) | R² | Notes |
| --- | :---: | :---: | :---: | --- |
| **Final Trained Pipeline (Random Forest)** | **0.9950** | **0.6090** | **0.9972** | Trained on 2.62M leakage-free trips |
| Ridge Linear Baseline | 4.5227 | 2.9967 | 0.9414 | Linear model on same 30 selected features |
| Direct Prediction — Claude (`Sonnet-5.5 / Opus-5.5`) | *Pending CSV* | *Pending CSV* | *Pending CSV* | Save `claude_predictions_30.csv` & run `scripts/score_llm_results.py` |
| Direct Prediction — GPT (`GPT-6 chat / 6.2-sol`) | *Pending CSV* | *Pending CSV* | *Pending CSV* | Save `gpt_predictions_30.csv` & run `scripts/score_llm_results.py` |

---

## 4. Verification & Dataset-Awareness Check (5 Masked Real Rows)

Frozen test files in `results/dataset_awareness/` (`seed=333`): `masked_rows_5.csv` (15 masked values across `fare_amount`, `tip_amount`, `total_amount`) and `masked_rows_5_ground_truth.csv`.

| Check | Claude (`Sonnet-5.5 / Opus-5.5`) | GPT (`GPT-6 chat / 6.2-sol`) |
| --- | --- | --- |
| Asked to describe Nov 2025 TLC dataset | *Pending verbatim paste -> `prompts/dataset_awareness/claude_01.md`* | *Pending verbatim paste -> `prompts/dataset_awareness/gpt_01.md`* |
| Masked 5-row completion (exact hits out of 15) | *Pending CSV -> `claude_guesses_5.csv`* | *Pending CSV -> `gpt_guesses_5.csv`* |
| Conclusion | Run `python scripts/score_llm_results.py` after pasting both replies to verify domain-rule reasoning vs. memorization | Run `python scripts/score_llm_results.py` after pasting both replies to verify domain-rule reasoning vs. memorization |
