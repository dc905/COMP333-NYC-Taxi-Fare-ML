# Comparisons — Two LLMs, Trained Pipeline vs. Direct LLM Prediction, & Dataset Awareness

We ran the [nine-model benchmark](metrics.json) before asking Claude and GPT the Stage 3 follow-up questions. We used the validation set to [test their suggestions](modeling_checks.md) and kept the original test results.

---

## 1. Claude vs. GPT Across Pipeline Stages

| Stage | Claude (`Sonnet-5.5 / Opus-5.5`) Recommendation | GPT (`GPT-6 chat / 6.2-sol`) Recommendation | What the Team Kept & Validated | Measured Effect (RMSE in USD) |
| --- | --- | --- | --- | --- |
| **1. Data Integration** | [Claude Sonnet 5.5](../prompts/1_data_integration/claude_01.md): Open-Meteo labels the whole series with one UTC offset, so the 720-row weather file (a true New York November has 721 hours) may be shifted by an hour for part of the month; re-download in GMT and convert; a row-count check is too weak, add match-rate and content checks with `validate="many_to_one"`; flag the repeated 1 AM hour; read the zone file with `keep_default_na=False`; check the 43,623 repeated keys for charge and reversal pairs; build `trip_id` from the raw row position | [GPT-6 Chat](../prompts/1_data_integration/gpt_01.md): same 720 vs 721 concern; normalize timestamps to UTC; row count is necessary but insufficient (check right-side key uniqueness, match rates and `trip_id` preservation after each join); keep zones 264/265 as an Unknown category; use a source-based `trip_id`; test whether weather helps with a with/without ablation | Central Park hourly weather join; 4 many-to-one left joins with uniqueness asserts and an exact row-count check; 0 unmatched zone IDs; sequential `trip_id` assigned after the November filter; `airport_fee` -> `Airport_fee` rename kept as a safeguard; EWR counted with the airport zones; 7 functional dependencies verified. Not adopted: UTC re-download, `validate=` and match indicators, a source-row `trip_id`. We used the weather file as downloaded, so the possible one-hour shift before the Nov 2 clock change is an untested limitation | 4,181,420 rows preserved with 0 duplication (35.2 s ETL); no RMSE effect measured for the timestamp question |
| **2a. Cleaning** | [Claude Sonnet 5.5](../prompts/2a_cleaning/claude_01.md): `payment_type = 0` is documented as Flex Fare, a different pricing process, not just missing data; the flag is redundant with `payment_type == 0` but harmless for trees; do not silently fill `congestion_surcharge` and `Airport_fee` with 0; report RMSE for Flex and metered trips separately; audit high fares (no upper bound); set speed to NaN instead of `inf`; do not merge zones 264 and 265; `fare > 0` filters on the target, so call the metric RMSE on valid completed trips | [GPT-6 Chat](../prompts/2a_cleaning/gpt_01.md): keep the 1.01M trips with the missingness flag; keep `payment_type = 0` as its own category and add interactions; add indicators for the other four columns; use `"Unknown"` instead of `"N"` for store-and-forward; refine the 80 mph rule for trips under 2-3 minutes; do not filter test rows on the target; fit imputation on training only; keep the IQR outliers | Split 72/8/20 first; train-only `passenger_median` and `store_and_fwd_mode`; kept all `payment_type = 0` trips with the `passenger_count_missing` flag; `RatecodeID` nulls set to 99; kept the IQR outliers (73.4% airport trips); removed 540,364 impossible rows (12.92%); `congestion_surcharge` and `Airport_fee` are blocked as billing columns, so never imputed or used; zones 264/265 stay separate IDs. Not adopted: interaction terms (Random Forest learns them), `payment_type` as a feature (blocked as a post-trip billing field), extra indicators, the speed refinement (only 1,171 trips are removed by the 80 mph rule alone), a $3 minimum fare, and not filtering the test set on `fare_amount` | Test RMSE $6.75 for the `payment_type = 0` block vs $2.98 for complete records; `passenger_count_missing` ranked #1 in validation permutation importance (`0.2464`); DC ablation maintained on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2b. Transformation** | [Claude Sonnet 5.5](../prompts/2b_transformation/claude_01.md): keep the raw-dollar target (log training is biased low and optimizes the wrong loss), with smearing as the fix if logs are used; no scaling or log copies for trees; zone IDs as categories; state whether the task is pre-trip or post-trip. | [GPT-6 Chat](../prompts/2b_transformation/gpt_01.md): same target advice and smearing fix; scaling only for Ridge; target or frequency encoding for zone IDs; add average speed and route-pair features; flagged distance, duration and dropoff as post-trip information. | Tested each point with one fixed LightGBM on the team's split ([notebook](../notebooks/2b_2c_transformation_feature_selection_experiments.ipynb)). Kept the raw target. Rejected smearing, which did not help. Accepted dropping the 7 copies and treating IDs as categories. Did not add average speed (Claude: noisy, mainly a cleaning check) or route pairs (tens of thousands of levels). | Log target **+$0.287 val (+7.3%)**; smearing +$0.292; dropping copies $0.000 and about 20% faster fits; categorical IDs **−$0.028 val / −$0.013 test**. [Details](#stages-2b-and-2c-testing-the-llm-recommendations) |
| **2c. Feature Selection** | [Claude Sonnet 5.5](../prompts/2c_feature_selection/claude_01.md) (earlier reply: [Claude Sonnet 5.5](../prompts/2c_feature_selection/Claude%20Sonnet%205.5)): drop scaled and log duplicates; called weather, passenger count, its missing flag and VendorID "probably useless"; select with permutation importance, a random-noise probe and group removal; duration is post-trip only. | [GPT-6 Chat](../prompts/2c_feature_selection/gpt_01.md): drop scaled duplicates; keep weather and test it as a group; use grouped ablation on validation RMSE; split the task into a pre-trip model (no distance, duration or destination) and a post-trip model. | Ran both LLMs' group removals, Claude's noise probe and GPT's pre-trip scenario. Rejected Claude on weather and on the passenger and vendor columns. Found the missing flag is mostly redundant with `RatecodeID = 99`. Kept duration and stated the post-trip scenario. | Drop weather **+$0.675 (+17%)**; drop passenger and vendor **+$0.724 (+18%)**; drop missing flag only +$0.028; no duration **+$0.986 (+25%)**, with metered-trip RMSE rising from $0.97 to $3.01; pre-trip **$10.71**; noise probe 60 → 44 features at −$0.001; team's top-30 +$0.045 (+1.1%). [Details](#stages-2b-and-2c-testing-the-llm-recommendations) |
| **3. Modeling** | [Claude Sonnet 5.5](../prompts/3_modeling/claude_02.md) predicted that the forest would gain most on rates 5 and 99. It suggested a paired comparison before using latency to break a tie. | [GPT-6 Chat](../prompts/3_modeling/gpt_02.md) suggested checking minimum leaf size and early stopping in dollars. It favored the lowest validation RMSE for the official ranking. | We kept the original validation rule and checked the [training code](../scripts/run_modeling_and_verification.py). Both LLMs asked about LightGBM row sampling. It was active in the tuned run (`subsample=0.8`, `subsample_freq=1`). | Random Forest ranked first among nine models with validation RMSE $3.8099 and test RMSE $3.8918. The best LightGBM had validation RMSE $3.9832. |
| **4. Testing & Verification** | [Claude Sonnet 5.5](../prompts/4_testing/claude_01.md) questioned fare-based exclusions and suggested scoring both models on the same unseen trips. | [GPT-6 Chat](../prompts/4_testing/gpt_01.md) proposed a six-field duplicate check and comparing retention by payment type on the same split. | We used the [same prompt](../prompts/4_testing/prompt_team_partner.md), checked both concerns and kept the recorded-trip scope from Phase 1. See Section 4. | Random test RMSE $3.8918. Nov 24–30 RMSE $4.1894 (+$0.2976, +7.65%). The review changed how we interpret these scores. We did not refit the model for this review. |

### Did working with two LLMs help?

Both [Claude](../prompts/3_modeling/Claude%20Sonnet%205.5) and [GPT](../prompts/3_modeling/GPT-6%20Luna) initially recommended LightGBM. We included it in our comparison of nine models. Random Forest had the lowest validation RMSE ($3.8099), about $0.17 lower than the best LightGBM ($3.9832).

Claude expected Random Forest to do especially well on rate codes 5 and 99. When we [checked each rate code](modeling_checks.md), the forest actually did worse on both groups than fixed LightGBM trained on dollar fares. Most of the gain came from just 753 trips with rate code 4. When we trained both models on log fares, the forest did better on rates 5 and 99, but they accounted for only 26% of the drop in squared error.

The [follow-up prompt](../prompts/3_modeling/prompt_team_partner.md) asked how to break a tie within $0.05. FLAML and tuned LightGBM were nearly $0.50 apart on validation ($4.4894 vs. $3.9909), so we didn't need a tie-breaker.

Both LLMs asked how FLAML used the validation data. We passed training and validation rows separately with `eval_method="holdout"`, but we don't have a record of the rows FLAML used for any internal refit. We also checked the training targets. HistGradientBoosting and XGBoost both used log fares. FLAML searched on log fares, and tuned LightGBM and XGBoost used them for early stopping. We converted predictions back to dollars with `expm1` before ranking the models. Reusing the validation set for feature selection, tuning and ranking may have made the scores optimistic.

Several features appear twice, once in their original units and once standardized. For example, both `duration_min` and `duration_min_std` made the top 30. That makes it harder to interpret either column's importance on its own.

Claude questioned why we excluded trips with nonpositive fares. We found that 73,486 of those trips passed every other filter. GPT suggested checking which trips we kept. Only 61.39% of Flex Fare trips survived cleaning, compared with 95.35% of other trips. These checks helped us explain which trips our test score covers (Section 4).

We then asked [Claude Sonnet 5.5 and GPT-6 Chat](../prompts/3_modeling/cross_critique_inputs.md) to review each other's advice. [GPT](../prompts/3_modeling/critique_gpt_on_claude.md) suggested testing extra features alongside larger leaves. [Claude](../prompts/3_modeling/critique_claude_on_gpt.md) warned that large leaves could hide patterns in rare trips and suggested checking Flex Fare separately.

In our [four LightGBM runs](modeling_checks.md), adding six features reduced validation RMSE from $3.9771 to $3.7751 with the minimum leaf size fixed at 50. Raising the minimum to 1,000 made both feature sets perform worse. The extra features helped on airport trips, while Flex Fare RMSE stayed near $6.82. We kept the original model choice because this follow-up used fewer training trips and reused the validation set.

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
E10 used the same 30 features and split as the benchmark. Its 300 trees and learning rate of 0.06 gave validation RMSE of $4.0003 and test RMSE of $4.1320. The main benchmark used 400 trees and a learning rate of 0.05, with $3.9832 on validation and $4.1173 on test. We compare E10 with E0 to measure the effect of feature selection.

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
- Held-out test features given to both LLMs (no target): `test_trips_30_features.csv` (30 unbiased random test rows; note `P(0 Rate-5 negotiated outliers in 30) = (1 - 0.0068)^30 = 81.5%`, so use caution when comparing RF RMSE of `$0.9950` on this draw vs. `$3.8918` across all 728,475 test trips)
- Ground truth held separately: `test_trips_30_ground_truth.csv`

| Method | RMSE (USD) | MAE (USD) | R² | Notes |
| --- | :---: | :---: | :---: | --- |
| **Final Trained Pipeline (Random Forest)** | **0.9950** | **0.6090** | **0.9972** | Trained on 2.62M leakage-free trips |
| Raw Ridge | 17.3169 | 11.3627 | 0.1405 | Nine original inputs, same 30 trip IDs in the final notebook |
| Ridge (30 selected features) | 4.5227 | 2.9967 | 0.9414 | Linear model on same 30 selected features |
| Direct Prediction — Claude (`Sonnet-5.5 / Opus-5.5`) | 4.4327 | 2.2877 | 0.9437 | [Claude predictions](direct_llm_prediction/claude_predictions_30.csv) |
| Direct Prediction — GPT (`GPT-6 chat / 6.2-sol`) | 5.7177 | 2.8790 | 0.9063 | [GPT predictions](direct_llm_prediction/gpt_predictions_30.csv) |

In the [final notebook](../notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb) the raw baseline uses the same 30 IDs as the other methods. On trip `2791897`, the actual fare was $84.20. Random Forest predicted $80.32, Claude $65.00 and GPT $66.41. This trip accounts for 62.5% of Claude's squared error and 32.3% of GPT's. The small sample makes the ranking sensitive to individual trips.

- **Results on these trips.** The forest reduced RMSE by about 78% compared with Ridge using 30 features, 78% compared with Claude and 83% compared with GPT. Claude scored about 2% lower than the prepared Ridge model on RMSE. GPT had higher RMSE but slightly lower MAE than that Ridge model.
- **Final Trained Pipeline (Random Forest)**: (1) The Random Forest was trained with approximately 2.62 million trips whereas Claude and GPT were provided only 50 labeled training examples as contextual information. This significant difference allowed Random Forest to learn significantly more patterns between taxi fares and input features. (2) Random Forest uses a collection of decision trees that captures complex non-linear relationships and feature interations. Each decision tree learns different complex patterns and each prediction is averaged to produce a result. (3) This final trained pipeline has an ensemble of 60 trees that reduces prediction variance and makes the model more robust to noise in the training dataset. (4) Unlike the LLMs, the Random Forest was specifically fitted to this prediction task. Its selection was based on the benchmarking of nine different models using validation RMSE, rather than relying on assumptions about which algorithm would perform best.
- **Ridge with 30 features**: (1) Ridge Regression serves as a relatively simple statistical approach. Its main limitation is that it models relationships between input features and the target using a linear equation. Taxi pricing and its features involve complex, non-linear relationships between distance, duration, rate codes, geographical locations, etc. A basic Ridge model cannot naturally grasp these relationships unless additional non-linear features or transformations are introduced. (2) Ridge Regression also applies regularization by penalizing large coefficients to reduce overfitting. Although this could improve generalization, it limits the model's ability to fit complex patterns in the data.
- **Claude (Sonnet-5.5 / Opus-5.5)**: (1) Claude can interpret several input features together and uses its general knowledge about taxi pricing to predict the fare. For instance, it can recognize that longer distances generally correspond to higher fares or that different rate codes can indicate different pricing. (2) Claude was provided with only 50 labeled training examples, which limited its ability to learn detailed pricing patterns. This is considerably smaller than the millions of examples used to train the Random Forest. (3) Claude's RMSE result outperforms Ridge Regression, but should not be meant as Claude being "superior" to Ridge. It should be interpreted as Claude performing better than Ridge Regression at this particular regression task because the margin is approximately a 1.99% improvement in RMSE over Ridge with 30 features.
- **GPT (GPT-6 / 6.2-sol)**: (1) GPT's predictions were based on 50 trips, which limits its ability to learn different patterns between taxi fares and trip features. Consequently, it had fewer examples from which to infer relationships between taxi fares and trip characteristics compared with the Random Forest. (2) Large Language Models are primarily designed to understand and generate language by predicting the next most likely word in a sequence based on context. Although GPT can perform numerical reasoning, predicting exact numerical values is different from its main design. It may recognize general taxi patterns, but will struggle to estimate the contribution of each feature. (3) Taxi fares involve complex relationships between multiple trip characteristics, including distance, duration, rate codes, and geographical locations. Without fitting a dedicated predictive model, GPT may not consistently capture these relationships or estimate their individual contributions accurately.

---

## 4. Verification & Dataset-Awareness Check

### Testing the final model

We chose the Random Forest by validation RMSE. Its train, validation and random test RMSE were $3.3838, $3.8099 and $3.8918. The [verification report](verification_report.md) records 17 passing checks. The splits had no shared trip IDs, none of the 13 blocked columns appeared in the 30 features, and the scaler's temperature mean matched the training subset. Both LLMs asked when the features become available. Phase 1 (Section A, p. 2) specifies recorded trips, so we kept actual distance, duration and the final rate code. A pickup-time estimate would require a different feature set.

### What we checked after the two replies

We ran [check_test_mix.py](../scripts/check_test_mix.py) on the November Parquet file with the original split seeds and cleaning rules.

- **Duplicate trips.** Both LLMs pointed out that different IDs can hide identical trips. We used GPT's six fields (vendor, pickup and drop-off times, both zone IDs and distance). No fingerprint appeared in more than one cleaned split. This check can still miss near duplicates.
- **Cleaning.** Claude questioned the use of the target to filter test trips. Keeping all other rules fixed, we found that 73,486 additional test rows would qualify without the positive-fare rule. We kept the original score for consistency across models. It applies only to cleaned trips with positive fares. We did not measure RMSE on the excluded rows.
- **Retention.** Following GPT's suggestion, we compared the same random test split before and after cleaning. We kept 124,530 of 202,859 Flex Fare trips (61.39%) and 603,945 of 633,425 other trips (95.35%). The cleaned test set therefore gives less weight to a group with larger errors.

### Where the errors came from

All 728,475 test predictions were finite and nonnegative. We found 77.63% within $1, 87.05% within $2 and 95.05% within $5. A few large errors can raise RMSE much more than MAE ($1.2149). To see which groups mattered most, we estimated each rate code's share of total squared error as `group size × group RMSE² / (test size × test RMSE²)` using [saved metrics](metrics.json).

- Unknown rates (99) accounted for 20.03% of trips and about **56.34% of squared error**. Negotiated fares (5) had the highest RMSE ($26.35), but only 0.68% of trips and 31.15% of squared error. We would investigate unknown rates first.
- We also checked airports, distance, pickup borough and record completeness. Both LLMs identified payment type 0 as Flex Fare, which we confirmed in the [TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf). The code groups trips by missing passenger count. That flag matched payment type 0 on every cleaned random test row. Flex Fare RMSE was $6.75 versus $2.98 for other trips. All 124,530 Flex Fare trips had missing rate codes, which the pipeline filled with 99. Adding their error share to the rate 99 share would count them twice.

Both LLMs suggested reporting squared error shares. This supported our earlier calculation. GPT also raised the possibility that standard trips might dominate because they are common. They made up 76.07% of trips but only 3.65% of squared error.

### Thanksgiving week

For the time split, the team refit preprocessing and the forest on Nov 1–20, reserved Nov 21–23 and tested on Nov 24–30. RMSE rose 7.65%. We [checked the trip mix](../scripts/check_test_mix.py) using the same split and cleaning functions.

| Test set | Trips | Airport share | Flex Fare share | Mean trip speed | Mean pickup temperature |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 728,475 | 8.84% | 17.09% | 10.54 mph | 46.53°F |
| Nov 24–30 | 682,672 | 9.99% | 15.35% | 11.06 mph | 44.37°F |

Airport share and average speed rose while temperature fell. Flex Fare share fell, so a larger share of these trips cannot explain the increase in RMSE. As GPT pointed out, a change in trip mix and a change in accuracy within each group can both affect RMSE. Training sizes also differed.

We could not run Claude's same-trip comparison, daily RMSE or GPT's worst-1% error analysis from the saved summaries. These require individual predictions. The time split also reused the feature list and model family selected on the full month's random split. A stricter check would repeat both choices using only dates before Nov 24.

### Five masked trips

We asked [Claude Sonnet 5.5](../prompts/dataset_awareness/claude_01.md) and [GPT-6 Chat](../prompts/dataset_awareness/gpt_01.md) to describe the file and estimate 15 hidden amounts using the [same prompt](../prompts/dataset_awareness/prompt_dataset_awareness.md) and [five trips](dataset_awareness/masked_rows_5.csv). Both listed all 20 original columns and identified rate code 99 as unknown. Claude highlighted missing fields for payment type 0. GPT recognized that we added the trip ID and zone names. Neither could confirm seeing this file during training.

| Model | Fare RMSE | Fare MAE | Tip MAE | Total MAE | Matches (fare / tip / total) |
| --- | ---: | ---: | ---: | ---: | --- |
| Claude Sonnet 5.5 | $2.05 | $1.54 | $0.56 | $2.10 | 3/15 (1 / 1 / 1) |
| GPT-6 Chat | $2.54 | $2.24 | $0.67 | $2.76 | 0/15 (0 / 0 / 0) |

The [scoring script](../scripts/score_llm_results.py) counts a match within $0.01 and reports MAE for each column. We also calculated fare RMSE on the same five rows. Claude's three matches came from one trip (`2216616`). Both models assumed a 20% tip, so getting the fare right can also help predict the tip and total. The sample required a positive tip and a recorded passenger count. All five trips used the standard rate. Claude was closer on this sample, but five similar trips cannot establish whether either model memorized the data.