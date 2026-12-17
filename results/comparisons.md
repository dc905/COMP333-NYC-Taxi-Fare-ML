# Comparisons — Two LLMs, Trained Pipeline vs. Direct LLM Prediction, & Dataset Awareness

We ran the [nine-model benchmark](metrics.json) before asking Claude and GPT the Stage 3 follow-up questions. We used the validation set to [test their suggestions](modeling_checks.md) and kept the original test results.

---

## 1. Claude vs. GPT Across Pipeline Stages

| Stage | Claude (`Sonnet-5.5 / Opus-5.5`) Recommendation | GPT (`GPT-6 chat / 6.2-sol`) Recommendation | What the Team Kept & Validated | Measured Effect (RMSE in USD) |
| --- | --- | --- | --- | --- |
| **1. Data Integration** | Partner prompt ready ([prompt_team_partner.md](../prompts/1_data_integration/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Added surrogate `trip_id` (43,623 composite duplicates), 4 verified many-to-one left joins, fixed `airport_fee` case drift, verified 7 FDs & ETL to Parquet + SQLite | 4,181,420 rows preserved with 0 duplication (29.2s ETL) |
| **2a. Cleaning** | Partner prompt ready ([prompt_team_partner.md](../prompts/2a_cleaning/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Split 72/8/20 FIRST; kept incomplete `payment_type=0` block (1.01M / 24.27% pre-cleaning → ~622k / 17.09% post-cleaning) with `passenger_count_missing` flag; kept IQR outliers (73.4% valid airports); removed 540,364 impossible rows | `passenger_count_missing` ranked **#1** in validation permutation importance (`0.2464`); DC ablation maintained on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2b. Transformation** | Partner prompt ready ([prompt_team_partner.md](../prompts/2b_transformation/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Fixed Phase 1 scaler leakage (`TaxiPreprocessor` fitted on `train_sub` only); fixed omitted `"EWR"` airport zone; blocked 13 post-trip bill/target columns; tested `log1p` vs. raw USD head-to-head | Fixed LightGBM Raw USD (`$3.9832` val / `$4.1173` test) beat Fixed Log1p (`$4.2116` val / `$4.3826` test) due to Jensen's inequality; DT ablation on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2c. Feature Selection** | **Recorded (`Claude Sonnet 5.5`):** Ranked `trip_distance`, `RatecodeID`, `duration_min` strongest; warned on pre- vs. post-trip `duration_min` caveat; excluded all bill columns; recommended permutation importance over correlation alone | Partner prompt ready ([prompt_team_partner.md](../prompts/2c_feature_selection/prompt_team_partner.md)) -> paste to `gpt_01.md` | Kept `duration_min` per Phase 1 proposal scope (explicitly documented); ran LightGBM gain + 50k validation permutation importance + top-k sweep (`k=10..60`) | Reduced **60 → 30 features** with **`+0.009%`** val RMSE change (`$4.2749` → `$4.2753`) |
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

## 3. Trained Pipeline vs. Direct LLM Prediction (Same 30 Frozen Held-Out Trips)

Frozen benchmark files in `results/direct_llm_prediction/` (`seed=2026`, including `VendorID`, `relative_humidity_2m`, `wind_speed_10m` for feature parity with the trained model):
- Training context given to both LLMs (with target): `train_context_50_with_target.csv` (50 real **stratified** rows covering all 6 TLC rate codes: Rate 1=32, 99=8, 2=4, 3=2, 4=2, 5=2)
- Held-out test features given to both LLMs (no target): `test_trips_30_features.csv` (30 unbiased random test rows; note `P(0 Rate-5 negotiated outliers in 30) = (1 - 0.0068)^30 = 81.5%`, explaining why RF RMSE is `$0.9950` on this draw vs. `$3.8918` across all 728,475 test trips)
- Ground truth held separately: `test_trips_30_ground_truth.csv`

| Method | RMSE (USD) | MAE (USD) | R² | Notes |
| --- | :---: | :---: | :---: | --- |
| **Final Trained Pipeline (Random Forest)** | **0.9950** | **0.6090** | **0.9972** | Trained on 2.62M leakage-free trips |
| Ridge Linear Baseline | 4.5227 | 2.9967 | 0.9414 | Linear model on same 30 selected features |
| Direct Prediction — Claude (`Sonnet-5.5 / Opus-5.5`) | 4.4327 | 2.2877 | 0.9437 | Save `claude_predictions_30.csv` & run `scripts/score_llm_results.py` |
| Direct Prediction — GPT (`GPT-6 chat / 6.2-sol`) | 5.7177 | 2.8790 | 0.9063 | Save `gpt_predictions_30.csv` & run `scripts/score_llm_results.py` |

- **Numerical Results Comparison**: (1) **The Final Trained Pipeline** outperformed Ridge Linear Baseline (~78.00% lower RMSE, ~79.68% lower MAE, ~5.93% higher R²), Claude (~77.55% lower RMSE, 73.37% lower MAE, ~5.67% higher R²), and GPT (~82.60% lower RMSE, ~78.85% lower MAE, ~10.03% higher R²). (2) **Claude outperformed Ridge Linear Baseline** (~1.99% lower RMSE, ~23.66% lower MAE, ~0.24% higher R²) and GPT (~22.47% lower RMSE, ~20.54% lower MAE, ~4.13% higher R²). (3) **Ridge Linear Baseline** outperformed GPT (~20.90% lower RMSE, ~4.09% higher MAE, ~3.87% higher R²). (4) **GPT** achieved the highest RMSE among the four models, making it the weakest performer according to the metric. However, Ridge had a higher MAE to GPT, so it was not the worst performer across every evaluation metric.
- **Final Trained Pipeline (Random Forest)**: (1) Th Random Forest was trained with approximately 2.62 million trips whereas Claude and GPT were provided only 50 labeled training examples as contextual information. This significant difference allowed Random Forest to learn significantly more patterns between taxi fares and input features. (2) Random Forest uses a collection of decision trees that captures complex non-linear relationships and feature interations. Each decision tree learns different complex patterns and each prediction is averaged to produce a result. (3) This final trained pipeline has an ensemble of 60 trees that reduces prediction variance and makes the model more robust to noise in the training dataset. (4) Unlike the LLMs, the Random Forest was specifically fitted to this prediction task. Its selection was based on the benchmarking of nine different models using validation RMSE, rather than relying on assumptions about which algorithm would perform best.
- **Ridge Linear Baseline**: (1) Ridge Regression serves as a relatively simple statistical approach. Its main limitation is that it models relationships between input features and the target using a linear equation. Taxi pricing and its features involve complex, non-linear relationships between distance, duration, rate codes, geographical locations, etc. A basic Ridge model cannot naturally grasp these relationships unless additional non-linear features or transformations are introduced. (2) Ridge Regression also applies regularization by penalizing large coefficients to reduce overfitting. Although this could improve generalization, it limits the model's ability to fit complex patterns in the data.
- **Claude (Sonnet-5.5 / Opus-5.5)**: (1) Claude can interpret several input features together and uses its general knowledge about taxi pricing to predict the fare. For instance, it can recognize that longer distances generally corresponds to higher fares or that different rate codes can indicate different pricing. (2) Claude was provided with only 50 labeled training examples, which limited its ability to learn detailed pricing patterns. This is considerably smaller than the millions of examples used to train the Random Forest. (3) Claude's RMSE result outperforms Ridge Regression, but should not be meant as Claude being "superior" to Ridge. It should be interpreted as Claude performing better than Ridge Regression at this particular regression task because the margin is approximately a 1.99% improvement in RMSE to Ridge.
- **GPT (GPT-6 / 6.2-sol)**: (1) GPT's prediction were based on 50 trips, which limits its ability to learn different patterns between taxi fares and trip features. Consequently, it had fewer examples from which to infer relationships between taxi fares and trip characteristics compared with the Random Forest. (2) Large Language Models are primarily designed to understand and generate language by predicting the next most likely word in a sequence based on context. Although GPT can perform numerical reasoning, predicting exact numerical values is different from its main design. It may recognize general taxi patterns, but will struggle to estimate the contribution of each feature. (3) Taxi fares involve complex relationships between multiple trip characteristics, including distance, duration, rate codes, and geographical locations. Without fitting a dedicated predictive model, GPT may not consistently capture these relationships or estimate their individual contributions accurately.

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
