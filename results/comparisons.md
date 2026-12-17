# Comparisons — Two LLMs, Trained Pipeline vs. Direct LLM Prediction, & Dataset Awareness

> **Academic Honesty Policy:** Every number below comes from code we executed (`results/metrics.json`). Existing teammate LLM logs in `prompts/` are recorded verbatim; stages where the new partner-style prompts have not yet been pasted back from Claude (`Sonnet-5.5 / Opus-5.5`) or GPT (`GPT-6 chat / 6.2-sol`) are explicitly marked **Pending verbatim paste** and auto-populate when scored via `python scripts/score_llm_results.py`.

---

## 1. Claude vs. GPT Across Pipeline Stages

| Stage | Claude (`Sonnet-5.5 / Opus-5.5`) Recommendation | GPT (`GPT-6 chat / 6.2-sol`) Recommendation | What the Team Kept & Validated | Measured Effect (RMSE in USD) |
| --- | --- | --- | --- | --- |
| **1. Data Integration** | Partner prompt ready ([prompt_team_partner.md](../prompts/1_data_integration/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Added surrogate `trip_id` (43,623 composite duplicates), 4 verified many-to-one left joins, fixed `airport_fee` case drift, verified 7 FDs & ETL to Parquet + SQLite | 4,181,420 rows preserved with 0 duplication (29.2s ETL) |
| **2a. Cleaning** | Partner prompt ready ([prompt_team_partner.md](../prompts/2a_cleaning/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Split 72/8/20 FIRST; kept incomplete `payment_type=0` block (1.01M / 24.27% pre-cleaning → ~622k / 17.09% post-cleaning) with `passenger_count_missing` flag; kept IQR outliers (73.4% valid airports); removed 540,364 impossible rows | `passenger_count_missing` ranked **#1** in validation permutation importance (`0.2464`); DC ablation maintained on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2b. Transformation** | Partner prompt ready ([prompt_team_partner.md](../prompts/2b_transformation/prompt_team_partner.md)) -> paste to `claude_01.md` | Identical partner prompt -> paste to `gpt_01.md` | Fixed Phase 1 scaler leakage (`TaxiPreprocessor` fitted on `train_sub` only); fixed omitted `"EWR"` airport zone; blocked 13 post-trip bill/target columns; tested `log1p` vs. raw USD head-to-head | Fixed LightGBM Raw USD (`$3.9832` val / `$4.1173` test) beat Fixed Log1p (`$4.2116` val / `$4.3826` test) due to Jensen's inequality; DT ablation on branch `Evaluation-Metrics-Baseline-AdamS` |
| **2c. Feature Selection** | **Recorded (`Claude Sonnet 5.5`):** Ranked `trip_distance`, `RatecodeID`, `duration_min` strongest; warned on pre- vs. post-trip `duration_min` caveat; excluded all bill columns; recommended permutation importance over correlation alone | Partner prompt ready ([prompt_team_partner.md](../prompts/2c_feature_selection/prompt_team_partner.md)) -> paste to `gpt_01.md` | Kept `duration_min` per Phase 1 proposal scope (explicitly documented); ran LightGBM gain + 50k validation permutation importance + top-k sweep (`k=10..60`) | Reduced **60 → 30 features** with **`+0.009%`** val RMSE change (`$4.2749` → `$4.2753`) |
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

## 4. Verification & Dataset-Awareness Check (5 Masked Real Rows)

Frozen test files in `results/dataset_awareness/` (`seed=333`): `masked_rows_5.csv` (15 masked values across `fare_amount`, `tip_amount`, `total_amount`) and `masked_rows_5_ground_truth.csv`.

| Check | Claude (`Sonnet-5.5 / Opus-5.5`) | GPT (`GPT-6 chat / 6.2-sol`) |
| --- | --- | --- |
| Asked to describe Nov 2025 TLC dataset | *Pending verbatim paste -> `prompts/dataset_awareness/claude_01.md`* | *Pending verbatim paste -> `prompts/dataset_awareness/gpt_01.md`* |
| Masked 5-row completion (exact hits out of 15) | *Pending CSV -> `claude_guesses_5.csv`* | *Pending CSV -> `gpt_guesses_5.csv`* |
| Conclusion | Run `python scripts/score_llm_results.py` after pasting both replies to verify domain-rule reasoning vs. memorization | Run `python scripts/score_llm_results.py` after pasting both replies to verify domain-rule reasoning vs. memorization |
