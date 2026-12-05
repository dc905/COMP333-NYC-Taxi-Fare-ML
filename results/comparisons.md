# Comparisons

All RMSE values are in dollars, on the same held-out test set (727,721 regular trips), unless noted.
Source: `notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb` and `results/metrics.json`.

## Claude's advice vs. our experiments

Claude was the only LLM used. Each recommendation was checked against our own experiments and, for modeling,
against automated model search (LazyPredict and FLAML AutoML). "Effect on RMSE" comes from the improvement steps
(same LightGBM model each time) and the model comparison.

| Stage | Claude recommendation | Check | What we kept | Effect on RMSE |
| --- | --- | --- | --- | --- |
| Data integration | Left joins on pickup hour (weather), pickup date (holidays) and zone IDs; check the row count (`prompts/1_data_integration/claude_01.md`) | Row count before and after the joins: 4,181,420 trips, none duplicated, none without weather | As recommended | Not measured separately (needed for every model) |
| Cleaning | Keep the incomplete TLC records (fill them), remove impossible trips (`prompts/2a_cleaning/claude_01.md`) | Improvement step 2 | Fill values learned on train; Phase 1 validity rules | −0.939 (6.475 → 5.536): confirmed |
| Transformation | Add duration and time features, one-hot encode the categories, log-transform the fare (`prompts/2b_transformation/claude_01.md`) | Improvement step 3 | Duration, time and weather features, one-hot encoding, `log(1 + fare)` target | −1.327 (5.536 → 4.209): confirmed, the largest gain |
| Feature selection | A priority ranking of the features, from high to low (`prompts/2c_feature_selection/claude_01.md`) | Gain ranking on the validation set | 25 of 44 features | −0.001 (4.209 → 4.209): simpler, not more accurate |
| Modeling | LightGBM first, for about 3.64M rows (`prompts/3_modeling/claude_01.md`, `claude_02.md`) | 8 approaches on the validation set, LazyPredict screen of 35 regressors, FLAML AutoML | Random forest (lowest validation RMSE); FLAML also picked LightGBM | Partly confirmed: LightGBM (early stopping) 4.144, random forest 4.056 |
| Testing | One fixed test set, error by segment, a later-dates check, train vs test RMSE (`prompts/4_testing/claude_01.md`) | Section 5 of the notebook | All four checks | Test RMSE 4.056, MAE 1.252, R² 0.947 |

Where we disagreed with Claude: it advised LightGBM, but our validation results put a random forest first, so the
final model follows the experiment, not the advice. The review in `prompts/4_testing/claude_02.md` also found
that the Phase 1 scaling was fitted before the split; Phase 2 splits first.

## Model comparison (Section 4)

All models use the 25 selected features and the `log(1 + fare)` target, are trained on 2,621,551 trips, and
are **chosen on the validation set** (291,784 trips). Ranked by validation RMSE.

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² | Train time (s) |
| --- | --- | --- | --- | --- | --- |
| **Random forest** (60 trees, each on a 15% sample) | **3.891** | **4.056** | 1.252 | 0.947 | 48 |
| FLAML AutoML (picked LightGBM, 1,064 trees, 246 leaves) | 3.933 | 4.160 | 1.264 | 0.944 | 1,033 |
| LightGBM, early stopping (1,099 trees) | 3.934 | 4.144 | 1.259 | 0.944 | 67 |
| LightGBM, fixed settings (400 trees) | 3.997 | 4.209 | 1.296 | 0.943 | 17 |
| HistGradientBoosting (scikit-learn) | 4.062 | 4.265 | 1.304 | 0.941 | 38 |
| XGBoost (400 trees, depth 8) | 4.113 | 4.324 | 1.305 | 0.939 | 26 |
| Ridge regression | 12.821 | 12.132 | 4.903 | 0.522 | 4 |
| Mean predictor (naive) | 18.195 | 18.175 | 10.662 | −0.073 | 0 |

* A **LazyPredict** screen of 35 scikit-learn regressors on a 20,000-trip sample put the tree ensembles on
  top (extra trees, random forest, LightGBM, HistGradientBoosting, XGBoost) and linear models far behind.
* **FLAML AutoML** searched LightGBM, XGBoost, random forest and extra trees for 15 minutes and picked a
  tuned LightGBM. It matched our early-stopped LightGBM but did not beat the random forest.
* The top four models are within $0.11 of each other on validation. The random forest wins on validation, and also on test.
* Ridge does badly because a fare is not a linear function of these features (flat airport fares,
  minimum fares, slow-traffic minutes).

## Testing the final model (Section 5)

| Check | Result |
| --- | --- |
| Test RMSE / MAE / R² | 4.056 / 1.252 / 0.947 |
| Train RMSE (500,000-trip sample) vs test RMSE | 3.880 vs 4.056: a small gap, no sign of strong overfitting |
| Negative predictions | 0 |
| Later dates: trained on trips before Nov 24, tested on Nov 24 to 30 (Thanksgiving week) | 4.446, vs 4.051 for the random-split model on the same trips |
| Airport trips vs others | 5.542 vs 3.881 |
| Rate code 1 (standard meter) | 0.927 |
| Rate code 99 (unknown, the incomplete TLC records) | 6.901 |
| Rate code 5 (negotiated fare) | 26.366 |

Most of the error comes from trips without a standard meter fare: unknown rate codes (20% of trips),
negotiated fares and out-of-city trips. For standard metered trips the model is within about a dollar.

## Trained pipeline vs. direct LLM prediction (same test set)

The 30-trip sample is a fixed random sample of the test set (`results/direct_llm_prediction/`). Claude saw
the trip details but not the fare. RMSE on the full test set is given where it exists.

| Method | RMSE, 30-trip sample | RMSE, full test set |
| --- | --- | --- |
| Baseline model | 3.923 | 6.475 |
| Final trained pipeline (random forest) | 1.852 | 4.056 |
| Direct prediction, Claude | 11.314 | n/a |

Claude applied the NYC meter rules and was close on most standard trips, but two trips with very low actual
fares for their distance (sample 3: 2.26 miles for $3.35; sample 8: 13.43 miles for $2.85, both rate code 99)
and one negotiated airport fare (sample 4) produced most of its error. The trained model learned from 2.6M
trips how such records behave. Without those three trips, Claude's RMSE on the other 27 is 3.30 (the pipeline's is 1.74).

## Verification and dataset awareness

| Check | Claude |
| --- | --- |
| Asked it to describe the dataset | Described the TLC schema, codes, surcharges and the known data quality problems correctly; said it cannot give exact counts for this month (`prompts/dataset_awareness/claude_01.md`) |
| Asked it to complete some rows | 5 real rows with fare, tip and total hidden: 0 of 15 values exact; mean absolute error $2.76 (fare), $3.38 (tip), $6.14 (total) (`claude_02.md`) |
| Conclusion | Claude knows how the data is built (fare rules, columns) but has not memorized this month's records. Its estimates are reasoned, not recalled. |
