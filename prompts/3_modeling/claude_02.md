Short version: RF can win when the large errors are mostly noise, `min_data_in_leaf` is the first knob I'd tune, and a $0.05 gap should go to engineering criteria *if a paired test can't separate the models and you fix that rule before looking at test*.

## 1. Why Random Forest might tie or win

RMSE can be dominated by very few rows. If 99% of trips have a $2.50 error and 1% of negotiated fares have a $30 error, **that 1% contributes about 59% of the MSE**.



The two ensembles treat those rows differently:

- **Boosting is sequential.** Under squared loss, a badly missed $180 negotiated fare has a large gradient and keeps attracting splits round after round. If the price was agreed for reasons not in your features, those splits fit noise, and shrinkage only slows this down.
- **RF trees don't see each other's residuals.** With `max_samples=0.5` and bootstrapping, a given row is absent from about $e^{-0.5} \approx 61\\%$ of trees, so one freak fare's influence is diluted by averaging.
- **RF isn't inherently robust, though.** It also splits on squared error and predicts leaf means. Averaging reduces variance but does nothing about irreducible noise, and depth or leaf constraints can add bias on ordinary trips.

A testable prediction: **if this mechanism is right, RF's advantage should be concentrated in `RatecodeID` 5 and 99 and shrink or reverse on standard-rate trips.** Report RMSE by slice. If RF wins uniformly, suspect under-tuned boosting instead.



Also check how 99 got assigned. TLC uses `payment_type = 0` for Flex Fare trips, which often have null rate codes. If your pipeline imputed null to 99, you may be labeling a different pricing regime as "incomplete".

## 2. Knobs that matter most

In the order I'd tune them:

| Priority | LightGBM                               | XGBoost                         | Starting range            | Why                                                                                     |
| -------- | -------------------------------------- | ------------------------------- | ------------------------- | --------------------------------------------------------------------------------------- |
| 1        | `min_data_in_leaf`                     | `min_child_weight`              | 200–2,000                 | Stops leaves built around a few odd fares. Defaults (20 and 1) are tiny for 2.62M rows. |
| 2        | `num_leaves`, `max_depth`              | `max_depth`                     | 63–255 leaves, depth 6–10 | Caps interaction complexity                                                             |
| 3        | `learning_rate` + early stopping       | `eta` + early stopping          | 0.03–0.08                 | Controls how far residual chasing goes                                                  |
| 4        | `lambda_l2`                            | `reg_lambda`                    | 1–100                     | Shrinks leaf values, but λ=1 does almost nothing in a 1,000-row leaf                    |
| 5        | `cat_smooth`, `min_data_per_group`     | `max_cat_threshold` and related | Search                    | Relevant if zone IDs are native categoricals                                            |
| 6        | `bagging_fraction`, `feature_fraction` | `subsample`, `colsample_bytree` | 0.7–0.9                   | Decorrelates trees                                                                      |

One common trap: **LightGBM ignores `bagging_fraction` unless `bagging_freq > 0`.** Check that model 5's row subsampling is actually on.



Huber loss is worth an ablation, but it no longer targets the conditional mean, so it can improve MAE while *worsening* USD RMSE.

## 3. Breaking a $0.05 tie

First find out whether it is a tie. Run a paired bootstrap on the same val rows, computing $\text{RMSE}\_A - \text{RMSE}\_B$ per resample. With heavy tails, a handful of fares can flip the ranking.



Then pre-register something like this:

1. **Eligibility:** reproducible from a clean run, and fits the Streamlit memory and latency limits.
2. **Accuracy:** keep models whose paired CI against the best includes zero, or that fall within your declared tolerance.
3. **Tie-break:** lowest p95 single-row latency, then smallest serialized size.
4. **Diagnostics:** report the train-val gap and slice RMSE. I wouldn't select on the gap alone, since a model can have a small gap by underfitting.

## Three things I'd check before running it

1. **FLAML's "train_sub + val" wording.** Val must be passed only as `X_val`/`y_val`, and the model you score must not have been fit or refit on those rows. Otherwise its val RMSE isn't comparable. Its wall-clock budget also makes the search hardware-dependent, so save the winning config.
2. **The log1p models have a built-in RMSE handicap.** `expm1(E[log1p(y)])` systematically underestimates `E[y]`. Add a retransformation correction (Duan's smearing is the usual start) or label them as uncorrected. As listed, HistGB vs. XGBoost also confounds library with target transform.
3. **Val is doing several jobs.** Models using it for early stopping or AutoML search *and* final selection get an optimistic score relative to fixed models like 3 and 8. An inner split of `train_sub` for early stopping fixes this. If that's too late, disclose it and let the single final test evaluation be the unbiased number.

For the write-up, "LLMs predicted LightGBM, we treated that as a hypothesis and tested it" is a strong framing, and it holds up whether or not LightGBM wins.
