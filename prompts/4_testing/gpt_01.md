Your Stage 4 verification suite is already substantially more informative than reporting a single overall test RMSE, MAE, and R². It covers data integrity, overfitting, segment-level reliability, and temporal generalization.

The most important remaining objective is to explain **where the model fails, why it fails, and whether its reported performance is trustworthy under realistic deployment conditions.**

## **1. Why can MAE be around $1.20 while RMSE is around $4.00?**

The large gap between MAE and RMSE suggests a heavy-tailed error distribution: most predictions are relatively accurate, but a small proportion of trips have substantially larger prediction errors.

\\[ MAE=\frac{1}{n}\sum\_{i=1}^{n}|y_i-\hat y_i| \\]

\\[ RMSE=\sqrt{\frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat y_i)^2} \\]

RMSE penalizes large errors disproportionately.

### **Impact of individual prediction errors**

Contribution to the absolute and squared error sums

$1

1 vs. 1

$5

5 vs. 25

$10

10 vs. 100

$20

20 vs. 400

$40

40 vs. 1600

Absolute error

Squared error

For example, consider a hypothetical dataset of 100 trips:

- 99 trips have an absolute prediction error of $0.80.
- One trip has an absolute prediction error of $40.

The resulting MAE is **$1.19**, but the RMSE is **$4.08**.

This is remarkably close to your reported metrics. It illustrates how a small number of difficult trips could explain the discrepancy without implying that the model performs poorly on most trips. However, the actual proportion of outliers must be established using your residual distribution.

### **Which segments are most likely to drive squared error?**

Based on NYC TLC fare rules, I would investigate the following segments first. These are hypotheses, not confirmed experimental findings.

| Segment                         | Expected error        | Reason                                                                                |
| ------------------------------- | --------------------- | ------------------------------------------------------------------------------------- |
| Ratecode 5 — Negotiated         | Very high             | Negotiated prices are not necessarily proportional to distance or duration.           |
| Ratecode 99 — Unknown           | Potentially very high | Unknown pricing mechanism and possible data-quality issues.                           |
| Ratecode 4 — Nassau/Westchester | High                  | Different metered rates outside NYC boundaries.                                       |
| Ratecode 3 — Newark             | High                  | Special pricing rules and additional charges.                                         |
| Flex Fare (`payment_type = 0`)  | Potentially high      | Different pricing mechanism and missing feature information.                          |
| Long-distance trips (20–100 mi) | High                  | Greater variation in routes, duration and pricing.                                    |
| Ratecode 2 — JFK                | Conditional           | Flat fare should be predictable if the model correctly identifies the pricing regime. |
| Ratecode 1 — Standard           | Lower per trip        | More regular pricing, but its large sample size could dominate total squared error.   |

The TLC's official fare rules confirm that standard metered trips, JFK flat-rate trips, Newark trips, and out-of-city trips follow different pricing mechanisms.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nyc.gov\&sz=32)

TLC+1



**Important correction concerning&#x20;**`payment_type = 0`**:** The official March 18, 2025 TLC data dictionary identifies this category as **Flex Fare trips**, rather than simply incomplete records. These trips can have upfront pricing that differs from conventional metered pricing. Missing fields should therefore be investigated as potentially systematic rather than random.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nyc.gov\&sz=32)

Yellow Taxi Trip Records+1



### **Recommended addition: squared error contribution**

Your current segment-level metrics are useful, but segment RMSE alone cannot tell you which segment is responsible for most of the overall RMSE.

Calculate:

\\[ SSE_g=\sum\_{i\in g}(y_i-\hat y_i)^2 \\]

\\[ \text{SSE Share}\_g= \frac{SSE_g}{SSE\_{\text{all}}}\times100\\% \\]

Consider the following illustrative example:

### **Hypothetical segment-level error breakdown**

Illustrative values only — not actual experimental results

**Standard trips**

Trips

80%

Error

20%

**Special-rate trips**

Trips

3%

Error

35%

**Flex Fare trips**

Trips

17%

Error

45%

Blue: proportion of trips. Orange: proportion of total squared error. Categories are assumed mutually exclusive for this example.

Add the following columns to your existing segment tables:

- Sample count and population share
- RMSE and MAE
- Mean signed error (prediction bias)
- 95th and 99th percentile absolute error
- Total SSE contribution (%)

For your 728,475 test trips, an RMSE of exactly $4.00 would correspond to a total squared error of 11,655,600 USD². The segment-level analysis should identify how that error is distributed.

## **2. Temporal generalization: Thanksgiving-week holdout**

Your chronological split is a valuable addition because a random split allows the model to learn from trips occurring on the same dates as its test trips.

### **November 2025 chronological split**

Train: 1–20

Val: 21–23

Test: 24–30

Thanksgiving fell on November 27, 2025. Several domain-specific factors could affect your results.

| Factor                       | Possible effect on RMSE                                               |
| ---------------------------- | --------------------------------------------------------------------- |
| Increased airport travel     | More airport-related pricing regimes and long-distance trips.         |
| Holiday travel patterns      | Different pickup/drop-off locations and travel purposes.              |
| Reduced commuter traffic     | Changes in trip duration and distance-to-fare relationships.          |
| Localized holiday congestion | Longer waiting times and slower travel around airports or busy areas. |
| Colder weather               | Potential changes in taxi demand, traffic and passenger behavior.     |
| Holiday surcharge exemptions | Ordinary weekday surcharge patterns may not apply on Thanksgiving.    |
| Changes in Flex Fare share   | A different mixture of upfront and metered pricing.                   |

For standard metered trips, TLC pricing depends on both distance and low-speed or stationary time. Certain weekday peak-period surcharges also exclude holidays.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nyc.gov\&sz=32)

TLC+1



However, **a higher Thanksgiving-week RMSE is not guaranteed**. If holiday trips have fewer unpredictable metered fares or more predictable flat-rate airport trips, RMSE could decrease instead.

Do not claim that airport share increased, traffic slowed, or weather became colder unless your data or external observations support those conclusions.

### **Distinguish distribution shift from actual model degradation**

This is particularly important for your report.

Overall MSE can be expressed as:

\\[ MSE=\sum_g P(g)\cdot MSE_g \\]

Temporal RMSE can therefore change for two different reasons:

- **Composition shift:** difficult segments become more common.
- **Within-segment degradation:** the model becomes less accurate even for the same type of trip.

For example, if airport-trip RMSE remains unchanged but the airport share increases, overall RMSE may still increase. That does not necessarily mean the model has become worse at predicting individual airport trips.

I recommend reporting this comparison:

| Metric               | Random split | Chronological split |
| -------------------- | ------------ | ------------------- |
| Overall RMSE         | —            | —                   |
| MAE                  | —            | —                   |
| Airport trip share   | —            | —                   |
| Flex Fare share      | —            | —                   |
| Median trip distance | —            | —                   |
| Median trip speed    | —            | —                   |
| Standard-rate RMSE   | —            | —                   |
| Airport RMSE         | —            | —                   |
| Flex Fare RMSE       | —            | —                   |

Also report daily RMSE for November 24–30, rather than treating Thanksgiving week as one homogeneous period.

One experimental limitation is that your chronological model has a different training-set size and training-period coverage from the random-split model. Consequently, the RMSE difference cannot be attributed entirely to Thanksgiving-related distribution shift. A size-matched random baseline would help control for this.

## **3. Additional verification checks an adversarial grader would run**

I would prioritize the following checks, particularly the first three.

### **A. Feature availability audit — critical**

Your current leakage audit verifies that post-trip billing columns are excluded. However, **excluding billing columns does not necessarily eliminate temporal leakage.**

The question is: when is the model supposed to make its prediction?

| Feature              | Before pickup      | After trip              |
| -------------------- | ------------------ | ----------------------- |
| Pickup location      | Available if known | Available               |
| Pickup time          | Known or estimated | Available               |
| Destination          | If provided        | Available               |
| Actual trip distance | No                 | Available               |
| Actual trip duration | No                 | Available               |
| Actual average speed | No                 | Available               |
| Final RatecodeID     | Not guaranteed     | Available when recorded |
| Payment type         | Not guaranteed     | Available when recorded |

If your model uses actual trip distance, duration and average speed, it can legitimately estimate fares retrospectively. However, it should not be described as a fully deployable pre-trip fare predictor.

**Recommended experiment:** compare the full-feature model against a restricted model using only information available at prediction time.

This is probably the first issue a production ML engineer would investigate.

### **B. Duplicate-content leakage audit — critical**

Zero overlap in `trip_id` does not guarantee zero overlap in trip content.

Two duplicated records can receive different generated IDs, particularly if `trip_id` was assigned from row indices.

Create a trip fingerprint using stable original fields:

```
fingerprint_cols = [    "VendorID",    "tpep_pickup_datetime",    "tpep_dropoff_datetime",    "PULocationID",    "DOLocationID",    "trip_distance",]def fingerprints(df):    return set(pd.util.hash_pandas_object(        df[fingerprint_cols], index=False    ))train_fp = fingerprints(train_sub)val_fp = fingerprints(val)test_fp = fingerprints(test)assert not train_fp.intersection(val_fp)assert not train_fp.intersection(test_fp)assert not val_fp.intersection(test_fp)
```

Run this on the original trip fields before scaling or encoding. If overlaps occur, investigate them before concluding that they are duplicate trips, since distinct trips can occasionally share identical fingerprints.

### **C. Residual tail analysis — critical**

Given your approximately 3.33 RMSE-to-MAE ratio, I would consider this essential.

Calculate:

```
abs_error = np.abs(y_true - y_pred)sq_error = abs_error ** 2print(np.percentile(    abs_error, [50, 90, 95, 99, 99.9, 100]))for fraction in [0.001, 0.01, 0.05]:    k = max(1, int(len(sq_error) * fraction))    top_sse = np.sort(sq_error)[-k:].sum()    print(fraction, top_sse / sq_error.sum())
```

This measures how much squared error comes from the worst:

| Error tail | Approximate number of your test trips |
| ---------- | ------------------------------------- |
| Top 0.1%   | 728                                   |
| Top 1%     | 7,285                                 |
| Top 5%     | 36,424                                |

Then inspect the worst 100–500 predictions and determine whether they are associated with unusual rate codes, missing fields, unusually long trips, anomalous fares, or other identifiable conditions.

You can also report trimmed RMSE after excluding the worst 1% as a supplementary diagnostic. Do not replace the official full-test RMSE with the trimmed result.

### **D. Systematic prediction bias**

A model can have a good overall RMSE while systematically underpredicting expensive trips and overpredicting inexpensive trips.

Define signed residuals consistently:

\\[ e_i=\hat y_i-y_i \\]

Plot actual fare against predicted fare with a diagonal reference line, and calculate mean signed error by actual fare band.

### **Example of systematic prediction bias**

Illustrative regression behavior, not measured results

Predictions

Perfect prediction

This helps identify regression toward the mean, especially for expensive trips.

### **E. Cleaning-induced selection bias**

This is particularly relevant to your dataset.

Flex Fare share before cleaning

# **24.27%**

Flex Fare share in cleaned test set

# **17.09%**

The proportion decreases by 7.18 percentage points.

An adversarial grader might ask:

**Did the cleaning process disproportionately remove difficult-to-predict trips, making the final RMSE artificially optimistic relative to the original population?**

Compare retention rates by payment type, rate code, fare range and missing-value pattern using the same population before and after cleaning.

Your supplied percentages suggest a possible selection effect, but because one describes the original dataset and the other describes the cleaned test set, they do not directly establish the removal rate.

### **F. Robustness to missing or unseen inputs**

Simulate realistic input problems on copies of the test data:

| Stress test                      | Verification objective            |
| -------------------------------- | --------------------------------- |
| Missing passenger count          | Robust missing-value handling     |
| Missing rate code                | Behavior under incomplete records |
| Unseen categorical value         | Encoder does not crash            |
| Invalid zero distance            | Input validation                  |
| Small distance measurement error | Prediction sensitivity            |
| Small duration measurement error | Prediction sensitivity            |

Report RMSE degradation and whether the pipeline produces valid predictions or explicitly rejects invalid inputs.

### **G. Baseline and reproducibility verification**

A strong testing section should also demonstrate that model performance is meaningful and reproducible.

| Check                                    | Purpose                                  |
| ---------------------------------------- | ---------------------------------------- |
| Median-fare baseline                     | Establish minimum predictive performance |
| Linear regression baseline               | Verify that model complexity adds value  |
| TLC fare-rule baseline                   | Compare ML against domain knowledge      |
| Multiple random seeds                    | Verify stability                         |
| Reload saved model and predict           | Verify serialization correctness         |
| Bootstrap RMSE confidence interval       | Quantify statistical uncertainty         |
| Frozen preprocessing and hyperparameters | Prevent test-set contamination           |

For the chronological holdout, use day- or time-block-aware uncertainty estimates where practical, because trips occurring close together may not be statistically independent.

The TLC fare-rule baseline must also match your target variable. Predicting `fare_amount` is different from predicting `total_amount`, which can include tips, tolls, taxes and surcharges.

## **4. Recommended final Stage 4 structure**

Considering that Stage 4 accounts for 20% of your final grade, I would organize the report as follows.

| Section                     | Content                                                     | Status   |
| --------------------------- | ----------------------------------------------------------- | -------- |
| 4.1 Data Integrity          | Split overlap, duplicate fingerprints, scaler verification  | Extend   |
| 4.2 Feature Leakage         | Billing columns and prediction-time availability            | Extend   |
| 4.3 Overall Performance     | RMSE, MAE, R², train/val/test gap                           | Designed |
| 4.4 Prediction Sanity       | NaNs, infinities, negative predictions, accuracy thresholds | Designed |
| 4.5 Residual Analysis       | Percentiles, extreme errors, SSE concentration              | Add      |
| 4.6 Segment Diagnostics     | Rate codes, airports, distance, borough, Flex Fare          | Designed |
| 4.7 Temporal Generalization | Thanksgiving holdout, daily errors, distribution shift      | Extend   |
| 4.8 Robustness Testing      | Missing values, unseen categories, input perturbations      | Add      |
| 4.9 Limitations             | Selection bias, prediction timing, single-month coverage    | Add      |

## **5. Priority if development time is limited**

| Priority | Additional experiment                              | Effort   |
| -------- | -------------------------------------------------- | -------- |
| P0       | SSE contribution by segment                        | Very low |
| P0       | Top 1% error contribution and residual percentiles | Very low |
| P0       | Feature availability audit                         | Low      |
| P0       | Duplicate-content leakage audit                    | Low      |
| P1       | Cleaning-induced selection bias                    | Low      |
| P1       | Prediction bias by fare range                      | Low      |
| P1       | Daily Thanksgiving-week RMSE                       | Low      |
| P2       | Missing-feature robustness testing                 | Medium   |
| P2       | Fare-rule baseline                                 | Medium   |
| P2       | Multiple seeds and confidence intervals            | Medium   |

**My strongest recommendation is to add the SSE contribution analysis, residual-tail analysis, feature availability audit, and cleaning selection-bias check.** These directly address the unusual RMSE-to-MAE gap and the credibility of your reported performance, without requiring extensive model retraining.

The main limitation of this assessment is that I have not inspected your actual source code, feature matrix, target definition or residual outputs. The proposed error-driving segments and Thanksgiving effects should therefore be treated as hypotheses to verify experimentally, not conclusions to include as established findings in your final report.