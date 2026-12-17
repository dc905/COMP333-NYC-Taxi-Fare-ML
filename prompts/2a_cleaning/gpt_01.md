# **COMP 333 — Critical review of your data-cleaning strategy**

Your overall strategy is defensible, and I agree with three major decisions:

1. **Keep the 1.01 million trips with block missingness** rather than discarding almost a quarter of your dataset.
2. **Use physical validity rules rather than aggressive statistical outlier removal.**
3. **Retain legitimate airport trips and high-value fares**, even when they exceed IQR thresholds.

However, I would make a few changes before locking the pipeline. The biggest concern is not necessarily dirty data: it is mixing fundamentally different fare-generating processes into one regression model without giving the model enough information to distinguish them.

Let's examine each decision from an RMSE and leakage perspective.

## **1. Block missingness: Why the missingness indicator matters**

Recommendation: Keep these trips

Your observation is particularly important:

- 1,014,740 rows have five columns missing simultaneously.
- 100% have `payment_type = 0`.
- Their timestamps, distances, zones, and target fares remain available.

This is unlikely to be ordinary random missingness.

### **A. Missingness is potentially informative**

In machine learning, missing data is often classified into three categories:

| Type | Meaning                                              |
| ---- | ---------------------------------------------------- |
| MCAR | Missing Completely At Random                         |
| MAR  | Missing At Random, conditional on observed variables |
| MNAR | Missing Not At Random                                |

Your missingness pattern suggests that these trips may belong to a different operational or reporting process.

For example, if these records represent e-hail or Flex-fare transactions, their fare-generating process could differ from conventional metered trips.

A standard metered fare is largely associated with distance and time. A negotiated or alternative fare might instead depend on:

- A predetermined fare.
- An agreed-upon price.
- A specific service category.
- A different pricing structure.

Consequently, two trips with identical distances and durations might have different expected fares depending on their payment or service category.

### **B. Why&#x20;**`passenger_count_missing`**&#x20;matters**

Suppose you simply impute the missing passenger counts with 1.

Your dataset now contains two groups:

| Trip                          | passenger_count | passenger_count_missing |
| ----------------------------- | --------------- | ----------------------- |
| Standard trip, 1 passenger    | 1               | 0                       |
| Missing passenger information | 1               | 1                       |
| Standard trip, 2 passengers   | 2               | 0                       |

Without the indicator, the first two observations become indistinguishable with respect to passenger count.

The model loses information about the original missingness pattern.

With the indicator, the model can learn that missing passenger information is associated with a different fare distribution.

Mathematically, your model can estimate:

\\[ \hat{y} = f(X,\text{passenger count},M) \\]

Where:

\\[ M = \begin{cases} 1 & \text{if passenger count was missing}\\\ 0 & \text{otherwise} \end{cases} \\]

The missingness indicator is effectively a feature describing the data-generating process.

### **C. What about RMSE risk?**

Important modeling risk

Keeping these trips introduces a potential problem: **heterogeneous fare distributions**.

Suppose standard metered trips and payment-type-0 trips have different conditional relationships between distance, duration, and fare.

A single regression model might struggle to fit both populations.

For example:

- Standard trips: fare increases relatively consistently with distance and duration.
- Alternative-fare trips: fare might be predetermined or negotiated.

A model trained on both populations could systematically overpredict one group and underpredict the other.

Because RMSE squares prediction errors:

\\[ RMSE = \sqrt{\frac{1}{n}\sum\_{i=1}^{n}(y_i-\hat y_i)^2} \\]

Large systematic errors become particularly expensive.

**My recommendations:**

1. Keep the missingness indicator.
2. Keep `payment_type = 0` as a categorical feature. Do not automatically convert it to a standard payment category.
3. Add missingness indicators for the other four columns as well, or at least one `block_missing` indicator identifying the entire pattern.
4. Consider interaction features between `payment_type` and `trip_distance`, and between `payment_type` and `duration_min`.
5. Evaluate RMSE separately for payment-type-0 and standard-payment trips.

One additional point: `RatecodeID = 99` is reasonable as a dedicated unknown category, provided it does not collide with an existing category in your preprocessing.

For `store_and_fwd_flag`, I would use an explicit `"Unknown"` category rather than `"N"`. `"N"` means the record was not stored and forwarded; it does not mean the value was unavailable.

**An important experiment:** Compare a model trained on all valid trips against a model trained only on standard payment types. Evaluate both on the same relevant validation population. This will tell you whether retaining the alternative population improves or hurts your actual prediction objective.

## **2. Critique of your physical validity thresholds**

Recommendation: Retain IQR outliers

Your general approach is correct: distinguish physically impossible observations from statistically unusual but legitimate observations.

However, I would not consider all your thresholds equally reliable.

### **A.&#x20;**`fare_amount > 0`

**Your current rule:** Remove all fares less than or equal to zero.

This is defensible for a positive-fare prediction task, especially if negative values represent refunds, reversals, or adjustments rather than completed passenger trips.

But there is an important edge case: **positive does not necessarily mean valid.**

For example:

| fare_amount | Potential interpretation            |
| ----------- | ----------------------------------- |
| -5.00       | Refund or adjustment                |
| 0.00        | Void or invalid transaction         |
| 0.01        | Potential recording error           |
| 2.50        | Potentially legitimate short trip   |
| 150.00      | Potentially legitimate airport trip |

A $0.01 fare could be a corrupted record. Your current filter would retain it.

Why does this matter?

Suppose the actual fare is $0.01, but your model predicts $15:

\\[ Error = 0.01-15=-14.99 \\]

That observation contributes:

\\[ Error^2 = 224.70 \\]

to the squared-error calculation.

A small number of such observations can disproportionately affect RMSE.

**My recommendation:**

- Keep `fare_amount > 0` as your primary rule.
- Investigate the distribution of extremely small positive fares.
- Cross-reference those fares with distance, duration, rate code, and payment type.
- Only remove additional observations when you can establish that they are data errors, rather than merely unusual fares.

I would avoid introducing an arbitrary minimum fare threshold without supporting evidence.

### **B.&#x20;**`trip_distance <= 100`**&#x20;miles**

This is a reasonable upper bound for NYC taxi data.

However, consider the distinction between:

- An unusually long trip.
- An incorrectly recorded distance.

A trip from Manhattan to JFK is legitimate even if its fare and distance are relatively high.

A trip exceeding 100 miles could theoretically be legitimate, although extremely unusual for NYC yellow taxis.

**My recommendation:**

Keep your 100-mile threshold, but inspect the excluded observations before finalizing it.

Also, consider checking whether long-distance trips are associated with particular rate codes or airport destinations.

### **C.&#x20;**`duration_min <= 180`

This is the threshold I would challenge most.

A three-hour trip is unusual, but it is not automatically impossible.

Potential explanations include:

- Severe traffic congestion.
- Long-distance journeys.
- Unusual pickup/drop-off circumstances.
- Incorrect or delayed timestamp recording.

Your threshold could eliminate genuine observations from unusually congested periods.

However, extremely long durations can also indicate incorrect timestamps.

**My recommendation:**

Retain 180 minutes as a provisional upper bound, but examine the excluded observations.

In particular, compare:

- Distance.
- Speed.
- Pickup/drop-off time.
- Fare.
- Airport destination.
- Congestion surcharge.

A 150-mile trip lasting 200 minutes is very different from a 3-mile trip lasting 200 minutes.

The combination of features matters more than duration alone.

### **D.&#x20;**`speed_mph <= 80`

Threshold needs refinement

I agree with removing genuinely impossible speeds, but your current rule could introduce false exclusions.

Your speed calculation is:

\\[ Speed\_{mph}=\frac{Distance\_{miles}}{Duration\_{hours}} \\]

The problem is that recorded timestamps are not necessarily precise enough to represent the actual movement of the vehicle.

Consider:

| Distance | Duration   | Calculated speed |
| -------- | ---------- | ---------------- |
| 1 mile   | 1 minute   | 60 mph           |
| 2 miles  | 1 minute   | 120 mph          |
| 0.5 mile | 20 seconds | 90 mph           |

A trip covering two miles in one minute might be a timestamp-rounding artifact rather than an actual vehicle traveling at 120 mph.

Your current rule would remove it.

**I recommend refining the speed filter using duration.**

For example:

- Apply a speed threshold to trips lasting at least 2–3 minutes.
- Flag very short trips with unusually high calculated speeds rather than automatically removing them.
- Investigate those trips using distance and timestamp consistency.

The 2–3-minute threshold is a proposed sensitivity-analysis parameter, not an established physical boundary.

Also, your treatment of `duration_min <= 0` is correct: do not interpret infinite calculated speeds as evidence of extreme vehicle speeds. Those trips should be handled by the duration validity rule first.

### **E. Negotiated flat fares with tiny distances**

This is another important edge case.

Imagine:

| RatecodeID | trip_distance | fare_amount |
| ---------- | ------------- | ----------- |
| 5          | 0.01          | 80.00       |
| 1          | 0.01          | 3.00        |

The first could represent a negotiated flat fare with an unreliable recorded distance.

The second could represent an ordinary trip with a potentially corrupted distance.

Your current `trip_distance > 0` condition retains both.

I would not automatically remove the first observation because its fare might be legitimate.

Instead:

- Investigate tiny-distance trips by rate code.
- Examine their fare distributions.
- Distinguish negotiated fares from standard metered fares.
- Consider adding a `very_short_distance` indicator.

This is particularly important because your model should not interpret every unusually high fare-per-mile observation as a data error.

### **F. Your IQR decision is correct**

I strongly support retaining your IQR outliers.

Your findings are compelling:

| Feature  | IQR outliers | Airport-associated |
| -------- | ------------ | ------------------ |
| Fare     | 8.05%        | 73.4%              |
| Distance | 12.24%       | 62.4%              |

A substantial proportion of these observations have a plausible operational explanation.

Removing them would introduce selection bias against legitimate long-distance and airport trips.

Remember:

**An outlier is not necessarily an error.**

IQR is a descriptive statistical technique, not a physical validity test.

A model intended to predict real taxi fares should learn from legitimate expensive trips, not systematically exclude them.

### **My proposed cleaning policy**

| Rule                          | Decision             | Reason                                  |
| ----------------------------- | -------------------- | --------------------------------------- |
| Fare ≤ 0                      | Remove               | Invalid for positive-fare target        |
| Extremely small positive fare | Investigate          | Potential recording errors              |
| Distance ≤ 0                  | Remove               | Invalid distance                        |
| Distance > 100                | Remove provisionally | Extreme physical plausibility concern   |
| Duration ≤ 0                  | Remove               | Invalid duration                        |
| Duration > 180                | Remove provisionally | Potential timestamp error               |
| Speed > 80                    | Refine               | Short-trip rounding artifacts           |
| Passenger count = 0 or > 6    | Impute               | Invalid/missing feature                 |
| IQR outliers                  | Retain               | Many represent legitimate airport trips |

One more methodological point: your individual exclusion counts may overlap. Make sure the reported 540,364 removed rows represents the number of unique trips excluded by the union of all rules, rather than the sum of individual rule counts.

## **3. Applying cleaning rules to the held-out test set**

This is probably the most important methodological question for your leakage-free pipeline.

The answer is:

**Yes, you can apply deterministic cleaning rules to the test set, but you must distinguish feature-based cleaning from target-based cleaning.**

### **A. Deterministic feature-based rules can apply to all splits**

Suppose you establish these rules before model evaluation:

- `trip_distance <= 0`: invalid.
- `duration_min <= 0`: invalid.
- `trip_distance > 100`: invalid.
- `duration_min > 180`: invalid.
- `passenger_count == 0`: replace with training median.
- Zone ID 264/265: map to `"Unknown"`.

These rules can be applied consistently to training, validation, and test data.

Why?

Because the rules are based on predefined domain knowledge and observable input features, rather than information learned from the held-out target values.

This is not leakage, provided the rules were established independently of test-set performance.

### **B. Target-based filtering is different**

Here is where I would modify your pipeline.

Your rule:

`fare_amount <= 0`

uses the target variable itself.

During actual prediction, you do not know the fare amount. Therefore, you cannot determine whether a test observation should be removed using that rule.

There are two distinct scenarios:

**Scenario 1: You are cleaning the training data.**

Removing invalid target observations is reasonable because they do not belong to your intended positive-fare prediction population.

**Scenario 2: You are evaluating on a held-out test set.**

You should not remove test observations based on their actual `fare_amount` values after seeing the labels.

Doing so would change the evaluation population and artificially improve or distort RMSE.

Instead, establish your evaluation population independently of the target.

If the assignment explicitly defines the test population as valid, completed positive-fare trips, that cohort definition must be established independently and consistently with the benchmark protocol.

Otherwise, retain all test observations and calculate RMSE against their provided targets.

This distinction is crucial.

### **C. Why imputation statistics must come exclusively from training**

Consider your passenger-count imputation.

You found that the training median is:

\\[ Median\_{train}=1 \\]

You should use this value for missing passenger counts in all three datasets.

You should not calculate separate medians for validation and test.

Why?

Because test data represents information that the model is not supposed to learn from during training.

Even though calculating a median does not directly use the target variable, it allows information about the held-out data distribution to influence your preprocessing.

This is called **data leakage through preprocessing**.

The correct workflow is:

**Leakage-free preprocessing workflow**

**1. Training split**

Fit preprocessing statistics:

- Passenger-count median = 1
- Categorical modes
- Scaling parameters
- Any learned encodings

**2. Validation and test splits**

Apply the exact same fitted transformations.

Do not recalculate medians, modes, means, or scaling parameters.

**3. Model evaluation**

Generate predictions and calculate RMSE against the untouched evaluation targets.

The same principle applies to:

- Standardization.
- Min-max scaling.
- One-hot encoding.
- Frequency encoding.
- Feature selection.
- Dimensionality reduction.

Anything that learns parameters from data must be fitted using training data only.

## **4. How I would structure your final pipeline**

I recommend implementing the following sequence.

```
# 1. Split the integrated dataset FIRST# Use a reproducible split, preferably temporal if# your objective is predicting future taxi fares.train, validation, test = split_data(data)# 2. Apply predefined, feature-based validity rules# consistently to each split.# Do NOT filter evaluation rows using fare_amount.train = clean_features(train)validation = clean_features(validation)test = clean_features(test)# 3. Fit imputers exclusively on training data.passenger_median = train["passenger_count"].median()# 4. Apply the fitted imputation value everywhere.for df in [train, validation, test]:    df["passenger_count_missing"] = (        df["passenger_count"].isna().astype(int)    )    df["passenger_count"] = (        df["passenger_count"].fillna(passenger_median)    )# 5. Remove invalid target observations from training only.train = train[train["fare_amount"] > 0]# 6. Train using training data.# Tune using validation RMSE.# Evaluate once on the untouched test population.
```

This is conceptual pseudocode: your actual implementation should preserve the original missingness indicators before replacing values and should keep target and feature processing separate.

**One additional consideration:** Since you are predicting November 2025 fares, consider a chronological validation strategy if the goal is to generalize to future trips. Random splitting can allow very similar trips from the same operating periods to appear in both training and validation.

## **5. Final verdict: What I would change before locking the pipeline**

**Block missingness**

Keep

Retain all 1.01M trips. Add missingness indicators and preserve `payment_type = 0` as its own category. Change `"N"` to `"Unknown"` for missing store-and-forward flags.

**Unknown zones**

Keep

Normalize `"N/A"` and `"Unknown"` into a consistent unknown category.

**Physical validity**

Refine

Investigate tiny positive fares, refine the speed filter for short trips, and validate the 180-minute and 100-mile thresholds.

**IQR outliers**

Keep

Retain legitimate high fares and long distances, particularly airport trips.

**Test-set preprocessing**

Keep

Apply predefined feature-based rules consistently, fit all learned preprocessing statistics on training only, and never filter test rows based on their actual target values.

## **6. Three experiments I strongly recommend before finalizing**

Rather than relying entirely on theoretical arguments, use your validation set to quantify the impact of your decisions.

| Experiment        | Comparison                                                     | What it tells you                                |
| ----------------- | -------------------------------------------------------------- | ------------------------------------------------ |
| Population effect | All trips vs. standard payment types                           | Whether payment-type-0 trips hurt generalization |
| Speed filtering   | 80 mph vs. refined short-trip handling                         | Whether valid short trips are being discarded    |
| Fare filtering    | All positive fares vs. verified minimum-fare anomalies removed | Whether corrupted targets are hurting RMSE       |

For each experiment, keep the same validation population wherever possible and report:

- Overall RMSE.
- RMSE for `payment_type = 0`.
- RMSE for standard payment types.
- Number of observations removed.
- Percentage of validation observations affected.

Do not choose thresholds based on test RMSE.

**My overall assessment:** Your team has a good foundation. The most important improvements are preserving information about the alternative fare population, avoiding false exclusions from the speed threshold, and separating target-based cleaning from feature-based preprocessing.

I would prioritize those three changes over introducing more aggressive outlier removal. Your goal is not to produce the cleanest-looking dataset; it is to preserve the observations that represent the actual fare-prediction problem while removing demonstrably invalid records.