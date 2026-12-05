# Improvement over the baseline

Metric: RMSE in dollars on the same held-out test set (727,721 regular trips; lower is better, so a negative
delta is an improvement). Source: Section 3 of `notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb`.

The same model (LightGBM with fixed settings: 400 trees, learning rate 0.1, 127 leaves) is used for every row,
so only the data preparation changes. The steps are cumulative: each row adds to the row above it.
**Baseline**: the model trained on the raw training trips (no cleaning), with 9 raw columns
(`trip_distance`, `PULocationID`, `DOLocationID`, `passenger_count`, `RatecodeID`, `VendorID`,
`temperature_2m`, `precipitation`, `is_holiday`) and the raw `fare_amount` as target.

| Data preparation step | Baseline RMSE | New RMSE | Delta (New − Baseline) | Delta vs previous step |
| --- | --- | --- | --- | --- |
| Cleaning | 6.475 | 5.536 | −0.939 | −0.939 |
| Transformation | 6.475 | 4.209 | −2.266 | −1.327 |
| Feature selection | 6.475 | 4.209 | −2.266 | −0.001 |

What each step did:

* **Cleaning** (Phase 1, D.1 and D.2): nulls filled with values learned on the training set, then 12.9% of
  trips removed as impossible (non-positive fares, zero distance, durations ≤ 0 or > 180 minutes, speeds
  > 80 mph, distances > 100 miles). Training on refunds and broken meters taught the baseline wrong fares.
* **Transformation** (Phase 1, D.3): trip duration, hour of day, weekday, weekend, rain and airport flags,
  log of distance, standardized weather and duration, one-hot weather group, boroughs and rate code, and
  `log(1 + fare)` as the target. Duration becomes the most important feature (highest gain), as expected: the meter charges for slow
  minutes.
* **Feature selection**: features ranked by LightGBM gain; the smallest set within 0.2% of the best
  validation RMSE was kept. **25 of 44** features remain. RMSE is unchanged (−0.001): the gain is a
  simpler model, not a more accurate one. Dropped: passenger count, snowfall, precipitation, the weekend flag,
  most borough columns and the rarer weather groups.

Final model after model selection (Section 4): random forest, test RMSE **4.056** (−2.419 vs the baseline,
−37.4%). See `comparisons.md`.
