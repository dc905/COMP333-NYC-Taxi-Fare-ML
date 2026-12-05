# Transformation: Claude, prompts 1 to 3

LLM: Claude, in a Claude Code session (asked on 2026-12-05, after the team chose Claude as the only LLM).
Note: Claude had already read the Phase 1 notebook in this session, so this answer is not fully independent
of what the team built.

## Prompt 1

We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and scikit-learn.

Which transformations should we apply before modeling (new features, scaling, encoding, log transforms)? Our
columns are the 20 TLC columns, plus `pickup_hour`, `pickup_date`, the hourly weather columns
(`temperature_2m`, `relative_humidity_2m`, `precipitation`, `rain`, `snowfall`, `weather_code`,
`wind_speed_10m`), `holiday_name`, `is_holiday`, and `PU_`/`DO_` Borough, Zone and service_zone.

## Response 1

* **Duration**: `dropoff − pickup` in minutes. It is the most useful new feature, because the meter charges
  for slow-traffic minutes as well as distance.
* **Time features**: hour of day, weekday and a weekend flag (fares and traffic change with time).
* **Flags**: airport trip (pickup or dropoff service zone is Airports or EWR, because of flat and airport
  fares) and rain (`rain` > 0).
* **Weather code**: group the WMO codes into a few categories (clear, cloudy, drizzle, rain, snow).
* **Log transforms**: `log(1 + x)` for `trip_distance` and for the target `fare_amount`; both have long right
  tails. Remember to convert predictions back with `exp(x) − 1` before computing RMSE in dollars.
* **Encoding**: one-hot encode the weather group, pickup and dropoff borough, and `RatecodeID` (the rate code
  matters a lot: code 2 is the JFK flat fare). Zone IDs can stay as numbers for tree models.
* **Scaling**: standardize the continuous columns (temperature, humidity, wind, duration). Tree models do not
  need it, but linear models do.
* **Fit every scaler and encoder on the training set only** and apply it to the test set, with unseen
  categories mapped to all zeros.

## Prompt 2

We are going to use tree models (LightGBM). Do we still need the scaling and one-hot encoding? Our Phase 1
notebook already standardized the columns on the whole dataset.

## Response 2

Trees do not need scaling: a split on a standardized column is the same split as on the raw column. One-hot
encoding is also optional for LightGBM, which can handle categories itself. Keep both anyway if you compare
against a linear baseline (Ridge needs them), so every model gets the same features.

The Phase 1 scaling is a bigger issue than whether trees need it: it was fitted on the whole dataset, so the
mean and standard deviation include the test trips. Redo it after the split: fit the scaler and the list of
one-hot categories on the training set and only apply them to the validation and test sets.

## Prompt 3

We trained on `log(1 + fare)`. When we report RMSE, do we compute it on the log scale or in dollars?

## Response 3

In dollars. Convert the predictions back with `exp(x) − 1` and compute RMSE against the original
`fare_amount`, so the number means "typical error in dollars" and can be compared with the baseline and with
an LLM's direct predictions.

Be aware that a model trained on the log target minimizes relative error, which favors cheap trips, and the
back-transformed prediction is closer to the median than the mean. It usually still lowers the dollar RMSE for
skewed targets like fares, but test it: train the same model with and without the log target and compare the
dollar RMSE on the validation set. Keep it only if it helps.
