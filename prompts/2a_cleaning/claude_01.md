I'll check the current TLC data dictionary first, because your reading of `payment_type = 0` affects the answer to question 1.

Your strategy is mostly sound, but one premise needs correcting first: **`payment_type = 0` is documented.** The TLC yellow taxi dictionary defines it as Flex Fare trip, an upfront e-hail price other than those calculated by the taximeter. So your block is a different pricing process, not just missing data.

## 1. The missingness flag

The flag lets the model price Flex trips differently from metered ones. Without it, imputed rows look like ordinary one-passenger trips.

- **It's redundant.** It duplicates `payment_type == 0` and nearly duplicates `RatecodeID = 99`. That's harmless for trees, but can make linear coefficients unstable.
- **A flag alone isn't enough for linear models.** It only shifts the intercept. Add `flex × distance` and `flex × duration`.
- **Two columns have no plan.** For `congestion_surcharge` and `Airport_fee`, don't silently fill 0. Keep NaN if your model handles it, or drop or derive them from information known at pickup.
- **RMSE risk:** upfront prices can reflect demand and estimated routes, so actual distance and duration may explain them less well. Report RMSE for Flex and metered trips separately, and compare one model against two.

Also check how many of the 540,364 removed rows are Flex. A very uneven removal rate would change what your model covers.

## 2. Validity thresholds

| Edge case | Problem | Suggestion |
|---|---|---|
| $0.01 fares | Pass `fare > 0` | For metered trips, require at least the $3.00 initial charge; inspect Flex separately |
| Huge fares | **No upper bound at all**, your biggest RMSE exposure | Audit high fares against distance and duration |
| Very short trips | Speed is unstable when duration is a few seconds | Flag near-zero distance or duration; apply the speed rule above a minimum duration |
| Negotiated fare, 0.01 mi | Passes `distance > 0` | Keep if plausible and add a `near_zero_distance` flag |
| DST ended Nov 2, 2025 | Local timestamps can make 1–2 a.m. durations an hour short or negative | Convert to UTC where unambiguous, otherwise flag |
| Refund or void pairs | Dropping the negative row may leave its positive original | Match on times, zones and absolute fare; check payment types 3, 4 and 6 |

To see why the upper tail matters, suppose 728k test rows (20%) and an RMSE of $4. A single $1,000 error raises it to about $4.17, and a single $5,000 error to about $7.10.

Two related fixes:
- **Don't merge zones 264 and 265.** In the TLC zone lookup, 265 means outside NYC, which is strong fare information. 264 is the truly unknown one.
- **Set speed to NaN, not `inf`,** when `duration_min <= 0`.

Keeping the IQR outliers is right. An airport share of 73% doesn't validate the other 27%, though, so spot-check those.

## 3. Test-set filtering and train-only fitting

**Yes, with conditions.** Fix the rules before looking at test results, apply them identically, and never drop rows because the model predicts them badly.

The catch is that `fare > 0` filters on the **target**. In deployment you can't know a trip will be voided before predicting it. So describe your metric as "RMSE on valid completed trips", and report how many test rows were removed. As a robustness check, also report RMSE using only input-based filters.

Imputation statistics come **only from training data** because the test set stands in for unseen trips. Using its median or mode lets information about those trips shape the model, which can make the score optimistic. The median will probably be 1 either way, but the pipeline should still be correct. In cross-validation, refit inside each fold.

## Before you lock it

Decide **when the prediction is made**. `trip_distance`, `duration_min` and speed are only known after the trip. That's fine for estimating a fare at drop-off, but it's leakage if you claim to quote at pickup.