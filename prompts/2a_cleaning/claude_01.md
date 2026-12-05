# Cleaning: Claude, prompts 1 to 3

LLM: Claude, in a Claude Code session (asked on 2026-12-05, after the team chose Claude as the only LLM).
Note: Claude had already read the Phase 1 notebook in this session, so this answer is not fully independent
of what the team built.

## Prompt 1

We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and scikit-learn.

About 24% of trips have `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge` and
`Airport_fee` missing together, and some trips have fares ≤ 0, zero distance, dropoff before pickup or
durations over 3 hours. How should we handle the missing values and the outliers?

## Response 1

* **The block of missing values**: do not drop these trips. When five columns are missing on exactly the same
  rows, it is a reporting pattern (these records usually have `payment_type` 0), and the time, distance,
  zones and fare are still there. Fill each column with a value you can justify: `passenger_count` with the
  median (1) plus a 0/1 flag saying it was filled, `RatecodeID` with 99 (the TLC code for unknown),
  `store_and_fwd_flag` with the most common value, and the two surcharges with 0.
* **Learn fill values on the training set only**, after the train/test split, so the test set never
  influences them.
* **Impossible trips**: remove trips with `fare_amount` ≤ 0 (refunds, voids, disputes), `trip_distance` ≤ 0,
  dropoff at or before pickup, durations over 3 hours (meter left running), distances over 100 miles and
  average speeds over about 80 mph. Report how many each rule removes; one trip can break several rules.
* **Passenger counts of 0 or above 6**: data-entry errors on otherwise valid trips: set them to 1 rather than
  removing the trip.
* **Statistical outliers** (IQR): check them, but keep them. Most high fares and long distances are airport
  trips, which are real and important for the model. Use a log transform instead of removing them.
* **Never use the bill columns** (`total_amount`, `tip_amount`, the surcharges, `payment_type`) as
  features: they are parts of the fare or only known after payment.

## Prompt 2

We are hesitant about filling `RatecodeID` with 99. In our data that block is about 20% of the trips. Won't the
model just treat all of them as one strange group? Would it be safer to drop them, since we don't know their
rate code?

## Response 2

Dropping them would remove a fifth of the data, and the same kind of trips will appear in any future data,
so a model trained without them would be worse on exactly those trips. Treating them as one group is fine:
"rate code unknown" is information, because these records come from a different reporting path and their
fares behave differently. That is why the fill should be a distinct code (99), not the most common code (1),
which would mix them with standard metered trips.

Add the 0/1 flag for the filled `passenger_count` as well, so the model can tell filled rows from real ones.
Then check the test error for rate code 99 on its own in the testing stage. Expect it to be higher than for
rate code 1.

## Prompt 3

Should the impossible-trip rules be applied to the test set too? It feels like we would be cleaning the test set
to make our results look better.

## Response 3

Apply the validity rules to the test set, but keep everything learned from the data (fill values, medians,
scalers) fitted on the training set only. The two are different:

* The **validity rules** define what you are predicting: regular trips with a positive fare, a real distance
  and a plausible duration. A refund with a negative fare is not a fare you want to predict. The rules are fixed
  in advance and use nothing learned from the data, so applying them to the test set does not leak anything.
* **Fill values** are statistics of the data. If you computed them on all trips, the test set would influence
  the training data.

To stay transparent, split first, report how many test trips the rules remove, and state in the report that
the RMSE is for regular trips.
