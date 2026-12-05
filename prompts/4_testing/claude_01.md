# Testing: Claude, prompts 1 to 3

LLM: Claude, in a Claude Code session (asked on 2026-12-05, after the team chose Claude as the only LLM).
Note: Claude had already read the Phase 1 notebook in this session, so this answer is not fully independent
of what the team built.

## Prompt 1

We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and scikit-learn.

We trained tree-based models on 2.6M trips. How should we test the final model beyond one RMSE number to make
sure it generalizes and is not leaking information?

## Response 1

* **One fixed test set** for every number you report, drawn before any cleaning or fitting. Make every choice
  (features, model, early stopping) on a separate validation set, never on the test set.
* **Compare against simple references**: a mean predictor and the baseline model, so the RMSE has context.
* **Report several metrics**: RMSE, MAE and R². RMSE is dominated by a few large errors; MAE shows the typical
  error.
* **Train vs test RMSE**: a large gap means overfitting.
* **Error by segment**: distance bands, airport vs other trips, rate code, borough, holidays and weekends.
  This shows where the model fails (likely negotiated fares, unknown rate codes and out-of-city trips).
* **Later dates**: train on the first part of the month and test on the last week. A random split mixes days;
  a time split checks that the model works on future trips (the last week includes Thanksgiving).
* **Leakage check**: make sure no feature is part of the bill (`total_amount`, tips, surcharges) or derived
  from the target (`log_fare`), and look at feature importance: a suspiciously dominant feature is a warning.
* **Sanity checks**: no negative predictions, and plot predicted vs actual and the residuals.

## Prompt 2

We ran the later-dates check: trained on trips before November 24 and tested on November 24 to 30. RMSE is
4.446, against 4.051 for the random-split model on the same trips. Is that a problem?

## Response 2

It is a real but moderate drop, about 10%, and expected. Three things change at once: the later-date model
trains on fewer trips, it never sees a holiday week like Thanksgiving, and a random split lets the model see
trips from the same days and hours as the test trips, which flatters it. The random-split number is the
optimistic one; 4.446 is closer to what you would get on next month's trips.

It does not mean the model is broken: the error stays far below the baseline. Report both numbers and say the
random-split RMSE is an upper bound on quality.

## Prompt 3

Our error by segment shows rate code 5 (negotiated fares) with an RMSE of 26.37 on 4,999 trips, against 0.93 for
standard metered trips. Should we remove negotiated fares so the overall RMSE looks better?

## Response 3

No. Removing them from the test set after seeing the errors would be choosing the test set to fit the
result. Negotiated fares are agreed between the driver and the passenger, so the trip data cannot predict
them well; that is a limit of the data, not a bug in the model.

Report it instead: most of the overall error comes from trips without a metered fare (rate codes 5 and 99, and
out-of-city trips), while standard metered trips are predicted within about a dollar. If you wanted to exclude
them, the decision would have to be made before testing and applied to training and test alike, as a change
of what the model predicts.
