# Testing: Claude, prompt 1

LLM: Claude, in a Claude Code session (asked on 2026-12-05, after the team chose Claude as the only LLM).
Note: Claude had already read the Phase 1 notebook in this session, so this answer is not fully independent
of what the team built.

## Prompt

We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and scikit-learn.

We trained tree-based models on 2.6M trips. How should we test the final model beyond one RMSE number to make
sure it generalizes and is not leaking information?

## Response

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
