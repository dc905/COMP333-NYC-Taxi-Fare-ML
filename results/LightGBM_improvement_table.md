# Improvement over the baseline (LightGBM raw)

Metric: RMSE on the same held-out test set (lower is better, so a negative delta is an improvement).

| Data preparation step | RMSE | Delta (New - Previous) | Delta (New − Baseline) |
| --- | --- | --- | --- |
| Baseline | 6.3549 | NaN | 0.0000 |
| Cleaning | 6.3496 | -0.0053 | -0.0053 |
| Transformation | 4.1271 | -2.2225 | -2.2278 |
| Feature selection | 4.1530 | 0.0259 | -2.2019 |
