# Improvement over the baseline (Ridge)
Ridge was chosen for evaluation metrics in the interest of speed during demo and providing general trends between preprocessing stages.
Metric: RMSE on the same held-out test set (lower is better, so a negative delta is an improvement).

| Data preparation step | RMSE | Delta (New - Previous) | Delta (New − Baseline) |
| --- | --- | --- | --- |
| Baseline | 17.3923 | NaN | 0.0000 |
| Cleaning | 8.8663 | -8.5260 | -8.5260 |
| Transformation | 6.7328 | -2.1335 | -10.6595 |
| Feature selection | 6.8632 | 0.1304 | -10.5291 |
