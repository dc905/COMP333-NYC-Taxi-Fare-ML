# Modeling: Claude, prompts 2 to 4 (follow-up)

LLM: Claude, in a Claude Code session.

## Prompt 2

Following your first answer we were leaning towards LightGBM, mainly because it is fast. Before we commit to
it, what alternatives should we try, and how do we compare them fairly?

## Response 2

LightGBM is a good, fast choice for about 3.6M rows. Reasonable alternatives:

* scikit-learn's `HistGradientBoostingRegressor` (same idea as LightGBM, no extra library),
* XGBoost with `tree_method="hist"` (similar speed and accuracy),
* a random forest (no boosting, slower at this size, but often strong on tabular data),
* CatBoost (good with categories, slower to train).

Keep a mean predictor and a linear model (Ridge) as references. To compare fairly, give every model the same
features and target, choose settings on the validation set only, and report all of them on the same test set.

## Prompt 3

Instead of picking models by hand, is there a tool that can screen many model types for us? We read about AutoML
but don't know which library fits a dataset this size.

## Response 3

Two tools fit well together:

* **LazyPredict** trains about 40 scikit-learn regressors with default settings and ranks them. Some of them are
  far too slow for millions of rows, so run it on a sample (about 20,000 trips) as a first screen.
* **FLAML** is AutoML with a time budget. It searches and tunes LightGBM, XGBoost, random forest and extra trees
  and is light enough for the full training set.

AutoGluon is often more accurate, but it is heavy and its stacked ensemble is hard to explain in a course report.
Suggested plan: screen with LazyPredict on a sample, run FLAML on the full training set, and add its best model to
your own comparison.

## Prompt 4

We decided to use one LLM (you) and to check your advice with our own experiments and AutoML instead of asking a
second LLM. Here are the validation RMSEs: random forest 3.891, FLAML (it picked a tuned LightGBM) 3.933, our
LightGBM with early stopping 3.934, HistGradientBoosting 4.062, XGBoost 4.113, Ridge 12.821. You recommended
LightGBM, but the random forest is best. Which one should be our final model?

## Response 4

The random forest. You set the rule before looking at the test set (choose on validation), and it has the lowest
validation RMSE, so follow the rule even though it goes against my first recommendation. Say so in the report:
the advice was partly confirmed (tree ensembles are far ahead of the linear model, and AutoML independently chose
LightGBM), but the experiment overruled it on the final pick.

Also report how close it is: the top three models are within about $0.04 of each other on validation, and the
top four within $0.11. With about
290,000 validation trips the ranking is probably real, but the practical difference is small. LightGBM would be a
defensible choice if prediction speed or model size mattered more than the last few cents of RMSE.
