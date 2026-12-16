"""Compare four raw-dollar LightGBM models without scoring the test set."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import train_test_split

from check_modeling import ROOT, bootstrap, load_splits
from taxi_pipeline import TaxiPreprocessor, assert_no_leakage


def main(folder):
    train, val, features = load_splits(folder)
    fit, stop = train_test_split(train, test_size=0.1, random_state=44)
    del train
    prep = TaxiPreprocessor().fit(fit)
    # Encode each ordered zone pair by its frequency in the inner training set.
    counts = fit.groupby(["PULocationID", "DOLocationID"]).size()

    def inputs(frame):
        x = prep.transform(frame)[features].copy()
        x["avg_mph"] = frame.speed_mph.to_numpy()
        x["slow"] = (x.avg_mph < 6).astype("int8")
        x["missing_rate"] = frame.RatecodeID.isna().to_numpy(dtype="int8")
        x["route_count"] = counts.reindex(
            list(zip(frame.PULocationID, frame.DOLocationID)), fill_value=0
        ).to_numpy(dtype="int32")
        x["jfk_manhattan"] = (
            ((x.PULocationID == 132) & (x.DO_Manhattan == 1)) |
            ((x.DOLocationID == 132) & (x.PU_Manhattan == 1))
        ).astype("int8")
        x["airport_rate"] = x.is_airport_trip * x.RatecodeID
        assert_no_leakage(list(x.columns))
        return x

    x, xs, xv = map(inputs, (fit, stop, val))
    y, ys, yv = [part.fare_amount.to_numpy(dtype="float32") for part in (fit, stop, val)]
    print("Fit, early stopping, validation:", len(y), len(ys), len(yv))
    del fit, stop
    errors = {}
    for name, cols, minimum in [("A", features, 50), ("B", features, 1000),
                                ("C", list(x.columns), 50), ("D", list(x.columns), 1000)]:
        model = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=minimum,
            feature_pre_filter=False, random_state=42, n_jobs=12, verbose=-1,
        )
        model.fit(x[cols], y, eval_set=[(xs[cols], ys)], eval_metric="rmse",
                  callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        residual = model.predict(xv[cols]) - yv
        errors[name] = residual ** 2
        print(name, "trees", model.best_iteration_, "mean signed error", residual.mean(),
              "RMSE", np.sqrt(errors[name].mean()))

    # Payment type is for auditing only. The slices below can overlap.
    flex = val.payment_type.eq(0).to_numpy()
    rate = xv.RatecodeID.to_numpy()
    print("Flex with rate 99:", np.sum(flex & (rate == 99)), "of", flex.sum())
    slices = {"standard": rate == 1, "negotiated": rate == 5, "unknown": rate == 99,
              "airport": xv.is_airport_trip.to_numpy() == 1, "Flex": flex, "other": ~flex}
    k = int(np.ceil(0.01 * len(val)))
    for label, values in [("highest fares", yv), ("worst A errors", errors["A"])]:
        mask = np.zeros(len(val), dtype=bool)
        mask[np.argsort(values, kind="stable")[-k:]] = True
        slices[label] = mask
    print("Group, trips, A/B/C/D (RMSE and share of total squared error)")
    for label, mask in slices.items():
        print(label, mask.sum(), *(f"{np.sqrt(e[mask].mean()):.4f} ({e[mask].sum()/e.sum():.2%})"
                                   for e in errors.values()))
    bootstrap(val.tpep_pickup_datetime.dt.day.to_numpy(), errors,
              [("B", "A"), ("C", "A"), ("D", "B"), ("D", "C"), ("C", "B"), ("D", "A")])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data")
