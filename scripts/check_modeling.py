"""Check the Stage 3 suggestions on the original validation split only."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from taxi_pipeline import TaxiPreprocessor, filter_valid_trips, load_and_integrate, split_trips


def load_splits(folder):
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf8"))
    features = metrics["feature_selection"]["selected_features"]
    data, _ = load_and_integrate(folder)
    train_ids, val_ids, _ = split_trips(data[["trip_id"]])
    train, _ = filter_valid_trips(data.iloc[train_ids.trip_id])
    val, _ = filter_valid_trips(data.iloc[val_ids.trip_id])
    del data
    assert len(train) == metrics["splits"]["train_sub"]["rows_out"]
    assert len(val) == metrics["splits"]["val"]["rows_out"]
    print("Rows (train, validation):", len(train), len(val))
    return train, val, features


def validation_errors(folder):
    train, val, features = load_splits(folder)
    prep = TaxiPreprocessor().fit(train)
    x = prep.transform(train)[features]
    xv = prep.transform(val)[features]
    y = train.fare_amount.to_numpy(dtype=np.float32)
    yv = val.fare_amount.to_numpy(dtype=np.float32)
    days = val.tpep_pickup_datetime.dt.day.to_numpy()
    rates = xv.RatecodeID.to_numpy()
    del train, val

    errors = {}
    for name, target, minimum in [("raw20", y, 20), ("raw200", y, 200),
                                   ("log20", np.log1p(y), 20)]:
        model = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            min_child_samples=minimum, subsample_for_bin=200_000,
            random_state=42, n_jobs=12, verbose=-1,
        )
        model.fit(x, target)
        pred = model.predict(xv)
        if name == "log20":
            pred = np.expm1(np.clip(pred, 0, 8))
        errors[name] = (pred - yv) ** 2
        print(name, "validation RMSE", np.sqrt(errors[name].mean()))

    forest = RandomForestRegressor(
        n_estimators=60, max_depth=22, min_samples_leaf=5, max_samples=0.50,
        max_features=0.75, random_state=42, n_jobs=12,
    )
    forest.fit(x, np.log1p(y))
    errors["forest"] = (np.expm1(np.clip(forest.predict(xv), 0, 8)) - yv) ** 2
    return rates, days, errors


def bootstrap(days, errors, pairs):
    # Resample pickup dates in pairs so each model sees exactly the same trips.
    rng = np.random.default_rng(42)
    dates = np.unique(days)
    draws = rng.choice(dates, (2000, len(dates)))
    sizes = np.bincount(days)[draws].sum(axis=1)
    boot = {}
    for name, e in errors.items():
        totals = np.bincount(days, weights=e)
        boot[name] = np.sqrt(totals[draws].sum(axis=1) / sizes)
    for a, b in pairs:
        delta = np.sqrt(errors[a].mean()) - np.sqrt(errors[b].mean())
        low, high = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        print(f"{a} minus {b}: {delta:.4f}, 95% day bootstrap [{low:.4f}, {high:.4f}]")


def report(rates, days, errors):
    print("Rate, trips,", ", ".join(errors), "(RMSE in USD)")
    for code in ["all", *np.unique(rates)]:
        mask = np.ones(len(rates), dtype=bool) if code == "all" else rates == code
        print(code, mask.sum(), *(f"{np.sqrt(e[mask].mean()):.4f}" for e in errors.values()))
    bootstrap(days, errors, [("raw200", "raw20"), ("forest", "raw20"), ("forest", "log20")])
    for base in ("raw20", "log20"):
        diff = errors[base] - errors["forest"]
        special = np.isin(rates, [5, 99])
        print(base, "rates 5 and 99, change in SSE / total change:", diff[special].sum() / diff.sum())


if __name__ == "__main__":
    print("LightGBM", lgb.__version__, "scikit-learn", sklearn.__version__)
    report(*validation_errors(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"))
