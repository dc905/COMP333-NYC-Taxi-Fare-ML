"""Compare the random test set and Thanksgiving week without fitting new models."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from taxi_pipeline import filter_valid_trips, split_trips, temporal_split_trips


def check_splits(trips, splits):
    fields = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
              "PULocationID", "DOLocationID", "trip_distance"]
    hashes = {}
    for name, part in zip(("train", "val", "test"), splits):
        raw = trips.loc[part.trip_id]
        clean, _ = filter_valid_trips(raw)
        fingerprints = pd.util.hash_pandas_object(clean[fields], index=False)
        for other, previous in hashes.items():
            print(other, name, "shared fingerprints", len(previous.intersection(fingerprints)))
        hashes[name] = pd.Index(fingerprints.unique())
        if name == "test":
            for flex in (True, False):
                before = (raw.payment_type.eq(0) == flex).sum()
                after = (clean.payment_type.eq(0) == flex).sum()
                print("Flex" if flex else "Other", before, after, f"{after / before:.2%} retained")
            # Hold all non-fare filters fixed and count additional eligible rows.
            eligible, _ = filter_valid_trips(raw.assign(fare_amount=1.0))
            print("Excluded only by fare rule", len(eligible) - len(clean))
            print("Missing passenger count vs Flex mismatches",
                  (clean.passenger_count.isna() != clean.payment_type.eq(0)).sum())
            flex_rows = clean.loc[clean.payment_type.eq(0)]
            print("Flex with missing rate", flex_rows.RatecodeID.isna().sum())


def main(path):
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf8"))
    verification = metrics["verification"]
    n = verification["sanity_checks"]["n_test_rows"]
    rmse = verification["temporal_generalization"]["random_split_test_rmse"]
    for row in verification["segment_errors"]["ratecode_label"]:
        share = (row["n_rows"] / n) * (row["rmse"] / rmse) ** 2
        print(row["segment"], f"{share:.2%} of squared error")

    trips = pd.read_parquet(path, columns=[
        "VendorID", "payment_type", "passenger_count", "RatecodeID",
        "tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance",
        "fare_amount", "PULocationID", "DOLocationID", "tip_amount", "total_amount",
    ])
    trips = trips.loc[trips.tpep_pickup_datetime.between(
        "2025-11-01", "2025-12-01", inclusive="left"
    )].reset_index(drop=True)
    trips["trip_id"] = trips.index
    frozen = pd.read_csv(ROOT / "results/dataset_awareness/masked_rows_5_ground_truth.csv")
    for col in ["fare_amount", "tip_amount", "total_amount"]:
        assert (trips.loc[frozen.trip_id, col].to_numpy() == frozen[col].to_numpy()).all()

    for model in ("claude", "gpt"):
        guesses = pd.read_csv(ROOT / f"results/dataset_awareness/{model}_guesses_5.csv")
        fares = frozen.set_index("trip_id").fare_amount
        predicted = guesses.set_index("trip_id").fare_amount
        assert predicted.index.is_unique and set(predicted.index) == set(fares.index)
        print(model, f"five-trip fare RMSE = {((predicted - fares) ** 2).mean() ** 0.5:.4f}")

    zones = pd.read_csv(ROOT / "data/taxi_zone_lookup.csv")
    airports = zones.loc[zones.service_zone.isin(["Airports", "EWR"]), "LocationID"]
    weather = pd.read_csv(ROOT / "data/weather_hourly.csv", parse_dates=["time"]).set_index("time")
    splits = split_trips(trips[["trip_id"]])
    check_splits(trips, splits)
    random_test = splits[2]
    future = temporal_split_trips(trips[["trip_id", "tpep_pickup_datetime"]])[2]
    for label, ids, expected in [
        ("Random", random_test.trip_id, n),
        ("Nov 24-30", future.trip_id, verification["temporal_generalization"]["n_test"]),
    ]:
        test, _ = filter_valid_trips(trips.loc[ids])
        assert len(test) == expected
        if label == "Random":
            assert frozen.trip_id.isin(test.trip_id).all()
        airport = test.PULocationID.isin(airports) | test.DOLocationID.isin(airports)
        temps = test.tpep_pickup_datetime.dt.floor("h").map(weather.temperature_2m)
        assert temps.notna().all()
        print(label, len(test), f"Flex {test.payment_type.eq(0).mean():.2%}, "
              f"airport {airport.mean():.2%}, mean trip speed "
              f"{test.speed_mph.mean():.2f} mph, mean pickup temperature {temps.mean():.2f} F")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/yellow_tripdata_2025-11.parquet")
