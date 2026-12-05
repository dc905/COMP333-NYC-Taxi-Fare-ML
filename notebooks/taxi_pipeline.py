"""Shared data steps for the NYC taxi fare project (Phase 2: modeling and testing).

The integration and cleaning rules are the same as in the Phase 1 notebook
(COMP_333_-_NYC_Taxi_Analysis.ipynb). The difference is the order: here the
data is split into train and test BEFORE any value is learned from it
(medians, modes, scalers, one-hot categories), so the test set never leaks
into training.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# Columns that are parts of the bill or only known after payment (Phase 1, Section D.3)
LEAKAGE_COLS = ["total_amount", "tip_amount", "tolls_amount", "extra", "mta_tax",
                "improvement_surcharge", "congestion_surcharge", "Airport_fee",
                "cbd_congestion_fee", "payment_type"]

# Features available before any cleaning or transformation (used by the baseline)
RAW_FEATURES = ["trip_distance", "PULocationID", "DOLocationID", "passenger_count",
                "RatecodeID", "VendorID", "temperature_2m", "precipitation", "is_holiday"]


def load_integrated(trips_path, csv_dir):
    """Section C of Phase 1: trips + hourly weather + holidays + pickup/dropoff zones."""
    csv_dir = Path(csv_dir)
    trips = pd.read_parquet(trips_path)
    zones = pd.read_csv(csv_dir / "taxi_zone_lookup.csv", keep_default_na=False)
    hol = pd.read_csv(csv_dir / "federal_holidays.csv", parse_dates=["holiday_date"])
    weather = pd.read_csv(csv_dir / "weather_hourly.csv", parse_dates=["time"])
    weather = weather.drop_duplicates("time")

    trips = trips[(trips.tpep_pickup_datetime >= "2025-11-01") &
                  (trips.tpep_pickup_datetime < "2025-12-01")].copy()
    trips.insert(0, "trip_id", np.arange(len(trips)))
    trips["pickup_hour"] = trips.tpep_pickup_datetime.dt.floor("h")
    trips["pickup_date"] = trips.tpep_pickup_datetime.dt.normalize()

    n_before = len(trips)
    m = trips.merge(weather, left_on="pickup_hour", right_on="time", how="left")
    m = m.merge(hol[["holiday_date", "holiday_name"]],
                left_on="pickup_date", right_on="holiday_date", how="left")
    m["is_holiday"] = m.holiday_name.notna().astype(int)
    pu = zones.add_prefix("PU_").rename(columns={"PU_LocationID": "PULocationID"})
    do = zones.add_prefix("DO_").rename(columns={"DO_LocationID": "DOLocationID"})
    m = m.merge(pu, on="PULocationID", how="left").merge(do, on="DOLocationID", how="left")
    assert len(m) == n_before, "row count changed: a join key was duplicated"
    m = m.rename(columns={"airport_fee": "Airport_fee"})
    m["duration_min"] = (m.tpep_dropoff_datetime - m.tpep_pickup_datetime).dt.total_seconds() / 60
    return m.drop(columns=["time", "holiday_date"])


def split_train_test(df, test_size=0.2, seed=SEED):
    """Random 80/20 split on trip_id, done before cleaning so test statistics are never used."""
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(df)) < test_size
    return df[~is_test].copy(), df[is_test].copy()


def valid_trip_mask(df):
    """Phase 1 rule-based outlier detection (Table D3): True = a regular trip we want to predict."""
    hours = df.duration_min / 60
    speed = np.where(hours > 0, df.trip_distance / hours.where(hours > 0), np.nan)
    invalid = ((df.fare_amount <= 0) | (df.trip_distance <= 0) | (df.trip_distance > 100) |
               (df.duration_min <= 0) | (df.duration_min > 180) | (speed > 80))
    return ~invalid


def fit_cleaning(train):
    """Learn the fill values (Phase 1, Table D1) on the training set only."""
    return {"passenger_count": float(train.passenger_count.median()),
            "store_and_fwd_flag": train.store_and_fwd_flag.mode()[0]}


def apply_cleaning(df, fill, drop_invalid=True):
    """Phase 1 Section D.1 and D.2 with fill values learned on train."""
    df = df.copy()
    df["passenger_count_missing"] = df.passenger_count.isna().astype(int)
    df["passenger_count"] = df.passenger_count.fillna(fill["passenger_count"])
    df["RatecodeID"] = df.RatecodeID.fillna(99)
    df["store_and_fwd_flag"] = df.store_and_fwd_flag.fillna(fill["store_and_fwd_flag"])
    df["congestion_surcharge"] = df.congestion_surcharge.fillna(0)
    df["Airport_fee"] = df.Airport_fee.fillna(0)
    df["holiday_name"] = df.holiday_name.fillna("None")
    for side in ["PU", "DO"]:
        for c in [f"{side}_Borough", f"{side}_Zone", f"{side}_service_zone"]:
            df[c] = df[c].replace({"N/A": "Unknown", "": "Unknown"}).fillna("Unknown")
    df.loc[(df.passenger_count == 0) | (df.passenger_count > 6), "passenger_count"] = 1
    if drop_invalid:
        df = df[valid_trip_mask(df)].copy()
    return df


def weather_group(code):
    """Phase 1 Table D6: WMO weather codes grouped into readable categories."""
    if code == 0: return "clear"
    if code <= 3: return "cloudy"
    if code in (45, 48): return "fog"
    if 51 <= code <= 57: return "drizzle"
    if 61 <= code <= 67 or 80 <= code <= 82: return "rain"
    if 71 <= code <= 77 or code in (85, 86): return "snow"
    if code >= 95: return "thunderstorm"
    return "other"


def add_engineered(df):
    """Phase 1 Section D.3 feature engineering (values that need nothing learned from data)."""
    df = df.copy()
    df["pickup_hour_of_day"] = df.tpep_pickup_datetime.dt.hour
    df["weekday"] = df.tpep_pickup_datetime.dt.dayofweek
    df["is_weekend"] = (df.weekday >= 5).astype(int)
    df["is_rain"] = (df["rain"] > 0).astype(int)
    df["is_airport_trip"] = (df.PU_service_zone.isin(["Airports", "EWR"]) |
                             df.DO_service_zone.isin(["Airports", "EWR"])).astype(int)
    df["weather_cat"] = df.weather_code.map(weather_group)
    df["log_distance"] = np.log1p(df.trip_distance)
    df["RatecodeID"] = df.RatecodeID.astype(int)
    return df


class Transformer:
    """Scaling and one-hot encoding fitted on the training set, then applied to any set."""
    STD_COLS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "duration_min"]
    CAT_COLS = {"weather_cat": "weather", "PU_Borough": "PU", "DO_Borough": "DO", "RatecodeID": "rate"}
    BASE = ["log_distance", "pickup_hour_of_day", "weekday", "is_weekend", "is_rain",
            "is_airport_trip", "is_holiday", "passenger_count", "passenger_count_missing",
            "PULocationID", "DOLocationID", "VendorID", "precipitation", "snowfall"]

    def fit(self, train):
        self.mean_ = train[self.STD_COLS].mean()
        self.std_ = train[self.STD_COLS].std()
        dummies = pd.get_dummies(train[list(self.CAT_COLS)].astype(str),
                                 prefix=list(self.CAT_COLS.values()), dtype=np.int8)
        self.dummy_cols_ = list(dummies.columns)
        self.features_ = self.BASE + [c + "_std" for c in self.STD_COLS] + self.dummy_cols_
        return self

    def transform(self, df):
        out = df[self.BASE].copy()
        for c in self.STD_COLS:
            out[c + "_std"] = (df[c] - self.mean_[c]) / self.std_[c]
        dummies = pd.get_dummies(df[list(self.CAT_COLS)].astype(str),
                                 prefix=list(self.CAT_COLS.values()), dtype=np.int8)
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0)  # unseen categories -> all zeros
        return pd.concat([out, dummies], axis=1)[self.features_].astype(np.float32)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


# Columns shown to an LLM for direct fare prediction (no fare or bill columns)
LLM_COLS = ["sample_id", "tpep_pickup_datetime", "tpep_dropoff_datetime", "duration_min",
            "PU_Borough", "PU_Zone", "DO_Borough", "DO_Zone", "trip_distance",
            "passenger_count", "RatecodeID", "weather_cat", "temperature_2m", "is_holiday"]


def llm_sample(test_clean, n=30, seed=7):
    """A fixed random sample of the cleaned test set used for direct LLM prediction."""
    s = test_clean.sample(n=n, random_state=seed).copy()
    s.insert(0, "sample_id", np.arange(1, n + 1))
    s["duration_min"] = s.duration_min.round(1)
    return s
