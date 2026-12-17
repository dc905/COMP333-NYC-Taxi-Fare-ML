"""Leakage-free data integration, splitting, cleaning, and transformation pipeline
for COMP 333 NYC Yellow Taxi Fare Prediction (November 2025).

Design guarantees:
1. Split FIRST (train_sub / val / test) on integrated raw trips before fitting any
   imputer, scaler, or encoder.
2. Deterministic physical validity rules filter impossible trips identically across
   splits without leaking distributional statistics.
3. All post-trip bill columns and target-derived columns are strictly blocked from
   the model feature matrix via `assert_no_leakage`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Columns that are part of the final bill, known only after payment, or derived from target
LEAKAGE_COLUMNS: List[str] = [
    "fare_amount",
    "log_fare",
    "total_amount",
    "tip_amount",
    "tolls_amount",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
    "airport_fee",
    "cbd_congestion_fee",
    "payment_type",
]

# Non-feature metadata / raw datetime / raw string columns
NON_FEATURE_COLUMNS: List[str] = [
    "trip_id",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "pickup_hour",
    "pickup_date",
    "time",
    "holiday_date",
    "holiday_name",
    "source",
    "store_and_fwd_flag",
    "PU_Borough",
    "PU_Zone",
    "PU_service_zone",
    "DO_Borough",
    "DO_Zone",
    "DO_service_zone",
    "weather_cat",
    "speed_mph",
]

STD_COLS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "duration_min",
]

ONEHOT_SPEC: List[Tuple[str, str]] = [
    ("weather_cat", "weather"),
    ("PU_Borough", "PU"),
    ("DO_Borough", "DO"),
    ("RatecodeID", "rate"),
]


def map_wmo_weather_code(code: float) -> str:
    """Group WMO weather codes into compact human-readable categories (Phase 1 Table D6)."""
    if pd.isna(code):
        return "other"
    c = int(code)
    if c == 0:
        return "clear"
    if c <= 3:
        return "cloudy"
    if c in (45, 48):
        return "fog"
    if 51 <= c <= 57:
        return "drizzle"
    if 61 <= c <= 67 or 80 <= c <= 82:
        return "rain"
    if 71 <= c <= 77 or c in (85, 86):
        return "snow"
    if c >= 95:
        return "thunderstorm"
    return "other"


def load_and_integrate(data_dir: str | Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load all 4 data sources and execute the Phase 1 verified many-to-one left joins.

    Returns
    -------
    integrated_df : pd.DataFrame
        4,181,420 November 2025 yellow taxi trips joined with weather, holidays, and zones.
    stats : dict
        Row-count audit trail confirming zero row duplication across all joins.
    """
    data_path = Path(data_dir)
    trips_file = data_path / "yellow_tripdata_2025-11.parquet"
    zones_file = data_path / "taxi_zone_lookup.csv"
    weather_file = data_path / "weather_hourly.csv"
    holidays_file = data_path / "federal_holidays.csv"

    for fp in (trips_file, zones_file, weather_file, holidays_file):
        if not fp.exists():
            raise FileNotFoundError(f"Required dataset file missing: {fp}")

    trips = pd.read_parquet(trips_file)
    if "airport_fee" in trips.columns and "Airport_fee" not in trips.columns:
        trips = trips.rename(columns={"airport_fee": "Airport_fee"})

    raw_rows = len(trips)

    # Filter pickup timestamps strictly to November 2025 (removes 24 out-of-range rows)
    trips["tpep_pickup_datetime"] = pd.to_datetime(trips["tpep_pickup_datetime"])
    trips["tpep_dropoff_datetime"] = pd.to_datetime(trips["tpep_dropoff_datetime"])
    nov_mask = (trips["tpep_pickup_datetime"] >= "2025-11-01") & (
        trips["tpep_pickup_datetime"] < "2025-12-01"
    )
    trips = trips.loc[nov_mask].reset_index(drop=True)
    nov_rows = len(trips)

    # Add deterministic surrogate primary key (Phase 1 Section C.1)
    trips.insert(0, "trip_id", np.arange(nov_rows, dtype=np.int64))

    # Join keys
    trips["pickup_hour"] = trips["tpep_pickup_datetime"].dt.floor("h")
    trips["pickup_date"] = trips["tpep_pickup_datetime"].dt.normalize()

    # 1. Weather left join (720 unique hourly Central Park rows)
    weather = pd.read_csv(weather_file)
    weather["time"] = pd.to_datetime(weather["time"])
    assert weather["time"].is_unique, "Weather timestamps must be unique for many-to-one join"
    df = trips.merge(weather, left_on="pickup_hour", right_on="time", how="left")
    assert len(df) == nov_rows, "Weather join changed row count"

    # 2. Holidays left join (11 unique 2025 OPM dates)
    holidays = pd.read_csv(holidays_file)
    holidays["holiday_date"] = pd.to_datetime(holidays["holiday_date"])
    assert holidays["holiday_date"].is_unique, "Holiday dates must be unique"
    df = df.merge(
        holidays[["holiday_date", "holiday_name"]],
        left_on="pickup_date",
        right_on="holiday_date",
        how="left",
    )
    df["is_holiday"] = df["holiday_name"].notna().astype(np.int8)
    assert len(df) == nov_rows, "Holiday join changed row count"

    # 3 & 4. Taxi zone lookup left joins (pickup and dropoff)
    zones = pd.read_csv(zones_file)
    assert zones["LocationID"].is_unique, "LocationID must be unique"
    pu_zones = zones.rename(
        columns={
            "LocationID": "PULocationID",
            "Borough": "PU_Borough",
            "Zone": "PU_Zone",
            "service_zone": "PU_service_zone",
        }
    )
    do_zones = zones.rename(
        columns={
            "LocationID": "DOLocationID",
            "Borough": "DO_Borough",
            "Zone": "DO_Zone",
            "service_zone": "DO_service_zone",
        }
    )
    df = df.merge(pu_zones, on="PULocationID", how="left")
    df = df.merge(do_zones, on="DOLocationID", how="left")
    assert len(df) == nov_rows, "Zone joins changed row count"

    stats = {
        "raw_rows": int(raw_rows),
        "out_of_month_removed": int(raw_rows - nov_rows),
        "integrated_rows": int(nov_rows),
        "integrated_columns": int(df.shape[1]),
        "weather_rows": int(len(weather)),
        "holiday_rows": int(len(holidays)),
        "zone_rows": int(len(zones)),
    }
    return df, stats


def split_trips(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_frac_of_train: float = 0.10,
    seed_test: int = 42,
    seed_val: int = 43,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split integrated raw trips into 72% train_sub / 8% val / 20% test BEFORE cleaning/fitting."""
    train_full, test_df = train_test_split(df, test_size=test_size, random_state=seed_test)
    train_sub, val_df = train_test_split(
        train_full, test_size=val_frac_of_train, random_state=seed_val
    )

    # Leakage guard: verify strict trip_id disjointness
    s_tr = set(train_sub["trip_id"].to_numpy())
    s_va = set(val_df["trip_id"].to_numpy())
    s_te = set(test_df["trip_id"].to_numpy())
    assert s_tr.isdisjoint(s_va), "Leakage: train_sub and val share trip_id"
    assert s_tr.isdisjoint(s_te), "Leakage: train_sub and test share trip_id"
    assert s_va.isdisjoint(s_te), "Leakage: val and test share trip_id"

    return (
        train_sub.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def temporal_split_trips(
    df: pd.DataFrame,
    cutoff: str = "2025-11-24",
    val_cutoff: str = "2025-11-21",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split for generalization verification:
    train: Nov 1–20, val: Nov 21–23, test: Nov 24–30 (Thanksgiving week).
    """
    dt = df["tpep_pickup_datetime"]
    train_sub = df.loc[dt < val_cutoff].reset_index(drop=True)
    val_df = df.loc[(dt >= val_cutoff) & (dt < cutoff)].reset_index(drop=True)
    test_df = df.loc[dt >= cutoff].reset_index(drop=True)
    return train_sub, val_df, test_df


def filter_valid_trips(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply deterministic physical validity rules from Phase 1 Section D.2.

    No statistical parameters are learned here, so applying identically to
    train_sub, val, and test introduces zero data leakage.
    """
    out = df.copy()
    duration_min = (
        out["tpep_dropoff_datetime"] - out["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    out["duration_min"] = duration_min.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        speed_mph = np.where(duration_min > 0, out["trip_distance"] / (duration_min / 60.0), np.inf)
    out["speed_mph"] = speed_mph.astype(np.float32)

    m_fare = out["fare_amount"] <= 0
    m_dist_lo = out["trip_distance"] <= 0
    m_dist_hi = out["trip_distance"] > 100
    m_dur_lo = out["duration_min"] <= 0
    m_dur_hi = out["duration_min"] > 180
    m_speed = out["speed_mph"] > 80

    invalid = m_fare | m_dist_lo | m_dist_hi | m_dur_lo | m_dur_hi | m_speed
    kept = out.loc[~invalid].reset_index(drop=True)

    stats = {
        "rows_in": int(len(out)),
        "rows_out": int(len(kept)),
        "rows_removed": int(invalid.sum()),
        "pct_removed": round(float(invalid.mean() * 100.0), 4),
        "fare_le_0": int(m_fare.sum()),
        "dist_le_0": int(m_dist_lo.sum()),
        "dist_gt_100": int(m_dist_hi.sum()),
        "dur_le_0": int(m_dur_lo.sum()),
        "dur_gt_180": int(m_dur_hi.sum()),
        "speed_gt_80": int(m_speed.sum()),
    }
    return kept, stats


def assert_no_leakage(feature_columns: List[str]) -> None:
    """Hard assertion guaranteeing no post-trip bill or target column enters X."""
    bad = set(feature_columns).intersection(set(LEAKAGE_COLUMNS))
    if bad:
        raise ValueError(f"DATA LEAKAGE DETECTED in feature columns: {sorted(bad)}")
    bad_meta = set(feature_columns).intersection(set(NON_FEATURE_COLUMNS))
    if bad_meta:
        raise ValueError(f"Non-feature metadata columns present in X: {sorted(bad_meta)}")


@dataclass
class TaxiPreprocessor:
    """Leakage-free imputer, feature engineer, scaler, and one-hot encoder.

    All distributional statistics (median passenger count, mode flag, MinMax bounds,
    StandardScaler mean/std, one-hot categories) are fitted exclusively on `train_sub`.
    """

    passenger_median_: float = 1.0
    store_and_fwd_mode_: str = "N"
    minmax_scaler_: MinMaxScaler = field(default_factory=MinMaxScaler)
    std_scaler_: StandardScaler = field(default_factory=StandardScaler)
    onehot_categories_: Dict[str, List[str]] = field(default_factory=dict)
    feature_columns_: List[str] = field(default_factory=list)
    fitted_: bool = False

    def _clean_and_engineer_deterministic(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply imputations (using fitted train stats) and deterministic feature engineering."""
        d = df.copy()

        # Duration (compute if not already present from filter_valid_trips)
        if "duration_min" not in d.columns:
            d["duration_min"] = (
                (d["tpep_dropoff_datetime"] - d["tpep_pickup_datetime"]).dt.total_seconds()
                / 60.0
            ).astype(np.float32)

        # D.1 Null handling (using statistics fitted ONLY on train_sub)
        d["passenger_count_missing"] = d["passenger_count"].isna().astype(np.int8)
        d["passenger_count"] = d["passenger_count"].fillna(self.passenger_median_)
        invalid_pax = (d["passenger_count"] <= 0) | (d["passenger_count"] > 6)
        d.loc[invalid_pax, "passenger_count"] = self.passenger_median_
        d["passenger_count"] = d["passenger_count"].astype(np.float32)

        d["RatecodeID"] = d["RatecodeID"].fillna(99).astype(np.int16)
        d["store_and_fwd_flag"] = d["store_and_fwd_flag"].fillna(self.store_and_fwd_mode_)
        d["store_and_fwd_Y"] = (d["store_and_fwd_flag"] == "Y").astype(np.int8)

        # Hidden nulls in zones (264/265: "N/A", "Unknown", or NaN)
        for side in ("PU", "DO"):
            for col in (f"{side}_Borough", f"{side}_Zone", f"{side}_service_zone"):
                if col in d.columns:
                    d[col] = d[col].fillna("Unknown").replace({"N/A": "Unknown", "": "Unknown"})

        # D.3 Deterministic feature engineering
        d["pickup_hour_of_day"] = d["tpep_pickup_datetime"].dt.hour.astype(np.int8)
        d["pickup_hour_sin"] = np.sin(2.0 * np.pi * d["pickup_hour_of_day"] / 24.0).astype(
            np.float32
        )
        d["pickup_hour_cos"] = np.cos(2.0 * np.pi * d["pickup_hour_of_day"] / 24.0).astype(
            np.float32
        )
        d["weekday"] = d["tpep_pickup_datetime"].dt.dayofweek.astype(np.int8)
        d["is_weekend"] = (d["weekday"] >= 5).astype(np.int8)
        d["is_rush_hour"] = (
            (d["weekday"] < 5) & (d["pickup_hour_of_day"].isin([7, 8, 9, 16, 17, 18, 19]))
        ).astype(np.int8)
        d["is_overnight"] = (
            (d["pickup_hour_of_day"] >= 22) | (d["pickup_hour_of_day"] <= 5)
        ).astype(np.int8)

        d["is_rain"] = (d["precipitation"].fillna(0) > 0).astype(np.int8)
        # Note: includes both "Airports" (JFK, LGA) and "EWR" (Newark) per Phase 1 Report Table D6
        d["is_airport_trip"] = (
            d["PU_service_zone"].isin(["Airports", "EWR"])
            | d["DO_service_zone"].isin(["Airports", "EWR"])
        ).astype(np.int8)
        d["same_borough"] = (d["PU_Borough"] == d["DO_Borough"]).astype(np.int8)

        # Group WMO weather codes
        unique_codes = d["weather_code"].dropna().unique()
        code_map = {c: map_wmo_weather_code(c) for c in unique_codes}
        d["weather_cat"] = d["weather_code"].map(code_map).fillna("other")

        # Log transform of distance (safe for positive distances)
        d["log_distance"] = np.log1p(np.clip(d["trip_distance"].astype(np.float32), 0.0, None))
        d["log_duration"] = np.log1p(np.clip(d["duration_min"].astype(np.float32), 0.0, None))

        return d

    def fit(self, train_valid_df: pd.DataFrame) -> "TaxiPreprocessor":
        """Fit imputer stats, scalers, and one-hot categories on training split ONLY."""
        pax_med = float(train_valid_df["passenger_count"].dropna().median())
        self.passenger_median_ = pax_med if np.isfinite(pax_med) and 1 <= pax_med <= 6 else 1.0

        mode_series = train_valid_df["store_and_fwd_flag"].dropna().mode()
        self.store_and_fwd_mode_ = str(mode_series.iloc[0]) if len(mode_series) else "N"

        d = self._clean_and_engineer_deterministic(train_valid_df)

        # Fit scalers on train_sub only
        self.minmax_scaler_ = MinMaxScaler()
        self.minmax_scaler_.fit(d[["trip_distance"]].astype(np.float64))

        self.std_scaler_ = StandardScaler()
        self.std_scaler_.fit(d[STD_COLS].astype(np.float64))

        # Record exact sorted category lists from train_sub
        self.onehot_categories_ = {}
        for col, _ in ONEHOT_SPEC:
            cats = sorted(d[col].astype(str).unique().tolist())
            self.onehot_categories_[col] = cats

        self.fitted_ = True
        # Determine exact output feature list
        X_sample = self.transform(train_valid_df.iloc[:10])
        self.feature_columns_ = list(X_sample.columns)
        assert_no_leakage(self.feature_columns_)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using ONLY parameters fitted on train_sub."""
        if not self.fitted_:
            raise RuntimeError("TaxiPreprocessor must be fitted on training data before transform().")

        d = self._clean_and_engineer_deterministic(df)

        # Apply fitted MinMaxScaler & StandardScaler
        d["trip_distance_minmax"] = (
            self.minmax_scaler_.transform(d[["trip_distance"]].astype(np.float64))
            .ravel()
            .astype(np.float32)
        )
        std_vals = self.std_scaler_.transform(d[STD_COLS].astype(np.float64)).astype(np.float32)
        for i, col in enumerate(STD_COLS):
            d[f"{col}_std"] = std_vals[:, i]

        # Aligned one-hot encoding using train_sub categories only
        oh_frames = []
        for col, prefix in ONEHOT_SPEC:
            cats = self.onehot_categories_[col]
            cat_series = pd.Categorical(d[col].astype(str), categories=cats)
            dummies = pd.get_dummies(cat_series, prefix=prefix, dtype=np.int8)
            oh_frames.append(dummies)

        # Select strictly clean numeric features (no leakage, no metadata)
        base_numeric = [
            "VendorID",
            "passenger_count",
            "passenger_count_missing",
            "trip_distance",
            "log_distance",
            "trip_distance_minmax",
            "duration_min",
            "log_duration",
            "duration_min_std",
            "RatecodeID",
            "PULocationID",
            "DOLocationID",
            "store_and_fwd_Y",
            "pickup_hour_of_day",
            "pickup_hour_sin",
            "pickup_hour_cos",
            "weekday",
            "is_weekend",
            "is_rush_hour",
            "is_overnight",
            "is_holiday",
            "is_rain",
            "is_airport_trip",
            "same_borough",
            "temperature_2m",
            "temperature_2m_std",
            "relative_humidity_2m",
            "relative_humidity_2m_std",
            "wind_speed_10m",
            "wind_speed_10m_std",
            "precipitation",
            "rain",
            "snowfall",
            "weather_code",
        ]

        X = pd.concat([d[base_numeric].reset_index(drop=True)] + [f.reset_index(drop=True) for f in oh_frames], axis=1)
        # Cast float64 columns to float32 for RAM efficiency across 3.6M rows
        for c in X.columns:
            if X[c].dtype == np.float64:
                X[c] = X[c].astype(np.float32)
            elif X[c].dtype == np.int64:
                X[c] = X[c].astype(np.int32)

        assert_no_leakage(list(X.columns))
        return X

    def get_fitted_params_summary(self) -> Dict[str, object]:
        """Return JSON-serializable summary of learned preprocessing parameters."""
        return {
            "passenger_median": self.passenger_median_,
            "store_and_fwd_mode": self.store_and_fwd_mode_,
            "trip_distance_minmax": {
                "min": float(self.minmax_scaler_.data_min_[0]),
                "max": float(self.minmax_scaler_.data_max_[0]),
            },
            "standard_scaler": {
                col: {
                    "mean": round(float(self.std_scaler_.mean_[i]), 4),
                    "std": round(float(self.std_scaler_.scale_[i]), 4),
                }
                for i, col in enumerate(STD_COLS)
            },
            "onehot_categories": self.onehot_categories_,
            "n_features": len(self.feature_columns_),
        }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE (primary course metric), MAE, and R² in USD."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    diff = y_p - y_t
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "n_rows": int(len(y_t)),
        "neg_predictions": int(np.sum(y_p < 0)),
    }
