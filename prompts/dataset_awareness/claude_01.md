## Part A: Dataset description

`yellow_tripdata_2025-11.parquet` is the NYC Taxi and Limousine Commission's monthly file of yellow cab trips, one row per trip. This is from memory, so check it against the official data dictionary.

| Group             | Columns                                                                                                                  |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Provider and time | `VendorID`, `tpep_pickup_datetime`, `tpep_dropoff_datetime`                                                              |
| Trip              | `passenger_count`, `trip_distance`, `RatecodeID`, `store_and_fwd_flag`, `PULocationID`, `DOLocationID`                   |
| Payment           | `payment_type`, `fare_amount`, `extra`, `mta_tax`, `tip_amount`, `tolls_amount`, `improvement_surcharge`, `total_amount` |
| Surcharges        | `congestion_surcharge`, `Airport_fee`, `cbd_congestion_fee` (new in 2025)                                                |

**`RatecodeID` values:** 1 = standard, 2 = JFK, 3 = Newark, 4 = Nassau or Westchester, 5 = negotiated fare, 6 = group ride, 99 = null or unknown.



**Common quirks in 2025 files:**

- A large block of rows with `payment_type = 0` (Flex Fare), where `passenger_count`, `RatecodeID`, `store_and_fwd_flag` and some surcharge fields are null
- Negative fares and totals, often reversals or disputes
- Zero or implausibly large distances, zero durations, and dropoffs that don't follow pickups sensibly
- A few timestamps outside the file's month
- Passenger counts of 0, and `RatecodeID` 99
- Cash tips not recorded, so `tip_amount` is usually 0 for cash trips
- Vendor differences in how surcharges are itemized in `extra`
- Inconsistent column capitalization (`Airport_fee`)

**Was this exact file in my training data?** I don't know. My reliable knowledge runs to about June 2026, so the file could have been public early enough to be included, but I can't inspect my training data. I don't recall any of these five rows.

## Part B: Masked rows

**All 15 values are estimates, not recall.** I used approximate metered fares based on distance and duration, then added:

- $0.50 MTA tax and $1.00 improvement surcharge
- $2.50 congestion surcharge
- $0.75 CBD fee for trips touching Manhattan below 60th Street (all but trip 953411)
- $1.00 overnight or $2.50 weekday rush-hour extra where applicable
- A 20% card tip on the pre-tip total

The metered fare is the least certain part, because time spent in slow traffic isn't observable. Any error there carries into the tip and total.
````csv
trip_id,fare_amount,tip_amount,total_amount
83,19.80,5.11,30.66
2216616,14.20,3.99,23.94
1233373,26.80,6.31,37.86
2730556,37.30,8.91,53.46
953411,7.90,2.38,14.28
````
