# Dataset awareness: Claude, prompt 1 (describe the dataset)

LLM: Claude, in a Claude Code session (TODO (team): add the version you report in the README).

## Prompt

Describe the NYC TLC yellow taxi trip records for November 2025 (`yellow_tripdata_2025-11.parquet`):
what each row is, the columns, typical values, and any known data quality problems.

## Response

Each row is one yellow taxi trip reported to the NYC Taxi and Limousine Commission by a technology provider
(`VendorID`). The file is published monthly as Parquet, about 3 to 4 million trips for a month in 2025.

* **Time and place**: `tpep_pickup_datetime` and `tpep_dropoff_datetime` (local time, no time zone);
  `PULocationID` and `DOLocationID` are TLC taxi zone IDs 1 to 265, not coordinates (coordinates stopped
  being published in 2016). Zones 264 and 265 mean unknown or outside NYC.
* **Trip**: `passenger_count` (entered by the driver), `trip_distance` in miles from the meter,
  `RatecodeID` (1 standard, 2 JFK flat fare, 3 Newark, 4 Nassau/Westchester, 5 negotiated, 6 group ride,
  99 unknown), `store_and_fwd_flag` (Y if the record was stored in the vehicle before sending).
* **Payment**: `payment_type` (1 credit card, 2 cash, 3 no charge, 4 dispute, 5 unknown, 6 voided; 0 appears
  for records without full payment data, such as some app or flex-fare trips).
* **Money** (USD): `fare_amount` (time and distance meter fare), `extra` (rush hour and overnight
  surcharges), `mta_tax` ($0.50), `improvement_surcharge` ($1.00), `tip_amount` (only recorded for card
  payments, so cash tips show as 0), `tolls_amount`, `congestion_surcharge` ($2.50 for trips in Manhattan
  south of 96th Street), `Airport_fee` ($1.75 for LaGuardia and JFK pickups), `cbd_congestion_fee`
  ($0.75, the congestion pricing fee started in January 2025), and `total_amount` (the sum, without cash
  tips).
* **Typical values**: a median trip of about 1.5 to 2 miles and 12 to 15 minutes, a median fare of about
  $13 to $15, most trips starting and ending in Manhattan, airport trips forming the long tail.
* **Known data quality problems**: negative or zero fares (refunds, voids and disputes), zero distances,
  dropoffs before pickups, very long trips where the meter was left running, a few pickup dates outside the
  month, `passenger_count` of 0, and a block of records where `passenger_count`, `RatecodeID`,
  `store_and_fwd_flag`, `congestion_surcharge` and `Airport_fee` are all missing together.

Note: this description comes from the TLC data dictionary and the general structure of these files. Claude
has not seen this specific month's file, so it cannot give exact counts for it. Prompt 2 tests that.
