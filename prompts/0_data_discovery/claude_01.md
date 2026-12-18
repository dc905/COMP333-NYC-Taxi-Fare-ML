I'm working from the published TLC data dictionary and my memory of the files, not from the data. The nulls and distribution figures are typical of recent years (2023 to 2025). Check them by profiling a month of data before you rely on them.

## Sources to combine

| Source | What it adds |
|---|---|
| **TLC trip records** (Yellow, plus FHV/HVFHV for demand context) | Target and core features. Monthly Parquet files, about 3 to 3.5M yellow trips a month now. |
| **TLC taxi zone lookup and shapefile** | Maps the 265 location IDs to borough, zone, service zone and centroid lat/lon. Gives you straight-line distance between pickup and dropoff. |
| **TLC rate card and fare-change history** | Fares are metered by rule (flat JFK fare, per-distance and per-minute rates, surcharges). Use the effective dates to handle regime changes, e.g. the 2025 congestion-pricing fee. |
| **NOAA GHCN-Daily / hourly (Central Park station)** or Open-Meteo | Rain, snow, temperature. These affect speed and demand. |
| **NYC DOT real-time traffic speeds** (NYC Open Data) | Expected congestion by road and time. |
| **OpenStreetMap + OSRM/Valhalla** | Road-network distance and duration per zone pair, as a proxy for `trip_distance`, which isn't known at request time. |
| **Holidays, NYC DOE school calendar, NYC permitted events** | Parades, marathons and UN week change traffic and demand. |
| **Airport flight schedules (BTS, FlightAware)** | Arrival waves at JFK and LGA drive airport trips. |
| **Gas prices (EIA), Census ACS/LEHD** | Slow-moving context. These matter less for the fare itself. |

If you predict at request time, you can't use the trip's actual distance, duration, tip or total. See the leakage note at the end.

## Yellow trip file: columns

Parquet is the native format. Types have drifted between years, so cast explicitly. Null rates are approximate.

| Column | Type | Expected nulls | Distribution and notes |
|---|---|---|---|
| `VendorID` | int | ~0% | 1 = Creative Mobile, 2 = VeriFone, and the latest files add 6 (Myle) and 7. Vendor 2 is the majority. |
| `tpep_pickup_datetime` | timestamp | 0% | Stray dates outside the file's month (e.g. 2002, 2008, 2098), usually under 0.01%. |
| `tpep_dropoff_datetime` | timestamp | 0% | Some dropoffs are before pickup. Durations of zero or over 24h occur. |
| `passenger_count` | int, but float64 in many files | ~3–5% (Vendor 2-heavy months) | 1 is about 70–75%, 2 about 14%, then 3 to 6 in small shares. 0 is about 1–3% and is a driver-entered placeholder. Values up to 9 appear. |
| `trip_distance` | double (miles) | 0% | Right-skewed. Median is about 1.7–1.9 and mean about 3–4. The 99th percentile is roughly 18–20 (airport runs). About 1–2% are zero, and a few thousand are impossible (hundreds to 100k+ miles). |
| `RatecodeID` | int (float in some files) | ~3–5%, co-null with passenger_count | 1 standard is about 92–95%. 2 JFK is about 2–3%. 3 Newark, 4 Nassau/Westchester, 5 negotiated and 6 group are small. 99 is unknown/invalid. |
| `store_and_fwd_flag` | string (Y/N) | ~3–5%, co-null | N is about 99%. Y is under 1%. |
| `PULocationID` | int | 0% | Range 1–265. Heavily concentrated: Midtown, Upper East and West Side, JFK and LGA. 264 and 265 are unknown/outside NYC. |
| `DOLocationID` | int | 0% | Same range, and more spread across boroughs than pickups. |
| `payment_type` | int | 0% | 1 credit is about 78–82%, 2 cash about 14–18%. 0 (flex fare), 3 no charge, 4 dispute, 5 unknown and 6 voided are about 1–2% combined. |
| `fare_amount` | double ($) | 0% | Right-skewed. Median is about $10–12, mean about $17–19, and a cluster sits at the flat JFK fare ($70). About 0.3–0.5% are negative (refunds/disputes) and a few are zero. Extreme positive outliers reach thousands of dollars. |
| `extra` | double | 0% | Mostly 0, with 0.50 (overnight) or 1.00 (weekday rush). Other values are rare and often errors. |
| `mta_tax` | double | 0% | 0.50 for about 99%. Some are 0 or negative. |
| `tip_amount` | double | 0% | Only credit-card tips are recorded, so cash trips show 0. About 25–35% of all trips are 0. For card trips the median is roughly 18–22% of fare, with spikes at round amounts. |
| `tolls_amount` | double | 0% | 0 for about 93–95%. The nonzero values cluster at the standard toll amounts (about $6–7, and multiples). |
| `improvement_surcharge` | double | 0% | 1.00 for almost all trips. A few are 0 or negative. |
| `total_amount` | double | 0% | Sum of all charges, including tip for card trips. Strongly correlated with `fare_amount`, and negative on refunds. |
| `congestion_surcharge` | double | ~3–5%, co-null | 2.50 for Manhattan-involving trips, 0 otherwise. The 2025 rate may be higher, so check. |
| `airport_fee` | double | ~3–5%, co-null | 0 for most trips, and a flat fee when the pickup is at LGA or JFK. The column name has switched between `airport_fee` and `Airport_fee` across years. |
| `cbd_congestion_fee` | double | 0% in 2025+ files, **absent before Jan 2025** | New fee for trips entering the Manhattan congestion zone below 60th St. 0 outside the zone. |

The ~3–5% nulls in `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge` and `airport_fee` usually fall on the same rows. They typically come from a vendor that doesn't populate those fields, so treat them as one missingness pattern rather than five separate ones.

## Data-quality rules to apply

- Drop or flag rows with dropoff at or before pickup, durations over about 3–4 hours, pickups outside the file's month, zero or negative fares, and distances over about 100 miles.
- Check the `RatecodeID` 2 flat-fare rows separately. They behave unlike metered trips.
- Expect month-to-month schema and type drift. Read the schema per file and cast to a common one.
- Expect fare and surcharge regime changes (e.g. fare increases and the 2025 CBD fee), so include a time or regime feature, or train only on a recent window.

## Leakage warning for fare prediction

If the prediction happens before the ride, `trip_distance`, the actual duration, `tip_amount`, `tolls_amount` and `total_amount` aren't available. Use zone pair, time, weather, traffic and routed-distance estimates instead. If you predict after the ride, `trip_distance` and duration are fine, and the problem is much closer to reproducing the meter formula. Don't use `total_amount` to predict `fare_amount` in either case.

If you want, I can write a profiling script you can run on one month of the Parquet file to confirm these figures.