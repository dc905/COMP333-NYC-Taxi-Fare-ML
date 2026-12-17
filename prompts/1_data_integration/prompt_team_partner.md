# Stage 1 — Data Integration (Partner-Style Prompt)

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/1_data_integration/claude_01.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/1_data_integration/gpt_01.md`

> Send the exact prompt below to **both** LLMs independently (before showing either LLM the other's answer).

---

## Prompt to Copy & Paste

```text
We are Team 10 working on a COMP 333 regression project predicting NYC yellow taxi metered fares (`fare_amount` in USD) for November 2025. We want your review as a technical partner on our Data Integration design — please challenge our assumptions rather than just agreeing.

What we have already verified in our data:
1. `yellow_tripdata_2025-11.parquet` (NYC TLC): 4,181,444 raw rows, 20 columns. We found 24 trips with pickup timestamps outside Nov 1–30, 2025 (including one from 2008), leaving 4,181,420 trips.
2. `taxi_zone_lookup.csv` (NYC TLC): 265 unique `LocationID` rows (`Borough`, `Zone`, `service_zone`).
3. `weather_hourly.csv` (Open-Meteo Central Park 40.7829, -73.9654): 720 unique hourly rows for Nov 1–30, 2025 in `America/New_York`.
4. `federal_holidays.csv` (U.S. OPM 2025): 11 unique dates (Nov 11 Veterans Day, Nov 27 Thanksgiving).

Key observations from our EDA:
- Even the composite key `(VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, PULocationID, DOLocationID)` repeats in 43,623 rows, so there is no natural primary key. We plan to assign a deterministic surrogate key `trip_id`.
- We plan 4 many-to-one left joins: weather on `floor(pickup_dt, 'h') == time`, holidays on `date(pickup_dt) == holiday_date`, and zone lookup twice (`PULocationID` and `DOLocationID`), asserting exact row-count preservation (4,181,420 rows before and after).

Our questions for you:
1. What subtle join bugs or data-integrity traps could slip past a simple row-count assertion? Specifically think about Daylight Saving Time on Sunday Nov 2, 2025 (`America/New_York` falls back 2:00 AM -> 1:00 AM), timezone-naive vs. timezone-aware timestamps, and unmatched zone IDs (264/265).
2. We approximate city-wide weather using a single Central Park station joined by pickup hour. How might that spatial/temporal coarseness affect fare prediction accuracy, and is there a quick diagnostic we should run to verify weather even carries signal?
3. What exact checks would you recommend to verify functional dependencies (e.g. `LocationID -> Borough, Zone, service_zone`, `pickup_hour -> pickup_date`) programmatically?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Both LLMs accepted the four many-to-one left joins but flagged that the weather file has 720 hourly rows, while a true New York November has 721 hours because of the daylight-saving change on Nov 2, so some hours may be mislabeled. We checked `weather["time"].is_unique`, `holidays["holiday_date"].is_unique` and `zones["LocationID"].is_unique`, confirmed the exact row count `4,181,420` before and after all joins in `notebooks/taxi_pipeline.py:load_and_integrate()`, confirmed 0 unmatched zone IDs, and confirmed the weather has one row per hour with no duplicates or nulls. Those checks cannot show whether the hour labels are shifted, and we did not run a separate timestamp comparison against a GMT download.
- **What we changed based on our own judgment:** Kept the single Central Park hourly weather join (TLC removed GPS coordinates in 2016, so zone-level weather is infeasible), counted `service_zone == "EWR"` (LocationID 1) alongside `"Airports"` (132/138), and kept the `airport_fee` -> `Airport_fee` rename as a safeguard against case differences between TLC schemas. We used the weather file as downloaded and did not shift any timestamps; the possible one-hour offset for the hours before the Nov 2 clock change is recorded as an untested limitation.
