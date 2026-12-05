# Data integration: Claude, prompt 1

LLM: Claude, in a Claude Code session (asked on 2026-12-05, after the team chose Claude as the only LLM).
Note: Claude had already read the Phase 1 notebook in this session, so this answer is not fully independent
of what the team built.

## Prompt

We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and scikit-learn.

How should we join the trips with the weather, holiday and zone tables? Which keys, which join type, and how do
we check that no trip was lost or duplicated?

## Response

* **Weather**: floor `tpep_pickup_datetime` to the hour and join on the hourly weather timestamp. Use the
  same time zone on both sides (TLC times are local New York time, so request Open-Meteo with
  `timezone=America/New_York`). Drop duplicate hours first: the end of daylight saving time (November 2)
  repeats one local hour.
* **Holidays**: take the date part of the pickup time and join on the holiday date, then turn the match into a
  0/1 `is_holiday` flag.
* **Zones**: join the zone lookup twice, once on `PULocationID` and once on `DOLocationID`, with `PU_` and
  `DO_` prefixes so the borough and zone names do not collide.
* **Join type**: left joins from the trips table, so every trip is kept even without a match.
* **Checks**: before joining, check that every lookup key is unique (720 distinct hours, 11 dates, 265 zone
  IDs). After joining, assert that the row count is unchanged; a larger count means a duplicated key. Then count
  trips with no weather match (expected 0) and filter the trips to November 2025 first, since a few pickups in
  the file fall outside the month.
* Add a surrogate key (`trip_id`), because no combination of columns identifies a trip uniquely.
