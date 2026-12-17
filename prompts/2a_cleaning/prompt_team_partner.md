# Stage 2a — Data Cleaning (Partner-Style Prompt)

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/2a_cleaning/claude_01.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/2a_cleaning/gpt_01.md`

---

## Prompt to Copy & Paste

```text
We are continuing our COMP 333 NYC Yellow Taxi fare prediction pipeline (November 2025, target = `fare_amount` in USD, metric = RMSE). We want your critique of our Data Cleaning strategy before we lock it into our leakage-free pipeline.

What our EDA on the 4,181,420 integrated trips revealed:
1. Block missingness: Exactly 1,014,740 rows (24.27%) are missing 5 columns together (`passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge`, `Airport_fee`) — and 100% of those rows have `payment_type = 0` (not in the standard TLC dictionary). Their times, distances, zones, and `fare_amount` are intact.
   - Our plan: keep these trips, add a binary `passenger_count_missing` flag, impute `passenger_count` with the training-set median (1), set `RatecodeID = 99` (TLC code for Null/unknown), and `store_and_fwd_flag = "N"`.
2. Hidden nulls: 31,090 trips (0.74%) have zone IDs 264/265 stored as text `"N/A"`/`"Unknown"`; we relabel to `"Unknown"` and keep them.
3. Exact duplicates across all 20 TLC columns: 0 rows found.
4. Physical validity filters (removing 540,364 trips = 12.92%, leaving 3,641,056 valid trips):
   - Remove `fare_amount <= 0` (397,555 rows: refunds/voids/adjustments)
   - Remove `trip_distance <= 0` (109,420) or `> 100` miles (223)
   - Remove `duration_min <= 0` (62,120) or `> 180` min (1,735)
   - Remove `speed_mph > 80` (1,171 exclusive trips with `duration_min > 0`; 63,291 marginal when `duration_min <= 0` trips receive `inf` speed)
   - Correct `passenger_count == 0` or `> 6` (19,951) to the training median (1) without dropping the trip.
5. IQR check after rule-based cleaning flags 8.05% of fares (>$44.30) and 12.24% of distances (>7.74 mi), of which 73.4% and 62.4% respectively are valid airport trips (JFK/LGA/EWR). We plan to RETAIN all IQR outliers.

Our questions for you:
1. Why is keeping the `passenger_count_missing` flag important if those 1.01M `payment_type = 0` trips behave differently from standard metered trips (e.g., e-hail/Flex fares)? What risk does keeping them pose to RMSE?
2. Critique our validity thresholds (`fare > 0`, `distance <= 100`, `duration <= 180`, `speed <= 80`). Are there edge cases (e.g., $0.01 glitch fares, or very short trips with GPS clock rounding > 80 mph, or negotiated flat fares with 0.01 mi recorded) that could still distort RMSE?
3. When evaluating on the held-out test set, is it valid to apply the same deterministic validity filter to the test set, and why must imputation statistics (median, mode) still be fitted ONLY on the training split?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Both LLMs endorsed physical-validity rules over aggressive outlier removal but challenged our handling of the 1,014,740 block-missing trips. Claude corrected our premise: `payment_type = 0` is documented by the TLC as a Flex Fare (an upfront e-hail price), so these trips follow a different pricing process and are not just incomplete records. We checked missingness co-occurrence (`1,014,740` identical rows), confirmed `0` exact duplicates, confirmed `73.4%` of IQR fare outliers are airport trips, and tested RMSE by segment (`passenger_count_missing == 1` vs `0`) in `scripts/run_modeling_and_verification.py`: $2.98 for complete records against $6.75 for the `payment_type = 0` block.
- **What we changed based on our own judgment:** Split raw trips 72/8/20 FIRST before fitting `passenger_median` and `store_and_fwd_mode`, retained IQR outliers so airport fares are learned accurately, and kept all the block-missing trips with the `passenger_count_missing` flag (which turned out to be one of the top features by LightGBM gain, and #1 by validation permutation importance). We did not adopt Claude's suggested flex-by-distance interaction terms, because our final model is a Random Forest, which learns interactions itself. `congestion_surcharge` and `Airport_fee` are in our leakage list, so they are never imputed or used as features, which addresses Claude's warning about silently filling them with 0. We kept the 80 mph speed rule: of the 63,291 trips it flags, 62,120 have a non-positive duration and are already removed by the duration rule, so the speed rule alone removes only 1,171 trips (0.03%). The validity filter learns no parameters and is applied identically to all splits, but it includes `fare_amount <= 0`, a target-based rule that both LLMs cautioned about (GPT: do not filter test rows on the target; Claude: report the metric as RMSE on valid completed trips). We kept it, so our reported test RMSE covers valid completed trips only (12.92% of all trips were removed).
