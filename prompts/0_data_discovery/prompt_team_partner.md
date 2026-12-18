# Stage 1 — Data Integration (Partner-Style Prompt)

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/0_data_discovery/claude_01.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/0_data_discovery/gpt_01.md`

> Send the exact prompt below to **both** LLMs independently (before showing either LLM the other's answer).

---

## Prompt to Copy & Paste

We want to predict NYC taxi fares. Which public sources would you combine, and for the TLC yellow trip file, describe the columns, types, expected nulls and distributions." Do not attach the data.
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Both LLMs proposed the TLC trip file, the zone lookup, Open-Meteo weather and federal holidays (GPT's table matches our four sources exactly; Claude also listed traffic, routing, flight and event data). Claude said its column description came from memory and must be checked. We profiled the actual file against both descriptions. They were right that out-of-month timestamps exist (Claude named 2008; we found 24 such rows, one from 2008). They were also right that five columns are null on the same rows, that RatecodeID 99 is a category and not a database null, and that cbd_congestion_fee is present in this file. They were wrong on magnitudes. Claude put the five-column nulls at 3–5% and blamed one vendor, but we found 1,014,740 rows (24.27%), all with payment_type = 0 (Flex Fare). Claude expected 0.3–0.5% negative or zero fares and 92–95% standard rate codes. We found 397,555 fares ≤ 0 (9.5%) and about 76% standard-rate trips. It also expected "a few thousand" impossible distances, and we found 223 trips over 100 miles. GPT called cbd_congestion_fee "mostly zero", but it is $0.75 on 3,014,904 trips (72%), with −$0.75 on 32,144 reversals.
- **What we changed based on our own judgment:** We kept four sources and did not add traffic, routing, flight or event data. Those mainly help estimate a trip before it starts, our scope is a recorded trip, and GPT noted traffic resolution must be evaluated before use. We used one Central Park weather station because TLC publishes zone IDs, not coordinates. The zone lookup we used has four columns and no coordinates, so Claude's straight-line-distance idea would need the shapefile, which we did not use. We treated the Flex Fare block as one missingness pattern with a known cause, not as vendor noise, and carried it forward as a single passenger_count_missing flag. We treated every figure from either LLM as unverified until we had profiled the file.
