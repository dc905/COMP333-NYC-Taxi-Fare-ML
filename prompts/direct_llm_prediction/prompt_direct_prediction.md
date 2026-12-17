# Section 3 — Direct LLM Prediction Prompt (Frozen 30 Held-Out Trips)

**Rules (PDF Section 3 & Academic Honesty):**
- Give **both** LLMs the exact same two tables:
  1. `results/direct_llm_prediction/train_context_50_with_target.csv` (50 real training trips **with** `fare_amount`)
  2. `results/direct_llm_prediction/test_trips_30_features.csv` (30 frozen held-out test trips **without** `fare_amount`)
- **NEVER** show either LLM `test_trips_30_ground_truth.csv` before collecting their predictions!
- Save Claude's full response in `prompts/direct_llm_prediction/claude_01.md` and extract its CSV to `results/direct_llm_prediction/claude_predictions_30.csv`.
- Save GPT's full response in `prompts/direct_llm_prediction/gpt_01.md` and extract its CSV to `results/direct_llm_prediction/gpt_predictions_30.csv`.
- Then run `python scripts/score_llm_results.py` to compute exact RMSE / MAE / R² against our trained pipeline on the same 30 trips!

---

## Prompt to Copy & Paste (attach/paste both CSVs below)

```text
We are evaluating direct LLM prediction vs. our trained ML pipeline on NYC yellow taxi metered fares (`fare_amount` in USD, November 2025). Evaluation metric: RMSE in USD (lower is better).

Below are two tables:
1. TRAINING SAMPLE (50 real stratified training trips WITH `fare_amount` in USD covering all 6 TLC rate codes plus `VendorID`, distance, duration, zones, and weather) — analyze these rows first to calibrate your understanding of how `fare_amount` behaves across standard rates (RatecodeID=1), JFK flat fare (RatecodeID=2), Newark (RatecodeID=3), Nassau/Westchester (RatecodeID=4), negotiated fares (RatecodeID=5), and unknown/incomplete records (RatecodeID=99 / blank).
2. HELD-OUT TEST SAMPLE (30 trips WITHOUT `fare_amount`) — predict `fare_amount` (base metered fare only, excluding tips, tolls, and surcharges) for every single row.

Instructions:
- First, briefly summarize the patterns you observe in the 50 training rows (3–5 bullet points).
- Then, output a clean CSV block containing EXACTLY 30 rows with headers:
  `trip_id,predicted_fare_usd`
- Do not skip any `trip_id`, do not invent extra rows, and round predictions to 2 decimal places.

=== TABLE 1: TRAINING SAMPLE (50 ROWS WITH TARGET) ===
[PASTE CONTENTS OF results/direct_llm_prediction/train_context_50_with_target.csv]

=== TABLE 2: HELD-OUT TEST SAMPLE (30 ROWS TO PREDICT) ===
[PASTE CONTENTS OF results/direct_llm_prediction/test_trips_30_features.csv]
```
