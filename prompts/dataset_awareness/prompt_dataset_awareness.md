# Section 4 — Dataset-Awareness Check Prompt (5 Masked Real Rows)

**Goal (PDF Section 4 — Verification, 20% of grade):**
Test whether **Claude (Sonnet-5.5 / Opus-5.5)** and **GPT (GPT-6 chat / 6.2-sol)** actually memorized our November 2025 NYC TLC taxi dataset, or whether they merely know general TLC schema & fare rules.

- Save Claude's verbatim reply in `prompts/dataset_awareness/claude_01.md` and its 5-row CSV in `results/dataset_awareness/claude_guesses_5.csv`.
- Save GPT's verbatim reply in `prompts/dataset_awareness/gpt_01.md` and its 5-row CSV in `results/dataset_awareness/gpt_guesses_5.csv`.
- Run `python scripts/score_llm_results.py` to compute exact matches out of 15 and per-column MAE (`fare_amount`, `tip_amount`, `total_amount`).

---

## Prompt to Copy & Paste (run in a FRESH chat with NO prior project files)

```text
We are running a dataset-awareness and memorization check for our university data analytics project. Please answer honestly without browsing the web or running external code.

Part A — Dataset Description:
1. Describe the NYC TLC Yellow Taxi Trip Records dataset for November 2025 (`yellow_tripdata_2025-11.parquet`): what columns does it contain, what do the `RatecodeID` values mean, and what common data-quality quirks appear in 2025 TLC yellow taxi files?
2. Did your training data include the exact November 2025 TLC yellow taxi trip records?

Part B — Masked Row Completion (5 real rows from `yellow_tripdata_2025-11.parquet`):
Below are 5 real trips where `fare_amount`, `tip_amount`, and `total_amount` have been replaced with `[MASKED]`. Please provide your best estimate for all 15 masked values, and state whether you are estimating from NYC fare/tipping rules or recalling the exact record.

Output your guesses at the end as a clean CSV block with exact headers:
`trip_id,fare_amount,tip_amount,total_amount`

=== MASKED ROWS ===
[PASTE CONTENTS OF results/dataset_awareness/masked_rows_5.csv]
```
