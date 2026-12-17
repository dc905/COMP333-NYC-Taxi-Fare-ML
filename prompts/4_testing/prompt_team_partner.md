# Stage 4 — Testing & Verification (Partner-Style Prompt)

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/4_testing/claude_01.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/4_testing/gpt_01.md`

---

## Prompt to Copy & Paste

```text
We are building Stage 4 (Testing & Verification — 20% of our COMP 333 final grade) for our NYC Yellow Taxi fare regression model (November 2025, 728,475 held-out test trips, metric = RMSE in USD).

We don't want to stop at a single overall Test RMSE / MAE / R² number. Here is the verification suite we have designed and coded:
1. Programmatic leakage audit: assert zero overlap of `trip_id` across train_sub/val/test, zero post-trip bill columns in `X`, and verify the fitted `StandardScaler` mean equals the `train_sub` mean rather than the full-month mean.
2. Overfitting & sanity checks: compare train vs. val vs. test RMSE; verify 0 NaNs, 0 infs, 0 negative fare predictions; check share of test trips predicted within ±$1, ±$2, and ±$5.
3. Segment-level error diagnostics: compute RMSE, MAE, R², mean actual vs. mean predicted across:
   - `RatecodeID` (1 Standard, 2 JFK flat, 3 Newark, 4 Nassau/Westchester, 5 Negotiated, 6 Group, 99 Unknown)
   - Airport vs. Non-Airport trips
   - Distance bands (`0-1`, `1-2`, `2-5`, `5-10`, `10-20`, `20-100` mi)
   - Pickup Borough
   - Complete TLC records vs. the incomplete `payment_type = 0` block (24.27% pre-cleaning; 17.09% / 124,530 rows in the cleaned test set)
4. Temporal generalization test: retrain the winning model family chronologically on Nov 1–20 (val Nov 21–23) and evaluate on Nov 24–30 (Thanksgiving week) to measure performance drift on future dates vs. a random split.

Our questions for you as a post-experiment verification partner:
1. Why can a model have a low MAE (~$1.20) while RMSE is ~3x larger (~$4.00) on NYC taxi data, and which specific segments would you predict drive most of the squared error?
2. On the chronological Thanksgiving-week holdout (Nov 24–30), what domain factors (holiday travel mix, higher airport share, traffic speed changes, colder weather) could cause RMSE to shift compared to a random 80/20 split?
3. What additional verification check would an adversarial grader or production ML engineer run that is NOT yet on our list above?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Executed all 4 verification pillars automatically in `scripts/run_modeling_and_verification.py`, logged every exact figure in `results/metrics.json:verification`, and visualized segment errors, residuals, and temporal drift in `results/figures/05_verification_segments.png` and `06_verification_residuals_temporal.png`.
