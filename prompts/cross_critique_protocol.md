# Cross-Critique Protocol — Two-LLM Synergy (PDF Section 2)

The COMP 333 requirements state:
> *"Compare two LLMs: Report whether working with both helped you improve the result. For example, you can ask one LLM to critique the output of the other."*

After collecting independent Stage 1–4 responses from **Claude (Sonnet-5.5 / Opus-5.5)** and **GPT (GPT-6 chat / 6.2-sol)**, run the two cross-critique prompts below (recommended on **Stage 2b Transformation** and **Stage 3 Modeling**, where methodological trade-offs are sharpest).

---

## Cross-Critique A: Ask GPT to Critique Claude's Stage 2b/3 Recommendations
Save verbatim reply to `prompts/3_modeling/critique_gpt_on_claude.md`.

```text
We are comparing two LLMs as engineering partners on our NYC Yellow Taxi fare regression project (3.64M cleaned November 2025 trips, target = `fare_amount` in USD, primary metric = RMSE).

Below is the advice another LLM (Claude) gave us on feature/target transformation and model selection:
---
[PASTE CLAUDE'S STAGE 2b / STAGE 3 SUMMARY HERE]
---

Act as a critical peer reviewer:
1. Identify 2–3 concrete assumptions or blind spots in the recommendation above that could hurt held-out USD RMSE on our dataset.
2. Where do you agree with it, and where would you push back?
3. Propose one specific, falsifiable ablation experiment we can run on our validation set to settle the biggest disagreement.
```

---

## Cross-Critique B: Ask Claude to Critique GPT's Stage 2b/3 Recommendations
Save verbatim reply to `prompts/3_modeling/critique_claude_on_gpt.md`.

```text
We are comparing two LLMs as engineering partners on our NYC Yellow Taxi fare regression project (3.64M cleaned November 2025 trips, target = `fare_amount` in USD, primary metric = RMSE).

Below is the advice another LLM (GPT) gave us on feature/target transformation and model selection:
---
[PASTE GPT'S STAGE 2b / STAGE 3 SUMMARY HERE]
---

Act as a critical peer reviewer:
1. Identify 2–3 concrete assumptions or blind spots in the recommendation above that could hurt held-out USD RMSE on our dataset.
2. Where do you agree with it, and where would you push back?
3. Propose one specific, falsifiable ablation experiment we can run on our validation set to settle the biggest disagreement.
```
