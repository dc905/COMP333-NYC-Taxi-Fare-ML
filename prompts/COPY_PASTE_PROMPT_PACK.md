# Team 10 Copy-Paste Partner Prompt Pack (Claude vs. GPT)

This guide brings all partner-style prompts together in execution order so Team 10 can collect **genuine, verbatim** responses from both course-sheet LLMs without fabricating a single word:
- **LLM 1:** `Claude (Sonnet-5.5 / Opus-5.5)`
- **LLM 2:** `GPT (GPT-6 chat / 6.2-sol)`

> **Academic Honesty Rule:** Never show LLM 2 what LLM 1 answered until *after* both have given independent stage answers. Only in the final **Cross-Critique** step do we feed one LLM's recommendation to the other.

---

## Checklist of Files to Collect

| Step | Prompt File | Save Claude Reply Here | Save GPT Reply Here |
| --- | --- | --- | --- |
| 0. Dataset Awareness (fresh chat!) | [prompt_dataset_awareness.md](dataset_awareness/prompt_dataset_awareness.md) | `prompts/dataset_awareness/claude_01.md` + `results/dataset_awareness/claude_guesses_5.csv` | `prompts/dataset_awareness/gpt_01.md` + `results/dataset_awareness/gpt_guesses_5.csv` |
| 1. Data Integration | [prompt_team_partner.md](1_data_integration/prompt_team_partner.md) | `prompts/1_data_integration/claude_01.md` | `prompts/1_data_integration/gpt_01.md` |
| 2a. Data Cleaning | [prompt_team_partner.md](2a_cleaning/prompt_team_partner.md) | `prompts/2a_cleaning/claude_01.md` | `prompts/2a_cleaning/gpt_01.md` |
| 2b. Data Transformation | [prompt_team_partner.md](2b_transformation/prompt_team_partner.md) | `prompts/2b_transformation/claude_01.md` | `prompts/2b_transformation/gpt_01.md` |
| 2c. Feature Selection | [prompt_team_partner.md](2c_feature_selection/prompt_team_partner.md) *(existing record: `Claude Sonnet 5.5`)* | `prompts/2c_feature_selection/claude_02.md` | `prompts/2c_feature_selection/gpt_01.md` |
| 3. Modeling | [prompt_team_partner.md](3_modeling/prompt_team_partner.md) *(existing records: `Claude Sonnet 5.5`, `GPT-6 Luna`)* | `prompts/3_modeling/claude_02.md` | `prompts/3_modeling/gpt_02.md` |
| 3b. Cross-Critique (2-LLM Synergy) | [cross_critique_protocol.md](cross_critique_protocol.md) | `prompts/3_modeling/critique_claude_on_gpt.md` | `prompts/3_modeling/critique_gpt_on_claude.md` |
| 4. Testing & Verification | [prompt_team_partner.md](4_testing/prompt_team_partner.md) | `prompts/4_testing/claude_01.md` | `prompts/4_testing/gpt_01.md` |
| 5. Direct LLM Prediction (30 trips) | [prompt_direct_prediction.md](direct_llm_prediction/prompt_direct_prediction.md) | `prompts/direct_llm_prediction/claude_01.md` + `results/direct_llm_prediction/claude_predictions_30.csv` | `prompts/direct_llm_prediction/gpt_01.md` + `results/direct_llm_prediction/gpt_predictions_30.csv` |

---

## One-Command Auto-Scoring After Pasting CSVs

Once the team saves the 4 CSV files (`claude_predictions_30.csv`, `gpt_predictions_30.csv`, `claude_guesses_5.csv`, `gpt_guesses_5.csv`), run:

```bash
python scripts/score_llm_results.py
python scripts/update_official_slides.py
```

This automatically:
1. Validates all 30 `trip_id`s and all 5 masked rows
2. Computes exact RMSE, MAE, R², worst-3 trips, and exact memorization matches (out of 15)
3. Updates `results/metrics.json`
4. Refreshes `results/figures/07_direct_llm_comparison.png` and rebuilds `slides.pdf` with the scored numbers!
