# COMP 333 Final Project Plan — NYC Yellow Taxi Fare Prediction (Team 10)

## Scope & Alignment with Course Requirements

This plan follows the official **Final Project Requirements: An LLM-Assisted Data Science Pipeline** (Essam Mansour, COMP 333 Fall 2026) and the Phase 1 Report submitted November 8, 2026.

### Evaluation Rubric Alignment (100%)
- **Per-stage LLM use, validation, and human judgment (30%):** Partner-style prompts across every stage (`1_data_integration`, `2a_cleaning`, `2b_transformation`, `2c_feature_selection`, `3_modeling`, `4_testing`) with validation steps, team judgment calls, and recorded disagreements.
- **Verification process and dataset-awareness check (20%):** Leakage audit, train vs. test overfitting check, residual & sanity checks, segment-level error analysis, temporal split generalization check (Nov 1–23 vs. Nov 24–30), plus 5-row masked dataset-awareness test for both LLMs.
- **Two-LLM comparison (15%):** Structured side-by-side comparison of **Claude (Sonnet-5.5 / Opus-5.5)** and **GPT (GPT-6 / 6.2-sol)** across all stages, including cross-critique prompts (asking one LLM to critique the other's recommendations). Only genuine verbatim responses are recorded — zero fabricated answers.
- **Pipeline vs. direct LLM prediction (15%):** Held-out 30-trip test benchmark (`results/direct_llm_prediction/`) comparing our trained pipeline against direct predictions from both LLMs using identical RMSE evaluation.
- **Repository and Colab completeness (10%):** Clean repository structure (`data/`, `prompts/`, `notebooks/`, `results/`, `etl/`, `app/`, `scripts/`, `slides.pdf`, `README.md`) and a top-to-bottom runnable Colab-compatible notebook.
- **Presentation (10%):** 8-slide PDF (`slides.pdf`) tailored to the 10-minute presentation layout (Due Dec 18 at 9:00 am).

### Explicit Exclusion (Coordinated with Parallel Branch)
Per team coordination, **two items are intentionally left to Adam Sleiman's branch (`Evaluation-Metrics-Baseline-AdamS`)** so our branches merge cleanly without conflicts:
1. **Evaluation metric setup & baseline notebook edits** in `notebooks/COMP_333_-_NYC_Taxi_Analysis.ipynb` (kept untouched on `full-project`).
2. **Step-by-step Baseline and Improvement table** (`results/improvement_table.md` — left untouched for Adam's branch merge; our notebook and slides provide clean integration hooks for his baseline/delta numbers).

---

## Team 10 Roster (from Course Team Sheet)

| Name | Student ID | Role |
| --- | --- | --- |
| Yassin Khanji | 40280971 | Presenter / Pipeline & Modeling |
| Adam Sleiman | 40303726 | Presenter / Baseline & Metrics |
| Diego Chidiac | 40315295 | Presenter / Contact |
| Mamadou Camara | 40315009 | Presenter / Data Engineering |
| Bangxian Zhang | 40241678 | Presenter / Analysis |
| Brandon Dean Hakong | 40283664 | Presenter / Analysis |

---

## Execution Checklist

- [x] Create branch `full-project` from `main`
- [x] Download `yellow_tripdata_2025-11.parquet` into `data/` (gitignored)
- [x] Build leakage-free shared pipeline module (`notebooks/taxi_pipeline.py`)
- [x] Build runnable ETL script (`etl/run_etl.py`) writing Parquet + SQLite (`data/nyc_taxi_etl.db`, gitignored)
- [x] Run feature selection, multi-model comparison (Ridge, LightGBM, tuned LightGBM, HistGradientBoosting, XGBoost, Random Forest, FLAML AutoML), and full verification suite; persist all outputs to `results/metrics.json`
- [x] Generate held-out 30-trip Direct LLM Prediction benchmark + 5-row Dataset-Awareness test + automated scoring scripts (`scripts/score_llm_results.py`)
- [x] Build and execute Colab-ready Phase 2 modeling notebook (`notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb`) end to end
- [x] Generate publication-ready EDA, modeling, and verification charts (`results/figures/`)
- [x] Build interactive Streamlit Dashboard & Live Fare Prediction Demo (`app/app.py`)
- [x] Write collaborative partner-style two-LLM prompt pack (`prompts/` + `prompts/COPY_PASTE_PROMPT_PACK.md`) preserving existing teammate records and adding cross-critique prompts
- [x] Finalize official-design `slides.pptx` and export visually verified `slides.pdf` (`scripts/update_official_slides.py`)
- [x] Update `README.md`, `requirements.txt`, and `results/comparisons.md`
- [x] Run final verification checks, commit cleanly on `full-project`, push, and open draft PR into `main`
