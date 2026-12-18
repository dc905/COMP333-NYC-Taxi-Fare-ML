# NYC Taxi Fare Prediction: an LLM-Assisted ML Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dc905/COMP333-NYC-Taxi-Fare-ML/blob/main/notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb)

COMP 333 Final Project — Concordia University (Fall 2026), **Team 10**.

## Team

| Name | Student ID | Presenter |
| --- | --- | :---: |
| Yassin Khanji | 40280971 | Yes |
| Adam Sleiman | 40303726 | Yes |
| Diego Chidiac *(Contact)* | 40315295 | Yes |
| Mamadou Camara | 40315009 | Yes |
| Bangxian Zhang | 40241678 | Yes |
| Brandon Dean Hakong | 40283664 | Yes |

## Project Overview

| Field | Value |
| --- | --- |
| Topic | Predicting NYC yellow taxi metered fares (November 2025) |
| Prediction task | Regression |
| Target column | `fare_amount` (base metered fare in USD) |
| Evaluation metric | RMSE in USD (lower is better; MAE and R² reported alongside) |
| LLM 1 | Claude (`Sonnet-5.5 / Opus-5.5`) |
| LLM 2 | GPT (`GPT-6 chat / 6.2-sol`) |
| Final Colab notebook | [Open in Google Colab (`COMP_333_-_NYC_Taxi_Modeling.ipynb`)](https://colab.research.google.com/github/dc905/COMP333-NYC-Taxi-Fare-ML/blob/main/notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb) |
| Data preparation | [Ridge improvement table](results/improvement_table.md) on the same 728,475 valid test trips at each stage |

## Key Verified Results (`results/metrics.json`)

- **Data Integration & ETL:** `4,181,444` raw TLC trips → `4,181,420` November 2025 trips (4 verified many-to-one left joins, 0 row duplication) → `3,641,056` valid trips (`12.92%` excluded by the validity rules) loaded to Parquet + SQLite star schema (`etl/run_etl.py`, 35.2s).
- **Leakage-Free Splits:** Split **first** (`72% train_sub` = 2,621,551 / `8% val` = 291,030 / `20% test` = 728,475 valid trips) before fitting any imputer, scaler, or one-hot encoder. All 13 blocked column names (10 post-trip bill/payment columns plus `fare_amount`, `log_fare`, and lowercase `airport_fee`) are programmatically excluded (`assert_no_leakage`). Per Phase 1 Section A, `trip_distance`, `duration_min`, and `RatecodeID` are recorded trip attributes (post-trip meter-reconstruction scope).
- **Feature Selection:** LightGBM split gain + 50k validation permutation importance + top-k sweep reduced **60 → 30 features** with `+0.009%` validation RMSE change. `passenger_count_missing` ranked #1 in validation permutation importance.
- **Winning Model (selected strictly on Validation RMSE):** **Random Forest (60 trees, depth 22, `max_samples=0.50`)**
  - Validation RMSE: **`$3.8099`**
  - Held-Out Test RMSE: **`$3.8918`** | MAE: **`$1.2149`** | R²: **`0.9513`**
  - Outperformed both LLMs' initial LightGBM recommendation (`$3.9832` val / `$4.1173` test raw-USD; `$3.9909` val / `$4.1578` test tuned log-target), XGBoost (`$4.0850` val), HistGB (`$4.2376` val), FLAML AutoML (`$4.4894` val), and Ridge (`$6.7502` val).
- **Verification Highlights:**
  - `0` NaNs, `0` infs, `0` negative predictions; **77.6%** (`77.63%`) of test fares within ±$1, **87.1%** (`87.05%`) within ±$2, **95.1%** (`95.05%`) within ±$5.
  - Standard metered trips (`RatecodeID = 1`, 76.1% of test): **`$0.85` RMSE (`R² = 0.9951`)**. Negotiated fares (`RatecodeID = 5`, 0.68%) and unknown codes (`RatecodeID = 99`, 20.0%) drive 87.5% of squared error (`$26.35` and `$6.53` RMSE).
  - Temporal generalization (trained Nov 1–20, validated Nov 21–23, tested Nov 24–30 Thanksgiving week): **`$4.1894` RMSE (`+7.65%` vs. random split)**.
- **Ridge preparation study.** Test RMSE fell from $17.3923 on raw training data to $8.8663 after cleaning and $6.7328 after transformation. With 30 selected features it was $6.8632, up $0.1304 from transformation and down $10.5291 from the raw baseline.
- **Direct predictions.** On the [same 30 trips](results/comparisons.md), RMSE was $0.9950 for Random Forest, $4.4327 for Claude, $4.5227 for Ridge with 30 features and $5.7177 for GPT. Raw Ridge scored $17.3169 on these trips. The two LLMs each received 50 labeled examples.
- **Dataset awareness.** Claude matched 3 of 15 hidden amounts on one trip. GPT matched none. Five trips cannot establish whether either model memorized the data.

## Data Sources

| Dataset | Source | Location |
| --- | --- | --- |
| Yellow taxi trips, November 2025 (71.13 MB / 67.84 MiB) | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Gitignored — [direct Parquet download](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet) into `data/` |
| Taxi zone lookup (265 zones) | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | `data/taxi_zone_lookup.csv` |
| Hourly weather, Central Park (720 hrs) | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | `data/weather_hourly.csv` |
| U.S. federal holidays 2025 (11 dates) | [U.S. OPM](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) | `data/federal_holidays.csv` |

## Systems & Tools

| Layer | Systems & Tools Used | Purpose |
| --- | --- | --- |
| Data Science Platform | **Google Colab** & Jupyter Notebook | Cloud and local execution (`COMP_333_-_NYC_Taxi_Modeling.ipynb`) |
| Storage Systems | **Parquet (`pyarrow`)**, **SQLite** star schema (`nyc_taxi_etl.db`), CSV | Columnar trip storage + 9-table relational analytical warehouse |
| Preparation & ETL | **pandas**, **NumPy**, **scikit-learn** (`MinMaxScaler`, `StandardScaler`), `etl/run_etl.py` | Leakage-free integration, cleaning, scaling, one-hot & cyclical encoding |
| Modeling & AutoML | **scikit-learn** (Random Forest, Ridge, HistGB), **LightGBM**, **XGBoost**, **FLAML** | 9-model benchmark selected strictly on validation RMSE |
| Visualization & Demo App | **Matplotlib**, **Streamlit** (`app/app.py`) | 7 publication figures + interactive EDA/SQL dashboard & live fare predictor |
| LLM Engineering Partners | **Claude (`Sonnet-5.5 / Opus-5.5`)** & **GPT (`GPT-6 chat / 6.2-sol`)** | Per-stage partner prompts, cross-critique, direct prediction & awareness tests |

## Repository Structure

```text
README.md                                Project overview, team, verified results, run instructions
PLAN.md                                  Project plan aligned to COMP 333 rubric & branch coordination
requirements.txt                         Pinned minimum library versions
slides.pptx                              Official Team 10 PowerPoint deck (9 slides: cover + 01–08)
slides.pdf                               Final presentation PDF exported directly from slides.pptx
data/                                    Lookup CSVs (download yellow_tripdata_2025-11.parquet here)
etl/
  run_etl.py                             Standalone ETL -> Parquet + SQLite analytical star schema
notebooks/
  COMP_333_-_NYC_Taxi_Analysis.ipynb     Phase 1 record
  COMP_333_-_NYC_Taxi_Modeling.ipynb     Final Colab notebook with saved outputs
  taxi_pipeline.py                       Shared leakage-free integration, split, cleaning & preprocessing module
scripts/
  run_modeling_and_verification.py       Runs feature selection, 9 models, verification & frozen LLM exports
  generate_figures.py                    Generates 7 publication-grade PNG charts in results/figures/
  score_llm_results.py                   Auto-scores verbatim Claude & GPT CSVs for Direct Prediction & Awareness
  verify_pipeline.py                     Automated reproducibility, leakage, ETL, notebook & hygiene audit suite
  finalize_after_team_push.py            One-command post-team runner (checks 23 files, scores CSVs, syncs slides, verifies)
  build_notebook.py                      Programmatically builds COMP_333_-_NYC_Taxi_Modeling.ipynb
  update_official_slides.py              Auto-syncs slides.pptx from metrics.json (0 notes) & exports slides.pdf
app/
  app.py                                 Streamlit interactive EDA/ETL Dashboard + Live Fare Predictor demo
  README.md                              2-minute live demo walkthrough
prompts/
  COPY_PASTE_PROMPT_PACK.md              Single-file guide to collect verbatim Claude & GPT partner outputs
  cross_critique_protocol.md             Two-LLM peer-critique prompts (PDF Section 2)
  1_data_integration/ .. 4_testing/      Stage-by-stage partner prompts & verbatim LLM logs
  direct_llm_prediction/                 30-trip direct prediction prompt
  dataset_awareness/                     5-row masked memorization test prompt
results/
  metrics.json                           Complete machine-readable experimental metrics
  etl_summary.json                       ETL row counts, SQLite schema counts, and EDA aggregates
  verification_report.md                 Automated reproducibility, leakage, segment & sanity audit report
  comparisons.md                         Two-LLM comparison, 9-model leaderboard & direct-LLM tables
  improvement_table.md                   Ridge test RMSE and changes from the raw baseline
  figures/                               7 PNG figures used in notebook, dashboard, and slides.pdf
  direct_llm_prediction/                 Frozen 50-row train context, 30-row test features & ground truth
  dataset_awareness/                     Frozen 5 masked test rows & ground truth
```

## Run the final notebook

Use the **Open in Colab** link above and run all cells in order. The notebook downloads the November data, fits the four Ridge stages and evaluates the final forest. It labels the stored feature sweep, nine-model benchmark and chronological split separately. The saved outputs come from a local Jupyter run. The earlier `COMP_333___NYC_Taxi_Modeling.ipynb` preserves the original Ridge experiment.

## Reproduce the project locally

1. **Install dependencies** (Python 3.12+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Download the November 2025 trip Parquet** (71 MB) into `data/`:
   ```bash
   curl -L -o data/yellow_tripdata_2025-11.parquet \
     https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet
   ```
3. **Run ETL (Parquet + SQLite warehouse):**
   ```bash
   python etl/run_etl.py
   ```
4. **Run full 9-model benchmark, verification suite & frozen LLM exports:**
   ```bash
   python scripts/run_modeling_and_verification.py
   python scripts/generate_figures.py
   ```
5. **Run the interactive Streamlit Dashboard & Live Fare Predictor Demo:**
   ```bash
   streamlit run app/app.py
   ```
6. **Score the saved responses, then check the notebook and results (`results/verification_report.md`):**
   ```bash
   python scripts/score_llm_results.py
   python scripts/verify_pipeline.py
   ```
7. **To include the slide export, score the saved CSVs, update slides and verify results (Windows with PowerPoint and pywin32):**
   ```bash
   python scripts/finalize_after_team_push.py
   ```
Running `scripts/build_notebook.py` regenerates the notebook without outputs. Run all cells again before submitting.
