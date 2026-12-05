# NYC Taxi Fare Prediction: an LLM-Assisted ML Pipeline

COMP 333 final project, Concordia University (Fall 2026).

## Team

| Name | ID |
| --- | --- |
| Bangxian Zhang | 40241678 |
| Diego Chidiac | 40315295 |
| Mamadou Camara | 40315009 |
| Adam Sleiman | 40303726 |
| Brandon Hakong | 40283664 |
| Yassin Khanji | 40280971 |

Presenters: Adam Sleiman

## Project

| | |
| --- | --- |
| Topic | Predicting NYC yellow taxi fares (November 2025) |
| Prediction task | Regression |
| Target column | `fare_amount` |
| Evaluation metric | RMSE (lower is better; a negative delta is an improvement) |
| LLM | Claude: Sonnet 5.5 in the team's chats (feature selection, modeling); Claude Code for the other stages, direct prediction and dataset awareness |
| Check on the LLM's advice | Our own experiments and automated model search (LazyPredict, FLAML AutoML), in place of a second LLM |
| Where it runs | Locally or on [Modal](https://modal.com) (`modal_run.py`) |

## Results

All numbers are RMSE in dollars on the same held-out test set (727,721 trips). Details:
`results/improvement_table.md`, `results/comparisons.md`, and `results/metrics.json`.

| | Test RMSE |
| --- | --- |
| Baseline (LightGBM on raw data, 9 raw columns) | 6.475 |
| + Cleaning | 5.536 |
| + Transformation | 4.209 |
| + Feature selection (25 of 44 features) | 4.209 |
| **Final model: random forest** (best of 8 approaches on the validation set, including FLAML AutoML) | **4.056** (−37.4%) |
| Direct prediction by Claude, 30-trip sample (final model on the same trips: 1.852) | 11.314 |

## Data

| Dataset | Source | Where |
| --- | --- | --- |
| Yellow taxi trips, November 2025 (71 MB) | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Too large for GitHub: [download link](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet) |
| Taxi zone lookup | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | `data/taxi_zone_lookup.csv` |
| Hourly weather, Central Park | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | `data/weather_hourly.csv` |
| U.S. federal holidays 2025 | [U.S. OPM](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) | `data/federal_holidays.csv` |

## Repository structure

```
data/                          Small data files (the trip file is linked above; put it here)
notebooks/
  COMP_333_-_NYC_Taxi_Analysis.ipynb   Phase 1: integration, cleaning, transformation
  COMP_333_-_NYC_Taxi_Modeling.ipynb   Phase 2: split, improvement steps, modeling, testing, direct LLM prediction
  taxi_pipeline.py                     Data steps shared by the Phase 2 notebook (same rules as Phase 1)
prompts/                       All prompts and LLM responses, one folder per stage (see prompts/README.md)
results/
  improvement_table.md         RMSE after each data preparation step
  comparisons.md               Claude's advice vs our experiments, models, direct LLM prediction, dataset awareness
  metrics.json                 Every number in results/, written by the Phase 2 notebook
  figures/                     Charts used in the slides
  direct_llm_prediction/       The 30 test trips given to Claude, its predictions and the scores
  dataset_awareness/           The 5 masked rows and Claude's completions
modal_run.py                   Runs the Phase 2 notebook on Modal
slides.pdf                     Final presentation (rebuild with `python make_slides.py .`)
```

Prompt files are named in order: `claude_01.md`, `claude_02.md`, ...
Each file holds the prompt and the response.

## How to run

1. Download the trip file (link above) into `data/`.
2. Install the libraries: `pip install -r requirements.txt` (Python 3.13 was used).
3. Phase 1: run `notebooks/COMP_333_-_NYC_Taxi_Analysis.ipynb` with the trip file and the three CSV files next to it.
4. Phase 2: run `notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb` from the `notebooks/` folder (it reads `../data`).
   It takes about an hour on 4 CPU cores and 16 GB of RAM, most of it in the FLAML AutoML search (15 minutes)
   and the model comparison.

To run Phase 2 on Modal instead: `pip install modal`, `modal setup` (one-time browser login), then
`modal run modal_run.py`. The executed notebook and `results/` are copied back into this folder.
