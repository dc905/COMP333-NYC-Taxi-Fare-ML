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
| Yassin Khanji | TODO |

Presenters: Adam Sleiman, TODO

## Project

| | |
| --- | --- |
| Topic | Predicting NYC yellow taxi fares (November 2025) |
| Prediction task | Regression |
| Target column | `fare_amount` |
| Evaluation metric | RMSE (lower is better; a negative delta is an improvement) |
| LLM 1 | Claude (TODO: version) |
| LLM 2 | GPT (TODO: version) |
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

### Still to do (team)

* GPT: ask the prompts in `prompts/README.md` and save the answers as `prompts/<stage>/gpt_01.md`; put GPT's
  30 fare predictions in `results/direct_llm_prediction/gpt_predictions.csv`.
* Claude: save the chats for integration, cleaning, transformation and testing, and paste the full responses
  for feature selection and modeling (only summaries were saved).
* Fill the TODO cells in `results/comparisons.md`, the LLM versions above, Yassin Khanji's student ID and the
  presenters.
* After adding GPT's predictions, rerun the modeling notebook and run
  `python make_slides.py .` to refresh `slides.pdf`.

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
  comparisons.md               Claude vs GPT, models, direct LLM prediction, dataset awareness
  metrics.json                 Every number in results/, written by the Phase 2 notebook
  figures/                     Charts used in the slides
  direct_llm_prediction/       The 30 test trips given to the LLMs, their predictions and the scores
  dataset_awareness/           The 5 masked rows and the LLM completions
modal_run.py                   Runs the Phase 2 notebook on Modal
slides.pdf                     Final presentation
```

Prompt files are named by LLM and in order: `claude_01.md`, `claude_02.md`, `gpt_01.md`, ...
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
