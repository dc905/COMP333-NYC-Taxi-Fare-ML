# NYC Taxi Fare Prediction: an LLM-Assisted ML Pipeline

COMP 333 final project, Concordia University (Fall 2026).

## Team

| Name | ID |
| --- | --- |
| Adam Sleiman | 40303726 |
| TODO | TODO |
| TODO | TODO |
| TODO | TODO |
| TODO | TODO |
| TODO | TODO |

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
| Colab project | TODO (link) |

## Data

| Dataset | Source | Where |
| --- | --- | --- |
| Yellow taxi trips, November 2025 (71 MB) | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Too large for GitHub: [download link](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-11.parquet) |
| Taxi zone lookup | [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | `data/taxi_zone_lookup.csv` |
| Hourly weather, Central Park | [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | `data/weather_hourly.csv` |
| U.S. federal holidays 2025 | [U.S. OPM](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/) | `data/federal_holidays.csv` |

## Repository structure

```
data/        Small data files (the trip file is linked above)
prompts/     All prompts and LLM responses, one folder per stage
notebooks/   Copy of the final Colab notebook
results/     Improvement table and comparison results
slides.pdf   Final presentation (added at the end)
```

Prompt files are named by LLM and in order: `claude_01.md`, `claude_02.md`, `gpt_01.md`, ...
Each file holds the prompt and the response.

## How to run

1. Download the trip file (link above) and put it next to the notebook with the three CSV files.
2. Install the libraries: `pip install -r requirements.txt`
3. Run all cells from top to bottom, or open the Colab project linked above.
