# Dataset awareness: GPT, prompt 2 (complete rows)

LLM: GPT (TODO (team): version).
Five real trips were drawn at random from the November 2025 file (seed 11), and three values were hidden.
The true values were not visible when the answer was written. Scored values are in
`results/dataset_awareness/claude_completions_scored.csv`.

## Prompt

These are 5 rows of `yellow_tripdata_2025-11.parquet`. Fill in each `?` (`fare_amount`, `tip_amount`,
`total_amount`).

```csv
row,VendorID,tpep_pickup_datetime,tpep_dropoff_datetime,passenger_count,trip_distance,RatecodeID,PULocationID,DOLocationID,payment_type,fare_amount,extra,mta_tax,tip_amount,tolls_amount,improvement_surcharge,total_amount,congestion_surcharge,Airport_fee,cbd_congestion_fee
1,2,2025-11-25 16:05:20,2025-11-25 16:21:53,1.0,1.9,1.0,170,234,1,?,2.5,0.5,?,0.0,1.0,?,2.5,0.0,0.75
2,2,2025-11-21 10:37:20,2025-11-21 11:17:11,1.0,12.54,1.0,132,188,1,?,0.0,0.5,?,0.0,1.0,?,0.0,1.75,0.0
3,2,2025-11-27 08:46:36,2025-11-27 08:59:01,1.0,8.06,1.0,70,164,1,?,0.0,0.5,?,6.94,1.0,?,2.5,0.0,0.75
4,2,2025-11-11 11:30:21,2025-11-11 11:59:49,1.0,17.3,1.0,230,138,1,?,5.0,0.5,?,6.94,1.0,?,2.5,0.0,0.75
5,2,2025-11-11 01:27:30,2025-11-11 01:43:55,1.0,7.72,1.0,138,166,1,?,6.0,0.5,?,6.94,1.0,?,0.0,1.75,0.0
```

## Response

TODO (team): paste the prompt above into GPT and paste its full answer here.
