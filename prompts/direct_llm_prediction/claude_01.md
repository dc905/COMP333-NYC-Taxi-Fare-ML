# Direct LLM prediction: Claude, prompt 1

LLM: Claude, in a Claude Code session (TODO (team): add the version you report in the README).
The 30 trips are a fixed random sample of the cleaned test set (`taxi_pipeline.llm_sample`, seed 7).
The true fares were not visible when the predictions were written. They are scored in
`results/direct_llm_prediction/scored.csv` and in Section 6 of the modeling notebook.

## Prompt

Predict the `fare_amount` in USD (the metered fare only, without tips, tolls, taxes or surcharges) for each
of these 30 NYC yellow taxi trips from November 2025. Answer with one number per `sample_id`.

```csv
sample_id,tpep_pickup_datetime,tpep_dropoff_datetime,duration_min,PU_Borough,PU_Zone,DO_Borough,DO_Zone,trip_distance,passenger_count,RatecodeID,weather_cat,temperature_2m,is_holiday
1,2025-11-04 18:12:57,2025-11-04 18:20:20,7.4,Manhattan,Garment District,Manhattan,Midtown Center,0.68,1.0,1,clear,52.7,0
2,2025-11-07 16:09:21,2025-11-07 16:36:55,27.6,Manhattan,Yorkville West,Manhattan,East Village,4.3,1.0,99,cloudy,57.0,0
3,2025-11-03 20:36:03,2025-11-03 20:52:44,16.7,Manhattan,Midtown East,Manhattan,Penn Station/Madison Sq West,2.26,1.0,99,cloudy,54.2,0
4,2025-11-07 11:11:36,2025-11-07 11:48:51,37.2,Queens,LaGuardia Airport,Manhattan,Hudson Sq,10.19,2.0,5,cloudy,51.1,0
5,2025-11-15 08:04:01,2025-11-15 08:08:48,4.8,Manhattan,Yorkville East,Manhattan,East Harlem South,0.8,2.0,1,cloudy,36.5,0
6,2025-11-11 09:30:36,2025-11-11 09:47:59,17.4,Manhattan,Yorkville West,Manhattan,UN/Turtle Bay South,3.2,1.0,1,cloudy,35.6,1
7,2025-11-23 14:49:29,2025-11-23 15:18:51,29.4,Queens,LaGuardia Airport,Manhattan,Upper West Side North,9.0,1.0,1,cloudy,44.7,0
8,2025-11-07 14:35:11,2025-11-07 15:09:21,34.2,Queens,Richmond Hill,Brooklyn,Flatlands,13.43,1.0,99,cloudy,58.8,0
9,2025-11-13 13:35:06,2025-11-13 13:42:58,7.9,Manhattan,Lincoln Square East,Manhattan,Clinton East,1.23,1.0,1,cloudy,49.6,0
10,2025-11-06 18:01:25,2025-11-06 18:16:13,14.8,Manhattan,Upper East Side South,Manhattan,Lincoln Square West,1.4,1.0,1,cloudy,45.9,0
11,2025-11-12 22:26:50,2025-11-12 22:44:34,17.7,Manhattan,Seaport,Brooklyn,Prospect Heights,3.76,1.0,1,clear,46.8,0
12,2025-11-12 14:50:36,2025-11-12 15:11:02,20.4,Manhattan,Midtown South,Manhattan,Stuy Town/Peter Cooper Village,1.72,1.0,1,cloudy,48.1,0
13,2025-11-18 08:36:49,2025-11-18 08:55:01,18.2,Manhattan,Penn Station/Madison Sq West,Manhattan,Midtown North,0.95,1.0,1,clear,35.7,0
14,2025-11-25 10:23:41,2025-11-25 10:49:55,26.2,Manhattan,Midtown Center,Brooklyn,Williamsburg (South Side),6.13,1.0,1,cloudy,46.3,0
15,2025-11-05 10:01:22,2025-11-05 10:09:01,7.6,Manhattan,Sutton Place/Turtle Bay North,Manhattan,Lenox Hill East,0.6,1.0,1,cloudy,48.3,0
16,2025-11-13 18:07:22,2025-11-13 18:16:23,9.0,Manhattan,Upper East Side North,Manhattan,Upper West Side North,1.26,1.0,1,clear,44.4,0
17,2025-11-05 16:30:11,2025-11-05 16:44:12,14.0,Manhattan,Midtown Center,Manhattan,UN/Turtle Bay South,0.93,1.0,1,cloudy,62.3,0
18,2025-11-24 23:44:05,2025-11-25 00:06:17,22.2,Queens,LaGuardia Airport,Manhattan,Hudson Sq,11.0,1.0,1,cloudy,39.7,0
19,2025-11-24 20:00:25,2025-11-24 20:03:51,3.4,Manhattan,Upper East Side North,Manhattan,Yorkville East,0.6,1.0,1,cloudy,42.8,0
20,2025-11-25 21:43:15,2025-11-25 22:08:17,25.0,Brooklyn,Bushwick North,Manhattan,Lenox Hill West,5.8,1.0,99,rain,52.6,0
21,2025-11-24 19:08:37,2025-11-24 19:20:21,11.7,Manhattan,Penn Station/Madison Sq West,Manhattan,Murray Hill,1.07,1.0,1,cloudy,43.9,0
22,2025-11-20 23:49:14,2025-11-21 00:02:09,12.9,Manhattan,Bloomingdale,Manhattan,Lenox Hill West,2.69,1.0,99,cloudy,37.0,0
23,2025-11-08 15:00:57,2025-11-08 15:30:06,29.2,Manhattan,Battery Park,Manhattan,Lincoln Square East,7.7,2.0,1,clear,64.3,0
24,2025-11-28 21:22:16,2025-11-28 21:28:43,6.4,Manhattan,Lenox Hill West,Manhattan,Upper East Side South,0.98,1.0,1,clear,36.1,0
25,2025-11-26 08:56:57,2025-11-26 09:01:43,4.8,Manhattan,Penn Station/Madison Sq West,Manhattan,Flatiron,0.7,1.0,1,cloudy,53.2,0
26,2025-11-04 18:38:51,2025-11-04 18:48:25,9.6,Manhattan,Battery Park City,Manhattan,West Village,1.73,2.0,1,clear,52.7,0
27,2025-11-16 09:38:46,2025-11-16 09:52:04,13.3,Manhattan,West Village,Manhattan,Midtown East,2.5,1.0,1,clear,54.4,0
28,2025-11-10 00:22:07,2025-11-10 01:12:08,50.0,Queens,JFK Airport,Manhattan,Upper West Side North,18.57,1.0,2,drizzle,56.0,0
29,2025-11-08 08:50:19,2025-11-08 08:57:12,6.9,Manhattan,Manhattan Valley,Manhattan,Upper West Side South,1.21,1.0,1,cloudy,55.0,0
30,2025-11-24 17:59:03,2025-11-24 18:40:33,41.5,Manhattan,East Village,Queens,LaGuardia Airport,12.5,1.0,1,cloudy,46.7,0
```

## Response

Method: the November 2025 NYC yellow taxi meter rules.

* Standard trips (RatecodeID 1, and 99 = unknown, treated as metered): $3.00 initial charge, plus $3.50 per
  mile when moving, plus $0.70 per minute in slow traffic. The slow time was estimated as the trip time beyond
  about 4 minutes per mile: fare ≈ 3 + 3.5 × miles + 0.7 × max(0, minutes − 4 × miles).
* RatecodeID 2 (JFK ↔ Manhattan): the $70 flat fare.
* RatecodeID 5 (negotiated fare): no rule applies, so I guessed a round number near the metered estimate.
* Surcharges (rush hour, overnight, airport, congestion) are not part of `fare_amount`, so they are left out.

| sample_id | predicted fare ($) |
| --- | --- |
| 1 | 8.7 |
| 2 | 25.3 |
| 3 | 16.3 |
| 4 | 40.0 |
| 5 | 6.9 |
| 6 | 17.4 |
| 7 | 34.5 |
| 8 | 50.0 |
| 9 | 9.4 |
| 10 | 14.3 |
| 11 | 18.0 |
| 12 | 18.5 |
| 13 | 16.4 |
| 14 | 25.6 |
| 15 | 8.7 |
| 16 | 10.2 |
| 17 | 13.5 |
| 18 | 41.5 |
| 19 | 5.8 |
| 20 | 24.6 |
| 21 | 11.9 |
| 22 | 13.9 |
| 23 | 30.0 |
| 24 | 8.2 |
| 25 | 6.9 |
| 26 | 10.9 |
| 27 | 14.1 |
| 28 | 70.0 |
| 29 | 8.7 |
| 30 | 46.8 |

## Result (added after scoring)

RMSE on the 30 trips: Claude 11.31, final trained pipeline 1.85, baseline model 3.92. Most of Claude's
error comes from three trips: two rate-code-99 records with very low fares for their distance (samples 3
and 8) and one negotiated airport fare (sample 4). On the other 27 trips Claude's RMSE is 3.30.
