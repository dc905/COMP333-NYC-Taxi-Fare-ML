Public data sources for NYC taxi fare prediction
For a regression project predicting NYC Yellow Taxi fares, I would combine the NYC Taxi and Limousine Commission (TLC) trip records with geographic, weather, calendar, and transportation-related datasets.

The target variable would be fare_amount (USD), representing the metered fare before additional charges such as tips, tolls, and taxes.

The objective is to capture the factors that influence fare prices, including trip distance, duration, pickup and drop-off locations, traffic conditions, weather, and time of travel.
1. Recommended public data sources
Source	Information provided	Potential predictive value
NYC TLC Trip Record Data	Pickup/drop-off times, locations, distances, passenger counts, fare amounts and payment details	Primary dataset and source of the target variable
NYC TLC Taxi Zone Lookup	Geographic zones, boroughs and service zones	Captures geographic differences in fares
Open-Meteo Historical Weather API	Temperature, precipitation, snowfall, wind speed and weather conditions	Weather-related traffic and travel conditions
U.S. Federal Holidays (OPM)	Federal holidays and their dates	Identifies unusual travel demand patterns
NYC Open Data – Traffic and Transportation	Traffic volume, road conditions and transportation indicators	Helps explain variations in trip duration
NYC Congestion Pricing Data	Congestion-pricing zones and related information	Helps identify geographic and temporal effects of congestion pricing
Official resources:
1. NYC TLC Trip Record Data
2. NYC TLC Taxi Zone Lookup
3. Open-Meteo Historical Weather API
4. U.S. Office of Personnel Management – Federal Holidays
5. NYC Open Data
Recommended integration strategy
I would use the TLC dataset as the central table and join the supplementary datasets using:
- Taxi zones: PULocationID and DOLocationID.
- Weather: Pickup date and hour, using the tpep_pickup_datetime timestamp.
- Holidays: Pickup calendar date.
- Traffic: Pickup location and time, where sufficiently detailed traffic observations are available.
For weather, I would use hourly observations from a representative NYC weather station, such as Central Park. The timezone must be consistent with the TLC timestamps (America/New_York).

I would prioritize the first four sources. Traffic data is a useful additional source, but its geographic and temporal resolution must be evaluated before integration.
2. TLC Yellow Taxi Trip Record: column descriptions
The TLC Yellow Taxi Trip Record dataset is the primary dataset. Each row represents one taxi trip, and each column describes a characteristic of that trip.

The November 2025 file used in our project contains 4,181,444 raw records and 20 columns.

The following table describes the expected data types and characteristics. Types refer to logical analytical types; the actual Parquet schema should be checked when loading the file.
A. Trip identification and timing
Column	Type	Description	Expected distribution / nulls
VendorID	Integer / categorical	Technology provider responsible for the record.	Small number of categories; generally low missingness.
tpep_pickup_datetime	Datetime	Date and time when the meter was engaged.	Covers November 2025; generally no missing values.
tpep_dropoff_datetime	Datetime	Date and time when the meter was disengaged.	Generally no missing values; should occur after pickup.
Important: Pickup and drop-off timestamps can be used to derive additional features:
- Trip duration in minutes.
- Pickup hour.
- Day of the week.
- Weekend indicator.
- Month and day.
- Rush-hour indicator.
B. Trip characteristics and geographic information
Column	Type	Description	Expected distribution / nulls
passenger_count	Integer / numerical	Number of passengers reported by the driver.	Discrete, concentrated around 1–2 passengers. Contains substantial missingness.
trip_distance	Float / numerical	Distance travelled, measured in miles.	Right-skewed; most trips are relatively short, with a small number of long trips.
RatecodeID	Integer / categorical	Final rate code applied to the trip.	Categorical, dominated by standard-rate trips. Contains missing/unknown values.
store_and_fwd_flag	String / categorical	Indicates whether trip data was temporarily stored in the vehicle before transmission.	Mostly N, with fewer Y observations. Missingness is concentrated in a particular subset of records.
PULocationID	Integer / categorical	TLC Taxi Zone where the trip started.	Multiple geographic categories; frequency varies considerably by zone.
DOLocationID	Integer / categorical	TLC Taxi Zone where the trip ended.	Multiple geographic categories; frequency varies by destination.
The two location columns should be joined with the TLC Taxi Zone Lookup dataset to obtain meaningful geographic information, such as borough and zone names.
C. Fare and payment information
Column	Type	Description	Expected distribution / nulls
payment_type	Integer / categorical	Payment method used by the passenger.	Categories include credit card, cash, and other payment types.
fare_amount	Float / numerical	Metered fare based on time and distance. Our prediction target.	Right-skewed, with most fares concentrated at lower values and some extreme observations.
extra	Float / numerical	Additional charges, such as certain time-based surcharges.	Discrete or semi-discrete values; many trips have zero or standard charges.
mta_tax	Float / numerical	MTA tax automatically applied according to the metered rate.	Usually concentrated around standard fixed values.
tip_amount	Float / numerical	Tip recorded for credit-card payments. Cash tips are not captured.	Many zeros and a right-skewed distribution.
tolls_amount	Float / numerical	Total tolls paid during the trip.	Strongly concentrated at zero, with a smaller number of positive values.
improvement_surcharge	Float / numerical	Improvement surcharge applied to the trip.	Generally concentrated at a fixed amount or zero.
total_amount	Float / numerical	Total amount charged to the passenger, excluding cash tips.	Right-skewed and highly correlated with fare-related charges.
congestion_surcharge	Float / numerical	Congestion-related surcharge collected during the trip.	Many zero values, with positive values for applicable trips.
Airport_fee	Float / numerical	Additional airport fee for qualifying pickups at JFK and LaGuardia.	Mostly zero, with positive values for qualifying airport pickups.
The distributions above are expected qualitative patterns, not calculated percentages for every column.

The official TLC dictionary provides the definitions and categorical codes for these fields. 
Yellow Taxi Trip Records+1

3. Missing values and data quality observations
For our November 2025 dataset, we have already identified several important data-quality issues.
Observed missingness in our dataset
1,014,740
Records with five columns missing simultaneously

24.27% of integrated trips

These five columns are:
- passenger_count
- RatecodeID
- store_and_fwd_flag
- congestion_surcharge
- Airport_fee
All these records have payment_type = 0, corresponding to Flex Fare trips in the TLC dictionary.

Additional data-quality issue

31,090 records (0.74%) contain location IDs 264 or 265 stored as text rather than as numeric values. These should be standardized before joining the zone lookup table.

Other issues to investigate include:
- Negative or zero trip distances.
- Negative or unusually high fare amounts.
- Drop-off timestamps preceding pickup timestamps.
- Unrealistically long trip durations.
- Invalid or unknown taxi zone IDs.
- Duplicate trip records.
- Missing target values in fare_amount.
An important distinction is that RatecodeID = 99 represents an unknown/null category in the TLC data dictionary, but it is not necessarily a database null. Similarly, zero-valued surcharges should not automatically be treated as missing values.
D. Additional column in newer TLC schemas
The newer TLC dictionary also includes:
Column	Type	Description	Expected distribution
cbd_congestion_fee	Float / numerical	Per-trip fee associated with the Congestion Relief Zone, introduced January 5, 2025.	Mostly zero, with positive values for applicable trips.
Schema note: TLC has updated its data dictionary over time. Confirm whether cbd_congestion_fee is present in the particular November 2025 Parquet file before including it in the final schema documentation. Do not assume every historical file contains every newer field. 
Yellow Taxi Trip Records+1

4. Important considerations for the prediction model
There are three major considerations when selecting features.

1. Avoid target leakage

Since our target is fare_amount, we should not use:
- total_amount, because it incorporates the fare and additional charges.
- Any feature calculated directly from the target.
- Post-trip information that would not be available at the intended prediction time.
2. Handle categorical variables appropriately

Variables such as VendorID, RatecodeID, payment_type, PULocationID, and DOLocationID should be treated as categorical rather than continuous numerical measurements.

3. Engineer meaningful features

Some particularly useful features include:
- trip_duration: Difference between pickup and drop-off timestamps.
- pickup_hour: Hour of the day.
- pickup_day_of_week: Day of the week.
- is_weekend: Whether the trip occurred on a weekend.
- is_holiday: Whether the pickup date was a holiday.
- temperature: Temperature at pickup time.
- precipitation: Precipitation at pickup time.
- pickup_borough and dropoff_borough: Geographic information obtained through the zone lookup.
One distinction is important: if we are estimating fares before a trip begins, we cannot use actual trip duration, drop-off location, or actual distance unless those are independently estimated beforehand. If we are predicting the fare of a completed trip, those variables can be used.
5. Overall proposed dataset architecture
NYC TLC Yellow Taxi Trip Records

Primary dataset · Trip-level observations · Target: fare_amount

Taxi Zone Lookup

Pickup/drop-off IDs


Historical Weather

Hourly timestamps


Federal Holidays

Calendar dates


NYC Traffic Data

Location and time



Integrated and cleaned dataset

Feature engineering · Missing-value treatment · Outlier handling

Regression models

Linear Regression · Random Forest · Gradient Boosting

Evaluation: RMSE


Conclusion: The TLC trip records provide the foundation for fare prediction, while geographic, meteorological, and calendar datasets provide complementary context. Combining these sources should allow us to capture both the direct factors influencing fares and the external conditions affecting taxi journeys.