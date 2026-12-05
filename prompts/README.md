# Prompts and LLM responses

One folder per stage. Files are named by LLM and in order (`claude_01.md`, `claude_02.md`, `gpt_01.md`, ...),
and each file holds the prompt and the full response.

## What is recorded

| Stage | Claude | GPT |
| --- | --- | --- |
| 1 Data integration | missing | missing |
| 2a Cleaning | missing | missing |
| 2b Transformation | missing | missing |
| 2c Feature selection | `claude_01.md` (summary only, paste the full response) | missing |
| 3 Modeling | `claude_01.md` (summary only, paste the full response) | missing |
| 4 Testing | missing | missing |
| Direct LLM prediction | `claude_01.md` (done, scored) | `gpt_01.md` (prompt ready, response missing) |
| Dataset awareness | `claude_01.md`, `claude_02.md` (done) | `gpt_01.md`, `gpt_02.md` (prompts ready, responses missing) |

The Claude responses for direct prediction and dataset awareness were produced in a Claude Code session.
The responses for the other stages have to come from the team's own chats, because they record what each LLM
recommended to the team. Ask both LLMs the **same** prompt so that `results/comparisons.md` compares like with like.

## Prompts to paste (one per missing file)

Start each chat with this context:

> We are predicting NYC yellow taxi fares (`fare_amount`, regression, RMSE) for November 2025. We have the TLC
> trip file (4.18M trips, 20 columns), the TLC taxi zone lookup (265 zones), hourly Central Park weather from
> Open-Meteo (720 hours) and the 2025 U.S. federal holidays (11 dates). We use Python with pandas and
> scikit-learn.

**1 Data integration**
> How should we join the trips with the weather, holiday and zone tables? Which keys, which join type, and how
> do we check that no trip was lost or duplicated?

**2a Cleaning**
> About 24% of trips have `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge` and
> `Airport_fee` missing together, and some trips have fares ≤ 0, zero distance, dropoff before pickup or
> durations over 3 hours. How should we handle the missing values and the outliers?

**2b Transformation**
> Which transformations should we apply before modeling (new features, scaling, encoding, log transforms)?
> Our columns are: (paste the column list).

**2c Feature selection** (GPT only, Claude is recorded)
> Of my features, which are most relevant for a regression training task predicting taxi fares?

**3 Modeling** (GPT only, Claude is recorded)
> Which training model for my case provides the best performance with a large dataset?

**4 Testing**
> We trained a LightGBM model on 2.6M trips. How should we test it beyond one RMSE number to make sure it
> generalizes and is not leaking information?

After each answer, note in `results/comparisons.md` what each LLM recommended, what the team kept, and the
effect on RMSE (the numbers are in `results/improvement_table.md` and `results/metrics.json`).
