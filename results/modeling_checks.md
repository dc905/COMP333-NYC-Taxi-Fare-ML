# Stage 3 validation checks

The [two reviews](../prompts/3_modeling/cross_critique_inputs.md) changed our explanation for the large errors. The forest's biggest gain over fixed LightGBM came from rate 4. In a separate experiment, adding trip and route features helped more than increasing the minimum leaf size.

We used the team's November split (seeds 42 and 43), cleaning rules, and 30 previously selected features. Both checks used the same 291,030 validation trips. We did not score the test set again.

## Where did Random Forest gain?

[Claude](../prompts/3_modeling/claude_02.md) expected most of the forest's advantage to come from negotiated and unknown rates. [GPT](../prompts/3_modeling/gpt_02.md) suggested comparing trips by rate and checking how much each group contributed to total squared error.

We refit the original forest and fixed LightGBM models on 2,621,551 trips. Both fixed LightGBM models used 400 trees, 63 leaves and a minimum of 20 samples per leaf. We also changed just that minimum to 200 for the dollar model. The table shows validation RMSE in dollars. We converted log predictions with the same clipped `expm1` as the original pipeline.

| Rate code | Trips | LightGBM, USD (20) | LightGBM, USD (200) | LightGBM, log (20) | Forest, log |
|---|---:|---:|---:|---:|---:|
| All | 291,030 | 3.9832 | 3.9682 | 4.2116 | 3.8099 |
| 1 | 220,942 | 1.0043 | 1.0011 | 1.0661 | 0.8949 |
| 2 | 7,667 | 1.1709 | 1.1972 | 1.9212 | 1.6160 |
| 3 | 1,041 | 4.0471 | 4.3397 | 6.9976 | 3.3483 |
| 4 | 753 | 30.2778 | 29.7301 | 33.0887 | 18.3688 |
| 5 | 2,002 | 23.6301 | 23.5390 | 24.7188 | 24.2255 |
| 99 | 58,625 | 6.6066 | 6.6029 | 6.8911 | 6.6427 |

- Compared with the dollar model at 20, the forest made larger errors on rates 5 and 99. Its RMSE fell from $30.28 to $18.37 on rate 4. Those 753 trips accounted for more than the net reduction in squared error because losses on other rates offset some of the gain.
- Compared with log LightGBM, the forest did better on rates 5 and 99. Together these groups accounted for 26.2% of the reduction in squared error. This comparison gives little support to the claim that the advantage came mainly from these two groups.
- Raising the minimum from 20 to 200 changed RMSE by −$0.0150. The paired 95% interval was [−$0.0453, $0.0177]. This small difference could go either way across pickup dates.

## Do extra features help more than larger leaves?

[GPT's review](../prompts/3_modeling/critique_gpt_on_claude.md) proposed testing both choices together. [Claude's review](../prompts/3_modeling/critique_claude_on_gpt.md) warned that larger leaves could hide rare pricing patterns. We used four LightGBM models with the same dollar target, learning rate (0.05), leaf limit (63) and seed (42).

We set aside 262,156 training trips for early stopping (seed 44) and fit preprocessing and the models on the other 2,359,395 trips. We allowed 50 rounds without improvement in dollar RMSE. All four models reached 400 trees. This smaller training set explains why the setup differs from the first check.

The six extra features were average speed, a flag for speeds below 6 mph, a missing rate flag, the number of trips on each ordered zone pair in the fitting data, a JFK–Manhattan flag and rate code multiplied by the airport flag. Duration was already included. We chose 6 mph as an exploratory cutoff. This experiment measures the features as a group.

| Run | Features | Minimum leaf size | Validation RMSE ($) | Mean prediction minus fare ($) |
|---|---|---:|---:|---:|
| A | Original 30 | 50 | 3.9771 | −0.0135 |
| B | Original 30 | 1,000 | 4.0714 | −0.0124 |
| C | Original 30 plus six | 50 | 3.7751 | −0.0102 |
| D | Original 30 plus six | 1,000 | 3.8957 | −0.0070 |

Adding the features lowered RMSE by $0.2020 at 50 samples per leaf and $0.1756 at 1,000. Increasing the minimum to 1,000 raised RMSE with both feature sets. We would investigate the added features first. The results cannot identify which individual feature helped.

| Change | RMSE difference ($) | Paired 95% interval ($) |
|---|---:|---:|
| B − A | +0.0942 | [0.0565, 0.1353] |
| C − A | −0.2020 | [−0.2769, −0.1408] |
| D − B | −0.1756 | [−0.2353, −0.1215] |
| D − C | +0.1206 | [0.0743, 0.1651] |

### Which trips benefited?

Each cell gives RMSE in dollars and the group's share of total squared error for that model. Groups overlap. The last row uses the same trips for all four models, selected by absolute error in A, so it favors the alternatives and is only a diagnostic.

| Group | Trips | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| Standard (1) | 220,942 | 1.0097 (4.89%) | 1.0113 (4.68%) | 0.9751 (5.06%) | 0.9787 (4.79%) |
| Negotiated (5) | 2,002 | 23.8609 (24.76%) | 24.0086 (23.92%) | 23.2326 (26.05%) | 23.3512 (24.72%) |
| Unknown (99) | 58,625 | 6.5895 (55.30%) | 6.7721 (55.73%) | 6.5796 (61.19%) | 6.7570 (60.60%) |
| Airport | 26,035 | 6.3919 (23.11%) | 6.6561 (23.91%) | 5.1941 (16.93%) | 5.5677 (18.27%) |
| Flex Fare | 50,008 | 6.8149 (50.45%) | 7.0182 (51.06%) | 6.8230 (56.13%) | 7.0148 (55.71%) |
| Other payment types | 241,022 | 3.0763 (49.55%) | 3.1298 (48.94%) | 2.7476 (43.87%) | 2.8489 (44.29%) |
| Highest 1% of fares | 2,911 | 24.0523 (36.58%) | 24.5069 (36.24%) | 20.5407 (29.61%) | 21.3792 (30.12%) |
| Worst 1% of A errors | 2,911 | 32.4928 (66.76%) | 32.7872 (64.87%) | 29.6196 (61.57%) | 30.4118 (60.95%) |

Claude suggested separate models for Flex Fare and other trips. Our pipeline blocks `payment_type`, so we only used it to evaluate predictions. All 50,008 Flex Fare validation trips had rate 99 after preprocessing. They accounted for 50.45% of A's squared error. C reduced airport RMSE from $6.39 to $5.19 while Flex Fare RMSE stayed near $6.82. The overall improvement leaves the Flex Fare problem open.

### How to interpret the results

We resampled the 30 pickup dates with replacement 2,000 times (seed 42). Each draw used the same dates for both models, keeping all trips from each sampled date together. The intervals use the 2.5th and 97.5th percentiles of the RMSE differences. They describe variation across dates for these fitted models. They do not include the effect of retraining or earlier feature selection.

C scored $0.0348 below the forest's original validation RMSE of $3.8099. That gap is smaller than the $0.05 discussed in the prompt. The models used different training sizes and we had already used validation for several decisions. We cannot conclude that C generalizes better or that the models are equivalent. We kept the original nine-model ranking and test results.

## Reproduction

With the November parquet file and the three lookup files in `data/`, run these commands from the repository root. We used LightGBM 4.7.0 and scikit-learn 1.9.1. Both scripts print results without replacing model artifacts or the team's metrics.

```sh
python scripts/check_modeling.py
python scripts/check_cross_critique.py
```
