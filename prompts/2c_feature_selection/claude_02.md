# Feature selection: Claude, prompts 2 and 3 (follow-up)

LLM: Claude, in a Claude Code session.

## Prompt 2

Your ranking was useful as a starting point, but we wanted to check it on our data. We ranked our 44 features
by LightGBM gain on the training set and kept the smallest top-k whose validation RMSE stays within 0.2% of
using all 44. That kept 25 features, and the test RMSE did not change (4.209 with 44 features, 4.209 with 25).
Is it still worth dropping 19 features if the error does not improve?

## Response 2

Yes, as long as you present it honestly: the gain is simplicity, not accuracy. With 25 features the model is
faster to train and to predict, easier to explain, and depends on fewer inputs that could be missing or wrong
later. Tree ensembles already ignore weak features fairly well, so an unchanged RMSE is the expected result.

Two things to be careful about in the write-up:

* Pick k on the validation set, as you did, and only report the test RMSE afterwards.
* Gain ranks features by how much the model used them, not by cause. Correlated features (for example
  `trip_distance` and `duration`) share credit, so a low rank does not prove a feature is useless.

## Prompt 3

Our top three features are duration, log distance, and `passenger_count_missing`, the flag for the trips with
the missing-value block. Weather features like snowfall and the rain category were dropped. Does the flag ranking
third mean something is wrong?

## Response 3

No, it matches what you saw in cleaning. The flag marks the records that came through the incomplete reporting
path (the same trips whose rate code was filled with 99), and those trips are priced differently from standard metered trips. The
model uses the flag to tell the two groups apart, so it is a real signal, not leakage: it is known when the
trip happens and is not part of the bill.

The dropped weather features fit the integration discussion: only 7 of the 720 hours in November had any snow,
so snowfall has almost nothing to learn from, and temperature, humidity and wind already carry most of the weather
information that was kept.
