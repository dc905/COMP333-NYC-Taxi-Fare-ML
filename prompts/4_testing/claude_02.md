# Testing: Claude, review of Phase 1 before modeling (prompts 1 and 2)

LLM: Claude, in a Claude Code session.

## Prompt 1

Before we start Phase 2, can you review our Phase 1 notebook and report against the project steps? Tell us what
is complete and what is wrong. Don't change anything yet; we want to fix it ourselves.

## Response 1

Phase 1 (integration and preparation) is complete, and its numbers reconcile: 4,181,444 raw trips, 24 outside
November, 4,181,420 integrated, 540,364 removed in cleaning (12.92%), 3,641,056 left. The notebook matches the
report step by step.

Two problems to fix before modeling:

* The scalers are fitted on the whole dataset. Split into train and test first, and fit scaling, encoding and
  fill values on the training set only.
* `log_fare` is a column of the prepared data. It is derived from the target and must not be a feature.

Still missing for the final submission: the modeling and testing work, the results tables, the prompt files for
each stage, and the slides.

## Prompt 2

We want to keep Phase 1 as it was submitted. How do we fix the leakage in Phase 2 without rewriting the Phase 1
notebook?

## Response 2

Move the Phase 1 rules into a small module that Phase 2 imports, and change only the order of the steps:

1. Load and integrate the raw data (same joins as Phase 1).
2. Split into train and test (and a validation set from train) before anything is learned from the data.
3. Fit the fill values, scaler and one-hot categories on the training set; apply the same validity rules to every
   set.
4. Transform validation and test with what was fitted on train, and never include `log_fare` or the bill
   columns as features.

Then the Phase 1 notebook stays as the record of the data preparation, and Phase 2 reuses exactly the same rules
in a leakage-free order. Mention the change in the report: it is a good example of the testing stage catching a
mistake.
