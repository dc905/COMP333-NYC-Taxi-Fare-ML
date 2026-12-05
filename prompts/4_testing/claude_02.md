# Testing: Claude, prompt 2 (review of the project)

LLM: Claude, in the Claude Code session that built Phase 2. The team member's message is quoted as written;
Claude's answer is condensed.

## Prompt

> can you check if the project is complete, and if everything is correct according in the instructions, do not
> edit anything.

## Response

Phase 1 (integration and preparation) is complete, and its numbers reconcile: 4,181,444 raw trips, 24 outside
November, 4,181,420 integrated, 540,364 removed in cleaning (12.92%), 3,641,056 left. The notebook matches the
report step by step.

Two problems to fix before modeling:

* The scalers are fitted on the whole dataset. Split into train and test first, and fit scaling, encoding and
  fill values on the training set only.
* `log_fare` is a column of the prepared data. It is derived from the target and must not be a feature.

Missing for the final submission: the modeling and testing work, the results tables, the prompt files for each
stage, and the slides.
