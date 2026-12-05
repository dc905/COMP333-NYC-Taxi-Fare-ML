# Prompts and LLM responses

The project uses **one LLM, Claude**. Instead of a second LLM, Claude's recommendations are checked against our
own experiments and against automated model search (LazyPredict and FLAML AutoML). See
`results/comparisons.md`.

One folder per stage. Files are named in order (`claude_01.md`, `claude_02.md`, ...), and each file holds the
prompt and the response.

| Stage | File | Source |
| --- | --- | --- |
| 1 Data integration | `1_data_integration/claude_01.md` | Claude Code session |
| 2a Cleaning | `2a_cleaning/claude_01.md` | Claude Code session |
| 2b Transformation | `2b_transformation/claude_01.md` | Claude Code session |
| 2c Feature selection | `2c_feature_selection/claude_01.md` | Team chat (summary only) |
| 3 Modeling | `3_modeling/claude_01.md`, `claude_02.md` | Team chat (summary only); follow-up discussion in the Claude Code session (LightGBM alternatives, AutoML, dropping the second LLM) |
| 4 Testing | `4_testing/claude_01.md`, `claude_02.md` | Claude Code session (testing plan; review of the project, which found the scaling leakage) |
| Direct LLM prediction | `direct_llm_prediction/claude_01.md` | Claude Code session, scored against the true fares |
| Dataset awareness | `dataset_awareness/claude_01.md`, `claude_02.md` | Claude Code session, row completions scored |

The Claude Code session had already read the Phase 1 notebook before answering the integration, cleaning,
transformation and testing prompts, so those answers are not fully independent of the team's work. The
direct-prediction and row-completion answers were written before the true values were visible.
