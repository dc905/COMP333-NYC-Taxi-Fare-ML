# Stage 3 — Modeling (Partner-Style Prompt)

> Note: Existing initial model-selection notes are preserved in `prompts/3_modeling/Claude Sonnet 5.5` and `prompts/3_modeling/GPT-6 Luna`.
> Use this partner prompt for **both** LLMs to push deeper on model failure modes, hyperparameter strategy, and AutoML benchmarking.

**Target LLMs (Team 10 Sheet):**
- LLM 1: `Claude (Sonnet-5.5 / Opus-5.5)` -> save verbatim reply in `prompts/3_modeling/claude_02.md`
- LLM 2: `GPT (GPT-6 chat / 6.2-sol)` -> save verbatim reply in `prompts/3_modeling/gpt_02.md`

---

## Prompt to Copy & Paste

```text
In Stage 3 (Modeling) of our COMP 333 NYC Yellow Taxi fare project (2.62M train_sub, 291k val, 728k test; leakage-free selected features; primary metric = RMSE in USD), both Claude and GPT initially picked LightGBM as the expected winner.

Instead of accepting that recommendation at face value, we are benchmarking 9 models on the exact same split and selecting strictly by Validation RMSE (never touching test for selection):
1. Mean predictor (reference floor)
2. Ridge regression (linear baseline)
3. LightGBM (fixed 400 trees, raw USD target)
4. LightGBM (fixed 400 trees, log1p target)
5. LightGBM (tuned with num_leaves=127, reg_alpha/lambda, subsampling, early stopping on val)
6. scikit-learn HistGradientBoostingRegressor (log1p target)
7. XGBoost (`tree_method="hist"`, max_depth=8, early stopping on val)
8. Random Forest (RAM-bounded: 60 trees, max_depth=22, max_samples=0.50, min_samples_leaf=5)
9. FLAML AutoML (5-minute budget searching LightGBM & XGBoost on full train_sub + val)

Our questions for you as a technical partner:
1. Why might a bagged ensemble (Random Forest) occasionally tie or beat gradient boosting (LightGBM/XGBoost) on RMSE when a dataset contains noisy negotiated fares (`RatecodeID = 5`) and incomplete `payment_type = 0` records (`RatecodeID = 99`)? Think about variance reduction vs. chasing residual outliers in boosting.
2. What concrete regularization or tree-structure knobs matter most on 2.62M taxi rows so tuned LightGBM/XGBoost doesn't memorize idiosyncratic negotiated fares?
3. If FLAML AutoML and our hand-tuned gradient-boosted model achieve very similar validation RMSE (within ~$0.05), what engineering criteria (inference latency, model size for our Streamlit demo, overfitting gap, reproducibility) should break the tie — or should we strictly follow lowest validation RMSE?
```

---

## Team Validation & Human Judgment Log

- **How we validated:** Trained and timed all 9 models on the exact same leakage-free splits (`scripts/run_modeling_and_verification.py`), checked both validation RMSE and train-vs-test overfitting gap, and saved full metrics to `results/metrics.json`.
- **What we changed based on our own judgment:** Strictly followed validation RMSE for final model selection rather than defaulting to the LLM's initial LightGBM prediction if another model won empirically!
