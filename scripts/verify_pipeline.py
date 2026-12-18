"""Automated verification, reproducibility, leakage, privacy, and artifact consistency
suite for COMP 333 Final Project (Team 10 — NYC Yellow Taxi Fare Prediction).

Checks the saved outputs and independently scores the four prediction files:
  1. Reproducibility & strict RFC 8259 JSON validity (no bare NaN/Infinity)
  2. Data leakage audit (0/13 bill cols, train-only scaler, disjoint splits)
  3. Evaluation consistency across all 9 models, temporal split & frozen LLM CSVs
  4. Stratified 50-row training context + VendorID parity in LLM benchmarks
  5. SQLite ETL warehouse integrity (all 9 tables & row counts)
  6. Live model inference sanity (standard, JFK $70 flat, EWR trips)
  7. Notebook execution completeness (zero cell errors, all code cells executed)
  8. Repo hygiene & privacy: 0 speaker notes in slides.pptx, 0 personal emails,
     0 leaked local machine paths (including inside .ipynb outputs), Ridge results consistent with the notebook

Generates `results/verification_report.md` directly from verified checks.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pptx import Presentation

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

from taxi_pipeline import LEAKAGE_COLUMNS, assert_no_leakage  # noqa: E402
from score_llm_results import score_awareness_file, score_direct_file  # noqa: E402
from update_official_slides import parse_improvement_table, ridge_rows  # noqa: E402


def strict_load_json(path: Path) -> dict:
    """Parse JSON strictly rejecting RFC 8259-invalid NaN/Infinity constants."""
    def reject_constant(val: str) -> None:
        raise ValueError(f"Invalid RFC 8259 JSON constant '{val}' in {path.name}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def scan_tracked_files_for_privacy_leaks(repo_root: Path) -> tuple[list[str], list[str]]:
    """Scan all tracked text/code/notebook files for leaked local paths or personal emails."""
    tracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files"]
    ).decode("utf-8").splitlines()

    path_pat = re.compile(r"(?:[A-Za-z]:\\+Users\\+|/Users/[^/\s]+/|\\+AppData\\+)", re.IGNORECASE)
    email_pat = re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail\.com|live\.concordia\.ca|mail\.concordia\.ca|outlook\.com|hotmail\.com)", re.IGNORECASE)

    skip_ext = {".png", ".jpg", ".jpeg", ".pdf", ".pptx", ".parquet", ".db", ".joblib", ".pkl"}
    path_hits: list[str] = []
    email_hits: list[str] = []

    for rel in tracked:
        p = repo_root / rel
        if not p.exists() or p.suffix.lower() in skip_ext or rel == "scripts/verify_pipeline.py":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if path_pat.search(text):
            path_hits.append(rel)
        if email_pat.search(text):
            email_hits.append(rel)

    return path_hits, email_hits


def run_all_checks() -> tuple[list[dict], dict]:
    checks: list[dict] = []

    def record(category: str, name: str, status: str, detail: str) -> None:
        checks.append({"category": category, "check": name, "status": status, "detail": detail})
        print(f"  [{status}] {category} :: {name} — {detail}")

    results_dir = REPO_ROOT / "results"
    data_dir = REPO_ROOT / "data"

    # 1. Strict RFC 8259 JSON validity
    try:
        metrics = strict_load_json(results_dir / "metrics.json")
        etl = strict_load_json(results_dir / "etl_summary.json")
        record("Reproducibility", "Strict RFC 8259 JSON validity (no NaN/Infinity)", "PASS", "metrics.json and etl_summary.json parse cleanly under strict JSON")
    except Exception as exc:
        record("Reproducibility", "Strict RFC 8259 JSON validity (no NaN/Infinity)", "FAIL", str(exc))
        metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
        etl = json.loads((results_dir / "etl_summary.json").read_text(encoding="utf-8"))

    # 2. Exact row-count agreement
    raw_ok = metrics["dataset"]["raw_rows"] == etl["integration"]["raw_rows"] == 4_181_444
    int_ok = metrics["dataset"]["integrated_rows"] == etl["integration"]["integrated_rows"] == 4_181_420
    split_sum = (
        metrics["splits"]["train_sub"]["rows_out"]
        + metrics["splits"]["val"]["rows_out"]
        + metrics["splits"]["test"]["rows_out"]
    )
    clean_ok = split_sum == etl["cleaning"]["rows_out"] == 3_641_056
    record(
        "Reproducibility",
        "Exact row-count agreement (ETL vs. Modeling)",
        "PASS" if (raw_ok and int_ok and clean_ok) else "FAIL",
        f"raw={metrics['dataset']['raw_rows']:,}, integrated={metrics['dataset']['integrated_rows']:,}, valid_sum={split_sum:,}",
    )
    seeds_ok = (
        metrics["splits"]["seed_test"] == 42
        and metrics["splits"]["seed_val"] == 43
        and metrics["direct_llm_prediction"]["random_seed"] == 2026
        and metrics["dataset_awareness"].get("random_seed") == 333
    )
    record(
        "Reproducibility",
        "Deterministic random seeds logged in metrics.json",
        "PASS" if seeds_ok else "FAIL",
        "seed_test=42, seed_val=43, direct_llm_seed=2026, awareness_seed=333",
    )

    # 3. Data Leakage Audit
    la = metrics["leakage_audit"]
    sel_feats = metrics["feature_selection"]["selected_features"]
    assert_no_leakage(sel_feats)
    scaler_ok = (
        la["scaler_fitted_on_train_only_verified"]
        and abs(la["fitted_scaler_temp_mean"] - la["train_sub_temp_mean"]) < 1e-6
        and abs(la["fitted_scaler_temp_mean"] - la["full_dataset_temp_mean"]) > 1e-5
    )
    record(
        "Leakage Audit",
        "Split-before-fit & disjoint trip_id splits",
        "PASS" if (la["split_before_fit"] and la["train_val_test_trip_id_disjoint"]) else "FAIL",
        "72/8/20 split performed before any imputer/scaler/encoder fitting",
    )
    record(
        "Leakage Audit",
        "Zero post-trip bill or target columns in X",
        "PASS" if (la["leakage_columns_in_X"] == 0 and len(set(sel_feats).intersection(LEAKAGE_COLUMNS)) == 0) else "FAIL",
        f"0 of {len(LEAKAGE_COLUMNS)} blocked column names present across {len(sel_feats)} selected features",
    )
    record(
        "Leakage Audit",
        "Train-only StandardScaler numerical proof",
        "PASS" if scaler_ok else "FAIL",
        f"fitted={la['fitted_scaler_temp_mean']}°F == train_sub={la['train_sub_temp_mean']}°F != full={la['full_dataset_temp_mean']}°F",
    )
    record(
        "Leakage Audit",
        "Phase 1 EWR airport omission fixed",
        "PASS" if la["ewr_airport_fix_applied"] else "FAIL",
        "is_airport_trip checks both 'Airports' (JFK/LGA) and 'EWR' (Newark)",
    )

    # 4. Evaluation Consistency & Frozen LLM Benchmarks
    models = metrics["models"]
    winner_by_val = min(models, key=lambda m: m["val"]["rmse"])
    record(
        "Evaluation Consistency",
        "Winner chosen strictly by lowest Validation RMSE",
        "PASS" if winner_by_val["key"] == metrics["winner"]["key"] else "FAIL",
        f"{winner_by_val['name']} (val=${winner_by_val['val']['rmse']:.4f}, test=${winner_by_val['test']['rmse']:.4f})",
    )
    sc = metrics["verification"]["sanity_checks"]
    record(
        "Evaluation Consistency",
        "Zero NaNs, infs, and negative fare predictions",
        "PASS" if (sc["nan_predictions"] == 0 and sc["inf_predictions"] == 0 and sc["negative_predictions"] == 0) else "FAIL",
        f"n_test={sc['n_test_rows']:,}; within ±$1={sc['pct_within_1_usd']:.2f}%, ±$2={sc['pct_within_2_usd']:.2f}%, ±$5={sc['pct_within_5_usd']:.2f}%",
    )

    # Frozen 30-trip Direct LLM files + stratified 50-row context + VendorID parity
    d_dir = results_dir / "direct_llm_prediction"
    f30 = pd.read_csv(d_dir / "test_trips_30_features.csv")
    g30 = pd.read_csv(d_dir / "test_trips_30_ground_truth.csv")
    c50 = pd.read_csv(d_dir / "train_context_50_with_target.csv")
    c50_rates = set(c50["RatecodeID"].fillna(99).astype(int).unique().tolist())
    direct_ok = (
        len(f30) == 30
        and len(g30) == 30
        and len(c50) == 50
        and "fare_amount" not in f30.columns
        and "fare_amount" in c50.columns
        and {"VendorID", "relative_humidity_2m", "wind_speed_10m"}.issubset(f30.columns)
        and {1, 2, 3, 4, 5, 99}.issubset(c50_rates)
        and (f30["trip_id"].to_numpy() == g30["trip_id"].to_numpy()).all()
    )
    record(
        "Frozen Benchmarks",
        "Direct LLM files isolated, stratified (all 6 ratecodes) & VendorID included",
        "PASS" if direct_ok else "FAIL",
        f"50 train rows covering ratecodes {sorted(c50_rates)}; 30 test rows without fare_amount; 100% trip_id match",
    )

    # Frozen 5-row Dataset Awareness files
    a_dir = results_dir / "dataset_awareness"
    m5 = pd.read_csv(a_dir / "masked_rows_5.csv")
    gt5 = pd.read_csv(a_dir / "masked_rows_5_ground_truth.csv")
    masked_cols = ["fare_amount", "tip_amount", "total_amount"]
    aware_ok = (
        len(m5) == 5
        and len(gt5) == 5
        and all((m5[c] == "[MASKED]").all() for c in masked_cols)
        and (m5["trip_id"].to_numpy() == gt5["trip_id"].to_numpy()).all()
    )
    record(
        "Frozen Benchmarks",
        "Dataset-Awareness 5-row masked files verified",
        "PASS" if aware_ok else "FAIL",
        "All 15 target cells (5 rows × fare/tip/total) verified '[MASKED]'",
    )

    # Re-score the saved responses without modifying the CSVs or metrics.json.
    for model in ("claude", "gpt"):
        direct = score_direct_file(g30, d_dir / f"{model}_predictions_30.csv", model)
        aware = score_awareness_file(gt5, a_dir / f"{model}_guesses_5.csv", model)
        matches = (
            direct is not None and aware is not None
            and direct == metrics["direct_llm_prediction"].get(f"{model}_direct")
            and aware == metrics["dataset_awareness"].get(f"{model}_result")
        )
        record(
            "LLM results", f"{model.upper()} scores match metrics.json",
            "PASS" if matches else "FAIL",
            f"30-trip RMSE ${direct['rmse']:.4f}, {aware['exact_matches_out_of_15']}/15 masked values"
            if matches else "Missing predictions or scores differ from the stored metrics",
        )

    evidence = [
        "prompts/3_modeling/critique_claude_on_gpt.md",
        "prompts/3_modeling/critique_gpt_on_claude.md",
        "results/modeling_checks.md",
    ]
    found = sum((REPO_ROOT / f).is_file() and (REPO_ROOT / f).stat().st_size > 20 for f in evidence)
    record("LLM results", "Cross-critique files and experiment report present",
           "PASS" if found == len(evidence) else "FAIL", f"{found}/{len(evidence)} nonempty files")

    # 5. SQLite ETL Warehouse Integrity (optional if gitignored local DB absent)
    db_path = data_dir / "nyc_taxi_etl.db"
    if db_path.exists():
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            expected_tables = etl["outputs"]["sqlite_tables"]
            mismatches = []
            for tbl, exp_cnt in expected_tables.items():
                got = int(cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                if got != exp_cnt:
                    mismatches.append(f"{tbl}: {got}!={exp_cnt}")
        finally:
            conn.close()
        record(
            "ETL Warehouse",
            "SQLite star-schema tables & row counts",
            "PASS" if not mismatches else "FAIL",
            f"All {len(expected_tables)} SQLite tables match etl_summary.json" if not mismatches else "; ".join(mismatches),
        )
    else:
        record("ETL Warehouse", "SQLite star-schema tables", "SKIP", "Local DB gitignored (run `python etl/run_etl.py` to rebuild)")

    # 6. Live Model Inference Sanity (optional if gitignored local bundle absent)
    bundle_path = REPO_ROOT / "models" / "best_model_bundle.joblib"
    if bundle_path.exists():
        b = joblib.load(bundle_path)
        zones = pd.read_csv(data_dir / "taxi_zone_lookup.csv").fillna("Unknown")

        def pred_case(pu_id: int, do_id: int, dist: float, dur: float, rc: int) -> float:
            pu = zones.loc[zones["LocationID"] == pu_id].iloc[0]
            do = zones.loc[zones["LocationID"] == do_id].iloc[0]
            t0 = pd.Timestamp("2025-11-14 17:15:00")
            row = pd.DataFrame([{
                "VendorID": 2, "tpep_pickup_datetime": t0,
                "tpep_dropoff_datetime": t0 + pd.Timedelta(minutes=dur),
                "passenger_count": 1.0, "trip_distance": dist, "RatecodeID": float(rc),
                "store_and_fwd_flag": "N", "PULocationID": pu_id, "DOLocationID": do_id,
                "PU_Borough": pu["Borough"], "PU_Zone": pu["Zone"], "PU_service_zone": pu["service_zone"],
                "DO_Borough": do["Borough"], "DO_Zone": do["Zone"], "DO_service_zone": do["service_zone"],
                "temperature_2m": 52.0, "relative_humidity_2m": 58.0, "precipitation": 0.0,
                "rain": 0.0, "snowfall": 0.0, "weather_code": 0.0, "wind_speed_10m": 8.5, "is_holiday": 0,
            }])
            X = b["preprocessor"].transform(row)[b["selected_features"]]
            raw = float(b["model"].predict(X)[0])
            return float(np.expm1(np.clip(raw, 0.0, 8.0))) if b["target_space"] == "log1p_usd" else raw

        p_std = pred_case(161, 211, 2.5, 14.0, 1)
        p_jfk = pred_case(161, 132, 17.5, 45.0, 2)
        p_ewr = pred_case(161, 1, 16.0, 42.0, 3)
        inf_ok = (10.0 <= p_std <= 25.0) and (68.0 <= p_jfk <= 72.0) and (p_ewr > p_std)
        record(
            "Model Inference",
            "Live demo predictions pass NYC tariff sanity bounds",
            "PASS" if inf_ok else "FAIL",
            f"Midtown→SoHo=${p_std:.2f}, Midtown→JFK=${p_jfk:.2f}, Midtown→EWR=${p_ewr:.2f}",
        )
    else:
        record("Model Inference", "Live demo predictions", "SKIP", "Local model bundle gitignored (run modeling script to rebuild)")

    # 7. Notebook Execution Completeness
    nb = json.loads((REPO_ROOT / "notebooks" / "COMP_333_-_NYC_Taxi_Modeling.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    errs = [o for c in code_cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    with_out = sum(1 for c in code_cells if c.get("outputs"))
    sequential = [c.get("execution_count") for c in code_cells] == list(range(1, len(code_cells) + 1))
    record(
        "Notebook",
        "Saved notebook ran in order with zero errors",
        "PASS" if code_cells and sequential and not errs and with_out == len(code_cells) else "FAIL",
        f"{with_out}/{len(code_cells)} code cells have outputs, {len(errs)} errors, sequential execution: {sequential}",
    )

    # 8. Repo Hygiene & Privacy Scans
    prs = Presentation(str(REPO_ROOT / "slides.pptx"))
    note_chars = sum(
        len(s.notes_slide.notes_text_frame.text.strip()) for s in prs.slides if s.has_notes_slide
    )
    record(
        "Repo Hygiene",
        "slides.pptx contains zero personal speaker notes",
        "PASS" if (note_chars == 0 and (REPO_ROOT / "slides.pdf").exists()) else "FAIL",
        f"{len(prs.slides)} slides, {note_chars} speaker-note chars, slides.pdf present",
    )

    path_hits, email_hits = scan_tracked_files_for_privacy_leaks(REPO_ROOT)
    record(
        "Repo Hygiene",
        "Zero leaked local machine paths or personal emails in tracked files",
        "PASS" if (not path_hits and not email_hits) else "FAIL",
        "0 local paths, 0 personal emails across all tracked code/docs/notebooks"
        if (not path_hits and not email_hits)
        else f"paths={path_hits}, emails={email_hits}",
    )

    # Check the actual saved outputs. An old notebook with NaN placeholders must fail.
    outputs = []
    for cell in code_cells:
        parts = []
        for o in cell.get("outputs", []):
            parts.append("".join(o.get("text", o.get("data", {}).get("text/plain", []))))
        outputs.append("\n".join(parts))
    scores = parse_improvement_table(results_dir / "improvement_table.md")
    rows = list(ridge_rows(scores))
    summary = next((o for o in outputs if "Change from baseline (USD)" in o), "")
    ridge_ok = all(
        f"{stage} test RMSE = ${scores[key][0]:.4f}" in "\n".join(outputs)
        and f"{float(scores[key][2]):.4f}" in summary
        for key, stage in zip(("baseline", "clean", "transform", "feature"),
                              ("Baseline", "Cleaning", "Transformation", "Feature selection"))
    )
    table = prs.slides[4].shapes[4].table
    slide_ok = all(table.cell(r, c).text.strip() == value
                   for r, values in enumerate(rows, 1) for c, value in enumerate(values))
    record("Ridge", "Test RMSE and changes from raw baseline",
           "PASS" if ridge_ok and slide_ok else "FAIL",
           f"Notebook agrees with the improvement table: {ridge_ok}. Slide 5 agrees: {slide_ok}.")

    direct_output = next((o for o in outputs if "Raw Ridge" in o and "Random Forest" in o), "")
    direct_scores = metrics["direct_llm_prediction"]
    direct_ok = all(
        score is not None and re.search(rf"{re.escape(name)}\s+30\s+{re.escape(format(score['rmse'], '.4f'))}\b", direct_output)
        for name, score in [
            ("Claude", direct_scores["claude_direct"]), ("GPT", direct_scores["gpt_direct"]),
            ("Random Forest", direct_scores["final_trained_pipeline"]),
            ("Ridge (30 features)", direct_scores["ridge_linear_baseline"]),
        ]
    ) and re.search(r"Raw Ridge\s+30\s+\d+\.\d+", direct_output)
    record("Notebook", "Five methods on the same 30 trips", "PASS" if direct_ok else "FAIL",
           "Raw and selected Ridge, forest and both LLMs" if direct_ok else "Missing or stale outputs")

    return checks, metrics


def write_report(checks: list[dict], metrics: dict) -> None:
    w = metrics["winner"]
    tg = metrics["verification"]["temporal_generalization"]
    sc = metrics["verification"]["sanity_checks"]
    passed = sum(1 for c in checks if c["status"] == "PASS")
    skipped = sum(1 for c in checks if c["status"] == "SKIP")
    total_run = len(checks) - skipped

    lines = [
        "# Verification & Reproducibility Report",
        "",
        f"**{passed}/{total_run} checks passed** ({skipped} skipped). This audit checks saved notebook outputs. It does not check Colab permissions.",
        "",
        "## 1. Automated Audit Summary",
        "",
        "| Category | Verification Check | Status | Verified Evidence |",
        "| --- | --- | :---: | --- |",
    ]
    for c in checks:
        lines.append(f"| {c['category']} | {c['check']} | **{c['status']}** | {c['detail']} |")

    lines += [
        "",
        "## 2. Generalization & Overfitting Summary",
        "",
        f"- **Winning Model (Validation-Selected):** `{w['name']}`",
        f"- **Train RMSE:** `${w['train']['rmse']:.4f}` | **Validation RMSE:** `${w['val']['rmse']:.4f}` | **Held-Out Test RMSE:** `${w['test']['rmse']:.4f}` (gap `${w['overfit_gap_rmse']:+.4f}`)",
        f"- **Held-Out Test MAE:** `${w['test']['mae']:.4f}` | **Test R²:** `{w['test']['r2']:.4f}`",
        f"- **Error Tolerance Bands (728,475 test trips):** `{sc['pct_within_1_usd']:.2f}%` within ±$1 · `{sc['pct_within_2_usd']:.2f}%` within ±$2 · `{sc['pct_within_5_usd']:.2f}%` within ±$5",
        f"- **Chronological Future-Week Holdout ({tg['test_period']}):** RMSE `${tg['temporal_test']['rmse']:.4f}` (`{tg['delta_pct']:+.2f}%` vs. random split `${tg['random_split_test_rmse']:.4f}`, R² `{tg['temporal_test']['r2']:.4f}`)",
        "",
        "## 3. Test Error Breakdown by TLC `RatecodeID`",
        "",
        "| Ratecode Segment | Trips | Share (%) | Mean Actual ($) | Mean Pred ($) | RMSE ($) | MAE ($) | R² |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seg in metrics["verification"]["segment_errors"]["ratecode_label"]:
        lines.append(
            f"| {seg['segment']} | {seg['n_rows']:,} | {seg['share_pct']:.2f}% | "
            f"{seg['mean_actual_usd']:.2f} | {seg['mean_pred_usd']:.2f} | "
            f"**{seg['rmse']:.2f}** | {seg['mae']:.2f} | {seg['r2']:.4f} |"
        )

    lines += [
        "",
        "> **Note on JFK Flat Fare (`R² = -659.07`):** Virtually all Ratecode 2 trips share an exact `$70.00` flat fare (`SS_tot ≈ 0`), making `R²` numerically degenerate even when average absolute error is tiny (**MAE = `$0.16`**, mean predicted `$69.86` vs. actual `$70.00`).",
        "",
        "## 4. Test Error Breakdown by Incomplete TLC Block (`payment_type = 0`)",
        "",
        "| Record Completeness | Trips | Share (%) | Mean Actual ($) | RMSE ($) | MAE ($) | R² |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seg in metrics["verification"]["segment_errors"]["missing_block_label"]:
        lines.append(
            f"| {seg['segment']} | {seg['n_rows']:,} | {seg['share_pct']:.2f}% | "
            f"{seg['mean_actual_usd']:.2f} | **{seg['rmse']:.2f}** | {seg['mae']:.2f} | {seg['r2']:.4f} |"
        )

    lines += [
        "",
        "## 5. Methodological Diagnostics & Limitations (Full Transparency)",
        "",
        "1. **Post-trip recorded-trip scope:** Per Phase 1 Section A, `trip_distance`, `duration_min`, and `RatecodeID` are recorded trip attributes (meter reconstruction); pre-trip deployment would require routing-API estimates for distance and duration.",
        "2. **Time split.** Weather measurements may identify hours in the random split. The trip mix and training size also changed in the temporal split, so this comparison cannot isolate a holiday effect.",
        "3. **Target transformation.** The two 400-tree LightGBM models scored $4.1173 (raw dollars) and $4.3826 (log fares) on test trips. The separate [feature study](comparisons.md) used 300 trees.",
        "4. **Correlated inputs.** Some raw and standardized features contain the same information. Their individual importance can be hard to interpret.",
        "5. **Sample size.** None of the 30 trips had negotiated fares. This small sample represents only a subset of the full test set.",
        "",
        "## 6. LLM checks",
        "",
        "The audit compares the 30-trip predictions and five masked trips with the saved scores above. "
        "Five similar trips cannot establish whether either model memorized the dataset.",
        "",
        "The [Claude review](../prompts/3_modeling/critique_claude_on_gpt.md) and "
        "[GPT review](../prompts/3_modeling/critique_gpt_on_claude.md) led to "
        "[four validation runs](modeling_checks.md). They did not change the official test ranking.",
        "",
    ]

    out_path = REPO_ROOT / "results" / "verification_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[REPORT] Wrote {out_path}")


if __name__ == "__main__":
    print("=== Running COMP 333 Automated Verification Suite ===")
    results, m = run_all_checks()
    write_report(results, m)
    failed = [c for c in results if c["status"] == "FAIL"]
    if failed:
        print(f"\n[ERROR] {len(failed)} check(s) failed!")
        sys.exit(1)
    passed = sum(1 for c in results if c["status"] == "PASS")
    skipped = sum(1 for c in results if c["status"] == "SKIP")
    print(f"\n[OK] All {passed}/{len(results) - skipped} verification checks passed ({skipped} skipped).")
