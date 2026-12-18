"""One-command finalization runner for COMP 333 Team 10.

Check all required logs and predictions, then run:

    python scripts/finalize_after_team_push.py

It automatically:
  1. Checks which verbatim LLM logs & CSVs are present vs. still pending
  2. Runs `scripts/score_llm_results.py` (scores 30-trip & 5-row CSVs -> metrics.json + chart 07)
  3. Runs `scripts/update_official_slides.py` (syncs Slides 3, 5, 7, 9 -> slides.pptx + slides.pdf)
  4. Runs `scripts/verify_pipeline.py` (automated checks -> verification_report.md)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_TEAM_ARTIFACTS = [
    ("Member 1 (Yassin)", "prompts/3_modeling/claude_02.md"),
    ("Member 1 (Yassin)", "prompts/3_modeling/gpt_02.md"),
    ("Member 2 (Adam)", "results/improvement_table.md"),
    ("Member 3", "prompts/1_data_integration/claude_01.md"),
    ("Member 3", "prompts/1_data_integration/gpt_01.md"),
    ("Member 3", "prompts/2a_cleaning/claude_01.md"),
    ("Member 3", "prompts/2a_cleaning/gpt_01.md"),
    ("Member 4", "prompts/2b_transformation/claude_01.md"),
    ("Member 4", "prompts/2b_transformation/gpt_01.md"),
    ("Member 4", "prompts/2c_feature_selection/claude_01.md"),
    ("Member 4", "prompts/2c_feature_selection/gpt_01.md"),
    ("Member 5", "prompts/direct_llm_prediction/claude_01.md"),
    ("Member 5", "prompts/direct_llm_prediction/gpt_01.md"),
    ("Member 5", "results/direct_llm_prediction/claude_predictions_30.csv"),
    ("Member 5", "results/direct_llm_prediction/gpt_predictions_30.csv"),
    ("Member 6", "prompts/dataset_awareness/claude_01.md"),
    ("Member 6", "prompts/dataset_awareness/gpt_01.md"),
    ("Member 6", "results/dataset_awareness/claude_guesses_5.csv"),
    ("Member 6", "results/dataset_awareness/gpt_guesses_5.csv"),
    ("Member 6", "prompts/4_testing/claude_01.md"),
    ("Member 6", "prompts/4_testing/gpt_01.md"),
    ("Member 6", "prompts/3_modeling/critique_gpt_on_claude.md"),
    ("Member 6", "prompts/3_modeling/critique_claude_on_gpt.md"),
]


def check_team_artifacts() -> None:
    print("=== 1. Team Deliverable Readiness Check ===")
    present = 0
    pending: list[tuple[str, str]] = []
    for owner, rel in EXPECTED_TEAM_ARTIFACTS:
        fp = REPO_ROOT / rel
        if rel == "results/improvement_table.md":
            from update_official_slides import parse_improvement_table, ridge_rows
            scores = parse_improvement_table(fp)
            ready = all(k in scores for k in ("baseline", "clean", "transform", "feature"))
            if ready:
                list(ridge_rows(scores))  # Validate all three changes against raw Ridge.
        else:
            ready = fp.exists() and fp.stat().st_size > 20
        if ready:
            present += 1
            print(f"  [READY]   {owner:<18s} | {rel}")
        else:
            pending.append((owner, rel))
            print(f"  [PENDING] {owner:<18s} | {rel}")
    print(f"Summary: {present}/{len(EXPECTED_TEAM_ARTIFACTS)} team LLM/baseline files ready.\n")
    if pending:
        raise SystemExit("Missing team files. No scores or slides were overwritten.")


def run_step(label: str, script_rel: str) -> None:
    print(f"=== {label} ===")
    subprocess.run([sys.executable, str(REPO_ROOT / script_rel)], cwd=str(REPO_ROOT), check=True)
    print()


def main() -> None:
    check_team_artifacts()
    run_step("2. Score Verbatim LLM CSVs", "scripts/score_llm_results.py")
    run_step("3. Auto-Sync Official Slides & Export PDF", "scripts/update_official_slides.py")
    run_step("4. Run Verification Suite", "scripts/verify_pipeline.py")
    print("[DONE] Pipeline, slides, and verification report are fully synchronized.")


if __name__ == "__main__":
    main()
