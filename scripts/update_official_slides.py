"""Sync the team deck with the scores and the Ridge improvement table.

Keep the public deck free of speaker notes. Export the PDF with PowerPoint.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import shutil
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_SRC = REPO_ROOT / "slides.pptx"
OUT_PPTX = REPO_ROOT / "slides.pptx"
OUT_PDF = REPO_ROOT / "slides.pdf"

GITHUB_URL = "https://github.com/dc905/COMP333-NYC-Taxi-Fare-ML"
COLAB_URL = "https://colab.research.google.com/github/dc905/COMP333-NYC-Taxi-Fare-ML/blob/main/notebooks/COMP_333_-_NYC_Taxi_Modeling.ipynb"


def fmt_1dp(val: float) -> str:
    """Standard half-up rounding to 1 decimal place (avoids Python half-to-even drift)."""
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def set_para_text_preserve_format(paragraph, new_text: str, hyperlink_url: str | None = None) -> None:
    """Replace paragraph text while preserving the exact run formatting of run 0."""
    if not paragraph.runs:
        paragraph.text = new_text
        if hyperlink_url and paragraph.runs:
            paragraph.runs[0].hyperlink.address = hyperlink_url
        return
    paragraph.runs[0].text = new_text
    if hyperlink_url:
        paragraph.runs[0].hyperlink.address = hyperlink_url
    for r in paragraph.runs[1:]:
        r.text = ""


def set_cell_text_preserve_format(cell, new_text: str) -> None:
    """Replace table cell text while preserving exact font, size, colour, and alignment."""
    tf = cell.text_frame
    if not tf.paragraphs:
        cell.text = new_text
        return
    set_para_text_preserve_format(tf.paragraphs[0], new_text)
    for p in tf.paragraphs[1:]:
        for r in p.runs:
            r.text = ""


def set_textbox_lines_preserve_format(
    shape, lines: list[str], hyperlinks: list[str | None] | None = None
) -> None:
    """Update a multi-paragraph textbox keeping each paragraph's exact run styling."""
    tf = shape.text_frame
    paras = list(tf.paragraphs)
    for idx, line in enumerate(lines):
        if idx < len(paras):
            url = hyperlinks[idx] if (hyperlinks and idx < len(hyperlinks)) else None
            set_para_text_preserve_format(paras[idx], line, hyperlink_url=url)


def clear_all_notes(prs: Presentation) -> None:
    """Ensure zero speaker notes remain in the public repository deck."""
    for slide in prs.slides:
        if slide.has_notes_slide:
            slide.notes_slide.notes_text_frame.text = ""


def parse_improvement_table(md_path: Path) -> dict[str, tuple[float, str, str]]:
    """Rows: Step | RMSE | Delta vs previous | Delta vs baseline."""
    out = {}
    if not md_path.exists():
        return out
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        try:
            rmse = float(cells[1])
        except ValueError:
            continue  # header and separator rows
        step = cells[0].lower()
        for key in ("baseline", "clean", "transform", "feature"):
            if step.startswith(key):
                out[key] = (rmse, cells[2], cells[3])
    return out


def ridge_rows(scores):
    """Report each test RMSE against the same raw Ridge fit."""
    baseline = scores["baseline"][0]
    for key, label in [("baseline", "Baseline"), ("clean", "Cleaning"),
                       ("transform", "Transformation"), ("feature", "Feature selection")]:
        rmse, _, from_base = scores[key]
        delta = rmse - baseline
        if abs(delta - float(from_base)) > 0.00015:
            raise ValueError(f"Invalid Ridge change from baseline for {label}")
        amount = "—" if key == "baseline" else f"{delta:+.2f}"
        yield label, f"${rmse:.2f}", amount


def update_deck(src_path: Path, out_pptx: Path) -> None:
    if src_path.resolve() != out_pptx.resolve():
        shutil.copy2(src_path, out_pptx)

    metrics = json.loads((REPO_ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    etl = json.loads((REPO_ROOT / "results" / "etl_summary.json").read_text(encoding="utf-8"))
    imp_rows = parse_improvement_table(REPO_ROOT / "results" / "improvement_table.md")

    w = metrics["winner"]
    sc = metrics["verification"]["sanity_checks"]
    tg = metrics["verification"]["temporal_generalization"]
    la = metrics["leakage_audit"]
    dl = metrics["direct_llm_prediction"]
    da = metrics["dataset_awareness"]

    raw_lgbm = next(m for m in metrics["models"] if m["key"] == "lgbm_raw_target")
    log_lgbm = next(m for m in metrics["models"] if m["key"] == "lgbm_log_fixed")
    rc_list = metrics["verification"]["segment_errors"]["ratecode_label"]
    rc1 = next(r for r in rc_list if r["segment"].startswith("1 -"))
    rc2 = next(r for r in rc_list if r["segment"].startswith("2 -"))

    pct_1 = fmt_1dp(sc["pct_within_1_usd"])
    pct_2 = fmt_1dp(sc["pct_within_2_usd"])
    pct_5 = fmt_1dp(sc["pct_within_5_usd"])

    prs = Presentation(str(out_pptx))
    slides = list(prs.slides)
    assert len(slides) == 9, f"Expected 9 slides in official deck, found {len(slides)}"

    # SLIDE 1 — COVER KPIs (dynamic from metrics.json)
    s1 = slides[0]
    set_para_text_preserve_format(s1.shapes[6].text_frame.paragraphs[0], f"{etl['cleaning']['rows_out'] / 1e6:.2f}M")
    set_para_text_preserve_format(s1.shapes[8].text_frame.paragraphs[0], f"${w['test']['rmse']:.2f}")
    set_para_text_preserve_format(s1.shapes[10].text_frame.paragraphs[0], f"{w['test']['r2']:.3f}")

    # SLIDE 2 — 01 TASK & DATASETS
    s2 = slides[1]
    set_para_text_preserve_format(
        s2.shapes[2].text_frame.paragraphs[0],
        f"We estimate the metered fare after each trip. Ridge on raw data gave a test RMSE of ${imp_rows['baseline'][0]:.2f}",
    )
    t_src = s2.shapes[12].table
    set_cell_text_preserve_format(t_src.cell(1, 1), f"{metrics['dataset']['integrated_rows']:,}")
    set_cell_text_preserve_format(t_src.cell(1, 2), "Fact table (71.1 MB); surrogate trip_id")
    set_cell_text_preserve_format(t_src.cell(2, 2), "Joined twice: PU & DO Borough/Zone/Airports")
    set_cell_text_preserve_format(t_src.cell(3, 2), "Central Park hourly temp, rain, snow, WMO")
    set_cell_text_preserve_format(t_src.cell(4, 2), "OPM 2025: Veterans Day & Thanksgiving")

    t_team = s2.shapes[14].table
    set_cell_text_preserve_format(t_team.cell(1, 0), "Yassin Khanji (40280971)")
    set_cell_text_preserve_format(t_team.cell(2, 0), "Adam Sleiman (40303726)")
    set_cell_text_preserve_format(t_team.cell(3, 0), "Diego Chidiac (40315295)")
    set_cell_text_preserve_format(t_team.cell(4, 0), "Mamadou Camara (40315009)")
    set_cell_text_preserve_format(t_team.cell(5, 0), "Bangxian Zhang (40241678)")
    set_cell_text_preserve_format(t_team.cell(6, 0), "Brandon Dean Hakong (40283664)")

    # SLIDE 3 — 02 TWO LLMS & DATASET AWARENESS (auto-populates when scored)
    s3 = slides[2]
    t_aw = s3.shapes[8].table
    for row_idx, key in [(1, "claude_result"), (2, "gpt_result")]:
        res = da.get(key)
        if res:
            set_cell_text_preserve_format(t_aw.cell(row_idx, 1), f"{res['exact_matches_out_of_15']}/15")
            mae_f = res["mae_by_column_usd"]["fare_amount"]
            set_cell_text_preserve_format(t_aw.cell(row_idx, 2), f"${mae_f:.2f}")
    set_cell_text_preserve_format(t_aw.cell(0, 1), "MATCHES")
    set_cell_text_preserve_format(t_aw.cell(0, 2), "FARE MAE")
    set_textbox_lines_preserve_format(s3.shapes[6], [
        "We asked Claude Sonnet 5.5 and GPT-6 Chat to describe the data in separate chats.",
        "We hid the fare, tip and total for five trips and asked each model to estimate all 15 amounts.",
        "We counted a match if the estimate was within one cent.",
    ])
    if da.get("claude_result") and da.get("gpt_result"):
        set_para_text_preserve_format(
            s3.shapes[11].text_frame.paragraphs[0],
            "Both models identified all 20 original columns. Claude’s three matches came from a single trip. "
            "Five trips are too few to tell whether either model memorized the data.",
        )

    # SLIDE 4 — 03 PIPELINE: LLM HELP VS. HUMAN JUDGMENT (strictly honest — zero unrun claims!)
    s4 = slides[3]
    t_pipe = s4.shapes[3].table
    set_para_text_preserve_format(
        s4.shapes[2].text_frame.paragraphs[0],
        "Removing weather features raised LightGBM validation RMSE by 17%, so we kept them",
    )
    # Stages 1-2c: what the LLMs said, what we did, measured effect (see results/comparisons.md)
    pipe_rows = {
        1: ("Both flagged a possible one-hour offset around Nov 2",
            "Kept many-to-one joins + exact row-count check; DST shift noted as untested limit",
            "4,181,420 rows, 0 duplication"),
        2: ("Claude: payment_type 0 = Flex Fare; don't filter test on fare",
            "Split first; train-only imputation; kept Flex trips with a flag",
            "Flex RMSE $6.75 vs $2.98 complete"),
        3: ("Both: raw-$ target, drop scaled copies, IDs as categories",
            "Tested each; the LLMs' smearing fix for the log target failed",
            "Log target +7.3%; categorical IDs \u22120.7%"),
        4: ("Claude expected little benefit from weather or passenger data",
            "We removed each group in turn, as GPT suggested.",
            "No weather +17%; no vendor/passenger +18%"),
    }
    for r, (llm_txt, team_txt, impact_txt) in pipe_rows.items():
        set_cell_text_preserve_format(t_pipe.cell(r, 1), llm_txt)
        set_cell_text_preserve_format(t_pipe.cell(r, 2), team_txt)
        set_cell_text_preserve_format(t_pipe.cell(r, 3), impact_txt)
    t_pipe.cell(4, 3).text_frame.paragraphs[0].runs[0].font.bold = True
    set_cell_text_preserve_format(t_pipe.cell(5, 1), "Both Claude & GPT expected LightGBM")
    set_cell_text_preserve_format(t_pipe.cell(5, 3), f"RF wins (${w['val']['rmse']:.2f} val / ${w['test']['rmse']:.2f} test)")
    set_cell_text_preserve_format(t_pipe.cell(6, 1), "Claude questioned the fare filter. GPT suggested checking for duplicates.")
    set_cell_text_preserve_format(t_pipe.cell(6, 2), "We matched trips on six fields and tested the effect of requiring a positive fare.")
    set_cell_text_preserve_format(t_pipe.cell(6, 3), "0 matches across splits. The fare rule alone cut 73,486 test trips.")

    # SLIDE 5 — 04 IMPROVEMENT & MODEL BENCHMARK (all dynamic + Ridge 3-decimal fix!)
    s5 = slides[4]
    set_para_text_preserve_format(s5.shapes[5].text_frame.paragraphs[0], f"${w['test']['rmse']:.3f}")
    set_para_text_preserve_format(s5.shapes[7].text_frame.paragraphs[0], f"${w['test']['mae']:.3f}")
    set_para_text_preserve_format(s5.shapes[9].text_frame.paragraphs[0], f"{w['test']['r2']:.3f}")

    p_note5 = s5.shapes[11].text_frame.paragraphs[0]
    note_rest = (
        f" (60 trees, depth 22, max_samples=0.50). Raw-USD LightGBM "
        f"(${raw_lgbm['test']['rmse']:.3f}) beat Log1p (${log_lgbm['test']['rmse']:.3f})."
    )
    if len(p_note5.runs) >= 2:
        p_note5.runs[0].text = "Random Forest"
        p_note5.runs[1].text = note_rest
        for r in p_note5.runs[2:]:
            r.text = ""

    t_dp = s5.shapes[4].table
    set_cell_text_preserve_format(t_dp.cell(0, 2), "CHANGE VS. BASELINE ($)")
    for r, row in enumerate(ridge_rows(imp_rows), start=1):
        for c, text in enumerate(row):
            set_cell_text_preserve_format(t_dp.cell(r, c), text)
    set_para_text_preserve_format(
        s5.shapes[2].text_frame.paragraphs[0],
        f"Feature selection raised Ridge RMSE by ${imp_rows['feature'][0] - imp_rows['transform'][0]:.2f} "
        f"from the previous step. Random Forest had the lowest validation RMSE among nine models",
    )

    # Sync Slide 5 native bar chart strictly from metrics.json (fixes Ridge 6.86 -> 6.863)
    chart5 = s5.shapes[13].chart
    short_names = {
        "random_forest": "Random Forest",
        "lgbm_raw_target": "LightGBM raw",
        "lgbm_tuned_es": "LightGBM tuned",
        "xgboost_hist": "XGBoost Hist",
        "lgbm_log_fixed": "LightGBM log",
        "hist_gb": "HistGradBoost",
        "flaml_automl": "FLAML AutoML",
        "ridge_linear": "Ridge",
    }
    ordered = sorted(
        [m for m in metrics["models"] if m["key"] in short_names],
        key=lambda m: m["val"]["rmse"],
    )
    c5_data = CategoryChartData()
    c5_data.categories = [short_names[m["key"]] for m in ordered]
    c5_data.add_series("Validation", [round(m["val"]["rmse"], 3) for m in ordered])
    c5_data.add_series("Test", [round(m["test"]["rmse"], 3) for m in ordered])
    chart5.replace_data(c5_data)

    # SLIDE 6 — 05 CLAUDE VS. GPT: CROSS-CRITIQUE
    s6 = slides[5]
    t_cmp = s6.shapes[3].table
    set_cell_text_preserve_format(t_cmp.cell(1, 1), "Tiered priorities; duration_min caveat; perm. importance (recorded)")
    set_cell_text_preserve_format(t_cmp.cell(1, 2), "Keep weather; test it as a group (dropping it: +17% RMSE)")
    set_para_text_preserve_format(
        s6.shapes[2].text_frame.paragraphs[0],
        "GPT suggested testing weather features together. Claude flagged Flex Fares, so we checked their errors separately",
    )
    set_cell_text_preserve_format(t_cmp.cell(2, 1), "LightGBM first; HistGB 255-cat cap; RF RAM warning (recorded)")
    set_cell_text_preserve_format(t_cmp.cell(2, 2), "Suggested LightGBM, XGBoost and CatBoost")
    set_cell_text_preserve_format(t_cmp.cell(2, 3), "Random Forest won. We did not test CatBoost.")
    set_para_text_preserve_format(
        s6.shapes[5].text_frame.paragraphs[0],
        "Both favored LightGBM. Random Forest scored better on validation trips.",
    )
    set_cell_text_preserve_format(t_cmp.cell(3, 1), "DST label shift (721 h); payment_type=0 is Flex Fare")
    set_cell_text_preserve_format(t_cmp.cell(3, 2), "UTC timestamps; stronger join checks; keep flag")
    if not (REPO_ROOT / "results" / "modeling_checks.md").is_file():
        raise FileNotFoundError("Missing cross-critique results in results/modeling_checks.md")
    set_cell_text_preserve_format(t_cmp.cell(4, 1), "Larger leaves may hide rare fares. Check Flex Fare trips separately.")
    set_cell_text_preserve_format(t_cmp.cell(4, 2), "Test extra features and minimum leaf size together.")
    set_cell_text_preserve_format(t_cmp.cell(4, 3), "Six features helped. Larger leaves raised RMSE.")
    set_para_text_preserve_format(s6.shapes[6].text_frame.paragraphs[0], "FOUR LIGHTGBM RUNS")
    set_para_text_preserve_format(
        s6.shapes[7].text_frame.paragraphs[0],
        "With a minimum of 50 trips per leaf, six extra features cut validation RMSE from $3.98 to $3.78.",
    )
    set_para_text_preserve_format(s6.shapes[8].text_frame.paragraphs[0], "FLEX FARES")
    set_para_text_preserve_format(
        s6.shapes[9].text_frame.paragraphs[0],
        "With the same leaf size, Flex Fare RMSE barely changed, from $6.81 to $6.82.",
    )

    # SLIDE 7 — 06 TRAINED PIPELINE VS. DIRECT LLM PREDICTION (honest + auto-updates chart!)
    s7 = slides[6]
    fp_rmse = dl["final_trained_pipeline"]["rmse"]
    fp_mae = dl["final_trained_pipeline"]["mae"]
    fp_r2 = dl["final_trained_pipeline"]["r2"]
    rg_rmse = dl["ridge_linear_baseline"]["rmse"]

    set_para_text_preserve_format(s7.shapes[6].text_frame.paragraphs[0], f"${fp_rmse:.3f}")
    set_para_text_preserve_format(s7.shapes[8].text_frame.paragraphs[0], f"${fp_mae:.3f}")
    set_para_text_preserve_format(s7.shapes[10].text_frame.paragraphs[0], f"{fp_r2:.3f}")

    cats = ["Trained pipeline", "Ridge baseline", "Claude direct", "GPT direct"]
    if not dl.get("claude_direct") or not dl.get("gpt_direct"):
        raise ValueError("Run score_llm_results.py with both 30-trip prediction files first")
    vals = [round(v, 3) for v in (fp_rmse, rg_rmse, dl["claude_direct"]["rmse"], dl["gpt_direct"]["rmse"])]

    chart7 = s7.shapes[4].chart
    cdata = CategoryChartData()
    cdata.categories = cats
    cdata.add_series("RMSE ($)", vals)
    chart7.replace_data(cdata)
    max_v = max(vals)
    chart7.value_axis.minimum_scale = 0.0
    step = max(1.0, float(round(max_v / 5.0)))
    chart7.value_axis.major_unit = step
    chart7.value_axis.maximum_scale = float(((int(max_v) // int(step)) + 2) * int(step))
    set_para_text_preserve_format(
        s7.shapes[5].text_frame.paragraphs[0],
        "The chart uses Ridge with 30 selected features. Raw Ridge scored $17.32 on these same trips.",
    )

    set_textbox_lines_preserve_format(
        s7.shapes[13],
        [
            "Each LLM saw 50 labeled trips. The forest trained on 2.62 million trips.",
            "On one $84.20 trip, the forest predicted $80.32, Claude $65.00 and GPT $66.41.",
            "The 30 trips include no negotiated fares. Errors were higher on the full test set.",
        ],
    )

    # SLIDE 8 — 07 VERIFICATION: AUDIT, SEGMENTS & DRIFT (all dynamic, consistent rounding!)
    s8 = slides[7]
    set_para_text_preserve_format(s8.shapes[6].text_frame.paragraphs[0], f"{pct_1}%")
    set_para_text_preserve_format(s8.shapes[8].text_frame.paragraphs[0], f"{pct_2}%")
    set_para_text_preserve_format(s8.shapes[10].text_frame.paragraphs[0], f"{pct_5}%")
    set_para_text_preserve_format(
        s8.shapes[5].text_frame.paragraphs[0],
        f"Standard metered trips ({rc1['share_pct']:.1f}%) hit ${rc1['rmse']:.2f} RMSE (R² {rc1['r2']:.3f}); negotiated & unknown rates drive 87.5% of squared error.",
    )
    set_textbox_lines_preserve_format(
        s8.shapes[12],
        [
            f"Disjoint trip_ids; 0 of {len(la['leakage_columns_blocked'])} blocked cols in X; scaler verified train-only ({la['fitted_scaler_temp_mean']:.4f}°F vs {la['full_dataset_temp_mean']:.4f}°F full).",
            f"0 NaNs, 0 infs, {sc['negative_predictions']} negative predictions across {sc['n_test_rows']:,} test trips; JFK flat MAE ${rc2['mae']:.2f}.",
            f"Overfitting check: Train RMSE ${w['train']['rmse']:.3f} vs. Test RMSE ${w['test']['rmse']:.3f} (gap +${w['overfit_gap_rmse']:.3f}).",
        ],
    )
    set_para_text_preserve_format(
        s8.shapes[15].text_frame.paragraphs[0],
        f"RMSE rose from ${tg['random_split_test_rmse']:.3f} on the random split to "
        f"${tg['temporal_test']['rmse']:.3f} during Thanksgiving week (Nov 24–30, {tg['delta_pct']:+.2f}%). "
        "The trip mix and training size both changed, so we cannot isolate the holiday’s effect.",
    )

    # SLIDE 9 — 08 LESSONS LEARNED & LIVE DEMO (honest lessons + REAL clickable hyperlinks!)
    s9 = slides[8]
    s9.shapes[4].text_frame.paragraphs[0].runs[1].text = " Validation RMSE guides model choice."
    # Lesson 03 & 04 — preserve exact bold-lead + regular-body run styling like Lessons 01 & 02
    p_l3 = s9.shapes[8].text_frame.paragraphs[0]
    l3_bold = "The forest had lower RMSE"
    l3_rest = " than either LLM on these 30 trips."
    if len(p_l3.runs) >= 2:
        p_l3.runs[0].text = l3_bold
        p_l3.runs[1].text = l3_rest
        for r in p_l3.runs[2:]:
            r.text = ""
    else:
        set_para_text_preserve_format(p_l3, l3_bold + l3_rest)

    p_l4 = s9.shapes[10].text_frame.paragraphs[0]
    l4_bold = "Two LLMs plus cross-critique"
    l4_rest = " helped us test trade-offs."
    if len(p_l4.runs) >= 2:
        p_l4.runs[0].text = l4_bold
        p_l4.runs[1].text = l4_rest
        for r in p_l4.runs[2:]:
            r.text = ""
    else:
        set_para_text_preserve_format(p_l4, l4_bold + l4_rest)
    set_textbox_lines_preserve_format(
        s9.shapes[13],
        [
            f"ETL: 4 sources → {etl['cleaning']['rows_out']:,} trips in {etl['elapsed_seconds']:.1f}s → Parquet + SQLite warehouse.",
            "Midtown → SoHo (2.5 mi, 14 min, Rate 1): $15.32 predicted fare.",
            "Midtown → JFK (17.5 mi, 45 min, Rate 2): $70.00 exact flat fare.",
            "Midtown → EWR (16.0 mi, 42 min, Rate 3): $85.80 | Run: streamlit run app/app.py",
        ],
    )
    set_textbox_lines_preserve_format(
        s9.shapes[15],
        [
            f"GitHub: {GITHUB_URL}",
            f"Colab: {COLAB_URL}",
            "The notebook includes the Ridge comparison and all 30 test trips.",
        ],
        hyperlinks=[GITHUB_URL, COLAB_URL, None],
    )

    clear_all_notes(prs)
    prs.save(str(out_pptx))
    print(f"[PPTX] Saved clean official deck (0 speaker notes, clickable links) -> {out_pptx}")


def export_pdf_via_powerpoint(pptx_path: Path, pdf_path: Path) -> None:
    import win32com.client

    ppt = win32com.client.Dispatch("PowerPoint.Application")
    pres = None
    try:
        pres = ppt.Presentations.Open(
            str(pptx_path.resolve()), ReadOnly=True, Untitled=False, WithWindow=False
        )
        pres.SaveAs(str(pdf_path.resolve()), 32)
        pres.Close()
        pres = None
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception:
                pass
    print(f"[PDF] Exported slides.pdf -> {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else TEMPLATE_SRC
    update_deck(src, OUT_PPTX)
    export_pdf_via_powerpoint(OUT_PPTX, OUT_PDF)
